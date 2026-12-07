#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "ssu_scheduler.hpp"

namespace {
constexpr uint32_t magic = 0x4631384D;
constexpr uint32_t heads_per_layer = 32;

template <typename T>
void read_items(std::ifstream& stream, T* target, size_t count) {
    if (!stream.read(reinterpret_cast<char*>(target), count * sizeof(T))) {
        throw std::runtime_error("Truncated layer mask");
    }
}

uint32_t read_u32(std::ifstream& stream) {
    uint32_t value;
    read_items(stream, &value, 1);
    return value;
}

struct Head {
    uint32_t id;
    std::vector<uint8_t> block;
    std::vector<int32_t> vertical, slash;
};

struct BlockArchive {
    int64_t useful = 0, naive = 0, zcc = 0, bzr = 0;
};

BlockArchive archive_block(const std::vector<uint8_t>& mask, uint32_t blocks) {
    BlockArchive totals;
    for (uint32_t q = 0; q < blocks; q += 8) {
        const auto* row = mask.data() + (q / 8) * static_cast<size_t>(blocks);
        if (std::any_of(row + q + 8, row + blocks, [](uint8_t value) { return value != 0; })) {
            throw std::runtime_error("Block mask has non-causal tiles");
        }
        for (uint32_t k = 0; k <= q; k += 8) {
            bool active = false;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t first = k == q ? j : 0;
                const uint32_t bits = row[k + j];
                if ((bits & ((1U << first) - 1U)) != 0) throw std::runtime_error("Non-causal block bit");
                if (bits == 0) continue;
                active = true;
                totals.useful += __builtin_popcount(bits);
                totals.zcc += 8 - first;
                const int left = __builtin_ctz(bits);
                const int right = __builtin_clz(bits) - 24;
                totals.bzr += left <= 1 && right <= 1 ? 8 : 8 - std::max(left, right);
            }
            if (active) totals.naive += k == q ? 36 : 64;
        }
    }
    return totals;
}

std::vector<int32_t> archive_slash_fill(const std::vector<int32_t>& slash) {
    std::vector<int32_t> filled;
    for (size_t end = slash.size(); end > 0;) {
        const int32_t high = slash[end - 1];
        const int32_t low = std::max(0, high - 127);
        const size_t start = std::lower_bound(slash.begin(), slash.begin() + end, low) - slash.begin();
        if (end - start == 1) {
            filled.push_back(high);
        } else {
            for (int32_t d = high; d >= low; --d) filled.push_back(d);
        }
        end = start;
    }
    std::reverse(filled.begin(), filled.end());
    return filled;
}

std::vector<int32_t> read_indices(std::ifstream& stream, uint32_t n, uint32_t seq) {
    if (n == 0 || n > seq) throw std::runtime_error("Invalid V/S index count");
    std::vector<int32_t> out(n);
    read_items(stream, out.data(), out.size());
    if (!std::is_sorted(out.begin(), out.end()) || out.front() < 0 ||
        out.back() >= static_cast<int32_t>(seq) || std::adjacent_find(out.begin(), out.end()) != out.end()) {
        throw std::runtime_error("Invalid V/S indices");
    }
    return out;
}

using Row = std::array<int64_t, 8>;
Row replay_head(const Head& head, uint32_t seq, uint32_t blocks) {
    if (!head.block.empty()) {
        const auto archive = archive_block(head.block, blocks);
        const auto sim = silenus::schedule_block_head_qmasks(head.block.data(), blocks, blocks, /*enable_tail_q_repl=*/true);
        if (archive.useful != sim.useful_blocks) throw std::runtime_error("Block useful count mismatch");
        return {sim.useful_blocks, archive.naive, archive.zcc, archive.bzr, sim.naive_128_blocks,
                sim.zcc_blocks, sim.silenus_exec_blocks,
                sim.silenus_exec_blocks + sim.silenus_pe_idle_blocks};
    }
    const auto sim = silenus::schedule_vs_head_indices(seq, head.vertical.data(), head.vertical.size(),
                                                      head.slash.data(), head.slash.size());
    const auto filled = archive_slash_fill(head.slash);
    const auto archive = silenus::count_exact_vs_selected_pairs(head.vertical, filled, seq);
    return {sim.useful_total_pairs, sim.minference_pad_pairs, archive, sim.silenus_total_exec};
}
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    try {
        std::ifstream stream(argv[1], std::ios::binary);
        if (read_u32(stream) != magic || read_u32(stream) != 1) throw std::runtime_error("Invalid mask header");
        const uint32_t seq = read_u32(stream);
        const uint32_t layer = read_u32(stream);
        const uint32_t head_count = read_u32(stream);
        const uint32_t block_count = read_u32(stream);
        const uint32_t vs_count = read_u32(stream);
        if (seq != std::stoul(argv[2]) || layer != std::stoul(argv[3]) || seq == 0 || seq % 128 ||
            head_count != heads_per_layer || block_count > head_count || vs_count != head_count - block_count) {
            throw std::runtime_error("Invalid mask layer dimensions");
        }
        const uint32_t blocks = seq / 16;
        const size_t stride = (blocks / 8) * static_cast<size_t>(blocks);
        std::array<Head, heads_per_layer> heads;
        std::array<bool, heads_per_layer> seen{};
        for (uint32_t i = 0; i < head_count; ++i) {
            auto& head = heads[i];
            head.id = read_u32(stream);
            if (head.id >= head_count || seen[head.id]) throw std::runtime_error("Duplicate or invalid head");
            seen[head.id] = true;
            if (i < block_count) {
                head.block.resize(stride);
                read_items(stream, head.block.data(), stride);
            } else {
                const auto nv = read_u32(stream);
                const auto ns = read_u32(stream);
                head.vertical = read_indices(stream, nv, seq);
                head.slash = read_indices(stream, ns, seq);
            }
        }
        if (stream.peek() != EOF) throw std::runtime_error("Unexpected bytes after layer records");

        std::array<Row, heads_per_layer> rows;
        std::array<std::exception_ptr, heads_per_layer> errors;
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(head_count); ++i) {
            try { rows[i] = replay_head(heads[i], seq, blocks); }
            catch (...) { errors[i] = std::current_exception(); }
        }
        for (const auto& failure : errors) if (failure) std::rethrow_exception(failure);
        std::cout << "layer,head,family,useful,naive_causal,zcc_active,bzr_archive,naive_slots,zcc_slots,"
                     "bzr_active,bzr_slots,minference_pad,slash_fill,silenus_vs_sched\n";
        for (uint32_t i = 0; i < head_count; ++i) {
            std::cout << layer << ',' << heads[i].id << ',' << (i < block_count ? "block" : "vs");
            if (i < block_count) {
                for (auto value : rows[i]) std::cout << ',' << value;
                std::cout << ",,,";
            } else {
                std::cout << ',' << rows[i][0] << ",,,,,,,,"
                          << rows[i][1] << ',' << rows[i][2] << ',' << rows[i][3];
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
