#include <array>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "msa_pac_pipeline.hpp"

namespace {
using namespace silenus;
constexpr uint32_t magic = 0x51333554;
constexpr uint32_t head_count = 8;
constexpr uint32_t head_dim = 256;
constexpr uint32_t msa_dim_tiles = head_dim / 128;
constexpr uint32_t block_size = 16;
constexpr uint32_t chunk_blocks = 128;
constexpr uint32_t sink_blocks = 4;
constexpr uint32_t entry_bytes = 4;
constexpr uint32_t candidate_buffer_bytes = 32U * 1024U;

template <typename T>
void read_items(std::ifstream& stream, T* items, size_t n = 1) {
    if (!stream.read(reinterpret_cast<char*>(items), n * sizeof(T))) {
        throw std::runtime_error("Incomplete mask file");
    }
}

struct HeadMask {
    std::vector<uint32_t> rows;
    std::vector<uint32_t> preliminary;
    std::vector<uint8_t> grouped;
};

struct Replay {
    HeadExecResult head;
    int64_t kept = 0;
    uint64_t preliminary = 0;
    uint64_t spill = 0;
    uint64_t kv_fetches = 0;
};

Replay replay_head(const SILENUSCoreSpec& core, const HeadMask& mask, uint32_t layer, uint32_t head,
                   uint32_t seq) {
    const uint32_t blocks = seq / block_size;
    const uint32_t chunks = (blocks + chunk_blocks - 1) / chunk_blocks;
    CompactHeadRecord record{};
    record.layer_id = layer;
    record.head_id = head;
    record.kv_head = head / 4;
    record.kind = 1;
    record.ambs_spills_verified = true;
    record.chunk_raw_blocks.resize(chunks);
    record.chunk_unique_kv_blocks.resize(chunks);
    record.chunk_spill_bytes.resize(chunks);

    // BF16d=256 uses 128 KiB of Q/O per subgroup, 32 KiB K/V ping-pong,
    // 64 KiB sink K/V, and 32 KiB prediction workspace. One subgroup fits.
    std::vector<uint32_t> kv_fetches(chunks);
    std::array<bool, sink_blocks> sink_loaded{};
    for (uint32_t q0 = 0; q0 < blocks; q0 += 8) {
        const auto* bits = mask.grouped.data() + static_cast<size_t>(q0 / 8) * blocks;
        const uint32_t chunk = q0 / chunk_blocks;
        std::array<uint32_t, 8> gathered{};
        uint32_t unique = 0;
        for (uint32_t col = 0; col < blocks; ++col) {
            uint32_t members = bits[col];
            const uint32_t valid = col <= q0 ? 0xffU : (col < q0 + 8 ? (0xffU << (col - q0)) & 0xffU : 0U);
            if (members & ~valid) throw std::runtime_error("Mask contains noncausal blocks");
            if (!members) continue;
            ++unique;
            if (col >= sink_blocks || !sink_loaded[col]) ++kv_fetches[chunk];
            if (col < sink_blocks) sink_loaded[col] = true;
            while (members) {
                ++gathered[__builtin_ctz(members)];
                members &= members - 1;
            }
        }
        for (uint32_t row = 0; row < 8; ++row) {
            const uint32_t q = q0 + row;
            const uint32_t local_begin = q >= 2 ? q - 2 : 0;
            if (gathered[row] != mask.rows[q] || (bits[0] & (1U << row)) == 0 ||
                (q == blocks - 1 && gathered[row] != blocks)) {
                throw std::runtime_error("Mask producer and replay disagree on a row");
            }
            for (uint32_t k = local_begin; k <= q; ++k) {
                if ((bits[k] & (1U << row)) == 0) throw std::runtime_error("Missing forced local block");
            }
            record.chunk_raw_blocks[chunk] += gathered[row];
        }
        record.chunk_unique_kv_blocks[chunk] += unique;
    }

    Replay out;
    out.kept = std::accumulate(record.chunk_raw_blocks.begin(), record.chunk_raw_blocks.end(), int64_t{0});
    out.kv_fetches = std::accumulate(kv_fetches.begin(), kv_fetches.end(), uint64_t{0});
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t begin = c * chunk_blocks;
        const uint32_t end = std::min(begin + chunk_blocks, blocks);
        const uint32_t causal = (end - begin) * (begin + end + 1) / 2;
        const uint32_t candidates = mask.preliminary[c];
        if (candidates > causal) throw std::runtime_error("Preliminary mask exceeds causal bound");
        const uint32_t bytes = candidates * entry_bytes;
        if (bytes > candidate_buffer_bytes) record.chunk_spill_bytes[c] = bytes - candidate_buffer_bytes;
        out.preliminary += candidates;
        out.spill += record.chunk_spill_bytes[c];
    }
    auto schedule = schedule_block_head_qmasks(mask.grouped.data(), blocks, blocks, /*enable_hotq=*/true);
    if (schedule.useful_blocks != out.kept) throw std::runtime_error("Scheduler changed mask count");
    out.head = simulate_bs_head(core, record, seq, head_dim, &schedule, 1.0, block_size,
                               msa_dim_tiles, &kv_fetches);
    return out;
}

void print_row(uint32_t layer, uint32_t head, const Replay& row) {
    std::cout << layer << ',' << head << ',' << head / 4 << ','
              << row.head.attn_only_cycles << ',' << row.head.exposed_pred_cycles << ','
              << row.head.total_head_cycles << ',' << row.kept << ',' << row.preliminary << ','
              << row.spill << ',' << row.kv_fetches << '\n';
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "Usage: replay SEQ_LEN LAYER MASK_OR_DENSE\n";
            return 2;
        }
        const uint32_t seq = std::stoul(argv[1]);
        const uint32_t layer = std::stoul(argv[2]);
        if (!seq || seq > 131072 || seq % 128 || layer >= 24 || layer % 4 != 3) {
            throw std::runtime_error("Invalid sequence length or Qwen3.5 full-attention layer");
        }
        const auto core = SILENUSCoreSpec::make_16b();
        std::array<Replay, head_count> results;
        if (std::string(argv[3]) == "dense") {
            for (uint32_t h = 0; h < head_count; ++h) {
                results[h].head = simulate_dense_head(core, layer, h, seq, head_dim, msa_dim_tiles);
            }
        } else {
            std::ifstream stream(argv[3], std::ios::binary);
            std::array<uint32_t, 7> header;
            read_items(stream, header.data(), header.size());
            if (header != std::array<uint32_t, 7>{magic, 1, seq, layer, head_count, head_dim, chunk_blocks}) {
                throw std::runtime_error("Incompatible mask dimensions");
            }
            const uint32_t blocks = seq / block_size;
            std::array<HeadMask, head_count> masks;
            for (auto& mask : masks) {
                mask.rows.resize(blocks);
                mask.preliminary.resize((blocks + chunk_blocks - 1) / chunk_blocks);
                mask.grouped.resize(static_cast<size_t>(blocks / 8) * blocks);
                read_items(stream, mask.rows.data(), mask.rows.size());
                read_items(stream, mask.preliminary.data(), mask.preliminary.size());
                read_items(stream, mask.grouped.data(), mask.grouped.size());
            }
            if (stream.peek() != EOF) throw std::runtime_error("Unexpected trailing mask bytes");
            std::array<std::exception_ptr, head_count> errors{};
            #pragma omp parallel for
            for (uint32_t h = 0; h < head_count; ++h) {
                try { results[h] = replay_head(core, masks[h], layer, h, seq); }
                catch (...) { errors[h] = std::current_exception(); }
            }
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
        }
        std::cout << std::setprecision(17)
                  << "layer,head,kv_head,formal_cycles,exposed_prediction_cycles,kernel_cycles,"
                     "kept_blocks,preliminary_candidates,spill_bytes_at_4B,kv_fetch_blocks\n";
        for (uint32_t h = 0; h < head_count; ++h) print_row(layer, h, results[h]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

