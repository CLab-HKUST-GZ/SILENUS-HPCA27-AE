#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace silenus {

// ============================================================================
// Zero-Copy Binary Trace Reader (`SLNS` ABI v2 & v3) and Compact Trace Loader
// ----------------------------------------------------------------------------
// Parses two complementary trace formats exported from GPU inference:
//   1. `trace-<N>.bin` (`SLNS` binary format, memory-mapped via
//      POSIX `mmap` for zero-copy OpenMP parallel traversal across all 1,024
//      Llama-3.1-8B attention heads):
//        - Block heads (BS): exact 8-bit group masks (`group_mask8`), per-chunk
//          32 KiB AMBS spill bytes, and popcount histograms. Supports both ABI
//          v2 (K-packed 8-bit masks, bit-transposed on-the-fly) and ABI v3
//          (natively Q-subgroup packed 8-bit masks for G0..G7).
//        - Vertical-Slash heads (VS): exact selected vertical column indices
//          (`v_indices`) and slash diagonal offsets (`s_indices`), plus 14-bin
//          SSU slash density histograms.
//   2. `compact-<N>.txt` (`SILENUS_TRACE_V2` text format):
//      Per-head, per-2048-token-chunk summary statistics enabling fast context
//      prefix cropping and parameter sensitivity sweeps (Fig. 19).
// ============================================================================

#pragma pack(push, 1)

struct TraceFileHeader {
    char     magic[4];       // "SLNS"
    uint16_t version;        // 2 = K-packed group_mask8; 3 = Q-packed group_mask8
    uint16_t num_layers;
    uint16_t num_q_heads;
    uint16_t num_kv_heads;
    uint32_t seq_len;
};

struct HeadTraceHeader {
    uint16_t sample_id;
    uint16_t layer_id;
    uint16_t head_id;
    uint8_t  head_type;      // 0 = Block Head (BS), 1 = V/S Head (VS)
    uint8_t  kv_head_id;
    uint32_t seq_len;
    uint32_t payload_bytes;
};

struct BSHeadMeta {
    uint16_t block_size;             // 16
    uint16_t num_q_blocks;           // ceil(seq_len / 16)
    uint16_t num_k_blocks;           // ceil(seq_len / 16)
    uint16_t num_ambs_chunks;        // ceil(num_q_blocks / 128)
    uint32_t total_valid_groups;     // Non-zero group records
    uint32_t total_active_blocks;    // Kept 16x16 blocks
    uint64_t total_ambs_spill_bytes; // Recorded AMBS spill bytes
    uint32_t popcount_hist_bins;     // 9 (0..8)
};

struct VSHeadMeta {
    uint8_t  use_scheme_b;           // 1 = Single-pass S&C, 0 = Two-pass Exact
    uint8_t  reserved_u8[3];
    uint32_t v_budget;
    uint32_t s_budget;
    uint16_t vs_tile_rows;           // ceil(seq_len / 32)
    uint16_t num_v_valid;
    uint16_t num_s_valid;
    uint16_t ssu_hist_bins;          // 14
};

#pragma pack(pop)

struct BSHeadView {
    uint16_t               trace_version = 2;
    const HeadTraceHeader* hdr = nullptr;
    const BSHeadMeta*      meta = nullptr;
    const uint32_t*        popcount_hist = nullptr;      // [9]
    const uint32_t*        chunk_spill_bytes = nullptr;  // [num_ambs_chunks]
    const uint16_t*        group_idx0 = nullptr;         // v2: q_idx;   v3: q_subgroup_idx
    const uint16_t*        group_idx1 = nullptr;         // v2: kg_idx;  v3: k_blk_idx
    const uint8_t*         group_mask8 = nullptr;        // v2: K0..K7;  v3: Q0..Q7
};

struct VSHeadView {
    const HeadTraceHeader* hdr = nullptr;
    const VSHeadMeta*      meta = nullptr;
    const uint32_t*        ssu_density_hist = nullptr;   // [14]
    const uint16_t*        row_slash_blk_cnt = nullptr;  // [vs_tile_rows]
    const uint16_t*        row_vert_col_cnt = nullptr;   // [vs_tile_rows]
    const int32_t*         v_indices = nullptr;          // [num_v_valid]
    const int32_t*         s_indices = nullptr;          // [num_s_valid]
};

class MmapTraceReader {
public:
    // Step 1: Open the binary `.bin` file, map it read-only via POSIX `mmap`,
    // validate the `SLNS` magic header and ABI version (v2 or v3), and build
    // an O(1) random-access byte-offset table over all 1,024 head records.
    explicit MmapTraceReader(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open binary trace: " + path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw std::runtime_error("Failed to stat binary trace: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ < sizeof(TraceFileHeader)) {
            ::close(fd_);
            throw std::runtime_error("Binary trace too small: " + path);
        }
        data_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("mmap failed: " + path);
        }
        file_hdr_ = reinterpret_cast<const TraceFileHeader*>(data_);
        if (std::memcmp(file_hdr_->magic, "SLNS", 4) != 0 ||
            (file_hdr_->version != 2 && file_hdr_->version != 3)) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
            ::close(fd_);
            throw std::runtime_error("Invalid SLNS magic or unsupported version in: " + path);
        }
        index_records();
    }

    ~MmapTraceReader() {
        if (data_ && data_ != MAP_FAILED) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    MmapTraceReader(const MmapTraceReader&) = delete;
    MmapTraceReader& operator=(const MmapTraceReader&) = delete;

    const TraceFileHeader& file_header() const { return *file_hdr_; }
    size_t num_records() const { return record_offsets_.size(); }

    const HeadTraceHeader* get_record_header(size_t idx) const {
        return reinterpret_cast<const HeadTraceHeader*>(data_ + record_offsets_.at(idx));
    }

    BSHeadView parse_bs_head(size_t idx) const {
        const uint8_t* ptr = data_ + record_offsets_.at(idx);
        const auto* hdr = reinterpret_cast<const HeadTraceHeader*>(ptr);
        if (hdr->head_type != 0) {
            throw std::runtime_error("Record is not a BS head");
        }
        ptr += sizeof(HeadTraceHeader);
        BSHeadView v;
        v.trace_version = file_hdr_->version;
        v.hdr = hdr;
        v.meta = reinterpret_cast<const BSHeadMeta*>(ptr);
        ptr += sizeof(BSHeadMeta);
        v.popcount_hist = reinterpret_cast<const uint32_t*>(ptr);
        ptr += v.meta->popcount_hist_bins * sizeof(uint32_t);
        v.chunk_spill_bytes = reinterpret_cast<const uint32_t*>(ptr);
        ptr += v.meta->num_ambs_chunks * sizeof(uint32_t);
        if (v.meta->total_valid_groups > 0) {
            v.group_idx0 = reinterpret_cast<const uint16_t*>(ptr);
            ptr += v.meta->total_valid_groups * sizeof(uint16_t);
            v.group_idx1 = reinterpret_cast<const uint16_t*>(ptr);
            ptr += v.meta->total_valid_groups * sizeof(uint16_t);
            v.group_mask8 = reinterpret_cast<const uint8_t*>(ptr);
        }
        return v;
    }

    VSHeadView parse_vs_head(size_t idx) const {
        const uint8_t* ptr = data_ + record_offsets_.at(idx);
        const auto* hdr = reinterpret_cast<const HeadTraceHeader*>(ptr);
        if (hdr->head_type != 1) {
            throw std::runtime_error("Record is not a VS head");
        }
        ptr += sizeof(HeadTraceHeader);
        VSHeadView v;
        v.hdr = hdr;
        v.meta = reinterpret_cast<const VSHeadMeta*>(ptr);
        ptr += sizeof(VSHeadMeta);
        v.ssu_density_hist = reinterpret_cast<const uint32_t*>(ptr);
        ptr += v.meta->ssu_hist_bins * sizeof(uint32_t);
        v.row_slash_blk_cnt = reinterpret_cast<const uint16_t*>(ptr);
        ptr += v.meta->vs_tile_rows * sizeof(uint16_t);
        v.row_vert_col_cnt = reinterpret_cast<const uint16_t*>(ptr);
        ptr += v.meta->vs_tile_rows * sizeof(uint16_t);
        v.v_indices = reinterpret_cast<const int32_t*>(ptr);
        ptr += v.meta->num_v_valid * sizeof(int32_t);
        v.s_indices = reinterpret_cast<const int32_t*>(ptr);
        return v;
    }

    // Step 2: Reconstruct the dense [num_q_subgroups, num_k_blocks] 8-bit Q-target
    // mask matrix for a Block-Sparse head, where bit `q` in [0..7] indicates whether
    // 16-row query block `Q_q` inside the 128-row subgroup selects K-block `k`.
    static void reconstruct_bs_qmasks(
        const BSHeadView& v,
        std::vector<uint8_t>& out_qmasks,
        uint32_t max_qb_crop = 0,
        uint32_t max_kb_crop = 0
    ) {
        const uint32_t num_qb = (max_qb_crop > 0 && max_qb_crop < v.meta->num_q_blocks)
            ? max_qb_crop : v.meta->num_q_blocks;
        const uint32_t num_kb = (max_kb_crop > 0 && max_kb_crop < v.meta->num_k_blocks)
            ? max_kb_crop : v.meta->num_k_blocks;
        const uint32_t num_q_sub = (num_qb + 7) / 8;
        out_qmasks.assign(static_cast<size_t>(num_q_sub) * num_kb, 0);
        if (v.meta->total_valid_groups == 0 || num_qb == 0 || num_kb == 0) {
            return;
        }
        const uint32_t ng = v.meta->total_valid_groups;
        if (v.trace_version == 2) {
            // v2 packed 8 K-blocks (kg*8 + b) per single Q-block (q_idx).
            // Losslessly bit-transpose into 8 Q-blocks per single K-block!
            for (uint32_t i = 0; i < ng; ++i) {
                const uint32_t q_blk = v.group_idx0[i];
                if (q_blk >= num_qb) continue;
                const uint32_t k_base = static_cast<uint32_t>(v.group_idx1[i]) * 8U;
                if (k_base >= num_kb) continue;
                const uint8_t  kmask = v.group_mask8[i];
                const uint32_t q_sub = q_blk >> 3U;
                const uint8_t  q_bit = static_cast<uint8_t>(1U << (q_blk & 7U));
                const size_t   row_off = static_cast<size_t>(q_sub) * num_kb;
                uint8_t rem = kmask;
                while (rem != 0) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctz(rem));
                    rem &= static_cast<uint8_t>(rem - 1U);
                    const uint32_t k_blk = k_base + b;
                    if (k_blk < num_kb) {
                        out_qmasks[row_off + k_blk] |= q_bit;
                    }
                }
            }
        } else {
            // v3 natively stores (q_subgroup_idx, k_blk_idx, q_mask8)
            for (uint32_t i = 0; i < ng; ++i) {
                const uint32_t q_sub = v.group_idx0[i];
                const uint32_t k_blk = v.group_idx1[i];
                if (q_sub < num_q_sub && k_blk < num_kb) {
                    uint8_t m = v.group_mask8[i];
                    if ((q_sub + 1U) * 8U > num_qb) {
                        const uint32_t rem_q = num_qb - q_sub * 8U;
                        m &= static_cast<uint8_t>((1U << rem_q) - 1U);
                    }
                    out_qmasks[static_cast<size_t>(q_sub) * num_kb + k_blk] = m;
                }
            }
        }
    }

private:
    void index_records() {
        size_t offset = sizeof(TraceFileHeader);
        while (offset + sizeof(HeadTraceHeader) <= size_) {
            const auto* hdr = reinterpret_cast<const HeadTraceHeader*>(data_ + offset);
            size_t next_offset = offset + sizeof(HeadTraceHeader) + hdr->payload_bytes;
            if (next_offset > size_) {
                throw std::runtime_error("Corrupted binary trace payload_bytes");
            }
            record_offsets_.push_back(offset);
            offset = next_offset;
        }
    }

    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* data_ = nullptr;
    const TraceFileHeader* file_hdr_ = nullptr;
    std::vector<size_t> record_offsets_;
};

// ============================================================================
// Compact Trace Representation (for fast sweeps & multi-seq-len modeling)
// ============================================================================

struct CompactHeadRecord {
    uint32_t layer_id = 0;
    uint32_t head_id  = 0;
    uint32_t kv_head  = 0;
    int      kind     = 0;     // 0 = dense, 1 = bs, 2 = vs
    double   raw_density = 1.0;

    // BS fields
    std::vector<int64_t> chunk_spill_bytes;
    std::vector<int64_t> chunk_raw_blocks;
    std::vector<int64_t> chunk_unique_kv_blocks;
    bool ambs_spills_verified = false;

    // VS fields
    uint32_t k_v = 0;
    uint32_t k_s = 0;
    uint32_t last_q = 128;
    uint32_t use_scheme_b = 1;
    std::vector<int64_t> chunk_ver_blocks;
    std::vector<int64_t> chunk_slash_only_tokens;
};

struct CompactModelTrace {
    uint32_t seq_len = 131072;
    uint32_t num_layers = 32;
    uint32_t hidden_size = 4096;
    uint32_t intermediate_size = 14336;
    uint32_t num_q_heads = 32;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t num_chunks = 64;
    std::vector<uint8_t> layer_is_dense;
    std::vector<CompactHeadRecord> heads; // size = num_layers * num_q_heads

    static CompactModelTrace load(const std::string& path, bool strict = false) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Cannot open compact trace: " + path);
        }
        std::string magic;
        std::getline(in, magic);
        if (!magic.empty() && magic.back() == '\r') magic.pop_back();
        if (magic != "SILENUS_TRACE_V2") {
            throw std::runtime_error("Unexpected compact trace header: " + magic);
        }
        CompactModelTrace tr;
        in >> tr.seq_len >> tr.num_layers >> tr.hidden_size >> tr.intermediate_size
           >> tr.num_q_heads >> tr.num_kv_heads >> tr.head_dim >> tr.num_chunks;
        if (strict && (!in || !tr.seq_len || !tr.num_layers || !tr.num_q_heads ||
                       !tr.num_kv_heads || tr.num_q_heads % tr.num_kv_heads != 0 ||
                       tr.num_chunks != (tr.seq_len + 2047U) / 2048U)) {
            throw std::runtime_error("Invalid compact trace dimensions: " + path);
        }
        tr.layer_is_dense.resize(tr.num_layers, 0);
        tr.heads.reserve(tr.num_layers * tr.num_q_heads);
        const uint32_t gqa = tr.num_q_heads / tr.num_kv_heads;

        for (uint32_t l = 0; l < tr.num_layers; ++l) {
            uint32_t lid = 0, is_d = 0;
            in >> lid >> is_d;
            if (strict && (!in || lid != l || is_d > 1U)) {
                throw std::runtime_error("Invalid compact trace layer: " + path);
            }
            tr.layer_is_dense[l] = static_cast<uint8_t>(is_d);
            for (uint32_t h = 0; h < tr.num_q_heads; ++h) {
                CompactHeadRecord rec;
                rec.layer_id = l;
                rec.head_id  = h;
                rec.kv_head  = h / gqa;
                uint32_t hid = 0;
                in >> hid >> rec.kind;
                if (strict && (!in || hid != h || rec.kind < 0 || rec.kind > 2)) {
                    throw std::runtime_error("Invalid compact trace head: " + path);
                }
                if (rec.kind == 1) {
                    in >> rec.raw_density;
                    rec.chunk_spill_bytes.resize(tr.num_chunks);
                    rec.chunk_raw_blocks.resize(tr.num_chunks);
                    rec.chunk_unique_kv_blocks.resize(tr.num_chunks);
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_spill_bytes[c];
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_raw_blocks[c];
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_unique_kv_blocks[c];
                } else if (rec.kind == 2) {
                    in >> rec.k_v >> rec.k_s >> rec.last_q >> rec.use_scheme_b;
                    rec.chunk_ver_blocks.resize(tr.num_chunks);
                    rec.chunk_slash_only_tokens.resize(tr.num_chunks);
                    rec.chunk_unique_kv_blocks.resize(tr.num_chunks);
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_ver_blocks[c];
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_slash_only_tokens[c];
                    for (uint32_t c = 0; c < tr.num_chunks; ++c) in >> rec.chunk_unique_kv_blocks[c];
                }
                tr.heads.push_back(std::move(rec));
            }
        }
        if (strict && (!in || (in >> std::ws && !in.eof()))) {
            throw std::runtime_error("Incomplete or extra compact trace data: " + path);
        }
        return tr;
    }

    // Prefix-crop a 128K compact trace to e.g. 64K (first 32 chunks of 2048 tokens) preserving exact causal chunks!
    CompactModelTrace crop_prefix(uint32_t target_seq_len) const {
        if (target_seq_len >= seq_len) return *this;
        CompactModelTrace out = *this;
        out.seq_len = target_seq_len;
        out.num_chunks = (target_seq_len + 2047U) / 2048U;
        const double ratio = static_cast<double>(target_seq_len) / static_cast<double>(seq_len);
        const int64_t target_qb = (target_seq_len + 15U) / 16U;
        for (auto& h : out.heads) {
            if (h.kind == 1) {
                h.chunk_spill_bytes.resize(out.num_chunks);
                h.chunk_raw_blocks.resize(out.num_chunks);
                h.chunk_unique_kv_blocks.resize(out.num_chunks);
                int64_t sum_rb = 0;
                for (uint32_t c = 0; c < out.num_chunks; ++c) {
                    const int64_t q0 = static_cast<int64_t>(c) * 128;
                    const int64_t q1_full = q0 + 128;
                    const int64_t q1 = std::min<int64_t>(target_qb, q1_full);
                    if (q1 < q1_full) {
                        const int64_t full_cb = 128 * (q0 + q1_full + 1) / 2;
                        const int64_t part_cb = (q1 > q0) ? ((q1 - q0) * (q0 + q1 + 1) / 2) : 0;
                        const double tail_scale = (full_cb > 0) ? (static_cast<double>(part_cb) / full_cb) : 0.0;
                        h.chunk_raw_blocks[c] = std::min<int64_t>(part_cb,
                            static_cast<int64_t>(std::llround(h.chunk_raw_blocks[c] * tail_scale)));
                        h.chunk_unique_kv_blocks[c] = std::max<int64_t>(1,
                            static_cast<int64_t>(std::llround(h.chunk_unique_kv_blocks[c] * tail_scale)));
                        h.chunk_spill_bytes[c] = static_cast<int64_t>(std::llround(h.chunk_spill_bytes[c] * tail_scale));
                    }
                    sum_rb += h.chunk_raw_blocks[c];
                }
                const int64_t causal_b = target_qb * (target_qb + 1) / 2;
                h.raw_density = static_cast<double>(sum_rb) / std::max<int64_t>(1, causal_b);
            } else if (h.kind == 2) {
                h.k_v = std::max<uint32_t>(1, static_cast<uint32_t>(std::llround(h.k_v * ratio)));
                h.k_s = std::max<uint32_t>(1, static_cast<uint32_t>(std::llround(h.k_s * ratio)));
                h.chunk_ver_blocks.resize(out.num_chunks);
                h.chunk_slash_only_tokens.resize(out.num_chunks);
                h.chunk_unique_kv_blocks.resize(out.num_chunks);
                for (uint32_t c = 0; c < out.num_chunks; ++c) {
                    h.chunk_ver_blocks[c] = static_cast<int64_t>(std::llround(h.chunk_ver_blocks[c] * ratio));
                    h.chunk_slash_only_tokens[c] = static_cast<int64_t>(std::llround(h.chunk_slash_only_tokens[c] * ratio));
                    h.chunk_unique_kv_blocks[c] = static_cast<int64_t>(std::llround(h.chunk_unique_kv_blocks[c] * ratio));
                }
            }
        }
        return out;
    }
};

} // namespace silenus
