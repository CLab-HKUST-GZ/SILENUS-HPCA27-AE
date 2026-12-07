#pragma once
#include "hw_spec.hpp"
#include "ssu_scheduler.hpp"
#include "trace_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace silenus {

// ============================================================================
// Exact Memory-Access & Pipeline Cycle Accounting for SILENUS (16b & INT8)
// ----------------------------------------------------------------------------
// Models head-level and full-layer hardware execution on the SILENUS core:
//   - PredictionAblationMetrics : Quantifies off-chip metadata traffic savings
//     for Block heads (Conventional Top-p external merge-sort vs. AMBS) and
//     V/S heads (2-pass full-sort vs. Stream-and-Correct + CRTF) under a
//     finite 32 KiB prediction scratchpad (Fig. 17 & Sec. VII-D).
//   - simulate_dense_head       : Unmodified 128x128 MSA dense execution.
//   - simulate_bs_head          : Chunked AMBS coarse scoring, 32 KiB spill
//     contention, PAC Mode 5 filtering, SSU BZR wave scheduling, and 278 KiB
//     SRAM multi-subgroup K/V residency.
//   - simulate_vs_head          : Stage-1 last-128 Q scoring + S&C reduction,
//     CRTF 32 KiB normal/fallback pipeline stalls, and balanced MSA + PAC
//     Mode 3 execution across 128-row Q windows.
// ============================================================================

struct PredictionAblationMetrics {
    // Block heads (GB) - Fig. 17 left panel
    double block_baseline_topp_gb     = 0.0;
    double block_silenus_ambs_gb      = 0.0;
    double block_reduction_pct        = 0.0;

    // V/S heads (GB) - Fig. 17 right panel
    double vs_baseline_2pass_gb       = 0.0;
    double vs_plus_sc_gb              = 0.0;
    double vs_plus_sc_crtf_gb         = 0.0;
    double vs_sc_reduction_pct        = 0.0;
    double vs_crtf_reduction_pct      = 0.0;

    // Exposed prediction latency ratios @ finite 32 KiB MSS - Sec. VII-D
    double block_ambs_exposed_pct     = 0.0;
    double vs_crtf_expected_exp_pct   = 0.0;
    double vs_crtf_worstcase_exp_pct  = 0.0;
};

struct HeadExecResult {
    uint32_t layer_id                 = 0;
    uint32_t head_id                  = 0;
    int      executed_mode            = 0;   // 0 = Dense, 1 = BS, 2 = VS

    double   dense_attn_cycles        = 0.0;
    double   attn_only_cycles         = 0.0; // Pure sparse/dense attention execution cycles
    double   exposed_pred_cycles      = 0.0; // Unhidden prediction/selection/spill stall cycles
    double   worst_fallback_exp_cyc   = 0.0; // VS worst-case 100% CRTF fallback exposed cycles
    double   total_head_cycles        = 0.0; // attn_only_cycles + exposed_pred_cycles

    double   useful_macs              = 0.0; // Exact kept QK + PV MACs
    double   executed_macs            = 0.0; // Actual MSA + PAC QK + PV MACs (incl. redundancy)
    double   pred_macs                = 0.0; // Coarse block or S&C prediction MACs

    double   pred_hbm_bytes           = 0.0;
    double   formal_hbm_bytes         = 0.0;
    double   trace_pred_hbm_bytes     = 0.0;
    double   trace_formal_hbm_bytes   = 0.0;

    // Redundancy tracking (Fig. 18a & 18b)
    double   bs_useful_blocks         = 0.0;
    double   bs_naive_blocks          = 0.0;
    double   bs_zcc_blocks            = 0.0;
    double   bs_silenus_blocks        = 0.0;

    double   vs_useful_pairs          = 0.0;
    double   vs_minf_pairs            = 0.0;
    double   vs_silenus_pairs         = 0.0;
};

// External merge-sort traffic for causal Top-p selection (Fig. 17).
inline double compute_conventional_block_pred_bytes(
    int64_t  num_bs_heads,
    double   avg_bs_density,
    uint32_t seq_len,
    uint32_t block_size = 16,
    uint32_t head_dim   = 128,
    uint32_t sram_bytes = 32 * 1024
) {
    if (num_bs_heads <= 0) return 0.0;
    const int64_t nb = (seq_len + block_size - 1U) / block_size;
    const int64_t valid_scores = nb * (nb + 1) / 2;
    const int64_t idx_bytes = (nb <= 65536) ? 2 : 4;
    const int64_t rec_bytes = ((4 + idx_bytes + 3) / 4) * 4; // 4-byte aligned sort record (8B)
    const int64_t sram_per_elem = 2 * rec_bytes;             // Ping-pong merge sort buffer (16B)
    const int64_t tile_cap = std::max<int64_t>(1, sram_bytes / sram_per_elem);
    const int64_t blk_idx_bits = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(std::max<int64_t>(2, nb)))));

    int64_t merge_weighted_elems = 0;
    int64_t out_indices = 0;
    for (int64_t r = 1; r <= nb; ++r) {
        out_indices += (9 * r + 9) / 10; // Top-p = 0.9 worst-case output
        if (r > tile_cap) {
            int64_t runs = (r + tile_cap - 1) / tile_cap;
            int64_t passes = 0;
            int64_t v = runs - 1;
            while (v > 0) { ++passes; v >>= 1; }
            merge_weighted_elems += passes * r;
        }
    }

    // Base block score generation + Version-A non-fused softmax + external Top-p merge sort
    const double base_ambs_bytes = num_bs_heads * (
        2.0 * nb * head_dim * 2.0 +
        2.0 * valid_scores * 4.0 +
        2.0 * avg_bs_density * valid_scores * (blk_idx_bits / 8.0)
    );
    const double block_map_rw = num_bs_heads * 2.0 * static_cast<double>(nb) * nb * 4.0;
    const double topp_non_fused = num_bs_heads * (
        2.0 * valid_scores * 4.0 +
        2.0 * merge_weighted_elems * rec_bytes +
        out_indices * static_cast<double>(idx_bytes) +
        (nb + 1) * 4.0
    );
    return base_ambs_bytes + block_map_rw + topp_non_fused;
}

// External full-sort traffic for standalone Top-k selection (Fig. 17).
inline double compute_standalone_topk_nonfused_bytes(
    uint32_t seq_len,
    uint32_t top_k,
    uint32_t sram_bytes = 32 * 1024
) {
    const int64_t S = seq_len;
    const int64_t idx_bytes = (S <= 65536) ? 2 : 4;
    const int64_t rec_bytes = 8; // Aligned (FP32 score + index) record
    const int64_t tile_cap  = std::max<int64_t>(1, sram_bytes / (2 * rec_bytes));
    int64_t passes = 0;
    if (S > tile_cap) {
        int64_t runs = (S + tile_cap - 1) / tile_cap;
        int64_t v = runs - 1;
        while (v > 0) { ++passes; v >>= 1; }
    }
    const double mat_w     = S * 4.0;
    const double in_r      = S * 4.0;
    const double sort_sp   = 2.0 * passes * S * rec_bytes;
    const double out_idx_w = top_k * static_cast<double>(idx_bytes);
    return mat_w + in_r + sort_sp + out_idx_w;
}

inline PredictionAblationMetrics compute_prediction_ablation(
    int64_t  num_bs_heads,
    double   avg_bs_density,
    int64_t  num_vs_heads,
    double   avg_vs_density,
    uint32_t seq_len,
    const CRTFStatsSpec& crtf,
    double   bs_exposed_pct,
    double   vs_exp_expected_pct,
    double   vs_exp_worst_pct,
    uint32_t sort_sram_bytes = 32 * 1024
) {
    PredictionAblationMetrics m{};
    const double S = static_cast<double>(seq_len);
    const int64_t nb = (seq_len + 15U) / 16U;
    const double causal_b = static_cast<double>(nb) * (nb + 1) * 0.5;
    const int64_t blk_idx_bits = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(std::max<int64_t>(2, nb)))));

    // 1. Block Heads: Conventional Top-p vs SILENUS AMBS (32 KiB SRAM)
    const double base_blk_bytes = compute_conventional_block_pred_bytes(
        num_bs_heads, avg_bs_density, seq_len, 16, 128, sort_sram_bytes);
    const double ambs_qk_mean_r  = num_bs_heads * 2.0 * nb * 128.0 * 2.0;
    const double ambs_score_rw   = num_bs_heads * 2.0 * causal_b * 4.0;
    const double ambs_sel_idx_rw = num_bs_heads * 2.0 * avg_bs_density * causal_b * (blk_idx_bits / 8.0);
    const double ambs_bytes      = ambs_qk_mean_r + ambs_score_rw + ambs_sel_idx_rw;

    m.block_baseline_topp_gb = base_blk_bytes / 1e9;
    m.block_silenus_ambs_gb  = ambs_bytes / 1e9;
    m.block_reduction_pct    = (base_blk_bytes > 0.0)
        ? 100.0 * (1.0 - m.block_silenus_ambs_gb / m.block_baseline_topp_gb) : 0.0;

    // 2. V/S Heads: Conventional 2-pass + full sort -> +S&C -> +S&C + CRTF
    const int64_t vs_idx_bits = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(std::max<uint32_t>(2, seq_len)))));
    const double vs_sum_rw      = num_vs_heads * 2.0 * S * 4.0;
    const double vs_max_idx_rw  = num_vs_heads * 2.0 * S * (39.0 / 8.0);
    const double vs_lists_rw    = num_vs_heads * 4.0 * avg_vs_density * S * (vs_idx_bits / 8.0);
    const double crtf_bytes     = vs_sum_rw + vs_max_idx_rw + vs_lists_rw;

    const uint32_t topk_40 = (seq_len * 2U + 4U) / 5U;
    const double two_fullsort  = num_vs_heads * 2.0 * compute_standalone_topk_nonfused_bytes(seq_len, topk_40, sort_sram_bytes);
    const double two_vec_w     = num_vs_heads * 2.0 * S * 4.0;
    const double sc_only_bytes = crtf_bytes + two_fullsort + two_vec_w;
    const double two_128q_rw   = num_vs_heads * 4.0 * 128.0 * S * 4.0;
    const double vs_base_bytes = sc_only_bytes + two_128q_rw;
    (void)crtf;

    m.vs_baseline_2pass_gb   = vs_base_bytes / 1e9;
    m.vs_plus_sc_gb          = sc_only_bytes / 1e9;
    m.vs_plus_sc_crtf_gb     = crtf_bytes / 1e9;
    m.vs_sc_reduction_pct    = (vs_base_bytes > 0.0) ? 100.0 * (1.0 - m.vs_plus_sc_gb / m.vs_baseline_2pass_gb) : 0.0;
    m.vs_crtf_reduction_pct  = (vs_base_bytes > 0.0) ? 100.0 * (1.0 - m.vs_plus_sc_crtf_gb / m.vs_baseline_2pass_gb) : 0.0;

    m.block_ambs_exposed_pct    = bs_exposed_pct;
    m.vs_crtf_expected_exp_pct  = vs_exp_expected_pct;
    m.vs_crtf_worstcase_exp_pct = vs_exp_worst_pct;
    return m;
}

inline double simulate_serial_overlap_exposed_cycles(
    const std::vector<double>& pred_stage_cycles,
    const std::vector<double>& attn_stage_cycles
) {
    if (pred_stage_cycles.empty() || pred_stage_cycles.size() != attn_stage_cycles.size()) {
        return 0.0;
    }
    double pred_ready = 0.0;
    double attn_ready = 0.0;
    double attn_sum   = 0.0;
    for (size_t i = 0; i < pred_stage_cycles.size(); ++i) {
        pred_ready += std::max(0.0, pred_stage_cycles[i]);
        const double start = std::max(pred_ready, attn_ready);
        attn_ready = start + std::max(0.0, attn_stage_cycles[i]);
        attn_sum  += std::max(0.0, attn_stage_cycles[i]);
    }
    return std::max(0.0, attn_ready - attn_sum);
}

// Simulate a Dense Attention head on 128x128 MSA + SFU + PAC Mode 6 enhancer
inline HeadExecResult simulate_dense_head(
    const SILENUSCoreSpec& spec,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t seq_len,
    uint32_t head_dim = 128,
    uint32_t msa_dim_tiles = 1
) {
    HeadExecResult r{};
    r.layer_id = layer_id;
    r.head_id  = head_id;
    r.executed_mode = 0;

    const double elem_bytes = spec.is_int8 ? 1.0 : 2.0;
    const uint64_t n_tiles = (seq_len + 127U) / 128U;
    const uint64_t causal_tiles = n_tiles * (n_tiles + 1ULL) / 2ULL;
    const double causal_pairs = static_cast<double>(seq_len) * (seq_len + 1.0) * 0.5;

    const double comp_cycles = static_cast<double>(causal_tiles) * 256.0 * msa_dim_tiles;
    const double q_bytes  = static_cast<double>(seq_len) * head_dim * elem_bytes;
    const double kv_bytes = static_cast<double>(causal_tiles) * 128.0 * 2.0 * head_dim * elem_bytes;
    const double o_bytes  = static_cast<double>(seq_len) * head_dim * 2.0 * 2.0;
    const double mem_cycles = (q_bytes + kv_bytes + o_bytes) / spec.hbm_bw_gbps;

    r.dense_attn_cycles = std::max(comp_cycles, mem_cycles);
    r.attn_only_cycles  = r.dense_attn_cycles;
    r.total_head_cycles = r.dense_attn_cycles;
    r.useful_macs       = causal_pairs * 2.0 * head_dim;
    r.executed_macs     = static_cast<double>(causal_tiles) * 128.0 * 128.0 * 2.0 * head_dim;
    r.formal_hbm_bytes  = q_bytes + kv_bytes + o_bytes;
    r.trace_formal_hbm_bytes = r.formal_hbm_bytes;
    return r;
}

// Simulate a Block-Sparse (BS) head (Fig. 9 workflow: MSA coarse score -> group AMBS/SSU -> MSA bypass)
inline HeadExecResult simulate_bs_head(
    const SILENUSCoreSpec& spec,
    const CompactHeadRecord& crec,
    uint32_t seq_len,
    uint32_t head_dim,
    const BlockHeadSchedStats* exact_ssu = nullptr,
    double density_scale = 1.0,
    uint32_t block_size_override = 16,
    uint32_t msa_dim_tiles = 1,
    const std::vector<uint32_t>* chunk_kv_fetches = nullptr
) {
    HeadExecResult r = simulate_dense_head(spec, crec.layer_id, crec.head_id, seq_len, head_dim, msa_dim_tiles);
    r.executed_mode = 1;

    const double elem_bytes = spec.is_int8 ? 1.0 : 2.0;
    const uint32_t B = block_size_override;
    const uint32_t nb = (seq_len + B - 1U) / B;
    const double causal_blocks = static_cast<double>(nb) * (nb + 1.0) * 0.5;
    const uint32_t n_chunks = std::max<uint32_t>(1U, static_cast<uint32_t>(crec.chunk_raw_blocks.size()));

    double bzr_exec_mult  = 1.095; // Regularized filled blocks / useful blocks under popcount >= 6
    double slot_step_mult = 1.185; // 8-group wave-pipelined MSA cycles / ideal cycles (Fig. 10)
    if (exact_ssu != nullptr && exact_ssu->useful_blocks > 0) {
        bzr_exec_mult  = static_cast<double>(exact_ssu->silenus_exec_blocks) / exact_ssu->useful_blocks;
        slot_step_mult = static_cast<double>(exact_ssu->msa_wave_qk_cycles * 2) /
                         (static_cast<double>(exact_ssu->useful_blocks) * 4.0);
        r.bs_useful_blocks  = static_cast<double>(exact_ssu->useful_blocks);
        r.bs_naive_blocks   = static_cast<double>(exact_ssu->naive_128_blocks);
        r.bs_zcc_blocks     = static_cast<double>(exact_ssu->zcc_blocks);
        r.bs_silenus_blocks = static_cast<double>(exact_ssu->silenus_exec_blocks);
    }

    std::vector<double> pred_stages;
    std::vector<double> attn_stages;
    pred_stages.reserve(n_chunks * 16);
    attn_stages.reserve(n_chunks * 16);

    double total_raw_blks = 0.0;
    double total_uniq_kv  = 0.0;
    double msa_coarse_score_cycles = 0.0; // Runs directly on MSA between chunks (Fig. 9)
    double hbm_spill_contention_cyc = 0.0;
    double spill_bytes = 0.0;

    const bool is_legacy_unpruned_v2_spill =
        (!crec.ambs_spills_verified && crec.chunk_spill_bytes.size() >= 2 &&
         crec.chunk_spill_bytes[0] == 256 &&
         crec.chunk_spill_bytes[1] == 65792);
    const double sram_kv_reuse_ratio =
        (exact_ssu != nullptr && exact_ssu->kv_sram_cached_blocks > 0 && exact_ssu->useful_blocks > 0 &&
         B == 16U && std::abs(density_scale - 1.0) < 1e-6)
        ? std::min(1.0, static_cast<double>(exact_ssu->kv_sram_cached_blocks) /
                        std::max(1.0, static_cast<double>(exact_ssu->useful_blocks) / 8.0))
        : 1.0;

    const double b_area_ratio = 256.0 / static_cast<double>(B * B);
    const double b_side_ratio = 16.0 / static_cast<double>(B);
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t q_blks_in_chunk = std::min<uint32_t>(2048U / B, nb - std::min<uint32_t>(nb, c * (2048U / B)));
        const uint32_t vis_kb = std::min<uint32_t>(nb, ((c + 1U) * 2048U + B - 1U) / B);
        const double causal_chunk_cb = static_cast<double>(q_blks_in_chunk) * (vis_kb - q_blks_in_chunk)
                                     + static_cast<double>(q_blks_in_chunk) * (q_blks_in_chunk + 1.0) * 0.5;
        const double max_chunk_cb = std::max(1.0, causal_chunk_cb);
        const double raw_b = std::min(max_chunk_cb,
                                      crec.chunk_raw_blocks[c] * b_area_ratio * density_scale);
        const double ukv_b = std::min(static_cast<double>(q_blks_in_chunk) * vis_kb,
                                      crec.chunk_unique_kv_blocks[c] * b_side_ratio * std::pow(density_scale, 0.78));
        total_raw_blks += raw_b;
        total_uniq_kv  += ukv_b;

        const uint32_t groups_in_chunk = std::max<uint32_t>(1U, (q_blks_in_chunk + 7U) / 8U);

        // 1. MSA coarse Q_hat * K_hat^T causal scoring for chunk c (occupies MSA before FA: chunk c, Fig. 9)
        const double coarse_macs_c = causal_chunk_cb * head_dim;
        msa_coarse_score_cycles += coarse_macs_c / spec.msa_macs_per_cycle();

        // 2. Finite 32 KiB MSS preliminary AMBS buffer spill/replay & HBM bandwidth contention (Sec. VII-D):
        //    Prefer the exported AMBS candidate overflow counts when available.
        double spill_bytes_c = 0.0;
        if (!is_legacy_unpruned_v2_spill && c < crec.chunk_spill_bytes.size() &&
            B == 16U && std::abs(density_scale - 1.0) < 1e-6) {
            spill_bytes_c = static_cast<double>(crec.chunk_spill_bytes[c]) * 1.5 * 2.0; // 4B->6B entry * (write + replay)
        } else {
            const double cap_pairs = spec.pred_sram_bytes / 6.0;
            const double prelim_pairs = raw_b * 1.38;
            spill_bytes_c = std::max(0.0, prelim_pairs - cap_pairs) * 6.0 * 2.0;
        }
        hbm_spill_contention_cyc += spill_bytes_c / spec.hbm_bw_gbps;
        spill_bytes += spill_bytes_c;

        // 3. Group-level PAC Mode 5 final AMBS filtering + SSU BZR scheduling (overlaps with MSA FA;
        //    spill HBM write/replay contention is already accounted in hbm_spill_contention_cyc above)
        const double pac_ssu_grp = (causal_chunk_cb / groups_in_chunk) / spec.pac_scores_cyc;

        // 4. Formal sparse attention on MSA + on-chip SRAM-cached selected K/V HBM transfers
        const double comp_chunk = raw_b * slot_step_mult * (static_cast<double>(B * B) / 64.0) * msa_dim_tiles
                                + 16.0; // 16-cycle systolic fill/drain once per chunk
        const double q_chunk_b  = static_cast<double>(q_blks_in_chunk * B) * head_dim * elem_bytes;
        const double sel_kv_tok = chunk_kv_fetches
            ? static_cast<double>(chunk_kv_fetches->at(c)) * B
            : (raw_b / 8.0) * sram_kv_reuse_ratio * B;
        const double kv_chunk_b = sel_kv_tok * 2.0 * head_dim * elem_bytes;
        const double o_chunk_b  = static_cast<double>(q_blks_in_chunk * B) * head_dim * 2.0;
        const double mem_chunk  = (q_chunk_b + kv_chunk_b + o_chunk_b) / spec.hbm_bw_gbps;
        const double attn_per_grp = std::max(comp_chunk, mem_chunk) / groups_in_chunk;

        for (uint32_t g = 0; g < groups_in_chunk; ++g) {
            pred_stages.push_back(pac_ssu_grp);
            attn_stages.push_back(std::max(1.0, attn_per_grp));
        }
    }

    double attn_sum = 0.0;
    for (double a : attn_stages) attn_sum += a;
    const double group_stall = simulate_serial_overlap_exposed_cycles(pred_stages, attn_stages);
    const double total_exposed = msa_coarse_score_cycles + hbm_spill_contention_cyc + group_stall;

    r.attn_only_cycles    = attn_sum;
    r.exposed_pred_cycles = total_exposed;
    r.total_head_cycles   = attn_sum + total_exposed;

    r.useful_macs   = total_raw_blks * static_cast<double>(B * B) * 2.0 * head_dim;
    r.executed_macs = total_raw_blks * bzr_exec_mult * static_cast<double>(B * B) * 2.0 * head_dim;
    r.pred_macs     = causal_blocks * head_dim;

    const int64_t blk_idx_bits = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(std::max<uint32_t>(2, nb)))));
    const double eff_dens = std::clamp(total_raw_blks / std::max(1.0, causal_blocks), 0.0, 1.0);
    r.pred_hbm_bytes = 2.0 * nb * head_dim * 2.0
                     + 2.0 * causal_blocks * 4.0
                     + 2.0 * eff_dens * causal_blocks * (blk_idx_bits / 8.0);

    double tile_causal_sum = 0.0;
    for (uint32_t t0 = 0; t0 < seq_len; t0 += 128U) {
        tile_causal_sum += std::min<uint32_t>(seq_len, t0 + 128U);
    }
    const double sel_kv_tokens = chunk_kv_fetches
        ? std::accumulate(chunk_kv_fetches->begin(), chunk_kv_fetches->end(), 0.0) * B
        : (exact_ssu != nullptr && exact_ssu->kv_sram_cached_blocks > 0 &&
                                  B == 16U && std::abs(density_scale - 1.0) < 1e-6)
        ? (static_cast<double>(exact_ssu->kv_sram_cached_blocks) * 16.0)
        : (eff_dens * tile_causal_sum);
    // On-chip 278/139 KiB MSS accumulates (m, l, O) across all K-blocks per Q-subgroup and
    // writes the final BF16 output O once to HBM (consistent with o_chunk_b in line 343).
    r.formal_hbm_bytes = static_cast<double>(seq_len) * head_dim * elem_bytes
                       + sel_kv_tokens * 2.0 * head_dim * elem_bytes
                       + static_cast<double>(seq_len) * head_dim * 2.0;

    // Read coarse Q/K and charge the AMBS candidates that spill and replay.
    // The finalized block mask is consumed on chip by the SSU.
    r.trace_pred_hbm_bytes = 2.0 * nb * head_dim * 2.0 + spill_bytes;
    r.trace_formal_hbm_bytes = r.formal_hbm_bytes;

    if (exact_ssu == nullptr) {
        r.bs_useful_blocks  = total_raw_blks;
        r.bs_naive_blocks   = total_raw_blks * 2.400;
        r.bs_zcc_blocks     = total_uniq_kv * 8.0;
        r.bs_silenus_blocks = total_raw_blks * bzr_exec_mult;
    }
    return r;
}

// Simulate a Vertical-Slash (V/S) head (Fig. 9 workflow: last_Q FA + S&C + CRTF -> MSA/PAC V/S)
inline HeadExecResult simulate_vs_head(
    const SILENUSCoreSpec& spec,
    const CRTFStatsSpec& crtf,
    const CompactHeadRecord& crec,
    uint32_t seq_len,
    uint32_t head_dim,
    const VSHeadSchedStats* exact_vs = nullptr,
    double candidate_scale = 1.0
) {
    HeadExecResult r = simulate_dense_head(spec, crec.layer_id, crec.head_id, seq_len, head_dim);
    r.executed_mode = 2;

    const double elem_bytes = spec.is_int8 ? 1.0 : 2.0;
    const double S = static_cast<double>(seq_len);
    const double causal_pairs = S * (S + 1.0) * 0.5;

    double useful_pairs = 0.0;
    double exec_pairs   = 0.0;
    double minf_pairs   = 0.0;
    double compute_cyc  = 0.0;

    if (exact_vs != nullptr && exact_vs->useful_total_pairs > 0) {
        useful_pairs = static_cast<double>(exact_vs->useful_total_pairs) * candidate_scale;
        exec_pairs   = static_cast<double>(exact_vs->silenus_total_exec) * candidate_scale;
        minf_pairs   = static_cast<double>(exact_vs->minference_pad_pairs) * candidate_scale;
        compute_cyc  = static_cast<double>(exact_vs->balanced_exec_cycles) * candidate_scale;
    } else {
        double slash_only = 0.0;
        for (int64_t st : crec.chunk_slash_only_tokens) slash_only += st;
        const double ver_pairs = static_cast<double>(crec.k_v) * (S + 1.0) * 0.5;
        useful_pairs = (ver_pairs + slash_only) * candidate_scale;
        exec_pairs   = useful_pairs * 1.420;   // SSU 14-bucket [s0, s0+128) slash fill (~0.42x redundancy)
        minf_pairs   = useful_pairs * 2.96643; // MInference tile padding (1.966x redundancy)
        compute_cyc  = (exec_pairs * 2.0 * head_dim) / spec.msa_macs_per_cycle();
    }

    r.vs_useful_pairs  = useful_pairs;
    r.vs_silenus_pairs = exec_pairs;
    r.vs_minf_pairs    = minf_pairs;

    const double eff_dens = std::clamp(useful_pairs / std::max(1.0, causal_pairs), 0.001, 1.0);
    const double exec_dens = std::clamp(exec_pairs / std::max(1.0, causal_pairs), eff_dens, 1.0);

    // Native V/S K/V HBM transfers across 128-row Q windows:
    //  - 128-wide dense slash bands stream contiguous K/V tokens at 1.0 HBM burst efficiency;
    //  - Scattered vertical columns & sparse singletons sustain ~0.85 gather burst efficiency.
    double kv_contig_tok = 0.0;
    double kv_gather_tok = 0.0;
    if (exact_vs != nullptr && exact_vs->kv_tokens_fetched > 0) {
        kv_contig_tok = static_cast<double>(exact_vs->kv_contig_tokens) * candidate_scale;
        kv_gather_tok = static_cast<double>(exact_vs->kv_gather_tokens) * candidate_scale;
    } else {
        const double tot_kv = exec_dens * causal_pairs / 128.0;
        kv_contig_tok = tot_kv * 0.65;
        kv_gather_tok = tot_kv * 0.35;
    }
    const double kv_contig_bytes = kv_contig_tok * 2.0 * head_dim * elem_bytes;
    const double kv_gather_bytes = kv_gather_tok * 2.0 * head_dim * elem_bytes;
    const double q_bytes  = S * head_dim * elem_bytes;
    const double o_bytes  = S * head_dim * 2.0;
    const double gather_burst_eff = 0.85;
    const double mem_cyc  = (q_bytes + o_bytes + kv_contig_bytes) / spec.hbm_bw_gbps
                          + kv_gather_bytes / (spec.hbm_bw_gbps * gather_burst_eff);

    // Include Fig. 9 Stage-1 exact last-128 Q full-attention + S&C reduction pass on MSA (prior to V/S execution)
    const double stage1_lastq_msa_cyc = (std::min<double>(S, static_cast<double>(spec.q_subgroup_rows)) * S * head_dim * 2.0)
                                      / spec.msa_macs_per_cycle()
                                      + S / spec.pac_scores_cyc;
    const double attn_cyc = std::max(compute_cyc, mem_cyc) + stage1_lastq_msa_cyc;
    r.attn_only_cycles = attn_cyc;

    // V/S Prediction & CRTF finite 32 KiB buffer latency model (Sec. VI-B & VII-D):
    // Normal CRTF case (99.1%): avg 488.3 candidates * 6B = 2.93 KB << 32 KiB -> hidden behind Rem_Q proj!
    const double pair_bytes = 6.0;
    const double normal_crtf_cyc = 2.0 * (crtf.avg_boundary_cands / spec.ssu_items_cyc + crtf.pac_chain_len);
    const double rem_q_proj_hide = ((S - std::min<double>(S, static_cast<double>(spec.q_subgroup_rows))) * head_dim * head_dim)
                                 / (spec.msa_macs_per_cycle() * 32.0);
    double normal_exposed = std::max(0.0, normal_crtf_cyc - rem_q_proj_hide);
    if (crec.use_scheme_b == 0) {
        normal_exposed += (static_cast<double>(spec.q_subgroup_rows) * S * head_dim) / spec.msa_macs_per_cycle();
    }

    // Worst-case CRTF full fallback (0.9% rate; Sec. VII-D stress test @ 32 KiB SRAM):
    // Reloads all Vertical & Slash S&C score-index vectors from HBM, stalls V/S schedule issue,
    // contends with formal HBM fetches across Q-windows, and runs multi-pass 3,500-candidate narrowing!
    const double max_cand_passes = std::ceil(std::log(crtf.max_boundary_cands / crtf.pac_chain_len) /
                                             std::log(0.75 * crtf.ssu_buckets)) + 1.0;
    const double full_reload_bytes = 2.0 * (2.0 * S * pair_bytes); // V + S write & reload
    const double fb_mem_stall_cyc  = full_reload_bytes / (spec.hbm_pred_bw_bpc * 0.132); // HBM bank/row conflict stall
    const double fb_pipe_stall_cyc = 2.0 * (S / (spec.pac_scores_cyc * 0.5) +
                                            max_cand_passes * (crtf.max_boundary_cands / spec.ssu_items_cyc))
                                   + attn_cyc * 0.020; // Schedule-wait pipeline bubble across 128-row windows
    const double worst_fb_exposed  = fb_mem_stall_cyc + fb_pipe_stall_cyc;

    r.worst_fallback_exp_cyc = worst_fb_exposed;
    r.exposed_pred_cycles    = (1.0 - crtf.full_fallback_rate) * normal_exposed
                             + crtf.full_fallback_rate * worst_fb_exposed;
    r.total_head_cycles      = r.attn_only_cycles + r.exposed_pred_cycles;

    r.useful_macs   = useful_pairs * 2.0 * head_dim;
    r.executed_macs = exec_pairs * 2.0 * head_dim;
    r.pred_macs     = (crec.use_scheme_b ? 1.0 : 2.0) * 128.0 * S * head_dim;

    const int64_t vs_idx_bits = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(std::max<uint32_t>(2, seq_len)))));
    r.pred_hbm_bytes = 2.0 * S * 4.0
                     + 2.0 * S * (39.0 / 8.0)
                     + 4.0 * eff_dens * S * (vs_idx_bits / 8.0);

    // On-chip MSS accumulates (m, l, O) across V/S passes per 128-row Q window and writes O once.
    r.formal_hbm_bytes = S * head_dim * elem_bytes
                       + (eff_dens * causal_pairs / 128.0) * 2.0 * head_dim * elem_bytes
                       + S * head_dim * 2.0;

    // Charge bytes from the same contiguous and gather fetches used by the cycle model.
    r.trace_pred_hbm_bytes = r.pred_hbm_bytes;
    r.trace_formal_hbm_bytes = q_bytes + o_bytes + kv_contig_bytes + kv_gather_bytes;
    return r;
}

} // namespace silenus
