#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include "baselines_sim.hpp"
#include "msa_pac_pipeline.hpp"
#include "ssu_scheduler.hpp"
#include "trace_reader.hpp"

namespace silenus {

struct BinaryAuditAggregate {
    bool     available              = false;
    uint32_t seq_len                = 0;
    size_t   num_records            = 0;
    int64_t  num_bs                 = 0;
    int64_t  num_vs                 = 0;
    double   elapsed_sec            = 0.0;
    bool     bit_transpose_verified = false;

    int64_t  bs_useful_blocks       = 0;
    int64_t  bs_diagonal_blocks     = 0;
    int64_t  bs_uniq_kv_blocks      = 0;
    int64_t  bs_naive_blocks        = 0;
    int64_t  bs_zcc_blocks          = 0;
    int64_t  bs_silenus_exec_blocks = 0;
    int64_t  bs_silenus_idle_blocks = 0;
    int64_t  bs_silenus_slot_blocks = 0;

    int64_t  vs_useful_pairs        = 0;
    int64_t  vs_minf_pairs          = 0;
    int64_t  vs_silenus_exec_pairs  = 0;

    std::vector<BlockHeadSchedStats> per_record_bs;
    std::vector<VSHeadSchedStats>    per_record_vs;
    std::vector<int>                 map_layer_head_to_rec; // [layer*32 + head] -> idx in binary
};

inline BinaryAuditAggregate run_binary_trace_audit(
    const std::string& bin_path,
    uint32_t num_layers,
    uint32_t num_q_heads,
    bool enable_tail_q_repl = true,
    uint32_t max_seq_len_crop = 0,
    bool count_causal_diagonal = false
) {
    BinaryAuditAggregate agg{};
    if (bin_path.empty()) return agg;

    const auto t0 = std::chrono::steady_clock::now();
    MmapTraceReader reader(bin_path);
    const size_t n_rec = reader.num_records();
    const uint32_t file_seq_len = reader.file_header().seq_len;
    const bool is_cropped = (max_seq_len_crop > 0U && max_seq_len_crop < file_seq_len);
    const uint32_t eff_seq_len = is_cropped ? max_seq_len_crop : file_seq_len;

    agg.available   = true;
    agg.seq_len     = eff_seq_len;
    agg.num_records = n_rec;
    agg.per_record_bs.resize(n_rec);
    agg.per_record_vs.resize(n_rec);
    agg.map_layer_head_to_rec.assign(static_cast<size_t>(num_layers) * num_q_heads, -1);

    for (size_t i = 0; i < n_rec; ++i) {
        const auto* hdr = reader.get_record_header(i);
        if (hdr->sample_id == 0 && hdr->layer_id < num_layers && hdr->head_id < num_q_heads) {
            agg.map_layer_head_to_rec[static_cast<size_t>(hdr->layer_id) * num_q_heads + hdr->head_id] =
                static_cast<int>(i);
        }
    }

    int mismatch_cnt = 0;
    int64_t bs_diagonal = 0;
    int64_t n_bs = 0, n_vs = 0;
    int64_t bs_u = 0, bs_ukv = 0, bs_n = 0, bs_z = 0, bs_ex = 0, bs_id = 0, bs_sl = 0;
    int64_t vs_u = 0, vs_m = 0, vs_ex = 0;

    #pragma omp parallel reduction(+:mismatch_cnt,bs_diagonal,n_bs,n_vs,bs_u,bs_ukv,bs_n,bs_z,bs_ex,bs_id,bs_sl,vs_u,vs_m,vs_ex)
    {
        std::vector<uint8_t> local_qmasks;
        std::vector<int32_t> crop_v, crop_s, tmp_in;
        auto subsample_prefix = [&](const int32_t* raw, uint32_t n_raw, uint32_t seq_orig,
                                    uint32_t seq_crop, int32_t keep_front, std::vector<int32_t>& out_vec) {
            tmp_in.clear();
            for (uint32_t k = 0; k < n_raw; ++k) {
                if (raw[k] >= 0 && static_cast<uint32_t>(raw[k]) < seq_crop) tmp_in.push_back(raw[k]);
            }
            std::sort(tmp_in.begin(), tmp_in.end());
            tmp_in.erase(std::unique(tmp_in.begin(), tmp_in.end()), tmp_in.end());
            const size_t target_n = std::max<size_t>(
                1U, static_cast<size_t>(std::llround(static_cast<double>(n_raw) * seq_crop / std::max<uint32_t>(1U, seq_orig))));
            if (tmp_in.size() <= target_n) {
                out_vec = tmp_in;
                return;
            }
            out_vec.clear();
            out_vec.reserve(target_n);
            size_t split = 0;
            while (split < tmp_in.size() && tmp_in[split] < keep_front && out_vec.size() + 1 < target_n) {
                out_vec.push_back(tmp_in[split]);
                ++split;
            }
            const size_t rem_need = target_n - out_vec.size();
            const size_t rem_have = tmp_in.size() - split;
            for (size_t j = 0; j < rem_need && j < rem_have; ++j) {
                const size_t pick = split + (j * rem_have) / rem_need;
                out_vec.push_back(tmp_in[pick]);
            }
        };

        #pragma omp for schedule(dynamic, 2)
        for (size_t i = 0; i < n_rec; ++i) {
            const auto* hdr = reader.get_record_header(i);
            if (hdr->sample_id != 0) continue;
            if (hdr->head_type == 0) {
                BSHeadView bv = reader.parse_bs_head(i);
                const uint32_t c_qb = is_cropped
                    ? std::min<uint32_t>(bv.meta->num_q_blocks, (eff_seq_len + 15U) / 16U)
                    : bv.meta->num_q_blocks;
                const uint32_t c_kb = is_cropped
                    ? std::min<uint32_t>(bv.meta->num_k_blocks, (eff_seq_len + 15U) / 16U)
                    : bv.meta->num_k_blocks;
                MmapTraceReader::reconstruct_bs_qmasks(bv, local_qmasks, is_cropped ? c_qb : 0U, is_cropped ? c_kb : 0U);
                BlockHeadSchedStats st = schedule_block_head_qmasks(
                    local_qmasks.data(), c_qb, c_kb, enable_tail_q_repl);
                if (!is_cropped && static_cast<uint64_t>(st.useful_blocks) != bv.meta->total_active_blocks) {
                    ++mismatch_cnt;
                }
                if (count_causal_diagonal) {
                    for (uint32_t b = 0; b < std::min(c_qb, c_kb); ++b) {
                        const uint8_t mask = local_qmasks[static_cast<size_t>(b / 8) * c_kb + b];
                        bs_diagonal += (mask >> (b % 8)) & 1U;
                    }
                }
                agg.per_record_bs[i] = st;
                ++n_bs;
                bs_u   += st.useful_blocks;
                bs_ukv += st.unique_kv_blocks;
                bs_n   += st.naive_128_blocks;
                bs_z   += st.zcc_blocks;
                bs_ex  += st.silenus_exec_blocks;
                bs_id  += st.silenus_pe_idle_blocks;
                bs_sl  += st.silenus_slot_blocks;
            } else {
                VSHeadView vv = reader.parse_vs_head(i);
                VSHeadSchedStats st{};
                if (is_cropped) {
                    subsample_prefix(vv.v_indices, vv.meta->num_v_valid, vv.hdr->seq_len, eff_seq_len, 128, crop_v);
                    subsample_prefix(vv.s_indices, vv.meta->num_s_valid, vv.hdr->seq_len, eff_seq_len, 256, crop_s);
                    st = schedule_vs_head_indices(
                        eff_seq_len,
                        crop_v.data(), static_cast<uint32_t>(crop_v.size()),
                        crop_s.data(), static_cast<uint32_t>(crop_s.size()));
                } else {
                    st = schedule_vs_head_indices(
                        vv.hdr->seq_len, vv.v_indices, vv.meta->num_v_valid, vv.s_indices, vv.meta->num_s_valid);
                }
                agg.per_record_vs[i] = st;
                ++n_vs;
                vs_u  += st.useful_total_pairs;
                vs_m  += st.minference_pad_pairs;
                vs_ex += st.silenus_total_exec;
            }
        }
    }

    agg.num_bs                 = n_bs;
    agg.num_vs                 = n_vs;
    agg.bit_transpose_verified = (mismatch_cnt == 0);
    agg.bs_useful_blocks       = bs_u;
    agg.bs_diagonal_blocks     = bs_diagonal;
    agg.bs_uniq_kv_blocks      = bs_ukv;
    agg.bs_naive_blocks        = bs_n;
    agg.bs_zcc_blocks          = bs_z;
    agg.bs_silenus_exec_blocks = bs_ex;
    agg.bs_silenus_idle_blocks = bs_id;
    agg.bs_silenus_slot_blocks = bs_sl;
    agg.vs_useful_pairs        = vs_u;
    agg.vs_minf_pairs          = vs_m;
    agg.vs_silenus_exec_pairs  = vs_ex;

    const auto t1 = std::chrono::steady_clock::now();
    agg.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return agg;
}

struct FullModelSimResult {
    std::string policy_name;       // "Dense", "Sparse", "Hybrid"
    SILENUSCoreSpec core;
    uint32_t    seq_len            = 131072;

    double      proj_qkv_gb        = 0.0;
    double      pred_gb            = 0.0;
    double      formal_gb          = 0.0;
    double      trace_pred_gb      = 0.0;
    double      trace_formal_gb    = 0.0;
    double      useful_compute_pct = 0.0;
    double      prediction_compute_pct = 0.0;

    double      dense_attn_cycles  = 0.0;
    double      attn_only_cycles   = 0.0;
    double      exposed_pred_cyc   = 0.0;
    double      total_attn_cycles  = 0.0;  // attn_only + exposed_pred
    double      proj_all_cycles    = 0.0;  // Q/K/V + W_O on MSA
    double      gpu_ffn_other_sec  = 0.0;
    double      e2e_prefill_sec    = 0.0;

    double      raw_compute_pct    = 100.0;

    double      bs_attn_cycles     = 0.0;
    double      bs_exposed_cyc     = 0.0;
    double      vs_attn_cycles     = 0.0;
    double      vs_exposed_cyc     = 0.0;
    double      vs_worst_fb_cyc    = 0.0;

    int64_t     num_bs_heads       = 0;
    int64_t     num_vs_heads       = 0;
    double      avg_bs_density     = 0.0;
    double      avg_vs_density     = 0.0;
};

enum class ExecPolicy { Dense, Sparse, Hybrid };

inline FullModelSimResult simulate_silenus_model(
    const SILENUSCoreSpec& core,
    const CRTFStatsSpec& crtf,
    const HostGPURooflineSpec& gpu,
    const CompactModelTrace& tr,
    ExecPolicy policy,
    const BinaryAuditAggregate* bin_audit = nullptr,
    double bs_density_scale = 1.0,
    double vs_cand_scale    = 1.0,
    uint32_t block_size_ovr = 16
) {
    FullModelSimResult out{};
    out.core = core;
    out.seq_len = tr.seq_len;
    out.policy_name = (policy == ExecPolicy::Dense) ? "Dense"
                    : (policy == ExecPolicy::Sparse ? "Sparse" : "Hybrid");

    const size_t total_heads = tr.heads.size();
    std::vector<HeadExecResult> hres(total_heads);

    #pragma omp parallel for schedule(dynamic, 8)
    for (size_t idx = 0; idx < total_heads; ++idx) {
        const auto& crec = tr.heads[idx];
        const bool force_dense = (policy == ExecPolicy::Dense) ||
            (policy == ExecPolicy::Hybrid && (crec.layer_id < 5U || crec.layer_id == tr.num_layers - 1U)) ||
            (crec.kind == 0);

        if (force_dense) {
            hres[idx] = simulate_dense_head(core, crec.layer_id, crec.head_id, tr.seq_len, tr.head_dim);
        } else if (crec.kind == 1) {
            const BlockHeadSchedStats* exact_bs = nullptr;
            if (bin_audit && bin_audit->available && bin_audit->seq_len == tr.seq_len && block_size_ovr == 16U) {
                int r_id = bin_audit->map_layer_head_to_rec[idx];
                if (r_id >= 0) exact_bs = &bin_audit->per_record_bs[r_id];
            }
            hres[idx] = simulate_bs_head(core, crec, tr.seq_len, tr.head_dim, exact_bs, bs_density_scale, block_size_ovr);
        } else {
            const VSHeadSchedStats* exact_vs = nullptr;
            if (bin_audit && bin_audit->available && bin_audit->seq_len == tr.seq_len) {
                int r_id = bin_audit->map_layer_head_to_rec[idx];
                if (r_id >= 0) exact_vs = &bin_audit->per_record_vs[r_id];
            }
            hres[idx] = simulate_vs_head(core, crtf, crec, tr.seq_len, tr.head_dim, tr.hidden_size, exact_vs, vs_cand_scale);
        }
    }

    double dense_macs_sum = 0.0;
    double useful_macs_sum = 0.0;
    double exec_macs_sum  = 0.0;
    double pred_macs_sum  = 0.0;
    double bs_useful_macs = 0.0, bs_dense_macs = 0.0;
    double vs_useful_macs = 0.0, vs_dense_macs = 0.0;

    for (const auto& r : hres) {
        out.dense_attn_cycles += r.dense_attn_cycles;
        out.attn_only_cycles  += r.attn_only_cycles;
        out.exposed_pred_cyc  += r.exposed_pred_cycles;
        out.total_attn_cycles += r.total_head_cycles;
        out.pred_gb           += r.pred_hbm_bytes / 1e9;
        out.formal_gb         += r.formal_hbm_bytes / 1e9;

        const double head_causal_macs = static_cast<double>(tr.seq_len) * (tr.seq_len + 1.0) * tr.head_dim;
        dense_macs_sum += head_causal_macs;
        useful_macs_sum += r.useful_macs;
        exec_macs_sum  += r.executed_macs;
        out.trace_pred_gb += r.trace_pred_hbm_bytes / 1e9;
        out.trace_formal_gb += r.trace_formal_hbm_bytes / 1e9;
        pred_macs_sum  += r.pred_macs;

        if (r.executed_mode == 1) {
            ++out.num_bs_heads;
            out.bs_attn_cycles += r.attn_only_cycles;
            out.bs_exposed_cyc += r.exposed_pred_cycles;
            bs_useful_macs     += r.useful_macs;
            bs_dense_macs      += head_causal_macs;
        } else if (r.executed_mode == 2) {
            ++out.num_vs_heads;
            out.vs_attn_cycles  += r.attn_only_cycles;
            out.vs_exposed_cyc  += r.exposed_pred_cycles;
            out.vs_worst_fb_cyc += r.worst_fallback_exp_cyc;
            vs_useful_macs      += r.useful_macs;
            vs_dense_macs       += head_causal_macs;
        }
    }

    out.avg_bs_density = (bs_dense_macs > 0.0) ? (bs_useful_macs / bs_dense_macs) : 0.0;
    out.avg_vs_density = (vs_dense_macs > 0.0) ? (vs_useful_macs / vs_dense_macs) : 0.0;

    compute_qkv_and_o_projections(
        tr, out.num_bs_heads, core.msa_macs_per_cycle(), core.hbm_bw_gbps, out.proj_qkv_gb, out.proj_all_cycles);
    out.useful_compute_pct = 100.0 * useful_macs_sum / std::max(1.0, dense_macs_sum);
    out.prediction_compute_pct = 100.0 * pred_macs_sum / std::max(1.0, dense_macs_sum);
    out.raw_compute_pct = 100.0 * (exec_macs_sum + pred_macs_sum) / std::max(1.0, dense_macs_sum);

    out.gpu_ffn_other_sec = compute_host_gpu_latency_sec(gpu, tr, /*host_q_o=*/false, /*host_kv=*/false);
    out.e2e_prefill_sec   = out.gpu_ffn_other_sec + (out.total_attn_cycles + out.proj_all_cycles) / 1e9;
    return out;
}

// Return whether the v3 binary verified the compact AMBS spill counts.
inline bool validate_figure_binary(const std::string& binary, const CompactModelTrace& tr,
                                   bool verify_v3_ambs_spills = false) {
    MmapTraceReader reader(binary);
    const auto& header = reader.file_header();
    const bool verify_spills = verify_v3_ambs_spills && header.version == 3U;
    if (header.seq_len != tr.seq_len || header.num_layers != tr.num_layers ||
        header.num_q_heads != tr.num_q_heads || header.num_kv_heads != tr.num_kv_heads ||
        reader.num_records() != tr.heads.size()) {
        throw std::runtime_error("Compact and binary trace headers disagree");
    }
    std::vector<bool> seen(tr.heads.size());
    for (size_t i = 0; i < reader.num_records(); ++i) {
        const auto& rec = *reader.get_record_header(i);
        if (rec.sample_id || rec.layer_id >= tr.num_layers || rec.head_id >= tr.num_q_heads ||
            rec.seq_len != tr.seq_len || rec.head_type > 1U) {
            throw std::runtime_error("Invalid binary head record");
        }
        const size_t index = static_cast<size_t>(rec.layer_id) * tr.num_q_heads + rec.head_id;
        if (seen[index] || tr.heads[index].kv_head != rec.kv_head_id ||
            tr.heads[index].kind != static_cast<int>(rec.head_type) + 1) {
            throw std::runtime_error("Duplicate or inconsistent binary head record");
        }
        if (verify_spills && rec.head_type == 0U) {
            const auto& spills = tr.heads[index].chunk_spill_bytes;
            constexpr size_t histogram_bins = 9;
            const size_t spill_end = sizeof(BSHeadMeta) + (histogram_bins + spills.size()) * sizeof(uint32_t);
            if (rec.payload_bytes < spill_end) {
                throw std::runtime_error("Truncated binary AMBS spill data");
            }
            const auto bs = reader.parse_bs_head(i);
            if (bs.meta->popcount_hist_bins != histogram_bins || bs.meta->num_ambs_chunks != spills.size() ||
                !std::equal(spills.begin(), spills.end(), bs.chunk_spill_bytes)) {
                throw std::runtime_error("Compact and binary AMBS spill counts disagree");
            }
        }
        seen[index] = true;
    }
    return verify_spills;
}

} // namespace silenus
