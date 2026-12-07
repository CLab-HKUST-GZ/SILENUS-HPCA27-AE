#pragma once
#include "hw_spec.hpp"
#include "trace_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace silenus {

// ============================================================================
// Optional 1-Sample Measured Sparsity Loader
// ----------------------------------------------------------------------------
// Loads measured attention densities for matched-sample comparisons
// across sequence lengths.
// ============================================================================

struct BucketMeasuredSparsity {
    bool   valid                        = false;
    double silenus_attn_pct             = 0.0;
    double minference_attn_pct          = 0.0;
    double xattention_attn_pct          = 0.0;
    double prism_attn_pct               = 0.0;
};

struct MeasuredSparsitySummary {
    bool                   loaded = false;
    BucketMeasuredSparsity b4k{};
    BucketMeasuredSparsity b64k{};
    BucketMeasuredSparsity b128k{};

    static double extract_json_num(const std::string& sub, const std::string& key, double def_val) {
        const std::string pat = "\"" + key + "\"";
        size_t pos = sub.find(pat);
        if (pos == std::string::npos) return def_val;
        pos = sub.find(':', pos + pat.size());
        if (pos == std::string::npos) return def_val;
        ++pos;
        while (pos < sub.size() && (sub[pos] == ' ' || sub[pos] == '\t' || sub[pos] == '\n')) ++pos;
        try {
            return std::stod(sub.substr(pos));
        } catch (...) {
            return def_val;
        }
    }

    static BucketMeasuredSparsity parse_bucket_section(const std::string& json, const std::string& bucket_key) {
        BucketMeasuredSparsity b{};
        const std::string bpat = "\"" + bucket_key + "\"";
        size_t p0 = json.find(bpat);
        if (p0 == std::string::npos) return b;
        size_t p_dens = json.find("\"densities_pct\"", p0);
        if (p_dens == std::string::npos) return b;
        size_t brace0 = json.find('{', p_dens);
        size_t brace1 = (brace0 != std::string::npos) ? json.find('}', brace0) : std::string::npos;
        if (brace0 == std::string::npos || brace1 == std::string::npos) return b;

        const std::string sec = json.substr(brace0, brace1 - brace0 + 1);
        b.valid                     = true;
        b.silenus_attn_pct          = extract_json_num(sec, "SILENUS_attn_only", 0.0);
        b.minference_attn_pct       = extract_json_num(sec, "MInference_attn_only", 0.0);
        b.xattention_attn_pct       = extract_json_num(sec, "XAttention_attn_only", 0.0);
        b.prism_attn_pct            = extract_json_num(sec, "PRISM_attn_only", 0.0);
        return b;
    }

    static MeasuredSparsitySummary load_from_json(const std::string& path) {
        MeasuredSparsitySummary s{};
        if (path.empty()) return s;
        std::ifstream ifs(path);
        if (!ifs) return s;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string txt = oss.str();
        s.b4k   = parse_bucket_section(txt, "4096");
        s.b64k  = parse_bucket_section(txt, "65536");
        s.b128k = parse_bucket_section(txt, "131072");
        s.loaded = (s.b4k.valid || s.b64k.valid || s.b128k.valid);
        return s;
    }

    const BucketMeasuredSparsity* for_seq_len(uint32_t seq_len) const {
        if (!loaded) return nullptr;
        if (seq_len <= 8192U) return b4k.valid ? &b4k : nullptr;
        if (seq_len <= 70000U) return b64k.valid ? &b64k : nullptr;
        return b128k.valid ? &b128k : nullptr;
    }
};

// ============================================================================
// Resource-Normalized Baseline Accelerator Models & Shared-Memory GPU E2E Model
// Common Platform: TSMC 28 nm @ 1.0 GHz, Matched SRAM (278/139 KB), 512 GB/s HBM
// ============================================================================

struct AcceleratorEvalSummary {
    std::string name;
    bool        is_int8                  = false;
    uint32_t    seq_len                  = 131072;

    // Hardware cost (Table IV)
    double      area_mm2                 = 0.0;
    double      power_w                  = 0.0;

    // Computation & Off-Chip Memory Traffic (Fig. 14a)
    double      raw_compute_pct_vs_dense = 100.0;
    double      proj_hbm_gb              = 0.0;
    double      pred_hbm_gb              = 0.0;
    double      formal_hbm_gb            = 0.0;
    double      total_hbm_gb             = 0.0;

    // Accelerator Kernel & Pipeline Cycles @ 1.0 GHz (Table II & Fig. 15)
    double      dense_mode_cycles        = 0.0;
    double      sparse_attn_cycles       = 0.0;
    double      accel_proj_cycles        = 0.0;

    // Shared-Memory A100 Host GPU + Accelerator E2E Prefill Latency (Fig. 14b, Sec. VII-C3)
    double      gpu_ffn_other_sec        = 0.0;
    double      accel_total_sec          = 0.0;
    double      e2e_prefill_sec          = 0.0;
};

// Shared-Memory Host GPU (A100-80GB) FFN + Norms + Optional Host Projections Latency
inline double compute_host_gpu_latency_sec(
    const HostGPURooflineSpec& gpu,
    const CompactModelTrace& tr,
    bool host_runs_q_o_proj,
    bool host_runs_kv_proj
) {
    const double S    = static_cast<double>(tr.seq_len);
    const double L    = static_cast<double>(tr.num_layers);
    const double D    = static_cast<double>(tr.hidden_size);
    const double D_ff = static_cast<double>(tr.intermediate_size);
    const double D_kv = static_cast<double>(tr.num_kv_heads * tr.head_dim);

    const double ffn_flops = L * (6.0 * S * D * D_ff);
    const double ffn_bytes = L * (3.0 * D * D_ff + 4.0 * S * D + 3.0 * S * D_ff) * 2.0;
    double t_sec = gpu.gemm_latency_sec(ffn_flops, ffn_bytes);

    const double norm_rope_bytes = L * (10.0 * S * D * 2.0);
    t_sec += norm_rope_bytes / (gpu.peak_hbm_gbps * 1e9 * gpu.sustained_hbm_eff);

    if (host_runs_q_o_proj) {
        const double qo_flops = L * (4.0 * S * D * D);
        const double qo_bytes = L * (2.0 * D * D + 4.0 * S * D) * 2.0;
        t_sec += gpu.gemm_latency_sec(qo_flops, qo_bytes);
    }
    if (host_runs_kv_proj) {
        const double kv_flops = L * (4.0 * S * D * D_kv);
        const double kv_bytes = L * (2.0 * D * D_kv + 2.0 * S * (D + D_kv)) * 2.0;
        t_sec += gpu.gemm_latency_sec(kv_flops, kv_bytes);
    }
    return t_sec;
}

inline void compute_qkv_and_o_projections(
    const CompactModelTrace& tr,
    int64_t num_bs_heads,
    double  macs_per_cycle,
    double  hbm_bw_gbps,
    double& out_qkv_gb,
    double& out_all_proj_cycles
) {
    const double S    = static_cast<double>(tr.seq_len);
    const double L    = static_cast<double>(tr.num_layers);
    const double D    = static_cast<double>(tr.hidden_size);
    const double D_kv = static_cast<double>(tr.num_kv_heads * tr.head_dim);
    const double nb   = std::ceil(S / 16.0);

    const double x_read    = L * 3.0 * S * D * 2.0;
    const double w_qkv_r   = L * (D * D + 2.0 * D * D_kv) * 2.0;
    const double qkv_write = L * S * (D + 2.0 * D_kv) * 2.0;
    const double mean_qk_w = static_cast<double>(num_bs_heads) * 2.0 * nb * tr.head_dim * 2.0;
    const double qkv_bytes = x_read + w_qkv_r + qkv_write + mean_qk_w;
    out_qkv_gb = qkv_bytes / 1e9;

    const double wo_bytes  = L * (2.0 * S * D + D * D) * 2.0;
    const double qkv_macs  = L * S * (D * D + 2.0 * D * D_kv);
    const double wo_macs   = L * S * (D * D);

    const double qkv_cyc = std::max(qkv_macs / macs_per_cycle, qkv_bytes / hbm_bw_gbps);
    const double wo_cyc  = std::max(wo_macs / macs_per_cycle, wo_bytes / hbm_bw_gbps);
    out_all_proj_cycles = qkv_cyc + wo_cyc;
}

// ============================================================================
// Software-Only Sparse Baselines (MInference, XAttention, PRISM - Fig. 14a)
// ============================================================================

inline AcceleratorEvalSummary simulate_software_sparse_baseline(
    const std::string& method_name,
    const CompactModelTrace& tr,
    const HostGPURooflineSpec& gpu,
    double measured_attn_density_pct
) {
    AcceleratorEvalSummary res{};
    res.name    = method_name;
    res.is_int8 = false;
    res.seq_len = tr.seq_len;

    const double S    = static_cast<double>(tr.seq_len);
    const double L    = static_cast<double>(tr.num_layers);
    const double D    = static_cast<double>(tr.hidden_size);
    const double Hq   = static_cast<double>(tr.num_q_heads);
    const double Hkv  = static_cast<double>(tr.num_kv_heads);
    const double dh   = static_cast<double>(tr.head_dim);
    const double Dkv  = Hkv * dh;
    const bool is_short = (tr.seq_len <= 8192U);

    // Prediction is accounted separately by the Figure 14(a) replay.
    res.raw_compute_pct_vs_dense = std::min(100.0, measured_attn_density_pct);

    // Off-chip memory traffic (QKV projection + metadata/prediction + formal attention):
    const double qkv_bytes = L * (3.0 * S * D + (D * D + 2.0 * D * Dkv) + S * (D + 2.0 * Dkv)) * 2.0;
    const double nb16      = std::ceil(S / 16.0);
    const double causal_b  = nb16 * (nb16 + 1.0) * 0.5;
    // Conventional block/2-pass index prediction traffic: pooled Q/K read (2 * nb16 * dh * 2B)
    // plus FP32 block score write (4B) and FP16 threshold/mask readback (2B) per causal block.
    const double pred_bytes = L * Hq * (2.0 * nb16 * dh * 2.0 + causal_b * (4.0 + 2.0));

    double tile_causal_sum = 0.0;
    for (uint32_t t0 = 0; t0 < tr.seq_len; t0 += 128U) {
        tile_causal_sum += std::min<uint32_t>(tr.seq_len, t0 + 128U);
    }
    // Host A100 GPU (108 SMs, 40 MiB L2) GQA sibling-head KV L2 hit factor derived from
    // gqa_ratio = Hq / Hkv and SM wave residency: max coalescing across sibling heads is
    // sqrt(gqa_ratio / 2) (= sqrt(2) for GQA=4), ramping smoothly once tile count exceeds SMs.
    const double gqa_ratio    = Hq / std::max(1.0, Hkv);
    const double n_tiles128   = std::ceil(S / 128.0);
    const double max_gqa_hit  = std::sqrt(0.5 * gqa_ratio);
    const double wave_res     = (n_tiles128 > gpu.num_sms)
        ? ((n_tiles128 - gpu.num_sms) / (n_tiles128 + gpu.num_sms))
        : 0.0;
    double kv_l2_eff = 1.0 + (max_gqa_hit - 1.0) * wave_res;
    if (is_short && method_name == "MInference") {
        // MInference gathers Vertical and Slash token lists separately on 64-row blocks before
        // union deduplication, incurring 1/(gqa_ratio + 2) = 1/6 duplicate KV cacheline fetches.
        kv_l2_eff = 1.0 / (1.0 + 1.0 / (gqa_ratio + 2.0));
    }
    const double formal_dens = measured_attn_density_pct / 100.0;
    const double formal_bytes = L * Hq * (
        S * dh * 2.0 + (formal_dens * tile_causal_sum / kv_l2_eff) * 2.0 * dh * 2.0 + S * dh * 2.0 * 2.0
    );

    res.proj_hbm_gb   = qkv_bytes / 1e9;
    res.pred_hbm_gb   = pred_bytes / 1e9;
    res.formal_hbm_gb = formal_bytes / 1e9;
    res.total_hbm_gb  = res.proj_hbm_gb + res.pred_hbm_gb + res.formal_hbm_gb;
    return res;
}


} // namespace silenus
