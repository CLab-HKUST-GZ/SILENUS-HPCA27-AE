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


} // namespace silenus
