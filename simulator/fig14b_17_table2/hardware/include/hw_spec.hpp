#pragma once
#include <cstdint>
#include <string>

namespace silenus {

// ============================================================================
// Hardware Platform & Microarchitectural Specification (TSMC 28 nm @ 1.0 GHz)
// ----------------------------------------------------------------------------
// Models the synthesized SILENUS accelerator substrate (16-bit BF16/FP16 and
// INT8 modes), the host GPU (NVIDIA A100-SXM4-80GB), and the empirical
// Calibrated Runtime-Threshold Filtering (CRTF) operating parameters.
//
// Array dimensions and storage capacities define peak hardware rates.
// Timing and traffic models also include workload and scheduling assumptions.
// ============================================================================

struct SILENUSCoreSpec {
    // Identification and operating clock (1.0 GHz => 1 cycle = 1.0 ns)
    std::string name             = "SILENUS-16b";
    bool        is_int8          = false;
    double      clock_ghz        = 1.0;

    // ------------------------------------------------------------------------
    // Step 1: Main Systolic Array (MSA)
    // 128 x 128 PE array partitioned along each column into 8 bypassable
    // 16-row PE groups (G0..G7).
    // ------------------------------------------------------------------------
    uint32_t    msa_rows         = 128;
    uint32_t    msa_cols         = 128;
    uint32_t    msa_pe_groups    = 8;          // 8 groups of (16 rows x 128 cols)
    uint32_t    block_size       = 16;         // Native 16x16 sparse block granularity
    uint32_t    q_subgroup_rows  = 128;        // 8 * 16 = 128 Q-tokens per MSA subgroup
    uint32_t    q_chunk_rows     = 2048;       // 128 Q-blocks = 2048 Q-tokens per AMBS chunk
    uint32_t    bypass_cycles    = 1;          // 1-cycle bypass hop across an inactive 16-row group
    uint32_t    group_gemm_cyc   = 16;         // 16 cycles per 16x16x128 QK^T or PV group GEMM

    // ------------------------------------------------------------------------
    // Step 2: Polymorphic Attention Core (PAC)
    // Auxiliary 1 x 128 reconfigurable PE row supporting Modes 1..6.
    // ------------------------------------------------------------------------
    uint32_t    pac_lanes        = 128;
    uint32_t    pac_topk_chain   = 128;        // Mode 2: L=128 streaming top-k selector length
    double      pac_topk_rate    = 1.0;        // Mode 2 input rate in candidates per cycle.
    uint32_t    pac_sparse_cyc   = 2;          // Mode 3: 1 cycle QK + 1 cycle PV per sparse slash pair
    double      pac_scores_cyc   = 16.0;       // Mode 1/4: streamed score reduction throughput
    double      pac_filter_cyc   = 32.0;       // Mode 5: AMBS row filtering throughput

    // ------------------------------------------------------------------------
    // Step 3: Special Function Unit (SFU)
    // Online softmax rescaling units (129 EXP + 129 DIV lanes).
    // ------------------------------------------------------------------------
    uint32_t    sfu_exp_units    = 129;
    uint32_t    sfu_div_units    = 129;

    // ------------------------------------------------------------------------
    // Step 4: Sparse Scheduler Unit (SSU)
    // 14-bucket CRTF/slash-density histograms and BZR work queues.
    // ------------------------------------------------------------------------
    uint32_t    ssu_buckets      = 14;
    uint32_t    ssu_sched_group  = 128;        // 128 K-blocks per scheduling region
    double      ssu_items_cyc    = 16.0;       // SSU interval/bucket scan rate (items/cycle)

    // ------------------------------------------------------------------------
    // Step 5: Multi-Phase SRAM Scratchpad (MSS) & Off-Chip HBM Interface
    // ------------------------------------------------------------------------
    uint32_t    total_sram_kb     = 278;        // Total SRAM in KiB (278 BF16, 139 INT8).
    uint32_t    pred_sram_bytes   = 32 * 1024;  // Prediction workspace in bytes (16 KiB in INT8).
    double      hbm_bw_gbps       = 512.0;      // Peak aggregate HBM bandwidth in GB/s (512 B/cycle at 1 GHz).
    double      hbm_contig_eff    = 0.92;       // Fraction of peak bandwidth for contiguous transfers.
    double      hbm_gather_eff    = 0.85;       // Fraction of peak bandwidth for scattered token K/V reads.
    double      hbm_pred_bw_bpc   = 64.0;       // Prediction channel budget in bytes per cycle.
    double      hbm_fallback_eff  = 0.78;      // Fraction of prediction bandwidth for CRTF fallback transfers.

    // ------------------------------------------------------------------------
    // Step 6: Synthesized TSMC 28 nm Silicon Area (mm^2) & Power (W) (Table III)
    // ------------------------------------------------------------------------
    double      area_msa_mm2     = 22.155;
    double      area_pac_mm2     = 0.291;
    double      area_sfu_mm2     = 1.107;
    double      area_sram_mm2    = 0.508;
    double      area_others_mm2  = 0.026;

    double      power_msa_w      = 9.823;
    double      power_pac_w      = 0.157;
    double      power_sfu_w      = 0.739;
    double      power_sram_w     = 0.137;
    double      power_others_w   = 0.018;

    // Conventional unmodified 128x128 Dense Systolic Array reference (Table IV)
    double      dense_sa_mm2     = 20.908;
    double      dense_sa_power_w = 9.035;
    double      dense_ctrl_pwr_w = 0.105;      // Baseline SA controller & clock-tree power

    // Derived peak MSA MACs per cycle (128 * 128 = 16,384 MACs/cycle)
    double msa_macs_per_cycle() const {
        return static_cast<double>(msa_rows) * static_cast<double>(msa_cols);
    }

    double total_area_mm2() const {
        return area_msa_mm2 + area_pac_mm2 + area_sfu_mm2 + area_sram_mm2 + area_others_mm2;
    }
    double datapath_area_mm2() const {
        return area_msa_mm2 + area_pac_mm2 + area_sfu_mm2 + area_others_mm2;
    }
    double total_power_w() const {
        return power_msa_w + power_pac_w + power_sfu_w + power_sram_w + power_others_w;
    }

    static SILENUSCoreSpec make_16b() {
        return SILENUSCoreSpec{};
    }

    static SILENUSCoreSpec make_int8() {
        SILENUSCoreSpec s;
        s.name            = "SILENUS-INT8";
        s.is_int8         = true;
        s.total_sram_kb   = 139;
        s.pred_sram_bytes = 16 * 1024;
        s.area_msa_mm2    = 6.165;
        s.area_pac_mm2    = 0.069;
        s.area_sfu_mm2    = 0.542;
        s.area_sram_mm2   = 0.289;
        s.area_others_mm2 = 0.026;
        s.power_msa_w     = 4.237;
        s.power_pac_w     = 0.052;
        s.power_sfu_w     = 0.219;
        s.power_sram_w    = 0.069;
        s.power_others_w  = 0.018;
        s.dense_sa_mm2    = 5.372;
        s.dense_sa_power_w = 4.202;
        return s;
    }
};

// ============================================================================
// Shared-Memory Host GPU Roofline Specification (NVIDIA A100-SXM4-80GB)
// ============================================================================

struct HostGPURooflineSpec {
    std::string name                = "NVIDIA-A100-80GB";
    uint32_t    num_sms             = 108;      // 108 Streaming Multiprocessors on A100
    uint64_t    l2_cache_bytes      = 40ULL * 1024ULL * 1024ULL; // 40 MiB shared L2 cache
    double      peak_bf16_tflops    = 312.0;
    double      sustained_gemm_eff  = 0.89;     // Sustained cuBLASLt efficiency on large prefill GEMMs
    double      peak_hbm_gbps       = 2039.0;
    double      sustained_hbm_eff   = 0.84;     // Sustained HBM2e streaming efficiency

    double gemm_latency_sec(double flops, double bytes) const {
        double t_comp = flops / (peak_bf16_tflops * 1e12 * sustained_gemm_eff);
        double t_mem  = bytes / (peak_hbm_gbps * 1e9 * sustained_hbm_eff);
        return (t_comp > t_mem) ? t_comp : t_mem;
    }
};

// ============================================================================
// Calibrated Runtime-Threshold Filtering (CRTF) Empirical Statistics
// ============================================================================

struct CRTFStatsSpec {
    double      full_fallback_rate  = 0.009;    // 0.9% full HBM score-vector reload rate
    double      avg_boundary_cands  = 488.3;    // Mean boundary candidates entering PAC Mode 2
    double      max_boundary_cands  = 3500.0;   // Worst-case boundary candidates in fallback stress
    uint32_t    pac_chain_len       = 128;      // L = 128 streaming top-k comparator chain
    uint32_t    ssu_buckets         = 14;       // 14 score histogram intervals
    uint32_t    sram_bytes          = 32 * 1024;// 32 KiB on-chip candidate buffer capacity
};

} // namespace silenus
