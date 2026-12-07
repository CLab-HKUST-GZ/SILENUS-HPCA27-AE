#include "baselines_sim.hpp"
#include "hw_spec.hpp"
#include "msa_pac_pipeline.hpp"
#include "ssu_scheduler.hpp"
#include "trace_reader.hpp"

// ============================================================================
// Deterministic Microarchitectural Unit-Test Suite (`test_sim.cpp`)
// ----------------------------------------------------------------------------
// Verifies six hardware/software invariants prior to full trace simulation:
//   Test 1 : BZR 256-entry lookup table (`popcount >= 6` dense rule, edge-zero
//            tie-breaking, and complementary R6 + L2 single-step pairing).
//   Test 2 : 8-group wave-pipelined MSA 1-cycle bypass, same-side half-array
//            remapping (`<< 4` / `>> 4`), and two-pass Tail-Q-Repl replication.
//   Test 3 : Exact O(|V| log |S|) V/S set-algebraic pair deduplication against
//            a brute-force 2D causal mask.
//   Test 4 : SSU `[s_0, s_0 + 128)` slash-span scanner and 14-bucket dynamic
//            occupancy threshold controller (`T_occ`).
//   Test 5 : Lossless `SLNS` ABI v2 (K-packed) to ABI v3 (Q-packed) 8x8
//            bit-transpose reconstruction.
//   Test 6 : 278 KiB SRAM 3-subgroup + 4-sink-block K/V residency and exact
//            causal prefix cropping (`crop_prefix`).
// ============================================================================

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace silenus;

static void test_bzr_paper_examples() {
    const auto& bzr = BZRTable::instance();

    // Bucket encoding: 0=Empty, 1=Dense/FullSpan, 2..8=R1..R7, 9..15=L1..L7
    // Paper Sec. VI-D & Fig. 10 example 1: "R6 Q_mask: 11000000" -> Q0, Q1 active => 0b00000011
    const auto& r6 = bzr.lut[0b00000011];
    assert(r6.cls == 7);          // R6 (1 + 6)
    assert(r6.filled_ones == 2);  // Q0, Q1

    // Paper Sec. VI-D & Fig. 10 example 2: "L2 Q_mask: 00111111" -> Q2..Q7 active => 0b11111100 (pop=6)
    const auto& l2 = bzr.lut[0b11111100];
    assert(l2.cls == 10);         // L2 (8 + 2), pairs directly with R6!
    assert(l2.filled_ones == 6);  // Q2..Q7

    // Paper Sec. VI-D example 3: "00011110 is classified as L3 and executed as 00011111" -> 0b01111000
    const auto& l3 = bzr.lut[0b01111000];
    assert(l3.cls == 11);         // L3 (8 + 3)
    assert(l3.popcnt == 4);
    assert(l3.filled_ones == 5);  // Executed as Q3..Q7 = 5 blocks!

    // BZR classification rules (Sec. VI-D):
    // 1) "01111110" (pop=6 >= 6, lz=1, rz=1) => Dense (cls=1), no extra padding (filled=6, NOT 7!)
    const auto& d6 = bzr.lut[0b01111110];
    assert(d6.cls == 1);
    assert(d6.filled_ones == 6);

    // 2) "10000001" (pop=2 < 6, lz=0, rz=0) => FullSpan (cls=1), internal zeros NOT inflated (filled=2!)
    const auto& sp2 = bzr.lut[0b10000001];
    assert(sp2.cls == 1);
    assert(sp2.filled_ones == 2);

    // 3) "00011000" (pop=2 < 6, lz=3, rz=3 tie => L3) => padded Q3..Q7 = 5 blocks
    const auto& tie_l3 = bzr.lut[0b00011000];
    assert(tie_l3.cls == 11);     // L3 (8 + 3)
    assert(tie_l3.filled_ones == 5);

    // 4) R6 + L2 stream pairing in schedule_block_head_qmasks -> 1 single MSA issue step (8 slot blocks)
    std::vector<uint8_t> qm(2 * 8, 0);
    qm[1 * 8 + 0] = 0b00000011;   // R6 (2 blocks)
    qm[1 * 8 + 1] = 0b11111100;   // L2 (6 blocks)
    const auto st = schedule_block_head_qmasks(qm.data(), 16, 8);
    assert(st.useful_blocks == 8);
    assert(st.silenus_exec_blocks == 8);
    assert(st.silenus_pe_idle_blocks == 0); // R6 + L2 fills all 8 PE groups with zero idle PEs!
    assert(st.msa_issue_steps == 1);
    assert(st.silenus_slot_blocks == 8);

    // 5) Solo Dense mask 0b01111110 (pop=6, lz=1, rz=1) leaves 2 edge PE groups spinning idle
    std::fill(qm.begin(), qm.end(), 0);
    qm[1 * 8 + 0] = 0b01111110;
    const auto st_d6 = schedule_block_head_qmasks(qm.data(), 16, 8);
    assert(st_d6.useful_blocks == 6);
    assert(st_d6.silenus_exec_blocks == 6);
    assert(st_d6.silenus_pe_idle_blocks == 2);

    std::cout << "[PASS] BZRTable popcount>=6 & paper examples (R6, L2, L3, Dense, tie, pairing)\n";
}

static void test_vs_set_algebra_vs_bruteforce() {
    const uint32_t S = 96;
    std::vector<int32_t> v_idx = {0, 1, 5, 17, 33, 64, 95};
    std::vector<int32_t> s_idx = {0, 1, 2, 3, 19, 48, 90};

    // Brute-force 96x96 causal boolean matrix
    int64_t bf_count = 0;
    for (int32_t q = 0; q < static_cast<int32_t>(S); ++q) {
        for (int32_t k = 0; k <= q; ++k) {
            bool in_v = std::binary_search(v_idx.begin(), v_idx.end(), k);
            bool in_s = std::binary_search(s_idx.begin(), s_idx.end(), q - k);
            if (in_v || in_s) ++bf_count;
        }
    }
    const int64_t fast_count = count_exact_vs_selected_pairs(v_idx, s_idx, S);
    assert(fast_count == bf_count);

    const auto st = schedule_vs_head_indices(S, v_idx.data(), v_idx.size(), s_idx.data(), s_idx.size());
    assert(st.useful_total_pairs == bf_count);
    assert(st.silenus_total_exec >= st.useful_total_pairs);
    std::cout << "[PASS] VS exact set-algebraic pair count == 2D brute-force (" << bf_count << " pairs)\n";
}

static void test_vs_ssu_14bucket_span_and_threshold() {
    // Verify SSU [s_0, s_0 + 128) span scanner & 14-bucket histogram threshold controller (Sec. VI-E & Fig. 13):
    //   Span 0: starts at s_0 = 2, boundary = 130 -> 15 slashes {2..16} => density = 14 => bucket 1 ([10..19])
    //   Span 1: starts at s_m = 140 (>= 130!), boundary = 268 -> singleton {140} => density = 0 => bucket 0 ([0..9])
    //   Span 2: starts at s_m = 300 (>= 268!), tail singleton {300}
    const uint32_t S = 512;
    std::vector<int32_t> v_idx = {0, 1, 2, 3, 64, 128, 256};
    std::vector<int32_t> s_idx;
    for (int d = 2; d <= 16; ++d) s_idx.push_back(d); // 15 items in [2, 130) -> density=14 -> bucket 1
    s_idx.push_back(140);                             // triggers bucket 1; new span [140, 268) singleton -> density=0
    s_idx.push_back(300);                             // triggers bucket 0; tail span [300, 428) singleton

    const auto st = schedule_vs_head_indices(S, v_idx.data(), v_idx.size(), s_idx.data(), s_idx.size());
    // Closing the two spans adds one count to bucket 1 and one to bucket 0.
    assert(st.slash_bucket_hist[1] == 1);
    assert(st.slash_bucket_hist[0] == 1);
    for (int b = 2; b < 14; ++b) assert(st.slash_bucket_hist[b] == 0);

    // Dense span 0 (15 slashes) must be filled on MSA, while singletons (140, 300) run on PAC Mode 3 unpadded!
    assert(st.silenus_msa_slash_exec > 0);
    assert(st.silenus_pac_slash_exec > 0);
    assert(st.silenus_total_exec == st.silenus_ver_exec_pairs + st.silenus_msa_slash_exec + st.silenus_pac_slash_exec);
    assert(st.kv_tokens_fetched > 0);
    std::cout << "[PASS] SSU V/S [s0, s0+128) span scanner & 14-bucket threshold controller verified\n";
}

static void test_v2_to_v3_bit_transpose() {
    // Construct a synthetic 16x16 Q-block x K-block boolean grid
    const uint16_t num_qb = 16, num_kb = 16;
    bool grid[16][16] = {};
    for (int q = 0; q < 16; ++q) {
        for (int k = 0; k <= q; ++k) {
            if (((q * 7 + k * 3) % 5) == 0) grid[q][k] = true;
        }
    }
    // Pack in v2 format (K-axis 8-bit per single Q-block)
    std::vector<uint16_t> q_arr, kg_arr;
    std::vector<uint8_t>  km_arr;
    uint32_t active = 0;
    for (uint16_t q = 0; q < num_qb; ++q) {
        for (uint16_t kg = 0; kg < 2; ++kg) {
            uint8_t m = 0;
            for (int b = 0; b < 8; ++b) {
                if (grid[q][kg * 8 + b]) {
                    m |= static_cast<uint8_t>(1U << b);
                    ++active;
                }
            }
            if (m != 0) {
                q_arr.push_back(q);
                kg_arr.push_back(kg);
                km_arr.push_back(m);
            }
        }
    }
    HeadTraceHeader hdr{0, 0, 0, 0, 0, 256, 0};
    BSHeadMeta meta{16, num_qb, num_kb, 1, static_cast<uint32_t>(km_arr.size()), active, 0, 9};
    BSHeadView view{};
    view.trace_version = 2;
    view.hdr = &hdr;
    view.meta = &meta;
    view.group_idx0 = q_arr.data();
    view.group_idx1 = kg_arr.data();
    view.group_mask8 = km_arr.data();

    std::vector<uint8_t> qmasks;
    MmapTraceReader::reconstruct_bs_qmasks(view, qmasks);
    assert(qmasks.size() == 2 * 16);

    uint32_t recovered = 0;
    for (int q = 0; q < 16; ++q) {
        for (int k = 0; k < 16; ++k) {
            bool got = (qmasks[(q / 8) * 16 + k] >> (q % 8)) & 1U;
            assert(got == grid[q][k]);
            if (got) ++recovered;
        }
    }
    assert(recovered == active);
    std::cout << "[PASS] Lossless v2->Q-axis 8x8 bit-transpose (" << recovered << " active blocks)\n";
}

static void test_msa_wave_pipelined_bypass() {
    // Verify 8-group wave-pipelined MSA bypass and complementary pairing (Fig. 10):
    // 1) Complementary set: 32x R5 (3 blks) + 32x R3 (5 blks) + 32x L4 (4 blks) + 32x L5 (3 blks) -> pairs R5+L4 & R3+L5!
    std::vector<uint8_t> qmasks(17 * 128, 0);
    for (int k = 0; k < 32; ++k)   qmasks[16 * 128 + k] = 0b00000111; // R5
    for (int k = 32; k < 64; ++k)  qmasks[16 * 128 + k] = 0b00011111; // R3
    for (int k = 64; k < 96; ++k)  qmasks[16 * 128 + k] = 0b11110000; // L4
    for (int k = 96; k < 128; ++k) qmasks[16 * 128 + k] = 0b11100000; // L5
    const auto st1 = schedule_block_head_qmasks(qmasks.data(), 17 * 8, 128);
    assert(st1.useful_blocks == 32 * (3 + 5 + 4 + 3));
    assert(st1.msa_wave_qk_cycles > 64 * 16);
    assert(st1.msa_wave_qk_cycles < 72 * 16); // 64 conflict-free pairs * 16 + pipeline drain!

    // 2) Skewed overlap set: 64x Dense (0b11111111) + 64x L2 (0b11111100):
    //    G2..G7 have 128 active blocks (2048 QK cyc), while L2 bypasses G0..G1 in 2 cycles without extra stall beyond 2048+drain!
    for (int k = 0; k < 64; ++k)   qmasks[16 * 128 + k] = 0b11111111; // Dense
    for (int k = 64; k < 128; ++k) qmasks[16 * 128 + k] = 0b11111100; // L2
    const auto st2 = schedule_block_head_qmasks(qmasks.data(), 17 * 8, 128, /*enable_tail_q_repl=*/false);
    assert(st2.msa_wave_qk_cycles >= 128 * 16);
    assert(st2.msa_wave_qk_cycles < 136 * 16); // Saturates G2..G7 at ~100% without extra lockstep bubble!

    // 3) Paper Sec. VI-D same-side half-array remapping (>> 4):
    //    64 unpaired L6 masks (0b11000000, 2 blocks on G6..G7) remap every 2nd L6 onto idle G2..G3 -> ~32*16 + drain (<< 64*16)!
    std::fill(qmasks.begin(), qmasks.end(), 0);
    for (int k = 0; k < 64; ++k) qmasks[16 * 128 + k] = 0b11000000; // 64 unpaired L6
    const auto st3 = schedule_block_head_qmasks(qmasks.data(), 17 * 8, 128, /*enable_tail_q_repl=*/false);
    assert(st3.msa_wave_qk_cycles < 40 * 16); // Half-array remapping cuts 64*16=1024 cyc in half!

    // Tail-Q-Repl can rebalance a skewed tail without changing its useful work.
    std::fill(qmasks.begin(), qmasks.end(), 0);
    for (int k = 0; k < 64; ++k) qmasks[16 * 128 + k] = 0b11111110;
    for (int k = 64; k < 128; ++k) qmasks[16 * 128 + k] = 0b11111000;
    const auto fixed = schedule_block_head_qmasks(qmasks.data(), 17 * 8, 128, /*enable_tail_q_repl=*/false);
    const auto tail = schedule_block_head_qmasks(qmasks.data(), 17 * 8, 128, /*enable_tail_q_repl=*/true);
    assert(tail.useful_blocks == fixed.useful_blocks);
    assert(tail.silenus_exec_blocks == fixed.silenus_exec_blocks);
    assert(tail.msa_wave_qk_cycles < fixed.msa_wave_qk_cycles);
    std::cout << "[PASS] Tail-Q-Repl timing and useful-work invariance\n";

    std::cout << "[PASS] 8-group wave-pipelined MSA and fixed half-array remapping ("
              << st3.msa_wave_qk_cycles << " cycles)\n";
}

static void test_sram_residency_and_causal_crop() {
    // 1) Verify 278 KiB SRAM 3-subgroup residency deduplicates shared K/V blocks (num_qb >= 1024)
    const uint32_t num_qb = 1024, num_kb = 1024;
    const uint32_t num_q_sub = num_qb / 8;
    std::vector<uint8_t> qmasks(static_cast<size_t>(num_q_sub) * num_kb, 0);
    for (uint32_t qs = 0; qs < num_q_sub; ++qs) {
        // Every subgroup hits initial sink k=0..3 and chunk-bounded shared column k=8*(qs/3)
        for (uint32_t k = 0; k < 4 && k <= qs * 8; ++k) qmasks[qs * num_kb + k] = 0xFF;
        const uint32_t shared_k = (qs / 3U) * 8U;
        if (shared_k < num_kb) qmasks[qs * num_kb + shared_k] = 0xFF;
    }
    const auto st = schedule_block_head_qmasks(qmasks.data(), num_qb, num_kb);
    assert(st.kv_sram_cached_blocks > 0);
    assert(st.kv_sram_cached_blocks < st.unique_kv_blocks / 2);

    // 2) Verify CompactModelTrace::crop_prefix(65536) preserves exact causal chunks 0..31 without 1.35x inflation
    CompactModelTrace tr;
    tr.seq_len = 131072;
    tr.num_chunks = 64;
    CompactHeadRecord h;
    h.kind = 1;
    h.raw_density = 0.25;
    h.chunk_spill_bytes.assign(64, 128);
    h.chunk_raw_blocks.resize(64);
    h.chunk_unique_kv_blocks.resize(64);
    for (uint32_t c = 0; c < 64; ++c) {
        h.chunk_raw_blocks[c] = 1000 + c * 100;
        h.chunk_unique_kv_blocks[c] = 200 + c * 20;
    }
    tr.heads.push_back(h);
    const CompactModelTrace c64 = tr.crop_prefix(65536U);
    assert(c64.num_chunks == 32);
    for (uint32_t c = 0; c < 32; ++c) {
        assert(c64.heads[0].chunk_raw_blocks[c] == 1000 + static_cast<int64_t>(c) * 100);
        assert(c64.heads[0].chunk_unique_kv_blocks[c] == 200 + static_cast<int64_t>(c) * 20);
    }

    std::cout << "[PASS] 278 KiB SRAM multi-subgroup K/V reuse (" << st.unique_kv_blocks
              << " -> " << st.kv_sram_cached_blocks << " blks) & exact causal 64K crop verified\n";
}

static void test_vs_kv_fetch_geometry() {
    // Only the last 20 queries can reach d=140, touching K positions 0..19.
    // Vertical 0 is reused within a window; vertical 150 is visible only in the second.
    const int32_t v[] = {0, 150};
    const int32_t slash[] = {140, 140};
    const auto sparse = schedule_vs_head_indices(160, v, 2, slash, 2);
    assert(sparse.silenus_pac_slash_exec > 0);
    assert(sparse.kv_tokens_fetched == 22);
    assert(sparse.kv_contig_tokens_int8 + sparse.kv_gather_tokens_int8 == 22);

    // One wide MSA band from a lone diagonal may touch many distinct K tokens.
    const int32_t wide[] = {128};
    const auto dense_band = schedule_vs_head_indices(256, nullptr, 0, wide, 1);
    assert(dense_band.silenus_msa_slash_exec > 0);
    assert(dense_band.kv_contig_tokens == 128);
    assert(dense_band.kv_gather_tokens == 0);
    // Three- and two-window residency must charge the moving band at each
    // group boundary. The final partial window needs its own causal clipping.
    constexpr uint32_t length = 16386;
    std::vector<int32_t> offsets(128);
    for (int32_t d = 0; d < 128; ++d) offsets[d] = d;
    const auto grouped = schedule_vs_head_indices(length, nullptr, 0, offsets.data(), offsets.size());
    const uint32_t windows = (length + 127) / 128;
    assert(grouped.kv_contig_tokens == length + ((windows + 2) / 3 - 1) * 127);
    assert(grouped.kv_contig_tokens_int8 == length + ((windows + 1) / 2 - 1) * 127);
    std::cout << "[PASS] V/S K-axis interval union, vertical overlap and partial windows\n";
}

static void test_sram_layout() {
    for (const auto& spec : {SILENUSCoreSpec::make_16b(), SILENUSCoreSpec::make_int8()}) {
        const uint32_t elem_bytes = spec.is_int8 ? 1 : 2;
        const uint32_t rows = spec.q_subgroup_rows * (spec.is_int8 ? 2 : 3);
        const uint32_t q_and_o = rows * 128 * (elem_bytes + 2);
        const uint32_t row_stats = rows * 8;
        const uint32_t sink = 2 * 64 * 128 * elem_bytes;
        const uint32_t ping_pong = 2 * 2 * spec.block_size * 128 * elem_bytes;
        assert(q_and_o + row_stats + sink + ping_pong + spec.pred_sram_bytes <= spec.total_sram_kb * 1024);
    }
    std::cout << "[PASS] BF16 and INT8 residency with BF16 output accumulators\n";
}

static void test_topp_materialization_traffic() {
    // Four 16-token blocks give sixteen dense and ten causal FP32 scores.
    // Three selected indices use 2 B each and the five row offsets use 4 B each.
    const auto m = compute_prediction_ablation(1, 0.3, 0, 0.0, 64,
                                               CRTFStatsSpec{}, 0.0, 0.0, 0.0);
    const double pooled_qk = 2 * 4 * 128 * 2;
    const double dense_rw = 2 * 16 * 4;
    const double causal_rw = 2 * 10 * 4;
    const double selected_rw = 2 * (3 * 2 + 5 * 4);
    assert(std::abs(m.block_baseline_topp_gb * 1e9 -
                    (pooled_qk + dense_rw + 2 * causal_rw + selected_rw)) < 1e-6);
    assert(std::abs(m.block_silenus_ambs_gb * 1e9 - (pooled_qk + causal_rw + selected_rw)) < 1e-6);
    std::cout << "[PASS] Standalone Top-p traffic at explicit tensor boundaries\n";
}

int main() {
    test_bzr_paper_examples();
    test_msa_wave_pipelined_bypass();
    test_vs_set_algebra_vs_bruteforce();
    test_vs_kv_fetch_geometry();
    test_vs_ssu_14bucket_span_and_threshold();
    test_v2_to_v3_bit_transpose();
    test_sram_residency_and_causal_crop();
    test_sram_layout();
    test_topp_materialization_traffic();
    std::cout << "All unit tests passed!\n";
    return 0;
}
