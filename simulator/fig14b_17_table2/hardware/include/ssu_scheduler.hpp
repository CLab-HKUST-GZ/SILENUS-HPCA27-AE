#pragma once
#include "hw_spec.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace silenus {

// ============================================================================
// SSU Block-Mode BZR Classifier & Complementary Two-Stream Scheduler
// ============================================================================

struct BZRMaskInfo {
    uint8_t  popcnt      = 0;  // Useful 16x16 blocks (1..8)
    uint8_t  cls         = 0;  // 0=Empty, 1=Dense/FullSpan, 2..8=R1..R7, 9..15=L1..L7
    uint8_t  zeros_edge  = 0;  // Dominant edge zero run in {0, 1..7}
    uint8_t  filled_ones = 0;  // Executed 16x16 blocks after opposite-edge fill
    uint8_t  exec_mask   = 0;  // Exact 8-bit group mask executed on MSA Groups 0..7
};

// BZR classification in the LSB=Q0 convention (Sec. VI-D):
//   - Mask out invalid causal prefix [0, q_lo) and partial tail [q_hi, 8)
//   - popcount(domain) >= 6 => Dense (no extra fill beyond domain)
//   - Otherwise: compare leading zeros lz (at Q0/q_lo side) vs trailing zeros rz (at Q7/q_hi side);
//     ties go to L_{lz}; fill ONLY the opposite edge's consecutive zeros within [q_lo, q_hi).
inline BZRMaskInfo classify_and_pad_lsb(uint8_t raw_mask, uint32_t q_lo = 0U, uint32_t q_hi = 8U) {
    if (q_lo >= q_hi) return {0, 0, 0, 0, 0};
    const uint8_t valid_mask = static_cast<uint8_t>(((1U << q_hi) - 1U) & ~((1U << q_lo) - 1U));
    const uint8_t domain = static_cast<uint8_t>(raw_mask & valid_mask);
    if (domain == 0U) return {0, 0, 0, 0, 0};

    const uint8_t pc = static_cast<uint8_t>(__builtin_popcount(domain));
    const uint32_t first_set = static_cast<uint32_t>(__builtin_ctz(domain));
    const uint32_t last_set  = 31U - static_cast<uint32_t>(__builtin_clz(domain));
    const uint8_t lz = static_cast<uint8_t>(first_set - q_lo);
    const uint8_t rz = static_cast<uint8_t>((q_hi - 1U) - last_set);
    const uint8_t tot_lz = static_cast<uint8_t>(q_lo + lz);
    const uint8_t tot_rz = static_cast<uint8_t>((8U - q_hi) + rz);

    // Treat masks with at least six active blocks as dense, without additional padding.
    // Preserve L/R stream bucket when one MSA edge has contiguous idle slots and the opposite edge reaches the
    // array boundary without padding (e.g., Paper Fig. 10 L2 = 0b11111100 pairs with R6 = 0b00000011).
    if (pc >= 6U) {
        if (tot_lz >= 1U && tot_rz == 0U) {
            return {pc, static_cast<uint8_t>(8U + std::min<uint8_t>(tot_lz, 7U)), tot_lz, pc, domain};
        }
        if (tot_rz >= 1U && tot_lz == 0U) {
            return {pc, static_cast<uint8_t>(1U + std::min<uint8_t>(tot_rz, 7U)), tot_rz, pc, domain};
        }
        return {pc, 1U, 0U, pc, domain};
    }

    uint8_t padded = domain;
    if (lz >= rz) {
        // L_{lz} (ties go to L): fill opposite (high-bit / Q7) edge's rz consecutive zeros
        if (rz > 0U) {
            const uint8_t fill_hi = static_cast<uint8_t>(((1U << rz) - 1U) << (q_hi - rz));
            padded = static_cast<uint8_t>((domain | fill_hi) & valid_mask);
        }
        const uint8_t cls = (tot_lz > 0U) ? static_cast<uint8_t>(8U + std::min<uint8_t>(tot_lz, 7U))
                          : (tot_rz > 0U ? static_cast<uint8_t>(1U + std::min<uint8_t>(tot_rz, 7U)) : 1U);
        return {pc, cls, tot_lz, static_cast<uint8_t>(__builtin_popcount(padded)), padded};
    } else {
        // R_{rz}: fill opposite (low-bit / Q0) edge's lz consecutive zeros
        if (lz > 0U) {
            const uint8_t fill_lo = static_cast<uint8_t>(((1U << lz) - 1U) << q_lo);
            padded = static_cast<uint8_t>((domain | fill_lo) & valid_mask);
        }
        const uint8_t cls = (tot_rz > 0U) ? static_cast<uint8_t>(1U + std::min<uint8_t>(tot_rz, 7U))
                          : (tot_lz > 0U ? static_cast<uint8_t>(8U + std::min<uint8_t>(tot_lz, 7U)) : 1U);
        return {pc, cls, tot_rz, static_cast<uint8_t>(__builtin_popcount(padded)), padded};
    }
}

class BZRTable {
public:
    std::array<BZRMaskInfo, 256> lut{};

    BZRTable() {
        for (uint32_t m = 0; m < 256; ++m) {
            lut[m] = classify_and_pad_lsb(static_cast<uint8_t>(m), 0U, 8U);
        }
    }

    static const BZRTable& instance() {
        static const BZRTable tbl;
        return tbl;
    }
};

struct BlockHeadSchedStats {
    int64_t useful_blocks             = 0;  // Exact kept 16x16 blocks
    int64_t unique_kv_blocks          = 0;  // Non-zero 16-token K-blocks across 128-Q subgroups
    int64_t kv_sram_cached_blocks     = 0;  // BF16, at most three resident subgroups
    int64_t kv_sram_cached_blocks_int8 = 0; // INT8, at most two with BF16 O
    int64_t naive_128_blocks          = 0;  // Naive 128x128 tile padding executed blocks (Fig. 18a)
    int64_t zcc_blocks                = 0;  // Column Cut (ZCC) executed blocks w/ K-tile packing tail (Fig. 18a)
    int64_t silenus_exec_blocks       = 0;  // SILENUS BZR regularized filled blocks (active PEs)
    int64_t silenus_pe_idle_blocks    = 0;  // SILENUS un-reclaimed idle/bypassed PE group slots (Fig. 18a)
    int64_t silenus_slot_blocks       = 0;  // SILENUS 8-slot array equivalents
    int64_t msa_issue_steps           = 0;  // Number of 16-cycle QK + 16-cycle PV issue steps
    int64_t msa_bypass_extra_cyc      = 0;  // Extra 1-cycle group bypass hops
    int64_t msa_wave_qk_cycles        = 0;  // Exact 8-group wave-pipelined MSA QK cycles (Fig. 10)
    int64_t ssu_sched_cycles          = 0;  // SSU BZR scan + dequeue cycles
    std::array<int64_t, 16> class_hist{};
};

inline BlockHeadSchedStats schedule_block_head_qmasks(
    const uint8_t* qmasks,      // [num_q_subgroups, num_k_blocks]
    uint32_t       num_qb,
    uint32_t       num_kb,
    bool           enable_tail_q_repl = true
) {
    const auto& bzr = BZRTable::instance();
    const uint32_t num_q_sub = (num_qb + 7U) / 8U;
    BlockHeadSchedStats st{};

    struct SchedEntry {
        uint8_t cls;
        uint8_t exec_mask;
        uint8_t valid_edge_idle; // Causal-valid idle edge PE groups in [q_lo, q_hi)
    };
    std::vector<SchedEntry> nz_buf;
    nz_buf.reserve(num_kb);
    std::vector<uint8_t> q_dense;
    std::array<std::vector<std::pair<uint8_t, uint8_t>>, 8> q_R; // {exec_mask, valid_edge_idle}
    std::array<std::vector<std::pair<uint8_t, uint8_t>>, 8> q_L;
    std::vector<std::pair<uint8_t, uint8_t>> rem_R_half_vec, rem_L_half_vec, rem_R_solo, rem_L_solo;

    for (uint32_t qs = 0; qs < num_q_sub; ++qs) {
        const uint8_t* row = qmasks + static_cast<size_t>(qs) * num_kb;
        const uint32_t causal_kb = std::min<uint32_t>(num_kb, (qs + 1U) * 8U);
        nz_buf.clear();

        const uint32_t num_kg = (causal_kb + 7U) / 8U;
        uint32_t reg_nz_cnt = 0U;
        for (uint32_t kg = 0; kg < num_kg; ++kg) {
            const uint32_t k0 = kg * 8U;
            const uint32_t k1 = std::min<uint32_t>(causal_kb, k0 + 8U);
            bool tile_active = false;
            for (uint32_t k = k0; k < k1; ++k) {
                // Mask out causally invalid upper-triangle Q-slots on diagonal 8x8 tile & partial tail rows
                const uint32_t q_lo = (k > qs * 8U) ? (k - qs * 8U) : 0U;
                const uint32_t q_hi = std::min<uint32_t>(8U, num_qb - qs * 8U);
                if (q_lo >= q_hi) continue;
                const BZRMaskInfo info = (q_lo == 0U && q_hi == 8U)
                    ? bzr.lut[row[k]]
                    : classify_and_pad_lsb(row[k], q_lo, q_hi);
                if (info.cls != 0U) {
                    tile_active = true;
                    if (k < qs * 8U) ++reg_nz_cnt;
                    const uint32_t col_causal = q_hi - q_lo;
                    const uint8_t valid_mask = static_cast<uint8_t>(((1U << q_hi) - 1U) & ~((1U << q_lo) - 1U));
                    const uint8_t domain = static_cast<uint8_t>(row[k] & valid_mask);
                    const uint32_t first_set = static_cast<uint32_t>(__builtin_ctz(domain));
                    const uint32_t last_set  = 31U - static_cast<uint32_t>(__builtin_clz(domain));

                    uint32_t edge_idle = 0U;
                    uint32_t span_idle = 0U;
                    // An inactive PE group inside an issued wave still occupies a block slot.
                    if (info.cls == 1U) {
                        const uint32_t lz_dom = first_set - q_lo;
                        const uint32_t rz_dom = (q_hi - 1U) - last_set;
                        const uint32_t outer_idle = lz_dom + rz_dom;
                        const uint32_t span_w = col_causal - outer_idle;
                        const uint32_t internal_holes = (span_w > info.filled_ones) ? (span_w - info.filled_ones) : 0U;
                        span_idle = outer_idle + internal_holes;
                    } else if (info.cls >= 2U && info.cls <= 8U) {
                        edge_idle = (q_hi - 1U) - last_set;
                        const uint32_t span_w = col_causal - edge_idle;
                        const uint32_t internal_holes = (span_w > info.filled_ones) ? (span_w - info.filled_ones) : 0U;
                        span_idle = internal_holes;
                    } else {
                        edge_idle = first_set - q_lo;
                        const uint32_t span_w = col_causal - edge_idle;
                        const uint32_t internal_holes = (span_w > info.filled_ones) ? (span_w - info.filled_ones) : 0U;
                        span_idle = internal_holes;
                    }

                    st.useful_blocks          += info.popcnt;
                    st.unique_kv_blocks       += 1;
                    st.zcc_blocks             += col_causal;
                    st.silenus_exec_blocks    += info.filled_ones;
                    st.silenus_pe_idle_blocks += span_idle;
                    st.class_hist[info.cls]   += 1;
                    nz_buf.push_back({info.cls, info.exec_mask, static_cast<uint8_t>(edge_idle)});
                } else {
                    st.class_hist[0] += 1;
                }
            }
            if (tile_active) {
                // All 64 blocks in an issued 128x128 tile execute.
                st.naive_128_blocks += 64;
            }
            // ZCC packs non-zero 16-token K-columns into 4-block (64-token) systolic K-tiles per 8x128 region;
            // unused K-columns in the region's tail K-tile spin idle across all 8 Q-groups
            if (((kg & 15U) == 15U || kg + 1U == num_kg) && reg_nz_cnt > 0U) {
                const uint32_t tail_empty_k = (4U - (reg_nz_cnt & 3U)) & 3U;
                st.zcc_blocks += static_cast<int64_t>(tail_empty_k) * 8;
                reg_nz_cnt = 0U;
            }
        }

        if (nz_buf.empty()) continue;

        // SILENUS SSU WorkRAM Bucket Scheduling + 8-Group Wave-Pipelined MSA Bypass (Sec. VI-D, Fig. 10 & 13):
        //  Layer 1: (a) Complementary R_y + L_x (x + y >= 8) pairing, (b) Same-side half-array remapping
        //           (<< 4 for leftover R4..R7, >> 4 for leftover L4..L7 onto idle 4-group array half), and
        //           (c) Monotonic wavefront ordering (Half-Array -> L1..L7 -> R_solo -> Dense) with zero skew bubble.
        st.ssu_sched_cycles += static_cast<int64_t>(nz_buf.size());
        q_dense.clear();
        for (int b = 1; b <= 7; ++b) {
            q_R[b].clear();
            q_L[b].clear();
        }

        int64_t sub_exec_blocks = 0;
        for (const auto& ent : nz_buf) {
            sub_exec_blocks += __builtin_popcount(ent.exec_mask);
            if (ent.cls == 1U) {
                q_dense.push_back(ent.exec_mask);
            } else if (ent.cls >= 2U && ent.cls <= 8U) {
                q_R[ent.cls - 1U].push_back({ent.exec_mask, ent.valid_edge_idle});
            } else if (ent.cls >= 9U && ent.cls <= 15U) {
                q_L[ent.cls - 8U].push_back({ent.exec_mask, ent.valid_edge_idle});
            }
        }

        st.msa_issue_steps += static_cast<int64_t>(q_dense.size());
        st.silenus_slot_blocks += static_cast<int64_t>(q_dense.size()) * 8;

        // 1. Complementary cross-stream pairing (R_y + L_x, x + y >= 8), grouped by L_x stage (1..7)
        std::array<std::vector<std::pair<uint8_t, uint8_t>>, 8> paired_by_Lx;
        int64_t sub_pair_idle_blocks = 0;
        for (int y = 7; y >= 1; --y) {
            for (int x = 8 - y; x <= 7; ++x) {
                while (!q_R[y].empty() && !q_L[x].empty()) {
                    const auto pr = q_R[y].back(); q_R[y].pop_back();
                    const auto pl = q_L[x].back(); q_L[x].pop_back();
                    paired_by_Lx[x].push_back({pr.first, pl.first});
                    st.msa_issue_steps += 1;
                    st.silenus_slot_blocks += 8;
                    st.msa_bypass_extra_cyc += (x + y) - 8;
                    // Middle (x + y - 8) PE groups between R_y and L_x are bypassed by both streams (idle PE groups)
                    const int gap_idle = std::min<int>((x + y) - 8, static_cast<int>(pr.second));
                    sub_pair_idle_blocks += std::max(0, gap_idle);
                }
            }
        }

        // 2. Same-side Half-Array Remapping for remaining R4..R7 (G0..3 | <<4->G4..7) & L4..L7 (>>4->G0..3 | G4..7)
        rem_R_half_vec.clear();
        rem_L_half_vec.clear();
        for (int z = 4; z <= 7; ++z) {
            for (const auto& pr : q_R[z]) rem_R_half_vec.push_back(pr);
            q_R[z].clear();
            for (const auto& pl : q_L[z]) rem_L_half_vec.push_back(pl);
            q_L[z].clear();
        }
        const int steps_R = (static_cast<int>(rem_R_half_vec.size()) + 1) / 2;
        const int steps_L = (static_cast<int>(rem_L_half_vec.size()) + 1) / 2;
        st.msa_issue_steps += steps_R + steps_L;
        st.silenus_slot_blocks += static_cast<int64_t>(steps_R + steps_L) * 8;

        std::vector<std::pair<uint8_t, uint8_t>> half_pairs;
        half_pairs.reserve(steps_R + steps_L);
        rem_R_solo.clear();
        rem_L_solo.clear();

        for (size_t i = 0; i + 1 < rem_R_half_vec.size(); i += 2) {
            half_pairs.push_back({rem_R_half_vec[i].first, static_cast<uint8_t>(rem_R_half_vec[i + 1].first << 4)});
            // Idle PE groups inside each 4-group half: max(0, edge_idle - 4)
            sub_pair_idle_blocks += std::max(0, static_cast<int>(rem_R_half_vec[i].second) - 4)
                                  + std::max(0, static_cast<int>(rem_R_half_vec[i + 1].second) - 4);
        }
        if (rem_R_half_vec.size() & 1U) rem_R_solo.push_back(rem_R_half_vec.back());

        for (size_t i = 0; i + 1 < rem_L_half_vec.size(); i += 2) {
            half_pairs.push_back({static_cast<uint8_t>(rem_L_half_vec[i + 1].first >> 4), rem_L_half_vec[i].first});
            sub_pair_idle_blocks += std::max(0, static_cast<int>(rem_L_half_vec[i].second) - 4)
                                  + std::max(0, static_cast<int>(rem_L_half_vec[i + 1].second) - 4);
        }
        if (rem_L_half_vec.size() & 1U) rem_L_solo.push_back(rem_L_half_vec.back());

        for (int z = 3; z >= 1; --z) {
            const int rem = static_cast<int>(q_R[z].size() + q_L[z].size());
            if (rem > 0) {
                st.msa_issue_steps += rem;
                st.silenus_slot_blocks += static_cast<int64_t>(rem) * 8;
                st.msa_bypass_extra_cyc += static_cast<int64_t>(rem) * z;
            }
            for (const auto& pr : q_R[z]) rem_R_solo.push_back(pr);
            q_R[z].clear();
        }

        // 3. Monotonic Skew-Free Wave Issue onto 8-Group Wave-Pipelined MSA (next_free[0..7])
        int64_t next_free[8] = {};
        int64_t grp_cyc[8] = {};
        int64_t bus_clk      = half_pairs.empty() ? 0 : 16; // +16 cyc Q-half load when half-array remapping used
        int64_t finish_time  = bus_clk;
        int64_t sub_solo_idle_blocks = half_pairs.empty() ? 0 : 8; // 8 group-slots during 16-cyc Q-half load

        auto route_wave_stream = [&](uint8_t m, int64_t t) {
            for (int g = 0; g < 8; ++g) {
                if (m & (1U << g)) {
                    grp_cyc[g] += 16;
                    if (t < next_free[g]) t = next_free[g];
                    next_free[g] = t + 16;
                    t += 16;
                } else {
                    t += 1; // 1-cycle group bypass mux (Fig. 10)
                }
            }
            if (t > finish_time) finish_time = t;
        };

        auto issue_dual_pair = [&](uint8_t m_lo, uint8_t m_hi) {
            if ((m_lo & 1U) && bus_clk < next_free[0]) bus_clk = next_free[0];
            route_wave_stream(m_hi, bus_clk);
            route_wave_stream(m_lo, bus_clk);
            bus_clk = std::max(bus_clk + 16, (m_hi & 1U) ? next_free[0] : (bus_clk + 16));
        };

        auto issue_solo = [&](uint8_t m) {
            if ((m & 1U) && bus_clk < next_free[0]) bus_clk = next_free[0];
            route_wave_stream(m, bus_clk);
            bus_clk += 16;
        };

        // (a) Half-array disjoint pairs (G0..3 | G4..7)
        for (const auto& hp : half_pairs) {
            issue_dual_pair(hp.first, hp.second);
        }
        // (b) Monotonic L1 -> L2 -> ... -> L7 stages (complementary pairs + skewed R_solo/L_x overlap)
        size_t r_solo_idx = 0;
        for (int x = 1; x <= 7; ++x) {
            for (const auto& pr : paired_by_Lx[x]) {
                issue_dual_pair(pr.first, pr.second);
            }
            if (x <= 3) {
                for (const auto& pl : q_L[x]) {
                    if (r_solo_idx < rem_R_solo.size()) {
                        const auto pr = rem_R_solo[r_solo_idx++];
                        issue_dual_pair(pr.first, pl.first);
                        sub_solo_idle_blocks += std::min<int>(pr.second, pl.second);
                    } else {
                        issue_solo(pl.first);
                        sub_solo_idle_blocks += pl.second;
                    }
                }
                q_L[x].clear();
            }
        }
        for (const auto& pl : rem_L_solo) {
            if (r_solo_idx < rem_R_solo.size()) {
                const auto pr = rem_R_solo[r_solo_idx++];
                issue_dual_pair(pr.first, pl.first);
                sub_solo_idle_blocks += std::min<int>(pr.second, pl.second);
            } else {
                issue_solo(pl.first);
                sub_solo_idle_blocks += pl.second;
            }
        }
        // (c) Remaining G0-anchored solo R tasks followed by Dense wave train
        while (r_solo_idx < rem_R_solo.size()) {
            const auto pr = rem_R_solo[r_solo_idx++];
            issue_solo(pr.first);
            sub_solo_idle_blocks += pr.second;
        }
        for (uint8_t md : q_dense) {
            issue_solo(md);
        }

        // Tail-Q-Repl models an additional two-pass tail rebalance.
        // It pairs PE groups by load and charges Q loading and SFU merging.
        // Sec. VI-D describes the fixed half-array replication above. The
        // load-sorted group assignment here is an analytical extension.
        int64_t net_solo_idle_blocks = sub_solo_idle_blocks;
        if (enable_tail_q_repl && nz_buf.size() > 8) {
            std::array<int64_t, 8> t_sorted;
            for (int g = 0; g < 8; ++g) t_sorted[g] = grp_cyc[g];

            int64_t repl_ovh_blocks = 0;
            for (int pass = 0; pass < 2; ++pass) {
                std::sort(t_sorted.begin(), t_sorted.end());
                for (int k = 0; k < 4; ++k) {
                    if (t_sorted[7 - k] - t_sorted[k] > 64) {
                        // Less loaded group k copies Q from group 7-k (+16 cyc) & merges partial (m,l,O) in SFU (+16 cyc)
                        const int64_t t_bal = (t_sorted[k] + 16 + t_sorted[7 - k]) / 2 + 16;
                        t_sorted[k]     = t_bal;
                        t_sorted[7 - k] = t_bal;
                        repl_ovh_blocks += 2; // 1 Q-load + 1 SFU merge block-slot
                    }
                }
            }
            int64_t tail_repl_max = 0;
            for (int g = 0; g < 8; ++g) tail_repl_max = std::max(tail_repl_max, t_sorted[g]);

            const int64_t kbus_floor = static_cast<int64_t>((nz_buf.size() + 1U) / 2U) * 16 + 64;
            const int64_t comp_floor = (sub_exec_blocks * 16 + 7) / 8 + 64;
            const int64_t tail_repl_finish = std::max({tail_repl_max + 64, kbus_floor, comp_floor});
            if (tail_repl_finish < finish_time) {
                // Charge Q-load and SFU-merge slots for the rebalanced tail
                net_solo_idle_blocks = repl_ovh_blocks;
                finish_time = tail_repl_finish;
            }
        }

        st.silenus_pe_idle_blocks += sub_pair_idle_blocks + net_solo_idle_blocks;
        st.msa_wave_qk_cycles += finish_time;
    }

    // The 128-dimensional BF16 layout uses 275 KiB with three groups.
    // INT8 with BF16 O uses 138 KiB with two groups and a 16 KiB prediction buffer.
    // Both layouts pin up to 64 sink tokens and stop reuse at the AMBS chunk boundary.
    if (num_qb >= 1024U && num_kb > 0U) {
        const uint32_t sink_kb = std::min<uint32_t>(4U, num_kb);
        int64_t cached_fetches = 0;
        for (uint32_t k = 0; k < sink_kb; ++k) {
            for (uint32_t qs = 0; qs < num_q_sub; ++qs) {
                const uint32_t q_lo = (k > qs * 8U) ? (k - qs * 8U) : 0U;
                const uint32_t q_hi = std::min<uint32_t>(8U, num_qb - qs * 8U);
                if (q_lo < q_hi) {
                    const uint8_t vm = static_cast<uint8_t>(((1U << q_hi) - 1U) & ~((1U << q_lo) - 1U));
                    if ((qmasks[static_cast<size_t>(qs) * num_kb + k] & vm) != 0U) {
                        ++cached_fetches;
                        break;
                    }
                }
            }
        }
        const auto count_resident = [&](uint32_t resident_groups) {
            auto fetches = cached_fetches;
            for (uint32_t qs0 = 0; qs0 < num_q_sub; ) {
                const uint32_t chunk_end = std::min<uint32_t>(num_q_sub, ((qs0 / 16U) + 1U) * 16U);
                const uint32_t qs_end    = std::min<uint32_t>(chunk_end, qs0 + resident_groups);
                const uint32_t c_kb      = std::min<uint32_t>(num_kb, qs_end * 8U);
                const uint32_t diag_k    = qs0 * 8U;
                const uint8_t* r0 = qmasks + static_cast<size_t>(qs0) * num_kb;
                const uint8_t* r1 = (qs0 + 1U < qs_end) ? (qmasks + static_cast<size_t>(qs0 + 1U) * num_kb) : nullptr;
                const uint8_t* r2 = (qs0 + 2U < qs_end) ? (qmasks + static_cast<size_t>(qs0 + 2U) * num_kb) : nullptr;

                const uint32_t fast_hi = std::min<uint32_t>(c_kb, diag_k);
                for (uint32_t k = sink_kb; k < fast_hi; ++k) {
                    uint8_t u = r0[k];
                    if (r1) u |= r1[k];
                    if (r2) u |= r2[k];
                    if (u != 0U) ++fetches;
                }
                for (uint32_t k = std::max<uint32_t>(sink_kb, fast_hi); k < c_kb; ++k) {
                    bool hit = false;
                    for (uint32_t qs = qs0; qs < qs_end; ++qs) {
                        const uint32_t q_lo = (k > qs * 8U) ? (k - qs * 8U) : 0U;
                        const uint32_t q_hi = std::min<uint32_t>(8U, num_qb - qs * 8U);
                        if (q_lo < q_hi) {
                            const uint8_t vm = static_cast<uint8_t>(((1U << q_hi) - 1U) & ~((1U << q_lo) - 1U));
                            if ((qmasks[static_cast<size_t>(qs) * num_kb + k] & vm) != 0U) { hit = true; break; }
                        }
                    }
                    if (hit) ++fetches;
                }
                qs0 = qs_end;
            }
            return fetches;
        };
        st.kv_sram_cached_blocks = count_resident(3);
        st.kv_sram_cached_blocks_int8 = count_resident(2);
    }
    return st;
}

// ============================================================================
// SSU V/S-Mode Exact Set-Algebraic Slash-Fill & MSA/PAC Partitioning
// ============================================================================

inline int64_t count_exact_vs_selected_pairs(
    const std::vector<int32_t>& v_asc,
    const std::vector<int32_t>& s_asc,
    uint32_t seq_len
) {
    const int64_t S = static_cast<int64_t>(seq_len);
    int64_t ver_cnt = 0;
    for (int32_t v : v_asc) ver_cnt += (S - v);
    int64_t sl_cnt = 0;
    for (int32_t d : s_asc) sl_cnt += (S - d);

    // Vertical column v and slash diagonal d = q - k intersect at (q = v + d, k = v) iff d < S - v
    int64_t ov_cnt = 0;
    for (int32_t v : v_asc) {
        const int32_t limit = static_cast<int32_t>(S - v);
        auto it = std::lower_bound(s_asc.begin(), s_asc.end(), limit);
        ov_cnt += static_cast<int64_t>(it - s_asc.begin());
    }
    return ver_cnt + sl_cnt - ov_cnt;
}

inline int64_t count_vs_slash_tile_padded_pairs(
    const std::vector<int32_t>& v_asc,
    const std::vector<int32_t>& s_asc,
    uint32_t seq_len,
    uint32_t tile_size = 128
) {
    const int64_t S = static_cast<int64_t>(seq_len);
    const int32_t B = static_cast<int32_t>(tile_size);
    const int32_t num_tiles = static_cast<int32_t>((seq_len + tile_size - 1U) / tile_size);

    std::vector<uint8_t> active_diag(num_tiles, 0);
    for (int32_t d : s_asc) {
        int32_t lo = d / B;
        int32_t hi = (d + B - 1) / B;
        if (lo >= 0 && lo < num_tiles) active_diag[lo] = 1;
        if (hi >= 0 && hi < num_tiles) active_diag[hi] = 1;
    }

    // Build filled slash offsets covered by active B x B block diagonals, then union w/ v_asc!
    int64_t tile_pairs = 0;
    int64_t v_only_pairs = 0;
    // Prefix sums of v_asc for fast tile-vertical deduplication
    for (int32_t td = 0; td < num_tiles; ++td) {
        if (!active_diag[td]) continue;
        // Block diagonal td consists of (num_tiles - td) tiles (tq = tk + td, tk = 0 .. num_tiles - 1 - td)
        const int64_t n_blk = num_tiles - td;
        if (td == 0) {
            // Main diagonal tiles are causal triangles of size B*(B+1)/2
            tile_pairs += n_blk * (static_cast<int64_t>(B) * (B + 1) / 2);
        } else {
            tile_pairs += n_blk * static_cast<int64_t>(B) * B;
        }
    }
    // Add vertical columns outside active tile diagonals
    for (int32_t v : v_asc) {
        const int32_t tk = v / B;
        for (int32_t tq = tk; tq < num_tiles; ++tq) {
            const int32_t td = tq - tk;
            if (!active_diag[td]) {
                const int32_t q_lo = std::max<int32_t>(v, tq * B);
                const int32_t q_hi = std::min<int32_t>(static_cast<int32_t>(S), (tq + 1) * B);
                if (q_hi > q_lo) v_only_pairs += (q_hi - q_lo);
            }
        }
    }
    return std::min<int64_t>(S * (S + 1) / 2, tile_pairs + v_only_pairs);
}

struct VSHeadSchedStats {
    int64_t useful_ver_pairs       = 0;
    int64_t useful_slash_only      = 0;
    int64_t useful_total_pairs     = 0;
    int64_t minference_pad_pairs   = 0;  // MInference tile padding pairs (Fig. 18b)
    int64_t silenus_ver_exec_pairs = 0;  // Vertical column pairs on MSA
    int64_t silenus_msa_slash_exec = 0;  // Dense-slash filled pairs on MSA (density > T_occ)
    int64_t silenus_pac_slash_exec = 0;  // Sparse-slash pairs on PAC Mode 3 (density <= T_occ)
    int64_t silenus_total_exec     = 0;  // Exact total executed pairs across all 128-row Q windows (Fig. 18b)
    int64_t kv_contig_tokens       = 0;  // Contiguous HBM burst K/V tokens (128-wide dense slash bands)
    int64_t kv_gather_tokens       = 0;  // Gathered K/V tokens (vertical columns + sparse singletons)
    int64_t kv_tokens_fetched      = 0;  // BF16 total K/V tokens
    int64_t kv_contig_tokens_int8  = 0;
    int64_t kv_gather_tokens_int8  = 0;
    int64_t msa_cycles             = 0;
    int64_t pac_cycles             = 0;
    int64_t balanced_exec_cycles   = 0;
    std::array<int64_t, 14> slash_bucket_hist{};
};

// SSU V/S-mode scheduling (Secs. VI-D and VI-E, Fig. 13):
//  1. Forms disjoint 128-length spans [s_0, s_0 + 128) starting from actual ordered slash indices s_asc
//     (when s_m >= s_0 + 128, maps density count to 14 buckets [0,9]..[119,128] and starts next span at s_m).
//  2. Processes 128-row Q windows [q_0, q_1), incrementally updating the 14-bucket slash density histogram,
//     deriving the runtime occupancy threshold T_occ per Q window to balance MSA and PAC Mode 3,
//     deduplicating vertical/slash overlaps to vertical, routing spans > T_occ to MSA (complementary dense-slash)
//     and spans <= T_occ to PAC Mode 3 (sparse-slash without padding).
inline VSHeadSchedStats schedule_vs_head_indices(
    uint32_t       seq_len,
    const int32_t* v_raw,
    uint32_t       num_v,
    const int32_t* s_raw,
    uint32_t       num_s
) {
    VSHeadSchedStats st{};
    if (seq_len == 0) return st;

    std::vector<int32_t> v_asc;
    v_asc.reserve(num_v);
    for (uint32_t i = 0; i < num_v; ++i) {
        if (v_raw[i] >= 0 && static_cast<uint32_t>(v_raw[i]) < seq_len) v_asc.push_back(v_raw[i]);
    }
    std::sort(v_asc.begin(), v_asc.end());
    v_asc.erase(std::unique(v_asc.begin(), v_asc.end()), v_asc.end());

    std::vector<int32_t> s_asc;
    s_asc.reserve(num_s);
    for (uint32_t i = 0; i < num_s; ++i) {
        if (s_raw[i] >= 0 && static_cast<uint32_t>(s_raw[i]) < seq_len) s_asc.push_back(s_raw[i]);
    }
    std::sort(s_asc.begin(), s_asc.end());
    s_asc.erase(std::unique(s_asc.begin(), s_asc.end()), s_asc.end());

    const int32_t S = static_cast<int32_t>(seq_len);
    int64_t ver_pairs = 0;
    for (int32_t v : v_asc) ver_pairs += (S - v);

    const int64_t orig_selected = count_exact_vs_selected_pairs(v_asc, s_asc, seq_len);
    st.useful_ver_pairs   = ver_pairs;
    st.useful_slash_only  = std::max<int64_t>(0, orig_selected - ver_pairs);
    st.useful_total_pairs = orig_selected;
    st.minference_pad_pairs = count_vs_slash_tile_padded_pairs(v_asc, s_asc, seq_len, 128);

    // Build O(1) prefix count & position-sum arrays over vertical columns [0..S]
    std::vector<int32_t> v_pref(seq_len + 1U, 0);
    std::vector<int64_t> v_psum(seq_len + 1U, 0);
    {
        size_t vp = 0;
        for (int32_t k = 0; k < S; ++k) {
            v_pref[k + 1] = v_pref[k];
            v_psum[k + 1] = v_psum[k];
            if (vp < v_asc.size() && v_asc[vp] == k) {
                v_pref[k + 1] += 1;
                v_psum[k + 1] += k;
                ++vp;
            }
        }
    }

    // 1. SSU [s_0, s_0 + 128) span scanner and 14-bucket classifier
    struct SlashSpan {
        int32_t s_start;    // Actual starting slash offset s_0
        int32_t s_end;      // min(S - 1, s_0 + 127) -- strictly < next span's s_start!
        int32_t count;      // Number of selected slash offsets in [s_0, s_0 + 128) (1..128)
        int32_t bucket;     // (count - 1) / 10 in 0..13
        size_t  idx_begin;  // Index range [idx_begin, idx_end) in s_asc
        size_t  idx_end;
    };
    std::vector<SlashSpan> spans;
    if (!s_asc.empty()) {
        spans.reserve(s_asc.size());
        int32_t s0       = s_asc[0];
        int32_t boundary = s0 + 128;
        int32_t density  = 0;
        size_t  ibeg     = 0;
        for (size_t i = 1; i < s_asc.size(); ++i) {
            if (s_asc[i] < boundary) {
                ++density;
            } else {
                const int32_t b = std::min<int32_t>(13, density / 10);
                st.slash_bucket_hist[b] += 1;
                spans.push_back({s0, std::min<int32_t>(S - 1, s0 + 127), density + 1, b, ibeg, i});
                s0       = s_asc[i];
                boundary = s0 + 128;
                density  = 0;
                ibeg     = i;
            }
        }
        const int32_t b_tail = std::min<int32_t>(13, density / 10);
        spans.push_back({s0, std::min<int32_t>(S - 1, s0 + 127), density + 1, b_tail, ibeg, s_asc.size()});
    }

    // Helper: unmasked causal parallelogram area of dense-slash band [d0, d1] inside Q window [q0, q1)
    auto count_band_raw_pairs = [&](int32_t q0, int32_t q1, int32_t d0, int32_t d1) -> int64_t {
        if (d0 >= q1 || d0 > d1) return 0;
        d1 = std::min<int32_t>(d1, q1 - 1);
        if (d1 <= q0) {
            return static_cast<int64_t>(d1 - d0 + 1) * (q1 - q0);
        } else if (d0 >= q0) {
            const int64_t n = d1 - d0 + 1;
            return n * q1 - n * (d0 + d1) / 2;
        } else {
            const int64_t n_lo = q0 - d0 + 1;
            const int64_t n_hi = d1 - q0;
            return n_lo * (q1 - q0) + n_hi * q1 - n_hi * (q0 + 1 + d1) / 2;
        }
    };

    // Helper: exact non-vertical-overlapping pairs of dense-slash band [d0, d1] inside Q window [q0, q1)
    auto count_band_dedup_pairs = [&](int32_t q0, int32_t q1, int32_t d0, int32_t d1) -> int64_t {
        const int64_t band_total = count_band_raw_pairs(q0, q1, d0, d1);
        if (band_total <= 0) return 0;
        d1 = std::min<int32_t>(d1, q1 - 1);
        // Subtract exact vertical overlaps: v in [max(0, q0 - d1), q1 - 1 - d0]
        const int32_t v_lo = std::max<int32_t>(0, q0 - d1);
        const int32_t v_hi = q1 - 1 - d0; // inclusive
        if (v_lo > v_hi) return band_total;

        // sum_{v in [v_lo, v_hi]} (min(q1, v + d1 + 1) - max(q0, v + d0))
        const int32_t v_sb = std::clamp<int32_t>(q1 - 1 - d1, v_lo - 1, v_hi);
        const int64_t cnt_b1 = v_pref[v_sb + 1] - v_pref[v_lo];
        const int64_t sum_b1 = v_psum[v_sb + 1] - v_psum[v_lo];
        const int64_t cnt_b2 = v_pref[v_hi + 1] - v_pref[v_sb + 1];
        const int64_t sum_B  = sum_b1 + cnt_b1 * (d1 + 1) + cnt_b2 * q1;

        const int32_t v_sa = std::clamp<int32_t>(q0 - d0, v_lo - 1, v_hi);
        const int64_t cnt_a1 = v_pref[v_sa + 1] - v_pref[v_lo];
        const int64_t cnt_a2 = v_pref[v_hi + 1] - v_pref[v_sa + 1];
        const int64_t sum_a2 = v_psum[v_hi + 1] - v_psum[v_sa + 1];
        const int64_t sum_A  = cnt_a1 * q0 + sum_a2 + cnt_a2 * d0;

        return std::max<int64_t>(0, band_total - (sum_B - sum_A));
    };

    // Helper: exact non-vertical-overlapping pairs of sparse slash lines in span [ibeg, iend) inside [q0, q1)
    auto count_sparse_span_dedup_pairs = [&](int32_t q0, int32_t q1, size_t ibeg, size_t iend) -> int64_t {
        int64_t tot = 0;
        for (size_t idx = ibeg; idx < iend; ++idx) {
            const int32_t s = s_asc[idx];
            if (s >= q1) break;
            const int32_t ql = std::max<int32_t>(q0, s);
            const int32_t k_lo = ql - s;
            const int32_t k_hi = q1 - s; // exclusive
            const int32_t cov  = v_pref[k_hi] - v_pref[k_lo];
            tot += (q1 - ql) - cov;
        }
        return tot;
    };

    // 2. Per-128-Row Q-Window Incremental Histogram Update & Simultaneous MSA/PAC Dispatch (Sec. VI-E, Fig. 11 & 13)
    std::array<int32_t, 14> win_hist{};
    std::array<std::vector<uint32_t>, 129> spans_by_cnt{};
    std::vector<int64_t> m_dedup_buf(spans.size(), 0);
    std::vector<int64_t> m_raw_buf(spans.size(), 0);

    size_t active_spans = 0;
    int64_t total_msa_slash_pairs = 0;
    int64_t total_pac_slash_pairs = 0;
    int64_t total_msa_cyc         = 0;
    int64_t total_pac_cyc         = 0;
    int64_t total_win_cyc         = 0;
    // Project each scheduled slash span onto the K axis. A diagonal d touches
    // [max(0,q0-d),q1-d), and a dense band touches the union over its offsets.
    using Interval = std::pair<int32_t, int32_t>;
    struct WindowFetches {
        std::vector<Interval> dense;
        std::vector<Interval> sparse;
    };
    std::array<WindowFetches, 3> windows;
    std::vector<uint8_t> on_pac(spans.size(), 0);
    std::vector<Interval> merged;
    const bool use_multi_q_sram = (seq_len >= 16384U);
    const int32_t pinned_v_sinks = use_multi_q_sram
        ? std::min<int32_t>(64, static_cast<int32_t>(v_asc.size())) : 0;
    const int32_t pinned_end = pinned_v_sinks ? v_asc[pinned_v_sinks - 1] + 1 : 0;
    st.kv_gather_tokens = st.kv_gather_tokens_int8 = pinned_v_sinks;

    const auto count_fetches = [&](int32_t last_q, uint32_t width,
                                   uint32_t win_idx, bool include_sparse) {
        merged.clear();
        for (uint32_t j = 0; j < width; ++j) {
            const auto& w = windows[(win_idx - j) % windows.size()];
            merged.insert(merged.end(), w.dense.begin(), w.dense.end());
            if (include_sparse)
                merged.insert(merged.end(), w.sparse.begin(), w.sparse.end());
        }
        std::sort(merged.begin(), merged.end());
        int64_t count = include_sparse ? v_pref[last_q] - v_pref[std::min(last_q, pinned_end)] : 0;
        int32_t lo = 0, hi = 0;
        for (const auto& [start, end] : merged) {
            if (start > hi) {
                if (include_sparse) count += hi - lo - (v_pref[hi] - v_pref[lo]);
                else count += hi - lo - (v_pref[std::min(hi, pinned_end)] -
                                          v_pref[std::min(lo, pinned_end)]);
                lo = start;
            }
            hi = std::max(hi, end);
        }
        if (include_sparse) return count + hi - lo - (v_pref[hi] - v_pref[lo]);
        return count + hi - lo - (v_pref[std::min(hi, pinned_end)] -
                                    v_pref[std::min(lo, pinned_end)]);
    };

    uint32_t win_idx = 0;
    for (int32_t q0 = 0; q0 < S; q0 += 128, ++win_idx) {
        const int32_t q1 = std::min<int32_t>(S, q0 + 128);
        const int32_t H  = q1 - q0;

        // Incremental histogram & occupancy-ordered span list update for newly active slash spans (s_start < q1)
        while (active_spans < spans.size() && spans[active_spans].s_start < q1) {
            const auto& sp = spans[active_spans];
            win_hist[sp.bucket] += 1;
            const int32_t c_clamped = std::clamp<int32_t>(sp.count, 1, 128);
            spans_by_cnt[c_clamped].push_back(static_cast<uint32_t>(active_spans));
            ++active_spans;
        }

        // Exact vertical pairs & synchronous 16-column systolic wave cycles in Q window [q0, q1)
        const int32_t n_vis_v       = v_pref[q1];
        const int64_t ver_steps_w   = (n_vis_v + 15) / 16;
        const int64_t ver_msa_cyc_w = (ver_steps_w * 32 * H + 127) / 128;

        // Tentatively place all active slash spans on MSA (complementary 128-wide parallelograms, Fig. 11),
        // then peel off sparsest spans (count = 1, 2, ...) to PAC Mode 3 until PAC & MSA reach exact equilibrium!
        int64_t msa_sl_w       = 0;
        int64_t msa_band_raw_w = 0;
        int32_t n_msa_spans    = 0;
        for (size_t si = 0; si < active_spans; ++si) {
            const int64_t mr = count_band_raw_pairs(q0, q1, spans[si].s_start, spans[si].s_end);
            const int64_t md = (mr > 0) ? count_band_dedup_pairs(q0, q1, spans[si].s_start, spans[si].s_end) : 0;
            m_raw_buf[si]    = mr;
            m_dedup_buf[si]  = md;
            msa_band_raw_w  += mr;
            msa_sl_w        += md;
            if (mr > 0) ++n_msa_spans;
        }

        auto calc_msa_cyc = [&](int64_t raw_pairs, int32_t n_sp) -> int64_t {
            // Complementary dense-slash pairing (2 parallelograms -> 128x128 tile @ 64 pairs/cyc; +128 if odd) + 64 SFU merge
            return ver_msa_cyc_w + (raw_pairs + 63) / 64 + ((n_sp & 1) ? 128 : 0) + 64;
        };

        int64_t pac_sl_w    = 0;
        std::fill_n(on_pac.begin(), active_spans, 0);
        // SSU 14-bucket threshold scan: route low-occupancy spans (up to bucket 5, count <= 60) to PAC Mode 3
        // strictly while PAC queue time stays <= simultaneous MSA runtime!
        for (int32_t cnt = 1; cnt <= 60; ++cnt) {
            for (uint32_t si : spans_by_cnt[cnt]) {
                const auto& sp = spans[si];
                const int64_t p_pairs = count_sparse_span_dedup_pairs(q0, q1, sp.idx_begin, sp.idx_end);
                const int64_t m_raw   = m_raw_buf[si];
                const int64_t m_dedup = m_dedup_buf[si];
                const int32_t next_nsp = n_msa_spans - (m_raw > 0 ? 1 : 0);
                const int64_t next_msa = calc_msa_cyc(msa_band_raw_w - m_raw, next_nsp);
                const int64_t next_pac = (pac_sl_w + p_pairs) * 2;

                if (next_pac <= next_msa) {
                    pac_sl_w       += p_pairs;
                    msa_band_raw_w -= m_raw;
                    msa_sl_w       -= m_dedup;
                    n_msa_spans     = next_nsp;
                    on_pac[si] = 1;
                } else {
                    goto done_vs_window_balance;
                }
            }
        }
    done_vs_window_balance:

        const int64_t m_cyc_w = calc_msa_cyc(msa_band_raw_w, n_msa_spans);
        const int64_t p_cyc_w = pac_sl_w * 2;
        auto& fetches = windows[win_idx % windows.size()];
        fetches.dense.clear();
        fetches.sparse.clear();
        const auto append = [](std::vector<Interval>& ranges, int32_t lo, int32_t hi) {
            // Spans and offsets are visited backwards, so K starts are nondecreasing.
            if (!ranges.empty() && lo <= ranges.back().second)
                ranges.back().second = std::max(ranges.back().second, hi);
            else
                ranges.emplace_back(lo, hi);
        };
        for (size_t j = active_spans; j > 0; --j) {
            const auto& sp = spans[j - 1];
            if (on_pac[j - 1]) {
                for (size_t si = sp.idx_end; si > sp.idx_begin; --si) {
                    const int32_t d = s_asc[si - 1];
                    if (d < q1) append(fetches.sparse, std::max(0, q0 - d), q1 - d);
                }
            } else {
                append(fetches.dense, std::max(0, q0 - sp.s_end), q1 - sp.s_start);
            }
        }
        const auto charge = [&](uint32_t group_size, int64_t& contig, int64_t& gather) {
            const uint32_t width = win_idx % group_size + 1;
            if (width == group_size || q1 == S) {
                const int64_t dense = count_fetches(q1, width, win_idx, false);
                contig += dense;
                gather += count_fetches(q1, width, win_idx, true) - dense;
            }
        };
        charge(use_multi_q_sram ? 3 : 1, st.kv_contig_tokens, st.kv_gather_tokens);
        charge(use_multi_q_sram ? 2 : 1, st.kv_contig_tokens_int8, st.kv_gather_tokens_int8);

        total_msa_slash_pairs += msa_sl_w;
        total_pac_slash_pairs += pac_sl_w;
        total_msa_cyc         += m_cyc_w;
        total_pac_cyc         += p_cyc_w;
        total_win_cyc         += std::max(m_cyc_w, p_cyc_w);
    }

    st.silenus_ver_exec_pairs = ver_pairs;
    st.silenus_msa_slash_exec = total_msa_slash_pairs;
    st.silenus_pac_slash_exec = total_pac_slash_pairs;
    st.silenus_total_exec     = ver_pairs + total_msa_slash_pairs + total_pac_slash_pairs;
    st.kv_tokens_fetched      = st.kv_contig_tokens + st.kv_gather_tokens;
    st.msa_cycles             = total_msa_cyc;
    st.pac_cycles             = total_pac_cyc;
    st.balanced_exec_cycles   = total_win_cyc;
    return st;
}

} // namespace silenus
