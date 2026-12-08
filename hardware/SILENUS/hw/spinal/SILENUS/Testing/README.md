# SILENUS Functional Verification Guide

This document summarizes the scope, golden reference models, and verification targets of SILENUS's four hardware functional test suites. For Docker environment setup and SBT launch instructions, see the [project README](../../../../README.md#environment-setup).

## Overview

`OverallFunctionalTest` compiles the SpinalHDL/Verilog sources and runs all four Verilator test suites sequentially. Every check compares DUT outputs against independent Scala golden models, prints green `√ Correct` / red `× Incorrect` results in the terminal, and exits with a nonzero status if any module fails, errors, or executes zero checks.

| Test Module | DUT | Core Verification Scope | Checks | Waveform (FST) |
| --- | --- | --- | ---: | --- |
| `Test_PAC_PE_INT8` | `PAC/PE_INT8` | All 6 PAC PE modes (accumulation, max/index, Top-K, MAC, block mean) | 581 | `simWorkspace/PE_INT8/test/wave.fst` |
| `Test_MSA_Row_INT8` | `MSA/MSA_Row_INT8` | Q double buffering, streaming MACs, K0/K1 two-stream bypass routing | 201 | `simWorkspace/MSA_Row_INT8/test/wave.fst` |
| `Test_MSA_SA_INT8` | `MSA/MSA_SA_INT8` | 2D systolic streaming dot products, `KSelect` alignment, overlapped Q loading | 182 | `simWorkspace/MSA_SA_INT8_PE{1,2}/test/wave.fst` |
| `Test_ExpTaylor3_FP16` | `SFU/Exp/ExpTaylor3_FP16` | Q22 Taylor3 FP16 `exp(x)` accuracy, special cases, reset/bubble protocol, full 16-bit sweep | 65,674 | `simWorkspace/ExpTaylor3_FP16/test/wave.fst` |
| **Total** | | | **66,638** | |

> Note: Each check record may validate multiple signals or an entire output vector simultaneously (e.g., all PE lanes and K exits in one cycle).

## Test Infrastructure & Golden Models

* `OverallFunctionalTest.scala`: Top-level runner executing all four suites in order and reporting the combined summary.
* `TestCase/TestUtils.scala`: Shared terminal comparison tables, per-module `PASS` / `FAIL` / `ERROR` / `EMPTY` tracking, and failure diagnostics.
* `GoldenModels/INT8Golden.scala`: `BigInt`-based signed INT8/INT32 reference arithmetic (wrapping MAC, dot product, and signed arithmetic-shift mean `>> 4`).
* `GoldenModels/ExpFP16Golden.scala`: Pure software reference of the Q24 range-reduction and Q22 third-order Estrin polynomial `exp(x)` datapath with round-to-nearest-even FP16 encoding.

## Module Verification Details

### 1. `Test_PAC_PE_INT8` (581 checks)
Run inside SBT: `runMain SILENUS.Testing.TestCase.Test_PAC_PE_INT8`

Verifies the unified datapath of a single INT8/INT32 PAC processing element across all six functional modes (using both corner/extreme INT8 cases and structured common input batches):
* **Mode 1 — Vertical Sum:** Prefix accumulation and running maximum/index tracking (`Loop_Acc_Out`, `Loop_Max_*`), also covering AMBS block-score sum/max.
* **Mode 2 — Slash Sum:** Chain-based accumulation (`Chain_Acc_In`) and chain max/index comparison and propagation.
* **Mode 3 — Top-K PE:** Serial compare-and-forward behavior, checking combinational minimum forwarding (`Chain_Max_*_Out`) before the clock edge and retained maximum/index (`Loop_Max_*_Out`) after the edge.
* **Mode 4 — Q-K MAC:** Signed multiply-accumulate `A * B + Chain_Acc_In`, including a 7 × 7 × 3 operand/base grid.
* **Mode 5 — Block Mean:** 16-input local accumulation counter, `Sum_Vld` assertion at block boundaries, signed arithmetic-shift mean (`RegAcc >> 4`) on `Loop_Acc_Out`, consecutive block restarts, and idle output hold.
* **Mode 6 — Polynomial MAC:** Signed multiply-accumulate `A * B + C` used to assist nonlinear exponential evaluation, tested over the same 7 × 7 × 3 grid.

### 2. `Test_MSA_Row_INT8` (201 checks)
Run inside SBT: `runMain SILENUS.Testing.TestCase.Test_MSA_Row_INT8`

Verifies a single MSA row instantiated with **4 QBlocks × 2 PEs (8 parallel lanes)**, covering PE-level, QBlock-level, and Row-level behaviors in one continuous simulation:
* **Q Double Buffering:** Parallel Q preload into the inactive bank, hold behavior when `QLoadEn = 0`, pre-edge/post-edge `QLoad_Out` forwarding, and overlapped bank loading during active computation.
* **Streaming INT8 MACs:** Signed MACs across all 8 lanes with distinct Q, K, and PSum streams, including INT8 boundary/extreme values and large accumulator offsets.
* **Two-Stream K Routing & Bypass:** Three routing patterns—pure `K0` compute chain (1 cycle/PE), `K0`/`K1` split injection at `QB2` (complementary two-stream bypass execution), and pure `K1` bypass selection—checking all 8 `PSum_Out` lanes plus independent `KChain_Out` and `KBypass_Out` exits every cycle.

### 3. `Test_MSA_SA_INT8` (182 checks)
Run inside SBT: `runMain SILENUS.Testing.TestCase.Test_MSA_SA_INT8`

Verifies the 2D Block-Bypass Main Systolic Array under two configurations—**4 rows × 4 QBlocks × 1 PE** (79 checks) and **4 rows × 4 QBlocks × 2 PEs** (103 checks), scaled down from the default `128 × 8 × 16` array for fast simulation:
* **Continuous Streaming Dot Products:** Multi-cycle streaming K vectors producing fully overlapped 4-row dot products across all output lanes, compared against `INT8Golden.dot` with zero-output verification on idle lanes/drain cycles.
* **Two-Stream Split Alignment:** Verifies that `KSelectTop` propagates down the rows via per-row pipeline registers in lockstep with the `K0`/`K1` wave fronts so `K1` seamlessly takes over from `QB2` onward.
* **Overlapped Q-Bank Switching:** Systolic top-to-bottom Q loading into the inactive bank (Bank1 loaded during Bank0 computation, then Bank0 reloaded during Bank1 computation) without disturbing active outputs.

### 4. `Test_ExpTaylor3_FP16` (65,674 checks)
Run inside SBT: `runMain SILENUS.Testing.TestCase.Test_ExpTaylor3_FP16`

Verifies the 3-stage, II=1 FP16 exponential unit (`FRAC_W = 22`) for **bit-exact** agreement on both `OutValid` and all 16 bits of `Y_FP16` against `ExpFP16Golden`:
* **Directed & Boundary Inputs:** Representative negative values (`-0.001` to `-17.328125`) and format/range boundaries (min/max subnormals, normal/subnormal transition, near `-ln(2)`, and around the zero underflow cutoff).
* **Special-Value Domain Rules:** `±0 -> 0x3c00 (1.0)`, `-∞` and inputs at/below the underflow cutoff `-> 0x0000`, and positive nonzero values / NaNs `-> 0x7e00` (canonical quiet NaN).
* **Pipeline & Reset Protocol:** Back-to-back traffic, bubbles with changing invalid input data verifying `Y_FP16` hold, asynchronous reset deassertion/assertion, and in-flight pipeline flush followed by clean restart.
* **Common Range & Exhaustive Sweep:** 65 consecutive inputs from `0` to `-16` (step `-0.25`), followed by an exhaustive continuous sweep across all **65,536** possible 16-bit FP16 encodings (`0x0000`–`0xffff`).

> Note: Legacy `_Sim` entry points (`SILENUS.PAC.PE_INT8_Sim`, `SILENUS.MSA.MSA_{PE,QBlock,Row,SA}_INT8_Sim`) remain available and delegate directly to the corresponding suites above.
