# SILENUS: Hardware Design & Functional Verification


## Project Overview
This document outlines the hardware design and functional verification process for the SILENUS project. The core hardware modules (PAC and MSA) are implemented using [SpinalHDL](https://spinalhdl.github.io/SpinalDoc-RTD/master/index.html), a modern, high-level hardware description language that facilitates efficient and flexible hardware design.


## Directory Structure
Hardware files are organized as follows:

* **SpinalHDL Source Code:** `hw/spinal/SILENUS` (`PAC/`, `MSA/`, and `Config.scala`)
* **Verification, Golden Model & Testbenches:** `hw/spinal/SILENUS/Testing`
* **Generated Verilog RTL:** `hw/gen/SILENUS/` (created after running Verilog generation)
* **Simulation Waveforms (VCD):** `simWorkspace/` (created after running Iverilog verification)


## Environment Setup
### Recommended: Pre-configured Environment (only for the Hardware part)

We have prepared a ready-to-use development environment for you, which can be accessed via `docker pull` ([Docker Hub](https://hub.docker.com/r/victorchan433/silenus-dev/tags)).

```bash
docker pull victorchan433/silenus-dev

docker run --rm -it victorchan433/silenus-dev /bin/bash

# After entering the container
cd /workspace
git clone https://github.com/CLab-HKUST-GZ/SILENUS-HPCA27-AE.git

# Navigate to the hardware project's root directory
cd SILENUS-HPCA27-AE/hardware/SILENUS/
```


## Generating Verilog RTL

Follow these steps to generate the Verilog RTL from the SpinalHDL source code.

The process uses SBT (Simple Build Tool) to compile the Scala-based SpinalHDL code and execute the generator.

All SpinalHDL components can generate Verilog RTL.
We provide examples for the main SILENUS hardware modules below:

```bash
# Launch the SBT (Simple Build Tool) interactive shell
cs launch sbt

# Within the sbt shell, compile the project's source code
compile

# Generate Verilog files for Polymorphic Attention Core (PAC) PE
runMain SILENUS.PAC.PE_INT8_Gen

# Generate Verilog files for Main Systolic Array (MSA) modules
runMain SILENUS.MSA.MSA_PE_INT8_Gen
runMain SILENUS.MSA.MSA_QBlock_INT8_Gen
runMain SILENUS.MSA.MSA_Row_INT8_Gen
runMain SILENUS.MSA.MSA_SA_INT8_Gen

# Wait for the "[success]" message, which indicates completion
```
The generated Verilog files can be found in the following output directory:
`hw/gen/SILENUS/`.


## Functional Verification with Iverilog

To run the functional verification suite, you'll use the SBT environment to launch Iverilog simulations.

The testbench reports DUT (Device Under Test) results and logs a comparison against an independent Scala golden reference model directly to your terminal (green `√ Correct` for matched results and red `× Incorrect` for mismatches), while saving VCD waveforms under `simWorkspace/`.

### Running the Complete Test Suite
This command executes all three verification tests (`PAC_PE_INT8`, `MSA_Row_INT8`, and `MSA_SA_INT8`) in sequence.

```bash
# Make sure you're still in the sbt shell

# (Optional) If you've modified the source code, re-compile the project first
compile

# Run the complete functional test suite
runMain SILENUS.Testing.OverallFunctionalTest
```

A successful run ends with the following summary:

```text
[Summary] SILENUS Functional Tests
Test Module              | Checked  | Passed   | Failed   | Result
PAC_PE_INT8              | 581      | 581      | 0        | PASS
MSA_Row_INT8             | 201      | 201      | 0        | PASS
MSA_SA_INT8              | 182      | 182      | 0        | PASS
Total                    | 964      | 964      | 0        | PASS
```

All three modules must pass for the command to exit successfully. Recorded module failures or nonfatal simulation errors allow the later modules to run; the final summary identifies unsuccessful or empty modules and exits with a nonzero status.

### Running the Individual Test Suite
The `OverallFunctionalTest` suite is composed of several independent test modules below.

You can also execute these tests individually.

Make sure you are inside the SBT shell before running these commands.

```bash
# Make sure you're still in the sbt shell

# 1. Test for Polymorphic Attention Core (PAC) PE (INT8)
# Verifies all six functional modes: Vertical Sum, Slash Sum, Top-K compare-and-forward,
# Q-K MAC, 16-input Block Mean, and Polynomial MAC.
runMain SILENUS.Testing.TestCase.Test_PAC_PE_INT8

# 2. Test for Main Systolic Array (MSA) Row (INT8)
# Verifies Q double buffering, streaming MACs, and two-stream K0/K1 bypass routing
# across 4 QBlocks x 2 PEs (including migrated PE and QBlock cases).
runMain SILENUS.Testing.TestCase.Test_MSA_Row_INT8

# 3. Test for Main Systolic Array (MSA) 2D Systolic Array (INT8)
# Verifies continuous streaming dot products, overlapping outputs, KSelect alignment,
# and overlapped Q bank updates under two configurations (PECount = 1 and PECount = 2).
runMain SILENUS.Testing.TestCase.Test_MSA_SA_INT8

# Tests are finished. To exit the sbt shell, type
exit
```

For detailed test coverage, check-count definitions, and per-module waveform locations, see the [testing guide](hw/spinal/SILENUS/Testing/README.md).
