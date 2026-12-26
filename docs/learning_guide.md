# GPU Design from Scratch: Hands-On Learning Guide (NAM / ENKI Project)

> **Language / Dil / 语言:** **English** | [Türkçe](learning_guide_tr.md) | [简体中文](learning_guide_zh.md)

Welcome! This repository is not just a collection of architecture slides—it is a **live, runnable GPU engineering laboratory** covering the **NAM** compute platform and its **ENKI-1** (Blackwell B200-class) and **ENKI-2** (Rubin-class) datacenter GPUs. You can inspect, modify, synthesize, formally prove, and execute every layer from YAML specs and **synthesizable SystemVerilog RTL**, through **real Yosys 0.52 Full-SoC ASIC synthesis (`LTP = 87`, all 12 modules `< 100`) + SAT Formal Equivalence** and **Verilator 5.032 C++ RTL simulation** (including a full **1-layer Mini-Transformer**), up to our 16-opcode 64-bit **`CUNEI v2.0`** GPU ISA, **`namc v2.0`** Python compiler, and interactive Roofline / 72-GPU cluster dashboard (**146/146** automated checks + **81/81 `$equiv`** SAT-proven).

Follow these 7 hands-on steps to learn how a modern AI datacenter GPU works from the inside out.

---

## Big Picture: Repository Map

```text
gpuu/
├── specs/          ← Layer 1: Architectural Single Source of Truth (enki1_config.yaml, enki2_config.yaml)
├── docs/           ← Layer 2: Engineering Documentation + Trilingual Learning Guides (TR / EN / ZH)
├── rtl/ & tb/      ← Layer 3: Synthesizable SystemVerilog RTL + Native Icarus Verilog 12.0 Testbenches
├── synth/          ← Layer 4: Real Yosys 0.52 ASIC Gate-Level Synthesis + Post-Synthesis GL-Sim
├── verilator/      ← Layer 5: Native C++ Verilator 5.032 RTL Silicon Simulator
├── isa/ & nam/     ← Layer 6: 64-bit CUNEI ISA (.cunei), EnkiVM, and Python @nam.kernel Compiler (namc)
├── experiments/    ← Layer 7: Reproducible TE.QUANT.HAD Hadamard MXFP4 Quantization Benchmark
└── sim/ & reports/ ← Layer 8: Roofline / 72-GPU Cluster Simulators, SVGs & 5-Tab Interactive Dashboard
```

---

## Step 1: Understand the Architecture & Budgets (`specs/` and `docs/`)

Every real GPU begins with a mathematically consistent numerical budget. All simulators, RTL checks, and VM models in this repo read directly from `specs/`:

- **ENKI-1 (`specs/enki1_config.yaml` — Blackwell B200-Class):**
  - 4nm dual-reticle CoWoS-L (2 × 800 mm² = **1,600 mm²**, **208B** transistors, **1,000 W TDP**).
  - **160 active SMs** (176 physical) @ 1.92 GHz → **10.07 PFLOPS dense / 20.13 PFLOPS sparse FP4**, **5.03 / 10.07 PFLOPS FP8**.
  - **192 GB HBM3e** (**8,192 GB/s**), **128 MB** unified coherent L2 (**15.73 TB/s**), **10 TB/s `EnkiBridge-10T`** D2D bridge, 18× **`EnkiLink-5`** (**1.8 TB/s**).
- **ENKI-2 (`specs/enki2_config.yaml` — Rubin-Class) + `ENKI-Pod72` Rack:**
  - 3nm GAA dual-reticle CoWoS-L+ (2 × 820 mm² = **1,640 mm²**, **288B** transistors, **1,400 W** liquid-cooled TDP).
  - **192 active SMs** (208 physical) @ 2.00 GHz → **18.87 PFLOPS dense / 37.75 PFLOPS sparse FP4**.
  - **288 GB HBM4** (**13,107.2 GB/s**), **192 MB L2** (**24.58 TB/s**), **16 TB/s `EnkiBridge-16T`**, 18× **`EnkiOptic-6`** CPO (**3.6 TB/s**).
  - **`ENKI-Pod72` (72-GPU Rack):** 18 compute trays × 4 ENKI-2 + 9 optical switches, **1.359 / 2.718 EFLOPS FP4**, **20.736 TB HBM4**, **120 kW** 100% direct-to-chip liquid cooling.

---

## Step 2: Simulate Synthesizable SystemVerilog RTL with Icarus Verilog 12.0 (`rtl/` and `tb/`)

Hardware architecture becomes silicon through **SystemVerilog RTL**. Under `rtl/`, you can read every building block of ENKI-1:

- `rtl/pkg/enki_pkg.sv`: OCP MXFP4/FP8/BF16/E8M0 precision encodings, constants, and 64-bit `CUNEI` opcodes.
- `rtl/tensor_core/mx_tensor_core.sv`: **8-stage pipelined Block-Floating-Point (Kulisch-style) 5th-Gen Tensor Core** (`E2M1/E4M3/BF16` → FP32 accumulator).
- `rtl/tensor_core/fwht_h32_unit.sv` & `ocp_mx_quantizer.sv`: Multiplier-free 32-point Walsh-Hadamard butterfly unit fused into the hardware Transformer Engine v2 MXFP4 quantizer.
- `rtl/sm/cunei_decoder.sv`, `warp_scheduler.sv`, `streaming_multiprocessor.sv`: 64-bit `CUNEI` decoder, dual-issue GTO warp scheduler with RAW/WAW scoreboard, and SM datapath.
- `rtl/memory/hbm_controller.sv`, `l2_cache_slice.sv` & `rtl/interconnect/d2d_bridge.sv`: 16-bank open-page HBM controller with Hamming(39,32) SECDED ECC, MESI directory L2 slice, and 512-bit credit + CRC-16 replay `EnkiBridge-10T` D2D bridge.
- `rtl/top/enki1_soc_top.sv`: Integrated mini-SoC tying together SM execution, 32-lane synchronous `VTILE`/`QTILE` tile banks (`0x050..0x05C`), Tensor Core, Hadamard quantizer, IEEE-754 hardware `softmax_row_unit.sv`, HBM controller, AXI4-Lite, and JTAG/PMU (`IDCODE=0xE4C10001`).

**Run all 12 native Icarus Verilog suites (71/71 checks PASS):**
```bash
cd <repo-root>  # navigate to your cloned NAM / ENKI repository
bash tb/run_rtl_tests.sh
```

---

## Step 3: Real Yosys 0.52 ASIC Gate-Level Synthesis & Timing Closure (`synth/`)

Passing RTL simulation is only half the battle—real hardware must synthesize cleanly to standard logic gates (`NAND`, `NOR`, `XOR`, `MUX`, `DFF`) with a short critical path (**Longest Topological Path — LTP**):

- **Phase 5 (Before):** `mx_tensor_core.sv` chained combinational FP32 adders → **`LTP = 784`**, **`332,227` cells**.
- **Phase 6 → Phase 8 (Full-SoC Timing Closure — All 12 Modules `< 100` LTP!):** Re-architected `mx_tensor_core` (8-stage Block-FP), `ocp_mx_quantizer`, `hbm_controller`, `fp32_fma_pipe`, and added hardware `softmax_row_unit` (`LTP = 39`, `12,137` cells, `1,115` DFFs):
  - **`enki1_soc_top` (Full SoC)**: **`LTP: 784 → 308 → 87`** (**9.01× faster**, strictly `< 100`!), `831,504` cells, `63,296` DFFs.
  - **`mx_tensor_core`**: **`LTP: 784 → 69`** (**11.36×**), `56,326` cells (`5.90×` smaller), `3,167` DFFs.
  - **`ocp_mx_quantizer`**: **`LTP: 308 → 81`** (`3.80×`), **`hbm_controller`**: **`275 → 45`** (`6.11×`), **`fp32_fma_pipe`**: **`139 → 63`** (`2.21×`), **`softmax_row_unit`**: **`LTP = 39`**.
  - **Post-Synthesis Gate-Level Simulation (24/24 PASS):** `cunei_decoder_gates.v` (**18/18 PASS**, all 16 CUNEI v2.0 opcodes) + `fwht_h32_unit_gates.v` (**6/6 PASS**, 32/32 lanes bit-exact).
  - **Yosys SAT Formal Equivalence (`synth/run_formal_equiv.sh`):** **81/81 `$equiv` cells SAT-PROVEN** (`cunei_decoder` RTL === synthesized gates across all $2^{65}$ inputs).

**Run full ASIC synthesis + GL-Sim:**
```bash
bash synth/run_yosys_synth.sh
cat synth/out/synthesis_report.md
```

---

## Step 4: ENKI's Signature Innovation — `TE.QUANT.HAD` (`experiments/`)

Standard Blackwell OCP MXFP4 (32-element blocks with a shared `E8M0` scale) suffers heavy quantization error when LLM activations have single-channel outliers. ENKI introduces two hardware-fused quantization modes with **0 new opcodes** (`TE.QUANT` `0x05`, `flags[4]=hadamard`, `flags[5]=half_scale`):

- **`TE.QUANT.HAD`:** A 5-stage **multiplier-free** `H32` Walsh-Hadamard transform (`fwht_h32_unit.sv`) spreads outlier energy uniformly across all 32 lanes before quantization, cutting LLM outlier **MSE by 7.64×** (`2.8274 → 0.3700`) and boosting **SQNR by +8.89 dB** (`12.57 → 21.46 dB`).
- **`TE.QUANT.HAD.HS`:** Adds hardware `E8M0` half-scale clip selection for an additional **4.14×** MSE reduction at clip boundaries.
- **Measured Yosys 0.52 Cost:** Only **15,337 gates** (`1,026` DFFs, **`LTP = 38`**, **0 multipliers**, **6/6 GL-Sim PASS**) — just **2.22%** of the full `enki1_soc_top` SoC!

**Reproduce the experiment:**
```bash
python3 experiments/hadamard_a46_exp.py
```

---

## Step 5: `CUNEI v2.0` ISA & `namc v2.0` Compiler → Real Verilator 5.032 RTL Silicon (`isa/`, `nam/`, `verilator/`)

Analogous to NVIDIA's **PTX + CUDA**, the **NAM** stack provides the fixed 64-bit **`CUNEI v2.0`** (`.cunei`, **16 opcodes**: adding hardware `LOOP.DEC`, `BNEZ`/`JMP`, `VSUB.F32`, `ACT.SILU`, symbolic labels, and `--check` static linter) and the **`namc v2.0`** Python `@nam.kernel` compiler (supporting `for _ in range(N):` loops, `nam.silu(x)`, and an IR optimizer). `namc` runs kernels on **both** `EnkiVM` (`backend="vm"`) **and** the native C++ **Verilator 5.032 RTL binary** (`verilator/build/enki1_rtl_sim`, `backend="rtl"`), dumping `.vcd` waveforms and reading hardware PMU counters!

**Run the full compiler-to-silicon pipeline:**
```bash
# 1. Assemble and execute CUNEI v2.0 kernels (matmul_fp4, flash_attention_mini, swiglu_ffn)
python3 isa/run_kernels.py
python3 -m unittest discover -s isa/tests -v        # 17/17 PASS

# 2. Build Verilator 5.032 C++ RTL binary and run all 6 silicon kernels + Phase 8 Mini-Transformer A/B
bash verilator/build_verilator.sh
python3 nam/demo_end_to_end.py                      # saxpy, fma, quant_hadamard, matmul_fp4_had, loop_accum, swiglu + .vcd
python3 nam/mini_transformer_silicon.py             # 1-layer Mini-Transformer A/B on real Verilator RTL!
python3 -m unittest discover -s nam/tests -v        # 15/15 PASS
```
*Highlight:* All 6 silicon kernels pass with `abs_err=0.00`, and **`nam/mini_transformer_silicon.py`** runs a full 1-layer Transformer (`d_model=32, seq_len=4, d_ff=32`, Self-Attention + hardware `SOFTMAX.ROW` + SwiGLU FFN) 100% on Verilator RTL (`156` dispatches/mode): ENKI `TE.QUANT.HAD.HS` cuts Output `Y` MSE **2.40×** (`+3.81 dB` vs True FP32; **2.29×** vs Hard-SiLU golden) and Attention MSE **35.87×** (`CosSim 0.7896 → 0.9946`).

---

## Step 6: Roofline, 72-GPU Cluster Simulator & 5-Tab Interactive Dashboard (`sim/` and `reports/`)

Before taping out silicon, GPU architects use Roofline models and distributed cluster simulators (Tensor / Pipeline / MoE Expert Parallelism) to expose compute vs. memory bottlenecks:

```bash
python3 sim/generate_reports.py
python3 sim/enki2_cluster_sim.py
python3 -m unittest discover -s sim/tests -v        # 19/19 PASS
xdg-open reports/dashboard.html
```
Inside `reports/dashboard.html` (zero-CDN, 5-tab dark UI), you can compare **ENKI-1 vs ENKI-2**, click die/rack blocks to learn their roles, drag batch-size / precision / GPU-count sliders for live Roofline & `tok/s` updates, inspect **ENKI-Pod72 vs GB200 NVL72**, and explore **Tab 5** for live Yosys 0.52 Timing Closure (`LTP: 784 → 69`) and `TE.QUANT.HAD` hardware results.

---

## Step 7: Honest Engineering Scope & Limitations

This repo is a genuine **digital front-end**, architecture, and compiler lab—not a tapeout-ready TSMC GDSII:
- **What is real:** Synthesizable SystemVerilog RTL passing 12/12 Icarus Verilog suites (`71/71`), real Yosys 0.52 gate-level netlists with Full-SoC Timing Closure (`enki1_soc_top` `LTP = 87`, all 12 modules `< 100`, incl. `softmax_row_unit` `LTP = 39`), `24/24` post-synthesis GL-Sim (`cunei_decoder` 18/18 + `fwht_h32_unit` 6/6), Yosys SAT Formal Equivalence (`81/81 $equiv` proven), native Verilator 5.032 C++ RTL execution with `.vcd` waveforms (`6/6` kernels + 1-layer Mini-Transformer A/B), a working `namc v2.0` compiler, and reproducible Hadamard MXFP4 experiments (**146/146** checks + SAT Proof PASS).
- **Out of scope (physical back-end):** Commercial 4nm/3nm PDK Place-and-Route (PnR), post-route STA / CTS / IR-drop / DRC-LVS, full 160-SM + 128 MB SRAM macro floorplan, and transistor-level analog HBM3e/HBM4, 200G PAM4 SerDes, or silicon photonics CPO PHYs.

> **AI-Assisted Engineering Transparency:** This repository was created using AI-assisted engineering workflows under human architectural direction, research scoping, and quality review. Every metric and claim in this guide is backed by deterministic local EDA tools (`iverilog 12.0`, `verilator 5.032`, `yosys 0.52` + SAT equivalence) and 146/146 reproducible automated checks that you can re-run yourself.

---

## Quick Command Reference (146/146 Checks + SAT Proof)

| Goal | Command (`make` / direct) |
| :--- | :--- |
| Run Full Test Suite (RTL + ISA + NAM + Sim) | `make test` (or `bash tb/run_rtl_tests.sh && python3 -m unittest discover -s isa/tests -v && python3 -m unittest discover -s nam/tests -v && python3 -m unittest discover -s sim/tests -v`) |
| Run Yosys 0.52 ASIC Synthesis + 14/14 GL-Sim | `make synth` (`bash synth/run_yosys_synth.sh`) |
| Build Verilator 5.032 + End-to-End Silicon Demo | `make verilator && make demo` (`bash verilator/build_verilator.sh && python3 nam/demo_end_to_end.py`) |
| Reproduce `TE.QUANT.HAD` Quantization Experiment | `python3 experiments/hadamard_a46_exp.py` |
| Regenerate Reports, SVGs & HTML Dashboard | `make reports` (`python3 sim/generate_reports.py && python3 sim/enki2_cluster_sim.py`) |
| Open Interactive 5-Tab Dashboard | `xdg-open reports/dashboard.html` |
