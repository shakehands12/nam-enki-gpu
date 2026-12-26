# NAM Platform — ENKI-1 Microarchitecture & Compute Specification

**Platform:** `NAM` | **Codename:** `ENKI-100` | **Class:** Blackwell-Class (NVIDIA B200-Tier) Datacenter GPU  
**Process Node:** 4nm-Class (4NP Custom EUV FinFET) | **Packaging:** CoWoS-L Dual-Reticle Chiplet (2× 800 mm²)  
**Single Source of Truth:** [`specs/enki1_config.yaml`](../specs/enki1_config.yaml)

---

## 1. Executive Summary

**ENKI-1** is the flagship first-generation datacenter GPU of the **NAM** compute platform, engineered for trillion-parameter Large Language Models (LLMs), Mixture-of-Experts (MoE) training and inference, and next-generation High-Performance Computing (HPC). Built on a **dual-reticle chiplet** architecture, two symmetric 800 mm² dies (`Die-0` and `Die-1`) are unified across five CoWoS-L Local Silicon Interconnect (LSI) bridges via a **10 TB/s** bidirectional coherent Die-to-Die (`EnkiBridge-10T`) interconnect, exposing a **single unified (NUMA-free) GPU** to software.

| Key Parameter | ENKI-1 Specification |
| :--- | :--- |
| Total Transistors | **208.0 Billion** (2 × 104.0 Billion) |
| Total Silicon Die Area | **1,600.0 mm²** (2 × 800.0 mm²) |
| Active SMs / TPCs / GPCs | **160 SMs** / 80 TPCs / 16 GPCs (Physical: 176 SMs / 88 TPCs) |
| 5th-Gen Tensor Cores | **640** (4 per SM) |
| Clock Frequency (Base / Boost) | **1.65 GHz / 1.92 GHz** |
| Peak FP4 (MXFP4) Throughput (Dense / 2:4 Sparse) | **10.066 PFLOPS / 20.133 PFLOPS** |
| Peak FP8 (MXFP8) Throughput (Dense / 2:4 Sparse) | **5.033 PFLOPS / 10.066 PFLOPS** |
| Peak BF16 / FP16 Throughput (Dense / 2:4 Sparse) | **2.517 PFLOPS / 5.033 PFLOPS** |
| Main Memory (HBM3e) | **192 GB** (8 × 24 GB stacks), **8,192 GB/s** (8.192 TB/s) |
| Unified Coherent L2 Cache | **128 MB** (32 × 4 MB slices), **15,728.64 GB/s** |
| Die-to-Die (D2D) Interconnect | **10,000 GB/s** (10.0 TB/s bidir), 14.5 ns latency |
| Scale-Up Fabric (NVLink-5 Class) | 18 × `EnkiLink-5` = **1,800 GB/s** (1.8 TB/s bidir) |
| TDP (Thermal Design Power) | **1,000 W** (700 W – 1,200 W configurable) |

---

## 2. Dual-Reticle Compute Hierarchy

ENKI-1's compute hierarchy is completely symmetric across both dies:

```text
ENKI-1 — NAM Platform (208B Transistors, 160 Active SMs, 1000W TDP)
├── Die-0 (104B Transistors, 800 mm², 8 GPCs, 40 Active / 44 Physical TPCs, 80 Active / 88 Physical SMs)
│   ├── GPC 0..7 (Per GPC: 5 Active TPCs = 10 Active SMs; 4 spare TPCs = 8 spare SMs die-wide)
│   ├── 64 MB L2 Cache (16 × 4 MB Slices) + Coherence Directory
│   ├── 4 × HBM3e Memory Controllers (96 GB, 4,096 GB/s)
│   └── 9 × EnkiLink-5 + PCIe Gen6 x16 + DE / RAS / TEE-I/O
│
│   ◄═══════════ EnkiBridge-10T: 10 TB/s (5 TB/s/dir) Coherent D2D ═══════════►
│
└── Die-1 (104B Transistors, 800 mm², 8 GPCs, 40 Active / 44 Physical TPCs, 80 Active / 88 Physical SMs)
    ├── GPC 8..15 (Per GPC: 5 Active TPCs = 10 Active SMs; 4 spare TPCs = 8 spare SMs die-wide)
    ├── 64 MB L2 Cache (16 × 4 MB Slices) + Coherence Directory
    ├── 4 × HBM3e Memory Controllers (96 GB, 4,096 GB/s)
    └── 9 × EnkiLink-5 + Aux I/O + DE / RAS / TEE-I/O
```

### 2.1 Yield Harvesting
To preserve wafer yield on near-reticle-limit 800 mm² dies, each die physically fabricates **44 TPCs (88 SMs)** with **40 TPCs (80 SMs)** enabled as active. The 4 spare TPCs (8 spare SMs) die-wide provide defect tolerance. All peak throughput equations use **160 active SMs**.

### 2.2 Streaming Multiprocessor (SM) Microarchitecture
Each ENKI-1 SM is partitioned into **4 identical sub-partitions** for high occupancy and low-latency tensor execution:

| SM Sub-Unit | Per Sub-Partition | Per SM | Full GPU (160 Active SMs) |
| :--- | :---: | :---: | :---: |
| Warp Scheduler | 1 | 4 | 640 |
| Instruction Dispatch Unit | 2 | 8 | 1,280 |
| 5th-Gen Tensor Core | 1 | 4 | 640 |
| FP32 SIMT Cores | 32 | 128 | 20,480 |
| FP64 SIMT Cores | 16 | 64 | 10,240 |
| INT32 SIMT Cores | 16 | 64 | 10,240 |
| Special Function Units (SFU) | 4 | 16 | 2,560 |
| Load/Store Units (LD/ST) | 8 | 32 | 5,120 |
| Register File (32-bit registers) | 16,384 (64 KB) | 65,536 (256 KB) | 10,485,760 (40 MB) |
| **Tensor Memory (TMEM)** | 64 KB | **256 KB** | **40 MB** |
| L1 Cache / Shared Memory (SMEM) | Shared | **256 KB** (up to 228 KB SMEM) | **40 MB** |
| TMA (Tensor Memory Accelerator) | SM-level | 1 | 160 |

- **Warp & Thread Occupancy:** Warp size is 32 threads. Each SM supports up to **64 resident warps (2,048 threads)** and 32 thread blocks (CTAs), yielding **327,680 concurrent threads** across the GPU.
- **Tensor Memory (TMEM):** A signature Blackwell-class SM innovation—**256 KB of dedicated TMEM SRAM per SM** directly holds Tensor Core accumulators and intermediate matrix tiles, relieving Register File pressure and feeding asynchronous MMA pipelines without stalls.

---

## 3. 5th-Gen Tensor Cores & 2nd-Gen Transformer Engine

### 3.1 OCP Microscaling (MX v1.0) Data Formats
ENKI-1's 5th-Gen Tensor Cores pair with the **2nd-Gen Transformer Engine (TE v2)** to support **block-level microscaling**. Each **32-element block** (`mx_block_size = 32`) shares an **8-bit `E8M0` scale factor** (unsigned exponent, `bias = 127`), preserving dynamic range at ultra-low precisions (FP4/FP6) while maintaining near-FP16 model quality.

| Format | Total Bits | Sign (S) | Exp (E) | Mantissa (M) | Exp Bias | Block Size / Scale | Accumulator |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MXFP4 (E2M1)** | 4 | 1 | 2 | 1 | 1 | 32 / `E8M0` (bias=127) | FP32 |
| **MXFP6 (E3M2)** | 6 | 1 | 3 | 2 | 3 | 32 / `E8M0` (bias=127) | FP32 |
| **MXFP8 (E4M3)** | 8 | 1 | 4 | 3 | 7 | 32 / `E8M0` (bias=127) | FP32 |
| **MXFP8 (E5M2)** | 8 | 1 | 5 | 2 | 15 | 32 / `E8M0` (bias=127) | FP32 |
| **BF16** | 16 | 1 | 8 | 7 | 127 | None (Optional tensor scale) | FP32 |
| **FP16** | 16 | 1 | 5 | 10 | 15 | None | FP32 / FP16 |
| **TF32** | 19 | 1 | 8 | 10 | 127 | None | FP32 |
| **FP32** | 32 | 1 | 8 | 23 | 127 | None | FP32 |
| **FP64** | 64 | 1 | 11 | 52 | 1023 | None | FP64 |

### 3.2 Hardware MX Dot-Product Equation
For a 32-element block of operands $A$ and $B$, the pipelined Block-Floating-Point Tensor Core evaluates:

$$C_{\text{FP32}} \leftarrow C_{\text{FP32}} + \left(2^{(S_A - 127)} \cdot 2^{(S_B - 127)}\right) \sum_{k=0}^{31} \text{decode}(a_k) \cdot \text{decode}(b_k)$$

where $S_A, S_B \in [0, 255]$ are the block `E8M0` scale bytes. In hardware, the combined exponent $(S_A + S_B - 254)$ is computed with an integer adder, the 32-lane dot product is accumulated in a wide fixed-point Kulisch-style tree, and the normalized result is added into the **FP32 TMEM accumulator**.

### 3.3 2nd-Gen Transformer Engine (TE v2) & `TE.QUANT.HAD`
- **Dynamic Per-Block Scaling:** Hardware `AMAX` scanners compute `E8M0` block scales on the fly as TMA writes tiles.
- **On-Chip Hadamard Rotation (`TE.QUANT.HAD` / `TE.QUANT.HAD.HS`):** A multiplier-free 5-stage `H32` Walsh-Hadamard unit (`fwht_h32_unit.sv`) fused into `ocp_mx_quantizer.sv` spreads LLM activation outliers across all 32 lanes, cutting outlier MSE by **7.64×** (**+8.89 dB SQNR**) at only 1.84% SoC gate overhead.
- **2:4 Structured Sparsity:** Doubles peak Tensor Core throughput (**2×**) when 2 of every 4 contiguous weights are zero.
- **2-SM Cooperative MMA:** Two SMs within a TPC cooperatively execute a single large tile (e.g., `256×256`), halving SMEM read bandwidth.

---

## 4. Exact Peak Throughput Derivations

All peak throughput numbers obey the exact architectural invariant:

$$\text{TFLOPS} = \frac{N_{\text{SM}} \times \text{OPS\_per\_Cycle\_per\_SM} \times f_{\text{boost}}}{10^3}$$

with $N_{\text{SM}} = 160$ active SMs and $f_{\text{boost}} = 1.92\text{ GHz}$ (1 FMA = 2 FLOPs).

| Precision / Unit | Ops/Cycle / TC | Ops/Cycle / SM | Dense Peak (1.92 GHz) | 2:4 Sparse Peak (1.92 GHz) |
| :--- | :---: | :---: | :---: | :---: |
| **MXFP4 Tensor Core** | 8,192 | 32,768 | **10,066.33 TFLOPS** (10.07 PFLOPS) | **20,132.66 TFLOPS** (20.13 PFLOPS) |
| **MXFP6 Tensor Core** | 4,096 | 16,384 | **5,033.16 TFLOPS** (5.03 PFLOPS) | **10,066.33 TFLOPS** (10.07 PFLOPS) |
| **MXFP8 Tensor Core** | 4,096 | 16,384 | **5,033.16 TFLOPS** (5.03 PFLOPS) | **10,066.33 TFLOPS** (10.07 PFLOPS) |
| **INT8 Tensor Core** | 4,096 | 16,384 | **5,033.16 TOPS** (5.03 POPS) | **10,066.33 TOPS** (10.07 POPS) |
| **BF16 / FP16 Tensor Core** | 2,048 | 8,192 | **2,516.58 TFLOPS** (2.52 PFLOPS) | **5,033.16 TFLOPS** (5.03 PFLOPS) |
| **TF32 Tensor Core** | 1,024 | 4,096 | **1,258.29 TFLOPS** (1.26 PFLOPS) | **2,516.58 TFLOPS** (2.52 PFLOPS) |
| **FP32 SIMT Vector** | — (128 cores/SM) | 256 | **78.64 TFLOPS** | — |
| **FP64 Tensor Core** | 32 | 128 | **39.32 TFLOPS** | — |
| **FP64 SIMT Vector** | — (64 cores/SM) | 128 | **39.32 TFLOPS** | — |

*Verification Example (FP4 Dense):* $160 \times 32{,}768 \times 1.92\text{ GHz} = 10{,}066{,}329.6\text{ GFLOPS} = 10{,}066.3296\text{ TFLOPS} = 10.0663\text{ PFLOPS}$.

---

## 5. Instruction & Execution Pipeline (`CUNEI` ISA & SM Pipeline)

Each SM sub-partition executes the fixed 64-bit **`CUNEI`** ISA through a 7-stage pipeline:

1. **Fetch & I-Cache (L0/L1I):** Fetches 64-bit `CUNEI` instruction words per warp with Independent Thread Scheduling (per-thread PC and active mask tracking).
2. **Decode (`cunei_decoder`) & Scoreboard:** Decodes `TMA.LOAD/STORE`, `MMA.MXFP4/BF16`, `TE.QUANT[.HAD][.HS]`, `VADD/VMUL.F32`, `SOFTMAX.ROW`, `D2D.SEND`, `BAR.SYNC`, `HALT`; hardware scoreboard resolves RAW/WAW/WAR hazards.
3. **Warp Scheduler & Dual-Issue Dispatch:** GTO (Greedy-Then-Oldest) or LRR selection with dual dispatch units issuing an independent Tensor/TMA op alongside a SIMT/address op in the same cycle.
4. **Operand Collector / TMEM Read:** Multi-banked 256 KB Register File feeds SIMT ops while SMEM + TMEM feed Tensor Cores with bank-conflict-free access.
5. **Execute (SIMT / 5th-Gen Tensor Core / TMA):**
   - SIMT FP32/INT32: 4-cycle latency, 1 warp/cycle throughput.
   - 5th-Gen Tensor Core (`MMA.MXFP4`): 8-stage pipelined Block-FP execution accumulating asynchronously into TMEM without stalling the warp scheduler.
   - TMA: Asynchronous 1D–5D tile transfers between HBM3e/L2 and SMEM with automatic `mbarrier` arrival updates.
6. **Memory / Coherence Stage:** Routes LD/ST and TMA traffic to L1/SMEM or across the NoC to the unified 128 MB L2; remote-die L2 slices traverse `EnkiBridge-10T` transparently.
7. **Writeback & Barrier Commit:** Commits results to RF or TMEM and clears scoreboard / barrier dependencies.

---

## 6. Architecture Comparison: NVIDIA H100 vs. NVIDIA Blackwell B200 vs. ENKI-1

| Feature | NVIDIA H100 SXM5 | NVIDIA Blackwell B200 (SXM) | **ENKI-1 (NAM Platform)** |
| :--- | :---: | :---: | :---: |
| **Architecture / Die Topology** | Hopper (Monolithic) | Blackwell (Dual-Reticle Chiplet) | **ENKI (Dual-Reticle Chiplet)** |
| **Process Node & Package** | 4N / CoWoS-S | 4NP / CoWoS-L | **4nm-class (4NP) / CoWoS-L** |
| **Transistor Count** | 80 Billion | 208 Billion | **208.0 Billion** (2 × 104B) |
| **Active SMs** | 132 | ~160 (B200 SXM-class) | **160** (2 × 80 active, 176 physical) |
| **FP4 Tensor (Dense / Sparse)** | Not supported | 10 / 20 PFLOPS | **10.07 / 20.13 PFLOPS** |
| **FP8 Tensor (Dense / Sparse)** | 1.98 / 3.96 PFLOPS | 5 / 10 PFLOPS | **5.03 / 10.07 PFLOPS** |
| **BF16 Tensor (Dense / Sparse)** | 0.99 / 1.98 PFLOPS | 2.5 / 5 PFLOPS | **2.52 / 5.03 PFLOPS** |
| **TF32 Tensor (Dense / Sparse)** | 0.49 / 0.99 PFLOPS | 1.25 / 2.5 PFLOPS | **1.26 / 2.52 PFLOPS** |
| **FP64 (Vector / Tensor)** | 34 / 67 TFLOPS | ~40 / 40 TFLOPS | **39.32 / 39.32 TFLOPS** |
| **HBM Capacity** | 80 GB HBM3 | 192 GB HBM3e | **192 GB HBM3e** (8 × 24 GB) |
| **HBM Bandwidth** | 3.35 TB/s | 8.0 TB/s | **8.192 TB/s** (8,192 GB/s) |
| **L2 Cache** | 50 MB | ~128 MB (Unified) | **128 MB** (32 × 4 MB, 15.73 TB/s) |
| **D2D Interconnect** | None (Monolithic) | 10 TB/s (NV-HBI) | **10.0 TB/s** (`EnkiBridge-10T`) |
| **Scale-Up Fabric** | 900 GB/s (NVLink-4) | 1,800 GB/s (NVLink-5) | **1,800 GB/s** (18 × `EnkiLink-5`) |
| **PCIe Interface** | PCIe Gen5 x16 | PCIe Gen6 x16 | **PCIe Gen6 x16** (256 GB/s raw) |
| **Decompression / RAS / TEE-I/O** | Partial (CC) | 800 GB/s DE + RAS + TEE-I/O | **800 GB/s DE + RAS + TEE-I/O** |
| **TDP** | 700 W | 1,000 W | **1,000 W** |
