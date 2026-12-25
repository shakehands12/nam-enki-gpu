# CUNEI — NAM Compute Platform Instruction Set Architecture (v2.0)

> **GPU Assembly & Architectural Reference Specification (16 Opcodes + Symbolic Labels + Static Linter)**  
> Platform: **NAM** (Open CUDA-rival compute platform) | Target Hardware: **ENKI-1** (Dual-Reticle Blackwell-class GPU, 160 active SMs, 5th-Gen Tensor Cores, OCP MXFP4/BF16, TMA, EnkiBridge-10T D2D)  
> Single Source of Truth: `isa/assembler.py` ↔ `rtl/sm/cunei_decoder.sv` ↔ `specs/enki1_config.yaml`

---

## 1. What Is CUNEI? (Comparison with NVIDIA PTX / SASS)

In the NVIDIA GPU ecosystem, developers write CUDA C++, which the compiler lowers first into virtual **PTX** (Parallel Thread Execution) assembly and then into hardware-specific fixed-width **SASS** machine code.  
On the **NAM** platform, kernels compile down to **CUNEI** (`.cunei`) assembly — a clean, **fixed 64-bit** instruction set designed for both educational clarity and real RTL/silicon verification (Icarus Verilog, Yosys ASIC synthesis, Verilator, and `EnkiVM`), exposing modern Tensor Core, TMA, Transformer Engine, and Die-to-Die (D2D) primitives as first-class instructions.

| Feature | NVIDIA CUDA (PTX / SASS) | NAM Platform (CUNEI) |
| :--- | :--- | :--- |
| Instruction Width | PTX (text) → SASS (128-bit) | **Fixed 64-bit** (`instr[63:0]`), `.cunei` extension |
| Async Tensor Transfer | `cp.async.bulk.tensor` (TMA) | `TMA.LOAD[.ASYNC]`, `TMA.STORE[.ASYNC]` |
| Matrix Multiply-Accumulate | `wgmma.mma_async` / `tcgen05.mma` | `MMA.MXFP4`, `MMA.BF16` |
| Dynamic Block Quantization | Transformer Engine (SW/HW) | `TE.QUANT[.HAD][.HS]` (OCP MXFP4 E2M1 + E8M0 + `H32`) |
| Vector / SFU Operations | `add.f32`, `mul.f32`, `ex2.approx` | `VADD.F32`, `VMUL.F32`, `SOFTMAX.ROW` |
| Chiplet Interconnect | NV-HBI (implicit/system-level) | `D2D.SEND[.ASYNC]` (EnkiBridge-10T) |
| Synchronization | `bar.sync` / `mbarrier.try_wait` | `BAR.SYNC` |

---

## 2. SM Memory & Register Namespaces (8-Bit Operand Encoding)

Each ENKI-1 Streaming Multiprocessor (SM) provides 256 KB Register File (RF), 256 KB L1/Shared Memory (SMEM), and 256 KB Tensor Memory (TMEM) (`specs/enki1_config.yaml`). CUNEI partitions the 8-bit `dst`, `src1`, and `src2` operand IDs into 5 explicit hardware namespaces:

| Prefix | Range | 8-Bit Hex Range | Hardware Resource | Purpose |
| :---: | :--- | :---: | :--- | :--- |
| **`R`** | `R0` – `R63` | `0x00` – `0x3F` | **SIMT Register File (RF)** | Vector/scalar FP32 temporaries |
| **`S`** | `S0` – `S31` | `0x40` – `0x5F` | **Shared Memory (SMEM)** | Matrix tiles loaded from HBM via TMA |
| **`T`** | `T0` – `T31` | `0x60` – `0x7F` | **Tensor Memory (TMEM)** | Tensor Core FP32 accumulators (`C`, `S`, `P`, `O`) |
| **`Q`** | `Q0` – `Q31` | `0x80` – `0x9F` | **OCP MXFP4 Tile Buffer** | `TE.QUANT` output (4-bit E2M1 + 8-bit E8M0 scale) |
| **`G`** | `G0` – `G31` | `0xA0` – `0xBF` | **Global HBM Tensor Desc.** | Tensor descriptors residing in HBM3e |

> **Hardware Advantage:** `rtl/sm/cunei_decoder.sv` identifies whether an operand targets RF, SMEM, TMEM, MXFP4, or HBM in a single cycle purely from its upper bits.

---

## 3. Fixed 64-Bit Instruction Format (`instr[63:0]`)

Every CUNEI instruction is exactly **64 bits (8 bytes)** wide, organized into 6 byte-aligned fields:

```text
 63      56 55      48 47      40 39      32 31      24 23                       0
+----------+----------+----------+----------+----------+--------------------------+
|  opcode  |   dst    |   src1   |   src2   |  flags   |          imm24           |
|  (8 bit) |  (8 bit) |  (8 bit) |  (8 bit) |  (8 bit) |         (24 bit)         |
+----------+----------+----------+----------+----------+--------------------------+
```

### 3.1. `flags` (Bits `[31:24]`) Bitmask

| Bit | Mask | Name | Applicable Instructions | Description |
| :-: | :---: | :--- | :--- | :--- |
| `0` | `0x01` | `FLAG_TRANS_B` | `MMA.MXFP4`, `MMA.BF16` | `.NT` — Transpose `B` operand (`Q × K^T`) |
| `0` | `0x01` | `FLAG_IMM` | `VADD.F32`, `VMUL.F32` | Use **BF16** scalar constant in `imm24[15:0]` instead of `src2` |
| `1` | `0x02` | `FLAG_ZERO_ACC` | `MMA.MXFP4`, `MMA.BF16` | `.ZERO` — Zero accumulator before multiply-add (`D = A × B`) |
| `2` | `0x04` | `FLAG_SPARSE` | `MMA.MXFP4`, `MMA.BF16` | `.SPARSE` — Enable 2:4 structured sparsity (2× throughput) |
| `3` | `0x08` | `FLAG_ASYNC` | `TMA.*`, `D2D.SEND` | `.ASYNC` — Asynchronous non-blocking issue |
| `4` | `0x10` | `FLAG_HADAMARD` | `TE.QUANT` | `.HAD` — Multiplier-free 32-lane `H32` Walsh-Hadamard transform (`fwht_h32_unit`) |
| `5` | `0x20` | `FLAG_HALF_SCALE` | `TE.QUANT` | `.HS` — OCP `E8M0` Half-Scale Clip (parallel `scale` vs `scale/2` error selector) |
| `7:6` | `0xC0` | `RESERVED` | — | Reserved for future ENKI-2 extensions (FP6/FP8) |

### 3.2. `imm24` (Bits `[23:0]`) Encoding

- **`TMA.LOAD` / `TMA.STORE`:** 2D tile coordinate `[tile_row, tile_col]` → `imm24 = (tile_row << 12) | tile_col` (12 bits each, `0..4095`).
- **`VADD.F32` / `VMUL.F32` (`FLAG_IMM=1`):** `imm24[15:0]` holds a **BF16** floating-point immediate, widened to FP32 via `enki_pkg::bf16_to_fp32` (`{imm24[15:0], 16'h0000}`).
- **`TE.QUANT`:** `imm24[7:0]` specifies the OCP MX block size (default `32`).
- **`SOFTMAX.ROW`:** `imm24[0] = 1` enables `.CAUSAL` (upper-triangular `-∞` causal mask).
- **`D2D.SEND`:** `imm24[3:0]` = destination die ID (`0` or `1`); `imm24[23:8]` = transfer size in 64B flits (`0` = auto-compute from tile size).
- **`BAR.SYNC`:** `imm24[7:0]` = barrier ID (`0..255`).

---

## 4. Canonical 8-Bit Opcode Table (100% Bit-Identical to `rtl/sm/cunei_decoder.sv`)

| Opcode (`[63:56]`) | Mnemonic | Execution Unit / Pipeline | Syntax | Semantics |
| :---: | :--- | :--- | :--- | :--- |
| `0x00` | **`NOP`** | Control | `NOP` | No operation (1 cycle) |
| `0x01` | **`TMA.LOAD`** | TMA Unit (HBM → SMEM/TMEM) | `TMA.LOAD[.ASYNC] dst, G_src, [r, c]` | Load 2D tile from Global HBM tensor |
| `0x02` | **`TMA.STORE`** | TMA Unit (SMEM/TMEM → HBM) | `TMA.STORE[.ASYNC] G_dst, src, [r, c]` | Store SMEM/TMEM tile to Global HBM |
| `0x03` | **`MMA.MXFP4`** | 5th-Gen Tensor Core (`PREC_MXFP4`) | `MMA.MXFP4[.NT][.ZERO][.SPARSE] D, A, B` | `D = A × B (+ D)` OCP MXFP4 → FP32 accumulator |
| `0x04` | **`MMA.BF16`** | 5th-Gen Tensor Core (`PREC_BF16`) | `MMA.BF16[.NT][.ZERO][.SPARSE] D, A, B` | `D = A × B (+ D)` BF16 → FP32 accumulator |
| `0x05` | **`TE.QUANT`** | Transformer Engine v2 | `TE.QUANT[.HAD][.HS] Q_dst, src, 32` | FP32/BF16 tile → OCP MXFP4 (E2M1 + E8M0; `.HAD` = `H32`, `.HS` = E8M0 half-scale) |
| `0x06` | **`VADD.F32`** | SIMT FP32 ALU | `VADD.F32 dst, src1, src2\|#imm` | Elementwise FP32 addition |
| `0x07` | **`VMUL.F32`** | SIMT FP32 ALU | `VMUL.F32 dst, src1, src2\|#imm` | Elementwise FP32 multiplication |
| `0x08` | **`SOFTMAX.ROW`** | SM SFU (Special Function Unit) | `SOFTMAX.ROW[.CAUSAL] dst, src` | Row-wise numerically stable Softmax (`exp(x-max)/Σ`) |
| `0x09` | **`D2D.SEND`** | EnkiBridge-10T D2D | `D2D.SEND[.ASYNC] dst, src, die[, flits]` | Coherent die-to-die (Die 0 ↔ Die 1) tile transfer |
| `0x0A` | **`BAR.SYNC`** | Warp Scheduler / Barrier | `BAR.SYNC id` | Drain pending async TMA/D2D ops & synchronize warps |
| `0x0B` | **`LOOP.DEC`** | Control / Hardware Loop | `LOOP.DEC Rd, label` / `LOOP.DEC.INIT Rd, #N` | Decrement counter `Rd` & branch if `!= 0` (`.INIT` loads `N`) |
| `0x0C` | **`BNEZ`** | Control / Branch (`JMP`) | `BNEZ Rs1, label` / `JMP label` | Branch to `imm24[7:0]` if `Rs1 != 0` (`flags[0]=1` = unconditional `JMP`) |
| `0x0D` | **`VSUB.F32`** | SIMT FP32 ALU | `VSUB.F32 dst, src1, src2\|#imm` | Elementwise FP32 subtraction (`src1 - src2`, sign-bit flip into FMA) |
| `0x0E` | **`ACT.SILU`** | SM SFU / Activation | `ACT.SILU dst, src1` | Hardware piecewise-linear SiLU: `x * clamp(0.5 + 0.25*x, 0, 1)` |
| `0xFF` | **`HALT`** | Warp Scheduler / Control | `HALT` | Terminate kernel execution |

> Any undefined opcode (`0x0F..0xFE`) asserts `illegal_instr = 1'b1` in `cunei_decoder.sv` and raises a runtime error in `EnkiVM`.

### 4.1. Two-Pass Symbolic Labels & Static Linter (`--check`)

CUNEI v2.0 supports symbolic labels (`ffn_loop:`, `done:`) resolved in a two-pass assembler (`isa/assembler.py`), plus a built-in static analyzer (`lint_program` / `--check` flag) that catches:
- Duplicate or undefined label definitions/references
- Register namespace mismatches (e.g., `TMA.LOAD` requires `S*`/`T*`/`R*` destination and `G*` source; `TE.QUANT` requires `Q*` destination)
- Out-of-bounds numeric branch targets and missing `HALT` instructions

---

## 5. OCP MXFP4 (E2M1 + E8M0) & `TE.QUANT.HAD` Quantization Math

ENKI-1's 5th-Gen Tensor Core and Transformer Engine v2 (`TE.QUANT`) implement the **OCP Microscaling (MX) MXFP4** standard (bit-exact with `rtl/pkg/enki_pkg.sv`):

1. **Element Format (E2M1, 4-bit, `bias = 1`):**  
   Sign `s = val[3]`, 2-bit exponent `e = val[2:1]`, 1-bit mantissa `m = val[0]`.  
   Representable positive magnitudes: **`{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`** (plus negatives).
2. **Shared Block Scale (E8M0, 8-bit, `bias = 127`):**  
   Each 32-element block (`MX_BLOCK_SIZE = 32`) shares a single power-of-two exponent:
   $$\text{scale\_exp} = \lceil \log_2(\text{amax} / 6.0) \rceil, \quad \text{E8M0} = \text{clamp}(\text{scale\_exp} + 127,\; 0,\; 254)$$
   $$\text{scale} = 2^{\text{E8M0} - 127}, \quad x_{\text{deq}} = \text{E2M1}(q_i) \times \text{scale}$$
3. **ENKI `TE.QUANT.HAD` / `TE.QUANT.HAD.HS` Innovation (`flags[5:4]`):**  
   LLM activation blocks frequently contain a single large outlier channel that forces `E8M0` up and crushes the remaining 31 channels to zero. Setting `flags[4]=1` (`.HAD`) routes the 32 lanes through a **multiplier-free 5-stage `H32` Walsh-Hadamard butterfly** (`rtl/tensor_core/fwht_h32_unit.sv`, 15,337 gates, `LTP=38`), spreading outlier energy evenly across all 32 lanes and cutting LLM outlier MSE by **7.64× (+8.89 dB SQNR)** with **zero new opcodes** and **zero inverse transform** required before `MMA.MXFP4` (since $H_{32}$ is orthogonal: $\langle H_{32} a, H_{32} b \rangle = \langle a, b \rangle$). Setting `flags[5]=1` (`.HS`) additionally evaluates `scale` vs `scale/2` in parallel and selects the lower-error block scale.
4. **Memory Efficiency:** 32 elements occupy `32 × 4 + 8 = 136 bits` (**4.25 bits/element**), reducing HBM/SMEM traffic by **~3.76×** vs BF16/FP16.

---

## 6. Reference Kernels & CLI Usage

### 6.1. Tiled MXFP4 Matrix Multiply (`isa/kernels/matmul_fp4.cunei`)
Computes `C[16×16] = A[16×64] × B[64×16] + C[16×16]` in `K_tile = 32` blocks using **double-buffered async TMA** pipelining:
- `TMA.LOAD.ASYNC` loads `K=0` tiles (`S0`, `S1`) and `C_init` (`T0`), followed by `BAR.SYNC 0`.
- While `K=1` tiles (`S2`, `S3`) prefetch asynchronously in the background, `TE.QUANT` + `MMA.MXFP4` compute `K=0` (hiding HBM latency).
- After `BAR.SYNC 1`, `K=1` is quantized and accumulated into `T0`, then written back via `TMA.STORE`.

### 6.2. Mini FlashAttention (`isa/kernels/flash_attention_mini.cunei`)
Fuses `O = Softmax((Q × K^T) / √d_k) × V` completely on-chip in SMEM/TMEM with **zero HBM round-trips** for intermediate `S` and `P`:
1. `TMA.LOAD.ASYNC` loads `Q, K, V` → `BAR.SYNC 0`.
2. `MMA.BF16.NT.ZERO T0, S0, S1` computes `S = Q × K^T`.
3. `VMUL.F32 T0, T0, #0.25` scales by `1 / √16 = 0.25`.
4. `SOFTMAX.ROW T1, T0` computes row-wise Softmax on the SM SFU.
5. `MMA.BF16.ZERO T2, T1, S2` computes `O = P × V`, followed by `TMA.STORE`.

### 6.3. SwiGLU Residual FFN (`isa/kernels/swiglu_ffn.cunei`)
Runs a 2-layer Llama-3/Gemma-style Residual SwiGLU FFN using CUNEI v2.0 hardware loops (`LOOP.DEC.INIT` + `LOOP.DEC`), `TE.QUANT.HAD`, `MMA.MXFP4.NT`, and `ACT.SILU`.

### 6.4. Command-Line Quickstart

```bash
# Static-lint a .cunei kernel (checks labels, register namespaces, HALT):
python3 isa/assembler.py --check isa/kernels/swiglu_ffn.cunei

# Assemble a .cunei kernel to 64-bit machine code and inspect disassembly:
python3 isa/assembler.py isa/kernels/matmul_fp4.cunei

# Run all 3 kernels (MatMul FP4, FlashAttention, SwiGLU FFN) on EnkiVM:
python3 isa/run_kernels.py

# Run the full CUNEI v2.0 ISA unit test suite:
python3 -m unittest discover -s isa/tests -v
```
