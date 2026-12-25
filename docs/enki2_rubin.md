# NAM Platform — ENKI-2 (Rubin-Class) Next-Generation Datacenter GPU Architecture

**Platform:** `NAM` | **Codename:** `ENKI-200` | **Class:** Rubin-Class (Next-Gen Beyond Blackwell B200)  
**Process Node:** 3nm-Class (3NP Custom EUV GAA) | **Packaging:** CoWoS-L+ (8× LSI Bridges + Co-Packaged Optics)  
**Single Source of Truth:** [`specs/enki2_config.yaml`](../specs/enki2_config.yaml)

---

## 1. Why ENKI-2? (Evolution from Blackwell B200 & ENKI-1)

10-trillion-parameter frontier Mixture-of-Experts (MoE) models and 1M+-token reasoning workloads push Blackwell B200 / ENKI-1 GPUs against three physical walls:
1. **The Memory Bandwidth Wall:** During LLM decode, 8 TB/s HBM3e leaves much of a 10–20 PFLOPS Tensor Core idle. **ENKI-2** adopts JEDEC **HBM4** (2048-bit interface per stack), raising aggregate bandwidth by **+60% to 13.11 TB/s** and capacity by **+50% to 288 GB**.
2. **The Copper Reach Wall:** Rack-scale 200G+ electrical SerDes burns high power and suffers short reach. **ENKI-2** integrates silicon photonics **Co-Packaged Optics (`EnkiOptic-6`)**, doubling per-GPU scale-up bandwidth to **3.6 TB/s bidirectional** at only **2.5 pJ/bit**.
3. **Compute Density:** Moving to 3nm-class GAA transistors packs **288 Billion transistors**, **192 active SMs**, and **6th-Gen Tensor Cores** to deliver **18.87 PFLOPS dense / 37.75 PFLOPS sparse FP4** on a single GPU.

---

## 2. Generational Comparison: B200 vs. ENKI-1 vs. ENKI-2

| Feature | NVIDIA Blackwell B200 | ENKI-1 (NAM Gen 1) | **ENKI-2 (NAM Gen 2 — Rubin Class)** | ENKI-1 → ENKI-2 Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Process Node** | 4NP (4nm) | 4NP-class (4nm) | **3NP-class (3nm GAA)** | 1 Full Node |
| **Die Area (Dual-Die)** | ~1,600 mm² | 1,600.0 mm² (2×800) | **1,640.0 mm² (2×820)** | +2.5% |
| **Transistor Count** | 208 Billion | 208.0 Billion | **288.0 Billion** (2×144B) | **+38.5%** |
| **Transistor Density** | ~130 MTr/mm² | 130.0 MTr/mm² | **175.61 MTr/mm²** | **+35.1%** |
| **Active SMs (Physical)** | ~160 | 160 (176) | **192 (208)** | **+20.0%** |
| **Boost Clock** | ~1.90 GHz | 1.92 GHz | **2.00 GHz** | +4.2% |
| **Tensor Core Gen / Count** | 5th-Gen / ~640 | 5th-Gen / 640 | **6th-Gen / 768** | +20% TCs, 1.5×/TC |
| **TMEM per SM** | 256 KB | 256 KB (40 MB) | **384 KB (72 MB)** | **+80.0%** |
| **FP4 Tensor (Dense / Sparse)** | 10 / 20 PFLOPS | 10.07 / 20.13 PFLOPS | **18.87 / 37.75 PFLOPS** | **1.875×** |
| **FP8 Tensor (Dense / Sparse)** | 5 / 10 PFLOPS | 5.03 / 10.07 PFLOPS | **9.44 / 18.87 PFLOPS** | **1.875×** |
| **BF16 Tensor (Dense / Sparse)** | 2.5 / 5 PFLOPS | 2.52 / 5.03 PFLOPS | **4.72 / 9.44 PFLOPS** | **1.875×** |
| **HBM Type & Capacity** | 192 GB HBM3e | 192 GB HBM3e | **288 GB HBM4** (8×36 GB) | **+50.0%** |
| **HBM Bandwidth** | 8.0 TB/s | 8.192 TB/s | **13.107 TB/s** (13,107.2 GB/s) | **+60.0%** |
| **Unified L2 Cache** | ~128 MB | 128 MB (15.73 TB/s) | **192 MB (24.58 TB/s)** | **+50.0% / +56.3%** |
| **D2D Interconnect** | 10 TB/s | 10.0 TB/s (`EnkiBridge-10T`) | **16.0 TB/s** (`EnkiBridge-16T`) | **+60.0%** |
| **Scale-Up Fabric** | 1.8 TB/s (NVLink-5) | 1.8 TB/s (`EnkiLink-5`) | **3.6 TB/s** (`EnkiOptic-6` CPO) | **2.00×** |
| **TDP & Cooling** | 1,000 W | 1,000 W | **1,400 W (Mandatory Liquid)** | +40.0% |

---

## 3. 6th-Gen Tensor Cores & 3rd-Gen Transformer Engine

Each ENKI-2 SM houses **4 × 6th-Gen Tensor Cores** (**768 TCs** total), increasing per-SM throughput by **1.5×** over ENKI-1 (`49,152` FP4 FLOPs/cycle/SM):

$$\text{TFLOPS}_{\text{ENKI-2}} = \frac{192\text{ SMs} \times \text{OPS\_per\_Cycle\_per\_SM} \times 2.00\text{ GHz}}{10^3}$$

| Precision | Ops/Cycle / SM | Dense Peak (2.00 GHz) | 2:4 Sparse Peak (2.00 GHz) |
| :--- | :---: | :---: | :---: |
| **MXFP4 Tensor Core** | 49,152 | **18,874.368 TFLOPS** (18.87 PFLOPS) | **37,748.736 TFLOPS** (37.75 PFLOPS) |
| **MXFP6 / MXFP8 / INT8 TC** | 24,576 | **9,437.184 TFLOPS** (9.44 PFLOPS) | **18,874.368 TFLOPS** (18.87 PFLOPS) |
| **BF16 / FP16 Tensor Core** | 12,288 | **4,718.592 TFLOPS** (4.72 PFLOPS) | **9,437.184 TFLOPS** (9.44 PFLOPS) |
| **TF32 Tensor Core** | 6,144 | **2,359.296 TFLOPS** (2.36 PFLOPS) | **4,718.592 TFLOPS** (4.72 PFLOPS) |
| **FP32 SIMT Vector** | 256 | **98.304 TFLOPS** | — |
| **FP64 Tensor & SIMT** | 128 | **49.152 TFLOPS** | — |

**3rd-Gen Transformer Engine (TE v3) Enhancements:**
- **384 KB TMEM per SM (72 MB total):** Holds larger `256×256` MXFP4/FP8 accumulator tiles without spilling to the Register File.
- **Hardware Bidirectional Block Quantization + Stochastic Rounding:** Real-time `TE.QUANT.HAD` forward/backward quantization with hardware stochastic rounding for native MXFP4 training.

---

## 4. HBM4 Memory, `EnkiBridge-16T` & `EnkiOptic-6` CPO

### 4.1 HBM4 Subsystem (288 GB, 13.107 TB/s)
- **Organization:** 8 × 12-Hi 36 GB HBM4 stacks (4 per die) → $8 \times 36\text{ GB} = \mathbf{288\text{ GB}}$.
- **2048-bit Interface:** JEDEC HBM4 doubles stack width to **2,048 bits** (**16,384 bits** total, **256 pseudo-channels**).
- **Exact Bandwidth Math ($6.4\text{ Gbps/pin}$):**
  $$\text{BW}_{\text{stack}} = \frac{2{,}048\text{ bits} \times 6.4\text{ Gbps}}{8} = \mathbf{1{,}638.4\text{ GB/s}}$$
  $$\text{BW}_{\text{HBM4}} = 8 \times 1{,}638.4\text{ GB/s} = \mathbf{13{,}107.2\text{ GB/s}} \quad (13.1072\text{ TB/s})$$

### 4.2 `EnkiBridge-16T` (16 TB/s D2D) & 192 MB Unified L2
- **Unified L2:** 48 slices × 4 MB = **192 MB** (96 MB/die), bandwidth: $48 \times 256\text{ B/cycle} \times 2.00\text{ GHz} = \mathbf{24{,}576.0\text{ GB/s}}$ (**24.58 TB/s**).
- **`EnkiBridge-16T`:** 8 high-density LSI bridges, 8,000 wires/direction (16,000 total signal wires) @ `8.0 Gbps/wire`:
  $$\text{BW}_{\text{D2D, unidir}} = \frac{8{,}000 \times 8.0}{8} = 8{,}000\text{ GB/s} \implies \text{BW}_{\text{bidir}} = \mathbf{16{,}000\text{ GB/s}} \quad (16.0\text{ TB/s})$$
  End-to-end latency is **12.5 ns** at **0.28 pJ/bit**.

### 4.3 Co-Packaged Optics (`EnkiOptic-6` — 3.6 TB/s)
- **18 optical links** (9 per die), each carrying 4 × 200 Gbps silicon-photonics WDM wavelengths per direction = `100 GB/s` unidir (**`200 GB/s` bidir**):
  $$\text{BW}_{\text{CPO}} = 18 \times 200\text{ GB/s} = \mathbf{3{,}600\text{ GB/s}} \quad (3.6\text{ TB/s bidirectional})$$
- **2.5 pJ/bit** efficiency slashes rack-level I/O power and enables multi-rack optical fabrics.

---

## 5. Physical Design: Area, Transistors & 1,400 W Power Budget

| Subsystem | Area / Die (mm²) | Transistors / Die (B) | Package Power (W, 2 Dies) |
| :--- | :---: | :---: | :---: |
| **Compute (GPC / TPC / SM — 104 phys SMs/die)** | 444.0 | 88.0 | 820.0 |
| **Unified L2 Cache (96 MB/die) + NoC** | 136.0 | 33.0 | 130.0 |
| **HBM4 PHY + Memory Controllers (4×2048b)** | 92.0 | 8.5 | 200.0 |
| **D2D Bridge PHY (`EnkiBridge-16T`)** | 54.0 | 5.0 | 32.0 |
| **CPO (`EnkiOptic-6`) + PCIe Gen6 I/O** | 42.0 | 4.0 | 108.0 |
| **DE (1,200 GB/s) / RAS v2 / TEE-I/O** | 22.0 | 3.0 | 25.0 |
| **Power Grid, Clock Tree, Static Leakage, DFT** | 30.0 | 2.5 | 85.0 |
| **TOTAL** | **820.0 mm²** (1,640 mm²) | **144.0 B** (288.0 B) | **1,400.0 W TDP** |
