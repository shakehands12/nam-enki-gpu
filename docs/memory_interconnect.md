# NAM Platform — ENKI-1 Memory Hierarchy, Interconnects & System Engines

**Single Source of Truth:** [`specs/enki1_config.yaml`](../specs/enki1_config.yaml)

---

## 1. Memory Hierarchy Overview

To sustain 10–20 PFLOPS of 5th-Gen Tensor Core compute, **ENKI-1** implements a 4-tier, high-bandwidth, fully cache-coherent memory hierarchy spanning both dies:

| Tier | Capacity | Organization | Bandwidth (1.92 GHz) | Typical Latency |
| :--- | :---: | :--- | :---: | :---: |
| **Register File + TMEM** | 40 MB RF + 40 MB TMEM | 256 KB RF + 256 KB TMEM per SM | > 150 TB/s (aggregate) | 1–2 cycles |
| **L1 / Shared Memory (SMEM)** | **40 MB** | 256 KB per SM (32 banks × 4 B) | **39,321.6 GB/s** (unidir) | ~20–28 cycles |
| **Unified Coherent L2 Cache** | **128 MB** | 32 × 4 MB slices (16 slices/die) | **15,728.64 GB/s** | ~180 cyc (local) / ~210 (remote) |
| **HBM3e Main Memory** | **192 GB** | 8 × 24 GB stacks (4 stacks/die) | **8,192.0 GB/s** (8.192 TB/s) | ~380–450 cycles |

---

## 2. HBM3e Memory Subsystem

### 2.1 Physical Organization & Exact Bandwidth Math
Four 8-Hi 24 GB HBM3e stacks sit along the outer edge of each die (**8 stacks total**):

- **Total Capacity:** $8\text{ stacks} \times 24\text{ GB/stack} = \mathbf{192\text{ GB}}$ (96 GB per die).
- **Aggregate Bus Width:** $8\text{ stacks} \times 1{,}024\text{ bits/stack} = \mathbf{8{,}192\text{ bits}}$ (4,096 bits per die).
- **Per-Pin Data Rate:** $8.0\text{ Gbps}$ ($8{,}000\text{ MT/s}$).
- **Per-Stack Bandwidth:**
  $$\text{BW}_{\text{stack}} = \frac{1{,}024\text{ bits} \times 8.0\text{ Gbps}}{8\text{ bits/byte}} = \mathbf{1{,}024.0\text{ GB/s}}$$
- **Aggregate HBM3e Bandwidth:**
  $$\text{BW}_{\text{HBM3e}} = 8 \times 1{,}024.0\text{ GB/s} = \mathbf{8{,}192.0\text{ GB/s}} \quad (8.192\text{ TB/s})$$

### 2.2 Channel Architecture & Reliability
- Each HBM3e stack exposes **16 pseudo-channels** (**128 independent 64-bit pseudo-channels** total).
- Fine-grained 256B / 4KB address interleaving spans all 8 stacks across both dies to eliminate memory hotspots.
- **ECC & Chipkill:** Protected by **SECDED** (Single Error Correction, Double Error Detection) and DRAM-die-level **Chipkill ECC**, plus dynamic row remapping.

---

## 3. Unified Coherent L2 Cache & 10 TB/s `EnkiBridge-10T` D2D Protocol

### 3.1 Unified 128 MB L2 Cache
- Each die hosts **16 × 4 MB L2 slices** (64 MB/die), forming a single **32-slice, 128 MB** coherent cache.
- **128-byte cache lines** divided into four **32-byte sectors**, 16-way set-associative.
- **L2 Bandwidth Math:** Each slice delivers 256 B/cycle (dual 128 B/cycle read/write ports):
  $$\text{BW}_{\text{L2}} = 32\text{ slices} \times 256\text{ B/cycle} \times 1.92\text{ GHz} = \mathbf{15{,}728.64\text{ GB/s}} \quad (15.73\text{ TB/s})$$

### 3.2 `EnkiBridge-10T` (10 TB/s CoWoS-L Die-to-Die Bridge)
**EnkiBridge-10T** fuses `Die-0` and `Die-1` into a single monolithic-appearing GPU over **5 CoWoS-L Local Silicon Interconnect (LSI) bridge chiplets**:

- **Wire Count & Speed:** `1,000` data wires per direction per bridge → `5,000` wires/dir, **`10,000` total signal wires** at `8.0 Gbps/wire`.
- **Exact D2D Bandwidth Math:**
  $$\text{BW}_{\text{D2D, unidir}} = \frac{5{,}000\text{ wires} \times 8.0\text{ Gbps}}{8} = \mathbf{5{,}000.0\text{ GB/s}} \quad (5.0\text{ TB/s})$$
  $$\text{BW}_{\text{D2D, bidir}} = 2 \times 5{,}000.0\text{ GB/s} = \mathbf{10{,}000.0\text{ GB/s}} \quad (10.0\text{ TB/s})$$
- **Energy Efficiency:** `0.35 pJ/bit` (~28 W peak at 80 Tbps, ~25 W typical budget).
- **Latency:** **14.5 ns** end-to-end (NoC → D2D TX → LSI → D2D RX → Remote L2, ~28 cycles @ 1.92 GHz).

### 3.3 Coherence Protocol & Credit-Based Flow Control
- **Directory-Based MESI:** Every physical address maps to a deterministic home L2 slice (on `Die-0` or `Die-1`). Remote accesses automatically cross `EnkiBridge-10T` as 512-bit flits.
- **Deadlock-Free Virtual Channels:** Three independent virtual channels (`REQ`, `RSP`, `SNP/WB`) managed with credit-based flow control.
- **Link-Level Reliability:** Hardware **CRC** checking on every 512-bit flit with a transparent **Link-Level Replay Buffer**.

---

## 4. TMA (Tensor Memory Accelerator) Asynchronous Dataflow

Each SM includes a dedicated **TMA** engine that transfers multidimensional tensor tiles (up to 5D: `1D–5D`) asynchronously between HBM3e/L2 and SMEM via a single `CUNEI` instruction (`TMA.LOAD` / `TMA.STORE`):

1. **Zero Thread Address Overhead:** One leader thread issues a Tensor Map descriptor instead of every warp thread computing strided addresses.
2. **Cluster Multicast:** Shared GEMM tiles ($A$ or $B$) used by multiple SMs in a Thread Block Cluster are read once from L2 and multicast across the NoC.
3. **Automatic `mbarrier` & Swizzling:** Applies 32B/64B/128B SMEM swizzling to avoid bank conflicts and decrements asynchronous `mbarrier` counters upon completion.
4. **TE v2 Integration:** Inline `AMAX` units on the TMA write path can compute `E8M0` block scales during data movement.

---

## 5. Scale-Up & System I/O: `EnkiLink-5` & PCIe Gen6

### 5.1 `EnkiLink-5` (18 × NVLink-5 Class Links)
- **Topology:** 9 links per die, **18 links total**.
- **Per-Link Rate:** 2 lanes × 200 Gbps PAM4 per direction = `400 Gbps` = `50 GB/s` unidir (**`100 GB/s` bidir**).
- **Aggregate Bandwidth:**
  $$\text{BW}_{\text{EnkiLink-5}} = 18 \times 100\text{ GB/s} = \mathbf{1{,}800\text{ GB/s}} \quad (1.8\text{ TB/s bidirectional})$$
- **SHARP v4 In-Network Reduction:** Hardware switch-side All-Reduce / Reduce-Scatter (FP8, BF16, FP32) scaling to 72-GPU rack domains.

### 5.2 PCIe Gen6 x16
- **Interface:** 16 lanes @ `64 GT/s` PAM4 (FLIT mode).
- **Raw Bandwidth:** **128 GB/s** unidirectional, **256 GB/s** bidirectional (~121 GB/s effective unidir after FLIT/TLP overhead).
- Supports GPUDirect RDMA, GPUDirect Storage, and low-latency host command queues.

---

## 6. Dedicated System Engines

### 6.1 Hardware Decompression Engine (800 GB/s)
- **800 GB/s** aggregate throughput (**400 GB/s** per die) supporting `LZ4`, `Snappy`, and `Deflate/Gzip` for analytics, Parquet/ORC ingestion, and AI checkpoint restoration.

### 6.2 Dedicated RAS Engine
- Embedded per-die microcontroller and telemetry sensor mesh performing in-field predictive failure diagnostics (thermal, droop, ECC rate, SerDes eye-margin), dynamic page retirement, and graceful fault isolation.

### 6.3 Confidential Computing & TEE-I/O
- **Line-Rate Encryption:** Hardware **AES-GCM-256** across all 18 `EnkiLink-5` links and PCIe Gen6 x16 (TEE-I/O), backed by a Hardware Root of Trust (RoT), cryptographic attestation, and encrypted HBM3e protection.

### 6.4 MIG (Multi-Instance GPU) Partitioning
- Hardware-isolated QoS partitioning into up to **7 independent instances**: `7 × 1g.24gb`, `3 × 2g.48gb`, `2 × 3g.96gb`, `1 × 4g.96gb + 3 × 1g.24gb`, or `1 × 7g.192gb` (full GPU).
