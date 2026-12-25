# NAM Platform — ENKI-Pod72 72-GPU Rack-Scale Optical Supercomputer Architecture

**Platform:** `NAM` | **GPU Nodes:** 72 × ENKI-2 (`ENKI-200`) | **Total Power:** 120.0 kW (100% Liquid-Cooled)  
**Single Source of Truth:** [`specs/enki2_config.yaml`](../specs/enki2_config.yaml) (`enki_pod72` section)

---

## 1. Rack-Scale Architectural Summary

**ENKI-Pod72** unifies **72 ENKI-2 GPUs** into a single low-latency, memory-addressable optical communication domain. Advancing beyond copper-backplane NVIDIA GB200 NVL72 racks, ENKI-Pod72 uses **Co-Packaged Optics (`EnkiOptic-6`)** to double bisection bandwidth while staying within a 120 kW direct-to-chip liquid-cooled rack envelope.

| Rack Parameter | NVIDIA GB200 NVL72 | **ENKI-Pod72 (ENKI-2)** | Advantage |
| :--- | :---: | :---: | :---: |
| **GPU Count** | 72 × B200 | **72 × ENKI-2** | Same rack footprint |
| **Compute Trays** | 18 trays × 4 GPUs (36 Grace CPUs) | **18 trays × 4 GPUs (36 Host CPUs)** | Modular liquid trays |
| **Switch Trays** | 9 × NVLink-5 Switches | **9 × Optical All-to-All Switches** | Non-blocking fat-tree |
| **Peak FP4 (Dense / 2:4 Sparse)** | 720 / 1,440 PFLOPS | **1,358.95 / 2,717.91 PFLOPS** | **1.89×** (2.72 EFLOPS!) |
| **Peak FP8 (Dense)** | 360 PFLOPS | **679.48 PFLOPS** | **1.89×** |
| **Aggregate HBM Capacity** | 13.82 TB HBM3e | **20.736 TB HBM4** | **+50.0%** |
| **Aggregate HBM Bandwidth** | ~576 TB/s | **943.72 TB/s** | **+63.8%** |
| **Aggregate Scale-Up Fabric (Bidir)** | 129.6 TB/s (NVLink-5) | **259.2 TB/s (`EnkiOptic-6`)** | **2.00×** |
| **Bisection Bandwidth** | 64.8 TB/s | **129.6 TB/s** | **2.00×** |
| **Rack TDP / Cooling** | ~120 kW (Liquid) | **120.0 kW (100% Liquid)** | **~1.89× Perf/Watt** |

---

## 2. Physical Rack Topology & Non-Blocking Optical Fabric

```text
+================================================================================+
|                         ENKI-Pod72 (42U / 48U Liquid-Cooled Rack)              |
|--------------------------------------------------------------------------------|
|  [Upper Zone: 9 Compute Trays — Trays 0..8]                                    |
|    Per tray: 4 × ENKI-2 GPUs (1.152 TB HBM4) + 2 × Host CPUs                   |
|    Optical egress: 4 × 3.6 TB/s = 14.4 TB/s bidirectional per tray             |
|--------------------------------------------------------------------------------|
|  [Middle Zone: 9 × Optical All-to-All Switch Trays (Switch 0..8)]              |
|    2 of each GPU's 18 EnkiOptic-6 links connect to each switch tray            |
|    Total ports: 72 GPUs × 18 = 1,296 optical links (259.2 TB/s aggregate)      |
|    Hardware SHARP v4: In-network All-Reduce / Broadcast / Barrier              |
|--------------------------------------------------------------------------------|
|  [Lower Zone: 9 Compute Trays — Trays 9..17]                                   |
|    Per tray: 4 × ENKI-2 GPUs (1.152 TB HBM4) + 2 × Host CPUs                   |
|--------------------------------------------------------------------------------|
|  [Rack Base / Side: 48V DC Power Shelves (120 kW) + Liquid Manifold (CDU)]     |
+================================================================================+
```

### 2.1 Optical Fabric Math
- **Per-GPU Bandwidth:** $18\text{ links} \times 200\text{ GB/s} = 3{,}600\text{ GB/s}$ (`3.6 TB/s` bidirectional).
- **Aggregate Rack Fabric:** $72\text{ GPUs} \times 3.6\text{ TB/s} = \mathbf{259.2\text{ TB/s}}$ bidirectional.
- **Bisection Bandwidth:** In a non-blocking fat-tree, 36 GPUs in the upper half can transmit at full line rate to 36 GPUs in the lower half: $36 \times 3.6\text{ TB/s} = \mathbf{129.6\text{ TB/s}}$.

---

## 3. Distributed AI Communication Patterns (TP, PP, MoE EP)

ENKI-Pod72's **20.736 TB** single-domain HBM4 holds **10-trillion-parameter** FP4 MoE models completely inside one optical rack domain, avoiding slow inter-node Ethernet/InfiniBand bottlenecks:

1. **Tensor Parallelism (TP=8 or TP=16) — All-Reduce:** Hardware switch-side **SHARP v4** reduces ring All-Reduce traffic from $2 \cdot \frac{N-1}{N} \cdot M$ to a single $1\times$ pass at 3.6 TB/s with sub-microsecond latency.
2. **MoE Expert Parallelism (EP=36 or EP=72) — All-to-All:** Single-hop all-to-all optical switching with **129.6 TB/s bisection** overlaps dynamic Top-$k$ token dispatch/combine with Tensor Core execution.
3. **Pipeline Parallelism (PP):** Point-to-point stage activation handoffs complete in `< 1 µs` over `EnkiOptic-6`.

---

## 4. 120 kW Power Budget & Direct-to-Chip Liquid Cooling

ENKI-Pod72 rack power sums to exactly **120.0 kW**:

| Rack Power Component | Count | Unit Power | Total Power (kW) | Share (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ENKI-2 GPUs** | 72 | 1,400 W | **100.8 kW** | 84.0% |
| **Host CPUs + DDR5 Memory** | 36 | 250 W | **9.0 kW** | 7.5% |
| **Optical Switch Trays** | 9 | 600 W | **5.4 kW** | 4.5% |
| **PSU Conversion Loss + CDU Pumps** | — | ~4% overhead | **4.8 kW** | 4.0% |
| **TOTAL RACK POWER** | — | — | **120.0 kW** | **100.0%** |

### Thermal & Fluid-Flow Math
100% of the 120 kW thermal load is captured by direct-to-chip cold plates. With water/glycol specific heat $c_p \approx 4.18\text{ kJ/(kg}\cdot\text{K)}$ and $\Delta T = 45\,^\circ\text{C} - 30\,^\circ\text{C} = 15\,^\circ\text{C}$:

$$\dot{m} = \frac{Q}{c_p \cdot \Delta T} = \frac{120\text{ kW}}{4.18 \times 15} \approx 1.914\text{ kg/s} \approx \mathbf{114.8\text{ L/min}} \approx \mathbf{115.0\text{ L/min}}$$

Warm-water cooling at 30 °C inlet enables chiller-free datacenter operation (`PUE < 1.10`).
