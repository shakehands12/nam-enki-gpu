# NAM Platform — ENKI-1 Physical Design, Dual-Die Floorplan, Power & Packaging

**Single Source of Truth:** [`specs/enki1_config.yaml`](../specs/enki1_config.yaml)

---

## 1. CoWoS-L Dual-Reticle Floorplan

**ENKI-1** integrates **two identical 800.0 mm² dies** (total **1,600.0 mm²** silicon) near the 4nm-class (4NP EUV) reticle limit (~858 mm²). The two dies are placed mirrored side-by-side so **5 CoWoS-L LSI bridges** span their inner edge for `EnkiBridge-10T` (10 TB/s), while **4 + 4 = 8 HBM3e stacks** flank their outer edges symmetrically.

```text
+---------------------------------------------------------------------------------------------------+
|                        CoWoS-L Organic RDL Interposer + Package Substrate                         |
|                                                                                                   |
|  +---------+   +-----------------------------------+   +-----------------------------------+  +---------+
|  | HBM3e-0 |   |  [HBM PHY 0..3]  |   DIE-0        | L |        DIE-1   |  [HBM PHY 4..7]  |  | HBM3e-4 |
|  |  24 GB  |===|                  |  800.0 mm²     | S |     800.0 mm²  |                  |==|  24 GB  |
|  +---------+   |  +------------+  |  104.0B Tr     | I |     104.0B Tr  |  +------------+  |  +---------+
|  +---------+   |  | GPC0  GPC1 |  |                | 0 |                |  | GPC8  GPC9 |  |  +---------+
|  | HBM3e-1 |===|  | GPC2  GPC3 |  |  +----------+  |===|  +----------+  |  | GPC10 GPC11|  |==| HBM3e-5 |
|  |  24 GB  |   |  +------------+  |  | 64 MB L2 |  | L |  | 64 MB L2 |  |  +------------+  |  |  24 GB  |
|  +---------+   |  |   NoC /    |  |  | 16 Slices|  | S |  | 16 Slices|  |  |   NoC /    |  |  +---------+
|  +---------+   |  |  Crossbar  |  |  | + Dir    |  | I |  | + Dir    |  |  |  Crossbar  |  |  +---------+
|  | HBM3e-2 |===|  +------------+  |  +----------+  |1-3|  +----------+  |  +------------+  |==| HBM3e-6 |
|  |  24 GB  |   |  | GPC4  GPC5 |  |                |===|                |  | GPC12 GPC13|  |  |  24 GB  |
|  +---------+   |  | GPC6  GPC7 |  | [D2D PHY 52mm²]| L | [D2D PHY 52mm²]|  | GPC14 GPC15|  |  +---------+
|  +---------+   |  +------------+  |                | S |                |  +------------+  |  +---------+
|  | HBM3e-3 |===| [DE/RAS/TEE 24]  | [ENL5 x9+PCIe6]| I | [ENL5 x9+AuxIO]|  [DE/RAS/TEE 24] |==| HBM3e-7 |
|  |  24 GB  |   +-----------------------------------+ 4 +-----------------------------------+  |  24 GB  |
|  +---------+                                                                                  +---------+
|                 ╚═══ 9× EnkiLink-5 + PCIe Gen6 x16 ════╝╚═══════ 9× EnkiLink-5 ═════════╝               |
+---------------------------------------------------------------------------------------------------+
```

**Floorplan Principles:**
- **L2-to-D2D Adjacency:** Both 64 MB L2 banks and coherence directories sit directly adjacent to the inner-edge `D2D PHY`, minimizing on-die wire delay for remote-die traffic (14.5 ns total D2D latency).
- **Thermal Spreading:** High-power-density GPC/SM arrays are balanced alongside L2 SRAM and HBM PHY strips to reduce thermal gradients.

---

## 2. Silicon Area Budget (mm²)

Each die measures exactly **800.0 mm²**, totaling **1,600.0 mm²** across both dies.

| Subsystem | Area / Die (mm²) | Total Area (2 Dies, mm²) | Share (%) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Compute (GPC / TPC / SM Array)** | **432.0** | 864.0 | 54.0% | 88 physical SMs (~4.50 mm²/SM = 396 mm²) + GPC/TPC logic (36 mm²) |
| **L2 Cache + NoC Crossbar** | **128.0** | 256.0 | 16.0% | 64 MB L2 SRAM (16 × 4 MB) + Coherence directory + NoC |
| **HBM3e PHY + Memory Controllers** | **84.0** | 168.0 | 10.5% | 4 × 1024-bit HBM3e PHYs + 64 pseudo-channel controllers |
| **D2D Bridge PHY (`EnkiBridge-10T`)** | **52.0** | 104.0 | 6.5% | 5,000 TX + 5,000 RX micro-bump array + CRC/Replay |
| **`EnkiLink-5` (NVLink-5) + PCIe Gen6 I/O** | **48.0** | 96.0 | 6.0% | 9 × 200G PAM4 `EnkiLink-5` SerDes + PCIe Gen6 x16 |
| **DE / RAS / Security (TEE-I/O) / CP** | **24.0** | 48.0 | 3.0% | 400 GB/s DE, RAS MCU, AES-GCM-256, GigaThread CP |
| **Power Grid, Clock Tree, PLL, DFT, Seal** | **32.0** | 64.0 | 4.0% | PLLs, thermal sensors, decap, seal ring, DFT |
| **TOTAL** | **800.0** | **1,600.0** | **100.0%** | **Exact sum: 800.0 mm²/die (1,600.0 mm² total)** |

---

## 3. Transistor Budget & Density Math

On a 4nm-class (4NP) process combining high-density logic and 6T SRAM, the average effective die density is **130.0 MTr/mm²**:

$$\text{Density} = \frac{104.0 \times 10^9\text{ transistors}}{800.0\text{ mm}^2} = \mathbf{130.0\text{ MTr/mm}^2}$$

| Subsystem | Per Die (Billion) | Total (Billion) | Share (%) | Effective Density (MTr/mm²) |
| :--- | :---: | :---: | :---: | :---: |
| **Compute (GPC / TPC / SM Array)** | **64.0** | 128.0 | 61.54% | 148.1 |
| **L2 Cache + NoC Crossbar** | **22.0** | 44.0 | 21.15% | 171.9 |
| **HBM3e PHY + Memory Controllers** | **5.5** | 11.0 | 5.29% | 65.5 |
| **D2D Bridge PHY (`EnkiBridge-10T`)** | **4.0** | 8.0 | 3.85% | 76.9 |
| **`EnkiLink-5` + PCIe Gen6 I/O** | **4.0** | 8.0 | 3.85% | 83.3 |
| **DE / RAS / Security / CP** | **2.5** | 5.0 | 2.40% | 104.2 |
| **Power Grid, Clock Tree, DFT** | **2.0** | 4.0 | 1.92% | 62.5 |
| **TOTAL** | **104.0** | **208.0** | **100.00%** | **130.0 MTr/mm² (Average)** |

---

## 4. Power Budget (1,000 W TDP) & Thermal Engineering

### 4.1 Package-Level Power Breakdown (1,000.0 W Nominal TDP)
Nominal core voltage is **$V_{\text{dd}} = 0.75\text{ V}$** (DVFS range: `0.65 V – 0.85 V`), with configurable TDP from `700 W – 1,200 W` and nominal SXM-class TDP at **1,000.0 W**:

| Power Component | Package Power (W) | Share (%) | Notes |
| :--- | :---: | :---: | :--- |
| **Compute (Tensor Core + SIMT)** | **580.0** | 58.0% | 290.0 W per die under peak FP4/FP8 GEMM |
| **HBM3e Stacks + PHYs** | **145.0** | 14.5% | 8 stacks × ~18.125 W/stack (DRAM + PHY) |
| **L2 Cache + NoC** | **95.0** | 9.5% | 47.5 W per die |
| **`EnkiLink-5` (NVLink-5) + PCIe Gen6** | **75.0** | 7.5% | 18 × `EnkiLink-5` + PCIe Gen6 x16 active I/O |
| **Static Leakage + Clock Tree** | **60.0** | 6.0% | 30.0 W per die (@ 85 °C $T_j$) |
| **D2D Interconnect (`EnkiBridge-10T`)** | **25.0** | 2.5% | 0.35 pJ/bit typical (~20 W at 71% load, 28 W peak) |
| **System Engines (DE / RAS / TEE-I/O)** | **20.0** | 2.0% | 10.0 W per die |
| **TOTAL TDP** | **1,000.0** | **100.0%** | **Exact sum: 1,000.0 W** |

### 4.2 Power Delivery Network (PDN) & Current Demand
- At $1{,}000\text{ W}$ TDP and $0.75\text{ V}$ core voltage (~800 W on the core rail excluding HBM/IO):
  $$I_{\text{core}} \approx \frac{800\text{ W}}{0.75\text{ V}} \approx \mathbf{1{,}067\text{ A}}$$
- Delivered at sub-milliohm impedance ($< 0.25\text{ m}\Omega$) using embedded deep-trench capacitors (eDTC) and 48V→0.75V multi-phase Vertical Power Delivery (VPD).

### 4.3 Thermal Envelope & Cooling
- **Maximum Junction Temperature ($T_{j,\max}$):** `85.0 °C`.
- **Average Heat Flux:** ~800 W across 1,600 mm² = **50.0 W/cm²** average (~85–100 W/cm² local SM hotspots).
- **Cooling:** Direct-to-chip liquid cooling (25–40 °C inlet water) for rack-scale deployments, with 1000W high-airflow HGX air-cooled chassis also supported.

---

## 5. CoWoS-L Packaging Architecture

**CoWoS-L** is chosen over monolithic silicon interposers (CoWoS-S) for three key reasons:
1. **Exceeding the Reticle Limit:** 1,600 mm² of logic plus 8 × HBM3e stacks exceeds a single silicon interposer reticle; CoWoS-L embeds compact **LSI (Local Silicon Interconnect)** bridges inside an organic RDL interposer, cutting cost and warpage.
2. **Ultra-Dense D2D Routing:** Five LSI bridges route `10,000` micro-bump signals at `< 1 µm` line/space (L/S) for `10 TB/s` at `0.35 pJ/bit`.
3. **Low-Resistance Power Delivery:** Embedded **TIV (Through-InFO Via)** vertical power pillars deliver high current directly beneath the compute dies.
