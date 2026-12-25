"""Report & Publication-Quality SVG Diagram Generator for NAM / ENKI-1.

Executes the architectural model and all workload suites, writes structured
JSON and Markdown reports, and renders pure-SVG publication-quality diagrams:
  - reports/benchmark_results.json
  - reports/summary_report.md
  - reports/roofline_plot.svg
  - reports/die_floorplan.svg
  - reports/llm_perf_comparison.svg
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json
import math
import sys

# Ensure repo root is on sys.path when invoked as `python3 sim/generate_reports.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.arch_model import Enki1ArchModel
from sim.workloads import (
    compare_gpus_on_llms,
    run_d2d_hbm_analysis,
    run_flash_attention_suite,
    run_gemm_sweep,
    run_llm_suite,
)


REPORTS_DIR = REPO_ROOT / "reports"


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# 1. Roofline Plot SVG (1200x520 GitHub-Dark)
# ---------------------------------------------------------------------------
def generate_roofline_svg(
    model: Enki1ArchModel,
    gemm_results: List[Dict[str, Any]],
    llm_results: List[Dict[str, Any]],
    fa3_results: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render clean GitHub-dark log-log Roofline SVG (1200x520) with zero overlaps."""
    w, h = 1200, 520
    ml, mr, mt, mb = 84, 290, 68, 64
    pw = w - ml - mr
    ph = h - mt - mb

    x_min, x_max = 1.0, 100000.0
    y_min, y_max = 10.0, 45000.0
    lx_min, lx_max = math.log10(x_min), math.log10(x_max)
    ly_min, ly_max = math.log10(y_min), math.log10(y_max)

    def sx(ai: float) -> float:
        return ml + ((math.log10(max(x_min, min(x_max, ai))) - lx_min) / (lx_max - lx_min)) * pw

    def sy(tflops: float) -> float:
        return mt + ph - ((math.log10(max(y_min, min(y_max, tflops))) - ly_min) / (ly_max - ly_min)) * ph

    peaks = model.all_peak_tflops("boost")
    bws = model.bandwidths_gb_s()
    hbm_bw = bws["hbm3e_total_gb_s"]
    d2d_bw = bws["d2d_bidir_gb_s"]
    l2_bw = bws["l2_total_gb_s"]

    sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<style>",
        f"  .sans {{ font-family: {sans}; }}",
        f"  .mono {{ font-family: {mono}; }}",
        "  .title { font-size: 18px; font-weight: 700; fill: #e6edf3; }",
        "  .sub { font-size: 11.5px; fill: #8b949e; }",
        "  .axis { font-size: 12px; font-weight: 600; fill: #e6edf3; }",
        "  .tick { font-size: 10px; fill: #8b949e; }",
        "  .roof { font-size: 10px; font-weight: 700; }",
        "  .pt { font-size: 10px; font-weight: 600; fill: #e6edf3; }",
        "  .lhdr { font-size: 11.5px; font-weight: 700; fill: #e6edf3; }",
        "  .ltxt { font-size: 10.5px; fill: #8b949e; }",
        "</style>",
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="11" fill="none" stroke="#30363d" stroke-width="1"/>',
        f'<text x="{ml}" y="32" class="sans title">NAM / ENKI-1 Roofline Performance Model (Boost 1.92 GHz)</text>',
        f'<text x="{ml}" y="52" class="sans sub">160 Active SMs · 640 5th-Gen Tensor Cores · HBM3e 8.19 TB/s · D2D 10.0 TB/s · Unified L2 15.73 TB/s</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="4" fill="#161b22" stroke="#30363d" stroke-width="1"/>',
    ]

    for exp in range(0, 6):
        val = 10.0 ** exp
        gx = sx(val)
        svg.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#21262d" stroke-width="1"/>')
        lbl = f"{int(val/1000)}k" if val >= 10000 else f"{int(val):,}"
        svg.append(f'<text x="{gx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="mono tick">{lbl}</text>')

    for exp in range(1, 5):
        val = 10.0 ** exp
        gy = sy(val)
        svg.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{gy+3.5:.1f}" text-anchor="end" class="mono tick">{int(val):,}</text>')

    svg.append(f'<clipPath id="plotClip"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}"/></clipPath>')
    svg.append('<g clip-path="url(#plotClip)">')

    top_ceil = peaks["fp4_sparse"]
    bw_roofs = [
        ("L2 (15.73 TB/s)", l2_bw, "#58a6ff", "6,4"),
        ("D2D (10.0 TB/s)", d2d_bw, "#d29922", "4,4"),
        ("HBM3e (8.19 TB/s)", hbm_bw, "#e6edf3", ""),
    ]
    for name, bw, color, dash in bw_roofs:
        ai_s = max(x_min, (y_min * 1000.0) / bw)
        ai_e = min(x_max, (top_ceil * 1000.0) / bw)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'<line x1="{sx(ai_s):.1f}" y1="{sy((ai_s*bw)/1000.0):.1f}" '
            f'x2="{sx(ai_e):.1f}" y2="{sy((ai_e*bw)/1000.0):.1f}" '
            f'stroke="{color}" stroke-width="2"{dash_attr}/>'
        )

    ceilings = [
        ("FP4 2:4 Sparse", peaks["fp4_sparse"], "#f85149", "5,3"),
        ("FP4 Dense", peaks["fp4_dense"], "#d29922", ""),
        ("FP8 Dense", peaks["fp8_dense"], "#58a6ff", ""),
        ("BF16 Dense", peaks["bf16_dense"], "#3fb950", ""),
        ("FP32 SIMT", peaks["fp32_simt"], "#8b949e", "3,3"),
    ]
    for name, ceil_tf, color, dash in ceilings:
        ridge_hbm = (ceil_tf * 1000.0) / hbm_bw
        y_pos = sy(ceil_tf)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'<line x1="{sx(ridge_hbm):.1f}" y1="{y_pos:.1f}" x2="{sx(x_max):.1f}" y2="{y_pos:.1f}" '
            f'stroke="{color}" stroke-width="2.2"{dash_attr}/>'
        )
        svg.append(f'<circle cx="{sx(ridge_hbm):.1f}" cy="{y_pos:.1f}" r="4" fill="{color}" stroke="#0d1117" stroke-width="1.2"/>')
        lbl_y = (y_pos + 14) if name == "BF16 Dense" else (y_pos - 6)
        svg.append(
            f'<text x="{sx(x_max)-10:.1f}" y="{lbl_y:.1f}" text-anchor="end" class="mono roof" fill="{color}">'
            f'{_xml_escape(name)}: {ceil_tf:,.0f} TF (AI*={ridge_hbm:.0f})</text>'
        )

    # Clean non-overlapping bandwidth roof slope labels placed in open left region
    for lbl, ai_pos, bw, color, dy in [
        ("L2 15.7 TB/s", 2.2, l2_bw, "#58a6ff", -12),
        ("HBM3e 8.2 TB/s", 16.0, hbm_bw, "#e6edf3", 16),
    ]:
        px, py = sx(ai_pos), sy((ai_pos * bw) / 1000.0) + dy
        svg.append(
            f'<text x="{px:.1f}" y="{py:.1f}" class="mono roof" fill="{color}" '
            f'transform="rotate(-28 {px:.1f} {py:.1f})">{lbl}</text>'
        )

    def _find_gemm(m: int, prec: str) -> Dict[str, Any]:
        for g in gemm_results:
            if g["m"] == m and g["n"] == m and g["k"] == m and g["mode"] == f"{prec}_dense":
                return g
        return gemm_results[0]

    g_fp4 = _find_gemm(8192, "fp4")
    g_fp8 = _find_gemm(8192, "fp8")
    g_bf16 = _find_gemm(8192, "bf16")
    fa3_8k = next(
        x for x in fa3_results["flash_attention_3_sweep"]
        if x["precision"] == "fp8" and x["seq_len"] == 8192
    )
    llm_70b_b32 = next(
        x for x in llm_results if x["short_model"] == "Llama-3 70B FP4" and x["batch_size"] == 32
    )
    llm_70b_b1 = next(
        x for x in llm_results if x["short_model"] == "Llama-3 70B FP4" and x["batch_size"] == 1
    )
    dec_b1_tf = min(peaks["fp4_dense"] * 0.76, (llm_70b_b1["decode_ai"] * hbm_bw * 0.82) / 1000.0)
    dec_b32_tf = min(peaks["fp4_dense"] * 0.76, (llm_70b_b32["decode_ai"] * hbm_bw * 0.82) / 1000.0)
    pre_70b_tf = min(peaks["fp4_dense"] * 0.76, (llm_70b_b32["prefill_ai"] * hbm_bw * 0.82) / 1000.0)

    # Numbered markers (1..7) on plot + clean legend on right = ZERO label collisions!
    workloads_pts = [
        ("1", "GEMM 8K³ FP4", g_fp4["arithmetic_intensity_hbm"], g_fp4["achieved_tflops"], "#d29922"),
        ("2", "GEMM 8K³ FP8", g_fp8["arithmetic_intensity_hbm"], g_fp8["achieved_tflops"], "#58a6ff"),
        ("3", "GEMM 8K³ BF16", g_bf16["arithmetic_intensity_hbm"], g_bf16["achieved_tflops"], "#3fb950"),
        ("4", "FlashAttn-3 8K FP8", fa3_8k["arithmetic_intensity_hbm"], fa3_8k["achieved_tflops"], "#bc8cff"),
        ("5", "70B Prefill FP4", llm_70b_b32["prefill_ai"], pre_70b_tf, "#f85149"),
        ("6", "70B Decode B=32", llm_70b_b32["decode_ai"], dec_b32_tf, "#d29922"),
        ("7", "70B Decode B=1", llm_70b_b1["decode_ai"], dec_b1_tf, "#f85149"),
    ]
    for num, lbl, ai_v, tf_v, col in workloads_pts:
        px, py = sx(min(x_max * 0.72, ai_v)), sy(tf_v)
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{col}" stroke="#0d1117" stroke-width="1.5"/>')
        svg.append(f'<text x="{px:.1f}" y="{py+3.5:.1f}" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#0d1117">{num}</text>')

    svg.append("</g>")

    svg.append(f'<text x="{ml + pw/2:.1f}" y="{h - 18}" text-anchor="middle" class="sans axis">Arithmetic Intensity (FLOPs / Byte — Log Scale)</text>')
    svg.append(
        f'<text x="24" y="{mt + ph/2:.1f}" text-anchor="middle" class="sans axis" '
        f'transform="rotate(-90 24 {mt + ph/2:.1f})">Performance (TFLOPS — Log Scale)</text>'
    )

    # Right Legend Card
    lx = ml + pw + 18
    lw = mr - 34
    svg.append(f'<rect x="{lx}" y="{mt}" width="{lw}" height="{ph}" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
    svg.append(f'<text x="{lx+14}" y="{mt+24}" class="sans lhdr">Bandwidth Roofs</text>')
    cy = mt + 44
    for name, bw, col, dash in bw_roofs:
        dash_a = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx+14}" y1="{cy-4}" x2="{lx+34}" y2="{cy-4}" stroke="{col}" stroke-width="2.2"{dash_a}/>')
        svg.append(f'<text x="{lx+42}" y="{cy}" class="mono ltxt">{name}</text>')
        cy += 20

    cy += 8
    svg.append(f'<line x1="{lx+12}" y1="{cy-12}" x2="{lx+lw-12}" y2="{cy-12}" stroke="#21262d"/>')
    svg.append(f'<text x="{lx+14}" y="{cy+6}" class="sans lhdr">Simulated Workloads</text>')
    cy += 28
    for num, lbl, ai_v, tf_v, col in workloads_pts:
        svg.append(f'<circle cx="{lx+22}" cy="{cy-4}" r="7.5" fill="{col}"/>')
        svg.append(f'<text x="{lx+22}" y="{cy-0.5}" text-anchor="middle" class="mono" font-size="9" font-weight="700" fill="#0d1117">{num}</text>')
        svg.append(f'<text x="{lx+36}" y="{cy}" class="sans ltxt">{_xml_escape(lbl)}: <tspan fill="#e6edf3" font-weight="600">{tf_v:,.0f} TF</tspan></text>')
        cy += 26

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Dual-Die CoWoS-L Floorplan SVG (1200x680 GitHub-Dark)
# ---------------------------------------------------------------------------
def generate_die_floorplan_svg(model: Enki1ArchModel, out_path: Path) -> None:
    """Render clean GitHub-dark dual-die CoWoS-L chiplet floorplan (1200x680)."""
    w, h = 1200, 680
    gpu = model.gpu
    comp = model.compute
    mem = model.memory
    ic = model.interconnect
    area = model.area_breakdown()
    pwr = model.power_thermal_budget()
    sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<style>",
        f"  .sans {{ font-family: {sans}; }}",
        f"  .mono {{ font-family: {mono}; }}",
        "  .title { font-size: 18px; font-weight: 700; fill: #e6edf3; }",
        "  .sub { font-size: 11.5px; fill: #8b949e; }",
        "  .dhdr { font-size: 12.5px; font-weight: 700; fill: #e6edf3; }",
        "  .bhdr { font-size: 10.5px; font-weight: 700; fill: #e6edf3; }",
        "  .bsub { font-size: 9.5px; fill: #8b949e; }",
        "  .fhdr { font-size: 11px; font-weight: 700; fill: #e6edf3; }",
        "  .ftxt { font-size: 10px; fill: #8b949e; }",
        "</style>",
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="11" fill="none" stroke="#30363d" stroke-width="1"/>',
        f'<text x="32" y="34" class="sans title">{_xml_escape(gpu["name"])} ({_xml_escape(gpu["codename"])}) — Dual-Die CoWoS-L Package Floorplan</text>',
        f'<text x="32" y="54" class="sans sub">{_xml_escape(gpu["process_node"])} · 2× {gpu["die_area_per_die_mm2"]:.0f} mm² Silicon · '
        f'{gpu["total_transistors_billions"]:.0f}B Transistors · {pwr["tdp_watts"]:.0f}W Liquid-Cooled TDP</text>',
        # Outer CoWoS-L Package
        '<rect x="28" y="68" width="1144" height="500" rx="10" fill="#161b22" stroke="#30363d" stroke-width="1.2"/>',
        '<text x="44" y="88" class="mono" font-size="10" font-weight="700" fill="#8b949e">CoWoS-L RDL INTERPOSER &amp; ORGANIC SUBSTRATE</text>',
    ]

    def draw_hbm_column(x: int, start_idx: int) -> None:
        y0, sh, gap = 104, 102, 12
        for i in range(4):
            yy = y0 + i * (sh + gap)
            svg.append(f'<rect x="{x}" y="{yy}" width="108" height="{sh}" rx="6" fill="#0d1117" stroke="#3fb950" stroke-width="1.2"/>')
            svg.append(f'<text x="{x+54}" y="{yy+28}" text-anchor="middle" class="sans bhdr" fill="#3fb950">HBM3e #{start_idx+i}</text>')
            svg.append(f'<text x="{x+54}" y="{yy+48}" text-anchor="middle" class="mono bsub">{mem["hbm3e"]["capacity_per_stack_gb"]} GB · 1024b</text>')
            svg.append(f'<text x="{x+54}" y="{yy+66}" text-anchor="middle" class="mono bsub">1,024 GB/s</text>')
            svg.append(f'<line x1="{x+14}" y1="{yy+84}" x2="{x+94}" y2="{yy+84}" stroke="#21262d" stroke-width="3"/>')

    draw_hbm_column(44, 0)
    draw_hbm_column(1048, 4)

    def draw_die(x: int, die_idx: int) -> None:
        dw, dh, y = 382, 456, 100
        svg.append(f'<rect x="{x}" y="{y}" width="{dw}" height="{dh}" rx="8" fill="#0d1117" stroke="#58a6ff" stroke-width="1.3"/>')
        svg.append(
            f'<text x="{x+dw/2:.1f}" y="{y+22}" text-anchor="middle" class="sans dhdr">'
            f'Compute Die {die_idx} ({gpu["die_area_per_die_mm2"]:.0f} mm² · {gpu["transistors_per_die_billions"]:.0f}B Tr)</text>'
        )
        # Top EnkiLink-5
        svg.append(f'<rect x="{x+12}" y="{y+32}" width="{dw-24}" height="32" rx="5" fill="#161b22" stroke="#bc8cff" stroke-width="1"/>')
        svg.append(
            f'<text x="{x+dw/2:.1f}" y="{y+52}" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="#bc8cff">'
            f'EnkiLink-5: 9 Links · 900 GB/s Bidir · TEE-I/O</text>'
        )
        # HBM PHY strip (outer) & D2D PHY strip (inner)
        phy_w, d2d_w = 24, 24
        phy_x = x + 12 if die_idx == 0 else x + dw - 12 - phy_w
        d2d_x = x + dw - 12 - d2d_w if die_idx == 0 else x + 12
        svg.append(f'<rect x="{phy_x}" y="{y+72}" width="{phy_w}" height="324" rx="4" fill="#161b22" stroke="#3fb950"/>')
        svg.append(f'<text x="{phy_x+12}" y="{y+234}" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#3fb950" transform="rotate(-90 {phy_x+12} {y+234})">4× HBM3e PHY (4,096 GB/s)</text>')
        svg.append(f'<rect x="{d2d_x}" y="{y+72}" width="{d2d_w}" height="324" rx="4" fill="#161b22" stroke="#d29922"/>')
        svg.append(f'<text x="{d2d_x+12}" y="{y+234}" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#d29922" transform="rotate(-90 {d2d_x+12} {y+234})">D2D PHY (5,000 wires/dir)</text>')

        core_x = x + 44
        core_w = dw - 88  # 294px wide -> plenty of room!
        gpc_w = (core_w - 10) / 2.0  # 142px each
        gpc_h = 56
        # Top 4 GPCs
        for row in range(2):
            for col in range(2):
                gidx = die_idx * 8 + row * 2 + col
                gx = core_x + col * (gpc_w + 10)
                gy = y + 72 + row * (gpc_h + 8)
                svg.append(f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{gpc_w:.1f}" height="{gpc_h}" rx="5" fill="#161b22" stroke="#58a6ff" stroke-width="1"/>')
                svg.append(f'<text x="{gx+gpc_w/2:.1f}" y="{gy+22:.1f}" text-anchor="middle" class="sans bhdr">GPC {gidx}</text>')
                svg.append(f'<text x="{gx+gpc_w/2:.1f}" y="{gy+40:.1f}" text-anchor="middle" class="mono bsub">10 SMs · 40 TCs</text>')

        # Central Unified L2
        l2_y = y + 202
        svg.append(f'<rect x="{core_x}" y="{l2_y}" width="{core_w}" height="58" rx="5" fill="#161b22" stroke="#58a6ff" stroke-width="1.3"/>')
        svg.append(f'<text x="{core_x+core_w/2:.1f}" y="{l2_y+24}" text-anchor="middle" class="sans bhdr" fill="#58a6ff">Unified L2 Cache · {mem["l2_cache"]["size_per_die_mb"]} MB (16×4 MB)</text>')
        svg.append(f'<text x="{core_x+core_w/2:.1f}" y="{l2_y+44}" text-anchor="middle" class="mono bsub">Directory MESI · {mem["l2_cache"]["total_bandwidth_gb_s"]/2:,.1f} GB/s Local</text>')

        # Bottom 4 GPCs
        for row in range(2):
            for col in range(2):
                gidx = die_idx * 8 + 4 + row * 2 + col
                gx = core_x + col * (gpc_w + 10)
                gy = y + 268 + row * (gpc_h + 8)
                svg.append(f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{gpc_w:.1f}" height="{gpc_h}" rx="5" fill="#161b22" stroke="#58a6ff" stroke-width="1"/>')
                svg.append(f'<text x="{gx+gpc_w/2:.1f}" y="{gy+22:.1f}" text-anchor="middle" class="sans bhdr">GPC {gidx}</text>')
                svg.append(f'<text x="{gx+gpc_w/2:.1f}" y="{gy+40:.1f}" text-anchor="middle" class="mono bsub">10 SMs · 40 TCs</text>')

        # Bottom I/O & Engines
        eng_y = y + 404
        svg.append(f'<rect x="{x+12}" y="{eng_y}" width="{dw-24}" height="40" rx="5" fill="#161b22" stroke="#30363d"/>')
        top_txt = "PCIe Gen6 x16 (256 GB/s) · Decomp 400 GB/s" if die_idx == 0 else "GigaThread Proc · 7× MIG · RAS · TEE-I/O"
        svg.append(f'<text x="{x+dw/2:.1f}" y="{eng_y+24}" text-anchor="middle" class="mono" font-size="10" fill="#e6edf3">{top_txt}</text>')

    draw_die(168, 0)
    draw_die(650, 1)

    # Center 5x CoWoS-L LSI Bridges (EnkiBridge-10T)
    bx, bw = 558, 84
    svg.append(f'<rect x="{bx}" y="156" width="{bw}" height="340" rx="6" fill="#0d1117" stroke="#d29922" stroke-width="1.3" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{bx+bw/2:.1f}" y="176" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#d29922">EnkiBridge</text>')
    svg.append(f'<text x="{bx+bw/2:.1f}" y="190" text-anchor="middle" class="mono" font-size="9" fill="#8b949e">10 TB/s</text>')
    for i in range(5):
        ly = 204 + i * 48
        svg.append(f'<rect x="{bx+8}" y="{ly}" width="{bw-16}" height="36" rx="4" fill="#161b22" stroke="#d29922"/>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{ly+15}" text-anchor="middle" class="mono" font-size="9.5" font-weight="700" fill="#e6edf3">LSI #{i}</text>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{ly+29}" text-anchor="middle" class="mono" font-size="8.5" fill="#d29922">2 TB/s</text>')
        svg.append(f'<line x1="550" y1="{ly+18}" x2="{bx+8}" y2="{ly+18}" stroke="#d29922" stroke-width="1.8"/>')
        svg.append(f'<line x1="{bx+bw-8}" y1="{ly+18}" x2="650" y2="{ly+18}" stroke="#d29922" stroke-width="1.8"/>')
    svg.append(f'<text x="{bx+bw/2:.1f}" y="464" text-anchor="middle" class="mono" font-size="9" fill="#e6edf3">14.5 ns</text>')
    svg.append(f'<text x="{bx+bw/2:.1f}" y="480" text-anchor="middle" class="mono" font-size="8.5" fill="#8b949e">0.35 pJ/b</text>')

    for i in range(4):
        yc = 155 + i * 114
        svg.append(f'<line x1="152" y1="{yc}" x2="168" y2="{yc}" stroke="#3fb950" stroke-width="3"/>')
        svg.append(f'<line x1="1032" y1="{yc}" x2="1048" y2="{yc}" stroke="#3fb950" stroke-width="3"/>')

    # Clean 4-column Summary Footer (286px per column, short concise lines -> ZERO collision)
    fy = 584
    svg.append(f'<rect x="28" y="{fy}" width="1144" height="78" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
    cols = [
        ("Compute Resources", f'{comp["total_gpcs"]} GPCs · {comp["total_active_sms"]} Active SMs ({comp["total_physical_sms"]} Phys)', f'{comp["total_tensor_cores"]} 5th-Gen TCs · 10.07 PF FP4'),
        ("Memory Hierarchy", f'HBM3e: {mem["hbm3e"]["total_capacity_gb"]} GB @ {mem["hbm3e"]["total_bandwidth_gb_s"]:,.0f} GB/s', f'L2: {mem["l2_cache"]["total_size_mb"]} MB · L1/SMEM: 40 MB'),
        ("Interconnect & I/O", 'D2D: 10 TB/s Bidir (5× LSI)', 'EnkiLink-5: 1.8 TB/s · PCIe6: 256 GB/s'),
        ("Area & Power Budget", f'Area: {area["total_mm2"]:.0f} mm² (54% Compute)', f'TDP: {pwr["tdp_watts"]:.0f} W Liquid · Tj {pwr["tj_max_celsius"]:.0f}°C'),
    ]
    col_w = 1144 / 4.0
    for idx, (hdr, l1, l2) in enumerate(cols):
        cx = 28 + idx * col_w + 16
        if idx > 0:
            svg.append(f'<line x1="{28+idx*col_w:.1f}" y1="{fy+12}" x2="{28+idx*col_w:.1f}" y2="{fy+66}" stroke="#21262d"/>')
        svg.append(f'<text x="{cx:.1f}" y="{fy+24}" class="sans fhdr">{_xml_escape(hdr)}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{fy+44}" class="mono ftxt">{_xml_escape(l1)}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{fy+62}" class="mono ftxt">{_xml_escape(l2)}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. LLM Performance Comparison SVG (1200x480 GitHub-Dark)
# ---------------------------------------------------------------------------
def generate_llm_comparison_svg(comparisons: List[Dict[str, Any]], out_path: Path) -> None:
    """Render clean 2-panel GitHub-dark bar chart comparing H100, B200, and ENKI-1."""
    w, h = 1200, 480
    sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    mono = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<style>",
        f"  .sans {{ font-family: {sans}; }}",
        f"  .mono {{ font-family: {mono}; }}",
        "  .title { font-size: 18px; font-weight: 700; fill: #e6edf3; }",
        "  .sub { font-size: 11.5px; fill: #8b949e; }",
        "  .pt { font-size: 13px; font-weight: 700; fill: #e6edf3; }",
        "  .tick { font-size: 10px; fill: #8b949e; }",
        "  .cat { font-size: 10.5px; font-weight: 600; fill: #e6edf3; }",
        "  .val { font-size: 9.5px; font-weight: 700; fill: #e6edf3; }",
        "  .spd { font-size: 9.5px; font-weight: 700; fill: #3fb950; }",
        "  .leg { font-size: 11px; font-weight: 600; fill: #e6edf3; }",
        "</style>",
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="11" fill="none" stroke="#30363d" stroke-width="1"/>',
        '<text x="32" y="34" class="sans title">LLM Inference Throughput: NAM ENKI-1 vs NVIDIA H100 SXM5 &amp; Blackwell B200</text>',
        '<text x="32" y="54" class="sans sub">Per-GPU Throughput (Batch Size = 32, Context = 2048 tokens) · Native MXFP4/FP8 Tensor Cores + EnkiLink-5</text>',
    ]

    gpu_order = [
        ("H100 SXM5", "#6e7681"),
        ("B200 SXM", "#58a6ff"),
        ("ENKI-1", "#3fb950"),
    ]
    lx = 32
    for gname, gcol in gpu_order:
        svg.append(f'<rect x="{lx}" y="68" width="12" height="12" rx="3" fill="{gcol}"/>')
        svg.append(f'<text x="{lx+18}" y="78" class="sans leg">{gname}</text>')
        lx += 135

    def draw_panel(
        px: int, py: int, pw: int, ph: int, panel_title: str,
        metric_key: str, speedup_key: str, y_unit: str,
    ) -> None:
        svg.append(f'<text x="{px}" y="{py-12}" class="sans pt">{panel_title}</text>')
        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
        max_val = max(c["gpus"][g][metric_key] for c in comparisons for g, _ in gpu_order)
        mag = 10 ** math.floor(math.log10(max_val))
        y_top = math.ceil((max_val * 1.24) / (mag * 0.5)) * (mag * 0.5)

        for step in range(5):
            frac = step / 4.0
            val = y_top * frac
            gy = py + ph - frac * ph
            svg.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
            lbl = f"{val/1000:.1f}k" if val >= 1000 else f"{val:.0f}"
            svg.append(f'<text x="{px-8}" y="{gy+3.5:.1f}" text-anchor="end" class="mono tick">{lbl}</text>')

        svg.append(
            f'<text x="{px-44}" y="{py+ph/2:.1f}" text-anchor="middle" class="sans tick" '
            f'transform="rotate(-90 {px-44} {py+ph/2:.1f})">{y_unit}</text>'
        )

        ng = len(comparisons)
        gw = pw / ng
        bar_w, bar_gap = 26, 6
        tot_w = 3 * bar_w + 2 * bar_gap
        for gi, comp in enumerate(comparisons):
            gxc = px + (gi + 0.5) * gw
            sx = gxc - tot_w / 2.0
            for bi, (gname, gcol) in enumerate(gpu_order):
                val = comp["gpus"][gname][metric_key]
                bh = (val / y_top) * ph
                bx = sx + bi * (bar_w + bar_gap)
                by = py + ph - bh
                svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{gcol}"/>')
                v_lbl = f"{val/1000:.1f}k" if val >= 1000 else f"{val:.0f}"
                svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="mono val">{v_lbl}</text>')
                if bi == 2:
                    svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-19:.1f}" text-anchor="middle" class="mono spd">{comp[speedup_key]:.2f}×</text>')
            parts = comp["short_model"].rsplit(" ", 1)
            svg.append(f'<text x="{gxc:.1f}" y="{py+ph+18}" text-anchor="middle" class="sans cat">{_xml_escape(parts[0])}</text>')
            if len(parts) > 1:
                svg.append(f'<text x="{gxc:.1f}" y="{py+ph+33}" text-anchor="middle" class="mono tick">{_xml_escape(parts[1])}</text>')

    draw_panel(74, 120, 496, 286, "A. LLM Decode Throughput (tok/s/GPU)", "decode_tok_s_per_gpu", "speedup_decode_vs_h100", "Decode tok/s/GPU")
    draw_panel(668, 120, 496, 286, "B. LLM Prefill Throughput (tok/s/GPU)", "prefill_tok_s_per_gpu", "speedup_prefill_vs_h100", "Prefill tok/s/GPU")

    svg.append(
        '<text x="32" y="462" class="sans tick">Green numbers show ENKI-1 speedup vs H100 SXM5. H100 lacks native FP4 Tensor Cores and executes FP4 models via FP8 dequantization.</text>'
    )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Markdown Summary Report
# ---------------------------------------------------------------------------
def generate_markdown_report(results: Dict[str, Any], out_path: Path) -> None:
    """Write executive & technical performance/PPA report to reports/summary_report.md."""
    arch = results["architecture"]
    peaks = arch["peak_tflops_boost"]
    sust = arch["sustained_tflops_1000w"]
    bws = arch["bandwidths_gb_s"]
    ridge = arch["ridge_points_boost"]
    area = arch["area"]
    pwr = arch["power_thermal"]

    lines: List[str] = [
        "# NAM / ENKI-1 Performance, Power, Area & Workload Simulation Report",
        "",
        "All architectural parameters are dynamically loaded from `specs/enki1_config.yaml` and verified against first-principles hardware formulas (0 validation errors).",
        "",
        "## 1. Executive Architecture & PPA Summary",
        "",
        "| Metric | Value | Notes |",
        "| :--- | :--- | :--- |",
        f"| **GPU / Codename** | {arch['gpu']['name']} (`{arch['gpu']['codename']}`) | {arch['gpu']['architecture_class']} |",
        f"| **Process & Packaging** | {arch['gpu']['process_node']} | {arch['gpu']['packaging']} |",
        f"| **Silicon Area / Transistors** | {area['total_mm2']:,.0f} mm² (2× {area['per_die_mm2']:,.0f} mm²) | {arch['transistors']['total_billions']:.0f}B Tr ({arch['transistors']['density_mtr_per_mm2']:.0f} MTr/mm²) |",
        f"| **Compute Hierarchy** | {arch['compute']['total_gpcs']} GPCs · {arch['compute']['total_active_tpcs']} TPCs · {arch['compute']['total_active_sms']} Active SMs | {arch['compute']['total_tensor_cores']} 5th-Gen Tensor Cores ({arch['clocks']['base_clock_ghz']} / {arch['clocks']['boost_clock_ghz']} GHz) |",
        f"| **HBM3e Memory** | 192 GB (8× 24 GB) @ {bws['hbm3e_total_gb_s']:,.0f} GB/s | 8,192-bit bus @ 8.0 Gbps |",
        f"| **Unified L2 / L1+SMEM** | 128 MB L2 ({bws['l2_total_gb_s']:,.2f} GB/s) / 40 MB L1 ({bws['l1_smem_uni_gb_s']:,.1f} GB/s) | Directory MESI across dual dies |",
        f"| **D2D Interconnect** | EnkiBridge-10T: {bws['d2d_bidir_gb_s']:,.0f} GB/s Bidir | 5× LSI bridges, 14.5 ns, 0.35 pJ/bit |",
        f"| **Scale-Out / Host I/O** | 18× EnkiLink-5 ({bws['nvlink5_bidir_gb_s']:,.0f} GB/s) · PCIe Gen6 x16 ({bws['pcie6_raw_bidir_gb_s']:,.0f} GB/s) | + 800 GB/s Decompression Engine |",
        f"| **Power & Thermal** | {pwr['tdp_watts']:,.0f} W TDP ({pwr['min_configurable_tdp_watts']:.0f}–{pwr['max_configurable_tdp_watts']:.0f} W) | {pwr['silicon_power_density_w_per_cm2']:.1f} W/cm² · Tj Max {pwr['tj_max_celsius']:.0f}°C |",
        "",
        "## 2. Compute Throughput & Roofline Ridge Points",
        "",
        "| Precision Mode | Boost Peak (TFLOPS) | Sustained @ 1000W (TFLOPS) | Peak TFLOPS/W | HBM3e Ridge (FLOPs/B) | L2 Ridge (FLOPs/B) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    display_modes = [
        ("FP4 2:4 Sparse (MXFP4)", "fp4_sparse"),
        ("FP4 Dense (MXFP4)", "fp4_dense"),
        ("FP6 Dense (MXFP6)", "fp6_dense"),
        ("FP8 Dense (MXFP8)", "fp8_dense"),
        ("FP8 2:4 Sparse (MXFP8)", "fp8_sparse"),
        ("BF16 Dense", "bf16_dense"),
        ("FP16 Dense", "fp16_dense"),
        ("TF32 Dense", "tf32_dense"),
        ("FP32 SIMT", "fp32_simt"),
        ("FP64 Tensor / SIMT", "fp64_tensor_dense"),
    ]
    for label, key in display_modes:
        lines.append(
            f"| {label} | {peaks[key]:,.2f} | {sust[key]:,.2f} | "
            f"{pwr['peak_tflops_per_watt'][key]:.3f} | "
            f"{ridge[key]['hbm3e']:,.1f} | {ridge[key]['l2']:,.1f} |"
        )

    lines.extend([
        "",
        "![Roofline Model](roofline_plot.svg)",
        "",
        "## 3. Dual-Die CoWoS-L Floorplan, Area & Power Breakdown",
        "",
        "![Dual-Die CoWoS-L Floorplan](die_floorplan.svg)",
        "",
        "| Subsystem | Area / Die (mm²) | Total Area (mm²) | Area Share | Power (W) | Power Share |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])

    area_to_pwr = [
        ("Compute (SMs & GPCs)", "compute_sms_and_gpcs", "compute_tensor_and_simt"),
        ("Unified L2 Cache & Coherent NoC", "l2_cache_and_noc", "l2_cache_and_noc"),
        ("HBM3e PHY, MC & Stacks", "hbm3e_phy_and_mc", "hbm3e_stacks_and_phy"),
        ("D2D EnkiBridge-10T", "d2d_bridge_phy", "d2d_interconnect"),
        ("EnkiLink-5 & PCIe Gen6 I/O", "nvlink5_and_pcie6_io", "nvlink5_and_pcie6_io"),
        ("Decompression, RAS & Security", "decompression_ras_security_engines", "engines_ras_security_de"),
        ("Power Grid, Clock & Leakage", "power_grid_clock_and_overhead", "static_leakage_and_clock_tree"),
    ]
    for lbl, ak, pk in area_to_pwr:
        ac = area["components"][ak]
        pc = pwr["components"][pk]
        lines.append(
            f"| {lbl} | {ac['per_die_mm2']:.1f} | {ac['total_mm2']:.1f} | {ac['share_pct']:.1f}% | "
            f"{pc['watts']:.1f} | {pc['share_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 4. Dense GEMM Sweep (Representative Shapes)",
        "",
        "| Workload | Precision | AI (F/B) | Achieved (TFLOPS) | % of Peak | Latency (ms) | HBM3e Util | Bound |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for g in results["gemm_sweep"]:
        if g["m"] in (2048, 8192, 16384) or not g["label"].startswith("GEMM "):
            lines.append(
                f"| {g['label']} | {g['mode']} | {g['arithmetic_intensity_hbm']:,.1f} | "
                f"{g['achieved_tflops']:,.1f} | {g['pct_of_peak']:.1f}% | "
                f"{g['latency_ms']:.3f} | {g['hbm_util_pct']:.1f}% | {g['bound']} |"
            )

    lines.extend([
        "",
        "## 5. LLM Prefill & Decode Comparison (ENKI-1 vs H100 & B200)",
        "",
        "![LLM Performance Comparison](llm_perf_comparison.svg)",
        "",
        "| Model (Batch=32, Ctx=2048) | GPUs (ENKI-1) | H100 Decode (tok/s/GPU) | B200 Decode (tok/s/GPU) | ENKI-1 Decode (tok/s/GPU) | vs H100 | vs B200 | ENKI-1 Prefill (tok/s/GPU) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for c in results["gpu_comparison"]:
        h100 = c["gpus"]["H100 SXM5"]
        b200 = c["gpus"]["B200 SXM"]
        enki1 = c["gpus"]["ENKI-1"]
        lines.append(
            f"| {c['model']} | {enki1['num_gpus']}× | {h100['decode_tok_s_per_gpu']:,.1f} | "
            f"{b200['decode_tok_s_per_gpu']:,.1f} | **{enki1['decode_tok_s_per_gpu']:,.1f}** | "
            f"**{c['speedup_decode_vs_h100']:.2f}×** | **{c['speedup_decode_vs_b200']:.2f}×** | "
            f"{enki1['prefill_tok_s_per_gpu']:,.1f} |"
        )

    lines.extend([
        "",
        "## 6. FlashAttention-3 & Transformer Block Analysis",
        "",
        "| Precision | Batch × SeqLen | AI (F/B) | Achieved (TFLOPS) | % Peak | Latency (ms) | Throughput (tok/s) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for fa in results["flash_attention"]["flash_attention_3_sweep"]:
        lines.append(
            f"| {fa['precision'].upper()} | {fa['batch_size']} × {fa['seq_len']:,} | "
            f"{fa['arithmetic_intensity_hbm']:,.1f} | {fa['achieved_tflops']:,.1f} | "
            f"{fa['pct_of_peak']:.1f}% | {fa['latency_ms']:.3f} | {fa['tokens_per_sec']:,.0f} |"
        )

    lines.extend([
        "",
        "### Llama-3 70B Full Transformer Block Breakdown (B=4, L=4096)",
        "",
        "| Precision | QKV (ms) | FlashAttn-3 (ms) | O-Proj (ms) | MLP Up+Down (ms) | Norms/Sync (ms) | Block Total (ms) | 80-Layer Throughput (tok/s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for blk in results["flash_attention"]["transformer_blocks"]:
        c = blk["components_ms"]
        lines.append(
            f"| {blk['precision'].upper()} | {c['qkv_proj']:.3f} | {c['flash_attention_3']:.3f} | "
            f"{c['o_proj']:.3f} | {c['mlp_gate_up'] + c['mlp_down']:.3f} | "
            f"{c['norms_rope_swiglu'] + c['d2d_sync']:.3f} | **{blk['total_block_latency_ms']:.3f}** | "
            f"**{blk['full_80_layer_tokens_per_sec']:,.1f}** |"
        )

    lines.extend([
        "",
        "## 7. Multi-Die D2D Traffic & HBM3e Utilization",
        "",
        "| Workload | HBM3e BW (GB/s) | HBM3e Util | D2D Bidir BW (GB/s) | D2D Util | D2D Power (W) | Eff. L2 Latency (ns) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in results["d2d_hbm_analysis"]:
        lines.append(
            f"| {row['workload']} | {row['hbm3e_achieved_gb_s']:,.1f} | {row['hbm3e_util_pct']:.1f}% | "
            f"{row['d2d_bidir_gb_s']:,.1f} | {row['d2d_util_pct']:.1f}% | "
            f"{row['d2d_dynamic_power_w']:.2f} | {row['effective_l2_latency_ns']:.2f} |"
        )

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def generate_all_reports(reports_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    model = Enki1ArchModel()

    errors = model.validate_config()
    if errors:
        raise RuntimeError(f"specs/enki1_config.yaml validation failed: {errors}")

    gemm_results = run_gemm_sweep(model)
    llm_results = run_llm_suite(model)
    gpu_comparison = compare_gpus_on_llms(model, batch_size=32)
    fa3_results = run_flash_attention_suite(model)
    d2d_hbm_results = run_d2d_hbm_analysis(model)

    full_results: Dict[str, Any] = {
        "architecture": model.summary_dict(),
        "gemm_sweep": gemm_results,
        "llm_suite": llm_results,
        "gpu_comparison": gpu_comparison,
        "flash_attention": fa3_results,
        "d2d_hbm_analysis": d2d_hbm_results,
    }

    # Write JSON & Markdown reports
    json_path = reports_dir / "benchmark_results.json"
    md_path = reports_dir / "summary_report.md"
    roofline_path = reports_dir / "roofline_plot.svg"
    floorplan_path = reports_dir / "die_floorplan.svg"
    comparison_path = reports_dir / "llm_perf_comparison.svg"

    json_path.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    generate_roofline_svg(model, gemm_results, llm_results, fa3_results, roofline_path)
    generate_die_floorplan_svg(model, floorplan_path)
    generate_llm_comparison_svg(gpu_comparison, comparison_path)
    generate_markdown_report(full_results, md_path)

    return full_results


if __name__ == "__main__":
    res = generate_all_reports()
    arch = res["architecture"]
    print(f"[OK] NAM / ENKI-1 reports generated in {REPORTS_DIR}")
    print(
        f"     FP4 Dense/Sparse: {arch['peak_tflops_boost']['fp4_dense']:,.2f} / "
        f"{arch['peak_tflops_boost']['fp4_sparse']:,.2f} TFLOPS | "
        f"HBM3e: {arch['bandwidths_gb_s']['hbm3e_total_gb_s']:,.0f} GB/s | "
        f"D2D: {arch['bandwidths_gb_s']['d2d_bidir_gb_s']:,.0f} GB/s"
    )
    print(f"     GEMMs: {len(res['gemm_sweep'])}, LLM runs: {len(res['llm_suite'])}, "
          f"FA3 runs: {len(res['flash_attention']['flash_attention_3_sweep'])}, "
          f"D2D/HBM profiles: {len(res['d2d_hbm_analysis'])}")
