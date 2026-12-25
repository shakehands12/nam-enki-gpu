#!/usr/bin/env python3
"""
Parse Yosys synthesis logs (stat + ltp) for ENKI-1 ASIC gate-level synthesis
and generate:
  - synth/out/synthesis_report.json
  - synth/out/synthesis_report.md
"""
import argparse
import datetime
import json
import pathlib
import re
import subprocess
import sys
from typing import Any, Dict, List


DFF_PATTERNS = ("$_DFF", "$_SDFF", "$_DFFE", "$_ADFF", "$_ALDFF", "$_DLATCH")


def get_yosys_version() -> str:
    try:
        out = subprocess.check_output(["yosys", "-V"], text=True, stderr=subprocess.STDOUT)
        return out.strip()
    except Exception:
        return "unknown"


def parse_single_log(module_name: str, log_path: pathlib.Path, netlist_path: pathlib.Path) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")

    # Find the final "=== <module_name> ===" (or "=== design hierarchy ===") statistics block
    # Use the last "Printing statistics." section
    stat_idx = text.rfind("Printing statistics.")
    stat_section = text[stat_idx:] if stat_idx != -1 else text

    # Restrict to the top module or overall design summary block
    # For hierarchical designs, Yosys prints each submodule then "=== design hierarchy ==="
    # or for flat/single modules, "=== <module_name> ==="
    if "=== design hierarchy ===" in stat_section:
        block = stat_section.split("=== design hierarchy ===")[-1]
    else:
        hdr = f"=== {module_name} ==="
        if hdr in stat_section:
            block = stat_section.split(hdr)[-1]
        else:
            block = stat_section
    # Cut off at next pass ("Executing LTP pass" or "Executing Verilog backend")
    block = re.split(r"\n\d+\.\s+Executing\s+", block)[0]

    def extract_int(pattern: str) -> int:
        m = re.search(pattern, block)
        return int(m.group(1)) if m else 0

    wires = extract_int(r"Number of wires:\s+(\d+)")
    wire_bits = extract_int(r"Number of wire bits:\s+(\d+)")
    ports = extract_int(r"Number of ports:\s+(\d+)")
    port_bits = extract_int(r"Number of port bits:\s+(\d+)")
    total_cells = extract_int(r"Number of cells:\s+(\d+)")

    # Parse cell breakdown lines right after "Number of cells:"
    cell_breakdown: Dict[str, int] = {}
    cells_match = re.search(r"Number of cells:\s+\d+\n((?:\s+\S+\s+\d+\n?)*)", block)
    if cells_match:
        for line in cells_match.group(1).splitlines():
            m = re.match(r"^\s+(\S+)\s+(\d+)\s*$", line)
            if m:
                cell_breakdown[m.group(1)] = int(m.group(2))

    # Categorize cells
    dff_count = 0
    nand_count = 0
    nor_count = 0
    xor_count = 0
    mux_count = 0
    not_count = 0
    other_count = 0

    for ctype, cnt in cell_breakdown.items():
        if any(ctype.startswith(p) for p in DFF_PATTERNS):
            dff_count += cnt
        elif ctype == "$_NAND_":
            nand_count += cnt
        elif ctype == "$_NOR_":
            nor_count += cnt
        elif ctype in ("$_XOR_", "$_XNOR_"):
            xor_count += cnt
        elif ctype in ("$_MUX_", "$_NMUX_"):
            mux_count += cnt
        elif ctype == "$_NOT_":
            not_count += cnt
        else:
            other_count += cnt

    comb_cells = total_cells - dff_count

    # Parse Longest Topological Path (ltp) — prefer the exact top module match
    ltp_length = 0
    ltp_start = ""
    ltp_end = ""
    m_ltp = re.search(
        rf"Longest topological path in {re.escape(module_name)} \(length=(\d+)\):(.*?)(?:\n\n|\n\d+\.\s+Executing)",
        text,
        re.S,
    )
    if not m_ltp:
        m_ltp = re.search(
            r"Longest topological path in [^\(]+\(length=(\d+)\):(.*?)(?:\n\n|\n\d+\.\s+Executing)",
            text,
            re.S,
        )
    if m_ltp:
        ltp_length = int(m_ltp.group(1))
        path_lines = [ln.strip() for ln in m_ltp.group(2).splitlines() if ln.strip()]
        if path_lines:
            ltp_start = re.sub(r"^\d+:\s*", "", path_lines[0]).split(" (via")[0].strip()
            ltp_end = re.sub(r"^\d+:\s*", "", path_lines[-1]).split(" (via")[0].strip()

    netlist_exists = netlist_path.exists()
    netlist_bytes = netlist_path.stat().st_size if netlist_exists else 0
    try:
        rel_netlist = netlist_path.resolve().relative_to(pathlib.Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_netlist = netlist_path.as_posix()

    return {
        "module": module_name,
        "wires": wires,
        "wire_bits": wire_bits,
        "ports": ports,
        "port_bits": port_bits,
        "total_cells": total_cells,
        "comb_cells": comb_cells,
        "dff_count": dff_count,
        "nand_count": nand_count,
        "nor_count": nor_count,
        "xor_count": xor_count,
        "mux_count": mux_count,
        "not_count": not_count,
        "other_cells": other_count,
        "ltp": ltp_length,
        "ltp_start": ltp_start,
        "ltp_end": ltp_end,
        "cell_breakdown": cell_breakdown,
        "netlist_path": rel_netlist,
        "netlist_bytes": netlist_bytes,
    }


def write_markdown(report: Dict[str, Any], md_path: pathlib.Path) -> None:
    lines: List[str] = [
        "# ENKI-1 ASIC Gate-Level Synthesis Report (Yosys)",
        "",
        f"- **Tool**: `{report['yosys_version']}`",
        f"- **Gate Library**: `NAND, NOR, XOR, MUX, NOT + DFF` (`abc -g NAND,NOR,XOR,MUX`)",
        f"- **Generated (UTC)**: `{report['generated_utc']}`",
        f"- **Post-Synthesis Gate-Level Sim (`cunei_decoder_gates.v`)**: `{'PASS' if report['gl_sim_passed'] else 'PENDING/FAIL'}`",
        f"- **Post-Synthesis Gate-Level Sim (`fwht_h32_unit_gates.v`)**: `{'PASS' if report.get('fwht_gl_sim_passed') else 'PENDING/FAIL'}`",
        f"- **Yosys SAT Formal Equivalence (`cunei_decoder` RTL === Gates)**: `{'PROVEN' if report.get('formal_equiv_passed') else 'PENDING/FAIL'}`",
        "",
        "## Summary",
        "",
        f"- **Modules Synthesized**: {report['summary']['module_count']}",
        f"- **Total Standard Cells (submodules)**: {report['summary']['total_cells']:,}",
        f"- **Total Flip-Flops (DFFs)**: {report['summary']['total_dffs']:,}",
        f"- **Total Combinational Gates**: {report['summary']['total_comb_cells']:,}",
        f"- **Max Longest Topological Path (LTP)**: {report['summary']['max_ltp']} logic levels (`all_ltp_under_100={report['summary']['all_ltp_under_100']}`)",
        "",
    ]
    tc = report.get("timing_closure")
    if tc:
        lines.extend([
            "## Full-SoC Timing Closure Progression (Phase 5 -> Phase 6 -> Phase 7)",
            "",
            "| Module | Phase 5 LTP | Phase 6 LTP | Phase 7 LTP | Total Speedup | Phase 5 Cells | Phase 7 Cells | Phase 7 DFFs |",
            "|--------|------------:|------------:|------------:|--------------:|--------------:|--------------:|-------------:|",
        ])
        for row in tc["modules"]:
            lines.append(
                f"| `{row['module']}` | {row['ltp_phase5']} | {row['ltp_phase6']} | **{row['ltp_after']}** | "
                f"**{row['ltp_reduction_x']:.2f}×** | {row['cells_before']:,} | {row['cells_after']:,} | "
                f"{row['dffs_after']:,} |"
            )
        lines.append("")
    lines.extend([
        "## Per-Module Breakdown",
        "",
        "| Module | Total Cells | DFFs | NAND | NOR | XOR | MUX | NOT | LTP (levels) | Netlist Size |",
        "|--------|------------:|-----:|-----:|----:|----:|----:|----:|-------------:|-------------:|",
    ])
    for m in report["modules"]:
        lines.append(
            f"| `{m['module']}` | {m['total_cells']:,} | {m['dff_count']:,} | "
            f"{m['nand_count']:,} | {m['nor_count']:,} | {m['xor_count']:,} | "
            f"{m['mux_count']:,} | {m['not_count']:,} | {m['ltp']} | {m['netlist_bytes']:,} B |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse Yosys synthesis stats into JSON and Markdown")
    parser.add_argument("--logs-dir", default="synth/out/logs")
    parser.add_argument("--netlists-dir", default="synth/out/netlists")
    parser.add_argument("--out-json", default="synth/out/synthesis_report.json")
    parser.add_argument("--out-md", default="synth/out/synthesis_report.md")
    parser.add_argument("--gl-sim-passed", action="store_true")
    parser.add_argument("--fwht-gl-sim-passed", action="store_true")
    parser.add_argument("--formal-equiv-passed", action="store_true")
    parser.add_argument("--modules", nargs="+", required=True)
    args = parser.parse_args()

    logs_dir = pathlib.Path(args.logs_dir)
    netlists_dir = pathlib.Path(args.netlists_dir)

    modules_data: List[Dict[str, Any]] = []
    for mod in args.modules:
        log_path = logs_dir / f"{mod}.log"
        netlist_path = netlists_dir / f"{mod}_gates.v"
        if not log_path.exists():
            print(f"[WARN] Missing log for {mod}: {log_path}", file=sys.stderr)
            continue
        modules_data.append(parse_single_log(mod, log_path, netlist_path))

    # Avoid double-counting enki1_soc_top in submodule sum if present, report both
    submods = [m for m in modules_data if m["module"] != "enki1_soc_top"]
    soc_mod = next((m for m in modules_data if m["module"] == "enki1_soc_top"), None)

    agg_src = modules_data if not submods else submods
    summary = {
        "module_count": len(modules_data),
        "total_cells": sum(m["total_cells"] for m in agg_src),
        "total_comb_cells": sum(m["comb_cells"] for m in agg_src),
        "total_dffs": sum(m["dff_count"] for m in agg_src),
        "total_nand": sum(m["nand_count"] for m in agg_src),
        "total_nor": sum(m["nor_count"] for m in agg_src),
        "total_xor": sum(m["xor_count"] for m in agg_src),
        "total_mux": sum(m["mux_count"] for m in agg_src),
        "total_not": sum(m["not_count"] for m in agg_src),
        "max_ltp": max((m["ltp"] for m in modules_data), default=0),
        "all_ltp_under_100": all(m["ltp"] < 100 for m in modules_data) and bool(modules_data),
        "soc_top_cells": soc_mod["total_cells"] if soc_mod else 0,
        "soc_top_dffs": soc_mod["dff_count"] if soc_mod else 0,
        "soc_top_ltp": soc_mod["ltp"] if soc_mod else 0,
    }

    # Phase 5 -> Phase 6 -> Phase 7 Full-SoC Timing Closure progression baseline
    tc_baseline = {
        "mx_tensor_core":   {"ltp_p5": 784, "ltp_p6": 69,  "cells_p5": 332227, "dffs_p5": 1409},
        "ocp_mx_quantizer": {"ltp_p5": 308, "ltp_p6": 308, "cells_p5": 106367, "dffs_p5": 4367},
        "hbm_controller":   {"ltp_p5": 275, "ltp_p6": 275, "cells_p5": 55193,  "dffs_p5": 10500},
        "fp32_fma_pipe":    {"ltp_p5": 139, "ltp_p6": 139, "cells_p5": 8042,   "dffs_p5": 221},
        "enki1_soc_top":    {"ltp_p5": 784, "ltp_p6": 308, "cells_p5": 943648, "dffs_p5": 40551},
    }
    mod_by_name = {m["module"]: m for m in modules_data}
    tc_rows = []
    for mname, base in tc_baseline.items():
        cur = mod_by_name.get(mname)
        if not cur:
            continue
        ltp_after = cur["ltp"]
        speedup = (base["ltp_p5"] / ltp_after) if ltp_after > 0 else 0.0
        tc_rows.append({
            "module": mname,
            "ltp_before": base["ltp_p5"],
            "ltp_phase5": base["ltp_p5"],
            "ltp_phase6": base["ltp_p6"],
            "ltp_after": ltp_after,
            "ltp_reduction_x": round(speedup, 2),
            "cells_before": base["cells_p5"],
            "cells_after": cur["total_cells"],
            "dffs_before": base["dffs_p5"],
            "dffs_after": cur["dff_count"],
        })

    report = {
        "project": "ENKI-1 / NAM GPU",
        "yosys_version": get_yosys_version(),
        "gate_library": ["NAND", "NOR", "XOR", "MUX", "NOT", "DFF"],
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gl_sim_passed": bool(args.gl_sim_passed),
        "fwht_gl_sim_passed": bool(args.fwht_gl_sim_passed),
        "formal_equiv_passed": bool(args.formal_equiv_passed),
        "summary": summary,
        "timing_closure": {
            "baseline_phase": "Phase 5 (Unpipelined FP32 Reduction Tree)",
            "intermediate_phase": "Phase 6 (Pipelined mx_tensor_core)",
            "current_phase": "Phase 7 (Full-SoC Timing Closure < 100 LTP)",
            "modules": tc_rows,
        },
        "modules": modules_data,
    }

    out_json = pathlib.Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, pathlib.Path(args.out_md))

    print(f"[parse_yosys_stats] Wrote {out_json} and {args.out_md} ({len(modules_data)} modules, {summary['total_cells']:,} cells, {summary['total_dffs']:,} DFFs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
