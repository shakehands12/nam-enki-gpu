#!/usr/bin/env python3
"""
NAM Dual-Backend Execution Runtime (`backend="vm"` and `backend="rtl"`).

- `backend="vm"`: Executes compiled `.cunei` 64-bit programs on `EnkiVM` (`isa/vm.py`).
- `backend="rtl"`: Invokes the real Verilator + g++ compiled ENKI-1 SoC RTL binary
  (`verilator/build/enki1_rtl_sim`), loading `.cunei.hex` + input data over AXI4-Lite,
  clocking `rtl/top/enki1_soc_top.sv` until `HALT`, and returning hardware outputs,
  PMU counters, IDCODE, and the generated `.vcd` waveform path.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from isa.assembler import encode_reg
from isa.vm import EnkiVM, Matrix

from .compiler import CompiledKernel

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RTL_SIM = REPO_ROOT / "verilator" / "build" / "enki1_rtl_sim"


def _reg_to_dmem_index(reg_name: str) -> int:
    """Map CUNEI register/tile name to ENKI-1 SoC 256x32b DMEM slot index."""
    reg_id = encode_reg(reg_name)
    if 0x00 <= reg_id <= 0x1F:    # R0..R31 -> 0..31
        return reg_id
    if 0x40 <= reg_id <= 0x5F:    # S0..S31 -> 32..63
        return 32 + (reg_id - 0x40)
    if 0x60 <= reg_id <= 0x7F:    # T0..T31 -> 64..95
        return 64 + (reg_id - 0x60)
    if 0x80 <= reg_id <= 0x9F:    # Q0..Q31 -> 96..127
        return 96 + (reg_id - 0x80)
    if 0xA0 <= reg_id <= 0xBF:    # G0..G31 -> 160..191
        return 160 + (reg_id - 0xA0)
    raise ValueError(f"Register '{reg_name}' has no ENKI-1 SoC DMEM slot mapping")


@dataclass
class ExecutionResult:
    backend: str
    kernel_name: str
    output: Any
    cycles: int
    instructions_retired: int
    pmu: Dict[str, Any] = field(default_factory=dict)
    vcd_path: Optional[str] = None
    idcode: Optional[str] = None
    trace_text: str = ""
    raw_rtl_json: Optional[Dict[str, Any]] = None
    dmem_f32: List[float] = field(default_factory=list)
    qtile_hex: List[List[str]] = field(default_factory=list)


class Runtime:
    """Dual-backend NAM kernel execution runtime (VM or real Verilator RTL silicon)."""

    def __init__(
        self,
        backend: str = "vm",
        rtl_sim_bin: Optional[str | Path] = None,
    ) -> None:
        if backend not in ("vm", "rtl"):
            raise ValueError(f"Unsupported backend '{backend}'; expected 'vm' or 'rtl'")
        self.backend = backend
        self.rtl_sim_bin = Path(rtl_sim_bin) if rtl_sim_bin else DEFAULT_RTL_SIM

    def run(
        self,
        kernel: CompiledKernel,
        inputs: Dict[str, Any],
        *,
        vcd_path: Optional[str | Path] = None,
        max_cycles: int = 10000,
        vtile_f32: Optional[Dict[str, List[float]]] = None,
        qtile_u32: Optional[Dict[str, List[Any]]] = None,
    ) -> ExecutionResult:
        if self.backend == "vm":
            return self._run_vm(kernel, inputs)
        return self._run_rtl(
            kernel,
            inputs,
            vcd_path=vcd_path,
            max_cycles=max_cycles,
            vtile_f32=vtile_f32,
            qtile_u32=qtile_u32,
        )

    def run_cunei_rtl(
        self,
        words: List[int],
        *,
        dmem_f32: Optional[Dict[str, float]] = None,
        vtile_f32: Optional[Dict[str, List[float]]] = None,
        qtile_u32: Optional[Dict[str, List[Any]]] = None,
        vcd_path: Optional[str | Path] = None,
        max_cycles: int = 20000,
    ) -> Dict[str, Any]:
        """Execute an assembled 64-bit CUNEI v2.0 program directly on Verilator ENKI-1 RTL."""
        if not self.rtl_sim_bin.exists():
            raise FileNotFoundError(
                f"Verilator RTL binary not found at {self.rtl_sim_bin}. "
                "Build it with `bash verilator/build_verilator.sh`."
            )

        with tempfile.TemporaryDirectory(prefix="nam_cunei_rtl_") as tmpdir:
            tmp = Path(tmpdir)
            hex_path = tmp / "prog.cunei.hex"
            hex_path.write_text("\n".join(f"{w:016x}" for w in words) + "\n", encoding="utf-8")

            out_json_path = tmp / "rtl_result.json"
            payload: Dict[str, Any] = {}
            if dmem_f32:
                payload["dmem_f32"] = dmem_f32
            if vtile_f32:
                payload["vtile_f32"] = vtile_f32
            if qtile_u32:
                payload["qtile_u32"] = qtile_u32

            cmd = [
                str(self.rtl_sim_bin),
                "--hex", str(hex_path),
                "--out-json", str(out_json_path),
                "--max-cycles", str(max_cycles),
            ]
            if payload:
                data_in_path = tmp / "data_in.json"
                data_in_path.write_text(json.dumps(payload), encoding="utf-8")
                cmd.extend(["--data-in", str(data_in_path)])
            if vcd_path is not None:
                vcd_out = Path(vcd_path)
                vcd_out.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--vcd", str(vcd_out)])

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Verilator RTL sim failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            res = json.loads(out_json_path.read_text(encoding="utf-8"))
            if not res.get("halted", False) or res.get("illegal_instr", False):
                raise RuntimeError(f"ENKI-1 RTL did not halt cleanly: {res}")
            return res

    def _normalize_2d(self, data: Any) -> Matrix:
        if isinstance(data, (int, float)):
            return [[float(data)]]
        if not data:
            return [[0.0]]
        if isinstance(data[0], (int, float)):
            return [[float(x) for x in data]]
        return [[float(x) for x in row] for row in data]

    def _run_vm(self, kernel: CompiledKernel, inputs: Dict[str, Any]) -> ExecutionResult:
        vm = EnkiVM()
        is_scalar_input = False
        is_1d_input = False
        ref_shape = (1, 1)

        for param in kernel.params:
            if param not in inputs:
                raise KeyError(f"Missing input tensor '{param}' for kernel '{kernel.name}'")
            raw = inputs[param]
            if isinstance(raw, (int, float)):
                is_scalar_input = True
            elif raw and isinstance(raw[0], (int, float)):
                is_1d_input = True
            mat = self._normalize_2d(raw)
            ref_shape = (len(mat), len(mat[0]))
            t_rows, t_cols = kernel.param_tile_shapes.get(param, (len(mat), len(mat[0])))
            dbytes = kernel.param_dtype_bytes.get(param, 4)
            vm.bind_global(kernel.bindings[param], mat, t_rows, t_cols, name=param, dtype_bytes=dbytes)

        if kernel.output_param not in inputs:
            out_r, out_c = kernel.param_tile_shapes.get(kernel.output_param, ref_shape)
            out_mat = [[0.0 for _ in range(out_c)] for _ in range(out_r)]
            dbytes = kernel.param_dtype_bytes.get(kernel.output_param, 4)
            vm.bind_global(
                kernel.bindings[kernel.output_param],
                out_mat,
                out_r,
                out_c,
                name=kernel.output_param,
                dtype_bytes=dbytes,
            )

        stats = vm.run(kernel.machine_code)
        out_mat = vm.read_global(kernel.bindings[kernel.output_param])
        if is_scalar_input and len(out_mat) == 1 and len(out_mat[0]) == 1:
            out_val: Any = out_mat[0][0]
        elif is_1d_input and len(out_mat) == 1:
            out_val = out_mat[0]
        else:
            out_val = out_mat

        return ExecutionResult(
            backend="vm",
            kernel_name=kernel.name,
            output=out_val,
            cycles=stats.total_cycles,
            instructions_retired=stats.instructions_executed,
            pmu={
                "cycles": stats.total_cycles,
                "inst_retired": stats.instructions_executed,
                "total_flops": stats.total_flops,
                "tensor_flops": stats.tensor_flops,
                "simt_flops": stats.simt_flops,
                "hbm_bytes": stats.total_hbm_bytes,
                "stall_cycles": stats.stall_cycles,
            },
            trace_text=vm.format_trace(),
        )

    def _run_rtl(
        self,
        kernel: CompiledKernel,
        inputs: Dict[str, Any],
        *,
        vcd_path: Optional[str | Path] = None,
        max_cycles: int = 10000,
        vtile_f32: Optional[Dict[str, List[float]]] = None,
        qtile_u32: Optional[Dict[str, List[Any]]] = None,
    ) -> ExecutionResult:
        if not self.rtl_sim_bin.exists():
            raise FileNotFoundError(
                f"Verilator RTL binary not found at {self.rtl_sim_bin}. "
                "Build it with `bash verilator/build_verilator.sh`."
            )

        with tempfile.TemporaryDirectory(prefix="nam_rtl_") as tmpdir:
            tmp = Path(tmpdir)
            hex_path = tmp / f"{kernel.name}.cunei.hex"
            kernel.write_hex(hex_path)

            out_json_path = tmp / "rtl_result.json"
            vcd_out = Path(vcd_path) if vcd_path else (tmp / f"{kernel.name}.vcd")
            vcd_out.parent.mkdir(parents=True, exist_ok=True)

            # Map each input parameter to its ENKI-1 SoC DMEM G-slot (scalar FP32)
            data_in: Dict[str, Any] = {}
            is_scalar_input = False
            for param in kernel.params:
                if param not in inputs:
                    raise KeyError(f"Missing input '{param}' for kernel '{kernel.name}'")
                raw = inputs[param]
                if isinstance(raw, (int, float)):
                    is_scalar_input = True
                    val = float(raw)
                else:
                    mat = self._normalize_2d(raw)
                    val = float(mat[0][0])
                data_in[kernel.bindings[param]] = val

            if vtile_f32:
                data_in["vtile_f32"] = vtile_f32
            if qtile_u32:
                data_in["qtile_u32"] = qtile_u32

            data_in_path = tmp / "data_in.json"
            data_in_path.write_text(json.dumps(data_in, indent=2), encoding="utf-8")

            cmd = [
                str(self.rtl_sim_bin),
                "--hex", str(hex_path),
                "--data-in", str(data_in_path),
                "--vcd", str(vcd_out),
                "--out-json", str(out_json_path),
                "--max-cycles", str(max_cycles),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Verilator RTL sim failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            res = json.loads(out_json_path.read_text(encoding="utf-8"))
            if not res.get("halted", False) or res.get("illegal_instr", False):
                raise RuntimeError(f"ENKI-1 RTL did not halt cleanly: {res}")

            pmu = res.get("pmu", {})
            cycles = int(pmu.get("cycles", res.get("sim_cycles", 0)))
            inst_retired = int(pmu.get("inst_retired", 0))
            dmem_f32: List[float] = res.get("dmem_f32", [])
            qtile_hex: List[List[str]] = res.get("qtile_hex", [])
            out_reg = kernel.bindings[kernel.output_param]
            out_idx = _reg_to_dmem_index(out_reg)
            out_scalar = float(dmem_f32[out_idx]) if out_idx < len(dmem_f32) else float(res.get("last_result_f32", 0.0))
            output: Any = out_scalar if is_scalar_input else [out_scalar]

            return ExecutionResult(
                backend="rtl",
                kernel_name=kernel.name,
                output=output,
                cycles=cycles,
                instructions_retired=inst_retired,
                pmu=pmu,
                vcd_path=str(vcd_out),
                idcode=res.get("idcode"),
                raw_rtl_json=res,
                dmem_f32=dmem_f32,
                qtile_hex=qtile_hex,
            )
