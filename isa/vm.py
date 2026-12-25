#!/usr/bin/env python3
"""
ENKI-1 (NAM Compute Platform) Cycle-Accurate Mini-GPU Execution Engine (CUNEI VM).

Implements:
- SM register namespaces: SIMT RF (R0..R63), SMEM tiles (S0..S31),
  TMEM accumulator tiles (T0..T31), OCP MXFP4 quantized tiles (Q0..Q31),
  and Global HBM tensor descriptors (G0..G31).
- OCP MXFP4 (E2M1 + E8M0 shared block scale per 32 elements) quantization
  and dequantization matching rtl/pkg/enki_pkg.sv.
- 5th-Gen Tensor Core MMA.MXFP4 and MMA.BF16 with FP32 accumulation.
- SIMT FP32 vector ops (VADD.F32, VMUL.F32), SM SFU SOFTMAX.ROW,
  EnkiBridge-10T D2D.SEND, async TMA.LOAD/STORE, and BAR.SYNC.
- Cycle-accurate latency, FLOPs, memory bytes, and utilization tracking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from .assembler import (
    FLAG_ASYNC,
    FLAG_HADAMARD,
    FLAG_HALF_SCALE,
    FLAG_IMM,
    FLAG_SPARSE,
    FLAG_TRANS_B,
    FLAG_ZERO_ACC,
    bf16_to_float,
    decode_instruction,
    decode_reg,
    disassemble_word,
    float_to_bf16,
)

Matrix = List[List[float]]

# ---------------------------------------------------------------------------
# OCP MXFP4 (E2M1, bias=1) Exact Lookup Table (matches enki_pkg::fp4_e2m1_to_fp32)
# 4-bit code: {sign[3], exp[2:1], mant[0]}
# ---------------------------------------------------------------------------
FP4_E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def fp4_e2m1_decode(code: int) -> float:
    """Decode 4-bit OCP FP4 E2M1 code to float (bit-exact with enki_pkg.sv)."""
    return FP4_E2M1_LUT[code & 0xF]


def silu_pwl(x: float) -> float:
    """Piecewise-linear hardware SiLU: x * clamp(0.5 + 0.25*x, 0.0, 1.0)."""
    s = 0.5 + 0.25 * x
    if s <= 0.0:
        return 0.0
    if s >= 1.0:
        return x
    return x * s


def fp4_e2m1_encode(val: float) -> int:
    """Quantize a scaled float into 4-bit OCP FP4 E2M1 (round-to-nearest-even)."""
    sign = 1 if math.copysign(1.0, val) < 0.0 else 0
    aval = abs(val)
    if aval <= 0.25:
        mag_code = 0  # 0.0 (tie 0.25 rounds to even 0.0)
    elif aval < 0.75:
        mag_code = 1  # 0.5
    elif aval <= 1.25:
        mag_code = 2  # 1.0 (tie 0.75 and 1.25 round to even 1.0)
    elif aval < 1.75:
        mag_code = 3  # 1.5
    elif aval <= 2.5:
        mag_code = 4  # 2.0 (tie 1.75 and 2.5 round to even 2.0)
    elif aval < 3.5:
        mag_code = 5  # 3.0
    elif aval <= 5.0:
        mag_code = 6  # 4.0 (tie 3.5 and 5.0 round to even 4.0)
    else:
        mag_code = 7  # 6.0 (saturate)
    return (sign << 3) | mag_code


@dataclass
class MXFP4Tile:
    """OCP MXFP4 quantized 2D tile: 4-bit E2M1 codes + E8M0 shared scales per block."""
    rows: int
    cols: int
    block_size: int
    codes: List[List[int]]        # shape: [rows][cols], each 0..15
    scales_e8m0: List[List[int]]  # shape: [rows][ceil(cols / block_size)], each 0..254
    hadamard: bool = False
    half_scale_wins: int = 0


def fwht_h32(vec: List[float]) -> List[float]:
    """Multiplier-free 32-lane 5-stage Walsh-Hadamard transform (normalized by 1/sqrt(32))."""
    n = len(vec)
    if n != 32:
        raise ValueError(f"fwht_h32 requires length 32, got {n}")
    x = list(vec)
    step = 1
    while step < 32:
        for i in range(0, 32, step * 2):
            for j in range(step):
                a = x[i + j]
                b = x[i + j + step]
                x[i + j] = a + b
                x[i + j + step] = a - b
        step *= 2
    inv_sqrt32 = 1.0 / math.sqrt(32.0)
    return [v * inv_sqrt32 for v in x]


def quantize_mxfp4_tile(
    matrix: Matrix,
    block_size: int = 32,
    *,
    hadamard: bool = False,
    half_scale: bool = False,
) -> MXFP4Tile:
    """
    Quantize a 2D FP32 tile into OCP MXFP4 (E2M1 + E8M0 shared scale per block).
    - hadamard=True (TE.QUANT.HAD, flags[4]): applies H32 butterfly per 32-element block.
    - half_scale=True (TE.QUANT.HAD.HS, flags[5]): evaluates E8M0 scale vs scale/2 and
      picks whichever yields lower block MSE.
    """
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    num_blocks = (cols + block_size - 1) // block_size
    codes: List[List[int]] = []
    scales: List[List[int]] = []
    hs_wins = 0

    for r in range(rows):
        row_codes: List[int] = []
        row_scales: List[int] = []
        for b in range(num_blocks):
            c0 = b * block_size
            c1 = min(cols, c0 + block_size)
            chunk = list(matrix[r][c0:c1])
            orig_len = len(chunk)
            if hadamard and orig_len == 32:
                chunk = fwht_h32(chunk)
            amax = max((abs(x) for x in chunk), default=0.0)
            if amax == 0.0:
                e8m0 = 127
                chosen_codes = [0] * orig_len
            else:
                exp = math.ceil(math.log2(amax / 6.0))
                e8m0_full = max(0, min(254, exp + 127))
                inv_full = math.ldexp(1.0, -(e8m0_full - 127))
                scale_full = math.ldexp(1.0, e8m0_full - 127)
                codes_full = [fp4_e2m1_encode(x * inv_full) for x in chunk]

                if half_scale and e8m0_full > 0:
                    e8m0_half = e8m0_full - 1
                    inv_half = math.ldexp(1.0, -(e8m0_half - 127))
                    scale_half = math.ldexp(1.0, e8m0_half - 127)
                    codes_half = [fp4_e2m1_encode(x * inv_half) for x in chunk]
                    mse_full = sum((x - fp4_e2m1_decode(c) * scale_full) ** 2 for x, c in zip(chunk, codes_full))
                    mse_half = sum((x - fp4_e2m1_decode(c) * scale_half) ** 2 for x, c in zip(chunk, codes_half))
                    if mse_half < mse_full:
                        e8m0 = e8m0_half
                        chosen_codes = codes_half
                        hs_wins += 1
                    else:
                        e8m0 = e8m0_full
                        chosen_codes = codes_full
                else:
                    e8m0 = e8m0_full
                    chosen_codes = codes_full

            row_scales.append(e8m0)
            row_codes.extend(chosen_codes)
        codes.append(row_codes)
        scales.append(row_scales)

    return MXFP4Tile(
        rows=rows,
        cols=cols,
        block_size=block_size,
        codes=codes,
        scales_e8m0=scales,
        hadamard=hadamard,
        half_scale_wins=hs_wins,
    )


def dequantize_mxfp4_tile(qtile: MXFP4Tile, *, inverse_hadamard: bool = False) -> Matrix:
    """Dequantize an OCP MXFP4 tile back to FP32 values (optionally applying inverse H32)."""
    out: Matrix = []
    bs = qtile.block_size
    for r in range(qtile.rows):
        row_out: List[float] = []
        for c in range(qtile.cols):
            e8m0 = qtile.scales_e8m0[r][c // bs]
            scale = math.ldexp(1.0, e8m0 - 127)
            row_out.append(fp4_e2m1_decode(qtile.codes[r][c]) * scale)
        if inverse_hadamard and qtile.hadamard and bs == 32:
            unrot: List[float] = []
            for b in range(0, qtile.cols, 32):
                blk = row_out[b:b + 32]
                unrot.extend(fwht_h32(blk) if len(blk) == 32 else blk)
            row_out = unrot
        out.append(row_out)
    return out


# ---------------------------------------------------------------------------
# Hardware Parameters (loaded from specs/enki1_config.yaml)
# ---------------------------------------------------------------------------
@dataclass
class HardwareParams:
    boost_clock_ghz: float = 1.92
    sm_fp4_ops_per_cycle: int = 32768
    sm_bf16_ops_per_cycle: int = 8192
    sm_fp32_ops_per_cycle: int = 256
    sm_sfu_per_sm: int = 16
    sm_smem_bw_bytes_per_cycle: int = 128
    hbm_bw_gb_s: float = 8192.0
    total_active_sms: int = 160
    d2d_latency_ns: float = 14.5
    d2d_unidir_bw_gb_s: float = 5000.0
    mx_block_size: int = 32

    @classmethod
    def from_config(cls, config_path: Optional[Path] = None) -> "HardwareParams":
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "specs" / "enki1_config.yaml"
        if yaml is None or not config_path.exists():
            return cls()
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return cls(
            boost_clock_ghz=float(cfg["clocks"]["boost_clock_ghz"]),
            sm_fp4_ops_per_cycle=int(cfg["tensor_core"]["ops_per_cycle_per_sm"]["fp4_dense"]),
            sm_bf16_ops_per_cycle=int(cfg["tensor_core"]["ops_per_cycle_per_sm"]["bf16_dense"]),
            sm_fp32_ops_per_cycle=int(cfg["tensor_core"]["ops_per_cycle_per_sm"]["fp32_simt"]),
            sm_sfu_per_sm=int(cfg["compute"]["sfu_per_sm"]),
            sm_smem_bw_bytes_per_cycle=int(cfg["memory"]["l1_shared_mem"]["unidirectional_bw_bytes_per_cycle_per_sm"]),
            hbm_bw_gb_s=float(cfg["memory"]["hbm3e"]["total_bandwidth_gb_s"]),
            total_active_sms=int(cfg["compute"]["total_active_sms"]),
            d2d_latency_ns=float(cfg["interconnect"]["d2d_bridge"]["latency_ns"]),
            d2d_unidir_bw_gb_s=float(cfg["interconnect"]["d2d_bridge"]["unidirectional_bw_gb_s"]),
            mx_block_size=int(cfg["tensor_core"]["mx_block_size"]),
        )


# ---------------------------------------------------------------------------
# Tensor Descriptor & Telemetry Records
# ---------------------------------------------------------------------------
@dataclass
class TensorDescriptor:
    """Global HBM tensor descriptor bound to a G0..G31 slot."""
    name: str
    data: Matrix
    tile_rows: int
    tile_cols: int
    dtype_bytes: int = 2  # default BF16 (2B); FP32=4B

    @property
    def rows(self) -> int:
        return len(self.data)

    @property
    def cols(self) -> int:
        return len(self.data[0]) if self.data else 0


@dataclass
class TraceEntry:
    pc: int
    cycle_start: int
    cycle_end: int
    latency: int
    unit: str
    mnemonic: str
    disasm: str
    flops: int = 0
    hbm_bytes: int = 0
    smem_bytes: int = 0
    d2d_bytes: int = 0
    async_complete_cycle: Optional[int] = None


@dataclass
class VMStats:
    instructions_executed: int = 0
    total_cycles: int = 0
    total_flops: int = 0
    tensor_flops: int = 0
    simt_flops: int = 0
    hbm_bytes_read: int = 0
    hbm_bytes_written: int = 0
    smem_bytes: int = 0
    d2d_bytes: int = 0
    barriers_hit: int = 0
    branches_taken: int = 0
    stall_cycles: int = 0
    clock_ghz: float = 1.92
    sm_peak_fp4_ops_per_cycle: int = 32768
    sm_peak_bf16_ops_per_cycle: int = 8192

    @property
    def total_hbm_bytes(self) -> int:
        return self.hbm_bytes_read + self.hbm_bytes_written

    @property
    def elapsed_ns(self) -> float:
        return self.total_cycles / self.clock_ghz if self.clock_ghz > 0 else 0.0

    @property
    def achieved_sm_gflops(self) -> float:
        if self.elapsed_ns <= 0:
            return 0.0
        return self.total_flops / self.elapsed_ns

    @property
    def arithmetic_intensity(self) -> float:
        if self.total_hbm_bytes <= 0:
            return 0.0
        return self.total_flops / self.total_hbm_bytes


# ---------------------------------------------------------------------------
# Cycle-Accurate ENKI-1 Mini-GPU VM
# ---------------------------------------------------------------------------
class EnkiVM:
    """Single-SM cycle-accurate execution engine for 64-bit CUNEI programs on ENKI-1."""

    def __init__(self, hw: Optional[HardwareParams] = None) -> None:
        self.hw = hw or HardwareParams.from_config()
        self.reset()

    def reset(self) -> None:
        self.pc: int = 0
        self.cycle: int = 0
        self.halted: bool = False
        self.tiles: Dict[int, Matrix] = {}
        self.qtiles: Dict[int, MXFP4Tile] = {}
        self.int_regs: Dict[int, int] = {}
        self.global_mem: Dict[int, TensorDescriptor] = {}
        self.remote_die_mem: Dict[int, Dict[int, Matrix]] = {0: {}, 1: {}}
        self.pending_async: List[Tuple[int, str]] = []
        self.trace: List[TraceEntry] = []
        self.stats = VMStats(
            clock_ghz=self.hw.boost_clock_ghz,
            sm_peak_fp4_ops_per_cycle=self.hw.sm_fp4_ops_per_cycle,
            sm_peak_bf16_ops_per_cycle=self.hw.sm_bf16_ops_per_cycle,
        )

    def bind_global(
        self,
        reg_name: str,
        data: Matrix,
        tile_rows: int,
        tile_cols: int,
        name: str = "",
        dtype_bytes: int = 2,
    ) -> None:
        """Bind a 2D matrix to a Global HBM descriptor (G0..G31)."""
        from .assembler import encode_reg
        reg_id = encode_reg(reg_name)
        if not (0xA0 <= reg_id <= 0xBF):
            raise ValueError(f"Global tensor must bind to G0..G31, got {reg_name}")
        copied = [[float(v) for v in row] for row in data]
        self.global_mem[reg_id] = TensorDescriptor(
            name=name or reg_name,
            data=copied,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            dtype_bytes=dtype_bytes,
        )

    def read_global(self, reg_name: str) -> Matrix:
        from .assembler import encode_reg
        reg_id = encode_reg(reg_name)
        return self.global_mem[reg_id].data

    def _get_tile(self, reg_id: int) -> Matrix:
        if reg_id in self.tiles:
            return self.tiles[reg_id]
        if reg_id in self.qtiles:
            return dequantize_mxfp4_tile(self.qtiles[reg_id])
        raise RuntimeError(f"Uninitialized tile/register operand: {decode_reg(reg_id)}")

    def _hbm_transfer_cycles(self, num_bytes: int) -> int:
        per_sm_bw_gb_s = self.hw.hbm_bw_gb_s / max(1, self.hw.total_active_sms)
        bytes_per_cycle = max(1.0, per_sm_bw_gb_s / self.hw.boost_clock_ghz)
        base_latency = 18
        return base_latency + math.ceil(num_bytes / bytes_per_cycle)

    def _d2d_transfer_cycles(self, num_bytes: int) -> int:
        base_cycles = math.ceil(self.hw.d2d_latency_ns * self.hw.boost_clock_ghz)
        bytes_per_cycle = self.hw.d2d_unidir_bw_gb_s / self.hw.boost_clock_ghz
        return base_cycles + max(1, math.ceil(num_bytes / bytes_per_cycle))

    def step(self, word: int) -> TraceEntry:
        """Execute a single 64-bit CUNEI instruction word and advance cycle count."""
        d = decode_instruction(word)
        if not d.is_valid:
            raise RuntimeError(f"Illegal CUNEI instruction at PC={self.pc}: 0x{word:016X}")

        disasm = disassemble_word(word)
        c_start = self.cycle
        flops = 0
        hbm_bytes = 0
        smem_bytes = 0
        d2d_bytes = 0
        async_done: Optional[int] = None
        unit = "CTRL"
        lat = 1

        mnem = d.mnemonic
        if mnem == "NOP":
            unit = "CTRL"
            lat = 1

        elif mnem == "HALT":
            unit = "CTRL"
            if self.pending_async:
                max_done = max(c for c, _ in self.pending_async)
                if max_done > self.cycle:
                    stall = max_done - self.cycle
                    self.stats.stall_cycles += stall
                    lat = stall + 1
                self.pending_async.clear()
            else:
                lat = 1
            self.halted = True

        elif mnem == "BAR.SYNC":
            unit = "BAR"
            self.stats.barriers_hit += 1
            if self.pending_async:
                max_done = max(c for c, _ in self.pending_async)
                stall = max(0, max_done - self.cycle)
                self.stats.stall_cycles += stall
                lat = stall + 2
                self.pending_async.clear()
            else:
                lat = 2

        elif mnem == "TMA.LOAD":
            unit = "TMA"
            if d.src1 not in self.global_mem:
                raise RuntimeError(f"TMA.LOAD: unbound global descriptor {decode_reg(d.src1)}")
            desc = self.global_mem[d.src1]
            t_row = (d.imm24 >> 12) & 0xFFF
            t_col = d.imm24 & 0xFFF
            r0 = t_row * desc.tile_rows
            c0 = t_col * desc.tile_cols
            tile: Matrix = []
            for r in range(desc.tile_rows):
                row_vals: List[float] = []
                for c in range(desc.tile_cols):
                    rr, cc = r0 + r, c0 + c
                    if 0 <= rr < desc.rows and 0 <= cc < desc.cols:
                        row_vals.append(desc.data[rr][cc])
                    else:
                        row_vals.append(0.0)
                tile.append(row_vals)
            self.tiles[d.dst] = tile
            num_elems = desc.tile_rows * desc.tile_cols
            hbm_bytes = num_elems * desc.dtype_bytes
            smem_bytes = num_elems * 4
            self.stats.hbm_bytes_read += hbm_bytes
            self.stats.smem_bytes += smem_bytes
            xfer_lat = self._hbm_transfer_cycles(hbm_bytes)
            if d.flags & FLAG_ASYNC:
                lat = 2
                async_done = c_start + xfer_lat
                self.pending_async.append((async_done, "TMA.LOAD"))
            else:
                lat = xfer_lat

        elif mnem == "TMA.STORE":
            unit = "TMA"
            if d.dst not in self.global_mem:
                raise RuntimeError(f"TMA.STORE: unbound global descriptor {decode_reg(d.dst)}")
            desc = self.global_mem[d.dst]
            tile = self._get_tile(d.src1)
            t_row = (d.imm24 >> 12) & 0xFFF
            t_col = d.imm24 & 0xFFF
            r0 = t_row * desc.tile_rows
            c0 = t_col * desc.tile_cols
            for r in range(min(desc.tile_rows, len(tile))):
                for c in range(min(desc.tile_cols, len(tile[0]))):
                    rr, cc = r0 + r, c0 + c
                    if 0 <= rr < desc.rows and 0 <= cc < desc.cols:
                        desc.data[rr][cc] = tile[r][c]
            num_elems = desc.tile_rows * desc.tile_cols
            hbm_bytes = num_elems * desc.dtype_bytes
            smem_bytes = num_elems * 4
            self.stats.hbm_bytes_written += hbm_bytes
            self.stats.smem_bytes += smem_bytes
            xfer_lat = self._hbm_transfer_cycles(hbm_bytes)
            if d.flags & FLAG_ASYNC:
                lat = 2
                async_done = c_start + xfer_lat
                self.pending_async.append((async_done, "TMA.STORE"))
            else:
                lat = xfer_lat

        elif mnem == "TE.QUANT":
            unit = "TE.v2"
            src_tile = self._get_tile(d.src1)
            block_size = d.imm24 & 0xFF
            if block_size == 0:
                block_size = self.hw.mx_block_size
            use_had = bool(d.flags & FLAG_HADAMARD)
            use_hs = bool(d.flags & FLAG_HALF_SCALE)
            qtile = quantize_mxfp4_tile(
                src_tile,
                block_size=block_size,
                hadamard=use_had,
                half_scale=use_hs,
            )
            self.qtiles[d.dst] = qtile
            num_elems = qtile.rows * qtile.cols
            smem_bytes = num_elems * 4 + (num_elems // 2)
            self.stats.smem_bytes += smem_bytes
            extra_stages = (2 if use_had else 0) + (1 if use_hs else 0)
            lat = 4 + extra_stages + max(1, math.ceil(num_elems / 128))

        elif mnem in ("MMA.MXFP4", "MMA.BF16"):
            unit = "TC.5G"
            if mnem == "MMA.MXFP4":
                if d.src1 in self.qtiles:
                    mat_a = dequantize_mxfp4_tile(self.qtiles[d.src1])
                else:
                    mat_a = dequantize_mxfp4_tile(
                        quantize_mxfp4_tile(self._get_tile(d.src1), self.hw.mx_block_size)
                    )
                if d.src2 in self.qtiles:
                    mat_b = dequantize_mxfp4_tile(self.qtiles[d.src2])
                else:
                    mat_b = dequantize_mxfp4_tile(
                        quantize_mxfp4_tile(self._get_tile(d.src2), self.hw.mx_block_size)
                    )
                ops_per_cycle = self.hw.sm_fp4_ops_per_cycle
            else:
                raw_a = self._get_tile(d.src1)
                raw_b = self._get_tile(d.src2)
                mat_a = [[bf16_to_float(float_to_bf16(v)) for v in row] for row in raw_a]
                mat_b = [[bf16_to_float(float_to_bf16(v)) for v in row] for row in raw_b]
                ops_per_cycle = self.hw.sm_bf16_ops_per_cycle

            if d.flags & FLAG_TRANS_B:
                b_rows, b_cols = len(mat_b), len(mat_b[0])
                mat_b = [[mat_b[r][c] for r in range(b_rows)] for c in range(b_cols)]

            m_dim = len(mat_a)
            k_dim = len(mat_a[0])
            if len(mat_b) != k_dim:
                raise RuntimeError(
                    f"{mnem} dimension mismatch: A is {m_dim}x{k_dim}, B is {len(mat_b)}x{len(mat_b[0])}"
                )
            n_dim = len(mat_b[0])

            if (d.flags & FLAG_ZERO_ACC) or (d.dst not in self.tiles):
                acc = [[0.0] * n_dim for _ in range(m_dim)]
            else:
                prev = self.tiles[d.dst]
                acc = [[prev[r][c] for c in range(n_dim)] for r in range(m_dim)]

            for r in range(m_dim):
                row_a = mat_a[r]
                acc_r = acc[r]
                for k in range(k_dim):
                    aik = row_a[k]
                    if aik == 0.0:
                        continue
                    row_b = mat_b[k]
                    for c in range(n_dim):
                        acc_r[c] += aik * row_b[c]

            self.tiles[d.dst] = acc
            flops = 2 * m_dim * n_dim * k_dim
            self.stats.total_flops += flops
            self.stats.tensor_flops += flops
            eff_ops = ops_per_cycle * (2 if (d.flags & FLAG_SPARSE) else 1)
            lat = 6 + max(1, math.ceil(flops / eff_ops))

        elif mnem in ("VADD.F32", "VMUL.F32", "VSUB.F32"):
            unit = "SIMT"
            mat_a = self._get_tile(d.src1)
            rows, cols = len(mat_a), len(mat_a[0])
            if d.flags & FLAG_IMM:
                scalar = bf16_to_float(d.imm24 & 0xFFFF)
                if mnem == "VADD.F32":
                    out = [[mat_a[r][c] + scalar for c in range(cols)] for r in range(rows)]
                elif mnem == "VSUB.F32":
                    out = [[mat_a[r][c] - scalar for c in range(cols)] for r in range(rows)]
                else:
                    out = [[mat_a[r][c] * scalar for c in range(cols)] for r in range(rows)]
            else:
                mat_b = self._get_tile(d.src2)
                if len(mat_b) != rows or len(mat_b[0]) != cols:
                    raise RuntimeError(f"{mnem} shape mismatch")
                if mnem == "VADD.F32":
                    out = [[mat_a[r][c] + mat_b[r][c] for c in range(cols)] for r in range(rows)]
                elif mnem == "VSUB.F32":
                    out = [[mat_a[r][c] - mat_b[r][c] for c in range(cols)] for r in range(rows)]
                else:
                    out = [[mat_a[r][c] * mat_b[r][c] for c in range(cols)] for r in range(rows)]
            self.tiles[d.dst] = out
            flops = rows * cols
            self.stats.total_flops += flops
            self.stats.simt_flops += flops
            lat = 4 + max(1, math.ceil(flops / (self.hw.sm_fp32_ops_per_cycle // 2)))

        elif mnem == "ACT.SILU":
            unit = "SFU"
            src = self._get_tile(d.src1)
            rows, cols = len(src), len(src[0])
            self.tiles[d.dst] = [[silu_pwl(src[r][c]) for c in range(cols)] for r in range(rows)]
            flops = 4 * rows * cols
            self.stats.total_flops += flops
            self.stats.simt_flops += flops
            lat = 6 + max(1, math.ceil((rows * cols) / self.hw.sm_sfu_per_sm))

        elif mnem == "SOFTMAX.ROW":
            unit = "SFU"
            src = self._get_tile(d.src1)
            rows, cols = len(src), len(src[0])
            causal = bool(d.imm24 & 0x1)
            out: Matrix = []
            for r in range(rows):
                masked = [
                    -1e30 if (causal and c > r) else src[r][c]
                    for c in range(cols)
                ]
                rmax = max(masked)
                exps = [math.exp(x - rmax) for x in masked]
                denom = sum(exps)
                out.append([e / denom for e in exps])
            self.tiles[d.dst] = out
            flops = 5 * rows * cols
            self.stats.total_flops += flops
            self.stats.simt_flops += flops
            lat = 6 + max(1, math.ceil((rows * cols) / self.hw.sm_sfu_per_sm))

        elif mnem == "D2D.SEND":
            unit = "D2D"
            src = self._get_tile(d.src1)
            die_id = d.imm24 & 0xF
            flits = (d.imm24 >> 8) & 0xFFFF
            rows, cols = len(src), len(src[0])
            copied = [[v for v in row] for row in src]
            self.remote_die_mem.setdefault(die_id, {})[d.dst] = copied
            d2d_bytes = flits * 64 if flits > 0 else rows * cols * 4
            self.stats.d2d_bytes += d2d_bytes
            xfer_lat = self._d2d_transfer_cycles(d2d_bytes)
            if d.flags & FLAG_ASYNC:
                lat = 2
                async_done = c_start + xfer_lat
                self.pending_async.append((async_done, "D2D.SEND"))
            else:
                lat = xfer_lat

        next_pc = self.pc + 1
        if mnem == "LOOP.DEC":
            unit = "CTRL"
            lat = 1
            if d.flags & FLAG_IMM:
                self.int_regs[d.dst] = d.imm24 & 0xFFFF
            else:
                cur = self.int_regs.get(d.dst, 0)
                nxt = (cur - 1) if cur > 0 else 0
                self.int_regs[d.dst] = nxt
                if nxt != 0:
                    next_pc = d.imm24 & 0xFF
                    self.stats.branches_taken += 1

        elif mnem == "BNEZ":
            unit = "CTRL"
            lat = 1
            if d.flags & FLAG_IMM:
                next_pc = d.imm24 & 0xFF
                self.stats.branches_taken += 1
            else:
                if d.src1 in self.int_regs:
                    cond = self.int_regs[d.src1] != 0
                elif d.src1 in self.tiles:
                    cond = any(any(v != 0.0 for v in row) for row in self.tiles[d.src1])
                else:
                    cond = False
                if cond:
                    next_pc = d.imm24 & 0xFF
                    self.stats.branches_taken += 1

        self.cycle += lat
        self.stats.instructions_executed += 1
        self.stats.total_cycles = self.cycle
        entry = TraceEntry(
            pc=self.pc,
            cycle_start=c_start,
            cycle_end=self.cycle,
            latency=lat,
            unit=unit,
            mnemonic=mnem,
            disasm=disasm,
            flops=flops,
            hbm_bytes=hbm_bytes,
            smem_bytes=smem_bytes,
            d2d_bytes=d2d_bytes,
            async_complete_cycle=async_done,
        )
        self.trace.append(entry)
        self.pc = next_pc
        return entry

    def run(self, program: List[int], max_steps: int = 10000) -> VMStats:
        """Run a list of 64-bit CUNEI instruction words until HALT or end of program."""
        steps = 0
        while not self.halted and self.pc < len(program):
            if steps >= max_steps:
                raise RuntimeError(f"VM exceeded max_steps ({max_steps}) without HALT")
            self.step(program[self.pc])
            steps += 1
        return self.stats

    def format_trace(self) -> str:
        """Return a clean human-readable execution trace table."""
        lines = [
            f"{'PC':>3} | {'Cycles':>11} | {'Lat':>4} | {'Unit':<6} | {'FLOPs':>8} | {'HBM B':>7} | Instruction",
            "-" * 92,
        ]
        for t in self.trace:
            cyc_str = f"{t.cycle_start:>4}->{t.cycle_end:<4}"
            extra = f"  [async done @{t.async_complete_cycle}]" if t.async_complete_cycle is not None else ""
            lines.append(
                f"{t.pc:3d} | {cyc_str:>11} | {t.latency:4d} | {t.unit:<6} | "
                f"{t.flops:8d} | {t.hbm_bytes:7d} | {t.disasm}{extra}"
            )
        return "\n".join(lines)
