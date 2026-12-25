#!/usr/bin/env python3
"""
namc — NAM High-Level GPU Compiler (Python @nam.kernel AST -> NAM IR -> CUNEI ASM -> 64-bit Hex).

Lowers high-level Python tensor kernels into canonical `.cunei` assembly and 64-bit
machine-code `.cunei.hex` words using `isa/assembler.py`, targeting ENKI-1 hardware.
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from isa.assembler import assemble, disassemble


class NamCompileError(ValueError):
    """Raised when `namc` fails to parse or lower a `@nam.kernel` function."""


# ---------------------------------------------------------------------------
# Symbolic DSL Stubs (for IDE/type-checker clarity inside @nam.kernel bodies)
# ---------------------------------------------------------------------------
def add(a: Any, b: Any) -> Any:
    raise RuntimeError("nam.add() is a symbolic op for @nam.kernel functions")


def sub(a: Any, b: Any) -> Any:
    raise RuntimeError("nam.sub() is a symbolic op for @nam.kernel functions")


def mul(a: Any, b: Any) -> Any:
    raise RuntimeError("nam.mul() is a symbolic op for @nam.kernel functions")


def fma(a: Any, b: Any, c: Any) -> Any:
    raise RuntimeError("nam.fma() is a symbolic op for @nam.kernel functions")


def matmul_fp4(a: Any, b: Any, c: Any = None, k_tiles: int = 2) -> Any:
    raise RuntimeError("nam.matmul_fp4() is a symbolic op for @nam.kernel functions")


def matmul_fp4_had(a: Any, b: Any, half_scale: bool = False) -> Any:
    raise RuntimeError("nam.matmul_fp4_had() is a symbolic op for @nam.kernel functions")


def flash_attention(q: Any, k: Any, v: Any, head_dim: int = 16, causal: bool = False) -> Any:
    raise RuntimeError("nam.flash_attention() is a symbolic op for @nam.kernel functions")


def softmax(x: Any, causal: bool = False) -> Any:
    raise RuntimeError("nam.softmax() is a symbolic op for @nam.kernel functions")


def silu(x: Any) -> Any:
    raise RuntimeError("nam.silu() is a symbolic op for @nam.kernel functions")


def quant_mxfp4(x: Any, hadamard: bool = False, half_scale: bool = False, block_size: int = 32) -> Any:
    raise RuntimeError("nam.quant_mxfp4() is a symbolic op for @nam.kernel functions")


# ---------------------------------------------------------------------------
# Explicit NAM Intermediate Representation (IR)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IROp:
    op: str
    dst: str
    args: Tuple[Any, ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        arg_str = ", ".join(str(a) for a in self.args)
        attr_str = (
            " {" + ", ".join(f"{k}={v}" for k, v in self.attrs.items()) + "}"
            if self.attrs
            else ""
        )
        return f"{self.dst} = {self.op}({arg_str}){attr_str}"


@dataclass
class CompiledKernel:
    name: str
    params: List[str]
    output_param: str
    ir: List[IROp]
    cunei_asm: str
    machine_code: List[int]
    hex_lines: List[str]
    bindings: Dict[str, str]          # param_name -> Global desc (G0..G31)
    param_tile_shapes: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    param_dtype_bytes: Dict[str, int] = field(default_factory=dict)
    kernel_kind: str = "generic"
    opt_stats: Dict[str, int] = field(default_factory=dict)

    def write_cunei(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.cunei_asm, encoding="utf-8")
        return p

    def write_hex(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(self.hex_lines) + "\n", encoding="utf-8")
        return p

    def disassemble_text(self) -> str:
        return disassemble(self.machine_code)


# ---------------------------------------------------------------------------
# AST -> NAM IR Lowering
# ---------------------------------------------------------------------------
class _ASTToIR:
    def __init__(self, fn_node: ast.FunctionDef) -> None:
        self.fn_node = fn_node
        self.params: List[str] = [arg.arg for arg in fn_node.args.args]
        self.ops: List[IROp] = []
        self.tmp_idx = 0
        self.return_var: Optional[str] = None

    def _fresh(self, prefix: str = "v") -> str:
        name = f"%{prefix}{self.tmp_idx}"
        self.tmp_idx += 1
        return name

    def _const_val(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._const_val(node.operand)
            if isinstance(v, (int, float)):
                return -v
        raise NamCompileError(f"Unsupported constant expression: {ast.dump(node)}")

    def _lower_expr(self, expr: ast.AST, target_hint: Optional[str] = None) -> str:
        if isinstance(expr, ast.Name):
            return expr.id

        if isinstance(expr, ast.BinOp):
            left_is_const = isinstance(expr.left, ast.Constant)
            right_is_const = isinstance(expr.right, ast.Constant)
            dst = target_hint or self._fresh()

            if isinstance(expr.op, ast.Add):
                if right_is_const:
                    lhs = self._lower_expr(expr.left)
                    self.ops.append(IROp("VADD_IMM", dst, (lhs,), {"imm": float(self._const_val(expr.right))}))
                elif left_is_const:
                    rhs = self._lower_expr(expr.right)
                    self.ops.append(IROp("VADD_IMM", dst, (rhs,), {"imm": float(self._const_val(expr.left))}))
                else:
                    lhs = self._lower_expr(expr.left)
                    rhs = self._lower_expr(expr.right)
                    self.ops.append(IROp("VADD_F32", dst, (lhs, rhs)))
                return dst

            if isinstance(expr.op, ast.Sub):
                if right_is_const:
                    lhs = self._lower_expr(expr.left)
                    self.ops.append(IROp("VSUB_IMM", dst, (lhs,), {"imm": float(self._const_val(expr.right))}))
                else:
                    lhs = self._lower_expr(expr.left)
                    rhs = self._lower_expr(expr.right)
                    self.ops.append(IROp("VSUB_F32", dst, (lhs, rhs)))
                return dst

            if isinstance(expr.op, ast.Mult):
                if right_is_const:
                    lhs = self._lower_expr(expr.left)
                    self.ops.append(IROp("VMUL_IMM", dst, (lhs,), {"imm": float(self._const_val(expr.right))}))
                elif left_is_const:
                    rhs = self._lower_expr(expr.right)
                    self.ops.append(IROp("VMUL_IMM", dst, (rhs,), {"imm": float(self._const_val(expr.left))}))
                else:
                    lhs = self._lower_expr(expr.left)
                    rhs = self._lower_expr(expr.right)
                    self.ops.append(IROp("VMUL_F32", dst, (lhs, rhs)))
                return dst

            if isinstance(expr.op, ast.MatMult):
                lhs = self._lower_expr(expr.left)
                rhs = self._lower_expr(expr.right)
                self.ops.append(IROp("MATMUL_BF16", dst, (lhs, rhs)))
                return dst

            raise NamCompileError(f"Unsupported binary operator: {type(expr.op).__name__}")

        if isinstance(expr, ast.Call):
            fn_name = self._resolve_call_name(expr.func)
            dst = target_hint or self._fresh()
            kw = {k.arg: self._const_val(k.value) for k in expr.keywords if k.arg is not None}

            if fn_name in ("add", "vec_add_f32"):
                a = self._lower_expr(expr.args[0])
                b = self._lower_expr(expr.args[1])
                self.ops.append(IROp("VADD_F32", dst, (a, b)))
                return dst

            if fn_name in ("sub", "vec_sub_f32"):
                a = self._lower_expr(expr.args[0])
                b = self._lower_expr(expr.args[1])
                self.ops.append(IROp("VSUB_F32", dst, (a, b)))
                return dst

            if fn_name in ("mul", "vec_mul_f32"):
                a = self._lower_expr(expr.args[0])
                if isinstance(expr.args[1], ast.Constant):
                    self.ops.append(IROp("VMUL_IMM", dst, (a,), {"imm": float(self._const_val(expr.args[1]))}))
                else:
                    b = self._lower_expr(expr.args[1])
                    self.ops.append(IROp("VMUL_F32", dst, (a, b)))
                return dst

            if fn_name == "fma":
                a = self._lower_expr(expr.args[0])
                b = self._lower_expr(expr.args[1])
                c = self._lower_expr(expr.args[2])
                prod = self._fresh("mul")
                self.ops.append(IROp("VMUL_F32", prod, (a, b)))
                self.ops.append(IROp("VADD_F32", dst, (prod, c)))
                return dst

            if fn_name == "matmul_fp4":
                a = self._lower_expr(expr.args[0])
                b = self._lower_expr(expr.args[1])
                c = self._lower_expr(expr.args[2]) if len(expr.args) >= 3 else None
                k_tiles = int(kw.get("k_tiles", 2))
                args = (a, b, c) if c is not None else (a, b)
                self.ops.append(IROp("MATMUL_FP4", dst, args, {"k_tiles": k_tiles}))
                return dst

            if fn_name == "matmul_fp4_had":
                a = self._lower_expr(expr.args[0])
                b = self._lower_expr(expr.args[1])
                hs = bool(kw.get("half_scale", False))
                self.ops.append(IROp("MATMUL_FP4_HAD", dst, (a, b), {"half_scale": hs}))
                return dst

            if fn_name in ("flash_attention", "flash_attention_mini"):
                q = self._lower_expr(expr.args[0])
                k = self._lower_expr(expr.args[1])
                v = self._lower_expr(expr.args[2])
                head_dim = int(kw.get("head_dim", 16))
                causal = bool(kw.get("causal", False))
                self.ops.append(
                    IROp("FLASH_ATTN", dst, (q, k, v), {"head_dim": head_dim, "causal": causal})
                )
                return dst

            if fn_name == "softmax":
                x = self._lower_expr(expr.args[0])
                causal = bool(kw.get("causal", False))
                self.ops.append(IROp("SOFTMAX_ROW", dst, (x,), {"causal": causal}))
                return dst

            if fn_name in ("silu", "act_silu"):
                x = self._lower_expr(expr.args[0])
                self.ops.append(IROp("ACT_SILU", dst, (x,)))
                return dst

            if fn_name in ("quant_mxfp4", "te_quant"):
                x = self._lower_expr(expr.args[0])
                had = bool(kw.get("hadamard", False))
                hs = bool(kw.get("half_scale", False))
                bsize = int(kw.get("block_size", 32))
                self.ops.append(
                    IROp("TE_QUANT", dst, (x,), {"hadamard": had, "half_scale": hs, "block_size": bsize})
                )
                return dst

            raise NamCompileError(f"Unsupported namc call: '{fn_name}'")

        raise NamCompileError(f"Unsupported expression in @nam.kernel: {ast.dump(expr)}")

    @staticmethod
    def _resolve_call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        raise NamCompileError(f"Unsupported call target: {ast.dump(func)}")

    def _lower_stmts(self, stmts: List[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # docstring
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise NamCompileError("Only simple variable assignments are supported in @nam.kernel")
                var_name = stmt.targets[0].id
                if isinstance(stmt.value, ast.Name):
                    self.ops.append(IROp("COPY", var_name, (stmt.value.id,)))
                else:
                    self._lower_expr(stmt.value, target_hint=var_name)
            elif isinstance(stmt, ast.AugAssign):
                if not isinstance(stmt.target, ast.Name):
                    raise NamCompileError("Only simple variable augmented assignments are supported")
                var_name = stmt.target.id
                synth_binop = ast.BinOp(left=ast.Name(id=var_name, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                self._lower_expr(synth_binop, target_hint=var_name)
            elif isinstance(stmt, ast.For):
                if (
                    not isinstance(stmt.iter, ast.Call)
                    or self._resolve_call_name(stmt.iter.func) != "range"
                    or len(stmt.iter.args) != 1
                ):
                    raise NamCompileError("Only `for _ in range(N):` counted loops are supported in @nam.kernel")
                trip_count = int(self._const_val(stmt.iter.args[0]))
                if trip_count <= 0:
                    continue
                loop_id = self._fresh("loop").lstrip("%")
                self.ops.append(IROp("LOOP_BEGIN", loop_id, (), {"count": trip_count}))
                self._lower_stmts(stmt.body)
                self.ops.append(IROp("LOOP_END", loop_id, (), {"count": trip_count}))
            elif isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise NamCompileError("@nam.kernel return must specify an output tensor")
                self.return_var = self._lower_expr(stmt.value)
            else:
                raise NamCompileError(f"Unsupported statement in @nam.kernel: {type(stmt).__name__}")

    def build(self) -> Tuple[List[IROp], str]:
        self._lower_stmts(self.fn_node.body)
        if self.return_var is None:
            if not self.ops:
                raise NamCompileError("Empty @nam.kernel body")
            self.return_var = self.ops[-1].dst
        return self.ops, self.return_var


# ---------------------------------------------------------------------------
# Explicit NAM IR Optimization Pass (Constant Folding + Dead-Code Elimination)
# ---------------------------------------------------------------------------
def _optimize_ir(ir: List[IROp], return_var: str) -> Tuple[List[IROp], Dict[str, int]]:
    """
    Run deterministic IR optimizations:
    1. Constant folding of consecutive scalar VADD_IMM / VSUB_IMM / VMUL_IMM on non-loop temporaries.
    2. Dead-code elimination (DCE) removing unused pure ops outside loops.
    """
    stats = {"folded_ops": 0, "dce_removed": 0, "orig_ops": len(ir)}
    has_loop = any(op.op in ("LOOP_BEGIN", "LOOP_END") for op in ir)

    # Pass 1: Algebraic identity & consecutive-constant folding (safe on straight-line segments)
    folded: List[IROp] = []
    in_loop = 0
    for op in ir:
        if op.op == "LOOP_BEGIN":
            in_loop += 1
            folded.append(op)
            continue
        if op.op == "LOOP_END":
            in_loop -= 1
            folded.append(op)
            continue
        if in_loop == 0 and folded and op.op in ("VADD_IMM", "VSUB_IMM", "VMUL_IMM"):
            prev = folded[-1]
            if prev.dst == op.args[0] and prev.dst.startswith("%"):
                if prev.op == "VADD_IMM" and op.op == "VADD_IMM":
                    folded[-1] = IROp("VADD_IMM", op.dst, prev.args, {"imm": prev.attrs["imm"] + op.attrs["imm"]})
                    stats["folded_ops"] += 1
                    continue
                if prev.op == "VMUL_IMM" and op.op == "VMUL_IMM":
                    folded[-1] = IROp("VMUL_IMM", op.dst, prev.args, {"imm": prev.attrs["imm"] * op.attrs["imm"]})
                    stats["folded_ops"] += 1
                    continue
        folded.append(op)

    # Pass 2: Dead-Code Elimination (backward liveness on straight-line IR)
    if not has_loop:
        live = {return_var}
        kept_rev: List[IROp] = []
        for op in reversed(folded):
            if op.dst in live:
                kept_rev.append(op)
                for a in op.args:
                    if isinstance(a, str):
                        live.add(a)
            else:
                stats["dce_removed"] += 1
        result = list(reversed(kept_rev))
    else:
        result = folded

    stats["final_ops"] = len(result)
    return result, stats


# ---------------------------------------------------------------------------
# NAM IR -> CUNEI Assembly Lowering & Register/Tile Allocation
# ---------------------------------------------------------------------------
class _TileAllocator:
    def __init__(self) -> None:
        self._s = 0
        self._t = 0
        self._q = 0
        self._r = 0

    def alloc_smem(self) -> str:
        reg = f"S{self._s}"
        self._s += 1
        return reg

    def alloc_tmem(self) -> str:
        reg = f"T{self._t}"
        self._t += 1
        return reg

    def alloc_qtile(self) -> str:
        reg = f"Q{self._q}"
        self._q += 1
        return reg

    def alloc_rf(self) -> str:
        reg = f"R{self._r}"
        self._r += 1
        return reg


def _lower_ir_to_cunei(
    name: str,
    params: List[str],
    ir: List[IROp],
    return_var: str,
) -> Tuple[str, Dict[str, str], str, Dict[str, Tuple[int, int]], Dict[str, int], str]:
    """Lower NAM IR into CUNEI assembly text + Global HBM descriptor bindings."""
    alloc = _TileAllocator()
    bindings: Dict[str, str] = {}
    for idx, p in enumerate(params):
        bindings[p] = f"G{idx}"

    # Determine output global descriptor (reuse param if returning a param, else allocate new G slot)
    if return_var in bindings:
        out_param = return_var
    else:
        out_param = "out" if "out" not in bindings else f"{return_var}_out"
        bindings[out_param] = f"G{len(bindings)}"

    lines: List[str] = [
        f"; =============================================================================",
        f"; Compiled by namc (NAM Compute Platform -> CUNEI 64-bit ISA for ENKI-1)",
        f"; Kernel: {name}({', '.join(params)}) -> {out_param}",
        f"; =============================================================================",
    ]

    val_reg: Dict[str, str] = {}
    loaded_params: set[str] = set()
    tile_shapes: Dict[str, Tuple[int, int]] = {}
    dtype_bytes: Dict[str, int] = {}
    kernel_kind = "generic"

    def ensure_loaded(var: str, async_load: bool = False) -> str:
        if var in val_reg:
            return val_reg[var]
        if var in bindings and var not in loaded_params:
            s_reg = alloc.alloc_smem()
            g_reg = bindings[var]
            op_str = "TMA.LOAD.ASYNC" if async_load else "TMA.LOAD"
            lines.append(f"{op_str} {s_reg}, {g_reg}, [0, 0]  ; load {var}")
            val_reg[var] = s_reg
            loaded_params.add(var)
            return s_reg
        raise NamCompileError(f"Use of undefined value '{var}' in @nam.kernel '{name}'")

    # Specialize cleanly for single-op high-level tensor kernels (MatMul FP4 / FlashAttention)
    if len(ir) == 1 and ir[0].op == "MATMUL_FP4":
        kernel_kind = "matmul_fp4"
        op = ir[0]
        a_name, b_name = op.args[0], op.args[1]
        c_name = op.args[2] if len(op.args) >= 3 else None
        k_tiles = int(op.attrs.get("k_tiles", 2))
        g_a = bindings[a_name]
        g_b = bindings[b_name]
        g_out = bindings[out_param]
        tile_shapes[a_name] = (16, 32)
        tile_shapes[b_name] = (32, 16)
        tile_shapes[out_param] = (16, 16)
        dtype_bytes[a_name] = 2
        dtype_bytes[b_name] = 2
        dtype_bytes[out_param] = 4
        if c_name is not None:
            tile_shapes[c_name] = (16, 16)
            dtype_bytes[c_name] = 4

        t_acc = alloc.alloc_tmem()
        if c_name is not None:
            lines.append(f"TMA.LOAD.ASYNC {t_acc}, {bindings[c_name]}, [0, 0]  ; load C_init")
        s_a0, s_b0 = alloc.alloc_smem(), alloc.alloc_smem()
        lines.append(f"TMA.LOAD.ASYNC {s_a0}, {g_a}, [0, 0]  ; load A_tile0")
        lines.append(f"TMA.LOAD.ASYNC {s_b0}, {g_b}, [0, 0]  ; load B_tile0")
        lines.append("BAR.SYNC 0")

        prev_sa, prev_sb = s_a0, s_b0
        for kt in range(k_tiles):
            next_sa = next_sb = None
            if kt + 1 < k_tiles:
                next_sa, next_sb = alloc.alloc_smem(), alloc.alloc_smem()
                lines.append(f"TMA.LOAD.ASYNC {next_sa}, {g_a}, [0, {kt + 1}]  ; prefetch A_tile{kt + 1}")
                lines.append(f"TMA.LOAD.ASYNC {next_sb}, {g_b}, [{kt + 1}, 0]  ; prefetch B_tile{kt + 1}")
            qa, qb = alloc.alloc_qtile(), alloc.alloc_qtile()
            lines.append(f"TE.QUANT {qa}, {prev_sa}, 32")
            lines.append(f"TE.QUANT {qb}, {prev_sb}, 32")
            mma_op = "MMA.MXFP4.ZERO" if (kt == 0 and c_name is None) else "MMA.MXFP4"
            lines.append(f"{mma_op} {t_acc}, {qa}, {qb}")
            if next_sa is not None and next_sb is not None:
                lines.append(f"BAR.SYNC {kt + 1}")
                prev_sa, prev_sb = next_sa, next_sb

        lines.append(f"TMA.STORE {g_out}, {t_acc}, [0, 0]")
        lines.append("HALT")
        return "\n".join(lines) + "\n", bindings, out_param, tile_shapes, dtype_bytes, kernel_kind

    if len(ir) == 1 and ir[0].op == "FLASH_ATTN":
        kernel_kind = "flash_attention"
        op = ir[0]
        q_name, k_name, v_name = op.args
        head_dim = int(op.attrs.get("head_dim", 16))
        causal = bool(op.attrs.get("causal", False))
        scale = 1.0 / math.sqrt(head_dim)
        g_q, g_k, g_v, g_o = bindings[q_name], bindings[k_name], bindings[v_name], bindings[out_param]
        for nm in (q_name, k_name, v_name, out_param):
            tile_shapes[nm] = (head_dim, head_dim)
            dtype_bytes[nm] = 2

        sq, sk, sv = alloc.alloc_smem(), alloc.alloc_smem(), alloc.alloc_smem()
        t_s, t_p, t_o = alloc.alloc_tmem(), alloc.alloc_tmem(), alloc.alloc_tmem()
        lines.append(f"TMA.LOAD.ASYNC {sq}, {g_q}, [0, 0]  ; load Q")
        lines.append(f"TMA.LOAD.ASYNC {sk}, {g_k}, [0, 0]  ; load K")
        lines.append(f"TMA.LOAD.ASYNC {sv}, {g_v}, [0, 0]  ; load V")
        lines.append("BAR.SYNC 0")
        lines.append(f"MMA.BF16.NT.ZERO {t_s}, {sq}, {sk}")
        lines.append(f"VMUL.F32 {t_s}, {t_s}, #{scale:g}")
        sm_op = "SOFTMAX.ROW.CAUSAL" if causal else "SOFTMAX.ROW"
        lines.append(f"{sm_op} {t_p}, {t_s}")
        lines.append(f"MMA.BF16.ZERO {t_o}, {t_p}, {sv}")
        lines.append(f"TMA.STORE {g_o}, {t_o}, [0, 0]")
        lines.append("HALT")
        return "\n".join(lines) + "\n", bindings, out_param, tile_shapes, dtype_bytes, kernel_kind

    # General composable SIMT / Tensor IR lowering (with CUNEI v2.0 loops & SiLU)
    used_inputs: List[str] = []
    for op in ir:
        for arg in op.args:
            if isinstance(arg, str) and arg in bindings and arg not in used_inputs:
                used_inputs.append(arg)
    for inp in used_inputs:
        ensure_loaded(inp, async_load=True)
    if used_inputs:
        lines.append("BAR.SYNC 0")

    loop_cnt_regs: Dict[str, str] = {}

    def get_dst_rf(var_name: str) -> str:
        # Reuse register for loop-carried accumulator updates (e.g. acc = acc + step)
        if var_name in val_reg and not var_name.startswith("%"):
            return val_reg[var_name]
        reg = alloc.alloc_rf()
        val_reg[var_name] = reg
        return reg

    for op in ir:
        if op.op == "COPY":
            src_r = ensure_loaded(op.args[0])
            dst = alloc.alloc_rf()
            lines.append(f"VADD.F32 {dst}, {src_r}, #0")
            val_reg[op.dst] = dst
        elif op.op == "LOOP_BEGIN":
            cnt_reg = alloc.alloc_rf()
            loop_cnt_regs[op.dst] = cnt_reg
            lines.append(f"LOOP.DEC.INIT {cnt_reg}, #{int(op.attrs['count'])}")
            lines.append(f"{op.dst}:")
        elif op.op == "LOOP_END":
            cnt_reg = loop_cnt_regs[op.dst]
            lines.append(f"LOOP.DEC {cnt_reg}, {op.dst}")
        elif op.op == "VADD_F32":
            r1 = ensure_loaded(op.args[0])
            r2 = ensure_loaded(op.args[1])
            dst = get_dst_rf(op.dst)
            lines.append(f"VADD.F32 {dst}, {r1}, {r2}")
        elif op.op == "VADD_IMM":
            r1 = ensure_loaded(op.args[0])
            dst = get_dst_rf(op.dst)
            lines.append(f"VADD.F32 {dst}, {r1}, #{float(op.attrs['imm']):g}")
        elif op.op == "VSUB_F32":
            r1 = ensure_loaded(op.args[0])
            r2 = ensure_loaded(op.args[1])
            dst = get_dst_rf(op.dst)
            lines.append(f"VSUB.F32 {dst}, {r1}, {r2}")
        elif op.op == "VSUB_IMM":
            r1 = ensure_loaded(op.args[0])
            dst = get_dst_rf(op.dst)
            lines.append(f"VSUB.F32 {dst}, {r1}, #{float(op.attrs['imm']):g}")
        elif op.op == "VMUL_F32":
            r1 = ensure_loaded(op.args[0])
            r2 = ensure_loaded(op.args[1])
            dst = get_dst_rf(op.dst)
            lines.append(f"VMUL.F32 {dst}, {r1}, {r2}")
        elif op.op == "VMUL_IMM":
            r1 = ensure_loaded(op.args[0])
            dst = get_dst_rf(op.dst)
            lines.append(f"VMUL.F32 {dst}, {r1}, #{float(op.attrs['imm']):g}")
        elif op.op == "ACT_SILU":
            r1 = ensure_loaded(op.args[0])
            dst = get_dst_rf(op.dst)
            lines.append(f"ACT.SILU {dst}, {r1}")
        elif op.op == "SOFTMAX_ROW":
            r1 = ensure_loaded(op.args[0])
            dst = alloc.alloc_tmem()
            sm_op = "SOFTMAX.ROW.CAUSAL" if op.attrs.get("causal") else "SOFTMAX.ROW"
            lines.append(f"{sm_op} {dst}, {r1}")
            val_reg[op.dst] = dst
        elif op.op == "TE_QUANT":
            r1 = ensure_loaded(op.args[0])
            dst = alloc.alloc_qtile()
            q_op = "TE.QUANT"
            if op.attrs.get("hadamard"):
                q_op += ".HAD"
            if op.attrs.get("half_scale"):
                q_op += ".HS"
            bsize = int(op.attrs.get("block_size", 32))
            lines.append(f"{q_op} {dst}, {r1}, {bsize}")
            val_reg[op.dst] = dst
        elif op.op == "MATMUL_BF16":
            r1 = ensure_loaded(op.args[0])
            r2 = ensure_loaded(op.args[1])
            dst = alloc.alloc_tmem()
            lines.append(f"MMA.BF16.ZERO {dst}, {r1}, {r2}")
            val_reg[op.dst] = dst
        elif op.op == "MATMUL_FP4_HAD":
            r1 = ensure_loaded(op.args[0])
            r2 = ensure_loaded(op.args[1])
            q1 = alloc.alloc_qtile()
            q2 = alloc.alloc_qtile()
            dst = alloc.alloc_tmem()
            q_op = "TE.QUANT.HAD.HS" if op.attrs.get("half_scale") else "TE.QUANT.HAD"
            lines.append(f"{q_op} {q1}, {r1}, 32")
            lines.append(f"{q_op} {q2}, {r2}, 32")
            lines.append(f"MMA.MXFP4.NT.ZERO {dst}, {q1}, {q2}")
            val_reg[op.dst] = dst
        else:
            raise NamCompileError(f"Unsupported IR op in general lowering: {op.op}")

    final_reg = val_reg[return_var]
    lines.append(f"TMA.STORE {bindings[out_param]}, {final_reg}, [0, 0]")
    lines.append("HALT")
    return "\n".join(lines) + "\n", bindings, out_param, tile_shapes, dtype_bytes, kernel_kind


def compile_kernel(fn: Callable[..., Any], *, optimize: bool = True) -> CompiledKernel:
    """Compile a Python function decorated with `@nam.kernel` (or plain function) into a CompiledKernel."""
    if isinstance(fn, CompiledKernel):
        return fn
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        raise NamCompileError(f"Could not find function definition for {fn}")
    fn_node = fn_nodes[0]

    ir_builder = _ASTToIR(fn_node)
    ir_ops, ret_var = ir_builder.build()
    if optimize:
        ir_ops, opt_stats = _optimize_ir(ir_ops, ret_var)
    else:
        opt_stats = {"folded_ops": 0, "dce_removed": 0, "orig_ops": len(ir_ops), "final_ops": len(ir_ops)}

    cunei_asm, bindings, out_param, tile_shapes, dtype_bytes, kind = _lower_ir_to_cunei(
        fn_node.name, ir_builder.params, ir_ops, ret_var
    )
    words = assemble(cunei_asm)
    hex_lines = [f"{w:016x}" for w in words]

    return CompiledKernel(
        name=fn_node.name,
        params=ir_builder.params,
        output_param=out_param,
        ir=ir_ops,
        cunei_asm=cunei_asm,
        machine_code=words,
        hex_lines=hex_lines,
        bindings=bindings,
        param_tile_shapes=tile_shapes,
        param_dtype_bytes=dtype_bytes,
        kernel_kind=kind,
        opt_stats=opt_stats,
    )


def kernel(fn: Callable[..., Any]) -> CompiledKernel:
    """Decorator `@nam.kernel` that compiles a Python tensor kernel via `namc`."""
    return compile_kernel(fn, optimize=True)
