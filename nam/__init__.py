"""NAM Compute Platform — High-level GPU Compiler (`namc`) and Dual-Backend Runtime (VM + Verilator RTL)."""

from .compiler import (
    CompiledKernel,
    IROp,
    NamCompileError,
    add,
    compile_kernel,
    flash_attention,
    fma,
    kernel,
    matmul_fp4,
    matmul_fp4_had,
    mul,
    quant_mxfp4,
    silu,
    softmax,
    sub,
)
from .runtime import ExecutionResult, Runtime

__all__ = [
    "CompiledKernel",
    "IROp",
    "NamCompileError",
    "ExecutionResult",
    "Runtime",
    "kernel",
    "compile_kernel",
    "add",
    "sub",
    "mul",
    "fma",
    "matmul_fp4",
    "matmul_fp4_had",
    "quant_mxfp4",
    "flash_attention",
    "softmax",
    "silu",
]
