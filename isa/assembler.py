#!/usr/bin/env python3
"""
CUNEI v2.0 (NAM Compute Platform Instruction Set Architecture) Assembler, Disassembler & Linter.

Fixed 64-bit instruction encoding (MSB -> LSB):
    [63:56] opcode (8 bits)   — 16 canonical opcodes (0x00..0x0E, 0xFF)
    [55:48] dst    (8 bits)
    [47:40] src1   (8 bits)
    [39:32] src2   (8 bits)
    [31:24] flags  (8 bits)
    [23:0]  imm24  (24 bits)

Must match rtl/sm/cunei_decoder.sv 100%.
"""

from __future__ import annotations

import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 8-bit Opcode Table (16 opcodes — Single Source of Truth shared with cunei_decoder.sv)
# ---------------------------------------------------------------------------
OPCODES: Dict[str, int] = {
    "NOP": 0x00,
    "TMA.LOAD": 0x01,
    "TMA.STORE": 0x02,
    "MMA.MXFP4": 0x03,
    "MMA.BF16": 0x04,
    "TE.QUANT": 0x05,
    "VADD.F32": 0x06,
    "VMUL.F32": 0x07,
    "SOFTMAX.ROW": 0x08,
    "D2D.SEND": 0x09,
    "BAR.SYNC": 0x0A,
    "LOOP.DEC": 0x0B,
    "BNEZ": 0x0C,
    "VSUB.F32": 0x0D,
    "ACT.SILU": 0x0E,
    "HALT": 0xFF,
}

OPCODE_TO_MNEMONIC: Dict[int, str] = {v: k for k, v in OPCODES.items()}

# ---------------------------------------------------------------------------
# 8-bit Flags Bitmask
# ---------------------------------------------------------------------------
FLAG_TRANS_B = 0x01     # MMA: transpose B operand (e.g. Q @ K^T)
FLAG_IMM = 0x01         # VADD/VMUL/VSUB: BF16 scalar imm | LOOP.DEC: .INIT | BNEZ: JMP
FLAG_ZERO_ACC = 0x02    # MMA: zero accumulator before multiply-add (D = A * B)
FLAG_SPARSE = 0x04      # MMA: 2:4 structured sparsity mode
FLAG_ASYNC = 0x08       # TMA / D2D: asynchronous non-blocking issue
FLAG_HADAMARD = 0x10    # TE.QUANT (flags[4]): enable multiplier-free H32 Hadamard
FLAG_HALF_SCALE = 0x20  # TE.QUANT (flags[5]): enable E8M0 clip-aware half-scale

# ---------------------------------------------------------------------------
# 8-bit Register / Tile ID Namespaces
# ---------------------------------------------------------------------------
REG_NAMESPACES: Dict[str, Tuple[int, int]] = {
    "R": (0x00, 64),  # 0x00..0x3F: SIMT RF vectors/tiles & loop counters
    "S": (0x40, 32),  # 0x40..0x5F: Shared Memory (SMEM) tiles
    "T": (0x60, 32),  # 0x60..0x7F: Tensor Memory (TMEM) accumulator tiles
    "Q": (0x80, 32),  # 0x80..0x9F: OCP MXFP4 quantized tiles (E2M1 + E8M0)
    "G": (0xA0, 32),  # 0xA0..0xBF: Global HBM tensor descriptors
}


class AssemblyError(ValueError):
    """Raised when CUNEI assembly syntax or operand encoding is invalid."""


@dataclass(frozen=True)
class DecodedInstruction:
    word: int
    opcode: int
    mnemonic: str
    dst: int
    src1: int
    src2: int
    flags: int
    imm24: int

    @property
    def is_valid(self) -> bool:
        return self.opcode in OPCODE_TO_MNEMONIC


@dataclass(frozen=True)
class LintDiagnostic:
    line_no: int
    severity: str   # "ERROR" or "WARNING"
    code: str
    message: str

    def __str__(self) -> str:
        loc = f"line {self.line_no}" if self.line_no > 0 else "program"
        return f"[{self.severity}] {loc} ({self.code}): {self.message}"


# ---------------------------------------------------------------------------
# BF16 Immediate Helpers (matches enki_pkg::bf16_to_fp32)
# ---------------------------------------------------------------------------
def float_to_bf16(value: float) -> int:
    """Convert Python float to 16-bit BF16 integer (round-to-nearest-even)."""
    bits = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    bf16 = (bits + rounding_bias) >> 16
    return bf16 & 0xFFFF


def bf16_to_float(bf16: int) -> float:
    """Convert 16-bit BF16 integer to Python float ({bf16, 16'd0})."""
    bits = (bf16 & 0xFFFF) << 16
    return struct.unpack(">f", struct.pack(">I", bits))[0]


# ---------------------------------------------------------------------------
# Register / Tile ID Encoding & Decoding
# ---------------------------------------------------------------------------
_REG_RE = re.compile(r"^([RSTQG])(\d+)$", re.IGNORECASE)
_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def encode_reg(token: str) -> int:
    """Encode register/tile name (e.g. R0, S1, T2, Q0, G3) into 8-bit ID."""
    m = _REG_RE.match(token.strip())
    if not m:
        raise AssemblyError(f"Invalid register/tile operand: '{token}'")
    prefix = m.group(1).upper()
    idx = int(m.group(2))
    base, count = REG_NAMESPACES[prefix]
    if not (0 <= idx < count):
        raise AssemblyError(
            f"Register index out of range for {prefix}: {idx} (valid 0..{count - 1})"
        )
    return base + idx


def decode_reg(reg_id: int) -> str:
    """Decode 8-bit register/tile ID back to canonical string name."""
    reg_id &= 0xFF
    for prefix, (base, count) in REG_NAMESPACES.items():
        if base <= reg_id < base + count:
            return f"{prefix}{reg_id - base}"
    return f"0x{reg_id:02X}"


def reg_namespace(reg_id: int) -> str:
    """Return namespace letter ('R','S','T','Q','G') or '?'."""
    reg_id &= 0xFF
    for prefix, (base, count) in REG_NAMESPACES.items():
        if base <= reg_id < base + count:
            return prefix
    return "?"


# ---------------------------------------------------------------------------
# 64-bit Instruction Word Packing / Unpacking
# ---------------------------------------------------------------------------
def encode_instruction(
    opcode: int,
    dst: int = 0,
    src1: int = 0,
    src2: int = 0,
    flags: int = 0,
    imm24: int = 0,
) -> int:
    """Pack fields into a fixed 64-bit CUNEI machine-code word."""
    if not (0 <= opcode <= 0xFF):
        raise AssemblyError(f"Opcode out of 8-bit range: {opcode}")
    if not (0 <= dst <= 0xFF and 0 <= src1 <= 0xFF and 0 <= src2 <= 0xFF):
        raise AssemblyError("Register IDs must fit in 8 bits")
    if not (0 <= flags <= 0xFF):
        raise AssemblyError(f"Flags out of 8-bit range: {flags}")
    if not (0 <= imm24 <= 0xFFFFFF):
        raise AssemblyError(f"imm24 out of 24-bit range: {imm24}")
    return (
        ((opcode & 0xFF) << 56)
        | ((dst & 0xFF) << 48)
        | ((src1 & 0xFF) << 40)
        | ((src2 & 0xFF) << 32)
        | ((flags & 0xFF) << 24)
        | (imm24 & 0xFFFFFF)
    )


def decode_instruction(word: int) -> DecodedInstruction:
    """Unpack a 64-bit CUNEI machine-code word into its fields."""
    word &= 0xFFFFFFFFFFFFFFFF
    opcode = (word >> 56) & 0xFF
    dst = (word >> 48) & 0xFF
    src1 = (word >> 40) & 0xFF
    src2 = (word >> 32) & 0xFF
    flags = (word >> 24) & 0xFF
    imm24 = word & 0xFFFFFF
    mnemonic = OPCODE_TO_MNEMONIC.get(opcode, f"ILLEGAL(0x{opcode:02X})")
    return DecodedInstruction(
        word=word,
        opcode=opcode,
        mnemonic=mnemonic,
        dst=dst,
        src1=src1,
        src2=src2,
        flags=flags,
        imm24=imm24,
    )


# ---------------------------------------------------------------------------
# Operand & Label Parsing Helpers
# ---------------------------------------------------------------------------
def _strip_comments(line: str) -> str:
    for comment_marker in (";", "//"):
        if comment_marker in line:
            line = line.split(comment_marker, 1)[0]
    return line.strip()


def _split_operands(operand_str: str) -> List[str]:
    """Split comma-separated operands while preserving bracketed [r, c] groups."""
    operands: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in operand_str:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                operands.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        operands.append(tok)
    return operands


def _parse_int(token: str) -> int:
    token = token.strip()
    if token.startswith("#"):
        token = token[1:].strip()
    return int(token, 0)


def _resolve_target_pc(token: str, labels: Optional[Dict[str, int]]) -> int:
    tok = token.strip()
    if labels is not None and tok in labels:
        pc = labels[tok]
    elif _LABEL_RE.match(tok):
        raise AssemblyError(f"Undefined label: '{tok}'")
    else:
        pc = _parse_int(tok)
    if not (0 <= pc <= 0xFF):
        raise AssemblyError(f"Branch target PC out of 8-bit IMEM range (0..255): {pc}")
    return pc


def _parse_tma_coord(token: str) -> int:
    """Parse TMA coordinate '[row, col]' -> (row<<12)|col, or raw int."""
    tok = token.strip()
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].split(",")
        if len(inner) != 2:
            raise AssemblyError(f"TMA 2D coord must be [tile_row, tile_col]: '{token}'")
        row = int(inner[0].strip(), 0)
        col = int(inner[1].strip(), 0)
        if not (0 <= row <= 0xFFF and 0 <= col <= 0xFFF):
            raise AssemblyError(f"TMA coord out of 12-bit range: [{row}, {col}]")
        return (row << 12) | col
    val = _parse_int(tok)
    if not (0 <= val <= 0xFFFFFF):
        raise AssemblyError(f"TMA imm24 out of range: {val}")
    return val


def _parse_mnemonic_and_modifiers(head: str) -> Tuple[str, int, int]:
    """
    Parse mnemonic (or pseudo-op like JMP) with optional dot-separated modifiers.
    Returns (base_mnemonic, flags, extra_imm).
    """
    upper = head.upper()
    if upper == "JMP":
        return "BNEZ", FLAG_IMM, 0

    base_match = None
    for mnem in sorted(OPCODES.keys(), key=len, reverse=True):
        if upper == mnem or upper.startswith(mnem + "."):
            base_match = mnem
            break
    if base_match is None:
        raise AssemblyError(f"Unknown CUNEI mnemonic: '{head}'")

    suffix = upper[len(base_match):]
    mods = [m for m in suffix.split(".") if m]
    flags = 0
    extra_imm = 0
    for mod in mods:
        if mod in ("NT", "TRANSB", "TB"):
            flags |= FLAG_TRANS_B
        elif mod in ("ZERO", "Z"):
            flags |= FLAG_ZERO_ACC
        elif mod in ("SPARSE", "SP"):
            flags |= FLAG_SPARSE
        elif mod == "ASYNC":
            flags |= FLAG_ASYNC
        elif mod == "HAD" and base_match == "TE.QUANT":
            flags |= FLAG_HADAMARD
        elif mod in ("HS", "HALF") and base_match == "TE.QUANT":
            flags |= FLAG_HALF_SCALE
        elif mod == "INIT" and base_match == "LOOP.DEC":
            flags |= FLAG_IMM
        elif mod == "CAUSAL" and base_match == "SOFTMAX.ROW":
            extra_imm |= 0x1
        else:
            raise AssemblyError(f"Unknown modifier '.{mod}' on '{base_match}'")
    return base_match, flags, extra_imm


def assemble_line(
    line: str,
    line_no: int = 0,
    labels: Optional[Dict[str, int]] = None,
) -> Optional[int]:
    """Assemble a single line of .cunei source into a 64-bit word (or None if empty/label-only)."""
    stripped = _strip_comments(line)
    if not stripped:
        return None
    if ":" in stripped:
        before, after = stripped.split(":", 1)
        if _LABEL_RE.match(before.strip()):
            stripped = after.strip()
            if not stripped:
                return None

    parts = stripped.split(None, 1)
    head = parts[0]
    operand_str = parts[1] if len(parts) > 1 else ""
    ops = _split_operands(operand_str)

    try:
        base_mnem, flags, extra_imm = _parse_mnemonic_and_modifiers(head)
        opcode = OPCODES[base_mnem]
        dst = src1 = src2 = 0
        imm24 = extra_imm

        if base_mnem in ("NOP", "HALT"):
            if ops:
                raise AssemblyError(f"{base_mnem} takes no operands")

        elif base_mnem == "BAR.SYNC":
            if len(ops) == 1:
                imm24 = _parse_int(ops[0]) & 0xFF
            elif len(ops) > 1:
                raise AssemblyError("BAR.SYNC takes at most 1 operand (barrier_id)")

        elif base_mnem in ("TMA.LOAD", "TMA.STORE"):
            if len(ops) not in (2, 3):
                raise AssemblyError(f"{base_mnem} expects 2 or 3 operands: dst, src[, coord]")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            imm24 = _parse_tma_coord(ops[2]) if len(ops) == 3 else 0

        elif base_mnem in ("MMA.MXFP4", "MMA.BF16"):
            if len(ops) != 3:
                raise AssemblyError(f"{base_mnem} expects 3 operands: dst, srcA, srcB")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            src2 = encode_reg(ops[2])

        elif base_mnem == "TE.QUANT":
            if len(ops) not in (2, 3):
                raise AssemblyError("TE.QUANT expects 2 or 3 operands: dst, src[, block_size]")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            block_size = _parse_int(ops[2]) if len(ops) == 3 else 32
            imm24 = block_size & 0xFF

        elif base_mnem in ("VADD.F32", "VMUL.F32", "VSUB.F32"):
            if len(ops) != 3:
                raise AssemblyError(f"{base_mnem} expects 3 operands: dst, src1, src2|#imm")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            if ops[2].startswith("#"):
                flags |= FLAG_IMM
                imm24 = float_to_bf16(float(ops[2][1:].strip()))
            else:
                src2 = encode_reg(ops[2])

        elif base_mnem == "SOFTMAX.ROW":
            if len(ops) not in (2, 3):
                raise AssemblyError("SOFTMAX.ROW expects 2 or 3 operands: dst, src[, causal]")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            if len(ops) == 3:
                imm24 = _parse_int(ops[2]) & 0x1

        elif base_mnem == "ACT.SILU":
            if len(ops) != 2:
                raise AssemblyError("ACT.SILU expects 2 operands: dst, src")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])

        elif base_mnem == "D2D.SEND":
            if len(ops) not in (2, 3, 4):
                raise AssemblyError("D2D.SEND expects 2 to 4 operands: dst, src[, die_id[, flits]]")
            dst = encode_reg(ops[0])
            src1 = encode_reg(ops[1])
            die_id = 1
            flits = 0
            if len(ops) >= 3:
                tok = ops[2].strip()
                if tok.lower().startswith("die="):
                    die_id = int(tok.split("=", 1)[1], 0)
                else:
                    die_id = _parse_int(tok)
            if len(ops) == 4:
                tok = ops[3].strip()
                if tok.lower().startswith("flits="):
                    flits = int(tok.split("=", 1)[1], 0)
                else:
                    flits = _parse_int(tok)
            imm24 = ((flits & 0xFFFF) << 8) | (die_id & 0xF)

        elif base_mnem == "LOOP.DEC":
            if len(ops) != 2:
                raise AssemblyError("LOOP.DEC expects 2 operands: Rd, label (or LOOP.DEC.INIT Rd, #N)")
            dst = encode_reg(ops[0])
            if flags & FLAG_IMM:
                count = _parse_int(ops[1])
                if not (0 <= count <= 0xFFFF):
                    raise AssemblyError(f"LOOP.DEC.INIT count out of 16-bit range: {count}")
                imm24 = count & 0xFFFF
            else:
                imm24 = _resolve_target_pc(ops[1], labels)

        elif base_mnem == "BNEZ":
            if flags & FLAG_IMM:
                # JMP label pseudo-op
                if len(ops) != 1:
                    raise AssemblyError("JMP expects 1 operand: target_label")
                imm24 = _resolve_target_pc(ops[0], labels)
            else:
                if len(ops) != 2:
                    raise AssemblyError("BNEZ expects 2 operands: Rs1, target_label")
                src1 = encode_reg(ops[0])
                imm24 = _resolve_target_pc(ops[1], labels)

        return encode_instruction(opcode, dst, src1, src2, flags, imm24)
    except AssemblyError as exc:
        prefix = f"Line {line_no}: " if line_no else ""
        raise AssemblyError(f"{prefix}{exc}") from exc


def _first_pass(source: str) -> Tuple[Dict[str, int], List[Tuple[int, str]], List[LintDiagnostic]]:
    """Pass 1: Collect symbolic labels -> PC mappings and detect duplicate labels."""
    labels: Dict[str, int] = {}
    items: List[Tuple[int, str]] = []
    diags: List[LintDiagnostic] = []
    pc = 0

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        stripped = _strip_comments(raw_line)
        if not stripped:
            continue
        while ":" in stripped:
            before, after = stripped.split(":", 1)
            lbl = before.strip()
            if _LABEL_RE.match(lbl):
                if lbl in labels:
                    diags.append(
                        LintDiagnostic(
                            line_no, "ERROR", "DUPLICATE_LABEL",
                            f"Label '{lbl}' already defined at PC={labels[lbl]}",
                        )
                    )
                else:
                    labels[lbl] = pc
                stripped = after.strip()
            else:
                break
        if stripped:
            items.append((line_no, stripped))
            pc += 1

    return labels, items, diags


def assemble(source: str) -> List[int]:
    """Two-pass CUNEI v2.0 assembler with symbolic label resolution."""
    labels, items, diags = _first_pass(source)
    for d in diags:
        if d.severity == "ERROR":
            raise AssemblyError(f"Line {d.line_no}: {d.message}")

    words: List[int] = []
    for line_no, inst_str in items:
        word = assemble_line(inst_str, line_no=line_no, labels=labels)
        if word is not None:
            words.append(word)
    return words


def assemble_file(path: str | Path) -> List[int]:
    """Read and assemble a .cunei file."""
    return assemble(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Static Analyzer / Linter
# ---------------------------------------------------------------------------
def lint_program(source: str) -> List[LintDiagnostic]:
    """
    Static analyzer for CUNEI v2.0 programs.
    Checks duplicate/undefined labels, register namespace contracts, branch target bounds,
    and missing HALT.
    """
    labels, items, diags = _first_pass(source)
    num_insts = len(items)
    has_halt = False

    for line_no, inst_str in items:
        try:
            word = assemble_line(inst_str, line_no=line_no, labels=labels)
        except AssemblyError as exc:
            code = "UNDEFINED_LABEL" if "Undefined label" in str(exc) else "SYNTAX_ERROR"
            diags.append(LintDiagnostic(line_no, "ERROR", code, str(exc)))
            continue

        if word is None:
            continue
        d = decode_instruction(word)
        mnem = d.mnemonic

        if mnem == "HALT":
            has_halt = True

        elif mnem == "TMA.LOAD":
            if reg_namespace(d.dst) not in ("S", "T", "R"):
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TMA.LOAD dst '{decode_reg(d.dst)}' must be SMEM (S*), TMEM (T*), or RF (R*)",
                    )
                )
            if reg_namespace(d.src1) != "G":
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TMA.LOAD src '{decode_reg(d.src1)}' must be Global HBM descriptor (G*)",
                    )
                )

        elif mnem == "TMA.STORE":
            if reg_namespace(d.dst) != "G":
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TMA.STORE dst '{decode_reg(d.dst)}' must be Global HBM descriptor (G*)",
                    )
                )
            if reg_namespace(d.src1) not in ("S", "T", "R", "Q"):
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TMA.STORE src '{decode_reg(d.src1)}' must be S*, T*, R*, or Q*",
                    )
                )

        elif mnem == "TE.QUANT":
            if reg_namespace(d.dst) != "Q":
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TE.QUANT dst '{decode_reg(d.dst)}' must be MXFP4 tile (Q*)",
                    )
                )
            if reg_namespace(d.src1) not in ("S", "T", "R"):
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"TE.QUANT src '{decode_reg(d.src1)}' must be S*, T*, or R*",
                    )
                )

        elif mnem == "LOOP.DEC":
            if reg_namespace(d.dst) == "G":
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "REG_NAMESPACE",
                        f"LOOP.DEC counter '{decode_reg(d.dst)}' cannot be Global descriptor (G*)",
                    )
                )
            if not (d.flags & FLAG_IMM) and d.imm24 >= num_insts:
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "BRANCH_OUT_OF_BOUNDS",
                        f"LOOP.DEC target PC={d.imm24} exceeds program length ({num_insts})",
                    )
                )

        elif mnem == "BNEZ":
            if d.imm24 >= num_insts:
                diags.append(
                    LintDiagnostic(
                        line_no, "ERROR", "BRANCH_OUT_OF_BOUNDS",
                        f"Branch target PC={d.imm24} exceeds program length ({num_insts})",
                    )
                )

    if num_insts > 0 and not has_halt:
        diags.append(
            LintDiagnostic(0, "ERROR", "MISSING_HALT", "Program has no HALT instruction")
        )
    return diags


# ---------------------------------------------------------------------------
# Disassembler
# ---------------------------------------------------------------------------
def disassemble_word(word: int) -> str:
    """Disassemble a single 64-bit CUNEI v2.0 word into canonical assembly text."""
    d = decode_instruction(word)
    if not d.is_valid:
        return f".word 0x{d.word:016X} ; {d.mnemonic}"

    mnem = d.mnemonic
    if mnem in ("NOP", "HALT"):
        return mnem

    if mnem == "BAR.SYNC":
        return f"BAR.SYNC {d.imm24 & 0xFF}"

    if mnem in ("TMA.LOAD", "TMA.STORE"):
        if d.flags & FLAG_ASYNC:
            mnem += ".ASYNC"
        row = (d.imm24 >> 12) & 0xFFF
        col = d.imm24 & 0xFFF
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, [{row}, {col}]"

    if mnem in ("MMA.MXFP4", "MMA.BF16"):
        if d.flags & FLAG_TRANS_B:
            mnem += ".NT"
        if d.flags & FLAG_ZERO_ACC:
            mnem += ".ZERO"
        if d.flags & FLAG_SPARSE:
            mnem += ".SPARSE"
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, {decode_reg(d.src2)}"

    if mnem == "TE.QUANT":
        if d.flags & FLAG_HADAMARD:
            mnem += ".HAD"
        if d.flags & FLAG_HALF_SCALE:
            mnem += ".HS"
        bsize = d.imm24 & 0xFF
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, {bsize}"

    if mnem in ("VADD.F32", "VMUL.F32", "VSUB.F32"):
        if d.flags & FLAG_IMM:
            val = bf16_to_float(d.imm24 & 0xFFFF)
            return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, #{val:g}"
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, {decode_reg(d.src2)}"

    if mnem == "SOFTMAX.ROW":
        if d.imm24 & 0x1:
            mnem += ".CAUSAL"
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}"

    if mnem == "ACT.SILU":
        return f"ACT.SILU {decode_reg(d.dst)}, {decode_reg(d.src1)}"

    if mnem == "D2D.SEND":
        if d.flags & FLAG_ASYNC:
            mnem += ".ASYNC"
        die_id = d.imm24 & 0xF
        flits = (d.imm24 >> 8) & 0xFFFF
        if flits:
            return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, {die_id}, {flits}"
        return f"{mnem} {decode_reg(d.dst)}, {decode_reg(d.src1)}, {die_id}"

    if mnem == "LOOP.DEC":
        if d.flags & FLAG_IMM:
            return f"LOOP.DEC.INIT {decode_reg(d.dst)}, #{d.imm24 & 0xFFFF}"
        return f"LOOP.DEC {decode_reg(d.dst)}, {d.imm24 & 0xFF}"

    if mnem == "BNEZ":
        if d.flags & FLAG_IMM:
            return f"JMP {d.imm24 & 0xFF}"
        return f"BNEZ {decode_reg(d.src1)}, {d.imm24 & 0xFF}"

    return f".word 0x{d.word:016X}"


def disassemble(words: List[int]) -> str:
    """Disassemble a sequence of 64-bit CUNEI words."""
    return "\n".join(disassemble_word(w) for w in words)


def main() -> int:
    args = sys.argv[1:]
    check_only = False
    if "--check" in args:
        check_only = True
        args = [a for a in args if a != "--check"]
    if not args:
        print("Usage: python3 isa/assembler.py [--check] <kernel.cunei>")
        return 1
    path = Path(args[0])
    source = path.read_text(encoding="utf-8")
    diags = lint_program(source)
    if check_only:
        if diags:
            for d in diags:
                print(d)
            return 1
        print(f"OK: {path} passed CUNEI v2.0 static lint (0 errors)")
        return 0
    if diags:
        for d in diags:
            print(d, file=sys.stderr)
    words = assemble(source)
    print(f"; Assembled {path} ({len(words)} instructions, {len(words) * 8} bytes)")
    for pc, w in enumerate(words):
        print(f"  {pc:04d}: 0x{w:016X}   {disassemble_word(w)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
