#!/usr/bin/env bash
# =============================================================================
# ENKI-1 (NAM) Yosys SAT Formal Equivalence Proof
# File: synth/run_formal_equiv.sh
#
# Mathematically proves via Yosys SAT solver (`equiv_make` -> `equiv_simple` ->
# `equiv_status -assert`) that the synthesized ASIC gate-level netlist
# `synth/out/netlists/cunei_decoder_gates.v` is 100% functionally equivalent
# to `rtl/sm/cunei_decoder.sv` across ALL 2^65 possible input combinations.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GATE_NETLIST="${1:-synth/out/netlists/cunei_decoder_gates.v}"
LOG_FILE="synth/out/logs/formal_equiv_cunei_decoder.log"
mkdir -p "$(dirname "$LOG_FILE")"

if [[ ! -f "$GATE_NETLIST" ]]; then
    echo "[ERROR] Missing gate netlist: $GATE_NETLIST (run synth/run_yosys_synth.sh first)" >&2
    exit 1
fi

echo "==================================================================="
echo " Yosys SAT Formal Equivalence Proof: cunei_decoder RTL === Gates"
echo "==================================================================="

SCRIPT_FILE="$(mktemp)"
trap 'rm -f "$SCRIPT_FILE"' EXIT

cat <<EOF > "$SCRIPT_FILE"
read_verilog -sv rtl/pkg/enki_pkg.sv rtl/sm/cunei_decoder.sv
hierarchy -check -top cunei_decoder
prep -top cunei_decoder
rename cunei_decoder gold
design -stash gold

read_verilog /usr/share/yosys/simcells.v
read_verilog ${GATE_NETLIST}
hierarchy -check -top cunei_decoder
prep -top cunei_decoder
flatten
rename cunei_decoder gate
design -stash gate

design -copy-from gold -as gold gold
design -copy-from gate -as gate gate
equiv_make gold gate equiv
prep -top equiv
equiv_simple -undef
equiv_status -assert
EOF

yosys -s "$SCRIPT_FILE" > "$LOG_FILE" 2>&1

grep -E "Found [0-9]+ \\\$equiv cells|Of those cells|Equivalence successfully proven" "$LOG_FILE"
echo "[PASS] SAT Formal Equivalence PROVEN: cunei_decoder RTL === ${GATE_NETLIST}"
