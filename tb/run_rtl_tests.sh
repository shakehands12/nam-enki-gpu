#!/usr/bin/env bash
# =============================================================================
# ENKI-1 (NAM) RTL Compilation & Self-Checking Testbench Runner
# File: tb/run_rtl_tests.sh
#
# Automatically uses `iverilog -g2012` + `vvp` when installed, `verilator` if
# available, or falls back to `tb/sv_verify.py` (SystemVerilog static structural
# & port linter + spec-alignment checker + bit-exact cycle-accurate verifier).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

RTL_SRCS=(
    "${ROOT_DIR}/rtl/pkg/enki_pkg.sv"
    "${ROOT_DIR}/rtl/arith/fp32_fma_pipe.sv"
    "${ROOT_DIR}/rtl/arith/softmax_row_unit.sv"
    "${ROOT_DIR}/rtl/infra/jtag_dft_pmu.sv"
    "${ROOT_DIR}/rtl/infra/axi4_lite_ctrl.sv"
    "${ROOT_DIR}/rtl/tensor_core/mx_tensor_core.sv"
    "${ROOT_DIR}/rtl/tensor_core/fwht_h32_unit.sv"
    "${ROOT_DIR}/rtl/tensor_core/ocp_mx_quantizer.sv"
    "${ROOT_DIR}/rtl/sm/warp_scheduler.sv"
    "${ROOT_DIR}/rtl/sm/cunei_decoder.sv"
    "${ROOT_DIR}/rtl/sm/streaming_multiprocessor.sv"
    "${ROOT_DIR}/rtl/memory/l2_cache_slice.sv"
    "${ROOT_DIR}/rtl/memory/hbm_controller.sv"
    "${ROOT_DIR}/rtl/interconnect/d2d_bridge.sv"
    "${ROOT_DIR}/rtl/top/enki1_cluster.sv"
    "${ROOT_DIR}/rtl/top/enki1_soc_top.sv"
)

TESTBENCHES=(
    "tb_mx_tensor_core"
    "tb_sm_pipeline"
    "tb_d2d_l2_coherence"
    "tb_enki1_top"
    "tb_hbm_controller"
    "tb_ocp_mx_quantizer"
    "tb_cunei_decoder"
    "tb_fp32_fma"
    "tb_softmax_row"
    "tb_jtag_dft_pmu"
    "tb_enki1_soc"
    "tb_hadamard_quantizer"
)

echo "============================================="
echo " ENKI-1 (NAM) Blackwell-Class GPU RTL Tests"
echo "============================================="

if command -v iverilog >/dev/null 2>&1 && command -v vvp >/dev/null 2>&1; then
    echo "[INFO] Detected Icarus Verilog ($(iverilog -V | head -n 1))"
    mkdir -p "${BUILD_DIR}"
    PASS_SUITES=0
    FAIL_SUITES=0

    for tb in "${TESTBENCHES[@]}"; do
        echo ""
        echo "--- Compiling & Running ${tb} ---"
        if iverilog -g2012 -Wall -s "${tb}" -o "${BUILD_DIR}/${tb}.vvp" "${RTL_SRCS[@]}" "${SCRIPT_DIR}/${tb}.sv"; then
            if vvp "${BUILD_DIR}/${tb}.vvp"; then
                echo "[SUITE PASS] ${tb}"
                PASS_SUITES=$((PASS_SUITES + 1))
            else
                echo "[SUITE FAIL] ${tb} (simulation failure)"
                FAIL_SUITES=$((FAIL_SUITES + 1))
            fi
        else
            echo "[SUITE FAIL] ${tb} (compilation failure)"
            FAIL_SUITES=$((FAIL_SUITES + 1))
        fi
    done

    echo ""
    echo "============================================="
    echo " TOTAL SUITES: PASS=${PASS_SUITES} FAIL=${FAIL_SUITES}"
    echo "============================================="
    [ "${FAIL_SUITES}" -eq 0 ]
elif command -v verilator >/dev/null 2>&1; then
    echo "[INFO] Detected Verilator ($(verilator --version))"
    verilator --lint-only -Wall "${RTL_SRCS[@]}"
    python3 "${SCRIPT_DIR}/sv_verify.py"
else
    echo "[INFO] No native HDL simulator (iverilog/verilator) found in PATH."
    echo "[INFO] Running Python SV structural/port/spec linter + bit-exact cycle-accurate verification..."
    python3 "${SCRIPT_DIR}/sv_verify.py"
fi
