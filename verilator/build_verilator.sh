#!/usr/bin/env bash
# =============================================================================
# ENKI-1 (NAM) Verilator + g++ Native C++ RTL Simulator Build Script
# File: verilator/build_verilator.sh
# Compiles rtl/top/enki1_soc_top.sv and all RTL dependencies into
# verilator/build/enki1_rtl_sim with VCD tracing enabled.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BUILD_DIR="$REPO_ROOT/verilator/build"
OBJ_DIR="$BUILD_DIR/obj_dir"
rm -rf "$OBJ_DIR"
mkdir -p "$BUILD_DIR" "$OBJ_DIR"

echo "==================================================================="
echo " ENKI-1 Verilator Native C++ RTL Simulator Build"
echo " Tool: $(verilator --version)"
echo " Compiler: $(g++ --version | head -n 1)"
echo "==================================================================="

RTL_FILES=(
    rtl/pkg/enki_pkg.sv
    rtl/sm/cunei_decoder.sv
    rtl/arith/fp32_fma_pipe.sv
    rtl/arith/softmax_row_unit.sv
    rtl/tensor_core/fwht_h32_unit.sv
    rtl/tensor_core/ocp_mx_quantizer.sv
    rtl/tensor_core/mx_tensor_core.sv
    rtl/memory/hbm_controller.sv
    rtl/infra/jtag_dft_pmu.sv
    rtl/infra/axi4_lite_ctrl.sv
    rtl/top/enki1_soc_top.sv
)

for f in "${RTL_FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "[ERROR] Missing RTL file: $f" >&2
        exit 1
    fi
done

# Step 1: Generate C++ model from SystemVerilog RTL with Verilator
verilator \
    --cc --exe --trace \
    -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-BLKSEQ -Wno-LATCH \
    --top-module enki1_soc_top \
    --Mdir "$OBJ_DIR" \
    -o "$BUILD_DIR/enki1_rtl_sim" \
    "${RTL_FILES[@]}" \
    verilator/enki1_sim_main.cpp

# Step 2: Build with make if available, otherwise compile directly with parallel g++
if command -v make >/dev/null 2>&1; then
    make -C "$OBJ_DIR" -f Venki1_soc_top.mk -j "$(nproc)"
else
    VERILATOR_ROOT="${VERILATOR_ROOT:-/usr/share/verilator}"
    CXXFLAGS="-O2 -std=c++17 -DVM_TRACE=1 -DVM_TRACE_VCD=1 -I${OBJ_DIR} -I${VERILATOR_ROOT}/include -I${VERILATOR_ROOT}/include/vltstd"
    CPP_SRCS=(
        "$REPO_ROOT/verilator/enki1_sim_main.cpp"
        "${VERILATOR_ROOT}/include/verilated.cpp"
        "${VERILATOR_ROOT}/include/verilated_vcd_c.cpp"
        "${VERILATOR_ROOT}/include/verilated_threads.cpp"
    )
    for f in "$OBJ_DIR"/*.cpp; do
        [[ "$(basename "$f")" == *"__ALL.cpp" ]] && continue
        CPP_SRCS+=("$f")
    done

    echo "[g++] Compiling ${#CPP_SRCS[@]} C++ translation units with -j$(nproc) ..."
    printf '%s\0' "${CPP_SRCS[@]}" | xargs -0 -I{} -P "$(nproc)" bash -c '
        src="$1"
        obj_dir="$2"
        cxxflags="$3"
        base="$(basename "${src%.cpp}")"
        g++ $cxxflags -c "$src" -o "${obj_dir}/${base}.o"
    ' _ "{}" "$OBJ_DIR" "$CXXFLAGS"

    echo "[g++] Linking $BUILD_DIR/enki1_rtl_sim ..."
    g++ -O2 "$OBJ_DIR"/*.o -pthread -lpthread -latomic -o "$BUILD_DIR/enki1_rtl_sim"
fi

ls -lh "$BUILD_DIR/enki1_rtl_sim"
echo "[OK] Built native Verilator RTL simulator: $BUILD_DIR/enki1_rtl_sim"
