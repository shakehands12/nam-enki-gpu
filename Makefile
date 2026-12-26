# NAM / ENKI GPU Project — Top-Level Build & Verification Makefile
SHELL := /usr/bin/env bash

.PHONY: help test rtl synth verilator demo transformer reports clean

help:
	@echo "NAM / ENKI GPU Project Targets:"
	@echo "  make test        - Run all RTL (Icarus Verilog), ISA, NAM, and Simulator test suites"
	@echo "  make rtl         - Run SystemVerilog RTL testbenches (bash tb/run_rtl_tests.sh)"
	@echo "  make synth       - Run Yosys ASIC gate-level synthesis + post-synthesis GL-Sim + SAT proof"
	@echo "  make verilator   - Build C++ Verilator RTL simulator (verilator/build/enki1_rtl_sim)"
	@echo "  make demo        - Run end-to-end namc -> .cunei -> EnkiVM & Verilator RTL demo (6 kernels)"
	@echo "  make transformer - Run Phase 8 End-to-End Mini-Transformer A/B benchmark on Verilator RTL"
	@echo "  make reports     - Regenerate JSON/MD benchmarks, SVGs, and interactive HTML dashboard"
	@echo "  make clean       - Remove build/generated artifacts listed in .gitignore"

rtl:
	bash tb/run_rtl_tests.sh

synth:
	bash synth/run_yosys_synth.sh

verilator:
	bash verilator/build_verilator.sh

demo:
	python3 nam/demo_end_to_end.py

transformer:
	python3 nam/mini_transformer_silicon.py

reports:
	python3 sim/generate_reports.py
	python3 sim/enki2_cluster_sim.py

test: rtl
	python3 -m unittest discover -s isa/tests -v
	python3 -m unittest discover -s nam/tests -v
	python3 -m unittest discover -s sim/tests -v

clean:
	rm -rf synth/out/netlists synth/out/logs synth/out/*.vvp
	rm -rf verilator/build tb/build nam/out
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.vcd" -o -name "*.vvp" \) -delete
