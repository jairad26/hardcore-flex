# ============================================================================
# HARDCORE/FLEX — Top-Level Makefile
# ============================================================================
# Targets:
#   make sim-all         Run all cocotb testbenches
#   make sim-systolic    Run systolic array tests only
#   make sim-attention   Run attention engine tests only
#   make sim-router      Run expert router tests only
#   make sim-top         Run zone_a_top integration tests
#   make lint            Lint all Verilog with Verilator (if installed)
#   make synth           Quick synthesis area estimate with Yosys (if installed)
#   make clean           Remove all simulation artifacts
# ============================================================================

SHELL := /bin/bash

RTL_DIR   := rtl
TB_DIR    := tb
SIM_DIR   := sim
WAVE_DIR  := sim/wave

VERILOG_SOURCES := $(wildcard $(RTL_DIR)/common/*.vh) \
                   $(wildcard $(RTL_DIR)/zone_a/*.v) \
                   $(wildcard $(RTL_DIR)/axi/*.v) \
                   $(wildcard $(RTL_DIR)/compression/*.v)

.PHONY: sim-all sim-systolic sim-attention sim-router sim-top sim-turboquant lint synth clean help

help:
	@echo "HARDCORE/FLEX Build System"
	@echo "========================="
	@echo "  make sim-all         Run all cocotb testbenches"
	@echo "  make sim-systolic    Run systolic array tests"
	@echo "  make sim-attention   Run attention engine tests"
	@echo "  make sim-turboquant  Run TurboQuant decoder tests"
	@echo "  make sim-router      Run expert router tests"
	@echo "  make sim-top         Run zone_a_top integration tests"
	@echo "  make lint            Verilator lint check"
	@echo "  make synth           Yosys quick synthesis"
	@echo "  make clean           Remove sim artifacts"

sim-all: sim-systolic sim-attention sim-turboquant sim-router sim-top
	@echo "=== All tests complete ==="

sim-systolic:
	@echo "=== Systolic Array Tests ==="
	$(MAKE) -C $(TB_DIR)/test_systolic_array

sim-attention:
	@echo "=== Attention Engine Tests ==="
	$(MAKE) -C $(TB_DIR)/test_attention_engine

sim-turboquant:
	@echo "=== TurboQuant Decoder Tests ==="
	$(MAKE) -C $(TB_DIR)/test_turboquant_decoder

sim-router:
	@echo "=== Expert Router Tests ==="
	$(MAKE) -C $(TB_DIR)/test_expert_router

sim-top:
	@echo "=== Zone A Top Integration Tests ==="
	$(MAKE) -C $(TB_DIR)/test_zone_a_top

lint:
	@echo "=== Verilator Lint ==="
	verilator --lint-only -Wall \
		-I$(RTL_DIR) \
		$(RTL_DIR)/zone_a/zone_a_top.v \
		$(RTL_DIR)/zone_a/systolic_array.v \
		$(RTL_DIR)/zone_a/processing_element.v \
		$(RTL_DIR)/zone_a/attention_engine.v \
		$(RTL_DIR)/zone_a/expert_router.v \
		$(RTL_DIR)/zone_a/softmax.v \
		$(RTL_DIR)/zone_a/rmsnorm.v \
		$(RTL_DIR)/zone_a/activation.v \
		$(RTL_DIR)/axi/axi_lite_regs.v \
		$(RTL_DIR)/axi/axi_stream_adapter.v \
		|| echo "Verilator not installed or lint found warnings"

synth:
	@echo "=== Yosys Quick Synthesis ==="
	yosys -p "\
		read_verilog -I$(RTL_DIR) \
			$(RTL_DIR)/zone_a/processing_element.v \
			$(RTL_DIR)/zone_a/systolic_array.v; \
		synth -top systolic_array; \
		stat" \
		|| echo "Yosys not installed"

clean:
	@echo "=== Cleaning ==="
	rm -rf $(WAVE_DIR)/*.vcd $(WAVE_DIR)/*.fst
	$(MAKE) -C $(TB_DIR)/test_systolic_array clean 2>/dev/null || true
	$(MAKE) -C $(TB_DIR)/test_attention_engine clean 2>/dev/null || true
	$(MAKE) -C $(TB_DIR)/test_turboquant_decoder clean 2>/dev/null || true
	$(MAKE) -C $(TB_DIR)/test_expert_router clean 2>/dev/null || true
	$(MAKE) -C $(TB_DIR)/test_zone_a_top clean 2>/dev/null || true
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "results.xml" -delete 2>/dev/null || true
	@echo "Clean complete"
