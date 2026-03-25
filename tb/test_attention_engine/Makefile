TOPLEVEL_LANG = verilog
VERILOG_SOURCES = \
    $(PWD)/../../rtl/common/hardcore_flex_defs.vh \
    $(PWD)/../../rtl/zone_a/softmax.v \
    $(PWD)/../../rtl/compression/turboquant_decoder.v \
    $(PWD)/../../rtl/zone_a/attention_engine.v

TOPLEVEL = attention_engine
MODULE = test_attention_engine

SIM ?= icarus

COMPILE_ARGS += -I$(PWD)/../../
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps

export PYTHONPATH := $(PWD)/..:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
