TOPLEVEL_LANG = verilog
VERILOG_SOURCES = \
    $(PWD)/../../rtl/common/hardcore_flex_defs.vh \
    $(PWD)/../../rtl/compression/turboquant_decoder.v

TOPLEVEL = turboquant_decoder
MODULE = test_turboquant_decoder

SIM ?= icarus

COMPILE_ARGS += -I$(PWD)/../../
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps

export PYTHONPATH := $(PWD)/..:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
