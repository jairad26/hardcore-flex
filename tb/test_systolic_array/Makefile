TOPLEVEL_LANG = verilog
VERILOG_SOURCES = \
    $(PWD)/../../rtl/common/hardcore_flex_defs.vh \
    $(PWD)/../../rtl/zone_a/processing_element.v \
    $(PWD)/../../rtl/zone_a/systolic_array.v

TOPLEVEL = systolic_array
MODULE = test_systolic_array

SIM ?= icarus

COMPILE_ARGS += -I$(PWD)/../../
EXTRA_ARGS += -DSA_ROWS=8 -DSA_COLS=8

COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps

export PYTHONPATH := $(PWD)/..:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
