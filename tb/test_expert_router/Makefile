TOPLEVEL_LANG = verilog
VERILOG_SOURCES = \
    $(PWD)/../../rtl/common/hardcore_flex_defs.vh \
    $(PWD)/../../rtl/zone_a/softmax.v \
    $(PWD)/../../rtl/zone_a/expert_router.v

TOPLEVEL = expert_router
MODULE = test_expert_router

SIM ?= icarus

COMPILE_ARGS += -I$(PWD)/../../
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps

export PYTHONPATH := $(PWD)/..:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
