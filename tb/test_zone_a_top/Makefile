TOPLEVEL_LANG = verilog
VERILOG_SOURCES = \
    $(PWD)/../../rtl/common/hardcore_flex_defs.vh \
    $(PWD)/../../rtl/axi/axi_lite_regs.v \
    $(PWD)/../../rtl/zone_a/processing_element.v \
    $(PWD)/../../rtl/zone_a/systolic_array.v \
    $(PWD)/../../rtl/zone_a/softmax.v \
    $(PWD)/../../rtl/zone_a/attention_engine.v \
    $(PWD)/../../rtl/zone_a/expert_router.v \
    $(PWD)/../../rtl/zone_a/rmsnorm.v \
    $(PWD)/../../rtl/zone_a/activation.v \
    $(PWD)/../../rtl/zone_a/zone_a_top.v

TOPLEVEL = zone_a_top
MODULE = test_zone_a_top

SIM ?= icarus

COMPILE_ARGS += -I$(PWD)/../../
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps

export PYTHONPATH := $(PWD)/..:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
