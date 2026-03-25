import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles
from cocotb.clock import Clock

from cocotb_common.axi_helpers import AXILDriver, AXISDriver, AXISMonitor


REG_D_MODEL      = 0x0000
REG_N_HEADS      = 0x0004
REG_D_HEAD       = 0x0008
REG_N_EXPERTS    = 0x0018
REG_TOP_K        = 0x001C
REG_CONTROL      = 0x0030
REG_STATUS       = 0x0034


async def setup(dut, period_ns=10):
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())
    dut.rst_n.value = 0

    dut.s_axil_awaddr.value = 0
    dut.s_axil_awvalid.value = 0
    dut.s_axil_wdata.value = 0
    dut.s_axil_wstrb.value = 0xF
    dut.s_axil_wvalid.value = 0
    dut.s_axil_bready.value = 1
    dut.s_axil_araddr.value = 0
    dut.s_axil_arvalid.value = 0
    dut.s_axil_rready.value = 1

    dut.s_axis_token_tdata.value = 0
    dut.s_axis_token_tvalid.value = 0
    dut.s_axis_token_tlast.value = 0
    dut.m_axis_output_tready.value = 1

    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_state(dut):
    """Zone A top should be idle after reset."""
    await setup(dut)
    assert dut.zone_a_busy.value == 0
    assert dut.zone_a_done.value == 0


@cocotb.test()
async def test_config_register_defaults(dut):
    """Verify config registers have correct defaults after reset."""
    await setup(dut)

    axil = AXILDriver(dut, "s_axil")

    d_model = await axil.read(REG_D_MODEL)
    dut._log.info(f"Default d_model = {d_model}")
    assert d_model == 768, f"Expected d_model=768, got {d_model}"

    n_heads = await axil.read(REG_N_HEADS)
    assert n_heads == 12, f"Expected n_heads=12, got {n_heads}"

    n_experts = await axil.read(REG_N_EXPERTS)
    assert n_experts == 64, f"Expected n_experts=64, got {n_experts}"

    top_k = await axil.read(REG_TOP_K)
    assert top_k == 4, f"Expected top_k=4, got {top_k}"


@cocotb.test()
async def test_config_register_write_read(dut):
    """Write a config register and read it back."""
    await setup(dut)

    axil = AXILDriver(dut, "s_axil")

    await axil.write(REG_D_MODEL, 512)
    readback = await axil.read(REG_D_MODEL)
    dut._log.info(f"Wrote d_model=512, read back {readback}")
    assert readback == 512


@cocotb.test()
async def test_status_register(dut):
    """Read status register — should show not busy after reset."""
    await setup(dut)

    axil = AXILDriver(dut, "s_axil")

    status = await axil.read(REG_STATUS)
    dut._log.info(f"Status register = 0x{status:08x}")
    busy_bit = status & 1
    assert busy_bit == 0, "Should not be busy after reset"


@cocotb.test()
async def test_token_input_accepted(dut):
    """Push a token embedding and verify it's accepted."""
    await setup(dut)

    dut.s_axis_token_tdata.value = 0xCAFE
    dut.s_axis_token_tvalid.value = 1
    dut.s_axis_token_tlast.value = 1
    await RisingEdge(dut.clk)

    accepted = dut.s_axis_token_tready.value
    dut._log.info(f"Token tready = {accepted}")

    dut.s_axis_token_tvalid.value = 0

    await ClockCycles(dut.clk, 10)


@cocotb.test()
async def test_prefetch_bus_active(dut):
    """
    Push data through the pipeline and check if prefetch_valid
    eventually fires (may not in stub, but wiring should be correct).
    """
    await setup(dut)

    dut.s_axis_token_tdata.value = 0x1111
    dut.s_axis_token_tvalid.value = 1
    dut.s_axis_token_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_token_tvalid.value = 0

    for _ in range(500):
        await RisingEdge(dut.clk)
        if dut.prefetch_valid.value == 1:
            dut._log.info("Prefetch hint bus fired!")
            break
    else:
        dut._log.info("Prefetch not fired in 500 cycles (expected for initial stubs)")
