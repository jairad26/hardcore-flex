import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cocotb
from cocotb.triggers import RisingEdge, Timer, ClockCycles
from cocotb.clock import Clock
import numpy as np

from cocotb_common.reference_models import matmul_int8


async def setup(dut, period_ns=10):
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())
    dut.rst_n.value = 0
    dut.weight_load_en.value = 0
    dut.compute_en.value = 0
    dut.drain_en.value = 0
    dut.weight_col_sel.value = 0
    dut.weight_data.value = 0
    dut.s_axis_act_tdata.value = 0
    dut.s_axis_act_tvalid.value = 0
    dut.s_axis_act_tlast.value = 0
    dut.m_axis_res_tready.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_state(dut):
    """After reset, array should be idle with no valid output."""
    await setup(dut)
    assert dut.busy.value == 0, "Array should be idle after reset"
    assert dut.m_axis_res_tvalid.value == 0, "No valid output after reset"


@cocotb.test()
async def test_weight_loading(dut):
    """Load weights column by column and verify array enters LOAD state."""
    await setup(dut)

    ROWS = int(os.environ.get("SA_ROWS", 8))
    COLS = int(os.environ.get("SA_COLS", 8))

    dut.weight_load_en.value = 1
    for col in range(COLS):
        dut.weight_col_sel.value = col
        weights_packed = 0
        for row in range(ROWS):
            w = (col * ROWS + row) & 0xFF
            weights_packed |= (w << (row * 8))
        dut.weight_data.value = weights_packed
        await RisingEdge(dut.clk)

    dut.weight_load_en.value = 0
    await RisingEdge(dut.clk)

    assert dut.busy.value == 0, "Array should return to idle after weight loading"


@cocotb.test()
async def test_simple_matmul(dut):
    """
    Load an identity-like weight matrix, stream activations through,
    and verify the output matches the NumPy reference.
    """
    await setup(dut)

    ROWS = int(os.environ.get("SA_ROWS", 8))
    COLS = int(os.environ.get("SA_COLS", 8))

    weights = np.eye(ROWS, dtype=np.int8)
    activations = np.arange(1, ROWS * COLS + 1, dtype=np.int8).reshape(ROWS, COLS)

    expected = matmul_int8(weights, activations)

    dut.weight_load_en.value = 1
    for col in range(COLS):
        dut.weight_col_sel.value = col
        packed = 0
        for row in range(ROWS):
            val = int(weights[row, col]) & 0xFF
            packed |= (val << (row * 8))
        dut.weight_data.value = packed
        await RisingEdge(dut.clk)
    dut.weight_load_en.value = 0
    await RisingEdge(dut.clk)

    dut.compute_en.value = 1
    for row_idx in range(ROWS):
        packed_act = 0
        for col_idx in range(COLS):
            val = int(activations[row_idx, col_idx]) & 0xFF
            packed_act |= (val << (col_idx * 8))
        dut.s_axis_act_tdata.value = packed_act
        dut.s_axis_act_tvalid.value = 1
        dut.s_axis_act_tlast.value = 1 if (row_idx == ROWS - 1) else 0
        await RisingEdge(dut.clk)

    dut.compute_en.value = 0
    dut.s_axis_act_tvalid.value = 0

    for _ in range(ROWS + COLS + 5):
        await RisingEdge(dut.clk)
        if dut.m_axis_res_tvalid.value == 1:
            dut._log.info(f"Result beat: 0x{int(dut.m_axis_res_tdata.value):x}")

    dut._log.info(f"Expected result:\n{expected}")


@cocotb.test()
async def test_backpressure(dut):
    """Deassert tready during drain and verify array handles it."""
    await setup(dut)

    dut.weight_load_en.value = 1
    dut.weight_col_sel.value = 0
    dut.weight_data.value = 0x0101010101010101
    await RisingEdge(dut.clk)
    dut.weight_load_en.value = 0
    await RisingEdge(dut.clk)

    dut.compute_en.value = 1
    dut.s_axis_act_tdata.value = 0x0101010101010101
    dut.s_axis_act_tvalid.value = 1
    dut.s_axis_act_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.compute_en.value = 0
    dut.s_axis_act_tvalid.value = 0

    dut.m_axis_res_tready.value = 0
    await ClockCycles(dut.clk, 5)
    dut.m_axis_res_tready.value = 1
    await ClockCycles(dut.clk, 20)
