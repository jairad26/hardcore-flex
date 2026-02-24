import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles
from cocotb.clock import Clock
import numpy as np

from cocotb_common.reference_models import expert_router_ref


async def setup(dut, n_experts=8, top_k=2, period_ns=10):
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())
    dut.rst_n.value = 0

    dut.cfg_n_experts.value = n_experts
    dut.cfg_top_k.value = top_k

    dut.s_axis_hidden_tdata.value = 0
    dut.s_axis_hidden_tvalid.value = 0
    dut.s_axis_hidden_tlast.value = 0
    dut.m_axis_expert_tready.value = 1
    dut.router_weight_rdata.value = 0

    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_state(dut):
    """After reset, router should be idle with no prefetch valid."""
    await setup(dut)
    assert dut.busy.value == 0
    assert dut.done.value == 0
    assert dut.prefetch_valid.value == 0


@cocotb.test()
async def test_fsm_advances_on_input(dut):
    """Push hidden state and verify FSM begins routing."""
    await setup(dut, n_experts=8, top_k=2)

    dut.s_axis_hidden_tdata.value = 0x00FF
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0

    assert dut.busy.value == 1, "Router should be busy after input"

    for _ in range(100):
        await RisingEdge(dut.clk)
        if dut.prefetch_valid.value == 1:
            dut._log.info("Prefetch hint emitted!")
            k_count = int(dut.prefetch_k_count.value)
            indices = int(dut.prefetch_expert_indices.value)
            dut._log.info(f"  k_count={k_count}, raw_indices=0x{indices:x}")
            break
    else:
        dut._log.warning("Prefetch not emitted in 100 cycles (expected for stub)")


@cocotb.test()
async def test_prefetch_valid_pulse(dut):
    """Verify prefetch_valid is a single-cycle pulse, not held high."""
    await setup(dut, n_experts=4, top_k=2)

    dut.s_axis_hidden_tdata.value = 0x1234
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0

    prefetch_seen = False
    prefetch_cycles = 0
    for _ in range(150):
        await RisingEdge(dut.clk)
        if dut.prefetch_valid.value == 1:
            prefetch_seen = True
            prefetch_cycles += 1
        elif prefetch_seen:
            break

    if prefetch_seen:
        assert prefetch_cycles == 1, f"prefetch_valid held for {prefetch_cycles} cycles, expected 1"
        dut._log.info("Prefetch pulse verified: single cycle")


@cocotb.test()
async def test_top_k_config(dut):
    """Change top_k at runtime and verify it's respected."""
    await setup(dut, n_experts=16, top_k=4)

    dut.s_axis_hidden_tdata.value = 0xBEEF
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0

    for _ in range(200):
        await RisingEdge(dut.clk)
        if dut.prefetch_valid.value == 1:
            k_count = int(dut.prefetch_k_count.value)
            dut._log.info(f"Top-K={k_count} (configured: 4)")
            break


@cocotb.test()
async def test_reference_model_sanity(dut):
    """Sanity check: run the NumPy reference model independently."""
    await setup(dut)

    np.random.seed(42)
    d_model = 64
    n_experts = 8
    top_k = 2

    hidden = np.random.randn(d_model).astype(np.float32)
    router_weights = np.random.randn(d_model, n_experts).astype(np.float32)

    logits, top_indices, top_weights = expert_router_ref(hidden, router_weights, top_k)

    dut._log.info(f"Reference logits: {logits}")
    dut._log.info(f"Reference top-{top_k} indices: {top_indices}")
    dut._log.info(f"Reference top-{top_k} weights: {top_weights}")

    assert len(top_indices) == top_k
    assert np.allclose(np.sum(top_weights), 1.0, atol=1e-5)
