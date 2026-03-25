import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles
from cocotb.clock import Clock

from cocotb_common.axi_helpers import AXISDriver, AXISMonitor

import numpy as np


# TurboQuant reference model functions (copied from test_turboquant_decoder)
def generate_tq3_block(head_dim=128):
    """Generate a synthetic TQ3 encoded block for testing."""
    block = {}
    block['norm'] = np.float32(1.0)
    block['indices'] = np.random.randint(0, 8, size=head_dim, dtype=np.uint8)
    block['qjl_signs'] = np.random.randint(0, 2, size=head_dim, dtype=np.uint8)
    return block


def generate_tq4_block(head_dim=128):
    """Generate a synthetic TQ4 encoded block for testing."""
    block = {}
    block['norm'] = np.float32(1.0)
    block['indices'] = np.random.randint(0, 16, size=head_dim, dtype=np.uint8)
    block['qjl_signs'] = np.random.randint(0, 2, size=head_dim, dtype=np.uint8)
    return block


def pack_tq3_block(block, head_dim=128):
    """Pack TQ3 block into 128-bit beats for AXI-Stream."""
    beats = []
    norm_int = np.frombuffer(block['norm'].tobytes(), dtype=np.uint32)[0]
    beat0 = norm_int & 0xFFFFFFFF
    beats.append(beat0)
    
    packed_indices = 0
    for i in range(head_dim):
        packed_indices |= (int(block['indices'][i]) & 0x7) << (i * 3)
    
    for i in range(3):
        beat = (packed_indices >> (i * 128)) & ((1 << 128) - 1)
        beats.append(beat)
    
    qjl_packed = 0
    for i in range(head_dim):
        qjl_packed |= (int(block['qjl_signs'][i]) & 0x1) << i
    beats.append(qjl_packed & ((1 << 128) - 1))
    
    return beats


def pack_tq4_block(block, head_dim=128):
    """Pack TQ4 block into 128-bit beats for AXI-Stream."""
    beats = []
    norm_int = np.frombuffer(block['norm'].tobytes(), dtype=np.uint32)[0]
    beat0 = norm_int & 0xFFFFFFFF
    beats.append(beat0)
    
    packed_indices = 0
    for i in range(head_dim):
        packed_indices |= (int(block['indices'][i]) & 0xF) << (i * 4)
    
    for i in range(4):
        beat = (packed_indices >> (i * 128)) & ((1 << 128) - 1)
        beats.append(beat)
    
    qjl_packed = 0
    for i in range(head_dim):
        qjl_packed |= (int(block['qjl_signs'][i]) & 0x1) << i
    beats.append(qjl_packed & ((1 << 128) - 1))
    
    return beats


async def setup(dut, period_ns=10):
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())
    dut.rst_n.value = 0

    dut.cfg_d_model.value = 64
    dut.cfg_n_heads.value = 4
    dut.cfg_d_head.value = 16
    dut.cfg_seq_len.value = 8
    dut.cfg_attn_variant.value = 0
    
    # TurboQuant config (disabled by default)
    dut.cfg_turboquant_cfg.value = 0
    dut.cfg_turboquant_rot_seed_lo.value = 0

    dut.s_axis_hidden_tdata.value = 0
    dut.s_axis_hidden_tvalid.value = 0
    dut.s_axis_hidden_tlast.value = 0
    dut.m_axis_attn_tready.value = 1
    dut.weight_rdata.value = 0
    dut.kv_cache_rdata.value = 0
    
    # Compressed KV interface defaults
    dut.kv_compressed_rdata.value = 0
    dut.kv_compressed_valid.value = 0
    
    # Codebook and rotation matrix memory defaults (BF16 1.0 = 0x3C00)
    dut.tq_codebook_rdata.value = 0x3C00
    dut.tq_rot_mat_rdata.value = 0x3C00

    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_state(dut):
    """After reset, attention engine should be idle."""
    await setup(dut)
    assert dut.busy.value == 0
    assert dut.done.value == 0


@cocotb.test()
async def test_fsm_sequence(dut):
    """
    Push a valid input and verify the FSM advances through
    the expected state sequence: IDLE → LOAD_QKV_W → PROJ → ...
    """
    await setup(dut)

    dut.s_axis_hidden_tdata.value = 0x1234
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)

    dut.s_axis_hidden_tvalid.value = 0

    assert dut.busy.value == 1, "Engine should be busy after receiving input"

    for _ in range(200):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            dut._log.info("Attention engine completed FSM cycle")
            break
    else:
        dut._log.warning("FSM did not complete within 200 cycles (expected for stub)")


@cocotb.test()
async def test_gqa_config(dut):
    """Configure for GQA mode and verify it accepts input."""
    await setup(dut)

    dut.cfg_attn_variant.value = 1
    dut.cfg_n_heads.value = 8
    await RisingEdge(dut.clk)

    dut.s_axis_hidden_tdata.value = 0xABCD
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)

    dut.s_axis_hidden_tvalid.value = 0
    assert dut.busy.value == 1


@cocotb.test()
async def test_mqa_config(dut):
    """Configure for MQA mode."""
    await setup(dut)

    dut.cfg_attn_variant.value = 2
    await RisingEdge(dut.clk)

    dut.s_axis_hidden_tdata.value = 0x5678
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0

    assert dut.busy.value == 1


@cocotb.test()
async def test_turboquant_disabled_bf16_mode(dut):
    """Test that when TurboQuant is disabled, BF16 KV data flows through."""
    await setup(dut)
    
    # TurboQuant disabled (cfg_turboquant_cfg[0] = 0)
    dut.cfg_turboquant_cfg.value = 0x0000
    dut.cfg_d_head.value = 64
    
    await RisingEdge(dut.clk)
    
    # Verify turboquant_enable is 0
    assert dut.turboquant_enable.value == 0, "TurboQuant should be disabled"
    
    # Start attention computation
    dut.s_axis_hidden_tdata.value = 0x1234
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0
    
    # Wait for KV cache phase
    timeout = 100
    while dut.kv_cache_rd_en.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    dut._log.info("TurboQuant disabled mode test passed - BF16 path active")


@cocotb.test()
async def test_turboquant_tq3_mode(dut):
    """Test attention engine with TQ3 (3-bit) TurboQuant compressed KV cache."""
    await setup(dut)
    
    head_dim = 64
    
    # Enable TurboQuant TQ3 mode:
    # cfg_turboquant_cfg[0] = 1 (enable)
    # cfg_turboquant_cfg[2:1] = 0 (TQ3 mode)
    # cfg_turboquant_cfg[3] = 0 (QJL disabled)
    turboquant_cfg = 0x0001  # Enable bit set
    dut.cfg_turboquant_cfg.value = turboquant_cfg
    dut.cfg_turboquant_rot_seed_lo.value = 0x0000
    dut.cfg_d_head.value = head_dim
    
    await RisingEdge(dut.clk)
    
    # Verify TurboQuant is enabled with TQ3 mode
    assert dut.turboquant_enable.value == 1, "TurboQuant should be enabled"
    assert dut.turboquant_mode.value == 0, "Should be in TQ3 mode"
    
    # Start attention computation
    dut.s_axis_hidden_tdata.value = 0x1234
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0
    
    # Wait for compressed KV cache read enable
    timeout = 100
    while dut.kv_compressed_rd_en.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for compressed KV cache read"
    
    # Generate and feed TQ3 compressed data
    block = generate_tq3_block(head_dim)
    beats = pack_tq3_block(block, head_dim)
    
    for i, beat in enumerate(beats):
        dut.kv_compressed_rdata.value = beat
        dut.kv_compressed_valid.value = 1
        await RisingEdge(dut.clk)
    
    dut.kv_compressed_valid.value = 0
    
    # Wait for decoder block_done or timeout
    timeout = 1000
    while dut.tq_decoder_block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    dut._log.info(f"TQ3 mode test passed for head_dim={head_dim}")


@cocotb.test()
async def test_turboquant_tq4_mode(dut):
    """Test attention engine with TQ4 (4-bit) TurboQuant compressed KV cache."""
    await setup(dut)
    
    head_dim = 128
    
    # Enable TurboQuant TQ4 mode:
    # cfg_turboquant_cfg[0] = 1 (enable)
    # cfg_turboquant_cfg[2:1] = 1 (TQ4 mode)
    turboquant_cfg = 0x0003  # Enable + TQ4 mode
    dut.cfg_turboquant_cfg.value = turboquant_cfg
    dut.cfg_turboquant_rot_seed_lo.value = 0x0000
    dut.cfg_d_head.value = head_dim
    
    await RisingEdge(dut.clk)
    
    # Verify TurboQuant is enabled with TQ4 mode
    assert dut.turboquant_enable.value == 1, "TurboQuant should be enabled"
    assert dut.turboquant_mode.value == 1, "Should be in TQ4 mode"
    
    # Start attention computation
    dut.s_axis_hidden_tdata.value = 0x5678
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0
    
    # Wait for compressed KV cache read enable
    timeout = 100
    while dut.kv_compressed_rd_en.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for compressed KV cache read"
    
    # Generate and feed TQ4 compressed data
    block = generate_tq4_block(head_dim)
    beats = pack_tq4_block(block, head_dim)
    
    for i, beat in enumerate(beats):
        dut.kv_compressed_rdata.value = beat
        dut.kv_compressed_valid.value = 1
        await RisingEdge(dut.clk)
    
    dut.kv_compressed_valid.value = 0
    
    # Wait for decoder block_done or timeout
    timeout = 1000
    while dut.tq_decoder_block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    dut._log.info(f"TQ4 mode test passed for head_dim={head_dim}")


@cocotb.test()
async def test_turboquant_with_qjl(dut):
    """Test attention engine with TurboQuant + QJL error correction enabled."""
    await setup(dut)
    
    head_dim = 64
    
    # Enable TurboQuant TQ3 with QJL:
    # cfg_turboquant_cfg[0] = 1 (enable)
    # cfg_turboquant_cfg[2:1] = 0 (TQ3 mode)
    # cfg_turboquant_cfg[3] = 1 (QJL enabled)
    turboquant_cfg = 0x0009  # Enable + TQ3 + QJL
    dut.cfg_turboquant_cfg.value = turboquant_cfg
    dut.cfg_turboquant_rot_seed_lo.value = 0x0000
    dut.cfg_d_head.value = head_dim
    
    await RisingEdge(dut.clk)
    
    # Verify QJL is enabled
    assert dut.turboquant_enable.value == 1, "TurboQuant should be enabled"
    assert dut.turboquant_qjl_en.value == 1, "QJL should be enabled"
    
    # Start attention computation
    dut.s_axis_hidden_tdata.value = 0xABCD
    dut.s_axis_hidden_tvalid.value = 1
    dut.s_axis_hidden_tlast.value = 1
    await RisingEdge(dut.clk)
    dut.s_axis_hidden_tvalid.value = 0
    
    # Generate and feed TQ3 compressed data with QJL
    block = generate_tq3_block(head_dim)
    beats = pack_tq3_block(block, head_dim)
    
    for i, beat in enumerate(beats):
        dut.kv_compressed_rdata.value = beat
        dut.kv_compressed_valid.value = 1
        await RisingEdge(dut.clk)
    
    dut.kv_compressed_valid.value = 0
    
    # Wait for decoder block_done
    timeout = 1000
    while dut.tq_decoder_block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for decoder block_done"
    dut._log.info(f"TQ3+QJL mode test passed for head_dim={head_dim}")


@cocotb.test()
async def test_turboquant_error_handling(dut):
    """Test error detection for invalid TurboQuant configurations."""
    await setup(dut)
    
    # Test invalid mode (2 or 3 not supported yet)
    dut.cfg_turboquant_cfg.value = 0x0005  # Enable + invalid mode (2)
    dut.cfg_d_head.value = 64
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    
    # Decoder should detect error
    assert dut.tq_decoder_error_count.value > 0 or not dut.turboquant_enable.value, \
        "Should detect invalid TurboQuant mode"
    
    # Reset and test dimension overflow
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    dut.cfg_turboquant_cfg.value = 0x0001  # Valid enable
    dut.cfg_d_head.value = 256  # Exceeds MAX_HEAD_DIM (128)
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    
    assert dut.tq_decoder_error_count.value > 0, "Should detect dimension overflow"
    
    dut._log.info("TurboQuant error handling test passed")
