import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles, Timer
from cocotb.clock import Clock
from cocotb.result import TestSuccess

import numpy as np


# TurboQuant reference model for verification
def generate_tq3_block(head_dim=128):
    """Generate a synthetic TQ3 encoded block for testing."""
    # TQ3: 3-bit angles, 128 values per block
    # Block format: 4 bytes norm + 48 bytes packed indices
    block = {}
    block['norm'] = np.float32(1.0)  # FP32 norm
    # Generate 3-bit indices (0-7) for angles
    block['indices'] = np.random.randint(0, 8, size=head_dim, dtype=np.uint8)
    # QJL sign bits
    block['qjl_signs'] = np.random.randint(0, 2, size=head_dim, dtype=np.uint8)
    return block


def generate_tq4_block(head_dim=128):
    """Generate a synthetic TQ4 encoded block for testing."""
    # TQ4: 4-bit angles, 128 values per block
    # Block format: 4 bytes norm + 64 bytes packed indices
    block = {}
    block['norm'] = np.float32(1.0)
    # Generate 4-bit indices (0-15) for angles
    block['indices'] = np.random.randint(0, 16, size=head_dim, dtype=np.uint8)
    # QJL sign bits
    block['qjl_signs'] = np.random.randint(0, 2, size=head_dim, dtype=np.uint8)
    return block


def pack_tq3_block(block, head_dim=128):
    """Pack TQ3 block into 128-bit beats for AXI-Stream."""
    beats = []
    
    # Beat 0: Norm (4 bytes) in lower bits
    norm_int = np.frombuffer(block['norm'].tobytes(), dtype=np.uint32)[0]
    beat0 = norm_int & 0xFFFFFFFF
    beats.append(beat0)
    
    # Pack 3-bit indices: 128 values * 3 bits = 384 bits = 3 beats
    packed_indices = 0
    for i in range(head_dim):
        packed_indices |= (int(block['indices'][i]) & 0x7) << (i * 3)
    
    # Split into 3 beats of 128 bits
    for i in range(3):
        beat = (packed_indices >> (i * 128)) & ((1 << 128) - 1)
        beats.append(beat)
    
    # Beat 4: QJL sign bits (128 bits = 16 bytes, fits in lower 128 bits)
    qjl_packed = 0
    for i in range(head_dim):
        qjl_packed |= (int(block['qjl_signs'][i]) & 0x1) << i
    beats.append(qjl_packed & ((1 << 128) - 1))
    
    return beats


def pack_tq4_block(block, head_dim=128):
    """Pack TQ4 block into 128-bit beats for AXI-Stream."""
    beats = []
    
    # Beat 0: Norm
    norm_int = np.frombuffer(block['norm'].tobytes(), dtype=np.uint32)[0]
    beat0 = norm_int & 0xFFFFFFFF
    beats.append(beat0)
    
    # Pack 4-bit indices: 128 values * 4 bits = 512 bits = 4 beats
    packed_indices = 0
    for i in range(head_dim):
        packed_indices |= (int(block['indices'][i]) & 0xF) << (i * 4)
    
    # Split into 4 beats of 128 bits
    for i in range(4):
        beat = (packed_indices >> (i * 128)) & ((1 << 128) - 1)
        beats.append(beat)
    
    # Beat 5: QJL sign bits
    qjl_packed = 0
    for i in range(head_dim):
        qjl_packed |= (int(block['qjl_signs'][i]) & 0x1) << i
    beats.append(qjl_packed & ((1 << 128) - 1))
    
    return beats


async def setup(dut, period_ns=10):
    """Initialize DUT with clock and reset."""
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())
    
    # Reset
    dut.rst_n.value = 0
    
    # Default configuration
    dut.cfg_enable.value = 0
    dut.cfg_quant_mode.value = 0  # TQ3
    dut.cfg_d_head.value = 64
    dut.cfg_use_qjl.value = 0
    dut.cfg_rot_seed.value = 0
    
    # Default inputs
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.s_axis_tkeep.value = 0xFF
    dut.m_axis_tready.value = 1
    
    # Memory interface defaults
    dut.codebook_rdata.value = 0x3C00  # BF16 1.0
    dut.rot_mat_rdata.value = 0x3C00   # BF16 1.0
    
    # Release reset after 5 cycles
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_state(dut):
    """After reset, decoder should be idle."""
    await setup(dut)
    
    assert dut.busy.value == 0, "Decoder should be idle after reset"
    assert dut.block_done.value == 0, "block_done should be low"
    dut._log.info("Reset state test passed")


@cocotb.test()
async def test_tq3_mode(dut):
    """Test TQ3 (3-bit) decompression mode."""
    await setup(dut)
    
    head_dim = 64
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 0  # TQ3
    dut.cfg_d_head.value = head_dim
    dut.cfg_use_qjl.value = 0
    
    await RisingEdge(dut.clk)
    
    # Generate and pack test block
    block = generate_tq3_block(head_dim)
    beats = pack_tq3_block(block, head_dim)
    
    # Send packed beats
    for i, beat in enumerate(beats):
        dut.s_axis_tdata.value = beat
        dut.s_axis_tvalid.value = 1
        dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
        
        await RisingEdge(dut.clk)
        while dut.s_axis_tready.value == 0:
            await RisingEdge(dut.clk)
    
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    
    # Wait for decompression to complete
    timeout = 1000
    while dut.block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for block_done"
    assert dut.block_done.value == 1, "block_done should be asserted"
    
    dut._log.info(f"TQ3 mode test passed for head_dim={head_dim}")


@cocotb.test()
async def test_tq4_mode(dut):
    """Test TQ4 (4-bit) decompression mode."""
    await setup(dut)
    
    head_dim = 128
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 1  # TQ4
    dut.cfg_d_head.value = head_dim
    dut.cfg_use_qjl.value = 0
    
    await RisingEdge(dut.clk)
    
    # Generate and pack test block
    block = generate_tq4_block(head_dim)
    beats = pack_tq4_block(block, head_dim)
    
    # Send packed beats
    for i, beat in enumerate(beats):
        dut.s_axis_tdata.value = beat
        dut.s_axis_tvalid.value = 1
        dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
        
        await RisingEdge(dut.clk)
        while dut.s_axis_tready.value == 0:
            await RisingEdge(dut.clk)
    
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    
    # Wait for decompression to complete
    timeout = 1000
    while dut.block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for block_done"
    assert dut.block_done.value == 1, "block_done should be asserted"
    
    dut._log.info(f"TQ4 mode test passed for head_dim={head_dim}")


@cocotb.test()
async def test_qjl_correction(dut):
    """Test with QJL 1-bit error correction enabled."""
    await setup(dut)
    
    head_dim = 64
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 0  # TQ3
    dut.cfg_d_head.value = head_dim
    dut.cfg_use_qjl.value = 1     # Enable QJL
    
    await RisingEdge(dut.clk)
    
    # Generate and pack test block
    block = generate_tq3_block(head_dim)
    beats = pack_tq3_block(block, head_dim)
    
    # Send packed beats
    for i, beat in enumerate(beats):
        dut.s_axis_tdata.value = beat
        dut.s_axis_tvalid.value = 1
        dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
        
        await RisingEdge(dut.clk)
        while dut.s_axis_tready.value == 0:
            await RisingEdge(dut.clk)
    
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    
    # Wait for decompression
    timeout = 1000
    while dut.block_done.value == 0 and timeout > 0:
        await RisingEdge(dut.clk)
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for block_done"
    dut._log.info(f"QJL correction test passed for head_dim={head_dim}")


@cocotb.test()
async def test_multiple_blocks(dut):
    """Test processing multiple consecutive blocks."""
    await setup(dut)
    
    head_dim = 64
    num_blocks = 3
    
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 0  # TQ3
    dut.cfg_d_head.value = head_dim
    dut.cfg_use_qjl.value = 0
    
    await RisingEdge(dut.clk)
    
    for block_idx in range(num_blocks):
        # Generate block
        block = generate_tq3_block(head_dim)
        beats = pack_tq3_block(block, head_dim)
        
        # Send beats
        for i, beat in enumerate(beats):
            dut.s_axis_tdata.value = beat
            dut.s_axis_tvalid.value = 1
            dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
            
            await RisingEdge(dut.clk)
            while dut.s_axis_tready.value == 0:
                await RisingEdge(dut.clk)
        
        dut.s_axis_tvalid.value = 0
        
        # Wait for this block to complete
        timeout = 1000
        while dut.block_done.value == 0 and timeout > 0:
            await RisingEdge(dut.clk)
            timeout -= 1
        
        assert timeout > 0, f"Timeout waiting for block {block_idx}"
        await RisingEdge(dut.clk)  # Wait one more cycle
    
    dut._log.info(f"Multiple blocks test passed: {num_blocks} blocks processed")


@cocotb.test()
async def test_error_detection(dut):
    """Test error detection for invalid configurations."""
    await setup(dut)
    
    # Test 1: Invalid quant mode (2 or 3 are reserved/invalid)
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 2  # Invalid mode
    dut.cfg_d_head.value = 64
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    
    assert dut.error_count.value > 0, "Should detect invalid quant mode"
    
    # Reset and test 2: Head dimension too large
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 0  # Valid mode
    dut.cfg_d_head.value = 256  # Exceeds MAX_HEAD_DIM (128)
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    
    assert dut.error_count.value > 0, "Should detect dimension overflow"
    
    dut._log.info("Error detection test passed")


@cocotb.test()
async def test_various_dimensions(dut):
    """Test with various head dimensions."""
    await setup(dut)
    
    dimensions = [32, 64, 96, 128]
    
    for head_dim in dimensions:
        # Reset for each dimension
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 5)
        dut.rst_n.value = 1
        await RisingEdge(dut.clk)
        
        dut.cfg_enable.value = 1
        dut.cfg_quant_mode.value = 0  # TQ3
        dut.cfg_d_head.value = head_dim
        dut.cfg_use_qjl.value = 0
        
        await RisingEdge(dut.clk)
        
        # Generate and send block
        block = generate_tq3_block(head_dim)
        beats = pack_tq3_block(block, head_dim)
        
        for i, beat in enumerate(beats):
            dut.s_axis_tdata.value = beat
            dut.s_axis_tvalid.value = 1
            dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
            
            await RisingEdge(dut.clk)
            while dut.s_axis_tready.value == 0:
                await RisingEdge(dut.clk)
        
        dut.s_axis_tvalid.value = 0
        
        # Wait for completion
        timeout = 1000
        while dut.block_done.value == 0 and timeout > 0:
            await RisingEdge(dut.clk)
            timeout -= 1
        
        assert timeout > 0, f"Timeout for head_dim={head_dim}"
        dut._log.info(f"Dimension {head_dim} test passed")


@cocotb.test()
async def test_output_streaming(dut):
    """Test output streaming with backpressure."""
    await setup(dut)
    
    head_dim = 64
    dut.cfg_enable.value = 1
    dut.cfg_quant_mode.value = 0  # TQ3
    dut.cfg_d_head.value = head_dim
    dut.cfg_use_qjl.value = 0
    
    await RisingEdge(dut.clk)
    
    # Generate and send block
    block = generate_tq3_block(head_dim)
    beats = pack_tq3_block(block, head_dim)
    
    for i, beat in enumerate(beats):
        dut.s_axis_tdata.value = beat
        dut.s_axis_tvalid.value = 1
        dut.s_axis_tlast.value = 1 if i == len(beats) - 1 else 0
        
        await RisingEdge(dut.clk)
        while dut.s_axis_tready.value == 0:
            await RisingEdge(dut.clk)
    
    dut.s_axis_tvalid.value = 0
    
    # Apply backpressure: toggle tready
    output_count = 0
    timeout = 2000
    
    while output_count < head_dim and timeout > 0:
        dut.m_axis_tready.value = (output_count % 3) != 0  # 2/3 ready cycles
        await RisingEdge(dut.clk)
        
        if dut.m_axis_tvalid.value == 1 and dut.m_axis_tready.value == 1:
            output_count += 1
            
            if output_count == head_dim - 1:
                assert dut.m_axis_tlast.value == 1, "tlast should be asserted on final beat"
        
        timeout -= 1
    
    assert timeout > 0, "Timeout waiting for all outputs"
    assert output_count == head_dim, f"Expected {head_dim} outputs, got {output_count}"
    
    dut._log.info(f"Output streaming test passed with backpressure")
