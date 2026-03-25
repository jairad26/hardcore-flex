"""
HARDCORE/FLEX — AXI Bus Functional Models for cocotb

Provides lightweight AXI-Stream and AXI-Lite drivers/monitors
for cocotb testbenches. These model the bus master/slave behavior
needed to exercise the DUT interfaces.
"""

import cocotb
from cocotb.triggers import RisingEdge, Timer
from cocotb.clock import Clock
import struct


# =============================================================================
# Clock & Reset Utilities
# =============================================================================

async def setup_clock(dut, period_ns=10):
    """Start a clock on dut.clk with the given period."""
    clock = Clock(dut.clk, period_ns, units="ns")
    cocotb.start_soon(clock.start())


async def reset_dut(dut, cycles=5):
    """Assert rst_n low for N cycles, then release."""
    dut.rst_n.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


# =============================================================================
# AXI-Stream Driver (Master — pushes data into a slave)
# =============================================================================

class AXISDriver:
    """
    AXI-Stream master driver.
    Pushes data beats into the DUT's slave AXI-Stream port.

    Usage:
        drv = AXISDriver(dut, "s_axis")
        await drv.send([0x01, 0x02, 0x03])
    """

    def __init__(self, dut, prefix):
        """
        Args:
            dut:    cocotb DUT handle
            prefix: signal prefix (e.g., "s_axis" for s_axis_tdata, s_axis_tvalid, ...)
        """
        self.clk    = dut.clk
        self.tdata  = getattr(dut, f"{prefix}_tdata")
        self.tvalid = getattr(dut, f"{prefix}_tvalid")
        self.tready = getattr(dut, f"{prefix}_tready")
        self.tlast  = getattr(dut, f"{prefix}_tlast")

        # Initialize idle
        self.tvalid.value = 0
        self.tdata.value  = 0
        self.tlast.value  = 0

    async def send(self, data_list, inter_beat_delay=0):
        """
        Send a list of data values as AXI-Stream beats.
        Last beat gets tlast=1.

        Args:
            data_list:        list of integer values to send
            inter_beat_delay: optional cycles between beats
        """
        for i, val in enumerate(data_list):
            self.tdata.value  = val
            self.tvalid.value = 1
            self.tlast.value  = 1 if (i == len(data_list) - 1) else 0

            # Wait for handshake (tvalid && tready)
            while True:
                await RisingEdge(self.clk)
                if self.tready.value == 1:
                    break

            # Inter-beat delay
            if inter_beat_delay > 0 and i < len(data_list) - 1:
                self.tvalid.value = 0
                for _ in range(inter_beat_delay):
                    await RisingEdge(self.clk)

        # Deassert after last beat
        self.tvalid.value = 0
        self.tlast.value  = 0

    async def send_beat(self, data, last=False):
        """Send a single AXI-Stream beat."""
        self.tdata.value  = data
        self.tvalid.value = 1
        self.tlast.value  = 1 if last else 0

        while True:
            await RisingEdge(self.clk)
            if self.tready.value == 1:
                break

        self.tvalid.value = 0
        self.tlast.value  = 0


# =============================================================================
# AXI-Stream Monitor (Slave — captures data from a master)
# =============================================================================

class AXISMonitor:
    """
    AXI-Stream slave monitor.
    Captures data beats from the DUT's master AXI-Stream port.

    Usage:
        mon = AXISMonitor(dut, "m_axis")
        data = await mon.receive(expected_count=4)
    """

    def __init__(self, dut, prefix, always_ready=True):
        """
        Args:
            dut:          cocotb DUT handle
            prefix:       signal prefix (e.g., "m_axis")
            always_ready: if True, tready is held high
        """
        self.clk    = dut.clk
        self.tdata  = getattr(dut, f"{prefix}_tdata")
        self.tvalid = getattr(dut, f"{prefix}_tvalid")
        self.tready = getattr(dut, f"{prefix}_tready")
        self.tlast  = getattr(dut, f"{prefix}_tlast")
        self.always_ready = always_ready

        if always_ready:
            self.tready.value = 1

    async def receive(self, expected_count=None, timeout_cycles=10000):
        """
        Receive data beats until tlast or expected_count reached.

        Args:
            expected_count: stop after this many beats (None = wait for tlast)
            timeout_cycles: max cycles before timeout

        Returns:
            list of received integer values
        """
        data = []
        cycles = 0

        while cycles < timeout_cycles:
            await RisingEdge(self.clk)
            cycles += 1

            if self.tvalid.value == 1 and self.tready.value == 1:
                data.append(int(self.tdata.value))

                if self.tlast.value == 1:
                    break
                if expected_count and len(data) >= expected_count:
                    break

        return data


# =============================================================================
# AXI-Lite Driver (for config register writes/reads)
# =============================================================================

class AXILDriver:
    """
    AXI4-Lite master driver for register reads and writes.

    Usage:
        axil = AXILDriver(dut, "s_axil")
        await axil.write(0x0000, 768)   # Set d_model = 768
        val = await axil.read(0x0000)
    """

    def __init__(self, dut, prefix):
        self.clk = dut.clk

        # Write address channel
        self.awaddr  = getattr(dut, f"{prefix}_awaddr")
        self.awvalid = getattr(dut, f"{prefix}_awvalid")
        self.awready = getattr(dut, f"{prefix}_awready")

        # Write data channel
        self.wdata   = getattr(dut, f"{prefix}_wdata")
        self.wstrb   = getattr(dut, f"{prefix}_wstrb")
        self.wvalid  = getattr(dut, f"{prefix}_wvalid")
        self.wready  = getattr(dut, f"{prefix}_wready")

        # Write response channel
        self.bresp   = getattr(dut, f"{prefix}_bresp")
        self.bvalid  = getattr(dut, f"{prefix}_bvalid")
        self.bready  = getattr(dut, f"{prefix}_bready")

        # Read address channel
        self.araddr  = getattr(dut, f"{prefix}_araddr")
        self.arvalid = getattr(dut, f"{prefix}_arvalid")
        self.arready = getattr(dut, f"{prefix}_arready")

        # Read data channel
        self.rdata   = getattr(dut, f"{prefix}_rdata")
        self.rresp   = getattr(dut, f"{prefix}_rresp")
        self.rvalid  = getattr(dut, f"{prefix}_rvalid")
        self.rready  = getattr(dut, f"{prefix}_rready")

        # Initialize all outputs idle
        self.awvalid.value = 0
        self.wvalid.value  = 0
        self.bready.value  = 1
        self.arvalid.value = 0
        self.rready.value  = 1

    async def write(self, addr, data, strb=0xF):
        """
        Perform an AXI-Lite write transaction.

        Args:
            addr: register address
            data: 32-bit data value
            strb: byte lane strobe (default: all lanes)
        """
        # Drive address and data simultaneously
        self.awaddr.value  = addr
        self.awvalid.value = 1
        self.wdata.value   = data
        self.wstrb.value   = strb
        self.wvalid.value  = 1

        # Wait for both address and data accepted
        aw_done = False
        w_done = False
        for _ in range(100):
            await RisingEdge(self.clk)
            if self.awready.value == 1:
                aw_done = True
                self.awvalid.value = 0
            if self.wready.value == 1:
                w_done = True
                self.wvalid.value = 0
            if aw_done and w_done:
                break

        # Wait for write response
        for _ in range(100):
            await RisingEdge(self.clk)
            if self.bvalid.value == 1:
                break

        self.awvalid.value = 0
        self.wvalid.value  = 0

    async def read(self, addr):
        """
        Perform an AXI-Lite read transaction.

        Args:
            addr: register address

        Returns:
            32-bit data value
        """
        self.araddr.value  = addr
        self.arvalid.value = 1

        # Wait for address accepted
        for _ in range(100):
            await RisingEdge(self.clk)
            if self.arready.value == 1:
                break

        self.arvalid.value = 0

        # Wait for read data
        for _ in range(100):
            await RisingEdge(self.clk)
            if self.rvalid.value == 1:
                return int(self.rdata.value)

        raise TimeoutError("AXI-Lite read timed out")
