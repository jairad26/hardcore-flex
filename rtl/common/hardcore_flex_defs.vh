// ============================================================================
// HARDCORE/FLEX — Global Parameters & Definitions
// ============================================================================
// Shared across all Zone A (HARDCORE) and Zone B (FLEX) modules.
// Values here are compile-time defaults. Runtime-configurable parameters
// are loaded into the AXI-Lite register bank at model-load time.
// ============================================================================

`ifndef HARDCORE_FLEX_DEFS_VH
`define HARDCORE_FLEX_DEFS_VH

// ----------------------------------------------------------------------------
// Model Geometry Defaults (GPT-2 Small for Phase 1 prototype)
// These are compile-time defaults; actual values come from config registers.
// ----------------------------------------------------------------------------
`define DEFAULT_D_MODEL       768
`define DEFAULT_N_HEADS       12
`define DEFAULT_D_HEAD        64    // D_MODEL / N_HEADS
`define DEFAULT_N_LAYERS      12
`define DEFAULT_SEQ_LEN       1024
`define DEFAULT_VOCAB_SIZE    50257

// MoE parameters (gpt-oss-20b target, used in expert router)
`define DEFAULT_N_EXPERTS     64
`define DEFAULT_TOP_K         4
`define DEFAULT_D_EXPERT_FF   5120  // Expert FFN hidden dim

// ----------------------------------------------------------------------------
// Systolic Array Dimensions
// ----------------------------------------------------------------------------
`define SA_ROWS               8     // Systolic array row count
`define SA_COLS               8     // Systolic array column count

// ----------------------------------------------------------------------------
// Data Widths
// ----------------------------------------------------------------------------
`define DATA_WIDTH_INT8       8
`define DATA_WIDTH_INT4       4
`define DATA_WIDTH_BF16       16
`define DATA_WIDTH_FP32       32
`define ACCUM_WIDTH           32    // Accumulator width in PE

// Default compute precision for Phase 1 (INT8 multiply, INT32 accumulate)
`define WEIGHT_WIDTH          `DATA_WIDTH_INT8
`define ACT_WIDTH             `DATA_WIDTH_INT8

// ----------------------------------------------------------------------------
// AXI-Stream Parameters
// ----------------------------------------------------------------------------
`define AXIS_DATA_WIDTH       128   // AXI-Stream data bus width (bits)
`define AXIS_KEEP_WIDTH       (`AXIS_DATA_WIDTH / 8)
`define AXIS_ID_WIDTH         4
`define AXIS_DEST_WIDTH       4

// ----------------------------------------------------------------------------
// AXI-Lite Parameters (Config Register Interface)
// ----------------------------------------------------------------------------
`define AXIL_ADDR_WIDTH       16    // 64KB register space
`define AXIL_DATA_WIDTH       32

// ----------------------------------------------------------------------------
// AXI Full Parameters (DMA / Zone B memory interface)
// ----------------------------------------------------------------------------
`define AXI_ADDR_WIDTH        32
`define AXI_DATA_WIDTH        128
`define AXI_ID_WIDTH          4
`define AXI_LEN_WIDTH         8     // Burst length (AXI4: up to 256 beats)

// ----------------------------------------------------------------------------
// Config Register Map (AXI-Lite offsets)
// Written by host at model-load time.
// ----------------------------------------------------------------------------
`define REG_D_MODEL           16'h0000
`define REG_N_HEADS           16'h0004
`define REG_D_HEAD            16'h0008
`define REG_N_LAYERS          16'h000C
`define REG_SEQ_LEN           16'h0010
`define REG_VOCAB_SIZE        16'h0014
`define REG_N_EXPERTS         16'h0018
`define REG_TOP_K             16'h001C
`define REG_D_EXPERT_FF       16'h0020
`define REG_QUANT_FORMAT      16'h0024  // 0=INT8, 1=INT4, 2=BF16, 3=MXFP4
`define REG_ATTN_VARIANT      16'h0028  // 0=MHA, 1=GQA, 2=MQA
`define REG_ACTIVATION_FN     16'h002C  // 0=SiLU, 1=GeLU
`define REG_CONTROL           16'h0030  // Bit 0: start, Bit 1: reset
`define REG_STATUS            16'h0034  // Bit 0: busy, Bit 1: done, Bit 2: error

// Zone B prefetch / streaming registers
`define REG_WEIGHT_BASE_ADDR  16'h0100  // DDR base address for expert weight tiles
`define REG_EXPERT_TILE_SIZE  16'h0104  // Bytes per expert tile
`define REG_PREFETCH_ENABLE   16'h0108  // Enable MoE prefetch hint path

// TurboQuant KV cache compression registers
`define REG_TURBOQUANT_CFG    16'h010C  // TurboQuant configuration
`define REG_TURBOQUANT_ROT_SEED_LO 16'h0110  // Rotation matrix seed [15:0]
`define REG_TURBOQUANT_ROT_SEED_HI 16'h0114  // Rotation matrix seed [ROT_MAT_ADDR_W-1:16]

// ----------------------------------------------------------------------------
// Attention Variant Encoding
// ----------------------------------------------------------------------------
`define ATTN_MHA              2'b00
`define ATTN_GQA              2'b01
`define ATTN_MQA              2'b10

// ----------------------------------------------------------------------------
// Quantization Format Encoding
// ----------------------------------------------------------------------------
`define QUANT_INT8            2'b00
`define QUANT_INT4            2'b01
`define QUANT_BF16            2'b10
`define QUANT_MXFP4           2'b11

// ----------------------------------------------------------------------------
// TurboQuant KV Cache Compression Encoding (extends quant_format)
// ----------------------------------------------------------------------------
`define TURBOQUANT_NONE       2'b00  // No compression, standard BF16
`define TURBOQUANT_TQ3        2'b01  // 3-bit PolarQuant (3.25 bits/value, 4.9x compression)
`define TURBOQUANT_TQ4        2'b10  // 4-bit PolarQuant (4.25 bits/value, 3.8x compression)
`define TURBOQUANT_RESERVED   2'b11  // Reserved for future modes

// TurboQuant configuration register bits
`define TURBOQUANT_ENABLE_BIT     0  // Enable TurboQuant decompression
`define TURBOQUANT_MODE_BIT       1  // 0=TQ3, 1=TQ4
`define TURBOQUANT_QJL_BIT        2  // Enable QJL 1-bit correction
`define TURBOQUANT_ROT_SEED_START 8  // Start bit for rotation seed (8 bits)

// ----------------------------------------------------------------------------
// Activation Function Encoding
// ----------------------------------------------------------------------------
`define ACT_SILU              1'b0
`define ACT_GELU              1'b1

// ----------------------------------------------------------------------------
// FSM State Widths (shared convention)
// ----------------------------------------------------------------------------
`define FSM_WIDTH             4

`endif // HARDCORE_FLEX_DEFS_VH
