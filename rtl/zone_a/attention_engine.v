// ============================================================================
// HARDCORE/FLEX — Attention Engine
// ============================================================================
// Scaled dot-product attention with:
//   - QKV projection (matmul via systolic array)
//   - Scaled dot-product: score = (Q·K^T) / sqrt(d_head)
//   - Causal mask (upper-triangular zeroing)
//   - Softmax over scores
//   - Output projection: out = attn_weights · V
//
// Configurable attention variant via cfg_attn_variant:
//   MHA: n_kv_heads = n_heads (standard multi-head)
//   GQA: n_kv_heads < n_heads (grouped-query, Llama-style)
//   MQA: n_kv_heads = 1 (multi-query)
//
// RoPE positional encoding fused into QK projection (placeholder).
//
// This module orchestrates the systolic array and softmax submodules.
// The FSM sequences through projection, scoring, masking, softmax,
// and output phases.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module attention_engine #(
    parameter DATA_WIDTH   = `DATA_WIDTH_BF16,
    parameter D_MODEL_MAX  = 1024,
    parameter N_HEADS_MAX  = 32,
    parameter D_HEAD_MAX   = 128,
    parameter SEQ_LEN_MAX  = 2048,
    parameter SA_ROWS      = `SA_ROWS,
    parameter SA_COLS      = `SA_COLS,
    parameter ACCUM_WIDTH  = `ACCUM_WIDTH
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // -----------------------------------------------------------------------
    // Configuration (from AXI-Lite register bank)
    // -----------------------------------------------------------------------
    input  wire [31:0]             cfg_d_model,
    input  wire [31:0]             cfg_n_heads,
    input  wire [31:0]             cfg_d_head,
    input  wire [31:0]             cfg_seq_len,
    input  wire [1:0]              cfg_attn_variant,   // MHA/GQA/MQA
    
    // -----------------------------------------------------------------------
    // TurboQuant KV Cache Compression Configuration
    // -----------------------------------------------------------------------
    input  wire [15:0]             cfg_turboquant_cfg,      // {rot_seed_hi[7:0], qjl_en, mode, enable}
    input  wire [15:0]             cfg_turboquant_rot_seed_lo,
    
    // TurboQuant mode decoding
    wire                           turboquant_enable;
    wire [1:0]                     turboquant_mode;
    wire                           turboquant_qjl_en;
    wire [13:0]                    turboquant_rot_seed;
    
    assign turboquant_enable = cfg_turboquant_cfg[0];
    assign turboquant_mode   = cfg_turboquant_cfg[2:1];  // 0=TQ3, 1=TQ4
    assign turboquant_qjl_en = cfg_turboquant_cfg[3];
    assign turboquant_rot_seed = {cfg_turboquant_cfg[15:8], cfg_turboquant_rot_seed_lo[7:0]};

    // -----------------------------------------------------------------------
    // Hidden state input: AXI-Stream (one token embedding per beat)
    // -----------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]   s_axis_hidden_tdata,
    input  wire                    s_axis_hidden_tvalid,
    output wire                    s_axis_hidden_tready,
    input  wire                    s_axis_hidden_tlast,

    // -----------------------------------------------------------------------
    // Attention output: AXI-Stream
    // -----------------------------------------------------------------------
    output wire [DATA_WIDTH-1:0]   m_axis_attn_tdata,
    output wire                    m_axis_attn_tvalid,
    input  wire                    m_axis_attn_tready,
    output wire                    m_axis_attn_tlast,

    // -----------------------------------------------------------------------
    // Weight memory interface (QKV + output projection weights)
    // For Phase 1: weights preloaded into local BRAM.
    // -----------------------------------------------------------------------
    output wire [15:0]             weight_addr,
    input  wire [DATA_WIDTH-1:0]   weight_rdata,
    output wire                    weight_rd_en,

    // -----------------------------------------------------------------------
    // KV cache interface (read/write for autoregressive decode)
    // Supports both BF16 (bypass) and TurboQuant compressed formats
    // -----------------------------------------------------------------------
    output wire [15:0]             kv_cache_addr,
    output wire [DATA_WIDTH-1:0]   kv_cache_wdata,
    output wire                    kv_cache_wr_en,
    input  wire [DATA_WIDTH-1:0]   kv_cache_rdata,      // BF16 data from cache
    output wire                    kv_cache_rd_en,
    
    // -----------------------------------------------------------------------
    // Compressed KV Cache Interface (TurboQuant encoded data)
    // 128-bit AXI-Stream for packed TQ3/TQ4 blocks from memory
    // -----------------------------------------------------------------------
    output wire [15:0]             kv_compressed_addr,
    output wire                    kv_compressed_rd_en,
    input  wire [127:0]            kv_compressed_rdata, // Packed 128-bit beats
    input  wire                    kv_compressed_valid,
    
    // -----------------------------------------------------------------------
    // TurboQuant Codebook Memory Interface (for Lloyd-Max dequantization)
    // -----------------------------------------------------------------------
    output wire [8:0]              tq_codebook_addr,    // {mode[0], reserved[1:0], angle_idx[5:0]}
    input  wire [DATA_WIDTH-1:0]   tq_codebook_rdata,
    output wire                    tq_codebook_rd_en,
    
    // -----------------------------------------------------------------------
    // TurboQuant Rotation Matrix Memory Interface
    // -----------------------------------------------------------------------
    output wire [13:0]             tq_rot_mat_addr,
    input  wire [DATA_WIDTH-1:0]   tq_rot_mat_rdata,
    output wire                    tq_rot_mat_rd_en,

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------
    output wire                    busy,
    output wire                    done
);

    // -----------------------------------------------------------------------
    // FSM States
    // -----------------------------------------------------------------------
    localparam [`FSM_WIDTH-1:0]
        S_IDLE        = 4'd0,
        S_LOAD_QKV_W  = 4'd1,    // Load QKV projection weights into systolic array
        S_PROJ_QKV    = 4'd2,    // Compute Q, K, V projections
        S_ROPE        = 4'd3,    // Apply RoPE to Q and K (placeholder)
        S_KV_CACHE    = 4'd4,    // Write K, V to cache; read cached K, V
        S_SCORE       = 4'd5,    // Compute Q·K^T scores
        S_SCALE_MASK  = 4'd6,    // Scale by 1/sqrt(d_head), apply causal mask
        S_SOFTMAX     = 4'd7,    // Softmax over score row
        S_ATTN_V      = 4'd8,    // Multiply attention weights × V
        S_OUTPUT_PROJ = 4'd9,    // Output projection (concat heads → d_model)
        S_DONE        = 4'd10;

    reg [`FSM_WIDTH-1:0] state, state_next;

    // -----------------------------------------------------------------------
    // TurboQuant Decoder Instance for KV Cache Decompression
    // -----------------------------------------------------------------------
    // When turboquant_enable is set, compressed KV data flows through decoder
    // Otherwise, BF16 data bypasses directly from kv_cache_rdata
    
    wire [DATA_WIDTH-1:0]   kv_dequantized_data;    // Decoder output (BF16)
    wire                    kv_dequantized_valid;
    wire                    kv_dequantized_ready;
    wire                    kv_dequantized_last;
    wire                    tq_decoder_busy;
    wire                    tq_decoder_block_done;
    wire [15:0]             tq_decoder_error_count;
    
    // Decoder input stream (compressed data from memory)
    reg [127:0]             tq_s_axis_tdata;
    reg                     tq_s_axis_tvalid;
    wire                    tq_s_axis_tready;
    reg                     tq_s_axis_tlast;
    reg [7:0]               tq_s_axis_tkeep;
    
    // Select between compressed (through decoder) or BF16 (bypass) KV data
    wire [DATA_WIDTH-1:0] kv_data_selected;
    wire                  kv_data_valid_selected;
    
    assign kv_data_selected       = turboquant_enable ? kv_dequantized_data : kv_cache_rdata;
    assign kv_data_valid_selected = turboquant_enable ? kv_dequantized_valid : kv_cache_rd_en;

    turboquant_decoder #(
        .OUTPUT_WIDTH       (DATA_WIDTH),
        .BLOCK_SIZE         (128),
        .MAX_HEAD_DIM       (D_HEAD_MAX),
        .NUM_CODEBOOKS      (2),
        .CODEBOOK_ADDR_W    (8),
        .ROT_MAT_ADDR_W     (14),
        .PIPELINE_STAGES    (4)
    ) u_turboquant_decoder (
        .clk                (clk),
        .rst_n              (rst_n),
        
        // Configuration
        .cfg_enable         (turboquant_enable),
        .cfg_quant_mode     (turboquant_mode),
        .cfg_d_head         (cfg_d_head[15:0]),
        .cfg_use_qjl        (turboquant_qjl_en),
        .cfg_rot_seed       (turboquant_rot_seed),
        
        // Compressed data input (from memory interface)
        .s_axis_tdata       (tq_s_axis_tdata),
        .s_axis_tvalid      (tq_s_axis_tvalid),
        .s_axis_tready      (tq_s_axis_tready),
        .s_axis_tlast       (tq_s_axis_tlast),
        .s_axis_tkeep       (tq_s_axis_tkeep),
        
        // Dequantized output (BF16)
        .m_axis_tdata       (kv_dequantized_data),
        .m_axis_tvalid      (kv_dequantized_valid),
        .m_axis_tready      (kv_dequantized_ready),
        .m_axis_tlast       (kv_dequantized_last),
        
        // Codebook memory interface
        .codebook_addr      (tq_codebook_addr),
        .codebook_rdata     (tq_codebook_rdata),
        
        // Rotation matrix memory interface
        .rot_mat_addr       (tq_rot_mat_addr),
        .rot_mat_rdata      (tq_rot_mat_rdata),
        
        // Status
        .busy               (tq_decoder_busy),
        .block_done         (tq_decoder_block_done),
        .error_count        (tq_decoder_error_count)
    );

    // -----------------------------------------------------------------------
    // Internal registers
    // -----------------------------------------------------------------------
    reg [15:0] head_idx;          // Current attention head
    reg [15:0] seq_idx;           // Current sequence position
    reg [15:0] step_cnt;          // Generic step counter within a phase

    // GQA/MQA head mapping
    wire [31:0] n_kv_heads;
    assign n_kv_heads = (cfg_attn_variant == `ATTN_MHA) ? cfg_n_heads :
                        (cfg_attn_variant == `ATTN_MQA) ? 32'd1 :
                        (cfg_n_heads >> 2);  // GQA: n_heads/4 as default group ratio

    wire [15:0] kv_head_idx;
    assign kv_head_idx = head_idx % n_kv_heads[15:0];

    // -----------------------------------------------------------------------
    // Softmax instance (shared, used during S_SOFTMAX)
    // -----------------------------------------------------------------------
    reg  [DATA_WIDTH-1:0] sm_in_data;
    reg                   sm_in_valid;
    wire                  sm_in_ready;
    reg                   sm_in_last;
    wire [DATA_WIDTH-1:0] sm_out_data;
    wire                  sm_out_valid;
    wire                  sm_out_last;
    wire                  sm_busy;

    softmax #(
        .DATA_WIDTH  (DATA_WIDTH),
        .MAX_VEC_LEN (SEQ_LEN_MAX)
    ) u_softmax (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_vec_len    (cfg_seq_len[15:0]),
        .s_axis_tdata   (sm_in_data),
        .s_axis_tvalid  (sm_in_valid),
        .s_axis_tready  (sm_in_ready),
        .s_axis_tlast   (sm_in_last),
        .m_axis_tdata   (sm_out_data),
        .m_axis_tvalid  (sm_out_valid),
        .m_axis_tready  (1'b1),
        .m_axis_tlast   (sm_out_last),
        .busy           (sm_busy)
    );

    // -----------------------------------------------------------------------
    // FSM: Sequential
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            head_idx <= 16'd0;
            seq_idx  <= 16'd0;
            step_cnt <= 16'd0;
        end else begin
            state <= state_next;

            case (state)
                S_IDLE: begin
                    head_idx <= 16'd0;
                    seq_idx  <= 16'd0;
                    step_cnt <= 16'd0;
                end
                S_PROJ_QKV: begin
                    // Advance step counter during projection
                    step_cnt <= step_cnt + 1;
                end
                S_SOFTMAX: begin
                    // Wait for softmax to complete
                end
                S_ATTN_V: begin
                    step_cnt <= step_cnt + 1;
                end
                S_OUTPUT_PROJ: begin
                    if (step_cnt >= cfg_d_model[15:0] - 1) begin
                        head_idx <= head_idx + 1;
                        step_cnt <= 16'd0;
                    end else begin
                        step_cnt <= step_cnt + 1;
                    end
                end
                default: ;
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // FSM: Combinational next-state
    // -----------------------------------------------------------------------
    always @(*) begin
        state_next = state;
        case (state)
            S_IDLE: begin
                if (s_axis_hidden_tvalid)
                    state_next = S_LOAD_QKV_W;
            end
            S_LOAD_QKV_W: begin
                // Weight loading complete when all columns loaded
                state_next = S_PROJ_QKV;
            end
            S_PROJ_QKV: begin
                // After projection, apply RoPE
                if (step_cnt >= cfg_d_model[15:0] - 1)
                    state_next = S_ROPE;
            end
            S_ROPE: begin
                // RoPE placeholder — pass through for now
                state_next = S_KV_CACHE;
            end
            S_KV_CACHE: begin
                state_next = S_SCORE;
            end
            S_SCORE: begin
                if (step_cnt >= cfg_seq_len[15:0] - 1)
                    state_next = S_SCALE_MASK;
            end
            S_SCALE_MASK: begin
                state_next = S_SOFTMAX;
            end
            S_SOFTMAX: begin
                if (!sm_busy && sm_out_last)
                    state_next = S_ATTN_V;
            end
            S_ATTN_V: begin
                if (step_cnt >= cfg_d_head[15:0] - 1)
                    state_next = S_OUTPUT_PROJ;
            end
            S_OUTPUT_PROJ: begin
                if (head_idx >= cfg_n_heads[15:0] - 1 &&
                    step_cnt >= cfg_d_model[15:0] - 1)
                    state_next = S_DONE;
            end
            S_DONE: begin
                state_next = S_IDLE;
            end
            default: state_next = S_IDLE;
        endcase
    end

    // -----------------------------------------------------------------------
    // Softmax input drive (during S_SCORE / S_SCALE_MASK)
    // Placeholder: feed score data into softmax
    // -----------------------------------------------------------------------
    always @(*) begin
        sm_in_data  = {DATA_WIDTH{1'b0}};
        sm_in_valid = 1'b0;
        sm_in_last  = 1'b0;
        if (state == S_SOFTMAX) begin
            // TODO: connect score buffer output to softmax input
            sm_in_valid = 1'b0;
        end
    end

    // -----------------------------------------------------------------------
    // Output assignments
    // TODO: Wire actual data paths through systolic array and score buffers.
    //       Current skeleton establishes FSM, interfaces, and submodule
    //       instantiation points for Phase 1 implementation.
    // -----------------------------------------------------------------------
    assign m_axis_attn_tdata   = {DATA_WIDTH{1'b0}};       // Placeholder
    assign m_axis_attn_tvalid  = (state == S_DONE);
    assign m_axis_attn_tlast   = (state == S_DONE);
    assign s_axis_hidden_tready = (state == S_IDLE);

    assign weight_addr  = step_cnt;
    assign weight_rd_en = (state == S_LOAD_QKV_W);

    // KV cache addressing (same for both compressed and BF16 modes)
    assign kv_cache_addr  = {kv_head_idx, seq_idx[7:0]};
    assign kv_cache_wdata = {DATA_WIDTH{1'b0}};
    assign kv_cache_wr_en = (state == S_KV_CACHE) && !turboquant_enable; // Only write in BF16 mode
    assign kv_cache_rd_en = (state == S_KV_CACHE) || (state == S_SCORE);
    
    // Compressed KV cache interface (only active in TurboQuant mode)
    assign kv_compressed_addr  = {kv_head_idx, seq_idx[7:0]};
    assign kv_compressed_rd_en = (state == S_KV_CACHE) && turboquant_enable;
    
    // Decoder control: feed compressed data when reading from cache in TQ mode
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tq_s_axis_tdata  <= 128'd0;
            tq_s_axis_tvalid <= 1'b0;
            tq_s_axis_tlast  <= 1'b0;
            tq_s_axis_tkeep  <= 8'hFF;
        end else begin
            if (turboquant_enable && kv_compressed_valid) begin
                tq_s_axis_tdata  <= kv_compressed_rdata;
                tq_s_axis_tvalid <= 1'b1;
                // tlast asserted on last beat of block (depends on TQ3/TQ4 mode)
                tq_s_axis_tlast  <= (seq_idx >= cfg_seq_len[15:0] - 1);
            end else begin
                tq_s_axis_tvalid <= 1'b0;
                tq_s_axis_tlast  <= 1'b0;
            end
        end
    end
    
    // Codebook and rotation matrix read enables
    assign tq_codebook_rd_en = tq_decoder_busy;
    assign tq_rot_mat_rd_en  = tq_decoder_busy;
    
    // Decoder output ready (always accept in this simplified implementation)
    assign kv_dequantized_ready = 1'b1;

    assign busy = (state != S_IDLE) || tq_decoder_busy;
    assign done = (state == S_DONE);

endmodule
