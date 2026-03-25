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
    // -----------------------------------------------------------------------
    output wire [15:0]             kv_cache_addr,
    output wire [DATA_WIDTH-1:0]   kv_cache_wdata,
    output wire                    kv_cache_wr_en,
    input  wire [DATA_WIDTH-1:0]   kv_cache_rdata,
    output wire                    kv_cache_rd_en,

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

    assign kv_cache_addr  = {kv_head_idx, seq_idx[7:0]};   // Simplified addressing
    assign kv_cache_wdata = {DATA_WIDTH{1'b0}};
    assign kv_cache_wr_en = (state == S_KV_CACHE);
    assign kv_cache_rd_en = (state == S_SCORE);

    assign busy = (state != S_IDLE);
    assign done = (state == S_DONE);

endmodule
