// ============================================================================
// HARDCORE/FLEX — Expert Router
// ============================================================================
// MoE expert routing module. First-class Zone A component.
//
// Pipeline:
//   1. COMPUTE_LOGITS: hidden_state × router_weights → logit vector
//      (via systolic array or dedicated small matmul)
//   2. SOFTMAX: softmax over logit vector → routing probabilities
//   3. TOP_K: select top-K expert indices from probabilities
//   4. EMIT_PREFETCH: output expert indices on prefetch signal bus
//      immediately, before FFN compute begins — giving Zone B
//      advance notice to start DMA for the needed expert weight tiles.
//
// The prefetch hint bus is the novel architectural contribution:
//   the MoE router's top-K decision becomes a prefetch oracle for
//   the Zone B streaming controller.
//
// Configuration: n_experts, top_K from AXI-Lite register bank.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module expert_router #(
    parameter DATA_WIDTH    = `DATA_WIDTH_BF16,
    parameter N_EXPERTS_MAX = 128,
    parameter TOP_K_MAX     = 8,
    parameter ACCUM_WIDTH   = `ACCUM_WIDTH
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // -----------------------------------------------------------------------
    // Configuration (from AXI-Lite register bank)
    // -----------------------------------------------------------------------
    input  wire [31:0]             cfg_n_experts,
    input  wire [31:0]             cfg_top_k,

    // -----------------------------------------------------------------------
    // Hidden state input: AXI-Stream (post-attention hidden vector)
    // -----------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]   s_axis_hidden_tdata,
    input  wire                    s_axis_hidden_tvalid,
    output wire                    s_axis_hidden_tready,
    input  wire                    s_axis_hidden_tlast,

    // -----------------------------------------------------------------------
    // Router weight memory interface
    // (Router weight matrix: d_model × n_experts, preloaded in BRAM)
    // -----------------------------------------------------------------------
    output wire [15:0]             router_weight_addr,
    input  wire [DATA_WIDTH-1:0]   router_weight_rdata,
    output wire                    router_weight_rd_en,

    // -----------------------------------------------------------------------
    // Expert selection output: AXI-Stream
    // Carries expert indices + routing weights for the FFN engine
    // -----------------------------------------------------------------------
    output wire [DATA_WIDTH-1:0]   m_axis_expert_tdata,
    output wire                    m_axis_expert_tvalid,
    input  wire                    m_axis_expert_tready,
    output wire                    m_axis_expert_tlast,

    // -----------------------------------------------------------------------
    // PREFETCH HINT BUS — to Zone B Streaming Controller
    // -----------------------------------------------------------------------
    // Active as soon as top-K is resolved, BEFORE FFN starts.
    // The streaming controller uses these indices to issue DMA reads.
    // -----------------------------------------------------------------------
    output reg  [TOP_K_MAX*16-1:0] prefetch_expert_indices,  // Packed top-K indices
    output reg  [TOP_K_MAX*DATA_WIDTH-1:0] prefetch_expert_weights, // Routing weights
    output reg  [$clog2(TOP_K_MAX):0]      prefetch_k_count, // Actual K used
    output reg                     prefetch_valid,            // Pulse: indices are ready

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------
    output wire                    busy,
    output wire                    done
);

    // -----------------------------------------------------------------------
    // FSM States
    // -----------------------------------------------------------------------
    localparam [2:0]
        S_IDLE            = 3'd0,
        S_COMPUTE_LOGITS  = 3'd1,   // MatMul: hidden × router_weights
        S_SOFTMAX         = 3'd2,   // Softmax over logit vector
        S_TOP_K           = 3'd3,   // Select top-K experts
        S_EMIT_PREFETCH   = 3'd4,   // Output prefetch hints to Zone B
        S_OUTPUT          = 3'd5,   // Send expert info to FFN engine
        S_DONE            = 3'd6;

    reg [2:0] state, state_next;
    reg [15:0] step_cnt;

    // -----------------------------------------------------------------------
    // Logit buffer: stores router logits for all experts
    // -----------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] logit_buf [0:N_EXPERTS_MAX-1];
    reg [DATA_WIDTH-1:0] prob_buf  [0:N_EXPERTS_MAX-1];

    // -----------------------------------------------------------------------
    // Top-K selection registers
    // -----------------------------------------------------------------------
    reg [15:0]           topk_indices [0:TOP_K_MAX-1];
    reg [DATA_WIDTH-1:0] topk_values  [0:TOP_K_MAX-1];
    reg [$clog2(TOP_K_MAX):0] topk_cnt;

    // -----------------------------------------------------------------------
    // Softmax instance
    // -----------------------------------------------------------------------
    reg  [DATA_WIDTH-1:0] sm_in_data;
    reg                   sm_in_valid;
    wire                  sm_in_ready;
    reg                   sm_in_last;
    wire [DATA_WIDTH-1:0] sm_out_data;
    wire                  sm_out_valid;
    wire                  sm_out_last;
    wire                  sm_busy;
    reg  [15:0]           sm_out_cnt;

    softmax #(
        .DATA_WIDTH  (DATA_WIDTH),
        .MAX_VEC_LEN (N_EXPERTS_MAX)
    ) u_router_softmax (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_vec_len    (cfg_n_experts[15:0]),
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
            step_cnt <= 16'd0;
            topk_cnt <= 0;
        end else begin
            state <= state_next;

            case (state)
                S_IDLE: begin
                    step_cnt <= 16'd0;
                    topk_cnt <= 0;
                    sm_out_cnt <= 16'd0;
                end
                S_COMPUTE_LOGITS: begin
                    step_cnt <= step_cnt + 1;
                end
                S_SOFTMAX: begin
                    // Capture softmax output into prob_buf
                    if (sm_out_valid) begin
                        prob_buf[sm_out_cnt] <= sm_out_data;
                        sm_out_cnt <= sm_out_cnt + 1;
                    end
                end
                S_TOP_K: begin
                    step_cnt <= step_cnt + 1;
                end
                S_EMIT_PREFETCH: begin
                    // Single-cycle: pack top-K indices and emit
                end
                S_OUTPUT: begin
                    step_cnt <= step_cnt + 1;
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
                    state_next = S_COMPUTE_LOGITS;
            end
            S_COMPUTE_LOGITS: begin
                if (step_cnt >= cfg_n_experts[15:0] - 1)
                    state_next = S_SOFTMAX;
            end
            S_SOFTMAX: begin
                if (sm_out_last && sm_out_valid)
                    state_next = S_TOP_K;
            end
            S_TOP_K: begin
                // Top-K selection: iterate through prob_buf, keep K largest.
                // Simple linear scan for now (n_experts typically 64–128).
                if (step_cnt >= cfg_n_experts[15:0] - 1)
                    state_next = S_EMIT_PREFETCH;
            end
            S_EMIT_PREFETCH: begin
                state_next = S_OUTPUT;
            end
            S_OUTPUT: begin
                if (step_cnt >= cfg_top_k - 1)
                    state_next = S_DONE;
            end
            S_DONE: begin
                state_next = S_IDLE;
            end
            default: state_next = S_IDLE;
        endcase
    end

    // -----------------------------------------------------------------------
    // Top-K selection logic (simplified: insertion sort during S_TOP_K)
    // -----------------------------------------------------------------------
    // Full implementation: iterate prob_buf, maintain sorted top-K buffer.
    // For N_EXPERTS ≤ 128 and TOP_K ≤ 8, linear scan is sufficient.
    // -----------------------------------------------------------------------
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < TOP_K_MAX; k = k + 1) begin
                topk_indices[k] <= 16'd0;
                topk_values[k]  <= {DATA_WIDTH{1'b0}};
            end
        end else if (state == S_TOP_K) begin
            // Check if current prob_buf[step_cnt] > min(topk_values)
            // Insert if so, maintaining sorted order.
            // TODO: Full insertion sort implementation.
            // Placeholder: first K elements selected directly.
            if (step_cnt < cfg_top_k[15:0]) begin
                topk_indices[step_cnt[$clog2(TOP_K_MAX)-1:0]] <= step_cnt;
                topk_values[step_cnt[$clog2(TOP_K_MAX)-1:0]]  <= prob_buf[step_cnt];
            end
        end
    end

    // -----------------------------------------------------------------------
    // Prefetch hint emission (S_EMIT_PREFETCH)
    // -----------------------------------------------------------------------
    integer p;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prefetch_valid          <= 1'b0;
            prefetch_k_count        <= 0;
            prefetch_expert_indices <= {(TOP_K_MAX*16){1'b0}};
            prefetch_expert_weights <= {(TOP_K_MAX*DATA_WIDTH){1'b0}};
        end else if (state == S_EMIT_PREFETCH) begin
            prefetch_valid   <= 1'b1;
            prefetch_k_count <= cfg_top_k[$clog2(TOP_K_MAX):0];
            for (p = 0; p < TOP_K_MAX; p = p + 1) begin
                prefetch_expert_indices[p*16 +: 16]             <= topk_indices[p];
                prefetch_expert_weights[p*DATA_WIDTH +: DATA_WIDTH] <= topk_values[p];
            end
        end else begin
            prefetch_valid <= 1'b0;
        end
    end

    // -----------------------------------------------------------------------
    // Softmax input drive (during S_COMPUTE_LOGITS → S_SOFTMAX transition)
    // -----------------------------------------------------------------------
    always @(*) begin
        sm_in_data  = {DATA_WIDTH{1'b0}};
        sm_in_valid = 1'b0;
        sm_in_last  = 1'b0;

        if (state == S_COMPUTE_LOGITS) begin
            // Feed logits into softmax as they're computed
            sm_in_data  = logit_buf[step_cnt];  // Placeholder
            sm_in_valid = 1'b1;
            sm_in_last  = (step_cnt == cfg_n_experts[15:0] - 1);
        end
    end

    // -----------------------------------------------------------------------
    // Output assignments
    // -----------------------------------------------------------------------
    assign s_axis_hidden_tready = (state == S_IDLE);

    // Expert selection output — index + weight packed
    assign m_axis_expert_tdata  = (state == S_OUTPUT)
                                  ? topk_values[step_cnt[$clog2(TOP_K_MAX)-1:0]]
                                  : {DATA_WIDTH{1'b0}};
    assign m_axis_expert_tvalid = (state == S_OUTPUT);
    assign m_axis_expert_tlast  = (state == S_OUTPUT) && (step_cnt == cfg_top_k[15:0] - 1);

    assign router_weight_addr  = step_cnt;
    assign router_weight_rd_en = (state == S_COMPUTE_LOGITS);

    assign busy = (state != S_IDLE);
    assign done = (state == S_DONE);

endmodule
