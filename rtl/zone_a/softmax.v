// ============================================================================
// HARDCORE/FLEX — Softmax Unit
// ============================================================================
// Streaming softmax with three-pass pipeline:
//   Pass 1: Find max value across input vector (numerical stability)
//   Pass 2: Compute exp(x_i - max) for each element
//   Pass 3: Normalize by sum of exponentials
//
// Used by both the Attention Engine (score softmax) and the Expert Router
// (routing logit softmax).
//
// Approximation: exp() via piecewise-linear LUT (configurable depth).
// Fixed-point internal representation for FPGA efficiency.
//
// Interface: AXI-Stream in/out. Vector length set by cfg_vec_len.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module softmax #(
    parameter DATA_WIDTH  = `DATA_WIDTH_BF16,
    parameter MAX_VEC_LEN = 1024,               // Maximum supported vector length
    parameter LUT_DEPTH   = 256                  // exp() LUT entries
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // Configuration (from register bank)
    input  wire [15:0]             cfg_vec_len,   // Actual vector length for this pass

    // AXI-Stream input (logits / scores)
    input  wire [DATA_WIDTH-1:0]   s_axis_tdata,
    input  wire                    s_axis_tvalid,
    output wire                    s_axis_tready,
    input  wire                    s_axis_tlast,

    // AXI-Stream output (probabilities)
    output wire [DATA_WIDTH-1:0]   m_axis_tdata,
    output wire                    m_axis_tvalid,
    input  wire                    m_axis_tready,
    output wire                    m_axis_tlast,

    // Status
    output wire                    busy
);

    // -----------------------------------------------------------------------
    // FSM States
    // -----------------------------------------------------------------------
    localparam [2:0]
        S_IDLE       = 3'd0,
        S_FIND_MAX   = 3'd1,   // Pass 1: stream in, track running max
        S_EXP_SUM    = 3'd2,   // Pass 2: compute exp(x - max), accumulate sum
        S_NORMALIZE  = 3'd3,   // Pass 3: output exp(x - max) / sum
        S_DONE       = 3'd4;

    reg [2:0] state, state_next;

    // -----------------------------------------------------------------------
    // Internal storage: buffer input vector for multi-pass
    // -----------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] vec_buf [0:MAX_VEC_LEN-1];
    reg [15:0]           elem_cnt;
    reg [15:0]           vec_len_reg;

    // Running statistics
    reg signed [DATA_WIDTH-1:0] running_max;
    reg [31:0]                  exp_sum;       // Wider for accumulation

    // Output pipeline
    reg [DATA_WIDTH-1:0] out_data;
    reg                  out_valid;
    reg                  out_last;

    // -----------------------------------------------------------------------
    // FSM: Sequential
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= state_next;
    end

    // -----------------------------------------------------------------------
    // FSM: Combinational next-state
    // -----------------------------------------------------------------------
    always @(*) begin
        state_next = state;
        case (state)
            S_IDLE: begin
                if (s_axis_tvalid)
                    state_next = S_FIND_MAX;
            end
            S_FIND_MAX: begin
                if (s_axis_tvalid && s_axis_tlast)
                    state_next = S_EXP_SUM;
            end
            S_EXP_SUM: begin
                if (elem_cnt == vec_len_reg - 1)
                    state_next = S_NORMALIZE;
            end
            S_NORMALIZE: begin
                if (elem_cnt == vec_len_reg - 1)
                    state_next = S_DONE;
            end
            S_DONE: begin
                state_next = S_IDLE;
            end
            default: state_next = S_IDLE;
        endcase
    end

    // -----------------------------------------------------------------------
    // Pass 1: Find max — buffer input and track running maximum
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            elem_cnt    <= 16'd0;
            running_max <= {DATA_WIDTH{1'b1}};  // Most negative value
            vec_len_reg <= 16'd0;
        end else begin
            case (state)
                S_IDLE: begin
                    elem_cnt    <= 16'd0;
                    running_max <= {1'b1, {(DATA_WIDTH-1){1'b0}}};
                    if (s_axis_tvalid) begin
                        vec_len_reg <= cfg_vec_len;
                    end
                end
                S_FIND_MAX: begin
                    if (s_axis_tvalid) begin
                        vec_buf[elem_cnt] <= s_axis_tdata;
                        if ($signed(s_axis_tdata) > $signed(running_max))
                            running_max <= s_axis_tdata;
                        elem_cnt <= elem_cnt + 1;
                    end
                end
                S_EXP_SUM: begin
                    // elem_cnt reused as read pointer for pass 2
                    if (state != state_next) // entering this state
                        elem_cnt <= 16'd0;
                    else
                        elem_cnt <= elem_cnt + 1;
                end
                S_NORMALIZE: begin
                    if (state != state_next)
                        elem_cnt <= 16'd0;
                    else
                        elem_cnt <= elem_cnt + 1;
                end
                default: elem_cnt <= 16'd0;
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // Pass 2: exp(x - max) accumulation
    // TODO: Replace with piecewise-linear exp() LUT for synthesis.
    //       Current placeholder uses shift-based approximation.
    // -----------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] exp_buf [0:MAX_VEC_LEN-1];

    always @(posedge clk) begin
        if (state == S_EXP_SUM) begin
            // Placeholder: identity passthrough (exp approximation TBD)
            // In real implementation: exp_approx(vec_buf[elem_cnt] - running_max)
            exp_buf[elem_cnt] <= vec_buf[elem_cnt];
        end
    end

    // -----------------------------------------------------------------------
    // Pass 3: Normalize — output exp_buf[i] / exp_sum
    // TODO: Implement fixed-point reciprocal multiply for division.
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_data  <= {DATA_WIDTH{1'b0}};
            out_valid <= 1'b0;
            out_last  <= 1'b0;
        end else if (state == S_NORMALIZE) begin
            out_data  <= exp_buf[elem_cnt];  // Placeholder: needs /exp_sum
            out_valid <= 1'b1;
            out_last  <= (elem_cnt == vec_len_reg - 1);
        end else begin
            out_valid <= 1'b0;
            out_last  <= 1'b0;
        end
    end

    // -----------------------------------------------------------------------
    // Output assignments
    // -----------------------------------------------------------------------
    assign s_axis_tready = (state == S_FIND_MAX) || (state == S_IDLE);
    assign m_axis_tdata  = out_data;
    assign m_axis_tvalid = out_valid;
    assign m_axis_tlast  = out_last;
    assign busy          = (state != S_IDLE);

endmodule
