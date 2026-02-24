// ============================================================================
// HARDCORE/FLEX — RMSNorm
// ============================================================================
// Root Mean Square Layer Normalization.
//   y_i = (x_i / RMS(x)) * gamma_i
//   RMS(x) = sqrt( (1/n) * sum(x_i^2) )
//
// Pipeline:
//   Pass 1: Stream in vector, accumulate sum of squares
//   Pass 2: Compute 1/sqrt(mean_sq) via Newton-Raphson or LUT
//   Pass 3: Stream out normalized & scaled result
//
// AXI-Stream in/out. Gamma (scale) weights loaded via separate port.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module rmsnorm #(
    parameter DATA_WIDTH  = `DATA_WIDTH_BF16,
    parameter MAX_VEC_LEN = 1024
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // Configuration
    input  wire [15:0]             cfg_vec_len,

    // Gamma (scale) weights — read from BRAM
    output wire [15:0]             gamma_addr,
    input  wire [DATA_WIDTH-1:0]   gamma_rdata,
    output wire                    gamma_rd_en,

    // AXI-Stream input
    input  wire [DATA_WIDTH-1:0]   s_axis_tdata,
    input  wire                    s_axis_tvalid,
    output wire                    s_axis_tready,
    input  wire                    s_axis_tlast,

    // AXI-Stream output
    output wire [DATA_WIDTH-1:0]   m_axis_tdata,
    output wire                    m_axis_tvalid,
    input  wire                    m_axis_tready,
    output wire                    m_axis_tlast,

    // Status
    output wire                    busy
);

    // -----------------------------------------------------------------------
    // FSM
    // -----------------------------------------------------------------------
    localparam [1:0]
        S_IDLE      = 2'd0,
        S_ACCUMULATE = 2'd1,   // Pass 1: sum of squares
        S_RSQRT     = 2'd2,   // Compute reciprocal square root
        S_NORMALIZE = 2'd3;   // Pass 2: output x * rsqrt * gamma

    reg [1:0] state, state_next;
    reg [15:0] elem_cnt;
    reg [15:0] vec_len_reg;

    // Input buffer
    reg [DATA_WIDTH-1:0] vec_buf [0:MAX_VEC_LEN-1];

    // Accumulator for sum of squares (wider to avoid overflow)
    reg [47:0] sum_sq;

    // Reciprocal sqrt result
    reg [DATA_WIDTH-1:0] rsqrt_val;

    // Output registers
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

    always @(*) begin
        state_next = state;
        case (state)
            S_IDLE: begin
                if (s_axis_tvalid)
                    state_next = S_ACCUMULATE;
            end
            S_ACCUMULATE: begin
                if (s_axis_tvalid && s_axis_tlast)
                    state_next = S_RSQRT;
            end
            S_RSQRT: begin
                // Single cycle for LUT-based rsqrt (or multi-cycle Newton)
                state_next = S_NORMALIZE;
            end
            S_NORMALIZE: begin
                if (elem_cnt == vec_len_reg - 1)
                    state_next = S_IDLE;
            end
            default: state_next = S_IDLE;
        endcase
    end

    // -----------------------------------------------------------------------
    // Pass 1: Accumulate sum of squares
    // -----------------------------------------------------------------------
    wire signed [DATA_WIDTH-1:0] x_signed = $signed(s_axis_tdata);
    wire [2*DATA_WIDTH-1:0]      x_sq     = x_signed * x_signed;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_sq      <= 48'd0;
            elem_cnt    <= 16'd0;
            vec_len_reg <= 16'd0;
        end else begin
            case (state)
                S_IDLE: begin
                    sum_sq   <= 48'd0;
                    elem_cnt <= 16'd0;
                    if (s_axis_tvalid)
                        vec_len_reg <= cfg_vec_len;
                end
                S_ACCUMULATE: begin
                    if (s_axis_tvalid) begin
                        vec_buf[elem_cnt] <= s_axis_tdata;
                        sum_sq   <= sum_sq + x_sq[47:0];
                        elem_cnt <= elem_cnt + 1;
                    end
                end
                S_RSQRT: begin
                    // TODO: Implement proper reciprocal sqrt (Newton-Raphson or LUT)
                    // Placeholder: rsqrt_val = 1 (identity normalization)
                    rsqrt_val <= {{(DATA_WIDTH-1){1'b0}}, 1'b1};
                    elem_cnt  <= 16'd0;
                end
                S_NORMALIZE: begin
                    elem_cnt <= elem_cnt + 1;
                end
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // Pass 2: Output normalized values: x_i * rsqrt * gamma_i
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_data  <= {DATA_WIDTH{1'b0}};
            out_valid <= 1'b0;
            out_last  <= 1'b0;
        end else if (state == S_NORMALIZE) begin
            // TODO: proper fixed-point multiply: vec_buf[elem_cnt] * rsqrt_val * gamma_rdata
            out_data  <= vec_buf[elem_cnt];  // Placeholder passthrough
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
    assign s_axis_tready = (state == S_ACCUMULATE) || (state == S_IDLE);
    assign m_axis_tdata  = out_data;
    assign m_axis_tvalid = out_valid;
    assign m_axis_tlast  = out_last;
    assign busy          = (state != S_IDLE);

    assign gamma_addr  = elem_cnt;
    assign gamma_rd_en = (state == S_NORMALIZE);

endmodule
