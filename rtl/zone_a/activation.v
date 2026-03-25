// ============================================================================
// HARDCORE/FLEX — Activation Function Unit
// ============================================================================
// Configurable nonlinear activation:
//   SiLU (Swish):  y = x * sigmoid(x)
//   GeLU:          y = x * Φ(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715*x³)))
//
// Selected at runtime via cfg_activation_fn register.
//
// Implementation strategy for FPGA:
//   - Piecewise-linear LUT approximation for sigmoid / erf
//   - Signed fixed-point arithmetic
//   - Single-cycle throughput after pipeline fill
//
// AXI-Stream in/out for pipeline integration.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module activation #(
    parameter DATA_WIDTH = `DATA_WIDTH_BF16,
    parameter LUT_DEPTH  = 256           // Depth of sigmoid/erf LUT
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // Configuration
    input  wire                    cfg_activation_fn,  // 0=SiLU, 1=GeLU

    // AXI-Stream input
    input  wire [DATA_WIDTH-1:0]   s_axis_tdata,
    input  wire                    s_axis_tvalid,
    output wire                    s_axis_tready,
    input  wire                    s_axis_tlast,

    // AXI-Stream output
    output wire [DATA_WIDTH-1:0]   m_axis_tdata,
    output wire                    m_axis_tvalid,
    input  wire                    m_axis_tready,
    output wire                    m_axis_tlast
);

    // -----------------------------------------------------------------------
    // Sigmoid LUT (piecewise linear approximation)
    // Maps signed input range to [0, 1) in unsigned fixed-point.
    // For SiLU: output = x * sigmoid_lut[x]
    // -----------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] sigmoid_lut [0:LUT_DEPTH-1];

    // LUT initialization (uniform approximation of sigmoid)
    // Range: input [-8, +8) mapped to LUT index [0, 255]
    // Output: sigmoid(x) in Q0.16 fixed-point
    integer i;
    initial begin
        for (i = 0; i < LUT_DEPTH; i = i + 1) begin
            // Linear ramp approximation: sigmoid ≈ i/LUT_DEPTH
            // TODO: Replace with proper piecewise-linear coefficients
            sigmoid_lut[i] = (i * ((1 << DATA_WIDTH) - 1)) / (LUT_DEPTH - 1);
        end
    end

    // -----------------------------------------------------------------------
    // Pipeline registers (3-stage: input → LUT → multiply → output)
    // -----------------------------------------------------------------------

    // Stage 1: Input latch + LUT address computation
    reg [DATA_WIDTH-1:0]   s1_data;
    reg                    s1_valid;
    reg                    s1_last;
    reg [DATA_WIDTH-1:0]   s1_fn_sel;  // Latched activation function
    wire [$clog2(LUT_DEPTH)-1:0] lut_addr;

    // Map signed input to unsigned LUT index
    // Shift from signed range to [0, LUT_DEPTH)
    assign lut_addr = s1_data[DATA_WIDTH-1:DATA_WIDTH-$clog2(LUT_DEPTH)];

    // Stage 2: LUT output + multiply
    reg [DATA_WIDTH-1:0]   s2_x;
    reg [DATA_WIDTH-1:0]   s2_sigma;   // sigmoid(x) or Φ(x) from LUT
    reg                    s2_valid;
    reg                    s2_last;
    reg                    s2_fn_sel;

    // Stage 3: Output
    reg [DATA_WIDTH-1:0]   s3_data;
    reg                    s3_valid;
    reg                    s3_last;

    // Product for x * sigmoid(x) or x * Φ(x)
    wire signed [2*DATA_WIDTH-1:0] product = $signed(s2_x) * $signed(s2_sigma);

    // -----------------------------------------------------------------------
    // Pipeline logic
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_data   <= {DATA_WIDTH{1'b0}};
            s1_valid  <= 1'b0;
            s1_last   <= 1'b0;
            s1_fn_sel <= {DATA_WIDTH{1'b0}};

            s2_x      <= {DATA_WIDTH{1'b0}};
            s2_sigma  <= {DATA_WIDTH{1'b0}};
            s2_valid  <= 1'b0;
            s2_last   <= 1'b0;
            s2_fn_sel <= 1'b0;

            s3_data   <= {DATA_WIDTH{1'b0}};
            s3_valid  <= 1'b0;
            s3_last   <= 1'b0;
        end else begin
            // Stage 1: Capture input
            if (s_axis_tvalid && s_axis_tready) begin
                s1_data   <= s_axis_tdata;
                s1_valid  <= 1'b1;
                s1_last   <= s_axis_tlast;
                s1_fn_sel <= {15'd0, cfg_activation_fn};
            end else if (s2_valid || !s1_valid) begin
                s1_valid <= 1'b0;
            end

            // Stage 2: LUT lookup
            if (s1_valid) begin
                s2_x      <= s1_data;
                s2_sigma  <= sigmoid_lut[lut_addr]; // Same LUT for SiLU/GeLU (placeholder)
                s2_valid  <= 1'b1;
                s2_last   <= s1_last;
                s2_fn_sel <= s1_fn_sel[0];
            end else begin
                s2_valid <= 1'b0;
            end

            // Stage 3: Multiply x * activation(x)
            if (s2_valid) begin
                // SiLU: x * sigmoid(x)
                // GeLU: x * Φ(x) — same structure, different LUT contents
                s3_data  <= product[2*DATA_WIDTH-2 -: DATA_WIDTH]; // Take upper bits
                s3_valid <= 1'b1;
                s3_last  <= s2_last;
            end else if (m_axis_tready) begin
                s3_valid <= 1'b0;
            end
        end
    end

    // -----------------------------------------------------------------------
    // Backpressure: ready when pipeline can accept
    // -----------------------------------------------------------------------
    assign s_axis_tready = !s1_valid || !s2_valid || m_axis_tready;
    assign m_axis_tdata  = s3_data;
    assign m_axis_tvalid = s3_valid;
    assign m_axis_tlast  = s3_last;

endmodule
