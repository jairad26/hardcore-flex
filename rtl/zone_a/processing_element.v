// ============================================================================
// HARDCORE/FLEX — Processing Element (PE)
// ============================================================================
// Single MAC unit for the weight-stationary systolic array.
//
// Dataflow: Weight-stationary
//   - Weight is loaded once and held in a local register.
//   - Activations stream through horizontally (west → east).
//   - Partial sums accumulate vertically (north → south).
//
// Precision: INT8 multiply → INT32 accumulate (Phase 1).
//   Parameterized for future INT4 / BF16 support.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module processing_element #(
    parameter WEIGHT_WIDTH = `WEIGHT_WIDTH,
    parameter ACT_WIDTH    = `ACT_WIDTH,
    parameter ACCUM_WIDTH  = `ACCUM_WIDTH
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // Control
    input  wire                    weight_load,   // Pulse: latch weight_in into local register
    input  wire                    enable,        // Compute enable (gate MAC when idle)

    // Weight input (loaded once per tile)
    input  wire [WEIGHT_WIDTH-1:0] weight_in,

    // Activation input (streams west → east)
    input  wire [ACT_WIDTH-1:0]    act_in,
    output reg  [ACT_WIDTH-1:0]    act_out,       // Forwarded to east neighbor

    // Partial sum (accumulates north → south)
    input  wire [ACCUM_WIDTH-1:0]  psum_in,
    output reg  [ACCUM_WIDTH-1:0]  psum_out
);

    // -----------------------------------------------------------------------
    // Local weight register (stationary)
    // -----------------------------------------------------------------------
    reg [WEIGHT_WIDTH-1:0] weight_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_reg <= {WEIGHT_WIDTH{1'b0}};
        end else if (weight_load) begin
            weight_reg <= weight_in;
        end
    end

    // -----------------------------------------------------------------------
    // MAC: psum_out = psum_in + (weight_reg * act_in)
    // -----------------------------------------------------------------------
    // Signed multiply: both weight and activation are signed INT8.
    // Product is 2*N bits; accumulated into ACCUM_WIDTH.
    // -----------------------------------------------------------------------
    wire signed [WEIGHT_WIDTH-1:0]  w_signed = $signed(weight_reg);
    wire signed [ACT_WIDTH-1:0]     a_signed = $signed(act_in);
    wire signed [WEIGHT_WIDTH+ACT_WIDTH-1:0] product = w_signed * a_signed;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            psum_out <= {ACCUM_WIDTH{1'b0}};
            act_out  <= {ACT_WIDTH{1'b0}};
        end else if (enable) begin
            psum_out <= $signed(psum_in) + $signed(product);
            act_out  <= act_in;  // Forward activation to east neighbor
        end
    end

endmodule
