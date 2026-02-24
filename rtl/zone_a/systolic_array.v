// ============================================================================
// HARDCORE/FLEX — Parameterized Systolic Array
// ============================================================================
// NxN grid of processing elements for matrix multiplication.
// Weight-stationary dataflow:
//   - Weights loaded column-by-column before compute begins.
//   - Activations stream in from the west edge, row-by-row.
//   - Partial sums flow south, accumulating through each row.
//   - Results drain from the south edge after pipeline flush.
//
// Used for: QKV projection, output projection, expert FFN matmuls,
//           router logit computation.
//
// Supports tiled execution for matrices larger than the array:
//   host/controller tiles the matmul and accumulates across tiles.
//
// AXI-Stream interfaces for integration with the attention engine
// and expert router.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module systolic_array #(
    parameter ROWS         = `SA_ROWS,
    parameter COLS         = `SA_COLS,
    parameter WEIGHT_WIDTH = `WEIGHT_WIDTH,
    parameter ACT_WIDTH    = `ACT_WIDTH,
    parameter ACCUM_WIDTH  = `ACCUM_WIDTH
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // -----------------------------------------------------------------------
    // Control
    // -----------------------------------------------------------------------
    input  wire                    weight_load_en,  // Enable weight loading phase
    input  wire                    compute_en,      // Enable compute (MAC) phase
    input  wire                    drain_en,        // Enable result drain phase

    // -----------------------------------------------------------------------
    // Weight loading: column-by-column, ROWS weights per cycle
    // -----------------------------------------------------------------------
    input  wire [$clog2(COLS)-1:0]         weight_col_sel,
    input  wire [ROWS*WEIGHT_WIDTH-1:0]    weight_data,     // One column of weights

    // -----------------------------------------------------------------------
    // Activation input: AXI-Stream (one row of activations per beat)
    // -----------------------------------------------------------------------
    input  wire [COLS*ACT_WIDTH-1:0]       s_axis_act_tdata,
    input  wire                            s_axis_act_tvalid,
    output wire                            s_axis_act_tready,
    input  wire                            s_axis_act_tlast,

    // -----------------------------------------------------------------------
    // Result output: AXI-Stream (one column of results per beat)
    // -----------------------------------------------------------------------
    output wire [COLS*ACCUM_WIDTH-1:0]     m_axis_res_tdata,
    output wire                            m_axis_res_tvalid,
    input  wire                            m_axis_res_tready,
    output wire                            m_axis_res_tlast,

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------
    output wire                            busy
);

    // -----------------------------------------------------------------------
    // Internal wires: inter-PE connections
    // -----------------------------------------------------------------------
    // Activation wires: horizontal (west → east), one per row
    wire [ACT_WIDTH-1:0]   act_wire [0:ROWS-1][0:COLS];

    // Partial sum wires: vertical (north → south), one per column
    wire [ACCUM_WIDTH-1:0] psum_wire [0:ROWS][0:COLS-1];

    // Per-PE weight load signal (active when loading the PE's column)
    wire                   pe_weight_load [0:ROWS-1][0:COLS-1];

    // Per-PE weight data (slice from weight_data bus)
    wire [WEIGHT_WIDTH-1:0] pe_weight_in [0:ROWS-1];

    // -----------------------------------------------------------------------
    // FSM
    // -----------------------------------------------------------------------
    localparam [1:0]
        ST_IDLE    = 2'd0,
        ST_LOAD    = 2'd1,
        ST_COMPUTE = 2'd2,
        ST_DRAIN   = 2'd3;

    reg [1:0] state;
    reg [$clog2(ROWS+COLS):0] drain_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= ST_IDLE;
            drain_cnt <= 0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (weight_load_en)
                        state <= ST_LOAD;
                    else if (compute_en)
                        state <= ST_COMPUTE;
                end
                ST_LOAD: begin
                    if (!weight_load_en)
                        state <= ST_IDLE;
                end
                ST_COMPUTE: begin
                    if (!compute_en) begin
                        state     <= ST_DRAIN;
                        drain_cnt <= 0;
                    end
                end
                ST_DRAIN: begin
                    if (drain_cnt >= ROWS + COLS - 1)
                        state <= ST_IDLE;
                    else
                        drain_cnt <= drain_cnt + 1;
                end
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // Weight data slicing: distribute weight_data bus to per-row wires
    // -----------------------------------------------------------------------
    genvar wr;
    generate
        for (wr = 0; wr < ROWS; wr = wr + 1) begin : gen_weight_slice
            assign pe_weight_in[wr] = weight_data[wr*WEIGHT_WIDTH +: WEIGHT_WIDTH];
        end
    endgenerate

    // -----------------------------------------------------------------------
    // Activation input: feed west edge of each row
    // -----------------------------------------------------------------------
    genvar ar;
    generate
        for (ar = 0; ar < ROWS; ar = ar + 1) begin : gen_act_input
            assign act_wire[ar][0] = s_axis_act_tdata[ar*ACT_WIDTH +: ACT_WIDTH];
        end
    endgenerate

    // -----------------------------------------------------------------------
    // Partial sum input: north edge is zero (top of array)
    // -----------------------------------------------------------------------
    genvar pc;
    generate
        for (pc = 0; pc < COLS; pc = pc + 1) begin : gen_psum_zero
            assign psum_wire[0][pc] = {ACCUM_WIDTH{1'b0}};
        end
    endgenerate

    // -----------------------------------------------------------------------
    // PE Grid Instantiation
    // -----------------------------------------------------------------------
    genvar r, c;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : gen_row
            for (c = 0; c < COLS; c = c + 1) begin : gen_col

                assign pe_weight_load[r][c] = weight_load_en &&
                                               (weight_col_sel == c[$clog2(COLS)-1:0]);

                processing_element #(
                    .WEIGHT_WIDTH (WEIGHT_WIDTH),
                    .ACT_WIDTH    (ACT_WIDTH),
                    .ACCUM_WIDTH  (ACCUM_WIDTH)
                ) u_pe (
                    .clk         (clk),
                    .rst_n       (rst_n),
                    .weight_load (pe_weight_load[r][c]),
                    .enable      (state == ST_COMPUTE || state == ST_DRAIN),
                    .weight_in   (pe_weight_in[r]),
                    .act_in      (act_wire[r][c]),
                    .act_out     (act_wire[r][c+1]),
                    .psum_in     (psum_wire[r][c]),
                    .psum_out    (psum_wire[r+1][c])
                );
            end
        end
    endgenerate

    // -----------------------------------------------------------------------
    // Result output: south edge partial sums → AXI-Stream
    // -----------------------------------------------------------------------
    genvar rc;
    generate
        for (rc = 0; rc < COLS; rc = rc + 1) begin : gen_result
            assign m_axis_res_tdata[rc*ACCUM_WIDTH +: ACCUM_WIDTH] = psum_wire[ROWS][rc];
        end
    endgenerate

    assign m_axis_res_tvalid = (state == ST_DRAIN);
    assign m_axis_res_tlast  = (state == ST_DRAIN) && (drain_cnt == ROWS + COLS - 2);

    assign s_axis_act_tready = (state == ST_COMPUTE);
    assign busy              = (state != ST_IDLE);

endmodule
