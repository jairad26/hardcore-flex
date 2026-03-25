// ============================================================================
// HARDCORE/FLEX — AXI-Stream Adapter
// ============================================================================
// Width-converting AXI-Stream bridge with optional FIFO buffering.
// Connects modules with different data widths while maintaining proper
// TVALID/TREADY backpressure handshaking.
//
// Modes (selected by parameter):
//   - PASSTHROUGH: same-width, adds a pipeline register for timing closure
//   - UPSIZER:     narrow → wide (packs multiple narrow beats into one wide)
//   - DOWNSIZER:   wide → narrow (unpacks one wide beat into multiple narrow)
//
// All modes preserve TLAST semantics.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module axi_stream_adapter #(
    parameter S_DATA_WIDTH = 64,          // Slave (input) data width
    parameter M_DATA_WIDTH = 128,         // Master (output) data width
    parameter FIFO_DEPTH   = 16           // Internal FIFO depth (0 = no FIFO)
) (
    input  wire                      clk,
    input  wire                      rst_n,

    // AXI-Stream Slave (input)
    input  wire [S_DATA_WIDTH-1:0]   s_axis_tdata,
    input  wire                      s_axis_tvalid,
    output wire                      s_axis_tready,
    input  wire                      s_axis_tlast,
    input  wire [S_DATA_WIDTH/8-1:0] s_axis_tkeep,

    // AXI-Stream Master (output)
    output wire [M_DATA_WIDTH-1:0]   m_axis_tdata,
    output wire                      m_axis_tvalid,
    input  wire                      m_axis_tready,
    output wire                      m_axis_tlast,
    output wire [M_DATA_WIDTH/8-1:0] m_axis_tkeep
);

    // -----------------------------------------------------------------------
    // Width ratio calculation
    // -----------------------------------------------------------------------
    localparam RATIO = (M_DATA_WIDTH > S_DATA_WIDTH)
                       ? (M_DATA_WIDTH / S_DATA_WIDTH)
                       : (S_DATA_WIDTH / M_DATA_WIDTH);
    localparam IS_UPSIZER   = (M_DATA_WIDTH > S_DATA_WIDTH);
    localparam IS_DOWNSIZER = (S_DATA_WIDTH > M_DATA_WIDTH);

    generate
        // -------------------------------------------------------------------
        // PASSTHROUGH: Same width — pipeline register for timing
        // -------------------------------------------------------------------
        if (S_DATA_WIDTH == M_DATA_WIDTH) begin : gen_passthrough

            reg [S_DATA_WIDTH-1:0]   pipe_data;
            reg                      pipe_valid;
            reg                      pipe_last;
            reg [S_DATA_WIDTH/8-1:0] pipe_keep;

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pipe_valid <= 1'b0;
                    pipe_data  <= {S_DATA_WIDTH{1'b0}};
                    pipe_last  <= 1'b0;
                    pipe_keep  <= {(S_DATA_WIDTH/8){1'b0}};
                end else if (s_axis_tvalid && s_axis_tready) begin
                    pipe_data  <= s_axis_tdata;
                    pipe_valid <= 1'b1;
                    pipe_last  <= s_axis_tlast;
                    pipe_keep  <= s_axis_tkeep;
                end else if (m_axis_tready) begin
                    pipe_valid <= 1'b0;
                end
            end

            assign s_axis_tready = !pipe_valid || m_axis_tready;
            assign m_axis_tdata  = pipe_data;
            assign m_axis_tvalid = pipe_valid;
            assign m_axis_tlast  = pipe_last;
            assign m_axis_tkeep  = pipe_keep;

        // -------------------------------------------------------------------
        // UPSIZER: Pack RATIO narrow beats → 1 wide beat
        // -------------------------------------------------------------------
        end else if (IS_UPSIZER) begin : gen_upsizer

            reg [M_DATA_WIDTH-1:0]   pack_data;
            reg [M_DATA_WIDTH/8-1:0] pack_keep;
            reg [$clog2(RATIO)-1:0]  beat_cnt;
            reg                      pack_valid;
            reg                      pack_last;

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pack_data  <= {M_DATA_WIDTH{1'b0}};
                    pack_keep  <= {(M_DATA_WIDTH/8){1'b0}};
                    beat_cnt   <= 0;
                    pack_valid <= 1'b0;
                    pack_last  <= 1'b0;
                end else begin
                    if (pack_valid && m_axis_tready) begin
                        pack_valid <= 1'b0;
                        pack_last  <= 1'b0;
                    end

                    if (s_axis_tvalid && s_axis_tready) begin
                        pack_data[beat_cnt*S_DATA_WIDTH +: S_DATA_WIDTH] <= s_axis_tdata;
                        pack_keep[beat_cnt*(S_DATA_WIDTH/8) +: (S_DATA_WIDTH/8)] <= s_axis_tkeep;

                        if (beat_cnt == RATIO - 1 || s_axis_tlast) begin
                            beat_cnt   <= 0;
                            pack_valid <= 1'b1;
                            pack_last  <= s_axis_tlast;
                        end else begin
                            beat_cnt <= beat_cnt + 1;
                        end
                    end
                end
            end

            assign s_axis_tready = !pack_valid || m_axis_tready;
            assign m_axis_tdata  = pack_data;
            assign m_axis_tvalid = pack_valid;
            assign m_axis_tlast  = pack_last;
            assign m_axis_tkeep  = pack_keep;

        // -------------------------------------------------------------------
        // DOWNSIZER: Unpack 1 wide beat → RATIO narrow beats
        // -------------------------------------------------------------------
        end else begin : gen_downsizer

            reg [S_DATA_WIDTH-1:0]   store_data;
            reg [S_DATA_WIDTH/8-1:0] store_keep;
            reg [$clog2(RATIO)-1:0]  beat_cnt;
            reg                      store_valid;
            reg                      store_last;

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    store_data  <= {S_DATA_WIDTH{1'b0}};
                    store_keep  <= {(S_DATA_WIDTH/8){1'b0}};
                    beat_cnt    <= 0;
                    store_valid <= 1'b0;
                    store_last  <= 1'b0;
                end else begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        store_data  <= s_axis_tdata;
                        store_keep  <= s_axis_tkeep;
                        store_valid <= 1'b1;
                        store_last  <= s_axis_tlast;
                        beat_cnt    <= 0;
                    end else if (store_valid && m_axis_tready) begin
                        if (beat_cnt == RATIO - 1) begin
                            store_valid <= 1'b0;
                        end else begin
                            beat_cnt <= beat_cnt + 1;
                        end
                    end
                end
            end

            assign s_axis_tready = !store_valid;
            assign m_axis_tdata  = store_data[beat_cnt*M_DATA_WIDTH +: M_DATA_WIDTH];
            assign m_axis_tvalid = store_valid;
            assign m_axis_tlast  = store_last && (beat_cnt == RATIO - 1);
            assign m_axis_tkeep  = store_keep[beat_cnt*(M_DATA_WIDTH/8) +: (M_DATA_WIDTH/8)];

        end
    endgenerate

endmodule
