// ============================================================================
// HARDCORE/FLEX — AXI-Lite Configuration Register Slave
// ============================================================================
// Standard AXI4-Lite slave interface exposing the HARDCORE/FLEX config
// register map. Written by host (PS) at model-load time to configure
// Zone A geometry before inference begins.
//
// Register map defined in hardcore_flex_defs.vh (REG_* offsets).
//
// Compliant with ARM AMBA AXI4-Lite specification:
//   - 32-bit data, 16-bit address (64KB space)
//   - No burst support (single-beat only)
//   - Write response on BVALID/BREADY
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module axi_lite_regs #(
    parameter ADDR_WIDTH = `AXIL_ADDR_WIDTH,
    parameter DATA_WIDTH = `AXIL_DATA_WIDTH
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // -----------------------------------------------------------------------
    // AXI4-Lite Slave Interface
    // -----------------------------------------------------------------------

    // Write address channel
    input  wire [ADDR_WIDTH-1:0]   s_axil_awaddr,
    input  wire                    s_axil_awvalid,
    output reg                     s_axil_awready,

    // Write data channel
    input  wire [DATA_WIDTH-1:0]   s_axil_wdata,
    input  wire [DATA_WIDTH/8-1:0] s_axil_wstrb,
    input  wire                    s_axil_wvalid,
    output reg                     s_axil_wready,

    // Write response channel
    output reg  [1:0]              s_axil_bresp,
    output reg                     s_axil_bvalid,
    input  wire                    s_axil_bready,

    // Read address channel
    input  wire [ADDR_WIDTH-1:0]   s_axil_araddr,
    input  wire                    s_axil_arvalid,
    output reg                     s_axil_arready,

    // Read data channel
    output reg  [DATA_WIDTH-1:0]   s_axil_rdata,
    output reg  [1:0]              s_axil_rresp,
    output reg                     s_axil_rvalid,
    input  wire                    s_axil_rready,

    // -----------------------------------------------------------------------
    // Config Register Outputs (directly wired to Zone A modules)
    // -----------------------------------------------------------------------
    output wire [DATA_WIDTH-1:0]   cfg_d_model,
    output wire [DATA_WIDTH-1:0]   cfg_n_heads,
    output wire [DATA_WIDTH-1:0]   cfg_d_head,
    output wire [DATA_WIDTH-1:0]   cfg_n_layers,
    output wire [DATA_WIDTH-1:0]   cfg_seq_len,
    output wire [DATA_WIDTH-1:0]   cfg_vocab_size,
    output wire [DATA_WIDTH-1:0]   cfg_n_experts,
    output wire [DATA_WIDTH-1:0]   cfg_top_k,
    output wire [DATA_WIDTH-1:0]   cfg_d_expert_ff,
    output wire [1:0]              cfg_quant_format,
    output wire [1:0]              cfg_attn_variant,
    output wire                    cfg_activation_fn,
    output wire                    cfg_start,
    output wire                    cfg_soft_reset,
    output wire [DATA_WIDTH-1:0]   cfg_weight_base_addr,
    output wire [DATA_WIDTH-1:0]   cfg_expert_tile_size,
    output wire                    cfg_prefetch_enable,
    
    // TurboQuant KV cache compression config
    output wire [15:0]             cfg_turboquant_cfg,    // {rot_seed_hi[7:0], qjl_en, mode, enable}
    output wire [15:0]             cfg_turboquant_rot_seed_lo,

    // Status input (from Zone A/B)
    input  wire                    status_busy,
    input  wire                    status_done,
    input  wire                    status_error
);

    // -----------------------------------------------------------------------
    // Register Storage
    // -----------------------------------------------------------------------
    localparam NUM_REGS = 32;
    reg [DATA_WIDTH-1:0] regs [0:NUM_REGS-1];

    // Internal write channel latches
    reg [ADDR_WIDTH-1:0] aw_addr_reg;
    reg                  aw_valid_reg;
    reg [DATA_WIDTH-1:0] w_data_reg;
    reg [DATA_WIDTH/8-1:0] w_strb_reg;
    reg                  w_valid_reg;

    integer i;

    // -----------------------------------------------------------------------
    // Write Transaction: capture address and data, write on both valid
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axil_awready <= 1'b0;
            s_axil_wready  <= 1'b0;
            s_axil_bvalid  <= 1'b0;
            s_axil_bresp   <= 2'b00;
            aw_valid_reg   <= 1'b0;
            w_valid_reg    <= 1'b0;
            for (i = 0; i < NUM_REGS; i = i + 1)
                regs[i] <= 32'd0;

            // Load defaults
            regs[`REG_D_MODEL      >> 2] <= `DEFAULT_D_MODEL;
            regs[`REG_N_HEADS      >> 2] <= `DEFAULT_N_HEADS;
            regs[`REG_D_HEAD       >> 2] <= `DEFAULT_D_HEAD;
            regs[`REG_N_LAYERS     >> 2] <= `DEFAULT_N_LAYERS;
            regs[`REG_SEQ_LEN      >> 2] <= `DEFAULT_SEQ_LEN;
            regs[`REG_VOCAB_SIZE   >> 2] <= `DEFAULT_VOCAB_SIZE;
            regs[`REG_N_EXPERTS    >> 2] <= `DEFAULT_N_EXPERTS;
            regs[`REG_TOP_K        >> 2] <= `DEFAULT_TOP_K;
            regs[`REG_D_EXPERT_FF  >> 2] <= `DEFAULT_D_EXPERT_FF;
        end else begin
            // Default: deassert readys
            s_axil_awready <= 1'b0;
            s_axil_wready  <= 1'b0;

            // Capture write address
            if (s_axil_awvalid && !aw_valid_reg) begin
                aw_addr_reg    <= s_axil_awaddr;
                aw_valid_reg   <= 1'b1;
                s_axil_awready <= 1'b1;
            end

            // Capture write data
            if (s_axil_wvalid && !w_valid_reg) begin
                w_data_reg   <= s_axil_wdata;
                w_strb_reg   <= s_axil_wstrb;
                w_valid_reg  <= 1'b1;
                s_axil_wready <= 1'b1;
            end

            // When both captured, perform write
            if (aw_valid_reg && w_valid_reg) begin
                // Byte-lane masking
                if (w_strb_reg[0]) regs[aw_addr_reg[ADDR_WIDTH-1:2]][7:0]   <= w_data_reg[7:0];
                if (w_strb_reg[1]) regs[aw_addr_reg[ADDR_WIDTH-1:2]][15:8]  <= w_data_reg[15:8];
                if (w_strb_reg[2]) regs[aw_addr_reg[ADDR_WIDTH-1:2]][23:16] <= w_data_reg[23:16];
                if (w_strb_reg[3]) regs[aw_addr_reg[ADDR_WIDTH-1:2]][31:24] <= w_data_reg[31:24];

                aw_valid_reg  <= 1'b0;
                w_valid_reg   <= 1'b0;
                s_axil_bvalid <= 1'b1;
                s_axil_bresp  <= 2'b00; // OKAY
            end

            // Write response handshake
            if (s_axil_bvalid && s_axil_bready)
                s_axil_bvalid <= 1'b0;
        end
    end

    // -----------------------------------------------------------------------
    // Read Transaction
    // -----------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axil_arready <= 1'b0;
            s_axil_rvalid  <= 1'b0;
            s_axil_rdata   <= {DATA_WIDTH{1'b0}};
            s_axil_rresp   <= 2'b00;
        end else begin
            s_axil_arready <= 1'b0;

            if (s_axil_arvalid && !s_axil_rvalid) begin
                s_axil_arready <= 1'b1;

                // Mux: status register is read-only, assembled from inputs
                if (s_axil_araddr == `REG_STATUS)
                    s_axil_rdata <= {29'd0, status_error, status_done, status_busy};
                else
                    s_axil_rdata <= regs[s_axil_araddr[ADDR_WIDTH-1:2]];

                s_axil_rvalid <= 1'b1;
                s_axil_rresp  <= 2'b00;
            end

            if (s_axil_rvalid && s_axil_rready)
                s_axil_rvalid <= 1'b0;
        end
    end

    // -----------------------------------------------------------------------
    // Output mappings: registers → config wires
    // -----------------------------------------------------------------------
    assign cfg_d_model          = regs[`REG_D_MODEL      >> 2];
    assign cfg_n_heads          = regs[`REG_N_HEADS      >> 2];
    assign cfg_d_head           = regs[`REG_D_HEAD       >> 2];
    assign cfg_n_layers         = regs[`REG_N_LAYERS     >> 2];
    assign cfg_seq_len          = regs[`REG_SEQ_LEN      >> 2];
    assign cfg_vocab_size       = regs[`REG_VOCAB_SIZE   >> 2];
    assign cfg_n_experts        = regs[`REG_N_EXPERTS    >> 2];
    assign cfg_top_k            = regs[`REG_TOP_K        >> 2];
    assign cfg_d_expert_ff      = regs[`REG_D_EXPERT_FF  >> 2];
    assign cfg_quant_format     = regs[`REG_QUANT_FORMAT >> 2][1:0];
    assign cfg_attn_variant     = regs[`REG_ATTN_VARIANT >> 2][1:0];
    assign cfg_activation_fn    = regs[`REG_ACTIVATION_FN >> 2][0];
    assign cfg_start            = regs[`REG_CONTROL      >> 2][0];
    assign cfg_soft_reset       = regs[`REG_CONTROL      >> 2][1];
    assign cfg_weight_base_addr = regs[`REG_WEIGHT_BASE_ADDR >> 2];
    assign cfg_expert_tile_size = regs[`REG_EXPERT_TILE_SIZE >> 2];
    assign cfg_prefetch_enable  = regs[`REG_PREFETCH_ENABLE  >> 2][0];
    
    // TurboQuant config: combine rot_seed_hi[7:0] with {qjl_en, mode, enable}
    assign cfg_turboquant_cfg      = regs[`REG_TURBOQUANT_CFG >> 2][15:0];
    assign cfg_turboquant_rot_seed_lo = regs[`REG_TURBOQUANT_ROT_SEED_LO >> 2][15:0];

endmodule
