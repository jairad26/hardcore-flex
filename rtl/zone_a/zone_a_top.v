// ============================================================================
// HARDCORE/FLEX — Zone A (HARDCORE) Top-Level
// ============================================================================
// Integrates all Zone A fixed-logic modules into a single pipeline:
//
//   Token Embedding → RMSNorm → Attention Engine → RMSNorm →
//   Expert Router → [prefetch hint → Zone B] → FFN → Activation → Output
//
// Interfaces:
//   - AXI-Lite slave: configuration register bank
//   - AXI-Stream slave: token embedding input
//   - AXI-Stream master: output logits / hidden state
//   - Prefetch hint bus: to Zone B streaming controller
//   - Weight BRAM ports: for all projection / router weights
//
// Topology is fixed at synthesis time. Geometry (d_model, n_heads, etc.)
// is runtime-configurable via AXI-Lite registers.
// ============================================================================

`include "rtl/common/hardcore_flex_defs.vh"

module zone_a_top #(
    parameter DATA_WIDTH    = `DATA_WIDTH_BF16,
    parameter SA_ROWS       = `SA_ROWS,
    parameter SA_COLS       = `SA_COLS,
    parameter ACCUM_WIDTH   = `ACCUM_WIDTH,
    parameter N_EXPERTS_MAX = 128,
    parameter TOP_K_MAX     = 8,
    parameter SEQ_LEN_MAX   = 2048,
    parameter D_MODEL_MAX   = 1024
) (
    input  wire                    clk,
    input  wire                    rst_n,

    // -----------------------------------------------------------------------
    // AXI4-Lite Slave (configuration from host)
    // -----------------------------------------------------------------------
    input  wire [`AXIL_ADDR_WIDTH-1:0]  s_axil_awaddr,
    input  wire                         s_axil_awvalid,
    output wire                         s_axil_awready,
    input  wire [`AXIL_DATA_WIDTH-1:0]  s_axil_wdata,
    input  wire [3:0]                   s_axil_wstrb,
    input  wire                         s_axil_wvalid,
    output wire                         s_axil_wready,
    output wire [1:0]                   s_axil_bresp,
    output wire                         s_axil_bvalid,
    input  wire                         s_axil_bready,
    input  wire [`AXIL_ADDR_WIDTH-1:0]  s_axil_araddr,
    input  wire                         s_axil_arvalid,
    output wire                         s_axil_arready,
    output wire [`AXIL_DATA_WIDTH-1:0]  s_axil_rdata,
    output wire [1:0]                   s_axil_rresp,
    output wire                         s_axil_rvalid,
    input  wire                         s_axil_rready,

    // -----------------------------------------------------------------------
    // AXI-Stream Slave: Token embeddings in
    // -----------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]   s_axis_token_tdata,
    input  wire                    s_axis_token_tvalid,
    output wire                    s_axis_token_tready,
    input  wire                    s_axis_token_tlast,

    // -----------------------------------------------------------------------
    // AXI-Stream Master: Output hidden state / logits
    // -----------------------------------------------------------------------
    output wire [DATA_WIDTH-1:0]   m_axis_output_tdata,
    output wire                    m_axis_output_tvalid,
    input  wire                    m_axis_output_tready,
    output wire                    m_axis_output_tlast,

    // -----------------------------------------------------------------------
    // Prefetch Hint Bus → Zone B Streaming Controller
    // -----------------------------------------------------------------------
    output wire [TOP_K_MAX*16-1:0]          prefetch_expert_indices,
    output wire [TOP_K_MAX*DATA_WIDTH-1:0]  prefetch_expert_weights,
    output wire [$clog2(TOP_K_MAX):0]       prefetch_k_count,
    output wire                             prefetch_valid,

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------
    output wire                    zone_a_busy,
    output wire                    zone_a_done
);

    // -----------------------------------------------------------------------
    // Config register bank
    // -----------------------------------------------------------------------
    wire [`AXIL_DATA_WIDTH-1:0] cfg_d_model, cfg_n_heads, cfg_d_head;
    wire [`AXIL_DATA_WIDTH-1:0] cfg_n_layers, cfg_seq_len, cfg_vocab_size;
    wire [`AXIL_DATA_WIDTH-1:0] cfg_n_experts, cfg_top_k, cfg_d_expert_ff;
    wire [1:0]                  cfg_quant_format, cfg_attn_variant;
    wire                        cfg_activation_fn, cfg_start, cfg_soft_reset;
    wire [`AXIL_DATA_WIDTH-1:0] cfg_weight_base_addr, cfg_expert_tile_size;
    wire                        cfg_prefetch_enable;
    wire [15:0]                 cfg_turboquant_cfg;
    wire [15:0]                 cfg_turboquant_rot_seed_lo;

    wire status_busy  = zone_a_busy;
    wire attn_done, router_done;

    axi_lite_regs u_config_regs (
        .clk                (clk),
        .rst_n              (rst_n),
        .s_axil_awaddr      (s_axil_awaddr),
        .s_axil_awvalid     (s_axil_awvalid),
        .s_axil_awready     (s_axil_awready),
        .s_axil_wdata       (s_axil_wdata),
        .s_axil_wstrb       (s_axil_wstrb),
        .s_axil_wvalid      (s_axil_wvalid),
        .s_axil_wready      (s_axil_wready),
        .s_axil_bresp       (s_axil_bresp),
        .s_axil_bvalid      (s_axil_bvalid),
        .s_axil_bready      (s_axil_bready),
        .s_axil_araddr      (s_axil_araddr),
        .s_axil_arvalid     (s_axil_arvalid),
        .s_axil_arready     (s_axil_arready),
        .s_axil_rdata       (s_axil_rdata),
        .s_axil_rresp       (s_axil_rresp),
        .s_axil_rvalid      (s_axil_rvalid),
        .s_axil_rready      (s_axil_rready),
        .cfg_d_model        (cfg_d_model),
        .cfg_n_heads        (cfg_n_heads),
        .cfg_d_head         (cfg_d_head),
        .cfg_n_layers       (cfg_n_layers),
        .cfg_seq_len        (cfg_seq_len),
        .cfg_vocab_size     (cfg_vocab_size),
        .cfg_n_experts      (cfg_n_experts),
        .cfg_top_k          (cfg_top_k),
        .cfg_d_expert_ff    (cfg_d_expert_ff),
        .cfg_quant_format   (cfg_quant_format),
        .cfg_attn_variant   (cfg_attn_variant),
        .cfg_activation_fn  (cfg_activation_fn),
        .cfg_start          (cfg_start),
        .cfg_soft_reset     (cfg_soft_reset),
        .cfg_weight_base_addr (cfg_weight_base_addr),
        .cfg_expert_tile_size (cfg_expert_tile_size),
        .cfg_prefetch_enable  (cfg_prefetch_enable),
        .cfg_turboquant_cfg   (cfg_turboquant_cfg),
        .cfg_turboquant_rot_seed_lo (cfg_turboquant_rot_seed_lo),
        .status_busy        (status_busy),
        .status_done        (zone_a_done),
        .status_error       (1'b0)
    );

    // -----------------------------------------------------------------------
    // Pre-attention RMSNorm
    // -----------------------------------------------------------------------
    wire [DATA_WIDTH-1:0] norm1_out_data;
    wire                  norm1_out_valid, norm1_out_last;

    rmsnorm #(
        .DATA_WIDTH  (DATA_WIDTH),
        .MAX_VEC_LEN (D_MODEL_MAX)
    ) u_pre_attn_norm (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_vec_len    (cfg_d_model[15:0]),
        .gamma_addr     (),   // TODO: connect to weight BRAM
        .gamma_rdata    ({DATA_WIDTH{1'b0}}),
        .gamma_rd_en    (),
        .s_axis_tdata   (s_axis_token_tdata),
        .s_axis_tvalid  (s_axis_token_tvalid),
        .s_axis_tready  (s_axis_token_tready),
        .s_axis_tlast   (s_axis_token_tlast),
        .m_axis_tdata   (norm1_out_data),
        .m_axis_tvalid  (norm1_out_valid),
        .m_axis_tready  (1'b1),
        .m_axis_tlast   (norm1_out_last),
        .busy           ()
    );

    // -----------------------------------------------------------------------
    // Attention Engine
    // -----------------------------------------------------------------------
    wire [DATA_WIDTH-1:0] attn_out_data;
    wire                  attn_out_valid, attn_out_last;
    wire                  attn_busy;

    attention_engine #(
        .DATA_WIDTH  (DATA_WIDTH),
        .SA_ROWS     (SA_ROWS),
        .SA_COLS     (SA_COLS)
    ) u_attention (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .cfg_d_model           (cfg_d_model),
        .cfg_n_heads           (cfg_n_heads),
        .cfg_d_head            (cfg_d_head),
        .cfg_seq_len           (cfg_seq_len),
        .cfg_attn_variant      (cfg_attn_variant),
        .cfg_turboquant_cfg    (cfg_turboquant_cfg),
        .cfg_turboquant_rot_seed_lo (cfg_turboquant_rot_seed_lo),
        .s_axis_hidden_tdata   (norm1_out_data),
        .s_axis_hidden_tvalid  (norm1_out_valid),
        .s_axis_hidden_tready  (),
        .s_axis_hidden_tlast   (norm1_out_last),
        .m_axis_attn_tdata     (attn_out_data),
        .m_axis_attn_tvalid    (attn_out_valid),
        .m_axis_attn_tready    (1'b1),
        .m_axis_attn_tlast     (attn_out_last),
        .weight_addr           (),  // TODO: connect to weight BRAM
        .weight_rdata          ({DATA_WIDTH{1'b0}}),
        .weight_rd_en          (),
        .kv_cache_addr         (),
        .kv_cache_wdata        (),
        .kv_cache_wr_en        (),
        .kv_cache_rdata        ({DATA_WIDTH{1'b0}}),
        .kv_cache_rd_en        (),
        .kv_compressed_addr    (),   // TODO: connect to compressed KV memory
        .kv_compressed_rd_en   (),
        .kv_compressed_rdata   (128'd0),
        .kv_compressed_valid   (1'b0),
        .tq_codebook_addr      (),   // TODO: connect to codebook BRAM
        .tq_codebook_rdata     ({DATA_WIDTH{1'b0}}),
        .tq_codebook_rd_en     (),
        .tq_rot_mat_addr       (),   // TODO: connect to rotation matrix BRAM
        .tq_rot_mat_rdata      ({DATA_WIDTH{1'b0}}),
        .tq_rot_mat_rd_en      (),
        .busy                  (attn_busy),
        .done                  (attn_done)
    );

    // -----------------------------------------------------------------------
    // Post-attention RMSNorm
    // -----------------------------------------------------------------------
    wire [DATA_WIDTH-1:0] norm2_out_data;
    wire                  norm2_out_valid, norm2_out_last;

    rmsnorm #(
        .DATA_WIDTH  (DATA_WIDTH),
        .MAX_VEC_LEN (D_MODEL_MAX)
    ) u_post_attn_norm (
        .clk            (clk),
        .rst_n          (rst_n),
        .cfg_vec_len    (cfg_d_model[15:0]),
        .gamma_addr     (),
        .gamma_rdata    ({DATA_WIDTH{1'b0}}),
        .gamma_rd_en    (),
        .s_axis_tdata   (attn_out_data),
        .s_axis_tvalid  (attn_out_valid),
        .s_axis_tready  (),
        .s_axis_tlast   (attn_out_last),
        .m_axis_tdata   (norm2_out_data),
        .m_axis_tvalid  (norm2_out_valid),
        .m_axis_tready  (1'b1),
        .m_axis_tlast   (norm2_out_last),
        .busy           ()
    );

    // -----------------------------------------------------------------------
    // Expert Router
    // -----------------------------------------------------------------------
    wire [DATA_WIDTH-1:0] expert_out_data;
    wire                  expert_out_valid, expert_out_last;
    wire                  router_busy;

    expert_router #(
        .DATA_WIDTH    (DATA_WIDTH),
        .N_EXPERTS_MAX (N_EXPERTS_MAX),
        .TOP_K_MAX     (TOP_K_MAX)
    ) u_expert_router (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .cfg_n_experts         (cfg_n_experts),
        .cfg_top_k             (cfg_top_k),
        .s_axis_hidden_tdata   (norm2_out_data),
        .s_axis_hidden_tvalid  (norm2_out_valid),
        .s_axis_hidden_tready  (),
        .s_axis_hidden_tlast   (norm2_out_last),
        .router_weight_addr    (),
        .router_weight_rdata   ({DATA_WIDTH{1'b0}}),
        .router_weight_rd_en   (),
        .m_axis_expert_tdata   (expert_out_data),
        .m_axis_expert_tvalid  (expert_out_valid),
        .m_axis_expert_tready  (1'b1),
        .m_axis_expert_tlast   (expert_out_last),
        .prefetch_expert_indices (prefetch_expert_indices),
        .prefetch_expert_weights (prefetch_expert_weights),
        .prefetch_k_count       (prefetch_k_count),
        .prefetch_valid         (prefetch_valid),
        .busy                   (router_busy),
        .done                   (router_done)
    );

    // -----------------------------------------------------------------------
    // Output: For now, route expert router output to top-level output.
    // In full pipeline, this feeds into FFN engine (Phase 1d) which reads
    // expert weights from Zone B BRAM cache.
    // -----------------------------------------------------------------------
    assign m_axis_output_tdata  = expert_out_data;
    assign m_axis_output_tvalid = expert_out_valid;
    assign m_axis_output_tlast  = expert_out_last;

    assign zone_a_busy = attn_busy || router_busy;
    assign zone_a_done = router_done;

endmodule
