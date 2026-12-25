// =============================================================================
// ENKI-1 (NAM) Blackwell-Class Dual-Die GPU Cluster Top-Level Integration
// File: rtl/top/enki1_cluster.sv
//
// Structural Integration:
//   - Die 0 Compute Cluster: streaming_multiprocessor (SM0) + l2_cache_slice (L2_D0)
//   - Die 1 Compute Cluster: streaming_multiprocessor (SM1) + l2_cache_slice (L2_D1)
//   - EnkiBridge-10T Coherent D2D Bridge (d2d_bridge) linking L2_D0 <-> L2_D1
//   - Dual-die HBM3e backing memory request/response ports
// =============================================================================
`timescale 1ns/1ps

module enki1_cluster #(
    parameter int NUM_WARPS  = 16,
    parameter int WARP_ID_W  = 4,
    parameter int NUM_REGS   = 32,
    parameter int REG_IDX_W  = 5,
    parameter int L2_SETS    = 64,
    parameter int L2_SET_W   = 6,
    parameter int L2_WAYS    = 4,
    parameter int L2_WAY_W   = 2
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // -------------------------------------------------------------------------
    // Die 0 SM Instruction Fetch & Tensor Core Operand Feed
    // -------------------------------------------------------------------------
    input  logic                 d0_fetch_valid,
    input  logic [WARP_ID_W-1:0] d0_fetch_warp_id,
    input  logic [3:0]           d0_fetch_opcode,
    input  logic [REG_IDX_W-1:0] d0_fetch_rd,
    input  logic [REG_IDX_W-1:0] d0_fetch_rs1,
    input  logic [REG_IDX_W-1:0] d0_fetch_rs2,
    input  logic [15:0]          d0_fetch_imm,
    output logic                 d0_fetch_ready,

    input  logic                 d0_rf_init_en,
    input  logic [WARP_ID_W-1:0] d0_rf_init_warp,
    input  logic [REG_IDX_W-1:0] d0_rf_init_reg,
    input  logic [31:0]          d0_rf_init_data,

    input  logic [32*16-1:0]     d0_tc_vec_a,
    input  logic [32*16-1:0]     d0_tc_vec_b,
    input  logic [7:0]           d0_tc_scale_a_e8m0,
    input  logic [7:0]           d0_tc_scale_b_e8m0,
    input  logic                 d0_tc_sparse_en,
    input  logic [31:0]          d0_tc_sparse_mask,

    // -------------------------------------------------------------------------
    // Die 1 SM Instruction Fetch & Tensor Core Operand Feed
    // -------------------------------------------------------------------------
    input  logic                 d1_fetch_valid,
    input  logic [WARP_ID_W-1:0] d1_fetch_warp_id,
    input  logic [3:0]           d1_fetch_opcode,
    input  logic [REG_IDX_W-1:0] d1_fetch_rd,
    input  logic [REG_IDX_W-1:0] d1_fetch_rs1,
    input  logic [REG_IDX_W-1:0] d1_fetch_rs2,
    input  logic [15:0]          d1_fetch_imm,
    output logic                 d1_fetch_ready,

    input  logic                 d1_rf_init_en,
    input  logic [WARP_ID_W-1:0] d1_rf_init_warp,
    input  logic [REG_IDX_W-1:0] d1_rf_init_reg,
    input  logic [31:0]          d1_rf_init_data,

    input  logic [32*16-1:0]     d1_tc_vec_a,
    input  logic [32*16-1:0]     d1_tc_vec_b,
    input  logic [7:0]           d1_tc_scale_a_e8m0,
    input  logic [7:0]           d1_tc_scale_b_e8m0,
    input  logic                 d1_tc_sparse_en,
    input  logic [31:0]          d1_tc_sparse_mask,

    // -------------------------------------------------------------------------
    // HBM3e Backing Memory Ports (Die 0 & Die 1)
    // -------------------------------------------------------------------------
    output logic                 hbm0_req_valid,
    output logic                 hbm0_req_we,
    output logic [39:0]          hbm0_req_addr,
    output logic [31:0]          hbm0_req_wdata,
    input  logic                 hbm0_req_ready,
    input  logic                 hbm0_resp_valid,
    input  logic [31:0]          hbm0_resp_rdata,

    output logic                 hbm1_req_valid,
    output logic                 hbm1_req_we,
    output logic [39:0]          hbm1_req_addr,
    output logic [31:0]          hbm1_req_wdata,
    input  logic                 hbm1_req_ready,
    input  logic                 hbm1_resp_valid,
    input  logic [31:0]          hbm1_resp_rdata,

    // Global Controls & RAS Fault Injection
    input  logic                 bar_release_all,
    input  logic                 inject_d2d_crc_err_0to1,
    input  logic                 inject_d2d_crc_err_1to0,

    // Cluster Status & Telemetry Outputs
    output logic [31:0]          d0_tmem_last_acc,
    output logic [31:0]          d1_tmem_last_acc,
    output logic                 d0_tma_done,
    output logic                 d1_tma_done,
    output logic [31:0]          d0_l2_hits,
    output logic [31:0]          d0_l2_snoops,
    output logic [31:0]          d1_l2_hits,
    output logic [31:0]          d1_l2_snoops,
    output logic [31:0]          d2d_flits_0to1,
    output logic [31:0]          d2d_flits_1to0,
    output logic [31:0]          d2d_crc_replays
);
    // -------------------------------------------------------------------------
    // Internal Interconnect Wires: SM <-> L2 per Die
    // -------------------------------------------------------------------------
    logic        sm0_mem_req_valid, sm0_mem_req_we, sm0_mem_req_ready, sm0_mem_resp_valid;
    logic [39:0] sm0_mem_req_addr;
    logic [31:0] sm0_mem_req_wdata, sm0_mem_resp_rdata;

    logic        sm1_mem_req_valid, sm1_mem_req_we, sm1_mem_req_ready, sm1_mem_resp_valid;
    logic [39:0] sm1_mem_req_addr;
    logic [31:0] sm1_mem_req_wdata, sm1_mem_resp_rdata;

    // Internal Interconnect Wires: L2_D0 <-> D2D Bridge <-> L2_D1
    logic        d0_tx_valid, d0_tx_ready, d0_rx_valid, d0_rx_ready;
    logic [2:0]  d0_tx_msg,   d0_rx_msg;
    logic [39:0] d0_tx_addr,  d0_rx_addr;
    logic [31:0] d0_tx_data,  d0_rx_data;

    logic        d1_tx_valid, d1_tx_ready, d1_rx_valid, d1_rx_ready;
    logic [2:0]  d1_tx_msg,   d1_rx_msg;
    logic [39:0] d1_tx_addr,  d1_rx_addr;
    logic [31:0] d1_tx_data,  d1_rx_data;

    // Unused/auxiliary telemetry wires
    logic        d0_tma_busy, d1_tma_busy;
    logic [31:0] d0_te_amax, d1_te_amax;
    logic [7:0]  d0_te_scale, d1_te_scale;
    logic [31:0] d0_issued, d0_stalls, d0_tma_cnt;
    logic [31:0] d1_issued, d1_stalls, d1_tma_cnt;
    logic [31:0] d0_l2_misses, d0_l2_wb, d1_l2_misses, d1_l2_wb;
    logic [4:0]  d0_tx_cred, d1_tx_cred;

    // -------------------------------------------------------------------------
    // Die 0 Streaming Multiprocessor (SM0)
    // -------------------------------------------------------------------------
    streaming_multiprocessor #(
        .SM_ID     (0),
        .NUM_WARPS (NUM_WARPS),
        .WARP_ID_W (WARP_ID_W),
        .NUM_REGS  (NUM_REGS),
        .REG_IDX_W (REG_IDX_W)
    ) u_sm_die0 (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .fetch_valid              (d0_fetch_valid),
        .fetch_warp_id            (d0_fetch_warp_id),
        .fetch_opcode             (d0_fetch_opcode),
        .fetch_rd                 (d0_fetch_rd),
        .fetch_rs1                (d0_fetch_rs1),
        .fetch_rs2                (d0_fetch_rs2),
        .fetch_imm                (d0_fetch_imm),
        .fetch_ready              (d0_fetch_ready),
        .rf_init_en               (d0_rf_init_en),
        .rf_init_warp             (d0_rf_init_warp),
        .rf_init_reg              (d0_rf_init_reg),
        .rf_init_data             (d0_rf_init_data),
        .tc_vec_a                 (d0_tc_vec_a),
        .tc_vec_b                 (d0_tc_vec_b),
        .tc_scale_a_e8m0          (d0_tc_scale_a_e8m0),
        .tc_scale_b_e8m0          (d0_tc_scale_b_e8m0),
        .tc_sparse_en             (d0_tc_sparse_en),
        .tc_sparse_mask           (d0_tc_sparse_mask),
        .mem_req_valid            (sm0_mem_req_valid),
        .mem_req_we               (sm0_mem_req_we),
        .mem_req_addr             (sm0_mem_req_addr),
        .mem_req_wdata            (sm0_mem_req_wdata),
        .mem_req_ready            (sm0_mem_req_ready),
        .mem_resp_valid           (sm0_mem_resp_valid),
        .mem_resp_rdata           (sm0_mem_resp_rdata),
        .bar_release_all          (bar_release_all),
        .tma_busy                 (d0_tma_busy),
        .tma_done_pulse           (d0_tma_done),
        .tmem_last_acc            (d0_tmem_last_acc),
        .te_amax_fp32             (d0_te_amax),
        .te_next_scale_e8m0       (d0_te_scale),
        .perf_issued_cnt          (d0_issued),
        .perf_stall_hazard_cnt    (d0_stalls),
        .perf_tma_tiles_completed (d0_tma_cnt)
    );

    // -------------------------------------------------------------------------
    // Die 0 Coherent L2 Cache Slice
    // -------------------------------------------------------------------------
    l2_cache_slice #(
        .DIE_ID    (0),
        .SLICE_ID  (0),
        .NUM_SETS  (L2_SETS),
        .SET_IDX_W (L2_SET_W),
        .NUM_WAYS  (L2_WAYS),
        .WAY_IDX_W (L2_WAY_W)
    ) u_l2_die0 (
        .clk             (clk),
        .rst_n           (rst_n),
        .sm_req_valid    (sm0_mem_req_valid),
        .sm_req_we       (sm0_mem_req_we),
        .sm_req_addr     (sm0_mem_req_addr),
        .sm_req_wdata    (sm0_mem_req_wdata),
        .sm_req_ready    (sm0_mem_req_ready),
        .sm_resp_valid   (sm0_mem_resp_valid),
        .sm_resp_rdata   (sm0_mem_resp_rdata),
        .d2d_tx_valid    (d0_tx_valid),
        .d2d_tx_msg_type (d0_tx_msg),
        .d2d_tx_addr     (d0_tx_addr),
        .d2d_tx_data     (d0_tx_data),
        .d2d_tx_ready    (d0_tx_ready),
        .d2d_rx_valid    (d0_rx_valid),
        .d2d_rx_msg_type (d0_rx_msg),
        .d2d_rx_addr     (d0_rx_addr),
        .d2d_rx_data     (d0_rx_data),
        .d2d_rx_ready    (d0_rx_ready),
        .hbm_req_valid   (hbm0_req_valid),
        .hbm_req_we      (hbm0_req_we),
        .hbm_req_addr    (hbm0_req_addr),
        .hbm_req_wdata   (hbm0_req_wdata),
        .hbm_req_ready   (hbm0_req_ready),
        .hbm_resp_valid  (hbm0_resp_valid),
        .hbm_resp_rdata  (hbm0_resp_rdata),
        .perf_hits       (d0_l2_hits),
        .perf_misses     (d0_l2_misses),
        .perf_snoops     (d0_l2_snoops),
        .perf_writebacks (d0_l2_wb)
    );

    // -------------------------------------------------------------------------
    // Die 1 Streaming Multiprocessor (SM1)
    // -------------------------------------------------------------------------
    streaming_multiprocessor #(
        .SM_ID     (1),
        .NUM_WARPS (NUM_WARPS),
        .WARP_ID_W (WARP_ID_W),
        .NUM_REGS  (NUM_REGS),
        .REG_IDX_W (REG_IDX_W)
    ) u_sm_die1 (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .fetch_valid              (d1_fetch_valid),
        .fetch_warp_id            (d1_fetch_warp_id),
        .fetch_opcode             (d1_fetch_opcode),
        .fetch_rd                 (d1_fetch_rd),
        .fetch_rs1                (d1_fetch_rs1),
        .fetch_rs2                (d1_fetch_rs2),
        .fetch_imm                (d1_fetch_imm),
        .fetch_ready              (d1_fetch_ready),
        .rf_init_en               (d1_rf_init_en),
        .rf_init_warp             (d1_rf_init_warp),
        .rf_init_reg              (d1_rf_init_reg),
        .rf_init_data             (d1_rf_init_data),
        .tc_vec_a                 (d1_tc_vec_a),
        .tc_vec_b                 (d1_tc_vec_b),
        .tc_scale_a_e8m0          (d1_tc_scale_a_e8m0),
        .tc_scale_b_e8m0          (d1_tc_scale_b_e8m0),
        .tc_sparse_en             (d1_tc_sparse_en),
        .tc_sparse_mask           (d1_tc_sparse_mask),
        .mem_req_valid            (sm1_mem_req_valid),
        .mem_req_we               (sm1_mem_req_we),
        .mem_req_addr             (sm1_mem_req_addr),
        .mem_req_wdata            (sm1_mem_req_wdata),
        .mem_req_ready            (sm1_mem_req_ready),
        .mem_resp_valid           (sm1_mem_resp_valid),
        .mem_resp_rdata           (sm1_mem_resp_rdata),
        .bar_release_all          (bar_release_all),
        .tma_busy                 (d1_tma_busy),
        .tma_done_pulse           (d1_tma_done),
        .tmem_last_acc            (d1_tmem_last_acc),
        .te_amax_fp32             (d1_te_amax),
        .te_next_scale_e8m0       (d1_te_scale),
        .perf_issued_cnt          (d1_issued),
        .perf_stall_hazard_cnt    (d1_stalls),
        .perf_tma_tiles_completed (d1_tma_cnt)
    );

    // -------------------------------------------------------------------------
    // Die 1 Coherent L2 Cache Slice
    // -------------------------------------------------------------------------
    l2_cache_slice #(
        .DIE_ID    (1),
        .SLICE_ID  (0),
        .NUM_SETS  (L2_SETS),
        .SET_IDX_W (L2_SET_W),
        .NUM_WAYS  (L2_WAYS),
        .WAY_IDX_W (L2_WAY_W)
    ) u_l2_die1 (
        .clk             (clk),
        .rst_n           (rst_n),
        .sm_req_valid    (sm1_mem_req_valid),
        .sm_req_we       (sm1_mem_req_we),
        .sm_req_addr     (sm1_mem_req_addr),
        .sm_req_wdata    (sm1_mem_req_wdata),
        .sm_req_ready    (sm1_mem_req_ready),
        .sm_resp_valid   (sm1_mem_resp_valid),
        .sm_resp_rdata   (sm1_mem_resp_rdata),
        .d2d_tx_valid    (d1_tx_valid),
        .d2d_tx_msg_type (d1_tx_msg),
        .d2d_tx_addr     (d1_tx_addr),
        .d2d_tx_data     (d1_tx_data),
        .d2d_tx_ready    (d1_tx_ready),
        .d2d_rx_valid    (d1_rx_valid),
        .d2d_rx_msg_type (d1_rx_msg),
        .d2d_rx_addr     (d1_rx_addr),
        .d2d_rx_data     (d1_rx_data),
        .d2d_rx_ready    (d1_rx_ready),
        .hbm_req_valid   (hbm1_req_valid),
        .hbm_req_we      (hbm1_req_we),
        .hbm_req_addr    (hbm1_req_addr),
        .hbm_req_wdata   (hbm1_req_wdata),
        .hbm_req_ready   (hbm1_req_ready),
        .hbm_resp_valid  (hbm1_resp_valid),
        .hbm_resp_rdata  (hbm1_resp_rdata),
        .perf_hits       (d1_l2_hits),
        .perf_misses     (d1_l2_misses),
        .perf_snoops     (d1_l2_snoops),
        .perf_writebacks (d1_l2_wb)
    );

    // -------------------------------------------------------------------------
    // EnkiBridge-10T Dual-Die Coherent Flit Bridge (Die 0 <-> Die 1)
    // -------------------------------------------------------------------------
    d2d_bridge #(
        .FLIT_WIDTH   (enki_pkg::D2D_FLIT_WIDTH),
        .NUM_CREDITS  (enki_pkg::D2D_CREDITS),
        .LINK_LATENCY (2)
    ) u_d2d_bridge (
        .clk                 (clk),
        .rst_n               (rst_n),
        .d0_tx_valid         (d0_tx_valid),
        .d0_tx_msg_type      (d0_tx_msg),
        .d0_tx_addr          (d0_tx_addr),
        .d0_tx_data          (d0_tx_data),
        .d0_tx_ready         (d0_tx_ready),
        .d0_rx_valid         (d0_rx_valid),
        .d0_rx_msg_type      (d0_rx_msg),
        .d0_rx_addr          (d0_rx_addr),
        .d0_rx_data          (d0_rx_data),
        .d0_rx_ready         (d0_rx_ready),
        .d1_tx_valid         (d1_tx_valid),
        .d1_tx_msg_type      (d1_tx_msg),
        .d1_tx_addr          (d1_tx_addr),
        .d1_tx_data          (d1_tx_data),
        .d1_tx_ready         (d1_tx_ready),
        .d1_rx_valid         (d1_rx_valid),
        .d1_rx_msg_type      (d1_rx_msg),
        .d1_rx_addr          (d1_rx_addr),
        .d1_rx_data          (d1_rx_data),
        .d1_rx_ready         (d1_rx_ready),
        .inject_crc_err_0to1 (inject_d2d_crc_err_0to1),
        .inject_crc_err_1to0 (inject_d2d_crc_err_1to0),
        .d0_tx_credits       (d0_tx_cred),
        .d1_tx_credits       (d1_tx_cred),
        .perf_flits_0to1     (d2d_flits_0to1),
        .perf_flits_1to0     (d2d_flits_1to0),
        .perf_crc_replays    (d2d_crc_replays)
    );

endmodule
