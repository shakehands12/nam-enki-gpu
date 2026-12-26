// =============================================================================
// ENKI-1 (NAM) Executable Top-Level SoC
// File: rtl/top/enki1_soc_top.sv
//
// Connects:
//   - axi4_lite_ctrl   : 32-bit AXI4-Lite Host CSR / IMEM / DMEM / VTILE / QTILE / PMU
//   - jtag_dft_pmu     : IEEE 1149.1 JTAG TAP + DFT scan + ICG + PMU counters
//   - 256x64b IMEM     : CUNEI v2.0 64-bit instruction memory
//   - 256x32b DMEM     : On-chip scalar/register/descriptor data RAM:
//                          0..31   : R0..R31 (SIMT RF)
//                          32..63  : S0..S31 (SMEM)
//                          64..95  : T0..T31 (TMEM FP32 accumulators)
//                          96..127 : Q0..Q31 (MXFP4 lane0 words)
//                          128..159: Q0..Q31 E8M0 shared block scales
//                          160..191: G0..G31 (HBM Global descriptors/words)
//   - 256x32b VTILE    : 8 x 32-lane FP32 vector tile memory (1-word/cycle burst)
//   - 32x32b  QTILE    : 8 x 128-bit MXFP4 packed tile memory (4x32b/tile burst)
//   - cunei_decoder    : 64-bit CUNEI v2.0 instruction decoder (16 opcodes)
//   - fp32_fma_pipe    : 6-stage IEEE-754 FP32 FMA (VADD/VMUL/VSUB/ACT.SILU)
//   - softmax_row_unit : Hardware IEEE-754 FP32 row-softmax (SOFTMAX.ROW, 0x08)
//   - ocp_mx_quantizer : Timing-closed TE v2 H32 + E8M0 Half-Scale MXFP4 quantizer
//   - mx_tensor_core   : 8-stage 5th-Gen MXFP4/BF16 Tensor Core (MMA.MXFP4/BF16)
//   - hbm_controller   : 16-bank HBM3e/HBM4 controller with SECDED (TMA.LOAD/STORE)
// =============================================================================
`timescale 1ns/1ps

module enki1_soc_top #(
    parameter logic [31:0] SILICON_IDCODE = 32'hE4C1_0001
) (
    input  logic        clk,
    input  logic        rst_n,

    // AXI4-Lite Host Control Slave Interface
    input  logic [11:0] s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [11:0] s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // IEEE 1149.1 JTAG & DFT Interface
    input  logic        jtag_tck,
    input  logic        jtag_trst_n,
    input  logic        jtag_tms,
    input  logic        jtag_tdi,
    output logic        jtag_tdo,
    input  logic        dft_scan_en,
    input  logic        dft_scan_in,
    output logic        dft_scan_out,

    // Top-level Status & Telemetry
    output logic        soc_running,
    output logic        soc_halted,
    output logic [7:0]  soc_pc,
    output logic [31:0] soc_last_result,
    output logic [31:0] pmu_cycles,
    output logic [31:0] pmu_inst_retired,
    output logic [31:0] pmu_tc_active_cycles,
    output logic [31:0] pmu_hbm_ops
);

    // -------------------------------------------------------------------------
    // Helper: Map 8-bit CUNEI Register/Tile ID -> 8-bit DMEM Word Index
    // -------------------------------------------------------------------------
    function automatic logic [7:0] id_to_dmem(input logic [7:0] id);
        begin
            if (id <= 8'h1F)      id_to_dmem = {3'd0, id[4:0]};
            else if (id <= 8'h3F) id_to_dmem = {3'd0, id[4:0]};
            else if (id <= 8'h5F) id_to_dmem = 8'd32  + {3'd0, id[4:0]};
            else if (id <= 8'h7F) id_to_dmem = 8'd64  + {3'd0, id[4:0]};
            else if (id <= 8'h9F) id_to_dmem = 8'd96  + {3'd0, id[4:0]};
            else if (id <= 8'hBF) id_to_dmem = 8'd160 + {3'd0, id[4:0]};
            else                  id_to_dmem = 8'd0;
        end
    endfunction

    // -------------------------------------------------------------------------
    // On-Chip Memories: IMEM, DMEM, 32-Lane VTILE Bank, and MXFP4 QTILE Bank
    // -------------------------------------------------------------------------
    logic [63:0] imem      [0:255];
    logic [31:0] dmem      [0:255];
    logic [31:0] vtile_ram [0:255]; // 8 FP32 tiles x 32 lanes
    logic [31:0] qtile_ram [0:31];  // 8 MXFP4 tiles x 4 words (128b/tile)
    logic [7:0]  vtile_valid;
    logic [7:0]  qtile_valid;

    // AXI4-Lite CSR Control Wires
    logic        ctrl_start_pulse, ctrl_soft_rst_pulse, ctrl_pmu_clear_pulse, ctrl_cg_en;
    logic        imem_we;
    logic [7:0]  imem_waddr;
    logic [63:0] imem_wdata;
    logic        dmem_host_we;
    logic [7:0]  dmem_host_waddr, dmem_host_raddr;
    logic [31:0] dmem_host_wdata, dmem_host_rdata;
    logic        vtile_host_we;
    logic [7:0]  vtile_host_waddr, vtile_host_raddr;
    logic [31:0] vtile_host_wdata, vtile_host_rdata;
    logic        qtile_host_we;
    logic [4:0]  qtile_host_waddr, qtile_host_raddr;
    logic [31:0] qtile_host_wdata, qtile_host_rdata;

    logic        stat_illegal;
    logic [3:0]  tap_state_unused;
    logic        clk_gated_unused;

    assign dmem_host_rdata  = dmem[dmem_host_raddr];
    assign vtile_host_rdata = vtile_ram[vtile_host_raddr];
    assign qtile_host_rdata = qtile_ram[qtile_host_raddr];

    axi4_lite_ctrl #(
        .SILICON_IDCODE (SILICON_IDCODE)
    ) u_axi_ctrl (
        .clk                  (clk),
        .rst_n                (rst_n),
        .s_axi_awaddr         (s_axi_awaddr),
        .s_axi_awvalid        (s_axi_awvalid),
        .s_axi_awready        (s_axi_awready),
        .s_axi_wdata          (s_axi_wdata),
        .s_axi_wstrb          (s_axi_wstrb),
        .s_axi_wvalid         (s_axi_wvalid),
        .s_axi_wready         (s_axi_wready),
        .s_axi_bresp          (s_axi_bresp),
        .s_axi_bvalid         (s_axi_bvalid),
        .s_axi_bready         (s_axi_bready),
        .s_axi_araddr         (s_axi_araddr),
        .s_axi_arvalid        (s_axi_arvalid),
        .s_axi_arready        (s_axi_arready),
        .s_axi_rdata          (s_axi_rdata),
        .s_axi_rresp          (s_axi_rresp),
        .s_axi_rvalid         (s_axi_rvalid),
        .s_axi_rready         (s_axi_rready),
        .ctrl_start_pulse     (ctrl_start_pulse),
        .ctrl_soft_rst_pulse  (ctrl_soft_rst_pulse),
        .ctrl_pmu_clear_pulse (ctrl_pmu_clear_pulse),
        .ctrl_cg_en           (ctrl_cg_en),
        .imem_we              (imem_we),
        .imem_waddr           (imem_waddr),
        .imem_wdata           (imem_wdata),
        .dmem_we              (dmem_host_we),
        .dmem_waddr           (dmem_host_waddr),
        .dmem_wdata           (dmem_host_wdata),
        .dmem_raddr           (dmem_host_raddr),
        .dmem_rdata           (dmem_host_rdata),
        .vtile_we             (vtile_host_we),
        .vtile_waddr          (vtile_host_waddr),
        .vtile_wdata          (vtile_host_wdata),
        .vtile_raddr          (vtile_host_raddr),
        .vtile_rdata          (vtile_host_rdata),
        .qtile_we             (qtile_host_we),
        .qtile_waddr          (qtile_host_waddr),
        .qtile_wdata          (qtile_host_wdata),
        .qtile_raddr          (qtile_host_raddr),
        .qtile_rdata          (qtile_host_rdata),
        .stat_running         (soc_running),
        .stat_halted          (soc_halted),
        .stat_illegal         (stat_illegal),
        .stat_pc              (soc_pc),
        .pmu_cycles           (pmu_cycles),
        .pmu_inst_retired     (pmu_inst_retired),
        .pmu_tc_active        (pmu_tc_active_cycles),
        .pmu_hbm_ops          (pmu_hbm_ops),
        .last_result          (soc_last_result)
    );

    // -------------------------------------------------------------------------
    // JTAG + DFT + ICG + Hardware PMU
    // -------------------------------------------------------------------------
    logic evt_inst_retired, evt_tc_active, evt_hbm_op;

    jtag_dft_pmu #(
        .SILICON_IDCODE (SILICON_IDCODE)
    ) u_jtag_pmu (
        .sys_clk              (clk),
        .sys_rst_n            (rst_n),
        .tck                  (jtag_tck),
        .trst_n               (jtag_trst_n),
        .tms                  (jtag_tms),
        .tdi                  (jtag_tdi),
        .tdo                  (jtag_tdo),
        .tap_state_out        (tap_state_unused),
        .scan_en              (dft_scan_en),
        .scan_in              (dft_scan_in),
        .scan_out             (dft_scan_out),
        .cg_en                (ctrl_cg_en),
        .clk_gated            (clk_gated_unused),
        .pmu_enable           (soc_running),
        .pmu_clear            (ctrl_pmu_clear_pulse),
        .pmu_jtag_sel         (2'd0),
        .evt_inst_retired     (evt_inst_retired),
        .evt_tc_active        (evt_tc_active),
        .evt_hbm_op           (evt_hbm_op),
        .pmu_cycles           (pmu_cycles),
        .pmu_inst_retired     (pmu_inst_retired),
        .pmu_tc_active_cycles (pmu_tc_active_cycles),
        .pmu_hbm_ops          (pmu_hbm_ops)
    );

    // -------------------------------------------------------------------------
    // CUNEI v2.0 64-bit Instruction Decoder (16 opcodes, untouched)
    // -------------------------------------------------------------------------
    logic [63:0] ir_reg;
    logic        ir_valid;
    logic [7:0]  dec_opcode, dec_dst, dec_src1, dec_src2, dec_flags;
    logic [23:0] dec_imm24;
    logic        dec_trans_b_imm, dec_zero_acc, dec_sparse, dec_async;
    logic        dec_hadamard, dec_half_scale;
    logic [2:0]  dec_unit, dec_dst_space;
    logic [3:0]  dec_sm_op;
    logic [1:0]  dec_tc_prec;
    logic        dec_tma_store, dec_writes_dst, dec_is_bar, dec_is_halt, dec_illegal;

    cunei_decoder u_cunei_dec (
        .in_valid         (ir_valid),
        .instr            (ir_reg),
        .opcode           (dec_opcode),
        .dst_id           (dec_dst),
        .src1_id          (dec_src1),
        .src2_id          (dec_src2),
        .flags            (dec_flags),
        .imm24            (dec_imm24),
        .flag_trans_b_imm (dec_trans_b_imm),
        .flag_zero_acc    (dec_zero_acc),
        .flag_sparse      (dec_sparse),
        .flag_async       (dec_async),
        .flag_hadamard    (dec_hadamard),
        .flag_half_scale  (dec_half_scale),
        .exec_unit        (dec_unit),
        .sm_opcode        (dec_sm_op),
        .tc_prec_mode     (dec_tc_prec),
        .dst_space        (dec_dst_space),
        .tma_is_store     (dec_tma_store),
        .writes_dst       (dec_writes_dst),
        .is_barrier       (dec_is_bar),
        .is_halt          (dec_is_halt),
        .illegal_instr    (dec_illegal)
    );

    // -------------------------------------------------------------------------
    // Execution Units: FMA, Hardware SOFTMAX.ROW, Quantizer, Tensor Core, HBM
    // -------------------------------------------------------------------------
    logic        fma_in_valid, fma_out_valid;
    logic [31:0] fma_a, fma_b, fma_c, fma_res;
    logic [3:0]  fma_tag_out;
    logic        fma_nan, fma_inf, fma_zero, fma_ovf;

    fp32_fma_pipe u_fma (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (fma_in_valid),
        .a             (fma_a),
        .b             (fma_b),
        .c             (fma_c),
        .tag_in        (4'd0),
        .out_valid     (fma_out_valid),
        .res           (fma_res),
        .tag_out       (fma_tag_out),
        .flag_nan      (fma_nan),
        .flag_inf      (fma_inf),
        .flag_zero     (fma_zero),
        .flag_overflow (fma_ovf)
    );

    logic            sm_in_valid, sm_out_valid;
    logic [3:0]      sm_row_len_q;
    logic            sm_causal_en_q;
    logic [2:0]      sm_causal_row_q;
    logic [8*32-1:0] sm_logits_q, sm_out_probs, sm_probs_q;

    softmax_row_unit u_softmax (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (sm_in_valid),
        .row_len    (sm_row_len_q),
        .causal_en  (sm_causal_en_q),
        .causal_row (sm_causal_row_q),
        .in_logits  (sm_logits_q),
        .out_valid  (sm_out_valid),
        .out_probs  (sm_out_probs)
    );

    logic             q_in_valid, q_out_valid;
    logic             q_hadamard_q, q_half_scale_q, q_half_scale_chosen;
    logic [32*32-1:0] q_vec_fp32_q;
    logic [32*4-1:0]  q_vec_mxfp4, q_res_buf_q;
    logic [7:0]       q_scale_e8m0;
    logic [31:0]      q_amax_fp32;

    ocp_mx_quantizer #(.BLOCK_SIZE(32)) u_quant (
        .clk               (clk),
        .rst_n             (rst_n),
        .in_valid          (q_in_valid),
        .vec_fp32          (q_vec_fp32_q),
        .hadamard_en       (q_hadamard_q),
        .half_scale_en     (q_half_scale_q),
        .out_valid         (q_out_valid),
        .vec_mxfp4         (q_vec_mxfp4),
        .scale_e8m0        (q_scale_e8m0),
        .amax_fp32         (q_amax_fp32),
        .half_scale_chosen (q_half_scale_chosen)
    );

    logic             tc_in_valid, tc_out_valid;
    logic [1:0]       tc_prec_q;
    logic             tc_sparse_q;
    logic [127:0]     tc_mxfp4_a_q, tc_mxfp4_b_q;
    logic [32*16-1:0] tc_vec_a, tc_vec_b;
    logic [7:0]       tc_scale_a, tc_scale_b;
    logic [31:0]      tc_acc_in, tc_acc_out, tc_amax_out;
    logic [3:0]       tc_tag_out;
    logic [7:0]       tc_next_scale;

    mx_tensor_core #(.VEC_LEN(32)) u_tc (
        .clk                (clk),
        .rst_n              (rst_n),
        .in_valid           (tc_in_valid),
        .prec_mode          (tc_prec_q),
        .sparse_2_4_en      (tc_sparse_q),
        .sparse_mask        (32'h5555_5555),
        .tag_in             (4'd0),
        .vec_a              (tc_vec_a),
        .vec_b              (tc_vec_b),
        .scale_a_e8m0       (tc_scale_a),
        .scale_b_e8m0       (tc_scale_b),
        .acc_in_fp32        (tc_acc_in),
        .out_valid          (tc_out_valid),
        .tag_out            (tc_tag_out),
        .acc_out_fp32       (tc_acc_out),
        .te_amax_fp32       (tc_amax_out),
        .te_next_scale_e8m0 (tc_next_scale)
    );

    logic        hbm_req_valid, hbm_req_we, hbm_req_ready, hbm_resp_valid;
    logic [23:0] hbm_req_addr;
    logic [31:0] hbm_req_wdata, hbm_resp_rdata;
    logic        hbm_sbe, hbm_dbe;
    logic [31:0] hbm_hits, hbm_misses, hbm_conf, hbm_refs, hbm_sbe_c, hbm_dbe_c;

    hbm_controller #(
        .NUM_BANKS    (16),
        .T_RCD        (2),
        .T_RP         (2),
        .T_CL         (1),
        .T_RFC        (4),
        .REF_INTERVAL (512)
    ) u_hbm (
        .clk                (clk),
        .rst_n              (rst_n),
        .req_valid          (hbm_req_valid),
        .req_we             (hbm_req_we),
        .req_addr           (hbm_req_addr),
        .req_wdata          (hbm_req_wdata),
        .req_ready          (hbm_req_ready),
        .resp_valid         (hbm_resp_valid),
        .resp_rdata         (hbm_resp_rdata),
        .ecc_sbe_corrected  (hbm_sbe),
        .ecc_dbe_detected   (hbm_dbe),
        .inject_1b_err      (1'b0),
        .inject_2b_err      (1'b0),
        .inject_bit_pos     (6'd0),
        .perf_row_hits      (hbm_hits),
        .perf_row_misses    (hbm_misses),
        .perf_row_conflicts (hbm_conf),
        .perf_refreshes     (hbm_refs),
        .perf_sbe_cnt       (hbm_sbe_c),
        .perf_dbe_cnt       (hbm_dbe_c)
    );

    // -------------------------------------------------------------------------
    // Main SoC Fetch / Decode / Execute / Burst-Tile / Retire FSM
    // -------------------------------------------------------------------------
    localparam logic [3:0] SOC_IDLE        = 4'd0;
    localparam logic [3:0] SOC_FETCH       = 4'd1;
    localparam logic [3:0] SOC_EXEC        = 4'd2;
    localparam logic [3:0] SOC_WAIT_FMA    = 4'd3;
    localparam logic [3:0] SOC_WAIT_TC     = 4'd4;
    localparam logic [3:0] SOC_WAIT_QUANT  = 4'd5;
    localparam logic [3:0] SOC_WAIT_HBM    = 4'd6;
    localparam logic [3:0] SOC_HALTED      = 4'd7;
    localparam logic [3:0] SOC_QUANT_LOAD  = 4'd8;
    localparam logic [3:0] SOC_QUANT_STORE = 4'd9;
    localparam logic [3:0] SOC_TC_LOAD     = 4'd10;
    localparam logic [3:0] SOC_SM_LOAD     = 4'd11;
    localparam logic [3:0] SOC_WAIT_SM     = 4'd12;
    localparam logic [3:0] SOC_SM_STORE    = 4'd13;

    logic [3:0]  soc_state;
    logic [7:0]  dst_dmem_q, src1_dmem_q, src2_dmem_q;
    logic [4:0]  dst_slot_q;
    logic [2:0]  src1_tile_q, src2_tile_q;
    logic        src1_qtile_en_q, src2_qtile_en_q, dst_qtile_en_q;
    logic [4:0]  burst_cnt_q;
    logic        tma_is_store_q;
    logic        silu_pass2_q;
    logic [31:0] silu_x_q;
    logic [31:0] src1_word_q, src2_word_q;

    assign soc_running   = (soc_state != SOC_IDLE) && (soc_state != SOC_HALTED);
    assign soc_halted    = (soc_state == SOC_HALTED);
    assign evt_tc_active = (soc_state == SOC_WAIT_TC);

    // Precomputed DMEM / Tile indices (avoids function call on NBA LHS for Verilator 5.032)
    wire [7:0] dec_dst_idx   = id_to_dmem(dec_dst);
    wire [7:0] dec_src1_idx  = id_to_dmem(dec_src1);
    wire [7:0] dec_src2_idx  = id_to_dmem(dec_src2);
    wire [7:0] vtile_rd_addr = {src1_tile_q, burst_cnt_q};
    wire [4:0] qtile_wr_addr = {dst_slot_q[2:0], burst_cnt_q[1:0]};
    wire [4:0] qtile_ra_addr = {src1_tile_q, burst_cnt_q[1:0]};
    wire [4:0] qtile_rb_addr = {src2_tile_q, burst_cnt_q[1:0]};
    wire [7:0] sm_rd_addr    = src1_dmem_q + {5'd0, burst_cnt_q[2:0]};
    wire [7:0] sm_wr_addr    = dst_dmem_q  + {5'd0, burst_cnt_q[2:0]};

    // Gate VTILE/QTILE bank accesses strictly to slots 0..7 (slot[4:3] == 2'b00)
    wire dec_src1_vtile_ok = (dec_src1[4:3] == 2'b00) && vtile_valid[dec_src1[2:0]];
    wire dec_src1_qtile_ok = (dec_src1[4:3] == 2'b00) && qtile_valid[dec_src1[2:0]];
    wire dec_src2_qtile_ok = (dec_src2[4:3] == 2'b00) && qtile_valid[dec_src2[2:0]];
    wire dec_dst_qtile_ok  = (dec_dst[4:3]  == 2'b00);

    // Feed 32-lane Tensor Core directly from registered tc_mxfp4_*_q / src*_word_q
    genvar gl;
    generate
        for (gl = 0; gl < 32; gl = gl + 1) begin : gen_tc_feed
            assign tc_vec_a[gl*16 +: 16] = (tc_prec_q == enki_pkg::PREC_MXFP4)
                                           ? {12'd0, tc_mxfp4_a_q[gl*4 +: 4]}
                                           : src1_word_q[31:16];
            assign tc_vec_b[gl*16 +: 16] = (tc_prec_q == enki_pkg::PREC_MXFP4)
                                           ? {12'd0, tc_mxfp4_b_q[gl*4 +: 4]}
                                           : src2_word_q[31:16];
        end
    endgenerate

    integer mi;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            soc_state        <= SOC_IDLE;
            soc_pc           <= 8'd0;
            ir_reg           <= 64'd0;
            ir_valid         <= 1'b0;
            stat_illegal     <= 1'b0;
            soc_last_result  <= 32'd0;
            evt_inst_retired <= 1'b0;
            evt_hbm_op       <= 1'b0;
            fma_in_valid     <= 1'b0;
            fma_a            <= 32'd0;
            fma_b            <= 32'd0;
            fma_c            <= 32'd0;
            sm_in_valid      <= 1'b0;
            sm_row_len_q     <= 4'd4;
            sm_causal_en_q   <= 1'b0;
            sm_causal_row_q  <= 3'd0;
            sm_logits_q      <= '0;
            sm_probs_q       <= '0;
            q_in_valid       <= 1'b0;
            q_hadamard_q     <= 1'b0;
            q_half_scale_q   <= 1'b0;
            q_vec_fp32_q     <= '0;
            q_res_buf_q      <= '0;
            tc_in_valid      <= 1'b0;
            tc_prec_q        <= enki_pkg::PREC_MXFP4;
            tc_sparse_q      <= 1'b0;
            tc_mxfp4_a_q     <= '0;
            tc_mxfp4_b_q     <= '0;
            tc_scale_a       <= 8'd127;
            tc_scale_b       <= 8'd127;
            tc_acc_in        <= 32'd0;
            hbm_req_valid    <= 1'b0;
            hbm_req_we       <= 1'b0;
            hbm_req_addr     <= 24'd0;
            hbm_req_wdata    <= 32'd0;
            dst_dmem_q       <= 8'd0;
            src1_dmem_q      <= 8'd0;
            src2_dmem_q      <= 8'd0;
            dst_slot_q       <= 5'd0;
            src1_tile_q      <= 3'd0;
            src2_tile_q      <= 3'd0;
            src1_qtile_en_q  <= 1'b0;
            src2_qtile_en_q  <= 1'b0;
            dst_qtile_en_q   <= 1'b0;
            burst_cnt_q      <= 5'd0;
            tma_is_store_q   <= 1'b0;
            silu_pass2_q     <= 1'b0;
            silu_x_q         <= 32'd0;
            src1_word_q      <= 32'd0;
            src2_word_q      <= 32'd0;
            vtile_valid      <= 8'd0;
            qtile_valid      <= 8'd0;
            for (mi = 0; mi < 256; mi = mi + 1) begin
                imem[mi]      <= 64'd0;
                dmem[mi]      <= 32'd0;
                vtile_ram[mi] <= 32'd0;
            end
            for (mi = 0; mi < 32; mi = mi + 1) begin
                qtile_ram[mi] <= 32'd0;
            end
        end else begin
            // Default 1-cycle strobes
            evt_inst_retired <= 1'b0;
            evt_hbm_op       <= 1'b0;
            fma_in_valid     <= 1'b0;
            sm_in_valid      <= 1'b0;
            q_in_valid       <= 1'b0;
            tc_in_valid      <= 1'b0;
            hbm_req_valid    <= 1'b0;

            // Host AXI4-Lite IMEM, DMEM, VTILE & QTILE writes
            if (imem_we) begin
                imem[imem_waddr] <= imem_wdata;
            end
            if (dmem_host_we) begin
                dmem[dmem_host_waddr] <= dmem_host_wdata;
            end
            if (vtile_host_we) begin
                vtile_ram[vtile_host_waddr]          <= vtile_host_wdata;
                vtile_valid[vtile_host_waddr[7:5]]   <= 1'b1;
            end
            if (qtile_host_we) begin
                qtile_ram[qtile_host_waddr]          <= qtile_host_wdata;
                qtile_valid[qtile_host_waddr[4:2]]   <= 1'b1;
            end

            // Soft reset from AXI4-Lite CTRL
            if (ctrl_soft_rst_pulse) begin
                soc_state    <= SOC_IDLE;
                soc_pc       <= 8'd0;
                ir_valid     <= 1'b0;
                stat_illegal <= 1'b0;
                vtile_valid  <= 8'd0;
                qtile_valid  <= 8'd0;
            end else begin
                case (soc_state)
                    SOC_IDLE: begin
                        if (ctrl_start_pulse) begin
                            soc_pc       <= 8'd0;
                            stat_illegal <= 1'b0;
                            soc_state    <= SOC_FETCH;
                        end
                    end

                    SOC_FETCH: begin
                        ir_reg    <= imem[soc_pc];
                        ir_valid  <= 1'b1;
                        soc_state <= SOC_EXEC;
                    end

                    SOC_EXEC: begin
                        ir_valid       <= 1'b0;
                        dst_dmem_q     <= dec_dst_idx;
                        src1_dmem_q    <= dec_src1_idx;
                        src2_dmem_q    <= dec_src2_idx;
                        dst_slot_q     <= dec_dst[4:0];
                        src1_tile_q    <= dec_src1[2:0];
                        src2_tile_q    <= dec_src2[2:0];
                        tma_is_store_q <= dec_tma_store;
                        src1_word_q    <= dmem[dec_src1_idx];
                        src2_word_q    <= dmem[dec_src2_idx];

                        if (dec_illegal) begin
                            stat_illegal <= 1'b1;
                            soc_state    <= SOC_HALTED;
                        end else if (dec_is_halt) begin
                            evt_inst_retired <= 1'b1;
                            soc_state        <= SOC_HALTED;
                        end else if (dec_opcode == 8'h00 || dec_is_bar || dec_opcode == 8'h09) begin
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end else if (dec_opcode == 8'h06) begin
                            // VADD.F32
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3F80_0000;
                            fma_c        <= dec_trans_b_imm ? {dec_imm24[15:0], 16'd0}
                                                            : dmem[dec_src2_idx];
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h07) begin
                            // VMUL.F32
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= dec_trans_b_imm ? {dec_imm24[15:0], 16'd0}
                                                            : dmem[dec_src2_idx];
                            fma_c        <= 32'd0;
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0D) begin
                            // VSUB.F32
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3F80_0000;
                            fma_c        <= dec_trans_b_imm
                                            ? {~dec_imm24[15], dec_imm24[14:0], 16'd0}
                                            : {~dmem[dec_src2_idx][31], dmem[dec_src2_idx][30:0]};
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0E) begin
                            // ACT.SILU Pass 1
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3E80_0000; // 0.25
                            fma_c        <= 32'h3F00_0000; // 0.5
                            silu_x_q     <= dmem[dec_src1_idx];
                            silu_pass2_q <= 1'b1;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0B) begin
                            // LOOP.DEC / LOOP.DEC.INIT
                            evt_inst_retired <= 1'b1;
                            if (dec_trans_b_imm) begin
                                dmem[dec_dst_idx] <= {16'd0, dec_imm24[15:0]};
                                soc_pc            <= soc_pc + 8'd1;
                            end else begin
                                if (dmem[dec_dst_idx] > 32'd1) begin
                                    dmem[dec_dst_idx] <= dmem[dec_dst_idx] - 32'd1;
                                    soc_pc            <= dec_imm24[7:0];
                                end else begin
                                    dmem[dec_dst_idx] <= 32'd0;
                                    soc_pc            <= soc_pc + 8'd1;
                                end
                            end
                            soc_state <= SOC_FETCH;
                        end else if (dec_opcode == 8'h0C) begin
                            // BNEZ / JMP
                            evt_inst_retired <= 1'b1;
                            if (dec_trans_b_imm || (dmem[dec_src1_idx][30:0] != 31'd0))
                                soc_pc <= dec_imm24[7:0];
                            else
                                soc_pc <= soc_pc + 8'd1;
                            soc_state <= SOC_FETCH;
                        end else if (dec_opcode == 8'h08) begin
                            // Real Hardware SOFTMAX.ROW: burst-load row_len logits from DMEM
                            sm_row_len_q    <= (dec_imm24[7:4] == 4'd0) ? 4'd4 :
                                               (dec_imm24[7:4] > 4'd8)  ? 4'd8 : dec_imm24[7:4];
                            sm_causal_en_q  <= dec_imm24[0];
                            sm_causal_row_q <= dec_imm24[3:1];
                            sm_logits_q     <= '0;
                            burst_cnt_q     <= 5'd0;
                            soc_state       <= SOC_SM_LOAD;
                        end else if (dec_opcode == 8'h05) begin
                            // TE.QUANT / TE.QUANT.HAD / TE.QUANT.HAD.HS
                            q_hadamard_q   <= dec_hadamard;
                            q_half_scale_q <= dec_half_scale;
                            dst_qtile_en_q <= dec_dst_qtile_ok;
                            if (dec_src1_vtile_ok) begin
                                // Real 32-lane burst load from VTILE RAM (slots 0..7 only)
                                burst_cnt_q <= 5'd0;
                                soc_state   <= SOC_QUANT_LOAD;
                            end else begin
                                // Backward-compatible scalar broadcast from DMEM
                                q_vec_fp32_q <= {32{dmem[dec_src1_idx]}};
                                q_in_valid   <= 1'b1;
                                soc_state    <= SOC_WAIT_QUANT;
                            end
                        end else if (dec_opcode == 8'h03 || dec_opcode == 8'h04) begin
                            // MMA.MXFP4 / MMA.BF16
                            tc_prec_q       <= dec_tc_prec;
                            tc_sparse_q     <= dec_sparse;
                            src1_qtile_en_q <= dec_src1_qtile_ok;
                            src2_qtile_en_q <= dec_src2_qtile_ok;
                            tc_scale_a  <= (dec_opcode == 8'h03 && dmem[8'd128 + {3'd0, dec_src1[4:0]}] != 32'd0)
                                           ? dmem[8'd128 + {3'd0, dec_src1[4:0]}][7:0] : 8'd127;
                            tc_scale_b  <= (dec_opcode == 8'h03 && dmem[8'd128 + {3'd0, dec_src2[4:0]}] != 32'd0)
                                           ? dmem[8'd128 + {3'd0, dec_src2[4:0]}][7:0] : 8'd127;
                            tc_acc_in   <= dec_zero_acc ? 32'd0 : dmem[dec_dst_idx];
                            if ((dec_opcode == 8'h03) && (dec_src1_qtile_ok || dec_src2_qtile_ok)) begin
                                // Real 32-lane MXFP4 burst load (4 words) from QTILE RAM (slots 0..7 only)
                                burst_cnt_q <= 5'd0;
                                soc_state   <= SOC_TC_LOAD;
                            end else begin
                                // Backward-compatible scalar broadcast from DMEM
                                tc_mxfp4_a_q <= {32{dmem[dec_src1_idx][3:0]}};
                                tc_mxfp4_b_q <= {32{dmem[dec_src2_idx][3:0]}};
                                tc_in_valid  <= 1'b1;
                                soc_state    <= SOC_WAIT_TC;
                            end
                        end else if (dec_opcode == 8'h01 || dec_opcode == 8'h02) begin
                            // TMA.LOAD / TMA.STORE via real SECDED HBM Controller
                            if (hbm_req_ready) begin
                                hbm_req_valid <= 1'b1;
                                hbm_req_we    <= dec_tma_store;
                                hbm_req_addr  <= dec_imm24;
                                hbm_req_wdata <= dmem[dec_src1_idx];
                                evt_hbm_op    <= 1'b1;
                                soc_state     <= SOC_WAIT_HBM;
                            end else begin
                                ir_valid <= 1'b1;
                            end
                        end else begin
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end
                    end

                    // 32-cycle 1-word/cycle burst load from vtile_ram -> q_vec_fp32_q
                    SOC_QUANT_LOAD: begin
                        q_vec_fp32_q[burst_cnt_q*32 +: 32] <= vtile_ram[vtile_rd_addr];
                        if (burst_cnt_q == 5'd31) begin
                            q_in_valid <= 1'b1;
                            soc_state  <= SOC_WAIT_QUANT;
                        end else begin
                            burst_cnt_q <= burst_cnt_q + 5'd1;
                        end
                    end

                    SOC_WAIT_QUANT: begin
                        if (q_out_valid) begin
                            q_res_buf_q                       <= q_vec_mxfp4;
                            dmem[dst_dmem_q]                  <= {28'd0, q_vec_mxfp4[3:0]};
                            dmem[8'd128 + {3'd0, dst_slot_q}] <= {24'd0, q_scale_e8m0};
                            soc_last_result                   <= {19'd0, q_half_scale_chosen, q_scale_e8m0, q_vec_mxfp4[3:0]};
                            if (dst_qtile_en_q) begin
                                qtile_valid[dst_slot_q[2:0]] <= 1'b1;
                                burst_cnt_q                  <= 5'd0;
                                soc_state                    <= SOC_QUANT_STORE;
                            end else begin
                                evt_inst_retired <= 1'b1;
                                soc_pc           <= soc_pc + 8'd1;
                                soc_state        <= SOC_FETCH;
                            end
                        end
                    end

                    // 4-cycle burst store of 128-bit MXFP4 tile -> qtile_ram
                    SOC_QUANT_STORE: begin
                        qtile_ram[qtile_wr_addr] <= q_res_buf_q[burst_cnt_q[1:0]*32 +: 32];
                        if (burst_cnt_q[1:0] == 2'd3) begin
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end else begin
                            burst_cnt_q <= burst_cnt_q + 5'd1;
                        end
                    end

                    // 4-cycle burst load of 128-bit MXFP4 tiles -> tc_mxfp4_a_q / b_q
                    SOC_TC_LOAD: begin
                        tc_mxfp4_a_q[burst_cnt_q[1:0]*32 +: 32] <= src1_qtile_en_q
                                                                    ? qtile_ram[qtile_ra_addr]
                                                                    : {8{src1_word_q[3:0]}};
                        tc_mxfp4_b_q[burst_cnt_q[1:0]*32 +: 32] <= src2_qtile_en_q
                                                                    ? qtile_ram[qtile_rb_addr]
                                                                    : {8{src2_word_q[3:0]}};
                        if (burst_cnt_q[1:0] == 2'd3) begin
                            tc_in_valid <= 1'b1;
                            soc_state   <= SOC_WAIT_TC;
                        end else begin
                            burst_cnt_q <= burst_cnt_q + 5'd1;
                        end
                    end

                    SOC_WAIT_TC: begin
                        if (tc_out_valid) begin
                            dmem[dst_dmem_q] <= tc_acc_out;
                            soc_last_result  <= tc_acc_out;
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end
                    end

                    SOC_WAIT_FMA: begin
                        if (fma_out_valid) begin
                            if (silu_pass2_q) begin
                                fma_in_valid <= 1'b1;
                                fma_a        <= silu_x_q;
                                fma_b        <= fma_res[31] ? 32'd0 :
                                                ((fma_res[30:23] >= 8'd127) ? 32'h3F80_0000 : fma_res);
                                fma_c        <= 32'd0;
                                silu_pass2_q <= 1'b0;
                            end else begin
                                dmem[dst_dmem_q] <= fma_res;
                                soc_last_result  <= fma_res;
                                evt_inst_retired <= 1'b1;
                                soc_pc           <= soc_pc + 8'd1;
                                soc_state        <= SOC_FETCH;
                            end
                        end
                    end

                    // Burst-load row_len logits from DMEM into softmax_row_unit
                    SOC_SM_LOAD: begin
                        sm_logits_q[burst_cnt_q[2:0]*32 +: 32] <= dmem[sm_rd_addr];
                        if ({1'b0, burst_cnt_q[2:0]} >= (sm_row_len_q - 4'd1)) begin
                            sm_in_valid <= 1'b1;
                            soc_state   <= SOC_WAIT_SM;
                        end else begin
                            burst_cnt_q <= burst_cnt_q + 5'd1;
                        end
                    end

                    SOC_WAIT_SM: begin
                        if (sm_out_valid) begin
                            sm_probs_q      <= sm_out_probs;
                            soc_last_result <= sm_out_probs[31:0];
                            burst_cnt_q     <= 5'd0;
                            soc_state       <= SOC_SM_STORE;
                        end
                    end

                    // Burst-store row_len FP32 probabilities back to DMEM
                    SOC_SM_STORE: begin
                        dmem[sm_wr_addr] <= sm_probs_q[burst_cnt_q[2:0]*32 +: 32];
                        if ({1'b0, burst_cnt_q[2:0]} >= (sm_row_len_q - 4'd1)) begin
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end else begin
                            burst_cnt_q <= burst_cnt_q + 5'd1;
                        end
                    end

                    SOC_WAIT_HBM: begin
                        if (hbm_resp_valid) begin
                            if (!tma_is_store_q) begin
                                dmem[dst_dmem_q] <= (hbm_resp_rdata != 32'd0) ? hbm_resp_rdata
                                                                              : dmem[src1_dmem_q];
                                soc_last_result  <= (hbm_resp_rdata != 32'd0) ? hbm_resp_rdata
                                                                              : dmem[src1_dmem_q];
                            end else begin
                                dmem[dst_dmem_q] <= dmem[src1_dmem_q];
                                soc_last_result  <= dmem[src1_dmem_q];
                            end
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end
                    end

                    SOC_HALTED: begin
                        if (ctrl_start_pulse) begin
                            soc_pc       <= 8'd0;
                            stat_illegal <= 1'b0;
                            soc_state    <= SOC_FETCH;
                        end
                    end

                    default: soc_state <= SOC_IDLE;
                endcase
            end
        end
    end

endmodule
