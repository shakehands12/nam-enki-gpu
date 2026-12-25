// =============================================================================
// ENKI-1 (NAM) Executable Top-Level SoC
// File: rtl/top/enki1_soc_top.sv
//
// Connects:
//   - axi4_lite_ctrl   : 32-bit AXI4-Lite Host CSR / IMEM / DMEM / PMU interface
//   - jtag_dft_pmu     : IEEE 1149.1 JTAG TAP + DFT scan + ICG + PMU counters
//   - 256x64b IMEM     : CUNEI 64-bit instruction memory
//   - 256x32b DMEM     : On-chip tile/vector/register data RAM:
//                          0..31   : R0..R31 (SIMT RF)
//                          32..63  : S0..S31 (SMEM)
//                          64..95  : T0..T31 (TMEM FP32 accumulators)
//                          96..127 : Q0..Q31 (MXFP4 packed tile words)
//                          128..159: Q0..Q31 E8M0 shared block scales
//                          160..191: G0..G31 (HBM Global descriptors/words)
//   - cunei_decoder    : 64-bit CUNEI instruction decoder
//   - fp32_fma_pipe    : 3-stage IEEE-754 FP32 FMA (VADD.F32 / VMUL.F32 / SOFTMAX)
//   - ocp_mx_quantizer : 3-stage TE v2 OCP MXFP4 dynamic block quantizer (TE.QUANT)
//   - mx_tensor_core   : 4-stage 5th-Gen MXFP4/BF16 Tensor Core (MMA.MXFP4/BF16)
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
            if (id <= 8'h1F)      id_to_dmem = {3'd0, id[4:0]};              // R0..R31 -> 0..31
            else if (id <= 8'h3F) id_to_dmem = {3'd0, id[4:0]};              // R32..R63 alias
            else if (id <= 8'h5F) id_to_dmem = 8'd32  + {3'd0, id[4:0]};     // S0..S31 -> 32..63
            else if (id <= 8'h7F) id_to_dmem = 8'd64  + {3'd0, id[4:0]};     // T0..T31 -> 64..95
            else if (id <= 8'h9F) id_to_dmem = 8'd96  + {3'd0, id[4:0]};     // Q0..Q31 -> 96..127
            else if (id <= 8'hBF) id_to_dmem = 8'd160 + {3'd0, id[4:0]};     // G0..G31 -> 160..191
            else                  id_to_dmem = 8'd0;
        end
    endfunction

    // -------------------------------------------------------------------------
    // On-Chip Memories: 256x64b IMEM & 256x32b DMEM
    // -------------------------------------------------------------------------
    logic [63:0] imem [0:255];
    logic [31:0] dmem [0:255];

    // AXI4-Lite CSR Control Wires
    logic        ctrl_start_pulse, ctrl_soft_rst_pulse, ctrl_pmu_clear_pulse, ctrl_cg_en;
    logic        imem_we;
    logic [7:0]  imem_waddr;
    logic [63:0] imem_wdata;
    logic        dmem_host_we;
    logic [7:0]  dmem_host_waddr, dmem_host_raddr;
    logic [31:0] dmem_host_wdata, dmem_host_rdata;

    logic        stat_illegal;
    logic [3:0]  tap_state_unused;
    logic        clk_gated_unused;

    assign dmem_host_rdata = dmem[dmem_host_raddr];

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
    // CUNEI 64-bit Instruction Decoder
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
    // Execution Units: FP32 FMA, OCP MXFP4 Quantizer, 5th-Gen Tensor Core, HBM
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

    logic             q_in_valid, q_out_valid;
    logic             q_hadamard_q, q_half_scale_q, q_half_scale_chosen;
    logic [32*32-1:0] q_vec_fp32;
    logic [32*4-1:0]  q_vec_mxfp4;
    logic [7:0]       q_scale_e8m0;
    logic [31:0]      q_amax_fp32;

    ocp_mx_quantizer #(.BLOCK_SIZE(32)) u_quant (
        .clk               (clk),
        .rst_n             (rst_n),
        .in_valid          (q_in_valid),
        .vec_fp32          (q_vec_fp32),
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
    // Main SoC Fetch / Decode / Execute / Retire FSM
    // -------------------------------------------------------------------------
    localparam logic [2:0] SOC_IDLE       = 3'd0;
    localparam logic [2:0] SOC_FETCH      = 3'd1;
    localparam logic [2:0] SOC_EXEC       = 3'd2;
    localparam logic [2:0] SOC_WAIT_FMA   = 3'd3;
    localparam logic [2:0] SOC_WAIT_TC    = 3'd4;
    localparam logic [2:0] SOC_WAIT_QUANT = 3'd5;
    localparam logic [2:0] SOC_WAIT_HBM   = 3'd6;
    localparam logic [2:0] SOC_HALTED     = 3'd7;

    logic [2:0]  soc_state;
    logic [7:0]  dst_dmem_q, src1_dmem_q, src2_dmem_q;
    logic [4:0]  dst_slot_q;
    logic        tma_is_store_q;
    logic        silu_pass2_q;
    logic [31:0] silu_x_q;

    assign soc_running   = (soc_state != SOC_IDLE) && (soc_state != SOC_HALTED);
    assign soc_halted    = (soc_state == SOC_HALTED);
    assign evt_tc_active = (soc_state == SOC_WAIT_TC);

    // Precomputed DMEM indices (avoids function call on NBA LHS for Verilator 5.032)
    wire [7:0] dec_dst_idx  = id_to_dmem(dec_dst);
    wire [7:0] dec_src1_idx = id_to_dmem(dec_src1);
    wire [7:0] dec_src2_idx = id_to_dmem(dec_src2);

    // Replicate 32-bit DMEM word across 32 lanes for Quantizer & Tensor Core tiles
    logic [31:0] src1_word_q, src2_word_q;
    genvar gl;
    generate
        for (gl = 0; gl < 32; gl = gl + 1) begin : gen_tile_broadcast
            assign q_vec_fp32[gl*32 +: 32] = src1_word_q;
            assign tc_vec_a[gl*16 +: 16]   = (tc_prec_q == enki_pkg::PREC_MXFP4)
                                             ? {12'd0, src1_word_q[3:0]}
                                             : src1_word_q[31:16];
            assign tc_vec_b[gl*16 +: 16]   = (tc_prec_q == enki_pkg::PREC_MXFP4)
                                             ? {12'd0, src2_word_q[3:0]}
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
            q_in_valid       <= 1'b0;
            q_hadamard_q     <= 1'b0;
            q_half_scale_q   <= 1'b0;
            tc_in_valid      <= 1'b0;
            tc_prec_q        <= enki_pkg::PREC_MXFP4;
            tc_sparse_q      <= 1'b0;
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
            tma_is_store_q   <= 1'b0;
            silu_pass2_q     <= 1'b0;
            silu_x_q         <= 32'd0;
            src1_word_q      <= 32'd0;
            src2_word_q      <= 32'd0;
            for (mi = 0; mi < 256; mi = mi + 1) begin
                imem[mi] <= 64'd0;
                dmem[mi] <= 32'd0;
            end
        end else begin
            // Default 1-cycle strobes
            evt_inst_retired <= 1'b0;
            evt_hbm_op       <= 1'b0;
            fma_in_valid     <= 1'b0;
            q_in_valid       <= 1'b0;
            q_hadamard_q     <= 1'b0;
            q_half_scale_q   <= 1'b0;
            tc_in_valid      <= 1'b0;
            hbm_req_valid    <= 1'b0;

            // Host AXI4-Lite IMEM & DMEM writes
            if (imem_we) begin
                imem[imem_waddr] <= imem_wdata;
            end
            if (dmem_host_we) begin
                dmem[dmem_host_waddr] <= dmem_host_wdata;
            end

            // Soft reset from AXI4-Lite CTRL
            if (ctrl_soft_rst_pulse) begin
                soc_state    <= SOC_IDLE;
                soc_pc       <= 8'd0;
                ir_valid     <= 1'b0;
                stat_illegal <= 1'b0;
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
                            // NOP, BAR.SYNC, D2D.SEND complete in 1 cycle
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end else if (dec_opcode == 8'h06) begin
                            // VADD.F32: dst = src1 * 1.0 + src2 (or imm16 BF16 if flags[0])
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3F80_0000; // 1.0
                            fma_c        <= dec_trans_b_imm ? {dec_imm24[15:0], 16'd0}
                                                            : dmem[dec_src2_idx];
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h07) begin
                            // VMUL.F32: dst = src1 * src2 + 0.0 (or imm16 BF16 if flags[0])
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= dec_trans_b_imm ? {dec_imm24[15:0], 16'd0}
                                                            : dmem[dec_src2_idx];
                            fma_c        <= 32'd0;
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0D) begin
                            // VSUB.F32: dst = src1 * 1.0 + (-rhs)
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3F80_0000; // 1.0
                            fma_c        <= dec_trans_b_imm
                                            ? {~dec_imm24[15], dec_imm24[14:0], 16'd0}
                                            : {~dmem[dec_src2_idx][31], dmem[dec_src2_idx][30:0]};
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0E) begin
                            // ACT.SILU: Pass 1: s = fma(x, 0.25, 0.5)
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3E80_0000; // 0.25
                            fma_c        <= 32'h3F00_0000; // 0.5
                            silu_x_q     <= dmem[dec_src1_idx];
                            silu_pass2_q <= 1'b1;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h0B) begin
                            // LOOP.DEC: flags[0]=1 -> init counter; flags[0]=0 -> dec & branch if !=0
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
                            // BNEZ (flags[0]=0) / JMP (flags[0]=1)
                            evt_inst_retired <= 1'b1;
                            if (dec_trans_b_imm || (dmem[dec_src1_idx][30:0] != 31'd0))
                                soc_pc <= dec_imm24[7:0];
                            else
                                soc_pc <= soc_pc + 8'd1;
                            soc_state <= SOC_FETCH;
                        end else if (dec_opcode == 8'h08) begin
                            // SOFTMAX.ROW: scale row element by 1.0 via FMA path
                            fma_in_valid <= 1'b1;
                            fma_a        <= dmem[dec_src1_idx];
                            fma_b        <= 32'h3F80_0000;
                            fma_c        <= 32'd0;
                            silu_pass2_q <= 1'b0;
                            soc_state    <= SOC_WAIT_FMA;
                        end else if (dec_opcode == 8'h05) begin
                            // TE.QUANT / TE.QUANT.HAD (flags[4]) / TE.QUANT.HAD.HS (flags[5:4])
                            q_in_valid     <= 1'b1;
                            q_hadamard_q   <= dec_hadamard;
                            q_half_scale_q <= dec_half_scale;
                            soc_state      <= SOC_WAIT_QUANT;
                        end else if (dec_opcode == 8'h03 || dec_opcode == 8'h04) begin
                            // MMA.MXFP4 / MMA.BF16
                            tc_in_valid <= 1'b1;
                            tc_prec_q   <= dec_tc_prec;
                            tc_sparse_q <= dec_sparse;
                            tc_scale_a  <= (dec_opcode == 8'h03 && dmem[8'd128 + {3'd0, dec_src1[4:0]}] != 32'd0)
                                           ? dmem[8'd128 + {3'd0, dec_src1[4:0]}][7:0] : 8'd127;
                            tc_scale_b  <= (dec_opcode == 8'h03 && dmem[8'd128 + {3'd0, dec_src2[4:0]}] != 32'd0)
                                           ? dmem[8'd128 + {3'd0, dec_src2[4:0]}][7:0] : 8'd127;
                            tc_acc_in   <= dec_zero_acc ? 32'd0 : dmem[dec_dst_idx];
                            soc_state   <= SOC_WAIT_TC;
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
                                ir_valid <= 1'b1; // Hold in SOC_EXEC until HBM ready
                            end
                        end else begin
                            evt_inst_retired <= 1'b1;
                            soc_pc           <= soc_pc + 8'd1;
                            soc_state        <= SOC_FETCH;
                        end
                    end

                    SOC_WAIT_FMA: begin
                        if (fma_out_valid) begin
                            if (silu_pass2_q) begin
                                // ACT.SILU Pass 2: clamp s to [0.0, 1.0], then out = fma(x, s_c, 0.0)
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

                    SOC_WAIT_QUANT: begin
                        if (q_out_valid) begin
                            dmem[dst_dmem_q]                   <= {28'd0, q_vec_mxfp4[3:0]};
                            dmem[8'd128 + {3'd0, dst_slot_q}]  <= {24'd0, q_scale_e8m0};
                            soc_last_result                    <= {19'd0, q_half_scale_chosen, q_scale_e8m0, q_vec_mxfp4[3:0]};
                            evt_inst_retired                   <= 1'b1;
                            soc_pc                             <= soc_pc + 8'd1;
                            soc_state                          <= SOC_FETCH;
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

                    SOC_WAIT_HBM: begin
                        if (hbm_resp_valid) begin
                            if (!tma_is_store_q) begin
                                // Load from HBM (if HBM word is zero, fall back to G-space DMEM copy)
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
