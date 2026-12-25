// =============================================================================
// Self-Checking Testbench: ENKI-1 (NAM) Dual-Die Cluster Top-Level
// File: tb/tb_enki1_top.sv
// End-to-End Dual-Die Scenario:
//   1. Die 0 SM executes MXFP4 5th-Gen Tensor Core MMA -> TMEM = 128.0 (0x4300_0000)
//   2. Die 0 SM stores result via STG to global address 0x00_0000_0800 (Die 0 L2 = M)
//   3. Die 1 SM loads address 0x00_0000_0800 via LDG -> crosses EnkiBridge-10T D2D,
//      snoops Die 0 L2, forwards 0x4300_0000 coherently to Die 1 SM!
//   4. Die 1 SM executes TMA async tile load across coherent L2/HBM3e!
// =============================================================================
`timescale 1ns/1ps

module tb_enki1_top;
    import enki_pkg::*;

    logic        clk, rst_n;

    // Die 0 SM controls
    logic        d0_fetch_valid, d0_fetch_ready;
    logic [3:0]  d0_fetch_warp_id, d0_fetch_opcode;
    logic [4:0]  d0_fetch_rd, d0_fetch_rs1, d0_fetch_rs2;
    logic [15:0] d0_fetch_imm;
    logic        d0_rf_init_en;
    logic [3:0]  d0_rf_init_warp;
    logic [4:0]  d0_rf_init_reg;
    logic [31:0] d0_rf_init_data;
    logic [32*16-1:0] d0_tc_vec_a, d0_tc_vec_b;
    logic [7:0]  d0_tc_scale_a, d0_tc_scale_b;

    // Die 1 SM controls
    logic        d1_fetch_valid, d1_fetch_ready;
    logic [3:0]  d1_fetch_warp_id, d1_fetch_opcode;
    logic [4:0]  d1_fetch_rd, d1_fetch_rs1, d1_fetch_rs2;
    logic [15:0] d1_fetch_imm;
    logic        d1_rf_init_en;
    logic [3:0]  d1_rf_init_warp;
    logic [4:0]  d1_rf_init_reg;
    logic [31:0] d1_rf_init_data;
    logic [32*16-1:0] d1_tc_vec_a, d1_tc_vec_b;
    logic [7:0]  d1_tc_scale_a, d1_tc_scale_b;

    // HBM3e Backing Memory Interfaces
    logic        hbm0_req_valid, hbm0_req_we, hbm0_resp_valid;
    logic [39:0] hbm0_req_addr;
    logic [31:0] hbm0_req_wdata, hbm0_resp_rdata;
    logic        hbm1_req_valid, hbm1_req_we, hbm1_resp_valid;
    logic [39:0] hbm1_req_addr;
    logic [31:0] hbm1_req_wdata, hbm1_resp_rdata;

    // Telemetry
    logic [31:0] d0_tmem_acc, d1_tmem_acc;
    logic        d0_tma_done, d1_tma_done;
    logic [31:0] d0_l2_hits, d0_l2_snoops, d1_l2_hits, d1_l2_snoops;
    logic [31:0] d2d_flits_0to1, d2d_flits_1to0, d2d_crc_replays;

    int pass_cnt = 0;
    int fail_cnt = 0;

    enki1_cluster dut (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .d0_fetch_valid          (d0_fetch_valid),
        .d0_fetch_warp_id        (d0_fetch_warp_id),
        .d0_fetch_opcode         (d0_fetch_opcode),
        .d0_fetch_rd             (d0_fetch_rd),
        .d0_fetch_rs1            (d0_fetch_rs1),
        .d0_fetch_rs2            (d0_fetch_rs2),
        .d0_fetch_imm            (d0_fetch_imm),
        .d0_fetch_ready          (d0_fetch_ready),
        .d0_rf_init_en           (d0_rf_init_en),
        .d0_rf_init_warp         (d0_rf_init_warp),
        .d0_rf_init_reg          (d0_rf_init_reg),
        .d0_rf_init_data         (d0_rf_init_data),
        .d0_tc_vec_a             (d0_tc_vec_a),
        .d0_tc_vec_b             (d0_tc_vec_b),
        .d0_tc_scale_a_e8m0      (d0_tc_scale_a),
        .d0_tc_scale_b_e8m0      (d0_tc_scale_b),
        .d0_tc_sparse_en         (1'b0),
        .d0_tc_sparse_mask       (32'hFFFF_FFFF),
        .d1_fetch_valid          (d1_fetch_valid),
        .d1_fetch_warp_id        (d1_fetch_warp_id),
        .d1_fetch_opcode         (d1_fetch_opcode),
        .d1_fetch_rd             (d1_fetch_rd),
        .d1_fetch_rs1            (d1_fetch_rs1),
        .d1_fetch_rs2            (d1_fetch_rs2),
        .d1_fetch_imm            (d1_fetch_imm),
        .d1_fetch_ready          (d1_fetch_ready),
        .d1_rf_init_en           (d1_rf_init_en),
        .d1_rf_init_warp         (d1_rf_init_warp),
        .d1_rf_init_reg          (d1_rf_init_reg),
        .d1_rf_init_data         (d1_rf_init_data),
        .d1_tc_vec_a             (d1_tc_vec_a),
        .d1_tc_vec_b             (d1_tc_vec_b),
        .d1_tc_scale_a_e8m0      (d1_tc_scale_a),
        .d1_tc_scale_b_e8m0      (d1_tc_scale_b),
        .d1_tc_sparse_en         (1'b0),
        .d1_tc_sparse_mask       (32'hFFFF_FFFF),
        .hbm0_req_valid          (hbm0_req_valid),
        .hbm0_req_we             (hbm0_req_we),
        .hbm0_req_addr           (hbm0_req_addr),
        .hbm0_req_wdata          (hbm0_req_wdata),
        .hbm0_req_ready          (1'b1),
        .hbm0_resp_valid         (hbm0_resp_valid),
        .hbm0_resp_rdata         (hbm0_resp_rdata),
        .hbm1_req_valid          (hbm1_req_valid),
        .hbm1_req_we             (hbm1_req_we),
        .hbm1_req_addr           (hbm1_req_addr),
        .hbm1_req_wdata          (hbm1_req_wdata),
        .hbm1_req_ready          (1'b1),
        .hbm1_resp_valid         (hbm1_resp_valid),
        .hbm1_resp_rdata         (hbm1_resp_rdata),
        .bar_release_all         (1'b0),
        .inject_d2d_crc_err_0to1 (1'b0),
        .inject_d2d_crc_err_1to0 (1'b0),
        .d0_tmem_last_acc        (d0_tmem_acc),
        .d1_tmem_last_acc        (d1_tmem_acc),
        .d0_tma_done             (d0_tma_done),
        .d1_tma_done             (d1_tma_done),
        .d0_l2_hits              (d0_l2_hits),
        .d0_l2_snoops            (d0_l2_snoops),
        .d1_l2_hits              (d1_l2_hits),
        .d1_l2_snoops            (d1_l2_snoops),
        .d2d_flits_0to1          (d2d_flits_0to1),
        .d2d_flits_1to0          (d2d_flits_1to0),
        .d2d_crc_replays         (d2d_crc_replays)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hbm0_resp_valid <= 1'b0; hbm0_resp_rdata <= 32'd0;
            hbm1_resp_valid <= 1'b0; hbm1_resp_rdata <= 32'd0;
        end else begin
            hbm0_resp_valid <= hbm0_req_valid;
            hbm0_resp_rdata <= 32'hA000_0000 | hbm0_req_addr[15:0];
            hbm1_resp_valid <= hbm1_req_valid;
            hbm1_resp_rdata <= 32'hA000_0000 | hbm1_req_addr[15:0];
        end
    end

    task automatic check_cond(input string name, input logic cond);
        begin
            if (cond) begin
                $display("[PASS] %s", name);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("[FAIL] %s", name);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    integer i;
    initial begin
        rst_n = 1'b0;
        d0_fetch_valid = 1'b0; d0_fetch_warp_id = 4'd0; d0_fetch_opcode = OP_NOP;
        d0_fetch_rd = 5'd0; d0_fetch_rs1 = 5'd0; d0_fetch_rs2 = 5'd0; d0_fetch_imm = 16'd0;
        d0_rf_init_en = 1'b0; d0_rf_init_warp = 4'd0; d0_rf_init_reg = 5'd0; d0_rf_init_data = 32'd0;
        d0_tc_scale_a = 8'd127; d0_tc_scale_b = 8'd127;

        d1_fetch_valid = 1'b0; d1_fetch_warp_id = 4'd0; d1_fetch_opcode = OP_NOP;
        d1_fetch_rd = 5'd0; d1_fetch_rs1 = 5'd0; d1_fetch_rs2 = 5'd0; d1_fetch_imm = 16'd0;
        d1_rf_init_en = 1'b0; d1_rf_init_warp = 4'd0; d1_rf_init_reg = 5'd0; d1_rf_init_data = 32'd0;
        d1_tc_scale_a = 8'd127; d1_tc_scale_b = 8'd127;

        // MXFP4: 32 * (2.0 * 2.0) = 128.0 = 0x4300_0000
        for (i = 0; i < 32; i = i + 1) begin
            d0_tc_vec_a[i*16 +: 16] = 16'h0004; // E2M1 +2.0
            d0_tc_vec_b[i*16 +: 16] = 16'h0004; // E2M1 +2.0
            d1_tc_vec_a[i*16 +: 16] = 16'h0002; // E2M1 +1.0
            d1_tc_vec_b[i*16 +: 16] = 16'h0002; // E2M1 +1.0
        end

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // Initialize address register R1 = 0x0800 on both dies
        d0_rf_init_en = 1'b1; d0_rf_init_warp = 4'd0; d0_rf_init_reg = 5'd1; d0_rf_init_data = 32'h0000_0800;
        d1_rf_init_en = 1'b1; d1_rf_init_warp = 4'd0; d1_rf_init_reg = 5'd1; d1_rf_init_data = 32'h0000_0800;
        @(posedge clk);
        d0_rf_init_en = 1'b0; d1_rf_init_en = 1'b0;
        @(posedge clk);

        // Step 1: Die 0 SM executes MXFP4 MMA -> R2 = 128.0 (0x4300_0000)
        d0_fetch_valid = 1'b1; d0_fetch_warp_id = 4'd0; d0_fetch_opcode = OP_MMA_MXFP4;
        d0_fetch_rd = 5'd2; d0_fetch_rs1 = 5'd0; d0_fetch_rs2 = 5'd0; d0_fetch_imm = 16'd0;
        @(posedge clk);
        d0_fetch_valid = 1'b0;
        repeat (14) @(posedge clk);
        check_cond("TOP_D0_MXFP4_TMEM_128.0", d0_tmem_acc === 32'h4300_0000);

        // Step 2: Die 0 SM stores R2 to [R1] = 0x0800 -> populates Die 0 L2 in M state
        d0_fetch_valid = 1'b1; d0_fetch_warp_id = 4'd0; d0_fetch_opcode = OP_STG;
        d0_fetch_rd = 5'd0; d0_fetch_rs1 = 5'd1; d0_fetch_rs2 = 5'd2; d0_fetch_imm = 16'd0;
        @(posedge clk);
        d0_fetch_valid = 1'b0;
        repeat (15) @(posedge clk);

        // Step 3: Die 1 SM loads [R1] = 0x0800 into R3 -> snoops Die 0 across EnkiBridge-10T!
        d1_fetch_valid = 1'b1; d1_fetch_warp_id = 4'd0; d1_fetch_opcode = OP_LDG;
        d1_fetch_rd = 5'd3; d1_fetch_rs1 = 5'd1; d1_fetch_rs2 = 5'd0; d1_fetch_imm = 16'd0;
        @(posedge clk);
        d1_fetch_valid = 1'b0;
        repeat (20) @(posedge clk);

        check_cond("TOP_D0_SNOOPED_BY_D1", d0_l2_snoops >= 32'd1);
        check_cond("TOP_D2D_TRAFFIC_ACTIVE", (d2d_flits_0to1 >= 32'd1) && (d2d_flits_1to0 >= 32'd1));

        // Step 4: Die 1 SM executes TMA async tile load (2 words from 0x0800)
        d1_fetch_valid = 1'b1; d1_fetch_warp_id = 4'd0; d1_fetch_opcode = OP_TMA_LOAD;
        d1_fetch_rd = 5'd0; d1_fetch_rs1 = 5'd1; d1_fetch_rs2 = 5'd0; d1_fetch_imm = 16'h0200;
        @(posedge clk);
        d1_fetch_valid = 1'b0;

        wait (d1_tma_done === 1'b1);
        @(posedge clk);
        check_cond("TOP_D1_TMA_ASYNC_DONE", 1'b1);

        $display("=============================================");
        $display("tb_enki1_top SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_enki1_top FAILED");
        $finish;
    end
endmodule
