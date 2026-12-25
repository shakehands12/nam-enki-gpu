// =============================================================================
// Self-Checking Testbench: 5th-Gen MX Tensor Core (mx_tensor_core)
// File: tb/tb_mx_tensor_core.sv
// Tests:
//   1. MXFP4 (E2M1) 32-lane dot product with E8M0 block scaling + FP32 acc
//   2. MXFP8 (E4M3) 32-lane dot product with E8M0 block scaling + FP32 acc
//   3. BF16 32-lane dot product with FP32 accumulation
//   4. 2:4 Structured Sparsity lane gating (half lanes masked)
//   5. Transformer Engine v2 dynamic amax & recommended E8M0 scale output
// =============================================================================
`timescale 1ns/1ps

module tb_mx_tensor_core;
    import enki_pkg::*;

    logic            clk;
    logic            rst_n;
    logic            in_valid;
    logic [1:0]      prec_mode;
    logic            sparse_2_4_en;
    logic [31:0]     sparse_mask;
    logic [3:0]      tag_in;
    logic [32*16-1:0] vec_a;
    logic [32*16-1:0] vec_b;
    logic [7:0]      scale_a_e8m0;
    logic [7:0]      scale_b_e8m0;
    logic [31:0]     acc_in_fp32;

    logic            out_valid;
    logic [3:0]      tag_out;
    logic [31:0]     acc_out_fp32;
    logic [31:0]     te_amax_fp32;
    logic [7:0]      te_next_scale_e8m0;

    int pass_cnt = 0;
    int fail_cnt = 0;

    mx_tensor_core #(
        .VEC_LEN (32)
    ) dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .in_valid           (in_valid),
        .prec_mode          (prec_mode),
        .sparse_2_4_en      (sparse_2_4_en),
        .sparse_mask        (sparse_mask),
        .tag_in             (tag_in),
        .vec_a              (vec_a),
        .vec_b              (vec_b),
        .scale_a_e8m0       (scale_a_e8m0),
        .scale_b_e8m0       (scale_b_e8m0),
        .acc_in_fp32        (acc_in_fp32),
        .out_valid          (out_valid),
        .tag_out            (tag_out),
        .acc_out_fp32       (acc_out_fp32),
        .te_amax_fp32       (te_amax_fp32),
        .te_next_scale_e8m0 (te_next_scale_e8m0)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task automatic check_eq(input string name, input logic [31:0] got, input logic [31:0] exp);
        begin
            if (got === exp) begin
                $display("[PASS] %s: got=0x%08h", name, got);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("[FAIL] %s: got=0x%08h exp=0x%08h", name, got, exp);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    integer i;
    initial begin
        rst_n         = 1'b0;
        in_valid      = 1'b0;
        prec_mode     = PREC_MXFP4;
        sparse_2_4_en = 1'b0;
        sparse_mask   = 32'hFFFF_FFFF;
        tag_in        = 4'd0;
        vec_a         = '0;
        vec_b         = '0;
        scale_a_e8m0  = 8'd127;
        scale_b_e8m0  = 8'd127;
        acc_in_fp32   = 32'd0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // ---------------------------------------------------------------------
        // Test 1: MXFP4 (E2M1) dot product with E8M0 scaling
        // E2M1 4'b0011 = 1.5, 4'b0100 = 2.0 => product = 3.0 per lane
        // 32 lanes * 3.0 = 96.0
        // scale_a = 128 (2^1), scale_b = 126 (2^-1) => net scale = 1.0
        // acc_in = 4.0 (0x4080_0000) => expected = 100.0 (0x42C8_0000)
        // ---------------------------------------------------------------------
        for (i = 0; i < 32; i = i + 1) begin
            vec_a[i*16 +: 16] = 16'h0003; // E2M1 +1.5
            vec_b[i*16 +: 16] = 16'h0004; // E2M1 +2.0
        end
        prec_mode     = PREC_MXFP4;
        sparse_2_4_en = 1'b0;
        scale_a_e8m0  = 8'd128; // 2^1
        scale_b_e8m0  = 8'd126; // 2^-1
        acc_in_fp32   = 32'h4080_0000; // 4.0
        tag_in        = 4'hA;
        in_valid      = 1'b1;
        @(negedge clk);
        in_valid      = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_eq("MXFP4_E8M0_MMA_100.0", acc_out_fp32, 32'h42C8_0000);
        check_eq("MXFP4_TAG_PROP", {28'd0, tag_out}, 32'h0000_000A);

        // ---------------------------------------------------------------------
        // Test 2: MXFP8 (E4M3) dot product with E8M0 scaling
        // E4M3 8'h38 = +1.0 (exp=7, mant=0), 8'h3C = +1.5 (exp=7, mant=4)
        // 32 * (1.0 * 1.5) = 48.0; scale_a = 129 (2^2), scale_b = 127 (2^0) => 192.0
        // acc_in = 0.0 => expected = 192.0 (0x4340_0000)
        // ---------------------------------------------------------------------
        @(negedge clk);
        for (i = 0; i < 32; i = i + 1) begin
            vec_a[i*16 +: 16] = 16'h0038; // E4M3 +1.0
            vec_b[i*16 +: 16] = 16'h003C; // E4M3 +1.5
        end
        prec_mode     = PREC_MXFP8;
        scale_a_e8m0  = 8'd129; // 2^2
        scale_b_e8m0  = 8'd127; // 2^0
        acc_in_fp32   = 32'h0000_0000;
        tag_in        = 4'hB;
        in_valid      = 1'b1;
        @(negedge clk);
        in_valid      = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_eq("MXFP8_E4M3_MMA_192.0", acc_out_fp32, 32'h4340_0000);

        // ---------------------------------------------------------------------
        // Test 3: BF16 dot product + FP32 accumulation
        // BF16 16'h4000 = +2.0, 16'h3F80 = +1.0 => 32 * 2.0 = 64.0
        // acc_in = 16.0 (0x4180_0000) => expected = 80.0 (0x42A0_0000)
        // ---------------------------------------------------------------------
        @(negedge clk);
        for (i = 0; i < 32; i = i + 1) begin
            vec_a[i*16 +: 16] = 16'h4000; // BF16 2.0
            vec_b[i*16 +: 16] = 16'h3F80; // BF16 1.0
        end
        prec_mode     = PREC_BF16;
        acc_in_fp32   = 32'h4180_0000; // 16.0
        tag_in        = 4'hC;
        in_valid      = 1'b1;
        @(negedge clk);
        in_valid      = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_eq("BF16_MMA_80.0", acc_out_fp32, 32'h42A0_0000);

        // ---------------------------------------------------------------------
        // Test 4: 2:4 Structured Sparsity (16 active lanes out of 32)
        // MXFP4 +2.0 * +2.0 = 4.0 * 16 active lanes = 64.0 (0x4280_0000)
        // ---------------------------------------------------------------------
        @(negedge clk);
        for (i = 0; i < 32; i = i + 1) begin
            vec_a[i*16 +: 16] = 16'h0004; // E2M1 +2.0
            vec_b[i*16 +: 16] = 16'h0004; // E2M1 +2.0
        end
        prec_mode     = PREC_MXFP4;
        sparse_2_4_en = 1'b1;
        sparse_mask   = 32'h5555_5555; // 2:4 active mask (16 lanes active)
        scale_a_e8m0  = 8'd127;
        scale_b_e8m0  = 8'd127;
        acc_in_fp32   = 32'h0000_0000;
        tag_in        = 4'hD;
        in_valid      = 1'b1;
        @(negedge clk);
        in_valid      = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_eq("MXFP4_SPARSE_2_4_64.0", acc_out_fp32, 32'h4280_0000);

        // Test 5: TE v2 amax tracking (highest |acc| seen was 192.0 = 0x4340_0000)
        check_eq("TE_V2_AMAX_192.0", te_amax_fp32, 32'h4340_0000);

        $display("=============================================");
        $display("tb_mx_tensor_core SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_mx_tensor_core FAILED");
        $finish;
    end
endmodule
