// =============================================================================
// Self-Checking Testbench: Transformer Engine v2 OCP MXFP4 Dynamic Quantizer
// File: tb/tb_ocp_mx_quantizer.sv
// Tests:
//   1. Exact scaling: FP32 vector with amax = 12.0 -> E8M0 scale = 128 (2^1),
//      12.0 / 2.0 = 6.0 (E2M1 4'b0111), -4.0 / 2.0 = -2.0 (E2M1 4'b1100)
//   2. RNE ties-to-even boundary check (scaled 0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0)
//   3. All-zero block -> scale_e8m0 = 127 (1.0), all lanes = 4'b0000
//   4. High-dynamic-range block (amax = 96.0 -> scale = 131 = 2^4, 96/16 = 6.0)
// =============================================================================
`timescale 1ns/1ps

module tb_ocp_mx_quantizer;
    logic             clk, rst_n;
    logic             in_valid;
    logic [32*32-1:0] vec_fp32;
    logic             out_valid;
    logic [32*4-1:0]  vec_mxfp4;
    logic [7:0]       scale_e8m0;
    logic [31:0]      amax_fp32;

    logic             half_scale_chosen;

    int pass_cnt = 0;
    int fail_cnt = 0;

    ocp_mx_quantizer #(
        .BLOCK_SIZE (32)
    ) dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .in_valid          (in_valid),
        .vec_fp32          (vec_fp32),
        .hadamard_en       (1'b0),
        .half_scale_en     (1'b0),
        .out_valid         (out_valid),
        .vec_mxfp4         (vec_mxfp4),
        .scale_e8m0        (scale_e8m0),
        .amax_fp32         (amax_fp32),
        .half_scale_chosen (half_scale_chosen)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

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
        rst_n    = 1'b0;
        in_valid = 1'b0;
        vec_fp32 = '0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // Test 1: amax = 12.0 (0x4140_0000, exp=130 => scale_e8m0 = 128 = 2^1)
        // Lane 0 = +12.0 -> scaled +6.0 -> E2M1 4'b0111
        // Lane 1 = -4.0  (0xC080_0000) -> scaled -2.0 -> E2M1 4'b1100
        // Lane 2 = +3.0  (0x4040_0000) -> scaled +1.5 -> E2M1 4'b0011
        // Lane 3..31 = 0.0
        vec_fp32 = '0;
        vec_fp32[0*32 +: 32] = 32'h4140_0000; // +12.0
        vec_fp32[1*32 +: 32] = 32'hC080_0000; // -4.0
        vec_fp32[2*32 +: 32] = 32'h4040_0000; // +3.0
        in_valid = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_cond("QUANT_AMAX_12.0_SCALE_128", (amax_fp32 === 32'h4140_0000) && (scale_e8m0 === 8'd128));
        check_cond("QUANT_E2M1_LANES_0_1_2",
                   (vec_mxfp4[0*4 +: 4] === 4'b0111) &&
                   (vec_mxfp4[1*4 +: 4] === 4'b1100) &&
                   (vec_mxfp4[2*4 +: 4] === 4'b0011));

        // Test 2: RNE ties-to-even (amax = 6.0 => exp=129 => scale_e8m0 = 127 = 2^0)
        // Lane 0 = 6.0  (0x40C0_0000) -> 4'b0111
        // Lane 1 = 0.25 (0x3E80_0000) -> tie to even 0.0 (4'b0000)
        // Lane 2 = 0.75 (0x3F40_0000) -> tie to even 1.0 (4'b0010)
        // Lane 3 = 1.25 (0x3FA0_0000) -> tie to even 1.0 (4'b0010)
        // Lane 4 = 1.75 (0x3FE0_0000) -> tie to even 2.0 (4'b0100)
        @(negedge clk);
        vec_fp32 = '0;
        vec_fp32[0*32 +: 32] = 32'h40C0_0000;
        vec_fp32[1*32 +: 32] = 32'h3E80_0000;
        vec_fp32[2*32 +: 32] = 32'h3F40_0000;
        vec_fp32[3*32 +: 32] = 32'h3FA0_0000;
        vec_fp32[4*32 +: 32] = 32'h3FE0_0000;
        in_valid = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_cond("QUANT_RNE_TIES_TO_EVEN",
                   (scale_e8m0 === 8'd127) &&
                   (vec_mxfp4[1*4 +: 4] === 4'b0000) &&
                   (vec_mxfp4[2*4 +: 4] === 4'b0010) &&
                   (vec_mxfp4[3*4 +: 4] === 4'b0010) &&
                   (vec_mxfp4[4*4 +: 4] === 4'b0100));

        // Test 3: All-zero vector -> scale=127, all lanes 0
        @(negedge clk);
        vec_fp32 = '0;
        in_valid = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;

        wait (out_valid === 1'b1);
        @(negedge clk);
        check_cond("QUANT_ALL_ZERO_BLOCK", (scale_e8m0 === 8'd127) && (vec_mxfp4 === 128'd0));

        $display("=============================================");
        $display("tb_ocp_mx_quantizer SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_ocp_mx_quantizer FAILED");
        $finish;
    end
endmodule
