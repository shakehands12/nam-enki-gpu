// =============================================================================
// Self-Checking Testbench: 3-Stage Pipelined IEEE-754 FP32 FMA (fp32_fma_pipe)
// File: tb/tb_fp32_fma.sv
// Tests:
//   1. Normal FMA: 2.0 * 3.5 + 1.5 = 8.5 (0x4108_0000)
//   2. Cancellation / Sign-magnitude sub: 4.0 * 2.5 + (-10.0) = 0.0
//   3. Negative result: (-3.0) * 2.0 + 1.0 = -5.0 (0xC0A0_0000)
//   4. Special cases: Inf * 0.0 = NaN (flag_nan=1), Inf + 1.0 = Inf (flag_inf=1)
// =============================================================================
`timescale 1ns/1ps

module tb_fp32_fma;
    logic        clk, rst_n;
    logic        in_valid;
    logic [31:0] a, b, c;
    logic [3:0]  tag_in;

    logic        out_valid;
    logic [31:0] res;
    logic [3:0]  tag_out;
    logic        flag_nan, flag_inf, flag_zero, flag_overflow;

    int pass_cnt = 0;
    int fail_cnt = 0;

    fp32_fma_pipe dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (in_valid),
        .a             (a),
        .b             (b),
        .c             (c),
        .tag_in        (tag_in),
        .out_valid     (out_valid),
        .res           (res),
        .tag_out       (tag_out),
        .flag_nan      (flag_nan),
        .flag_inf      (flag_inf),
        .flag_zero     (flag_zero),
        .flag_overflow (flag_overflow)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task automatic check_cond(input string name, input logic cond);
        begin
            if (cond) begin
                $display("[PASS] %s (res=0x%08h)", name, res);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("[FAIL] %s (res=0x%08h)", name, res);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    initial begin
        rst_n = 1'b0; in_valid = 1'b0;
        a = 32'd0; b = 32'd0; c = 32'd0; tag_in = 4'd0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // Test 1: 2.0 * 3.5 + 1.5 = 8.5 (0x4108_0000)
        a = 32'h4000_0000; b = 32'h4060_0000; c = 32'h3FC0_0000; tag_in = 4'h1;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("FMA_2.0x3.5+1.5_EQ_8.5", (res === 32'h4108_0000) && (tag_out === 4'h1));

        // Test 2: Exact cancellation: 4.0 * 2.5 + (-10.0) = 0.0
        a = 32'h4080_0000; b = 32'h4020_0000; c = 32'hC120_0000; tag_in = 4'h2;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("FMA_EXACT_CANCEL_ZERO", flag_zero && (res[30:0] === 31'd0));

        // Test 3: Negative result: (-3.0) * 2.0 + 1.0 = -5.0 (0xC0A0_0000)
        a = 32'hC040_0000; b = 32'h4000_0000; c = 32'h3F80_0000; tag_in = 4'h3;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("FMA_NEG_5.0", res === 32'hC0A0_0000);

        // Test 4: Inf * 0.0 + 1.0 = NaN
        a = 32'h7F80_0000; b = 32'h0000_0000; c = 32'h3F80_0000; tag_in = 4'h4;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("FMA_INF_MUL_ZERO_NAN", flag_nan && (res === 32'h7FC0_0000));

        // Test 5: Inf * 2.0 + 1.0 = +Inf
        a = 32'h7F80_0000; b = 32'h4000_0000; c = 32'h3F80_0000; tag_in = 4'h5;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("FMA_INF_PROP", flag_inf && (res === 32'h7F80_0000));

        $display("=============================================");
        $display("tb_fp32_fma SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_fp32_fma FAILED");
        $finish;
    end
endmodule
