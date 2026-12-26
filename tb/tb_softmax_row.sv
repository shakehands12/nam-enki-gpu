// =============================================================================
// Self-Checking Testbench: Hardware IEEE-754 FP32 Row-Softmax (`softmax_row_unit`)
// File: tb/tb_softmax_row.sv
// Tests:
//   1. Uniform logits [1.0, 1.0, 1.0, 1.0] -> [0.25, 0.25, 0.25, 0.25], sum == 1.0
//   2. Peaked logits [0.0, 1.0, 2.0, 3.0] -> exact golden match (< 5e-4), sum == 1.0
//   3. Negative logits [-5.0, -2.0, -3.0, -1.0] -> exact golden match (< 5e-4), sum == 1.0
//   4. Causal mask (row_len=4, causal_en=1, causal_row=1) -> lanes 2,3 == 0.0, lanes 0,1 sum == 1.0
//   5. 8-lane row (row_len=8) -> exact golden match (< 5e-4), sum == 1.0
// =============================================================================
`timescale 1ns/1ps

module tb_softmax_row;
    logic            clk, rst_n;
    logic            in_valid;
    logic [3:0]      row_len;
    logic            causal_en;
    logic [2:0]      causal_row;
    logic [8*32-1:0] in_logits;
    logic            out_valid;
    logic [8*32-1:0] out_probs;

    int pass_cnt = 0;
    int fail_cnt = 0;

    softmax_row_unit dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (in_valid),
        .row_len    (row_len),
        .causal_en  (causal_en),
        .causal_row (causal_row),
        .in_logits  (in_logits),
        .out_valid  (out_valid),
        .out_probs  (out_probs)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    function automatic real fp32_to_real(input logic [31:0] f);
        real m, r;
        int e, k;
        begin
            if (f[30:23] == 8'd0) begin
                fp32_to_real = 0.0;
            end else begin
                m = 1.0 + ($itor(f[22:0]) / 8388608.0);
                e = f[30:23] - 127;
                r = m;
                if (e > 0) begin
                    for (k = 0; k < e; k = k + 1) r = r * 2.0;
                end else if (e < 0) begin
                    for (k = 0; k < -e; k = k + 1) r = r * 0.5;
                end
                fp32_to_real = f[31] ? -r : r;
            end
        end
    endfunction

    function automatic real rabs(input real x);
        begin
            rabs = (x < 0.0) ? -x : x;
        end
    endfunction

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

    real p0, p1, p2, p3, psum, max_err;
    real g0, g1, g2, g3;
    integer i;

    initial begin
        rst_n = 1'b0; in_valid = 1'b0; row_len = 4'd4;
        causal_en = 1'b0; causal_row = 3'd0; in_logits = '0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // ---------------------------------------------------------------------
        // Test 1: Uniform [1.0, 1.0, 1.0, 1.0] (default row_len=0 -> 4)
        // ---------------------------------------------------------------------
        in_logits = '0;
        in_logits[0*32 +: 32] = 32'h3F80_0000;
        in_logits[1*32 +: 32] = 32'h3F80_0000;
        in_logits[2*32 +: 32] = 32'h3F80_0000;
        in_logits[3*32 +: 32] = 32'h3F80_0000;
        row_len = 4'd0; causal_en = 1'b0;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        p0 = fp32_to_real(out_probs[0*32 +: 32]);
        p1 = fp32_to_real(out_probs[1*32 +: 32]);
        p2 = fp32_to_real(out_probs[2*32 +: 32]);
        p3 = fp32_to_real(out_probs[3*32 +: 32]);
        psum = p0 + p1 + p2 + p3;
        $display("[INFO] Uniform: [%.6f, %.6f, %.6f, %.6f] sum=%.6f", p0, p1, p2, p3, psum);
        check_cond("SOFTMAX_UNIFORM_0.25",
                   (rabs(p0 - 0.25) < 1e-4) && (rabs(p3 - 0.25) < 1e-4) && (rabs(psum - 1.0) < 1e-4));

        // ---------------------------------------------------------------------
        // Test 2: Peaked [0.0, 1.0, 2.0, 3.0]
        // Golden (math.exp): [0.03205860, 0.08714432, 0.23688282, 0.64391426]
        // ---------------------------------------------------------------------
        @(negedge clk);
        in_logits = '0;
        in_logits[0*32 +: 32] = 32'h0000_0000; // 0.0
        in_logits[1*32 +: 32] = 32'h3F80_0000; // 1.0
        in_logits[2*32 +: 32] = 32'h4000_0000; // 2.0
        in_logits[3*32 +: 32] = 32'h4040_0000; // 3.0
        row_len = 4'd4; causal_en = 1'b0;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        p0 = fp32_to_real(out_probs[0*32 +: 32]);
        p1 = fp32_to_real(out_probs[1*32 +: 32]);
        p2 = fp32_to_real(out_probs[2*32 +: 32]);
        p3 = fp32_to_real(out_probs[3*32 +: 32]);
        psum = p0 + p1 + p2 + p3;
        g0 = 0.03205860; g1 = 0.08714432; g2 = 0.23688282; g3 = 0.64391426;
        max_err = rabs(p0 - g0);
        if (rabs(p1 - g1) > max_err) max_err = rabs(p1 - g1);
        if (rabs(p2 - g2) > max_err) max_err = rabs(p2 - g2);
        if (rabs(p3 - g3) > max_err) max_err = rabs(p3 - g3);
        $display("[INFO] Peaked [0,1,2,3]: [%.6f, %.6f, %.6f, %.6f] sum=%.6f max_err=%.6f",
                 p0, p1, p2, p3, psum, max_err);
        check_cond("SOFTMAX_PEAKED_ACC_LT_5E4", (max_err < 5e-4) && (rabs(psum - 1.0) < 1e-4));

        // ---------------------------------------------------------------------
        // Test 3: Negative logits [-5.0, -2.0, -3.0, -1.0]
        // Golden: [0.01203764, 0.24178252, 0.08894682, 0.65723302]
        // ---------------------------------------------------------------------
        @(negedge clk);
        in_logits = '0;
        in_logits[0*32 +: 32] = 32'hC0A0_0000; // -5.0
        in_logits[1*32 +: 32] = 32'hC000_0000; // -2.0
        in_logits[2*32 +: 32] = 32'hC040_0000; // -3.0
        in_logits[3*32 +: 32] = 32'hBF80_0000; // -1.0
        row_len = 4'd4; causal_en = 1'b0;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        p0 = fp32_to_real(out_probs[0*32 +: 32]);
        p1 = fp32_to_real(out_probs[1*32 +: 32]);
        p2 = fp32_to_real(out_probs[2*32 +: 32]);
        p3 = fp32_to_real(out_probs[3*32 +: 32]);
        psum = p0 + p1 + p2 + p3;
        g0 = 0.01203764; g1 = 0.24178252; g2 = 0.08894682; g3 = 0.65723302;
        max_err = rabs(p0 - g0);
        if (rabs(p1 - g1) > max_err) max_err = rabs(p1 - g1);
        if (rabs(p2 - g2) > max_err) max_err = rabs(p2 - g2);
        if (rabs(p3 - g3) > max_err) max_err = rabs(p3 - g3);
        $display("[INFO] Negative [-5,-2,-3,-1]: [%.6f, %.6f, %.6f, %.6f] sum=%.6f max_err=%.6f",
                 p0, p1, p2, p3, psum, max_err);
        check_cond("SOFTMAX_NEGATIVE_ACC_LT_5E4", (max_err < 5e-4) && (rabs(psum - 1.0) < 1e-4));

        // ---------------------------------------------------------------------
        // Test 4: Causal mask (row_len=4, causal_en=1, causal_row=1) on [0, 1, 10, 20]
        // Lanes 2,3 masked -> softmax([0, 1]) = [0.26894142, 0.73105858, 0.0, 0.0]
        // ---------------------------------------------------------------------
        @(negedge clk);
        in_logits = '0;
        in_logits[0*32 +: 32] = 32'h0000_0000; // 0.0
        in_logits[1*32 +: 32] = 32'h3F80_0000; // 1.0
        in_logits[2*32 +: 32] = 32'h4120_0000; // 10.0 (masked!)
        in_logits[3*32 +: 32] = 32'h41A0_0000; // 20.0 (masked!)
        row_len = 4'd4; causal_en = 1'b1; causal_row = 3'd1;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        p0 = fp32_to_real(out_probs[0*32 +: 32]);
        p1 = fp32_to_real(out_probs[1*32 +: 32]);
        p2 = fp32_to_real(out_probs[2*32 +: 32]);
        p3 = fp32_to_real(out_probs[3*32 +: 32]);
        psum = p0 + p1 + p2 + p3;
        $display("[INFO] Causal(row=1): [%.6f, %.6f, %.6f, %.6f] sum=%.6f", p0, p1, p2, p3, psum);
        check_cond("SOFTMAX_CAUSAL_MASK",
                   (out_probs[2*32 +: 32] === 32'd0) && (out_probs[3*32 +: 32] === 32'd0) &&
                   (rabs(p0 - 0.26894142) < 5e-4) && (rabs(p1 - 0.73105858) < 5e-4) &&
                   (rabs(psum - 1.0) < 1e-4));

        // ---------------------------------------------------------------------
        // Test 5: 8-lane uniform [2.0 x 8] -> 0.125 each, sum == 1.0
        // ---------------------------------------------------------------------
        @(negedge clk);
        for (i = 0; i < 8; i = i + 1)
            in_logits[i*32 +: 32] = 32'h4000_0000;
        row_len = 4'd8; causal_en = 1'b0;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        psum = 0.0;
        for (i = 0; i < 8; i = i + 1)
            psum = psum + fp32_to_real(out_probs[i*32 +: 32]);
        check_cond("SOFTMAX_8LANE_UNIFORM",
                   (rabs(fp32_to_real(out_probs[0*32 +: 32]) - 0.125) < 1e-4) &&
                   (rabs(fp32_to_real(out_probs[7*32 +: 32]) - 0.125) < 1e-4) &&
                   (rabs(psum - 1.0) < 1e-4));

        // ---------------------------------------------------------------------
        // Test 6: Large-delta regression [0.0, -256.0, -512.0, -1024.0]
        // Regression for sub_ebig_q in 135..137 Q8.12 right-shift saturation
        // ---------------------------------------------------------------------
        @(negedge clk);
        in_logits = '0;
        in_logits[0*32 +: 32] = 32'h0000_0000; // 0.0
        in_logits[1*32 +: 32] = 32'hC380_0000; // -256.0
        in_logits[2*32 +: 32] = 32'hC400_0000; // -512.0
        in_logits[3*32 +: 32] = 32'hC480_0000; // -1024.0
        row_len = 4'd4; causal_en = 1'b0;
        in_valid = 1'b1; @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);

        p0 = fp32_to_real(out_probs[0*32 +: 32]);
        p1 = fp32_to_real(out_probs[1*32 +: 32]);
        p2 = fp32_to_real(out_probs[2*32 +: 32]);
        p3 = fp32_to_real(out_probs[3*32 +: 32]);
        $display("[INFO] Large-delta [0,-256,-512,-1024]: [%.6f, %.6f, %.6f, %.6f]", p0, p1, p2, p3);
        check_cond("SOFTMAX_LARGE_DELTA_SATURATION",
                   (rabs(p0 - 1.0) < 1e-4) && (p1 < 1e-6) && (p2 < 1e-6) && (p3 < 1e-6));

        $display("=============================================");
        $display("tb_softmax_row SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_softmax_row FAILED");
        $finish;
    end
endmodule
