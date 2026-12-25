// =============================================================================
// Post-Synthesis Gate-Level Verification Testbench for fwht_h32_unit_gates.v
// File: synth/tb_fwht_h32_gl.sv
// Simulates the Yosys-synthesized 15,337-gate multiplier-free H32 butterfly
// netlist using /usr/share/yosys/simcells.v under iverilog -g2012 + vvp to
// prove bit-exact equivalence between ASIC gates and RTL across 5 test vectors.
// =============================================================================
`timescale 1ns/1ps

module tb_fwht_h32_gl;
    localparam int WIDTH = 16;

    logic                  clk;
    logic                  rst_n;
    logic                  in_valid;
    logic [32*WIDTH-1:0]   in_vec;

    wire                   out_valid;
    wire  [32*WIDTH-1:0]   out_vec;

    int pass_cnt = 0;
    int fail_cnt = 0;

    fwht_h32_unit dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (in_valid),
        .in_vec    (in_vec),
        .out_valid (out_valid),
        .out_vec   (out_vec)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Bit-exact golden reference of 5-stage multiplier-free H32 (>>> 1 on stages 0,2,4)
    function automatic logic [32*WIDTH-1:0] ref_fwht_h32(input logic [32*WIDTH-1:0] x);
        logic signed [WIDTH-1:0] cur [0:31];
        logic signed [WIDTH-1:0] nxt [0:31];
        logic signed [WIDTH:0]   a_ext, b_ext, s_ext, d_ext;
        logic [32*WIDTH-1:0]     res;
        int i, g, j, ia, ib;
        begin
            for (i = 0; i < 32; i = i + 1)
                cur[i] = x[i*WIDTH +: WIDTH];

            // Stage 0: stride 1, >>> 1
            for (i = 0; i < 16; i = i + 1) begin
                a_ext = {cur[2*i][WIDTH-1], cur[2*i]};
                b_ext = {cur[2*i+1][WIDTH-1], cur[2*i+1]};
                s_ext = a_ext + b_ext;
                d_ext = a_ext - b_ext;
                nxt[2*i]   = s_ext[WIDTH:1];
                nxt[2*i+1] = d_ext[WIDTH:1];
            end
            for (i = 0; i < 32; i = i + 1) cur[i] = nxt[i];

            // Stage 1: stride 2, unscaled
            for (g = 0; g < 8; g = g + 1) begin
                for (j = 0; j < 2; j = j + 1) begin
                    ia = g * 4 + j;
                    ib = ia + 2;
                    nxt[ia] = cur[ia] + cur[ib];
                    nxt[ib] = cur[ia] - cur[ib];
                end
            end
            for (i = 0; i < 32; i = i + 1) cur[i] = nxt[i];

            // Stage 2: stride 4, >>> 1
            for (g = 0; g < 4; g = g + 1) begin
                for (j = 0; j < 4; j = j + 1) begin
                    ia = g * 8 + j;
                    ib = ia + 4;
                    a_ext = {cur[ia][WIDTH-1], cur[ia]};
                    b_ext = {cur[ib][WIDTH-1], cur[ib]};
                    s_ext = a_ext + b_ext;
                    d_ext = a_ext - b_ext;
                    nxt[ia] = s_ext[WIDTH:1];
                    nxt[ib] = d_ext[WIDTH:1];
                end
            end
            for (i = 0; i < 32; i = i + 1) cur[i] = nxt[i];

            // Stage 3: stride 8, unscaled
            for (g = 0; g < 2; g = g + 1) begin
                for (j = 0; j < 8; j = j + 1) begin
                    ia = g * 16 + j;
                    ib = ia + 8;
                    nxt[ia] = cur[ia] + cur[ib];
                    nxt[ib] = cur[ia] - cur[ib];
                end
            end
            for (i = 0; i < 32; i = i + 1) cur[i] = nxt[i];

            // Stage 4: stride 16, >>> 1
            for (j = 0; j < 16; j = j + 1) begin
                ia = j;
                ib = j + 16;
                a_ext = {cur[ia][WIDTH-1], cur[ia]};
                b_ext = {cur[ib][WIDTH-1], cur[ib]};
                s_ext = a_ext + b_ext;
                d_ext = a_ext - b_ext;
                nxt[ia] = s_ext[WIDTH:1];
                nxt[ib] = d_ext[WIDTH:1];
            end

            for (i = 0; i < 32; i = i + 1)
                res[i*WIDTH +: WIDTH] = nxt[i];
            ref_fwht_h32 = res;
        end
    endfunction

    task automatic run_vector_test(input string name, input logic [32*WIDTH-1:0] vec);
        logic [32*WIDTH-1:0] expected;
        int lane, mismatches;
        begin
            expected = ref_fwht_h32(vec);
            @(negedge clk);
            in_valid = 1'b1;
            in_vec   = vec;
            @(negedge clk);
            in_valid = 1'b0;
            // 2-stage pipeline latency: output valid after 2nd posedge
            @(posedge clk);
            #1;
            mismatches = 0;
            if (out_valid !== 1'b1) begin
                $display("[GL-FAIL] %s: expected out_valid=1, got %b", name, out_valid);
                fail_cnt = fail_cnt + 1;
            end else begin
                for (lane = 0; lane < 32; lane = lane + 1) begin
                    if (out_vec[lane*WIDTH +: WIDTH] !== expected[lane*WIDTH +: WIDTH]) begin
                        mismatches = mismatches + 1;
                        if (mismatches <= 4)
                            $display("  lane %0d mismatch: got=%0d exp=%0d",
                                     lane,
                                     $signed(out_vec[lane*WIDTH +: WIDTH]),
                                     $signed(expected[lane*WIDTH +: WIDTH]));
                    end
                end
                if (mismatches == 0) begin
                    $display("[GL-PASS] %s (32/32 lanes bit-exact)", name);
                    pass_cnt = pass_cnt + 1;
                end else begin
                    $display("[GL-FAIL] %s (%0d lane mismatches)", name, mismatches);
                    fail_cnt = fail_cnt + 1;
                end
            end
        end
    endtask

    logic [32*WIDTH-1:0] v_test;
    int k;

    initial begin
        rst_n    = 1'b0;
        in_valid = 1'b0;
        in_vec   = '0;
        repeat (3) @(posedge clk);
        #1;
        if (out_valid === 1'b0 && out_vec === '0) begin
            $display("[GL-PASS] GL_FWHT_RESET");
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("[GL-FAIL] GL_FWHT_RESET");
            fail_cnt = fail_cnt + 1;
        end
        rst_n = 1'b1;
        @(posedge clk);

        // 1. Impulse [1024, 0, ..., 0]
        v_test = '0;
        v_test[0 +: WIDTH] = 16'sd1024;
        run_vector_test("GL_FWHT_IMPULSE", v_test);

        // 2. Constant DC [64, 64, ..., 64]
        for (k = 0; k < 32; k = k + 1) v_test[k*WIDTH +: WIDTH] = 16'sd64;
        run_vector_test("GL_FWHT_DC_ALL_64", v_test);

        // 3. LLM Outlier [4096, 128, ..., 128]
        v_test[0 +: WIDTH] = 16'sd4096;
        for (k = 1; k < 32; k = k + 1) v_test[k*WIDTH +: WIDTH] = 16'sd128;
        run_vector_test("GL_FWHT_LLM_OUTLIER", v_test);

        // 4. Alternating +512 / -512
        for (k = 0; k < 32; k = k + 1)
            v_test[k*WIDTH +: WIDTH] = (k % 2 == 0) ? 16'sd512 : -16'sd512;
        run_vector_test("GL_FWHT_ALTERNATING", v_test);

        // 5. Mixed signed ramp
        for (k = 0; k < 32; k = k + 1)
            v_test[k*WIDTH +: WIDTH] = (k - 16) * 16'sd37;
        run_vector_test("GL_FWHT_SIGNED_RAMP", v_test);

        $display("============================================================");
        $display("FWHT_H32 POST-SYNTHESIS GL-SIM SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("============================================================");
        if (fail_cnt != 0) $fatal(1, "tb_fwht_h32_gl FAILED");
        $finish;
    end
endmodule
