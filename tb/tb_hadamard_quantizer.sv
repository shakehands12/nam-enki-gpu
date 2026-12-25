// =============================================================================
// Self-Checking Testbench: ENKI Signature H32 Hadamard + E8M0 Half-Scale Quantizer
// File: tb/tb_hadamard_quantizer.sv
// Tests:
//   1. Outlier vector [40.0, 1.0, ..., 1.0]: proves hadamard_en=1 achieves
//      dramatically lower reconstruction MSE than standard OCP MXFP4 (hadamard_en=0)
//   2. half_scale_en=1 triggers half_scale_chosen=1 on a vector where scale/2 wins
//   3. enki1_soc_top decodes and executes TE.QUANT.HAD (flags[4]=1) cleanly via AXI4-Lite
// =============================================================================
`timescale 1ns/1ps

module tb_hadamard_quantizer;
    logic             clk, rst_n;
    logic             in_valid, hadamard_en, half_scale_en;
    logic [32*32-1:0] vec_fp32;
    logic             out_valid, half_scale_chosen;
    logic [32*4-1:0]  vec_mxfp4;
    logic [7:0]       scale_e8m0;
    logic [31:0]      amax_fp32;

    int pass_cnt = 0;
    int fail_cnt = 0;

    ocp_mx_quantizer #(.BLOCK_SIZE(32)) u_quant (
        .clk               (clk),
        .rst_n             (rst_n),
        .in_valid          (in_valid),
        .vec_fp32          (vec_fp32),
        .hadamard_en       (hadamard_en),
        .half_scale_en     (half_scale_en),
        .out_valid         (out_valid),
        .vec_mxfp4         (vec_mxfp4),
        .scale_e8m0        (scale_e8m0),
        .amax_fp32         (amax_fp32),
        .half_scale_chosen (half_scale_chosen)
    );

    // SoC instance for TE.QUANT.HAD end-to-end execution check
    logic [11:0] awaddr, araddr;
    logic        awvalid, awready, wvalid, wready, bvalid, bready;
    logic [31:0] wdata, rdata;
    logic [1:0]  bresp, rresp;
    logic        arvalid, arready, rvalid, rready;
    logic        jtag_tdo, dft_scan_out, soc_running, soc_halted;
    logic [7:0]  soc_pc;
    logic [31:0] soc_last_result, pmu_cycles, pmu_inst, pmu_tc, pmu_hbm;

    enki1_soc_top u_soc (
        .clk                  (clk),
        .rst_n                (rst_n),
        .s_axi_awaddr         (awaddr),
        .s_axi_awvalid        (awvalid),
        .s_axi_awready        (awready),
        .s_axi_wdata          (wdata),
        .s_axi_wstrb          (4'hF),
        .s_axi_wvalid         (wvalid),
        .s_axi_wready         (wready),
        .s_axi_bresp          (bresp),
        .s_axi_bvalid         (bvalid),
        .s_axi_bready         (bready),
        .s_axi_araddr         (araddr),
        .s_axi_arvalid        (arvalid),
        .s_axi_arready        (arready),
        .s_axi_rdata          (rdata),
        .s_axi_rresp          (rresp),
        .s_axi_rvalid         (rvalid),
        .s_axi_rready         (rready),
        .jtag_tck             (1'b0),
        .jtag_trst_n          (rst_n),
        .jtag_tms             (1'b1),
        .jtag_tdi             (1'b0),
        .jtag_tdo             (jtag_tdo),
        .dft_scan_en          (1'b0),
        .dft_scan_in          (1'b0),
        .dft_scan_out         (dft_scan_out),
        .soc_running          (soc_running),
        .soc_halted           (soc_halted),
        .soc_pc               (soc_pc),
        .soc_last_result      (soc_last_result),
        .pmu_cycles           (pmu_cycles),
        .pmu_inst_retired     (pmu_inst),
        .pmu_tc_active_cycles (pmu_tc),
        .pmu_hbm_ops          (pmu_hbm)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Helper: decode E2M1 4-bit to real
    function automatic real e2m1_to_real(input logic [3:0] q);
        real m;
        begin
            case (q[2:0])
                3'b000: m = 0.0;
                3'b001: m = 0.5;
                3'b010: m = 1.0;
                3'b011: m = 1.5;
                3'b100: m = 2.0;
                3'b101: m = 3.0;
                3'b110: m = 4.0;
                default: m = 6.0;
            endcase
            e2m1_to_real = q[3] ? -m : m;
        end
    endfunction

    function automatic real scale_to_real(input logic [7:0] sc);
        int e;
        real r;
        int k;
        begin
            e = sc - 127;
            r = 1.0;
            if (e > 0) begin
                for (k = 0; k < e; k = k + 1) r = r * 2.0;
            end else if (e < 0) begin
                for (k = 0; k < -e; k = k + 1) r = r * 0.5;
            end
            scale_to_real = r;
        end
    endfunction

    task automatic axi_write(input logic [11:0] addr, input logic [31:0] data);
        begin
            @(negedge clk);
            awaddr = addr; awvalid = 1'b1;
            wdata  = data; wvalid  = 1'b1; bready = 1'b1;
            @(negedge clk);
            awvalid = 1'b0; wvalid = 1'b0;
            wait (bvalid === 1'b1);
            @(negedge clk);
            bready = 1'b0;
        end
    endtask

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

    integer i, j, stride, grp, idx_a, idx_b;
    real orig_v [0:31];
    real dq_std [0:31];
    real dq_had [0:31];
    real tmp_a, tmp_b, mse_std, mse_had, sc_r;

    initial begin
        rst_n = 1'b0; in_valid = 1'b0; hadamard_en = 1'b0; half_scale_en = 1'b0;
        vec_fp32 = '0;
        awaddr = 12'd0; awvalid = 1'b0; wdata = 32'd0; wvalid = 1'b0; bready = 1'b0;
        araddr = 12'd0; arvalid = 1'b0; rready = 1'b0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // ---------------------------------------------------------------------
        // Test 1: Outlier vector [40.0, 1.0, ..., 1.0]
        // Compare Standard OCP MXFP4 (hadamard_en=0) vs ENKI H32 (hadamard_en=1)
        // ---------------------------------------------------------------------
        orig_v[0] = 40.0;
        vec_fp32[0*32 +: 32] = 32'h4220_0000; // 40.0
        for (i = 1; i < 32; i = i + 1) begin
            orig_v[i] = 1.0;
            vec_fp32[i*32 +: 32] = 32'h3F80_0000; // 1.0
        end

        // 1a) Standard MXFP4
        hadamard_en = 1'b0; half_scale_en = 1'b0; in_valid = 1'b1;
        @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        sc_r = scale_to_real(scale_e8m0);
        mse_std = 0.0;
        for (i = 0; i < 32; i = i + 1) begin
            dq_std[i] = e2m1_to_real(vec_mxfp4[i*4 +: 4]) * sc_r;
            mse_std = mse_std + (orig_v[i] - dq_std[i]) * (orig_v[i] - dq_std[i]);
        end
        mse_std = mse_std / 32.0;

        // 1b) ENKI H32 Hadamard MXFP4 (hadamard_en=1)
        @(negedge clk);
        hadamard_en = 1'b1; half_scale_en = 1'b0; in_valid = 1'b1;
        @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        sc_r = scale_to_real(scale_e8m0);
        for (i = 0; i < 32; i = i + 1) begin
            dq_had[i] = e2m1_to_real(vec_mxfp4[i*4 +: 4]) * sc_r;
        end
        // Inverse FWHT: x_hat = (H32 * y) / 32 (since forward unit outputs H32*x/8,
        // wait: q4_11_to_fp32 compensated *8, so y = H32*x; inverse is H32*y / 32!)
        for (stride = 1; stride < 32; stride = stride * 2) begin
            for (grp = 0; grp < 32; grp = grp + stride * 2) begin
                for (j = 0; j < stride; j = j + 1) begin
                    idx_a = grp + j;
                    idx_b = idx_a + stride;
                    tmp_a = dq_had[idx_a];
                    tmp_b = dq_had[idx_b];
                    dq_had[idx_a] = tmp_a + tmp_b;
                    dq_had[idx_b] = tmp_a - tmp_b;
                end
            end
        end
        mse_had = 0.0;
        for (i = 0; i < 32; i = i + 1) begin
            dq_had[i] = dq_had[i] / 32.0;
            mse_had = mse_had + (orig_v[i] - dq_had[i]) * (orig_v[i] - dq_had[i]);
        end
        mse_had = mse_had / 32.0;

        $display("[INFO] Outlier [40,1..1] MSE: Standard_MXFP4=%.4f vs ENKI_H32=%.4f (%.2fx lower)",
                 mse_std, mse_had, (mse_had > 0.0) ? (mse_std / mse_had) : 999.0);
        check_cond("HADAMARD_REDUCES_OUTLIER_MSE", mse_had < (mse_std * 0.6));

        // ---------------------------------------------------------------------
        // Test 2: Half-scale clip wins when 1 lane is 4.25 and 31 lanes are 1.25
        // (amax=4.25 -> exp=129 -> scale_full=127 (1.0), scale_half=126 (0.5):
        //  under scale_full=1.0: 1.25 rounds to 1.0 (err 0.25*31=7.75);
        //  under scale_half=0.5: 1.25/0.5=2.5 -> 2.0 (rec 1.0) or 1.5/0.5=3.0 exact!
        //  Use 1 lane = 4.1 (exp=129 -> scale_full=1.0), 31 lanes = 0.75 (exact under 0.5: 0.75/0.5=1.5!))
        // ---------------------------------------------------------------------
        @(negedge clk);
        vec_fp32[0*32 +: 32] = 32'h4083_3333; // 4.1
        for (i = 1; i < 32; i = i + 1) begin
            vec_fp32[i*32 +: 32] = 32'h3F40_0000; // 0.75 (err 0.25 under scale=1.0, err 0.0 under scale=0.5!)
        end
        hadamard_en = 1'b0; half_scale_en = 1'b1; in_valid = 1'b1;
        @(negedge clk); in_valid = 1'b0;
        wait (out_valid === 1'b1); @(negedge clk);
        check_cond("HALF_SCALE_CHOSEN_ON_CLIP_WIN", (half_scale_chosen === 1'b1) && (scale_e8m0 === 8'd126));

        // ---------------------------------------------------------------------
        // Test 3: enki1_soc_top executes TE.QUANT.HAD (opcode 0x05, flags[4]=1)
        // ---------------------------------------------------------------------
        axi_write(12'h020, 32'd32); // S0
        axi_write(12'h024, 32'h4140_0000); // 12.0
        axi_write(12'h010, 32'd0);
        // PC 0: TE.QUANT.HAD Q0, S0 (flags = 8'h10)
        axi_write(12'h014, 32'h1000_0020);
        axi_write(12'h018, 32'h0580_4000);
        // PC 1: HALT
        axi_write(12'h014, 32'h0000_0000);
        axi_write(12'h018, 32'hFF00_0000);
        // Start SoC
        axi_write(12'h000, 32'h0000_0009);
        wait (soc_halted === 1'b1);
        repeat (2) @(negedge clk);
        check_cond("SOC_EXEC_TE_QUANT_HAD_CLEAN", (pmu_inst == 32'd2) && (soc_last_result[11:4] == 8'd133) && (soc_last_result[3:0] == 4'h7));

        $display("=============================================");
        $display("tb_hadamard_quantizer SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_hadamard_quantizer FAILED");
        $finish;
    end
endmodule
