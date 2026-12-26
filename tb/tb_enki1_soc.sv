// =============================================================================
// Self-Checking Testbench: Executable ENKI-1 SoC (enki1_soc_top)
// File: tb/tb_enki1_soc.sv
// End-to-End Silicon Flow via AXI4-Lite CSR:
//   1. Read Silicon IDCODE (0x008) == 32'hE4C1_0001
//   2. Load FP32 operands into DMEM R1=2.5 (0x4020_0000), R2=4.0 (0x4080_0000),
//      S0=12.0 (0x4140_0000) via AXI4-Lite
//   3. Load real 64-bit CUNEI program into IMEM via AXI4-Lite:
//        PC 0: VADD.F32  R3, R1, R2           -> 6.5 (0x40D0_0000)
//        PC 1: VMUL.F32  R4, R3, R2           -> 26.0 (0x41D0_0000)
//        PC 2: TE.QUANT  Q0, S0               -> MXFP4 6.0 (0x7), scale=128 (2^1)
//        PC 3: MMA.MXFP4 T0, Q0, Q0, ZERO_ACC -> 32*(6.0*6.0)*2^(1+1) = 4608.0 (0x4590_0000)
//        PC 4: TMA.STORE G0, T0, imm=0x001004 -> HBM SECDED write
//        PC 5: HALT
//   4. Start SoC via CTRL=1, wait until STATUS.halted==1
//   5. Read back R3, R4, T0, and PMU counters via AXI4-Lite & verify exact match!
// =============================================================================
`timescale 1ns/1ps

module tb_enki1_soc;
    logic        clk, rst_n;
    logic [11:0] awaddr, araddr;
    logic        awvalid, awready, wvalid, wready, bvalid, bready;
    logic [31:0] wdata, rdata;
    logic [3:0]  wstrb;
    logic [1:0]  bresp, rresp;
    logic        arvalid, arready, rvalid, rready;

    logic        jtag_tdo, dft_scan_out;
    logic        soc_running, soc_halted;
    logic [7:0]  soc_pc;
    logic [31:0] soc_last_result, pmu_cycles, pmu_inst, pmu_tc, pmu_hbm;

    int pass_cnt = 0;
    int fail_cnt = 0;

    enki1_soc_top dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .s_axi_awaddr         (awaddr),
        .s_axi_awvalid        (awvalid),
        .s_axi_awready        (awready),
        .s_axi_wdata          (wdata),
        .s_axi_wstrb          (wstrb),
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

    task automatic axi_write(input logic [11:0] addr, input logic [31:0] data);
        begin
            @(negedge clk);
            awaddr = addr; awvalid = 1'b1;
            wdata  = data; wstrb = 4'hF; wvalid = 1'b1;
            bready = 1'b1;
            @(negedge clk);
            awvalid = 1'b0; wvalid = 1'b0;
            wait (bvalid === 1'b1);
            @(negedge clk);
            bready = 1'b0;
        end
    endtask

    task automatic axi_read(input logic [11:0] addr, output logic [31:0] data_out);
        begin
            @(negedge clk);
            araddr = addr; arvalid = 1'b1; rready = 1'b1;
            @(negedge clk);
            arvalid = 1'b0;
            wait (rvalid === 1'b1);
            data_out = rdata;
            @(negedge clk);
            rready = 1'b0;
        end
    endtask

    task automatic load_imem(input logic [63:0] instr);
        begin
            axi_write(12'h014, instr[31:0]);
            axi_write(12'h018, instr[63:32]);
        end
    endtask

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

    logic [31:0] rd_val, sm_p0, sm_p1, sm_p2, sm_p3, qt_w0;
    integer vi;
    real rp0, rp1, rp2, rp3, rsum;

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

    initial begin
        rst_n = 1'b0;
        awaddr = 12'd0; awvalid = 1'b0; wdata = 32'd0; wstrb = 4'hF; wvalid = 1'b0; bready = 1'b0;
        araddr = 12'd0; arvalid = 1'b0; rready = 1'b0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // 1. Check Silicon IDCODE via AXI4-Lite
        axi_read(12'h008, rd_val);
        check_eq("SOC_AXI_IDCODE", rd_val, 32'hE4C1_0001);

        // 2. Load DMEM inputs: R1=2.5 (idx 1), R2=4.0 (idx 2), S0=12.0 (idx 32)
        axi_write(12'h020, 32'd1);
        axi_write(12'h024, 32'h4020_0000); // R1 = 2.5
        axi_write(12'h024, 32'h4080_0000); // R2 = 4.0
        axi_write(12'h020, 32'd32);
        axi_write(12'h024, 32'h4140_0000); // S0 = 12.0

        // 3. Load 64-bit CUNEI program into IMEM starting at PC=0
        axi_write(12'h010, 32'd0);
        load_imem({8'h06, 8'h03, 8'h01, 8'h02, 8'h00, 24'h000000}); // VADD.F32 R3, R1, R2
        load_imem({8'h07, 8'h04, 8'h03, 8'h02, 8'h00, 24'h000000}); // VMUL.F32 R4, R3, R2
        load_imem({8'h05, 8'h80, 8'h40, 8'h00, 8'h00, 24'd32});     // TE.QUANT Q0, S0
        load_imem({8'h03, 8'h60, 8'h80, 8'h80, 8'h02, 24'h000000}); // MMA.MXFP4 T0, Q0, Q0, ZERO_ACC
        load_imem({8'h02, 8'hA0, 8'h60, 8'h00, 8'h00, 24'h001004}); // TMA.STORE G0, T0, 0x001004
        load_imem({8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'h000000}); // HALT

        // 4. Launch kernel (CTRL = cg_en | start = 0x9)
        axi_write(12'h000, 32'h0000_0009);
        wait (soc_halted === 1'b1);
        @(negedge clk);

        // 5. Read back R3 (6.5), R4 (26.0), T0 (4608.0 = 0x4590_0000), and PMU counters
        axi_write(12'h020, 32'd3);
        axi_read(12'h024, rd_val);
        check_eq("SOC_VADD_R3_6.5", rd_val, 32'h40D0_0000);
        axi_read(12'h024, rd_val);
        check_eq("SOC_VMUL_R4_26.0", rd_val, 32'h41D0_0000);

        axi_write(12'h020, 32'd64); // T0
        axi_read(12'h024, rd_val);
        check_eq("SOC_MMA_MXFP4_T0_4608.0", rd_val, 32'h4590_0000);

        axi_read(12'h034, rd_val);
        check_eq("SOC_PMU_INST_RETIRED_6", rd_val, 32'd6);

        axi_read(12'h03C, rd_val);
        check_eq("SOC_PMU_HBM_OPS_1", rd_val, 32'd1);

        // 6. CUNEI v2.0 Hardware Test: LOOP.DEC.INIT, VSUB.F32, ACT.SILU, LOOP.DEC, BNEZ/JMP
        // R10 = 1.0 (0x3F80_0000), R11 = 0.0 (acc), R12 = loop counter
        axi_write(12'h020, 32'd10);
        axi_write(12'h024, 32'h3F80_0000); // R10 = 1.0
        axi_write(12'h024, 32'h0000_0000); // R11 = 0.0
        axi_write(12'h010, 32'd0);
        // PC 0: LOOP.DEC.INIT R12, #4 (flags=0x01, imm=4)
        load_imem({8'h0B, 8'h0C, 8'h00, 8'h00, 8'h01, 24'd4});
        // PC 1: VADD.F32 R11, R11, R10 (R11 += 1.0, runs 4 times -> 4.0)
        load_imem({8'h06, 8'h0B, 8'h0B, 8'h0A, 8'h00, 24'd0});
        // PC 2: LOOP.DEC R12, PC=1 (flags=0x00, imm=1)
        load_imem({8'h0B, 8'h0C, 8'h00, 8'h00, 8'h00, 24'd1});
        // PC 3: VSUB.F32 R13, R11, R10 (4.0 - 1.0 = 3.0 = 0x4040_0000)
        load_imem({8'h0D, 8'h0D, 8'h0B, 8'h0A, 8'h00, 24'd0});
        // PC 4: ACT.SILU R14, R10 (silu(1.0) = 1.0 * clamp(0.5+0.25,0,1) = 0.75 = 0x3F40_0000)
        load_imem({8'h0E, 8'h0E, 8'h0A, 8'h00, 8'h00, 24'd0});
        // PC 5: JMP PC=7 (flags=0x01, skips PC 6!)
        load_imem({8'h0C, 8'h00, 8'h00, 8'h00, 8'h01, 24'd7});
        // PC 6: VADD.F32 R14, R14, R10 (MUST BE SKIPPED!)
        load_imem({8'h06, 8'h0E, 8'h0E, 8'h0A, 8'h00, 24'd0});
        // PC 7: HALT
        load_imem({8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0});

        // Soft reset + start
        axi_write(12'h000, 32'h0000_000A); // soft_rst | cg_en
        axi_write(12'h000, 32'h0000_0009); // start | cg_en
        wait (soc_halted === 1'b1);
        @(negedge clk);

        axi_write(12'h020, 32'd11);
        axi_read(12'h024, rd_val);
        check_eq("SOC_CUNEI_V2_LOOP_ACCUM_4.0", rd_val, 32'h4080_0000);
        axi_write(12'h020, 32'd13);
        axi_read(12'h024, rd_val);
        check_eq("SOC_CUNEI_V2_VSUB_3.0", rd_val, 32'h4040_0000);
        axi_read(12'h024, rd_val);
        check_eq("SOC_CUNEI_V2_ACT_SILU_0.75", rd_val, 32'h3F40_0000);

        // 7. Phase 8 Test A: 32-Lane VTILE -> TE.QUANT.HAD.HS -> MMA.MXFP4
        // Soft reset clears vtile_valid / qtile_valid first
        axi_write(12'h000, 32'h0000_000A); // soft_rst | cg_en
        // Load 32 distinct FP32 lanes into VTILE tile 0 (S0): lane 0 = 40.0, lanes 1..31 = 1.0
        axi_write(12'h050, 32'd0); // VTILE_ADDR = {tile=0, lane=0}
        axi_write(12'h054, 32'h4220_0000); // lane 0 = 40.0
        for (vi = 1; vi < 32; vi = vi + 1) begin
            axi_write(12'h054, 32'h3F80_0000); // lanes 1..31 = 1.0
        end
        // Program: TE.QUANT.HAD.HS Q0, S0 (flags=0x30) -> MMA.MXFP4 T0, Q0, Q0, ZERO_ACC -> HALT
        axi_write(12'h010, 32'd0);
        load_imem({8'h05, 8'h80, 8'h40, 8'h00, 8'h30, 24'd32}); // TE.QUANT.HAD.HS Q0, S0
        load_imem({8'h03, 8'h60, 8'h80, 8'h80, 8'h02, 24'd0});  // MMA.MXFP4 T0, Q0, Q0, ZERO_ACC
        load_imem({8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0});  // HALT
        axi_write(12'h000, 32'h0000_0009); // start | cg_en
        wait (soc_halted === 1'b1);
        @(negedge clk);

        // Read QTILE word 0 via 0x058/0x05C and T0 via DMEM[64]
        axi_write(12'h058, 32'd0);
        axi_read(12'h05C, qt_w0);
        axi_write(12'h020, 32'd64);
        axi_read(12'h024, rd_val);
        if ((qt_w0 !== 32'd0) && (rd_val !== 32'd0) && (fp32_to_real(rd_val) > 1000.0)) begin
            $display("[PASS] SOC_VTILE32_HAD_MMA_T0: qtile0=0x%08h T0=%.2f (0x%08h)", qt_w0, fp32_to_real(rd_val), rd_val);
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("[FAIL] SOC_VTILE32_HAD_MMA_T0: qtile0=0x%08h T0=0x%08h", qt_w0, rd_val);
            fail_cnt = fail_cnt + 1;
        end

        // 8. Phase 8 Test B: Hardware SOFTMAX.ROW on 4 distinct logits [0, 1, 2, 3]
        axi_write(12'h000, 32'h0000_000A); // soft_rst | cg_en
        // Load logits into S0..S3 (DMEM 32..35)
        axi_write(12'h020, 32'd32);
        axi_write(12'h024, 32'h0000_0000); // 0.0
        axi_write(12'h024, 32'h3F80_0000); // 1.0
        axi_write(12'h024, 32'h4000_0000); // 2.0
        axi_write(12'h024, 32'h4040_0000); // 3.0
        // Program: SOFTMAX.ROW T0, S0, imm=0x40 (row_len=4, causal=0) -> HALT
        axi_write(12'h010, 32'd0);
        load_imem({8'h08, 8'h60, 8'h40, 8'h00, 8'h00, 24'h000040}); // SOFTMAX.ROW T0, S0, len=4
        load_imem({8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0});      // HALT
        axi_write(12'h000, 32'h0000_0009); // start | cg_en
        wait (soc_halted === 1'b1);
        @(negedge clk);

        // Read back probabilities T0..T3 (DMEM 64..67)
        axi_write(12'h020, 32'd64);
        axi_read(12'h024, sm_p0);
        axi_read(12'h024, sm_p1);
        axi_read(12'h024, sm_p2);
        axi_read(12'h024, sm_p3);
        rp0 = fp32_to_real(sm_p0);
        rp1 = fp32_to_real(sm_p1);
        rp2 = fp32_to_real(sm_p2);
        rp3 = fp32_to_real(sm_p3);
        rsum = rp0 + rp1 + rp2 + rp3;
        if ((rp0 > 0.0315 && rp0 < 0.0326) &&
            (rp1 > 0.0866 && rp1 < 0.0877) &&
            (rp2 > 0.2363 && rp2 < 0.2374) &&
            (rp3 > 0.6434 && rp3 < 0.6445) &&
            (rsum > 0.9999 && rsum < 1.0001)) begin
            $display("[PASS] SOC_HW_SOFTMAX_ROW_4: [%.6f, %.6f, %.6f, %.6f] sum=%.6f", rp0, rp1, rp2, rp3, rsum);
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("[FAIL] SOC_HW_SOFTMAX_ROW_4: [%.6f, %.6f, %.6f, %.6f] sum=%.6f", rp0, rp1, rp2, rp3, rsum);
            fail_cnt = fail_cnt + 1;
        end

        $display("=============================================");
        $display("tb_enki1_soc SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_enki1_soc FAILED");
        $finish;
    end
endmodule
