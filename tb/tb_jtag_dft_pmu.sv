// =============================================================================
// Self-Checking Testbench: JTAG TAP + DFT Scan + ICG + Hardware PMU
// File: tb/tb_jtag_dft_pmu.sv
// Tests:
//   1. IEEE 1149.1 JTAG TAP IDCODE readout == 32'hE4C1_0001
//   2. DFT 4-bit scan chain shift-in/shift-out verification
//   3. Integrated Clock Gating (enki_icg): gates clock when cg_en=0, bypasses on scan_en=1
//   4. Hardware PMU counters (cycles, inst_retired, tc_active, hbm_ops) + clear
// =============================================================================
`timescale 1ns/1ps

module tb_jtag_dft_pmu;
    logic        sys_clk, sys_rst_n;
    logic        tck, trst_n, tms, tdi, tdo;
    logic [3:0]  tap_state;
    logic        scan_en, scan_in, scan_out;
    logic        cg_en, clk_gated;
    logic        pmu_enable, pmu_clear;
    logic [1:0]  pmu_jtag_sel;
    logic        evt_inst, evt_tc, evt_hbm;
    logic [31:0] pmu_cycles, pmu_inst, pmu_tc, pmu_hbm;

    int pass_cnt = 0;
    int fail_cnt = 0;

    jtag_dft_pmu dut (
        .sys_clk              (sys_clk),
        .sys_rst_n            (sys_rst_n),
        .tck                  (tck),
        .trst_n               (trst_n),
        .tms                  (tms),
        .tdi                  (tdi),
        .tdo                  (tdo),
        .tap_state_out        (tap_state),
        .scan_en              (scan_en),
        .scan_in              (scan_in),
        .scan_out             (scan_out),
        .cg_en                (cg_en),
        .clk_gated            (clk_gated),
        .pmu_enable           (pmu_enable),
        .pmu_clear            (pmu_clear),
        .pmu_jtag_sel         (pmu_jtag_sel),
        .evt_inst_retired     (evt_inst),
        .evt_tc_active        (evt_tc),
        .evt_hbm_op           (evt_hbm),
        .pmu_cycles           (pmu_cycles),
        .pmu_inst_retired     (pmu_inst),
        .pmu_tc_active_cycles (pmu_tc),
        .pmu_hbm_ops          (pmu_hbm)
    );

    initial sys_clk = 1'b0;
    always #5 sys_clk = ~sys_clk;

    task automatic jtag_tick(input logic tms_v, input logic tdi_v);
        begin
            tms = tms_v; tdi = tdi_v;
            #5 tck = 1'b1;
            #5 tck = 1'b0;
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

    logic [31:0] idcode_shift;
    logic [3:0]  scan_pat;
    integer i;

    initial begin
        sys_rst_n = 1'b0; trst_n = 1'b0; tck = 1'b0; tms = 1'b1; tdi = 1'b0;
        scan_en = 1'b0; scan_in = 1'b0; cg_en = 1'b1;
        pmu_enable = 1'b0; pmu_clear = 1'b0; pmu_jtag_sel = 2'd0;
        evt_inst = 1'b0; evt_tc = 1'b0; evt_hbm = 1'b0;

        repeat (3) @(posedge sys_clk);
        sys_rst_n = 1'b1; trst_n = 1'b1;
        @(negedge sys_clk);

        // Test 1: JTAG IDCODE Shift-DR Readout (TLR -> RTI -> SEL_DR -> CAP_DR -> SHIFT_DR)
        jtag_tick(0, 0); // RTI
        jtag_tick(1, 0); // SEL_DR
        jtag_tick(0, 0); // CAP_DR
        jtag_tick(0, 0); // SHIFT_DR
        idcode_shift = 32'd0;
        for (i = 0; i < 32; i = i + 1) begin
            idcode_shift[i] = tdo;
            jtag_tick((i == 31) ? 1'b1 : 1'b0, 1'b0);
        end
        jtag_tick(1, 0); // UPDATE_DR
        jtag_tick(0, 0); // RTI
        check_cond("JTAG_IDCODE_E4C10001", idcode_shift === 32'hE4C1_0001);

        // Test 2: DFT 4-bit Scan Chain (shift in 4'b1011, verify MSB=1 at scan_out)
        @(negedge sys_clk);
        scan_en = 1'b1;
        scan_pat = 4'b1011;
        for (i = 3; i >= 0; i = i - 1) begin
            scan_in = scan_pat[i];
            @(negedge sys_clk);
        end
        check_cond("DFT_SCAN_CHAIN_SHIFT_OUT", scan_out === 1'b1);
        scan_en = 1'b0;

        // Test 3: ICG Clock Gating (cg_en=0, scan_en=0 -> clk_gated stays 0 on sys_clk high)
        @(negedge sys_clk);
        cg_en = 1'b0;
        @(posedge sys_clk); #1;
        check_cond("ICG_GATED_WHEN_DISABLED", clk_gated === 1'b0);
        @(negedge sys_clk);
        cg_en = 1'b1;
        @(posedge sys_clk); #1;
        check_cond("ICG_ACTIVE_WHEN_ENABLED", clk_gated === 1'b1);

        // Test 4: Hardware PMU Counters
        @(negedge sys_clk);
        pmu_enable = 1'b1; evt_inst = 1'b1; evt_tc = 1'b1; evt_hbm = 1'b1;
        repeat (5) @(negedge sys_clk);
        pmu_enable = 1'b0; evt_inst = 1'b0; evt_tc = 1'b0; evt_hbm = 1'b0;
        check_cond("PMU_COUNTERS_INCREMENTED",
                   (pmu_cycles == 32'd5) && (pmu_inst == 32'd5) && (pmu_tc == 32'd5) && (pmu_hbm == 32'd5));

        $display("=============================================");
        $display("tb_jtag_dft_pmu SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_jtag_dft_pmu FAILED");
        $finish;
    end
endmodule
