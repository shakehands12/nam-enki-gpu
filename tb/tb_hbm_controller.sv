// =============================================================================
// Self-Checking Testbench: Multi-Bank HBM3e/HBM4 Controller with SECDED ECC
// File: tb/tb_hbm_controller.sv
// Tests:
//   1. Row-buffer Miss (bank closed -> ACT -> CAS write)
//   2. Row-buffer Hit (same bank & row -> direct CAS read, clean data)
//   3. Row-buffer Conflict (same bank, different row -> PRE -> ACT -> CAS)
//   4. Hamming(39,32) SECDED Single-Bit Error (SBE) injection & correction
//   5. Hamming(39,32) SECDED Double-Bit Error (DBE) injection & detection
//   6. Periodic Auto-Refresh FSM trigger & counter increment
// =============================================================================
`timescale 1ns/1ps

module tb_hbm_controller;
    logic        clk, rst_n;
    logic        req_valid, req_we, req_ready;
    logic [23:0] req_addr;
    logic [31:0] req_wdata;
    logic        resp_valid;
    logic [31:0] resp_rdata;
    logic        ecc_sbe_corrected, ecc_dbe_detected;
    logic        inject_1b_err, inject_2b_err;
    logic [5:0]  inject_bit_pos;

    logic [31:0] perf_row_hits, perf_row_misses, perf_row_conflicts;
    logic [31:0] perf_refreshes, perf_sbe_cnt, perf_dbe_cnt;

    int pass_cnt = 0;
    int fail_cnt = 0;

    hbm_controller #(
        .NUM_BANKS    (16),
        .T_RCD        (3),
        .T_RP         (3),
        .T_CL         (2),
        .T_RFC        (6),
        .REF_INTERVAL (128)
    ) dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .req_valid          (req_valid),
        .req_we             (req_we),
        .req_addr           (req_addr),
        .req_wdata          (req_wdata),
        .req_ready          (req_ready),
        .resp_valid         (resp_valid),
        .resp_rdata         (resp_rdata),
        .ecc_sbe_corrected  (ecc_sbe_corrected),
        .ecc_dbe_detected   (ecc_dbe_detected),
        .inject_1b_err      (inject_1b_err),
        .inject_2b_err      (inject_2b_err),
        .inject_bit_pos     (inject_bit_pos),
        .perf_row_hits      (perf_row_hits),
        .perf_row_misses    (perf_row_misses),
        .perf_row_conflicts (perf_row_conflicts),
        .perf_refreshes     (perf_refreshes),
        .perf_sbe_cnt       (perf_sbe_cnt),
        .perf_dbe_cnt       (perf_dbe_cnt)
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

    initial begin
        rst_n          = 1'b0;
        req_valid      = 1'b0;
        req_we         = 1'b0;
        req_addr       = 24'd0;
        req_wdata      = 32'd0;
        inject_1b_err  = 1'b0;
        inject_2b_err  = 1'b0;
        inject_bit_pos = 6'd0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // Test 1: Write to Row 0x001, Bank 0x2, Col 0x04 -> Row Miss (bank closed)
        wait (req_ready === 1'b1);
        @(negedge clk);
        req_valid = 1'b1; req_we = 1'b1;
        req_addr  = {12'h001, 4'h2, 8'h04};
        req_wdata = 32'hA5A5_1234;
        @(negedge clk);
        req_valid = 1'b0;
        wait (resp_valid === 1'b1);
        @(negedge clk);
        check_cond("HBM_ROW_MISS_WRITE", perf_row_misses == 32'd1);

        // Test 2: Read same Row 0x001, Bank 0x2, Col 0x04 -> Row Hit, clean data
        wait (req_ready === 1'b1);
        @(negedge clk);
        req_valid = 1'b1; req_we = 1'b0;
        req_addr  = {12'h001, 4'h2, 8'h04};
        @(negedge clk);
        req_valid = 1'b0;
        wait (resp_valid === 1'b1);
        @(negedge clk);
        check_cond("HBM_ROW_HIT_READ_CLEAN", (perf_row_hits == 32'd1) && (resp_rdata === 32'hA5A5_1234));

        // Test 3: Read same address with 1-bit error injected -> SECDED corrects SBE!
        wait (req_ready === 1'b1);
        @(negedge clk);
        inject_1b_err  = 1'b1;
        inject_bit_pos = 6'd10;
        req_valid = 1'b1; req_we = 1'b0;
        req_addr  = {12'h001, 4'h2, 8'h04};
        @(negedge clk);
        req_valid = 1'b0;
        wait (resp_valid === 1'b1);
        @(negedge clk);
        check_cond("HBM_SECDED_SBE_CORRECTED", ecc_sbe_corrected && !ecc_dbe_detected && (resp_rdata === 32'hA5A5_1234));
        inject_1b_err = 1'b0;

        // Test 4: Read same address with 2-bit error injected -> SECDED detects DBE!
        wait (req_ready === 1'b1);
        @(negedge clk);
        inject_2b_err  = 1'b1;
        inject_bit_pos = 6'd12;
        req_valid = 1'b1; req_we = 1'b0;
        req_addr  = {12'h001, 4'h2, 8'h04};
        @(negedge clk);
        req_valid = 1'b0;
        wait (resp_valid === 1'b1);
        @(negedge clk);
        check_cond("HBM_SECDED_DBE_DETECTED", ecc_dbe_detected && (perf_dbe_cnt == 32'd1));
        inject_2b_err = 1'b0;

        // Test 5: Access different Row 0x002 on Bank 0x2 -> Row Conflict (PRE->ACT->CAS)
        wait (req_ready === 1'b1);
        @(negedge clk);
        req_valid = 1'b1; req_we = 1'b1;
        req_addr  = {12'h002, 4'h2, 8'h08};
        req_wdata = 32'hCAFE_BABE;
        @(negedge clk);
        req_valid = 1'b0;
        wait (resp_valid === 1'b1);
        @(negedge clk);
        check_cond("HBM_ROW_CONFLICT_PRE_ACT", perf_row_conflicts == 32'd1);

        // Test 6: Wait for periodic refresh interval -> verify auto-refresh executes
        repeat (135) @(posedge clk);
        check_cond("HBM_PERIODIC_REFRESH_TRIGGERED", perf_refreshes >= 32'd1);

        $display("=============================================");
        $display("tb_hbm_controller SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_hbm_controller FAILED");
        $finish;
    end
endmodule
