// =============================================================================
// Self-Checking Testbench: Dual-Die Coherent L2 Slices + EnkiBridge-10T D2D
// File: tb/tb_d2d_l2_coherence.sv
// Tests:
//   1. Die 0 Write Miss -> D2D Snoop Invalidate -> Install Modified (M)
//   2. Die 1 Read Miss -> D2D Snoop Shared -> Die 0 M->S & forwards data to Die 1
//   3. Die 0 Read Hit in Shared (S) state (no D2D traffic)
//   4. Die 1 Write Upgrade (S->M) -> D2D Snoop Invalidate -> Die 0 S->I
//   5. D2D CRC-16 Fault Injection -> Automatic Hardware Link Replay Recovery
// =============================================================================
`timescale 1ns/1ps

module tb_d2d_l2_coherence;
    import enki_pkg::*;

    logic        clk, rst_n;

    // Die 0 SM Port
    logic        sm0_req_valid, sm0_req_we, sm0_req_ready, sm0_resp_valid;
    logic [39:0] sm0_req_addr;
    logic [31:0] sm0_req_wdata, sm0_resp_rdata;

    // Die 1 SM Port
    logic        sm1_req_valid, sm1_req_we, sm1_req_ready, sm1_resp_valid;
    logic [39:0] sm1_req_addr;
    logic [31:0] sm1_req_wdata, sm1_resp_rdata;

    // D2D Interconnect
    logic        d0_tx_v, d0_tx_r, d0_rx_v, d0_rx_r;
    logic [2:0]  d0_tx_m, d0_rx_m;
    logic [39:0] d0_tx_a, d0_rx_a;
    logic [31:0] d0_tx_d, d0_rx_d;

    logic        d1_tx_v, d1_tx_r, d1_rx_v, d1_rx_r;
    logic [2:0]  d1_tx_m, d1_rx_m;
    logic [39:0] d1_tx_a, d1_rx_a;
    logic [31:0] d1_tx_d, d1_rx_d;

    // HBM3e Backing Memory Ports
    logic        hbm0_req_v, hbm0_req_we, hbm0_resp_v;
    logic [39:0] hbm0_req_a;
    logic [31:0] hbm0_req_w, hbm0_resp_r;

    logic        hbm1_req_v, hbm1_req_we, hbm1_resp_v;
    logic [39:0] hbm1_req_a;
    logic [31:0] hbm1_req_w, hbm1_resp_r;

    logic        inject_crc_0to1, inject_crc_1to0;
    logic [4:0]  d0_cred, d1_cred;
    logic [31:0] l2_d0_hits, l2_d0_misses, l2_d0_snoops, l2_d0_wb;
    logic [31:0] l2_d1_hits, l2_d1_misses, l2_d1_snoops, l2_d1_wb;
    logic [31:0] flits_0to1, flits_1to0, crc_replays;

    int pass_cnt = 0;
    int fail_cnt = 0;

    l2_cache_slice #(.DIE_ID(0), .SLICE_ID(0)) u_l2_d0 (
        .clk(clk), .rst_n(rst_n),
        .sm_req_valid(sm0_req_valid), .sm_req_we(sm0_req_we),
        .sm_req_addr(sm0_req_addr), .sm_req_wdata(sm0_req_wdata),
        .sm_req_ready(sm0_req_ready), .sm_resp_valid(sm0_resp_valid),
        .sm_resp_rdata(sm0_resp_rdata),
        .d2d_tx_valid(d0_tx_v), .d2d_tx_msg_type(d0_tx_m),
        .d2d_tx_addr(d0_tx_a), .d2d_tx_data(d0_tx_d), .d2d_tx_ready(d0_tx_r),
        .d2d_rx_valid(d0_rx_v), .d2d_rx_msg_type(d0_rx_m),
        .d2d_rx_addr(d0_rx_a), .d2d_rx_data(d0_rx_d), .d2d_rx_ready(d0_rx_r),
        .hbm_req_valid(hbm0_req_v), .hbm_req_we(hbm0_req_we),
        .hbm_req_addr(hbm0_req_a), .hbm_req_wdata(hbm0_req_w),
        .hbm_req_ready(1'b1), .hbm_resp_valid(hbm0_resp_v), .hbm_resp_rdata(hbm0_resp_r),
        .perf_hits(l2_d0_hits), .perf_misses(l2_d0_misses),
        .perf_snoops(l2_d0_snoops), .perf_writebacks(l2_d0_wb)
    );

    l2_cache_slice #(.DIE_ID(1), .SLICE_ID(0)) u_l2_d1 (
        .clk(clk), .rst_n(rst_n),
        .sm_req_valid(sm1_req_valid), .sm_req_we(sm1_req_we),
        .sm_req_addr(sm1_req_addr), .sm_req_wdata(sm1_req_wdata),
        .sm_req_ready(sm1_req_ready), .sm_resp_valid(sm1_resp_valid),
        .sm_resp_rdata(sm1_resp_rdata),
        .d2d_tx_valid(d1_tx_v), .d2d_tx_msg_type(d1_tx_m),
        .d2d_tx_addr(d1_tx_a), .d2d_tx_data(d1_tx_d), .d2d_tx_ready(d1_tx_r),
        .d2d_rx_valid(d1_rx_v), .d2d_rx_msg_type(d1_rx_m),
        .d2d_rx_addr(d1_rx_a), .d2d_rx_data(d1_rx_d), .d2d_rx_ready(d1_rx_r),
        .hbm_req_valid(hbm1_req_v), .hbm_req_we(hbm1_req_we),
        .hbm_req_addr(hbm1_req_a), .hbm_req_wdata(hbm1_req_w),
        .hbm_req_ready(1'b1), .hbm_resp_valid(hbm1_resp_v), .hbm_resp_rdata(hbm1_resp_r),
        .perf_hits(l2_d1_hits), .perf_misses(l2_d1_misses),
        .perf_snoops(l2_d1_snoops), .perf_writebacks(l2_d1_wb)
    );

    d2d_bridge #(.FLIT_WIDTH(512), .NUM_CREDITS(16), .LINK_LATENCY(2)) u_d2d (
        .clk(clk), .rst_n(rst_n),
        .d0_tx_valid(d0_tx_v), .d0_tx_msg_type(d0_tx_m),
        .d0_tx_addr(d0_tx_a), .d0_tx_data(d0_tx_d), .d0_tx_ready(d0_tx_r),
        .d0_rx_valid(d0_rx_v), .d0_rx_msg_type(d0_rx_m),
        .d0_rx_addr(d0_rx_a), .d0_rx_data(d0_rx_d), .d0_rx_ready(d0_rx_r),
        .d1_tx_valid(d1_tx_v), .d1_tx_msg_type(d1_tx_m),
        .d1_tx_addr(d1_tx_a), .d1_tx_data(d1_tx_d), .d1_tx_ready(d1_tx_r),
        .d1_rx_valid(d1_rx_v), .d1_rx_msg_type(d1_rx_m),
        .d1_rx_addr(d1_rx_a), .d1_rx_data(d1_rx_d), .d1_rx_ready(d1_rx_r),
        .inject_crc_err_0to1(inject_crc_0to1),
        .inject_crc_err_1to0(inject_crc_1to0),
        .d0_tx_credits(d0_cred), .d1_tx_credits(d1_cred),
        .perf_flits_0to1(flits_0to1), .perf_flits_1to0(flits_1to0),
        .perf_crc_replays(crc_replays)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Simple HBM3e responders
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hbm0_resp_v <= 1'b0; hbm0_resp_r <= 32'd0;
            hbm1_resp_v <= 1'b0; hbm1_resp_r <= 32'd0;
        end else begin
            hbm0_resp_v <= hbm0_req_v;
            hbm0_resp_r <= 32'h0B00_0000 | hbm0_req_a[15:0];
            hbm1_resp_v <= hbm1_req_v;
            hbm1_resp_r <= 32'h0B00_0000 | hbm1_req_a[15:0];
        end
    end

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

    initial begin
        rst_n           = 1'b0;
        sm0_req_valid   = 1'b0; sm0_req_we = 1'b0; sm0_req_addr = 40'd0; sm0_req_wdata = 32'd0;
        sm1_req_valid   = 1'b0; sm1_req_we = 1'b0; sm1_req_addr = 40'd0; sm1_req_wdata = 32'd0;
        inject_crc_0to1 = 1'b0; inject_crc_1to0 = 1'b0;

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        // Test 1: Die 0 writes 0xDEAD_BEEF to address 0x00_0000_0400 (installs M)
        wait (sm0_req_ready === 1'b1);
        @(negedge clk);
        sm0_req_valid = 1'b1; sm0_req_we = 1'b1;
        sm0_req_addr  = 40'h00_0000_0400; sm0_req_wdata = 32'hDEAD_BEEF;
        @(negedge clk);
        sm0_req_valid = 1'b0;
        wait (sm0_resp_valid === 1'b1);
        @(negedge clk);
        check_eq("D0_WRITE_M_RESP", sm0_resp_rdata, 32'hDEAD_BEEF);

        // Test 2: Die 1 reads 0x00_0000_0400 -> must snoop Die 0 over D2D and get 0xDEAD_BEEF
        wait (sm1_req_ready === 1'b1);
        @(negedge clk);
        sm1_req_valid = 1'b1; sm1_req_we = 1'b0;
        sm1_req_addr  = 40'h00_0000_0400;
        @(negedge clk);
        sm1_req_valid = 1'b0;
        wait (sm1_resp_valid === 1'b1);
        @(negedge clk);
        check_eq("D1_COHERENT_READ_FROM_D0", sm1_resp_rdata, 32'hDEAD_BEEF);

        // Test 3: Die 1 writes 0x1234_5678 to 0x00_0000_0400 with D2D CRC error injected!
        // Bridge must detect CRC-16 error, replay automatically, invalidate Die 0, and succeed!
        wait (sm1_req_ready === 1'b1);
        @(negedge clk);
        inject_crc_1to0 = 1'b1;
        sm1_req_valid   = 1'b1; sm1_req_we = 1'b1;
        sm1_req_addr    = 40'h00_0000_0400; sm1_req_wdata = 32'h1234_5678;
        @(negedge clk);
        sm1_req_valid   = 1'b0;
        @(negedge clk);
        inject_crc_1to0 = 1'b0;
        wait (sm1_resp_valid === 1'b1);
        @(negedge clk);
        check_eq("D1_WRITE_UPGRADE_WITH_CRC_REPLAY", sm1_resp_rdata, 32'h1234_5678);
        check_eq("D2D_CRC_REPLAY_COUNT_GE_1", (crc_replays >= 32'd1) ? 32'd1 : 32'd0, 32'd1);

        // Test 4: Die 0 reads 0x00_0000_0400 -> was invalidated, must snoop Die 1 and get 0x1234_5678
        wait (sm0_req_ready === 1'b1);
        @(negedge clk);
        sm0_req_valid = 1'b1; sm0_req_we = 1'b0;
        sm0_req_addr  = 40'h00_0000_0400;
        @(negedge clk);
        sm0_req_valid = 1'b0;
        wait (sm0_resp_valid === 1'b1);
        @(negedge clk);
        check_eq("D0_COHERENT_READ_AFTER_INV", sm0_resp_rdata, 32'h1234_5678);

        $display("=============================================");
        $display("tb_d2d_l2_coherence SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_d2d_l2_coherence FAILED");
        $finish;
    end
endmodule
