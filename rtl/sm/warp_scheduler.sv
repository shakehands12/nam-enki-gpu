// =============================================================================
// ENKI-1 (NAM) Streaming Multiprocessor - Multi-Warp Scheduler with Scoreboard
// File: rtl/sm/warp_scheduler.sv
//
// Architecture Alignment (specs/enki1_config.yaml):
//   - 4 Sub-partitions / Warp Schedulers per SM (64 warps/SM => 16 warps/sched)
//   - Dual-issue dispatch per scheduler (dispatch_units_per_scheduler = 2):
//       Slot 0: SIMT ALU / LDG / STG / BAR
//       Slot 1: 5th-Gen MX Tensor Core MMA / TMA Async Tile Copy
//   - Per-warp hardware scoreboard for RAW & WAW hazard avoidance
//   - Greedy-Then-Oldest (GTO) / Round-Robin warp arbitration
// =============================================================================
`timescale 1ns/1ps

module warp_scheduler #(
    parameter int NUM_WARPS   = 16,
    parameter int WARP_ID_W   = 4,
    parameter int NUM_REGS    = 32,
    parameter int REG_IDX_W   = 5
) (
    input  logic                   clk,
    input  logic                   rst_n,

    // Instruction Fetch / Enqueue Interface (one instruction slot per warp)
    input  logic                   fetch_valid,
    input  logic [WARP_ID_W-1:0]   fetch_warp_id,
    input  logic [3:0]             fetch_opcode,   // enki_pkg::opcode_e
    input  logic [REG_IDX_W-1:0]   fetch_rd,
    input  logic [REG_IDX_W-1:0]   fetch_rs1,
    input  logic [REG_IDX_W-1:0]   fetch_rs2,
    input  logic [15:0]            fetch_imm,
    output logic                   fetch_ready,

    // Execution Unit Backpressure
    input  logic                   alu_ready,
    input  logic                   tc_ready,
    input  logic                   tma_ready,
    input  logic                   ldst_ready,

    // Writeback / Completion Scoreboard Release
    input  logic                   wb0_valid,
    input  logic [WARP_ID_W-1:0]   wb0_warp_id,
    input  logic [REG_IDX_W-1:0]   wb0_rd,

    input  logic                   wb1_valid,
    input  logic [WARP_ID_W-1:0]   wb1_warp_id,
    input  logic [REG_IDX_W-1:0]   wb1_rd,

    input  logic                   tma_done,
    input  logic [WARP_ID_W-1:0]   tma_done_warp_id,
    input  logic                   bar_release_all,

    // Issue Slot 0 (SIMT ALU / LDST)
    output logic                   issue0_valid,
    output logic [WARP_ID_W-1:0]   issue0_warp_id,
    output logic [3:0]             issue0_opcode,
    output logic [REG_IDX_W-1:0]   issue0_rd,
    output logic [REG_IDX_W-1:0]   issue0_rs1,
    output logic [REG_IDX_W-1:0]   issue0_rs2,
    output logic [15:0]            issue0_imm,

    // Issue Slot 1 (Tensor Core / TMA)
    output logic                   issue1_valid,
    output logic [WARP_ID_W-1:0]   issue1_warp_id,
    output logic [3:0]             issue1_opcode,
    output logic [REG_IDX_W-1:0]   issue1_rd,
    output logic [REG_IDX_W-1:0]   issue1_rs1,
    output logic [REG_IDX_W-1:0]   issue1_rs2,
    output logic [15:0]            issue1_imm,

    // Telemetry
    output logic [31:0]            perf_issued_cnt,
    output logic [31:0]            perf_stall_hazard_cnt
);
    // Per-warp instruction buffer (1-deep ready instruction per warp)
    logic                 ibuf_valid  [0:NUM_WARPS-1];
    logic [3:0]           ibuf_opcode [0:NUM_WARPS-1];
    logic [REG_IDX_W-1:0] ibuf_rd     [0:NUM_WARPS-1];
    logic [REG_IDX_W-1:0] ibuf_rs1    [0:NUM_WARPS-1];
    logic [REG_IDX_W-1:0] ibuf_rs2    [0:NUM_WARPS-1];
    logic [15:0]          ibuf_imm    [0:NUM_WARPS-1];

    // Per-warp hardware scoreboard: 1 bit per architectural register
    logic [NUM_REGS-1:0]  sb_busy     [0:NUM_WARPS-1];
    logic [NUM_WARPS-1:0] warp_bar_wait;
    logic [NUM_WARPS-1:0] warp_tma_wait;

    // GTO / Round-Robin pointer
    logic [WARP_ID_W-1:0] rr_ptr;

    assign fetch_ready = !ibuf_valid[fetch_warp_id];

    // Helper classification functions
    function automatic logic is_slot1_op(input logic [3:0] op);
        begin
            is_slot1_op = (op == enki_pkg::OP_MMA_MXFP4) || (op == enki_pkg::OP_MMA_MXFP8) ||
                          (op == enki_pkg::OP_MMA_BF16)  || (op == enki_pkg::OP_TMA_LOAD)  ||
                          (op == enki_pkg::OP_TMA_STORE);
        end
    endfunction

    function automatic logic writes_rd(input logic [3:0] op);
        begin
            writes_rd = (op == enki_pkg::OP_IADD) || (op == enki_pkg::OP_IMUL) ||
                        (op == enki_pkg::OP_FADD) || (op == enki_pkg::OP_FMUL) ||
                        (op == enki_pkg::OP_MMA_MXFP4) || (op == enki_pkg::OP_MMA_MXFP8) ||
                        (op == enki_pkg::OP_MMA_BF16)  || (op == enki_pkg::OP_LDG);
        end
    endfunction

    // Combinational eligibility evaluation per warp (continuous assign per warp for iverilog 12.0)
    logic [NUM_WARPS-1:0] warp_hazard;
    logic [NUM_WARPS-1:0] warp_elig_s0;
    logic [NUM_WARPS-1:0] warp_elig_s1;

    genvar gw;
    generate
        for (gw = 0; gw < NUM_WARPS; gw = gw + 1) begin : gen_warp_elig
            wire raw_haz_w = sb_busy[gw][ibuf_rs1[gw]] || sb_busy[gw][ibuf_rs2[gw]];
            wire waw_haz_w = writes_rd(ibuf_opcode[gw]) && sb_busy[gw][ibuf_rd[gw]];
            wire is_s1_w   = is_slot1_op(ibuf_opcode[gw]);
            wire unit_s1_w = (ibuf_opcode[gw] == enki_pkg::OP_TMA_LOAD || ibuf_opcode[gw] == enki_pkg::OP_TMA_STORE)
                             ? (tma_ready && !warp_tma_wait[gw]) : tc_ready;
            wire unit_s0_w = (ibuf_opcode[gw] == enki_pkg::OP_LDG || ibuf_opcode[gw] == enki_pkg::OP_STG)
                             ? ldst_ready : alu_ready;

            assign warp_hazard[gw]  = ibuf_valid[gw] && (raw_haz_w || waw_haz_w);
            assign warp_elig_s0[gw] = !is_s1_w && ibuf_valid[gw] && !warp_bar_wait[gw] &&
                                      !raw_haz_w && !waw_haz_w && unit_s0_w;
            assign warp_elig_s1[gw] = is_s1_w && ibuf_valid[gw] && !warp_bar_wait[gw] &&
                                      !raw_haz_w && !waw_haz_w && unit_s1_w;
        end
    endgenerate

    integer w;

    // Arbitration: Select Slot 0 winner and Slot 1 winner independently (dual-issue)
    logic                 sel0_valid, sel1_valid;
    logic [WARP_ID_W-1:0] sel0_warp,  sel1_warp;
    logic [WARP_ID_W-1:0] arb_idx;

    always_comb begin
        sel0_valid = 1'b0;
        sel0_warp  = rr_ptr;
        sel1_valid = 1'b0;
        sel1_warp  = rr_ptr;
        arb_idx    = rr_ptr;

        for (int k = 0; k < NUM_WARPS; k = k + 1) begin
            arb_idx = rr_ptr + k[WARP_ID_W-1:0];
            if (!sel0_valid && warp_elig_s0[arb_idx]) begin
                sel0_valid = 1'b1;
                sel0_warp  = arb_idx;
            end
            if (!sel1_valid && warp_elig_s1[arb_idx]) begin
                sel1_valid = 1'b1;
                sel1_warp  = arb_idx;
            end
        end
    end

    // Sequential state update: Scoreboard, Instruction Buffer, Issue Registers
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_ptr                <= '0;
            warp_bar_wait         <= '0;
            warp_tma_wait         <= '0;
            issue0_valid          <= 1'b0;
            issue0_warp_id        <= '0;
            issue0_opcode         <= enki_pkg::OP_NOP;
            issue0_rd             <= '0;
            issue0_rs1            <= '0;
            issue0_rs2            <= '0;
            issue0_imm            <= 16'd0;
            issue1_valid          <= 1'b0;
            issue1_warp_id        <= '0;
            issue1_opcode         <= enki_pkg::OP_NOP;
            issue1_rd             <= '0;
            issue1_rs1            <= '0;
            issue1_rs2            <= '0;
            issue1_imm            <= 16'd0;
            perf_issued_cnt       <= 32'd0;
            perf_stall_hazard_cnt <= 32'd0;
            for (w = 0; w < NUM_WARPS; w = w + 1) begin
                ibuf_valid[w]  <= 1'b0;
                ibuf_opcode[w] <= enki_pkg::OP_NOP;
                ibuf_rd[w]     <= '0;
                ibuf_rs1[w]    <= '0;
                ibuf_rs2[w]    <= '0;
                ibuf_imm[w]    <= 16'd0;
                sb_busy[w]     <= '0;
            end
        end else begin
            // 1. Release scoreboard bits on writeback completions
            if (wb0_valid && wb0_rd != '0)
                sb_busy[wb0_warp_id][wb0_rd] <= 1'b0;
            if (wb1_valid && wb1_rd != '0)
                sb_busy[wb1_warp_id][wb1_rd] <= 1'b0;
            if (tma_done)
                warp_tma_wait[tma_done_warp_id] <= 1'b0;
            if (bar_release_all)
                warp_bar_wait <= '0;

            // 2. Accept newly fetched instruction
            if (fetch_valid && !ibuf_valid[fetch_warp_id]) begin
                ibuf_valid[fetch_warp_id]  <= 1'b1;
                ibuf_opcode[fetch_warp_id] <= fetch_opcode;
                ibuf_rd[fetch_warp_id]     <= fetch_rd;
                ibuf_rs1[fetch_warp_id]    <= fetch_rs1;
                ibuf_rs2[fetch_warp_id]    <= fetch_rs2;
                ibuf_imm[fetch_warp_id]    <= fetch_imm;
            end

            // 3. Issue Slot 0 (SIMT ALU / LDST / BAR)
            issue0_valid <= sel0_valid;
            if (sel0_valid) begin
                issue0_warp_id <= sel0_warp;
                issue0_opcode  <= ibuf_opcode[sel0_warp];
                issue0_rd      <= ibuf_rd[sel0_warp];
                issue0_rs1     <= ibuf_rs1[sel0_warp];
                issue0_rs2     <= ibuf_rs2[sel0_warp];
                issue0_imm     <= ibuf_imm[sel0_warp];
                ibuf_valid[sel0_warp] <= 1'b0;

                if (ibuf_opcode[sel0_warp] == enki_pkg::OP_BAR) begin
                    warp_bar_wait[sel0_warp] <= 1'b1;
                end else if (writes_rd(ibuf_opcode[sel0_warp]) && ibuf_rd[sel0_warp] != '0) begin
                    sb_busy[sel0_warp][ibuf_rd[sel0_warp]] <= 1'b1;
                end
            end

            // 4. Issue Slot 1 (Tensor Core / TMA)
            issue1_valid <= sel1_valid;
            if (sel1_valid) begin
                issue1_warp_id <= sel1_warp;
                issue1_opcode  <= ibuf_opcode[sel1_warp];
                issue1_rd      <= ibuf_rd[sel1_warp];
                issue1_rs1     <= ibuf_rs1[sel1_warp];
                issue1_rs2     <= ibuf_rs2[sel1_warp];
                issue1_imm     <= ibuf_imm[sel1_warp];
                ibuf_valid[sel1_warp] <= 1'b0;

                if (ibuf_opcode[sel1_warp] == enki_pkg::OP_TMA_LOAD || ibuf_opcode[sel1_warp] == enki_pkg::OP_TMA_STORE) begin
                    warp_tma_wait[sel1_warp] <= 1'b1;
                end else if (writes_rd(ibuf_opcode[sel1_warp]) && ibuf_rd[sel1_warp] != '0) begin
                    sb_busy[sel1_warp][ibuf_rd[sel1_warp]] <= 1'b1;
                end
            end

            // 5. Advance Round-Robin / GTO pointer & telemetry counters
            if (sel0_valid || sel1_valid) begin
                rr_ptr <= rr_ptr + 1'b1;
                perf_issued_cnt <= perf_issued_cnt + {31'd0, sel0_valid} + {31'd0, sel1_valid};
            end else if (|warp_hazard) begin
                perf_stall_hazard_cnt <= perf_stall_hazard_cnt + 32'd1;
            end
        end
    end

endmodule
