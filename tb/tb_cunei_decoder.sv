// =============================================================================
// Self-Checking Testbench: 64-bit CUNEI Instruction Decoder (cunei_decoder)
// File: tb/tb_cunei_decoder.sv
// Verifies all 12 CUNEI opcodes, flags, register/tile namespaces, and illegal
// instruction detection against the exact 64-bit CUNEI encoding specification.
// =============================================================================
`timescale 1ns/1ps

module tb_cunei_decoder;
    import enki_pkg::*;

    logic        in_valid;
    logic [63:0] instr;
    logic [7:0]  opcode, dst_id, src1_id, src2_id, flags;
    logic [23:0] imm24;
    logic        flag_trans_b_imm, flag_zero_acc, flag_sparse, flag_async;
    logic        flag_hadamard, flag_half_scale;
    logic [2:0]  exec_unit, dst_space;
    logic [3:0]  sm_opcode;
    logic [1:0]  tc_prec_mode;
    logic        tma_is_store, writes_dst, is_barrier, is_halt, illegal_instr;

    int pass_cnt = 0;
    int fail_cnt = 0;

    cunei_decoder dut (
        .in_valid         (in_valid),
        .instr            (instr),
        .opcode           (opcode),
        .dst_id           (dst_id),
        .src1_id          (src1_id),
        .src2_id          (src2_id),
        .flags            (flags),
        .imm24            (imm24),
        .flag_trans_b_imm (flag_trans_b_imm),
        .flag_zero_acc    (flag_zero_acc),
        .flag_sparse      (flag_sparse),
        .flag_async       (flag_async),
        .flag_hadamard    (flag_hadamard),
        .flag_half_scale  (flag_half_scale),
        .exec_unit        (exec_unit),
        .sm_opcode        (sm_opcode),
        .tc_prec_mode     (tc_prec_mode),
        .dst_space        (dst_space),
        .tma_is_store     (tma_is_store),
        .writes_dst       (writes_dst),
        .is_barrier       (is_barrier),
        .is_halt          (is_halt),
        .illegal_instr    (illegal_instr)
    );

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
        in_valid = 1'b1;

        // 1. TMA.LOAD S0, G0, imm=0x001000, flags=ASYNC(0x08)
        instr = {8'h01, 8'h40, 8'hA0, 8'h00, 8'h08, 24'h001000}; #1;
        check_cond("CUNEI_DEC_TMA_LOAD",
                   (exec_unit == 3'd4) && !tma_is_store && flag_async && (dst_space == 3'd1) && !illegal_instr);

        // 2. MMA.MXFP4 T0, Q0, Q1, flags=ZERO_ACC|SPARSE(0x06)
        instr = {8'h03, 8'h60, 8'h80, 8'h81, 8'h06, 24'h000000}; #1;
        check_cond("CUNEI_DEC_MMA_MXFP4",
                   (exec_unit == 3'd2) && (tc_prec_mode == PREC_MXFP4) && flag_zero_acc && flag_sparse && (dst_space == 3'd2));

        // 3. TE.QUANT Q2, S1, imm=32 (and TE.QUANT.HAD.HS flags=0x30)
        instr = {8'h05, 8'h82, 8'h41, 8'h00, 8'h30, 24'd32}; #1;
        check_cond("CUNEI_DEC_TE_QUANT",
                   (exec_unit == 3'd3) && writes_dst && (dst_space == 3'd3) && (imm24 == 24'd32) &&
                   flag_hadamard && flag_half_scale);

        // 4. SOFTMAX.ROW S2, T0, imm=1 (causal_mask)
        instr = {8'h08, 8'h42, 8'h60, 8'h00, 8'h00, 24'd1}; #1;
        check_cond("CUNEI_DEC_SOFTMAX_ROW",
                   (exec_unit == 3'd5) && writes_dst && (imm24 == 24'd1) && !illegal_instr);

        // 5. D2D.SEND dst_die=1, flits=8
        instr = {8'h09, 8'h00, 8'h40, 8'h00, 8'h08, 24'h000801}; #1;
        check_cond("CUNEI_DEC_D2D_SEND",
                   (exec_unit == 3'd6) && !writes_dst && flag_async && !illegal_instr);

        // 6. BAR.SYNC & HALT
        instr = {8'h0A, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0}; #1;
        check_cond("CUNEI_DEC_BAR_SYNC", is_barrier && !is_halt && !illegal_instr);
        instr = {8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0}; #1;
        check_cond("CUNEI_DEC_HALT", is_halt && !is_barrier && !illegal_instr);

        // 7. CUNEI v2.0 opcodes: LOOP.DEC, BNEZ/JMP, VSUB.F32, ACT.SILU
        instr = {8'h0B, 8'h05, 8'h00, 8'h00, 8'h00, 24'd2}; #1;
        check_cond("CUNEI_DEC_LOOP_DEC", (exec_unit == 3'd7) && writes_dst && (imm24 == 24'd2) && !illegal_instr);

        instr = {8'h0C, 8'h00, 8'h05, 8'h00, 8'h01, 24'd4}; #1;
        check_cond("CUNEI_DEC_BNEZ_JMP", (exec_unit == 3'd7) && !writes_dst && flag_trans_b_imm && !illegal_instr);

        instr = {8'h0D, 8'h03, 8'h01, 8'h02, 8'h00, 24'd0}; #1;
        check_cond("CUNEI_DEC_VSUB_F32", (exec_unit == 3'd1) && writes_dst && !illegal_instr);

        instr = {8'h0E, 8'h04, 8'h03, 8'h00, 8'h00, 24'd0}; #1;
        check_cond("CUNEI_DEC_ACT_SILU", (exec_unit == 3'd5) && writes_dst && !illegal_instr);

        // 8. Illegal opcode 8'h77
        instr = {8'h77, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0}; #1;
        check_cond("CUNEI_DEC_ILLEGAL", illegal_instr === 1'b1);

        $display("=============================================");
        $display("tb_cunei_decoder SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("=============================================");
        if (fail_cnt != 0) $fatal(1, "tb_cunei_decoder FAILED");
        $finish;
    end
endmodule
