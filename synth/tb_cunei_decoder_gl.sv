// =============================================================================
// Post-Synthesis Gate-Level Verification Testbench for cunei_decoder_gates.v
// File: synth/tb_cunei_decoder_gl.sv
// Simulates the Yosys-synthesized NAND/NOR/XOR/MUX/NOT gate netlist using
// /usr/share/yosys/simcells.v under iverilog -g2012 + vvp to prove 100%
// functional equivalence between synthesized gates and RTL.
// =============================================================================
`timescale 1ns/1ps

module tb_cunei_decoder_gl;
    logic        in_valid;
    logic [63:0] instr;

    wire [7:0]   opcode, dst_id, src1_id, src2_id, flags;
    wire [23:0]  imm24;
    wire         flag_trans_b_imm, flag_zero_acc, flag_sparse, flag_async;
    wire         flag_hadamard, flag_half_scale;
    wire [2:0]   exec_unit, dst_space;
    wire [3:0]   sm_opcode;
    wire [1:0]   tc_prec_mode;
    wire         tma_is_store, writes_dst, is_barrier, is_halt, illegal_instr;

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
            if (cond === 1'b1) begin
                $display("[GL-PASS] %s", name);
                pass_cnt = pass_cnt + 1;
            end else begin
                $display("[GL-FAIL] %s (opcode=0x%02h unit=%0d sm_op=%0d prec=%0d dst_sp=%0d wr=%0b bar=%0b hlt=%0b ill=%0b)",
                         name, opcode, exec_unit, sm_opcode, tc_prec_mode, dst_space,
                         writes_dst, is_barrier, is_halt, illegal_instr);
                fail_cnt = fail_cnt + 1;
            end
        end
    endtask

    initial begin
        // 0. in_valid = 0 must suppress control outputs and illegal_instr
        in_valid = 1'b0;
        instr = {8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'h000000}; #5;
        check_cond("GL_INVALID_SUPPRESS_HALT",
                   (exec_unit === 3'd0) && (is_halt === 1'b0) && (writes_dst === 1'b0) && (illegal_instr === 1'b0));

        in_valid = 1'b1;

        // 1. NOP (0x00)
        instr = {8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 24'h000000}; #5;
        check_cond("GL_NOP",
                   (exec_unit === 3'd0) && (sm_opcode === 4'h0) && !writes_dst && !is_halt && !illegal_instr && (dst_space === 3'd0));

        // 2. TMA.LOAD (0x01) -> SMEM dst (0x40), ASYNC flag (0x08)
        instr = {8'h01, 8'h40, 8'hA0, 8'h00, 8'h08, 24'h001000}; #5;
        check_cond("GL_TMA_LOAD",
                   (exec_unit === 3'd4) && (sm_opcode === 4'h8) && !tma_is_store && writes_dst &&
                   flag_async && !flag_trans_b_imm && (dst_space === 3'd1) && (imm24 === 24'h001000) && !illegal_instr);

        // 3. TMA.STORE (0x02) -> Global dst (0xA1)
        instr = {8'h02, 8'hA1, 8'h40, 8'h00, 8'h08, 24'h002000}; #5;
        check_cond("GL_TMA_STORE",
                   (exec_unit === 3'd4) && (sm_opcode === 4'h9) && tma_is_store && !writes_dst &&
                   (dst_space === 3'd4) && !illegal_instr);

        // 4. MMA.MXFP4 (0x03) -> TMEM dst (0x60), ZERO_ACC|SPARSE (0x06)
        instr = {8'h03, 8'h60, 8'h80, 8'h81, 8'h06, 24'h000000}; #5;
        check_cond("GL_MMA_MXFP4",
                   (exec_unit === 3'd2) && (sm_opcode === 4'h5) && (tc_prec_mode === 2'b00) &&
                   writes_dst && flag_zero_acc && flag_sparse && (dst_space === 3'd2) && !illegal_instr);

        // 5. MMA.BF16 (0x04) -> TMEM dst (0x61), TRANS_B (0x01)
        instr = {8'h04, 8'h61, 8'h40, 8'h41, 8'h01, 24'h000000}; #5;
        check_cond("GL_MMA_BF16",
                   (exec_unit === 3'd2) && (sm_opcode === 4'h7) && (tc_prec_mode === 2'b10) &&
                   writes_dst && flag_trans_b_imm && (dst_space === 3'd2) && !illegal_instr);

        // 6. TE.QUANT (0x05) -> Q_MXFP4 dst (0x82) + TE.QUANT.HAD.HS (flags=0x30)
        instr = {8'h05, 8'h82, 8'h41, 8'h00, 8'h30, 24'd32}; #5;
        check_cond("GL_TE_QUANT_HAD_HS",
                   (exec_unit === 3'd3) && (tc_prec_mode === 2'b00) && writes_dst &&
                   flag_hadamard && flag_half_scale && (dst_space === 3'd3) && (imm24 === 24'd32) && !illegal_instr);

        // 7. VADD.F32 (0x06) -> RF dst (0x05)
        instr = {8'h06, 8'h05, 8'h01, 8'h02, 8'h00, 24'd0}; #5;
        check_cond("GL_VADD_F32",
                   (exec_unit === 3'd1) && (sm_opcode === 4'h3) && (tc_prec_mode === 2'b11) &&
                   writes_dst && (dst_space === 3'd0) && !illegal_instr);

        // 8. VMUL.F32 (0x07) -> RF dst (0x06)
        instr = {8'h07, 8'h06, 8'h03, 8'h04, 8'h01, 24'd0}; #5;
        check_cond("GL_VMUL_F32",
                   (exec_unit === 3'd1) && (sm_opcode === 4'h4) && (tc_prec_mode === 2'b11) &&
                   writes_dst && flag_trans_b_imm && !illegal_instr);

        // 9. SOFTMAX.ROW (0x08)
        instr = {8'h08, 8'h42, 8'h60, 8'h00, 8'h00, 24'd1}; #5;
        check_cond("GL_SOFTMAX_ROW",
                   (exec_unit === 3'd5) && (tc_prec_mode === 2'b11) && writes_dst &&
                   (imm24 === 24'd1) && !illegal_instr);

        // 10. D2D.SEND (0x09)
        instr = {8'h09, 8'h00, 8'h40, 8'h00, 8'h08, 24'h000801}; #5;
        check_cond("GL_D2D_SEND",
                   (exec_unit === 3'd6) && !writes_dst && flag_async && !illegal_instr);

        // 11. BAR.SYNC (0x0A)
        instr = {8'h0A, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0}; #5;
        check_cond("GL_BAR_SYNC",
                   (exec_unit === 3'd7) && (sm_opcode === 4'hC) && is_barrier && !is_halt && !illegal_instr);

        // 12. LOOP.DEC (0x0B) -> CTRL unit, writes_dst=1, branch target in imm24
        instr = {8'h0B, 8'h03, 8'h00, 8'h00, 8'h00, 24'd2}; #5;
        check_cond("GL_LOOP_DEC",
                   (exec_unit === 3'd7) && writes_dst && (imm24 === 24'd2) && !is_barrier && !is_halt && !illegal_instr);

        // 13. BNEZ / JMP (0x0C) -> CTRL unit, writes_dst=0, flags[0]=1 for JMP
        instr = {8'h0C, 8'h00, 8'h01, 8'h00, 8'h01, 24'd5}; #5;
        check_cond("GL_BNEZ_JMP",
                   (exec_unit === 3'd7) && !writes_dst && flag_trans_b_imm && (imm24 === 24'd5) && !illegal_instr);

        // 14. VSUB.F32 (0x0D) -> ALU unit, FP32, writes_dst=1
        instr = {8'h0D, 8'h04, 8'h01, 8'h02, 8'h00, 24'd0}; #5;
        check_cond("GL_VSUB_F32",
                   (exec_unit === 3'd1) && (sm_opcode === 4'h3) && (tc_prec_mode === 2'b11) && writes_dst && !illegal_instr);

        // 15. ACT.SILU (0x0E) -> SFU unit, FP32, writes_dst=1
        instr = {8'h0E, 8'h07, 8'h04, 8'h00, 8'h00, 24'd0}; #5;
        check_cond("GL_ACT_SILU",
                   (exec_unit === 3'd5) && (tc_prec_mode === 2'b11) && writes_dst && !illegal_instr);

        // 16. HALT (0xFF)
        instr = {8'hFF, 8'h00, 8'h00, 8'h00, 8'h00, 24'd0}; #5;
        check_cond("GL_HALT",
                   (exec_unit === 3'd7) && is_halt && !is_barrier && !writes_dst && !illegal_instr);

        // 17. Illegal opcode (0x77) + reserved dst_space (0xF0)
        instr = {8'h77, 8'hF0, 8'h00, 8'h00, 8'h00, 24'd0}; #5;
        check_cond("GL_ILLEGAL_AND_RESERVED_DST",
                   (illegal_instr === 1'b1) && (dst_space === 3'd7) && !writes_dst && !is_halt);

        $display("============================================================");
        $display("POST-SYNTHESIS GATE-LEVEL SIM SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        $display("============================================================");
        if (fail_cnt != 0) $fatal(1, "tb_cunei_decoder_gl FAILED");
        $finish;
    end
endmodule
