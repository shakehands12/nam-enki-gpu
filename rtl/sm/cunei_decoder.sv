// =============================================================================
// ENKI-1/ENKI-2 (NAM) 64-bit CUNEI Instruction Decoder
// File: rtl/sm/cunei_decoder.sv
//
// Matches CUNEI 64-bit fixed encoding (isa/cunei_isa.md & isa/assembler.py):
//   [63:56] opcode (8b)
//   [55:48] dst    (8b)
//   [47:40] src1   (8b)
//   [39:32] src2   (8b)
//   [31:24] flags  (8b): [0]=TRANS_B/IMM, [1]=ZERO_ACC, [2]=SPARSE, [3]=ASYNC
//   [23:0]  imm24  (24b)
// =============================================================================
`timescale 1ns/1ps

module cunei_decoder (
    input  logic        in_valid,
    input  logic [63:0] instr,

    // Decoded raw fields
    output logic [7:0]  opcode,
    output logic [7:0]  dst_id,
    output logic [7:0]  src1_id,
    output logic [7:0]  src2_id,
    output logic [7:0]  flags,
    output logic [23:0] imm24,

    // Decoded flag bits
    output logic        flag_trans_b_imm,
    output logic        flag_zero_acc,
    output logic        flag_sparse,
    output logic        flag_async,
    output logic        flag_hadamard,
    output logic        flag_half_scale,

    // Decoded SM execution control signals
    output logic [2:0]  exec_unit,      // 0:NONE,1:ALU,2:TC,3:TE_QUANT,4:TMA,5:SFU,6:D2D,7:CTRL
    output logic [3:0]  sm_opcode,      // enki_pkg::opcode_e mapping
    output logic [1:0]  tc_prec_mode,   // enki_pkg::prec_mode_e
    output logic [2:0]  dst_space,      // 0:RF,1:SMEM,2:TMEM,3:Q_MXFP4,4:GLOBAL,7:INVALID
    output logic        tma_is_store,
    output logic        writes_dst,
    output logic        is_barrier,
    output logic        is_halt,
    output logic        illegal_instr
);
    // CUNEI v2.0 8-bit Opcodes (16 opcodes, aligned 100% with isa/assembler.py)
    localparam logic [7:0] CUNEI_NOP         = 8'h00;
    localparam logic [7:0] CUNEI_TMA_LOAD    = 8'h01;
    localparam logic [7:0] CUNEI_TMA_STORE   = 8'h02;
    localparam logic [7:0] CUNEI_MMA_MXFP4   = 8'h03;
    localparam logic [7:0] CUNEI_MMA_BF16    = 8'h04;
    localparam logic [7:0] CUNEI_TE_QUANT    = 8'h05;
    localparam logic [7:0] CUNEI_VADD_F32    = 8'h06;
    localparam logic [7:0] CUNEI_VMUL_F32    = 8'h07;
    localparam logic [7:0] CUNEI_SOFTMAX_ROW = 8'h08;
    localparam logic [7:0] CUNEI_D2D_SEND    = 8'h09;
    localparam logic [7:0] CUNEI_BAR_SYNC    = 8'h0A;
    localparam logic [7:0] CUNEI_LOOP_DEC    = 8'h0B;
    localparam logic [7:0] CUNEI_BNEZ        = 8'h0C;
    localparam logic [7:0] CUNEI_VSUB_F32    = 8'h0D;
    localparam logic [7:0] CUNEI_ACT_SILU    = 8'h0E;
    localparam logic [7:0] CUNEI_HALT        = 8'hFF;

    // Execution Unit Target Codes
    localparam logic [2:0] UNIT_NONE        = 3'd0;
    localparam logic [2:0] UNIT_ALU         = 3'd1;
    localparam logic [2:0] UNIT_TC          = 3'd2;
    localparam logic [2:0] UNIT_TE_QUANT    = 3'd3;
    localparam logic [2:0] UNIT_TMA         = 3'd4;
    localparam logic [2:0] UNIT_SFU         = 3'd5;
    localparam logic [2:0] UNIT_D2D         = 3'd6;
    localparam logic [2:0] UNIT_CTRL        = 3'd7;

    // Unpack 64-bit instruction fields
    assign opcode           = instr[63:56];
    assign dst_id           = instr[55:48];
    assign src1_id          = instr[47:40];
    assign src2_id          = instr[39:32];
    assign flags            = instr[31:24];
    assign imm24            = instr[23:0];

    assign flag_trans_b_imm = flags[0];
    assign flag_zero_acc    = flags[1];
    assign flag_sparse      = flags[2];
    assign flag_async       = flags[3];
    assign flag_hadamard    = flags[4];
    assign flag_half_scale  = flags[5];

    // Classify dst_id register/tile namespace
    always_comb begin
        if (dst_id <= 8'h3F)      dst_space = 3'd0; // R0..R63 (SIMT RF)
        else if (dst_id <= 8'h5F) dst_space = 3'd1; // S0..S31 (SMEM)
        else if (dst_id <= 8'h7F) dst_space = 3'd2; // T0..T31 (TMEM)
        else if (dst_id <= 8'h9F) dst_space = 3'd3; // Q0..Q31 (MXFP4 tile)
        else if (dst_id <= 8'hBF) dst_space = 3'd4; // G0..G31 (HBM Global desc)
        else                      dst_space = 3'd7; // Reserved/Invalid
    end

    // Main Opcode Decode
    always_comb begin
        exec_unit     = UNIT_NONE;
        sm_opcode     = enki_pkg::OP_NOP;
        tc_prec_mode  = enki_pkg::PREC_MXFP4;
        tma_is_store  = 1'b0;
        writes_dst    = 1'b0;
        is_barrier    = 1'b0;
        is_halt       = 1'b0;
        illegal_instr = 1'b0;

        if (in_valid) begin
            case (opcode)
                CUNEI_NOP: begin
                    exec_unit  = UNIT_NONE;
                    sm_opcode  = enki_pkg::OP_NOP;
                end
                CUNEI_TMA_LOAD: begin
                    exec_unit    = UNIT_TMA;
                    sm_opcode    = enki_pkg::OP_TMA_LOAD;
                    tma_is_store = 1'b0;
                    writes_dst   = 1'b1;
                end
                CUNEI_TMA_STORE: begin
                    exec_unit    = UNIT_TMA;
                    sm_opcode    = enki_pkg::OP_TMA_STORE;
                    tma_is_store = 1'b1;
                    writes_dst   = 1'b0;
                end
                CUNEI_MMA_MXFP4: begin
                    exec_unit    = UNIT_TC;
                    sm_opcode    = enki_pkg::OP_MMA_MXFP4;
                    tc_prec_mode = enki_pkg::PREC_MXFP4;
                    writes_dst   = 1'b1;
                end
                CUNEI_MMA_BF16: begin
                    exec_unit    = UNIT_TC;
                    sm_opcode    = enki_pkg::OP_MMA_BF16;
                    tc_prec_mode = enki_pkg::PREC_BF16;
                    writes_dst   = 1'b1;
                end
                CUNEI_TE_QUANT: begin
                    exec_unit    = UNIT_TE_QUANT;
                    sm_opcode    = enki_pkg::OP_NOP;
                    tc_prec_mode = enki_pkg::PREC_MXFP4;
                    writes_dst   = 1'b1;
                end
                CUNEI_VADD_F32: begin
                    exec_unit    = UNIT_ALU;
                    sm_opcode    = enki_pkg::OP_FADD;
                    tc_prec_mode = enki_pkg::PREC_FP32;
                    writes_dst   = 1'b1;
                end
                CUNEI_VMUL_F32: begin
                    exec_unit    = UNIT_ALU;
                    sm_opcode    = enki_pkg::OP_FMUL;
                    tc_prec_mode = enki_pkg::PREC_FP32;
                    writes_dst   = 1'b1;
                end
                CUNEI_SOFTMAX_ROW: begin
                    exec_unit    = UNIT_SFU;
                    sm_opcode    = enki_pkg::OP_NOP;
                    tc_prec_mode = enki_pkg::PREC_FP32;
                    writes_dst   = 1'b1;
                end
                CUNEI_D2D_SEND: begin
                    exec_unit    = UNIT_D2D;
                    sm_opcode    = enki_pkg::OP_NOP;
                    writes_dst   = 1'b0;
                end
                CUNEI_BAR_SYNC: begin
                    exec_unit    = UNIT_CTRL;
                    sm_opcode    = enki_pkg::OP_BAR;
                    is_barrier   = 1'b1;
                end
                CUNEI_LOOP_DEC: begin
                    exec_unit    = UNIT_CTRL;
                    sm_opcode    = enki_pkg::OP_NOP;
                    writes_dst   = 1'b1;
                end
                CUNEI_BNEZ: begin
                    exec_unit    = UNIT_CTRL;
                    sm_opcode    = enki_pkg::OP_NOP;
                    writes_dst   = 1'b0;
                end
                CUNEI_VSUB_F32: begin
                    exec_unit    = UNIT_ALU;
                    sm_opcode    = enki_pkg::OP_FADD;
                    tc_prec_mode = enki_pkg::PREC_FP32;
                    writes_dst   = 1'b1;
                end
                CUNEI_ACT_SILU: begin
                    exec_unit    = UNIT_SFU;
                    sm_opcode    = enki_pkg::OP_NOP;
                    tc_prec_mode = enki_pkg::PREC_FP32;
                    writes_dst   = 1'b1;
                end
                CUNEI_HALT: begin
                    exec_unit    = UNIT_CTRL;
                    sm_opcode    = enki_pkg::OP_NOP;
                    is_halt      = 1'b1;
                end
                default: begin
                    illegal_instr = 1'b1;
                end
            endcase
        end
    end

endmodule
