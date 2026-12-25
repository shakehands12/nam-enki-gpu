// =============================================================================
// ENKI-1 (NAM) Streaming Multiprocessor (SM) Datapath & TMA Controller
// File: rtl/sm/streaming_multiprocessor.sv
//
// Integrates:
//   - Multi-warp scheduler with scoreboarding (warp_scheduler)
//   - Banked Architectural Register File (RF)
//   - SIMT ALU Pipeline (INT32 add/mul, FP32 add/mul)
//   - 5th-Gen MX Tensor Core (mx_tensor_core) + TMEM accumulator buffer
//   - TMA (Tensor Memory Accelerator) async tile copy controller FSM
//   - Unified L1/Shared Memory (SMEM) & L2 Memory Request/Response Interface
// =============================================================================
`timescale 1ns/1ps

module streaming_multiprocessor #(
    parameter int SM_ID        = 0,
    parameter int NUM_WARPS    = 16,
    parameter int WARP_ID_W    = 4,
    parameter int NUM_REGS     = 32,
    parameter int REG_IDX_W    = 5,
    parameter int SMEM_WORDS   = 256
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Instruction Fetch Interface
    input  logic                        fetch_valid,
    input  logic [WARP_ID_W-1:0]        fetch_warp_id,
    input  logic [3:0]                  fetch_opcode,
    input  logic [REG_IDX_W-1:0]        fetch_rd,
    input  logic [REG_IDX_W-1:0]        fetch_rs1,
    input  logic [REG_IDX_W-1:0]        fetch_rs2,
    input  logic [15:0]                 fetch_imm,
    output logic                        fetch_ready,

    // Register File Initialization / Debug Write Port
    input  logic                        rf_init_en,
    input  logic [WARP_ID_W-1:0]        rf_init_warp,
    input  logic [REG_IDX_W-1:0]        rf_init_reg,
    input  logic [31:0]                 rf_init_data,

    // Tensor Core Operand Feed (from TMEM / operand collector)
    input  logic [32*16-1:0]            tc_vec_a,
    input  logic [32*16-1:0]            tc_vec_b,
    input  logic [7:0]                  tc_scale_a_e8m0,
    input  logic [7:0]                  tc_scale_b_e8m0,
    input  logic                        tc_sparse_en,
    input  logic [31:0]                 tc_sparse_mask,

    // L2 Memory / TMA Backing Store Interface
    output logic                        mem_req_valid,
    output logic                        mem_req_we,      // 0: Read, 1: Write
    output logic [39:0]                 mem_req_addr,
    output logic [31:0]                 mem_req_wdata,
    input  logic                        mem_req_ready,

    input  logic                        mem_resp_valid,
    input  logic [31:0]                 mem_resp_rdata,

    // Barrier Release
    input  logic                        bar_release_all,

    // Status & Telemetry
    output logic                        tma_busy,
    output logic                        tma_done_pulse,
    output logic [31:0]                 tmem_last_acc,
    output logic [31:0]                 te_amax_fp32,
    output logic [7:0]                  te_next_scale_e8m0,
    output logic [31:0]                 perf_issued_cnt,
    output logic [31:0]                 perf_stall_hazard_cnt,
    output logic [31:0]                 perf_tma_tiles_completed
);
    // -------------------------------------------------------------------------
    // Register File (NUM_WARPS x NUM_REGS x 32b) & Shared Memory (SMEM)
    // -------------------------------------------------------------------------
    logic [31:0] regfile [0:NUM_WARPS-1][0:NUM_REGS-1];
    logic [31:0] smem    [0:SMEM_WORDS-1];
    logic [31:0] tmem    [0:NUM_WARPS-1]; // Per-warp TMEM FP32 accumulator tile

    // -------------------------------------------------------------------------
    // Warp Scheduler Instance
    // -------------------------------------------------------------------------
    logic                 issue0_valid, issue1_valid;
    logic [WARP_ID_W-1:0] issue0_warp_id, issue1_warp_id;
    logic [3:0]           issue0_opcode, issue1_opcode;
    logic [REG_IDX_W-1:0] issue0_rd, issue1_rd;
    logic [REG_IDX_W-1:0] issue0_rs1, issue1_rs1;
    logic [REG_IDX_W-1:0] issue0_rs2, issue1_rs2;
    logic [15:0]          issue0_imm, issue1_imm;

    logic                 wb0_valid, wb1_valid;
    logic [WARP_ID_W-1:0] wb0_warp_id, wb1_warp_id;
    logic [REG_IDX_W-1:0] wb0_rd, wb1_rd;
    logic [31:0]          wb0_data, wb1_data;

    logic                 tma_done;
    logic [WARP_ID_W-1:0] tma_done_warp_id;
    logic                 ldst_busy;

    warp_scheduler #(
        .NUM_WARPS (NUM_WARPS),
        .WARP_ID_W (WARP_ID_W),
        .NUM_REGS  (NUM_REGS),
        .REG_IDX_W (REG_IDX_W)
    ) u_warp_sched (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .fetch_valid           (fetch_valid),
        .fetch_warp_id         (fetch_warp_id),
        .fetch_opcode          (fetch_opcode),
        .fetch_rd              (fetch_rd),
        .fetch_rs1             (fetch_rs1),
        .fetch_rs2             (fetch_rs2),
        .fetch_imm             (fetch_imm),
        .fetch_ready           (fetch_ready),
        .alu_ready             (1'b1),
        .tc_ready              (1'b1),
        .tma_ready             (!tma_busy),
        .ldst_ready            (!ldst_busy && !tma_busy),
        .wb0_valid             (wb0_valid),
        .wb0_warp_id           (wb0_warp_id),
        .wb0_rd                (wb0_rd),
        .wb1_valid             (wb1_valid),
        .wb1_warp_id           (wb1_warp_id),
        .wb1_rd                (wb1_rd),
        .tma_done              (tma_done),
        .tma_done_warp_id      (tma_done_warp_id),
        .bar_release_all       (bar_release_all),
        .issue0_valid          (issue0_valid),
        .issue0_warp_id        (issue0_warp_id),
        .issue0_opcode         (issue0_opcode),
        .issue0_rd             (issue0_rd),
        .issue0_rs1            (issue0_rs1),
        .issue0_rs2            (issue0_rs2),
        .issue0_imm            (issue0_imm),
        .issue1_valid          (issue1_valid),
        .issue1_warp_id        (issue1_warp_id),
        .issue1_opcode         (issue1_opcode),
        .issue1_rd             (issue1_rd),
        .issue1_rs1            (issue1_rs1),
        .issue1_rs2            (issue1_rs2),
        .issue1_imm            (issue1_imm),
        .perf_issued_cnt       (perf_issued_cnt),
        .perf_stall_hazard_cnt (perf_stall_hazard_cnt)
    );

    // -------------------------------------------------------------------------
    // SIMT ALU Execution Path (1-cycle pipeline)
    // -------------------------------------------------------------------------
    logic [31:0] alu_op1, alu_op2, alu_res;
    logic        alu_wb_valid;
    logic [WARP_ID_W-1:0] alu_wb_warp;
    logic [REG_IDX_W-1:0] alu_wb_rd;
    logic [31:0]          alu_wb_data;

    assign alu_op1 = (issue0_rs1 == '0) ? 32'd0 : regfile[issue0_warp_id][issue0_rs1];
    assign alu_op2 = (issue0_rs2 == '0) ? 32'd0 : regfile[issue0_warp_id][issue0_rs2];

    always_comb begin
        case (issue0_opcode)
            enki_pkg::OP_IADD: alu_res = alu_op1 + alu_op2 + {16'd0, issue0_imm};
            enki_pkg::OP_IMUL: alu_res = alu_op1 * alu_op2;
            enki_pkg::OP_FADD: alu_res = enki_pkg::fp32_add(alu_op1, alu_op2);
            enki_pkg::OP_FMUL: alu_res = enki_pkg::fp32_mul(alu_op1, alu_op2);
            default: alu_res = 32'd0;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            alu_wb_valid <= 1'b0;
            alu_wb_warp  <= '0;
            alu_wb_rd    <= '0;
            alu_wb_data  <= 32'd0;
        end else begin
            alu_wb_valid <= issue0_valid &&
                            ((issue0_opcode == enki_pkg::OP_IADD) || (issue0_opcode == enki_pkg::OP_IMUL) ||
                             (issue0_opcode == enki_pkg::OP_FADD) || (issue0_opcode == enki_pkg::OP_FMUL));
            alu_wb_warp  <= issue0_warp_id;
            alu_wb_rd    <= issue0_rd;
            alu_wb_data  <= alu_res;
        end
    end

    // -------------------------------------------------------------------------
    // 5th-Gen MX Tensor Core Dispatch & TMEM Writeback
    // -------------------------------------------------------------------------
    logic        tc_in_valid;
    logic [1:0]  tc_prec_mode;
    logic [31:0] tc_acc_in;
    logic        tc_out_valid;
    logic [3:0]  tc_tag_out;
    logic [31:0] tc_acc_out;

    // Track destination register through 8-cycle Tensor Core pipeline
    logic [REG_IDX_W-1:0] tc_rd_pipe [0:7];

    assign tc_in_valid = issue1_valid &&
                         ((issue1_opcode == enki_pkg::OP_MMA_MXFP4) ||
                          (issue1_opcode == enki_pkg::OP_MMA_MXFP8) ||
                          (issue1_opcode == enki_pkg::OP_MMA_BF16));

    always_comb begin
        case (issue1_opcode)
            enki_pkg::OP_MMA_MXFP4: tc_prec_mode = enki_pkg::PREC_MXFP4;
            enki_pkg::OP_MMA_MXFP8: tc_prec_mode = enki_pkg::PREC_MXFP8;
            default:      tc_prec_mode = enki_pkg::PREC_BF16;
        endcase
    end

    assign tc_acc_in = (issue1_rs1 == '0) ? tmem[issue1_warp_id]
                                          : regfile[issue1_warp_id][issue1_rs1];

    mx_tensor_core #(
        .VEC_LEN (32)
    ) u_mx_tc (
        .clk                (clk),
        .rst_n              (rst_n),
        .in_valid           (tc_in_valid),
        .prec_mode          (tc_prec_mode),
        .sparse_2_4_en      (tc_sparse_en),
        .sparse_mask        (tc_sparse_mask),
        .tag_in             (issue1_warp_id),
        .vec_a              (tc_vec_a),
        .vec_b              (tc_vec_b),
        .scale_a_e8m0       (tc_scale_a_e8m0),
        .scale_b_e8m0       (tc_scale_b_e8m0),
        .acc_in_fp32        (tc_acc_in),
        .out_valid          (tc_out_valid),
        .tag_out            (tc_tag_out),
        .acc_out_fp32       (tc_acc_out),
        .te_amax_fp32       (te_amax_fp32),
        .te_next_scale_e8m0 (te_next_scale_e8m0)
    );

    integer tp_i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (tp_i = 0; tp_i < 8; tp_i = tp_i + 1)
                tc_rd_pipe[tp_i] <= '0;
        end else begin
            tc_rd_pipe[0] <= issue1_rd;
            for (tp_i = 1; tp_i < 8; tp_i = tp_i + 1)
                tc_rd_pipe[tp_i] <= tc_rd_pipe[tp_i - 1];
        end
    end

    assign wb1_valid   = tc_out_valid;
    assign wb1_warp_id = tc_tag_out;
    assign wb1_rd      = tc_rd_pipe[7];
    assign wb1_data    = tc_acc_out;

    // -------------------------------------------------------------------------
    // TMA (Tensor Memory Accelerator) Async Tile Copy Controller + LDG/STG Unit
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        TMA_IDLE      = 3'd0,
        TMA_ISSUE     = 3'd1,
        TMA_WAIT_RESP = 3'd2,
        TMA_DONE      = 3'd3
    } tma_state_e;

    tma_state_e           tma_state;
    logic                 tma_is_store;
    logic [WARP_ID_W-1:0] tma_warp;
    logic [39:0]          tma_base_addr;
    logic [7:0]           tma_smem_ptr;
    logic [3:0]           tma_words_rem;

    // Single-outstanding LDG/STG tracker
    logic                 ldst_active;
    logic                 ldst_is_store;
    logic [WARP_ID_W-1:0] ldst_warp;
    logic [REG_IDX_W-1:0] ldst_rd;
    logic [39:0]          ldst_addr;
    logic [31:0]          ldst_wdata;
    logic                 ldst_req_sent;

    logic                 ldst_wb_valid;
    logic [WARP_ID_W-1:0] ldst_wb_warp;
    logic [REG_IDX_W-1:0] ldst_wb_rd;
    logic [31:0]          ldst_wb_data;

    assign tma_busy       = (tma_state != TMA_IDLE);
    assign tma_done       = (tma_state == TMA_DONE);
    assign tma_done_pulse = tma_done;
    assign tma_done_warp_id = tma_warp;
    assign ldst_busy      = ldst_active;

    // Arbitrate L2 memory request port between TMA and LDG/STG
    wire [31:0] tma_smem_rdata = smem[tma_smem_ptr];

    always_comb begin
        mem_req_valid = 1'b0;
        mem_req_we    = 1'b0;
        mem_req_addr  = 40'd0;
        mem_req_wdata = 32'd0;

        if (tma_state == TMA_ISSUE) begin
            mem_req_valid = 1'b1;
            mem_req_we    = tma_is_store;
            mem_req_addr  = tma_base_addr;
            mem_req_wdata = tma_smem_rdata;
        end else if (ldst_active && !ldst_req_sent) begin
            mem_req_valid = 1'b1;
            mem_req_we    = ldst_is_store;
            mem_req_addr  = ldst_addr;
            mem_req_wdata = ldst_wdata;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tma_state                <= TMA_IDLE;
            tma_is_store             <= 1'b0;
            tma_warp                 <= '0;
            tma_base_addr            <= 40'd0;
            tma_smem_ptr             <= 8'd0;
            tma_words_rem            <= 4'd0;
            perf_tma_tiles_completed <= 32'd0;

            ldst_active   <= 1'b0;
            ldst_is_store <= 1'b0;
            ldst_warp     <= '0;
            ldst_rd       <= '0;
            ldst_addr     <= 40'd0;
            ldst_wdata    <= 32'd0;
            ldst_req_sent <= 1'b0;
            ldst_wb_valid <= 1'b0;
            ldst_wb_warp  <= '0;
            ldst_wb_rd    <= '0;
            ldst_wb_data  <= 32'd0;
        end else begin
            ldst_wb_valid <= 1'b0;

            // --- TMA FSM ---
            case (tma_state)
                TMA_IDLE: begin
                    if (issue1_valid && (issue1_opcode == enki_pkg::OP_TMA_LOAD || issue1_opcode == enki_pkg::OP_TMA_STORE)) begin
                        tma_state     <= TMA_ISSUE;
                        tma_is_store  <= (issue1_opcode == enki_pkg::OP_TMA_STORE);
                        tma_warp      <= issue1_warp_id;
                        tma_base_addr <= {8'd0, regfile[issue1_warp_id][issue1_rs1]};
                        tma_smem_ptr  <= issue1_imm[7:0];
                        // Tile beat count encoded in issue1_imm[11:8] (min 1 beat)
                        tma_words_rem <= (issue1_imm[11:8] == 4'd0) ? 4'd4 : issue1_imm[11:8];
                    end
                end

                TMA_ISSUE: begin
                    if (mem_req_ready) begin
                        if (tma_is_store) begin
                            if (tma_words_rem <= 4'd1) begin
                                tma_state <= TMA_DONE;
                            end else begin
                                tma_words_rem <= tma_words_rem - 4'd1;
                                tma_base_addr <= tma_base_addr + 40'd4;
                                tma_smem_ptr  <= tma_smem_ptr + 8'd1;
                            end
                        end else begin
                            tma_state <= TMA_WAIT_RESP;
                        end
                    end
                end

                TMA_WAIT_RESP: begin
                    if (mem_resp_valid) begin
                        smem[tma_smem_ptr] <= mem_resp_rdata;
                        if (tma_words_rem <= 4'd1) begin
                            tma_state <= TMA_DONE;
                        end else begin
                            tma_words_rem <= tma_words_rem - 4'd1;
                            tma_base_addr <= tma_base_addr + 40'd4;
                            tma_smem_ptr  <= tma_smem_ptr + 8'd1;
                            tma_state     <= TMA_ISSUE;
                        end
                    end
                end

                TMA_DONE: begin
                    perf_tma_tiles_completed <= perf_tma_tiles_completed + 32'd1;
                    tma_state <= TMA_IDLE;
                end

                default: tma_state <= TMA_IDLE;
            endcase

            // --- LDG / STG Controller ---
            if (!ldst_active) begin
                if (issue0_valid && (issue0_opcode == enki_pkg::OP_LDG || issue0_opcode == enki_pkg::OP_STG)) begin
                    ldst_active   <= 1'b1;
                    ldst_is_store <= (issue0_opcode == enki_pkg::OP_STG);
                    ldst_warp     <= issue0_warp_id;
                    ldst_rd       <= issue0_rd;
                    ldst_addr     <= {8'd0, regfile[issue0_warp_id][issue0_rs1]} + {24'd0, issue0_imm};
                    ldst_wdata    <= regfile[issue0_warp_id][issue0_rs2];
                    ldst_req_sent <= 1'b0;
                end
            end else begin
                if (!ldst_req_sent && (tma_state != TMA_ISSUE) && mem_req_ready) begin
                    ldst_req_sent <= 1'b1;
                    if (ldst_is_store) begin
                        ldst_active <= 1'b0;
                    end
                end else if (ldst_req_sent && !ldst_is_store && mem_resp_valid && (tma_state != TMA_WAIT_RESP)) begin
                    ldst_wb_valid <= 1'b1;
                    ldst_wb_warp  <= ldst_warp;
                    ldst_wb_rd    <= ldst_rd;
                    ldst_wb_data  <= mem_resp_rdata;
                    ldst_active   <= 1'b0;
                end
            end
        end
    end

    // Combine ALU & LDG onto Writeback Port 0
    assign wb0_valid   = alu_wb_valid || ldst_wb_valid;
    assign wb0_warp_id = ldst_wb_valid ? ldst_wb_warp : alu_wb_warp;
    assign wb0_rd      = ldst_wb_valid ? ldst_wb_rd   : alu_wb_rd;
    assign wb0_data    = ldst_wb_valid ? ldst_wb_data : alu_wb_data;

    // -------------------------------------------------------------------------
    // Register File & TMEM Writeback Updates
    // -------------------------------------------------------------------------
    integer wi, ri;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tmem_last_acc <= 32'd0;
            for (wi = 0; wi < NUM_WARPS; wi = wi + 1) begin
                tmem[wi] <= 32'd0;
                for (ri = 0; ri < NUM_REGS; ri = ri + 1) begin
                    regfile[wi][ri] <= 32'd0;
                end
            end
        end else begin
            if (rf_init_en && rf_init_reg != '0) begin
                regfile[rf_init_warp][rf_init_reg] <= rf_init_data;
            end
            if (wb0_valid && wb0_rd != '0) begin
                regfile[wb0_warp_id][wb0_rd] <= wb0_data;
            end
            if (wb1_valid) begin
                tmem[wb1_warp_id] <= wb1_data;
                tmem_last_acc     <= wb1_data;
                if (wb1_rd != '0)
                    regfile[wb1_warp_id][wb1_rd] <= wb1_data;
            end
        end
    end

endmodule
