// =============================================================================
// ENKI-1/ENKI-2 (NAM) Multi-Bank HBM3e/HBM4 Memory Controller with SECDED ECC
// File: rtl/memory/hbm_controller.sv
//
// Phase 7 Timing-Closed Architecture (Target Yosys ltp -noff < 80, down from 275):
//   - Pre-encodes Hamming(39,32) SECDED write codeword into wr_cw_q on request
//     accept (decouples ECC encode from 256-word DRAM array write)
//   - Pipelines DRAM array read -> rd_cw_q register (ST_CAS) -> dedicated
//     SECDED syndrome & parallel bit-mask correction stage (ST_ECC_DEC)
//   - 16-bank open-page row-buffer hit/miss/conflict FSM + tRCD/tRP/tCL/tRFC
//   - Periodic auto-refresh scheduler FSM (REF_INTERVAL)
// =============================================================================
`timescale 1ns/1ps

module hbm_controller #(
    parameter int NUM_BANKS    = 16,
    parameter int BANK_W       = 4,
    parameter int ROW_W        = 12,
    parameter int COL_W        = 8,
    parameter int T_RCD        = 3,   // Row-to-Column Delay (ACT -> CAS)
    parameter int T_RP         = 3,   // Row Precharge Time (PRE -> ACT)
    parameter int T_CL         = 2,   // CAS Latency (CAS -> Data)
    parameter int T_RFC        = 6,   // Refresh Cycle Time
    parameter int REF_INTERVAL = 64   // Cycles between periodic refreshes
) (
    input  logic              clk,
    input  logic              rst_n,

    // Memory Request Interface
    input  logic              req_valid,
    input  logic              req_we,        // 0: Read, 1: Write
    input  logic [23:0]       req_addr,      // {row[11:0], bank[3:0], col[7:0]}
    input  logic [31:0]       req_wdata,
    output logic              req_ready,

    // Memory Response Interface
    output logic              resp_valid,
    output logic [31:0]       resp_rdata,
    output logic              ecc_sbe_corrected,
    output logic              ecc_dbe_detected,

    // RAS Fault-Injection Hooks (applied on read codeword prior to SECDED decode)
    input  logic              inject_1b_err,
    input  logic              inject_2b_err,
    input  logic [5:0]        inject_bit_pos,

    // Performance & RAS Telemetry Counters
    output logic [31:0]       perf_row_hits,
    output logic [31:0]       perf_row_misses,
    output logic [31:0]       perf_row_conflicts,
    output logic [31:0]       perf_refreshes,
    output logic [31:0]       perf_sbe_cnt,
    output logic [31:0]       perf_dbe_cnt
);

    // -------------------------------------------------------------------------
    // Hamming(39,32) SECDED ECC Functions (Parallel Shallow Trees)
    // -------------------------------------------------------------------------
    function automatic logic [38:0] secded_encode(input logic [31:0] data_in);
        logic [38:0] cw;
        int pos, d_idx;
        logic p1, p2, p4, p8, p16, p32, p0;
        begin
            cw = 39'd0;
            d_idx = 0;
            for (pos = 1; pos <= 38; pos = pos + 1) begin
                if (pos != 1 && pos != 2 && pos != 4 && pos != 8 && pos != 16 && pos != 32) begin
                    cw[pos - 1] = data_in[d_idx];
                    d_idx = d_idx + 1;
                end
            end

            p1 = 1'b0; p2 = 1'b0; p4 = 1'b0; p8 = 1'b0; p16 = 1'b0; p32 = 1'b0;
            for (pos = 1; pos <= 38; pos = pos + 1) begin
                if (pos[0]) p1  = p1  ^ cw[pos - 1];
                if (pos[1]) p2  = p2  ^ cw[pos - 1];
                if (pos[2]) p4  = p4  ^ cw[pos - 1];
                if (pos[3]) p8  = p8  ^ cw[pos - 1];
                if (pos[4]) p16 = p16 ^ cw[pos - 1];
                if (pos[5]) p32 = p32 ^ cw[pos - 1];
            end
            cw[0]  = p1;
            cw[1]  = p2;
            cw[3]  = p4;
            cw[7]  = p8;
            cw[15] = p16;
            cw[31] = p32;

            p0 = ^cw[37:0];
            cw[38] = p0;
            secded_encode = cw;
        end
    endfunction

    // Parallel SECDED decoder: no dynamic bit-indexing (low LTP!)
    function automatic logic [33:0] secded_decode(input logic [38:0] cw_in);
        logic [38:0] cw_fix;
        logic [31:0] data_out;
        logic [5:0]  syn;
        logic        p_all, sbe, dbe;
        int pos, d_idx;
        begin
            syn = 6'd0;
            for (pos = 1; pos <= 38; pos = pos + 1) begin
                if (pos[0]) syn[0] = syn[0] ^ cw_in[pos - 1];
                if (pos[1]) syn[1] = syn[1] ^ cw_in[pos - 1];
                if (pos[2]) syn[2] = syn[2] ^ cw_in[pos - 1];
                if (pos[3]) syn[3] = syn[3] ^ cw_in[pos - 1];
                if (pos[4]) syn[4] = syn[4] ^ cw_in[pos - 1];
                if (pos[5]) syn[5] = syn[5] ^ cw_in[pos - 1];
            end
            p_all = ^cw_in;

            sbe = p_all;
            dbe = (syn != 6'd0) && !p_all;

            for (pos = 1; pos <= 38; pos = pos + 1) begin
                cw_fix[pos - 1] = cw_in[pos - 1] ^ ((syn == pos[5:0]) && p_all);
            end
            cw_fix[38] = cw_in[38] ^ ((syn == 6'd0) && p_all);

            d_idx = 0;
            data_out = 32'd0;
            for (pos = 1; pos <= 38; pos = pos + 1) begin
                if (pos != 1 && pos != 2 && pos != 4 && pos != 8 && pos != 16 && pos != 32) begin
                    data_out[d_idx] = cw_fix[pos - 1];
                    d_idx = d_idx + 1;
                end
            end

            secded_decode = {dbe, sbe, data_out};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Open-Page Bank State & Backing DRAM Array (256-word simulation window)
    // -------------------------------------------------------------------------
    logic [NUM_BANKS-1:0] bank_open;
    logic [ROW_W-1:0]     bank_open_row [0:NUM_BANKS-1];
    logic [38:0]          dram_mem      [0:255];

    // Controller FSM States
    localparam logic [2:0] ST_IDLE    = 3'd0;
    localparam logic [2:0] ST_PRE     = 3'd1;
    localparam logic [2:0] ST_ACT     = 3'd2;
    localparam logic [2:0] ST_CAS     = 3'd3;
    localparam logic [2:0] ST_ECC_DEC = 3'd4;
    localparam logic [2:0] ST_REFRESH = 3'd5;

    logic [2:0]        state;
    logic [7:0]        timer_cnt;
    logic [15:0]       ref_timer;
    logic              ref_pending;

    // Latched request & pipelined ECC registers
    logic              req_we_q;
    logic [ROW_W-1:0]  req_row_q;
    logic [BANK_W-1:0] req_bank_q;
    logic [COL_W-1:0]  req_col_q;
    logic [31:0]       req_wdata_q;
    logic [38:0]       wr_cw_q;
    logic [38:0]       rd_cw_q;

    // Address fields
    wire [COL_W-1:0]  in_col  = req_addr[7:0];
    wire [BANK_W-1:0] in_bank = req_addr[11:8];
    wire [ROW_W-1:0]  in_row  = req_addr[23:12];

    wire [7:0] mem_idx_q = {req_bank_q, req_col_q[3:0]};

    assign req_ready = (state == ST_IDLE) && !ref_pending;

    // Dedicated Stage: SECDED encode of incoming write data (registered into wr_cw_q)
    wire [38:0] enc_wdata_c = secded_encode(req_wdata);

    // Dedicated Stage: Fault injection + SECDED decode purely from rd_cw_q FF
    wire [5:0]  inj_p1       = (inject_bit_pos <= 6'd38) ? inject_bit_pos : 6'd0;
    wire [5:0]  inj_p2       = (inj_p1 == 6'd38) ? 6'd0 : (inj_p1 + 6'd1);
    wire [38:0] rd_cw_corr_c = inject_2b_err ? (rd_cw_q ^ (39'd1 << inj_p1) ^ (39'd1 << inj_p2)) :
                               inject_1b_err ? (rd_cw_q ^ (39'd1 << inj_p1)) :
                                               rd_cw_q;
    wire [33:0] ecc_dec_c    = secded_decode(rd_cw_corr_c);

    integer b_i, m_i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state              <= ST_IDLE;
            timer_cnt          <= 8'd0;
            ref_timer          <= 16'd0;
            ref_pending        <= 1'b0;
            bank_open          <= '0;
            req_we_q           <= 1'b0;
            req_row_q          <= '0;
            req_bank_q         <= '0;
            req_col_q          <= '0;
            req_wdata_q        <= 32'd0;
            wr_cw_q            <= 39'd0;
            rd_cw_q            <= 39'd0;
            resp_valid         <= 1'b0;
            resp_rdata         <= 32'd0;
            ecc_sbe_corrected  <= 1'b0;
            ecc_dbe_detected   <= 1'b0;
            perf_row_hits      <= 32'd0;
            perf_row_misses    <= 32'd0;
            perf_row_conflicts <= 32'd0;
            perf_refreshes     <= 32'd0;
            perf_sbe_cnt       <= 32'd0;
            perf_dbe_cnt       <= 32'd0;
            for (b_i = 0; b_i < NUM_BANKS; b_i = b_i + 1)
                bank_open_row[b_i] <= '0;
            for (m_i = 0; m_i < 256; m_i = m_i + 1)
                dram_mem[m_i] <= 39'd0;
        end else begin
            resp_valid        <= 1'b0;
            ecc_sbe_corrected <= 1'b0;
            ecc_dbe_detected  <= 1'b0;

            // Periodic Refresh Timer
            if (ref_timer >= REF_INTERVAL[15:0] - 16'd1) begin
                ref_timer   <= 16'd0;
                ref_pending <= 1'b1;
            end else begin
                ref_timer   <= ref_timer + 16'd1;
            end

            case (state)
                ST_IDLE: begin
                    if (ref_pending) begin
                        bank_open      <= '0;
                        ref_pending    <= 1'b0;
                        timer_cnt      <= T_RFC[7:0];
                        perf_refreshes <= perf_refreshes + 32'd1;
                        state          <= ST_REFRESH;
                    end else if (req_valid) begin
                        req_we_q    <= req_we;
                        req_row_q   <= in_row;
                        req_bank_q  <= in_bank;
                        req_col_q   <= in_col;
                        req_wdata_q <= req_wdata;
                        wr_cw_q     <= enc_wdata_c;

                        if (bank_open[in_bank] && (bank_open_row[in_bank] == in_row)) begin
                            perf_row_hits <= perf_row_hits + 32'd1;
                            timer_cnt     <= T_CL[7:0];
                            state         <= ST_CAS;
                        end else if (!bank_open[in_bank]) begin
                            perf_row_misses <= perf_row_misses + 32'd1;
                            timer_cnt       <= T_RCD[7:0];
                            state           <= ST_ACT;
                        end else begin
                            perf_row_conflicts <= perf_row_conflicts + 32'd1;
                            timer_cnt          <= T_RP[7:0];
                            state              <= ST_PRE;
                        end
                    end
                end

                ST_PRE: begin
                    if (timer_cnt <= 8'd1) begin
                        bank_open[req_bank_q] <= 1'b0;
                        timer_cnt             <= T_RCD[7:0];
                        state                 <= ST_ACT;
                    end else begin
                        timer_cnt <= timer_cnt - 8'd1;
                    end
                end

                ST_ACT: begin
                    if (timer_cnt <= 8'd1) begin
                        bank_open[req_bank_q]     <= 1'b1;
                        bank_open_row[req_bank_q] <= req_row_q;
                        timer_cnt                 <= T_CL[7:0];
                        state                     <= ST_CAS;
                    end else begin
                        timer_cnt <= timer_cnt - 8'd1;
                    end
                end

                ST_CAS: begin
                    if (timer_cnt <= 8'd1) begin
                        if (req_we_q) begin
                            dram_mem[mem_idx_q] <= wr_cw_q;
                            resp_valid          <= 1'b1;
                            resp_rdata          <= req_wdata_q;
                            state               <= ST_IDLE;
                        end else begin
                            // Pipeline DRAM read mux into rd_cw_q before SECDED decode
                            rd_cw_q <= dram_mem[mem_idx_q];
                            state   <= ST_ECC_DEC;
                        end
                    end else begin
                        timer_cnt <= timer_cnt - 8'd1;
                    end
                end

                ST_ECC_DEC: begin
                    resp_valid        <= 1'b1;
                    resp_rdata        <= ecc_dec_c[31:0];
                    ecc_sbe_corrected <= ecc_dec_c[32];
                    ecc_dbe_detected  <= ecc_dec_c[33];
                    if (ecc_dec_c[32]) perf_sbe_cnt <= perf_sbe_cnt + 32'd1;
                    if (ecc_dec_c[33]) perf_dbe_cnt <= perf_dbe_cnt + 32'd1;
                    state <= ST_IDLE;
                end

                ST_REFRESH: begin
                    if (timer_cnt <= 8'd1) begin
                        state <= ST_IDLE;
                    end else begin
                        timer_cnt <= timer_cnt - 8'd1;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
