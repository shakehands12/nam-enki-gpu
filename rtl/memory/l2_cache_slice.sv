// =============================================================================
// ENKI-1 (NAM) Unified Coherent L2 Cache Slice (Directory-Based MESI)
// File: rtl/memory/l2_cache_slice.sv
//
// Architecture Alignment (specs/enki1_config.yaml):
//   - 128 MB total unified coherent L2 (32 slices x 4 MB, 16 slices/die)
//   - 128B cache line, 32B sector addressing
//   - Unified Directory-Based MESI across Dual Dies via EnkiBridge-10T D2D
//   - Parameterized sets/ways for fast RTL verification (default 64 sets x 4 ways)
// =============================================================================
`timescale 1ns/1ps

module l2_cache_slice #(
    parameter int DIE_ID     = 0,
    parameter int SLICE_ID   = 0,
    parameter int NUM_SETS   = 64,
    parameter int SET_IDX_W  = 6,
    parameter int NUM_WAYS   = 4,
    parameter int WAY_IDX_W  = 2
) (
    input  logic        clk,
    input  logic        rst_n,

    // Local SM Request / Response Port
    input  logic        sm_req_valid,
    input  logic        sm_req_we,      // 0: Read, 1: Write
    input  logic [39:0] sm_req_addr,
    input  logic [31:0] sm_req_wdata,
    output logic        sm_req_ready,

    output logic        sm_resp_valid,
    output logic [31:0] sm_resp_rdata,

    // D2D Coherent Peer Bridge Port (Outbound TX)
    output logic        d2d_tx_valid,
    output logic [2:0]  d2d_tx_msg_type, // enki_pkg::d2d_msg_type_e
    output logic [39:0] d2d_tx_addr,
    output logic [31:0] d2d_tx_data,
    input  logic        d2d_tx_ready,

    // D2D Coherent Peer Bridge Port (Inbound RX)
    input  logic        d2d_rx_valid,
    input  logic [2:0]  d2d_rx_msg_type,
    input  logic [39:0] d2d_rx_addr,
    input  logic [31:0] d2d_rx_data,
    output logic        d2d_rx_ready,

    // HBM3e Backing Memory Interface
    output logic        hbm_req_valid,
    output logic        hbm_req_we,
    output logic [39:0] hbm_req_addr,
    output logic [31:0] hbm_req_wdata,
    input  logic        hbm_req_ready,

    input  logic        hbm_resp_valid,
    input  logic [31:0] hbm_resp_rdata,

    // Performance & Coherence Telemetry
    output logic [31:0] perf_hits,
    output logic [31:0] perf_misses,
    output logic [31:0] perf_snoops,
    output logic [31:0] perf_writebacks
);
    // Address decomposition: [6:0] byte offset in 128B line, [6+SET_IDX_W:7] set, upper = tag
    localparam int OFFSET_W = 7; // 128B cache line
    localparam int TAG_W    = 40 - SET_IDX_W - OFFSET_W;

    // Cache Tag, State, Directory Sharer, and Data SRAMs
    logic [TAG_W-1:0]   tag_arr   [0:NUM_SETS-1][0:NUM_WAYS-1];
    logic [1:0]         mesi_arr  [0:NUM_SETS-1][0:NUM_WAYS-1];
    logic               dir_rem   [0:NUM_SETS-1][0:NUM_WAYS-1]; // 1 if peer die shares line
    logic [31:0]        data_arr  [0:NUM_SETS-1][0:NUM_WAYS-1];
    logic [WAY_IDX_W-1:0] repl_ptr [0:NUM_SETS-1];

    // Controller FSM
    typedef enum logic [2:0] {
        ST_IDLE          = 3'd0,
        ST_SEND_D2D_SNP  = 3'd1,
        ST_WAIT_D2D_RESP = 3'd2,
        ST_HBM_FETCH     = 3'd3,
        ST_WAIT_HBM      = 3'd4,
        ST_SEND_SNP_RESP = 3'd5
    } l2_state_e;

    l2_state_e          state;

    // Latched local SM request
    logic               req_we_q;
    logic [39:0]        req_addr_q;
    logic [31:0]        req_wdata_q;
    logic [SET_IDX_W-1:0] req_set_q;
    logic [TAG_W-1:0]   req_tag_q;
    logic [WAY_IDX_W-1:0] req_way_q;
    logic               req_hit_q;

    // Latched inbound snoop response to send back via D2D
    logic [2:0]         snp_resp_type_q;
    logic [39:0]        snp_resp_addr_q;
    logic [31:0]        snp_resp_data_q;

    // Address decomposition helpers
    wire [SET_IDX_W-1:0] sm_set = sm_req_addr[OFFSET_W +: SET_IDX_W];
    wire [TAG_W-1:0]     sm_tag = sm_req_addr[OFFSET_W + SET_IDX_W +: TAG_W];
    wire [SET_IDX_W-1:0] rx_set = d2d_rx_addr[OFFSET_W +: SET_IDX_W];
    wire [TAG_W-1:0]     rx_tag = d2d_rx_addr[OFFSET_W + SET_IDX_W +: TAG_W];

    // Temporary synchronous lookup variables (evaluated on posedge clk in ST_IDLE)
    logic                 lk_hit;
    logic [WAY_IDX_W-1:0] lk_way;
    logic [1:0]           lk_mesi;

    // Ready Signals
    wire rx_is_snoop = d2d_rx_valid && (d2d_rx_msg_type == enki_pkg::D2D_SNOOP_SH || d2d_rx_msg_type == enki_pkg::D2D_SNOOP_INV);
    wire rx_is_resp  = d2d_rx_valid && (d2d_rx_msg_type == enki_pkg::D2D_DATA_RESP || d2d_rx_msg_type == enki_pkg::D2D_ACK);

    assign d2d_rx_ready = ((state == ST_IDLE) && rx_is_snoop) ||
                          ((state == ST_WAIT_D2D_RESP) && (rx_is_resp || rx_is_snoop));
    assign sm_req_ready = (state == ST_IDLE) && !rx_is_snoop;

    // Outbound D2D TX mux
    always_comb begin
        d2d_tx_valid    = 1'b0;
        d2d_tx_msg_type = enki_pkg::D2D_NOP;
        d2d_tx_addr     = 40'd0;
        d2d_tx_data     = 32'd0;

        if (state == ST_SEND_D2D_SNP) begin
            d2d_tx_valid    = 1'b1;
            d2d_tx_msg_type = req_we_q ? enki_pkg::D2D_SNOOP_INV : enki_pkg::D2D_SNOOP_SH;
            d2d_tx_addr     = req_addr_q;
            d2d_tx_data     = 32'd0;
        end else if (state == ST_SEND_SNP_RESP) begin
            d2d_tx_valid    = 1'b1;
            d2d_tx_msg_type = snp_resp_type_q;
            d2d_tx_addr     = snp_resp_addr_q;
            d2d_tx_data     = snp_resp_data_q;
        end
    end

    // HBM3e Request Output
    assign hbm_req_valid = (state == ST_HBM_FETCH);
    assign hbm_req_we    = 1'b0;
    assign hbm_req_addr  = req_addr_q;
    assign hbm_req_wdata = 32'd0;

    // Sequential State Machine & SRAM Updates
    integer s_i, w_i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            sm_resp_valid   <= 1'b0;
            sm_resp_rdata   <= 32'd0;
            req_we_q        <= 1'b0;
            req_addr_q      <= 40'd0;
            req_wdata_q     <= 32'd0;
            req_set_q       <= '0;
            req_tag_q       <= '0;
            req_way_q       <= '0;
            req_hit_q       <= 1'b0;
            snp_resp_type_q <= enki_pkg::D2D_NOP;
            snp_resp_addr_q <= 40'd0;
            snp_resp_data_q <= 32'd0;
            perf_hits       <= 32'd0;
            perf_misses     <= 32'd0;
            perf_snoops     <= 32'd0;
            perf_writebacks <= 32'd0;
            for (s_i = 0; s_i < NUM_SETS; s_i = s_i + 1) begin
                repl_ptr[s_i] <= '0;
                for (w_i = 0; w_i < NUM_WAYS; w_i = w_i + 1) begin
                    tag_arr[s_i][w_i]  <= '0;
                    mesi_arr[s_i][w_i] <= enki_pkg::MESI_I;
                    dir_rem[s_i][w_i]  <= 1'b0;
                    data_arr[s_i][w_i] <= 32'd0;
                end
            end
        end else begin
            sm_resp_valid <= 1'b0;

            case (state)
                ST_IDLE: begin
                    // Priority 1: Inbound D2D snoop from peer die (prevents deadlock)
                    if (rx_is_snoop) begin
                        lk_hit  = 1'b0;
                        lk_way  = '0;
                        lk_mesi = enki_pkg::MESI_I;
                        for (w_i = 0; w_i < NUM_WAYS; w_i = w_i + 1) begin
                            if ((mesi_arr[rx_set][w_i] != enki_pkg::MESI_I) && (tag_arr[rx_set][w_i] == rx_tag)) begin
                                lk_hit  = 1'b1;
                                lk_way  = w_i[WAY_IDX_W-1:0];
                                lk_mesi = mesi_arr[rx_set][w_i];
                            end
                        end

                        perf_snoops     <= perf_snoops + 32'd1;
                        snp_resp_addr_q <= d2d_rx_addr;
                        if (lk_hit) begin
                            if (d2d_rx_msg_type == enki_pkg::D2D_SNOOP_SH) begin
                                // Downgrade M/E -> S, forward data across D2D
                                if (lk_mesi == enki_pkg::MESI_M)
                                    perf_writebacks <= perf_writebacks + 32'd1;
                                mesi_arr[rx_set][lk_way] <= enki_pkg::MESI_S;
                                dir_rem[rx_set][lk_way]  <= 1'b1;
                                snp_resp_type_q          <= enki_pkg::D2D_DATA_RESP;
                                snp_resp_data_q          <= data_arr[rx_set][lk_way];
                            end else begin
                                // enki_pkg::D2D_SNOOP_INV: Invalidate local line
                                mesi_arr[rx_set][lk_way] <= enki_pkg::MESI_I;
                                dir_rem[rx_set][lk_way]  <= 1'b0;
                                snp_resp_type_q          <= enki_pkg::D2D_ACK;
                                snp_resp_data_q          <= 32'd0;
                            end
                        end else begin
                            // Snoop miss: reply ACK
                            snp_resp_type_q <= enki_pkg::D2D_ACK;
                            snp_resp_data_q <= 32'd0;
                        end
                        state <= ST_SEND_SNP_RESP;
                    end
                    // Priority 2: Local SM Read/Write Request
                    else if (sm_req_valid) begin
                        lk_hit  = 1'b0;
                        lk_way  = repl_ptr[sm_set];
                        lk_mesi = enki_pkg::MESI_I;
                        for (w_i = 0; w_i < NUM_WAYS; w_i = w_i + 1) begin
                            if ((mesi_arr[sm_set][w_i] != enki_pkg::MESI_I) && (tag_arr[sm_set][w_i] == sm_tag)) begin
                                lk_hit  = 1'b1;
                                lk_way  = w_i[WAY_IDX_W-1:0];
                                lk_mesi = mesi_arr[sm_set][w_i];
                            end
                        end

                        if (lk_hit && (!sm_req_we || (lk_mesi == enki_pkg::MESI_E || lk_mesi == enki_pkg::MESI_M))) begin
                            // Fast-path L2 Hit (Read in S/E/M or Write in E/M)
                            perf_hits <= perf_hits + 32'd1;
                            if (sm_req_we) begin
                                data_arr[sm_set][lk_way] <= sm_req_wdata;
                                mesi_arr[sm_set][lk_way] <= enki_pkg::MESI_M;
                                sm_resp_valid            <= 1'b1;
                                sm_resp_rdata            <= sm_req_wdata;
                            end else begin
                                sm_resp_valid            <= 1'b1;
                                sm_resp_rdata            <= data_arr[sm_set][lk_way];
                            end
                        end else begin
                            // L2 Miss or Write-Upgrade from Shared (S -> M)
                            perf_misses <= perf_misses + 32'd1;
                            req_we_q    <= sm_req_we;
                            req_addr_q  <= sm_req_addr;
                            req_wdata_q <= sm_req_wdata;
                            req_set_q   <= sm_set;
                            req_tag_q   <= sm_tag;
                            req_way_q   <= lk_hit ? lk_way : repl_ptr[sm_set];
                            req_hit_q   <= lk_hit;
                            state       <= ST_SEND_D2D_SNP;
                        end
                    end
                end

                ST_SEND_D2D_SNP: begin
                    if (d2d_tx_ready) begin
                        state <= ST_WAIT_D2D_RESP;
                    end
                end

                ST_WAIT_D2D_RESP: begin
                    if (rx_is_resp) begin
                        if (req_we_q) begin
                            // Peer invalidated; install/upgrade line in Modified (M)
                            if (!req_hit_q && mesi_arr[req_set_q][req_way_q] == enki_pkg::MESI_M)
                                perf_writebacks <= perf_writebacks + 32'd1;
                            tag_arr[req_set_q][req_way_q]  <= req_tag_q;
                            mesi_arr[req_set_q][req_way_q] <= enki_pkg::MESI_M;
                            dir_rem[req_set_q][req_way_q]  <= 1'b0;
                            data_arr[req_set_q][req_way_q] <= req_wdata_q;
                            if (!req_hit_q)
                                repl_ptr[req_set_q] <= repl_ptr[req_set_q] + 1'b1;
                            sm_resp_valid <= 1'b1;
                            sm_resp_rdata <= req_wdata_q;
                            state         <= ST_IDLE;
                        end else begin
                            // Read Miss: check if peer die supplied data across D2D
                            if (d2d_rx_msg_type == enki_pkg::D2D_DATA_RESP) begin
                                tag_arr[req_set_q][req_way_q]  <= req_tag_q;
                                mesi_arr[req_set_q][req_way_q] <= enki_pkg::MESI_S;
                                dir_rem[req_set_q][req_way_q]  <= 1'b1;
                                data_arr[req_set_q][req_way_q] <= d2d_rx_data;
                                repl_ptr[req_set_q]            <= repl_ptr[req_set_q] + 1'b1;
                                sm_resp_valid                  <= 1'b1;
                                sm_resp_rdata                  <= d2d_rx_data;
                                state                          <= ST_IDLE;
                            end else begin
                                // Peer did not have line: fetch from HBM3e
                                state <= ST_HBM_FETCH;
                            end
                        end
                    end
                end

                ST_HBM_FETCH: begin
                    if (hbm_req_ready) begin
                        state <= ST_WAIT_HBM;
                    end
                end

                ST_WAIT_HBM: begin
                    if (hbm_resp_valid) begin
                        if (mesi_arr[req_set_q][req_way_q] == enki_pkg::MESI_M)
                            perf_writebacks <= perf_writebacks + 32'd1;
                        tag_arr[req_set_q][req_way_q]  <= req_tag_q;
                        mesi_arr[req_set_q][req_way_q] <= enki_pkg::MESI_E;
                        dir_rem[req_set_q][req_way_q]  <= 1'b0;
                        data_arr[req_set_q][req_way_q] <= hbm_resp_rdata;
                        repl_ptr[req_set_q]            <= repl_ptr[req_set_q] + 1'b1;
                        sm_resp_valid                  <= 1'b1;
                        sm_resp_rdata                  <= hbm_resp_rdata;
                        state                          <= ST_IDLE;
                    end
                end

                ST_SEND_SNP_RESP: begin
                    if (d2d_tx_ready) begin
                        state <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
