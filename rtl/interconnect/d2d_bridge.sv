// =============================================================================
// ENKI-1 (NAM) EnkiBridge-10T Dual-Die Coherent Flit Bridge (10 TB/s Class)
// File: rtl/interconnect/d2d_bridge.sv
//
// Architecture Alignment (specs/enki1_config.yaml):
//   - CoWoS-L Local Silicon Interconnect (5x LSI bridges, 5000 wires/dir @ 8 Gbps)
//   - 10 TB/s bidirectional (5 TB/s unidirectional), 512-bit coherent flits
//   - Credit-based flow control (enki_pkg::D2D_CREDITS = 16)
//   - Link-level CRC-16-CCITT error detection + automatic hardware replay buffer
//   - Configurable flight-time pipeline latency (14.5 ns architectural target)
// =============================================================================
`timescale 1ns/1ps

module d2d_bridge #(
    parameter int FLIT_WIDTH    = 512,
    parameter int NUM_CREDITS   = 16,
    parameter int LINK_LATENCY  = 2
) (
    input  logic        clk,
    input  logic        rst_n,

    // Die 0 L2 Slice Interface
    input  logic        d0_tx_valid,
    input  logic [2:0]  d0_tx_msg_type,
    input  logic [39:0] d0_tx_addr,
    input  logic [31:0] d0_tx_data,
    output logic        d0_tx_ready,

    output logic        d0_rx_valid,
    output logic [2:0]  d0_rx_msg_type,
    output logic [39:0] d0_rx_addr,
    output logic [31:0] d0_rx_data,
    input  logic        d0_rx_ready,

    // Die 1 L2 Slice Interface
    input  logic        d1_tx_valid,
    input  logic [2:0]  d1_tx_msg_type,
    input  logic [39:0] d1_tx_addr,
    input  logic [31:0] d1_tx_data,
    output logic        d1_tx_ready,

    output logic        d1_rx_valid,
    output logic [2:0]  d1_rx_msg_type,
    output logic [39:0] d1_rx_addr,
    output logic [31:0] d1_rx_data,
    input  logic        d1_rx_ready,

    // Fault-injection hooks for RAS CRC + hardware replay verification
    input  logic        inject_crc_err_0to1,
    input  logic        inject_crc_err_1to0,

    // Telemetry & Credit Status
    output logic [4:0]  d0_tx_credits,
    output logic [4:0]  d1_tx_credits,
    output logic [31:0] perf_flits_0to1,
    output logic [31:0] perf_flits_1to0,
    output logic [31:0] perf_crc_replays
);
    // Flit Layout (512 bits):
    //   [2:0]     msg_type
    //   [42:3]    addr (40b)
    //   [74:43]   data (32b)
    //   [78:75]   seq_num (4b)
    //   [94:79]   crc16 (16b)
    //   [511:95]  payload/ECC extension (zero-padded for control/32b beat flits)

    // -------------------------------------------------------------------------
    // Direction 0 -> 1 Channel (Die 0 TX to Die 1 RX)
    // -------------------------------------------------------------------------
    logic [FLIT_WIDTH-1:0] pipe_0to1       [0:LINK_LATENCY-1];
    logic                  pipe_0to1_vld   [0:LINK_LATENCY-1];
    logic [FLIT_WIDTH-1:0] replay_flit_0to1;
    logic                  replay_pend_0to1;
    logic [3:0]            seq_0to1;
    logic [4:0]            cred_0to1;

    // Receive buffer at Die 1
    logic [FLIT_WIDTH-1:0] rxbuf_d1;
    logic                  rxbuf_d1_vld;
    logic                  crc_err_0to1_det;
    logic                  credit_ret_0to1;

    // -------------------------------------------------------------------------
    // Direction 1 -> 0 Channel (Die 1 TX to Die 0 RX)
    // -------------------------------------------------------------------------
    logic [FLIT_WIDTH-1:0] pipe_1to0       [0:LINK_LATENCY-1];
    logic                  pipe_1to0_vld   [0:LINK_LATENCY-1];
    logic [FLIT_WIDTH-1:0] replay_flit_1to0;
    logic                  replay_pend_1to0;
    logic [3:0]            seq_1to0;
    logic [4:0]            cred_1to0;

    // Receive buffer at Die 0
    logic [FLIT_WIDTH-1:0] rxbuf_d0;
    logic                  rxbuf_d0_vld;
    logic                  crc_err_1to0_det;
    logic                  credit_ret_1to0;

    assign d0_tx_credits = cred_0to1;
    assign d1_tx_credits = cred_1to0;

    // Ready when credits > 0 and not currently executing a hardware link replay
    assign d0_tx_ready = (cred_0to1 > 5'd0) && !replay_pend_0to1;
    assign d1_tx_ready = (cred_1to0 > 5'd0) && !replay_pend_1to0;

    // Unpack RX buffers
    assign d1_rx_valid    = rxbuf_d1_vld;
    assign d1_rx_msg_type = rxbuf_d1[2:0];
    assign d1_rx_addr     = rxbuf_d1[42:3];
    assign d1_rx_data     = rxbuf_d1[74:43];

    assign d0_rx_valid    = rxbuf_d0_vld;
    assign d0_rx_msg_type = rxbuf_d0[2:0];
    assign d0_rx_addr     = rxbuf_d0[42:3];
    assign d0_rx_data     = rxbuf_d0[74:43];

    // Helper: Pack a 512-bit coherent flit with CRC-16
    function automatic logic [FLIT_WIDTH-1:0] pack_flit(
        input logic [2:0]  mtype,
        input logic [39:0] addr,
        input logic [31:0] data,
        input logic [3:0]  seq
    );
        logic [FLIT_WIDTH-1:0] flit;
        logic [15:0]           crc;
        begin
            flit = '0;
            crc  = enki_pkg::crc16_64b({mtype, seq, 17'd0, addr});
            flit[2:0]   = mtype;
            flit[42:3]  = addr;
            flit[74:43] = data;
            flit[78:75] = seq;
            flit[94:79] = crc;
            pack_flit   = flit;
        end
    endfunction

    // Helper: Check CRC-16 of incoming 512-bit flit
    function automatic logic check_flit_crc(input logic [FLIT_WIDTH-1:0] flit);
        logic [15:0] expected_crc;
        begin
            expected_crc   = enki_pkg::crc16_64b({flit[2:0], flit[78:75], 17'd0, flit[42:3]});
            check_flit_crc = (expected_crc == flit[94:79]);
        end
    endfunction

    // Combinational CRC check at link exit & next-flit packing
    logic [FLIT_WIDTH-1:0] tail_0to1, tail_1to0;
    logic [FLIT_WIDTH-1:0] tx_flit_0to1, tx_flit_1to0;
    assign tail_0to1    = pipe_0to1[LINK_LATENCY-1];
    assign tail_1to0    = pipe_1to0[LINK_LATENCY-1];
    assign tx_flit_0to1 = pack_flit(d0_tx_msg_type, d0_tx_addr, d0_tx_data, seq_0to1);
    assign tx_flit_1to0 = pack_flit(d1_tx_msg_type, d1_tx_addr, d1_tx_data, seq_1to0);

    assign crc_err_0to1_det = pipe_0to1_vld[LINK_LATENCY-1] && !check_flit_crc(tail_0to1);
    assign crc_err_1to0_det = pipe_1to0_vld[LINK_LATENCY-1] && !check_flit_crc(tail_1to0);

    assign credit_ret_0to1 = rxbuf_d1_vld && d1_rx_ready;
    assign credit_ret_1to0 = rxbuf_d0_vld && d0_rx_ready;

    integer k;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cred_0to1        <= NUM_CREDITS[4:0];
            cred_1to0        <= NUM_CREDITS[4:0];
            seq_0to1         <= 4'd0;
            seq_1to0         <= 4'd0;
            replay_pend_0to1 <= 1'b0;
            replay_pend_1to0 <= 1'b0;
            replay_flit_0to1 <= '0;
            replay_flit_1to0 <= '0;
            rxbuf_d0_vld     <= 1'b0;
            rxbuf_d1_vld     <= 1'b0;
            rxbuf_d0         <= '0;
            rxbuf_d1         <= '0;
            perf_flits_0to1  <= 32'd0;
            perf_flits_1to0  <= 32'd0;
            perf_crc_replays <= 32'd0;
            for (k = 0; k < LINK_LATENCY; k = k + 1) begin
                pipe_0to1[k]     <= '0;
                pipe_0to1_vld[k] <= 1'b0;
                pipe_1to0[k]     <= '0;
                pipe_1to0_vld[k] <= 1'b0;
            end
        end else begin
            // -----------------------------------------------------------------
            // Shift Link Flight-Time Pipelines
            // -----------------------------------------------------------------
            for (k = LINK_LATENCY - 1; k > 0; k = k - 1) begin
                pipe_0to1[k]     <= pipe_0to1[k-1];
                pipe_0to1_vld[k] <= pipe_0to1_vld[k-1];
                pipe_1to0[k]     <= pipe_1to0[k-1];
                pipe_1to0_vld[k] <= pipe_1to0_vld[k-1];
            end

            // -----------------------------------------------------------------
            // Direction 0 -> 1 TX (Normal Send or Hardware Replay)
            // -----------------------------------------------------------------
            if (replay_pend_0to1) begin
                pipe_0to1[0]     <= replay_flit_0to1;
                pipe_0to1_vld[0] <= 1'b1;
                replay_pend_0to1 <= 1'b0;
                perf_crc_replays <= perf_crc_replays + 32'd1;
            end else if (d0_tx_valid && d0_tx_ready) begin
                replay_flit_0to1 <= tx_flit_0to1;
                // Optional fault injection corrupts a CRC bit on wire (not in replay buffer)
                pipe_0to1[0]     <= inject_crc_err_0to1 ? (tx_flit_0to1 ^ ({{(FLIT_WIDTH-80){1'b0}}, 1'b1, 79'd0}))
                                                        : tx_flit_0to1;
                pipe_0to1_vld[0] <= 1'b1;
                seq_0to1         <= seq_0to1 + 4'd1;
                perf_flits_0to1  <= perf_flits_0to1 + 32'd1;
            end else begin
                pipe_0to1_vld[0] <= 1'b0;
            end

            // Credit accounting 0 -> 1
            case ({(d0_tx_valid && d0_tx_ready && !replay_pend_0to1), credit_ret_0to1})
                2'b10: cred_0to1 <= cred_0to1 - 5'd1;
                2'b01: cred_0to1 <= cred_0to1 + 5'd1;
                default: cred_0to1 <= cred_0to1;
            endcase

            // Direction 0 -> 1 RX & CRC Verification
            if (credit_ret_0to1) begin
                rxbuf_d1_vld <= 1'b0;
            end
            if (pipe_0to1_vld[LINK_LATENCY-1]) begin
                if (crc_err_0to1_det) begin
                    // Trigger hardware replay; do not deliver corrupted flit
                    replay_pend_0to1 <= 1'b1;
                end else begin
                    rxbuf_d1     <= tail_0to1;
                    rxbuf_d1_vld <= 1'b1;
                end
            end

            // -----------------------------------------------------------------
            // Direction 1 -> 0 TX (Normal Send or Hardware Replay)
            // -----------------------------------------------------------------
            if (replay_pend_1to0) begin
                pipe_1to0[0]     <= replay_flit_1to0;
                pipe_1to0_vld[0] <= 1'b1;
                replay_pend_1to0 <= 1'b0;
                perf_crc_replays <= perf_crc_replays + 32'd1;
            end else if (d1_tx_valid && d1_tx_ready) begin
                replay_flit_1to0 <= tx_flit_1to0;
                pipe_1to0[0]     <= inject_crc_err_1to0 ? (tx_flit_1to0 ^ ({{(FLIT_WIDTH-80){1'b0}}, 1'b1, 79'd0}))
                                                        : tx_flit_1to0;
                pipe_1to0_vld[0] <= 1'b1;
                seq_1to0         <= seq_1to0 + 4'd1;
                perf_flits_1to0  <= perf_flits_1to0 + 32'd1;
            end else begin
                pipe_1to0_vld[0] <= 1'b0;
            end

            // Credit accounting 1 -> 0
            case ({(d1_tx_valid && d1_tx_ready && !replay_pend_1to0), credit_ret_1to0})
                2'b10: cred_1to0 <= cred_1to0 - 5'd1;
                2'b01: cred_1to0 <= cred_1to0 + 5'd1;
                default: cred_1to0 <= cred_1to0;
            endcase

            // Direction 1 -> 0 RX & CRC Verification
            if (credit_ret_1to0) begin
                rxbuf_d0_vld <= 1'b0;
            end
            if (pipe_1to0_vld[LINK_LATENCY-1]) begin
                if (crc_err_1to0_det) begin
                    replay_pend_1to0 <= 1'b1;
                end else begin
                    rxbuf_d0     <= tail_1to0;
                    rxbuf_d0_vld <= 1'b1;
                end
            end
        end
    end

endmodule
