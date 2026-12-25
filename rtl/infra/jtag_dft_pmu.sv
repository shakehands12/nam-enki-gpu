// =============================================================================
// ENKI-1 (NAM) Tape-Out Infrastructure: IEEE 1149.1 JTAG TAP, DFT Scan,
// Integrated Clock Gating (ICG), and Hardware PMU Counters
// File: rtl/infra/jtag_dft_pmu.sv
//
// Silicon IDCODE: 32'hE4C1_0001 (ENKI-1 Rev 1)
// JTAG IR Opcodes (4-bit):
//   4'h0: EXTEST    4'h1: IDCODE (default)    4'h2: PMU_READ    4'hF: BYPASS
// =============================================================================
`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// Integrated Clock Gating Cell (ICG) with DFT Scan Bypass
// -----------------------------------------------------------------------------
module enki_icg (
    input  logic clk_in,
    input  logic en,
    input  logic scan_en,
    output logic clk_out
);
    logic en_latched;

    // Active-low transparent latch captures enable safely when clk_in == 0
    always_latch begin
        if (!clk_in)
            en_latched = en | scan_en;
    end

    assign clk_out = clk_in & en_latched;
endmodule

// -----------------------------------------------------------------------------
// JTAG TAP Controller + DFT Scan Chain + Hardware PMU + ICG Wrapper
// -----------------------------------------------------------------------------
module jtag_dft_pmu #(
    parameter logic [31:0] SILICON_IDCODE = 32'hE4C1_0001
) (
    // System clock & reset
    input  logic        sys_clk,
    input  logic        sys_rst_n,

    // IEEE 1149.1 JTAG Interface
    input  logic        tck,
    input  logic        trst_n,
    input  logic        tms,
    input  logic        tdi,
    output logic        tdo,
    output logic [3:0]  tap_state_out,

    // DFT Scan Chain Interface
    input  logic        scan_en,
    input  logic        scan_in,
    output logic        scan_out,

    // Clock Gating Control
    input  logic        cg_en,
    output logic        clk_gated,

    // Hardware PMU Event Inputs & Control
    input  logic        pmu_enable,
    input  logic        pmu_clear,
    input  logic [1:0]  pmu_jtag_sel,
    input  logic        evt_inst_retired,
    input  logic        evt_tc_active,
    input  logic        evt_hbm_op,

    // Hardware PMU Counter Outputs
    output logic [31:0] pmu_cycles,
    output logic [31:0] pmu_inst_retired,
    output logic [31:0] pmu_tc_active_cycles,
    output logic [31:0] pmu_hbm_ops
);

    // -------------------------------------------------------------------------
    // Integrated Clock Gating Instance
    // -------------------------------------------------------------------------
    enki_icg u_icg (
        .clk_in  (sys_clk),
        .en      (cg_en),
        .scan_en (scan_en),
        .clk_out (clk_gated)
    );

    // -------------------------------------------------------------------------
    // DFT 4-bit Scan Chain Register Hook
    // -------------------------------------------------------------------------
    logic [3:0] dft_scan_reg;
    always_ff @(posedge sys_clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            dft_scan_reg <= 4'd0;
        end else if (scan_en) begin
            dft_scan_reg <= {dft_scan_reg[2:0], scan_in};
        end
    end
    assign scan_out = dft_scan_reg[3];

    // -------------------------------------------------------------------------
    // Hardware PMU Counters (System Clock Domain)
    // -------------------------------------------------------------------------
    always_ff @(posedge sys_clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            pmu_cycles           <= 32'd0;
            pmu_inst_retired     <= 32'd0;
            pmu_tc_active_cycles <= 32'd0;
            pmu_hbm_ops          <= 32'd0;
        end else if (pmu_clear) begin
            pmu_cycles           <= 32'd0;
            pmu_inst_retired     <= 32'd0;
            pmu_tc_active_cycles <= 32'd0;
            pmu_hbm_ops          <= 32'd0;
        end else begin
            if (pmu_enable)
                pmu_cycles <= pmu_cycles + 32'd1;
            if (evt_inst_retired)
                pmu_inst_retired <= pmu_inst_retired + 32'd1;
            if (evt_tc_active)
                pmu_tc_active_cycles <= pmu_tc_active_cycles + 32'd1;
            if (evt_hbm_op)
                pmu_hbm_ops <= pmu_hbm_ops + 32'd1;
        end
    end

    wire [31:0] pmu_mux_val = (pmu_jtag_sel == 2'd0) ? pmu_cycles :
                              (pmu_jtag_sel == 2'd1) ? pmu_inst_retired :
                              (pmu_jtag_sel == 2'd2) ? pmu_tc_active_cycles :
                                                       pmu_hbm_ops;

    // -------------------------------------------------------------------------
    // IEEE 1149.1 JTAG 16-State TAP Controller FSM
    // -------------------------------------------------------------------------
    localparam logic [3:0] TAP_TLR         = 4'd0;
    localparam logic [3:0] TAP_RTI         = 4'd1;
    localparam logic [3:0] TAP_SEL_DR      = 4'd2;
    localparam logic [3:0] TAP_CAP_DR      = 4'd3;
    localparam logic [3:0] TAP_SHIFT_DR    = 4'd4;
    localparam logic [3:0] TAP_EXIT1_DR    = 4'd5;
    localparam logic [3:0] TAP_PAUSE_DR    = 4'd6;
    localparam logic [3:0] TAP_EXIT2_DR    = 4'd7;
    localparam logic [3:0] TAP_UPDATE_DR   = 4'd8;
    localparam logic [3:0] TAP_SEL_IR      = 4'd9;
    localparam logic [3:0] TAP_CAP_IR      = 4'd10;
    localparam logic [3:0] TAP_SHIFT_IR    = 4'd11;
    localparam logic [3:0] TAP_EXIT1_IR    = 4'd12;
    localparam logic [3:0] TAP_PAUSE_IR    = 4'd13;
    localparam logic [3:0] TAP_EXIT2_IR    = 4'd14;
    localparam logic [3:0] TAP_UPDATE_IR   = 4'd15;

    localparam logic [3:0] IR_EXTEST       = 4'h0;
    localparam logic [3:0] IR_IDCODE       = 4'h1;
    localparam logic [3:0] IR_PMU_READ     = 4'h2;
    localparam logic [3:0] IR_BYPASS       = 4'hF;

    logic [3:0]  tap_state, tap_next;
    logic [3:0]  ir_shift, ir_reg;
    logic [31:0] dr_shift;
    logic        bypass_reg;

    assign tap_state_out = tap_state;

    always_comb begin
        case (tap_state)
            TAP_TLR:       tap_next = tms ? TAP_TLR       : TAP_RTI;
            TAP_RTI:       tap_next = tms ? TAP_SEL_DR    : TAP_RTI;
            TAP_SEL_DR:    tap_next = tms ? TAP_SEL_IR    : TAP_CAP_DR;
            TAP_CAP_DR:    tap_next = tms ? TAP_EXIT1_DR  : TAP_SHIFT_DR;
            TAP_SHIFT_DR:  tap_next = tms ? TAP_EXIT1_DR  : TAP_SHIFT_DR;
            TAP_EXIT1_DR:  tap_next = tms ? TAP_UPDATE_DR : TAP_PAUSE_DR;
            TAP_PAUSE_DR:  tap_next = tms ? TAP_EXIT2_DR  : TAP_PAUSE_DR;
            TAP_EXIT2_DR:  tap_next = tms ? TAP_UPDATE_DR : TAP_SHIFT_DR;
            TAP_UPDATE_DR: tap_next = tms ? TAP_SEL_DR    : TAP_RTI;
            TAP_SEL_IR:    tap_next = tms ? TAP_TLR       : TAP_CAP_IR;
            TAP_CAP_IR:    tap_next = tms ? TAP_EXIT1_IR  : TAP_SHIFT_IR;
            TAP_SHIFT_IR:  tap_next = tms ? TAP_EXIT1_IR  : TAP_SHIFT_IR;
            TAP_EXIT1_IR:  tap_next = tms ? TAP_UPDATE_IR : TAP_PAUSE_IR;
            TAP_PAUSE_IR:  tap_next = tms ? TAP_EXIT2_IR  : TAP_PAUSE_IR;
            TAP_EXIT2_IR:  tap_next = tms ? TAP_UPDATE_IR : TAP_SHIFT_IR;
            TAP_UPDATE_IR: tap_next = tms ? TAP_SEL_DR    : TAP_RTI;
            default:       tap_next = TAP_TLR;
        endcase
    end

    always_ff @(posedge tck or negedge trst_n) begin
        if (!trst_n) begin
            tap_state  <= TAP_TLR;
            ir_shift   <= IR_IDCODE;
            ir_reg     <= IR_IDCODE;
            dr_shift   <= SILICON_IDCODE;
            bypass_reg <= 1'b0;
        end else begin
            tap_state <= tap_next;

            if (tap_state == TAP_TLR) begin
                ir_reg <= IR_IDCODE;
            end else if (tap_state == TAP_CAP_IR) begin
                ir_shift <= 4'b0001;
            end else if (tap_state == TAP_SHIFT_IR) begin
                ir_shift <= {tdi, ir_shift[3:1]};
            end else if (tap_state == TAP_UPDATE_IR) begin
                ir_reg <= ir_shift;
            end

            if (tap_state == TAP_CAP_DR) begin
                case (ir_reg)
                    IR_IDCODE:   dr_shift   <= SILICON_IDCODE;
                    IR_PMU_READ: dr_shift   <= pmu_mux_val;
                    IR_EXTEST:   dr_shift   <= {28'd0, dft_scan_reg};
                    default:     bypass_reg <= 1'b0;
                endcase
            end else if (tap_state == TAP_SHIFT_DR) begin
                if (ir_reg == IR_BYPASS)
                    bypass_reg <= tdi;
                else
                    dr_shift <= {tdi, dr_shift[31:1]};
            end
        end
    end

    assign tdo = (tap_state == TAP_SHIFT_IR) ? ir_shift[0] :
                 (ir_reg == IR_BYPASS)       ? bypass_reg  :
                                               dr_shift[0];

endmodule
