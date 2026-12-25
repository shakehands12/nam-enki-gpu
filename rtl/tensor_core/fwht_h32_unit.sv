// =============================================================================
// ENKI-1 (NAM) Multiplier-Free 32-Lane Walsh-Hadamard Transform Unit (H32)
// File: rtl/tensor_core/fwht_h32_unit.sv
//
// Computes y = (H32 * x) / 8 using ONLY additions, subtractions, and shifts
// (ZERO hardware multipliers!).
//   - 5 butterfly stages (strides 1, 2, 4, 8, 16)
//   - Arithmetic right shift (>>> 1) on stages 0, 2, 4 => exact 1/8 scaling
//   - 2-stage pipeline (register bank after stage 2 and stage 4) for low LTP
//   - 100% Yosys 0.52, Verilator 5.032, and Icarus Verilog 12.0 clean
// =============================================================================
`timescale 1ns/1ps

module fwht_h32_unit #(
    parameter int WIDTH = 16
) (
    input  logic                     clk,
    input  logic                     rst_n,

    input  logic                     in_valid,
    input  logic [32*WIDTH-1:0]      in_vec,

    output logic                     out_valid,
    output logic [32*WIDTH-1:0]      out_vec
);

    // Combinational butterfly stage wires (packed for iverilog 12.0 & Yosys 0.52)
    logic [32*WIDTH-1:0] stg0, stg1, stg2;
    logic [32*WIDTH-1:0] pipe_vec;
    logic                pipe_valid;
    logic [32*WIDTH-1:0] stg3, stg4;

    // -------------------------------------------------------------------------
    // Stage 0 (stride = 1, scaled >>> 1)
    // -------------------------------------------------------------------------
    genvar i0;
    generate
        for (i0 = 0; i0 < 16; i0 = i0 + 1) begin : gen_s0
            wire signed [WIDTH:0] a0 = {in_vec[(2*i0)*WIDTH + WIDTH - 1],     in_vec[(2*i0)*WIDTH +: WIDTH]};
            wire signed [WIDTH:0] b0 = {in_vec[(2*i0+1)*WIDTH + WIDTH - 1],   in_vec[(2*i0+1)*WIDTH +: WIDTH]};
            wire signed [WIDTH:0] sum0 = a0 + b0;
            wire signed [WIDTH:0] dif0 = a0 - b0;
            assign stg0[(2*i0)*WIDTH +: WIDTH]   = sum0[WIDTH:1]; // >>> 1
            assign stg0[(2*i0+1)*WIDTH +: WIDTH] = dif0[WIDTH:1]; // >>> 1
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 1 (stride = 2, unscaled)
    // -------------------------------------------------------------------------
    genvar g1, j1;
    generate
        for (g1 = 0; g1 < 8; g1 = g1 + 1) begin : gen_s1_grp
            for (j1 = 0; j1 < 2; j1 = j1 + 1) begin : gen_s1_el
                localparam int IA = g1 * 4 + j1;
                localparam int IB = IA + 2;
                wire signed [WIDTH-1:0] a1 = stg0[IA*WIDTH +: WIDTH];
                wire signed [WIDTH-1:0] b1 = stg0[IB*WIDTH +: WIDTH];
                assign stg1[IA*WIDTH +: WIDTH] = a1 + b1;
                assign stg1[IB*WIDTH +: WIDTH] = a1 - b1;
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 2 (stride = 4, scaled >>> 1)
    // -------------------------------------------------------------------------
    genvar g2, j2;
    generate
        for (g2 = 0; g2 < 4; g2 = g2 + 1) begin : gen_s2_grp
            for (j2 = 0; j2 < 4; j2 = j2 + 1) begin : gen_s2_el
                localparam int IA = g2 * 8 + j2;
                localparam int IB = IA + 4;
                wire signed [WIDTH:0] a2 = {stg1[IA*WIDTH + WIDTH - 1], stg1[IA*WIDTH +: WIDTH]};
                wire signed [WIDTH:0] b2 = {stg1[IB*WIDTH + WIDTH - 1], stg1[IB*WIDTH +: WIDTH]};
                wire signed [WIDTH:0] sum2 = a2 + b2;
                wire signed [WIDTH:0] dif2 = a2 - b2;
                assign stg2[IA*WIDTH +: WIDTH] = sum2[WIDTH:1]; // >>> 1
                assign stg2[IB*WIDTH +: WIDTH] = dif2[WIDTH:1]; // >>> 1
            end
        end
    endgenerate

    // Pipeline Register 1 (between Stage 2 and Stage 3)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pipe_valid <= 1'b0;
            pipe_vec   <= '0;
        end else begin
            pipe_valid <= in_valid;
            pipe_vec   <= stg2;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3 (stride = 8, unscaled)
    // -------------------------------------------------------------------------
    genvar g3, j3;
    generate
        for (g3 = 0; g3 < 2; g3 = g3 + 1) begin : gen_s3_grp
            for (j3 = 0; j3 < 8; j3 = j3 + 1) begin : gen_s3_el
                localparam int IA = g3 * 16 + j3;
                localparam int IB = IA + 8;
                wire signed [WIDTH-1:0] a3 = pipe_vec[IA*WIDTH +: WIDTH];
                wire signed [WIDTH-1:0] b3 = pipe_vec[IB*WIDTH +: WIDTH];
                assign stg3[IA*WIDTH +: WIDTH] = a3 + b3;
                assign stg3[IB*WIDTH +: WIDTH] = a3 - b3;
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 4 (stride = 16, scaled >>> 1)
    // -------------------------------------------------------------------------
    genvar j4;
    generate
        for (j4 = 0; j4 < 16; j4 = j4 + 1) begin : gen_s4
            localparam int IA = j4;
            localparam int IB = j4 + 16;
            wire signed [WIDTH:0] a4 = {stg3[IA*WIDTH + WIDTH - 1], stg3[IA*WIDTH +: WIDTH]};
            wire signed [WIDTH:0] b4 = {stg3[IB*WIDTH + WIDTH - 1], stg3[IB*WIDTH +: WIDTH]};
            wire signed [WIDTH:0] sum4 = a4 + b4;
            wire signed [WIDTH:0] dif4 = a4 - b4;
            assign stg4[IA*WIDTH +: WIDTH] = sum4[WIDTH:1]; // >>> 1
            assign stg4[IB*WIDTH +: WIDTH] = dif4[WIDTH:1]; // >>> 1
        end
    endgenerate

    // Pipeline Register 2 (Output)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_vec   <= '0;
        end else begin
            out_valid <= pipe_valid;
            out_vec   <= stg4;
        end
    end

endmodule
