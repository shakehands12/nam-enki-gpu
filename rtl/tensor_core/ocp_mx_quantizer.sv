// =============================================================================
// ENKI-1/ENKI-2 (NAM) Transformer Engine v2 Hardware OCP MXFP4 Dynamic Quantizer
// with Signature Multiplier-Free H32 Hadamard + E8M0 Half-Scale (`TE.QUANT.HAD`)
// File: rtl/tensor_core/ocp_mx_quantizer.sv
//
// Phase 7 Timing-Closed Architecture (Target Yosys ltp -noff < 80, down from 308):
//   - Stage 1: Input 32-lane amax tree (split/balanced)
//   - Stage 2: Q4.11 block-FP alignment (registered before fwht_h32_unit)
//   - Stage 3-4: Multiplier-free 5-stage H32 Walsh-Hadamard unit (2 cycles)
//   - Stage 5: Convert FWHT Q4.11 back to FP32 & select active vector
//   - Stage 6: Active 32-lane amax tree + E8M0 full/half scale computation
//   - Stage 7: Parallel 32-lane E2M1 RNE quantize (full + half) & L1 errors
//   - Stage 8: Balanced binary L1 error adder tree levels 1-3 (32 -> 4)
//   - Stage 9: Final binary adder tree (4 -> 1) + scale/half-scale select
// Uniform 9-stage pipeline latency across all modes.
// =============================================================================
`timescale 1ns/1ps

module ocp_mx_quantizer #(
    parameter int BLOCK_SIZE = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,

    input  logic                     in_valid,
    input  logic [BLOCK_SIZE*32-1:0] vec_fp32,
    input  logic                     hadamard_en,
    input  logic                     half_scale_en,

    output logic                     out_valid,
    output logic [BLOCK_SIZE*4-1:0]  vec_mxfp4,
    output logic [7:0]               scale_e8m0,
    output logic [31:0]              amax_fp32,
    output logic                     half_scale_chosen
);

    // -------------------------------------------------------------------------
    // Helper Functions
    // -------------------------------------------------------------------------
    function automatic logic [30:0] abs_max(input logic [30:0] a, input logic [30:0] b);
        begin
            abs_max = (a >= b) ? a : b;
        end
    endfunction

    function automatic logic [15:0] fp32_to_q4_11(
        input logic [31:0] val,
        input logic [7:0]  base_exp
    );
        logic        sign;
        logic [7:0]  exp_in;
        logic [11:0] mant12;
        logic [7:0]  ediff;
        logic [15:0] mag;
        begin
            sign   = val[31];
            exp_in = val[30:23];
            if (exp_in == 8'd0 || base_exp == 8'd0) begin
                fp32_to_q4_11 = 16'd0;
            end else begin
                mant12 = {1'b1, val[22:12]};
                ediff  = (base_exp >= exp_in) ? (base_exp - exp_in) : 8'd0;
                mag    = (ediff >= 8'd12) ? 16'd0 : ({4'd0, mant12} >> ediff[3:0]);
                fp32_to_q4_11 = sign ? (~mag + 16'd1) : mag;
            end
        end
    endfunction

    function automatic logic [31:0] q4_11_to_fp32(
        input logic [15:0] qval,
        input logic [7:0]  base_exp
    );
        logic        sign;
        logic [15:0] mag;
        logic [3:0]  msb_pos;
        logic        found;
        int          k;
        logic [15:0] norm;
        logic signed [10:0] fp_exp;
        begin
            if (qval == 16'd0 || base_exp == 8'd0) begin
                q4_11_to_fp32 = 32'd0;
            end else begin
                sign = qval[15];
                mag  = sign ? (~qval + 16'd1) : qval;
                msb_pos = 4'd0;
                found   = 1'b0;
                for (k = 15; k >= 0; k = k - 1) begin
                    if (!found && mag[k]) begin
                        msb_pos = k[3:0];
                        found   = 1'b1;
                    end
                end
                fp_exp = $signed({3'b000, base_exp}) + $signed({7'd0, msb_pos}) - 11'sd8;
                norm   = mag << (4'd15 - msb_pos);
                if (fp_exp <= 11'sd0)
                    q4_11_to_fp32 = {sign, 31'd0};
                else if (fp_exp >= 11'sd255)
                    q4_11_to_fp32 = {sign, 8'hFF, 23'd0};
                else
                    q4_11_to_fp32 = {sign, fp_exp[7:0], norm[14:0], 8'd0};
            end
        end
    endfunction

    function automatic logic [3:0] fp32_to_e2m1_rne(
        input logic [31:0] val,
        input logic [7:0]  scale_exp
    );
        logic        sign;
        logic [7:0]  exp_in;
        logic [22:0] mant_in;
        logic signed [10:0] exp_adj;
        logic [30:0] scaled_mag;
        logic [2:0]  q_mag;
        begin
            sign    = val[31];
            exp_in  = val[30:23];
            mant_in = val[22:0];
            if (exp_in == 8'd0) begin
                q_mag = 3'b000;
            end else begin
                exp_adj = $signed({3'b000, exp_in}) - ($signed({3'b000, scale_exp}) - 11'sd127);
                if (exp_adj <= 11'sd0) begin
                    q_mag = 3'b000;
                end else if (exp_adj >= 11'sd255) begin
                    q_mag = 3'b111;
                end else begin
                    scaled_mag = {exp_adj[7:0], mant_in};
                    if (scaled_mag <= 31'h3E80_0000)       q_mag = 3'b000;
                    else if (scaled_mag < 31'h3F40_0000)   q_mag = 3'b001;
                    else if (scaled_mag <= 31'h3FA0_0000)  q_mag = 3'b010;
                    else if (scaled_mag < 31'h3FE0_0000)   q_mag = 3'b011;
                    else if (scaled_mag <= 31'h4020_0000)  q_mag = 3'b100;
                    else if (scaled_mag < 31'h4060_0000)   q_mag = 3'b101;
                    else if (scaled_mag <= 31'h40A0_0000)  q_mag = 3'b110;
                    else                                   q_mag = 3'b111;
                end
            end
            fp32_to_e2m1_rne = {sign, q_mag};
        end
    endfunction

    function automatic logic [7:0] lane_l1_err(
        input logic [31:0] val,
        input logic [3:0]  q_e2m1,
        input logic        is_half,
        input logic [7:0]  ref_scale_exp
    );
        logic [7:0]  val_q4_4, rec_q4_4, exp_in, e2m1_q4_4;
        logic signed [10:0] ediff;
        begin
            exp_in = val[30:23];
            if (exp_in == 8'd0) begin
                val_q4_4 = 8'd0;
            end else begin
                ediff = $signed({3'b000, exp_in}) - $signed({3'b000, ref_scale_exp});
                if (ediff <= -11'sd5)
                    val_q4_4 = 8'd0;
                else if (ediff >= 11'sd4)
                    val_q4_4 = 8'd255;
                else if (ediff >= 11'sd0)
                    val_q4_4 = ({3'd0, 1'b1, val[22:19]} << ediff[2:0]);
                else
                    val_q4_4 = ({3'd0, 1'b1, val[22:19]} >> (-ediff[2:0]));
            end

            case (q_e2m1[2:0])
                3'b000: e2m1_q4_4 = 8'd0;
                3'b001: e2m1_q4_4 = 8'd8;
                3'b010: e2m1_q4_4 = 8'd16;
                3'b011: e2m1_q4_4 = 8'd24;
                3'b100: e2m1_q4_4 = 8'd32;
                3'b101: e2m1_q4_4 = 8'd48;
                3'b110: e2m1_q4_4 = 8'd64;
                default: e2m1_q4_4 = 8'd96;
            endcase

            rec_q4_4 = is_half ? (e2m1_q4_4 >> 1) : e2m1_q4_4;
            lane_l1_err = (val_q4_4 >= rec_q4_4) ? (val_q4_4 - rec_q4_4) : (rec_q4_4 - val_q4_4);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1a / 1b: Split Input Amax Tree (32 -> 8, then 8 -> 1) for LTP < 65
    // -------------------------------------------------------------------------
    logic [16*31-1:0] lvl1;
    logic [8*31-1:0]  lvl2;

    genvar k1, k2;
    generate
        for (k1 = 0; k1 < 16; k1 = k1 + 1) begin : gen_in_l1
            assign lvl1[k1*31 +: 31] = abs_max(vec_fp32[(2*k1)*32 +: 31], vec_fp32[(2*k1+1)*32 +: 31]);
        end
        for (k2 = 0; k2 < 8; k2 = k2 + 1) begin : gen_in_l2
            assign lvl2[k2*31 +: 31] = abs_max(lvl1[(2*k2)*31 +: 31], lvl1[(2*k2+1)*31 +: 31]);
        end
    endgenerate

    logic                     s1a_valid, s1a_had, s1a_hs;
    logic [8*31-1:0]          s1a_lvl2;
    logic [BLOCK_SIZE*32-1:0] s1a_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1a_valid <= 1'b0; s1a_had <= 1'b0; s1a_hs <= 1'b0; s1a_lvl2 <= '0; s1a_vec <= '0;
        end else begin
            s1a_valid <= in_valid; s1a_had <= hadamard_en; s1a_hs <= half_scale_en;
            s1a_lvl2  <= lvl2;     s1a_vec <= vec_fp32;
        end
    end

    logic [4*31-1:0]  lvl3;
    logic [2*31-1:0]  lvl4;
    logic [30:0]      amax_in_c;

    genvar k3;
    generate
        for (k3 = 0; k3 < 4; k3 = k3 + 1) begin : gen_in_l3
            assign lvl3[k3*31 +: 31] = abs_max(s1a_lvl2[(2*k3)*31 +: 31], s1a_lvl2[(2*k3+1)*31 +: 31]);
        end
    endgenerate
    assign lvl4[0*31 +: 31] = abs_max(lvl3[0*31 +: 31], lvl3[1*31 +: 31]);
    assign lvl4[1*31 +: 31] = abs_max(lvl3[2*31 +: 31], lvl3[3*31 +: 31]);
    assign amax_in_c        = abs_max(lvl4[0*31 +: 31], lvl4[1*31 +: 31]);

    logic                     s1_valid, s1_had, s1_hs;
    logic [30:0]              s1_amax;
    logic [BLOCK_SIZE*32-1:0] s1_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0; s1_had <= 1'b0; s1_hs <= 1'b0; s1_amax <= 31'd0; s1_vec <= '0;
        end else begin
            s1_valid <= s1a_valid; s1_had <= s1a_had; s1_hs <= s1a_hs;
            s1_amax  <= amax_in_c; s1_vec <= s1a_vec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Align 32 FP32 Lanes to Q4.11 (Registered before FWHT)
    // -------------------------------------------------------------------------
    logic [BLOCK_SIZE*16-1:0] c2_q4_11;
    genvar ga;
    generate
        for (ga = 0; ga < BLOCK_SIZE; ga = ga + 1) begin : gen_align_q4_11
            assign c2_q4_11[ga*16 +: 16] = fp32_to_q4_11(s1_vec[ga*32 +: 32], s1_amax[30:23]);
        end
    endgenerate

    logic                     s2_valid, s2_had, s2_hs;
    logic [30:0]              s2_amax;
    logic [BLOCK_SIZE*32-1:0] s2_vec;
    logic [BLOCK_SIZE*16-1:0] s2_q4_11;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0; s2_had <= 1'b0; s2_hs <= 1'b0; s2_amax <= 31'd0;
            s2_vec <= '0; s2_q4_11 <= '0;
        end else begin
            s2_valid <= s1_valid; s2_had <= s1_had; s2_hs <= s1_hs;
            s2_amax  <= s1_amax;  s2_vec <= s1_vec; s2_q4_11 <= c2_q4_11;
        end
    end

    // -------------------------------------------------------------------------
    // Stages 3 & 4: Multiplier-Free H32 Hadamard Pipeline (2 cycles, LTP=38)
    // -------------------------------------------------------------------------
    logic                     fwht_out_valid;
    logic [BLOCK_SIZE*16-1:0] fwht_out_vec;

    fwht_h32_unit #(.WIDTH(16)) u_fwht_h32 (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (s2_valid && s2_had),
        .in_vec    (s2_q4_11),
        .out_valid (fwht_out_valid),
        .out_vec   (fwht_out_vec)
    );

    logic                     s3_valid, s3_had, s3_hs;
    logic [30:0]              s3_amax;
    logic [BLOCK_SIZE*32-1:0] s3_vec;

    logic                     s4_valid, s4_had, s4_hs;
    logic [30:0]              s4_amax;
    logic [BLOCK_SIZE*32-1:0] s4_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_valid <= 1'b0; s3_had <= 1'b0; s3_hs <= 1'b0; s3_amax <= 31'd0; s3_vec <= '0;
            s4_valid <= 1'b0; s4_had <= 1'b0; s4_hs <= 1'b0; s4_amax <= 31'd0; s4_vec <= '0;
        end else begin
            s3_valid <= s2_valid; s3_had <= s2_had; s3_hs <= s2_hs; s3_amax <= s2_amax; s3_vec <= s2_vec;
            s4_valid <= s3_valid; s4_had <= s3_had; s4_hs <= s3_hs; s4_amax <= s3_amax; s4_vec <= s3_vec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 5: Convert FWHT Q4.11 -> FP32 & Register Active Vector
    // -------------------------------------------------------------------------
    logic [BLOCK_SIZE*32-1:0] c5_had_fp32;
    genvar gh;
    generate
        for (gh = 0; gh < BLOCK_SIZE; gh = gh + 1) begin : gen_had_to_fp32
            assign c5_had_fp32[gh*32 +: 32] = q4_11_to_fp32(fwht_out_vec[gh*16 +: 16], s4_amax[30:23]);
        end
    endgenerate

    logic                     s5_valid, s5_hs;
    logic [BLOCK_SIZE*32-1:0] s5_act_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s5_valid <= 1'b0; s5_hs <= 1'b0; s5_act_vec <= '0;
        end else begin
            s5_valid   <= s4_valid;
            s5_hs      <= s4_hs;
            s5_act_vec <= s4_had ? c5_had_fp32 : s4_vec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 6a / 6b: Split Active Amax Tree (32 -> 8, then 8 -> 1 + E8M0 Scale)
    // -------------------------------------------------------------------------
    logic [16*31-1:0] h_l1;
    logic [8*31-1:0]  h_l2;

    genvar hk1, hk2;
    generate
        for (hk1 = 0; hk1 < 16; hk1 = hk1 + 1) begin : gen_act_l1
            assign h_l1[hk1*31 +: 31] = abs_max(s5_act_vec[(2*hk1)*32 +: 31], s5_act_vec[(2*hk1+1)*32 +: 31]);
        end
        for (hk2 = 0; hk2 < 8; hk2 = hk2 + 1) begin : gen_act_l2
            assign h_l2[hk2*31 +: 31] = abs_max(h_l1[(2*hk2)*31 +: 31], h_l1[(2*hk2+1)*31 +: 31]);
        end
    endgenerate

    logic                     s6a_valid, s6a_hs;
    logic [8*31-1:0]          s6a_hl2;
    logic [BLOCK_SIZE*32-1:0] s6a_act_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s6a_valid <= 1'b0; s6a_hs <= 1'b0; s6a_hl2 <= '0; s6a_act_vec <= '0;
        end else begin
            s6a_valid <= s5_valid; s6a_hs <= s5_hs; s6a_hl2 <= h_l2; s6a_act_vec <= s5_act_vec;
        end
    end

    logic [4*31-1:0]  h_l3;
    logic [2*31-1:0]  h_l4;
    logic [30:0]      c6_amax;

    genvar hk3;
    generate
        for (hk3 = 0; hk3 < 4; hk3 = hk3 + 1) begin : gen_act_l3
            assign h_l3[hk3*31 +: 31] = abs_max(s6a_hl2[(2*hk3)*31 +: 31], s6a_hl2[(2*hk3+1)*31 +: 31]);
        end
    endgenerate
    assign h_l4[0*31 +: 31] = abs_max(h_l3[0*31 +: 31], h_l3[1*31 +: 31]);
    assign h_l4[1*31 +: 31] = abs_max(h_l3[2*31 +: 31], h_l3[3*31 +: 31]);
    assign c6_amax          = abs_max(h_l4[0*31 +: 31], h_l4[1*31 +: 31]);

    wire [7:0]        c6_exp       = c6_amax[30:23];
    wire signed [9:0] c6_sc_raw    = $signed({2'b00, c6_exp}) - 10'sd2;
    wire [7:0]        c6_sc_full   = (c6_exp == 8'd0) ? 8'd127 :
                                     (c6_sc_raw < 10'sd1) ? 8'd1 :
                                     (c6_sc_raw > 10'sd254) ? 8'd254 : c6_sc_raw[7:0];
    wire [7:0]        c6_sc_half   = (c6_sc_full > 8'd1) ? (c6_sc_full - 8'd1) : 8'd1;

    logic                     s6_valid, s6_hs;
    logic [30:0]              s6_amax;
    logic [7:0]               s6_sc_full, s6_sc_half;
    logic [BLOCK_SIZE*32-1:0] s6_act_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s6_valid <= 1'b0; s6_hs <= 1'b0; s6_amax <= 31'd0;
            s6_sc_full <= 8'd127; s6_sc_half <= 8'd127; s6_act_vec <= '0;
        end else begin
            s6_valid   <= s6a_valid;
            s6_hs      <= s6a_hs;
            s6_amax    <= c6_amax;
            s6_sc_full <= c6_sc_full;
            s6_sc_half <= c6_sc_half;
            s6_act_vec <= s6a_act_vec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 7a: Parallel 32-Lane RNE Quantization (Full + Half)
    // Stage 7b: Parallel 32-Lane L1 Error Computation (decoupled for LTP < 60)
    // -------------------------------------------------------------------------
    logic [BLOCK_SIZE*4-1:0] c7a_q_full, c7a_q_half;

    genvar gq;
    generate
        for (gq = 0; gq < BLOCK_SIZE; gq = gq + 1) begin : gen_quant_dual
            assign c7a_q_full[gq*4 +: 4] = fp32_to_e2m1_rne(s6_act_vec[gq*32 +: 32], s6_sc_full);
            assign c7a_q_half[gq*4 +: 4] = fp32_to_e2m1_rne(s6_act_vec[gq*32 +: 32], s6_sc_half);
        end
    endgenerate

    logic                     s7a_valid, s7a_hs;
    logic [30:0]              s7a_amax;
    logic [7:0]               s7a_sc_full, s7a_sc_half;
    logic [BLOCK_SIZE*4-1:0]  s7a_q_full, s7a_q_half;
    logic [BLOCK_SIZE*32-1:0] s7a_act_vec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s7a_valid <= 1'b0; s7a_hs <= 1'b0; s7a_amax <= 31'd0;
            s7a_sc_full <= 8'd127; s7a_sc_half <= 8'd127;
            s7a_q_full <= '0; s7a_q_half <= '0; s7a_act_vec <= '0;
        end else begin
            s7a_valid   <= s6_valid;   s7a_hs <= s6_hs; s7a_amax <= s6_amax;
            s7a_sc_full <= s6_sc_full; s7a_sc_half <= s6_sc_half;
            s7a_q_full  <= c7a_q_full; s7a_q_half <= c7a_q_half;
            s7a_act_vec <= s6_act_vec;
        end
    end

    logic [BLOCK_SIZE*8-1:0] c7_ef, c7_eh;
    genvar ge;
    generate
        for (ge = 0; ge < BLOCK_SIZE; ge = ge + 1) begin : gen_err_dual
            assign c7_ef[ge*8 +: 8] = lane_l1_err(s7a_act_vec[ge*32 +: 32], s7a_q_full[ge*4 +: 4], 1'b0, s7a_sc_full);
            assign c7_eh[ge*8 +: 8] = lane_l1_err(s7a_act_vec[ge*32 +: 32], s7a_q_half[ge*4 +: 4], 1'b1, s7a_sc_full);
        end
    endgenerate

    logic                    s7_valid, s7_hs;
    logic [30:0]             s7_amax;
    logic [7:0]              s7_sc_full, s7_sc_half;
    logic [BLOCK_SIZE*4-1:0] s7_q_full, s7_q_half;
    logic [BLOCK_SIZE*8-1:0] s7_ef, s7_eh;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s7_valid <= 1'b0; s7_hs <= 1'b0; s7_amax <= 31'd0;
            s7_sc_full <= 8'd127; s7_sc_half <= 8'd127;
            s7_q_full <= '0; s7_q_half <= '0; s7_ef <= '0; s7_eh <= '0;
        end else begin
            s7_valid   <= s7a_valid;   s7_hs <= s7a_hs; s7_amax <= s7a_amax;
            s7_sc_full <= s7a_sc_full; s7_sc_half <= s7a_sc_half;
            s7_q_full  <= s7a_q_full;  s7_q_half <= s7a_q_half;
            s7_ef      <= c7_ef;       s7_eh <= c7_eh;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 8: Balanced Binary L1 Error Adder Tree Levels 1-3 (32 -> 16 -> 8 -> 4)
    // -------------------------------------------------------------------------
    logic [16*9-1:0]  ef_l1, eh_l1;
    logic [8*10-1:0]  ef_l2, eh_l2;
    logic [4*11-1:0]  ef_l3, eh_l3;

    genvar e1, e2, e3;
    generate
        for (e1 = 0; e1 < 16; e1 = e1 + 1) begin : gen_err_l1
            assign ef_l1[e1*9 +: 9] = {1'b0, s7_ef[(2*e1)*8 +: 8]} + {1'b0, s7_ef[(2*e1+1)*8 +: 8]};
            assign eh_l1[e1*9 +: 9] = {1'b0, s7_eh[(2*e1)*8 +: 8]} + {1'b0, s7_eh[(2*e1+1)*8 +: 8]};
        end
        for (e2 = 0; e2 < 8; e2 = e2 + 1) begin : gen_err_l2
            assign ef_l2[e2*10 +: 10] = {1'b0, ef_l1[(2*e2)*9 +: 9]} + {1'b0, ef_l1[(2*e2+1)*9 +: 9]};
            assign eh_l2[e2*10 +: 10] = {1'b0, eh_l1[(2*e2)*9 +: 9]} + {1'b0, eh_l1[(2*e2+1)*9 +: 9]};
        end
        for (e3 = 0; e3 < 4; e3 = e3 + 1) begin : gen_err_l3
            assign ef_l3[e3*11 +: 11] = {1'b0, ef_l2[(2*e3)*10 +: 10]} + {1'b0, ef_l2[(2*e3+1)*10 +: 10]};
            assign eh_l3[e3*11 +: 11] = {1'b0, eh_l2[(2*e3)*10 +: 10]} + {1'b0, eh_l2[(2*e3+1)*10 +: 10]};
        end
    endgenerate

    logic                    s8_valid, s8_hs;
    logic [30:0]             s8_amax;
    logic [7:0]              s8_sc_full, s8_sc_half;
    logic [BLOCK_SIZE*4-1:0] s8_q_full, s8_q_half;
    logic [4*11-1:0]         s8_ef4, s8_eh4;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s8_valid <= 1'b0; s8_hs <= 1'b0; s8_amax <= 31'd0;
            s8_sc_full <= 8'd127; s8_sc_half <= 8'd127;
            s8_q_full <= '0; s8_q_half <= '0; s8_ef4 <= '0; s8_eh4 <= '0;
        end else begin
            s8_valid   <= s7_valid;   s8_hs <= s7_hs; s8_amax <= s7_amax;
            s8_sc_full <= s7_sc_full; s8_sc_half <= s7_sc_half;
            s8_q_full  <= s7_q_full;  s8_q_half <= s7_q_half;
            s8_ef4     <= ef_l3;      s8_eh4 <= eh_l3;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 9: Final Binary Reduction (4 -> 2 -> 1) & Scale / Half-Scale Pick
    // -------------------------------------------------------------------------
    wire [11:0] ef_l4_0 = {1'b0, s8_ef4[0*11 +: 11]} + {1'b0, s8_ef4[1*11 +: 11]};
    wire [11:0] ef_l4_1 = {1'b0, s8_ef4[2*11 +: 11]} + {1'b0, s8_ef4[3*11 +: 11]};
    wire [12:0] total_err_full = {1'b0, ef_l4_0} + {1'b0, ef_l4_1};

    wire [11:0] eh_l4_0 = {1'b0, s8_eh4[0*11 +: 11]} + {1'b0, s8_eh4[1*11 +: 11]};
    wire [11:0] eh_l4_1 = {1'b0, s8_eh4[2*11 +: 11]} + {1'b0, s8_eh4[3*11 +: 11]};
    wire [12:0] total_err_half = {1'b0, eh_l4_0} + {1'b0, eh_l4_1};

    wire pick_half = s8_hs && (s8_amax[30:23] != 8'd0) && (total_err_half < total_err_full);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid         <= 1'b0;
            vec_mxfp4         <= '0;
            scale_e8m0        <= 8'd127;
            amax_fp32         <= 32'd0;
            half_scale_chosen <= 1'b0;
        end else begin
            out_valid         <= s8_valid;
            vec_mxfp4         <= pick_half ? s8_q_half : s8_q_full;
            scale_e8m0        <= pick_half ? s8_sc_half : s8_sc_full;
            amax_fp32         <= {1'b0, s8_amax};
            half_scale_chosen <= pick_half;
        end
    end

endmodule
