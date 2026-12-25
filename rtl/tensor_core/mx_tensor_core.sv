// =============================================================================
// ENKI-1 (NAM) 5th-Gen Tensor Core - 8-Stage Pipelined Block-FP MX MMA Unit
// File: rtl/tensor_core/mx_tensor_core.sv
//
// Phase 6 Timing-Closed Architecture (Target Yosys ltp -noff < 100):
//   - Replaces chained combinational FP32 adders & 24x24 multipliers with a
//     true Blackwell-class 8-stage Block-Floating-Point (Kulisch-style) pipeline:
//       Stage 1: Format decode (E2M1/E4M3/BF16 -> {s, e8, m8}) + 8x8 mant mul
//       Stage 2: 32-lane 8-bit max product exponent tree
//       Stage 3: Align 32 lane products to common max_exp -> signed 24-bit fixed
//       Stage 4: Signed fixed-point adder tree levels 1-2 (32 -> 16 -> 8)
//       Stage 5: Signed fixed-point adder tree levels 3-5 (8 -> 4 -> 2 -> 1)
//       Stage 6: 29-bit abs + CLZ normalize + E8M0 block scale application
//       Stage 7: FP32 accumulation align & 28-bit add/sub
//       Stage 8: Final CLZ normalize + IEEE-754 pack + TE v2 dynamic amax/scale
// =============================================================================
`timescale 1ns/1ps

module mx_tensor_core #(
    parameter int VEC_LEN = 32 // Matches specs/enki1_config.yaml mx_block_size = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Control & mode
    input  logic                     in_valid,
    input  logic [1:0]               prec_mode,      // enki_pkg::prec_mode_e
    input  logic                     sparse_2_4_en,  // 1: enable 2:4 structured sparsity mask
    input  logic [VEC_LEN-1:0]       sparse_mask,    // 1 bit per lane (active when sparse_2_4_en=1)
    input  logic [3:0]               tag_in,         // Warp/instruction tag propagated to output

    // Input operand vectors (16-bit per lane: [3:0]=FP4, [7:0]=FP8, [15:0]=BF16)
    input  logic [VEC_LEN*16-1:0]    vec_a,
    input  logic [VEC_LEN*16-1:0]    vec_b,

    // OCP MX shared E8M0 block exponents (bias=127; 8'd127 => scale = 1.0)
    input  logic [7:0]               scale_a_e8m0,
    input  logic [7:0]               scale_b_e8m0,

    // FP32 accumulator input
    input  logic [31:0]              acc_in_fp32,

    // Outputs (8-cycle pipeline latency)
    output logic                     out_valid,
    output logic [3:0]               tag_out,
    output logic [31:0]              acc_out_fp32,

    // Transformer Engine v2 dynamic scaling telemetry
    output logic [31:0]              te_amax_fp32,
    output logic [7:0]               te_next_scale_e8m0
);

    // -------------------------------------------------------------------------
    // Helper Functions: Decode E2M1 / E4M3 / BF16 to {sign[1], exp[8], mant[8]}
    // where mant[7] is implicit 1 (0 if zero). 17 bits total: {s, e[7:0], m[7:0]}
    // -------------------------------------------------------------------------
    function automatic logic [16:0] decode_lane(input logic [15:0] raw, input logic [1:0] pm);
        logic [31:0] fp;
        begin
            if (pm == enki_pkg::PREC_MXFP4)
                fp = enki_pkg::fp4_e2m1_to_fp32(raw[3:0]);
            else if (pm == enki_pkg::PREC_MXFP8)
                fp = enki_pkg::fp8_e4m3_to_fp32(raw[7:0]);
            else
                fp = enki_pkg::bf16_to_fp32(raw);

            if (fp[30:23] == 8'd0)
                decode_lane = {fp[31], 8'd0, 8'd0};
            else
                decode_lane = {fp[31], fp[30:23], 1'b1, fp[22:16]};
        end
    endfunction

    function automatic logic [7:0] u8_max(input logic [7:0] x, input logic [7:0] y);
        begin
            u8_max = (x >= y) ? x : y;
        end
    endfunction

    function automatic logic [4:0] clz29(input logic [28:0] v);
        logic [4:0] cnt;
        logic       found;
        int         idx;
        begin
            cnt   = 5'd29;
            found = 1'b0;
            for (idx = 28; idx >= 0; idx = idx - 1) begin
                if (!found && v[idx]) begin
                    cnt   = 5'd28 - idx[4:0];
                    found = 1'b1;
                end
            end
            clz29 = cnt;
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: Lane Decode & 8x8 Mantissa Multiply (LTP ~30)
    // -------------------------------------------------------------------------
    logic [VEC_LEN-1:0]     c1_sign, c1_zero;
    logic [VEC_LEN*8-1:0]   c1_exp;
    logic [VEC_LEN*16-1:0]  c1_pmant;

    genvar g1;
    generate
        for (g1 = 0; g1 < VEC_LEN; g1 = g1 + 1) begin : gen_s1_mul
            wire [16:0] da = decode_lane(vec_a[g1*16 +: 16], prec_mode);
            wire [16:0] db = decode_lane(vec_b[g1*16 +: 16], prec_mode);
            wire        z_lane = (da[15:8] == 8'd0) || (db[15:8] == 8'd0) ||
                                 (sparse_2_4_en && !sparse_mask[g1]);
            wire [15:0] pm_raw = da[7:0] * db[7:0]; // 8x8 multiply!
            wire        ovf    = pm_raw[15];
            wire [15:0] pm_n   = ovf ? pm_raw : {pm_raw[14:0], 1'b0}; // bit 15 = 1
            wire signed [9:0] e_sum = $signed({2'b00, da[15:8]}) + $signed({2'b00, db[15:8]})
                                    - 10'sd127 + (ovf ? 10'sd1 : 10'sd0);

            assign c1_sign[g1]            = da[16] ^ db[16];
            assign c1_zero[g1]            = z_lane || (e_sum <= 10'sd0);
            assign c1_exp[g1*8 +: 8]      = (z_lane || e_sum <= 10'sd0) ? 8'd0 :
                                            (e_sum >= 10'sd254) ? 8'd254 : e_sum[7:0];
            assign c1_pmant[g1*16 +: 16]  = (z_lane || e_sum <= 10'sd0) ? 16'd0 : pm_n;
        end
    endgenerate

    logic                  s1_valid;
    logic [7:0]            s1_scale_a, s1_scale_b;
    logic [31:0]           s1_acc_in;
    logic [3:0]            s1_tag;
    logic [1:0]            s1_prec;
    logic [VEC_LEN-1:0]    s1_sign, s1_zero;
    logic [VEC_LEN*8-1:0]  s1_exp;
    logic [VEC_LEN*16-1:0] s1_pmant;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0; s1_scale_a <= 8'd127; s1_scale_b <= 8'd127;
            s1_acc_in <= 32'd0; s1_tag <= 4'd0; s1_prec <= enki_pkg::PREC_MXFP4;
            s1_sign <= '0; s1_zero <= '1; s1_exp <= '0; s1_pmant <= '0;
        end else begin
            s1_valid   <= in_valid;
            s1_scale_a <= (prec_mode == enki_pkg::PREC_BF16) ? 8'd127 : scale_a_e8m0;
            s1_scale_b <= (prec_mode == enki_pkg::PREC_BF16) ? 8'd127 : scale_b_e8m0;
            s1_acc_in  <= acc_in_fp32;
            s1_tag     <= tag_in;
            s1_prec    <= prec_mode;
            s1_sign    <= c1_sign;
            s1_zero    <= c1_zero;
            s1_exp     <= c1_exp;
            s1_pmant   <= c1_pmant;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: 32-Lane 8-bit Max Exponent Binary Tree (LTP ~35)
    // -------------------------------------------------------------------------
    logic [16*8-1:0] me_l1;
    logic [8*8-1:0]  me_l2;
    logic [4*8-1:0]  me_l3;
    logic [2*8-1:0]  me_l4;
    logic [7:0]      max_exp_c;

    genvar m1, m2, m3;
    generate
        for (m1 = 0; m1 < 16; m1 = m1 + 1) begin : gen_me1
            assign me_l1[m1*8 +: 8] = u8_max(s1_exp[(2*m1)*8 +: 8], s1_exp[(2*m1+1)*8 +: 8]);
        end
        for (m2 = 0; m2 < 8; m2 = m2 + 1) begin : gen_me2
            assign me_l2[m2*8 +: 8] = u8_max(me_l1[(2*m2)*8 +: 8], me_l1[(2*m2+1)*8 +: 8]);
        end
        for (m3 = 0; m3 < 4; m3 = m3 + 1) begin : gen_me3
            assign me_l3[m3*8 +: 8] = u8_max(me_l2[(2*m3)*8 +: 8], me_l2[(2*m3+1)*8 +: 8]);
        end
    endgenerate
    assign me_l4[0*8 +: 8] = u8_max(me_l3[0*8 +: 8], me_l3[1*8 +: 8]);
    assign me_l4[1*8 +: 8] = u8_max(me_l3[2*8 +: 8], me_l3[3*8 +: 8]);
    assign max_exp_c       = u8_max(me_l4[0*8 +: 8], me_l4[1*8 +: 8]);

    logic                  s2_valid;
    logic [7:0]            s2_scale_a, s2_scale_b, s2_max_exp;
    logic [31:0]           s2_acc_in;
    logic [3:0]            s2_tag;
    logic [1:0]            s2_prec;
    logic [VEC_LEN-1:0]    s2_sign, s2_zero;
    logic [VEC_LEN*8-1:0]  s2_exp;
    logic [VEC_LEN*16-1:0] s2_pmant;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0; s2_scale_a <= 8'd127; s2_scale_b <= 8'd127; s2_max_exp <= 8'd0;
            s2_acc_in <= 32'd0; s2_tag <= 4'd0; s2_prec <= enki_pkg::PREC_MXFP4;
            s2_sign <= '0; s2_zero <= '1; s2_exp <= '0; s2_pmant <= '0;
        end else begin
            s2_valid   <= s1_valid;
            s2_scale_a <= s1_scale_a;
            s2_scale_b <= s1_scale_b;
            s2_max_exp <= max_exp_c;
            s2_acc_in  <= s1_acc_in;
            s2_tag     <= s1_tag;
            s2_prec    <= s1_prec;
            s2_sign    <= s1_sign;
            s2_zero    <= s1_zero;
            s2_exp     <= s1_exp;
            s2_pmant   <= s1_pmant;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3: Align 32 Lane Products to s2_max_exp -> Signed 24-bit Fixed (Q2.21)
    // (bit 21 = 1.0 * 2^(s2_max_exp - 127))
    // -------------------------------------------------------------------------
    logic [VEC_LEN*24-1:0] c3_aligned;
    genvar g3;
    generate
        for (g3 = 0; g3 < VEC_LEN; g3 = g3 + 1) begin : gen_s3_align
            wire [7:0]  ediff = s2_max_exp - s2_exp[g3*8 +: 8];
            wire [21:0] m_ext = {s2_pmant[g3*16 +: 16], 6'd0};
            wire [21:0] m_sh  = (s2_zero[g3] || ediff >= 8'd22) ? 22'd0 : (m_ext >> ediff[4:0]);
            wire [23:0] u_val = {2'b00, m_sh};
            assign c3_aligned[g3*24 +: 24] = s2_sign[g3] ? (~u_val + 24'd1) : u_val;
        end
    endgenerate

    logic                  s3_valid;
    logic [7:0]            s3_scale_a, s3_scale_b, s3_max_exp;
    logic [31:0]           s3_acc_in;
    logic [3:0]            s3_tag;
    logic [1:0]            s3_prec;
    logic [VEC_LEN*24-1:0] s3_aligned;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_valid <= 1'b0; s3_scale_a <= 8'd127; s3_scale_b <= 8'd127; s3_max_exp <= 8'd0;
            s3_acc_in <= 32'd0; s3_tag <= 4'd0; s3_prec <= enki_pkg::PREC_MXFP4;
            s3_aligned <= '0;
        end else begin
            s3_valid   <= s2_valid;
            s3_scale_a <= s2_scale_a;
            s3_scale_b <= s2_scale_b;
            s3_max_exp <= s2_max_exp;
            s3_acc_in  <= s2_acc_in;
            s3_tag     <= s2_tag;
            s3_prec    <= s2_prec;
            s3_aligned <= c3_aligned;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 4: Signed Integer Adder Tree Levels 1-2 (32 -> 16 -> 8, 26-bit)
    // -------------------------------------------------------------------------
    logic [16*25-1:0] sum_l1;
    logic [8*26-1:0]  sum_l2;

    genvar a1, a2;
    generate
        for (a1 = 0; a1 < 16; a1 = a1 + 1) begin : gen_add_l1
            wire signed [24:0] x1 = {s3_aligned[(2*a1)*24 + 23],   s3_aligned[(2*a1)*24 +: 24]};
            wire signed [24:0] y1 = {s3_aligned[(2*a1+1)*24 + 23], s3_aligned[(2*a1+1)*24 +: 24]};
            assign sum_l1[a1*25 +: 25] = x1 + y1;
        end
        for (a2 = 0; a2 < 8; a2 = a2 + 1) begin : gen_add_l2
            wire signed [25:0] x2 = {sum_l1[(2*a2)*25 + 24],   sum_l1[(2*a2)*25 +: 25]};
            wire signed [25:0] y2 = {sum_l1[(2*a2+1)*25 + 24], sum_l1[(2*a2+1)*25 +: 25]};
            assign sum_l2[a2*26 +: 26] = x2 + y2;
        end
    endgenerate

    logic            s4_valid;
    logic [7:0]      s4_scale_a, s4_scale_b, s4_max_exp;
    logic [31:0]     s4_acc_in;
    logic [3:0]      s4_tag;
    logic [1:0]      s4_prec;
    logic [8*26-1:0] s4_sum;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_valid <= 1'b0; s4_scale_a <= 8'd127; s4_scale_b <= 8'd127; s4_max_exp <= 8'd0;
            s4_acc_in <= 32'd0; s4_tag <= 4'd0; s4_prec <= enki_pkg::PREC_MXFP4;
            s4_sum <= '0;
        end else begin
            s4_valid   <= s3_valid;
            s4_scale_a <= s3_scale_a;
            s4_scale_b <= s3_scale_b;
            s4_max_exp <= s3_max_exp;
            s4_acc_in  <= s3_acc_in;
            s4_tag     <= s3_tag;
            s4_prec    <= s3_prec;
            s4_sum     <= sum_l2;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 5: Signed Integer Adder Tree Levels 3-5 (8 -> 4 -> 2 -> 1, 29-bit)
    // -------------------------------------------------------------------------
    logic [4*27-1:0] sum_l3;
    logic [2*28-1:0] sum_l4;
    logic [28:0]     sum_l5;

    genvar a3, a4;
    generate
        for (a3 = 0; a3 < 4; a3 = a3 + 1) begin : gen_add_l3
            wire signed [26:0] x3 = {s4_sum[(2*a3)*26 + 25],   s4_sum[(2*a3)*26 +: 26]};
            wire signed [26:0] y3 = {s4_sum[(2*a3+1)*26 + 25], s4_sum[(2*a3+1)*26 +: 26]};
            assign sum_l3[a3*27 +: 27] = x3 + y3;
        end
        for (a4 = 0; a4 < 2; a4 = a4 + 1) begin : gen_add_l4
            wire signed [27:0] x4 = {sum_l3[(2*a4)*27 + 26],   sum_l3[(2*a4)*27 +: 27]};
            wire signed [27:0] y4 = {sum_l3[(2*a4+1)*27 + 26], sum_l3[(2*a4+1)*27 +: 27]};
            assign sum_l4[a4*28 +: 28] = x4 + y4;
        end
    endgenerate
    wire signed [28:0] x5 = {sum_l4[0*28 + 27], sum_l4[0*28 +: 28]};
    wire signed [28:0] y5 = {sum_l4[1*28 + 27], sum_l4[1*28 +: 28]};
    assign sum_l5 = x5 + y5;

    logic        s5_valid;
    logic [7:0]  s5_scale_a, s5_scale_b, s5_max_exp;
    logic [31:0] s5_acc_in;
    logic [3:0]  s5_tag;
    logic [1:0]  s5_prec;
    logic [28:0] s5_dot_signed;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s5_valid <= 1'b0; s5_scale_a <= 8'd127; s5_scale_b <= 8'd127; s5_max_exp <= 8'd0;
            s5_acc_in <= 32'd0; s5_tag <= 4'd0; s5_prec <= enki_pkg::PREC_MXFP4;
            s5_dot_signed <= 29'd0;
        end else begin
            s5_valid      <= s4_valid;
            s5_scale_a    <= s4_scale_a;
            s5_scale_b    <= s4_scale_b;
            s5_max_exp    <= s4_max_exp;
            s5_acc_in     <= s4_acc_in;
            s5_tag        <= s4_tag;
            s5_prec       <= s4_prec;
            s5_dot_signed <= sum_l5;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 6: 29-bit Abs + CLZ Normalize + E8M0 Shared Block Scale
    // -------------------------------------------------------------------------
    wire        dot_sign_c = s5_dot_signed[28];
    wire [28:0] dot_abs_c  = dot_sign_c ? (~s5_dot_signed + 29'd1) : s5_dot_signed;
    wire        dot_zero_c = (dot_abs_c == 29'd0) || (s5_max_exp == 8'd0);
    wire [4:0]  dot_lz_c   = clz29(dot_abs_c);
    wire [28:0] dot_norm_c = dot_abs_c << dot_lz_c; // bit 28 is leading 1
    // Bit 21 was 1.0 * 2^(s5_max_exp-127); leading 1 at bit (28 - dot_lz_c) => exp offset = 7 - dot_lz_c
    wire signed [10:0] dot_exp_c = $signed({3'b000, s5_max_exp}) + 11'sd7 - $signed({6'd0, dot_lz_c})
                                 + ($signed({3'b000, s5_scale_a}) - 11'sd127)
                                 + ($signed({3'b000, s5_scale_b}) - 11'sd127);

    wire [31:0] dot_fp32_c = (dot_zero_c || dot_exp_c <= 11'sd0) ? 32'd0 :
                             (dot_exp_c >= 11'sd255) ? {dot_sign_c, 8'hFF, 23'd0} :
                                                       {dot_sign_c, dot_exp_c[7:0], dot_norm_c[27:5]};

    logic        s6_valid;
    logic [31:0] s6_dot_fp32, s6_acc_in;
    logic [3:0]  s6_tag;
    logic [1:0]  s6_prec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s6_valid <= 1'b0; s6_dot_fp32 <= 32'd0; s6_acc_in <= 32'd0;
            s6_tag <= 4'd0; s6_prec <= enki_pkg::PREC_MXFP4;
        end else begin
            s6_valid    <= s5_valid;
            s6_dot_fp32 <= dot_fp32_c;
            s6_acc_in   <= s5_acc_in;
            s6_tag      <= s5_tag;
            s6_prec     <= s5_prec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 7: FP32 Accumulate Part A — Exponent Diff, Align & 28-bit Add/Sub
    // -------------------------------------------------------------------------
    wire        sa7 = s6_acc_in[31];
    wire [7:0]  ea7 = s6_acc_in[30:23];
    wire        sb7 = s6_dot_fp32[31];
    wire [7:0]  eb7 = s6_dot_fp32[30:23];

    wire a_ge_b7 = (ea7 > eb7) || ((ea7 == eb7) && (s6_acc_in[22:0] >= s6_dot_fp32[22:0]));
    wire        s_big7 = a_ge_b7 ? sa7 : sb7;
    wire        s_sml7 = a_ge_b7 ? sb7 : sa7;
    wire [7:0]  e_big7 = a_ge_b7 ? ea7 : eb7;
    wire [7:0]  e_sml7 = a_ge_b7 ? eb7 : ea7;
    wire [23:0] m_big7 = (e_big7 == 8'd0) ? 24'd0 : {1'b1, a_ge_b7 ? s6_acc_in[22:0] : s6_dot_fp32[22:0]};
    wire [23:0] m_sml7 = (e_sml7 == 8'd0) ? 24'd0 : {1'b1, a_ge_b7 ? s6_dot_fp32[22:0] : s6_acc_in[22:0]};

    wire [7:0]  ediff7 = e_big7 - e_sml7;
    wire [26:0] mb_ext7 = {m_big7, 3'b000};
    wire [26:0] ms_sh7  = (ediff7 >= 8'd27) ? 27'd0 : ({m_sml7, 3'b000} >> ediff7[4:0]);
    wire [27:0] m_sum7  = (s_big7 == s_sml7) ? ({1'b0, mb_ext7} + {1'b0, ms_sh7})
                                             : ({1'b0, mb_ext7} - {1'b0, ms_sh7});

    logic        s7_valid, s7_sign;
    logic [7:0]  s7_exp;
    logic [27:0] s7_msum;
    logic [3:0]  s7_tag;
    logic [1:0]  s7_prec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s7_valid <= 1'b0; s7_sign <= 1'b0; s7_exp <= 8'd0; s7_msum <= 28'd0;
            s7_tag <= 4'd0; s7_prec <= enki_pkg::PREC_MXFP4;
        end else begin
            s7_valid <= s6_valid;
            s7_sign  <= s_big7;
            s7_exp   <= e_big7;
            s7_msum  <= m_sum7;
            s7_tag   <= s6_tag;
            s7_prec  <= s6_prec;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 8: FP32 Accumulate Part B — CLZ Normalize, Pack & TE v2 Amax/Scale
    // -------------------------------------------------------------------------
    wire [4:0]  lz8      = clz29({s7_msum, 1'b0}); // bit 28 = s7_msum[27]
    wire [28:0] norm8    = {s7_msum, 1'b0} << lz8; // bit 28 is leading 1
    // bit 26 of s7_msum (bit 27 of {s7_msum,0}) is 1.0 => exp_out = s7_exp + 1 - lz8
    wire signed [9:0] exp8 = $signed({2'b00, s7_exp}) + 10'sd1 - $signed({5'd0, lz8});
    wire [22:0] mant8    = norm8[27:5] + {22'd0, norm8[4]};
    wire [31:0] acc_next = (s7_msum == 28'd0 || s7_exp == 8'd0 || exp8 <= 10'sd0) ? 32'd0 :
                           (exp8 >= 10'sd255) ? {s7_sign, 8'hFF, 23'd0} :
                                                {s7_sign, exp8[7:0], mant8};

    wire [31:0] abs_acc     = {1'b0, acc_next[30:0]};
    wire [7:0]  max_fmt_exp = (s7_prec == enki_pkg::PREC_MXFP4) ? 8'd2 :
                              (s7_prec == enki_pkg::PREC_MXFP8) ? 8'd8 : 8'd0;
    wire signed [9:0] rec_s_raw = $signed({2'b00, abs_acc[30:23]}) - $signed({2'b00, max_fmt_exp});
    wire [7:0]  rec_scale   = (abs_acc[30:23] == 8'd0) ? 8'd127 :
                              (rec_s_raw < 10'sd1)     ? 8'd1   :
                              (rec_s_raw > 10'sd254)   ? 8'd254 : rec_s_raw[7:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid          <= 1'b0;
            tag_out            <= 4'd0;
            acc_out_fp32       <= 32'd0;
            te_amax_fp32       <= 32'd0;
            te_next_scale_e8m0 <= 8'd127;
        end else begin
            out_valid    <= s7_valid;
            tag_out      <= s7_tag;
            acc_out_fp32 <= acc_next;
            if (s7_valid && (abs_acc[30:0] > te_amax_fp32[30:0])) begin
                te_amax_fp32       <= abs_acc;
                te_next_scale_e8m0 <= rec_scale;
            end
        end
    end

endmodule
