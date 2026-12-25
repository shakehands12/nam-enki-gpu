// =============================================================================
// ENKI-1 (NAM) 5-Stage Pipelined IEEE-754 FP32 Fused Multiply-Add (FMA)
// File: rtl/arith/fp32_fma_pipe.sv
//
// Phase 7 Timing-Closed Architecture (Target Yosys ltp -noff < 80, down from 139):
//   - Stage 1: Unpack, Inf/NaN/Zero detection, split 12x24 partial products
//   - Stage 2: Sum 48-bit product, normalize, compare magnitudes & shift amount
//   - Stage 3: 51-bit alignment right-shift + sticky + 52-bit add/sub
//   - Stage 4: 52-bit priority-encoder CLZ + left-shift normalize
//   - Stage 5: RNE rounding, overflow/underflow check, IEEE-754 pack
// Synthesizable under Yosys 0.52, Verilator 5.032, and Icarus Verilog 12.0.
// =============================================================================
`timescale 1ns/1ps

module fp32_fma_pipe (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        in_valid,
    input  logic [31:0] a,
    input  logic [31:0] b,
    input  logic [31:0] c,
    input  logic [3:0]  tag_in,

    output logic        out_valid,
    output logic [31:0] res,
    output logic [3:0]  tag_out,
    output logic        flag_nan,
    output logic        flag_inf,
    output logic        flag_zero,
    output logic        flag_overflow
);

    // -------------------------------------------------------------------------
    // Stage 1: Unpack, Special Cases & Split 12x24 Mantissa Partial Products
    // -------------------------------------------------------------------------
    wire        sa = a[31];
    wire [7:0]  ea = a[30:23];
    wire [22:0] fa = a[22:0];

    wire        sb = b[31];
    wire [7:0]  eb = b[30:23];
    wire [22:0] fb = b[22:0];

    wire        sc = c[31];
    wire [7:0]  ec = c[30:23];
    wire [22:0] fc = c[22:0];

    wire a_zero = (ea == 8'd0);
    wire b_zero = (eb == 8'd0);
    wire c_zero = (ec == 8'd0);

    wire a_inf  = (ea == 8'hFF) && (fa == 23'd0);
    wire b_inf  = (eb == 8'hFF) && (fb == 23'd0);
    wire c_inf  = (ec == 8'hFF) && (fc == 23'd0);

    wire a_nan  = (ea == 8'hFF) && (fa != 23'd0);
    wire b_nan  = (eb == 8'hFF) && (fb != 23'd0);
    wire c_nan  = (ec == 8'hFF) && (fc != 23'd0);

    wire prod_sign_c = sa ^ sb;
    wire prod_zero_c = a_zero || b_zero;
    wire prod_inf_c  = (a_inf || b_inf) && !prod_zero_c;
    wire mul_nan_c   = a_nan || b_nan || ((a_inf && b_zero) || (b_inf && a_zero));
    wire add_nan_c   = prod_inf_c && c_inf && (prod_sign_c != sc);
    wire any_nan_c   = mul_nan_c || c_nan || add_nan_c;
    wire any_inf_c   = !any_nan_c && (prod_inf_c || c_inf);
    wire inf_sign_c  = prod_inf_c ? prod_sign_c : sc;

    wire [23:0] ma = a_zero ? 24'd0 : {1'b1, fa};
    wire [23:0] mb = b_zero ? 24'd0 : {1'b1, fb};

    // Split 24x24 into two 12x24 partial products to keep Stage 1 LTP < 65
    wire [35:0] pp_lo_c = ma[11:0]  * mb;
    wire [35:0] pp_hi_c = ma[23:12] * mb;
    wire signed [10:0] prod_e_base_c = prod_zero_c ? -11'sd256 :
                                       ($signed({3'b000, ea}) + $signed({3'b000, eb}) - 11'sd127);

    logic               s1_valid;
    logic [3:0]         s1_tag;
    logic               s1_nan, s1_inf, s1_inf_sign;
    logic               s1_p_zero, s1_p_sign;
    logic signed [10:0] s1_p_ebase;
    logic [35:0]        s1_pp_lo, s1_pp_hi;
    logic               s1_c_zero, s1_c_sign;
    logic signed [10:0] s1_c_exp;
    logic [23:0]        s1_c_mant;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0; s1_tag <= 4'd0;
            s1_nan <= 1'b0; s1_inf <= 1'b0; s1_inf_sign <= 1'b0;
            s1_p_zero <= 1'b1; s1_p_sign <= 1'b0; s1_p_ebase <= 11'sd0;
            s1_pp_lo <= 36'd0; s1_pp_hi <= 36'd0;
            s1_c_zero <= 1'b1; s1_c_sign <= 1'b0; s1_c_exp <= 11'sd0; s1_c_mant <= 24'd0;
        end else begin
            s1_valid    <= in_valid;
            s1_tag      <= tag_in;
            s1_nan      <= any_nan_c;
            s1_inf      <= any_inf_c;
            s1_inf_sign <= inf_sign_c;
            s1_p_zero   <= prod_zero_c;
            s1_p_sign   <= prod_sign_c;
            s1_p_ebase  <= prod_e_base_c;
            s1_pp_lo    <= pp_lo_c;
            s1_pp_hi    <= pp_hi_c;
            s1_c_zero   <= c_zero;
            s1_c_sign   <= sc;
            s1_c_exp    <= c_zero ? -11'sd256 : $signed({3'b000, ec});
            s1_c_mant   <= c_zero ? 24'd0 : {1'b1, fc};
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Recombine 48-bit Product, Normalize & Compare Magnitudes
    // -------------------------------------------------------------------------
    wire [47:0] prod_m_raw  = {12'd0, s1_pp_lo} + {s1_pp_hi, 12'd0};
    wire        prod_ovf    = prod_m_raw[47];
    wire [47:0] prod_m_norm = prod_ovf ? prod_m_raw : {prod_m_raw[46:0], 1'b0};
    wire signed [10:0] prod_e_n = s1_p_zero ? -11'sd256 : (s1_p_ebase + (prod_ovf ? 11'sd1 : 11'sd0));

    wire [50:0] p_ext = {prod_m_norm, 3'b000};
    wire [50:0] c_ext = {s1_c_mant, 27'd0};

    wire p_ge_c = s1_c_zero || (!s1_p_zero && ((prod_e_n > s1_c_exp) || ((prod_e_n == s1_c_exp) && (p_ext >= c_ext))));

    wire               big_sign_c  = p_ge_c ? s1_p_sign : s1_c_sign;
    wire               sml_sign_c  = p_ge_c ? s1_c_sign : s1_p_sign;
    wire signed [10:0] big_exp_c   = p_ge_c ? prod_e_n  : s1_c_exp;
    wire signed [10:0] sml_exp_c   = p_ge_c ? s1_c_exp  : prod_e_n;
    wire [50:0]        big_m_c     = p_ge_c ? p_ext     : c_ext;
    wire [50:0]        sml_m_c     = p_ge_c ? c_ext     : p_ext;
    wire               sml_zero_c  = p_ge_c ? s1_c_zero : s1_p_zero;
    wire               both_zero_c = s1_p_zero && s1_c_zero;
    wire signed [10:0] exp_diff_c  = big_exp_c - sml_exp_c;
    wire [5:0]         sh_amt_c    = (sml_zero_c || exp_diff_c >= 11'sd51) ? 6'd51 : exp_diff_c[5:0];

    logic               s2_valid;
    logic [3:0]         s2_tag;
    logic               s2_nan, s2_inf, s2_inf_sign, s2_both_zero;
    logic               s2_big_sign, s2_eff_sub, s2_sml_zero;
    logic signed [10:0] s2_big_exp;
    logic [50:0]        s2_big_m, s2_sml_m;
    logic [5:0]         s2_sh_amt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0; s2_tag <= 4'd0;
            s2_nan <= 1'b0; s2_inf <= 1'b0; s2_inf_sign <= 1'b0; s2_both_zero <= 1'b1;
            s2_big_sign <= 1'b0; s2_eff_sub <= 1'b0; s2_sml_zero <= 1'b1;
            s2_big_exp <= 11'sd0; s2_big_m <= 51'd0; s2_sml_m <= 51'd0; s2_sh_amt <= 6'd0;
        end else begin
            s2_valid     <= s1_valid;
            s2_tag       <= s1_tag;
            s2_nan       <= s1_nan;
            s2_inf       <= s1_inf;
            s2_inf_sign  <= s1_inf_sign;
            s2_both_zero <= both_zero_c;
            s2_big_sign  <= big_sign_c;
            s2_eff_sub   <= (big_sign_c != sml_sign_c);
            s2_sml_zero  <= sml_zero_c;
            s2_big_exp   <= big_exp_c;
            s2_big_m     <= big_m_c;
            s2_sml_m     <= sml_m_c;
            s2_sh_amt    <= sh_amt_c;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3a: 51-bit Right-Shift Alignment & Sticky Bit (LTP ~45)
    // -------------------------------------------------------------------------
    wire [50:0] sml_sh_c  = (s2_sml_zero || s2_sh_amt >= 6'd51) ? 51'd0 : (s2_sml_m >> s2_sh_amt);
    wire [50:0] sticky_m  = (s2_sh_amt >= 6'd51) ? 51'h7_FFFF_FFFF_FFFF : ((51'd1 << s2_sh_amt) - 51'd1);
    wire        sticky_c  = (!s2_sml_zero) && (|(s2_sml_m & sticky_m));

    logic               s3a_valid;
    logic [3:0]         s3a_tag;
    logic               s3a_nan, s3a_inf, s3a_inf_sign, s3a_both_zero;
    logic               s3a_sign, s3a_eff_sub, s3a_sticky;
    logic signed [10:0] s3a_exp;
    logic [50:0]        s3a_big_m, s3a_sml_sh;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3a_valid <= 1'b0; s3a_tag <= 4'd0;
            s3a_nan <= 1'b0; s3a_inf <= 1'b0; s3a_inf_sign <= 1'b0; s3a_both_zero <= 1'b1;
            s3a_sign <= 1'b0; s3a_eff_sub <= 1'b0; s3a_sticky <= 1'b0;
            s3a_exp <= 11'sd0; s3a_big_m <= 51'd0; s3a_sml_sh <= 51'd0;
        end else begin
            s3a_valid     <= s2_valid;
            s3a_tag       <= s2_tag;
            s3a_nan       <= s2_nan;
            s3a_inf       <= s2_inf;
            s3a_inf_sign  <= s2_inf_sign;
            s3a_both_zero <= s2_both_zero;
            s3a_sign      <= s2_big_sign;
            s3a_eff_sub   <= s2_eff_sub;
            s3a_sticky    <= sticky_c;
            s3a_exp       <= s2_big_exp;
            s3a_big_m     <= s2_big_m;
            s3a_sml_sh    <= sml_sh_c;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3b: 52-bit Sign-Magnitude Add/Sub (LTP ~45)
    // -------------------------------------------------------------------------
    wire [51:0] sum_m = s3a_eff_sub ? ({1'b0, s3a_big_m} - {1'b0, s3a_sml_sh})
                                    : ({1'b0, s3a_big_m} + {1'b0, s3a_sml_sh});

    logic               s3_valid;
    logic [3:0]         s3_tag;
    logic               s3_nan, s3_inf, s3_inf_sign, s3_both_zero;
    logic               s3_sign, s3_sticky;
    logic signed [10:0] s3_exp;
    logic [51:0]        s3_sum;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_valid <= 1'b0; s3_tag <= 4'd0;
            s3_nan <= 1'b0; s3_inf <= 1'b0; s3_inf_sign <= 1'b0; s3_both_zero <= 1'b1;
            s3_sign <= 1'b0; s3_sticky <= 1'b0; s3_exp <= 11'sd0; s3_sum <= 52'd0;
        end else begin
            s3_valid     <= s3a_valid;
            s3_tag       <= s3a_tag;
            s3_nan       <= s3a_nan;
            s3_inf       <= s3a_inf;
            s3_inf_sign  <= s3a_inf_sign;
            s3_both_zero <= s3a_both_zero;
            s3_sign      <= s3a_sign;
            s3_sticky    <= s3a_sticky;
            s3_exp       <= s3a_exp;
            s3_sum       <= sum_m;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 4: Priority-Encoder 52-bit CLZ & Left-Shift Normalize
    // -------------------------------------------------------------------------
    function automatic logic [5:0] clz52(input logic [51:0] v);
        logic [5:0] cnt;
        logic       found;
        int         idx;
        begin
            cnt   = 6'd52;
            found = 1'b0;
            for (idx = 51; idx >= 0; idx = idx - 1) begin
                if (!found && v[idx]) begin
                    cnt   = 6'd51 - idx[5:0];
                    found = 1'b1;
                end
            end
            clz52 = cnt;
        end
    endfunction

    wire [5:0]         lz_c       = clz52(s3_sum);
    wire               sum_zero_c = s3_both_zero || (s3_sum == 52'd0);
    wire [51:0]        norm_m_c   = s3_sum << lz_c;
    wire signed [10:0] norm_exp_c = s3_exp + 11'sd1 - $signed({5'b00000, lz_c});

    logic               s4_valid;
    logic [3:0]         s4_tag;
    logic               s4_nan, s4_inf, s4_inf_sign, s4_sum_zero;
    logic               s4_sign, s4_sticky;
    logic signed [10:0] s4_norm_exp;
    logic [51:0]        s4_norm_m;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_valid <= 1'b0; s4_tag <= 4'd0;
            s4_nan <= 1'b0; s4_inf <= 1'b0; s4_inf_sign <= 1'b0; s4_sum_zero <= 1'b1;
            s4_sign <= 1'b0; s4_sticky <= 1'b0; s4_norm_exp <= 11'sd0; s4_norm_m <= 52'd0;
        end else begin
            s4_valid    <= s3_valid;
            s4_tag      <= s3_tag;
            s4_nan      <= s3_nan;
            s4_inf      <= s3_inf;
            s4_inf_sign <= s3_inf_sign;
            s4_sum_zero <= sum_zero_c;
            s4_sign     <= s3_sign;
            s4_sticky   <= s3_sticky;
            s4_norm_exp <= norm_exp_c;
            s4_norm_m   <= norm_m_c;
        end
    end

    // -------------------------------------------------------------------------
    // Stage 5: RNE Rounding, Overflow/Underflow Check & IEEE-754 Pack
    // -------------------------------------------------------------------------
    wire [22:0] frac_pre  = s4_norm_m[50:28];
    wire        g_bit     = s4_norm_m[27];
    wire        r_bit     = s4_norm_m[26];
    wire        s_bit     = (|s4_norm_m[25:0]) || s4_sticky;
    wire        rne_inc   = g_bit && (r_bit || s_bit || frac_pre[0]);
    wire [23:0] frac_rnd  = {1'b0, frac_pre} + {23'd0, rne_inc};
    wire        rnd_ovf   = frac_rnd[23];
    wire signed [10:0] final_exp = s4_norm_exp + (rnd_ovf ? 11'sd1 : 11'sd0);
    wire [22:0] final_man = rnd_ovf ? 23'd0 : frac_rnd[22:0];

    wire is_ovf = !s4_nan && !s4_inf && !s4_sum_zero && (final_exp >= 11'sd255);
    wire is_udf = !s4_nan && !s4_inf && (s4_sum_zero || (final_exp <= 11'sd0));

    wire [31:0] packed_res = s4_nan ? 32'h7FC0_0000 :
                             s4_inf ? {s4_inf_sign, 8'hFF, 23'd0} :
                             is_ovf ? {s4_sign, 8'hFF, 23'd0} :
                             is_udf ? {s4_sign, 31'd0} :
                                      {s4_sign, final_exp[7:0], final_man};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid     <= 1'b0;
            res           <= 32'd0;
            tag_out       <= 4'd0;
            flag_nan      <= 1'b0;
            flag_inf      <= 1'b0;
            flag_zero     <= 1'b0;
            flag_overflow <= 1'b0;
        end else begin
            out_valid     <= s4_valid;
            res           <= packed_res;
            tag_out       <= s4_tag;
            flag_nan      <= s4_valid && s4_nan;
            flag_inf      <= s4_valid && (s4_inf || is_ovf);
            flag_zero     <= s4_valid && is_udf;
            flag_overflow <= s4_valid && is_ovf;
        end
    end

endmodule
