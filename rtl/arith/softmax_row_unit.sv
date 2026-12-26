// =============================================================================
// ENKI-1 (NAM) Hardware IEEE-754 FP32 Row-Softmax Engine (`SOFTMAX.ROW`, 0x08)
// File: rtl/arith/softmax_row_unit.sv
//
// Features:
//   - Supports row_len 1..8 (row_len==0 defaults to 4; clamped to 1..8)
//   - Optional causal mask (causal_en=1 masks lanes j > causal_row to prob 0.0)
//   - Exact IEEE-754 FP32 max-finding -> 2-cycle FP32 subtraction (x_max - x_j)
//     -> UQ8.12 conversion -> log2(e) multiply (5909/4096) -> 64-entry 2^(-f)
//     LUT with 6-bit linear interpolation -> UQ1.23 accumulation -> 24-cycle
//     restoring radix-2 division -> CLZ + IEEE-754 FP32 pack.
//   - Target accuracy: max abs error < 5e-4 vs exact FP64 softmax, sum = 1.0 +/- 1e-4
//   - Target timing: Yosys 0.52 ltp -noff < 60
// =============================================================================
`timescale 1ns/1ps

module softmax_row_unit (
    input  logic           clk,
    input  logic           rst_n,

    input  logic           in_valid,
    input  logic [3:0]     row_len,      // 0 => 4, else clamped 1..8
    input  logic           causal_en,    // 1 => mask lanes j > causal_row
    input  logic [2:0]     causal_row,   // causal cutoff lane index (0..7)
    input  logic [8*32-1:0] in_logits,   // 8 packed IEEE-754 FP32 logits

    output logic           out_valid,
    output logic [8*32-1:0] out_probs    // 8 packed IEEE-754 FP32 probabilities
);

    // -------------------------------------------------------------------------
    // Helper: Order-preserving 32-bit unsigned key for IEEE-754 FP32 compare
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp32_ord(input logic [31:0] x);
        begin
            if (x[30:0] == 31'd0)
                fp32_ord = 32'h8000_0000; // Canonical +0.0 / -0.0
            else if (x[31] == 1'b0)
                fp32_ord = {1'b1, x[30:0]};
            else
                fp32_ord = ~x;
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper: 65-entry LUT for round(2^(-k/64) * 65536), k = 0..64 (UQ1.16)
    // -------------------------------------------------------------------------
    function automatic logic [16:0] exp2_lut(input logic [6:0] idx);
        begin
            case (idx)
                7'd0:  exp2_lut = 17'd65536;  7'd1:  exp2_lut = 17'd64830;
                7'd2:  exp2_lut = 17'd64132;  7'd3:  exp2_lut = 17'd63441;
                7'd4:  exp2_lut = 17'd62757;  7'd5:  exp2_lut = 17'd62081;
                7'd6:  exp2_lut = 17'd61413;  7'd7:  exp2_lut = 17'd60751;
                7'd8:  exp2_lut = 17'd60097;  7'd9:  exp2_lut = 17'd59449;
                7'd10: exp2_lut = 17'd58809;  7'd11: exp2_lut = 17'd58176;
                7'd12: exp2_lut = 17'd57549;  7'd13: exp2_lut = 17'd56929;
                7'd14: exp2_lut = 17'd56316;  7'd15: exp2_lut = 17'd55709;
                7'd16: exp2_lut = 17'd55109;  7'd17: exp2_lut = 17'd54515;
                7'd18: exp2_lut = 17'd53928;  7'd19: exp2_lut = 17'd53347;
                7'd20: exp2_lut = 17'd52773;  7'd21: exp2_lut = 17'd52204;
                7'd22: exp2_lut = 17'd51642;  7'd23: exp2_lut = 17'd51085;
                7'd24: exp2_lut = 17'd50535;  7'd25: exp2_lut = 17'd49991;
                7'd26: exp2_lut = 17'd49452;  7'd27: exp2_lut = 17'd48920;
                7'd28: exp2_lut = 17'd48393;  7'd29: exp2_lut = 17'd47871;
                7'd30: exp2_lut = 17'd47356;  7'd31: exp2_lut = 17'd46846;
                7'd32: exp2_lut = 17'd46341;  7'd33: exp2_lut = 17'd45842;
                7'd34: exp2_lut = 17'd45348;  7'd35: exp2_lut = 17'd44859;
                7'd36: exp2_lut = 17'd44376;  7'd37: exp2_lut = 17'd43898;
                7'd38: exp2_lut = 17'd43425;  7'd39: exp2_lut = 17'd42958;
                7'd40: exp2_lut = 17'd42495;  7'd41: exp2_lut = 17'd42037;
                7'd42: exp2_lut = 17'd41584;  7'd43: exp2_lut = 17'd41136;
                7'd44: exp2_lut = 17'd40693;  7'd45: exp2_lut = 17'd40255;
                7'd46: exp2_lut = 17'd39821;  7'd47: exp2_lut = 17'd39392;
                7'd48: exp2_lut = 17'd38968;  7'd49: exp2_lut = 17'd38548;
                7'd50: exp2_lut = 17'd38133;  7'd51: exp2_lut = 17'd37722;
                7'd52: exp2_lut = 17'd37316;  7'd53: exp2_lut = 17'd36914;
                7'd54: exp2_lut = 17'd36516;  7'd55: exp2_lut = 17'd36123;
                7'd56: exp2_lut = 17'd35734;  7'd57: exp2_lut = 17'd35349;
                7'd58: exp2_lut = 17'd34968;  7'd59: exp2_lut = 17'd34591;
                7'd60: exp2_lut = 17'd34219;  7'd61: exp2_lut = 17'd33850;
                7'd62: exp2_lut = 17'd33486;  7'd63: exp2_lut = 17'd33125;
                default: exp2_lut = 17'd32768; // k=64 => 0.5
            endcase
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper: 24-bit Priority-Encoder CLZ (bounded for-loop, low LTP)
    // -------------------------------------------------------------------------
    function automatic logic [4:0] clz24(input logic [23:0] v);
        logic [4:0] cnt;
        logic       found;
        int         k;
        begin
            cnt   = 5'd24;
            found = 1'b0;
            for (k = 23; k >= 0; k = k - 1) begin
                if (!found && v[k]) begin
                    cnt   = 5'd23 - k[4:0];
                    found = 1'b1;
                end
            end
            clz24 = cnt;
        end
    endfunction

    // -------------------------------------------------------------------------
    // FSM States
    // -------------------------------------------------------------------------
    localparam logic [3:0] SM_IDLE       = 4'd0;
    localparam logic [3:0] SM_FIND_MAX   = 4'd1;
    localparam logic [3:0] SM_SUB_A      = 4'd2;
    localparam logic [3:0] SM_SUB_B      = 4'd3;
    localparam logic [3:0] SM_TO_Q8_12   = 4'd4;
    localparam logic [3:0] SM_EXP_MUL_A  = 4'd5;
    localparam logic [3:0] SM_EXP_MUL_B  = 4'd6;
    localparam logic [3:0] SM_EXP_LUT    = 4'd7;
    localparam logic [3:0] SM_EXP_INTERP = 4'd8;
    localparam logic [3:0] SM_EXP_ACCUM  = 4'd9;
    localparam logic [3:0] SM_DIV_INIT   = 4'd10;
    localparam logic [3:0] SM_DIV_STEP   = 4'd11;
    localparam logic [3:0] SM_PACK_A     = 4'd12;
    localparam logic [3:0] SM_PACK_B     = 4'd13;
    localparam logic [3:0] SM_DONE       = 4'd14;

    logic [3:0]  state;
    logic [3:0]  len_q;       // 1..8
    logic        causal_en_q;
    logic [2:0]  causal_row_q;
    logic [2:0]  idx_q;

    // 8-lane internal buffers (packed vectors for clean Yosys/Icarus synthesis)
    logic [8*32-1:0] logits_q;
    logic [8*24-1:0] exp_buf_q;   // UQ1.23 per lane (1.0 = 2^23)
    logic [8*32-1:0] out_buf_q;
    logic [31:0]     max_val_q;
    logic [26:0]     sum_exp_q;   // Up to 8 * 2^23 = 2^26

    // Subtraction & Q8.12 registers
    logic [7:0]  sub_ebig_q, sub_ediff_q;
    logic [23:0] sub_mbig_q, sub_msml_q;
    logic        sub_effsub_q;
    logic [24:0] sub_mres_q;
    logic [19:0] d_q8_12_q;

    // Exp LUT / Interpolation registers
    logic [28:0] t_p0_q, t_p1_q;
    logic [4:0]  t_int_q;
    logic [11:0] t_frac_q;
    logic        t_ovf_q;
    logic [16:0] lut_y0_q;
    logic [10:0] lut_dy_q;
    logic [5:0]  lut_sub_q;
    logic [4:0]  lut_tint_q;
    logic        lut_ovf_q;
    logic [23:0] mant23_q;

    // 24-cycle restoring radix-2 divider & FP32 packer registers
    logic [27:0] div_rem_q;
    logic [23:0] div_q_q;
    logic [4:0]  div_cnt_q;
    logic [4:0]  pk_lz_q;
    logic [23:0] pk_norm_q;
    logic        pk_zero_q;

    assign out_probs = out_buf_q;

    // Current lane mux (8:1, 32-bit / 24-bit)
    wire [31:0] cur_logit = (idx_q == 3'd0) ? logits_q[0*32 +: 32] :
                            (idx_q == 3'd1) ? logits_q[1*32 +: 32] :
                            (idx_q == 3'd2) ? logits_q[2*32 +: 32] :
                            (idx_q == 3'd3) ? logits_q[3*32 +: 32] :
                            (idx_q == 3'd4) ? logits_q[4*32 +: 32] :
                            (idx_q == 3'd5) ? logits_q[5*32 +: 32] :
                            (idx_q == 3'd6) ? logits_q[6*32 +: 32] :
                                              logits_q[7*32 +: 32];

    wire [23:0] cur_exp   = (idx_q == 3'd0) ? exp_buf_q[0*24 +: 24] :
                            (idx_q == 3'd1) ? exp_buf_q[1*24 +: 24] :
                            (idx_q == 3'd2) ? exp_buf_q[2*24 +: 24] :
                            (idx_q == 3'd3) ? exp_buf_q[3*24 +: 24] :
                            (idx_q == 3'd4) ? exp_buf_q[4*24 +: 24] :
                            (idx_q == 3'd5) ? exp_buf_q[5*24 +: 24] :
                            (idx_q == 3'd6) ? exp_buf_q[6*24 +: 24] :
                                              exp_buf_q[7*24 +: 24];

    wire cur_masked = causal_en_q && (idx_q > causal_row_q);

    // Combinational Stage: SM_FIND_MAX compare
    wire max_gt_c = (fp32_ord(cur_logit) > fp32_ord(max_val_q));

    // Combinational Stage: SM_SUB_A (unpack max_val_q + (-cur_logit))
    wire        sa_c = max_val_q[31];
    wire [7:0]  ea_c = max_val_q[30:23];
    wire [23:0] ma_c = (ea_c == 8'd0) ? 24'd0 : {1'b1, max_val_q[22:0]};
    wire        sb_c = ~cur_logit[31];
    wire [7:0]  eb_c = cur_logit[30:23];
    wire [23:0] mb_c = (eb_c == 8'd0) ? 24'd0 : {1'b1, cur_logit[22:0]};

    wire a_ge_b_c    = (ea_c > eb_c) || ((ea_c == eb_c) && (ma_c >= mb_c));
    wire [7:0]  ebig_c   = a_ge_b_c ? ea_c : eb_c;
    wire [7:0]  esml_c   = a_ge_b_c ? eb_c : ea_c;
    wire [23:0] mbig_c   = a_ge_b_c ? ma_c : mb_c;
    wire [23:0] msml_c   = a_ge_b_c ? mb_c : ma_c;
    wire [7:0]  ediff_c  = ebig_c - esml_c;
    wire        effsub_c = (sa_c != sb_c);

    // Combinational Stage: SM_SUB_B (24-bit shift + add/sub)
    wire [23:0] msml_sh_c = (sub_ediff_q >= 8'd24) ? 24'd0 : (sub_msml_q >> sub_ediff_q[4:0]);
    wire [24:0] mres_c    = sub_effsub_q ? ({1'b0, sub_mbig_q} - {1'b0, msml_sh_c})
                                         : ({1'b0, sub_mbig_q} + {1'b0, msml_sh_c});

    // Combinational Stage: SM_TO_Q8_12 (shift mres_q by sub_ebig_q - 138, with full saturation)
    wire [7:0]  rsh_amt_c  = 8'd138 - sub_ebig_q;
    wire [7:0]  lsh_amt_c  = sub_ebig_q - 8'd138;
    wire [31:0] mres_lsh_c = {7'd0, sub_mres_q} << lsh_amt_c[2:0];
    wire [24:0] mres_rsh_c = (rsh_amt_c >= 8'd25) ? 25'd0 : (sub_mres_q >> rsh_amt_c[4:0]);
    wire [19:0] q8_12_c = (sub_mres_q == 25'd0 || sub_ebig_q <= 8'd113) ? 20'd0 :
                          (sub_ebig_q >= 8'd146) ? 20'hF_FFFF :
                          (sub_ebig_q >= 8'd138) ? ((|mres_lsh_c[31:20]) ? 20'hF_FFFF : mres_lsh_c[19:0]) :
                                                   ((|mres_rsh_c[24:20]) ? 20'hF_FFFF : mres_rsh_c[19:0]);

    // Combinational Stage: SM_EXP_MUL_A / B (split d * 5909 = d*(4096+1024+512) + d*(256+16+4+1))
    wire        d_huge_c   = |d_q8_12_q[19:16]; // d >= 16.0 => exp(-d) < 1.2e-7
    wire [28:0] d_ext_c    = {13'd0, d_q8_12_q[15:0]};
    wire [28:0] t_p0_c     = (d_ext_c << 12) + (d_ext_c << 10) + (d_ext_c << 9);
    wire [28:0] t_p1_c     = (d_ext_c << 8)  + (d_ext_c << 4)  + (d_ext_c << 2) + d_ext_c;
    wire [28:0] t_prod_c   = t_p0_q + t_p1_q;

    // Combinational Stage: SM_EXP_LUT
    wire [6:0]  lut_idx0_c = {1'b0, t_frac_q[11:6]};
    wire [6:0]  lut_idx1_c = lut_idx0_c + 7'd1;
    wire [16:0] lut_y0_c   = exp2_lut(lut_idx0_c);
    wire [16:0] lut_y1_c   = exp2_lut(lut_idx1_c);
    wire [16:0] lut_diff_c = lut_y0_c - lut_y1_c;

    // Combinational Stage: SM_EXP_INTERP (11b * 6b linear interp -> mant23_q)
    wire [17:0] interp_del_c = (lut_dy_q * lut_sub_q) << 1;
    wire [23:0] mant23_c     = {lut_y0_q, 7'd0} - {6'd0, interp_del_c};

    // Combinational Stage: SM_EXP_ACCUM (>> t_int + accumulate into sum_exp_q)
    wire [23:0] exp_lane_c   = (lut_ovf_q || lut_tint_q >= 5'd24) ? 24'd0 : (mant23_q >> lut_tint_q);

    // Combinational Stage: SM_DIV_STEP (28-bit restoring radix-2 step)
    wire        div_ge_c     = (div_rem_q >= {1'b0, sum_exp_q});
    wire [27:0] div_rem_nx_c = div_ge_c ? ((div_rem_q - {1'b0, sum_exp_q}) << 1) : (div_rem_q << 1);

    // Combinational Stage: SM_PACK_A (24-bit CLZ & shift)
    wire [4:0]  lz_c         = clz24(div_q_q);
    wire [23:0] norm_q_c     = div_q_q << lz_c;

    // Combinational Stage: SM_PACK_B (IEEE-754 FP32 pack)
    wire [7:0]  pk_exp_c     = 8'd127 - {3'd0, pk_lz_q};
    wire [31:0] pk_fp32_c    = pk_zero_q ? 32'd0 : {1'b0, pk_exp_c, pk_norm_q[22:0]};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= SM_IDLE;
            out_valid    <= 1'b0;
            len_q        <= 4'd4;
            causal_en_q  <= 1'b0;
            causal_row_q <= 3'd0;
            idx_q        <= 3'd0;
            logits_q     <= '0;
            exp_buf_q    <= '0;
            out_buf_q    <= '0;
            max_val_q    <= 32'hFF7F_FFFF;
            sum_exp_q    <= 27'd0;
            sub_ebig_q   <= 8'd0;
            sub_ediff_q  <= 8'd0;
            sub_mbig_q   <= 24'd0;
            sub_msml_q   <= 24'd0;
            sub_effsub_q <= 1'b0;
            sub_mres_q   <= 25'd0;
            d_q8_12_q    <= 20'd0;
            t_p0_q       <= 29'd0;
            t_p1_q       <= 29'd0;
            t_int_q      <= 5'd0;
            t_frac_q     <= 12'd0;
            t_ovf_q      <= 1'b0;
            lut_y0_q     <= 17'd0;
            lut_dy_q     <= 11'd0;
            lut_sub_q    <= 6'd0;
            lut_tint_q   <= 5'd0;
            lut_ovf_q    <= 1'b0;
            mant23_q     <= 24'd0;
            div_rem_q    <= 28'd0;
            div_q_q      <= 24'd0;
            div_cnt_q    <= 5'd0;
            pk_lz_q      <= 5'd0;
            pk_norm_q    <= 24'd0;
            pk_zero_q    <= 1'b1;
        end else begin
            out_valid <= 1'b0;

            case (state)
                SM_IDLE: begin
                    if (in_valid) begin
                        len_q        <= (row_len == 4'd0) ? 4'd4 :
                                        (row_len > 4'd8)  ? 4'd8 : row_len;
                        causal_en_q  <= causal_en;
                        causal_row_q <= causal_row;
                        logits_q     <= in_logits;
                        out_buf_q    <= '0;
                        exp_buf_q    <= '0;
                        max_val_q    <= 32'hFF7F_FFFF; // -FLT_MAX
                        sum_exp_q    <= 27'd0;
                        idx_q        <= 3'd0;
                        state        <= SM_FIND_MAX;
                    end
                end

                SM_FIND_MAX: begin
                    if (!cur_masked && max_gt_c) begin
                        max_val_q <= cur_logit;
                    end
                    if ({1'b0, idx_q} >= (len_q - 4'd1)) begin
                        idx_q <= 3'd0;
                        state <= SM_SUB_A;
                    end else begin
                        idx_q <= idx_q + 3'd1;
                    end
                end

                SM_SUB_A: begin
                    if (cur_masked) begin
                        exp_buf_q[idx_q*24 +: 24] <= 24'd0;
                        if ({1'b0, idx_q} >= (len_q - 4'd1)) begin
                            idx_q <= 3'd0;
                            state <= SM_DIV_INIT;
                        end else begin
                            idx_q <= idx_q + 3'd1;
                        end
                    end else begin
                        sub_ebig_q   <= ebig_c;
                        sub_ediff_q  <= ediff_c;
                        sub_mbig_q   <= mbig_c;
                        sub_msml_q   <= msml_c;
                        sub_effsub_q <= effsub_c;
                        state        <= SM_SUB_B;
                    end
                end

                SM_SUB_B: begin
                    sub_mres_q <= mres_c;
                    state      <= SM_TO_Q8_12;
                end

                SM_TO_Q8_12: begin
                    d_q8_12_q <= q8_12_c;
                    state     <= SM_EXP_MUL_A;
                end

                SM_EXP_MUL_A: begin
                    t_ovf_q <= d_huge_c;
                    t_p0_q  <= t_p0_c;
                    t_p1_q  <= t_p1_c;
                    state   <= SM_EXP_MUL_B;
                end

                SM_EXP_MUL_B: begin
                    t_int_q  <= t_prod_c[28:24];
                    t_frac_q <= t_prod_c[23:12];
                    state    <= SM_EXP_LUT;
                end

                SM_EXP_LUT: begin
                    lut_y0_q   <= lut_y0_c;
                    lut_dy_q   <= lut_diff_c[10:0];
                    lut_sub_q  <= t_frac_q[5:0];
                    lut_tint_q <= t_int_q;
                    lut_ovf_q  <= t_ovf_q;
                    state      <= SM_EXP_INTERP;
                end

                SM_EXP_INTERP: begin
                    mant23_q <= mant23_c;
                    state    <= SM_EXP_ACCUM;
                end

                SM_EXP_ACCUM: begin
                    exp_buf_q[idx_q*24 +: 24] <= exp_lane_c;
                    sum_exp_q <= sum_exp_q + {3'd0, exp_lane_c};
                    if ({1'b0, idx_q} >= (len_q - 4'd1)) begin
                        idx_q <= 3'd0;
                        state <= SM_DIV_INIT;
                    end else begin
                        idx_q <= idx_q + 3'd1;
                        state <= SM_SUB_A;
                    end
                end

                SM_DIV_INIT: begin
                    if (cur_masked || sum_exp_q == 27'd0 || cur_exp == 24'd0) begin
                        div_q_q   <= 24'd0;
                        state     <= SM_PACK_A;
                    end else begin
                        div_rem_q <= {4'd0, cur_exp};
                        div_q_q   <= 24'd0;
                        div_cnt_q <= 5'd0;
                        state     <= SM_DIV_STEP;
                    end
                end

                SM_DIV_STEP: begin
                    div_rem_q <= div_rem_nx_c;
                    div_q_q   <= {div_q_q[22:0], div_ge_c};
                    if (div_cnt_q == 5'd23) begin
                        state <= SM_PACK_A;
                    end else begin
                        div_cnt_q <= div_cnt_q + 5'd1;
                    end
                end

                SM_PACK_A: begin
                    pk_zero_q <= (div_q_q == 24'd0);
                    pk_lz_q   <= lz_c;
                    pk_norm_q <= norm_q_c;
                    state     <= SM_PACK_B;
                end

                SM_PACK_B: begin
                    out_buf_q[idx_q*32 +: 32] <= pk_fp32_c;
                    if ({1'b0, idx_q} >= (len_q - 4'd1)) begin
                        state <= SM_DONE;
                    end else begin
                        idx_q <= idx_q + 3'd1;
                        state <= SM_DIV_INIT;
                    end
                end

                SM_DONE: begin
                    out_valid <= 1'b1;
                    state     <= SM_IDLE;
                end

                default: state <= SM_IDLE;
            endcase
        end
    end

endmodule
