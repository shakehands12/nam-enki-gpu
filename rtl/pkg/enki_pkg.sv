// =============================================================================
// ENKI-1 (NAM) Blackwell-Class GPU - Core Architecture Package
// File: rtl/pkg/enki_pkg.sv
// Aligned with specs/enki1_config.yaml (Single Source of Truth)
// Compatible with SystemVerilog-2012 (iverilog -g2012, Verilator, synthesis)
// =============================================================================
`timescale 1ns/1ps

package enki_pkg;

    // -------------------------------------------------------------------------
    // Top-Level Architecture Parameters (from specs/enki1_config.yaml)
    // -------------------------------------------------------------------------
    localparam int NUM_DIES                 = 2;
    localparam int GPCS_PER_DIE             = 8;
    localparam int TOTAL_GPCS               = 16;
    localparam int TPCS_PER_DIE_ACTIVE      = 40;
    localparam int SMS_PER_DIE_ACTIVE       = 80;
    localparam int TOTAL_ACTIVE_SMS         = 160;

    localparam int SUB_PARTITIONS_PER_SM    = 4;
    localparam int WARP_SCHEDULERS_PER_SM   = 4;
    localparam int DISPATCH_PER_SCHEDULER   = 2;
    localparam int WARP_SIZE                = 32;
    localparam int MAX_WARPS_PER_SM         = 64;
    localparam int WARPS_PER_SUBPART        = 16; // 64 / 4
    localparam int REGFILE_KB_PER_SM        = 256;
    localparam int TMEM_KB_PER_SM           = 256;
    localparam int L1_SMEM_KB_PER_SM        = 256;
    localparam int TENSOR_CORES_PER_SM      = 4;

    // -------------------------------------------------------------------------
    // Microscaling (MX) & Precision Format Parameters (OCP MX / TE v2)
    // -------------------------------------------------------------------------
    localparam int MX_BLOCK_SIZE            = 32;   // 32 elements per shared E8M0 scale
    localparam int MX_SCALE_BITS            = 8;    // E8M0 unsigned biased exponent
    localparam int MX_SCALE_BIAS            = 127;

    // FP4 E2M1: 1 sign, 2 exp (bias=1), 1 mantissa
    localparam int FP4_BITS                 = 4;
    localparam int FP4_EXP_BIAS             = 1;

    // FP6 E3M2: 1 sign, 3 exp (bias=3), 2 mantissa
    localparam int FP6_BITS                 = 6;
    localparam int FP6_EXP_BIAS             = 3;

    // FP8 E4M3: 1 sign, 4 exp (bias=7), 3 mantissa
    localparam int FP8_BITS                 = 8;
    localparam int FP8_E4M3_BIAS            = 7;
    localparam int FP8_E5M2_BIAS            = 15;

    // BF16: 1 sign, 8 exp (bias=127), 7 mantissa
    localparam int BF16_BITS                = 16;
    localparam int BF16_EXP_BIAS            = 127;

    // FP32: 1 sign, 8 exp (bias=127), 23 mantissa
    localparam int FP32_BITS                = 32;
    localparam int FP32_EXP_BIAS            = 127;

    // -------------------------------------------------------------------------
    // Memory Hierarchy & Coherent Interconnect Parameters
    // -------------------------------------------------------------------------
    localparam int ADDR_WIDTH               = 40;   // 1 TB physical address space (192 GB HBM3e)
    localparam int L2_SLICES_PER_DIE        = 16;
    localparam int L2_TOTAL_SLICES          = 32;
    localparam int L2_LINE_BYTES            = 128;
    localparam int L2_LINE_BITS             = 1024; // 128B cache line
    localparam int L2_SECTOR_BYTES          = 32;
    localparam int L2_SECTOR_BITS           = 256;  // 32B sector
    localparam int L2_ASSOCIATIVITY         = 16;

    // EnkiBridge-10T D2D Interconnect
    localparam int D2D_NUM_LSI_BRIDGES      = 5;
    localparam int D2D_FLIT_WIDTH           = 512;  // 512-bit coherent flit
    localparam int D2D_CREDITS              = 16;
    localparam int D2D_SEQ_BITS             = 4;
    localparam int D2D_CRC_BITS             = 16;

    // TMA Parameters
    localparam int TMA_MAX_DIMS             = 5;

    // -------------------------------------------------------------------------
    // Precision Mode Enumeration
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        PREC_MXFP4     = 2'b00,
        PREC_MXFP8     = 2'b01,
        PREC_BF16      = 2'b10,
        PREC_FP32      = 2'b11
    } prec_mode_e;

    // -------------------------------------------------------------------------
    // SM ISA Opcode Enumeration
    // -------------------------------------------------------------------------
    typedef enum logic [3:0] {
        OP_NOP         = 4'h0,
        OP_IADD        = 4'h1,
        OP_IMUL        = 4'h2,
        OP_FADD        = 4'h3,
        OP_FMUL        = 4'h4,
        OP_MMA_MXFP4   = 4'h5,
        OP_MMA_MXFP8   = 4'h6,
        OP_MMA_BF16    = 4'h7,
        OP_TMA_LOAD    = 4'h8,
        OP_TMA_STORE   = 4'h9,
        OP_LDG         = 4'hA,
        OP_STG         = 4'hB,
        OP_BAR         = 4'hC
    } opcode_e;

    // -------------------------------------------------------------------------
    // Unified Dual-Die Directory MESI States
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        MESI_I         = 2'b00,
        MESI_S         = 2'b01,
        MESI_E         = 2'b10,
        MESI_M         = 2'b11
    } mesi_state_e;

    // -------------------------------------------------------------------------
    // D2D Coherent Flit Message Types
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        D2D_NOP        = 3'd0,
        D2D_RD_REQ     = 3'd1,
        D2D_RD_EXCL    = 3'd2,
        D2D_WR_REQ     = 3'd3,
        D2D_SNOOP_INV  = 3'd4,
        D2D_SNOOP_SH   = 3'd5,
        D2D_DATA_RESP  = 3'd6,
        D2D_ACK        = 3'd7
    } d2d_msg_type_e;

    // -------------------------------------------------------------------------
    // Helper Function: Decode MXFP4 (E2M1, bias=1) to IEEE-754 FP32
    // Values: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (and negatives)
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp4_e2m1_to_fp32(input logic [3:0] val);
        logic       sign;
        logic [1:0] exp2;
        logic       mant1;
        logic [7:0] fp32_exp;
        logic [22:0] fp32_mant;
        begin
            sign  = val[3];
            exp2  = val[2:1];
            mant1 = val[0];
            if (exp2 == 2'b00) begin
                if (mant1 == 1'b0) begin
                    // +/- 0.0
                    fp32_exp  = 8'd0;
                    fp32_mant = 23'd0;
                end else begin
                    // Subnormal: +/- 0.5 = 2^(-1) -> FP32 exp = 126
                    fp32_exp  = 8'd126;
                    fp32_mant = 23'd0;
                end
            end else begin
                // Normal: (-1)^s * 2^(exp2 - 1) * (1 + mant1/2)
                // FP32 exp = 127 + (exp2 - 1) = 126 + exp2
                fp32_exp  = 8'd126 + {6'd0, exp2};
                fp32_mant = {mant1, 22'd0};
            end
            fp4_e2m1_to_fp32 = {sign, fp32_exp, fp32_mant};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: Decode MXFP8 (E4M3, bias=7) to IEEE-754 FP32
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp8_e4m3_to_fp32(input logic [7:0] val);
        logic       sign;
        logic [3:0] exp4;
        logic [2:0] mant3;
        logic [7:0] fp32_exp;
        logic [22:0] fp32_mant;
        begin
            sign  = val[7];
            exp4  = val[6:3];
            mant3 = val[2:0];
            if (exp4 == 4'd0) begin
                if (mant3 == 3'd0) begin
                    fp32_exp  = 8'd0;
                    fp32_mant = 23'd0;
                end else if (mant3[2]) begin
                    // 0.1xx * 2^-6 = 1.xx * 2^-7 -> exp = 120
                    fp32_exp  = 8'd120;
                    fp32_mant = {mant3[1:0], 21'd0};
                end else if (mant3[1]) begin
                    // 0.01x * 2^-6 = 1.x * 2^-8 -> exp = 119
                    fp32_exp  = 8'd119;
                    fp32_mant = {mant3[0], 22'd0};
                end else begin
                    // 0.001 * 2^-6 = 1.0 * 2^-9 -> exp = 118
                    fp32_exp  = 8'd118;
                    fp32_mant = 23'd0;
                end
            end else if (exp4 == 4'hF && mant3 == 3'b111) begin
                // E4M3 NaN (no Inf in OCP FP8 E4M3)
                fp32_exp  = 8'hFF;
                fp32_mant = 23'h400000;
            end else begin
                // Normal: FP32 exp = 127 + (exp4 - 7) = 120 + exp4
                fp32_exp  = 8'd120 + {4'd0, exp4};
                fp32_mant = {mant3, 20'd0};
            end
            fp8_e4m3_to_fp32 = {sign, fp32_exp, fp32_mant};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: Decode BF16 to IEEE-754 FP32
    // -------------------------------------------------------------------------
    function automatic logic [31:0] bf16_to_fp32(input logic [15:0] val);
        begin
            bf16_to_fp32 = {val, 16'd0};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: IEEE-754 FP32 Multiply (Round-to-Nearest / Trunc)
    // Synthesizable combinational FP32 multiplier for Tensor Core & SIMT ALU
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp32_mul(input logic [31:0] a, input logic [31:0] b);
        logic        sa, sb, sr;
        logic [7:0]  ea, eb;
        logic [23:0] ma, mb;
        logic [47:0] prod;
        logic signed [9:0] exp_sum;
        logic [7:0]  er;
        logic [22:0] mr;
        begin
            sa = a[31]; ea = a[30:23];
            sb = b[31]; eb = b[30:23];
            sr = sa ^ sb;

            if (ea == 8'd0 || eb == 8'd0) begin
                fp32_mul = {sr, 31'd0};
            end else if (ea == 8'hFF || eb == 8'hFF) begin
                fp32_mul = {sr, 8'hFF, 23'd0};
            end else begin
                ma = {1'b1, a[22:0]};
                mb = {1'b1, b[22:0]};
                prod = ma * mb;
                exp_sum = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;
                if (prod[47]) begin
                    exp_sum = exp_sum + 10'sd1;
                    mr = prod[46:24] + {22'd0, prod[23]};
                end else begin
                    mr = prod[45:23] + {22'd0, prod[22]};
                end
                if (exp_sum <= 10'sd0) begin
                    fp32_mul = {sr, 31'd0};
                end else if (exp_sum >= 10'sd255) begin
                    fp32_mul = {sr, 8'hFF, 23'd0};
                end else begin
                    er = exp_sum[7:0];
                    fp32_mul = {sr, er, mr};
                end
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: IEEE-754 FP32 Add (Synthesizable combinational adder)
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp32_add(input logic [31:0] a, input logic [31:0] b);
        logic        sa, sb, s_big, s_sml, sr;
        logic [7:0]  ea, eb, e_big, e_sml, ediff;
        logic [23:0] m_big, m_sml;
        logic [26:0] m_big_ext, m_sml_ext, m_sml_shifted;
        logic [27:0] m_sum;
        logic [7:0]  er;
        logic [22:0] mr;
        int          shift_cnt;
        logic        a_ge_b;
        begin
            sa = a[31]; ea = a[30:23];
            sb = b[31]; eb = b[30:23];

            if (ea == 8'd0) begin
                fp32_add = b;
            end else if (eb == 8'd0) begin
                fp32_add = a;
            end else begin
                a_ge_b = (ea > eb) || ((ea == eb) && (a[22:0] >= b[22:0]));
                if (a_ge_b) begin
                    s_big = sa; e_big = ea; m_big = {1'b1, a[22:0]};
                    s_sml = sb; e_sml = eb; m_sml = {1'b1, b[22:0]};
                end else begin
                    s_big = sb; e_big = eb; m_big = {1'b1, b[22:0]};
                    s_sml = sa; e_sml = ea; m_sml = {1'b1, a[22:0]};
                end

                ediff = e_big - e_sml;
                m_big_ext = {m_big, 3'b000};
                m_sml_ext = {m_sml, 3'b000};
                if (ediff >= 8'd27) begin
                    m_sml_shifted = 27'd0;
                end else begin
                    m_sml_shifted = m_sml_ext >> ediff;
                end

                sr = s_big;
                if (s_big == s_sml) begin
                    m_sum = {1'b0, m_big_ext} + {1'b0, m_sml_shifted};
                    if (m_sum[27]) begin
                        if (e_big == 8'hFE) begin
                            fp32_add = {sr, 8'hFF, 23'd0};
                        end else begin
                            er = e_big + 8'd1;
                            mr = m_sum[26:4] + {22'd0, m_sum[3]};
                            fp32_add = {sr, er, mr};
                        end
                    end else begin
                        er = e_big;
                        mr = m_sum[25:3] + {22'd0, m_sum[2]};
                        fp32_add = {sr, er, mr};
                    end
                end else begin
                    m_sum = {1'b0, m_big_ext} - {1'b0, m_sml_shifted};
                    if (m_sum == 28'd0) begin
                        fp32_add = 32'd0;
                    end else begin
                        shift_cnt = 0;
                        // Bounded for-loop normalization (Yosys 0.52 synthesizable)
                        for (int n_i = 0; n_i < 26; n_i = n_i + 1) begin
                            if (m_sum[26] == 1'b0) begin
                                m_sum = m_sum << 1;
                                shift_cnt = shift_cnt + 1;
                            end
                        end
                        if ({24'd0, e_big} <= shift_cnt) begin
                            fp32_add = 32'd0;
                        end else begin
                            er = e_big - shift_cnt[7:0];
                            mr = m_sum[25:3] + {22'd0, m_sum[2]};
                            fp32_add = {sr, er, mr};
                        end
                    end
                end
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: Apply E8M0 Shared Block Exponent Scale to FP32 Value
    // Computes val * 2^((scale_a - 127) + (scale_b - 127))
    // -------------------------------------------------------------------------
    function automatic logic [31:0] fp32_apply_e8m0_scales(
        input logic [31:0] val,
        input logic [7:0]  scale_a,
        input logic [7:0]  scale_b
    );
        logic signed [10:0] new_exp;
        begin
            if (val[30:23] == 8'd0) begin
                fp32_apply_e8m0_scales = {val[31], 31'd0};
            end else if (val[30:23] == 8'hFF) begin
                fp32_apply_e8m0_scales = val;
            end else begin
                new_exp = $signed({3'b000, val[30:23]})
                        + ($signed({3'b000, scale_a}) - 11'sd127)
                        + ($signed({3'b000, scale_b}) - 11'sd127);
                if (new_exp <= 11'sd0) begin
                    fp32_apply_e8m0_scales = {val[31], 31'd0};
                end else if (new_exp >= 11'sd255) begin
                    fp32_apply_e8m0_scales = {val[31], 8'hFF, 23'd0};
                end else begin
                    fp32_apply_e8m0_scales = {val[31], new_exp[7:0], val[22:0]};
                end
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper Function: CRC-16-CCITT over 64-bit Header/Data Summary
    // Used by EnkiBridge-10T D2D link-level CRC + hardware replay
    // -------------------------------------------------------------------------
    function automatic logic [15:0] crc16_64b(input logic [63:0] data_in);
        logic [15:0] crc;
        int i;
        begin
            crc = 16'hFFFF;
            for (i = 63; i >= 0; i = i - 1) begin
                if (crc[15] ^ data_in[i]) begin
                    crc = {crc[14:0], 1'b0} ^ 16'h1021;
                end else begin
                    crc = {crc[14:0], 1'b0};
                end
            end
            crc16_64b = crc;
        end
    endfunction

endpackage
