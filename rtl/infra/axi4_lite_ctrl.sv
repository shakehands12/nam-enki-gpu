// =============================================================================
// ENKI-1 (NAM) Host Control AXI4-Lite 32-bit CSR Slave
// File: rtl/infra/axi4_lite_ctrl.sv
//
// CSR Register Map (Byte Addresses):
//   0x000 CTRL             (RW): [0]=start(pulse), [1]=soft_rst(pulse),
//                                [2]=pmu_clear(pulse), [3]=cg_en(default 1)
//   0x004 STATUS           (RO): [0]=running, [1]=halted, [2]=illegal_instr, [15:8]=pc
//   0x008 IDCODE           (RO): 32'hE4C1_0001
//   0x010 IMEM_ADDR        (RW): [7:0] instruction index (0..255)
//   0x014 IMEM_DATA_LO     (RW): instr[31:0]
//   0x018 IMEM_DATA_HI     (RW): instr[63:32] (write commits 64b instr & auto-inc IMEM_ADDR)
//   0x020 DMEM_ADDR        (RW): [7:0] data RAM word index (0..255)
//   0x024 DMEM_DATA        (RW): read/write data RAM[DMEM_ADDR] & auto-inc DMEM_ADDR
//   0x030 PMU_CYCLES       (RO): hardware cycle counter
//   0x034 PMU_INST_RETIRED (RO): instructions retired counter
//   0x038 PMU_TC_ACTIVE    (RO): Tensor Core active cycles counter
//   0x03C PMU_HBM_OPS      (RO): HBM controller operations counter
//   0x040 LAST_RESULT      (RO): last FP32/TC/FMA/SOFTMAX result word
//   0x050 VTILE_ADDR       (RW): [7:0] = {tile[2:0], lane[4:0]} (8x32 FP32 tiles)
//   0x054 VTILE_DATA       (RW): R/W vtile_ram[VTILE_ADDR] & auto-inc VTILE_ADDR
//   0x058 QTILE_ADDR       (RW): [4:0] = {tile[2:0], word[1:0]} (8x4 MXFP4 tiles)
//   0x05C QTILE_DATA       (RW): R/W qtile_ram[QTILE_ADDR] & auto-inc QTILE_ADDR
// =============================================================================
`timescale 1ns/1ps

module axi4_lite_ctrl #(
    parameter logic [31:0] SILICON_IDCODE = 32'hE4C1_0001
) (
    input  logic        clk,
    input  logic        rst_n,

    // AXI4-Lite Write Address Channel
    input  logic [11:0] s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,

    // AXI4-Lite Write Data Channel
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,

    // AXI4-Lite Write Response Channel
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,

    // AXI4-Lite Read Address Channel
    input  logic [11:0] s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,

    // AXI4-Lite Read Data Channel
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // SoC Control Outputs
    output logic        ctrl_start_pulse,
    output logic        ctrl_soft_rst_pulse,
    output logic        ctrl_pmu_clear_pulse,
    output logic        ctrl_cg_en,

    // IMEM Write Port
    output logic        imem_we,
    output logic [7:0]  imem_waddr,
    output logic [63:0] imem_wdata,

    // DMEM Host Access Port
    output logic        dmem_we,
    output logic [7:0]  dmem_waddr,
    output logic [31:0] dmem_wdata,
    output logic [7:0]  dmem_raddr,
    input  logic [31:0] dmem_rdata,

    // VTILE (8x32 FP32) Host Access Port
    output logic        vtile_we,
    output logic [7:0]  vtile_waddr,
    output logic [31:0] vtile_wdata,
    output logic [7:0]  vtile_raddr,
    input  logic [31:0] vtile_rdata,

    // QTILE (8x4 MXFP4) Host Access Port
    output logic        qtile_we,
    output logic [4:0]  qtile_waddr,
    output logic [31:0] qtile_wdata,
    output logic [4:0]  qtile_raddr,
    input  logic [31:0] qtile_rdata,

    // SoC Status & PMU Inputs
    input  logic        stat_running,
    input  logic        stat_halted,
    input  logic        stat_illegal,
    input  logic [7:0]  stat_pc,
    input  logic [31:0] pmu_cycles,
    input  logic [31:0] pmu_inst_retired,
    input  logic [31:0] pmu_tc_active,
    input  logic [31:0] pmu_hbm_ops,
    input  logic [31:0] last_result
);

    // Internal CSR state
    logic [7:0]  imem_addr_reg;
    logic [31:0] imem_lo_reg;
    logic [7:0]  dmem_addr_reg;
    logic [7:0]  vtile_addr_reg;
    logic [4:0]  qtile_addr_reg;

    // AXI4-Lite Write Handshake Latches
    logic        aw_seen, w_seen;
    logic [11:0] aw_addr_lat;
    logic [31:0] w_data_lat;

    assign s_axi_awready = !aw_seen && !s_axi_bvalid;
    assign s_axi_wready  = !w_seen  && !s_axi_bvalid;
    assign s_axi_bresp   = 2'b00; // OKAY

    assign s_axi_arready = !s_axi_rvalid;
    assign s_axi_rresp   = 2'b00; // OKAY

    assign dmem_raddr    = dmem_addr_reg;
    assign vtile_raddr   = vtile_addr_reg;
    assign qtile_raddr   = qtile_addr_reg;

    // Combine immediate or latched write transaction
    wire wr_fire = (aw_seen || (s_axi_awvalid && s_axi_awready)) &&
                   (w_seen  || (s_axi_wvalid  && s_axi_wready));
    wire [11:0] wr_addr = aw_seen ? aw_addr_lat : s_axi_awaddr;
    wire [31:0] wr_data = w_seen  ? w_data_lat  : s_axi_wdata;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_seen              <= 1'b0;
            w_seen               <= 1'b0;
            aw_addr_lat          <= 12'd0;
            w_data_lat           <= 32'd0;
            s_axi_bvalid         <= 1'b0;
            s_axi_rvalid         <= 1'b0;
            s_axi_rdata          <= 32'd0;
            ctrl_start_pulse     <= 1'b0;
            ctrl_soft_rst_pulse  <= 1'b0;
            ctrl_pmu_clear_pulse <= 1'b0;
            ctrl_cg_en           <= 1'b1;
            imem_addr_reg        <= 8'd0;
            imem_lo_reg          <= 32'd0;
            dmem_addr_reg        <= 8'd0;
            vtile_addr_reg       <= 8'd0;
            qtile_addr_reg       <= 5'd0;
            imem_we              <= 1'b0;
            imem_waddr           <= 8'd0;
            imem_wdata           <= 64'd0;
            dmem_we              <= 1'b0;
            dmem_waddr           <= 8'd0;
            dmem_wdata           <= 32'd0;
            vtile_we             <= 1'b0;
            vtile_waddr          <= 8'd0;
            vtile_wdata          <= 32'd0;
            qtile_we             <= 1'b0;
            qtile_waddr          <= 5'd0;
            qtile_wdata          <= 32'd0;
        end else begin
            // Clear 1-cycle pulses
            ctrl_start_pulse     <= 1'b0;
            ctrl_soft_rst_pulse  <= 1'b0;
            ctrl_pmu_clear_pulse <= 1'b0;
            imem_we              <= 1'b0;
            dmem_we              <= 1'b0;
            vtile_we             <= 1'b0;
            qtile_we             <= 1'b0;

            // --- Write Channel ---
            if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            if (wr_fire) begin
                aw_seen      <= 1'b0;
                w_seen       <= 1'b0;
                s_axi_bvalid <= 1'b1;

                case (wr_addr[7:0])
                    8'h00: begin // CTRL
                        ctrl_start_pulse     <= wr_data[0];
                        ctrl_soft_rst_pulse  <= wr_data[1];
                        ctrl_pmu_clear_pulse <= wr_data[2];
                        ctrl_cg_en           <= wr_data[3];
                    end
                    8'h10: begin // IMEM_ADDR
                        imem_addr_reg <= wr_data[7:0];
                    end
                    8'h14: begin // IMEM_DATA_LO
                        imem_lo_reg <= wr_data;
                    end
                    8'h18: begin // IMEM_DATA_HI -> commit 64-bit instruction & auto-inc
                        imem_we       <= 1'b1;
                        imem_waddr    <= imem_addr_reg;
                        imem_wdata    <= {wr_data, imem_lo_reg};
                        imem_addr_reg <= imem_addr_reg + 8'd1;
                    end
                    8'h20: begin // DMEM_ADDR
                        dmem_addr_reg <= wr_data[7:0];
                    end
                    8'h24: begin // DMEM_DATA -> write & auto-inc
                        dmem_we       <= 1'b1;
                        dmem_waddr    <= dmem_addr_reg;
                        dmem_wdata    <= wr_data;
                        dmem_addr_reg <= dmem_addr_reg + 8'd1;
                    end
                    8'h50: begin // VTILE_ADDR
                        vtile_addr_reg <= wr_data[7:0];
                    end
                    8'h54: begin // VTILE_DATA -> write & auto-inc
                        vtile_we       <= 1'b1;
                        vtile_waddr    <= vtile_addr_reg;
                        vtile_wdata    <= wr_data;
                        vtile_addr_reg <= vtile_addr_reg + 8'd1;
                    end
                    8'h58: begin // QTILE_ADDR
                        qtile_addr_reg <= wr_data[4:0];
                    end
                    8'h5C: begin // QTILE_DATA -> write & auto-inc
                        qtile_we       <= 1'b1;
                        qtile_waddr    <= qtile_addr_reg;
                        qtile_wdata    <= wr_data;
                        qtile_addr_reg <= qtile_addr_reg + 5'd1;
                    end
                    default: ;
                endcase
            end else begin
                if (s_axi_awvalid && s_axi_awready) begin
                    aw_seen     <= 1'b1;
                    aw_addr_lat <= s_axi_awaddr;
                end
                if (s_axi_wvalid && s_axi_wready) begin
                    w_seen     <= 1'b1;
                    w_data_lat <= s_axi_wdata;
                end
            end

            // --- Read Channel ---
            if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end else if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr[7:0])
                    8'h00: s_axi_rdata <= {28'd0, ctrl_cg_en, 3'b000};
                    8'h04: s_axi_rdata <= {16'd0, stat_pc, 5'd0, stat_illegal, stat_halted, stat_running};
                    8'h08: s_axi_rdata <= SILICON_IDCODE;
                    8'h10: s_axi_rdata <= {24'd0, imem_addr_reg};
                    8'h14: s_axi_rdata <= imem_lo_reg;
                    8'h20: s_axi_rdata <= {24'd0, dmem_addr_reg};
                    8'h24: begin
                        s_axi_rdata   <= dmem_rdata;
                        dmem_addr_reg <= dmem_addr_reg + 8'd1;
                    end
                    8'h30: s_axi_rdata <= pmu_cycles;
                    8'h34: s_axi_rdata <= pmu_inst_retired;
                    8'h38: s_axi_rdata <= pmu_tc_active;
                    8'h3C: s_axi_rdata <= pmu_hbm_ops;
                    8'h40: s_axi_rdata <= last_result;
                    8'h50: s_axi_rdata <= {24'd0, vtile_addr_reg};
                    8'h54: begin
                        s_axi_rdata    <= vtile_rdata;
                        vtile_addr_reg <= vtile_addr_reg + 8'd1;
                    end
                    8'h58: s_axi_rdata <= {27'd0, qtile_addr_reg};
                    8'h5C: begin
                        s_axi_rdata    <= qtile_rdata;
                        qtile_addr_reg <= qtile_addr_reg + 5'd1;
                    end
                    default: s_axi_rdata <= 32'd0;
                endcase
            end
        end
    end

endmodule
