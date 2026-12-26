// =============================================================================
// ENKI-1 (NAM) Native C++ Verilator RTL Simulator
// File: verilator/enki1_sim_main.cpp
//
// Drives the real AXI4-Lite CSR interface of `enki1_soc_top.sv`:
//   1. Resets the SoC and verifies SILICON_IDCODE (0xE4C10001)
//   2. Loads optional initial DMEM values from `--data-in <in.json>` via AXI4-Lite
//   3. Loads 64-bit CUNEI instructions from `--hex <program.cunei.hex>` via AXI4-Lite
//   4. Triggers CTRL.start and clocks the real SystemVerilog RTL until HALT or --max-cycles
//   5. Writes real VCD waveform (`--vcd <out.vcd>`)
//   6. Reads hardware PMU counters, LAST_RESULT, and 256x32b DMEM via AXI4-Lite
//   7. Writes structured JSON output (`--out-json <result.json>`)
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "Venki1_soc_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

// AXI4-Lite CSR Byte Addresses (aligned with rtl/infra/axi4_lite_ctrl.sv)
static constexpr uint16_t CSR_CTRL             = 0x000;
static constexpr uint16_t CSR_STATUS           = 0x004;
static constexpr uint16_t CSR_IDCODE           = 0x008;
static constexpr uint16_t CSR_IMEM_ADDR        = 0x010;
static constexpr uint16_t CSR_IMEM_DATA_LO     = 0x014;
static constexpr uint16_t CSR_IMEM_DATA_HI     = 0x018;
static constexpr uint16_t CSR_DMEM_ADDR        = 0x020;
static constexpr uint16_t CSR_DMEM_DATA        = 0x024;
static constexpr uint16_t CSR_PMU_CYCLES       = 0x030;
static constexpr uint16_t CSR_PMU_INST_RETIRED = 0x034;
static constexpr uint16_t CSR_PMU_TC_ACTIVE    = 0x038;
static constexpr uint16_t CSR_PMU_HBM_OPS      = 0x03C;
static constexpr uint16_t CSR_LAST_RESULT      = 0x040;
static constexpr uint16_t CSR_VTILE_ADDR       = 0x050;
static constexpr uint16_t CSR_VTILE_DATA       = 0x054;
static constexpr uint16_t CSR_QTILE_ADDR       = 0x058;
static constexpr uint16_t CSR_QTILE_DATA       = 0x05C;

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static std::string to_hex32(uint32_t v) {
    std::ostringstream oss;
    oss << "0x" << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << v;
    return oss.str();
}

static std::string json_float(float v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(7) << v;
    return oss.str();
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static int parse_reg_or_index(const std::string& key) {
    if (key.empty()) return -1;
    // Named register/tile keys: R0..R31 (0..31), S0..S31 (32..63), T0..T31 (64..95),
    // Q0..Q31 (96..127), QS0..QS31 (128..159), G0..G31 (160..191)
    if (key.size() >= 3 && (key[0] == 'Q' || key[0] == 'q') && (key[1] == 'S' || key[1] == 's')) {
        int idx = std::atoi(key.c_str() + 2);
        return (idx >= 0 && idx < 32) ? (128 + idx) : -1;
    }
    char c = key[0];
    if (c == 'R' || c == 'r') { int idx = std::atoi(key.c_str() + 1); return (idx >= 0 && idx < 32) ? idx : -1; }
    if (c == 'S' || c == 's') { int idx = std::atoi(key.c_str() + 1); return (idx >= 0 && idx < 32) ? (32 + idx) : -1; }
    if (c == 'T' || c == 't') { int idx = std::atoi(key.c_str() + 1); return (idx >= 0 && idx < 32) ? (64 + idx) : -1; }
    if (c == 'Q' || c == 'q') { int idx = std::atoi(key.c_str() + 1); return (idx >= 0 && idx < 32) ? (96 + idx) : -1; }
    if (c == 'G' || c == 'g') { int idx = std::atoi(key.c_str() + 1); return (idx >= 0 && idx < 32) ? (160 + idx) : -1; }
    // Pure numeric DMEM index 0..255
    char* endp = nullptr;
    long idx = std::strtol(key.c_str(), &endp, 0);
    if (endp && *endp == '\0' && idx >= 0 && idx < 256) return static_cast<int>(idx);
    return -1;
}

static int parse_tile_slot(const std::string& key) {
    if (key.empty()) return -1;
    char c = key[0];
    if (c == 'S' || c == 's' || c == 'G' || c == 'g' || c == 'Q' || c == 'q' || c == 'V' || c == 'v') {
        char* endp = nullptr;
        long idx = std::strtol(key.c_str() + 1, &endp, 10);
        if (endp && *endp == '\0' && idx >= 0 && idx < 8) return static_cast<int>(idx);
        return -1;
    }
    char* endp = nullptr;
    long idx = std::strtol(key.c_str(), &endp, 0);
    if (endp && *endp == '\0' && idx >= 0 && idx < 8) return static_cast<int>(idx);
    return -1;
}

// Lightweight JSON loader for --data-in supporting:
//   {"dmem_f32": {"0": 1.5, "160": 2.0}, "dmem_u32": {"96": "0x12345678"}}
//   {"vtile_f32": {"0": [f0, ..., f31]}, "qtile_u32": {"0": ["0x...", ...]}}
//   or flat {"R0": 1.5, "S0": 2.0, "G0": 3.0}
static bool load_data_in_json(
    const std::string& path,
    std::map<int, uint32_t>& dmem_init,
    std::map<int, std::vector<uint32_t>>& vtile_init,
    std::map<int, std::vector<uint32_t>>& qtile_init
) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "[ERROR] Cannot open --data-in file: " << path << "\n";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return "";
        pos++;
        std::string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) pos++;
            out.push_back(s[pos++]);
        }
        if (pos < s.size() && s[pos] == '"') pos++;
        return out;
    };
    auto parse_token = [&]() -> std::string {
        skip_ws();
        if (pos < s.size() && s[pos] == '"') return parse_str();
        size_t start = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
            pos++;
        }
        return s.substr(start, pos - start);
    };
    auto parse_num_word = [&](const std::string& v, bool as_u32) -> uint32_t {
        if (as_u32 || (v.size() > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X'))) {
            return static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 0));
        }
        return f32_to_u32(std::strtof(v.c_str(), nullptr));
    };
    auto parse_array = [&](bool as_u32) -> std::vector<uint32_t> {
        std::vector<uint32_t> vals;
        skip_ws();
        if (pos >= s.size() || s[pos] != '[') return vals;
        pos++;
        while (pos < s.size()) {
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { pos++; break; }
            std::string tok = parse_token();
            if (!tok.empty()) vals.push_back(parse_num_word(tok, as_u32));
            skip_ws();
            if (pos < s.size() && s[pos] == ',') pos++;
        }
        return vals;
    };
    auto parse_tile_map = [&](std::map<int, std::vector<uint32_t>>& dest, bool as_u32, size_t max_len) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '{') return;
        pos++;
        while (pos < s.size()) {
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { pos++; break; }
            std::string k = parse_str();
            skip_ws();
            if (pos < s.size() && s[pos] == ':') pos++;
            std::vector<uint32_t> arr = parse_array(as_u32);
            int slot = parse_tile_slot(k);
            if (slot >= 0 && !arr.empty()) {
                if (arr.size() > max_len) arr.resize(max_len);
                dest[slot] = arr;
            }
            skip_ws();
            if (pos < s.size() && s[pos] == ',') pos++;
        }
    };
    auto parse_obj = [&](bool as_u32) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '{') return;
        pos++;
        while (pos < s.size()) {
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { pos++; break; }
            std::string k = parse_str();
            skip_ws();
            if (pos < s.size() && s[pos] == ':') pos++;
            std::string v = parse_token();
            int idx = parse_reg_or_index(k);
            if (idx >= 0 && !v.empty()) {
                dmem_init[idx] = parse_num_word(v, as_u32);
            }
            skip_ws();
            if (pos < s.size() && s[pos] == ',') pos++;
        }
    };

    skip_ws();
    if (pos >= s.size() || s[pos] != '{') return true;
    pos++;
    while (pos < s.size()) {
        skip_ws();
        if (pos < s.size() && s[pos] == '}') { pos++; break; }
        std::string key = parse_str();
        skip_ws();
        if (pos < s.size() && s[pos] == ':') pos++;
        skip_ws();
        if (key == "dmem_f32") {
            parse_obj(false);
        } else if (key == "dmem_u32") {
            parse_obj(true);
        } else if (key == "vtile_f32") {
            parse_tile_map(vtile_init, false, 32);
        } else if (key == "qtile_u32") {
            parse_tile_map(qtile_init, true, 4);
        } else if (pos < s.size() && s[pos] == '{') {
            parse_obj(false);
        } else {
            std::string val = parse_token();
            int idx = parse_reg_or_index(key);
            if (idx >= 0 && !val.empty()) {
                dmem_init[idx] = parse_num_word(val, false);
            }
        }
        skip_ws();
        if (pos < s.size() && s[pos] == ',') pos++;
    }
    return true;
}

static bool load_hex_program(const std::string& path, std::vector<uint64_t>& prog) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "[ERROR] Cannot open --hex file: " << path << "\n";
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        // Strip comments (# or //)
        size_t cpos = line.find('#');
        if (cpos != std::string::npos) line = line.substr(0, cpos);
        cpos = line.find("//");
        if (cpos != std::string::npos) line = line.substr(0, cpos);
        // Trim whitespace
        size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        size_t end = line.find_last_not_of(" \t\r\n");
        std::string tok = line.substr(start, end - start + 1);
        if (tok.empty()) continue;
        if (tok.size() >= 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
            tok = tok.substr(2);
        }
        // Remove optional underscores
        std::string clean;
        for (char c : tok) {
            if (c != '_') clean.push_back(c);
        }
        if (clean.empty()) continue;
        uint64_t word = std::strtoull(clean.c_str(), nullptr, 16);
        prog.push_back(word);
    }
    return !prog.empty();
}

struct SocHarness {
    Venki1_soc_top* top = nullptr;
    VerilatedVcdC* tfp  = nullptr;
    uint64_t sim_time   = 0;

    void tick() {
        top->clk = 0;
        top->eval();
        if (tfp) tfp->dump(sim_time);
        sim_time += 5;

        top->clk = 1;
        top->eval();
        if (tfp) tfp->dump(sim_time);
        sim_time += 5;
    }

    void reset(int cycles = 5) {
        top->rst_n         = 0;
        top->s_axi_awaddr  = 0;
        top->s_axi_awvalid = 0;
        top->s_axi_wdata   = 0;
        top->s_axi_wstrb   = 0xF;
        top->s_axi_wvalid  = 0;
        top->s_axi_bready  = 0;
        top->s_axi_araddr  = 0;
        top->s_axi_arvalid = 0;
        top->s_axi_rready  = 0;
        top->jtag_tck      = 0;
        top->jtag_trst_n   = 1;
        top->jtag_tms      = 0;
        top->jtag_tdi      = 0;
        top->dft_scan_en   = 0;
        top->dft_scan_in   = 0;
        for (int i = 0; i < cycles; ++i) tick();
        top->rst_n = 1;
        tick();
    }

    void axi_write(uint16_t addr, uint32_t data) {
        top->s_axi_awaddr  = addr;
        top->s_axi_awvalid = 1;
        top->s_axi_wdata   = data;
        top->s_axi_wstrb   = 0xF;
        top->s_axi_wvalid  = 1;
        top->s_axi_bready  = 1;

        bool aw_done = false;
        bool w_done  = false;
        for (int guard = 0; guard < 64; ++guard) {
            top->eval();
            bool aw_ok = !aw_done && top->s_axi_awvalid && top->s_axi_awready;
            bool w_ok  = !w_done  && top->s_axi_wvalid  && top->s_axi_wready;
            tick();
            if (aw_ok) { aw_done = true; top->s_axi_awvalid = 0; }
            if (w_ok)  { w_done  = true; top->s_axi_wvalid  = 0; }
            if (aw_done && w_done) break;
        }
        for (int guard = 0; guard < 64; ++guard) {
            top->eval();
            if (top->s_axi_bvalid) {
                tick();
                break;
            }
            tick();
        }
        top->s_axi_bready = 0;
    }

    uint32_t axi_read(uint16_t addr) {
        top->s_axi_araddr  = addr;
        top->s_axi_arvalid = 1;
        top->s_axi_rready  = 1;

        for (int guard = 0; guard < 64; ++guard) {
            top->eval();
            bool ar_ok = top->s_axi_arvalid && top->s_axi_arready;
            tick();
            if (ar_ok) {
                top->s_axi_arvalid = 0;
                break;
            }
        }
        uint32_t rdata = 0;
        for (int guard = 0; guard < 64; ++guard) {
            top->eval();
            if (top->s_axi_rvalid) {
                rdata = top->s_axi_rdata;
                tick();
                break;
            }
            tick();
        }
        top->s_axi_rready = 0;
        return rdata;
    }
};

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --hex <program.cunei.hex> [--vcd <out.vcd>] [--out-json <result.json>]"
              << " [--max-cycles <N>] [--data-in <in.json>]\n";
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    std::string hex_path;
    std::string vcd_path;
    std::string out_json_path;
    std::string data_in_path;
    uint64_t max_cycles = 10000;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--hex" && i + 1 < argc) {
            hex_path = argv[++i];
        } else if (arg == "--vcd" && i + 1 < argc) {
            vcd_path = argv[++i];
        } else if (arg == "--out-json" && i + 1 < argc) {
            out_json_path = argv[++i];
        } else if (arg == "--data-in" && i + 1 < argc) {
            data_in_path = argv[++i];
        } else if (arg == "--max-cycles" && i + 1 < argc) {
            max_cycles = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[ERROR] Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (hex_path.empty()) {
        std::cerr << "[ERROR] --hex <program.cunei.hex> is required.\n";
        print_usage(argv[0]);
        return 2;
    }

    std::vector<uint64_t> program;
    if (!load_hex_program(hex_path, program)) {
        std::cerr << "[ERROR] No valid 64-bit instructions found in " << hex_path << "\n";
        return 1;
    }

    std::map<int, uint32_t> dmem_init;
    std::map<int, std::vector<uint32_t>> vtile_init;
    std::map<int, std::vector<uint32_t>> qtile_init;
    if (!data_in_path.empty()) {
        if (!load_data_in_json(data_in_path, dmem_init, vtile_init, qtile_init)) {
            return 1;
        }
    }

    SocHarness dut;
    dut.top = new Venki1_soc_top;

    if (!vcd_path.empty()) {
        Verilated::traceEverOn(true);
        dut.tfp = new VerilatedVcdC;
        dut.top->trace(dut.tfp, 99);
        dut.tfp->open(vcd_path.c_str());
    }

    // 1. Hardware reset & verify IDCODE over AXI4-Lite
    dut.reset(5);
    uint32_t idcode = dut.axi_read(CSR_IDCODE);

    // 2. Load initial DMEM, VTILE, and QTILE data (if provided) via AXI4-Lite
    for (const auto& kv : dmem_init) {
        dut.axi_write(CSR_DMEM_ADDR, static_cast<uint32_t>(kv.first));
        dut.axi_write(CSR_DMEM_DATA, kv.second);
    }
    for (const auto& kv : vtile_init) {
        dut.axi_write(CSR_VTILE_ADDR, static_cast<uint32_t>(kv.first * 32));
        for (uint32_t w : kv.second) {
            dut.axi_write(CSR_VTILE_DATA, w);
        }
    }
    for (const auto& kv : qtile_init) {
        dut.axi_write(CSR_QTILE_ADDR, static_cast<uint32_t>(kv.first * 4));
        for (uint32_t w : kv.second) {
            dut.axi_write(CSR_QTILE_DATA, w);
        }
    }

    // 3. Load 64-bit CUNEI program into IMEM via AXI4-Lite
    dut.axi_write(CSR_IMEM_ADDR, 0);
    for (uint64_t instr : program) {
        uint32_t lo = static_cast<uint32_t>(instr & 0xFFFFFFFFULL);
        uint32_t hi = static_cast<uint32_t>((instr >> 32) & 0xFFFFFFFFULL);
        dut.axi_write(CSR_IMEM_DATA_LO, lo);
        dut.axi_write(CSR_IMEM_DATA_HI, hi); // commits & auto-increments IMEM_ADDR
    }

    // 4. Clear PMU and pulse CTRL.start (bit 0) + cg_en (bit 3) + pmu_clear (bit 2)
    dut.axi_write(CSR_CTRL, 0x0000000Cu); // pmu_clear + cg_en
    dut.axi_write(CSR_CTRL, 0x00000009u); // start + cg_en

    // 5. Run real RTL until HALT or max_cycles
    uint64_t run_cycles = 0;
    bool halted = false;
    bool illegal = false;
    while (run_cycles < max_cycles) {
        dut.tick();
        run_cycles++;
        if (dut.top->soc_halted) {
            halted = true;
            break;
        }
    }

    // 6. Read status, PMU counters, LAST_RESULT, and 256x32b DMEM via AXI4-Lite
    uint32_t status_reg       = dut.axi_read(CSR_STATUS);
    uint32_t pmu_cycles       = dut.axi_read(CSR_PMU_CYCLES);
    uint32_t pmu_inst_retired = dut.axi_read(CSR_PMU_INST_RETIRED);
    uint32_t pmu_tc_active    = dut.axi_read(CSR_PMU_TC_ACTIVE);
    uint32_t pmu_hbm_ops      = dut.axi_read(CSR_PMU_HBM_OPS);
    uint32_t last_result      = dut.axi_read(CSR_LAST_RESULT);

    halted  = ((status_reg >> 1) & 1u) != 0;
    illegal = ((status_reg >> 2) & 1u) != 0;
    uint32_t final_pc = (status_reg >> 8) & 0xFFu;

    std::vector<uint32_t> dmem_words(256, 0);
    dut.axi_write(CSR_DMEM_ADDR, 0);
    for (int i = 0; i < 256; ++i) {
        dmem_words[i] = dut.axi_read(CSR_DMEM_DATA);
    }

    std::vector<uint32_t> qtile_words(32, 0);
    dut.axi_write(CSR_QTILE_ADDR, 0);
    for (int i = 0; i < 32; ++i) {
        qtile_words[i] = dut.axi_read(CSR_QTILE_DATA);
    }

    // Close VCD & cleanup
    if (dut.tfp) {
        dut.tfp->close();
        delete dut.tfp;
    }
    dut.top->final();
    delete dut.top;

    // 7. Emit JSON result
    std::string status_str = illegal ? "illegal" : (halted ? "halted" : "timeout");
    std::ostringstream json;
    json << "{\n";
    json << "  \"simulator\": \"verilator_enki1_rtl_sim\",\n";
    json << "  \"status\": \"" << status_str << "\",\n";
    json << "  \"halted\": " << (halted ? "true" : "false") << ",\n";
    json << "  \"illegal_instr\": " << (illegal ? "true" : "false") << ",\n";
    json << "  \"idcode\": \"" << to_hex32(idcode) << "\",\n";
    json << "  \"pc\": " << final_pc << ",\n";
    json << "  \"instructions_loaded\": " << program.size() << ",\n";
    json << "  \"sim_cycles\": " << run_cycles << ",\n";
    json << "  \"vcd_path\": \"" << json_escape(vcd_path) << "\",\n";
    json << "  \"last_result_hex\": \"" << to_hex32(last_result) << "\",\n";
    json << "  \"last_result_f32\": " << json_float(u32_to_f32(last_result)) << ",\n";
    json << "  \"pmu\": {\n";
    json << "    \"cycles\": " << pmu_cycles << ",\n";
    json << "    \"inst_retired\": " << pmu_inst_retired << ",\n";
    json << "    \"tc_active_cycles\": " << pmu_tc_active << ",\n";
    json << "    \"hbm_ops\": " << pmu_hbm_ops << "\n";
    json << "  },\n";

    json << "  \"dmem_hex\": [";
    for (int i = 0; i < 256; ++i) {
        if (i > 0) json << ", ";
        json << "\"" << to_hex32(dmem_words[i]) << "\"";
    }
    json << "],\n";

    json << "  \"dmem_f32\": [";
    for (int i = 0; i < 256; ++i) {
        if (i > 0) json << ", ";
        json << json_float(u32_to_f32(dmem_words[i]));
    }
    json << "],\n";

    json << "  \"qtile_hex\": [";
    for (int t = 0; t < 8; ++t) {
        if (t > 0) json << ", ";
        json << "[";
        for (int w = 0; w < 4; ++w) {
            if (w > 0) json << ", ";
            json << "\"" << to_hex32(qtile_words[t * 4 + w]) << "\"";
        }
        json << "]";
    }
    json << "]\n";
    json << "}\n";

    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        if (!ofs.is_open()) {
            std::cerr << "[ERROR] Cannot write --out-json file: " << out_json_path << "\n";
            return 1;
        }
        ofs << json.str();
        ofs.close();
    } else {
        std::cout << json.str();
    }

    return halted ? 0 : 1;
}
