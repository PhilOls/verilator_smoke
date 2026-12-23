#include "Vcounter.h"
#include "verilated.h"
#include "verilated_vcd_c.h"
#include "verilated_cov.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include "cov_holes.hpp"
#include "cmd_runner.hpp"

namespace fs = std::filesystem;

static std::string trim_ws(std::string s)
{
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.pop_back();
    return s;
}

static std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s)
    {
        switch (c)
        {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out += c;
            break;
        }
    }
    return out;
}

static void parse_cmd_ack_header(const std::string &path, int &out_round, std::string &out_ack_id)
{
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line))
    {
        line = trim_ws(line);
        if (line.empty())
            continue;
        if (line.rfind("#", 0) != 0)
            break; // Header only lives before commands

        std::istringstream iss(line.substr(1));
        std::string tok;
        while (iss >> tok)
        {
            if (tok.rfind("round=", 0) == 0)
            {
                try
                {
                    out_round = std::stoi(tok.substr(6));
                }
                catch (...)
                {
                }
            }
            else if (tok.rfind("id=", 0) == 0)
            {
                out_ack_id = tok.substr(3);
            }
        }
        break;
    }
}

static bool inject_json_sync_fields_atomic(
    const std::string &json_path,
    int round_idx,
    std::uint64_t cycle,
    const std::string &cmd_ack_id,
    std::string *err_out)
{
    std::ifstream ifs(json_path);
    if (!ifs)
    {
        if (err_out)
            *err_out = "failed to open " + json_path + " for sync injection";
        return false;
    }
    std::ostringstream buf;
    buf << ifs.rdbuf();
    std::string content = buf.str();
    ifs.close();

    const auto brace_pos = content.find('{');
    if (brace_pos == std::string::npos)
    {
        if (err_out)
            *err_out = "invalid JSON object in " + json_path;
        return false;
    }

    std::ostringstream header;
    header << "{\n"
           << "  \"round\": " << round_idx << ",\n"
           << "  \"cycle\": " << cycle << ",\n"
           << "  \"cmd_ack_id\": \"" << json_escape(cmd_ack_id) << "\",";

    std::string patched = content.substr(0, brace_pos) + header.str() + content.substr(brace_pos + 1);

    const fs::path target(json_path);
    const fs::path tmp_path(json_path + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
        if (!ofs)
        {
            if (err_out)
                *err_out = "failed to open temp file " + tmp_path.string();
            return false;
        }
        ofs << patched;
        ofs.flush();
        if (!ofs)
        {
            if (err_out)
                *err_out = "failed writing temp file " + tmp_path.string();
            return false;
        }
    }

    std::error_code ec;
    fs::rename(tmp_path, target, ec);
    if (ec)
    {
        if (err_out)
            *err_out = "rename failed for " + target.string() + ": " + ec.message();
        return false;
    }
    return true;
}

static bool cmd_file_has_exit(const std::string &path)
{
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line))
    {
        line = trim_ws(line);
        if (line == "exit" || line == "EXIT")
            return true;
    }
    return false;
}

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    Verilated::traceEverOn(true);

    auto *dut = new Vcounter;
    auto *tfp = new VerilatedVcdC;
    dut->trace(tfp, 99);
    tfp->open("dump.vcd");

    const std::string cov_path = "coverage.dat";
    const std::string cov_dir = "/home/philo/verilator_smoke/cov";
    int cov_json_idx = 1;
    const std::string json_path1 = cov_dir + "/fcov_holes" + std::to_string(cov_json_idx) + ".json";

    vluint64_t sim_time = 0;
    std::uint64_t total_cycles = 0;
    std::string last_cmd_ack_id = "init";

    dut->clk = 0;
    dut->rst_n = 0;
    dut->en = 0;

    auto tick = [&]()
    {
        dut->clk = 0;
        dut->eval();
        tfp->dump(sim_time++);

        dut->clk = 1;
        dut->eval();
        tfp->dump(sim_time++);
        ++total_cycles;
    };

    // Hold reset for 2 cycles
    tick();
    tick();

    // Release reset and enable counting
    dut->rst_n = 1;
    dut->en = 1;

    uint8_t expected = 0;
    uint8_t nbr_cycles = 25;
    for (int i = 0; i < nbr_cycles; ++i)
    {
        tick();
        expected = static_cast<uint8_t>((expected + 1) & 0xF);
        if (dut->count != expected)
        {
            std::fprintf(stderr, "FAIL at cycle %d: got %u, expected %u\n",
                         i, dut->count, expected);
            tfp->close();
            dut->final();
            delete tfp;
            delete dut;
            return 1;
        }
    }

    std::printf("PASS: counter matched %u cycles (final count=0x%02x)\n",
                nbr_cycles, static_cast<unsigned int>(dut->count & 0xFFu));

    VerilatedCov::write(cov_path);
    std::string cov_err;
    const auto holes = find_covergroup_holes(cov_path, &cov_err);
    if (!cov_err.empty())
    {
        std::fprintf(stderr, "WARN: %s\n", cov_err.c_str());
    }
    else
    {
        std::string json_err;
        if (!write_covergroup_holes_json(json_path1, holes, cov_path, &json_err))
        {
            std::fprintf(stderr, "WARN: %s\n", json_err.c_str());
        }
        else
        {
            std::string sync_err;
            if (!inject_json_sync_fields_atomic(
                    json_path1, cov_json_idx, total_cycles, last_cmd_ack_id, &sync_err))
            {
                std::fprintf(stderr, "WARN: %s\n", sync_err.c_str());
            }
            std::printf("Wrote %zu covergroup holes to %s (round=%d)\n",
                        holes.size(), json_path1.c_str(), cov_json_idx);

            if (!holes.empty())
            {
                const std::string cmd_path = "/home/philo/verilator_smoke/cmd.txt";
                auto set_pin = [&](const std::string &pin, std::uint64_t val) -> bool
                {
                    if (pin == "rst_n")
                    {
                        dut->rst_n = static_cast<uint8_t>(val & 0x1);
                        return true;
                    }
                    if (pin == "en")
                    {
                        dut->en = static_cast<uint8_t>(val & 0x1);
                        return true;
                    }
                    if (pin == "clk")
                    {
                        dut->clk = static_cast<uint8_t>(val & 0x1);
                        return true;
                    }
                    return false;
                };

                for (;;)
                {
                    std::printf("Covergroup holes detected; waiting for %s\n", cmd_path.c_str());
                    const CmdRunStats stats = cmd_runner::wait_and_run_cmd_file(cmd_path, tick, set_pin);
                    if (stats.exit_requested)
                    {
                        break;
                    }

                    int cmd_round = -1;
                    std::string cmd_ack_id;
                    parse_cmd_ack_header(cmd_path, cmd_round, cmd_ack_id);
                    if (!cmd_ack_id.empty())
                    {
                        last_cmd_ack_id = cmd_ack_id;
                    }
                    else if (cmd_round > 0)
                    {
                        last_cmd_ack_id = "r" + std::to_string(cmd_round);
                    }
                    else
                    {
                        last_cmd_ack_id = "round_" + std::to_string(cov_json_idx);
                    }

                    const bool want_exit = cmd_file_has_exit(cmd_path);
                    std::remove(cmd_path.c_str());
                    nbr_cycles = static_cast<uint8_t>(nbr_cycles + stats.ticks_executed);

                    VerilatedCov::write(cov_path);
                    std::string cov_err_r;
                    const auto holes_r = find_covergroup_holes(cov_path, &cov_err_r);
                    if (!cov_err_r.empty())
                    {
                        std::fprintf(stderr, "WARN: %s\n", cov_err_r.c_str());
                        break;
                    }

                    std::printf("PASS: counter matched %u cycles (final count=0x%02x)\n",
                                nbr_cycles, static_cast<unsigned int>(dut->count & 0xFFu));

                    ++cov_json_idx;
                    const std::string out_json = cov_dir + "/fcov_holes" + std::to_string(cov_json_idx) + ".json";
                    std::string json_err_r;
                    if (!write_covergroup_holes_json(out_json, holes_r, cov_path, &json_err_r))
                    {
                        std::fprintf(stderr, "WARN: %s\n", json_err_r.c_str());
                        break;
                    }
                    std::string sync_err_r;
                    if (!inject_json_sync_fields_atomic(
                            out_json, cov_json_idx, total_cycles, last_cmd_ack_id, &sync_err_r))
                    {
                        std::fprintf(stderr, "WARN: %s\n", sync_err_r.c_str());
                        break;
                    }
                    std::printf("Wrote %zu covergroup holes to %s (round=%d, ack=%s)\n",
                                holes_r.size(), out_json.c_str(), cov_json_idx, last_cmd_ack_id.c_str());

                    if (holes_r.empty() || want_exit)
                        break;
                }
            }
        }
    }

    tfp->close();
    dut->final();
    delete tfp;
    delete dut;
    return 0;
}
