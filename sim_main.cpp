#include "Vcounter.h"
#include "verilated.h"
#include "verilated_vcd_c.h"
#include "verilated_cov.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include "cov_holes.hpp"
#include "cmd_runner.hpp"

static bool cmd_file_has_exit(const std::string &path)
{
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line))
    {
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r'))
            line.erase(line.begin());
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r'))
            line.pop_back();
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
            std::printf("Wrote %zu covergroup holes to %s\n", holes.size(), json_path1.c_str());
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
                    const bool want_exit = cmd_file_has_exit(cmd_path);
                    std::remove(cmd_path.c_str());
                    std::printf("Executed %zu set(s) and %zu tick(s) from %s\n",
                                stats.sets_executed, stats.ticks_executed, cmd_path.c_str());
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
                    std::printf("Wrote %zu covergroup holes to %s\n", holes_r.size(), out_json.c_str());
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
