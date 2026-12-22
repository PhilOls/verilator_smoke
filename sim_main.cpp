#include "Vcounter.h"
#include "verilated.h"
#include "verilated_vcd_c.h"
#include "verilated_cov.h"
#include <cstdint>
#include <cstdio>
#include "cov_holes.hpp"

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    Verilated::traceEverOn(true);

    auto *dut = new Vcounter;
    auto *tfp = new VerilatedVcdC;
    dut->trace(tfp, 99);
    tfp->open("dump.vcd");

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

    std::printf("PASS: counter matched %u cycles (final count=%u), wrote dump.vcd\n",
                nbr_cycles, dut->count);

    tfp->close();
    std::string cov_path = "coverage.dat";
    VerilatedCov::write(cov_path);
    std::string cov_err;
    const auto holes = find_covergroup_holes(cov_path, &cov_err);
    if (!cov_err.empty())
    {
        std::fprintf(stderr, "WARN: %s\n", cov_err.c_str());
    }
    else
    {
        const std::string json_path = "/home/philo/verilator_smoke/cov/fcov_holes.json";
        std::string json_err;
        if (!write_covergroup_holes_json(json_path, holes, cov_path, &json_err))
        {
            std::fprintf(stderr, "WARN: %s\n", json_err.c_str());
        }
        else
        {
            std::printf("Wrote %zu covergroup holes to %s\n", holes.size(), json_path.c_str());
        }
    }
    dut->final();
    delete tfp;
    delete dut;
    return 0;
}
