#pragma once

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

struct CmdRunStats
{
    std::size_t sets_executed = 0;
    std::size_t ticks_executed = 0;
    bool exit_requested = false;
};

namespace cmd_runner
{

    inline std::string trim_and_strip_comment(const std::string &raw)
    {
        auto hash_pos = raw.find('#');
        std::string s = (hash_pos == std::string::npos) ? raw : raw.substr(0, hash_pos);

        size_t start = 0;
        while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])))
        {
            ++start;
        }
        size_t end = s.size();
        while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1])))
        {
            --end;
        }
        return s.substr(start, end - start);
    }

    inline std::string to_lower_ascii(std::string s)
    {
        for (char &ch : s)
        {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return s;
    }

    template <typename TickFn, typename SetFn>
    inline CmdRunStats wait_and_run_cmd_file(
        const std::filesystem::path &cmd_path,
        TickFn &&on_tick,
        SetFn &&on_set,
        std::chrono::milliseconds poll_interval = std::chrono::milliseconds(50))
    {
        namespace fs = std::filesystem;

        while (!fs::exists(cmd_path))
        {
            std::this_thread::sleep_for(poll_interval);
        }

        CmdRunStats stats{};
        std::ifstream in(cmd_path);
        std::string raw_line;

        while (std::getline(in, raw_line))
        {
            std::string line = trim_and_strip_comment(raw_line);
            if (line.empty())
            {
                continue;
            }

            std::string lower = to_lower_ascii(line);
            if (lower == "exit" || lower == "done")
            {
                stats.exit_requested = true;
                break;
            }

            if (line == "tick")
            {
                on_tick();
                ++stats.ticks_executed;
                continue;
            }

            // Expected format: "set <signal> <0|1>"
            if (line.rfind("set ", 0) == 0)
            {
                auto sp1 = line.find(' ', 4);
                if (sp1 != std::string::npos)
                {
                    std::string sig = line.substr(4, sp1 - 4);
                    std::string val_str = line.substr(sp1 + 1);
                    if (val_str == "0" || val_str == "1")
                    {
                        std::uint64_t val = (val_str == "1") ? 1ULL : 0ULL;
                        on_set(sig, val);
                        ++stats.sets_executed;
                        continue;
                    }
                }
            }

            std::cerr << "WARN: " << cmd_path.string() << ": unknown cmd '" << line << "'\n";
        }

        in.close();

        std::error_code ec;
        fs::remove(cmd_path, ec);

        std::cout << "Executed " << stats.sets_executed << " set(s) and " << stats.ticks_executed
                  << " tick(s) from " << cmd_path.string() << "\n";
        std::fflush(stdout);

        return stats;
    }

} // namespace cmd_runner
