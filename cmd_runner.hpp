#pragma once

#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

struct CmdRunStats
{
    std::size_t ticks_executed = 0;
    std::size_t sets_executed = 0;
};

namespace detail
{
    inline bool parse_u64(const std::string &token, std::uint64_t &out)
    {
        if (token == "true")
        {
            out = 1;
            return true;
        }
        if (token == "false")
        {
            out = 0;
            return true;
        }
        if (token.empty())
        {
            return false;
        }
        char *end = nullptr;
        const unsigned long long val = std::strtoull(token.c_str(), &end, 0);
        if (end == token.c_str() || *end != '\0')
        {
            return false;
        }
        out = static_cast<std::uint64_t>(val);
        return true;
    }
} // namespace detail

template <typename TickFn, typename SetFn>
inline CmdRunStats wait_and_run_cmd_file(const std::string &cmd_path,
                                         TickFn &&tick_fn,
                                         SetFn &&set_fn)
{
    while (true)
    {
        std::ifstream check(cmd_path);
        if (check.good())
        {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::ifstream in(cmd_path);
    std::string line;
    CmdRunStats stats;
    std::size_t line_no = 0;

    while (std::getline(in, line))
    {
        ++line_no;
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        const auto start = line.find_first_not_of(" \t");
        if (start == std::string::npos)
        {
            continue;
        }
        std::string trimmed = line.substr(start);
        // Strip inline comments starting with '#'
        const auto comment_pos = trimmed.find('#');
        if (comment_pos != std::string::npos)
        {
            trimmed.erase(comment_pos);
        }
        const auto end = trimmed.find_last_not_of(" \t");
        if (end == std::string::npos)
        {
            continue;
        }
        trimmed.erase(end + 1);

        std::istringstream iss(trimmed);
        std::string op;
        iss >> op;

        if (op == "tick")
        {
            std::string extra;
            if (iss >> extra)
            {
                std::fprintf(stderr, "WARN: %s:%zu ignoring unexpected arg '%s' on tick\n",
                             cmd_path.c_str(), line_no, extra.c_str());
            }
            tick_fn();
            ++stats.ticks_executed;
        }
        else if (op == "set")
        {
            std::string pin;
            std::string val_tok;
            std::uint64_t val = 0;
            if (!(iss >> pin >> val_tok) || !detail::parse_u64(val_tok, val))
            {
                std::fprintf(stderr, "WARN: %s:%zu invalid set syntax (expected: set <pin> <0|1|val>)\n",
                             cmd_path.c_str(), line_no);
                continue;
            }
            if (!set_fn(pin, val))
            {
                std::fprintf(stderr, "WARN: %s:%zu unknown primary input '%s'\n",
                             cmd_path.c_str(), line_no, pin.c_str());
                continue;
            }
            ++stats.sets_executed;
        }
        else
        {
            std::fprintf(stderr, "WARN: %s:%zu unknown cmd '%s'\n",
                         cmd_path.c_str(), line_no, op.c_str());
        }
    }

    return stats;
}
