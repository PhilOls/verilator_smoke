#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

struct CovHole
{
    std::uint64_t hits = 0;
    std::string hierarchy; // 'h'
    std::string bin;       // 'B'
    std::string line;      // 'l'
    std::string file;      // 'f'
};

namespace cov_detail
{

    inline std::string default_cov_dat_path()
    {
        if (const char *env = std::getenv("COV_DAT"); env && *env)
        {
            return std::string(env);
        }
        return "/home/philo/verilator_smoke/coverage.dat";
    }

    inline std::uint64_t parse_trailing_hits(std::string_view sv)
    {
        while (!sv.empty() && (sv.back() == '\r' || sv.back() == ' ' || sv.back() == '\t'))
        {
            sv.remove_suffix(1);
        }
        std::size_t end = sv.size();
        std::size_t start = end;
        while (start > 0 && std::isdigit(static_cast<unsigned char>(sv[start - 1])))
        {
            --start;
        }
        if (start == end)
        {
            return 0;
        }
        std::uint64_t val = 0;
        for (std::size_t i = start; i < end; ++i)
        {
            val = val * 10 + static_cast<std::uint64_t>(sv[i] - '0');
        }
        return val;
    }

    inline CovHole parse_record(std::string_view line)
    {
        CovHole entry;
        entry.hits = parse_trailing_hits(line);

        std::size_t pos = line.find('\x01');
        if (pos == std::string_view::npos)
        {
            return entry;
        }
        pos += 1; // skip first \x01 after "C ..."

        bool is_covergroup = false;
        while (pos < line.size())
        {
            const std::size_t next = line.find('\x01', pos);
            const std::string_view part =
                (next == std::string_view::npos) ? line.substr(pos) : line.substr(pos, next - pos);

            const std::size_t sep = part.find('\x02');
            if (sep != std::string_view::npos)
            {
                const std::string_view key = part.substr(0, sep);
                const std::string_view val = part.substr(sep + 1);
                if (key == "t" && val == "covergroup")
                {
                    is_covergroup = true;
                }
                else if (key == "h")
                {
                    entry.hierarchy.assign(val);
                }
                else if (key == "B")
                {
                    entry.bin.assign(val);
                }
                else if (key == "l")
                {
                    entry.line.assign(val);
                }
                else if (key == "f")
                {
                    entry.file.assign(val);
                }
            }

            if (next == std::string_view::npos)
            {
                break;
            }
            pos = next + 1;
        }

        if (!is_covergroup)
        {
            entry.hierarchy.clear(); // mark non-covergroup
        }
        return entry;
    }

    inline std::string json_escape(std::string_view s)
    {
        std::ostringstream oss;
        oss << '"';
        for (unsigned char ch : s)
        {
            switch (ch)
            {
            case '"':
                oss << "\\\"";
                break;
            case '\\':
                oss << "\\\\";
                break;
            case '\b':
                oss << "\\b";
                break;
            case '\f':
                oss << "\\f";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                if (ch < 0x20 || ch >= 0x7f)
                {
                    oss << "\\u00" << std::hex << std::nouppercase
                        << std::setw(2) << std::setfill('0') << static_cast<int>(ch)
                        << std::dec;
                }
                else
                {
                    oss << static_cast<char>(ch);
                }
                break;
            }
        }
        oss << '"';
        return oss.str();
    }

} // namespace cov_detail

inline std::vector<CovHole> find_covergroup_holes(
    const std::string &cov_dat_path = cov_detail::default_cov_dat_path(),
    std::string *error_out = nullptr)
{
    std::vector<CovHole> holes;

    std::ifstream in(cov_dat_path, std::ios::binary);
    if (!in)
    {
        if (error_out)
        {
            *error_out = "Failed to open coverage file: " + cov_dat_path;
        }
        return holes;
    }

    std::string line;
    while (std::getline(in, line))
    {
        if (line.rfind("C ", 0) != 0)
        {
            continue;
        }
        CovHole entry = cov_detail::parse_record(line);
        if (entry.hierarchy.empty())
        {
            continue; // not a covergroup record
        }
        if (entry.hits == 0)
        {
            holes.push_back(std::move(entry));
        }
    }

    std::sort(holes.begin(), holes.end(), [](const CovHole &a, const CovHole &b)
              { return std::tie(a.hierarchy, a.bin, a.line) < std::tie(b.hierarchy, b.bin, b.line); });

    return holes;
}

inline std::string holes_to_json(
    const std::vector<CovHole> &holes,
    const std::string &source_dat = "")
{
    std::ostringstream oss;
    oss << "{\n";
    if (!source_dat.empty())
    {
        oss << "  \"source\": " << cov_detail::json_escape(source_dat) << ",\n";
    }
    oss << "  \"type\": \"covergroup\",\n";
    oss << "  \"hole_count\": " << holes.size() << ",\n";
    oss << "  \"holes\": [\n";
    for (std::size_t i = 0; i < holes.size(); ++i)
    {
        const auto &h = holes[i];
        oss << "    {\n";
        oss << "      \"hits\": " << h.hits << ",\n";
        oss << "      \"file\": " << cov_detail::json_escape(h.file) << ",\n";
        oss << "      \"line\": " << cov_detail::json_escape(h.line) << ",\n";
        oss << "      \"hierarchy\": " << cov_detail::json_escape(h.hierarchy) << ",\n";
        oss << "      \"bin\": " << cov_detail::json_escape(h.bin) << "\n";
        oss << "    }" << (i + 1 < holes.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

inline bool write_covergroup_holes_json(
    const std::string &json_path,
    const std::vector<CovHole> &holes,
    const std::string &source_dat = "",
    std::string *error_out = nullptr)
{
    std::filesystem::path p(json_path);
    std::error_code ec;
    if (p.has_parent_path())
    {
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec)
        {
            if (error_out)
            {
                *error_out = "Failed to create JSON dir " + p.parent_path().string() + ": " + ec.message();
            }
            return false;
        }
    }

    std::ofstream out(json_path, std::ios::binary | std::ios::trunc);
    if (!out)
    {
        if (error_out)
        {
            *error_out = "Failed to open JSON output: " + json_path;
        }
        return false;
    }

    const std::string payload = holes_to_json(holes, source_dat);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!out)
    {
        if (error_out)
        {
            *error_out = "Failed writing JSON output: " + json_path;
        }
        return false;
    }
    return true;
}
