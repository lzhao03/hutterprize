#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::size_t kAlphabet = 256;
constexpr std::size_t kMaxEntries = 65536;
constexpr int kMaxOrder = 4;
constexpr std::size_t kPositionsPerChunk = 4096;

struct Entry {
    std::uint64_t total = 0;
    std::uint32_t distinct = 0;
    std::array<std::uint32_t, kAlphabet> counts{};
    std::vector<std::uint8_t> symbols;
};

struct Table {
    std::unordered_map<std::uint32_t, std::unique_ptr<Entry>> entries;
    std::deque<std::uint32_t> insertion_order;
};

std::uint32_t suffix_key(const std::vector<std::uint8_t>& data, std::size_t position, int order) {
    std::uint32_t key = 0;
    for (int j = 0; j < order; ++j) {
        key = (key << 8) | data[position - static_cast<std::size_t>(order) + static_cast<std::size_t>(j)];
    }
    return key;
}

Entry& get_or_create(Table& table, std::uint32_t key) {
    auto it = table.entries.find(key);
    if (it != table.entries.end()) {
        return *it->second;
    }
    if (table.entries.size() >= kMaxEntries) {
        std::uint32_t oldest = table.insertion_order.front();
        table.insertion_order.pop_front();
        table.entries.erase(oldest);
    }
    auto inserted = table.entries.emplace(key, std::make_unique<Entry>());
    table.insertion_order.push_back(key);
    return *inserted.first->second;
}

}  // namespace

int main(int argc, char** argv) {
    const bool gate_stats = argc == 6 && std::string(argv[5]) == "--gate-stats";
    if (argc != 5 && !gate_stats) {
        std::cerr << "usage: ppm_features INPUT OFFSET BYTES OUTPUT [--gate-stats]\n";
        return 2;
    }
    const std::string input_path = argv[1];
    const std::uint64_t offset = std::stoull(argv[2]);
    const std::uint64_t byte_count = std::stoull(argv[3]);
    const std::string output_path = argv[4];
    if (byte_count == 0) {
        std::cerr << "byte count must be positive\n";
        return 2;
    }

    std::ifstream input(input_path, std::ios::binary);
    if (!input) {
        std::cerr << "cannot open input\n";
        return 1;
    }
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!input) {
        std::cerr << "cannot seek input\n";
        return 1;
    }
    std::vector<std::uint8_t> data(static_cast<std::size_t>(byte_count));
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(byte_count));
    if (static_cast<std::uint64_t>(input.gcount()) != byte_count) {
        std::cerr << "short input read\n";
        return 1;
    }

    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::cerr << "cannot open output\n";
        return 1;
    }

    std::array<Table, kMaxOrder + 1> tables;
    tables[0].entries.emplace(0, std::make_unique<Entry>());
    tables[0].insertion_order.push_back(0);

    std::array<double, kAlphabet> probabilities;
    std::vector<std::uint8_t> buffer(kPositionsPerChunk * kAlphabet);

    for (std::size_t position = 0; position < data.size(); ++position) {
        probabilities.fill(1.0 / static_cast<double>(kAlphabet));
        const int order_limit = static_cast<int>(position) < kMaxOrder
            ? static_cast<int>(position)
            : kMaxOrder;
        for (int order = 0; order <= order_limit; ++order) {
            const std::uint32_t key = suffix_key(data, position, order);
            auto found = tables[order].entries.find(key);
            if (found == tables[order].entries.end()) {
                continue;
            }
            const Entry& entry = *found->second;
            if (entry.total == 0) {
                continue;
            }
            const double denominator = static_cast<double>(entry.total) + static_cast<double>(entry.distinct);
            const double scale = static_cast<double>(entry.distinct) / denominator;
            for (double& probability : probabilities) {
                probability *= scale;
            }
            for (const std::uint8_t symbol : entry.symbols) {
                probabilities[symbol] += static_cast<double>(entry.counts[symbol]) / denominator;
            }
        }

        const std::uint8_t target = data[position];
        if (gate_stats) {
            const auto best = std::max_element(probabilities.begin(), probabilities.end());
            const std::uint8_t guess = static_cast<std::uint8_t>(best - probabilities.begin());
            output.write(reinterpret_cast<const char*>(&guess), sizeof(guess));
            output.write(reinterpret_cast<const char*>(&*best), sizeof(double));
            output.write(reinterpret_cast<const char*>(&probabilities[target]), sizeof(double));
        } else {
            std::uint8_t* destination = buffer.data() + (position % kPositionsPerChunk) * kAlphabet;
            for (std::size_t symbol = 0; symbol < kAlphabet; ++symbol) {
                const double quantized = std::nearbyint(-8.0 * std::log2(probabilities[symbol]));
                long clamped = static_cast<long>(quantized);
                if (clamped < 0) {
                    clamped = 0;
                } else if (clamped > 255) {
                    clamped = 255;
                }
                destination[symbol] = static_cast<std::uint8_t>(clamped);
            }
        }

        for (int order = 0; order <= order_limit; ++order) {
            const std::uint32_t key = suffix_key(data, position, order);
            Entry& entry = get_or_create(tables[order], key);
            entry.total += 1;
            if (entry.counts[target] == 0) {
                entry.distinct += 1;
                entry.symbols.push_back(target);
            }
            entry.counts[target] += 1;
        }

        if (!gate_stats && (position + 1) % kPositionsPerChunk == 0) {
            output.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
            if (!output) {
                std::cerr << "output write failed\n";
                return 1;
            }
        }
    }

    const std::size_t remainder = data.size() % kPositionsPerChunk;
    if (!gate_stats && remainder != 0) {
        output.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(remainder * kAlphabet));
    }
    output.close();
    if (!output) {
        std::cerr << "output close failed\n";
        return 1;
    }
    return 0;
}
