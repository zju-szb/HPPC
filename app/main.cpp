#include <hppc/registration.hpp>

#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr auto usage =
    "Usage: hppc_register source.txt target.txt matches.txt [--indices] [--outdoor] [--threads N]\n"
    "Cloud rows: x y z d1 ... dD, with D = 32, 33 or 256.\n"
    "Match rows: xs ys zs xt yt zt, or zero-based source and target indices with --indices.\n"
    "The output is a 4 x 4 source-to-target transform in meters.\n";

struct Options {
    bool indices = false;
    double scale = 1.0;
    int threads = 1;
};

Options parse_options(int argc, char* argv[]) {
    Options opt;
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--outdoor") {
            opt.scale = 6.0;
        } else if (arg == "--indices") {
            opt.indices = true;
        } else if (arg == "--threads") {
            if (++i == argc) {
                throw std::invalid_argument("--threads needs a positive integer");
            }
            std::istringstream value(argv[i]);
            if (!(value >> opt.threads) || !value.eof() || opt.threads < 1) {
                throw std::invalid_argument("--threads needs a positive integer");
            }
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }
    return opt;
}

struct Cloud {
    std::vector<double> xyz;
    std::vector<double> descriptors;
    int dimension = 0;

    int size() const { return static_cast<int>(xyz.size() / 3); }

    hppc::CloudView view() const { return {xyz.data(), descriptors.data(), size()}; }
};

template <typename AddRow>
void read_rows(const std::string& path, AddRow add) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open " + path);
    }

    std::string line;
    std::size_t number = 0;
    std::vector<double> values;
    while (std::getline(input, line)) {
        ++number;
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek() == '#') {
            continue;
        }

        values.clear();
        try {
            double value;
            while (!row.eof()) {
                if (!(row >> value) || !std::isfinite(value) ||
                    (!row.eof() && !std::isspace(row.peek()))) {
                    throw std::invalid_argument("Expected whitespace-separated finite numbers");
                }
                values.push_back(value);
                row >> std::ws;
            }
            add(values);
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(path + ":" + std::to_string(number) + ": " + e.what());
        }
    }
    if (input.bad()) {
        throw std::runtime_error("Failed to read " + path);
    }
}

Cloud read_cloud(const std::string& path) {
    Cloud cloud;
    read_rows(path, [&](const std::vector<double>& row) {
        if (row.size() != 35 && row.size() != 36 && row.size() != 259) {
            throw std::invalid_argument("Expected XYZ followed by 32, 33 or 256 descriptor values");
        }
        const int dimension = static_cast<int>(row.size()) - 3;
        if (cloud.dimension && cloud.dimension != dimension) {
            throw std::invalid_argument("Descriptor dimension changed within the cloud");
        }
        if (cloud.size() == std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Too many points");
        }
        cloud.dimension = dimension;
        cloud.xyz.insert(cloud.xyz.end(), row.begin(), row.begin() + 3);
        cloud.descriptors.insert(cloud.descriptors.end(), row.begin() + 3, row.end());
    });
    if (cloud.size() < 3) {
        throw std::runtime_error(path + ": need at least three points");
    }
    return cloud;
}

void append_point(std::vector<double>& pairs, const Cloud& cloud, double index) {
    if (index < 0 || index >= cloud.size() || std::floor(index) != index) {
        throw std::invalid_argument("Invalid zero-based point index");
    }
    const auto first = cloud.xyz.begin() + 3 * static_cast<std::size_t>(index);
    pairs.insert(pairs.end(), first, first + 3);
}

std::vector<double> read_pairs(const std::string& path, const Cloud& source,
                               const Cloud& target, bool indices) {
    std::vector<double> pairs;
    read_rows(path, [&](const std::vector<double>& row) {
        if (pairs.size() / 6 == std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Too many correspondences");
        }
        if (indices) {
            if (row.size() != 2) {
                throw std::invalid_argument("Expected two point indices");
            }
            append_point(pairs, source, row[0]);
            append_point(pairs, target, row[1]);
        } else {
            if (row.size() != 6) {
                throw std::invalid_argument("Expected two XYZ triples per match");
            }
            pairs.insert(pairs.end(), row.begin(), row.end());
        }
    });
    if (pairs.empty()) {
        throw std::runtime_error(path + ": empty correspondence set");
    }
    return pairs;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc < 4) {
        std::cerr << usage;
        return 1;
    }

    try {
        const auto opt = parse_options(argc, argv);
        const Cloud source = read_cloud(argv[1]);
        const Cloud target = read_cloud(argv[2]);
        if (source.dimension != target.dimension) {
            throw std::invalid_argument("Source and target descriptor dimensions differ");
        }
        const auto pairs = read_pairs(argv[3], source, target, opt.indices);
        const auto result = hppc::register_clouds(
            source.view(), target.view(), source.dimension, pairs.data(),
            static_cast<int>(pairs.size() / 6), opt.scale, opt.threads);

        if (result.selected_index < 0) {
            std::cerr << "No pose could be estimated.\n";
            return 2;
        }
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (int i = 0; i < 16; ++i) {
            std::cout << result.final_pose[i] << (i % 4 == 3 ? '\n' : ' ');
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "hppc_register: " << e.what() << '\n';
        return 1;
    }
}
