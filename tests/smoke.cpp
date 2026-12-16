#include <hppc/registration.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check_pose(double scale, int dimension, int threads) {
    constexpr int n = 96;
    std::vector<double> source, target, matches;
    std::vector<double> features(n * dimension);

    // A quarter turn about Z followed by translation. Keep the points asymmetric.
    for (int i = 0; i < n; ++i) {
        const double x = scale * (0.23 * (i % 8) + 0.003 * (i % 11));
        const double y = scale * (0.31 * ((i / 8) % 4) + 0.005 * (i % 7));
        const double z = scale * (0.27 * (i / 32) + 0.007 * (i % 13));
        source.insert(source.end(), {x, y, z});
        target.insert(target.end(), {-y + scale, x - 0.5 * scale, z + 0.2 * scale});
        features[i * dimension + i % dimension] = 1.0;
        features[i * dimension + (i + 1) % dimension] = (i / dimension + 1) * 0.1;
    }

    for (int i = 0; i < n; ++i) {
        const int j = i % 4 == 0 ? (i + 13) % n : i;
        const auto a = source.begin() + 3 * i;
        const auto b = target.begin() + 3 * j;
        matches.insert(matches.end(), a, a + 3);
        matches.insert(matches.end(), b, b + 3);
    }

    const auto result = hppc::register_clouds(
        {source.data(), features.data(), n}, {target.data(), features.data(), n},
        dimension, matches.data(), n, scale, threads);
    if (result.selected_index < 0 || result.selected_index >= result.hypothesis_count ||
        result.reference_index < 0 || result.reference_index >= result.hypothesis_count ||
        result.preselected_count < 1 || result.preselected_count > result.hypothesis_count) {
        throw std::runtime_error("Invalid pose selection");
    }

    const std::array<double, 16> expected = {
        0, -1, 0, scale,
        1,  0, 0, -0.5 * scale,
        0,  0, 1, 0.2 * scale,
        0,  0, 0, 1
    };
    for (std::size_t i = 0; i < expected.size(); ++i) {
        for (double value : {result.initial_pose[i], result.final_pose[i]}) {
            if (!std::isfinite(value) || std::abs(value - expected[i]) > 1e-7) {
                throw std::runtime_error("Incorrect source-to-target transform");
            }
        }
    }
}

void check_invalid_inputs() {
    const double xyz[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const double features[3 * 32] = {};
    const double pairs[] = {0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0};
    const hppc::CloudView cloud{xyz, features, 3};

    // Two correspondences cannot define a triplet. This is a valid no-pose result.
    const auto result = hppc::register_clouds(cloud, cloud, 32, pairs, 2);
    if (result.selected_index >= 0 || result.hypothesis_count != 0) {
        throw std::runtime_error("Unexpected pose from two correspondences");
    }
    try {
        hppc::register_clouds(cloud, cloud, 31, pairs, 2);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Unsupported descriptor dimension was accepted");
}

} // namespace

int main() {
    try {
        for (int dimension : {32, 33, 256}) {
            check_pose(1.0, dimension, 1);
            check_pose(6.0, dimension, 2);
        }
        check_invalid_inputs();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
