#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace hppc::detail::preselection_detail {

using Point = Eigen::Vector3d;
using Points = std::vector<Point>;
using Pose = Eigen::Matrix4d;
using Poses = std::vector<Pose>;
using Voxel = std::array<std::int64_t, 3>;

struct Grid {
    std::vector<int> ids;
    std::vector<int> first;
};

inline Grid group(const Points& x, double width) {
    Point min = x.front();
    for (const auto& p : x) {
        min = min.cwiseMin(p);
    }
    std::vector<std::pair<Voxel, int>> cells;
    cells.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const Point v = (x[i] - min) / width;
        const Voxel k{static_cast<std::int64_t>(std::floor(v.x())),
                      static_cast<std::int64_t>(std::floor(v.y())),
                      static_cast<std::int64_t>(std::floor(v.z()))};
        cells.emplace_back(k, static_cast<int>(i));
    }
    std::sort(cells.begin(), cells.end());
    Grid g;
    g.ids.resize(x.size());
    Voxel last{};
    for (const auto& row : cells) {
        if (g.first.empty() || row.first != last) {
            g.first.push_back(row.second);
            last = row.first;
        }
        g.ids[row.second] = static_cast<int>(g.first.size()) - 1;
    }
    return g;
}

inline std::vector<int> evenly_spaced(int size, int cap) {
    std::vector<int> result(std::min(size, cap));
    if (result.size() < 2) {
        return result;
    }
    const double step = (size - 1) / static_cast<double>(result.size() - 1);
    for (std::size_t i = 0; i + 1 < result.size(); ++i) {
        result[i] = static_cast<int>(static_cast<double>(i) * step);
    }
    result.back() = size - 1;
    return result;
}

std::vector<double> dense_scores(const Points& sx, const Points& tx, const Poses& poses, int threads);

} // namespace hppc::detail::preselection_detail
