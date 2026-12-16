#pragma once

#include <Eigen/Core>

#include <vector>

namespace hppc::detail {

struct Hypotheses {
    std::vector<Eigen::Matrix4d> poses;
    std::vector<std::vector<int>> seeds;
};

Hypotheses propose_triangles(const std::vector<Eigen::Matrix<double, 1, 6>>& raw,
                             const std::vector<double>& prior, int workers = 1);

} // namespace hppc::detail
