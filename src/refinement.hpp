#pragma once

#include <Eigen/Core>
#include <vector>

namespace hppc::detail {

// Refine one pose using even-indexed points from both clouds.
Eigen::Matrix4d refine_surface(const std::vector<Eigen::Vector3d>& source,
                               const std::vector<Eigen::Vector3d>& target,
                               const Eigen::Matrix4d& initial, int threads = 1);

} // namespace hppc::detail
