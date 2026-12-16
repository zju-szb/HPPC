#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <vector>

namespace hppc::detail {

class PointTree {
public:
    explicit PointTree(const std::vector<Eigen::Vector3d>& points);
    ~PointTree();
    PointTree(PointTree&&) noexcept;
    PointTree& operator=(PointTree&&) noexcept;
    std::size_t size() const noexcept;

    // Up to 64 neighbors, ascending distance. Missing neighbors use id -1 and +inf distance.
    // The radius bound is strict, as in scipy.spatial.cKDTree.query.
    void query(const Eigen::Vector3d& point, int count, double radius, double* distances,
               int* ids) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hppc::detail
