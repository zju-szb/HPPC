#include "point_tree.hpp"
#include "scipy_kdtree/ckdtree_decl.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace hppc::detail {
namespace {
using Point = Eigen::Vector3d;
using Points = std::vector<Point>;
} // namespace

class PointTree::Impl {
public:
    explicit Impl(const Points& points) {
        if (points.empty() || points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("PointTree requires a nonempty cloud of int-indexed points");
        data.reserve(points.size() * 3);
        for (const auto& p : points) {
            if (!p.allFinite())
                throw std::invalid_argument("PointTree requires finite points");
            data.insert(data.end(), p.data(), p.data() + 3);
        }
        Eigen::Vector3d lo = points.front(), hi = points.front();
        for (const auto& p : points) {
            lo = lo.cwiseMin(p);
            hi = hi.cwiseMax(p);
        }
        std::copy_n(lo.data(), 3, minimum.data());
        std::copy_n(hi.data(), 3, maximum.data());
        indices.resize(points.size());
        std::iota(indices.begin(), indices.end(), ckdtree_intp_t{0});
        tree.n = static_cast<ckdtree_intp_t>(points.size());
        tree.m = 3;
        tree.leafsize = 16;
        tree.raw_data = data.data();
        tree.raw_indices = indices.data();
        tree.raw_mins = minimum.data();
        tree.raw_maxes = maximum.data();
        tree.tree_buffer = &nodes;
        auto min_work = minimum, max_work = maximum;
        build_ckdtree(&tree, 0, tree.n, max_work.data(), min_work.data(), 1, 1);
        tree.ctree = nodes.data();
        tree.size = static_cast<ckdtree_intp_t>(nodes.size());
        for (auto& node : nodes) {
            node.less = node.split_dim < 0 ? nullptr : nodes.data() + node._less;
            node.greater = node.split_dim < 0 ? nullptr : nodes.data() + node._greater;
        }
    }

    ckdtree tree{};
    std::vector<double> data;
    std::vector<ckdtree_intp_t> indices;
    std::vector<ckdtreenode> nodes;
    std::array<double, 3> minimum{}, maximum{};
};

PointTree::PointTree(const Points& points) : impl_(std::make_unique<Impl>(points)) {}
PointTree::~PointTree() = default;
PointTree::PointTree(PointTree&&) noexcept = default;
PointTree& PointTree::operator=(PointTree&&) noexcept = default;
std::size_t PointTree::size() const noexcept {
    return static_cast<std::size_t>(impl_->tree.n);
}

void PointTree::query(const Point& point, int count, double radius, double* distances, int* ids) const {
    constexpr auto ranks = [] {
        std::array<ckdtree_intp_t, 64> result{};
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = static_cast<ckdtree_intp_t>(i + 1);
        return result;
    }();
    if (count <= 0 || count > static_cast<int>(ranks.size()) || !(radius >= 0.) || !point.allFinite())
        throw std::invalid_argument("Expected finite query with 1 to 64 ranks and nonnegative radius");
    std::array<ckdtree_intp_t, ranks.size()> index;
    query_knn(&impl_->tree, distances, index.data(), point.data(), 1, ranks.data(), count, count, 0., 2.,
              radius);
    for (int i = 0; i < count; ++i)
        ids[i] = index[i] == impl_->tree.n ? -1 : static_cast<int>(index[i]);
}

} // namespace hppc::detail
