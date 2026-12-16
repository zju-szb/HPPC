#include "hppc/registration.hpp"
#include "local_matching.hpp"
#include "preselection.hpp"
#include "ranking.hpp"
#include "refinement.hpp"
#include "triangles.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace hppc {
namespace {

using DescriptorRows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowPose = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

detail::Descriptor descriptor_type(int dimension) {
    switch (dimension) {
    case 33:
        return detail::Descriptor::fpfh;
    case 32:
        return detail::Descriptor::fcgf;
    case 256:
        return detail::Descriptor::geotransformer;
    default:
        throw std::invalid_argument("Expected 33, 32 or 256 descriptor components");
    }
}

template <class Row> std::vector<Row> scaled_rows(const double* data, int count, double scale) {
    std::vector<Row> rows;
    rows.reserve(count);
    for (int i = 0; i < count; ++i) {
        Row row = Eigen::Map<const Row>(data + std::size_t(i) * Row::SizeAtCompileTime);
        if (scale != 1.0) {
            for (int k = 0; k < Row::SizeAtCompileTime; ++k)
                row[k] /= scale;
        }
        if (!row.allFinite() || row.cwiseAbs().maxCoeff() > 1e6)
            throw std::invalid_argument("Coordinates outside the finite spatial index range");
        rows.push_back(row);
    }
    return rows;
}

void store_pose(const Eigen::Matrix4d& pose, double scale, std::array<double, 16>& buffer) {
    Eigen::Map<RowPose> out(buffer.data());
    out = pose;
    out.topRightCorner<3, 1>() *= scale;
}

} // namespace

RegistrationResult register_clouds(CloudView source, CloudView target, int descriptor_dimension,
                                   const double* correspondences, int correspondence_count,
                                   double length_scale, int threads) {
    if (!source.xyz || !source.descriptors || !target.xyz || !target.descriptors || source.count < 3 ||
        target.count < 3 || !correspondences || correspondence_count < 1)
        throw std::invalid_argument(
            "Provide both point clouds with descriptors and a nonempty correspondence set");
    if (threads < 1 || !std::isfinite(length_scale) || length_scale <= 0.0)
        throw std::invalid_argument("Thread count and length scale must be positive");
    const auto descriptor = descriptor_type(descriptor_dimension);

    const auto rows =
        scaled_rows<detail::RawCorrespondence>(correspondences, correspondence_count, length_scale);
    const auto sx = scaled_rows<Eigen::Vector3d>(source.xyz, source.count, length_scale);
    const auto tx = scaled_rows<Eigen::Vector3d>(target.xyz, target.count, length_scale);
    const Eigen::MatrixXd sf =
        Eigen::Map<const DescriptorRows>(source.descriptors, source.count, descriptor_dimension);
    const Eigen::MatrixXd tf =
        Eigen::Map<const DescriptorRows>(target.descriptors, target.count, descriptor_dimension);
    if (!sf.allFinite() || !tf.allFinite())
        throw std::invalid_argument("Expected finite descriptor values");

    const auto prior = detail::descriptor_prior(rows, sx, tx, sf, tf);
    const auto candidates = detail::propose_triangles(rows, prior, threads);
    const auto subset = detail::preselect_hypotheses(rows, prior, sx, tx, sf, tf, candidates.poses,
                                                     candidates.seeds, threads);
    RegistrationResult result;
    result.hypothesis_count = static_cast<int>(subset.poses.size());
    result.preselected_count = static_cast<int>(subset.indices.size());
    if (subset.indices.empty())
        return result;
    const auto ref = std::find(subset.indices.begin(), subset.indices.end(), subset.reference);
    if (ref == subset.indices.end())
        throw std::logic_error("Missing reference hypothesis");
    const int reference = static_cast<int>(ref - subset.indices.begin());

    // Keep both endpoints of each fitting correspondence for joint neighborhood exclusion.
    std::vector<Eigen::Matrix4d> poses;
    std::vector<std::vector<int>> seeds;
    std::vector<detail::PoseSeeds> endpoints;
    for (int i : subset.indices) {
        poses.push_back(subset.poses[i]);
        seeds.push_back(subset.seeds[i]);
        auto& pair = endpoints.emplace_back();
        for (int row : seeds.back()) {
            if (row < 0)
                continue;
            pair.first.emplace_back(rows[row].head<3>().transpose());
            pair.second.emplace_back(rows[row].tail<3>().transpose());
        }
    }
    const detail::PairwiseMatcher matches(sx, tx, sf, tf, poses, endpoints, descriptor, threads);
    const auto rank = detail::rank_hypotheses(rows, prior, poses, seeds, matches, reference, threads);
    const auto& initial = poses.at(rank.selected);
    const auto refined = detail::refine_surface(sx, tx, initial, threads);
    store_pose(initial, length_scale, result.initial_pose);
    store_pose(refined, length_scale, result.final_pose);
    result.reference_index = subset.reference;
    result.selected_index = subset.indices[rank.selected];
    result.edge_count = rank.edge_count;
    return result;
}

} // namespace hppc
