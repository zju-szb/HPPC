#include "point_tree.hpp"
#include "local_matching.hpp"

#include "parallel.hpp"
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace hppc::detail {
namespace {

using Point = Eigen::Vector3d;
using Points = std::vector<Point>;
using Poses = std::vector<Eigen::Matrix4d>;
using Features = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr int probe_cap = 128;
constexpr int near_count = 6;
constexpr int decoy_count = 28;
constexpr double near_radius = .16;
constexpr double decoy_inner = .20;
constexpr double decoy_outer = .45;
constexpr double seed_halo = .18;
constexpr double infinity = std::numeric_limits<double>::infinity();

double square(double value) {
    return value * value;
}

// Fixed reduction order keeps descriptor ties reproducible.
double pairwise_sum(const double* values, int count) {
    if (count < 8)
        return std::accumulate(values, values + count, -0.);
    std::array<double, 8> accum;
    std::copy_n(values, accum.size(), accum.begin());
    const int block_end = count - count % 8;
    for (int i = 8; i < block_end; i += 8)
        for (int j = 0; j < 8; ++j)
            accum[j] += values[i + j];
    const double sum = ((accum[0] + accum[1]) + (accum[2] + accum[3])) +
                       ((accum[4] + accum[5]) + (accum[6] + accum[7]));
    return std::accumulate(values + block_end, values + count, sum);
}

double feature_dot(const double* a, const double* b, int count) {
    double even = 0.;
    double odd = 0.;
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        for (int j = 6; j >= 0; j -= 2) {
            even += a[i + j] * b[i + j];
            odd += a[i + j + 1] * b[i + j + 1];
        }
    }
    for (; i + 2 <= count; i += 2) {
        even += a[i] * b[i];
        odd += a[i + 1] * b[i + 1];
    }
    if (i < count)
        even += a[i] * b[i];
    return even + odd;
}

double dot3(const Point& a, const Point& b) {
    return (a.x() * b.x() + a.z() * b.z()) + a.y() * b.y();
}

struct Grid {
    std::vector<int> labels;
    std::vector<int> first;
};

Grid grid(const Points& points, double width) {
    Point origin = points.front();
    for (const auto& p : points)
        origin = origin.cwiseMin(p);
    std::vector<std::pair<std::array<std::int64_t, 3>, int>> order;
    order.reserve(points.size());
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        std::array<std::int64_t, 3> cell{};
        for (int axis = 0; axis < 3; ++axis)
            cell[axis] = static_cast<std::int64_t>(std::floor((points[i][axis] - origin[axis]) / width));
        order.emplace_back(cell, i);
    }
    std::sort(order.begin(), order.end());
    Grid result;
    result.labels.resize(points.size());
    auto previous = order.front().first;
    result.first.push_back(order.front().second);
    for (const auto& [cell, index] : order) {
        if (cell != previous) {
            previous = cell;
            result.first.push_back(index);
        }
        result.labels[index] = static_cast<int>(result.first.size()) - 1;
    }
    return result;
}

std::vector<int> select_probes(const Points& points, const Grid& regions) {
    const auto fine = grid(points, .11);
    std::vector<std::pair<int, int>> ordered;
    ordered.reserve(fine.first.size());
    for (int index : fine.first)
        ordered.emplace_back(regions.labels[index], index);
    std::sort(ordered.begin(), ordered.end());
    std::vector<std::tuple<int, int, int>> stratified;
    stratified.reserve(ordered.size());
    int region_id = -1, depth = 0;
    for (const auto& [region, point] : ordered) {
        if (region != region_id) {
            region_id = region;
            depth = 0;
        }
        stratified.emplace_back(depth++, region, point);
    }
    std::sort(stratified.begin(), stratified.end());
    std::vector<int> result;
    for (std::size_t i = 0; i < std::min<std::size_t>(probe_cap, stratified.size()); ++i)
        result.push_back(std::get<2>(stratified[i]));
    return result;
}

Points indexed_points(const Points& source, const std::vector<int>& indices) {
    Points result;
    result.reserve(indices.size());
    for (int index : indices)
        result.push_back(source[index]);
    return result;
}

class Halo {
public:
    explicit Halo(const Points& anchors) {
        if (anchors.empty())
            return;
        origin_ = anchors.front();
        for (const auto& anchor : anchors) {
            const Point offset = anchor - origin_;
            anchors_.emplace_back(offset, dot3(offset, offset));
        }
    }

    bool empty() const noexcept { return anchors_.empty(); }

    bool safe(const Point& point) const {
        if (empty())
            return true;
        const Point offset = point - origin_;
        const double squared = dot3(offset, offset);
        for (const auto& [anchor, anchor_squared] : anchors_) {
            const double cross =
                (offset.x() * anchor.x() + offset.y() * anchor.y()) + offset.z() * anchor.z();
            if (squared + anchor_squared - 2. * cross <= square(seed_halo))
                return false;
        }
        return true;
    }

private:
    Point origin_ = Point::Zero();
    std::vector<std::pair<Point, double>> anchors_;
};

class Cloud {
public:
    Cloud(const Points& points, const Eigen::MatrixXd& features, const std::vector<PoseSeeds>& seeds,
          bool reverse, Descriptor descriptor, unsigned workers)
        : xyz(points), tree(xyz), regions(grid(xyz, .48)), probes(select_probes(xyz, regions)),
          decoys(grid(xyz, .115).first), decoy_tree(indexed_points(xyz, decoys)),
          descriptor_kind(descriptor), feature(features), described(xyz.size()),
          normals(xyz.size(), Point::Zero()), reliability(xyz.size(), 0.f),
          safe(seeds.size(), std::vector<std::uint8_t>(xyz.size(), 1)) {
        const int dimension = descriptor_dimension(descriptor);
        if (feature.rows() != static_cast<Eigen::Index>(xyz.size()) || feature.cols() != dimension ||
            !feature.allFinite())
            throw std::invalid_argument("Expected finite descriptors aligned with the point cloud");
        for (const auto& pair : seeds)
            halos.emplace_back(reverse ? pair.second : pair.first);
        parallel_for(xyz.size(), workers, [&](std::size_t row) {
            std::array<double, 256> squared{};
            auto* values = feature.data() + row * dimension;
            for (int k = 0; k < dimension; ++k)
                squared[k] = square(values[k]);
            const double length = std::sqrt(pairwise_sum(squared.data(), dimension));
            described[row] = length > 1e-12;
            for (int k = 0; k < dimension; ++k)
                values[k] /= std::max(length, 1e-12);
            if (xyz.size() >= 6)
                normal_info(row);
        });
        parallel_for(halos.size(), workers, [&](std::size_t slot) {
            if (halos[slot].empty())
                return;
            for (std::size_t row = 0; row < xyz.size(); ++row)
                safe[slot][row] = halos[slot].safe(xyz[row]);
        });
    }

    double affinity(int row, const Cloud& target, int id) const {
        const int dimension = static_cast<int>(feature.cols());
        double value = feature_dot(feature.data() + row * dimension,
                                   target.feature.data() + id * dimension, dimension);
        if (descriptor_kind != Descriptor::fpfh)
            value = .5 + .5 * value;
        return std::clamp(value, 0., 1.);
    }

    Points xyz;
    PointTree tree;
    Grid regions;
    std::vector<int> probes, decoys;
    PointTree decoy_tree;
    Descriptor descriptor_kind;
    Features feature;
    std::vector<std::uint8_t> described;
    Points normals;
    std::vector<float> reliability;
    std::vector<Halo> halos;
    std::vector<std::vector<std::uint8_t>> safe;

private:
    void normal_info(std::size_t row) {
        const int count = static_cast<int>(std::min<std::size_t>(xyz.size(), 20));
        std::array<int, 20> ids;
        std::array<double, 20> dists;
        tree.query(xyz[row], count, infinity, dists.data(), ids.data());
        Point mean = Point::Zero();
        for (int i = 0; i < count; ++i)
            mean += xyz[ids[i]];
        mean /= count;
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (int i = 0; i < count; ++i) {
            const Point offset = xyz[ids[i]] - mean;
            covariance.noalias() += offset * offset.transpose();
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        const auto& eigenvalue = solver.eigenvalues();
        const double plane = (eigenvalue[1] - eigenvalue[0]) / std::max(eigenvalue[2], 1e-12);
        normals[row] = solver.eigenvectors().col(0).cast<float>().cast<double>();
        reliability[row] = static_cast<float>(std::clamp(plane / .25, 0., 1.) *
                                              std::min(.35 / std::max(dists[count - 1], 1e-9), 1.));
    }
};

struct Neighbor {
    int id = -1;
    int back = -1;
    double geometry = 0.;
    double affinity = 0.;
    double priority = -1.;
    bool described = false;
};

struct Decoy {
    int id = -1;
    double affinity = 0.;
};

struct Observation {
    Point moved;
    std::array<Neighbor, near_count> neighbors{};
    std::array<Decoy, decoy_count> decoys{};
    int neighbors_used = 0;
    int decoys_used = 0;
};

struct Choice {
    const Neighbor* neighbor = nullptr;
    double specificity = 0.;
    int decoys = 0;
};

struct MatchedProbe {
    int source_region;
    int first, second, first_region, second_region;
    double joint;
};

class Direction {
public:
    Direction(const Cloud& source, const Cloud& target, const Poses& poses, bool reverse,
              unsigned workers)
        : source_(source), target_(target),
          data_(poses.size(), std::vector<Observation>(source.probes.size())),
          own_(poses.size(), std::vector<Choice>(source.probes.size())), seedless_(poses.size(), false),
          prediction_safe_(poses.size(),
                           std::vector<std::uint8_t>(poses.size() * source.probes.size(), 1)) {
        for (std::size_t slot = 0; slot < poses.size(); ++slot)
            seedless_[slot] = source_.halos[slot].empty() && target_.halos[slot].empty();
        parallel_for(poses.size(), workers, [&](std::size_t slot) {
            Eigen::Matrix3d rotation = poses[slot].topLeftCorner<3, 3>();
            Point shift = poses[slot].topRightCorner<3, 1>();
            if (reverse) {
                rotation.transposeInPlace();
                shift = (-rotation * shift).eval();
            }
            for (std::size_t q = 0; q < source_.probes.size(); ++q) {
                build_observation(data_[slot][q], source_.probes[q], rotation, shift);
                for (std::size_t halo = 0; halo < poses.size(); ++halo)
                    if (!target_.halos[halo].empty())
                        prediction_safe_[slot][halo * source_.probes.size() + q] =
                            target_.halos[halo].safe(data_[slot][q].moved);
                own_[slot][q] = choose(slot, slot, q);
            }
        });
    }

    void compare(std::size_t first, std::size_t second, int direction, MatchEvidence& out) const {
        std::vector<int> source_hits(source_.regions.first.size());
        std::vector<int> first_regions(target_.regions.first.size()),
            second_regions(target_.regions.first.size());
        std::vector<int> first_targets(target_.xyz.size()), second_targets(target_.xyz.size());
        std::array<MatchedProbe, probe_cap> matched;
        int n = 0, ns = 0, nfirst = 0, nsecond = 0;
        for (std::size_t q = 0; q < source_.probes.size(); ++q) {
            const int probe = source_.probes[q];
            if (!source_.safe[first][probe] || !source_.safe[second][probe])
                continue;
            const Choice a =
                first == second || seedless_[second] ? own_[first][q] : choose(first, second, q);
            const Choice b =
                first == second || seedless_[first] ? own_[second][q] : choose(second, first, q);
            if (!a.neighbor || !b.neighbor)
                continue;
            const auto& x = *a.neighbor;
            const auto& y = *b.neighbor;
            const int source_id = source_.regions.labels[probe];
            const int ra = target_.regions.labels[x.id];
            const int rb = target_.regions.labels[y.id];
            ns += source_hits[source_id]++ == 0;
            nfirst += first_regions[ra]++ == 0;
            nsecond += second_regions[rb]++ == 0;
            ++first_targets[x.id];
            ++second_targets[y.id];
            const bool described = x.described && y.described;
            const bool decoy = a.decoys >= 3 && b.decoys >= 3;
            const double da = described ? .40 * x.affinity + .60 * (decoy ? a.specificity : .50) : .50;
            const double db = described ? .40 * y.affinity + .60 * (decoy ? b.specificity : .50) : .50;
            const double ca = (.30 * x.geometry + .50 * da) / .80;
            const double cb = (.30 * y.geometry + .50 * db) / .80;
            matched[n++] = {source_id, x.id, y.id, ra, rb, ca - cb};
        }
        out.probes[direction] = n;
        out.regions[direction] = ns;
        if (n < 5 || std::min({ns, nfirst, nsecond}) < 2)
            return;
        out.directional_observable[direction] = true;
        double mass = 0., joint = 0.;
        for (int i = 0; i < n; ++i) {
            const auto& m = matched[i];
            const int copies = std::max(first_targets[m.first], second_targets[m.second]);
            const int target_mass =
                std::max(first_regions[m.first_region], second_regions[m.second_region]);
            double weight = 1. / (source_hits[m.source_region] * std::sqrt(double(target_mass)));
            weight /= std::sqrt(double(copies));
            const double joint_vote = weight * m.joint;
            mass += weight;
            joint += joint_vote;
        }
        out.joint += joint / mass;
    }

private:
    void build_observation(Observation& out, int probe, const Eigen::Matrix3d& rotation,
                           const Point& shift) const {
        out.moved = rotation * source_.xyz[probe] + shift;
        const Point moved_normal = rotation * source_.normals[probe];
        std::array<int, decoy_count> ids;
        std::array<double, decoy_count> distances;
        target_.tree.query(out.moved, near_count, near_radius, distances.data(), ids.data());
        for (int i = 0; i < near_count && ids[i] >= 0; ++i) {
            const int id = ids[i];
            const Point& normal = target_.normals[id];
            const double projection = dot3(target_.xyz[id] - out.moved, normal);
            const double alignment = std::clamp(std::abs(dot3(moved_normal, normal)), 0., 1.);
            const double reliable = std::sqrt(source_.reliability[probe] * target_.reliability[id]);
            const double agreement = 1. - reliable * (1. - alignment);
            const double proximity = std::max(1. - square(distances[i] / near_radius), 0.);
            const double normal_distance_good = std::exp(-square(projection / .055));
            const double geometry = proximity *
                                    (.65 + .35 * (1. - reliable * (1. - normal_distance_good))) *
                                    (.55 + .45 * agreement);
            const Point inverse = rotation.transpose() * (target_.xyz[id] - shift);
            double back_dist;
            int back;
            source_.tree.query(inverse, 1, infinity, &back_dist, &back);
            const double affinity = source_.affinity(probe, target_, id);
            const bool described = source_.described[probe] && target_.described[id];
            const double priority =
                ((.50 * geometry + .30 * affinity * described) / .80) * (.45 + .55 * proximity);
            out.neighbors[out.neighbors_used++] = {id, back, geometry, affinity, priority, described};
        }
        if (!source_.described[probe])
            return;
        target_.decoy_tree.query(out.moved, decoy_count, decoy_outer, distances.data(), ids.data());
        for (int i = 0; i < decoy_count && ids[i] >= 0; ++i) {
            const int id = target_.decoys[ids[i]];
            if (distances[i] >= decoy_inner && target_.described[id])
                out.decoys[out.decoys_used++] = {id, source_.affinity(probe, target_, id)};
        }
    }

    // Both fitting triplets exclude nearby predictions, matches and reverse endpoints.
    Choice choose(std::size_t slot, std::size_t other, std::size_t probe) const {
        const auto& safe = prediction_safe_[slot];
        const auto count = source_.probes.size();
        if (!safe[slot * count + probe] || !safe[other * count + probe])
            return {};
        const auto& observation = data_[slot][probe];
        const auto& target_a = target_.safe[slot];
        const auto& target_b = target_.safe[other];
        const auto& source_a = source_.safe[slot];
        const auto& source_b = source_.safe[other];
        const Neighbor* winner = nullptr;
        for (int i = 0; i < observation.neighbors_used; ++i) {
            const auto& candidate = observation.neighbors[i];
            if (target_a[candidate.id] && target_b[candidate.id] && source_a[candidate.back] &&
                source_b[candidate.back] && (!winner || candidate.priority > winner->priority))
                winner = &candidate;
        }
        if (!winner)
            return {};
        double sum = 0., squares = 0.;
        int n = 0;
        for (int i = 0; i < observation.decoys_used; ++i) {
            const auto& decoy = observation.decoys[i];
            if (target_a[decoy.id] && target_b[decoy.id]) {
                ++n;
                sum += decoy.affinity;
                squares += square(decoy.affinity);
            }
        }
        const double mean = sum / std::max(n, 1);
        const double variance = std::max(squares / std::max(n, 1) - square(mean), 0.);
        const double background = std::clamp(mean + .75 * std::sqrt(variance), 0., 1.);
        const double specificity =
            std::clamp(.50 + .50 * (winner->affinity - background) / (1.05 - background), 0., 1.);
        return {winner, specificity, n};
    }

    const Cloud& source_;
    const Cloud& target_;
    std::vector<std::vector<Observation>> data_;
    std::vector<std::vector<Choice>> own_;
    std::vector<bool> seedless_;
    std::vector<std::vector<std::uint8_t>> prediction_safe_;
};

std::vector<PoseSeeds> validate_panel(const Poses& poses, const std::vector<PoseSeeds>& seeds) {
    if (!seeds.empty() && seeds.size() != poses.size())
        throw std::invalid_argument("Expected one source/target seed pair per pose");
    for (const auto& pose : poses) {
        const auto r = pose.topLeftCorner<3, 3>();
        if (!pose.allFinite() ||
            (pose.row(3) - Eigen::RowVector4d(0., 0., 0., 1.)).cwiseAbs().maxCoeff() > 1e-6 ||
            std::abs(r.determinant() - 1.) > 1e-3 ||
            (r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-3)
            throw std::invalid_argument("Expected finite proper source-to-target rigid poses");
    }
    for (const auto& [source, target] : seeds) {
        if (source.size() != target.size() ||
            !std::all_of(source.begin(), source.end(), [](const auto& a) { return a.allFinite(); }) ||
            !std::all_of(target.begin(), target.end(), [](const auto& a) { return a.allFinite(); }))
            throw std::invalid_argument("Expected finite aligned fitting seed coordinates");
    }
    return seeds.empty() ? std::vector<PoseSeeds>(poses.size()) : seeds;
}

} // namespace

class PairwiseMatcher::Impl {
public:
    Impl(const Points& sx, const Points& tx, const Eigen::MatrixXd& sf, const Eigen::MatrixXd& tf,
         const Poses& poses, const std::vector<PoseSeeds>& seeds, Descriptor descriptor,
         unsigned workers)
        : size(poses.size()), held(validate_panel(poses, seeds)),
          source(sx, sf, held, false, descriptor, workers),
          target(tx, tf, held, true, descriptor, workers),
          forward(source, target, poses, false, workers), reverse(target, source, poses, true, workers) {
    }

    std::size_t size;
    std::vector<PoseSeeds> held;
    Cloud source, target;
    Direction forward, reverse;
};

PairwiseMatcher::PairwiseMatcher(const Points& sx, const Points& tx, const Eigen::MatrixXd& sf,
                                 const Eigen::MatrixXd& tf, const Poses& poses,
                                 const std::vector<PoseSeeds>& seeds, Descriptor descriptor,
                                 unsigned workers)
    : impl_(std::make_unique<Impl>(sx, tx, sf, tf, poses, seeds, descriptor, workers)) {}
PairwiseMatcher::~PairwiseMatcher() = default;
PairwiseMatcher::PairwiseMatcher(PairwiseMatcher&&) noexcept = default;
PairwiseMatcher& PairwiseMatcher::operator=(PairwiseMatcher&&) noexcept = default;
std::size_t PairwiseMatcher::size() const noexcept {
    return impl_->size;
}

MatchEvidence PairwiseMatcher::compare(std::size_t first, std::size_t second) const {
    if (first >= impl_->size || second >= impl_->size)
        throw std::out_of_range("Pose indices must refer to preselected hypotheses");
    MatchEvidence evidence;
    impl_->forward.compare(first, second, 0, evidence);
    impl_->reverse.compare(first, second, 1, evidence);
    const int usable = evidence.directional_observable[0] + evidence.directional_observable[1];
    evidence.observable = usable > 0;
    if (usable == 2) {
        evidence.joint *= .5;
    }
    return evidence;
}

} // namespace hppc::detail
