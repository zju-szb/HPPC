#include "ranking.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <numeric>
#include <utility>

#include <Eigen/LU>

namespace hppc::detail {
namespace {

using Point = Eigen::Vector3d;
using Points = std::vector<Point>;
using Cell = std::array<std::int64_t, 3>;

struct Grid {
    std::vector<int> ids;
    std::vector<int> counts;
};

Grid region_grid(const Points& xyz, double width) {
    Point origin = xyz.front();
    for (const Point& point : xyz) {
        origin = origin.cwiseMin(point);
    }
    std::vector<std::pair<Cell, std::size_t>> keyed;
    keyed.reserve(xyz.size());
    for (std::size_t i = 0; i < xyz.size(); ++i) {
        const Point local = (xyz[i] - origin) / width;
        const Cell cell{static_cast<std::int64_t>(std::floor(local.x())),
                        static_cast<std::int64_t>(std::floor(local.y())),
                        static_cast<std::int64_t>(std::floor(local.z()))};
        keyed.emplace_back(cell, i);
    }
    std::sort(keyed.begin(), keyed.end());
    Grid result;
    result.ids.resize(xyz.size());
    Cell last{};
    for (const auto& entry : keyed) {
        if (result.counts.empty() || entry.first != last) {
            result.counts.push_back(0);
            last = entry.first;
        }
        result.ids[entry.second] = static_cast<int>(result.counts.size() - 1);
        ++result.counts.back();
    }
    return result;
}

// Compute distances relative to a fitting point to avoid large absolute coordinates.
class SeedHalo {
public:
    SeedHalo(const Points& points, const std::vector<int>& ids) {
        if (ids.empty()) {
            return;
        }
        origin_ = points[ids.front()];
        for (const int id : ids) {
            const Point centered = points[id] - origin_;
            anchors_.emplace_back(centered, centered.squaredNorm());
        }
    }

    bool permits(const Point& xyz) const {
        constexpr double radius = .18;
        if (anchors_.empty()) {
            return true;
        }
        const Point x = xyz - origin_;
        const double x2 = x.squaredNorm();
        for (const auto& anchor : anchors_) {
            if (x2 + anchor.second - 2.0 * x.dot(anchor.first) <= radius * radius) {
                return false;
            }
        }
        return true;
    }

private:
    Point origin_ = Point::Zero();
    std::vector<std::pair<Point, double>> anchors_;
};

struct RawPoseState {
    std::vector<std::uint8_t> allowed;
    std::vector<double> votes;
    std::vector<std::size_t> positive;
};

std::vector<RawPoseState> observe_raw(const std::array<Points, 2>& xyz, const std::vector<double>& prior,
                                      const std::vector<Eigen::Matrix4d>& poses,
                                      const std::vector<std::vector<int>>& fit, int threads) {
    const std::array<Grid, 2> fine{region_grid(xyz[0], .05), region_grid(xyz[1], .05)};
    std::vector<double> weights(prior.size());
    for (std::size_t k = 0; k < prior.size(); ++k) {
        const auto left = static_cast<double>(fine[0].counts[fine[0].ids[k]]);
        const auto right = static_cast<double>(fine[1].counts[fine[1].ids[k]]);
        weights[k] = (.55 + .45 * std::clamp(prior[k], 0.0, 1.0)) / std::sqrt(left * right);
    }
    std::vector<RawPoseState> states(poses.size());
    parallel_for(poses.size(), threads, [&](std::size_t i) {
        const SeedHalo source(xyz[0], fit[i]);
        const SeedHalo target(xyz[1], fit[i]);
        auto& state = states[i];
        state.allowed.resize(prior.size());
        state.votes.resize(prior.size());
        const Eigen::Matrix3d rotation = poses[i].topLeftCorner<3, 3>();
        const Point translation = poses[i].topRightCorner<3, 1>();
        for (std::size_t k = 0; k < prior.size(); ++k) {
            if (!source.permits(xyz[0][k]) || !target.permits(xyz[1][k])) {
                continue;
            }
            state.allowed[k] = true;
            const Point offset = (rotation * xyz[0][k] + translation) - xyz[1][k];
            const double squared = offset.squaredNorm();
            constexpr double near_radius = .10;
            constexpr double far_radius = .15;
            const double near = std::max(1.0 - squared / (near_radius * near_radius), 0.0);
            const double far = std::max(1.0 - squared / (far_radius * far_radius), 0.0);
            state.votes[k] = (.65 * near + .35 * far) * weights[k];
            if (state.votes[k] > 0.0) {
                state.positive.push_back(k);
            }
        }
    });
    return states;
}

struct RawSupport {
    double difference = 0.0;
    double effective = 0.0;
};

RawSupport common_raw(const RawPoseState& first, const RawPoseState& second,
                      const std::array<Grid, 2>& coarse) {
    const auto& a = first.positive;
    const auto& b = second.positive;
    if (a.empty() && b.empty()) {
        return {};
    }
    std::array<std::vector<std::array<double, 2>>, 2> sums{
        std::vector<std::array<double, 2>>(coarse[0].counts.size()),
        std::vector<std::array<double, 2>>(coarse[1].counts.size())};
    // Merge the rows with nonzero votes while preserving their original order.
    for (std::size_t i = 0, j = 0; i < a.size() || j < b.size();) {
        const auto left = i < a.size() ? a[i] : std::numeric_limits<std::size_t>::max();
        const auto right = j < b.size() ? b[j] : std::numeric_limits<std::size_t>::max();
        const auto row = std::min(left, right);
        i += left == row;
        j += right == row;
        if (!first.allowed[row] || !second.allowed[row]) {
            continue;
        }
        for (std::size_t direction = 0; direction < 2; ++direction) {
            auto& bucket = sums[direction][coarse[direction].ids[row]];
            bucket[0] += first.votes[row];
            bucket[1] += second.votes[row];
        }
    }
    std::array<std::array<double, 2>, 2> capped{};
    std::array<int, 2> spread{};
    for (std::size_t direction = 0; direction < 2; ++direction) {
        for (const auto& bucket : sums[direction]) {
            capped[direction][0] += std::min(bucket[0], 1.5);
            capped[direction][1] += std::min(bucket[1], 1.5);
            spread[direction] += bucket[0] + bucket[1] > .10;
        }
    }
    RawSupport output;
    std::array<double, 2> masses{};
    for (std::size_t i = 0; i < masses.size(); ++i) {
        const double left = capped[0][i], right = capped[1][i];
        masses[i] = 2.0 * left * right / std::max(left + right, 1e-12);
    }
    const double total = masses[0] + masses[1];
    output.difference = (masses[0] - masses[1]) / (total + 2.0);
    output.effective =
        (1.0 - std::exp(-total / 4.0)) * std::min(std::min(spread[0], spread[1]) / 4.0, 1.0);
    return output;
}

double edge_weight(const MatchEvidence& evidence) {
    std::array<double, 2> direction{};
    for (std::size_t side = 0; side < 2; ++side) {
        direction[side] =
            (-std::expm1(-evidence.probes[side] / 18.0)) * (-std::expm1(-evidence.regions[side] / 4.0));
    }
    return .7 * ((direction[0] + direction[1]) / 2.0) + .3 * std::min(direction[0], direction[1]);
}

int connected_nodes(const Eigen::MatrixXd& weight, int reference) {
    const auto n = static_cast<int>(weight.rows());
    std::vector<std::uint8_t> seen(n);
    seen[reference] = true;
    std::vector<int> visit{reference};
    for (std::size_t i = 0; i < visit.size(); ++i) {
        for (int j = 0; j < n; ++j) {
            if (!seen[j] && weight(visit[i], j) > 0.0) {
                seen[j] = true;
                visit.push_back(j);
            }
        }
    }
    return static_cast<int>(visit.size());
}

double median(std::vector<double> values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 != 0) {
        return *middle;
    }
    return (*std::max_element(values.begin(), middle) + *middle) / 2.0;
}

int best_connected_pose(const Eigen::MatrixXd& weight, const Eigen::MatrixXd& margins, int reference) {
    const int n = static_cast<int>(weight.rows());
    std::vector<double> degree(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            degree[i] += weight(i, j);
        }
    }
    const double regularizer = .03 * std::max(median(std::move(degree)), .05);
    Eigen::MatrixXd matrix = weight;
    Eigen::VectorXd latent(n);
    std::vector<double> positive_errors;
    positive_errors.reserve(static_cast<std::size_t>(n) * n);
    for (int pass = 0; pass < 3; ++pass) {
        Eigen::MatrixXd laplacian = -matrix;
        Eigen::VectorXd rhs(n);
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            rhs[i] = 0.0;
            for (int j = 0; j < n; ++j) {
                sum += matrix(i, j);
                rhs[i] += matrix(i, j) * margins(i, j);
            }
            laplacian(i, i) += sum + regularizer;
        }
        latent = laplacian.partialPivLu().solve(rhs);
        if (pass < 2) {
            positive_errors.clear();
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (weight(i, j) > 0.0) {
                        positive_errors.push_back(std::abs(latent[i] - latent[j] - margins(i, j)));
                    }
                }
            }
            const double scale = std::max(.025, 1.5 * median(positive_errors));
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const double error = std::abs(latent[i] - latent[j] - margins(i, j));
                    matrix(i, j) = weight(i, j) * std::min(1.0, scale / std::max(error, 1e-12));
                }
            }
        }
    }
    int winner = 0;
    for (int i = 1; i < n; ++i) {
        if (latent[i] > latent[winner])
            winner = i;
    }
    return latent[winner] > latent[reference] + 1e-12 ? winner : reference;
}

} // namespace

RankResult rank_hypotheses(const std::vector<RawCorrespondence>& raw, const std::vector<double>& prior,
                           const std::vector<Eigen::Matrix4d>& poses,
                           const std::vector<std::vector<int>>& fit_rows, const PairwiseMatcher& probes,
                           int reference, int threads) {
    if (raw.empty() || raw.size() != prior.size() || poses.size() != fit_rows.size() ||
        poses.size() != probes.size() || threads < 1 ||
        raw.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        poses.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Expected original C0, per-row prior, and a fixed hypothesis set");
    }
    std::array<Points, 2> xyz;
    for (auto& points : xyz) {
        points.reserve(raw.size());
    }
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (!raw[i].allFinite() || !std::isfinite(prior[i])) {
            throw std::invalid_argument("Expected finite C0 and prior");
        }
        xyz[0].push_back(raw[i].head<3>().transpose());
        xyz[1].push_back(raw[i].tail<3>().transpose());
    }
    std::vector<std::vector<int>> fit(poses.size());
    for (std::size_t i = 0; i < poses.size(); ++i) {
        if (!poses[i].allFinite()) {
            throw std::invalid_argument("Expected finite candidate matrices");
        }
        for (const int row : fit_rows[i]) {
            if (row < -1 || row >= static_cast<int>(raw.size())) {
                throw std::invalid_argument("Fitting row must address the original C0");
            }
            if (row >= 0) {
                fit[i].push_back(row);
            }
        }
        std::sort(fit[i].begin(), fit[i].end());
        fit[i].erase(std::unique(fit[i].begin(), fit[i].end()), fit[i].end());
    }
    RankResult result;
    const auto n = static_cast<int>(poses.size());
    if (n == 0)
        return result;
    if (reference < 0 || reference >= n)
        throw std::invalid_argument("Invalid reference hypothesis");
    result.selected = reference;
    if (n == 1) {
        result.connected_count = 1;
        return result;
    }

    Eigen::MatrixXd weight = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd margins = Eigen::MatrixXd::Zero(n, n);
    const std::array<Grid, 2> coarse{region_grid(xyz[0], .45), region_grid(xyz[1], .45)};
    const auto states = observe_raw(xyz, prior, poses, fit, threads);
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(poses.size() * (poses.size() - 1) / 2);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            pairs.emplace_back(i, j);
        }
    }
    parallel_for(pairs.size(), threads, [&](std::size_t index) {
        const auto [i, j] = pairs[index];
        const MatchEvidence evidence = probes.compare(i, j);
        if (!evidence.observable) {
            return;
        }
        const double mass = edge_weight(evidence);
        if (mass <= 0.0) {
            return;
        }
        if (!std::isfinite(evidence.joint)) {
            throw std::invalid_argument("Common evidence differences must be finite");
        }
        const auto raw_support = common_raw(states[i], states[j], coarse);
        const double factor = .30 * raw_support.effective;
        const double joined = (evidence.joint + factor * raw_support.difference) / (1.0 + factor);
        weight(i, j) = weight(j, i) = mass;
        margins(i, j) = joined;
        margins(j, i) = -joined;
    });

    result.edge_count = static_cast<int>((weight.array() > 0.).count() / 2);
    // Disconnected components have no common score offset. Keep the reference in this case.
    result.connected_count = connected_nodes(weight, reference);
    if (result.connected_count == n) {
        result.selected = best_connected_pose(weight, margins, reference);
    }
    return result;
}

} // namespace hppc::detail
