#include "refinement.hpp"
#include "parallel.hpp"
#include "point_tree.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace hppc::detail {
namespace {

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using V6 = Eigen::Matrix<double, 6, 1>;
using M6 = Eigen::Matrix<double, 6, 6>;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double pi = 3.14159265358979323846;
struct Level {
    double radius, width;
    int cap, iterations;
    double angular, linear;
};
constexpr std::array<Level, 3> levels{{
    {.20, .14, 640, 3, .080, .075},
    {.12, .09, 960, 3, .055, .045},
    {.075, .05, 1200, 2, .040, .030},
}};

std::vector<int> stride(const std::vector<int>& ids, std::size_t cap) {
    if (ids.size() <= cap)
        return ids;
    std::vector<int> sampled(cap);
    const double step = double(ids.size() - 1) / double(cap - 1);
    for (std::size_t i = 0; i < cap; ++i)
        sampled[i] = ids[std::size_t(double(i) * step)];
    sampled.back() = ids.back();
    return sampled;
}

std::vector<int> spatial_sample(const std::vector<V3>& points, double width, std::size_t cap) {
    std::map<std::array<std::int64_t, 3>, int> cells;
    std::vector<int> ids;
    ids.reserve(points.size());
    for (int i = 0; i < int(points.size()); ++i) {
        std::array<std::int64_t, 3> cell{};
        for (int d = 0; d < 3; ++d)
            cell[d] = std::int64_t(std::floor(points[i][d] / width));
        if (cells.emplace(cell, i).second)
            ids.push_back(i);
    }
    return stride(ids, cap);
}

std::vector<V3> fit_points(const std::vector<V3>& xyz) {
    std::vector<V3> even;
    even.reserve((xyz.size() + 1) / 2);
    for (std::size_t i = 0; i < xyz.size(); i += 2)
        even.push_back(xyz[i]);
    auto indices = spatial_sample(even, .03, 12000);
    std::vector<V3> points;
    points.reserve(indices.size());
    for (auto i : indices)
        points.push_back(even[i]);
    return points;
}

struct Cloud {
    std::vector<V3> xyz;
    PointTree tree;
    std::vector<V3> normal;
    std::vector<double> confidence;
    std::array<std::vector<int>, 3> probes;

    Cloud(const std::vector<V3>& points, int threads)
        : xyz(fit_points(points)), tree(xyz), normal(xyz.size(), V3::Zero()), confidence(xyz.size()) {
        if (xyz.size() >= 12) {
            parallel_for(xyz.size(), threads, [&](std::size_t row) {
                std::array<double, 20> distance{}, weight{};
                std::array<int, 20> ids{};
                const int k = std::min(20, int(xyz.size()));
                tree.query(xyz[row], k, inf, distance.data(), ids.data());
                const auto farthest = distance[k - 1];
                const auto sigma = std::max(farthest * .60, .035);
                double total = 0.;
                V3 mean = V3::Zero();
                for (int j = 0; j < k; ++j) {
                    const auto scaled = distance[j] / sigma;
                    weight[j] = std::exp(-.5 * scaled * scaled);
                    mean += (xyz[ids[j]] - xyz[row]) * weight[j];
                    total += weight[j];
                }
                mean /= total;
                M3 covariance = M3::Zero();
                for (int j = 0; j < k; ++j) {
                    const V3 q = (xyz[ids[j]] - xyz[row]) - mean;
                    covariance += q * (q * weight[j]).transpose();
                }
                const Eigen::SelfAdjointEigenSolver<M3> fit(covariance);
                if (fit.info() != Eigen::Success)
                    throw std::runtime_error("Surface normal fit failed");
                const auto value = fit.eigenvalues();
                confidence[row] = (value[1] - value[0]) / std::max(value[2], 1e-12) *
                                  std::min(.32 / std::max(farthest, 1e-9), 1.);
                normal[row] = fit.eigenvectors().col(0);
            });
        }
        for (std::size_t i = 0; i < levels.size(); ++i)
            probes[i] = spatial_sample(xyz, levels[i].width, levels[i].cap);
    }
};

struct Match {
    int source, target;
    double distance, agreement, weight;
};

std::vector<Match> directional(const Cloud& source, const Cloud& target, int level, const M3& r,
                               const V3& t) {
    const double radius = levels[level].radius;
    std::vector<Match> matches;
    for (auto i : source.probes[level]) {
        if (source.confidence[i] < .15)
            continue;
        double distance = inf;
        int j = -1;
        target.tree.query(r * source.xyz[i] + t, 1, radius, &distance, &j);
        if (j < 0 || target.confidence[j] < .15)
            continue;
        const double agreement = std::abs((r * source.normal[i]).dot(target.normal[j]));
        if (agreement < .72)
            continue;
        double back_distance = inf;
        int back = -1;
        source.tree.query(r.transpose() * (target.xyz[j] - t), 1, radius, &back_distance, &back);
        if (back < 0 || (source.xyz[back] - source.xyz[i]).norm() > std::max(.025, .45 * radius))
            continue;
        matches.push_back({i, j, distance, agreement, 0.});
    }
    std::stable_sort(matches.begin(), matches.end(),
                     [](const auto& a, const auto& b) { return a.distance < b.distance; });
    const auto keep = std::size_t(std::max(18, int(std::ceil(.80 * double(matches.size())))));
    if (matches.size() > keep)
        matches.resize(keep);
    double total = 0.;
    for (auto& match : matches) {
        const auto d = match.distance / radius;
        match.weight = std::max(0., 1. - d * d) * match.agreement *
                       std::sqrt(source.confidence[match.source] * target.confidence[match.target]);
        total += match.weight;
    }
    for (auto& match : matches)
        match.weight /= std::max(total, 1e-12);
    return matches;
}

struct Fit {
    V3 x, y, nx, ny;
    double weight;
};

std::vector<Fit> correspondences(const Cloud& source, const Cloud& target, const Eigen::Matrix4d& pose,
                                 int level) {
    const M3 r = pose.topLeftCorner<3, 3>();
    const V3 t = pose.topRightCorner<3, 1>();
    const auto a = directional(source, target, level, r, t);
    const auto b = directional(target, source, level, r.transpose(), -(r.transpose() * t));
    if (a.size() < 18 || b.size() < 18)
        return {};
    std::map<std::pair<int, int>, double> joined;
    for (const auto& m : a)
        joined[{m.source, m.target}] += m.weight;
    for (const auto& m : b)
        joined[{m.target, m.source}] += m.weight;
    std::vector<Fit> fits;
    fits.reserve(joined.size());
    for (const auto& [ids, w] : joined)
        fits.push_back({source.xyz[ids.first], target.xyz[ids.second], source.normal[ids.first],
                        target.normal[ids.second], w});
    return fits;
}

struct Residual {
    V3 placed, normal, diff;
    double forward, reverse;
};

Residual residual(const Fit& f, const Eigen::Matrix4d& pose) {
    const V3 x = pose.topLeftCorner<3, 3>() * f.x + pose.topRightCorner<3, 1>();
    const V3 n = pose.topLeftCorner<3, 3>() * f.nx;
    const V3 d = x - f.y;
    return {x, n, d, d.dot(f.ny), d.dot(n)};
}

std::pair<double, double> loss(const std::vector<Fit>& fits, const Eigen::Matrix4d& pose, double scale) {
    double plane = 0., squared = 0.;
    for (const auto& fit : fits) {
        const auto e = residual(fit, pose);
        const auto a = e.forward / scale;
        const auto b = e.reverse / scale;
        plane += fit.weight * (std::log1p(a * a) + std::log1p(b * b));
        squared += fit.weight * e.diff.squaredNorm();
    }
    return {plane, squared};
}

bool advance(const std::vector<Fit>& fits, const Eigen::Matrix4d& baseline,
             const std::vector<V3>& anchors, const Level& level, Eigen::Matrix4d& pose) {
    std::vector<Residual> errors;
    errors.reserve(fits.size());
    double mass = 0.;
    V3 origin = V3::Zero();
    for (const auto& fit : fits) {
        errors.push_back(residual(fit, pose));
        mass += fit.weight;
        origin += .5 * (errors.back().placed + fit.y) * fit.weight;
    }
    origin /= mass;
    double spread = 0.;
    for (std::size_t i = 0; i < fits.size(); ++i)
        spread += fits[i].weight * (errors[i].placed - origin).squaredNorm();
    const double lever = std::max(.25, std::sqrt(spread / mass));
    const double scale = std::max(.015, .23 * level.radius);
    M6 hessian = M6::Zero();
    V6 gradient = V6::Zero();
    for (std::size_t i = 0; i < fits.size(); ++i) {
        const auto& f = fits[i];
        const auto& e = errors[i];
        const V3 normals[] = {f.ny, e.normal};
        const V3 point[] = {e.placed, f.y};
        const double error[] = {e.forward, e.reverse};
        for (int channel = 0; channel < 2; ++channel) {
            V6 j;
            j << (point[channel] - origin).cross(normals[channel]) / lever, normals[channel];
            const auto scaled = error[channel] / scale;
            const auto w = f.weight / (1. + scaled * scaled);
            hessian += j * (w * j).transpose();
            gradient += j * (w * error[channel]);
        }
    }
    const Eigen::SelfAdjointEigenSolver<M6> spectrum(hessian, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success ||
        spectrum.eigenvalues()[0] <= std::max(1e-8, spectrum.eigenvalues()[5] * .0015))
        return false;
    V6 delta = hessian.partialPivLu().solve(-gradient);
    delta.head<3>() /= lever;
    const auto clamp = std::min({1., level.angular / std::max(delta.head<3>().norm(), 1e-12),
                                 level.linear / std::max(delta.tail<3>().norm(), 1e-12)});
    const auto [baseline_loss, baseline_distance] = loss(fits, pose, scale);
    for (double fraction : {1., .5, .25}) {
        const V6 d = delta * (clamp * fraction);
        const auto angle = d.head<3>().norm();
        M3 step = M3::Identity();
        if (angle >= 1e-14)
            step = Eigen::AngleAxisd(angle, d.head<3>() / angle).toRotationMatrix();
        Eigen::Matrix4d proposed = pose;
        proposed.topLeftCorner<3, 3>() = step * pose.topLeftCorner<3, 3>();
        proposed.topRightCorner<3, 1>() =
            step * (pose.topRightCorner<3, 1>() - origin) + origin + d.tail<3>();
        const M3 rotation_change = proposed.topLeftCorner<3, 3>() - baseline.topLeftCorner<3, 3>();
        const V3 translation_change = proposed.topRightCorner<3, 1>() - baseline.topRightCorner<3, 1>();
        const double cosine = std::clamp(
            .5 * ((proposed.topLeftCorner<3, 3>().array() * baseline.topLeftCorner<3, 3>().array())
                      .sum() -
                  1.),
            -1., 1.);
        double movement = 0.;
        for (const V3& anchor : anchors)
            movement += (rotation_change * anchor + translation_change).squaredNorm();
        if (std::acos(cosine) > 12. * pi / 180. || movement / double(anchors.size()) > .20 * .20)
            continue;
        const auto [l, euclidean] = loss(fits, proposed, scale);
        if (l < baseline_loss - std::max(1e-8, 1e-5 * baseline_loss) &&
            euclidean <= 1.05 * baseline_distance + 1e-6) {
            pose = proposed;
            return true;
        }
    }
    return false;
}

} // namespace

Eigen::Matrix4d refine_surface(const std::vector<V3>& source, const std::vector<V3>& target,
                               const Eigen::Matrix4d& initial, int threads) {
    if (source.empty() || target.empty())
        return initial;
    const Cloud a(source, threads), b(target, threads);
    if (a.xyz.size() < 24 || b.xyz.size() < 24)
        return initial;
    const Eigen::JacobiSVD<M3> decomposition(initial.topLeftCorner<3, 3>(),
                                             Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix4d baseline = initial;
    baseline.topLeftCorner<3, 3>() = decomposition.matrixU() * decomposition.matrixV().transpose();
    Eigen::Matrix4d current = baseline;
    std::vector<int> ids(a.xyz.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = int(i);
    std::vector<V3> anchors;
    for (int i : stride(ids, 24))
        anchors.push_back(a.xyz[i]);
    bool updated = false;
    for (int k = 0; k < int(levels.size()); ++k) {
        for (int step = 0; step < levels[k].iterations; ++step) {
            const auto matches = correspondences(a, b, current, k);
            if (matches.empty() || !advance(matches, baseline, anchors, levels[k], current))
                break;
            updated = true;
        }
    }
    return updated ? current : initial;
}

} // namespace hppc::detail
