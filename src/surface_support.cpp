#include "preselection_detail.hpp"

#include <limits>
#include <tuple>

#include <Eigen/Eigenvalues>

#include "point_tree.hpp"
#include "parallel.hpp"

namespace hppc::detail::preselection_detail {
namespace {

constexpr double radius = .12;
constexpr int ref_cap = 16000;
constexpr int neighbors = 20;

double kernel(double value, double width) {
    const double ratio = value / width;
    return std::max(0.0, 1.0 - ratio * ratio);
}

std::vector<int> voxel(const Points& points, double width, int cap) {
    auto occupied = group(points, width).first;
    std::sort(occupied.begin(), occupied.end());
    std::vector<int> result;
    for (const int slot : evenly_spaced(static_cast<int>(occupied.size()), cap)) {
        result.push_back(occupied[slot]);
    }
    return result;
}

Points reference(const Points& xyz) {
    if (xyz.size() <= ref_cap) {
        return xyz;
    }
    Points selected;
    for (const int i : voxel(xyz, .04, ref_cap)) {
        selected.push_back(xyz[i]);
    }
    return selected;
}

struct Local {
    Point normal = Point::Zero();
    Point shape = Point::Zero();
    double reliability = 0.0;
    double corner = 0.0;
};

struct Probe {
    int id;
    int fold;
    double weight = 0.0;
    double corner_weight = 0.0;
};

struct Geometry {
    Points xyz;
    Grid regions;
    PointTree tree;
    std::vector<Local> local;
    std::vector<Probe> probes;
    std::array<int, 2> fold_counts{};
    std::array<int, 2> fold_regions{};

    Geometry(const Points& input, int threads)
        : xyz(reference(input)), regions(group(xyz, .60)), tree(xyz), local(xyz.size()) {
        statistics(threads);
        make_probes();
    }

    void statistics(int threads) {
        const int k = std::min(neighbors, static_cast<int>(xyz.size()));
        if (k < 6) {
            return;
        }
        struct Neighborhood {
            std::array<int, neighbors> ids{};
            std::array<double, neighbors> weight{};
        };
        std::vector<Neighborhood> neighborhood(xyz.size());
        parallel_for(xyz.size(), threads, [&](std::size_t i) {
            auto& near = neighborhood[i];
            std::array<double, neighbors> distance{};
            tree.query(xyz[i], k, std::numeric_limits<double>::infinity(), distance.data(),
                       near.ids.data());
            double mass = 0.0;
            int used = 0;
            Point center = Point::Zero();
            for (int j = 0; j < k; ++j) {
                near.weight[j] = kernel(distance[j], .30);
                mass += near.weight[j];
                used += near.weight[j] > 0.0;
                center += near.weight[j] * (xyz[near.ids[j]] - xyz[i]);
            }
            center /= mass;
            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (int j = 0; j < k; ++j) {
                const Point offset = (xyz[near.ids[j]] - xyz[i]) - center;
                covariance += (near.weight[j] * offset) * offset.transpose();
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(covariance / mass);
            const Point eigen = spectrum.eigenvalues().cwiseMax(0.0);
            local[i].normal = spectrum.eigenvectors().col(0);
            local[i].shape = eigen / std::max(eigen.sum(), 1e-12);
            const double flat =
                std::clamp(2.0 * (eigen[1] - eigen[0]) / std::max(eigen[2], 1e-12), 0.0, 1.0);
            local[i].reliability = used >= 6 && eigen[1] >= .012 * .012 ? flat : 0.0;
        });
        parallel_for(xyz.size(), threads, [&](std::size_t i) {
            const auto& near = neighborhood[i];
            Eigen::Matrix3d tensor = Eigen::Matrix3d::Zero();
            double mass = 0.0;
            for (int j = 0; j < k; ++j) {
                const auto& info = local[near.ids[j]];
                const double weight = near.weight[j] * info.reliability;
                mass += weight;
                tensor += (weight * info.normal) * info.normal.transpose();
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(tensor / std::max(mass, 1e-9),
                                                                          Eigen::EigenvaluesOnly);
            const Point eigen = spectrum.eigenvalues().cwiseMax(0.0);
            const double change = std::clamp(2.0 * eigen[1] + 3.0 * eigen[0], 0.0, 1.0);
            local[i].corner = .65 * change + .35 * std::clamp(8.0 * local[i].shape[0], 0.0, 1.0);
        });
    }

    void make_probes() {
        const auto coarse = voxel(xyz, .08, static_cast<int>(xyz.size()));
        std::vector<int> depths(regions.first.size());
        std::vector<std::tuple<int, int, int>> order;
        for (const int i : coarse) {
            const int region = regions.ids[i];
            const int depth = depths[region]++;
            if (depth < 5) {
                order.emplace_back(depth, region, i);
            }
        }
        std::sort(order.begin(), order.end());
        std::vector<int> counts(depths.size());
        for (int parity = 0; parity < 2; ++parity) {
            for (const auto& [depth, region, i] : order) {
                if (region % 2 == parity && fold_counts[parity] < 160) {
                    probes.push_back({i, parity});
                    ++fold_counts[parity];
                    fold_regions[parity] += counts[region]++ == 0;
                }
            }
        }
        std::array<double, 2> corner_mass{};
        for (auto& p : probes) {
            const int count = counts[regions.ids[p.id]];
            p.weight = 1.0 / (count * std::max(fold_regions[p.fold], 1));
            p.corner_weight = (.25 + local[p.id].corner) / count;
            corner_mass[p.fold] += p.corner_weight;
        }
        for (auto& p : probes) {
            p.corner_weight /= std::max(corner_mass[p.fold], 1e-9);
        }
    }

    int observed_folds() const {
        return static_cast<int>(fold_counts[0] > 0) + static_cast<int>(fold_counts[1] > 0);
    }
};

struct DirectionScore {
    std::array<double, 2> fold{};
    double geometry = 0.0;
    double corner = 0.0;
    double conditioning = 0.0;
    double dispersion = 0.0;
};

struct LocalMatch {
    int destination = -1;
    double raw_geometry = 0.0;
};

double conditioning(const Geometry& target, const std::vector<LocalMatch>& match,
                    const std::vector<double>& geometry) {
    double mass = 0.0;
    std::vector<double> weights(match.size());
    for (std::size_t i = 0; i < match.size(); ++i) {
        if (match[i].destination >= 0) {
            weights[i] = geometry[i] * target.local[match[i].destination].reliability;
            mass += weights[i];
        }
    }
    if (mass <= 1e-6) {
        return 0.0;
    }
    Point center = Point::Zero();
    for (std::size_t i = 0; i < match.size(); ++i) {
        if (weights[i] > 0.0) {
            weights[i] /= mass;
            center += weights[i] * target.xyz[match[i].destination];
        }
    }
    double spread = 0.0;
    for (std::size_t i = 0; i < match.size(); ++i) {
        if (weights[i] > 0.0) {
            spread += weights[i] * (target.xyz[match[i].destination] - center).squaredNorm();
        }
    }
    const double norm = std::max(std::sqrt(spread), .25);
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    Matrix6 jacobian = Matrix6::Zero();
    for (std::size_t i = 0; i < match.size(); ++i) {
        if (weights[i] > 0.0) {
            const auto id = match[i].destination;
            const Point& normal = target.local[id].normal;
            Eigen::Matrix<double, 6, 1> axis;
            axis << (target.xyz[id] - center).cross(normal) / norm, normal;
            jacobian += (weights[i] * axis) * axis.transpose();
        }
    }
    Eigen::SelfAdjointEigenSolver<Matrix6> solver(jacobian, Eigen::EigenvaluesOnly);
    Eigen::Matrix<double, 6, 1> values = solver.eigenvalues().cwiseMax(0.0);
    values /= std::max(values.sum(), 1e-9);
    double entropy = 0.0;
    for (int i = 0; i < 6; ++i) {
        entropy -= values[i] * std::log(std::max(values[i], 1e-12));
    }
    const double effective = std::clamp((std::exp(entropy) - 1.0) / 5.0, 0.0, 1.0);
    const double weak = std::sqrt(std::clamp(6.0 * values[0], 0.0, 1.0));
    return .60 * effective + .40 * weak;
}

DirectionScore direction(const Geometry& source, const Geometry& target, const Eigen::Matrix3d& rotation,
                         const Point& translation) {
    std::vector<LocalMatch> match(source.probes.size());
    std::vector<int> copies(target.xyz.size());
    for (std::size_t j = 0; j < source.probes.size(); ++j) {
        const int i = source.probes[j].id;
        const Point moved = rotation * source.xyz[i] + translation;
        double distance;
        int id;
        target.tree.query(moved, 1, radius, &distance, &id);
        if (id < 0) {
            continue;
        }
        ++copies[id];
        match[j].destination = id;
        const Point backward = rotation.transpose() * (target.xyz[id] - translation);
        double back_distance;
        int back_id;
        source.tree.query(backward, 1, radius, &back_distance, &back_id);
        const double reciprocal =
            back_id >= 0 ? kernel((source.xyz[back_id] - source.xyz[i]).norm(), .065) : 0.0;
        const auto& left = source.local[i];
        const auto& right = target.local[id];
        const Point normal = rotation * left.normal;
        const double reliability = std::sqrt(left.reliability * right.reliability);
        const double dot = std::abs(normal.dot(right.normal));
        const double agreement = std::clamp((dot - .55) / .45, 0.0, 1.0);
        const Point displacement = moved - target.xyz[id];
        const double height =
            std::max(std::abs(displacement.dot(normal)), std::abs(displacement.dot(right.normal)));
        const double plane = 1.0 - reliability * (1.0 - agreement * kernel(height, .045));
        const double gap = (left.shape - right.shape).cwiseAbs().sum();
        const double shape = std::exp(-2.0 * gap - std::abs(left.corner - right.corner));
        match[j].raw_geometry = kernel(distance, radius) * (.55 + .45 * reciprocal) *
                                (.65 + .35 * plane) * (.55 + .45 * shape);
    }
    DirectionScore result;
    std::vector<double> geometry(match.size());
    std::vector<std::uint8_t> source_regions(source.regions.first.size()),
        target_regions(target.regions.first.size());
    for (std::size_t j = 0; j < match.size(); ++j) {
        const auto& p = source.probes[j];
        const int id = match[j].destination;
        if (id < 0) {
            continue;
        }
        geometry[j] = match[j].raw_geometry / std::sqrt(static_cast<double>(copies[id]));
        result.fold[p.fold] += geometry[j] * p.weight;
        result.corner += geometry[j] * p.corner_weight;
        if (geometry[j] >= .20) {
            source_regions[source.regions.ids[p.id]] = true;
            target_regions[target.regions.ids[id]] = true;
        }
    }
    result.geometry = (result.fold[0] + result.fold[1]) / source.observed_folds();
    result.corner /= source.observed_folds();
    result.conditioning = conditioning(target, match, geometry);
    const int denom_x = source.fold_regions[0] + source.fold_regions[1];
    const int denom_y = std::min(denom_x, static_cast<int>(target.regions.first.size()));
    const auto count = [](const auto& v) {
        return static_cast<double>(std::count(v.begin(), v.end(), 1));
    };
    result.dispersion = std::sqrt(std::clamp(count(source_regions) / denom_x, 0.0, 1.0) *
                                  std::clamp(count(target_regions) / denom_y, 0.0, 1.0));
    return result;
}

} // namespace

std::vector<double> dense_scores(const Points& sx, const Points& tx, const Poses& poses, int threads) {
    const Geometry source(sx, threads), target(tx, threads);
    std::vector<double> result(poses.size());
    parallel_for(poses.size(), threads, [&](std::size_t i) {
        const auto& pose = poses[i];
        const Eigen::Matrix3d rotation = pose.topLeftCorner<3, 3>();
        const Point translation = pose.topRightCorner<3, 1>();
        const Eigen::Matrix3d reverse = rotation.transpose();
        const auto s = direction(source, target, rotation, translation);
        const auto t = direction(target, source, reverse, -(reverse * translation));
        double worst = std::numeric_limits<double>::infinity();
        for (int f = 0; f < 2; ++f) {
            if (source.fold_counts[f] > 0) {
                worst = std::min(worst, s.fold[f]);
            }
            if (target.fold_counts[f] > 0) {
                worst = std::min(worst, t.fold[f]);
            }
        }
        const double geometry = .8 * ((s.geometry + t.geometry) * .5) + .2 * worst;
        const double corner = (s.corner + t.corner) * .5;
        const double condition = (s.conditioning + t.conditioning) * .5;
        const double dispersion = (s.dispersion + t.dispersion) * .5;
        result[i] = std::clamp(.70 * geometry + .15 * corner + .10 * geometry * dispersion +
                                   .05 * geometry * condition,
                               0.0, 1.0);
    });
    return result;
}

} // namespace hppc::detail::preselection_detail
