#include "triangles.hpp"

#include "parallel.hpp"

#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace hppc::detail {
namespace {

using Point = Eigen::Vector3d;
using Pose = Eigen::Matrix4d;
using Seed = std::array<int, 3>;
using Rows = std::vector<int>;
using Points = std::vector<Point>;
using Values = std::vector<double>;

constexpr int pivot_count = 2500;
constexpr int prior_pivots = 1500;
constexpr int priority_per_coarse_region = 50;
constexpr int total_per_coarse_region = 150;
constexpr int graph_size = 112;
constexpr int neighbor_limit = 32;
constexpr int pose_limit = 64;
constexpr double cell_width = 0.40;
constexpr double coarse_width = 0.64;
constexpr double edge_tolerance = 0.105;
constexpr double min_edge = 0.26;
constexpr double pose_separation = 0.14;

struct Cloud {
    Points xyz;
    Values squares;
    Rows ids;
    Rows repeats;
    Rows regions;
    Rows coarse;
};

struct Proposal {
    Pose pose;
    Seed seed;
    std::array<double, 3> scores{};
};

Rows row_numbers(int size) {
    Rows rows(size);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

Rows evenly_spaced(int size, int cap) {
    const int count = std::min(size, cap);
    Rows result(count, 0);
    if (count > 1) {
        const double step = static_cast<double>(size - 1) / (count - 1);
        for (int i = 0; i + 1 < count; ++i) {
            result[i] = static_cast<int>(i * step);
        }
        result.back() = size - 1;
    }
    return result;
}

template <class Key> Rows sorted_labels(const std::vector<Key>& keys) {
    Rows order = row_numbers(static_cast<int>(keys.size()));
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
    Rows result(keys.size());
    int label = 0;
    for (std::size_t i = 1; i < order.size(); ++i) {
        label += keys[order[i - 1]] != keys[order[i]];
        result[order[i]] = label;
    }
    return result;
}

Rows voxel_labels(const Points& xyz, const Point& origin, double width) {
    std::vector<std::array<long long, 3>> keys;
    keys.reserve(xyz.size());
    for (const auto& point : xyz) {
        const Point index = (point - origin) / width;
        keys.push_back({static_cast<long long>(std::floor(index[0])),
                        static_cast<long long>(std::floor(index[1])),
                        static_cast<long long>(std::floor(index[2]))});
    }
    return sorted_labels(keys);
}

Cloud build_cloud(Points xyz) {
    Cloud cloud;
    cloud.xyz = std::move(xyz);
    Point origin = cloud.xyz.front();
    std::vector<std::array<double, 3>> keys;
    keys.reserve(cloud.xyz.size());
    cloud.squares.reserve(cloud.xyz.size());
    for (const auto& point : cloud.xyz) {
        origin = origin.cwiseMin(point);
        keys.push_back({point[0], point[1], point[2]});
        cloud.squares.push_back(point.squaredNorm());
    }
    cloud.ids = sorted_labels(keys);
    Rows counts(cloud.xyz.size(), 0);
    for (int id : cloud.ids) {
        ++counts[id];
    }
    cloud.repeats.reserve(cloud.xyz.size());
    for (int id : cloud.ids) {
        cloud.repeats.push_back(counts[id]);
    }
    cloud.regions = voxel_labels(cloud.xyz, origin, cell_width);
    cloud.coarse = voxel_labels(cloud.xyz, origin, coarse_width);
    return cloud;
}

double distance(const Cloud& cloud, int a, int b) {
    return std::sqrt(
        std::max(0.0, cloud.squares[a] + cloud.squares[b] - 2.0 * cloud.xyz[a].dot(cloud.xyz[b])));
}

double kernel(double gap, double threshold) {
    const double ratio = gap / threshold;
    return std::max(0.0, 1.0 - ratio * ratio);
}

Rows bounded(const Rows& order, int cap, const Cloud& source, const Cloud& target,
             const Rows& source_regions, const Rows& target_regions, int quota) {
    Rows result;
    result.reserve(cap);
    const std::size_t size = source.xyz.size();
    std::vector<unsigned char> used_source(size), used_target(size);
    Rows used_source_region(size, 0), used_target_region(size, 0);
    for (int row : order) {
        const int a = source.ids[row], b = target.ids[row];
        const int c = source_regions[row], d = target_regions[row];
        if (used_source[a] || used_target[b] || used_source_region[c] >= quota ||
            used_target_region[d] >= quota) {
            continue;
        }
        result.push_back(row);
        used_source[a] = used_target[b] = true;
        ++used_source_region[c];
        ++used_target_region[d];
        if (static_cast<int>(result.size()) == cap) {
            break;
        }
    }
    return result;
}

void append(Rows& output, const Rows& rows, std::size_t max_rows) {
    output.insert(output.end(), rows.begin(), rows.begin() + std::min(rows.size(), max_rows));
}

Rows choose_pivots(const Cloud& source, const Cloud& target, const Values& weight, Values& support,
                   int workers) {
    const int size = static_cast<int>(source.xyz.size());
    const Rows references = evenly_spaced(size, 256);
    support.assign(size, 0.0);
    parallel_for(size, workers, [&](int i) {
        double weighted = 0.0, total = 0.0;
        for (int j : references) {
            const double ds = distance(source, i, j), dt = distance(target, i, j);
            if (std::min(ds, dt) >= min_edge) {
                const double gap = std::abs(ds - dt);
                weighted += (0.60 * kernel(gap, 0.038) + 0.40 * kernel(gap, 0.085)) * weight[j];
                total += weight[j];
            }
        }
        support[i] = weighted / std::max(total, 1e-9);
    });
    Rows top = row_numbers(size);
    std::stable_sort(top.begin(), top.end(), [&](int a, int b) {
        return weight[a] * (0.12 + support[a]) > weight[b] * (0.12 + support[b]);
    });
    Rows broad = row_numbers(size);
    std::sort(broad.begin(), broad.end(), [&](int a, int b) {
        return std::tuple(source.coarse[a], -weight[a], a) < std::tuple(source.coarse[b], -weight[b], b);
    });
    Rows positions(size, 0), next(size, 0);
    for (int row : broad) {
        positions[row] = next[source.coarse[row]]++;
    }
    std::sort(broad.begin(), broad.end(), [&](int a, int b) {
        return std::tuple(positions[a], source.coarse[a], a) <
               std::tuple(positions[b], source.coarse[b], b);
    });
    Rows carried = bounded(top, prior_pivots, source, target, source.coarse, target.coarse,
                           priority_per_coarse_region);
    append(carried, broad, broad.size());
    append(carried, top, top.size());
    return bounded(carried, pivot_count, source, target, source.coarse, target.coarse,
                   total_per_coarse_region);
}

struct TriangleChoice {
    int first;
    int second;
    double quality;
    double shape;
};

std::vector<Seed> local_triangles(int anchor, const Cloud& source, const Cloud& target,
                                  const Values& weight, const Values& support) {
    const std::size_t size = source.xyz.size();
    Values first_length(size), second_length(size), span(size), gap(size), pattern(size);
    Rows active;
    for (std::size_t i = 0; i < size; ++i) {
        first_length[i] = (source.xyz[i] - source.xyz[anchor]).norm();
        second_length[i] = (target.xyz[i] - target.xyz[anchor]).norm();
        span[i] = std::min(first_length[i], second_length[i]);
        gap[i] = std::abs(first_length[i] - second_length[i]);
        if (span[i] >= min_edge && gap[i] <= edge_tolerance) {
            pattern[i] = weight[i] * (0.60 + 0.40 * std::min(span[i] / 1.25, 1.0)) *
                         (0.25 + 0.75 * kernel(gap[i], edge_tolerance)) * (0.25 + support[i]);
            active.push_back(static_cast<int>(i));
        }
    }
    if (active.size() < 2) {
        return {};
    }
    Rows strong = active, longer = std::move(active);
    std::sort(strong.begin(), strong.end(), [&](int a, int b) {
        return std::tuple(-pattern[a], -span[a], a) < std::tuple(-pattern[b], -span[b], b);
    });
    std::sort(longer.begin(), longer.end(), [&](int a, int b) {
        return std::tuple(-span[a], -pattern[a], a) < std::tuple(-span[b], -pattern[b], b);
    });
    strong.resize(std::min<std::size_t>(640, strong.size()));
    longer.resize(std::min<std::size_t>(120, longer.size()));
    Rows joined;
    append(joined, strong, 88);
    append(joined, longer, longer.size());
    append(joined, strong, strong.size());
    Rows nearby = bounded(joined, graph_size, source, target, source.regions, target.regions, 4);
    if (nearby.size() < 2) {
        joined = strong;
        append(joined, longer, longer.size());
        nearby = bounded(joined, graph_size, source, target, source.regions, target.regions, graph_size);
    }
    if (nearby.size() < 2) {
        return {};
    }

    const int count = static_cast<int>(nearby.size());
    Values ally(count), degree(count, 0.0);
    Values ds(count * count), dt(count * count), soft(count * count);
    std::vector<unsigned char> linked(count * count);
    for (int a = 0; a < count; ++a) {
        const int row = nearby[a];
        ally[a] = weight[row] * (0.30 + 0.70 * kernel(gap[row], edge_tolerance));
        for (int b = a; b < count; ++b) {
            const double s = distance(source, row, nearby[b]), t = distance(target, row, nearby[b]);
            const double delta = std::abs(s - t);
            const bool valid = delta <= edge_tolerance && std::min(s, t) >= min_edge;
            ds[a * count + b] = ds[b * count + a] = s;
            dt[a * count + b] = dt[b * count + a] = t;
            linked[a * count + b] = linked[b * count + a] = valid;
            soft[a * count + b] = soft[b * count + a] =
                valid ? 0.45 * kernel(delta, 0.085) + 0.55 * kernel(delta, 0.048) : 0.0;
        }
    }
    for (int a = 0; a < count; ++a) {
        for (int b = 0; b < count; ++b) {
            degree[a] += soft[a * count + b] * ally[b];
        }
    }
    Rows preferred = row_numbers(count), by_span = preferred;
    std::sort(preferred.begin(), preferred.end(), [&](int a, int b) {
        const int i = nearby[a], j = nearby[b];
        return std::tuple(-(0.4 + weight[i]) * degree[a], -span[i], i) <
               std::tuple(-(0.4 + weight[j]) * degree[b], -span[j], j);
    });
    std::sort(by_span.begin(), by_span.end(), [&](int a, int b) {
        const int i = nearby[a], j = nearby[b];
        return std::tuple(-span[i], -degree[a], i) < std::tuple(-span[j], -degree[b], j);
    });
    Rows trial;
    append(trial, preferred, 24);
    append(trial, by_span, 8);
    append(trial, preferred, preferred.size());
    Rows narrow;
    std::vector<unsigned char> seen(count);
    for (int index : trial) {
        if (!seen[index]) {
            seen[index] = true;
            narrow.push_back(index);
            if (narrow.size() == neighbor_limit) {
                break;
            }
        }
    }
    std::vector<TriangleChoice> candidates;
    for (std::size_t a = 0; a < narrow.size(); ++a) {
        const int a_local = narrow[a], i = nearby[a_local];
        for (std::size_t b = a + 1; b < narrow.size(); ++b) {
            const int b_local = narrow[b], j = nearby[b_local];
            const int cell = a_local * count + b_local;
            if (!linked[cell]) {
                continue;
            }
            const double area = std::min(
                (source.xyz[i] - source.xyz[anchor]).cross(source.xyz[j] - source.xyz[anchor]).norm(),
                (target.xyz[i] - target.xyz[anchor]).cross(target.xyz[j] - target.xyz[anchor]).norm());
            const double width = std::max({first_length[i], second_length[i], first_length[j],
                                           second_length[j], ds[cell], dt[cell]});
            const double shape = area / (width * width);
            if (shape < 0.105 || width < 0.45) {
                continue;
            }
            double shared = 0.0;
            for (int k = 0; k < count; ++k) {
                shared += std::min(soft[a_local * count + k], soft[b_local * count + k]) * ally[k];
            }
            const double length = gap[i] + gap[j] + std::abs(ds[cell] - dt[cell]);
            const double quality = (0.30 + shared) * std::sqrt(weight[i] * weight[j]) *
                                   (0.6 + 0.4 * shape) / (1.0 + length / 0.11);
            candidates.push_back({i, j, quality, shape});
        }
    }
    Rows endpoint_usage(size, 0);
    std::vector<Seed> result;
    for (const bool spread : {false, true}) {
        std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
            if (spread) {
                return std::tuple(-a.shape, -a.quality, a.first, a.second) <
                       std::tuple(-b.shape, -b.quality, b.first, b.second);
            }
            return std::tuple(-a.quality, -a.shape, a.first, a.second) <
                   std::tuple(-b.quality, -b.shape, b.first, b.second);
        });
        for (const auto& candidate : candidates) {
            Seed ids{anchor, candidate.first, candidate.second};
            std::sort(ids.begin(), ids.end());
            if (endpoint_usage[candidate.first] >= 2 || endpoint_usage[candidate.second] >= 2 ||
                std::find(result.begin(), result.end(), ids) != result.end()) {
                continue;
            }
            result.push_back(ids);
            ++endpoint_usage[candidate.first];
            ++endpoint_usage[candidate.second];
            if (result.size() >= (spread ? 4U : 3U)) {
                break;
            }
        }
    }
    return result;
}

bool fit(const Cloud& source, const Cloud& target, const Seed& seed, Pose& pose) {
    Point x_center = Point::Zero(), y_center = Point::Zero();
    for (int row : seed) {
        x_center += source.xyz[row];
        y_center += target.xyz[row];
    }
    x_center /= 3.0;
    y_center /= 3.0;
    Eigen::Matrix3d cross = Eigen::Matrix3d::Zero();
    for (int row : seed) {
        cross += (source.xyz[row] - x_center) * (target.xyz[row] - y_center).transpose();
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.singularValues()[1] < 0.025 * svd.singularValues()[0]) {
        return false;
    }
    Eigen::Matrix3d v = svd.matrixV();
    if ((v * svd.matrixU().transpose()).determinant() < 0.0) {
        v.col(2) *= -1.0;
    }
    const Eigen::Matrix3d rotation = v * svd.matrixU().transpose();
    const Point translation = y_center - rotation * x_center;
    for (int row : seed) {
        if ((rotation * source.xyz[row] + translation - target.xyz[row]).norm() > 0.085) {
            return false;
        }
    }
    pose = Pose::Identity();
    pose.topLeftCorner<3, 3>() = rotation;
    pose.topRightCorner<3, 1>() = translation;
    return true;
}

bool validate(const Cloud& source, const Cloud& target, const Values& weight, Proposal& proposal) {
    const auto size = source.xyz.size();
    const int src_cells = *std::max_element(source.regions.begin(), source.regions.end()) + 1;
    const int dst_cells = *std::max_element(target.regions.begin(), target.regions.end()) + 1;
    using CellTally = std::array<double, 3>;
    std::vector<CellTally> source_scores(src_cells), target_scores(dst_cells);
    std::vector<unsigned char> source_supported(src_cells), target_supported(dst_cells);
    int support = 0;
    const auto& p = proposal.pose;
    constexpr std::array<double, 3> limits{0.05 * 0.05, 0.10 * 0.10, 0.16 * 0.16};
    for (std::size_t i = 0; i < size; ++i) {
        const Seed& seed = proposal.seed;
        if (std::any_of(seed.begin(), seed.end(), [&](int row) {
                return source.ids[row] == source.ids[i] || target.ids[row] == target.ids[i];
            })) {
            continue;
        }
        const double error =
            (p.topLeftCorner<3, 3>() * source.xyz[i] + p.topRightCorner<3, 1>() - target.xyz[i])
                .squaredNorm();
        const int source_id = source.regions[i], target_id = target.regions[i];
        if (error < 0.12 * 0.12) {
            ++support;
            source_supported[source_id] = target_supported[target_id] = true;
        }
        for (std::size_t j = 0; j < limits.size(); ++j) {
            const double base = std::max(0.0, 1.0 - error / limits[j]) * weight[i];
            source_scores[source_id][j] += base;
            target_scores[target_id][j] += base;
        }
    }
    if (size >= 18 &&
        (support < 3 || std::count(source_supported.begin(), source_supported.end(), true) < 2 ||
         std::count(target_supported.begin(), target_supported.end(), true) < 2)) {
        return false;
    }
    for (std::size_t j = 0; j < limits.size(); ++j) {
        double s = 0.0, t = 0.0;
        for (const auto& cell : source_scores) {
            s += std::min(2.0, cell[j]);
        }
        for (const auto& cell : target_scores) {
            t += std::min(2.0, cell[j]);
        }
        proposal.scores[j] = 2.0 * s * t / std::max(s + t, 1e-12);
    }
    return true;
}

Hypotheses prune_hypotheses(const Cloud& source, const std::vector<Proposal>& proposals,
                            const std::vector<unsigned char>& valid) {
    const Rows anchor_ids = evenly_spaced(static_cast<int>(source.xyz.size()), 24);
    std::vector<Points> actions(proposals.size());
    Rows active;
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        if (!valid[i]) {
            continue;
        }
        active.push_back(static_cast<int>(i));
        for (int id : anchor_ids) {
            const Pose& pose = proposals[i].pose;
            actions[i].push_back(pose.topLeftCorner<3, 3>() * source.xyz[id] +
                                 pose.topRightCorner<3, 1>());
        }
    }
    const auto adjacent = [&](int first, int second) {
        double total = 0.0;
        for (std::size_t i = 0; i < anchor_ids.size(); ++i) {
            total += (actions[first][i] - actions[second][i]).squaredNorm();
        }
        return total / anchor_ids.size() < pose_separation * pose_separation;
    };
    Rows chosen;
    constexpr std::array<std::array<int, 2>, 4> passes{{{1, 32}, {0, 16}, {2, 16}, {1, pose_limit}}};
    for (const auto& pass : passes) {
        const int axis = pass[0];
        const auto before = chosen.size();
        Rows order = active;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return proposals[a].scores[axis] > proposals[b].scores[axis];
        });
        for (int row : order) {
            if (std::any_of(chosen.begin(), chosen.end(),
                            [&](int other) { return adjacent(row, other); })) {
                continue;
            }
            chosen.push_back(row);
            if (chosen.size() == pose_limit ||
                chosen.size() - before == static_cast<std::size_t>(pass[1])) {
                break;
            }
        }
        if (chosen.size() == pose_limit) {
            break;
        }
    }
    std::stable_sort(chosen.begin(), chosen.end(),
                     [&](int a, int b) { return proposals[a].scores[1] > proposals[b].scores[1]; });
    Hypotheses hypotheses;
    for (int index : chosen) {
        const Proposal& proposal = proposals[index];
        hypotheses.poses.push_back(proposal.pose);
        hypotheses.seeds.emplace_back(proposal.seed.begin(), proposal.seed.end());
    }
    return hypotheses;
}

} // namespace

Hypotheses propose_triangles(const std::vector<Eigen::Matrix<double, 1, 6>>& raw,
                             const std::vector<double>& prior, int workers) {
    if ((!prior.empty() && prior.size() != raw.size()) || workers < 1 ||
        raw.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "expected a prior for each ordered correspondence and positive threads");
    }
    if (std::any_of(prior.begin(), prior.end(),
                    [](double value) { return !std::isfinite(value) || value < 0.0; })) {
        throw std::invalid_argument("expected finite, nonnegative priors");
    }
    Points sx, tx;
    sx.reserve(raw.size());
    tx.reserve(raw.size());
    for (const auto& row : raw) {
        if (!row.allFinite()) {
            throw std::invalid_argument("expected finite Nx6 correspondences");
        }
        sx.emplace_back(row.head<3>().transpose());
        tx.emplace_back(row.tail<3>().transpose());
    }
    if (raw.size() < 3) {
        return {};
    }
    const Cloud source = build_cloud(std::move(sx)), target = build_cloud(std::move(tx));
    const double maximum = prior.empty() ? 0.0 : *std::max_element(prior.begin(), prior.end());
    Values weights;
    weights.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const double scalar = maximum > 0.0 ? prior[i] / maximum : 1.0;
        weights.push_back((0.25 + 0.75 * scalar) /
                          std::sqrt(static_cast<double>(source.repeats[i]) * target.repeats[i]));
    }
    Values support;
    const Rows pivots = choose_pivots(source, target, weights, support, workers);
    std::vector<std::vector<Seed>> pivot_seeds(pivots.size());
    parallel_for(pivots.size(), workers, [&](std::size_t i) {
        pivot_seeds[i] = local_triangles(pivots[i], source, target, weights, support);
    });
    std::set<Seed> seen;
    std::vector<Proposal> proposals;
    for (const auto& seeds : pivot_seeds) {
        for (const Seed& seed : seeds) {
            if (seen.insert(seed).second) {
                proposals.push_back({Pose::Identity(), seed, {}});
            }
        }
    }
    std::vector<unsigned char> valid(proposals.size(), false);
    parallel_for(proposals.size(), workers, [&](std::size_t i) {
        Proposal& proposal = proposals[i];
        valid[i] = fit(source, target, proposal.seed, proposal.pose) &&
                   validate(source, target, weights, proposal);
    });
    return prune_hypotheses(source, proposals, valid);
}

} // namespace hppc::detail
