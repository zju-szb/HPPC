#include "descriptor_support.hpp"
#include "local_matching.hpp"

#include "parallel.hpp"
#include "point_tree.hpp"
#include "preselection_detail.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace hppc::detail {
namespace {

using Point = Eigen::Vector3d;
using Pose = Eigen::Matrix4d;
using Points = std::vector<Point>;
using Bytes = std::vector<std::uint8_t>;
using Values = std::vector<double>;

constexpr double radius = 0.12;
constexpr double rival_distance = 0.18;
constexpr int probe_limit = 128;
constexpr int alternatives = 6;

std::vector<int> choose_probes(const Points& points, const std::vector<int>& regions) {
    auto first = preselection_detail::group(points, 0.11).first;
    std::sort(first.begin(), first.end());
    std::vector<int> used(points.size(), 0);
    std::vector<std::tuple<int, int, int>> order;
    for (int i : first) {
        order.emplace_back(used[regions[i]]++, regions[i], i);
    }
    std::sort(order.begin(), order.end());
    order.resize(std::min<std::size_t>(order.size(), probe_limit));
    std::vector<int> indices;
    for (const auto& fields : order) {
        indices.push_back(std::get<2>(fields));
    }
    return indices;
}

struct Cloud {
    const Points points;
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> features;
    const std::vector<int> regions;
    const std::vector<int> tie_cells;
    const std::vector<int> probes;
    const int region_count;
    const PointTree tree;

    Cloud(const Points& cloud, const Eigen::MatrixXd& descriptors, Eigen::Index dimension)
        : points(validated(cloud, descriptors, dimension)), features(descriptors),
          regions(preselection_detail::group(points, 0.60).ids),
          tie_cells(preselection_detail::group(points, 0.40).ids),
          probes(choose_probes(points, regions)),
          region_count(*std::max_element(regions.begin(), regions.end()) + 1), tree(points) {}

private:
    static const Points& validated(const Points& xyz, const Eigen::MatrixXd& f, Eigen::Index dim) {
        if (xyz.empty() || xyz.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            f.rows() != static_cast<Eigen::Index>(xyz.size()) || f.cols() != dim || !f.allFinite() ||
            std::any_of(xyz.begin(), xyz.end(), [](const Point& point) { return !point.allFinite(); })) {
            throw std::invalid_argument("expected finite XYZ and aligned descriptor channels");
        }
        return xyz;
    }
};

struct State {
    double score = 0.;
    double geometry = 0.;
    double capacity = 0.;
    int region = -1;
};

class Direction {
public:
    Direction(const Cloud& source, const Cloud& target, int workers)
        : source_(source), target_(target),
          affinities_(source.probes.size() * target.points.size(), 0.0f), weights_(source.probes.size()),
          source_regions_(source.probes.size()) {
        std::vector<int> count(source.region_count, 0);
        for (std::size_t i = 0; i < source.probes.size(); ++i) {
            source_regions_[i] = source.regions[source.probes[i]];
            ++count[source_regions_[i]];
        }
        parallel_for(source.probes.size(), workers, [&](std::size_t i) {
            weights_[i] = query_affinity(i) / count[source_regions_[i]];
        });
        weight_mass_ = std::max(1e-12, std::accumulate(weights_.begin(), weights_.end(), 0.0));
    }

    std::vector<State> lookup(const std::vector<Pose>& poses, bool reverse, int workers) const {
        const std::size_t probes = source_.probes.size();
        const int neighbor_count = std::min(alternatives, static_cast<int>(target_.points.size()));
        std::vector<State> found(poses.size() * probes);
        parallel_for(poses.size(), workers, [&](std::size_t slot) {
            const Pose& pose = poses[slot];
            Eigen::Matrix3d rotation = pose.topLeftCorner<3, 3>();
            Point translation = pose.topRightCorner<3, 1>();
            if (reverse) {
                rotation.transposeInPlace();
                translation = -(rotation * translation).eval();
            }
            std::vector<int> region_count(target_.region_count, 0);
            for (std::size_t i = 0; i < probes; ++i) {
                if (weights_[i] <= 0.0) {
                    continue;
                }
                std::array<double, alternatives> distances{};
                std::array<int, alternatives> indices{};
                const Point query = rotation * source_.points[source_.probes[i]] + translation;
                target_.tree.query(query, neighbor_count, radius, distances.data(), indices.data());
                double best = -1.0, sum = 0.0, sum_geometry = 0.0, max_geometry = 0.0;
                int best_id = -1;
                for (int j = 0; j < neighbor_count; ++j) {
                    if (indices[j] < 0) {
                        break;
                    }
                    const double ratio = distances[j] / radius;
                    const double spatial = std::max(0.0, 1.0 - ratio * ratio);
                    const double weighted =
                        affinities_[i * target_.points.size() + indices[j]] * spatial;
                    if (weighted > best) {
                        best = weighted;
                        best_id = indices[j];
                    }
                    sum += weighted;
                    sum_geometry += spatial;
                    max_geometry = std::max(max_geometry, spatial);
                }
                if (max_geometry > 0.0) {
                    State& state = found[slot * probes + i];
                    const double peak = best / std::max(max_geometry, 1e-12);
                    const double mean = sum / std::max(sum_geometry, 1e-12);
                    state.score = 0.75 * peak + 0.25 * mean;
                    state.geometry = max_geometry;
                    state.region = target_.regions[best_id];
                    ++region_count[state.region];
                }
            }
            for (std::size_t j = 0; j < probes; ++j) {
                State& state = found[slot * probes + j];
                if (state.region >= 0) {
                    state.capacity = std::sqrt(state.geometry / region_count[state.region]);
                }
            }
        });
        return found;
    }

    std::pair<double, double> compare(const std::vector<State>& found, std::size_t a,
                                      std::size_t b) const {
        const std::size_t probes = source_.probes.size();
        int count = 0, first_region = -1;
        bool other_region = false;
        double sum = 0.0, weighted_margin = 0.0;
        for (std::size_t i = 0; i < probes; ++i) {
            const auto& first = found[a * probes + i];
            const auto& second = found[b * probes + i];
            if (first.region < 0 || second.region < 0) {
                continue;
            }
            ++count;
            if (first_region < 0) {
                first_region = source_regions_[i];
            } else if (first_region != source_regions_[i]) {
                other_region = true;
            }
            const double weight = std::min(first.capacity, second.capacity) * weights_[i];
            sum += weight;
            weighted_margin += weight * (first.score - second.score);
        }
        if (count < 3 || !other_region) {
            return {0.0, 0.0};
        }
        return {weighted_margin / std::max(sum, 1e-12), sum / weight_mass_};
    }

private:
    double query_affinity(std::size_t probe) {
        const auto channels = source_.features.cols();
        const double* query = source_.features.data() + source_.probes[probe] * channels;
        const int count = static_cast<int>(target_.points.size());
        Values distance(count);
        std::vector<int> order(count);
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < count; ++i) {
            const double* other = target_.features.data() + i * channels;
            for (Eigen::Index j = 0; j < channels; ++j) {
                const double difference = query[j] - other[j];
                distance[i] += difference * difference;
            }
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return distance[a] < distance[b]; });
        float* affinity = affinities_.data() + probe * count;
        for (int first = 0; first < count;) {
            int end = first + 1;
            while (end < count && distance[order[end]] == distance[order[first]]) {
                ++end;
            }
            const float similarity =
                static_cast<float>(1.0 - std::sqrt(static_cast<double>(end) / count));
            for (int i = first; i < end; ++i) {
                affinity[order[i]] = similarity;
            }
            first = end;
        }
        if (distance[order.back()] <= distance[order.front()]) {
            return 0.0;
        }
        const double top = distance[order[std::min(31, count - 1)]];
        Bytes touched(target_.points.size());
        int regions = 0;
        for (int i : order) {
            if (distance[i] > top) {
                break;
            }
            if (!touched[target_.tie_cells[i]]) {
                ++regions;
                touched[target_.tie_cells[i]] = true;
            }
        }
        return 1.0 / std::sqrt(1.0 + std::log2(std::max(regions, 1)));
    }

    const Cloud& source_;
    const Cloud& target_;
    std::vector<float> affinities_;
    Values weights_;
    std::vector<int> source_regions_;
    double weight_mass_ = 0.0;
};

Bytes rival_mask(const std::vector<Pose>& poses, const Cloud& source, int workers) {
    const std::size_t count = poses.size();
    const auto sample = preselection_detail::evenly_spaced(static_cast<int>(source.probes.size()), 20);
    const std::size_t sample_count = sample.size();
    Points anchors;
    for (int slot : sample) {
        anchors.push_back(source.points[source.probes[slot]]);
    }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> locations(count,
                                                                                     sample_count * 3);
    parallel_for(count, workers, [&](std::size_t i) {
        for (std::size_t j = 0; j < sample_count; ++j) {
            locations.row(i).segment<3>(j * 3) =
                (poses[i].topLeftCorner<3, 3>() * anchors[j] + poses[i].topRightCorner<3, 1>())
                    .transpose();
        }
    });
    const Values squares = [&] {
        Values result(count);
        for (std::size_t i = 0; i < count; ++i) {
            result[i] = locations.row(i).squaredNorm();
        }
        return result;
    }();
    Bytes adjacent(count * count);
    parallel_for(count, workers, [&](std::size_t i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            const double length = squares[i] + squares[j] - 2.0 * locations.row(i).dot(locations.row(j));
            const bool rival = length / sample_count >= rival_distance * rival_distance;
            adjacent[i * count + j] = adjacent[j * count + i] = rival;
        }
    });
    return adjacent;
}

struct Pair {
    double forward = 0.0;
    double reverse = 0.0;
    double mass = 0.0;
};

int configured_threads(const Eigen::MatrixXd& features, unsigned workers) {
    if (!supported_descriptor_dimension(int(features.cols())) || workers < 1 ||
        workers > static_cast<unsigned>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Unsupported descriptor width or worker count");
    }
    return static_cast<int>(workers);
}

} // namespace

class DescriptorEvaluator::Impl {
public:
    Impl(const Points& sx, const Points& tx, const Eigen::MatrixXd& sf, const Eigen::MatrixXd& tf,
         unsigned workers)
        : threads(configured_threads(sf, workers)), source(sx, sf, sf.cols()), target(tx, tf, sf.cols()),
          forward(source, target, threads), reverse(target, source, threads) {}

    DescriptorScores score(const std::vector<Pose>& poses) const;

private:
    const int threads;
    const Cloud source;
    const Cloud target;
    const Direction forward;
    const Direction reverse;
};

DescriptorScores DescriptorEvaluator::Impl::score(const std::vector<Pose>& poses) const {
    if (poses.empty()) {
        return {};
    }
    if (std::any_of(poses.begin(), poses.end(), [](const Pose& pose) {
            const Eigen::Matrix3d r = pose.topLeftCorner<3, 3>();
            const Eigen::RowVector4d last(0., 0., 0., 1.);
            return !pose.allFinite() || (pose.row(3) - last).cwiseAbs().maxCoeff() > 1e-6 ||
                   std::abs(r.determinant() - 1.0) > 1e-3 ||
                   (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() > 1e-3;
        })) {
        throw std::invalid_argument("expected proper source-to-target rigid poses");
    }
    const auto fd = forward.lookup(poses, false, threads);
    const auto rd = reverse.lookup(poses, true, threads);
    const auto rivals = rival_mask(poses, source, threads);
    const std::size_t count = poses.size();
    std::vector<Pair> pairs(count * count);
    parallel_for(count, threads, [&](std::size_t i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            if (!rivals[i * count + j]) {
                continue;
            }
            const auto f = forward.compare(fd, i, j);
            const auto r = reverse.compare(rd, i, j);
            const double mass = f.second + r.second;
            pairs[i * count + j] = {f.first * f.second, r.first * r.second, mass};
            pairs[j * count + i] = {-f.first * f.second, -r.first * r.second, mass};
        }
    });
    DescriptorScores result{Values(count), Values(count), Bytes(count)};
    parallel_for(count, threads, [&](std::size_t i) {
        double total = 0.0, signed_mass = 0.0;
        const auto first = i * count;
        for (std::size_t j = 0; j < count; ++j) {
            const auto& pair = pairs[first + j];
            if (pair.mass <= 0.0) {
                continue;
            }
            int density = 0;
            for (std::size_t k = 0; k < count; ++k) {
                density += pairs[first + k].mass > 0.0 && !rivals[j * count + k];
            }
            const double scale = 1.0 / std::max(density, 1);
            total += pair.mass * scale;
            signed_mass += (pair.forward + pair.reverse) * scale;
        }
        result.score[i] = std::clamp(signed_mass / std::max(total, 1e-12), -1.0, 1.0);
        result.mass[i] = total;
        result.known[i] = total > 0.0;
    });
    return result;
}

DescriptorEvaluator::DescriptorEvaluator(const Points& sx, const Points& tx, const Eigen::MatrixXd& sf,
                                         const Eigen::MatrixXd& tf, unsigned workers)
    : impl_(std::make_unique<Impl>(sx, tx, sf, tf, workers)) {}

DescriptorEvaluator::~DescriptorEvaluator() = default;
DescriptorEvaluator::DescriptorEvaluator(DescriptorEvaluator&&) noexcept = default;
DescriptorEvaluator& DescriptorEvaluator::operator=(DescriptorEvaluator&&) noexcept = default;

DescriptorScores DescriptorEvaluator::score(const std::vector<Pose>& poses) const {
    return impl_->score(poses);
}

} // namespace hppc::detail
