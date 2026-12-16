#include "preselection.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "descriptor_support.hpp"
#include "parallel.hpp"
#include "point_tree.hpp"
#include "preselection_detail.hpp"

namespace hppc::detail {
namespace {

using namespace preselection_detail;
using Seeds = std::vector<std::vector<int>>;

constexpr int preselection_limit = 24;
constexpr double pose_separation = .12;

template <typename T> std::vector<int> descending(const std::vector<T>& values) {
    std::vector<int> order(values.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return values[i] > values[j]; });
    return order;
}

template <typename T>
std::vector<T> gather(const std::vector<T>& values, const std::vector<int>& indices) {
    std::vector<T> result;
    result.reserve(indices.size());
    for (const int slot : indices) {
        result.push_back(values[slot]);
    }
    return result;
}

struct CloudRegions {
    const Points& xyz;
    Grid endpoint;
    Grid region;

    explicit CloudRegions(const Points& points)
        : xyz(points), endpoint(group(points, .05)), region(group(points, .45)) {}

    bool outside(int row, const std::vector<int>& seeds) const {
        if (seeds.empty() || seeds.front() < 0) {
            return true;
        }
        constexpr double halo = .18;
        for (const int id : seeds) {
            if (id >= 0 && (region.ids[row] == region.ids[id] ||
                            (xyz[row] - xyz[id]).squaredNorm() <= halo * halo)) {
                return false;
            }
        }
        return true;
    }

    std::pair<double, int> support(const std::vector<int>& rows,
                                   const std::vector<double>& values) const {
        std::vector<int> first_region(endpoint.first.size(), -1);
        std::vector<double> peak(endpoint.first.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const int group_id = endpoint.ids[rows[i]];
            const int region_id = region.ids[rows[i]];
            if (first_region[group_id] < 0) {
                first_region[group_id] = region_id;
            }
            peak[group_id] = std::max(peak[group_id], values[i]);
        }
        std::vector<double> region_mass(region.first.size());
        for (std::size_t i = 0; i < first_region.size(); ++i) {
            if (first_region[i] >= 0) {
                region_mass[first_region[i]] += peak[i];
            }
        }
        double mass = 0.0;
        int visited = 0;
        for (const double value : region_mass) {
            visited += value > .05;
            mass += std::min(3.0, value);
        }
        return {mass, visited};
    }
};

struct Support {
    std::vector<int> count;
    std::vector<double> soft;
    std::vector<double> held;
};

Support measure_support(const std::vector<RawCorrespondence>& raw, const std::vector<double>& prior,
                        const Poses& poses, const Seeds& seeds, int threads) {
    Points sx, tx;
    sx.reserve(raw.size());
    tx.reserve(raw.size());
    std::vector<double> weight;
    weight.reserve(prior.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        sx.push_back(raw[i].head<3>().transpose());
        tx.push_back(raw[i].tail<3>().transpose());
        weight.push_back(.75 + .25 * std::clamp(prior[i], 0.0, 1.0));
    }
    const CloudRegions source(sx), target(tx);
    Support out{std::vector<int>(poses.size()), std::vector<double>(poses.size()),
                std::vector<double>(poses.size())};
    parallel_for(poses.size(), threads, [&](std::size_t i) {
        const Eigen::Matrix3d rotation = poses[i].topLeftCorner<3, 3>();
        const Point translation = poses[i].topRightCorner<3, 1>();
        std::vector<int> held_rows;
        std::vector<double> held_values;
        for (std::size_t k = 0; k < raw.size(); ++k) {
            constexpr double radius = .10;
            const Point delta = (rotation * sx[k] + translation) - tx[k];
            const double d2 = delta.squaredNorm();
            if (d2 <= radius * radius) {
                const double vote = std::max(0.0, 1.0 - d2 / (radius * radius));
                ++out.count[i];
                out.soft[i] += vote;
                if (source.outside(static_cast<int>(k), seeds[i]) &&
                    target.outside(static_cast<int>(k), seeds[i])) {
                    held_rows.push_back(static_cast<int>(k));
                    held_values.push_back(vote * weight[k]);
                }
            }
        }
        if (!held_rows.empty()) {
            const auto [a, sa] = source.support(held_rows, held_values);
            const auto [b, sb] = target.support(held_rows, held_values);
            out.held[i] = std::min(a, b) * (.60 + .40 * std::min(1.0, std::min(sa, sb) / 3.0));
        }
    });
    return out;
}

std::vector<Points> actions(const Poses& poses, const Points& anchors) {
    std::vector<Points> out(poses.size());
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const Eigen::Matrix3d rotation = poses[i].topLeftCorner<3, 3>();
        const Point translation = poses[i].topRightCorner<3, 1>();
        out[i].reserve(anchors.size());
        for (const auto& p : anchors) {
            out[i].push_back(rotation * p + translation);
        }
    }
    return out;
}

bool separated(const std::vector<Points>& moved, int index, const std::vector<int>& picks) {
    const double threshold = moved[index].size() * (pose_separation * pose_separation);
    for (const int picked : picks) {
        double distance = 0.0;
        for (std::size_t k = 0; k < moved[index].size(); ++k) {
            distance += (moved[index][k] - moved[picked][k]).squaredNorm();
        }
        if (distance < threshold) {
            return false;
        }
    }
    return true;
}

std::vector<double> ranks(const std::vector<double>& values,
                          const std::vector<std::uint8_t>* known = nullptr) {
    std::vector<double> order;
    order.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!known || (*known)[i]) {
            order.push_back(values[i]);
        }
    }
    std::sort(order.begin(), order.end());
    order.erase(std::unique(order.begin(), order.end()), order.end());
    std::vector<double> result(values.size());
    if (order.size() > 1) {
        const double denom = static_cast<double>(order.size() - 1);
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (!known || (*known)[i]) {
                result[i] =
                    (std::lower_bound(order.begin(), order.end(), values[i]) - order.begin()) / denom;
            }
        }
    }
    return result;
}

int choose_initial_pose(const Poses& branch, const Support& support, const std::vector<double>& dense,
                        const Points& anchors, const DescriptorEvaluator& validator) {
    std::vector<int> raw_order(branch.size());
    std::iota(raw_order.begin(), raw_order.end(), 0);
    std::stable_sort(raw_order.begin(), raw_order.end(), [&](int i, int j) {
        return std::tie(support.count[i], support.soft[i]) > std::tie(support.count[j], support.soft[j]);
    });
    auto held_order = raw_order;
    std::stable_sort(held_order.begin(), held_order.end(),
                     [&](int i, int j) { return support.held[i] > support.held[j]; });
    std::vector<int> picks{held_order.front()};
    const int raw_slot = raw_order.front();
    if (picks.front() != raw_slot) {
        picks.push_back(raw_slot);
    }
    const auto moved = actions(branch, anchors);
    for (std::size_t k = 0; k < branch.size() && picks.size() < preselection_limit; ++k) {
        for (const int slot : {held_order[k], raw_order[k]}) {
            if (picks.size() == preselection_limit) {
                break;
            }
            if (separated(moved, slot, picks)) {
                picks.push_back(slot);
            }
        }
    }
    if (picks.size() == 1) {
        return picks.front();
    }
    const auto paired = validator.score(gather(branch, picks));
    const auto geometry = gather(dense, picks);
    const auto held = gather(support.held, picks);
    const auto raw_count = gather(support.count, picks);
    const auto geometry_rank = ranks(geometry);
    const auto held_rank = ranks(held);
    const auto paired_rank = ranks(paired.score, &paired.known);
    const double minimum = paired.known[0] ? paired.score[0] + .006 : .006;
    const double base = .45 * geometry_rank[0] + .30 * held_rank[0] + .25 * paired_rank[0];
    double largest = base + .04;
    int chosen = picks.front();
    for (std::size_t i = 1; i < picks.size(); ++i) {
        const double combined = .45 * geometry_rank[i] + .30 * held_rank[i] + .25 * paired_rank[i];
        if (paired.known[i] && paired.score[i] > minimum && geometry[i] >= .80 * geometry[0] &&
            held[i] >= .65 * held[0] && raw_count[i] >= std::max(3.0, .50 * raw_count[0]) &&
            combined > largest) {
            chosen = picks[i];
            largest = combined;
        }
    }
    return chosen;
}

int choose_reference(int selector, const std::vector<double>& dense, const Support& support,
                     const DescriptorScores& paired) {
    const auto n = dense.size();
    std::vector<double> c0(n), appearance(n), score(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double geometric = -std::expm1(-dense[i] / .22);
        c0[i] =
            std::sqrt((-std::expm1(-support.held[i] / 8.0)) * (-std::expm1(-support.count[i] / 22.0)));
        const double both = 2.0 * geometric * c0[i] / std::max(geometric + c0[i], 1e-12);
        if (paired.known[i] && paired.mass[i] > 0.0) {
            appearance[i] = paired.score[i] * (-std::expm1(-paired.mass[i] / .10));
        }
        score[i] = .55 * geometric + (1.0 - .55) * both + .18 * appearance[i];
    }
    int winner = selector;
    for (std::size_t i = 0; i < n; ++i) {
        const bool maintained = dense[i] >= .90 * dense[selector] &&
                                support.held[i] >= .72 * support.held[selector] &&
                                c0[i] >= .82 * c0[selector] &&
                                support.count[i] >= std::max(3.0, .60 * support.count[selector]);
        const double delta = appearance[i] - appearance[selector];
        const bool texture =
            paired.known[i] && paired.mass[i] >= .025 && appearance[i] >= 0.0 && delta > .020;
        const bool independent =
            dense[i] - dense[selector] >= std::max(.006, .08 * dense[selector]) &&
            support.held[i] - support.held[selector] >= std::max(.30, .12 * support.held[selector]) &&
            delta >= -.025;
        if (maintained && score[i] > score[selector] + .020 && (texture || independent) &&
            score[i] > score[winner]) {
            winner = static_cast<int>(i);
        }
    }
    return winner;
}

std::vector<int> choose_subset(int selector, int reference, const std::vector<double>& dense,
                               const std::vector<double>& held, const std::vector<double>& paired,
                               const std::vector<Points>& moved) {
    std::vector<double> quality(dense.size());
    for (std::size_t i = 0; i < quality.size(); ++i) {
        quality[i] = .6 * (1.0 - std::exp(-dense[i] / .22)) + .4 * (1.0 - std::exp(-held[i] / 8.0));
    }
    std::vector<int> kept{selector};
    const auto add = [&](int slot) {
        if (kept.size() < preselection_limit && separated(moved, slot, kept)) {
            kept.push_back(slot);
        }
    };
    const std::array<std::vector<int>, 3> ranked{descending(quality), descending(held),
                                                 descending(paired)};
    for (std::size_t i = 0; i < dense.size() && kept.size() < preselection_limit; ++i) {
        for (const auto& order : ranked) {
            add(order[i]);
        }
    }
    if (std::find(kept.begin(), kept.end(), reference) == kept.end()) {
        kept.insert(kept.begin(), reference);
    }
    return kept;
}

} // namespace

std::vector<double> descriptor_prior(const std::vector<RawCorrespondence>& raw, const Points& sx,
                                     const Points& tx, const Eigen::MatrixXd& sf,
                                     const Eigen::MatrixXd& tf) {
    if (sx.empty() || tx.empty() || sf.rows() != static_cast<Eigen::Index>(sx.size()) ||
        tf.rows() != static_cast<Eigen::Index>(tx.size()) || sf.cols() != tf.cols() ||
        !supported_descriptor_dimension(int(sf.cols()))) {
        throw std::invalid_argument(
            "Expected two nonempty clouds with aligned 32D, 33D or 256D features");
    }
    const PointTree source(sx), target(tx);
    std::vector<double> weight(raw.size(), .75), distance;
    std::vector<std::size_t> known;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        double dx, dy;
        int ix, iy;
        source.query(raw[i].head<3>().transpose(), 1, std::numeric_limits<double>::infinity(), &dx, &ix);
        target.query(raw[i].tail<3>().transpose(), 1, std::numeric_limits<double>::infinity(), &dy, &iy);
        if (dx <= 2e-5 && dy <= 2e-5) {
            double d = 0.0;
            for (Eigen::Index j = 0; j < sf.cols(); ++j) {
                const double diff = sf(ix, j) - tf(iy, j);
                d += diff * diff;
            }
            known.push_back(i);
            distance.push_back(d);
        }
    }
    auto sorted = distance;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < distance.size(); ++i) {
        const auto limits = std::equal_range(sorted.begin(), sorted.end(), distance[i]);
        const double rank = ((limits.first - sorted.begin()) + (limits.second - sorted.begin())) /
                            (2.0 * static_cast<double>(sorted.size()));
        weight[known[i]] = 1.0 - .50 * rank;
    }
    return weight;
}

Preselection preselect_hypotheses(const std::vector<RawCorrespondence>& raw,
                                  const std::vector<double>& prior, const Points& sx, const Points& tx,
                                  const Eigen::MatrixXd& sf, const Eigen::MatrixXd& tf,
                                  const Poses& candidates, const Seeds& seed_rows, int threads) {
    if (raw.empty() || raw.size() != prior.size() || sx.empty() || tx.empty() ||
        candidates.size() != seed_rows.size() || threads < 1) {
        throw std::invalid_argument("Invalid candidates or registration inputs");
    }
    Preselection panel;
    if (candidates.empty())
        return panel;

    // Keep the first seed assignment for bit-identical transforms.
    using MatrixKey = std::array<unsigned char, 16 * sizeof(double)>;
    std::map<MatrixKey, int> slot_of_pose;
    std::vector<int> candidate_slots, first_candidate;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (std::any_of(seed_rows[i].begin(), seed_rows[i].end(), [&](int row) {
                return row < -1 || (row >= 0 && static_cast<std::size_t>(row) >= raw.size());
            })) {
            throw std::invalid_argument("Seed index outside input correspondences");
        }
        MatrixKey key;
        std::memcpy(key.data(), candidates[i].data(), key.size());
        const auto [it, inserted] = slot_of_pose.emplace(key, static_cast<int>(panel.poses.size()));
        if (inserted) {
            panel.poses.push_back(candidates[i]);
            panel.seeds.push_back(seed_rows[i]);
            first_candidate.push_back(static_cast<int>(i));
        }
        candidate_slots.push_back(it->second);
    }

    const Points anchors = gather(sx, evenly_spaced(static_cast<int>(sx.size()), 24));
    const auto dense = dense_scores(sx, tx, panel.poses, threads);
    const DescriptorEvaluator validator(sx, tx, sf, tf, static_cast<unsigned>(threads));
    const Support support = measure_support(raw, prior, candidates, seed_rows, threads);
    const int initial =
        choose_initial_pose(candidates, support, gather(dense, candidate_slots), anchors, validator);
    const int selector = candidate_slots[initial];
    const Support unique_support{gather(support.count, first_candidate),
                                 gather(support.soft, first_candidate),
                                 gather(support.held, first_candidate)};
    const auto paired = validator.score(panel.poses);
    panel.reference = choose_reference(selector, dense, unique_support, paired);
    panel.indices = choose_subset(selector, panel.reference, dense, unique_support.held, paired.score,
                                  actions(panel.poses, anchors));
    return panel;
}

} // namespace hppc::detail
