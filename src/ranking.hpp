#pragma once

#include <vector>
#include <Eigen/Core>

#include "local_matching.hpp"

namespace hppc::detail {

using RawCorrespondence = Eigen::Matrix<double, 1, 6>;

struct RankResult {
    int selected = -1;
    int connected_count = 0;
    int edge_count = 0;
};

// A disconnected comparison graph retains the reference pose.
RankResult rank_hypotheses(const std::vector<RawCorrespondence>& raw, const std::vector<double>& prior,
                           const std::vector<Eigen::Matrix4d>& poses,
                           const std::vector<std::vector<int>>& fit_rows, const PairwiseMatcher& probes,
                           int reference, int threads);

} // namespace hppc::detail
