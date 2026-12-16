#pragma once

#include <vector>

#include <Eigen/Core>

#include "ranking.hpp"

namespace hppc::detail {

struct Preselection {
    std::vector<Eigen::Matrix4d> poses;
    std::vector<std::vector<int>> seeds;
    // Indices refer to the distinct poses stored above.
    std::vector<int> indices;
    int reference = -1;
};

std::vector<double> descriptor_prior(const std::vector<RawCorrespondence>& raw,
                                     const std::vector<Eigen::Vector3d>& sx,
                                     const std::vector<Eigen::Vector3d>& tx, const Eigen::MatrixXd& sf,
                                     const Eigen::MatrixXd& tf);

Preselection preselect_hypotheses(const std::vector<RawCorrespondence>& raw,
                                  const std::vector<double>& prior,
                                  const std::vector<Eigen::Vector3d>& sx,
                                  const std::vector<Eigen::Vector3d>& tx, const Eigen::MatrixXd& sf,
                                  const Eigen::MatrixXd& tf,
                                  const std::vector<Eigen::Matrix4d>& candidates,
                                  const std::vector<std::vector<int>>& seed_rows, int threads);

} // namespace hppc::detail
