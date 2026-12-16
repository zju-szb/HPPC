#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <vector>

namespace hppc::detail {

struct DescriptorScores {
    std::vector<double> score;
    std::vector<double> mass;
    std::vector<std::uint8_t> known;
};

// Reuse the same pair's descriptor ranks for every candidate subset.
class DescriptorEvaluator {
public:
    DescriptorEvaluator(const std::vector<Eigen::Vector3d>& sx, const std::vector<Eigen::Vector3d>& tx,
                        const Eigen::MatrixXd& sf, const Eigen::MatrixXd& tf, unsigned workers = 1);
    ~DescriptorEvaluator();
    DescriptorEvaluator(DescriptorEvaluator&&) noexcept;
    DescriptorEvaluator& operator=(DescriptorEvaluator&&) noexcept;

    DescriptorScores score(const std::vector<Eigen::Matrix4d>& poses) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hppc::detail
