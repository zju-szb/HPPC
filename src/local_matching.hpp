#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace hppc::detail {

enum class Descriptor { fpfh, fcgf, geotransformer };

constexpr int descriptor_dimension(Descriptor descriptor) {
    return descriptor == Descriptor::fpfh ? 33 : descriptor == Descriptor::fcgf ? 32 : 256;
}

constexpr bool supported_descriptor_dimension(int dimension) {
    return dimension == 32 || dimension == 33 || dimension == 256;
}
using PoseSeeds = std::pair<std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3d>>;

struct MatchEvidence {
    double joint = 0.;
    bool observable = false;
    std::array<int, 2> probes{};
    std::array<int, 2> regions{};
    std::array<bool, 2> directional_observable{};
};

// Cache directional matches before comparing hypotheses on their shared queries.
class PairwiseMatcher {
public:
    PairwiseMatcher(const std::vector<Eigen::Vector3d>& sx, const std::vector<Eigen::Vector3d>& tx,
                    const Eigen::MatrixXd& sf, const Eigen::MatrixXd& tf,
                    const std::vector<Eigen::Matrix4d>& poses, const std::vector<PoseSeeds>& seeds = {},
                    Descriptor descriptor = Descriptor::fpfh, unsigned workers = 1);
    ~PairwiseMatcher();
    PairwiseMatcher(PairwiseMatcher&&) noexcept;
    PairwiseMatcher& operator=(PairwiseMatcher&&) noexcept;

    std::size_t size() const noexcept;

    // Signed first-minus-second margins. Concurrent reads are safe after construction.
    MatchEvidence compare(std::size_t first, std::size_t second) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hppc::detail
