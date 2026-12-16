#pragma once

#include <array>

namespace hppc {

// The caller provides row-major XYZ and descriptor arrays with matching row counts.
struct CloudView {
    const double* xyz;
    const double* descriptors;
    int count;
};

struct RegistrationResult {
    int hypothesis_count = 0;
    int preselected_count = 0;
    // Both indices refer to the pruned set. A negative selected_index indicates no pose.
    int reference_index = -1;
    int selected_index = -1;
    int edge_count = 0;
    // Row-major source-to-target transforms in the original coordinate units.
    std::array<double, 16> initial_pose{};
    std::array<double, 16> final_pose{};
};

// Each correspondence contains source XYZ followed by target XYZ. Preserve input order and duplicates.
// Descriptor dimensions are 33 (FPFH), 32 (FCGF) or 256 (GeoTransformer).
// Coordinates are in meters. Set length_scale to 1 for indoor scans and 6 for KITTI.
RegistrationResult register_clouds(CloudView source, CloudView target, int descriptor_dimension,
                                   const double* correspondences, int correspondence_count,
                                   double length_scale = 1.0, int threads = 1);

} // namespace hppc
