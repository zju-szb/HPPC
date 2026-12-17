// Compute FPFH on the supplied point rows and retain each descriptor's original row ID.
#include <pcl/io/ply_io.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/features/fpfh_omp.h>
#include <omp.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Normals = pcl::PointCloud<pcl::Normal>;
constexpr double ZERO_FEATURE_NORM = 1e-12;
struct Options {
    std::string geometry, output;
    double scale = 0;
    int threads = 0;
};
Options arguments(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "fpfh_provider --geometry cloud.ply|pcd --length-scale POSITIVE --threads "
                         "POSITIVE --output NEW_DIR\n"
                      << "Normal radius 2L and FPFH radius 5L, where L is the length scale.\n";
            std::exit(0);
        }
        if (i + 1 >= argc)
            throw std::runtime_error("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--geometry")
            o.geometry = value;
        else if (key == "--output")
            o.output = value;
        else if (key == "--length-scale") {
            size_t used = 0;
            o.scale = std::stod(value, &used);
            if (used != value.size())
                throw std::runtime_error("Invalid length scale");
        } else if (key == "--threads") {
            size_t used = 0;
            o.threads = std::stoi(value, &used);
            if (used != value.size())
                throw std::runtime_error("Invalid threads");
        } else
            throw std::runtime_error("Unknown option: " + key);
    }
    if (o.geometry.empty() || o.output.empty() || !(o.scale > 0) || !std::isfinite(o.scale) ||
        o.threads <= 0)
        throw std::runtime_error("Required --geometry --output --length-scale>0 --threads>0");
    if (!std::isfinite(5 * o.scale))
        throw std::runtime_error("Feature radius overflow");
    return o;
}
template <class T> void binary(const fs::path &path, const std::vector<T> &values) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("Cannot open binary export: " + path.string());
    if (!values.empty())
        out.write(reinterpret_cast<const char *>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    out.close();
    if (!out)
        throw std::runtime_error("Cannot finish binary export: " + path.string());
}
int run(const Options &o) {
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const std::uint8_t *>(&endian) != 1)
        throw std::runtime_error("Binary protocol requires little-endian host");
    static_assert(sizeof(float) == 4, "Protocol requires float32");
    static_assert(sizeof(std::int64_t) == 8, "Protocol requires int64");
    const fs::path output = o.output;
    if (fs::exists(output))
        throw std::runtime_error("Output must not exist; refusing prior/partial output");
    if (!output.parent_path().empty())
        fs::create_directories(output.parent_path());
    if (!fs::create_directory(output))
        throw std::runtime_error("Cannot exclusively create output directory");
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    Cloud::Ptr original(new Cloud);
    std::string ext = fs::path(o.geometry).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    int loaded = -1;
    if (ext == ".ply")
        loaded = pcl::io::loadPLYFile(o.geometry, *original);
    else if (ext == ".pcd")
        loaded = pcl::io::loadPCDFile(o.geometry, *original);
    else
        throw std::runtime_error("Only PLY/PCD geometry is supported");
    if (loaded < 0)
        throw std::runtime_error("Cannot load geometry: " + o.geometry);
    if (original->size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("PCL point count exceeds int indexing");
    const auto n = original->size();
    const float vx = original->sensor_origin_[0], vy = original->sensor_origin_[1],
                vz = original->sensor_origin_[2];
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz))
        throw std::runtime_error("Nonfinite input sensor origin; no guessed viewpoint");
    std::vector<std::int64_t> finite_ids;
    Cloud::Ptr finite(new Cloud);
    finite->sensor_origin_ = original->sensor_origin_;
    finite->sensor_orientation_ = original->sensor_orientation_;
    for (std::size_t i = 0; i < n; ++i) {
        const auto &p = (*original)[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            continue;
        finite->push_back(p);
        finite_ids.push_back(static_cast<std::int64_t>(i));
    }
    finite->is_dense = true;
    // Estimate normals at every finite row using the sensor origin from the file.
    Normals::Ptr estimated(new Normals);
    if (!finite->empty()) {
        pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> normal(static_cast<unsigned>(o.threads));
        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
        normal.setInputCloud(finite);
        normal.setSearchSurface(finite);
        normal.setSearchMethod(tree);
        normal.setViewPoint(vx, vy, vz);
        normal.setRadiusSearch(2 * o.scale);
        normal.compute(*estimated);
        if (estimated->size() != finite->size())
            throw std::runtime_error("Normal rows do not match the finite XYZ input domain");
    }
    Cloud::Ptr surface(new Cloud);
    Normals::Ptr surface_normals(new Normals);
    surface->sensor_origin_ = original->sensor_origin_;
    surface->sensor_orientation_ = original->sensor_orientation_;
    std::vector<std::int64_t> normal_ids;
    for (std::size_t i = 0; i < estimated->size(); ++i) {
        auto normal = (*estimated)[i];
        const double x = normal.normal_x, y = normal.normal_y, z = normal.normal_z;
        const double norm2 = x * x + y * y + z * z;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(norm2) ||
            !(norm2 > 0))
            continue;
        const double inv = 1 / std::sqrt(norm2);
        normal.normal_x = static_cast<float>(x * inv);
        normal.normal_y = static_cast<float>(y * inv);
        normal.normal_z = static_cast<float>(z * inv);
        surface->push_back((*finite)[i]);
        surface_normals->push_back(normal);
        normal_ids.push_back(finite_ids[i]);
    }
    surface->is_dense = true;
    surface_normals->is_dense = true;
    // The valid-normal subset is both the query cloud and the FPFH search surface.
    pcl::PointCloud<pcl::FPFHSignature33> computed;
    if (!surface->empty()) {
        pcl::FPFHEstimationOMP<pcl::PointXYZ, pcl::Normal, pcl::FPFHSignature33> feature(
            static_cast<unsigned>(o.threads));
        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
        feature.setInputCloud(surface);
        feature.setSearchSurface(surface);
        feature.setInputNormals(surface_normals);
        feature.setSearchMethod(tree);
        feature.setRadiusSearch(5 * o.scale);
        feature.compute(computed);
        if (computed.size() != surface->size())
            throw std::runtime_error("FPFH rows do not match valid-normal query/surface domain");
    }
    std::vector<float> xyz, features;
    std::vector<std::int64_t> ids;
    for (std::size_t i = 0; i < computed.size(); ++i) {
        bool good = true;
        double norm2 = 0;
        for (float value : computed[i].histogram) {
            good = good && std::isfinite(value);
            norm2 += static_cast<double>(value) * value;
        }
        if (!good || !std::isfinite(norm2))
            continue;
        if (!(norm2 > ZERO_FEATURE_NORM * ZERO_FEATURE_NORM))
            continue;
        const auto &p = (*surface)[i];
        xyz.push_back(p.x);
        xyz.push_back(p.y);
        xyz.push_back(p.z);
        for (float value : computed[i].histogram)
            features.push_back(value);
        ids.push_back(normal_ids[i]);
    }
    binary(output / "xyz.f32.bin", xyz);
    binary(output / "feature.f32.bin", features);
    binary(output / "original_point_ids.i64.bin", ids);
    return 0;
}
int main(int argc, char **argv) {
    try {
        return run(arguments(argc, argv));
    } catch (const std::exception &error) {
        std::cerr << "fpfh_provider: " << error.what() << '\n';
        return 1;
    }
}
