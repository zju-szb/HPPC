# HPPC

**Low-Overlap Point Cloud Registration via Pruning and Pairwise Comparison of Pose Hypotheses**

[Benchmark guide](benchmark/README.md) · [Benchmark data on Hugging Face](https://huggingface.co/datasets/zju-shi/HPPC)

Hypothesis Pruning and Pairwise Comparison (HPPC) estimates a rigid transformation from a source scan to a target scan. Given point coordinates, local descriptors and initial correspondences, it retains distinct alignments using spatial support in both scans and near-duplicate suppression. Each pair of poses determines which local matches can be compared. HPPC ranks the poses on a comparison graph and refines the selected alignment.

The repository provides a C++17 library, a command-line tool and synthetic examples. Registration runs on the CPU. Feature extraction and initial correspondence generation take place upstream.

## Build and test

Requirements are CMake 3.16 or newer, a C++17 compiler with thread support, and Eigen. The reference build uses Eigen 3.4.0. The C++ KD-tree sources are included. No Python, PCL or CUDA installation is needed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
cd build
ctest -C Release --output-on-failure
cd ..
```

If Eigen is outside the default search paths, add `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` to the first command. This directory must contain `Eigen/Core`. For Visual Studio or another multi-configuration generator, use the executable in `build/Release`.

## Try the example

The [example](tests/data) contains 24 points in each scan and 24 initial matches, including six outliers. Run either command from the repository root. The first reads zero-based point indices. The second uses the same matches as coordinate pairs.

```sh
./build/hppc_register tests/data/source.txt tests/data/target.txt tests/data/matches.txt --indices
./build/hppc_register tests/data/source.txt tests/data/target.txt tests/data/pairs.txt --threads 2
```

Both commands should recover a 90-degree rotation about the z-axis followed by a translation of (1, −0.5, 0.2) meters. Values close to zero may differ by roundoff.

```text
0 -1  0  1
1  0  0 -0.5
0  0  1  0.2
0  0  0  1
```

## Register a pair of scans

```text
hppc_register source.txt target.txt matches.txt [--indices] [--outdoor] [--threads N]
```

Use one whitespace-separated record per line. Blank lines and lines beginning with `#` are ignored. Coordinates are in meters.

| Input | Columns per row |
| --- | --- |
| Source and target | `x y z d1 ... dD`, one point followed by its descriptor |
| Matches, default | `source_x source_y source_z target_x target_y target_z` |
| Matches, with `--indices` | `source_index target_index`, zero-based indices into the two point arrays |

Both scans must use the same descriptor family. HPPC infers it from the number of components, using 33 for FPFH, 32 for FCGF and 256 for GeoTransformer backbone features.

- The default settings are for indoor scans. Use `--outdoor` for the KITTI configuration. The solver scales distance parameters by six internally. Keep input coordinates in meters.
- `--threads N` selects the number of workers for a single scan pair. The default is one.
- `--help` prints the usage summary.

A successful run writes the 4 × 4 source-to-target transformation to standard output, one row per line. It acts on column vectors as `p_target = R p_source + t`. Diagnostic messages go to standard error.

| Exit code | Meaning |
| --- | --- |
| 0 | Estimated pose |
| 1 | Invalid input or processing error |
| 2 | No pose could be estimated |

## C++ interface

Add the project as a subdirectory and link the library to an existing CMake target.

```cmake
add_subdirectory(HPPC)
target_link_libraries(my_application PRIVATE HPPC::hppc)
```

The standalone build includes the CLI and tests by default. The subdirectory build exposes the library only unless you enable `HPPC_BUILD_CLI`.

Include [hppc/registration.hpp](include/hppc/registration.hpp). A `CloudView` borrows two contiguous, row-major arrays of doubles, one of shape N × 3 and one of shape N × D. Correspondences are an M × 6 array of coordinate pairs. Keep the arrays alive until the call returns.

```cpp
hppc::CloudView source{source_xyz, source_features, source_count};
hppc::CloudView target{target_xyz, target_features, target_count};
const auto result = hppc::register_clouds(
    source, target, dimension, matches, match_count, length_scale, threads);
```

Use `length_scale = 1.0` indoors or `6.0` for KITTI. Check `result.selected_index >= 0` before reading either pose. The arrays `initial_pose` and `final_pose` contain row-major transformations before and after refinement. Both use the original coordinate units.

## Reproducing a registration

- Preserve scan direction, point order, descriptor row order and correspondence order, including repeated endpoints. Order affects spatial sampling and hypothesis generation.
- Use the original coordinate-pair input when match endpoints have different precision from scan coordinates. When writing doubles to text, use 17 significant digits.
- The benchmark inputs use FPFH histograms, unit-length FCGF descriptors and 256-dimensional GeoTransformer backbone features. The input loader does not renormalize the features.
- Indoor pruning retains up to 64 hypotheses with a separation threshold of 0.14 m. Up to 24 are preselected, with the reference hypothesis added if absent. Comparisons use at most 128 queries per scan and a local search radius of 0.16 m.

## Benchmark data and evaluation

The [benchmark guide](benchmark/README.md) lists the original downloads for all eight configurations on 3DLoMatch, 3DMatch and KITTI. Prepare a single pair or an entire configuration locally. The scripts preserve the published pair directions and descriptor-specific ordering. Reference poses are used only for evaluation.

The [Hugging Face supplements](https://huggingface.co/datasets/zju-shi/HPPC/tree/main) provide precomputed features and match indices. [Choose the files for your configuration](benchmark/README.md#hugging-face-supplements). All four indoor FPFH and FCGF configurations use the original providers' files directly.

The conversion and evaluation scripts use Python 3.9+ and NumPy. The guide describes additional dependencies for generating features and matching GeoTransformer descriptors.

## Source layout

| Component | Location |
| --- | --- |
| Public interface and registration pipeline | [Header](include/hppc/registration.hpp), [implementation](src/registration.cpp) |
| Triplet fitting, pruning and preselection | [triangles.cpp](src/triangles.cpp), [preselection.cpp](src/preselection.cpp) |
| Spatial and descriptor support | [surface_support.cpp](src/surface_support.cpp), [descriptor_support.cpp](src/descriptor_support.cpp) |
| Pairwise verification and global ranking | [local_matching.cpp](src/local_matching.cpp), [ranking.cpp](src/ranking.cpp) |
| Surface refinement | [refinement.cpp](src/refinement.cpp) |
| CLI and tests | [app/main.cpp](app/main.cpp), [tests](tests) |
| Input conversion and evaluation | [benchmark](benchmark) |

See [third-party notices](THIRD_PARTY_NOTICES.md) for dependency attribution and licensing.
