# Preparing the KITTI descriptor clouds

HPPC uses all 555 MAC test pairs in the published direction. Both descriptors use the 5,000 ordered XYZ matches per pair and the corresponding evaluation matrix from [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques). Keep the coordinates in meters. Feature preparation never reads the matrix or the inlier labels.

Use the following paths under your source folder, shown here as `raw/`. Run all commands from the HPPC repository root.

| Input | Relative path | Purpose |
|---|---|---|
| MAC KITTI | `MAC_KITTI/correspondence_fpfh/{i}/` | `src_kpts.pcd`, `tgt_kpts.pcd`, `fpfh@corr.txt`, `fpfh@gtmat.txt` |
| MAC KITTI | `MAC_KITTI/correspondence_fcgf/{i}/` | `fcgf@corr.txt`, `fcgf@gtmat.txt` |
| [SC²-PCR KITTI](https://github.com/ZhiChen902/SC2-PCR#kitti-odometry) [FCGF files](https://drive.google.com/drive/folders/1sxkHYjWHhSUE3IcvmZ2p1ziw1LqJqqfc) | `SC2_KITTI/fcgf_test/pair_{i}.npz` | Indices 0 and 2–554, keys `xyz0`, `features0`, `xyz1`, `features1` |
| [KITTI odometry Velodyne](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) | `KITTI_raw/sequences/08/velodyne/000059.bin`, `000078.bin` | Full source and target scans for FCGF index 1 |

Here `{i}` means an unpadded zero-based integer. The SC²-PCR copy used for the experiments has duplicated coordinates for entries 0 and 1. MAC index 1 maps to sequence 08, frames 59 → 78, established by matching the MAC keypoints to the scans. HPPC uses newly extracted features for that pair. It keeps the other 554 FCGF clouds as supplied. The FPFH clouds use the MAC keypoint coordinates with the extraction below, as the SC²-PCR FPFH sampling differs. The two extraction paths reproduce HPPC's feature preparation. Their outputs are distinct from the unavailable original descriptor arrays.

## Reuse a local supplement

If you have a local cache, extract `HPPC_KITTI_FPFH_supplement.zip` or `HPPC_KITTI_FCGF_supplement.zip` directly into `raw/`. Each ZIP already contains the `kitti/` prefix. Otherwise generate just the entries you need using the sections below. For SC²-PCR FCGF pairs other than 1 the loader needs no supplement.

| File | Geometry used with the stored row indices |
|---|---|
| `kitti/fpfh/0000.npz` through `0554.npz` | Original binary XYZ rows in each corresponding MAC FPFH PCD |
| `kitti/fcgf/0001.npz` | Original KITTI Velodyne rows, before voxelization |

Each compressed NPZ contains `src_ids`, `src_count`, `src_feature` and the corresponding `tgt_*` keys. IDs are strictly increasing, zero-based original row numbers. The counts refer to the complete input clouds. Features are stored in float32 with the original row order. The supplement contains no coordinates, matches, ground truth, weights or SC²-PCR features. Keep the original point ordering in the source files.

## Generate FPFH

Build the standalone C++17 extractor with CMake 3.23+, PCL 1.12.1 and OpenMP. The experiment used MSVC 2019 x64 in Release mode. Set `PCL_DIR` to the folder containing `PCLConfig.cmake` if CMake cannot find PCL. On Windows put PCL and its dependency DLLs on `PATH` and use the actual executable, typically `build-kitti/Release/fpfh_provider.exe`.

```sh
cmake -S benchmark/kitti -B build-kitti -DCMAKE_BUILD_TYPE=Release
cmake --build build-kitti --config Release --parallel 2
python benchmark/kitti/build.py raw FPFH --provider build-kitti/fpfh_provider
```

Add `--index 0` to build only pair 0. The script refuses to overwrite existing pairs. For a full run use an empty `raw/kitti/fpfh/` directory.

The supplied extractor uses two threads. It estimates normals with a 0.6 m radius on all finite PCD points using the sensor origin as viewpoint. It removes invalid normals, renormalizes the rest and computes 33-bin FPFH over that same retained surface with a 1.5 m radius. Both searches use pure radii without a neighbor cap or voxel resampling. It retains finite features with L2 norm above 1e-12, storing the raw histograms. The extractor's 0.3 m spatial scale is separate from the registration solver's outdoor setting.

## Generate FCGF for index 1

Use the [FCGF repository](https://github.com/chrischoy/FCGF) containing `wcn/convert_me_to_wcn.py` and the author's [KITTI 0.3 m, 32-channel checkpoint](https://huggingface.co/chrischoy/FCGF/resolve/main/KITTI-v0.3-ResUNetBN2C-conv1-5-nout32.pth). Pass only a trusted checkpoint because PyTorch reads the legacy Python objects in this file. The reference environment used Python 3.10 on Linux x86-64, an NVIDIA RTX 3060, PyTorch 2.5.1 with CUDA 12.4 and WarpConvNet 1.8.2. The example below assumes a fresh Python environment, the FCGF repository in `../FCGF` and the downloaded weights in `models/`.

Use `--trust-checkpoint` only after establishing that you trust the file. The legacy loader uses `weights_only=False`, which can execute code. Reading the cached NPZ files requires no such permission.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r benchmark/kitti/requirements-fcgf.txt
python -m pip install "torch-scatter==2.1.2+pt25cu124" -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
python -m pip install "https://github.com/NVlabs/WarpConvNet/releases/download/v1.8.2/warpconvnet-1.8.2%2Btorch2.5cu124-cp310-cp310-linux_x86_64.whl"
python benchmark/kitti/build.py raw FCGF --fcgf-source ../FCGF --checkpoint models/KITTI-v0.3-ResUNetBN2C-conv1-5-nout32.pth --trust-checkpoint
```

Extraction takes the first scan point per 0.3 m voxel after float32 division and floor, with one occupancy channel. The FCGF conversion uses reverse kernel order and the ResUNetBN2C model with a 5-wide first kernel and 32 normalized outputs. It runs FP32 explicit GEMM with TF32 and FP16 accumulation disabled. The script joins the sparse output by integer voxel coordinates and restores the original point order. The two input counts are 122,009 and 121,428, with 30,443 and 28,596 retained points respectively. Results can depend on the numeric backend.

## Prepare solver inputs

For a single example with its evaluation reference, run

```sh
python benchmark/prepare.py KITTI FCGF --source raw --output data/kitti-fcgf --index 1 --with-ground-truth
```

Choose `FPFH` for the other descriptor or omit `--index` for the full 555 pairs. See the [benchmark guide](../README.md) for the solver and evaluation steps.

## Repack existing extraction output

An existing extraction can be converted instead of rerunning the extractor. Use `--cached DIR` in place of the provider or model arguments. This expects `DIR/0000/src/features.npz`, `DIR/0000/tgt/features.npz`, etc. for FPFH or `DIR/08_000059_fcgf.npz` and `DIR/08_000078_fcgf.npz` for FCGF. Each input must contain `xyz`, `feature` and `original_point_ids`. The packer checks the selected input coordinates against the supplied XYZ rows before dropping XYZ. Use `--mac DIR` or `--raw DIR` to point at existing upstream directories during this step.
