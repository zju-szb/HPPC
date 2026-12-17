# GeoTransformer fine descriptors for HPPC

Use the [benchmark instructions](../README.md) for the MAC indoor files, solver and evaluation. Run these commands from the HPPC root. Here `raw/` contains `MAC_Indoor/`. Both indoor splits use the scene order in `prepare.py` and the directed pairs in each scene's `dataload.txt`. These experiments use 256-dimensional KPConvFPN descriptors. They skip the attention, Sinkhorn and pose estimation stages of GeoTransformer.

## 3DMatch

Extract [C-GenReg's 3DMatch feature archive](https://drive.google.com/file/d/1LseRxcJ6FMxulnMotVRwAPNKesUc7l0L/view?usp=drive_link) directly under `raw/`. See the [provider repository](https://github.com/yuvalH9/CGenReg) for the original distribution. Pass `--trust-pickle` only after establishing that the archive comes from a trusted source. The loader restricts NumPy globals and checks the array layout. Pickle files from unknown sources are unsafe.

```sh
python benchmark/prepare.py 3DMatch GeoTransformer --source raw --output prepared/match_geo --index 0 --trust-pickle
```

For example, MAC pair 0 uses `raw/geotransformer_feat_3dmatch/7__7-scenes-redkitchen@0@11.pkl`. The leading 7 identifies the provider's file. Matching uses the scene and the ordered fragment numbers 0 and 11. This mapping covers all 1,623 pairs. The converter reads the four original arrays without running the model again.

## 3DLoMatch

Use the pair-specific cache in `raw/GeoTransformer_3DLoMatch/0000.npz` through `1780.npz`. These files come from our extraction. They can also be generated with [extract_lomatch.py](extract_lomatch.py). The standalone converter reads the NPZ files with pickle disabled.

```sh
python benchmark/prepare.py 3DLoMatch GeoTransformer --source raw --output prepared/lo_geo --index 0
```

Omit `--index` to convert the full split. Use a fresh output directory for each invocation.

## Optional match indices

Both conversion commands normally compute nearest neighbors with SciPy. To reuse the benchmark's ordered row IDs, add `--use-indices` and place the corresponding file in `raw/indices/3DMatch_GeoTransformer.npz` or `raw/indices/3DLoMatch_GeoTransformer.npz`. Use this option only with the original ordered arrays. Point counts alone cannot detect a permutation. When re-extracting features, recompute matches without this option.

## Re-extracting the 3DLoMatch cache

This optional step needs a CUDA GPU. Use the test fragments in `ThreeDMatch.zip` from the [BUFFER-X download script](https://github.com/MIT-SPARK/BUFFER-X/blob/main/scripts/download_all_data.sh#L11-L14), a [GeoTransformer checkout](https://github.com/qinzheng93/GeoTransformer) and the [3DMatch checkpoint mirrored by CoFF](https://huggingface.co/zhaoyiww/CoFF_pretrained_weights/resolve/main/weights_baselines/geotransformer-3dmatch.pth.tar). The mirror supplied the weights for this experiment. Use a trusted checkout and model file. The script runs the checkout's Python code and loads only the `backbone.*` parameters into KPConvFPN with strict key checks.

The reference Linux environment used Python 3.10, PyTorch 1.13.1+cu117, NumPy 1.23.5, SciPy 1.10.1, Open3D 0.18.0, einops 0.7.0 and easydict 1.13. Install IPython for the upstream import and build `geotransformer.ext` in that environment. With a compatible CUDA toolkit and C++ compiler, the checkout provides this build command.

```sh
(cd GeoTransformer && python setup.py build_ext --inplace)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark/geo/extract_lomatch.py \
    --root raw --fragments raw/ThreeDMatch/test/3DMatch/fragments \
    --upstream GeoTransformer --checkpoint weights/geotransformer-3dmatch.pth.tar \
    --index 0
```

The reference build used PyTorch's `CppExtension` for the same six CPU source files in the upstream `setup.py`, dropping the unused `ATen/cuda/CUDAContext.h` include from a copy of `geotransformer/extensions/common/torch_helper.h`. Grid subsampling and radius search run on the CPU. The backbone runs on CUDA. For PyTorch versions without `weights_only`, a trusted checkpoint also requires `--trust-checkpoint`.

Omit `--index` to extract all 1,781 pairs into a fresh cache directory. The extractor refuses to overwrite files. The pair index controls sampling, so running a single pair uses the same seed as the full run.

1. Read each PLY in meters as float32, remove zero-length points and voxelize with Open3D at 0.015 m. Above 50,000 points, sample 50,000 without replacement. Restart `np.random.default_rng(index)` on each side.
2. Stack the two clouds in source-to-target order with all-one input features. Build four stages with initial voxel size 0.025 m and search radius 0.0625 m. Reuse neighbor limits `[96, 35, 36, 39]` from the original ordered 3DLoMatch calibration.
3. Run the backbone in evaluation mode with TF32 disabled. Split its first output and the level-1 coordinates at the actual level-1 reference length. Save all rows, preserving their order.

For a quick check, index 0 maps fragment 10 to 8 in `7-scenes-redkitchen`. The reference extraction produced 4,540 source rows and 5,509 target rows. Re-extracting this pair on the reference system reproduced all four float32 arrays exactly.

The same fragment can have different sampled points across pairs. A changed Open3D build, compiler, model or GPU environment can affect row order or floating-point results. Use the original pair-specific arrays for comparisons that depend on exactly the same input.

## Direction and initial matches

| HPPC role | Coordinates | Raw features |
|---|---|---|
| Source, first fragment | `ref_points_f` | `ref_feats_f` |
| Target, second fragment | `src_points_f` | `src_feats_f` |

The converter retains every original float32 row for HPPC's local search. To regenerate initial matches, it uses float64 copies and excludes descriptors with L2 norm at most `1e-12` from matching on each side. It divides the remaining descriptors by their L2 norm and finds one target per valid source using exact Euclidean search with SciPy's `cKDTree`. Sources keep their original order and targets may repeat.

The two nearest candidates are compared first. A relative tie within `1e-12` with a unit scale floor expands the search to at most 256 targets. Recomputed squared distance and original target row ID break ties within that returned set. Each correspondence stores source XYZ followed by target XYZ, rounded to the original nine significant digits before conversion to double precision.
