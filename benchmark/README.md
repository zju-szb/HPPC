# Preparing and running the HPPC benchmarks

Run commands from the [HPPC repository root](../README.md). Choose one configuration and download only the sources listed for it. The preparation script reads extracted files on your computer. The upstream authors host the original data. Please follow their terms and cite the resources you use.

## What to download

| Dataset | Descriptor | Test pairs | Required sources | Local preparation |
|---|---|---:|---|---|
| 3DMatch | FPFH | 1,623 | MAC indoor, SC²-PCR indoor | Assemble features and fixed matches |
| 3DMatch | FCGF | 1,623 | MAC indoor | Assemble the MAC features and fixed matches |
| 3DLoMatch | FPFH | 1,781 | MAC indoor, SC²-PCR indoor | Apply the low-overlap pair list |
| 3DLoMatch | FCGF | 1,781 | MAC indoor, SC²-PCR indoor | Apply the FCGF low-overlap pair list |
| 3DMatch | GeoTransformer | 1,623 | MAC indoor, C-GenReg | Match the supplied features |
| 3DLoMatch | GeoTransformer | 1,781 | MAC indoor and either the feature supplement or BUFFER-X fragments and the GeoTransformer model | Reuse or extract pair-specific features, then match them |
| KITTI | FPFH | 555 | MAC KITTI | Compute FPFH on MAC keypoints or load the feature supplement |
| KITTI | FCGF | 555 | MAC KITTI, SC²-PCR KITTI, two KITTI scans | Use SC²-PCR for 554 pairs and reconstruct the remaining pair |

### Hugging Face supplements

Download the optional files from [zju-shi/HPPC on Hugging Face](https://huggingface.co/datasets/zju-shi/HPPC/tree/main). The 13 independent ZIP files total 17.08 GB. Select only the files you need or generate the inputs locally using the instructions below. The four indoor FPFH and FCGF configurations require no supplements.

| Archive | When to use it | Directory after extraction |
|---|---|---|
| [HPPC_GeoTransformer_match_indices.zip](https://huggingface.co/datasets/zju-shi/HPPC/resolve/main/HPPC_GeoTransformer_match_indices.zip) | Reuse match indices for the original 3DMatch and 3DLoMatch feature arrays with `--use-indices` | `raw/indices/` |
| [HPPC_KITTI_FPFH_supplement.zip](https://huggingface.co/datasets/zju-shi/HPPC/resolve/main/HPPC_KITTI_FPFH_supplement.zip) | Reuse descriptors for all 555 pairs. Supply MAC keypoints. | `raw/kitti/fpfh/` |
| [HPPC_KITTI_FCGF_supplement.zip](https://huggingface.co/datasets/zju-shi/HPPC/resolve/main/HPPC_KITTI_FCGF_supplement.zip) | Reuse descriptors for pair 1 only. Supply sequence 08 frames 59 and 78. | `raw/kitti/fcgf/` |
| [HPPC_3DLoMatch_GeoTransformer_features_01.zip through _10.zip](https://huggingface.co/datasets/zju-shi/HPPC/tree/main) | Use the sampled coordinates and fine descriptors for 3DLoMatch. Obtain 3DMatch descriptors separately from C-GenReg. | `raw/GeoTransformer_3DLoMatch/` |

Extract each ZIP directly into the same `raw/` folder. Keep the directories inside the archives. For the full 3DLoMatch GeoTransformer split, extract all ten parts. For a single pair, look up its zero-based index in [FILES.csv](https://huggingface.co/datasets/zju-shi/HPPC/blob/main/FILES.csv). Both ends of each range are inclusive. For example, pair 717 is in [part 04](https://huggingface.co/datasets/zju-shi/HPPC/resolve/main/HPPC_3DLoMatch_GeoTransformer_features_04.zip) and extracts to `raw/GeoTransformer_3DLoMatch/0717.npz`.

### Source directories

Extract or link the required folders under `raw/` using the layout below. The part preceding the first slash in each path is the local directory name. Preserve the source filenames and the row order within each file.

| Provider | Download | Example path under `raw/` |
|---|---|---|
| [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques) | [Baidu Netdisk](https://pan.baidu.com/s/1fmBRIayvxb8rGxv0fvCejw?pwd=1234), access code `1234`, `Processed_3dmatch_3dlomatch.zip` | `MAC_Indoor/7-scenes-redkitchen/dataload.txt` and `MAC_Indoor/7-scenes-redkitchen_3dlomatch/dataload_fcgf.txt` |
| [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques) | [Baidu Netdisk](https://pan.baidu.com/s/1fmBRIayvxb8rGxv0fvCejw?pwd=1234), `Processed_KITTI.zip` | `MAC_KITTI/correspondence_fpfh/0/src_kpts.pcd` |
| [SC²-PCR](https://github.com/ZhiChen902/SC2-PCR) | [Indoor descriptors](https://drive.google.com/file/d/1kRwuTHlNPr9siENcEMddCO23Oaq0cz-X/view?usp=sharing) | `SC2_Indoor/3DMatch/fragments/7-scenes-redkitchen/cloud_bin_0_fpfh.npz` |
| [SC²-PCR](https://github.com/ZhiChen902/SC2-PCR) | [KITTI descriptors](https://drive.google.com/drive/folders/1sxkHYjWHhSUE3IcvmZ2p1ziw1LqJqqfc?usp=sharing) | `SC2_KITTI/fcgf_test/pair_0.npz` |
| [C-GenReg](https://github.com/yuvalH9/CGenReg) | [3DMatch GeoTransformer test cache](https://drive.google.com/file/d/1LseRxcJ6FMxulnMotVRwAPNKesUc7l0L/view?usp=drive_link) | `geotransformer_feat_3dmatch/7__7-scenes-redkitchen@0@11.pkl` |
| [BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X) | [ThreeDMatch.zip in the download script](https://github.com/MIT-SPARK/BUFFER-X/blob/main/scripts/download_all_data.sh#L11-L14) | `ThreeDMatch/test/3DMatch/fragments/` |
| [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) | Velodyne, sequence 08, frames 59 and 78 for FCGF index 1 | `KITTI_raw/sequences/08/velodyne/000059.bin` and `000078.bin` in the same folder |

The indoor benchmarks use [3DMatch](https://3dmatch.cs.princeton.edu/) and the [3DLoMatch split](https://github.com/prs-eth/OverlapPredator). Use all eight scene lists from MAC even for a single indoor pair. Their concatenation determines the benchmark indices. FCGF uses `dataload_fcgf.txt` and the other descriptors use `dataload.txt`. The same index can identify different pairs across descriptors.

## Quick start with 3DLoMatch and FPFH

Build the solver using the [build instructions](../README.md#build-and-test). Prepare the MAC and SC²-PCR indoor folders. Install Python 3.9+ and the basic requirements. The following example prepares only pair 717, which maps fragment 45 to fragment 9 in Home 1.

```sh
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare.py 3DLoMatch FPFH --source raw --output prepared/example --index 717 --with-ground-truth
python benchmark/benchmark.py run 3DLoMatch FPFH out/pair717.csv --index 717 --solver build/hppc_register --inputs prepared/example
python benchmark/benchmark.py evaluate 3DLoMatch FPFH out/pair717.csv --index 717 --ground-truth prepared/example/HPPC_ground_truth.zip
```

Use the executable path for your platform, for example `build/Release/hppc_register.exe` on Windows. Use a new preparation directory and a new predictions file for each run. The reference matrices are only exported with `--with-ground-truth`. The solver reads the input archives independently.

## Complete configuration

Omit `--index` from all three commands to process a complete test set. The following configuration uses only MAC indoor files.

```sh
python benchmark/prepare.py 3DMatch FCGF --source raw --output prepared/match-fcgf --with-ground-truth
python benchmark/benchmark.py run 3DMatch FCGF out/match-fcgf.csv --inputs prepared/match-fcgf --solver build/hppc_register
python benchmark/benchmark.py evaluate 3DMatch FCGF out/match-fcgf.csv --ground-truth prepared/match-fcgf/HPPC_ground_truth.zip
```

### GeoTransformer and KITTI

- [GeoTransformer feature preparation](geo/README.md) describes the 3DMatch cache and the extraction of 3DLoMatch features. Install SciPy for nearest-neighbor search with `python -m pip install "scipy>=1.6"`. For 3DMatch, use `--trust-pickle` only with the verified original C-GenReg files. Treat pickle files as executable content. No pickle option is needed for 3DLoMatch.
- [KITTI feature preparation](kitti/README.md) describes how to generate or reuse descriptor rows. The KITTI FCGF supplement for index 1 requires the two original Velodyne scans. Other FCGF indices only require MAC and SC²-PCR.

After preparing the respective sources, use any of the following commands.

```sh
python benchmark/prepare.py 3DMatch GeoTransformer --source raw --output prepared/match-geo --trust-pickle --with-ground-truth
python benchmark/prepare.py 3DLoMatch GeoTransformer --source raw --output prepared/low-geo --with-ground-truth
python benchmark/prepare.py KITTI FPFH --source raw --output prepared/kitti-fpfh --with-ground-truth
python benchmark/prepare.py KITTI FCGF --source raw --output prepared/kitti-fcgf --with-ground-truth
```

For the original ordered GeoTransformer arrays, optional match indices can replace the nearest-neighbor search. Put `3DMatch_GeoTransformer.npz` or `3DLoMatch_GeoTransformer.npz` in `raw/indices/` and append `--use-indices` to the corresponding preparation command. These files contain row indices and counts. They require the original point and feature ordering. For newly extracted features, recompute matches unless the original ordering and features are known to be identical. The default path computes matches without any supplemental index file.

## File format and evaluation

The preparation directory contains a manifest named `pairs.csv`, one or more input archives and, if requested, a separate `HPPC_ground_truth.zip`. Each archive has a local manifest for its pairs. For a single example you can export the three text files consumed by the C++ CLI.

```sh
python benchmark/export_pair.py prepared/example/HPPC_3DLoMatch_FPFH_0717.zip 3DLoMatch FPFH 717 out/example
```

Coordinates are in meters. Preserve the aligned rows of `xyz.npy` and `descriptors.npy`, and all six coordinates of each match, including repeated endpoints. The runner selects `--outdoor` for KITTI. It defaults to one worker per pair. Set `--threads N` to change this. Process startup and file conversion are outside the solver timings reported in the paper.

The output contains the first three rows of the source-to-target transformation. A registration succeeds when both errors are within the thresholds of 15° and 0.30 m indoors or 5° and 0.60 m on KITTI. Failed estimates count toward the denominator of recall. Mean rotation and translation errors are reported over successful pairs in degrees and centimeters. Use `--index` when evaluating a single pair. The evaluator rejects incomplete test sets in full-run mode.

Existing HPPC input archives remain usable with the matching manifest. Pass `--manifest path/to/pairs.csv` if it is stored separately.
