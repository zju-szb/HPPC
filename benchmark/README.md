# Running the HPPC benchmarks

This directory contains a data converter and an evaluation driver for the [C++ registration solver](../README.md). The data release is organized as **one record with 28 files**. It contains the actual sampled coordinates, per-point descriptors, ordered matches, pair lists and reference transformations. The scripts access local files only.

## Files to use

| Dataset | Pairs per descriptor | FPFH | FCGF | GeoTransformer |
|---|---:|---|---|---|
| 3DLoMatch | 1,781 | Indoor FPFH | Indoor FCGF | 3DLoMatch shards 01–10 |
| 3DMatch | 1,623 | Indoor FPFH | Indoor FCGF | 3DMatch shards 01–10 |
| KITTI | 555 | KITTI FPFH shards 01–02 | KITTI FCGF shards 01–02 | — |

Keep the following ZIPs together in a data directory. The examples use `data/` under the project root. You can replace that path with an absolute path anywhere on your machine.

1. **HPPC_reproduction_kit.zip** contains the source snapshot, this guide and the manifests. If you already have the code, the scripts can read the pair list directly from this ZIP. Otherwise extract the kit, enter its `HPPC` directory and follow the build instructions there. In this case the pair list is available next to the scripts.
2. **26 input ZIPs** cover all eight settings. Each shard is independent. For one example, only its input ZIP is needed. For one complete setting, use all shards in its table cell. The indoor FPFH and FCGF files each cover both indoor datasets. See `input_archives.csv` in the kit for inclusive index ranges.
3. **HPPC_ground_truth.zip** is needed only by the evaluation command. Leave it and the input ZIPs compressed.

No raw scan sequences, pretrained networks or cached predictions from other repositories are required. The acquisition and preprocessing notes in the kit are included for attribution.

## Quick start

Build the executable from the repository root first. Use Python 3.9+ with NumPy for these scripts. The C++ library and CLI do not need Python.

```sh
python -m pip install -r benchmark/requirements.txt
python benchmark/benchmark.py run 3DLoMatch FPFH out/pair717.csv --index 717 --solver build/hppc_register --inputs data
python benchmark/benchmark.py evaluate 3DLoMatch FPFH out/pair717.csv --index 717 --ground-truth data/HPPC_ground_truth.zip
```

The example uses `HPPC_Indoor_FPFH_01.zip` and maps fragment 45 to fragment 9 in Home 1. On Windows use the actual executable path, such as `build/hppc_register.exe` or `build/Release/hppc_register.exe`.

To run an entire setting, omit `--index` from both commands. The following example uses `HPPC_KITTI_FCGF_01.zip` and `HPPC_KITTI_FCGF_02.zip`.

```sh
python benchmark/benchmark.py run KITTI FCGF out/kitti_fcgf.csv --solver build/hppc_register --inputs data
python benchmark/benchmark.py evaluate KITTI FCGF out/kitti_fcgf.csv --ground-truth data/HPPC_ground_truth.zip
```

Use a new filename for each run. The driver refuses to overwrite existing predictions. By default, it uses one worker per pair. Use `--threads N` to change this. Add `--manifest path/to/pairs.csv` if you store the extracted index separately. The driver invokes the solver once per pair and removes temporary text files after the run. Its wall time includes conversion, disk access and process startup, so it cannot reproduce solver-only timings.

## Inputs and outputs

Each input ZIP contains a local `pairs.csv`, a `clouds.csv` inventory, and every input needed for its listed pairs. The key is (dataset, descriptor, zero-based index). The `source` and `target` columns refer to folders inside that archive, each holding row-aligned `xyz.npy` and `descriptors.npy`. Feature dimensions are 33 for FPFH, 32 for FCGF and 256 for GeoTransformer backbone descriptors. The `matches` column points to a six-coordinate text file. Preserve the original direction, coordinate precision, row order and repeated endpoints. The solver needs all sampled points for local search.

The standalone converter reads a single ZIP and writes the three text files accepted by the CLI.

```sh
python benchmark/export_pair.py data/HPPC_Indoor_FPFH_01.zip 3DLoMatch FPFH 717 out/example
```

The driver passes `--outdoor` for KITTI without modifying coordinates in meters. The output CSV contains the final pose for each pair. Fields T00 through T23 are the first three rows of the source-to-target transformation, in row order. The last row is [0, 0, 0, 1]. Unavailable poses count as failures. Malformed inputs stop the run.

The evaluator verifies the dataset, descriptor, index and directed pair identifier. A registration succeeds when both errors are within threshold. The indoor thresholds are 15 degrees and 0.30 m, and the KITTI thresholds are 5 degrees and 0.60 m. Registration recall uses all pairs as the denominator. Mean rotation and translation errors are reported in degrees and centimeters over successful pairs.
