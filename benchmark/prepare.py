"""Build one HPPC configuration from the providers' extracted files."""
import argparse
import csv
import io
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


COUNTS = {"3DMatch": 1623, "3DLoMatch": 1781, "KITTI": 555}
DIMENSIONS = {"FPFH": 33, "FCGF": 32, "GeoTransformer": 256}
SCENES = (
    "7-scenes-redkitchen",
    "sun3d-home_at-home_at_scan1_2013_jan_1",
    "sun3d-home_md-home_md_scan9_2012_sep_30",
    "sun3d-hotel_uc-scan3",
    "sun3d-hotel_umd-maryland_hotel1",
    "sun3d-hotel_umd-maryland_hotel3",
    "sun3d-mit_76_studyroom-76-1studyroom2",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika",
)


def scene_dir(root, dataset, scene):
    suffix = "_3dlomatch" if dataset == "3DLoMatch" else ""
    return root / "MAC_Indoor" / (scene + suffix)


def pair_rows(root, dataset, descriptor):
    """Use the published pair order. FCGF has its own list in the MAC release."""
    if dataset == "KITTI" and descriptor == "GeoTransformer":
        raise ValueError("KITTI supports FPFH and FCGF only")
    pairs = []
    if dataset == "KITTI":
        pairs = [("KITTI", str(i)) for i in range(COUNTS[dataset])]
    else:
        filename = "dataload_fcgf.txt" if descriptor == "FCGF" else "dataload.txt"
        for scene in SCENES:
            path = scene_dir(root, dataset, scene) / filename
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name = line.strip()
                if not name:
                    continue
                if not re.fullmatch(r"cloud_bin_[0-9]+\+cloud_bin_[0-9]+", name):
                    raise ValueError(f"Unexpected pair name in {path}: {name!r}")
                pairs.append((scene, name))
    if len(pairs) != COUNTS[dataset] or len(set(pairs)) != len(pairs):
        raise ValueError(f"Missing or repeated pairs for {dataset} {descriptor}")
    return [dict(dataset=dataset, descriptor=descriptor, index=i,
                 pair_id=f"{scene}/{name}", scene=scene, dimension=DIMENSIONS[descriptor],
                 length_scale=6 if dataset == "KITTI" else 1)
            for i, (scene, name) in enumerate(pairs)]


def mac_file(root, row, field):
    folder = scene_dir(root, row["dataset"], row["scene"])
    pair = row["pair_id"].split("/")[1]
    suffix = "_fcgf" if row["descriptor"] == "FCGF" else ""
    return folder / f"{pair}@{field}{suffix}.txt"


def load_indoor(root, row):
    desc = row["descriptor"]
    if row["dataset"] == "3DMatch" and desc == "FCGF":
        directory = root / "MAC_Indoor" / row["scene"]
    else:
        directory = root / "SC2_Indoor" / "3DMatch" / "fragments" / row["scene"]
    arrays = []
    for fragment in row["pair_id"].split("/")[1].split("+"):
        with np.load(directory / f"{fragment}_{desc.lower()}.npz", allow_pickle=False) as f:
            arrays.extend((f["xyz"], f["feature"]))
    matches = np.loadtxt(mac_file(root, row, "corr"), ndmin=2)
    return (*arrays, matches)


def load_pair(root, row, trust_pickle=False, use_indices=False):
    if row["dataset"] == "KITTI":
        if __package__:
            from .prepare_kitti import load_kitti
        else:
            from prepare_kitti import load_kitti
        return load_kitti(root, row)
    if row["descriptor"] == "GeoTransformer":
        if __package__:
            from .prepare_geo import load_geo
        else:
            from prepare_geo import load_geo
        return load_geo(root, row, trust_pickle=trust_pickle, use_indices=use_indices)
    return load_indoor(root, row)


def reference_path(root, row):
    if row["dataset"] == "KITTI":
        if __package__:
            from .prepare_kitti import kitti_gt_path
        else:
            from prepare_kitti import kitti_gt_path
        return kitti_gt_path(root, row)
    return mac_file(root, row, "GTmat")


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_references(root, dest, rows):
    refs = []
    for row in rows:
        path = reference_path(root, row)
        transform = np.loadtxt(path, ndmin=2)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f"Invalid reference matrix in {path}")
        ref = {"index": row["index"], "pair_id": row["pair_id"]}
        ref.update({f"T{i}{j}": transform[i, j] for i in range(4) for j in range(4)})
        refs.append(ref)
    name = rows[0]["dataset"] + "_" + rows[0]["descriptor"] + ".csv"
    with ZipFile(dest / "HPPC_ground_truth.zip", "x", ZIP_DEFLATED) as z:
        z.writestr(name, csv_bytes(refs))


def write_cloud(z, prefix, xyz, features, dimension):
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3
            or features.shape != (len(xyz), dimension)
            or not np.isfinite(xyz).all() or not np.isfinite(features).all()):
        raise ValueError(f"Invalid aligned coordinates or descriptors for {prefix}")
    for name, arr in (("xyz", xyz), ("descriptors", features)):
        with z.open(f"{prefix}/{name}.npy", "w") as out:
            np.lib.format.write_array(out, np.ascontiguousarray(arr), allow_pickle=False)


def write_shard(root, path, rows, trust_pickle, use_indices):
    """Only fixed indoor descriptors can share a cloud across different pairs."""
    saved = set()
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=1) as z:
        for row in rows:
            x, fx, y, fy, corr = load_pair(root, row, trust_pickle, use_indices)
            if corr.ndim != 2 or corr.shape[1] != 6 or not len(corr) or not np.isfinite(corr).all():
                raise ValueError("Invalid correspondences for " + row["pair_id"])
            idx = int(row["index"])
            row["archive"] = path.name
            shared = row["dataset"] != "KITTI" and row["descriptor"] != "GeoTransformer"
            names = row["pair_id"].split("/")[1].split("+") if shared else ("source", "target")
            folder = row["scene"] if shared else f"{idx:04d}"
            for side, name, xyz, features in (("source", names[0], x, fx), ("target", names[1], y, fy)):
                prefix = f"clouds/{folder}/{name}"
                row[side] = prefix
                if prefix not in saved:
                    write_cloud(z, prefix, xyz, features, int(row["dimension"]))
                    saved.add(prefix)
            row["match_count"] = len(corr)
            row["matches"] = f"correspondences/{idx:04d}.txt"
            # Keep all six input coordinates. Snapping to point rows can change the fit.
            with z.open(row["matches"], "w") as out:
                np.savetxt(out, corr, fmt="%.17g")
        z.writestr("pairs.csv", csv_bytes(rows))


def build(root, output, dataset, descriptor, index=None, with_ground_truth=False,
          trust_pickle=False, use_indices=False):
    if use_indices and descriptor != "GeoTransformer":
        raise ValueError("Only GeoTransformer supports saved correspondence indices")
    rows = pair_rows(root, dataset, descriptor)
    if index is not None:
        if not 0 <= index < len(rows):
            raise ValueError(f"Index must be between 0 and {len(rows) - 1}")
        rows = [rows[index]]
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    chunk = 128 if descriptor == "GeoTransformer" else (200 if dataset == "KITTI" else len(rows))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "prepared"
        dest.mkdir()
        for start in range(0, len(rows), chunk):
            section = rows[start:start + chunk]
            path = dest / f"HPPC_{dataset}_{descriptor}_{section[0]['index']:04d}.zip"
            write_shard(root, path, section, trust_pickle, use_indices)
            print(f"{path.name}: {len(section)} pairs", flush=True)
        (dest / "pairs.csv").write_bytes(csv_bytes(rows))
        if with_ground_truth:
            write_references(root, dest, rows)
        dest.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COUNTS)
    parser.add_argument("descriptor", choices=DIMENSIONS)
    parser.add_argument("--source", type=Path, required=True, help="Extracted provider folders")
    parser.add_argument("--output", type=Path, required=True, help="New folder for one configuration")
    parser.add_argument("--index", type=int, help="Build only this zero-based pair")
    parser.add_argument("--with-ground-truth", action="store_true", help="Export separate evaluation data")
    parser.add_argument("--trust-pickle", action="store_true",
                        help="Allow reading trusted C-GenReg pickle files for 3DMatch GeoTransformer")
    parser.add_argument("--use-indices", action="store_true",
                        help="Use saved GeoTransformer match indices for the original ordered features")
    args = parser.parse_args()
    build(args.source, args.output, args.dataset, args.descriptor, args.index,
          args.with_ground_truth, args.trust_pickle, args.use_indices)


if __name__ == "__main__":
    main()
