"""Convert a directed pair from an HPPC archive into C++ solver input files."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_entry(archive, dataset, descriptor, index):
    with archive.open("pairs.csv") as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        selected = [
            row for row in rows
            if (row["dataset"], row["descriptor"], int(row["index"])) ==
               (dataset, descriptor, index)
        ]
    if len(selected) != 1:
        raise ValueError("Expected one matching record. Check the archive against pairs.csv.")
    return selected[0]


def write_inputs(archive, row, output):
    """Write aligned coordinates, descriptors and ordered correspondences, in meters."""
    for side in ("source", "target"):
        prefix = row[side] + "/"
        xyz = np.load(io.BytesIO(archive.read(prefix + "xyz.npy")), allow_pickle=False)
        features = np.load(io.BytesIO(archive.read(prefix + "descriptors.npy")), allow_pickle=False)
        if xyz.shape != (len(xyz), 3) or features.shape != (len(xyz), int(row["dimension"])):
            raise ValueError("Coordinate/descriptor mismatch for " + row["pair_id"])
        if not (np.isfinite(xyz).all() and np.isfinite(features).all()):
            raise ValueError("Nonfinite coordinates or descriptors")
        np.savetxt(output / (side + ".txt"), np.column_stack((xyz, features)), fmt="%.17g")
    matches = archive.read(row["matches"])
    n = matches.count(b"\n") + int(not matches.endswith(b"\n"))
    if n != int(row["match_count"]):
        raise ValueError("Unexpected correspondence count for " + row["pair_id"])
    (output / "matches.txt").write_bytes(matches)


def export_pair(zip_path, dataset, descriptor, index, output):
    output = Path(output)
    if any((output / name).exists() for name in ("source.txt", "target.txt", "matches.txt")):
        raise FileExistsError("Choose a new output directory to preserve existing inputs")
    with ZipFile(zip_path) as z:
        row = read_entry(z, dataset, descriptor, index)
        output.mkdir(exist_ok=True, parents=True)
        write_inputs(z, row, output)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="One HPPC input ZIP from the archive column")
    p.add_argument("dataset", choices=["3DLoMatch", "3DMatch", "KITTI"])
    p.add_argument("descriptor", choices=["FPFH", "FCGF", "GeoTransformer"])
    p.add_argument("index", type=int, help="Zero-based index within this configuration")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    metadata = export_pair(args.archive, args.dataset, args.descriptor, args.index, args.output)
    print(args.dataset, args.descriptor, args.index, metadata["pair_id"])
    marker = " --outdoor" if args.dataset == "KITTI" else ""
    print("From the output directory, use the following command with the C++ executable on PATH")
    print("hppc_register source.txt target.txt matches.txt" + marker)
