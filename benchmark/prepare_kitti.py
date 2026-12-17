"""Read the MAC KITTI correspondences and HPPC's aligned descriptor clouds."""

from pathlib import Path

import numpy as np


FRAMES = {"src": "000059", "tgt": "000078"}


def _pair(root: Path, row: dict):
    i = int(row["index"])
    desc = row["descriptor"].lower()
    if (row["dataset"] != "KITTI" or desc not in ("fpfh", "fcgf")
            or not 0 <= i < 555 or row["pair_id"] != f"KITTI/{i}"):
        raise ValueError(f"Unexpected KITTI pair: {row}")
    return i, desc, root / "MAC_KITTI" / f"correspondence_{desc}" / str(i)


def kitti_gt_path(root: Path, row: dict) -> Path:
    """MAC's source-to-target matrix. This path is for evaluation only."""
    _, desc, pair = _pair(root, row)
    return pair / f"{desc}@gtmat.txt"


def read_pcd(path: Path) -> np.ndarray:
    """Read the uncompressed little-endian XYZ layout of the MAC FPFH files."""
    header = {}
    with path.open("rb") as stream:
        for raw in stream:
            fields = raw.decode("ascii").split()
            if not fields or fields[0].startswith("#"):
                continue
            header[fields[0]] = fields[1:]
            if fields[0] == "DATA":
                break
        expected = {"FIELDS": ["x", "y", "z"], "SIZE": ["4"] * 3,
                    "TYPE": ["F"] * 3, "COUNT": ["1"] * 3, "DATA": ["binary"]}
        if any(header.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Expected MAC binary float32 XYZ PCD: {path}")
        xyz = np.frombuffer(stream.read(), dtype="<f4")
    return xyz.reshape(int(header["POINTS"][0]), 3)


def read_scan(raw: Path, side: str) -> np.ndarray:
    path = raw / "sequences" / "08" / "velodyne" / f"{FRAMES[side]}.bin"
    return np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3].copy()


def select_rows(xyz, ids, features, n, dimension):
    if (n != len(xyz) or ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 3
            or ids[0] < 0 or ids[-1] >= n or np.any(ids[1:] <= ids[:-1])
            or features.shape != (len(ids), dimension) or features.dtype != np.float32):
        raise ValueError("Incompatible KITTI descriptor supplement or point domain")
    return xyz[ids], features


def load_kitti(root: Path, row: dict):
    """Return source XYZ/features, target XYZ/features and six-column matches."""
    i, desc, pair = _pair(root, row)
    corr = np.loadtxt(pair / f"{desc}@corr.txt", ndmin=2)
    if corr.shape != (5000, 6):
        raise ValueError(f"Incorrect MAC correspondence shape for {desc} pair {i}")

    if desc == "fcgf" and i != 1:
        path = root / "SC2_KITTI" / "fcgf_test" / f"pair_{i}.npz"
        with np.load(path, allow_pickle=False) as data:
            return data["xyz0"], data["features0"], data["xyz1"], data["features1"], corr

    # The FPFH row IDs refer to MAC's PCD. FCGF 1 uses complete KITTI scans.
    path = root / "kitti" / desc / f"{i:04d}.npz"
    arrays = []
    with np.load(path, allow_pickle=False) as data:
        for side in ("src", "tgt"):
            xyz = (read_pcd(pair / f"{side}_kpts.pcd") if desc == "fpfh"
                   else read_scan(root / "KITTI_raw", side))
            arrays.extend(select_rows(xyz, data[f"{side}_ids"], data[f"{side}_feature"],
                                      int(data[f"{side}_count"]), int(row["dimension"])))
    return (*arrays, corr)
