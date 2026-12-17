"""Build HPPC's directed fine-level GeoTransformer inputs from upstream caches."""

import io
import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np


KEYS = ("ref_points_f", "ref_feats_f", "src_points_f", "src_feats_f")
LOMATCH_CACHE = "GeoTransformer_3DLoMatch"


def fragments(row):
    """HPPC source and target are stored as ref and src, respectively."""
    match = re.fullmatch(r"([A-Za-z0-9_-]+)/cloud_bin_(\d+)\+cloud_bin_(\d+)", row["pair_id"])
    if match is None or match[1] != row["scene"]:
        raise ValueError(f"Invalid indoor pair {row['pair_id']}")
    return match.groups()


@lru_cache(maxsize=4)
def _match_index(folder):
    # The integer prefix belongs to C-GenReg. HPPC uses MAC's pair order.
    files = {}
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for path in folder.glob("*.pkl"):
        name = re.fullmatch(r"\d+__([A-Za-z0-9_-]+)@(\d+)@(\d+)\.pkl", path.name)
        if name is None:
            continue
        key = name.groups()
        if key in files:
            raise ValueError(f"Ambiguous C-GenReg pair {key} in {folder}")
        files[key] = path
    return files


class _FloatArray:
    """Consume the original archive's NumPy array state without calling _reconstruct."""

    def __init__(self, marker, shape, dtype):
        if marker is not _FloatArray or shape != (0,) or dtype != b"b":
            raise pickle.UnpicklingError("Unexpected NumPy constructor")

    def __setstate__(self, state):
        version, shape, dtype, fortran, data = state
        if (version != 1 or type(shape) is not tuple or len(shape) != 2
                or any(type(n) is not int or n <= 0 for n in shape)
                or shape[1] not in (3, 256) or dtype != np.dtype("<f4")
                or type(fortran) is not bool or type(data) is not bytes
                or len(data) != shape[0] * shape[1] * 4):
            raise pickle.UnpicklingError("Expected a float32 point or descriptor matrix")
        self.value = np.frombuffer(data, "<f4").reshape(shape, order="F" if fortran else "C")


class _CacheReader(pickle.Unpickler):
    """Accept the original NumPy globals only. Still require a trusted archive."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("numpy", "ndarray"):
            return _FloatArray
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return _FloatArray
        raise pickle.UnpicklingError(f"Unexpected pickle global {module}.{name}")


def _read_match(path):
    with path.open("rb") as stream:
        obj = _CacheReader(stream).load()
        if (type(obj) is not dict or set(obj) != set(KEYS)
                or not all(type(v) is _FloatArray for v in obj.values()) or stream.read(1)):
            raise ValueError(f"Unexpected C-GenReg file {path}")
    return tuple(obj[k].value for k in KEYS)


def _normalized(features):
    values = features.astype(np.float64)
    norms = np.linalg.norm(values, axis=1)
    ids = np.flatnonzero(norms > 1e-12)
    if not len(ids):
        raise ValueError("No valid GeoTransformer descriptors")
    return ids, np.ascontiguousarray(values[ids] / norms[ids, None])


def _nearest(source, target):
    from scipy.spatial import cKDTree

    src_ids, queries = _normalized(source)
    tgt_ids, candidates = _normalized(target)
    tree = cKDTree(candidates)
    selected = np.empty(len(queries), dtype=np.int64)
    # Start with the two nearest rows. Expand a boundary tie to the same
    # bounded candidate set used when constructing the benchmark.
    for start in range(0, len(queries), 256):
        block = queries[start:start + 256]
        ds, ids = tree.query(block, k=[1, 2] if len(candidates) > 1 else [1], eps=0, workers=1)
        for j, query in enumerate(block):
            d, idx = ds[j], ids[j]
            if len(candidates) > 2 and d[1] - d[0] <= 1e-12 * max(1.0, d[1]):
                _, idx = tree.query(query, k=min(256, len(candidates)), eps=0, workers=1)
            delta = candidates[idx] - query
            squared = np.einsum("ij,ij->i", delta, delta)
            order = np.lexsort((tgt_ids[idx], squared))
            selected[start + j] = tgt_ids[idx[order[0]]]
    return src_ids, selected


@lru_cache(maxsize=1)
def _index_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        counts, offsets, target = data["counts"], data["offsets"], data["target"]
        source = data["source"] if "source" in data else None
    if (counts.ndim != 2 or counts.shape[1] != 2 or offsets.shape != (len(counts) + 1,)
            or offsets.dtype.kind not in "iu" or offsets[0] != 0 or offsets[-1] != len(target)
            or np.any(offsets[1:] <= offsets[:-1]) or target.ndim != 1 or target.dtype.kind != "u"
            or (source is not None and (source.dtype.kind != "u" or source.shape != target.shape))):
        raise ValueError(f"Invalid correspondence index file {path}")
    return counts, offsets, source, target


def _indexed_matches(path, index, n_source, n_target):
    counts, offsets, source, target = _index_arrays(path)
    if index >= len(counts) or tuple(counts[index]) != (n_source, n_target):
        raise ValueError(f"Point counts do not match the saved feature rows for pair {index}")
    first, last = offsets[index:index + 2]
    i = np.arange(n_source) if source is None else source[first:last]
    j = target[first:last]
    if len(i) != len(j) or i.max() >= n_source or j.max() >= n_target:
        raise ValueError(f"Invalid correspondence indices for pair {index}")
    return i, j


def load_geo(root: Path, row: dict, *, trust_pickle=False, use_indices=False):
    """Return all raw source/target XYZ and features, then the ordered six-column matches."""
    dataset, index = row["dataset"], int(row["index"])
    if row["descriptor"] != "GeoTransformer" or int(row["dimension"]) != 256:
        raise ValueError("Expected GeoTransformer fine features with dimension 256")
    key = fragments(row)
    if dataset == "3DMatch" and 0 <= index < 1623:
        if not trust_pickle:
            raise ValueError("3DMatch GeoTransformer requires --trust-pickle for a trusted C-GenReg archive")
        folder = root / "geotransformer_feat_3dmatch"
        path = _match_index(folder).get(key)
        if path is None:
            raise FileNotFoundError(f"Missing directed pair {key} in {folder}")
        sx, sf, tx, tf = _read_match(path)
    elif dataset == "3DLoMatch" and 0 <= index < 1781:
        path = root / LOMATCH_CACHE / f"{index:04d}.npz"
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(KEYS):
                raise ValueError(f"Unexpected GeoTransformer fields in {path}")
            sx, sf, tx, tf = (data[k] for k in KEYS)
    else:
        raise ValueError(f"Invalid indoor dataset or index {dataset}/{index}")
    for xyz, feat in ((sx, sf), (tx, tf)):
        if (xyz.ndim != 2 or not len(xyz) or xyz.shape[1] != 3 or feat.shape != (len(xyz), 256)
                or xyz.dtype != np.float32 or feat.dtype != np.float32
                or not np.isfinite(xyz).all() or not np.isfinite(feat).all()):
            raise ValueError(f"Expected aligned finite float32 matrices in {path}")
    if use_indices:
        path = root / "indices" / f"{dataset}_GeoTransformer.npz"
        i, j = _indexed_matches(path, index, len(sx), len(tx))
    else:
        i, j = _nearest(sf, tf)
    matches = np.column_stack((sx[i], tx[j]))
    # The solver parsed the original float32 C0 text at nine significant digits.
    text = io.StringIO()
    np.savetxt(text, matches, fmt="%.9g")
    text.seek(0)
    return sx, sf, tx, tf, np.loadtxt(text, ndmin=2)
