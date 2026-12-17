"""Create KITTI supplements. Only descriptor rows, original row IDs and counts are saved."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_kitti import FRAMES, read_pcd, read_scan, select_rows


def read_provider(provider, pcd):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "features"
        subprocess.run([str(provider), "--geometry", str(pcd), "--length-scale", "0.3",
                        "--threads", "2", "--output", str(folder)], check=True)
        ids = np.fromfile(folder / "original_point_ids.i64.bin", "<i8")
        points = np.fromfile(folder / "xyz.f32.bin", "<f4").reshape(-1, 3)
        features = np.fromfile(folder / "feature.f32.bin", "<f4").reshape(-1, 33)
        return ids, points, features


def read_cached(folder, desc, i, side):
    if desc == "fpfh":
        path = folder / f"{i:04d}" / side / "features.npz"
    else:
        path = folder / f"08_{FRAMES[side]}_fcgf.npz"
    with np.load(path, allow_pickle=False) as src:
        return src["original_point_ids"], src["xyz"], src["feature"]


def save_pair(args, i, extract_fcgf=None):
    desc = args.descriptor.lower()
    output = args.root / "kitti" / desc / f"{i:04d}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    data = {}
    for side in ("src", "tgt"):
        if desc == "fpfh":
            pcd = args.mac / "correspondence_fpfh" / str(i) / f"{side}_kpts.pcd"
            xyz = read_pcd(pcd)
        else:
            xyz = read_scan(args.raw, side)
        if args.cached:
            ids, points, features = read_cached(args.cached, desc, i, side)
        elif desc == "fpfh":
            ids, points, features = read_provider(args.provider, pcd)
        else:
            ids, points, features = extract_fcgf(xyz)
        selected, _ = select_rows(xyz, ids, features, len(xyz), 33 if desc == "fpfh" else 32)
        if not np.array_equal(selected, points) or not np.isfinite(features).all():
            raise ValueError(f"Invalid source rows or descriptors at {desc} {i} {side}")
        data[f"{side}_ids"] = ids.astype(np.uint32)
        data[f"{side}_feature"] = features
        data[f"{side}_count"] = len(xyz)
    temporary = output.with_suffix(".partial")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(output)
    return output.stat().st_size


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="input root, also receives kitti/ supplements")
    cli.add_argument("descriptor", choices=("FPFH", "FCGF"))
    cli.add_argument("--index", type=int, help="one zero-based pair (default: all missing features)")
    cli.add_argument("--provider", type=Path, help="PCL fpfh_provider executable")
    cli.add_argument("--checkpoint", type=Path, help="trusted KITTI ResUNetBN2C checkpoint")
    cli.add_argument("--trust-checkpoint", action="store_true",
                     help="allow legacy PyTorch loading of a trusted checkpoint")
    cli.add_argument("--fcgf-source", type=Path, help="FCGF repository containing wcn/")
    cli.add_argument("--cached", type=Path, help="reuse aligned endpoint NPZ files")
    cli.add_argument("--mac", type=Path, help="override root/MAC_KITTI")
    cli.add_argument("--raw", type=Path, help="override root/KITTI_raw")
    cli.add_argument("--workers", type=int, default=1, help="pairs to repack concurrently from cache")
    args = cli.parse_args()
    args.mac = args.mac or args.root / "MAC_KITTI"
    args.raw = args.raw or args.root / "KITTI_raw"
    if args.workers < 1 or (args.workers != 1 and not args.cached):
        cli.error("multiple workers are only supported with --cached")
    indices = range(555) if args.descriptor == "FPFH" else [1]
    if args.index is not None:
        if args.index not in indices:
            cli.error("valid indices are 0–554 (FPFH) or 1 (FCGF)")
        indices = [args.index]
    extract = None
    if not args.cached:
        if args.descriptor == "FPFH":
            if not args.provider:
                cli.error("FPFH needs --provider")
            args.provider = args.provider.resolve(strict=True)
        else:
            if not (args.checkpoint and args.fcgf_source):
                cli.error("FCGF needs --checkpoint and --fcgf-source")
            if not args.trust_checkpoint:
                cli.error("legacy PyTorch loading can execute code, use --trust-checkpoint only for a trusted file")
            from fcgf import make_extractor
            extract = make_extractor(args.fcgf_source, args.checkpoint)

    size = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        run = map if args.workers == 1 else pool.map
        for n, length in enumerate(run(lambda i: save_pair(args, i, extract), indices), 1):
            size += length
            if n % 50 == 0 or n == len(indices):
                print(f"{args.descriptor} {n}/{len(indices)} pairs, {size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
