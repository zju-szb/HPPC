"""Extract the 3DLoMatch fine descriptor cache using GeoTransformer's KPConvFPN."""

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import pair_rows
from prepare_geo import LOMATCH_CACHE, fragments


EXPERIMENT = "geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"
# Fixed after calibration on the ordered 3DLoMatch set, including for single pairs.
NEIGHBOR_LIMITS = [96, 35, 36, 39]


def read_points(path, index):
    import open3d as o3d

    points = np.asarray(o3d.io.read_point_cloud(str(path)).points, dtype=np.float32)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"Invalid points in {path}")
    points = points[np.linalg.norm(points, axis=1) > 0]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    points = np.asarray(cloud.voxel_down_sample(0.015).points, dtype=np.float32)
    if not len(points):
        raise ValueError(f"No nonzero points in {path}")
    if len(points) > 50000:
        # The original extraction restarted the generator separately on each side.
        ids = np.random.default_rng(index).choice(len(points), 50000, replace=False)
        points = points[ids]
    return points


def backbone(upstream, checkpoint, trust_checkpoint):
    import torch

    spec = importlib.util.spec_from_file_location(
        "geo_backbone", upstream / "experiments" / EXPERIMENT / "backbone.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.KPConvFPN(1, 256, 64, 15, 0.0625, 0.05, 32).eval()
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    elif not trust_checkpoint:
        raise ValueError("This PyTorch version requires --trust-checkpoint for a trusted model file")
    weights = torch.load(checkpoint, **options)["model"]
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in weights.items()
                           if k.startswith("backbone.")}, strict=True)
    return model.cuda()


def extract_pair(model, collate, source, target, index):
    import torch

    sample = {}
    for side, path in (("ref", source), ("src", target)):
        points = read_points(path, index)
        sample[side + "_points"] = points
        sample[side + "_feats"] = np.ones((len(points), 1), dtype=np.float32)

    def cuda(value):
        if torch.is_tensor(value):
            return value.cuda()
        if isinstance(value, list):
            return [cuda(x) for x in value]
        return value

    batch = collate([sample], 4, 0.025, 0.0625, NEIGHBOR_LIMITS)
    batch = {k: cuda(v) for k, v in batch.items()}
    with torch.no_grad():
        fine = model(batch["features"], batch)[0].cpu().numpy()
    xyz = batch["points"][1].cpu().numpy()
    split = int(batch["lengths"][1][0].item())
    if (not 0 < split < len(xyz) or fine.shape != (len(xyz), 256)
            or not np.isfinite(xyz).all() or not np.isfinite(fine).all()):
        raise ValueError(f"Invalid backbone output at pair {index}")
    return dict(ref_points_f=xyz[:split], src_points_f=xyz[split:],
                ref_feats_f=fine[:split], src_feats_f=fine[split:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing MAC_Indoor")
    parser.add_argument("--fragments", type=Path, required=True,
                        help="ThreeDMatch/test/3DMatch/fragments from BUFFER-X")
    parser.add_argument("--upstream", type=Path, required=True, help="Built GeoTransformer checkout")
    parser.add_argument("--checkpoint", type=Path, required=True, help="geotransformer-3dmatch.pth.tar")
    parser.add_argument("--index", type=int, help="One zero-based pair, otherwise extract all pairs")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Permit trusted model loading on PyTorch versions without weights_only")
    args = parser.parse_args()
    rows = pair_rows(args.root, "3DLoMatch", "GeoTransformer")
    if args.index is not None:
        if not 0 <= args.index < len(rows):
            parser.error("Pair index out of range")
        rows = [rows[args.index]]
    output = args.root / LOMATCH_CACHE
    jobs = []
    for row in rows:
        scene, a, b = fragments(row)
        source, target = (args.fragments / scene / f"cloud_bin_{n}.ply" for n in (a, b))
        path = output / f"{row['index']:04d}.npz"
        if path.exists():
            raise FileExistsError(path)
        for file in (source, target, args.checkpoint):
            if not file.is_file():
                raise FileNotFoundError(file)
        jobs.append((source, target, path, row["index"]))

    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    from geotransformer.utils.data import registration_collate_fn_stack_mode

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model = backbone(args.upstream, args.checkpoint, args.trust_checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    for source, target, path, index in jobs:
        arrays = extract_pair(model, registration_collate_fn_stack_mode, source, target, index)
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
        print(path, len(arrays["ref_points_f"]), len(arrays["src_points_f"]), flush=True)


if __name__ == "__main__":
    main()
