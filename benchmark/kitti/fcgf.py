"""KITTI pair 1 only. Use FCGF's checkpoint conversion and WarpConvNet implementation."""

import os
import sys

import numpy as np


def voxelize(xyz):
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite KITTI scan coordinates")
    coords = np.floor(xyz / np.float32(0.3)).astype(np.int32)
    _, ids = np.unique(coords, axis=0, return_index=True)
    ids.sort()
    return ids, coords[ids]


def reorder(xyz, ids, coords, output_coords, features):
    # A sparse backend may reorder rows. Match by voxel coordinate, then raw ID.
    if output_coords.shape != coords.shape or features.shape != (len(ids), 32):
        raise ValueError("Network output has unexpected support or descriptor shape")
    slots = {tuple(c): i for i, c in enumerate(coords.tolist())}
    try:
        output_slots = np.array([slots[tuple(c)] for c in output_coords.tolist()])
    except KeyError as exc:
        raise ValueError("Output voxel outside the input support") from exc
    if len(np.unique(output_slots)) != len(ids):
        raise ValueError("Repeated output voxel")
    original_ids = ids[output_slots]
    order = np.argsort(original_ids)
    original_ids = original_ids[order]
    features = features[order]
    if not np.isfinite(features).all() or np.max(np.abs(np.linalg.norm(features, axis=1) - 1)) > 1e-4:
        raise ValueError("Expected normalized FCGF features")
    return original_ids, xyz[original_ids], features


def make_extractor(fcgf_source, checkpoint):
    os.environ["WARPCONVNET_USE_FP16_ACCUM"] = "false"
    os.environ["WARPCONVNET_FWD_ALGO_MODE"] = "explicit_gemm"
    import torch
    import warpconvnet
    from warpconvnet.geometry.types.voxels import Voxels
    from warpconvnet.models.fcgf import ResUNetBN2C

    sys.path.insert(0, str(fcgf_source / "wcn"))
    from convert_me_to_wcn import convert_me_state_dict

    if not torch.cuda.is_available():
        raise RuntimeError("The KITTI pair 1 extraction requires CUDA")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    warpconvnet.set_fp16_accum(False)
    # The official legacy checkpoint includes Python configuration objects.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ck["state_dict"]
    config = ck.get("config")
    for key, expected in {"conv1_kernel_size": 5, "model_n_out": 32, "normalize_feature": True}.items():
        actual = config.get(key, expected) if isinstance(config, dict) else getattr(config, key, expected)
        if actual != expected:
            raise ValueError(f"Unexpected KITTI checkpoint parameter {key}={actual}")
    if state["conv1.kernel"].shape[0] != 125 or state["final.bias"].numel() != 32:
        raise ValueError("Expected KITTI conv1=5, nout=32")
    converted, unmapped = convert_me_state_dict(state, kernel_perm="reverse")
    if unmapped:
        raise ValueError(f"Unmapped checkpoint keys: {unmapped}")
    model = ResUNetBN2C(in_channels=1, out_channels=32, normalize_feature=True, conv1_kernel_size=5)
    model.load_state_dict(converted, strict=True)
    model = model.eval().cuda()

    def extract(xyz):
        ids, coords = voxelize(xyz)
        voxels = Voxels([torch.from_numpy(coords)],
                        [torch.ones((len(ids), 1), dtype=torch.float32)]).to("cuda")
        with torch.inference_mode():
            result = model(voxels)
        torch.cuda.synchronize()
        output_coords = result.coordinate_tensor.detach().cpu().numpy().astype(np.int32)
        features = result.feature_tensor.detach().cpu().numpy().astype(np.float32)
        return reorder(xyz, ids, coords, output_coords, features)

    return extract
