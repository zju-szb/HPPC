"""Run HPPC on archived inputs and evaluate new estimates without saved predictions."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

if __package__:
    from .export_pair import write_inputs
else:
    from export_pair import write_inputs

ROOT = Path(__file__).resolve().parent
MATRIX = [f"T{i}{j}" for i in range(3) for j in range(4)]
FIELDS = ["dataset", "descriptor", "index", "pair_id", "status"] + MATRIX


def read_manifest(folder, path):
    if path is not None:
        return path.read_text(encoding="utf-8-sig")
    for candidate in (folder / "pairs.csv", folder / "HPPC" / "benchmark" / "pairs.csv",
                      ROOT / "pairs.csv"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8-sig")
    kit = folder / "HPPC_reproduction_kit.zip"
    if kit.is_file():
        with ZipFile(kit) as z:
            for candidate in ("HPPC/benchmark/pairs.csv", "HPPC_reproduction_kit/pairs.csv"):
                if candidate in z.namelist():
                    return z.read(candidate).decode("utf-8-sig")
    raise FileNotFoundError("Run prepare.py first or pass --manifest pairs.csv")


def configuration(args):
    folder = args.inputs if args.mode == "run" else args.ground_truth.parent
    reader = csv.DictReader(io.StringIO(read_manifest(folder, args.manifest)))
    rows = [r for r in reader if r["dataset"] == args.dataset and r["descriptor"] == args.descriptor]
    count = {"3DLoMatch": 1781, "3DMatch": 1623, "KITTI": 555}[args.dataset]
    if args.index is not None:
        if not 0 <= args.index < count:
            raise ValueError(f"Expected a pair index between 0 and {count - 1}")
        selected = [r for r in rows if int(r["index"]) == args.index]
        if len(selected) != 1:
            raise ValueError("Expected exactly one manifest row for this pair")
        return selected
    if [int(r["index"]) for r in rows] != list(range(count)):
        raise ValueError("Incomplete configuration. For a single pair, supply --index.")
    return rows


def safe_file(folder, name):
    if Path(name).name != name or not name.startswith("HPPC_") or not name.endswith(".zip"):
        raise ValueError("Invalid archive name")
    return folder / name


def solve(r, z, exe, threads, temp):
    write_inputs(z, r, temp)
    args = [str(exe), "source.txt", "target.txt", "matches.txt", "--threads", str(threads)]
    if r["dataset"] == "KITTI":
        args.append("--outdoor")
    proc = subprocess.run(args, cwd=temp, capture_output=True, text=True)
    if proc.returncode == 2:
        return ["no_pose"] + [""] * 12
    if proc.returncode != 0:
        raise RuntimeError(f"{r['pair_id']}: {proc.stderr.strip()}")
    pose = np.loadtxt(io.StringIO(proc.stdout), ndmin=2)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Invalid transform for " + r["pair_id"])
    return ["estimated", *pose[:3].ravel()]


def run(args, rows):
    exe = args.solver.resolve(strict=True)
    if args.threads < 1:
        raise ValueError("Thread count must be positive")
    groups = {}
    for r in rows:
        groups.setdefault(r["archive"], []).append(r)
    for name in groups:
        if not safe_file(args.inputs, name).is_file():
            raise FileNotFoundError(name)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        with tempfile.TemporaryDirectory(dir=args.predictions.parent) as tmp:
            for name, group in groups.items():
                with ZipFile(safe_file(args.inputs, name)) as z:
                    internal = list(csv.DictReader(io.StringIO(z.read("pairs.csv").decode("utf-8-sig"))))
                    check = {(r["dataset"], r["descriptor"], r["index"]): r for r in internal}
                    for r in group:
                        if check.get((args.dataset, args.descriptor, r["index"])) != r:
                            raise ValueError("Pair manifest mismatch: " + r["pair_id"])
                        pose = solve(r, z, exe, args.threads, Path(tmp))
                        writer.writerow([r["dataset"], r["descriptor"], r["index"], r["pair_id"], *pose])
                        f.flush()
                print(f"{name}: {len(group)} pairs")


def evaluate(args, rows):
    with ZipFile(args.ground_truth) as z:
        name = args.dataset + "_" + args.descriptor + ".csv"
        refs = {}
        for ref in csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))):
            if ref["index"] in refs:
                raise ValueError("Duplicate reference index " + ref["index"])
            refs[ref["index"]] = ref
    with args.predictions.open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    if len(rows) != len(predictions):
        raise ValueError("Incomplete or unexpected prediction set")
    gate_r, gate_t = (5.0, 0.60) if args.dataset == "KITTI" else (15.0, 0.30)
    ok = []
    for r, p in zip(rows, predictions):
        if (p["dataset"], p["descriptor"]) != (args.dataset, args.descriptor):
            raise ValueError("Predictions belong to a different benchmark configuration")
        if r["index"] not in refs:
            raise ValueError("Missing reference for " + r["pair_id"])
        g = refs[r["index"]]
        if any((x["index"], x["pair_id"]) != (r["index"], r["pair_id"]) for x in (p, g)):
            raise ValueError("Directed pair identity mismatch")
        if p["status"] == "no_pose":
            continue
        if p["status"] != "estimated":
            raise ValueError("Unexpected prediction status")
        pose, gt = (np.array([float(x[k]) for k in MATRIX]).reshape(3, 4) for x in (p, g))
        if not np.isfinite(pose).all() or not np.isfinite(gt).all():
            raise ValueError("Nonfinite transform")
        cos_theta = (np.sum(pose[:, :3] * gt[:, :3]) - 1.0) / 2.0
        re_deg = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        te_m = np.linalg.norm(pose[:, 3] - gt[:, 3])
        if re_deg <= gate_r and te_m <= gate_t:
            ok.append((re_deg, te_m * 100))
    print(f"{args.dataset} {args.descriptor}: {len(ok)}/{len(rows)} successful, "
          f"RR = {100 * len(ok)/len(rows):.2f}%")
    if ok:
        re_deg, te_cm = np.mean(ok, axis=0)
        print(f"Successful pairs: RE = {re_deg:.3f} deg, TE = {te_cm:.2f} cm")
    else:
        print("No successful pairs. Mean errors are undefined.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "evaluate"):
        p = commands.add_parser(mode)
        p.add_argument("dataset", choices=["3DMatch", "3DLoMatch", "KITTI"])
        p.add_argument("descriptor", choices=["FPFH", "FCGF", "GeoTransformer"])
        p.add_argument("predictions", type=Path)
        p.add_argument("--manifest", type=Path, help="Optional explicit path to pairs.csv")
        p.add_argument("--index", type=int, help="Optional zero-based index for a single case")
        if mode == "run":
            p.add_argument("--inputs", type=Path, required=True, help="Folder with solver input ZIPs")
            p.add_argument("--solver", type=Path, required=True, help="Path to hppc_register")
            p.add_argument("--threads", type=int, default=1)
        else:
            p.add_argument("--ground-truth", type=Path, required=True, help="Path to HPPC_ground_truth.zip")
    args = parser.parse_args()
    rows = configuration(args)
    if args.mode == "run":
        run(args, rows)
    else:
        evaluate(args, rows)


if __name__ == "__main__":
    main()
