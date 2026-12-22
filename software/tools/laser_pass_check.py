"""Compare laser passes before and after Straighten without registering to a mesh.

Run from software with python -m tools.laser_pass_check SCAN [--candidates 48].
Single continuous recording only. No scan files are written. Reprojects saved
world points by interpolating pose corrections, approximating a fresh fusion.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ohs.calib.selfcal import scan_calibration
from ohs.track.posegraph import StraightenParams, interpolate_poses, read_trajectory, straighten_trajectory, write_trajectory


def moved(points, frames, times, rows, poses):
    good = [(i, t, T) for i, t, ok, T in rows if ok]
    ts = np.array([t for _, t, _ in good])
    if not np.all(np.diff(ts) > 0) or not np.isfinite(times[frames]).all():
        raise ValueError("Need finite laser times and increasing pose times")
    old = np.stack([T for _, _, T in good])
    new = np.stack([poses[i] for i, _, _ in good])
    delta = interpolate_poses(times, np.broadcast_to(np.eye(4), (len(times), 4, 4)), ts, old, new)
    out = np.empty_like(points)
    for start in range(0, len(points), 100000):
        s = slice(start, start + 100000)
        D = delta[frames[s]]
        out[s] = np.einsum("nij,nj->ni", D[:, :3, :3], points[s]) + D[:, :3, 3]
    return out


def residuals(target, tree, query):
    # Reject isolated lines, rough neighbourhoods and extrapolation past a patch.
    dist, idx = tree.query(query, k=24, distance_upper_bound=5.)
    use = np.flatnonzero(np.isfinite(dist[:, -1]))
    patch = target[idx[use]]
    center = patch.mean(axis=1)
    A = patch - center[:, None]
    eig, V = np.linalg.eigh(A.transpose(0, 2, 1) @ A / 24)
    diff = query[use] - center
    proj = np.einsum("ni,nij->nj", diff, V)
    ok = (eig[:, 0] < .2**2) & (eig[:, 1] > .35**2) & (np.linalg.norm(proj[:, 1:], axis=1) < 1.5)
    result = np.full(len(query), np.inf)
    result[use[ok]] = np.abs(proj[ok, 0])
    return result


def compare(before, after, seconds, seed=42):
    # Query identical samples in both paths. Count lost matches as misses.
    block = np.floor((seconds - seconds.min()) / 15).astype(int)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(block), min(50000, len(block)), replace=False)
    pairs = []
    for b in np.unique(block):
        select = block == b
        ids = sample[np.abs(block[sample] - b) >= 3]
        if not len(ids):
            continue
        errors = []
        for P in (before, after):
            target = P[select]
            errors.append(residuals(target, cKDTree(target), P[ids]))
        pairs.append(np.stack(errors, axis=1))
    if not pairs:
        return {"status": "no separated blocks"}
    E = np.concatenate(pairs)
    union = np.isfinite(E).any(axis=1)
    common = np.isfinite(E).all(axis=1)
    if not common.any():
        return {"status": "no common patches", "union": int(union.sum())}
    return {"union": int(union.sum()), "common": int(common.sum()),
            "supported": np.isfinite(E).sum(axis=0).tolist(),
            "within_1mm": (E < 1).sum(axis=0).tolist(),
            "common_median_mm": np.median(E[common], axis=0).round(3).tolist(),
            "common_p90_mm": np.percentile(E[common], 90, axis=0).round(3).tolist()}


def improves(score):
    """Experimental export criteria, not dimensional certification."""
    if score.get("common", 0) < 1000:
        return False
    med, tail = score["common_median_mm"], score["common_p90_mm"]
    hits, support = score["within_1mm"], score["supported"]
    return (med[1] <= med[0] - .05 and tail[1] <= tail[0] and hits[1] > hits[0]
            and support[1] >= .98 * support[0])


def export_candidate(path, rows, poses, scores):
    if len(scores) != 2 or not all(map(improves, scores)):
        print("Laser checks inconclusive or worse. No trajectory exported.")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "trajectory.csv"
        write_trajectory(tmp, [(i, t, ok, poses[i] if ok else T) for i, t, ok, T in rows])
        with path.open("xb") as out:
            out.write(tmp.read_bytes())
    print("Experimental trajectory saved to", path)


def check(scan, candidates, filter_px, local_only, output):
    if output and scan.resolve() in output.resolve().parents:
        raise ValueError("Choose an output outside the scan folder")
    track = scan / "process/track"
    rec = scan / "recording"
    rows = read_trajectory(track / "trajectory.csv")
    cal = scan_calibration(json.loads((track / "report.json").read_bytes()), rec)
    params = StraightenParams(filter_px=filter_px, max_candidates=candidates, tags=False,
                              global_registration=not local_only)
    poses, report = straighten_trajectory(rec, cal, rows, params=params)
    print(json.dumps({k: report.get(k) for k in ("reason", "loop_candidates", "loops_accepted",
                                                "correction_mm", "depth_check")}, indent=2))
    if report["reason"] != "straightened":
        return
    with np.load(track / "laser_lines.npz") as data:
        P, f, times = data["points"], data["frame"], data["frame_time"]
        if len(np.unique(data["frame_source"][f])) != 1:
            raise ValueError("Multiple sources in laser data")
    Q = moved(P, f, times, rows, poses)
    print("Laser comparisons [tracked, straightened]")
    scores = [compare(P, Q, times[f], seed) for seed in (42, 123) if output or seed == 42]
    print(json.dumps(scores, indent=2))
    if output:
        export_candidate(output, rows, poses, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--candidates", type=int, default=48)
    parser.add_argument("--filter-px", type=float, help="Cloud smoothing sigma, 0 for raw, omit for standard")
    parser.add_argument("--local-only", action="store_true", help="Disable wide search and global registration")
    parser.add_argument("--output", type=Path, help="New trajectory CSV outside scan if both laser samples improve")
    args = parser.parse_args()
    check(args.scan, args.candidates, args.filter_px, args.local_only, args.output)
