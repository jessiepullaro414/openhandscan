#!/usr/bin/env python
"""The camera path fitted by tracking, depth and the laser lines together (``ohs.track.joint_align``), tried on one scan.

    python tools/joint_path.py SCAN_DIR OUT_DIR

A study tool; Make mesh does the same with ``[process] straighten_lasers``. Only reads SCAN_DIR (``recording`` and, in ``process/track``,
``trajectory.csv``, ``report.json`` and ``laser_lines.npz``; without the last the laser points are taken from the recording
again, every second frame, which takes minutes). Writes ``today.csv``, ``stretch.csv``, ``joint.csv`` and ``result.json`` to
OUT_DIR. Prints what Straighten found each way; on the points no fit saw (both halves together) and on all points the verdict
of ``ohs.track.path_choice`` on the stretch and on the joint path against today's (near: median distance between the laser
lines of different moments, mm; p90; within one sheet of light; how many partners were kept); a table for each block of
time; what the depth pictures say; and last the answer."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
import numpy as np
import ohs.track.posegraph as pg
from ohs.calib.selfcal import scan_calibration
from ohs.track import joint_align as J


def from_recording(rec, cal, rows):
    from ohs.app.pipeline import FramePipeline, PipelineParams
    from ohs.io.recording import RecordingReader
    rd = RecordingReader(rec); pos = {int(i): k for k, i in enumerate(rd.indices)}; pipe = FramePipeline(cal, PipelineParams())
    P, F, L, t, names = [], [], [], [], []
    for r in [r for r in rows if r[2] and r[0] in pos][::2]:
        for n, q in pipe.laser_frame(rd.frame(pos[r[0]])).laser_points.items():
            if len(q):
                if n not in names: names.append(n)
                P.append((np.asarray(q, float) @ r[3][:3, :3].T + r[3][:3, 3]).astype(np.float32)); F.append(np.full(len(q), len(t))); L.append(np.full(len(q), names.index(n), np.uint8))
        t.append(r[1])
    return np.concatenate(P), np.concatenate(F), np.array(t), np.concatenate(L), names


def words(r):
    if not r.get("halves"): return r["reason"]
    b = [q for q in r["blocks"] if not q.get("set_aside")]
    return (f"{r['chosen']} ({r['reason']}) near {r['near_mm'][0]:.2f} > {r['near_mm'][1]:.2f}, p90 {r['near_p90_mm'][0]:.2f} > {r['near_p90_mm'][1]:.2f}, one sheet "
            + ", ".join("%.2f > %.2f" % tuple(h["same_sheet"]) for h in r["halves"] if h["same_sheet"]) + f"; blocks worse: {len(r['blocks_worse_at_s'])} of {len(b)} at {r['blocks_worse_at_s']} s, "
            f"largest loss {max((q['near'][1] - q['near'][0] for q in b), default=0):+.2f} mm, least kept {min((q['kept'] for q in b), default=0):.2f}")


if __name__ == "__main__":
    scan, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); tr = scan / "process/track"
    rows = pg._as_rows(tr / "trajectory.csv"); cal = scan_calibration(json.loads((tr / "report.json").read_bytes()), scan / "recording")
    if (tr / "laser_lines.npz").is_file():
        with np.load(tr / "laser_lines.npz") as z: P, F, t, L, names = z["points"], z["frame"], z["frame_time"], z["laser"], [str(n) for n in z["names"]]
    else:
        P, F, t, L, names = from_recording(scan / "recording", cal, rows)
    print(f"{scan.name}: {len(rows)} frames, {rows[-1][1] - rows[0][1]:.0f} s, {len(P)} laser points, measured by the right camera: {[names[i] for i in J.measuring_eyes(cal, names)]}", flush=True)
    runs = []
    for name, p in (("today", pg.StraightenParams()), ("stretch", pg.stretch_params())):
        ctx = {}; t0 = time.time(); po, r = pg._straighten_loops(scan / "recording", cal, rows, params=p, ctx=ctx); runs.append((po, r, ctx.get("loops")))
        print(f"{name}: {r['reason']}, {r['loops_accepted']} places kept of {r['loop_candidates']}, moved up to {r['correction_mm']:.1f} mm, drift scale {r.get('drift_scale')}, {time.time() - t0:.0f} s", flush=True)
    today, stretch = runs[0][0], runs[1][0]; start, places, scale = J.starting_point(*runs); half = J.fold_of(F, t, J.JointParams().fold_s)
    kw = dict(laser=L, drift_scale=scale, eyes=J.measuring_eyes(cal, names)); res = {}; paths = {"today": today, "stretch": stretch}
    parts = []
    for name, seen in (("fitted to half A", half == 0), ("fitted to half B", half == 1), ("every point", None)):
        new, fit = J.joint_align(P, F, t, rows, start, places, use=seen, **kw); res[name] = {"fit": fit}; parts.append({**paths, "joint": new})
        print(f"-- {name}: solve {fit['reason']}, {fit['seconds']} s, moved up to {fit.get('moved_mm')} mm, places {fit.get('places_held')}/{fit.get('places')}, sheets off {fit.get('sheets_off')}")
    res["unseen"] = J.judge_unseen(P, F, t, rows, half, parts[:2], L); res["every point"].update(J.judge(P, F, t, rows, parts[2], L))
    for name in ("unseen", "every point"):
        for n in ("stretch", "joint"): print(f"   {name}: today against {n:7s}: {words(res[name][n])}", flush=True)
    paths["joint"] = new
    for name, q in [(a, q) for a in ("unseen", "every point") for q in [None] + res[a]["joint"].get("blocks", [])]:
        if q is None: print(f"{name}: block at s | pairs | near today > joint | kept   (* worse)"); continue
        print(f"{q['at_s']:9.1f} | {q['pairs']:6d} | " + ("set aside" if q.get("set_aside") else f"{q['near'][0]:.2f} > {q['near'][1]:.2f} | {q['kept']:.2f}" + (" *" if q.get("worse") else "")))
    for n, po in paths.items(): pg.write_trajectory(out / f"{n}.csv", [(i, tt, ok, po.get(i, T)) for i, tt, ok, T in rows])
    dep = res["depth"] = J.depth_say(scan / "recording", cal, rows)(new) if fit["changed"] else {"used": "tracked", "why": "no joint path"}
    print("depth pictures, tracked path against joint path:", dep)
    why = [res[k]["joint"]["reason"] for k in ("unseen", "every point")] + [dep["why"]]
    (out / "result.json").write_text(json.dumps(res, default=float))
    print("ANSWER:", "joint" if why[:2] == ["nearer"] * 2 and dep["used"] == "straightened" else "today", why)
