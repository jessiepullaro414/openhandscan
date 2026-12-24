#!/usr/bin/env python
"""Are a scan's laser sheets off, and by how much? A study: nothing in Make mesh uses its answer.

    python tools/sheet_study.py PROCESS_DIR OUT.npz

Only reads; writes OUT.npz. PROCESS_DIR: a made scan's `process` folder (track/laser_lines.npz, track/trajectory.csv, track/report.json, straighten/trajectory.csv); with ../recording beside it the depth's places are found again
(Straighten both ways, minutes) and the two pictures' own reading of the upright lines is taken (about a minute); without it both are missing and the answer is never "use".
Prints per sheet: the camera that measures it, how far the fit moves its points (away from the camera +), how much the two halves of the scan differ, the solve's doubt, the stereo reading before > after; then unseen points; then the rule's answer.
OUT.npz: names, laser (N), frame (N), frame_time; path (F,4,4) the joint path at the laser frames, given (F,4,4) the straighten stage's; camera (N,3) points as calibrated in the camera's frame, camera_new (N,3) corrected;
raw, new: both on the joint path (world of the tracked path's first frame); raw_given, new_given: both on the straighten stage's path; planes_cal, planes_half0, planes_half1, planes_all (S,4: n, m with n.X = m); doubt (3,S);
reading (rows: sheet, before, after); answer."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ohs.track import joint_align as J, path_choice as pc, posegraph as pg

L = 250.0


def frame_poses(rows, ft, po=None):
    """poses of the laser frames: tracked rows nearest in time (as joint_align does), or another path po"""
    good = [r for r in rows if r[2]]; rt = np.array([r[1] for r in good])
    k = np.clip(np.searchsorted(rt, ft), 1, len(rt) - 1); k -= np.abs(rt[k - 1] - ft) < np.abs(rt[k] - ft)
    return np.stack([good[i][3] if po is None else po[int(good[i][0])] for i in k]).astype(float)


def place(P, fr, T):
    return np.einsum("nij,nj->ni", T[fr, :3, :3], P) + T[fr, :3, 3]


def to_camera(W, fr, T):
    return place(np.asarray(W, float), fr, J._inv(T))


def planes_of(P, sheet):
    """{sheet: (n, m)} with n.X = m through each sheet's points"""
    out = {}
    for s in np.unique(sheet):
        X = P[sheet == s].astype(float); c = X.mean(0); n = np.linalg.eigh((X - c).T @ (X - c))[1][:, 0]
        n = n * np.sign(n[np.argmax(np.abs(n))]); out[int(s)] = (n, float(n @ c))
    return out


def cut(P, sheet, planes, eyes):
    """every point moved along its own line of sight onto its sheet's plane"""
    Q = np.array(P, float)
    for s, (n, m) in planes.items():
        k = sheet == s; C = np.asarray(eyes.get(s, np.zeros(3)), float); d = Q[k] - C
        Q[k] = C + d * ((m - n @ C) / (d @ n))[:, None]
    return Q


def off_planes(rep, planes, names):
    """the fit's shift and tilts as new planes; planes: the ones its points lie on"""
    out = {}
    for s, d in zip(names, rep["sheets_off"]):
        a = np.array(rep["sheet_planes"][s]); n, U = a[0], a[1:]; m0 = planes[s][1] * (1 if n @ planes[s][0] > 0 else -1)
        q = n + U.T @ np.array(d[1:]) / L; ln = np.linalg.norm(q); out[s] = (q / ln, (m0 + d[0]) / ln)
    return out


def doubt(P, sheet, rep, names, eyes):
    """per sheet: sd (mm along the line of sight) of its points' place by the solve's matrix, rms over its points; and the sd of the part
    common to all sheets (all points nearer by the same share of Z^2, 1 mm at 250)"""
    C = np.array(rep["sheets_cov"]); out = {}; J0 = {}
    for i, s in enumerate(names):
        X = P[sheet == s][::20]; a = np.array(rep["sheet_planes"][s]); r = X - np.asarray(eyes.get(s, np.zeros(3)), float); r /= np.linalg.norm(r, axis=1)[:, None]
        A = np.column_stack([np.ones(len(X)), -X @ a[1:].T / L]) / (r @ a[0])[:, None]; c = C[3 * i:3 * i + 3, 3 * i:3 * i + 3]
        out[s] = float(np.sqrt(np.mean(np.einsum("ni,ij,nj->n", A, c, A))))
        J0[s] = A.mean(0)
    v = np.concatenate([J0[s] for s in names]) / len(names)
    return out, float(np.sqrt(v @ C @ v))


def fit(P, fr, ft, sheet, rows, start, places, eyes, *, scale=1.0, params=None, use=None, times=1):
    """the joint fit, `times` times, each about the planes the last one found: (path, planes, report of the last)"""
    T = frame_poses(rows, ft); planes = planes_of(P, sheet); names = sorted(planes); Q = np.array(P, float); hist = []
    for _ in range(times):
        po, rep = J.joint_align(place(Q, fr, T).astype(np.float32), fr, ft, rows, start, places, laser=sheet, drift_scale=scale, params=params, use=use, eyes=eyes)
        if not rep["changed"]:
            return None, None, rep
        planes = off_planes(rep, planes, names); Q = cut(P, sheet, planes, eyes); start = po; hist.append(rep["sheets_off"])
    rep["hist"] = hist
    return po, planes, rep


def along(P, Q, sheet, eyes):
    """signed move Q - P along the line of sight (+ = away from the camera)"""
    C = np.stack([np.asarray(eyes.get(int(s), np.zeros(3)), float) for s in np.unique(sheet)])[np.searchsorted(np.unique(sheet), sheet)]
    d = P - C; return np.einsum("ni,ni->n", Q - P, d) / np.linalg.norm(d, axis=1)


# ---- when may the planes be used (written 21:45, before any held-back scan)
AGREE_MM, AGREE_K, DOUBT_MM, FEW = 0.5, 2.0, 0.35, 5000


class Two:
    """two sets of points (as calibrated, corrected) of each half's unseen moments, on that half's own path, as one judge for path_choice's rule: its halves are the two halves of the scan"""
    def __init__(s, P, cor, fr, ft, la, rows, paths, fold=2.):
        T = frame_poses(rows, ft); t = ft[fr]; half = J.fold_of(fr, ft, fold); span = (float(t.min()), float(np.ptp(t))); js = []; s.why = ""
        for f in (0, 1):
            k = np.flatnonzero((half != f) & J._between_seen(t, half == f, rows, fold)); two = []
            for Q in (P, cor[f]):
                j = pc.LaserJudge(place(Q[k], fr[k], T).astype(np.float32), fr[k], ft, rows, None, la[k], span)
                if j.why: s.why = j.why; return
                j.add("x", paths[f]); two.append(j)
            a, b = two; a.pairs = {"cal": a.pairs["x"], "cor": b.pairs["x"]}; a.same = {"cal": a.same["x"], "cor": b.same["x"]}; js.append(a)
        u = J._Unseen(js); u.n_points = len(t); s.rep = pc._compare(u, "cal", "cor")


READ_MM, READ_WORSE = 0.3, 0.1


def reading(R, planes, eyes):
    """{sheet: median stereo minus sheet, mm at 250}: R = (points, sheet, stereo depth) of upright lines read in both pictures; planes None: as calibrated"""
    P, la, z = R; Q = P if planes is None else cut(P, la, {s: v for s, v in planes.items() if (la == s).any()}, eyes)
    return {int(s): float(np.median(((z - Q[:, 2]) * (250. / P[:, 2]) ** 2)[la == s])) for s in np.unique(la) if (la == s).sum() >= 500}


def may_use(P, la, eyes, half_fits, all_fit, two, R=None):
    """(yes, why not, numbers): half_fits, all_fit: (path, planes, report) of fit(); two: Two; R: reading()'s"""
    if two.why: return False, ["few_points"], {}
    names = sorted(np.unique(la).tolist()); mv = [along(P, cut(P, la, f[1], eyes), la, eyes) for f in (*half_fits, all_fit)]; d = [doubt(P, la, f[2], names, eyes)[0] for f in (*half_fits, all_fit)]
    big = [s for s in names if (la == s).sum() >= FEW]; n = {}
    for s in big:
        k = la == s; q = lambda v: float(np.sqrt(np.mean(v[k] ** 2)))  # noqa: E731
        n[s] = dict(moved=float(np.median(mv[2][k])), size=q(mv[2]), differ=q(mv[0] - mv[1]), doubts=(d[0][s], d[1][s], d[2][s]))
    why = []
    if any(v["differ"] > AGREE_MM or v["differ"] > AGREE_K * np.hypot(*v["doubts"][:2]) for v in n.values()): why.append("halves_disagree")
    if any(v["doubts"][2] > DOUBT_MM for v in n.values()): why.append("doubt")
    if not any(v["size"] > 2 * v["doubts"][2] for v in n.values()): why.append("nothing_to_mend")
    if two.rep["reason"] != "nearer": why.append(two.rep["reason"])
    if R is None: why.append("no_reading")
    else:
        r0, r1 = reading(R, None, eyes), reading(R, all_fit[1], eyes)
        for s in r0: n.setdefault(s, {})["read"] = (r0[s], r1[s])
        if not r0: why.append("no_reading")
        elif any(abs(r1[s]) > READ_MM or abs(r1[s]) > abs(r0[s]) + READ_WORSE for s in r0): why.append("stereo_disagrees")
    return not why, why, n


# ---- one error common to all sheets (joint_align's z0, z1, z2) against four free sheets
def fit_common(P, fr, ft, sheet, rows, start, places, eyes, power, *, scale=1.0, use=None, **kw):
    """(path, corrected points, mm at 250 along the line of sight, its doubt, report)"""
    T = frame_poses(rows, ft); po, rep = J.joint_align(place(P, fr, T).astype(np.float32), fr, ft, rows, start, places, laser=sheet, drift_scale=scale, params=J.JointParams(sheets=f"z{power}", **kw), use=use, eyes=eyes)
    if not rep["changed"]: return None, None, None, None, rep
    C = np.stack([np.asarray(eyes.get(int(s), np.zeros(3)), float) for s in np.unique(sheet)])[np.searchsorted(np.unique(sheet), sheet)]; d = P - C; d = d / np.linalg.norm(d, axis=1)[:, None]
    return po, P + d * (rep["common"] * (P[:, 2] / 250.) ** power)[:, None], rep["common"], float(np.sqrt(np.array(rep["sheets_cov"])[0, 0])), rep


WAYS = ("raw", "z0", "z1", "z2", "free")


def compare_common(P, fr, ft, la, rows, start, places, eyes, scale):
    half = J.fold_of(fr, ft, 2.); t = ft[fr]; T = frame_poses(rows, ft); span = (float(t.min()), float(np.ptp(t))); E, S, num = {w: [] for w in WAYS}, {w: [] for w in WAYS}, {}
    for f in (0, 1, None):
        u = None if f is None else half == f; got = {}
        a = fit(P, fr, ft, la, rows, start, places, eyes, scale=scale, use=u)
        if a[0] is None: return None
        q = cut(P, la, a[1], eyes); d = doubt(P, la, a[2], sorted(a[1]), eyes); mv = along(P, q, la, eyes); got["free"] = (a[0], q); num.setdefault("free", []).append(({k: float(np.median(mv[la == k])) for k in a[1]}, d[1], a[2]["rounds"][-1]["miss_mm"])); got["raw"] = (a[0], P)
        for w in ("z0", "z1", "z2"):
            b = fit_common(P, fr, ft, la, rows, start, places, eyes, int(w[1]), scale=scale, use=u); got[w] = b[:2]; num.setdefault(w, []).append((b[2], b[3], b[4]["rounds"][-1]["miss_mm"]))
        if f is None: continue
        k = np.flatnonzero((half != f) & J._between_seen(t, half == f, rows, 2.))
        for w in WAYS:  # "raw": as calibrated on the path of the free fit
            j = pc.LaserJudge(place(got[w][1][k], fr[k], T).astype(np.float32), fr[k], ft, rows, None, la[k], span)
            if j.why: return dict(num=num, why=j.why)
            j.add("x", got[w][0]); E[w].append(j.pairs["x"]); S[w].append(j.same["x"])
    e = np.stack([np.concatenate(E[w]) for w in WAYS], 1); s = np.stack([np.concatenate(S[w]) for w in WAYS], 1); ok = np.isfinite(e).all(1); h = np.concatenate([np.full(len(x), i) for i, x in enumerate(E["raw"])]); one = ok & s.all(1)
    return dict(num=num, near=dict(zip(WAYS, np.median(e[ok], 0))), p90=dict(zip(WAYS, np.percentile(e[ok], 90, 0))), one=dict(zip(WAYS, np.median(e[one], 0))), halves=[dict(zip(WAYS, np.median(e[ok & (h == i)], 0))) for i in (0, 1)], pairs=int(ok.sum()), kept=dict(zip(WAYS, np.isfinite(e).sum(0) / max(1, np.isfinite(e[:, 0]).sum()))))


def say_common(name, r, names=None):
    if r is None or "near" not in r: print(name, "not solved / cannot judge", r and r["why"], flush=True); return
    g = lambda d: " ".join(f"{w} {d[w]:.3f}" for w in WAYS)  # noqa: E731
    print(f"{name} ({r['pairs']} pairs)\n   unseen near: {g(r['near'])} | halves: {g(r['halves'][0])} / {g(r['halves'][1])}\n   one sheet:   {g(r['one'])} | p90: {g(r['p90'])} | partners kept {g(r['kept'])}")
    print("   common, mm at 250 (half, half, all; doubt): " + "  ".join(f"{w}: " + " ".join("%+.2f" % x[0] for x in r["num"][w]) + " (%.2f)" % r["num"][w][2][1] for w in ("z0", "z1", "z2")) + " | miss in the fit: " + " ".join(f"{w} {r['num'][w][2][2]:.3f}" for w in WAYS[1:]))
    print("   free sheets (all): " + " ".join(f"{(names or {}).get(k, k)} {v:+.2f}" for k, v in r["num"]["free"][2][0].items()), flush=True)



def pull(P, la, t, zs, planes, eyes, Nc, F, B, label):
    for s in np.unique(la):
        n, m = planes[s]; e = np.asarray(eyes.get(int(s), np.zeros(3)), float); g = B * n[0] / (m - n @ e); k = (la == s) & np.isfinite(Nc).all(1) & (Nc[:, 2] < -.3); y = F * B * (1 / P[k, 2] - 1 / zs[k]) / (F * g / F) ; x, v = P[k, 0] / P[k, 2], P[k, 1] / P[k, 2]
        if k.sum() < 500: print(f"  {label} sheet {s}: few points"); continue
        A = np.column_stack([Nc[k, 0], np.ones(k.sum()), x, v, x * x, v * v, x * v]); blk = ((t[k] - t[k].min()) / (np.ptp(t[k]) + 1e-6) * 10).astype(int)
        def fit(q):  # noqa: E306
            w = np.ones(q.sum())
            for _ in range(12): c = np.linalg.lstsq(A[q] * w[:, None], y[q] * w, rcond=None)[0]; r = y[q] - A[q] @ c; h = 1.5 * 1.4826 * np.median(np.abs(r)) + 1e-6; w = np.sqrt(np.minimum(1, h / np.maximum(np.abs(r), 1e-9)))
            return c[0], np.median(np.abs(r))
        c, r = fit(np.ones(k.sum(), bool)); L = np.array([fit(blk != b)[0] for b in np.unique(blk)]); sd = np.sqrt((len(L) - 1) / len(L) * ((L - L.mean()) ** 2).sum()); h = [fit(blk % 2 == i)[0] for i in (0, 1)]
        print(f"  {label} sheet {s}: pull {c:+.3f} +- {sd:.3f} px per unit lean (halves {h[0]:+.2f} {h[1]:+.2f}); lean 10..90 % {np.percentile(Nc[k, 0], 10):+.2f}..{np.percentile(Nc[k, 0], 90):+.2f}, rest {r:.2f} px, n {k.sum()}", flush=True)


def lean(X, tx, P, fr, ft, la, rows, po):
    """normals (camera frame, towards it) of the read points: the joint fit's own way (each point's few seconds first), from the stored points on the path po"""
    rng = np.random.default_rng(0); f = np.abs(ft[None, :] - np.unique(tx)[:, None]).argmin(1); mine = np.isin(fr, f); more = np.flatnonzero(~mine); k = np.sort(np.concatenate([np.flatnonzero(mine), rng.choice(more, min(len(more), 700000), replace=False)]))
    T = frame_poses(rows, ft, po); W = place(P[k], fr[k], T); q = J._Lasers(P[k], fr[k], ft[fr[k]], la[k], P[k], J.JointParams()); N, ok = q.normals(W, T[fr[k], :3, 3]); N = np.einsum("nji,nj->ni", T[fr[k]][:, :3, :3], N); N[~ok] = np.nan; out = np.full((len(X), 3), np.nan)
    for t, g in zip(np.unique(tx), f):
        a, b = np.flatnonzero(tx == t), np.flatnonzero(fr[k] == g)
        if len(b): d, j = cKDTree(P[k][b]).query(X[a]); h = d < .3; out[a[h]] = N[b[j[h]]]
    return out




def read_uprights(rec, cal, times, frames=400):
    """points of the upright lines as the program places them, their laser's name, the stereo depth of the line's own two pixels in that row"""
    from ohs.app.pipeline import FramePipeline, PipelineParams
    from ohs.io.recording import RecordingReader
    rd = RecordingReader(rec); pipe = FramePipeline(cal, PipelineParams()); K, B = pipe.K, pipe.baseline; tr = np.asarray(rd.times(), float); out, names, when = [], [], []
    at = np.unique([int(np.argmin(np.abs(tr - t))) for t in np.asarray(times)[np.unique(np.linspace(0, len(times) - 1, frames).astype(int))]])
    for a in at:
        r = pipe.laser_frame(rd.frame(int(a))); A = [np.asarray(x.vertical) for x in (r.lines, r.lines_right)] if r.lines is not None and r.lines_right is not None else [[], []]
        for n, P in r.laser_points.items():
            if not n.startswith("vertical") or not len(P) or not len(A[0]) or not len(A[1]): continue
            v = np.round(K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]); ul = K[0, 0] * P[:, 0] / P[:, 2] + K[0, 1] * P[:, 1] / P[:, 2] + K[0, 2]; got = []
            for X, u in zip(A, (ul, ul - K[0, 0] * B / P[:, 2])):
                D = np.where(np.abs(X[None, :, 1] - v[:, None]) < .01, np.abs(X[None, :, 0] - u[:, None]), 1e9); j = D.argmin(1); got.append((X[j, 0], D[np.arange(len(u)), j] < 4))
            d = got[0][0] - got[1][0]; ok = got[0][1] & got[1][1] & (d > 1); out.append(np.column_stack([P, K[0, 0] * B / np.maximum(d, 1)])[ok]); names += [n] * int(ok.sum()); when += [tr[a]] * int(ok.sum())
    M = np.concatenate(out) if out else np.zeros((0, 4)); return M[:, :3], np.array(names), M[:, 3], np.array(when)


if __name__ == "__main__":
    from ohs.calib.selfcal import scan_calibration
    from ohs.vision.laser import measuring_camera
    d, out = Path(sys.argv[1]), sys.argv[2]; t0 = time.time(); rec = d.parent / "recording"; have = (rec / "calibration.json").is_file() and any((rec / "frames").glob("*")) if rec.is_dir() else False
    z = np.load(d / "track/laser_lines.npz"); W, fr, la, ft, names = z["points"], z["frame"].astype(np.int64), z["laser"].astype(np.int64), z["frame_time"].astype(float), [str(n) for n in z["names"]]
    rows = pg._as_rows(pg.read_trajectory(d / "track/trajectory.csv")); cal = scan_calibration(json.loads((d / "track/report.json").read_bytes()), rec); B = float(cal.stereo.baseline)
    good = np.array([r[1] for r in rows if r[2]]); near = np.abs(good[np.clip(np.searchsorted(good, ft), 1, len(good) - 1)] - ft); near = np.minimum(near, np.abs(good[np.clip(np.searchsorted(good, ft), 1, len(good) - 1) - 1] - ft)); k = near[fr] < .02; W, fr, la = W[k], fr[k], la[k]
    ids = sorted(np.unique(la).tolist()); T = frame_poses(rows, ft); P = to_camera(W, fr, T); cal_pl = planes_of(P, la); eyes = {s: np.array([B, 0., 0.]) for s in ids if names[s] in cal.lasers and measuring_camera(cal.lasers[names[s]], B) == "right"}
    print(f"{d.parent.name}: {len(rows)} frames, {np.ptp(ft):.0f} s, {len(P)} laser points, baseline {B:.2f} mm, recording {'found' if have else 'NOT found'}", flush=True)
    given = {int(r[0]): np.asarray(r[3], float) for r in pg.read_trajectory(d / "straighten/trajectory.csv") if r[2]} if (d / "straighten/trajectory.csv").is_file() else {int(r[0]): np.asarray(r[3], float) for r in rows if r[2]}
    if have:
        runs = []
        for name, p in (("today", pg.StraightenParams()), ("stretch", pg.stretch_params())):
            ctx = {}; po, r = pg._straighten_loops(rec, cal, rows, params=p, ctx=ctx); runs.append((po, r, ctx.get("loops"))); print(f"  {name}: {r['reason']}, {r['loops_accepted']} places, {time.time() - t0:.0f} s", flush=True)
        start, places, scale = J.starting_point(*runs)
    else: start, places, scale = given, [], 1.0
    half = J.fold_of(fr, ft, 2.); F = [fit(P, fr, ft, la, rows, start, places, eyes, scale=scale, use=u) for u in (half == 0, half == 1, None)]
    if any(f[0] is None for f in F): raise SystemExit(f"not solved: {[f[2]['reason'] for f in F]}")
    R = None
    if have:
        a, n, zs, tm = read_uprights(rec, cal, ft); idn = np.array([names.index(x) if x in names else -1 for x in n], dtype=int); k = np.isin(idn, ids); R = (a[k], idn[k], zs[k], tm[k])
    two = Two(P, [cut(P, la, f[1], eyes) for f in F[:2]], fr, ft, la, rows, [f[0] for f in F[:2]]); yes, why, nums = may_use(P, la, eyes, F[:2], F[2], two, None if R is None else R[:3]); dbt = [doubt(P, la, f[2], ids, eyes) for f in F]
    Q = [cut(P, la, f[1], eyes) for f in F]; mv = [along(P, q, la, eyes) for q in Q]
    print("sheet        | seen from | points   | moved, median (10..90 %) mm: half 0, half 1, all        | rms halves differ | doubt half 0, 1, all | stereo minus sheet at 250 before > after")
    for s in ids:
        q = la == s; w = lambda v: "%+.2f (%+.2f..%+.2f)" % (np.median(v[q]), *np.percentile(v[q], [10, 90])); r = nums.get(s, {}).get("read")  # noqa: E731
        print(f"{names[s]:12s} | {'right' if s in eyes else 'left ':5s}     | {q.sum():8d} | {w(mv[0])}  {w(mv[1])}  {w(mv[2])} | {np.sqrt(np.mean((mv[0] - mv[1])[q] ** 2)):.2f} | " + " ".join(f"{x[0][s]:.2f}" for x in dbt) + (" | %+.2f > %+.2f" % r if r else " | -"))
    print("doubt of a shift all sheets share:", " ".join("%.2f" % x[1] for x in dbt), "mm")
    if not two.why: g = two.rep; print(f"unseen points, as calibrated > corrected: near {g['near_mm']}, p90 {g['near_p90_mm']}, one sheet {[h['same_sheet'] for h in g['halves']]}, blocks worse {len(g['blocks_worse_at_s'])} of {len(g['blocks'])}: {g['reason']}")
    b = (json.loads((d / "track/report.json").read_bytes()).get("self_calibration") or {}); c = b.get("corrections") or {}
    print("the scan's own mending before the track:", f"used {b.get('used')}, lines {b.get('lines')}, camera across {c.get('camera_across_px')} px, sheets " + " ".join(f"{n} {v['shift_mm']:+.2f} mm / {v['tilt_deg']:.2f} deg" for n, v in (c.get("sheets") or {}).items()) if b else "none in the report")
    if R is not None:
        g = [v["read"][1] for v in nums.values() if "read" in v]; f_ = float(cal.stereo.K_rect[0, 0])
        if g: print(f"with the corrected sheets the upright lines close only if the cameras' depth moves by {-np.mean(g):+.2f} mm at 250 (+ farther), {np.mean(g) * f_ * B / 62500.:+.2f} px of disparity")
        print("is a line's middle pulled where the surface leans across it? (px per unit lean; 0.3 px or more would by itself make the fit move all sheets by about 0.6 mm)")
        pull(R[0], R[1], R[3], R[2], cal_pl, eyes, lean(R[0], R[3], P, fr, ft, la, rows, F[2][0]), float(cal.stereo.K_rect[0, 0]), B, "")
    common = compare_common(P, fr, ft, la, rows, start, places, eyes, scale); say_common("one common error (Z^0, Z^1, Z^2) against free sheets; raw = as calibrated on the free fit's path", common, dict(enumerate(names)))
    print("ANSWER:", "use the corrected planes" if yes else "as calibrated (" + ", ".join(why) + ")")
    Tj, Tg = frame_poses(rows, ft, F[2][0]), frame_poses(rows, ft, given); pl = lambda x: np.array([[*x[s][0], x[s][1]] for s in ids])  # noqa: E731
    np.savez(out, names=np.array([names[s] for s in ids]), laser=np.searchsorted(ids, la).astype(np.uint8), frame=fr, frame_time=ft, path=Tj, given=Tg, camera=P.astype(np.float32), camera_new=Q[2].astype(np.float32), raw=place(P, fr, Tj).astype(np.float32), new=place(Q[2], fr, Tj).astype(np.float32),
             raw_given=place(P, fr, Tg).astype(np.float32), new_given=place(Q[2], fr, Tg).astype(np.float32), planes_cal=pl(cal_pl), planes_half0=pl(F[0][1]), planes_half1=pl(F[1][1]), planes_all=pl(F[2][1]), doubt=np.array([[x[0][s] for s in ids] for x in dbt]),
             reading=np.array([[ids.index(s), *v["read"]] for s, v in nums.items() if "read" in v]), common=np.array(json.dumps(common, default=float)), answer=np.array("use" if yes else ",".join(why)))
    print(f"wrote {out}, {time.time() - t0:.0f} s")
