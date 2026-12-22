"""Make mesh finds its place again after a blind stretch (``FusionParams.relock_search_every``; 2026-12-22).

The owner's 489 s engine scan: Make mesh tracked every frame for 205 s, the scanner came too close for about 11 s (two
thirds of the view nearer than the depth range), and the offline pass then stayed lost for the remaining 284 s, although
the part was back in view and the live tracker re-locked at once. A lost frame is registered from one start only: the
last good pose turned by the gyro, with no translation (``MarkerlessTracker.track``, "gyro_reloc"); the scanner had
moved on by more than ICP reaches (about 20 mm), so every later frame failed (``few_inliers``, later
``model_not_visible``) and nothing is logged for a failed relocalisation.

The scene: a plane with a sphere and five boxes (a part with corners on every side), 640x400 depth at 30 frames a
second, the gyro's rotation on every frame. The scanner tracks for 2 s, comes too close while it moves on by 110 mm (no
depth in range), draws back at that place and scans on there for 5 s, never nearer than 70 mm to where it was lost.
Open3D tracking model on the processor, the pipeline's tracking settings (2 mm voxels, gyro 0.02 deg).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs import geometry as G  # noqa: E402
from ohs.track import markerless as M  # noqa: E402
from ohs.track.markerless import FusionParams, MarkerlessTracker  # noqa: E402

W, H, FX = 640, 400, 360.0
K = np.array([[FX, 0, W / 2 - 0.5], [0, FX, H / 2 - 0.5], [0, 0, 1.0]])
FPS = 30.0
PLANE_HALF = 320.0
SPHERE = (np.array([0.0, 0.0, 40.0]), 40.0)
BOXES = [
    (np.array([45.0, -60.0, 0.0]), np.array([85.0, -20.0, 30.0])),
    (np.array([-130.0, -90.0, 0.0]), np.array([-80.0, -50.0, 55.0])),
    (np.array([-60.0, 60.0, 0.0]), np.array([-10.0, 120.0, 25.0])),
    (np.array([120.0, 40.0, 0.0]), np.array([170.0, 70.0, 45.0])),
    (np.array([200.0, -110.0, 0.0]), np.array([240.0, -40.0, 35.0])),
]
DEPTH_RANGE = (150.0, 450.0)


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera-to-scene pose with OpenCV axes (x right, y down, z forward), scene up = +z."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return G.make_se3(np.stack([x, y, z], axis=1), eye)


def render_depth(T_sc: np.ndarray, rng: np.random.Generator | None = None, noise_mm: float = 0.25) -> np.ndarray:
    """Depth (mm, float32, 0 = invalid) of the scene from ``T_sc``: the stereo matcher's 150-450 mm range, noise
    growing with the square of the depth, matching holes."""
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(us - K[0, 2]) / FX, (vs - K[1, 2]) / FX, np.ones_like(us)], -1).reshape(-1, 3)
    d = rays @ T_sc[:3, :3].T
    o = T_sc[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hit = -o[2] / d[:, 2]
        hit = o + t_hit[:, None] * d
        t_hit[~(t_hit > 0) | (np.abs(hit[:, 0]) > PLANE_HALF) | (np.abs(hit[:, 1]) > PLANE_HALF)] = np.inf
        c, r = SPHERE
        oc = o - c
        b = d @ oc
        a = np.einsum("ij,ij->i", d, d)
        disc = b * b - a * (oc @ oc - r ** 2)
        t_s = (-b - np.sqrt(np.maximum(disc, 0.0))) / a
        t_s[(disc < 0) | (t_s <= 0)] = np.inf
        t_hit = np.minimum(t_hit, t_s)
        for lo, hi in BOXES:
            t1, t2 = (lo - o) / d, (hi - o) / d
            t_near = np.nanmax(np.minimum(t1, t2), axis=1)
            t_far = np.nanmin(np.maximum(t1, t2), axis=1)
            t_hit = np.minimum(t_hit, np.where((t_far >= t_near) & (t_near > 0), t_near, np.inf))
    z = t_hit.reshape(H, W)
    z[~np.isfinite(z)] = 0.0
    if rng is not None:
        z = z + (z > 0) * rng.normal(size=z.shape) * noise_mm * (z / 250.0) ** 2
        for _ in range(30):
            x0, y0 = rng.integers(0, W), rng.integers(0, H)
            sx, sy = rng.integers(3, 20, size=2)
            z[y0:y0 + sy, x0:x0 + sx] = 0.0
    z[(z < DEPTH_RANGE[0]) | (z > DEPTH_RANGE[1])] = 0.0
    return z.astype(np.float32)


# the path (seconds): tracked, too close while moving on, drawn back at the new place, scanning on there
T_TRACK, T_NEAR, T_BACK, T_END = 2.0, 4.5, 5.0, 10.0
EYE_H = 250.0  # height of the eye over the plane while scanning (the view's middle about 290 mm away)
NEAR_H = 95.0  # ... while too close: everything in view nearer than 150 mm
MOVE = np.array([110.0, 0.0, 0.0])  # how far the hand moves on while it is too close


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def true_pose(t: float) -> np.ndarray:
    """The scanner's pose at ``t`` (scene frame)."""
    base = np.array([-60.0, -150.0, 0.0])
    if t <= T_TRACK:  # 2 s along the part, 30 mm/s
        off = np.array([30.0 * t, 0.0, 0.0])
        h = EYE_H
    elif t <= T_NEAR:  # down to too close, on along x, still too close
        s = (t - T_TRACK) / (T_NEAR - T_TRACK)
        off = np.array([60.0, 0.0, 0.0]) + MOVE * _smooth(s)
        h = EYE_H + (NEAR_H - EYE_H) * _smooth(min(1.0, 3.0 * s))
    elif t <= T_BACK:  # drawn back where it now is
        s = (t - T_NEAR) / (T_BACK - T_NEAR)
        off = np.array([60.0, 0.0, 0.0]) + MOVE
        h = NEAR_H + (EYE_H - NEAR_H) * _smooth(s)
    else:  # scanning on there: a slow loop of 25 mm
        a = 2 * np.pi * (t - T_BACK) / 4.0
        off = np.array([60.0, 0.0, 0.0]) + MOVE + np.array([25.0 * np.sin(a), 20.0 * (1 - np.cos(a)), 0.0])
        h = EYE_H
    eye = base + off + np.array([0.0, 0.0, h])
    target = base + off + np.array([0.0, 150.0, 0.0])
    return look_at(eye, target)


BLIND_FROM = T_TRACK + 0.2  # the view nearer than the depth range from here to T_NEAR ...
BLIND_ROWS = 0.05  # ... depth left in a band of this share of the rows (the far edge of the view)


def blind(d: np.ndarray, t: float) -> np.ndarray:
    """The frame's depth at ``t``: while too close, only the band of the view's far edge still in range."""
    if not BLIND_FROM < t <= T_NEAR:
        return d
    out = np.zeros_like(d)
    n = int(round(BLIND_ROWS * d.shape[0]))
    out[:n] = d[:n]
    return out


def make_tracker(**kw) -> MarkerlessTracker:
    """The pipeline's Make mesh tracking model on the processor: 2 mm voxels, gyro 0.02 deg, the CPU path's velocity
    guard and weight threshold (``ohs.app.pipeline``, "The CPU path's defaults")."""
    from ohs.app.pipeline import CPU_RAYCAST_WEIGHT_THRESHOLD, default_fusion_params

    fp = replace(default_fusion_params(1.0), voxel_mm=2.0, model_backend="open3d", device="cpu",
                 velocity_max_accel=M.VELOCITY_MAX_ACCEL, raycast_weight_threshold=CPU_RAYCAST_WEIGHT_THRESHOLD, **kw)
    return MarkerlessTracker(K, (W, H), fp)


def run_scan(tr: MarkerlessTracker, seed: int = 0, end: float = T_END, step: int = 1) -> list[dict]:
    """The scan through ``tr`` (every ``step``-th frame): per frame its time, phase, ok, reason, the error of its pose
    against the truth (mm, deg; the world is the first frame's camera) and the tracker's info."""
    rng = np.random.default_rng(seed)
    n = int(round(end * FPS))
    T0 = true_pose(0.0)
    rows, T_prev = [], None
    for k in range(0, n + 1, step):
        t = k / FPS
        T = true_pose(t)
        R_prior = None if T_prev is None else T_prev[:3, :3].T @ T[:3, :3]
        r = tr.track(blind(render_depth(T, rng), t), None, t, R_prior)
        T_prev = T
        truth = G.invert_se3(T0) @ T
        err = G.pose_error(r.T_wc, truth) if r.ok else (None, None)
        phase = ("track" if t <= T_TRACK else "near" if t <= T_NEAR else "back" if t <= T_BACK else "again")
        rows.append(dict(t=t, phase=phase, ok=bool(r.ok), reason=r.info.get("reason"), err_deg=err[0],
                         err_mm=err[1], info=r.info))
    return rows



# the search's setting where the tracker has it ({} on a tracker without it: the guard test then shows today's): every
# 5th lost frame at the tests' 15 frames a second, the third of a second Make mesh's 10 is at its 30 frames a second
SEARCH = {"relock_search_every": 5} if hasattr(FusionParams(), "relock_search_every") else {}
GUARD_MOVE = np.array([150.0, 0.0, 0.0])  # the guard's hand moves on 150 mm while too close ...
GUARD_STEP = 2  # ... and every 2nd frame is tracked (15 a second: the test's time)
BACK_WITHIN_S = 1.0  # tracked again at most this long after the scanner is back at its distance (T_BACK)
PATH_MM, PATH_DEG = 3.0, 1.0  # every tracked frame's pose against the truth


def _summary(rows: list[dict]) -> list:
    return [(round(r["t"], 3), r["ok"], r["reason"], r["info"].get("candidate"),
             None if r["err_mm"] is None else round(r["err_mm"], 1)) for r in rows if r["t"] > BLIND_FROM]


def test_after_a_blind_stretch_the_scan_finds_its_place_again(monkeypatch):
    """The guard. Without the search the tracker re-locks from its own start 130 mm off (fitness 0.40), tracks a few
    frames there and fuses them, and is then lost to the end of the scan beside the copy it made (``low_fitness``).
    With it: the wrong re-lock is refused, the place is found (on 3 frames in a row, with no rival) within 1 s of the
    scanner being back at its distance, nearly every later frame is tracked, and every tracked frame, before and after,
    lies within 3 mm and 1 deg of the truth."""
    monkeypatch.setitem(globals(), "MOVE", GUARD_MOVE)
    tr = make_tracker(**SEARCH)
    try:
        rows = run_scan(tr, step=GUARD_STEP)
    finally:
        tr.close()
    assert all(r["ok"] for r in rows if r["phase"] == "track")
    bad = [(r["t"], round(r["err_mm"], 1), round(r["err_deg"], 2)) for r in rows
           if r["ok"] and (r["err_mm"] > PATH_MM or r["err_deg"] > PATH_DEG)]
    assert not bad, ("tracked at a wrong place", bad, _summary(rows))
    later = [r for r in rows if r["t"] > T_NEAR]
    first = next((r for r in later if r["ok"]), None)
    assert first is not None, ("lost to the end", _summary(rows))
    assert first["t"] <= T_BACK + BACK_WITHIN_S, _summary(rows)
    after = [r for r in later if r["t"] >= first["t"]]
    assert sum(r["ok"] for r in after) >= 0.95 * len(after), _summary(rows)
    assert rows[-1]["ok"]


def _seeded(n_lost: int, **kw):
    """A tracker with the search, 6 frames tracked still at the scan's start, then ``n_lost`` frames whose
    registration fails (low fitness: frames with depth): returns (tracker, rng, time of the next frame)."""
    rng = np.random.default_rng(5)
    tr = make_tracker(**SEARCH, **kw)
    T = true_pose(0.0)
    for k in range(6):
        assert tr.track(render_depth(T, rng), None, k / FPS, np.eye(3) if k else None).ok
    icp = tr._icp

    def weak(src, view, *a, **k2):
        out = icp(src, view, *a, **k2)
        out.fitness = 0.05
        return out

    tr._icp = weak
    for k in range(6, 6 + n_lost):
        r = tr.track(render_depth(T, rng), None, k / FPS, np.eye(3))
        assert not r.ok and r.info["reason"] == "low_fitness"
    tr._icp = icp
    return tr, rng, (6 + n_lost) / FPS


def _into_seen_space(tr: MarkerlessTracker, dz: float = -25.0, fitness: float = 0.65) -> None:
    """ICP stood in for: every registration, from whatever start, moves the frame ``dz`` mm along its view (toward
    the camera: its surfaces into the space the model saw empty) from where ICP itself put it."""
    icp = tr._icp

    def fake(src, view, *a, **kw):
        out = icp(src, view, *a, **kw)
        out.T_delta = out.T_delta @ G.make_se3(np.eye(3), np.array([0.0, 0.0, dz]))
        out.fitness = fitness
        return out

    tr._icp = fake


def test_a_relock_at_a_wrong_place_after_a_long_loss_is_still_refused():
    """After 10 lost frames, every registration (the frame's own start and every start the search tries) is put
    25 mm into the space the model saw empty, at a strong fitness that passes every gate of today's tracker: refused
    ("relock_contradicts"), nothing fused, still lost. Without the search today's tracker takes it."""
    tr, rng, t = _seeded(10)
    try:
        n0 = tr.n_integrated
        _into_seen_space(tr)
        r = tr.track(render_depth(true_pose(0.0), rng), None, t, np.eye(3))
        rs = r.info.get("relock_search")
        assert not r.ok and r.info["reason"] == "relock_contradicts", (r.ok, r.info.get("reason"), rs)
        assert rs["tried"][0]["offset_mm"] == "own start" and rs["tried"][0]["empty_frac"] > 0.03, rs
        assert tr.n_integrated == n0 and tr.is_lost
    finally:
        tr.close()


def test_two_places_that_fit_alike_after_a_long_loss_are_refused(monkeypatch):
    """The part replaced by a row of identical boxes (pitch 50 mm). After 12 lost frames the scanner is one pitch along
    the row from where it was lost: the place it is at and the copy at the prediction fit alike, and the search
    registers both. Over the next 6 frames none is tracked and nothing is fused: each is refused ("relock_unsure",
    while a place is confirmed or between searches), and on at least one the search itself refused 2 places that fit
    alike (why "relock_unsure"). Today's tracker takes the copy on the first frame."""
    monkeypatch.setitem(globals(), "SPHERE", (np.array([0.0, 0.0, -2000.0]), 1.0))
    monkeypatch.setitem(globals(), "BOXES", [(np.array([-300.0 + 50.0 * i, -60.0, 0.0]),
                                              np.array([-275.0 + 50.0 * i, 160.0, 30.0])) for i in range(13)])
    rng = np.random.default_rng(5)
    tr = make_tracker(**SEARCH)
    T0 = true_pose(0.0)
    try:
        for k in range(6):
            assert tr.track(render_depth(T0, rng), None, k / FPS, np.eye(3) if k else None).ok
        for k in range(6, 18):  # 12 frames lost: no depth (the row's far band still tracks, so not blind())
            assert not tr.track(np.zeros((H, W), np.float32), None, k / FPS, np.eye(3)).ok
        n0 = tr.n_integrated
        T = T0.copy()
        T[:3, 3] += np.array([50.0, 0.0, 0.0])
        whys = []
        for k in range(18, 24):
            r = tr.track(render_depth(T, rng), None, k / FPS, np.eye(3))
            rs = r.info.get("relock_search")
            assert rs is not None, r.info  # the search (or its hold) answered every frame
            assert not r.ok and r.info["reason"] == "relock_unsure", (k, r.ok, r.info.get("reason"), rs)
            whys.append(rs.get("why"))
        assert whys[0] in ("relock_unsure", "confirming") and "relock_unsure" in whys, whys
        assert tr.n_integrated == n0 and tr.is_lost
    finally:
        tr.close()


def _wall(rng: np.random.Generator) -> np.ndarray:
    """Depth of a wall turned 45 deg to the view, 300 mm off at the middle row: none of the model in it."""
    vs = np.mgrid[0:H, 0:W][0].astype(np.float64)
    with np.errstate(divide="ignore"):
        z = 300.0 / (1.0 - (vs - K[1, 2]) / FX)
    z = z + rng.normal(size=z.shape) * 0.25 * (z / 250.0) ** 2
    z[~np.isfinite(z) | (z < DEPTH_RANGE[0]) | (z > DEPTH_RANGE[1])] = 0.0
    return z.astype(np.float32)


def test_after_a_long_stretch_with_none_of_the_part_in_view_the_scan_comes_back_within_a_second():
    """6 still frames, then 8 s (15 frames a second) of a wall with none of the model in it, then the view 100 mm on
    from the last good pose. While nothing scores, no start is registered ("low score"), and once the loss is 5 s old
    the searches come one a second (not every 5 frames); the scanner is tracked again within 1 s and 3 frames of being
    back, at the true place."""
    fps = 15.0
    rng = np.random.default_rng(8)
    tr = make_tracker(**SEARCH)
    T0 = true_pose(0.0)
    try:
        for k in range(6):
            assert tr.track(render_depth(T0, rng), None, k / fps, np.eye(3) if k else None).ok
        searched = []
        k = 6
        while k / fps <= 6 / fps + 8.0:
            r = tr.track(_wall(rng), None, k / fps, np.eye(3))
            assert not r.ok
            rs = r.info.get("relock_search")
            if rs is not None and "score" in rs:
                searched.append((k / fps, rs["score"], rs.get("why")))
            k += 1
        assert searched and all(why == "low score" for _, _, why in searched), searched
        late = [tt for tt, _, _ in searched if tt >= 6 / fps + 5.5]
        assert all(b - a >= 1.0 - 1e-6 for a, b in zip(late, late[1:])) and len(late) <= 3, late
        T = T0.copy()
        T[:3, 3] += T0[:3, :3] @ np.array([100.0, 0.0, 0.0])
        t_back, back = k / fps, None
        for j in range(30):
            r = tr.track(render_depth(T, rng), None, (k + j) / fps, np.eye(3))
            if r.ok:
                back = (k + j) / fps
                err = G.pose_error(r.T_wc, G.invert_se3(T0) @ T)
                assert err[1] <= PATH_MM and err[0] <= PATH_DEG, err
                break
        assert back is not None and back - t_back <= 1.0 + 3 / fps + 1e-6, (t_back, back)
    finally:
        tr.close()


def test_a_view_that_comes_back_turned_75_deg_is_still_searched(monkeypatch):
    """The guard's blind stretch with the view turned 75 deg about the vertical while blind (the gyro says so): much
    of what the scanner sees when it is back is surface the model never saw, and a search scores under 0.6 (0.59 here;
    frames with none of the model score 0.31 to 0.33). It still registers its starts (no "low score": the gate is
    RELOCK_SEARCH_SCORE_MIN, 0.45), and the scan is tracked again within 1 s of being back, at the true place."""
    base = true_pose

    def turned(t: float) -> np.ndarray:
        T = base(t)
        if t <= T_TRACK:
            return T
        a = np.radians(75.0 * _smooth((t - T_TRACK) / (T_NEAR - T_TRACK)))
        out = T.copy()
        out[:3, :3] = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
        return out

    monkeypatch.setitem(globals(), "true_pose", turned)
    monkeypatch.setitem(globals(), "MOVE", GUARD_MOVE)
    tr = make_tracker(**SEARCH)
    try:
        rows = run_scan(tr, step=GUARD_STEP)
    finally:
        tr.close()
    srch = [r["info"]["relock_search"] for r in rows if (r["info"].get("relock_search") or {}).get("offsets")]
    low = [s for s in srch if s.get("score") is not None and s["score"] < 0.6]
    assert low and all(s.get("why") != "low score" for s in low), [(s.get("score"), s.get("why")) for s in srch]
    wrong = [(r["t"], r["err_mm"], r["err_deg"]) for r in rows
             if r["ok"] and (r["err_mm"] > PATH_MM or r["err_deg"] > PATH_DEG)]
    assert not wrong, wrong
    back = next((r["t"] for r in rows if r["t"] > T_NEAR and r["ok"]), None)
    assert back is not None and back <= T_BACK + BACK_WITHIN_S + 1e-6, back


def test_a_short_loss_relocks_exactly_as_without_the_search():
    """Fewer lost frames than relock_search_every: the re-lock is today's, to the last bit, and no search runs."""
    out = []
    for kw in ({}, SEARCH):
        rng = np.random.default_rng(6)
        tr = make_tracker(**kw)
        try:
            T = true_pose(0.0)
            poses = [tr.track(render_depth(T, rng), None, k / FPS, np.eye(3) if k else None) for k in range(5)]
            for k in range(5, 9):  # 4 frames without depth
                assert not tr.track(np.zeros((H, W), np.float32), None, k / FPS, np.eye(3)).ok
            r = tr.track(render_depth(true_pose(0.2), rng), None, 9 / FPS, np.eye(3))
            assert r.ok and r.info["lost_frames"] == 4 and "relock_search" not in r.info
            out.append([p.T_wc for p in poses] + [r.T_wc])
        finally:
            tr.close()
    assert all(np.array_equal(a, b) for a, b in zip(*out))


def test_a_scan_that_never_loses_tracking_is_unchanged_bit_for_bit():
    """The scan's first 2 s (tracked throughout) with and without the search: the same poses to the last bit, the same
    model, and nothing of the search in any frame's info."""
    res = []
    for kw in ({}, SEARCH):
        tr = make_tracker(**kw)
        try:
            rows = run_scan(tr, end=T_TRACK, step=3)
            res.append(([r["info"]["T_pred"] for r in rows[1:]], tr.n_integrated, rows))
        finally:
            tr.close()
    (a, na, ra), (b, nb, rb) = res
    assert all(r["ok"] for r in ra + rb) and na == nb
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not any("relock_search" in r["info"] or "relock_search" in r["info"]["timings_ms"] for r in rb)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_bad_search_settings_are_refused(bad):
    assert SEARCH, "FusionParams has no relock_search_every"
    with pytest.raises(ValueError):
        FusionParams(relock_search_every=bad)


def test_the_search_is_off_by_default_and_on_in_make_mesh_only():
    """Off in FusionParams and in a FramePipeline unless asked (the live scan, and Make mesh unless ``[process]
    relock_search``); PipelineParams.relock_search=True puts it on the tracking model."""
    from ohs.app import pipeline as P
    from ohs.sim.nominal import nominal_calibration

    assert FusionParams().relock_search_every is None
    assert P.PipelineParams().relock_search is None
    with pytest.raises(ValueError):
        P.PipelineParams(relock_search="yes")
    for on, want in ((None, None), (False, None), (True, P.RELOCK_SEARCH_EVERY)):
        pipe = P.FramePipeline(nominal_calibration(), P.PipelineParams(scale=0.5, use_imu=False, near_depth="off",
                                                                       relock_search=on))
        try:
            assert pipe.track_fusion_params.relock_search_every == want
            assert pipe.fusion_params.relock_search_every is None  # the reconstruction model never tracks
        finally:
            pipe.close()


def test_make_meshs_report_says_the_search_was_on_and_what_it_did(tmp_path):
    """Make mesh runs without the search by default (2026-12-22, round 4: off until the brought-back stretch is shown
    to agree with the surface before it), and its report then says nothing of it. With ``ProcessParams.relock_search``
    (``[process] relock_search``) the report records the search as the tracking model ran it (``params.pipeline``; the
    reconstruction model's ``params.fusion`` does not list it) and its counts over the scan; PipelineParams.relock_search
    False keeps it off even then."""
    from ohs.app.pipeline import RELOCK_SEARCH_EVERY, PipelineParams
    from ohs.app.process import ProcessParams, process_recording
    from recordings import scan_recording

    rec = scan_recording(tmp_path / "rec", n_frames=6, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    default = process_recording(rec, tmp_path / "default", params=ProcessParams(export=("ply",)))
    assert "relock_search_every" not in default["params"]["pipeline"] and "relock_search" not in default
    rep = process_recording(rec, tmp_path / "on", params=ProcessParams(export=("ply",), relock_search=True))
    assert rep["params"]["pipeline"]["relock_search_every"] == RELOCK_SEARCH_EVERY
    assert "relock_search_every" not in rep["params"]["fusion"]
    assert rep["relock_search"] == {"searches": 0, "rechecks": 0, "found": 0, "unsure": 0, "contradicts": 0,
                                    "between": 0}
    off = process_recording(rec, tmp_path / "off", params=ProcessParams(export=("ply",), relock_search=True,
                                                                        pipeline=PipelineParams(relock_search=False)))
    assert "relock_search_every" not in off["params"]["pipeline"] and "relock_search" not in off
