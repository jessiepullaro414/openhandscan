"""A search after a long loss never takes a look-alike place (``FusionParams.relock_search_every``; review of 2026-12-22).

Parts the owner scans repeat themselves: a row of bolts or fins, a bolt circle, a pulley's spokes. A copy of the shape
one pitch along, or one pitch turned, fits a frame as well as the true place, and the free-space test cannot tell them
apart (a copy one pitch off puts 0 to 2.5 % of the points in seen-empty space). The review found the first version of
the search taking such a copy in four runs out of four, and tracking on it to the end: a place refused as "two places
fit alike" on one frame was taken a frame later when noise moved the rival past the margin, the starts it tried lay
within 60 to 80 mm of each other while its reach is 160 mm, and no start was ever turned.

Here: the scene of ``test_track_relock_search`` with its part replaced by a row of identical boxes (pitch 50 mm and
80 mm; the hand moves on 50, 75, 100 and 120 mm while too close, so the scanner comes back exactly one pitch off, half a
pitch off, or two), and a ring of identical bosses seen from above its centre with the gyro off by one pitch of the
ring (a turned copy fits exactly). The tracker may stay lost, or find the true place; it may never track a frame at a
wrong one. (A frame one pitch along the row, refused as two places that fit alike: ``test_track_relock_search``.)

The second review (round 2) found the confirmed search still taking a copy on the 50 mm row after 3 s to 4 s of
refusals: every search was a fresh draw, and once one had a single clear place, its re-checks had nothing to compare
it with. The rows now run the whole scan (to 10 s, about 20 searches), with more than one noise seed.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

import test_track_relock_search as S  # noqa: E402

from ohs import geometry as G  # noqa: E402

def _row(monkeypatch, pitch: float, width: float) -> None:
    """The test scene's part replaced by a row of identical boxes along x over the whole plane (the review's scene:
    the plate's edges are what holds the tracked frames along the row)."""
    monkeypatch.setattr(S, "SPHERE", (np.array([0.0, 0.0, -2000.0]), 1.0))
    monkeypatch.setattr(S, "BOXES", [(np.array([-300.0 + pitch * i, -60.0, 0.0]),
                                      np.array([-300.0 + pitch * i + width, 160.0, 30.0]))
                                     for i in range(int(600 // pitch) + 1)])


def _wrong(rows: list[dict]) -> list:
    return [(round(r["t"], 3), round(r["err_mm"], 1), round(r["err_deg"], 2), r["info"].get("candidate"))
            for r in rows if r["ok"] and (r["err_mm"] > S.PATH_MM or r["err_deg"] > S.PATH_DEG)]


@pytest.mark.parametrize("pitch,width,move,seed", [
    (50.0, 25.0, 75.0, 0), (50.0, 25.0, 75.0, 1),  # half a pitch off
    (50.0, 25.0, 50.0, 0), (50.0, 25.0, 50.0, 2),  # exactly one pitch off
    (50.0, 25.0, 100.0, 0), (80.0, 40.0, 120.0, 0)])
def test_a_row_of_identical_boxes_never_gives_a_wrong_place(monkeypatch, pitch, width, move, seed):
    """The blind stretch over a row of identical boxes (15 frames a second), the whole scan: every tracked frame,
    before the loss and after it, within 3 mm and 1 deg of the truth. Staying lost is allowed: on a repeating row the
    frame alone cannot say which copy it sees."""
    _row(monkeypatch, pitch, width)
    monkeypatch.setattr(S, "MOVE", np.array([move, 0.0, 0.0]))
    tr = S.make_tracker(**S.SEARCH)
    try:
        rows = S.run_scan(tr, seed=seed, step=S.GUARD_STEP)
    finally:
        tr.close()
    assert all(r["ok"] for r in rows if r["phase"] == "track")
    assert not _wrong(rows), ("tracked at a wrong place", _wrong(rows), S._summary(rows))


# a ring of identical bosses round the scene's origin, seen from straight above its centre
RING_N, RING_R, BOSS_R = 90, 120.0, 3.5  # 90 bosses: one pitch is 4 deg (the search's smallest turn)
RING_PITCH_DEG = 360.0 / RING_N
RING_EYE = np.array([0.0, 0.0, 281.3])


def _rx(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])


def _rz(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


# the camera straight above the ring's centre, looking down tilted 8 deg (the plate not square to the view)
RING_R_WC = _rx(8.0) @ np.diag([1.0, -1.0, -1.0])


def _ring_depth() -> np.ndarray:
    """Depth (mm, noiseless) of the plane and the ring from :data:`RING_EYE` (:data:`RING_R_WC`)."""
    T = G.make_se3(RING_R_WC, RING_EYE)
    vs, us = np.mgrid[0:S.H, 0:S.W].astype(np.float64)
    d = np.stack([(us - S.K[0, 2]) / S.FX, (vs - S.K[1, 2]) / S.FX, np.ones_like(us)], -1).reshape(-1, 3) @ T[:3, :3].T
    o = T[:3, 3]
    t_hit = -o[2] / d[:, 2]  # the plane z = 0 (wider than the view)
    a = np.einsum("ij,ij->i", d, d)
    ang = 2 * np.pi * np.arange(RING_N) / RING_N
    C = np.stack([RING_R * np.cos(ang), RING_R * np.sin(ang), np.full(RING_N, 0.5 * BOSS_R)], -1)
    hit = o + t_hit[:, None] * d  # the bosses only near the ring: test the rays that meet the plane there
    near = np.flatnonzero(np.abs(np.linalg.norm(hit[:, :2], axis=1) - RING_R) < 3 * BOSS_R)
    for c in C:
        oc = o - c
        b = d[near] @ oc
        disc = b * b - a[near] * (oc @ oc - BOSS_R ** 2)
        ts = (-b - np.sqrt(np.maximum(disc, 0.0))) / a[near]
        ts[(disc < 0) | (ts <= 0)] = np.inf
        t_hit[near] = np.minimum(t_hit[near], ts)
    z = t_hit.reshape(S.H, S.W)
    z[(z < S.DEPTH_RANGE[0]) | (z > S.DEPTH_RANGE[1])] = 0.0
    return z


def _noisy(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    z = z + (z > 0) * rng.normal(size=z.shape) * 0.25 * (z / 250.0) ** 2
    for _ in range(30):
        x0, y0 = rng.integers(0, S.W), rng.integers(0, S.H)
        sx, sy = rng.integers(3, 20, size=2)
        z[y0:y0 + sy, x0:x0 + sx] = 0.0
    return z.astype(np.float32)


def test_a_ring_of_bosses_with_the_gyro_off_by_one_pitch_never_gives_a_wrong_place():
    """The scanner held still over a ring of 90 identical bosses (one pitch: 4 deg) is lost for 12 frames, then the
    gyro reports a turn of one pitch about the ring's axis that did not happen. From the gyro's rotation the ring's
    turned copy fits as well as the true place does; today's re-lock takes it. Over the next 40 frames nothing may be
    tracked at a wrong place: the true place, turned back by the gyro's possible drift, fits alike."""
    rng = np.random.default_rng(7)
    z = _ring_depth()
    tr = S.make_tracker(**S.SEARCH)
    try:
        for k in range(6):
            assert tr.track(_noisy(z, rng), None, k / S.FPS, np.eye(3) if k else None).ok
        icp = tr._icp

        def weak(src, view, *a, **kw):
            out = icp(src, view, *a, **kw)
            out.fitness = 0.05
            return out

        tr._icp = weak
        for k in range(6, 18):
            assert not tr.track(_noisy(z, rng), None, k / S.FPS, np.eye(3)).ok
        tr._icp = icp
        # one pitch about the ring's axis (through the camera: it is straight above the centre), in camera axes
        turn = RING_R_WC.T @ _rz(RING_PITCH_DEG) @ RING_R_WC
        rows = []
        for k in range(18, 58):
            r = tr.track(_noisy(z, rng), None, k / S.FPS, turn if k == 18 else np.eye(3))
            err = G.pose_error(r.T_wc, np.eye(4)) if r.ok else (None, None)
            rows.append((k, r.ok, r.info.get("reason"), r.info.get("candidate"),
                         None if err[1] is None else (round(err[1], 1), round(err[0], 2))))
    finally:
        tr.close()
    wrong = [x for x in rows if x[1] and (x[4][0] > S.PATH_MM or x[4][1] > S.PATH_DEG)]
    assert not wrong, ("tracked at a wrong place", wrong, rows)
