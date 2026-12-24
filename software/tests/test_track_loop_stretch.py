"""Straighten's second way of lining up the passes: stretches of frames instead of single ones (``ohs.track.posegraph``,
"Stretches"; off by default, the start of ``ohs.track.joint_align``).

No pictures are rendered: the depth comes from a formula at the true poses, so every number below has a known truth.

* Patchy depth (3 % of the picture, other places in every frame, out of the 15 % of the surface that show anything, as on
  bare metal): the single frames refuse every place, the stretches close them and the passes then lie within 0.1 mm of each other; the report says per place how far
  apart in time it is, how many points and frames each side had and which side was short.
* The two faces of a thin plate never meet: points facing away from the keyframe's camera do not enter its cloud, and a
  stretch above the plate does not match one below it.
* A stretch ends at a lost frame, at a gap in the recording, at a jump and at its limits.
* A share of the places is kept for pairs far apart in time.
* By default nothing of this runs; a cancel in the middle of a stretch stops the step.
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs.geometry import invert_se3, make_se3, so3_exp  # noqa: E402
from ohs.sim.nominal import nominal_calibration  # noqa: E402
from ohs.sim.trajectory import add_drift  # noqa: E402
from ohs.track import posegraph as pg  # noqa: E402

DOWN = np.diag([1.0, -1.0, -1.0])
CALIB = nominal_calibration((640, 400))
FPS = 30.0


def bumps(x, y):
    return 7.0 * np.sin(x / 19.0) * np.cos(y / 23.0) + 4.0 * np.sin((x + 2.0 * y) / 17.0)


def depth_of(T: np.ndarray, rays: np.ndarray, height) -> np.ndarray:
    """Depth (mm) of the surface z = height(x, y) along the camera's rays (z = 1 in the camera's frame)."""
    d = rays @ T[:3, :3].T
    z = np.full(rays.shape[:2], 250.0)
    for _ in range(12):
        X = T[:3, 3] + d * z[..., None]
        z = z - (X[..., 2] - height(X[..., 0], X[..., 1])) / d[..., 2]
    return z


@pytest.fixture
def scan(monkeypatch):
    """A recording that is only poses: 16 s to and fro over the bumps; ``share`` of each frame's depth is there."""
    n = 480
    t = 100.0 + np.arange(n) / FPS
    s = np.arange(n) / FPS
    raw = np.stack([make_se3(so3_exp([0.12 * math.sin(0.9 * q), 0.12 * math.cos(1.3 * q), 0.0]) @ DOWN,
                             [70.0 * math.sin(math.pi * q / 4.0), 6.0 * math.sin(0.8 * q), 250.0]) for q in s])
    T = np.stack([invert_se3(raw[0]) @ A for A in raw])  # the world is the first camera's frame, as in trajectory.csv
    env = SimpleNamespace(T=T, t=t, share=1.0, read=[], height=bumps)

    class Reader:
        indices = list(range(n))
        meta = {"image_size": [640, 400]}

        def __init__(self, _path=None):
            pass

        def __len__(self):
            return n

        def ground_truth_poses(self):
            return {k: T[k] for k in range(n)}

    def grid(self):
        if not hasattr(self, "_all_rays"):
            w, h = self.rectifier.image_size
            v, u = np.mgrid[0:h, 0:w]
            y = (v - self.K[1, 2]) / self.K[1, 1]
            x = (u - self.K[0, 2]) / self.K[0, 0]
            self._all_rays = np.stack([x, y, np.ones_like(x)], axis=-1)
        return self._all_rays

    def read(self, pos):
        env.read.append(pos)
        return pos, None

    def depth(self, pos, _right):
        d = depth_of(raw[pos], grid(self), env.height)
        if env.share < 1.0:
            X = raw[pos][:3, 3] + (grid(self) @ raw[pos][:3, :3].T) * d[..., None]
            i, j = (np.floor(X[..., k] / 10.0).astype(int) % 64 for k in (0, 1))
            some = np.random.default_rng(7).random((64, 64)) < 0.15  # the spots of the metal that show anything at all
            now = np.random.default_rng(1000 + pos).random((64, 64)) < env.share / 0.15  # ... and those this frame got
            d = np.where((some & now)[i, j], d, 0.0)
        return d.astype(np.float32)

    import ohs.io.recording as rec

    monkeypatch.setattr(rec, "RecordingReader", Reader)
    monkeypatch.setattr(pg.KeyframeClouds, "_read", read)
    monkeypatch.setattr(pg.KeyframeClouds, "_depth_of", depth)
    env.Reader = Reader
    env.rows = lambda P: [(k, float(t[k]), True, P[k]) for k in range(n)]
    return env


def test_patchy_depth_is_closed_by_stretches_and_refused_by_single_frames(scan):
    scan.share = 0.03
    # 0.01 deg and 0.04 mm a frame, a random walk. With twice that the same places close to 0.15 mm (from 0.84): the
    # drift inside a stretch blurs it
    rows = scan.rows(add_drift(scan.T, 0.01, 0.04, 1))
    poses, today = pg.straighten_trajectory("x", CALIB, rows)
    assert today["reason"] == "not_verified" and today["loops_accepted"] == 0 and today["loop_candidates"] >= 3
    assert all(np.array_equal(poses[r[0]], r[3]) for r in rows)
    assert {c["short"] for c in today["candidates"]} <= {"first", "second", "both"}
    assert all(c["from_frames"] == [1, 1] and min(c["points"]) < 1000 for c in today["candidates"])

    _, rep = pg.straighten_trajectory("x", CALIB, rows, params=pg.stretch_params())
    gap = rep["ground_truth"]["revisits"]
    print("METRICS", rep["reason"], rep["loops_accepted"], "of", rep["loop_candidates"], gap["before"].get("gap_mm"), gap["after"].get("gap_mm"),
          rep.get("depth_check"), [(c["points"], c["reason"], c["rmse_mm"]) for c in rep["candidates"]])
    assert rep["reason"] == "straightened" and rep["loops_accepted"] >= 3
    assert gap["before"]["gap_mm"]["rms"] > 0.3 and gap["after"]["gap_mm"]["rms"] < 0.1
    for c in rep["candidates"]:
        a, b = c["frames"]
        assert c["apart_s"] == pytest.approx(scan.t[b] - scan.t[a], abs=0.01)
        assert max(c["from_frames"]) <= 9 and max(c["from_frames"]) > 1
        if c["accepted"]:
            assert c["short"] is None and min(c["points"]) >= 1000


def test_by_default_only_single_frames_are_compared(scan, monkeypatch):
    p = pg.StraightenParams()
    assert p.stretch_side == 0 and p.far_share == 0.0
    monkeypatch.setattr(pg, "StretchClouds", None)  # never made
    _, rep = pg.straighten_trajectory("x", CALIB, scan.rows(add_drift(scan.T, 0.02, 0.08, 1)))
    assert rep["reason"] == "straightened" and all(c["from_frames"] == [1, 1] for c in rep["candidates"])
    s = pg.stretch_params(replace(p, tags=True, voxel_mm=1.5))
    assert (s.stretch_side, s.max_candidates, s.tags, s.voxel_mm) == (4, 72, False, 1.5)
    for bad in (dict(stretch_side=-1), dict(far_share=1.5), dict(far_s=0.0), dict(stretch_max_mm=0.0)):
        with pytest.raises(ValueError):
            pg.StraightenParams(**bad)


# --------------------------------------------------------------------------- a thin plate
def test_the_two_faces_of_a_thin_plate_never_meet(scan):
    """A camera that goes round the edge of a 1 mm plate, and one stretch above the plate against one below it."""
    p = pg.stretch_params()
    clouds = pg.StretchClouds(scan.Reader(), CALIB, p, [], None)
    g = np.stack(np.meshgrid(np.arange(-40.0, 40.0), np.arange(-40.0, 40.0)), -1).reshape(-1, 2)

    def face(T, z, up):
        """Points and normals of one face of the plate in the frame of the camera ``T``."""
        P = np.column_stack([g, np.full(len(g), z)])
        return ((P - T[:3, 3]) @ T[:3, :3], np.tile([0.0, 0.0, up], (len(P), 1)) @ T[:3, :3])

    def side_on(deg):
        """250 mm from the plate's middle, ``deg`` above its plane, looking at it."""
        a = math.radians(deg)
        z = -np.array([math.cos(a), 0.0, math.sin(a)])
        x = np.array([0.0, 1.0, 0.0])
        return make_se3(np.column_stack([x, np.cross(z, x), z]), -250.0 * z)

    # frame 100, the keyframe, is 8 deg above the plate's plane and sees the top; from frame 105 on the camera is below
    # the plane and sees the underside
    T = [side_on(8.0 - 0.02 * abs(k - 100) if k <= 100 else 8.0 - 2.0 * (k - 100)) for k in range(110)]
    rows = [(k, 100.0 + k / FPS, True, T[k]) for k in range(110)]
    clouds._rows, clouds._row_of = rows, {k: k for k in range(110)}
    clouds.params = replace(p, stretch_max_mm=80.0, stretch_max_deg=20.0)
    clouds._measure = lambda positions: None
    clouds._one = lambda pos: face(T[pos], 0.0, 1.0) if T[pos][2, 3] > 0 else face(T[pos], -1.0, -1.0)
    assert max(pg.stretch_rows(rows, 100, clouds.params)) > 104  # the stretch does reach frames that see the underside
    P, N, n = clouds._surface(100)
    assert n > 5
    world = P @ T[100][:3, :3].T + T[100][:3, 3]
    up = (N @ T[100][:3, :3].T)[:, 2]
    assert up.min() > 0.99 and np.abs(world[:, 2]).max() < 1e-6  # only the top

    def cloud(T_c, z, up_):
        from scipy.spatial import cKDTree

        q, m = face(T_c, z, up_)
        lv = pg._Level(q, m, cKDTree(q))
        return pg._Cloud(lv, lv, None, len(q))

    above = make_se3(DOWN, [0.0, 0.0, 250.0])
    below = make_se3(np.eye(3), [0.0, 0.0, -250.0])
    chk = pg.verify_loop(cloud(above, 0.0, 1.0), cloud(below, -1.0, -1.0), invert_se3(below) @ above, p)
    assert not chk.accepted and chk.n_inliers == 0


# --------------------------------------------------------------------------- where a stretch ends
def line(n=41, step=1.0):
    return [(k, k / FPS, True, make_se3(np.eye(3), [step * k, 0.0, 0.0])) for k in range(n)]


def test_a_stretch_ends_at_a_lost_frame_a_gap_a_jump_and_its_limits():
    p = pg.stretch_params()
    rows = line()
    got = pg.stretch_rows(rows, 20, p)
    assert len(got) == 8 and 20 not in got and got[0] == 5 and got[-1] in (34, 35)  # half a second a side
    lost = list(rows)
    lost[23] = (23, 23 / FPS, False, rows[23][3])
    assert max(pg.stretch_rows(lost, 20, p)) == 22 and min(pg.stretch_rows(lost, 20, p)) == 5
    assert pg.stretch_rows(lost, 22, p)[-1] < 22 and min(pg.stretch_rows(lost, 24, p)) > 23
    gap = [r if r[0] < 25 else (r[0] + 10, *r[1:]) for r in rows]
    assert max(pg.stretch_rows(gap, 20, p)) == 24
    jump = [r if r[0] < 25 else (*r[:3], make_se3(np.eye(3), [r[0] + 6.0, 0.0, 0.0])) for r in rows]
    assert max(pg.stretch_rows(jump, 20, p)) == 24
    turn = [r if r[0] < 25 else (*r[:3], make_se3(so3_exp([0.0, math.radians(3.0), 0.0]), r[3][:3, 3])) for r in rows]
    assert max(pg.stretch_rows(turn, 20, p)) == 24
    fast = line(step=4.0)
    assert max(pg.stretch_rows(fast, 20, p)) == 27  # 30 mm
    spin = [(k, k / FPS, True, make_se3(so3_exp([math.radians(2.1 * k), 0.0, 0.0]))) for k in range(41)]
    assert pg.stretch_rows(spin, 20, p) == [16, 17, 18, 19, 21, 22, 23, 24]  # 10 deg
    assert pg.stretch_rows(rows, 0, replace(p, stretch_side=2))[-1] == 15


# --------------------------------------------------------------------------- places far apart in time
def test_a_share_of_the_places_is_kept_for_pairs_far_apart_in_time():
    """A camera that shakes to and fro over one spot for two minutes: the nearest places are a few seconds apart."""
    t = np.arange(240) / 2.0
    T = np.stack([make_se3(DOWN, [40.0 * math.sin(s) + 0.1 * s, 0.05 * s, 250.0]) for s in t])
    travel = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1))])
    p = replace(pg.StraightenParams(), max_candidates=24)
    apart = lambda c: np.array([t[b] - t[a] for a, b in c])  # noqa: E731
    today = pg.find_loop_candidates(T, travel, p)
    assert pg.find_loop_candidates(T, travel, p, t) == today  # off by default, with or without the times
    q = replace(p, far_share=1 / 3)
    assert pg.find_loop_candidates(T, travel, q) == today  # no times: nothing to share by
    got = pg.find_loop_candidates(T, travel, q, t)
    far = [ab for ab in got if t[ab[1]] - t[ab[0]] > 30.0]
    assert len(got) == len(set(got)) == 24 and len(far) >= 8 and (apart(today) > 30).sum() < 8
    cells = {(int(t[a] // 30), int(t[b] // 30)) for a, b in far}
    assert len(cells) >= 5  # spread over the scan, not eight of the same two moments
    r = p.candidate_spacing
    assert all(max(abs(a - c), abs(b - d)) > r for i, (a, b) in enumerate(got) for c, d in got[:i])


def test_a_cancel_inside_a_stretch_stops_the_step(scan):
    scan.share = 0.03
    asked = []

    def cancelled():
        asked.append(len(scan.read))
        return len(scan.read) > 12

    with pytest.raises(InterruptedError):
        pg.straighten_trajectory("x", CALIB, scan.rows(add_drift(scan.T, 0.02, 0.08, 1)), params=pg.stretch_params(),
                                 cancelled=cancelled)
    assert len(scan.read) < 40  # not the whole list of frames
