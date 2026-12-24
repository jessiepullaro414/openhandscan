"""The joint solve of tracking, the depth's places and the laser lines (``ohs.track.joint_align``), on made-up scans
(``laser_paths``): two sheets of light on a known surface from a known camera path, so the true path is known.

* A drifted path comes back near the true one, and the held-out laser points choose it.
* A slide along a plain plate is no business of the lasers: they lift the path back onto the plate and slide nothing.
  The depth's places do that, and a wrong one among them lets go.
* A sheet of light a little off does not bend the path.
* Too few points: the path stays, to the last bit. Same input, same output. A cancel stops it."""
from __future__ import annotations

import json

import numpy as np
import pytest

from laser_paths import bent, laser_scan, over, placed, plate, relief

from ohs.geometry import invert_se3
from ohs.sim.trajectory import add_drift
from ohs.track import joint_align as J
from ohs.track import path_choice as pc

LONG = 60.0


class Scan:
    def __init__(self, surface, tracked, seconds=LONG, **sheet):
        self.t, self.T = over(seconds)
        self.P, self.F, self.L = laser_scan(surface, self.t, self.T, **sheet)
        self.D = tracked(self.t, self.T)
        self.W = placed(self.P, self.F, self.D).astype(np.float32)
        self.rows = [(k, float(self.t[k]), True, self.D[k]) for k in range(len(self.t))]
        self.start = {k: self.D[k] for k in range(len(self.t))}

    def solve(self, places=(), **kw):
        poses, rep = J.joint_align(self.W, self.F, self.t, self.rows, self.start, places, laser=self.L, **kw)
        return np.stack([poses[k] for k in range(len(self.t))]), rep

    def choose(self, **kw):
        return J.choose_joint(self.W, self.F, self.t, self.rows, self.start, self.start, [], laser=self.L, **kw)

    def off(self, T):
        """How far the laser points lie from where the true path puts them, after the best rigid fit (mm, each point)."""
        k = slice(None, None, 7)
        A, B = placed(self.P[k], self.F[k], T), placed(self.P[k], self.F[k], self.T)
        a, b = A.mean(axis=0), B.mean(axis=0)
        U, _, Vt = np.linalg.svd((A - a).T @ (B - b))
        R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        return np.linalg.norm((A - a) @ R.T + b - B, axis=1)


def drifted(t, T):
    return add_drift(T, 0.02, 0.08, 1)


def test_a_drifted_path_comes_back_and_is_chosen():
    s = Scan(relief, drifted)
    T, rep = s.solve()
    before, after = s.off(s.D), s.off(T)
    print("METRICS drift", np.median(before), np.median(after), np.percentile(after, 90), rep["rounds"][-1], rep["seconds"])
    assert np.median(before) > 0.4
    assert np.median(after) < 0.2 and np.percentile(after, 90) < 0.35  # 0.14 and 0.28; without an unknown sheet 0.11 and 0.20
    poses, rep = s.choose()
    assert (rep["chosen"], rep["reason"]) == ("joint", "nearer") and len(rep["folds"]) == 2
    assert np.array_equal(poses[300], T[300])  # what is given back is the solve on every point


def test_a_slide_along_a_plate_is_left_alone():
    def slid_and_lifted(t, T):
        return bent(t, bent(t, T, 3.0, along=(1.0, 0.0, 0.0)), 1.5, a=0.5, b=0.8)

    s = Scan(plate, slid_and_lifted)
    T, rep = s.solve()
    moved = T[:, :3, 3] - s.D[:, :3, 3]
    lift = (placed(s.P, s.F, T) - placed(s.P, s.F, s.T))[:, 2]
    print("METRICS slide", np.abs(moved[:, :2]).max(), np.abs(lift - np.median(lift)).max(), rep["rounds"][-1])
    assert np.percentile(np.abs(lift - np.median(lift)), 90) < 0.15  # the plate is one plate again
    assert np.abs(moved[:, :2]).max() < 0.1


def test_the_depths_places_hold_the_slide_and_a_wrong_one_lets_go():
    s = Scan(plate, lambda t, T: bent(t, T, 3.0, along=(1.0, 0.0, 0.0)))
    info = np.diag([200.0 ** 2] * 3 + [1.0] * 3) / 0.15 ** 2
    places = [J.Place(a, b, invert_se3(s.T[b]) @ s.T[a], info) for a, b in ((40, 260), (90, 300), (150, 340), (300, 500), (340, 560))]
    wrong = invert_se3(s.T[420]) @ s.T[280]
    wrong[0, 3] += 5.0
    s.start = {k: s.T[k] for k in s.start}  # the path the places gave (a place more than about 1 mm off at the start has no say)
    right, _ = s.solve(places)
    T, rep = s.solve([*places, J.Place(280, 420, wrong, info)])
    slid, tracked = T[:, 0, 3] - s.T[:, 0, 3], s.D[:, 0, 3] - s.T[:, 0, 3]
    off = [abs(slid[p.a] - slid[p.b]) for p in places]  # a place holds its two moments against each other
    print("METRICS places", off, np.abs(T - right).max(), rep["places_held"], rep["places"])
    assert min(abs(tracked[p.a] - tracked[p.b]) for p in places) > 2.9
    assert max(off) < 0.35 and (rep["places_held"], rep["places"]) == (5, 6)
    assert np.abs(T - right)[:, :3, 3].max() < 0.05  # the wrong place, 5 mm off, moves nothing


@pytest.mark.parametrize("off", [(0.3, 0.5), (-0.3, -0.5)])
def test_a_sheet_a_little_off_does_not_bend_the_path(off):
    s = Scan(relief, lambda t, T: T, off_deg=off[0], off_mm=off[1])
    T, rep = s.solve()
    bend = s.off(T)
    print("METRICS sheet", off, np.median(bend), np.percentile(bend, 90), rep["sheets_off"], rep["rounds"][-1])
    assert np.percentile(bend, 90) < 0.1


def test_too_few_points_leave_the_path_as_it_is():
    s = Scan(relief, drifted, 20.0)
    few = np.zeros(len(s.W), bool)
    few[::40] = True
    poses, rep = J.joint_align(s.W, s.F, s.t, s.rows, s.start, [], laser=s.L, use=few)
    assert rep["reason"] == "few_points" and not rep["changed"]
    assert all(np.array_equal(poses[k], s.D[k]) for k in poses)
    poses, rep = J.choose_joint(s.W[few], s.F[few], s.t, s.rows, s.start, s.start, [], laser=s.L[few])
    assert (rep["chosen"], rep["reason"]) == ("today", "few_points")
    assert all(np.array_equal(poses[k], s.D[k]) for k in poses)


def test_the_depth_has_the_last_word_and_the_report_is_plain_data():
    s = Scan(relief, drifted)
    asked = []

    def against(poses):
        asked.append(poses)
        return {"used": "tracked", "why": "depth_against"}

    poses, rep = s.choose(depth=against)
    assert (rep["chosen"], rep["reason"]) == ("today", "depth_disagrees") and len(asked) == 1
    assert all(np.array_equal(poses[k], s.D[k]) for k in poses)
    json.dumps(rep, default=float)


def test_the_unseen_points_of_both_folds_are_judged_together(monkeypatch):
    """The fit of a fold never gets a point of the other one, and each fold's path is judged on the other one's points."""
    s = Scan(relief, lambda t, T: bent(t, T, 2.0), 20.0)
    half = J.fold_of(s.F, s.t, 2.0)
    fits = []

    def fit(points, frame, times, rows, start, places, *, use=None, **kw):
        fits.append(use)
        return {k: s.T[k] for k in start}, {"reason": "solved", "changed": True}

    monkeypatch.setattr(J, "joint_align", fit)
    judged = []
    real = pc.LaserJudge.__init__

    def init(self, points, *a, **kw):
        judged.append(len(points))
        real(self, points, *a, **kw)

    monkeypatch.setattr(pc.LaserJudge, "__init__", init)
    _, rep = s.choose(always_fit=True)
    assert np.array_equal(fits[0], half == 0) and np.array_equal(fits[1], half == 1) and fits[2] is None
    # ... but not in the first and the last piece, which one fold can only guess
    t = s.t[s.F]
    assert judged[:2] == [int(((half == 1) & (t < 18.0)).sum()), int(((half == 0) & (t >= 2.0)).sum())]
    assert rep["unseen"]["pairs"] == sum(h["pairs"] for h in rep["unseen"]["halves"])


def test_bad_input_keeps_todays_path():
    s = Scan(relief, drifted, 20.0)
    s.start[5] = np.full((4, 4), np.nan)
    assert s.solve()[1]["reason"] == "failed"
    today = {k: s.D[k] for k in s.start}
    poses, rep = J.choose_joint(s.W, s.F, s.t, s.rows, today, s.start, [], laser=s.L)
    assert (rep["chosen"], rep["reason"]) == ("today", "failed") and np.array_equal(poses[5], s.D[5])
    none = np.zeros(0, int)
    assert J.choose_joint(s.W[none], s.F[none], s.t, s.rows, today, today, [], laser=s.L[none])[1]["reason"] == "few_points"
    s = Scan(relief, drifted, 20.0)
    s.rows = [(k, t, k % 3 != 0, T) for k, t, _, T in s.rows]  # lost every third frame: a node at almost every frame
    s.start = {k: T for k, _, ok, T in s.rows if ok}
    assert J.joint_align(s.W, s.F, s.t, s.rows, s.start, [], params=J.JointParams(max_nodes=60))[1]["reason"] == "too_many_losses"


def test_a_place_found_by_both_ways_counts_once():
    T = np.eye(4)
    rep = {"reason": "straightened", "keyframe_frames": [0, 10, 20], "candidates": [{"accepted": True, "kept": True}], "drift_scale": 2.0}
    today, stretch = [(0, 2, T, np.eye(6))], [(0, 2, T, 2 * np.eye(6))]
    start, places, scale = J.starting_point(({0: T}, rep, today), ({0: 2 * T}, rep, stretch))
    assert len(places) == 1 and places[0].info[0, 0] == 2 and start[0][0, 0] == 2 and scale == 2.0


def test_same_input_same_output_and_a_cancel():
    s = Scan(relief, drifted, 20.0)
    (a, _), (b, _) = s.solve(), s.solve()
    assert np.array_equal(a, b)

    def stop():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        s.solve(check=stop)
