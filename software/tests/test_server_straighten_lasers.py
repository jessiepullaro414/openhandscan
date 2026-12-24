"""Make mesh's Straighten with the camera path fitted to the laser lines as well (``[process] straighten_lasers``,
``ohs.track.joint_align.straighten_with_lasers``): when the joint path is used, when today's result stays to the last bit, and
what a user reads. The two depth-only runs are stand-ins; the laser points are made up (``laser_paths``)."""
from __future__ import annotations

import inspect
import json
import re

import numpy as np
import pytest

from laser_paths import laser_scan, over, placed, relief

from ohs.app.config import _KEY_DOCS, Config, load_config
from ohs.server import processing as SP
from ohs.sim.trajectory import add_drift
from ohs.track import joint_align as J
from ohs.track import posegraph as pg


class Step:
    def __init__(self, monkeypatch):
        self.t, self.T = over(40.0)
        P, F, L = laser_scan(relief, self.t, self.T)
        self.D = add_drift(self.T, 0.02, 0.08, 1)
        self.rows = [(k, float(self.t[k]), True, self.D[k]) for k in range(len(self.t))]
        self.today = {k: self.D[k] for k in range(len(self.t))}
        self.laser = {"points": placed(P, F, self.D).astype(np.float32), "frame": F.astype(np.int32), "frame_time": self.t, "laser": L,
                      "frame_source": np.zeros(len(self.t), np.int32)}
        self.rep = {"reason": "not_verified", "loops_accepted": 0, "loop_candidates": 9, "changed": False, "correction_mm": 0.0,
                    "correction_deg": 0.0, "loops": [], "candidates": [], "keyframe_frames": [], "drift_scale": None,
                    "verdict": "Found 9 places where the scan passes over an earlier part, but none lined up reliably, so the scan is "
                               "unchanged.", "tags": {"enabled": False, "seen": 0, "acted": False}}
        self.asked, self.fail, self.depth = [], None, "straightened"

        def way(rec, calib, traj, *, params=None, depth_params=None, progress=None, cancelled=None, ctx=None):
            second = params is not None and params.stretch_side > 0
            self.asked.append("second" if second else "today")
            if progress is not None:
                for k in range(3):
                    progress(k + 1, 3)
            if second and self.fail is not None:
                raise self.fail
            return dict(self.today), dict(self.rep)

        monkeypatch.setattr(pg, "straighten_trajectory", way)
        monkeypatch.setattr(J, "depth_say", lambda *a, **kw: lambda poses: {"used": self.depth, "why": "none_against"})

    def run(self, laser, **kw):
        self.asked.clear()
        return J.straighten_with_lasers("x", None, self.rows, laser, **kw)

    def kept(self, poses):
        return poses.keys() == self.today.keys() and all(np.array_equal(poses[k], self.today[k]) for k in poses)


@pytest.fixture
def step(monkeypatch):
    return Step(monkeypatch)


def test_the_joint_path_is_used_and_said_in_plain_words(step):
    seen = []
    poses, rep = step.run(step.laser, progress=lambda k, n: seen.append(k / n))
    assert step.asked == ["today", "second"] and not step.kept(poses)
    fit = rep["laser_fit"]
    assert (fit["chosen"], fit["reason"], fit["tried"]) == ("joint", "nearer", True) and fit["near_mm"][1] < 0.5 * fit["near_mm"][0]
    assert fit["other"]["reason"] == "not_verified" and rep["changed"] and rep["reason"] == "straightened"
    assert rep["correction_mm"] == pytest.approx(max(np.linalg.norm(poses[k][:3, 3] - step.D[k][:3, 3]) for k in poses))
    assert re.fullmatch(r"Fitted the camera path to the laser lines: laser lines of different passes went from \d\.\d\d to \d\.\d\d mm "
                        r"apart, and the camera moved by up to \d+\.\d mm\.", rep["verdict"]), rep["verdict"]
    assert seen == sorted(seen) and seen[-1] == 1.0
    json.dumps(rep)
    assert SP.straighten_looped(rep, poses) == (True, 0)  # the stage makes its mesh with the new path
    assert J._words(1, [0.7, 0.3], 8.0).startswith("Fitted the camera path to the laser lines and 1 place where the scan comes back:")
    # the depth pictures speak against it
    step.depth = "tracked"
    poses, rep = step.run(step.laser)
    assert step.kept(poses) and rep["laser_fit"]["reason"] == "depth_disagrees"
    assert rep["verdict"] == step.rep["verdict"] + " " + J.NOT_TAKEN and SP.straighten_looped(rep, poses) == (False, 0)
    assert {k: v for k, v in rep.items() if k not in ("verdict", "laser_fit")} == {k: v for k, v in step.rep.items() if k != "verdict"}


def test_without_lasers_it_is_todays_step(step):
    for laser in (None, {**step.laser, "frame_time": None}, {**step.laser, **{k: step.laser[k][:0] for k in ("points", "frame", "laser")}},
                  {**step.laser, "frame_source": np.arange(len(step.t))}):
        poses, rep = step.run(laser)
        assert step.asked == ["today"] and step.kept(poses) and rep == step.rep


def test_doubts_do_not_even_try(step):
    few = slice(None, None, 60)
    for reason, laser, change in (("tags", step.laser, {"tags": {"enabled": True, "seen": 3, "acted": False}}), ("no_places", step.laser, {"loop_candidates": 0}),
                                  ("few_points", {**step.laser, **{k: step.laser[k][few] for k in ("points", "frame", "laser")}}, {})):
        old = dict(step.rep)
        step.rep.update(change)
        poses, rep = step.run(laser)
        assert step.asked == ["today"] and step.kept(poses) and rep["verdict"] == old["verdict"]
        assert (rep["laser_fit"]["reason"], rep["laser_fit"]["tried"]) == (reason, False)
        step.rep = old


def test_a_failure_keeps_todays_result_and_a_cancel_stops(step):
    step.fail = RuntimeError("the graphics card went away")
    poses, rep = step.run(step.laser)
    assert step.kept(poses) and rep["laser_fit"]["reason"] == "failed" and rep["verdict"] == step.rep["verdict"] + " " + J.COULD_NOT_TRY
    with pytest.raises(InterruptedError):  # an error that came of the cancel is the cancel
        step.run(step.laser, cancelled=lambda: "second" in step.asked)
    step.fail = None
    calls = []
    with pytest.raises(InterruptedError):  # inside the solve
        step.run(step.laser, cancelled=lambda: "second" in step.asked and len(calls) > 5 or bool(calls.append(1)))


def test_the_sentences_are_plain():
    for s in (J.NOT_TAKEN, J.COULD_NOT_TRY, J._words(21, [0.72, 0.32], 8.84)):
        assert s.endswith(".") and s[0].isupper() and "—" not in s
        assert not re.search(r"loop|pose|traject|keyframe|drift|stretch|residual|odometry|graph|joint|Error", s, re.I), s


def test_the_setting_and_what_the_stage_hands_over(tmp_path):
    from ohs.track.fusion import LASER_LINES, LaserCloud, save_laser_lines

    assert isinstance(Config().process.straighten_lasers, bool) and "laser lines" in _KEY_DOCS["process.straighten_lasers"]
    for v in ("true", "false"):
        (tmp_path / "c.toml").write_text(f"[process]\nstraighten_lasers = {v}\n", encoding="utf-8")
        assert load_config(tmp_path / "c.toml").process.straighten_lasers is (v == "true")
    src = inspect.getsource(SP.ProcessManager._do_straighten)
    assert src.index("straighten_with_lasers") < src.index("laser_curve_adjustment") and '"straighten_lasers"' in src
    assert SP.straighten_lasers(tmp_path) is None  # no laser points kept
    (tmp_path / "laser_points.ply").write_bytes(b"ply")
    save_laser_lines(tmp_path / LASER_LINES, LaserCloud(), tmp_path / "laser_points.ply")
    got = SP.straighten_lasers(tmp_path)
    assert got is not None and len(got["points"]) == 0 and got["frame_time"] is not None
    (tmp_path / "laser_points.ply").write_bytes(b"another")
    assert SP.straighten_lasers(tmp_path) is None  # another path's points
