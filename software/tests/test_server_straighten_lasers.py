"""Make mesh's Straighten with the camera path fitted to the laser lines as well (``[process] straighten_lasers``,
``ohs.track.joint_align.straighten_with_lasers``): when the joint path is used, when today's result stays to the last bit, and
what a user reads. In the first part the two depth-only runs are stand-ins and the laser points are made up (``laser_paths``); the
second part runs the server's own stages on a small simulated scan, with only the fit's answer given."""
from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import re
import time

import numpy as np
import pytest

from laser_paths import laser_scan, over, placed, relief

from ohs.app.config import _KEY_DOCS, Config, load_config
from ohs.server import processing as SP
from ohs.sim.trajectory import add_drift
from ohs.track import joint_align as J
from ohs.track import path_choice as pc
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
    assert seen == sorted(seen) and seen[-1] == 1.0 and max(np.diff([0.0] + seen)) < 0.45  # (the stand-in depth check has no steps)
    json.dumps(rep)
    assert SP.straighten_looped(rep, poses) == (True, 0)  # the stage makes its mesh with the new path
    assert J._words(1, [0.7, 0.3], 8.0).startswith("Fitted the camera path to the laser lines and 1 place where the scan comes back:")
    # the depth pictures speak against it
    step.depth = "tracked"
    poses, rep = step.run(step.laser)
    assert step.kept(poses) and rep["laser_fit"]["reason"] == "depth_disagrees"
    assert rep["laser_fit"]["said"] == J.NOT_TAKEN and SP.straighten_looped(rep, poses) == (False, 0)
    assert {k: v for k, v in rep.items() if k != "laser_fit"} == step.rep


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
        assert (rep["laser_fit"]["reason"], rep["laser_fit"]["tried"], rep["laser_fit"]["said"]) == (reason, False, None)
        step.rep = old


def test_a_failure_keeps_todays_result_and_a_cancel_stops(step):
    step.fail = RuntimeError("the graphics card went away")
    poses, rep = step.run(step.laser)
    assert step.kept(poses) and (rep["laser_fit"]["reason"], rep["laser_fit"]["said"]) == ("failed", J.COULD_NOT_TRY)
    assert {k: v for k, v in rep.items() if k != "laser_fit"} == step.rep
    broken = {**step.laser, "frame_source": None}  # the points cannot even be looked at
    poses, rep = step.run(broken)
    assert step.asked == ["today"] and step.kept(poses) and rep == step.rep
    with pytest.raises(InterruptedError):  # an error that came of the cancel is the cancel
        step.run(step.laser, cancelled=lambda: "second" in step.asked)
    step.fail = None
    calls = []
    with pytest.raises(InterruptedError):  # inside the solve
        step.run(step.laser, cancelled=lambda: "second" in step.asked and len(calls) > 5 or bool(calls.append(1)))


def test_the_sentences_are_plain():
    for s in (J.NOT_TAKEN, J.TOO_FEW, J.COULD_NOT_TRY, SP.BACK_TO_TRACK, J._words(21, [0.72, 0.32], 8.84)):
        assert s.endswith(".") and s[0].isupper() and "—" not in s
        assert not re.search(r"loop|pose|traject|keyframe|drift|stretch|residual|odometry|graph|joint|Error", s, re.I), s


def test_the_setting_and_what_the_stage_hands_over(tmp_path, monkeypatch):
    from ohs.track import fusion
    from ohs.track.fusion import LASER_LINES, LaserCloud, save_laser_lines

    assert isinstance(Config().process.straighten_lasers, bool) and "laser lines" in _KEY_DOCS["process.straighten_lasers"]
    for v in ("true", "false"):
        (tmp_path / "c.toml").write_text(f"[process]\nstraighten_lasers = {v}\n", encoding="utf-8")
        assert load_config(tmp_path / "c.toml").process.straighten_lasers is (v == "true")
    src = inspect.getsource(SP.ProcessManager._do_straighten)
    assert src.index("straighten_with_lasers") < src.index("laser_curve_adjustment") and "_lasers_in_straighten" in src
    assert SP.straighten_lasers(tmp_path) is None  # no laser points kept
    (tmp_path / "laser_points.ply").write_bytes(b"ply")
    cloud = LaserCloud()
    save_laser_lines(tmp_path / LASER_LINES, cloud, tmp_path / "laser_points.ply")
    assert SP.straighten_lasers(tmp_path) is None  # a scan without laser points
    cloud.add(np.ones((5, 3)), np.eye(4), "a", t=1.0)
    save_laser_lines(tmp_path / LASER_LINES, cloud, tmp_path / "laser_points.ply")
    got = SP.straighten_lasers(tmp_path)
    assert got is not None and len(got["points"]) == 5 and got["frame_time"] is not None
    for e in (PermissionError(13, "in use by another program"), MemoryError()):  # whatever fails: as without lasers
        with monkeypatch.context() as m:
            m.setattr(fusion, "_file_sha1", lambda p, e=e: (_ for _ in ()).throw(e))
            assert SP.straighten_lasers(tmp_path) is None
    (tmp_path / "laser_points.ply").write_bytes(b"another")
    assert SP.straighten_lasers(tmp_path) is None  # another path's points


def test_what_was_not_used_is_said_by_its_reason(step, monkeypatch):
    for reason, said in (("not_clearly_nearer", J.NOT_TAKEN), ("worse_somewhere", J.NOT_TAKEN), ("depth_disagrees", J.NOT_TAKEN),
                         ("few_points", J.TOO_FEW), ("too_many_losses", J.COULD_NOT_TRY), ("failed", J.COULD_NOT_TRY)):
        monkeypatch.setattr(J, "choose_joint", lambda *a, reason=reason, **kw: (step.today, {"chosen": "today", "reason": reason}))
        poses, rep = step.run(step.laser)
        assert step.kept(poses) and rep["laser_fit"]["said"] == said, reason


def test_the_report_of_a_path_that_was_taken_is_its_own(step, monkeypatch):
    from ohs.assist.doctor import facts
    from ohs.calib.scan_health import straighten_summary

    info = np.diag([1e5] * 3 + [40.0] * 3)
    rel = lambda a, b: np.linalg.inv(step.D[b]) @ step.D[a]  # noqa: E731
    off = np.eye(4)
    off[0, 3] = 6.0
    places = [J.Place(3, 200, rel(3, 200), info), J.Place(9, 300, off @ rel(9, 300), info)]  # the path lets go of the second one
    row = {"accepted": True, "kept": True}
    step.rep.update(loop_candidates=2, residual_mm={"before_max": 1.0, "after_max": 0.1}, drift_scale=2.0, depth_check={"used": "tracked"},
                    candidates=[{"frames": [3, 200], **row}, {"frames": [50, 260], **row, "kept": False}])
    second = {**step.rep, "loop_candidates": 2, "candidates": [{"frames": [3, 200], **row}, {"frames": [9, 300], **row}]}
    way = pg.straighten_trajectory
    monkeypatch.setattr(pg, "straighten_trajectory", lambda *a, params=None, **kw: (
        way(*a, params=params, **kw)[0], dict(second if params is not None and params.stretch_side > 0 else step.rep)))
    monkeypatch.setattr(J, "starting_point", lambda *runs: (step.today, places, 1.0))
    monkeypatch.setattr(J, "choose_joint", lambda *a, **kw: (step.today, {
        "chosen": "joint", "reason": "nearer", "unseen": {"near_mm": [0.72, 0.32]}, "depth": {"used": "straightened"}}))
    _, rep = step.run(step.laser)
    assert (rep["loops_accepted"], rep["loop_candidates"], rep["loops"]) == (1, 3, [[3, 200]])
    assert [c["frames"] for c in rep["candidates"] if c["kept"]] == [[3, 200]]
    assert rep["residual_mm"] is None and rep["drift_scale"] is None and rep["depth_check"] == {"used": "straightened"}
    assert "and 1 place where the scan comes back:" in rep["verdict"]
    other = rep["laser_fit"]["other"]
    assert all(other[k] == step.rep[k] for k in other) and {"loop_candidates", "residual_mm", "drift_scale", "depth_check"} <= set(other)
    h = straighten_summary(rep)
    assert h["laser_fit"] == {"chosen": "joint", "reason": "nearer", "near_mm": [0.72, 0.32]}
    said = [f["value"] for f in facts({"health": {"straighten": h}}) if f["id"] == "straighten"]
    assert len(said) == 1 and said[0].startswith("the camera path was fitted to the laser lines and to 1 place where the scan comes back; laser "
                                                 "lines of different passes went from 0.72 to 0.32 mm apart"), said
    said = [f["value"] for f in facts({"health": {"straighten": {**h, "loops_accepted": 0}}}) if f["id"] == "straighten"]
    assert said[0].startswith("the camera path was fitted to the laser lines; laser lines") and "candidates" not in said[0]
    assert "laser_fit" not in straighten_summary(step.rep)  # not asked for: as before


def test_the_percentage_moves_with_the_time(step, monkeypatch):
    at, since = [], []
    t0 = time.perf_counter()

    def progress(k, n):
        if "second" in step.asked and k / n > 0.0:
            since.append(k / n)
        at.append((time.perf_counter() - t0, k / n))

    monkeypatch.setattr(J, "starting_point", lambda *runs, real=J.starting_point: (since.clear(), real(*runs))[1])
    step.run(step.laser, progress=progress)
    t, f = np.array(at).T
    assert np.all(np.diff(f) >= 0) and f[-1] == 1.0
    k = np.arange(len(f) - len(since), len(f) - 1)  # the fits and the lasers' judgements: the rest are stand-ins here
    t, f = t[k], (f[k] - f[k[0]]) / (f[k[-1]] - f[k[0]])
    share = (t - t[0]) / (t[-1] - t[0])
    worst = float(np.abs(share - f).max())
    print("METRICS " + json.dumps({"test": "straighten_lasers_progress", "worst": round(worst, 3), "s": round(t[-1] - t[0], 1)}))
    assert len(k) > 50 and worst < 0.25


def test_the_bar_goes_on_from_where_the_laser_step_ended():
    assert SP.straighten_spans(0.05) == SP.STRAIGHTEN_SPANS  # not tried: as without lasers
    for at in (0.12, 0.2, SP.STRAIGHTEN_LASERS_END):
        s = SP.straighten_spans(at)
        assert s["fuse"][0] == pytest.approx(at) and s["fuse2"][1] == pytest.approx(SP.STRAIGHTEN_SPANS["fuse2"][1])
        assert s["fuse"][1] == pytest.approx(s["crossings"][0]) and s["crossings"][1] == pytest.approx(s["fuse2"][0]) and s["fuse"][1] > at


def test_straighten_gets_more_of_a_make_mesh_only_with_the_lasers():
    kw = dict(straighten=True, refine=True, edits=True)
    plan = SP.make_mesh_plan(**kw)
    assert plan == SP.make_mesh_plan(**kw, lasers=False)
    more = SP.make_mesh_plan(**kw, lasers=True)
    width = lambda p, k: p[k][1] - p[k][0]  # noqa: E731
    assert list(more) == list(plan) and more["edits"][1] == 1.0
    assert width(more, "straighten") / width(more, "track") == pytest.approx(SP.STRAIGHTEN_LASERS_SHARE / SP.MAKE_MESH_SHARES["track"])
    assert width(more, "straighten") > width(plan, "straighten")
    assert SP.make_mesh_plan(straighten=False, refine=True, edits=True, lasers=True) == SP.make_mesh_plan(straighten=False, refine=True, edits=True)


# --------------------------------------------------------------------------- the server's own stages
class Studio:
    """A server with one simulated scan (a 400 deg orbit round the bracket), its camera followed at Standard quality."""

    def __init__(self, root, srv, app, rec):
        import test_server_process_studio as X

        self.X, self.app, self.env = X, app, {"srv": srv, "url": srv.url, "root": root, "studio": app.state.studio, "rec": rec}
        self.pid, self.sid = X.add_scan(self.env, "Orbit", rec)
        self.url = X.base_url(self.env, self.pid, self.sid)
        self.dir = root / "projects" / self.pid / "scans" / self.sid
        self.ways = {}
        self.stage("track", quality="standard")
        # the meshes made at a path from here on are coarse: they are only looked at for where they came from
        self.env["studio"].processing.scan(self.pid, self.sid).state["stages"]["track"]["voxel_mm"] = 5.0
        self.track = self.path("track")

    def stage(self, name, **body):
        return self.X.run_job(self.env, self.X.post(f"{self.url}/process/{name}", body), f"process_{name}")

    def state(self):
        return self.X.get(self.url + "/process").json()

    def lasers(self, on):
        self.env["studio"].cfg.process.straighten_lasers = on

    def path(self, name):
        return {i: T for i, _, ok, T in SP.read_trajectory(self.dir / "process" / name / "trajectory.csv") if ok}

    def read(self, name):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    pytest.importorskip("fastapi")
    pytest.importorskip("open3d")
    from ohs.server.app import create_app
    from ohs.server.testing import ServerThread
    from ohs.sim.nominal import NOMINAL_TIME_OFFSET, nominal_calibration
    from ohs.sim.scene import make_scene
    from ohs.sim.trajectory import HandheldTrajectory
    from recordings import scan_recording

    root = tmp_path_factory.mktemp("lasers")
    calib = nominal_calibration((640, 400), realistic=True)
    path = HandheldTrajectory(target=make_scene("bracket", 3).target, t0=100.0 + NOMINAL_TIME_OFFSET, duration=12.0, seed=3,
                              baseline=calib.stereo.baseline, distance=(200.0, 280.0), elevation_deg=(35.0, 65.0), sweep_deg_s=400.0 / 12.0)
    rec = scan_recording(root / "rec", scene="bracket", n_frames=60, fps=5.0, image_size=(640, 400), realistic=True, trajectory=path,
                         depth_every=0, seed=3)
    cfg = Config()
    cfg.paths.calibration = str(root / "no-calibration.json")
    app = create_app(cfg, projects_dir=root / "projects", demo_dir=root / "demo", static_dir=root / "static", data_dir=root / "data",
                     config_path=root / "config.toml")
    with ServerThread(app) as srv:
        yield Studio(root, srv, app, rec)


def turned_and_moved(rows):
    """A path that is not today's: more and more turned and moved along the scan, 3.4 mm at its end."""
    from ohs.geometry import make_se3, so3_exp

    return {int(i): make_se3(so3_exp([0.0, 0.0, np.radians(0.6 * k / len(rows))]), [0.0, 1.5 * k / len(rows), 3.0 * k / len(rows)]) @ T
            for k, (i, _, ok, T) in enumerate(rows) if ok}


@pytest.fixture
def stage(studio, monkeypatch):
    """The studio with the lasers' answer in the test's hands (``answer``: a path's maker, a reason, or an error to raise), depth
    that changes nothing by itself (``quiet``) and crossings that change nothing (``cross``)."""
    import ohs.track.curve_ba as CB

    studio.answer, studio.quiet, studio.cross, studio.tried = turned_and_moved, True, False, 0
    way = pg.straighten_trajectory

    def depth_only(*a, params=None, ctx=None, **kw):  # each way really worked out once: the scan's tracked path never changes here
        key = (studio.quiet, params is not None and params.stretch_side > 0)
        if key not in studio.ways:
            p = dataclasses.replace(params or pg.StraightenParams(), min_residual_mm=50.0 if studio.quiet else 0.02, min_improvement=0.9)
            left = {}
            studio.ways[key] = (*way(*a, params=p, ctx=left, **kw), left)
        poses, rep, left = studio.ways[key]
        if ctx is not None:
            ctx.update(left)
        return dict(poses), copy.deepcopy(rep)

    def choose(points, frame, times, rows, today, start, places, **kw):
        studio.tried += 1
        if isinstance(studio.answer, BaseException):
            raise studio.answer
        if isinstance(studio.answer, str):
            return today, {"chosen": "today", "reason": studio.answer}
        out = studio.answer(rows, **({"check": kw["check"]} if studio.answer is hangs else {}))
        return out, {"chosen": "joint", "reason": "nearer", "unseen": {"near_mm": [0.7, 0.3]}, "depth": {"used": "straightened"}}

    def crossings(rec, calib, rows, **kw):
        poses = {int(r[0]): np.asarray(r[3]) for r in rows}
        if not studio.cross:
            return poses, {"changed": False, "reason": "not_better", "verdict": "x"}
        return poses, {"changed": True, "reason": "adjusted", "crossings": 999, "frames": len(poses), "miss_mm": {"before": 0.2, "after": 0.1},
                       "moved_mm": 0.3, "moved_deg": 0.0, "verdict": "moved", "warning": None}

    class Enough:
        why = ""

        def __init__(self, *a, **kw):
            pass

    monkeypatch.setattr(pg, "straighten_trajectory", depth_only)
    monkeypatch.setattr(J, "choose_joint", choose)
    monkeypatch.setattr(pc, "LaserJudge", Enough)
    monkeypatch.setattr(CB, "laser_curve_adjustment", crossings)
    studio.lasers(True)
    yield studio
    studio.lasers(False)


def hangs(rows, check):
    while True:
        check()
        time.sleep(0.005)


def far(a, b):
    return max(float(np.linalg.norm(a[i][:3, 3] - b[i][:3, 3])) for i in a)


def test_the_stages_after_it_use_the_path_that_was_taken(stage):
    from ohs.app.process import trajectory_errors
    from ohs.io.recording import RecordingReader
    from ohs.track.fusion import load_laser_lines

    job = stage.stage("straighten")
    s = stage.state()
    st, rep, proc = s["stages"]["straighten"], stage.read("process/straighten.json"), stage.dir / "process"
    rows = SP.read_trajectory(proc / "track" / "trajectory.csv")
    want, got = turned_and_moved(rows), stage.path("straighten")
    assert stage.tried == 1 and st["state"] == "done" and s["base"]["stage"] == "straighten" and got.keys() == want.keys()
    assert far(got, want) < 1e-4 and far(got, stage.track) > 3.0
    assert st["summary"] == rep["verdict"] == job["result"]["message"] and st["summary"].startswith("Fitted the camera path to the laser lines")
    # the laser points and where the camera was for each of their frames, placed again
    old, _ = load_laser_lines(proc / "track" / "laser_lines.npz", proc / "track" / "laser_points.ply")
    new, why = load_laser_lines(proc / "straighten" / "laser_lines.npz", proc / "straighten" / "laser_points.ply")
    assert why == "" and len(new["points"]) == len(old["points"]) > 1000
    good = [r for r in rows if r[2]]
    k = np.abs(np.array([r[1] for r in good])[None] - old["frame_time"][:, None]).argmin(axis=1)
    M = np.stack([got[good[q][0]] @ np.linalg.inv(good[q][3]) for q in k])
    assert np.abs(placed(old["points"].astype(float), old["frame"], M) - new["points"]).max() < 2e-3
    assert np.abs(np.stack([got[good[q][0]][:3, 3] for q in k]) - new["frame_eye"]).max() < 2e-3
    # what the report, the camera path's view and a simulated scan's truth say is this path's
    h = stage.read("result/report.json")["health"]["straighten"]
    assert h["laser_fit"]["chosen"] == "joint" and h["correction_mm"] == pytest.approx(far(got, stage.track), abs=1e-3)
    assert h["loops_accepted"] == st["loops"] <= h["loop_candidates"] and h["residual_mm"] is None
    view = stage.X.get(stage.url + "/process/trajectory.json").json()
    assert view["straightened"] is not None and len(view["loops"]) == st["loops"]
    truth = trajectory_errors(RecordingReader(stage.env["rec"]).ground_truth_poses(), [(i, want[i], True) for i in want])
    assert rep["ground_truth"]["after"]["rms_trans_mm"] == pytest.approx(truth["rms_trans_mm"], abs=1e-6)
    assert rep["ground_truth"]["after"] != rep["ground_truth"]["before"]
    stage.stage("fuse", voxel_mm=3.0)
    assert far(stage.path("fuse"), got) < 1e-6


def follow_the_camera_is_the_mesh_again(stage):
    s = stage.state()
    st = s["stages"]["straighten"]
    assert st["state"] == "skipped" and "unchanged" in st["summary"] and s["base"]["stage"] == "track", (st, s["base"])
    assert st["summary"].endswith(SP.BACK_TO_TRACK) and s["edits"] == [] and s["cursor"] == 0 and s["stages"]["fuse"]["state"] == "none"
    assert not (stage.dir / "process" / "straighten").exists() and not (stage.dir / "process" / "fuse").exists()
    for name in ("trajectory.csv", "laser_points.ply"):
        assert (stage.dir / "result" / name).read_bytes() == (stage.dir / "process" / "track" / name).read_bytes()
    assert stage.read("result/report.json")["health"]["straighten"]["changed"] is False
    F = SP._read_stage_mesh(stage.dir / "process" / "track" / "mesh.ply")[1]
    assert s["base"]["triangles"] == len(F)
    return st["summary"]


def test_straighten_again_that_changes_nothing_goes_back_to_follow_the_camera(stage):
    stage.stage("straighten")
    stage.stage("fuse", voxel_mm=3.0)
    stage.X.run_job(stage.env, stage.X.post(stage.url + "/process/edits", {"op": "fill_holes", "params": {"max_hole_mm": 5}}), "mesh_edit")
    stage.lasers(False)  # the setting was switched off
    stage.stage("straighten")
    assert "laser lines" not in follow_the_camera_is_the_mesh_again(stage)
    stage.stage("fuse", voxel_mm=3.0)  # a mesh from the path that is the scan's now
    assert far(stage.path("fuse"), stage.track) < 1e-6
    # nothing had moved the scan: its mesh and its edits stay
    stage.X.run_job(stage.env, stage.X.post(stage.url + "/process/edits", {"op": "fill_holes", "params": {"max_hole_mm": 5}}), "mesh_edit")
    before = stage.state()
    stage.stage("straighten")
    s = stage.state()
    assert s["base"] == before["base"] and s["edits"] == before["edits"] and s["base"]["stage"] == "fuse" and len(s["edits"]) == 1
    assert SP.BACK_TO_TRACK not in s["stages"]["straighten"]["summary"]
    for answer, said in ((RuntimeError("the graphics card went away"), J.COULD_NOT_TRY), ("worse_somewhere", J.NOT_TAKEN)):
        stage.lasers(True)
        stage.answer = turned_and_moved
        stage.stage("straighten")
        assert stage.state()["base"]["stage"] == "straighten"
        stage.answer = answer
        stage.stage("straighten")
        assert said + " " + SP.BACK_TO_TRACK in follow_the_camera_is_the_mesh_again(stage)


def test_when_it_cannot_be_used_the_loops_still_are(stage, monkeypatch):
    from ohs.track import fusion

    stage.quiet = False
    stage.lasers(False)
    stage.stage("straighten")
    today, said = stage.path("straighten"), stage.state()["stages"]["straighten"]["summary"]
    assert said.startswith("Closed") and far(today, stage.track) > 0.1
    stage.lasers(True)
    with monkeypatch.context() as m:  # the laser points cannot be read
        real = fusion._file_sha1

        def locked(p):
            if "track" in str(p) and "tmp" not in str(p):
                raise PermissionError(13, "in use by another program")
            return real(p)

        m.setattr(fusion, "_file_sha1", locked)
        stage.stage("straighten")
    assert stage.tried == 0 and stage.state()["stages"]["straighten"]["summary"] == said
    assert far(stage.path("straighten"), today) < 1e-6
    for cross in (False, True):  # refused: said, but not beside crossings, which do use the laser lines
        stage.answer, stage.cross = "worse_somewhere", cross
        stage.stage("straighten")
        summary = stage.state()["stages"]["straighten"]["summary"]
        if cross:
            assert summary.startswith(said.rstrip(".") + "; then lined the scan up on 999 laser crossings") and J.NOT_TAKEN not in summary
        else:
            assert summary == said + " " + J.NOT_TAKEN
        assert far(stage.path("straighten"), today) < 1e-6


def test_a_cancel_while_it_fits_leaves_the_scan_as_it_was(stage):
    stage.stage("straighten")
    before, files = stage.state(), {p: p.read_bytes() for p in (stage.dir / "result").glob("*.*")}
    stage.answer = hangs
    seen, tried = [], stage.tried
    r = stage.X.post(stage.url + "/process/straighten", {})
    job = f"{stage.env['url']}/api/jobs/{r.json()['id']}"
    end = time.monotonic() + 60.0
    while stage.tried == tried and time.monotonic() < end:
        seen.append(stage.X.get(job).json()["progress"])
        time.sleep(0.05)
    assert stage.tried == tried + 1 and seen == sorted(seen)
    t = time.monotonic()
    stage.X.post(job + "/cancel")
    assert stage.X.wait_job(stage.env, r.json()["id"], 30.0)["state"] == "cancelled" and time.monotonic() - t < 5.0
    s = stage.state()
    assert all(s[k] == before[k] for k in ("stages", "base", "edits", "current")) and not (stage.dir / "process" / "straighten.next").exists()
    assert {p: p.read_bytes() for p in (stage.dir / "result").glob("*.*")} == files


def test_not_at_preview_quality(stage):
    m = stage.env["studio"].processing
    track = m.scan(stage.pid, stage.sid).state["stages"]["track"]
    track["quality"] = "preview"
    try:
        stage.stage("straighten")
    finally:
        track["quality"] = "standard"
    assert stage.tried == 0 and "laser_fit" not in stage.read("process/straighten.json")
    stage.lasers(False)
    assert [m._lasers_in_straighten(q) for q in ("standard", "best", None, "preview")] == [False] * 4
    stage.lasers(True)
    assert [m._lasers_in_straighten(q) for q in ("standard", "best", None, "preview")] == [True, True, True, False]
    assert "not at Preview quality" in _KEY_DOCS["process.straighten_lasers"]
