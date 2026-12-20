"""The picture start in the live pipeline (``FramePipeline.enable_picture_start``; ohs.track.picture_start), its switch
``[live] picture_start`` (off by default), the live session passing it on, and Make mesh never using it.

The pipeline runs on a small simulated recording (tests/recordings.scan_recording) with the live session's settings
(``ohs.app.live.PipelineProcessor``), processor path. Off is off: no worker thread, and the same poses and states as
a pipeline whose step never gives a start. A late step (past the wait limit) and a step that raises give today's
start: the same results, counted.
"""
from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("open3d")

from recordings import scan_recording  # noqa: E402

N_FRAMES = 16


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    """The simulator's default light: the projected dots lit in a dim room (ambient 40)."""
    return scan_recording(tmp_path_factory.mktemp("ps") / "rec", "sphere_on_plane", n_frames=N_FRAMES, fps=30.0,
                          seed=0)


@pytest.fixture(scope="module")
def rec_lit(tmp_path_factory):
    """The same scan in a lit room (ambient 120): the surface's own texture outshines the dots."""
    from ohs.sim.render import RenderParams

    return scan_recording(tmp_path_factory.mktemp("ps") / "rec_lit", "sphere_on_plane", n_frames=N_FRAMES, fps=30.0,
                          seed=0, params=RenderParams(ambient=120.0))


def _live_pipe(rec_path):
    from ohs.app.config import Config
    from ohs.app.live import PipelineProcessor
    from ohs.app.pipeline import FramePipeline
    from ohs.io.recording import RecordingReader

    reader = RecordingReader(rec_path)
    calib = reader.calibration()
    params = PipelineProcessor(calib, Config(), "markerless", use_imu=True, use_lasers=True).params()
    pipe = FramePipeline(calib, params)
    pipe.add_imu(reader.imu_samples())
    return pipe, reader


def _run(pipe, reader, step: int = 2, ahead: bool = False) -> list[tuple]:
    """Every ``step``-th frame (the live tracker follows some of the camera's frames): (ok, T_wc, start, reason,
    the frame's timings, its extra). ``ahead``: each frame's depth begun while the frame before is tracked (the live
    scan's ``[live] depth_ahead``)."""
    out = []
    frames = list(reader.iter_frames(step=step))
    for k, f in enumerate(frames):
        nxt = frames[k + 1] if k + 1 < len(frames) else None
        r = pipe.process(f, ahead=(lambda n=nxt: n) if ahead else None)
        out.append((bool(r.track.ok), np.asarray(r.track.T_wc, dtype=np.float64).copy(), r.track.info.get("start"),
                    r.track.info.get("reason"), dict(r.timings_ms), dict(r.extra)))
    return out


def _threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("ohs-picstart")]


def _same(a: list[tuple], b: list[tuple]) -> None:
    assert len(a) == len(b)
    for k, (x, y) in enumerate(zip(a, b)):
        assert x[0] == y[0] and x[3] == y[3], (k, x[0], y[0], x[3], y[3])
        assert np.array_equal(x[1], y[1]), (k, x[1], y[1])


def _today(rec):
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.picture_start is None
        res = _run(pipe, reader)
        threads = _threads()
    finally:
        pipe.close()
    return res, threads


@pytest.fixture(scope="module")
def today(rec):
    """The pipeline as it is without the switch: its results, and that it made no worker thread."""
    return _today(rec)


@pytest.fixture(scope="module")
def today_lit(rec_lit):
    return _today(rec_lit)


def test_off_is_off(today):
    res, threads = today
    assert threads == []
    assert all(r[2] is None for r in res)  # no "start" in any frame's report
    assert sum(r[0] for r in res) >= len(res) - 1  # the simulated scan is tracked


def _never(ref, L, X_pred, have):
    from ohs.track.picture_start import StepResult

    return StepResult(None, "few_tracks")


def test_a_step_that_never_gives_a_start_changes_no_pose(rec, today):
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        pipe.picture_start._run_step = _never
        res = _run(pipe, reader)
        s = pipe.picture_start.stats()
    finally:
        pipe.close()
    _same(res, today[0])
    assert all(r[2] in (None, "prediction") for r in res)
    assert s["used"] == 0 and s["not_used"].get("few_tracks", 0) >= 1
    assert s["attempts"] == s["used"] + sum(s["not_used"].values()) + s["late"] + s["errors"]
    assert _threads() == []  # closed with the pipeline


def test_a_late_step_gives_todays_start_and_is_counted(rec, today):
    """The slow step would pass, with a start 30 mm off: past the wait limit it is never used, by its own frame or
    any later one (the results are today's, bit for bit). While it still runs, the next frames get no step (busy)."""
    from ohs.geometry import make_se3
    from ohs.track.picture_start import PictureStartParams, StepResult

    def slow(ref, L, X_pred, have):
        # far past the wait limit, and still running when the next frame asks: on a PC where a frame takes longer
        # than the sleep, it goes on until a frame has found it busy (60 s at most, then the test says so)
        time.sleep(0.6)
        end = time.monotonic() + 60.0
        while not pipe.picture_start.counts["not_used"].get("busy", 0) and time.monotonic() < end:
            time.sleep(0.01)
        return StepResult(X_pred @ make_se3(np.eye(3), np.array([30.0, 0.0, 0.0])), "", "gyro")

    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start(PictureStartParams(wait_ms=20.0))
        pipe.picture_start._run_step = slow
        res = _run(pipe, reader)
        s = pipe.picture_start.stats()
    finally:
        pipe.close()
    _same(res, today[0])
    assert s["late"] >= 1 and s["used"] == 0, s
    assert s["not_used"].get("busy", 0) >= 1, s
    assert s["attempts"] == s["used"] + sum(s["not_used"].values()) + s["late"] + s["errors"]


def test_a_step_that_raises_gives_todays_start_is_counted_and_logged_once(rec, today, caplog):
    def boom(ref, L, X_pred, have):
        raise RuntimeError("the step broke")

    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        pipe.picture_start._run_step = boom
        with caplog.at_level(logging.WARNING, logger="ohs.track.picture_start"):
            res = _run(pipe, reader)
        s = pipe.picture_start.stats()
    finally:
        pipe.close()
    _same(res, today[0])
    assert s["errors"] >= 2 and s["used"] == 0, s
    assert len([r for r in caplog.records if "picture start failed" in r.getMessage()]) == 1


def test_with_the_dots_lit_in_a_dim_room_the_step_sees_the_light_fixed_to_the_scanner(rec, today):
    """The dots stay put in the picture while the scanner moves: every step there is refused (static_light) and the
    scan is today's, bit for bit (before the guard the step proposed "no motion" here)."""
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        res = _run(pipe, reader)
        s = pipe.picture_start.stats()
    finally:
        pipe.close()
    _same(res, today[0])
    assert s["used"] == 0 and s["not_used"].get("static_light", 0) >= len(res) - 2, s


def test_on_the_simulated_scan_the_start_is_used_and_tracks_no_worse(rec_lit, today_lit):
    rec, today = rec_lit, today_lit
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        res = _run(pipe, reader)
        s = pipe.picture_start.stats()
        assert _threads() != []  # the worker
    finally:
        pipe.close()
    assert _threads() == []
    print("picture start on the simulated scan:", s)
    assert s["used"] >= 1, s
    assert s["attempts"] == s["used"] + sum(s["not_used"].values()) + s["late"] + s["errors"]
    assert s["cost_ms"]["median"] is not None and s["cost_ms"]["samples"] >= 1
    # the frame's wait for the step: in its timings and in the numbers; the limit named as a limit
    assert s["waited_ms"]["samples"] >= 1 and s["waited_ms"]["median"] is not None and s["waited_ms"]["p90"] is not None
    assert s["wait_limit_ms"] == 40.0 and "wait_ms" not in s
    assert sum("picture_start_wait" in r[4] for r in res) == s["waited_ms"]["samples"]
    assert all(r[4]["picture_start_wait"] <= r[4]["track"] for r in res if "picture_start_wait" in r[4])
    assert all("picture_start_wait" not in r[4] for r in today[0])
    assert any(r[2] == "picture" for r in res)
    assert sum(r[0] for r in res) >= sum(r[0] for r in today[0])
    gt = reader.ground_truth_poses()
    idx = [int(i) for i in reader.indices[::2]]
    T0 = gt[idx[0]]

    def err(rows):
        return [float(np.linalg.norm((np.linalg.inv(T0) @ gt[i])[:3, 3] - r[1][:3, 3])) for i, r in zip(idx, rows)
                if r[0]]

    e_on, e_off = err(res), err(today[0])
    assert np.mean(e_on) <= np.mean(e_off) + 0.5, (e_on, e_off)


def test_the_switch_is_off_by_default_and_read_from_the_settings(tmp_path):
    from ohs.app.config import Config, LiveConfig, load_config

    assert LiveConfig().picture_start is False and Config().live.picture_start is False
    p = tmp_path / "c.toml"
    p.write_text("[live]\npicture_start = true\n", encoding="utf-8")
    assert load_config(p).live.picture_start is True


def test_make_mesh_never_uses_it_whatever_the_settings_say(rec, tmp_path, monkeypatch):
    """Make mesh's settings made as the Studio makes them (ohs.server.studio.process_params) from a configuration
    with ``[live] picture_start = true``: the picture start is never switched on."""
    from ohs.app import pipeline as P
    from ohs.app.config import Config
    from ohs.app.process import process_recording
    from ohs.io.recording import RecordingReader
    from ohs.server.studio import process_params
    from ohs.track import picture_start as PS

    def refuse(*a, **k):
        raise AssertionError("Make mesh switched the picture start on")

    cfg = Config()
    cfg.live.picture_start = True
    width = int(RecordingReader(rec).calibration().stereo.image_size[0])
    params = process_params(cfg, "markerless", "preview", width)
    monkeypatch.setattr(P.FramePipeline, "enable_picture_start", refuse)
    monkeypatch.setattr(PS.PictureStartRunner, "__init__", refuse)
    rep = process_recording(rec, tmp_path / "out", params=params)
    assert rep["frames"]["tracked"] >= 1, rep["frames"]
    assert _threads() == []


def test_the_reference_picture_and_its_depth_are_of_the_same_accepted_frame(rec):
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        n = 0
        for f in reader.iter_frames(step=2):
            r = pipe.process(f)
            ref = pipe.picture_start.ref
            if r.track.ok:
                assert ref is not None
                assert np.array_equal(ref.L, r.left_r) and np.array_equal(ref.depth, r.depth), f.index
                assert np.array_equal(ref.T_wc, r.track.T_wc)
                n += 1
        assert n >= 4
    finally:
        pipe.close()


def test_reset_forgets_the_reference(rec):
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        for k, f in enumerate(reader.iter_frames(step=2)):
            pipe.process(f)
            if k == 3:
                break
        assert pipe.picture_start.ref is not None
        pipe.reset()
        assert pipe.picture_start.ref is None and pipe.picture_start.carry is None
    finally:
        pipe.close()


def test_the_end_of_a_scan_does_not_wait_for_a_step_in_flight(rec):
    from ohs.track.picture_start import PictureStartParams, StepResult

    gate = threading.Event()

    def hung(ref, L, X_pred, have):
        gate.wait(10.0)
        return StepResult(None, "few_tracks")

    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start(PictureStartParams(wait_ms=10.0))
        pipe.picture_start._run_step = hung
        frames = iter(reader.iter_frames(step=2))
        for _ in range(4):
            pipe.process(next(frames))
        s = pipe.picture_start.stats()
        t0 = time.perf_counter()
        pipe.close()
        took = time.perf_counter() - t0
    finally:
        gate.set()
    assert s["late"] == 1 and s["not_used"].get("busy", 0) == 2, s
    assert took < 2.0, took  # the step hangs for 10 s


def test_with_the_depth_begun_ahead_the_start_still_works(rec_lit, today_lit):
    """``[live] depth_ahead``: a frame's picture is rectified while the frame before is tracked, but its step can
    only begin when that frame's tracking is known, at the start of its own turn (its depth is then mostly made), so
    the frame waits for most of the step. It is used, and the scan is tracked no worse."""
    rec, today = rec_lit, today_lit
    pipe, reader = _live_pipe(rec)
    try:
        assert pipe.enable_picture_start()
        res = _run(pipe, reader, ahead=True)
        s = pipe.picture_start.stats()
    finally:
        pipe.close()
    assert sum(bool(r[5].get("depth_ahead")) for r in res) >= len(res) - 2  # the depth was begun ahead
    assert s["used"] >= 1 and sum(r[2] == "picture" for r in res) == s["used"], s
    assert sum(r[0] for r in res) >= sum(r[0] for r in today[0])


# --------------------------------------------------------------------------- the live session
class _Hub:
    def publish_json(self, *a, **k):
        pass

    def publish_binary(self, *a, **k):
        pass

    def wants(self, kind):
        return False

    def preview_hz(self):
        return 1.0


class _Runner:
    def stats(self):
        return {"on": True, "attempts": 3, "used": 2}


class _Pipe:
    """Stands in for FramePipeline in the session: records whether the switch was passed on."""

    def __init__(self, calib=None, params=None):
        self.enabled = 0
        self.picture_start = None
        self.markerless = None
        self.near_end_mm = 150.0

    def enable_picture_start(self, params=None):
        self.enabled += 1
        self.picture_start = _Runner()
        return True

    def close(self):
        pass


def _session(tmp_path, on: bool):
    from ohs.app.config import Config
    from ohs.server.session import ScanSession
    from ohs.sim.nominal import nominal_calibration

    cfg = Config()
    cfg.live.picture_start = on
    return ScanSession(calib=nominal_calibration((640, 400)), mode="markerless", rec_dir=tmp_path / "rec",
                       project_id="p", scan_id="s", cfg=cfg, hub=_Hub(), use_imu=False, use_lasers=False)


@pytest.mark.parametrize("on", [True, False])
def test_the_live_session_passes_the_switch_on(tmp_path, monkeypatch, on):
    import ohs.app.pipeline as P
    import ohs.server.session as S

    made = []

    def fake(calib, params):
        made.append(_Pipe())
        return made[-1]

    monkeypatch.setattr(P, "FramePipeline", fake)
    monkeypatch.setattr(S.ViewTools, "from_pipeline", staticmethod(lambda pipe, rng: SimpleNamespace()))
    s = _session(tmp_path, on)
    s._stop_evt.set()  # the loop ends at once
    s._run()
    assert made and made[0].enabled == (1 if on else 0)
    st = s.live_stats()
    if on:
        assert st["picture_start"] == {"on": True, "attempts": 3, "used": 2}
    else:
        assert "picture_start" not in st
    closed = {}

    class _Rec:
        def close(self, **meta):
            closed.update(meta)
            return {"n_frames": 0, "duration_s": 0.0, "error": None}

    s._recorder = _Rec()
    s._last_left = None
    s.stop()
    if on:
        assert closed["live_stats"]["picture_start"] == {"on": True, "attempts": 3, "used": 2}
    else:
        assert "picture_start" not in closed["live_stats"]


def test_the_steps_strength_goes_with_its_start_into_the_tracker(rec_lit):
    """Every frame given a picture start also gets the step's strength (for the weak-view gate), as the runner judged
    it; a frame without one gets neither."""
    pipe, reader = _live_pipe(rec_lit)
    calls = []
    try:
        assert pipe.enable_picture_start()
        real = pipe.tracker.track

        def spy(*a, **kw):
            calls.append((kw.get("T_start") is not None, kw.get("start_strong", "missing"),
                          pipe.picture_start.last_start_strong))
            return real(*a, **kw)

        pipe.tracker.track = spy
        _run(pipe, reader)
    finally:
        pipe.close()
    with_start = [c for c in calls if c[0]]
    assert with_start, calls
    assert all(isinstance(c[1], bool) and c[1] == c[2] for c in with_start), with_start
    assert all(c[1] == "missing" for c in calls if not c[0]), calls
