"""What a frame's pictures alone decide is made before its turn, in helper threads, with the same results (2026-12-27).

``FramePipeline.prepare`` has the rectified pair, the near check's measurement and the laser lines of a frame made ahead;
``process_recording`` asks for it as each frame is read. Here: the work is done in the helpers and once a frame; the
files and the report (all but the times) are those of a pass without it; whatever does not fit or goes wrong ahead is
made in the frame's own turn; the helpers end. "Ahead" is shown with counts and events, never with a time measured."""
from __future__ import annotations

import json
import shutil
import threading
from dataclasses import replace

import cv2
import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs.app import pipeline as L  # noqa: E402
from ohs.app import process as P  # noqa: E402
from ohs.calib import selfcal  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.track.posegraph import read_trajectory  # noqa: E402
from ohs.vision.depth import DepthParams  # noqa: E402
from ohs.vision.near_depth import NearDepth  # noqa: E402
from ohs.vision.rectify import Rectifier  # noqa: E402
from recordings import scan_recording  # noqa: E402

N = 6
SIZE = (640, 400)
WAIT = 20.0  # an event that never comes fails the test after this long (s)
HELPER = "ohs-prepare"
#: the report's keys that hold a time measured or a place on the disk
TIMES = {"timings_ms", "wall_time_s", "extract_ms", "total_ms", "ms", "read_s", "write_s", "out_dir", "files", "recording"}


def _threads():
    return [t.name for t in threading.enumerate()
            if t.name.startswith((HELPER, "ohs-depth", "ohs-laser", "ohs-frame-reader"))]


class _Work:
    """The thread of each rectified pair, near measurement and line extraction of the pass (not the health check's)."""

    def __init__(self, monkeypatch):
        self.cond = threading.Condition()
        self.by: dict[str, list[str]] = {"pair": [], "near": [], "agree": [], "lines": []}
        for owner, name, key in ((Rectifier, "rectify", "pair"), (NearDepth, "_near", "near"),
                                 (NearDepth, "_agree", "agree"), (L, "extract_laser_lines", "lines")):
            monkeypatch.setattr(owner, name, self._told(getattr(owner, name), key))

    def _told(self, real, key):
        def fn(*a, **kw):
            try:
                return real(*a, **kw)
            finally:
                me = threading.current_thread().name
                if not me.startswith("ohs-health"):
                    with self.cond:
                        self.by[key].append(me)
                        self.cond.notify_all()
        return fn

    def helped(self, key):
        return sum(t.startswith(HELPER) for t in self.by[key])

    def wait(self, **n) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: all(self.helped(k) >= v for k, v in n.items()), timeout=WAIT)


def _let_helpers_go_first(monkeypatch, work, n, **per_frame):
    """Each ``process`` begins when the helpers have done the work of its frame and of the one after it."""
    real, came, k = L.FramePipeline.process, [], [0]

    def process(self, frame, *a, **kw):
        k[0] += 1
        if all(came):  # one wait in vain is enough
            came.append(work.wait(**{key: m * min(k[0] + 1, n) for key, m in per_frame.items()}))
        return real(self, frame, *a, **kw)

    monkeypatch.setattr(L.FramePipeline, "process", process)
    return came


def _without(monkeypatch):
    monkeypatch.setattr(L.FramePipeline, "prepare", lambda *a, **kw: None, raising=False)


def _params(folder=None, pipeline=None, **kw):
    pp = L.PipelineParams(depth=DepthParams(flip_average=False)) if pipeline is None else pipeline
    return P.ProcessParams(pipeline=pp, export=("ply",), depth_cache_dir=None if folder is None else str(folder), **kw)


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in TIMES}
    return [_strip(v) for v in x] if isinstance(x, list) else x


def _result(out):
    files = {f.name: f.read_bytes() for f in sorted(out.iterdir()) if f.suffix in (".ply", ".csv", ".npz")}
    assert {"mesh.ply", "laser_points.ply", "trajectory.csv"} <= set(files)
    return files, _strip(json.loads((out / "report.json").read_text(encoding="utf-8")))


def _same(a, b):
    (fa, ra), (fb, rb) = _result(a), _result(b)
    assert {k: v == fb.get(k) for k, v in fa.items()} == dict.fromkeys(fb, True)
    assert ra == rb


def _poses(out):
    return {int(i): np.asarray(T) for i, _, ok, T in read_trajectory(out / "trajectory.csv") if ok}


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("pa") / "rec", n_frames=N, image_size=SIZE, realistic=True, seed=4,
                          depth_every=0)


@pytest.fixture(scope="module")
def rec_turn(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("pat") / "rec", n_frames=12, fps=60.0, image_size=SIZE,
                          realistic=True, seed=3, depth_every=0, light="in_turn")


# =============================================================================================== whole passes
@pytest.mark.parametrize("cached", [False, True])
def test_a_tracked_pass_has_its_frames_prepared_by_the_helpers(rec, tmp_path, monkeypatch, cached):
    with monkeypatch.context() as m:
        _without(m)
        P.process_recording(rec, tmp_path / "ref", params=_params(tmp_path / "dc_ref" if cached else None))
    work = _Work(monkeypatch)
    came = _let_helpers_go_first(monkeypatch, work, N, pair=1, near=1, lines=2)
    P.process_recording(rec, tmp_path / "got", params=_params(tmp_path / "dc" if cached else None))
    assert came == [True] * N, "nothing was made ahead of its frame"
    assert {k: (len(v), work.helped(k)) for k, v in work.by.items() if k != "agree"} == {
        "pair": (N, N), "near": (N, N), "lines": (2 * N, 2 * N)}, "not once a frame, in a helper"
    _same(tmp_path / "got", tmp_path / "ref")
    if cached:  # what is kept for the next pass is the same too
        a, b = (json.loads((tmp_path / d / "near.json").read_text()) for d in ("dc", "dc_ref"))
        assert a == b and len(a["near"]) == N
    assert not _threads()


def test_a_pass_at_given_poses_has_its_pairs_and_lines_made_ahead_and_no_kept_check_again(rec, tmp_path, monkeypatch):
    dc = tmp_path / "dc"
    P.process_recording(rec, tmp_path / "track", params=_params(dc))
    poses = _poses(tmp_path / "track")
    n = len(poses)
    with monkeypatch.context() as m:
        _without(m)
        P.process_recording(rec, tmp_path / "ref", params=_params(dc), poses=poses)
    work = _Work(monkeypatch)
    came = _let_helpers_go_first(monkeypatch, work, n, pair=1, lines=2)
    P.process_recording(rec, tmp_path / "got", params=_params(dc), poses=poses)
    assert came == [True] * n
    assert (len(work.by["pair"]), len(work.by["lines"]), work.by["near"]) == (n, 2 * n, [])
    _same(tmp_path / "got", tmp_path / "ref")
    assert not _threads()


def test_frames_in_turn_are_prepared_for_the_light_they_hold(rec_turn, tmp_path, monkeypatch):
    """Dot frames: the pair and the near check, no lines. Laser frames: the pair and the lines, no near check."""
    with monkeypatch.context() as m:
        _without(m)
        ref = P.process_recording(rec_turn, tmp_path / "ref", params=_params())
    dots = ref["frames"]["processed"]
    lasers = ref["frames_in_turn"]["laser_frames"]["candidates"]
    work = _Work(monkeypatch)
    came, k, real = [], [0], L.FramePipeline._check_open

    def frame_begins(self):  # process and laser_frame both begin with it
        k[0] += 1
        if all(came):
            came.append(work.wait(pair=min(k[0], dots + lasers)))
        return real(self)

    monkeypatch.setattr(L.FramePipeline, "_check_open", frame_begins)
    P.process_recording(rec_turn, tmp_path / "got", params=_params())
    assert all(came) and work.helped("pair") == len(work.by["pair"]) == dots + lasers
    assert len(work.by["near"]) == dots and len(work.by["lines"]) == 2 * lasers
    _same(tmp_path / "got", tmp_path / "ref")
    poses = _poses(tmp_path / "ref")
    with monkeypatch.context() as m:
        _without(m)
        P.process_recording(rec_turn, tmp_path / "ref2", params=_params(), poses=poses)
    P.process_recording(rec_turn, tmp_path / "got2", params=_params(), poses=poses)
    _same(tmp_path / "got2", tmp_path / "ref2")


def _dark_frame(rec, to, k):
    """``rec`` with picture ``k`` black: that frame has no depth and is lost."""
    shutil.copytree(rec, to)
    f = to / "frames" / RecordingReader(to)._files[k]
    img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(f), np.zeros_like(img))
    return to


def _cut(rec, to, a, b):
    shutil.copytree(rec, to)
    t = RecordingReader(to).times()
    ev = to / "events.csv"
    if not ev.exists():
        ev.write_text("t_host,kind,value\n", encoding="utf-8")
    with open(ev, "a", newline="", encoding="utf-8") as fh:
        fh.write(f'{t[b]:.6f},cut,"{t[a]:.6f},{t[b]:.6f}"\n')
    return to


@pytest.mark.parametrize("case", ["no_depth_ahead", "no_lasers", "near", "near_no_depth_ahead", "lost", "cut", "markers"])
def test_the_results_are_those_of_a_pass_without_it(rec, tmp_path, monkeypatch, case):
    kw, pp, src = {}, None, rec
    if case.endswith("no_depth_ahead"):
        kw["depth_ahead"] = False
    if case.startswith("near"):  # most of the part lies nearer than this cut: verified and searched wide
        pp = L.PipelineParams(depth=DepthParams(flip_average=False, min_depth_mm=320.0), near_depth="on")
    elif case == "no_lasers":
        pp = L.PipelineParams(depth=DepthParams(flip_average=False), use_lasers=False)
    elif case == "markers":
        pp = L.PipelineParams(mode="markers", integrate_depth=False)
    elif case == "lost":
        src = _dark_frame(rec, tmp_path / "rec", 3)
    elif case == "cut":
        src = _cut(rec, tmp_path / "rec", 2, 3)
    with monkeypatch.context() as m:
        _without(m)
        ref = P.process_recording(src, tmp_path / "ref", params=_params(pipeline=pp, **kw))
    if case.startswith("near"):
        assert ref["params"]["near_depth"]["frames_wide"] > 0
    elif case == "lost":
        assert ref["frames"]["tracked"] < N
    elif case == "cut":
        assert ref["frames"]["cut"] == 2
    work = _Work(monkeypatch)
    P.process_recording(src, tmp_path / "got", params=_params(pipeline=pp, **kw))
    assert work.helped("pair") > 0
    if case.startswith("near"):
        assert work.helped("agree") > 0
    assert len(work.by["lines"]) == (0 if case == "no_lasers" else 2 * ref["frames"]["processed"])
    _same(tmp_path / "got", tmp_path / "ref")
    assert not _threads()


@pytest.mark.parametrize("how", ["cancel", "unreadable"])
def test_a_pass_that_ends_early_leaves_no_helper(rec, tmp_path, monkeypatch, how):
    src = rec
    if how == "unreadable":
        shutil.copytree(rec, tmp_path / "rec")
        src = tmp_path / "rec"
        (src / "frames" / RecordingReader(src)._files[3]).unlink()
    seen, there = [], []

    def progress(k, n, res):
        seen.append(k)
        there.extend(t for t in _threads() if t.startswith(HELPER))
        if how == "cancel" and k == 1:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError if how == "cancel" else OSError):
        P.process_recording(src, tmp_path / "out", params=_params(), progress=progress)
    assert len(seen) == (2 if how == "cancel" else 3)  # every frame before it was handled
    assert there and not _threads()


def test_the_reader_ends_before_the_helpers_and_those_before_the_depth_cache(rec, tmp_path, monkeypatch):
    order = []
    real_pipe, real_cache = L.FramePipeline.close, P.DepthCache.close

    def pipe_close(self):
        order.append(("pipe", [t for t in _threads() if t.startswith("ohs-frame-reader")]))
        real_pipe(self)

    def cache_close(self, *a, **kw):
        order.append(("cache", [t for t in _threads() if t.startswith((HELPER, "ohs-frame-reader"))]))
        return real_cache(self, *a, **kw)

    monkeypatch.setattr(L.FramePipeline, "close", pipe_close)
    monkeypatch.setattr(P.DepthCache, "close", cache_close)
    helpers = []
    P.process_recording(rec, tmp_path / "out", params=_params(tmp_path / "dc"),
                        progress=lambda k, n, res: helpers.extend(t for t in _threads() if t.startswith(HELPER)))
    assert helpers and order == [("pipe", []), ("cache", [])]


# =============================================================================================== one frame
@pytest.fixture()
def pipe(rec):
    reader = RecordingReader(rec)
    with L.FramePipeline(reader.calibration(), L.PipelineParams(
            depth=DepthParams(flip_average=False, min_depth_mm=320.0), near_depth="on", tracking=False,
            use_imu=False)) as p:
        yield p


def _frame(rec, i=2):
    return RecordingReader(rec).frame(i)


def _lines(x):
    return None if x is None else [getattr(x, n).tobytes() for n in ("vertical", "horizontal", "vertical_strength",
                                                                    "horizontal_strength", "vertical_segment",
                                                                    "horizontal_segment")]


def _one(res):
    near = res.extra.get("near")
    return (res.left_r.tobytes(), res.right_r.tobytes(), res.depth.tobytes(), _lines(res.lines), _lines(res.lines_right),
            {k: v.tobytes() for k, v in res.laser_points.items()}, near)


EYE = np.eye(4)


def test_a_prepared_frame_gives_the_same_and_nothing_is_made_again(pipe, rec, monkeypatch):
    ref = _one(pipe.process(_frame(rec), pose=EYE))
    pipe.forget_near()
    work = _Work(monkeypatch)
    f = _frame(rec)
    pipe.prepare(f)
    assert work.wait(pair=1, near=1, lines=2)
    assert _one(pipe.process(f, pose=EYE)) == ref
    assert [len(work.by[k]) for k in ("pair", "near", "lines")] == [1, 1, 2]
    g = _frame(rec)  # the same picture in another frame object: made in its own turn
    pipe.forget_near()
    assert _one(pipe.process(g, pose=EYE)) == ref
    assert [len(work.by[k]) - work.helped(k) for k in ("pair", "near", "lines")] == [1, 1, 2]


def test_the_switch_is_taken_from_the_memory_at_the_frames_turn(pipe, rec, monkeypatch):
    """What was measured ahead is between the hold line and the switch's: on only when the frame before was."""
    monkeypatch.setattr(NearDepth, "_near", lambda self, a, b: (np.ones((10, 100), bool), np.arange(1000).reshape(10, 100) < 20))
    monkeypatch.setattr(NearDepth, "_agree", lambda self, a, b, near: (1.0, 1.0))
    for was_on in (True, False, True):
        f = _frame(rec)
        pipe._near_on = not was_on
        pipe.prepare(f, lasers=False)
        f._prepared.near.result(WAIT)
        pipe._near_on = was_on
        assert pipe.process(f, pose=EYE).extra["near"]["wide"] is was_on


@pytest.mark.parametrize("what", ["laser", "near", "rectifier", "pictures"])
def test_what_was_made_under_other_settings_is_not_used(pipe, rec, monkeypatch, what):
    f = _frame(rec)
    pipe.prepare(f)
    for fut in (f._prepared.pair, f._prepared.near, *f._prepared.lines):
        fut.result(WAIT)
    if what == "laser":
        pipe.laser_params.min_contrast = 60.0  # changed in place, too
    elif what == "near":
        pipe.near = NearDepth(pipe.K, pipe.baseline, pipe.image_size, 260.0, pipe.near.z_min, far_mm=pipe.near.far)
    elif what == "rectifier":
        r = pipe.rectifier
        pipe.rectifier = Rectifier(r.raw_calib, r.scale, interpolation=cv2.INTER_NEAREST)
    else:
        f.left = _frame(rec, 4).left
    g = replace(f)
    work = _Work(monkeypatch)
    got = _one(pipe.process(f, pose=EYE))
    # what depends on the change is made again, in the frame's turn, the rest is taken
    again = {"laser": (0, 0, 2), "near": (0, 1, 0)}.get(what, (1, 1, 2))
    assert (len(work.by["pair"]), len(work.by["near"]), len(work.by["lines"])) == again
    pipe.forget_near()
    assert got == _one(pipe.process(g, pose=EYE))


@pytest.mark.parametrize("what", ["pair", "near", "lines"])
def test_an_error_ahead_leaves_the_work_to_the_frames_turn_where_it_surfaces(pipe, rec, monkeypatch, what):
    ref = _one(pipe.process(_frame(rec), pose=EYE))
    owner, name = {"pair": (Rectifier, "rectify"), "near": (NearDepth, "_near"), "lines": (L, "extract_laser_lines")}[what]
    real, everywhere = getattr(owner, name), [False]

    def fails(*a, **kw):
        if everywhere[0] or threading.current_thread().name.startswith(HELPER):
            raise RuntimeError("simulated")
        return real(*a, **kw)

    monkeypatch.setattr(owner, name, fails)
    pipe.forget_near()
    f = _frame(rec)
    pipe.prepare(f)
    assert _one(pipe.process(f, pose=EYE)) == ref
    everywhere[0] = True
    f = _frame(rec)
    pipe.prepare(f)
    with pytest.raises(RuntimeError, match="simulated"):
        pipe.process(f, pose=EYE)


def test_work_that_has_not_begun_is_not_waited_for(pipe, rec, monkeypatch):
    """The helpers are held at another frame: this one is made in its own turn, whole."""
    ref = _one(pipe.process(_frame(rec), pose=EYE))
    go, real, gave_up = threading.Event(), Rectifier.rectify, []

    def held(self, a, b):
        if threading.current_thread().name.startswith(HELPER) and not go.wait(WAIT):
            gave_up.append(1)
        return real(self, a, b)

    monkeypatch.setattr(Rectifier, "rectify", held)
    for _ in range(L.PREPARE_THREADS):
        pipe.prepare(_frame(rec, 1))
    f = _frame(rec)
    pipe.prepare(f)
    pipe.forget_near()
    try:
        assert _one(pipe.process(f, pose=EYE)) == ref
        assert not gave_up, "the frame waited for the helpers"
    finally:
        go.set()


def test_two_frames_checked_at_once_have_a_matcher_each(pipe, rec, monkeypatch):
    """OpenCV's matcher keeps buffers: no two threads share one, and the pass's own is not the helpers'."""
    both = threading.Barrier(2, timeout=WAIT)
    real, used = NearDepth._near, []

    def near(self, a, b):
        used.append((threading.current_thread().name, id(self), id(self._sq)))
        both.wait()
        return real(self, a, b)

    monkeypatch.setattr(NearDepth, "_near", near)
    monkeypatch.setattr(L.os, "cpu_count", lambda: 16)
    fs = [_frame(rec, i) for i in (1, 2)]
    for f in fs:
        pipe.prepare(f, lasers=False)
    got = [f._prepared.near.result(WAIT) for f in fs]
    assert len({u[0] for u in used}) == len({u[1] for u in used}) == len({u[2] for u in used}) == 2
    assert id(pipe.near._sq) not in {u[2] for u in used}
    monkeypatch.setattr(NearDepth, "_near", real)
    for f, nc in zip(fs, got):
        ref = pipe.near.check(*pipe.rectifier.rectify(f.left, f.right))
        assert (nc.share, nc.picture, nc.agree) == (ref.share, ref.picture, ref.agree)


def test_a_check_kept_by_an_earlier_pass_is_not_made_ahead(pipe, rec, tmp_path, monkeypatch):
    pipe.depth_cache = c = P.DepthCache(tmp_path / "dc")
    pipe.process(_frame(rec), pose=EYE)
    kept = dict(c._near)
    work = _Work(monkeypatch)
    f = _frame(rec)
    pipe.prepare(f)
    assert f._prepared.near.result(WAIT) is None and not work.by["near"]
    assert c.stats()["near_hits"] == 0  # only the pass's own look counts
    pipe.process(f, pose=EYE)
    assert not work.by["near"] and c.stats()["near_hits"] == 1 and c._near == kept and len(kept) == 1
    c.remove()


def test_a_closed_pipeline_prepares_nothing(rec):
    p = L.FramePipeline(RecordingReader(rec).calibration(), L.PipelineParams(tracking=False, use_imu=False))
    p.prepare(_frame(rec))
    p.close()
    assert not _threads()
    f = _frame(rec)
    p.prepare(f)
    assert not _threads() and getattr(f, "_prepared", None) is None


def test_a_scan_that_does_not_ask_runs_as_before(rec, monkeypatch):
    """The live scan's way: no ``prepare``, so no helper, the lines in the laser threads, the rest in the caller's."""
    reader = RecordingReader(rec)
    work = _Work(monkeypatch)
    me = threading.current_thread().name
    fs = [reader.frame(i) for i in range(3)]
    with L.FramePipeline(reader.calibration(), L.PipelineParams(depth=DepthParams(flip_average=False))) as p:
        for k, f in enumerate(fs):
            p.process(f, ahead=lambda k=k: fs[k + 1] if k + 1 < len(fs) else None)
        assert not [t for t in _threads() if t.startswith(HELPER)]
    assert work.by["pair"] == work.by["near"] == [me] * 3
    assert len(work.by["lines"]) == 6 and all(t.startswith("ohs-laser") for t in work.by["lines"])


# =============================================================================================== the lines' closures
def _closures(reader, monkeypatch, cores, workers=None):
    made, real = [], selfcal.ThreadPoolExecutor

    def pool(max_workers, **kw):
        made.append(max_workers)
        return real(max_workers=max_workers, **kw)

    p = selfcal.SelfCalParams() if workers is None else selfcal.SelfCalParams(workers=workers)
    with monkeypatch.context() as m:
        m.setattr(selfcal, "ThreadPoolExecutor", pool)
        m.setattr("os.cpu_count", lambda: cores)
        c = selfcal.line_closures(reader, reader.calibration(), p)
    return made, c


def test_the_closures_use_the_processors_threads_and_are_the_same_with_any_number(rec, monkeypatch):
    reader = RecordingReader(rec)
    got = {}
    for cores, workers, n in ((None, None, 4), (4, None, 4), (8, None, 6), (16, None, 8), (64, None, 8), (16, 1, 1),
                              (16, 2, 2)):
        made, got[n] = _closures(reader, monkeypatch, cores, workers)
        assert made == [n], (cores, workers)
    ref = vars(got[1])
    assert len(got[1].error) > 100
    for n, c in got.items():
        for k, v in vars(c).items():
            assert np.array_equal(v, ref[k]), (n, k)
    assert selfcal.SelfCalParams().workers == 4  # it stands in the report


def test_the_closures_keep_the_order_of_the_frames(rec, monkeypatch):
    """The first picture is read last: its rows still come first."""
    reader = RecordingReader(rec)
    late = threading.Event()
    read = []

    class Slow:
        def __getattr__(self, k):
            return getattr(reader, k)

        def __len__(self):
            return len(reader)

        def frame(self, i):
            if i == 0:
                assert late.wait(WAIT)
            f = reader.frame(i)
            read.append(i)
            if len(read) == len(reader) - 1:
                late.set()
            return f

    _, a = _closures(Slow(), monkeypatch, 16)
    _, b = _closures(reader, monkeypatch, 16, 1)
    assert read[-1] == 0 and np.array_equal(a.frame, b.frame)
    assert np.array_equal(a.error, b.error) and len(np.unique(a.frame)) > 1
