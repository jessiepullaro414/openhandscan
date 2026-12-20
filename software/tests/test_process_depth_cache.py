"""Make mesh keeps each frame's depth for its later passes (FEATURE_PLAN X4q-6, 2026-12-15; ``ProcessParams.depth_cache_dir``,
off by default): a later pass that would make the same depth of the same frame with the same settings and calibration
reads it instead of matching again.

The guards: a pass with the cache gives byte for byte the files it gives without it (the first pass, which fills it,
and the later one, which reads it); a kept depth is never used for another frame (same index, other pictures), other
settings or another calibration; a damaged file, a full disk or a write that fails only make the pass match again;
the folder and the writer thread go away with ``remove``."""
from __future__ import annotations

import dataclasses
import shutil
import threading

import numpy as np
import pytest

pytest.importorskip("open3d")

from recordings import scan_recording  # noqa: E402

N = 6


def _writer_threads():
    return [t for t in threading.enumerate() if t.name.startswith("ohs-depth-cache")]


# =============================================================================================== the cache itself
def _arrays(seed: int, shape=(40, 64)):
    rng = np.random.default_rng(seed)
    d = rng.uniform(150, 450, shape).astype(np.float32)
    d[rng.random(shape) < 0.4] = 0.0
    s = np.where(d > 0, rng.uniform(0.01, 2.0, shape), 0.0).astype(np.float32)
    return d, s


def test_a_kept_depth_comes_back_bit_for_bit(tmp_path):
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    d, s = _arrays(1)
    c.put("k1", 7, d, s, "gpu")
    c.put("k2", 8, d * 2, None, "cpu")
    c.flush()
    got = c.get("k1", 7)
    assert got is not None and np.array_equal(got[0], d) and np.array_equal(got[1], s) and got[2] == "gpu"
    got = c.get("k2", 8)
    assert got is not None and np.array_equal(got[0], d * 2) and got[1] is None and got[2] == "cpu"
    assert c.get("k3", 7) is None and c.get("k1", 8) is None  # another key, or the key under another frame index
    st = c.stats()
    assert st["hits"] == 2 and st["misses"] == 2 and st["kept"] == 2
    c.remove()
    assert not (tmp_path / "dc").exists() and not _writer_threads()


def test_a_damaged_file_is_a_miss_and_goes(tmp_path):
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    d, s = _arrays(2)
    c.put("k1", 3, d, s, "gpu")
    c.flush()
    (f,) = list((tmp_path / "dc").glob("*.depth"))
    raw = bytearray(f.read_bytes())
    raw[-10] ^= 0xFF  # a flipped byte, and the end cut off
    f.write_bytes(bytes(raw[:-3]))
    assert c.get("k1", 3) is None and not f.exists()
    assert c.stats()["damaged"] == 1
    c.remove()


def test_odd_values_come_back_bit_for_bit(tmp_path):
    """Only +0.0 is left out of the file: NaN, infinity, -0.0 and a sigma that is not exactly where the depth is all
    come back with the same bits."""
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    d, s = _arrays(5, shape=(37, 61))  # a pixel count that is no multiple of 8
    d[0, :4] = [np.nan, -0.0, np.inf, -np.inf]
    s2 = s.copy()
    s2[1, :] = 0.5  # a sigma where there is no depth, and none where there is one
    s2[2, :] = 0.0
    s2[3, 0] = np.nan
    empty = np.zeros_like(d)
    for i, (dd, ss) in enumerate([(d, s), (d, s2), (d, None), (empty, empty), (empty, s2)]):
        c.put(f"k{i}", i, dd, ss, "gpu")
        c.flush()
        got = c.get(f"k{i}", i)
        assert got is not None and got[0].tobytes() == dd.tobytes()
        assert (got[1] is None) if ss is None else (got[1].tobytes() == ss.tobytes())
        assert got[0].flags.writeable
    c.remove()


def test_a_changed_byte_is_a_miss(tmp_path):
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    c.put("k1", 3, *_arrays(6), "gpu")
    c.flush()
    (f,) = list((tmp_path / "dc").glob("*.depth"))
    raw = bytearray(f.read_bytes())
    raw[-10] ^= 0x01  # same length, one bit of one value
    f.write_bytes(bytes(raw))
    assert c.get("k1", 3) is None and not f.exists() and c.stats()["damaged"] == 1
    c.remove()


def test_a_kept_near_check_comes_back_the_same(tmp_path):
    """The near checks kept beside the depth: the same numbers for the next pass (another object on the folder), the
    first one kept wins, a damaged file only means they are made again."""
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    assert c.get_near("a") is None
    c.put_near("a", 0.1 + 0.2, 1 / 3, None)
    c.put_near("b", 0.25, 0.0625, 0.7)
    c.put_near("a", 9.0, 9.0, 9.0)
    assert c.get_near("a") == (0.1 + 0.2, 1 / 3, None)
    c.flush()
    c.close()
    c2 = DepthCache(tmp_path / "dc")
    assert c2.get_near("a") == (0.1 + 0.2, 1 / 3, None) and c2.get_near("b") == (0.25, 0.0625, 0.7)
    assert c2.get_near("c") is None
    st = c2.stats()
    assert st["near_kept"] == 2 and st["near_hits"] == 2
    c2.close()
    (tmp_path / "dc" / "near.json").write_text("{not json", encoding="utf-8")
    c3 = DepthCache(tmp_path / "dc")
    assert c3.get_near("a") is None
    c3.remove()


def test_a_full_disk_keeps_nothing_and_fails_nothing(tmp_path):
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc", reserve_bytes=1 << 62)  # never that much free
    c.put("k1", 1, *_arrays(3), "gpu")
    c.flush()
    assert c.get("k1", 1) is None
    st = c.stats()
    assert st["kept"] == 0 and st["skipped_space"] == 1
    c.remove()


def test_a_write_that_fails_only_skips(tmp_path, monkeypatch):
    from ohs.app import process as P

    c = P.DepthCache(tmp_path / "dc")

    def broken(*a, **k):
        raise OSError("simulated disk error")

    monkeypatch.setattr(P.DepthCache, "_write", broken)
    c.put("k1", 1, *_arrays(4), "gpu")
    c.flush()
    assert c.get("k1", 1) is None and c.stats()["write_errors"] == 1
    c.remove()
    assert not _writer_threads()


# =============================================================================================== the pipeline's key
@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("dc") / "rec", n_frames=N, image_size=(640, 400), realistic=True,
                          seed=4, depth_every=0)


@pytest.fixture(scope="module")
def rec2(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("dc2") / "rec", n_frames=N, image_size=(640, 400), realistic=True,
                          seed=5, depth_every=0)


def _params(**pipe):
    from ohs.app.pipeline import PipelineParams
    from ohs.app.process import ProcessParams
    from ohs.vision.depth import DepthParams

    # the flip given: the tracked pass and the fuses at given poses then make the same depth on the processor too
    # (left to the default it is on for the tracked pass only: X4q-6 notes, "Why the passes' depth differs")
    pp = PipelineParams(depth=DepthParams(flip_average=False), **pipe)
    return ProcessParams(pipeline=pp, export=("ply",))


def test_the_key_names_the_frame_the_settings_and_the_calibration(rec):
    from ohs.app.pipeline import FramePipeline, PipelineParams, depth_cache_key
    from ohs.io.recording import RecordingReader
    from ohs.vision.depth import DepthParams

    rd = RecordingReader(rec)
    calib = rd.calibration()
    f0, f1 = rd.frame(0), rd.frame(1)
    with FramePipeline(calib, _params().pipeline) as a, FramePipeline(calib, _params().pipeline) as b:
        k0 = depth_cache_key(a, f0)
        assert depth_cache_key(b, f0) == k0  # the same for the same frame, settings, calibration
        assert depth_cache_key(a, f1) != k0
        other = dataclasses.replace(f1, index=f0.index, t_host=f0.t_host)  # same index, other pictures
        assert depth_cache_key(a, other) != k0
    with FramePipeline(calib, PipelineParams(depth=DepthParams(flip_average=True))) as c:
        assert depth_cache_key(c, f0) != k0  # other matcher settings
    moved = dataclasses.replace(calib, stereo=dataclasses.replace(calib.stereo, T=calib.stereo.T * 1.001))
    with FramePipeline(moved, _params().pipeline) as d:
        assert depth_cache_key(d, f0) != k0  # another calibration


# =============================================================================================== whole passes
def _files(out):
    return {name: (out / name).read_bytes() for name in ("mesh.ply", "trajectory.csv", "laser_points.ply")
            if (out / name).exists()}


def _poses(out):
    from ohs.track.posegraph import read_trajectory

    return {int(i): np.asarray(T) for i, _, ok, T in read_trajectory(out / "trajectory.csv") if ok}


def test_the_later_pass_reads_the_kept_depth_and_gives_the_same_files(rec, tmp_path):
    from ohs.app.process import process_recording

    # without the cache: Follow the camera, then a fuse at its poses (as Straighten's)
    r1 = process_recording(rec, tmp_path / "a1", params=_params())
    poses = _poses(tmp_path / "a1")
    r2 = process_recording(rec, tmp_path / "a2", params=_params(), poses=poses)
    assert "depth_cache" not in r1 and "depth_cache" not in r2  # off: the report as before
    # with it
    dc = tmp_path / "dc"
    p = dataclasses.replace(_params(), depth_cache_dir=str(dc))
    q1 = process_recording(rec, tmp_path / "b1", params=p)
    assert _files(tmp_path / "b1") == _files(tmp_path / "a1"), "the pass that fills the cache changed its files"
    assert q1["depth_cache"]["kept"] == len(poses) and q1["depth_cache"]["hits"] == 0
    q2 = process_recording(rec, tmp_path / "b2", params=p, poses=poses)
    assert q2["depth_cache"]["hits"] == len(poses) and q2["depth_cache"]["misses"] == 0
    if q1["depth_cache"]["near_kept"]:  # with the near search: its checks are read by the later pass too
        assert q2["depth_cache"]["near_hits"] == len(poses)
    assert _files(tmp_path / "b2") == _files(tmp_path / "a2"), "the pass that reads the cache changed its files"
    assert dc.is_dir() and not _writer_threads()  # kept for the next pass; the writer ends with each pass


def test_a_kept_depth_is_never_used_for_another_recording(rec, rec2, tmp_path):
    """The same frame indices in another recording (other pictures): no hit, and its own files."""
    from ohs.app.process import process_recording

    dc = tmp_path / "dc"
    p = dataclasses.replace(_params(), depth_cache_dir=str(dc))
    process_recording(rec, tmp_path / "one", params=p)
    poses = _poses(tmp_path / "one")
    ref = process_recording(rec2, tmp_path / "ref", params=_params(), poses=poses)
    got = process_recording(rec2, tmp_path / "two", params=p, poses=poses)
    assert got["depth_cache"]["hits"] == 0
    assert _files(tmp_path / "two") == _files(tmp_path / "ref")
    assert ref["frames"] == got["frames"]
    shutil.rmtree(dc)


# =============================================================================================== review mends (2026-12-15)
def test_a_cache_that_cannot_start_turns_itself_off(rec, tmp_path):
    """M1: the folder cannot be made (here: the path is a file): the pass runs without the cache, says so, and gives
    the files it gives without it."""
    from ohs.app.process import process_recording

    ref = process_recording(rec, tmp_path / "ref", params=_params())
    blocker = tmp_path / "not_a_folder"
    blocker.write_bytes(b"x")
    got = process_recording(rec, tmp_path / "got", params=dataclasses.replace(_params(), depth_cache_dir=str(blocker)))
    assert got["depth_cache"]["on"] is False and "why" in got["depth_cache"]
    assert _files(tmp_path / "got") == _files(tmp_path / "ref")
    assert ref["frames"] == got["frames"] and not _writer_threads()


def test_a_failed_write_leaves_no_temporary_file_and_two_caches_do_not_share_one(tmp_path, monkeypatch):
    """N1."""
    from pathlib import Path

    from ohs.app.process import DepthCache

    a, b = DepthCache(tmp_path / "dc"), DepthCache(tmp_path / "dc")
    assert a._tmp_tag != b._tmp_tag

    def broken(self, target):
        raise OSError("simulated: the file is held")

    monkeypatch.setattr(Path, "replace", broken)
    a.put("k1", 1, *_arrays(5), "gpu")
    a.flush()
    assert a.stats()["write_errors"] == 1
    assert not list((tmp_path / "dc").glob("*.tmp")), "a failed write left its temporary file"
    a.remove()
    b.remove()


def test_the_end_of_a_pass_does_not_wait_for_a_stuck_write(tmp_path, monkeypatch):
    """N2: flush and close wait a bounded time; the stuck writer is left (and ends once its write does)."""
    import time

    from ohs.app import process as P

    go = threading.Event()
    real = P.DepthCache._write

    def stuck(self, *a, **k):
        go.wait(30)
        return real(self, *a, **k)

    monkeypatch.setattr(P.DepthCache, "_write", stuck)
    c = P.DepthCache(tmp_path / "dc")
    for k in range(3):
        c.put(f"k{k}", k, *_arrays(k), "gpu")
    t0 = time.monotonic()
    assert c.flush(timeout=0.3) is False
    assert c.close(timeout=0.3) is False
    assert time.monotonic() - t0 < 5.0
    go.set()  # the write comes free: the left writer finishes what it has and ends
    for t in _writer_threads():
        t.join(10)
    assert not _writer_threads()
    c.remove()


def test_put_copies_and_get_gives_copies(tmp_path, monkeypatch):
    """M4: the caller may change its arrays after put, and what get gives, without changing what is kept (an entry
    still waiting for the writer, and one on disk)."""
    from ohs.app import process as P

    d, s = _arrays(6)
    d0, s0 = d.copy(), s.copy()
    go = threading.Event()
    real = P.DepthCache._write

    def held(self, *a, **k):
        go.wait(30)
        return real(self, *a, **k)

    monkeypatch.setattr(P.DepthCache, "_write", held)
    c = P.DepthCache(tmp_path / "dc")
    c.put("k1", 1, d, s, "gpu")
    d[:] = 1.0  # the caller reuses its buffers
    s[:] = 1.0
    got = c.get("k1", 1)  # still waiting for the writer
    assert np.array_equal(got[0], d0) and np.array_equal(got[1], s0)
    got[0][:] = 2.0
    got[1][:] = 2.0
    again = c.get("k1", 1)
    assert np.array_equal(again[0], d0) and np.array_equal(again[1], s0)
    go.set()
    c.flush()
    on_disk = c.get("k1", 1)
    assert np.array_equal(on_disk[0], d0) and np.array_equal(on_disk[1], s0)
    on_disk[0][:] = 3.0
    assert np.array_equal(c.get("k1", 1)[0], d0)
    c.remove()


def _posed_pipe(rec, cache):
    from ohs.app.pipeline import FramePipeline
    from ohs.io.recording import RecordingReader

    rd = RecordingReader(rec)
    pipe = FramePipeline(rd.calibration(), dataclasses.replace(_params().pipeline, tracking=False, use_imu=False))
    pipe.depth_cache = cache
    return pipe, rd.frame(0)


def test_a_depth_whose_settings_changed_while_it_was_made_is_not_kept(rec, tmp_path):
    """M2: a fallback in the middle of a frame (the matcher's settings change during its match): the frame's depth
    is not kept under the key of the settings it was not made with."""
    from ohs.app.process import DepthCache

    eye = np.eye(4)
    c = DepthCache(tmp_path / "dc")
    pipe, f0 = _posed_pipe(rec, c)
    with pipe:
        assert pipe.process(f0, pose=eye).track.ok
        c.flush()
        assert c.stats()["kept"] == 1  # the control: kept without a change
    c2 = DepthCache(tmp_path / "dc2")
    pipe, f0 = _posed_pipe(rec, c2)
    with pipe:
        est = pipe.depth_estimator

        def falls_back(real):
            def run(*a, **k):
                out = real(*a, **k)
                est.params = dataclasses.replace(est.params, flip_average=not est.params.flip_average)
                return out
            return run

        est.compute, est.compute_with_sigma = falls_back(est.compute), falls_back(est.compute_with_sigma)
        assert pipe.process(f0, pose=eye).track.ok
        c2.flush()
        assert c2.stats()["kept"] == 0, "a depth made with other settings was kept under the key it started with"
    c.remove()
    c2.remove()


def test_a_hit_does_not_match_and_forgets_the_matchers_device_depth(rec, tmp_path):
    """M3: on a hit the matcher is not called, and its device buffer (another frame's depth) is not offered."""
    from ohs.app.process import DepthCache

    eye = np.eye(4)
    c = DepthCache(tmp_path / "dc")
    pipe, f0 = _posed_pipe(rec, c)
    with pipe:
        pipe.process(f0, pose=eye)
    c.flush()
    pipe, f0 = _posed_pipe(rec, c)
    with pipe:
        est = pipe.depth_estimator
        calls = []

        def no_match(*a, **k):
            raise AssertionError("matched although the depth was kept")

        est.compute = est.compute_with_sigma = no_match
        est.forget_device_depth = lambda: calls.append(1)
        assert pipe.process(f0, pose=eye).track.ok
        assert calls == [1]
    assert c.stats()["hits"] == 1
    c.remove()


@pytest.mark.parametrize("what", ["backend", "device", "sigma", "interpolation"])
def test_the_key_names_the_backend_the_device_sigma_and_the_interpolation(rec, what):
    """M3: each of these makes another depth, so another key."""
    from ohs.app.pipeline import FramePipeline, depth_cache_key
    from ohs.io.recording import RecordingReader

    rd = RecordingReader(rec)
    f0 = rd.frame(0)
    with FramePipeline(rd.calibration(), _params().pipeline) as pipe:
        k0 = depth_cache_key(pipe, f0)
        est = pipe.depth_estimator
        if what == "backend":
            est.backend = "gpu" if est.backend == "cpu" else "cpu"
        elif what == "device":
            est.device = "another device"
        elif what == "sigma":
            pipe.has_confidence = not pipe.has_confidence
        else:
            pipe.rectifier._interp = int(pipe.rectifier._interp) + 1
            pipe._calib_digest = None  # what code changing the rectifier in place must do (the comment there)
        assert depth_cache_key(pipe, f0) != k0


# =============================================================================================== the processor's path
@pytest.fixture(scope="module")
def rec_full(tmp_path_factory):
    """At 1280 px wide: the processor's tracked pass then averages with the flip (pipeline "The CPU path's defaults")."""
    return scan_recording(tmp_path_factory.mktemp("dcfull") / "rec", n_frames=3, image_size=(1280, 800), realistic=True,
                          seed=4, depth_every=0)


@pytest.mark.parametrize("flip", [None, True, False])
def test_the_tracked_pass_knows_whether_a_pass_at_given_poses_makes_the_same_depth(rec_full, flip):
    """depth_same_at_given_poses says what a pipeline at given poses (tracking off) actually resolves."""
    from ohs.app.pipeline import FramePipeline, PipelineParams
    from ohs.io.recording import RecordingReader
    from ohs.vision.depth import DepthParams

    calib = RecordingReader(rec_full).calibration()
    pp = PipelineParams(depth=None if flip is None else DepthParams(flip_average=flip))
    with FramePipeline(calib, pp) as tracked, \
            FramePipeline(calib, dataclasses.replace(pp, tracking=False, use_imu=False)) as posed:
        same = tracked.depth_estimator.params == posed.depth_estimator.params
        assert tracked.depth_same_at_given_poses() is same
        assert posed.depth_same_at_given_poses() is True
        if flip is None and tracked.depth_estimator.backend == "cpu":
            assert same is False  # the processor's tracked pass: the flip average


def test_nothing_is_kept_when_the_later_passes_make_another_depth(rec_full, tmp_path):
    """The processor's tracked pass at full size (the flip average): nothing kept, no folder, the same files."""
    from ohs.app.pipeline import PipelineParams
    from ohs.app.process import ProcessParams, process_recording

    p = ProcessParams(pipeline=PipelineParams(), export=("ply",))
    ref = process_recording(rec_full, tmp_path / "ref", params=p)
    dc = tmp_path / "dc"
    got = process_recording(rec_full, tmp_path / "got", params=dataclasses.replace(p, depth_cache_dir=str(dc)))
    if ref["params"]["depth"]["flip_average"]:
        assert got["depth_cache"] == {"on": False, "why": "later passes make another depth"}
        assert not dc.exists() and not _writer_threads()
    else:  # the graphics card's path: the same depth later, so it is kept
        assert got["depth_cache"]["on"] is True
    assert _files(tmp_path / "got") == _files(tmp_path / "ref")
