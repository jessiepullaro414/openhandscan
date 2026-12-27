"""Work of a Make mesh pass done ahead, in helper threads, with the same bytes as before (2026-12-27).

The digest of a frame's raw pictures (the key of the depth kept between passes) is made once a frame, and never serves
other pixels (``ohs.app.pipeline.digest_once``); a pass that looks for kept depth has the next frames' files read and
decoded ahead (``ohs.app.process.DepthCache.prefetch``), with the hits, misses, warnings and deletions of a plain
``get``. "Ahead" and "once" are shown with events and counts, never with a time measured."""
from __future__ import annotations

import dataclasses
import logging
import threading

import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs.app import pipeline as pipeline_mod  # noqa: E402
from ohs.app import process as P  # noqa: E402
from ohs.io.recording import RecordingReader, RecordingWriter  # noqa: E402
from ohs.track.posegraph import read_trajectory  # noqa: E402
from ohs.types import StereoFrame  # noqa: E402
from recordings import scan_recording  # noqa: E402

N = 6
SIZE = (640, 400)
WAIT = 30.0  # an event that never comes fails the test after this long (s)


def _helpers():
    return [t.name for t in threading.enumerate() if t.name.startswith(("ohs-depth", "ohs-frame-reader"))]


def _arrays(seed: int, shape=(37, 61)):
    """A depth and a sigma with the odd values too (NaN, -0.0), a pixel count that is no multiple of 8."""
    rng = np.random.default_rng(seed)
    d = rng.uniform(150, 450, shape).astype(np.float32)
    d[rng.random(shape) < 0.4] = 0.0
    d[0, :4] = [np.nan, -0.0, np.inf, -np.inf]
    s = np.where(d.view(np.uint32) != 0, rng.uniform(0.01, 2.0, shape), 0.0).astype(np.float32)
    return d, s


def _same(got, d, s, profile="gpu"):
    return (got is not None and got[0].tobytes() == d.tobytes() and got[2] == profile and got[0].flags.writeable
            and (got[1] is None if s is None else got[1].tobytes() == s.tobytes() and got[1].flags.writeable))


def _kept(folder, n: int, first: int = 0):
    """A cache on ``folder`` with ``n`` frames written (key ``k<i>``), and their arrays."""
    c = P.DepthCache(folder)
    made = {}
    for i in range(first, first + n):
        made[i] = _arrays(i)
        c.put(f"k{i}", i, *made[i], "gpu")
        assert c.flush()
    return c, made


class _Decodes:
    """What ``DepthCache._decode`` is asked for: the threads, and an event per key once it is decoded. ``gate``:
    a helper thread waits for it before it decodes."""

    def __init__(self, monkeypatch, gate: threading.Event | None = None):
        real = P.DepthCache._decode
        self.threads: list[str] = []
        self.cond = threading.Condition()
        self.done: list[str] = []
        self.begun = threading.Event()

        def decode(raw, key):
            me = threading.current_thread().name
            self.begun.set()
            if gate is not None and me.startswith("ohs-depth-ahead"):
                assert gate.wait(WAIT)
            try:
                return real(raw, key)
            finally:
                with self.cond:
                    self.threads.append(me)
                    self.done.append(key)
                    self.cond.notify_all()

        monkeypatch.setattr(P.DepthCache, "_decode", staticmethod(decode))

    def wait(self, n: int) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: len(self.done) >= n, timeout=WAIT)


# =============================================================================================== the reader's hook
def _small_recording(path, n=7):
    rng = np.random.default_rng(3)
    with RecordingWriter(path, source="sim") as w:
        for i in range(n):
            w.write_frame(StereoFrame(i, 10.0 + i / 30, rng.integers(0, 255, (40, 64), dtype=np.uint8),
                                      rng.integers(0, 255, (40, 64), dtype=np.uint8)))
    return RecordingReader(path)


@pytest.mark.parametrize("ahead", [0, 2])
def test_iter_ahead_tells_of_each_frame_once_before_it_is_handed_out(tmp_path, ahead):
    r = _small_recording(tmp_path / "rec")
    seen = []
    for k, f in enumerate(r.iter_ahead([5, 1, 3], ahead, begin=lambda i, fr: seen.append(
            (i, fr, threading.current_thread().name)))):
        assert seen[k][0] == [5, 1, 3][k] and seen[k][1] is f
        assert (seen[k][2] == "ohs-frame-reader") == (ahead > 0)
    assert len(seen) == 3 and not _helpers()


def test_iter_ahead_raises_an_error_of_the_hook_at_its_frame(tmp_path):
    r = _small_recording(tmp_path / "rec")

    def begin(i, frame):
        if i == 3:
            raise RuntimeError("simulated")

    got = []
    with pytest.raises(RuntimeError, match="simulated"):
        for f in r.iter_ahead(range(7), 2, begin=begin):
            got.append(f.index)
    assert got == [0, 1, 2] and not _helpers()


# =============================================================================================== the digest, once
def _frame(seed=1):
    rng = np.random.default_rng(seed)
    return StereoFrame(seed, 1.0, rng.integers(0, 255, (40, 64), dtype=np.uint8),
                       rng.integers(0, 255, (40, 64), dtype=np.uint8))


def test_a_digest_kept_with_a_frame_never_serves_other_pixels():
    """The memo holds for the very arrays it was made of, which cannot be written while it holds."""
    digest, once = pipeline_mod._frame_digest, pipeline_mod.digest_once
    f = _frame()
    plain = digest(_frame())
    once(f)
    assert digest(f) == plain and digest(f) == plain
    # other pictures: another frame object made from this one, a picture put in its place, the two swapped
    other = _frame(2)
    assert digest(dataclasses.replace(f, left=other.left)) == digest(StereoFrame(0, 0.0, other.left.copy(), f.right.copy()))
    left, f.left = f.left, other.left
    assert digest(f) == digest(StereoFrame(0, 0.0, other.left.copy(), f.right.copy())) != plain
    f.left = left
    assert digest(f) == plain
    f.left, f.right = f.right, f.left
    assert digest(f) != plain
    f.left, f.right = f.right, f.left
    # its pixels: a write in place is refused; made possible again, the digest is made again
    with pytest.raises(ValueError):
        f.left[0, 0] += 1
    f.left.flags.writeable = True
    f.left[0, 0] += 1
    assert digest(f) == digest(StereoFrame(0, 0.0, f.left.copy(), f.right.copy())) != plain


def test_no_digest_is_kept_of_a_picture_another_array_can_change():
    """A picture that is a view: it could be written through the array it shows, so nothing is kept of it."""
    f = _frame()
    whole = np.hstack([f.left, f.right])
    v = StereoFrame(1, 1.0, whole[:, :64], whole[:, 64:])
    pipeline_mod.digest_once(v)
    a = pipeline_mod._frame_digest(v)
    assert a == pipeline_mod._frame_digest(f)
    whole[0, 0] += 1
    assert pipeline_mod._frame_digest(v) != a


def test_a_digest_asked_for_while_a_helper_makes_it_is_waited_for(monkeypatch):
    """Two threads, one digest: the second waits for the first instead of hashing the pictures again."""
    real, begun, go, made = pipeline_mod._digest_pictures, threading.Event(), threading.Event(), []

    def slow(left, right):
        made.append(threading.current_thread().name)
        begun.set()
        assert go.wait(WAIT)
        return real(left, right)

    monkeypatch.setattr(pipeline_mod, "_digest_pictures", slow)
    f = _frame()
    pipeline_mod.digest_once(f)
    got = []
    helper = threading.Thread(target=lambda: got.append(pipeline_mod._frame_digest(f)), name="helper")
    helper.start()
    assert begun.wait(WAIT)
    second = threading.Thread(target=lambda: got.append(pipeline_mod._frame_digest(f)), name="second")
    second.start()
    go.set()
    helper.join(WAIT)
    second.join(WAIT)
    assert made == ["helper"] and got == [real(f.left, f.right)] * 2


# =============================================================================================== the kept depth, ahead
def test_a_prefetched_depth_is_decoded_by_a_helper_and_taken_by_get(tmp_path, monkeypatch):
    c, made = _kept(tmp_path / "dc", 3)
    c.put("k3", 3, made[0][0], None, "cpu")  # without a sigma
    c.flush()
    dec = _Decodes(monkeypatch)
    for i in range(4):
        c.prefetch(i, [f"k{i}"])
    assert dec.wait(4)
    for i in range(3):
        assert _same(c.get(f"k{i}", i), *made[i])
    assert _same(c.get("k3", 3), made[0][0], None, "cpu")
    assert len(dec.threads) == 4 and all(t.startswith("ohs-depth-ahead") for t in dec.threads), "get decoded a file"
    st = c.stats()
    assert (st["hits"], st["misses"], st["damaged"]) == (4, 0, 0)
    a = c.get("k1", 1)  # taken once: asked for again it is read again, and is the caller's own
    a[0][:] = 7.0
    assert _same(c.get("k1", 1), *made[1])
    c.remove()
    assert not _helpers() and not (tmp_path / "dc").exists()


def test_a_get_waits_for_the_helper_that_is_decoding_its_frame(tmp_path, monkeypatch):
    c, made = _kept(tmp_path / "dc", 1)
    go = threading.Event()
    dec = _Decodes(monkeypatch, gate=go)
    c.prefetch(0, ["k0"])
    assert dec.begun.wait(WAIT)
    got = []
    th = threading.Thread(target=lambda: got.append(c.get("k0", 0)))
    th.start()
    go.set()
    th.join(WAIT)
    assert _same(got[0], *made[0]) and len(dec.threads) == 1
    c.remove()


def test_a_prefetched_depth_under_another_key_is_not_used(tmp_path, monkeypatch):
    """The key is the pass's word: what was read under another one is dropped, and get does what it does alone."""
    c, made = _kept(tmp_path / "dc", 2)
    d, s = _arrays(40)
    c.put("other", 0, d, s, "cpu")
    c.flush()
    dec = _Decodes(monkeypatch)
    c.prefetch(0, ["k0", "other"])  # the first one kept is read
    c.prefetch(1, ["k1"])
    assert dec.wait(2)
    assert _same(c.get("other", 0), d, s, "cpu")
    assert c.get("nowhere", 1) is None
    st = c.stats()
    assert (st["hits"], st["misses"], st["damaged"]) == (1, 1, 0)
    c.remove()


def test_a_file_written_after_it_was_looked_for_ahead_is_found(tmp_path):
    c = P.DepthCache(tmp_path / "dc")
    looked = threading.Event()

    def keys():
        yield "k5"
        looked.set()  # asked for the next key: the first one was not there

    c.prefetch(5, keys)
    assert looked.wait(WAIT)
    d, s = _arrays(5)
    with _writer(tmp_path / "dc") as w:
        w.put("k5", 5, d, s, "gpu")
        w.flush()
    assert _same(c.get("k5", 5), d, s)
    c.prefetch(6, ["k6"])
    assert c.get("k6", 6) is None  # and one that is nowhere is a miss, once
    assert (c.stats()["hits"], c.stats()["misses"]) == (1, 1)
    c.remove()


class _writer:
    """Another cache on the same folder, closed at the end."""

    def __init__(self, folder):
        self.c = P.DepthCache(folder)

    def __enter__(self):
        return self.c

    def __exit__(self, *exc):
        self.c.close()


@pytest.mark.parametrize("how", ["byte", "short", "magic"])
def test_a_damaged_file_read_ahead_is_told_counted_and_deleted_as_by_get(tmp_path, monkeypatch, caplog, how):
    def run(folder, ahead: bool):
        c, _ = _kept(folder, 1)
        (f,) = list(folder.glob("*.depth"))
        raw = bytearray(f.read_bytes())
        if how == "byte":
            raw[-10] ^= 0x01
        elif how == "magic":
            raw[0] ^= 0xFF
        f.write_bytes(bytes(raw[:-3] if how == "short" else raw))
        caplog.clear()
        with monkeypatch.context() as m, caplog.at_level(logging.WARNING, logger=P.log.name):
            if ahead:
                dec = _Decodes(m)
                c.prefetch(0, ["k0"])
                assert dec.wait(1) and f.exists() and not caplog.records  # the pass's side tells, not the helper
            got = c.get("k0", 0)
        told = [r.getMessage() for r in caplog.records]
        st = {k: v for k, v in c.stats().items() if not k.endswith("_s")}
        gone = not f.exists()
        c.remove()
        return got, told, st, gone

    plain, ahead = run(tmp_path / "a", False), run(tmp_path / "b", True)
    assert plain == ahead
    assert plain[0] is None and len(plain[1]) == 1 and plain[2]["damaged"] == plain[2]["misses"] == 1 and plain[3]


def test_only_a_few_frames_wait_and_every_one_is_still_right(tmp_path, monkeypatch):
    """The memory is bounded whatever is asked: the oldest go, and get reads those itself."""
    n = P.DEPTH_CACHE_AHEAD + 5
    c, made = _kept(tmp_path / "dc", n)
    for i in range(n):
        c.prefetch(i, [f"k{i}"])
        assert len(c._ahead) <= P.DEPTH_CACHE_AHEAD
    for i in range(n):
        assert _same(c.get(f"k{i}", i), *made[i])
        assert all(k > i for k in c._ahead), "a frame the pass is past is still held"
    # a pass that never asks for some of them holds nothing of them either
    for i in range(3):
        c.prefetch(i, [f"k{i}"])
    assert _same(c.get("k2", 2), *made[2]) and not c._ahead
    assert c.stats()["hits"] == n + 1 and c.stats()["misses"] == 0
    c.remove()


def test_a_frame_still_waiting_for_the_writer_is_given_as_a_copy(tmp_path, monkeypatch):
    go = threading.Event()
    real = P.DepthCache._write
    monkeypatch.setattr(P.DepthCache, "_write", lambda self, *a: (go.wait(WAIT), real(self, *a))[1])
    c = P.DepthCache(tmp_path / "dc")
    d, s = _arrays(1)
    c.put("k1", 1, d, s, "gpu")
    c.prefetch(1, ["k1"])
    got = c.get("k1", 1)
    assert _same(got, d, s)
    got[0][:] = 1.0
    assert _same(c.get("k1", 1), d, s)
    go.set()
    c.remove()
    assert not _helpers()


def test_keys_that_cannot_be_made_only_mean_nothing_is_read_ahead(tmp_path):
    c, made = _kept(tmp_path / "dc", 1)

    def keys():
        raise RuntimeError("simulated")

    c.prefetch(0, keys)
    assert _same(c.get("k0", 0), *made[0])
    c.remove()


def test_close_ends_the_helpers_in_a_bounded_time_and_holds_nothing(tmp_path, monkeypatch):
    c, made = _kept(tmp_path / "dc", 5)
    go = threading.Event()
    dec = _Decodes(monkeypatch, gate=go)
    for i in range(5):
        c.prefetch(i, [f"k{i}"])
    assert dec.begun.wait(WAIT)
    assert c.close(timeout=0.2) is False  # a helper is stuck in its file: left to finish on its own
    assert not c._ahead
    go.set()
    for t in threading.enumerate():
        if t.name.startswith("ohs-depth-ahead"):
            t.join(WAIT)
    assert not _helpers() and len(dec.threads) <= P.DEPTH_CACHE_READERS  # what had not begun never does
    assert _same(c.get("k4", 4), *made[4])  # a closed cache still reads
    c.prefetch(3, ["k3"])  # and reads ahead again
    assert _same(c.get("k3", 3), *made[3])
    c.remove()
    assert not _helpers() and not (tmp_path / "dc").exists()


# =============================================================================================== whole passes
@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("ra") / "rec", n_frames=N, image_size=SIZE, realistic=True, seed=4,
                          depth_every=0)


@pytest.fixture(scope="module")
def rec_turn(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("rat") / "rec", n_frames=12, fps=60.0, image_size=SIZE,
                          realistic=True, seed=3, depth_every=0, light="in_turn")


def _params(folder=None, **kw):
    from ohs.app.pipeline import PipelineParams
    from ohs.vision.depth import DepthParams

    # the flip given, so that the tracked pass keeps its depth on the processor too (test_process_depth_cache)
    return P.ProcessParams(pipeline=PipelineParams(depth=DepthParams(flip_average=False)), export=("ply",),
                           depth_cache_dir=None if folder is None else str(folder), **kw)


def _files(out):
    return {f.name: f.read_bytes() for f in sorted(out.iterdir()) if f.suffix in (".ply", ".csv", ".npz")}


def _poses(out):
    return {int(i): np.asarray(T) for i, _, ok, T in read_trajectory(out / "trajectory.csv") if ok}


def _count_hashed(monkeypatch):
    """The threads that hash a raw picture, one entry a picture (told by its size: no other array of a pass that is
    hashed has it)."""
    import hashlib
    from types import SimpleNamespace

    hashed: list[str] = []

    class Counting:
        def __init__(self, *a, **k):
            self.h = hashlib.blake2b(*a, **k)

        def update(self, data):
            if len(data) == SIZE[0] * SIZE[1]:
                hashed.append(threading.current_thread().name)
            self.h.update(data)

        def digest(self):
            return self.h.digest()

        def hexdigest(self):
            return self.h.hexdigest()

    monkeypatch.setattr(pipeline_mod, "hashlib", SimpleNamespace(blake2b=Counting))
    return hashed


def test_a_tracked_pass_hashes_each_frame_once_in_the_readers_thread(rec, tmp_path, monkeypatch):
    P.process_recording(rec, tmp_path / "ref", params=_params())
    hashed = _count_hashed(monkeypatch)
    got = P.process_recording(rec, tmp_path / "got", params=_params(tmp_path / "dc"))
    assert got["depth_cache"]["on"] and got["frames"]["processed"] == N
    assert len(hashed) == 2 * N, "a frame's pictures were hashed more than once"
    assert set(hashed) == {"ohs-frame-reader"}
    assert _files(tmp_path / "got") == _files(tmp_path / "ref") and not _helpers()


def test_a_pass_at_given_poses_takes_its_depth_from_the_helpers(rec, tmp_path, monkeypatch):
    dc = tmp_path / "dc"
    P.process_recording(rec, tmp_path / "track", params=_params(dc))
    poses = _poses(tmp_path / "track")
    n = len(poses)
    P.process_recording(rec, tmp_path / "ref", params=_params(), poses=poses)
    hashed = _count_hashed(monkeypatch)
    dec = _Decodes(monkeypatch)
    real, came, k = P.FramePipeline.process, [], [0]

    def process(self, frame, *a, **kw):  # the pass goes on with a frame once a helper has decoded that many
        k[0] += 1
        if all(came):
            came.append(dec.wait(k[0]))
        return real(self, frame, *a, **kw)

    monkeypatch.setattr(P.FramePipeline, "process", process)
    got = P.process_recording(rec, tmp_path / "got", params=_params(dc), poses=poses)
    assert came == [True] * n, "nothing was decoded ahead of its frame"
    assert len(dec.threads) == n and all(t.startswith("ohs-depth-ahead") for t in dec.threads)
    assert len(hashed) == 2 * n and all(t.startswith("ohs-depth-ahead") for t in hashed)
    assert (got["depth_cache"]["hits"], got["depth_cache"]["misses"]) == (n, 0)
    assert _files(tmp_path / "got") == _files(tmp_path / "ref") and not _helpers()


def test_a_laser_frame_is_not_hashed_and_nothing_is_read_for_it(rec_turn, tmp_path, monkeypatch):
    dc = tmp_path / "dc"
    hashed = _count_hashed(monkeypatch)
    asked = []
    real = P.DepthCache.prefetch
    monkeypatch.setattr(P.DepthCache, "prefetch", lambda self, i, keys: (asked.append(i), real(self, i, keys))[1])
    first = P.process_recording(rec_turn, tmp_path / "track", params=_params(dc))
    n = first["frames"]["processed"]
    assert 0 < n < 12 and len(hashed) == 2 * n
    poses = _poses(tmp_path / "track")
    hashed.clear()
    asked.clear()
    got = P.process_recording(rec_turn, tmp_path / "got", params=_params(dc), poses=poses)
    assert len(hashed) == 2 * len(poses) and sorted(asked) == sorted(poses)
    assert got["depth_cache"]["hits"] == len(poses)
    P.process_recording(rec_turn, tmp_path / "ref", params=_params(), poses=poses)
    assert _files(tmp_path / "got") == _files(tmp_path / "ref")


def test_a_cancelled_pass_leaves_no_helper_and_no_open_file(rec, tmp_path):
    dc = tmp_path / "dc"
    P.process_recording(rec, tmp_path / "track", params=_params(dc))
    n = len(list(dc.glob("*.depth")))

    class Cancelled(Exception):
        pass

    def cancel(k, total, res):
        raise Cancelled

    with pytest.raises(Cancelled):
        P.process_recording(rec, tmp_path / "got", params=_params(dc), poses=_poses(tmp_path / "track"),
                            progress=cancel)
    assert not _helpers()
    assert len(list(dc.glob("*.depth"))) == n > 0  # the files stay for the next pass
    for f in dc.glob("*.depth"):
        f.unlink()  # refused on Windows while a helper holds it open
