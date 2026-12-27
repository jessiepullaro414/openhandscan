"""Maps read back beside other work (ohs.compute.stage): a depth or a filter begun ahead never asks the driver for a
copy into an ordinary array, which NVIDIA's driver answers only when every kernel before it has run."""

from __future__ import annotations

import numpy as np
import pytest

from ohs.compute.stage import HostStage
from ohs.track.filter_gpu import TrackingFilterGpu


@pytest.fixture(scope="module")
def dev():
    from ohs.compute import get_device

    d = get_device()
    if d is None:
        pytest.skip("no graphics card here")
    return d


class SpyCl:
    """The pyopencl module, noting every copy asked for without waiting whose target is an ordinary array."""

    def __init__(self, cl):
        self._cl, self.ordinary, self.staged = cl, 0, 0

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def enqueue_copy(self, queue, dest, src, **kw):
        if isinstance(dest, np.ndarray) and not kw.get("is_blocking", True):
            if isinstance(dest.base, self._cl.MemoryMap):
                self.staged += 1
            else:
                self.ordinary += 1
        return self._cl.enqueue_copy(queue, dest, src, **kw)


def spied(monkeypatch, obj):
    """``obj`` and what it makes from now on copy through a spy."""
    import ohs.compute.stage as stage

    spy = SpyCl(obj.cl)
    monkeypatch.setattr(obj, "cl", spy)
    init = stage.HostStage.__init__

    def made(self, *a, **k):
        init(self, *a, **k)
        self.cl = spy

    monkeypatch.setattr(stage.HostStage, "__init__", made)
    for s in [v for v in vars(obj).values() if isinstance(v, stage.HostStage)]:
        s.cl = spy
    return spy


def pair(w=640, h=400, seed=3, shift=80):
    r = np.random.default_rng(seed)
    big = np.repeat(np.repeat(r.integers(0, 255, (h // 2, (w + 200) // 2), np.uint8), 2, 0), 2, 1)
    return big[:, 100:100 + w].copy(), big[:, 100 + shift:100 + shift + w].copy()


def matcher(dev):
    from ohs.vision.depth import DepthParams
    from ohs.vision.depth_gpu import GpuStereoMatcher

    K = np.array([[553.0, 0, 320], [0, 553.0, 200], [0, 0, 1]])
    return GpuStereoMatcher(dev, K, 60.0, DepthParams(), 32, 96)


def test_a_depth_begun_ahead_copies_into_the_drivers_memory(dev, monkeypatch):
    m = matcher(dev)
    left, right = pair()
    want = m.depth_sigma(left, right, left, right)
    assert (want[1] > 0).mean() > 0.3  # there is a depth to compare
    spy = spied(monkeypatch, m)
    got = m.finish(m.start("depth_sigma", left, right, left, right))
    assert spy.ordinary == 0 and spy.staged >= 2
    assert all((a is None and b is None) or a.tobytes() == b.tobytes() for a, b in zip(want, got))


def test_a_collected_depth_stays_when_the_next_is_begun(dev):
    m = matcher(dev)
    a, b = pair(seed=3), pair(seed=8, shift=100)
    first = m.finish(m.start("depth_sigma", *a, *a))
    kept = first[1].copy()
    assert (kept > 0).mean() > 0.3
    second = m.finish(m.start("depth_sigma", *b, *b))
    assert first[1].tobytes() == kept.tobytes() and second[1].tobytes() != kept.tobytes()
    assert first[1].flags.owndata and first[1].flags.writeable


def test_another_size_makes_the_memory_again(dev):
    m = matcher(dev)
    for size in ((640, 400), (512, 320), (640, 400)):
        left, right = pair(*size)
        want = m.depth_sigma(left, right, left, right)
        got = m.finish(m.start("depth_sigma", left, right, left, right))
        assert (want[1] > 0).mean() > 0.3
        assert got[1].shape == (size[1], size[0]) and got[1].tobytes() == want[1].tobytes()
        assert got[2].tobytes() == want[2].tobytes()


def test_a_filter_begun_ahead_copies_into_the_drivers_memory(dev, monkeypatch):
    f = TrackingFilterGpu(dev, (640, 400), (320, 200), 6.0)
    try:
        spy = spied(monkeypatch, f)
        d = np.full((400, 640), 250.0, np.float32)
        d[:, 300:] = 300.0
        out = f(d)
        assert spy.ordinary == 0 and spy.staged == 1
        assert out.flags.owndata and abs(float(out[200, 100]) - 250.0) < 1e-3
    finally:
        f.close()


def test_closed_memory_is_never_handed_out(dev):
    s = HostStage(dev, dev.new_queue(), (4, 5))
    s.close()
    s.close()  # twice is nothing
    with pytest.raises(RuntimeError):
        s.take()
