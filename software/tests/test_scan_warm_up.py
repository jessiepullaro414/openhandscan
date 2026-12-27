"""What the first picture of a live scan needs on the graphics card is made before the scan says it is ready (2026-12-27).

With the driver's kernel cache empty (after an update of the app or the driver) the first picture waited about 1 s for two
programs to be built. The camera moved on meanwhile: the pictures after it were lost, twice for the rest of the replay."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ohs import compute


def _session(tmp_path):
    from ohs.app.config import Config
    from ohs.server.session import ScanSession
    from ohs.sim.nominal import nominal_calibration

    return ScanSession(calib=nominal_calibration((640, 400)), mode="markerless", rec_dir=tmp_path / "rec",
                       project_id="p", scan_id="s", cfg=Config(), hub=SimpleNamespace(), use_imu=False, use_lasers=False)


@pytest.mark.parametrize("fails", [False, True])
def test_the_card_is_made_ready_before_the_scan_is(tmp_path, monkeypatch, fails):
    """And a card that cannot be made ready does not stop the scan: the first picture finds out, as before."""
    import ohs.app.pipeline as pipeline
    import ohs.server.session as session

    s, seen = _session(tmp_path), []

    class Pipe:
        near_end_mm = 150.0

        def __init__(self, *a):
            pass

        def warm_up(self):
            seen.append(("warm_up", s._ready.is_set()))
            if fails:
                raise RuntimeError("no card")

        def close(self):
            seen.append(("close", s._ready.is_set()))

    monkeypatch.setattr(pipeline, "FramePipeline", Pipe)
    monkeypatch.setattr(session.ViewTools, "from_pipeline", staticmethod(lambda *a: None))
    monkeypatch.setattr(s, "_loop", lambda *a: seen.append(("loop", s._ready.is_set())))
    s._run()
    assert seen == [("warm_up", False), ("loop", True), ("close", True)] and s._start_error is None


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    pytest.importorskip("open3d")
    from recordings import scan_recording

    from ohs.io.recording import RecordingReader

    return RecordingReader(scan_recording(tmp_path_factory.mktemp("warm") / "rec", n_frames=4, image_size=(640, 400),
                                          realistic=True, seed=4, depth_every=0))


def _frames(reader, warm, note=None):
    from ohs.app.pipeline import FramePipeline, PipelineParams

    with FramePipeline(reader.calibration(), PipelineParams()) as pipe:
        if warm:
            pipe.warm_up()
        if note is not None:
            note(pipe)
        res = [pipe.process(reader.frame(i)) for i in range(4)]
        return [(r.track.ok, r.track.T_wc.tobytes(), r.depth.tobytes()) for r in res]


def test_making_ready_changes_no_result(reader):
    assert _frames(reader, True) == _frames(reader, False)


def test_the_first_picture_builds_no_program(reader, monkeypatch):
    dev = compute.get_device()
    if dev is None:
        pytest.skip(f"no GPU: {compute.status()}")
    built, real = [], type(dev).program

    def program(self, source, options=()):
        known = set(self._programs)
        out = real(self, source, options)
        built.extend(set(self._programs) - known)
        return out

    monkeypatch.setattr(type(dev), "program", program)
    monkeypatch.setattr(dev, "_programs", {})  # as in a program just started
    before = []

    def note(pipe):
        before.append(len(built))
        assert pipe.near is not None and pipe._wide is None  # the near search's matcher is not made yet
        if pipe.depth_estimator.backend == "gpu":
            wide = pipe._wide_matcher()
            left = np.random.default_rng(0).integers(0, 255, (400, 640), np.uint8)
            wide.compute_with_sigma(left, left)

    _frames(reader, True, note)
    assert before[0] >= 3 and len(built) == before[0], (before, len(built))
