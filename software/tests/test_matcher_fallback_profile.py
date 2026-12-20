"""The noise profile after the matcher falls back from the graphics card to the processor (REVIEW F7).

Each matcher has its own sigma model (``ohs.vision.depth.SIGMA_MODELS``); the confidence TSDF takes the
matcher's factor next to missing depth (``hole_amp``, ``hole_r_px``) out of a frame's sigma again. A frame
is now fused with the factor of the matcher that made its depth (``DepthEstimator.sigma_profile``), what was
fused before stays as it was, and the switch is saved: in the frame's row (``gpu_fallback``), in the
result's compute block (``fallbacks``) and as a warning.

No graphics card is needed: a stand-in "graphics-card matcher" (the processor's matcher with the graphics
card's sigma model) is installed where the estimator looks for one, and made to fail at a chosen frame.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs.vision import depth as depth_mod  # noqa: E402
from ohs.vision.depth import SIGMA_MODELS, DepthEstimator  # noqa: E402

GPU = (SIGMA_MODELS["gpu"].hole_amp, SIGMA_MODELS["gpu"].hole_r_px)
CPU = (SIGMA_MODELS["cpu"].hole_amp, SIGMA_MODELS["cpu"].hole_r_px)
N = 8


class FakeGpuMatcher:
    """What DepthEstimator calls on its GPU matcher, done by a processor twin with the graphics card's sigma
    model; every call from the ``fail_at``-th one on raises, as a lost device does."""

    device_name = "stand-in card"
    dev = None

    def __init__(self, est: DepthEstimator, fail_at: int | None):
        self.cpu = DepthEstimator(est.K, est.baseline, replace(est.params, backend="cpu"))
        self.cpu.backend = "gpu"  # sigma_z then uses the graphics card's model
        self.fail_at, self.calls = fail_at, 0

    def _call(self) -> None:
        self.calls += 1
        if self.fail_at is not None and self.calls > self.fail_at:
            raise RuntimeError("simulated device loss")

    def depth_sigma(self, ml, mr, left_r, right_r):
        self._call()
        disp, sig = self.cpu.disparity_with_sigma(left_r, right_r, sigma=True)
        depth = self.cpu.depth_from_disparity(disp)
        return None, depth, self.cpu.sigma_z(depth, sig)

    def depth(self, ml, mr, left_r, right_r):
        self._call()
        return self.cpu.depth_from_disparity(self.cpu.disparity(left_r, right_r))

    def disparity_sigma(self, ml, mr, left_r, right_r):
        self._call()
        return self.cpu.disparity_with_sigma(left_r, right_r, sigma=True)

    def disparity(self, ml, mr, left_r, right_r):
        self._call()
        return self.cpu.disparity(left_r, right_r)

    def start(self, kind, ml, mr, left_r, right_r):
        """A depth begun ahead (DepthEstimator.start): a lost device shows as the job is queued."""
        self._call()
        return kind, left_r, right_r

    def finish(self, started):
        kind, left_r, right_r = started
        if kind == "depth_sigma":
            disp, sig = self.cpu.disparity_with_sigma(left_r, right_r, sigma=True)
            depth = self.cpu.depth_from_disparity(disp)
            return None, depth, self.cpu.sigma_z(depth, sig)
        return self.cpu.depth_from_disparity(self.cpu.disparity(left_r, right_r))

    def device_depth(self):
        return None


def install_fake_gpu(monkeypatch, fail_at: int | None) -> None:
    """Every DepthEstimator made from now on (with a backend other than "cpu") gets the stand-in matcher."""
    def start(self):
        return FakeGpuMatcher(self, fail_at), "GPU: stand-in card"

    monkeypatch.setattr(DepthEstimator, "_start_gpu", start)


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    from recordings import scan_recording  # noqa: PLC0415

    return scan_recording(tmp_path_factory.mktemp("fb") / "rec", n_frames=N, image_size=(640, 400),
                          realistic=True, seed=4, depth_every=0)


def _pipeline_params():
    from ohs.app.pipeline import PipelineParams  # noqa: PLC0415

    return PipelineParams(recon="confidence")


def test_each_frame_is_fused_with_its_own_matchers_factor(rec, monkeypatch):
    from ohs.app.pipeline import FramePipeline  # noqa: PLC0415
    from ohs.io.recording import RecordingReader  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=3)
    reader = RecordingReader(rec)
    with FramePipeline(reader.calibration(), _pipeline_params()) as pipe:
        m = pipe.markerless
        assert pipe.depth_estimator.backend == "gpu" and (m.hole_amp, m.hole_r_px) == GPU
        used = []

        def spy_on(name):
            real = getattr(m, name)

            def spy(*a, **kw):
                used.append((m.hole_amp, m.hole_r_px))
                return real(*a, **kw)

            monkeypatch.setattr(m, name, spy)

        for name in ("_integrate_cpu", "_integrate_gpu"):  # the model fuses with one of them, by the compute path
            spy_on(name)
        pipe.add_imu(reader.imu_samples())
        res = [pipe.process(reader.frame(i)) for i in range(N)]
        assert pipe.depth_estimator.backend == "cpu" and pipe.gpu_fallbacks == {"depth": "simulated device loss"}
    assert all(r.track.ok for r in res)
    assert res[3].extra["gpu_fallback"] == {"depth": "simulated device loss"}
    assert [r.extra.get("depth_profile") for r in res] == ["gpu"] * 3 + ["cpu"] * (N - 3)
    assert used == [GPU] * 3 + [CPU] * (N - 3), used  # the frame's own matcher's factor


def test_the_switch_is_in_the_saved_result(rec, tmp_path, monkeypatch):
    import json

    from ohs.app.process import ProcessParams, process_recording  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=3)
    rep = process_recording(rec, tmp_path / "out", params=ProcessParams(pipeline=_pipeline_params()))
    rows = rep["per_frame"]
    assert rows[3]["gpu_fallback"] == {"depth": "simulated device loss"}
    assert all("gpu_fallback" not in r for k, r in enumerate(rows) if k != 3)
    fb = rep["params"]["compute"]["fallbacks"]
    # whose defaults the scan went on with (review 1, F2): at 640 x 400 with the Open3D tracking model the CPU path's
    # velocity guard (no flip, threshold 3 at this size); with the GPU tracking model the GPU path's, nothing changed
    from ohs.track.markerless import VELOCITY_MAX_ACCEL  # noqa: PLC0415

    prof = ({"defaults": "processor", "changed": {"velocity_max_accel": VELOCITY_MAX_ACCEL}}
            if rep["params"]["compute"]["tracking_model"] == "open3d" else {"defaults": "graphics card"})
    assert fb == [{"frame": rows[3]["index"], "stage": "depth", "from": "graphics card (stand-in card)",
                   "to": "processor", "reason": "simulated device loss", **prof}]
    assert rep["params"]["compute"]["depth"] == "cpu"
    said = [w for w in rep["warnings"] if "computed on the processor" in w]
    assert len(said) == 1 and f"frame {rows[3]['index']}" in said[0] and "simulated device loss" in said[0]
    assert "noise model" in said[0]
    saved = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert saved["params"]["compute"]["fallbacks"] == fb and said[0] in saved["warnings"]


def test_without_a_fallback_nothing_is_said(rec, tmp_path, monkeypatch):
    from ohs.app.process import ProcessParams, process_recording  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=None)
    rep = process_recording(rec, tmp_path / "out", params=ProcessParams(pipeline=_pipeline_params()))
    assert rep["params"]["compute"]["fallbacks"] == [] and rep["params"]["compute"]["depth"] == "gpu"
    assert not any("gpu_fallback" in r for r in rep["per_frame"])
    assert not any("computed on the processor" in w for w in rep["warnings"])


@pytest.fixture(scope="module")
def rec_full(tmp_path_factory):
    from recordings import scan_recording  # noqa: PLC0415

    return scan_recording(tmp_path_factory.mktemp("fbf") / "rec", n_frames=3, image_size=(1280, 800),
                          realistic=True, seed=4, depth_every=0)


def _same_but_ray_start(pipe, got, want) -> None:
    """``got`` (a tracker's settings after frames) is ``want`` in every field; only the ray cast's start may differ,
    and only as the near depth sets it for each frame (pipeline, "Near depth"): the near limit on a frame searched
    down to it, else the start the scan would have without the near depth."""
    assert replace(got, depth_min_mm=want.depth_min_mm) == want
    starts = {float(want.depth_min_mm)}
    if pipe.near is not None:
        assert float(want.depth_min_mm) == min(float(pipe.near.z_min), pipe._ray_start_ordinary)
        starts = {float(pipe.near.z_min), pipe._ray_start_ordinary}
    assert float(got.depth_min_mm) in starts, (got.depth_min_mm, starts)


@pytest.mark.parametrize("flip", [None, False])
@pytest.mark.parametrize("recon", ["open3d", "confidence"])  # compute / compute_with_sigma
def test_after_a_fallback_the_open3d_model_gets_the_processor_paths_defaults(rec_full, monkeypatch, flip, recon):
    """A graphics-card matcher that fails mid-scan at full resolution with the Open3D tracking model (review 1,
    pipeline F2): from the frame it fails on, the scan runs with what the CPU path's defaults table gives for the
    processor matcher with that model: the flip average (from the failing frame itself), detail mode's 2 px rule,
    the velocity guard and the ray cast's weight threshold 8. The fallback's entry and its sentence say so. What the
    user set is kept."""
    from ohs.app.pipeline import (  # noqa: PLC0415
        CPU_RAYCAST_WEIGHT_THRESHOLD, FramePipeline, PipelineParams, default_depth_params, default_fusion_params)
    from ohs.app.process import _frame_row, fallback_entries, matcher_fallback_warning  # noqa: PLC0415
    from ohs.io.recording import RecordingReader  # noqa: PLC0415
    from ohs.track.markerless import VELOCITY_MAX_ACCEL  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=1)
    reader = RecordingReader(rec_full)
    dp = replace(default_depth_params(1.0), backend="gpu", flip_average=flip)
    fp = replace(default_fusion_params(1.0), model_backend="open3d")
    pp = PipelineParams(use_lasers=False, depth=dp, fusion=fp, recon=recon)
    with FramePipeline(reader.calibration(), pp) as pipe:
        est = pipe.depth_estimator
        assert est.backend == "gpu" and pipe.cpu_defaults_full and pipe.dual_model and pipe.model_backend == "open3d"
        assert pipe.has_confidence == (recon == "confidence")
        before = (pipe.depth_params, pipe.fusion_params)
        assert pipe.depth_params.flip_average is False and pipe.detail_hole_px == 6
        assert (pipe.tracker.params.velocity_max_accel, pipe.tracker.params.raycast_weight_threshold) == (None, 3.0)
        calls = []
        real = est._match
        monkeypatch.setattr(est, "_match", lambda *a: calls.append(1) or real(*a))
        pipe.add_imu(reader.imu_samples())
        res = [pipe.process(reader.frame(i)) for i in range(3)]
        assert est.backend == "cpu" and pipe.gpu_fallbacks == {"depth": "simulated device loss"}
        on = flip is None
        assert est.params.flip_average is on
        assert len(calls) == (4 if on else 2), len(calls)  # frames 1 and 2 on the processor, the flip from frame 1
        assert pipe.detail_hole_px == (2 if on else 6)
        tp = pipe.tracker.params
        assert (tp.velocity_max_accel, tp.raycast_weight_threshold) == (VELOCITY_MAX_ACCEL, CPU_RAYCAST_WEIGHT_THRESHOLD)
        _same_but_ray_start(pipe, tp, pipe.track_fusion_params)
        assert (pipe.depth_params, pipe.fusion_params) == before  # what the scan started with (the report's params)
    changed = {"velocity_max_accel": VELOCITY_MAX_ACCEL, "raycast_weight_threshold": CPU_RAYCAST_WEIGHT_THRESHOLD}
    if on:
        changed = {"flip_average": True, "detail_hole_px": 2, **changed}
    assert res[1].extra["gpu_fallback"] == {"depth": "simulated device loss"}
    assert res[1].extra["gpu_fallback_profile"] == {"defaults": "processor", "changed": changed}
    assert all("gpu_fallback_profile" not in r.extra for k, r in enumerate(res) if k != 1)
    row = _frame_row(res[1])
    (fb,) = fallback_entries(row["gpu_fallback"], row["index"], "stand-in card", row.get("gpu_fallback_profile"))
    assert fb["defaults"] == "processor" and fb["changed"] == changed
    said = matcher_fallback_warning(fb)
    assert ("upside down" in said) == on and "velocity guard" in said, said


def test_after_a_fallback_the_gpu_tracking_model_keeps_the_graphics_card_paths_defaults(rec_full, monkeypatch):
    """The processor matcher with the GPU tracking model (a fallback on a machine with a graphics card): the
    defaults table gives that combination the graphics-card path's settings, so nothing is switched; the sentence
    says the scan goes on with that combination."""
    from ohs.app.pipeline import FramePipeline, PipelineParams, default_depth_params  # noqa: PLC0415
    from ohs.app.process import _frame_row, fallback_entries, matcher_fallback_warning  # noqa: PLC0415
    from ohs.io.recording import RecordingReader  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=1)
    reader = RecordingReader(rec_full)
    dp = replace(default_depth_params(1.0), backend="gpu")
    with FramePipeline(reader.calibration(), PipelineParams(use_lasers=False, depth=dp)) as pipe:
        if pipe.model_backend != "gpu":
            pytest.skip("no GPU tracking model here")
        est = pipe.depth_estimator
        tp0 = pipe.tracker.params
        pipe.add_imu(reader.imu_samples())
        res = [pipe.process(reader.frame(i)) for i in range(3)]
        assert est.backend == "cpu" and est.params.flip_average is False and pipe.detail_hole_px == 6
        _same_but_ray_start(pipe, pipe.tracker.params, tp0)
    assert res[1].extra["gpu_fallback_profile"] == {"defaults": "graphics card", "changed": {}}
    row = _frame_row(res[1])
    (fb,) = fallback_entries(row["gpu_fallback"], row["index"], "stand-in card", row.get("gpu_fallback_profile"))
    assert fb["defaults"] == "graphics card" and "changed" not in fb
    said = matcher_fallback_warning(fb)
    assert "graphics-card path" in said and "upside down" not in said, said


def test_a_fallback_inside_disparity_uses_the_flip_on_that_call(monkeypatch):
    """The GPU matcher failing inside disparity_with_sigma itself: the processor's SGBM on that same call already
    averages with the flip (the parameters read after the switch)."""
    from ohs.vision.depth import DepthParams  # noqa: PLC0415

    install_fake_gpu(monkeypatch, fail_at=0)
    rng = np.random.default_rng(0)
    left, right = (rng.integers(0, 255, (200, 320), dtype=np.uint8) for _ in range(2))
    K = np.array([[300.0, 0, 159.5], [0, 300.0, 99.5], [0, 0, 1]])
    est = DepthEstimator(K, 60.0, DepthParams(backend="gpu", flip_average=False))
    est.flip_on_fallback = True
    calls = []
    real = est._match
    monkeypatch.setattr(est, "_match", lambda *a: calls.append(1) or real(*a))
    est.disparity_with_sigma(left, right)
    assert est.backend == "cpu" and est.params.flip_average is True
    assert len(calls) == 2, len(calls)  # the pair and the pair upside down


def test_a_frames_factor_fuses_as_a_model_made_with_it():
    """``integrate(..., hole_factor=f)`` fuses the frame exactly as a model made with ``f`` does; the model's
    own factor given again changes nothing."""
    from test_track_recon_tsdf import H, W, plane_depth, poses, volume  # noqa: PLC0415

    rng = np.random.default_rng(5)
    T0, T1 = poses(2, 6.0)
    d0, d1 = plane_depth(T0, 0.3, rng), plane_depth(T1, 0.3, rng)
    d1[60:90, 100:160] = 0.0  # a hole, so the factor matters
    s = np.full((H, W), 0.4, np.float32)
    a = volume("cpu", hole_factor=GPU)
    a.integrate(d0, s, T0)
    a.integrate(d1, s, T1, hole_factor=CPU)
    b = volume("cpu", hole_factor=GPU)
    b.integrate(d0, s, T0)
    b.set_hole_factor(*CPU)
    b.integrate(d1, s, T1)
    one = volume("cpu", hole_factor=CPU)  # the second frame alone, in a model made for the processor's matcher
    one.integrate(d1, s, T1)
    alone = volume("cpu", hole_factor=GPU)
    alone.integrate(d1, s, T1, hole_factor=CPU)
    for x, y in ((a, b), (one, alone)):
        (kx, cx), (ky, cy) = x.download(), y.download()
        assert np.array_equal(kx, ky) and all(cx[c].tobytes() == cy[c].tobytes() for c in cx)
    c = volume("cpu", hole_factor=GPU)
    c.integrate(d1, s, T1, hole_factor=GPU)
    e = volume("cpu", hole_factor=GPU)
    e.integrate(d1, s, T1)
    (kc, cc), (ke, ce) = c.download(), e.download()
    assert np.array_equal(kc, ke) and all(cc[k].tobytes() == ce[k].tobytes() for k in cc)
    assert depth_mod.SIGMA_MODELS["cpu"].hole_r_px != depth_mod.SIGMA_MODELS["gpu"].hole_r_px
