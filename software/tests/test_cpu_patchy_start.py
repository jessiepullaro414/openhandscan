"""The start of a scan on patchy depth on the processor path (``ohs.track.markerless``, "A patchy start").

On a real scan of the owner's the processor path tracked one frame of 2,935 and was lost for the whole scan, while the
graphics card tracked it. The filtered depth of its first frames holds nothing (a scan without the dot pattern), so the
scan needs the raw-depth tracker (``ohs.app.pipeline``, "Detailed parts"), and that one lost the start to two rules of
the processor path: its second frame had 186 inliers of 559 points where 300 are asked for, and its model shows only
surface that every frame so far has seen (the weight threshold 8, capped by the frame count), which patchy depth makes
smaller with every frame. Here: a plane with a sphere and a box, seen in patches that change from frame to frame.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs import geometry as G  # noqa: E402
from ohs.app import pipeline as P  # noqa: E402
from ohs.app.pipeline import FramePipeline, PipelineParams, default_depth_params, default_fusion_params  # noqa: E402
from ohs.sim.nominal import nominal_calibration  # noqa: E402

W, H, FPS = 1280, 800, 30.0
CENTER, RADIUS = np.array([0.0, 0.0, 40.0]), 40.0
BOX = (np.array([45.0, -60.0, 0.0]), np.array([85.0, -20.0, 30.0]))


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return G.make_se3(np.stack([x, np.cross(z, x), z], axis=1), eye)


def path(n: int) -> list[np.ndarray]:
    """Camera-to-scene poses: a slow sweep (about 1 mm and 0.2 deg a frame)."""
    out = []
    for k in range(n):
        az, el = np.radians(-10 + 0.2 * k), np.radians(50.0)
        target = np.array([10.0, -15.0 + 0.2 * k, 25.0])
        out.append(look_at(target + 260.0 * np.array([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az),
                                                      np.sin(el)]), target))
    return out


def render(K: np.ndarray, T: np.ndarray) -> np.ndarray:
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1).reshape(-1, 3) @ T[:3, :3].T
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / d[:, 2]
        oc = o - CENTER
        b, a = d @ oc, np.einsum("ij,ij->i", d, d)
        disc = b * b - a * (oc @ oc - RADIUS ** 2)
        ts = (-b - np.sqrt(np.maximum(disc, 0.0))) / a
        ts[(disc < 0) | (ts <= 0)] = np.inf
        t = np.minimum(np.where(t > 0, t, np.inf), ts)
        t1, t2 = (BOX[0] - o) / d, (BOX[1] - o) / d
        tn, tf = np.nanmax(np.minimum(t1, t2), axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
        t = np.minimum(t, np.where((tf >= tn) & (tn > 0), tn, np.inf))
    z = t.reshape(H, W)
    z[~np.isfinite(z) | (z < 150.0) | (z > 450.0)] = 0.0
    return z.astype(np.float32)


def patchy(depth: np.ndarray, rng: np.random.Generator, share: float, box: tuple[int, int] = (320, 260),
           cell: int = 20) -> np.ndarray:
    """``depth`` in the ``box`` (w, h, px) around the picture's middle, in patches of ``cell`` px: a ``share`` of them,
    other ones in every frame, with 0.3 mm of noise."""
    on = (rng.random((H // cell, W // cell)) < share).astype(np.uint8)
    on = cv2.resize(on, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    inside = np.zeros((H, W), bool)
    inside[(H - box[1]) // 2:(H + box[1]) // 2, (W - box[0]) // 2:(W + box[0]) // 2] = True
    return np.where(on & inside & (depth > 0), depth + 0.3 * rng.standard_normal(depth.shape), 0.0).astype(np.float32)


def cpu_pipeline() -> FramePipeline:
    pp = PipelineParams(depth=replace(default_depth_params(1.0), backend="cpu"),
                        fusion=replace(default_fusion_params(1.0), model_backend="open3d"), use_lasers=False)
    return FramePipeline(nominal_calibration(), pp)


def run(pipe: FramePipeline, n: int, share: float, main_share: float = 0.0):
    """The probe's frames of a scan of ``n``: the raw depth patchy, the filtered depth nothing the tracker can use."""
    Ts, rng = path(n), np.random.default_rng(0)
    out, infos = [], []
    for k, T in enumerate(Ts):
        full = render(pipe.K, T)
        raw = patchy(full, rng, share)
        filt = np.zeros_like(raw)
        filt[:40, :120] = np.where(full[:40, :120] > 0, full[:40, :120], 300.0)  # enough to be a frame, no more
        if main_share:
            filt = patchy(full, rng, main_share)
        R = None if k == 0 else Ts[k - 1][:3, :3].T @ T[:3, :3]
        if pipe._probe_left > 0:
            r = pipe._probe_track(filt, raw, k / FPS, R)
        else:
            r = pipe._track_main(filt, None, k / FPS, R,
                                 alt_depth=lambda: P.with_raw_depth(filt, pipe._detail_raw(raw)))
        out.append(r)
        infos.append(None if pipe._probe_res is None else pipe._probe_res.info)
        pipe._n_frames += 1
    return Ts, out, infos


def test_a_patchy_start_is_tracked_on_the_processor_path():
    n = 14
    with cpu_pipeline() as pipe:
        assert pipe.model_backend == "open3d" and pipe.cpu_defaults_full
        Ts, res, infos = run(pipe, n, share=0.75)
        ok = [r.ok for r in res]
        assert all(ok), (ok, [(r.info.get("reason"), r.info.get("n_inliers"), r.info.get("fitness")) for r in res], infos[1])
        assert pipe.tracker.detail_mode  # the raw-depth tracker has the scan
        for k in range(2, n):
            rot, trans = G.pose_error(G.invert_se3(Ts[1]) @ Ts[k], G.invert_se3(res[1].T_wc) @ res[k].T_wc)
            assert rot < 0.3 and trans < 1.5, (k, rot, trans)


def test_only_the_raw_depth_tracker_of_the_full_size_processor_path_has_it():
    with cpu_pipeline() as pipe:
        assert not pipe.tracker.young_retry  # the filtered depth's tracker: which one goes on is decided as before
        probe = pipe._make_probe()
        assert probe.young_retry
        probe.reset()
        assert not probe.young_retry
        probe.close()
    half = PipelineParams(scale=0.5, depth=replace(default_depth_params(0.5), backend="cpu"),
                          fusion=replace(default_fusion_params(0.5), model_backend="open3d"), use_lasers=False)
    # (backend, matcher) other than the processor path's: the graphics card's matcher with the Open3D model
    mixed = PipelineParams(depth=replace(default_depth_params(1.0), backend="gpu"),
                           fusion=replace(default_fusion_params(1.0), model_backend="open3d"), use_lasers=False)
    for pp in (half, mixed):
        with FramePipeline(nominal_calibration(), pp) as pipe:
            if pp is mixed and pipe.depth_estimator.backend != "gpu":
                continue  # no graphics card here
            probe = pipe._make_probe()
            assert not probe.young_retry
            probe.close()


def _tracker(pipe: FramePipeline, young: bool):
    tr = P.MarkerlessTracker(pipe.K, pipe.image_size, pipe.track_fusion_params)
    tr.young_retry = young
    return tr


def test_a_scan_that_loses_no_frame_is_the_same_with_it():
    """Dense depth: every pose and number bit for bit, and nothing says the second try was made."""
    n = 6
    Ts, rng = path(n), np.random.default_rng(1)
    with cpu_pipeline() as pipe:
        depths = [patchy(render(pipe.K, T), rng, 1.0, box=(900, 600)) for T in Ts]
        runs = []
        for young in (False, True):
            tr = _tracker(pipe, young)
            runs.append([tr.track(d, None, k / FPS, None if k == 0 else Ts[k - 1][:3, :3].T @ Ts[k][:3, :3])
                         for k, d in enumerate(depths)])
            tr.close()
    for a, b in zip(*runs):
        assert a.ok and b.ok and np.array_equal(a.T_wc, b.T_wc) and "young_model" not in b.info
        assert a.info.get("n_inliers") == b.info.get("n_inliers")


def test_the_other_gates_still_refuse_a_frame_and_an_older_model_is_judged_as_before(monkeypatch):
    """A frame of something else is still lost, and past YOUNG_RETRY_FRAMES nothing is tried again."""
    from ohs.track import markerless as M

    n = 4
    Ts, rng = path(n), np.random.default_rng(0)
    with cpu_pipeline() as pipe:
        tr = _tracker(pipe, True)
        R = [None] + [Ts[k - 1][:3, :3].T @ Ts[k][:3, :3] for k in range(1, n)]
        depths = [pipe._detail_raw(patchy(render(pipe.K, T), rng, 0.75)) for T in Ts]  # as the probe gets it
        assert all(tr.track(d, None, k / FPS, R[k]).ok for k, d in enumerate(depths[:3]))
        fused = tr.n_integrated
        # a plane tilted the other way, no part of the scene: with the gates as they are on the easier terms it was
        # taken 20 mm off (fitness 0.29, rms 1.2 mm)
        other = np.zeros((H, W), np.float32)
        other[260:540, 460:820] = (420.0 - 0.35 * np.arange(H))[260:540, None]
        r = tr.track(other, None, 3 / FPS, R[3])
        assert not r.ok and tr.n_integrated == fused and r.info["young_model"] is False, r.info
        tr.close()
        # the same patchy second frame, with the model counted as old: lost as before, nothing tried
        monkeypatch.setattr(M, "YOUNG_RETRY_FRAMES", 0)
        tr = _tracker(pipe, True)
        assert tr.track(depths[0], None, 0.0).ok
        r = tr.track(depths[1], None, 1 / FPS, R[1])
        assert not r.ok and r.info["reason"] == "few_inliers" and "young_model" not in r.info
        tr.close()
