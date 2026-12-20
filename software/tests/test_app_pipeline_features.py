"""The pipeline's feature odometry (ohs.app.pipeline, "Feature odometry"; ENGINE_PLAN X4i), an option off by default
(``PipelineParams.feature_odometry``): the tests turn it on, but the one that checks the default.

A 20-frame 640x400 simulated scan without the dots (test_app_pipeline's scan, longer): its depth is sparse (about 2 %
of the picture after the tracking filter) and ICP holds it. For a stretch after the detail probe (frames 11 to 15) the
depth is taken away (the matcher and the tracking filter return nothing, as in a dim room): ICP has nothing to
register, the odometry wakes at the last tracked frame and carries the stretch on the pictures' detail (poses fused
nowhere), and ICP takes over again when the depth is back. The dotted scan (dense depth) never makes the odometry.
"""
from __future__ import annotations

import dataclasses
import json
import logging

import cv2
import numpy as np
import pytest

pytest.importorskip("open3d")

from ohs import geometry as G  # noqa: E402
from ohs.app import pipeline as P  # noqa: E402
from ohs.app.pipeline import FramePipeline, PipelineParams  # noqa: E402
from ohs.app.process import ProcessParams, process_recording  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.server.session import FEATURES_HINT, ScanSession, tracking_state  # noqa: E402
from ohs.track import feature_odometry as FO  # noqa: E402
from ohs.track.markerless import MarkerlessTracker  # noqa: E402
from ohs.types import TrackResult  # noqa: E402
from recordings import scan_recording  # noqa: E402

N = 20
GAP = range(11, 16)  # frames without depth (after the detail probe's first 10 frames)
ON = PipelineParams(recon="open3d", feature_odometry=True)  # the option is off by default: on for these tests
MAX_MM, MAX_DEG = 1.0, 0.2  # the stretch's motion against the truth (measured: about 0.25 mm, 0.05 deg)


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    """The scan with the dots: dense depth (the odometry must stay out of it)."""
    return RecordingReader(scan_recording(tmp_path_factory.mktemp("feat") / "rec", n_frames=8, image_size=(640, 400),
                                          realistic=True, seed=4, depth_every=0))


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    """The same scan without the dots (the dots move with the scanner: no picture detail to follow)."""
    return scan_recording(tmp_path_factory.mktemp("feat") / "rec", n_frames=N, image_size=(640, 400),
                          realistic=True, seed=4, depth_every=0, dots=False)


@pytest.fixture(scope="module")
def reader(rec):
    r = RecordingReader(rec)
    TRUTH[:] = truth(r)
    return r


GAPS: dict = {}
CURRENT: dict = {}
TRUTH: list = []  # the scan's true poses, in the frame of its first frame (the reader fixture)
THIN = 0.03  # the band of rows each depth map keeps on this sparse scan (the raw depth there: about 1.7 %)


def without_depth(monkeypatch, frames=GAP, garbage: dict | None = None, small_border_wakes: bool = False,
                  raw: dict | None = None, stand_in: bool = True):
    """The pipelines made after this see a sparse scan that ICP holds: both depth maps (the tracking filter's and the
    matcher's raw one) keep the matcher's depth in a band of THIN of the rows, and ICP is stood in for (:func:`icp_stand_in`: on this
    sim its registration depends on the depth path, processor or graphics card) and gives every frame its true pose.
    On the frames ``frames`` there is no depth; ``garbage`` {frame: share}: that share of the picture holds depth in
    both maps, ``raw`` {frame: share}: in the raw map only (the filtered one empty); on all of these ICP fails. With
    ``small_border_wakes`` every frame is registered on the small border (``info["sparse_model"]``), else none.
    ``stand_in=False`` (the dotted scan): the depth as it is but on ``frames`` (none), the real ICP."""
    monkeypatch.setitem(GAPS, "frames", set(frames))
    monkeypatch.setitem(GAPS, "garbage", dict(garbage or {}))
    monkeypatch.setitem(GAPS, "raw", dict(raw or {}))
    monkeypatch.setitem(GAPS, "thin", stand_in)
    if stand_in:
        small_border(monkeypatch, range(10 ** 6) if small_border_wakes else ())
        icp_stand_in(monkeypatch)


def small_border(monkeypatch, frames) -> None:
    """The frames ICP (stood in for) registers on the tracker's small border."""
    monkeypatch.setitem(GAPS, "sb", set(frames))
    monkeypatch.setitem(GAPS, "sb_seen", [])


def _band(d: np.ndarray, share: float, keep: bool) -> np.ndarray:
    """Depth in a band of rows round the middle of the picture covering ``share`` of it: ``d``'s own there
    (``keep``), else 400 mm on every pixel of the band (depth that fits nothing)."""
    out = np.zeros_like(d)
    n = int(round(share * d.shape[0]))
    r0 = (d.shape[0] - n) // 2
    out[r0:r0 + n] = d[r0:r0 + n] if keep else 400.0
    return out


def _depth_for(k: int, d: np.ndarray, which: str) -> np.ndarray | None:
    """Frame ``k``'s depth map ``which`` ("filtered" or "raw") on this scan, None: unchanged."""
    if k in GAPS.get("garbage", {}):
        return _band(d, GAPS["garbage"][k], False)
    if k in GAPS.get("raw", {}):
        return _band(d, GAPS["raw"][k], False) if which == "raw" else np.zeros_like(d)
    if k in GAPS.get("frames", ()):
        return np.zeros_like(d)
    return _band(d, THIN, True) if GAPS.get("thin") else None


def icp_fails(k: int) -> bool:
    return k in GAPS["frames"] or k in GAPS["garbage"] or k in GAPS["raw"]


def icp_stand_in(monkeypatch) -> None:
    """MarkerlessTracker.track gives each frame its true pose (``TRUTH``) and fails where the depth was taken away;
    the small border as :func:`small_border` says. Everything else of the tracker (its model, its integrate, its
    register) is its own."""

    def track(self, depth, sigma=None, t=None, R_prior=None, alt_depth=None, **k):
        f = CURRENT["pipe"].n_frames
        if icp_fails(f):
            T = np.array(self._T_last) if getattr(self, "_T_last", None) is not None else np.eye(4)
            return TrackResult(T, False, {"reason": "few_inliers"})
        info: dict = {"fitness": 1.0, "rmse_mm": 0.1}
        if f == 0:
            info["first_frame"] = True
        if f in GAPS["sb"]:
            info["sparse_model"] = True
            self._sparse_frames += 1
            GAPS["sb_seen"].append(f)
        return TrackResult(np.array(TRUTH[f]), True, info)

    monkeypatch.setattr(MarkerlessTracker, "track", track)


def _sparse(pipe: FramePipeline) -> None:
    CURRENT["pipe"] = pipe
    est = pipe.depth_estimator
    for name in ("compute", "compute_with_sigma"):
        real = getattr(est, name, None)
        if real is None:
            continue

        def wrapped(left, right, _real=real):
            out = _real(left, right)
            d = out[0] if isinstance(out, tuple) else out
            d = _depth_for(pipe.n_frames, d, "raw")
            if d is None:
                return out
            return (d,) + tuple(out[1:]) if isinstance(out, tuple) else d

        setattr(est, name, wrapped)
    real_collect = est.collect  # a depth begun ahead (process_recording) comes through collect, in the frame's turn

    def collect(job):
        out = real_collect(job)
        d = _depth_for(pipe.n_frames, out[0], "raw")
        return out if d is None else (d,) + tuple(out[1:])

    est.collect = collect
    real_input = pipe.tracking_input  # the tracking filter may start from the matcher's own map: set too

    def tracking_input(depth):
        k = pipe.n_frames
        if GAPS.get("thin") and not icp_fails(k):
            return depth  # the matcher's band as it is (the filter would erode a band that thin away)
        d = real_input(depth)
        out = _depth_for(k, d, "filtered")
        return d if out is None else out

    pipe.tracking_input = tracking_input


def run(reader, params=None, n=N, between=None, detail=False):
    pipe = FramePipeline(reader.calibration(), params or ON)
    _sparse(pipe)
    if detail:  # the scan tracks on the raw-depth map (ohs.app.pipeline, "Detailed parts")
        pipe.tracker.detail_mode = True
    pipe.add_imu(reader.imu_samples())
    res = []
    for i in range(n):
        res.append(pipe.process(reader.frame(i)))
        if between is not None:
            between(pipe, i)
    return pipe, res


def truth(reader):
    gt = reader.ground_truth_poses()
    return [G.invert_se3(gt[0]) @ gt[k] for k in range(len(gt))]


def odometry_says(monkeypatch, change):
    """FeatureOdometry.process's result changed by ``change(frame, result)`` (a new result, or None: unchanged)."""
    real = FO.FeatureOdometry.process
    count = {"pipe": None}

    def process(self, left, right, t=None, R_gyro=None, laser_mask=None):
        r = real(self, left, right, t=t, R_gyro=R_gyro, laser_mask=laser_mask)
        out = change(count["pipe"].n_frames, r) if count["pipe"] is not None else None
        return r if out is None else out

    monkeypatch.setattr(FO.FeatureOdometry, "process", process)
    real_init = FramePipeline.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        count["pipe"] = self

    monkeypatch.setattr(FramePipeline, "__init__", init)


def sources(res):
    return [r.track.info.get("source") if r.track.ok else None for r in res]


# --------------------------------------------------------------------------- the default
def test_off_by_default_a_sparse_scan_is_as_without_it(rec, reader, tmp_path, monkeypatch):
    """With the default the odometry is never built, even on the stretch without depth: no "features" pose, no
    features_frames.csv, no sources in the report, no warning, no "features" hint."""
    assert PipelineParams().feature_odometry is False
    without_depth(monkeypatch)
    made, states = [], []
    real_init = FramePipeline.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        _sparse(self)
        made.append(self)

    real_process = FramePipeline.process

    def process(self, *a, **k):
        r = real_process(self, *a, **k)
        states.append(tracking_state(r.track, "markerless"))
        assert self._fo_frame is None and self._fo_prev is None and "features" not in r.timings_ms
        return r

    monkeypatch.setattr(FramePipeline, "__init__", init)
    monkeypatch.setattr(FramePipeline, "process", process)
    out = process_recording(rec, tmp_path / "out", params=ProcessParams(pipeline=PipelineParams(recon="open3d")))
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert made[0].features is None and made[0].pose_sources == {}
    assert rep["frames"]["tracked"] == N - len(GAP)
    assert "sources" not in rep["frames"] and "sparse_frames" not in rep["frames"]
    assert not [x for x in rep["warnings"] if "picture's detail" in x]
    assert not (tmp_path / "out" / "features_frames.csv").exists() and "features_frames" not in out["files"]
    assert all(r.get("source") is None for r in rep["per_frame"])
    assert not [s for s in states if s.get("code") == "features"]


# --------------------------------------------------------------------------- dormant
def test_a_dense_scan_never_makes_the_odometry(dense, monkeypatch):
    """(The judge of "nothing changes" is tests/test_app_process_unchanged.py's digests.)"""
    made = []
    real_init = FO.FeatureOdometry.__init__

    def init(self, *a, **k):
        made.append(1)
        real_init(self, *a, **k)

    monkeypatch.setattr(FO.FeatureOdometry, "__init__", init)
    pipe, res = run(dense, n=8)
    assert not made and pipe.features is None
    assert all("features" not in r.timings_ms for r in res)
    assert pipe.pose_sources == {"icp": 8}
    pipe.close()


def test_one_frame_without_depth_on_a_dense_scan_does_not_wake_it(dense, monkeypatch):
    """A dense scan (the dots) loses one frame's depth: no sparse scan, the frame stays failed (the odometry would
    follow the dots, which move with the scanner) and ICP takes the next one up."""
    without_depth(monkeypatch, frames={3}, stand_in=False)
    pipe, res = run(dense, n=6)
    assert pipe.features is None and not res[3].track.ok
    assert all(r.track.ok for k, r in enumerate(res) if k != 3)
    pipe.close()


# --------------------------------------------------------------------------- the stretch
def test_a_stretch_without_depth_is_carried_by_the_pictures(reader, monkeypatch):
    without_depth(monkeypatch)
    pipe, res = run(reader)
    gt = truth(reader)
    assert pipe.features is not None
    assert all(s == "icp" for s in sources(res)[:GAP[0]])
    assert res[GAP[0]].extra.get("features_woke")
    k0 = GAP[0] - 1  # the last frame ICP tracked: the odometry starts there
    for k in GAP:
        tr = res[k].track
        assert tr.ok and tr.info["source"] == "features", (k, tr.info)
        assert tr.info["features_quality"] >= P.FEATURES_MIN_QUALITY
        rel = G.invert_se3(res[k0].track.T_wc) @ tr.T_wc
        rot, mm = G.pose_error(G.invert_se3(gt[k0]) @ gt[k], rel)
        assert rot < MAX_DEG and mm < MAX_MM, (k, rot, mm)
    # the depth is back: ICP takes over again from its own last pose (the tracker is still at frame 10)
    after = sources(res)[GAP[-1] + 1:]
    assert all(s == "icp" for s in after), after
    n = {s: sources(res).count(s) for s in ("icp", "features")}
    assert pipe.pose_sources == {s: v for s, v in n.items() if v}
    assert sum(pipe.pose_sources.values()) == pipe.n_tracked == N
    n_gap = sum(len(p) for k in GAP for p in res[k].laser_points.values())
    assert pipe.features_laser_points == n_gap and pipe.features_longest_run == len(GAP)
    assert len(pipe.laser_cloud()) == sum(len(p) for r in res for p in r.laser_points.values())
    pipe.close()


def test_the_hook_never_registers_or_fuses(reader, monkeypatch):
    """Nothing of the odometry's part of a frame calls the tracker's ``register`` or ``integrate`` (a frame ICP failed
    is either the odometry's, fused nowhere, or lost: no registration from the odometry's pose, ICP's authority
    outside its own guards; a later idea, NOTES)."""
    without_depth(monkeypatch, frames=set(), garbage={k: 0.02 for k in GAP})
    inside = {"on": False}
    calls = []
    real_step = FramePipeline._features_step

    def step(self, *a, **k):
        inside["on"] = True
        try:
            return real_step(self, *a, **k)
        finally:
            inside["on"] = False

    monkeypatch.setattr(FramePipeline, "_features_step", step)
    for name in ("register", "integrate"):
        real = getattr(MarkerlessTracker, name)
        monkeypatch.setattr(MarkerlessTracker, name,
                            lambda self, *a, _n=name, _r=real, **k: (calls.append(_n) if inside["on"] else None,
                                                                     _r(self, *a, **k))[1])
    pipe, res = run(reader)
    assert all(res[k].track.info["source"] == "features" for k in GAP)
    assert set(pipe.pose_sources) == {"icp", "features"} and not calls
    pipe.close()


def test_a_features_pose_is_fused_nowhere(reader, monkeypatch):
    """Neither the tracking model nor the mesh's model gets a "features" frame, even with some depth (2 % of the
    picture, that fits nothing); the tracker keeps its last ICP pose."""
    without_depth(monkeypatch, frames=set(), garbage={k: 0.02 for k in GAP})
    calls = []
    real = MarkerlessTracker.integrate

    def integrate(self, depth, *a, **k):
        calls.append((P_holder["pipe"].n_frames, self))
        return real(self, depth, *a, **k)

    P_holder: dict = {}
    real_init = FramePipeline.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        P_holder["pipe"] = self

    monkeypatch.setattr(FramePipeline, "__init__", init)
    monkeypatch.setattr(MarkerlessTracker, "integrate", integrate)
    last = {}

    def between(pipe, i):
        last[i] = np.array(pipe.tracker._T_last)

    pipe, res = run(reader, between=between)
    assert all(res[k].track.info["source"] == "features" for k in GAP)
    assert not [c for c in calls if c[0] in GAP]
    assert all(np.array_equal(last[k], last[GAP[0] - 1]) for k in GAP)  # the tracker's own last pose stays
    pipe.close()


def test_without_the_odometry_the_stretch_is_lost(reader, monkeypatch):
    without_depth(monkeypatch)
    pipe, res = run(reader, PipelineParams(recon="open3d", feature_odometry=False))
    assert pipe.features is None and pipe.pose_sources == {}  # off: not even counted
    assert not any(res[k].track.ok for k in GAP) and pipe.n_tracked < N
    pipe.close()


def test_without_a_gyro_the_stretch_is_carried_too(reader, monkeypatch):
    without_depth(monkeypatch)
    pipe, res = run(reader, PipelineParams(recon="open3d", feature_odometry=True, use_imu=False))
    assert not pipe.gyro_enabled
    assert all(s == "features" for s in sources(res)[GAP[0]:GAP[-1] + 1])
    pipe.close()


def test_icp_is_in_charge_whenever_it_tracks(reader, monkeypatch):
    """A frame ICP tracked keeps ICP's result, pose and all; the odometry only ever stands in for a failed one. (Here
    as it is: the small border wakes the odometry right after the detail probe, and it stays awake.)"""
    without_depth(monkeypatch, small_border_wakes=True)
    seen = []
    real = FramePipeline._features_step

    def step(self, res, *a, **k):
        assert self._probe_left <= 0 and self._start is None  # not while the detail probe or the start is open
        T = None if res.T_wc is None else np.array(res.T_wc)
        out = real(self, res, *a, **k)
        seen.append((res.ok, T, res, out))
        return out

    monkeypatch.setattr(FramePipeline, "_features_step", step)
    pipe, res = run(reader)
    assert len(seen) >= len(GAP) and any("features_woke" in r.extra for r in res[:GAP[0]])
    assert all(s == "features" for s in sources(res)[GAP[0]:GAP[-1] + 1])
    for ok, T, before, after in seen:
        if ok:
            assert after is before and after.info["source"] == "icp" and np.array_equal(after.T_wc, T)
        elif after.ok:
            assert after.info["source"] == "features"
    pipe.close()


def test_the_odometry_sees_no_laser_light(reader, monkeypatch):
    """Awake, every frame's laser lines go to the odometry as its laser mask, and no feature sits on them."""
    without_depth(monkeypatch)
    masks = []
    real = FO.FeatureOdometry.process

    def process(self, left, right, t=None, R_gyro=None, laser_mask=None):
        out = real(self, left, right, t=t, R_gyro=R_gyro, laser_mask=laser_mask)
        masks.append((laser_mask, self.track_uv))
        return out

    monkeypatch.setattr(FO.FeatureOdometry, "process", process)
    pipe, res = run(reader, n=GAP[-1] + 1)
    assert len(masks) == len(GAP) + 1  # the wake: the last tracked frame, then each frame
    for (m, uv), r in zip(masks[1:], res[GAP[0]:]):
        assert m is not None and m.sum() > 50
        lines = np.vstack([r.lines.vertical, r.lines.horizontal]).round().astype(int)
        assert m[lines[:, 1], lines[:, 0]].all()  # the frame's own lines
        if len(uv):
            near = np.zeros_like(m)
            near[lines[:, 1], lines[:, 0]] = 1
            near = cv2.dilate(near, np.ones((9, 9), np.uint8))
            u = np.round(uv).astype(int)
            assert not near[u[:, 1], u[:, 0]].any()
    pipe.close()


# --------------------------------------------------------------------------- what wakes it, what it takes
@pytest.mark.parametrize("share, wakes", [(0.025, True), (0.035, False)])
def test_it_wakes_only_on_sparse_depth(reader, monkeypatch, share, wakes):
    """A failed frame wakes it only when its filtered depth covers less than FEATURES_WAKE_VALID (0.03) (the frame
    before: under 2 %)."""
    assert P.FEATURES_WAKE_VALID == 0.03
    without_depth(monkeypatch, frames=set(), garbage={GAP[0]: share})
    pipe, res = run(reader, n=GAP[0] + 1)
    assert not res[GAP[0]].track.ok or res[GAP[0]].track.info.get("source") == "features"
    assert bool(res[GAP[0]].extra.get("features_woke")) == wakes
    assert (pipe.features is not None) == wakes
    pipe.close()


def test_it_wakes_on_a_frame_icp_took_on_the_small_border(reader, monkeypatch):
    without_depth(monkeypatch, frames=set())
    small_border(monkeypatch, {12})
    pipe, res = run(reader, n=14)
    assert res[12].extra.get("features_woke") and res[12].track.info["source"] == "icp"
    assert "features" in res[13].extra and not res[11].extra.get("features_woke")
    pipe.close()


def test_a_wake_never_starts_from_an_old_frame(reader, monkeypatch):
    """ICP fails on frames 11-12 with depth that fits nothing (no wake), then frame 13 has none: the last tracked
    frame is 3 frames old, more than FEATURES_WAKE_MAX_AGE: no wake."""
    without_depth(monkeypatch, frames={13}, garbage={11: 0.05, 12: 0.05})
    pipe, res = run(reader, n=14)
    assert not res[11].track.ok and not res[12].track.ok
    assert pipe.features is None and not res[13].track.ok
    pipe.close()


@pytest.mark.parametrize("q, taken", [(P.FEATURES_MIN_QUALITY - 0.01, False), (P.FEATURES_MIN_QUALITY + 0.01, True)])
def test_the_quality_line(reader, monkeypatch, q, taken):
    without_depth(monkeypatch)
    odometry_says(monkeypatch, lambda k, r: dataclasses.replace(r, quality=q) if k == 13 and r.ok else None)
    pipe, res = run(reader, n=14)
    assert res[13].track.ok == taken
    if not taken:
        assert res[13].extra["features"]["refused"] == "quality"
    pipe.close()


def test_a_relocalised_pose_alone_is_not_taken(reader, monkeypatch):
    without_depth(monkeypatch)
    odometry_says(monkeypatch, lambda k, r: dataclasses.replace(r, status="relocalised") if k == 13 and r.ok else None)
    pipe, res = run(reader, n=14)
    assert not res[13].track.ok and res[13].extra["features"]["refused"] == "relocalised"
    pipe.close()


def test_a_frame_with_depth_icp_rejects_is_not_taken(reader, monkeypatch):
    """Awake, a frame whose filtered depth covers 5 % and fits nothing (ICP fails even from the odometry's pose):
    evidence against the odometry, lost as before; the next frame without depth is carried again."""
    without_depth(monkeypatch, frames=set(GAP) - {13}, garbage={13: 0.05})
    pipe, res = run(reader, n=15)
    assert res[12].track.info["source"] == "features"
    assert not res[13].track.ok and res[13].extra["features"]["refused"] == "depth"
    assert res[14].track.ok and res[14].track.info["source"] == "features"
    pipe.close()


@pytest.mark.parametrize("detail", [False, True])
def test_in_detail_mode_the_raw_depth_map_is_judged(reader, monkeypatch, detail):
    """The stretch has no filtered depth but 10 % of the picture in the raw map, and ICP fails there. On the filtered
    depth (the tracker's map) that is a stretch without depth: carried. In detail mode the tracker tracks on the
    raw-depth map: that is depth ICP rejected, over FEATURES_WAKE_VALID_DETAIL: no wake, lost as before."""
    without_depth(monkeypatch, frames=set(), raw={k: 0.10 for k in GAP})
    pipe, res = run(reader, n=GAP[-1] + 1, detail=detail)
    assert pipe.tracker.detail_mode == detail
    if detail:
        assert pipe._fo_valid > P.FEATURES_WAKE_VALID_DETAIL  # what it judged: the raw-depth map's share
        assert pipe.features is None and not any(res[k].track.ok for k in GAP)
    else:
        assert pipe._fo_valid == 0.0
        assert all(s == "features" for s in sources(res)[GAP[0]:])
    pipe.close()


def test_in_detail_mode_its_own_line(reader, monkeypatch):
    """In detail mode a stretch whose raw-depth map covers 3 % (under FEATURES_WAKE_VALID_DETAIL, 0.06; over the
    filtered depth's line) wakes it and is carried; a frame of it with 8 % is depth ICP rejected: refused."""
    assert P.FEATURES_WAKE_VALID_DETAIL == 0.06
    without_depth(monkeypatch, frames=set(), raw={11: 0.03, 12: 0.03, 13: 0.08, 14: 0.03})
    pipe, res = run(reader, n=15, detail=True)
    assert res[11].extra.get("features_woke")
    assert sources(res)[11:15] == ["features", "features", None, "features"]
    assert res[13].extra["features"]["refused"] == "depth"
    pipe.close()


@pytest.mark.parametrize("cap", ["frames", "mm"])
def test_the_run_cap(reader, monkeypatch, cap):
    """At most FEATURES_RUN_FRAMES frames and FEATURES_RUN_MM of path since the last ICP pose (the scan moves about
    3.5 mm a frame): after it the frames are lost as before."""
    without_depth(monkeypatch)
    if cap == "frames":
        monkeypatch.setattr(P, "FEATURES_RUN_FRAMES", 2)
    else:
        monkeypatch.setattr(P, "FEATURES_RUN_MM", 6.0)
    pipe, res = run(reader, n=GAP[-1] + 1)
    s = sources(res)[GAP[0]:]
    assert s[:2] == ["features", "features"] if cap == "frames" else s[0] == "features"
    first_refused = 2 if cap == "frames" else s.index(None)
    assert all(x is None for x in s[first_refused:])
    assert res[GAP[0] + first_refused].extra["features"]["refused"] == "run_cap"
    pipe.close()


def test_the_odometry_lost_while_awake(reader, monkeypatch):
    without_depth(monkeypatch)
    lost = lambda k, r: (dataclasses.replace(r, ok=False, T_wc=None, status="lost", reason="no_tracks", quality=0.0)  # noqa: E731
                         if k == 13 else None)
    odometry_says(monkeypatch, lost)
    pipe, res = run(reader, n=GAP[-1] + 1)
    assert res[12].track.ok and not res[13].track.ok
    assert res[13].extra["features"]["status"] == "lost"
    pipe.close()


def test_an_odometry_that_raises_is_switched_off(reader, monkeypatch, caplog):
    without_depth(monkeypatch)

    def boom(k, r):
        if k == 13:
            raise RuntimeError("a broken picture")
        return None

    odometry_says(monkeypatch, boom)
    with caplog.at_level(logging.WARNING, logger="ohs.app.pipeline"):
        pipe, res = run(reader)
    assert res[12].track.info["source"] == "features"
    assert not res[13].track.ok and "features_failed" in res[13].extra
    assert all("features" not in r.extra for r in res[14:])
    assert sum("feature odometry failed" in m for m in caplog.messages) == 1
    assert all(not r.track.ok for r in res[14:GAP[-1] + 1])  # the rest of the stretch is lost, as without it
    assert sources(res)[GAP[-1] + 1:] == ["icp"] * (N - GAP[-1] - 1)  # the scan goes on: ICP takes it up again
    pipe.close()


def test_the_guard_wraps_the_odometrys_own_calls_only(reader, monkeypatch):
    """An error outside the odometry's own calls (here: the laser mask, the laser stage's lines) is not swallowed by
    the odometry's guard: it is the pipeline's, as without the odometry."""
    without_depth(monkeypatch)
    real = FramePipeline._laser_mask

    def mask(self, lines):
        if self.n_frames == 13:
            raise ValueError("the laser stage's own fault")
        return real(self, lines)

    monkeypatch.setattr(FramePipeline, "_laser_mask", mask)
    with pytest.raises(ValueError, match="laser stage"):
        run(reader)


# --------------------------------------------------------------------------- sleep, rewind, reset
def test_dormant_again_after_a_run_of_icp_frames(dense, monkeypatch):
    """The dotted scan with one frame without depth, its depth counted as sparse (FEATURES_WAKE_VALID 1): the
    odometry wakes there, and sleeps after FEATURES_SLEEP_AFTER frames ICP tracked on the full border; dormant, a
    frame pays nothing. (The detail probe is off here: it would hold the frames.)"""
    monkeypatch.setattr(P, "DETAIL_PROBE_FRAMES", 0)
    without_depth(monkeypatch, frames={3}, stand_in=False)
    monkeypatch.setattr(P, "FEATURES_SLEEP_AFTER", 2)
    monkeypatch.setattr(P, "FEATURES_WAKE_VALID", 1.0)
    pipe, res = run(dense, n=8)
    assert res[3].extra.get("features_woke")
    assert [k for k, r in enumerate(res) if r.extra.get("features_slept")] == [5]
    assert all("features" in r.extra for r in res[3:6])
    assert all("features" not in r.extra and "features" not in r.timings_ms for r in res[6:])
    pipe.close()


def test_a_rewind_and_reset_put_the_odometry_back(reader, monkeypatch):
    without_depth(monkeypatch)
    pipe, res = run(reader, n=GAP[0] + 2)
    assert pipe._fo_awake and pipe.pose_sources.get("features")
    ScanSession._rebuild(object(), pipe, [])  # the session's rewind (nothing kept)
    assert not pipe._fo_awake and pipe.pose_sources == {} and pipe._fo_prev is None
    assert pipe.features.n_keyframes == 0
    pipe.process(reader.frame(GAP[0] + 2))  # still no depth: nothing to start from, stays dormant
    assert not pipe._fo_awake
    pipe.reset()
    assert pipe.pose_sources == {} and pipe.features_laser_points == 0 and not pipe._fo_awake
    pipe.close()


# --------------------------------------------------------------------------- the report, the live hint
def test_the_report_counts_the_sources_and_warns(rec, reader, tmp_path, monkeypatch):
    without_depth(monkeypatch)
    real_init = FramePipeline.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        _sparse(self)

    monkeypatch.setattr(FramePipeline, "__init__", init)
    out = process_recording(rec, tmp_path / "out", params=ProcessParams(pipeline=ON))
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    src = rep["frames"]["sources"]
    assert src.get("features", 0) >= len(GAP) and sum(src.values()) == rep["frames"]["tracked"] == N
    assert out["frames"]["sources"] == src
    w = [x for x in rep["warnings"] if "picture's detail" in x]
    assert len(w) == 1 and w[0].startswith(f"{src['features']:,} frames")
    assert isinstance(rep["frames"]["sparse_frames"], int)
    # the frames no later stage may fuse the depth of (their poses are in trajectory.csv as any other)
    rows = (tmp_path / "out" / "features_frames.csv").read_text().splitlines()
    feat = [k for k, r in enumerate(rep["per_frame"]) if r.get("source") == "features"]
    assert rows[0] == "index,t,features_quality" and [int(x.split(",")[0]) for x in rows[1:]] == [
        rep["per_frame"][k]["index"] for k in feat] and len(feat) == src["features"]
    assert out["files"]["features_frames"].endswith("features_frames.csv")


def test_a_normal_scans_report_says_nothing_new(dense, tmp_path):
    process_recording(dense.path, tmp_path / "out", params=ProcessParams(pipeline=ON))
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert "sources" not in rep["frames"] and "sparse_frames" not in rep["frames"]
    assert not [x for x in rep["warnings"] if "picture's detail" in x]
    assert not (tmp_path / "out" / "features_frames.csv").exists()


def test_a_sparse_scan_icp_holds_reports_nothing_new(reader, tmp_path, monkeypatch):
    """The sparse scan, all of it tracked by ICP on the small border (the odometry awake throughout, never needed):
    the report has no sources and no sparse_frames."""
    without_depth(monkeypatch, frames=set(), small_border_wakes=True)
    real_init = FramePipeline.__init__
    made = []

    def init(self, *a, **k):
        real_init(self, *a, **k)
        _sparse(self)
        made.append(self)

    monkeypatch.setattr(FramePipeline, "__init__", init)
    process_recording(reader.path, tmp_path / "out", params=ProcessParams(pipeline=ON))
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["frames"]["tracked"] == N and len(GAPS["sb_seen"]) >= N and made[0].features is not None
    assert "sources" not in rep["frames"] and "sparse_frames" not in rep["frames"]


def test_the_live_hint_while_the_pictures_carry_the_scan():
    trk = tracking_state(TrackResult(np.eye(4), True, {"source": "features"}), "markerless")
    assert trk["state"] == "ok" and trk["code"] == "features" and trk["reason"] == FEATURES_HINT
    assert tracking_state(TrackResult(np.eye(4), True, {"source": "icp"}), "markerless")["code"] is None


# --------------------------------------------------------------------------- the session keeps nothing of it
class _Rec:
    def __init__(self):
        self.fused = []

    def integrate(self, depth, sigma, T, **k):
        self.fused.append(np.array(T))

    def reset(self):
        self.fused.clear()


class _Pipe:
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 100.0], [0.0, 0.0, 1.0]])
    gpu_fallbacks: dict = {}
    image_size = (320, 200)
    dual_model = False

    def __init__(self):
        self.markerless = _Rec()

    def reset_features(self):
        pass


def test_the_session_keeps_no_depth_or_coverage_of_a_features_frame(tmp_path):
    """A "features" frame keeps no depth and no coverage in the session: a rewind's rebuild fuses none of it."""
    from types import SimpleNamespace

    from ohs.app.config import Config
    from ohs.sim.nominal import nominal_calibration

    s = ScanSession(calib=nominal_calibration((640, 400)), mode="markerless", rec_dir=tmp_path / "rec",
                    project_id="p", scan_id="s", cfg=Config(), hub=SimpleNamespace(
                        publish_json=lambda *a, **k: None, publish_binary=lambda *a, **k: None,
                        wants=lambda kind: False, preview_hz=lambda: 0.0),
                    use_imu=False, use_lasers=False)
    s._mesh_worker = SimpleNamespace(submit=lambda *a, **k: None)
    pipe = _Pipe()
    depth = np.full((200, 320), 250.0, np.float32)
    srcs = ["icp", "features", "features", "icp"]
    for i, src in enumerate(srcs):
        T = np.eye(4)
        T[0, 3] = 60.0 * i  # far apart: every frame a keyframe
        res = SimpleNamespace(track=TrackResult(T, True, {"source": src}), depth=depth, t=100.0 + 1.0 * i,
                              laser_points={}, timings_ms={"total": 10.0}, left_r=None, lines=None)
        s._after(pipe, res, 0.0)
    kept = list(s._ring)
    assert [e.depth is None for e in kept] == [src == "features" for src in srcs]
    assert [len(e.keys) == 0 for e in kept] == [src == "features" for src in srcs]
    s._rebuild(pipe, kept)
    assert [float(T[0, 3]) for T in pipe.markerless.fused] == [0.0, 180.0]
