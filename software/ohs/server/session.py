"""A live scan: raw recording, the live ``FramePipeline``, previews, mesh snapshots, pause / rewind / stop.

Threads (all daemon threads, stopped and joined by :meth:`ScanSession.stop`):

* The **device threads** (:mod:`ohs.server.devices`) call :meth:`ScanSession.on_frame`,
  :meth:`~ScanSession.on_imu` and :meth:`~ScanSession.on_event`. While scanning, *every* frame goes
  to the recorder (:class:`ohs.app.live.Recorder`, its own writer thread and PNG pool); IMU samples
  and events are recorded while scanning and while paused (so offline tracking can bridge a pause
  with the gyro). The newest frame also goes to a latest-only slot for processing.
* ``ohs-scan`` **owns the** :class:`~ohs.app.pipeline.FramePipeline` (created, used and closed in
  this thread; it is not thread-safe) at ``PipelineParams(scale=cfg.live.scale (0.5), mode=...)``
  with the live depth range and voxel size (:meth:`ohs.app.live.PipelineProcessor.params`, the
  same settings as ``ohs scan``). Per frame it feeds the pending IMU samples, runs
  ``process()`` and publishes ``pose`` (and ``ghost`` = the last good pose while lost), updates
  the status numbers (tracking state, distance, rates, laser points) and hands previews and mesh
  snapshots to two encoder threads. Frames that were not recorded (before the recorder opened,
  while paused) are only *viewed*: rectified, depth and laser lines for the previews and the
  distance gauge, nothing integrated.
* ``ohs-scan-preview`` encodes the JPEG previews; ``ohs-scan-mesh`` decimates, colours and frames
  the mesh snapshots (:mod:`ohs.server.meshing`). Each keeps only the newest item.

**Mesh snapshots** are extracted from ``pipeline.mesh()`` in ``ohs-scan`` every 1.5 s (or every
10x the extraction time, whichever is longer, so extraction takes at most ~10 % of the thread,
``MESH_DUTY``) when the model changed and a client wants meshes; none while the tracker is lost
or has just relocalised (``MESH_SETTLE_FRAMES``). Open3D's extraction holds Python's lock for its
whole run (every thread of the app stops, the camera's included), so a snapshot also waits until
the scanner is nearly still (``MESH_STILL_MM`` / ``MESH_STILL_DEG`` of motion expected during one,
from the tracker's last step), but at most ``MESH_MAX_WAIT_S`` after the last one (or its duty
period plus ``MESH_STILL_LOOK_S``, if longer). With ``[live] mesh_worker`` (default on, X4q-4b) the
processing thread only copies the grid's blocks (:func:`ohs.server.mesh_worker.copy_grid`, ~20 ms at the
owner's scan size, Python's lock held a few ms of it) and a worker process started with the recording
extracts the mesh (the same mesh, up to order); the duty limit and the still-moment rule then go by the
copy's time. Until the worker is ready, and for the rest of the scan once it fails, snapshots are
made in place as above. The live stats
(and the recording's ``live_stats``) count the snapshots, those put off, and the longest wait.

**Depth one frame ahead** (``[live] depth_ahead``, off by default, ENGINE_PLAN X4q-5): just before a
frame is tracked, the newest frame is taken from the slot and, if it will be processed, its depth is
begun (``FramePipeline.process(ahead=...)``); the loop processes that frame next. A command (a rewind),
a pause or the switch-off (the frame goes to the preview), an error and the loop's end drop it.

**Live laser points** are looked for on one processed frame in ``LIVE_LASER_EVERY`` (the
recording keeps every frame; Make mesh finds the points again from it): the laser count adds the
points found; between those frames the preview overlay and the per-frame count show the last ones
found.

**Rewind.** For every tracked (fused) frame the session keeps ``(t, T_wc, coverage cells, laser
count)``, and for keyframes (moved >= 4 mm or 2 deg, or 0.5 s since the last one) also the depth
map at half the live resolution as float16 (125 KB at 320x200). Above 256 MB of keyframes (about
4 minutes of continuous sweeping at the live rate) every other keyframe of the older half is
dropped, so long scans keep an ever sparser history. ``rewind(N)`` (run in ``ohs-scan``):

1. ``t1`` = the newest recorded frame time, ``t0 = t1 - N`` (frame clock; paused time counts);
2. every kept frame with ``t >= t0`` is dropped (its coverage and laser counts are subtracted);
3. the reconstruction and tracking TSDFs are reset and rebuilt from the remaining keyframes
   (depth upsampled back to the live size, the tracking model from the filtered depth as in the
   pipeline). At most ``2 s / cost-per-keyframe`` keyframes are re-integrated (~10 ms each on the
   development PC, so ~200): all of the most recent quarter of that budget and an even subsample
   of the older ones. The TSDF weights are then scaled by ``kept frames / rebuilt keyframes`` so
   that the rebuilt model keeps its "observation count" (it matters for the ray-cast and
   meshing weight thresholds); this needs the CPU device;
4. ``Event(t1, "cut", "t0,t1")`` goes into the recording; ``ohs process`` skips frames in that
   interval.

Limits: the rebuilt live model is coarser than before (half-resolution depth, subsampled keyframes)
until new frames refine it; the marker map (marker mode) is not rewound; the pipeline's own laser
cloud is not rewound (the laser count shown is the session's own, which is); and after a rewind the
tracker restarts from the last kept pose, so the user has to return near it (the ghost shows it).

Pause stops recording frames and integrating; the emitters switch off and come back on resume.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ohs.server.imaging import PreviewPublisher, ViewTools, encode_jpeg, left_view
from ohs.server.mesh_worker import copyable
from ohs.server.meshing import CoverageGrid, decimate, dilate_on_mesh, quality_colors
from ohs.server.near import LiveDistance, scan_near_end_mm
from ohs.server.protocol import ApiError, ghost_message, mesh_message, pose_message
from ohs.server.util import LatestWorker, RateMeter, join_thread, safe_call

__all__ = ["ScanSession", "tracking_state", "LOST_HINTS"]

log = logging.getLogger(__name__)

MESH_PERIOD_S = 1.5
#: 2026-12-15 (X4q): a mesh snapshot takes at most this share of the processing thread (was 0.20, "5x its own time"):
#: late in the owner's 192 s scan a snapshot took 144 ms, and the tracker processed only 7.5 frames a second
MESH_DUTY = 0.10
#: 2026-12-15 (X4q): no mesh snapshot while the tracker is lost, nor until this many frames in a row tracked after a
#: lost one (a relocalisation and the frames just after it): the next frame matters most then
MESH_SETTLE_FRAMES = 3
#: 2026-12-15 (X4q-4a): Open3D's mesh extraction holds Python's lock for its whole run (144-165 ms late in the owner's
#: scan): no other thread of the app runs meanwhile, so the camera loses frames and the tracker the hand's motion (both
#: wrong re-locks of that scan came right after a snapshot). A snapshot is taken when the scanner is nearly still: the
#: motion expected during one snapshot (the tracker's last step rate times the last snapshot's time) at most
#: MESH_STILL_MM and MESH_STILL_DEG
MESH_STILL_MM = 2.0
MESH_STILL_DEG = 0.5
#: 2026-12-15 (X4q-4a): ... but not put off for ever: this long after the last snapshot it is taken anyway
MESH_MAX_WAIT_S = 5.0
#: 2026-12-15 (X4q-4a review): a slow snapshot's duty period (ex / MESH_DUTY: 6 s at 0.6 s) may outlast
#: MESH_MAX_WAIT_S: the snapshot then still waits up to this long past its duty period for a still moment
MESH_STILL_LOOK_S = 2.0
#: 2026-12-15 (X4q-4b): a mesh worker (ohs.server.mesh_worker) that has not answered this long (or 8 times its last
#: round trip, if longer: the grid grows, the computer may be loaded) is killed and the scan's snapshots are made in
#: place from then on (20000 blocks, far past the owner's scan, take 2.2 s in the worker). While the worker makes a
#: snapshot, no other is taken, in place neither: the next one is due once this one is shown
MESH_WORKER_TIMEOUT_S = 20.0
#: 2026-12-15 (X4q): the live laser lines are looked for on one processed frame in this many (was every frame, ~11 %
#: of the live rate with four lasers). The live points only feed the laser count and the preview overlay; Make mesh
#: finds them again from the recording, which keeps every frame
LIVE_LASER_EVERY = 3
MAX_TRIANGLES = 300_000
REWIND_BUDGET_S = 2.0
KEYFRAME_MM = 4.0
KEYFRAME_DEG = 2.0
KEYFRAME_S = 0.5
MAX_KEYFRAME_BYTES = 256 * 1024 * 1024
#: the live processing is switched off after this many frames in a row it could not use (the recording goes on) ...
MAX_CONSECUTIVE_ERRORS = 25
#: 2026-12-15 (second review, debt finding 14): ... and tries again this long after (s), twice as long after each new
#: switch-off, at most PREVIEW_RETRY_MAX_S; the first frame of a try that fails switches it off again. A cause that
#: went away (a short glitch) costs the scan one wait; one that stays costs one failed frame per wait, said once
PREVIEW_RETRY_S = 10.0
PREVIEW_RETRY_MAX_S = 120.0
#: 2026-12-15 (debt finding 12): a rewind already running when rewind()'s wait ends is waited for this much longer
REWIND_FINISH_S = 30.0
#: what a wait for a Future raises when it ends: on Python 3.10 concurrent.futures' TimeoutError is not the builtin one
WAIT_TIMEOUTS = (TimeoutError, FutureTimeoutError)
VIEW_HZ = 10.0
WEAK_FITNESS = 0.45
WEAK_RMSE_MM = 1.5
# what the surface can't pin down (MarkerlessTracker info["weak"]); "what happened: what to do"
SLIDE_HINT = "Flat surface: the scanner may slide. Keep an edge, a crease or a hole in view, or add AprilTags"
TURN_HINT = "Round or symmetric shape: the scanner may turn around it. Keep other shapes in view, or add AprilTags"
WEAK_HINT_WINDOW = 6  # the weak-direction hint shows when WEAK_HINT_MIN of the last WEAK_HINT_WINDOW
WEAK_HINT_MIN = 4  # frames have it, and goes when fewer do: it doesn't flicker as features come and go
#: said once (a notice) when a frame of the scan could not be written: the scan goes on
WRITE_FAILED_TEXT = ("Frames are not being saved: the disk may be full or unplugged. Check the disk. The scan goes on; "
                     "Stop keeps the frames saved so far.")

LOST_HINTS = {
    "no_depth": "No depth: hold the scanner 200-350 mm from the surface (dark or shiny parts need matte spray)",
    "bad_depth": "Depth too noisy: hold steadier, 200-350 mm from the surface",
    "model_not_visible": "Pointing away from the scanned area: go back to where you were",
    "diverged": "Tracking failed: go back slowly to the scanned area",
    "few_inliers": "Too little overlap: slow down and go back to the scanned area",
    "low_fitness": "Too little overlap: slow down and go back to the scanned area",
    "high_rmse": "Surfaces do not line up: go back slowly to the scanned area",
    "jump": "Moved too fast: go back slowly to the scanned area",
    # a re-lock the tracker could not stand behind (ohs.track.markerless, "A relocalisation it can stand behind")
    "relock_contradicts": "The scanner found a place that doesn't match what it has already seen: move back over a part "
                          "you scanned a moment ago.",
    "relock_unjudged": "The scanner can't check where it is: point it at a part you have already scanned.",
    "relock_unsure": "This view fits more than one place: move to a spot with an edge, a hole or a corner you scanned "
                     "before.",
    # ... and a view too weak to hold the position ("A view too weak to hold the position")
    "weak_view": "This view is too flat to follow: tilt the scanner so an edge or a corner is in view.",
    # a re-lock where the motion sensor says the scanner is not (ohs.track.accel_judge)
    "imu_disagrees": "The scanner found a place that doesn't fit how it moved: move back over a part you scanned "
                     "a moment ago.",
    "no_tags": "No AprilTags in view: point at the tagged area",
    "few_tags": "Too few AprilTags in view: keep at least 2-3 tags visible",
}


#: still tracking, on the pictures' own detail while the depth is too sparse (code "features", state "ok")
FEATURES_HINT = "Following the picture's detail: move slowly"


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def weak_kinds(info: dict) -> list[str]:
    """``"slide"`` / ``"turn"``: what the surface couldn't pin down in this frame (``info["weak"]``)."""
    return sorted({str(w.get("kind")) for w in info.get("weak") or () if isinstance(w, dict)})


def tracking_state(track: Any, mode: str) -> dict:
    """``{"state": "ok"|"weak"|"lost", "reason", "code", "fitness", "rmse_mm", "weak"}`` of a ``TrackResult``.

    ``weak`` lists what the surface couldn't pin down (``"slide"``, ``"turn"``). Sliding is a hint
    even with the gyro, which holds rotations only; turning only without it. Both use the code
    ``degenerate``.
    """
    info = getattr(track, "info", None) or {}
    fitness = _num(info.get("fitness"))
    rmse = _num(info.get("rmse_mm", info.get("rms_mm")))
    weak = weak_kinds(info)
    out: dict[str, Any] = {"state": "ok", "reason": None, "code": None, "fitness": fitness, "rmse_mm": rmse,
                           "weak": weak}
    if not getattr(track, "ok", False):
        code = str(info.get("reason", "lost"))
        out.update(state="lost", code=code,
                   reason=LOST_HINTS.get(code, "Tracking lost: go back slowly to the scanned area"))
        return out
    if info.get("source") == "features":  # placed by the pictures' detail (ohs.app.pipeline, "Feature odometry")
        out.update(code="features", reason=FEATURES_HINT)
        return out
    if mode == "markers":
        n = int(info.get("n_tags", 0) or 0)
        if info.get("method") == "pnp" or 0 < n < 3:
            out.update(state="weak", code="few_tags", reason="Few AprilTags in view: keep at least 3 tags visible")
        return out
    if fitness is not None and fitness < WEAK_FITNESS:
        out.update(state="weak", code="low_overlap", reason="Little overlap with the model: slow down, keep scanned areas in view")
    elif rmse is not None and rmse > WEAK_RMSE_MM:
        out.update(state="weak", code="high_rmse", reason="Surfaces match poorly: move slower")
    elif "slide" in weak:
        out.update(state="weak", code="degenerate", reason=SLIDE_HINT)
    elif "turn" in weak and not info.get("gyro_prior"):
        out.update(state="weak", code="degenerate", reason=TURN_HINT)
    elif not weak and info.get("degenerate") and not info.get("gyro_prior"):  # an engine without info["weak"]
        out.update(state="weak", code="degenerate",
                   reason="Few shape features here: the scanner may slide (add AprilTags or include more shape)")
    return out


class WeakHintFilter:
    """Majority vote over the last frames for the weak-direction hint (code ``degenerate``).

    It shows once ``need`` of the last ``window`` frames have it and goes when fewer do; lost
    frames and the other warnings pass through unchanged.
    """

    def __init__(self, window: int = WEAK_HINT_WINDOW, need: int = WEAK_HINT_MIN) -> None:
        self._recent: collections.deque[bool] = collections.deque(maxlen=window)
        self._need = need
        self._last: dict | None = None

    def apply(self, trk: dict) -> dict:
        hinted = trk.get("code") == "degenerate"
        if hinted:
            self._last = trk
        self._recent.append(hinted)
        on = sum(self._recent) >= self._need
        if hinted and not on:
            return {**trk, "state": "ok", "code": None, "reason": None}
        if not hinted and on and trk.get("state") == "ok" and self._last is not None:
            return {**trk, "state": "weak", "code": "degenerate", "reason": self._last["reason"],
                    "weak": self._last.get("weak", [])}
        return trk


@dataclass
class _Kept:
    """A fused frame, as far as rewind needs it."""

    t: float
    T: np.ndarray
    keys: np.ndarray
    depth: np.ndarray | None  # half live resolution, float16, keyframes only
    n_laser: int


def _idle_tracking(reason: str | None) -> dict:
    return {"state": "idle", "reason": reason, "code": None, "fitness": None, "rmse_mm": None}


class ScanSession:
    """One scan from start to stop; see the module docstring. Methods are thread-safe."""

    def __init__(self, *, calib: Any, mode: str, rec_dir: str | Path, project_id: str, scan_id: str, cfg: Any,
                 hub: Any, use_imu: bool, use_lasers: bool, source_name: str = "camera", scan_name: str = "",
                 meta: dict | None = None, emitters_on: Callable[[], None] | None = None,
                 emitters_off: Callable[[], None] | None = None, notify: Callable[[str, str], None] | None = None,
                 has_emitters: bool = False, guide: bool = False,
                 on_record_stopped: Callable[[str, str], None] | None = None) -> None:
        from ohs.app.live import LatestSlot, PipelineProcessor

        self.calib = calib
        self.mode = mode
        self.rec_dir = Path(rec_dir)
        self.scan_dir = self.rec_dir.parent
        self.project_id = project_id
        self.scan_id = scan_id
        self.scan_name = scan_name
        self.cfg = cfg
        self.hub = hub
        self.use_imu = bool(use_imu)
        # the notice "the cameras seem upside down" (ohs.server.upright.UprightVote, set by Studio; None: none)
        self.upright: Any = None
        self.use_lasers = bool(use_lasers)
        self.source_name = source_name
        self.meta = dict(meta or {})
        self._emitters_on = emitters_on or (lambda: None)
        self._emitters_off = emitters_off or (lambda: None)
        self._notify = notify or (lambda level, msg: None)
        # called once (scan id, the recorder's sentence) when the recorder stops at its budget; it must only post
        # the request (it runs in a device thread): the studio stops the scan in its own thread
        self._on_record_stopped = on_record_stopped
        self._record_stop_told = False
        # the recorder's sentence once it stopped at its budget; kept after stop() lets the recorder go, so the
        # status says it until the scan is idle (the studio's status_message)
        self.record_stopped: str | None = None
        self._write_fail_told = False  # the user was told that frames are not being written (once)
        self._has_emitters = bool(has_emitters)
        self.params = PipelineProcessor(calib, cfg, mode, use_imu=self.use_imu, use_lasers=self.use_lasers).params()
        self.depth_range = (float(cfg.live.depth_min_mm), float(cfg.live.depth_max_mm))

        self._lock = threading.RLock()
        self._state = "created"  # created -> starting -> scanning <-> paused -> stopping -> stopped
        self._stop_called = False
        self._summary: dict = {}
        self._slot = LatestSlot()
        self._cmds: queue.Queue = queue.Queue()
        self._stop_evt = threading.Event()
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._recorder: Any = None
        self._imu_lock = threading.Lock()
        self._imu_pending: list = []
        self._previews = PreviewPublisher(hub, self.depth_range)
        self._preview_worker: LatestWorker | None = None
        self._mesh_worker: LatestWorker | None = None
        # the worker process the mesh snapshots are made in ([live] mesh_worker; ohs.server.mesh_worker): started with
        # the recording, stopped with the scan; None: off, or not started
        self._use_mesh_process = bool(getattr(cfg.live, "mesh_worker", True))
        # [live] depth_ahead (X4q-5, off by default): the next frame is taken while a frame is processed and its depth
        # begun (FramePipeline.process(ahead=...)); _next_item holds it, (frame, t_recv, recorded), for the loop
        self._depth_ahead = bool(getattr(cfg.live, "depth_ahead", False))
        self._next_item: tuple | None = None
        self.ahead_discarded = 0  # frames taken ahead and then not processed (a command, the loop's end)
        self._mesh_copyable = False  # the pipeline's reconstruction can be copied for the worker (set by ohs-scan)
        # [live] picture_start (off by default): the pipeline's picture start runner, for its numbers (set by ohs-scan)
        self._picture_start: Any = None
        self._mesh_remote: Any = None
        self._remote_busy = False  # a copy is with the mesh thread / the worker: no second copy meanwhile
        self._mesh_force_next = False  # a forced snapshot (rewind) that the worker did not make: made at once in place
        self._model_counts = {"vertices": 0, "triangles": 0}  # of the last snapshot shown (set by either thread)
        # the control board's IMU link counts (DeviceManager.imu_link_counts) at the scan's start and end, set by
        # Studio around the scan (None: no board); their difference goes into meta.json (ohs.app.live.imu_link_delta)
        self.imu_link_start: dict | None = None
        self.imu_link_end: dict | None = None
        # recording bookkeeping
        self.n_recorded = 0
        self._t_first_rec: float | None = None
        self._t_last_rec: float | None = None
        self._t_last_frame: float | None = None
        self._last_rec_index: int | None = None  # the camera's index of the last recorded frame (None: not recording)
        self.camera_skipped = 0  # frames the camera skipped between two recorded frames
        # a live camera: the studio's meta has "replay_of" for a recording read from disk (replay, simulator)
        self._live_camera = "replay_of" not in self.meta and self.meta.get("device", "camera") == "camera"
        self._active_s = 0.0
        self._t_active: float | None = None
        self._cuts: list[tuple[float, float]] = []
        # live model bookkeeping (processing thread)
        self._ring: list[_Kept] = []
        self._kf_bytes = 0
        self._last_kf: tuple[float, np.ndarray] | None = None
        self._coverage = CoverageGrid()
        self._last_good: np.ndarray | None = None
        self._laser_total = 0
        self._mesh_dirty = False
        self._t_mesh = 0.0
        self._mesh_period = MESH_PERIOD_S
        self._mesh_seq = 0
        self._mesh_hold = 0  # tracked frames still to come before a snapshot (lost / just relocalised)
        self._mesh_ex = 0.0  # the last snapshot's extraction time (s)
        self._prev_step: tuple[float, np.ndarray] | None = None  # (t, T_wc) of the last processed frame if tracked
        self._motion: tuple[float, float] | None = None  # (mm/s, deg/s) of the tracker's last step; None: not known
        self._put_off_since: float | None = None  # when the snapshot due now was first put off for motion
        self.n_mesh = 0  # snapshots taken
        self.n_mesh_put_off = 0  # of those, put off for motion first
        self.mesh_put_off_max_s = 0.0  # the longest such wait
        self._laser_turn = 0  # processed frames since the lasers were last looked for
        self._laser_lines: Any = None  # the lines of the last frame the lasers were looked for in (overlay)
        self._laser_frame = 0  # its laser point count (shown until the next one)
        self.latest_mesh: bytes | None = None
        self._rebuild_cost_s: float | None = None
        self._last_left: tuple[np.ndarray, Any] | None = None
        self._weak_hint = WeakHintFilter()
        # hints while scanning (FEATURE_PLAN N3): an experiment that missed its stop rule, so an option
        # nothing turns on (ohs.server.scan_hints); off, it costs one test per frame
        self._guide = None
        if guide:
            from ohs.server.scan_hints import GuideHintFilter, ScanGuide

            self._guide = ScanGuide(self._coverage.cell_mm)
            self._guide_filter = GuideHintFilter()
            self._guide_ring: list | None = None  # the ring the guide has read (mesh thread)
            self._guide_done = 0
        self._t_view = 0.0
        # the gauge's number, with "too close" when the part is nearer than the live depth can measure
        # (ohs.server.near; processing thread only)
        self._distance = LiveDistance(*self.depth_range)
        try:  # where "Too close" starts: the scan's near end (the pipeline says it once made: _run, _after)
            self._distance.set_near_end(scan_near_end_mm(calib, cfg, mode))
        except Exception:  # noqa: BLE001 - a calibration without the rectified geometry: the live depth's own limit
            log.debug("the scan's near end could not be told before its pipeline", exc_info=True)
        self._errors = 0
        self._gpu_fallback: dict[str, str] | None = None  # stage -> reason, once a GPU stage failed in this scan
        self.disabled = False
        # the live processing switched off after MAX_CONSECUTIVE_ERRORS errors in a row: when it tries again
        # (monotonic; None: not switched off, or for good), how often it was switched off, why (live_stats)
        self._retry_at: float | None = None
        self._retrying = False  # tried again, no frame has worked yet: the first error switches it off again
        self._said_off = False  # the person was told it stopped (and not yet that it is back)
        self.n_switched_off = 0
        self._off_why: str | None = None
        self.n_processed = 0
        self.n_tracked = 0
        self.n_lost = 0
        self.proc_rate = RateMeter()
        self._stats: dict = {"tracking": _idle_tracking("Starting the live processing..."), "distance_mm": None,
                             "too_close_mm": self._distance.too_close_mm,
                             "laser_points": 0, "laser_points_frame": 0, "model": {"vertices": 0, "triangles": 0},
                             "latency_ms": None}

    # ------------------------------------------------------------------ status (any thread)
    @property
    def state(self) -> str:
        return self._state

    @property
    def active(self) -> bool:
        return self._state in ("starting", "scanning", "paused", "stopping")

    @property
    def recording(self) -> bool:
        return self._state in ("scanning", "paused")

    def elapsed_s(self) -> float:
        with self._lock:
            extra = 0.0 if self._t_active is None else time.monotonic() - self._t_active
            return self._active_s + extra

    def state_dict(self) -> dict:
        st = self._state
        public = {"starting": "scanning", "scanning": "scanning", "paused": "paused", "stopping": "stopping"}.get(st, "idle")
        return {"state": public, "project_id": self.project_id, "scan_id": self.scan_id, "mode": self.mode,
                "elapsed_s": round(self.elapsed_s(), 2), "frames": int(self.n_recorded), "name": self.scan_name}

    def live_stats(self) -> dict:
        s = dict(self._stats)
        s["fps_pipeline"] = round(self.proc_rate.value(), 2)
        s["dropped_frames"] = int(self._slot.dropped) + int(self.ahead_discarded)  # replaced in the slot, or taken ahead
        s["camera_skipped"] = int(self.camera_skipped)
        s["gpu_fallback"] = self._gpu_fallback
        s["model"] = dict(self._model_counts)  # the last snapshot shown (also while paused, and after a rewind)
        s.update(self._mesh_counts())
        s["live_processing"] = self._processing_state()
        s["mesh_worker"] = self._mesh_worker_state()
        s.update(self._picture_start_stats())
        return s

    def _processing_state(self) -> dict:
        """Whether the live processing runs: on / off, why it is off, how often it was switched off, when it tries
        again (s; None: not switched off, or for good)."""
        retry = self._retry_at
        off = bool(self.disabled)
        return {"state": "off" if off else "on", "why": self._off_why if off else None,
                "times_off": int(self.n_switched_off),
                "retry_in_s": None if not off or retry is None else round(max(0.0, retry - time.monotonic()), 1)}

    def _mesh_worker_state(self) -> dict:
        """The mesh worker process: on, starting or off, and why it is off (or why some copies were left out)."""
        w = self._mesh_remote
        if w is None:
            why = ("off in the settings" if not self._use_mesh_process else
                   "the live model cannot be copied" if self._mesh_copyable is False and self._thread is not None
                   else None)
            return {"state": "off", "why": why}
        if getattr(w, "failed", None):
            return {"state": "off", "why": w.failed}
        if not getattr(w, "ready", False):
            return {"state": "starting", "why": None}
        return {"state": "on", "why": getattr(w, "skipped", None)}

    def _mesh_counts(self) -> dict:
        """Live mesh snapshots taken, how many were put off for the scanner's motion first, the longest such wait (s)."""
        return {"mesh_snapshots": int(self.n_mesh), "mesh_put_off": int(self.n_mesh_put_off),
                "mesh_put_off_max_s": round(float(self.mesh_put_off_max_s), 3)}

    # ------------------------------------------------------------------ lifecycle (Studio, under its lock)
    def start(self, timeout: float = 120.0) -> None:
        """Create the pipeline (in its thread), switch the emitters on and open the recording.

        Frames are recorded from the moment the device feeds the session (``DeviceManager.attach``),
        which also hands over the recent IMU history through :meth:`seed_imu`.
        """
        with self._lock:
            if self._state != "created":
                raise RuntimeError("a session can only be started once")
            self._state = "starting"
        self._thread = threading.Thread(target=self._run, name="ohs-scan", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self._abort_start()
            raise ApiError(500, f"The live preview did not start within {timeout:.0f} s.",
                           "The computer may be busy: close other programs and try again.")
        if self._start_error is not None:
            err = self._start_error
            self._abort_start()
            log.warning("the live processing could not start: %s", err)
            raise ApiError(500, "The live preview could not start.",
                           "Check the calibration in Setup. You can still record and make the mesh afterwards.")
        try:
            self._start_recording()
        except BaseException:
            safe_call("cleaning up the failed scan start", self.stop)
            raise

    def _start_recording(self) -> None:
        from ohs.app.live import Recorder, recorder_budget

        self._preview_worker = LatestWorker("ohs-scan-preview", self._encode_preview)
        self._mesh_worker = LatestWorker("ohs-scan-mesh", self._encode_mesh)
        # starts in the background (~1.5 s); until it is ready snapshots are made in place. Not for a reconstruction
        # it could never copy (on a graphics card)
        if self._use_mesh_process and self._mesh_copyable:
            from ohs.server.mesh_worker import MeshWorker

            self._mesh_remote = safe_call("starting the live mesh worker", MeshWorker)
        safe_call("switching the emitters on", self._emitters_on)
        if self._has_emitters:
            time.sleep(0.08)  # let the exposure in flight finish before the first recorded frame
        try:
            rec = Recorder(self.rec_dir, calib=self.calib, source=self.source_name, meta=self.meta,
                           **recorder_budget(self.cfg))
        except Exception as e:
            safe_call("switching the emitters off", self._emitters_off)
            self._abort_start()
            log.warning("cannot create the recording folder %s: %s", self.rec_dir, e)
            raise ApiError(500, "The scan could not start: its recording folder could not be made.",
                           "Check the free disk space, then start the scan again.") from e
        with self._lock:
            self._recorder = rec
            self._state = "scanning"
            self._t_active = time.monotonic()
        self.hub.publish_binary("mesh", mesh_message(0, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4)),
                                                     np.zeros((0, 3))))
        log.info("scan %s/%s started (%s, %s)", self.project_id, self.scan_id, self.mode, self.rec_dir)

    def seed_imu(self, history: list) -> None:
        """IMU samples from just before the first frame (recorded, and given to the gyro prior)."""
        if not history:
            return
        with self._lock:
            if self._recorder is not None:
                self._recorder.put_imu(list(history))
        with self._imu_lock:
            self._imu_pending = list(history) + self._imu_pending

    def _abort_start(self) -> None:
        self._stop_evt.set()
        join_thread(self._thread, 15.0)
        self._close_mesh_remote()  # first: the mesh thread may be waiting for it
        for w in (self._preview_worker, self._mesh_worker):
            if w is not None:
                w.close()
        with self._lock:
            self._state = "stopped"

    def pause(self) -> None:
        with self._lock:
            if self._state == "paused":
                return
            if self._state != "scanning":
                raise ApiError(409, "No scan is running.", "Start a scan first.")
            self._state = "paused"
            if self._t_active is not None:
                self._active_s += time.monotonic() - self._t_active
                self._t_active = None
            self._put_event("session", "pause")
        safe_call("switching the emitters off", self._emitters_off)
        self._stats = {**self._stats, "tracking": _idle_tracking("Paused: press Resume to continue scanning")}
        log.info("scan %s paused", self.scan_id)

    def resume(self) -> None:
        with self._lock:
            if self._state == "scanning":
                return
            if self._state != "paused":
                raise ApiError(409, "No scan is paused.", "Start a scan first.")
        safe_call("switching the emitters on", self._emitters_on)
        with self._lock:
            self._state = "scanning"
            self._t_active = time.monotonic()
            self._put_event("session", "resume")
        log.info("scan %s resumed", self.scan_id)

    def rewind(self, seconds: float, timeout: float = 30.0) -> dict:
        """Drop the last ``seconds`` from the live model and record a cut (see the module docstring)."""
        s = float(seconds)
        if not (np.isfinite(s) and s > 0):
            raise ApiError(400, "Rewind needs a number of seconds above 0.", "Pick how far to rewind, for example 2 s.")
        with self._lock:
            if self._state not in ("scanning", "paused"):
                raise ApiError(409, "No scan is running.", "Start a scan first.")
        retry = self._retry_at
        if self.disabled and retry is not None and self._thread is not None and self._thread.is_alive():
            # switched off after repeated errors, for a while (it tries again on its own)
            wait = max(1, int(np.ceil(retry - time.monotonic())))
            raise ApiError(409, "The live preview is off for a moment after repeated errors, so there is nothing to "
                                f"rewind now. It tries again in {wait} s.", "Rewind once the live preview is back.")
        if self._thread is None or not self._thread.is_alive() or self.disabled:
            raise ApiError(409, "The live preview is not running, so there is nothing to rewind.",
                           "Stop the scan: the recording is complete, and its mesh can be made.")
        fut: Future = Future()
        self._cmds.put(("rewind", s, fut))
        if not self._thread.is_alive():  # it ended meanwhile (a Stop): its last look at the commands may be past
            self._fail_commands("the scan stopped")
        try:
            return fut.result(timeout=timeout)
        except WAIT_TIMEOUTS:
            pass
        # the answer must be true: a rewind not started yet is cancelled for certain (the processing thread skips a
        # cancelled command); one already running will happen, so it is waited for and its result given
        if fut.cancel():
            raise ApiError(503, "The rewind did not start in time, so nothing was rewound.",
                           "Try again in a moment.") from None
        try:
            return fut.result(timeout=REWIND_FINISH_S)
        except WAIT_TIMEOUTS:
            raise ApiError(503, f"The rewind is taking long. It goes on: the scan goes back {s:g} s when it ends.",
                           "Wait a moment before you scan on.") from None

    def mark_stopping(self) -> None:
        """Enter ``stopping`` (no more frames are recorded); :meth:`stop` does the rest."""
        with self._lock:
            if self._state in ("starting", "scanning", "paused", "created"):
                self._state = "stopping"
                if self._t_active is not None:
                    self._active_s += time.monotonic() - self._t_active
                    self._t_active = None

    def stop(self) -> dict:
        """Stop processing, close the recording, write the thumbnail; returns the recording summary."""
        self.mark_stopping()
        with self._lock:
            if self._stop_called:
                return dict(self._summary)
            self._stop_called = True
            rec, self._recorder = self._recorder, None
        safe_call("switching the emitters off", self._emitters_off)
        self._stop_evt.set()
        join_thread(self._thread, 20.0)
        self._close_mesh_remote()  # first: the mesh thread may be waiting for it (a busy worker is terminated)
        for w in (self._preview_worker, self._mesh_worker):
            if w is not None:
                w.close(timeout=5.0)
        # frames_not_written only when the recording's close counted them (absent: not known, ENGINE_PLAN SR7)
        summary: dict = {"n_frames": int(self.n_recorded), "duration_s": 0.0, "error": None,
                         "camera_skipped": int(self.camera_skipped)}
        if rec is not None:
            from ohs.app.live import imu_link_delta

            # the board's IMU samples lost during the scan (Studio reads its counts around it; None: no board)
            link = safe_call("counting the IMU samples lost", lambda: imu_link_delta(self.imu_link_start,
                                                                                   self.imu_link_end))
            s = safe_call("closing the recording", lambda: rec.close(
                mode=self.mode, live_stats={"processed": self.n_processed, "tracked": self.n_tracked,
                                            "lost": self.n_lost, "laser_points": self._laser_total,
                                            **self._mesh_counts(), **self._picture_start_stats()},
                cuts=[list(c) for c in self._cuts], active_s=round(self._active_s, 3), imu_link=link))
            if s:  # the frames that could not be written are not counted as recorded
                summary.update(n_frames=int(s.get("n_written", s["n_frames"])), duration_s=float(s["duration_s"]),
                               error=s["error"])
                if s.get("n_failed") is not None:
                    summary["frames_not_written"] = int(s["n_failed"])
        summary["elapsed_s"] = round(self._active_s, 3)
        summary["thumbnail"] = safe_call("writing the thumbnail", self._write_thumbnail)
        # release the rewind buffer and the last mesh (up to a few hundred MB on long scans)
        self._ring = []
        self._kf_bytes = 0
        self._coverage.clear()
        self.latest_mesh = None
        self._last_left = None
        with self._lock:
            self._state = "stopped"
            self._summary = summary
        log.info("scan %s stopped: %d frames, %.1f s", self.scan_id, summary["n_frames"], summary["duration_s"])
        return dict(summary)

    def _close_mesh_remote(self) -> None:
        """Stop the mesh worker process (stop, a failed start): asked to end, then terminated. Idempotent."""
        w, self._mesh_remote = self._mesh_remote, None
        if w is not None:
            safe_call("stopping the live mesh worker", w.close)

    def _write_thumbnail(self) -> str | None:
        last = self._last_left
        if last is None:
            return None
        img = left_view(*last)
        p = self.scan_dir / "thumbnail.jpg"
        p.write_bytes(encode_jpeg(img, 85))
        return str(p)

    def _put_event(self, kind: str, value: str) -> None:
        from ohs.types import Event

        t = self._t_last_frame
        if self._recorder is not None and t is not None:
            self._recorder.put_event(Event(float(t), kind, value))

    # ------------------------------------------------------------------ inputs (device threads)
    def on_frame(self, frame: Any, t_recv: float) -> None:
        tell = None
        write_failed = False
        with self._lock:
            self._t_last_frame = float(frame.t_host)
            recorded = self._state == "scanning" and self._recorder is not None
            if recorded and not self._recorder.put_frame(frame):  # not taken: the recorder stopped at its budget
                recorded = False
                why = getattr(self._recorder, "stopped", None)
                if why and self.record_stopped is None:
                    self.record_stopped = why
                if why and not self._record_stop_told:
                    self._record_stop_told = True
                    tell = why
            if recorded:
                self.n_recorded += 1
                if self._t_first_rec is None:
                    self._t_first_rec = float(frame.t_host)
                self._t_last_rec = float(frame.t_host)
                # frames the camera skipped (it keeps only the newest): between two recorded frames only, and only
                # from a live camera (a replay or the simulator gives the indices it was recorded with, gaps and all)
                idx = int(frame.index)
                if self._live_camera and self._last_rec_index is not None and idx > self._last_rec_index + 1:
                    self.camera_skipped += idx - self._last_rec_index - 1
                self._last_rec_index = idx
            else:
                self._last_rec_index = None
            if (self._recorder is not None and not self._write_fail_told
                    and getattr(self._recorder, "n_failed", 0)):  # a full or unplugged disk: say it once, go on
                self._write_fail_told = write_failed = True
        if write_failed:
            log.error("scan %s: frames of %s could not be written", self.scan_id, self.rec_dir)
            safe_call("telling that frames are not being saved", lambda: self._notify("error", WRITE_FAILED_TEXT))
        if tell is not None and self._on_record_stopped is not None:
            safe_call("asking to stop the scan", lambda: self._on_record_stopped(self.scan_id, tell))
        if self._state in ("starting", "scanning", "paused"):
            self._slot.put((frame, float(t_recv), recorded))

    def on_imu(self, samples: list) -> None:
        if not samples:
            return
        with self._lock:
            if self._recorder is not None and self._state in ("scanning", "paused"):
                self._recorder.put_imu(samples)
            vote = self.upright if self._state == "scanning" else None
        if vote is not None:  # reads the samples only; never at the cost of the scan
            safe_call("reading gravity for the upside-down notice", lambda: vote.add(samples))
        with self._imu_lock:
            self._imu_pending.extend(samples)
            if len(self._imu_pending) > 50000:
                del self._imu_pending[:-50000]

    def on_event(self, event: Any) -> None:
        with self._lock:
            if self._recorder is not None and self._state in ("scanning", "paused"):
                self._recorder.put_event(event)

    def _take_imu(self) -> list:
        with self._imu_lock:
            out, self._imu_pending = self._imu_pending, []
        return out

    # ------------------------------------------------------------------ processing thread
    def _run(self) -> None:
        from ohs.app.pipeline import FramePipeline

        try:
            pipe = FramePipeline(self.calib, self.params)
            tools = ViewTools.from_pipeline(pipe, self.depth_range)
        except BaseException as e:  # reported by start()
            log.exception("the live pipeline could not be created")
            self._start_error = e
            self._ready.set()
            return
        # the gauge only advises: never at the cost of the live view
        safe_call("setting the distance gauge's near end", lambda: self._distance.set_near_end(pipe.near_end_mm))
        self._mesh_copyable = copyable(getattr(pipe, "markerless", None))
        self._enable_picture_start(pipe)
        warm_up = getattr(pipe, "warm_up", None)
        if warm_up is not None:  # before the first picture is taken: it would wait about 1 s for the card's programs
            safe_call("making the graphics card ready", warm_up)
        self._ready.set()
        try:
            self._loop(pipe, tools)
        except Exception:  # keep the recording going; tell the user
            log.exception("live processing stopped")
            self._retry_at = None  # for good: the processing thread ends
            self._off_why = "the live processing stopped on an error"
            self.disabled = True
            self._stats = {**self._stats, "tracking": _idle_tracking(
                "The live preview stopped; the recording continues")}
            self._notify("error", "The live preview stopped. The recording continues: stop the scan, then make the "
                                  "mesh.")
        finally:
            self._fail_commands("the scan stopped")
            safe_call("closing the live pipeline", pipe.close)

    def _enable_picture_start(self, pipe: Any) -> None:
        """``[live] picture_start``: the pipeline's tracker starts from a pose found from the pictures
        (:mod:`ohs.track.picture_start`); its numbers go into the live stats and the recording. Never at the cost of the
        scan: a failure leaves it off."""
        if not bool(getattr(self.cfg.live, "picture_start", False)):
            return
        enable = getattr(pipe, "enable_picture_start", None)
        if enable is not None and safe_call("switching the picture start on", enable):
            self._picture_start = getattr(pipe, "picture_start", None)

    def _picture_start_stats(self) -> dict:
        """The picture start's block of the live stats (empty while it is off)."""
        ps = self._picture_start
        if ps is None:
            return {}
        st = safe_call("reading the picture start's numbers", ps.stats)
        return {"picture_start": st} if st is not None else {}

    def _loop(self, pipe: Any, tools: ViewTools) -> None:
        try:
            self._loop_frames(pipe, tools)
        finally:  # a frame taken ahead is not processed: its depth is dropped (pipe.close would, too)
            self._discard_next()
            self._drop_ahead(pipe)

    def _discard_next(self) -> None:
        """The frame taken ahead is not processed: counted with the slot's dropped frames (live_stats)."""
        if self._next_item is not None:
            self._next_item = None
            self.ahead_discarded += 1

    def _loop_frames(self, pipe: Any, tools: ViewTools) -> None:
        while not self._stop_evt.is_set():
            self._handle_commands(pipe)
            item, self._next_item = self._next_item, None  # the frame taken ahead comes first
            if item is None:
                item = self._slot.take(timeout=0.05)
            if item is None:
                try:
                    self._maybe_mesh(pipe)
                except Exception:
                    log.exception("live mesh snapshot failed")
                    self._mesh_dirty = False
                continue
            frame, t_recv, recorded = item
            imu = self._take_imu()
            if imu:
                pipe.add_imu(imu)
            if self.disabled and self._retry_at is not None and time.monotonic() >= self._retry_at:
                self._try_again(pipe)
            if not recorded or self._state != "scanning" or self.disabled:
                # not tracked (paused, ...): the next tracked frame's step would span this stretch
                self._prev_step = self._motion = None
                self._drop_ahead(pipe)  # before the preview: it uses the pipeline's depth estimator
                try:
                    self._view(tools, frame, t_recv)
                except Exception:
                    log.exception("live preview failed on frame %d", frame.index)
                continue
            try:
                lasers = self._lasers_due(pipe)
                kw = {} if lasers else {"lasers": False}
                if self._depth_ahead:
                    kw["ahead"] = self._take_ahead
                res = pipe.process(frame, **kw)
                self._after(pipe, res, t_recv, lasers=lasers)
                self._errors = 0
            except Exception as e:
                self._drop_ahead(pipe)  # the pipeline dropped it already; the frame taken goes on as any frame
                safe_call("counting the live processing's error", lambda e=e: self._frame_error(frame, e))
                continue
            if self._retrying:  # outside the frame's try: a notice that cannot be sent is no frame error
                safe_call("telling that the live preview is back", self._back_on)
            try:
                self._maybe_mesh(pipe)
            except Exception:
                log.exception("live mesh snapshot failed")
                self._mesh_dirty = False

    def _take_ahead(self) -> Any:
        """``FramePipeline.process``'s ``ahead`` ([live] depth_ahead): the newest frame, taken now (while the frame
        before is processed) and kept for the loop's next turn. Its frame is given only if it will be processed
        (recorded, scanning, on, no command waiting): its depth is then begun. Never waits."""
        if self._next_item is not None or self._stop_evt.is_set() or not self._cmds.empty():
            return None
        item = self._slot.take(timeout=0)
        if item is None:
            return None
        self._next_item = item
        frame, _, recorded = item
        return frame if recorded and self._state == "scanning" and not self.disabled else None

    def _drop_ahead(self, pipe: Any) -> None:
        """Drop the depth begun ahead, if any (the frame taken ahead goes on as any frame)."""
        drop = getattr(pipe, "drop_ahead", None)
        if drop is not None and getattr(pipe, "ahead_frame", None) is not None:
            safe_call("dropping the depth begun ahead", drop)

    def _lasers_due(self, pipe: Any) -> bool:
        """Whether this processed frame looks for the laser lines (``LIVE_LASER_EVERY``). Without lasers (off, or none
        calibrated) and with the feature odometry (it masks the lines out of the pictures) every frame is processed
        as before."""
        if (not self.use_lasers or not getattr(pipe, "lasers_enabled", False) or LIVE_LASER_EVERY <= 1
                or getattr(self.params, "feature_odometry", False)):
            return True
        due = self._laser_turn == 0
        self._laser_turn = (self._laser_turn + 1) % LIVE_LASER_EVERY
        return due

    def _frame_error(self, frame: Any, e: Exception) -> None:
        """A frame the live processing could not use (called by the scan loop through safe_call: nothing here may
        stop the loop). MAX_CONSECUTIVE_ERRORS in a row switch it off; while it tries again, the first error does."""
        self._errors += 1
        if self._retrying:
            log.warning("live processing failed again on frame %d after trying again: %s", frame.index, e)
            self._switch_off(e)
            return
        if self._errors == 1 and not self._said_off:
            log.exception("live processing failed on frame %d", frame.index)
            self._notify("warn", "The live preview could not use a frame. The recording continues.")
        if self._errors >= MAX_CONSECUTIVE_ERRORS and not self.disabled:
            self._switch_off(e)

    def _switch_off(self, e: Exception) -> None:
        """Switch the live processing off (the recording goes on) and set when it tries again."""
        after_retry = self._retrying
        self.disabled = True
        self._retrying = False
        self.n_switched_off += 1
        # the doubling is clamped (2**4 x 10 s already passes the 120 s ceiling): it can never overflow
        wait = min(PREVIEW_RETRY_S * 2 ** min(self.n_switched_off - 1, 8), PREVIEW_RETRY_MAX_S)
        self._retry_at = time.monotonic() + wait
        self._off_why = ("the first frame after trying again could not be used" if after_retry else
                         f"{self._errors} frames in a row could not be used") + f" ({type(e).__name__})"
        log.error("live processing switched off after %d errors in a row (%d. time), tries again in %.0f s: %s",
                  self._errors, self.n_switched_off, wait, e)
        self._stats = {**self._stats, "tracking": _idle_tracking(
            "The live preview stopped after repeated errors; the recording continues")}
        if not self._said_off:  # said once, until the person is told it is back
            self._said_off = True
            self._notify("error", f"The live preview stopped after {self._errors} frames in a row it could not "
                                  f"use. The recording continues, and the preview tries again in {wait:.0f} s.")

    def _try_again(self, pipe: Any = None) -> None:
        """The wait after a switch-off is over: the next frames are processed again. The hand may have moved
        meanwhile: the tracker is put into its lost state first (``FramePipeline.mark_lost``), so the first retried
        frame must re-lock under the re-lock rules instead of being tracked as the next frame (measured 2026-12-15,
        t4/m6_gap.txt: tracked as the next frame, a view like the predicted one was fused 144.5 mm off)."""
        if pipe is not None:  # nothing begun ahead from before the wait (mark_lost drops it too)
            self._drop_ahead(pipe)
        mark_lost = getattr(pipe, "mark_lost", None)
        if mark_lost is not None:  # a pipeline without it (a test double) is left as it is
            safe_call("putting the tracker into its lost state", lambda: mark_lost("live processing was off"))
        self._retry_at = None
        self._retrying = True
        self._errors = 0
        # as after a lost frame: no mesh snapshot from the first frames, and nothing from before the switch-off (the
        # hand moved meanwhile) taken for the motion or the last good pose
        self._mesh_hold = MESH_SETTLE_FRAMES
        self._prev_step = self._motion = None
        self._last_good = None
        self.disabled = False
        log.info("live processing tries again (switched off %d times so far)", self.n_switched_off)

    def _back_on(self) -> None:
        """A frame worked after trying again: the live processing is on (the usual rule holds again)."""
        self._retrying = False
        self._off_why = None
        log.info("live processing is back")
        if self._said_off:
            self._said_off = False
            self._notify("info", "The live preview is back.")

    def _view(self, tools: ViewTools, frame: Any, t_recv: float) -> None:
        """Preview / distance only (not recorded, paused, starting or processing disabled)."""
        now = time.monotonic()
        if now - self._t_view < 1.0 / VIEW_HZ:
            return
        self._t_view = now
        v = tools.view(frame)
        self._last_left = (v.left, v.lines)
        geom = getattr(tools, "geometry", lambda: None)()
        dist = self._distance(v.depth, v.left, getattr(v, "right", None), *(geom or (None, None)))
        self._stats = {**self._stats, "distance_mm": dist, "too_close_mm": self._distance.too_close_mm,
                       "latency_ms": round(1e3 * (time.perf_counter() - t_recv), 1)}
        if self._previews.due() and self._preview_worker is not None:
            self._preview_worker.submit((v.left, v.lines, v.depth))

    def _after(self, pipe: Any, res: Any, t_recv: float, lasers: bool = True) -> None:
        """``lasers``: the lasers were looked for in this frame; if not, the overlay and the per-frame laser count
        show the last frame's that was (the lasers move with the camera: their lines move in the picture only as the
        surface's distance changes), and the laser count adds nothing."""
        track = res.track
        ok = bool(track.ok)
        T = np.asarray(track.T_wc, dtype=np.float64)
        self.n_processed += 1
        self.proc_rate.tick()
        n_laser = int(sum(len(p) for p in (res.laser_points or {}).values())) if ok else 0
        if lasers:
            self._laser_lines = res.lines
            if ok:  # a lost frame counts none (shown as 0 on it): the frames after it show the last tracked count
                self._laser_frame = n_laser
        lines = self._laser_lines
        if ok:
            self._mesh_hold = max(0, self._mesh_hold - 1)
            self._track_motion(float(res.t), T)
            self.n_tracked += 1
            self._last_good = T.copy()
            # a frame placed by the pictures' detail alone (ohs.app.pipeline, "Feature odometry") keeps no depth and
            # no coverage: a rewind's rebuild must not fuse it, and its pose is not ICP's
            by_features = track.info.get("source") == "features"
            keys = (self._coverage.frame_keys(res.depth, pipe.K, T) if res.depth is not None and not by_features
                    else np.zeros(0, np.int64))
            self._coverage.add(keys)
            depth_small = None
            if res.depth is not None and not by_features and self._is_keyframe(res.t, T):
                depth_small = np.ascontiguousarray(res.depth[::2, ::2]).astype(np.float16)
                self._kf_bytes += depth_small.nbytes
                self._last_kf = (float(res.t), T.copy())
            self._ring.append(_Kept(float(res.t), T.copy(), keys, depth_small, n_laser))
            self._laser_total += n_laser
            self._mesh_dirty = True
            self._thin_keyframes()
            tim = res.timings_ms
            cost = 1e-3 * (float(tim.get("integrate", 0.0)) + float(tim.get("track_integrate", 0.0))) + 0.0015
            if self._rebuild_cost_s is None:
                self._rebuild_cost_s = max(cost, 0.002)
        else:
            self.n_lost += 1
            self._mesh_hold = MESH_SETTLE_FRAMES
            self._prev_step = self._motion = None  # the next tracked frame's step is no motion of the hand
        trk = self._weak_hint.apply(tracking_state(track, self.mode))
        latency = round(1e3 * (time.perf_counter() - t_recv), 1)
        end = getattr(pipe, "near_end_mm", None)  # the near search's matcher may have failed since: then 150 again
        if isinstance(end, (int, float)):
            self._distance.set_near_end(float(end))
        stats = {
            "tracking": trk,
            "distance_mm": self._distance(res.depth, getattr(res, "left_r", None), getattr(res, "right_r", None),
                                          getattr(pipe, "K", None), getattr(pipe, "baseline", None)),
            "too_close_mm": self._distance.too_close_mm,
            "laser_points": int(self._laser_total),
            "laser_points_frame": n_laser if lasers or not ok else self._laser_frame,
            "model": dict(self._model_counts),  # the last snapshot shown (set where it was made: here or the mesh thread)
            "latency_ms": latency,
            "process_ms": round(float(res.timings_ms.get("total", 0.0)), 1),
        }
        if self._guide is not None:  # one hint at a time: none while the tracking shows one
            stats["guide"] = self._guide_filter.apply(self._guide.hint(T) if ok else None, trk)
        self._stats = stats
        self.hub.publish_json(pose_message(T, ok))
        if not ok and self._last_good is not None:
            self.hub.publish_json(ghost_message(self._last_good))
        self._last_left = (res.left_r, lines)
        if pipe.gpu_fallbacks and self._gpu_fallback is None:  # read here: the pipeline belongs to this thread
            self._gpu_fallback = dict(pipe.gpu_fallbacks)
            self._notify("warn", "The graphics card stopped working for this scan (%s): it continues on the "
                                 "processor, slower." % ", ".join(self._gpu_fallback))
        elif self._gpu_fallback is not None and len(pipe.gpu_fallbacks) > len(self._gpu_fallback):
            self._gpu_fallback = dict(pipe.gpu_fallbacks)  # a second stage failed later: shown, not announced again
        if self._previews.due() and self._preview_worker is not None:
            self._preview_worker.submit((res.left_r, lines, res.depth))

    def _track_motion(self, t: float, T: np.ndarray) -> None:
        """The hand's speed (mm/s) and turning rate (deg/s) from the tracker's step between this tracked frame and the
        processed frame before it, if that one was tracked too (its camera times; the poses are already there)."""
        prev = self._prev_step
        if prev is not None and t > prev[0]:
            from ohs.geometry import invert_se3, rotation_angle_deg

            D = invert_se3(prev[1]) @ T
            dt = t - prev[0]
            self._motion = (float(np.linalg.norm(D[:3, 3])) / dt, float(rotation_angle_deg(D[:3, :3])) / dt)
        elif prev is not None:  # the same or an earlier time: no step to go by, and the old rate is no longer known
            self._motion = None
        self._prev_step = (t, T.copy())

    def _still_for_mesh(self) -> bool:
        """The motion expected during one snapshot (the last step's rates x the last snapshot's time) is small."""
        if self._motion is None:
            return False
        mm_s, deg_s = self._motion
        return mm_s * self._mesh_ex <= MESH_STILL_MM and deg_s * self._mesh_ex <= MESH_STILL_DEG

    def _is_keyframe(self, t: float, T: np.ndarray) -> bool:
        if self._last_kf is None:
            return True
        from ohs.geometry import invert_se3, rotation_angle_deg

        t_kf, T_kf = self._last_kf
        D = invert_se3(T_kf) @ T
        return (t - t_kf >= KEYFRAME_S or float(np.linalg.norm(D[:3, 3])) >= KEYFRAME_MM
                or rotation_angle_deg(D[:3, :3]) >= KEYFRAME_DEG)

    def _thin_keyframes(self) -> None:
        if self._kf_bytes <= MAX_KEYFRAME_BYTES:
            return
        kfs = [e for e in self._ring if e.depth is not None]
        for e in kfs[: len(kfs) // 2][1::2]:
            self._kf_bytes -= e.depth.nbytes
            e.depth = None
        log.info("rewind buffer: thinned the older keyframes (%d MB kept)", self._kf_bytes >> 20)

    # ------------------------------------------------------------------ previews / mesh
    def _encode_preview(self, item: tuple) -> None:
        left, lines, depth = item
        self._previews.publish(left, lines, depth)

    def _maybe_mesh(self, pipe: Any, force: bool = False) -> None:
        now = time.monotonic()
        if self._mesh_force_next:  # a rewind's snapshot that the worker did not make: now, in place
            self._mesh_force_next = False
            force = True
        if not force:
            if now - self._t_mesh < self._mesh_period:
                return
            # mesh_put_off counts only waiting for the hand to be still: nothing waits while the model is unchanged,
            # no one wants meshes, or the tracker is lost / just relocalised
            if not self._mesh_dirty or not self.hub.wants("mesh"):
                self._put_off_since = None
                return
            if self._mesh_hold > 0:  # lost, or just relocalised: the next frame must not wait for a snapshot
                self._put_off_since = None
                return
            if self._remote_busy:  # the worker still makes the last one: no second copy (it would wait anyway)
                return
            # the extraction holds Python's lock (every thread stops): only while the scanner is nearly still,
            # or once the last snapshot is old (MESH_MAX_WAIT_S, and never before a still moment was looked for)
            latest = max(MESH_MAX_WAIT_S, self._mesh_period + MESH_STILL_LOOK_S)
            if now - self._t_mesh < latest and not self._still_for_mesh():
                if self._put_off_since is None:
                    self._put_off_since = now
                return
        else:
            self._put_off_since = None  # a forced snapshot (rewind) is no wait for the hand
        if self._mesh_worker is None:
            return
        t0 = time.perf_counter()
        remote = self._mesh_remote
        copy = None
        if remote is not None and remote.ready:
            # X4q-4b: only the grid's blocks are copied here (a few ms of Python's lock); the worker process extracts
            copy = remote.copy(getattr(pipe, "markerless", None))
        if copy is not None:
            V = F = N = None
        else:  # in place (no worker, not ready yet, failed, or a model it cannot or should not copy)
            remote = None
            V, F, N = pipe.mesh(ordered=False)  # only drawn: Open3D's own order, without the sort's cost
        snap = self._coverage.snapshot()  # also holds Python's lock (a sort of the coverage cells): counted
        # what this snapshot cost the processing thread (the copy or the extraction, and the coverage): the duty limit
        # and the still-moment rule go by it
        ex = time.perf_counter() - t0
        if self._put_off_since is not None:
            self.n_mesh_put_off += 1
            self.mesh_put_off_max_s = max(self.mesh_put_off_max_s, now - self._put_off_since)
            self._put_off_since = None
        self.n_mesh += 1
        self._mesh_ex = ex
        self._t_mesh = now
        self._mesh_dirty = False
        self._mesh_period = max(MESH_PERIOD_S, ex / MESH_DUTY)
        self._mesh_seq += 1
        if copy is None:
            self._model_counts = {"vertices": int(len(V)), "triangles": int(len(F))}
        # the guide reads the kept frames on the mesh thread: the ring list as it is (appended to,
        # replaced by a rewind) and how many of its frames this snapshot has
        job = None if self._guide is None else (self._ring, len(self._ring), self._last_good)
        remote_job = None
        if copy is not None:
            self._remote_busy = True
            # the copy in a holder the mesh thread empties: freed when the worker has answered, not kept while the
            # mesh is thinned and sent (nor by the mesh thread's last item when the next copy is made)
            remote_job = (remote, [copy])
            del copy
        self._mesh_worker.submit((self._mesh_seq, V, F, N, snap, job, remote_job, force))

    def _encode_mesh(self, item: tuple) -> None:
        # the mesh thread handles one item at a time, the newest: snapshots are shown in the order they were taken
        seq, V, F, N, snap, job, remote_job, forced = item
        if remote_job is not None:  # made in the worker process (X4q-4b)
            remote, holder = remote_job
            try:
                copy = holder.pop()
                mesh = remote.extract(copy, MESH_WORKER_TIMEOUT_S)
                del copy
            finally:
                self._remote_busy = False
            if mesh is None:
                # not made (the worker failed, or the scan stops): the processing thread makes the next one in place,
                # at once after a rewind (the client must not keep the mesh from before it)
                if remote.failed:
                    self._t_mesh = 0.0
                if forced:
                    self._mesh_force_next = True
                self._mesh_dirty = True
                return
            V, F, N = mesh
            self._model_counts = {"vertices": int(len(V)), "triangles": int(len(F))}
        else:
            self._remote_busy = False
        n_raw = int(len(F))
        V2, F2, N2, _ = decimate(V, F, N, None, MAX_TRIANGLES)
        if N2 is None or len(N2) != len(V2):
            N2 = np.zeros_like(np.asarray(V2, dtype=np.float64))
        counts = dilate_on_mesh(CoverageGrid.lookup(V2, snap, self._coverage.cell_mm), F2)
        colors = quality_colors(counts)
        if job is not None and self._guide is not None:
            colors = self._guide_snapshot(V2, N2, colors, *job)
        data = mesh_message(seq, V2, N2, colors, F2, decimated=bool(len(F2) < n_raw))
        self.latest_mesh = data
        self.hub.publish_binary("mesh", data)

    def _guide_snapshot(self, V: np.ndarray, N: np.ndarray, colors: np.ndarray, ring: list, n: int,
                        T_now: np.ndarray | None) -> np.ndarray:
        """The guide's update for one mesh snapshot (mesh thread): the frames the ring gained since
        the last one (all of them after a rewind, which replaces the ring), the target, its light."""
        from ohs.server.scan_hints import frames_of, lit_colors

        rebuild = ring is not self._guide_ring
        start = 0 if rebuild else min(self._guide_done, n)
        self._guide.update(V, N, frames_of(ring[start:n]), T_now, rebuild=rebuild)
        self._guide_ring, self._guide_done = ring, n
        return lit_colors(colors, self._guide.lit(V))

    # ------------------------------------------------------------------ commands (processing thread)
    def _handle_commands(self, pipe: Any) -> None:
        while True:
            try:
                kind, arg, fut = self._cmds.get_nowait()
            except queue.Empty:
                return
            # the frame taken ahead is before the rewind's cut end: it is not processed, and its depth is dropped
            self._discard_next()
            self._drop_ahead(pipe)
            if fut.set_running_or_notify_cancel():
                try:
                    if kind == "rewind":
                        fut.set_result(self._do_rewind(pipe, float(arg)))
                    else:  # pragma: no cover - no other commands
                        raise ValueError(kind)
                except BaseException as e:
                    log.exception("%s failed", kind)
                    fut.set_exception(e if isinstance(e, ApiError) else ApiError(
                        500, "The rewind failed.", "The recording is not affected. Go on scanning, or try again."))

    def _fail_commands(self, why: str) -> None:
        while True:
            try:
                _, _, fut = self._cmds.get_nowait()
            except queue.Empty:
                return
            if fut.set_running_or_notify_cancel():
                fut.set_exception(ApiError(409, f"Cannot rewind: {why}.", "Start a new scan."))

    def _do_rewind(self, pipe: Any, seconds: float) -> dict:
        from ohs.types import Event

        t_start = time.perf_counter()
        with self._lock:
            t1 = self._t_last_rec
        if t1 is None:
            return {"t0": None, "t1": None, "seconds": seconds, "dropped_frames": 0, "kept_frames": len(self._ring),
                    "rebuilt_keyframes": 0, "rebuild_s": 0.0}
        t0 = t1 - seconds
        prev_tracking = self._stats.get("tracking")
        self._stats = {**self._stats, "tracking": _idle_tracking("Rewinding: rebuilding the live model...")}
        keep = [e for e in self._ring if e.t < t0]
        drop = [e for e in self._ring if e.t >= t0]
        for e in drop:
            self._coverage.remove(e.keys)
            self._laser_total -= e.n_laser
            if e.depth is not None:
                self._kf_bytes -= e.depth.nbytes
        self._ring = keep
        if hasattr(pipe, "forget_near"):  # the near switch's memory (ohs.app.pipeline "Near depth"): as at a cut
            pipe.forget_near()
        n_rebuilt = self._rebuild(pipe, keep)
        kfs = [e for e in keep if e.depth is not None]
        self._last_kf = (kfs[-1].t, kfs[-1].T.copy()) if kfs else None
        self._last_good = keep[-1].T.copy() if keep else None
        self._prev_step = self._motion = None  # the tracker restarts from the last kept pose: no step to go by
        with self._lock:
            if self._recorder is not None:
                self._recorder.put_event(Event(float(t1), "cut", f"{t0:.6f},{t1:.6f}"))
            self._cuts.append((float(t0), float(t1)))
        self._mesh_dirty = True
        safe_call("the mesh snapshot after the rewind", lambda: self._maybe_mesh(pipe, force=True))
        if self._last_good is not None:
            self.hub.publish_json(ghost_message(self._last_good))
        dt = time.perf_counter() - t_start
        self._stats = {**self._stats, "laser_points": int(self._laser_total),
                       "tracking": prev_tracking if self._last_good is None else
                       {**_idle_tracking("Rewound: go back to the dashed scanner to go on"), "state": "lost",
                        "code": "rewound"}}
        out = {"t0": t0, "t1": t1, "seconds": seconds, "dropped_frames": len(drop), "kept_frames": len(keep),
               "rebuilt_keyframes": n_rebuilt, "rebuild_s": round(dt, 3)}
        log.info("rewind %.1f s: dropped %d frames, rebuilt from %d keyframes in %.2f s", seconds, len(drop), n_rebuilt, dt)
        return out

    def _rebuild(self, pipe: Any, keep: list[_Kept]) -> int:
        """Reset the TSDFs and re-integrate (a budgeted subset of) the kept keyframes."""
        import cv2

        from ohs.app.pipeline import tracking_depth, with_raw_depth

        rec_t = getattr(pipe, "markerless", None)
        trk = pipe.tracker if getattr(pipe, "dual_model", False) else None
        if rec_t is None:
            return 0
        if hasattr(pipe, "reset_features"):  # the feature odometry follows the dropped stretch: starts afresh
            pipe.reset_features()
        rec_t.reset()
        detail = bool(getattr(trk, "detail_mode", False))
        if trk is not None:
            trk.reset()
            if detail:  # the scan has a detailed part: keep tracking it with the raw depth too
                trk.detail_mode, trk.detail_frame = True, None
        kfs = [e for e in keep if e.depth is not None]
        if not kfs:
            return 0
        cost = self._rebuild_cost_s or 0.012
        m = max(10, int(REWIND_BUDGET_S / max(cost, 1e-4)))
        if len(kfs) > m:
            n_recent = max(1, m // 4)
            recent, older = kfs[-n_recent:], kfs[:-n_recent]
            idx = np.unique(np.linspace(0, len(older) - 1, m - n_recent).round().astype(np.int64))
            sel = [older[i] for i in idx] + recent
        else:
            sel = kfs
        w, h = pipe.image_size
        sigma = 0.5 * float(getattr(pipe, "track_filter_px", 0.0))
        t0 = time.perf_counter()
        for e in sel:
            d = e.depth.astype(np.float32)
            rec_t.integrate(cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST), None, e.T)
            if trk is not None:
                td = tracking_depth(d, sigma) if sigma > 0 else d
                if detail:
                    td = with_raw_depth(td, d)
                trk.integrate(cv2.resize(td, (w, h), interpolation=cv2.INTER_NEAREST), None, e.T)
        per = (time.perf_counter() - t0) / len(sel)
        self._rebuild_cost_s = per if self._rebuild_cost_s is None else 0.5 * (self._rebuild_cost_s + per)
        factor = min(8.0, len(keep) / float(len(sel)))
        if factor > 1.05:
            for tr in (rec_t, trk):
                if tr is not None:
                    _scale_weights(tr, factor)
        return len(sel)


def _scale_weights(tracker: Any, factor: float) -> None:
    """Multiply the TSDF weights of a ``MarkerlessTracker`` in place: the Open3D model or the GPU
    volume (whose ray cast needs a minimum weight, so a subsampled rebuild must restore them)."""
    try:
        scale = getattr(tracker, "scale_weights", None)
        if scale is not None:
            scale(float(factor))
            return
        attr = tracker.voxel_grid.attribute("weight")  # an older tracker without scale_weights()
        if "CPU" not in str(attr.device).upper():
            return
        arr = attr.numpy()
        arr *= np.float32(factor)
    except Exception as e:  # the rebuilt part of the model stays lighter than before the rewind
        log.warning("could not scale the TSDF weights: %s", e)
