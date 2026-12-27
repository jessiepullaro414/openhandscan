"""Offline processing of a recording into the final mesh (``ohs process <recording>``).

:func:`process_recording` runs :class:`ohs.app.pipeline.FramePipeline` (default: markerless, full
resolution, 1 mm voxels) over the raw frames of a recording folder and writes into ``out_dir``:

* ``mesh.ply`` (and ``mesh.stl`` / ``mesh.obj`` per ``ProcessParams.export``): marching cubes
  of the TSDF (or screened Poisson with ``poisson=True``), small disconnected pieces removed
  (under ``clean_min_component`` of the faces and under ``ohs.track.export.KEEP_AREA_MM2`` in area;
  ``report["mesh"]["cleaning"]`` says what went, and a warning names a removed piece of some size), world frame, mm;
* ``laser_points.ply``: the laser cloud, voxel-averaged at ``laser_voxel_mm`` (0.2 mm); beside it
  ``laser_lines.npz``, the same points raw with the laser frame each came from and that frame's time
  (``ohs.track.fusion.save_laser_lines``; "Refine with lasers" checks its correction with them, one block of time
  against another);
* ``trajectory.csv``: ``index,t,ok,T00..T33`` (``T_wc`` row-major) per processed frame;
* ``features_frames.csv`` (only when the feature odometry placed frames, ohs.app.pipeline "Feature odometry"):
  ``index,t,features_quality`` of each such frame: its pose in ``trajectory.csv`` is not ICP's and its depth must be
  fused by no later stage (its laser points are in the cloud, under the report's warning);
* ``marker_map.json`` (marker mode): the refined tag map (world corners, mm);
* ``report.json``: frame counts, tracked fraction, failure reasons, per-stage timings, mesh /
  laser statistics, effective parameters, the calibration's health and, when the recording has
  ``ground_truth/poses.csv`` (simulated data), the trajectory error against it.

The calibration defaults to the recording's ``calibration.json``. IMU samples are fed to the
pipeline incrementally (up to 0.25 s ahead of each frame), so recordings longer than the gyro
buffer work. **Cuts:** frames whose ``t_host`` lies inside any ``events.csv`` row with
``kind == "cut"`` and ``value == "t0,t1"`` (inclusive; written by the app's live rewind) are
skipped; ``report["frames"]["cut"]`` counts them and ``report["cuts"]`` lists the intervals.
Malformed cut values are ignored with a warning.

**Frame selection.** The candidates are the frames ``range(start, stop, step)`` outside the cuts.
``step`` is ``frame_step``, or with ``max_frame_rate > 0`` (the app's Standard quality: 30) at least
``round(recorded rate / max_frame_rate)`` (:func:`effective_frame_step`; the recorded rate is 1 / the
median time between the frames): every 2nd frame of a 60 fps recording, every frame of a 30 fps
one. ``report["frames"]`` has the effective ``step``, ``recorded_fps`` and ``max_frame_rate``. With
``poses`` the limit is not applied (the frames that have a pose are fused). By default every
candidate is processed. With ``frame_motion_deg > 0`` (maintenance plan
F2 step 2) frames are picked by the gyro (:func:`pick_frames_by_motion`): the first candidate,
the first one after each cut, and then the next candidate at which the gyro's rotation since the
last processed frame reaches ``frame_motion_deg`` or the gap reaches ``frame_max_gap`` recorded
frames, whichever comes first (``frame_step`` stays the smallest gap). Where the IMU samples do
not cover a stretch the candidates there are all processed. Without IMU samples, without an IMU
calibration or with ``use_imu=False`` it falls back to every candidate, with a warning, and
``report["frames"]["selection"]`` says so. A gyro sees rotation only: a hand that slides without
turning is caught by the cap alone. With ``poses`` no new pick is made: the frames that have a pose
are fused (the second pass then fuses exactly the frames of a motion-picked or rate-limited first
pass, as long as ``frame_step``, ``start`` and ``stop`` are the same).
``report["frames"]["selection"]``: ``{"by": "step"}``, or with motion picking the threshold, the
cap, how many frames were picked by rotation / by the cap / first (start and after cuts) /
without gyro, the mean gap and a histogram of the gaps (recorded frames; not across cuts).

Marker mode calls ``MarkerTracker.refine_map()`` after the last frame and saves the
refined map; the fused model and laser cloud use the poses tracked online (refinement mostly
improves the map itself; see VALIDATION.md).

**Calibration health** (FEATURE_PLAN H1, ``ProcessParams.health``, on by default):
**The scan mends its calibration** (``self_calibrate``, off by default here; Make mesh's setting ``[process]
self_calibrate``): before the tracked pass the recording's laser lines say how far the calibration is off and correct
it (:mod:`ohs.calib.selfcal`); the stored file stays. ``report["self_calibration"]`` says what was done, and when the
correction is used it holds the whole mended ``calibration``: whatever works at this pass's poses must use that one
(:func:`ohs.calib.selfcal.scan_calibration`), so a pass at given poses takes the block (``self_calibration``) and writes
it on. ``report["calibration"]`` stays ``"recording"``. ``report["health"]`` is about the stored calibration (its
``id``): its row error is measured with that one, so a calibration that is off still says so; its laser parts are those of
the pass, so with the mended one, and do not judge the stored lasers (:func:`ohs.calib.health.lines_of_report`).

``report["health"]`` is what the scan saw of its calibration (:mod:`ohs.calib.scan_health`): the
calibration's id and time, the temperatures, the row error on every ``row_error_every``-th processed
frame, the laser lines against the stereo depth (before the depth check drops any) and against the
mesh, the tracker's residual and its rotation against the gyro's (also ``jump_deg`` in each
``per_frame`` row). It only measures: the mesh, the poses and the laser points are the same without
it. Should it fail, the scan is still written and the block is ``{"version", "error"}``.
``report["health_status"]`` (H3) is what that block alone says: Valid, Check recommended or
Recalibration required, the part and why (:func:`ohs.calib.health.scan_status`). It warns only. A scan that corrected its
calibration says so in it, and a left/right height mismatch under 0.6 px that it corrected is "Check recommended" at
most (:data:`ohs.calib.health.MENDED_ROWS_PX`).

Ground-truth trajectory errors are computed after aligning the estimated world frame with the
ground truth at the first tracked frame: ``A = T_gt[f] @ inv(T_est[f])`` and per frame
``pose_error(inv(A) @ T_gt[i], T_est[i])``. In markerless mode ``T_est[f] = I``, so this is
``inv(T_gt0) @ T_gt_i`` versus ``T_est_i``.

**The path's check for a slide** (ENGINE_PLAN X0a, :mod:`ohs.track.path_check`): a tracked scan's camera
path is checked for a jump no hand makes (a frame more than 4 mm off a quadratic over 0.8 s of its
neighbours). ``report["path_check"]`` has the numbers (``jump_mm``, near ``frame``) and ``state`` "ok",
"warn" or None (too short to judge); with "warn", its sentence is also in ``report["warnings"]`` (a list of
sentences for the user, empty when there is nothing to say) and in the log. It reads the tracked path only
and changes nothing: the mesh, the poses and the laser points are the same without it; it warns, it never
stops the scan. With known poses there is no check (``path_check`` None).

**Frames in turn** (ENGINE_PLAN "Frames in turn without a wire"). A recording may say what light each frame holds
(:meth:`ohs.io.recording.RecordingReader.kinds`). When any frame holds something else than both lights:

* the frames that hold the dots (``dots``, ``both``) are the pass's frames: the frame step, the rate cap (it counts
  the dot frames: a 60-a-second recording in turn has 30 dot frames a second, which Standard's 30 keeps whole), the
  pick by motion, the cuts and the given poses apply to them; ``report["frames"]`` (``processed``, ``step``,
  ``recorded_fps``, ``cut``), ``per_frame`` and ``trajectory.csv`` are theirs alone. In a ``dots`` frame no laser line
  is looked for (it has none, and could only find false ones); a ``both`` frame gives its laser points as always;
* each ``lasers`` frame (with the same step, outside the cuts) has its lines found as in a frame of both
  (:meth:`ohs.app.pipeline.FramePipeline.laser_frame`), without the depth check (it has no depth of its own; what it
  gets instead is :mod:`ohs.app.in_turn`, "The depth check": counted, not applied unless
  ``laser_frame_depth_check``). When the pass is done it is placed between the dot frames' final poses beside it in
  time (:mod:`ohs.track.pose_between`: a cubic through four where they follow one another evenly, else straight
  between two) and its points go into the same laser cloud. It is left out, and counted with the reason, when there
  is no dot frame on one side ("at_the_ends"), one of the two is not tracked ("untracked"), a cut lies between them or
  over it ("cut"), or they are more than ``GAP_FACTOR`` (2.5) times the usual gap apart ("gap"; the usual gap is the
  recorded dot frames' median interval times the step, or, when frames are picked by motion, ``frame_max_gap`` times
  the median interval of all recorded frames (the pick's cap counts those) if that is longer (the floor at the step
  rule's gap is ours, beyond review 1 F4: the picked frames are never closer than the dot frames themselves);
  at given poses the step and the pick are the first pass's, and the laser frames are every step-th as there), or
  its time equals a dot frame's ("same_time", a recording fault);
* ``mixed`` and ``dark`` frames are left out of everything and counted.

``laser_trajectory.csv`` (the rows of ``trajectory.csv``) holds the placed poses of the laser frames used, and
``report["frames_in_turn"]`` the count of each kind in the recording, the dot frames, the mixed and dark frames left
out, the laser frames used and left out (and why), how they were placed, their laser points and what the depth check
would drop, their timings and, with a ground truth, the placed poses' errors. A recording without kinds, or whose
every frame holds both, is processed exactly as before (``tests/test_app_process_unchanged.py``).

**Known poses** (``poses={frame index: T_wc}``, the processing studio's straighten and fuse
stages): no tracking at all. Only the frames that have a pose (and pass the frame selection and
the cuts) are processed, each fused at its pose with :meth:`FramePipeline.process` ``(pose=T)``;
the pipeline runs with a single model and no gyro (nothing is tracked), and the marker map is
not refined. ``trajectory.csv`` then holds the given poses, the report says
``"poses": "given"``, and the ground-truth errors (simulated data) measure those poses.

**Positioning on targets** (``PipelineParams(mode="dots")``, ENGINE_PLAN X23; off: the default mode is
"markerless"). For a recording whose frames come in turn, with round reflective targets lit in its laser frames
(:mod:`ohs.app.dot_pass`): before the pass, the selected laser frames are positioned on the targets
(``ProcessParams.dot_params`` / ``dot_detector``: the tracker's and the detector's settings) and solved jointly; the
selected dot frames are placed between the positioned laser frames; the pass then fuses the dot frames at those poses
as at given poses (a pipeline that tracks nothing) and each positioned laser frame's points at its own pose. Frames
that cannot be positioned or placed are left out, counted with their reasons in ``report["dot_targets"]`` (and the
laser frames' in ``report["frames_in_turn"]``), and a scan that loses dot frames that way says so in
``report["warnings"]``; ``dot_targets.json`` holds the solved target map, ``report["poses"]`` is ``"dot_targets"``,
the path's check runs on the placed path. A recording without frames in turn is refused (``ValueError``) before
anything is written; a scan with no laser frame, or where no dot frame can be placed (no targets read), is refused
after the laser frames are read, and its result folder is removed when this call made it and it is still empty. With
``poses`` given the mode fuses them as any mode does.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from ohs.app import dot_pass
from ohs.app.in_turn import DOT_KINDS, GAP_FACTOR, LaserFrames
from ohs.app.pipeline import FrameResult, FramePipeline, PipelineParams, _frame_digest, digest_once
from ohs.calib.scan_health import HEALTH_VERSION, ScanHealth
from ohs.geometry import integrate_gyro, invert_se3, pose_error
from ohs.io.recording import FRAME_KINDS, RecordingReader, effective_frame_step, recorded_frame_rate
from ohs.mesh.confidence import SIGMA_NONE_MM, sigma_stats
from ohs.track.dot_targets import DotParams
from ohs.track.path_check import check_path
from ohs.track.posegraph import write_trajectory
from ohs.types import ScannerCalibration
from ohs.vision.targets import TargetParams

__all__ = ["ProcessParams", "process_recording", "trajectory_errors", "cut_intervals", "pick_frames_by_motion",
           "effective_frame_step", "recorded_frame_rate", "EXPORT_FORMATS", "DepthCache"]

log = logging.getLogger(__name__)

EXPORT_FORMATS = ("ply", "stl", "obj")
IMU_LOOKAHEAD_S = 0.25
READ_AHEAD_FRAMES = 2  # images a thread reads from the disk before the pass asks for them


@dataclass
class ProcessParams:
    """Offline processing settings (the pipeline settings plus frame selection and export)."""

    pipeline: PipelineParams = field(default_factory=PipelineParams)
    frame_step: int = 1
    start: int = 0
    stop: int | None = None
    export: tuple[str, ...] = ("ply", "stl")
    poisson: bool = False
    clean_min_component: float = 0.01
    laser_voxel_mm: float = 0.2
    poisson_depth: int = 9
    # pick frames by motion (module docstring, "Frame selection"): 0 = off, every frame_step-th frame
    frame_motion_deg: float = 0.0
    frame_max_gap: int = 4
    # process at most this many frames per second of scanning (module docstring, "Frame selection"): 0 = off
    max_frame_rate: float = 0.0
    # write report["health"] (module docstring, "Calibration health"), the row error on every n-th processed frame
    health: bool = True
    row_error_every: int = 30
    # fine mesh detail on thin walls (ENGINE_PLAN X5 step 2, ohs.app.fine_walls; off by default): the pass keeps each
    # fused frame's depth in <out_dir>/fused_depth/ for ohs.app.fine_walls.make_fine_walls (the graphics card's path
    # only). Make mesh asks it of Follow the camera alone, not of Straighten's fuses. The mesh this writes is the same
    # with it as without.
    fine_walls: bool = False
    # frames in turn (module docstring, "Frames in turn"): drop a laser frame's points that the depth of the dot
    # frames beside it disagrees with (ohs.app.in_turn, "The depth check"). Off: they are only counted, since the
    # check could thin a thin part the neighbours' depth does not hold.
    laser_frame_depth_check: bool = False
    # positioning on round reflective targets (PipelineParams(mode="dots"); module docstring, "Positioning on
    # targets"): the target tracker's and the detector's settings (None: their defaults)
    dot_params: DotParams | None = None
    dot_detector: TargetParams | None = None
    # depth kept between passes (module docstring, "Depth kept between passes"; FEATURE_PLAN X4q-6, off by default): a
    # folder of the run's own (Make mesh: one per job, removed at its end) where each tracked frame's depth is kept for
    # the later passes of the same run, which read it instead of matching again. None: off
    depth_cache_dir: str | None = None
    # waiting bricks on disk (ohs.track.recon_tsdf, "Bricks on disk"; 2026-12-22): a folder where the mesh model's bricks
    # wait in a file when the computer's memory cannot take more (made only then, removed with the model). Make mesh
    # gives the projects folder (ohs.server.processing sweeps left-over files there). None: no file, a move without
    # memory is refused as before. A place, not a setting: two passes that differ only in it make the same result, so
    # it is left out of the comparison of two ProcessParams
    brick_dir: str | None = field(default=None, compare=False)
    #: the next frame's depth is begun while a frame is tracked (pipeline "Depth one frame ahead"): the same depth,
    #: poses and model, a shorter pass on a graphics card (RUST_PLAN step B, measured 2026-12-19). Only in a tracked
    #: pass. ``OHS_MESH_AHEAD=0`` in the environment turns it off without a setting
    depth_ahead: bool = True
    # the scan mends its calibration from its laser lines before it is tracked (module docstring, "The scan mends its
    # calibration"; FEATURE_PLAN X4s). Not with given poses, nor for positioning on targets
    self_calibrate: bool = False
    # with it: each laser sheet is checked against the scan's own stereo depth beside its line and replaced when that
    # shows it clearly wrong (:mod:`ohs.calib.sheetfit`; ``SelfCalParams.sheet_check``, Make mesh's ``[process] sheet_check``)
    sheet_check: bool = True
    # for a pass at given poses: ``report["self_calibration"]`` of the pass the poses come from
    self_calibration: dict | None = None
    # a tracked markerless pass searches for its place after a long loss (``PipelineParams.relock_search``; ohs.track.
    # markerless, "A search after a long loss"; Make mesh's ``[process] relock_search``). Off: exactly as before
    relock_search: bool = False


# --------------------------------------------------------------------------- depth kept between passes

#: what a kept frame starts with: the format and its version
_DC_MAGIC = b"OHSD"
_DC_VERSION = 2
_DC_PROFILES = {None: 0, "cpu": 1, "gpu": 2}
#: free space left on the drive below which nothing more is kept (the pass then matches again)
DEPTH_CACHE_RESERVE_BYTES = 2 << 30
#: frames waiting for the writer thread at most; a frame that finds it full is not kept (it is matched again later)
DEPTH_CACHE_QUEUE = 8
#: how long the end of a pass waits for the writer (flush, close): a write stuck longer (a network drive, a file held
#: by a virus scanner) is left to its daemon thread; what it did not write is simply matched again
DEPTH_CACHE_WAIT_S = 15.0
#: frames read ahead for ``get`` that may wait at most (DepthCache.prefetch; a full-size depth and sigma: 8 MB), and the
#: helper threads that read and decode them
DEPTH_CACHE_AHEAD = 6
DEPTH_CACHE_READERS = 2
#: the near checks kept beside the depth (DepthCache.put_near): the file's name and the version of what it holds
_DC_NEAR = "near.json"
_DC_NEAR_VERSION = 1


class DepthCache:
    """Each tracked frame's depth (and sigma, and the matcher's sigma profile) kept in ``folder`` by the pass that made
    it, for the later passes of the same run (module docstring, "Depth kept between passes"). One file a frame,
    ``<index>-<key>.depth``: a header (format, version, the key itself, shape, sigma, profile, length, checksum) and, of
    each array, a bit mask of the pixels that are not +0.0 and those pixels' values (lossless; not compressed further:
    zlib took longer than a frame, so the writer fell behind and frames were not kept; docs/RUST_PLAN.md). ``put``
    hands the arrays to one writer thread (``ohs-depth-cache``) and never waits; ``get`` reads a frame's file (or one still waiting for the writer). Whatever goes wrong (no room: less than
    ``reserve_bytes`` free; a write or read that fails; a damaged file) only means the depth is matched again: a pass
    never fails for it. :meth:`flush` waits for the writer, :meth:`close` ends it (the files stay for the next pass),
    :meth:`remove` ends it and deletes the folder; the waits are bounded (``DEPTH_CACHE_WAIT_S``). Beside the depth it
    keeps each frame's near check (:meth:`put_near`, ``near.json``), which a later pass would else make again from the
    same pictures. :meth:`prefetch` has a frame's file read and decoded by a helper thread (``ohs-depth-ahead``) before
    ``get`` asks for it. The constructor
    raises OSError when the folder cannot be made (process_recording then runs without the cache)."""

    def __init__(self, folder: str | Path, reserve_bytes: int = DEPTH_CACHE_RESERVE_BYTES) -> None:
        import os  # noqa: PLC0415
        import queue  # noqa: PLC0415
        import threading  # noqa: PLC0415

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # a write's temporary file, unique to this process and this cache (two caches may share a folder)
        self._tmp_tag = f"{os.getpid()}-{id(self):x}"
        self.reserve_bytes = int(reserve_bytes)
        self._q: Any = queue.Queue(maxsize=DEPTH_CACHE_QUEUE)
        self._lock = threading.Lock()
        self._waiting: dict[str, tuple] = {}  # key -> (index, depth, sigma, profile) not written yet
        self._thread: Any = None
        self._ahead: dict[int, Any] = {}  # frame index -> what a helper reads for it (prefetch), in the order asked for
        self._readers: Any = None  # the helpers, made at the first prefetch
        self._closing = False
        self._threading = threading
        self._n = Counter()
        self._bytes = 0
        self._write_s = self._read_s = 0.0
        # the near checks kept beside the depth (put_near): key -> [share, picture, agree], one small file
        self._near: dict[str, list] = {}
        self._near_dirty = False
        try:
            got = json.loads((self.folder / _DC_NEAR).read_text(encoding="utf-8"))
            if isinstance(got, dict) and got.get("version") == _DC_NEAR_VERSION and isinstance(got.get("near"), dict):
                self._near = {str(k): list(v) for k, v in got["near"].items() if isinstance(v, list) and len(v) == 3}
        except (OSError, ValueError):  # none yet, or damaged: the checks are made again
            pass

    def _path(self, key: str, index: int) -> Path:
        return self.folder / f"{int(index):08d}-{key}.depth"

    # ------------------------------------------------------------------ the pass's side
    def get(self, key: str, index: int) -> tuple[np.ndarray, np.ndarray | None, str | None] | None:
        """``(depth, sigma or None, profile)`` kept under ``key`` for frame ``index``, or None."""
        with self._lock:
            w = self._waiting.get(key)
        if w is not None and w[0] == int(index):
            self._n["hits"] += 1
            return w[1].copy(), None if w[2] is None else w[2].copy(), w[3]
        p = self._path(key, index)
        t0 = time.perf_counter()
        got = self._take_ahead(key, int(index))
        if got is not None:
            self._read_s += time.perf_counter() - t0
            self._n["hits"] += 1
            return got
        try:
            raw = p.read_bytes()
        except OSError:
            self._n["misses"] += 1
            return None
        try:
            got = self._decode(raw, key)
        except Exception as e:  # noqa: BLE001 - a damaged file: matched again
            log.warning("a kept depth could not be read (%s): the frame's depth is made again", e)
            self._n["damaged"] += 1
            self._n["misses"] += 1
            try:
                p.unlink()
            except OSError:
                pass
            return None
        self._read_s += time.perf_counter() - t0
        self._n["hits"] += 1
        return got

    def prefetch(self, index: int, keys: Iterable[str] | Callable[[], Iterable[str]]) -> None:
        """Have the depth of frame ``index`` read and decoded by a helper thread, for the :meth:`get` to come: the file
        kept under the first of ``keys`` that has one (a function: the helper calls it). It never waits. The frames are
        asked for in the order of the later ``get`` calls. Only a sound file under the very key is used: whatever else
        the helper meets (no file yet, a damaged one, another key) is left to ``get``, which then does all it does
        alone. At most :data:`DEPTH_CACHE_AHEAD` frames wait: beyond, the oldest is dropped."""
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        index = int(index)
        with self._lock:
            if index in self._ahead:
                return
            if self._readers is None:
                self._readers = ThreadPoolExecutor(DEPTH_CACHE_READERS, thread_name_prefix="ohs-depth-ahead")
            while len(self._ahead) >= DEPTH_CACHE_AHEAD:
                self._ahead.pop(next(iter(self._ahead))).cancel()
            self._ahead[index] = self._readers.submit(self._read_ahead, index, keys)

    def _read_ahead(self, index: int, keys: Any) -> tuple[str, tuple] | None:
        """In a helper thread: ``(key, what get gives)`` of the first key with a file, None when that cannot be had."""
        try:
            for key in keys() if callable(keys) else keys:
                try:
                    raw = self._path(key, index).read_bytes()
                except OSError:
                    continue
                return key, self._decode(raw, key)
        except Exception as e:  # noqa: BLE001 - get reads the file itself, and says what is wrong with it
            log.debug("a kept depth could not be read ahead (%s)", e)
        return None

    def _take_ahead(self, key: str, index: int) -> tuple | None:
        """What a helper read for the frame, when it was kept under ``key``; None: ``get`` reads it. A helper still at
        it is waited for (its file is closed after), one that has not begun is not. The frames before it, which the
        pass did not ask for, are dropped."""
        with self._lock:
            if index not in self._ahead:
                return None
            while True:
                i = next(iter(self._ahead))
                job = self._ahead.pop(i)
                begun = not job.cancel()
                if i == index:
                    break
        got = job.result() if begun else None
        return got[1] if got is not None and got[0] == key else None

    def _end_readers(self, timeout: float) -> bool:
        """Drop what was read ahead and end the helpers, waiting at most ``timeout`` s for a file one is reading."""
        with self._lock:
            pool, self._readers = self._readers, None
            self._ahead.clear()
        if pool is None:
            return True
        end = self._threading.Thread(target=partial(pool.shutdown, wait=True, cancel_futures=True),
                                     name="ohs-depth-ahead-end", daemon=True)
        end.start()
        end.join(max(timeout, 0.0))
        if end.is_alive():
            log.warning("the depth cache's helpers did not end within %.0f s (a read is stuck): they are left to finish "
                        "on their own", timeout)
            return False
        return True

    def put(self, key: str, index: int, depth: np.ndarray, sigma: np.ndarray | None, profile: str | None) -> None:
        """Keep a frame's depth (never waits: with the writer's queue full it is not kept)."""
        import queue  # noqa: PLC0415

        # copies: the caller's arrays may be changed or reused (a matcher's host buffer) before the writer gets to them
        item = (int(index), np.array(depth, dtype=np.float32, copy=True),
                None if sigma is None else np.array(sigma, dtype=np.float32, copy=True), profile)
        with self._lock:
            if key in self._waiting:
                return
            self._waiting[key] = item
        if self._thread is None:
            self._closing = False
            self._thread = self._threading.Thread(target=self._run, name="ohs-depth-cache", daemon=True)
            self._thread.start()
        try:
            self._q.put_nowait((key, item))
        except queue.Full:
            with self._lock:
                self._waiting.pop(key, None)
            self._n["skipped_busy"] += 1

    def put_near(self, key: str, share: float, picture: float, agree: float | None) -> None:
        """Keep a frame's near check (``ohs.vision.near_depth.NearCheck`` without its switch, which depends on the
        frames before) under ``key`` (``FramePipeline._near_key``): written with :meth:`flush` and :meth:`close`."""
        if key not in self._near:
            self._near[key] = [float(share), float(picture), None if agree is None else float(agree)]
            self._near_dirty = True

    def get_near(self, key: str) -> tuple[float, float, float | None] | None:
        """``(share, picture, agree)`` kept under ``key``, or None."""
        got = self._near.get(key)
        if got is None:
            return None
        try:
            out = (float(got[0]), float(got[1]), None if got[2] is None else float(got[2]))
        except (TypeError, ValueError):
            return None
        self._n["near_hits"] += 1
        return out

    def has_near(self, key: str) -> bool:
        """Whether a near check is kept under ``key`` (asked ahead, from a helper thread: not counted as a hit)."""
        return key in self._near

    def _write_near(self) -> None:
        if not self._near_dirty:
            return
        p = self.folder / _DC_NEAR
        tmp = p.with_name(f"{p.name}.{self._tmp_tag}.tmp")
        try:  # floats go through repr: they come back the same
            tmp.write_text(json.dumps({"version": _DC_NEAR_VERSION, "near": self._near}), encoding="utf-8")
            tmp.replace(p)
            self._near_dirty = False
        except OSError as e:  # not kept: the checks are made again
            log.warning("the near checks could not be kept (%s): a later pass makes them again", e)
            try:
                tmp.unlink()
            except OSError:
                pass

    def flush(self, timeout: float = DEPTH_CACHE_WAIT_S) -> bool:
        """Wait until every frame handed over is written (or given up), at most ``timeout`` s; False: not all were."""
        self._write_near()
        if self._thread is None:
            return True
        done = self._q.all_tasks_done
        with done:
            ok = done.wait_for(lambda: self._q.unfinished_tasks == 0, timeout=timeout)
        if not ok:
            log.warning("the depth kept between passes is still being written after %.0f s: what is not written is "
                        "made again", timeout)
        return bool(ok)

    def close(self, timeout: float = DEPTH_CACHE_WAIT_S) -> bool:
        """End the writer thread after what it has, waiting at most ``timeout`` s (a stuck write is left to its daemon
        thread, logged), and the helpers of :meth:`prefetch`; the files stay. False: not all of them ended in time."""
        import queue  # noqa: PLC0415

        t_end = time.monotonic() + timeout
        self._write_near()
        readers = self._end_readers(timeout)
        th, self._thread = self._thread, None
        if th is None:
            return readers
        self._closing = True
        try:
            self._q.put(None, timeout=max(t_end - time.monotonic(), 0.0))
        except queue.Full:
            pass
        th.join(max(t_end - time.monotonic(), 0.0))
        if th.is_alive():
            log.warning("the depth cache's writer did not end within %.0f s (a write is stuck): it is left to finish "
                        "on its own", timeout)
            return False
        return readers

    def remove(self, timeout: float = DEPTH_CACHE_WAIT_S) -> None:
        """End the writer and delete the folder."""
        self.close(timeout)
        import shutil  # noqa: PLC0415

        shutil.rmtree(self.folder, ignore_errors=True)

    def stats(self) -> dict:
        """What the cache did in this object's life: frames kept, hits, misses, and what was given up."""
        return {"on": True, "kept": int(self._n["kept"]), "hits": int(self._n["hits"]), "misses": int(self._n["misses"]),
                "skipped_space": int(self._n["skipped_space"]), "skipped_busy": int(self._n["skipped_busy"]),
                "write_errors": int(self._n["write_errors"]), "damaged": int(self._n["damaged"]),
                "mb_written": round(self._bytes / 2 ** 20, 1), "write_s": round(self._write_s, 2),
                "read_s": round(self._read_s, 2),
                "near_kept": len(self._near), "near_hits": int(self._n["near_hits"])}

    # ------------------------------------------------------------------ the writer thread
    def _run(self) -> None:
        while True:
            if self._closing and self._q.empty():  # close() could not hand over its end mark (a stuck write)
                return
            job = self._q.get()
            try:
                if job is None:
                    return
                key, (index, depth, sigma, profile) = job
                try:
                    self._write(key, index, depth, sigma, profile)
                except Exception as e:  # noqa: BLE001 - not kept: matched again later
                    log.warning("a frame's depth could not be kept (%s): a later pass makes it again", e)
                    self._n["write_errors"] += 1
                finally:
                    with self._lock:
                        self._waiting.pop(key, None)
            finally:
                self._q.task_done()

    def _write(self, key: str, index: int, depth: np.ndarray, sigma: np.ndarray | None, profile: str | None) -> None:
        import shutil  # noqa: PLC0415
        import struct  # noqa: PLC0415
        import zlib  # noqa: PLC0415

        t0 = time.perf_counter()
        d = np.ascontiguousarray(depth, dtype=np.float32)
        parts, mask = _dc_pack(d)
        mode = 0
        if sigma is not None:
            sg = np.ascontiguousarray(sigma, dtype=np.float32)
            if sg.shape != d.shape:
                raise ValueError("depth and sigma of different shapes")
            sm = sg.view(np.uint32) != 0
            if np.array_equal(sm, mask):  # the usual case: a sigma exactly where there is a depth
                mode = 1
                parts.append(sg[mask].tobytes())
            else:
                mode = 2
                parts += _dc_pack(sg)[0]
        body = b"".join(parts)
        kb = key.encode()
        head = _DC_MAGIC + struct.pack("<HH", _DC_VERSION, len(kb)) + kb + struct.pack(
            "<IIBBQI", d.shape[0], d.shape[1], mode, _DC_PROFILES[profile], len(body), zlib.crc32(body))
        if shutil.disk_usage(self.folder).free - len(head) - len(body) < self.reserve_bytes:
            self._n["skipped_space"] += 1
            return
        p = self._path(key, index)
        tmp = p.with_name(f"{p.name}.{self._tmp_tag}.tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(head)
                f.write(body)
            tmp.replace(p)
        except BaseException:
            try:  # a failed write leaves nothing behind
                tmp.unlink()
            except OSError:
                pass
            raise
        self._n["kept"] += 1
        self._bytes += len(head) + len(body)
        self._write_s += time.perf_counter() - t0

    @staticmethod
    def _decode(raw: bytes, key: str) -> tuple[np.ndarray, np.ndarray | None, str | None]:
        import struct  # noqa: PLC0415
        import zlib  # noqa: PLC0415

        if raw[:4] != _DC_MAGIC:
            raise ValueError("not a kept depth")
        ver, nk = struct.unpack_from("<HH", raw, 4)
        if ver != _DC_VERSION:
            raise ValueError(f"format {ver}")
        o = 8
        if raw[o:o + nk] != key.encode():
            raise ValueError("kept under another key")
        o += nk
        h, w, mode, prof, n, crc = struct.unpack_from("<IIBBQI", raw, o)
        o += struct.calcsize("<IIBBQI")
        body = memoryview(raw)[o:]
        if len(body) != n or mode not in (0, 1, 2):
            raise ValueError("wrong length")
        if zlib.crc32(body) != crc:
            raise ValueError("wrong checksum")
        depth, mask, at = _dc_unpack(body, 0, h, w)
        sigma = None
        if mode == 1:
            k = int(np.count_nonzero(mask))
            if at + 4 * k > n:
                raise ValueError("wrong length")
            sigma = np.zeros((h, w), dtype=np.float32)
            sigma[mask] = np.frombuffer(body, dtype=np.float32, count=k, offset=at)
            at += 4 * k
        elif mode == 2:
            sigma, _, at = _dc_unpack(body, at, h, w)
        if at != n:
            raise ValueError("wrong length")
        profile = {v: k for k, v in _DC_PROFILES.items()}[prof]
        return depth, sigma, profile


def _dc_pack(a: np.ndarray) -> tuple[list[bytes], np.ndarray]:
    """A float32 picture as ``[bit mask, the values under it]`` and the mask: a pixel is under the mask when any of
    its 32 bits is set, so what is left out is exactly +0.0 and the picture comes back bit for bit (NaN, -0.0 too)."""
    mask = a.view(np.uint32) != 0
    return [np.packbits(mask).tobytes(), a[mask].tobytes()], mask


def _dc_unpack(body: Any, at: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The picture :func:`_dc_pack` made at ``body[at:]``, its mask, and where the next part starts."""
    nb = (h * w + 7) // 8
    if at + nb > len(body):
        raise ValueError("wrong length")
    mask = np.unpackbits(np.frombuffer(body, dtype=np.uint8, count=nb, offset=at), count=h * w).view(bool).reshape(h, w)
    at += nb
    k = int(np.count_nonzero(mask))
    if at + 4 * k > len(body):
        raise ValueError("wrong length")
    out = np.zeros((h, w), dtype=np.float32)
    out[mask] = np.frombuffer(body, dtype=np.float32, count=k, offset=at)
    return out, mask, at + 4 * k


# --------------------------------------------------------------------------- frame selection

MOTION_IMU_MAX_GAP_S = 0.05  # like GyroPredictor.max_gap_s: a longer hole in the IMU stream is no gyro
MOTION_IMU_TOL_S = 0.003  # like GyroPredictor.covers: the interval may stick out of the samples by this much


def _rotation_angle(R: np.ndarray) -> float:
    """Angle (rad) of a rotation matrix, accurate for small angles too."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.arctan2(0.5 * np.linalg.norm(v), 0.5 * (np.trace(R) - 1.0)))


def pick_frames_by_motion(
    positions: Any,
    frame_t: Any,
    imu_t: Any,
    gyro: Any,
    *,
    threshold_deg: float,
    max_gap: int,
    time_offset: float = 0.0,
    gyro_bias: Any = None,
    restart: Any = (),
) -> tuple[list[int], list[str]]:
    """Choose frames by the gyro's rotation: ``(chosen positions, reason per chosen position)``.

    ``positions`` (ascending recorded-frame positions: the candidates) with their camera times
    ``frame_t`` (s); ``imu_t`` (s, IMU host clock, camera time = ``imu_t + time_offset``) and
    ``gyro`` (N,3) rad/s in the IMU frame as recorded (raw: ``gyro_bias``, IMU frame, is subtracted
    when given). The rotation angle does not depend on the frame, so ``R_ci`` is not needed.

    The first candidate is chosen ("first"). After that a candidate is chosen when, counting from
    the last chosen one, the gyro's integrated rotation (net angle of the rotation, trapezoidal
    integration as in :func:`ohs.geometry.integrate_gyro`) reaches ``threshold_deg``
    ("rotation"), or the gap reaches ``max_gap`` recorded frames ("cap"). A candidate in
    ``restart`` (the first one after a cut) is always chosen and the angle restarts there
    ("restart"). Where the IMU samples do not cover the interval since the last chosen frame
    (no samples, or a hole longer than ``MOTION_IMU_MAX_GAP_S``) the candidate is chosen
    ("no_gyro"): without a gyro nothing is skipped.
    """
    pos = [int(x) for x in positions]
    ft = np.asarray(frame_t, dtype=np.float64).reshape(-1)
    if len(ft) != len(pos):
        raise ValueError(f"{len(pos)} positions but {len(ft)} frame times")
    if threshold_deg <= 0 or int(max_gap) < 1:
        raise ValueError("threshold_deg must be > 0 and max_gap >= 1")
    t = np.asarray(imu_t, dtype=np.float64).reshape(-1) + float(time_offset)
    w = np.asarray(gyro, dtype=np.float64).reshape(-1, 3)
    if len(t) != len(w):
        raise ValueError(f"{len(t)} IMU times but {len(w)} gyro rows")
    if gyro_bias is not None:
        w = w - np.asarray(gyro_bias, dtype=np.float64).reshape(1, 3)
    ok = np.isfinite(t) & np.all(np.isfinite(w), axis=1)
    t, w = t[ok], w[ok]
    order = np.argsort(t, kind="stable")
    t, w = t[order], w[order]
    keep = np.concatenate([[True], np.diff(t) > 0]) if len(t) else np.zeros(0, dtype=bool)
    t, w = t[keep], w[keep]
    thr = math.radians(float(threshold_deg))
    restart = {int(x) for x in restart}

    def covers(lo: float, hi: float) -> bool:
        if len(t) < 2 or t[0] > lo + MOTION_IMU_TOL_S or t[-1] < hi - MOTION_IMU_TOL_S:
            return False
        i0 = max(int(np.searchsorted(t, lo, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(t, hi, side="left")), len(t) - 1)
        return not (i1 > i0 and float(np.max(np.diff(t[i0:i1 + 1]))) > MOTION_IMU_MAX_GAP_S)

    def rotation(t0: float, t1: float) -> np.ndarray:
        i0 = max(int(np.searchsorted(t, t0, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(t, t1, side="left")) + 1, len(t))
        return integrate_gyro(t[i0:i1], w[i0:i1], float(t0), float(t1))

    chosen: list[int] = []
    reasons: list[str] = []
    last = R = t_prev = None
    for p_k, t_k in zip(pos, ft):
        why = None
        if last is None:
            why = "first"
        elif p_k in restart:
            why = "restart"
        elif not covers(float(t_prev), float(t_k)):
            why = "no_gyro"
        else:
            R = R @ rotation(float(t_prev), float(t_k))  # chained over the candidates since the last chosen frame
            if _rotation_angle(R) >= thr:
                why = "rotation"
            elif p_k - last >= int(max_gap):
                why = "cap"
        t_prev = t_k
        if why is None:
            continue
        chosen.append(p_k)
        reasons.append(why)
        last, R = p_k, np.eye(3)
    return chosen, reasons


def _selection_summary(chosen: list[int], reasons: list[str], threshold_deg: float, max_gap: int) -> dict:
    """``report["frames"]["selection"]`` of a motion pick: counts per reason and the gaps (recorded frames)."""
    gaps = [b - a for a, b, why in zip(chosen, chosen[1:], reasons[1:]) if why != "restart"]
    c = Counter(reasons)
    return {
        "by": "motion", "threshold_deg": float(threshold_deg), "max_gap": int(max_gap),
        "picked_by_rotation": c["rotation"], "picked_by_cap": c["cap"],
        "picked_first": c["first"] + c["restart"], "picked_without_gyro": c["no_gyro"],
        "mean_gap": float(np.mean(gaps)) if gaps else None,
        "gaps": {str(g): n for g, n in sorted(Counter(gaps).items())},
    }


# --------------------------------------------------------------------------- helpers
def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, Path):
        return str(x)
    return x


def _stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def trajectory_errors(gt: dict[int, np.ndarray], est: list[tuple[int, np.ndarray, bool]]) -> dict:
    """Pose errors of an estimated trajectory against ground truth (see the module docstring).

    ``gt``: frame index -> true ``T_wc``; ``est``: ``(index, T_wc, ok)`` per processed frame.
    Only tracked frames with ground truth are compared. Returns per-frame errors and summaries
    (rotation in degrees, translation in mm); ``{"n": 0}`` if nothing can be compared.
    """
    pairs = [(i, T, gt[i]) for i, T, ok in est if ok and i in gt]
    if not pairs:
        return {"n": 0}
    i0, T_est0, T_gt0 = pairs[0]
    A = T_gt0 @ invert_se3(T_est0)  # estimated world -> ground-truth world
    A_inv = invert_se3(A)
    rows = []
    for i, T_est, T_gt in pairs:
        rot, trans = pose_error(A_inv @ T_gt, T_est)
        rows.append({"index": int(i), "rot_deg": rot, "trans_mm": trans})
    rot = [r["rot_deg"] for r in rows]
    trans = [r["trans_mm"] for r in rows]
    return {
        "n": len(rows),
        "aligned_at_index": int(i0),
        "rot_deg": _stats(rot),
        "trans_mm": _stats(trans),
        "final_rot_deg": rot[-1],
        "final_trans_mm": trans[-1],
        "rms_trans_mm": float(np.sqrt(np.mean(np.square(trans)))),
        "per_frame": rows,
    }


def cut_intervals(reader: RecordingReader) -> list[tuple[float, float]]:
    """``[(t0, t1), ...]`` of the recording's ``cut`` events (``value`` = "t0,t1", host seconds)."""
    out: list[tuple[float, float]] = []
    for e in reader.events():
        if e.kind != "cut":
            continue
        try:
            a, b = (float(x) for x in str(e.value).split(","))
        except ValueError:
            log.warning("ignoring a malformed cut event %r (expected \"t0,t1\")", e.value)
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            log.warning("ignoring a malformed cut event %r", e.value)
            continue
        out.append((min(a, b), max(a, b)))
    return out


def _check_export(export: tuple[str, ...]) -> tuple[str, ...]:
    fmts = tuple(str(e).lower().lstrip(".") for e in export)
    bad = [e for e in fmts if e not in EXPORT_FORMATS]
    if bad:
        raise ValueError(f"unsupported export format(s) {bad}; choose from {EXPORT_FORMATS}")
    return fmts


def _source_counts(pipe: Any) -> dict:
    """The report's word on where the poses came from (ohs.app.pipeline, "Feature odometry"): ``sources`` (tracked
    frames by "icp", "features") and ``sparse_frames`` (the tracker's small-border frames, the start's and the detail
    probe's included) only when a pose came from anything but ICP. Nothing on any other scan (a sparse scan ICP held,
    markers, replay): its report stays as it was."""
    out: dict[str, Any] = {}
    src = dict(getattr(pipe, "pose_sources", {}) or {})
    if not set(src) - {"icp"}:
        return out
    out["sources"] = src
    trk = getattr(pipe, "tracker", None)
    out["sparse_frames"] = int(getattr(trk, "sparse_frames", 0) or 0) if trk is not None else 0
    return out


def features_warning(pipe: Any) -> str | None:
    """The report's warning when frames were placed by the pictures' detail alone, else None."""
    n = int((getattr(pipe, "pose_sources", {}) or {}).get("features", 0))
    if n <= 0:
        return None
    pts = int(getattr(pipe, "features_laser_points", 0) or 0)
    return (f"{n:,} frames were placed by following the picture's detail where the depth was too sparse; their "
            f"{pts:,} laser points were placed at those positions and not checked against depth.")


def probation_warning(block: dict[str, Any] | None) -> str | None:
    """The report's warning when the probation of unconfirmed re-locks (ohs.app.pipeline, "A re-lock on probation")
    left frames out, in plain words (no "probation", "re-lock" or "IMU"): how many frames, where and why, and what to
    do; None when it left nothing out. Each place says what happened there (its ``kind``): tracking was lost again
    ("lost"), the scan ended ("end"), or tracking kept breaking up so long that the frames held reached the bound
    ("cap": one stretch, not a loss). Times are seconds from the first processed frame."""
    places = list((block or {}).get("places") or [])
    if not (block or {}).get("on") or not places:
        return None

    def kind(p: dict[str, Any]) -> str:  # a place written before kinds: by its at_end
        return str(p.get("kind") or ("end" if p.get("at_end") else "lost"))

    def count(m: int) -> str:
        return f"{m:,} frame" if m == 1 else f"{m:,} frames"

    def at(ps: list[dict[str, Any]]) -> str:
        times = [f"{float(p['t_s']):.1f}" for p in ps[:3]]
        when = times[0] if len(times) == 1 else ", ".join(times[:-1]) + " and " + times[-1]
        return when + " s into the scan" + (f", and {len(ps) - 3} more" if len(ps) > 3 else "")

    n = int(sum(int(p["frames"]) for p in places))
    parts: list[tuple[str, int]] = []
    lost = [p for p in places if kind(p) == "lost"]
    if lost:
        where = f"in one place (at {at(lost)})" if len(lost) == 1 else \
            f"in {len(lost)} places (at {at(lost)})"
        again = "was lost again" if len(lost) == 1 else "was lost again each time"
        parts.append((f"{where} tracking found its place again but {again} before it had held for a second",
                      sum(int(p["frames"]) for p in lost)))
    cap = [p for p in places if kind(p) == "cap"]
    if cap:
        where = f"from {at(cap)}" if len(cap) == 1 else \
            f"in {len(cap)} stretches (from {at(cap)})"
        parts.append((f"{where} tracking kept breaking up, finding its place again over and over but never holding "
                      "for a second without a break", sum(int(p["frames"]) for p in cap)))
    end = [p for p in places if kind(p) == "end"]
    if end:
        parts.append(("at the end of the scan tracking had found its place again but had not yet held for a second "
                      "without a break when the scan ended", sum(int(p["frames"]) for p in end)))
    were, belong = ("was", "that frame belongs") if n == 1 else ("were", "those frames belong")
    said = "; ".join(s if len(parts) == 1 else f"{s} ({count(m)})" for s, m in parts)
    return (f"{count(n)} {were} left out of the mesh and the laser points because where {belong} could not be "
            f"trusted: {said}. If part of the surface is missing there, scan that area again.")


def carry_probation(report: dict[str, Any], track_report: dict[str, Any] | None) -> bool:
    """A pass fused at given poses (Straighten, Build the surface) tracks nothing, so its probation of unconfirmed
    re-locks is off and its report says nothing of it: the stage's report takes what the tracked pass's says when the
    rule was on there (``imu.relock_probation``, ``failures.relock_unproven``, ``params.pipeline.relock_probation``
    and the warning, not said twice). The frames left out have no pose, so they were not fused again. Returns
    whether the tracked pass had the rule on; nothing changes otherwise."""
    block = ((track_report or {}).get("imu") or {}).get("relock_probation") if isinstance(track_report, dict) else None
    if not isinstance(block, dict) or not block.get("on"):
        return False
    report.setdefault("imu", {})["relock_probation"] = copy.deepcopy(block)
    n = (track_report.get("failures") or {}).get("relock_unproven")
    if n:
        report.setdefault("failures", {})["relock_unproven"] = n
    report.setdefault("params", {}).setdefault("pipeline", {})["relock_probation"] = True
    w = probation_warning(block)
    ws = [x for x in report.get("warnings") or [] if isinstance(x, str)]
    if w and w not in ws:
        report["warnings"] = ws + [w]
    return True


def _judge_row(v: dict[str, Any]) -> dict[str, Any]:
    """The IMU's vote on a re-lock for the frame's row, with the numbers that decided it: those of the poses a moment
    before the loss (``"base": "before_loss"``) when the last ones refused, else those of the last accepted poses."""
    k = "early_" if v.get("early_mismatch_mm") is not None else ""
    row = {"vote": v.get("vote"), "reason": v.get("why"), "miss_mm": v.get(k + "mismatch_mm"),
           "limit_mm": v.get(k + "limit_mm"), "gap_s": v.get(k + "gap_s")}
    if k:
        row["base"] = "before_loss"
        row["last_poses_miss_mm"] = v.get("mismatch_mm")
    return row


def _frame_row(res: FrameResult) -> dict:
    info = res.track.info
    row: dict[str, Any] = {"index": res.index, "t": res.t, "ok": bool(res.track.ok),
                           "total_ms": res.timings_ms.get("total")}
    if not res.track.ok:
        row["reason"] = info.get("reason", "unknown")
    # velocity_guard_mm: only when the velocity guard acted (FusionParams.velocity_max_accel: on by default on
    # the CPU path since 2026-11-20, never on the GPU path)
    for k in ("fitness", "rmse_mm", "n_inliers", "degenerate", "gyro_prior", "jump_deg", "method", "n_tags",
              "n_stereo", "reproj_px", "rms_mm", "velocity_guard_mm"):
        if k in info:
            row[k] = info[k]
    if info.get("source") not in (None, "icp"):  # placed with the feature odometry (ohs.app.pipeline)
        row["source"] = info["source"]
        row["features_quality"] = info.get("features_quality")
    weak = sorted({str(w.get("kind")) for w in info.get("weak") or () if isinstance(w, dict)})
    if weak:
        row["weak"] = weak  # what the surface couldn't pin down in this frame: "slide", "turn"
    v = info.get("imu_judge")  # the IMU's vote on a re-lock (ohs.track.accel_judge)
    if v is not None:
        row["imu_judge"] = _judge_row(v)
    if res.extra.get("near"):
        row["near"] = dict(res.extra["near"])  # depth nearer than the matcher's cut (ohs.app.pipeline, "Near depth")
    if info.get("input") == "alt":
        row["raw_depth"] = True  # tracked with the raw depth where the filter dropped it (a detailed part)
    if res.laser_points:
        row["n_laser"] = {k: int(len(v)) for k, v in res.laser_points.items()}
    if res.extra.get("gpu_fallback"):  # a GPU stage failed on this frame: from it on that stage ran on the CPU
        row["gpu_fallback"] = dict(res.extra["gpu_fallback"])
        if res.extra.get("gpu_fallback_profile"):  # the defaults the depth matcher's switch left (review 1, F2)
            row["gpu_fallback_profile"] = dict(res.extra["gpu_fallback_profile"])
    return row


def fallback_entries(gpu_fallback: dict | None, frame: Any, gpu_dev: str | None,
                     profile: dict | None = None) -> list[dict]:
    """The entries of ``report["params"]["compute"]["fallbacks"]`` for one frame: each GPU stage that failed on it
    (``FrameResult.extra["gpu_fallback"]``, stage -> reason; REVIEW F7), ``gpu_dev`` the depth matcher's lost device
    (``DepthEstimator.gpu_failed_device``). A merge (:func:`ohs.align.merge.merge_scans`) saves the same, with its scan.
    ``profile`` (``FrameResult.extra["gpu_fallback_profile"]``, review 1 F2): whose defaults the scan went on with
    (``"defaults"``: "processor" with the Open3D tracking model, "graphics card" with the GPU one) and what that
    switched (``"changed"``, only when something was), in the depth entry."""
    out = []
    for stage, why in (gpu_fallback or {}).items():
        fb = {"frame": frame, "stage": stage,
              "from": f"graphics card ({gpu_dev})" if stage == "depth" and gpu_dev else "graphics card",
              "to": "processor", "reason": str(why)}
        if stage == "depth" and profile:
            fb["defaults"] = str(profile["defaults"])
            if profile.get("changed"):
                fb["changed"] = dict(profile["changed"])
        out.append(fb)
    return out


def matcher_fallback_warning(fb: dict) -> str:
    """The sentence for the user when the depth matcher fell back from the graphics card to the processor during
    the scan (an entry of ``report["params"]["compute"]["fallbacks"]`` with stage "depth"; REVIEW F7)."""
    said = (f"From frame {fb['frame']} the depth was computed on the processor: the graphics card's matcher failed "
            f"({fb['reason']}). Uncertainty figures after that frame use the processor matcher's noise model.")
    ch = fb.get("changed") or {}
    if fb.get("defaults") == "processor":
        done = (["each pair was also matched upside down and averaged"] if ch.get("flip_average") else []) + \
               (["the velocity guard was switched on"] if isinstance(ch.get("velocity_max_accel"), (int, float))
                else []) + \
               (["the tracking model's ray cast took surface seen 8 times"] if "raycast_weight_threshold" in ch else [])
        if done:
            said += (" From that frame the processor path's defaults were used: " + ", ".join(done) + ".")
        if isinstance(ch.get("velocity_max_accel"), str):
            said += " The velocity guard was left off (velocity_from_rest would start it from rest in mid-scan)."
    elif fb.get("defaults") == "graphics card":
        said += (" The scan went on with the processor matcher and the graphics card's tracking model, a combination "
                 "whose defaults are those of the graphics-card path: no setting was changed (the processor path's "
                 "flip average has not been measured with that model).")
    return said


def _pool_words(cap: dict, start: str) -> tuple[str, str]:
    """When a model's pool first had no room (``start`` when no frame is known) and what it left out, in words: the
    parts the pool sentences share (:func:`pool_full_warning`, :func:`fine_walls_pool_warning`)."""
    at = cap.get("first_refused_frame")
    when = f"after frame {at}" if at is not None else start
    refused, held = int(cap["bricks_refused"]), int(cap["bricks"])
    return when, (f"{refused:,} of {refused + held:,} blocks of surface left out; the model holds {held:,} blocks, "
                  f"{cap['mb']:.0f} MB")


def pool_full_warning(cap: dict) -> str:
    """The sentence for the user when the mesh model's pool had no room for new surface (``report["mesh_capacity"]``,
    :meth:`ohs.track.recon_tsdf.ConfidenceTsdf.capacity_status` with ``first_refused_frame``; ENGINE_PLAN R2-5).

    The page shows this one as a warning ("The mesh is incomplete") and tells it by its first words
    (``INCOMPLETE_SENTENCE`` in ``ui/src/lib/pathWarning.ts``): change the two together."""
    when, counts = _pool_words(cap, "while the frames of the scan's start were fused")
    if cap.get("no_memory"):  # it could not grow: the computer's memory, not the model's limit (ENGINE_PLAN SR8)
        return (f"The mesh model ran out of room {when}: the computer had no memory left to make it larger, so surface "
                f"seen after that was not added ({counts}). The mesh is incomplete there. Close other programs and "
                "make the mesh again, scan a smaller area at a time, or make the mesh at a coarser mesh detail.")
    return (f"The mesh model ran out of room {when}: surface seen after that was not added ({counts}). "
            "The mesh is incomplete there. Scan a smaller area at a time, or make the mesh at a coarser mesh detail.")


def fine_walls_pool_warning(cap: dict) -> str:
    """The sentence for the user when the finer model of "Make only the thin walls finer" had no room for new surface
    (its ``mesh_capacity``, :func:`ohs.app.fine_walls.make_fine_walls`; ENGINE_PLAN R2-5). Only the finer surface is
    missing: the thin walls it did not reach keep the mesh's own surface, and nothing is removed."""
    when, counts = _pool_words(cap, "while the first kept frames were fused")
    return (f"The finer model for the thin walls ran out of room {when}: finer surface seen after that was not added "
            f"({counts}). The thin walls it did not reach keep the surface Make mesh made, at the mesh's own detail; "
            "nothing was removed. Scan a smaller area at a time to make them all finer.")


def _weak_summary(rows: list[dict]) -> dict:
    """Fraction of the tracked frames whose surface let the scanner slide, or turn (``info["weak"]``)."""
    ok = [r for r in rows if r.get("ok")]
    return {k: round(sum(k in r.get("weak", ()) for r in ok) / max(len(ok), 1), 3) for k in ("slide", "turn")}


# --------------------------------------------------------------------------- main entry
def _save_lines(out: Path, cloud: Any, lp: Path, files: dict, keep: Any = None, lines: Any = None) -> None:
    """``laser_lines.npz`` beside ``lp`` (:func:`ohs.track.fusion.save_laser_lines`); a failure costs only the
    check of "Refine with lasers" (it then works as before), never the scan."""
    from ohs.track.fusion import LASER_LINES, save_laser_lines  # noqa: PLC0415

    t0 = time.perf_counter()
    try:
        got = save_laser_lines(out / LASER_LINES, cloud, lp, keep=keep, lines=lines)
    except Exception as exc:  # noqa: BLE001 - see above
        log.warning("the laser points per frame (%s) could not be written: %s", LASER_LINES, exc)
        return
    files["laser_lines"] = str(out / LASER_LINES)
    log.info("laser points per frame: %d points, %.1f MB, written in %.0f ms", got["points"], got["bytes"] / 1e6,
             1000.0 * (time.perf_counter() - t0))


def _mend_calibration(reader: RecordingReader, calib: ScannerCalibration,
                      prepare: Callable[[float, str], None] | None, pipeline: PipelineParams | None = None,
                      sheet_check: bool = False) -> tuple[ScannerCalibration, dict]:
    """``(calibration of the pass, report["self_calibration"])``. A failure of the check costs the scan nothing (it is
    made with the stored calibration); what ``prepare`` raises (a cancelled job) comes out. ``sheet_check``: then each
    laser sheet is checked against the stereo depth of the pass's matcher (``pipeline``, :func:`_check_sheets`)."""
    from ohs.calib.selfcal import SelfCalParams, self_calibrate  # noqa: PLC0415

    stopped: list[BaseException] = []

    def tell(share: float, text: str) -> None:
        try:
            if prepare is not None:
                prepare(share, text)
        except BaseException as e:
            stopped.append(e)
            raise

    t0 = time.perf_counter()
    failed = False
    try:
        out, block = self_calibrate(reader, calib, progress=(lambda s, t: tell(0.7 * s, t)) if sheet_check else tell)
        if block["used"]:
            block["calibration"] = out.to_dict()
            out = ScannerCalibration.from_dict(block["calibration"])  # to the last digit what the later passes read
    except Exception as e:  # noqa: BLE001 - see above
        if stopped:
            raise
        log.warning("the calibration could not be checked against the laser lines: %s", e, exc_info=True)
        out, block = calib, {"used": False, "reason": f"the check failed ({type(e).__name__}: {e})"}
        failed = True
    block["seconds"] = round(time.perf_counter() - t0, 1)
    if not block["used"]:
        log.info("the calibration is used as stored: %s", block["reason"])
    if sheet_check and not failed:
        out, block = _check_sheets(reader, calib, out, block, pipeline, SelfCalParams(),
                                   lambda s: tell(0.7 + 0.3 * s, "checking the laser sheets against the stereo depth"),
                                   stopped)
    return out, block


def _check_sheets(reader: RecordingReader, stored: ScannerCalibration, calib: ScannerCalibration, block: dict,
                  pipeline: PipelineParams | None, params: Any, progress: Callable[[float], None],
                  stopped: list[BaseException]) -> tuple[ScannerCalibration, dict]:
    """After the tied mending: ``calib`` (as mended so far, from ``stored``) with each laser sheet the scan's own
    stereo depth shows clearly wrong replaced (:func:`ohs.calib.sheetfit.check_sheets`), and ``block`` with what was
    done (``block["sheet_check"]``; a replaced sheet makes the calibration a mended one: ``used``, ``calibration``,
    and ``lines_mended`` False when the lines alone did not mend it). A failure costs the scan nothing."""
    from ohs.calib.sheetfit import check_sheets  # noqa: PLC0415

    t0 = time.perf_counter()
    try:
        out, rep = check_sheets(reader, calib, pipeline, params, progress=progress)
    except Exception as e:  # noqa: BLE001 - a failure costs the scan nothing
        if stopped:
            raise
        log.warning("the laser sheets could not be checked against the stereo depth: %s", e, exc_info=True)
        out, rep = calib, {"replaced": [], "why": f"the check failed ({type(e).__name__}: {e})"}
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    block["sheet_check"] = rep
    if out is calib:
        return calib, block
    if not block["used"]:  # mended by the sheets alone: the lines' own reason stays, as lines_reason
        block.update(used=True, stored_id=stored.id, lines_mended=False, lines_reason=block.get("reason"), reason=None)
    out = replace(out, id=uuid.uuid4().hex, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  steps=copy.deepcopy(stored.steps))
    block["calibration"] = out.to_dict()
    return ScannerCalibration.from_dict(block["calibration"]), block  # to the last digit what the later passes read


def process_recording(
    rec_path: str | Path,
    out_dir: str | Path,
    calib: ScannerCalibration | None = None,
    params: ProcessParams | None = None,
    progress: Callable[[int, int, FrameResult], None] | None = None,
    poses: dict[int, np.ndarray] | None = None,
    prepare: Callable[[float, str], None] | None = None,
) -> dict:
    """Process a recording and write the results to ``out_dir``.

    ``calib`` defaults to the recording's ``calibration.json``; ``ValueError`` if neither is
    available or the calibration's image size does not match the recording. ``progress(k, n,
    result)`` is called after each of the ``n`` processed frames (``k`` counts from 0). With
    ``poses`` (frame index -> 4x4 ``T_wc``) nothing is tracked: the frames with a pose are fused
    at it (see the module docstring); ``ValueError`` if no selected frame has one. ``prepare(share, text)`` is
    called while the calibration is checked before the first frame (``ProcessParams.self_calibrate``). Returns the
    report dict (also written as ``report.json``).
    """
    wall0 = time.perf_counter()
    rec_path = Path(rec_path)
    out = Path(out_dir)
    p = params if params is not None else ProcessParams()
    mode_name = p.pipeline.mode
    first_use_imu = bool(p.pipeline.use_imu)  # the first pass's setting, for its pick by motion (below)
    # positioning on targets (module docstring): the frames are fused at poses found before the pass, by a pipeline
    # that tracks nothing (with given poses those are fused, as in any mode)
    dots = mode_name == "dots" and poses is None
    if mode_name == "dots":
        # the near depth (ohs.app.pipeline, "Near depth") stays off here unless asked for ("on"): its "auto" is for
        # the markerless scan
        near = "off" if p.pipeline.near_depth == "auto" else p.pipeline.near_depth
        p = replace(p, pipeline=replace(p.pipeline, mode="markerless", tracking=False, use_imu=False, near_depth=near))
    if poses is not None:
        poses = {int(k): np.asarray(T, dtype=np.float64).reshape(4, 4) for k, T in poses.items()}
        # nothing is tracked: no tracking model and no gyro prior, only the reconstruction
        p = replace(p, pipeline=replace(p.pipeline, tracking=False, use_imu=False))
    if p.pipeline.relock_probation is None and p.pipeline.mode == "markerless" and p.pipeline.tracking:
        # Make mesh: a re-lock no judge confirmed counts for the mesh once it has lasted (ohs.app.pipeline, "A re-lock
        # on probation"); off in every other pipeline (live)
        p = replace(p, pipeline=replace(p.pipeline, relock_probation=True))
    if p.relock_search and p.pipeline.relock_search is None and p.pipeline.mode == "markerless" and p.pipeline.tracking:
        # [process] relock_search: after a long loss the tracking model searches for its place (ohs.track.markerless,
        # "A search after a long loss"); off by default, and in every other pipeline (live)
        p = replace(p, pipeline=replace(p.pipeline, relock_search=True))
    export = _check_export(tuple(p.export))
    if int(p.frame_step) < 1:
        raise ValueError("frame_step must be >= 1")
    motion_deg = float(p.frame_motion_deg)
    if not (math.isfinite(motion_deg) and motion_deg >= 0) or int(p.frame_max_gap) < 1:
        raise ValueError("frame_motion_deg must be >= 0 and frame_max_gap >= 1")
    max_rate = float(p.max_frame_rate)
    if not (math.isfinite(max_rate) and max_rate >= 0):
        raise ValueError("max_frame_rate must be >= 0 (0 = every frame)")
    if p.health and int(p.row_error_every) < 1:
        raise ValueError("row_error_every must be >= 1")
    reader = RecordingReader(rec_path)
    calib_source = "argument"
    if calib is None:
        calib = reader.calibration()
        calib_source = "recording"
    if calib is None:
        raise ValueError(
            f"no calibration for {rec_path}: pass one (e.g. --calib calibration.json) or add calibration.json "
            "to the recording (run the stereo / laser / IMU calibration first)"
        )
    if len(reader) == 0:
        raise ValueError(f"recording {rec_path} has no frames")
    size = reader.meta.get("image_size")
    if not size:
        size = list(reader.frame(0).image_size)
    if tuple(int(v) for v in size) != tuple(int(v) for v in calib.stereo.image_size):
        raise ValueError(
            f"the calibration is for {calib.stereo.image_size[0]}x{calib.stereo.image_size[1]} images but the recording "
            f"has {size[0]}x{size[1]}: use the calibration of this camera mode"
        )
    stored_calib, mending = calib, None
    if poses is not None and (p.self_calibration or {}).get("used"):
        mending = p.self_calibration
        calib = ScannerCalibration.from_dict(mending["calibration"])
    elif poses is None and not dots and p.self_calibrate:
        calib, mending = _mend_calibration(reader, calib, prepare, p.pipeline, p.sheet_check)
    # positioning on targets reads them in laser frames: refused before anything is written
    if dots and not (reader.has_kinds and np.any(reader.kinds() != "both")):
        raise ValueError(f"{rec_path}: {dot_pass.NEEDS_IN_TURN}")
    out_created = not out.exists()  # a refusal found only later removes the folder if this call made it (and it is empty)
    out.mkdir(parents=True, exist_ok=True)

    pipe = FramePipeline(calib, p.pipeline)
    if p.brick_dir and pipe.has_confidence:  # waiting bricks on disk when the memory is short (ProcessParams.brick_dir)
        pipe.markerless.spill_dir = str(p.brick_dir)
    dcache = None
    dcache_off: dict[str, Any] | None = None
    if p.depth_cache_dir and poses is None and not pipe.depth_same_at_given_poses():
        # the passes after this one make another depth (the processor's tracked pass averages with the flip): what this
        # one would keep is never used, so nothing is kept and it costs nothing
        dcache_off = {"on": False, "why": "later passes make another depth"}
    elif p.depth_cache_dir:  # depth kept between passes (module docstring): read and filled by this pass
        try:
            dcache = pipe.depth_cache = DepthCache(p.depth_cache_dir)
        except Exception as e:  # noqa: BLE001 - a cache that cannot start turns itself off: every depth is matched
            log.warning("the depth kept between passes cannot be used (%s): every frame's depth is made", e)
            dcache_off = {"on": False, "why": f"{type(e).__name__}: {e}"}
    spool = None
    keep_depth: dict[str, Any] | None = None
    if p.fine_walls:
        m = pipe.markerless
        if pipe.has_confidence and getattr(m, "dev", None) is not None:
            from ohs.app.fine_walls import SPOOL_DIR, FusedDepthSpool  # noqa: PLC0415

            spool = pipe.fused_spool = FusedDepthSpool(out / SPOOL_DIR, m)
        else:
            keep_depth = {"kept": False, "why": "no_graphics_card"}
            log.info("fine mesh detail on thin walls needs a graphics card: no depth is kept, the mesh stays at its "
                     "mesh detail")
    health = (ScanHealth(pipe, int(p.row_error_every), stored=None if calib is stored_calib else stored_calib)
              if p.health else None)
    imu = reader.imu_arrays()
    order = np.argsort(imu["t_host"], kind="stable")
    imu_t, imu_g, imu_a = imu["t_host"][order], imu["gyro"][order], imu["accel"][order]
    offset = float(calib.imu.time_offset) if calib.imu is not None else 0.0
    j_imu = 0

    stop = len(reader) if p.stop is None else min(int(p.stop), len(reader))
    # frames in turn (module docstring): a recording with kinds of frame other than "both"
    kinds = reader.kinds()
    in_turn = bool(reader.has_kinds) and bool(np.any(kinds != "both"))
    laser_pos: list[int] = []
    turn: dict[str, Any] = {}
    if in_turn:
        span = range(max(0, int(p.start)), stop)
        dot_cand = [i for i in span if kinds[i] in DOT_KINDS]
        las_cand = [i for i in span if kinds[i] == "lasers"]
        if not dot_cand:
            raise ValueError(f"no selected frame of {rec_path} holds the dots: nothing to track")
        t_all = reader.times()
        # the rate cap and the step count the dot frames: 60 frames a second in turn is 30 dot frames a second
        step, rec_fps = effective_frame_step(t_all[np.asarray(dot_cand)], int(p.frame_step),
                                             max_rate if poses is None else 0.0)
        # At given poses the dot frames with a pose are fused (no rate cap again), but the laser frames and their gap
        # limit follow the first pass's rule, so a fuse at its poses uses the laser frames it used.
        laser_step = step if poses is None else effective_frame_step(t_all[np.asarray(dot_cand)], int(p.frame_step),
                                                                     max_rate)[0]
        positions = dot_cand[::step]
        laser_pos = las_cand[::laser_step]
        dt_dot = np.diff(t_all[np.asarray(dot_cand)])
        turn = {"dot_candidates": len(dot_cand), "laser_candidates": len(laser_pos),
                "laser_fps": recorded_frame_rate(t_all[np.asarray(las_cand, dtype=np.int64)]),
                "dot_interval_s": float(np.median(dt_dot)) if len(dt_dot) else None,
                # every recorded frame's (the motion pick's cap counts these)
                "recorded_interval_s": float(np.median(np.diff(t_all[np.asarray(list(span))]))) if len(span) > 1 else 0.0,
                "left_out_kinds": {k: sum(1 for i in span if kinds[i] == k) for k in ("mixed", "dark")}}
        log.info("frames in turn: %d dot frames, %d laser frames, %d mixed and %d dark frames left out",
                 len(dot_cand), len(las_cand), turn["left_out_kinds"]["mixed"], turn["left_out_kinds"]["dark"])
    else:
        # with given poses the frames that have one are fused (they are the first pass's frames): no rate limit
        step, rec_fps = effective_frame_step(reader.times(), int(p.frame_step), max_rate if poses is None else 0.0)
        positions = list(range(max(0, int(p.start)), stop, step))
    if step != int(p.frame_step):
        log.info("the recording has %.1f frames a second: processing every %d. frame (at most %g a second)",
                 rec_fps, step, max_rate)
    cuts = cut_intervals(reader)
    n_laser_cut = 0
    if cuts and laser_pos:  # laser frames inside a cut are left out too
        t_l = reader.times()[np.asarray(laser_pos, dtype=np.int64)]
        inside_l = np.zeros(len(laser_pos), dtype=bool)
        for a, b in cuts:
            inside_l |= (t_l >= a) & (t_l <= b)
        n_laser_cut = int(inside_l.sum())
        laser_pos = [pos for pos, cut in zip(laser_pos, inside_l) if not cut]
    n_cut = 0
    if cuts and positions:
        t_pos = reader.times()[np.asarray(positions, dtype=np.int64)]
        inside = np.zeros(len(positions), dtype=bool)
        for a, b in cuts:
            inside |= (t_pos >= a) & (t_pos <= b)
        n_cut = int(inside.sum())
        # the first frame after a cut starts a new stretch (motion selection restarts its angle there)
        after_cut = {pos for k, pos in enumerate(positions) if not inside[k] and k > 0 and inside[k - 1]}
        positions = [pos for pos, cut in zip(positions, inside) if not cut]
        log.info("skipping %d frames inside %d cut interval(s)", n_cut, len(cuts))
        if not positions:
            raise ValueError(f"every selected frame of {rec_path} lies inside a cut (rewound) interval: nothing to process")
    else:
        after_cut = set()
    selection: dict[str, Any] = {"by": "step"}
    # why frames cannot be picked by motion (None: they can); also says whether the first pass of given poses could
    use_imu = first_use_imu
    why_not = (None if len(imu_t) >= 2 and calib.imu is not None and use_imu else
               "the recording has no IMU samples" if len(imu_t) < 2 else
               "there is no IMU calibration" if calib.imu is None else "the IMU is switched off (use_imu=False)")
    if motion_deg > 0 and poses is not None:
        # the second pass fuses exactly the frames of the first (the ones with a pose): no new pick
        selection = {"by": "given poses", "threshold_deg": motion_deg, "max_gap": int(p.frame_max_gap)}
    elif motion_deg > 0:
        if why_not is not None:
            log.warning("cannot pick frames by motion: %s; processing every %d. frame instead", why_not, step)
            selection = {"by": "step", "threshold_deg": motion_deg, "max_gap": int(p.frame_max_gap),
                         "fallback": why_not}
        else:
            n_cand = len(positions)
            t_cand = reader.times()[np.asarray(positions, dtype=np.int64)]
            positions, why = pick_frames_by_motion(
                positions, t_cand, imu_t, imu_g, threshold_deg=motion_deg, max_gap=int(p.frame_max_gap),
                time_offset=offset, gyro_bias=calib.imu.gyro_bias, restart=after_cut)
            selection = _selection_summary(positions, why, motion_deg, int(p.frame_max_gap))
            log.info("picked %d of %d frames by motion (%.2f deg or a gap of %d): %d by rotation, %d by the cap",
                     len(positions), n_cand, motion_deg, int(p.frame_max_gap), selection["picked_by_rotation"],
                     selection["picked_by_cap"])
            if selection["picked_without_gyro"]:
                log.warning("%d frames were picked because the IMU samples do not cover them (no gyro there)",
                            selection["picked_without_gyro"])
    dot_part: tuple[dict, list[str]] | None = None
    dot_pos = None

    def refuse(msg: str) -> ValueError:
        """Positioning on targets found nothing to fuse: the pass is let go and the result folder removed when this
        call made it and it is still empty (a folder that was there before, or holds anything, is left as it is)."""
        if health is not None:
            health.close()
        pipe.close()
        if out_created and out.is_dir() and not any(out.iterdir()):
            out.rmdir()
        return ValueError(msg)

    if dots:
        # positioning on targets: the laser frames on the targets first, then the dot frames between them
        if not laser_pos:
            raise refuse(f"no selected frame of {rec_path} holds the lasers: no targets to position on")
        t_all = reader.times()
        index_of = reader.indices
        log.info("positioning %d laser frames on the targets", len(laser_pos))
        dot_pos = dot_pass.position_laser_frames(reader.iter_ahead(laser_pos, READ_AHEAD_FRAMES), pipe,
                                                 p.dot_params, p.dot_detector)
        # the usual gap between the selected laser frames: their recorded interval times the step
        las_dt = np.diff(t_all[np.asarray(laser_pos, dtype=np.int64)])
        gap_s = GAP_FACTOR * float(np.median(las_dt)) if len(las_dt) else math.inf
        dot_list = [(int(index_of[q]), float(t_all[q])) for q in positions]
        placed = dot_pass.place_dot_frames(dot_list, dot_pos, cuts=cuts, max_gap_s=gap_s)
        dot_part = dot_pass.dot_report(dot_pos, placed, dot_list, gap_s, p.dot_params, p.dot_detector,
                                       reader.ground_truth_poses())
        poses = {pl.index: pl.T_wc for pl in placed if pl.T_wc is not None}
        lf = dot_part[0]["laser_frames"]
        log.info("positioning on targets: %d of %d laser frames positioned (refused: %s), %d of %d dot frames placed "
                 "between them", lf["positioned"], lf["tracked"], lf["refused"] or "none", len(poses), len(dot_list))
        if not poses:
            raise refuse(f"no dot frame of {rec_path} could be placed between laser frames positioned on targets "
                             f"({lf['positioned']} of {lf['tracked']} laser frames positioned; refused: "
                             f"{lf['refused'] or 'none'}): are there targets in view, and the ring lights on in the "
                             "laser frames?")
    n_unposed = 0
    after_gap: set[int] = set()  # frames after a selected frame without a pose: the near switch forgets its memory there
    if poses is not None:
        index_of = reader.indices
        kept = [pos for pos in positions if int(index_of[pos]) in poses]
        after_gap = {b for a, b in zip(positions, positions[1:]) if int(index_of[a]) not in poses}
        n_unposed = len(positions) - len(kept)
        positions = kept
        if not positions:
            raise ValueError(f"none of the given poses belongs to a selected frame of {rec_path}: nothing to fuse")
        log.info("fusing %d frames at given poses (%d selected frames have none)", len(positions), n_unposed)
    n = len(positions)
    log.info("processing %s: %d of %d frames (%s mode, scale %.2f)", rec_path, n, len(reader), mode_name, p.pipeline.scale)
    rows: list[dict] = []
    traj_rows: list[tuple[int, float, bool, np.ndarray]] = []
    feat_rows: list[tuple[int, float, float]] = []  # frames placed by the feature odometry (features_frames.csv)
    timings: dict[str, list[float]] = {}
    reasons: Counter = Counter()
    n_prior = 0
    imu_votes: dict[str, int] = {}  # the IMU's votes on re-locks: "agrees", "refuses", "none: <why>"
    # the mesh model's pool (ENGINE_PLAN R2-5): the frame at which it first had no room for new surface
    pool_of = getattr(pipe.markerless, "capacity_status", None)
    full_at: int | None = None
    # frames in turn: the laser frames between the dot frames, in recording order
    laser_frames = LaserFrames(pipe, apply_check=bool(p.laser_frame_depth_check)) if in_turn else None
    laser_set = set(laser_pos)
    # positioning on targets: the laser frames were read already (their points are kept), so only the dot frames are
    # read; each laser frame joins the laser frames in recording order before the dot frame after it
    order = positions if dots else sorted(positions + laser_pos) if laser_pos else positions
    known = list(laser_pos) if dots else []
    t_rec = reader.times() if dots else None
    idx_rec = reader.indices if dots else None

    def feed_known(upto: int | None) -> None:
        while known and (upto is None or known[0] < upto):
            q = known.pop(0)
            i = int(idx_rec[q])
            laser_frames.known_frame(i, float(t_rec[q]), dot_pos.points.get(i, {}))

    t_cut = reader.times() if cuts else None  # the near switch forgets its memory across a cut (pipeline "Near depth")
    t_prev_frame: float | None = None
    # The next frame's depth begun while this one is tracked (ProcessParams.depth_ahead). Only in a tracked pass, and
    # never across a frame the loop treats specially (laser-only frames, cuts, a forgotten near switch): there the
    # next frame is made in its own turn.
    ahead_on = bool(p.depth_ahead) and os.environ.get("OHS_MESH_AHEAD") != "0" and poses is None and not cuts

    def begin(pos: int, frame: Any) -> None:
        """In the reader's thread. For the depth kept between passes: a frame's pictures are digested before its turn
        and, in a pass that looks each frame up (not one that begins each depth ahead), its kept depth is read. And
        what its pictures alone decide is begun in the pipeline's helper threads (FramePipeline.prepare)."""
        laser_only = pos in laser_set and not dots  # no depth is made of it
        try:
            if dcache is not None and pipe.depth_estimator is not None and not laser_only:
                digest_once(frame)
                if ahead_on:
                    _frame_digest(frame)
                else:
                    dcache.prefetch(int(frame.index), partial(pipe.kept_depth_keys, frame))
        except Exception as e:  # noqa: BLE001 - done in the frame's own turn, which fails then if it must
            log.debug("a frame's depth could not be looked up ahead (%s)", e)
        try:
            # at given poses with kept depth the first pass kept the near checks too: none is made ahead
            pipe.prepare(frame, lasers=laser_only or not in_turn or kinds[pos] == "both",
                         near=not laser_only and (poses is None or dcache is None))
        except Exception as e:  # noqa: BLE001 - as above
            log.debug("a frame could not be prepared ahead (%s)", e)

    # a thread reads the next frames meanwhile
    frames = reader.iter_ahead(order, READ_AHEAD_FRAMES, begin=begin)
    peeked: list = []
    unread: list[Exception] = []  # why the frame asked for ahead could not be read: raised in that frame's turn
    pairs = zip(order, frames)

    def pairs_peek() -> Iterator:
        while True:
            if peeked:
                yield peeked.pop(0)
                continue
            if unread:  # the reader has ended with it: without this the scan would just seem to end here
                raise unread[0]
            try:
                yield next(pairs)
            except StopIteration:
                return

    def next_frame() -> Any:
        if not peeked:
            if unread:
                return None
            try:
                peeked.append(next(pairs))
            except StopIteration:
                return None
            except Exception as e:  # noqa: BLE001 - the frame before it is finished first
                unread.append(e)
                return None
        npos, nframe = peeked[0]
        if (npos in laser_set and not dots) or npos in after_gap:
            return None
        return nframe

    try:
        k = -1
        for pos, frame in pairs_peek():
            if pos in laser_set and not dots:  # a frame with the laser lines only: its points now, its pose at the end
                laser_frames.laser_frame(frame)
                continue
            if dots:
                feed_known(pos)
            k += 1
            if t_cut is not None:  # a cut (a rewind) since the frame before: this one is no ordinary successor of it
                t_now = float(t_cut[pos])
                if t_prev_frame is not None and any(t_prev_frame <= b < t_now for _, b in cuts):
                    pipe.forget_near()
                t_prev_frame = t_now
            if pos in after_gap:  # the tracked pass forgot it after the untracked frame (pipeline "Near depth")
                pipe.forget_near()
            if pipe.gyro_enabled and j_imu < len(imu_t):
                j_new = int(np.searchsorted(imu_t, frame.t_host - offset + IMU_LOOKAHEAD_S, side="right"))
                if j_new > j_imu:
                    pipe.add_imu_arrays(imu_t[j_imu:j_new], imu_g[j_imu:j_new], imu_a[j_imu:j_new])
                    j_imu = j_new
            # in a frame with the dots only no laser line is looked for (it has none: it could only find false ones)
            kw = {"lasers": kinds[pos] == "both"} if in_turn else {}
            if ahead_on:
                kw["ahead"] = next_frame
            res = pipe.process(frame, **kw) if poses is None else pipe.process(frame, pose=poses[int(frame.index)], **kw)
            if laser_frames is not None:
                laser_frames.dot_frame(res)
            for key, v in res.timings_ms.items():
                timings.setdefault(key, []).append(float(v))
            if not res.track.ok:
                reasons[str(res.track.info.get("reason", "unknown"))] += 1
            n_prior += int(bool(res.track.info.get("gyro_prior", False)))
            if res.track.info.get("imu_judge") is not None:
                v = res.track.info["imu_judge"]
                key = v["vote"] or "none: " + str(v.get("why", "")).split(":")[0]
                imu_votes[key] = imu_votes.get(key, 0) + 1
            rows.append(_frame_row(res))
            if pool_of is not None and full_at is None and pipe.markerless.pool_full:
                full_at = int(res.index)
            if health is not None:
                health.frame(k, res, raw=(frame.left, frame.right))
            traj_rows.append((res.index, res.t, bool(res.track.ok), res.track.T_wc))
            if res.track.ok and res.track.info.get("source") == "features":
                feat_rows.append((res.index, res.t, float(res.track.info.get("features_quality", 0.0))))
            if progress is not None:
                progress(k, n, res)
            if (k + 1) % 25 == 0:
                log.info("  %d / %d frames, %d tracked", k + 1, n, pipe.n_tracked)
        # the scan's start (ohs.app.pipeline, "The scan's start"; off by default): its frames were registered again
        # when it ended, so their poses are taken from the pipeline
        if dots:
            feed_known(None)
        pipe.finish_start()
        pipe.finish_probation()  # a re-lock still on probation at the end is left out (pipeline, "A re-lock on probation")
        pipe.free_near()  # the near search's matcher (graphics-card memory) is not needed after the last frame
        if pipe.start_report is not None:
            traj_rows = [(i, t, ok, T) for (i, _, _, _), (t, T, ok) in zip(traj_rows, pipe.trajectory())]
        probation = pipe.relock_probation
        for q in pipe.probation_dropped:  # frames the probation left out: not tracked frames of the scan
            i, t_q, _, T_q = traj_rows[q]
            traj_rows[q] = (i, t_q, False, T_q)
            rows[q].update(ok=False, reason="relock_unproven", probation="dropped")
            reasons["relock_unproven"] += 1  # with the failures: processed - tracked adds up
        # frames in turn: each laser frame placed between the dot frames' final poses, its points into the cloud
        laser_rows: list = []
        turn_block: dict[str, Any] | None = None
        if laser_frames is not None:
            # the usual gap between dot frames: the first pass's (at given poses its pick by motion and its rate cap
            # are not run again, but they made the gaps between the frames that have a pose)
            by_motion = selection.get("by") == "motion" or (selection.get("by") == "given poses" and why_not is None)
            dot_s = turn["dot_interval_s"]
            max_gap_s = GAP_FACTOR * dot_s * laser_step if dot_s else math.inf  # the step rule, as before
            if dot_s and by_motion:
                # the pick's cap counts recorded frames (pick_frames_by_motion), not dot frames (review 1, pipeline
                # F4). The floor, our addition beyond the finding: never below the step rule's limit, since the
                # picked frames are never closer than the dot frames' own spacing (frame_max_gap 1 in turn would
                # otherwise allow 1.25 dot-frame intervals, tighter than the step rule's 2.5 for the same frames)
                max_gap_s = max(GAP_FACTOR * turn["recorded_interval_s"] * int(p.frame_max_gap), max_gap_s)
            own = None
            if dots:  # each laser frame at its own pose on the targets, or left out with the tracker's reason
                own = {i: (T, why) for i, T, why in zip(dot_pos.index, dot_pos.T_wc, dot_pos.reason)}
            laser_rows, part = laser_frames.finish(traj_rows, cuts, max_gap_s, reader.ground_truth_poses(), own=own)
            if n_laser_cut:
                part["left_out"]["cut"] = part["left_out"].get("cut", 0) + n_laser_cut
            turn_block = {
                "kinds": {kd: int(np.count_nonzero(kinds == kd)) for kd in FRAME_KINDS if np.any(kinds == kd)},
                "dot_frames": {"candidates": turn["dot_candidates"], "processed": n},
                "left_out_kinds": turn["left_out_kinds"],
                "laser_frames": {"candidates": turn["laser_candidates"], "recorded_fps": turn["laser_fps"],
                                 "used": part["used"], "left_out": part["left_out"]},
                **{key: part[key] for key in ("placing", "lasers", "timings_ms", "ground_truth") if key in part},
            }
            log.info("frames in turn: %d of %d laser frames placed between the dot frames (%s left out)",
                     part["used"], turn["laser_candidates"], part["left_out"] or "none")

        report: dict[str, Any] = {
            "recording": str(rec_path),
            "out_dir": str(out),
            "source": reader.meta.get("source"),
            "scene": reader.meta.get("scene"),
            "calibration": calib_source,
            "mode": mode_name,
            "scale": float(p.pipeline.scale),
            "image_size": list(pipe.image_size),
            "frames": {
                "in_recording": len(reader), "processed": n, "tracked": pipe.n_tracked,
                "tracked_fraction": pipe.n_tracked / n if n else 0.0,
                "start": int(p.start), "stop": stop, "step": step, "cut": n_cut, "selection": selection,
                "recorded_fps": rec_fps, "max_frame_rate": max_rate,
                "weak": _weak_summary(rows),
                "with_raw_depth": round(sum(bool(r.get("raw_depth")) for r in rows if r.get("ok"))
                                        / max(sum(bool(r.get("ok")) for r in rows), 1), 3),
                **_source_counts(pipe),
            },
            "cuts": [[a, b] for a, b in cuts],
            "failures": dict(reasons),
            "imu": {"samples": int(len(imu_t)), "gyro_prior": pipe.gyro_enabled, "frames_with_prior": n_prior,
                    **({"judge": {"mode": pipe.params.imu_judge, "on": pipe.imu_judge is not None, "votes": imu_votes}}
                       if pipe.params.imu_judge != "off" else {})},
            "timings_ms": {key: _stats(v) for key, v in timings.items()},
        }
        if probation.get("on"):  # what the probation of unconfirmed re-locks did (whenever it is on)
            report["imu"]["relock_probation"] = probation
        if mending is not None:
            report["self_calibration"] = mending
        if turn_block is not None:
            report["frames_in_turn"] = turn_block
        if poses is not None:
            report["poses"] = "dot_targets" if dots else "given"
            report["frames"]["without_pose"] = n_unposed
        if dots:  # positioning on targets: what it did, and the solved target map
            report["dot_targets"] = dot_part[0]
            tm = out / "dot_targets.json"
            tm.write_text(json.dumps(_jsonable(dot_pass.target_map_json(dot_pos)), indent=1), encoding="utf-8")
        if pipe.start_report is not None:
            report["start"] = pipe.start_report
        if spool is not None:  # the depth kept for the fine pass on thin walls (ProcessParams.fine_walls)
            pipe.fused_spool = None
            keep_depth = spool.close([int(r[0]) for r in traj_rows])
        if keep_depth is not None:
            report["fine_walls_depth"] = keep_depth
        if dcache is not None:  # every frame handed to the writer is kept before the next pass reads
            dcache.flush()
            report["depth_cache"] = dcache.stats()
        elif dcache_off is not None:
            report["depth_cache"] = dcache_off

        # marker map refinement (offline only; nothing was tracked when the poses were given)
        if pipe.markers is not None and poses is None:
            mt = pipe.markers
            ref = mt.refine_map() if mt.initialized else {"rms_mm": None, "n_tags": 0}
            tag_map = {int(i): X.tolist() for i, X in sorted(mt.map.items())}
            (out / "marker_map.json").write_text(json.dumps(_jsonable({
                "dictionary": pipe.marker_params.dictionary, "tag_mm": pipe.marker_params.tag_mm,
                "frame": "world = camera frame C of the map-initialising frame, mm",
                "corners": tag_map, "n_observations": mt.n_observations,
            }), indent=1), encoding="utf-8")
            report["markers"] = {"map_size": len(tag_map), "refine": ref}

        # mesh
        t0 = time.perf_counter()
        method = "tsdf"
        # S: each vertex's standard deviation (mm), L: its independent looks; confidence TSDF only
        V, F, N, S, L = pipe.mesh_with_sigma(with_looks=True)
        if p.poisson:
            from ohs.track.export import poisson_mesh  # noqa: PLC0415 (open3d)

            P, Np = pipe.points()
            if len(P) >= 10:
                V, F, N = poisson_mesh(P, Np, depth=int(p.poisson_depth))
                method = "poisson"
                S = L = None  # Poisson makes new vertices: no confidence for them
            else:
                log.warning("too few TSDF points for Poisson meshing; keeping the marching-cubes mesh")
        n_faces_raw = int(len(F))
        cleaning = None
        if p.clean_min_component > 0 and len(F):
            from ohs.track import export as _export  # noqa: PLC0415

            # a loose piece of KEEP_AREA_MM2 or more is real surface (a ball on a post): kept whatever its share; the
            # constants are read here, so that a study can set them (None: the share alone, as before 2026-11-29)
            V, F, idx, cleaning = _export.clean_scan_mesh(V, F, min_component_fraction=float(p.clean_min_component),
                                                          keep_area_mm2=_export.KEEP_AREA_MM2,
                                                          warn_area_mm2=_export.WARN_AREA_MM2)
            N = N[idx] if N is not None and len(N) else N
            S = S[idx] if S is not None and len(S) else S
            L = L[idx] if L is not None and len(L) else L
        if S is not None:  # sigmas above 50 mm mean "no confidence" and are written as 50 mm
            S = np.minimum(S, np.float32(SIGMA_NONE_MM)).astype(np.float32)
        files: dict[str, str] = {}
        from ohs.track.export import save_mesh  # noqa: PLC0415

        for ext in export:
            path = out / f"mesh.{ext}"
            save_mesh(path, V, F, N if ext != "stl" and N is not None and len(N) == len(V) else None,
                      quality=S if ext == "ply" and S is not None and len(S) == len(V) else None,
                      looks=L if ext == "ply" and L is not None and len(L) == len(V) else None)
            files[f"mesh_{ext}"] = str(path)
        mesh_ms = 1e3 * (time.perf_counter() - t0)
        report["mesh"] = {
            "method": method, "n_vertices": int(len(V)), "n_faces": int(len(F)), "n_faces_before_cleaning": n_faces_raw,
            "voxel_mm": float(pipe.fusion_params.voxel_mm),
            "bbox_mm": [V.min(0).tolist(), V.max(0).tolist()] if len(V) else None,
            "extract_ms": mesh_ms, "empty": len(F) == 0,
            "reconstruction": pipe.recon_status,
            "sigma_mm": sigma_stats(S, V, F),
        }
        if cleaning is not None:  # what the small-piece cleaning removed and kept: nothing goes unsaid
            from ohs.track.export import cleaning_summary  # noqa: PLC0415

            report["mesh"]["cleaning"] = {**cleaning, "summary": cleaning_summary(cleaning)}
        if len(F) == 0:
            log.warning("the fused mesh is empty (no frame was tracked/fused?)")

        # laser cloud
        from ohs.track.export import save_points_ply  # noqa: PLC0415

        cloud = pipe.laser_cloud()
        lp = out / "laser_points.ply"
        laser_pts = cloud.points(float(p.laser_voxel_mm))  # averaged once: written and counted
        log.info("laser cloud: %d raw points -> %d after %s mm voxel averaging", len(cloud), len(laser_pts),
                 p.laser_voxel_mm)
        save_points_ply(lp, laser_pts)
        files["laser_points"] = str(lp)
        _save_lines(out, cloud, lp, files)
        report["lasers"] = {
            "planes": sorted(pipe.planes),
            "n_points_raw": cloud.raw_counts(),
            "n_points_exported": int(len(laser_pts)),
            "voxel_mm": float(p.laser_voxel_mm),
            "frames_with_points": cloud.n_frames,
            # dropped because they disagreed with their frame's dense depth (reflections, glints)
            "n_rejected_by_depth": {name: int(n) for name, n in pipe.laser_rejected.items()},
        }
        if getattr(pipe, "laser_capped", None):
            # a level line's points that would be in the output without the bound of the depth check's tolerance
            # (depth_check_level_mm) and are not with it, in the frames whose points were added (n_rejected_by_depth is
            # of every frame, and of what a later check would have dropped too). Only when there are any: a scan the
            # bound changes nothing in keeps its report as it was
            report["lasers"]["n_rejected_by_level_bound"] = {name: int(n) for name, n in pipe.laser_capped.items()}
        if getattr(pipe, "planes_left_out", None):
            # sheets that cannot measure depth (they pass nearly through a camera centre): no points from them
            report["lasers"]["left_out"] = {name: dict(why) for name, why in pipe.planes_left_out.items()}
            for name, why in pipe.planes_left_out.items():  # what leaving it out cost, once per scan
                log.info("the %s laser was left out (it cannot measure depth): %d points other lasers would have "
                         "taken and %d of its own were dropped where its line could not be told apart",
                         name, int(why.get("n_partner_points_dropped", 0)), int(why.get("n_own_points_dropped", 0)))
        if health is not None:
            try:
                report["health"] = health.block(calib=stored_calib, calib_source=calib_source, meta=reader.meta, rows=rows,
                                                V=V, F=F, N=N, laser_pts=laser_pts, laser_voxel_mm=float(p.laser_voxel_mm))
            except Exception as exc:  # noqa: BLE001 - a measurement must not cost the scan
                log.warning("the calibration health block failed: %s", exc, exc_info=True)
                report["health"] = {"version": HEALTH_VERSION, "error": str(exc)}

        tp = out / "trajectory.csv"
        write_trajectory(tp, traj_rows)
        files["trajectory"] = str(tp)
        if laser_frames is not None:  # frames in turn: the placed poses of the laser frames used, in the same rows
            lt = out / "laser_trajectory.csv"
            write_trajectory(lt, laser_rows)
            files["laser_trajectory"] = str(lt)
        if feat_rows:  # only when there are such frames: a normal scan's files stay as they were
            fp = out / "features_frames.csv"
            with open(fp, "w", newline="", encoding="utf-8") as fh:
                fh.write("index,t,features_quality\n")
                fh.writelines(f"{int(i)},{t:.6f},{q:.3f}\n" for i, t, q in feat_rows)
            files["features_frames"] = str(fp)

        # the path's check for a slide (module docstring): it reads the tracked path only, and warns
        report["warnings"] = list(dot_part[1]) if dots else []
        if cleaning is not None:  # a piece of some size was cleaned away: it may have been a small part
            from ohs.track.export import cleaning_warning  # noqa: PLC0415

            cw = cleaning_warning(cleaning)
            if cw:
                report["warnings"].append(cw)
        pw = probation_warning(probation)  # frames left out where tracking found its place again only briefly
        if pw:
            report["warnings"].append(pw)
        fw = features_warning(pipe)
        if fw:
            report["warnings"].append(fw)
        for w in report["warnings"]:
            log.warning("%s", w)
        report["path_check"] = None
        if poses is None or dots:
            try:
                cpu_path = (getattr(getattr(pipe, "depth_estimator", None), "backend", None) == "cpu"
                            and getattr(pipe, "model_backend", None) == "open3d")
                report["path_check"] = check_path(traj_rows, cpu_path=cpu_path)
            except Exception as exc:  # noqa: BLE001 - a check must not cost the scan
                log.warning("the camera path's check failed: %s", exc, exc_info=True)
            if (report["path_check"] or {}).get("warning"):
                report["warnings"].append(report["path_check"]["warning"])
                log.warning("%s", report["path_check"]["warning"])
        # the mesh model's pool (ENGINE_PLAN R2-5): None for a model that keeps no such status (Open3D's)
        report["mesh_capacity"] = None
        if pool_of is not None:
            cap = {**pool_of(), "first_refused_frame": full_at}
            report["mesh_capacity"] = cap
            if cap["full"]:
                report["warnings"].append(pool_full_warning(cap))
                log.warning("%s", report["warnings"][-1])

        gt = reader.ground_truth_poses()
        if gt:
            report["ground_truth"] = trajectory_errors(gt, [(i, T, ok) for i, _, ok, T in traj_rows])

        report["params"] = {
            "pipeline": {"mode": p.pipeline.mode, "scale": p.pipeline.scale, "use_imu": p.pipeline.use_imu,
                         "use_lasers": p.pipeline.use_lasers, "integrate_depth": p.pipeline.integrate_depth},
            "depth": asdict(pipe.depth_params), "laser": asdict(pipe.laser_params),
            # depth nearer than the matcher's cut (ohs.app.pipeline, "Near depth"): the setting, whether it was on, the
            # effective near limit and how many frames were searched down to it
            "near_depth": {"setting": p.pipeline.near_depth, **pipe.near_report()},
            # the reconstruction model's settings, as before the search after a long loss (which only the tracking
            # model can run: params.pipeline.relock_search_every below)
            "fusion": {k: v for k, v in asdict(pipe.fusion_params).items() if k != "relock_search_every"},
            # the mesh model, and how deep behind a surface it takes an observation in full (None: the truncation)
            "reconstruction": {"model": pipe.recon_status, "thin_walls": p.pipeline.thin_walls,
                               "back_mm": pipe.thin_walls_mm,
                               "opposite_mm": pipe.opposite_mm},
            "tracking": ({"model": "dot targets in the laser frames (ohs.app.dot_pass)"} if dots
                         else {"model": "none: fused at the given poses"} if poses is not None
                         else {"model": "separate (filtered depth)", "filter_px": pipe.track_filter_px,
                               "voxel_mm": pipe.track_fusion_params.voxel_mm,
                               "trunc_mm": getattr(pipe.tracker, "trunc_mm", None),
                               # the GPU model: established voxels take nothing from deeper than this behind a surface
                               "back_mm": getattr(pipe.tracker, "back_mm", None),
                               "gyro_sigma_deg": pipe.track_fusion_params.gyro_sigma_deg,
                               # a detailed part: from this frame on, raw depth where the filter drops it
                               "detailed_part_from_frame": getattr(pipe.tracker, "detail_frame", None)}
                         if pipe.dual_model else {"model": "reconstruction TSDF (raw depth)"}
                         if p.pipeline.mode == "markerless" else {"model": "markers"}),
            "markers": asdict(pipe.marker_params) if pipe.markers is not None else None,
            "frame_step": p.frame_step, "export": list(export), "poisson": p.poisson,
            "clean_min_component": p.clean_min_component,
        }
        if probation.get("on"):  # the switch (PipelineParams.relock_probation), recorded only when it is on
            report["params"]["pipeline"]["relock_probation"] = True
        # the search after a long loss as the tracking model ran it (PipelineParams.relock_search; only the tracking
        # model's settings have it), recorded only when it is on, and what it did over the scan
        every = getattr(getattr(pipe.tracker, "params", None), "relock_search_every", None)
        if every:
            report["params"]["pipeline"]["relock_search_every"] = int(every)
            report["relock_search"] = dict(getattr(pipe.tracker, "search_counts", None) or {})
        # where the work ran (M3): the GPU or the CPU, per stage
        de = getattr(pipe, "depth_estimator", None)
        # ... and every GPU stage that failed during the scan, at the frame it failed on (REVIEW F7)
        gpu_dev = getattr(de, "gpu_failed_device", None)
        fallbacks = [fb for r in rows for fb in fallback_entries(r.get("gpu_fallback"), r["index"], gpu_dev,
                                                                 r.get("gpu_fallback_profile"))]
        report["params"]["compute"] = {
            "depth": getattr(de, "backend", None), "depth_device": getattr(de, "device", None),
            "tracking_model": getattr(pipe, "model_backend", None), "tracking_device": getattr(pipe, "model_device", None),
            "fallbacks": fallbacks,
        }
        for fb in fallbacks:
            if fb["stage"] == "depth":
                report["warnings"].append(matcher_fallback_warning(fb))
                log.warning("%s", report["warnings"][-1])
        if isinstance(report.get("health"), dict) and "error" not in report["health"]:
            # what this scan alone says of its calibration (FEATURE_PLAN H3): it warns, it never stops the scan
            try:
                from ohs.calib import health as calib_health  # noqa: PLC0415

                report["health_status"] = calib_health.scan_status(
                    report["health"], tracking_model=report["params"]["compute"]["tracking_model"],
                    lines=calib_health.lines_of_report(report), frames=report["frames"]["processed"],
                    cpu_path=calib_health.cpu_path_case(report),
                    # Make mesh corrected the calibration: the status says so itself (and reads the height mismatch
                    # that was corrected as "Check recommended" under 0.6 px)
                    mended=bool(mending is not None and mending["used"] and mending.get("lines_mended", True)))
            except Exception as exc:  # noqa: BLE001 - a status must not cost the scan
                log.warning("the calibration status of the scan failed: %s", exc, exc_info=True)
        report["per_frame"] = rows
        if dots:
            files["dot_targets"] = str(out / "dot_targets.json")
        files["report"] = str(out / "report.json")
        report["files"] = files
        report["wall_time_s"] = time.perf_counter() - wall0
        report = _jsonable(report)
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    finally:
        frames.close()  # ends the reader thread, also after an error or a cancelled job
        if health is not None:
            health.close()
        pipe.close()
        if dcache is not None:  # writer and helpers end (a bounded wait); the files stay for the run's next pass
            dcache.close()
    fr = report["frames"]
    log.info("processed %d frames (%d tracked, %.0f %%) in %.1f s -> %s", fr["processed"], fr["tracked"],
             100.0 * fr["tracked_fraction"], report["wall_time_s"], out)
    return report
