"""The whole calibration from a recording made while moving slowly over the board (the "sweep").

The steps of :mod:`ohs.app.calib_flow` take views the person chose, each held still. Here the person records and
moves; this module sorts out the pictures. It chooses, judges and says what is missing; the solving is the steps' own
(:func:`ohs.calib.stereo.calibrate_stereo`, :func:`ohs.app.calib_flow.lasers_from_recording`,
:func:`ohs.calib.imu.calibrate_imu_camera`), and so are the limits a result is good by.

    scan = scan_recording(folder, spec)                          # one look through the recording: corners, no pictures kept
    result = solve_sweep([scan], spec, in_use=calibration)       # cameras, then lasers with them, then the motion sensor
    result.ok, result.missing                                    # good, or what to record next, most important first
    result = solve_sweep([scan, scan_recording(more, spec)], spec, in_use=calibration)     # 20 more seconds

**1. Looking** (:func:`scan_recording`). :data:`LOOK_HZ` frames a second are looked at, in time slots; in a recording
whose light changes from frame to frame each slot goes to the light looked at least so far. In each the board's corners
are found in both raw pictures and kept; the picture is let go. A look is refused, and counted under its reason
(:data:`REFUSED`), when it cannot be used: frames never looked at are counted too, so the counts add up to the recording.

Too fast means blurred, and blur is measured, at the corners (:func:`edge_width`): a look may be :data:`BLUR_PX` wider than
the recording's own slow looks, the blur the Lasers step's speed rule allows at its exposure. The speed rule itself says why
(``too_fast`` or ``blurred``) and still decides for the lasers. On the real camera in room light the exposure is so short that
the corners fit as well at 700 px a second as at 50 (seven recordings), so refusing by speed would throw away nearly every
picture for nothing; and a fixed width refuses pictures held still when the light is poor or the focus soft.

**2. Choosing** (:func:`choose_views`). One view after the other, always the one that adds most: cells of the 8 x 8 grid
of each picture that few views reach yet, and a distance and tilt direction few views have; never two within
:data:`MIN_GAP_S`; a tie goes to the slower one, then the earlier one. No chance is involved. Distance and tilt need a
lens: a first solve on views chosen by their cells alone gives it (never the calibration in use, so the result does not
depend on it). The cameras are made of unlit looks when those lack nothing, or no more than all looks together
(:func:`_camera_looks`): a laser line pulls the corners it crosses, but places never seen are worse.

**3. Solving.** Cameras from the chosen views; then the lasers with the new cameras, a few stray views left out
(:func:`_lasers`); then the motion sensor from all recordings on one time axis (:func:`_imu`).

**4. Judging.** The recording is cut into stretches of :data:`STRETCH_S`, dealt to :data:`GROUPS` groups in turn. Each
group is judged by a solve that saw neither it nor the :data:`BESIDE_S` next to it (neighbouring frames are near copies, so
single frames kept out would prove nothing). The calibration in use is judged on the same views. The spread of the
group solves gives the error bar of focal length, baseline and the rest (jackknife). Board length is judged by
distance; it is blind to the focal length (across the picture a length is pixels x baseline / disparity), so the
length in depth of tilted views is given beside it (:func:`judge_cameras`). The groups mix the times, so an angle between
the cameras that moved while recording hides from them: the board length is also told by the quarters of each recording
(:func:`_quarters`).

**5. What is missing**: a list of ``{"part", "what", ...}`` in order of importance, empty when, and only when, the result
is good. ``part``: ``cameras``, ``lasers``, ``imu``. ``have`` / ``want`` where a number says it. ``what``:

* ``again``: this part's pictures disagree with each other or with a limit although nothing is missing, and more of them
  do not mend that: record anew instead of adding. ``why``: the reasons (the part's ``why``, those that call for it),
  ``where``: the laser (lasers), ``recordings``: the ones to leave out (their places among the scans), None when that cannot be
  told (then all). ``moved_during``: the cameras moved against each other while recording, or the board is bent by 1 mm
  or more. Three reasons ask for something else first: ``swapped`` (exchange the two cameras), ``cannot_measure``
  (turn that laser: its sheet passes through a camera), ``worse_than_in_use`` (is the board flat? else keep the
  one in use).
* ``board`` (not in both pictures), ``slower``, ``more`` (views), ``tilt`` (``where`` the printed face points), ``place``
  (``where`` [column, row] of the 3 x 3 regions, ``picture``), ``distance`` (``where`` near / middle / far).
* ``laser`` (``where`` its name, ``distance`` near / middle / far, or None: no plane at all, or not from the white margin).
* ``sensor`` (the motion sensor gave no or too few readings: is it connected?), ``still``, ``turning`` (``where`` the camera
  axis turned about least, or None: about any).

Reports are plain JSON-serialisable dicts. Nothing here writes a calibration.
"""
from __future__ import annotations

import logging
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from ohs.app import calib_flow as flow
from ohs.calib import laser_planes as lpn
from ohs.calib import stereo as stereo_mod
from ohs.calib.board import CharucoSpec, board_corner_points, detect_charuco, estimate_board_pose
from ohs.calib.imu import MIN_EXCITATION, STATIC_CAM_RATE, calibrate_imu_camera, find_static_segment
from ohs.geometry import rotation_angle_deg
from ohs.io.recording import RecordingReader
from ohs.types import ImuCalibration, ScannerCalibration, StereoCalibration
from ohs.vision.laser import LINE_NAMES

__all__ = ["CamerasMoved", "SweepView", "SweepScan", "SweepResult", "REFUSED", "scan_recording", "solve_sweep", "choose_views",
           "missing_views", "judge_cameras", "compare_cameras", "check_same_setup", "place_views", "coverage",
           "tell_speed", "refuse_blurred"]

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, float], None]

# --------------------------------------------------------------------------- limits
# Taken over from where they are set; the engine does not import the server or the tools, a test keeps each the same.
STEADY_PX = 24.0  # ohs.server.calib_guide.LASER_STEADY_PX: pixels (at 1280 px width) in STEADY_S at most
STEADY_S = 0.25  # calib_guide.LASER_STEADY_S
SPEED_FLOOR_PX = 1.5  # calib_guide.SPEED_FLOOR_PX: two looks may always differ by this
MAX_EDGE_PX = 4.0  # tools/lasers_from_recording.MAX_EDGE_PX: the corners' median edge width at 1280 px, always allowed
DISTANCE_BINS = (300.0, 400.0)  # calib_guide.DISTANCE_BINS["stereo"]: near < a <= middle < b <= far
LASER_DISTANCE_BINS = (220.0, 380.0)  # calib_guide.DISTANCE_BINS["lasers"]
LASER_COVER_MM = (250.0, 360.0)  # calib_guide.LASER_COVER_MM: a laser needs a view nearer and one from the other on
LASER_FLAT_DEG = 15.0  # calib_guide.FLAT_DEG
ROWS_PX = 0.3  # ohs.server.calib_results.RECT_DV_PX: left/right height mismatch
SCALE_PCT = 0.5  # calib_results.RECT_SCALE_PCT: the board's length
LASER_FIT_MM = 0.15  # the Lasers step's "good" (calib_results._lasers)
MIN_CORNERS = 8  # calib_flow.stereo_from_recording min_corners
# New here; the reasons are beside each.
BLUR_PX = 1.5  # edges this much wider than the slow looks' own: STEADY_PX / STEADY_S x 15.6 ms, the Lasers step's exposure
MIN_SLOW = 10  # slow looks needed to know how wide this camera's sharp edges are in this light; else MAX_EDGE_PX
SMEAR_S = 0.2  # a look without the board this close to one too fast: three looks at LOOK_HZ
LOOK_HZ = 15.0  # 4 of 60 frames: more are near copies; the motion sensor's solver compares poses 0.1 s apart
CHOSEN_VIEWS = 60  # calib_flow.stereo_from_recording max_views
LASER_VIEWS = 60  # per light (all lasers together, or each laser lit alone); from 30 two sheets of a family were mixed up once
LASER_END_LOOKS = 40  # looks at a laser's missing end tried besides the chosen ones
MIN_GAP_S = 0.2  # two chosen views are at least this far apart in time
STRETCH_S = 5.0
MIN_STRETCHES = 8
GROUPS = 4
BESIDE_S = 0.5
MIN_TILTED = 2  # views tilted each way (at least GOOD_TILT_DEG): one alone may be a bad one
MIN_AT_DISTANCE = 3  # views near, in the middle, far
MIN_BIN_VIEWS = 3  # kept-out views a distance needs before its board length is judged
DEPTH_PAIR_MM = 30.0  # corner pairs this far apart in depth measure the length in depth
OFTEN = 1.0 / 3.0  # this share of the looks too fast (without the board): said, when something is missing
MIN_TURN_S = 5.0  # seconds of turning the motion sensor needs
MAX_JUDGED = 40  # kept-out views judged per group, evenly spread (the judge fits a pose to each)
SLOT_SPARE = 0.1  # of a time slot (7 ms): rounded or late times keep their slot, and under a quarter: frames at 60 a second too
# The cameras moved against each other. A sideways turn of 0.05 deg between two recordings reads 0.64 to 0.69 % of board
# length, 0.10 deg 1.32 to 1.37 %; sound pairs at most 0.04 % (made up) and 0.18 % (halves of the seven real ones); the
# rows do not see it. (0.4: under the board length's own 0.5, twice what a sound pair reads.)
MOVED_LENGTH_PCT = 0.4
# ... inside one recording, over its quarters: jumps of 0.05 / 0.10 deg range over 0.57 / 1.16 %, a creep of 0.10 deg 0.52;
# sound ones 0.02 (made up), the seven real ones at most 0.18. (A creep of 0.05 deg, 0.24, stays unseen.)
QUARTERS_PCT = 0.3
MIN_TOLD = 8  # views a recording or a quarter needs before its rows and length are compared with another's
SCATTERS = 2.0  # "worse than the calibration in use": by more than two standard errors of the difference (compare_cameras)
FAST_SHARE = 0.5  # the lasers: most of the lit looks moved too fast
MAX_OFFSET_S = 0.2  # calibrate_imu_camera's own
MIN_SAMPLES = 200  # motion sensor readings the solver needs (calibrate_imu_camera)
CLOCK_GAP_S = 1.0  # between two recordings on the motion sensor's one time axis: more than the solver takes for one run
IMU_EDGE_S = 0.2  # poses this close to an end of a recording's readings are not used: the time offset may be that large

#: why a frame was not used for the cameras or the lasers (:attr:`SweepScan.refused`)
REFUSED = ("not_looked_at", "no_time", "unreadable", "projector_on", "no_board", "one_picture_only", "too_few_corners",
           "too_fast", "blurred")
LOOKED_AT = REFUSED[4:]  # the ones a look was refused for
TILTS = ("left", "right", "up", "down")
DISTANCES = ("near", "middle", "far")
NINTHS = tuple((c, r) for r in range(3) for c in range(3))
GRID = stereo_mod.COVERAGE_GRID
_NO_UV, _NO_IDS = np.zeros((0, 2), np.float32), np.zeros(0, np.int32)


class CamerasMoved(ValueError):
    """The cameras moved against each other between the recordings: they cannot be solved together, a new one is needed."""


@dataclass
class SweepView:
    """One look: the board's corners in both raw pictures of one frame."""

    rec: int  # which recording (its place among the scans)
    pos: int  # the frame's place in the recording
    index: int
    t: float
    light: str  # "none", "lasers" (all of them) or the one laser lit
    ul: np.ndarray
    il: np.ndarray
    ur: np.ndarray
    ir: np.ndarray
    speed_px_s: float | None = None  # at 1280 px width, the faster picture, from the look before or to the one after
    slow: bool | None = None  # the Lasers step's speed rule; None: no look beside it to tell
    edge_px: float | None = None  # the wider of the two pictures' edges at the corners
    refused: str | None = None
    distance_mm: float | None = None  # from here on: place_views
    tilt_deg: float | None = None
    face: np.ndarray | None = None  # the printed face's direction in the left camera

    @property
    def corners_l(self) -> np.ndarray:  # the names the guide's coverage functions read
        return self.ul

    @property
    def corners_r(self) -> np.ndarray:
        return self.ur


@dataclass
class SweepScan:
    """What one look through a recording leaves (:func:`scan_recording`)."""

    path: str
    size: tuple[int, int]
    meta: dict
    views: list[SweepView]
    refused: dict[str, int]
    frames: int
    imu: dict[str, np.ndarray]
    seconds: float  # the time it took
    imu_dropped: int = 0  # motion sensor readings without a time or a number
    without: tuple[str, ...] = ()  # parts this recording is not used for ("lasers": its lit looks were no good; its cameras' are)

    @property
    def good(self) -> list[SweepView]:
        return [v for v in self.views if v.refused is None]

    @property
    def duration_s(self) -> float:
        return float(self.views[-1].t - self.views[0].t) if len(self.views) > 1 else 0.0

    def imu_arrays(self) -> dict[str, np.ndarray]:
        return self.imu


@dataclass
class SweepResult:
    """``calibration``: what could be solved (None without cameras; lasers and motion sensor only when solved here).
    ``ok``: every part asked for is good and nothing is missing. ``report``: ``cameras`` / ``lasers`` / ``imu`` (each
    with ``ok`` and ``why``), ``in_use`` (was it compared, else why not), ``frames``, ``seconds``."""

    calibration: ScannerCalibration | None
    ok: bool
    missing: list[dict]
    report: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- 1. looking
def _lights(reader: RecordingReader) -> list[str | None]:
    """What light each frame holds: ``none``, ``lasers``, one laser's name, or None (the projector's dots are on, which
    hide the board's corners)."""
    meta = reader.meta
    em = meta.get("emitters")
    dots = bool(em[2]) if em is not None and len(em) > 2 else bool(meta.get("dots", False))
    lines = any(em[:2]) if em else bool(meta.get("lines", False))
    lit = {int(k): str(v["laser"]) for k, v in (meta.get("lit") or {}).items()}
    out: list[str | None] = []
    for index, kind in zip(reader.indices, reader.kinds()):
        if int(index) in lit:
            out.append(lit[int(index)])
        elif reader.has_kinds and kind != "both":
            out.append({"dark": "none", "lasers": "lasers"}.get(str(kind)))
        else:
            out.append(None if dots else "lasers" if lines else "none")
    return out


def _slots(t: np.ndarray, lights: Sequence[str | None], hz: float) -> list[int]:
    """The frames to look at: one per time slot of ``1 / hz`` s, of the light looked at least so far. Every frame when the
    camera gives no more than that: slots a hair longer or shorter than its own steps would lose some."""
    out: list[int] = []
    seen: Counter = Counter()
    if len(t) > 1 and float(np.median(np.diff(t))) * hz >= 1.0 - SLOT_SPARE:
        slot = np.arange(len(t))
    else:
        slot = np.floor((t - t[0]) * hz + SLOT_SPARE).astype(np.int64) if len(t) else np.zeros(0, np.int64)
    k = 0
    while k < len(t):
        end = k
        while end < len(t) and slot[end] == slot[k]:
            end += 1
        cand = [i for i in range(k, end) if lights[i] is not None]
        if cand:
            best = min(cand, key=lambda i: (seen[lights[i]], i))
            seen[lights[best]] += 1
            out.append(best)
        k = end
    return out


def edge_width(img: np.ndarray, corners: np.ndarray) -> float | None:
    """The median edge width (px at 1280 px width) at the board's corners: contrast over the steepest slope, across the
    columns and across the rows, the wider of the two (``tools/lasers_from_recording.edge_width``, the same number). A
    sharp edge reads about 2; blur of ``b`` px adds about ``b``."""
    s = img.shape[1] / 1280.0
    r = max(4, int(round(7 * s)))
    out = []
    for u, v in np.asarray(corners, np.float64).reshape(-1, 2):
        x, y = int(round(u)), int(round(v))
        if x - r < 1 or y - r < 1 or x + r >= img.shape[1] - 1 or y + r >= img.shape[0] - 1:
            continue
        g = img[y - r - 1:y + r + 2, x - r - 1:x + r + 2].astype(np.float32)
        p = g[1:-1, 1:-1]
        lo, hi = np.percentile(p, (5, 95))
        if hi - lo <= 20:
            continue
        sx = float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]).max()) / 8.0
        sy = float(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]).max()) / 8.0
        if min(sx, sy) > 0:
            out.append(float(hi - lo) / min(sx, sy) / s)
    return float(np.median(out)) if out else None


def _moved(ua: np.ndarray, ia: np.ndarray, ub: np.ndarray, ib: np.ndarray) -> float | None:
    """How far the corners moved (90th percentile, px), as the guide measures it; None with under 4 in common."""
    common, a, b = np.intersect1d(ia, ib, return_indices=True)
    if len(common) < 4:
        return None
    return float(np.percentile(np.linalg.norm(ub[b].astype(np.float64) - ua[a], axis=1), 90))


def _speed(a: SweepView | None, b: SweepView | None, width: int) -> tuple[bool | None, float | None]:
    """``(slow enough, px/s at 1280 px)`` from look ``a`` to ``b``, the faster picture; None when it cannot be told."""
    if a is None or b is None or not 0.0 < b.t - a.t <= STEADY_S:
        return None, None
    s, dt = width / 1280.0, b.t - a.t
    moves = [m for m in (_moved(a.ul, a.il, b.ul, b.il), _moved(a.ur, a.ir, b.ur, b.ir)) if m is not None]
    if not moves:
        return None, None
    m = max(moves)
    return m <= max(SPEED_FLOOR_PX * s, STEADY_PX * s * dt / STEADY_S), m / s / dt


def common_corners(v: SweepView) -> int:
    return int(len(np.intersect1d(v.il, v.ir)))


def _shows(v: SweepView, spec: CharucoSpec) -> str | None:
    """Why this look's corners cannot be used, or None."""
    nl, nr = len(v.il), len(v.ir)
    if nl < 4 and nr < 4:
        return "no_board"
    if (nl >= MIN_CORNERS) != (nr >= MIN_CORNERS):
        return "one_picture_only"
    return "too_few_corners" if stereo_mod._usable(np.intersect1d(v.il, v.ir), spec, MIN_CORNERS) is not None else None


def scan_recording(rec_path: str | Path, spec: CharucoSpec, *, rec: int = 0, hz: float = LOOK_HZ,
                   progress: ProgressFn | None = None) -> SweepScan:
    """Look through a recording once (module docstring, 1). Only corners are kept: about 4 kB a look. ``rec``: the
    recording's place among those solved together (:func:`solve_sweep` sets it anyway)."""
    start = time.perf_counter()
    reader = flow._reader(rec_path)
    size = flow._image_size(reader)
    t = reader.times()
    lights = _lights(reader)
    timed = np.flatnonzero(np.isfinite(t))
    looks = [int(timed[k]) for k in _slots(t[timed], [lights[i] for i in timed], hz)]
    refused: Counter = Counter(dict.fromkeys(REFUSED, 0))
    refused["no_time"] = len(t) - len(timed)
    refused["projector_on"] = sum(lights[i] is None for i in timed)
    refused["not_looked_at"] = len(timed) - len(looks) - refused["projector_on"]
    views: list[SweepView] = []

    def read(pos: int) -> Any:
        try:
            return reader.frame(pos)
        except (OSError, ValueError) as e:
            log.warning("frame %d of %s cannot be read: %s", pos, reader.path, e)
            return None

    with ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(1) as disk:
        ahead: deque = deque()
        todo = iter(looks)
        for k in range(len(looks)):
            while len(ahead) < 3 and (pos := next(todo, None)) is not None:
                ahead.append((pos, disk.submit(read, pos)))
            pos, job = ahead.popleft()
            frame = job.result()
            if frame is None or frame.image_size != size:
                refused["unreadable"] += 1
                continue
            right = pool.submit(detect_charuco, frame.right, spec)
            (ul, il), (ur, ir) = detect_charuco(frame.left, spec), right.result()
            v = SweepView(rec, pos, int(frame.index), float(t[pos]), str(lights[pos]), ul, il, ur, ir)
            v.refused = _shows(v, spec)
            if v.refused is None:
                edges = [edge_width(im, uv) for im, uv in ((frame.left, ul), (frame.right, ur))]
                v.edge_px = max((e for e in edges if e is not None), default=None)
            views.append(v)
            if progress is not None:
                progress("look", (k + 1) / len(looks))
    for a, v, b in zip([None, *views[:-1]], views, [*views[1:], None]):
        tell_speed(a, v, b, size[0])
    refuse_blurred(views)
    refused.update(v.refused for v in views if v.refused is not None)
    imu = reader.imu_arrays()
    told = np.isfinite(imu["t_host"]) & np.isfinite(imu["gyro"]).all(axis=1)
    scan = SweepScan(str(reader.path), size, reader.meta, views, dict(refused), len(t), {k: a[told] for k, a in imu.items()},
                     time.perf_counter() - start, int((~told).sum()))
    log.info("sweep %s: %d of %d looks can be used (%s), %.0f s", reader.path, len(scan.good), len(looks),
             ", ".join(f"{k} {n}" for k, n in refused.items() if n), scan.seconds)
    return scan


def tell_speed(a: SweepView | None, v: SweepView, b: SweepView | None, width: int) -> None:
    """``v.slow`` and ``v.speed_px_s`` from the looks before and after it (None: there is none)."""
    told = [x for x in (_speed(a, v, width), _speed(v, b, width)) if x[0] is not None]
    if told:
        v.slow, v.speed_px_s = all(ok for ok, _ in told), max(speed for _, speed in told)


def refuse_blurred(views: Sequence[SweepView]) -> None:
    """Refuse the looks whose corners are smeared (module docstring, 1); ``views``: one recording's, in time order, each with
    what its corners say (:func:`_shows`) as ``refused``."""
    still = [v.edge_px for v in views if v.refused is None and v.slow and v.edge_px is not None]
    limit = max(MAX_EDGE_PX, float(np.median(still)) + BLUR_PX) if len(still) >= MIN_SLOW else MAX_EDGE_PX
    for v in views:
        if v.refused is None and (v.edge_px is None or v.edge_px > limit):
            v.refused = "too_fast" if v.slow is False else "blurred"
    smeared = np.array([v.t for v in views if v.refused == "too_fast"])
    for v in views:  # a board not found beside smeared looks was lost in the smear, not out of view
        if v.refused in ("no_board", "one_picture_only", "too_few_corners") and len(smeared):
            if np.abs(smeared - v.t).min() <= SMEAR_S:
                v.refused = "too_fast"


# --------------------------------------------------------------------------- 2. choosing
def _cells(uv: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The cells (of ``GRID * GRID``, row by row) with a corner."""
    c = np.clip(np.floor(uv / np.asarray(size, np.float64) * GRID), 0, GRID - 1).astype(np.int64)
    return np.unique(c[:, 1] * GRID + c[:, 0])


def _tilt_name(v: SweepView, flat_deg: float) -> str:
    """``flat``, or where the printed face points (the guide's ``tilt_bin``)."""
    if v.face is None or v.tilt_deg is None or v.tilt_deg < flat_deg:
        return "flat"
    fx, fy = float(v.face[0]), float(v.face[1])
    return ("right" if fx > 0 else "left") if abs(fx) >= abs(fy) else ("down" if fy > 0 else "up")


def _distance_name(mm: float, bins: tuple[float, float]) -> str:
    return "near" if mm < bins[0] else "middle" if mm < bins[1] else "far"


def place_views(views: Sequence[SweepView], spec: CharucoSpec, K: np.ndarray, D: np.ndarray | None = None) -> None:
    """Distance, tilt and the face's direction of each view, from its left picture with this lens."""
    w, h = spec.size_mm
    for v in views:
        ok, T = estimate_board_pose(v.ul, v.il, spec, K, D) if len(v.il) >= MIN_CORNERS else (False, None)
        if not ok or T is None:
            v.distance_mm = v.tilt_deg = v.face = None
            continue
        v.distance_mm = float(np.linalg.norm(T[:3, :3] @ np.array([w / 2, h / 2, 0.0]) + T[:3, 3]))
        v.tilt_deg = float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), 0.0, 1.0))))
        v.face = -T[:3, 2]


def choose_views(views: Sequence[SweepView], n: int, size: tuple[int, int], *,
                 bins: tuple[float, float] = DISTANCE_BINS, flat_deg: float = stereo_mod.GOOD_TILT_DEG) -> list[SweepView]:
    """At most ``n`` of ``views``, spread over the places of both pictures, distances and tilts (module docstring, 2),
    in time order."""
    views = sorted(views, key=lambda v: (v.rec, v.pos))
    if not views:
        return []
    cells = np.zeros((len(views), 2 * GRID * GRID))
    pose = np.zeros(len(views), np.int64)
    for k, v in enumerate(views):
        cells[k, _cells(v.ul, size)] = 1.0
        cells[k, GRID * GRID + _cells(v.ur, size)] = 1.0
        if v.distance_mm is not None:
            pose[k] = 1 + 5 * DISTANCES.index(_distance_name(v.distance_mm, bins)) + ("flat", *TILTS).index(_tilt_name(v, flat_deg))
    # a board fills about a quarter of a picture: 32 cells of both pictures weigh as much as a new distance and tilt
    speed = np.array([v.speed_px_s or 0.0 for v in views]) / (STEADY_PX / STEADY_S)
    t = np.array([v.t for v in views])
    rec = np.array([v.rec for v in views])
    n_cell, n_pose = np.zeros(2 * GRID * GRID), np.zeros(16)
    free = np.ones(len(views), bool)
    chosen: list[int] = []
    while len(chosen) < n and free.any():
        gain = cells @ (1.0 / (1.0 + n_cell)) / 32.0 + (pose > 0) / (1.0 + n_pose[pose]) - 1e-3 * speed
        gain[~free] = -np.inf
        k = int(np.argmax(np.round(gain, 9)))
        chosen.append(k)
        n_cell += cells[k]
        n_pose[pose[k]] += 1
        free &= (rec != rec[k]) | (np.abs(t - t[k]) >= MIN_GAP_S)
    return [views[k] for k in sorted(chosen)]


# --------------------------------------------------------------------------- 5. what the views lack
def coverage(views: Sequence[SweepView], size: tuple[int, int]) -> dict:
    """What the views show: ``cells`` (views per 8 x 8 cell, per picture), ``share`` of the cells reached, ``ninths``
    (the share in each of the 3 x 3 regions, by "column,row"), views per ``distance`` and ``tilt``, ``max_tilt_deg``."""
    out: dict = {"views": len(views), "cells": {}, "share": {}, "ninths": {}}
    centre = np.minimum((np.arange(GRID) + 0.5) / GRID * 3, 2).astype(int)
    row, col = np.divmod(np.arange(GRID * GRID), GRID)
    for name, pick in (("left", lambda v: v.ul), ("right", lambda v: v.ur)):
        n = np.zeros(GRID * GRID, np.int64)
        for v in views:
            n[_cells(pick(v), size)] += 1
        out["cells"][name] = n.tolist()
        out["share"][name] = float((n > 0).mean())
        out["ninths"][name] = {f"{c},{r}": float((n[(centre[col] == c) & (centre[row] == r)] > 0).mean()) for c, r in NINTHS}
    known = [v for v in views if v.distance_mm is not None]
    d = Counter(_distance_name(v.distance_mm, DISTANCE_BINS) for v in known)
    t = Counter(_tilt_name(v, stereo_mod.GOOD_TILT_DEG) for v in known)
    out["distance"] = {k: int(d[k]) for k in DISTANCES}
    out["tilt"] = {k: int(t[k]) for k in ("flat", *TILTS)}
    out["max_tilt_deg"] = float(max((v.tilt_deg for v in known), default=0.0))
    return out


def missing_views(cov: dict, looks: Counter | dict | None = None) -> list[dict]:
    """What the cameras still need (module docstring, 5), from :func:`coverage`; cheap enough for every live frame.
    ``looks``: the refusals so far with ``"good"``, to say what kept the pictures from being used."""
    out: list[dict] = []
    if cov["views"] < stereo_mod.GOOD_VIEWS:
        out.append({"what": "more", "have": cov["views"], "want": stereo_mod.GOOD_VIEWS})
    for way in sorted(TILTS, key=lambda k: cov["tilt"][k]):
        if cov["tilt"][way] < MIN_TILTED:
            out.append({"what": "tilt", "where": way, "have": cov["tilt"][way], "want": MIN_TILTED})
    want = stereo_mod.GOOD_COVERAGE
    places = [(share, p != "left", NINTHS.index((int(k[0]), int(k[2]))), p, [int(k[0]), int(k[2])])
              for p, ninths in cov["ninths"].items() for k, share in ninths.items() if share < want]
    out += [{"what": "place", "where": where, "picture": p, "have": round(share, 2), "want": want}
            for share, _, _, p, where in sorted(places)]
    for name in sorted(DISTANCES, key=lambda k: cov["distance"][k]):
        if cov["distance"][name] < MIN_AT_DISTANCE:
            out.append({"what": "distance", "where": name, "have": cov["distance"][name], "want": MIN_AT_DISTANCE})
    if out and looks:
        out = _hindered(looks) + out
    return [{"part": "cameras", **m} for m in out]


def _hindered(looks: Counter | dict) -> list[dict]:
    """What kept many of the pictures from being used, the board away or cut off, or moving too fast: each that cost more
    than :data:`OFTEN` of them, or the worse one when only the two together did. The worse first."""
    n = max(1, sum(looks.get(k, 0) for k in ("good", *LOOKED_AT)))
    fast = (looks.get("too_fast", 0) + looks.get("blurred", 0)) / n
    away = sum(looks.get(k, 0) for k in ("no_board", "one_picture_only", "too_few_corners")) / n
    causes = sorted(((away, "board"), (fast, "slower")), reverse=True)
    named = [c for c in causes if c[0] > OFTEN] or (causes[:1] if away + fast > OFTEN else [])
    return [{"what": what, "have": round(share, 2), "want": round(OFTEN, 2)} for share, what in named]


# --------------------------------------------------------------------------- 4. judging
def _groups(scans: Sequence[SweepScan]) -> Callable[[SweepView], tuple[int, bool]]:
    """``view -> (group, near another group's stretch)`` (module docstring, 4)."""
    cut = []
    first = 0
    for s in scans:
        t0 = s.views[0].t if s.views else 0.0
        n = max(MIN_STRETCHES, int(round(s.duration_s / STRETCH_S)))
        cut.append((t0, max(s.duration_s, 1e-6) / n, n, first))
        first += n

    def of(v: SweepView) -> tuple[int, bool]:
        t0, length, n, offset = cut[v.rec]
        x = (v.t - t0) / length
        k = min(int(x), n - 1)
        edge = min(x - k if k > 0 else np.inf, k + 1 - x if k < n - 1 else np.inf) * length
        return (offset + k) % GROUPS, bool(edge < BESIDE_S)

    return of


def _evenly(items: Sequence, n: int) -> list:
    return flow._thin(list(items), n) if items else []


def judge_cameras(calib: StereoCalibration, views: Sequence[SweepView], spec: CharucoSpec) -> dict:
    """How well ``calib`` explains views it was not made from, per view (arrays under ``per_view``) and in all.

    The board's pose is fitted to both rectified pictures at once; ``fit_px`` is what is left (raw pixels; corners over
    max(1 px, 4 x median) left out, as the pose code does). ``rows_px`` and the board length ``length_pct`` are
    :func:`~ohs.calib.stereo.rectification_check`'s (mean |dv| of the corners in both pictures; median measured over
    printed corner distance), here per view, so that they can be told by distance (``by_distance``; ``length_worst_pct``:
    the worst distance with :data:`MIN_BIN_VIEWS` views). ``across_pct`` / ``depth_pct``: the lengths across the picture
    and in depth apart, over the views tilted :data:`~ohs.calib.stereo.GOOD_TILT_DEG` or more:
    ``printed^2 = a across^2 + b depth^2`` over the corner pairs :data:`DEPTH_PAIR_MM` or more apart in depth."""
    obj = board_corner_points(spec)
    K = calib.K_rect
    f, c, B, cx2 = K[0, 0], K[:2, 2], calib.baseline, calib.P2[0, 2]
    raw = float(calib.K1[0, 0] / f)
    rows: list[dict] = []
    AtA, Atb = np.zeros((2, 2)), np.zeros(2)
    n_pairs = 0
    for v in views:
        both, a, b = np.intersect1d(v.il, v.ir, return_indices=True)
        if len(both) < MIN_CORNERS:
            continue
        und = [cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), Kc, Dc, R=R, P=P,
                                   criteria=stereo_mod._UNDISTORT_CRITERIA).reshape(-1, 2)
               for uv, Kc, Dc, R, P in ((v.ul, calib.K1, calib.D1, calib.R1, calib.P1),
                                        (v.ur, calib.K2, calib.D2, calib.R2, calib.P2))]
        ok, T = estimate_board_pose(und[0], v.il, spec, K, None)
        if not ok or T is None:
            continue
        X = np.concatenate([obj[v.il], obj[v.ir]])
        uv = np.concatenate([und[0], und[1] - [cx2 - c[0], 0.0]]) - c
        off = np.concatenate([np.zeros(len(v.il)), np.full(len(v.ir), B)])
        T, err = _fit_both(X, uv, off, f, T)
        keep = err <= max(1.0, 4.0 * float(np.median(err)))
        rl, rr = und[0][a], und[1][b]
        dv = rl[:, 1] - rr[:, 1]
        disp = (rl[:, 0] - c[0]) - (rr[:, 0] - cx2)
        length = np.nan
        if (disp > 1e-3).all():
            Z = f * B / disp
            P = np.stack([(rl[:, 0] - c[0]) * Z / f, (0.5 * (rl[:, 1] + rr[:, 1]) - c[1]) * Z / f, Z], axis=1)
            Pb = obj[both]
            i, j = np.triu_indices(len(P), k=1)
            true = np.linalg.norm(Pb[i] - Pb[j], axis=1)
            far = true >= 2.0 * spec.square_mm
            if far.any():
                length = float(np.median(np.linalg.norm(P[i[far]] - P[j[far]], axis=1) / true[far]))
            tilt = float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), 0.0, 1.0))))
            if tilt >= stereo_mod.GOOD_TILT_DEG:
                fine = keep[:len(v.il)][a] & keep[len(v.il):][b]
                z = Pb @ T[2, :3]
                use = fine[i] & fine[j] & (np.abs(z[i] - z[j]) >= DEPTH_PAIR_MM)
                if use.any():
                    d2 = (P[i[use]] - P[j[use]]) ** 2
                    A = np.stack([d2[:, 0] + d2[:, 1], d2[:, 2]], axis=1) / true[use, None] ** 2
                    AtA += A.T @ A / len(A)
                    Atb += A.sum(axis=0) / len(A)
                    n_pairs += 1
        w, h = spec.size_mm
        rows.append({"fit": raw * float(np.sqrt(np.mean(err[keep] ** 2))), "rows": float(np.mean(np.abs(dv))),
                     "dv": float(np.mean(dv)), "length": 100.0 * (length - 1.0),
                     "distance": float(np.linalg.norm(T[:3, :3] @ np.array([w / 2, h / 2, 0.0]) + T[:3, 3])),
                     "tilt": float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), 0.0, 1.0))))})
    per = {k: np.array([r[k] for r in rows]) for k in ("fit", "rows", "dv", "length", "distance", "tilt")}
    return _summary(per, AtA, Atb, n_pairs)


def _summary(per: dict, AtA: np.ndarray, Atb: np.ndarray, n_pairs: int) -> dict:
    out: dict = {"views": int(len(per["fit"])), "per_view": per, "pairs": (AtA, Atb, n_pairs)}
    if not out["views"]:
        return out
    by = {}
    for name in DISTANCES:
        m = np.array([_distance_name(d, DISTANCE_BINS) == name for d in per["distance"]]) & np.isfinite(per["length"])
        if m.any():
            x = per["length"][m]
            by[name] = {"views": int(m.sum()), "length_pct": float(np.median(x)), "scatter_pct": float(np.std(x)),
                        "fit_px": float(np.median(per["fit"][m])), "rows_px": float(np.median(per["rows"][m]))}
    enough = [abs(b["length_pct"]) for b in by.values() if b["views"] >= MIN_BIN_VIEWS]
    out.update(fit_px=float(np.median(per["fit"])), rows_px=float(np.median(per["rows"])),
               rows_mean_px=float(np.mean(per["rows"])), dv_px=float(np.median(per["dv"])), by_distance=by,
               length_worst_pct=max(enough) if enough else None)
    if n_pairs >= MIN_BIN_VIEWS:
        a, b = np.linalg.solve(AtA, Atb)
        if a > 0 and b > 0:
            out.update(across_pct=float(100.0 * (a ** -0.5 - 1.0)), depth_pct=float(100.0 * (b ** -0.5 - 1.0)), tilted_views=n_pairs)
    return out


def _pool(parts: Sequence[dict]) -> dict:
    """One judgement from several (the groups')."""
    parts = [p for p in parts if p["views"]]
    if not parts:
        return {"views": 0}
    per = {k: np.concatenate([p["per_view"][k] for p in parts]) for k in parts[0]["per_view"]}
    return _summary(per, sum(p["pairs"][0] for p in parts), sum(p["pairs"][1] for p in parts), sum(p["pairs"][2] for p in parts))


def _plain(judged: dict) -> dict:
    return {k: v for k, v in judged.items() if k not in ("per_view", "pairs")}


def _fit_both(X: np.ndarray, uv: np.ndarray, off: np.ndarray, f: float, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The board pose that fits the corners of both rectified pictures (``off``: the camera's place along x), and each
    corner's error (px). Gauss-Newton with a soft weight, from the left picture's pose."""
    R, t = T[:3, :3].copy(), T[:3, 3].copy()

    def errors(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Y = X @ R.T + t
        return f * np.stack([(Y[:, 0] - off) / Y[:, 2], Y[:, 1] / Y[:, 2]], axis=1) - uv, Y

    for _ in range(12):
        r, Y = errors(R, t)
        e = np.linalg.norm(r, axis=1)
        w = 1.0 / np.sqrt(1.0 + (e / max(1.0, 2.0 * float(np.median(e)))) ** 2)
        z = Y[:, 2]
        o = np.zeros(len(z))
        Jx = f * np.stack([1 / z, o, -(Y[:, 0] - off) / z ** 2], axis=1)
        Jy = f * np.stack([o, 1 / z, -Y[:, 1] / z ** 2], axis=1)
        q = Y - t
        J = np.concatenate([np.hstack([np.cross(q, Jx), Jx]), np.hstack([np.cross(q, Jy), Jy])])
        ww = np.concatenate([w, w])
        step = np.linalg.lstsq(J * ww[:, None], -np.concatenate([r[:, 0], r[:, 1]]) * ww, rcond=None)[0]
        R = cv2.Rodrigues(step[:3])[0] @ R
        t = t + step[3:]
        if np.linalg.norm(step[:3]) < 1e-9 and np.linalg.norm(step[3:]) < 1e-6:
            break
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out, np.linalg.norm(errors(R, t)[0], axis=1)


def _scatter(values: Sequence[float]) -> float:
    """The standard error of a number from its values with one group left out in turn (jackknife)."""
    x = np.asarray(values, np.float64)
    return float(np.sqrt((len(x) - 1) / len(x) * np.sum((x - x.mean()) ** 2))) if len(x) > 1 else 0.0


COMPARED = ("fit_px", "rows_px", "length_worst_pct")


def compare_cameras(new: Sequence[dict], old: Sequence[dict]) -> dict:
    """``new`` against ``old``, each a list of :func:`judge_cameras`, the k-th of both on the same views (the groups'): per
    number both values, ``scatter``, and ``worse``: the numbers in which the new one is worse by more than that.

    ``scatter`` is :data:`SCATTERS` standard errors of the DIFFERENCE between the two, from leaving out one group of
    pictures in turn: the same pictures in both, so what makes a picture hard for both does not count. With one group there
    is none (0)."""
    def values(skip: int | None) -> tuple[dict, dict]:
        a, b = (_pool([p for g, p in enumerate(parts) if g != skip]) for parts in (new, old))
        return a, b

    a, b = values(None)
    keys = [k for k in COMPARED if a.get(k) is not None and b.get(k) is not None]
    left_out = [values(g) for g in range(len(new))] if len(new) > 1 else []
    scatter = {k: SCATTERS * _scatter([x[k] - y[k] for x, y in left_out if x.get(k) is not None and y.get(k) is not None])
               for k in keys}
    return {"new": {k: a[k] for k in keys}, "in_use": {k: b[k] for k in keys}, "scatter": scatter,
            "worse": [k for k in keys if a[k] - b[k] > scatter[k]]}


def _quarters(calib: StereoCalibration, scans: Sequence[SweepScan], views: Sequence[SweepView], spec: CharucoSpec) -> list[dict]:
    """The board length (signed, %, median over the views) in each quarter of each recording's time, and the ``range`` over
    them: an angle between the cameras that moved while recording shows there (:data:`QUARTERS_PCT`). None: too few views."""
    out = []
    for r, s in enumerate(scans):
        t0, quarter = (s.views[0].t if s.views else 0.0), max(s.duration_s, 1e-6) / 4.0
        lengths: list[float | None] = []
        for q in range(4):
            mine = [v for v in views if v.rec == r and min(int((v.t - t0) / quarter), 3) == q]
            lengths.append(_length(judge_cameras(calib, _evenly(mine, MAX_JUDGED), spec)))
        told = [x for x in lengths if x is not None]
        out.append({"recording": r, "length_pct": lengths, "range_pct": max(told) - min(told) if told else 0.0})
    return out


def _length(judged: dict) -> float | None:
    """The signed median board length (%) over the judged views; None with fewer than :data:`MIN_TOLD`."""
    if not judged["views"]:
        return None
    x = judged["per_view"]["length"]
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) >= MIN_TOLD else None


# --------------------------------------------------------------------------- 3. solving
class _Pictures:
    """The chosen views' ``(left, right)`` pictures, read one at a time as the solver goes through them."""

    def __init__(self, scans: Sequence[SweepScan], views: Sequence[SweepView]) -> None:
        self.readers = {r: RecordingReader(scans[r].path) for r in sorted({v.rec for v in views})}
        self.views = list(views)

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        f = self.readers[self.views[k].rec].frame(self.views[k].pos)  # an IndexError ends an iteration
        return f.left, f.right


def _solve(scans: Sequence[SweepScan], views: Sequence[SweepView], spec: CharucoSpec) -> tuple[StereoCalibration, dict]:
    return stereo_mod.calibrate_stereo(_Pictures(scans, views), spec, scans[0].size, min_corners=MIN_CORNERS)


def _numbers(c: StereoCalibration) -> dict[str, float]:
    ang = np.degrees(cv2.Rodrigues(np.asarray(c.R, np.float64))[0].ravel())
    out = {"fx_left": c.K1[0, 0], "fy_left": c.K1[1, 1], "cx_left": c.K1[0, 2], "cy_left": c.K1[1, 2],
           "fx_right": c.K2[0, 0], "fy_right": c.K2[1, 1], "cx_right": c.K2[0, 2], "cy_right": c.K2[1, 2],
           "baseline_mm": np.linalg.norm(c.T), "angle_x_deg": ang[0], "angle_y_deg": ang[1], "angle_z_deg": ang[2]}
    return {k: float(v) for k, v in out.items()}


def _error_bars(solves: Sequence[StereoCalibration]) -> dict[str, float]:
    """Jackknife over the group solves."""
    rows = [_numbers(c) for c in solves]
    if len(rows) < 2:
        return {}
    return {k: _scatter([r[k] for r in rows]) for k in rows[0]}


def _camera_looks(scans: Sequence[SweepScan], every: list[SweepView], spec: CharucoSpec,
                  n: int) -> tuple[list[SweepView], StereoCalibration]:
    """The looks the cameras are made of, and a first lens (the looks' distance and tilt are then told with it).

    The unlit ones when they lack nothing, or no more than all looks together; else all. (Unlit ones filled up with the
    lit ones that show what those lack were tried on three simulated sweeps cut in seven ways: focal length off by 0.018 %
    against 0.015 with all looks, rows by 0.015 px against 0.013.)"""
    size = scans[0].size

    def first(looks: list[SweepView]) -> StereoCalibration:
        for v in every:
            v.distance_mm = v.tilt_deg = v.face = None  # chosen by their cells alone: no lens known yet
        lens = _solve(scans, choose_views(looks, min(30, n), size), spec)[0]
        place_views([v for s in scans for v in s.views], spec, lens.K1, lens.D1)
        return lens

    def lacks(looks: list[SweepView]) -> int:
        return len(missing_views(coverage(choose_views(looks, n, size), size)))

    dark = [v for v in every if v.light == "none"]
    if len(dark) < stereo_mod.GOOD_VIEWS or len(dark) == len(every):
        return every, first(every)
    try:
        lens = first(dark)
        if lacks(dark) == 0:
            return dark, lens
    except (ValueError, cv2.error):
        return every, first(every)
    lens = first(every)  # both told with the same lens: one from a few unlit looks at one place may be far off
    return (dark, first(dark)) if lacks(dark) <= lacks(every) else (every, lens)


def _camera_faults(calib: StereoCalibration, solved: dict, judged: dict, solves: int, bars: dict, numbers: dict,
                   quarters: Sequence[dict], against: dict | None) -> list[str]:
    """The limits these cameras are over (``why``)."""
    why = []
    if float(np.asarray(calib.T).reshape(3)[0]) > 0:
        why.append("swapped")
    if any(q["range_pct"] >= QUARTERS_PCT for q in quarters):
        why.append("moved_during")
    if not solved["quality_ok"]:
        why.append("solve")
    if solves < GROUPS or not judged["views"] or judged["length_worst_pct"] is None:
        why.append("not_judged")
    if judged["views"]:
        if judged["fit_px"] >= stereo_mod.GOOD_RMS_PX:
            why.append("fit")
        if judged["rows_mean_px"] >= ROWS_PX:
            why.append("rows")
        if judged["length_worst_pct"] is not None and judged["length_worst_pct"] >= SCALE_PCT:
            why.append("length")
    if any(100.0 * bars[k] / numbers[k] >= SCALE_PCT for k in ("fx_left", "fy_left", "fx_right", "fy_right", "baseline_mm") if k in bars):
        why.append("loose")
    if against is not None and len(against["worse"]) == len(COMPARED):
        # on the same pictures, in every number. A bent board does not show here (sag of 1 mm, focal length 1.8 % off): its
        # rows and length read worse, but the solve bends with it and the fit does not
        why.append("worse_than_in_use")
    return why


def _again(part: str, why: Sequence[str], recordings: list[int] | None = None, where: str | None = None) -> dict:
    return {"part": part, "what": "again", "why": list(why), "where": where, "recordings": recordings}


def _camera_advice(why: Sequence[str], missing: list[dict], quarters: Sequence[dict], have: int) -> list[dict]:
    """``missing`` with what the faults call for (module docstring, 5): never nothing when there is a fault."""
    never = [w for w in why if w in ("swapped", "moved_during")]  # more pictures never mend these: first
    if never:
        moved = [q["recording"] for q in quarters if q["range_pct"] >= QUARTERS_PCT]
        return [_again("cameras", never, moved if never == ["moved_during"] else None), *missing]
    if missing or not why:
        return missing
    over = [w for w in why if w not in ("loose", "not_judged")]
    if over:
        return [_again("cameras", over)]
    return [{"part": "cameras", "what": "more", "have": have, "want": None}]  # nothing in particular: more of everything


def _cameras(scans: Sequence[SweepScan], spec: CharucoSpec, in_use: StereoCalibration | None, n_views: int,
             tell: Callable[[float], None]) -> tuple[StereoCalibration | None, dict, list[dict], Callable]:
    size = scans[0].size
    every = [v for s in scans for v in s.good]
    looks = Counter({"good": len(every)})
    for s in scans:
        looks.update(s.refused)
    group = _groups(scans)
    rep: dict = {"present": True, "ok": False, "why": []}

    def lacking(views: Sequence[SweepView]) -> list[dict]:
        rep["coverage"] = coverage(views, size)
        return missing_views(rep["coverage"], looks)

    try:
        good, _ = _camera_looks(scans, every, spec, n_views)
        chosen = choose_views(good, n_views, size)
        calib, solved = _solve(scans, chosen, spec)
    except (ValueError, cv2.error) as e:
        place_views(every, spec, _nominal_K(size))
        missing = lacking(choose_views(every, n_views, size))
        rep.update(why=["not_solved", *(["missing"] if missing else [])], error=str(e))
        return None, rep, missing or [_again("cameras", ["not_solved"])], group
    tell(0.3)
    rep.update(solve=solved, chosen=[[v.rec, v.index] for v in chosen], numbers=_numbers(calib), candidates=len(good),
               unlit_only=all(v.light == "none" for v in good), quarters=_quarters(calib, scans, good, spec))
    missing = lacking(chosen)

    new, old, solves = [], [], []
    for g in range(GROUPS):
        kept = _evenly([v for v in good if group(v)[0] == g], MAX_JUDGED)
        rest = [v for v in good if group(v)[0] != g and not group(v)[1]]
        try:
            c, _ = _solve(scans, choose_views(rest, n_views, size), spec)
        except (ValueError, cv2.error) as e:
            log.info("sweep: group %d cannot be judged: %s", g, e)
            continue
        solves.append(c)
        new.append(judge_cameras(c, kept, spec))
        if in_use is not None:
            old.append(judge_cameras(in_use, kept, spec))
        tell(0.3 + 0.7 * (g + 1) / GROUPS)
    judged = _pool(new)
    rep.update(kept_out=_plain(judged), groups=len(solves), error_bars=_error_bars(solves))
    if in_use is not None:
        o = _pool(old)
        rep["in_use"] = _plain(o)
        if judged["views"] and o["views"]:
            rep["against_in_use"] = compare_cameras(new, old)
    why = _camera_faults(calib, solved, judged, len(solves), rep["error_bars"], rep["numbers"], rep["quarters"],
                         rep.get("against_in_use"))
    if len(scans) > 1:
        rows = [_plain(judge_cameras(calib, _evenly([v for v in good if v.rec == r], MAX_JUDGED), spec)) for r in range(len(scans))]
        rep["by_recording"] = rows
    if missing:
        why.append("missing")
    rep.update(why=why, ok=not why)
    return calib, rep, _camera_advice(why, missing, rep["quarters"], len(chosen)), group


def _nominal_K(size: tuple[int, int]) -> np.ndarray:
    f = 720.0 * size[0] / 1280.0  # the 83 deg lens (ARCHITECTURE.md section 7), as the guide starts with
    return np.array([[f, 0.0, (size[0] - 1) / 2.0], [0.0, f, (size[1] - 1) / 2.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- lasers
def _fits(o: dict) -> bool:
    """Did this view's points stay on the laser's sheet (``calib_results._fits``)?"""
    n, k = int(o.get("n_points") or 0), int(o.get("n_inliers") or 0)
    return k >= lpn.MIN_POINTS_PER_OBS and k >= lpn.VIEW_OFF_INLIERS * n


def _pixels(P: np.ndarray, K: np.ndarray) -> np.ndarray:
    return P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def _observe(scans: Sequence[SweepScan], views: Sequence[SweepView], calib: ScannerCalibration, spec: CharucoSpec,
             names: Sequence[str], paper: str) -> tuple[list, list[dict], np.ndarray, list[SweepView]]:
    """The laser observations of ``views`` (all recordings), and the view of each."""
    obs, rows, of = [], [], []
    K = calib.stereo.K_rect
    for r, s in enumerate(scans):
        mine = [v for v in views if v.rec == r]
        if not mine:
            continue
        o, per, K = flow.laser_observations_from_recording(s.path, calib, spec, names=names, paper=paper,
                                                           positions=[v.pos for v in mine])
        by_index = {v.index: v for v in mine}
        obs += o
        rows += per
        of += [by_index[p["index"]] for p in per if p["board"]]
    return obs, rows, K, of


def _without(o: lpn.LaserBoardObservation, K: np.ndarray, planes: dict, name: str) -> lpn.LaserBoardObservation:
    """The view without laser ``name``'s points: its family's, those nearest to its sheet when the family has several."""
    family = lpn.line_family(name)
    mates = [n for n in planes if lpn.line_family(n) == family]
    n_board, d_board = lpn._board_plane(np.asarray(o.T_cb, np.float64))
    lines = dict(o.line_uv)
    for key, uv in o.line_uv.items():
        if lpn.line_family(key) == family:
            uv = np.asarray(uv, np.float64).reshape(-1, 2)
            if len(uv) and len(mates) > 1 and o.lit is None:
                P = lpn.ray_plane_intersect(lpn.pixels_to_rays(uv, K), n_board, d_board)
                lines[key] = uv[lpn._nearest(P, [(planes[n].normal, planes[n].d) for n in mates]) != mates.index(name)]
            else:
                lines[key] = uv[:0]
    return replace(o, line_uv=lines)


def _fit_lasers(path: str, calib: ScannerCalibration, spec: CharucoSpec, names: Sequence[str], paper: str, obs: list,
                rows: list[dict], K: np.ndarray) -> tuple[dict, dict, list, dict]:
    """``(planes, report, the views, stray)``. The Lasers step's own fit; then the views whose points lie mostly off a
    laser's sheet (``views_off``: a reflection, another light) lose that laser's line and it is fitted again, as long as
    they are fewer than the share from which the solver says that the views disagree. (The step names such a view and the
    person takes it out; here nobody chose the views, and more pictures would never push one out.) ``stray``: per laser
    ``left_out`` views ``of`` all that show its line."""
    stray: dict[str, dict] = {}
    for last in (False, False, True):
        planes, solved = flow.lasers_from_recording(path, calib, spec, names=names, paper=paper, observed=(obs, [dict(r) for r in rows], K))
        found = False
        for n in planes:
            e = solved["lasers"].get(n) or {}
            off, before = e.get("views_off") or [], (stray.get(n) or {}).get("left_out", 0)
            of = len(e.get("per_observation") or []) + before
            if off and not last and before + len(off) < lpn.CHECK_VIEWS_OFF_SHARE * of:
                stray[n] = {"left_out": before + len(off), "of": of}
                obs = [_without(o, K, planes, n) if i in off else o for i, o in enumerate(obs)]
                found = True
        if not found:
            break
    solved.pop("per_frame", None)
    return planes, solved, obs, stray


#: faults of a laser that more views can mend: too few in a group, a depth not held from near to far
LASER_MORE = {"not_judged", "depth"}


def _laser_advice(name: str, why: Sequence[str]) -> list[dict]:
    """What a laser that lacks no view needs for its faults (module docstring, 5): never nothing when there is one."""
    if "not_on_margin" in why:
        return [{"part": "lasers", "what": "laser", "where": name, "distance": None}]
    over = [w for w in why if w not in LASER_MORE]
    if over:
        return [_again("lasers", over, where=name)]
    return [{"part": "lasers", "what": "laser", "where": name, "distance": end} for end in ("near", "far")] if why else []


def _too_fast(scans: Sequence[SweepScan]) -> list[dict]:
    """``slower`` for the lasers when most of the lit looks that show the board were not slow. Sharp corners are enough for
    the cameras, but a laser line and the corners beside it are read at the lasers' longer exposure (:func:`_speed`)."""
    lit = [v for s in scans if "lasers" not in s.without for v in s.views if v.light != "none" and v.refused in (None, "too_fast", "blurred")]
    share = 1.0 - sum(v.refused is None and bool(v.slow) for v in lit) / max(1, len(lit))
    return [{"part": "lasers", "what": "slower", "have": round(share, 2), "want": FAST_SHARE}] if lit and share > FAST_SHARE else []


def _lasers(scans: Sequence[SweepScan], stereo: StereoCalibration, spec: CharucoSpec, names: Sequence[str], paper: str,
            in_use: ScannerCalibration | None, group: Callable) -> tuple[dict, dict, list[dict]]:
    size = scans[0].size
    lit = [v for s in scans if "lasers" not in s.without for v in s.good if v.light != "none" and v.slow]
    chosen: list[SweepView] = []
    for light in sorted({v.light for v in lit}):
        chosen += choose_views([v for v in lit if v.light == light], LASER_VIEWS, size, bins=LASER_DISTANCE_BINS,
                               flat_deg=LASER_FLAT_DEG)
    chosen.sort(key=lambda v: (v.rec, v.pos))
    out = _lasers_from(scans, chosen, stereo, spec, names, paper, in_use, group)
    # the choice spreads over places, distances and tilts and does not know which laser's line a look shows: one end of one laser
    # may have been recorded and not be among them. Before it is asked for again, the other looks at that end are tried
    lo, hi = LASER_COVER_MM
    ends = {m["distance"] for m in out[2] if m["what"] == "laser"}
    taken = {id(v) for v in chosen}
    more: list[SweepView] = []
    for end, there in (("near", lambda mm: mm < lo), ("far", lambda mm: mm >= hi)):
        if end in ends or None in ends:  # None: no plane at all
            more += _evenly([v for v in lit if id(v) not in taken and v.distance_mm is not None and there(v.distance_mm)], LASER_END_LOOKS)
    if more:
        again = _lasers_from(scans, chosen + more, stereo, spec, names, paper, in_use, group)
        if len(again[2]) < len(out[2]) and len(again[1]["why"]) <= len(out[1]["why"]):
            log.info("sweep: %d more looks showed a laser's end that the choice had left out", len(more))
            return again
    return out


def _lasers_from(scans: Sequence[SweepScan], chosen: list[SweepView], stereo: StereoCalibration, spec: CharucoSpec, names: Sequence[str],
                 paper: str, in_use: ScannerCalibration | None, group: Callable) -> tuple[dict, dict, list[dict]]:
    rep: dict = {"present": True, "ok": False, "why": [], "chosen": [[v.rec, v.index] for v in chosen]}
    calib = ScannerCalibration(stereo=stereo, lasers={}, imu=None)
    obs, rows, K, of = _observe(scans, chosen, calib, spec, names, paper)
    if not obs:
        rep["why"] = ["not_solved", "missing"]
        return {}, rep, _too_fast(scans) + [{"part": "lasers", "what": "laser", "where": n, "distance": None} for n in names]
    planes, solved, obs, rep["stray_views"] = _fit_lasers(scans[0].path, calib, spec, names, paper, obs, rows, K)
    rep["solve"] = solved
    missing: list[dict] = []
    faults: dict[str, list[str]] = {n: [] for n in planes}
    lo, hi = LASER_COVER_MM
    for n in names:
        e = solved["lasers"].get(n) or {}
        if n not in planes:
            missing.append({"part": "lasers", "what": "laser", "where": n, "distance": None})
            continue
        z = [float(o["distance_mm"]) for o in e.get("per_observation") or [] if _fits(o) and o.get("distance_mm") is not None]
        missing += [{"part": "lasers", "what": "laser", "where": n, "distance": end}
                    for end, seen in (("near", any(x < lo for x in z)), ("far", any(x >= hi for x in z))) if not seen]
        if len(z) < lpn.DEPTH_MIN_VIEWS:
            missing.append({"part": "lasers", "what": "laser", "where": n, "distance": "middle"})
        faults[n] += (e.get("check") or {}).get("why") or []
        if (e.get("sheet") or {}).get("measures") == "cannot":
            faults[n].append("cannot_measure")
        if solved["region_used"].get(n) != "margin":
            faults[n].append("not_on_margin")
    # Which line is which laser's is told once, by the sheets of all views: a group's fewer views may not tell two sheets of a
    # family apart, which says nothing about the sheets.
    mine = [replace(o, line_uv={n: _pixels(P, K) for n, P in lpn.points_by_laser(o, K, planes, "margin").items()}) for o in obs]
    of_group = [group(v) for v in of]
    old, K_old, old_of = [], K, []
    if in_use is not None and in_use.lasers:
        old, _, K_old, old_views = _observe(scans, chosen, in_use, spec, tuple(in_use.lasers), paper)
        old_of = [group(v)[0] for v in old_views]
    kept: dict[str, list[tuple[float, int]]] = {n: [] for n in names}
    better: dict[str, list[float]] = {n: [] for n in names}  # per group, how much nearer the points lie to the sheet in use
    for g in range(GROUPS):
        rest = [o for o, (k, near) in zip(mine, of_group) if k != g and not near]
        out = [o for o, (k, _) in zip(mine, of_group) if k == g]
        theirs = [o for o, k in zip(old, old_of) if k == g]
        used = lpn.check_laser_planes(in_use.lasers, theirs, K_old, region="margin")["lasers"] if theirs and in_use else {}
        for n in planes if rest and out else ():
            part, _ = lpn.fit_laser_planes(rest, K, names=(n,), region="margin")
            e = lpn.check_laser_planes(part, out, K, region="margin")["lasers"].get(n) or {}
            if e.get("n_points"):
                kept[n].append((float(e["median_abs_mm"]), int(e["n_points"])))
                if (used.get(n) or {}).get("n_points"):
                    better[n].append(float(e["median_abs_mm"]) - float(used[n]["median_abs_mm"]))
    rep["kept_out"] = {n: {"median_abs_mm": float(np.average([m for m, _ in k], weights=[c for _, c in k])),
                           "worst_mm": max(m for m, _ in k), "groups": len(k)} for n, k in kept.items() if k}
    for n in planes:
        k = rep["kept_out"].get(n)
        if k is None:
            faults[n].append("not_judged")
        elif k["median_abs_mm"] >= LASER_FIT_MM:
            faults[n].append("kept_out")
    if old and in_use is not None:
        c = lpn.check_laser_planes(in_use.lasers, old, K_old, region="margin")["lasers"]
        rep["in_use"] = {n: {k: e.get(k) for k in ("median_abs_mm", "n_points")} for n, e in c.items()}
        # worse: by more than two standard errors of the mean difference over the groups (as compare_cameras)
        rep["worse_than_in_use"] = [n for n, d in better.items() if len(d) > 1
                                    and np.mean(d) > SCATTERS * np.std(d, ddof=1) / np.sqrt(len(d))]
    lacking = {m["where"] for m in missing}
    for n, f in faults.items():
        if "cannot_measure" in f:  # no view mends that
            missing = [m for m in missing if m["where"] != n] + [_again("lasers", ["cannot_measure"], where=n)]
        elif n not in lacking:
            missing += _laser_advice(n, f)
    why = [f"{n}: {x}" for n, f in faults.items() for x in f] + (["missing"] if missing else [])
    rep.update(why=why, ok=not why)
    return planes, rep, (_too_fast(scans) if missing else []) + missing


# --------------------------------------------------------------------------- motion sensor
def _turning(t: np.ndarray, gyro: np.ndarray, still: tuple[int, int] | None, at: np.ndarray) -> np.ndarray:
    """Where the scanner turns (gyro rms over the second around each time ``at`` >= the solver's MIN_EXCITATION)."""
    rest = gyro[still[0]:still[1]].mean(axis=0) if still is not None else np.median(gyro, axis=0)
    c = np.concatenate([[0.0], np.cumsum(((gyro - rest) ** 2).sum(axis=1))])
    a, b = np.searchsorted(t, at - 0.5), np.searchsorted(t, at + 0.5)
    return np.sqrt((c[b] - c[a]) / np.maximum(b - a, 1)) >= MIN_EXCITATION


def _one_clock(scans: Sequence[SweepScan], group: Callable) -> tuple[SweepScan, list[SweepView], list[tuple[int, bool]]]:
    """All recordings on one time axis, one after the other: the first with its ``imu`` replaced by the readings of all, and
    the looks with the board that lie within their own recording's readings (copies, their times moved alike), and the
    ``group`` of each. Each recording has its own clock, but the same delay between camera and sensor, and the solver
    looks at nothing else in the times."""
    end: float | None = None
    parts, views, of = [], [], []
    for s in scans:
        order = np.argsort(s.imu["t_host"], kind="stable")
        imu = {k: a[order] for k, a in s.imu.items()}
        parts.append(imu)
        t = imu["t_host"]
        if not len(t):
            continue
        shift = 0.0 if end is None else end + CLOCK_GAP_S - float(t[0])
        end = float(t[-1]) + shift
        mine = [v for v in s.views if len(v.il) >= MIN_CORNERS and t[0] + IMU_EDGE_S <= v.t <= t[-1] - IMU_EDGE_S]
        views += [replace(v, t=v.t + shift) for v in mine]
        of += [group(v) for v in mine]
        imu["t_host"] = t + shift
    return replace(scans[0], imu={k: np.concatenate([p[k] for p in parts]) for k in parts[0]}), views, of


def _more_turning(have: float, want: float) -> dict:
    return {"part": "imu", "what": "turning", "where": None, "have": round(have, 1), "want": round(want, 1)}


def _imu(scans: Sequence[SweepScan], stereo: StereoCalibration, spec: CharucoSpec, in_use: ScannerCalibration | None,
         group: Callable) -> tuple[ImuCalibration | None, dict, list[dict]]:
    """The motion sensor, from all recordings together (:func:`_one_clock`): what one lacks the next one brings.

    Slow enough for sharp pictures (96 px a second, 0.13 rad/s) is slower than the solver wants the turning to be
    (0.2 rad/s, over all it is given), so it is given the poses of the seconds that turn, too fast for the other parts or
    not, and ten from the still part."""
    rep: dict = {"present": True, "ok": False, "why": []}
    joined, views, groups = _one_clock(scans, group)
    t, g = joined.imu["t_host"], joined.imu["gyro"]
    rep["samples"] = [len(s.imu["t_host"]) for s in scans]
    if len(t) < MIN_SAMPLES:
        rep["why"] = ["no_samples", "missing"]
        return None, rep, [{"part": "imu", "what": "sensor", "have": len(t), "want": MIN_SAMPLES}]
    still = find_static_segment(t, g)
    turn = _turning(t, g, still, np.array([v.t for v in views])) if views else np.zeros(0, bool)
    missing: list[dict] = []
    rep.update(turning_s=float(turn.sum() / LOOK_HZ), still_s=0.0 if still is None else float(t[still[1] - 1] - t[still[0]]))
    use = [k for k, on in enumerate(turn) if on]
    if still is not None:
        use += _evenly([k for k, on in enumerate(turn) if not on and t[still[0]] <= views[k].t <= t[still[1] - 1]], 10)
    cam_t, R_wc, of = [], [], []
    for k in sorted(use, key=lambda k: views[k].t):
        v = views[k]
        uv = cv2.undistortPoints(np.asarray(v.ul, np.float64).reshape(-1, 1, 2), stereo.K1, stereo.D1, R=stereo.R1,
                                 P=stereo.P1, criteria=stereo_mod._UNDISTORT_CRITERIA).reshape(-1, 2)
        ok, T = estimate_board_pose(uv, v.il, spec, stereo.K_rect, None)
        if ok and T is not None:
            cam_t.append(v.t)
            R_wc.append(T[:3, :3].T)
            of.append(groups[k])
    cam_t, R_wc = np.asarray(cam_t), np.asarray(R_wc).reshape(-1, 3, 3)
    axis = None
    try:
        if rep["turning_s"] < MIN_TURN_S:
            raise ValueError(f"only {rep['turning_s']:.1f} s of turning")
        imu, solved = calibrate_imu_camera(cam_t, R_wc, t, g)
    except ValueError as e:
        rep.update(why=["not_solved", "missing"], error=str(e))
        if rep["turning_s"] < MIN_TURN_S:
            return None, rep, [_more_turning(rep["turning_s"], MIN_TURN_S)]
        return None, rep, [_again("imu", ["not_solved"])]  # it turned enough, but the two do not go together
    rep["solve"] = solved
    if solved["excitation_rad_s"][1] < MIN_EXCITATION:
        w = (g[_turning(t, g, still, t)] - imu.gyro_bias) @ imu.R_ci.T
        axis = "xyz"[int(np.argmin((w ** 2).mean(axis=0)))]
        missing.append({"part": "imu", "what": "turning", "where": axis, "have": round(solved["excitation_rad_s"][1], 2),
                        "want": MIN_EXCITATION})
    residuals, turns, biases = [], [], []
    k_of = np.array([k for k, _ in of])
    near = np.array([n for _, n in of])
    for k in range(GROUPS):
        rest = (k_of != k) & ~near
        try:
            # whether a part was still is told by all poses: without the ones in it a slow steady turn would pass for still
            part, _ = calibrate_imu_camera(cam_t[rest], R_wc[rest], t, g, MAX_OFFSET_S, solved["bias_source"] == "static")
        except ValueError:
            continue
        c = flow._imu_check(joined, part, cam_t[k_of == k], R_wc[k_of == k])
        if c.get("median_residual_deg") is not None:
            residuals.append(c["median_residual_deg"])
            turns.append(rotation_angle_deg(part.R_ci.T @ imu.R_ci))
            biases.append(part.gyro_bias)
    if residuals:
        n = len(turns)
        rep["kept_out"] = {"median_residual_deg": float(np.mean(residuals)), "worst_deg": max(residuals), "groups": n}
        spread = np.linalg.norm(np.array(biases) - np.mean(biases, axis=0), axis=1)
        rep["error_bars"] = {"R_ci_deg": float(np.sqrt((n - 1) / n * np.sum(np.square(turns)))),
                             "gyro_bias_rad_s": float(np.sqrt((n - 1) / n * np.sum(np.square(spread))))}
        # held in the hand the scanner is never still enough for the solver's still part (none of seven recordings): the
        # reading at rest then comes out of the turning, and holding still is asked for only when that leaves it loose
        if solved["bias_source"] != "static" and rep["error_bars"]["gyro_bias_rad_s"] >= STATIC_CAM_RATE:
            missing.insert(0, {"part": "imu", "what": "still"})
    if in_use is not None and in_use.imu is not None:
        # in the old cameras' own frame: the same poses, turned by the two rectifications
        turn_c = np.asarray(in_use.stereo.R1) @ np.asarray(stereo.R1).T
        rep["in_use"] = flow._imu_check(joined, in_use.imu, cam_t, R_wc @ turn_c.T)
    why = [] if solved["ok"] else ["solve"]
    if not residuals:
        why.append("not_judged")
    elif rep["kept_out"]["median_residual_deg"] >= flow.IMU_CHECK_OK_DEG:
        why.append("kept_out")
    if why and not missing:  # turned enough about every axis: too few in a group, or the two do not agree
        over = [w for w in why if w != "not_judged"]
        missing = [_again("imu", over) if over else _more_turning(rep["turning_s"], rep["turning_s"] + MIN_TURN_S)]
    if missing:
        why.append("missing")
    rep.update(why=why, ok=not why)
    return imu, rep, missing


# --------------------------------------------------------------------------- the whole
def check_same_setup(scans: Sequence[SweepScan]) -> None:
    """Raise ``ValueError`` when the recordings cannot be solved together: another board, paper, picture size, camera or
    laser set. What a recording does not say is no disagreement (only the Lasers step writes the laser set)."""
    a = scans[0]
    for b in scans[1:]:
        if tuple(a.size) != tuple(b.size):
            raise ValueError(f"the recordings do not go together: pictures of {a.size[0]}x{a.size[1]} and {b.size[0]}x{b.size[1]}")
    for key, what in (("board", "calibration board"), ("board_scale", "board print scale"), ("paper", "paper size"),
                      ("lasers", "laser set"), ("upside_down", "camera orientation")):
        two = _two_said(s.meta.get(key) for s in scans)
        if two is not None:
            raise ValueError(f"the recordings do not go together: the {what} is not the same ({two[0]} and {two[1]})")
    for key in ("index", "second_index", "swap_lr"):
        if _two_said((s.meta.get("camera") or {}).get(key) for s in scans) is not None:
            raise ValueError("the recordings do not go together: they are from different cameras or the left and right "
                             "pictures were swapped between them")


def _said(scans: Sequence[SweepScan], key: str) -> Any:
    """What the first recording that says it says; None when none does."""
    return next((s.meta[key] for s in scans if s.meta.get(key) is not None), None)


def _two_said(values: Iterable) -> tuple | None:
    """The first two different values; None (not said) differs from nothing."""
    said = [v for v in values if v is not None]
    return next(((said[0], v) for v in said if v != said[0]), None)


def _check_board(scan: SweepScan, spec: CharucoSpec) -> None:
    b = scan.meta.get("board")
    if b and any(abs(float(b[k]) - float(getattr(spec, k))) > 1e-3 for k in ("squares_x", "squares_y", "square_mm", "marker_mm") if k in b):
        raise ValueError(f"the recording {scan.path} was made with another board than {spec.describe()}")


def _moved_between(scans: Sequence[SweepScan], spec: CharucoSpec) -> None:
    """Raise :class:`CamerasMoved` when the cameras moved against each other between the recordings: a solve from the first one
    that can be solved alone and keeps its own rows (it may lack places: that does not matter here) must read the others'
    rows within the check's limit, and their board length within :data:`MOVED_LENGTH_PCT`. Up or down shows in the rows,
    sideways only in the length."""
    size = scans[0].size
    for a, s in enumerate(scans):
        try:
            calib, _ = _solve(scans, choose_views(s.good, 30, size), spec)
        except (ValueError, cv2.error):
            continue
        own = judge_cameras(calib, _evenly(s.good, MAX_JUDGED), spec)
        if own["views"] and own["rows_mean_px"] < ROWS_PX:
            break
    else:
        return  # none can tell
    for b, s in enumerate(scans):
        if b == a:
            continue
        other = judge_cameras(calib, _evenly(s.good, MAX_JUDGED), spec)
        length = _length(other)
        rows = other["views"] >= MIN_TOLD and other["rows_px"] >= ROWS_PX and abs(other["dv_px"]) >= ROWS_PX
        if rows or (length is not None and abs(length) >= MOVED_LENGTH_PCT):
            raise CamerasMoved(
                "the recordings do not go together: the cameras moved against each other between them (with the cameras of "
                f"recording {a + 1}, left and right differ in height by {other['rows_px']:.2f} px in recording {b + 1}, "
                f"{own['rows_px']:.2f} px in its own, and the board there reads {0.0 if length is None else length:+.2f} % long)")


def solve_sweep(scans: Sequence[SweepScan], spec: CharucoSpec, *, in_use: ScannerCalibration | None = None,
                parts: Sequence[str] | None = None, names: Sequence[str] | None = None, paper: str | None = None,
                n_views: int = CHOSEN_VIEWS, progress: ProgressFn | None = None) -> SweepResult:
    """Calibrate from one or more recordings already looked through (module docstring, 2 to 5).

    ``parts``: of ``cameras``, ``lasers``, ``imu``; default the cameras and what the recordings hold (frames with the
    lasers on, motion sensor samples, however few). A sensor that gave nothing at all is then only said (``report["imu"]``:
    ``why`` ``no_samples``): name it in ``parts`` when the scanner has one. ``names``: the build's lasers (default the
    recordings' own, else the two standard ones). ``in_use``: the calibration to compare with. Raises :class:`CamerasMoved`
    when the cameras moved against each other between the recordings, any other ``ValueError`` when they do not go together
    (:func:`check_same_setup`) or a part is unknown; too little to solve from is a result that is not ``ok``."""
    scans = list(scans)
    if not scans:
        raise ValueError("no recording to calibrate from")
    if unknown := [p for p in parts or () if p not in ("cameras", "lasers", "imu")]:
        raise ValueError(f"unknown part to calibrate: {', '.join(map(str, unknown))} (there are cameras, lasers and imu)")
    start = time.perf_counter()
    check_same_setup(scans)
    for r, s in enumerate(scans):
        _check_board(s, spec)
        for v in s.views:
            v.rec = r
            v.distance_mm = v.tilt_deg = v.face = None  # of an earlier solve's lens: the result does not depend on it
    if len(scans) > 1:
        _moved_between(scans, spec)
    names = tuple(names or _said(scans, "lasers") or LINE_NAMES)
    paper = str(paper or _said(scans, "paper") or "letter")
    if parts is None:
        parts = ["cameras"]
        if any(v.light != "none" for s in scans for v in s.views):
            parts.append("lasers")
        if any(len(s.imu["t_host"]) for s in scans):
            parts.append("imu")

    def tell(stage: str, x: float) -> None:
        if progress is not None:
            progress(stage, x)

    report: dict = {"frames": {"recorded": sum(s.frames for s in scans), "good": sum(len(s.good) for s in scans),
                               "refused": {k: sum(s.refused.get(k, 0) for s in scans) for k in REFUSED},
                               "imu_dropped": sum(s.imu_dropped for s in scans)},
                    "in_use": None if in_use is None else {"compared": True, "why": None},
                    "seconds": {"look": sum(s.seconds for s in scans)}}
    if in_use is not None and tuple(in_use.stereo.image_size) != tuple(scans[0].size):
        report["in_use"] = {"compared": False, "why": "picture_size", "in_use": [int(x) for x in in_use.stereo.image_size],
                            "recorded": [int(x) for x in scans[0].size]}
        in_use = None
    stereo, rep, missing, group = _cameras(scans, spec, None if in_use is None else in_use.stereo, n_views,
                                           lambda x: tell("cameras", x))
    report["cameras"] = rep
    report["seconds"]["cameras"] = time.perf_counter() - start
    calib = None if stereo is None else ScannerCalibration(stereo=stereo, lasers={}, imu=None)
    for part in ("lasers", "imu"):
        if part not in parts:
            report[part] = {"present": False}
            if part == "imu" and not any(len(s.imu["t_host"]) for s in scans):
                report[part]["why"] = ["no_samples"]
            continue
        if calib is None:
            report[part] = {"present": True, "ok": False, "why": ["no_cameras"]}
            continue
        t0 = time.perf_counter()
        tell(part, 0.0)
        if part == "lasers":
            calib.lasers, report[part], m = _lasers(scans, calib.stereo, spec, names, paper, in_use, group)
        else:
            calib.imu, report[part], m = _imu(scans, calib.stereo, spec, in_use, group)
        missing += m
        report["seconds"][part] = time.perf_counter() - t0
        tell(part, 1.0)
    return SweepResult(calib, all(report[p]["ok"] for p in ("cameras", *parts)), _ordered(missing, report["frames"]), report)


def _ordered(missing: list[dict], frames: dict) -> list[dict]:
    """The most important first: what no adding mends, then the lasers' ``slower`` (while most of it is too fast, nothing
    else brings them anything), then as the parts gave it. When the cameras lack nothing but another part does, what
    kept the pictures from being used (:func:`_hindered`) goes before it; never ``slower`` before the motion sensor's
    ``turning``, which wants it fast."""
    rest = [m for m in missing if m["what"] not in ("again", "sensor")]
    if rest and all(m["part"] != "cameras" for m in missing):
        part = rest[0]["part"]
        missing = [{"part": part, **m} for m in _hindered({"good": frames["good"], **frames["refused"]})
                   if m["what"] == "board" or (part == "lasers" and rest[0]["what"] != "slower")] + missing

    def rank(m: dict) -> int:
        return 0 if (m["part"], m["what"]) == ("cameras", "again") else 1 if (m["part"], m["what"]) == ("lasers", "slower") else 2

    return sorted(missing, key=rank)
