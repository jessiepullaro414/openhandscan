"""Live board detection and capture guidance for the calibration screens (APP_API.md, M2).

:class:`BoardDetector` turns one frame into a :class:`Detection`, per calibration kind:

* ``stereo``: ChArUco corners on the raw left and right images. Distance and tilt come from the
  board pose on the raw left image (the target's own lens model when its image size matches,
  else a nominal 83 deg lens, like ``ohs calibrate``).
* ``lasers`` / ``check``: the left image rectified with the *target's* stereo calibration, the
  board pose (``K_rect``, no distortion), both laser lines, the page outline (the paper of
  :func:`ohs.calib.board.charuco_page_layout`) and, per line, the number of laser points on the
  **blank page margin**: back-projected onto the board plane and inside
  :meth:`CharucoPageLayout.margin_mask` (5 mm clear of ink and of the paper edge), exactly the
  points the laser-plane fit uses.
* ``imu``: the board pose on the rectified left image.

Capture rules (all in **frame time**, ``t_host``, never wall time, so a simulator on a fast
virtual clock behaves like a real camera):

* **usable**: stereo needs >= 8 corners seen by both cameras, in at least 3 rows and 3 columns (the solve's own rule); lasers / check need a board pose and
  >= 15 margin points on each laser line;
* **steady** (:class:`SteadyTracker`): the corners moved less than 1 px (90th percentile of the
  common corners, both cameras for stereo) between processed frames, for 0.5 s; the lasers step
  is steady by speed instead (:class:`SpeedSteadyTracker`): the corners moved at most 24 px (at
  1280 px width) during the last 0.25 s, and no faster than that between any two of those frames
  (at least 1.5 px allowed, for detection noise), so a hand-held scanner is steady enough (the laser solve
  uses each frame on its own: only blur inside one exposure hurts);
* **new** (:func:`novelty`): compared with every captured view, the board centre moved more than
  12 % of the image width, or its distance changed more than 10 %, or its normal turned more
  than 8 deg.

Coverage (:func:`coverage`) counts captured views per cell of the engine's 8 x 8 image grid,
per camera. Diversity (:func:`diversity`) bins the captured views: ``flat`` (tilt < 15 deg) or the
tilt direction, i.e. where the printed face points (``left`` = turned toward the image's left
side, ``up`` = tipped back, its top edge farther away), and near / mid / far per kind.
:func:`next_hint` says what to do next: stereo fills the 3 x 3 image regions (emptiest first),
then the missing tilt directions, then the distances; lasers first fixes a line that misses the
margin, then distances, then tilts; check only asks for distances (and the lines).

**Any set of line lasers** (config ``[lasers] lines``, ``names`` of :class:`BoardDetector`): the
extraction looks for as many lines per family as the set has. A family with one laser is counted
as above (with the two standard lasers everything is exactly as described). A family with several
lasers (the 4-laser build: ``vertical`` + ``vertical_2``, ``horizontal`` + ``horizontal_2``): its
margin points are split into lines by straight-line grouping in the image; when the calibration
in use already has the family's planes, each point is named after the nearest plane
(:func:`ohs.calib.laser_planes.family_labels`, within 5 mm), else the lines are only counted
(``lines_found``; which line is which is only known after the fit). The two sheets of such a
family can meet at some distance. Where that distance lies inside the range of the laser views
(:func:`meets_in_range`; the 4-laser build's vertical pair, at about 254 mm), the two lines run
into each other on a board held there and are not measured where they do. The session reports
the distance (``meet_mm``) so the app can say so: it comes from the calibrated planes, or is
estimated from the captured views (the gap between the two lines on the board shrinks to zero
there, :func:`meet_distance`). The fit does not need views on both sides of that distance
(measured: VALIDATION.md, "Calibration of four planes"), so :func:`next_hint` does not ask for
them; its accuracy follows the spread of distances, which the hints ask for anyway.

**Why the lines are not found** (lasers / check; words only, nothing else changes). Only when a
line misses the margin (a good view costs nothing more), :meth:`BoardDetector._look_closer` looks
at the black squares of the board, whose place the board pose gives: a laser line lights the black
ink, nothing else on the page does. It finds the lit lines that cross the black squares, per
family, and their widths (``Detection.crowded`` / ``too_wide``). :func:`line_problems` then names,
before the margin sentences: more lines of a family in view than configured (said only with fewer
than four lasers set up, whose fix is Settings > Line lasers > Four), then lines too wide to measure
(wider than the extractor's widest measurable profile, 16 px at 1280 px width: too bright, the
usual cause with the camera's automatic exposure, or out of focus). A line that crosses no black
square, or is wider than a square, is not seen: then only the old sentence is said. The closer
look runs at most about 3 times a second (:data:`CLOSER_LOOK_S`); the frames in between reuse
its answer, which is dropped when a frame is good or the board is lost.

**The laser brightness** (lasers / check with a control board; config ``emitters.auto_level``).
The closer look also measures, per family (``Detection.exposure``): the widest saturated plateau
across a line (on the black squares, and on the blank page along each line found), the faintest
line's peak above the page there, and the page's brightness around the board.
:func:`exposure_verdicts` calls a family ``bright`` when a plateau is wider than the extractor
takes (:data:`PLATEAU_PX`), ``faint`` when a line misses the margin and none stands
:data:`FAINT_DN` above the page. :class:`LevelController` steps the family's level down or up,
only then (the session sends it, in ``ohs.server.calibration``). While it does
(``Detection.auto_level``), a saturated line is not said until the level is at its floor, a wide
line it cannot fix is said to be out of focus (the hint: focus it), and a faint line at the
profile's level on a page brighter than :data:`PAPER_FULL_DN` is said to be too much light.

**The camera step leads to a good result** (calguide, 2026-12-17; the owner: "if its green it should be good right?
also its all around the left camera"). The live checklist (:func:`stereo_checklist`) has the rows the grade judges,
with its limits (``calib_results.stereo_checks``), from the live fit (:class:`LiveStereoFit`: the engine's own steps
on the corners already found, after each view). A view counts as tilted from the grade's 20 deg
(:data:`STEREO_TILT_DEG`), and the tilt is asked for first once four views are in and none has it ("Tilt the top of
the board away from the scanner, about 30°"). The place hint looks at both pictures and names the one that lacks a
place (``hint["camera"]``); a frame or view missing part of the board in one picture names it (:func:`cut_off`). A
view taken by hand while the board moves is flagged (:data:`MOVING_WARNING`), and a view far worse than the others in
the live fit is flagged with the hint to remove it (:func:`bad_view_hint`).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ohs.calib.stereo import GOOD_TILT_DEG as STEREO_TILT_DEG
from ohs.calib.stereo import GOOD_VIEWS as STEREO_VIEWS  # the grade's tilt (calib_results.stereo_checks)
from ohs.calib.stereo import too_narrow

__all__ = ["Detection", "BoardDetector", "SteadyTracker", "SpeedSteadyTracker", "novelty", "usable_reason", "coverage", "diversity",
           "next_hint", "region_of", "finish_label", "line_label", "families", "line_problems", "meet_distance",
           "planes_meet_mm", "meets_in_range", "MIN_COMMON", "LINE_MIN_POINTS", "STEADY_PX", "STEADY_S", "COOLDOWN_S", "DISTANCE_RANGE",
           "DISTANCE_BINS", "TILT_NAMES", "GRID", "STANDARD_LINES"]

log = logging.getLogger(__name__)

GRID = 8  # the engine's coverage grid (ohs.calib.stereo.COVERAGE_GRID)
MIN_COMMON = 8  # stereo: corners seen by both cameras (ohs.app.capture.MIN_STEREO_CORNERS)
LINE_MIN_POINTS = 15  # lasers / check: margin points per laser line (ohs.app.capture.LINE_MIN_POINTS)
MARGIN_CLEARANCE_MM = 5.0  # the laser fit's margin clearance (calib_flow lasers_from_recording margin_mm)
STEADY_PX = 1.0
STEADY_S = 0.5
# the lasers step, steady by speed (SpeedSteadyTracker): at most 24 px (at 1280 px width) in the last 0.25 s, 96 px
# a second: 1.5 px of blur in a 15.6 ms exposure (blur smears the corners and the line alike, both read at their
# centres, so a pixel or two of it does not bias the plane)
LASER_STEADY_PX = 24.0
LASER_STEADY_S = 0.25
# ... and between any two frames at most that speed for the time between them, never less than this (above the
# corners' noise at 60 fps, where two frames are 17 ms apart)
SPEED_FLOOR_PX = 1.5
COOLDOWN_S = 1.0
NEW_SHIFT_FRAC = 0.12
NEW_DIST_FRAC = 0.10
NEW_TILT_DEG = 8.0
FLAT_DEG = 15.0
# the camera step (stereo): the tilt is asked for first once this many views are in and none is tilted
# STEREO_TILT_DEG (the grade's 20 deg) or more; the words ask for about STEREO_TILT_ASK, inside the 20-45 deg wanted
TILT_FIRST_VIEWS = 4
STEREO_TILT_ASK = 30
#: what to do for a tilted view whose printed face points this way in the camera's picture (module docstring)
STEREO_TILT_WORDS = {"up": "Tilt the top of the board away from the scanner",
                     "down": "Tilt the bottom of the board away from the scanner",
                     "left": "Turn the board so its left side in the picture is farther from the scanner",
                     "right": "Turn the board so its right side in the picture is farther from the scanner"}
# a stereo view misses part of the board in one picture when that picture shows this share of the board's corners
# fewer than the other (or under half of them, the old warning's rule)
CUT_OFF_GAP = 0.15
MOVING_WARNING = "The board or the scanner was moving when this view was taken, which can blur it"
TILT_NAMES = ("left", "right", "up", "down")
DISTANCE_RANGE = {"stereo": (200.0, 500.0), "lasers": (150.0, 450.0), "check": (150.0, 450.0), "imu": (150.0, 600.0)}
DISTANCE_BINS = {"stereo": (300.0, 400.0), "lasers": (220.0, 380.0), "check": (220.0, 330.0)}  # near < a <= mid < b <= far
# X4r-11 3b, lasers: per laser, the views each end of the range needs (near and far: two, at different tilts or places;
# the middle: one), what the person is asked for (mm, inches), and the depth error's words (calib_results.depth_text)
LASER_END_VIEWS = {"near": 2, "mid": 1, "far": 2}
# near at 200 mm, not closer: on the four-laser head (the owner's 2026-12-15 calibration with the two turned lasers,
# X4r-11 review 4) all four lines cross the white margin in both pictures with the board flat over about 18 x 15 cm of
# board positions at 200 mm and at none at 180 mm (there only tilted); the bin ends at 220 mm, so 200 has room both ways
LASER_TARGETS = {"near": (200, 8), "mid": (300, 12), "far": (420, 16)}
# ... and what the result needs of them: a view nearer the near target than the middle one (under 250 mm), and one nearer
# the far one (from 360 mm). The page asks for more (LASER_END_VIEWS views inside DISTANCE_BINS), so that a few
# centimetres less do not fail a sound calibration
LASER_COVER_MM = (250.0, 360.0)
NEAR_FOUR_STEP = ("Close up the board may sit anywhere in the picture; if a laser line misses the white margin, tilt "
                  "the board a little.")
#: why a laser's row has no depth error (calib_depth.LiveDepth's ``why``), in plain words
DEPTH_NOTES = {"views": "depth error after 4 views with its line",
               "fit": "no depth error: its views do not fit one sheet yet",
               "lever": "its line passes close to a camera, so it measures depth poorly",
               "picture": "no depth error: its line is not in the picture at 300 mm"}
UNSEEN_AFTER = 3  # views after which a laser no view shows is said, not asked for
UNSEEN_HINT = ("No view shows the {who} laser line{s} on the white margin: check that the laser is on and its line "
               "reaches the board, or press {finish} without it")
WEAK_DEPTH_HINT = ("The {who} laser{s} may measure depth only roughly: more views near (about 200 mm, 8 in) and far "
                   "(about 420 mm, 16 in), at other tilts, may help")
# 3 x 3 regions (col, row) in the order a tie is broken: the centre first, corners, then edges
REGION_ORDER = ((1, 1), (0, 0), (2, 0), (0, 2), (2, 2), (1, 0), (1, 2), (0, 1), (2, 1))
REGION_NAMES = {(1, 1): "the middle", (0, 0): "the top-left corner", (2, 0): "the top-right corner",
                (0, 2): "the bottom-left corner", (2, 2): "the bottom-right corner", (1, 0): "the top edge",
                (1, 2): "the bottom edge", (0, 1): "the left edge", (2, 1): "the right edge"}
STANDARD_LINES = ("vertical", "horizontal")  # the config's default [lasers] lines
LINE_GROUP_PX = 3.0  # several lines per family: segments within this of one image line are one line (1280 px wide)
LINE_PLANE_TOL_MM = 5.0  # several lines per family: a margin point is named after a calibrated plane this close
MEET_MIN_GAP_MM = 3.0  # lines closer than this on the board are not measured (they may be one merged line)
_ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
_MARGIN_WHERE = {"vertical": "above or below the pattern", "horizontal": "left or right of the pattern"}
# The closer look when a laser line misses the margin (BoardDetector._look_closer, "Why the lines are
# not found" in the module docstring). Lengths in px are at 1280 px image width, scaled with it.
LIT_MIN_DN = 15.0  # a laser line lights the black ink: brighter than the ink by this much (or 6 noise std) ...
LIT_SQUARES = 2  # ... on at least this many black squares
INNER = 0.05  # the closer look keeps this fraction of a square clear of its edges (blur, print)
TOO_MANY_HINT = "If your scanner has four line lasers, set Settings > Line lasers to Four, then start this step again."
FOCUS_HINT = "turn its focus ring until its line on a wall 25 cm away is thinnest (build guide, step 14)."
BRIGHTNESS_STEPS = ("cancel this step, lower it in Settings > Line lasers > Brightness, then start this step again "
                    "(the brightness cannot change during a calibration).")
TOO_WIDE_HINT = f"Lower the lasers' brightness: {BRIGHTNESS_STEPS} If a line stays wide, focus its laser: {FOCUS_HINT}"
# the laser step sets the laser brightness by itself (module docstring, "The laser brightness")
CLOSER_LOOK_S = 0.33  # the closer look runs at most about 3 times a second; its last answer is reused in between
SAT_DN = 240.0  # a pixel this bright is saturated (the real camera's lines clip at about 245-252 DN)
PLATEAU_PX = 7.0  # px at 1280 px width: the widest saturated plateau the extractor takes (LaserParams.ridge_sigma)
FAINT_DN = 30.0  # a line less than this above the paper is faint (the extractor needs 20 DN, min_contrast)
PAPER_FULL_DN = 230.0  # paper this bright leaves a laser line no room above it
LEVEL_FLOOR = 2.0  # percent
LEVEL_DOWN = 0.6  # a saturated line: the level times this
LEVEL_UP = 1.5  # a faint line: the level times this (never past the profile's level, nor where it was too bright)
LEVEL_SETTLE_S = 0.5  # no new change until this long after the last one
LEVEL_STILL = 1.08  # the levels where a line was too bright and too faint this close: the level stays
TOO_MUCH_LIGHT = "the laser lines are too faint against the paper: there is too much light on the board"
TOO_MUCH_LIGHT_HINT = "Dim the room lights or shade the board."
# the camera exposure of the laser / check steps (ohs.server.calibration, X4d): the paper's level
EXPOSURE_PAPER_BRIGHT_DN = 140.0  # above: one step shorter
EXPOSURE_PAPER_DARK_DN = 50.0  # below: one step longer
# the board not found: one step longer only when the whole picture is below this (really dark; a plain
# wall reads about 47 at -6, and a longer exposure blurs a hand-held scanner)
EXPOSURE_SCENE_DARK_DN = 25.0
MORE_LIGHT = "Too dark: switch on more light"  # the live reason when the longest exposure is not enough
MORE_LIGHT_NOTICE = ("The board is too dark even at the longest exposure the laser step uses. Switch on more light in "
                     "the room.")
FOCUS_ONLY_HINT = f"Focus the laser: {FOCUS_HINT}"


def finish_label(kind: str) -> str:
    """The UI's label of the button that ends the capture: "Finish & check" for the check, else "Finish & calibrate"."""
    return "Finish & check" if kind == "check" else "Finish & calibrate"


def _family(name: str) -> str:
    from ohs.vision.laser import line_family

    return line_family(name)


def families(names: Sequence[str]) -> dict[str, list[str]]:
    """Laser names grouped by family (``"vertical"`` / ``"horizontal"``), in the given order."""
    out: dict[str, list[str]] = {}
    for n in names:
        out.setdefault(_family(n), []).append(n)
    return out


def line_label(name: str) -> str:
    """A laser's name in plain words: ``"vertical"``, ``"second vertical"`` (``vertical_2``), ``"vertical (left)"``."""
    fam = _family(name)
    if name == fam:
        return fam
    suffix = name[len(fam) + 1:]
    if suffix.isdigit() and int(suffix) in _ORDINALS:
        return f"{_ORDINALS[int(suffix)]} {fam}"
    return f"{fam} ({suffix.replace('_', ' ')})"


# --------------------------------------------------------------------------- detection
@dataclass
class Detection:
    """What one processed frame shows (pixel coordinates of ``left`` / ``right``)."""

    kind: str
    index: int
    t: float
    image_size: tuple[int, int]
    left: np.ndarray
    right: np.ndarray | None = None
    corners_l: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    ids_l: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    corners_r: np.ndarray | None = None
    ids_r: np.ndarray | None = None
    T_cb: np.ndarray | None = None
    distance_mm: float | None = None
    tilt_deg: float | None = None
    face: np.ndarray | None = None  # unit normal of the printed face, toward the camera (camera frame)
    center_uv: np.ndarray | None = None  # board centre in the left image
    outline: np.ndarray | None = None  # (4, 2) board rectangle in the left image
    page: np.ndarray | None = None  # (4, 2) paper outline (lasers / check)
    lines: dict | None = None  # {"vertical": (N, 2), "horizontal": (M, 2)} in the left image (every line of a family)
    margin: dict | None = None  # {"vertical": n, "horizontal": n} points on the blank margin, per family
    names: tuple = STANDARD_LINES  # the configured lasers
    line_points: dict | None = None  # {laser: n or None} margin points per laser; None: not named yet
    lines_found: dict | None = None  # {family: [n, ...]} margin points per line found, largest first
    line_uv: dict | None = None  # {laser: (N, 2)} image points per named laser of a family with several
    line_sep: dict | None = None  # {family: mm} gap between a family's two lines on the board (its middle)
    meet_mm: dict | None = None  # {family: mm} where a family's sheets meet, from the calibrated planes
    # the closer look, only when a line misses the margin (None: not looked, or nothing found)
    crowded: dict | None = None  # {family: lines in view} where more than the configured lasers
    too_wide: dict | None = None  # {family: (lines, width in px at 1280 px width)} lines too wide to measure
    # {"index": frame, "paper": DN or None, family: {"plateau_px": px at 1280, "contrast": DN or None}}
    exposure: dict | None = None
    # set by the session while it sets the laser brightness: {family: {"level", "floor", "ceiling"}}
    auto_level: dict | None = None
    # lasers / check: the median picture value on the blank page around the board (None: no board pose),
    # and of the whole left picture (for a board lost in the dark); the session's camera exposure follows them
    paper: float | None = None
    scene: float | None = None
    across: int = 0  # the board's corners in a row (0: not told; its corners' ids count row by row)

    @property
    def common(self) -> int:
        if self.ids_r is None:
            return 0
        return int(len(np.intersect1d(self.ids_l, self.ids_r)))

    @property
    def board_found(self) -> bool:
        if self.kind == "stereo":
            return len(self.ids_l) > 0 or (self.ids_r is not None and len(self.ids_r) > 0)
        return self.T_cb is not None


def _nominal_K(w: int, h: int) -> np.ndarray:
    f = 720.0 * w / 1280.0  # the 83 deg lens (ARCHITECTURE.md section 7)
    return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def _project(P: np.ndarray, K: np.ndarray, D: np.ndarray | None) -> np.ndarray:
    import cv2

    P = np.asarray(P, np.float64).reshape(-1, 3)
    if D is None or not np.any(D):
        from ohs.geometry import project_points

        return project_points(P, K)
    if np.any(P[:, 2] <= 0):
        return np.full((len(P), 2), np.nan)
    uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), np.asarray(K, np.float64), np.asarray(D, np.float64))
    return uv.reshape(-1, 2)


class BoardDetector:
    """Per-kind board detection for the calibration session (one processing thread only)."""

    def __init__(self, kind: str, spec: Any, calib: Any = None, paper: str = "letter",
                 names: Sequence[str] | None = None) -> None:
        if kind != "stereo" and calib is None:
            raise ValueError(f"the {kind} calibration needs the camera calibration")
        self.kind, self.spec, self.calib, self.paper = kind, spec, calib, paper
        self.names = tuple(names) if names else STANDARD_LINES
        self._fams = families(self.names)
        self._rect = None
        self._lp = None
        self._layout = None
        self._sheets: dict[str, list] = {}  # family -> the calibrated planes of its lasers (several per family)
        self._meet: dict[str, float] = {}
        # (size, K, D, known, the fit lens it was made with): one tuple, so a cache made just before the live fit's
        # lens came is seen as stale (known: the raw left lens is a real one, saved or the live fit's)
        self._raw: tuple | None = None
        self._fit_lens: tuple[tuple[int, int], np.ndarray, np.ndarray] | None = None
        if kind != "stereo":
            from ohs.vision.rectify import Rectifier

            self._rect = Rectifier(calib.stereo, 1.0)
        if kind in ("lasers", "check"):
            from dataclasses import replace

            from ohs.calib.board import charuco_page_layout
            from ohs.vision.laser import LaserParams, lines_per_family

            w = int(calib.stereo.image_size[0])
            self._lp = LaserParams() if w == 1280 else LaserParams().scaled(w / 1280.0)
            n = lines_per_family(self.names)
            if n > 1:
                self._lp = replace(self._lp, lines_per_family=n)
            # the closer look: too wide is wider than the widest profile the extractor can measure
            # at all, 2 (window - 1) px (both half-level crossings inside its window: 16 px at 1280 px
            # width), which is more than twice the saturated plateau it is made for (about 7 px,
            # LaserParams.ridge_sigma)
            self._wide_px = 2.0 * (int(self._lp.window) - 1)
            self._black = _black_squares(spec)
            self._look: tuple | None = None  # (monotonic time, crowded, too_wide, exposure) of the last closer look
            try:
                self._layout = charuco_page_layout(spec, paper)
            except ValueError as e:  # the board does not fit the paper: count on the board margin instead
                log.warning("no page layout for %s on %s: %s", spec.describe(), paper, e)
            planes = getattr(calib, "lasers", None) or {}
            for fam, members in self._fams.items():
                if len(members) > 1 and all(m in planes for m in members):
                    self._sheets[fam] = [(np.asarray(planes[m].normal, np.float64), float(planes[m].d)) for m in members]
            self._meet = planes_meet_mm(planes, self.names)

    def _raw_model(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray | None]:
        raw, fl = self._raw, self._fit_lens
        if raw is None or raw[0] != (w, h) or raw[4] is not fl:
            if self.saved_lens((w, h)):
                c = self.calib
                raw = ((w, h), np.asarray(c.stereo.K1, np.float64), np.asarray(c.stereo.D1, np.float64), True, fl)
            elif fl is not None and fl[0] == (w, h):
                raw = ((w, h), fl[1], fl[2], True, fl)
            else:  # a first calibration: a nominal lens (places and distances; its tilt reads low, so not said)
                raw = ((w, h), _nominal_K(w, h), None, False, fl)
            self._raw = raw
        return raw[1], raw[2]

    def _known_for(self, w: int, h: int) -> bool:
        raw = self._raw
        return raw is not None and raw[0] == (w, h) and bool(raw[3])

    @property
    def lens_known(self) -> bool:
        """The live tilt is measured with a real left lens (a saved camera calibration of this picture size, or
        the camera step's live fit); a nominal lens reads a true 25 deg as 12-23 deg."""
        raw = self._raw
        return self._fit_lens is not None or (raw is not None and bool(raw[3]))

    def use_lens(self, K: Any, D: Any, image_size: tuple[int, int]) -> None:
        """The camera step: the live fit's left lens, used while no saved camera calibration fits the pictures."""
        size = (int(image_size[0]), int(image_size[1]))
        if self.saved_lens(size):
            return  # the saved one is used (from view 1)
        # one assignment; the processing thread's cache sees it is not of this lens and takes it at the next frame
        self._fit_lens = (size, np.asarray(K, np.float64).copy(), np.asarray(D, np.float64).reshape(-1).copy())

    def saved_lens(self, image_size: tuple[int, int]) -> bool:
        """A saved camera calibration of this picture size gives the live pose (the camera step from view 1)."""
        c = self.calib
        return c is not None and tuple(int(v) for v in c.stereo.image_size) == tuple(int(v) for v in image_size)

    def detect(self, frame: Any) -> Detection:
        from ohs.calib.board import MIN_POSE_CORNERS, detect_charuco, estimate_board_pose

        w, h = (int(v) for v in frame.image_size)
        spec = self.spec
        if self.kind == "stereo":
            left, right = frame.left, frame.right
            K, D = self._raw_model(w, h)
        else:
            left, right = self._rect.rectify_left(frame.left), None
            K, D = self._rect.K, None
        cl, il = detect_charuco(left, spec)
        d = Detection(self.kind, int(frame.index), float(frame.t_host), (w, h), left, right, cl, il)
        d.across = int(spec.squares_x) - 1
        if self.kind == "stereo":
            d.corners_r, d.ids_r = detect_charuco(right, spec)
        if len(il) >= MIN_POSE_CORNERS:
            ok, T = estimate_board_pose(cl, il, spec, K, D)
            if ok and T is not None:
                bw, bh = spec.size_mm
                R, t = T[:3, :3], T[:3, 3]
                centre = R @ np.array([bw / 2, bh / 2, 0.0]) + t
                d.T_cb = T
                d.distance_mm = float(np.linalg.norm(centre))
                d.tilt_deg = float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0.0, 1.0))))
                if self.kind == "stereo" and not self._known_for(w, h):
                    d.tilt_deg = None  # a nominal lens: the tilt reads low, so it waits for the live fit's lens
                face = -R[:, 2]
                d.face = face / max(float(np.linalg.norm(face)), 1e-12)
                corners = np.array([[0, 0, 0], [bw, 0, 0], [bw, bh, 0], [0, bh, 0]], np.float64) @ R.T + t
                d.outline = _project(corners, K, D)
                d.center_uv = _project(centre[None], K, D)[0]
        if d.center_uv is None and len(il):
            d.center_uv = np.asarray(cl, np.float64).reshape(-1, 2).mean(axis=0)
        if self.kind in ("lasers", "check"):
            from ohs.vision.laser import extract_laser_lines

            lines = extract_laser_lines(left, self._lp)
            d.lines = {"vertical": np.asarray(lines.get("vertical"), np.float64).reshape(-1, 2),
                       "horizontal": np.asarray(lines.get("horizontal"), np.float64).reshape(-1, 2)}
            d.margin = {"vertical": 0, "horizontal": 0}
            d.names = self.names
            d.line_points = dict.fromkeys(self.names, 0)
            d.lines_found = {fam: [] for fam in self._fams}
            d.line_uv, d.line_sep, d.meet_mm = {}, {}, dict(self._meet)
            img = np.asarray(left)
            if img.ndim == 2 and img.size:
                d.scene = float(np.median(img[::8, ::8]))
            if d.T_cb is not None:
                d.page = self._page_outline(d.T_cb, K)
                if img.ndim == 2:
                    R, t = d.T_cb[:3, :3], d.T_cb[:3, 3]
                    d.paper = self._paper_level(img, np.asarray(K, np.float64) @ np.column_stack([R[:, 0], R[:, 1], t]))
                for fam in ("vertical", "horizontal"):
                    members = self._fams.get(fam, [])
                    if len(members) > 1:
                        self._count_family(d, fam, members, np.asarray(lines.segments(fam)).reshape(-1), K)
                        continue
                    n = self._margin_count(d.lines[fam], d.T_cb, K)
                    d.margin[fam] = n
                    for m in members:
                        d.line_points[m] = n
                        d.lines_found[fam] = [n]
                if line_problems(d):  # only then: a good view costs nothing more
                    now = time.monotonic()
                    look = self._look
                    if look is not None and now - look[0] < CLOSER_LOOK_S:  # its last answer, at most ~3 looks a second
                        d.crowded, d.too_wide, d.exposure = look[1], look[2], look[3]
                    else:
                        try:
                            self._look_closer(d, left, lines, K)
                        except Exception:  # words only: the old sentence is still right
                            log.exception("the closer look at the laser lines failed")
                        self._look = (now, d.crowded, d.too_wide, d.exposure)
                else:
                    self._look = None
            else:
                self._look = None
                for members in self._fams.values():
                    if len(members) > 1 and not self._sheets.get(_family(members[0])):
                        for m in members:
                            d.line_points[m] = None
        return d

    def _count_family(self, d: Detection, fam: str, members: list[str], seg: np.ndarray, K: np.ndarray) -> None:
        """A family with several lasers: its margin points split into lines (module docstring)."""
        uv = d.lines[fam]
        mask, X, xy = self._margin_mask(uv, d.T_cb, K)
        d.margin[fam] = int(mask.sum())
        seg = seg if len(seg) == len(uv) else np.zeros(len(uv), np.int64)
        tol = LINE_GROUP_PX * float(d.image_size[0]) / 1280.0
        # whole segments are grouped (a long baseline), then only their margin points are counted
        groups = sorted(((g & mask) for g in _group_lines(uv, seg, fam == "vertical", tol)), key=lambda g: -int(g.sum()))
        sizes = [int(g.sum()) for g in groups]
        d.lines_found[fam] = [s for s in sizes[: len(members)] if s > 0]
        if len(groups) >= 2 and min(sizes[:2]) >= LINE_MIN_POINTS:
            gap = _board_gap(xy[groups[0]], xy[groups[1]], self.spec)
            if gap is not None:
                d.line_sep[fam] = gap
        sheets = self._sheets.get(fam)
        if not sheets:
            for m in members:
                d.line_points[m] = None
            return
        from ohs.calib.laser_planes import family_labels

        ok = np.isfinite(X).all(axis=1)
        lab = np.full(len(uv), -1, np.int64)
        if ok.any():  # every point of the family on the board plane: the overlay shows whole lines
            P = X[ok]
            near = np.abs(np.stack([P @ n + dd for n, dd in sheets], axis=1)).min(axis=1) <= LINE_PLANE_TOL_MM
            lab[ok] = np.where(near, family_labels(P, sheets), -1)
        for j, m in enumerate(members):
            d.line_points[m] = int(((lab == j) & mask).sum())
            if (lab == j).any():
                d.line_uv[m] = uv[lab == j]

    # ------------------------------------------------------------------ the closer look
    def _look_closer(self, d: Detection, img: np.ndarray, lines: Any, K: np.ndarray) -> None:
        """Why the lines miss the margin, when it is one of these (module docstring, "Why the lines
        are not found"): more lines of a family in view than configured (``d.crowded``), or lines
        too wide to measure (``d.too_wide``). Sets nothing when unsure."""
        img = np.asarray(img)
        if img.ndim != 2 or img.dtype != np.uint8:
            return
        w = img.shape[1]
        R, t = d.T_cb[:3, :3], d.T_cb[:3, 3]
        Hb = np.asarray(K, np.float64) @ np.column_stack([R[:, 0], R[:, 1], t])  # board (x, y) mm -> image px
        ink = self._ink_level(img, Hb)
        if ink is None:
            return
        lit_level = ink[0] + max(LIT_MIN_DN, 6.0 * ink[1])
        Hi = np.linalg.inv(Hb)
        crowded: dict[str, int] = {}
        wide: dict[str, tuple[int, float]] = {}
        lines_of: dict[str, list] = {}
        for fam, members in self._fams.items():
            found = lines_of[fam] = self._lit_lines(img, Hi, ink[0], lit_level, fam == "vertical")
            if len(found) > len(members) and len(self.names) < 4:  # only the fix "set Four" is said
                crowded[fam] = len(found)
            too = [ln["width"] for ln in found if ln["width"] > self._wide_px]
            if too:
                wide[fam] = (len(too), float(np.median(too)) * 1280.0 / w)
        d.crowded, d.too_wide = crowded or None, wide or None  # first: a fault below cannot lose them
        try:
            exposure: dict[str, Any] = {"index": int(d.index), "paper": self._paper_level(img, Hb)}
            for fam, found in lines_of.items():
                exposure[fam] = self._exposure(img, Hi, found, fam == "vertical")
            d.exposure = exposure
        except Exception:  # no measurement: the session leaves the brightness as it is
            log.exception("measuring the laser lines' exposure failed")

    def forget(self) -> None:
        """Drop the last closer look's answer (the laser brightness changed)."""
        self._look = None

    def crowded_lines(self, d: Detection) -> dict | None:
        """``{family: lines in view}`` where a captured view shows more lines of a family than set up
        (with fewer than four lasers set up); one closer look at that frame (no cached answer)."""
        if self.kind not in ("lasers", "check") or len(self.names) >= 4 or d.T_cb is None:
            return None
        if d.exposure is not None:  # looked at already
            return d.crowded
        img = np.asarray(d.left)
        if img.ndim != 2 or img.dtype != np.uint8:
            return None
        R, t = d.T_cb[:3, :3], d.T_cb[:3, 3]
        Hb = np.asarray(self._rect.K, np.float64) @ np.column_stack([R[:, 0], R[:, 1], t])
        ink = self._ink_level(img, Hb)
        if ink is None:
            return None
        lit_level = ink[0] + max(LIT_MIN_DN, 6.0 * ink[1])
        Hi = np.linalg.inv(Hb)
        out = {}
        for fam, members in self._fams.items():
            n = len(self._lit_lines(img, Hi, ink[0], lit_level, fam == "vertical"))
            if n > len(members):
                out[fam] = n
        return out or None

    def _paper_level(self, img: np.ndarray, Hb: np.ndarray) -> float | None:
        """The median picture value on the blank page around the board (7 mm out), or None."""
        h, w = img.shape
        bw, bh = (float(v) for v in self.spec.size_mm)
        off = 7.0
        s = np.linspace(0.0, 1.0, 24)
        xy = np.concatenate([np.column_stack([s * bw, np.full_like(s, -off)]),
                             np.column_stack([s * bw, np.full_like(s, bh + off)]),
                             np.column_stack([np.full_like(s, -off), s * bh]),
                             np.column_stack([np.full_like(s, bw + off), s * bh])])
        if self._layout is not None:
            x0, x1, y0, y1 = self._layout.paper_bounds_mm
            xy = xy[(xy[:, 0] > x0 + 2) & (xy[:, 0] < x1 - 2) & (xy[:, 1] > y0 + 2) & (xy[:, 1] < y1 - 2)]
        uv = _homog(Hb, xy)
        ok = np.isfinite(uv).all(axis=1)
        ok[ok] = (uv[ok, 0] >= 0) & (uv[ok, 0] <= w - 1) & (uv[ok, 1] >= 0) & (uv[ok, 1] <= h - 1)
        if ok.sum() < 6:
            return None
        return float(np.median(img[np.rint(uv[ok, 1]).astype(int), np.rint(uv[ok, 0]).astype(int)]))

    def _exposure(self, img: np.ndarray, Hi: np.ndarray, found: list[dict], vertical: bool) -> dict:
        """One family's ``{"plateau_px", "contrast"}``: its widest saturated plateau across a line
        (px at 1280 px width; on the black squares and on the blank page along each line found),
        and its faintest line's peak above the page there (DN, None when not measured)."""
        pic = img if vertical else img.T
        hh, ww = pic.shape
        scale = float(img.shape[1]) / 1280.0
        plateau, contrast = 0.0, []
        bw, bh = (float(v) for v in self.spec.size_mm)
        if self._layout is not None:
            x0, x1, y0, y1 = self._layout.paper_bounds_mm
            x0, x1, y0, y1 = x0 + 3.0, x1 - 3.0, y0 + 3.0, y1 - 3.0
        else:
            x0, x1, y0, y1 = -10.0, bw + 10.0, -10.0, bh + 10.0
        W = int(math.ceil(self._wide_px)) + 3
        k = np.arange(-W, W + 1)
        for ln in found:
            plateau = max(plateau, ln["plateau"])
            t = np.arange(0, hh, max(1, int(round(4 * scale))), dtype=np.float64)
            c = ln["a"] * t + ln["b"]
            uv = np.column_stack([c, t]) if vertical else np.column_stack([t, c])
            xy = _homog(Hi, uv)
            ok = np.isfinite(xy).all(axis=1) & (c - W >= 0) & (c + W <= ww - 1)
            p = xy[ok]
            on_board = (p[:, 0] > -3.0) & (p[:, 0] < bw + 3.0) & (p[:, 1] > -3.0) & (p[:, 1] < bh + 3.0)
            ok[ok] = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1) & ~on_board
            if ok.sum() < 3:
                continue
            prof = pic[t[ok].astype(int)[:, None], np.rint(c[ok]).astype(int)[:, None] + k[None, :]].astype(np.float64)
            bg = np.median(np.concatenate([prof[:, :3], prof[:, -3:]], axis=1), axis=1)
            mid = prof[:, W // 2: 2 * W + 1 - W // 2]
            contrast.append(float(np.median(mid.max(axis=1) - bg)))
            runs = []
            for row, b in zip(prof, bg):
                if b >= SAT_DN - 20.0:  # a page this bright has no plateau of its own to tell
                    continue
                j = int(np.argmax(row))
                if row[j] < SAT_DN:
                    runs.append(0)
                    continue
                lo, hi = j, j
                while lo > 0 and row[lo - 1] >= SAT_DN:
                    lo -= 1
                while hi < len(row) - 1 and row[hi + 1] >= SAT_DN:
                    hi += 1
                runs.append(hi - lo + 1)
            if runs:
                plateau = max(plateau, float(np.median(runs)) / math.sqrt(1.0 + ln["a"] ** 2) / scale)
        return {"plateau_px": round(plateau, 1), "contrast": round(min(contrast), 1) if contrast else None}

    def _ink_level(self, img: np.ndarray, Hb: np.ndarray) -> tuple[float, float] | None:
        """``(median, robust std)`` of the picture on the black squares in view, or None (too few)."""
        h, w = img.shape
        rows, cols = np.nonzero(self._black)
        offs = np.array([[0.5, 0.5], [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]])
        xy = ((np.stack([cols, rows], axis=1)[:, None, :] + offs[None]) * float(self.spec.square_mm)).reshape(-1, 2)
        uv = _homog(Hb, xy)
        ok = np.isfinite(uv).all(axis=1)
        ok[ok] = (uv[ok, 0] >= 0) & (uv[ok, 0] <= w - 1) & (uv[ok, 1] >= 0) & (uv[ok, 1] <= h - 1)
        if ok.sum() < 10:
            return None
        v = img[np.rint(uv[ok, 1]).astype(int), np.rint(uv[ok, 0]).astype(int)].astype(np.float64)
        med = float(np.median(v))
        return med, 1.4826 * float(np.median(np.abs(v - med)))

    def _lit_lines(self, img: np.ndarray, Hi: np.ndarray, ink: float, lit_level: float,
                   vertical: bool) -> list[dict]:
        """The laser lines of one family that cross the black squares: per line ``{"width"}`` (px
        across the line), ``{"plateau"}`` (its saturated pixels across the line, px at 1280 px width)
        and ``c = a t + b`` (``"a"``, ``"b"``: its place, t along the rows of the picture searched).

        Only the black ink is looked at: a laser line lights it, while white squares, markers and
        the white margin are never there, so a picture without a laser gives nothing. Every few
        rows (columns for the horizontal family), each stretch of a black square's inner part
        (:data:`INNER` clear of its edges) is searched for up to two lit runs: a peak at least
        ``lit_level``, and around it the pixels above the half level between the ink and the peak
        (the extractor's measure of a line's width), ending inside the stretch, ink on both
        sides. A line of the other family fills the stretch and is no such run. The runs are then
        joined into straight lines (within 45 deg of the family's direction), each crossing
        :data:`LIT_SQUARES` black squares or more. A line's width is the median width of its runs,
        across the line. A line wider than a square's inner part gives no runs: nothing is said."""
        pic = img if vertical else np.ascontiguousarray(img.T)  # the lines run along the rows of pic
        hh, ww = pic.shape
        scale = float(img.shape[1]) / 1280.0
        step = max(1, int(round(4 * scale)))
        r0, r1, c0, c1 = 0, hh, 0, ww  # only the board's box in the picture is looked at
        corners = _homog(np.linalg.inv(Hi), np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
                         * np.asarray(self.spec.size_mm, np.float64))
        if np.isfinite(corners).all():
            tc = corners[:, 1] if vertical else corners[:, 0]
            ccn = corners[:, 0] if vertical else corners[:, 1]
            r0, r1 = max(0, int(tc.min())), min(hh, int(math.ceil(tc.max())) + 1)
            c0, c1 = max(0, int(ccn.min())), min(ww, int(math.ceil(ccn.max())) + 1)
        rows = np.arange(r0, r1, step)
        if len(rows) == 0 or c1 - c0 < 5:
            return []
        tg = rows.astype(np.float64)[:, None]
        cg = np.arange(c0, c1, dtype=np.float64)[None, :]
        u, v = (cg, tg) if vertical else (tg, cg)
        H = np.asarray(Hi, np.float64) * (1.0 / float(self.spec.square_mm))  # image px -> board squares
        den = Hi[2, 0] * u + Hi[2, 1] * v + Hi[2, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / den
            y = (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / den
        sy, sx = self._black.shape
        good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (x < sx) & (y > 0) & (y < sy)
        x, y = np.where(good, x, 0.5), np.where(good, y, 0.5)
        cx, cy = np.floor(x), np.floor(y)
        good &= (x - cx > INNER) & (x - cx < 1.0 - INNER) & (y - cy > INNER) & (y - cy < 1.0 - INNER)
        ix, iy = cx.astype(np.int64), cy.astype(np.int64)
        black = good & self._black[iy, ix]
        if not black.any():
            return []
        sq = np.where(black, iy * sx + ix, -1)
        P = pic[rows, c0:c1].astype(np.float64)
        # the stretches: runs of one black square's inner part along a row
        z = np.full((len(rows), 1), -1, np.int64)
        e = np.concatenate([z, sq, z], axis=1)
        r_, s_ = np.nonzero(e[:, 1:] != e[:, :-1])  # stretch borders (column of the first pixel after one)
        tt_, cs_, ce_, sq_ = [], [], [], []
        for k in range(len(r_) - 1):
            if r_[k] == r_[k + 1] and sq[r_[k], s_[k]] >= 0 and s_[k + 1] - s_[k] >= 5:
                tt_.append(r_[k])
                cs_.append(s_[k])
                ce_.append(s_[k + 1])
                sq_.append(sq[r_[k], s_[k]])
        t_l, c_l, w_l, sq_l, p_l = [], [], [], [], []
        for r, a, b, q in zip(tt_, cs_, ce_, sq_):
            s = P[r, a:b]
            free = np.ones(len(s), bool)  # not part of a run found already, nor next to one
            for _ in range(2):  # up to two lines in one stretch
                k0 = int(np.argmax(np.where(free, s, -1.0)))
                pk = s[k0]
                if not free[k0] or pk < lit_level:
                    break
                level = ink + 0.5 * (pk - ink)
                above = s >= level
                lo = k0
                while lo > 0 and above[lo - 1]:
                    lo -= 1
                hi = k0
                while hi < len(s) - 1 and above[hi + 1]:
                    hi += 1
                if lo == 0 or hi == len(s) - 1 or not free[lo:hi + 1].all():  # not bounded by ink on both sides
                    break
                t_l.append(rows[r])
                c_l.append(a + 0.5 * (lo + hi))
                w_l.append(hi - lo + 1)
                sq_l.append(q)
                p_l.append(int((s[lo:hi + 1] >= SAT_DN).sum()))
                # a second line must stand apart: dark (below the ink-to-lit middle) between the two
                dark = s < 0.5 * (ink + lit_level)
                lo2, hi2 = lo, hi
                while lo2 > 0 and not dark[lo2 - 1]:
                    lo2 -= 1
                while hi2 < len(s) - 1 and not dark[hi2 + 1]:
                    hi2 += 1
                free[max(0, lo2 - 1):hi2 + 2] = False
        if len(t_l) < 6:
            return []
        t = np.asarray(t_l, np.float64)
        c = np.asarray(c_l, np.float64)
        width = np.asarray(w_l, np.float64)
        squares = np.asarray(sq_l, np.int64)
        sat = np.asarray(p_l, np.float64)
        out: list[dict] = []
        left = np.ones(len(t), bool)
        tol = 3.0 * max(scale, 0.5)
        for _ in range(6):  # a few lines at most; the one with the most runs first
            idx = np.flatnonzero(left)
            if len(idx) < 6:
                break
            best = None
            for i in idx[:: max(1, len(idx) // 30)]:
                for k in idx[:: max(1, len(idx) // 30)]:
                    if t[k] - t[i] < 2 * step or squares[k] == squares[i]:
                        continue
                    a = (c[k] - c[i]) / (t[k] - t[i])
                    if abs(a) > 1.0:
                        continue
                    inl = idx[np.abs(c[idx] - (c[i] + a * (t[idx] - t[i]))) <= tol + 0.25 * width[idx]]
                    if best is None or len(inl) > len(best[1]):
                        best = (a, inl)
            if best is None or len(best[1]) < 6 or len(set(squares[best[1]].tolist())) < LIT_SQUARES:
                break
            a, inl = best
            if np.ptp(t[inl]) > 0:
                a, b = (float(v) for v in np.polyfit(t[inl], c[inl], 1))
            else:
                b = float(np.median(c[inl] - a * t[inl]))
            left[inl] = False
            across = 1.0 / math.sqrt(1.0 + a * a)
            out.append({"width": float(np.median(width[inl])) * across, "a": a, "b": b + c0,
                        "plateau": float(np.median(sat[inl])) * across / scale})  # px at 1280 px width
        return out

    def _margin_mask(self, uv: np.ndarray, T: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(on the margin (N,), board-plane points in frame C (N, 3), board coordinates (N, 2))``."""
        from ohs.geometry import pixels_to_rays, ray_plane_intersect

        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        if len(uv) == 0:
            return np.zeros(0, bool), np.zeros((0, 3)), np.zeros((0, 2))
        R, t = T[:3, :3], T[:3, 3]
        n = R[:, 2]
        X = ray_plane_intersect(pixels_to_rays(uv, K), n, -float(n @ t))
        ok = np.isfinite(X).all(axis=1)
        xy = np.full((len(uv), 2), np.nan)
        xy[ok] = ((X[ok] - t) @ R)[:, :2]
        mask = np.zeros(len(uv), bool)
        if self._layout is None:  # no layout: the 12 mm band around the board pattern
            bw, bh = self.spec.size_mm
            m = 12.0
            p = xy[ok]
            inside = (p[:, 0] > -m) & (p[:, 0] < bw + m) & (p[:, 1] > -m) & (p[:, 1] < bh + m)
            board = (p[:, 0] > 0) & (p[:, 0] < bw) & (p[:, 1] > 0) & (p[:, 1] < bh)
            mask[ok] = inside & ~board
        elif ok.any():
            mask[ok] = np.asarray(self._layout.margin_mask(xy[ok], clearance_mm=MARGIN_CLEARANCE_MM), bool)
        return mask, X, xy

    def _page_outline(self, T: np.ndarray, K: np.ndarray) -> np.ndarray | None:
        from ohs.calib.board import board_outline_uv

        if self._layout is None:
            return board_outline_uv(T, self.spec, K, margin_mm=-12.0)
        x0, x1, y0, y1 = self._layout.paper_bounds_mm
        P = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], np.float64) @ T[:3, :3].T + T[:3, 3]
        return _project(P, K, None)

    def _margin_count(self, uv: np.ndarray, T: np.ndarray, K: np.ndarray) -> int:
        from ohs.geometry import pixels_to_rays, ray_plane_intersect

        if len(uv) == 0:
            return 0
        R, t = T[:3, :3], T[:3, 3]
        n = R[:, 2]
        X = ray_plane_intersect(pixels_to_rays(uv, K), n, -float(n @ t))
        ok = np.isfinite(X).all(axis=1)
        xy = ((X[ok] - t) @ R)[:, :2]
        if self._layout is None:  # no layout: the 12 mm band around the board pattern
            bw, bh = self.spec.size_mm
            m = 12.0
            inside = (xy[:, 0] > -m) & (xy[:, 0] < bw + m) & (xy[:, 1] > -m) & (xy[:, 1] < bh + m)
            board = (xy[:, 0] > 0) & (xy[:, 0] < bw) & (xy[:, 1] > 0) & (xy[:, 1] < bh)
            return int((inside & ~board).sum())
        return int(self._layout.margin_mask(xy, clearance_mm=MARGIN_CLEARANCE_MM).sum())


def _black_squares(spec: Any) -> np.ndarray:
    """(squares_y, squares_x) bool: the black squares of the ChArUco board (the ones without a marker)."""
    from ohs.calib.board import make_charuco_board

    board = make_charuco_board(spec)
    obj = np.asarray(board.getObjPoints(), np.float64).reshape(-1, 4, 3)
    cells = np.floor(obj[:, :, :2].mean(axis=1) / float(spec.square_mm)).astype(int)
    black = np.ones((int(spec.squares_y), int(spec.squares_x)), bool)
    black[cells[:, 1], cells[:, 0]] = False
    return black


def _homog(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(N, 2) points mapped by the homography ``H`` (NaN where they go to infinity)."""
    q = np.column_stack([np.asarray(p, np.float64).reshape(-1, 2), np.ones(len(p))]) @ np.asarray(H, np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / q[:, 2:3]
    out[np.abs(q[:, 2]) < 1e-12] = np.nan
    return out


def _group_lines(uv: np.ndarray, seg: np.ndarray, vertical: bool, tol_px: float) -> list[np.ndarray]:
    """Point masks of the image lines of one family: segments (each on one line) whose points lie
    within ``tol_px`` of a bigger segment's straight line join it (a laser line on the flat page is
    straight in the rectified image). Largest first."""
    if len(uv) == 0:
        return []
    t, c = (uv[:, 1], uv[:, 0]) if vertical else (uv[:, 0], uv[:, 1])
    ids, sizes = np.unique(seg, return_counts=True)
    groups: list[tuple[np.ndarray, np.ndarray]] = []  # (point mask, line coefficients)

    def fit(m: np.ndarray, old: np.ndarray | None = None) -> np.ndarray:
        if m.sum() >= 2 and np.ptp(t[m]) > 0:
            return np.polyfit(t[m], c[m], 1)
        return old if old is not None else np.array([0.0, float(c[m].mean())])

    for s in ids[np.argsort(-sizes, kind="stable")]:
        m = seg == s
        for k, (gm, coef) in enumerate(groups):
            if np.median(np.abs(c[m] - np.polyval(coef, t[m]))) < tol_px:
                gm = gm | m
                groups[k] = (gm, fit(gm, coef))
                break
        else:
            groups.append((m, fit(m)))
    return sorted((gm for gm, _ in groups), key=lambda g: -int(g.sum()))


def _board_gap(a: np.ndarray, b: np.ndarray, spec: Any) -> float | None:
    """Distance (mm) between two lines on the board, each given by its points in board coordinates,
    measured through the middle of the board."""
    a, b = a[np.isfinite(a).all(axis=1)], b[np.isfinite(b).all(axis=1)]
    if len(a) < 2 or len(b) < 2:
        return None
    centre = 0.5 * np.asarray(spec.size_mm, np.float64)

    def offset(p: np.ndarray, ref: np.ndarray | None) -> tuple[float, np.ndarray]:
        m = p.mean(axis=0)
        u = np.linalg.svd(p - m, full_matrices=False)[2][0]
        n = np.array([-u[1], u[0]])
        if ref is not None and n @ ref < 0:
            n = -n
        return float(n @ (centre - m)), n

    sa, na = offset(a, None)
    sb, _ = offset(b, na)
    gap = abs(sa - sb)
    return round(gap, 2) if gap >= MEET_MIN_GAP_MM else None


def planes_meet_mm(planes: Any, names: Sequence[str]) -> dict[str, float]:
    """``{family: mm}``: for each family with two lasers among ``names`` whose planes are in
    ``planes``, how far ahead of the camera their sheets meet (vertical sheets in the camera's
    horizontal mid-plane, horizontal ones in its vertical mid-plane). Only distances in front of
    the camera, within 2 m."""
    out: dict[str, float] = {}
    planes = planes or {}
    for fam, members in families(names).items():
        if len(members) != 2 or not all(m in planes for m in members):
            continue
        (n1, d1), (n2, d2) = ((np.asarray(planes[m].normal, np.float64), float(planes[m].d)) for m in members)
        k = 0 if fam == "vertical" else 1  # the other in-plane coordinate is 0
        A = np.array([[n1[k], n1[2]], [n2[k], n2[2]]])
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        z = float(np.linalg.solve(A, -np.array([d1, d2]))[1])
        if 0.0 < z < 2000.0:
            out[fam] = round(z, 1)
    return out


def meets_in_range(meet_mm: Any) -> dict[str, float]:
    """The entries of ``{family: mm}`` that lie inside the range of the laser views
    (:data:`DISTANCE_RANGE`): only there can the board be held where the lines meet."""
    lo, hi = DISTANCE_RANGE["lasers"]
    return {f: float(z) for f, z in (meet_mm or {}).items() if lo < float(z) < hi}


def meet_distance(views: Sequence[Any], fam: str) -> float | None:
    """Where the two lines of family ``fam`` meet (mm from the scanner), estimated from captured
    views: the gap between the lines on the board (``line_sep``) grows in proportion to the
    distance from that point, on either side. Only the gap's size is known, not its side, so two
    views are not enough (the point could lie beyond them or between them): None with fewer than
    three views that measured the gap, over less than 20 mm of distance, or when the estimate is
    not between 50 mm and 1 m."""
    pts = [(float(v.distance_mm), float(v.line_sep[fam])) for v in views
           if getattr(v, "distance_mm", None) is not None and fam in (getattr(v, "line_sep", None) or {})]
    if len(pts) < 3:
        return None
    z = np.array([p[0] for p in pts])
    s = np.array([p[1] for p in pts])
    if np.ptp(z) < 20.0:
        return None
    z0 = np.arange(50.0, 1000.0, 0.5)  # gap = a |z - z0|: the best a for each z0, then the best z0
    w = np.abs(z[None, :] - z0[:, None])
    ww = np.maximum((w * w).sum(axis=1), 1e-12)
    a = (w @ s) / ww
    err = ((s[None, :] - a[:, None] * w) ** 2).sum(axis=1)
    err[a <= 0] = np.inf
    k = int(np.argmin(err))
    if not np.isfinite(err[k]) or k == 0 or k == len(z0) - 1:
        return None
    return round(float(z0[k]), 1)


# --------------------------------------------------------------------------- rules
def line_problems(d: Detection) -> list[str]:
    """What is missing on the margin of one laser view (plain words), empty when every line crosses it.

    A laser that can be named needs :data:`LINE_MIN_POINTS` margin points; a family whose lasers
    cannot be named yet needs as many lines found as it has lasers, each with that many points.
    """
    names = tuple(d.names or STANDARD_LINES)
    pts = d.line_points or {}
    out: list[str] = _cause_problems(d, names)
    for fam, members in families(names).items():
        if len(members) == 1 or all(pts.get(m) is not None for m in members):
            for m in members:
                n = int(pts[m]) if pts.get(m) is not None else int((d.margin or {}).get(fam, 0))
                if n < LINE_MIN_POINTS:
                    out.append(f"the {line_label(m)} laser line misses the white page margin "
                               f"({n} point{'s' if n != 1 else ''}, need {LINE_MIN_POINTS})")
        else:
            found = sum(c >= LINE_MIN_POINTS for c in (d.lines_found or {}).get(fam, []))
            if found < len(members):
                out.append(f"only {found} of the {len(members)} {fam} laser lines "
                           f"cross{'es' if found == 1 else ''} the white page margin (need {LINE_MIN_POINTS} points on each)")
    return out


def _wide_subject(fam: str, n: int, members: list[str]) -> str:
    """"the vertical laser line" (the family's one laser), "a vertical laser line" (one of several),
    "the vertical laser lines" (several lines)."""
    if n > 1:
        return f"the {fam} laser lines"
    return f"the {line_label(members[0])} laser line" if len(members) == 1 else f"a {fam} laser line"


def _cause_problems(d: Detection, names: tuple) -> list[str]:
    """The causes the closer look found (``crowded``, then ``too_wide``, then too much light), in
    plain words. While the session sets the laser brightness (``d.auto_level``), a saturated line
    is not said until the brightness is at its lowest, a wide line it cannot fix is said to be out
    of focus, and too much light is said at the profile's level (module docstring)."""
    fams = families(names)
    out = [f"{n} {fam} laser lines are in view, but the app is set up for {len(fams.get(fam, []))}"
           for fam, n in (d.crowded or {}).items()]
    auto = d.auto_level
    verdicts = exposure_verdicts(d) if auto is not None else {}
    for fam, (n, px) in (d.too_wide or {}).items():
        subject = f"{_wide_subject(fam, int(n), fams.get(fam, [fam]))} {'are' if n > 1 else 'is'} too wide to measure"
        size = f"(about {max(5, int(5 * round(float(px) / 5.0)))} px; the app needs a thin line)"
        if auto is None:
            out.append(f"{subject}: too bright or out of focus {size}")
        elif verdicts.get(fam) != "bright" or (auto.get(fam) or {}).get("floor"):
            out.append(f"{subject}: out of focus {size}")
    if auto is not None and _too_much_light(d, verdicts):
        out.append(TOO_MUCH_LIGHT)
    return out


def _family_misses(d: Detection) -> dict[str, bool]:
    """Per family: does a line of it miss the margin (as :func:`line_problems` counts)?"""
    names = tuple(d.names or STANDARD_LINES)
    pts = d.line_points or {}
    out = {}
    for fam, members in families(names).items():
        if len(members) == 1 or all(pts.get(m) is not None for m in members):
            out[fam] = any((int(pts[m]) if pts.get(m) is not None else int((d.margin or {}).get(fam, 0))) < LINE_MIN_POINTS
                           for m in members)
        else:
            out[fam] = sum(c >= LINE_MIN_POINTS for c in (d.lines_found or {}).get(fam, [])) < len(members)
    return out


def exposure_verdicts(d: Detection | None) -> dict[str, str]:
    """Per family: ``"bright"`` (a saturated plateau wider than the extractor takes), ``"faint"``
    (a line misses the margin and none of the family's lines stands :data:`FAINT_DN` above the page
    there) or ``"fine"``. Only frames the closer look measured say anything (``d.exposure``): a
    good view, a frame without the board or without the lasers set up is all "fine"."""
    names = tuple((d.names if d is not None else None) or STANDARD_LINES)
    out = dict.fromkeys(families(names), "fine")
    e = d.exposure if d is not None else None
    if not e or d.T_cb is None:
        return out
    misses = _family_misses(d)
    for fam in out:
        m = e.get(fam) or {}
        if float(m.get("plateau_px") or 0.0) > PLATEAU_PX:
            out[fam] = "bright"
        elif misses.get(fam) and fam not in (d.crowded or {}) and (m.get("contrast") is None or m["contrast"] < FAINT_DN):
            out[fam] = "faint"
    return out


def _too_much_light(d: Detection, verdicts: dict) -> bool:
    paper = (d.exposure or {}).get("paper")
    if paper is None or paper < PAPER_FULL_DN:
        return False
    return any(v == "faint" and (d.auto_level.get(fam) or {}).get("ceiling") and fam not in (d.too_wide or {})
               for fam, v in verdicts.items())


class LevelController:
    """The two laser families' levels during a laser step (module docstring, "The laser brightness").

    ``update(verdicts, t)`` (:func:`exposure_verdicts`, frame time) changes a family's level only when
    it is not fine: a saturated line goes down (times :data:`LEVEL_DOWN`, not below the floor), a
    faint one up (times :data:`LEVEL_UP`, never past its ceiling, the profile's level). Each family
    remembers the lowest level where it was too bright and the highest where it was too faint, and
    a step up stays below the first (the geometric middle); when the two are within
    :data:`LEVEL_STILL` the level stays, so noise cannot make it hunt. A family too bright at a level
    where it was too faint before (or the other way round) forgets that bound: the scene changed.
    Nothing changes within :data:`LEVEL_SETTLE_S` of the last change, while ``frozen`` (a view is
    being captured), and without the board (``board=False``) a level only goes down."""

    def __init__(self, ceiling: dict, start: dict | None = None, floor: float = LEVEL_FLOOR) -> None:
        self.ceiling = {f: float(v) for f, v in ceiling.items()}
        self.floor = {f: min(float(floor), c) for f, c in self.ceiling.items()}
        start = start or {}
        self.levels = {f: min(c, max(self.floor[f], float(start.get(f, c)))) for f, c in self.ceiling.items()}
        self._start = dict(self.levels)
        self._hi = dict.fromkeys(self.ceiling, math.inf)  # the lowest level seen too bright
        self._lo = dict.fromkeys(self.ceiling, 0.0)  # the highest level seen too faint
        self._t: float | None = None
        self.direction: str | None = None  # the first change: "down" or "up"

    @property
    def changed(self) -> bool:
        return any(abs(self.levels[f] - self._start[f]) > 1e-9 for f in self.levels)

    def at_floor(self, fam: str) -> bool:
        return self.levels[fam] <= self.floor[fam] + 1e-9

    def at_ceiling(self, fam: str) -> bool:
        return self.levels[fam] >= self.ceiling[fam] - 1e-9

    def state(self) -> dict:
        """``{family: {"level", "floor", "ceiling"}}`` (``Detection.auto_level``)."""
        return {f: {"level": round(v, 1), "floor": self.at_floor(f), "ceiling": self.at_ceiling(f)}
                for f, v in self.levels.items()}

    def update(self, verdicts: dict, t: float, board: bool = True, frozen: bool = False) -> dict | None:
        """The new levels when one changed, else None."""
        if frozen or (self._t is not None and t - self._t < LEVEL_SETTLE_S):
            return None
        new = dict(self.levels)
        for fam, v in verdicts.items():
            if fam not in new:
                continue
            lv, lo, hi = new[fam], self._lo[fam], self._hi[fam]
            # whole percent: the control board takes no finer levels (ohs.devices.pico.set_emitters)
            if v == "bright":
                hi = self._hi[fam] = min(hi, lv)
                if lo >= lv * (1.0 - 1e-9):
                    lo = self._lo[fam] = 0.0
                x = lv * LEVEL_DOWN if lo <= 0.0 else (lo if lv / lo < LEVEL_STILL else math.sqrt(lo * lv))
                x = min(float(math.floor(x + 0.5)), math.ceil(lv) - 1.0)  # down at least a whole percent
                new[fam] = min(lv, max(self.floor[fam], x))
            elif v == "faint" and board:
                lo = self._lo[fam] = max(lo, lv)
                if hi <= lv * (1.0 + 1e-9):
                    hi = self._hi[fam] = math.inf
                x = lv * LEVEL_UP
                if hi < math.inf:
                    x = lv if hi / lv < LEVEL_STILL else min(x, math.sqrt(lv * hi))
                x = float(math.floor(x + 0.5))
                if x >= hi:  # never back to where it was too bright
                    x = math.ceil(hi) - 1.0
                new[fam] = min(self.ceiling[fam], max(lv, x))
        if all(abs(new[f] - self.levels[f]) <= 1e-9 for f in new):
            return None
        if self.direction is None:
            self.direction = "down" if any(new[f] < self.levels[f] for f in new) else "up"
        self.levels = new
        self._t = float(t)
        return dict(new)

    def set(self, levels: dict) -> None:
        """Back to ``levels`` (the control board did not take the new ones)."""
        self.levels = {f: float(levels.get(f, v)) for f, v in self.levels.items()}


def usable_reason(d: Detection | None) -> str | None:
    """None when a view would be accepted, else why not (plain words, for "Not captured: ...")."""
    if d is None:
        return "there is no camera image yet"
    if d.kind == "stereo":
        if d.common < MIN_COMMON:
            return (f"both cameras must see the board ({d.common} common corner{'s' if d.common != 1 else ''}, "
                    f"need {MIN_COMMON})")
        if d.across and too_narrow(np.intersect1d(d.ids_l, d.ids_r), d.across):
            return "both cameras must see more of the board (only a narrow strip of it is in both pictures)"
        return None
    if d.T_cb is None:
        return "the board was not found (show the whole board, avoid glare)"
    if d.kind in ("lasers", "check"):
        problems = line_problems(d)
        if problems:
            return problems[0]
    return None


def _angle_deg(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


def novelty(d: Detection, views: Sequence[Any]) -> tuple[bool, Any]:
    """(True, None) if ``d`` differs from every captured view, else (False, the closest similar view).

    A view counts as different when the board centre moved more than 12 % of the image width, or
    the distance changed by more than 10 %, or the board normal turned more than 8 deg.
    """
    if d.center_uv is None:
        return False, None
    w = float(d.image_size[0])
    best, best_shift = None, math.inf
    for v in views:
        c = getattr(v, "center_uv", None)
        if c is None:
            continue
        shift = float(np.linalg.norm(np.asarray(d.center_uv) - np.asarray(c))) / w
        if shift > NEW_SHIFT_FRAC:
            continue
        dv, vd = d.distance_mm, getattr(v, "distance_mm", None)
        if dv is not None and vd is not None and vd > 0 and abs(dv - vd) / vd > NEW_DIST_FRAC:
            continue
        ang = _angle_deg(d.face, getattr(v, "face", None))
        if ang is not None and ang > NEW_TILT_DEG:
            continue
        if shift < best_shift:
            best, best_shift = v, shift
    return best is None, best


def _corner_motion(prev_uv: np.ndarray, prev_ids: np.ndarray, uv: np.ndarray, ids: np.ndarray) -> float | None:
    common, ia, ib = np.intersect1d(prev_ids, ids, assume_unique=False, return_indices=True)
    if len(common) < 4:
        return None
    dist = np.linalg.norm(np.asarray(uv, np.float64)[ib] - np.asarray(prev_uv, np.float64)[ia], axis=1)
    return float(np.percentile(dist, 90))


class SteadyTracker:
    """How long the board has been held still (frame time); see the module docstring."""

    def __init__(self, hold_s: float = STEADY_S, max_px: float = STEADY_PX) -> None:
        self.hold_s, self.max_px = float(hold_s), float(max_px)
        self._prev: Detection | None = None
        self._since: float | None = None
        #: True: the corners moved less than ``max_px`` since the frame before (both cameras for stereo), a view
        #: taken now is not blurred by motion; False: they moved more (a manual capture is flagged,
        #: :data:`MOVING_WARNING`); None: not known (no frame before to compare with, too few corners)
        self.still: bool | None = None

    def reset(self) -> None:
        self._prev, self._since, self.still = None, None, None

    def update(self, d: Detection) -> float:
        """Progress 0..1 of the hold after this detection."""
        prev, self._prev = self._prev, d
        self.still = None
        if len(d.ids_l) < 4 or (d.kind == "stereo" and d.common < 4):
            self._since = None
            return 0.0
        moved = prev is None or d.t < prev.t
        if not moved:
            m = _corner_motion(prev.corners_l, prev.ids_l, d.corners_l, d.ids_l)
            mr = None
            if m is not None and m < self.max_px and d.kind == "stereo" and prev.ids_r is not None \
                    and d.ids_r is not None:
                mr = _corner_motion(prev.corners_r, prev.ids_r, d.corners_r, d.ids_r)
                moved = mr is None or mr >= self.max_px
                if mr is not None:
                    self.still = mr < self.max_px
            else:
                moved = m is None or m >= self.max_px
                if m is not None:
                    self.still = m < self.max_px
        if moved or self._since is None:
            self._since = d.t
        return float(np.clip((d.t - self._since) / self.hold_s, 0.0, 1.0)) if self.hold_s > 0 else 1.0


def _speed_limit(d: Detection, dt: float, hold_s: float, max_px: float) -> float:
    """Pixels the corners may move in ``dt`` s at ``max_px`` per ``hold_s`` (scaled with the width),
    never less than :data:`SPEED_FLOOR_PX`."""
    scale = float(d.image_size[0]) / 1280.0
    if hold_s <= 0:
        return float("inf")
    return max(SPEED_FLOOR_PX * scale, max_px * scale * max(0.0, float(dt)) / hold_s)


def speed_ok(prev: Detection | None, d: Detection, hold_s: float = LASER_STEADY_S,
             max_px: float = LASER_STEADY_PX) -> bool | None:
    """Did the board move slowly enough from ``prev`` to ``d`` (:func:`_speed_limit`, 90th percentile
    of the common left corners)? None when the two cannot be compared (too few common corners)."""
    if prev is None or prev.ids_l is None or d.ids_l is None or len(prev.ids_l) < 4 or len(d.ids_l) < 4:
        return None
    m = _corner_motion(prev.corners_l, prev.ids_l, d.corners_l, d.ids_l)
    if m is None:
        return None
    return m <= _speed_limit(d, d.t - prev.t, hold_s, max_px)


class SpeedSteadyTracker:
    """Steady by speed (the lasers step; see the module docstring): the left corners moved at most
    ``max_px`` (90th percentile, at 1280 px width, scaled with the picture width) during the last
    ``hold_s`` of frame time, and between any two of those frames at most that speed for the time
    between them (never less than :data:`SPEED_FLOOR_PX`), so a board jumping back and forth is not
    steady. Each frame is compared with every frame of that window and with the newest one before
    it, so a slow camera cannot hide a fast board. Same interface as :class:`SteadyTracker`."""

    def __init__(self, hold_s: float = LASER_STEADY_S, max_px: float = LASER_STEADY_PX) -> None:
        self.hold_s, self.max_px = float(hold_s), float(max_px)
        self._hist: list[Detection] = []
        self._since: float | None = None

    def reset(self) -> None:
        self._hist, self._since = [], None

    def update(self, d: Detection) -> float:
        """Progress 0..1 of the hold after this detection."""
        if len(d.ids_l) < 4:
            self.reset()
            return 0.0
        hist = [p for p in self._hist if p.t <= d.t]
        older = [p for p in hist if d.t - p.t > self.hold_s]
        compare = [p for p in hist if d.t - p.t <= self.hold_s] + older[-1:]
        moved = len(hist) < len(self._hist) or not hist  # time went back, or the first frame
        for p in compare:
            m = _corner_motion(p.corners_l, p.ids_l, d.corners_l, d.ids_l)
            if m is None or m > _speed_limit(d, d.t - p.t, self.hold_s, self.max_px):
                moved = True
                break
        if moved or self._since is None:
            self._since, hist = d.t, []
        self._hist = [p for p in hist if d.t - p.t <= self.hold_s] + [d]
        if older and not moved:
            self._hist.insert(0, older[-1])  # the newest frame before the window stays for the next comparison
        return float(np.clip((d.t - self._since) / self.hold_s, 0.0, 1.0)) if self.hold_s > 0 else 1.0


# --------------------------------------------------------------------------- coverage / diversity
def _cells(uv: np.ndarray | None, w: int, h: int, grid: int = GRID) -> np.ndarray:
    if uv is None or len(uv) == 0:
        return np.zeros(0, np.int64)
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    cx = np.clip(np.floor(uv[:, 0] / w * grid), 0, grid - 1).astype(np.int64)
    cy = np.clip(np.floor(uv[:, 1] / h * grid), 0, grid - 1).astype(np.int64)
    return np.unique(cy * grid + cx)


def coverage(views: Sequence[Any], image_size: tuple[int, int], stereo: bool) -> dict:
    """``{cols, rows, left, right, left_pct, right_pct}``: captured views per 8 x 8 cell, row-major."""
    w, h = (int(v) for v in image_size)
    left = np.zeros(GRID * GRID, np.int64)
    right = np.zeros(GRID * GRID, np.int64) if stereo else None
    for v in views:
        left[_cells(getattr(v, "corners_l", None), w, h)] += 1
        if right is not None:
            right[_cells(getattr(v, "corners_r", None), w, h)] += 1
    return {"cols": GRID, "rows": GRID, "left": left.tolist(), "right": None if right is None else right.tolist(),
            "left_pct": round(100.0 * float((left > 0).mean()), 1),
            "right_pct": None if right is None else round(100.0 * float((right > 0).mean()), 1)}


def tilt_bin(face: np.ndarray | None, tilt_deg: float | None, flat_deg: float = FLAT_DEG) -> str | None:
    """"flat" (tilted less than ``flat_deg``) or the direction the printed face points ("left" / "right" / "up" /
    "down")."""
    if face is None or tilt_deg is None:
        return None
    if tilt_deg < flat_deg:
        return "flat"
    fx, fy = float(face[0]), float(face[1])
    if abs(fx) >= abs(fy):
        return "right" if fx > 0 else "left"
    return "down" if fy > 0 else "up"


def distance_bin(kind: str, distance_mm: float | None) -> str | None:
    edges = DISTANCE_BINS.get(kind)
    if edges is None or distance_mm is None:
        return None
    return "near" if distance_mm < edges[0] else "mid" if distance_mm < edges[1] else "far"


def diversity(kind: str, views: Sequence[Any]) -> dict:
    """Captured views per pose bin. A stereo view counts as tilted from the grade's tilt (:data:`STEREO_TILT_DEG`,
    20 deg): a view tilted less does not make the "Largest tilt" row green, so it is not shown as a tilted one."""
    out = {"flat": 0, "tilt_left": 0, "tilt_right": 0, "tilt_up": 0, "tilt_down": 0, "near": 0, "mid": 0, "far": 0}
    flat = STEREO_TILT_DEG if kind == "stereo" else FLAT_DEG
    for v in views:
        t = tilt_bin(getattr(v, "face", None), getattr(v, "tilt_deg", None), flat)
        if t == "flat":
            out["flat"] += 1
        elif t is not None:
            out[f"tilt_{t}"] += 1
        b = distance_bin(kind, getattr(v, "distance_mm", None))
        if b is not None:
            out[b] += 1
    return out


def region_of(uv: np.ndarray | None, image_size: tuple[int, int]) -> tuple[int, int] | None:
    if uv is None or not np.all(np.isfinite(uv)):
        return None
    w, h = image_size
    return (int(np.clip(uv[0] / w * 3, 0, 2)), int(np.clip(uv[1] / h * 3, 0, 2)))


def _view_shows(v: Any, name: str) -> bool:
    """Does this view's laser line of ``name`` cross the white margin (:data:`LINE_MIN_POINTS`)? A laser of a family
    not named yet counts its family's margin points."""
    pts = getattr(v, "line_points", None) or {}
    if pts.get(name) is not None:
        return int(pts[name]) >= LINE_MIN_POINTS
    return int((getattr(v, "lines", None) or {}).get(_family(name), 0)) >= LINE_MIN_POINTS


def laser_ends(views: Sequence[Any], names: Sequence[str], image_size: tuple[int, int]) -> dict[str, dict[str, int]]:
    """X4r-11 3b: per laser, the views of each part of the range (``near`` / ``mid`` / ``far``,
    :data:`DISTANCE_BINS`) that show its line on the margin, counted as different tilts or places (two views at the
    same tilt and in the same part of the picture count once), up to :data:`LASER_END_VIEWS`."""
    out = {}
    for n in names:
        keys: dict[str, set] = {"near": set(), "mid": set(), "far": set()}
        for v in views:
            b = distance_bin("lasers", getattr(v, "distance_mm", None))
            if b is None or not _view_shows(v, n):
                continue
            keys[b].add((tilt_bin(getattr(v, "face", None), getattr(v, "tilt_deg", None)),
                         region_of(getattr(v, "center_uv", None), image_size)))
        out[n] = {b: min(len(k), LASER_END_VIEWS[b]) for b, k in keys.items()}
    return out


def ends_full(ends: dict[str, dict[str, int]]) -> bool:
    return all(e[b] >= need for e in ends.values() for b, need in LASER_END_VIEWS.items())


def missing_ends(views: Sequence[Any], names: Sequence[str]) -> dict[str, list[str]]:
    """``{"near": [lasers no near view shows], "far": [...]}`` (:data:`LASER_COVER_MM`), an end no laser lacks left out:
    what the result is not good without (``calib_results.missing_ends``). A laser no view shows at all is left out
    (:data:`UNSEEN_HINT`)."""
    out: dict[str, list[str]] = {}
    for n in names:
        ends = [_cover_end(getattr(v, "distance_mm", None)) for v in views if _view_shows(v, n)]
        for b in ("near", "far"):
            if ends and b not in ends:
                out.setdefault(b, []).append(n)
    return {b: out[b] for b in ("near", "far") if b in out}


def _cover_end(distance_mm: float | None) -> str | None:
    """"near" or "far" when a view at this distance covers that end (:data:`LASER_COVER_MM`), else None."""
    if distance_mm is None:
        return None
    return "near" if distance_mm < LASER_COVER_MM[0] else "far" if distance_mm >= LASER_COVER_MM[1] else None


def fills_missing_end(d: Any, views: Sequence[Any], names: Sequence[str]) -> bool:
    """Would a view here be the first near or far one of some laser whose line is on the margin now? Such a view is still
    taken by itself after the usual number of views (at most one per laser and end)."""
    some = missing_ends(views, names).get(_cover_end(getattr(d, "distance_mm", None)) or "", [])
    pts, margin = getattr(d, "line_points", None) or {}, getattr(d, "margin", None) or {}
    return any(int(pts[n] if pts.get(n) is not None else margin.get(_family(n), 0)) >= LINE_MIN_POINTS for n in some)


def _missing_words(ends: dict[str, list[str]], names: Sequence[str]) -> str:
    """"a view near (about 200 mm, 8 in) with the vertical laser line and a view far (...) with every laser line"."""
    out = []
    for b, some in ends.items():
        mm, inch = LASER_TARGETS[b]
        labels = [line_label(n) for n in some]
        who = ("every laser line" if len(some) == len(names) > 1 else f"the {labels[0]} laser line" if len(labels) == 1 else
               f"the {', '.join(labels[:-1])} and {labels[-1]} laser lines")
        out.append(f"a view {b} (about {mm} mm, {inch} in) with {who}")
    return " and ".join(out)


def laser_rows(views: Sequence[Any], names: Sequence[str], image_size: tuple[int, int],
               depth: dict[str, dict] | None) -> list[dict]:
    """The Lasers step's rows, one per laser (CalibLaserRow): its views near / in the middle / far against what
    each needs, and its depth error so far (``depth``: :meth:`ohs.server.calib_depth.LiveDepth.result`) with a word,
    or None (under 4 views, or not fitted yet)."""
    from ohs.server.calib_results import depth_grade, depth_text

    ends = laser_ends(views, names, image_size)
    rows = []
    for n in names:
        r = (depth or {}).get(n, {})
        mm = r.get("depth_mm")
        note = None if mm is not None else DEPTH_NOTES.get(r.get("why") or "views", DEPTH_NOTES["views"])
        rows.append({"name": n, "label": line_label(n), **ends[n], "need": dict(LASER_END_VIEWS),
                     "depth_mm": mm, "depth_text": depth_text(mm), "depth_grade": depth_grade(mm), "depth_note": note})
    return rows


def weak_hint(names: Sequence[str]) -> dict:
    """What may help a laser whose depth error stays weak with both ends full (said once)."""
    labels = [line_label(n) for n in names]
    who = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
    return _hint(WEAK_DEPTH_HINT.format(who=who, s="s" if len(labels) > 1 else ""))


def four_head(names: Sequence[str]) -> bool:
    """The four-laser head (a second level laser): its step text says how to get every line on the margin close up."""
    return len(families(names).get("horizontal", [])) > 1


def _ends_hint(d: Detection | None, views: Sequence[Any], names: Sequence[str],
               image_size: tuple[int, int]) -> dict | None:
    """Lasers: where the next view should be, so that every laser has its views at each end (:func:`laser_ends`)."""
    ends = laser_ends(views, names, image_size)
    for b in ("mid", "near", "far"):
        short = [n for n in names if ends[n][b] < LASER_END_VIEWS[b]]
        if not short:
            continue
        mm, inch = LASER_TARGETS[b]
        cur = d.distance_mm if d is not None else None
        way = None if cur is None or distance_bin("lasers", cur) == b else ("closer" if cur > mm else "farther")
        verb = {"closer": "Move the board closer", "farther": "Move the board farther away", None: "Hold the board"}[way]
        text = f"{verb}: about {mm} mm ({inch} in) from the scanner"
        if all(ends[n][b] >= 1 for n in short):
            text += ", at another tilt or place than the view there"
        if len(short) < len(names):
            labels = [line_label(n) for n in short]
            text += (f", with the {labels[0] if len(labels) == 1 else ', '.join(labels[:-1]) + ' and ' + labels[-1]} "
                     f"laser line{'s' if len(labels) > 1 else ''} on the white margin")
        return _hint(text, distance=way)
    return None


# --------------------------------------------------------------------------- hints
def _hint(text: str, region: tuple[int, int] | None = None, tilt: str | None = None,
          distance: str | None = None) -> dict:
    box = None
    if region is not None:
        c, r = region
        box = [round(c / 3, 4), round(r / 3, 4), round((c + 1) / 3, 4), round((r + 1) / 3, 4)]
    return {"text": text, "region": box, "tilt": tilt, "distance": distance}


def _distance_hint(kind: str, d: Detection | None, div: dict) -> dict | None:
    edges = DISTANCE_BINS[kind]
    lo, hi = DISTANCE_RANGE[kind]
    targets = {"near": (lo + edges[0]) / 2, "mid": (edges[0] + edges[1]) / 2, "far": (edges[1] + hi) / 2}
    for b in ("near", "mid", "far") if kind == "stereo" else ("mid", "near", "far"):
        if div[b] > 0:
            continue
        want = targets[b]
        cur = d.distance_mm if d is not None else None
        way = None if cur is None else ("closer" if cur > want else "farther")
        verb = {"closer": "Move the board closer", "farther": "Move the board farther away", None: "Hold the board"}[way]
        return _hint(f"{verb}: about {want:.0f} mm from the scanner", distance=way)
    return None


#: [camera] upside_down: the picture is shown turned 180 degrees, so a direction in the camera's picture is the
#: opposite one as the person sees it (the words only; the counts and the hint's ``tilt`` stay the camera's)
TURNED = {"left": "right", "right": "left", "up": "down", "down": "up"}


def _tilt_hint(div: dict, deg: str = "20–45°", turned: bool = False) -> dict | None:
    words = {"left": "toward the left", "right": "toward the right", "up": "back, top edge away from you",
             "down": "forward, bottom edge away from you"}
    for t in TILT_NAMES:
        if div[f"tilt_{t}"] == 0:
            w = words[TURNED[t] if turned else t]
            if t in ("left", "right"):
                return _hint(f"Turn the board {deg} so it faces {w}", tilt=t)
            return _hint(f"Tip the board {deg} {w}", tilt=t)
    return None


def _stereo_tilt_hint(div: dict, turned: bool = False) -> dict | None:
    """The camera step: the first tilt direction without a view tilted :data:`STEREO_TILT_DEG` or more, and how many
    such views are still wanted (one per direction; the grade needs one, the lens is pinned best by all four)."""
    missing = [t for t in TILT_NAMES if div[f"tilt_{t}"] == 0]
    if not missing:
        return None
    t = missing[0]
    n = len(missing)
    togo = f"{n} tilted view{'s' if n != 1 else ''} to go, one per direction"
    return _hint(f"{STEREO_TILT_WORDS[TURNED[t] if turned else t]}, about {STEREO_TILT_ASK}° ({togo})", tilt=t)


def _corner_centre(uv: Any) -> np.ndarray | None:
    uv = np.asarray(uv if uv is not None else np.zeros((0, 2)), np.float64).reshape(-1, 2)
    uv = uv[np.isfinite(uv).all(axis=1)]
    return uv.mean(axis=0) if len(uv) else None


def _region_hint(views: Sequence[Any], image_size: tuple[int, int], turned: bool = False) -> dict | None:
    """The camera step: the emptiest 3 x 3 region of either picture (views per region by the board's centre in each
    picture), from the picture that lacks more (fewest views there, then more empty regions); the words name the
    picture when the other one has a view there already. None when every region of both pictures has a view."""
    right = any(len(getattr(v, "corners_r", None) if getattr(v, "corners_r", None) is not None else ()) for v in views)
    cams = ("left", "right") if right else ("left",)
    counts = {c: {r: 0 for r in REGION_ORDER} for c in cams}
    for v in views:
        r = region_of(getattr(v, "center_uv", None), image_size)
        if r is not None:
            counts["left"][r] += 1
        if right:
            r = region_of(_corner_centre(getattr(v, "corners_r", None)), image_size)
            if r is not None:
                counts["right"][r] += 1

    def need(c: str) -> tuple:
        return min(counts[c].values()), -sum(n == 0 for n in counts[c].values()), cams.index(c)

    cam = min(cams, key=need)
    if min(counts[cam].values()) > 0:
        return None
    r = min(REGION_ORDER, key=lambda k: (counts[cam][k], REGION_ORDER.index(k)))
    seen = (2 - r[0], 2 - r[1]) if turned else r
    other = "right" if cam == "left" else "left"
    if right and counts[other][r] > 0:
        side = {"left": "right", "right": "left"}[cam] if turned else cam  # upside down: the engine's left is the
        where = f"the {side} picture"                                         # person's right
    else:
        where = "the picture"
    h = _hint(f"Move the board to {REGION_NAMES[seen]} of {where}", region=r)
    h["camera"] = cam
    return h


def cut_off(d: Detection | None, n_corners: int) -> str | None:
    """The camera step: the picture ("left" / "right", the engine's) that misses part of the board seen in the other
    one, or None: it shows :data:`CUT_OFF_GAP` of the board's ``n_corners`` fewer than the other picture, or under
    half of them and a few fewer than the other. Words only: such a view is still taken (the edges of the pictures need views)."""
    if d is None or d.kind != "stereo" or d.ids_r is None or n_corners <= 0:
        return None
    nl, nr = len(d.ids_l), len(d.ids_r)
    if max(nl, nr) == 0 or nl == nr:
        return None
    few, gap = min(nl, nr), abs(nl - nr)
    # under half: a few corners fewer is enough to tell which (a board cut off in both is the old sentence)
    if gap >= CUT_OFF_GAP * n_corners or (few < 0.5 * n_corners and gap >= 0.05 * n_corners):
        return "right" if nr < nl else "left"
    return None


def cut_off_words(side: str, turned: bool = False) -> str:
    """"Part of the board is missing in the right picture" (``side`` is the engine's camera)."""
    seen = {"left": "right", "right": "left"}[side] if turned else side
    return f"Part of the board is missing in the {seen} picture"


def _line_hint(d: Detection) -> dict | None:
    """What to do about the first problem of :func:`line_problems`: too many lines, a line too
    wide, or the first laser line that misses the margin."""
    names = tuple(d.names or STANDARD_LINES)
    pts = d.line_points or {}
    if d.crowded:
        return _hint(TOO_MANY_HINT)
    auto = d.auto_level
    verdicts = exposure_verdicts(d) if auto is not None else {}
    for fam, (n, _px) in (d.too_wide or {}).items():
        members = families(names).get(fam, [fam])
        if auto is not None:  # the brightness is the session's: only the focus is left to do
            if verdicts.get(fam) == "bright" and not (auto.get(fam) or {}).get("floor"):
                continue
            return _hint(f"Focus {'each' if n > 1 else 'the'} laser: {FOCUS_HINT}")
        if n > 1:
            who = f"the {fam} lasers"
        elif len(members) == 1:
            who = f"the {line_label(members[0])} laser"
        else:
            who = f"the {fam} laser with the wide line"
        return _hint(f"Lower the brightness of {who}: {BRIGHTNESS_STEPS} If the line{'s stay' if n > 1 else ' stays'} "
                     f"wide, focus {'each' if n > 1 else 'the'} laser: {FOCUS_HINT}")
    if auto is not None and _too_much_light(d, verdicts):
        return _hint(TOO_MUCH_LIGHT_HINT)
    for fam, members in families(names).items():
        where = _MARGIN_WHERE[fam]
        if len(members) == 1 or all(pts.get(m) is not None for m in members):
            for m in members:
                n = int(pts[m]) if pts.get(m) is not None else int((d.margin or {}).get(fam, 0))
                if n < LINE_MIN_POINTS:
                    return _hint(f"Move or turn the board so the {line_label(m)} laser line crosses the white margin {where}")
        else:
            found = sum(c >= LINE_MIN_POINTS for c in (d.lines_found or {}).get(fam, []))
            if found < len(members):
                return _hint(f"Only {found} of the {len(members)} {fam} laser lines cross{'es' if found == 1 else ''} "
                             f"the white margin: move or turn the board so each one crosses it {where}")
    return None


def _view_names(views: Sequence[Any]) -> tuple:
    for v in views:
        pts = getattr(v, "line_points", None)
        if pts:
            return tuple(pts)
    return tuple(STANDARD_LINES)


def next_hint(kind: str, d: Detection | None, views: Sequence[Any], image_size: tuple[int, int],
              target_views: tuple[int, int], turned: bool = False, fit_max_tilt: float | None = None) -> dict | None:
    """What to do next (CalibHint), or None for the IMU. ``turned`` ([camera] upside_down): the words name places and
    tilts as the person sees the turned picture; the hint's ``region`` stays in the camera's picture (the app turns
    it with the picture). ``fit_max_tilt``: the camera step's live fit's largest tilt (the grade's own number), used
    for "tilt first" instead of the views' live tilts."""
    if kind == "imu":
        return None
    div = diversity(kind, views)
    if kind in ("lasers", "check") and d is not None and d.T_cb is not None:
        h = _line_hint(d)
        if h is not None:
            return h
    if kind == "stereo":
        tilts = [float(t) for t in (getattr(v, "tilt_deg", None) for v in views) if t is not None]
        top = fit_max_tilt if fit_max_tilt is not None else (max(tilts) if tilts else None)  # None: not measured yet
        if len(views) >= TILT_FIRST_VIEWS and top is not None and top < STEREO_TILT_DEG:
            h = _stereo_tilt_hint(div, turned)  # what the grade misses first: no view is tilted enough
            if h is not None:
                return h
        h = _region_hint(views, image_size, turned)
        if h is not None:
            return h
        h = _stereo_tilt_hint(div, turned)
        if h is not None:
            return h
        h = _distance_hint(kind, d, div)
        if h is not None:
            return h
    elif kind == "lasers" and len(views) < target_views[1]:  # at the upper limit: finish (below)
        names = tuple(d.names) if d is not None and d.names else _view_names(views)
        unseen = [n for n in names if len(views) >= UNSEEN_AFTER and not any(_view_shows(v, n) for v in views)]
        if len(unseen) == len(names):  # views that carry no line counts (a view is only taken with its lines on)
            unseen = []
        h = _ends_hint(d, views, [n for n in names if n not in unseen], image_size)
        if h is not None:
            return h
        if unseen:  # never asked for for ever: said, with the way out
            labels = [line_label(n) for n in unseen]
            who = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
            return _hint(UNSEEN_HINT.format(who=who, s="s" if len(unseen) > 1 else "", finish=finish_label(kind)))
        h = _tilt_hint(div, "15–30°", turned=turned)
        if h is not None:
            return h
    elif kind == "check":
        h = _distance_hint(kind, d, div)
        if h is not None:
            return h
    lo, hi = target_views
    finish = finish_label(kind)
    if len(views) >= hi:
        if kind == "lasers":  # never asked for for ever, but said: without them the result is "not enough views yet"
            names = tuple(d.names) if d is not None and d.names else _view_names(views)
            ends = missing_ends(views, names)
            if ends:
                return _hint(f"Enough views: press {finish}, or first add {_missing_words(ends, names)}: there is none yet")
        return _hint(f"Enough views: press {finish}")
    if len(views) >= lo:
        return _hint(f"Good coverage: add a few more varied views, or press {finish}")
    return _hint("Add more views: new places, distances and tilts")


# --------------------------------------------------------------------------- the camera step's live fit
def fit_stereo_corners(pairs: Sequence[tuple], spec: Any, image_size: tuple[int, int],
                       min_corners: int = MIN_COMMON) -> tuple[Any, dict]:
    """The camera calibration of :func:`ohs.calib.stereo.calibrate_stereo` plus its
    :func:`~ohs.calib.stereo.rectification_check`, from corners already found: ``pairs`` is one
    ``(corners_l, ids_l, corners_r, ids_r)`` per view, as the live detector found them on the same raw pictures
    (``detect_charuco``, what the engine finds again). The same steps, limits and report keys as the engine (a test
    keeps them equal), without reading the pictures again: about a second for 25 views. Raises ``ValueError`` with
    too few usable views, as the engine does."""
    from ohs.calib import stereo as S
    from ohs.calib.board import board_corner_points
    from ohs.types import StereoCalibration

    size = (int(image_size[0]), int(image_size[1]))
    rejected: list[dict] = []
    left_views: list = []
    right_views: list = []
    for k, (ul, il, ur, ir) in enumerate(pairs):
        for uv, ids, name, bucket in ((ul, il, "left", left_views), (ur, ir, "right", right_views)):
            ids = np.zeros(0, np.int64) if ids is None else np.asarray(ids).reshape(-1)
            uv = np.zeros((0, 2), np.float32) if uv is None else np.asarray(uv, np.float32).reshape(-1, 2)
            reason = S._usable(ids, spec, min_corners)
            if reason is None:
                bucket.append(S._View(k, ids.astype(int), uv))
            else:
                rejected.append({"pair": k, "camera": name, "reason": reason})
    cam_l, used_l, rej_l = S._calibrate_camera(left_views, spec, size, "left", min_corners)
    cam_r, used_r, rej_r = S._calibrate_camera(right_views, spec, size, "right", min_corners)
    rejected += rej_l + rej_r
    by_pair_r = {v.pair: v for v in used_r}
    stereo_pairs: list[int] = []
    obj, img1, img2 = [], [], []
    corners3d = board_corner_points(spec).astype(np.float32)
    for vl in used_l:
        vr = by_pair_r.get(vl.pair)
        if vr is None:
            continue
        common, il, ir = np.intersect1d(vl.ids, vr.ids, assume_unique=True, return_indices=True)
        reason = S._usable(common, spec, min_corners)
        if reason is not None:
            rejected.append({"pair": vl.pair, "camera": "stereo", "reason": f"common corners: {reason}"})
            continue
        stereo_pairs.append(vl.pair)
        obj.append(corners3d[common].reshape(-1, 1, 3))
        img1.append(vl.uv[il].astype(np.float32).reshape(-1, 1, 2))
        img2.append(vr.uv[ir].astype(np.float32).reshape(-1, 1, 2))
    if len(stereo_pairs) < S.MIN_VIEWS:
        raise ValueError(f"only {len(stereo_pairs)} views of both cameras with >= {min_corners} common corners, "
                         f"need at least {S.MIN_VIEWS}")
    import cv2

    K1, D1, K2, D2 = cam_l["K"], cam_l["D"], cam_r["K"], cam_r["D"]
    rms_fixed, _, _, _, _, R, T, pv_fixed = S._stereo_step(obj, img1, img2, K1, D1, K2, D2, size, np.eye(3),
                                                           np.zeros(3), cv2.CALIB_FIX_INTRINSIC)
    if not (np.isfinite(rms_fixed) and np.all(np.isfinite(R)) and np.all(np.isfinite(T))):
        raise ValueError("the two cameras could not be worked out from these views")
    rms_j, K1j, D1j, K2j, D2j, Rj, Tj, pv_j = S._stereo_step(
        obj, img1, img2, K1, D1, K2, D2, size, R, T, cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_USE_EXTRINSIC_GUESS)
    finite = all(np.all(np.isfinite(a)) for a in (K1j, D1j, K2j, D2j, Rj, Tj)) and np.isfinite(rms_j)
    focal_shift = max(abs(K1j[0, 0] / K1[0, 0] - 1.0), abs(K2j[0, 0] / K2[0, 0] - 1.0)) if finite else np.inf
    if finite and rms_j <= rms_fixed * 1.02 + 1e-6 and focal_shift < 0.05:
        K1, D1, K2, D2, R, T, rms, per_view = K1j, D1j, K2j, D2j, Rj, Tj, rms_j, pv_j
        joint = "applied"
    else:
        rms, per_view = rms_fixed, pv_fixed
        joint = "rejected"
    calib = StereoCalibration.build(size, K1, D1, K2, D2, R, T, rms=rms, alpha=0.0)
    tilts = S._tilts_deg(list(cam_l["rvecs"]) + list(cam_r["rvecs"]))
    poses = []
    for v, r in zip(used_l, cam_l["rvecs"]):  # each view's board pose in the left camera (for the live tilt)
        Rb, _ = cv2.Rodrigues(np.asarray(r, np.float64))
        face = -Rb[:, 2]
        poses.append({"pair": int(v.pair), "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(Rb[2, 2]), 0.0, 1.0)))),
                      "face": (face / max(float(np.linalg.norm(face)), 1e-12)).tolist()})
    report = {
        "rms": float(rms), "rms_fixed_intrinsics": float(rms_fixed), "rms_left": cam_l["rms"],
        "rms_right": cam_r["rms"], "joint_refinement": joint,
        "per_view_errors": [{"pair": int(p), "left": float(e[0]), "right": float(e[1])}
                            for p, e in zip(stereo_pairs, per_view)],
        "views_total": len(pairs), "views_used": len(stereo_pairs), "views_rejected": rejected,
        "coverage_left": S._coverage(used_l, size), "coverage_right": S._coverage(used_r, size),
        "max_tilt_deg": float(tilts.max()) if len(tilts) else 0.0,
        "median_tilt_deg": float(np.median(tilts)) if len(tilts) else 0.0,
        "baseline_mm": float(np.linalg.norm(T)), "fx_left": float(K1[0, 0]), "fx_right": float(K2[0, 0]),
        "rectification_check": _rect_check_corners(calib, pairs, spec, min_corners),
        "left_poses": poses,
        "swapped": bool(float(np.asarray(T, np.float64).reshape(-1)[0]) > 0.0),  # the grade's "failed" (T_x > 0)
    }
    return calib, report


def _rect_check_corners(calib: Any, pairs: Sequence[tuple], spec: Any, min_corners: int) -> dict:
    """:func:`ohs.calib.stereo.rectification_check`'s two numbers (``mean_abs_dv_px``, ``scale_error_pct``) from
    corners already found (the same steps)."""
    import cv2

    from ohs.calib import stereo as S
    from ohs.calib.board import board_corner_points

    K_rect = calib.K_rect
    f, cx, cy, B = K_rect[0, 0], K_rect[0, 2], K_rect[1, 2], calib.baseline
    cx2 = calib.P2[0, 2]
    corners3d = board_corner_points(spec)
    dv_all: list[np.ndarray] = []
    ratios: list[float] = []
    for ul, il_, ur, ir_ in pairs:
        if il_ is None or ir_ is None:
            continue
        uv_l, ids_l = np.asarray(ul).reshape(-1, 2), np.asarray(il_).reshape(-1)
        uv_r, ids_r = np.asarray(ur).reshape(-1, 2), np.asarray(ir_).reshape(-1)
        common, il, ir = np.intersect1d(ids_l, ids_r, assume_unique=True, return_indices=True)
        if len(common) < min_corners:
            continue
        rl = cv2.undistortPoints(uv_l[il].reshape(-1, 1, 2).astype(np.float64), calib.K1, calib.D1,
                                 R=calib.R1, P=calib.P1, criteria=S._UNDISTORT_CRITERIA).reshape(-1, 2)
        rr = cv2.undistortPoints(uv_r[ir].reshape(-1, 1, 2).astype(np.float64), calib.K2, calib.D2,
                                 R=calib.R2, P=calib.P2, criteria=S._UNDISTORT_CRITERIA).reshape(-1, 2)
        dv_all.append(rl[:, 1] - rr[:, 1])
        disp = (rl[:, 0] - cx) - (rr[:, 0] - cx2)
        valid = disp > 1e-3
        if valid.sum() >= 3:
            Z = f * B / disp[valid]
            X = np.stack([(rl[valid, 0] - cx) * Z / f, (0.5 * (rl[valid, 1] + rr[valid, 1]) - cy) * Z / f, Z], axis=1)
            Pb = corners3d[common[valid]]
            iu, ju = np.triu_indices(len(X), k=1)
            d_true = np.linalg.norm(Pb[iu] - Pb[ju], axis=1)
            d_est = np.linalg.norm(X[iu] - X[ju], axis=1)
            sel = d_true >= 2.0 * spec.square_mm
            if sel.any():
                ratios.append(float(np.median(d_est[sel] / d_true[sel])))
    if not dv_all:
        return {"mean_abs_dv_px": None, "scale_error_pct": None}
    dv = np.concatenate(dv_all)
    return {"mean_abs_dv_px": float(np.mean(np.abs(dv))),
            "scale_error_pct": float((np.median(ratios) - 1.0) * 100.0) if ratios else None}


#: the engine's limit (``ohs.app.calib_flow.stereo_from_recording``): a session of more views is thinned to these
FIT_MAX_VIEWS = 60
FIT_MIN_CORNERS = 8


def fit_selection(views: Sequence[Any], max_views: int = FIT_MAX_VIEWS,
                  min_corners: int = FIT_MIN_CORNERS) -> list:
    """The views the engine calibrates from: all of them, or past ``max_views`` those whose left picture shows
    ``min_corners`` corners, thinned evenly to ``max_views`` (``calib_flow.stereo_from_recording``, the same steps)."""
    from ohs.app.calib_flow import _thin

    views = list(views)
    if len(views) <= max_views:
        return views
    usable = [k for k, v in enumerate(views) if len(getattr(v, "ids_l", None) if getattr(v, "ids_l", None) is not None
                                                     else ()) >= min_corners]
    return [views[k] for k in _thin(usable, max_views)]


class LiveStereoFit:
    """The camera step's fit so far (:func:`fit_stereo_corners`), worked out again in its own thread whenever the
    captured views change (``want``, from the live loop; a request while one runs replaces the waiting one). From
    :data:`ohs.calib.stereo.MIN_VIEWS` views on. ``result()``: ``{"indices": view indices, "report": dict or None,
    "failed": bool}`` of the newest finished fit (failed: too few views of both cameras, in the log), or None. ``on_done(result)`` is called in that
    thread after each fit."""

    def __init__(self, spec: Any, on_done: Any = None) -> None:
        self.spec = spec
        self._on_done = on_done
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._want: tuple | None = None  # (indices, pairs, image size) waiting
        self._busy: tuple | None = None  # the indices being fitted
        self._result: dict | None = None
        self._thread: threading.Thread | None = None

    def want(self, views: Sequence[Any], image_size: tuple[int, int]) -> None:
        from ohs.calib.stereo import MIN_VIEWS

        idx = tuple(int(v.index) for v in views)
        with self._lock:
            if len(idx) < MIN_VIEWS:
                self._want, self._result = None, None
                return
            if (self._result is not None and self._result["indices"] == idx) or self._busy == idx \
                    or (self._want is not None and self._want[0] == idx):
                return
            sel = fit_selection(views)  # past 60 views: the engine's own choice
            pairs = [(np.array(v.corners_l), np.array(v.ids_l),
                      None if v.corners_r is None else np.array(v.corners_r),
                      None if v.ids_r is None else np.array(v.ids_r)) for v in sel]
            self._want = (idx, pairs, (int(image_size[0]), int(image_size[1])), tuple(int(v.index) for v in sel))
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="ohs-calib-fit", daemon=True)
                self._thread.start()
        self._wake.set()

    def result(self) -> dict | None:
        with self._lock:
            return self._result

    def settled(self, timeout: float) -> bool:
        """Wait until nothing is waiting or running (tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if self._want is None and self._busy is None:
                    return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(1.0)
            self._wake.clear()
            with self._lock:
                job, self._want = self._want, None
                self._busy = job[0] if job is not None else None
            if job is None:
                continue
            idx, pairs, size, fit_idx = job
            try:
                calib, report = fit_stereo_corners(pairs, self.spec, size)
                report["frame_indices"] = list(fit_idx)
                res = {"indices": idx, "fit_indices": fit_idx, "report": report, "failed": False,
                       "lens": (size, np.asarray(calib.K1, np.float64), np.asarray(calib.D1, np.float64))}
            except ValueError as e:  # too few views of both cameras: said by the checklist's rows, the words in the log
                log.info("the live camera fit of %d views: %s", len(idx), e)
                res = {"indices": idx, "report": None, "failed": True}
            except Exception:  # words only: the grade at the end is the engine's own
                log.exception("the live camera fit failed")
                res = {"indices": idx, "report": None, "failed": True}
            with self._lock:
                self._busy = None
                if self._want is None or self._want[0] != idx:  # still the newest set, or an older one superseded
                    self._result = res
                else:
                    continue
            if self._on_done is not None and not self._stop.is_set():
                try:
                    self._on_done(res)
                except Exception:
                    log.exception("telling the session about the live fit failed")


def stereo_checklist(views: Sequence[Any], image_size: tuple[int, int], fit: dict | None,
                     turned: bool = False) -> list[dict]:
    """The camera step's live checklist (CalibCheck rows): the rows the grade judges
    (:func:`ohs.server.calib_results.stereo_checks`, the same labels and limits), from the live fit when it is of
    exactly these views, else from what the captured views show (coverage of each picture, views, the largest tilt
    seen live) with the fit's own rows from the last fit (``pending`` True) or "after 4 views". A row's ``ok``:
    True green, False not yet, None not known yet."""
    from ohs.server.calib_results import STEREO_PENDING, stereo_checks

    idx = tuple(int(v.index) for v in views)
    current = fit is not None and fit.get("indices") == idx and fit.get("report") is not None
    if current:
        rows = stereo_checks(fit["report"], turned)
        for r in rows:
            r["pending"] = False
        return rows
    cov = coverage(views, image_size, True)
    tilts = [float(t) for t in (getattr(v, "tilt_deg", None) for v in views) if t is not None]
    est = {"views_used": len(views), "views_total": len(views),
           "coverage_left": cov["left_pct"] / 100.0 if views else None,
           "coverage_right": cov["right_pct"] / 100.0 if views and cov["right_pct"] is not None else None,
           "max_tilt_deg": max(tilts) if tilts else None}
    last = fit.get("report") if fit is not None else None
    pending = dict(STEREO_PENDING)
    if views and not tilts:  # a first calibration: the tilt is measured with the live fit's lens
        pending["tilt"] = "after 4 views"
    if last is None and fit is not None and fit.get("failed"):
        pending["tilt"] = "not worked out yet"
    if last is not None:
        if last.get("max_tilt_deg") is not None:
            est["max_tilt_deg"] = max([float(last["max_tilt_deg"])] + tilts)
        est["rms"] = last.get("rms")
        est["rectification_check"] = last.get("rectification_check")
    elif fit is not None and fit.get("failed"):
        pending.update(fit="not worked out yet", height="not worked out yet", scale="not worked out yet")
    rows = stereo_checks(est, turned, pending)
    for r in rows:  # estimates until the fit of exactly these views: never "good" yet (the views used, the coverage
        r["pending"] = True  # of the views used and the fit's rows can all change with it)
    return rows


def apply_fit(views: Sequence[Any], fit: dict | None, detector: Any = None) -> None:
    """The camera step's live fit finished (of exactly ``views``): each view's tilt and facing from the fit's left
    lens, so the views' tilts are measured ones on a first calibration (a nominal lens reads them low), and the
    detector's live tilt from now on (:meth:`BoardDetector.use_lens`, when no saved calibration fits). With a saved
    calibration the views keep the tilts they were captured with."""
    if not fit or not fit.get("report"):
        return
    if detector is not None and fit.get("lens") is not None:
        detector.use_lens(fit["lens"][1], fit["lens"][2], fit["lens"][0])
    if detector is not None and fit.get("lens") is not None and detector.saved_lens(fit["lens"][0]):
        return
    order = list(fit.get("fit_indices") or fit.get("indices") or ())
    by_view = {int(v.index): v for v in views}
    for p in fit["report"].get("left_poses", []):
        v = by_view.get(int(order[int(p["pair"])])) if int(p["pair"]) < len(order) else None
        if v is not None:
            v.tilt_deg = p["tilt_deg"]
            v.face = np.asarray(p["face"], np.float64)


def fit_flags(fit: dict | None) -> dict[int, dict]:
    """``{view index: {"error_px", "bad"}}`` from the live fit: the same per-view errors and "bad" (far worse than
    the others) as the grade's ``per_view`` (calib_results), so a bad view is known while capturing."""
    if not fit or not fit.get("report"):
        return {}
    from ohs.server.calib_results import _stereo_per_view

    return {int(p["index"]): {"error_px": p["error_px"], "bad": bool(p["bad"])}
            for p in _stereo_per_view(fit["report"], list(fit.get("fit_indices") or fit["indices"]))}


def bad_view_hint(views: Sequence[Any], turned: bool = False) -> dict | None:
    """The camera step: the first captured view the live fit calls bad, to remove now (one instruction)."""
    bad = [v for v in views if getattr(v, "bad", False)]
    if not bad:
        return None
    v = bad[0]
    more = f" ({len(bad)} views fit badly)" if len(bad) > 1 else ""
    return _hint(f"View {int(v.index) + 1} fits much worse than the others, perhaps blurred: remove it with its × in "
                 f"the row of views below{more}")


RED_ROW_ORDER = ("swapped", "coverage_left", "coverage_right", "tilt", "views", "fit", "height", "scale")


def _coverage_hint(views: Sequence[Any], image_size: tuple[int, int], cam: str, turned: bool) -> dict | None:
    """The camera step: the 3 x 3 place of ``cam``'s picture with the most empty 8 x 8 cells (no corner of any view
    there yet), named in words with the picture."""
    cov = coverage(views, image_size, True)
    cells = cov[cam]
    if cells is None:
        return None
    w, h = (float(v) for v in image_size)
    empty = {r: 0 for r in REGION_ORDER}
    for k, n in enumerate(cells):
        if n == 0:
            r = region_of(np.array([(k % GRID + 0.5) * w / GRID, (k // GRID + 0.5) * h / GRID]), image_size)
            if r is not None:
                empty[r] += 1
    r = max(REGION_ORDER, key=lambda k: (empty[k], -REGION_ORDER.index(k)))
    if empty[r] == 0:
        return None
    seen = (2 - r[0], 2 - r[1]) if turned else r
    side = {"left": "right", "right": "left"}[cam] if turned else cam
    hint = _hint(f"Move the board to {REGION_NAMES[seen]} of the {side} picture: its corners have not reached "
                 "there yet", region=r)
    hint["camera"] = cam
    return hint


def red_row_hint(rows: Sequence[dict], views: Sequence[Any], image_size: tuple[int, int],
                 turned: bool = False, target_lo: int | None = None) -> dict | None:
    """The camera step: the next thing to do for the first red row of the checklist (``ok`` False), or None.
    ``target_lo``: the view count wanted; from there more views do not mend the height row, so it says what does."""
    red = {r["key"] for r in rows if r.get("ok") is False}
    for key in RED_ROW_ORDER:
        if key not in red:
            continue
        if key == "swapped":
            return _hint("Left and right cameras are swapped: turn on “Swap left and right” in Setup, Connect, "
                         "connect again and start over")
        if key in ("coverage_left", "coverage_right"):
            h = _coverage_hint(views, image_size, key.split("_")[1], turned)
            if h is not None:
                return h
            continue
        if key == "tilt":
            h = _stereo_tilt_hint(diversity("stereo", views), turned)
            if h is not None:
                return h
            return _hint(f"{STEREO_TILT_WORDS['up']}, about {STEREO_TILT_ASK}°", tilt="up")
        if key == "views":
            return _hint(f"Add more views at new places, distances and tilts: {STEREO_VIEWS} must count")
        if key == "fit":
            return _hint("The corners fit loosely: hold the board and the scanner still for each view, check the "
                         "board is flat, and remove views marked bad")
        if key == "height":
            if target_lo is not None and len(views) >= int(target_lo):
                return _hint("Left and right still do not match in height: hold the board still for each view, and "
                             f"if this row stays red, press {finish_label('stereo')} and remove the worst views on the "
                             "result page, or start the step over")
            return _hint("Left and right do not match in height yet: add tilted views near the edges of both "
                         "pictures")
        if key == "scale":
            return _hint("The measured board size is off: check the printed 100 mm bar (print check)")
    return None


def _generic(h: dict | None) -> bool:
    """A hint that only counts views ("Good coverage …", "Enough views …", "Add more views …"): no place, tilt or
    distance."""
    return h is None or (h.get("region") is None and h.get("tilt") is None and h.get("distance") is None
                         and h.get("camera") is None)


def stereo_live(msg: dict, d: Detection, views: Sequence[Any], fit: dict | None, n_corners: int,
                turned: bool = False) -> None:
    """The camera step's additions to the live message (additive fields): ``checklist`` (:func:`stereo_checklist`),
    ``cut_off`` (the engine's camera whose picture misses part of the board now, or None) and, while a captured
    view fits badly, the hint to remove it (first: one instruction at a time)."""
    report = fit.get("report") if fit is not None else None
    if report is not None and report.get("max_tilt_deg") is not None and msg.get("target_views"):
        lo, hi = msg["target_views"]  # "tilt first" judged by the fit's own largest tilt (both cameras, exact lens)
        msg["hint"] = next_hint("stereo", d, views, d.image_size, (int(lo), int(hi)), turned,
                                fit_max_tilt=float(report["max_tilt_deg"]))
    msg["checklist"] = stereo_checklist(views, d.image_size, fit, turned)
    if _generic(msg.get("hint")):  # "Good coverage … press Finish" while a row is red: that row instead
        lo = int(msg["target_views"][0]) if msg.get("target_views") else None
        h = red_row_hint(msg["checklist"], views, d.image_size, turned, target_lo=lo)
        failing = fit is not None and fit.get("failed") and fit.get("report") is None
        if h is None and failing and msg.get("target_views") and len(views) >= int(msg["target_views"][0]):
            h = _stereo_tilt_hint(diversity("stereo", views), turned)  # no fit to measure the tilt: ask for it anyway
        if h is not None:
            msg["hint"] = h
    msg["cut_off"] = cut_off(d, n_corners)
    h = bad_view_hint(views, turned)
    if h is not None:
        msg["hint"] = h
