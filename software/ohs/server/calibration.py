"""Calibration sessions of the setup wizard (APP_API.md, "M2: setup and calibration").

:class:`CalibrationSession` is a device *sink* like :class:`~ohs.server.session.ScanSession`
(``seed_imu`` / ``on_frame`` / ``on_imu`` / ``on_event``) for one kind: ``stereo``, ``lasers``,
``check`` (views) or ``imu`` (a continuous recording). Laser focusing (``focus``, X4m) is a session of its own,
:class:`ohs.server.calib_focus.FocusSession`, that the manager starts, routes and ends like these; so is the "record and
move" calibration (``sweep``), :class:`ohs.server.calib_sweep_session.SweepSession`, cameras, lasers and motion sensor from one
recording.

Threads:

* the **device threads** call the sink methods: the newest frame goes to a latest-only slot; while
  the IMU step records, every frame, IMU sample and event also goes to the recorder.
* ``ohs-calib`` (processing) owns the :class:`~ohs.server.calib_guide.BoardDetector`: per frame it
  detects the board, tracks steadiness, decides auto-captures, and publishes the ``calib`` live
  message (about 10 Hz) and the ``preview:calib_left`` / ``preview:calib_right`` images (about
  9 Hz, through ``ohs-calib-preview``, which downscales to 640 px and encodes the JPEGs).

**Views** (stereo, lasers, check) go at once into a snapshot recording folder
(:class:`SnapshotRecording`, the ordinary recording format of ARCHITECTURE.md section 6):
the PNG is written, then ``frames.csv`` and ``meta.json`` are rewritten (temporary file +
rename), so the folder is complete after every capture or delete. Frame numbers are the view
indices: 0, 1, 2... in capture order, never reused, so a deleted view leaves a gap. lasers / check
include the target's calibration as ``calibration.json``. Device target:
``<paths.scans_dir>/calibration/<kind>-YYYYmmdd-HHMMSS/`` (like ``ohs calibrate``); simulator:
``<data_dir>/sim/calibration/...``.

**Auto-capture** (stereo, lasers, check): a view is taken when it is usable, steady and new
(:mod:`ohs.server.calib_guide`), at least 1 s of frame time after the previous capture, until the
upper target view count. A manual capture needs only a usable view and a frame not captured yet.

**One laser at a time** (lasers, when every laser has its own channel: ``[lasers] own_channels``
with a family of two, and a Pico with firmware 1.2.0, or the simulator): a capture first keeps the
frame with every laser on (the view the guide judged), then walks the configured lasers' channels
in the board's channel order (v, h, v2, h2). Before each channel every laser is switched off until
a frame (with a board pose) shows no laser line on the margin: the camera then shows the new state, so no
later frame can be from before the switch, whatever its lag and whichever family each channel draws.
Then the channel is lit alone, and the first frame with a board pose, no blur and exactly one family with at least ``LINE_MIN_POINTS`` margin points (the other
fewer) is kept, waiting up to :data:`BURST_WAIT_S` per phase. No settle frames are needed (a frame
from before a switch shows the previous state, and is waited for); :data:`BURST_SETTLE_FRAMES` is no
longer used by the burst. **A frame is named by what it
shows**, not by the channel: within a family, the configured names of that family in their order
go to the channels that draw it in channel order (on a build wired as named, every channel keeps
its name). When a family draws more lines than the settings have lasers of it, the view is refused
with what each channel drew; when a channel draws another family than its name, the stored view
logs the table (channel -> line seen -> name given; once, and again only when it changes) and the
session tells it once. Which family each channel draws is the session's, from its first stored view:
a later view where a channel's line reads as the other family is refused (while the session has
views). Channel order is the board's (v, h, v2, h2), each name on the channel
``LasersConfig.channel_of`` gives it. Then it lights them
all again. The laser solve uses each one-laser frame on its own, so a hand-held scanner may drift
meanwhile, up to :data:`BURST_MOVE_PX` (corners against the judged frame, scaled with the picture
width); beyond that nothing is captured. A frame is also waited for when the board moved faster
than the lasers step's speed rule since the previous frame (``calib_guide.speed_ok``: blur). When a
laser's wait runs out, or the burst its :data:`BURST_DEADLINE_S` (also when no frame comes: the
processing thread checks it while it waits), the 409 says what was wrong last
(no board, too fast, the line off the margin, or the pictures came too slowly, also for frames from
before the switch). Every refused burst is logged (INFO, with its numbers per frame looked at), and
a refused automatic one is told with ``notify`` (at most every :data:`BURST_NOTICE_S`); every
stored view is logged too. The view's one-laser frames go into the snapshot recording with indices from
:data:`BURST_INDEX0` on, and ``meta["lit"]`` says which laser each shows and which view it belongs
to; the laser solve then uses only those (``ohs.app.calib_flow``). A manual capture waits for its
frames (at most :data:`BURST_TIMEOUT_S`).

**IMU**: ``armed`` -> ``imu_start`` -> ``recording`` (every frame, the IMU and events through
:class:`ohs.app.live.Recorder`, with the IMU history of the last second) -> ``imu_stop`` ->
``capturing`` (ready to solve). Phases by frame time since the first recorded frame: still for
2 s, then rotate; stopping needs 22 s (2 s still + 20 s of rotation); it stops by itself at 62 s.
On the simulator, ``imu_start`` restarts the virtual scanner's script, so its still phase lines up.

:class:`CalibrationManager` is what :class:`~ohs.server.studio.Studio` calls: start (the rules:
no scan, a camera or the simulator, the stereo calibration first, the IMU for imu), capture,
delete, auto, imu start / stop, solve (the ``calibrate`` job via ``capture.run_flow``, then
:func:`ohs.server.calib_results.build_result`), continue, save (``capture.merge_calibration`` +
``capture.save_calibration``, with a ``.bak``), cancel. Emitters: the kind's profile while
capturing, off while solving and after every exit. The simulator switches to the kind's virtual
board on start and back to the scan demo on save or cancel.

**Camera exposure** (lasers, check; a real camera with DirectShow / Media Foundation units; X4d):
under automatic exposure the white page sits near 220 and a laser line on it cannot be read. The
step sets ``camera.calib_exposure`` (default -6, 15.6 ms; "off": the step leaves the camera alone) at
its start and while capturing steps it by the page's level (``Detection.paper``): one step shorter
above :data:`~ohs.server.calib_guide.EXPOSURE_PAPER_BRIGHT_DN`, one longer below
:data:`~ohs.server.calib_guide.EXPOSURE_PAPER_DARK_DN` (or the whole picture that dark, the board
lost), within :data:`EXPOSURE_RANGE`, at most every :data:`EXPOSURE_STEP_S`, never during a burst,
and a frame taken before a change is neither judged nor captured. At the longest and still too
dark it says to switch on more light (once a session, and as the live reason while the board is
lost). Every end (save, cancel, lost device, app closing, the solve) puts the camera back to its
configured state (``DeviceManager.restore_exposure``: ``camera.exposure``, or automatic); capturing
again after a solve sets the step's exposure again, but never once the step has ended (checked under
``_emit_lock``, like the emitters). After every send the next ``settle_frames`` frames are neither
judged nor captured. Without the board only a really dark picture (below
:data:`~ohs.server.calib_guide.EXPOSURE_SCENE_DARK_DN`) lengthens it. A camera stuck in ``grab()``
gets no send (2 s limit); a restore that was not sent is tried again at the next ``attach``, and
every camera open sends the configured state. The stereo and motion-sensor steps leave the
exposure alone.

Locking: lifecycle changes run under ``Studio._lock`` (so a scan and a calibration never start
together). ``CalibrationSession._lock`` guards the session's own state and is never held while
calling out (hub, devices, recorder close); ``_cap_lock`` serialises captures and deletes.
"""
from __future__ import annotations

import collections
import contextlib
import csv
import io
import json
import logging
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ohs import __version__
from ohs.server import calib_carry, calib_focus, calib_sweep_result
from ohs.server import calib_sweep_session as sweep
from ohs.server import calib_guide as guide
from ohs.server import calib_results
from ohs.server.devices import STILL_LIT_TEXT
from ohs.server.imaging import encode_jpeg
from ohs.server.jobs import failure_notice
from ohs.server.protocol import ApiError, jsonable, now_iso, preview_message
from ohs.server.setup import kept_verdict
from ohs.server.util import LatestWorker, RateMeter, join_thread, safe_call

__all__ = ["CalibrationSession", "CalibrationManager", "SnapshotRecording", "KINDS", "GUIDANCE", "TARGET_VIEWS",
           "MIN_VIEWS", "IMU_STILL_S", "IMU_MIN_S", "IMU_MAX_S"]

log = logging.getLogger(__name__)

#: focus: laser focusing (X4m, ohs.server.calib_focus); sweep: record and move (ohs.server.calib_sweep_session)
KINDS = ("stereo", "lasers", "imu", "check", "focus", "sweep")
TARGET_VIEWS = {"stereo": (15, 25), "lasers": (5, 10), "check": (3, 5), "imu": (0, 0), "focus": (0, 0), "sweep": (0, 0)}
MIN_VIEWS = {"stereo": 4, "lasers": 3, "check": 1, "imu": 0, "focus": 0, "sweep": 0}
IMU_STILL_S = 2.0
IMU_MIN_S = 22.0  # 2 s still + 20 s of rotation
IMU_MAX_S = 62.0  # 2 s still + 60 s of rotation
#: an IMU recording with a frame that could not be written has a gap: it is not worked out (see ``begin_solve``)
IMU_WRITE_FAILED = "Some frames of the motion sensor recording could not be written to the disk, so it cannot be used."
IMU_RECORD_AGAIN = "Free some disk space or use a faster disk, then record this step again."
LIVE_HZ = 10.0
PREVIEW_HZ = 9.0
PREVIEW_W = 640
THUMB_W = 240
MAX_LINE_POINTS = 200  # per laser line in the live message
IMU_FLOW_FRAMES = 600  # the IMU flow uses at most about this many frames (step)
#: the steps that warn when they start while the scanner is still warming up (X4l, ohs.calib.warmup): those whose
#: result moves with the temperature (the motion sensor's is not judged by it)
WARMUP_KINDS = ("stereo", "lasers", "check")
GUIDANCE = {
    "stereo": ("Hold the board 200–500 mm from the scanner in 15–25 different views: cover the corners and edges of "
               "both pictures and tilt it 20–45° in different directions. Hold still for half a second at each view."),
    "lasers": ("Hold the board near (about 200 mm, 8 in) and far (about 420 mm, 16 in) in two views each, at different "
               "tilts up to 30°, and once in between, with both laser lines crossing the white margin around the "
               "pattern."),
    "imu": ("Put the board on the table. Press Start, hold the scanner still for 2 s, then rotate it slowly about all "
            "three axes (±20–40°) for 20–60 s, keeping the board in view."),
    "check": "Hold the board near, in the middle and far away (3–5 views), with both laser lines on the page.",
}
_KIND_TITLE = {"stereo": "Camera calibration", "lasers": "Laser calibration", "imu": "Motion sensor calibration",
               "check": "Calibration check", "focus": calib_focus.TITLE, "sweep": sweep.TITLE}
_REASON_HINTS = (
    ("both cameras", "Hold the whole board in front of both cameras, 200–500 mm away."),
    ("not found", "Show the whole board to the camera and avoid reflections on it."),
    ("in view, but the app is set up for", guide.TOO_MANY_HINT),
    ("too wide to measure: out of focus", guide.FOCUS_ONLY_HINT),
    ("too wide to measure", guide.TOO_WIDE_HINT),
    ("too faint against the paper", guide.TOO_MUCH_LIGHT_HINT),
    ("margin", "Move or turn the board so the line crosses the blank paper around the pattern."),
    ("no camera image", "Wait a moment for the camera, then try again."),
)


_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


#: the steps as Setup names them (UX_PLAN glossary), in "the ... calibration"
_STEP_WORDS = {"stereo": "camera", "lasers": "laser", "imu": "motion sensor (IMU)", "check": "check"}
#: a session's states in words, in "the calibration is ..."
_STATE_WORDS = {"armed": "waiting for Start", "capturing": "capturing views", "recording": "recording",
                "solving": "being worked out", "result": "showing its result", "stopped": "over", "saved": "saved"}


def _state_words(state: str) -> str:
    return _STATE_WORDS.get(state, "busy")


def _busy_words(busy: Any) -> str:
    """What the device is doing (``Devices.busy``: "Connecting…", "Generating the simulator demo…"), in
    lower case for the middle of a sentence."""
    s = str(busy or "busy").strip().rstrip(".…")
    return s[:1].lower() + s[1:]


def _reason_hint(reason: str) -> str:
    return next((h for k, h in _REASON_HINTS if k in reason), "Move the board to a new place and try again.")


_NOW = object()  # _store: the session's laser level now
LEVEL_RETRY_S = 5.0  # an unanswered brightness EMIT is sent again after this long (frame time) ...
LEVEL_RETRY_MAX_S = 30.0  # ... doubling up to this while it stays unanswered


def _same_levels(a: Any, b: Any) -> bool:
    """Are two (vertical, horizontal) levels the same, as the control board takes them (whole percent)?"""
    return a is not None and b is not None and all(abs(float(x) - float(y)) <= 0.5 + 1e-6 for x, y in zip(a, b))


def _lit_points(d: Any, name: str) -> int:
    """Margin points of laser ``name`` in a frame where it is the only one lit: its family's count (the
    per-laser counts of a family of two need the calibrated planes); 0 without a board pose."""
    if getattr(d, "T_cb", None) is None or not d.margin:
        return 0
    return int(d.margin.get(guide._family(name), 0))


def _channel_order(names: Any, of: Callable[[str], Any] | None = None) -> list[str]:
    """The configured lasers (their channels) in the board's channel order (v, h, v2, h2), the same in
    every view and session: a laser's name only picks its channel here (``of``: ``LasersConfig.channel_of``
    of the settings, the rule the control board is driven by; default: the channel each name gives), what
    it draws is seen. With a wiring that puts a family's lasers on its channels in another order than they
    are listed (``[lasers] channels``), that family's lasers keep their listed order in their places, so
    that the first line of a family seen is named as the first laser of that family (``_given_names``)."""
    from ohs.app.config import LasersConfig
    from ohs.devices.pico import LASER_CHANNELS

    names = list(names)
    of = of or LasersConfig(lines=names).channel_of

    def rank(n: str) -> int:
        ch = of(n)
        return LASER_CHANNELS.index(ch) if ch in LASER_CHANNELS else len(LASER_CHANNELS)

    out = sorted(names, key=rank)
    for members in guide.families(names).values():
        slots = [i for i, n in enumerate(out) if n in members]
        for i, n in zip(slots, members):
            out[i] = n
    return out


def _family_points(d: Any) -> dict[str, int]:
    """Margin points per family in a frame (0 without a board pose)."""
    if getattr(d, "T_cb", None) is None or not d.margin:
        return {"vertical": 0, "horizontal": 0}
    return {f: int(d.margin.get(f, 0)) for f in ("vertical", "horizontal")}


def _given_names(lines: Any, drew: list) -> list[str] | None:
    """The names given to the channels lit so far, ``drew`` = [(channel, family seen)]: within a family the
    configured names of that family in their configured order, to its channels in channel order (module
    docstring). None when a family drew more lines than the configuration has lasers of it."""
    fams = guide.families(list(lines))
    used: dict[str, int] = {}
    out = []
    for _, fam in drew:
        k = used.get(fam, 0)
        names = fams.get(fam, [])
        if k >= len(names):
            return None
        out.append(names[k])
        used[fam] = k + 1
    return out


def _drew_words(drew: list) -> str:
    parts = [f"the {guide.line_label(ch)} laser drew a {fam} line" for ch, fam in drew]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _burst_misfit(lines: Any, drew: list) -> ApiError:
    """The families the channels drew do not fit the configured lasers."""
    fams = guide.families(list(lines))
    have = " and ".join(f"{len(v)} {f}" for f, v in fams.items())
    return ApiError(409, f"Not captured: the laser lines do not fit the settings ({have}): switched on alone, "
                         f"{_drew_words(drew)}", "Check Line lasers in Settings and how the lasers are wired, then "
                                                 "capture again")


def _wiring_notice(drew: list) -> str | None:
    """The session's notice when a channel draws another family than its name says (None: as named)."""
    odd = [(ch, fam) for ch, fam in drew if guide._family(ch) != fam]
    if not odd:
        return None
    return (f"The lasers are wired in another order than the settings say (switched on alone, {_drew_words(odd)}). "
            "The laser step allows for it. To light each laser by its own name, choose its wire under "
            "Settings › Line lasers › Wiring.")


_LINE_WORD = {"vertical": "an upright", "horizontal": "a level"}


def _chip(name: str) -> str:
    """A laser's name as the app's chips and Settings show it: "Vertical", "Vertical 2"."""
    fam = guide._family(name)
    rest = name[len(fam) + 1:].replace("_", " ")
    return fam.capitalize() + (f" {rest}" if rest else "")


def _turned_notice(drew: list) -> str | None:
    """Plain words for the lasers that, lit alone, drew a line of the other direction than their names say
    (``drew`` = [(laser lit, family seen)]), or None when none did: a laser turned in its holder, or on another
    wire than the settings say."""
    odd = [(n, fam) for n, fam in drew if guide._family(n) != fam]
    if not odd:
        return None
    lit = " and ".join(f"“{_chip(n)}”" for n, _ in odd)
    if len(odd) == 1:
        return (f"The laser lit for {lit} draws {_LINE_WORD.get(odd[0][1], 'another')} line. Turn that laser a quarter "
                "turn in its holder, or choose another wire for it under Settings › Line lasers › Wiring.")
    return (f"The lasers lit for {lit} draw lines of the other direction. Turn those lasers a quarter turn in their "
            "holders, or choose other wires for them under Settings › Line lasers › Wiring.")

def _burst_moved() -> ApiError:
    # hand-held: mostly the scanner still arriving at the spot right after "steady" (BRIEF6)
    return ApiError(409, "Not captured: the scanner or the board moved while the lasers took turns",
                    "Hold the scanner and the board still until the view is captured")


def _burst_turned(name: str, fam: str, before: str) -> ApiError:
    """A channel's line read as the other family than in the session's views before (module docstring)."""
    return ApiError(409, f"Not captured: a laser line was read as the other direction this time (the "
                         f"{guide.line_label(name)} laser drew a {fam} line, a {before} line in the views before)",
                    "Hold the scanner level and capture again")


def _burst_refusal(why: str | None, name: str) -> ApiError:
    """The 409 of a burst that ran out of frames or time, by what was wrong last (None: nothing, the
    pictures came too slowly)."""
    if why == "board":
        return ApiError(409, "Not captured: the board was not found while the lasers took turns",
                        "Keep the whole board in view until the view is captured")
    if why == "fast":
        return ApiError(409, "Not captured: the scanner or the board moved too fast while the lasers took turns",
                        "Hold steady for a moment until the view is captured")
    if why == "line":
        return ApiError(409, f"Not captured: the laser switched on as {guide.line_label(name)} showed no line on the "
                             "white margin while it was lit alone", "Keep every line on the paper around the pattern "
                                                                    "until the view is captured")
    if why == "stale":
        return ApiError(409, "Not captured: the pictures still showed the lasers from before each switch while the "
                             "lasers took turns", "Capture again. If it keeps happening, please report it")
    return ApiError(409, "Not captured: the pictures came too slowly while the lasers took turns",
                    "Close programs you do not need, then capture again")


def _level_notice(levels: dict, direction: str | None) -> str:
    """The one notice of a laser step whose brightness the session set (module docstring)."""
    def pct(v: float) -> str:
        return f"{v:.1f} %".replace(".0 %", " %") if v < 10 else f"{v:.0f} %"

    vals = [float(v) for v in levels.values()]
    if len(set(round(v, 1) for v in vals)) == 1:
        what = pct(vals[0])
    else:
        what = " and ".join(f"{pct(float(v))} ({fam} lines)" for fam, v in levels.items())
    if direction == "up":
        return f"Laser brightness raised to {what} for this step."
    return f"Laser brightness set to {what} for this step so the lines are not overexposed."


def guidance(kind: str, names: Any = None) -> str:
    """The step's guidance for the configured lasers ``names`` (the two standard ones: :data:`GUIDANCE`)."""
    names = tuple(names) if names else guide.STANDARD_LINES
    if kind not in ("lasers", "check") or names == guide.STANDARD_LINES:
        return GUIDANCE[kind]
    n = _COUNT_WORDS.get(len(names), str(len(names)))
    pairs = [fam for fam, members in guide.families(names).items() if len(members) > 1]
    if kind == "check":
        return f"Hold the board near, in the middle and far away (3–5 views), with all {n} laser lines on the page."
    text = (f"Hold the board near (about 200 mm, 8 in) and far (about 420 mm, 16 in) in two views each, at different "
            f"tilts up to 30°, and once in between, with all {n} laser lines crossing the white margin around the "
            "pattern.")
    if guide.four_head(names):  # X4r-11 review 4
        text += f" {guide.NEAR_FOUR_STEP}"
    if pairs:
        what = " and the two ".join(pairs)
        text += f" If the two {what} lines run into each other on the board, hold it a little nearer or farther away."
    return text


def live_lines(d: guide.Detection) -> dict | None:
    """The ``lines`` of the live ``calib`` message: the two families' margin points and image
    points (the fields of the two-laser app), plus per configured laser ``points`` (None: not
    named yet), per family ``found``, ``line_uv`` (named lasers of a family with several) and
    ``meet_mm`` (where a family's two sheets meet, when known and inside the range of the laser
    views: :func:`ohs.server.calib_guide.meets_in_range`)."""
    if d.lines is None:
        return None
    m = d.margin or {}
    out = {"vertical": int(m.get("vertical", 0)), "horizontal": int(m.get("horizontal", 0)),
           "vertical_uv": _flat(d.lines["vertical"], 1, MAX_LINE_POINTS) or [],
           "horizontal_uv": _flat(d.lines["horizontal"], 1, MAX_LINE_POINTS) or []}
    pts = d.line_points if d.line_points is not None else {n: int(m.get(n, 0)) for n in d.names}
    out["points"] = {n: (None if v is None else int(v)) for n, v in pts.items()}
    out["found"] = {f: [int(x) for x in v] for f, v in (d.lines_found or {}).items()}
    out["line_uv"] = {n: _flat(uv, 1, MAX_LINE_POINTS) or [] for n, uv in (d.line_uv or {}).items()}
    out["meet_mm"] = guide.meets_in_range(d.meet_mm)
    return out


def _flat(a: np.ndarray | None, nd: int = 1, max_points: int | None = None) -> list[float] | None:
    if a is None:
        return None
    a = np.asarray(a, np.float64).reshape(-1, 2)
    if len(a) == 0:
        return []
    if max_points is not None and len(a) > max_points:
        a = a[np.linspace(0, len(a) - 1, max_points).round().astype(int)]
    if not np.all(np.isfinite(a)):
        return None
    return [round(float(v), nd) for v in a.reshape(-1)]


def _r(x: float | None, nd: int = 1) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)


def _replace(tmp: Path, dst: Path) -> None:
    for attempt in range(50):  # Windows: a reader (the thumbnail route, a virus scanner) may hold the file
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


# the lasers / check steps' camera exposure (DirectShow / MSMF units, log2 s): within this range (on the real
# scanner the board is no longer found at -8 and shorter; -6 = 15.6 ms reads the lines on 95 DN paper), changed by
# one step at most this often (frame time)
EXPOSURE_RANGE = (-8.0, -4.0)
EXPOSURE_STEP_S = 1.0
BURST_SETTLE_FRAMES = {"camera": 3, "sim": 1}  # frames to let pass after a laser switch before one is kept
# the board may drift this much (90th percentile of its corners against the judged frame, at 1280 px width, scaled
# with the picture width) while the lasers take turns: the laser solve uses each one-laser frame on its own, so a
# hand-held scanner may drift; beyond this the view is not the one the guide judged
BURST_MOVE_PX = 60.0
# each laser waits this long (wall time since its switch) for a frame with a board pose, no blur, only its own family
# on the margin and its line there, whatever the frame rate (at 60 fps six frames were less than the camera's lag)
BURST_WAIT_S = 0.6
BURST_NOTICE_S = 5.0  # a refused automatic capture is told at most this often (auto-capture tries again and again)
_clock = time.monotonic  # the bursts' wall clock (the tests run it with the frames)
# a burst ends by itself after this (wall time) with its reason, before a manual capture's wait (BURST_TIMEOUT_S)
# would blame the camera: the worst case, 4 x (3 + 6) frames at 0.3 s a processed frame, is 10.8 s
BURST_DEADLINE_S = 6.5
_NOT_YET = 1 << 62  # burst["after"] until the first laser is lit: no frame is kept before that
BURST_INDEX0 = 100000  # frame indices of the one-laser frames in the snapshot recording start here
BURST_TIMEOUT_S = 8.0  # a manual capture waits this long for its one-laser frames
ONE_AT_A_TIME_TEXT = (" For each view the lasers light up one at a time: hold the scanner and the board still until the "
                      "view is captured.")


# --------------------------------------------------------------------------- the snapshot recording
class SnapshotRecording:
    """A recording folder of captured views, complete on disk after every change (see the module docstring)."""

    def __init__(self, path: str | Path, *, source: str, meta: dict, calib: Any = None) -> None:
        from ohs.io.recording import FORMAT_VERSION

        self.path = Path(path)
        (self.path / "frames").mkdir(parents=True, exist_ok=False)
        for name, header in (("imu.csv", "t_host,t_device,gx,gy,gz,ax,ay,az"), ("events.csv", "t_host,kind,value")):
            (self.path / name).write_text(header + "\n", encoding="utf-8")
        if calib is not None:
            calib.save(self.path / "calibration.json")
        self.meta: dict = {"format_version": FORMAT_VERSION,
                           "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "source": source, "n_frames": 0, **meta}
        self._lock = threading.Lock()
        self.write_index([])

    def add(self, index: int, frame: Any) -> str:
        import cv2

        name = f"{int(index):06d}.png"
        with self._lock:
            self.meta.setdefault("image_size", [int(v) for v in frame.image_size])
        if not cv2.imwrite(str(self.path / "frames" / name), frame.to_sbs(), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"cannot write {self.path / 'frames' / name}")
        return name

    def write_index(self, rows: list[tuple[int, float, str]]) -> None:
        """Rewrite ``frames.csv`` (index, t_host, file) and ``meta.json`` for exactly these frames."""
        with self._lock:
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(["index", "t_host", "file"])
            for index, t, name in rows:
                w.writerow([int(index), f"{float(t):.6f}", name])
            tmp = self.path / "frames.csv.tmp"
            tmp.write_text(buf.getvalue(), encoding="utf-8")
            _replace(tmp, self.path / "frames.csv")
            self.meta["n_frames"] = len(rows)
            tmp = self.path / "meta.json.tmp"
            tmp.write_text(json.dumps(jsonable(self.meta), indent=2), encoding="utf-8")
            _replace(tmp, self.path / "meta.json")

    def remove(self, name: str) -> None:
        try:
            (self.path / "frames" / name).unlink()
        except OSError as e:
            log.warning("could not remove %s: %s", name, e)


# --------------------------------------------------------------------------- views
@dataclass
class _View:
    index: int
    t: float  # seconds since the session's first frame (frame clock)
    t_host: float
    auto: bool
    file: str
    corners_l: np.ndarray
    ids_l: np.ndarray
    corners_r: np.ndarray | None
    ids_r: np.ndarray | None
    distance_mm: float | None
    tilt_deg: float | None
    face: np.ndarray | None
    center_uv: np.ndarray | None
    lines: dict | None
    warnings: list[str] = field(default_factory=list)
    error_px: float | None = None
    bad: bool = False
    line_points: dict | None = None  # per configured laser: margin points, None when not named yet
    lines_found: dict | None = None  # per family: margin points per line found, largest first
    line_sep: dict | None = None  # per family with two lasers: the gap between its lines on the board (mm)
    lit: list = field(default_factory=list)  # one laser at a time: (frame index, t_host, file, laser) per laser
    laser_level: dict | None = None  # the levels the session set (module docstring, "The laser brightness")

    def rows(self) -> list[tuple[int, float, str]]:
        """This view's frames in the snapshot recording: its own, then its one-laser frames."""
        return [(self.index, self.t_host, self.file)] + [(i, th, f) for i, th, f, _ in self.lit]

    def to_dict(self, stereo: bool) -> dict:
        out = self._dict(stereo)
        if self.laser_level is not None:
            out["laser_level"] = dict(self.laser_level)
        return out

    def _dict(self, stereo: bool) -> dict:
        return {"index": self.index, "t": round(self.t, 3), "auto": self.auto, "corners_left": int(len(self.ids_l)),
                "corners_right": int(len(self.ids_r)) if stereo and self.ids_r is not None else None,
                "distance_mm": _r(self.distance_mm), "tilt_deg": _r(self.tilt_deg),
                "lines": dict(self.lines) if self.lines is not None else None,
                "line_points": dict(self.line_points) if self.line_points is not None else None,
                "lines_found": {k: list(v) for k, v in self.lines_found.items()} if self.lines_found is not None else None,
                "thumb_url": f"/api/calibration/views/{self.index}/thumb.jpg",
                "lit": [laser for _, _, _, laser in self.lit] or None,
                "error_px": _r(self.error_px, 3), "bad": bool(self.bad), "warnings": list(self.warnings)}


# --------------------------------------------------------------------------- the session
class CalibrationSession:
    """One calibration session (one kind) from start to save / cancel; see the module docstring."""

    def __init__(self, *, kind: str, target: str, spec: Any, calib: Any, paper: str, hub: Any, rec_base: str | Path,
                 source_name: str, meta: dict | None = None, emitters: str = "", truth: Any = None,
                 restart: Callable[[], None] | None = None, notify: Callable[[str, str], None] | None = None,
                 on_change: Callable[[], None] | None = None, sim: bool = False, lines: Any = None,
                 light: Callable[[Any], None] | None = None, settle_frames: int = 3,
                 on_view: Callable[[int | None, str], None] | None = None, budget: dict | None = None,
                 set_levels: Callable[[dict], bool] | None = None, ceiling: dict | None = None,
                 board_levels: Callable[[], dict | None] | None = None,
                 set_exposure: Callable[[float], bool] | None = None, exposure: float | None = None,
                 channel_of: Callable[[str], Any] | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown calibration kind {kind!r}")
        from ohs.app.live import LatestSlot

        self.kind, self.target, self.spec, self.calib, self.paper = kind, target, spec, calib, paper
        self.carry: dict | None = None  # stereo: the lasers and motion sensor carried over (calib_carry), from the solve
        self.lines = tuple(lines) if lines else guide.STANDARD_LINES  # the configured lasers ([lasers] lines)
        self.hub = hub
        self.rec_base = Path(rec_base)
        self.source_name = source_name
        self.meta = dict(meta or {})
        self.budget = dict(budget or {})  # the motion-sensor recording's Recorder budget (ohs.app.live.recorder_budget)
        self.emitters = emitters
        self.truth = truth
        self.sim = bool(sim)
        self._restart = restart
        self._notify = notify or (lambda level, msg: None)
        self._on_change = on_change or (lambda: None)
        # lasers: each laser's depth error, refitted off the camera loop when a view is added (X4r-11 3b); the view
        # count at which a weak one was first told (said once, until the next view)
        self._depth: Any = None
        if kind == "lasers" and getattr(calib, "stereo", None) is not None:
            from ohs.server.calib_depth import LiveDepth

            self._depth = safe_call("starting the laser depth refit",
                                    lambda: LiveDepth(calib, spec, paper, tuple(lines) if lines else guide.STANDARD_LINES))
        self._weak_told: int | None = None
        # stereo: the fit so far, worked out again after each view (calib_guide.LiveStereoFit, the live checklist),
        # and whether the newest usable frame is a new view (the live message's ``new``)
        self._fit = guide.LiveStereoFit(spec, on_done=self._fit_done) if kind == "stereo" else None
        self._live_new: bool | None = None
        # [camera] upside_down (display and words only): the hints say where in the picture as the person sees the
        # turned picture; set by the manager, read live. ``upright``: the notice's vote (ohs.server.upright), one
        # reading per captured view, told to ``on_upright`` (None: no motion sensor, or the setting is on)
        self.turned: Callable[[], bool] = lambda: False
        self.upright: Any = None
        self.on_upright: Callable[[Any], None] | None = None
        self.id = f"cal-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        self.started = now_iso()
        self.state = "armed" if kind == "imu" else "capturing"
        self.auto = True
        self.views: list[_View] = []
        self.result: dict | None = None
        self.report: dict | None = None
        self.value: Any = None
        self.job_id: str | None = None
        self.saved: dict | None = None
        self.recording: Path | None = None
        self._lock = threading.RLock()
        self._cap_lock = threading.Lock()
        self._slot = LatestSlot()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._preview: LatestWorker | None = None
        self._snap: SnapshotRecording | None = None
        self._next_index = 0
        self._latest: tuple[Any, guide.Detection] | None = None
        # the lasers step is steady by speed (a hand-held scanner); the other steps keep their rule
        self._steady = guide.SpeedSteadyTracker() if kind == "lasers" else guide.SteadyTracker()
        self._steady_reset = False
        self._t0: float | None = None
        self._t_last_capture: float | None = None
        self._last_capture_frame: int | None = None
        self._thumbs: dict[int, bytes] = {}
        self.rate = RateMeter()
        self._t_live = 0.0
        self._t_preview = 0.0
        self._preview_seq = 0
        self._errors = 0
        # IMU recording
        self._imu_rec: Any = None
        self._imu_t0: float | None = None
        self._imu_t_last: float | None = None
        self._imu_seen = 0
        self._imu_board = 0
        self._imu_done_s: float | None = None
        self._imu_skip = 0
        # what went wrong with the last IMU recording (its recorder stopped at its budget, or a frame could not be
        # written): {"stopped": the recorder's sentence or None, "write_error": bool}; None when nothing did
        self._imu_problem: dict | None = None
        self._imu_finish = threading.Event()
        self._imu_hist: collections.deque = collections.deque(maxlen=4096)
        self._gyro: collections.deque = collections.deque(maxlen=512)  # (t_host, |gyro| deg/s)
        self._last_frame_t: float | None = None
        # one laser at a time (lasers): light(names) lights only those lasers (None: all of them)
        self._light = light if kind == "lasers" else None
        self._settle = max(0, int(settle_frames))
        self._burst: dict | None = None
        self._seen_index = -1  # the newest frame index the device delivered
        self._next_lit = BURST_INDEX0
        self._t_burst_notice: float | None = None  # when a refused automatic capture was last told
        self._wiring_told = False  # the notice that the lasers are wired in another order was given
        self._turned_told = False  # the notice that a laser drew the other direction (a refused view) was given
        self._channel_of = channel_of  # the settings' laser -> channel ([lasers] channels); None: by the names
        self._wiring_logged: str | None = None  # the channel table last written to the log
        # channel -> family each channel drew in the first stored view: the same in every view of the session
        self._wiring: dict[str, str] | None = None
        # told what became of each processed frame: (index, "taken" | "refused" | "wait"), and (None,
        # "ended") at stop; only the tests' simulated operator listens (SimBoardCamera's view_hold_s)
        self._on_view = on_view
        # the laser brightness (module docstring): set_levels({family: percent}) sends the family levels
        self._set_levels = set_levels if kind in ("lasers", "check") and ceiling else None
        self._level_ctl = guide.LevelController(ceiling) if self._set_levels is not None else None
        self._level_after = -1  # the frames up to this index were lit at an older level
        self._level_told = False
        self._det: guide.BoardDetector | None = None
        # "check capturing and no burst, then send" is one step: the manager switches the emitters off
        # holding this lock too, so the off always comes last; a manual capture reads its level under it.
        # LOCK ORDER: Studio._lock -> _emit_lock -> _cap_lock -> _lock. Nothing takes them the other way
        # round, and nothing joins the frame thread (stop()) while holding _emit_lock.
        self._emit_lock = threading.RLock()
        self._board_levels = board_levels  # the control board's own levels (Devices.emitter_levels)
        self._level_expect: tuple[float, float] | None = (
            (float(ceiling.get("vertical", 0.0)), float(ceiling.get("horizontal", 0.0))) if self._level_ctl else None)
        self._level_armed = False  # the board was seen at the expected levels while capturing
        self._level_done = False  # the board's levels changed behind the session: it sends nothing more
        self._level_unsure: dict | None = None  # an EMIT went unanswered: {"old", "t_retry", "wait"}
        # the camera exposure (module docstring, X4d): set_exposure(value) on a real camera, lasers / check only
        self._set_exposure = (set_exposure if kind in ("lasers", "check") and exposure is not None else None)
        self._exp: float | None = (min(EXPOSURE_RANGE[1], max(EXPOSURE_RANGE[0], float(exposure)))
                                   if self._set_exposure is not None else None)
        # the frames up to this index were taken at an older exposure (none is judged before the first send)
        self._exp_after = (1 << 62) if self._set_exposure is not None else -1
        self._exp_first = False  # sent before the first frame: _saw_frame sets _exp_after from it
        self._t_exp: float | None = None  # frame time of the last change
        self._too_dark = False  # the longest exposure is not enough (the live reason says so)
        self._dark_told = False

    @property
    def exposure_controlled(self) -> bool:
        """Does this session set the camera's exposure (the manager puts the configured state back at its end)?"""
        return self._set_exposure is not None

    def apply_exposure(self) -> None:
        """Send the session's exposure (the step's start, and capturing again after a solve). Nothing
        once the step has ended or is solving: the solve's end and ``continue_`` call it outside
        ``Studio._lock``, and an end in between has put the configured exposure back (under this lock)."""
        if self._set_exposure is None:
            return
        with self._emit_lock:
            if not self._capturing():
                return
            ok = safe_call("setting the camera exposure", lambda: self._set_exposure(self._exp)) is True
            self._t_exp = None
            self._exp_settle()
        log.info("camera exposure for the %s step: %s%s", self.kind, self._exp, "" if ok else " (not taken)")

    def _exp_settle(self) -> None:
        """After a send, the next ``settle_frames`` frames still show the old exposure (the camera takes a
        few frames): not judged, not captured. Before the first frame the device's indices are unknown,
        so every frame is held back until :meth:`_saw_frame` sees the first one."""
        with self._lock:
            if self._seen_index < 0:
                self._exp_first = True
                self._exp_after = 1 << 62
            else:
                self._exp_after = self._seen_index + self._settle

    def _saw_frame(self, index: int) -> None:
        """A frame the device delivered (``on_frame``)."""
        with self._lock:
            self._seen_index = max(self._seen_index, int(index))
            if self._exp_first:
                self._exp_first = False
                self._exp_after = int(index) + self._settle - 1

    def _step_exposure(self, frame: Any, d: guide.Detection) -> None:
        """One step shorter when the page is too bright, one longer when it is too dark (or, the board
        lost, when the whole picture is really dark: below :data:`~ohs.server.calib_guide.EXPOSURE_SCENE_DARK_DN`,
        so that a plain wall does not lengthen it), within :data:`EXPOSURE_RANGE`, at most every
        :data:`EXPOSURE_STEP_S` (frame time), never during a burst, judged only on frames taken after the
        last change had settled."""
        if self._set_exposure is None or self._burst is not None or int(frame.index) <= self._exp_after:
            return
        level = d.paper if d.T_cb is not None else d.scene
        if level is None:
            return
        lo, hi = EXPOSURE_RANGE
        dark = level < (guide.EXPOSURE_PAPER_DARK_DN if d.T_cb is not None else guide.EXPOSURE_SCENE_DARK_DN)
        new = self._exp
        if d.T_cb is not None and level > guide.EXPOSURE_PAPER_BRIGHT_DN:
            new = max(lo, self._exp - 1.0)
        elif dark:
            new = min(hi, self._exp + 1.0)
        self._too_dark = bool(dark and new == self._exp)
        if self._too_dark and not self._dark_told:
            self._dark_told = True
            self._notify("warn", guide.MORE_LIGHT_NOTICE)
        if new == self._exp or (self._t_exp is not None and float(d.t) - self._t_exp < EXPOSURE_STEP_S):
            return
        with self._emit_lock:
            if self._burst is not None or not self._capturing():
                return
            ok = safe_call("setting the camera exposure", lambda: self._set_exposure(new)) is True
            log.info("camera exposure %s -> %s (paper %.0f%s)%s", self._exp, new, level,
                     "" if d.T_cb is not None else ", board not found", "" if ok else " (not taken, tried again)")
            self._t_exp = float(d.t)  # not taken: tried again a step time later
            if ok:
                self._exp = new
                self._exp_settle()

    @property
    def laser_level(self) -> dict | None:
        """The family levels the session set (percent), None when it does not set them (any more)."""
        ctl = self._level_ctl
        if ctl is None or self._level_done:
            return None
        return {f: round(v, 1) for f, v in ctl.levels.items()}

    def emitter_levels(self, base: tuple[float, float, float]) -> tuple[float, float, float]:
        """The emitter levels for this session: the profile's ``base``, with the session's family levels."""
        lv = self.laser_level
        if lv is None:
            return base
        return float(lv.get("vertical", base[0])), float(lv.get("horizontal", base[1])), float(base[2])

    @property
    def one_at_a_time(self) -> bool:
        """Does a capture light the lasers one at a time (module docstring)?"""
        return self._light is not None
    @property
    def active(self) -> bool:
        return self.state not in ("saved", "stopped")

    @property
    def stereo(self) -> bool:
        return self.kind == "stereo"

    def to_dict(self) -> dict:
        with self._lock:
            return {"state": self.state, "kind": self.kind, "target": self.target, "id": self.id, "started": self.started,
                    "auto": self.auto, "views": [v.to_dict(self.stereo) for v in self.views],
                    "target_views": list(TARGET_VIEWS[self.kind]), "min_views": MIN_VIEWS[self.kind],
                    "guidance": guidance(self.kind, self.lines) + (ONE_AT_A_TIME_TEXT if self.one_at_a_time else ""),
                    "emitters": self.emitters, "job_id": self.job_id,
                    "result": self.result, "recording": str(self.recording) if self.recording is not None else None,
                    "saved": self.saved, "lasers": list(self.lines), "one_at_a_time": self.one_at_a_time,
                    "camera_exposure": self._exp}

    # ------------------------------------------------------------------ lifecycle
    def start(self, timeout: float = 30.0) -> None:
        self._preview = LatestWorker("ohs-calib-preview", self._encode_previews)
        self._thread = threading.Thread(target=self._run, name="ohs-calib", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout) or self._start_error is not None:
            err = self._start_error
            self.stop()
            log.warning("the calibration could not start: %s", err or "timeout")
            raise ApiError(500, "The calibration could not start.",
                           "Connect the scanner again, then start the step again. If it keeps failing, please report "
                           "it, saying which step it was.")

    def stop(self) -> None:
        """Stop the threads; an IMU recording in progress is closed (kept on disk)."""
        with self._lock:
            if self.state != "saved":
                self.state = "stopped"
            rec, self._imu_rec = self._imu_rec, None
            burst = self._burst
        self._stop.set()
        if burst is not None:  # a manual capture waiting for its frames: wake it, light nothing
            self._end_burst(burst, ApiError(409, "Not captured: the calibration ended.", "Start it again."))
        join_thread(self._thread, 10.0)
        self._tell_view(None, "ended")
        if self._depth is not None:
            self._depth.close()
        if self._fit is not None:
            self._fit.close()
        if self._preview is not None:
            self._preview.close(timeout=3.0)
        if rec is not None:
            s = safe_call("closing the IMU recording", lambda: rec.close(stopped="cancelled"))
            if s:
                log.info("IMU recording kept: %s", s.get("path"))

    def mark_saved(self, saved: dict) -> None:
        with self._lock:
            self.saved = saved
            self.state = "saved"

    # ------------------------------------------------------------------ sink (device threads)
    def seed_imu(self, history: list) -> None:
        with self._lock:
            self._imu_hist.extend(history or [])

    def on_frame(self, frame: Any, t_recv: float) -> None:
        with self._lock:
            self._last_frame_t = float(frame.t_host)
            self._saw_frame(int(frame.index))
            rec = self._imu_rec if self.state == "recording" else None
            if rec is not None and self._imu_skip > 0:
                self._imu_skip -= 1  # rendered before the simulator's restart took effect
                rec = None
            if rec is not None:
                t = float(frame.t_host)
                if self._imu_t0 is None:
                    self._imu_t0 = t
                if t - self._imu_t0 <= IMU_MAX_S:
                    if rec.put_frame(frame):
                        self._imu_t_last = t
                    elif getattr(rec, "stopped", None):  # the recorder stopped at its budget: stop the step now
                        self._imu_finish.set()
                else:
                    self._imu_finish.set()
        self._slot.put(frame)

    def on_imu(self, samples: list) -> None:
        if not samples:
            return
        with self._lock:
            self._imu_hist.extend(samples)
            for s in samples[-64:]:
                self._gyro.append((float(s.t_host), float(np.degrees(np.linalg.norm(s.gyro)))))
            if self._imu_rec is not None and self.state == "recording":
                if self._restart is not None and self._imu_t0 is None:
                    return  # simulator: nothing from before the restarted script's first recorded frame
                self._imu_rec.put_imu(samples)

    def on_event(self, event: Any) -> None:
        with self._lock:
            if self._imu_rec is not None and self.state == "recording":
                self._imu_rec.put_event(event)

    # ------------------------------------------------------------------ processing thread
    def _run(self) -> None:
        try:
            det = guide.BoardDetector(self.kind, self.spec, self.calib, self.paper, names=self.lines)
        except BaseException as e:  # reported by start()
            log.exception("the board detector could not be created")
            self._start_error = e
            self._ready.set()
            return
        self._det = det
        self._ready.set()
        while not self._stop.is_set():
            if self._imu_finish.is_set():
                self._imu_finish.clear()
                safe_call("stopping the IMU recording", lambda: self.imu_stop(auto=True))
            frame = self._slot.take(timeout=0.05)
            if frame is None:
                safe_call("ending a burst without frames", self._burst_overdue)
                continue
            try:
                d = det.detect(frame)
            except Exception:
                self._errors += 1
                if self._errors == 1:
                    log.exception("board detection failed on frame %d", frame.index)
                    self._notify("warn", "The board could not be looked for in one picture. The calibration keeps "
                                         "trying.")
                safe_call("ending a burst without usable frames", self._burst_overdue)
                continue
            self._errors = 0
            try:
                self._after(frame, d)
            except Exception:
                log.exception("calibration live update failed")

    def _after(self, frame: Any, d: guide.Detection) -> None:
        if self._stop.is_set() or self.state in ("stopped", "saved"):
            return  # ended meanwhile: publish nothing more
        self.rate.tick()
        with self._lock:
            burst = self._burst
        if burst is not None:
            self._burst_step(burst, frame, d)
            if self._on_view is not None:
                done = burst["done"].is_set()
                taken = done and isinstance(burst["result"], _View)
                # a burst that failed while capturing is tried again: the operator holds on
                self._tell_view(frame.index, "taken" if taken else "refused" if done and not self._capturing()
                                else "wait")
            return
        if self._steady_reset:
            self._steady_reset = False
            self._steady.reset()
        steady = self._steady.update(d)
        with self._lock:
            if self._t0 is None:
                self._t0 = d.t
            self._latest = (frame, d)
            views = list(self.views)
            state, auto = self.state, self.auto
            if state == "recording":
                self._imu_seen += 1
                self._imu_board += int(d.T_cb is not None)
        lo, hi = TARGET_VIEWS[self.kind]
        if self._level_ctl is not None:
            try:
                self._auto_level(d, state)
            except Exception:  # never stops the live frames or the captures
                d.auto_level = None
                log.exception("setting the laser brightness failed")
        if self._set_exposure is not None and state == "capturing":
            safe_call("stepping the camera exposure", lambda: self._step_exposure(frame, d))
        unusable = guide.usable_reason(d)
        reason = None
        capture = False
        outcome = "refused"  # for on_view: this pose gives no view (unless set otherwise below)
        self._live_new = None
        if state == "capturing" and self.kind != "imu":
            new, close = guide.novelty(d, views) if unusable is None else (False, None)
            self._live_new = bool(new) if unusable is None else None
            cooled = self._t_last_capture is None or d.t - self._t_last_capture >= guide.COOLDOWN_S
            if unusable is not None:
                reason = guide.MORE_LIGHT if self._too_dark else unusable[:1].upper() + unusable[1:]
            elif not new:
                reason = (f"Too close to view {close.index + 1}: move or tilt the board" if close is not None
                          else "Move the board to a new place")
            elif len(views) >= hi and not (self.kind == "lasers"
                                           and guide.fills_missing_end(d, views, self.lines)):
                reason = f"Enough views: press {guide.finish_label(self.kind)}"
            elif steady < 1.0:
                reason = "Hold still"
            elif not cooled:
                reason = "Hold still"
            elif (int(frame.index) <= self._level_after or self._level_unsure is not None
                  or int(frame.index) <= self._exp_after):
                reason = "Hold still"  # still lit at the old laser brightness (or not sure at which), or the old exposure
            capture = auto and reason is None and frame.index != self._last_capture_frame
            if auto and (reason == "Hold still" or (reason is None and not capture)):
                outcome = "wait"
        elif state == "solving":
            reason = "Calibrating…"
        elif state == "result":
            reason = "Press Continue to add more views"
        elif self.kind == "imu":
            reason = None if d.T_cb is not None else "Keep the whole board in view"
        ready = state == "capturing" and self.kind != "imu" and unusable is None
        if capture and self._light is not None:
            self._begin_burst(frame, d, auto=True)  # the view is stored when every laser has had its frame
            capture = False
            reason = "Lighting the lasers one at a time: hold still"
            outcome = "wait"
        if capture:
            try:
                view = self._store(frame, d, auto=True)
                self._steady.reset()
                views = list(self.views)
                steady, ready = 0.0, False
                reason = f"View {view.index + 1} captured: move the board to a new place"
                outcome = "taken"
                safe_call("publishing the session", self._on_change)
            except ApiError:
                outcome = "wait"
            except Exception as e:
                log.exception("auto-capture failed: %s", e)
                self._notify("error", "The view could not be saved. Check the free disk space.")
        if self._on_view is not None:
            self._tell_view(frame.index, outcome)
        now = time.monotonic()
        if now - self._t_live >= 1.0 / LIVE_HZ - 0.004 or capture:
            self._t_live = now
            msg = self._live(d, steady, ready, reason, views)
            self.hub.publish_json(msg)
        hz = min(PREVIEW_HZ, float(self.hub.preview_hz()))
        if hz > 0 and now - self._t_preview >= 1.0 / hz - 0.004 and self._preview is not None:
            self._t_preview = now
            self._preview.submit((d.left, d.right if self.stereo else None))

    # ------------------------------------------------------------------ the laser brightness
    def _auto_level(self, d: guide.Detection, state: str) -> None:
        """Step the family levels when the frame shows a saturated or faint line (module docstring,
        "The laser brightness"); only while capturing (never during a burst: :meth:`_after` returns
        before), on a measurement of a frame lit at the current levels. Tells ``d`` the levels."""
        ctl = self._level_ctl
        d.auto_level = None  # the first task's sentences unless the session can set the brightness now
        if self._level_done:
            return
        if state != "capturing":  # the manager has the emitters (solve, result): look at the board again after
            self._level_armed = False
            return
        board = self._board()
        want = self._level_expect
        unsure = self._level_unsure
        if unsure is not None:  # an EMIT went unanswered: the board has the old levels or the new ones
            if board is None or not (_same_levels(board, want) or _same_levels(board, unsure["old"])):
                self._finish_levels(board)
            elif _same_levels(board, want):  # it took them after all
                self._level_unsure = None
            elif float(d.t) >= unsure["t_retry"]:  # sent once more, after a back-off
                ok = self._send_levels(accept=(want, unsure["old"]))
                if ok:
                    self._level_unsure = None
                    with self._lock:
                        self._level_after = self._seen_index + self._settle
                    if self._det is not None:
                        self._det.forget()
                elif ok is False:
                    unsure["wait"] = min(2.0 * unsure["wait"], LEVEL_RETRY_MAX_S)
                    unsure["t_retry"] = float(d.t) + unsure["wait"]
            return
        if board is None or not _same_levels(board, want):
            if self._level_armed:  # switched off by the board itself, or set by someone else
                self._finish_levels(board)
            return  # else the step's own EMIT is not through yet
        self._level_armed = True
        e = d.exposure
        ok = None
        if e is not None and int(e.get("index", -1)) > self._level_after:
            with self._emit_lock:
                if not self._capturing() or self._burst is not None:
                    d.auto_level = ctl.state()
                    return
                board = self._board()  # again: the board may have stopped while the lock was waited for
                if board is None or not _same_levels(board, want):
                    self._finish_levels(board)
                    return
                new = ctl.update(guide.exposure_verdicts(d), float(d.t), board=d.T_cb is not None)
                if new is not None:
                    ok = self._send_levels(locked=True)
                    lv = self.laser_level
                    self._level_expect = (float(lv["vertical"]), float(lv["horizontal"]))
                    with self._lock:
                        self._level_after = self._seen_index + self._settle
                    if not ok:  # unanswered (the board may have applied it): unsure, not taken back
                        self._level_unsure = {"old": want, "t_retry": float(d.t) + LEVEL_RETRY_S, "wait": LEVEL_RETRY_S}
            if ok is not None:
                if self._det is not None:
                    self._det.forget()
                log.info("laser brightness for the %s step: %s%s", self.kind, self.laser_level,
                         "" if ok else " (not confirmed by the control board)")
                if ok and not self._level_told:
                    self._level_told = True
                    self._notify("info", _level_notice(self.laser_level, ctl.direction))
        if self._level_unsure is None:
            d.auto_level = ctl.state()

    def _board(self) -> tuple[float, float] | None:
        """The control board's own (vertical, horizontal) levels; the expected ones without a way to ask."""
        if self._board_levels is None:
            return self._level_expect
        lv = self._board_levels()
        if not lv:
            return None
        return float(lv.get("vertical", 0.0)), float(lv.get("horizontal", 0.0))

    def _send_levels(self, locked: bool = False, accept: tuple = ()) -> bool | None:
        """Send the controller's levels: True / False (failed or unanswered), None when not allowed
        now (not capturing, a burst, or the board's levels, read again under the lock, are none of
        ``accept``). ``locked``: :attr:`_emit_lock` is held already."""
        if not locked:
            with self._emit_lock:
                return self._send_levels(locked=True, accept=accept)
        if not self._capturing() or self._burst is not None:
            return None
        if accept and not any(_same_levels(self._board(), a) for a in accept):
            return None  # the next frame finishes the controller
        try:
            return bool(self._set_levels(self.laser_level))
        except Exception as ex:
            log.warning("the laser brightness could not be set: %s", ex)
            return False

    def _finish_levels(self, board: Any) -> None:
        """The board's levels changed behind the session (its own stop, or set by hand): nothing more
        is sent this session, and the relight paths use the profile's levels as before."""
        self._level_done = True
        self._level_unsure = None
        log.warning("the control board's laser levels are %s, not the %s the laser step set: the step leaves the "
                    "brightness alone from now on", board, self._level_expect)

    # ------------------------------------------------------------------ one laser at a time
    def _begin_burst(self, frame: Any, d: guide.Detection, auto: bool) -> dict:
        """Start lighting the lasers one at a time for a view of ``frame`` (module docstring)."""
        now = _clock()
        burst = {"frame": frame, "d": d, "auto": auto, "names": _channel_order(self.lines, self._channel_of), "i": 0, "got": [],
                 "after": _NOT_YET, "done": threading.Event(), "result": None, "prev": d, "why": None,
                 "t0": now, "t_switch": now, "deadline": now + BURST_DEADLINE_S, "looked": 0, "seen": [],
                 "phase": "dark", "drew": []}
        with self._emit_lock, self._lock:  # no brightness change from here until the burst ends
            if self._burst is not None:
                raise ApiError(409, "Not captured: the lasers are still taking turns for the last view",
                               "wait a moment, then capture")
            self._burst = burst
        self._switch(burst)
        return burst

    def _tell_view(self, index: int | None, outcome: str) -> None:
        """Tell ``on_view`` (if anyone listens) what became of frame ``index``; its errors are logged only."""
        hook = self._on_view
        if hook is not None:
            safe_call("telling the simulated operator", lambda: hook(None if index is None else int(index), outcome))

    def _capturing(self) -> bool:
        with self._lock:
            return self.state == "capturing" and not self._stop.is_set()

    def _switch(self, burst: dict) -> None:
        """Every laser off ("dark", before each channel) or the current channel alone ("lit")."""
        name = burst["names"][burst["i"]]
        dark = burst.get("phase", "lit") == "dark"
        # under the emit lock: the manager switches the emitters off holding it too (solve, end), so its off
        # always comes after this switch, never before it (LOCK ORDER in __init__)
        with self._emit_lock:
            if not self._capturing():  # solving or ended meanwhile: the manager has the emitters now
                self._end_burst(burst, ApiError(409, "Not captured: the calibration moved on", "capture again"))
                return
            try:
                self._light(() if dark else (name,))
            except Exception as e:
                log.warning("the %s laser could not be switched on alone: %s", name, e)
                self._end_burst(burst, ApiError(409, f"Not captured: the {guide.line_label(name)} laser could not be "
                                                     "switched on alone.", "Check the USB cable of the control board "
                                                                           "(Pico or ESP32), then capture again."))
                return
            if not self._capturing():  # left capturing during the light call (a stop): its off comes after this
                self._end_burst(burst, ApiError(409, "Not captured: the calibration moved on", "capture again"))
                return
        with self._lock:
            ended = bool(burst.get("ending"))
            if not ended:
                # no settle frames: a frame from before this switch shows the last channel (dark phase: not dark)
                # or no line (lit phase, after the dark frame), and is waited for either way
                burst["after"] = self._seen_index
                burst["t_switch"] = _clock()
                if not dark:
                    burst["seen"] = []
        if ended:  # ended meanwhile (a manual capture's wait): never leave one laser lit alone
            self._relight()

    def _relight(self) -> None:
        """Every laser on again while still capturing, checked and lit under the emit lock: a solve or an end
        leaves capturing and switches the emitters off holding it, so this never comes after that off.
        ``_emit_lock`` is an RLock: the switch's error paths, which hold it already, take it again."""
        with self._emit_lock:
            if self._capturing():
                safe_call("lighting every laser again", lambda: self._light(None))

    def _burst_overdue(self) -> None:
        """No frame came (the processing thread's wait ran out): a burst past its deadline ends with its
        reason and every laser is lit again, frames or not (else the lasers stay off until frames resume)."""
        with self._lock:
            burst = self._burst
        if burst is None or burst["done"].is_set() or _clock() <= burst.get("deadline", float("inf")):
            return
        name = burst["names"][min(int(burst["i"]), len(burst["names"]) - 1)]
        self._end_burst(burst, _burst_refusal(burst.get("why"), name))

    def _burst_step(self, burst: dict, frame: Any, d: guide.Detection) -> None:
        if burst["done"].is_set():
            return
        if not self._capturing():
            self._end_burst(burst, ApiError(409, "Not captured: the calibration moved on", "capture again"))
            return
        name = burst["names"][burst["i"]]
        prev, burst["prev"] = burst.get("prev"), d  # the speed rule compares consecutive frames, settle frames too
        now = _clock()
        if now > burst.get("deadline", float("inf")):
            self._end_burst(burst, _burst_refusal(burst.get("why"), name))
            return
        if int(frame.index) <= burst["after"]:
            return
        burst["looked"] = burst.get("looked", 0) + 1
        dark = burst.get("phase", "lit") == "dark"
        d0 = burst["d"]
        moved = None
        if d.ids_l is not None and d0.ids_l is not None and len(d.ids_l) and len(d0.ids_l):
            moved = guide._corner_motion(d0.corners_l, d0.ids_l, d.corners_l, d.ids_l)
        speed = None  # px a second since the previous frame
        if prev is not None and prev.ids_l is not None and len(prev.ids_l) >= 4 and len(d.ids_l) >= 4:
            m = guide._corner_motion(prev.corners_l, prev.ids_l, d.corners_l, d.ids_l)
            if m is not None:
                speed = m / max(d.t - prev.t, 1e-3)
        counts = _family_points(d)
        burst.setdefault("seen", []).append(("off" if dark else "on", moved, speed, counts["vertical"],
                                             counts["horizontal"]))
        if moved is not None and moved > BURST_MOVE_PX * float(d.image_size[0]) / 1280.0:
            burst["why"] = "drift"
            self._end_burst(burst, _burst_moved())
            return
        shown = [f for f, n in counts.items() if n >= guide.LINE_MIN_POINTS]
        why = None
        if moved is None or d.T_cb is None:
            why = "board"
        elif dark:
            # every laser off: a frame with no line on the margin proves the camera shows the lasers' new state, so
            # the next channel's frames cannot be from before its switch (the line just kept was on the margin, and the
            # board moves little in a frame)
            if shown:
                why = "stale"
            else:
                burst["phase"] = "lit"
                self._switch(burst)
                return
        elif guide.speed_ok(prev, d) is False:
            why = "fast"
        elif len(shown) > 1:
            why = "stale"  # both families: every laser still lit
        elif not shown:
            why = "line"
        if why is not None:
            burst["why"] = why
            if now - burst.get("t_switch", now) >= BURST_WAIT_S - 1e-9:
                self._end_burst(burst, _burst_refusal(why, name))
            return
        # named by what the frame shows: the family of its line, then the next of that family's configured names
        fam = shown[0]
        with self._lock:
            before = (self._wiring or {}).get(name) if self.views else None
        burst["drew"].append((name, fam))
        if before is not None and before != fam:
            # the channel table is the session's (its first stored view): one misread frame must not swap two names
            burst["why"] = "turned"
            self._end_burst(burst, _burst_turned(name, fam, before))
            return
        given = _given_names(self.lines, burst["drew"])
        if given is None:
            burst["why"] = "misfit"
            safe_call("telling a laser that drew the other direction", lambda: self._tell_turned(burst["drew"]))
            self._end_burst(burst, _burst_misfit(self.lines, burst["drew"]))
            return
        burst["got"].append((given[-1], frame))
        burst["i"] += 1
        if burst["i"] < len(burst["names"]):
            burst["phase"] = "dark"
            self._switch(burst)
            return
        self._end_burst(burst, None)

    def _end_burst(self, burst: dict, error: ApiError | None) -> None:
        """All lasers on again (while still capturing: else the manager has switched the emitters
        already); store the view (unless ``error``) and wake a waiting manual capture."""
        with self._lock:
            if burst.get("ending"):
                return  # ended by another thread
            burst["ending"] = True
        self._relight()
        safe_call("logging the lasers' turns", lambda: self._log_burst(burst, error))
        result: Any = error
        if error is None:
            try:
                result = self._store(burst["frame"], burst["d"], burst["auto"], lit=burst["got"])
                with self._lock:
                    if self._wiring is None or len(self.views) <= 1:  # the first view (again, after deleting all)
                        self._wiring = dict(burst.get("drew") or [])
                safe_call("telling how the lasers are wired", lambda: self._tell_wiring(burst))
                if burst["auto"]:
                    self._steady.reset()
                    safe_call("publishing the session", self._on_change)
            except ApiError as e:
                result = e
            except Exception:
                log.exception("capturing the view failed")
                self._notify("error", "The view could not be saved. Check the free disk space.")
                result = ApiError(500, "The view could not be saved.", "Check the free disk space, then capture again.")
        elif burst["auto"]:
            self._steady.reset()
        burst["result"] = result
        with self._lock:
            if self._burst is burst:
                self._burst = None
        burst["done"].set()

    def _tell_turned(self, drew: list) -> None:
        """A view refused because the lines do not fit the settings: when a laser lit alone drew a line of the other
        direction than its name says, a notice in plain words (:func:`_turned_notice`), once a session."""
        text = _turned_notice(drew)
        if text is None or self._turned_told:
            return
        self._turned_told = True
        self._notify("warn", text)

    def _tell_wiring(self, burst: dict) -> None:
        """A view stored: when a channel drew another family than its name says, one INFO line with the
        whole table (channel -> family seen -> name given), once a session and again only when it changes,
        and, once a session, a notice."""
        drew = burst.get("drew") or []
        text = _wiring_notice(drew)
        if text is None:
            return
        given = _given_names(self.lines, drew) or []
        table = ", ".join(f"{ch} -> {fam} -> {g}" for (ch, fam), g in zip(drew, given))
        if table != self._wiring_logged:
            self._wiring_logged = table
            log.info("laser wiring differs from the names (channel -> line seen -> name given): %s", table)
        if not self._wiring_told:
            self._wiring_told = True
            self._notify("info", text)

    def _log_burst(self, burst: dict, error: ApiError | None) -> None:
        """One INFO line per burst: a stored view (frames looked at, ms), or a refusal with its laser, reason
        and numbers per frame looked at for that laser; a refused automatic capture is also told (notify), at
        most every :data:`BURST_NOTICE_S` (auto-capture tries again and again)."""
        ms = 1000.0 * (_clock() - burst.get("t0", _clock()))
        looked = int(burst.get("looked", 0))
        if error is None:
            log.info("laser burst view stored: lasers=%s frames=%d over %.0f ms", ",".join(burst["names"]), looked, ms)
            return

        def num(v: Any, fmt: str) -> str:
            return "-" if v is None else format(v, fmt)

        i = min(int(burst.get("i", 0)), len(burst["names"]) - 1)
        seen = "; ".join(f"{ph} drift={num(m, '.1f')} speed={num(v, '.0f')} vertical={nv} horizontal={nh}"
                         for ph, m, v, nv, nh in burst.get("seen", [])[-12:])
        log.info("laser burst refused (%s): laser=%s reason=%s frames=%d over %.0f ms; per frame of this laser "
                 "[lasers off/on, drift px vs the judged frame, speed px/s vs the previous frame, margin points "
                 "per family]: %s; %s", "auto" if burst.get("auto") else "manual", burst["names"][i],
                 burst.get("why") or "-", looked, ms, seen or "none", error.detail)
        if not burst.get("auto") or not self._capturing() or error.status != 409:
            return
        now = _clock()
        if self._t_burst_notice is not None and now - self._t_burst_notice < BURST_NOTICE_S:
            return
        self._t_burst_notice = now
        self._notify("warn", f"{error.detail} {error.hint}" if error.hint else error.detail)

    def _live(self, d: guide.Detection, steady: float, ready: bool, reason: str | None, views: list) -> dict:
        lo, hi = TARGET_VIEWS[self.kind]
        lines = live_lines(d)
        if lines is not None and self.kind == "lasers":
            for fam, members in guide.families(self.lines).items():
                if len(members) == 2 and fam not in lines["meet_mm"]:
                    z0 = guide.meet_distance(views, fam)
                    if z0 is not None and guide.meets_in_range({fam: z0}):
                        lines["meet_mm"][fam] = z0
        imu = None
        if self.kind == "imu":
            imu = self._imu_live()
        msg = {
            "type": "calib", "t": round(time.time(), 3), "kind": self.kind, "state": self.state,
            "image_size": [int(v) for v in d.image_size], "fps": round(self.rate.value(), 2),
            "left": {"corners": _flat(d.corners_l)} if len(d.ids_l) else None,
            "right": ({"corners": _flat(d.corners_r)} if d.ids_r is not None and len(d.ids_r) else None)
            if self.stereo else None,
            "common": d.common if self.stereo else None,
            "board_found": bool(d.board_found), "distance_mm": _r(d.distance_mm), "tilt_deg": _r(d.tilt_deg),
            "outline": _flat(d.outline), "page": _flat(d.page), "lines": lines,
            "ready": bool(ready), "reason": reason, "steady": round(float(steady), 3), "auto": self.auto,
            "hint": guide.next_hint(self.kind, d, views, d.image_size, (lo, hi), turned=bool(self.turned())),
            "coverage": guide.coverage(views, d.image_size, self.stereo) if self.kind != "imu" else None,
            "diversity": guide.diversity(self.kind, views) if self.kind != "imu" else None,
            "views": len(views), "target_views": [lo, hi], "imu": imu, "frame_t": round(d.t, 4),
        }
        if self.kind == "lasers":  # additive (X4r-11 3b): one row per laser
            msg["lasers"] = self._laser_rows(d, views, msg)
        if self._level_ctl is not None:  # additive: only while the session sets the laser brightness
            msg["laser_level"] = self.laser_level
        msg["new"] = self._live_new  # additive: a usable frame that is a new view (None: not usable, not capturing)
        if self._fit is not None:  # additive, camera step: the live checklist, the picture missing part of the board
            if self.state == "capturing":
                self._fit.want(views, d.image_size)
            fit = self._fit.result()
            safe_call("the live checklist", lambda: guide.stereo_live(msg, d, views, fit, int(self.spec.n_corners),
                                                                      bool(self.turned())))
        return msg

    def _fit_done(self, res: dict) -> None:
        """The live fit of the camera step finished (its thread): each view's error and "bad" as the grade will
        say them, shown while capturing (a solve's own numbers replace them)."""
        flags = guide.fit_flags(res)
        with self._lock:
            if self.state != "capturing" or tuple(v.index for v in self.views) != tuple(res["indices"]):
                return
            for v in self.views:
                f = flags.get(v.index)
                v.error_px, v.bad = (f["error_px"], f["bad"]) if f else (None, False)
            guide.apply_fit(self.views, res, self._det)  # a first calibration: the tilts with the fit's lens
        safe_call("publishing the session", self._on_change)

    def _laser_rows(self, d: guide.Detection, views: list, msg: dict) -> list[dict]:
        """The live rows per laser (guide.laser_rows); with both ends full and a laser's depth error still weak, the
        hint says once what may help (until the next view), then never again (no number is ever demanded)."""
        depth = self._depth.result() if self._depth is not None else None
        rows = guide.laser_rows(views, self.lines, d.image_size, depth)
        weak = [r["name"] for r in rows if r["depth_grade"] == "weak"]
        if weak and guide.ends_full(guide.laser_ends(views, self.lines, d.image_size)):
            if self._weak_told is None:
                self._weak_told = len(views)
            if self._weak_told == len(views) and not (d.T_cb is not None and guide.line_problems(d)):
                msg["hint"] = guide.weak_hint(weak)
        return rows

    def _imu_live(self) -> dict:
        with self._lock:
            state = self.state
            if state == "recording" and self._imu_t0 is not None and self._imu_t_last is not None:
                elapsed = self._imu_t_last - self._imu_t0
            else:
                elapsed = self._imu_done_s or 0.0
            seen, board = self._imu_seen, self._imu_board
            t_now = self._last_frame_t
            g = [w for t, w in self._gyro if t_now is None or t >= t_now - 0.15]
        if state == "recording":
            phase = "still" if elapsed < IMU_STILL_S else "rotate"
        elif self._imu_done_s is not None:
            phase = "done"
        else:
            phase = "armed"
        gyro = float(np.sqrt(np.mean(np.square(g)))) if g else 0.0
        return {"phase": phase, "elapsed_s": round(float(elapsed), 2), "still_s": IMU_STILL_S, "min_s": IMU_MIN_S,
                "max_s": IMU_MAX_S, "gyro_dps": round(gyro, 1),
                "board_pct": round(100.0 * board / seen, 1) if seen else 0.0}

    def _encode_previews(self, item: tuple) -> None:
        import cv2

        self._preview_seq += 1
        for key, cam, img in (("preview:calib_left", "calib_left", item[0]), ("preview:calib_right", "calib_right", item[1])):
            if img is None:
                continue
            h, w = img.shape[:2]
            if w > PREVIEW_W:
                img = cv2.resize(img, (PREVIEW_W, max(1, int(round(h * PREVIEW_W / w)))), interpolation=cv2.INTER_AREA)
            ph, pw = img.shape[:2]
            self.hub.publish_binary(key, preview_message(cam, encode_jpeg(img), pw, ph, self._preview_seq))

    # ------------------------------------------------------------------ views (API and processing threads)
    def _ensure_snapshot(self) -> SnapshotRecording:
        if self._snap is None:
            from ohs.app.live import new_recording_dir

            path = new_recording_dir(self.rec_base, self.kind)
            calib = self.calib if self.kind in ("lasers", "check") else None
            self._snap = SnapshotRecording(path, source=self.source_name, meta=self.meta, calib=calib)
            with self._lock:
                self.recording = path
            log.info("calibration views (%s) go to %s", self.kind, path)
        return self._snap

    def _view_warnings(self, d: guide.Detection) -> list[str]:
        out = []
        lo, hi = guide.DISTANCE_RANGE[self.kind]
        if d.distance_mm is not None and not lo <= d.distance_mm <= hi:
            out.append(f"Board at {d.distance_mm:.0f} mm (aim for {lo:.0f}–{hi:.0f} mm)")
        side = guide.cut_off(d, int(self.spec.n_corners)) if self.stereo else None
        if side is not None:  # which picture (both: the old sentence)
            out.append(guide.cut_off_words(side, bool(self.turned())))
        elif self.stereo and d.ids_r is not None and min(len(d.ids_l), len(d.ids_r)) < 0.5 * self.spec.n_corners:
            out.append("Part of the board is outside one of the pictures")
        det = self._det
        if det is not None and self.kind in ("lasers", "check") and len(self.lines) < 4:
            crowded = safe_call("looking for more laser lines", lambda: det.crowded_lines(d))
            if crowded:
                out.append("More laser lines are in view than the app is set up for: if your scanner has four line "
                           "lasers, set Settings > Line lasers to Four and take the views again.")
        return out

    def _store(self, frame: Any, d: guide.Detection, auto: bool, lit: list | None = None,
               laser_level: Any = _NOW) -> _View:
        with self._cap_lock:  # begin_solve takes it too: no view slips into a solve
            if self.state != "capturing":
                raise ApiError(409, f"Not captured: the calibration is {_state_words(self.state)}.",
                               "Wait until it has finished, then capture.")
            if frame.index == self._last_capture_frame:
                raise ApiError(409, "Not captured: this picture was captured already.",
                               "Move the board to a new place, then capture.")
            snap = self._ensure_snapshot()
            with self._lock:
                idx = self._next_index
                self._next_index += 1
                t0 = self._t0 if self._t0 is not None else d.t
            name = snap.add(idx, frame)
            lit_rows = []
            for laser, f in lit or []:
                with self._lock:
                    li = self._next_lit
                    self._next_lit += 1
                lit_rows.append((li, float(f.t_host), snap.add(li, f), str(laser)))
            lines = None
            if d.margin is not None:
                lines = {"vertical": int(d.margin.get("vertical", 0)), "horizontal": int(d.margin.get("horizontal", 0))}
            view = _View(idx, float(d.t - t0), float(frame.t_host), bool(auto), name, np.array(d.corners_l),
                         np.array(d.ids_l), None if d.corners_r is None else np.array(d.corners_r),
                         None if d.ids_r is None else np.array(d.ids_r), d.distance_mm, d.tilt_deg,
                         None if d.face is None else np.array(d.face),
                         None if d.center_uv is None else np.array(d.center_uv), lines, self._view_warnings(d),
                         line_points=dict(d.line_points) if d.line_points is not None else None,
                         lines_found={k: list(v) for k, v in d.lines_found.items()} if d.lines_found is not None else None,
                         line_sep=dict(d.line_sep) if d.line_sep else None, lit=lit_rows,
                         laser_level=self.laser_level if laser_level is _NOW else laser_level)
            with self._lock:
                rows = [r for v in (*self.views, view) for r in v.rows()]
                lit_meta = {str(i): {"laser": laser, "view": v.index} for v in (*self.views, view) for i, _, _, laser in v.lit}
                level_meta = {str(v.index): v.laser_level for v in (*self.views, view) if v.laser_level is not None}
            if lit_meta or "lit" in snap.meta:
                snap.meta["lit"] = lit_meta
            if level_meta or "laser_level" in snap.meta:  # per view: the family levels it was lit at
                snap.meta["laser_level"] = level_meta
            snap.write_index(rows)  # on disk first: whoever sees the view in the session finds it in the recording
            with self._lock:
                self.views.append(view)
                self._last_capture_frame = int(frame.index)
                self._t_last_capture = float(d.t)
                hist = list(self._imu_hist) if self.upright is not None else None
            if hist is not None:  # the notice's reading of this view (reads only; never at the cost of the view)
                safe_call("reading gravity for the upside-down notice", lambda: self._upright_view(hist, frame.t_host))
            if self._depth is not None:  # the refit runs in its own thread, outside this session's locks
                self._depth.add(idx, frame, lit)
        log.info("calibration view %d captured (%s, %s)", idx, self.kind, "auto" if auto else "manual")
        return view

    def _upright_view(self, hist: list, t: float) -> None:
        vote, tell = self.upright, self.on_upright
        if vote is None:
            return
        vote.add_view(hist, float(t))
        if tell is not None and vote.says_turned():
            tell(vote)

    def capture(self) -> _View:
        """A manual capture of the newest processed frame (409 with the plain reason if it cannot be used)."""
        with self._lock:
            if self.kind == "imu":
                raise ApiError(409, "The motion sensor step records all the time and takes no views.",
                               "Press Start to record, then Stop after 20 to 60 s of turning.")
            if self.state != "capturing":
                raise ApiError(409, f"Not captured: the calibration is {_state_words(self.state)}.",
                               "Press Continue to add more views." if self.state == "result" else
                               "Wait until it has finished, then capture.")
            latest = self._latest
        d = latest[1] if latest is not None else None
        reason = guide.usable_reason(d)
        if reason is not None:
            raise ApiError(409, f"Not captured: {reason}", _reason_hint(reason))
        with self._emit_lock:  # the frame's index and the level it was lit at, read together
            if int(latest[0].index) <= self._level_after or self._level_unsure is not None:
                raise ApiError(409, "Not captured: the laser brightness was just changed.",
                               "Hold the scanner and the board still for a moment, then capture again.")
            if int(latest[0].index) <= self._exp_after:
                raise ApiError(409, "Not captured: the camera exposure was just changed.",
                               "Hold the scanner and the board still for a moment, then capture again.")
            if self._light is None:
                view = self._store(latest[0], d, auto=False, laser_level=self.laser_level)
                if self.kind == "stereo" and self._steady.still is False:  # taken as asked, said at once
                    view.warnings.append(guide.MOVING_WARNING)
                self._steady_reset = True
                return view
            burst = self._begin_burst(latest[0], d, auto=False)  # no level change until it ends
        if not burst["done"].wait(BURST_TIMEOUT_S):
            self._end_burst(burst, ApiError(409, "Not captured: the camera sent no pictures while the lasers took "
                                                 "turns.", "Check the camera, then capture again."))
        if isinstance(burst["result"], ApiError):
            raise burst["result"]
        self._steady_reset = True
        return burst["result"]

    def delete_view(self, index: int) -> None:
        with self._cap_lock:
            with self._lock:
                if self.state not in ("capturing", "result"):
                    raise ApiError(409, f"Views cannot be removed while the calibration is {_state_words(self.state)}.",
                                   "Wait until it has finished.")
                view = next((v for v in self.views if v.index == int(index)), None)
                if view is None:
                    raise ApiError(404, f"View {int(index) + 1} is no longer in this calibration.",
                                   "Reload the page to see the views it has.")
                self.views.remove(view)
                self._thumbs.pop(view.index, None)
                if self._depth is not None:  # its own lock only, never this session's
                    self._depth.remove(view.index)
                rows = [r for v in self.views for r in v.rows()]
                lit_meta = {str(i): {"laser": laser, "view": v.index} for v in self.views for i, _, _, laser in v.lit}
                level_meta = {str(v.index): v.laser_level for v in self.views if v.laser_level is not None}
            if self._snap is not None:
                if "lit" in self._snap.meta:
                    self._snap.meta["lit"] = lit_meta
                if "laser_level" in self._snap.meta:
                    self._snap.meta["laser_level"] = level_meta
                self._snap.write_index(rows)
                for _, _, f in view.rows():
                    self._snap.remove(f)
        log.info("calibration view %d removed", index)

    def set_auto(self, enabled: bool) -> None:
        with self._lock:
            self.auto = bool(enabled)

    def thumb(self, index: int) -> bytes:
        import cv2

        with self._lock:
            view = next((v for v in self.views if v.index == int(index)), None)
            cached = self._thumbs.get(int(index))
            folder = self.recording
        if view is None or folder is None:
            raise ApiError(404, f"View {int(index) + 1} is no longer in this calibration.",
                           "Reload the page to see the views it has.")
        if cached is not None:
            return cached
        img = cv2.imread(str(folder / "frames" / view.file), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ApiError(404, f"The picture of view {int(index) + 1} is missing.", "Capture the view again.")
        left = img[:, : img.shape[1] // 2]
        h, w = left.shape[:2]
        small = cv2.resize(left, (THUMB_W, max(1, int(round(h * THUMB_W / w)))), interpolation=cv2.INTER_AREA)
        data = encode_jpeg(small, 80)
        with self._lock:
            self._thumbs[int(index)] = data
        return data

    # ------------------------------------------------------------------ IMU recording
    def imu_start(self) -> None:
        from ohs.app.live import Recorder, new_recording_dir

        with self._lock:
            if self.kind != "imu":
                raise ApiError(409, "Only the motion sensor step records all the time.", "Capture views instead.")
            if self.state not in ("armed", "capturing", "result"):
                raise ApiError(409, f"Recording cannot start while the calibration is {_state_words(self.state)}.",
                               "Press Stop first." if self.state == "recording" else "Wait until it has finished.")
        if self._restart is not None:
            safe_call("restarting the virtual scanner", self._restart)
        path = new_recording_dir(self.rec_base, "imu")
        try:
            rec = Recorder(path, calib=self.calib, source=self.source_name, meta=self.meta, **self.budget)
        except Exception as e:
            log.warning("cannot create the recording folder %s: %s", path, e)
            raise ApiError(500, "The recording could not be started: its folder could not be made.",
                           "Check the free disk space, then press Start again.") from e
        with self._lock:
            t_ref = self._last_frame_t
            hist = [] if self._restart is not None else [s for s in self._imu_hist
                                                        if t_ref is None or s.t_host >= t_ref - 1.0]
            self._imu_rec = rec
            self.recording = path
            self.state = "recording"
            self._imu_t0 = self._imu_t_last = None
            self._imu_seen = self._imu_board = 0
            self._imu_done_s = None
            self._imu_problem = None
            self._imu_skip = 1 if self._restart is not None else 0
            self.result = None
            self._imu_finish.clear()
        if hist:
            rec.put_imu(hist)
        log.info("IMU recording to %s", path)

    def imu_stop(self, auto: bool = False) -> None:
        with self._lock:
            if self.state != "recording":
                if auto:
                    return
                raise ApiError(409, "The motion sensor is not recording.", "Press Start first.")
            elapsed = (self._imu_t_last - self._imu_t0) if (self._imu_t0 is not None and self._imu_t_last is not None) else 0.0
            if not auto and elapsed < IMU_MIN_S:
                raise ApiError(409, f"Keep turning: {max(1, math.ceil(IMU_MIN_S - elapsed))} s more.",
                               "The motion sensor calibration needs 2 s of holding still and then at least 20 s of "
                               "turning. Or press Cancel to start over.")
            rec, self._imu_rec = self._imu_rec, None
            self.state = "capturing"
            self._imu_done_s = float(elapsed)
            seen, board = self._imu_seen, self._imu_board
        s = rec.close(stopped="auto" if auto else "user", board_fraction=round(board / seen, 3) if seen else None)
        log.info("IMU recording stopped after %.1f s: %d frames", elapsed, s.get("n_frames", 0))
        why = getattr(rec, "stopped", None)  # the recorder's own sentence when it stopped at its budget
        write_error = getattr(rec, "error", None) is not None
        problem = {"stopped": why, "write_error": write_error} if (why or write_error) else None
        with self._lock:
            self._imu_problem = problem
        if write_error:
            log.warning("the IMU recording %s has frames that could not be written: %s", self.recording, rec.error)
            self._notify("error", f"{IMU_WRITE_FAILED} {IMU_RECORD_AGAIN}")
        elif why:
            self._notify("error", f"The motion sensor recording stopped: {why}"
                         + (f" Press Finish & calibrate to use the {elapsed:.0f} s recorded." if elapsed >= IMU_MIN_S
                            else f" The {elapsed:.0f} s recorded are too short for the motion sensor calibration. "
                                 f"{IMU_RECORD_AGAIN}"))
        elif auto:
            self._notify("info", f"The motion sensor recording stopped after {elapsed:.0f} s: press Finish & calibrate")
        safe_call("publishing the session", self._on_change)

    # ------------------------------------------------------------------ solving
    def begin_solve(self) -> dict:
        with self._cap_lock, self._lock:
            if self.state not in ("capturing", "result"):
                raise ApiError(409, f"The calibration cannot be worked out while it is {_state_words(self.state)}.",
                               "Press Stop first." if self.state == "recording" else
                               "Press Start and record first." if self.state == "armed" else
                               "Wait until it has finished.")
            if self.kind == "imu":
                if self.recording is None or self._imu_done_s is None:
                    raise ApiError(409, "There is no motion sensor recording yet.",
                                   "Press Start, hold still for 2 s, turn the scanner for 20 to 60 s, then press Stop.")
                p = self._imu_problem
                if p and p["write_error"]:  # a gap in the frames: the board's poses and the sensor no longer pair up
                    raise ApiError(409, IMU_WRITE_FAILED, IMU_RECORD_AGAIN)
                if p and p["stopped"] and self._imu_done_s < IMU_MIN_S:
                    raise ApiError(409, f"{p['stopped']} The {self._imu_done_s:.0f} s recorded are too short: the motion "
                                        f"sensor calibration needs at least {IMU_MIN_S:.0f} s.", IMU_RECORD_AGAIN)
            else:
                need, n = MIN_VIEWS[self.kind], len(self.views)
                if n < need:
                    raise ApiError(409, f"Capture at least {need} view{'s' if need != 1 else ''} first ({n} so far).",
                                   guidance(self.kind, self.lines))
            self.state = "solving"
            self.result = None
            note = None
            p = self._imu_problem if self.kind == "imu" else None
            if p and p["stopped"]:  # long enough: worked out from what was recorded, and the result says so
                note = (f"{p['stopped']} The motion sensor calibration used the {self._imu_done_s:.0f} s recorded before "
                        "that. If the result is not good enough, free some disk space or use a faster disk, then record "
                        "this step again.")
            return {"views": [v.index for v in self.views], "recording": self.recording,
                    "n_frames": len(self.views), "note": note}

    def finish_solve(self, result: dict, report: dict | None, value: Any) -> bool:
        with self._lock:
            if self.state != "solving":
                return False
            self.result = result
            self.report = report
            self.value = value
            per = {int(p["index"]): p for p in result.get("per_view") or []}
            if self.kind != "imu":
                for v in self.views:
                    p = per.get(v.index)
                    v.error_px = None if p is None else p.get("error_px")
                    v.bad = bool(p.get("bad")) if p is not None else False
            self.state = "capturing" if result.get("grade") == "failed" else "result"
        return True

    def solve_aborted(self, why: str | None = None) -> None:
        with self._lock:
            if self.state != "solving":
                return
            self.state = "capturing"
            if why:
                self.result = calib_results.failed_result(self.kind, why)

    def continue_(self) -> None:
        with self._lock:
            if self.state not in ("result", "capturing"):
                raise ApiError(409, f"There is nothing to continue: the calibration is {_state_words(self.state)}.",
                               "Start a calibration first.")
            self.state = "armed" if (self.kind == "imu" and self.state == "result") else "capturing"
            if self.kind == "imu" and self.state == "armed":
                self._imu_done_s = None
            self.result = None
        self._steady_reset = True


# --------------------------------------------------------------------------- the manager
def _idle(target: str, lines: Any = None) -> dict:
    return {"state": "idle", "kind": None, "target": target, "id": None, "started": None, "auto": True, "views": [],
            "target_views": [0, 0], "min_views": 0, "guidance": "", "emitters": "", "job_id": None, "result": None,
            "recording": None, "saved": None, "lasers": list(lines or guide.STANDARD_LINES), "one_at_a_time": False}


class CalibrationManager:
    """The calibration lifecycle for the :class:`~ohs.server.studio.Studio` (see the module docstring)."""

    def __init__(self, studio: Any) -> None:
        self.st = studio
        self.session: CalibrationSession | None = None  # the current one (active), or the last one saved
        self.last_report: dict | None = None
        self._job: Any = None
        self.pressed_at: float | None = None  # when the trigger press being handled went down (time.monotonic)

    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        s = self.session
        return s is not None and s.active

    def busy(self, hint: str) -> ApiError:
        """The refusal of what cannot be done while a calibration is open (UX_PLAN R9): one whose result waits to be
        saved is not "running", and the sentence says what to do with it; else "A calibration is running." with
        ``hint``."""
        s = self.session
        if s is not None and s.state == "result":
            return ApiError(409, "A calibration result is waiting in Setup: save it or close it first.",
                            "Open Setup to review the result, then save it or close it.")
        return ApiError(409, "A calibration is running.", hint)

    def state(self) -> dict:
        s = self.session
        if s is None:
            return _idle(self.st.setup.target(), self.lines())
        return s.to_dict()

    def lines(self) -> tuple[str, ...]:
        """The configured lasers (``[lasers] lines``)."""
        lasers = getattr(self.st.cfg, "lasers", None)
        return tuple(getattr(lasers, "lines", None) or guide.STANDARD_LINES)

    def publish(self) -> None:
        self.st.hub.publish_json({"type": "calib_session", **self.state()})

    def _active_or_409(self) -> CalibrationSession:
        s = self.session
        if s is None or not s.active:
            raise ApiError(409, "No calibration is running.",
                           "Start one in Setup: Cameras, Lasers, Motion sensor (IMU) or the Calibration check.")
        if s.kind == "focus":  # no views, nothing worked out or saved (X4m)
            raise ApiError(409, "Laser focusing has no views to capture, work out or save.",
                           "Press Next laser or the trigger to go on, or Cancel to stop focusing.")
        if s.kind == "sweep":
            raise ApiError(409, sweep.NO_VIEWS_TEXT, "Press Record, or Stop when you have moved everywhere.")
        return s

    @property
    def _sweep(self) -> bool:
        """The "record and move" calibration is open (its solve and save are its own)."""
        return self.active and self.session.kind == "sweep"

    def sweep_record(self) -> dict:
        """Record and move: start recording, or add another recording."""
        return sweep.record(self)

    def sweep_stop(self) -> dict:
        """Record and move: stop recording and work it out."""
        return sweep.stop(self)

    def _focus_or_409(self) -> Any:
        s = self.session
        if s is None or not s.active or s.kind != "focus":
            raise ApiError(409, "Laser focusing is not running.", "Start Focus the lasers in Setup first.")
        return s

    def focus_laser(self, name: str) -> dict:
        """Laser focusing: focus laser ``name`` (every laser off for a comparison picture, then it alone)."""
        with self.st._lock:
            s = self._focus_or_409()
            s.select(name)
        self.publish()
        return s.to_dict()

    def focus_next(self) -> dict:
        """Laser focusing: the current laser is done, the next one is lit; after the last one the step is over."""
        st = self.st
        with st._lock:
            s = self._focus_or_409()
            finished = s.next_laser()
            if finished:
                s.finish()
                self._end(s, keep=True)  # every laser off, the exposure back, the summary kept for the screen
                st.notify("info" if s.off_confirmed else "warn", s.ending_text(calib_focus.FINISHED_WORDS))
        safe_call("publishing the calibration", self.publish)
        if finished:
            safe_call("publishing the device", st.publish_device)
        return s.to_dict()

    def focus_ended(self, s: Any, why: str) -> None:
        """Laser focusing ended itself (its own thread; every laser is off already): idle too long, the control board
        did not take a switch, or it failed."""
        st = self.st
        with st._lock:
            if self.session is not s or not s.active:
                return
            self._end(s, keep=True)
        level, what, after = calib_focus.SELF_END.get(why, calib_focus.SELF_END["failed"])
        if not s.off_confirmed and level == "info":
            level = "warn"
        st.notify(level, s.ending_text(what, after))
        safe_call("publishing the calibration", self.publish)
        safe_call("publishing the device", st.publish_device)

    # ------------------------------------------------------------------ emitters
    def _levels(self, kind: str) -> tuple[float, float, float]:
        from ohs.app.capture import PROFILE

        return self.st.cfg.emitters.levels(PROFILE[kind])

    def _emitters_on(self, s: CalibrationSession) -> None:
        """The step's emitters on, unless it has ended or is solving: the solve's end and ``continue_`` call
        this outside ``Studio._lock``, and an end in between switched them off (under ``_emit_lock``)."""
        dev = self.st.devices
        if dev.source == "camera" and dev.has_pico and any(self._levels(s.kind)):
            with getattr(s, "_emit_lock", None) or contextlib.nullcontext():  # (a test's stand-in has none)
                if not getattr(s, "active", True) or getattr(s, "state", "capturing") in ("solving", "result"):
                    return
                if getattr(s, "_stop", None) is not None and s._stop.is_set():  # it is ending: _off_first has been
                    return
                dev.emitters_to(s.emitter_levels(self._levels(s.kind)))  # the session's own laser levels, if it set them

    def _auto_level(self, kind: str, source: str) -> tuple[Any, dict | None, Any]:
        """``(set_levels, ceiling, board_levels)`` when the session sets the laser brightness itself
        (module docstring), else ``(None, None, None)``: the lasers / check step on the camera with a
        control board, config ``emitters.auto_level`` on. The ceiling is the profile's level per
        family; ``board_levels`` the control board's own levels (``Devices.emitter_levels``)."""
        em = self.st.cfg.emitters
        dev = self.st.devices
        if kind not in ("lasers", "check") or source != "camera" or not dev.has_pico or not getattr(em, "auto_level", True):
            return None, None, None
        base = self._levels(kind)
        if not (base[0] > 0 or base[1] > 0):
            return None, None, None

        def set_levels(levels: dict) -> bool:  # quiet: a failure here makes the levels unsure, no notice
            return dev.emitters_to((float(levels.get("vertical", base[0])), float(levels.get("horizontal", base[1])),
                                    float(base[2])), quiet=True)

        return set_levels, {"vertical": float(base[0]), "horizontal": float(base[1])}, dev.emitter_levels

    def _one_at_a_time(self, kind: str, source: str, cam: Any, lines: tuple[str, ...],
                       current: Callable[[], tuple] | None = None) -> tuple[Any, str | None]:
        """``(light, why_not)``: the function that lights only some lasers, when the laser step can
        light them one at a time (module docstring), else None and, when the build asks for it but
        the device cannot, why."""
        lasers = getattr(self.st.cfg, "lasers", None)
        if kind != "lasers" or lasers is None or not lasers.separate():
            return None, None
        if source == "sim":
            if cam is None or not hasattr(cam, "light") or not set(lines) <= set(getattr(cam, "laser_names", ())):
                return None, None
            return cam.light, None
        dev = self.st.devices
        if not dev.has_pico:
            return None, None
        if not dev.pico_per_laser():
            return None, ("The control board's firmware switches each pair of lasers together, so the lasers are calibrated "
                          "all at once. Update the firmware to 1.2.0 (firmware/main.py) to light them one at a time.")
        levels = self._levels(kind)

        def light(names: Any) -> None:
            only = None if names is None else tuple(lasers.channel_of(n) for n in names)
            if not dev.emitters_to(current() if current is not None else levels, only=only):
                raise RuntimeError("the control board did not take the new levels")

        return light, None

    def _calib_exposure(self, kind: str, source: str) -> float | None:
        """The camera exposure the lasers / check step sets while it runs (``camera.calib_exposure``), on a
        real camera with DirectShow / Media Foundation units only; None: the step leaves the exposure alone."""
        value = getattr(getattr(self.st.cfg, "camera", None), "calib_exposure", None)
        if kind not in ("lasers", "check", "focus") or source != "camera" or value is None:
            return None
        backend = str(self.st.devices.camera_info().get("backend") or "")
        if backend.upper().startswith("V4L"):
            log.info("camera.calib_exposure is not used with the %s backend (other exposure units)", backend)
            return None
        return float(value)

    def _exposure_on(self, s: CalibrationSession) -> None:
        """The session's short exposure (its start, and capturing again after a solve)."""
        if getattr(s, "exposure_controlled", False):
            s.apply_exposure()

    def _exposure_back(self, s: CalibrationSession) -> None:
        """The camera back to its configured exposure, when the session set its own."""
        if getattr(s, "exposure_controlled", False):
            self.st.devices.restore_exposure()

    def _emitters_text(self, kind: str, source: str, has_pico: bool) -> str:
        lines = any(self._levels(kind))
        if source == "sim":
            return "Simulated line lasers on" if lines else "Lasers and dots off: room light only (simulated)"
        if not lines:
            return "Lasers and dots off: room light only"
        if not has_pico:
            return ("No control board (Pico or ESP32): the line lasers stay off, so switch them on another way (Class 3R, "
                    "never look into the beams)")
        return "Line lasers on: Class 3R, never look into the beams"

    # ------------------------------------------------------------------ start / end
    def start(self, kind: str) -> dict:
        st = self.st
        if kind not in KINDS:
            raise ApiError(400, "The app does not know this calibration step.",
                           "Pick Cameras, Lasers, Motion sensor (IMU) or the Calibration check in Setup.")
        warn = None
        with st._lock:
            if st.session is not None and st.session.active:
                raise ApiError(409, "A scan is running.", "Stop the scan first, then calibrate.")
            if self.active and self.session.kind == "focus":  # it calibrates nothing (X4m)
                raise ApiError(409, calib_focus.RUNNING_TEXT, "Finish it or cancel it first.")
            if self._sweep:
                raise ApiError(409, sweep.RUNNING_TEXT, "Finish it or cancel it first.")
            if self.active:
                raise ApiError(409, f"The {_STEP_WORDS.get(self.session.kind, 'other')} calibration is already "
                                    "running.", "Finish it or cancel it first.")
            dev = st.devices
            if dev.busy:
                raise ApiError(409, f"The scanner is not ready: {_busy_words(dev.busy)}.",
                               "Wait until it has finished, then try again.")
            if not dev.connected:
                raise ApiError(409, "No scanner is connected.",
                               "Connect the camera or the simulator first (the Connect step in Setup).")
            source = dev.source
            if source == "replay":
                raise ApiError(409, "Calibration needs the live camera or the simulator, not a replayed recording.",
                               "Connect the camera or the simulator first.")
            target = "sim" if source == "sim" else "device"
            calib = st.setup.load_calibration(target)
            if kind == "focus":  # X4m: a session of its own (ohs.server.calib_focus); no camera calibration needed
                s = self.session = calib_focus.start(self, target, calib, source)
                if s.ending:  # its worker ended it during the start, before it was the session: end it now
                    self.focus_ended(s, s.end_why or "failed")
                safe_call("publishing the calibration", self.publish)  # the step runs: a failed publish is no error
                safe_call("publishing the device", st.publish_device)
                return s.to_dict()
            if kind == "sweep":  # record and move: a session of its own; no camera calibration needed
                s = self.session = sweep.start(self, target, calib, source)
                safe_call("publishing the calibration", self.publish)
                safe_call("publishing the device", st.publish_device)
                return s.to_dict()
            if kind != "stereo" and calib is None:
                raise ApiError(409, f"The {_STEP_WORDS.get(kind, kind)} calibration needs the cameras calibrated "
                                    "first.", "Calibrate the cameras first (the Cameras step in Setup).")
            if kind == "imu" and source == "camera" and not dev.imu_available():
                raise ApiError(409, "The motion sensor calibration needs the motion sensor on the control board "
                                    "(Pico or ESP32), and it sends nothing.",
                               "Connect the control board with a USB cable that carries data, then connect the camera "
                               "again.")
            if source == "camera" and kind in ("lasers", "check") and not dev.has_pico:
                warn = ("No control board (Pico or ESP32): the line lasers cannot be switched on by the app. Switch them on "
                        "another way, or connect the control board and start again. Class 3R lasers: never look into the beams.")
            st.end_aim()  # the trigger's aim light goes off before this step sets its own levels
            if source == "sim":
                dev.set_sim_scene(f"calib_{kind}")
            s = None
            try:
                if kind != "stereo":
                    size = st._wait_first_frame(5.0)
                    want = tuple(int(v) for v in calib.stereo.image_size)
                    if size is not None and tuple(size) != want:
                        raise ApiError(409, f"The camera sends {size[0]}×{size[1]} pictures, but the cameras were "
                                            f"calibrated at {want[0]}×{want[1]}.",
                                       "Calibrate the cameras again at this picture size (the Cameras step in Setup).")
                cam = dev.sim_camera() if source == "sim" else None
                spec = st.setup.calib_spec(target)
                lines = self.lines()
                base = (st.sim_dir / "calibration") if target == "sim" else (st.cfg.paths.scans_path / "calibration")
                board = {"squares_x": spec.squares_x, "squares_y": spec.squares_y, "square_mm": spec.square_mm,
                         "marker_mm": spec.marker_mm, "dictionary": spec.dictionary}
                meta = {"purpose": f"calib_{kind}", "ohs_version": __version__, "app": "OpenHandScan Studio",
                        "target": target, "board": board, "board_scale": st.setup.board_scale(target),
                        "paper": st.cfg.board.paper, "guidance": guidance(kind, lines), "camera": jsonable(dev.camera_info()),
                        "pico": dev.pico_hello() or None, "emitters": list(self._levels(kind)) if source == "camera" else None}
                if kind in ("lasers", "check"):
                    meta["lasers"] = list(lines)
                set_levels, ceiling, board_levels = self._auto_level(kind, source)
                exposure = self._calib_exposure(kind, source)
                box: dict = {}  # the session, once made: one laser at a time lights at its levels
                current = None
                if set_levels is not None:
                    def current() -> tuple:
                        base = self._levels(kind)
                        return box["s"].emitter_levels(base) if "s" in box else base
                light, why_not = self._one_at_a_time(kind, source, cam, tuple(lines), current)
                if why_not:
                    warn = why_not
                channel_of = None  # the burst's order on the board's wires ([lasers] channels); the simulator: by names
                if light is not None:
                    meta["one_at_a_time"] = True
                    lasers_cfg = getattr(st.cfg, "lasers", None)
                    if source != "sim" and lasers_cfg is not None:
                        channel_of = lasers_cfg.channel_of
                        if getattr(lasers_cfg, "channels", None):  # the wiring in the recording, only when one is set
                            meta["laser_channels"] = {n: channel_of(n) for n in lines}
                from ohs.app.live import recorder_budget

                s = CalibrationSession(
                    kind=kind, target=target, spec=spec, calib=calib, paper=str(st.cfg.board.paper).lower(), hub=st.hub,
                    rec_base=base, source_name=dev.source_name(), meta=meta,
                    emitters=self._emitters_text(kind, source, dev.has_pico),
                    truth=getattr(cam, "true_calibration", None) if cam is not None else None,
                    restart=getattr(cam, "restart", None) if (cam is not None and kind == "imu") else None,
                    notify=st.notify, on_change=self.publish, sim=source == "sim", lines=lines,
                    light=light, settle_frames=BURST_SETTLE_FRAMES["sim" if source == "sim" else "camera"],
                    on_view=safe_call("looking for a simulated operator",
                                      getattr(dev, "view_listener", lambda: None)),
                    budget=recorder_budget(st.cfg), set_levels=set_levels, ceiling=ceiling,
                    board_levels=board_levels,
                    set_exposure=dev.set_camera_exposure if exposure is not None else None, exposure=exposure,
                    channel_of=channel_of)
                box["s"] = s
                s.turned = lambda: bool(getattr(st.cfg.camera, "upside_down", False))
                if (kind in ("stereo", "lasers", "check") and not s.turned()
                        and (getattr(calib, "imu", None) is not None or dev.imu_available())):
                    from ohs.server.upright import UprightVote

                    s.upright = UprightVote(R_ci=getattr(getattr(calib, "imu", None), "R_ci", None), per_view=True)
                    s.on_upright = lambda vote: st.offer_upside_down("calibration", vote)
                s.start()
                self._emitters_on(s)
                dev.attach(s)  # first: it tries again an earlier step's exposure restore that had failed
                self._exposure_on(s)
            except BaseException:
                dev.detach()
                if s is not None:
                    safe_call("stopping the failed calibration", s.stop)
                safe_call("switching the emitters off", dev.emitters_off)
                if s is not None and s.exposure_controlled:
                    dev.restore_exposure()
                if source == "sim":
                    safe_call("switching the simulator back", lambda: dev.set_sim_scene("demo"))
                raise
            self.session = s
        st.notify("info", f"{_KIND_TITLE[kind]} started" + (f" ({s.emitters})" if source == "camera" else ""))
        if warn:
            st.notify("warn", warn)
        if kind in WARMUP_KINDS:  # X4l: a calibration made while the scanner warms up may not fit it warm (a warning)
            try:  # never at the cost of the step: whatever fails here, the step has started
                from ohs.calib import warmup

                state = getattr(st.devices, "warmup", lambda: None)()
                told = warmup.notice(state)
                if told:
                    log.info("the %s step started while the scanner warms up: %s", kind, state)
                    st.notify("warn", told)
            except Exception:
                log.exception("the warm-up notice of the %s step failed", kind)
        self.publish()
        st.publish_device()
        return s.to_dict()

    def _off_first(self, s: Any) -> None:
        """Every laser off before the end waits for anything (a thread to join, up to 10 s; a recording to be written), and
        nothing of the session lights one after it (its ``_stop`` is looked at under ``_emit_lock`` before each switch)."""
        with s._emit_lock:
            stop = getattr(s, "_stop", None)
            if stop is not None:
                stop.set()
            self.st.devices.emitters_off()

    def off_now(self) -> None:
        """The session, if any, is about to be ended: its lasers go off before the caller waits for ``Studio._lock``. Only for
        callers that then end whatever session is active under the lock, so none is left dark and half ended."""
        s = self.session
        if s is not None and s.active:
            safe_call("switching the lasers off", lambda: self._off_first(s))

    def _end(self, s: CalibrationSession, keep: bool = False) -> None:
        """Every laser off; then detach, stop, emitters off again, cancel a solve, simulator back to the demo (under
        ``Studio._lock``)."""
        st = self.st
        safe_call("switching the emitters off first", lambda: self._off_first(s))
        try:
            try:
                st.devices.detach()
            finally:  # stopped even when detach raised, so the session sends nothing more
                s.stop()
        finally:  # off and the configured exposure even when detach or stop raised
            with s._emit_lock:  # a brightness level being sent lands first: the off comes last
                safe_call("switching the emitters off", st.devices.emitters_off)
                if getattr(s, "exposure_controlled", False):  # every end (save, cancel, lost device, app closing)
                    safe_call("putting the camera exposure back", st.devices.restore_exposure)
        if s.kind in ("focus", "sweep"):  # every laser off, confirmed by the board (or not: the ending notices say which)
            with s._emit_lock:
                safe_call("switching the lasers off", s.switch_off)
        if s.kind == "focus":  # a laser's focus changed: its line may have moved (a notice only)
            moved = safe_call("judging the focused lasers", s.moved_notice)
            if moved:
                st.notify("warn", moved)
        job = self._job
        if job is not None and job.active:
            safe_call("cancelling the calibration job", lambda: st.jobs.cancel(job.id))
        if s.target == "sim" and st.devices.source == "sim":
            try:
                st.devices.set_sim_scene("demo")
            except Exception as e:
                log.warning("could not switch the simulator back to the demo: %s", e)
        if not keep:
            self.session = None

    def cancel(self) -> dict:
        st = self.st
        self.off_now()
        with st._lock:
            s = self.session
            if s is None or not s.active:
                self.session = None
                return self.state()
            folder = s.recording
            self._end(s)
        if folder:
            log.info("the cancelled calibration's views are kept in %s", folder)
        if s.kind == "focus":
            st.notify("info" if s.off_confirmed else "warn", s.ending_text(calib_focus.CANCELLED_WORDS))
        elif s.kind == "sweep":
            st.notify("info" if s.off_confirmed or "lasers" not in s.parts else "warn",
                      s.ending_text(sweep.CANCELLED_WORDS, sweep.KEPT_WORDS if folder else ""))
        else:
            st.notify("info", "Calibration cancelled." + (" The views captured so far are kept on disk." if folder else ""))
        self.publish()
        st.publish_device()
        return self.state()

    def on_device_lost(self, kind: str, message: str) -> None:
        """The device reported a failure (events thread, under ``Studio._lock``)."""
        s = self.session
        if s is None or not s.active:
            return
        if kind == "pico" and s.kind == "sweep" and s.state in ("solving", "result"):  # nothing is lit or recorded any more
            return
        if kind == "pico" and s.kind not in ("imu", "focus", "sweep"):  # laser focusing cannot go on without the board
            self.st.notify("warn", f"The control board disconnected. {STILL_LIT_TEXT} Connect it again before "
                                   "you capture more views.")
            return
        folder = s.recording
        self._end(s)
        if folder:
            log.info("the cancelled calibration's views are kept in %s", folder)
        if s.kind == "focus":
            self.st.notify("error", s.ending_text(calib_focus.LOST_WORDS,
                                                  " Connect the scanner again, then start the step again."))
            self.publish()
            return
        if s.kind == "sweep":
            self.st.notify("error", s.ending_text(sweep.LOST_WORDS, (sweep.KEPT_WORDS if folder else "") + sweep.AGAIN_AFTER_WORDS))
            self.publish()
            return
        self.st.notify("error", "The calibration was cancelled because the scanner stopped."
                                + (" The views captured so far are kept on disk." if folder else "")
                                + " Connect the scanner again, then start the step again.")
        self.publish()

    def shutdown(self) -> None:
        self.off_now()
        with self.st._lock:
            s = self.session
            if s is not None and s.active:
                self._end(s)

    def on_trigger(self, kind: str) -> None:
        """The Pico trigger during a session (events thread): short = capture (IMU: start / stop), long = solve;
        laser focusing: short = the next laser."""
        s = self.session
        pressed, self.pressed_at = self.pressed_at, None
        if s is None or not s.active:
            return
        try:
            if s.kind == "focus":  # laser focusing: short = the next laser
                s.touch()
                if kind == "long":
                    self.st.notify("info", calib_focus.LONG_PRESS_TEXT)
                else:
                    self.focus_next()
                return
            if s.kind == "sweep":  # record and move: a press starts and stops the recording, but never gives up a result
                state = s.state
                if state == "result":
                    self.st.notify("info", sweep.RESULT_PRESS_TEXT)
                elif state == "solving":  # (sweep_record would wait for the lock, and the solve may be over by then)
                    raise ApiError(409, *sweep.CANNOT_RECORD[state])
                elif state == "armed" and s.screen_only:
                    self.st.notify("info", sweep.SCREEN_PRESS_TEXT)
                elif state in ("armed", "recording") and s.stopped_itself(pressed):  # the press was meant as Stop
                    if state == "armed":  # (else the stop's own notice is on its way)
                        self.st.notify("info", sweep.STOPPED_PRESS_TEXT)
                else:
                    (self.sweep_stop if state == "recording" else self.sweep_record)()
                return
            if kind == "long":
                if s.state in ("capturing", "result"):
                    self.solve()
                return
            if s.kind == "imu":
                if s.state == "armed":
                    self.imu_start()
                elif s.state == "recording":
                    self.imu_stop()
                else:
                    self.st.notify("info", "Hold the trigger down to work out the calibration, or press Start in the "
                                           "app to record again.")
                return
            if s.state == "capturing":
                self.capture()
            elif s.state == "result":
                self.st.notify("info", "Press Continue in the app to add more views, or save the calibration.")
        except ApiError as e:
            self.st.notify("warn", str(e))  # its detail and its hint, two sentences

    # ------------------------------------------------------------------ views
    def capture(self) -> dict:
        s = self._active_or_409()
        view = s.capture()
        self.publish()
        return {"view": view.to_dict(s.stereo), "session": s.to_dict()}

    def delete_view(self, index: int) -> dict:
        s = self._active_or_409()
        s.delete_view(index)
        self.publish()
        return s.to_dict()

    def set_auto(self, enabled: bool) -> dict:
        s = self._active_or_409()
        s.set_auto(enabled)
        self.publish()
        return s.to_dict()

    def imu_start(self) -> dict:
        with self.st._lock:
            s = self._active_or_409()
            s.imu_start()
        self.st.notify("info", "Recording the motion sensor: hold the scanner still for 2 s, then turn it slowly about "
                               "all three axes.")
        self.publish()
        return s.to_dict()

    def imu_stop(self) -> dict:
        s = self._active_or_409()
        s.imu_stop()
        return s.to_dict()

    def thumb(self, index: int) -> bytes:
        s = self.session
        if s is None:
            raise ApiError(404, "There is no calibration with views now.", "Start a calibration and capture views first.")
        return s.thumb(index)

    def report(self) -> dict:
        if self.last_report is None:
            raise ApiError(404, "No calibration has been worked out yet.", "Press Finish & calibrate first.")
        return self.last_report

    # ------------------------------------------------------------------ solve
    def solve(self) -> Any:
        if self._sweep:
            return sweep.solve(self)
        st = self.st
        # lock order Studio._lock -> _emit_lock (CalibrationSession.__init__): a brightness level being sent
        # lands first, then leaving capturing and the off come last; the Studio's lock only briefly
        with st._lock:
            s = self._active_or_409()
            if self._job is not None and self._job.active:
                raise ApiError(409, "The calibration is already being worked out.", "Wait for it to finish.")
            s._emit_lock.acquire()
            try:
                snap = s.begin_solve()
            except BaseException:
                s._emit_lock.release()
                raise
        try:
            safe_call("switching the emitters off", st.devices.emitters_off)
            self._exposure_back(s)  # the result is shown in the configured exposure; capturing again sets the short one
        finally:
            s._emit_lock.release()
        kind = s.kind

        def run(ctx: Any) -> dict:
            from ohs.app import capture
            from ohs.server.jobs import JobCancelled

            rec = snap["recording"]
            n_frames = 0
            try:
                from ohs.io.recording import RecordingReader

                n_frames = len(RecordingReader(rec))
            except Exception as e:
                log.warning("the calibration recording %s cannot be read: %s", rec, e)
                raise ApiError(409, "The captured views cannot be read back from the disk.",
                               "Check the free disk space, then capture the views again.") from e
            step = max(1, math.ceil(n_frames / IMU_FLOW_FRAMES)) if kind == "imu" else 1
            first = {"stereo": "Calibrating the two cameras (up to a minute)…",
                     "lasers": "Finding the laser lines and the board…", "imu": "Following the board in every frame…",
                     "check": "Checking the calibration…"}[kind]
            ctx.progress(0.03, first, force=True)

            def progress(k: int, n: int) -> None:
                ctx.check()
                what = "frame" if kind in ("imu", "check") else "view"
                ctx.progress(0.05 + 0.85 * (k + 1) / max(n, 1), f"Looking at {what} {k + 1} of {n}")

            try:
                value, report = capture.run_flow(kind, rec, s.spec, s.calib, step=step, paper=s.paper, progress=progress,
                                                 lasers=s.lines)
            except JobCancelled:
                raise
            except Exception as e:
                reason = calib_results.plain_error(e)
                res = calib_results.failed_result(kind, reason)
                if snap.get("note"):  # the recording stopped early: said first
                    res["advice"].insert(0, calib_results.advice(snap["note"], "start_over"))
                self.last_report = {"kind": kind, "error": str(e), "recording": str(rec)}
                s.finish_solve(res, self.last_report, None)
                log.warning("%s calibration failed: %s", kind, e)
                raise ApiError(422, reason, res["advice"][0]["text"] if res["advice"] else None) from e
            ctx.progress(0.93, "Checking the result…", force=True)
            res = calib_results.build_result(kind, value, report if isinstance(report, dict) else {"report": report},
                                             view_ids=snap["views"], target=s.calib, truth=s.truth, sim=s.sim,
                                             lines=s.lines, turned=bool(s.turned()),
                                             lasers_calibrated=calib_results.corrects_height(s.calib),
                                             self_calibrate=bool(getattr(getattr(st.cfg, "process", None),
                                                                         "self_calibrate", False)))
            s.carry = None
            if kind == "stereo" and res["grade"] != "failed":  # calkeep: the lasers and the motion sensor carry over
                s.carry = self._carry(s, value, ctx)
                for part in ("lasers", "imu"):
                    p = (s.carry or {}).get(part)
                    if p:
                        res.setdefault("notes", []).append(calib_carry.words(p, saved=False))
            if snap.get("note"):  # the recording stopped early (the recorder's budget): said first
                res["advice"].insert(0, calib_results.advice(snap["note"], "start_over"))
            full = jsonable(report if isinstance(report, dict) else {"report": report})
            full = {**full, "studio": {"kind": kind, "session": s.id, "target": s.target, "grade": res["grade"],
                                       "views": snap["views"]}}
            if s.carry:  # what Save will carry over (calkeep), the values left out
                full["studio"]["carry"] = jsonable({k: {a: b for a, b in p.items() if a != "value"}
                                                    for k, p in s.carry.items() if isinstance(p, dict)})
            self.last_report = full
            safe_call("writing the report", lambda: capture.write_report(full, Path(rec) / f"calib_report_{kind}.json"))
            s.finish_solve(res, full, value)
            if kind == "check":
                mended = res.get("rows_mended_px")  # a height mismatch Make mesh corrects: the cameras did not fail
                parts = calib_results.check_failed_parts(report if isinstance(report, dict) else {}, bool(s.sim),
                                                         rows_mended=mended is not None)
                st.setup.record_last_check(s.target, res["ok"], res["verdict"], parts=parts, rows_mended_px=mended,
                                           verdict_unmended=res.get("verdict_unmended"))
                safe_call("publishing the setup", st.setup.publish)
            if res["grade"] == "failed":
                raise ApiError(422, f"{res['headline']}: {res['verdict']}",
                               res["advice"][0]["text"] if res["advice"] else None)  # the result's own plain words
            return {"kind": kind, "session": s.id, "result": res, "message": res["headline"]}

        def done(job: Any) -> None:
            if job.state == "cancelled":
                s.solve_aborted()
            elif job.state == "failed" and s.state == "solving":  # an unexpected error before the result
                s.solve_aborted(job.error or "The calibration failed.")
            if s.active and s.state == "capturing":
                safe_call("switching the emitters on", lambda: self._emitters_on(s))
                safe_call("setting the camera exposure", lambda: self._exposure_on(s))
            if job.state == "done":
                self.st.notify("info", f"{s.result['headline']}: {s.result['verdict']}" if s.result else "Calibrated")
            elif job.state == "failed":
                self.st.notify("warn", failure_notice(job, "The calibration failed."))
            self.publish()

        job = st.jobs.submit("calibrate", run, message="Queued for calibration",
                             meta={"calib_kind": kind, "calib_session": s.id}, on_done=done)
        with s._lock:
            s.job_id = job.id
        self._job = job
        self.publish()
        return job

    def _carry(self, s: Any, value: Any, ctx: Any) -> dict | None:
        """The saved laser and motion sensor calibration carried over to the new cameras ``value``
        (:mod:`ohs.server.calib_carry`), worked out in the solve so that Save writes every part at once."""
        from ohs.server.jobs import JobCancelled

        existing = self.st.setup.load_calibration(s.target)
        if existing is None or (not existing.lasers and existing.imu is None):
            return None
        what = {"lasers": "the laser calibration", "imu": "the motion sensor calibration"}
        span = {"lasers": (0.94, 0.965), "imu": (0.965, 0.99)}  # one after the other: the bar only goes forward

        def progress(kind: str, k: int, n: int) -> None:
            ctx.check()
            lo, hi = span[kind]
            ctx.progress(lo + (hi - lo) * min(1.0, (k + 1) / max(n, 1)), f"Carrying {what[kind]} over to the new "
                                                                          "cameras…")

        try:
            return calib_carry.carry(existing, value, base=s.rec_base, spec=s.spec, paper=s.paper, lines=s.lines,
                                     progress=progress, cancelled=JobCancelled)
        except JobCancelled:
            raise
        except Exception:  # never at the cost of the camera calibration: Save then moves the parts over itself
            log.exception("carrying the lasers and the motion sensor over to the new cameras failed")
            return None

    def continue_(self) -> dict:
        with self.st._lock:
            s = self._active_or_409()
            s.continue_()
        if s.kind != "imu":
            safe_call("switching the emitters on", lambda: self._emitters_on(s))
            safe_call("setting the camera exposure", lambda: self._exposure_on(s))
        self.publish()
        return s.to_dict()

    # ------------------------------------------------------------------ save
    def save(self, force: bool = False) -> dict:
        from ohs.app import capture

        if self._sweep:
            return calib_sweep_result.save(self, self.session, force)
        st = self.st
        with st._lock:
            s = self._active_or_409()
            r = s.result
            if s.kind == "check":
                raise ApiError(409, "A calibration check is not saved: it only tells you whether the calibration "
                                    "is still valid.", "Its result is already in Setup. Calibrate again the parts it "
                                                    "flagged.")
            if r is None or s.state != "result":
                raise ApiError(409, "There is no calibration result to save.", "Press Finish & calibrate first.")
            if r.get("grade") == "failed":
                raise ApiError(409, "A failed calibration cannot be saved.", "Add views and calibrate again.")
            if not r.get("ok") and not force:
                raise ApiError(409, f"This calibration is only {r.get('grade')}, so it is not saved unless you ask "
                                    "for it.", "Add views and calibrate again, or press Save anyway.")
            path = st.setup.calibration_path(s.target)
            existing = st.setup.load_calibration(s.target)
            # the temperature of the step: its recording's (an IMU recording has it), else the IMU's now
            temp = capture.recording_temperature(s.recording) if s.recording is not None else None
            if temp is None:
                temp = safe_call("reading the IMU temperature", lambda: st.devices.imu_temp_c())
            new, _engine_notes = capture.merge_calibration(existing, s.kind, s.value, lasers=s.lines,
                                                           temperature_c=temp)
            carried = None
            if s.kind == "stereo" and existing is not None and (existing.lasers or existing.imu is not None):
                try:
                    carried = getattr(s, "carry", None)
                    if not carried or carried.get("base_id") != existing.id:  # the file changed since the solve
                        carried = calib_carry.carry(existing, s.value, base=s.rec_base, spec=s.spec, paper=s.paper,
                                                    lines=s.lines, resolve=False)
                    new = calib_carry.apply(new, existing, carried)
                except Exception:  # never at the cost of the camera calibration: the parts are dropped, as before
                    log.exception("carrying the lasers and the motion sensor over at Save failed: they are dropped")
                    carried = None
            # what the parts carried over were saved at, or are judged at today: asked while their file is still there
            kept_grade = {p: st.setup.part_grade(s.target, p) for p in ("lasers", "imu")} if s.kind == "stereo" else {}
            try:
                backup = capture.save_calibration(new, path)
            except OSError as e:
                log.warning("the calibration could not be written to %s: %s", path, e)
                raise ApiError(500, f"The calibration could not be saved to {path}.",
                               "Check the free disk space and that no other program has the file open, then save "
                               "again.") from e
            notes = self._notes(s.kind, existing, new, s.value, s.lines, carried)
            if backup is not None:
                notes.append(f"The previous calibration is kept as {Path(backup).name}.")
            # the grade it was saved at (kept below good: Save anyway), with the step's verdict, for Setup to say
            # (the verdict without its in-session advice and pointers to the result page: setup.kept_verdict)
            st.setup.record_part(s.target, s.kind, calib_results.part_summary(s.kind, s.report or {}, s.value), s.id,
                                 grade=r.get("grade"), verdict=kept_verdict(r.get("verdict"), r.get("advice")))
            if s.kind == "stereo":
                for part, gone in (("lasers", not new.lasers), ("imu", new.imu is None)):
                    p = (carried or {}).get(part)
                    if gone:
                        st.setup.drop_part(s.target, part)
                    elif p and p.get("value") is not None:
                        if p.get("how") == "resolved":  # worked out again: the carry's own grade and words
                            grade, verdict = p.get("grade_after"), calib_carry.words(p)
                        else:  # the same planes or motion sensor moved over: the grade it was saved at
                            grade, verdict = kept_grade[part]
                        st.setup.record_part(s.target, part, calib_carry.summary(p), s.id, grade=grade,
                                             verdict=verdict)
            s.mark_saved({"path": str(path), "backup": str(backup) if backup is not None else None, "notes": notes})
            self._end(s, keep=True)
            if s.target == "device":
                st.devices.reload_calibration()
        setup_state = st.setup.state()
        st.notify("info", f"Saved the {_STEP_WORDS.get(s.kind, s.kind)} calibration to {path}."
                  + (f" {' '.join(notes)}" if notes else ""))
        st.hub.publish_json({"type": "setup", **setup_state})
        self.publish()
        st.publish_device()
        return {"session": s.to_dict(), "setup": setup_state}

    @staticmethod
    def _notes(kind: str, existing: Any, new: Any, value: Any, lines: Any = None, carried: Any = None) -> list[str]:
        notes: list[str] = []
        if kind == "stereo" and carried:  # calkeep: what was carried over, from when, or why a step is due again
            notes.extend(calib_carry.words(p) for p in (carried.get("lasers"), carried.get("imu")) if p)
        elif kind == "stereo" and existing is not None:
            gone = (["laser calibration"] if existing.lasers else []) + (["motion sensor calibration"]
                                                                         if existing.imu is not None else [])
            if gone:
                notes.append(f"The new camera calibration replaces the old one, so the {' and the '.join(gone)} "
                             f"{'were' if len(gone) > 1 else 'was'} removed: calibrate "
                             f"{'them' if len(gone) > 1 else 'it'} again (steps 5 and 6).")
        if kind == "lasers":
            for name in (tuple(lines) if lines else guide.STANDARD_LINES):
                if name not in (value or {}):
                    kept = existing is not None and name in existing.lasers
                    notes.append(f"The {guide.line_label(name)} laser could not be calibrated from these views: "
                                 + ("its previous calibration was kept." if kept else "it is still missing."))
            if lines and existing is not None:  # capture.merge_calibration drops them
                for name in existing.lasers:
                    if name not in tuple(lines):
                        notes.append(f"The {calib_results._label(name)} laser is no longer in the laser settings, so its old "
                                     "calibration was removed.")
        return notes
