"""The "record and move" calibration: record while moving the scanner over the board, and the app works out the rest.

The board lies flat on the table. The person presses Record, holds still for 2 s, moves slowly, and follows one plain hint at a
time (:mod:`ohs.server.calib_sweep_live`); the last one asks to turn the scanner quicker, for the motion sensor. The recording
stops by itself when nothing is missing any more, or on Stop, and is worked out as a job by the engine
(:mod:`ohs.app.calib_sweep`): cameras, lasers and motion sensor from the same pictures. The result says "good" or what is
missing in one sentence; Record again adds to what is there.

:class:`SweepSession` is a device sink like :class:`~ohs.server.calib_focus.FocusSession`.
:class:`~ohs.server.calibration.CalibrationManager` starts it for the kind ``"sweep"`` (:func:`start`), hands it what is asked
of it (:func:`record`, :func:`stop`, :func:`solve`; saving: :mod:`ohs.server.calib_sweep_result`) and ends it the way it ends every
kind (``_end``: detach, stop, every laser off, the configured exposure back). It needs no calibration.

**States**: ``armed`` (Record can be pressed; also after a recording that stopped on a fault, and after a cancelled or failed
solve: :attr:`SweepSession.say` has the sentence) -> ``recording`` -> ``solving`` -> ``result`` (or ``armed`` when nothing could be
solved) -> ``saved``. No recording is ever deleted; the ones that go together are solved together.

**Recording** (:class:`~ohs.app.live.Recorder`, with the settings' budget). At most :data:`RECORD_HZ` pictures a second are
kept (the engine looks at 15), chosen by the clock alone. Motion sensor samples come from the first second on.

**Lit and unlit pictures in turn** (:class:`Lamps`). With a control board every laser is on together for :data:`PHASE_S`, then off
for as long. No scan switches its lasers with the camera (the firmware's ``ALT`` does, but nothing in the app uses it), so the
app switches them, and tells each picture's light from its own time: one taken within :data:`BEFORE_S` before or :data:`AFTER_S`
after a switch may hold some of both and is left out (counted in ``meta.json``); a switch lasts from the command to the board's
answer. That is 1.4 flashes a second, slow enough not
to trouble people who are sensitive to flicker (3 a second and more). The levels are the Lasers step's, and stay. While only
the turning is left the lasers stay off: those pictures are too quick for them. The simulator's lasers switch with a picture.

**Exposure** (a real camera with a control board): the Lasers step's (``camera.calib_exposure``) and its rule, one step at a
time by the paper's brightness, but only until the recording starts: then it stays, so that all pictures of a recording show
the corners and the lines alike and the blur limit means the same in all of them. Record waits for it, at most
:data:`LIGHT_S`. Without a control board the camera's own exposure is left alone, as the Cameras step does.

**What goes together** (:func:`~ohs.server.calib_sweep_result.next_recording`). A new recording adds to those there. When the last
result says that the cameras' pictures were no good, none of them is used again; when it says so of the lasers or the motion
sensor alone, the older recordings stay for the rest, and that part comes from the new one. The last result that can be saved stays
until a new one is there: whatever ends a recording or a solve before that goes back to it (:meth:`SweepSession.settle`).

**Safety**: every laser off when the recording stops, on solve, cancel, a lost device, an error in a thread of this step, the app
closing, after :data:`MAX_S` (by the pictures' time, and on a real scanner by the PC's clock too), and when no picture came for
:data:`NO_PICTURES_S`; and before the end of the step waits for anything. A control board that switched them off by itself, or a
PC that stood still, ends the recording: they are not lit again without the person. Stop and every end switch them off before
they wait for ``Studio._lock``. The lock order is CalibrationSession's: ``Studio._lock`` -> ``_emit_lock`` -> ``_lock``; no thread of this step is joined with ``_emit_lock`` held.
"""
from __future__ import annotations

import collections
import logging
import math
import secrets
import shutil
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ohs.app import calib_sweep as S
from ohs.server import calib_guide as guide
from ohs.server import calib_results
from ohs.server.calib_focus import NOT_OFF_TEXT, OFF_TEXT, BoardError
from ohs.server.calib_sweep_live import STILL_S, TURN_S, Hints, LiveSweep, hint_message, key, words
from ohs.server.calib_sweep_result import KIND, carry_over, sweep_result
from ohs.server.imaging import encode_jpeg
from ohs.server.protocol import ApiError, jsonable, now_iso, preview_message
from ohs.server.util import LatestWorker, RateMeter, join_thread, safe_call

__all__ = ["KIND", "TITLE", "SweepSession", "Lamps", "start", "record", "stop", "solve"]

log = logging.getLogger(__name__)

MIN_S = 40.0  # recorded before it stops by itself
MORE_S = 10.0  # ... of a recording that adds to others
MAX_S = 240.0
USABLE_S = 3.0  # a shorter recording is not used
RECORD_HZ = 30.0
LIVE_HZ = 10.0
THINK_S = 0.4  # the list and the hint are worked out this often (seldomer when they take long)
PREVIEW_HZ = 9.0
PREVIEW_W = 640
PHASE_S = 0.35
BEFORE_S = 0.04
AFTER_S = 0.08
PRESS_S = 1.5  # a trigger press this soon after a recording that stopped by itself was meant as Stop
AWAY_S = 1.0  # the lamps' thread away for longer than this, lit or dark: the lasers stay off
SIM_SETTLE = 1  # the simulator's picture after a switch was drawn before it
LIGHT_S = 5.0
EXPOSURE_RANGE = (-8.0, -4.0)  # as ohs.server.calibration's (a test keeps them the same)
EXPOSURE_STEP_S = 1.0
BLACK_DN = 8.0  # a picture this dark is black, whatever the exposure
EXPOSURE_SETTLE = 3  # pictures that may still show the exposure before
NO_PICTURES_S = 10.0  # none came for this long: the recording stops (a camera that is lost is told sooner)
FREE_S = 90.0  # there must be room for a recording this long
PNG_SHARE = 0.6  # of a picture's bytes, at most, in its file (the owner's calibration recordings: 0.35)
OFF_RETRY_S = 0.3
MAX_ERRORS = 3

TITLE = "Record-and-move calibration"
GUIDANCE_TEXT = ("Lay the board flat on the table. Press Record, hold still for 2 seconds, then move the scanner slowly over the "
                 "board and do what the hint says. It stops by itself when it has enough.")
READY_TEXT = "Point the scanner at the board on the table from about 35 cm (14 in), then press Record."
LIGHT_TEXT = "One moment: hold the scanner over the board while the brightness of the picture is set."
DONE_TEXT = "That is enough. One moment."
RUNNING_TEXT = "The record-and-move calibration is already running."
NO_VIEWS_TEXT = "This calibration records while you move: there are no views to capture."
LASERS_BUSY_TEXT = "The calibration has the lasers: finish or cancel it first."
CANCELLED_WORDS = "Calibration cancelled."
LOST_WORDS = "The calibration ended because the scanner stopped."
DISCONNECTED_WORDS = "The calibration ended because the scanner was disconnected."
KEPT_WORDS = " What was recorded is kept on disk."
AGAIN_AFTER_WORDS = " Connect the scanner again, then start the step again."
FAILED_WORDS = "The calibration ended because something went wrong inside the app."
FAILED_AFTER_WORDS = " Start it again; if it happens again, please report it."
SHORT_TEXT = "That was too short to use. Press Record and move for about a minute."
EARLIER_TEXT = "The result before it is still here and can still be saved."
RESULT_PRESS_TEXT = "The result is on the screen: press Save to keep it, or Record again, there."
STOPPED_PRESS_TEXT = "It had stopped already. Press again to record."
SCREEN_PRESS_TEXT = "Press Record on the screen to record again."
BOARD_GONE_TEXT = "The control board is not connected, so the lasers cannot be switched on."
NO_BOARD_TEXT = "There is no control board, so only the cameras are calibrated: no lasers and no motion sensor."
MOVED_NOTE = "The two recordings do not fit together, so only the newest one is used."
MOVED_SHORT_TEXT = "The two recordings do not fit together, and the newest one alone is too short. Record a whole new one."
OTHER_NOTE = "The earlier recording was made with other settings, so only the newest one is used."
UNREADABLE_TEXT = "The recording cannot be read back from the disk. Check the free disk space, then record a whole new one."
CANCELLED_SOLVE_TEXT = "The working out was cancelled. Your recording is kept: press Work it out, or Record to add to it."
FAILED_SOLVE_TEXT = ("The calibration could not be worked out. Your recording is kept: press Work it out to try again, or Record to "
                     "add to it.")
#: why the recording stopped by itself -> the level of the notice, what happened, what to do when it is too short to go on
STOP_WORDS = {
    "done": ("info", "That was enough: the recording stopped by itself.", ""),
    "limit": ("info", "The recording stopped after 4 minutes.", ""),
    "silent": ("warn", "The recording stopped: no pictures came from the camera.", "Check its USB cable, then press Record to go on."),
    "disk": ("error", "The recording stopped: the disk could not keep up.",
             "Close other programs or use a faster disk, then press Record to go on."),
    "write": ("error", "The recording stopped: the disk is full or cannot be written.", "Free some space, then press Record to go on."),
    "lamps": ("warn", "The recording stopped: the control board did not take a laser switch.",
              "Check its USB cable, then press Record to go on."),
    "safety": ("warn", "The recording stopped: the control board switched the lasers off for safety.",
               "Press Record to go on; if it happens again, check its USB cable."),
    "away": ("warn", "The recording stopped: the PC stood still for a moment.", "Press Record to go on."),
    "failed": ("error", "The recording stopped because something went wrong inside the app.",
               "Press Record to go on; if it happens again, please report it."),
}
CANNOT_RECORD = {"recording": ("It is recording already.", "Press Stop first."),
                  "solving": ("The last recording is still being worked out.", "Wait until it has finished.")}


#: what the last result that can be saved is made of (SweepSession.settle)
KEPT = ("result", "report", "value", "carry", "carry_from", "solved_from")


def _scene(frame: Any) -> float:
    """The picture's median level."""
    return float(np.median(np.asarray(frame.left)[::8, ::8]))


def _r(x: Any, nd: int = 2) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)


# --------------------------------------------------------------------------- the lasers
class LampsStopped(RuntimeError):
    """The lasers must not be lit again without the person (``why``: a key of :data:`STOP_WORDS`)."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


class Lamps:
    """Every laser on and off in turn while recording, and what light a picture holds (module docstring).

    ``send(on)`` switches all lasers together; it raises when the board did not take it. None: there are none. ``by_clock``: a
    real camera, whose pictures carry the time they were taken on the PC's clock (``time.perf_counter``): a thread of the
    session calls :meth:`tick`. Else (the simulator) the switch comes with a picture, in :meth:`light_of`. ``stops()``: how often
    the control board has switched its lasers off by itself, for safety: after one, :meth:`tick` lights nothing any more
    (:class:`LampsStopped`), nor after the thread was away for :data:`AWAY_S` (the PC asleep or frozen)."""

    def __init__(self, send: Callable[[bool], None] | None, by_clock: bool, stops: Callable[[], int] | None = None) -> None:
        self._send, self.by_clock = send, bool(by_clock)
        self._stops = stops or (lambda: 0)
        self._stops0 = 0
        self._ticked: float | None = None  # the last tick's end
        self._lock = threading.Lock()
        self._log: collections.deque = collections.deque(maxlen=64)  # [sent, answered (inf: not yet), on]
        self.on = False
        self.wanted = False
        self._t = -math.inf  # the last switch (the PC's clock, or the simulator's pictures' time)
        self._old_until = -1  # simulator: pictures up to this one show the light before the last switch
        self.between = 0  # pictures left out

    def ready(self) -> None:
        """A recording begins: what the board did before does not count."""
        self._stops0, self._ticked, self.between = self._stops(), None, 0

    def _switch(self, on: bool, index: int) -> None:
        # entered before it is sent: the board switches some time before its answer (54 ms, up to 119 with busy threads), and a
        # picture of that time may hold either light
        entry = [time.perf_counter(), math.inf, on]
        with self._lock:
            self._log.append(entry)
            self._old_until, self.on = index, on
        try:
            self._send(on)
        finally:  # a refused switch may have worked all the same: the pictures around it are left out either way
            with self._lock:
                entry[1] = time.perf_counter()

    def off(self) -> None:
        """Every laser off, sent whatever the state."""
        if self._send is not None:
            self._switch(False, self._old_until)

    def tick(self) -> float:
        """The clock's turn: switch if it is due; how long until the next one (s)."""
        if self._send is None or not self.by_clock:
            return 1.0
        if self._stops() != self._stops0:
            raise LampsStopped("safety")
        since = time.perf_counter() if self._ticked is None else self._ticked
        if not self.on and time.perf_counter() - since > AWAY_S:  # dark: the next switch would light them
            raise LampsStopped("away")
        if not self.wanted:
            if self.on:
                self._switch(False, -1)
        elif time.perf_counter() - self._t >= PHASE_S:
            self._switch(not self.on, -1)
            self._t = time.perf_counter()  # from the answer on: a slow board makes the turns longer, not the usable part shorter
        self._ticked = time.perf_counter()
        if self._ticked - since > AWAY_S:  # away while lit (the switch above was an off), or within the switch
            raise LampsStopped("away")
        return max(0.002, PHASE_S - (self._ticked - self._t)) if self.wanted else 0.05

    def light_of(self, frame: Any) -> str | None:
        """``"dark"``, ``"lasers"``, or None: a switch fell near this picture."""
        if self._send is None:
            return "dark"
        t, i = float(frame.t_host), int(frame.index)
        if not self.by_clock:
            out = ("lasers" if self.on else "dark") if i > self._old_until else None
            if (self.wanted and not 0.0 <= t - self._t < PHASE_S) or (self.on and not self.wanted):
                self._t = t
                self._switch(self.wanted and not self.on, i + SIM_SETTLE)
            return out
        with self._lock:
            near = any(a - BEFORE_S < t < b + AFTER_S for a, b, _ in self._log)  # b: inf while the board has not answered
            before = [on for _, b, on in self._log if b + AFTER_S <= t]
        return None if near else "lasers" if before and before[-1] else "dark"


# --------------------------------------------------------------------------- the session
class SweepSession:
    """From start to save or cancel (module docstring)."""

    kind = KIND

    def __init__(self, *, target: str, spec: Any, calib: Any, paper: str, lines: Sequence[str], parts: Sequence[str], hub: Any,
                 rec_base: str | Path, source_name: str, meta: dict, lamps: Lamps, notify: Callable[[str, str], None],
                 on_stop: Callable[["SweepSession", str], None], on_fail: Callable[["SweepSession"], None],
                 set_exposure: Callable[[float], bool] | None = None, exposure: float | None = None, budget: dict | None = None,
                 truth: Any = None, emitters: str = "", restart: Callable[[], None] | None = None,
                 on_hint: Callable[[dict | None], None] | None = None) -> None:
        from ohs.app.live import LatestSlot

        self.target, self.spec, self.calib, self.paper = target, spec, calib, paper
        self.lines, self.parts = tuple(lines), tuple(parts)
        self.hub, self.rec_base, self.source_name, self.meta, self.lamps = hub, Path(rec_base), source_name, dict(meta), lamps
        self._notify, self._on_stop, self._on_fail = notify, on_stop, on_fail
        self._set_exposure = set_exposure if exposure is not None else None
        self._exp = None if self._set_exposure is None else min(EXPOSURE_RANGE[1], max(EXPOSURE_RANGE[0], float(exposure)))
        self.budget, self.truth, self.emitters = dict(budget or {}), truth, emitters
        self._restart, self._on_hint = restart, on_hint
        self.turned: Callable[[], bool] = lambda: False
        self.upright: Any = None  # the motion sensor's vote on which way up the cameras are (ohs.server.upright)
        self.on_upright: Callable[[Any], None] | None = None
        self.id = f"sweep-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        self.started = now_iso()
        self.state = "armed"
        self.say: str | None = None  # why it is in this state, one sentence for the person
        self.result: dict | None = None
        self.report: dict | None = None
        self.value: Any = None  # the last solve's ScannerCalibration
        self.carry: dict | None = None  # the older parts moved over to the new cameras, from the calibration carry_from (its id)
        self.carry_from: str | None = None
        self.job_id: str | None = None
        self.saved: dict | None = None
        self.recording: Path | None = None  # the newest one
        self.scans: list[S.SweepScan] = []  # the recordings that go together, looked through
        self.unread: list[tuple[Any, Path]] = []  # recorded, not looked through yet: (recorder, folder)
        self.kept: list[str] = []  # every recording made in this session
        self.note: str | None = None  # how the last recording stopped, for the result
        self.solved_from: str | None = None  # the newest recording of the result
        self._next: dict = {"anew": False, "redo": []}  # what the next recording does with those there (next_recording)
        self._asked: list[dict] = []  # what the last result said is missing
        self._failed_before: set[str] = set()  # the parts that said "again" in this session
        self._waiting: dict | None = None  # the last result that can be saved, while there is no newer one (KEPT)
        self._unsolved = False  # there is a recording that no finished solve has used
        self._starting = False  # Record is being got ready (between the locks)
        self.board: Callable[[], bool] = lambda: True  # is the control board, which the lasers need, connected?
        self._light_end: str | None = None  # the exposure is at the end of its range and the picture still "dark" / "bright"
        self._light: str | None = None  # the picture is that, and so no board is found in it
        self._lock = threading.RLock()
        self._emit_lock = threading.RLock()
        self._slot = LatestSlot()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._preview: LatestWorker | None = None
        self.off_confirmed = False
        self._ending = False
        # the recording
        self._rec: Any = None
        self._live: LiveSweep | None = None
        self._stopping: str | None = None
        self.screen_only = False  # a solve ended without a result to save, perhaps with nobody there: the trigger does not record
        self._t_fault: float | None = None  # when the newest recording stopped by itself (time.monotonic)
        self._closer: threading.Thread | None = None  # writes a recording that is not worked out yet to its end
        self.stage: str | None = None  # light, still, moving, turning
        self._t0: float | None = None
        self._t_last: float | None = None
        self._t_pressed = self._t_arrived = 0.0  # the PC's clock: Record, and the newest picture
        self._slot_done = -1
        self._last_kept: Any = None  # the picture recorded last (LiveSweep.look's ``before``)
        self.n_kept = 0
        self._imu_hist: collections.deque = collections.deque(maxlen=4096)
        self._t_newest: float | None = None
        self.size: tuple[int, int] | None = None
        # the exposure
        self._seen_index = -1
        self._exp_after = -1
        self._t_exp: float | None = None
        self._settled = self._set_exposure is None
        # live
        self._hints = Hints()
        self._hint: dict | None = None
        self._errors = 0
        self.rate = RateMeter()
        self._t_live = self._t_preview = self._t_think = 0.0
        self._think_cost = 0.0
        self._preview_seq = 0
        self._t_upright = -math.inf

    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        return self.state not in ("saved", "stopped")

    @property
    def exposure_controlled(self) -> bool:
        return self._set_exposure is not None

    @property
    def seconds(self) -> float:
        """Recorded so far (the pictures' time)."""
        with self._lock:
            return 0.0 if self._t0 is None or self._t_last is None else self._t_last - self._t0

    @property
    def lasers_off(self) -> bool | None:
        """Did the control board confirm the last off, and was nothing lit since? None: no lasers here, or a recording runs."""
        if "lasers" not in self.parts or self.state == "recording":
            return None
        return bool(self.off_confirmed and not self.lamps.on)

    def stopped_itself(self, pressed: float | None = None) -> bool:
        """Did the newest recording stop by itself less than :data:`PRESS_S` before the trigger went down (None: just now)?"""
        t = self._t_fault
        return t is not None and (time.monotonic() if pressed is None else pressed) - t < PRESS_S

    def to_dict(self) -> dict:
        """The ``calib_session`` fields of every kind, and ``sweep``."""
        with self._lock:
            return {"state": self.state, "kind": KIND, "target": self.target, "id": self.id, "started": self.started, "auto": True,
                    "views": [], "target_views": [0, 0], "min_views": 0, "guidance": GUIDANCE_TEXT, "emitters": self.emitters,
                    "job_id": self.job_id, "result": self.result, "recording": str(self.recording) if self.recording else None,
                    "saved": self.saved, "lasers": list(self.lines), "one_at_a_time": False, "camera_exposure": self._exp,
                    "sweep": {"parts": list(self.parts), "stage": self.stage, "say": self.say, "recordings": list(self.kept),
                              "used": len(self.scans) + len(self.unread), "min_s": self._min_s(), "max_s": MAX_S,
                              "anew": bool(self._next["anew"]), "redo": list(self._next["redo"]), "waiting": self._waiting is not None,
                              "lasers_off": self.lasers_off, "can_record": self.state in ("armed", "result"),
                              "can_solve": self.state in ("armed", "result") and self._unsolved and bool(self.scans or self.unread)}}

    def _min_s(self) -> float:
        return MORE_S if self.scans else MIN_S

    def thumb(self, index: int) -> bytes:
        raise ApiError(404, "This calibration keeps no pictures of single views.", "Its recording is kept on disk.")

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._preview = LatestWorker("ohs-calib-sweep-preview", self._encode_preview)
        for name, fn in (("ohs-calib-sweep", self._run), ("ohs-calib-sweep-work", self._run_work),
                         ("ohs-calib-sweep-lamps", self._run_lamps)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            self._threads.append(t)
            t.start()

    def stop(self) -> None:
        """Stop the threads; a recording in progress is closed and kept (the manager switches the lasers off after this)."""
        with self._lock:
            if self.state != "saved":
                self.state = "stopped"
            self.lamps.wanted = False
            rec, self._rec = self._rec, None
            waiting = [r for r, _ in self.unread]
        self._stop.set()
        if "lasers" in self.parts:  # before anything is waited for: a thread, or a disk that hangs
            self.switch_off()
        for t in self._threads:
            join_thread(t, 10.0)
        if self._preview is not None:
            self._preview.close(timeout=3.0)
        for r in [rec, *waiting]:
            if r is not None:
                safe_call("closing the recording", lambda r=r: r.close(stopped="cancelled", **self._end_meta()))

    def mark_saved(self, saved: dict) -> None:
        with self._lock:
            self.saved, self.state = saved, "saved"

    def apply_exposure(self) -> None:
        """Send the step's exposure (its start, and before a recording); nothing once it has ended."""
        if self._set_exposure is None:
            return
        with self._emit_lock:
            if self.state not in ("armed", "recording", "result"):
                return
            ok = safe_call("setting the camera exposure", lambda: self._set_exposure(self._exp)) is True
            with self._lock:
                self._exp_after, self._settled = self._seen_index + EXPOSURE_SETTLE, False
        log.info("camera exposure for the sweep: %s%s", self._exp, "" if ok else " (not taken)")

    # ------------------------------------------------------------------ the lasers
    def switch_off(self) -> bool:
        """Every laser off, sent again once when the board did not take it (as the focus step does). True: taken."""
        with self._emit_lock:
            self.lamps.wanted = False
            for attempt in range(2):
                self.off_confirmed = safe_call("switching the lasers off", lambda: self.lamps.off() or True) is True
                if self.off_confirmed or attempt:
                    break
                time.sleep(OFF_RETRY_S)
        if not self.off_confirmed:
            log.warning("the sweep: the control board did not confirm the lasers off (sent twice)")
        return self.off_confirmed

    def ending_text(self, what: str, after: str = "") -> str:
        """An ending notice: ``what`` happened, whether the lasers are known to be off, then ``after``."""
        if "lasers" not in self.parts:
            return f"{what}{after}"
        return f"{what} {OFF_TEXT if self.off_confirmed else NOT_OFF_TEXT}{after}"

    def _run_lamps(self) -> None:
        while not self._stop.is_set():
            wait = 0.05
            try:
                with self._emit_lock:
                    if self.state == "recording" and self._stopping is None and not self._stop.is_set():
                        wait = self.lamps.tick()
            except LampsStopped as e:
                log.warning("the sweep: the lasers stay off (%s)", e.why)
                self._fault(e.why)
            except Exception as e:
                log.warning("the sweep: a laser switch failed: %s", e)
                self._fault("lamps")
            self._watch()  # here too: the thread that looks at the pictures may hang in one
            self._stop.wait(min(wait, 0.05))

    def _watch(self) -> None:
        """The recording ends when no pictures come, and after :data:`MAX_S`."""
        if self.state != "recording":
            return
        now = time.monotonic()
        if now - max(self._t_arrived, self._t_pressed) > NO_PICTURES_S:
            self._fault("silent")
        elif self.seconds >= MAX_S or self.lamps.by_clock and now - self._t_pressed > MAX_S + LIGHT_S + NO_PICTURES_S:
            self._fault("limit")

    # ------------------------------------------------------------------ recording
    def _may_record(self) -> None:
        if self._stop.is_set() or self.state not in ("armed", "result"):  # _stop: it is being ended
            raise ApiError(409, *CANNOT_RECORD.get(self.state, ("The calibration is over.", "Start it again in Setup.")))
        if "lasers" in self.parts and not self.board():
            raise ApiError(409, BOARD_GONE_TEXT, ("Save the result or cancel" if self.state == "result" else "Cancel")
                           + ", then press Connect in Setup and start this step again.")

    def prepare(self) -> tuple[LiveSweep, tuple]:
        """What Record needs that takes long (the looks of the recordings there are gone through), made with no lock held: the
        picture and every button go on meanwhile. ``begin`` checks that nothing changed."""
        with self._lock:
            self._may_record()
            size, scans, asked, redo = self.size, list(self.scans), list(self._asked), list(self._next["redo"])
            solved = self.value if scans else None
            imu = ((self.result or {}).get("parts") or {}).get("imu") or {}
            of = (self.state, size, [id(s) for s in scans], id(self.value))
        if size is None:
            raise ApiError(409, "The camera has not sent a picture yet.", "Wait a moment, then press Record again.")
        live = LiveSweep(self.spec, size, names=self.lines, paper=self.paper, parts=self.parts, prior=scans, asked=asked, calib=self.calib,
                         solved=solved, imu_done=bool(scans) and bool(imu.get("ok")) and "imu" not in redo, redo=redo)
        return live, of

    def begin(self, live: LiveSweep, of: tuple) -> None:
        """Record pressed: a new recording (the first, or one that adds to those there), with what :meth:`prepare` made."""
        from ohs.app.live import Recorder, new_recording_dir

        with self._lock:
            self._may_record()
            size = self.size
            if of != (self.state, size, [id(s) for s in self.scans], id(self.value)):
                raise ApiError(409, "Something else happened just now, so the recording was not started.", "Press Record again.")
        if size is None:
            raise ApiError(409, "The camera has not sent a picture yet.", "Wait a moment, then press Record again.")
        need = int(FREE_S * RECORD_HZ * 2 * size[0] * size[1] * PNG_SHARE)
        free = safe_call("reading the free disk space", self._free)
        if free is not None and free < need:
            raise ApiError(409, f"There is too little free space for a recording: it needs about {max(0.1, need / 1e9):.1f} GB, "
                                f"and {free / 1e9:.1f} GB are free.", "Free some space, then press Record again.")
        path = new_recording_dir(self.rec_base, KIND)
        try:
            rec = Recorder(path, calib=self.calib, source=self.source_name,
                           meta={**self.meta, "kinds": True}, **self.budget)
        except Exception as e:
            log.warning("cannot create the recording folder %s: %s", path, e)
            raise ApiError(500, "The recording could not be started: its folder could not be made.",
                           "Check the free disk space, then press Record again.") from e
        if self.state == "result" or not self._settled:  # after a solve the camera is at its own exposure
            self.apply_exposure()
        if self._restart is not None:
            safe_call("restarting the virtual scanner", self._restart)
        with self._emit_lock, self._lock:
            self._live = live
            self._hints, self._hint = Hints(), None
            self.result, self.say, self.note, self._stopping, self._t_fault = None, None, None, None, None
            self.off_confirmed = self.screen_only = False
            self._rec, self.recording = rec, path
            self.kept.append(str(path))
            self._t0 = self._t_last = self._last_kept = None
            self._slot_done, self.n_kept, self._errors = -1, 0, 0
            self.lamps.ready()
            self._t_pressed = time.monotonic()
            self.stage = "still" if self._settled else "light"
            t_ref = self._t_newest
            hist = [] if self._restart is not None else [s for s in self._imu_hist if t_ref is None or s.t_host >= t_ref - 1.0]
            self.state = "recording"
        if hist and "imu" in self.parts:
            rec.put_imu(hist)
            self._live.add_imu(hist)
        log.info("sweep recording to %s", path)

    def _end_meta(self) -> dict:
        """What is known of a recording only at its end, for its ``meta.json``."""
        return {"camera_exposure": self._exp, "pictures_between_lights": int(self.lamps.between)}

    def _free(self) -> int:
        p = self.rec_base.absolute()
        while not p.exists() and p.parent != p:
            p = p.parent
        return int(shutil.disk_usage(p).free)

    def _keep(self, frame: Any, light: str | None) -> bool:
        """Record this picture? (Under the lock.) One per slot of the clock, of a known light."""
        if self.stage == "light":
            return False
        if light is None:
            self.lamps.between += 1
            return False
        slot = 0 if self._t0 is None else math.floor((float(frame.t_host) - self._t0) * RECORD_HZ + S.SLOT_SPARE)
        if slot <= self._slot_done:
            return False
        self._slot_done = slot
        return True

    def leave_recording(self, why: str) -> bool:
        """The recording is over: nothing more is written and no laser is lit after this. The state says what comes next
        (``solving``: :func:`stop` hands it to a job; ``armed``: too little to go on with). False: it was over already. The
        caller holds ``_emit_lock`` and switches the lasers off before letting go of it."""
        with self._lock:
            if self.state != "recording":
                return False
            self.lamps.wanted, self.stage = False, None
            rec, self._rec = self._rec, None
            secs = self.seconds
            usable = secs >= USABLE_S
            if usable:
                self.unread.append((rec, self.recording))
                self._unsolved = True
            enough = usable and (why in ("done", "limit", "user") or secs >= MIN_S)
            _, what, then = STOP_WORDS.get(why, ("info", "", ""))
            if enough:
                self.state, self.say = "solving", None
            else:
                self.settle(f"{what} {then}" if then else SHORT_TEXT)
            self.note = f"{what} The {secs:.0f} seconds recorded before that are used." if enough and then else None
        if not enough:
            def close() -> None:
                safe_call("closing the recording", lambda: rec.close(stopped=why, **self._end_meta()))

            closer = threading.Thread(target=close, name="ohs-calib-sweep-close", daemon=True)
            try:
                closer.start()
            except RuntimeError:  # no memory for a thread
                close()
                raise
            self._closer = closer
        log.info("sweep recording stopped (%s) after %.1f s: %d pictures", why, secs, self.n_kept)
        return True

    def settle(self, say: str | None, result: dict | None = None) -> None:
        """A recording or a solve is over without a result that can be saved: back to the last one that can, else ``armed``
        (``result``: what to show then). Hold ``_lock``."""
        if self._waiting is None:
            self.state, self.say, self.result = "armed", say, result
            return
        for k, v in self._waiting.items():
            setattr(self, k, v)
        self.state, self.say = "result", f"{say} {EARLIER_TEXT}" if say else None

    def finish(self, out: dict, report: dict, value: Any, carry: dict | None, missing: list[dict]) -> None:
        """A solve is over: its result, and what the next recording does with the recordings there (:func:`next_recording`)."""
        with self._lock:
            if self.state != "solving":
                return
            path = self.scans[-1].path
            self._unsolved, self._next, self._asked = False, out["next"], list(missing)
            if self._next["anew"]:  # their folders stay
                self.scans, self._asked = [], []
            redo = set(self._next["redo"])
            self.scans = [replace(s, imu={k: a[:0] for k, a in s.imu.items()} if "imu" in redo else s.imu,
                                  without=tuple({*s.without, *(redo & {"lasers"})})) for s in self.scans] if redo else self.scans
            self._failed_before |= {"cameras"} if self._next["anew"] else redo
            if not out["can_save"]:
                self.screen_only = True
                self.settle(out["verdict"], out)
                return
            self.result, self.report, self.value, self.carry, self.solved_from = out, report, value, carry, path
            self._waiting = {k: getattr(self, k) for k in KEPT}
            self.state, self.say = "result", None

    def stop_pressed(self) -> None:
        """Stop, before :func:`stop` waits for ``Studio._lock``: every laser off and nothing recorded any more. :func:`stop` always
        follows and ends the recording, or finds the session ended."""
        with self._lock:
            if self.state != "recording" or self._stopping is not None:
                return
            self._stopping = "user"
        self.switch_off()

    def _fault(self, why: str) -> None:
        """A thread of this step ends the recording: every laser off here first, then the manager's part in a thread of its own."""
        with self._lock:
            if self.state != "recording" or self._stopping is not None:
                return
            self._stopping, self._t_fault = why, time.monotonic()
        self.switch_off()
        threading.Thread(target=lambda: safe_call("stopping the recording", lambda: self._on_stop(self, why)),
                         name="ohs-calib-sweep-stop", daemon=True).start()

    def _broken(self) -> None:
        """An error outside a recording, again and again: the calibration ends."""
        with self._lock:
            if self._ending or not self.active:
                return
            self._ending = True
        self.switch_off()
        threading.Thread(target=lambda: safe_call("ending the calibration", lambda: self._on_fail(self)),
                         name="ohs-calib-sweep-end", daemon=True).start()

    # ------------------------------------------------------------------ sink (device threads)
    def seed_imu(self, history: list) -> None:
        with self._lock:
            self._imu_hist.extend(history or [])

    def on_frame(self, frame: Any, t_recv: float) -> None:
        light = None
        try:
            light = self._light_of(frame)
        except Exception as e:  # the simulator's switch: a real board's is in the lamps' thread
            log.warning("the sweep: a laser switch failed: %s", e)
            self._fault("lamps")
        self._t_arrived = time.monotonic()
        with self._lock:
            i, t = int(frame.index), float(frame.t_host)
            if i < self._seen_index - 100:  # the camera's counter started again
                self._exp_after = i + EXPOSURE_SETTLE
            self._seen_index, self._t_newest = i, t
            self.size = (int(frame.image_size[0]), int(frame.image_size[1]))
            rec = self._rec if self.state == "recording" and self._stopping is None else None
            kept = rec is not None and self._keep(frame, light) and rec.put_frame(frame, light)
            if kept:
                self._t0 = t if self._t0 is None else self._t0
                self._t_last = t
                self.n_kept += 1
            full = rec is not None and rec.stopped is not None
            show = kept or rec is None or self.stage == "light"  # while recording only what is recorded is looked at
        if full:
            self._fault("disk")
        if show:
            self._slot.put((frame, light if kept else None, self._last_kept if kept else None))
        if kept:
            self._last_kept = frame

    def _light_of(self, frame: Any) -> str | None:
        if self.lamps.by_clock:
            return self.lamps.light_of(frame)
        with self._emit_lock:  # the simulator: the switch comes with the picture
            if self.state != "recording" or self._stopping is not None:
                return "dark"
            return self.lamps.light_of(frame)

    def on_imu(self, samples: list) -> None:
        if not samples:
            return
        with self._lock:
            self._imu_hist.extend(samples)
            rec, live = (self._rec, self._live) if self.state == "recording" and "imu" in self.parts else (None, None)
        if rec is not None and live is not None:
            rec.put_imu(samples)
            live.add_imu(samples)

    def on_event(self, event: Any) -> None:
        with self._lock:
            rec = self._rec if self.state == "recording" else None
        if rec is not None:
            rec.put_event(event)

    # ------------------------------------------------------------------ the live part
    def _guarded(self, what: str, fn: Callable[[], Any]) -> Any:
        """An error in a thread of this step stops the recording; outside one it ends the calibration when it goes on."""
        try:
            out = fn()
            self._errors = 0
            return out
        except Exception:
            log.exception("the sweep: %s failed", what)
            self._errors += 1
            if self.state == "recording":
                self._fault("failed")
            elif self._errors >= MAX_ERRORS:
                self._broken()
            self._stop.wait(0.05)
            return None

    def _run(self) -> None:
        det = guide.BoardDetector("stereo", self.spec, self.calib, self.paper)
        due = 0.0
        while not self._stop.is_set():
            self._watch()
            item = self._slot.take(timeout=0.1)
            if item is None or self._stop.is_set():
                continue
            self._guarded("looking at a picture", lambda item=item: self._step(det, *item))
            due = max(due + 1.0 / LIVE_HZ, time.monotonic())
            if due > time.monotonic():
                self._stop.wait(due - time.monotonic())

    def _run_work(self) -> None:
        while not self._stop.is_set():
            live = self._live if self.state == "recording" else None
            did = live is not None and self._guarded("the live fit", lambda live=live: live.work(self._t_newest or 0.0))
            self._stop.wait(0.02 if did else 0.15)

    def _step(self, det: Any, frame: Any, light: str | None, before: Any = None) -> None:
        self.rate.tick()
        live = self._live
        if live is not None and live.lens_from == "looks":
            det.use_lens(live.lens[0], live.lens[1], frame.image_size)
        d = det.detect(frame)
        self._exposure(det, frame, d)
        self._light = self._too_little_or_much(frame, d)
        recording = self.state == "recording" and live is not None
        view = live.look(frame, "none" if light == "dark" else light, d, before) if recording and light is not None else None
        self._vote(d)
        if recording:
            t, now = self.seconds, time.monotonic()
            self._stage(t)
            if now - self._t_think >= max(THINK_S, 4.0 * self._think_cost):
                self._t_think = now
                self._think(live, t)
                self._think_cost = time.monotonic() - now
            rec = self._rec
            if rec is not None and rec.n_failed > 0:
                self._fault("write")
        self._publish(frame, d, view, recording)

    def _stage(self, t: float) -> None:
        with self._lock:
            if self.state != "recording":
                return
            if self.stage == "light" and (self._settled or time.monotonic() - self._t_pressed > LIGHT_S):
                self.stage = "still"
            elif self.stage == "still" and t >= STILL_S:
                self.stage = "moving"
                self.lamps.wanted = "lasers" in self.parts

    def _think(self, live: LiveSweep, t: float) -> None:
        s = live.think(t, self._light)
        missing = s["missing"]
        turning = bool(missing) and all(m["part"] == "imu" for m in missing[s["urgent"]:])
        with self._lock:
            if self.state != "recording" or self._stopping is not None or self.stage in ("light", "still"):
                return
            self.stage = "turning" if turning else "moving"
            self.lamps.wanted = "lasers" in self.parts and not turning
        entry = self._hints.update(missing, s["urgent"], t)
        if (None if entry is None else key(entry)) != (None if self._hint is None else key(self._hint)):
            log.info("sweep, %.1f s: %s (%d missing)", t, None if entry is None else words(entry, self.turned()), len(missing))
        self._hint = entry
        if self._on_hint is not None:
            safe_call("telling the simulated hand", lambda: self._on_hint(entry))
        if not missing and t >= (MORE_S if live.rec else MIN_S):
            self._fault("done")

    def _vote(self, d: Any) -> None:
        """The motion sensor's vote on which way up the cameras are, one reading a second."""
        if self.upright is None or d.T_cb is None or 0.0 <= d.t - self._t_upright < 1.0:
            return
        self._t_upright = float(d.t)
        with self._lock:
            hist = list(self._imu_hist)[-256:]
        self.upright.add_view(hist, float(d.t))
        if self.on_upright is not None and self.upright.says_turned():
            self.on_upright(self.upright)

    # ------------------------------------------------------------------ the exposure
    def _exposure(self, det: Any, frame: Any, d: Any) -> None:
        """The Lasers step's rule (``CalibrationSession._step_exposure``), only while nothing is written yet."""
        if self._set_exposure is None or int(frame.index) <= self._exp_after:
            return
        if self.state != "armed" and not (self.state == "recording" and self.stage == "light"):
            return
        level = None
        if d.T_cb is not None:
            K = np.asarray(det._raw_model(*frame.image_size)[0], np.float64)
            level = det._paper_level(np.asarray(frame.left), K @ np.column_stack([d.T_cb[:3, 0], d.T_cb[:3, 1], d.T_cb[:3, 3]]))
        board = level is not None
        if level is None:
            level = _scene(frame)
        lo, hi = EXPOSURE_RANGE
        new = self._exp
        way = "bright" if level > (guide.EXPOSURE_PAPER_BRIGHT_DN if board else guide.PAPER_FULL_DN) else \
            "dark" if level < (guide.EXPOSURE_PAPER_DARK_DN if board else guide.EXPOSURE_SCENE_DARK_DN) else None
        if way is not None:
            new = max(lo, self._exp - 1.0) if way == "bright" else min(hi, self._exp + 1.0)
        self._light_end = way if new == self._exp else None
        if new == self._exp:
            self._settled = self._settled or board
            return
        if self._t_exp is not None and 0.0 <= float(d.t) - self._t_exp < EXPOSURE_STEP_S:
            return
        with self._emit_lock:
            if self.state not in ("armed", "recording"):
                return
            ok = safe_call("setting the camera exposure", lambda: self._set_exposure(new)) is True
            log.info("sweep: camera exposure %s -> %s (level %.0f)%s", self._exp, new, level, "" if ok else " (not taken)")
            self._t_exp = float(d.t)
            if ok:
                with self._lock:
                    self._exp, self._exp_after, self._settled = new, self._seen_index + EXPOSURE_SETTLE, False

    def _too_little_or_much(self, frame: Any, d: Any) -> str | None:
        """``"dark"`` / ``"bright"`` when that is why no board is found: a white picture, a black one, or a dark one with the
        exposure at its longest (a dark table beside the board is dark too, but then a longer exposure was left)."""
        if d.T_cb is not None or len(d.ids_l) >= S.MIN_CORNERS:
            return None
        level = _scene(frame)
        if level > guide.PAPER_FULL_DN:
            return "bright"
        return "dark" if level < (guide.EXPOSURE_SCENE_DARK_DN if self._light_end == "dark" else BLACK_DN) else None

    # ------------------------------------------------------------------ live message and preview
    def _publish(self, frame: Any, d: Any, view: S.SweepView | None, recording: bool) -> None:
        now = time.monotonic()
        if now - self._t_live >= 1.0 / LIVE_HZ - 0.004:
            self._t_live = now
            self.hub.publish_json(self._message(frame, d, view, recording))
        hz = min(PREVIEW_HZ, float(self.hub.preview_hz()))
        if hz > 0 and now - self._t_preview >= 1.0 / hz - 0.004 and self._preview is not None:
            self._t_preview = now
            self._preview.submit((frame.left, frame.right))

    def _hint_now(self, recording: bool) -> dict | None:
        turned = bool(self.turned())
        if self._light is not None and (self.stage == "light" if recording else self.state == "armed"):
            return hint_message({"part": "cameras", "what": "lighting", "where": self._light}, turned)
        if not recording:
            return {"text": READY_TEXT, "what": "ready"} if self.state == "armed" else None
        if self._stopping is not None:
            return {"text": DONE_TEXT, "what": "done"} if self._stopping == "done" else None
        if self.stage == "light":
            return {"text": LIGHT_TEXT, "what": "light"}
        if self.stage == "still":
            return hint_message({"part": "imu", "what": "still"}, turned)
        return hint_message(self._hint or {"part": "cameras", "what": "more"}, turned)

    def _message(self, frame: Any, d: Any, view: S.SweepView | None, recording: bool) -> dict:
        w, h = (int(x) for x in frame.image_size)
        n_l, n_r = len(d.ids_l), 0 if d.ids_r is None else len(d.ids_r)
        live = self._live if recording else None
        s = live.summary if live is not None else None
        m: dict = {"stage": self.stage if recording else None, "seconds": round(self.seconds if recording else 0.0, 1),
                   "min_s": self._min_s(), "max_s": MAX_S, "hint": self._hint_now(recording),
                   "board": {"left": int(n_l), "right": int(n_r), "seen": min(n_l, n_r) >= S.MIN_CORNERS},
                   "distance_mm": _r(d.distance_mm, 0), "tilt_deg": _r(d.tilt_deg, 0),
                   "speed_px_s": _r(view.speed_px_s, 0) if view is not None else None, "too_fast": bool(s and s["too_fast"]),
                   "lasers_on": bool(self.lamps.on), "outline": None}
        if d.outline is not None and np.isfinite(d.outline).all():
            m["outline"] = np.round(np.asarray(d.outline, np.float64), 1).tolist()
        if s is not None and live is not None:
            cov = s["coverage"]
            gone = {(x["where"], x["distance"]) for x in live.laser_missing}
            ninths = {side: [round(cov["ninths"][side][f"{c},{r}"], 2) for r in range(3) for c in range(3)] for side in ("left", "right")}
            m.update(to_go=len(s["missing"]) - s["urgent"], pictures=s["good"], map={**ninths, "want": S.stereo_mod.GOOD_COVERAGE},
                     tilts={k: {"have": cov["tilt"][k], "want": S.MIN_TILTED} for k in S.TILTS},
                     distances={k: {"have": cov["distance"][k], "want": S.MIN_AT_DISTANCE} for k in S.DISTANCES},
                     lasers=[{"name": n, "label": guide.line_label(n), **{e: not {(n, e), (n, None)} & gone for e in ("near", "far")}}
                             for n in self.lines] if "lasers" in self.parts else [],
                     turning={"have": round(s["turning_s"], 1), "want": TURN_S} if s["turning_wanted"] else None)
        return {"type": "calib", "t": round(time.time(), 3), "kind": KIND, "state": self.state, "image_size": [w, h],
                "fps": round(self.rate.value(), 2), "frame_t": round(float(frame.t_host), 4), "sweep": m}

    def _encode_preview(self, pair: tuple) -> None:
        import cv2

        self._preview_seq += 1
        for name, img in zip(("calib_left", "calib_right"), pair):
            h, w = img.shape[:2]
            if w > PREVIEW_W:
                img = cv2.resize(img, (PREVIEW_W, max(1, int(round(h * PREVIEW_W / w)))), interpolation=cv2.INTER_AREA)
            ph, pw = img.shape[:2]
            self.hub.publish_binary(f"preview:{name}", preview_message(name, encode_jpeg(img), pw, ph, self._preview_seq))

    # ------------------------------------------------------------------ solving
    def begin_solve(self) -> None:
        """Work it out pressed (after a cancelled or failed solve, or a recording that stopped on a fault)."""
        with self._lock:
            if self.state == "recording":
                raise ApiError(409, "It is still recording.", "Press Stop first.")
            if self.state not in ("armed", "result") or not self._unsolved or not (self.scans or self.unread):
                raise ApiError(409, "There is nothing to work out now.", "Press Record first.")
            self.state, self.say, self.note = "solving", None, None

    def back(self, say: str | None, result: dict | None = None) -> None:
        """The solve is over without a result to save: Record can be pressed again."""
        with self._lock:
            if self.state == "solving":
                self.screen_only = True
                self.settle(say, result)


# --------------------------------------------------------------------------- the manager's part
def start(mgr: Any, target: str, calib: Any, source: str) -> SweepSession:
    """Start the step (under ``Studio._lock``; the manager has checked what every kind needs): attached, every laser off,
    nothing recorded yet."""
    from ohs import __version__
    from ohs.app.live import recorder_budget

    st = mgr.st
    dev, cfg = st.devices, st.cfg
    lines = tuple(mgr.lines())
    levels = (*(float(x) for x in mgr._levels("lasers")[:2]), 0.0)
    if source != "sim" and dev.has_pico and not (levels[0] > 0 or levels[1] > 0):
        raise ApiError(409, "The lasers' level for calibrating is 0 %, so no laser can be lit.",
                       "Raise the lasers' level in Settings, then start the step again.")
    too_old = dev.wiring_too_old() if source != "sim" else None
    if too_old:
        from ohs.server.devices import _too_old_words

        raise ApiError(409, *_too_old_words(too_old))
    st.end_aim()  # the trigger's aim light off first
    if source == "sim":
        dev.set_sim_scene("calib_sweep")
    s = None
    try:
        cam = dev.sim_camera() if source == "sim" else None
        send: Callable[[bool], None] | None = None
        if cam is not None and set(lines) <= set(getattr(cam, "laser_names", ())):
            def send(on: bool) -> None:
                cam.light(lines if on else ())
        elif source != "sim" and dev.has_pico:
            def send(on: bool) -> None:
                if not dev.emitters_to(levels if on else (0.0, 0.0, 0.0), quiet=True, tell=False):
                    raise BoardError("the control board did not take the new levels")
        parts = (["cameras"] + (["lasers"] if send is not None else [])
                 + (["imu"] if source == "sim" or (dev.has_pico and dev.imu_available()) else []))
        spec = st.setup.calib_spec(target)
        turned = bool(getattr(cfg.camera, "upside_down", False))
        meta = {"purpose": "calib_sweep", "ohs_version": __version__, "app": "OpenHandScan Studio", "target": target,
                "board": {k: getattr(spec, k) for k in ("squares_x", "squares_y", "square_mm", "marker_mm", "dictionary")},
                "board_scale": st.setup.board_scale(target), "paper": str(cfg.board.paper).lower(),
                "camera": jsonable(dev.camera_info()), "pico": dev.pico_hello() or None,
                "emitters": list(levels) if send is not None and source != "sim" else None, "upside_down": turned,
                "sweep": {"parts": parts, "phase_s": PHASE_S, "record_hz": RECORD_HZ}}
        if send is not None:
            meta["lasers"] = list(lines)
        exposure = mgr._calib_exposure("lasers", source) if send is not None else None
        s = SweepSession(
            target=target, spec=spec, calib=calib, paper=str(cfg.board.paper).lower(), lines=lines, parts=parts, hub=st.hub,
            rec_base=(st.sim_dir if target == "sim" else cfg.paths.scans_path) / "calibration", source_name=dev.source_name(),
            meta=meta, lamps=Lamps(send, by_clock=source != "sim", stops=dev.firmware_stops), notify=st.notify, on_stop=lambda x, why: stop(mgr, x, why),
            on_fail=lambda x: failed(mgr, x), set_exposure=dev.set_camera_exposure if exposure is not None else None,
            exposure=exposure, budget=recorder_budget(cfg), truth=getattr(cam, "true_calibration", None),
            restart=getattr(cam, "restart", None), on_hint=getattr(cam, "sweep_hint", None),
            emitters=("Lasers off: room light only" if send is None else "Simulated line lasers, on and off in turn while recording"
                      if source == "sim" else "Line lasers on and off in turn while recording: Class 3R, never look into the beams"))
        s.turned = lambda: bool(getattr(cfg.camera, "upside_down", False))
        if source != "sim":
            s.board = lambda: bool(dev.has_pico)
        if not turned and "imu" in parts:
            from ohs.server.upright import UprightVote

            s.upright = UprightVote(R_ci=getattr(getattr(calib, "imu", None), "R_ci", None), per_view=True)
            s.on_upright = lambda vote: st.offer_upside_down("calibration", vote)
        if send is not None:
            s.switch_off()  # nothing is lit before Record
        s.start()
        dev.attach(s)
        mgr._exposure_on(s)
    except BaseException:
        dev.detach()
        if s is not None:
            safe_call("stopping the failed calibration", s.stop)
        safe_call("switching the lasers off", dev.emitters_off)
        if s is not None and s.exposure_controlled:
            dev.restore_exposure()
        if source == "sim":
            safe_call("switching the simulator back", lambda: dev.set_sim_scene("demo"))
        raise
    st.notify("info", f"{TITLE} started ({s.emitters})")
    if source != "sim" and not dev.has_pico:
        st.notify("warn", NO_BOARD_TEXT)
    return s


def _session(mgr: Any) -> SweepSession:
    s = mgr.session
    if s is None or not s.active or s.kind != KIND:
        raise ApiError(409, "The record-and-move calibration is not running.", "Start it in Setup first.")
    return s


def record(mgr: Any) -> dict:
    """Record, or Record again (it adds to what is there, unless the last result asked for a whole new one)."""
    with mgr.st._lock:
        s = _session(mgr)
        if s._starting:
            raise ApiError(409, "The recording is starting already.", "Wait a moment.")
        s._starting = True
    try:
        ready = s.prepare()
        with mgr.st._lock:
            s.begin(*ready)  # refuses when the step ended meanwhile
    finally:
        s._starting = False
    mgr.publish()
    return s.to_dict()


def stop(mgr: Any, s: SweepSession | None = None, why: str = "user") -> dict:
    """The recording is over (Stop pressed, or it stopped itself): lasers off, and on to working it out when there is enough."""
    st = mgr.st
    now = mgr.session if s is None else None
    if now is not None and now.kind == KIND:
        now.stop_pressed()
    with st._lock:
        if s is None:
            s = _session(mgr)
            if s.state != "recording":
                raise ApiError(409, "Nothing is being recorded.", "Press Record first.")
        elif mgr.session is not s or not s.active:
            return s.to_dict()
        with s._emit_lock:
            try:
                if not s.leave_recording(why):
                    return s.to_dict()
            except BaseException:  # the state has moved on: the person can record again
                s.switch_off()
                mgr.publish()
                raise
            s.switch_off()
            mgr._exposure_back(s)
        state = s.state
        if state == "solving":
            _submit(mgr, s)
        elif state == "armed":  # a result is shown at the camera's own exposure
            mgr._exposure_on(s)
    if why in STOP_WORDS:
        level, what, _ = STOP_WORDS[why]
        st.notify(level, what if state == "solving" else str(s.say))
    elif state != "solving":
        st.notify("info", str(s.say))
    if "lasers" in s.parts and not s.off_confirmed:
        st.notify("warn", NOT_OFF_TEXT)
    mgr.publish()
    safe_call("publishing the device", st.publish_device)
    return s.to_dict()


def failed(mgr: Any, s: SweepSession) -> None:
    """Something in the step fails again and again: it ends (a thread of its own; every laser is off already)."""
    st = mgr.st
    with st._lock:
        if mgr.session is not s or not s.active:
            return
        mgr._end(s)
    st.notify("error", s.ending_text(FAILED_WORDS, (KEPT_WORDS if s.kept else "") + FAILED_AFTER_WORDS))
    safe_call("publishing the calibration", mgr.publish)
    safe_call("publishing the device", st.publish_device)


def solve(mgr: Any) -> Any:
    """Work the kept recordings out again."""
    with mgr.st._lock:
        s = _session(mgr)
        if mgr._job is not None and mgr._job.active:
            raise ApiError(409, "The calibration is already being worked out.", "Wait for it to finish.")
        s.begin_solve()
        with s._emit_lock:
            s.switch_off()
            mgr._exposure_back(s)
        job = _submit(mgr, s)
    mgr.publish()
    return job


_PROGRESS = {"cameras": (0.55, 0.80, "Working out the cameras…"), "lasers": (0.80, 0.92, "Working out the lasers…"),
             "imu": (0.92, 0.95, "Working out the motion sensor…")}


def _submit(mgr: Any, s: SweepSession) -> Any:
    from ohs.server.jobs import failure_notice

    st = mgr.st

    def done(job: Any) -> None:
        if job.state == "cancelled":
            s.back(CANCELLED_SOLVE_TEXT)
        elif job.state == "failed":
            s.back(FAILED_SOLVE_TEXT)  # nothing when the job has said why itself
        if s.active and s.state == "armed":
            safe_call("setting the camera exposure", lambda: mgr._exposure_on(s))
        if job.state == "done" and s.result:
            st.notify("info" if s.result["ok"] else "warn", f"{s.result['headline']}: {s.result['verdict']}")
        elif job.state == "failed" and s.active:
            st.notify("warn", failure_notice(job, "The calibration failed."))
        mgr.publish()

    job = st.jobs.submit("calibrate", lambda ctx: _run_solve(mgr, s, ctx), message="Queued for calibration",
                         meta={"calib_kind": KIND, "calib_session": s.id}, on_done=done)
    with s._lock:
        s.job_id = job.id
    mgr._job = job
    return job


def _look_through(s: SweepSession, ctx: Any) -> str | None:
    """The recordings not looked through yet, one after the other, added to ``s.scans``; a note when one could not be read."""
    from ohs.server.jobs import JobCancelled

    with s._lock:
        unread = list(s.unread)
    while s._closer is not None and s._closer.is_alive():  # its close is bounded (Recorder.close)
        ctx.check()
        s._closer.join(0.2)
    note = None
    for k, (rec, path) in enumerate(unread):
        end = rec.close(stopped="stop", **s._end_meta())
        if end.get("error"):
            log.warning("the sweep's recording %s: %s", path, end["error"])
        lo, hi = 0.03 + 0.5 * k / len(unread), 0.03 + 0.5 * (k + 1) / len(unread)

        def looking(_stage: str, x: float, lo: float = lo, hi: float = hi) -> None:
            ctx.check()
            ctx.progress(lo + (hi - lo) * x, f"Looking through the recording: {100 * x:.0f} %")

        scan = None
        try:
            scan = S.scan_recording(path, s.spec, rec=len(s.scans), progress=looking)
        except JobCancelled:
            raise
        except Exception:
            log.exception("the sweep's recording %s cannot be read", path)
            note = UNREADABLE_TEXT
        with s._lock:
            s.unread = [x for x in s.unread if x[1] != path]
            if scan is not None:
                s.scans.append(scan)
    if not s.scans:
        with s._lock:
            s._unsolved = False
        s.back(UNREADABLE_TEXT)
        raise ApiError(409, UNREADABLE_TEXT)
    return note


def _run_solve(mgr: Any, s: SweepSession, ctx: Any) -> dict:
    """The job: the recorder closed, the new recordings looked through (once), all of them solved, the result made."""
    from ohs.app import capture

    ctx.progress(0.01, "Writing the recording to the disk…", force=True)
    note = _look_through(s, ctx) or s.note
    existing = mgr.st.setup.load_calibration(s.target)

    def progress(stage: str, x: float) -> None:
        ctx.check()
        lo, hi, text = _PROGRESS[stage]
        ctx.progress(lo + (hi - lo) * x, text)

    def go() -> Any:
        return S.solve_sweep(s.scans, s.spec, in_use=existing, parts=s.parts, names=s.lines, paper=s.paper, progress=progress)

    def newest_alone(e: Exception, why: str) -> str:
        log.warning("the sweep's recordings do not go together: %s", e)
        with s._lock:
            s.scans, s._asked, s._next = s.scans[-1:], [], {"anew": False, "redo": []}
        return why

    ctx.progress(_PROGRESS["cameras"][0], _PROGRESS["cameras"][2], force=True)
    try:
        S.check_same_setup(s.scans)
    except ValueError as e:  # its only error: another board, camera, picture size, paper or laser set
        note = newest_alone(e, OTHER_NOTE)
    try:
        res = go()
    except S.CamerasMoved as e:
        note = newest_alone(e, MOVED_NOTE)
        if s.scans[0].duration_s < MIN_S:
            with s._lock:
                s.scans, s._unsolved = [], False  # a whole new one, as it says
            s.back(MOVED_SHORT_TEXT, calib_results.failed_result(KIND, MOVED_SHORT_TEXT))
            raise ApiError(422, MOVED_SHORT_TEXT) from e
        res = go()
    ctx.progress(0.95, "Checking the result…", force=True)
    carry = carry_over(s, res, existing, ctx) if res.calibration is not None and existing is not None else None
    out = sweep_result(res, s.parts, turned=bool(s.turned()), truth=s.truth, note=note, carry=carry, lines=s.lines,
                       before=s._failed_before)
    full = jsonable({**res.report, "missing": res.missing,
                     "studio": {"kind": KIND, "session": s.id, "target": s.target, "grade": out["grade"], "parts": out["parts"],
                                "recordings": [x.path for x in s.scans]}})
    mgr.last_report = full
    safe_call("writing the report", lambda: capture.write_report(full, Path(s.scans[-1].path) / "calib_report_sweep.json"))
    s.finish(out, res.report, res.calibration, carry, res.missing)
    return {"kind": KIND, "session": s.id, "result": out, "message": out["headline"]}
