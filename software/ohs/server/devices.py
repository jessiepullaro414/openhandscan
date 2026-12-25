"""Scanner sources for the app: the camera (+ Pico), the replay of a recording, the simulator demo.

:class:`DeviceManager` owns one connection at a time:

* ``camera``: :class:`~ohs.devices.camera.StereoCamera` (``cfg.camera``) plus the
  :class:`~ohs.devices.pico.Pico` if one answers. Without a Pico it still connects, with a
  warning (no emitters, IMU or trigger). The calibration is ``cfg.paths.calibration``.
* ``replay``: ``ReplayCamera(path, realtime=True, loop=loop)``; its IMU samples and events come
  from the recording (``ReplayCamera.reader``) and are fed in step with the frames. With
  ``loop``, every pass repeats the IMU and events of one recording period shifted by the period,
  exactly like the frames (ReplayCamera's ``k * duration`` shift). The calibration is the
  recording's ``calibration.json``, else the configured one. A replay never uses the Pico.
* ``sim``: the simulator demo (:mod:`ohs.server.demo`) replayed in a loop, with its true
  calibration. The first time, a ``generate_demo`` job renders it (about a minute): ``connect``
  returns that job, ``busy`` says so, and the device connects by itself when the job is done.

**Simulator scenes** (M2): :meth:`DeviceManager.set_sim_scene` swaps the sim connection between
the scan demo (``"demo"``) and a live virtual scanner looking at the printed ChArUco page
(``"calib_stereo"`` / ``"calib_lasers"`` / ``"calib_imu"`` / ``"calib_check"``:
``sim_camera_factory(script, cfg)``, by default :func:`sim_board_camera`: a
:class:`ohs.sim.board_camera.SimBoardCamera` with the configured board, paper and line lasers; the
simulator knows the two standard lasers and the 4-laser build, and any other ``[lasers] lines``
gets the two standard ones). Its ``feed`` (IMU) replaces the replay feed. A calibration scene
carries the simulator's *sandbox* calibration (``sim_calib_path``), never the demo's truth.
A swap is not a new connection: no "Connected" message, no launch check.

Threads per connection (daemon threads, joined on disconnect):

* ``ohs-capture`` reads every frame (``read()`` never returns the same frame twice), feeds the
  replay IMU/events up to the frame time, and routes the frame: to the attached sink
  (:class:`~ohs.server.session.ScanSession` or
  :class:`~ohs.server.calibration.CalibrationSession`) while one is attached, else to the idle
  preview. Frame *taps* (:meth:`DeviceManager.add_tap`, the self-test on a stream) see every
  frame and IMU sample as well.
* ``ohs-pico`` drains the Pico's IMU and event queues every 5 ms. Trigger: a press shorter
  than 1 s is a "short" press, longer a "long" press (``on_trigger``). ``temperature`` events
  (the IMU chip, about 1 Hz while the IMU streams; replays carry their recorded ones) set
  ``DeviceState.imu_temp_c``; the state is published again when it moves 0.5 degC.
* ``ohs-preview`` (idle only): rectify + depth + laser lines at ~10 Hz for the previews and the
  distance gauge, only while a client is connected, with the connection's current calibration
  (:meth:`DeviceManager.reload_calibration` after a save). It also collects the **launch check**
  frames, whether or not a client wants previews.
* ``ohs-launch-check`` (once per connection with a calibration): after each connect, 3 idle
  frames about 0.3 s apart go through ``drift_check`` (:func:`ohs.calib.drift.drift_check`:
  rectified row error of matched left/right features). ``DeviceState.launch_check`` shows the
  result; only ``"drift"`` warns (a ``warn`` log and a ``warnings`` entry). ``on_launch_check``
  tells the owner (setup state).

Failures (camera gone, end of a non-looping replay, Pico lost) switch the emitters off at once in
the device thread, then are reported through ``on_lost(kind, message)`` for the owner to stop a
scan and call :meth:`DeviceManager.handle_lost` (never from the device thread itself).

**Emitters off** on disconnect, on every failure and on shutdown (``Pico.close`` also switches
them off, and the firmware does after 1.5 s without a host line).
"""
from __future__ import annotations

import collections
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ohs.server.demo import DEFAULT_DEMO, DemoParams, demo_path, demo_ready, generate_demo
from ohs.server.imaging import PreviewPublisher, ViewTools
from ohs.server.near import LiveDistance, scan_near_end_mm
from ohs.server.jobs import failure_notice
from ohs.server.protocol import ApiError, now_iso
from ohs.server.util import RateMeter, join_thread, safe_call

__all__ = ["DeviceManager", "ReplayFeed", "SOURCES", "SIM_SCENES", "sim_board_camera", "sim_lasers"]

log = logging.getLogger(__name__)

#: the device's warnings that a reloaded calibration replaces (DeviceManager.reload_calibration)
_NO_CALIB = "The scanner is not calibrated yet. Calibrate it in Setup before you scan."
_NO_IMU_CALIB = ("The motion sensor (IMU) is not calibrated, so scanning holds on less surely on fast sweeps and "
                 "plain surfaces. Calibrate it in Setup.")
_LASERS_NOT_ON = "The lasers and dots could not be switched on. Check the USB cable of the control board."


def _too_old_words(version: str) -> tuple[str, str]:
    """(what happened, what to do) when the board's firmware cannot follow the wiring in the settings."""
    return (f"The control board's firmware ({version}) is too old for the laser wiring chosen in the settings, so "
            "no laser was switched on.",
            "Update the firmware to 1.2.0 or later (firmware/main.py), or set every laser back to the wire its name "
            "gives under Settings › Line lasers › Wiring.")


def _wiring_refusal(e: BaseException) -> tuple[str, str] | None:
    """:func:`_too_old_words` for a :class:`ohs.devices.pico.WiringFirmwareError`, else None."""
    from ohs.devices.pico import WiringFirmwareError  # noqa: PLC0415 - the board client is imported when used

    return _too_old_words(e.version) if isinstance(e, WiringFirmwareError) else None


def _not_on_words(e: BaseException) -> str:
    """The notice when the lasers and dots could not be switched on: the real reason when it is known."""
    why = _wiring_refusal(e)
    return _LASERS_NOT_ON if why is None else f"{why[0]} {why[1]}"


def _lower(busy: Any) -> str:
    """What the device is doing (``busy``: "Connecting to the camera..."), for the middle of a sentence."""
    s = str(busy or "busy").strip().rstrip(".…")
    return s[:1].lower() + s[1:]

SOURCES = ("camera", "replay", "sim")
SIM_SCENES = ("demo", "calib_stereo", "calib_lasers", "calib_imu", "calib_check", "calib_sweep")
IMU_HISTORY_S = 1.0
REPLAY_LOOKAHEAD_S = 0.05
LONG_PRESS_S = 1.0
IDLE_VIEW_HZ = 10.0
IDLE_VIEW_BUSY_HZ = 2.0  # while a scan is being processed: leave the CPU to the processing job
LAUNCH_FRAMES = 3  # idle frames for the launch check ...
LAUNCH_SPACING_S = 0.3  # ... this far apart (frame clock)
TEMP_PUBLISH_STEP_C = 0.5  # publish the device state again when the IMU temperature moves this much
TEMP_STALE_S = 10.0  # no temperature for this long (IMU stopped): DeviceState.imu_temp_c is null
TEMP_LOG_N = 900  # temperatures kept per connection for the warm-up notice: 15 minutes at the board's 1 Hz
WARM_STATE_MAX_AGE_S = 120.0  # the warm-up's kept state counts for the hysteresis only while younger than this
_LEVEL_NAMES = ("vertical", "horizontal", "dots")


def sim_lasers(cfg: Any) -> int:
    """The simulator's laser count for the configured lasers (``[lasers] lines``): 4 for the
    4-laser build (``vertical``, ``horizontal``, ``vertical_2``, ``horizontal_2`` in any order),
    else 2 (the simulator knows no other laser set; a warning says so)."""
    from ohs.sim.nominal import LASER_SETS

    lines = list(getattr(getattr(cfg, "lasers", None), "lines", None) or LASER_SETS[2])
    for n, names in LASER_SETS.items():
        if sorted(lines) == sorted(names):
            return int(n)
    log.warning("the simulator has no lasers %s: it shows the two standard ones", lines)
    return 2


def sim_board_camera(script: str, cfg: Any, **kw: Any) -> Any:
    """The simulator's virtual calibration scanner (:class:`ohs.sim.board_camera.SimBoardCamera`)
    for ``script``, with the configured board, paper and line lasers (:func:`sim_lasers`); ``kw``
    goes to the camera (tests: ``realtime=False``, shorter dwells)."""
    from ohs.sim.board_camera import DWELL_S, SimBoardCamera

    lasers = getattr(cfg, "lasers", None)
    if script == "lasers" and lasers is not None and lasers.separate():
        # one laser at a time: a capture takes a frame per laser after the steady view, so each
        # board pose is held a second longer (and the virtual operator holds the board still while
        # the lasers take turns: SimBoardCamera's lit_hold_s)
        kw.setdefault("dwell_s", DWELL_S + 1.0)
    if script == "sweep":  # recorded while moving: the engine looks at 15 pictures a second
        kw.setdefault("fps", 15.0)
    return SimBoardCamera(script, spec=cfg.board.spec(), paper=cfg.board.paper, lasers=sim_lasers(cfg), **kw)


# --------------------------------------------------------------------------- replay IMU/events
class ReplayFeed:
    """IMU samples and events of a replayed recording, in step with ReplayCamera's frames.

    With ``loop``, pass ``k`` repeats the samples of ``[t_first, t_first + span)`` shifted by
    ``k * span`` (``span`` = last - first frame time + one frame period, as in ReplayCamera), so the
    passes tile the timeline without overlaps.
    """

    def __init__(self, reader: Any, loop: bool) -> None:
        times = reader.times()
        steps = np.diff(times)
        med = float(np.median(steps)) if len(steps) else 0.0
        period = med if med > 0 else 1.0 / 30.0
        self.loop = bool(loop)
        self.t_first = float(times[0])
        self.span = float(times[-1] - times[0]) + period
        a = reader.imu_arrays()
        order = np.argsort(a["t_host"], kind="stable")
        t = a["t_host"][order]
        keep = (t >= self.t_first) & (t < self.t_first + self.span) if self.loop else np.ones(len(t), bool)
        self.imu_t = t[keep]
        self.imu_dev = a["t_device"][order][keep]
        self.gyro = a["gyro"][order][keep]
        self.accel = a["accel"][order][keep]
        ev = sorted(reader.events(), key=lambda e: e.t_host)
        if self.loop:
            ev = [e for e in ev if self.t_first <= e.t_host < self.t_first + self.span]
        self.events = ev
        self._n_imu = 0
        self._n_ev = 0

    @property
    def has_imu(self) -> bool:
        return len(self.imu_t) > 0

    def _shift(self, n: int, size: int) -> tuple[int, float]:
        k, i = divmod(n, size)
        return i, k * self.span

    def take(self, until: float) -> tuple[list, list]:
        """IMU samples and events with (shifted) ``t_host <= until`` not returned before."""
        from ohs.types import Event, ImuSample

        samples: list = []
        n_imu = len(self.imu_t)
        while n_imu and (self.loop or self._n_imu < n_imu):
            i, dt = self._shift(self._n_imu, n_imu)
            t = float(self.imu_t[i]) + dt
            if t > until:
                break
            samples.append(ImuSample(t, float(self.imu_dev[i]) + dt, self.gyro[i].copy(), self.accel[i].copy()))
            self._n_imu += 1
            if len(samples) > 100000:  # pragma: no cover - a huge jump in time
                break
        events: list = []
        n_ev = len(self.events)
        while n_ev and (self.loop or self._n_ev < n_ev):
            i, dt = self._shift(self._n_ev, n_ev)
            e = self.events[i]
            if e.t_host + dt > until:
                break
            events.append(Event(float(e.t_host) + dt, e.kind, e.value))
            self._n_ev += 1
        return samples, events


# --------------------------------------------------------------------------- one connection
@dataclass
class _Connection:
    id: int
    source: str
    camera: Any
    calib: Any = None
    calib_path: str | None = None
    pico: Any = None
    pico_hello: dict | None = None
    pico_error: str | None = None
    imu_live: bool = False
    replay_path: Path | None = None
    loop: bool = False
    feed: ReplayFeed | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    threads: dict = field(default_factory=dict)
    cam_rate: RateMeter = field(default_factory=RateMeter)
    n_frames: int = 0
    frame_size: tuple[int, int] | None = None
    last_frame_t: float | None = None
    idle_stats: dict = field(default_factory=dict)
    scan_levels: tuple[float, float, float] | None = None
    preview_slot: Any = None
    warnings: list[str] = field(default_factory=list)
    sim_scene: str | None = None
    launch_check: dict | None = None
    launch_pending: bool = False
    launch_frames: list = field(default_factory=list)
    temp_c: float | None = None  # the IMU chip's latest temperature (degC) ...
    temp_t: float = 0.0  # ... at this time.monotonic()
    temp_event: Any = None  # ... and its event (handed to a new scan, like the IMU history)
    temp_shown: float | None = None  # the temperature last published
    # the temperatures of the last minutes, (time.monotonic(), degC), for the warm-up notice (X4l, ohs.calib.warmup)
    temp_log: collections.deque = field(default_factory=lambda: collections.deque(maxlen=TEMP_LOG_N))
    temp_lock: threading.Lock = field(default_factory=threading.Lock)
    opened_t: float = field(default_factory=time.monotonic)  # when this connection was made
    warm_state: tuple | None = None  # the warm-up's last ("warming" / "settled", time.monotonic()): its hysteresis


#: said when the board is gone or took nothing: the app cannot know, and the board's own watchdog needs 1.5 s
STILL_LIT_TEXT = "If the lasers are still lit after 2 seconds, unplug the scanner."


def _firmware_stops(pico: Any) -> int:
    """How many times the control board switched its emitters off by itself (0 for a stand-in without the count)."""
    n = getattr(pico, "firmware_stops", 0)
    return n if isinstance(n, int) else 0


def _port_in_use(exc: BaseException) -> bool:
    """True when opening the control board's serial port itself failed because another program holds it open
    (pyserial's "could not open port ...: ... Access is denied" / "... Device or resource busy"). An error after
    the port opened (the board pulled out or reset during the HELLO) is not this, whatever its words."""
    text = str(exc).lower()
    if "could not open port" not in text:
        return False
    return any(w in text for w in ("access is denied", "permissionerror", "resource busy", "port is busy"))


def _calib_summary(calib: Any, path: str | None, source: str = "scanner") -> dict:
    """``CalibrationInfo``; ``source`` (U21): which calibration it is (:func:`_calib_source`)."""
    if calib is None:
        return {"loaded": False, "path": path, "image_size": None, "baseline_mm": None, "lasers": [], "imu": False,
                "source": source}
    st = calib.stereo
    return {"loaded": True, "path": path, "image_size": [int(st.image_size[0]), int(st.image_size[1])],
            "baseline_mm": round(float(st.baseline), 3), "lasers": sorted(calib.lasers or {}), "imu": calib.imu is not None,
            "source": source}


#: what a scan lacks without a part of the calibration (calkeep): said on the Scan page before Start and at the start
_NO_LASERS_WORDS = ("The lasers are not calibrated, so this scan gets no laser points: bare metal and plain surfaces "
                    "may come out with holes.")
_NO_IMU_WORDS = ("The motion sensor is not calibrated, so this scan follows the part less surely on fast moves and "
                 "plain surfaces.")


def calib_missing(calib: Any, configured: Any, imu_live: bool, source: str) -> list[dict]:
    """What the scan will lack: ``[{"part": "lasers" | "imu", "step": the Setup step, "text": plain words}]``,
    for a scanner or the simulator with a calibration (a replay keeps its recording's; no calibration at all is said
    elsewhere). Some lasers missing names them; the motion sensor only when the board's motion sensor sends."""
    if calib is None or source not in ("camera", "sim"):
        return []
    from ohs.server.calib_guide import line_label

    out: list[dict] = []
    have = set(calib.lasers or {})
    missing = [n for n in (tuple(configured or ()) or ("vertical", "horizontal")) if n not in have]
    if not have:
        out.append({"part": "lasers", "step": "lasers", "text": _NO_LASERS_WORDS})
    elif missing:
        many = len(missing) > 1
        names = " and the ".join(line_label(n) for n in missing)
        out.append({"part": "lasers", "step": "lasers",
                    "text": f"The {names} laser{'s are' if many else ' is'} not calibrated, so {'their lines give' if many else 'its line gives'} "
                            "no points in this scan."})
    if calib.imu is None and imu_live:
        out.append({"part": "imu", "step": "imu", "text": _NO_IMU_WORDS})
    return out


def _calib_source(c: Any) -> str:
    """Which calibration a connection uses (UX_PLAN U21): ``"demo"`` the simulator demo's own true calibration (its
    recording's), ``"simulator"`` the simulator's own, made in Setup (``<data_dir>/sim``), ``"recording"`` a replayed
    recording's own, ``"scanner"`` the scanner's calibration file (``paths.calibration``)."""
    if c.source == "sim":
        return "demo" if c.sim_scene == "demo" else "simulator"
    if c.replay_path is not None and c.calib_path and Path(c.calib_path).parent == Path(c.replay_path):
        return "recording"
    return "scanner"


class DeviceManager:
    """The scanner source of the app; see the module docstring. Thread-safe."""

    def __init__(self, cfg: Any, *, hub: Any, jobs: Any, demo_dir: str | Path,
                 notify: Callable[[str, str], None] | None = None,
                 on_change: Callable[[], None] | None = None,
                 on_lost: Callable[[str, str], None] | None = None,
                 on_trigger: Callable[[str], None] | None = None,
                 camera_factory: Callable[[Any], Any] | None = None,
                 pico_factory: Callable[[Any], Any] | None = None,
                 demo_params: DemoParams = DEFAULT_DEMO,
                 sim_camera_factory: Callable[[str, Any], Any] | None = None,
                 drift_check: Callable[..., dict] | None = None,
                 sim_calib_path: str | Path | None = None,
                 on_connected: Callable[[str], None] | None = None,
                 on_launch_check: Callable[[str, dict], None] | None = None) -> None:
        self.cfg = cfg
        self.hub = hub
        self.jobs = jobs
        # the offer "the cameras seem to be mounted upside down" (Studio.offer_upside_down), until switched on
        self.upside_down_hint: dict | None = None
        self.demo_dir = Path(demo_dir).expanduser()
        self.demo_params = demo_params
        self._notify = notify or (lambda level, msg: None)
        self._on_change = on_change or (lambda: None)
        self._on_lost = on_lost or (lambda kind, msg: None)
        self._on_trigger = on_trigger or (lambda kind: None)
        self._on_connected = on_connected or (lambda source: None)
        self._on_launch_check = on_launch_check or (lambda source, result: None)
        self.camera_factory = camera_factory or self._default_camera
        self.pico_factory = pico_factory or self._default_pico
        self.sim_camera_factory = sim_camera_factory or self._default_sim_camera
        self.drift_check = drift_check
        self.sim_calib_path = Path(sim_calib_path) if sim_calib_path is not None else None
        self._lock = threading.RLock()  # short critical sections (state, sink)
        self._exposure_left: Any = None  # the connection whose camera a calibration step left off its exposure
        self._op_lock = threading.Lock()  # serialises connect / disconnect (long)
        self._imu_lock = threading.Lock()
        self._recent_imu: collections.deque = collections.deque(maxlen=8192)
        self._conn: _Connection | None = None
        self._sink: Any = None
        self._taps: tuple = ()  # copy-on-write (read without a lock by the device threads)
        self._ids = 0
        self.busy: str | None = None
        self.demo_job: Any = None
        self.last_error: str | None = None
        self._t_down: float | None = None
        self.pressed_at: float | None = None  # when the trigger went down last (time.monotonic)
        self._closed = False

    # ------------------------------------------------------------------ factories
    @staticmethod
    def _default_camera(cfg: Any) -> Any:
        from ohs.devices.camera import StereoCamera

        return StereoCamera(cfg.camera)

    @staticmethod
    def _default_pico(cfg: Any) -> Any:
        from ohs.devices.pico import Pico

        from ohs.app.live import with_laser_scales

        return with_laser_scales(Pico(cfg.pico), cfg)  # each laser's brightness ([lasers])

    @staticmethod
    def _default_sim_camera(script: str, cfg: Any) -> Any:
        return sim_board_camera(script, cfg)

    # ------------------------------------------------------------------ queries
    @property
    def connected(self) -> bool:
        return self._conn is not None

    @property
    def source(self) -> str:
        c = self._conn
        return "none" if c is None else c.source

    @property
    def replay_path(self) -> Path | None:
        """The recording folder the device reads (a replayed recording, the simulator's demo recording), or None."""
        c = self._conn
        return None if c is None else c.replay_path

    @property
    def calib(self) -> Any:
        c = self._conn
        return None if c is None else c.calib

    @property
    def calib_path(self) -> str | None:
        c = self._conn
        return None if c is None else c.calib_path

    @property
    def has_pico(self) -> bool:
        c = self._conn
        return c is not None and c.pico is not None and bool(getattr(c.pico, "connected", False))

    @property
    def frame_size(self) -> tuple[int, int] | None:
        c = self._conn
        return None if c is None else c.frame_size

    @property
    def last_frame_t(self) -> float | None:
        c = self._conn
        return None if c is None else c.last_frame_t

    def imu_temp_c(self) -> float | None:
        """The IMU chip's latest temperature (degC), or None when there is none or it is stale
        (as ``DeviceState.imu_temp_c``, unrounded)."""
        c = self._conn
        if c is None or c.temp_c is None or time.monotonic() - c.temp_t >= TEMP_STALE_S:
            return None
        return float(c.temp_c)

    def warmup(self) -> dict | None:
        """Is the scanner still warming up? :func:`ohs.calib.warmup.assess` of this connection's temperatures of the
        last minutes (``"unknown"`` with too few, ``"just_connected"`` with too few soon after connecting), with its
        hysteresis kept per connection: the last "warming" / "settled" with its time, used only while younger than
        :data:`WARM_STATE_MAX_AGE_S`. None unless the connection is the camera with its control board (a replay, the
        simulator or a camera without the board never warns)."""
        from ohs.calib import warmup

        c = self._conn
        if c is None or c.source != "camera" or c.pico is None:
            return None
        with c.temp_lock:
            samples = list(c.temp_log)
        now = time.monotonic()
        kept = c.warm_state
        previous = kept[0] if isinstance(kept, tuple) and now - kept[1] <= WARM_STATE_MAX_AGE_S else None
        out = warmup.assess(samples, now=now, connected_s=now - c.opened_t, previous=previous)
        if out["state"] in ("warming", "settled"):
            c.warm_state = (out["state"], now)
        return out

    def imu_available(self) -> bool:
        c = self._conn
        if c is None:
            return False
        if c.feed is not None:
            return bool(c.feed.has_imu)
        return bool(c.imu_live)

    @property
    def sim_scene(self) -> str | None:
        c = self._conn
        return c.sim_scene if c is not None and c.source == "sim" else None

    def sim_camera(self) -> Any:
        """The virtual scanner of a simulator calibration scene (``true_calibration``, ``restart``), else None."""
        c = self._conn
        if c is None or c.source != "sim" or c.sim_scene in (None, "demo"):
            return None
        return c.camera

    def view_listener(self) -> Callable[[int | None, str], None] | None:
        """The connected camera's ``view_outcome`` when it is a virtual scanner whose operator holds
        each board pose until the calibration has taken its view (``SimBoardCamera`` with
        ``view_hold_s``: the tests' operator), else None (a real camera, the replay, the app's simulator)."""
        c = self._conn
        cam = c.camera if c is not None else None
        if cam is None or getattr(cam, "holds_views", False) is not True:
            return None
        return getattr(cam, "view_outcome", None)

    def camera_index(self) -> int | None:
        """OpenCV index of the connected camera (None unless the source is the camera)."""
        c = self._conn
        if c is None or c.source != "camera":
            return None
        info = safe_call("reading the camera info", lambda: dict(getattr(c.camera, "info", {}) or {})) or {}
        try:
            return int(info.get("index", self.cfg.camera.index))
        except (TypeError, ValueError):
            return int(self.cfg.camera.index)

    def set_camera_exposure(self, value: float | None) -> bool:
        """An exposure for a while on a real camera (backend units; None = automatic), the settings
        unchanged (``StereoCamera.apply_exposure``). False when not sent: no real camera (the replay
        and the simulator ignore it), a camera without it, or it failed (logged)."""
        c = self._conn
        fn = getattr(c.camera, "apply_exposure", None) if c is not None and c.source == "camera" else None
        if fn is None:
            return False
        self._exposure_left = c  # this connection's camera may now be off its configured exposure
        try:
            return fn(value) is not False
        except Exception as e:
            log.warning("the camera exposure could not be set to %s: %s", value, e)
            return False

    def restore_exposure(self) -> bool:
        """The real camera back to its configured exposure (``StereoCamera.restore_exposure``). False
        when it was not sent (the camera stuck in ``grab()``, or an error): then the next :meth:`attach`
        (a scan or a calibration step) tries again, and a new connection's open sends it anyway."""
        c = self._conn
        fn = getattr(c.camera, "restore_exposure", None) if c is not None and c.source == "camera" else None
        if fn is None:
            return True
        try:
            ok = fn() is not False
        except Exception:
            log.exception("putting the camera exposure back failed")
            ok = False
        if not ok:
            log.warning("the camera exposure was not put back; it is tried again at the next start")
            return False
        if getattr(self, "_exposure_left", None) is c:
            self._exposure_left = None
        return True

    def _retry_exposure(self) -> None:
        """A restore that failed is sent again (from :meth:`attach`); a new connection needs none."""
        c = getattr(self, "_exposure_left", None)
        if c is None:
            return
        if c is not self._conn:
            self._exposure_left = None
            return
        log.info("putting the camera exposure back, which failed before")
        self.restore_exposure()

    def camera_info(self) -> dict:
        c = self._conn
        if c is None:
            return {}
        return dict(safe_call("reading the camera info", lambda: dict(getattr(c.camera, "info", {}) or {})) or {})

    def pico_hello(self) -> dict:
        c = self._conn
        return dict(c.pico_hello or {}) if c is not None and c.pico is not None else {}

    def launch_check(self) -> dict | None:
        c = self._conn
        return None if c is None or c.launch_check is None else dict(c.launch_check)

    def source_name(self) -> str:
        """``source`` for the recording's meta.json ("camera", or the replayed recording's source)."""
        c = self._conn
        if c is None:
            return "camera"
        if c.source == "camera":
            return "camera"
        reader = getattr(c.camera, "reader", None)
        src = getattr(reader, "meta", {}).get("source") if reader is not None else None
        return str(src or c.source)

    def emitter_levels(self) -> dict | None:
        c = self._conn
        if c is None or c.pico is None:
            return None
        lv = tuple(getattr(c.pico, "emitters", (0, 0, 0)))
        return {n: float(v) for n, v in zip(_LEVEL_NAMES, lv)}

    def camera_fps(self) -> float:
        c = self._conn
        return 0.0 if c is None else round(c.cam_rate.value(), 2)

    def idle_stats(self) -> dict:
        c = self._conn
        return {} if c is None else dict(c.idle_stats)

    def sim_demo_ready(self) -> bool:
        """True when the simulator demo recording exists, so connecting the simulator is instant."""
        return bool(safe_call("checking the simulator demo", lambda: demo_ready(demo_path(self.demo_dir))))

    def state(self) -> dict:
        """``DeviceState`` (APP_API.md, with M2's ``launch_check`` and ``sim_scene``) plus ``error``,
        ``warnings``, ``imu_stream``, ``sim_demo_ready`` and ``imu_temp_c``."""
        c = self._conn
        if c is None:
            calib, path = self._config_calibration()
            return {"source": "none", "connected": False, "busy": self.busy, "camera": None, "pico": None,
                    "calibration": _calib_summary(calib, path), "replay": None, "error": self.last_error,
                    "warnings": [], "imu_stream": False, "launch_check": None, "sim_scene": None,
                    "sim_demo_ready": self.sim_demo_ready(), "imu_temp_c": None, **self._turn_fields()}
        info = dict(safe_call("reading the camera info", lambda: dict(getattr(c.camera, "info", {}) or {})) or {})
        info["measured_fps"] = round(c.cam_rate.value(), 2)
        info["frames"] = c.n_frames
        if c.frame_size is not None:
            info["frame_size"] = list(c.frame_size)
        pico = None
        if c.source == "camera":
            hello = c.pico_hello or {}
            pico = {"connected": self.has_pico,
                    "firmware": (f"{hello.get('firmware', '')} {hello.get('version', '')}".strip() or None) if hello else None,
                    "emitters": self.emitter_levels() or {n: 0.0 for n in _LEVEL_NAMES}}
            if c.pico_error:
                pico["error"] = c.pico_error
            if hello:
                pico["imu"] = hello.get("imu")
                pico["port"] = hello.get("port")
        warnings = list(c.warnings)
        if c.calib is not None and c.frame_size is not None:
            want = tuple(int(v) for v in c.calib.stereo.image_size)
            if tuple(c.frame_size) != want:
                warnings.append(f"The camera sends {c.frame_size[0]}×{c.frame_size[1]} pictures, but the scanner was "
                                f"calibrated at {want[0]}×{want[1]}. Calibrate the cameras again at this size (the "
                                "Cameras step in Setup).")
        replay = None
        if c.source == "replay" or (c.source == "sim" and c.replay_path is not None):
            replay = {"path": str(c.replay_path), "loop": bool(c.loop)}
        return {
            "source": c.source, "connected": True, "busy": self.busy,
            "camera": {"connected": True, "info": info}, "pico": pico,
            "calibration": {**_calib_summary(c.calib, c.calib_path, _calib_source(c)),
                            "missing": calib_missing(c.calib, getattr(getattr(self.cfg, "lasers", None), "lines", None),
                                                     self.imu_available(), c.source)},
            "replay": replay,
            "error": self.last_error, "warnings": warnings, "imu_stream": self.imu_available(),
            "launch_check": None if c.launch_check is None else dict(c.launch_check),
            "sim_scene": c.sim_scene if c.source == "sim" else None,
            "sim_demo_ready": self.sim_demo_ready(),
            "imu_temp_c": (round(c.temp_c, 1) if c.temp_c is not None and time.monotonic() - c.temp_t < TEMP_STALE_S
                           else None),
            **self._turn_fields(),
        }

    def _turn_fields(self) -> dict:
        """``upside_down`` (true only while ``[camera] upside_down`` is on) and ``upside_down_hint`` (only while it is
        offered): absent otherwise, so that the device state is as before for cameras the right way up."""
        out: dict[str, Any] = {}
        if getattr(self.cfg.camera, "upside_down", False):
            out["upside_down"] = True
        elif self.upside_down_hint is not None:
            out["upside_down_hint"] = dict(self.upside_down_hint)
        return out

    def _config_calibration(self) -> tuple[Any, str | None]:
        p = self.cfg.paths.calibration_path
        if not p.is_file():
            return None, str(p)
        try:
            from ohs.types import ScannerCalibration

            return ScannerCalibration.load(p), str(p)
        except Exception as e:  # reported as "not loaded"
            log.warning("cannot read the calibration %s: %s", p, e)
            return None, str(p)

    # ------------------------------------------------------------------ connect / disconnect
    def connect(self, source: str, recording: str | None = None, loop: bool | None = None) -> Any:
        """Connect ``source``; returns ``None``, or the ``generate_demo`` job for a first ``sim`` connect."""
        if self._closed:
            raise ApiError(503, "The app is shutting down.", "Start OpenHandScan Studio again.")
        if source not in SOURCES:
            raise ApiError(400, "The app does not know this kind of scanner.",
                           "Pick the camera, a recording to replay or the simulator.")
        if self.busy:
            raise ApiError(409, f"The scanner is busy: {_lower(self.busy)}.",
                           "Wait until it has finished (or cancel it in Jobs), then try again.")
        if self._sink is not None:
            raise ApiError(409, "The scanner is in use by a scan or a calibration.",
                           "Stop the scan, or finish or cancel the calibration, before changing the scanner.")
        if source == "replay" and not recording:
            raise ApiError(400, "No recording was chosen to replay.", "Pick a recording folder, then press Connect.")
        if source == "sim":
            path = demo_path(self.demo_dir)
            if not demo_ready(path):
                if self._conn is not None:
                    with self._op_lock:
                        self._disconnect_locked("switching to the simulator")
                return self._start_demo_job(path)
        with self._op_lock:
            if self._conn is not None:
                self._disconnect_locked("switching the source")
            if source == "camera":
                conn = self._open_camera()
            elif source == "replay":
                conn = self._open_replay(Path(str(recording)).expanduser(), bool(loop) if loop is not None else False, "replay")
            else:
                conn = self._open_demo()
            self._start(conn)
        self._on_change()
        return None

    def set_busy(self, text: str | None) -> None:
        """Mark the device busy (e.g. "Running the self-test…"; connect is refused meanwhile), or clear it."""
        with self._lock:
            if text is not None and self.busy:
                raise ApiError(409, f"The scanner is busy: {_lower(self.busy)}.", "Wait until it has finished.")
            self.busy = text
        self._on_change()

    # ------------------------------------------------------------------ simulator scenes
    def _open_demo(self) -> _Connection:
        conn = self._open_replay(demo_path(self.demo_dir), True, "sim")
        conn.sim_scene = "demo"
        return conn

    def _sim_sandbox(self) -> tuple[Any, str | None]:
        p = self.sim_calib_path
        if p is None:
            return None, None
        if not p.is_file():
            return None, str(p)
        try:
            from ohs.types import ScannerCalibration

            return ScannerCalibration.load(p), str(p)
        except Exception as e:  # reported as "not loaded"
            log.warning("cannot read the simulator's sandbox calibration %s: %s", p, e)
            return None, str(p)

    def _open_sim_board(self, scene: str) -> _Connection:
        script = scene.split("_", 1)[1]
        self.busy = "Preparing the virtual calibration board…"
        self._on_change()
        cam = None
        try:
            try:
                cam = self.sim_camera_factory(script, self.cfg)
                cam.open()
            except ImportError as e:
                log.warning("the simulator's calibration board is missing: %s", e)
                raise ApiError(503, "The simulator's calibration board is not part of this version of the app.",
                               "Update OpenHandScan Studio, or calibrate the real scanner.") from e
            except Exception as e:
                log.exception("the simulator's calibration board could not start")
                if cam is not None:
                    safe_call("closing the virtual camera", cam.close)
                raise ApiError(503, "The simulator's calibration board could not start.",
                               "Try again; if it fails again, please report it, saying which step it was.") from e
            calib, path = self._sim_sandbox()
            conn = _Connection(self._next_id(), "sim", cam, calib=calib, calib_path=path, loop=True)
            conn.feed = getattr(cam, "feed", None)
            conn.sim_scene = scene
            return conn
        finally:
            self.busy = None

    def set_sim_scene(self, scene: str) -> None:
        """Switch the simulator to ``scene`` (SIM_SCENES). The caller detaches any sink first."""
        if scene not in SIM_SCENES:
            log.warning("unknown simulator scene %r (known: %s)", scene, ", ".join(SIM_SCENES))
            raise ApiError(400, "The simulator has no such scene.", "Connect the simulator again.")
        with self._op_lock:
            conn = self._conn
            if conn is None or conn.source != "sim":
                raise ApiError(409, "The simulator is not connected.", "Connect the simulator first.")
            if conn.sim_scene == scene:
                return
            if self._sink is not None:
                raise ApiError(409, "The simulator is in use.", "Stop the scan or the calibration first.")
            self._disconnect_locked("switching the simulator scene", quiet=True)
            try:
                new = self._open_demo() if scene == "demo" else self._open_sim_board(scene)
            except BaseException:
                if scene != "demo":  # never leave the user without the simulator
                    try:
                        self._start(self._open_demo(), fresh=False)
                    except Exception:
                        log.exception("reconnecting the simulator demo failed")
                self._on_change()
                raise
            self._start(new, fresh=False)
        log.info("simulator scene: %s", scene)
        self._on_change()

    def _next_id(self) -> int:
        with self._lock:
            self._ids += 1
            return self._ids

    def _open_camera(self) -> _Connection:
        calib, path = self._config_calibration()
        self.busy = "Connecting to the camera..."
        self._on_change()
        try:
            cam = self.camera_factory(self.cfg)
            try:
                cam.open()
            except Exception as e:
                log.warning("the camera could not be opened: %s", e)
                safe_call("closing the camera", cam.close)
                raise ApiError(503, "The camera could not be opened.",
                               "Check the USB cable and close other programs that use a camera, then press Connect "
                               "again.") from e
            conn = _Connection(self._next_id(), "camera", cam, calib=calib, calib_path=path)
            if calib is None:
                log.info("no calibration at %s", path)
                conn.warnings.append(_NO_CALIB)
            pico = None
            try:
                pico = self.pico_factory(self.cfg)
                conn.pico_hello = dict(pico.open() or {})
                conn.pico = pico
            except Exception as e:
                log.warning("no Pico: %s", e)
                if pico is not None:
                    safe_call("closing the Pico", pico.close)
                if _port_in_use(e):
                    conn.pico_error = "The control board's port is in use by another program."
                    msg = ("The scanner's control board (Pico or ESP32) is plugged in, but another program (Thonny, a "
                           "serial monitor) is using its port. You can still scan, but the lasers, the motion sensor "
                           "and the trigger will not work. Close that program, then press Connect again.")
                else:
                    conn.pico_error = "The control board (Pico or ESP32) was not found."
                    msg = ("The scanner's control board (Pico or ESP32) was not found. You can still scan, but the "
                           "lasers, the motion sensor and the trigger will not work. Check its USB cable (one that "
                           "carries data) and its firmware, then press Connect again.")
                conn.warnings.append(msg)
                self._notify("warn", msg)
            if conn.pico is not None and str((conn.pico_hello or {}).get("imu", "NONE")).upper() != "NONE":
                try:
                    conn.pico.start_imu()
                    conn.imu_live = True
                except Exception as e:
                    log.warning("the Pico's IMU did not start: %s", e)
                    conn.warnings.append("The motion sensor on the control board did not start. Scanning works, but "
                                         "holds on less surely on fast sweeps and plain surfaces.")
            if calib is not None and conn.imu_live and calib.imu is None:
                conn.warnings.append(_NO_IMU_CALIB)
            return conn
        finally:
            self.busy = None

    def _open_replay(self, path: Path, loop: bool, source: str) -> _Connection:
        from ohs.devices.camera import ReplayCamera
        from ohs.types import ScannerCalibration

        if not (path / "frames.csv").is_file():
            raise ApiError(404, f"{path} is not a recording folder.",
                           "Pick a scan's recording folder (the one named recording inside the scan's folder).")
        cam = ReplayCamera(path, realtime=True, loop=loop)
        try:
            cam.open()
        except Exception as e:
            log.warning("the recording %s cannot be replayed: %s", path, e)
            raise ApiError(400, f"The recording in {path} cannot be replayed: its files cannot be read.",
                           "Pick another recording folder.") from e
        calib, cpath = None, None
        if (path / "calibration.json").is_file():
            cpath = str(path / "calibration.json")
            try:
                calib = ScannerCalibration.load(cpath)
            except Exception as e:
                log.warning("cannot read %s: %s", cpath, e)
        if calib is None and source == "replay":
            calib, cpath = self._config_calibration()
        conn = _Connection(self._next_id(), source, cam, calib=calib, calib_path=cpath, replay_path=path, loop=loop)
        conn.feed = ReplayFeed(cam.reader, loop)
        if calib is None:
            conn.warnings.append("This recording has no calibration, so the live preview cannot be shown while it "
                                 "plays.")
        elif not conn.feed.has_imu:
            conn.warnings.append("This recording has no motion sensor data. It replays, but it holds on less surely on fast "
                                 "sweeps and plain surfaces.")
        return conn

    def _start(self, conn: _Connection, fresh: bool = True) -> None:
        """Run a connection. ``fresh``: a new connection (message, launch check, ``on_connected``);
        False for a simulator scene swap."""
        from ohs.app.live import LatestSlot

        conn.preview_slot = LatestSlot()
        if fresh and conn.calib is not None:
            conn.launch_check = {"state": "running", "dv_px": None, "matches": 0, "message": None, "when": now_iso()}
            conn.launch_pending = True
        with self._lock:
            self._conn = conn
            self.last_error = None
        with self._imu_lock:
            self._recent_imu.clear()
        self._thread(conn, "ohs-capture", self._capture_loop)
        if conn.pico is not None:
            self._thread(conn, "ohs-pico", self._pico_loop)
        self._thread(conn, "ohs-preview", self._preview_loop)
        sim_what = "the simulator" if conn.sim_scene in (None, "demo") else f"the simulator ({conn.sim_scene})"
        what = {"camera": "camera", "replay": "a replayed recording", "sim": sim_what}[conn.source]
        for w in conn.warnings:
            log.warning("%s", w)
        log.info("device connected: %s (%s)", what, conn.replay_path or "")
        if fresh:
            self._notify("info", f"Connected: {what}.")
            safe_call("recording the connection", lambda: self._on_connected(conn.source))

    @staticmethod
    def _thread(conn: _Connection, name: str, fn: Callable[[_Connection], None]) -> None:
        th = threading.Thread(target=fn, args=(conn,), name=name, daemon=True)
        conn.threads[name] = th
        th.start()

    def disconnect(self, reason: str = "") -> None:
        """Disconnect (emitters off first). A running scan must be stopped by the caller first."""
        with self._op_lock:
            self._disconnect_locked(reason)
        self._on_change()

    def _disconnect_locked(self, reason: str, quiet: bool = False) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
            self._sink = None
        if conn is None:
            return
        self._emitters_off(conn)
        conn.stop.set()
        for name in ("ohs-capture", "ohs-pico", "ohs-preview", "ohs-launch-check"):
            join_thread(conn.threads.get(name), 5.0)
        if conn.pico is not None:
            safe_call("closing the Pico", conn.pico.close)
        safe_call("closing the camera", conn.camera.close)
        log.info("device disconnected (%s)", reason or "requested")
        if not quiet:
            self._notify("info", "Disconnected" + (f": {reason.rstrip('.')}." if reason else "."))

    def handle_lost(self, kind: str, message: str) -> None:
        """Act on a reported failure (called by the owner, not from a device thread)."""
        conn = self._conn
        if conn is None:
            return
        if kind == "pico":
            if conn.pico is not None:
                safe_call("closing the Pico", conn.pico.close)
            conn.pico = None
            conn.imu_live = False
            conn.pico_error = message
            conn.warnings.append(message)
            self._on_change()
            return
        self.last_error = message if kind != "eof" else None
        self.disconnect(message)
        if kind != "eof":
            self.last_error = message
            self._on_change()

    def shutdown(self) -> None:
        self._closed = True
        with self._op_lock:
            self._disconnect_locked("the app is closing")

    # ------------------------------------------------------------------ simulator demo
    def _start_demo_job(self, path: Path) -> Any:
        params = self.demo_params

        def run(ctx: Any) -> dict:
            generate_demo(path, params, progress=lambda f, m: ctx.progress(f, m), cancelled=lambda: ctx.cancelled)
            return {"path": str(path), "frames": params.n_frames, "image_size": list(params.image_size),
                    "message": "The simulator is ready"}

        def done(job: Any) -> None:
            self.busy = None
            self.demo_job = None
            if job.state == "done" and not self._closed and self._conn is None and self._sink is None:
                try:
                    self.connect("sim")
                except ApiError as e:
                    self._notify("error", f"The simulator is ready but could not be connected. {e}")
                except Exception:  # report, never raise in the worker
                    log.exception("connecting the simulator demo failed")
                    self._notify("error", "The simulator is ready but could not be connected. Press Connect "
                                          "again.")
            elif job.state == "failed":
                self._notify("error", failure_notice(job, "The simulator could not be prepared.",
                                                     "Check the free disk space, then try again."))
            self._on_change()

        with self._lock:
            if self.busy:
                raise ApiError(409, f"The scanner is busy: {_lower(self.busy)}.",
                               "Wait until it has finished (or cancel it in Jobs), then try again.")
            self.busy = "Preparing the simulator…"
        est = params.estimate_s()
        try:
            job = self.jobs.submit("generate_demo", run, message=f"Preparing the simulator (about {est:.0f} s)...",
                                   on_done=done)
        except Exception:
            self.busy = None
            raise
        self.demo_job = job
        self._notify("info", f"Preparing the simulator once (about {est:.0f} s); it connects when ready.")
        self._on_change()
        return job

    # ------------------------------------------------------------------ sessions
    def attach(self, session: Any) -> None:
        """Route frames, IMU and events to ``session``. It first gets the last second of IMU and
        the latest IMU temperature, so even a short recording has one."""
        conn = self._conn
        if conn is None:
            raise ApiError(409, "No scanner is connected.", "Connect the camera, a replay or the simulator first.")
        self._retry_exposure()  # a calibration step's exposure that could not be put back: again now
        with self._imu_lock:
            t_ref = conn.last_frame_t
            hist = list(self._recent_imu)
            if t_ref is not None:
                hist = [s for s in hist if s.t_host >= t_ref - IMU_HISTORY_S]
            with self._lock:
                self._sink = session
                conn.idle_stats = {}  # the idle distance gauge is stale while a session has the frames
            safe_call("seeding the IMU history", lambda: session.seed_imu(hist))
            temp = conn.temp_event
            if temp is not None and time.monotonic() - conn.temp_t < TEMP_STALE_S:
                safe_call("seeding the IMU temperature", lambda: session.on_event(temp))

    def detach(self) -> None:
        """Stop routing to the session; the next scan starts from the configured emitter levels again."""
        with self._imu_lock, self._lock:
            self._sink = None
            if self._conn is not None:
                self._conn.scan_levels = None

    def imu_link_counts(self) -> dict | None:
        """The control board's counts so far (``Pico.stats``: ``imu_dropped``, ``imu_gaps`` and the others), None
        without a board; a scan keeps what changed while it recorded (``live.imu_link_delta``)."""
        c = self._conn
        pico = None if c is None else c.pico
        return None if pico is None else dict(getattr(pico, "stats", None) or {})

    def add_tap(self, tap: Any) -> None:
        """Also give every frame (``tap.on_frame(frame)``) and IMU batch (``tap.on_imu(samples)``) to ``tap``."""
        with self._lock:
            self._taps = (*self._taps, tap)

    def remove_tap(self, tap: Any) -> None:
        with self._lock:
            self._taps = tuple(t for t in self._taps if t is not tap)

    def reload_calibration(self) -> None:
        """The camera connection re-reads the configured calibration file (after a calibration was saved)."""
        c = self._conn
        if c is None or c.source != "camera":
            return
        calib, path = self._config_calibration()
        c.calib, c.calib_path = calib, path
        c.warnings = [w for w in c.warnings if w not in (_NO_CALIB, _NO_IMU_CALIB)]
        if calib is None:
            log.info("no calibration at %s", path)
            c.warnings.append(_NO_CALIB)
        elif c.imu_live and calib.imu is None:
            c.warnings.append(_NO_IMU_CALIB)
        log.info("camera connection: calibration reloaded from %s", path)
        self._on_change()

    # ------------------------------------------------------------------ emitters
    def _emitters_off(self, conn: _Connection | None = None) -> None:
        c = conn or self._conn
        if c is None or c.pico is None:
            return
        if getattr(c.pico, "connected", False):
            try:
                c.pico.all_off()
            except Exception as e:  # the firmware watchdog switches them off 1.5 s later anyway
                log.warning("could not switch the emitters off: %s", e)

    def emitters_off(self) -> None:
        self._emitters_off()
        self._on_change()

    def lights_out(self) -> None:
        """The app is closing: everything off now, and nothing (a scan, a step, the self-test) switches it on again."""
        pico = getattr(self._conn, "pico", None)
        if hasattr(pico, "stay_dark"):
            safe_call("keeping the lasers off", pico.stay_dark)
        self.emitters_off()

    def emitters_to(self, levels: tuple[float, float, float], only=None, quiet: bool = False, tell: bool = True) -> bool:
        """Emitters to ``levels`` (a calibration profile); ``only``: the laser channels to light
        (``ohs.devices.pico.LASER_CHANNELS``), the others off. False (no error) without a Pico.
        ``quiet``: a failure is logged only, no notice (the laser step's own brightness changes). ``tell`` False: the
        device state is not published (a sweep switches the lasers three times a second)."""
        c = self._conn
        if c is None or c.pico is None or not getattr(c.pico, "connected", False):
            return False
        try:
            if only is None:
                c.pico.set_emitters(*(float(v) for v in levels))
            else:
                c.pico.set_emitters(*(float(v) for v in levels), only=tuple(only))
            return True
        except Exception as e:
            log.warning("the emitters could not be switched on: %s", e)
            if not quiet:
                self._notify("warn", _not_on_words(e))
            return False
        finally:
            if tell:
                self._on_change()

    def scan_emitters_on(self, mode: str) -> None:
        """Emitters to the scan levels (``[emitters]`` scan profile, or the levels set during this scan)."""
        c = self._conn
        if c is None or c.pico is None or not getattr(c.pico, "connected", False):
            return
        if c.scan_levels is None:
            c.scan_levels = tuple(float(v) for v in self.cfg.emitters.scan_levels(mode, live=True))  # type: ignore[assignment]
        levels = c.scan_levels
        try:
            c.pico.set_emitters(*levels)
        except Exception as e:
            log.warning("the emitters could not be switched on: %s", e)
            self._notify("warn", _not_on_words(e))
        self._on_change()

    def wiring_too_old(self) -> str | None:
        """The control board's firmware version when the settings choose each laser's wire and that
        firmware (before 1.2.0) cannot follow it (every request that lights a laser is refused), else None."""
        c = self._conn
        if c is None or c.pico is None or not getattr(c.pico, "connected", False):
            return None
        if not getattr(c.pico, "laser_wired", False) or getattr(c.pico, "per_laser", True):
            return None
        return str((getattr(c.pico, "hello", None) or {}).get("version") or "?")

    def firmware_stops(self) -> int:
        """How many times the connected control board switched its emitters off by itself (:func:`_firmware_stops`)."""
        c = self._conn
        return _firmware_stops(None if c is None else c.pico)

    def pico_per_laser(self) -> bool:
        """Is a Pico connected whose firmware sets each laser on its own (1.2.0+)?"""
        c = self._conn
        return bool(c is not None and c.pico is not None and getattr(c.pico, "connected", False)
                    and getattr(c.pico, "per_laser", False))

    def set_laser_scales(self, scales: tuple[float, float, float, float],
                         families: tuple[int, int, int, int] | None = None, wired: bool | None = None) -> None:
        """Each laser's brightness share (``LasersConfig.channel_scales``) and, given, whose level drives
        each channel (``LasersConfig.channel_families``, the wiring) to the connected Pico; the lasers
        that are on take them at once. Only the same lasers light again: when only some were lit
        (``Pico.lit_only``, one at a time), those again, and every laser goes off instead when the
        wiring changed (a channel may now light another laser). ``wired``: does a wiring apply
        (``LasersConfig.wired``, ``Pico.laser_wired``); a change of it counts as a change of the wiring.
        Nothing happens without a Pico."""
        c = self._conn
        if c is None or c.pico is None or not hasattr(c.pico, "laser_scales"):
            return
        rewired = ((families is not None and hasattr(c.pico, "laser_families")
                    and tuple(families) != tuple(c.pico.laser_families))
                   or (wired is not None and hasattr(c.pico, "laser_wired") and bool(wired) != bool(c.pico.laser_wired)))
        c.pico.laser_scales = tuple(scales)
        if families is not None and hasattr(c.pico, "laser_families"):
            c.pico.laser_families = tuple(families)
        if wired is not None and hasattr(c.pico, "laser_wired"):
            c.pico.laser_wired = bool(wired)
        if getattr(c.pico, "connected", False) and any(getattr(c.pico, "emitters", (0, 0, 0))):
            only = getattr(c.pico, "lit_only", None)
            try:
                if only is not None and rewired:
                    c.pico.all_off()
                elif only is not None:
                    c.pico.set_emitters(*c.pico.emitters, only=tuple(only))
                else:
                    c.pico.set_emitters(*c.pico.emitters)
            except Exception as e:
                log.warning("the new laser brightness or wiring could not be applied: %s", e)
                if rewired:  # the board may still light the wires as before: every laser off
                    self._emitters_off(c)
                old = _wiring_refusal(e)
                if old is not None:  # the firmware cannot follow the new wiring (nothing lights now)
                    self._notify("warn", f"{old[0]} {old[1]}")
                else:
                    self._notify("warn", "The new laser brightness could not be set. Check the USB cable of the "
                                         "control board." if not rewired else
                                 f"The new laser wiring could not be set. {STILL_LIT_TEXT} Check the USB cable "
                                 "of the control board, and its firmware (1.2.0 or later).")
        self._on_change()

    def set_emitters(self, levels: dict, scanning: bool = False, apply: bool = True) -> None:
        """Set some or all levels (percent). Ignored (no error) without a Pico, e.g. for replay and sim.

        ``scanning``: also keep them as this scan's levels (used on resume); ``apply=False`` only
        stores them (paused scan). While a step lights only some lasers (``Pico.lit_only``: the laser
        step's one at a time, the self-test's checks), the new levels light those only: a level set by
        hand never lights a laser the step left off.
        """
        c = self._conn
        if c is None:
            raise ApiError(409, "No scanner is connected.", "Connect the camera first.")
        if c.pico is None or not getattr(c.pico, "connected", False):
            if c.source == "camera":
                self._notify("warn", "The control board is not connected, so the lasers and dots cannot be "
                                     "switched.")
            return
        base = c.scan_levels if (not apply and c.scan_levels is not None) else getattr(c.pico, "emitters", (0, 0, 0))
        cur = dict(zip(_LEVEL_NAMES, (float(v) for v in base)))
        for k, v in levels.items():
            if v is None:
                continue
            fv = float(v)
            if k not in cur or not math.isfinite(fv) or not 0.0 <= fv <= 100.0:
                raise ApiError(400, "A brightness of the lasers and dots is out of range.",
                               "Give each one in percent, from 0 to 100.")
            cur[k] = fv
        new = tuple(cur[n] for n in _LEVEL_NAMES)
        if apply:
            only = getattr(c.pico, "lit_only", None)
            try:
                if only is None:
                    c.pico.set_emitters(*new)
                else:
                    c.pico.set_emitters(*new, only=tuple(only))
            except Exception as e:
                log.warning("the Pico did not accept the emitter levels: %s", e)
                old = _wiring_refusal(e)
                if old is not None:
                    raise ApiError(409, *old) from e
                raise ApiError(503, "The control board did not take the new brightness.",
                               "Check its USB cable, then press Connect again.") from e
        if scanning:
            c.scan_levels = new  # type: ignore[assignment]
        self._on_change()

    # ------------------------------------------------------------------ threads
    def _report_lost(self, conn: _Connection, kind: str, message: str) -> None:
        """From a device thread: emitters off now, then tell the owner."""
        if conn.stop.is_set() or self._conn is not conn:
            return
        log.error("device problem (%s): %s", kind, message)
        if kind != "pico":
            self._emitters_off(conn)
        safe_call("reporting the device problem", lambda: self._on_lost(kind, message))

    def _capture_loop(self, conn: _Connection) -> None:
        cam = conn.camera
        while not conn.stop.is_set():
            try:
                f = cam.read(timeout=0.5)
            except TimeoutError:
                continue
            except EOFError:
                self._report_lost(conn, "eof", "the replayed recording ended")
                return
            except Exception as e:  # camera unplugged, unreadable frame file, ...
                log.warning("camera: %s", e)
                if conn.source in ("replay", "sim"):  # a recording read from disk: no cable to check (UX_PLAN R14)
                    self._report_lost(conn, "error", "The recording could not be read any more (its folder was moved "
                                                     "or deleted).")
                else:
                    self._report_lost(conn, "error", "the camera stopped sending pictures. Check its USB cable, then "
                                                     "press Connect again")
                return
            t_recv = time.perf_counter()
            conn.cam_rate.tick()
            conn.n_frames += 1
            if conn.frame_size is None:
                conn.frame_size = tuple(int(v) for v in f.image_size)  # type: ignore[assignment]
            if conn.feed is not None:
                samples, events = conn.feed.take(float(f.t_host) + REPLAY_LOOKAHEAD_S)
                if samples:
                    self._on_imu(samples)
                for e in events:
                    self._on_event(e, control=False)
            conn.last_frame_t = float(f.t_host)
            sink = self._sink
            if sink is not None:
                try:
                    sink.on_frame(f, t_recv)
                except Exception:
                    log.exception("the session rejected frame %d", f.index)
            else:
                conn.preview_slot.put(f)
            for tap in self._taps:
                safe_call("a frame tap", lambda: tap.on_frame(f))

    def _pico_loop(self, conn: _Connection) -> None:
        pico = conn.pico
        stops_seen = 0  # the count starts at 0 at Pico.open(): a stop before this loop started is told too
        while not conn.stop.is_set() and conn.pico is pico:
            try:
                samples = pico.read_imu() if conn.imu_live else []
                events = pico.read_events()
            except Exception:
                log.exception("reading the Pico queues failed")
                samples, events = [], []
            if samples:
                self._on_imu(samples)
            for e in events:
                self._on_event(e, control=True)
            imu_stopped = conn.imu_live and getattr(pico, "imu_stopped", False) is True
            if imu_stopped or _firmware_stops(pico) != stops_seen:
                # the firmware sends "E imu-read ..." and "L emitters-off ..." one after the other: let both
                # arrive, so that the user gets one message for the one event
                conn.stop.wait(0.1)
                imu_stopped = conn.imu_live and getattr(pico, "imu_stopped", False) is True
                stops = _firmware_stops(pico)
                self._on_firmware_stop(conn, stops != stops_seen, imu_stopped,
                                       getattr(pico, "firmware_stop_reason", None))
                stops_seen = stops
            if not getattr(pico, "connected", True):
                log.warning("the Pico disconnected: %s", getattr(pico, "error", None) or "no reason given")
                self._report_lost(conn, "pico", f"The control board disconnected. {STILL_LIT_TEXT} Check its "
                                                "USB cable, then press Connect again.")
                return
            conn.stop.wait(0.005)

    def _on_firmware_stop(self, conn: _Connection, emitters_off: bool, imu_stopped: bool, reason: Any) -> None:
        """The control board switched the lasers and dots off by itself and/or stopped the motion sensor
        (review F1): tell the user once, show the levels at 0, stop counting on the motion sensor. Nothing
        is switched back on here: the user does that."""
        if conn.stop.is_set() or self._conn is not conn:
            return
        if imu_stopped:
            conn.imu_live = False
        log.warning("the control board stopped by itself: emitters off %s (%s), motion sensor stopped %s",
                    emitters_off, reason or "no reason given", imu_stopped)
        if imu_stopped:
            msg = ("The control board lost contact with the motion sensor and stopped it"
                   + (", and switched the lasers and dots off for safety. " if emitters_off else ". The lasers and dots "
                      "are off. ")
                   + "Check the motion sensor's wiring, then disconnect and press Connect again.")
        elif str(reason or "") == "watchdog":
            msg = ("The control board switched the lasers and dots off by itself because it heard nothing from the PC "
                   "for over a second (the PC was too busy). They stay off: to light them again, pause and resume the "
                   "scan, or set their levels again.")
        else:
            msg = ("The control board hit an error and switched the lasers and dots off for safety. They stay off: to "
                   "light them again, pause and resume the scan, or set their levels again. If it happens again, "
                   "disconnect and press Connect again.")
        self._notify("warn", msg)
        self._on_change()

    def _on_imu(self, samples: list) -> None:
        with self._imu_lock:
            self._recent_imu.extend(samples)
            sink = self._sink
        if sink is not None:
            try:
                sink.on_imu(samples)
            except Exception:
                log.exception("the session rejected IMU samples")
        for tap in self._taps:
            safe_call("an IMU tap", lambda: tap.on_imu(samples))

    def _on_event(self, event: Any, control: bool) -> None:
        sink = self._sink
        if sink is not None:
            safe_call("recording an event", lambda: sink.on_event(event))
        if event.kind == "temperature":
            self._on_temperature(event)
        if control and event.kind == "button":
            if event.value == "down":
                self._t_down = float(event.t_host)
                self.pressed_at = time.monotonic()
            elif event.value == "up" and self._t_down is not None:
                held = float(event.t_host) - self._t_down
                self._t_down = None
                safe_call("handling the trigger", lambda: self._on_trigger("long" if held >= LONG_PRESS_S else "short"))

    def _on_temperature(self, event: Any) -> None:
        """Keep the IMU chip's latest temperature for ``DeviceState.imu_temp_c``. The UI hears about
        it when it has moved TEMP_PUBLISH_STEP_C since the last time, not at every 1 Hz reading."""
        c = self._conn
        try:
            value = float(event.value)
        except (TypeError, ValueError):
            return
        if c is None or not math.isfinite(value):
            return
        c.temp_c, c.temp_t, c.temp_event = value, time.monotonic(), event
        with c.temp_lock:
            c.temp_log.append((c.temp_t, value))
        if c.temp_shown is None or abs(value - c.temp_shown) >= TEMP_PUBLISH_STEP_C:
            c.temp_shown = value
            self._on_change()

    def _processing(self) -> bool:
        """True while a scan is being processed (a ``process_scan`` job is queued or running)."""
        try:
            return bool(self.jobs.active("process_scan"))
        except Exception:  # a jobs stand-in without active()
            return False

    def _tell_near_end(self, distance: LiveDistance, calib: Any) -> None:
        """Before recording the gauge's "Too close" is where the scan about to start will have it (ohs.server.near):
        the default markerless scan's near end, so the words do not change when the recording starts."""
        try:
            distance.set_near_end(scan_near_end_mm(calib, self.cfg))
        except Exception:  # noqa: BLE001 - no rectified geometry: the live depth's own limit
            log.debug("the scan's near end could not be told to the preview gauge", exc_info=True)

    def _preview_loop(self, conn: _Connection) -> None:
        live = self.cfg.live
        rng = (float(live.depth_min_mm), float(live.depth_max_mm))
        calib = conn.calib
        tools = ViewTools(calib, float(live.scale), rng)
        previews = PreviewPublisher(self.hub, rng)
        distance = LiveDistance(*rng)  # the gauge's number, "too close" included (ohs.server.near)
        self._tell_near_end(distance, calib)
        t_view = 0.0
        while not conn.stop.is_set():
            f = conn.preview_slot.take(timeout=0.1)
            if f is not None and conn.launch_pending:  # whether or not anyone wants previews
                self._launch_collect(conn, f)
            # Idle previews (and the distance gauge) only for a UI that shows them (the Scan page)
            if f is None or self._sink is not None or not self.hub.wants("preview"):
                continue
            if conn.calib is not calib:  # reloaded after a calibration was saved
                calib = conn.calib
                tools = ViewTools(calib, float(live.scale), rng)
                self._tell_near_end(distance, calib)
            now = time.monotonic()
            if now - t_view < 1.0 / (IDLE_VIEW_BUSY_HZ if self._processing() else IDLE_VIEW_HZ):
                continue
            t_view = now
            try:
                v = tools.view(f)
                geom = tools.geometry() or (None, None)
                conn.idle_stats = {"distance_mm": distance(v.depth, v.left, v.right, *geom),
                                   "too_close_mm": distance.too_close_mm}
                if previews.due():
                    previews.publish(v.left, v.lines, v.depth)
            except Exception:
                log.exception("idle preview failed")
                conn.stop.wait(1.0)

    # ------------------------------------------------------------------ launch check
    def _launch_collect(self, conn: _Connection, f: Any) -> None:
        frames = conn.launch_frames
        if frames and float(f.t_host) - float(frames[-1].t_host) < LAUNCH_SPACING_S:
            return
        frames.append(f)
        if len(frames) < LAUNCH_FRAMES:
            return
        conn.launch_pending = False
        conn.launch_frames = []
        th = threading.Thread(target=self._run_launch_check, args=(conn, list(frames)), name="ohs-launch-check",
                              daemon=True)
        conn.threads["ohs-launch-check"] = th
        th.start()

    def _run_launch_check(self, conn: _Connection, frames: list) -> None:
        """``drift_check`` on the idle frames (its own thread: it may take a second)."""
        res: dict
        stereo = conn.calib.stereo if conn.calib is not None else None
        try:
            if stereo is None:
                raise ValueError("no calibration")
            size = tuple(int(v) for v in frames[0].image_size)
            if size != tuple(int(v) for v in stereo.image_size):
                res = {"state": "unknown", "message": f"The camera sends {size[0]}×{size[1]} pictures, but the scanner "
                                                      f"was calibrated at {stereo.image_size[0]}×"
                                                      f"{stereo.image_size[1]}."}
            else:
                fn = self.drift_check
                if fn is None:
                    from ohs.calib.drift import drift_check as fn
                res = dict(fn(frames, stereo) or {})
        except ImportError as e:
            log.info("launch check skipped: %s", e)
            res = {"state": "unknown", "message": "The start-up check is not part of this version of the app."}
        except Exception:  # never break the connection over it
            log.exception("the launch check failed")
            res = {"state": "unknown", "message": "The start-up check could not run this time. Scanning is not "
                                                  "affected."}
        state = str(res.get("state") or "unknown")
        if state not in ("ok", "drift", "unknown"):
            state = "unknown"
        dv = res.get("dv_px")
        try:
            dv = None if dv is None or not math.isfinite(float(dv)) else round(float(dv), 3)
        except (TypeError, ValueError):
            dv = None
        try:
            matches = int(res.get("matches") or 0)
        except (TypeError, ValueError):
            matches = 0
        lc = {"state": state, "dv_px": dv, "matches": matches, "message": res.get("message"), "when": now_iso()}
        if conn.stop.is_set() or self._conn is not conn:
            return
        conn.launch_check = lc
        log.info("launch check: %s (rows %s px, %d matches)", state, dv, matches)
        if state == "drift":
            rows = f" {dv:.1f} px" if dv is not None else ""
            msg = (f"The cameras may have moved since the calibration: left/right height mismatch{rows} (want under "
                   "0.6 px: the start-up check looks at three pictures only, so its limit is wider than the "
                   "calibration check's). Run the calibration check in Setup.")
            conn.warnings.append(msg)
            self._notify("warn", msg)
        safe_call("recording the launch check", lambda: self._on_launch_check(conn.source, dict(lc)))
        self._on_change()
