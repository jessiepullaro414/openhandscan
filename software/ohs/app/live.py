"""Live sessions: camera + Pico + recorder + processing threads behind an OpenCV preview window.

Used by ``ohs preview``, ``ohs record`` and ``ohs scan``, and (via :mod:`ohs.app.capture`) by
``ohs calibrate``. :class:`LiveSession` is the engine and the subclasses add the mode-specific
behaviour (keys, start/stop, what is drawn).

Threads (daemon threads, all stopped and joined by :meth:`LiveSession.run`):

* ``camera-grab`` (inside :class:`~ohs.devices.camera.StereoCamera`) grabs continuously and keeps
  the newest frame.
* ``ohs-capture`` reads every frame from the camera (``read()`` never returns a frame twice) and
  fans it out. While recording, *every* frame goes to the recorder. The processing slot keeps only
  the newest frame. With a :class:`~ohs.devices.camera.ReplayCamera` this thread also feeds the
  recording's IMU samples and events up to each frame's time (``ReplayCamera.reader``).
* ``ohs-pico`` drains the Pico's IMU and button queues every 5 ms. A trigger press (button
  "down") is queued as an action for the main thread.
* ``ohs-recorder`` (:class:`Recorder`) writes frames, IMU, events and the calibration snapshot
  through :class:`~ohs.io.recording.RecordingWriter`, whose own pool encodes the PNGs.
* ``ohs-process`` runs the session's processor on the newest frame and drops older frames when it
  falls behind. Processors such as ``FramePipeline`` are not thread-safe, so they are created,
  used and closed in this thread only. When idle (for example before a scan starts) the
  processor only produces a cheap view for the display.
* The main thread runs the window (``cv2.imshow``/``waitKey``) or, with ``gui=False``, a status
  loop that prints a line per second. It owns all session state: start/stop, keys, emitters.

Safety: emitters are switched on only while recording (scan, record), on request (preview keys)
or for the laser-plane capture. :meth:`LiveSession.run` always switches them off and flushes the
recording in ``finally``: normal end, Ctrl-C, window closed, camera failure, end of replay.
SIGINT is ignored while that cleanup runs, so a second Ctrl-C cannot leave a half-written
recording.

Replay: a ``ReplayCamera`` session never uses the Pico. IMU samples and events come from the
recording (its button events are copied into the new recording but do not start or stop it), and
recording starts with the first frame.
"""
from __future__ import annotations

import collections
import contextlib
import logging
import math
import os
import queue
import signal
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from ohs import __version__
from ohs.devices.camera import ReplayCamera, StereoCamera
from ohs.devices.pico import Pico
from ohs.io.recording import RecordingWriter
from ohs.types import Event, ImuSample, ScannerCalibration, StereoFrame

__all__ = [
    "SessionResult",
    "Recorder",
    "LatestSlot",
    "ViewResult",
    "Processed",
    "Window",
    "LiveSession",
    "PreviewProcessor",
    "PipelineProcessor",
    "PreviewSession",
    "RecordSession",
    "ScanSession",
    "make_camera",
    "make_pico",
    "new_recording_dir",
    "check_output_dir",
    "run_preview",
    "run_record",
    "run_scan",
]

log = logging.getLogger(__name__)

Echo = Callable[[str], None]

# BGR colours for the HUD
WHITE = (240, 240, 240)
GREY = (170, 170, 170)
GREEN = (80, 220, 80)
RED = (60, 60, 255)
YELLOW = (40, 220, 255)
CYAN = (230, 210, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX
_COLORMAP = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)

IMU_HISTORY_S = 1.0  # IMU samples recorded / given to the pipeline from just before the start
#: said once while recording when a frame's file could not be written (the recording goes on)
WRITE_FAILED_TEXT = ("frames are not being saved: the disk may be full or unplugged. Check the disk; the recording "
                     "goes on.")
REPLAY_IMU_LOOKAHEAD_S = 0.05


def _firmware_stops(pico: Any) -> int:
    """How many times the control board switched its emitters off by itself (0 for a stand-in without the count)."""
    n = getattr(pico, "firmware_stops", 0)
    return n if isinstance(n, int) else 0


def firmware_stop_text(emitters_off: bool, imu_stopped: bool, reason: Any) -> str:
    """The control board switched the lasers and dots off by itself and/or stopped the motion sensor (review 1
    hardware F1): what the person at the command line is told, once, as the app's user is (ohs/server/devices.py
    ``_on_firmware_stop``). Nothing is switched back on: a warning, the session goes on."""
    if imu_stopped:
        return ("the control board lost contact with the motion sensor and stopped it"
                + (", and switched the lasers and dots off for safety. " if emitters_off
                   else ". The lasers and dots are off. ")
                + "The frames from now on are taken without them. Stop, check the motion sensor's wiring, then start "
                  "again.")
    if str(reason or "") == "watchdog":
        return ("the control board switched the lasers and dots off by itself because it heard nothing from the PC "
                "for over a second (the PC was too busy). They stay off: the frames from now on are taken without "
                "them. Stop, then start again to light them.")
    return ("the control board hit an error and switched the lasers and dots off for safety. They stay off: the frames "
            "from now on are taken without them. Stop, then start again to light them. If it happens again, unplug "
            "the control board and plug it in again.")


# --------------------------------------------------------------------------- devices / folders
def make_camera(cfg: Any, replay: str | Path | None = None) -> Any:
    """Session camera: a real-time ``ReplayCamera`` for a recording, else ``StereoCamera(cfg.camera)``."""
    if replay is not None:
        return ReplayCamera(replay, realtime=True)
    return StereoCamera(cfg.camera)


def make_pico(cfg: Any) -> Pico:
    """Session Pico client (not opened yet), with each laser's brightness and wire (``[lasers]``)."""
    return with_laser_scales(Pico(cfg.pico), cfg)


def with_laser_scales(pico: Any, cfg: Any) -> Any:
    """``pico`` with each laser's brightness share and the wiring (whose level drives each channel,
    ``[lasers] channels``) from ``[lasers]`` (a client without ``laser_scales``, e.g. a stand-in, is
    returned as it is). Every board client the app makes comes through here (a reconnect too)."""
    if hasattr(pico, "laser_scales") and getattr(cfg, "lasers", None) is not None:
        pico.laser_scales = cfg.lasers.channel_scales()
        families = getattr(cfg.lasers, "channel_families", None)
        if hasattr(pico, "laser_families") and callable(families):
            pico.laser_families = families()
        wired = getattr(cfg.lasers, "wired", None)
        if hasattr(pico, "laser_wired") and callable(wired):
            pico.laser_wired = wired()
    return pico


def new_recording_dir(base: str | Path, prefix: str) -> Path:
    """``base/prefix-YYYYmmdd-HHMMSS`` (with a counter if that exists already)."""
    base = Path(base).expanduser()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = base / f"{prefix}-{stamp}"
    k = 2
    while path.exists():
        path = base / f"{prefix}-{stamp}-{k}"
        k += 1
    return path


def check_output_dir(path: str | Path) -> Path:
    """Fail early (before opening devices) if a recording folder exists and is not empty."""
    p = Path(path)
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise FileExistsError(f"output folder {p} is not empty; choose another one")
    return p


# --------------------------------------------------------------------------- small helpers
@contextlib.contextmanager
def _sigint_ignored() -> Iterator[None]:
    """Ignore Ctrl-C while cleanup runs (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    try:
        old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):  # pragma: no cover - embedded interpreters
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


def _safe(what: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception:  # cleanup must go on
        log.exception("%s failed", what)
        return None


def fmt_time(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60.0)
    return f"{int(m):02d}:{s:04.1f}"


def emitter_text(levels: tuple[float, float, float], have_pico: bool) -> str:
    v, h, d = (float(x) for x in levels)
    txt = f"emitters V{v:.0f}% H{h:.0f}% D{d:.0f}%"
    return txt if have_pico else txt + " (no Pico)"


class LatestSlot:
    """Holds only the newest item. ``put`` replaces an item nobody took (counted in ``dropped``)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: Any = None
        self.dropped = 0

    def put(self, item: Any) -> None:
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cond.notify_all()

    def take(self, timeout: float) -> Any:
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


class _Rate:
    """Event rate (Hz) from an EMA of the intervals."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha, self._t, self._dt = alpha, None, None

    def tick(self, t: float) -> None:
        if self._t is not None and t > self._t:
            dt = t - self._t
            self._dt = dt if self._dt is None else (1 - self.alpha) * self._dt + self.alpha * dt
        self._t = t

    def value(self, now: float | None = None) -> float:
        if self._dt is None or self._dt <= 0:
            return 0.0
        if now is not None and self._t is not None and now - self._t > max(2.0, 5 * self._dt):
            return 0.0  # stalled
        return 1.0 / self._dt


# --------------------------------------------------------------------------- drawing
def gray_to_bgr(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        return a.copy()
    if a.dtype != np.uint8:
        a = cv2.convertScaleAbs(a)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def fit_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width or w == 0:
        return img
    s = width / w
    return cv2.resize(img, (width, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] != b.shape[0]:
        b = cv2.resize(b, (max(1, int(round(b.shape[1] * a.shape[0] / b.shape[0]))), a.shape[0]))
    return np.hstack([a, b])


def depth_to_bgr(depth: np.ndarray, dmin: float, dmax: float) -> np.ndarray:
    """Depth (mm, 0/NaN invalid) as a colour map: near = red, far = blue, invalid = black."""
    d = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0)
    valid = d > 0
    norm = np.clip((d - dmin) / max(dmax - dmin, 1e-6), 0.0, 1.0)
    col = cv2.applyColorMap((255.0 * (1.0 - norm)).astype(np.uint8), _COLORMAP)
    col[~valid] = 0
    return col


def paste_inset(dst: np.ndarray, src: np.ndarray, frac: float = 0.3, margin: int = 8) -> None:
    """Paste ``src`` scaled to ``frac`` of the width into the top-right corner of ``dst``."""
    h, w = dst.shape[:2]
    iw = max(8, int(w * frac))
    ih = max(8, int(round(src.shape[0] * iw / src.shape[1])))
    if ih + 2 * margin > h:
        return
    small = cv2.resize(src, (iw, ih), interpolation=cv2.INTER_AREA)
    x0, y0 = w - iw - margin, margin
    dst[y0 : y0 + ih, x0 : x0 + iw] = small
    cv2.rectangle(dst, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), WHITE, 1)


def draw_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55, color=WHITE, thick: int = 1) -> None:
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_hud(img: np.ndarray, lines: list[tuple[str, tuple]], bottom: list[tuple[str, tuple]] | None = None) -> None:
    """Text lines at the top-left and (optionally) the bottom-left of ``img``."""
    scale = max(0.4, min(0.8, img.shape[1] / 1600.0))
    step = int(round(30 * scale / 0.6))
    for k, (text, color) in enumerate(lines):
        draw_text(img, text, (10, step + k * step), scale, color)
    for k, (text, color) in enumerate(reversed(bottom or [])):
        draw_text(img, text, (10, img.shape[0] - 10 - k * step), scale * 0.9, color)


def waiting_image(text: str = "waiting for the camera...") -> np.ndarray:
    img = np.zeros((400, 640, 3), np.uint8)
    draw_text(img, text, (20, 200), 0.7, WHITE)
    return img


def _scale_image(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


class Window:
    """Thin wrapper around an OpenCV HighGUI window (resizable, closed-by-user detection)."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.closed = False
        self._shown = False
        self._size: tuple[int, int] | None = None
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        except cv2.error as e:
            raise RuntimeError(f"cannot open a window ({e}); use --no-gui") from None

    def show(self, img: np.ndarray | None, wait_ms: int = 5) -> int:
        """Show ``img`` (None = keep the old one) and return the key pressed (-1 = none)."""
        if img is not None:
            cv2.imshow(self.title, img)
            size = (int(img.shape[1]), int(img.shape[0]))
            if size != self._size:  # e.g. the "waiting" image, then the first real view
                with contextlib.suppress(cv2.error):
                    cv2.resizeWindow(self.title, *size)
                self._size = size
            self._shown = True
        key = cv2.waitKey(max(1, int(wait_ms)))
        if self._shown:
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    self.closed = True
            except cv2.error:
                self.closed = True
        return -1 if key is None or key < 0 else int(key) & 0xFF

    def close(self) -> None:
        with contextlib.suppress(cv2.error):
            cv2.destroyWindow(self.title)
        with contextlib.suppress(cv2.error):
            cv2.waitKey(1)


# --------------------------------------------------------------------------- recorder
#: what a :class:`Recorder` may hold (frames accepted, not yet handed to the PNG writer) before the recording stops:
#: 1 GiB is 512 full 1280 x 800 grey stereo pairs (2 MB each; about 8.5 s at 60 fps, 17 s at 30 fps), four times
#: the backlog at which the recorder warns (``Recorder.BACKLOG_WARN``, 120 frames, which a healthy PC does not
#: reach), and an eighth of an 8 GB PC's memory
RECORD_MAX_BYTES = 1 << 30
#: the same in seconds of frames (newest waiting frame's time minus the oldest's): it rules for smaller frames
RECORD_MAX_SECONDS = 20.0
#: what an uncompressed (``.pgm``) scan writes to the disk a second at the camera's largest mode: 2560 x 800 grey
#: side-by-side frames, 60 a second (about 123 MB/s; PNG files take about a third of it)
UNCOMPRESSED_BYTES_PER_S = 2560 * 800 * 60
#: free space a drive keeps while a scan is recorded uncompressed: below it the frames that follow are PNG files
UNCOMPRESSED_FLOOR_BYTES = 10 << 30
#: free space the recording's drive needs at the start of a scan to record it uncompressed: 10 minutes of
#: uncompressed frames and the floor (about 84 GB); with less, the scan records PNG files as before
UNCOMPRESSED_MIN_FREE_BYTES = 600 * UNCOMPRESSED_BYTES_PER_S + UNCOMPRESSED_FLOOR_BYTES
#: how often (s) a recorder writing uncompressed frames looks at the drive's free space
DISK_CHECK_S = 1.0
#: how long (s) :meth:`Recorder.close` waits while the writing makes no progress (no frame, IMU batch or event
#: written, no frame file finished, no step of the close done) before it gives up: a drive pulled, asleep or held. A
#: slow drive that still writes is waited for, however long its queue takes
RECORDER_CLOSE_TIMEOUT_S = 15.0
#: the control board's counts of lost IMU samples (``Pico.stats``) a recording's ``meta.json`` keeps (``imu_link``)
IMU_LINK_KEYS = ("imu_dropped", "imu_gaps")


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return None


def imu_link_delta(start: dict | None, end: dict | None) -> dict | None:
    """The control board's IMU samples lost during a recording, for ``Recorder.close(imu_link=...)``: ``end`` minus
    ``start`` (``Pico.stats`` at the recording's start and at its end) for :data:`IMU_LINK_KEYS`. None without ``end``
    (no board); ``end`` itself without ``start`` or when a count went down (the board was opened again meanwhile). A
    count the board does not report (or not as a number) is None: not known, never 0 ("none lost")."""
    if not end:
        return None
    e = {k: _int_or_none(end.get(k)) for k in IMU_LINK_KEYS}
    s = {k: _int_or_none((start or {}).get(k)) for k in IMU_LINK_KEYS}
    reopened = any(e[k] is not None and s[k] is not None and e[k] < s[k] for k in IMU_LINK_KEYS)
    return {k: (None if v is None else v if reopened or s[k] is None else v - s[k]) for k, v in e.items()}


def _imu_link_meta(v: Any) -> dict | None:
    """``close(imu_link=...)`` as ``meta.json`` keeps it: :data:`IMU_LINK_KEYS` that are given, each a whole number
    or None (not known); None for nothing to keep (no board)."""
    if not isinstance(v, dict):
        return None
    out = {k: _int_or_none(v[k]) for k in IMU_LINK_KEYS if k in v}
    return out or None


# ---- recordings whose Recorder.close gave up and whose writer has not finished (this process): the app leaves their
# folders alone (no compaction, no trash) until it has; listeners hear when such a close finishes late
_unfinished_lock = threading.Lock()
_unfinished: set[str] = set()
_late_listeners: list[Callable[[Path, dict], None]] = []


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _mark_unfinished(path: str | Path, on: bool) -> None:
    with _unfinished_lock:
        (_unfinished.add if on else _unfinished.discard)(_path_key(path))


def recording_unfinished(path: str | Path) -> bool:
    """True while the recording folder ``path`` is still being written by a :class:`Recorder` whose close gave up
    waiting for the drive (:data:`RECORDER_CLOSE_TIMEOUT_S`): its threads may still write there."""
    with _unfinished_lock:
        return _path_key(path) in _unfinished


def unfinished_recordings() -> list[Path]:
    """The folders :func:`recording_unfinished` says yes for."""
    with _unfinished_lock:
        return [Path(p) for p in sorted(_unfinished)]


def add_late_finish_listener(fn: Callable[[Path, dict], None]) -> None:
    """``fn(path, summary)`` is called (in the recorder's close thread) when a close that gave up finishes late."""
    with _unfinished_lock:
        _late_listeners.append(fn)


def remove_late_finish_listener(fn: Callable[[Path, dict], None]) -> None:
    with _unfinished_lock:
        with contextlib.suppress(ValueError):
            _late_listeners.remove(fn)


def _tell_late_finish(path: Path, summary: dict) -> None:
    with _unfinished_lock:
        listeners = list(_late_listeners)
    for fn in listeners:
        try:
            fn(Path(path), dict(summary))
        except Exception:  # noqa: BLE001  (a listener's error never stops the close)
            log.exception("telling that the recording %s finished late failed", path)


def _free_bytes(path: str | Path) -> int:
    """Free bytes on the drive of ``path`` (its nearest folder that exists)."""
    import shutil  # noqa: PLC0415

    p = Path(path).absolute()
    while not p.exists() and p.parent != p:
        p = p.parent
    return int(shutil.disk_usage(p).free)


def is_app_scan(meta: dict | None) -> bool:
    """A recording of a scan made by OpenHandScan Studio (``meta.json`` ``purpose`` "scan", ``app``): the one kind
    recorded uncompressed (``.pgm`` frame files). Calibration recordings and the command line's are not."""
    return bool(meta) and meta.get("purpose") == "scan" and meta.get("app") == "OpenHandScan Studio"


def recorder_budget(cfg: Any) -> dict:
    """``max_bytes`` / ``max_seconds`` for a :class:`Recorder` from the settings (``[live] max_waiting_mb`` and
    ``max_waiting_seconds``, ENGINE_PLAN R2-8). A value equal to the default gives None (the Recorder's own
    :data:`RECORD_MAX_BYTES` / :data:`RECORD_MAX_SECONDS`, exactly as before the settings existed); a value that
    is not a finite number gives None too, and one below the settings' minimum (64 MB, 1 s) is raised to it, so
    a value set in code past :meth:`Config.validate` cannot make a recorder that refuses its first frames."""
    from ohs.app.config import MIN_WAITING_MB, MIN_WAITING_SECONDS, LiveConfig

    lv = getattr(cfg, "live", None)
    default = LiveConfig()

    def pick(name: str, low: float) -> float | None:
        try:
            v = float(getattr(lv, name, None))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v) or v == float(getattr(default, name)):
            return None
        return max(float(low), v)

    mb = pick("max_waiting_mb", MIN_WAITING_MB)
    seconds = pick("max_waiting_seconds", MIN_WAITING_SECONDS)
    out: dict[str, Any] = {"max_bytes": None if mb is None else int(mb * (1 << 20)), "max_seconds": seconds}
    # ``[recording] uncompressed_while_scanning`` false: a scan's frames are PNG files, as before (the default, true,
    # adds nothing: the Recorder records an app scan uncompressed by itself)
    if getattr(getattr(cfg, "recording", None), "uncompressed_while_scanning", True) is False:
        out["scan_frames"] = "png"
    return out


def _say_off_thread(level: int, msg: str, *args: Any) -> None:
    """Log from a short-lived thread of its own, for lines said in the camera's thread (:meth:`Recorder.put_frame`):
    a log line is a write to a file, and when the drive is held it waits as long (rec_holes, 2026-12-17: the camera's
    thread stood still 0.4 and 0.9 s in the backlog warning's log write, and the camera dropped every frame meanwhile)."""
    threading.Thread(target=log.log, args=(level, msg, *args), name="ohs-recorder-say", daemon=True).start()


def _frame_bytes(frame: StereoFrame) -> int:
    return int(getattr(frame.left, "nbytes", 0)) + int(getattr(frame.right, "nbytes", 0))


def _size_text(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


class Recorder:
    """Writes one recording folder from a queue in thread ``ohs-recorder``.

    What it holds is bounded: frames accepted and not yet handed to the PNG writer may take at most
    ``max_bytes`` (default :data:`RECORD_MAX_BYTES`) and span at most ``max_seconds`` of frame time (default
    :data:`RECORD_MAX_SECONDS`); the writer's own PNGs in flight are bounded by it (twice its workers). A
    frame that would go past the budget is not taken, and the recording **stops** there: :attr:`stopped`
    says why in plain words, every frame taken before is written, and the folder stays a valid recording
    (``meta.json`` ``recording_stopped`` with the numbers, an event ``recorder`` in ``events.csv``).
    Later frames, IMU samples and events are refused and counted (``n_refused`` frames), never renumbered,
    and :meth:`put_frame` never blocks the camera thread. The summary's ``error`` carries the stop's
    sentence, after a write error's if there was one too."""

    BACKLOG_WARN = 120  # frames waiting to be written before a warning (once): ~0.25 GB of grey pairs, ~2 s at 60 fps

    def __init__(self, path: str | Path, *, calib: ScannerCalibration | None = None, source: str = "camera",
                 meta: dict | None = None, max_bytes: int | None = None, max_seconds: float | None = None,
                 scan_frames: str | None = None) -> None:
        """``scan_frames``: ``"png"`` records an app scan (:func:`is_app_scan`) with PNG files as before (``[recording]
        uncompressed_while_scanning`` false, :func:`recorder_budget`); None records it uncompressed (``.pgm``) when its
        drive has :data:`UNCOMPRESSED_MIN_FREE_BYTES` free, else PNG with a log line and ``meta.json``
        ``frame_format_why``. Every other recording is written as before."""
        self.path = Path(path)
        self.max_bytes = int(RECORD_MAX_BYTES if max_bytes is None else max_bytes)
        self.max_seconds = float(RECORD_MAX_SECONDS if max_seconds is None else max_seconds)
        fmt: str | None = None
        extra: dict[str, Any] = {}
        if is_app_scan(meta) and scan_frames != "png":
            try:
                free = _free_bytes(self.path)
            except OSError as e:
                free, extra["frame_format_why"] = 0, f"the free space could not be read: {e}"
            if free >= UNCOMPRESSED_MIN_FREE_BYTES:
                fmt = "pgm"
            else:
                fmt = "png"
                extra.setdefault("frame_format_why", f"only {free / 1e9:.1f} GB free, {UNCOMPRESSED_MIN_FREE_BYTES / 1e9:.0f} GB "
                                                     "needed to record uncompressed")
                log.warning("recording %s: PNG frame files (slower live tracking): %s", self.path,
                            extra["frame_format_why"])
        self.writer = RecordingWriter(self.path, source=source, frame_format=fmt, **(meta or {}), **extra)
        self._t_disk = time.monotonic()
        if calib is not None:
            try:
                self.writer.write_calibration(calib)
            except BaseException:  # the writer's files and threads are open: closed before the error goes on
                with contextlib.suppress(Exception):
                    self.writer.close()
                raise
        self._q: queue.Queue = queue.Queue()  # bounded by the budget below (frames), IMU and events are small
        self._held: collections.deque[tuple[float, int]] = collections.deque()  # (t_host, bytes) of each frame held
        self._held_bytes = 0
        self.max_held_bytes = 0  # the most held at any time
        self._held_lock = threading.Lock()
        self.stopped: str | None = None  # why the recording stopped by itself (the budget), in plain words
        self.stop_info: dict | None = None
        self.n_refused = 0  # frames refused after the stop
        self.n_imu_refused = 0  # IMU samples refused after the stop
        self.n_events_refused = 0  # events refused after the stop
        # close() gave up waiting for a writer that made no progress (RECORDER_CLOSE_TIMEOUT_S): why, in plain words
        self.unfinished: str | None = None
        self._progress = 0  # items written by the recorder thread and steps of the close done (close's bound)
        self._note_lock = threading.Lock()  # the "not finished" note in meta.json vs the late end of the close
        self._finished = False
        self._note_written = False
        self.n_frames = 0
        self.n_imu = 0
        self.n_events = 0
        self.t_first: float | None = None
        self.t_last: float | None = None
        self.error: BaseException | None = None
        self._n_raised = 0  # frames whose write_frame raised before the writer took them
        self._n_put = 0  # frames put (camera side) / handed to the writer (recorder thread), for backlog
        self._n_taken = 0
        self._backlog_warned = False
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="ohs-recorder", daemon=True)
        self._thread.start()

    def put_frame(self, frame: StereoFrame, light: str | None = None) -> bool:
        """Queue one frame; never blocks. False when it was not taken: the recorder is closed, or the
        recording stopped (this frame would have gone past the budget, or an earlier one did). ``light``: what light the
        frame holds (``ohs.io.recording.FRAME_KINDS``), for a recorder made with ``kinds`` in its ``meta``."""
        if self._closed:
            return False
        nb = _frame_bytes(frame)
        with self._held_lock:
            if self.stopped is not None:
                self.n_refused += 1
                return False
            span = max(0.0, float(frame.t_host) - self._held[0][0]) if self._held else 0.0
            if self._held and (self._held_bytes + nb > self.max_bytes or span > self.max_seconds):
                self._stop_locked(frame, "bytes" if self._held_bytes + nb > self.max_bytes else "seconds")
                self.n_refused += 1
                return False
            self._held.append((float(frame.t_host), nb))
            self._held_bytes += nb
            self.max_held_bytes = max(self.max_held_bytes, self._held_bytes)
            self._n_put += 1
            self._q.put(("f", frame if light is None else (frame, light)))
        if not self._backlog_warned and self.backlog > self.BACKLOG_WARN:
            self._backlog_warned = True
            _say_off_thread(logging.WARNING, "recording %s: %d frames are waiting to be written (PNG encoding is behind "
                            "the camera)", self.path, self.backlog)
        return True

    def _stop_locked(self, frame: StereoFrame, limit: str) -> None:
        """Stop the recording at the budget (hold ``_held_lock``): the reason, for the summary, the metadata
        and the events (written by the recorder thread after every frame taken before)."""
        held_s = max(0.0, float(frame.t_host) - self._held[0][0])
        n = self._n_put
        waiting = (f"{_size_text(self._held_bytes)} of frames were waiting to be written" if limit == "bytes"
                   else f"{held_s:.1f} s of frames were waiting to be written")
        self.stopped = f"Recording stopped: the disk could not keep up ({waiting}). The {n} frames recorded up to then are kept."
        self.stop_info = {"reason": "disk behind", "limit": limit, "text": self.stopped, "frames_kept": n,
                          "held_frames": len(self._held), "held_bytes": int(self._held_bytes),
                          "held_seconds": round(held_s, 3), "limit_bytes": int(self.max_bytes),
                          "limit_seconds": float(self.max_seconds), "t_host": float(frame.t_host)}
        _say_off_thread(logging.WARNING, "recording %s: %s", self.path, self.stopped)  # never under the lock either
        self._q.put(("s", dict(self.stop_info)))

    def put_imu(self, samples: list[ImuSample]) -> None:
        """Queue IMU samples; never blocks. After the stop they are refused and counted (``n_imu_refused``)."""
        if not samples or self._closed:
            return
        with self._held_lock:
            if self.stopped is not None:
                self.n_imu_refused += len(samples)
                return
            self._q.put(("i", list(samples)))

    def put_event(self, event: Event) -> None:
        """Queue one event; never blocks. After the stop it is refused and counted (``n_events_refused``)."""
        if self._closed:
            return
        with self._held_lock:
            if self.stopped is not None:
                self.n_events_refused += 1
                return
            self._q.put(("e", event))

    @property
    def backlog(self) -> int:
        """Frames put here and not written yet: in the queue, plus the writer's unwritten PNGs."""
        return max(0, self._n_put - self._n_taken) + self.writer.backlog

    @property
    def n_failed(self) -> int:
        """Frames not written, known while recording: those whose file could not be written (a full or unplugged
        disk; each is found when its write ends, and is among :attr:`n_frames`, handed to the writer) and those that
        failed before reaching the writer (not among :attr:`n_frames`)."""
        return self.writer.n_failed + self._n_raised

    @property
    def held_bytes(self) -> int:
        """Bytes of the frames taken and not yet handed to the PNG writer (what the budget bounds)."""
        return self._held_bytes

    @property
    def held_seconds(self) -> float:
        """Frame time from the oldest held frame to the newest (0 with fewer than two)."""
        with self._held_lock:
            return (self._held[-1][0] - self._held[0][0]) if len(self._held) > 1 else 0.0

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, x = item
            try:
                if kind == "f":
                    x, light = x if isinstance(x, tuple) else (x, None)
                    n0 = self.writer.n_handed
                    try:
                        self.writer.write_frame(*((x,) if light is None else (x, light)))  # waits while the writer has too many frames in flight
                    except Exception:
                        if self.writer.n_handed == n0:  # it never reached the writer: not written
                            self._n_raised += 1
                        else:  # handed to the writer (its file is counted there if it fails)
                            self._count_frame(x)
                        raise
                    finally:
                        self._n_taken += 1
                        with self._held_lock:
                            _, nb = self._held.popleft()
                            self._held_bytes -= nb
                    self._count_frame(x)
                    self._check_disk()
                elif kind == "s":  # the stop at the budget: every frame taken before is with the writer now
                    self.writer.update_meta(recording_stopped=x)
                    self.writer.write_event(Event(x["t_host"], "recorder",
                                                  f"stopped: disk behind, {x['held_frames']} frames "
                                                  f"({_size_text(x['held_bytes'])}, {x['held_seconds']:.1f} s) waiting"))
                    self.n_events += 1
                elif kind == "i":
                    self.writer.write_imu(x)
                    self.n_imu += len(x)
                else:
                    self.writer.write_event(x)
                    self.n_events += 1
            except Exception as e:  # keep draining; the error is reported at close
                if self.error is None:
                    log.exception("writing to %s failed", self.path)
                self.error = e
            self._progress += 1

    def _check_disk(self) -> None:
        """Uncompressed frames: about once every :data:`DISK_CHECK_S`, the frames that follow become PNG files when the
        drive has less than :data:`UNCOMPRESSED_FLOOR_BYTES` free (said in the log and in ``meta.json``)."""
        if self.writer.frame_format == "png" or time.monotonic() - self._t_disk < DISK_CHECK_S:
            return
        self._t_disk = time.monotonic()
        try:
            free = _free_bytes(self.path)
        except OSError:
            return
        if free < UNCOMPRESSED_FLOOR_BYTES:
            log.warning("recording %s: only %.1f GB free on its drive: the frames that follow are PNG files", self.path,
                        free / 1e9)
            self.writer.use_png("disk space", free_bytes=int(free))

    def _count_frame(self, frame: StereoFrame) -> None:
        self.n_frames += 1
        self.t_first = frame.t_host if self.t_first is None else self.t_first
        self.t_last = frame.t_host

    def summary(self) -> dict:
        """``n_frames``: handed to the writer; ``n_written``: of those, the frames whose file was written;
        ``n_failed``: frames not written (their file failed, or they failed before reaching the writer)."""
        dur = 0.0 if self.t_first is None or self.t_last is None else self.t_last - self.t_first
        err = None if self.error is None else str(self.error)
        if self.stopped is not None:  # after a write error's text, never instead of it
            err = self.stopped if err is None else f"{err}; {self.stopped}"
        unfinished = self.unfinished
        if unfinished is not None:  # close() gave up waiting for the drive: said last, never instead of the others
            err = unfinished if err is None else f"{err}; {unfinished}"
        return {"path": self.path, "n_frames": self.n_frames, "n_imu": self.n_imu, "n_events": self.n_events,
                "duration_s": dur, "error": err, "stopped": self.stopped, "n_refused": self.n_refused,
                "n_failed": self.n_failed, "n_written": self.n_frames - self.writer.n_failed,
                "n_imu_refused": self.n_imu_refused, "n_events_refused": self.n_events_refused,
                "unfinished": unfinished}

    def close(self, **meta: Any) -> dict:
        """Write everything still queued, update ``meta.json`` and close the folder.

        Never waits forever: when the writing makes no progress for :data:`RECORDER_CLOSE_TIMEOUT_S` (the drive does
        not answer: pulled, asleep, held) it returns; the summary's ``error`` and ``unfinished`` say the recording is
        not finished, ``meta.json`` gets ``incomplete`` and ``writer_unfinished`` (written beside the stuck writer,
        when the drive takes it), and if the drive answers again the close ends in the background and the note goes.
        ``imu_link``: the control board's IMU samples lost during the recording (:func:`imu_link_delta`), kept in
        ``meta.json`` when there are any numbers (None: no board, nothing kept)."""
        with self._lock:
            if self._closed:
                return self.summary()
            self._closed = True
        link = _imu_link_meta(meta.pop("imu_link", None))
        if link is not None:
            meta["imu_link"] = link
        self._q.put(None)
        done = threading.Event()
        closer = threading.Thread(target=self._finish, args=(meta, done), name="ohs-recorder-close", daemon=True)
        closer.start()
        if not self._wait_with_progress(done):
            self._give_up(meta)
        return self.summary()

    def _progress_mark(self) -> tuple[int, int, int]:
        """What changes while the writing goes on: items written here, frame files finished by the writer and the
        steps of the writer's own close done (its files closed, ``meta.json`` flushed to the disk)."""
        return self._progress, self.writer.n_writes_done, int(getattr(self.writer, "close_steps", 0))

    def _wait_with_progress(self, done: threading.Event) -> bool:
        """Wait for ``done`` while the writing makes progress; False after :data:`RECORDER_CLOSE_TIMEOUT_S` without."""
        last, t_last = self._progress_mark(), time.monotonic()
        while not done.wait(0.05):
            mark, now = self._progress_mark(), time.monotonic()
            if mark != last:
                last, t_last = mark, now
            elif now - t_last >= float(RECORDER_CLOSE_TIMEOUT_S):
                return done.is_set()
        return True

    def _finish(self, meta: dict, done: threading.Event) -> None:
        """The close's work (thread ``ohs-recorder-close``): the queue written, ``meta.json`` updated, the folder
        closed. ``done`` is set at its end, also when :meth:`close` gave up waiting before (then the recording is
        finished late: the note that it was not is taken back, :func:`recording_unfinished` says no again and the
        late-finish listeners are told)."""
        late = False
        try:
            try:
                self._thread.join()
                self._progress += 1
                s = self.summary()
                if self.stop_info is not None:  # the frames, IMU samples and events refused after the stop are known
                    self.writer.update_meta(recording_stopped={**self.stop_info, "frames_refused": self.n_refused,
                                                               "imu_refused": self.n_imu_refused,
                                                               "events_refused": self.n_events_refused})
                self.writer.update_meta(n_imu=s["n_imu"], n_events=s["n_events"],
                                        duration_s=round(s["duration_s"], 4), **meta)
                self._progress += 1
                try:
                    self.writer.close()
                except Exception as e:  # a failed frame write, reported in the summary
                    if self.error is None:
                        self.error = e
            except Exception as e:  # noqa: BLE001  (not the writer's own steps: said, and the files closed all the same)
                log.exception("closing the recording %s failed", self.path)
                if self.error is None:
                    self.error = e
                with contextlib.suppress(Exception):
                    self.writer.close()
            with self._note_lock:
                self._finished = True
                late = self.unfinished is not None
                if late:
                    self.unfinished = None  # it is finished after all
                    if self._note_written:  # meta.json said it was not: written again without the note
                        try:
                            self.writer.save_meta()
                        except Exception as e:  # noqa: BLE001  (logged: the note stays in meta.json)
                            log.error("recording %s: meta.json could not be written again: %s", self.path, e)
            if late:
                log.warning("recording %s: finished after all, after its close had stopped waiting; meta.json is "
                            "complete", self.path)
            s = self.summary()  # with every failed frame write counted (the writer knows them all once closed)
            log.info("recording %s: %d frames, %d IMU samples, %.1f s", self.path, s["n_frames"], s["n_imu"],
                     s["duration_s"])
        except Exception:  # noqa: BLE001  (a daemon thread: logged, close() reports what it knows)
            log.exception("closing the recording %s failed", self.path)
        finally:
            if late:
                _mark_unfinished(self.path, False)
                _tell_late_finish(self.path, self.summary())
            done.set()

    def _give_up(self, meta: dict) -> None:
        """:meth:`close` stopped waiting: say so (log, summary, :func:`recording_unfinished`) and note it in
        ``meta.json`` from another thread (the writer's own thread is stuck; the note is written beside it, never
        through its locks), with the counts known now."""
        text = (f"Recording not finished: the drive did not answer for {float(RECORDER_CLOSE_TIMEOUT_S):.0f} s, so its "
                "last frames may be missing (the frames written before are kept). Check that the drive is plugged in "
                "and awake before the next scan.")
        info = {"why": "the writer did not finish", "text": text, "waited_s": float(RECORDER_CLOSE_TIMEOUT_S),
                "frames_put": int(self._n_put), "frames_handed": int(self.writer.n_handed),
                "frames_written": int(self.writer.n_writes_done), "pid": os.getpid()}
        s = self.summary()
        counts = {"n_frames": int(self.writer.n_handed), "n_imu": int(s["n_imu"]), "n_events": int(s["n_events"]),
                  "duration_s": round(float(s["duration_s"]), 4)}
        with self._note_lock:
            if self._finished:  # it finished just now
                return
            self.unfinished = text
            _mark_unfinished(self.path, True)
        log.error("recording %s: %s The writer thread is still waiting for the drive.", self.path, text)

        def note() -> None:
            with self._note_lock:
                if self._finished:
                    return
                try:
                    self.writer.save_meta(**{**counts, **meta, "incomplete": True, "writer_unfinished": info})
                    self._note_written = True
                except Exception as e:  # noqa: BLE001  (the drive does not take it either: the summary says it)
                    log.error("recording %s: meta.json could not say the recording is not finished: %s", self.path, e)

        threading.Thread(target=note, name="ohs-recorder-note", daemon=True).start()


# --------------------------------------------------------------------------- results
@dataclass
class ViewResult:
    """A display-oriented processing result (preview, idle views). Images are at the processed scale."""

    left: np.ndarray
    right: np.ndarray | None = None
    rectified: bool = False
    depth: np.ndarray | None = None
    lines: Any = None  # ohs.vision.laser.LaserLines in ``left`` pixel coordinates
    info: dict = field(default_factory=dict)


@dataclass
class Processed:
    """Latest output of the processing thread."""

    frame: StereoFrame
    value: Any  # ViewResult, the pipeline's FrameResult, or a capture-specific result
    active: bool  # True: processor.process(); False: processor.idle()
    proc_ms: float
    seq: int


@dataclass
class SessionResult:
    recording: Path | None = None
    n_frames: int = 0
    duration_s: float = 0.0
    interrupted: bool = False
    aborted: bool = False
    error: str | None = None
    reason: str = ""
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- the engine
class LiveSession:
    """Camera + Pico + recorder + processing threads with a window or a headless status loop.

    Subclasses override the hooks: :meth:`make_processor`, :meth:`processing_active`,
    :meth:`on_start`, :meth:`on_action` (SPACE or trigger), :meth:`on_key`, :meth:`on_quit`,
    :meth:`on_limit`, :meth:`on_end_of_stream`, :meth:`tick`, :meth:`observe`, :meth:`render` and
    :meth:`status_text`. Hooks run on the main thread, except :meth:`observe` (processing thread).
    """

    title = "OpenHandScan"
    record_imu = True  # start the Pico's IMU stream when it has one
    require_calib_size = False  # the camera must deliver calib.stereo.image_size (rectifying sessions)
    status_period = 1.0
    keys_help = "SPACE/trigger: start/stop   q/ESC: quit"

    def __init__(self, cfg: Any, camera: Any, *, pico: Pico | None = None, calib: ScannerCalibration | None = None,
                 gui: bool = True, echo: Echo = print, max_frames: int | None = None,
                 max_seconds: float | None = None, pico_optional: bool = False) -> None:
        self.cfg = cfg
        self.camera = camera
        self.replay = isinstance(camera, ReplayCamera)
        self.pico = None if self.replay else pico
        self.pico_optional = bool(pico_optional)  # continue without the Pico if it cannot be opened
        self.calib = calib
        self.gui = bool(gui)
        self.echo = echo
        self.max_frames = None if max_frames is None else int(max_frames)
        self.max_seconds = None if max_seconds is None else float(max_seconds)
        self.result = SessionResult()
        self.camera_info: dict = {}
        self.pico_hello: dict | None = None
        self.imu_live = False
        self.levels: tuple[float, float, float] = (0.0, 0.0, 0.0)  # intended emitter levels
        self.exposure: float | None = getattr(getattr(cfg, "camera", None), "exposure", None)
        self.swap_lr = False
        # threads and shared state
        self._stop = threading.Event()
        self._done = False
        self._actions: queue.Queue = queue.Queue()
        self._rec_lock = threading.Lock()
        self._rec: Recorder | None = None
        self._rec_stop_posted: Recorder | None = None  # the recorder whose stop at its budget was told to the main thread
        self._rec_fail_posted: Recorder | None = None  # the recorder whose failed frame writes were told (once)
        self._continuous = False
        self._n_recorded = 0
        self._rec_t0: float | None = None
        self._proc_slot = LatestSlot()
        self._processor: Any = None
        self._proc_ready = threading.Event()
        self._proc_error: BaseException | None = None
        self._proc_reset = threading.Event()
        self._proc_disabled = False
        self._result: Processed | None = None
        self._proc_seq = 0
        self._imu_lock = threading.Lock()
        self._imu_pending: list[ImuSample] = []
        self._imu_recent: collections.deque = collections.deque(maxlen=4096)
        self.last_imu: ImuSample | None = None
        self._threads: dict[str, threading.Thread] = {}
        self._window: Window | None = None
        self._flash: tuple[str, float] | None = None
        self._replay_imu: dict | None = None
        self._replay_imu_pos = 0
        self._replay_events: list[Event] = []
        self._replay_ev_pos = 0
        self._last_frame_t: float | None = None
        self._last_frame_wall: float | None = None
        self._last_index: int | None = None
        self._size_checked = False
        self._t_start = time.perf_counter()
        # statistics
        self.cam_rate = _Rate()
        self.proc_rate = _Rate()
        self.n_frames_read = 0
        self.n_index_gaps = 0
        self.n_processed = 0
        self.n_proc_errors = 0
        self.n_imu = 0

    # ------------------------------------------------------------------ hooks (main thread)
    def make_processor(self) -> Any:
        """Object with ``start/idle/process/add_imu/reset/close`` (all called in ``ohs-process``), or None."""
        return None

    def processing_active(self) -> bool:
        return True

    def on_start(self) -> None:
        pass

    def on_action(self, source: str) -> None:
        pass

    def on_key(self, key: int) -> bool:
        return False

    def on_quit(self, reason: str) -> None:
        self.finish(f"quit ({reason})")

    def on_limit(self, reason: str) -> None:
        self.finish(reason)

    def on_end_of_stream(self) -> None:
        self.finish("end of the replayed recording")

    def tick(self) -> None:
        pass

    def observe(self, value: Any, active: bool) -> None:
        """Called in the processing thread after each result (keep it cheap)."""

    def render(self, proc: Processed | None) -> np.ndarray | None:
        if proc is None:
            return waiting_image()
        v = proc.value
        img = gray_to_bgr(getattr(v, "left", proc.frame.left))
        draw_hud(img, [(self.title, WHITE)])
        return img

    def status_text(self) -> str:
        return f"camera {self.cam_rate.value(time.perf_counter()):.1f} fps, {self.n_frames_read} frames"

    # ------------------------------------------------------------------ public helpers (main thread)
    @property
    def recording(self) -> bool:
        return self._rec is not None and self._continuous

    @property
    def n_recorded(self) -> int:
        return self._n_recorded

    @property
    def recording_elapsed(self) -> float:
        return 0.0 if self._rec_t0 is None else time.perf_counter() - self._rec_t0

    def flash(self, msg: str, seconds: float = 4.0) -> None:
        """Short message on the HUD (and on the console when headless)."""
        self._flash = (msg, time.perf_counter() + seconds)
        if not self.gui:
            self.echo(msg)
        log.info("%s", msg)

    def flash_text(self) -> str | None:
        f = self._flash
        if f is None or time.perf_counter() > f[1]:
            return None
        return f[0]

    def finish(self, reason: str = "") -> None:
        """End the session: stop any recording (emitters off, recording flushed) and leave the loop."""
        if self._rec is not None:
            self.stop_recording()
        if reason and not self.result.reason:
            self.result.reason = reason
        self._done = True

    def source_name(self) -> str:
        if not self.replay:
            return "camera"
        reader = getattr(self.camera, "reader", None)
        src = getattr(reader, "meta", {}).get("source") if reader is not None else None
        return str(src or "replay")

    def base_meta(self, purpose: str, **extra: Any) -> dict:
        meta: dict[str, Any] = {
            "purpose": purpose,
            "ohs_version": __version__,
            "camera": self.camera_info,
            "pico": self.pico_hello,
            "emitters": list(self.levels),
        }
        if self.replay:
            meta["replay_of"] = str(getattr(self.camera, "path", ""))
        meta.update(extra)
        return meta

    def set_emitters(self, levels: tuple[float, float, float]) -> None:
        self.levels = tuple(float(x) for x in levels)  # type: ignore[assignment]
        if self.pico is None or not self.pico.connected:
            return
        try:
            self.pico.set_emitters(*self.levels)
        except Exception as e:
            self.flash(f"emitters: {e}")
            log.warning("set_emitters failed: %s", e)

    def emitters_off(self) -> None:
        self.levels = (0.0, 0.0, 0.0)
        if self.pico is not None and self.pico.connected:
            try:
                self.pico.all_off()
            except Exception as e:  # the firmware watchdog switches them off 1.5 s later anyway
                log.warning("could not switch the emitters off: %s", e)

    def start_recording(self, path: str | Path, *, meta: dict, calib: ScannerCalibration | None = None,
                        levels: tuple[float, float, float] | None = None, continuous: bool = True) -> Recorder:
        """Open a recording. ``continuous``: every following frame (+ IMU, events) is recorded;
        otherwise only frames passed to :meth:`snapshot`. Emitters go to ``levels`` first."""
        if self._rec is not None:
            raise RuntimeError("already recording")
        if levels is not None:
            self.set_emitters(levels)
            if any(levels) and self.pico is not None:
                time.sleep(0.08)  # let the exposure in flight finish before the first recorded frame
        meta = dict(meta)
        meta["emitters"] = list(self.levels)
        rec = Recorder(path, calib=calib, source=self.source_name(), meta=meta, **recorder_budget(self.cfg))
        now = time.perf_counter()
        with self._rec_lock:
            self._rec = rec
            self._continuous = bool(continuous)
            self._n_recorded = 0
            self._last_index = None  # no gap is counted across two recordings
            history = list(self._imu_recent)  # _on_imu extends it under this lock too
            if continuous and history:  # in the lock: before any newer batch (_on_imu), and not besides it
                t_ref = self._last_frame_t if self._last_frame_t is not None else history[-1].t_host
                rec.put_imu([s for s in history if s.t_host >= t_ref - IMU_HISTORY_S])  # never blocks
        self._rec_t0 = now
        self.result.recording = rec.path
        log.info("recording to %s (%s)", rec.path, "continuous" if continuous else "snapshots")
        return rec

    def snapshot(self, frame: StereoFrame) -> int:
        """Record one frame into a snapshot recording (renumbered 0, 1, 2...). Returns its index."""
        rec = self._rec
        if rec is None:
            raise RuntimeError("no snapshot recording is open")
        with self._rec_lock:
            k = self._n_recorded
            self._n_recorded += 1
        rec.put_frame(StereoFrame(k, frame.t_host, frame.left, frame.right))
        return k

    def stop_recording(self, **meta: Any) -> dict | None:
        """Stop recording: emitters off, queue flushed, folder closed. Returns the recorder summary.

        Ctrl-C is ignored meanwhile (as in the clean-up after Ctrl-C), so it can not cut the recording's close.
        ``result.n_frames`` counts the frames written; those that could not be are ``frames_not_written``."""
        with _sigint_ignored():
            with self._rec_lock:
                rec, self._rec = self._rec, None
                self._continuous = False
            self.emitters_off()
            if rec is None:
                return None
            s = rec.close(**meta)
        self.result.recording = rec.path
        self.result.n_frames = int(s.get("n_written", s["n_frames"]))
        self.result.duration_s = float(s["duration_s"])
        self.result.stats.update(n_imu=s["n_imu"], n_events=s["n_events"], frames_not_written=int(s.get("n_failed", 0)))
        if s["error"]:
            self.result.error = f"recording error: {s['error']}"
        return s

    def change_exposure(self, step: int) -> None:
        backend = str(self.camera_info.get("backend", "")).upper()
        v4l = backend.startswith("V4L")
        cur = self.exposure if self.exposure is not None else (100.0 if v4l else -7.0)
        new = cur * (1.25 ** step) if v4l else cur + step
        new = float(np.clip(new, 1.0, 10000.0)) if v4l else float(np.clip(round(new), -13.0, 0.0))
        try:
            sent = self.camera.set_exposure(new)
        except Exception as e:
            self.flash(f"exposure: {e}")
            return
        if sent is False:  # a camera stuck in grab() did not take it (None: a camera that does not say, as before)
            self.flash("exposure not sent: the camera is busy. Try again in a moment")
            return
        self.exposure = new
        desc = f"{new * 0.1:.1f} ms" if v4l else f"1/{2.0 ** -new:.0f} s"
        note = " (ignored in replay)" if self.replay else ""
        self.flash(f"exposure {new:g} = {desc}{note}; keep it: camera.exposure = {new:g} in the config")

    # ------------------------------------------------------------------ run
    def run(self) -> SessionResult:
        """Open the devices, run until done, always clean up. Returns the :class:`SessionResult`."""
        try:
            self._open()
            self.on_start()
            self._loop()
        except KeyboardInterrupt:
            self.result.interrupted = True
            if not self.result.reason:
                self.result.reason = "interrupted (Ctrl-C)"
        finally:
            self._shutdown()
        self.result.stats.update(frames_read=self.n_frames_read, frames_processed=self.n_processed,
                                 frames_skipped_by_processing=self._proc_slot.dropped,
                                 camera_index_gaps=self.n_index_gaps, processing_errors=self.n_proc_errors)
        return self.result

    def _open(self) -> None:
        self.camera.open()
        self.camera_info = dict(getattr(self.camera, "info", {}) or {})
        if self.pico is not None:
            try:
                self.pico_hello = self.pico.open()
            except Exception as e:
                if not self.pico_optional:
                    raise
                self.echo(f"warning: no Pico ({e}); continuing without emitters, IMU and trigger")
                _safe("closing the Pico", self.pico.close)
                self.pico = None
        if self.pico is not None:
            if self.record_imu and str(self.pico_hello.get("imu", "NONE")).upper() != "NONE":
                self.pico.start_imu()
                self.imu_live = True
        self._processor = self.make_processor()
        if self._processor is not None:
            self._start_thread("ohs-process", self._process_loop)
            if not self._proc_ready.wait(timeout=120.0):
                raise RuntimeError("live processing did not start within 120 s")
            if self._proc_error is not None:
                raise RuntimeError(f"live processing could not start: {self._proc_error}") from self._proc_error
        self._start_thread("ohs-capture", self._capture_loop)
        if self.pico is not None:
            self._start_thread("ohs-pico", self._pico_loop)

    def _start_thread(self, name: str, target: Callable[[], None]) -> None:
        th = threading.Thread(target=target, name=name, daemon=True)
        self._threads[name] = th
        th.start()

    def _join(self, name: str, timeout: float) -> None:
        th = self._threads.get(name)
        if th is not None and th is not threading.current_thread():
            th.join(timeout)
            if th.is_alive():
                log.warning("thread %s did not stop within %.0f s", name, timeout)

    def _shutdown(self) -> None:
        with _sigint_ignored():
            self._stop.set()
            _safe("switching the emitters off", self.emitters_off)
            self._join("ohs-capture", 3.0)
            if self._rec is not None:
                if not self.gui:
                    self.echo("finishing the recording...")
                _safe("closing the recording", self.stop_recording)
            self._join("ohs-pico", 2.0)
            self._join("ohs-process", 15.0)
            if self.pico is not None:
                _safe("closing the Pico", self.pico.close)
            _safe("closing the camera", self.camera.close)
            if self._window is not None:
                _safe("closing the window", self._window.close)

    def _post(self, kind: str, msg: str = "") -> None:
        self._actions.put((kind, msg))

    def _loop(self) -> None:
        window = Window(self.title) if self.gui else None
        self._window = window
        self._t_start = time.perf_counter()
        last_status = time.perf_counter()
        last_render = 0.0
        shown = -1
        while not self._done:
            self._drain_actions()
            if self._done:
                break
            self._generic_tick()
            if self._done:
                break
            self.tick()
            if self._done:
                break
            now = time.perf_counter()
            if window is not None:
                proc = self._result
                seq = proc.seq if proc is not None else -1
                img = None
                if seq != shown or now - last_render > 0.1:
                    img = self.render(proc)
                    shown, last_render = seq, now
                key = window.show(img, wait_ms=5)
                if window.closed:
                    self.on_quit("window closed")
                    break
                if key >= 0:
                    self._handle_key(key)
            else:
                if now - last_status >= self.status_period:
                    self.echo(self.status_text())
                    last_status = now
                time.sleep(0.01)

    def _generic_tick(self) -> None:
        if self.max_seconds is not None and self.recording and self.recording_elapsed >= self.max_seconds:
            self.on_limit(f"{self.max_seconds:g} s recorded")

    def _drain_actions(self) -> None:
        while not self._done:
            try:
                kind, msg = self._actions.get_nowait()
            except queue.Empty:
                return
            if kind == "trigger":
                self.on_action("trigger")
            elif kind == "limit":
                self.on_limit(msg)
            elif kind == "eof":
                self.on_end_of_stream()
            elif kind == "warn":  # said, the session goes on
                self.echo(f"warning: {msg}")
                if self.gui:
                    self.flash(msg, 10.0)
            elif kind in ("error", "pico-lost"):
                text = msg if kind == "error" else (f"Pico disconnected ({msg}). If the lasers are still lit after 2 seconds, "
                                                        "unplug the scanner")
                self.result.error = text
                self.echo(f"error: {text}")
                self.finish(text)

    def _handle_key(self, key: int) -> None:
        if key == ord(" "):
            self.on_action("space")
        elif key in (ord("q"), ord("Q")):
            self.on_quit("q")
        elif key == 27:
            self.on_quit("esc")
        elif key in (ord("+"), ord("=")):
            self.change_exposure(+1)
        elif key in (ord("-"), ord("_")):
            self.change_exposure(-1)
        else:
            self.on_key(key)

    # ------------------------------------------------------------------ threads
    def _capture_loop(self) -> None:
        cam = self.camera
        while not self._stop.is_set():
            try:
                f = cam.read(timeout=0.5)
            except TimeoutError:
                continue
            except EOFError:
                self._post("eof")
                return
            except Exception as e:  # camera died, unreadable replay frame, ...
                if not self._stop.is_set():
                    self._post("error", f"camera: {e}")
                return
            now = time.perf_counter()
            if not self._size_checked:
                self._size_checked = True
                if self.require_calib_size and self.calib is not None:
                    want = tuple(int(x) for x in self.calib.stereo.image_size)
                    if tuple(f.image_size) != want:
                        self._post("error", f"the camera delivers {f.image_size[0]}x{f.image_size[1]} per camera but the "
                                            f"calibration is for {want[0]}x{want[1]}; set camera.width/height to match or recalibrate")
                        return
            self.cam_rate.tick(now)
            if self.swap_lr:
                f = StereoFrame(f.index, f.t_host, f.right, f.left)
            self._last_frame_t, self._last_frame_wall = f.t_host, now
            if self.replay:
                self._feed_replay(f.t_host + REPLAY_IMU_LOOKAHEAD_S)
            with self._rec_lock:
                rec = self._rec if self._continuous else None
                taken = False
                if rec is not None and (self.max_frames is None or self._n_recorded < self.max_frames):
                    if rec.put_frame(f):
                        taken = True
                        self._n_recorded += 1
                        if self.max_frames is not None and self._n_recorded >= self.max_frames:
                            self._post("limit", f"{self.max_frames} frames recorded")
                    elif rec.stopped is not None and rec is not self._rec_stop_posted:
                        self._rec_stop_posted = rec  # the recording stopped at its budget: end the session, say why
                        self._post("error", rec.stopped)
                # frames the camera skipped: only between two frames of the continuous recording, and only from a
                # live camera (a replay gives the indices it was recorded with, gaps and all)
                if taken and not self.replay and self._last_index is not None and f.index > self._last_index + 1:
                    self.n_index_gaps += f.index - self._last_index - 1
                self._last_index = f.index if taken else None
                cur = self._rec  # a snapshot recording too
                if cur is not None and cur is not self._rec_fail_posted and cur.n_failed:
                    self._rec_fail_posted = cur  # frames are not being written: say it once, go on recording
                    self._post("warn", WRITE_FAILED_TEXT)
            if self._processor is not None:
                self._proc_slot.put(f)
            self.n_frames_read += 1

    def _feed_replay(self, t_until: float) -> None:
        reader = getattr(self.camera, "reader", None)
        if reader is None:
            return
        if self._replay_imu is None:
            self._replay_imu = reader.imu_arrays()
            self._replay_events = sorted(reader.events(), key=lambda e: e.t_host)
        a = self._replay_imu
        t = a["t_host"]
        j = int(np.searchsorted(t, t_until, side="right"))
        i = self._replay_imu_pos
        if j > i:
            self._replay_imu_pos = j
            self._on_imu([ImuSample(float(t[k]), float(a["t_device"][k]), a["gyro"][k].copy(), a["accel"][k].copy())
                          for k in range(i, j)])
        while self._replay_ev_pos < len(self._replay_events) and self._replay_events[self._replay_ev_pos].t_host <= t_until:
            self._on_event(self._replay_events[self._replay_ev_pos], control=False)
            self._replay_ev_pos += 1

    def _pico_loop(self) -> None:
        pico = self.pico
        stops_seen = 0  # the count starts at 0 at Pico.open(): a stop before this loop started is told too
        imu_told = False
        while not self._stop.is_set():
            try:
                samples = pico.read_imu() if self.imu_live else []
                events = pico.read_events()
            except Exception:
                log.exception("reading the Pico queues failed")
                samples, events = [], []
            if samples:
                self._on_imu(samples)
            for e in events:
                self._on_event(e, control=True)
            if getattr(pico, "imu_stopped", False) is not True:
                imu_told = False  # running (again): a later stop is told again
            imu_stopped = not imu_told and getattr(pico, "imu_stopped", False) is True
            if imu_stopped or _firmware_stops(pico) != stops_seen:
                # the firmware sends "E imu-read ..." and "L emitters-off ..." one after the other: let both
                # arrive, so that one event is said once
                self._stop.wait(0.1)
                imu_stopped = not imu_told and getattr(pico, "imu_stopped", False) is True
                stops = _firmware_stops(pico)
                log.warning("the control board stopped by itself: emitters off %s (%s), motion sensor stopped %s",
                            stops != stops_seen, getattr(pico, "firmware_stop_reason", None) or "no reason given",
                            imu_stopped)
                if not self._stop.is_set():
                    self._post("warn", firmware_stop_text(stops != stops_seen, imu_stopped,
                                                          getattr(pico, "firmware_stop_reason", None)))
                stops_seen, imu_told = stops, imu_told or imu_stopped
            if not pico.connected:
                if not self._stop.is_set():
                    self._post("pico-lost", str(pico.error or "disconnected"))
                return
            self._stop.wait(0.005)

    def _on_imu(self, samples: list[ImuSample]) -> None:
        self.last_imu = samples[-1]
        self.n_imu += len(samples)
        if self._processor is not None:
            with self._imu_lock:
                self._imu_pending.extend(samples)
                if len(self._imu_pending) > 50000:
                    del self._imu_pending[:-50000]
        with self._rec_lock:  # kept and handed on in one step: start_recording copies the history under this lock
            self._imu_recent.extend(samples)
            if self._rec is not None and self._continuous:
                self._rec.put_imu(samples)

    def _on_event(self, event: Event, control: bool) -> None:
        with self._rec_lock:
            if self._rec is not None and self._continuous:
                self._rec.put_event(event)
        if control and event.kind == "button" and event.value == "down":
            self._post("trigger")

    def _take_imu(self) -> list[ImuSample]:
        with self._imu_lock:
            out, self._imu_pending = self._imu_pending, []
        return out

    def _trim_imu(self, t_min: float) -> None:
        with self._imu_lock:
            if self._imu_pending and self._imu_pending[0].t_host < t_min:
                self._imu_pending = [s for s in self._imu_pending if s.t_host >= t_min]

    def _process_loop(self) -> None:
        proc = self._processor
        try:
            proc.start()
        except BaseException as e:
            log.exception("live processing could not start")
            self._proc_error = e
            self._proc_ready.set()
            return
        self._proc_ready.set()
        consecutive = 0
        try:
            while not self._stop.is_set():
                f = self._proc_slot.take(timeout=0.1)
                if f is None:
                    continue
                if self._proc_reset.is_set():
                    self._proc_reset.clear()
                    try:
                        proc.reset()
                    except Exception:
                        log.exception("resetting the live processor failed")
                active = bool(self.processing_active()) and not self._proc_disabled
                t0 = time.perf_counter()
                try:
                    if active:
                        imu = self._take_imu()
                        if imu:
                            proc.add_imu(imu)
                        value = proc.process(f)
                    else:
                        self._trim_imu(f.t_host - IMU_HISTORY_S)
                        value = proc.idle(f)
                    consecutive = 0
                except Exception as e:
                    consecutive += 1
                    self.n_proc_errors += 1
                    if consecutive == 1:
                        log.exception("live processing failed on frame %d", f.index)
                    if consecutive >= 25 and not self._proc_disabled:
                        self._proc_disabled = True
                        self.flash(f"live processing disabled after repeated errors ({e}); the recording continues", 30)
                    else:
                        self.flash(f"live processing error: {e}")
                    continue
                t1 = time.perf_counter()
                if active:
                    self.n_processed += 1
                self.proc_rate.tick(t1)
                try:
                    self.observe(value, active)
                except Exception:
                    log.exception("observe() failed")
                self._proc_seq += 1
                self._result = Processed(f, value, active, (t1 - t0) * 1e3, self._proc_seq)
        finally:
            try:
                proc.close()
            except Exception:
                log.exception("closing the live processor failed")


# --------------------------------------------------------------------------- processors
class PreviewProcessor:
    """Rectified (with a calibration) or raw view at ``scale``, optional laser lines and depth.

    ``raw``, ``want_lines`` and ``want_depth`` may be toggled from the main thread. Depth needs
    rectified images. Raw-image laser overlays are for focusing and aligning the lasers only.
    """

    def __init__(self, calib: ScannerCalibration | None, scale: float = 0.5, depth_range: tuple[float, float] = (150.0, 450.0),
                 raw: bool = False, lines: bool = False, depth: bool = False) -> None:
        self.calib = calib
        self.scale = float(scale)
        self.depth_range = (float(depth_range[0]), float(depth_range[1]))
        self.raw = bool(raw) or calib is None
        self.want_lines = bool(lines)
        self.want_depth = bool(depth)
        self._rect = None
        self._depth = None
        self._lp = None

    def start(self) -> None:
        from ohs.vision.laser import LaserParams, lines_per_family
        from ohs.vision.rectify import Rectifier

        if self.calib is not None:
            self._rect = Rectifier(self.calib.stereo, self.scale)
        self._lp = LaserParams().scaled(self.scale)
        n = lines_per_family((self.calib.lasers or {}) if self.calib is not None else ())
        if n != self._lp.lines_per_family:  # four lasers: two lines of each family
            self._lp = replace(self._lp, lines_per_family=n)

    def idle(self, frame: StereoFrame) -> ViewResult:
        return self.process(frame)

    def process(self, frame: StereoFrame) -> ViewResult:
        from ohs.vision.laser import extract_laser_lines

        rectified = self._rect is not None and not self.raw
        if rectified:
            left, right = self._rect.rectify(frame.left, frame.right)
        else:
            left, right = _scale_image(frame.left, self.scale), _scale_image(frame.right, self.scale)
        lines = extract_laser_lines(left, self._lp) if self.want_lines else None
        depth = None
        if self.want_depth and rectified:
            if self._depth is None:
                from ohs.vision.depth import DepthEstimator, DepthParams

                self._depth = DepthEstimator(self._rect.K, self._rect.baseline,
                                             DepthParams(min_depth_mm=self.depth_range[0], max_depth_mm=self.depth_range[1]))
            depth = self._depth.compute(left, right)
        return ViewResult(left, right, rectified, depth, lines)

    def add_imu(self, samples: list[ImuSample]) -> None:
        pass

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self._depth = None


def _pipeline_module() -> Any:
    """``ohs.app.pipeline``, imported lazily (through ``sys.modules``, so tests can stub it)."""
    import importlib

    return importlib.import_module("ohs.app.pipeline")


class PipelineProcessor:
    """The live ``FramePipeline`` (``ohs.app.pipeline``) at ``cfg.live.scale``.

    Created, used and closed in the processing thread. ``idle`` (before the scan starts) only
    rectifies the left image for the display.
    """

    def __init__(self, calib: ScannerCalibration, cfg: Any, mode: str = "markerless", use_imu: bool = True,
                 use_lasers: bool = True) -> None:
        self.calib = calib
        self.cfg = cfg
        self.mode = mode
        self.use_imu = bool(use_imu)
        self.use_lasers = bool(use_lasers)
        self.pipeline: Any = None
        self._rect = None

    def params(self) -> Any:
        """Live ``PipelineParams``: the pipeline's per-resolution defaults with the configured
        depth range, voxel size (unless "auto") and tag size."""
        import dataclasses

        pl = _pipeline_module()
        from ohs.track.markerless import LIVE_RELOCK, LIVE_WEAK_VIEW, FusionParams
        from ohs.track.markers import MarkerParams
        from ohs.vision.depth import DepthParams

        live = self.cfg.live
        width = int(round(self.calib.stereo.image_size[0] * float(live.scale)))
        s_eff = pl.effective_scale(width) if hasattr(pl, "effective_scale") else float(live.scale)
        depth = pl.default_depth_params(s_eff) if hasattr(pl, "default_depth_params") else DepthParams()
        depth = dataclasses.replace(depth, min_depth_mm=float(live.depth_min_mm), max_depth_mm=float(live.depth_max_mm))
        # the live scan's relocalisation and weak-view gate (ohs.track.markerless, "A relocalisation it can stand
        # behind", "A view too weak to hold the position": the gate on the GPU tracking model only); Make mesh keeps
        # the defaults. Without a voxel size this is what the pipeline picks for fusion=None, plus the live values
        if live.voxel_mm is not None:
            fusion = FusionParams(voxel_mm=float(live.voxel_mm))
        else:
            fusion = pl.default_fusion_params(s_eff) if hasattr(pl, "default_fusion_params") else FusionParams()
        fusion = dataclasses.replace(fusion, **LIVE_RELOCK, **LIVE_WEAK_VIEW)
        return pl.PipelineParams(
            mode=self.mode,
            scale=float(live.scale),
            use_imu=self.use_imu,
            use_lasers=self.use_lasers,
            integrate_depth=True,
            depth=depth,
            fusion=fusion,
            markers=MarkerParams(tag_mm=float(self.cfg.markers.tag_mm)),
            recon="open3d",  # the live preview: rewind re-fuses keyframes; the confidence TSDF is for the final mesh
        )

    def start(self) -> None:
        from ohs.vision.rectify import Rectifier

        self._rect = Rectifier(self.calib.stereo, float(self.cfg.live.scale))
        self.pipeline = _pipeline_module().FramePipeline(self.calib, self.params())

    def idle(self, frame: StereoFrame) -> ViewResult:
        return ViewResult(self._rect.rectify_left(frame.left), rectified=True)

    def add_imu(self, samples: list[ImuSample]) -> None:
        self.pipeline.add_imu(samples)

    def process(self, frame: StereoFrame) -> Any:
        return self.pipeline.process(frame)

    def reset(self) -> None:
        self.pipeline.reset()

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.close()


def _display_gray(value: Any, frame: StereoFrame, scale: float) -> np.ndarray:
    for name in ("left_r", "left"):
        img = getattr(value, name, None)
        if isinstance(img, np.ndarray) and img.ndim >= 2:
            return img
    return _scale_image(frame.left, scale)


def _laser_count(value: Any) -> int:
    pts = getattr(value, "laser_points", None)
    if not pts:
        return 0
    try:
        return int(sum(len(p) for p in pts.values()))
    except (AttributeError, TypeError):
        return 0


# --------------------------------------------------------------------------- preview
class PreviewSession(LiveSession):
    """``ohs preview``: live raw or rectified view, laser overlay, depth, emitter keys, exposure, swap."""

    title = "OpenHandScan preview"
    keys_help = "1/2/3 lasers+dots  +/- exposure  s swap L/R  l lines  d depth  r raw/rect  g guides  SPACE all  q quit"

    def __init__(self, cfg: Any, camera: Any, *, raw: bool = False, depth: bool = False, lines: bool = True, **kw: Any) -> None:
        super().__init__(cfg, camera, **kw)
        self.start_raw, self.start_depth, self.start_lines = raw, depth, lines
        self.guides = False
        scan = cfg.emitters.levels("scan")
        self.on_levels = tuple(x if x > 0 else 100.0 for x in scan)
        self.on_state = [False, False, False]
        self.proc: PreviewProcessor | None = None

    def make_processor(self) -> PreviewProcessor:
        live = self.cfg.live
        self.proc = PreviewProcessor(self.calib, live.scale, (live.depth_min_mm, live.depth_max_mm),
                                     raw=self.start_raw, lines=self.start_lines, depth=self.start_depth)
        return self.proc

    def on_start(self) -> None:
        mode = "raw" if self.proc.raw else "rectified"
        self.echo(f"Preview ({mode}). Keys: {self.keys_help}")
        if self.calib is None:
            self.echo("No calibration found: showing raw images (depth needs `ohs calibrate stereo`).")

    def _apply_emitters(self) -> None:
        if self.pico is None:
            self.flash("no Pico connected: emitters unavailable")
            return
        self.set_emitters(tuple(lv if on else 0.0 for lv, on in zip(self.on_levels, self.on_state)))
        self.flash(emitter_text(self.levels, True))

    def on_action(self, source: str) -> None:
        self.on_state = [not any(self.on_state)] * 3
        self._apply_emitters()

    def on_key(self, key: int) -> bool:
        p = self.proc
        if key in (ord("1"), ord("2"), ord("3")):
            i = key - ord("1")
            self.on_state[i] = not self.on_state[i]
            self._apply_emitters()
        elif key in (ord("s"), ord("S")):
            self.swap_lr = not self.swap_lr
            keep = str(not bool(getattr(self.cfg.camera, "swap_lr", False))).lower()  # the opposite of the setting
            self.flash(f"left/right swapped: if depth now works, set camera.swap_lr = {keep} in the config"
                       if self.swap_lr else "left/right as delivered by the camera")
        elif key in (ord("d"), ord("D")):
            if p.raw:
                self.flash("depth needs rectified images (a stereo calibration; key r)")
            else:
                p.want_depth = not p.want_depth
        elif key in (ord("l"), ord("L")):
            p.want_lines = not p.want_lines
        elif key in (ord("r"), ord("R")):
            if self.calib is None:
                self.flash("no calibration: only raw images are available")
            else:
                p.raw = not p.raw
        elif key in (ord("g"), ord("G")):
            self.guides = not self.guides
        else:
            return False
        return True

    def tick(self) -> None:
        if self.max_frames is not None and self.n_frames_read >= self.max_frames:
            self.finish(f"{self.max_frames} frames shown")

    def render(self, proc: Processed | None) -> np.ndarray | None:
        if proc is None:
            return waiting_image()
        v: ViewResult = proc.value
        left = gray_to_bgr(v.left)
        if v.lines is not None:
            from ohs.vision.laser import draw_overlay

            left = draw_overlay(v.left, v.lines, 1)
        if v.depth is not None:
            right = depth_to_bgr(v.depth, *self.proc.depth_range)
        elif v.right is not None:
            right = gray_to_bgr(v.right)
        else:
            right = None
        img = fit_width(side_by_side(left, right) if right is not None else left, 1280)
        if self.guides:  # rectified: matching features share a row; raw or rectified: laser roll alignment
            for y in range(20, img.shape[0], 40):
                cv2.line(img, (0, y), (img.shape[1] - 1, y), CYAN, 1)
            for x in range(20, img.shape[1], 40):
                cv2.line(img, (x, 0), (x, img.shape[0] - 1), CYAN, 1)
        now = time.perf_counter()
        n_lines = "" if v.lines is None else f"  lines V{len(v.lines.vertical)} H{len(v.lines.horizontal)}"
        hud = [
            (f"PREVIEW {'rectified' if v.rectified else 'raw'}{'  L/R SWAPPED' if self.swap_lr else ''}", YELLOW if self.swap_lr else WHITE),
            (f"camera {self.cam_rate.value(now):.1f} fps  view {self.proc_rate.value(now):.1f} fps  "
             f"exposure {'camera default' if self.exposure is None else f'{self.exposure:g}'}{n_lines}", WHITE),
            (emitter_text(self.levels, self.pico is not None), WHITE),
        ]
        bottom = [(self.keys_help, GREY)]
        msg = self.flash_text()
        if msg:
            bottom.insert(0, (msg, YELLOW))
        draw_hud(img, hud, bottom)
        return img

    def status_text(self) -> str:
        now = time.perf_counter()
        return (f"preview: camera {self.cam_rate.value(now):.1f} fps, {self.n_frames_read} frames, "
                f"{emitter_text(self.levels, self.pico is not None)}")


# --------------------------------------------------------------------------- record / scan
class RecordSession(LiveSession):
    """``ohs record``: one raw recording; the trigger or SPACE starts it and stops it."""

    title = "OpenHandScan record"
    purpose = "record"

    def __init__(self, cfg: Any, camera: Any, out_dir: str | Path, *, levels: tuple[float, float, float],
                 start_now: bool = False, meta: dict | None = None, **kw: Any) -> None:
        super().__init__(cfg, camera, **kw)
        self.out_dir = Path(out_dir)
        self.rec_levels = tuple(float(x) for x in levels)
        self.start_now = bool(start_now)
        self.extra_meta = dict(meta or {})
        self.state = "armed"  # armed -> recording -> done
        self.keys_help = "SPACE/trigger: start/stop   +/- exposure   q/ESC: stop and quit"

    def make_processor(self) -> Any:
        live = self.cfg.live
        return PreviewProcessor(self.calib, live.scale, (live.depth_min_mm, live.depth_max_mm))

    def processing_active(self) -> bool:
        return False  # display only

    def auto_start(self) -> bool:
        return self.start_now or self.replay or (not self.gui and self.pico is None)

    def on_start(self) -> None:
        if self.auto_start():
            self.begin()
        else:
            how = "the trigger or SPACE" if self.gui else "the trigger"
            self.echo(f"Ready. Press {how} to start recording, again to stop.")

    def recording_meta(self) -> dict:
        return self.base_meta(self.purpose, **self.extra_meta)

    def begin(self) -> None:
        self.start_recording(self.out_dir, meta=self.recording_meta(), calib=self.calib, levels=self.rec_levels)
        self.state = "recording"
        self.echo(f"Recording to {self.out_dir} ...")

    def end(self, reason: str) -> None:
        if self.state == "recording":
            self.stop_recording()
        self.state = "done"
        self.finish(reason)

    def on_action(self, source: str) -> None:
        if self.state == "armed":
            self.begin()
        elif self.state == "recording":
            self.end(f"stopped by {source}")

    def on_limit(self, reason: str) -> None:
        self.end(reason)

    def on_end_of_stream(self) -> None:
        self.end("end of the replayed recording")

    def on_quit(self, reason: str) -> None:
        self.end(f"quit ({reason})")

    def _state_line(self) -> tuple[str, tuple]:
        if self.state == "recording":
            return f"REC {fmt_time(self.recording_elapsed)}  {self.n_recorded} frames", RED
        return "READY: press the trigger or SPACE to start", YELLOW

    def render(self, proc: Processed | None) -> np.ndarray | None:
        if proc is None:
            return waiting_image()
        img = fit_width(gray_to_bgr(_display_gray(proc.value, proc.frame, self.cfg.live.scale)), 960)
        now = time.perf_counter()
        hud = [self._state_line(),
               (f"camera {self.cam_rate.value(now):.1f} fps", WHITE),
               (emitter_text(self.levels, self.pico is not None), WHITE)]
        msg = self.flash_text()
        draw_hud(img, hud, ([(msg, YELLOW)] if msg else []) + [(self.keys_help, GREY)])
        return img

    def status_text(self) -> str:
        now = time.perf_counter()
        state = f"REC {fmt_time(self.recording_elapsed)}, {self.n_recorded} frames" if self.state == "recording" else "ready"
        return f"{self.purpose}: {state}, camera {self.cam_rate.value(now):.1f} fps, {emitter_text(self.levels, self.pico is not None)}"


class ScanSession(RecordSession):
    """``ohs scan``: :class:`RecordSession` plus the live pipeline on the newest frames."""

    title = "OpenHandScan scan"
    purpose = "scan"
    require_calib_size = True

    def __init__(self, cfg: Any, camera: Any, out_dir: str | Path, *, calib: ScannerCalibration, mode: str = "markerless",
                 levels: tuple[float, float, float] | None = None, processor: Any = None, **kw: Any) -> None:
        if levels is None:
            levels = cfg.emitters.scan_levels(mode, live=True)
        super().__init__(cfg, camera, out_dir, levels=levels, calib=calib, **kw)
        self.mode = mode
        self._custom_processor = processor
        self.n_tracked = 0
        self.n_lost = 0
        self.laser_total = 0
        self.last_reason = ""
        self.use_imu = False
        self.use_lasers = bool(calib.lasers)

    def recording_meta(self) -> dict:
        return self.base_meta(self.purpose, mode=self.mode, live_scale=float(self.cfg.live.scale), **self.extra_meta)

    def make_processor(self) -> Any:
        reader = getattr(self.camera, "reader", None) if self.replay else None
        imu_source = self.imu_live or (reader is not None and reader.imu_arrays()["t_host"].size > 0)
        self.use_imu = bool(self.calib.imu is not None and imu_source)
        if self._custom_processor is not None:
            return self._custom_processor
        return PipelineProcessor(self.calib, self.cfg, self.mode, use_imu=self.use_imu, use_lasers=self.use_lasers)

    def processing_active(self) -> bool:
        return self.state == "recording"

    def on_start(self) -> None:
        notes = []
        if self.calib.imu is None:
            notes.append("no IMU calibration: tracking without the gyro prior (run `ohs calibrate imu`)")
        elif not self.use_imu:
            notes.append("no IMU data: tracking without the gyro prior")
        if not self.use_lasers:
            notes.append("no laser planes: no laser points (run `ohs calibrate lasers`)")
        for n in notes:
            self.echo(f"note: {n}")
        super().on_start()

    def begin(self) -> None:
        self._proc_reset.set()
        super().begin()

    def observe(self, value: Any, active: bool) -> None:
        if not active:
            return
        track = getattr(value, "track", None)
        ok = bool(getattr(track, "ok", False))
        if track is not None:
            if ok:
                self.n_tracked += 1
            else:
                self.n_lost += 1
                self.last_reason = str(getattr(track, "info", {}).get("reason", "?"))
        if ok:
            self.laser_total += _laser_count(value)

    def end(self, reason: str) -> None:
        super().end(reason)
        self.result.stats.update(live_tracked=self.n_tracked, live_lost=self.n_lost, live_laser_points=self.laser_total)

    def render(self, proc: Processed | None) -> np.ndarray | None:
        if proc is None:
            return waiting_image()
        v = proc.value
        gray = _display_gray(v, proc.frame, self.cfg.live.scale)
        lines = getattr(v, "lines", None) if proc.active else None
        if lines is not None:
            from ohs.vision.laser import draw_overlay

            img = draw_overlay(gray, lines, 1)
        else:
            img = gray_to_bgr(gray)
        img = fit_width(img, 960)
        depth = getattr(v, "depth", None) if proc.active else None
        if isinstance(depth, np.ndarray) and depth.ndim == 2:
            paste_inset(img, depth_to_bgr(depth, self.cfg.live.depth_min_mm, self.cfg.live.depth_max_mm))
        now = time.perf_counter()
        hud = [self._state_line()]
        track = getattr(v, "track", None) if proc.active else None
        if track is not None:
            if track.ok:
                info = getattr(track, "info", {}) or {}
                tags = info.get("n_tags", info.get("n_markers"))
                hud.append(("TRACKING OK" + (f"  tags {tags}" if tags is not None else ""), GREEN))
            else:
                hud.append((f"TRACKING LOST: {getattr(track, 'info', {}).get('reason', '?')} - move back to scanned areas", RED))
        hud.append((f"{self.mode}  live {self.proc_rate.value(now):.1f} fps  camera {self.cam_rate.value(now):.1f} fps", WHITE))
        if proc.active:
            hud.append((f"laser points {_laser_count(v)}  (total {self.laser_total})", WHITE))
        hud.append((emitter_text(self.levels, self.pico is not None), WHITE))
        msg = self.flash_text()
        draw_hud(img, hud, ([(msg, YELLOW)] if msg else []) + [(self.keys_help, GREY)])
        return img

    def status_text(self) -> str:
        base = super().status_text()
        if self.state != "recording":
            return base
        now = time.perf_counter()
        lost = f", lost {self.n_lost} ({self.last_reason})" if self.n_lost else ""
        return (f"{base}, live {self.proc_rate.value(now):.1f} fps, tracked {self.n_tracked}{lost}, "
                f"laser points {self.laser_total}")


# --------------------------------------------------------------------------- entry points (used by the CLI)
def _devices(cfg: Any, replay: str | Path | None, use_pico: bool) -> tuple[Any, Pico | None]:
    camera = make_camera(cfg, replay)
    pico = make_pico(cfg) if (use_pico and replay is None) else None
    return camera, pico


def run_preview(cfg: Any, *, calib: ScannerCalibration | None = None, replay: str | Path | None = None, use_pico: bool = True,
                gui: bool = True, raw: bool = False, depth: bool = False, max_frames: int | None = None,
                echo: Echo = print) -> SessionResult:
    camera, pico = _devices(cfg, replay, use_pico)
    s = PreviewSession(cfg, camera, pico=pico, calib=calib, gui=gui, echo=echo, raw=raw, depth=depth, max_frames=max_frames,
                       pico_optional=True)
    return s.run()


def run_record(cfg: Any, out_dir: str | Path, *, profile: str = "scan", calib: ScannerCalibration | None = None,
               replay: str | Path | None = None, use_pico: bool = True, gui: bool = True, max_frames: int | None = None,
               max_seconds: float | None = None, start_now: bool = False, echo: Echo = print) -> SessionResult:
    levels = cfg.emitters.levels(profile)
    check_output_dir(out_dir)
    camera, pico = _devices(cfg, replay, use_pico)
    s = RecordSession(cfg, camera, out_dir, levels=levels, start_now=start_now, meta={"profile": profile}, pico=pico,
                      calib=calib, gui=gui, echo=echo, max_frames=max_frames, max_seconds=max_seconds)
    return s.run()


def run_scan(cfg: Any, calib: ScannerCalibration, out_dir: str | Path, *, mode: str = "markerless",
             replay: str | Path | None = None, use_pico: bool = True, gui: bool = True, max_frames: int | None = None,
             max_seconds: float | None = None, start_now: bool = False, calib_source: str | None = None,
             echo: Echo = print) -> SessionResult:
    if mode not in ("markerless", "markers"):
        raise ValueError(f"unknown scan mode {mode!r}")
    check_output_dir(out_dir)
    camera, pico = _devices(cfg, replay, use_pico)
    meta = {"calibration_source": calib_source} if calib_source else {}
    s = ScanSession(cfg, camera, out_dir, calib=calib, mode=mode, start_now=start_now, meta=meta, pico=pico, gui=gui,
                    echo=echo, max_frames=max_frames, max_seconds=max_seconds)
    return s.run()
