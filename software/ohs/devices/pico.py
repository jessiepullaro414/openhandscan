"""Host client for the OpenHandScan Pico firmware (serial protocol: ARCHITECTURE.md section 5A).

The firmware (``firmware/main.py``) drives the emitters, debounces the trigger and streams the
IMU. This module talks to it over USB CDC with ASCII lines.

Threads
-------
* **reader** (``pico-reader``) parses every incoming line: replies are handed to the waiting
  command, ``I`` lines go to the IMU queue, ``B`` (trigger) and ``C`` (IMU chip temperature,
  firmware 1.1+) lines to the event queue, ``E``/``L`` are logged.
  The ``OK IMU`` scale factors are taken by the reader itself, so samples that follow the reply
  immediately are already converted correctly.
* **maintenance** (``pico-maint``) sends ``HB`` every ``heartbeat_s`` while any emitter is
  non-zero (the firmware turns emitters off 1.5 s after the last host line), with no fast heartbeat after an off
  whose reply was lost, until an EMIT succeeds (the lost off is left to that watchdog), ``HB`` at least every
  ``IDLE_HEARTBEAT_S`` (3 s) while everything is off (firmware 1.4.0 lights a test light on a trigger
  press after 10 s without a host line), and re-syncs the clock every ``resync_s``.

Commands are request/reply with one outstanding command at a time. A firmware ``E`` line that
names the pending command (``E EMIT bad args``, ``E unknown FOO``) raises :class:`PicoError`.
Timeouts raise ``TimeoutError``. A lost connection (read/write error, unplugged cable) is logged,
marks the client disconnected and makes every later command raise ``ConnectionError``. A waiting
command is woken immediately, so nothing hangs.

Clock model
-----------
``sync_clock`` sends ``TIME`` n times and keeps the reply with the smallest round-trip time
(RTT). Its device time is paired with the midpoint of the request/reply host times, so the error
is at most RTT/2. Sync points feed a linear model ``t_host = a * t_dev + b`` (weighted least
squares over the last 64 points, weight 1/sigma^2 with sigma = RTT/(2*sqrt(3)), plus a Gaussian
prior ``a ~ N(1, drift_prior_ppm)``). That follows the crystal drift between host and Pico (tens
of ppm) without letting a short baseline produce a wild slope. A point that is off by more than
``max(2 ms, 2*RTT)``, or a device clock going backwards (firmware reboot), restarts the model.
IMU samples and button events are converted when they are *drained* (``read_imu``/``read_events``),
so they use the newest model.

Transport
---------
``Pico(params, transport=...)`` accepts any serial-like object with ``read(n) -> bytes`` (blocking
for at most its own timeout), ``write(bytes)`` and ``close()``; ``in_waiting`` and
``reset_input_buffer()`` are used when present. Without a transport, :meth:`Pico.open` opens a
pyserial port (``params.port`` or :func:`find_pico_port`) and closes it again in :meth:`Pico.close`.
An injected transport is never closed by ``Pico``: the caller owns it.
The reader calls ``read()`` only for the bytes ``in_waiting`` reports (pyserial's waiting ``read()`` is
several ctypes calls, each giving up the interpreter lock, which busy threads then hold for whole Windows
timer ticks); otherwise it looks again at once while a reply is due, else after about 2 ms or when the
next line goes out. A transport without ``in_waiting`` gets ``read(1)``.
While ``Pico`` holds a pyserial port of its own open, the process runs with a 1 ms Windows timer
(``timeBeginPeriod``, asked to be kept while the window is hidden) and a switch interval of at most 1 ms
(counted over open boards, undone on close, a failed open or a lost link), and the port is asked for a
64 KiB receive queue (the send queue stays 4 KiB).

A channel per laser
-------------------
The 4-laser build wires each laser to its own channel (firmware 1.2.0: ``EMIT v h d v2 h2``).
:meth:`Pico.set_emitters` still takes the three levels the app works with (vertical lasers,
horizontal lasers, dots) and turns them into the five channel levels with ``laser_scales`` (each
laser's brightness as a share of its family's level: first vertical, first horizontal, second
vertical, second horizontal; ``[lasers] brightness``) and ``only`` (the lasers to light, e.g. one at
a time for the laser calibration). While the second lasers would follow the first ones anyway, the
three-level ``EMIT`` goes out, exactly as before, so a 2-laser build and older firmware see no
change. Firmware before 1.2.0 cannot set the second lasers on their own: their scales are then
ignored (with one warning) and ``only`` raises :class:`PicoError`.
``laser_families`` says whose level drives each channel (``[lasers] channels``, a laser on another
wire than its name gives: ``LasersConfig.channel_families``): (V, H, V2, H2), 0 the vertical
level, 1 the horizontal one; (0, 1, 0, 1) by default, exactly as before. Firmware before 1.2.0
cannot follow a wiring that drives a channel with the other family's level: any request that lights
a laser then raises :class:`PicoError` and nothing is sent (all off, and the dots alone, still go out).

The dots and the lasers in turn
-------------------------------
Firmware 1.3.0 can switch the emitters on its own clock so that the camera takes one frame with the
dots only and the next with the lasers only (``ALT``). There is no wire between camera and Pico: the
Pico keeps the camera's frame period by itself, and the PC steers its phase (``ALTN``) and period
(``ALTP``) from what the pictures show. :meth:`Pico.start_alternating`,
:meth:`Pico.nudge_alternating`, :meth:`Pico.set_alternating_period` and :meth:`Pico.stop_alternating`
send those commands; each answer gives a cycle start, which comes back as an :class:`AltSchedule` in
both device and host time (through the clock model). The heartbeat keeps running while the switching
runs, even with every level at 0. Older firmware raises :class:`PicoError`. This is an API only: the
app, the recorder and the settings do not use it yet.

Deviations from ARCHITECTURE.md: none in the contract API. Extras are ``PicoParams.resync_s``,
``sync_samples``, ``timeout_s`` and ``drift_prior_ppm``; ``Pico.status()``,
``device_to_host()``, the switching in turn (above), and the ``hello``, ``connected``, ``emitters``, ``channels``, ``laser_scales``,
``laser_families``, ``lit_only``, ``per_laser``, ``imu_scales``,
``clock_model``, ``temperature_c`` and ``stats`` properties; ``PicoError``; ``read_events()``
also returns ``temperature`` events. The firmware already sends unwrapped
64-bit ``t_us`` values (see firmware/main.py), so the host does not unwrap them.
"""
from __future__ import annotations

import collections
import ctypes
import logging
import math
import queue
import sys
import threading
import time
from typing import Any, Callable, NamedTuple

import numpy as np

from ohs.devices.params import PicoParams
from ohs.types import Event, ImuSample

__all__ = ["PicoParams", "Pico", "PicoError", "AltSchedule", "find_pico_port"]

log = logging.getLogger(__name__)

RPI_USB_VID = 0x2E8A
ESPRESSIF_USB_VID = 0x303A  # the ESP32 variant (same firmware, native USB)
MICROPYTHON_USB_PID = 0x0005
_IMU_QUEUE_MAX = 1 << 16  # ~80 s at 833 Hz; the oldest samples are dropped (and counted) beyond
_EVENT_QUEUE_MAX = 1024
# While connected with every emitter off and no switching in turn, a line at least this often: firmware 1.4.0
# lights its test light on a trigger press when no program has talked to it for 10 s, and a connected app must
# never be taken for absent. Below those 10 s (the 5 s clock re-sync is there too), but above the firmware's
# 1.5 s watchdog: a board lit behind the app's back (an EMIT whose reply was missed) still goes dark between
# two idle lines.
IDLE_HEARTBEAT_S = 3.0
_STAT_KEYS = ("lines", "imu", "imu_gaps", "imu_dropped", "imu_unscaled", "events", "temps", "errors", "unparsed",
              "syncs", "emitters_off")


class PicoError(RuntimeError):
    """The firmware answered a command with an ``E ...`` error line."""


class WiringFirmwareError(PicoError):
    """Nothing was sent: the settings choose each laser's wire (``laser_wired``), and the firmware
    (before 1.2.0) drives each pair of lasers together, so it would light other wires than the chosen
    ones. ``version``: the firmware's."""

    def __init__(self, version: str) -> None:
        super().__init__(f"firmware {version or '?'} drives each pair of lasers together, so it cannot follow the "
                         "laser wiring in the settings; update it to 1.2.0 or later (firmware/main.py), or clear the "
                         "wiring")
        self.version = version or "?"


_IDLE_POLL_S = 0.002  # the reader's look at ``in_waiting`` while nothing has come
_REPLY_POLL_S = 0.02  # for this long after a command, while its reply is due, the reader looks without pause
_RX_QUEUE_BYTES = 65536  # the receive queue asked of a real port (the Windows driver's default is 4 KiB)
_TX_QUEUE_BYTES = 4096  # the send queue stays at the driver's usual size
_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS ProcessPowerThrottling
_IGNORE_TIMER_RESOLUTION = 0x4  # PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION


class _PowerThrottlingState(ctypes.Structure):
    """PROCESS_POWER_THROTTLING_STATE: three ULONGs."""

    _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]


class _FineTiming:
    """A 1 ms Windows timer and a switch interval of at most 1 ms while real boards are open.

    With busy threads, each re-take of the interpreter lock after a ctypes call (pyserial) waits whole
    timer ticks (15.6 ms by default). Counted: the first :meth:`begin` sets both, the last :meth:`end`
    undoes them. Never raises; a failure is logged at debug and ignored.

    Windows 11 may ignore a process's timer request while its window is minimised or covered, so
    :meth:`begin` also asks (``SetProcessInformation``, ``ProcessPowerThrottling``) that it be kept,
    and the last :meth:`end` hands that choice back to the system."""

    def __init__(self, winmm: Any | None = None, kernel32: Any | None = None) -> None:
        self._winmm = winmm
        self._kernel32 = kernel32
        self._lock = threading.Lock()
        self._count = 0
        self._period_set = False
        self._throttling_set = False
        self._saved_interval: float | None = None
        self._our_interval: float | None = None

    def _get_winmm(self) -> Any | None:
        if self._winmm is None and sys.platform == "win32":
            self._winmm = ctypes.windll.winmm
        return self._winmm

    def _get_kernel32(self) -> Any | None:
        if self._kernel32 is None and sys.platform == "win32":
            k = ctypes.WinDLL("kernel32", use_last_error=True)  # an own copy: its argtypes are ours alone
            k.GetCurrentProcess.argtypes = []
            k.GetCurrentProcess.restype = ctypes.c_void_p  # HANDLE, pointer-sized
            k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                ctypes.POINTER(_PowerThrottlingState), ctypes.c_uint32]
            k.SetProcessInformation.restype = ctypes.c_int  # BOOL
            self._kernel32 = k
        return self._kernel32

    def _set_throttling(self, control_mask: int) -> bool:
        """``SetProcessInformation(ProcessPowerThrottling)`` with this control mask (state mask 0)."""
        k = self._get_kernel32()
        if k is None:
            return False
        state = _PowerThrottlingState(1, control_mask, 0)
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(state),
                                            ctypes.sizeof(state)))

    def begin(self) -> None:
        with self._lock:
            self._count += 1
            if self._count != 1:
                return
            winmm = None
            try:
                winmm = self._get_winmm()
                if winmm is not None:
                    result = winmm.timeBeginPeriod(1)
                    self._period_set = result == 0  # TIMERR_NOERROR; a refusal must not be ended later
                    if not self._period_set:
                        log.debug("timeBeginPeriod(1) refused (%s)", result)
            except Exception as e:
                log.debug("could not set a 1 ms timer: %s", e)
            if winmm is not None:
                try:
                    self._throttling_set = self._set_throttling(_IGNORE_TIMER_RESOLUTION)
                    if not self._throttling_set:
                        log.debug("Windows did not take the request to keep the timer while hidden")
                except Exception as e:
                    log.debug("could not ask Windows to keep the timer while hidden: %s", e)
            try:
                keep = sys.getswitchinterval()
                if keep > 0.001:
                    sys.setswitchinterval(0.001)
                    self._saved_interval, self._our_interval = keep, sys.getswitchinterval()
            except Exception as e:
                log.debug("could not shorten the switch interval: %s", e)

    def end(self) -> None:
        with self._lock:
            if self._count <= 0:
                return
            self._count -= 1
            if self._count:
                return
            if self._period_set:
                self._period_set = False
                try:
                    self._winmm.timeEndPeriod(1)
                except Exception as e:
                    log.debug("could not end the 1 ms timer: %s", e)
            if self._throttling_set:
                self._throttling_set = False
                try:
                    self._set_throttling(0)  # back to the system's choice
                except Exception as e:
                    log.debug("could not hand the timer choice back to Windows: %s", e)
            saved, ours = self._saved_interval, self._our_interval
            self._saved_interval = self._our_interval = None
            if saved is not None:
                try:
                    if sys.getswitchinterval() == ours:  # nobody else changed it meanwhile
                        sys.setswitchinterval(saved)
                except Exception as e:
                    log.debug("could not put the switch interval back: %s", e)


_FINE_TIMING = _FineTiming()


# --------------------------------------------------------------------------- clock model
class _ClockModel:
    """``t_host = a * t_dev + b`` from min-RTT sync points (see the module docstring)."""

    def __init__(self, window: int = 64, prior_ppm: float = 100.0) -> None:
        self._pts: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=window)
        self._lam = 1.0 / (max(prior_ppm, 1e-3) * 1e-6) ** 2
        self._lock = threading.Lock()
        self._fit: tuple[float, float, float] | None = None  # (x0, y0, a): t_host = y0 + a (t_dev - x0)

    @property
    def valid(self) -> bool:
        return self._fit is not None

    @property
    def params(self) -> tuple[float, float] | None:
        """``(a, b)`` of ``t_host = a * t_dev + b``, or None before the first sync."""
        fit = self._fit
        if fit is None:
            return None
        x0, y0, a = fit
        return a, y0 - a * x0

    def add(self, t_dev: float, t_host: float, rtt: float) -> None:
        with self._lock:
            if self._fit is not None and self._pts:
                backwards = t_dev < self._pts[-1][0]
                resid = t_host - self._eval(self._fit, t_dev)
                if backwards or abs(resid) > max(2e-3, 2.0 * rtt):
                    log.warning(
                        "Pico clock discontinuity (%s); restarting the clock model",
                        "device time went backwards, firmware rebooted?" if backwards else f"residual {resid * 1e3:.3f} ms",
                    )
                    self._pts.clear()
            sigma = max(rtt, 1e-6) / (2.0 * math.sqrt(3.0))
            self._pts.append((float(t_dev), float(t_host), 1.0 / sigma**2))
            x, y, w = (np.array(c, dtype=np.float64) for c in zip(*self._pts))
            x0 = float(np.sum(w * x) / np.sum(w))
            y0 = float(np.sum(w * y) / np.sum(w))
            dx, dy = x - x0, y - y0
            a = (float(np.sum(w * dx * dy)) + self._lam) / (float(np.sum(w * dx * dx)) + self._lam)
            self._fit = (x0, y0, a)

    @staticmethod
    def _eval(fit: tuple[float, float, float], t_dev: Any) -> Any:
        x0, y0, a = fit
        return y0 + a * (np.asarray(t_dev, dtype=np.float64) - x0)

    def to_host(self, t_dev: Any) -> Any:
        fit = self._fit
        if fit is None:
            raise RuntimeError("Pico clock is not synchronised yet")
        return self._eval(fit, t_dev)


def _drain(dq: collections.deque) -> list:
    out = []
    try:
        while True:
            out.append(dq.popleft())
    except IndexError:
        return out


#: The firmware's laser channels, in ``EMIT`` order after the dots: (first vertical, first
#: horizontal, second vertical, second horizontal) are "v", "h", "v2", "h2".
LASER_CHANNELS = ("v", "h", "v2", "h2")
#: whose level drives each laser channel by default: (V, H, V2, H2), 0 the vertical lasers', 1 the horizontal lasers'
NAMED_FAMILIES = (0, 1, 0, 1)
PER_LASER_FIRMWARE = (1, 2, 0)  # the first firmware with a channel per laser
ALT_FIRMWARE = (1, 3, 0)  # the first firmware that switches the dots and the lasers in turn


class AltSchedule(NamedTuple):
    """Where the windows of the switching in turn fall (firmware 1.3.0, ``ALT``).

    A cycle is two periods: the dots are on for ``dots_us`` from the start of the first, the lasers for
    ``lasers_us`` from the start of the second, and everything is off outside those windows. Cycle
    ``n`` (counted from this one) starts at ``t_device + 2 * n * period_s`` on the Pico's clock, which
    is ``t_host + 2 * n * period_host_s`` on the PC's ``perf_counter`` (as good as the clock sync).
    """

    t_device: float  #: a cycle start, device seconds (to the nanosecond the firmware keeps)
    t_host: float  #: the same moment in host ``perf_counter`` seconds
    period_ns: int  #: one period (half a cycle) on the Pico's clock
    dots_us: int
    lasers_us: int
    period_s: float  #: ``period_ns`` in device seconds
    period_host_s: float  #: the period measured on the host's clock (the clock model's slope)


def _version(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(text).split("."))
    except ValueError:
        return ()


def _whole(value: float, name: str) -> int:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return int(round(v))


def _pct(value: float) -> int:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"emitter level must be finite, got {value!r}")
    return int(round(min(100.0, max(0.0, v))))


# --------------------------------------------------------------------------- client
class Pico:
    """Client for the OpenHandScan Pico firmware. Use as a context manager."""

    def __init__(self, params: PicoParams | None = None, transport: Any | None = None,
                 laser_scales: tuple[float, float, float, float] | None = None) -> None:
        self.params = params or PicoParams()
        self._laser_scales = (1.0, 1.0, 1.0, 1.0)
        if laser_scales is not None:
            self.laser_scales = laser_scales
        self._laser_families: tuple[int, int, int, int] = NAMED_FAMILIES
        self._laser_wired = False  # the settings choose each laser's wire ([lasers] channels)
        self._only: tuple[str, ...] | None = None  # the channels the last confirmed EMIT was limited to
        self._transport = transport
        self._owns_transport = transport is None
        self._port_name: str | None = None if transport is None else "<injected>"
        self._write_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._replies: queue.Queue = queue.Queue()
        self._pending: tuple[str, str] | None = None  # (reply prefix, command word)
        self._imu_q: collections.deque = collections.deque(maxlen=_IMU_QUEUE_MAX)
        self._evt_q: collections.deque = collections.deque(maxlen=_EVENT_QUEUE_MAX)
        self._clock = _ClockModel(prior_ppm=self.params.drift_prior_ppm)
        self._scales: tuple[float, float] | None = None
        self._imu_rate = 0
        self._last_t_imu: int | None = None
        self._temp_c: float | None = None
        self._levels: tuple[int, int, int] = (0, 0, 0)
        self._channels: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
        # an all-off EMIT was sent and no EMIT has succeeded since (it stays True only after an off whose reply was
        # lost): no fast heartbeat after an off whose reply was lost, until an EMIT succeeds, so the firmware's 1.5 s
        # watchdog can switch them off; the idle HB (every 3 s) and an alternating schedule's heartbeats still go out
        self._off_requested = False
        self._stay_dark = False
        self._emit_call_lock = threading.Lock()  # one set_emitters at a time: its flag set, request and clear
        self._warned_old_firmware = False
        self._alt: AltSchedule | None = None
        self._t_tx = 0.0  # perf_counter() of the last line written
        self._stop = threading.Event()
        self._kick = threading.Event()  # set when a line goes out (and on stop): the idle reader looks again
        self._reader: threading.Thread | None = None
        self._maint: threading.Thread | None = None
        self._opened = False
        self._connected = False
        self._error: BaseException | None = None
        self._fine: _FineTiming | None = None  # the finer timing this client holds (own port only)
        self._warned_unsynced = False
        self._stop_reason: str | None = None  # why the firmware last switched the emitters off by itself
        self._imu_stopped = False  # the firmware stopped the IMU stream after a failed read
        self._stats = dict.fromkeys(_STAT_KEYS, 0)
        self.hello: dict = {}
        self.last_error_line: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> dict:
        """Connect, check the firmware (HELLO), switch emitters and IMU off, sync the clock.

        Returns the HELLO info: ``{"firmware", "version", "imu", "port", "raw"}``.
        """
        if self._opened:
            return dict(self.hello)
        if self._transport is None:
            port = self.params.port or find_pico_port()
            if port is None:
                raise ConnectionError("no Pico found (USB VID 0x2E8A, or an ESP32's 0x303A); set PicoParams.port")
            import serial  # pyserial

            self._transport = serial.Serial(port, self.params.baud, timeout=0.05, write_timeout=1.0)
            self._owns_transport = True
            self._port_name = port
            self._fine = _FINE_TIMING
            self._fine.begin()
            set_size = getattr(self._transport, "set_buffer_size", None)
            if callable(set_size):
                try:
                    # tx_size too: pyserial 3.5 would make the send queue as large, and commands would
                    # pile up behind a stalled board instead of the write timing out
                    set_size(rx_size=_RX_QUEUE_BYTES, tx_size=_TX_QUEUE_BYTES)
                except Exception as e:  # a driver may refuse
                    log.debug("the serial driver refused a %d-byte receive queue: %s", _RX_QUEUE_BYTES, e)
        reset = getattr(self._transport, "reset_input_buffer", None)
        if callable(reset):
            try:
                reset()
            except BaseException:
                self._shutdown()  # release a port we opened
                raise
        self._stop.clear()
        _drain(self._imu_q)
        _drain(self._evt_q)
        self._scales, self._imu_rate, self._levels, self._error = None, 0, (0, 0, 0), None
        self._channels = (0, 0, 0, 0, 0)
        self._only = None
        self._off_requested = False
        self._alt = None
        self._temp_c = None
        self._imu_stopped = False
        self._stats["emitters_off"], self._stop_reason = 0, None  # firmware_stops counts from this open
        self._connected = self._opened = True
        self._reader = threading.Thread(target=self._read_loop, name="pico-reader", daemon=True)
        self._reader.start()
        try:
            self._send("")  # terminate any partial line left in the firmware's input buffer
            self.hello = self._handshake()
            self.all_off()
            if self.can_alternate:
                # a switching left running by an earlier session; after all_off, so that stopping it
                # does not light every emitter at once at the levels that session left
                self._request("ALT 0", "OK ALT ")
            self.stop_imu()
            self.sync_clock(self.params.sync_samples)
        except BaseException:
            self._shutdown()
            raise
        self._maint = threading.Thread(target=self._maint_loop, name="pico-maint", daemon=True)
        self._maint.start()
        log.info("Pico on %s: %s %s, imu=%s", self._port_name, self.hello.get("firmware"),
                 self.hello.get("version"), self.hello.get("imu"))
        return dict(self.hello)

    def close(self) -> None:
        """Turn the emitters (and the IMU stream) off, stop the threads, release the port."""
        if not self._opened:
            return
        if self._connected:
            try:
                self.all_off()
            except Exception as e:  # the firmware watchdog still turns them off within 1.5 s
                log.warning("could not switch the emitters off on close: %s", e)
            if self._alt is not None:  # after all_off: stopping goes back to the steady levels, now zero
                try:
                    self.stop_alternating()
                except Exception as e:  # the firmware watchdog still stops it within 1.5 s
                    log.warning("could not stop the switching in turn on close: %s", e)
            try:
                self.stop_imu()
            except Exception as e:
                log.debug("could not stop the IMU on close: %s", e)
        self._shutdown()

    def __enter__(self) -> "Pico":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _shutdown(self) -> None:
        self._stop.set()
        self._kick.set()
        self._replies.put(None)  # wake a waiting command
        for th in (self._maint, self._reader):
            if th is not None and th is not threading.current_thread():
                th.join(timeout=2.0)
                if th.is_alive():
                    log.warning("thread %s did not stop", th.name)
        if self._owns_transport and self._transport is not None:
            try:
                self._transport.close()
            except Exception as e:
                log.debug("closing the serial port failed: %s", e)
            self._transport = None
        with self._state_lock:
            self._connected = False
        self._opened = False
        self._end_fine_timing()

    def _end_fine_timing(self) -> None:
        with self._state_lock:
            fine, self._fine = self._fine, None
        if fine is not None:
            fine.end()

    def _on_disconnect(self, exc: BaseException) -> None:
        with self._state_lock:
            if not self._connected:
                return
            self._connected = False
            self._error = exc
        log.error("Pico connection lost (%s): %s", self._port_name, exc)
        self._stop.set()
        self._kick.set()
        self._replies.put(None)
        self._end_fine_timing()

    def _handshake(self) -> dict:
        last: Exception | None = None
        for _ in range(3):
            try:
                line, _, _ = self._request("HELLO", "OK HELLO")
                break
            except TimeoutError as e:
                last = e
        else:
            raise ConnectionError(
                f"no HELLO reply from {self._port_name}; is the OpenHandScan firmware (firmware/main.py) running?"
            ) from last
        tok = line.split()
        info: dict[str, Any] = {
            "firmware": tok[2] if len(tok) > 2 else "",
            "version": tok[3] if len(tok) > 3 else "",
            "imu": "NONE",
            "port": self._port_name,
            "raw": line,
        }
        for t in tok[4:]:
            key, sep, val = t.partition("=")
            if sep:
                info[key] = val
        if info["firmware"] != "ohs-fw":
            log.warning("unexpected firmware %r on %s", info["firmware"], self._port_name)
        return info

    # ------------------------------------------------------------------ properties
    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def emitters(self) -> tuple[int, int, int]:
        """Last confirmed emitter levels (percent) as set: (vertical lasers, horizontal lasers, dots),
        before ``laser_scales`` and ``only``."""
        return self._levels

    @property
    def channels(self) -> tuple[int, int, int, int, int]:
        """Last confirmed channel levels (percent): (V, H, dots, V2, H2), what the lasers get."""
        return self._channels

    @property
    def per_laser(self) -> bool:
        """Can the firmware set each laser on its own (1.2.0+)? False before ``open``."""
        return _version(self.hello.get("version", "")) >= PER_LASER_FIRMWARE

    @property
    def can_alternate(self) -> bool:
        """Can the firmware switch the dots and the lasers in turn (1.3.0+)? False before ``open``."""
        return _version(self.hello.get("version", "")) >= ALT_FIRMWARE

    @property
    def alternating(self) -> AltSchedule | None:
        """The schedule of the switching in turn from the last answer, or None while it is not running
        (also after the firmware stopped it by itself, e.g. its watchdog)."""
        return self._alt

    @property
    def laser_scales(self) -> tuple[float, float, float, float]:
        """Each laser's brightness as a share (0..1) of its family's level: (V, H, V2, H2)."""
        return self._laser_scales

    @laser_scales.setter
    def laser_scales(self, scales) -> None:
        s = tuple(float(x) for x in scales)
        if len(s) != 4 or not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in s):
            raise ValueError(f"laser_scales must be four shares in 0..1 (V, H, V2, H2), got {scales!r}")
        self._laser_scales = s  # type: ignore[assignment]

    @property
    def laser_families(self) -> tuple[int, int, int, int]:
        """Whose level drives each laser channel (V, H, V2, H2): 0 the vertical lasers', 1 the
        horizontal lasers' (module docstring, "A channel per laser")."""
        return self._laser_families

    @laser_families.setter
    def laser_families(self, families) -> None:
        f = tuple(families)
        if len(f) != 4 or not all(isinstance(x, int) and not isinstance(x, bool) and x in (0, 1) for x in f):
            raise ValueError(f"laser_families must be four of 0 (vertical) or 1 (horizontal), got {families!r}")
        self._laser_families = f  # type: ignore[assignment]

    @property
    def laser_wired(self) -> bool:
        """Do the settings choose each laser's wire (``[lasers] channels``)? Then firmware before 1.2.0,
        which drives each pair of lasers together, is refused every request that lights a laser
        (:class:`WiringFirmwareError`): its pairs would light other wires than the chosen ones."""
        return self._laser_wired

    @laser_wired.setter
    def laser_wired(self, wired) -> None:
        self._laser_wired = bool(wired)

    @property
    def lit_only(self) -> tuple[str, ...] | None:
        """The channels the last confirmed :meth:`set_emitters` was limited to (``only``), or None: no limit."""
        return self._only

    @property
    def imu_scales(self) -> tuple[float, float] | None:
        """(rad/s per LSB, m/s^2 per LSB) from the last ``OK IMU`` reply."""
        return self._scales

    @property
    def clock_model(self) -> tuple[float, float] | None:
        """``(a, b)`` with ``t_host = a * t_dev + b`` (seconds), None before the first sync."""
        return self._clock.params

    @property
    def temperature_c(self) -> float | None:
        """The IMU chip's latest temperature in degC, or None. Firmware 1.1+ sends it about once a
        second while the IMU streams."""
        return self._temp_c

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    @property
    def firmware_stops(self) -> int:
        """How many times the firmware switched the emitters off by itself (``L emitters-off <reason>``:
        its watchdog, an exception) since the last :meth:`open` (0 right after it)."""
        return int(self._stats["emitters_off"])

    @property
    def firmware_stop_reason(self) -> str | None:
        """The firmware's reason for the last such stop (``"watchdog"``, ``"exception"``), or None."""
        return self._stop_reason

    @property
    def imu_stopped(self) -> bool:
        """True after the firmware stopped the IMU stream because a read failed (``E imu-read ...``),
        until :meth:`start_imu` starts it again."""
        return self._imu_stopped

    @property
    def error(self) -> BaseException | None:
        """The exception that ended the connection, if any."""
        return self._error

    # ------------------------------------------------------------------ commands
    def set_emitters(self, vertical: float, horizontal: float, dots: float, *, only=None) -> None:
        """Set the emitter levels in percent (clamped to 0..100, rounded to integers): the vertical
        lasers, the horizontal lasers and the dots. Each laser gets its family's level times its
        ``laser_scales`` share; ``only`` (channel names of :data:`LASER_CHANNELS`) lights just those
        lasers, the others off (module docstring, "A channel per laser"). Each channel takes the level of
        the family ``laser_families`` gives it."""
        fam = (_pct(vertical), _pct(horizontal), _pct(dots))
        sv, sh, sv2, sh2 = self._laser_scales
        fv, fh, fv2, fh2 = families = self._laser_families
        ch = [fam[fv] * sv, fam[fh] * sh, fam[2], fam[fv2] * sv2, fam[fh2] * sh2]
        if only is not None:
            keep = set(only)
            unknown = keep - set(LASER_CHANNELS)
            if unknown:
                raise ValueError(f"unknown laser channels {sorted(unknown)}; use {', '.join(LASER_CHANNELS)}")
            for i, name in ((0, "v"), (1, "h"), (3, "v2"), (4, "h2")):
                if name not in keep:
                    ch[i] = 0.0
        req = tuple(_pct(x) for x in ch)
        own = req[3] != req[0] or req[4] != req[1]
        if ((self._laser_wired or families != NAMED_FAMILIES) and not self.per_laser
                and any(req[i] for i in (0, 1, 3, 4))):
            # any chosen wiring: the pairs would light other wires than the chosen ones (a wire left unused, or one
            # at the other kind of laser's level), so nothing that lights a laser is sent
            raise WiringFirmwareError(str(self.hello.get("version") or ""))
        if own and not self.per_laser:
            if only is not None:
                raise PicoError(f"firmware {self.hello.get('version') or '?'} drives each pair of lasers together; "
                                "update it to 1.2.0 or later (firmware/main.py) to light one laser at a time")
            if not self._warned_old_firmware:
                self._warned_old_firmware = True
                log.warning("firmware %s drives each pair of lasers together: the second lasers' brightness is "
                            "ignored (update to 1.2.0)", self.hello.get("version") or "?")
            req = (req[0], req[1], req[2], req[0], req[1])
            own = False
        n = 5 if own else 3
        want = [str(v) for v in req[:n]]

        def echoes_request(reply: str) -> bool:  # the firmware echoes the levels it was sent
            return reply.split()[2:2 + n] == want

        with self._emit_call_lock:  # so that another call's success cannot clear this off's _off_requested
            if self._stay_dark and any(req):
                raise PicoError("the app is closing, so nothing is switched on any more")
            if not any(req):
                self._off_requested = True  # no fast heartbeat until an EMIT succeeds (see _maint_loop)
            line, _, _ = self._request("EMIT " + " ".join(want), "OK EMIT", accept=echoes_request)
            try:
                got = tuple(int(x) for x in line.split()[2:2 + n])
            except ValueError:
                raise PicoError(f"malformed reply {line!r}") from None
            if len(got) != n:
                raise PicoError(f"malformed reply {line!r}")
            if n == 3:
                got = got + (got[0], got[1])
            if got != req:
                log.warning("firmware set emitters to %s (requested %s)", got, req)
            self._channels = got  # type: ignore[assignment]
            if got == req:
                self._levels = fam
            else:  # as the board took them: each family's level from the first channel it drives
                pos = (0, 1, 3, 4)
                self._levels = tuple(got[pos[families.index(k)]] if k in families else got[k]  # type: ignore[assignment]
                                     for k in (0, 1)) + (got[2],)
            self._only = None if only is None else tuple(only)
            if any(got) and not any(req):  # a late answer to the command before, and none to this off: it is not confirmed
                raise PicoError(f"the board answered {line!r} to an off")
            self._off_requested = False

    def all_off(self) -> None:
        self.set_emitters(0, 0, 0)

    def stay_dark(self) -> None:
        """From now on nothing is switched on through this connection (the app is closing); switch off after it."""
        with self._emit_call_lock:  # a level being set lands first, so the off comes last
            self._stay_dark = True

    def start_imu(self, rate_hz: int | None = None) -> None:
        """Start streaming at ``rate_hz`` (104/208/416/833; default ``params.imu_rate_hz``)."""
        rate = int(self.params.imu_rate_hz if rate_hz is None else rate_hz)
        line, _, _ = self._request(f"IMU {rate}", "OK IMU")
        parts = line.split()
        if len(parts) < 5 or parts[2] != str(rate):
            raise PicoError(f"unexpected reply {line!r} to IMU {rate}")

    def stop_imu(self) -> None:
        self._request("IMU 0", "OK IMU")

    def status(self) -> dict:
        """``STATUS`` parsed: ``{"emit": (v, h, d), "imu": rate, "btn": 0|1, "up": s, "raw": line}``
        (``emit`` has five levels, ``(v, h, d, v2, h2)``, while firmware 1.2.0's second lasers are set
        on their own),
        plus ``"temp"`` (degC) once firmware 1.1+ has read the IMU chip's temperature. While firmware
        1.3.0 switches in turn: ``"alt": (period_ns, dots_us, lasers_us)``, ``"late": (typical_us,
        worst_us)`` (the mean and the worst lateness of the switches since the last ``STATUS``),
        ``"sw"`` (that many switches) and ``"miss"`` (windows missed whole since then)."""
        line, _, _ = self._request("STATUS", "S ")
        out: dict[str, Any] = {"raw": line}
        for tok in line.split()[1:]:
            key, _, val = tok.partition("=")
            try:
                if key in ("emit", "alt", "late"):
                    out[key] = tuple(int(x) for x in val.split(","))
                elif key in ("imu", "btn", "sw", "miss"):
                    out[key] = int(val)
                elif key in ("up", "temp"):
                    out[key] = float(val)
                else:
                    out[key] = val
            except ValueError:
                out[key] = val
        return out

    # ------------------------------------------------------------------ the dots and the lasers in turn
    def start_alternating(self, period_ns: int, dots_us: int, lasers_us: int) -> AltSchedule:
        """Switch the dots and the lasers in turn (firmware 1.3.0, ``ALT``): in the first period of each
        two-period cycle the dots are on for ``dots_us``, in the second the lasers for ``lasers_us``, at
        the levels of :meth:`set_emitters` (which may change while it runs). ``period_ns`` is the
        camera's frame period on the Pico's clock (2 to 100 ms); each window must be shorter than it.
        The first cycle starts at once. Returns where the cycles fall."""
        p, d, la = _whole(period_ns, "period_ns"), _whole(dots_us, "dots_us"), _whole(lasers_us, "lasers_us")
        self._need_alternating()
        line, _, _ = self._request(f"ALT {p} {d} {la}", "OK ALT ")
        return self._on_alt_reply(line)

    def nudge_alternating(self, shift_us: int) -> AltSchedule:
        """Shift the phase once by ``shift_us`` (signed, at most one period, ``ALTN``): the next cycle
        start moves, and every later one follows it at the same period. The cycle running now is not
        disturbed. Returns the schedule from that next cycle start."""
        n = _whole(shift_us, "shift_us")
        self._need_alternating()
        line, _, _ = self._request(f"ALTN {n}", "OK ALTN ")
        return self._on_alt_reply(line)

    def set_alternating_period(self, period_ns: int) -> AltSchedule:
        """Change the period from the next cycle start on, without moving that start (``ALTP``).
        Returns the schedule from that cycle start."""
        p = _whole(period_ns, "period_ns")
        self._need_alternating()
        line, _, _ = self._request(f"ALTP {p}", "OK ALTP ")
        return self._on_alt_reply(line)

    def stop_alternating(self) -> None:
        """Stop switching in turn: the emitters go back to their steady levels (``ALT 0``)."""
        self._need_alternating()
        self._request("ALT 0", "OK ALT ")
        self._alt = None

    def _need_alternating(self) -> None:
        if not self._connected:
            raise ConnectionError(self._closed_reason())
        if not self.can_alternate:
            raise PicoError(f"firmware {self.hello.get('version') or '?'} cannot switch the dots and the lasers in "
                            "turn; update it to 1.3.0 or later (firmware/main.py)")

    def _on_alt_reply(self, line: str) -> AltSchedule:
        """``OK <cmd> <start_us> <start_ns> <period_ns> <dots_us> <lasers_us>`` to an :class:`AltSchedule`."""
        parts = line.split()
        try:
            us, ns, p, d, la = (int(x) for x in parts[2:7])
        except ValueError:
            raise PicoError(f"malformed reply {line!r}") from None
        if len(parts) != 7 or not 0 <= ns < 1000 or p <= 0:
            raise PicoError(f"malformed reply {line!r}")
        t_dev = (us * 1000 + ns) * 1e-9
        a, _ = self.clock_model or (1.0, 0.0)
        sched = AltSchedule(t_device=t_dev, t_host=float(self.device_to_host(t_dev)), period_ns=p, dots_us=d,
                            lasers_us=la, period_s=p * 1e-9, period_host_s=a * p * 1e-9)
        self._alt = sched
        return sched

    def sync_clock(self, n: int = 16) -> tuple[float, float]:
        """Measure the clock offset with ``n`` TIME round trips and update the clock model.

        Returns ``(offset_s, best_rtt_s)`` where ``offset_s = t_host - t_device`` at the min-RTT
        exchange. Runs automatically every ``params.resync_s`` in the background.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        with self._sync_lock:
            best: tuple[float, float, float] | None = None
            for _ in range(n):
                if self._stop.is_set():
                    break
                try:
                    line, t0, t1 = self._request("TIME", "T ")
                except TimeoutError:
                    # A late reply must not be paired with the next request: stop this burst.
                    log.warning("TIME request timed out during clock sync")
                    time.sleep(0.05)
                    break
                try:
                    t_dev = int(line.split()[1]) * 1e-6
                except (IndexError, ValueError):
                    log.warning("malformed TIME reply %r", line)
                    continue
                rtt = t1 - t0
                if best is None or rtt < best[0]:
                    best = (rtt, t_dev, 0.5 * (t0 + t1))
            if best is None:
                if not self._connected:
                    raise ConnectionError(self._closed_reason())
                raise TimeoutError("clock sync failed: no TIME reply")
            rtt, t_dev, t_host = best
            self._clock.add(t_dev, t_host, rtt)
            self._stats["syncs"] += 1
            log.debug("clock sync: offset %.6f s, rtt %.3f ms, model %s", t_host - t_dev, rtt * 1e3, self._clock.params)
            return t_host - t_dev, rtt

    def device_to_host(self, t_device: Any) -> Any:
        """Map device time(s) in seconds to host ``perf_counter`` time with the current model."""
        return self._clock.to_host(t_device)

    # ------------------------------------------------------------------ data
    def read_imu(self) -> list[ImuSample]:
        """Drain the IMU queue: gyro in rad/s, accel in m/s^2 (IMU frame), clock-synced ``t_host``."""
        items = _drain(self._imu_q)
        if not items:
            return []
        a = np.asarray(items, dtype=np.float64)  # t_us, t_rx, gx, gy, gz, ax, ay, az, gscale, ascale
        t_dev = a[:, 0] * 1e-6
        t_host = self._to_host(t_dev, a[:, 1])
        gyro = a[:, 2:5] * a[:, 8:9]
        accel = a[:, 5:8] * a[:, 9:10]
        return [ImuSample(float(th), float(td), g, ac) for th, td, g, ac in zip(t_host, t_dev, gyro, accel)]

    def read_events(self) -> list[Event]:
        """Drain the event queue, oldest first: ``Event(t_host, "button", "down" | "up")`` and
        ``Event(t_host, "temperature", "<degC>")`` (the IMU chip, e.g. ``"31.25"``; firmware 1.1+
        sends it about once a second while the IMU streams)."""
        items = _drain(self._evt_q)
        if not items:
            return []
        t_dev = np.array([it[0] for it in items], dtype=np.float64) * 1e-6
        t_rx = np.array([it[1] for it in items], dtype=np.float64)
        t_host = self._to_host(t_dev, t_rx)
        return [Event(float(t), it[2], it[3]) for t, it in zip(t_host, items)]

    def _to_host(self, t_dev: np.ndarray, t_rx: np.ndarray) -> np.ndarray:
        if self._clock.valid:
            return self._clock.to_host(t_dev)
        if not self._warned_unsynced:
            log.warning("clock not synchronised: using reception times as t_host")
            self._warned_unsynced = True
        return t_rx

    # ------------------------------------------------------------------ I/O internals
    def _closed_reason(self) -> str:
        if self._error is not None:
            return f"Pico disconnected: {self._error}"
        return "Pico is not open"

    def _send(self, line: str) -> float:
        """Write one line; returns ``perf_counter()`` taken right before the write."""
        data = (line + "\n").encode("ascii")
        with self._write_lock:
            if not self._connected:
                raise ConnectionError(self._closed_reason())
            t = time.perf_counter()
            self._t_tx = t
            try:
                self._transport.write(data)
            except Exception as e:  # serial.SerialException is an OSError
                self._on_disconnect(e)
                raise ConnectionError(f"Pico write failed: {e}") from e
            finally:
                self._kick.set()
        return t

    def _request(self, cmd: str, expect: str, timeout: float | None = None,
                 accept: Callable[[str], bool] | None = None) -> tuple[str, float, float]:
        """Send ``cmd`` and wait for the reply starting with ``expect``: ``(line, t_send, t_rx)``.

        ``accept``: when a reply does not pass it (e.g. a late reply to an earlier command that timed
        out, with other values), wait once more, with the same timeout, for one that does; if none
        comes, the first reply is used as before."""
        timeout = self.params.timeout_s if timeout is None else timeout
        word = cmd.split()[0].upper()
        with self._cmd_lock:
            if not self._connected:
                raise ConnectionError(self._closed_reason())
            _drain_queue(self._replies)
            self._pending = (expect, word)
            try:
                t_send = self._send(cmd)
                try:
                    item = self._replies.get(timeout=timeout)
                except queue.Empty:
                    raise TimeoutError(f"no reply to {cmd!r} within {timeout:.2f} s") from None
                if accept is not None and item is not None and not item[0].startswith("E") and not accept(item[0]):
                    try:
                        again = self._replies.get(timeout=timeout)
                    except queue.Empty:
                        again = None
                    if again is None:
                        if not self._connected:
                            item = None
                    elif again[0].startswith("E") or accept(again[0]):
                        log.info("took the reply %r to %r; %r came late, to an earlier one", again[0], cmd, item[0])
                        item = again
            finally:
                self._pending = None
        if item is None:
            raise ConnectionError(self._closed_reason())
        line, t_rx = item
        if line.startswith("E"):
            raise PicoError(f"{cmd!r} failed: {line}")
        return line, t_send, t_rx

    def _offer_reply(self, line: str, t_rx: float) -> bool:
        pending = self._pending
        if pending is None:
            return False
        expect, word = pending
        if line.startswith(expect) or (line.startswith("E ") and word in line.upper().split()[1:3]):
            self._replies.put((line, t_rx))
            return True
        return False

    def _read_loop(self) -> None:
        tr = self._transport
        buf = b""
        while not self._stop.is_set():
            try:
                waiting = getattr(tr, "in_waiting", None)
                if waiting is None:  # no in_waiting: one byte, blocking in the transport, as always
                    data = tr.read(1)
                elif waiting:  # only what is there: a read that never has to wait
                    data = tr.read(waiting)
                else:
                    data = b""
            except Exception as e:
                if not self._stop.is_set():
                    self._on_disconnect(e)
                return
            if not data:
                if waiting is not None:
                    self._idle_wait()
                continue
            t_rx = time.perf_counter()
            buf += data
            if b"\n" not in buf:
                if len(buf) > 65536:
                    log.warning("discarding 64 KiB of unterminated serial data")
                    buf = b""
                continue
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                line = raw.decode("ascii", "replace").strip()
                if not line:
                    continue
                try:
                    self._dispatch(line, t_rx)
                except Exception:
                    log.exception("failed to handle Pico line %r", line)

    def _idle_wait(self) -> None:
        """Nothing waiting: while a reply is due (a command sent less than ``_REPLY_POLL_S`` ago and not
        yet answered), look again at once, so that its reception time stays exact (the clock sync pairs
        it with the send time); otherwise wait about 2 ms, or until the next line goes out."""
        if (self._pending is not None and self._replies.empty()
                and time.perf_counter() - self._t_tx < _REPLY_POLL_S):
            time.sleep(0)  # gives the other threads their turn
            return
        self._kick.wait(_IDLE_POLL_S)
        self._kick.clear()

    def _dispatch(self, line: str, t_rx: float) -> None:
        self._stats["lines"] += 1
        if line.startswith("I "):
            self._on_imu(line, t_rx)
        elif line.startswith("B "):
            parts = line.split()
            if len(parts) == 3 and parts[2] in ("0", "1") and parts[1].isdigit():
                self._evt_q.append((int(parts[1]), t_rx, "button", "down" if parts[2] == "1" else "up"))
                self._stats["events"] += 1
            else:
                self._unparsed(line)
        elif line.startswith("C "):
            self._on_temp(line, t_rx)
        elif line.startswith(("OK ", "T ", "S ")):
            if line.startswith("OK IMU "):
                self._on_imu_reply(line)
            if not self._offer_reply(line, t_rx):
                log.debug("unsolicited reply %r", line)
        elif line.startswith("E "):
            self.last_error_line = line
            self._stats["errors"] += 1
            if line.startswith("E imu-read"):  # the firmware set its IMU rate to 0: no more samples
                self._imu_rate = 0
                self._imu_stopped = True
            if not self._offer_reply(line, t_rx):
                log.warning("Pico error: %s", line[2:])
        elif line.startswith("L "):
            msg = line[2:]
            if msg.startswith("emitters-off"):
                self._levels, self._channels = (0, 0, 0), (0, 0, 0, 0, 0)
                self._only = None
                self._alt = None  # the firmware stops the switching in turn with them
                self._stop_reason = msg[len("emitters-off"):].strip() or None
                self._stats["emitters_off"] += 1  # after the levels: a reader of the count sees them at 0
                log.warning("Pico turned the emitters off by itself (%s)", msg)
            else:
                log.info("Pico: %s", msg)
        else:
            self._unparsed(line)

    def _unparsed(self, line: str) -> None:
        self._stats["unparsed"] += 1
        log.debug("unparsed Pico line %r", line)

    def _on_temp(self, line: str, t_rx: float) -> None:
        """``C <t_us> <centi_degC>``: the IMU chip's temperature, queued as a ``temperature`` event."""
        parts = line.split()
        if len(parts) != 3 or not parts[1].isdigit():
            self._unparsed(line)
            return
        try:
            celsius = int(parts[2]) / 100.0
        except ValueError:
            self._unparsed(line)
            return
        self._temp_c = celsius
        self._evt_q.append((int(parts[1]), t_rx, "temperature", f"{celsius:.2f}"))
        self._stats["temps"] += 1

    def _on_imu_reply(self, line: str) -> None:
        parts = line.split()
        try:
            rate, gs, acs = int(parts[2]), float(parts[3]), float(parts[4])
        except (IndexError, ValueError):
            return
        if gs > 0 and acs > 0:
            self._scales = (gs, acs)
        self._imu_rate = rate
        if rate > 0:
            self._imu_stopped = False
        self._last_t_imu = None

    def _on_imu(self, line: str, t_rx: float) -> None:
        parts = line.split()
        try:
            if len(parts) != 8:
                raise ValueError
            vals = [int(p) for p in parts[1:]]
        except ValueError:
            self._unparsed(line)
            return
        scales = self._scales
        if scales is None:  # stream left running by an earlier session, before our OK IMU
            self._stats["imu_unscaled"] += 1
            return
        t_us = vals[0]
        last, rate = self._last_t_imu, self._imu_rate
        if last is not None and rate > 0:
            period = 1e6 / rate
            if t_us - last > 1.5 * period:
                self._stats["imu_gaps"] += int(round((t_us - last) / period)) - 1
        self._last_t_imu = t_us
        if len(self._imu_q) == self._imu_q.maxlen:
            self._stats["imu_dropped"] += 1
        self._imu_q.append((t_us, t_rx, vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], scales[0], scales[1]))
        self._stats["imu"] += 1

    def _maint_loop(self) -> None:
        p = self.params
        next_hb = 0.0
        next_sync = time.perf_counter() + p.resync_s
        tick = max(0.005, min(0.05, p.heartbeat_s / 4.0))
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                # lit (and no off requested since the last good EMIT: _off_requested), or switching in turn
                if (any(self._channels) and not self._off_requested) or self._alt is not None:
                    if now >= next_hb:
                        self._send("HB")
                        next_hb = now + p.heartbeat_s
                elif now - self._t_tx >= IDLE_HEARTBEAT_S:  # idle: still a line every 3 s (firmware 1.4.0)
                    self._send("HB")
                if now >= next_sync:
                    try:
                        self.sync_clock(p.sync_samples)
                    except (TimeoutError, PicoError) as e:
                        log.warning("clock re-sync failed: %s", e)
                    next_sync = time.perf_counter() + p.resync_s
            except ConnectionError:
                return
            except Exception:  # keep heartbeats alive whatever happens; the watchdog is the backstop
                log.exception("Pico maintenance thread error")
                next_sync = time.perf_counter() + p.resync_s
            self._stop.wait(tick)


def _drain_queue(q: queue.Queue) -> None:
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass


def find_pico_port() -> str | None:
    """Serial port of the scanner's controller: the first Raspberry Pi USB device (VID 0x2E8A,
    MicroPython PID preferred), else an ESP32's native USB port (Espressif's VID 0x303A). A
    USB-serial bridge chip (CH34x, CP210x) is never picked: set ``PicoParams.port`` for those."""
    try:
        from serial.tools import list_ports
    except ImportError:  # pragma: no cover - pyserial is a hard dependency
        log.warning("pyserial is not installed; cannot look for the Pico")
        return None
    ports = [p for p in list_ports.comports() if p.vid in (RPI_USB_VID, ESPRESSIF_USB_VID)]
    if not ports:
        return None
    ports.sort(key=lambda p: (p.vid != RPI_USB_VID, p.pid != MICROPYTHON_USB_PID, p.device))
    if len(ports) > 1:
        log.info("several controller USB serial ports (%s); using %s", ", ".join(p.device for p in ports), ports[0].device)
    return ports[0].device
