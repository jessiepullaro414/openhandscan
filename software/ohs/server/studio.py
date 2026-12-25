"""The backend core of OpenHandScan Studio: devices, the scan session, projects, jobs and the hub.

:class:`Studio` is what the REST routes call (:mod:`ohs.server.app`). It enforces the rules of
APP_API.md (one scan at a time; scanning needs a device and a calibration; a recording scan can
not be processed or its project deleted) and turns every refusal into an
:class:`~ohs.server.protocol.ApiError` with a hint.

M2 (setup and calibration) adds two parts it wires in:

* :class:`~ohs.server.setup.SetupManager` (``Studio.setup``): the wizard's state in
  ``<data_dir>/setup.json``, the self-test job, the devices probe, the printables job and the
  print check;
* :class:`~ohs.server.calibration.CalibrationManager` (``Studio.calibration``): the calibration
  sessions. A scan and a calibration never run together (409 either way).

M3 phase 2 adds :class:`~ohs.server.processing.ProcessManager` (``Studio.processing``): the
processing studio of each scan (stages, mesh edits with undo / redo, recipes in
``<data_dir>/recipes``, overlays). "Make mesh" (:meth:`Studio.process_scan`) runs its Default
recipe; every processing job also updates the scan's ``process`` message.

``data_dir`` (default ``paths.data_dir``) holds Studio's own data and the simulator's sandbox
(``<data_dir>/sim/calibration.json`` and its capture recordings). Settings changes are written to
the config file ``config_path`` (default: the file the config was loaded from, else
:func:`ohs.app.config.default_config_path`).

Threads it runs (from :meth:`Studio.startup` to :meth:`Studio.shutdown`):

* ``ohs-status`` publishes the ``status`` message at 10 Hz while a client is connected. It only
  reads snapshots (the session's and the device's latest numbers), so it keeps going while the
  processing thread is busy (a rewind, a slow frame).
* ``ohs-events`` handles what the device threads report (camera lost, end of a replay, Pico
  lost, trigger presses), so that stopping a scan or cancelling a calibration never runs on, or
  joins, a device thread.

Locking: ``Studio._lock`` serialises the scan lifecycle (start / pause / resume / rewind / stop),
the calibration lifecycle (start / solve / save / cancel) and device (dis)connection. The device,
session, calibration, setup store, job and hub locks are only ever taken inside it or on their
own, never the other way round; callbacks from device threads (``on_connected``,
``on_launch_check``) only take the setup store's lock.

Trigger (Pico button): a short press pauses or resumes a running scan; a long press (>= 1 s) stops
the scan. During a calibration a short press captures a view (IMU: starts / stops the recording)
and a long press solves. Idle, with a control board (the "aim light", owner 2026-12-13): a short
press with every emitter at 0 lights them at the scan levels (nothing else; they switch off by
themselves after :data:`AIM_TIMEOUT_S`); a short press with any emitter lit starts a new scan in the
project of the last scan, or switches them off when no scan can start; a long press switches them
off. A calibration or the self-test switches the aim light off as it starts (:meth:`Studio.end_aim`).
Without a control board (replay, simulator, camera alone), or with a scan profile of all 0, an idle
short press starts the scan at once, as before. While the self-test or anything else has the device
busy the aim light stays off; while the start-up check after connecting runs, a press does nothing.
"""
from __future__ import annotations

import dataclasses
import logging
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any

from ohs import __version__
from ohs.app.live import (add_late_finish_listener, recording_unfinished, remove_late_finish_listener,
                          unfinished_recordings)
from ohs.server import calib_sweep_session as calib_sweep
from ohs.server.calibration import CalibrationManager
from ohs.server.demo import default_demo_dir
from ohs.server.devices import DeviceManager
from ohs.server.folders import AppLog
from ohs.server.hub import Hub
from ohs.io.recording import RecordingCompactor, find_uncompressed
from ohs.server.jobs import ACTIVE_STATES, JobRunner
from ohs.server.printables import MASK_DPI
from ohs.server.aligning import AlignManager
from ohs.server.passes import PassManager
from ohs.server.presets import PresetManager
from ohs.server.processing import ProcessManager
from ohs.server.projects import ProjectStore
from ohs.server.protocol import (PROTOCOL_VERSION, QUALITIES, SETTINGS_FILE_HINT, ApiError, jsonable, log_message,
                                 normalize_quality, plain_reason, sentence)
from ohs.server.session import ScanSession
from ohs.server.setup import SetupManager
from ohs.server.util import join_thread, safe_call

__all__ = ["Studio", "MODES", "QUALITIES", "process_params"]

log = logging.getLogger(__name__)

MODES = ("markerless", "markers")
STATUS_HZ = 10.0
#: the lasers and dots that a trigger press lit to aim the scanner switch off by themselves after this long (seconds)
#: without another press; levels set on the Device page are never timed out
AIM_TIMEOUT_S = 120.0
#: said when a wiring is saved while a laser calibration exists (the Wiring selectors say it too, SettingsPage)
WIRING_REFIT_TEXT = ("If you also turned or swapped a laser, the saved laser calibration no longer fits: run the Lasers "
                     "step again before you scan.")

#: the settings check's problems with the line lasers (``ohs.app.config``), in words (UX_PLAN U9)
_LASER_WORDS = (
    # the wiring ([lasers] channels) first: its "are not in lasers.lines" is not the brightness's
    (re.compile(r"lasers\.channels needs lasers\.own_channels"), "Choosing a wire per laser needs each laser on its own wire"),
    (re.compile(r"lasers\.channels: .* are not in lasers\.lines"),
     "A wire is given for a laser that is not in the list of line lasers"),
    (re.compile(r"lasers\.channels\.\S+ must be one of"), "A laser's wire must be wire 1, 2, 3 or 4"),
    (re.compile(r"lasers\.channels: channel \S+ is given to more than one laser"), "Two lasers are on the same wire"),
    (re.compile(r"lasers\.channels: \S+, left out, keeps channel"),
     "A laser you gave no wire keeps its standard wire, which you gave to another laser: choose a wire for it too"),
    (re.compile(r"needs at least one (vertical|horizontal) line"), r"The line lasers need at least one \1 line"),
    (re.compile(r"named twice"), "A line laser is named twice"),
    (re.compile(r"do not start with a laser family"),
     "A line laser's name does not start with a laser family (vertical or horizontal)"),
    (re.compile(r"are not in lasers\.lines"), "A brightness is given for a laser that is not in the list of line lasers"),
    (re.compile(r"must be a percent in 0\.\.100"), "A laser's brightness must be from 0 to 100 %"),
)


def _and(names: list[str]) -> str:
    """"A", "A and B", "A, B and C"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _laser_words(problem: str) -> str:
    """One problem of the line lasers' settings in words, or "" when it has none here."""
    for rx, words in _LASER_WORDS:
        m = rx.search(problem)
        if m:
            return m.expand(words)
    return plain_reason(problem.removeprefix("lasers.lines: ").removeprefix("lasers.brightness: "), "")


def _lost_frames_words(counts: dict) -> str:
    """ENGINE_PLAN SR7: the frames a recording lost, as one sentence for the "Scan saved" notice; "" when none (or
    not known). The app says the same words (ui/src/lib/lostFrames.ts)."""
    def frames(n: int) -> str:
        return f"{n} frame" if n == 1 else f"{n} frames"

    parts = []
    if counts.get("frames_not_written", 0) > 0:
        n = counts["frames_not_written"]
        parts.append(f"{frames(n)} could not be saved (the disk may be full or unplugged)")
    if counts.get("camera_skipped", 0) > 0:
        parts.append(f"the camera skipped {frames(counts['camera_skipped'])} (the PC or the USB link may have been "
                     "too slow)")
    if not parts:
        return ""
    text = ", and ".join(parts)
    return text[0].upper() + text[1:] + "."


def process_params(cfg: Any, mode: str, quality: str, image_width: int) -> Any:
    """``ProcessParams`` for a quality (:func:`ohs.server.protocol.normalize_quality`; ``ValueError`` if unknown).

    "preview" = scale 0.5 and 2 mm voxels, every frame. "standard" and "best" = scale 1.0 with the
    ``[process]`` voxel size, step, frames picked by motion, Poisson and export formats (PLY and STL are
    always written); "standard" processes at most ``process.standard_frame_rate`` frames per second of
    scanning (every 2nd frame of a 60 fps recording at 30), "best" every frame. "full" is the old name
    of "standard". Every quality takes ``process.thin_walls`` (``PipelineParams.thin_walls``)."""
    from ohs.app.pipeline import PipelineParams, default_fusion_params, effective_scale
    from ohs.app.process import ProcessParams
    from ohs.track.markers import MarkerParams

    quality = normalize_quality(quality)
    markers = MarkerParams(tag_mm=float(cfg.markers.tag_mm))
    thin = str(cfg.process.thin_walls)
    export = tuple(dict.fromkeys(["ply", "stl", *[e.lower() for e in cfg.process.export]]))
    if quality == "preview":
        scale = 0.5
        fusion = dataclasses.replace(default_fusion_params(effective_scale(int(round(image_width * scale)))), voxel_mm=2.0)
        pp = PipelineParams(mode=mode, scale=scale, fusion=fusion, markers=markers, thin_walls=thin)
        return ProcessParams(pipeline=pp, frame_step=1, export=("ply", "stl"), poisson=False)
    v = cfg.process.voxel_mm
    fusion = None if v is None else dataclasses.replace(default_fusion_params(effective_scale(image_width)), voxel_mm=float(v))
    pp = PipelineParams(mode=mode, scale=1.0, fusion=fusion, markers=markers, thin_walls=thin)
    return ProcessParams(pipeline=pp, frame_step=int(cfg.process.frame_step), export=export, poisson=bool(cfg.process.poisson),
                         frame_motion_deg=float(cfg.process.frame_motion_deg), frame_max_gap=int(cfg.process.frame_max_gap),
                         max_frame_rate=float(cfg.process.standard_frame_rate) if quality == "standard" else 0.0)


class Studio:
    """See the module docstring."""

    def __init__(self, cfg: Any = None, *, projects_dir: str | Path | None = None, demo_dir: str | Path | None = None,
                 static_dir: str | Path | None = None, data_dir: str | Path | None = None,
                 config_path: str | Path | None = None, **device_kw: Any) -> None:
        from ohs.app.config import default_config_path

        if cfg is None:
            from ohs.app.config import load_config

            cfg = load_config()
        self.cfg = cfg
        self.projects_dir = Path(projects_dir).expanduser() if projects_dir is not None else cfg.paths.projects_path
        self.demo_dir = Path(demo_dir).expanduser() if demo_dir is not None else default_demo_dir()
        self.static_dir = Path(static_dir) if static_dir is not None else Path(__file__).with_name("static")
        self.data_dir = Path(data_dir).expanduser() if data_dir is not None else cfg.paths.data_path
        if config_path is not None:
            self.config_path = Path(config_path).expanduser()
        else:
            self.config_path = Path(cfg.source) if getattr(cfg, "source", None) else default_config_path()
        self.sim_dir = self.data_dir / "sim"
        self.app_log = AppLog(self.data_dir / "logs")  # U34: the app's log file, while it runs (ohs.server.folders)
        self.sim_calib_path = self.sim_dir / "calibration.json"
        self.printables_mask_dpi = MASK_DPI  # tests lower it: the 1200 dpi mask sheet takes ~20 s
        self.hub = Hub()
        self.projects = ProjectStore(self.projects_dir)
        self.jobs = JobRunner(on_update=self._job_update)
        self.devices = DeviceManager(cfg, hub=self.hub, jobs=self.jobs, demo_dir=self.demo_dir, notify=self.notify,
                                     on_change=self.publish_device, on_lost=self._device_lost,
                                     on_trigger=self._trigger, sim_calib_path=self.sim_calib_path,
                                     on_connected=self._on_connected, on_launch_check=self._on_launch_check,
                                     **device_kw)
        self.setup = SetupManager(self)
        self.calibration = CalibrationManager(self)
        self.processing = ProcessManager(self)
        self.presets = PresetManager(self)  # FEATURE_PLAN P2: the presets and each scan's preset
        self.aligning = AlignManager(self)
        self.passes = PassManager(self)  # FEATURE_PLAN N2: a second pass that joins the first
        self.session: ScanSession | None = None
        self.last_session: ScanSession | None = None
        self.last_project: str | None = None
        self._lock = threading.RLock()
        self._events: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._started = False
        self._shut = False
        self._clock = time.monotonic  # the aim light's clock (tests give their own)
        self._aim: tuple[Any, float] | None = None  # lit by the trigger to aim: (the device connection, switch-off time)
        # X4q-2: a scan's uncompressed recording (.pgm frame files) becomes PNG files while the app is idle
        self.compactor = RecordingCompactor(lambda: find_uncompressed(self.projects_dir), self._idle_for_compaction,
                                            skip=self._compaction_skip, on_compacted=self._on_compacted)

    # ------------------------------------------------------------------ lifecycle
    def startup(self) -> None:
        if self._started:
            return
        self._started = True
        self.app_log.start()
        # a Make mesh the app stopped: the earlier result stays (or the new one, when it had taken its place)
        safe_call("checking for interrupted meshing", self.processing.recover_remakes)
        n = safe_call("checking for interrupted scans", self.projects.recover_stale) or 0
        if n:
            log.warning("%d scan(s) were interrupted when the app last stopped; their recordings are kept", n)
        for name, fn in (("ohs-status", self._status_loop), ("ohs-events", self._event_loop)):
            th = threading.Thread(target=fn, name=name, daemon=True)
            th.start()
            self._threads.append(th)
        # Pick the GPU (or the CPU) now, in the background: the first OpenCL setup takes about a second
        from ohs import compute

        compute.configure(getattr(getattr(self.cfg, "compute", None), "device", "auto"))
        threading.Thread(target=lambda: safe_call("choosing the compute device", compute.get_device),
                         name="ohs-compute", daemon=True).start()
        add_late_finish_listener(self._late_recording)  # a scan whose close gave up and finished later
        self.compactor.start()
        self.compactor.kick()  # recordings left uncompressed when the app last stopped
        log.info("OpenHandScan Studio backend %s: projects in %s", __version__, self.projects_dir)

    def shutdown(self) -> None:
        """Stop a running scan (the recording is finalised), emitters off, disconnect, cancel jobs. Idempotent."""
        if self._shut:
            return
        self._shut = True
        log.info("shutting down")
        self.lights_out()  # before anything is waited for
        safe_call("stopping the compaction", lambda: self.compactor.close(timeout=10.0))  # first: within a frame
        self._aim = None  # the device's shutdown switches them off
        with self._lock:
            if self.session is not None and self.session.active:
                safe_call("stopping the scan", lambda: self._stop_scan_locked("the app is closing"))
            safe_call("cancelling the calibration", self.calibration.shutdown)
        safe_call("disconnecting the device", self.devices.shutdown)
        safe_call("stopping the jobs", lambda: self.jobs.shutdown(timeout=10.0))
        remove_late_finish_listener(self._late_recording)
        self._stop.set()
        for th in self._threads:
            join_thread(th, 3.0)
        self.app_log.stop()

    def lights_out(self) -> None:
        """The app is closing: every laser off at once, without a lock or a wait before it, and nothing lights one again. The
        scan or calibration that had them is ended by :meth:`shutdown`, which always follows."""
        self.calibration.off_now()
        safe_call("switching the lasers and dots off", self.devices.lights_out)

    # ------------------------------------------------------------------ messages
    def notify(self, level: str, message: str) -> None:
        """A notice for the user (a toast): made a sentence, like every error text (:func:`sentence`)."""
        message = sentence(message)
        getattr(log, {"warn": "warning"}.get(level, level), log.info)("%s", message)
        self.hub.publish_json(log_message(level, message))

    def publish_device(self) -> None:
        self.hub.publish_json({"type": "device", **self.devices.state()})

    def publish_session(self) -> None:
        self.hub.publish_json({"type": "session", **self.session_state()})

    def _job_update(self, job: dict) -> None:
        self.hub.publish_json({"type": "job", **job})
        processing = getattr(self, "processing", None)
        if processing is not None:
            processing.on_job(job)
        passes = getattr(self, "passes", None)
        if passes is not None:  # a second pass's chain moves on when one of its jobs ends
            passes.on_job(job)
        compactor = getattr(self, "compactor", None)
        if compactor is not None and job.get("state") not in ACTIVE_STATES:  # a job ended: maybe the app is idle now
            compactor.kick()

    # ------------------------------------------------------------------ compaction (X4q-2)
    def _idle_for_compaction(self) -> bool:
        """Nothing else to do: no scan recording, no calibration open, no job queued or running, none held."""
        s = self.session
        if s is not None and s.active:
            return False
        if self.jobs.held or self.jobs.active():
            return False
        return not self.calibration.active

    def _compaction_skip(self, path: Path) -> bool:
        """A recording the device is replaying is left alone now (its reader holds the frame list), and one whose
        recorder's close gave up and is still writing it (``live.recording_unfinished``)."""
        if recording_unfinished(path):
            return True
        rp = self.devices.replay_path
        if rp is None:
            return False
        try:
            return Path(rp).resolve() == Path(path).resolve()
        except OSError:
            return True

    def _on_compacted(self, path: Path) -> None:
        """A recording's frame list changed (pgm names became PNG names): what keeps a reader of it reads it again."""
        forget = getattr(self.processing, "recording_compacted", None)
        if forget is not None:
            forget(Path(path))

    def _scan_of_recording(self, path: Path) -> tuple[str, str] | None:
        """``(project id, scan id)`` of a scan's recording folder (``<projects>/<pid>/scans/<sid>/recording``)."""
        try:
            parts = Path(path).resolve().relative_to(Path(self.projects.root).resolve()).parts
        except (OSError, ValueError):
            return None
        if len(parts) != 4 or parts[1] != "scans" or parts[3] != "recording":
            return None
        return parts[0], parts[2]

    def _late_recording(self, path: Path, summary: dict) -> None:
        """A scan's recording whose close gave up (the drive did not answer) finished after all: its entry gets the
        real counts and loses the "not finished" error, then it may be compacted. Called in the recorder's thread."""
        ids = self._scan_of_recording(path)
        if ids is None:
            return
        fields: dict[str, Any] = {"n_frames": int(summary.get("n_written", summary.get("n_frames", 0))),
                                  "duration_s": round(float(summary.get("duration_s", 0.0)), 3),
                                  "error": f"recording problem: {summary['error']}" if summary.get("error") else None}
        if summary.get("n_failed") is not None:
            fields["frames_not_written"] = int(summary["n_failed"])
        try:
            scan = self.projects.update_scan(ids[0], ids[1], **fields)
        except ApiError as e:  # the scan or its project is gone meanwhile
            log.warning("a recording finished late, but its scan entry could not be updated: %s", e)
            return
        name = scan.get("name") or "The scan"
        self.notify("info", f"“{name}” finished saving after all: {fields['n_frames']} frames.")
        self.compactor.kick()

    def session_state(self) -> dict:
        s = self.session
        if s is not None and s.active:
            out = s.state_dict()
            link = s.meta.get("continues")
            if link:  # FEATURE_PLAN N2: the scan this pass belongs to (absent for a scan that continues nothing)
                out["continues"] = {"scan_id": link["scan_id"], "scan_name": link["scan_name"]}
            return out
        return {"state": "idle", "project_id": None, "scan_id": None, "mode": "markerless", "elapsed_s": 0.0, "frames": 0}

    def status_message(self) -> dict:
        s = self.session
        dev = self.devices
        if s is not None and s.active:
            st = s.live_stats()
            tracking = st["tracking"]
            rec = getattr(s, "_recorder", None)  # frames waiting to be written (recorder queue + PNG writes)
            out = {"distance_mm": st.get("distance_mm"), "too_close_mm": st.get("too_close_mm"),
                   "pipeline": st.get("fps_pipeline", 0.0),
                   "laser_points": st.get("laser_points", 0), "model": st.get("model"),
                   "extra": {"laser_points_frame": st.get("laser_points_frame", 0), "latency_ms": st.get("latency_ms"),
                             "process_ms": st.get("process_ms"), "dropped_frames": st.get("dropped_frames", 0),
                             "record_backlog": int(rec.backlog) if rec is not None else 0,
                             # the recorder stopped at its budget (its sentence), until the scan is idle: also
                             # while it stops, after the session let its recorder go (the status slot keeps only
                             # the newest status, so a client that reads late gets it from these)
                             "record_stopped": (getattr(rec, "stopped", None) if rec is not None
                                                else getattr(s, "record_stopped", None)),
                             "gpu_fallback": st.get("gpu_fallback")}}
        else:
            reason = "Not scanning" if dev.connected else ("Connecting..." if dev.busy else "No device connected")
            tracking = {"state": "idle", "reason": reason, "code": None, "fitness": None, "rmse_mm": None}
            idle = dev.idle_stats()
            last = self.last_session
            model = last.live_stats().get("model") if last is not None else None
            # a scan that has stopped and is not yet cleared (its last moments in _stop_scan_locked) still says why
            ending = getattr(s, "record_stopped", None) if s is not None else None
            out = {"distance_mm": idle.get("distance_mm"), "too_close_mm": idle.get("too_close_mm"), "pipeline": 0.0,
                   "laser_points": 0,
                   "model": model or {"vertices": 0, "triangles": 0},
                   "extra": {"record_backlog": 0, "record_stopped": ending, "gpu_fallback": None}}
        msg = {"type": "status", "t": round(time.time(), 3), "session": self.session_state(), "tracking": tracking,
               "distance_mm": out["distance_mm"], "too_close_mm": out["too_close_mm"], "fps": {"camera": dev.camera_fps(), "pipeline": out["pipeline"]},
               "laser_points": out["laser_points"], "model": out["model"], "emitters": dev.emitter_levels()}
        msg.update(out["extra"])
        return msg

    def seed_client(self, client: Any) -> None:
        """Current device, session, calibration session, setup, active jobs and (while scanning) the
        latest mesh for a new client."""
        self.hub.offer(client, "device", {"type": "device", **self.devices.state()})
        self.hub.offer(client, "session", {"type": "session", **self.session_state()})
        self.hub.offer(client, "calib_session", {"type": "calib_session", **self.calibration.state()})
        setup = safe_call("reading the setup state", self.setup.state)
        if setup is not None:
            self.hub.offer(client, "setup", {"type": "setup", **setup})
        for job in self.jobs.active():
            self.hub.offer(client, f"job:{job.id}", {"type": "job", **job.to_dict()})
        safe_call("seeding the process states", lambda: self.processing.seed(client))
        s = self.session
        if s is not None and s.active and s.latest_mesh is not None:
            self.hub.offer(client, "mesh", s.latest_mesh)

    def _on_connected(self, source: str) -> None:
        """A device connected (from DeviceManager, under its connect lock): record it for the setup."""
        self.setup.record_connect(source)

    def _on_launch_check(self, source: str, result: dict) -> None:
        """The launch check finished (its own thread): record it for the setup."""
        self.setup.record_launch_check(source, result)

    def _status_loop(self) -> None:
        period = 1.0 / STATUS_HZ
        while not self._stop.wait(period):
            if self.hub.n_clients:
                safe_call("publishing the status", lambda: self.hub.publish_json(self.status_message()))

    # ------------------------------------------------------------------ device events
    def _device_lost(self, kind: str, message: str) -> None:
        if kind != "pico":  # it ends a calibration (on_device_lost), which may have to wait for the lock
            self.calibration.off_now()
        self._events.put(("lost", kind, message))

    def _trigger(self, kind: str) -> None:
        self._events.put(("trigger", kind, self.devices.pressed_at))

    def _event_loop(self) -> None:
        while not self._stop.is_set():
            safe_call("checking the aim light", self._aim_check)
            try:
                ev, kind, msg = self._events.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if ev == "lost":
                    self._handle_lost(kind, msg)
                elif ev == "trigger":
                    self.calibration.pressed_at = msg
                    self._handle_trigger(kind)
                elif ev == "record_stopped":
                    self._handle_record_stopped(kind, msg)
            except ApiError as e:
                self.notify("warn", str(e))  # its detail and its hint
            except Exception:  # never let the event thread die
                log.exception("handling %s/%s failed", ev, kind)
                self.notify("error", "Something went wrong inside the app while handling the scanner"
                                     + (" trigger." if ev == "trigger" else ".")
                                     + " Your recordings are safe; if it happens again, please report it.")

    def _handle_lost(self, kind: str, message: str) -> None:
        with self._lock:
            self._aim = None
            stopped = None
            if self.session is not None and self.session.active:
                stopped = safe_call("stopping the scan", lambda: self._stop_scan_locked(message))
            safe_call("cancelling the calibration", lambda: self.calibration.on_device_lost(kind, message))
            self.devices.handle_lost(kind, message)
        tail = " The scan was stopped and saved." if stopped else ""
        if kind == "eof":
            self.notify("info", "The replayed recording ended, so the scanner disconnected." + tail +
                        " Connect again (or replay it in a loop) to go on.")
        else:
            self.notify("error", f"{sentence(message)}{tail}")  # no "Scanner problem:" title (UX_PLAN R14)

    def _handle_record_stopped(self, scan_id: str, why: str) -> None:
        """The scan's recorder stopped at its budget (the disk could not keep up; ``ohs.app.live.Recorder``):
        the user is told at once, in the recorder's own sentence (level error: the app shows errors as a
        toast), the status says it once more (``record_stopped``), and the scan stops through the normal
        stop path, saved with the frames that were written. Nothing happens if that scan has already ended."""
        with self._lock:
            s = self.session
            if s is None or not s.active or s.scan_id != scan_id:
                return
            self.notify("error", why)
            safe_call("publishing the status", lambda: self.hub.publish_json(self.status_message()))
            self._stop_scan_locked(None)

    def _handle_trigger(self, kind: str) -> None:
        if self.calibration.active:
            self.calibration.on_trigger(kind)
            return
        s = self.session
        if s is not None and s.active:
            if kind == "long":
                self.stop_scan()
            elif s.state == "paused":
                self.resume_scan()
            elif s.state == "scanning":
                self.pause_scan()
            return
        if self.devices.has_pico and self._launch_check_running():
            return  # no aim light while the start-up check takes its pictures (as while the device is busy)
        if self._aim_allowed() and any(self._aim_levels()):
            self._idle_press(kind)
            return
        if kind == "long":
            return
        self._trigger_start()

    def _last_project_or_none(self) -> str | None:
        if self.last_project is not None:
            try:
                self.projects.get(self.last_project)
            except ApiError:
                self.last_project = None
        return self.last_project

    def _trigger_start(self) -> bool:
        """Start a scan in the last-used project (an idle trigger press); False, with a hint, when there is none."""
        if self._last_project_or_none() is None:
            self.notify("info", "Trigger pressed: choose a project and press Start in the app to begin scanning.")
            return False
        self.start_scan(self.last_project)
        return True

    # ------------------------------------------------------------------ the aim light (an idle trigger press)
    def _aim_levels(self) -> tuple[float, float, float]:
        """The levels a scan starts with: the scan profile of the default mode."""
        return tuple(float(v) for v in self.cfg.emitters.scan_levels(MODES[0], live=True))  # type: ignore[return-value]

    def _launch_check_running(self) -> bool:
        return (self.devices.launch_check() or {}).get("state") == "running"

    def _aim_allowed(self) -> bool:
        """A connected scanner with its control board that nothing else has: no scan, calibration or self-test, the
        device not busy and its start-up check done."""
        s = self.session
        return bool(self.devices.has_pico and not self.devices.busy and not (s is not None and s.active)
                    and not self.calibration.active and not self.jobs.active("selftest")
                    and not self._launch_check_running())

    def _lit(self) -> bool:
        return any(v > 0 for v in (self.devices.emitter_levels() or {}).values())

    def _aim_off(self) -> bool:
        """Lasers and dots off for an idle trigger press, decided under the lock: not while a scan, a calibration, the
        self-test or other work has the device (its levels are its own). True when they were switched off."""
        with self._lock:
            self._aim = None
            if not self._aim_allowed():
                return False
            self.devices.emitters_off()
            return True

    def end_aim(self) -> None:
        """A calibration or the self-test takes the scanner (its start calls this under ``_lock``, before it sets its
        own levels): the lasers and dots that the trigger lit to aim go off first."""
        with self._lock:
            aim, self._aim = self._aim, None
            if aim is not None and self.devices._conn is aim[0] and self._lit():
                self.devices.emitters_off()

    def _idle_press(self, kind: str) -> None:
        """An idle trigger press with a control board: long = off; short = the aim light when all is off, else the
        scan in the last-used project, or off (and why) when it cannot start."""
        if kind == "long":
            self._aim_off()
            return
        if not self._lit():
            self._aim_on()
            return
        self._aim = None
        if self._last_project_or_none() is None:
            if self._aim_off():
                self.notify("info", "The lasers and dots are off now: to scan, choose a project and press Start in the "
                                    "app.")
            else:
                self.notify("info", "Trigger pressed: choose a project and press Start in the app to begin scanning.")
            return
        try:
            self.start_scan(self.last_project)
        except BaseException:
            safe_call("switching the lasers and dots off", self._aim_off)
            raise

    def _aim_on(self) -> None:
        """The lasers and dots to the levels a scan starts with (the scan profile of the default mode; each laser's
        share applied by the control board, as for a scan), without changing what the next scan uses."""
        levels = self._aim_levels()
        with self._lock:
            if not self._aim_allowed() or not self.devices.emitters_to(levels):  # (emitters_to says why it failed)
                return
            self._aim = (self.devices._conn, self._clock() + AIM_TIMEOUT_S)
        pid = self._last_project_or_none()
        project = safe_call("reading the project", lambda: self.projects.get(pid)) if pid is not None else None
        calibrated = self.devices.calib is not None
        if project is not None and calibrated:
            self.notify("info", f"The lasers and dots are on: press the trigger again to start scanning in "
                                f"“{project.get('name')}”, or hold it for 1 s to switch them off.")
        elif calibrated:
            self.notify("info", "The lasers and dots are on: the next press of the trigger switches them off; to scan, "
                                "choose a project and press Start in the app.")
        else:
            self.notify("info", "The lasers and dots are on: the next press of the trigger switches them off; to scan, "
                                "calibrate the scanner in Setup first.")

    def _aim_check(self) -> None:
        """Every pass of the events thread: the aim state ends when something else has the scanner (a scan, a
        calibration, the self-test, another connection), and the aim light goes off after AIM_TIMEOUT_S."""
        aim = self._aim
        if aim is None:
            return
        if not self._aim_allowed() or self.devices._conn is not aim[0]:
            self._aim = None
            return
        if self._clock() < aim[1]:
            return
        with self._lock:
            if self._aim is not aim:
                return
            self._aim = None
            if not self._aim_allowed() or self.devices._conn is not aim[0] or not self._lit():
                return
            self.devices.emitters_off()
        self.notify("info", f"The lasers and dots switched off by themselves after {AIM_TIMEOUT_S / 60:g} minutes "
                            "without a scan.")

    # ------------------------------------------------------------------ device operations
    def connect(self, source: str, recording: str | None = None, loop: bool | None = None) -> tuple[int, dict]:
        with self._lock:
            if self.session is not None and self.session.active:
                raise ApiError(409, "A scan is running.", "Stop the scan before changing the scanner.")
            if self.calibration.active:
                raise self.calibration.busy("Finish or cancel the calibration before changing the scanner.")
            job = self.devices.connect(source, recording, loop)
        if job is not None:
            return 202, {"job": job.to_dict()}
        return 200, self.devices.state()

    def disconnect(self) -> dict:
        self.calibration.off_now()
        with self._lock:
            self._aim = None
            if self.session is not None and self.session.active:
                self._stop_scan_locked("the scanner was disconnected")
            if self.calibration.active:
                s = self.calibration.session
                folder = s.recording if s is not None else None
                self.calibration._end(s)
                if folder:
                    log.info("the cancelled calibration's views are kept in %s", folder)
                if s is not None and s.kind == "focus":  # laser focusing calibrates nothing (X4m)
                    self.notify("info", s.ending_text("Laser focusing ended because the scanner was disconnected."))
                elif s is not None and s.kind == "sweep":
                    self.notify("info", s.ending_text(calib_sweep.DISCONNECTED_WORDS, calib_sweep.KEPT_WORDS if folder else ""))
                else:
                    self.notify("info", "Calibration cancelled: the scanner was disconnected."
                                        + (" The views captured so far are kept on disk." if folder else ""))
                self.calibration.publish()
            self.devices.disconnect("requested")
        return self.devices.state()

    def set_emitters(self, levels: dict) -> dict:
        """Set emitter levels now; during a scan they are also kept for the rest of it, and while
        paused they are only stored (the emitters stay off until Resume)."""
        with self._lock:
            c = self.calibration.session
            if c is not None and c.active and c.kind == "focus":  # one laser at a time while focusing (X4m)
                raise ApiError(409, "Laser focusing has the lasers: finish or cancel it first.")
            if c is not None and c.active and c.kind == "sweep":  # on and off in turn while it records
                raise ApiError(409, calib_sweep.LASERS_BUSY_TEXT)
            self._aim = None  # levels set by hand are never timed out: cleared before they go out
            s = self.session
            state = s.state if s is not None else "idle"
            # under the step's emit lock (LOCK ORDER: Studio._lock -> _emit_lock): the lasers the laser step lights
            # alone (Pico.lit_only, which the levels keep) do not change between reading them and sending
            emit_lock = getattr(c, "_emit_lock", None) if c is not None and c.active else None
            if emit_lock is not None:
                emit_lock.acquire()
            try:
                self.devices.set_emitters(levels, scanning=state in ("scanning", "paused"), apply=state != "paused")
            finally:
                if emit_lock is not None:
                    emit_lock.release()
        return self.devices.state()

    # ------------------------------------------------------------------ scanning
    def _wait_first_frame(self, timeout: float = 3.0) -> tuple[int, int] | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            size = self.devices.frame_size
            if size is not None:
                return size
            time.sleep(0.02)
        return self.devices.frame_size

    def start_scan(self, project_id: str, mode: str = "markerless", name: str | None = None,
                   preset: str | None = None, preset_values: dict | None = None, continues: dict | None = None) -> dict:
        """``preset`` (None: General) and ``preset_values`` (values changed by hand on the Scan page): the
        scan's preset (FEATURE_PLAN P2), written into the recording's ``meta.json`` and the scan entry.
        ``continues`` (FEATURE_PLAN N2, :class:`~ohs.server.passes.PassManager`): the scan this one is a second
        pass of, and the areas asked for; then ``preset`` None means the first scan's preset. After Stop the
        pass is processed, aligned to it and merged with it."""
        if mode not in MODES:
            raise ApiError(400, "The app does not know this tracking mode.", "Pick markerless or markers.")
        link = samples = None
        if continues is not None:
            self.projects.get(project_id)  # 404 if missing
            link, samples = self.passes.link(project_id, continues)  # 404 / 409 / 422 before anything is made
            first_preset = None
            if preset is None and preset_values is None:  # the first scan's preset, unless another is given
                preset, preset_values, first_preset = self.passes.preset_of(project_id, link["scan_id"])
            link["preset_from_first"] = first_preset is not None
        preset_record = self.presets.for_start(preset, preset_values, mode)  # 404 / 422 before anything is made
        if link is not None:
            link["preset"] = first_preset or preset_record["name"]
        with self._lock:
            if self.session is not None and self.session.active:
                raise ApiError(409, "A scan is already running.", "Press Stop first.")
            if self.calibration.active:
                raise self.calibration.busy("Finish or cancel the calibration in Setup first.")
            dev = self.devices
            if dev.busy:
                busy = str(dev.busy).strip().rstrip(".…")
                raise ApiError(409, f"The scanner is not ready: {busy[:1].lower() + busy[1:]}.",
                               "Wait until it has finished.")
            if not dev.connected:
                raise ApiError(409, "No scanner is connected.",
                               "Connect the camera, a replay or the simulator in the scanner panel first.")
            too_old = dev.wiring_too_old() if dev.source == "camera" else None
            if too_old is not None:  # every laser would stay dark (the scan would start blind but for one notice)
                from ohs.server.devices import _too_old_words  # noqa: PLC0415

                raise ApiError(409, *_too_old_words(too_old))
            calib = dev.calib
            if calib is None and dev.source == "replay":  # Setup cannot calibrate a replay (UX_PLAN R20)
                raise ApiError(409, "This recording has no calibration, so it cannot be scanned from.",
                               "Replay a recording that was made with a calibration, or connect the scanner or the "
                               "simulator.")
            if calib is None:
                raise ApiError(409, "The scanner is not calibrated yet.",
                               "Calibrate it in Setup, or try the app with the simulator.")
            self.projects.get(project_id)  # 404 if missing
            size = self._wait_first_frame()
            if size is None:
                raise ApiError(409, "The scanner sends no pictures.", "Check the camera, or connect again.")
            want = tuple(int(v) for v in calib.stereo.image_size)
            if tuple(size) != want:
                raise ApiError(409, f"The camera sends {size[0]}×{size[1]} pictures, but the scanner was calibrated "
                                    f"at {want[0]}×{want[1]}.",
                               "Calibrate the cameras again at this picture size (the Cameras step in Setup).")
            scan, rec_dir = self.projects.add_scan(project_id, name, mode)
            self.projects.update_scan(project_id, scan["id"], preset=self.presets.stored(preset_record))
            if link is not None:
                self.projects.update_scan(project_id, scan["id"], continues=link)
                self.passes.save_areas(project_id, scan["id"], samples)
            use_imu = calib.imu is not None and dev.imu_available()
            meta = {"purpose": "scan", "ohs_version": __version__, "mode": mode, "live_scale": float(self.cfg.live.scale),
                    "app": "OpenHandScan Studio", "calibration_source": dev.calib_path, "device": dev.source,
                    "camera": jsonable((dev.state().get("camera") or {}).get("info", {})),
                    "pico": (dev.state().get("pico") or None), "project_id": project_id, "scan_id": scan["id"],
                    "scan_name": scan["name"], "preset": preset_record}
            if dev.source in ("replay", "sim"):
                meta["replay_of"] = str((dev.state().get("replay") or {}).get("path"))
            if link is not None:  # FEATURE_PLAN N2: which scan this pass belongs to, and what was asked for
                meta["continues"] = {k: link[k] for k in ("scan_id", "scan_name", "tolerance_mm", "version", "areas", "poses",
                                                          "same_setup")}
            session = ScanSession(calib=calib, mode=mode, rec_dir=rec_dir, project_id=project_id, scan_id=scan["id"],
                                  scan_name=scan["name"], cfg=self.cfg, hub=self.hub, use_imu=use_imu,
                                  use_lasers=bool(calib.lasers), source_name=dev.source_name(), meta=meta,
                                  emitters_on=lambda: dev.scan_emitters_on(mode), emitters_off=dev.emitters_off,
                                  notify=self.notify, has_emitters=dev.has_pico,
                                  on_record_stopped=lambda sid, why: self._events.put(("record_stopped", sid, why)))
            if not self.cfg.camera.upside_down and (calib.imu is not None or dev.imu_available()):
                from ohs.server.upright import UprightVote  # the notice "the cameras seem upside down" (display only)

                session.upright = UprightVote(R_ci=calib.imu.R_ci if calib.imu is not None else None)
            # Make mesh, align and the like wait while the scan runs, from before its start: it needs every frame (a
            # second start was refused above, so this never touches a running scan's hold)
            self.jobs.hold()
            try:
                session.start()
            except BaseException:
                safe_call("stopping the failed scan", session.stop)
                safe_call("removing the failed scan", lambda: self.projects.remove_scan(project_id, scan["id"]))
                self.jobs.release()  # no scan runs: the jobs that waited go on
                raise
            self.session = session
            self._aim = None  # the scan has the lasers and dots now: no late switch-off
            self.last_project = project_id
            dev.attach(session)
            session.imu_link_start = safe_call("reading the board's IMU counts", dev.imu_link_counts)
            # calkeep: what this scan lacks of the calibration is a warning of its own (the Scan page said it before
            # Start, with the step to do); the start's note keeps what calibrating would not change
            from ohs.server.devices import calib_missing  # noqa: PLC0415

            lacks = calib_missing(calib, getattr(getattr(self.cfg, "lasers", None), "lines", None), dev.imu_available(),
                                  dev.source)
            told = {m["part"] for m in lacks}
            notes = []
            if not use_imu and "imu" not in told:
                no_data = "there is no motion sensor data, so it does not help to follow the part"
                not_cal = "the motion sensor is not calibrated, so it does not help to follow the part"
                notes.append(no_data if calib.imu is not None or not dev.imu_available() else not_cal)
            if not calib.lasers and "lasers" not in told:
                notes.append("the lasers are not calibrated, so there are no laser points")
            self.notify("info", f"Scanning \u201c{scan['name']}\u201d ({mode})."
                        + (f" Note: {'; '.join(notes)}." if notes else ""))
            if lacks:
                self.notify("warn", " ".join(m["text"] for m in lacks)
                            + (" Calibrate them in Setup before the next scan." if len(lacks) > 1 else
                               " Calibrate it in Setup before the next scan."))
        self.publish_session()
        self.publish_device()
        out = session.state_dict()
        if link is not None:  # FEATURE_PLAN N2: as session_state says it
            out["continues"] = {"scan_id": link["scan_id"], "scan_name": link["scan_name"]}
        return out

    def _session_or_409(self) -> ScanSession:
        s = self.session
        if s is None or not s.active:
            raise ApiError(409, "No scan is running.", "Start a scan first.")
        return s

    def pause_scan(self) -> dict:
        with self._lock:
            s = self._session_or_409()
            s.pause()
        self.publish_session()
        self.publish_device()
        return s.state_dict()

    def resume_scan(self) -> dict:
        with self._lock:
            s = self._session_or_409()
            s.resume()
        self.publish_session()
        self.publish_device()
        return s.state_dict()

    def rewind_scan(self, seconds: float = 2.0) -> dict:
        with self._lock:
            s = self._session_or_409()
        # waited for outside the lock (up to the rewind's own limits, 30 + 30 s): a Stop meanwhile is not held behind
        # it. A Stop ends the scan thread, which fails a rewind not yet started ("Cannot rewind: the scan stopped.");
        # one already running ends first (the Stop waits for the scan thread)
        res = s.rewind(seconds)
        if res.get("t0") is not None and s.active:  # not said for a scan stopped meanwhile
            self.notify("info", f"Rewound {res['seconds']:g} s: the last {res['dropped_frames']} frames are out of the "
                                f"live preview (rebuilt in {res['rebuild_s']:.1f} s). Go back to the dashed scanner to "
                                "go on.")
        self.publish_session()
        out = s.state_dict()
        out["rewind"] = res
        return out

    def stop_scan(self) -> dict:
        with self._lock:
            self._session_or_409()
            return self._stop_scan_locked(None)

    def _stop_scan_locked(self, reason: str | None) -> dict:
        s = self.session
        assert s is not None
        s.mark_stopping()
        self.publish_session()
        s.imu_link_end = safe_call("reading the board's IMU counts", self.devices.imu_link_counts)
        self.devices.detach()
        try:
            summary = s.stop()
        finally:
            self.jobs.release()  # the scan is over: the jobs that waited go on
            self.compactor.kick()  # its recording is compacted when the app is idle
        fields: dict[str, Any] = {"status": "recorded", "n_frames": summary.get("n_frames", 0),
                                  "duration_s": round(float(summary.get("duration_s", 0.0)), 3)}
        if summary.get("error"):
            fields["error"] = f"recording problem: {summary['error']}"
        # ENGINE_PLAN SR7: the frames the recording lost, kept with the scan (absent on older scans: not known)
        counts = {k: int(summary[k]) for k in ("frames_not_written", "camera_skipped") if summary.get(k) is not None}
        fields.update(counts)
        try:
            scan = self.projects.update_scan(s.project_id, s.scan_id, **fields)
        except ApiError as e:  # the project vanished meanwhile: the recording folder is still there
            log.error("could not update the scan entry: %s", e)
            scan = {"id": s.scan_id, "status": "recorded", **fields}
        self.last_session = s
        self.session = None
        self.offer_upside_down("scan", getattr(s, "upright", None), publish=False)
        self.publish_session()
        self.publish_device()
        msg = f"Scan saved: {fields['n_frames']} frames, {fields['duration_s']:.1f} s"
        lost = _lost_frames_words(counts)
        self.notify("warn" if lost else "info",
                    msg + (f" ({reason.rstrip('.')})" if reason else "") + (f". {lost}" if lost else "."))
        if s.meta.get("continues"):  # FEATURE_PLAN N2: the pass is processed, aligned and merged, as jobs
            safe_call("starting the second pass's steps", lambda: self.passes.after_stop(s.project_id, s.scan_id))
            scan = safe_call("reading the scan", lambda: self.projects.get_scan(s.project_id, s.scan_id)) or scan
        return {"scan": {**scan, **counts}}

    # ------------------------------------------------------------------ projects / processing
    def delete_project(self, pid: str) -> None:
        with self._lock:
            s = self.session
            if s is not None and s.active and s.project_id == pid:
                raise ApiError(409, "A scan of this project is recording.", "Stop the scan first.")
            if any((self._scan_of_recording(p) or ("",))[0] == pid for p in unfinished_recordings()):
                raise ApiError(409, "A scan of this project is still being written to the drive.",
                               "Try again in a moment. If the drive was unplugged, plug it back in; if it stays stuck, "
                               "close the app, start it again, then delete the project.")
            for job in self.jobs.active():
                if job.meta.get("project_id") == pid:
                    raise ApiError(409, "A scan of this project is busy (its mesh is being made, aligned or merged).",
                                   "Wait for it to finish (see Jobs), or cancel it.")
            self.processing.wait_moves(pid)  # an undo / redo of one of its scans finishes writing first
            with self.compactor.paused():  # no compaction is writing in the folder it moves
                self.projects.delete(pid)
            self.processing.forget(pid)

    def delete_scan(self, pid: str, sid: str, dependents_ok: bool = False) -> dict:
        """``DELETE /api/projects/{pid}/scans/{sid}`` (UX_PLAN U7): the scan's folder goes to the trash, as a project's
        does. Refused while it records, or a job makes its mesh, aligns or merges it; refused while other scans depend
        on it (merged from it, or a second pass of it) unless ``dependents_ok``. Returns ``{item: TrashItem}``."""
        from ohs.server.trash import TrashManager

        with self._lock:
            self.projects.scan_entry(pid, sid)  # 404 for an unknown scan or project
            s = self.session
            if s is not None and s.active and s.project_id == pid:
                cont = (getattr(s, "meta", None) or {}).get("continues")
                if s.scan_id == sid:
                    raise ApiError(409, "This scan is recording.", "Stop the scan first, then move it to the trash.")
                if isinstance(cont, dict) and cont.get("scan_id") == sid:
                    raise ApiError(409, "A second pass of this scan is recording.",
                                   "Stop the scan first, then move it to the trash.")
            if recording_unfinished(self.projects.recording_dir(pid, sid)):
                raise ApiError(409, "This scan's recording is still being written to the drive.",
                               "Try again in a moment. If the drive was unplugged, plug it back in; if it stays stuck, "
                               "close the app, start it again, then move the scan to the trash.")
            for job in self.jobs.active():
                m = job.meta
                if m.get("project_id") != pid:
                    continue
                if sid in {m.get("scan_id"), m.get("target"), m.get("source")} or sid in (m.get("scans") or []):
                    raise ApiError(409, "This scan is busy: its mesh is being made, or it is being aligned or merged.",
                                   "Wait for it to finish (see Jobs), or cancel it, then move it to the trash.")
            deps = self.projects.scan_dependents(pid, sid)
            if deps and not dependents_ok:
                merged = [f"“{d['name']}”" for d in deps if d["how"] == "merged"]
                passes = [f"“{d['name']}”" for d in deps if d["how"] == "continues"]
                said = []
                if merged:
                    said.append(f"{_and(merged)} {'was' if len(merged) == 1 else 'were'} merged from this scan")
                if passes:
                    said.append(f"{_and(passes)} {'is a second pass' if len(passes) == 1 else 'are second passes'} of it")
                raise ApiError(409, f"Other scans depend on this one: {'; '.join(said)}.",
                               "They keep their own meshes, but they cannot be made again from this scan once it is in "
                               "the trash. Move it to the trash anyway, or keep it.")
            self.processing.wait_moves(pid)  # an undo / redo of one of the project's scans finishes writing first
            with self.compactor.paused():  # no compaction is writing in the folder it moves
                item_id = self.projects.trash_scan(pid, sid)
            self.processing.forget_scan(pid, sid)
        return {"item": TrashManager(self.projects)._item(self.projects.root / ".trash" / item_id)}

    def process_scan(self, pid: str, sid: str, quality: str | None = "standard", fine_walls: bool | None = None) -> Any:
        """"Make mesh" (M1 ``POST .../process``): the processing studio's Default recipe at
        ``quality`` (standard, best or preview; "full" = standard): track, straighten ``auto``, then its
        edits. Job kind ``process_scan``. ``quality`` None: the scan's preset's, else standard; the
        preset's recipe in place of Default when it names one (FEATURE_PLAN P2). ``fine_walls``: the scan's
        choice of "Make only the thin walls finer" (ENGINE_PLAN X5 step 2), stored; None keeps the stored one."""
        if quality is None:
            quality = self.presets.acting(pid, sid).get("quality", "standard")
        try:
            quality = normalize_quality(quality)
        except ValueError:
            raise ApiError(400, "The app does not know this quality.", "Pick Preview, Standard or Best.") from None
        return self.processing.make_mesh(pid, sid, quality, fine_walls=fine_walls)

    # ------------------------------------------------------------------ info
    def health(self) -> dict:
        import cv2

        try:
            import open3d

            o3d_version = open3d.__version__
        except Exception:  # optional
            o3d_version = None
        import os

        from ohs import compute

        info = compute.describe()
        # UX_PLAN R20: who chose the compute path, so the page says why there is no graphics card: the environment
        # (OHS_COMPUTE), the settings ([compute] device), or nobody (auto: none was found)
        want = str(getattr(getattr(self.cfg, "compute", None), "device", "auto") or "auto").strip().lower()
        info["preference_from"] = ("environment" if os.environ.get(compute.ENV_VAR, "").strip() else
                                   "settings" if want != "auto" else "auto")
        return {"app": "openhandscan", "version": __version__, "api": PROTOCOL_VERSION,
                "engine": {"opencv": cv2.__version__, "open3d": o3d_version, "compute": info}}

    def settings(self) -> dict:
        cfg = self.cfg
        out: dict[str, Any] = {}
        for f in dataclasses.fields(cfg):
            if not f.metadata.get("toml", True):
                continue
            out[f.name] = jsonable(dataclasses.asdict(getattr(cfg, f.name)))
        if isinstance(out.get("lasers"), dict) and not out["lasers"].get("channels"):
            out["lasers"].pop("channels", None)  # no wiring set: the lasers section as before
        if isinstance(out.get("camera"), dict) and not out["camera"].get("upside_down"):
            out["camera"].pop("upside_down", None)  # cameras the right way up: the camera section as before
        out["source"] = str(cfg.source) if cfg.source else None
        out["warnings"] = list(cfg.warnings)
        out["effective"] = {"projects_dir": str(self.projects_dir), "demo_dir": str(self.demo_dir),
                            "calibration": str(cfg.paths.calibration_path), "static_dir": str(self.static_dir),
                            "ui_built": (self.static_dir / "index.html").is_file(), "data_dir": str(self.data_dir),
                            "config_path": str(self.config_path), "printables_dir": str(cfg.paths.printables_path),
                            "sim_calibration": str(self.sim_calib_path)}
        from ohs import compute

        # one readable line (the Settings page lists `effective` as text); the structured form is
        # in /api/health under engine.compute
        out["effective"]["compute"] = compute.status()
        return out

    # ------------------------------------------------------------------ settings (M2)
    def set_camera_settings(self, index: int | None = None, swap_lr: bool | None = None,
                            upside_down: bool | None = None) -> dict:
        """Save ``camera.index`` / ``camera.swap_lr`` to the config file; used on the next connect.
        ``camera.upside_down`` (display and words only) holds at once, also during a scan or a calibration."""
        from ohs.app.config import ConfigError, set_config_values

        updates: dict[str, Any] = {}
        if index is not None:
            updates["index"] = int(index)
        if swap_lr is not None:
            updates["swap_lr"] = bool(swap_lr)
        turn = upside_down is not None and bool(upside_down) != bool(self.cfg.camera.upside_down)
        only_turn = upside_down is not None and index is None and swap_lr is None  # display only: any time
        with self._lock:
            if not only_turn and self.session is not None and self.session.active:
                raise ApiError(409, "A scan is running.", "Stop the scan before changing the camera settings.")
            if not only_turn and self.calibration.active:
                raise self.calibration.busy("Finish or cancel it before changing the camera settings.")
            if turn:
                updates["upside_down"] = bool(upside_down)
            if updates:
                try:
                    set_config_values({"camera": updates}, self.config_path, cfg=self.cfg)
                except (ConfigError, OSError) as e:
                    log.warning("the camera settings could not be saved to %s: %s", self.config_path, e)
                    raise ApiError(500, f"The camera settings could not be saved to the settings file "
                                        f"{self.config_path}.", SETTINGS_FILE_HINT) from e
        if turn:
            if upside_down:
                self.devices.upside_down_hint = None  # switched on: nothing left to offer
            self.publish_device()  # the app turns its pictures and its 3D view at once
        if set(updates) - {"upside_down"}:
            self.notify("info", "Camera settings saved"
                        + (". Connect the camera again to use them." if self.devices.source == "camera" else "."))
        elif turn:
            self.notify("info", "The pictures are now shown upright for cameras mounted upside down." if upside_down
                        else "The pictures are now shown as the cameras send them.")
        return self.settings()

    def offer_upside_down(self, source: str, vote: Any, publish: bool = True) -> None:
        """The notice "the cameras seem to be mounted upside down" (``source``: "scan" or "calibration"), offered
        when the setting is off and the motion sensor's ``vote`` (:class:`ohs.server.upright.UprightVote`) says so.
        Never switches the setting: the device state carries the offer until the setting is switched on."""
        if vote is None or self.cfg.camera.upside_down or self.devices.upside_down_hint is not None:
            return
        try:
            if not vote.says_turned():
                return
            c = vote.counts()
        except Exception:  # a notice only: never at the cost of the scan or the calibration
            log.exception("reading the motion sensor's vote failed")
            return
        log.info("the cameras seem to be mounted upside down (%s): %s", source, c)
        self.devices.upside_down_hint = {"source": str(source), "share": round(c["turned"] / max(c["counted"], 1), 2)}
        if publish:
            self.publish_device()

    def set_process_settings(self, thin_walls: str | None = None, stress_check: bool | None = None) -> dict:
        """Save ``process.thin_walls`` ("auto", "on" or "off") and ``process.stress_check`` (the viewer's stress
        check and lighter parts, FEATURE_PLAN X5) to the config file. The next mesh uses ``thin_walls``: a job reads
        its settings when it starts (:func:`process_params`); ``stress_check`` holds at once."""
        from ohs.app.config import ConfigError, set_config_values

        updates: dict[str, Any] = {}
        if thin_walls is not None:
            updates["thin_walls"] = str(thin_walls)
        if stress_check is not None:
            updates["stress_check"] = bool(stress_check)
        if updates:
            with self._lock:
                try:
                    set_config_values({"process": updates}, self.config_path, cfg=self.cfg)
                except (ConfigError, OSError) as e:
                    log.warning("the meshing settings could not be saved to %s: %s", self.config_path, e)
                    raise ApiError(500, f"The meshing settings could not be saved to the settings file "
                                        f"{self.config_path}.", SETTINGS_FILE_HINT) from e
            self.notify("info", "Meshing settings saved: the next mesh uses them." if set(updates) != {"stress_check"}
                        else ("Stress check turned on: it is in the viewer's tools." if stress_check
                              else "Stress check turned off."))
        return self.settings()

    def set_laser_settings(self, lines: list[str] | None = None, own_channels: bool | None = None,
                           brightness: dict[str, float] | None = None, channels: dict[str, str] | None = None) -> dict:
        """Save any of ``lasers.lines`` (the build's line lasers), ``lasers.own_channels`` (each
        laser on its own Pico channel), ``lasers.brightness`` (a laser's level in percent of its
        family's) and ``lasers.channels`` (which channel lights each laser, the whole map; {}: every
        laser on the channel its name gives) to the config file. The result is checked as the config
        checks it (422 when it is not a valid laser set). A change of ``lines`` without ``brightness``
        drops the brightness of lasers that are no longer listed, and without ``channels`` their wires
        (the whole map when the rest no longer fits); ``own_channels`` false without ``channels`` drops
        the map. ``lines``, ``own_channels`` and ``channels`` are refused during a scan or a calibration;
        ``brightness`` alone only during a calibration. The connected Pico takes the brightness and the
        wiring at once. Calibrated planes are never deleted: the setup then lists the configured
        lasers that have no plane yet (``calibration.lasers_missing``)."""
        from ohs.app.config import ConfigError, LasersConfig, set_config_values

        if lines is None and own_channels is None and brightness is None and channels is None:
            raise ApiError(422, "There is nothing to change in the line lasers.",
                           "Change the lasers, their wiring or their brightness, then save.")
        wiring = lines is not None or own_channels is not None or channels is not None
        with self._lock:
            cur = self.cfg.lasers
            new = LasersConfig(
                lines=list(cur.lines) if lines is None else [str(n) for n in lines],
                own_channels=bool(cur.own_channels) if own_channels is None else bool(own_channels),
                brightness={str(k): v for k, v in (brightness if brightness is not None else cur.brightness).items()},
                channels={str(k): v for k, v in (channels if channels is not None else cur.channels).items()})
            if brightness is None:  # lasers that are gone take their brightness with them
                new.brightness = {k: v for k, v in new.brightness.items() if k in new.lines}
            if channels is None:  # ... and their wires; a map that no longer fits, or wires shared in pairs: none
                new.channels = {k: v for k, v in new.channels.items() if k in new.lines} if new.own_channels else {}
                if new._channel_problems():
                    new.channels = {}
            problems = new.problems()
            if problems:
                log.info("line lasers refused: %s", "; ".join(problems))
                bright = all(p.startswith("lasers.brightness") for p in problems)
                wires = all(p.startswith("lasers.channels") for p in problems)
                if bright:
                    hint = "Give each laser's brightness in percent, from 0 to 100."
                elif wires:
                    hint = ("Pick a different wire (1 to 4) for each laser, under Wiring in Line lasers, with "
                            '"Each laser has its own wire" on.')
                else:
                    hint = "List every line laser once; each one is a vertical or a horizontal line."
                words = [_laser_words(p) for p in problems]
                detail = ("; ".join(words) if all(words) else
                          "A laser's brightness cannot be used." if bright else "These line lasers cannot be saved.")
                raise ApiError(422, detail, hint)
            what = "the line lasers" if wiring else "the laser brightness"
            if wiring and self.session is not None and self.session.active:
                raise ApiError(409, "A scan is running.", f"Stop the scan before changing {what}.")
            if self.calibration.active:
                raise self.calibration.busy(f"Finish or cancel it before changing {what}.")
            if wiring and self.jobs.active("selftest"):  # it lights each laser by its wire, as the settings were
                raise ApiError(409, "The self-test is running.", f"Wait until it has finished before changing {what}.")
            changes: dict[str, Any] = {}
            if new.lines != list(cur.lines):
                changes["lines"] = new.lines
            if new.own_channels != bool(cur.own_channels):
                changes["own_channels"] = new.own_channels
            if {k: float(v) for k, v in new.brightness.items()} != {k: float(v) for k, v in cur.brightness.items()}:
                changes["brightness"] = {k: float(v) for k, v in new.brightness.items()}
            had_wiring = bool(cur.channels)
            cleared = channels is None and had_wiring and not new.channels  # by a change of lines or own_channels
            if dict(new.channels) != dict(cur.channels):
                changes["channels"] = dict(new.channels)
            if changes:
                try:
                    set_config_values({"lasers": changes}, self.config_path, cfg=self.cfg)
                except (ConfigError, OSError) as e:
                    log.warning("the line lasers could not be saved to %s: %s", self.config_path, e)
                    raise ApiError(500, f"The line lasers could not be saved to the settings file "
                                        f"{self.config_path}.", SETTINGS_FILE_HINT) from e
        # the brightness and the wiring to the connected board (a change of lines alone only matters with a wiring)
        if changes.keys() & {"brightness", "own_channels", "channels"} or ("lines" in changes and had_wiring):
            safe_call("sending the laser brightness and wiring to the Pico",
                      lambda: self.devices.set_laser_scales(self.cfg.lasers.channel_scales(),
                                                            self.cfg.lasers.channel_families(),
                                                            self.cfg.lasers.wired()))
        cleared_words = (" The wires chosen under Wiring were cleared, so every laser is on the wire its name gives "
                         "again." if cleared else "")
        refit = ""
        if "channels" in changes and new.channels:  # a laser turned or swapped as well would not fit the planes
            calibrated = safe_call("reading the setup", lambda: self.setup.state()["calibration"]["lasers"])
            refit = " " + WIRING_REFIT_TEXT if calibrated else ""
        if "lines" in changes:
            n = len(new.lines)
            self.notify("info", f"Line lasers saved: {n} laser{'s' if n != 1 else ''}."
                        + ("" if not self.setup.state()["calibration"]["lasers_missing"] else
                           " Calibrate the lasers (the Lasers step in Setup) for the new ones.") + cleared_words)
        elif "own_channels" in changes:
            self.notify("info", "Laser wiring saved: " + ("each laser has its own wire." if new.own_channels
                                                          else "each pair of lasers shares one wire.") + cleared_words)
        elif "channels" in changes:
            self.notify("info", "Laser wiring saved: " + ("each laser is lit from the wire you chose." if new.channels
                                                          else "every laser is on the wire its name gives.") + refit)
        elif "brightness" in changes:
            self.notify("info", "Laser brightness saved.")
        safe_call("publishing the setup", self.setup.publish)
        safe_call("publishing the calibration", self.calibration.publish)
        return self.settings()
