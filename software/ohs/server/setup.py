"""The setup wizard's state (APP_API.md, "M2: setup and calibration"): ``GET /api/setup`` and friends.

**Targets.** The wizard calibrates the ``"device"`` (the configured calibration file,
``paths.calibration``) or, while the simulator is connected, the ``"sim"`` sandbox
(``<data_dir>/sim/calibration.json``). :meth:`SetupManager.target` picks it from the device.

**Persistence.** :class:`SetupStore` keeps ``<data_dir>/setup.json``: one section per target
(the dismissed flag, when the scanner / simulator was last connected, the last self-test, the
print check and the board scale (device only), what Studio recorded when it saved each
calibration part (:data:`PartInfo`), the last 2-minute check and the last launch check, with the
source it ran on) plus the manifest of the last generated printables and the health signs of the
last processed scans (``scan_health``, :meth:`SetupManager.record_scan_health`). The state's
``calibration_health`` joins them (``ohs.calib.health.status``, FEATURE_PLAN H3): it warns, it never
blocks a scan. Every change is written at once (temporary file +
rename), so a crash never leaves half a file; an unreadable file is set aside as
``setup.json.bad-<time>`` and the wizard starts over.

**Steps** (always all seven, in order; :meth:`SetupManager.state`):

* ``connect``: done once a camera (device target) or the simulator (sim target) connected;
* ``selftest``: done on PASS, warn on WARN or FAIL;
* ``print``: device: done when the print check is within 0.3 %, warn otherwise; sim: optional;
* ``stereo`` / ``lasers`` / ``imu``: from the target's calibration file;
* ``check``: done when the last check passed after the last save, warn when it failed.

**Print check** (:meth:`SetupManager.print_check`): the 100 mm bar as measured with calipers.
Within 0.3 % it is exact (scale 1). Up to 4 % the printer scaled the page: reprint at 100 %, or
``apply`` the measurement, which stores ``scale = measured / 100``. Beyond 4 %: measure again.
The scale multiplies ``square_mm`` and ``marker_mm`` only in the spec used for *calibration*
(:meth:`SetupManager.calib_spec`), never for printing.

**Devices probe** (:meth:`SetupManager.devices_probe`): ``list_cameras`` plus ``find_pico_port``.
The index the connected camera holds is not opened again (that could disturb it): its entry comes
from the running camera.

**Jobs**: :meth:`SetupManager.start_selftest` (kind ``selftest``, :mod:`ohs.server.selftest`)
and :meth:`SetupManager.start_printables` (kind ``printables``, :mod:`ohs.server.printables`;
a paper change is saved to ``board.paper`` first, with :func:`ohs.app.config.set_config_values`).

Locking: the store has its own lock and is only ever taken on its own (never while holding
another lock that a store caller might need). :class:`SetupManager` takes ``Studio._lock`` for
the self-test only: to refuse it during a scan or a calibration, and around marking the device
busy, disconnecting and reconnecting the camera.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ohs.server.jobs import failure_notice
from ohs.server.protocol import SETTINGS_FILE_HINT, ApiError, jsonable, now_iso

__all__ = ["SetupStore", "SetupManager", "STEP_IDS", "TARGETS", "ago", "parse_iso", "PRINT_OK_PCT", "PRINT_APPLY_PCT"]

log = logging.getLogger(__name__)

STEP_IDS = ("connect", "selftest", "print", "stereo", "lasers", "imu", "check")
TARGETS = ("device", "sim")
PARTS = ("stereo", "lasers", "imu")
#: grades saved only with Save anyway (below the quality bar): kept with the step, said in its checklist row
BELOW_GOOD = ("usable", "poor")
#: the wizard step's name, for "Do the Lasers step again." (the app's step titles, ui/src/lib/setup.ts)
STEP_TITLES = {"stereo": "Cameras", "lasers": "Lasers", "imu": "Motion sensor (IMU)"}
#: the health part (ohs.calib.health.PARTS) of each calibration step
HEALTH_PART = {"stereo": "cameras", "lasers": "lasers", "imu": "imu"}
STANDARD_LINES = ("vertical", "horizontal")  # the config's default [lasers] lines
PRINT_OK_PCT = 0.3  # |error| within this: the print is exact
PRINT_APPLY_PCT = 4.0  # up to this: a printer's scaling, the measurement can be used
BAR_MM = 100.0
MAX_CAMERA_INDEX = 8
FORMAT_VERSION = 1
SCAN_HEALTH_KEEP = 20  # processed scans kept in setup.json for the calibration's status (FEATURE_PLAN H3)
#: the laser step's line when a calibrated laser's sheet cannot measure depth (ohs.vision.laser.sheet_quality): its line
#: runs level with the cameras, or (in theory only) its upright sheet passes too close to them. Not "turn its lens": the
#: front lens is the focus; the whole laser turns in its holder (the build guide)
LASER_LEVEL_WORDS = ("The {names} {lasers} cannot measure depth: {its} {line} level with the cameras. Loosen {its} clamp "
                     "{screws}, rotate {each} whole laser (not its lens) a quarter turn in its holder so its line is "
                     "upright, tighten the {screws}, then calibrate the lasers again")
LASER_CLOSE_WORDS = ("The {names} {lasers} cannot measure depth: {its} {sheet} too close to the cameras. Check how "
                     "{it} {is_} mounted and aimed, then calibrate the lasers again")


# --------------------------------------------------------------------------- small helpers
def lasers_that_cannot_measure(calib: Any) -> str | None:
    """The laser step's words when calibrated lasers of ``calib`` cannot measure depth (their sheet
    passes nearly through a camera centre: ``ohs.vision.laser.measuring_planes``; scans leave them
    out), else None."""
    try:
        from ohs.server.calib_guide import line_label
        from ohs.vision.laser import is_line_name, measuring_planes

        planes = {n: p for n, p in (getattr(calib, "lasers", None) or {}).items() if is_line_name(n)}
        _, out = measuring_planes(planes, float(calib.stereo.baseline))
    except Exception:  # words only: the step reads as before
        log.exception("checking whether the calibrated lasers can measure failed")
        return None
    if not out:
        return None
    many = len(out) > 1
    words = LASER_LEVEL_WORDS if all(w.get("line") == "horizontal" for w in out.values()) else LASER_CLOSE_WORDS
    return words.format(names=" and the ".join(line_label(n) for n in out), lasers="lasers" if many else "laser",
                        its="their" if many else "its", line="lines run" if many else "line runs",
                        screws="screws" if many else "screw", each="each" if many else "the",
                        sheet="sheets pass" if many else "sheet passes",
                        it="they" if many else "it", is_="are" if many else "is")


#: the result page's pointers to its advice ("The advice below says which views.", "... (below)"), which Setup's
#: checklist does not show: left out of a kept verdict wherever they stand
_POINTERS = (re.compile(r"\s*The advice below says[^.]*\."), re.compile(r"\s*\(below\)"))
#: the verdicts' own fallbacks when no advice applied (calib_results: _stereo, _imu): in-session instructions too
_FALLBACKS = ("Start over with 15–25 views.", "Add a few more varied views.", "Record again.")
#: a closing sentence that tells the owner to do something in the session (add or drop views, record, press a button)
_INSTRUCTION = re.compile(r"(?:^|(?<=[.!?])\s+)(?:Add|Drop|Press|Record|Start over|Rotate|Keep the whole board|Hold the "
                          r"board|Calibrate again|Turn on|Check the)\b[^.!?]*[.!?]$")


def kept_verdict(verdict: str | None, advice: Any = ()) -> str:
    """The step's verdict as Setup keeps it after the session: without the result page's pointers to its advice and
    without the in-session advice it ends with (the result's ``advice`` texts, the fallbacks, any closing instruction),
    so only what it says about the calibration is left. The one place this is done (saved and shown)."""
    text = str(verdict or "")
    for p in _POINTERS:
        text = p.sub("", text)
    ends = [str(a.get("text") or "") for a in (advice or ()) if isinstance(a, dict)] + list(_FALLBACKS)
    text = text.strip()
    while text:
        cut = next((e for e in ends if e and text.endswith(e)), None)
        if cut is not None:
            text = text[: -len(cut)].rstrip()
            continue
        m = _INSTRUCTION.search(text)
        if m is None:
            break
        text = text[: m.start()].rstrip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def saved_below_words(kind: str, grade: str, verdict: str | None, again: bool = False) -> str:
    """The checklist row of a step saved below good with Save anyway: "Saved as poor: <what the step's verdict says>
    Do the Lasers step again." (poor: the one instruction), "Saved as usable: <what it says>" (usable: it works, no
    instruction). ``again``: the grade is today's check of a step saved before it, not the one it was saved with."""
    text = kept_verdict(verdict)
    if again:
        out = f"Judged again with today's stricter check: {grade}." + (f" {text}" if text else "")
    else:
        out = f"Saved as {grade}" + (f": {text}" if text else ".")
    if grade == "poor":
        out += f" Do the {STEP_TITLES.get(kind, kind)} step again."
    return out


def parse_iso(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def ago(when: str | None, now: datetime | None = None) -> str:
    """"today", "yesterday", "3 days ago" or "on 2026-10-01" (local dates)."""
    dt = parse_iso(when)
    if dt is None:
        return "some time ago"
    now = now or datetime.now(timezone.utc)
    days = (now.astimezone().date() - dt.astimezone().date()).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days} days ago"
    return f"on {dt.astimezone().date().isoformat()}"


def _mtime_iso(p: Path) -> str | None:
    try:
        return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    except OSError:
        return None


def _later(a: str | None, b: str | None) -> str | None:
    da, db = parse_iso(a), parse_iso(b)
    if da is None:
        return b
    if db is None:
        return a
    return a if da >= db else b


def _replace(tmp: Path, dst: Path) -> None:
    for attempt in range(50):  # Windows: a reader may hold the file for a moment
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


# --------------------------------------------------------------------------- persistence
def _empty_target() -> dict:
    return {"dismissed": False, "connect": None, "selftest": None, "print_check": None, "board_scale": 1.0,
            "parts": {k: None for k in PARTS}, "last_check": None, "launch_check": None, "launch_source": None}


class SetupStore:
    """``setup.json``: per-target setup progress plus the printables manifest. Thread-safe."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data = self._load()

    def _load(self) -> dict:
        data: dict = {}
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as e:
                bad = self.path.with_name(f"{self.path.name}.bad-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
                log.warning("cannot read %s (%s); setting it aside as %s and starting over", self.path, e, bad.name)
                try:
                    self.path.rename(bad)
                except OSError:
                    pass
                data = {}
        targets = data.get("targets") if isinstance(data.get("targets"), dict) else {}
        scans = data.get("scan_health") if isinstance(data.get("scan_health"), list) else []
        out = {"format_version": FORMAT_VERSION, "targets": {}, "printables": data.get("printables"),
               "scan_health": [s for s in scans if isinstance(s, dict)]}
        for t in TARGETS:
            sec = _empty_target()
            got = targets.get(t)
            if isinstance(got, dict):
                sec.update({k: v for k, v in got.items() if k in sec})
                parts = got.get("parts") if isinstance(got.get("parts"), dict) else {}
                sec["parts"] = {k: parts.get(k) for k in PARTS}
            out["targets"][t] = sec
        return out

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
        tmp.write_text(json.dumps(jsonable(self._data), indent=2), encoding="utf-8")
        _replace(tmp, self.path)

    def target(self, name: str) -> dict:
        with self._lock:
            return json.loads(json.dumps(jsonable(self._data["targets"][name])))

    def update(self, name: str, **fields: Any) -> None:
        with self._lock:
            sec = self._data["targets"][name]
            for k, v in fields.items():
                if k not in sec:
                    raise KeyError(k)
                sec[k] = v
            self._save()

    def set_part(self, name: str, part: str, info: dict | None) -> None:
        with self._lock:
            self._data["targets"][name]["parts"][part] = info
            self._save()

    def printables(self) -> dict | None:
        with self._lock:
            p = self._data.get("printables")
            return dict(p) if isinstance(p, dict) else None

    def set_printables(self, manifest: dict | None) -> None:
        with self._lock:
            self._data["printables"] = manifest
            self._save()

    def scan_health(self) -> list[dict]:
        """The last scans' health, newest recorded first (:meth:`add_scan_health`)."""
        with self._lock:
            return json.loads(json.dumps(jsonable(self._data["scan_health"])))

    def add_scan_health(self, entry: dict, keep: int = SCAN_HEALTH_KEEP) -> None:
        """Keep one processed scan's health (``ohs.calib.health.scan_item``), replacing that scan's
        earlier one; only the newest ``keep`` are kept, whatever their calibration."""
        ref = entry.get("scan")
        with self._lock:
            rest = [e for e in self._data["scan_health"] if ref is None or e.get("scan") != ref]
            self._data["scan_health"] = ([entry] + rest)[:keep]
            self._save()


# --------------------------------------------------------------------------- the manager
class SetupManager:
    """Setup state, print check and devices probe for the :class:`~ohs.server.studio.Studio`."""

    def __init__(self, studio: Any) -> None:
        from ohs.server import selftest

        self.st = studio
        self.store = SetupStore(Path(studio.data_dir) / "setup.json")
        self.selftest_seconds = selftest.CAMERA_SECONDS  # run_selftest's measurement and trigger windows
        self.stream_seconds = selftest.STREAM_SECONDS  # the simulator / replay stream checks
        # whether a calibration's laser sheets can correct the height between the cameras (mends_rows), by its content:
        # /api/setup is polled and the answer builds a full-resolution rectifier
        self._sheets_see_height: tuple[str, bool] | None = None
        # the saved lasers judged as the step judges today (_judged), by the calibration's content, for the same reason
        self._laser_judgement: tuple[tuple, dict | None] | None = None

    # ------------------------------------------------------------------ targets
    def target(self) -> str:
        return "sim" if self.st.devices.source == "sim" else "device"

    def calibration_path(self, target: str) -> Path:
        return self.st.sim_calib_path if target == "sim" else self.st.cfg.paths.calibration_path

    def load_calibration(self, target: str) -> Any:
        """The target's calibration, or None (missing or unreadable file)."""
        p = self.calibration_path(target)
        if not p.is_file():
            return None
        try:
            from ohs.types import ScannerCalibration

            return ScannerCalibration.load(p)
        except Exception as e:
            log.warning("cannot read the calibration %s: %s", p, e)
            return None

    def configured_lasers(self) -> tuple[str, ...]:
        """The build's line lasers (config ``[lasers] lines``)."""
        lasers = getattr(self.st.cfg, "lasers", None)
        return tuple(getattr(lasers, "lines", None) or STANDARD_LINES)

    def board_scale(self, target: str) -> float:
        if target == "sim":
            return 1.0
        try:
            s = float(self.store.target("device").get("board_scale") or 1.0)
        except (TypeError, ValueError):
            s = 1.0
        return s if 0.9 <= s <= 1.1 else 1.0

    def calib_spec(self, target: str) -> Any:
        """The board spec for calibration: the printed board, scaled by the measured print scale."""
        spec = self.st.cfg.board.spec()
        s = self.board_scale(target)
        if abs(s - 1.0) < 1e-9:
            return spec
        return dataclasses.replace(spec, square_mm=spec.square_mm * s, marker_mm=spec.marker_mm * s)

    def board_info(self, target: str) -> dict:
        b = self.st.cfg.board
        scale = self.board_scale(target)
        paper = {"letter": "Letter", "a4": "A4"}.get(str(b.paper).lower(), str(b.paper))
        # the markers' dictionary is the program's name for them, not shown (UX_PLAN R12): it stays in `dictionary`
        text = f"{b.squares_x} x {b.squares_y} squares of {b.square_mm:g} mm (markers {b.marker_mm:g} mm), printed on {paper}"
        if abs(scale - 1.0) > 1e-9:
            text += (f"; calibrated with your measured print scale of {scale * 100:.1f} % "
                     f"(squares of {b.square_mm * scale:.2f} mm)")
        return {"squares_x": int(b.squares_x), "squares_y": int(b.squares_y), "square_mm": float(b.square_mm),
                "marker_mm": float(b.marker_mm), "dictionary": str(b.dictionary), "paper": str(b.paper).lower(),
                "scale": float(scale), "describe": text}

    # ------------------------------------------------------------------ the state
    def state(self, target: str | None = None) -> dict:
        """``SetupState`` of ``target`` (default: the current one)."""
        target = target or self.target()
        sec = self.store.target(target)
        path = self.calibration_path(target)
        exists = path.is_file()
        calib = self.load_calibration(target) if exists else None
        modified = _mtime_iso(path) if exists else None
        backup = path.with_name(path.name + ".bak")
        lasers = sorted((calib.lasers or {}).keys()) if calib is not None else []
        configured = list(self.configured_lasers())
        parts = {k: None for k in PARTS}
        if calib is not None:
            have = {"stereo": True, "lasers": bool(lasers), "imu": calib.imu is not None}
            parts = {k: (sec["parts"].get(k) if have[k] else None) for k in PARTS}
            parts["lasers"] = self._judged(target, calib, parts["lasers"], modified)
        cal = {
            "path": str(path), "exists": exists, "modified": modified,
            "image_size": [int(v) for v in calib.stereo.image_size] if calib is not None else None,
            "baseline_mm": round(float(calib.stereo.baseline), 3) if calib is not None else None,
            "stereo": calib is not None, "lasers": lasers, "imu": bool(calib is not None and calib.imu is not None),
            "parts": parts, "backup": str(backup) if backup.is_file() else None,
            "lasers_configured": configured, "lasers_missing": [n for n in configured if n not in lasers],
        }
        dismissed = bool(sec.get("dismissed"))
        mends = self.mends_rows(calib)
        return {
            "target": target,
            "first_run": calib is None and not dismissed,
            "dismissed": dismissed,
            "steps": self._steps(target, sec, calib, cal, mends),
            "calibration": cal,
            "selftest": sec.get("selftest"),
            "print_check": sec.get("print_check") if target == "device" else None,
            "board": self.board_info(target),
            "launch_check": sec.get("launch_check"),
            "last_check": self._last_check(sec.get("last_check"), mends),
            "calibration_health": self._health(sec, calib, cal, mends),
        }

    def _judged(self, target: str, calib: Any, info: dict | None, modified: str | None = None) -> dict | None:
        """The lasers' record with today's judgement of the views they were solved from, when that is worse than what it
        was saved as (``grade``, ``verdict``, ``judged``: "again"); else ``info`` itself. For display: neither the
        record nor the calibration nor the recording is changed."""
        if calib is None or not calib.lasers:
            return info
        import dataclasses

        from ohs.calib import health
        from ohs.server import calib_carry

        base = (self.st.sim_dir if target == "sim" else self.st.cfg.paths.scans_path) / "calibration"
        turned = bool(getattr(getattr(self.st.cfg, "camera", None), "upside_down", False))
        key = (str(base), turned, health.calibration_key(dataclasses.replace(calib, id=None)))
        if self._laser_judgement is None or self._laser_judgement[0] != key:
            try:
                r = calib_carry.judge_lasers(base, calib, turned)
            except Exception:  # a display must never cost the setup state
                log.exception("judging the saved laser calibration again failed")
                r = None
            self._laser_judgement = (key, r)
        r = self._laser_judgement[1]
        rank = {"usable": 1, "poor": 2}
        if r is None or rank.get(r["grade"], 0) <= rank.get((info or {}).get("grade"), 0):
            return info
        when = ((calib.steps or {}).get("lasers") or {}).get("created") or calib.created or modified
        kept = info or {"when": when, "summary": "Laser lines calibrated", "session": None}
        return {**kept, "grade": r["grade"], "verdict": kept_verdict(r["verdict"], r["advice"]), "judged": "again"}

    def mends_rows(self, calib: Any) -> bool:
        """Whether Make mesh can correct a left/right height mismatch now: ``[process] self_calibrate`` on (off when not
        known) and a level laser in ``calib`` (:func:`ohs.server.calib_results.corrects_height`). A check that found
        one is read with this (:func:`ohs.calib.health.read_last_check`)."""
        if calib is None or not bool(getattr(getattr(self.st.cfg, "process", None), "self_calibrate", False)):
            return False
        import dataclasses

        from ohs.calib import health
        from ohs.server import calib_results

        # keyed on the calibration's numbers (its id left out: a carry-over or a file changed in place keeps it), so a
        # new save, a carry-over or changed lasers work it out again
        key = health.calibration_key(dataclasses.replace(calib, id=None))
        if self._sheets_see_height is None or self._sheets_see_height[0] != key:
            self._sheets_see_height = (key, calib_results.corrects_height(calib))
        return self._sheets_see_height[1]

    @staticmethod
    def _last_check(last: Any, mends: bool) -> Any:
        """The last check as the status reads it now (:func:`ohs.calib.health.read_last_check`: ``ok``, ``verdict`` and
        ``parts`` agree with ``calibration_health``), its ``rows_mended_px`` and ``verdict_unmended`` kept as recorded."""
        from ohs.calib.health import read_last_check

        read = read_last_check(last, mends)
        if read is last or not isinstance(read, dict):
            return last
        return {**read, **{k: last[k] for k in ("rows_mended_px", "verdict_unmended") if k in last}}

    def _health(self, sec: dict, calib: Any, cal: dict, mends: bool = False) -> dict | None:
        """The calibration's status (``ohs.calib.health.status``, FEATURE_PLAN H3): the launch check,
        the last 2-minute check and the last scans made with this calibration. None without one.
        A launch check from a replay judged the replay's own calibration, so it is left out."""
        if calib is None:
            return None
        from ohs.calib import health

        saved = calib.created
        for k in PARTS:
            info = cal["parts"].get(k)
            if isinstance(info, dict):
                saved = _later(saved, info.get("when"))
        lc = sec.get("launch_check") if sec.get("launch_source") != "replay" else None
        key = health.calibration_key(calib)
        scans = [e for e in self.store.scan_health() if e.get("calibration") == key]
        # a step saved below good with Save anyway (record_part): poor is "Check recommended" for its part
        grades = {HEALTH_PART[k]: info["grade"] for k, info in cal["parts"].items()
                  if isinstance(info, dict) and info.get("grade") in BELOW_GOOD}
        again = [HEALTH_PART[k] for k, info in cal["parts"].items() if isinstance(info, dict) and info.get("judged")]
        try:
            return health.status(saved=saved or cal["modified"], launch_check=lc, last_check=sec.get("last_check"),
                                 scans=scans, mends_rows=mends, saved_grades=grades, judged_again=again)
        except Exception as e:  # a status must never cost the setup state
            log.warning("the calibration status could not be made: %s", e, exc_info=True)
            return None

    def _steps(self, target: str, sec: dict, calib: Any, cal: dict, mends: bool = False) -> list[dict]:
        sim = target == "sim"

        def step(sid: str, state: str, summary: str, when: str | None = None) -> dict:
            return {"id": sid, "state": state, "summary": summary, "when": when}

        out = []
        con = sec.get("connect")
        if isinstance(con, dict) and con.get("when"):
            out.append(step("connect", "done", f"{con.get('summary') or 'Connected'}, {ago(con['when'])}", con["when"]))
        else:
            out.append(step("connect", "todo", "Connect the simulator" if sim else
                            "Connect the scanner (or try the simulator)"))
        st = sec.get("selftest")
        if isinstance(st, dict) and st.get("overall"):
            checks = [c for c in st.get("checks", []) if isinstance(c, dict)]
            n = sum(c.get("status") in ("PASS", "WARN", "FAIL") for c in checks)
            warn = [c.get("name", "?") for c in checks if c.get("status") == "WARN"]
            fail = [c.get("name", "?") for c in checks if c.get("status") == "FAIL"]
            when = st.get("when")
            if st["overall"] == "PASS":
                out.append(step("selftest", "done", f"All {n} checks passed, {ago(when)}", when))
            elif fail:
                out.append(step("selftest", "warn", f"Failed: {', '.join(fail[:3])} ({ago(when)})", when))
            else:
                w = f"{len(warn)} warning{'s' if len(warn) != 1 else ''}"
                out.append(step("selftest", "warn", f"{w}: {', '.join(warn[:3])} ({ago(when)})", when))
        else:
            out.append(step("selftest", "todo", "Check the simulated cameras and motion sensor" if sim else
                            "Test the cameras, the motion sensor, the lasers and dots and the trigger (1 minute)"))
        if sim:
            out.append(step("print", "optional", "Not needed: the simulator's board is virtual and exact"))
        else:
            pc = sec.get("print_check")
            if isinstance(pc, dict) and pc.get("when"):
                pct = 100.0 + float(pc.get("error_pct") or 0.0)
                if pc.get("ok"):
                    out.append(step("print", "done", f"Print scale exact ({pc.get('measured_mm'):.1f} mm bar), "
                                                     f"{ago(pc['when'])}", pc["when"]))
                elif abs(float(pc.get("scale") or 1.0) - 1.0) > 1e-9:
                    out.append(step("print", "warn", f"Printed at {pct:.1f} %: calibrating with your measurement",
                                    pc["when"]))
                else:
                    out.append(step("print", "warn", f"Printed at {pct:.1f} %: reprint at 100 % or use your measurement",
                                    pc["when"]))
            else:
                out.append(step("print", "todo", "Print the board, then measure its 100 mm bar"))
        parts = cal["parts"]
        modified = cal["modified"]

        def part_summary(kind: str, fallback: str) -> tuple[str, str | None]:
            info = parts.get(kind)
            if isinstance(info, dict) and info.get("when"):
                return f"{info.get('summary') or 'Calibrated'}, {ago(info['when'])}", info["when"]
            return f"{fallback}, {ago(modified)}" if modified else fallback, modified

        def done_row(kind: str, fallback: str) -> dict:
            """The row of a saved step: "done" as before, or, saved below good, what it was saved as."""
            s, w = part_summary(kind, fallback)
            info = parts.get(kind)
            grade = info.get("grade") if isinstance(info, dict) else None
            if grade not in BELOW_GOOD:
                return step(kind, "done", s, w)
            # usable works: a done row that says so; poor: a warning row with the one instruction
            return step(kind, "done" if grade == "usable" else "warn", saved_below_words(kind, grade, info.get("verdict"),
                                                                                      bool(info.get("judged"))), w)

        if calib is None:
            out.append(step("stereo", "todo", "Calibrate the two cameras with the board (about 5 minutes)"))
            out.append(step("lasers", "todo", "Calibrate the cameras first, then the laser lines"))
            out.append(step("imu", "todo", "Calibrate the cameras first, then the motion sensor"))
        else:
            rms = calib.stereo.rms
            text = f"Calibrated ({rms:.2f} px)" if rms == rms else "Calibrated"
            out.append(done_row("stereo", text))
            lasers = cal["lasers"]
            configured = cal["lasers_configured"]
            missing = cal["lasers_missing"]
            two = tuple(configured) == STANDARD_LINES
            # a calibrated laser that cannot measure depth (scans leave it out) is said whatever else the step says
            cannot = lasers_that_cannot_measure(calib) if lasers else None
            if not missing and cannot:  # every laser calibrated, but one cannot measure depth
                out.append(step("lasers", "warn", cannot, modified))
            elif not missing:
                out.append(done_row("lasers", "Both laser lines calibrated" if len(configured) == 2 else
                                    f"All {len(configured)} laser lines calibrated"))
            elif two and lasers:  # the two standard lasers: the words of the two-laser app
                other = "horizontal" if "vertical" in lasers else "vertical"
                out.append(step("lasers", "warn", f"Only the {lasers[0]} laser is calibrated: calibrate the "
                                                  f"{other} one too" + (f". {cannot}" if cannot else ""), modified))
            elif len(missing) < len(configured):
                from ohs.server.calib_guide import line_label

                names = " and the ".join(line_label(n) for n in missing)
                out.append(step("lasers", "warn", f"{len(configured) - len(missing)} of {len(configured)} lasers "
                                                  f"calibrated: calibrate the lasers again for the {names} "
                                                  f"laser{'s' if len(missing) > 1 else ''}"
                                                  + (f". {cannot}" if cannot else ""), modified))
            else:
                out.append(step("lasers", "todo", "Calibrate the laser lines with the board (about 3 minutes)"))
            if calib.imu is not None:
                out.append(done_row("imu", "Motion sensor calibrated"))
            else:
                out.append(step("imu", "todo", "Calibrate the motion sensor: hold still, then rotate (about 2 minutes)"))
        from ohs.calib.health import read_last_check

        last = read_last_check(sec.get("last_check"), mends)  # a height mismatch Make mesh corrects, as it stands now
        saved = None
        for k in PARTS:
            info = parts.get(k)
            if isinstance(info, dict):
                saved = _later(saved, info.get("when"))
        t_saved = parse_iso(saved or modified)
        t_check = parse_iso(last.get("when")) if isinstance(last, dict) else None
        if calib is None:
            out.append(step("check", "todo", "Check the calibration once it is done (2 minutes)"))
        elif t_check is not None and (t_saved is None or t_check >= t_saved):
            mended = last.get("rows_mended_px")
            mended = mended if isinstance(mended, (int, float)) else None
            if last.get("ok") and mended is not None:  # a height mismatch Make mesh corrects
                out.append(step("check", "done", f"Checked {ago(last['when'])}: left and right are off by "
                                                 f"{mended:.2f} px in height, which Make mesh can correct from each "
                                                 "scan's own laser lines", last["when"]))
            elif last.get("ok", False) is None and mended is not None:  # that, and the lasers were not checked
                out.append(step("check", "todo", f"At the last check ({ago(last['when'])}) left and right were off by "
                                                 f"{mended:.2f} px in height, and the lasers were not checked: turn the "
                                                 "lasers on, hold the board so each laser line crosses the white margin "
                                                 "around the pattern, and run the check again", last["when"]))
            elif last.get("ok"):
                out.append(step("check", "done", f"Calibration verified, {ago(last['when'])}", last["when"]))
            elif last.get("ok", False) is None:  # the cameras passed, the lasers were not checked: neither a pass nor a fail
                out.append(step("check", "todo", f"The cameras were fine at the last check ({ago(last['when'])}), but the lasers "
                                                 "were not checked: turn the lasers on, hold the board so each laser line crosses "
                                                 "the white margin around the pattern, and run the check again", last["when"]))
            else:
                out.append(step("check", "warn", f"The last check failed ({ago(last['when'])}): "
                                                 f"{last.get('verdict') or 'recalibrate'}", last["when"]))
        else:
            out.append(step("check", "todo", "Run the calibration check (2 minutes)"))
        return out

    def publish(self) -> None:
        self.st.hub.publish_json({"type": "setup", **self.state()})

    # ------------------------------------------------------------------ recording facts
    def dismiss(self, dismissed: bool) -> dict:
        self.store.update(self.target(), dismissed=bool(dismissed))
        self.publish()
        return self.state()

    def record_connect(self, source: str) -> None:
        """A camera or the simulator connected (``DeviceManager.on_connected``; replays do not count)."""
        if source not in ("camera", "sim"):
            return
        if source == "sim":
            summary = "Simulator connected"
            target = "sim"
        else:
            target = "device"
            dev = self.st.devices.state()
            info = (dev.get("camera") or {}).get("info", {})
            w, h = info.get("width"), info.get("height")
            size = f" ({w}x{h})" if w and h else ""
            pico = dev.get("pico") or {}
            if pico.get("connected"):
                fw = f" (firmware {pico['firmware']})" if pico.get("firmware") else ""
                summary = f"Cameras{size} and control board{fw} connected"
            else:
                summary = f"Cameras{size} connected, but no control board"
        self.store.update(target, connect={"when": now_iso(), "summary": summary})
        self.publish()

    def record_selftest(self, target: str, result: dict) -> None:
        self.store.update(target, selftest=result)
        self.publish()

    def record_launch_check(self, source: str, lc: dict) -> None:
        self.store.update("sim" if source == "sim" else "device", launch_check=lc, launch_source=str(source))
        self.publish()

    def record_last_check(self, target: str, ok: bool | None, verdict: str, parts: list[str] | None = None,
                          rows_mended_px: float | None = None, verdict_unmended: str | None = None) -> None:
        """The 2-minute check's result; ``parts``: the parts it found off (cameras, lasers, imu), for the
        calibration's status to name (kept only when given). ``ok`` None: the cameras passed and the lasers were
        not checked (neither a pass nor a fail). ``rows_mended_px``: the height mismatch it found that Make mesh
        corrects (the result's, :func:`ohs.server.calib_results.build_result`; kept only when given), with
        ``verdict_unmended``: what the check would have said without that (the status says it when the band no longer
        applies, :func:`ohs.calib.health.read_last_check`)."""
        last: dict[str, Any] = {"when": now_iso(), "ok": None if ok is None else bool(ok), "verdict": str(verdict)}
        if parts is not None:
            last["parts"] = [str(p) for p in parts]
        if rows_mended_px is not None:
            last["rows_mended_px"] = float(rows_mended_px)
            if verdict_unmended:
                last["verdict_unmended"] = str(verdict_unmended)
        self.store.update(target, last_check=last)

    def record_scan_health(self, pid: str, sid: str, report: dict, recording: str | Path | None = None) -> None:
        """Keep what a tracked scan saw of its calibration (FEATURE_PLAN H3), for the status of the
        calibration it was made with: the scan's time (when it was recorded), its health signs and
        which calibration (the block's ``id``, else the recording's calibration by its numbers)."""
        from ohs.calib import health

        block = report.get("health") if isinstance(report, dict) else None
        key = (block.get("calibration") or {}).get("id") if isinstance(block, dict) else None
        if not key and recording is not None:
            from ohs.io.recording import RecordingReader

            key = health.calibration_key(RecordingReader(recording).calibration())
        when = None
        try:
            when = self.st.projects.scan_entry(pid, sid).get("created")
        except Exception:  # an unknown scan: the time it was processed
            pass
        item = health.scan_item(report, when=when or now_iso(), scan={"project_id": pid, "scan_id": sid},
                                calibration=key)
        if item is None:
            return
        item["processed"] = now_iso()
        self.store.add_scan_health(item)
        self.publish()

    def record_part(self, target: str, part: str, summary: str, session: str | None, grade: str | None = None,
                    verdict: str | None = None) -> None:
        """Keep a saved step. ``grade``/``verdict``: the result's, kept only below good (saved with Save anyway:
        usable or poor), so a good save's record is as before; a record without them reads as before."""
        info: dict[str, Any] = {"when": now_iso(), "summary": summary, "session": session}
        if grade in BELOW_GOOD:
            info["grade"] = str(grade)
            if verdict:
                info["verdict"] = str(verdict)
        self.store.set_part(target, part, info)

    def part_grade(self, target: str, part: str) -> tuple[str | None, str | None]:
        """``(grade, verdict)`` kept with a saved step below good, else ``(None, None)``; for the lasers today's
        judgement when it is worse (:meth:`_judged`)."""
        info = self.store.target(target)["parts"].get(part)
        if part == "lasers":
            info = self._judged(target, self.load_calibration(target), info)
        if not isinstance(info, dict) or info.get("grade") not in BELOW_GOOD:
            return None, None
        return info["grade"], info.get("verdict")

    def drop_part(self, target: str, part: str) -> None:
        self.store.set_part(target, part, None)

    # ------------------------------------------------------------------ print check
    def print_check(self, measured_mm: float, apply: bool = False) -> dict:
        """Check the printed 100 mm bar (stored for the device: the print is physical)."""
        m = float(measured_mm)
        if not (m > 0 and m < 1000):
            raise ApiError(400, f"{m:g} mm is not a plausible length for the 100 mm bar.",
                           "Measure the bar between its outer edges with calipers and type the reading in mm.")
        err = (m - BAR_MM) / BAR_MM * 100.0
        pct = m / BAR_MM * 100.0
        square = float(self.st.cfg.board.square_mm)
        scale, ok, can_apply = 1.0, False, False
        if abs(err) <= PRINT_OK_PCT:
            ok = True
            verdict = (f"Your print is accurate: the bar measures {m:.2f} mm ({err:+.2f} %). "
                       "The board is ready for calibration.")
        elif abs(err) <= PRINT_APPLY_PCT:
            can_apply = True
            base = (f"Your printer scaled the page by {err:+.1f} % (it printed at {pct:.1f} %: the 100 mm bar "
                    f"measures {m:.2f} mm).")
            if apply:
                scale = m / BAR_MM
                verdict = (base + f" Using your measurement: the app calibrates with squares of {square * scale:.2f} mm. "
                                  "For the best result, reprint at 100 % / Actual size.")
            else:
                verdict = (base + " Reprint it at 100 % / Actual size (turn off “Fit to page”), or use your "
                                  "measurement and the app calibrates with the measured size.")
        else:
            verdict = (f"The bar measures {m:.2f} mm, {abs(err):.1f} % off: more than a printer scales a page. Measure "
                       "again between the outer edges of the bar; if it really is that far off, reprint at 100 % / "
                       "Actual size.")
        pc = {"measured_mm": round(m, 3), "error_pct": round(err, 3), "ok": ok, "scale": round(scale, 6),
              "verdict": verdict, "can_apply": can_apply, "when": now_iso()}
        self.store.update("device", print_check=pc, board_scale=float(scale))
        log.info("print check: %.2f mm (%+.2f %%), scale %.4f", m, err, scale)
        self.publish()
        return pc

    # ------------------------------------------------------------------ self-test job
    def start_selftest(self) -> Any:
        """The ``selftest`` job (:mod:`ohs.server.selftest`): camera path or stream checks by source."""
        from ohs.server import selftest

        st = self.st
        with st._lock:
            if st.session is not None and st.session.active:
                raise ApiError(409, "A scan is running.", "Stop the scan before running the self-test.")
            if st.calibration.active:
                raise st.calibration.busy("Finish or cancel the calibration first.")
            if st.jobs.active("selftest"):
                raise ApiError(409, "The self-test is already running.", "Wait for it to finish.")
            if st.devices.busy:
                busy = str(st.devices.busy).strip().rstrip(".…")
                raise ApiError(409, f"The scanner is busy: {busy[:1].lower() + busy[1:]}.", "Wait until it has finished.")
            st.end_aim()  # the trigger's aim light goes off before the self-test, even while it waits in the queue
            source = st.devices.source
        target = "sim" if source == "sim" else "device"

        def run(ctx: Any) -> dict:
            def message(text: str) -> None:
                ctx.progress(None, text, force=True)

            def progress(f: float) -> None:
                ctx.progress(f)

            if source in ("sim", "replay"):
                checks = selftest.run_stream_selftest(st.devices, source, message, progress, lambda: ctx.cancelled,
                                                      seconds=float(self.stream_seconds))
                res = selftest.result_dict(checks, source)
            else:
                with st._lock:
                    if (st.session is not None and st.session.active) or st.calibration.active:
                        raise ApiError(409, "A scan or a calibration started meanwhile.", "Run the self-test again later.")
                    was_connected = st.devices.source == "camera"
                    st.devices.set_busy("Running the self-test…")
                    try:
                        if was_connected:
                            st.devices.disconnect("running the self-test")
                    except BaseException:
                        st.devices.set_busy(None)
                        raise
                try:
                    checks = selftest.run_camera_selftest(st.cfg, st.devices.camera_factory, st.devices.pico_factory,
                                                          message, progress, seconds=float(self.selftest_seconds))
                finally:
                    with st._lock:
                        st.devices.set_busy(None)
                        if was_connected:
                            message("Connecting the camera again…")
                            try:
                                st.devices.connect("camera")
                            except ApiError as e:
                                st.notify("error", f"The camera could not be connected again after the self-test. {e}")
                res = selftest.result_dict(checks, "camera")
            self.record_selftest(target, {k: v for k, v in res.items() if k != "message"})
            return res

        def done(job: Any) -> None:
            if job.state == "done" and job.result:
                level = {"PASS": "info", "WARN": "warn", "FAIL": "error"}.get(job.result.get("overall"), "info")
                st.notify(level, job.result.get("message", "Self-test finished"))
            elif job.state == "failed":
                st.notify("error", failure_notice(job, "The self-test could not run."))

        return st.jobs.submit("selftest", run, message="Starting the self-test…", on_done=done)

    # ------------------------------------------------------------------ printables
    def printables_state(self) -> dict:
        from ohs.server import printables

        cfg = self.st.cfg
        return printables.listing(self.store.printables(), cfg.paths.printables_path, cfg.board.paper)

    def start_printables(self, paper: str | None = None) -> Any:
        """The ``printables`` job; a paper change is saved to ``board.paper`` first."""
        from ohs.app.config import ConfigError, set_config_values
        from ohs.server import printables

        st = self.st
        cfg = st.cfg
        if st.jobs.active("printables"):
            raise ApiError(409, "The printables are already being made.", "Wait for them to finish.")
        paper = str(paper or cfg.board.paper).lower()
        if paper not in ("letter", "a4"):
            raise ApiError(400, "The app knows two paper sizes only.", "Pick Letter or A4.")
        if paper != str(cfg.board.paper).lower():
            try:
                set_config_values({"board": {"paper": paper}}, st.config_path, cfg=cfg)
            except (ConfigError, OSError) as e:
                log.warning("the paper size could not be saved to %s: %s", st.config_path, e)
                raise ApiError(500, f"The paper size could not be saved to the settings file {st.config_path}.",
                               SETTINGS_FILE_HINT) from e
        spec = cfg.board.spec()  # as configured: a measured print scale never changes the print
        out = cfg.paths.printables_path
        tag_mm = float(cfg.markers.tag_mm)
        dpi = int(st.printables_mask_dpi)

        def run(ctx: Any) -> dict:
            def progress(f: float, msg: str) -> None:
                ctx.check()
                ctx.progress(f, msg, force=True)

            try:
                manifest = printables.generate(out, spec, paper, tag_mm=tag_mm, mask_dpi=dpi, progress=progress)
            except OSError as e:
                log.warning("the printables could not be written to %s: %s", out, e)
                raise ApiError(500, f"The printables could not be saved in {out}.",
                               "Check the free disk space and that no other program has these files open, then try "
                               "again.") from e
            self.store.set_printables(manifest)
            listing = printables.listing(manifest, out, paper)
            return {**listing, "message": f"Printables ready: {len(listing['files'])} files in {out}."}

        return st.jobs.submit("printables", run, message="Preparing the printables…")

    def printable_file(self, name: str) -> tuple[Path, str]:
        from ohs.server import printables

        return printables.file_path(self.store.printables(), name)

    def open_printables(self) -> dict:
        from ohs.server import printables

        state = self.printables_state()
        folder = Path(state["dir"])
        return {"opened": bool(printables.open_folder(folder)), "dir": str(folder)}

    # ------------------------------------------------------------------ devices probe
    def devices_probe(self) -> dict:
        cfg = self.st.cfg
        dev = self.st.devices
        in_use = dev.camera_index()
        backend = str(cfg.camera.backend)
        cams: list[dict] = []
        try:
            if in_use is None:
                from ohs.devices.camera import list_cameras

                found = list_cameras(MAX_CAMERA_INDEX, backend)
            else:
                found = probe_cameras([i for i in range(MAX_CAMERA_INDEX) if i != in_use], backend)
        except Exception as e:
            log.warning("probing the cameras failed: %s", e)
            found = []
        if in_use is not None:
            info = dev.camera_info()
            found = [e for e in found if int(e.get("index", -1)) != in_use]
            found.append({"index": in_use, "width": info.get("width", 0), "height": info.get("height", 0),
                          "fps": info.get("fps", 0.0), "fourcc": info.get("fourcc", ""), "in_use": True})
        for e in sorted(found, key=lambda x: int(x.get("index", 0))):
            w, h = int(e.get("width") or 0), int(e.get("height") or 0)
            idx = int(e.get("index", 0))
            cams.append({"index": idx, "width": w, "height": h, "fps": float(e.get("fps") or 0.0),
                         "fourcc": str(e.get("fourcc") or ""), "name": e.get("name"),
                         "stereo_like": bool(h > 0 and w / h >= 2.5), "configured": idx == int(cfg.camera.index),
                         "in_use": bool(e.get("in_use", False))})
        port = None
        hello_port = dev.pico_hello().get("port")
        try:
            from ohs.devices.pico import find_pico_port

            port = find_pico_port()
        except Exception as e:
            log.warning("looking for the Pico failed: %s", e)
        # the port Connect opens (Pico.open): the one set in the settings first (a board behind a USB-serial chip, an
        # ESP32's CH343, is never found by itself), then the one found by itself
        set_port = str(getattr(cfg.pico, "port", None) or "") or None
        set_port_missing = False
        if set_port is not None:
            try:
                from serial.tools import list_ports

                there = {str(p.device).upper() for p in list_ports.comports()}
                set_port_missing = set_port.upper() not in there
                if set_port_missing and "/" in set_port:  # a link to the device (/dev/serial/by-id/...)
                    set_port_missing = not Path(set_port).exists()
            except Exception as e:  # cannot list the ports: take the setting as it is
                log.warning("listing the serial ports failed: %s", e)
        port = None if set_port_missing else (set_port or port or hello_port)
        notes = []
        if not cams:
            notes.append("No camera found: plug the scanner's USB cable into a USB 3 port on the PC and press Refresh. "
                         "No hardware yet? Connect the simulator.")
        elif not any(c["stereo_like"] for c in cams):
            notes.append("None of the cameras looks like the scanner's side-by-side cameras (2,560 × 800): check that the "
                         "scanner is plugged in, then pick it by its index.")
        if set_port_missing:
            notes.append(f"The control board's port set in the settings, {set_port}, is not there: plug the board in, or "
                         "correct the port in the settings (or clear it, so that the app looks for the board by itself).")
        elif port is None:
            notes.append("The control board (Pico or ESP32) was not found: connect its data USB cable (some cables only "
                         "charge) and flash the firmware (firmware/README.md).")
        return {"cameras": cams, "pico_port": port, "configured_index": int(cfg.camera.index),
                "note": " ".join(notes) or None}


def probe_cameras(indices: list[int], backend: str = "auto") -> list[dict]:
    """``list_cameras`` for the given indices only (the one in use is never opened twice)."""
    import cv2

    from ohs.devices import camera as cam

    api = cam._backend_candidates(backend)[0]
    found: list[dict] = []
    with cam._quiet_opencv():
        for i in indices:
            cap = cv2.VideoCapture(int(i), api)
            try:
                if not cap.isOpened():
                    continue
                entry: dict[str, Any] = {
                    "index": int(i), "backend": cam._backend_name(cap, api),
                    "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps": float(cap.get(cv2.CAP_PROP_FPS)), "fourcc": cam._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)),
                }
                name = cam._v4l2_device_name(int(i))
                if name:
                    entry["name"] = name
                found.append(entry)
            finally:
                cap.release()
    return found
