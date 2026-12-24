"""Carry the laser and motion sensor calibration over to a new camera calibration (calkeep, 2026-12-17).

The laser planes and the motion sensor's mounting (``R_ci``) are kept in frame C, the *rectified* left camera
(:class:`ohs.types.StereoCalibration`: ``C = R1 * raw left``, its origin the left camera's centre). Both solves
take from the camera calibration only the left camera's rays: the board's pose on the rectified left picture
(``K_rect``, no distortion), and for the lasers the line pixels' rays (the right picture only filters them, by
the baseline). So a new camera calibration does not change where the lasers or the motion sensor are on the
scanner; it changes the frame they are written in, and the left camera's ray for each pixel.

:func:`carry` brings each part over, best way first:

1. **Worked out again** (``"resolved"``): the kept recording of the step the saved part came from is solved again
   with the new camera calibration, by the step's own flow (``capture.run_flow``) and grading
   (``calib_results.build_result``). A part carried before names its recording (``steps[kind]["carried"]``);
   otherwise the recording is found by what it says of itself, not by its age: its own
   ``calibration.json`` has the cameras the part was solved with (the old ones) and its report
   (``calib_report_<kind>.json``) has the very planes (or ``R_ci``) that were saved. That also makes sure it is
   this scanner, with this laser set and wiring. This equals the user doing the step again **if the lasers and
   the motion sensor have not moved against the left camera since that recording, and the left camera's lens
   (focus) has not changed**: the pictures would be the same.
2. **Moved over** (``"transformed"``): no such recording (or it cannot be read): the saved values are re-expressed
   through the change of frame C, ``M = R1_new R1_old^T`` (planes: ``n' = M n``, same ``d``; ``R_ci' = M R_ci``).
   For the motion sensor this is exact under the same assumption (its solve only needs frame C's rotation; the
   time offset is between two clocks and the gyro's rest reading is in the sensor's own axes), so while the left camera
   is described as before the motion sensor is only turned. When the left camera's calibration changed (tonight's
   recalibration: focal length +0.95 %), the board turns seen in its pictures change too: solved again, ``R_ci`` came
   out 0.35 deg from the turned one, so then its kept recording is solved again like the lasers'. The motion
   sensor's test is the left camera's ray change at 300 mm (:func:`left_ray_change`): it is a turn, so how far the
   rays turn is what matters. For the lasers moving over also keeps the old left camera's rays, and a laser point
   is where a ray meets the laser's sheet, which it meets at a shallow angle (the laser sits beside the camera):
   a small ray change moves the point several times as far. So the planes' test is the point shift itself
   (:func:`laser_point_shift`: the same pixels through the old cameras and old planes and through the new cameras
   and moved planes, over the scan's depths, p95 of the worst laser); the planes are carried only when that is
   small (:data:`TRANSFORM_OK_MM`). Moves add up: the record keeps the running total since the step's own last
   solve (``shift_mm_total``), and it is the total that meets the limit.

A part is kept only when it grades at least "usable"; otherwise it is dropped and the user is told why and which
step to do again. Planes of lasers no longer in the laser settings are left out (and said). ``carried`` records
what was done (kept in the calibration file's ``steps``).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

log = logging.getLogger(__name__)

GOOD_ENOUGH = ("excellent", "good", "usable")
#: how far (mm, p95 of the worst laser, :func:`laser_point_shift`; added up over carries) moving the planes over
#: may shift the laser points and keep their grade
TRANSFORM_GOOD_MM = 0.15
#: ... and still be carried, as "usable" at best (the laser step's usable fit is under 0.3 mm); the motion sensor is
#: turned while its left camera ray change at 300 mm stays under this (added up the same way)
TRANSFORM_OK_MM = 0.3
#: the depths the laser points are compared over: the scan's (``ohs.vision.depth.DepthParams``, 150 to 450 mm),
#: wider than the laser step's own views (200 to 400 mm), as the planes are used over the scan's depths
POINT_DEPTH_MM = (150.0, 450.0)
IMU_FLOW_FRAMES = 600  # as the motion sensor step (ohs.server.calibration.IMU_FLOW_FRAMES)
MATCH_DEG = 1e-3  # a report's plane / R_ci is the saved one (the file keeps 16 digits)
MATCH_MM = 1e-3
MAX_RECORDINGS = 40  # newest folders of a kind looked at
STEP_NUMBER = {"lasers": 5, "imu": 6}
PART_WORDS = {"lasers": "laser calibration", "imu": "motion sensor calibration"}
RECORDING_WORDS = {"lasers": "laser views", "imu": "motion sensor recording"}


# --------------------------------------------------------------------------- geometry
def frame_change(old_stereo: Any, new_stereo: Any) -> np.ndarray:
    """``M`` with ``X_C_new = M X_C_old`` for the same physical left camera."""
    return np.asarray(new_stereo.R1, np.float64) @ np.asarray(old_stereo.R1, np.float64).T


def left_ray_change(old_stereo: Any, new_stereo: Any, depth_mm: float = 300.0) -> dict:
    """How far apart the old and the new calibration put the left camera's ray of the same pixel (a grid over the
    picture), as the shift at ``depth_mm``: ``{"median_mm", "p95_mm", "max_mm", "max_deg"}``."""
    import cv2

    w, h = (int(v) for v in new_stereo.image_size)
    u, v = np.meshgrid(np.linspace(0.5, w - 1.5, 33), np.linspace(0.5, h - 1.5, 21))
    px = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2).astype(np.float64)

    def rays(st: Any) -> np.ndarray:
        xy = cv2.undistortPoints(px, np.asarray(st.K1, np.float64), np.asarray(st.D1, np.float64)).reshape(-1, 2)
        r = np.concatenate([xy, np.ones((len(xy), 1))], 1)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    a, b = rays(old_stereo), rays(new_stereo)
    ang = np.arccos(np.clip(np.sum(a * b, 1), -1.0, 1.0))
    shift = depth_mm * np.tan(ang)
    return {"median_mm": round(float(np.median(shift)), 4), "p95_mm": round(float(np.percentile(shift, 95)), 4),
            "max_mm": round(float(shift.max()), 4), "max_deg": round(float(np.degrees(ang.max())), 5)}


def _left_rays_c(st: Any, px: np.ndarray) -> np.ndarray:
    """The left camera's rays of the pixels ``px`` (N x 2) in frame C of ``st``."""
    import cv2

    xy = cv2.undistortPoints(px.reshape(-1, 1, 2), np.asarray(st.K1, np.float64),
                             np.asarray(st.D1, np.float64)).reshape(-1, 2)
    r = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    return r @ np.asarray(st.R1, np.float64).T


def laser_point_shift(old_stereo: Any, new_stereo: Any, planes: dict,
                      depth_mm: tuple[float, float] = POINT_DEPTH_MM) -> dict:
    """How far moving ``planes`` over to ``new_stereo`` moves the laser points: for a grid of pixels, the point
    where the old left ray meets the old plane against the point where the new ray meets the moved plane (both in
    the new frame C), where the old point lies within ``depth_mm``. ``{"p95_mm", "max_mm", "median_mm"}`` of the
    worst laser (by p95), ``"worst"`` (its name), ``"per"`` (each laser's p95), ``"depth_mm"`` and
    ``"unmeasured"``: the lasers no grid pixel sees within ``depth_mm`` while the left camera changed (their shift
    is not known: a carry must refuse them, never count them as no shift). With the left camera described as
    before, every laser's shift is exactly 0."""
    w, h = (int(v) for v in new_stereo.image_size)
    u, v = np.meshgrid(np.linspace(0.5, w - 1.5, 161), np.linspace(0.5, h - 1.5, 101))
    px = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)
    a, b = _left_rays_c(old_stereo, px), _left_rays_c(new_stereo, px)
    M = frame_change(old_stereo, new_stereo)
    near, far = float(depth_mm[0]), float(depth_mm[1])
    same_left = all(np.allclose(np.asarray(getattr(old_stereo, k), np.float64),
                                np.asarray(getattr(new_stereo, k), np.float64), rtol=0.0, atol=1e-12)
                    for k in ("K1", "D1"))
    per: dict = {}
    unmeasured: list[str] = []
    for name, pl in planes.items():
        if same_left:
            per[name] = (0.0, 0.0, 0.0)
            continue
        n = np.asarray(pl.normal, np.float64)
        d = float(pl.d)
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = -d / (a @ n)
            tb = -d / (b @ (M @ n))
        xa = ta[:, None] * a
        ok = np.isfinite(ta) & np.isfinite(tb) & (ta > 0) & (tb > 0) & (xa[:, 2] >= near) & (xa[:, 2] <= far)
        if ok.sum() < 3:
            unmeasured.append(name)
            continue
        dist = np.linalg.norm(xa[ok] @ M.T - tb[ok, None] * b[ok], axis=1)
        per[name] = (float(np.percentile(dist, 95)), float(dist.max()), float(np.median(dist)))
    worst = max(per, key=lambda k: per[k][0]) if per else None
    p95, mx, med = per[worst] if worst else (0.0, 0.0, 0.0)
    return {"p95_mm": round(p95, 4), "max_mm": round(mx, 4), "median_mm": round(med, 4), "worst": worst,
            "per": {k: round(x[0], 4) for k, x in per.items()}, "depth_mm": [near, far], "unmeasured": unmeasured}


def transform_planes(planes: dict, M: np.ndarray) -> dict:
    from ohs.types import LaserPlane

    return {k: LaserPlane(p.name, M @ np.asarray(p.normal, np.float64), float(p.d), p.rms, p.n_points)
            for k, p in planes.items()}


def _plane_angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    c = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(min(1.0, c))))


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _same_stereo(a: Any, b: Any) -> bool:
    try:
        return all(np.allclose(np.asarray(getattr(a, k), np.float64), np.asarray(getattr(b, k), np.float64),
                               rtol=0.0, atol=1e-9) for k in ("K1", "D1", "K2", "D2", "R", "T"))
    except Exception:
        return False


# --------------------------------------------------------------------------- the recordings
def _read_json(p: Path) -> dict | None:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _matches(kind: str, report: dict, saved: Any) -> bool:
    """Does the recording's report hold the very values that were saved?"""
    if kind == "lasers":
        lasers = report.get("lasers") or {}
        for name, plane in saved.items():
            e = lasers.get(name) or {}
            if e.get("normal") is None or e.get("d") is None:
                return False
            if (_plane_angle_deg(e["normal"], plane.normal) > MATCH_DEG
                    or abs(abs(float(e["d"])) - abs(float(plane.d))) > MATCH_MM):
                return False
        return bool(saved)
    R = report.get("R_ci")
    if R is None:
        return False
    try:
        d = _rot_deg(np.asarray(R, np.float64).reshape(3, 3) @ np.asarray(saved.R_ci, np.float64).T)
    except (ValueError, TypeError):
        return False
    return d <= MATCH_DEG


def find_recording(base: Path, kind: str, old: Any) -> Path | None:
    """The newest kept recording of step ``kind`` under ``base`` that the saved part of ``old`` was solved from:
    made with the same cameras (its ``calibration.json``) and with the saved values in its report."""
    from ohs.types import ScannerCalibration

    saved = old.lasers if kind == "lasers" else old.imu
    if not saved:
        return None
    try:
        folders = sorted((p for p in Path(base).glob(f"{kind}-*") if p.is_dir()), key=lambda p: p.name, reverse=True)
    except OSError:
        return None
    for rec in folders[:MAX_RECORDINGS]:
        report = _read_json(rec / f"calib_report_{kind}.json")
        if report is None or not _matches(kind, report, saved):
            continue
        try:
            made_with = ScannerCalibration.load(rec / "calibration.json")
        except Exception:
            continue
        if _same_stereo(made_with.stereo, old.stereo):
            return rec
    return None


def judge_lasers(base: Path, calib: Any, turned: bool = False) -> dict | None:
    """The laser planes of ``calib`` judged as the Lasers step judges today, from the kept report of the views they were
    solved from (:func:`calib_results.judge_again`): the step's result, or None (no such recording, or a report too
    old). Only reads."""
    from ohs.server import calib_results

    rec = find_recording(base, "lasers", calib)
    report = _read_json(rec / "calib_report_lasers.json") if rec is not None else None
    if report is None:
        return None
    return calib_results.judge_again(dict(calib.lasers), report, lines=tuple(calib.lasers), turned=turned)


def _spec_of(meta: dict, fallback: Any) -> Any:
    """The board as the recording was made with it (its print scale included)."""
    from ohs.calib.board import CharucoSpec

    b = meta.get("board") or {}
    try:
        return CharucoSpec(int(b["squares_x"]), int(b["squares_y"]), float(b["square_mm"]), float(b["marker_mm"]),
                           str(b["dictionary"]))
    except (KeyError, TypeError, ValueError):
        return fallback


def local_time(iso: str | None) -> str | None:
    """``"23:22"`` (today), else ``"17 December, 23:22"``, in the PC's own time."""
    if not iso:
        return None
    try:
        t = datetime.fromisoformat(str(iso))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t = t.astimezone()
    now = datetime.now().astimezone()
    return t.strftime("%H:%M") if t.date() == now.date() else f"{t.day} {t.strftime('%B')}, {t.strftime('%H:%M')}"


# --------------------------------------------------------------------------- carrying
def _resolve(kind: str, rec: Path, new_stereo: Any, spec: Any, paper: str, lines: Sequence[str],
             progress: Callable[[int, int], None] | None) -> tuple[Any, dict, dict]:
    """The step's own flow and grading on ``rec`` with the new cameras: ``(value, report, result)``."""
    from ohs.app import capture
    from ohs.server import calib_results
    from ohs.types import ScannerCalibration

    meta = _read_json(rec / "meta.json") or {}
    calib = ScannerCalibration(new_stereo)
    if kind == "lasers":
        names = tuple(meta.get("lasers") or lines)
        value, report = capture.run_flow("lasers", rec, _spec_of(meta, spec), calib, paper=str(meta.get("paper") or paper),
                                         progress=progress, lasers=names)
        result = calib_results.build_result("lasers", value, report, lines=names)
    else:
        n = int(meta.get("n_frames") or 0)
        step = max(1, math.ceil(n / IMU_FLOW_FRAMES)) if n else 1
        value, report = capture.run_flow("imu", rec, _spec_of(meta, spec), calib, step=step, progress=progress)
        result = calib_results.build_result("imu", value, report)
    return value, report, result


def carry_part(kind: str, old: Any, new_stereo: Any, *, base: Path, spec: Any, paper: str = "letter",
               lines: Sequence[str] = (), progress: Callable[[int, int], None] | None = None,
               cancelled: type[BaseException] | None = None, resolve: bool = True) -> dict | None:
    """Carry one part (``"lasers"`` or ``"imu"``) of ``old`` over to ``new_stereo``; None when ``old`` has none.

    Returns ``{"kind", "value" (planes dict / ImuCalibration, None when not carried), "carried" (the record for the
    file, None when not carried), "how", "recording", "recorded", "grade_before", "grade_after", "words"}``."""
    saved = old.lasers if kind == "lasers" else old.imu
    if not saved:
        return None
    out: dict = {"kind": kind, "value": None, "carried": None, "how": None, "recording": None, "recorded": None,
                 "grade_before": None, "grade_after": None, "words": "", "left_out": []}
    if kind == "lasers" and lines:
        # lasers no longer in the laser settings are left out, as a laser step would (capture.merge_calibration)
        out["left_out"] = sorted(n for n in saved if n not in tuple(lines))
        saved = {n: p for n, p in saved.items() if n in tuple(lines)}
        if not saved:
            out["words"] = (f"The {PART_WORDS[kind]} could not be carried over: none of its lasers is in the laser "
                            f"settings now. Calibrate the lasers again (step {STEP_NUMBER[kind]}).")
            return out
    # carried before: the recording it was worked out from then is the one (its report has the older planes)
    before = (((old.steps or {}).get(kind) or {}).get("carried") or {}) if getattr(old, "steps", None) else {}
    if not isinstance(before, dict):
        before = {}
    r0 = before.get("recording") if isinstance(before.get("recording"), str) else None
    rec = None
    ray = left_ray_change(old.stereo, new_stereo)
    out["ray_change"] = ray
    out["prior_mm"] = _prior_total(before)
    if kind == "imu" and (out["prior_mm"] + ray["p95_mm"] <= TRANSFORM_OK_MM or not resolve):
        # the left camera is described (nearly) as before: the motion sensor is turned, and no recording is solved
        # again (its recording, when kept, only says from when and how good it was)
        found = find_recording(base, kind, old) if resolve else None
        src = found or (Path(r0) if r0 and (Path(r0) / "meta.json").is_file() else None)
        out["grade_before"] = before.get("grade_after")
        if src is not None:
            report0 = _read_json(src / f"calib_report_{kind}.json") or {}
            out.update(recording=str(src), recorded=(_read_json(src / "meta.json") or {}).get("created"),
                       grade_before=out["grade_before"] or (report0.get("studio") or {}).get("grade"))
        return _moved_over(kind, old, new_stereo, saved, out, None, before, keep_source=True)
    # the lasers always, the motion sensor when the left camera's calibration changed (its pictures then give other
    # board turns: measured 0.35 deg on the owner's 2026-12-17 recalibration, fx +0.95 %): worked out again
    if kind == "lasers":
        out["point_shift"] = laser_point_shift(old.stereo, new_stereo, saved)
    if resolve:
        if r0 and (Path(r0) / f"calib_report_{kind}.json").is_file() and (Path(r0) / "meta.json").is_file():
            rec = Path(r0)
        else:
            rec = find_recording(base, kind, old)
    out["grade_before"] = before.get("grade_after")
    reason = None
    if rec is not None:
        report0 = _read_json(rec / f"calib_report_{kind}.json") or {}
        meta = _read_json(rec / "meta.json") or {}
        out.update(recording=str(rec), recorded=meta.get("created"),
                   grade_before=out["grade_before"] or (report0.get("studio") or {}).get("grade"))
        try:
            value, _report, result = _resolve(kind, rec, new_stereo, spec, paper, lines, progress)
        except Exception as e:
            if cancelled is not None and isinstance(e, cancelled):
                raise
            log.warning("carry: the %s recording %s could not be solved again: %s", kind, rec, e)
            reason = "unreadable"
        else:
            grade = str(result.get("grade"))
            out.update(how="resolved", grade_after=grade)
            if grade in GOOD_ENOUGH:
                if kind == "lasers":
                    value = {n: p for n, p in (value or {}).items() if n in saved}
                out["value"] = value
                out["words"] = words(out)
                out["carried"] = _record(out)
                return out
            reason = "poor"
            out["resolved_grade"] = grade
    # moved over through the change of frame C: no recording, or it could not be solved again, or it came out worse
    # than usable
    return _moved_over(kind, old, new_stereo, saved, out, reason, before)


def _prior_total(before: dict) -> float:
    """The shift moved-over carries added up since the part's own step last solved it (0 after a solve)."""
    if before.get("how") != "transformed":
        return 0.0
    t = before.get("shift_mm_total")
    return float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t > 0 else 0.0


def _moved_over(kind: str, old: Any, new_stereo: Any, saved: Any, out: dict, reason: str | None, before: dict,
                keep_source: bool = False) -> dict:
    M = frame_change(old.stereo, new_stereo)
    if reason is None and not keep_source:
        out.update(recording=None, recorded=None, grade_before=before.get("grade_after"))
    out.update(how="transformed", grade_after=out["grade_before"], value=None)
    limit = TRANSFORM_GOOD_MM if reason == "poor" else TRANSFORM_OK_MM
    if kind == "imu":
        from ohs.types import ImuCalibration

        imu = old.imu
        out["shift_mm"] = float(out["ray_change"]["p95_mm"])
        out["value"] = ImuCalibration(M @ np.asarray(imu.R_ci, np.float64), float(imu.time_offset),
                                      np.asarray(imu.gyro_bias, np.float64).copy())
    else:
        shift = out.get("point_shift") or laser_point_shift(old.stereo, new_stereo, saved)
        out["point_shift"] = shift
        out["shift_mm"] = float(shift["p95_mm"])
    out["shift_mm_total"] = float(out.get("prior_mm") or 0.0) + out["shift_mm"]
    if kind == "lasers":
        total = out["shift_mm_total"]
        if total > TRANSFORM_GOOD_MM:
            out["grade_after"] = "usable" if total <= TRANSFORM_OK_MM else "poor"
        out["unmeasured"] = list(out["point_shift"].get("unmeasured") or [])
        if out["unmeasured"]:  # how far their points move is not known: never carried as if nothing moved
            out["grade_after"] = "poor"
        elif total <= limit:
            out["value"] = transform_planes(saved, M)
    out["reason"] = reason
    out["words"] = words(out)
    out["carried"] = _record(out) if out["value"] is not None else None
    return out


def _record(p: dict) -> dict:
    rec = {"how": p["how"], "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "recording": p.get("recording"), "recorded": p.get("recorded"),
           "grade_before": p.get("grade_before"), "grade_after": p.get("grade_after")}
    if p.get("resolved_grade"):
        rec["resolved_grade"] = p["resolved_grade"]
    if p["how"] == "transformed" and p.get("shift_mm") is not None:
        # lasers: the point shift (p95 of the worst laser, mm); motion sensor: the left camera's ray change at 300 mm
        rec["shift_mm"] = round(float(p["shift_mm"]), 4)
        rec["shift_mm_total"] = round(float(p["shift_mm_total"]), 4)
    if p.get("left_out"):
        rec["left_out"] = list(p["left_out"])
    return rec


def words(p: dict, saved: bool = True) -> str:
    """Plain sentences: what was carried and from when, or why the step must be done again (and the lasers left
    out as no longer in the laser settings)."""
    if p.get("how") is None and p.get("words"):  # nothing to carry (no laser of it in the settings): said as made
        return str(p["words"])
    text = _words(p, saved)
    if p.get("left_out"):
        from ohs.server.calib_results import _label

        gone = [f"the {_label(n)}" for n in p["left_out"]]
        names = gone[0] if len(gone) == 1 else ", ".join(gone[:-1]) + " and " + gone[-1]
        text += (f" {names[0].upper()}{names[1:]} laser{'s are' if len(gone) > 1 else ' is'} no longer in the laser "
                 f"settings, so {'their' if len(gone) > 1 else 'its'} old calibration was not kept.")
    return text


def _words(p: dict, saved: bool) -> str:
    part = PART_WORDS[p["kind"]]
    step = STEP_NUMBER[p["kind"]]
    when = local_time(p.get("recorded"))
    src = f"your {RECORDING_WORDS[p['kind']]} of {when}" if when else f"your {RECORDING_WORDS[p['kind']]}"
    was = f" (it was {p['grade_before']})" if p.get("grade_before") and p.get("grade_before") != p.get("grade_after") else ""
    head = f"The {part} was carried over to the new camera calibration" if saved else \
        f"Saving carries the {part} over to the new camera calibration"
    if p["how"] == "resolved":  # kept only when at least usable
        return f"{head}: it was worked out again from {src} and came out {p['grade_after']}{was}."
    reason = p.get("reason")
    if reason == "poor":
        lost = f"worked out again from {src} it came out {p.get('resolved_grade')}"
    elif reason == "unreadable":
        lost = f"{src} could not be read again"
    else:
        lost = "no recording of that step could be used"
    shift = p.get("shift_mm")
    total = p.get("shift_mm_total")
    earlier = (total is not None and shift is not None and total - shift > 1e-6)
    if p["kind"] == "imu":
        if total is not None and total > TRANSFORM_OK_MM:  # the left camera changed: turning is not enough any more
            # at most the turn of the left camera's view: its shift at 300 mm (p95, added up) as an angle
            deg = math.degrees(math.atan(total / 300.0))
            return (f"{head}: {lost}, so it was turned with the new camera calibration. The left camera's calibration "
                    f"changed too, so it may be off by up to about {deg:.1f}°: calibrate the motion sensor again "
                    f"when you can (step {STEP_NUMBER['imu']}).")
        made = f" (from {src}" + (f", {p['grade_before']})" if p.get("grade_before") else ")") if p.get("recorded") else ""
        how_much = ("the left camera is described as before" if not total or total < 0.01 else
                    f"the left camera's view moved by about {total:.2f} mm at 300 mm"
                    + (" with the earlier carries" if earlier else ""))
        return f"{head}{made}: it was turned with the new camera calibration, as {how_much}."
    by = ""
    if shift is not None:
        by = f" by up to {shift:.2f} mm" + (f" ({total:.2f} mm with the earlier carries)" if earlier else "")
    if p["value"] is not None:
        if total is not None and total < 0.01:
            return (f"{head}: {lost}, so the laser lines were moved over with the change of the camera calibration; "
                    "the left camera is described as before, so the laser points stay where they were.")
        return (f"{head}: {lost}, so the laser lines were moved over with the change of the left camera's "
                f"calibration, which shifts most laser points{by}.")
    if p.get("unmeasured"):
        from ohs.server.calib_results import _label

        names = " and the ".join(_label(n) for n in p["unmeasured"])
        return (f"The {part} could not be carried over: {lost}, and the left camera's calibration changed, while "
                f"how far the points of the {names} laser{'s' if len(p['unmeasured']) > 1 else ''} would move could "
                f"not be worked out. Calibrate the lasers again (step {step}).")
    return (f"The {part} could not be carried over: {lost}, and the left camera's calibration changed too much "
            f"(most laser points would shift{by}). Calibrate the lasers again (step {step}).")


def carry(old: Any, new_stereo: Any, *, base: Path, spec: Any, paper: str = "letter", lines: Sequence[str] = (),
          progress: Callable[[str, int, int], None] | None = None,
          cancelled: type[BaseException] | None = None, resolve: bool = True) -> dict:
    """Both parts: ``{"base_id", "lasers": part or None, "imu": part or None}`` (:func:`carry_part`); ``resolve``
    False: moved over only (no recording is solved again: instant)."""
    out: dict = {"base_id": getattr(old, "id", None) if old is not None else None, "lasers": None, "imu": None}
    if old is None:
        return out
    for kind in ("lasers", "imu"):
        prog = (lambda k, n, _kind=kind: progress(_kind, k, n)) if progress is not None else None
        out[kind] = carry_part(kind, old, new_stereo, base=base, spec=spec, paper=paper, lines=lines, progress=prog,
                               cancelled=cancelled, resolve=resolve)
    return out


def summary(p: dict) -> str:
    """The Setup step's short line for a carried part ("Carried over to the new cameras ...")."""
    if p["how"] == "resolved":
        when = local_time(p.get("recorded"))
        return (f"Carried over to the new cameras: worked out again from the {RECORDING_WORDS[p['kind']]}"
                + (f" of {when}" if when else "") + f" ({p['grade_after']})")
    return "Carried over to the new cameras (moved over with the camera calibration)"


def apply(new: Any, old: Any, carried: dict) -> Any:
    """``new`` (a fresh stereo-only calibration, ``capture.merge_calibration``) with the carried parts and their
    records in ``steps`` (the step's own time and temperature kept: that is when the part was measured)."""
    from dataclasses import replace

    lasers = dict(new.lasers)
    imu = new.imu
    steps = {k: dict(v) for k, v in (new.steps or {}).items()}
    for kind in ("lasers", "imu"):
        p = carried.get(kind)
        if not p or p.get("value") is None:
            continue
        if kind == "lasers":
            lasers = dict(p["value"])
        else:
            imu = p["value"]
        before = dict(((old.steps or {}) if old is not None else {}).get(kind) or {})
        steps[kind] = {"created": before.get("created"), "temperature_c": before.get("temperature_c"),
                       "carried": p["carried"]}
    order = {k: steps[k] for k in ("stereo", "lasers", "imu") if k in steps}
    return replace(new, lasers=lasers, imu=imu, steps=order or None)
