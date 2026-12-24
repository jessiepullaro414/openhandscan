"""Plain-language calibration results (``CalibResult``, APP_API.md) from the engine's reports.

:func:`build_result` turns ``capture.run_flow``'s ``(value, report)`` into a grade
(excellent / good / usable / poor / failed), a headline, a one- or two-sentence verdict, metric
rows with their targets and a "what this means" note, advice items with an action for the UI's
buttons, and ``per_view`` errors mapped back to the session's view indices (``bad`` marks the
outliers). Grades:

* **stereo**: excellent = rms < 0.3 px, coverage > 60 % in both cameras, rectification row error
  < 0.2 px and scale error < 0.3 %, >= 12 views and a tilt of >= 20 deg; good = rms < 0.5 px,
  coverage > 60 % and a passing rectification check (< 0.3 px, < 0.5 %); usable = rms < 1 px,
  coverage > 40 %, row error < 0.5 px; else poor. A baseline with the wrong sign (OpenCV
  ``x_right = R x_left + T``: a left camera on the left has ``T_x < 0``) means left and right are
  swapped: grade failed, with the advice to turn on "Swap left and right" (Setup, Connect).
* **lasers**: excellent = both planes from the white margin, median residual < 0.05 mm, >= 6
  views each; good = both, < 0.15 mm, margin only; usable = both, < 0.3 mm (or a plane that needed
  the printed pattern too); poor = one plane only, or worse residuals; failed = none. "Both" means
  every configured laser (``[lasers] lines``, the report's ``names``): with four lasers, a missing
  plane makes the result poor. Excellent and good also need no check recommended for any laser (the fit's own warnings,
  ``ohs.calib.laser_planes.fit_checks``) and each laser seen near and far (:func:`missing_ends`) in at least 4 views that
  fit: else usable, "Not enough views yet" when nothing else is short. ``planes`` lists every configured laser with its fit. A laser whose
  sheet cannot measure depth (it passes nearly through a camera centre, the report's ``sheet``:
  ``ohs.vision.laser.sheet_quality``) makes the result poor too, whatever its fit, with a sentence
  saying what to turn; a weak one gets a warning only.
* **imu**: excellent = the engine's verdict good, residual < 0.1 deg and the board seen in >= 90 %
  of the frames; good = verdict good; usable = residual < 0.5 deg and < 20 % outliers; else poor.
* **check**: good (excellent with wide margins) when the engine says the calibration holds,
  else poor. A check is never saved. On the simulator the engine's IMU part is ignored: the
  simulator's check moves the board in front of a still scanner, and that part assumes a still
  board. (A check's snapshot recording holds no IMU samples anyway, like ``ohs calibrate check``.)

On the simulator, :func:`sim_truth` compares the estimate with the virtual scanner's true
calibration (adapted from ``tests/test_e2e_calibration.py``): planes and ``R_ci`` are compared in
the *raw* left camera frame (``n_raw = R1^T n``, ``R_raw = R1^T R_ci``), because an estimated
stereo calibration rectifies into a slightly different frame C than the true one.
``sim_truth_values`` (extra) holds the numbers behind the rows.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Sequence

import numpy as np

# the limits of a "good" camera calibration (see stereo_checks)
from ohs.calib.stereo import GOOD_COVERAGE as STEREO_COVERAGE  # > this share of each picture
from ohs.calib.stereo import GOOD_RMS_PX as STEREO_RMS_PX  # < this fit
from ohs.calib.stereo import GOOD_TILT_DEG as STEREO_TILT_DEG  # a view tilted at least this much
from ohs.calib.stereo import GOOD_VIEWS as STEREO_VIEWS  # at least this many views used

__all__ = ["build_result", "failed_result", "plain_error", "swapped", "sim_truth", "part_summary", "REPORT_URL",
           "KIND_NAMES"]

log = logging.getLogger(__name__)

REPORT_URL = "/api/calibration/report.json"
KIND_NAMES = {"stereo": "Camera calibration", "lasers": "Laser calibration", "imu": "Motion sensor calibration",
              "check": "Calibration check"}
_SAVEABLE = ("excellent", "good", "usable", "poor")
STANDARD_LINES = ("vertical", "horizontal")  # the config's default [lasers] lines


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def metric(label: str, value: str, ok: bool | None, help: str) -> dict:
    return {"label": label, "value": value, "ok": ok, "help": help}


def advice(text: str, action: str | None = None) -> dict:
    return {"text": text, "action": action}


def _result(kind: str, grade: str, headline: str, verdict: str, metrics: list, adv: list, per_view: list | None = None,
            truth: tuple[list, dict] | None = None) -> dict:
    ok = grade in ("excellent", "good")
    return {"kind": kind, "ok": ok, "grade": grade, "headline": headline, "verdict": verdict, "metrics": metrics,
            "advice": adv, "per_view": per_view or [], "sim_truth": truth[0] if truth else None,
            "sim_truth_values": truth[1] if truth else None,
            "can_save": kind != "check" and grade in _SAVEABLE, "report_url": REPORT_URL}


def plain_error(e: BaseException | str) -> str:
    """An engine error message in plain words (capitalised, no ">=", degrees as deg -> °). A message
    that reads like a program's (an exception's class name, code, a path:
    :func:`~ohs.server.protocol.plain_reason`) gives a fixed sentence instead; it is in the log."""
    from ohs.server.protocol import plain_reason

    s = str(e).strip()
    s = s.replace(">=", "at least").replace("deg ", "° ").replace("`ohs calibrate stereo`", "the camera calibration")
    s = re.sub(r"\(15-25 recommended\)", "(15–25 recommended)", s)
    s = plain_reason(s, "The calibration could not be worked out from these views")
    return s[:1].upper() + s[1:] if s else "The calibration failed"


_FAIL_HINT = {
    "stereo": "Add views where both cameras see the whole board, then press Finish & calibrate again.",
    "lasers": "Add views where both laser lines cross the white margin around the pattern, then try again.",
    "imu": "Record again: hold still for 2 s, then rotate slowly about all three axes with the board in view.",
    "check": "Add views at different distances with both laser lines on the page, then try again.",
}


def failed_result(kind: str, reason: str, hint: str | None = None) -> dict:
    hint = hint or _FAIL_HINT.get(kind, "")
    action = "start_over" if kind == "imu" else "add_views"
    verdict = reason.rstrip(".") + "."
    return _result(kind, "failed", f"{KIND_NAMES.get(kind, 'Calibration')} failed", verdict, [],
                   [advice(hint, action)] if hint else [])


def swapped(stereo: Any) -> bool:
    """True if the right camera is on the left (``T_x > 0``): the images are swapped."""
    try:
        return float(np.asarray(stereo.T, np.float64).reshape(3)[0]) > 0.0
    except Exception:
        return False


# --------------------------------------------------------------------------- per view
def _stereo_per_view(report: dict, view_ids: Sequence[int]) -> list[dict]:
    frames = list(report.get("frame_indices") or [])
    by_pair = {}
    for row in report.get("per_view_errors") or []:
        p = int(row.get("pair", -1))
        if 0 <= p < len(frames):
            by_pair[int(frames[p])] = max(float(row.get("left", 0.0)), float(row.get("right", 0.0)))
    rejected = set()
    for row in report.get("views_rejected") or []:
        p = int(row.get("pair", -1))
        if 0 <= p < len(frames):
            rejected.add(int(frames[p]))
    errs = [e for e in by_pair.values() if math.isfinite(e)]
    med = float(np.median(errs)) if errs else 0.0
    limit = max(2.0 * med, 0.5)
    out = []
    for vid in view_ids:
        e = by_pair.get(int(vid))
        bad = int(vid) in rejected or (e is not None and e > limit)
        if e is None and not bad:
            continue
        out.append({"index": int(vid), "error_px": None if e is None else round(e, 3), "bad": bool(bad)})
    return out


def _laser_per_view(report: dict, view_ids: Sequence[int]) -> list[dict]:
    rows = list(report.get("per_frame") or [])
    obs_frame = [int(r["index"]) for r in rows if r.get("board")]
    weak: set[int] = set()
    for entry in (report.get("lasers") or {}).values():
        for o in entry.get("per_observation") or []:
            i = int(o.get("index", -1))
            n, k = int(o.get("n_points", 0)), int(o.get("n_inliers", 0))
            if 0 <= i < len(obs_frame) and n > 0 and k < 0.5 * n:
                weak.add(obs_frame[i])
    ids = set(int(v) for v in view_ids)
    by_view: dict[int, dict] = {}
    for r in rows:
        # a view captured one laser at a time has a row per laser ("view" says whose): the view is
        # bad when any of them is, and its error is the largest
        idx = int(r["view"]) if r.get("view") is not None else int(r.get("index", -1))
        if idx not in ids:
            continue
        e = _num(r.get("reproj_rms_px"))
        bad = (not r.get("board")) or int(r.get("index", -1)) in weak
        cur = by_view.setdefault(idx, {"index": idx, "error_px": None, "bad": False})
        if e is not None and (cur["error_px"] is None or e > cur["error_px"]):
            cur["error_px"] = round(e, 3)
        cur["bad"] = bool(cur["bad"] or bad)
    return list(by_view.values())


# --------------------------------------------------------------------------- stereo
#: the limits of a "good" camera calibration (STEREO_*, imported above) are the engine's own (``ohs.calib.stereo``)
#: and the rectification check's (RECT_*): the grade below and the capture screen's live checklist
#: (:func:`stereo_checks`) both use these.
#: what "not worked out yet" says in a live row (the capture screen, before the first fit)
STEREO_PENDING = {"fit": "after 4 views", "height": "after 4 views", "scale": "after 4 views"}


def stereo_checks(report: dict, turned: bool = False, pending: dict | None = None) -> list[dict]:
    """The rows the grade of a camera calibration judges, each ``{key, label, value, ok, help}``, from a report of
    the engine (``calibrate_stereo`` plus its rectification check) or of the capture screen's live fit (the same
    numbers; a missing one gives ``ok`` None and the ``pending`` words). The result's metric rows and the capture
    screen's checklist are these rows: a calibration whose rows are all green (a scale not measured aside) is
    graded good or better. Keys: fit, coverage_left, coverage_right, views, tilt, height, scale; and "swapped"
    (always red) when the report says the cameras are swapped (the live fit: right camera on the left)."""
    lw, rw = ("right", "left") if turned else ("left", "right")
    pending = pending or {}
    rms = _num(report.get("rms"))
    cov_l, cov_r = _num(report.get("coverage_left")), _num(report.get("coverage_right"))
    used = int(report.get("views_used", 0) or 0)
    total = int(report.get("views_total", used) or 0)
    tilt = _num(report.get("max_tilt_deg"))
    rc = report.get("rectification_check") or {}
    dv, scale = _num(rc.get("mean_abs_dv_px")), _num(rc.get("scale_error_pct"))
    cov_want, rms_want = f"want > {100 * STEREO_COVERAGE:.0f} %", f"want < {STEREO_RMS_PX:g} px"

    def row(key: str, label: str, value: str, ok: bool | None, help: str) -> dict:
        return {"key": key, **metric(label, value, ok, help)}

    def cov(key: str, side: str, c: float | None, help: str) -> dict:
        return row(key, f"Coverage, {side} camera",
                   pending.get(key, "no view yet") if c is None else f"{100 * c:.0f} % of the image ({cov_want})",
                   None if c is None else c > STEREO_COVERAGE, help)

    return [
        row("fit", "How well the corners fit",
            pending.get("fit", "not worked out") if rms is None else f"{rms:.2f} px ({rms_want})",
            None if rms is None else rms < STEREO_RMS_PX,
            "How far the detected corners are from where the calibration puts them. Lower is better."),
        cov("coverage_left", lw, cov_l,
            "How much of the picture the board corners reached. The image corners and edges pin down the lens."),
        cov("coverage_right", rw, cov_r, f"The same for the {rw} camera."),
        row("views", "Views used", f"{used} of {total} (aim for 15–25)", used >= STEREO_VIEWS,
            "Views where both cameras saw enough of the board."),
        row("tilt", "Largest tilt", pending.get("tilt", "no view yet") if tilt is None
            else f"{tilt:.0f}° (want {STEREO_TILT_DEG:.0f}–45°)",
            None if tilt is None else tilt >= STEREO_TILT_DEG,
            "Tilted views fix the focal length; flat views alone cannot."),
        row("height", "Left/right height mismatch",
            pending.get("height", "not measured") if dv is None else f"{dv:.2f} px (want < {RECT_DV_PX:g} px)",
            None if dv is None else dv < RECT_DV_PX,
            "The same point must sit at the same height in the left and the right picture."),
        row("scale", "Scale error",
            pending.get("scale", "not measured") if scale is None else f"{scale:+.2f} % (want within ±{RECT_SCALE_PCT:g} %)",
            None if scale is None else abs(scale) < RECT_SCALE_PCT,
            "The board size measured by the cameras against its printed size: checks the distance between the "
            "cameras and the print."),
    ] + ([row("swapped", "Left and right cameras", "swapped", False,
              "The picture of the right camera arrives as the left one, so this calibration would be unusable. Turn on "
              "“Swap left and right” in Setup, Connect, connect again and start over.")]
         if report.get("swapped") else [])


def _stereo(value: Any, report: dict, view_ids: Sequence[int], truth: tuple | None, turned: bool = False) -> dict:
    # [camera] upside_down: the engine's left camera is the person's right one (the words only)
    lw, rw = ("right", "left") if turned else ("left", "right")
    rms = float(report.get("rms", float("nan")))
    cov_l, cov_r = float(report.get("coverage_left", 0.0)), float(report.get("coverage_right", 0.0))
    used = int(report.get("views_used", 0))
    rejected = len({int(r.get("pair", -1)) for r in report.get("views_rejected") or []})
    tilt = float(report.get("max_tilt_deg", 0.0))
    base = float(report.get("baseline_mm", np.linalg.norm(np.asarray(value.T))))
    rc = report.get("rectification_check") or {}
    dv, scale = _num(rc.get("mean_abs_dv_px")), _num(rc.get("scale_error_pct"))
    per_view = _stereo_per_view(report, view_ids)
    n_bad = sum(v["bad"] for v in per_view)
    cov = min(cov_l, cov_r)
    rect_ok = dv is not None and dv < RECT_DV_PX and (scale is None or abs(scale) < RECT_SCALE_PCT)
    checks = {r.pop("key"): r for r in stereo_checks({"rms": rms, "coverage_left": cov_l, "coverage_right": cov_r,
                                                      "views_used": used, **report, "max_tilt_deg": tilt,
                                                      "views_total": int(report.get("views_total", len(view_ids)))},
                                                     turned)}
    metrics = [
        checks["fit"], checks["coverage_left"], checks["coverage_right"], checks["views"],
        metric("Views rejected", f"{rejected}", rejected == 0,
               "Views the solver dropped because they did not fit the others (blur, glare or a bent board)."),
        checks["tilt"],
        metric("Distance between the cameras", f"{base:.2f} mm", None,
               "About 60 mm on the OpenHandScan head."),
        checks["height"], checks["scale"],
    ]
    adv: list[dict] = []
    if swapped(value):
        grade = "failed"
        headline = "Left and right cameras are swapped"
        verdict = ("The picture of the right camera arrives as the left one, so this calibration is unusable. Turn on "
                   "“Swap left and right” in Setup, Connect, connect again and start over.")
        adv.append(advice("Turn on “Swap left and right” in Setup, Connect, connect again, then start the camera "
                          "calibration over.", "start_over"))
        return _result("stereo", grade, headline, verdict, metrics, adv, per_view, truth)
    if rms < 0.3 and cov > STEREO_COVERAGE and dv is not None and dv < 0.2 and (scale is None or abs(scale) < 0.3) \
            and used >= STEREO_VIEWS and tilt >= STEREO_TILT_DEG:
        grade = "excellent"
    elif rms < STEREO_RMS_PX and cov > STEREO_COVERAGE and rect_ok and used >= STEREO_VIEWS and tilt >= STEREO_TILT_DEG:
        # few or only flat views fit their own corners well but leave the focal length (the depth
        # scale) loose, and the rectification check on the same views cannot see it
        grade = "good"
    elif rms < 1.0 and cov > 0.4 and (dv is None or dv < 0.5):
        grade = "usable"
    else:
        grade = "poor"
    if n_bad:
        adv.append(advice(f"Drop the {n_bad} worst view{'s' if n_bad != 1 else ''} and calibrate again.", "remove_bad_views"))
    if cov <= STEREO_COVERAGE:
        side = lw if cov_l <= cov_r else rw
        adv.append(advice(f"Add views with the board near the corners and edges of the {side} picture.", "add_views"))
    if tilt < STEREO_TILT_DEG:
        adv.append(advice("Add views with the board tilted 20–45° in different directions.", "add_views"))
    if used < STEREO_VIEWS:
        adv.append(advice(f"Add views: {used} were used, 15–25 give the best result.", "add_views"))
    if rms >= STEREO_RMS_PX and not n_bad:
        adv.append(advice("Hold the board still, check the focus, and make sure the board is flat (glued to glass).",
                          "check_board"))
    if scale is not None and abs(scale) >= 0.5:
        adv.append(advice("The measured board size is off: check the printed 100 mm bar (print check).", "reprint"))
    if grade in ("excellent", "good"):
        headline = f"{grade.capitalize()} camera calibration"
        verdict = (f"The two cameras are calibrated to {rms:.2f} px from {used} views"
                   + (f", and left and right match in height to {dv:.2f} px" if dv is not None else "") + ". "
                   + ("This calibration is as good as the board allows." if grade == "excellent" else
                      "Good: no step needs redoing."))  # no accuracy is promised until measured (UX_PLAN U10)
    elif grade == "usable":
        headline = "Usable camera calibration"
        lead = adv[0]["text"] if adv else "Add a few more varied views."
        if rms < STEREO_RMS_PX and cov > STEREO_COVERAGE and rect_ok:  # usable only for the views or the tilt: that comes first
            lead = next(a["text"] for a in adv if a["action"] == "add_views" and ("tilted" in a["text"]
                                                                                   or "were used" in a["text"]))
        verdict = f"It works ({rms:.2f} px from {used} views), but scans will be less accurate than they could be. " + lead
    else:
        headline = "Poor camera calibration"
        verdict = (f"The error is {rms:.2f} px from {used} views"
                   + (f" and left and right differ in height by {dv:.2f} px" if dv is not None and dv >= 0.3 else "")
                   + ": scans would be inaccurate. " + (adv[0]["text"] if adv else "Start over with 15–25 views."))
    return _result("stereo", grade, headline, verdict, metrics, adv, per_view, truth)


# --------------------------------------------------------------------------- lasers
def _label(name: str) -> str:
    """A laser's name in plain words ("vertical", "second vertical"); any other name as it is."""
    from ohs.server.calib_guide import line_label

    try:
        return line_label(name)
    except KeyError:
        return str(name)


def _laser_names(report: dict, lines: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(report.get("names") or lines or STANDARD_LINES)


def _margin_where(name: str) -> str:
    """Where a laser's line crosses the margin: a vertical line above or below the pattern."""
    from ohs.vision.laser import is_line_name, line_family

    return "above or below" if is_line_name(name) and line_family(name) == "vertical" else "left or right of"


def _sheet(entry: dict) -> dict | None:
    """The engine's word on whether a laser's sheet can measure depth (``ohs.vision.laser.sheet_report``)."""
    s = entry.get("sheet")
    return s if isinstance(s, dict) and s.get("measures") in ("ok", "weak", "cannot") else None


#: what the person is told about a laser whose sheet cannot measure depth (tests/test_server_error_words.py checks
#: these): a level line (the laser level with the cameras), or, in theory only, an upright one. Not "turn its lens": the
#: front lens is the focus; the whole laser turns in its holder (the build guide)
_SHEET_LEVEL_WORDS = ("The {label} laser's line runs level with the cameras, so it cannot measure depth. Loosen its clamp "
                      "screw, rotate the whole laser (not its lens) a quarter turn in its holder so its line is upright, "
                      "tighten the screw, then calibrate the lasers again.")
_SHEET_CLOSE_WORDS = ("The {label} laser's sheet passes too close to the cameras, so it cannot measure depth. Check how "
                      "the laser is mounted and aimed, then do this step again.")
#: ... and about one that measures depth, but poorly (a warning)
_SHEET_WEAK_WORDS = ("The {label} laser's line passes {where} from the cameras, so it measures depth less precisely "
                     "than a laser farther from them.")


#: X4r-11 3b: a laser whose fit is clearly worse than a good one's (``ohs.calib.laser_planes.fit_checks``); what to
#: do is said once, at the end; no cause is stated as fact
_CHECK_WORDS = ("Check recommended for the {label} laser: {what}. Make sure its pinch screw is tight and the board was "
                "held still in every view, then do this step again.")
#: ... when only its depth error says so: what helps most is two views at each end of the range
_CHECK_DEPTH_WORDS = ("Check recommended for the {label} laser: {what}. Views near (about 200 mm, 8 in) and far (about "
                      "420 mm, 16 in), two at each end at different tilts, help most: do this step again with them.")


def depth_grade(mm: float | None) -> str | None:
    """"good", "fair" or "weak" for a laser's depth error (``ohs.calib.laser_planes.depth_error_mm``; None: none)."""
    from ohs.calib.laser_planes import CHECK_DEPTH_MM, DEPTH_GOOD_MM  # noqa: PLC0415

    if mm is None:
        return None
    return "good" if mm <= DEPTH_GOOD_MM else "fair" if mm <= CHECK_DEPTH_MM else "weak"


def _no_depth_words(e: dict) -> str:
    """Why a fitted laser's result has no depth error, as it is: too few views kept their points on its sheet, or
    its line is not in the measuring camera's picture at 300 mm."""
    from ohs.calib.laser_planes import MIN_POINTS_PER_OBS  # noqa: PLC0415

    if e.get("view_planes") is None:
        k = sum(1 for o in e.get("per_observation") or [] if int(o.get("n_inliers") or 0) >= MIN_POINTS_PER_OBS)
        return f"not enough views to say ({k} view{'s' if k != 1 else ''} kept points on its sheet, need 4)"
    return "could not be worked out: its line is not in the picture at 300 mm"


def depth_text(mm: float | None) -> str | None:
    """A laser's depth error in plain words: "about 0.4 mm at 300 mm" (one decimal: from few views it is uncertain
    by a third or more; under 0.1: "under 0.1 mm"); None without one."""
    from ohs.calib.laser_planes import DEPTH_AT_MM  # noqa: PLC0415

    if mm is None:
        return None
    return ("under 0.1 mm" if mm < 0.05 else f"about {mm:.1f} mm") + f" at {DEPTH_AT_MM:.0f} mm"


#: ... the same when the step asks for near or far views of this laser anyway (the advice after it)
_CHECK_VIEWS_WORDS = "Check recommended for the {label} laser: {what}. The views asked for below help most."
#: what the person is asked for: a view near, a view far (calib_guide.LASER_TARGETS)
_END_WORDS = {"near": "about 200 mm (8 in)", "far": "about 420 mm (16 in)"}


def _fits(o: dict) -> bool:
    """Did this view's points stay on the laser's sheet (``per_observation``)?"""
    from ohs.calib.laser_planes import MIN_POINTS_PER_OBS, VIEW_OFF_INLIERS  # noqa: PLC0415

    n, k = int(o.get("n_points") or 0), int(o.get("n_inliers") or 0)
    return k >= MIN_POINTS_PER_OBS and k >= VIEW_OFF_INLIERS * n


def _views_by_distance(e: dict) -> dict[str, int] | None:
    """A fitted laser's views that fit, near / between / far (``calib_guide.LASER_COVER_MM``); None for a report without
    the distances."""
    from ohs.server.calib_guide import LASER_COVER_MM  # noqa: PLC0415

    po = e.get("per_observation") or []
    if not po or any(_num(o.get("distance_mm")) is None for o in po):
        return None
    lo, hi = LASER_COVER_MM
    out = {"near": 0, "mid": 0, "far": 0}
    for o in po:
        if _fits(o):
            z = float(o["distance_mm"])
            out["near" if z < lo else "far" if z >= hi else "mid"] += 1
    return out


def missing_ends(names: Sequence[str], lasers: dict) -> dict[str, list[str]]:
    """``{"near": [lasers without a near view that fits], "far": [...]}``: a sheet is only known over the distances it was
    seen at. One view at each end is enough here, a little farther in too (the page asks for two, about 200 and 420 mm);
    an end no laser lacks is left out."""
    out: dict[str, list[str]] = {}
    for n in names:
        seen = _views_by_distance(lasers.get(n) or {})
        for end in ("near", "far"):
            if seen is not None and seen[end] == 0:
                out.setdefault(end, []).append(n)
    return {end: out[end] for end in ("near", "far") if end in out}


def _too_few(e: dict) -> int | None:
    """How many views fit, when they are too few to check the fit against itself (``DEPTH_MIN_VIEWS``); else None."""
    from ohs.calib.laser_planes import DEPTH_MIN_VIEWS  # noqa: PLC0415

    po = e.get("per_observation")
    k = sum(_fits(o) for o in po or [])
    return k if po and k < DEPTH_MIN_VIEWS else None


def _who(some: Sequence[str], names: Sequence[str]) -> str:
    """"the vertical laser", "the vertical and the horizontal lasers", "both lasers", "all 4 lasers"."""
    if len(some) == 1:
        return f"the {_label(some[0])} laser"
    if len(some) == len(names):
        return "both lasers" if len(names) == 2 else f"all {len(names)} lasers"
    return _and([f"the {_label(n)}" for n in some]) + " lasers"


def _ends_advice(end: str, some: Sequence[str], names: Sequence[str]) -> str:
    who = _who(some, names)
    lines = f"{who}'s line" if len(some) == 1 else f"the lines of {who}"
    return (f"Add a {end} view: hold the board {_END_WORDS[end]} from the scanner, with {lines} on the white margin.")


def _lack(ends: Sequence[str], some: Sequence[str], names: Sequence[str]) -> str:
    """"the vertical laser has no near view yet", "neither laser has a near view or a far view yet"."""
    if len(some) == len(names) > 1:
        who = "neither laser" if len(names) == 2 else f"none of the {len(names)} lasers"
        return f"{who} has {' or '.join(f'a {e} view' for e in ends)} yet"
    return f"{_who(some, names)} {'has' if len(some) == 1 else 'have'} {' and '.join(f'no {e} view' for e in ends)} yet"


def _not_enough(ends: dict[str, list[str]], few: Sequence[str], names: Sequence[str]) -> str:
    """What the views lack, as the end of a sentence."""
    if len(ends) == 2 and ends["near"] == ends["far"]:
        out = [_lack(("near", "far"), ends["near"], names)]
    else:
        out = [_lack((end,), some, names) for end, some in ends.items()]
    if few:
        out.append(f"{_who(few, names)} {'has' if len(few) == 1 else 'have'} too few views to check the fit")
    return ", and ".join(out)


def judge_again(planes: dict, report: dict, *, lines: Sequence[str] | None = None, turned: bool = False) -> dict | None:
    """A stored Lasers step's report judged as the step judges today, for display only: the report is not changed. None
    when it holds too little (a report without the points per view). What it never measured (the left-out views, the
    distances) is not held against it."""
    import copy  # noqa: PLC0415

    from ohs.calib import laser_planes as lp  # noqa: PLC0415

    lasers, res = report.get("lasers") or {}, report.get("residuals") or {}
    if not planes or any(not (lasers.get(n) or {}).get("per_observation") or not res.get(n) for n in planes):
        return None
    rep = copy.deepcopy(report)
    for n in planes:
        e = rep["lasers"][n]
        po = e["per_observation"]
        if e.get("views_off") is None:
            e["views_off"] = [int(o["index"]) for o in po if o["n_inliers"] < lp.VIEW_OFF_INLIERS * o["n_points"]]
            e["views_off_share"] = round(len(e["views_off"]) / len(po), 4)
        if e.get("views_rejected") is None:
            e["views_rejected"] = [int(o["index"]) for o in po if o["n_points"] >= lp.CHECK_VIEW_POINTS
                                   and o["n_inliers"] < lp.CHECK_VIEW_INLIERS * o["n_points"]]
    lp.fit_checks(rep)
    return build_result("lasers", planes, rep, lines=lines, turned=turned)


def _check_words(name: str, e: dict, others: Sequence[float], rms_all: float | None = None,
                 asked: bool = False) -> str | None:
    """The advice for a laser with a check recommended (None: none). ``rms_all``: the rms of all its points; ``asked``:
    near or far views of it are asked for in an advice after this one."""
    why = (e.get("check") or {}).get("why") or []
    if not why:
        return None
    parts = []
    rms = _num(e.get("rms_mm"))
    if ("rms" in why or "rms_vs_others" in why) and rms is not None:
        vs = f", against {min(others):.2f} to {max(others):.2f} mm for the other lasers" if others else ""
        parts.append(f"its line lies typically {rms:.2f} mm from its plane{vs}")
    if "rms_all" in why and rms_all is not None:
        parts.append(f"with every view counted, its line lies typically {rms_all:.2f} mm from its plane")
    frac = _num(e.get("inlier_fraction"))
    if "inliers" in why and frac is not None:
        parts.append(f"{100.0 * (1.0 - frac):.0f} % of its points did not fit the plane")
    k = len(e.get("views_rejected") or [])
    if "views_rejected" in why and k:
        parts.append(f"{k} view{'s' if k != 1 else ''} did not fit it at all")
    depth = _num(e.get("depth_error_mm"))
    if "depth" in why and depth is not None:
        parts.append(f"its depth may be off by {depth_text(depth)}")
    missed = _num((e.get("left_out_mm") or {}).get("median"))
    if "left_out" in why and missed is not None:
        parts.append(f"a view left out of the fit is typically missed by {missed:.2f} mm in depth")
    words = _CHECK_WORDS
    if set(why) <= {"depth", "left_out"}:
        words = _CHECK_VIEWS_WORDS if asked else _CHECK_DEPTH_WORDS
    return words.format(label=_label(name), what="; ".join(parts) or "its fit is looser than it should be")


def _sheet_words(name: str, sheet: dict) -> str | None:
    """What the person is told about a sheet that cannot measure depth or measures it poorly (None: it
    measures well). A sheet whose line runs up and down is never closer than half the baseline to the
    camera that measures it, so only a level line can fail: a laser beside the cameras must draw an
    upright line."""
    label = _label(name)
    lever = _num(sheet.get("lever_mm"))
    if sheet.get("measures") == "cannot":
        return (_SHEET_LEVEL_WORDS if sheet.get("line") == "horizontal" else _SHEET_CLOSE_WORDS).format(label=label)
    if sheet.get("measures") == "weak":
        return _SHEET_WEAK_WORDS.format(label=label, where=f"only {lever:.0f} mm" if lever is not None else "close")
    return None


def _view_numbers(report: dict, observations: Sequence[int]) -> list[int]:
    """The views (numbered from 1, as the app shows them) of a laser fit's observation indices: each observation is a
    frame with the board (``per_frame``), whose ``view`` says which view it belongs to; a frame without one (all
    lasers on) is the view itself, keyed by its ``index`` as ``_laser_per_view`` keys it; without the frames the
    observations are numbered in the order the fit took them."""
    rows = [r for r in report.get("per_frame") or [] if r.get("board")]
    out = []
    for i in observations:
        i = int(i)
        row = rows[i] if 0 <= i < len(rows) else {}
        v = row.get("view") if row.get("view") is not None else row.get("index")
        out.append((int(v) if v is not None else i) + 1)
    return sorted(set(out))


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _turned(e: dict) -> float | None:
    """lstep: the turn (deg) of the one sheet all of a laser's off views lie on (``second_sheet``), when the data shows
    one: at least SECOND_SHEET_MIN_VIEWS views, all on it, turned SECOND_SHEET_TURN_DEG or more; else None."""
    from ohs.calib.laser_planes import SECOND_SHEET_MIN_VIEWS, SECOND_SHEET_TURN_DEG  # noqa: PLC0415

    s2 = e.get("second_sheet") or {}
    turn = _num(s2.get("turn_deg"))
    of = int(s2.get("of") or 0)
    if turn is None or of < SECOND_SHEET_MIN_VIEWS or int(s2.get("views") or 0) != of or turn < SECOND_SHEET_TURN_DEG:
        return None
    return turn


def _disagree_words(name: str, e: dict, report: dict) -> str:
    """lstep: the advice for a laser whose views disagree about its sheet (``ohs.calib.laser_planes``
    ``views_disagree``): which laser and which views; "turned" and by how much only when the off views all lie on one
    other sheet (:func:`_turned`); no cause is named."""
    label = _label(name)
    views = _view_numbers(report, e.get("views_off") or [])
    seen = f"view{'s' if len(views) != 1 else ''} {_and([str(v) for v in views])}"
    k = max(len(e.get("per_observation") or []) - len(e.get("views_off") or []), 0)
    other = f"the other {k} views share" if k > 1 else "the other view shares" if k == 1 else "the fit kept"
    turn = _turned(e)
    if turn is not None:
        return (f"The {label} laser's line did not stay on one sheet between views: in {seen} it lies on a sheet "
                f"turned {turn:.1f}° against the one {other}. These views cannot tell which sheet is right, so the "
                f"{label} laser is not calibrated well. Do the Lasers step again.")
    return (f"The {label} laser's views do not agree on where its sheet is: in {seen} most of its points lie off the "
            f"sheet {other}. These views cannot tell which is right, so the {label} laser is not calibrated well. Do "
            "the Lasers step again.")


def _planes_list(names: Sequence[str], planes: dict, report: dict) -> list[dict]:
    """``CalibResult.planes``: one row per configured laser."""
    lasers = report.get("lasers") or {}
    res = report.get("residuals") or {}
    region = report.get("region_used") or {}
    out = []
    for n in names:
        e = lasers.get(n) or {}
        ok = n in (planes or {})
        med = _num((res.get(n) or {}).get("median_abs_mm")) if ok else None
        p95 = _num((res.get(n) or {}).get("p95_abs_mm")) if ok else None
        out.append({"name": n, "label": _label(n).capitalize(), "calibrated": ok,
                    "median_mm": None if med is None else round(med, 4), "p95_mm": None if p95 is None else round(p95, 4),
                    "views": int(e.get("n_observations", 0)) if ok else None,
                    "points": int(e.get("n_inliers", e.get("n_points", 0))) if ok else None,
                    "where": region.get(n) if ok else None,
                    "reason": None if ok else plain_error(e.get("reason") or f"the {_label(n)} line was not found often enough")})
    return out


def _lasers(planes: dict, report: dict, view_ids: Sequence[int], truth: tuple | None,
            lines: Sequence[str] | None = None, turned: bool = False) -> dict:
    from ohs.calib.laser_planes import CHECK_INLIERS, CHECK_LEFT_OUT_MM  # noqa: PLC0415

    lasers = report.get("lasers") or {}
    res = report.get("residuals") or {}
    region = report.get("region_used") or {}
    names = _laser_names(report, lines)
    two = len(names) == 2
    fitted = [n for n in names if n in (planes or {})]
    metrics = []
    for n in names:
        e = lasers.get(n) or {}
        title = _label(n).capitalize()
        if n not in fitted:
            metrics.append(metric(f"{title} laser", "not calibrated", False,
                                  plain_error(e.get("reason") or f"the {_label(n)} line was not found often enough")))
            continue
        med = _num((res.get(n) or {}).get("median_abs_mm"))
        p95 = _num((res.get(n) or {}).get("p95_abs_mm"))
        metrics.append(metric(f"{title} laser: fit", "n/a" if med is None else
                              f"{med:.3f} mm median, {p95 or 0:.2f} mm (95 %) (want < 0.15 mm)",
                              None if med is None else med < 0.15,
                              "How far the laser points lie from where the calibration puts the line."))
        n_obs, n_in = int(e.get("n_observations", 0)), int(e.get("n_inliers", e.get("n_points", 0)))
        frac = _num(e.get("inlier_fraction"))
        loose = "" if frac is None or frac > 0.995 else f"; {100.0 * (1.0 - frac):.0f} % did not fit"
        metrics.append(metric(f"{title} laser: points", f"{n_in} points from {n_obs} views{loose} (aim for two near, two "
                              "far and one between)", n_obs >= 5 and (frac is None or frac >= CHECK_INLIERS),
                              "Laser points used for the fit, and from how many views."))
        seen = _views_by_distance(e)
        if seen is not None:
            metrics.append(metric(f"{title} laser: distances", f"{seen['near']} near, {seen['mid']} between, {seen['far']} "
                                  "far (want one near and one far)", seen["near"] > 0 and seen["far"] > 0,
                                  "The views that fit, by how far the board was: near is about 200 mm (8 in), far about "
                                  "420 mm (16 in). A laser is measured only over the distances it was seen at."))
        if "depth_error_mm" in e and (_sheet(e) or {}).get("measures", "ok") == "ok":
            # X4r-11 3b: what the fit costs in depth, from leaving one view out (shown also when all is well)
            depth = _num(e.get("depth_error_mm"))
            grade = depth_grade(depth)
            metrics.append(metric(f"{title} laser: depth error", _no_depth_words(e) if depth is None
                                  else f"{depth_text(depth)} ({grade})", None if grade in (None, "fair") else
                                  grade == "good", "How far a depth measured with this laser may be off because of "
                                  "where the calibration put its line (one standard deviation, from leaving one view "
                                  "out: from few views it is itself uncertain by a third or more)."))
            out = e.get("left_out_mm")
            if isinstance(out, dict) and _num(out.get("median")) is not None:
                missed = float(out["median"])
                metrics.append(metric(f"{title} laser: left-out view", f"missed by {missed:.2f} mm in depth, at worst "
                                      f"{float(out['worst']):.2f} mm (want under {CHECK_LEFT_OUT_MM:.1f} mm)",
                                      {"good": True, "weak": False}.get(depth_grade(missed)),
                                      "Each view in turn is left out and compared with where the others put the line: "
                                      "how far it is off is about what a scan would be off by."))
        elif "depth_error_mm" not in e:  # a report from before the depth error: the points' scatter, as it was
            std_deg, std_mm = _num(e.get("normal_std_deg")), _num(e.get("d_std_mm"))
            if std_deg is not None:
                metrics.append(metric(f"{title} laser: scatter", f"±{std_deg:.3f}° and ±{(std_mm or 0):.3f} mm",
                                      std_deg < 0.1, "How far the line's angle and position could move with the "
                                      "scatter of its points (± is one standard deviation)."))
        on_margin = region.get(n) == "margin"
        metrics.append(metric(f"{title} laser: where", "white margin" if on_margin else
                              "margin and printed pattern (the margin alone had too few points)", on_margin,
                              "Laser stripes are measured best on the blank paper around the pattern."))
        sheet = _sheet(e)
        if sheet is not None and sheet["measures"] != "ok":  # a sheet that measures well adds no row
            dpp, lever = _num(sheet.get("depth_per_px_mm")), _num(sheet.get("lever_mm"))
            metrics.append(metric(f"{title} laser: depth", ("n/a" if dpp is None else
                                  f"{dpp:.1f} mm of depth per pixel at 300 mm")
                                  + ("" if lever is None else f", {lever:.0f} mm from the camera (want over 40 mm)"),
                                  False if sheet["measures"] == "cannot" else None,
                                  "How far in depth a point moves when its line moves by one pixel. A laser measures "
                                  "depth only when its sheet passes well clear of the cameras."))
    frames = int(report.get("frames", len(view_ids)))
    with_board = int(report.get("frames_with_board", 0))
    metrics.append(metric("Views with the board", f"{with_board} of {frames}", with_board >= frames,
                          "Views where the board was found."))
    per_view = _laser_per_view(report, view_ids)
    adv: list[dict] = []
    if not fitted:
        reasons = "; ".join(plain_error((lasers.get(n) or {}).get("reason") or n) for n in names)
        what = "Neither laser line" if two else "No laser line"
        r = failed_result("lasers", f"{what} could be calibrated: {reasons}")
        r["metrics"], r["per_view"] = metrics, per_view
        r["planes"] = _planes_list(names, planes, report)
        return r
    meds = [_num((res.get(n) or {}).get("median_abs_mm")) for n in fitted]
    worst = max((m for m in meds if m is not None), default=float("inf"))
    fallback = [n for n in fitted if region.get(n) != "margin"]
    n_obs = min(int((lasers.get(n) or {}).get("n_observations", 0)) for n in fitted)
    both = len(fitted) == len(names)  # every configured laser
    # a sheet that cannot measure depth fails the step whatever its fit (ohs.vision.laser.sheet_quality)
    cannot = [n for n in fitted if (_sheet(lasers.get(n) or {}) or {}).get("measures") == "cannot"]
    weak = [n for n in fitted if (_sheet(lasers.get(n) or {}) or {}).get("measures") == "weak"]
    check = [n for n in fitted if ((lasers.get(n) or {}).get("check") or {}).get("recommended")]
    # lstep: views that disagree about a laser's sheet cannot tell which sheet is right: never good or usable
    disagree = [n for n in check if "views_disagree" in (((lasers.get(n) or {}).get("check") or {}).get("why") or [])]
    # not enough yet: a laser never seen near or far, or in too few views to check its fit. Not said beside a sheet that
    # cannot measure or views that disagree: more views do not mend those
    ends = {} if cannot or disagree else missing_ends(fitted, lasers)
    few = [] if cannot or disagree else [n for n in fitted if _too_few(lasers.get(n) or {}) is not None]
    if cannot or disagree:
        grade = "poor"
    elif both and not fallback and worst < 0.05 and n_obs >= 5:  # two near, two far, one between
        grade = "excellent"
    elif both and not fallback and worst < 0.15:
        grade = "good"
    elif both and worst < 0.3:
        grade = "usable"
    else:
        grade = "poor"
    for n in cannot:
        adv.append(advice(_sheet_words(n, _sheet(lasers[n])) or "", None))
    for n in weak:
        adv.append(advice(_sheet_words(n, _sheet(lasers[n])) or "", None))
    for n in check:
        if n in disagree:
            adv.append(advice(_disagree_words(n, lasers[n], report), "start_over"))
            continue
        others = [r for r in (_num((lasers.get(m) or {}).get("rms_mm")) for m in fitted if m != n) if r is not None]
        adv.append(advice(_check_words(n, lasers[n], others, _num((res.get(n) or {}).get("rms_mm")),
                                       any(n in some for some in ends.values())) or "", None))
    fits_well = grade in ("excellent", "good")
    if (check or ends or few) and fits_well:
        grade = "usable"  # good only without a check recommended, and with every laser seen near and far
    for end, some in ends.items():
        adv.append(advice(_ends_advice(end, some, names), "add_views"))
    for n in few:
        k = _too_few(lasers[n])
        adv.append(advice(f"The {_label(n)} laser has only {k} view{'s' if k != 1 else ''} that fit{'s' if k == 1 else ''}: "
                          "from 4 on the step can tell whether they agree. Add views with its line on the white margin.",
                          "add_views"))
    missing = [n for n in names if n not in fitted]
    for n in missing:
        adv.append(advice(f"Add views where the {_label(n)} line crosses the white margin {_margin_where(n)} the pattern.",
                          "add_views"))
    pairs = sorted({_family_of(n) for n in missing if sum(_family_of(m) == _family_of(n) for m in names) > 1} - {None})
    for fam in pairs:
        adv.append(advice(f"The two {fam} lines must show as two separate lines: where they run into each other "
                          "on the board, hold it a little nearer or farther away.", "add_views"))
    for n in fallback:
        adv.append(advice(f"Hold the board so the {_label(n)} line crosses the white margin, not just the pattern.",
                          "add_views"))
    if n_obs < 5 and not ends and not few:  # the Lasers step asks for two views near, two far and one between (X4r-11 3b)
        adv.append(advice("Add views near (about 200 mm, 8 in) and far (about 420 mm, 16 in), two at each end at "
                          "different tilts.", "add_views"))
    bad = sum(v["bad"] for v in per_view)
    if bad and not disagree:  # dropping the views of one sheet would only hide that the line did not stay on one
        adv.append(advice(f"Drop the {bad} view{'s' if bad != 1 else ''} that did not fit and calibrate again.",
                          "remove_bad_views"))
    if worst >= 0.3 and worst != float("inf"):
        adv.append(advice("If the fit stays poor, redo the camera calibration first.", "recalibrate_stereo"))
    fit = ", ".join(f"{_label(n)} {m:.2f} mm" for n, m in zip(fitted, meds) if m is not None)
    every = "Both" if two else f"All {len(names)}"
    if grade in ("excellent", "good"):
        headline = f"{grade.capitalize()} laser calibration"
        verdict = (f"{every} laser lines are calibrated well. The laser points lie within {fit} of their lines "
                   "(median).")
    elif grade == "usable" and fits_well and not check:  # only the views fall short: not an error
        headline = "Not enough views yet"
        verdict = f"{every} laser lines fit well so far ({fit} median), but {_not_enough(ends, few, names)}."
    elif grade == "usable":
        headline = "Usable laser calibration"
        verdict = (f"{'Both' if two else every} lines are calibrated ({fit} median), "
                   + (f"but the {' and '.join(_label(n) for n in fallback)} line needed the printed pattern too, "
                      "which is less accurate." if fallback else
                      f"but a check is recommended for the {' and the '.join(_label(n) for n in check)} "
                      f"laser{'s' if len(check) > 1 else ''} (below)." if check else
                      "but the fit is looser than it should be."))
        if ends or few:
            lacks = _not_enough(ends, few, names)
            verdict += f" {lacks[:1].upper()}{lacks[1:]}."
    else:
        headline = "Poor laser calibration"
        if cannot:
            who = " and the ".join(_label(n) for n in cannot)
            many = len(cannot) > 1
            verdict = (f"The {who} laser{'s' if many else ''} cannot measure depth as {'they are' if many else 'it is'} "
                       f"set up, so scans get no points from {'them' if many else 'it'}. The advice below says what "
                       "to change.")
        elif disagree and both:
            verdict = ""
        elif not both:
            if two:
                verdict = (f"Only the {_label(fitted[0])} laser could be calibrated; the {_label(missing[0])} line was "
                           "not found often enough.")
            else:
                lost = " and the ".join(_label(n) for n in missing)
                verdict = (f"Only {len(fitted)} of the {len(names)} laser lines could be calibrated; the {lost} "
                           f"line{'s were' if len(missing) > 1 else ' was'} not found often enough.")
        else:
            verdict = f"The laser points scatter around the lines ({fit} median): the laser points would be inaccurate."
        if disagree:  # said with whatever else made the step poor (a sheet that cannot measure, a missing line)
            verdict = (verdict + " " + _disagree_verdict(disagree, lasers)).strip()
    r = _result("lasers", grade, headline, verdict, metrics, adv, per_view, truth)
    r["planes"] = _planes_list(names, planes, report)
    notes = [_renamed_words(fam) for fam, f in (report.get("families") or {}).items() if _wired_other_way(f or {}, turned)]
    if notes:  # information, not advice: the planes are right either way
        r["notes"] = notes
    return r


def _disagree_verdict(names: Sequence[str], lasers: dict) -> str:
    """lstep: the verdict's sentences for the lasers whose views disagree about their sheet: "did not stay on one
    sheet" for those whose off views lie on one turned sheet (:func:`_turned`), "views do not agree" for the rest."""
    turned = [n for n in names if _turned(lasers.get(n) or {}) is not None]
    other = [n for n in names if n not in turned]
    out = []
    if turned:
        many = len(turned) > 1
        whose = "lasers' lines" if many else "laser's line"
        out.append(f"The {' and the '.join(_label(n) for n in turned)} {whose} did not stay on one sheet between views, "
                   f"so {'they are' if many else 'it is'} not calibrated well.")
    if other:
        many = len(other) > 1
        whose = "lasers' views" if many else "laser's views"
        where = "their sheets are" if many else "its sheet is"
        out.append(f"The {' and the '.join(_label(n) for n in other)} {whose} do not agree on where {where}, so "
                   f"{'they are' if many else 'it is'} not calibrated well.")
    return " ".join(out) + " The advice below says which views."


def _renamed_words(fam: str) -> str:
    """One laser at a time found by geometry that the two lasers of ``fam`` are lit from each other's wire
    (``ohs.calib.laser_planes._name_by_geometry``): said once, in the result, as information."""
    return (f"The two {fam} lasers are wired the other way round from what their names say. The calibration allows "
            "for it. To make the brightness sliders and the self-test name the right one, choose their wires under "
            "Settings › Line lasers › Wiring.")


def _wired_other_way(f: dict, turned: bool = False) -> bool:
    """Are a family's lasers lit from each other's wire (``ohs.calib.laser_planes._name_by_geometry``)? With the
    cameras mounted upside down (``turned``, [camera] upside_down) the planes' names by geometry come out in the
    opposite order (x and y of the cameras are turned over, so is every sheet's intercept): a family renamed exactly
    in reverse is wired as its names say, and one lit one at a time, every plane found and not renamed, is not.
    This holds only while the setting is true to the housing: set by mistake, the note says the opposite."""
    renamed = f.get("renamed") or {}
    if not turned:
        return bool(renamed)
    names = list(f.get("names") or [])
    if not f.get("one_at_a_time") or len(names) < 2 or int(f.get("planes_found", 0)) < len(names):
        return False
    reverse = {n: m for n, m in zip(names, reversed(names)) if n != m}
    return renamed != reverse


def _family_of(name: str) -> str | None:
    from ohs.vision.laser import is_line_name, line_family

    return line_family(name) if is_line_name(name) else None


# --------------------------------------------------------------------------- imu
def _imu(value: Any, report: dict, truth: tuple | None) -> dict:
    from ohs.calib.imu import MIN_EXCITATION

    rms = _num(report.get("residual_rms_deg"))
    off = _num(report.get("time_offset_s"))
    bias = np.asarray(report.get("gyro_bias") or [0, 0, 0], np.float64)
    peak = _num(report.get("xcorr_peak"))
    outl = _num(report.get("outlier_fraction")) or 0.0
    exc = [float(v) for v in report.get("excitation_rad_s") or []]
    frames, with_pose = int(report.get("frames", 0)), int(report.get("frames_with_pose", 0))
    board_pct = 100.0 * with_pose / frames if frames else 0.0
    ok_engine = bool(report.get("ok"))

    def pm(key: str, fmt: str) -> str:
        v = _num(report.get(key))
        return "" if v is None else " ±" + fmt.format(v)

    metrics = [
        metric("Rotation fit", "n/a" if rms is None else f"{rms:.3f}° typical (want < 0.3°)",
               None if rms is None else rms < 0.3,
               "How well the motion sensor's rotations match the rotations seen on the board."),
        metric("Time offset", "n/a" if off is None else f"{off * 1e3:+.1f} ms{pm('time_offset_std_s', '{:.4f} s')}",
               None if off is None else abs(off) < 0.19,
               "The delay between the camera's clock and the motion sensor's clock."),
        metric("Reading at rest", f"{np.degrees(np.linalg.norm(bias)):.2f} °/s{pm('gyro_bias_std', '{:.4f} rad/s')}",
               bool(np.degrees(np.linalg.norm(bias)) < 3.0),
               "What the motion sensor reads while it is still, taken off every sample."),
        metric("Motion sensor mounting", f"{_num(report.get('R_ci_angle_deg')) or 0:.1f}° from the motion sensor's axes"
               + pm("R_ci_std_deg", "{:.3f}°"), None, "How the motion sensor is mounted relative to the camera."),
        metric("Board seen", f"{board_pct:.0f} % of {frames} frames (want > 80 %)", board_pct >= 80.0,
               "Frames where the board was found while you rotated."),
    ]
    if len(exc) >= 2:
        metrics.append(metric("Rotation about all axes", f"weakest axis {exc[1]:.2f} rad/s", exc[1] >= MIN_EXCITATION,
                              "Rotating about all three axes is needed to find the mounting rotation."))
    if peak is not None:
        metrics.append(metric("Camera and motion sensor agreement", f"{peak:.2f} (want > 0.6)", peak >= 0.6,
                              "How closely the motion the camera sees follows the motion sensor's."))
    if rms is not None and ok_engine and rms < 0.1 and board_pct >= 90.0:
        grade = "excellent"
    elif ok_engine:
        grade = "good"
    elif rms is not None and rms < 0.5 and outl < 0.2:
        grade = "usable"
    else:
        grade = "poor"
    adv = []
    if board_pct < 80.0:
        adv.append(advice("Keep the whole board in view while you rotate, then record again.", "start_over"))
    if len(exc) >= 2 and exc[1] < MIN_EXCITATION:
        adv.append(advice("Rotate about all three axes (tilt, turn and roll), 20–40° each way, then record again.",
                          "start_over"))
    if peak is not None and peak < 0.6:
        adv.append(advice("Rotate a bit faster and more, and record again.", "start_over"))
    if grade in ("excellent", "good"):
        headline = f"{grade.capitalize()} motion sensor calibration"
        verdict = (f"The motion sensor is aligned with the camera: it and the board agree to {rms:.2f}°, and the "
                   f"clocks to {abs(off or 0) * 1e3:.1f} ms of offset. "
                   "The motion sensor keeps tracking steady on fast sweeps and plain surfaces.")
    else:
        headline = f"{grade.capitalize()} motion sensor calibration"
        verdict = ((f"The motion sensor and the board disagree by {rms:.2f}° (typical). " if rms is not None else "")
                   + (adv[0]["text"] if adv else plain_error(report.get("verdict") or "Record again.")))
    return _result("imu", grade, headline, verdict, metrics, adv, [], truth)


# --------------------------------------------------------------------------- check
def check_failed_parts(report: dict, sim: bool = False, rows_mended: bool = False) -> list[str]:
    """The parts the calibration check found off (``"cameras"``, ``"lasers"``, ``"imu"``), from the
    engine's check report: kept with the last check for the calibration's status to name (H3). On
    the simulator the IMU part does not count (see :func:`_check`). ``rows_mended``: the check's result found a
    height mismatch that Make mesh corrects (its ``rows_mended_px``): the cameras did not fail."""
    st = report.get("stereo") or {}
    la = report.get("lasers") or {}
    imu = report.get("imu") or {}
    out = []
    if st.get("ok") is False and not rows_mended:
        out.append("cameras")
    if isinstance(la.get("lasers"), dict) and any(isinstance(e, dict) and e.get("ok") is False
                                                  for e in la["lasers"].values()):
        out.append("lasers")
    if not sim and imu.get("ok") is False:
        out.append("imu")
    return out


#: the limits ``ohs.calib.stereo.rectification_check`` applies (numbers there, no constant; a test keeps
#: these the same): mean left/right height mismatch (px) and board scale error (%)
RECT_DV_PX = 0.3
RECT_SCALE_PCT = 0.5
#: from RECT_DV_PX to under this (as shown, two decimals), with a level laser (:func:`corrects_height`) and
#: ``[process] self_calibrate`` on, and nothing else failing, the height mismatch is one Make mesh can correct from the
#: scans' laser lines (:mod:`ohs.calib.selfcal`): the check is "usable", not failed
MENDED_DV_PX = 0.6  # ohs.calib.health.MENDED_ROWS_PX (a test keeps them the same)
#: what the check says of such a mismatch, and its advice (selfcal corrects a scan only when it sees enough laser lines
#: and the correction holds on the parts of the scan it was not fitted to; not at Preview quality, not with dots)
_MENDED_CAN = ("Make mesh corrects this from each scan's own laser lines when the scan shows enough of them (not at "
               "Preview quality)")
_MENDED_WORDS = (f"{_MENDED_CAN}. The live view and live tracking still use the stored calibration: redo the Cameras "
                 "step (step 4) when you want those at their best.")
_MENDED_ADVICE = "Redo the Cameras step (step 4) when you want the live view and live tracking at their best."
_REST_KEPT = "The lasers and the motion sensor are kept when they still fit."


def corrects_height(calib: Any) -> bool:
    """Whether Make mesh's correction from the laser lines (:mod:`ohs.calib.selfcal`) can see a left/right height
    mismatch with ``calib``'s laser sheets: it needs a level line (only a level line closes on the height directly; an
    upright one sees it only through its slope), among the sheets it measures with (the ones
    :func:`ohs.calib.selfcal.line_closures` takes: ``ohs.track.curve_ba._curve_lasers``, by
    :func:`ohs.vision.laser.plane_family`). False without a calibration or laser sheets."""
    if calib is None or not getattr(calib, "lasers", None):
        return False
    from ohs.track.curve_ba import _curve_lasers
    from ohs.vision.laser import plane_family

    try:
        _, _, planes, left_out = _curve_lasers(calib)
    except Exception:  # noqa: BLE001 - a calibration it cannot read: no correction is promised
        log.warning("could not tell whether the laser sheets see the height between the cameras", exc_info=True)
        return False
    return any(plane_family(p) == "horizontal" for n, p in planes.items() if n not in left_out)


def _rows_mended(st: dict, la: dict, imu: dict, dv: float | None, scale: float | None, lasers_calibrated: bool,
                 self_calibrate: bool) -> bool:
    """The cameras failed the check on the height mismatch alone, nothing else failed, and it is one Make mesh can
    correct (:data:`MENDED_DV_PX`): from RECT_DV_PX to under MENDED_DV_PX as shown (two decimals), a level laser
    (``lasers_calibrated``, :func:`corrects_height`), ``self_calibrate`` on, the scale within its limit."""
    return bool(lasers_calibrated and self_calibrate and st.get("ok") is False and dv is not None
                and RECT_DV_PX <= dv and round(dv, 2) < MENDED_DV_PX and (scale is None or abs(scale) < RECT_SCALE_PCT)
                and la.get("ok") is not False and imu.get("ok") is not False)


def _check_findings(st: dict, la: dict, imu: dict, dv: float | None, scale: float | None) -> list[str]:
    """What a failed check found, a plain sentence per finding with its number and what to do:
    the cameras first, then each laser, then the motion sensor (BRIEF6 8). Each limit quoted is the
    one the check applies."""
    from ohs.app import calib_flow
    from ohs.calib import laser_planes

    out = []
    if st.get("ok") is False:
        if dv is None:
            out.append("The board was not found in both the left and the right picture: hold the whole board in view "
                       "of both cameras, then run the check again.")
        elif dv >= RECT_DV_PX:
            out.append(f"The left and right pictures no longer line up ({dv:.2f} px apart in height; under "
                       f"{RECT_DV_PX:g} px is wanted): calibrate the cameras again (step 4). {_REST_KEPT}")
        elif scale is not None and abs(scale) >= RECT_SCALE_PCT:
            # scale_error_pct = (measured / printed - 1) x 100: positive, the cameras measure the board too large
            out.append(f"The cameras measure the board {abs(scale):.2f} % too {'large' if scale > 0 else 'small'} "
                       f"(within {RECT_SCALE_PCT:g} % is wanted): check that the board was printed at 100 % (the "
                       "100 mm bar), then calibrate the cameras again (step 4).")
        else:
            out.append(f"The cameras did not pass the check: calibrate the cameras again (step 4). {_REST_KEPT}")
    if isinstance(la.get("lasers"), dict):
        for n, e in la["lasers"].items():
            if not isinstance(e, dict) or e.get("ok") is not False:
                continue
            med = _num(e.get("median_abs_mm"))
            if med is None or not e.get("n_points", 1):
                out.append(f"The {_label(n)} laser line was not seen on the board: hold the board so every laser line "
                           "crosses the white margin, then run the check again.")
            else:
                out.append(f"The {_label(n)} laser line lies {med:.2f} mm from where the calibration puts it (under "
                           f"{laser_planes.CHECK_OK_MEDIAN_MM:g} mm is wanted): the laser may have moved; calibrate the "
                           "lasers again (step 5).")
    if imu.get("ok") is False:
        med = _num(imu.get("median_residual_deg"))
        out.append("The motion sensor and the board's turning disagree"
                   + (f" by {med:.2f}° per frame (under {calib_flow.IMU_CHECK_OK_DEG:g}° is wanted)" if med is not None
                      else "")
                   + ": calibrate the motion sensor again (step 6).")
    return out


def _check(report: dict, truth: tuple | None, sim: bool = False, lasers_calibrated: bool = False,
           self_calibrate: bool = False) -> dict:
    st = report.get("stereo") or {}
    la = report.get("lasers") or {}
    imu = report.get("imu") or {}
    if sim and imu.get("ok") is not None:
        # the simulator's check moves the board in front of a still scanner, but the engine's IMU check
        # assumes a still board: on the simulator it must not decide the check
        imu = {"ok": None, "verdict": "not checked on the simulator (its check moves the board, not the scanner)"}
        report = dict(report, imu=imu, ok=bool(st.get("ok")) and la.get("ok") is not False)
        if report["ok"] and la.get("not_checked"):
            report["ok"] = None  # the lasers were not checked (below)
        elif report["ok"]:
            report["verdict"] = "good"
    dv, scale = _num(st.get("mean_abs_dv_px")), _num(st.get("scale_error_pct"))
    mended = _rows_mended(st, la, imu, dv, scale, lasers_calibrated, self_calibrate)
    unmended = None
    if mended:
        # a height mismatch Make mesh can correct and nothing else failed: the cameras do not fail the check. What the
        # check would have said is kept, for when the band no longer applies (the setting off, no level laser)
        unmended = " ".join(_check_findings(st, la, imu, dv, scale))
        st = dict(st, ok=True)
        report = dict(report, stereo=st, ok=None if la.get("not_checked") else True)
    metrics = [
        metric("Left/right height mismatch", "not measured" if dv is None else f"{dv:.2f} px (want < 0.3 px)",
               None if dv is None else dv < 0.3,
               "The same board corner must sit at the same height in the left and the right picture."),
        metric("Cameras: scale", "not measured" if scale is None else f"{scale:+.2f} % (want within ±0.5 %)",
               None if scale is None else abs(scale) < 0.5, "The board size measured by the cameras against its real size."),
    ]
    adv = []
    meds = []
    if isinstance(la.get("lasers"), dict):
        for n, e in la["lasers"].items():
            med = _num(e.get("median_abs_mm"))
            if med is not None:
                meds.append(med)
            metrics.append(metric(f"{_label(n).capitalize()} laser", "not seen" if med is None else
                                  f"{med:.2f} mm from its line (want < 0.5 mm)", None if med is None else bool(e.get("ok")),
                                  "How far the laser points on the board lie from where the calibration puts the line."))
            if e.get("ok") is False:
                adv.append(advice(f"Recalibrate the lasers (step 5): the {_label(n)} line no longer matches.", None))
    else:
        metrics.append(metric("Lasers", "not checked", None, plain_error(la.get("verdict") or "no laser lines")))
    if imu.get("ok") is None:
        metrics.append(metric("Motion sensor", "not checked", None,
                              plain_error(imu.get("verdict") or "no motion sensor data")))
    else:
        med = _num(imu.get("median_residual_deg"))
        metrics.append(metric("Motion sensor", "n/a" if med is None else f"{med:.3f}° per frame (want < 0.15°)",
                              bool(imu.get("ok")), "How well the motion sensor still matches the camera's motion."))
        if imu.get("ok") is False:
            adv.append(advice("Recalibrate the motion sensor (step 6).", None))
    if mended:
        adv.append(advice(_MENDED_ADVICE, "recalibrate_stereo"))
    if st.get("ok") is False:
        adv.insert(0, advice("Recalibrate the cameras (step 4): they may have moved.", "recalibrate_stereo"))
        if scale is not None and abs(scale) >= 0.5 and (dv is None or dv < 0.3):
            adv.append(advice("Check the printed 100 mm bar: the board size is off.", "check_board"))
    if report.get("ok") is None and la.get("not_checked") and st.get("ok"):
        # the cameras passed, the lasers were not checked: neither a pass nor a fail
        adv.insert(0, advice("Turn the lasers on, hold the board so each laser line crosses the white margin "
                             "around the pattern, and run the check again.", "add_views"))
        why = plain_error(la.get("verdict") or "no laser line was seen")
        cams = (f"Left and right are off by {dv:.2f} px in height (under {RECT_DV_PX:g} px is wanted). {_MENDED_CAN}"
                if mended else "The cameras passed the check"
                + (f": left and right match in height to {dv:.2f} px" if dv is not None else ""))
        verdict = cams + ". The lasers were not checked: " + why[:1].lower() + why[1:] + "."
        headline = "Height mismatch, lasers not checked" if mended else "Cameras fine, lasers not checked"
        r = _result("check", "usable", headline, verdict, metrics, adv, [], truth)
        r["ok"] = None
        r["can_save"] = False
        if mended:
            r["rows_mended_px"] = round(dv, 4)
            r["verdict_unmended"] = unmended
        return r
    ok = bool(report.get("ok"))
    if ok and mended:
        grade = "usable"
        headline = "Usable: Make mesh can correct the height between the cameras"
        verdict = f"Left and right are off by {dv:.2f} px in height (under {RECT_DV_PX:g} px is wanted). {_MENDED_WORDS}"
    elif ok:
        wide =(dv is None or dv < 0.15) and all(m < 0.2 for m in meds)
        grade = "excellent" if wide else "good"
        headline = "Calibration valid"
        verdict = ("The check passed" + (f": left and right match in height to {dv:.2f} px" if dv is not None else "")
                   + (f" and the laser points lie within {max(meds):.2f} mm of their planes" if meds else "") + ".")
    else:
        grade = "poor"
        headline = "The calibration needs attention"
        # the engine's verdicts are written for the log (and withheld by the user-words filter): each
        # finding in its own plain sentence, from the check's numbers
        found = _check_findings(st, la, imu, dv, scale)
        verdict = " ".join(found) if found else plain_error(report.get("verdict") or "the check failed") + "."
    r = _result("check", grade, headline, verdict, metrics, adv, [], truth)
    r["can_save"] = False
    if mended:
        r["ok"] = True  # usable: not failed
        r["rows_mended_px"] = round(dv, 4)
        r["verdict_unmended"] = unmended
    return r


# --------------------------------------------------------------------------- simulator truth
def _stereo_errors(est: Any, true: Any) -> dict:
    import cv2

    from ohs import geometry as G
    from ohs.sim.render import project_to_raw

    out = {"fx_err_px": float(est.K1[0, 0] - true.K1[0, 0]), "cx_err_px": float(est.K1[0, 2] - true.K1[0, 2]),
           "cy_err_px": float(est.K1[1, 2] - true.K1[1, 2]),
           "baseline_err_mm": float(np.linalg.norm(est.T) - np.linalg.norm(true.T)),
           "rel_rotation_err_deg": float(G.rotation_angle_deg(np.asarray(est.R) @ np.asarray(true.R).T))}
    w, h = (int(v) for v in true.image_size)
    rng = np.random.default_rng(0)
    z = rng.uniform(200, 450, 4000)
    m = 0.03 * w
    uv = rng.uniform([m, m], [w - m, h - m], (4000, 2))
    P = G.pixels_to_rays(uv, true.K_rect) * z[:, None]
    raw_l, raw_r = project_to_raw(P, true, "left"), project_to_raw(P, true, "right")
    ok = np.isfinite(raw_l).all(1) & np.isfinite(raw_r).all(1)
    rl = cv2.undistortPoints(raw_l[ok].reshape(-1, 1, 2), est.K1, est.D1, R=est.R1, P=est.P1).reshape(-1, 2)
    rr = cv2.undistortPoints(raw_r[ok].reshape(-1, 1, 2), est.K2, est.D2, R=est.R2, P=est.P2).reshape(-1, 2)
    dv = np.abs(rl[:, 1] - rr[:, 1])
    out.update(row_err_median_px=float(np.median(dv)), row_err_p95_px=float(np.percentile(dv, 95)))
    disp = rl[:, 0] - rr[:, 0] - (est.P1[0, 2] - est.P2[0, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        z_est = est.P1[0, 0] * est.baseline / disp
    good = np.isfinite(z_est)
    out["depth_scale_err_pct"] = float(np.median(z_est[good] / z[ok][good] - 1.0) * 100.0) if good.any() else float("nan")
    return out


def _plane_errors(est: dict, true: dict, R1_est: np.ndarray, R1_true: np.ndarray, K: np.ndarray,
                  size: tuple[int, int]) -> dict:
    from ohs import geometry as G

    w, h = size
    step = max(4, int(w // 80))
    uu, vv = np.meshgrid(np.arange(0, w, step) + 0.5, np.arange(0, h, step) + 0.5)
    rays = G.pixels_to_rays(np.column_stack([uu.ravel(), vv.ravel()]), K)
    out: dict = {}
    for name, t in true.items():
        if name not in est:
            continue
        n_e, n_t = np.asarray(R1_est).T @ est[name].normal, np.asarray(R1_true).T @ t.normal
        X_t = G.ray_plane_intersect(rays, n_t, t.d)
        X_e = G.ray_plane_intersect(rays, n_e, est[name].d)
        ok = np.isfinite(X_t).all(1) & np.isfinite(X_e).all(1) & (X_t[:, 2] > 150) & (X_t[:, 2] < 450)
        dist = np.linalg.norm(X_e[ok] - X_t[ok], axis=1) if ok.any() else np.array([np.nan])
        out[name] = {"angle_deg": float(np.degrees(np.arccos(np.clip(abs(float(n_e @ n_t)), 0, 1)))),
                     "d_err_mm": float(est[name].d - t.d), "point_err_median_mm": float(np.median(dist)),
                     "point_err_max_mm": float(np.max(dist))}
    return out


def _imu_errors(est: Any, true: Any, R1_est: np.ndarray, R1_true: np.ndarray) -> dict:
    from ohs import geometry as G

    R_e, R_t = np.asarray(R1_est).T @ np.asarray(est.R_ci), np.asarray(R1_true).T @ np.asarray(true.R_ci)
    return {"R_ci_err_deg": float(G.rotation_angle_deg(R_e.T @ R_t)),
            "time_offset_err_ms": 1e3 * float(est.time_offset - true.time_offset),
            "gyro_bias_err_mrad_s": 1e3 * float(np.linalg.norm(np.asarray(est.gyro_bias) - np.asarray(true.gyro_bias)))}


def sim_truth(kind: str, value: Any, target: Any, truth: Any) -> tuple[list, dict] | None:
    """``(metric rows, numbers)`` of the estimate against the simulator's true calibration."""
    if truth is None:
        return None
    rows: list[dict] = []
    nums: dict = {}
    try:
        stereo = value if kind == "stereo" else (target.stereo if target is not None else None)
        if kind in ("stereo", "check") and stereo is not None:
            e = _stereo_errors(stereo, truth.stereo)
            nums["stereo"] = e
            rows += [
                metric("Camera distance vs truth", f"{e['baseline_err_mm']:+.3f} mm", abs(e["baseline_err_mm"]) < 0.3,
                       "Estimated minus true distance between the cameras."),
                metric("Focal length vs truth", f"{e['fx_err_px']:+.2f} px", abs(e["fx_err_px"]) < 3.0,
                       "Estimated minus true focal length of the left camera."),
                metric("Image centre vs truth", f"{max(abs(e['cx_err_px']), abs(e['cy_err_px'])):.2f} px",
                       max(abs(e["cx_err_px"]), abs(e["cy_err_px"])) < 3.0, "Where the optical axis meets the image."),
                metric("Camera rotation vs truth", f"{e['rel_rotation_err_deg']:.3f}°", e["rel_rotation_err_deg"] < 0.1,
                       "Error of the rotation between the two cameras."),
                metric("Height mismatch on true points", f"{e['row_err_p95_px']:.3f} px (95 %)", e["row_err_p95_px"] < 0.3,
                       "True 3D points seen through this calibration: left and right must match in height."),
                metric("Depth scale vs truth", f"{e['depth_scale_err_pct']:+.3f} %", abs(e["depth_scale_err_pct"]) < 0.3,
                       "Median depth error of the two cameras with this calibration."),
            ]
        planes = value if kind == "lasers" else (target.lasers if (kind == "check" and target is not None) else None)
        if planes and target is not None:
            size = tuple(int(v) for v in truth.stereo.image_size)
            e = _plane_errors(planes, truth.lasers, target.stereo.R1, truth.stereo.R1, truth.stereo.K_rect, size)
            nums["lasers"] = e
            for n, x in e.items():
                title = _label(n).capitalize()
                rows += [
                    metric(f"{title} plane angle vs truth", f"{x['angle_deg']:.3f}°", x["angle_deg"] < 0.2,
                           "Angle between the estimated and the true laser line, as the left camera sees it."),
                    metric(f"{title} plane offset vs truth", f"{x['d_err_mm']:+.3f} mm", abs(x["d_err_mm"]) < 0.3,
                           "Estimated minus true distance of the plane from the camera."),
                    metric(f"{title} laser points vs truth",
                           f"{x['point_err_median_mm']:.3f} mm median, {x['point_err_max_mm']:.2f} mm max",
                           x["point_err_median_mm"] < 0.25, "Laser points over 150–450 mm with the estimated plane."),
                ]
        imu = value if kind == "imu" else (target.imu if (kind == "check" and target is not None) else None)
        if imu is not None and truth.imu is not None and target is not None:
            e = _imu_errors(imu, truth.imu, target.stereo.R1, truth.stereo.R1)
            nums["imu"] = e
            rows += [
                metric("Motion sensor mounting vs truth", f"{e['R_ci_err_deg']:.3f}°", e["R_ci_err_deg"] < 0.5,
                       "Error of the mounting rotation, as the left camera sees it."),
                metric("Time offset vs truth", f"{e['time_offset_err_ms']:+.2f} ms", abs(e["time_offset_err_ms"]) < 2.0,
                       "Error of the offset between the camera's and the motion sensor's clocks."),
                metric("Reading at rest vs truth", f"{e['gyro_bias_err_mrad_s']:.2f} mrad/s", e["gyro_bias_err_mrad_s"] < 1.0,
                       "Error of the motion sensor's reading at rest."),
            ]
    except Exception:  # a comparison only
        log.exception("simulator truth comparison failed")
        rows.append(metric("Comparison with the truth", "not available", None,
                           "It could not be worked out this time. The calibration itself is not affected."))
    return rows, nums


# --------------------------------------------------------------------------- entry points
def build_result(kind: str, value: Any, report: dict, *, view_ids: Sequence[int] = (), target: Any = None,
                 truth: Any = None, sim: bool | None = None, lines: Sequence[str] | None = None,
                 turned: bool = False, lasers_calibrated: bool = False, self_calibrate: bool = False) -> dict:
    """``CalibResult`` of a successful flow (``value``, ``report`` from ``capture.run_flow``).

    ``sim`` (default: a ``truth`` was given) marks a simulator session: its check ignores the
    engine's IMU part, which assumes a still board. ``lines``: the configured lasers, for a laser
    report without ``names`` (default the two standard lasers). ``turned``: [camera] upside_down (the laser
    result's note on the wiring, :func:`_wired_other_way`). ``lasers_calibrated`` (the checked calibration has the level
    laser the correction needs, :func:`corrects_height`) and ``self_calibrate`` (``[process] self_calibrate``): a check's height mismatch from RECT_DV_PX to under
    MENDED_DV_PX is one Make mesh corrects, and the check is "usable" (``rows_mended_px``), not failed.
    """
    tr = sim_truth(kind, value, target, truth)
    if kind == "stereo":
        return _stereo(value, report, view_ids, tr, turned)
    if kind == "lasers":
        return _lasers(value or {}, report, view_ids, tr, lines, turned)
    if kind == "imu":
        return _imu(value, report, tr)
    if kind == "check":
        return _check(report, tr, truth is not None if sim is None else bool(sim), lasers_calibrated, self_calibrate)
    raise ValueError(f"unknown calibration kind {kind!r}")


def part_summary(kind: str, report: dict, value: Any) -> str:
    """Short text for the setup step after saving ("0.21 px from 18 views")."""
    if kind == "stereo":
        return f"{float(report.get('rms', float('nan'))):.2f} px from {int(report.get('views_used', 0))} views"
    if kind == "lasers":
        res = report.get("residuals") or {}
        names = _laser_names(report, None)
        parts = [f"{_label(n)} {float(res[n]['median_abs_mm']):.2f} mm" for n in names
                 if n in (value or {}) and n in res and res[n].get("median_abs_mm") is not None]
        if len(names) == 2:
            head = "Both laser lines" if len(parts) == 2 else "One laser line"
        else:
            done = sum(n in (value or {}) for n in names)
            head = f"All {len(names)} laser lines" if done == len(names) else f"{done} of {len(names)} laser lines"
        return head + (f" ({', '.join(parts)})" if parts else "")
    if kind == "imu":
        rms, off = _num(report.get("residual_rms_deg")), _num(report.get("time_offset_s"))
        return (f"{rms:.2f}° fit" if rms is not None else "Motion sensor calibrated") + (
            f", offset {off * 1e3:.0f} ms" if off is not None else "")
    return "Calibration checked"
