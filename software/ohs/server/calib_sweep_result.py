"""The result of the "record and move" calibration in the shape the screens know (``CalibResult``), and its Save.

:func:`sweep_result` turns the engine's answer (:func:`ohs.app.calib_sweep.solve_sweep`) into a grade, a headline, one or two
sentences, what is still missing in words, and how it stands against the calibration in use. A part is ``good`` exactly when the
engine calls it good; below that the steps' own limits tell ``usable`` from ``poor``.

:func:`save` writes the cameras and every part that is good as one new calibration, through the same functions as
``CalibrationManager.save``. A part that is not good, or was not recorded, keeps its old calibration, carried over to the new cameras
as the Cameras step does (:mod:`ohs.server.calib_carry`), else it is dropped; the notes say which. With ``force`` everything that
was solved is saved, with its grade kept for Setup to say, except that a poor one never takes the place of an older one that can be carried over.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Collection, Sequence

from ohs.app import calib_sweep as S
from ohs.app.calib_flow import IMU_CHECK_OK_DEG
from ohs.server import calib_carry, calib_results
from ohs.server import calib_guide as guide
from ohs.server.calib_results import advice, metric
from ohs.server.calib_sweep_live import NOT_ANEW, again_twice, words
from ohs.server.protocol import ApiError
from ohs.server.util import safe_call

__all__ = ["KIND", "carry_over", "next_recording", "sweep_result", "save"]

log = logging.getLogger(__name__)

KIND = "sweep"
PART_NAMES = {"cameras": "cameras", "lasers": "lasers", "imu": "motion sensor"}
STEP_OF = {"cameras": "stereo", "lasers": "lasers", "imu": "imu"}
SAVE_HINT = "Check the free disk space and that no other program has the file open, then save again."
#: faults that leave the cameras usable: too little to be sure, or no better than the calibration in use
SOFT = {"missing", "loose", "not_judged", "worse_than_in_use"}
LASER_USABLE_MM = 0.3  # the Lasers step's "usable" (ohs.server.calib_results)
IMU_USABLE_DEG = 0.5  # the Motion sensor step's


def _and(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _are(parts: Sequence[str]) -> str:
    return f"{_and([PART_NAMES[p] for p in parts])} {'is' if list(parts) == ['imu'] else 'are'}"


def _mendable(entry: dict) -> bool:
    """An ``again`` that a new recording can mend."""
    return entry["what"] == "again" and not set(entry["why"]) <= set(NOT_ANEW)


def next_recording(missing: Sequence[dict]) -> dict:
    """What the next recording does with those there, the one rule for the words and for what is done: ``anew`` (the cameras'
    pictures were no good: none of them is used), else it adds, and ``redo`` names the parts whose own data (the lit pictures, the
    motion sensor's readings) is taken from the new one alone."""
    again = {m["part"] for m in missing if _mendable(m)}
    anew = "cameras" in again
    return {"anew": anew, "redo": [] if anew else [p for p in ("lasers", "imu") if p in again]}


def _carried(carry: dict | None, part: str) -> bool:
    return ((carry or {}).get(part) or {}).get("value") is not None


def _written(grades: dict[str, str], parts: Sequence[str], carry: dict | None, force: bool) -> list[str]:
    """The parts Save writes from this result: the good ones once the cameras are good; with ``force`` every solved one, but no poor
    one in the place of an older one that can be carried over."""
    if not force:
        return [p for p in parts if grades[p] == "good"] if grades["cameras"] == "good" else []
    if grades["cameras"] == "failed":
        return []
    return [p for p in parts if grades[p] in ("good", "usable") or grades[p] == "poor" and (p == "cameras" or not _carried(carry, p))]


def _value(calibration: Any, part: str) -> Any:
    return {"cameras": calibration.stereo, "lasers": calibration.lasers, "imu": calibration.imu}[part]


def _whys(report: dict) -> set[str]:
    return {str(w).split(": ")[-1] for w in report.get("why") or []}


def grades_of(res: Any, parts: Sequence[str]) -> dict[str, str]:
    """Each part's grade (module docstring); ``failed``: it could not be solved, or cannot be used at all."""
    out = {}
    for p in parts:
        r = res.report[p]
        if r.get("ok"):
            out[p] = "good"
        elif res.calibration is None or not _value(res.calibration, p) or (p == "cameras" and "swapped" in _whys(r)):
            out[p] = "failed"
        elif p == "cameras":
            out[p] = "usable" if _whys(r) <= SOFT else "poor"
        elif p == "lasers":
            worst = max((k["median_abs_mm"] for k in (r.get("kept_out") or {}).values()), default=LASER_USABLE_MM)
            whole = all(n in res.calibration.lasers for n in r["solve"]["names"])
            out[p] = "usable" if whole and worst < LASER_USABLE_MM and "cannot_measure" not in _whys(r) else "poor"
        else:
            deg = (r.get("kept_out") or {}).get("median_residual_deg")
            out[p] = "usable" if deg is not None and deg < IMU_USABLE_DEG else "poor"
    return out


def compared_words(res: Any, parts: Sequence[str]) -> tuple[str | None, list[str]]:
    """One sentence on how it stands against the calibration in use, judged on the same pictures, and the parts in which it is
    worse. None when there is none in use."""
    use = res.report.get("in_use")
    if use is None or res.calibration is None:
        return None, []
    if not use.get("compared"):
        return "It could not be compared with the calibration in use, which was made at another picture size.", []
    said, worse = [], []
    a = res.report["cameras"].get("against_in_use")
    if a:
        better = sum(a["in_use"][k] - a["new"][k] > a["scatter"][k] for k in a["new"])
        word = "worse" if len(a["worse"]) > better else "better" if better > len(a["worse"]) else "as good"
        worse += ["cameras"] if word == "worse" else []
        said.append(f"the cameras are {word}")
    r = res.report.get("lasers") or {}
    if "lasers" in parts and r.get("in_use"):
        bad = [guide.line_label(n) for n in r.get("worse_than_in_use") or []]
        worse += ["lasers"] if bad else []
        said.append(f"the {_and(bad)} laser{'s are' if len(bad) > 1 else ' is'} worse" if bad else "the lasers are as good or better")
    return (f"Against the calibration in use, on the same pictures, {_and(said)}." if said else None), worse


def _metrics(res: Any, parts: Sequence[str], lines: Sequence[str]) -> list[dict]:
    rows: list[dict] = []
    c = res.report["cameras"]
    k, u = c.get("kept_out") or {}, c.get("in_use") or {}

    def used(name: str, unit: str) -> str:
        return f"; the one in use: {u[name]:.2f} {unit}" if u.get(name) is not None else ""

    if k.get("views"):
        limit = S.stereo_mod.GOOD_RMS_PX
        rows += [metric("How well the corners fit", f"{k['fit_px']:.2f} px (want < {limit:g} px{used('fit_px', 'px')})", k["fit_px"] < limit,
                        "On pictures this calibration was not made from. Lower is better."),
                 metric("Left/right height mismatch", f"{k['rows_mean_px']:.2f} px (want < {S.ROWS_PX:g} px{used('rows_mean_px', 'px')})",
                        k["rows_mean_px"] < S.ROWS_PX, "The same point must sit at the same height in the left and the right picture.")]
        if k.get("length_worst_pct") is not None:
            rows.append(metric("Scale error", f"{k['length_worst_pct']:.2f} % (want < {S.SCALE_PCT:g} %{used('length_worst_pct', '%')})",
                               k["length_worst_pct"] < S.SCALE_PCT,
                               "The board's size measured by the cameras against its printed size, at the worst distance."))
        rows += [metric("Distance between the cameras", f"{c['numbers']['baseline_mm']:.2f} mm", None, "About 60 mm on the OpenHandScan head."),
                 metric("Pictures used", f"{len(c['chosen'])} of {c['candidates']:,} good ones", None, "The app picks a varied set.")]
    if res.calibration is None:
        return rows
    if "lasers" in parts:
        kept = res.report["lasers"].get("kept_out") or {}
        for n in lines or tuple(kept):
            label, mm = guide.line_label(n), (kept.get(n) or {}).get("median_abs_mm")
            rows.append(metric(f"{label[:1].upper()}{label[1:]} laser line", "not worked out" if mm is None else f"{mm:.2f} mm (want < {S.LASER_FIT_MM:g} mm)",
                               mm is not None and mm < S.LASER_FIT_MM,
                               "How far its points lie from its flat sheet of light, on pictures it was not made from."))
    if "imu" in parts:
        r = res.report["imu"]
        deg, old = ((r.get(x) or {}).get("median_residual_deg") for x in ("kept_out", "in_use"))
        text = "not worked out" if deg is None else f"{deg:.2f}° (want < {IMU_CHECK_OK_DEG:g}°{'' if old is None else f'; the one in use: {old:.2f}°'})"
        rows.append(metric("Motion sensor against the pictures", text, deg is not None and deg < IMU_CHECK_OK_DEG,
                           "How far the turning it measured is from the turning the pictures show."))
    return rows


def sweep_result(res: Any, parts: Sequence[str], *, turned: bool = False, truth: Any = None, note: str | None = None,
                 carry: dict | None = None, lines: Sequence[str] = (), before: Collection[str] = ()) -> dict:
    """The ``CalibResult`` of a solve, and beside its fields: ``parts`` (each with ``grade``, ``ok``, ``text``), ``missing`` (the
    engine's list, each with ``text``), ``compared`` (one sentence or None), ``worse`` (parts worse than in use), ``saves`` (the
    parts Save writes: ``now``, and ``anyway`` with force; ``kept``: those whose older calibration a plain Save keeps), ``next``
    (:func:`next_recording`) and ``notes``. ``before``: the parts that said ``again`` before in this session."""
    grades = grades_of(res, parts)
    good = [p for p in parts if grades[p] == "good"]
    if res.ok:
        grade = "good"
    elif grades["cameras"] == "failed":
        grade = "failed"
    else:  # never "good" with something missing; a part that could not be solved is as bad as a poor one
        grade = "poor" if {"poor", "failed"} & set(grades.values()) else "usable"

    def say(m: dict) -> str:
        return again_twice(m) if _mendable(m) and m["part"] in before else words(m, turned)

    said = list(dict.fromkeys(say(m) for m in res.missing))
    first = res.missing[0] if res.missing else {"what": None, "part": None}
    plan = next_recording(res.missing)
    kept = [p for p in ("lasers", "imu") if p not in good and _carried(carry, p)]
    compared, worse = compared_words(res, parts)
    if res.ok:
        headline, verdict = "Good calibration", f"The {_are(parts)} calibrated. Press Save to use it."
    elif first["what"] == "again" and "cameras" in good:  # what is good comes first, and that it can be kept
        older = f"; your older calibration of the {_and([PART_NAMES[p] for p in kept])} stays with them" if kept else ""
        headline, verdict = f"The {_are(good)} good", f"Press Save to keep them{older}. {said[0]}"
    elif first["what"] == "again":
        headline = "Left and right cameras are swapped" if not _mendable(first) else \
            "The cameras do not come out well" if "cameras" in before else "Record it again"
        verdict = said[0]
    else:
        headline = "Almost there" if "cameras" in good else "Something is still missing"
        verdict = (f"The {_are(good)} good. " if good else "") + f"Press Record again, it adds to what is there. {said[0]}"
    if compared:
        verdict += f" {compared}"
    truths, numbers = [], {}
    for p in parts if truth is not None and res.calibration is not None else ():
        value = _value(res.calibration, p)
        got = calib_results.sim_truth(STEP_OF[p], value, res.calibration, truth) if value else None
        if got:
            truths += got[0]
            numbers.update(got[1])
    adv = [advice(t, "start_over" if plan["anew"] and i == 0 else "add_views") for i, t in enumerate(said[:5])]
    out = calib_results._result(KIND, grade, headline, verdict, _metrics(res, parts, lines), adv, truth=(truths, numbers) if numbers else None)

    def of_part(p: str) -> str:
        if grades[p] == "good":
            return "Good."
        return next((say(m) for m in res.missing if m["part"] == p), "It waits for the cameras.")

    out["parts"] = {p: {"grade": grades[p], "ok": grades[p] == "good", "text": of_part(p)} for p in parts}
    out["missing"] = [{**m, "text": say(m)} for m in res.missing]
    out["compared"], out["worse"] = compared, worse
    out["saves"] = {"now": _written(grades, parts, carry, False), "anyway": _written(grades, parts, carry, True), "kept": kept}
    out["next"] = plan
    notes = ([note] if note else []) + [calib_carry.words(c, saved=False) for p, c in (carry or {}).items() if c and p not in good]
    if notes:
        out["notes"] = notes
    return out


# --------------------------------------------------------------------------- the older parts, and Save
def _has(calib: Any, part: str) -> bool:
    return calib is not None and (bool(calib.lasers) if part == "lasers" else calib.imu is not None)


def carry_over(s: Any, res: Any, existing: Any, ctx: Any) -> dict:
    """The lasers and the motion sensor of the calibration in use moved over to the new cameras, where this one has none that is
    good: worked out in the job, so that the result can say what Save does. ``{"lasers", "imu"}``, None where there is nothing."""
    from ohs.server.jobs import JobCancelled

    def progress(k: int, n: int) -> None:
        ctx.check()
        ctx.progress(0.95 + 0.04 * min(1.0, (k + 1) / max(n, 1)), "Carrying the older parts over to the new cameras…")

    out: dict = {"lasers": None, "imu": None}
    for p in out:
        if not _has(existing, p) or (p in s.parts and res.report[p]["ok"]):
            continue
        try:
            out[p] = calib_carry.carry_part(p, existing, res.calibration.stereo, base=s.rec_base, spec=s.spec, paper=s.paper, lines=s.lines,
                                            progress=progress, cancelled=JobCancelled)
        except JobCancelled:
            raise
        except Exception:  # never at the cost of the result: Save tries again, moved over only
            log.exception("carrying the %s over to the new cameras failed", p)
    s.carry_from = getattr(existing, "id", None)
    return out


def _carried_at_save(s: Any, existing: Any, grades: dict[str, str]) -> dict:
    """The older parts moved over, where the new one is not good."""
    out: dict = {"lasers": None, "imu": None}
    for p in out:
        if grades.get(p) == "good" or not _has(existing, p):
            continue
        out[p] = (s.carry or {}).get(p) if getattr(s, "carry_from", None) == existing.id else None
        if out[p] is None:  # not worked out in the solve, or the file changed since
            try:
                out[p] = calib_carry.carry_part(p, existing, s.value.stereo, base=s.rec_base, spec=s.spec, paper=s.paper, lines=s.lines,
                                                resolve=False)
            except Exception:  # never at the cost of the new calibration: dropped, as the Cameras step does
                log.exception("carrying the %s over at Save failed: dropped", p)
    return out


def _note(p: str, s: Any, existing: Any, grade: str | None, written: bool, c: dict | None) -> list[str]:
    """What Save did with a part, in words, when it is not simply the new good one."""
    name, one = PART_NAMES[p], p == "imu"
    out = []
    if written:
        if grade != "good":
            out.append(f"The older calibration of the {name} was replaced by the new one, which is only {grade}."
                       if p != "cameras" and _has(existing, p)
                       else f"The new calibration of the {name} is only {grade}.")
        if p == "lasers":
            out += [f"The {guide.line_label(n)} laser could not be calibrated from these recordings, so it is missing now."
                    for n in s.lines if n not in s.value.lasers]
    elif c and c.get("value") is not None:
        if grade == "poor":
            out.append(f"The new calibration of the {name} is poor, so the older one was kept.")
        out.append(calib_carry.words(c))
    elif c:
        out.append(calib_carry.words(c))
    else:
        out.append(f"The {name} {'is' if one else 'are'} not calibrated"
                   + (": the old calibration could not be carried over to the new cameras." if _has(existing, p) else " yet."))
    return out


def save(mgr: Any, s: Any, force: bool = False) -> dict:
    """Save the result (module docstring)."""
    from ohs.app import capture
    from ohs.server.setup import kept_verdict

    st = mgr.st
    with st._lock:
        r = s.result
        if r is None or s.state != "result" or s.value is None:
            raise ApiError(409, "There is no calibration result to save.", "Press Record first.")
        grades = {p: x["grade"] for p, x in r["parts"].items()}
        if not r["saves"]["anyway" if force else "now"]:
            raise ApiError(409, f"The cameras are only {r['parts']['cameras']['grade']}, so this is not saved unless you ask for it.",
                           "Record again to make it better, or press Save anyway.")
        path = st.setup.calibration_path(s.target)
        existing = st.setup.load_calibration(s.target)
        temp = capture.recording_temperature(s.solved_from)
        if temp is None:
            temp = safe_call("reading the IMU temperature", lambda: st.devices.imu_temp_c())
        new, _ = capture.merge_calibration(existing, "stereo", s.value.stereo, temperature_c=temp)
        carried = _carried_at_save(s, existing, grades)
        parts = _written(grades, list(r["parts"]), carried, force)
        for p in ("lasers", "imu"):
            if p in parts:
                carried[p] = None
        # what a carried part was saved at, or is judged at today: asked while its file is still there
        kept_grade = {p: st.setup.part_grade(s.target, p) for p, c in carried.items() if c}
        new = calib_carry.apply(new, existing, carried)
        if "lasers" in parts:
            new, _ = capture.merge_calibration(new, "lasers", s.value.lasers, lasers=s.lines, temperature_c=temp)
        if "imu" in parts:
            new, _ = capture.merge_calibration(new, "imu", s.value.imu, temperature_c=temp)
        try:
            backup = capture.save_calibration(new, path)
        except OSError as e:
            log.warning("the calibration could not be written to %s: %s", path, e)
            raise ApiError(500, "The calibration could not be saved.", SAVE_HINT) from e
        notes = [t for p in ("cameras", "lasers", "imu") for t in _note(p, s, existing, grades.get(p), p in parts, carried.get(p))]
        try:
            for p in ("cameras", "lasers", "imu"):
                step = STEP_OF[p]
                c = carried.get(p)
                if p in parts:
                    st.setup.record_part(s.target, step, calib_results.part_summary(step, s.report[p]["solve"], _value(s.value, p)), s.id,
                                         grade=grades[p], verdict=None if grades[p] == "good" else kept_verdict(r["parts"][p]["text"]))
                elif c and c.get("value") is not None:
                    grade, verdict = (c.get("grade_after"), calib_carry.words(c)) if c.get("how") == "resolved" else kept_grade[p]
                    st.setup.record_part(s.target, step, calib_carry.summary(c), s.id, grade=grade, verdict=verdict)
                else:
                    st.setup.drop_part(s.target, step)
        except OSError as e:  # the disk is full just now: the file is the new one already, and saving again writes the rest
            log.warning("Setup's record of the saved calibration could not be written: %s", e)
            raise ApiError(500, "The calibration could not be saved.", SAVE_HINT) from e
        if backup is not None:
            notes.append(f"The previous calibration is kept as {Path(backup).name}.")
        s.mark_saved({"path": str(path), "backup": str(backup) if backup is not None else None, "notes": notes, "parts": list(parts)})
        mgr._end(s, keep=True)
        if s.target == "device":
            st.devices.reload_calibration()
    setup_state = st.setup.state()
    log.info("saved the %s to %s", ", ".join(parts), path)
    st.notify("info", f"Saved the calibration of the {_and([PART_NAMES[p] for p in parts])}. {' '.join(notes)}".rstrip())
    st.hub.publish_json({"type": "setup", **setup_state})
    mgr.publish()
    st.publish_device()
    return {"session": s.to_dict(), "setup": setup_state}
