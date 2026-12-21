"""A calibration step saved below the quality bar ("Save anyway": usable or poor) does not look good afterwards.

Setup's checklist row says what the step was saved as: usable is a done row "Saved as usable: <what the verdict says is
short of good>", poor a warning row "Saved as poor: <...> Do the <step> step again." (the one instruction). The kept
verdict loses the result page's pointers and its in-session advice (``setup.kept_verdict``). A step saved as poor makes
the calibration's status "Check recommended" for that part until the step is done again. Good saves and setup states
kept before the grade read exactly as the code before this change did. The saves go through ``POST /api/calibration/save`` with
results built by ``calib_results.build_result`` from engine-shaped reports (no solve of a recording runs here).
"""
from __future__ import annotations

import dataclasses
import json
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
requests = pytest.importorskip("requests")

from ohs.server import calib_carry  # noqa: E402
from ohs.server import calib_results as cr  # noqa: E402
from ohs.server.testing import ServerThread  # noqa: E402
from test_laser_views_disagree import _fit, _two_lasers  # noqa: E402
from test_server_calib_health import _app, _calibrate  # noqa: E402

# --------------------------------------------------------------------------- real results
def _r_lasers_disagree() -> dict:
    planes, rep = _fit({0: 3.0, 1: 3.0, 2: 3.0})
    return cr.build_result("lasers", planes, rep)


def _r_lasers_two_disagree() -> dict:
    planes, rep = _two_lasers("disagree")
    return cr.build_result("lasers", planes, rep)


def _r_lasers_cannot() -> dict:
    planes, rep = _fit()
    rep["lasers"]["vertical"]["sheet"] = {"line": "vertical", "measured_from": "left", "lever_mm": 6.9,
                                          "depth_per_px_mm": 11.3, "measures": "cannot"}
    return cr.build_result("lasers", planes, rep)


def _stereo_value():
    from ohs.types import StereoCalibration

    K = np.array([[720.0, 0, 639.5], [0, 720.0, 399.5], [0, 0, 1]])
    return StereoCalibration.build((1280, 800), K, np.zeros(5), K, np.zeros(5), np.eye(3), np.array([-60.0, 0, 0]))


def _stereo_rep(**kw) -> dict:
    n = int(kw.get("views_used", 16))
    rep = {"rms": 0.21, "coverage_left": 0.8, "coverage_right": 0.75, "views_used": n, "views_total": n,
           "views_rejected": [], "max_tilt_deg": 38.0, "baseline_mm": 60.0,
           "rectification_check": {"mean_abs_dv_px": 0.08, "scale_error_pct": 0.05},
           "frame_indices": list(range(n)), "per_view_errors": [{"pair": k, "left": 0.2, "right": 0.22} for k in range(n)]}
    rep.update(kw)
    return rep


def _r_stereo(**kw) -> dict:
    rep = _stereo_rep(**kw)
    return cr.build_result("stereo", _stereo_value(), rep, view_ids=range(rep["views_used"]))


IMU_REP = {"residual_rms_deg": 0.05, "time_offset_s": 0.03, "gyro_bias": [0.004, -0.003, 0.002], "xcorr_peak": 0.95,
           "outlier_fraction": 0.0, "excitation_rad_s": [0.6, 0.5, 0.4], "frames": 200, "frames_with_pose": 195,
           "ok": True, "R_ci_angle_deg": 90.4}


def _r_imu(**kw) -> dict:
    return cr.build_result("imu", None, {**IMU_REP, **kw})


def test_the_real_results_are_what_the_rows_are_built_from():
    """The results below are the app's own (their grade and the advice-carrying verdict they end with)."""
    r = _r_lasers_disagree()
    assert r["grade"] == "poor" and r["verdict"].endswith("The advice below says which views."), r["verdict"]
    r = _r_lasers_cannot()
    assert r["grade"] == "poor" and r["verdict"].endswith("The advice below says what to change."), r["verdict"]
    r = _r_stereo(rms=0.6, views_used=10)
    assert r["grade"] == "usable" and r["verdict"].endswith(r["advice"][0]["text"]), r
    r = _r_stereo(rms=1.4, coverage_left=0.3, views_used=6, max_tilt_deg=10.0)
    assert r["grade"] == "poor" and r["verdict"].endswith(r["advice"][0]["text"]), r
    r = _r_imu(ok=False, residual_rms_deg=2.1, xcorr_peak=0.4, outlier_fraction=0.3)
    assert r["grade"] == "poor" and r["verdict"].endswith("Rotate a bit faster and more, and record again."), r
    r = _r_imu(ok=False, residual_rms_deg=0.4, outlier_fraction=0.1)
    assert r["grade"] == "usable" and r["verdict"].endswith("Record again."), r


# --------------------------------------------------------------------------- the server
@pytest.fixture
def env(tmp_path):
    app = _app(tmp_path)
    with ServerThread(app) as srv:
        cal = _calibrate(tmp_path)
        yield {"url": srv.url, "root": tmp_path, "st": app.state.studio, "cal": cal}


def _session(kind: str, value, result: dict, *, target="device", report=None, carry=None, root=None, sid=None):
    s = SimpleNamespace(
        id=sid or f"{kind}-{result['grade']}", kind=kind, target=target, active=True, state="result", recording=None,
        result=result, value=value, lines=("vertical", "horizontal"), report=report or {}, spec=None, paper="letter",
        rec_base=root, _emit_lock=threading.RLock(), exposure_controlled=False, stop=lambda: None)
    if carry is not None:
        s.carry = carry
    s.mark_saved = lambda d: None
    s.to_dict = lambda: {"id": s.id}
    return s


def _plain(grade: str, verdict: str = "x", kind: str = "lasers") -> dict:
    return {"kind": kind, "ok": grade in ("excellent", "good"), "grade": grade, "headline": "x", "verdict": verdict,
            "advice": []}


def _save(env, s):
    env["st"].calibration.session = s
    r = requests.post(env["url"] + "/api/calibration/save", json={"force": True}, timeout=60)
    assert r.status_code == 200, r.text
    env["st"].calibration.session = None
    return r.json()


def _setup(env) -> tuple[dict, str]:
    r = requests.get(env["url"] + "/api/setup", timeout=30)
    assert r.status_code == 200, r.text
    return r.json(), r.text


def _step(s: dict, sid: str) -> dict:
    return next(x for x in s["steps"] if x["id"] == sid)


def _imu_value(env):
    from ohs.types import ImuCalibration

    return env["cal"].imu if env["cal"].imu is not None else ImuCalibration()


def _moved_over(planes, kind="lasers", how="transformed", grade_after=None) -> dict:
    """A carried part as calib_carry.carry_part makes it: moved over (the same planes) or worked out again."""
    rec = {"how": how, "when": "2026-12-20T10:00:00+00:00", "recording": None, "recorded": None,
           "grade_before": None, "grade_after": grade_after, "shift_mm": 0.0, "shift_mm_total": 0.0}
    return {"kind": kind, "value": planes, "how": how, "reason": None, "carried": rec, "recording": None,
            "recorded": None, "grade_before": None, "grade_after": grade_after, "shift_mm": 0.0, "shift_mm_total": 0.0,
            "left_out": [], "words": ""}


def _redo_cameras(env, part: dict | None, result: dict | None = None):
    existing = env["st"].setup.load_calibration("device")
    carry = {"base_id": existing.id, "lasers": part, "imu": None}
    _save(env, _session("stereo", existing.stereo, result or _plain("good", kind="stereo"),
                        report={"rms": 0.2, "views_used": 20}, carry=carry, root=env["root"]))


ROW_POOR_DISAGREE = ("Saved as poor: The vertical laser's line did not stay on one sheet between views, so it is not "
                     "calibrated well. Do the Lasers step again.")
REASON_LASERS = ("The laser calibration was saved as poor, below the quality bar, with Save anyway. Doing the Lasers "
                 "step again clears this.")


def test_lasers_saved_as_poor_views_disagree(env):
    """The 2026-12-17 case, with the app's own verdict: no pointer to the result page's advice reaches the row."""
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree()))
    s, _ = _setup(env)
    row = _step(s, "lasers")
    assert row["state"] == "warn" and row["summary"] == ROW_POOR_DISAGREE, row
    assert s["calibration"]["parts"]["lasers"]["grade"] == "poor"
    h = s["calibration_health"]
    assert h["state"] == "check" and h["part"] == "lasers" and h["reason"] == REASON_LASERS, h
    assert h["action"]["step"] == "lasers"
    assert [(r["source"], r["kind"], r["value"]) for r in h["reasons"]] == [("saved_step", "saved_poor", None)]


def test_two_lasers_disagreeing_and_a_laser_that_cannot_measure(env):
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_two_disagree()))
    assert _step(_setup(env)[0], "lasers")["summary"] == (
        "Saved as poor: The vertical and the second vertical lasers' lines did not stay on one sheet between views, so "
        "they are not calibrated well. Do the Lasers step again.")
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_cannot()))
    assert _step(_setup(env)[0], "lasers")["summary"] == (
        "Saved as poor: The vertical laser cannot measure depth as it is set up, so scans get no points from it. Do the "
        "Lasers step again.")


def test_cameras_saved_as_usable_and_as_poor(env):
    _redo_cameras(env, _moved_over(dict(env["cal"].lasers)), _r_stereo(rms=0.6, views_used=10))
    s, _ = _setup(env)
    row = _step(s, "stereo")
    assert row["state"] == "done" and row["summary"] == (
        "Saved as usable: It works (0.60 px from 10 views), but scans will be less accurate than they could be."), row
    assert s["calibration_health"]["state"] == "valid"
    _redo_cameras(env, _moved_over(dict(env["cal"].lasers)), _r_stereo(rms=1.4, coverage_left=0.3, views_used=6,
                                                                       max_tilt_deg=10.0))
    s, _ = _setup(env)
    row = _step(s, "stereo")
    assert row["state"] == "warn" and row["summary"] == (
        "Saved as poor: The error is 1.40 px from 6 views: scans would be inaccurate. Do the Cameras step again."), row
    h = s["calibration_health"]
    assert h["state"] == "check" and h["part"] == "cameras" and h["reason"] == (
        "The camera calibration was saved as poor, below the quality bar, with Save anyway. Doing the Cameras step "
        "again clears this."), h


def test_motion_sensor_saved_as_usable_and_as_poor(env):
    _save(env, _session("imu", _imu_value(env), _r_imu(ok=False, residual_rms_deg=0.4, outlier_fraction=0.1)))
    s, _ = _setup(env)
    row = _step(s, "imu")
    assert row["state"] == "done" and row["summary"] == (
        "Saved as usable: The motion sensor and the board disagree by 0.40° (typical)."), row
    assert s["calibration_health"]["state"] == "valid"
    _save(env, _session("imu", _imu_value(env), _r_imu(ok=False, residual_rms_deg=2.1, xcorr_peak=0.4,
                                                       outlier_fraction=0.3)))
    s, _ = _setup(env)
    row = _step(s, "imu")
    assert row["state"] == "warn" and row["summary"] == (
        "Saved as poor: The motion sensor and the board disagree by 2.10° (typical). Do the Motion sensor (IMU) step "
        "again."), row
    assert s["calibration_health"]["part"] == "imu" and s["calibration_health"]["reason"] == (
        "The motion sensor calibration was saved as poor, below the quality bar, with Save anyway. Doing the Motion "
        "sensor (IMU) step again clears this.")


INSTRUCTION = re.compile(r"\b(Add|Drop|Press|Record|Rotate|Start over|Hold the board|Keep the whole board)\b|below")


def test_no_row_carries_advice_or_a_pointer(env):
    """Every row of a real verdict: no pointer, no in-session advice; poor ends with the one instruction, usable none."""
    cases = [("lasers", env["cal"].lasers, r) for r in (_r_lasers_disagree(), _r_lasers_two_disagree(),
                                                         _r_lasers_cannot())]
    cases += [("imu", _imu_value(env), _r_imu(ok=False, residual_rms_deg=0.4, outlier_fraction=0.1)),
              ("imu", _imu_value(env), _r_imu(ok=False, residual_rms_deg=2.1, xcorr_peak=0.4, outlier_fraction=0.3))]
    for kind, value, r in cases:
        _save(env, _session(kind, value, r))
        row = _step(_setup(env)[0], kind)
        text = row["summary"]
        if r["grade"] == "poor":
            assert text.endswith(" step again.") and text.count("step again") == 1, text
            text = text[: text.rindex(" Do the ")]
        else:
            assert "again" not in text, text
        assert not INSTRUCTION.search(text), text


def test_the_grade_stays_with_lasers_moved_over(env):
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree()))
    existing = env["st"].setup.load_calibration("device")
    _redo_cameras(env, _moved_over(dict(existing.lasers)))
    s, _ = _setup(env)
    assert _step(s, "stereo")["state"] == "done"
    row = _step(s, "lasers")
    assert row["state"] == "warn" and row["summary"] == ROW_POOR_DISAGREE, row
    assert s["calibration_health"]["state"] == "check" and s["calibration_health"]["part"] == "lasers"


def test_lasers_worked_out_again_take_the_carrys_grade(env):
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree()))
    existing = env["st"].setup.load_calibration("device")
    part = _moved_over(dict(existing.lasers), how="resolved", grade_after="usable")
    _redo_cameras(env, part)
    s, _ = _setup(env)
    row = _step(s, "lasers")
    assert row["state"] == "done" and row["summary"] == "Saved as usable: " + calib_carry.words(part), row
    assert "did not stay on one sheet" not in row["summary"]
    assert s["calibration"]["parts"]["lasers"]["grade"] == "usable"
    assert s["calibration_health"]["state"] == "valid"
    # worked out again at good: nothing below good is kept
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree()))
    existing = env["st"].setup.load_calibration("device")
    _redo_cameras(env, _moved_over(dict(existing.lasers), how="resolved", grade_after="good"))
    s, _ = _setup(env)
    assert _step(s, "lasers")["state"] == "done" and "grade" not in s["calibration"]["parts"]["lasers"]
    assert s["calibration_health"]["state"] == "valid"


def test_a_good_laser_step_after_a_poor_one_clears_it(env):
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree()))
    _save(env, _session("lasers", env["cal"].lasers, _plain("excellent")))
    s, _ = _setup(env)
    assert _step(s, "lasers")["state"] == "done" and s["calibration_health"]["state"] == "valid"
    assert "grade" not in s["calibration"]["parts"]["lasers"]


def test_grades_stay_with_their_target(env):
    st = env["st"]
    p = st.setup.calibration_path("sim")
    p.parent.mkdir(parents=True, exist_ok=True)
    dataclasses.replace(env["cal"], id="sim-1").save(p)
    _save(env, _session("lasers", env["cal"].lasers, _r_lasers_disagree(), target="sim"))
    _save(env, _session("lasers", env["cal"].lasers, _plain("good")))
    sim, dev = st.setup.state("sim"), st.setup.state("device")
    assert _step(sim, "lasers")["summary"] == ROW_POOR_DISAGREE and sim["calibration_health"]["state"] == "check"
    assert _step(dev, "lasers")["state"] == "done" and "grade" not in dev["calibration"]["parts"]["lasers"]
    assert dev["calibration_health"]["state"] == "valid"


# --------------------------------------------------------------------------- the same as the reference copy
#: what ``GET /api/setup`` gave on the code before this change (main dd7008c) for the same Lasers save on the same
#: calibration: its ``calibration.parts`` and ``steps``, the times replaced by "<time>". Taken once by running that code;
#: the steps' "today" holds because the test saves and reads on the same day.
_REF_STEPS = [
    {"id": "connect", "state": "todo", "summary": "Connect the scanner (or try the simulator)", "when": None},
    {"id": "selftest", "state": "todo",
     "summary": "Test the cameras, the motion sensor, the lasers and dots and the trigger (1 minute)", "when": None},
    {"id": "print", "state": "todo", "summary": "Print the board, then measure its 100 mm bar", "when": None},
    {"id": "stereo", "state": "done", "summary": "Calibrated (0.00 px), today", "when": "<time>"},
    {"id": "lasers", "state": "done", "summary": "One laser line, today", "when": "<time>"},
    {"id": "imu", "state": "done", "summary": "Motion sensor calibrated, today", "when": "<time>"},
    {"id": "check", "state": "todo", "summary": "Run the calibration check (2 minutes)", "when": None},
]


def _ref_parts(session: str) -> dict:
    return {"stereo": None, "lasers": {"when": "<time>", "summary": "One laser line", "session": session}, "imu": None}


_ISO = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")


def _timeless(obj):
    """The times made "<time>", as in the literal above."""
    if isinstance(obj, dict):
        return {k: _timeless(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_timeless(v) for v in obj]
    return "<time>" if isinstance(obj, str) and _ISO.match(obj) else obj


def _ours(env) -> str:
    s = json.loads(_setup(env)[1])
    return json.dumps(_timeless({"parts": s["calibration"]["parts"], "steps": s["steps"]}))


def test_a_good_save_reads_as_the_reference(env):
    _save(env, _session("lasers", env["cal"].lasers, _plain("good"), sid="lasers-good"))
    assert _ours(env) == json.dumps({"parts": _ref_parts("lasers-good"), "steps": _REF_STEPS})  # to the byte


def test_a_state_kept_before_the_grade_reads_as_the_reference(env):
    """A poor save recorded by the app before this change (no grade, no verdict) reads as the reference reads it."""
    _save(env, _session("lasers", env["cal"].lasers, _plain("poor"), sid="lasers-poor"))
    store = env["st"].setup.store
    info = {k: v for k, v in store.target("device")["parts"]["lasers"].items() if k not in ("grade", "verdict")}
    store.set_part("device", "lasers", info)
    assert _ours(env) == json.dumps({"parts": _ref_parts("lasers-poor"), "steps": _REF_STEPS})


def test_the_status_reads_a_poor_step_alone():
    from ohs.calib import health

    now = "2026-12-20T10:00:00+00:00"
    assert health.status(now=now)["state"] == "valid"
    h = health.status(now=now, saved_grades={"lasers": "poor", "imu": "usable"})
    assert h["state"] == "check" and h["part"] == "lasers" and h["label"] == "Check recommended", h
    assert health.status(now=now, saved_grades={"imu": "usable"})["state"] == "valid"
    # a passed calibration check does not look at what made the step poor: it stays
    h = health.status(now=now, saved_grades={"lasers": "poor"}, last_check={"when": "2026-12-20T09:00:00+00:00",
                                                                            "ok": True})
    assert h["state"] == "check" and h["part"] == "lasers"
