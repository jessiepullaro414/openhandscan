"""lasergrade (2026-12-24): when the Lasers step is green, the laser calibration must really be good.

On 2026-12-17 23:46 the step called the second horizontal laser's fit "good" (a median over all its points) and the
calibration "usable", with a fit rms of 1.72 mm over all points, 3 of 13 views rejected, 75 % of the points on the sheet
and its own check recommended. The fit's own warnings count now: every point's rms, the share of points that fit, the
rejected views and how far a view left out of the fit is missed along the measuring ray. A laser never seen near or far
makes the step "not enough yet" (an advice, not an error), and a calibration saved before this is judged again for
display only.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ohs.calib import laser_planes as lp
from ohs.server import calib_guide as guide
from ohs.server import calib_results as cr
from test_laser_views_disagree import VIEWS, K, _clean, _obs

SIZE = (1280, 800)
TWO = ("vertical", "horizontal")
FOUR = ("vertical", "horizontal", "vertical_2", "horizontal_2")
RANGE = [205, 265, 280, 300, 330, 345, 410]  # one view near, five between, one far
MIDDLE = [262, 270, 280, 300, 320, 330, 345]  # the owner's recordings: nothing near, nothing far


# --------------------------------------------------------------------------- the engine: a view left out of the fit
def _dists(obs):
    for o, (z, _, _) in zip(obs, VIEWS):
        o.distance_mm, o.baseline_mm = float(z), 60.0
    return obs


def test_the_fit_says_how_far_a_view_left_out_is_missed_along_the_ray():
    _, rep = lp.fit_laser_planes(_dists(_obs()), K, names=("vertical",))
    e = rep["lasers"]["vertical"]
    m = e["left_out_mm"]
    assert m["views"] == len(VIEWS) and 0.0 <= m["median"] <= m["worst"] < 0.8, m
    assert "left_out" not in e["check"]["why"]
    assert [o["distance_mm"] for o in e["per_observation"]] == [float(z) for z, _, _ in VIEWS]
    # one view on a sheet turned 21 degrees: it is not in the fit, and the miss of that view is the worst one
    _, rep = lp.fit_laser_planes(_dists(_obs({3: 21.0})), K, names=("vertical",))
    m = rep["lasers"]["vertical"]["left_out_mm"]
    assert m["worst_index"] == 3 and m["worst"] > 5.0, m


def test_the_miss_is_along_the_ray_not_from_the_sheet():
    """A sheet parallel to itself 0.2 mm away: the rays cross it at a slant, so the depth is off by more than 0.2 mm."""
    n = np.array([1.0, 0.0, 0.1]) / np.hypot(1.0, 0.1)
    P = np.array([[0.0, y, 300.0] for y in (-20.0, 0.0, 20.0)])
    P[:, 0] = (-(n[2] * 300.0) - 40.0) / n[0]
    miss = lp.ray_miss_mm(P, n, 40.0 + 0.2, np.zeros(3))
    r = P[1] / np.linalg.norm(P[1])
    assert np.allclose(np.abs(miss[1]), 0.2 / abs(float(n @ r))) and abs(miss[1]) > 1.0


def _entry(**kw) -> dict:
    return {"ok": True, "rms_mm": 0.05, "inlier_fraction": 1.0, "views_rejected": [], **kw}


def test_the_limits_left_out_and_the_rms_of_every_point():
    rep = {"lasers": {"vertical": _entry(left_out_mm={"median": 0.7, "worst": 3.0, "worst_index": 1, "views": 8}),
                      "horizontal": _entry(left_out_mm={"median": 0.9, "worst": 3.0, "worst_index": 1, "views": 8})}}
    assert lp.fit_checks(rep) == ["horizontal"] and rep["lasers"]["horizontal"]["check"]["why"] == ["left_out"]
    rep = {"lasers": {"vertical": _entry(), "horizontal": _entry()},
           "residuals": {"vertical": {"rms_mm": 0.24}, "horizontal": {"rms_mm": 1.72}}}
    assert lp.fit_checks(rep) == ["horizontal"] and rep["lasers"]["horizontal"]["check"]["why"] == ["rms_all"]


def test_the_residuals_do_not_say_good_when_the_fit_says_check():
    rep = {"lasers": {"vertical": _entry(), "horizontal": _entry(inlier_fraction=0.75)},
           "residuals": {n: {"rms_mm": 0.1, "median_abs_mm": 0.1, "ok": True, "verdict": "good"} for n in TWO}}
    lp.fit_checks(rep)
    lp.mark_residuals(rep)
    assert rep["residuals"]["vertical"]["ok"] is True and rep["residuals"]["vertical"]["verdict"] == "good"
    r = rep["residuals"]["horizontal"]
    assert r["ok"] is False and r["verdict"] == "check recommended: inliers", r


# --------------------------------------------------------------------------- the step's result
def _report(names, dist=None, off=(), left_out=0.1, **lasers) -> tuple[dict, dict]:
    """A step report: every laser a clean fit on views at ``dist`` mm; ``lasers``: name -> (distances, changes)."""
    rep = {"names": list(names), "lasers": {}, "residuals": {}, "region_used": dict.fromkeys(names, "margin")}
    for n in names:
        d, change = lasers.get(n, (dist or RANGE, {}))
        po = [{"index": k, "n_points": 90, "n_inliers": 90, "rms_mm": 0.03, "distance_mm": float(z)} for k, z in enumerate(d)]
        e = _entry(n_observations=len(d), n_points=90 * len(d), n_inliers=90 * len(d), per_observation=po,
                   depth_error_mm=0.2, views_off=[], views_off_share=0.0, second_sheet=None,
                   left_out_mm={"median": left_out, "worst": 2 * left_out, "worst_index": 0, "views": len(d)})
        e.update(change)
        rep["lasers"][n] = e
        rep["residuals"][n] = {"median_abs_mm": 0.03, "p95_abs_mm": 0.08, "rms_mm": e.get("rms_all", 0.04), "ok": True,
                               "verdict": "good"}
    n_views = max(len(e["per_observation"]) for e in rep["lasers"].values())
    rep.update(frames=n_views, frames_with_board=n_views, per_frame=[{"index": k, "board": True} for k in range(n_views)])
    lp.fit_checks(rep)
    return dict.fromkeys(names, object()), rep


def _result(*a, **k) -> dict:
    planes, rep = _report(*a, **k)
    return cr.build_result("lasers", planes, rep)


@pytest.mark.parametrize("names", [TWO, FOUR])
def test_a_sound_calibration_stays_green(names):
    r = _result(names)
    assert r["grade"] == "excellent" and r["ok"] and not r["advice"], r
    assert all(m["ok"] is not False for m in r["metrics"]), r["metrics"]
    row = next(m for m in r["metrics"] if m["label"] == "Vertical laser: distances")
    assert row["value"] == "1 near, 5 between, 1 far (want one near and one far)" and row["ok"] is True
    # a few centimetres short of the page's own 200 and 420 mm is still near and far
    assert _result(names, [226, 260, 300, 330, 350, 374])["grade"] == "excellent"


@pytest.mark.parametrize("names", [TWO, FOUR])
def test_no_view_near_or_far_is_not_enough_yet_not_an_error(names):
    r = _result(names, MIDDLE)
    assert r["grade"] == "usable" and not r["ok"] and r["can_save"], r
    assert r["headline"] == "Not enough views yet"
    every = "Both" if names == TWO else "All 4"
    who, none = ("both lasers", "neither laser") if names == TWO else ("all 4 lasers", "none of the 4 lasers")
    assert r["verdict"].startswith(f"{every} laser lines fit well so far (")
    assert r["verdict"].endswith(f"), but {none} has a near view or a far view yet."), r["verdict"]
    texts = [a["text"] for a in r["advice"]]
    assert texts == [f"Add a near view: hold the board about 200 mm (8 in) from the scanner, with the lines of {who} on "
                     "the white margin.",
                     f"Add a far view: hold the board about 420 mm (16 in) from the scanner, with the lines of {who} on "
                     "the white margin."], texts
    assert all(a["action"] == "add_views" for a in r["advice"])
    _clean(r["verdict"], *texts)


def test_only_the_laser_that_lacks_an_end_is_named():
    r = _result(FOUR, horizontal_2=([255, 265, 300, 310, 330, 410], {}))
    assert r["grade"] == "usable" and r["verdict"].endswith("), but the second horizontal laser has no near view yet."), \
        r["verdict"]
    assert [a["text"] for a in r["advice"]] == [
        "Add a near view: hold the board about 200 mm (8 in) from the scanner, with the second horizontal laser's line "
        "on the white margin."]
    bad = [m["label"] for m in r["metrics"] if m["label"].endswith("distances") and not m["ok"]]
    assert bad == ["Second horizontal laser: distances"]


def test_a_view_that_did_not_fit_does_not_cover_its_distance():
    planes, rep = _report(TWO)
    rep["lasers"]["horizontal"]["per_observation"][0]["n_inliers"] = 4  # the near view, off the sheet
    r = cr.build_result("lasers", planes, rep)
    assert r["grade"] == "usable" and "the horizontal laser has no near view yet" in r["verdict"], r["verdict"]


def test_three_views_cannot_be_checked_so_they_are_not_enough():
    """With under four views nothing can be left out: the fit always looks good."""
    r = _result(TWO, vertical=([205, 300, 410], {"depth_error_mm": None, "left_out_mm": None}))
    assert r["grade"] == "usable" and r["headline"] == "Not enough views yet", r
    texts = [a["text"] for a in r["advice"]]
    assert ("The vertical laser has only 3 views that fit: from 4 on the step can tell whether they agree. Add views with "
            "its line on the white margin.") in texts, texts
    _clean(r["verdict"], *texts)


def test_a_report_without_the_distances_says_nothing_about_them():
    planes, rep = _report(TWO, MIDDLE)
    for e in rep["lasers"].values():
        for o in e["per_observation"]:
            del o["distance_mm"]
    r = cr.build_result("lasers", planes, rep)
    assert r["grade"] == "excellent" and not any(m["label"].endswith("distances") for m in r["metrics"])


def test_a_large_miss_of_a_left_out_view_is_said_and_never_green():
    r = _result(TWO, horizontal=(RANGE, {"left_out_mm": {"median": 1.3, "worst": 4.0, "worst_index": 2, "views": 7}}))
    assert r["grade"] == "usable" and not r["ok"]
    words = [a["text"] for a in r["advice"] if a["text"].startswith("Check recommended")]
    assert words == ["Check recommended for the horizontal laser: a view left out of the fit is typically missed by 1.30 mm "
                     "in depth. Views near (about 200 mm, 8 in) and far (about 420 mm, 16 in), two at each end at "
                     "different tilts, help most: do this step again with them."], words
    row = next(m for m in r["metrics"] if m["label"] == "Horizontal laser: left-out view")
    assert row["value"] == "missed by 1.30 mm in depth, at worst 4.00 mm (want under 0.8 mm)" and row["ok"] is False
    _clean(*words, r["verdict"])


def test_the_points_row_is_not_green_when_a_quarter_of_them_do_not_fit():
    r = _result(TWO, horizontal=(RANGE, {"inlier_fraction": 0.75}))
    row = next(m for m in r["metrics"] if m["label"] == "Horizontal laser: points")
    assert row["ok"] is False and "25 % did not fit" in row["value"], row


#: the stored report of 2026-12-17 23:46 (what the grade reads): per view (points, points on the sheet)
NIGHT = {
    "vertical": (0.115, 0.8531, None, "both", 0.5514, 0.1010, [(14, 50, 50), (18, 44, 23), (50, 49, 49)]),
    "vertical_2": (0.215, 1.0, None, "both", 0.24, 0.2070, [(12, 86, 86), (16, 110, 110), (48, 95, 95)]),
    "horizontal": (0.2246, 0.9728, 0.87, "margin", 0.24, 0.1940, [
        (3, 93, 89), (7, 82, 82), (11, 84, 84), (23, 89, 89), (27, 91, 91), (31, 91, 91), (35, 214, 214), (39, 340, 340),
        (43, 89, 89), (47, 240, 203), (51, 723, 706)]),
    "horizontal_2": (0.1861, 0.7487, 1.31, "margin", 1.7178, 0.1544, [
        (1, 94, 0), (5, 82, 4), (9, 86, 0), (13, 16, 0), (17, 82, 58), (21, 179, 179), (25, 93, 93), (29, 89, 89),
        (33, 100, 100), (37, 99, 99), (41, 82, 81), (45, 93, 93), (49, 95, 95)])}


def _night(planes=None) -> dict:
    """As the step wrote it that night: no views_off, no left-out miss, no distances; the residuals say "good"."""
    rep = {"names": list(FOUR), "lasers": {}, "residuals": {}, "region_used": {}, "frames": 52, "frames_with_board": 52,
           "per_frame": [{"index": 100000 + k, "board": True, "view": k // 4} for k in range(52)]}
    for n, (rms, frac, depth, region, rms_all, med, po) in NIGHT.items():
        k = sum(b for _, _, b in po)
        rep["lasers"][n] = {
            "ok": True, "n_observations": len(po), "n_points": sum(a for _, a, _ in po), "n_inliers": k, "rms_mm": rms,
            "inlier_fraction": frac, "depth_error_mm": depth, "view_planes": None,
            "views_rejected": [i for i, a, b in po if a >= 30 and b < 0.5 * a],
            "sheet": {"line": n.split("_")[0], "measured_from": "left", "lever_mm": 71.0, "measures": "ok"},
            "check": {"recommended": True, "why": ["inliers"]},
            "per_observation": [{"index": i, "n_points": a, "n_inliers": b, "rms_mm": 0.1} for i, a, b in po]}
        if planes:
            rep["lasers"][n].update(normal=[float(x) for x in planes[n].normal], d=float(planes[n].d))
        rep["residuals"][n] = {"median_abs_mm": med, "p95_abs_mm": 0.4, "rms_mm": rms_all, "ok": True, "verdict": "good"}
        rep["region_used"][n] = region
    rep["studio"] = {"kind": "lasers", "grade": "usable"}
    return rep


def test_the_night_of_12_17_is_poor_when_its_stored_report_is_judged_again():
    rep = _night()
    before = copy.deepcopy(rep)
    r = cr.judge_again(dict.fromkeys(FOUR, object()), rep)
    assert rep == before  # the stored report is only read
    assert r["grade"] == "poor" and not r["ok"], (r["grade"], r["verdict"])
    assert "The second horizontal laser's views do not agree on where its sheet is" in r["verdict"], r["verdict"]
    assert any("in views 1, 2, 3 and 4 most of its points lie off" in a["text"] for a in r["advice"]), r["advice"]
    # a report too old to judge (no points per view) is left as it was graded
    for e in rep["lasers"].values():
        del e["per_observation"]
    assert cr.judge_again(dict.fromkeys(FOUR, object()), rep) is None


# --------------------------------------------------------------------------- while the views are taken
def _view(z, pts, tilt="left", region=(1, 1)):
    face = {"left": (-0.5, 0.0, -0.87), "up": (0.0, -0.5, -0.87)}[tilt]
    w, h = SIZE
    return SimpleNamespace(distance_mm=float(z), tilt_deg=30.0, face=np.array(face), line_points=dict(pts), lines=None,
                           center_uv=np.array([(region[0] + 0.5) * w / 3, (region[1] + 0.5) * h / 3]))


def _det(z, pts, names):
    return SimpleNamespace(distance_mm=float(z), names=names, T_cb=None, line_points=dict(pts), margin={})


@pytest.mark.parametrize("names", [TWO, FOUR])
def test_with_enough_views_the_page_still_says_which_end_is_missing(names):
    pts = dict.fromkeys(names, 40)
    views = [_view(300, pts, region=(k % 3, k // 3 % 3)) for k in range(10)]
    h = guide.next_hint("lasers", _det(300, pts, names), views, SIZE, (5, 10))["text"]
    every = "every laser line"
    assert h == (f"Enough views: press Finish & calibrate, or first add a view near (about 200 mm, 8 in) with {every} and "
                 f"a view far (about 420 mm, 16 in) with {every}: there is none yet"), h
    _clean(h)
    # one laser alone lacks the near view: it is named
    near = dict(pts, horizontal=0)
    views = [*views[:8], _view(200, near), _view(410, pts)]
    h = guide.next_hint("lasers", _det(300, pts, names), views, SIZE, (5, 10))["text"]
    assert h == ("Enough views: press Finish & calibrate, or first add a view near (about 200 mm, 8 in) with the "
                 "horizontal laser line: there is none yet"), h
    # both ends seen by every laser: as before
    views = [*views[:8], _view(200, pts), _view(410, pts)]
    assert guide.next_hint("lasers", _det(300, pts, names), views, SIZE, (5, 10))["text"] == \
        "Enough views: press Finish & calibrate"


def test_a_view_at_a_missing_end_is_still_taken_by_itself_when_there_are_enough():
    pts = dict.fromkeys(TWO, 40)
    views = [_view(300, pts, region=(k % 3, k // 3 % 3)) for k in range(10)]
    assert guide.fills_missing_end(_det(205, pts, TWO), views, TWO)
    assert guide.fills_missing_end(_det(400, pts, TWO), views, TWO)
    assert not guide.fills_missing_end(_det(300, pts, TWO), views, TWO)
    assert not guide.fills_missing_end(_det(205, dict.fromkeys(TWO, 3), TWO), views, TWO)  # no line on the margin
    views.append(_view(205, pts))
    assert not guide.fills_missing_end(_det(205, pts, TWO), views, TWO)  # one each is enough: it ends


# --------------------------------------------------------------------------- a calibration saved before this
@pytest.fixture
def saved(tmp_path):
    """A four-laser calibration saved as the owner's was (no grade kept), with its recording's report beside it."""
    pytest.importorskip("fastapi")
    from ohs.sim.nominal import nominal_calibration
    from test_server_calib_health import _app

    app = _app(tmp_path)
    st = app.state.studio
    c = nominal_calibration((640, 400), realistic=True, lasers=4)
    import dataclasses

    c = dataclasses.replace(c, id="cal-1", created="2026-12-18T04:49:40+00:00")
    path = tmp_path / "device" / "calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    c.save(path)
    rec = tmp_path / "scans" / "calibration" / "lasers-20261217-234600"
    rec.mkdir(parents=True)
    type(c)(c.stereo).save(rec / "calibration.json")
    (rec / "meta.json").write_text(json.dumps({"created": "2026-12-18T04:46:00+00:00", "lasers": list(FOUR)}), encoding="utf-8")
    (rec / "calib_report_lasers.json").write_text(json.dumps(_night(c.lasers)), encoding="utf-8")
    st.cfg.lasers.lines = list(FOUR)
    st.setup.store.set_part("device", "lasers", {"when": "2026-12-18T04:48:10+00:00", "session": "cal-x",
                                                 "summary": "All 4 laser lines (vertical 0.10 mm)"})
    yield SimpleNamespace(st=st, path=path, rec=rec, cal=c, root=tmp_path)


def _bytes(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_an_old_calibration_is_judged_again_for_display_only(saved):
    before = _bytes(saved.root)
    s = saved.st.setup.state("device")
    row = next(x for x in s["steps"] if x["id"] == "lasers")
    assert row["state"] == "warn", row
    assert row["summary"].startswith("Judged again with today's stricter check: poor. The second horizontal laser's views do "
                                     "not agree on where its sheet is"), row["summary"]
    assert row["summary"].endswith("Do the Lasers step again."), row["summary"]
    part = s["calibration"]["parts"]["lasers"]
    assert part["grade"] == "poor" and part["judged"] == "again" and part["summary"].startswith("All 4 laser lines")
    h = s["calibration_health"]
    assert h["state"] == "check" and h["part"] == "lasers" and h["action"]["step"] == "lasers", h
    assert h["reason"] == ("The laser calibration was saved before the check became stricter, and today's check finds it "
                           "poor. You can still scan with it, but its laser points may be off. Doing the Lasers step again "
                           "clears this."), h["reason"]
    _clean(row["summary"], h["reason"])
    assert _bytes(saved.root) == before  # nothing written: not the calibration, not the recording, not the record
    assert "grade" not in saved.st.setup.store.target("device")["parts"]["lasers"]


def test_a_calibration_whose_recording_is_gone_reads_as_before(saved):
    (saved.rec / "calib_report_lasers.json").unlink()
    s = saved.st.setup.state("device")
    row = next(x for x in s["steps"] if x["id"] == "lasers")
    assert row["state"] == "done" and row["summary"].startswith("All 4 laser lines (vertical 0.10 mm)")
    assert "grade" not in s["calibration"]["parts"]["lasers"] and s["calibration_health"]["state"] == "valid"


def test_the_grade_kept_when_new_cameras_carry_the_lasers_over_is_todays(saved):
    """``part_grade`` is what Save keeps with laser planes moved over to new cameras."""
    grade, verdict = saved.st.setup.part_grade("device", "lasers")
    assert grade == "poor" and "do not agree" in verdict
