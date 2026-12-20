"""lstep (2026-12-20): the Lasers step must not call a laser good or usable when its views disagree about its sheet.

On 12-17 23:46 the Horizontal 2 line lay on one sheet in views 1-4 and, in views 5-13, on a sheet turned about 3
degrees about the laser's pointing direction. The fit kept the larger group, and the step graded the result "usable".
Now a laser with at least two of its views mostly off the fitted sheet, making up a fifth or more of them
(``views_disagree``), makes the step poor. The advice names the laser and the views. It says "turned" and by how much
only when three or more off views all lie on one other sheet. One stray view still only gets the old check and the
"Drop the view" advice.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from ohs import geometry as G
from ohs.calib import laser_planes as lp
from ohs.calib.board import CharucoSpec, board_outline_uv
from ohs.server.calib_results import build_result
from test_calib_laser_planes_naming import K, _pixels, _sheet
from test_server_error_words import problems, program_words, retired_names

VIEWS = [(250, 15, -15), (300, -15, 10), (350, 20, 20), (400, -20, -10), (450, 10, 15), (280, 0, -25), (330, 12, -8)]
X0, SLOPE = 30.0, -0.08  # the vertical sheet: where it meets the camera x axis, its slope in z
TURNED = "did not stay on one sheet"
GENERAL = "views do not agree on where its sheet is"


def _turned(deg: float) -> tuple[np.ndarray, float]:
    """The sheet turned by ``deg`` about the laser's pointing direction (the camera z axis through the point where
    the sheet meets the x axis)."""
    n, d = _sheet(X0, SLOPE)
    R = G.so3_exp([0.0, 0.0, np.radians(deg)])
    p0 = np.array([X0, 0.0, 0.0])
    n2 = R @ n
    return n2, -float(n2 @ p0)


def _obs(turn: dict[int, float] | None = None, noise: dict[int, float] | None = None, views=VIEWS, seed: int = 0):
    """Views of one vertical sheet; ``turn``: view index -> the turn (deg) of the sheet that view's line lies on;
    ``noise``: view index -> pixel scatter of that view's line (default 0.1 px)."""
    rng = np.random.default_rng(seed)
    spec = CharucoSpec()
    W, H = spec.size_mm
    out = []
    for k, (z, rx, ry) in enumerate(views):
        R = G.so3_exp([np.radians(rx), 0, 0]) @ G.so3_exp([0, np.radians(ry), 0])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array([10.0, 0.0, float(z)]) - R @ np.array([W / 2, H / 2, 0.0])
        n, d = _turned((turn or {}).get(k, 0.0))
        uv = _pixels(T, n, d, spec)
        uv = uv + rng.normal(0.0, (noise or {}).get(k, 0.1), uv.shape)
        out.append(lp.LaserBoardObservation(T, board_outline_uv(T, spec, K, 5.0), {"vertical": uv}, 40, 0.2, "board",
                                            None, 5.0))
    return out


def _fit(turn=None, noise=None, views=VIEWS):
    obs = _obs(turn, noise, views)
    planes, rep = lp.fit_laser_planes(obs, K, names=("vertical",))
    rep["names"] = ["vertical"]
    # as lasers_from_recording adds them: where the points came from (the margin: no "pattern" advice) and the
    # residuals the grade reads
    rep["region_used"] = {"vertical": "margin"}
    rep["residuals"] = {n: {k: v for k, v in e.items() if k != "per_observation"}
                        for n, e in lp.check_laser_planes(planes, obs, K)["lasers"].items()}
    return planes, rep


def _result(turn=None, noise=None, views=VIEWS, per_frame="view"):
    planes, rep = _fit(turn, noise, views)
    ids = list(range(len(views)))
    if per_frame == "view":  # one laser at a time: each frame says its view
        rep["per_frame"] = [{"index": 100 + k, "board": True, "view": k} for k in ids]
    elif per_frame == "index":  # all lasers on: the frame is the view itself, keyed by its index
        ids = [10 + k for k in ids]
        rep["per_frame"] = [{"index": i, "board": True} for i in ids]
    return planes, rep, build_result("lasers", planes, rep, view_ids=ids)


def _words(r: dict) -> list[str]:
    return [a["text"] for a in r["advice"] if TURNED in a["text"] or GENERAL in a["text"]]


def _clean(*texts: str) -> None:
    src = "\n".join(f"X{i}_HINT = {t!r}" for i, t in enumerate(texts))
    assert not (problems(src) + retired_names(src) + program_words(src))


def test_views_on_a_turned_sheet_make_the_step_poor_and_say_which_views_and_how_far():
    planes, rep, r = _result({0: 3.0, 1: 3.0, 2: 3.0})
    assert r["grade"] == "poor", (r["grade"], r["headline"], r["verdict"])  # the reference engine said "usable"
    assert not r["ok"]
    e = rep["lasers"]["vertical"]
    assert e["ok"] and "vertical" in planes  # the plane is still fitted (and stored if the owner saves anyway)
    assert sorted(e["views_off"]) == [0, 1, 2], e["views_off"]
    assert abs(e["views_off_share"] - 3 / 7) < 1e-3
    s = e["second_sheet"]
    assert s["views"] == 3 and s["of"] == 3 and abs(s["turn_deg"] - 3.0) < 0.3, s
    assert "views_disagree" in e["check"]["why"], e["check"]
    w = _words(r)
    assert len(w) == 1, r["advice"]
    assert w[0] == ("The vertical laser's line did not stay on one sheet between views: in views 1, 2 and 3 it lies on "
                    "a sheet turned 3.0° against the one the other 4 views share. These views cannot tell which sheet "
                    "is right, so the vertical laser is not calibrated well. Do the Lasers step again."), w[0]
    assert r["verdict"] == ("The vertical laser's line did not stay on one sheet between views, so it is not calibrated "
                            "well. The advice below says which views."), r["verdict"]
    assert not any("pinch screw" in a["text"] or "Drop the" in a["text"] for a in r["advice"])  # no cause, no drop
    _clean(w[0], r["verdict"])


@pytest.mark.parametrize("case", ["two views on a turned sheet", "two noisy views"])
def test_two_off_views_get_the_plain_words_without_a_turn(case):
    """Two lines cannot fix a sheet, and noisy views (the pattern's zig-zag) are not a turned sheet: the words say only
    that the views do not agree."""
    kw = {"turn": {0: 3.0, 1: 3.0}} if case.startswith("two views") else {"noise": {3: 2.0, 4: 2.0}}
    _, rep, r = _result(**kw)
    assert r["grade"] == "poor", (r["grade"], r["verdict"])
    e = rep["lasers"]["vertical"]
    assert len(e["views_off"]) == 2 and e["second_sheet"] is None
    w = _words(r)
    assert len(w) == 1 and TURNED not in w[0] and "turned" not in w[0], w
    views = "1 and 2" if case.startswith("two views") else "4 and 5"
    assert w[0] == (f"The vertical laser's views do not agree on where its sheet is: in views {views} most of its points "
                    "lie off the sheet the other 5 views share. These views cannot tell which is right, so the vertical "
                    "laser is not calibrated well. Do the Lasers step again."), w[0]
    assert r["verdict"] == ("The vertical laser's views do not agree on where its sheet is, so it is not calibrated well. "
                            "The advice below says which views."), r["verdict"]
    _clean(w[0], r["verdict"])


def test_a_second_sheet_turned_less_than_half_a_degree_or_not_holding_all_is_not_called_turned():
    from ohs.server.calib_results import _disagree_words

    e = {"views_off": [0, 1, 2], "per_observation": [{}] * 7,
         "second_sheet": {"views": 3, "of": 3, "turn_deg": 0.4, "rms_mm": 0.1}}
    w = _disagree_words("vertical", e, {})
    assert GENERAL in w and "turned" not in w, w
    e["second_sheet"] = {"views": 2, "of": 3, "turn_deg": 3.0, "rms_mm": 0.1}
    assert "turned" not in _disagree_words("vertical", e, {})


def test_without_the_frames_the_views_are_numbered_as_the_fit_took_them():
    _, _, r = _result({4: 3.0, 5: 3.0}, per_frame=None)
    assert r["grade"] == "poor"
    assert "in views 5 and 6 most of its points" in _words(r)[0], _words(r)


def test_with_all_lasers_on_the_views_are_the_frames_the_strip_shows():
    """No ``view`` in the frames (all lasers on): the frame is the view, keyed by its index as the per-view rows are."""
    _, _, r = _result({0: 3.0, 1: 3.0}, per_frame="index")
    assert r["grade"] == "poor"
    assert "in views 11 and 12 most of its points" in _words(r)[0], _words(r)
    assert {v["index"] for v in r["per_view"] if v["bad"]} == {10, 11}


@pytest.mark.parametrize("n_views", [4, 5, 7])
def test_one_stray_view_is_never_enough(n_views):
    """As 12-15 Horizontal 2: one view lay 21 degrees off. It is dropped and named (check recommended) and the "Drop
    the view" advice is offered, with 4 or 5 views too (where one view is a quarter or a fifth of them)."""
    planes, rep, r = _result({3: 21.0}, views=VIEWS[:n_views])
    assert r["grade"] != "poor", (r["grade"], r["verdict"])
    e = rep["lasers"]["vertical"]
    assert e["views_off"] == [3] and e["second_sheet"] is None
    assert "views_disagree" not in e["check"]["why"] and "views_rejected" in e["check"]["why"], e["check"]
    assert not _words(r)
    assert any(a["action"] == "remove_bad_views" and a["text"] == "Drop the 1 view that did not fit and calibrate again."
               for a in r["advice"]), r["advice"]


def test_all_views_agreeing_change_nothing():
    planes, rep, r = _result()
    e = rep["lasers"]["vertical"]
    assert e["views_off"] == [] and e["views_off_share"] == 0.0 and e["second_sheet"] is None
    assert e["check"] == {"recommended": False, "why": []}
    assert r["grade"] != "poor" and not _words(r)
    n, d = _sheet(X0, SLOPE)
    assert np.degrees(np.arccos(min(1.0, abs(float(np.dot(e["normal"], n)))))) < 0.05


def test_few_views_two_off_of_five_is_poor():
    _, rep, r = _result({0: 3.0, 1: 3.0}, views=VIEWS[:5])
    e = rep["lasers"]["vertical"]
    assert len(e["views_off"]) == 2 and r["grade"] == "poor" and _words(r), (e["views_off"], r["grade"])


def _two_lasers(second: str):
    """The vertical laser with views on two sheets, and a second laser beside it: ``second`` "disagree" (the same
    fit again), "cannot" (a sheet that cannot measure depth) or "missing" (not calibrated)."""
    planes, rep = _fit({0: 3.0, 1: 3.0, 2: 3.0})
    rep["names"] = ["vertical", "vertical_2"]
    if second == "missing":
        rep["lasers"]["vertical_2"] = {"ok": False, "reason": "the vertical_2 line was found on the board in only 1 "
                                       "observation(s); need >= 3 with different board poses"}
        return planes, rep
    if second == "cannot":
        e2 = _fit()[1]["lasers"]["vertical"]
        e2["sheet"] = {"line": "vertical", "measured_from": "left", "lever_mm": 6.9, "depth_per_px_mm": 11.3,
                       "measures": "cannot"}
    else:
        e2 = copy.deepcopy(rep["lasers"]["vertical"])
    planes = {**planes, "vertical_2": planes["vertical"]}
    rep["lasers"]["vertical_2"] = e2
    rep["region_used"]["vertical_2"] = "margin"
    rep["residuals"]["vertical_2"] = rep["residuals"]["vertical"]
    return planes, rep


def test_two_lasers_disagreeing_are_named_together():
    planes, rep = _two_lasers("disagree")
    r = build_result("lasers", planes, rep)
    assert r["grade"] == "poor"
    assert r["verdict"] == ("The vertical and the second vertical lasers' lines did not stay on one sheet between "
                            "views, so they are not calibrated well. The advice below says which views."), r["verdict"]
    assert len(_words(r)) == 2
    _clean(r["verdict"], *_words(r))


def test_a_sheet_that_cannot_measure_and_views_that_disagree_are_both_said():
    planes, rep = _two_lasers("cannot")
    r = build_result("lasers", planes, rep)
    assert r["grade"] == "poor"
    assert r["verdict"].startswith("The second vertical laser cannot measure depth as it is set up"), r["verdict"]
    assert r["verdict"].endswith("The vertical laser's line did not stay on one sheet between views, so it is not "
                                 "calibrated well. The advice below says which views."), r["verdict"]
    assert len(_words(r)) == 1
    _clean(r["verdict"])


def test_a_missing_laser_and_views_that_disagree_are_both_said():
    planes, rep = _two_lasers("missing")
    r = build_result("lasers", planes, rep)
    assert r["grade"] == "poor"
    assert r["verdict"] == ("Only the vertical laser could be calibrated; the second vertical line was not found often "
                            "enough. The vertical laser's line did not stay on one sheet between views, so it is not "
                            "calibrated well. The advice below says which views."), r["verdict"]
    assert len(_words(r)) == 1 and any(a["action"] == "add_views" for a in r["advice"])
    _clean(r["verdict"])


def test_the_limit_is_a_fifth_of_the_views_and_at_least_two():
    assert lp.CHECK_VIEWS_OFF_SHARE == 0.20 and lp.CHECK_VIEWS_OFF_MIN == 2

    def rep(off, share):
        return {"lasers": {"vertical": {"ok": True, "rms_mm": 0.05, "inlier_fraction": 1.0, "views_rejected": [],
                                        "views_off": off, "views_off_share": share}}}

    assert lp.fit_checks(rep([0, 1], 0.19)) == []
    assert lp.fit_checks(rep([0], 0.25)) == []  # one stray view of four
    r = rep([0, 1], 0.2)
    assert lp.fit_checks(r) == ["vertical"] and "views_disagree" in r["lasers"]["vertical"]["check"]["why"]
