"""Make mesh checks each laser sheet against the scan's own stereo depth beside its line and replaces a sheet that is
clearly wrong (ohs.calib.sheetfit, ``SelfCalParams.sheet_check``): on simulated scans, whose true sheets are known."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("open3d")

from recordings import scan_recording  # noqa: E402

from ohs.app.pipeline import PipelineParams  # noqa: E402
from ohs.app.process import ProcessParams, process_recording  # noqa: E402
from ohs.calib import health, selfcal  # noqa: E402
from ohs.calib.selfcal import SelfCalParams, mended_words, scan_calibration  # noqa: E402
from ohs.geometry import so3_exp  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.types import LaserPlane  # noqa: E402

PIPE = PipelineParams(mode="markerless", scale=0.5)
PARAMS = ProcessParams(pipeline=PIPE, stop=6, self_calibrate=True)


def turned(calib, name, deg):
    """``calib`` with the sheet ``name`` turned by ``deg`` about the laser's pointing direction (the direction in the
    sheet along the cameras' view), through the sheet's point at 280 mm in front of the cameras."""
    pl = calib.lasers[name]
    n = np.asarray(pl.normal, dtype=np.float64)
    s = float(np.linalg.norm(n))
    n, d = n / s, float(pl.d) / s
    a = np.array([0.0, 0.0, 1.0]) - n[2] * n
    a /= np.linalg.norm(a)
    at = np.array([0.0, 0.0, 280.0])
    on = at - (float(n @ at) + d) * n
    n2 = so3_exp(np.radians(deg) * a) @ n
    return replace(calib, lasers={**calib.lasers, name: LaserPlane(name, n2, -float(n2 @ on))})


def off_true_sheet(points, plane):
    """Distance (mm) of laser points (frame C) from the simulator's true sheet: where its line really is."""
    n = np.asarray(plane.normal, dtype=np.float64)
    return np.abs(points @ n + float(plane.d)) / float(np.linalg.norm(n))


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("sheets") / "rec", n_frames=24, fps=3.0, seed=3, lasers=4,
                          depth_every=0)


@pytest.fixture(scope="module")
def true(rec):
    return RecordingReader(rec).calibration()


def make_mesh(rec, out, calib, params=PARAMS):
    """Make mesh's tracked pass with ``calib``: ``(report, {laser: its points of every frame, frame C})``."""
    got: dict[str, list[np.ndarray]] = {}

    def progress(k, n, res):
        for name, P in (res.laser_points or {}).items():
            got.setdefault(name, []).append(np.asarray(P, dtype=np.float64).reshape(-1, 3))

    rep = process_recording(rec, out, calib=calib, params=params, progress=progress)
    return rep, {k: np.vstack(v) for k, v in got.items()}


@pytest.mark.parametrize("name", ["horizontal_2", "vertical"])
def test_a_turned_sheet_is_replaced_and_its_points_come_back(rec, true, tmp_path, name):
    """The guard: one sheet turned by 4 degrees about the laser's pointing direction (a level and an upright one)."""
    stored = replace(turned(true, name, 4.0), id="stored-one")
    rep, pts = make_mesh(rec, tmp_path / "track", stored)
    off = off_true_sheet(pts[name], true.lasers[name])
    assert float(np.median(off)) < 0.15 and float(np.percentile(off, 90)) < 0.5, np.percentile(off, [50, 90])
    block = rep["self_calibration"]
    assert block["used"] is True and block["stored_id"] == "stored-one", block.get("reason")
    sheets = block["sheet_check"]
    assert sheets["replaced"] == [name], sheets
    s = sheets["sheets"][name]
    g = s["gap_mm"]  # point to sheet on the frames the fit did not see: the old sheet, the depth off, the fit
    assert 3.5 < s["turn_deg"] < 4.5 and g["C"] < 0.3 * g["A"] and g["C"] < 0.3 * g["B"], s
    # every later stage reads the same sheets
    cal = scan_calibration(rep, rec)
    assert cal.id == block["calibration"]["id"] != "stored-one"
    n = np.asarray(cal.lasers[name].normal)
    assert np.degrees(np.arccos(min(1.0, abs(float(n @ true.lasers[name].normal))))) < 0.2
    for other in true.lasers:
        if other != name:
            assert not sheets["sheets"][other]["replaced"]
    assert json.loads((tmp_path / "track" / "report.json").read_text(encoding="utf-8"))["self_calibration"] == block
    words = mended_words(rep)
    assert words is not None and "laser" in words and "Lasers step in Setup" in words, words


def test_without_the_check_the_turned_sheets_points_are_off(rec, true, tmp_path):
    """What the guard catches: the scan as made before (the check off)."""
    stored = turned(true, "horizontal_2", 4.0)
    rep, pts = make_mesh(rec, tmp_path / "off", stored, replace(PARAMS, sheet_check=False))
    off = off_true_sheet(pts["horizontal_2"], true.lasers["horizontal_2"])
    # the depth check drops the points far off (the sides of the picture); those near the middle, where the turned
    # and the true sheet cross, stay: seen 0.35 mm median, 0.68 mm p90 (the guard asks for under 0.15 and 0.5)
    assert float(np.median(off)) > 0.25 and float(np.percentile(off, 90)) > 0.5
    assert "sheet_check" not in rep["self_calibration"]


def test_a_right_calibration_is_left_exactly_as_it_was(rec, true, tmp_path):
    rep_on, on = make_mesh(rec, tmp_path / "on", true)
    rep_off, off = make_mesh(rec, tmp_path / "off", true, replace(PARAMS, sheet_check=False))
    sheets = rep_on["self_calibration"]["sheet_check"]
    assert sheets["replaced"] == [] and all(not s["replaced"] for s in sheets["sheets"].values()), sheets
    assert all("floor" in s["why"] for s in sheets["sheets"].values()), sheets
    assert rep_on["self_calibration"]["used"] is False and scan_calibration(rep_on, rec).id == true.id
    assert sorted(on) == sorted(off) and all(np.array_equal(on[k], off[k]) for k in on)
    a, b = (tmp_path / "on" / "mesh.ply").read_bytes(), (tmp_path / "off" / "mesh.ply").read_bytes()
    assert a == b
    assert mended_words(rep_on) is None
    blk = dict(rep_on["self_calibration"])
    blk.pop("sheet_check")
    blk.pop("seconds")
    ref = dict(rep_off["self_calibration"])
    ref.pop("seconds")
    assert blk == ref


def test_a_small_difference_is_kept(rec, true):
    """Below the floor the sheet stays exactly as it was: the lasers stay independent of the stereo depth."""
    cal = turned(true, "horizontal_2", 0.3)
    out, rep = selfcal_check(rec, cal)
    assert out is cal and rep["replaced"] == []
    s = rep["sheets"]["horizontal_2"]
    assert 0.2 < s["turn_deg"] < 0.4 and "floor" in s["why"]


def test_a_fit_on_too_little_data_is_refused(rec, true):
    cal = turned(true, "horizontal_2", 4.0)
    out, rep = selfcal_check(rec, cal, SelfCalParams(sheet_frames=6))
    assert out is cal and rep["replaced"] == []
    assert "not well founded" in rep["sheets"]["horizontal_2"]["why"]


def selfcal_check(rec, cal, p=None):
    from ohs.calib.sheetfit import check_sheets

    return check_sheets(RecordingReader(rec), cal, PIPE, p)


def test_a_failing_check_costs_the_scan_nothing(rec, true, tmp_path, monkeypatch):
    from ohs.calib import sheetfit

    def broken(*a, **k):
        raise RuntimeError("no such picture")

    monkeypatch.setattr(sheetfit, "check_sheets", broken)
    stored = replace(turned(true, "vertical", 4.0), id="stored-one")
    rep = process_recording(rec, tmp_path / "broken", calib=stored, params=replace(PARAMS, stop=2))
    block = rep["self_calibration"]
    assert block["sheet_check"]["replaced"] == [] and "no such picture" in block["sheet_check"]["why"]
    assert block["used"] is False and scan_calibration(rep, rec).id == true.id  # the recording's file: as stored


def test_the_switch_reaches_the_engine(rec, monkeypatch, tmp_path):
    """``[process] sheet_check`` (on by default) is what Make mesh's tracked pass asks for."""
    from ohs.app import process as process_mod
    from ohs.app.config import Config
    from ohs.server.processing import ProcessManager

    asked = []

    def engine(r, out, params=None, progress=None, poses=None, prepare=None):
        asked.append(params)
        raise RuntimeError("seen")

    monkeypatch.setattr(process_mod, "process_recording", engine)
    cfg = Config()
    assert cfg.process.sheet_check is True and SelfCalParams().sheet_check is True
    man = SimpleNamespace(
        st=SimpleNamespace(cfg=cfg), _depth_caches={}, _tracked_report=ProcessManager._tracked_report,
        _scan_params=lambda sp: (rec, "markerless", 1280), _preset_acting=lambda sp: {},
        _stage_params=lambda mode, quality, voxel, width, thin_walls=None: ProcessParams(),
        sweep_brick_files=lambda: None)  # Make mesh clears left-over brick files first: nothing to clear here
    man.st.projects = SimpleNamespace(root=tmp_path)  # where the mesh model's bricks may wait on disk
    ctx = SimpleNamespace(job=SimpleNamespace(id="j"), check=lambda: None, cancelled=False, set_frames=lambda f: None)
    sp = SimpleNamespace(dir=tmp_path / "process", result_dir=tmp_path / "result", recording_dir=rec, live=None)
    (sp.dir / "track").mkdir(parents=True)

    def fuse():
        with pytest.raises(RuntimeError, match="seen"):
            ProcessManager._fuse_into(man, ctx, sp, "fuse", lambda *a, **k: None, quality="standard", voxel_mm=None,
                                      poses=None)
        return asked[-1]

    assert fuse().sheet_check is True
    cfg.process.sheet_check = False
    assert fuse().sheet_check is False


def test_the_words_for_the_owner():
    rep = {"self_calibration": {"used": True, "lines_mended": False, "line_error_px": {"before": 0.4, "after": 0.3},
                                "sheet_check": {"replaced": ["horizontal_2"],
                                                "sheets": {"horizontal_2": {"turn_deg": 4.2, "shift_mm": -0.6}}}}}
    words = mended_words(rep)
    assert words == ("The Horizontal 2 laser was 4.2 degrees off; this scan was corrected from its own pictures. "
                     "Run the Lasers step in Setup again"), words
    rep["self_calibration"]["lines_mended"] = True
    assert mended_words(rep).startswith("The calibration was corrected from the laser lines: they were 0.4 pixels")
    assert mended_words(rep).endswith(". The Horizontal 2 laser was 4.2 degrees off; this scan was corrected from its "
                                      "own pictures. Run the Lasers step in Setup again")
    rep["self_calibration"]["sheet_check"] = {"replaced": ["horizontal", "horizontal_2"], "sheets": {
        "horizontal": {"turn_deg": 2.04, "shift_mm": 3.04}, "horizontal_2": {"turn_deg": 4.16, "shift_mm": -0.3}}}
    rep["self_calibration"]["lines_mended"] = False
    assert mended_words(rep) == ("The Horizontal laser was 2.0 degrees and 3.0 mm off and the Horizontal 2 laser 4.2 "
                                 "degrees off; this scan was corrected from its own pictures. Run the Lasers step in "
                                 "Setup again")
    assert selfcal.mended_words({"self_calibration": {"used": False}}) is None


# --------------------------------------------------------------------------- round 2: a biased stereo depth, the cap,
# a left-out sheet, the tied mending used, a cancel, health


def sideways(calib, px):
    """``calib`` with the cameras' angle off sideways by ``px`` (px at full size): every disparity off by about that,
    what the tied mending cannot find on real scans. The sheets stay right."""
    from test_calib_selfcal import PX, wrong

    return wrong(calib, turn=(0.0, -PX * px, 0.0))


@pytest.mark.parametrize("px", [3.0, 5.0, 8.0])
def test_a_biased_stereo_depth_replaces_no_right_sheet(rec, true, px):
    """The review's case: right sheets, the stereo depth off by one sideways angle. Before this round 5 px replaced
    two sheets and 8 px one by a sheet turned 37.8 degrees."""
    cal = sideways(true, px)
    out, rep = selfcal_check(rec, cal)
    assert out is cal and rep["replaced"] == [], rep["replaced"]
    for s in rep["sheets"].values():
        if s.get("offset_px") is not None and s.get("founded"):
            assert abs(s["offset_px"] - px / 2) < 0.3  # half size: the disparity error at the pass's scale 0.5
    if px == 5.0:
        assert rep["stereo_offset"]["same"] is True and "sideways" in rep["stereo_offset"]["finding"]
        assert any("cannot be told apart" in s["why"] for s in rep["sheets"].values())
    if px == 8.0:
        why = rep["sheets"]["vertical"]["why"]  # a fit 37.9 deg off: the cap, or the other laser's line it is
        assert "not checked" in why or "vertical_2 laser's sheet" in why, why


@pytest.mark.parametrize("name", ["horizontal_2", "vertical"])
def test_a_turned_sheet_is_replaced_also_when_the_stereo_depth_is_off(rec, true, name):
    cal = sideways(turned(true, name, 4.0), 3.0)
    out, rep = selfcal_check(rec, cal)
    assert rep["replaced"] == [name], {n: s["why"] for n, s in rep["sheets"].items()}
    g = rep["sheets"][name]["gap_mm"]
    assert g["C"] < 0.3 * g["B"] and g["C"] < 0.3 * g["A"]
    n = np.asarray(out.lasers[name].normal)
    # the fit follows the stereo depth it is fitted to: off by what 3 px sideways does to that sheet (0.43 deg for
    # the upright one, as in the case with every sheet right), not by the 4 degrees stored
    assert np.degrees(np.arccos(min(1.0, abs(float(n @ true.lasers[name].normal))))) < 0.6


def pitched(calib, name, deg):
    """``calib`` with the sheet ``name`` pitched by ``deg`` about the cameras' x axis, through its point 280 mm ahead."""
    pl = calib.lasers[name]
    n, d = np.asarray(pl.normal, dtype=np.float64), float(pl.d)
    at = np.array([0.0, 0.0, 280.0])
    on = at - (float(n @ at) + d) * n
    n2 = so3_exp(np.radians(deg) * np.array([1.0, 0.0, 0.0])) @ n
    return replace(calib, lasers={**calib.lasers, name: LaserPlane(name, n2, -float(n2 @ on))})


def test_a_left_out_sheet_measures_again_when_replaced(rec, true, tmp_path):
    """A sheet stored 9 degrees off passes 13 mm from the cameras, so a scan leaves its line out; the check finds the
    sheet the line is on, and the scan measures it again."""
    from ohs.vision.laser import LaserParams, measuring_planes

    stored = replace(pitched(true, "horizontal_2", -9.0), id="stored-one")
    assert "horizontal_2" in measuring_planes(stored.lasers, 60.0, LaserParams())[1]
    rep, pts = make_mesh(rec, tmp_path / "track", stored)
    s = rep["self_calibration"]["sheet_check"]["sheets"]["horizontal_2"]
    assert s["replaced"] and s["measures"] is True, s
    off = off_true_sheet(pts["horizontal_2"], true.lasers["horizontal_2"])
    assert len(off) > 100 and float(np.median(off)) < 0.15


def test_unchanged_when_the_tied_mending_was_used(rec, true, tmp_path):
    from test_calib_selfcal import PX, wrong

    stored = replace(wrong(true, turn=(0.6 * PX, -1.0 * PX, 0.0)), id="stored-one")
    rep_on, on = make_mesh(rec, tmp_path / "on", stored)
    rep_off, off = make_mesh(rec, tmp_path / "off", stored, replace(PARAMS, sheet_check=False))
    assert rep_on["self_calibration"]["used"] is True and rep_on["self_calibration"]["sheet_check"]["replaced"] == []
    assert "lines_mended" not in rep_on["self_calibration"]
    assert sorted(on) == sorted(off) and all(np.array_equal(on[k], off[k]) for k in on)
    assert (tmp_path / "on" / "mesh.ply").read_bytes() == (tmp_path / "off" / "mesh.ply").read_bytes()
    assert rep_on["self_calibration"]["calibration"]["id"] != stored.id


def test_a_cancel_during_the_sheet_part_comes_out(rec, true, tmp_path):
    class Stop(Exception):
        pass

    said = []

    def prepare(share, text):
        said.append(share)
        if "laser sheets" in text:
            raise Stop

    with pytest.raises(Stop):
        process_recording(rec, tmp_path / "cancel", calib=true, params=PARAMS, prepare=prepare)
    assert said[-1] > 0.7 and not (tmp_path / "cancel" / "report.json").exists()


def test_health_after_a_sheet_only_replacement():
    """Nothing says the camera rows were corrected when only a laser sheet was replaced."""
    from ohs.calib import health

    both = {"self_calibration": {"used": True}, "lasers": {"planes": ["vertical"]}}
    sheets = {"self_calibration": {"used": True, "lines_mended": False}, "lasers": {"planes": ["vertical"]}}
    assert health.mended_report(both) is True and health.mended_report(sheets) is False
    assert health.lines_of_report(sheets) == []  # the sheets changed: they do not judge the stored lasers
    block = {"row_error": {"median_px": 0.45, "p90_px": 0.5, "frames": 40}}
    a = health.scan_status(block, frames=200, mended=health.mended_report(both))
    b = health.scan_status(block, frames=200, mended=health.mended_report(sheets))
    assert "corrected" not in str(b.get("reason")) and a != b


def test_a_sheet_only_replacement_settles_the_report(rec, true, tmp_path):
    """Through Make mesh: a turned sheet with the cameras right; whatever the lines did, the block says it plainly."""
    rep, _ = make_mesh(rec, tmp_path / "track", turned(true, "horizontal_2", 4.0))
    b = rep["self_calibration"]
    assert b["used"] is True and b["sheet_check"]["replaced"] == ["horizontal_2"]
    assert b["lines_mended"] is False, b  # the case this test is for: the sheet alone mended it
    assert b["reason"] is None and "lines_reason" in b
    assert health.mended_report(rep) is False
    assert "corrected the calibration" not in str((rep.get("health_status") or {}).get("reason"))


# --------------------------------------------------------------------------- round 3: a depth scale error, another
# laser's line by turn and shift, the provisional relabel


def baseline_scaled(calib, k):
    """``calib`` with the stereo baseline scaled by ``k``: every depth off by that factor; the sheets stay right."""
    from ohs.types import StereoCalibration

    d = calib.stereo.to_dict()
    P2 = np.array(d["P2"], dtype=np.float64)
    P2[0, 3] *= k
    d["P2"] = P2.tolist()
    return replace(calib, stereo=StereoCalibration.from_dict(d))


@pytest.mark.parametrize("k", [0.94, 1.06, 1.10])
def test_a_depth_scale_error_replaces_no_right_sheet(rec, true, k):
    """The second review's case: at x1.10 ``horizontal`` was replaced (B without a scale term)."""
    cal = baseline_scaled(true, k)
    out, rep = selfcal_check(rec, cal)
    assert out is cal and rep["replaced"] == [], {n: s["why"] for n, s in rep["sheets"].items()}
    for s in rep["sheets"].values():
        if s.get("founded") and s.get("scale") is not None and "floor" not in s["why"]:
            assert abs(1.0 / (1.0 - s["scale"]) - 1.0 / k) < 0.01, s  # B finds the scale


@pytest.mark.parametrize("name", ["horizontal_2", "vertical"])
def test_a_turned_sheet_is_replaced_also_when_the_depth_scale_is_off(rec, true, name):
    out, rep = selfcal_check(rec, baseline_scaled(turned(true, name, 4.0), 1.03))
    assert rep["replaced"] == [name], {n: s["why"] for n, s in rep["sheets"].items()}
    g = rep["sheets"][name]["gap_mm"]
    assert g["C"] < 0.3 * g["B"] and g["C"] < 0.3 * g["A"]


def test_another_lasers_line_by_turn_and_shift_together():
    """Two near-parallel sheets of one family 30 mm apart: a line taken for its neighbour's fits about 0 deg from
    both, so the turn alone cannot tell; the shift does."""
    from ohs.calib.sheetfit import other_line, sheet_change

    n = np.array([1.0, 0.0, 0.0])
    planes = {"vertical": LaserPlane("vertical", n, -40.0), "vertical_2": LaserPlane("vertical_2", n, -10.0),
              "horizontal": LaserPlane("horizontal", np.array([0.0, 1.0, 0.0]), 0.0)}
    rng = np.random.default_rng(1)
    on_v2 = np.c_[np.full(500, 10.0), rng.uniform(-40, 40, 500), rng.uniform(200, 320, 500)]  # x = 10: vertical_2
    n2 = so3_exp(np.array([0.0, 0.0, np.radians(0.2)])) @ n  # the fit: 0.2 deg off both, 30 mm from its own
    got = (n2, -float(n2 @ on_v2.mean(axis=0)), on_v2)
    every = {k: (None, None, None, None) for k in planes}
    t_own, s_own = sheet_change(planes["vertical"], got[0], got[1], on_v2.mean(axis=0))
    assert t_own < 0.5 and abs(s_own) > 25  # by turn alone it is as near its own sheet as the other
    assert other_line("vertical", got, planes, every) == "vertical_2"
    assert other_line("vertical_2", (n2, got[1], on_v2), planes, every) is None  # its own line


def test_a_fit_far_shifted_from_its_sheet_is_not_checked(rec, true):
    """A sheet stored 30 mm off (parallel): too far to be this laser's line, refused like a fit turned too far."""
    pl = true.lasers["vertical"]
    cal = replace(true, lasers={**true.lasers, "vertical": LaserPlane("vertical", pl.normal, pl.d - 30.0)})
    out, rep = selfcal_check(rec, cal)
    s = rep["sheets"]["vertical"]
    assert "vertical" not in rep["replaced"] and not s["replaced"], s
    assert "not checked" in s["why"] and abs(s["shift_mm"]) > 10.0, s


def test_the_provisional_relabel_leaves_a_right_neighbour_its_pixels(rec, true, tmp_path):
    """horizontal_2 turned 4 deg: its first fit is past the floor and labels the pixels again; ``horizontal`` (right,
    the same family) is kept and keeps its pixels in the pass."""
    out, rep = selfcal_check(rec, turned(true, "horizontal_2", 4.0))
    assert rep["labels_changed"] is True and rep["replaced"] == ["horizontal_2"]
    assert rep["sheets"]["horizontal"]["replaced"] is False and rep["sheets"]["horizontal_2"]["relabel"] is True
    assert out.lasers["horizontal"] is true.lasers["horizontal"] or np.array_equal(
        out.lasers["horizontal"].normal, true.lasers["horizontal"].normal)
    _, right = make_mesh(rec, tmp_path / "right", true)
    _, mended = make_mesh(rec, tmp_path / "mended", replace(turned(true, "horizontal_2", 4.0), id="stored-one"))
    n_right, n_mended = len(right["horizontal"]), len(mended["horizontal"])
    assert n_right > 100 and abs(n_mended - n_right) <= 0.02 * n_right, (n_right, n_mended)
    off = off_true_sheet(mended["horizontal"], true.lasers["horizontal"])
    assert float(np.median(off)) < 0.15


# --------------------------------------------------------------------------- a starved sheet: fitted from its line in
# both pictures (the piston of 12-19: the stored upright sheet 0.49 deg and 2.7 mm off, its line given to no laser)


def moved(calib, name, deg, mm):
    """``calib`` with the sheet ``name`` turned by ``deg`` (as :func:`turned`) and shifted ``mm`` along its normal."""
    c = turned(calib, name, deg)
    pl = c.lasers[name]
    return replace(c, lasers={**c.lasers, name: LaserPlane(name, pl.normal,
                                                           float(pl.d) - mm * float(np.linalg.norm(pl.normal)))})


def test_a_starved_upright_sheet_gets_its_line_back(rec, true, tmp_path):
    """The guard: ``vertical`` stored 0.5 deg and 2.7 mm off, ``vertical_2`` right, the two lines crossing. Without the
    check that laser gets (almost) no points; with it, the sheet is fitted from its line in both pictures and its points
    lie on the true sheet; ``vertical_2`` loses none."""
    stored = replace(moved(true, "vertical", 0.5, 2.7), id="stored-one")
    _, off = make_mesh(rec, tmp_path / "off", stored, replace(PARAMS, sheet_check=False))
    assert len(off.get("vertical", ())) < 50, len(off.get("vertical", ()))
    rep, on = make_mesh(rec, tmp_path / "on", stored)
    sc = rep["self_calibration"]["sheet_check"]
    s = sc["sheets"]["vertical"]
    assert sc["replaced"] == ["vertical"], s
    assert "paired" in s and sc["starved"]["vertical"]["labelled"] < 50  # judged on its line in both pictures
    assert sc["starved"]["vertical"]["points"]["after"]["vertical"] > 1000
    pts = on["vertical"]
    assert len(pts) > 500 and float(np.median(off_true_sheet(pts, true.lasers["vertical"]))) < 0.15
    assert len(on["vertical_2"]) >= len(off["vertical_2"])
    assert all("paired" not in t for n, t in sc["sheets"].items() if n != "vertical")
    assert mended_words(rep).startswith("The Vertical laser was 0.5 degrees and 2."), mended_words(rep)


def test_a_starved_sheets_left_over_line_that_is_another_lasers_is_not_taken(rec, true):
    """``vertical`` stored 2 deg from ``vertical_2``'s sheet: its own line goes to no laser, and the left-over line near
    its stored sheet is ``vertical_2``'s (taken by neither stored sheet: both fit it). Not replaced."""
    v2 = turned(true, "vertical_2", 2.0).lasers["vertical_2"]
    cal = replace(true, lasers={**true.lasers, "vertical": LaserPlane("vertical", v2.normal, v2.d)})
    out, rep = selfcal_check(rec, cal)
    assert rep["replaced"] == [] and out is cal, {n: s["why"] for n, s in rep["sheets"].items()}
    info = (rep.get("starved") or {}).get("vertical")
    assert info is not None and "why" in info, rep.get("starved")  # the starved way ran, and stopped before the judge
    assert info["why"].endswith("left as it is") or "not one sheet's fault" in info["why"], info


@pytest.fixture(scope="module")
def rec_two(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("sheets2") / "rec", n_frames=24, fps=3.0, seed=3, lasers=2,
                          depth_every=0)


def test_a_laser_not_in_view_is_left_alone(rec_two, true):
    """A four-laser calibration on a scan where the second pair is not lit: their sheets get nothing, and nothing is
    left over for them either. Nothing replaced, no words."""
    two = RecordingReader(rec_two).calibration()
    cal = replace(two, lasers={**true.lasers, **two.lasers})
    out, rep = selfcal_check(rec_two, cal)
    assert out is cal and rep["replaced"] == [], {n: s["why"] for n, s in rep["sheets"].items()}
    assert "vertical_2" not in (rep.get("starved") or {}) or "why" in rep["starved"]["vertical_2"]
    assert mended_words({"self_calibration": {"used": False, "sheet_check": rep}}) is None


@pytest.mark.parametrize("case", ["sideways 5 px", "baseline x1.10"])
def test_a_biased_depth_starves_both_upright_sheets_and_replaces_neither(rec, true, case):
    """With the stereo depth off, the scan's own labels starve both upright sheets: not one sheet's fault, so neither
    takes the way through the line in both pictures. Nothing replaced."""
    from test_calib_selfcal import PX, wrong

    cal = wrong(true, turn=(0.0, -PX * 5.0, 0.0)) if case.startswith("sideways") else baseline_scaled(true, 1.10)
    out, rep = selfcal_check(rec, cal)
    assert {"vertical", "vertical_2"} <= set(rep.get("starved") or {}), rep.get("starved")
    assert all("not one sheet's fault" in rep["starved"][n]["why"] for n in ("vertical", "vertical_2"))
    assert out is cal and rep["replaced"] == [], {n: s["why"] for n, s in rep["sheets"].items()}
    assert all("paired" not in s for s in rep["sheets"].values())


def test_with_one_sheet_in_its_family_the_starved_way_cannot_run(rec_two):
    """A two-laser scanner, its upright sheet stored 0.5 deg and 2.7 mm off: starved, but no other upright sheet shows
    that the stereo depth is right, so the way through the line in both pictures is not taken; the report says why."""
    two = RecordingReader(rec_two).calibration()
    cal = moved(two, "vertical", 0.5, 2.7)
    out, rep = selfcal_check(rec_two, cal)
    info = rep["starved"]["vertical"]
    assert "only one sheet in its family" in info["why"], info
    assert "paired" not in rep["sheets"]["vertical"] and "fitted_from" not in info


def test_a_cancel_during_the_starved_part_comes_out(rec, true):
    """The starved part has its share of the progress and stops on a cancel like the rest."""
    from ohs.calib.sheetfit import SAMPLES_SHARE, check_sheets

    said = []
    with pytest.raises(InterruptedError):
        check_sheets(RecordingReader(rec), moved(true, "vertical", 0.5, 2.7), PIPE, None,
                     cancelled=lambda: bool(said) and said[-1] >= SAMPLES_SHARE, progress=said.append)
    assert said[-1] == pytest.approx(SAMPLES_SHARE) and max(said) < 1.0
    done = []
    check_sheets(RecordingReader(rec), moved(true, "vertical", 0.5, 2.7), PIPE, None, progress=done.append)
    assert done[-1] == 1.0 and any(SAMPLES_SHARE < x < 1.0 for x in done) and done == sorted(done)
