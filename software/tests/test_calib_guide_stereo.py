"""The camera step leads to a good calibration the first time (calguide, 2026-12-17).

The owner, after nine camera calibrations in 14 minutes, none graded good: "if its green it should be good right?
also its all around the left camera". These pin:

* one source of truth: the capture screen's live checklist has the rows the grade judges, with the grade's limits;
  every row green (the scale aside when not measured) is a good grade or better, and a good grade has every row
  green;
* the live fit (worked out from the corners the live detector found) gives the engine's own numbers;
* a view counts as tilted from the grade's 20 deg (not 15), and the tilt is asked for first when no view has it;
* both cameras alike: the place hint looks at both pictures and names the one that lacks a place; a view missing
  part of the board in one picture names that picture;
* the live message says whether a usable frame is a new view (the screen showed "Good spot" and a full ring for a
  frame too close to a view, so the owner pressed Space 25 times); a view taken by hand while the board moves is
  flagged at once; a view far worse than the rest is flagged while capturing.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from ohs.server import calib_guide as g

SIZE = (1280, 800)


# --------------------------------------------------------------------------- one source of truth
def _report(rms, cov_l, cov_r, used, tilt, dv, scale):
    return {"rms": rms, "coverage_left": cov_l, "coverage_right": cov_r, "views_used": used, "views_total": used,
            "views_rejected": [], "max_tilt_deg": tilt, "baseline_mm": 60.0,
            "rectification_check": {"mean_abs_dv_px": dv, "scale_error_pct": scale},
            "frame_indices": list(range(used)),
            "per_view_errors": [{"pair": k, "left": 0.2, "right": 0.2} for k in range(used)]}


def test_every_row_green_is_a_good_grade_and_the_limits_are_the_graders():
    from ohs.calib import stereo as S
    from ohs.server import calib_results as cr
    from ohs.types import StereoCalibration

    K = np.array([[720.0, 0, 639.5], [0, 720.0, 399.5], [0, 0, 1]])
    st = StereoCalibration.build(SIZE, K, np.zeros(5), K, np.zeros(5), np.eye(3), np.array([-60.0, 0, 0]))
    # the live checklist's limits are the engine's own
    assert (cr.STEREO_RMS_PX, cr.STEREO_COVERAGE, cr.STEREO_VIEWS, cr.STEREO_TILT_DEG) == (
        S.GOOD_RMS_PX, S.GOOD_COVERAGE, S.GOOD_VIEWS, S.GOOD_TILT_DEG)
    assert g.STEREO_TILT_DEG == S.GOOD_TILT_DEG
    keys = {"fit", "coverage_left", "coverage_right", "views", "tilt", "height", "scale"}
    n = 0
    for rms, cov_l, cov_r, used, tilt, dv, scale in itertools.product(
            (0.25, 0.49, 0.51, 0.8), (0.55, 0.61, 0.95), (0.55, 0.61), (11, 12, 26), (15.8, 19.9, 20.0, 27.0),
            (None, 0.1, 0.29, 0.31), (None, -0.02, 0.6)):
        rep = _report(rms, cov_l, cov_r, used, tilt, dv, scale)
        res = cr.build_result("stereo", st, rep, view_ids=range(used))
        rows = cr.stereo_checks(rep)
        assert {r["key"] for r in rows} == keys
        green = all(r["ok"] is not False for r in rows) and next(r for r in rows if r["key"] == "height")["ok"]
        good = res["grade"] in ("good", "excellent")
        assert bool(green) == good, (rep, res["grade"], [(r["key"], r["ok"]) for r in rows])
        # the result shows the same rows (labels, values, ok) as the live checklist
        shown = {(m["label"], m["value"], m["ok"]) for m in res["metrics"]}
        assert {(r["label"], r["value"], r["ok"]) for r in rows} <= shown
        n += 1
    assert n > 1000


def test_the_live_checklist_uses_the_fit_of_exactly_these_views():
    views = [SimpleNamespace(index=i, corners_l=np.array([[100.0 + 100 * i, 100.0]]), corners_r=np.array([[90.0, 90.0]]),
                             tilt_deg=12.0) for i in range(5)]
    rows = {r["key"]: r for r in g.stereo_checklist(views[:3], SIZE, None)}
    assert rows["fit"]["ok"] is None and rows["fit"]["value"] == "after 4 views"
    assert rows["tilt"]["ok"] is False and rows["tilt"]["value"].startswith("12°")
    assert rows["views"]["value"].startswith("3 of 3")
    fit = {"indices": (0, 1, 2, 3, 4), "failed": False, "report": _report(0.46, 0.98, 0.95, 5, 21.0, 0.1, -0.02)}
    rows = {r["key"]: r for r in g.stereo_checklist(views, SIZE, fit)}
    assert rows["fit"]["ok"] is True and rows["tilt"]["ok"] is True and rows["views"]["ok"] is False
    assert not any(r["pending"] for r in rows.values())
    # a sixth view: the coverage and tilt from the views, the fit's rows from the last fit until the next one
    six = views + [SimpleNamespace(index=7, corners_l=np.array([[1200.0, 700.0]]), corners_r=None, tilt_deg=8.0)]
    rows = {r["key"]: r for r in g.stereo_checklist(six, SIZE, fit)}
    assert rows["fit"]["value"].startswith("0.46 px") and rows["fit"]["pending"] is True
    assert rows["tilt"]["value"].startswith("21°")  # the last fit's largest tilt (measured) stays until the next fit


# --------------------------------------------------------------------------- the live fit is the engine's
@pytest.fixture(scope="module")
def rig_views():
    from test_calib_stereo import SPEC, VIEWS, board_pose, true_rig

    from ohs import geometry as G
    from ohs.calib.board import BoardViewRenderer

    K1, D1, K2, D2, R, T = true_rig()
    T_rl = G.make_se3(R, T)
    rl = BoardViewRenderer(SPEC, K1, SIZE, D1)
    rr = BoardViewRenderer(SPEC, K2, SIZE, D2)
    rng = np.random.default_rng(11)
    pairs = []
    for v in VIEWS[:12]:
        T_cb = board_pose(K1, *v)
        pairs.append((rl.render(T_cb, rng=rng), rr.render(T_rl @ T_cb, rng=rng)))
    return SPEC, pairs


def test_the_live_fit_gives_the_engines_numbers(rig_views):
    from ohs.calib.board import detect_charuco
    from ohs.calib.stereo import calibrate_stereo, rectification_check

    spec, pairs = rig_views
    calib, rep = calibrate_stereo(pairs, spec, SIZE)
    chk = rectification_check(calib, pairs, spec)
    corners = []
    for left, right in pairs:
        ul, il = detect_charuco(left, spec)
        ur, ir = detect_charuco(right, spec)
        corners.append((ul, il, ur, ir))
    _, live = g.fit_stereo_corners(corners, spec, SIZE)
    for k in ("rms", "rms_left", "rms_right", "coverage_left", "coverage_right", "max_tilt_deg", "views_used"):
        assert live[k] == pytest.approx(rep[k], rel=1e-9, abs=1e-9), k
    assert live["joint_refinement"] == rep["joint_refinement"].split(" ")[0]
    assert live["rectification_check"]["mean_abs_dv_px"] == pytest.approx(chk["mean_abs_dv_px"], rel=1e-9)
    # shown to 0.01 %: the same to 1e-9 % (the sums run in another order)
    assert live["rectification_check"]["scale_error_pct"] == pytest.approx(chk["scale_error_pct"], abs=1e-9)
    assert [e["pair"] for e in live["per_view_errors"]] == [e["pair"] for e in rep["per_view_errors"]]
    # and the thread around it
    fit = g.LiveStereoFit(spec)
    views = [SimpleNamespace(index=10 + k, corners_l=c[0], ids_l=c[1], corners_r=c[2], ids_r=c[3])
             for k, c in enumerate(corners)]
    fit.want(views[:3], SIZE)
    assert fit.settled(5.0) and fit.result() is None  # under 4 views: nothing
    fit.want(views, SIZE)
    assert fit.settled(60.0)
    res = fit.result()
    fit.close()
    assert res["indices"] == tuple(range(10, 22)) and res["report"]["rms"] == pytest.approx(rep["rms"], rel=1e-9)
    assert g.fit_flags(res) and not any(f["bad"] for f in g.fit_flags(res).values())


# --------------------------------------------------------------------------- tilt
def _face(direction: str, deg: float) -> np.ndarray:
    s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
    return {"left": np.array([-s, 0, -c]), "right": np.array([s, 0, -c]), "up": np.array([0, -s, -c]),
            "down": np.array([0, s, -c])}[direction]


def _v(i, region, tilt=10.0, direction="left", right_shift=-150.0):
    c, r = region
    centre = np.array([(c + 0.5) * SIZE[0] / 3, (r + 0.5) * SIZE[1] / 3])
    grid = centre + np.array([[dx, dy] for dx in (-60, 0, 60) for dy in (-40, 0, 40)], float)
    right = np.clip(grid + [right_shift, 0.0], 0, SIZE[0] - 1)
    return SimpleNamespace(index=i, center_uv=centre, corners_l=grid, corners_r=right, distance_mm=330.0,
                           tilt_deg=tilt, face=_face(direction, tilt))


def test_a_view_tilted_16_degrees_is_not_a_tilted_view():
    div = g.diversity("stereo", [_v(0, (1, 1), 16.0, "left")])
    assert div["flat"] == 1 and div["tilt_left"] == 0, div
    div = g.diversity("stereo", [_v(0, (1, 1), 22.0, "left")])
    assert div["tilt_left"] == 1, div
    assert g.diversity("lasers", [_v(0, (1, 1), 16.0, "left")])["tilt_left"] == 1  # the lasers keep their 15 deg


def test_the_tilt_is_asked_for_first_when_no_view_has_it():
    views = [_v(i, (1, 1), 12.0 + i) for i in range(4)]  # tonight: 6 to 16 deg, all in the middle
    h = g.next_hint("stereo", None, views, SIZE, (15, 25))
    assert h["tilt"] == "left" and h["region"] is None, h
    assert h["text"] == ("Turn the board so its left side in the picture is farther from the scanner, about 30° "
                         "(4 tilted views to go, one per direction)"), h
    up = views + [_v(9, (1, 1), 30.0, d) for d in ("left", "right")]
    h = g.next_hint("stereo", None, up, SIZE, (15, 25))
    assert h["region"] is not None, h  # a view at 20 deg or more: the places come first again
    every = [_v(i, (c, r), 30.0, d, right_shift=0.0) for i, ((c, r), d) in
             enumerate(zip(itertools.product(range(3), range(3)), itertools.cycle(("left", "right"))))]
    h = g.next_hint("stereo", None, every, SIZE, (15, 25))
    assert h["text"].startswith("Tilt the top of the board away from the scanner, about 30° (2 tilted views"), h


# --------------------------------------------------------------------------- both cameras alike
def test_the_place_hint_names_the_picture_that_lacks_it():
    # every place of the left picture has a view; the right picture sees the board 300 px further left, so its
    # right column never got one
    views = [_v(i, (c, r), 30.0, d, right_shift=-300.0) for i, ((c, r), d) in
             enumerate(zip(itertools.product(range(3), range(3)), itertools.cycle(("left", "right", "up", "down"))))]
    h = g.next_hint("stereo", None, views, SIZE, (15, 25))
    assert h.get("camera") == "right" and h["region"] is not None and h["region"][0] > 0.6, h
    assert h["text"].endswith("of the right picture"), h
    t = g.next_hint("stereo", None, views, SIZE, (15, 25), turned=True)
    assert t["text"].endswith("of the left picture"), t  # upside down: the engine's right camera is the person's left


def test_a_sliver_of_the_board_in_common_is_neither_counted_nor_solved(rig_views, monkeypatch):
    """Eight corners in two columns, seven of them in one, are not on one line, yet no board position can be told from them:
    one such view among 60 threw the solve off by centimetres. The screen must not count a view the solve refuses."""
    from ohs.calib import board, stereo

    spec, pairs = rig_views
    found = {id(img): board.detect_charuco(img, spec) for pair in pairs for img in pair}
    k = next(k for k, p in enumerate(pairs) if all(len(found[id(img)][1]) == 70 for img in p))
    uv, ids = found[id(pairs[k][1])]
    keep = (ids % 10 == 0) | (ids == 1)
    assert keep.sum() == g.MIN_COMMON
    found[id(pairs[k][1])] = (uv[keep], ids[keep])
    for m in (board, stereo):
        monkeypatch.setattr(m, "detect_charuco", lambda img, spec: found[id(img)])
    calib, rep = stereo.calibrate_stereo(pairs, spec, SIZE)
    _, live = g.fit_stereo_corners([(*found[id(a)], *found[id(b)]) for a, b in pairs], spec, SIZE)
    assert rep["views_used"] == live["views_used"] == len(pairs) - 1
    assert any(r["pair"] == k and "rows or columns" in r["reason"] for r in rep["views_rejected"])
    det = g.BoardDetector("stereo", spec)
    why = [g.usable_reason(det.detect(SimpleNamespace(index=j, t_host=float(j), left=a, right=b, image_size=SIZE)))
           for j, (a, b) in enumerate(pairs)]
    assert [j for j, w in enumerate(why) if w is not None] == [k] and why[k].startswith("both cameras must see more"), why


def test_a_view_missing_part_of_the_board_names_the_picture():
    img = np.zeros((8, 8), np.uint8)
    ids = np.arange(70, dtype=np.int32)
    uv = np.zeros((70, 2), np.float32)
    d = g.Detection("stereo", 0, 0.0, SIZE, img, img, uv[:58], ids[:58], uv[:42], ids[:42])  # tonight: 58 / 42
    assert g.cut_off(d, 70) == "right"
    assert g.cut_off_words("right") == "Part of the board is missing in the right picture"
    assert g.cut_off_words("right", turned=True) == "Part of the board is missing in the left picture"
    d.corners_r, d.ids_r = uv[:65], ids[:65]
    assert g.cut_off(d, 70) is None


# --------------------------------------------------------------------------- the session
def _hub(notes):
    return SimpleNamespace(publish_json=notes.append, preview_hz=lambda: 0.0, publish_binary=lambda *a: None)


def _det(index, t, shift=0.0, ids_r=None):
    xs, ys = np.meshgrid(np.arange(6) * 60.0 + 400, np.arange(5) * 60.0 + 250)
    uv = np.stack([xs.ravel() + shift, ys.ravel()], axis=1).astype(np.float32)
    ids = np.arange(30, dtype=np.int32)
    ids_r = ids.copy() if ids_r is None else ids_r
    d = g.Detection("stereo", index, t, SIZE, np.zeros((8, 8), np.uint8), np.zeros((8, 8), np.uint8), uv, ids,
                    (uv - np.float32([80.0, 0.0]))[ids_r], ids_r)
    d.distance_mm, d.tilt_deg, d.face = 330.0, 10.0, _face("left", 10.0)
    d.center_uv = uv.mean(axis=0).astype(np.float64)
    return d


def _frame(index, t):
    return SimpleNamespace(index=index, t_host=t, image_size=SIZE, to_sbs=lambda: np.zeros((8, 16), np.uint8))


def _feed(s, k, det):
    s._t_live = float("-inf")  # the live message is sent at most 10 times a second of real time: send each here
    s._after(_frame(k, k / 10), det)


def _session(tmp_path, notes):
    from ohs.calib.board import CharucoSpec
    from ohs.server.calibration import CalibrationSession

    s = CalibrationSession(kind="stereo", target="device", spec=CharucoSpec(), calib=None, paper="letter",
                           hub=_hub(notes), rec_base=tmp_path, source_name="test")
    s.auto = False
    return s


def test_the_live_message_says_when_a_usable_frame_is_not_a_new_view(tmp_path):
    notes: list = []
    s = _session(tmp_path, notes)
    try:
        for k in range(8):  # held still
            _feed(s, k, _det(k, k / 10))
        assert notes[-1]["ready"] and notes[-1]["new"] is True, notes[-1]
        s.capture()
        for k in range(8, 16):  # the same place again
            _feed(s, k, _det(k, k / 10))
        m = notes[-1]
        assert m["ready"] and m["new"] is False and m["reason"].startswith("Too close to view 1"), m
        assert [r["key"] for r in m["checklist"]] == ["fit", "coverage_left", "coverage_right", "views", "tilt",
                                                      "height", "scale"]
        assert m["cut_off"] is None
    finally:
        s.stop()


def test_a_view_taken_by_hand_while_the_board_moves_is_flagged(tmp_path):
    notes: list = []
    s = _session(tmp_path, notes)
    try:
        for k in range(6):  # moving 8 px a frame
            _feed(s, k, _det(k, k / 10, shift=8.0 * k))
        view = s.capture()
        assert g.MOVING_WARNING in view.warnings, view.warnings
        for k in range(6, 14):  # held still at a new place
            _feed(s, k, _det(k, k / 10, shift=400.0))
        view = s.capture()
        assert g.MOVING_WARNING not in view.warnings, view.warnings
        # the right picture misses 12 of 30 corners: said at once, naming it
        for k in range(14, 18):
            _feed(s, k, _det(k, k / 10, shift=-300.0, ids_r=np.arange(18, dtype=np.int32)))
        assert notes[-1]["cut_off"] == "right", notes[-1]
    finally:
        s.stop()


# --------------------------------------------------------------------------- a first calibration: no lens known yet
# Before any camera calibration the live pose uses a nominal lens (f 720 px at 1280 wide), the real one is about
# 1040-1120 px: a true 25 deg reads 12-23 deg (study/nominal_tilt.py), so the screen asked for tilt the person had.
REAL_K = np.array([[1090.0, 0, 641.3], [0, 1090.0, 398.2], [0, 0, 1]])


def _render_tilted(rx):
    from test_calib_stereo import SPEC, board_pose

    from ohs.calib.board import BoardViewRenderer

    img = BoardViewRenderer(SPEC, REAL_K, SIZE, np.zeros(5)).render(board_pose(REAL_K, 640, 400, 420, rx, 0, 0),
                                                                    rng=np.random.default_rng(5))
    return SPEC, SimpleNamespace(left=img, right=img, image_size=SIZE, index=0, t_host=0.0)


def test_with_no_lens_known_the_tilt_is_not_read_low_and_the_fit_lens_makes_it_exact():
    spec, frame = _render_tilted(25.0)
    det = g.BoardDetector("stereo", spec)  # a first calibration: no saved camera calibration
    d = det.detect(frame)
    assert d.T_cb is not None and d.face is not None  # the pose is still found (places, distance, new views)
    assert d.tilt_deg is None or abs(d.tilt_deg - 25.0) < 2.0, d.tilt_deg  # not known: not said (never "under 20")
    det.use_lens(REAL_K, np.zeros(5), SIZE)  # the first live fit's left lens
    d = det.detect(frame)
    assert d.tilt_deg == pytest.approx(25.0, abs=1.0)


def _fit_views():
    """Views as a nominal lens leaves them (tilt not known) of a rig with the real lens, and the live fit of them."""
    from test_calib_stereo import SPEC, board_pose, true_rig

    from ohs import geometry as G
    from ohs.calib.board import board_corner_points

    import cv2

    _, _, _, _, R, T = true_rig()
    K2 = REAL_K.copy()
    K2[0, 0] = K2[1, 1] = 1086.0
    T_rl = G.make_se3(R, T)
    P = board_corner_points(SPEC).astype(np.float64)
    rng = np.random.default_rng(7)
    views, true = [], []
    poses = [(400, 260, 420, 25, -5, 0), (880, 260, 420, -10, 25, 3), (400, 540, 420, 5, -20, -3),
             (880, 540, 420, -25, 8, 2), (640, 400, 380, 0, 0, 0), (640, 400, 460, 12, 12, 5)]
    for k, (u, v, z, rx, ry, rz) in enumerate(poses):
        Tcb = board_pose(REAL_K, u, v, z, rx, ry, rz)
        sides = []
        for Tc, K in ((Tcb, REAL_K), (T_rl @ Tcb, K2)):
            X = (Tc[:3, :3] @ P.T).T + Tc[:3, 3]
            uv = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, None)[0].reshape(-1, 2)
            sides.append((uv + rng.normal(0, 0.2, uv.shape)).astype(np.float32))
        ids = np.arange(len(P), dtype=np.int32)
        true.append(float(np.degrees(np.arccos(abs(Tcb[2, 2])))))
        face = -Tcb[:3, 2]
        views.append(SimpleNamespace(index=k, corners_l=sides[0], ids_l=ids, corners_r=sides[1], ids_r=ids,
                                     center_uv=sides[0].mean(axis=0).astype(np.float64), distance_mm=float(z),
                                     tilt_deg=None, face=face, error_px=None, bad=False))
    calib, rep = g.fit_stereo_corners([(v.corners_l, v.ids_l, v.corners_r, v.ids_r) for v in views], SPEC, SIZE)
    return SPEC, views, true, {"indices": tuple(v.index for v in views), "report": rep, "failed": False,
                               "lens": (SIZE, calib.K1, calib.D1)}


def test_before_the_fit_the_tilt_is_pending_and_after_it_exact():
    spec, views, true, fit = _fit_views()
    rows = {r["key"]: r for r in g.stereo_checklist(views, SIZE, None)}
    assert rows["tilt"]["ok"] is None  # not known yet: pending, not "too little"
    hint = g.next_hint("stereo", None, views, SIZE, (15, 25))
    assert hint and hint.get("region") is not None, hint  # places first: no "tilt more" from tilts nobody measured
    det = g.BoardDetector("stereo", spec)
    g.apply_fit(views, fit, det)
    for v, t in zip(views, true):
        assert v.tilt_deg == pytest.approx(t, abs=1.0), (v.index, v.tilt_deg, t)
    assert det.lens_known
    rows = {r["key"]: r for r in g.stereo_checklist(views, SIZE, fit)}
    assert rows["tilt"]["ok"] is True and rows["tilt"]["value"].startswith(f"{fit['report']['max_tilt_deg']:.0f}°")
    msg = {"hint": g.next_hint("stereo", None, views, SIZE, (15, 25)), "target_views": [15, 25], "image_size": SIZE}
    d = SimpleNamespace(kind="stereo", image_size=SIZE, corners_l=views[0].corners_l, ids_l=views[0].ids_l,
                        corners_r=views[0].corners_r, ids_r=views[0].ids_r)
    g.stereo_live(msg, d, views, fit, len(views[0].ids_l))
    assert msg["hint"] and msg["hint"].get("region") is not None, msg["hint"]  # the fit's 25 deg: no "tilt" first


def test_a_saved_calibration_says_the_tilt_from_the_first_view():
    from ohs.types import StereoCalibration

    spec, frame = _render_tilted(25.0)
    calib = SimpleNamespace(stereo=StereoCalibration.build(SIZE, REAL_K, np.zeros(5), REAL_K, np.zeros(5), np.eye(3),
                                                           np.array([-60.0, 0, 0]), rms=0.3, alpha=0.0))
    det = g.BoardDetector("stereo", spec, calib)
    assert det.detect(frame).tilt_deg == pytest.approx(25.0, abs=1.0) and det.lens_known


# --------------------------------------------------------------------------- the review (calguide_rev/REVIEW.md)
def _five_views(tilt=25.0):
    return [SimpleNamespace(index=i, corners_l=np.array([[100.0 + 100 * i, 100.0]]),
                            corners_r=np.array([[90.0 + 100 * i, 90.0]]), tilt_deg=tilt, face=np.array([0.5, 0, -0.8]))
            for i in range(5)]


def test_rows_are_pending_until_the_fit_of_exactly_these_views():
    views = _five_views()
    good = _report(0.3, 0.98, 0.95, 5, 25.0, 0.1, -0.02)
    old = {"indices": (0, 1, 2, 3), "failed": False, "report": good}  # a view captured (or deleted) since
    rows = g.stereo_checklist(views, SIZE, old)
    assert all(r["pending"] for r in rows), [(r["key"], r["pending"]) for r in rows]
    rows = g.stereo_checklist(views, SIZE, None)
    assert all(r["pending"] for r in rows)
    rows = g.stereo_checklist(views, SIZE, {**old, "indices": (0, 1, 2, 3, 4)})
    assert not any(r["pending"] for r in rows)


def test_swapped_cameras_are_a_red_row():
    from ohs.server import calib_results as cr

    rep = _report(0.3, 0.98, 0.95, 20, 25.0, 0.1, -0.02)
    rows = cr.stereo_checks({**rep, "swapped": True})
    sw = [r for r in rows if r["key"] == "swapped"]
    assert len(sw) == 1 and sw[0]["ok"] is False and "Swap left and right" in sw[0]["help"]
    assert all(r["key"] != "swapped" for r in cr.stereo_checks(rep))  # not swapped: the seven rows as before
    res = cr._stereo(SimpleNamespace(T=[60.0, 0, 0]), rep, list(range(20)), None)
    assert res["grade"] == "failed"  # and the screen said so before: a red row


def test_the_rows_name_the_cameras_as_the_person_sees_them_upside_down():
    from ohs.server import calib_results as cr

    rows = {r["key"]: r for r in cr.stereo_checks(_report(0.3, 0.98, 0.5, 20, 25.0, 0.1, 0.0), turned=True)}
    assert rows["coverage_left"]["label"] == "Coverage, right camera" and rows["coverage_right"]["label"] == \
        "Coverage, left camera"
    live = {r["key"]: r for r in g.stereo_checklist(_five_views(), SIZE, None, turned=True)}
    assert live["coverage_left"]["label"] == "Coverage, right camera"


def test_a_red_row_of_the_current_fit_is_the_hint():
    views = [SimpleNamespace(index=i, corners_l=np.array([[x, y] for x in (60.0, 640.0, 1220.0) for y in (60.0, 400.0, 740.0)]),
                             corners_r=np.array([[100.0 + 40 * i, 100.0 + 30 * i]]), tilt_deg=25.0,
                             face=np.array([0.5, 0, -0.8]), center_uv=np.array([640.0, 400.0])) for i in range(16)]
    rep = _report(0.3, 0.98, 0.40, 16, 25.0, 0.1, -0.02)
    fit = {"indices": tuple(range(16)), "failed": False, "report": rep}
    generic = {"text": "Good coverage: add a few more varied views, or press Finish", "region": None, "tilt": None,
               "distance": None}
    msg = {"hint": dict(generic), "target_views": [15, 25], "image_size": SIZE}
    h = g.red_row_hint(g.stereo_checklist(views, SIZE, fit), views, SIZE)
    assert h is not None and h["camera"] == "right" and "of the right picture" in h["text"], h
    assert h["region"][0] >= 0.66 or h["region"][1] >= 0.66, h  # the right picture's empty side, away from its corners
    h = g.red_row_hint(g.stereo_checklist(views, SIZE, fit, turned=True), views, SIZE, turned=True)
    assert "of the left picture" in h["text"] and h["camera"] == "right"
    sw = {**fit, "report": {**rep, "coverage_right": 0.95, "swapped": True}}
    assert "Swap left and right" in g.red_row_hint(g.stereo_checklist(views, SIZE, sw), views, SIZE)["text"]
    assert msg["hint"]["text"].startswith("Good coverage")


def test_a_fit_that_keeps_failing_does_not_say_after_4_views_and_tilt_is_asked():
    full = np.array([[(i + 0.5) * 160.0, (j + 0.5) * 100.0] for i in range(8) for j in range(8)])  # every cell
    views = [SimpleNamespace(index=k, corners_l=full, corners_r=full, tilt_deg=None, face=np.array([0.5, 0, -0.8]))
             for k in range(20)]
    failed = {"indices": tuple(range(20)), "failed": True, "report": None}
    rows = {r["key"]: r for r in g.stereo_checklist(views, SIZE, failed)}
    assert rows["tilt"]["value"] == "not worked out yet" and rows["fit"]["value"] == "not worked out yet"
    msg = {"hint": {"text": "Good coverage: add a few more varied views, or press Finish", "region": None,
                    "tilt": None, "distance": None}, "target_views": [15, 25], "image_size": SIZE}
    d = SimpleNamespace(kind="stereo", image_size=SIZE, ids_l=np.arange(30), ids_r=np.arange(30))
    g.stereo_live(msg, d, views, failed, 70)
    assert msg["hint"]["tilt"] is not None, msg["hint"]  # the tilt is asked for, by direction


def test_the_live_fit_takes_the_engines_views_past_60():
    from ohs.app.calib_flow import _thin

    views = [SimpleNamespace(index=k, ids_l=np.arange(5 if k % 9 == 4 else 30)) for k in range(75)]
    usable = [v.index for v in views if len(v.ids_l) >= 8]
    assert [v.index for v in g.fit_selection(views)] == _thin(usable, 60)
    assert [v.index for v in g.fit_selection(views[:60])] == list(range(60))  # 60 or fewer: all, as the engine


def test_a_stale_lens_cache_does_not_outlive_the_fit_lens():
    spec, frame = _render_tilted(25.0)
    det = g.BoardDetector("stereo", spec)
    det._raw_model(*SIZE)
    stale = det._raw  # the processing thread had cached the nominal lens just before the fit's lens came
    det.use_lens(REAL_K, np.zeros(5), SIZE)
    det._raw = stale
    K, _ = det._raw_model(*SIZE)
    assert K[0, 0] == pytest.approx(1090.0) and det.lens_known


def test_a_view_taken_by_hand_right_after_a_reset_is_not_called_moving(tmp_path):
    notes: list = []
    s = _session(tmp_path, notes)
    try:
        _feed(s, 0, _det(0, 0.0))  # the first frame: nothing to compare with
        view = s.capture()
        assert g.MOVING_WARNING not in view.warnings, view.warnings
    finally:
        s.stop()


def test_a_fit_finished_after_a_delete_is_not_applied(tmp_path):
    notes: list = []
    s = _session(tmp_path, notes)
    try:
        for k, shift in enumerate((0.0, 400.0)):
            for j in range(8):
                _feed(s, 8 * k + j, _det(8 * k + j, (8 * k + j) / 10, shift=shift))
            s.capture()
        before = tuple(v.index for v in s.views)
        s.delete_view(before[1])
        s._fit_done({"indices": before, "failed": False, "report": _report(0.3, 0.9, 0.9, 2, 25.0, 0.1, 0.0)})
        assert all(v.error_px is None and not v.bad for v in s.views)
        rows = g.stereo_checklist(s.views, SIZE, {"indices": before, "failed": False,
                                                  "report": _report(0.3, 0.9, 0.9, 2, 25.0, 0.1, 0.0)})
        assert all(r["pending"] for r in rows)
    finally:
        s.stop()


def test_a_height_row_still_red_at_the_view_target_says_what_to_do_instead_of_more_views():
    views = _five_views()
    rows = [{"key": "height", "ok": False}]
    early = g.red_row_hint(rows, views, SIZE)
    assert early["text"].startswith("Left and right do not match in height yet: add tilted views")
    late = g.red_row_hint(rows, views, SIZE, target_lo=5)  # the view target reached: more views do not help
    assert "add tilted views" not in late["text"] and "hold the board still" in late["text"].lower()
    assert "Finish" in late["text"] and "start the step over" in late["text"]
    assert "moved" not in late["text"] and "knock" not in late["text"]
