"""The calibration from a recording made while moving (ohs.app.calib_sweep): what is used, what is chosen, how it is
judged and what it says is missing. Most tests run on made-up corners (no pictures): a stand-in reader hands out frames
that carry their number, and the detector is replaced by one that looks the corners up."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

SOFTWARE = Path(__file__).resolve().parents[1]
if str(SOFTWARE) not in sys.path:
    sys.path.insert(0, str(SOFTWARE))

from ohs.app import calib_flow  # noqa: E402
from ohs.app import calib_sweep as S  # noqa: E402
from ohs.calib import stereo as stereo_mod  # noqa: E402
from ohs.calib import laser_planes as lpn  # noqa: E402
from ohs.calib.board import BoardViewRenderer, CharucoSpec, board_corner_points, charuco_page_layout, detect_charuco  # noqa: E402
from ohs.geometry import make_se3, rotation_angle_deg, so3_exp  # noqa: E402
from ohs.sim.nominal import nominal_calibration  # noqa: E402
from ohs.sim.render import project_to_raw  # noqa: E402
from ohs.types import LaserPlane, StereoCalibration, StereoFrame  # noqa: E402

SPEC = CharucoSpec()
SIZE = (1280, 800)
HALF = np.array([SPEC.size_mm[0] / 2, SPEC.size_mm[1] / 2, 0.0])
TRUE = nominal_calibration(SIZE, realistic=True)


# --------------------------------------------------------------------------- made-up recordings
def _pose(u: float, v: float, z: float, tilt: float, way: float) -> np.ndarray:
    K = TRUE.stereo.K_rect
    c = z * np.array([(u * SIZE[0] - K[0, 2]) / K[0, 0], (v * SIZE[1] - K[1, 2]) / K[1, 1], 1.0])
    a = np.radians(way)
    R = so3_exp(np.array([np.cos(a), np.sin(a), 0.0]) * np.radians(tilt))
    return make_se3(R, c - R @ HALF)


SPOTS = [(.5, .5), (.2, .22), (.5, .2), (.8, .22), (.84, .5), (.8, .78), (.5, .8), (.2, .78), (.16, .5)]


def _tour(spots=SPOTS, distances=(235, 340, 440), tilt=27.0) -> list[np.ndarray]:
    """The board at each spot and distance, tilted another way each time."""
    out, k = [], 0
    for z in distances:
        for i, (u, v) in enumerate(spots):
            out.append(_pose(u, v, z, 6.0 if i == 0 else tilt, 90.0 * (k % 4)))
            k += 1
    return out


class _Reader:
    """A recording of board poses, ``per_pose`` looks each, moving ``drift`` px a look; frames carry their number. ``later``:
    the cameras from half time on."""

    def __init__(self, path, poses, *, stereo=TRUE.stereo, per_pose=6, drift=0.6, t0=100.0, noise=0.05, seed=0, meta=None,
                 hidden=(), lights=None, edge=2.0, later=None):
        rng = np.random.default_rng(seed)
        self.path = Path(path)
        self.meta = {"image_size": list(SIZE), "paper": "letter", **(meta or {})}
        self.poses, self.corners = [], []
        P = board_corner_points(SPEC)
        for i, T in enumerate(poses):
            cams = later if later is not None and 2 * i >= len(poses) else stereo
            for k in range(per_pose):
                T2 = T.copy()
                T2[:3, 3] += np.array([1.0, 0.5, 0.0]) * k * drift * T[2, 3] / 720.0
                self.poses.append(T2)
                row = []
                for side in ("left", "right"):
                    uv = project_to_raw(P @ T2[:3, :3].T + T2[:3, 3], cams, side)
                    uv = uv + rng.normal(0.0, noise, uv.shape)
                    ok = np.isfinite(uv).all(1) & (uv > 8).all(1) & (uv[:, 0] < SIZE[0] - 9) & (uv[:, 1] < SIZE[1] - 9)
                    ok &= len(self.corners) not in hidden
                    row.append((uv[ok].astype(np.float32), np.flatnonzero(ok).astype(np.int32)))
                self.corners.append(row)
        n = len(self.corners)
        self._t = t0 + np.arange(n) / S.LOOK_HZ
        self.edges = np.broadcast_to(edge, n)
        self.lights = lights
        self.has_kinds = lights is not None

    def __len__(self):
        return len(self.corners)

    @property
    def indices(self):
        return np.arange(len(self))

    def times(self):
        return self._t.copy()

    def kinds(self):
        return np.array(self.lights if self.lights is not None else ["both"] * len(self))

    def observe(self, calib, spec, *, names, paper, positions):
        raise AssertionError("this recording has no laser lines")

    imu = {"t_host": np.zeros(0), "t_device": np.zeros(0), "gyro": np.zeros((0, 3)), "accel": np.zeros((0, 3))}

    def imu_arrays(self):
        return self.imu

    def frame(self, i):
        if i >= len(self):
            raise IndexError(i)
        return StereoFrame(i, float(self._t[i]), *(_Picture(c, self.edges[i]) for c in self.corners[i]))


class _Picture(np.ndarray):
    """An empty picture that knows its corners and how wide their edges are."""

    def __new__(cls, corners, edge=2.0):
        a = np.broadcast_to(np.zeros(1, np.uint8), (SIZE[1], SIZE[0])).view(cls)
        a.corners, a.edge = corners, float(edge)
        return a


@pytest.fixture
def recordings(monkeypatch):
    """``add(name, poses, **kw) -> name``: made-up recordings the sweep reads."""
    known: dict[str, _Reader] = {}
    monkeypatch.setattr(calib_flow, "RecordingReader", lambda p: known[Path(p).name])
    monkeypatch.setattr(S, "RecordingReader", lambda p: known[Path(p).name])
    for m in (S, stereo_mod):
        monkeypatch.setattr(m, "detect_charuco", lambda img, spec: img.corners)
    monkeypatch.setattr(S, "edge_width", lambda img, uv: img.edge)
    monkeypatch.setattr(calib_flow, "laser_observations_from_recording", lambda path, *a, **k: known[Path(path).name].observe(*a, **k))

    def add(name, poses, imu=None, **kw):
        known[name] = _Reader(name, poses, **kw)
        if imu is not None:
            known[name].imu = imu
        return name

    return add


@pytest.fixture
def true_cameras(monkeypatch):
    """The cameras are not solved but known: for the rules of the other parts."""
    monkeypatch.setattr(S, "_cameras", lambda scans, *a: (TRUE.stereo, {"present": True, "ok": True, "why": []}, [], S._groups(scans)))


def _whats(missing):
    return [m["what"] for m in missing]


def _bent(x=0.0, y=0.0, z=0.0) -> StereoCalibration:
    """The true cameras with the angle between them turned (deg): ``y`` is sideways."""
    c = TRUE.stereo
    return StereoCalibration.build(SIZE, c.K1, c.D1, c.K2, c.D2, so3_exp(np.radians([x, y, z])) @ c.R, c.T)


# --------------------------------------------------------------------------- the limits are the steps' own
def test_the_limits_are_those_of_the_guided_steps():
    from ohs.server import calib_guide as g
    from ohs.server import calib_results as r

    assert (S.STEADY_PX, S.STEADY_S, S.SPEED_FLOOR_PX) == (g.LASER_STEADY_PX, g.LASER_STEADY_S, g.SPEED_FLOOR_PX)
    assert S.DISTANCE_BINS == g.DISTANCE_BINS["stereo"] and S.LASER_DISTANCE_BINS == g.DISTANCE_BINS["lasers"]
    assert S.LASER_COVER_MM == g.LASER_COVER_MM and S.LASER_FLAT_DEG == g.FLAT_DEG and S.MIN_CORNERS == g.MIN_COMMON
    assert (S.ROWS_PX, S.SCALE_PCT) == (r.RECT_DV_PX, r.RECT_SCALE_PCT)
    assert S.GRID == g.GRID and S.CHOSEN_VIEWS == g.FIT_MAX_VIEWS
    np.testing.assert_array_equal(S._nominal_K(SIZE), g._nominal_K(*SIZE))


def test_the_edge_width_is_the_tools():
    from tools import lasers_from_recording as tool

    rng = np.random.default_rng(3)
    assert S.MAX_EDGE_PX == tool.MAX_EDGE_PX
    r = BoardViewRenderer(SPEC, S._nominal_K(SIZE), SIZE)
    for blur in (0.7, 2.0):
        img = r.render(_pose(.5, .5, 330, 20, 30), blur_px=blur, rng=rng)
        uv, _ = detect_charuco(img, SPEC)
        assert S.edge_width(img, uv) == pytest.approx(tool.edge_width(img, uv), abs=1e-3)


def test_places_and_tilts_are_named_as_the_guide_names_them():
    from ohs.server import calib_guide as g

    views = _views([_pose(u, v, 320, t, w) for (u, v), t, w in zip(SPOTS, (3, 25, 25, 25, 25, 10, 30, 30, 30), range(0, 360, 40))])
    cov, theirs = S.coverage(views, SIZE), g.coverage(views, SIZE, True)
    assert cov["cells"]["left"] == theirs["left"] and cov["cells"]["right"] == theirs["right"]
    assert [S._tilt_name(v, 20.0) for v in views] == [g.tilt_bin(v.face, v.tilt_deg, 20.0) for v in views]


def _views(poses, stereo=TRUE.stereo, **kw) -> list[S.SweepView]:
    rd = _Reader("x", poses, stereo=stereo, per_pose=1, **kw)
    out = [S.SweepView(0, i, i, float(rd._t[i]) * 10, "none", *rd.corners[i][0], *rd.corners[i][1]) for i in range(len(rd))]
    S.place_views(out, SPEC, TRUE.stereo.K1, TRUE.stereo.D1)
    return out


# --------------------------------------------------------------------------- 1. looking
def test_each_light_gets_its_share_of_the_looks():
    t = np.arange(600) / 60.0
    lights = [("none", "vertical", "none", "horizontal")[i % 4] for i in range(600)]  # turns that share a factor with every 4th
    looks = S._slots(t, lights, 15.0)
    n = Counter(lights[i] for i in looks)
    assert len(looks) == 150 and max(n.values()) - min(n.values()) <= 1 and set(n) == {"none", "vertical", "horizontal"}
    assert S._slots(t, [None] * 600, 15.0) == []


@pytest.mark.parametrize("fps, looks", [(15, 150), (15.03, 150), (30, 75), (60, 38)])
def test_a_slow_camera_loses_no_look(fps, looks):
    """Times come rounded to 1e-6 s and a little late or early: a third of the looks of a camera of 15 a second was lost."""
    late = np.random.default_rng(0).normal(0.0, 5e-4, 150)
    for t in (np.round(7.0 + np.arange(150) / fps, 6), 7.0 + np.arange(150) / fps + late):
        assert abs(len(S._slots(t, ["none"] * 150, 15.0)) - looks) <= (fps != 15) * (fps != 15.03)


def test_frames_without_a_time_are_dropped_and_counted(recordings):
    name = recordings("a", _tour(), imu={"t_host": np.array([1.0, np.nan, 3.0]), "gyro": np.zeros((3, 3))})
    rd = calib_flow.RecordingReader(name)
    rd._t[[0, 40]] = np.nan
    s = S.scan_recording(name, SPEC)
    assert s.refused["no_time"] == 2 and len(s.good) + sum(s.refused.values()) == s.frames == 162
    assert s.imu["t_host"].tolist() == [1.0, 3.0] and s.imu_dropped == 1
    r = S.solve_sweep([s], SPEC, parts=["cameras"])
    assert r.ok and r.report["frames"]["refused"]["no_time"] == 2 and r.report["frames"]["imu_dropped"] == 1


def test_every_frame_is_accounted_for(recordings):
    poses = [_pose(.5, .5, 330, 10, 0)] * 4 + [_pose(1.6, .5, 330, 10, 0)] * 2 + [_pose(.5, .5, 330, 10, 90)] * 2
    s = S.scan_recording(recordings("a", poses, hidden=(3,)), SPEC, hz=S.LOOK_HZ / 2)
    assert len(s.good) + sum(s.refused.values()) == s.frames == 48
    assert s.refused["not_looked_at"] == 24 and s.refused["no_board"] >= 5 and set(s.refused) == set(S.REFUSED)


def test_blur_is_measured_and_speed_says_why(recordings):
    """A fast board is used while its corners are sharp (a short exposure); a smeared one is refused and called fast."""
    at = _pose(.3, .5, 330, 10, 0)
    slow = S.scan_recording(recordings("slow", [at], per_pose=40, drift=4.0), SPEC)  # 67 px/s
    sharp = S.scan_recording(recordings("sharp", [at], per_pose=40, drift=9.0), SPEC)  # 150 px/s
    smeared = S.scan_recording(recordings("smeared", [at], per_pose=40, drift=9.0, edge=4.4), SPEC)
    assert len(slow.good) == 40 and all(v.slow for v in slow.views) and 60 < np.median([v.speed_px_s for v in slow.views]) < 75
    assert len(sharp.good) == 40 and not any(v.slow for v in sharp.views)  # good for the cameras, not for the lasers
    assert smeared.refused["too_fast"] == 40


def test_a_board_lost_in_the_smear_is_called_fast_and_one_out_of_view_is_not(recordings):
    """In a really fast part the board is not even found in many pictures: that is not a board out of view."""
    at = _pose(.3, .5, 330, 10, 0)
    lost = [k for k in range(40) if k % 4 in (1, 2)]
    s = S.scan_recording(recordings("lost", [at], per_pose=40, drift=9.0, edge=5.0, hidden=lost), SPEC)
    assert s.refused["too_fast"] >= 38 and s.refused["no_board"] == 0  # the first and the last look have none beside them
    away = S.scan_recording(recordings("away", [at, _pose(3.0, .5, 330, 10, 0)], per_pose=40, drift=2.0), SPEC)
    assert away.refused["no_board"] == 40 and away.refused["too_fast"] == 0


def test_a_soft_picture_held_still_is_not_called_blurred(recordings):
    at = _pose(.3, .5, 330, 10, 0)
    soft = S.scan_recording(recordings("soft", [at], per_pose=40, edge=4.3), SPEC)  # as the owner's stereo-20261213-215423
    assert len(soft.good) == 40
    mixed = S.scan_recording(recordings("mixed", [at], per_pose=40, edge=[4.3] * 30 + [5.9] * 10), SPEC)
    assert mixed.refused["blurred"] == 10


def test_a_board_in_one_picture_only_says_so(recordings):
    s = S.scan_recording(recordings("edge", [_pose(1.2, .5, 260, 5, 0)]), SPEC)
    assert s.refused["one_picture_only"] + s.refused["too_few_corners"] == 6


def test_a_sliver_of_the_board_in_common_is_not_used():
    """Eight corners in two columns, seven of them in one, are not on one line, yet no board position can be told from them: one
    such view (imu-20261213-214900, frame 13594) threw the solve of 60 good ones off by centimetres."""
    v = _views([_pose(.5, .5, 330, 10, 0)])[0]
    two = np.array([i for i in v.il if i % 10 == 0] + [1])
    keep = np.isin(v.ir, two)
    sliver = S.SweepView(0, 0, 0, 0.0, "none", v.ul, v.il, v.ur[keep], v.ir[keep])
    assert S._shows(sliver, SPEC) == "too_few_corners" and S._shows(v, SPEC) is None


# --------------------------------------------------------------------------- 2. choosing
def test_the_choice_is_spread_and_the_same_every_time():
    poses = [_pose(.5, .5, 340, 4, 0)] * 80 + _tour()  # a long rest in the middle, then a tour of 27
    views = _views(poses)
    a, b = S.choose_views(views, 27, SIZE), S.choose_views(list(reversed(views)), 27, SIZE)
    assert [v.pos for v in a] == [v.pos for v in b]
    assert sum(v.pos >= 80 for v in a) >= 22  # the rest adds little and is hardly used
    assert S.missing_views(S.coverage(a, SIZE)) == []


def test_two_chosen_views_are_apart_in_time(recordings):
    s = S.scan_recording(recordings("a", _tour(), per_pose=10), SPEC)
    t = np.array([v.t for v in S.choose_views(s.good, 60, SIZE)])
    assert np.diff(t).min() >= S.MIN_GAP_S - 1e-9


# --------------------------------------------------------------------------- 4. judging
def test_the_judge_reads_rows_and_length_as_the_check_does(monkeypatch):
    monkeypatch.setattr(stereo_mod, "detect_charuco", lambda img, spec: img.corners)
    rd = _Reader("x", _tour(), per_pose=1, noise=0.2)
    c = TRUE.stereo
    off = StereoCalibration.build(SIZE, c.K1, c.D1, c.K2, c.D2, so3_exp(np.array([2e-3, 0, 0])) @ c.R, c.T * 1.01)
    theirs = stereo_mod.rectification_check(off, [(f.left, f.right) for f in (rd.frame(i) for i in range(len(rd)))], SPEC)
    views = _views(_tour(), noise=0.2)
    ours = S.judge_cameras(off, views, SPEC)
    assert ours["per_view"]["rows"] == pytest.approx([p["mean_abs_dv_px"] for p in theirs["per_pair"]], abs=1e-6)
    assert np.median(ours["per_view"]["length"]) == pytest.approx(theirs["scale_error_pct"], abs=1e-6)
    assert ours["rows_px"] > 1.0 and 0.8 < ours["length_worst_pct"] < 1.3
    own = S.judge_cameras(c, views, SPEC)
    assert 0.2 < own["fit_px"] < 0.3 and own["fit_px"] < ours["fit_px"] and own["length_worst_pct"] < 0.1


def test_a_wrong_focal_length_shows_in_depth_not_in_the_boards_length():
    c = TRUE.stereo
    K1, K2 = c.K1.copy(), c.K2.copy()
    for K in (K1, K2):
        K[0, 0] *= 1.01
        K[1, 1] *= 1.01
    long = S.judge_cameras(StereoCalibration.build(SIZE, K1, c.D1, K2, c.D2, c.R, c.T), _views(_tour(), noise=0.02), SPEC)
    assert abs(long["across_pct"]) < 0.25 and 0.7 < long["depth_pct"] < 1.6
    true = S.judge_cameras(c, _views(_tour(), noise=0.02), SPEC)
    assert abs(true["across_pct"]) < 0.05 and abs(true["depth_pct"]) < 0.1


def test_the_groups_are_whole_stretches(recordings):
    s = S.scan_recording(recordings("a", _tour(), per_pose=30), SPEC)
    of = S._groups([s])
    k = np.array([of(v)[0] for v in s.views])
    runs = np.flatnonzero(np.diff(k)) + 1
    assert set(k) == set(range(S.GROUPS)) and np.diff(runs).min() >= 4.5 * S.LOOK_HZ
    beside = np.array([of(v)[1] for v in s.views])
    assert beside[runs].all() and beside[runs - 1].all() and not beside[0]


# --------------------------------------------------------------------------- the whole, on made-up corners
def test_a_good_sweep_gives_the_true_cameras_and_misses_nothing(recordings):
    s = S.scan_recording(recordings("good", _tour()), SPEC)
    r = S.solve_sweep([s], SPEC, in_use=TRUE)
    assert r.missing == [] and r.ok, (r.missing, r.report["cameras"]["why"])
    c = r.calibration.stereo
    assert abs(c.K1[0, 0] / TRUE.stereo.K1[0, 0] - 1) < 2e-3 and abs(np.linalg.norm(c.T) / np.linalg.norm(TRUE.stereo.T) - 1) < 2e-3
    json.loads(json.dumps(r.report))  # plain numbers only
    assert len(r.report["cameras"]["against_in_use"]["worse"]) < len(S.COMPARED)  # against the truth itself
    assert r.report["cameras"]["groups"] == S.GROUPS and r.report["cameras"]["kept_out"]["length_worst_pct"] < 0.1
    again = S.solve_sweep([s], SPEC, in_use=None)  # the same numbers, whatever the calibration in use
    # to the last bits: the solver's sums depend on where numpy's arrays start in memory
    np.testing.assert_allclose(again.calibration.stereo.K1, c.K1, rtol=1e-9)
    np.testing.assert_allclose(again.calibration.stereo.T, c.T, rtol=1e-8)
    assert again.report["cameras"]["chosen"] == r.report["cameras"]["chosen"]


@pytest.mark.parametrize("case", ["side", "flat", "one_distance", "fast", "away"])
def test_a_bad_sweep_is_never_good_and_the_right_thing_is_named(recordings, case):
    kw, poses = {}, _tour()
    if case == "side":
        poses = _tour([(min(u, .4), v) for u, v in SPOTS])
    if case == "flat":
        poses = _tour(tilt=6.0)
    if case == "one_distance":
        poses = _tour(distances=(322, 326, 330))
    if case == "fast":
        kw = {"drift": 9.0, "edge": 5.0}
    if case == "away":
        poses = poses[:5] + [_pose(3.0, .5, 340, 5, 0)] * 20
    r = S.solve_sweep([S.scan_recording(recordings(case, poses, **kw), SPEC)], SPEC, in_use=TRUE)
    assert not r.ok and r.missing
    first, whats = r.missing[0], _whats(r.missing)
    if case == "side":
        assert first["what"] == "place" and first["where"][0] == 2, r.missing
    if case == "flat":
        assert whats[:4] == ["tilt"] * 4
    if case == "one_distance":
        assert {m["where"] for m in r.missing if m["what"] == "distance"} == {"near", "far"}
    if case == "fast":
        assert first["what"] == "slower"
    if case == "away":
        assert first["what"] == "board"


def test_the_main_cause_is_named_when_a_third_of_the_looks_is_lost_to_several():
    """The simulator's sweep at 500 px a second: 31 % smeared, 23 % without the board (lost in long smears), neither a third alone."""
    cov = S.coverage([], SIZE)
    first = [m["what"] for m in S.missing_views(cov, {"good": 272, "too_fast": 186, "no_board": 113, "one_picture_only": 13, "too_few_corners": 8})]
    assert first[0] == "slower" and "board" not in first
    assert S.missing_views(cov, {"good": 90, "too_fast": 6, "no_board": 4})[0]["what"] == "more"
    assert [m["what"] for m in S.missing_views(cov, {"good": 10, "too_fast": 40, "no_board": 50})][:2] == ["board", "slower"]


def test_more_seconds_fill_what_was_missing(recordings):
    half = S.scan_recording(recordings("half", _tour(distances=(235, 300)), per_pose=8), SPEC)
    r = S.solve_sweep([half], SPEC)
    assert not r.ok and {m["where"] for m in r.missing if m["what"] == "distance"} == {"far"}
    more = S.scan_recording(recordings("more", _tour(distances=(440,)), per_pose=8, t0=900.0, seed=1), SPEC)
    both = S.solve_sweep([half, more], SPEC)
    assert both.ok, (both.missing, both.report["cameras"]["why"])
    assert len(both.report["cameras"]["by_recording"]) == 2


@pytest.mark.parametrize("first", ["whole", "left side only"])
def test_a_sideways_turn_between_recordings_is_refused_as_moved(recordings, first):
    """The rows do not see a turn about the vertical axis; 0.1 deg reads the board 1.3 % long. The first recording may lack
    places (the ordinary "20 more seconds")."""
    a = S.scan_recording(recordings("a", _tour(SPOTS if first == "whole" else [(min(u, .4), v) for u, v in SPOTS]), noise=0.15), SPEC)
    b = S.scan_recording(recordings("b", _tour(), stereo=_bent(y=0.06), noise=0.15, seed=1, t0=900.0), SPEC)
    with pytest.raises(ValueError, match="moved against each other") as e:
        S.solve_sweep([a, b], SPEC)
    assert type(e.value).__name__ == "CamerasMoved"
    one = S.scan_recording(recordings("one", _tour()[:1], t0=1.0), SPEC)  # too little to be solved alone
    with pytest.raises(ValueError, match="moved against each other"):
        S.solve_sweep([one, a, b], SPEC)
    again = S.scan_recording(recordings("again", _tour(), noise=0.15, seed=2, t0=900.0), SPEC)
    S._moved_between([a, again], SPEC)  # a sound pair goes together


def test_recordings_that_do_not_go_together_are_refused(recordings):
    a = S.scan_recording(recordings("a", _tour()), SPEC)
    b = S.scan_recording(recordings("b", _tour(), meta={"board_scale": 0.97}), SPEC)
    a.meta["board_scale"] = 1.0
    with pytest.raises(ValueError, match="board print scale") as e:
        S.solve_sweep([a, b], SPEC)
    assert type(e.value) is ValueError  # another board: not "the cameras moved"
    a.meta.pop("board_scale")
    moved = S.scan_recording(recordings("moved", _tour(), stereo=_bent(x=0.115)), SPEC)
    with pytest.raises(ValueError, match="moved against each other"):
        S.solve_sweep([a, moved], SPEC)
    board = {"squares_x": 11, "squares_y": 8, "square_mm": 19.4, "marker_mm": 15.0}
    with pytest.raises(ValueError, match="another board"):
        S.solve_sweep([S.scan_recording(recordings("other", _tour(), meta={"board": board}), SPEC)], SPEC)


def test_what_a_recording_does_not_say_is_no_disagreement():
    """Only the Lasers step writes the laser set: its recordings and the Cameras step's go together."""
    def scan(**meta):
        return S.SweepScan("x", SIZE, meta, [], {}, 0, {}, 0.0)

    cam = {"index": 1, "swap_lr": False}
    four = ["vertical", "horizontal", "vertical_2", "horizontal_2"]
    S.check_same_setup([scan(camera=cam), scan(lasers=four, camera=cam), scan(lasers=four)])
    with pytest.raises(ValueError, match="laser set"):
        S.check_same_setup([scan(), scan(lasers=four), scan(lasers=four[:2])])
    with pytest.raises(ValueError, match="different cameras"):
        S.check_same_setup([scan(), scan(camera=cam), scan(camera={**cam, "swap_lr": True})])


def test_a_recording_without_the_board_is_a_result_not_an_error(recordings):
    s = S.scan_recording(recordings("empty", [_pose(3.0, .5, 340, 5, 0)] * 10), SPEC)
    r = S.solve_sweep([s], SPEC)
    assert r.calibration is None and not r.ok and r.missing[0]["what"] == "board"


def test_an_unknown_part_is_refused_at_once(recordings, monkeypatch):
    s = S.scan_recording(recordings("a", _tour()[:4]), SPEC)
    monkeypatch.setattr(S, "_solve", lambda *a: pytest.fail("solved first"))
    with pytest.raises(ValueError, match="unknown part.*laser"):
        S.solve_sweep([s], SPEC, parts=("cameras", "laser"))


# --------------------------------------------------------------------------- never good when it is not, and always something to do
@pytest.mark.parametrize("turn", [0.05, 0.10])
def test_cameras_that_moved_while_recording_are_not_good(recordings, turn):
    """Every group of the judge holds both states: 0.05 deg sideways at half time was called good, 0.6 % wrong before it."""
    s = S.scan_recording(recordings("jump", _tour(), noise=0.15, per_pose=8, later=_bent(y=turn)), SPEC)
    r = S.solve_sweep([s], SPEC)
    c = r.report["cameras"]
    assert not r.ok and "moved_during" in c["why"] and c["quarters"][0]["range_pct"] > S.QUARTERS_PCT, c["why"]
    assert r.missing[0]["what"] == "again" and "moved_during" in r.missing[0]["why"] and r.missing[0]["recordings"] == [0]


def test_cameras_worse_than_those_in_use_in_every_number_are_not_good(recordings, monkeypatch):
    s = S.scan_recording(recordings("a", _tour(), noise=0.05), SPEC)
    solve = S._solve
    monkeypatch.setattr(S, "_solve", lambda *a: (_bent(x=0.012, y=0.015), solve(*a)[1]))  # a little off, every limit kept
    r = S.solve_sweep([s], SPEC, in_use=TRUE)
    c = r.report["cameras"]
    assert c["why"] == ["worse_than_in_use"] and c["against_in_use"]["worse"] == list(S.COMPARED), (c["why"], c["against_in_use"])
    assert not r.ok and [(m["what"], m["why"]) for m in r.missing] == [("again", ["worse_than_in_use"])]


def test_a_difference_inside_the_scatter_is_not_worse():
    def judged(fit, rows, seed):
        n = 40
        x = np.random.default_rng(seed).normal(0, 1, (2, n))
        per = {"fit": fit + 0.01 * x[0], "rows": rows + 0.01 * x[1], "dv": np.zeros(n), "length": np.full(n, 0.1),
               "distance": np.full(n, 330.0), "tilt": np.zeros(n)}
        return S._summary(per, np.zeros((2, 2)), np.zeros(2), 0)

    old = [judged(0.20, 0.10, k) for k in range(4)]
    out = S.compare_cameras([judged(f, 0.13, k) for f, k in zip((0.23, 0.18, 0.22, 0.18), range(4))], old)
    assert out["worse"] == ["rows_px"], out  # the fit: now better, now worse
    assert out["new"]["fit_px"] > out["in_use"]["fit_px"] and out["scatter"]["fit_px"] > 0.005


def test_every_limit_is_named_and_every_fault_has_an_answer():
    calib, turned = TRUE.stereo, StereoCalibration.build(SIZE, *[x for _ in range(2) for x in (TRUE.stereo.K1, np.zeros(5))], np.eye(3), np.array([60.0, 0, 0]))
    good = {"calib": calib, "solved": {"quality_ok": True}, "solves": S.GROUPS, "bars": {"fx_left": 1.0, "baseline_mm": 0.01},
            "judged": {"views": 40, "fit_px": 0.2, "rows_mean_px": 0.1, "length_worst_pct": 0.1},
            "numbers": {"fx_left": 1000.0, "baseline_mm": 60.0}, "quarters": [{"recording": 0, "range_pct": 0.1}], "against": None}
    bad = {"swapped": {"calib": turned}, "solve": {"solved": {"quality_ok": False}},
           "fit": {"judged": {**good["judged"], "fit_px": 0.5}}, "rows": {"judged": {**good["judged"], "rows_mean_px": 0.3}},
           "length": {"judged": {**good["judged"], "length_worst_pct": 0.5}}, "loose": {"bars": {"fx_left": 5.0}},
           "moved_during": {"quarters": [{"recording": 0, "range_pct": 0.0}, {"recording": 1, "range_pct": 0.3}]},
           "worse_than_in_use": {"against": {"worse": list(S.COMPARED)}}, "not_judged": {"solves": S.GROUPS - 1}}
    assert S._camera_faults(**good) == [] and S._camera_advice([], [], good["quarters"], 60) == []
    for name, change in bad.items():
        why = S._camera_faults(**{**good, **change})
        assert why == [name]
        said = S._camera_advice(why, [], change.get("quarters", good["quarters"]), 60)
        assert [m["what"] for m in said] == (["more"] if name in ("loose", "not_judged") else ["again"]), name
        tilt = {"part": "cameras", "what": "tilt"}  # when views are missing too, these come first, but for what they never mend
        assert (S._camera_advice(why, [tilt], change.get("quarters", good["quarters"]), 60)[0] == tilt) == (name not in ("swapped", "moved_during"))
    assert S._camera_faults(**{**good, "judged": {**good["judged"], "length_worst_pct": None}}) == ["not_judged"]
    assert S._camera_advice(["moved_during"], [], bad["moved_during"]["quarters"], 60)[0]["recordings"] == [1]
    for part in ("rms", "depth", "not_judged", "not_on_margin", "kept_out", "cannot_measure"):
        assert S._laser_advice("vertical", [part]), part


def test_the_judge_never_sees_a_view_its_solve_used_nor_one_beside_it(recordings, monkeypatch):
    made, judged = {}, []
    solve, judge = S._solve, S.judge_cameras

    def spy_solve(scans, views, spec):
        c, rep = solve(scans, views, spec)
        made[id(c)] = (c, [v.t for v in views])
        return c, rep

    monkeypatch.setattr(S, "_solve", spy_solve)
    monkeypatch.setattr(S, "judge_cameras", lambda c, views, spec: judged.append((id(c), [v.t for v in views])) or judge(c, views, spec))
    s = S.scan_recording(recordings("a", _tour(), per_pose=9), SPEC)
    r = S.solve_sweep([s], SPEC)
    groups = [(made[c][1], t) for c, t in judged if c in made and made[c][0] is not r.calibration.stereo]
    assert len(groups) == S.GROUPS and sum(len(t) for _, t in groups) >= 100
    for used, kept in groups:
        assert np.abs(np.subtract.outer(used, kept)).min() >= S.BESIDE_S - 1e-6


def test_swapped_pictures_are_never_good(recordings):
    s = S.scan_recording(recordings("swapped", _tour()), SPEC)
    rd = calib_flow.RecordingReader("swapped")
    rd.corners = [[b, a] for a, b in rd.corners]
    r = S.solve_sweep([S.scan_recording("swapped", SPEC)], SPEC)
    assert s.good and not r.ok and "swapped" in r.report["cameras"]["why"] and r.missing[0]["why"] == ["swapped"]


def test_a_calibration_of_another_picture_size_is_not_compared_and_that_is_said(recordings):
    s = S.scan_recording(recordings("a", _tour()), SPEC)
    r = S.solve_sweep([s], SPEC, in_use=nominal_calibration((640, 400), realistic=True))
    assert r.ok and "in_use" not in r.report["cameras"]
    assert r.report["in_use"] == {"compared": False, "why": "picture_size", "in_use": [640, 400], "recorded": [1280, 800]}


# --------------------------------------------------------------------------- the light the cameras are made of
def test_a_few_unlit_looks_of_one_place_do_not_beat_a_whole_lit_tour(recordings):
    """The lasers came on after 2 s of rest: cameras from 30 unlit looks of one place lacked nearly everything, for ever."""
    rest = [_pose(.5, .5, 340, 5, 0)] * 5
    s = S.scan_recording(recordings("late", rest + _tour(), lights=["dark"] * 30 + ["lasers"] * 162), SPEC)
    r = S.solve_sweep([s], SPEC, parts=["cameras"])
    assert r.ok and r.report["cameras"]["unlit_only"] is False, r.missing


def test_unlit_looks_that_lack_nothing_make_the_cameras_alone(recordings):
    s = S.scan_recording(recordings("both", _tour(), per_pose=8, lights=["dark", "lasers"] * 108), SPEC)
    r = S.solve_sweep([s], SPEC, parts=["cameras"])
    assert r.ok and r.report["cameras"]["unlit_only"] and {i % 2 for _, i in r.report["cameras"]["chosen"]} == {0}


def test_a_place_only_the_right_picture_lacks_is_named():
    views = _views(_tour())
    for v in views:
        keep = v.ur[:, 0] < 850
        v.ur, v.ir = v.ur[keep], v.ir[keep]
    m = S.missing_views(S.coverage(views, SIZE))
    assert m and {(x["what"], x["picture"], x["where"][0]) for x in m} == {("place", "right", 2)}


# --------------------------------------------------------------------------- the lasers, on made-up lines
PLANES = {n: TRUE.lasers[n] for n in ("vertical", "horizontal")}


def _lines(reader, noise=0.0, stray=(), skew=0.0, planes=PLANES):
    """``reader.observe``: where the sheets cross the board's page, as the extraction would find them. ``stray``: these of the
    views show the vertical line 25 px beside and turned (a reflection); ``skew``: mm each view's sheet is off, now one way, now the other."""
    page = charuco_page_layout(SPEC, "letter")

    def observe(calib, spec, *, names, paper, positions):
        rng, K = np.random.default_rng(5), calib.stereo.K_rect
        obs, rows = [], []
        for j, pos in enumerate(positions):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = calib.stereo.R1 @ reader.poses[pos][:3, :3], calib.stereo.R1 @ reader.poses[pos][:3, 3]
            uv = {}
            for n, plane in planes.items():
                # on the board's plane the sheet is a x + b y + c = 0
                a, b, c = plane.normal @ T[:3, 0], plane.normal @ T[:3, 1], plane.normal @ T[:3, 3] + plane.d + skew * (-1) ** (j // 3)
                s = np.linspace(-200.0, 400.0, 1200)
                xy = np.stack([-(c + b * s) / a, s], 1) if abs(a) > abs(b) else np.stack([s, -(c + a * s) / b], 1)
                P = np.column_stack([xy, np.zeros(len(xy))]) @ T[:3, :3].T + T[:3, 3]
                q = P[:, :2] / P[:, 2:] * K[0, 0] + K[:2, 2] + rng.normal(0.0, 0.05 + noise, (len(P), 2))
                if n == "vertical" and j in stray:
                    q = (q - q.mean(0)) @ np.array([[.97, -.24], [.24, .97]]) + q.mean(0) + [25.0, 0.0]
                uv[n] = q[(q > 0).all(1) & (q < SIZE).all(1)]
            centre = T[:3, :3] @ HALF + T[:3, 3]
            obs.append(lpn.LaserBoardObservation(T, np.zeros((4, 2)), uv, 70, 0.1, "margin", page, 5.0, distance_mm=float(np.linalg.norm(centre)),
                                                 baseline_mm=float(calib.stereo.baseline)))
            rows.append({"index": int(reader.indices[pos]), "board": True, "points": {}})
        return obs, rows, K

    return observe


def _lit(recordings, name="lit", poses=None, drift=0.6, per_pose=8, t0=100.0, **kw):
    poses = _tour() if poses is None else poses
    n = per_pose * len(poses)
    recordings(name, poses, per_pose=per_pose, drift=drift, t0=t0, lights=["dark", "lasers"] * (n // 2), meta={"lasers": list(PLANES)})
    rd = calib_flow.RecordingReader(name)
    rd.observe = _lines(rd, **kw)
    return S.scan_recording(name, SPEC)


def test_lasers_from_a_good_sweep_and_the_rows_that_judge_them(recordings):
    r = S.solve_sweep([_lit(recordings)], SPEC, in_use=TRUE)
    e = r.report["lasers"]
    assert r.ok and e["stray_views"] == {} and max(k["median_abs_mm"] for k in e["kept_out"].values()) < 0.05, (e["why"], r.missing)
    assert set(e["in_use"]) == set(PLANES) and e["worse_than_in_use"] == []  # the truth is better, but not by more than the scatter


def test_lasers_moved_too_fast_say_so_first(recordings, monkeypatch):
    """Sharp corners at 150 px a second make the cameras, but no look is slow enough for a laser: that was never said."""
    s = _lit(recordings, drift=9.0)
    assert len(s.good) == len(s.views)
    side = _lit(recordings, "side", _tour([(min(u, .4), v) for u, v in SPOTS]), drift=9.0)
    m = S.solve_sweep([side], SPEC).missing
    assert (m[0]["part"], m[0]["what"]) == ("lasers", "slower") and any(x["part"] == "cameras" for x in m)
    monkeypatch.setattr(S, "_cameras", lambda scans, *a: (TRUE.stereo, {"present": True, "ok": True, "why": []}, [], S._groups(scans)))
    r = S.solve_sweep([s], SPEC)  # the cameras lack nothing
    assert (r.missing[0]["part"], r.missing[0]["what"]) == ("lasers", "slower") and r.missing[0]["have"] > 0.9 and not r.ok
    assert r.report["lasers"]["chosen"] == []  # and they are not used


def test_a_laser_seen_at_one_distance_only_asks_for_the_others(recordings, true_cameras):
    poses = _tour([(.45, .5), (.55, .5), (.5, .45), (.5, .55)], distances=(290, 310, 330))
    r = S.solve_sweep([_lit(recordings, poses=poses)], SPEC)
    assert not r.ok and {(m["where"], m["distance"]) for m in r.missing} == {(n, d) for n in PLANES for d in ("near", "far")}
    # near and middle seen, all of it fits: still nothing is known from 360 mm on
    r = S.solve_sweep([_lit(recordings, "two", _tour(distances=(235, 262, 290)))], SPEC)
    assert not r.ok and r.report["lasers"]["why"] == ["missing"], r.report["lasers"]["why"]
    assert {(m["where"], m["distance"]) for m in r.missing} == {(n, "far") for n in PLANES}


def test_mostly_fast_lasers_ask_for_slower_before_what_they_lack(recordings, true_cameras):
    s = _lit(recordings, poses=_tour(distances=(235, 262, 290)))
    lit = [v for v in s.views if v.light != "none"]
    for k, v in enumerate(lit):
        v.slow = k % 5 < 2  # enough for the planes, but most of it was too fast
    r = S.solve_sweep([s], SPEC)
    assert set(r.calibration.lasers) == set(PLANES)
    assert [(m["what"], m.get("distance")) for m in r.missing] == [("slower", None), ("laser", "far"), ("laser", "far")]


def test_a_laser_that_cannot_measure_or_missed_the_margin_is_told(recordings, true_cameras, monkeypatch):
    fit = calib_flow.lasers_from_recording

    def told(*a, **k):
        planes, rep = fit(*a, **k)
        rep["lasers"]["vertical"]["sheet"] = {"measures": "cannot"}
        rep["region_used"]["horizontal"] = "both"
        return planes, rep

    monkeypatch.setattr(calib_flow, "lasers_from_recording", told)
    r = S.solve_sweep([_lit(recordings)], SPEC)
    assert not r.ok and r.report["lasers"]["why"] == ["vertical: cannot_measure", "horizontal: not_on_margin", "missing"]
    assert {(m["what"], m["where"]) for m in r.missing} == {("again", "vertical"), ("laser", "horizontal")}


def test_a_few_stray_laser_views_are_left_out_and_counted(recordings, true_cameras):
    """One reflection among 60 views marked the laser for good; more pictures could not push it out."""
    r = S.solve_sweep([_lit(recordings, stray=range(28, 33))], SPEC)
    e = r.report["lasers"]
    assert r.ok and list(e["stray_views"]) == ["vertical"], (e["why"], r.missing)  # those of the five that show the line
    assert 1 <= e["stray_views"]["vertical"]["left_out"] < lpn.CHECK_VIEWS_OFF_SHARE * e["stray_views"]["vertical"]["of"]
    n = len(e["chosen"])
    r = S.solve_sweep([_lit(recordings, stray=range(0, n, 3))], SPEC)  # a third of them: the views disagree
    assert not r.ok and r.report["lasers"]["stray_views"] == {} and [m["what"] for m in r.missing] == ["again"]
    assert r.missing[0]["where"] == "vertical" and "views_disagree" in r.missing[0]["why"]


def test_a_stray_line_is_told_from_its_familys_other_line():
    sheets = {"vertical": LaserPlane("vertical", np.array([1.0, 0, 0]), -40.0), "vertical_2": LaserPlane("vertical_2", np.array([1.0, 0, 0]), 40.0),
              "horizontal": LaserPlane("horizontal", np.array([0, 1.0, 0]), 0.0)}
    K, T = TRUE.stereo.K_rect, make_se3(np.eye(3), np.array([0, 0, 300.0]))
    y = np.linspace(-30, 30, 20)
    P = np.concatenate([np.stack([np.full(20, x), y, np.full(20, 300.0)], 1) for x in (36.0, -40.0)])
    uv = {"vertical": S._pixels(P, K), "horizontal": S._pixels(P[:, [1, 0, 2]], K)}
    o = lpn.LaserBoardObservation(T, np.zeros((4, 2)), uv, 70, 0.1, "margin", None, 5.0)
    left = S._without(o, K, sheets, "vertical")
    np.testing.assert_array_equal(left.line_uv["vertical"], uv["vertical"][20:])
    assert len(left.line_uv["horizontal"]) == 40 and len(o.line_uv["vertical"]) == 40


def test_lasers_whose_views_do_not_agree_are_not_good(recordings, true_cameras):
    r = S.solve_sweep([_lit(recordings, skew=0.18)], SPEC)
    e = r.report["lasers"]
    assert not r.ok and "vertical: kept_out" in e["why"] and all(m["what"] == "again" for m in r.missing) and r.missing, (e["why"], r.missing)


# --------------------------------------------------------------------------- the motion sensor
def _turned(recordings, t0: float, t1: float):
    """The simulator's motion sensor exercise (still to 2.5 s, turning to 27.5 s) between ``t0`` and ``t1``, after a sweep that
    solves the cameras: the scan and the simulated scanner."""
    from ohs.sim.board_camera import SimBoardCamera

    cam = SimBoardCamera("imu", realtime=False)
    offset = float(cam.true_calibration.imu.time_offset)
    tour = _tour()
    n = 6 * len(tour)
    start = 100.0 + n / S.LOOK_HZ + 1.0  # the exercise's camera time 0
    a = cam._synthesize_imu()
    keep = (a["t_host"] + offset >= t0) & (a["t_host"] + offset <= t1)
    imu = {k: v[keep] for k, v in a.items()}
    imu["t_host"] = imu["t_host"] + start
    t = np.arange(t0, t1, 1.0 / S.LOOK_HZ)
    name = recordings("turned", tour, imu=imu, noise=0.05)
    rd = calib_flow.RecordingReader(name)
    more = _Reader("more", [cam.pose_at(x) for x in t], per_pose=1, seed=4)
    rd.corners += more.corners
    rd.edges = np.full(len(rd.corners), 2.0)
    rd._t = np.concatenate([rd._t, start + t])
    return S.scan_recording(name, SPEC), cam


def test_the_motion_sensor_is_solved_from_the_part_that_turns(recordings):
    s, cam = _turned(recordings, 0.0, 27.5)
    r = S.solve_sweep([s], SPEC)
    imu, rep = r.calibration.imu, r.report["imu"]
    assert rep["ok"] and rep["solve"]["bias_source"] == "static" and rep["kept_out"]["median_residual_deg"] < 0.05, rep["why"]
    assert 20 < rep["turning_s"] < 27 and [m for m in r.missing if m["part"] == "imu"] == []
    c, t = r.calibration.stereo, cam.true_calibration
    off = rotation_angle_deg((c.R1.T @ imu.R_ci).T @ (t.stereo.R1.T @ t.imu.R_ci))
    assert off < 0.1 and abs(imu.time_offset - t.imu.time_offset) < 1e-3


def test_never_still_is_no_complaint_when_the_turning_tells_the_reading_at_rest(recordings, true_cameras, monkeypatch):
    s, _ = _turned(recordings, 3.0, 19.0)  # held in the hand all the time, as in all seven real recordings
    r = S.solve_sweep([s], SPEC)
    assert r.report["imu"]["ok"] and r.report["imu"]["solve"]["bias_source"] == "joint" and r.missing == []
    # ... and one when it leaves it loose
    solve, n = S.calibrate_imu_camera, iter(range(100))

    def loose(*a):
        imu, rep = solve(*a)
        imu.gyro_bias = imu.gyro_bias + 0.02 * (-1) ** next(n)
        return imu, rep

    monkeypatch.setattr(S, "calibrate_imu_camera", loose)
    m = S.solve_sweep([s], SPEC).missing
    assert m[0] == {"part": "imu", "what": "still"}


def test_a_sweep_without_turning_asks_for_it(recordings, true_cameras):
    s, _ = _turned(recordings, 0.0, 4.5)
    r = S.solve_sweep([s], SPEC)
    assert r.report["cameras"]["ok"] and not r.ok and r.calibration.imu is None
    assert [(m["part"], m["what"]) for m in r.missing] == [("imu", "turning")]


def _spun(recordings, name, axis, secs, tour=(), t0=100.0, seed=0):
    """After the ``tour``, turning about one camera axis; the motion sensor reads it 12 ms early, turned, with an offset."""
    rng, dt = np.random.default_rng(seed), 1 / 400
    tt = np.arange(int((secs + 0.8) / dt)) * dt - 0.4
    rate = 0.35 * 2 * np.pi * 0.35 * np.cos(2 * np.pi * 0.35 * tt) * ((tt > 0) & (tt < secs))
    e = np.eye(3)["xyz".index(axis)]
    angle = (np.cumsum(rate) - rate / 2) * dt
    poses = []
    for t in np.arange(0.0, secs, 1.0 / S.LOOK_HZ):
        R = so3_exp(np.array([0.35, 0, 0])) @ so3_exp(e * np.interp(t, tt, angle))
        poses.append(make_se3(R.T, np.array([0, 0, 340.0]) - R.T @ HALF))
    recordings(name, list(tour) or poses, per_pose=6 if tour else 1, t0=t0, seed=seed)
    rd = calib_flow.RecordingReader(name)
    start = t0
    if tour:
        start = t0 + len(rd) / S.LOOK_HZ + 1.0
        rd.corners += _Reader("x", poses, per_pose=1, seed=seed + 7).corners
        rd._t = np.concatenate([rd._t, start + np.arange(len(poses)) / S.LOOK_HZ])
        rd.edges = np.full(len(rd._t), 2.0)
    gyro = rate[:, None] * (e @ so3_exp(np.array([0.3, -0.2, 0.5])))[None] + [0.02, -0.015, 0.01] + rng.normal(0, 0.003, (len(tt), 3))
    rd.imu = {"t_host": start + tt - 0.012, "t_device": tt, "gyro": gyro, "accel": np.zeros_like(gyro)}
    return S.scan_recording(name, SPEC)


def test_the_turning_one_recording_lacks_the_next_one_brings(recordings, true_cameras):
    """What was asked for used to be recorded and ignored: only the recording that turned most was read."""
    one = _spun(recordings, "one", "y", 12, _tour())
    r = S.solve_sweep([one], SPEC)
    asked = [m for m in r.missing if m["what"] == "turning"]
    assert not r.ok and [m["where"] for m in asked] in (["x"], ["z"]) and asked[0]["have"] < asked[0]["want"], r.missing
    two = _spun(recordings, "two", asked[0]["where"], 12, t0=5.0, seed=1)  # its own clock, earlier than the first
    r = S.solve_sweep([one, two], SPEC)
    assert r.ok and r.report["imu"]["samples"] == [len(s.imu["t_host"]) for s in (one, two)], (r.missing, r.report["imu"])
    assert abs(r.calibration.imu.time_offset - 0.012) < 1e-3
    np.testing.assert_allclose(r.calibration.imu.gyro_bias, [0.02, -0.015, 0.01], atol=1e-3)
    short = [_spun(recordings, f"s{k}", a, 4, _tour() if k == 0 else (), t0=100.0 * k, seed=k) for k, a in enumerate("yzx")]
    assert [m for m in S.solve_sweep(short, SPEC).missing if m["what"] == "turning"] == []  # 4 + 4 + 4 s are more than 5


def test_a_sensor_that_disagrees_with_the_board_is_not_good_and_no_turning_is_asked(recordings, true_cameras, monkeypatch):
    s, _ = _turned(recordings, 0.0, 20.0)
    for v in s.views[162:]:
        v.refused = "too_fast"  # the turning, as people do it
    s.refused["too_fast"] = 300
    check = calib_flow._imu_check
    monkeypatch.setattr(calib_flow, "_imu_check", lambda *a: {**check(*a), "median_residual_deg": calib_flow.IMU_CHECK_OK_DEG})
    r = S.solve_sweep([s], SPEC)
    assert not r.ok and r.report["imu"]["why"] == ["kept_out", "missing"]
    assert [(m["what"], m["why"]) for m in r.missing] == [("again", ["kept_out"])]  # not "have 17 s, want 5 s"


def test_slower_is_not_asked_before_turning(recordings, true_cameras):
    s = _spun(recordings, "fast", "y", 12, _tour())
    for v in s.views[162:]:
        v.refused = "too_fast"
    s.refused["too_fast"] = 180
    assert [(m["part"], m["what"]) for m in S.solve_sweep([s], SPEC).missing] == [("imu", "turning")]


def test_a_silent_motion_sensor_is_said_and_not_good_when_asked_for(recordings, true_cameras):
    s = S.scan_recording(recordings("silent", _tour()), SPEC)
    r = S.solve_sweep([s], SPEC)
    assert r.ok and r.report["imu"] == {"present": False, "why": ["no_samples"]}
    r = S.solve_sweep([s], SPEC, parts=("cameras", "imu"))
    assert not r.ok and r.missing == [{"part": "imu", "what": "sensor", "have": 0, "want": 200}]
    s.imu = {"t_host": 100 + np.arange(150) / 400, "t_device": np.zeros(150), "gyro": np.zeros((150, 3)), "accel": np.zeros((150, 3))}
    r = S.solve_sweep([s], SPEC)  # it gave some and stopped
    assert not r.ok and r.missing == [{"part": "imu", "what": "sensor", "have": 150, "want": 200}]


# --------------------------------------------------------------------------- with pictures: the lasers
@pytest.mark.slow
def test_the_lasers_are_solved_with_the_new_cameras_and_the_rest_is_said(tmp_path, monkeypatch):
    from dataclasses import asdict

    from ohs.io.recording import RecordingWriter
    from ohs.server.calib_results import _plane_errors
    from ohs.sim.board_camera import SimBoardCamera

    cam = SimBoardCamera("lasers", fps=15.0, realtime=False, lasers=4, dwell_s=1.0, move_s=0.7)
    names = list(cam.laser_names)
    n = int(cam.period_s * cam.fps)
    with RecordingWriter(tmp_path / "rec", png_compression=1, kinds=True, board=asdict(cam.spec), paper="letter", lasers=names,
                         emitters=[100.0, 100.0, 0.0], image_size=[1280, 800]) as w:
        for k in range(n):
            w.write_frame(cam.frame_at(k / cam.fps, k), kind="lasers")
    s = S.scan_recording(tmp_path / "rec", cam.spec)
    assert sum(v.slow is False for v in s.views) > 10 and len(s.good) > 60 and {v.light for v in s.views} == {"lasers"}
    asked = []  # the lasers each group solve of the judge was asked for
    fit = S.lpn.fit_laser_planes
    monkeypatch.setattr(S.lpn, "fit_laser_planes", lambda obs, K, names, region: asked.append(names) or fit(obs, K, names=names, region=region))
    r = S.solve_sweep([s], cam.spec, in_use=cam.true_calibration)
    assert not r.ok  # eight poses do not reach the corners
    assert {m["what"] for m in r.missing if m["part"] == "cameras"} >= {"place"}
    assert set(r.calibration.lasers) == set(names)
    t = cam.true_calibration
    e = _plane_errors(r.calibration.lasers, t.lasers, r.calibration.stereo.R1, t.stereo.R1, t.stereo.K_rect, (1280, 800))
    assert max(x["point_err_median_mm"] for x in e.values()) < 0.25, e
    # the groups judge the sheets, not the telling apart of two lines of a family (a sound sweep was called 9 mm off for that)
    assert asked and all(len(n) == 1 for n in asked)
    assert max(k["median_abs_mm"] for k in r.report["lasers"]["kept_out"].values()) < S.LASER_FIT_MM, r.report["lasers"]["kept_out"]
    assert set(r.report["lasers"]["kept_out"]) == set(names) and set(r.report["lasers"]["in_use"]) == set(names)
