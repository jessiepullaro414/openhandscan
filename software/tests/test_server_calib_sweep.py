"""The "record and move" calibration's server part (ohs.server.calib_sweep_session, _live, _result).

It lights Class 3R lasers while a person moves, so its guards are tested on the rig of test_server_calib_focus.py (a real
Studio, the real firmware behind an in-memory port, a camera that draws what the board lights): every laser off at every end and
at every fault, in every state; no picture recorded under the wrong light; one sentence with a way on. What the person is told
is tested against the engine's own source (every ``what``, ``where`` and ``why`` has words) and against a scanner really tilted
and moved over a board. The solve is replaced by made-up results here, except in the slow test at the end (a simulated session).
"""
from __future__ import annotations

import ast
import contextlib
import itertools
import threading
import time
from collections import Counter
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("open3d")

from test_server_calib_focus import LASERS4, LitCamera, Rig, lit_lasers  # noqa: E402
from test_server_trigger_aim import _wait, sim_rec  # noqa: E402, F401 - sim_rec: the rig's recording (a fixture)

from ohs.app import calib_sweep as S  # noqa: E402
from ohs.calib import laser_planes as lpn  # noqa: E402
from ohs.calib.board import CharucoSpec  # noqa: E402
from ohs.geometry import invert_se3, make_se3, so3_exp  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.server import calib_focus, calib_guide, calibration  # noqa: E402
from ohs.server import calib_sweep_live as L  # noqa: E402
from ohs.server import calib_sweep_session as W  # noqa: E402
from ohs.server.protocol import ApiError, sentence  # noqa: E402
from ohs.sim.nominal import nominal_calibration  # noqa: E402
from ohs.types import ScannerCalibration, StereoFrame  # noqa: E402

SPEC = CharucoSpec()


# --------------------------------------------------------------------------- the words
def _engine_says() -> tuple[set[str], dict[str, set[str]]]:
    """Every ``what`` and every reason (``why``, per part) in the engine's source."""
    tree = ast.parse(Path(S.__file__).read_text(encoding="utf-8"))
    whats, whys = set(), {"cameras": set(), "lasers": set(), "imu": set()}
    of = {"_camera_faults": "cameras", "_cameras": "cameras", "_camera_advice": "cameras", "_lasers": "lasers", "_laser_advice": "lasers",
          "_imu": "imu"}

    def strings(node: ast.AST) -> set[str]:
        return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}

    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for n in ast.walk(fn):
            if isinstance(n, ast.Dict):
                for k, v in zip(n.keys, n.values):
                    if isinstance(k, ast.Constant) and k.value == "what":
                        whats |= strings(v)
            part = of.get(fn.name)
            if part and isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append" and n.args \
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and n.args[0].value != "missing":
                whys[part].add(n.args[0].value)
            if part and isinstance(n, ast.keyword) and n.arg == "why":
                whys[part] |= {s for s in strings(n.value) if s != "missing"}
    causes = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_hindered")
    whats |= {s for n in ast.walk(causes) if isinstance(n, ast.Tuple) for s in strings(n)} & {"board", "slower"}
    checks = ast.parse(Path(lpn.__file__).read_text(encoding="utf-8"))
    fit = next(n for n in ast.walk(checks) if isinstance(n, ast.FunctionDef) and n.name == "fit_checks")
    whys["lasers"] |= {n.args[0].value for n in ast.walk(fit) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr == "append" and n.args and isinstance(n.args[0], ast.Constant)}
    return whats, whys


ENTRIES = (
    [{"part": p, "what": w} for p in ("cameras", "lasers") for w in ("slower", "board")]
    + [{"part": "imu", "what": w} for w in ("board", "sensor", "still")] + [{"part": "cameras", "what": "more", "want": None}]
    + [{"part": "cameras", "what": "tilt", "where": w} for w in S.TILTS]
    + [{"part": "cameras", "what": "distance", "where": w} for w in S.DISTANCES]
    + [{"part": "cameras", "what": "place", "where": [c, r], "picture": p} for c in range(3) for r in range(3) for p in ("left", "right")]
    + [{"part": "lasers", "what": "laser", "where": n, "distance": d} for n in LASERS4 for d in (*S.DISTANCES, None)]
    + [{"part": "imu", "what": "turning", "where": a} for a in (None, "x", "y", "z")]
    + [{"part": "cameras", "what": "lighting", "where": w} for w in ("dark", "bright")]  # the live part's own
)


def test_everything_the_engine_can_miss_has_a_sentence_for_a_person():
    whats, whys = _engine_says()
    assert whats >= {"again", "tilt", "place", "laser", "turning"} and whys["cameras"] >= {"swapped", "moved_during", "rows"}, (whats, whys)
    assert whats <= {e["what"] for e in ENTRIES} | {"again"}, "a new kind of missing thing: give it words, and add it here"
    quiet = {"cameras": {"loose", "not_judged"}, "lasers": {"not_judged", "depth", "not_on_margin", "not_solved"},
             "imu": {"no_samples", "not_judged"}}  # these ask for more, never "again" (calib_sweep's advice)
    entries = list(ENTRIES)
    for part, all_ in whys.items():
        known = {w for ws, _ in L.AGAIN_WORDS[part] for w in ws}
        assert all_ - quiet[part] <= known, (part, all_ - quiet[part] - known)
        entries += [{"part": part, "what": "again", "why": [w], "where": "vertical_2" if part == "lasers" else None} for w in sorted(known)]
        for w in sorted(known - set(L.NOT_ANEW)):  # a second time in one session: never another recording
            t = L.again_twice({"part": part, "what": "again", "why": [w], "where": "vertical" if part == "lasers" else None})
            assert not any(x in t for x in ("Record", "record a ", "recorded anew")) and (t.endswith(L.TWICE_WORDS[part]) or w == "worse_than_in_use"), t
    for e, turned in itertools.product(entries, (False, True)):
        t = L.words(e, turned)
        assert t[0].isupper() and t.endswith(".") and sentence(t) == t and "None" not in t and "{" not in t and "_" not in t, (e, t)
        assert L.hint_message(e, turned)["text"] == t
    with pytest.raises(ValueError):
        L.words({"part": "cameras", "what": "something new"})


def test_the_cameras_having_moved_is_not_claimed():
    """A bent board gives the same numbers (FIX1): both causes are named, neither as the one."""
    t = L.words({"part": "cameras", "what": "again", "why": ["moved_during", "rows"], "recordings": [0]})
    assert "either the scanner's two cameras shifted" in t and "or the board is not flat" in t


def _view(T_ws: np.ndarray, turned: bool) -> S.SweepView:
    """What the left camera sees of the board on the table: the scanner at ``T_ws`` (person's axes: x right, y away, z up;
    the scanner looks along its -z, its top away from the person); ``turned``: the cameras sit upside down in it."""
    st = nominal_calibration((1280, 800)).stereo
    cam = make_se3(np.diag([1.0, -1.0, -1.0]) if not turned else np.diag([-1.0, 1.0, -1.0]))  # camera axes in the scanner
    w, h = SPEC.size_mm
    board = make_se3(np.diag([1.0, -1.0, -1.0]), [-w / 2, h / 2, 0.0])  # face up, its top away from the person
    T = invert_se3(T_ws @ cam) @ board
    P = np.array([[x * SPEC.square_mm, y * SPEC.square_mm, 0.0] for y in range(1, SPEC.squares_y) for x in range(1, SPEC.squares_x)])
    X = P @ T[:3, :3].T + T[:3, 3]
    uv = X[:, :2] / X[:, 2:] * st.K1[0, 0] + st.K1[:2, 2] + np.random.default_rng(0).normal(0.0, 0.05, (len(X), 2))
    ids = np.arange(len(P), dtype=np.int32)
    v = S.SweepView(0, 0, 0, 0.0, "none", uv.astype(np.float32), ids, uv.astype(np.float32), ids)
    S.place_views([v], SPEC, st.K1)
    return v


@pytest.mark.parametrize("turned", [False, True])
def test_doing_what_the_hint_says_gives_what_is_missing(turned):
    """The scanner is really moved and tilted over a board on the table, the way each sentence says."""
    x, y = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    #      its left side down: about the axis away from the person; its near side down: about the axis to the right
    tilt = {"to the left, its left side down": -y, "to the right, its right side down": y,
            "towards you, its near side down": x, "away from you, its far side down": -x}
    for say, axis in tilt.items():
        R = so3_exp(axis * np.radians(28.0))
        low = R @ {"left": -x, "right": x, "near": -y, "far": y}[say.split("its ")[1].split(" ")[0]]
        assert low[2] < -0.4, say  # the side it names is really the low one
        v = _view(make_se3(R, R @ [0, 0, 330.0]), turned)
        way = S._tilt_name(v, 20.0)
        assert say in L.words({"part": "cameras", "what": "tilt", "where": way}, turned), (say, way)
    for c, r in S.NINTHS:
        t = L.words({"part": "cameras", "what": "place", "where": [c, r], "picture": "left"}, turned)
        step = np.zeros(3)
        for word, d in (("to the left", -x), ("to the right", x), ("towards you", -y), ("away from you", y)):
            step += 120.0 * d * (word in t.split(",")[0])
        uv = _view(make_se3(np.eye(3), step + [0, 0, 330.0]), turned).ul.mean(axis=0)
        got = [int(uv[0] / 1280 * 3), int(uv[1] / 800 * 3)]
        assert got == [c, r], (t, got)
        seen = got if not turned else [2 - got[0], 2 - got[1]]  # the picture as the person sees it
        assert calib_guide.REGION_NAMES[tuple(seen)] in t or (c, r) == (1, 1), t


# --------------------------------------------------------------------------- one hint at a time
def _m(what, where=None, part="cameras"):
    return {"part": part, "what": what, "where": where}


def test_a_hint_stays_until_it_is_done_and_two_do_not_flicker():
    h, tl, tr, near, slow = L.Hints(), _m("tilt", "left"), _m("tilt", "right"), _m("distance", "near"), _m("slower")
    assert h.update([tl, tr], 0, 0.0) == tl
    for k in range(1, 30):  # the list's order changes all the time (the one with the fewest first)
        assert h.update([tr, tl] if k % 2 else [tl, tr], 0, 0.1 * k)["where"] == "left"
    assert h.update([slow, tl, tr], 1, 3.0) == slow  # what is wrong now comes first, once the other was read
    assert h.update([tl, tr], 0, 3.1) == tl  # done: gone at once
    assert h.update([slow, tl, tr], 1, 3.2) == tl  # back again within the 2.5 s: no flicker
    assert h.update([slow, tl, tr], 1, 5.4) == tl and h.update([slow, tl, tr], 1, 5.7) == slow
    assert h.update([tr, near], 0, 5.8) == tr
    assert h.update([tr, near], 0, 25.0) == tr
    assert h.update([tr, near], 0, 26.0) == near  # 20 s without success: something else for a while, never a dead end
    assert h.update([near], 0, 27.0) == near and h.update([], 0, 28.0) is None
    assert h.update([tr], 0, 29.0) == tr  # the only thing left is asked for again


def test_changes_come_at_least_the_reading_time_apart_unless_done():
    rng = np.random.default_rng(1)
    pool = [_m("tilt", w) for w in S.TILTS] + [_m("board"), _m("slower"), _m("distance", "far")]
    h, last, t_last = L.Hints(), None, 0.0
    for k in range(4000):
        t = 0.1 * k
        some = [pool[i] for i in rng.permutation(7)[:int(rng.integers(1, 7))]] if k % 7 == 0 else some  # noqa: F821
        got = h.update(some, sum(m["what"] in ("board", "slower") for m in some[:1]), t)
        if last is not None and L.key(got) != L.key(last):
            assert t - t_last >= L.HOLD_S - 1e-6 or L.key(last) not in {L.key(m) for m in some}
            t_last = t
        elif last is None:
            t_last = t
        last = got


def _turned(turns, seconds=30.0, axis=2, parts=("cameras", "imu")):
    """A live part that saw the board all the time, still for 3 s, then turning at 0.6 rad/s in the spans ``turns``."""
    live = L.LiveSweep(SPEC, (1280, 800), names=(), paper="letter", parts=parts)
    ids = np.arange(20, dtype=np.int32)
    live.views = [S.SweepView(0, k, k, 100.0 + 0.1 * k, "none", S._NO_UV, ids, S._NO_UV, ids) for k in range(int(10 * seconds))]
    t = 100.0 + np.arange(int(400 * seconds)) / 400.0
    g = np.random.default_rng(0).normal(0.0, 0.003, (len(t), 3))
    for a, b in turns:
        on = (t >= 100.0 + a) & (t < 100.0 + b)
        g[on, :axis] += 0.6 * np.stack([np.sin(3.0 * t[on] + 1.3 * k) for k in range(axis)], axis=1)
    live.add_imu([SimpleNamespace(t_host=a, gyro=w) for a, w in zip(t, g)])
    return live._turning(live.views)


SHEET, WRONG = SimpleNamespace(d=-70.0), SimpleNamespace(d=60.0)


def test_which_line_is_whose_is_sure_before_a_laser_counts(monkeypatch):
    """The first pictures told the two upright lasers apart wrongly, a later fit found one of them again: simulated sessions then asked
    for a laser until the 4 minutes were over. An end counts from its fourth picture inside the Lasers step's bins."""
    names = ("vertical", "vertical_2", "horizontal")
    live = L.LiveSweep(SPEC, (1280, 800), names=names, paper="letter", parts=("cameras", "lasers"))
    one = {"horizontal": SHEET}
    far = SimpleNamespace(d=-330.0)  # the board's own plane, taken for a sheet while the scanner rests
    fits = [one, *[{**one, "vertical": WRONG, "vertical_2": SHEET}] * 2, {**one, "vertical": SHEET, "vertical_2": SHEET},
            {**one, "vertical": far, "vertical_2": WRONG}, one]
    monkeypatch.setattr(L, "LASER_SURE", 8)
    now: dict = {}
    fitted: list = []

    def fit(obs, K, names, **k):
        fitted.append((names[0], [o.shows for o in obs]))
        return {n: p for n, p in now.items() if n in names}, {}

    monkeypatch.setattr(lpn, "fit_laser_planes", fit)
    monkeypatch.setattr(lpn, "points_by_laser", lambda o, K, known, region: {
        n: np.zeros((20 if (any(x.startswith(n) for x in o.shows) if p is L.ANY_SHEET else n in o.shows and p is SHEET) else 0, 3))
        for n, p in known.items()})
    monkeypatch.setattr(S, "choose_views", lambda views, *a, **k: views)

    def after(*pictures):
        live._obs += [SimpleNamespace(distance_mm=mm, shows=shows) for mm, shows in pictures]
        live._seen += [SimpleNamespace() for _ in pictures]
        now.clear()
        now.update(fits.pop(0))
        live._judge_lasers()
        return [(m["where"], m["distance"]) for m in live.laser_missing]

    both = [("vertical", None), ("vertical_2", None)]
    assert after((300.0, names)) == [("horizontal", "near"), ("horizontal", "far"), *both]
    assert after(*[(210.0, names), (240.0, names)] * 3) == [("horizontal", "near"), ("horizontal", "far"), *both], "not sure yet"
    assert after(*[(300.0, ("horizontal",))] * 3)[-2:] == both, "pictures without an upright line make the upright ones no surer"
    assert after((205.0, names)) == [("vertical", "far"), ("vertical_2", "far"), ("horizontal", "far")]
    assert after(*[(400.0, names)] * 3, (390.0, ("vertical", "horizontal"))) == [("vertical_2", "far")], "a poorer fit takes nothing back"
    assert after((390.0, ("vertical_2",))) == [] and fits == []
    assert ("vertical_2",) in fitted[-2][1] and ("vertical_2",) not in fitted[-1][1], "each direction from the pictures that show it"


def test_a_slow_steady_turn_is_not_taken_for_holding_still():
    """The engine judges the motion sensor by solves without a part of the time. Left out with it were the pictures that tell a
    slow steady turn (std under 0.01 rad/s) from holding still, so 0.07 rad/s went into the reading at rest: "hold still" was
    asked for after every one of six simulated sweeps, however long the turning."""
    st, rng = nominal_calibration((1280, 800)).stereo, np.random.default_rng(0)
    slow, quick = 2.3, 18.0  # all of it in the first of the eight stretches
    t = np.arange(0.0, slow + quick, 1.0 / 400.0)
    w = np.where(t[:, None] < slow, np.array([0.07, 0.0, 0.0]), 0.7 * np.sin(np.outer(t, [2.6, 2.1, 1.7]) + [0.0, 1.0, 2.0]))
    R, Rs = so3_exp(np.array([-0.28, 0.0, 0.0])), []
    for k in range(len(t)):
        Rs.append(R)
        R = R @ so3_exp(w[k] / 400.0)
    P = np.array([[x * SPEC.square_mm, y * SPEC.square_mm, 0.0] for y in range(1, SPEC.squares_y) for x in range(1, SPEC.squares_x)])
    ids, views = np.arange(len(P), dtype=np.int32), []
    half = np.array([SPEC.size_mm[0] / 2, SPEC.size_mm[1] / 2, 0.0])
    for n, k in enumerate(range(0, len(t), 400 // 15)):
        X = (P - half) @ Rs[k] + [0, 0, 330.0]  # board in the turned camera
        uv = (X[:, :2] / X[:, 2:] * st.K1[0, 0] + st.K1[:2, 2] + rng.normal(0, 0.05, (len(X), 2))).astype(np.float32)
        views.append(S.SweepView(0, n, n, 100.0 + t[k], "none", uv, ids, uv, ids))
    cams = SimpleNamespace(K1=st.K1, D1=np.zeros(5), R1=np.eye(3), P1=np.hstack([st.K1, np.zeros((3, 1))]), K_rect=st.K1)
    imu = {"t_host": 100.0 + t, "gyro": w + rng.normal(0.0, 0.002, w.shape)}
    scan = S.SweepScan("x", (1280, 800), {}, views, {}, len(views), imu, 0.0)
    _, rep, missing = S._imu([scan], cams, SPEC, None, S._groups([scan]))
    assert rep["solve"]["bias_source"] == "joint" and rep["error_bars"]["gyro_bias_rad_s"] < 0.005 and missing == [], (rep, missing)


def test_the_turning_is_enough_when_the_engine_can_judge_it_too():
    assert _turned([(5, 15)])[0] and 8.0 < _turned([(5, 15)])[1] < 12.0
    assert _turned([(5, 24)])[0] == []
    assert _turned([(5, 24)], axis=1)[0], "about one axis only"
    assert _turned([])[0] and _turned([(0, 0.2)], seconds=0.7)[0], "nothing yet, and the first moments"
    assert _turned([], parts=("cameras",)) == ([], 0.0)


@pytest.mark.parametrize("px, slow", [(1.0, True), (9.0, False)])
def test_a_slow_pc_can_tell_the_speed_too(monkeypatch, px, slow):
    """Two looks a second are 0.5 s apart: no speed, so no laser counted, and a simulated session ran to the 4 minutes."""
    live = L.LiveSweep(SPEC, (1280, 800), names=("vertical",), paper="letter", parts=("cameras", "lasers"))
    grid = np.array([[300.0 + 60 * c, 200.0 + 60 * r] for r in range(6) for c in range(9)], np.float32)
    ids = np.arange(len(grid), dtype=np.int32)
    monkeypatch.setattr(S, "edge_width", lambda img, uv: 2.0)
    monkeypatch.setattr(S, "detect_charuco", lambda img, spec: (grid - [px, 0.0], ids))
    pic = np.zeros((800, 1280), np.uint8)
    for k in range(4):
        t = 100.0 + 0.5 * k
        d = SimpleNamespace(corners_l=grid, ids_l=ids, corners_r=grid - [90.0, 0.0], ids_r=ids)
        v = live.look(StereoFrame(30 * k, t, pic, pic), "lasers", d, StereoFrame(30 * k - 2, t - 1 / 30, pic, pic))
        assert v.slow is slow and v.speed_px_s == pytest.approx(30 * px, rel=0.01)
    assert live.look(StereoFrame(200, 104.0, pic, pic), "lasers", d).slow is None


def test_who_moves_too_fast_is_told_so_even_when_that_loses_the_board():
    live = L.LiveSweep(SPEC, (1280, 800), names=(), paper="letter", parts=("cameras",))

    def now(good, fast, lost, lasers=False):
        looks = Counter({"good": good, "too_fast": fast, "no_board": lost})
        views = [SimpleNamespace(light="none", refused=None, slow=True, distance_mm=300.0)] * (good + fast + lost)
        return [m["what"] for m in live._wrong_now(views, looks, lasers, True)]

    assert now(20, 0, 0) == [] and now(5, 0, 15) == ["board"] and now(5, 15, 0) == ["slower"]
    assert now(6, 5, 9)[0] == "slower"
    far = [SimpleNamespace(light="none", refused=None, slow=True, distance_mm=mm) for mm in [560.0] * 9]
    assert [(m["what"], m["where"]) for m in live._wrong_now(far, Counter(good=9), False, True)] == [("distance", "near")]


# --------------------------------------------------------------------------- the rules are the steps'
def test_the_limits_are_those_of_the_lasers_step():
    assert W.EXPOSURE_RANGE == calibration.EXPOSURE_RANGE and W.EXPOSURE_STEP_S == calibration.EXPOSURE_STEP_S
    assert W.EXPOSURE_SETTLE == calibration.BURST_SETTLE_FRAMES["camera"] and W.SIM_SETTLE == calibration.BURST_SETTLE_FRAMES["sim"]
    assert L.LASER_SURE > 26  # up to the 26th picture of a direction its two lasers were told apart wrongly (simulated courses)
    assert L.TURN_S > S.MIN_TURN_S and W.RECORD_HZ >= 2 * S.LOOK_HZ and 1.0 / (2 * W.PHASE_S) < 3.0  # flashes a second


# --------------------------------------------------------------------------- the rig
class SweepCamera(LitCamera):
    """The rig's camera, its pictures stamped with the time they were TAKEN and handed out ``lag_s`` later, as the real one's."""

    def read(self, timeout: float = 1.0) -> StereoFrame:
        f = super().read(timeout)
        return StereoFrame(f.index, f.t_host - self.lag_s, f.left, f.right)


class SweepRig(Rig):
    def __init__(self, tmp: Path, rec: Path, *, lag_s: float = 0.03, **kw) -> None:
        import shutil

        import test_server_calib_focus as rig

        own = tmp / "in_use"  # its own calibration file: Save writes it
        own.mkdir(parents=True)
        shutil.copy(rec / "calibration.json", own)
        real, rig.LitCamera = rig.LitCamera, SweepCamera
        try:
            super().__init__(tmp, own, lag_s=lag_s, **kw)
        finally:
            rig.LitCamera = real

    @property
    def s(self) -> W.SweepSession:
        return self.cal.session

    def lit(self) -> bool:
        return self.cam.lit_now() != ()

    def start(self, record: bool = True) -> W.SweepSession:
        self.cal.start("sweep")
        _wait(lambda: self.s.size is not None, timeout=10, what="a picture")
        if record:
            self.cal.sweep_record()
            _wait(self.lit, timeout=15, what="the lasers")
        return self.s


@pytest.fixture
def rigs(tmp_path, sim_rec, monkeypatch):  # noqa: F811
    monkeypatch.setattr(W, "LIGHT_S", 0.1)  # no board in these pictures: the exposure is not waited for
    monkeypatch.setattr(W, "STILL_S", 0.1)
    monkeypatch.setattr(W, "THINK_S", 0.1)
    monkeypatch.setattr(W, "LIVE_HZ", 20.0)
    monkeypatch.setattr(W, "PHASE_S", 0.2)  # long enough for a picture beside its switches; the tests wait for a few of them
    from ohs.server.devices import DeviceManager

    # the start-up check of the calibration is not looked at here (0.5 s a test)
    monkeypatch.setattr(DeviceManager, "_run_launch_check", lambda self, conn, frames: setattr(conn, "launch_check", {"state": "unknown"}))
    made: list[SweepRig] = []

    def make(**kw) -> SweepRig:
        r = SweepRig(tmp_path / f"r{len(made)}", sim_rec, **kw)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()


def dark(r: SweepRig) -> None:
    """Every laser off, and it stays so."""
    _wait(lambda: not r.lit(), timeout=5, what="the lasers to go off")
    n = len(r.emits())
    time.sleep(2.2 * W.PHASE_S)
    assert not r.lit() and all(lit_lasers(e)[0] == 0 for e in r.emits()[n:])


def whole(folder: str | Path) -> RecordingReader:
    """The recording is complete on disk: every listed picture can be read."""
    rd = RecordingReader(folder)
    assert len(rd) and not rd.meta_damaged and rd.meta["purpose"] == "calib_sweep"
    for i in range(0, len(rd), max(1, len(rd) // 10)):
        assert rd.frame(i).image_size == (640, 400)
    return rd


# --------------------------------------------------------------------------- recording
def test_lit_and_unlit_pictures_come_in_turn_and_are_told_apart(rigs):
    r = rigs(lag_s=0.06)
    s = r.start(record=False)
    assert s.state == "armed" and s.parts == ("cameras", "lasers", "imu")
    time.sleep(0.5)
    assert not r.lit(), "nothing is lit before Record"
    n = len(r.emits())
    r.cal.sweep_record()
    _wait(lambda: s.seconds > 3.0, timeout=20, what="3 s recorded")
    shown = {i: lit for i, lit in r.cam.shown.values()}
    levels = {tuple(float(x) for x in e.split()[1:4]) for e in r.emits()[n:]}
    r.cal.cancel()
    dark(r)
    rd = whole(s.recording)
    kinds = dict(zip((int(i) for i in rd.indices), rd.kinds()))
    assert set(kinds.values()) == {"dark", "lasers"} and rd.has_kinds
    for i, k in kinds.items():
        if i in shown:
            assert len(shown[i]) == (4 if k == "lasers" else 0), (i, k, shown[i])
    count = [list(kinds.values()).count(k) for k in ("dark", "lasers")]
    assert min(count) > 0.25 * sum(count), count
    lasers = tuple(r.cal._levels("lasers")[:2])
    assert levels == {(*lasers, 0.0), (0.0, 0.0, 0.0)}, "the Lasers step's levels, never the dots"
    t = rd.imu_arrays()["t_host"]
    assert len(t) > 200 and t[0] <= rd.times()[0] + 0.05, "the motion sensor from the first second"
    assert rd.meta["sweep"]["parts"] == ["cameras", "lasers", "imu"] and rd.meta["lasers"] == LASERS4


def test_the_exposure_is_set_before_the_recording_and_stays(rigs, monkeypatch):
    r = rigs()
    monkeypatch.setattr(W, "EXPOSURE_STEP_S", 0.1)
    level = [200.0]
    monkeypatch.setattr(calib_guide.BoardDetector, "_paper_level", lambda self, img, H: level[0])
    real = calib_guide.BoardDetector.detect

    def with_board(self, frame):
        d = real(self, frame)
        d.T_cb = make_se3(np.eye(3), [0, 0, 300.0])
        return d

    monkeypatch.setattr(calib_guide.BoardDetector, "detect", with_board)
    s = r.start(record=False)
    first = r.cam.applied[0]
    _wait(lambda: r.cam.applied[-1] <= first - 1.0, timeout=10, what="a step shorter")
    level[0] = 90.0
    _wait(lambda: s._settled, timeout=10, what="the exposure to settle")
    r.cal.sweep_record()
    _wait(lambda: s.stage == "moving", timeout=10, what="the recording")
    n = len(r.cam.applied)
    level[0] = 220.0  # a lamp comes on: the pictures of one recording stay alike
    time.sleep(1.0)
    assert len(r.cam.applied) == n
    r.cal.cancel()
    assert r.cam.restores >= 1 and RecordingReader(s.recording).meta["camera_exposure"] == r.cam.applied[n - 1]


def test_at_most_thirty_pictures_a_second_are_kept_and_none_is_lost(rigs):
    r = rigs()
    s = r.start(record=False)
    t0, kept, looked = 50.0, [], []
    rec = SimpleNamespace(put_frame=lambda f, light: kept.append(f.index) or True, stopped=None, close=lambda **k: {})
    s.stop()
    s.state, s.stage, s._rec, s.lamps._send = "recording", "moving", rec, None
    s._slot = SimpleNamespace(put=lambda item: looked.append(item[0].index))
    for k in range(240):  # 60 a second, a little early or late
        s.on_frame(StereoFrame(k, t0 + k / 60.0 + 2e-4 * (-1) ** k, np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8)), 0.0)
    assert len(kept) == 120 and set(np.diff(kept)) == {2}
    assert looked == kept, "the live part is given what is recorded, and nothing else"


def test_without_a_control_board_only_the_cameras_are_calibrated(rigs):
    r = rigs(pico=False)
    s = r.start(record=False)
    assert s.parts == ("cameras",) and not s.exposure_controlled and r.cam.applied == []
    r.cal.sweep_record()
    _wait(lambda: s.seconds > 1.0, timeout=10, what="a second")
    assert sum(m == sentence(W.NO_BOARD_TEXT) for _, m in r.told) == 1
    r.cal.cancel()
    assert set(whole(s.recording).kinds()) == {"dark"}


def test_only_the_turning_left_keeps_the_lasers_off(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    turning = {"part": "imu", "what": "turning", "where": None}
    summary = {**s._live.summary, "missing": [turning], "urgent": 0}
    monkeypatch.setattr(L.LiveSweep, "think", lambda self, t, light=None: summary)
    _wait(lambda: s.stage == "turning", timeout=5, what="the turning")
    dark(r)
    n = s.n_kept
    _wait(lambda: s.n_kept > n + 5, timeout=5, what="more pictures")


# --------------------------------------------------------------------------- it stops by itself
def _nothing_missing(monkeypatch):
    real = L.LiveSweep.think
    monkeypatch.setattr(L.LiveSweep, "think", lambda self, t, light=None: {**real(self, t), "missing": [], "urgent": 0})


def test_it_stops_when_nothing_is_missing_but_not_before_the_least_time(rigs, monkeypatch):
    monkeypatch.setattr(W, "MIN_S", 2.5)
    monkeypatch.setattr(W, "USABLE_S", 0.5)
    ran = _made_up_solve(monkeypatch)
    _nothing_missing(monkeypatch)
    r = rigs()
    s = r.start()
    _wait(lambda: s.state != "recording", timeout=15, what="the stop")
    assert s.seconds >= 2.5
    dark(r)
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    assert len(ran) == 1 and ("info", sentence(W.STOP_WORDS["done"][1])) in r.told


@pytest.mark.parametrize("ends", ["the pictures' time", "the PC's clock"])
def test_it_stops_after_the_longest_time(rigs, monkeypatch, ends):
    monkeypatch.setattr(W, "USABLE_S", 0.2)
    ran = _made_up_solve(monkeypatch)
    r = rigs()
    s = r.start()
    if ends != "the pictures' time":  # the pictures' time stands still
        monkeypatch.setattr(W.SweepSession, "seconds", 0.9)
        monkeypatch.setattr(W, "NO_PICTURES_S", 0.5)
    monkeypatch.setattr(W, "MAX_S", 1.0)
    _wait(lambda: s.state != "recording", timeout=10, what="the stop")
    dark(r)
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    assert len(ran) == 1 and ("info", sentence(W.STOP_WORDS["limit"][1])) in r.told


def test_it_stops_when_no_picture_comes_any_more(rigs, monkeypatch):
    """The camera hangs with the lasers on."""
    monkeypatch.setattr(W, "NO_PICTURES_S", 1.0)
    r = rigs()
    s = r.start()
    monkeypatch.setattr(s, "on_frame", lambda f, t: None)
    _wait(lambda: s.state == "armed", timeout=10, what="the stop")
    dark(r)
    assert s.say == " ".join(W.STOP_WORDS["silent"][1:]) and ("warn", sentence(s.say)) in r.told


def test_a_too_short_recording_is_said_and_kept_and_record_works_again(rigs):
    r = rigs()
    s = r.start()
    r.cal.sweep_stop()
    assert s.state == "armed" and s.say == W.SHORT_TEXT and s.to_dict()["sweep"]["can_record"] and not s.to_dict()["sweep"]["can_solve"]
    dark(r)
    first = s.recording
    with pytest.raises(ApiError) as e:
        r.cal.sweep_stop()
    assert e.value.status == 409
    r.cal.sweep_record()
    assert s.recording != first and len(s.kept) == 2
    _wait(lambda: r.lit(), timeout=10, what="the lasers")
    whole(first)


# --------------------------------------------------------------------------- made-up solves
def _part(ok, why=(), **kw):
    return {"present": True, "ok": ok, "why": list(why), **kw}


def _result(missing=(), *, cameras=(), lasers=(), imu=(), in_use=None, calib=None, worse=(), lasers_worse=()):
    """A SweepResult whose parts have these faults (none: good)."""
    c = calib if calib is not None else nominal_calibration((640, 400), lasers=4)
    kept = {"views": 90, "fit_px": 0.12, "rows_px": 0.05, "rows_mean_px": 0.06, "length_worst_pct": 0.04}
    report = {"cameras": _part(not cameras, cameras, kept_out=kept, numbers={"baseline_mm": 60.0}, chosen=[[0, 1]] * 60, candidates=900,
                               solve={"rms": 0.11, "views_used": 60}),
              "lasers": _part(not lasers, lasers, kept_out={n: {"median_abs_mm": 0.04} for n in LASERS4},
                              solve={"names": LASERS4, "residuals": {n: {"median_abs_mm": 0.04} for n in LASERS4}}),
              "imu": _part(not imu, imu, kept_out={"median_residual_deg": 0.05}, solve={"residual_rms_deg": 0.06, "time_offset_s": 0.005}),
              "in_use": in_use, "frames": {}, "seconds": {}}
    if in_use and in_use.get("compared"):
        keys = S.COMPARED
        report["cameras"]["in_use"] = dict(kept)
        report["cameras"]["against_in_use"] = {"new": dict.fromkeys(keys, 0.1), "in_use": dict.fromkeys(keys, 0.1), "scatter": dict.fromkeys(keys, 0.01),
                                               "worse": list(worse)}
        report["lasers"].update(in_use={n: {"median_abs_mm": 0.05} for n in LASERS4}, worse_than_in_use=list(lasers_worse))
    return S.SweepResult(c, not missing and not (cameras or lasers or imu), list(missing), report)


def _made_up_solve(monkeypatch, *results):
    """The looking and the solving replaced: the k-th solve gives ``results[k]`` (or raises it), the last one again and again. The
    list it returns grows by the solves' ``(scans, keywords)``."""
    ran: list = []
    todo = list(results) or [_result()]

    def look(path, spec, rec=0, progress=None, **kw):
        progress("look", 0.5)
        return S.SweepScan(str(path), (640, 400), {}, [SimpleNamespace(t=0.0, refused="no_board"), SimpleNamespace(t=50.0, refused="no_board")],
                           {}, 100, {"t_host": np.zeros(0)}, 0.1)

    def solve(scans, spec, **kw):
        ran.append(([s.path for s in scans], kw))
        kw["progress"]("cameras", 0.0)
        out = todo[min(len(ran), len(todo)) - 1]
        if callable(out):
            out = out(kw)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(S, "scan_recording", look)
    monkeypatch.setattr(S, "solve_sweep", solve)
    return ran


IMU_AGAIN = {"part": "imu", "what": "again", "why": ["solve", "kept_out"], "where": None, "recordings": None}
LASER_AGAIN = {"part": "lasers", "what": "again", "why": ["kept_out"], "where": "horizontal", "recordings": None}
CAMERAS_AGAIN = {"part": "cameras", "what": "again", "why": ["fit"], "where": None, "recordings": None}
NEAR = {"part": "lasers", "what": "laser", "where": "vertical", "distance": "near"}
TURN = {"part": "imu", "what": "turning", "where": None, "have": 1.0, "want": 5.0}


def _record_and_stop(r: SweepRig, state: str = "result") -> W.SweepSession:
    s = r.s
    r.cal.sweep_record()
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    r.cal.sweep_stop()
    _wait(lambda: s.state not in ("recording", "solving"), timeout=20, what="the result")
    assert s.state == state, (s.state, s.say)
    return s


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(W, "USABLE_S", 0.2)


def test_record_again_adds_to_what_is_there_and_asks_for_what_was_missing(rigs, monkeypatch, short):
    ran = _made_up_solve(monkeypatch, _result([NEAR, TURN], lasers=["missing"], imu=["missing"]), _result())
    looked = []
    real = S.scan_recording
    monkeypatch.setattr(S, "scan_recording", lambda p, *a, **k: looked.append(str(p)) or real(p, *a, **k))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    res = s.result
    assert res["grade"] == "usable" and not res["ok"] and res["can_save"] and res["headline"] == "Almost there"
    assert res["verdict"].startswith(f"The cameras are good. Press Record again, it adds to what is there. {L.words(NEAR)}")
    assert [m["text"] for m in res["missing"]] == [L.words(NEAR), L.words(TURN)] and res["parts"]["imu"]["text"] == L.words(TURN)
    r.cal.sweep_record()
    assert [m["what"] for m in s._live.think(0.0)["missing"] if m["what"] in ("laser", "turning")] == ["laser", "turning"]
    assert not s._live.imu_done and s.to_dict()["sweep"]["min_s"] == W.MORE_S
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    r.cal.sweep_stop()
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    assert len(ran[1][0]) == 2 and ran[1][0][0] == ran[0][0][0] and len(looked) == 2  # each looked through once
    assert s.result["ok"] and s.result["headline"] == "Good calibration"


def test_what_more_pictures_do_not_mend_starts_anew(rigs, monkeypatch, short):
    moved = {"part": "cameras", "what": "again", "why": ["moved_during"], "where": None, "recordings": [0]}
    ran = _made_up_solve(monkeypatch, _result([moved], cameras=["moved_during"]), _result())
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["grade"] == "poor" and s.result["headline"] == "Record it again" and s.result["verdict"] == L.words(moved)
    assert s.to_dict()["sweep"]["anew"] and s.to_dict()["sweep"]["used"] == 0 and s.result["saves"]["now"] == []
    first = s.recording
    _record_and_stop(r)
    assert ran[1][0] == [str(s.recording)] and s.recording != first and Path(first).is_dir()


def test_the_words_and_the_deed_are_one_rule():
    """"It adds to what is there" was said while it started afresh (the first entry looked at for one, any for the other)."""
    from ohs.server.calib_sweep_result import next_recording, sweep_result

    lists = [[NEAR, IMU_AGAIN], [IMU_AGAIN], [LASER_AGAIN, TURN], [LASER_AGAIN, IMU_AGAIN], [CAMERAS_AGAIN, NEAR, IMU_AGAIN], [TURN],
             [{**LASER_AGAIN, "why": ["cannot_measure"]}], [{**CAMERAS_AGAIN, "why": ["swapped"]}]]
    for missing in lists:
        by = {p: ["missing"] for p in ("cameras", "lasers", "imu") if any(m["part"] == p for m in missing)}
        if any(m["why"] == ["swapped"] for m in missing if m["what"] == "again"):
            by["cameras"] = ["swapped"]
        out = sweep_result(_result(missing, **by), ("cameras", "lasers", "imu"), lines=LASERS4)
        plan, told = next_recording(missing), out["verdict"]
        assert out["next"] == plan
        assert ("whole new one" in told) == plan["anew"], (missing, told)
        assert not ("adds to what is there" in told and plan["anew"]) and ("start_over" in [a["action"] for a in out["advice"]]) == plan["anew"]
        assert ("Press Save to keep them" in told) == (missing[0]["what"] == "again" and "cameras" not in by), told
    assert next_recording(lists[3]) == {"anew": False, "redo": ["lasers", "imu"]}
    assert next_recording(lists[0]) == {"anew": False, "redo": ["imu"]} and next_recording(lists[6]) == next_recording([TURN])


def test_a_motion_sensor_that_does_not_fit_costs_neither_the_cameras_nor_the_lasers(rigs, monkeypatch, short):
    """5 of 7 real recordings end so: "Record it again" was all that was said, and Record threw the good cameras and lasers away."""
    ran = _made_up_solve(monkeypatch, _result([IMU_AGAIN], imu=["solve", "kept_out"]))
    look = S.scan_recording
    imu = {"t_host": np.arange(5.0), "gyro": np.zeros((5, 3))}

    def with_imu(*a, **k):
        scan = look(*a, **k)
        scan.imu = {n: x.copy() for n, x in imu.items()}
        return scan

    monkeypatch.setattr(S, "scan_recording", with_imu)
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    x = s.result
    assert x["headline"] == "The cameras and lasers are good", x
    assert x["verdict"] == ("Press Save to keep them; your older calibration of the motion sensor stays with them. "
                            + L.words(IMU_AGAIN)), x["verdict"]
    assert x["next"] == {"anew": False, "redo": ["imu"]} and x["saves"]["now"] == ["cameras", "lasers"] and x["saves"]["kept"] == ["imu"]
    r.cal.sweep_record()
    d = s.to_dict()["sweep"]
    assert d["used"] == 1 and d["min_s"] == W.MORE_S and d["waiting"] and s._live.laser_missing == [] and not s._live.imu_done
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    n = [len(sc.imu["t_host"]) for sc in s.scans]
    r.cal.sweep_stop()
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    assert n == [0] and len(ran[1][0]) == 2, "the older recording serves the cameras and lasers, not the motion sensor"
    # a second time: no third recording is asked for
    x = s.result
    assert x["headline"] == "The cameras and lasers are good" and x["verdict"].endswith(L.again_twice(IMU_AGAIN))
    assert "Record again" not in x["verdict"] and x["verdict"].endswith(L.TWICE_WORDS["imu"])
    r.cal.save()
    assert set(_old(r).lasers) == set(LASERS4)


@pytest.mark.parametrize("helps", [True, False])
def test_a_lasers_end_that_was_recorded_is_used_before_it_is_asked_for(monkeypatch, helps):
    """A simulated session (110) had the far end of a laser in pictures the engine had not chosen, and asked for it again."""
    v = [S.SweepView(0, k, k, 100.0 + k, "lasers", S._NO_UV, S._NO_IDS, S._NO_UV, S._NO_IDS, slow=True, distance_mm=mm)
         for k, mm in enumerate([300.0] * 5 + [400.0] * 90 + [230.0] * 5)]
    far = {**NEAR, "distance": "far"}
    monkeypatch.setattr(S, "choose_views", lambda views, *a, **k: views[:3])
    seen = []

    def solve(scans, chosen, *a):
        seen.append(chosen)
        ok = len(chosen) > 3 and helps
        return {"of": len(chosen)}, {"why": [] if ok else ["missing"]}, [] if ok else [far]

    monkeypatch.setattr(S, "_lasers_from", solve)
    out = S._lasers([S.SweepScan("x", (640, 400), {}, v, {}, 100, {}, 0.0)], None, SPEC, ("vertical",), "letter", None, None)
    assert len(seen) == 2 and seen[1][:3] == v[:3] and {x.distance_mm for x in seen[1][3:]} == {400.0} and len(seen[1]) == 3 + S.LASER_END_LOOKS
    assert out[2] == ([] if helps else [far]) and out[0] == {"of": len(seen[1]) if helps else 3}, "without a gain: the first answer"
    monkeypatch.setattr(S, "_lasers_from", lambda scans, chosen, *a: seen.append(chosen) or ({}, {"why": []}, []))
    S._lasers([S.SweepScan("x", (640, 400), {}, v, {}, 100, {}, 0.0)], None, SPEC, ("vertical",), "letter", None, None)
    assert len(seen) == 3, "nothing missing: solved once, as before"
    whole = {**far, "distance": None}  # no plane at all: both ends are looked at
    monkeypatch.setattr(S, "_lasers_from", lambda scans, chosen, *a: seen.append(chosen) or ({}, {"why": []}, [whole]))
    S._lasers([S.SweepScan("x", (640, 400), {}, v, {}, 100, {}, 0.0)], None, SPEC, ("vertical",), "letter", None, None)
    assert {x.distance_mm for x in seen[4][3:]} == {230.0, 400.0}


def test_lasers_that_do_not_fit_are_recorded_anew_alone():
    """Their lit pictures are left out, the cameras keep them; the live list asks for every laser again and for nothing else."""
    v = [S.SweepView(0, k, k, 100.0 + k, "lasers", S._NO_UV, S._NO_IDS, S._NO_UV, S._NO_IDS, slow=True) for k in range(3)]
    scans = [S.SweepScan("x", (640, 400), {}, v, {}, 3, {}, 0.0, without=("lasers",))]
    seen = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(S, "_observe", lambda scans, views, *a: seen.append(len(views)) or ([], [], None, []))
        S._lasers(scans, None, SPEC, ("vertical",), "letter", None, None)
        S._lasers([S.SweepScan("x", (640, 400), {}, v, {}, 3, {}, 0.0)], None, SPEC, ("vertical",), "letter", None, None)
    assert seen[0] == 0 and seen[1] > 0 and scans[0].good == v
    quick = [replace(x, slow=False) for x in v]
    assert S._too_fast([replace(scans[0], views=quick)]) == [] != S._too_fast([replace(scans[0], views=quick, without=())])
    c = nominal_calibration((640, 400), lasers=4)
    live = L.LiveSweep(SPEC, (640, 400), names=LASERS4, paper="letter", parts=("cameras", "lasers", "imu"), prior=scans, solved=c,
                       asked=[LASER_AGAIN], imu_done=True, redo=["lasers"])
    assert len(live.laser_missing) == 8 and live._planes == {} and live.lens_from == "file"


def test_the_lit_looks_of_lasers_that_do_not_fit_are_left_out_in_memory(rigs, monkeypatch, short):
    ran = _made_up_solve(monkeypatch, _result([LASER_AGAIN], lasers=["kept_out"]))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["headline"] == "The cameras and motion sensor are good" and "only the lasers are recorded anew" in s.result["verdict"]
    assert [x.without for x in s.scans] == [("lasers",)]
    r.cal.sweep_record()
    assert len(s._live.laser_missing) == 2 * len(LASERS4) and s._live.imu_done
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    r.cal.sweep_stop()
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    assert len(ran[1][0]) == 2


def test_what_was_got_ready_is_not_begun_when_something_changed_meanwhile(rigs, monkeypatch, short):
    _made_up_solve(monkeypatch, _result([NEAR], lasers=["missing"]))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    ready = s.prepare()
    s.scans = []
    with pytest.raises(ApiError, match="Something else"):
        s.begin(*ready)
    assert s.state == "result" and len(s.kept) == 1 and not r.lit()


@pytest.mark.parametrize("how", ["short", "a fault", "cancelled", pytest.param("failed", marks=pytest.mark.slow), pytest.param("unreadable", marks=pytest.mark.slow), pytest.param("cannot be saved", marks=pytest.mark.slow)])
def test_the_last_result_that_can_be_saved_stays_until_there_is_a_new_one(rigs, monkeypatch, short, how):
    hold = threading.Event()

    def slowly(kw):
        while not hold.wait(0.02):
            kw["progress"]("cameras", 0.5)

    bad = {"cancelled": slowly, "failed": RuntimeError("boom"),
           "cannot be saved": _result([{**CAMERAS_AGAIN, "why": ["swapped"]}], cameras=["swapped"])}.get(how, _result())
    ran = _made_up_solve(monkeypatch, _result([NEAR], lasers=["missing"]), bad, _result())
    look = S.scan_recording
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    first = s.result
    if how == "unreadable":
        monkeypatch.setattr(S, "scan_recording", lambda *a, **k: (_ for _ in ()).throw(ValueError("no frames")))
        s.scans = []
    if how == "short":
        monkeypatch.setattr(W, "USABLE_S", 99.0)
    r.cal.sweep_record()
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    if how == "a fault":
        s._fault("lamps")
    else:
        r.cal.sweep_stop()
    if how == "cancelled":
        _wait(lambda: len(ran) == 2, timeout=10, what="the solve")
        r.st.jobs.cancel(s.job_id)
    _wait(lambda: s.state == "result", timeout=20, what="the way back")
    dark(r)
    assert s.result is first and s.say.endswith(W.EARLIER_TEXT) and s.to_dict()["sweep"]["can_solve"] == (how in ("a fault", "cancelled", "failed"))
    monkeypatch.setattr(W, "USABLE_S", 0.2)
    monkeypatch.setattr(S, "scan_recording", look)
    if how in ("cancelled", "failed"):  # the new recording is not lost either
        r.cal.solve()
        _wait(lambda: s.state == "result" and s.result is not first, timeout=20, what="the new result")
        assert s.result["ok"]
    else:
        r.cal.save()
        assert not r.cal.active


@pytest.mark.parametrize("long_enough", [True, False])
def test_cameras_that_shifted_between_recordings(rigs, monkeypatch, short, long_enough):
    ran = _made_up_solve(monkeypatch, _result([TURN], imu=["missing"]), S.CamerasMoved("the cameras moved"), _result())
    monkeypatch.setattr(W, "MIN_S", 45.0 if long_enough else 55.0)  # the made-up recordings last 50 s
    r = rigs()
    r.start(record=False)
    _record_and_stop(r)
    s = _record_and_stop(r)
    if long_enough:
        assert ran[2][0] == [str(s.recording)] and s.result["notes"] == [W.MOVED_NOTE] and s.result["ok"]
    else:
        assert s.say == f"{W.MOVED_SHORT_TEXT} {W.EARLIER_TEXT}" and not s.result["ok"] and s.result["can_save"] and len(ran) == 2
        _record_and_stop(r)  # the way on: a whole new one, as it says
        assert ran[2][0] == [str(s.recording)]
    assert "shifted" not in W.MOVED_NOTE + W.MOVED_SHORT_TEXT, "a curled board or another print does the same"
    assert all(Path(p).is_dir() for p in s.kept)


def test_a_recording_that_cannot_be_read_back_is_said_and_the_others_still_do(rigs, monkeypatch, short):
    ran = _made_up_solve(monkeypatch, _result([TURN], imu=["missing"]))
    look = S.scan_recording
    bad = [True]
    monkeypatch.setattr(S, "scan_recording", lambda *a, **k: (_ for _ in ()).throw(ValueError("no frames")) if bad[0] else look(*a, **k))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r, "armed")
    assert s.say == W.UNREADABLE_TEXT and not s.to_dict()["sweep"]["can_solve"] and ran == []
    bad[0] = False
    _record_and_stop(r)
    bad[0] = True
    _record_and_stop(r)
    assert len(ran) == 2 and ran[1][0] == ran[0][0] and s.result["notes"][0] == W.UNREADABLE_TEXT


def test_cancelling_and_failing_the_working_out_keeps_the_recording(rigs, monkeypatch, short):
    hold = threading.Event()

    def slowly(kw):
        while not hold.wait(0.02):
            kw["progress"]("cameras", 0.5)
        return _result()

    ran = _made_up_solve(monkeypatch, slowly, RuntimeError("boom"), _result())
    r = rigs()
    s = r.start(record=False)
    r.cal.sweep_record()
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    r.cal.sweep_stop()
    _wait(lambda: len(ran) == 1, timeout=10, what="the solve")
    with pytest.raises(ApiError):
        r.cal.sweep_record()
    r.st.jobs.cancel(s.job_id)
    _wait(lambda: s.state == "armed", timeout=10, what="the way back")
    assert s.say == W.CANCELLED_SOLVE_TEXT and s.to_dict()["sweep"]["can_solve"] and s.to_dict()["sweep"]["can_record"]
    dark(r)
    r.cal.solve()
    _wait(lambda: s.state == "armed" and s.say == W.FAILED_SOLVE_TEXT, timeout=10, what="the failure said")
    assert not any("boom" in m for _, m in r.told)
    r.cal.solve()
    _wait(lambda: s.state == "result", timeout=10, what="the result")
    assert s.result["ok"] and len(s.scans) == 1


# --------------------------------------------------------------------------- faults: lasers off, one sentence, a way on
STATES = ("armed", "recording", "solving", "result")


def _bring_to(r: SweepRig, state: str, monkeypatch) -> threading.Event:
    hold = threading.Event()

    def slowly(kw):
        while state == "solving" and not hold.wait(0.02):
            kw["progress"]("cameras", 0.5)
        return _result()

    ran = _made_up_solve(monkeypatch, slowly)
    monkeypatch.setattr(W, "USABLE_S", 0.2)
    s = r.start(record=state != "armed")
    if state in ("solving", "result"):
        _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
        r.cal.sweep_stop()
        _wait(lambda: len(ran) == 1 and (state == "solving" or s.state == "result"), timeout=20, what=state)
    assert s.state == state
    return hold


def _file_of(r: SweepRig) -> tuple[Path, bytes]:
    p = Path(r.st.setup.calibration_path("device"))
    return p, p.read_bytes()


def test_cancel_in_every_state(rigs, monkeypatch):
    r = rigs()
    for state in STATES:  # one after the other: each is also the way on after the one before
        _bring_to(r, state, monkeypatch)
        s, (p, was), n = r.s, _file_of(r), r.cam.restores
        r.told.clear()
        r.cal.cancel()
        assert not r.cal.active and r.cal.state()["state"] == "idle"
        dark(r)
        kept = W.KEPT_WORDS if state != "armed" else ""
        assert ("info", sentence(f"{W.CANCELLED_WORDS} {calib_focus.OFF_TEXT}{kept}")) in r.told, (state, r.told)
        assert p.read_bytes() == was and r.cam.restores > n
        if state != "armed":
            whole(s.recording)


def test_the_scanner_is_lost_in_every_state(rigs, monkeypatch):
    r = rigs()
    for state in STATES:
        _bring_to(r, state, monkeypatch)
        s, (p, was) = r.s, _file_of(r)
        r.told.clear()
        with r.st._lock:
            r.cal.on_device_lost("error", "the camera stopped sending pictures")
        assert not r.cal.active
        dark(r)
        said = [m for level, m in r.told if level == "error" and m.startswith(W.LOST_WORDS)]
        assert len(said) == 1 and said[0].endswith(W.AGAIN_AFTER_WORDS.strip()), (state, r.told)
        assert p.read_bytes() == was
        if state != "armed":
            whole(s.recording)


@pytest.mark.slow
def test_the_control_board_is_lost_in_every_state(rigs, monkeypatch):
    r = rigs()
    for state in STATES:
        _bring_to(r, state, monkeypatch)
        with r.st._lock:
            r.cal.on_device_lost("pico", "the control board disconnected")
        assert r.cal.active == (state in ("solving", "result")), "a result being worked out needs no board"
        dark(r)
        r.cal.cancel()


def test_an_error_in_a_thread_in_every_state(rigs, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    r = rigs()
    for state in STATES:
        _bring_to(r, state, monkeypatch)
        s, (p, was) = r.s, _file_of(r)
        r.told.clear()
        with monkeypatch.context() as m:
            m.setattr(W.SweepSession, "_step", boom)
            if state == "recording":
                _wait(lambda: any(t == sentence(" ".join(W.STOP_WORDS["failed"][1:])) for _, t in r.told), timeout=10, what="the sentence")
                whole(s.recording)
            # it goes on failing: the calibration ends, once, with one sentence
            _wait(lambda: not r.cal.active, timeout=10, what="the end")
            dark(r)
        _wait(lambda: any(t.startswith(W.FAILED_WORDS) for _, t in r.told), timeout=5, what="the notice")
        said = [t for _, t in r.told if t.startswith(W.FAILED_WORDS)]
        assert len(said) == 1 and said[0].endswith(W.FAILED_AFTER_WORDS.strip()) and "boom" not in " ".join(t for _, t in r.told)
        assert p.read_bytes() == was


def test_one_error_while_recording_leaves_a_way_on(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    real, hits = L.LiveSweep.look, []

    def once(self, *a):
        if not hits:
            hits.append(1)
            raise RuntimeError("boom")
        return real(self, *a)

    monkeypatch.setattr(L.LiveSweep, "look", once)
    _wait(lambda: s.state == "armed", timeout=10, what="the stop")
    dark(r)
    assert s.say == " ".join(W.STOP_WORDS["failed"][1:]) and r.cal.active
    r.cal.sweep_record()
    _wait(r.lit, timeout=10, what="the lasers again")


def test_a_fault_switches_the_lasers_off_without_waiting_for_the_app(rigs):
    """The manager's part needs the Studio's lock, which a long request may hold: the lasers do not wait for it."""
    r = rigs()
    s = r.start()
    with r.st._lock:
        threading.Thread(target=lambda: s._fault("failed")).start()
        _wait(lambda: s._stopping is not None and not r.lit(), timeout=2, what="the lasers to go off")
        time.sleep(1.5 * W.PHASE_S)
        assert not r.lit() and s.state == "recording"
    _wait(lambda: s.state == "armed", timeout=5, what="the stop")


@pytest.mark.parametrize("why", ["disk", pytest.param("write", marks=pytest.mark.slow)])
def test_the_disk_gives_up(rigs, monkeypatch, why):
    import cv2

    from ohs.app import live

    r = rigs()
    s = r.start()
    if why == "write":
        monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
    else:
        rec = s._rec
        monkeypatch.setattr(rec, "max_bytes", 1)
        monkeypatch.setattr(rec.writer, "write_frame", lambda *a, **k: time.sleep(0.05))
    _wait(lambda: s.state == "armed", timeout=15, what="the stop")
    dark(r)
    assert s.say == " ".join(W.STOP_WORDS[why][1:]) and ("error", sentence(s.say)) in r.told
    monkeypatch.undo()
    assert live.recording_unfinished(s.recording) is False or why == "disk"
    r.cal.sweep_record()
    _wait(lambda: s.state == "recording" and s.n_kept > 3, timeout=10, what="recording again")


def test_too_little_room_is_said_before_recording(rigs, monkeypatch):
    r = rigs()
    s = r.start(record=False)
    monkeypatch.setattr(W.shutil, "disk_usage", lambda p: SimpleNamespace(free=10_000_000))
    with pytest.raises(ApiError, match="too little free space") as e:
        r.cal.sweep_record()
    assert e.value.hint and s.state == "armed" and s.kept == [] and not r.lit()


def test_the_control_board_does_not_take_a_switch(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    dev, real = r.st.devices, r.st.devices.emitters_to
    monkeypatch.setattr(dev, "emitters_to", lambda levels, **k: real(levels, **k) if not any(levels) else False)
    _wait(lambda: s.state == "armed", timeout=10, what="the stop")
    dark(r)
    assert s.say == " ".join(W.STOP_WORDS["lamps"][1:]) and s.off_confirmed
    monkeypatch.setattr(dev, "emitters_to", lambda levels, **k: False)  # nor an off
    r.cal.cancel()
    assert ("warn", sentence(f"{W.CANCELLED_WORDS} {calib_focus.NOT_OFF_TEXT}{W.KEPT_WORDS}")) in r.told, r.told[-3:]


def test_app_closing_and_disconnecting_switch_the_lasers_off(rigs):
    r = rigs()
    r.start()
    r.st.disconnect()
    dark(r)
    assert any(m.startswith(W.DISCONNECTED_WORDS) for _, m in r.told)
    r.st.connect("camera")
    r.start()
    r.cal.shutdown()
    dark(r)


@pytest.mark.slow
def test_the_last_switch_is_an_off_however_the_end_falls(rigs):
    """Stop, cancel and the lamps' thread at the same moment, many times: the lasers never stay lit."""
    r = rigs()
    r.start(record=False)
    for k in range(6):
        r.cal.sweep_record()
        _wait(r.lit, timeout=10, what="the lasers")
        time.sleep(0.03 * (k % 5))
        both = [threading.Thread(target=f) for f in (r.cal.sweep_stop, lambda: r.s._fault("lamps"))]
        for t in both:
            t.start()
        for t in both:
            t.join()
        _wait(lambda: r.s.state == "armed", timeout=10, what="the stop")
        time.sleep(0.05)
        assert not r.lit(), k
    dark(r)


class Lit:
    """What is lit, looked at every 2 ms."""

    def __init__(self, r: SweepRig) -> None:
        self.r, self.log, self._stop = r, [], threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.log.append((time.perf_counter(), self.r.lit()))
            time.sleep(0.002)

    def after(self, t0: float) -> float:
        """Seconds from ``t0`` until nothing was lit any more."""
        self._stop.set()
        return max((t for t, on in self.log if on), default=t0) - t0


def lit_phase(r: SweepRig) -> None:
    """The beginning of a lit phase."""
    _wait(lambda: not r.lit(), timeout=5, what="a dark phase")
    _wait(r.lit, timeout=5, what="a lit phase")


@pytest.mark.parametrize("end", ["cancel", pytest.param("disconnect", marks=pytest.mark.slow), pytest.param("closing", marks=pytest.mark.slow)])
def test_every_end_switches_the_lasers_off_before_it_waits_for_the_disk(rigs, monkeypatch, end):
    """The recording is written to its end first (16.9 s with a disk that hung for 6): the lasers stayed lit."""
    import cv2

    real, gate = cv2.imwrite, threading.Event()
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: (gate.wait(1.2), real(*a, **k))[1])
    r = rigs()
    r.start()
    seen = Lit(r)
    lit_phase(r)
    t0 = time.perf_counter()
    {"cancel": r.cal.cancel, "disconnect": r.st.disconnect, "closing": r.cal.shutdown}[end]()
    assert time.perf_counter() - t0 > 0.7, "the end does wait for the disk"
    gate.set()
    time.sleep(1.5 * W.PHASE_S)
    assert seen.after(t0) < 0.15


@pytest.mark.parametrize("kind", ["lasers", "check", "focus"])
def test_todays_steps_end_with_the_lasers_off_before_they_wait_for_a_thread(rigs, monkeypatch, kind):
    """Their end joins the thread that looks at the pictures, for up to 10 s, before it switched the lasers off."""
    from ohs.calib import laser_focus

    r = rigs()
    r.cal.start(kind)
    _wait(r.lit, timeout=10, what="the lasers")
    where, name = (laser_focus, "measure") if kind == "focus" else (calib_guide.BoardDetector, "detect")
    real, busy = getattr(where, name), threading.Event()
    monkeypatch.setattr(where, name, lambda *a, **k: (busy.set(), time.sleep(1.2), real(*a, **k))[2])
    assert busy.wait(10.0)
    _wait(r.lit, timeout=5, what="the lasers")
    monkeypatch.setattr(r.cal, "off_now", lambda: None, raising=False)  # the off before the lock: not every end has it (a lost board)
    seen, t0 = Lit(r), time.perf_counter()
    r.cal.cancel()
    assert time.perf_counter() - t0 > 0.3, "the end does wait for the thread"
    time.sleep(0.5)
    assert seen.after(t0) < 0.15


@contextlib.contextmanager
def held(lock, seconds: float = 1.2):
    """Another request has ``lock`` for so long."""
    got = threading.Event()

    def run() -> None:
        with lock:
            got.set()
            time.sleep(seconds)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert got.wait(5)
    yield
    t.join()


@pytest.mark.parametrize("kind, end", [("sweep", "cancel"), ("sweep", "stop"), ("sweep", "disconnect"), ("sweep", "closing"),
                                       ("sweep", "camera lost"), ("sweep", "manager closing"), ("lasers", "cancel"), ("check", "camera lost"), ("focus", "closing")])
def test_an_end_switches_off_before_it_waits_for_another_request(rigs, monkeypatch, kind, end):
    """Everything that ends a step takes ``Studio._lock``: with another request in it (a project moved to the trash on a slow
    disk) the lasers stayed lit, or went on flashing, until that had finished."""
    r = rigs()
    if kind == "sweep":
        r.start()
        lit_phase(r)
    else:
        r.cal.start(kind)
        _wait(r.lit, timeout=10, what="the lasers")
    s = r.s
    with held(r.st._lock):
        seen, t0 = Lit(r), time.perf_counter()
        if end == "camera lost":
            monkeypatch.setattr(r.cam, "read", lambda timeout=1.0: (_ for _ in ()).throw(RuntimeError("unplugged")))
            _wait(lambda: not r.cal.active, timeout=10, what="the end")
        else:
            {"cancel": r.cal.cancel, "stop": r.cal.sweep_stop, "disconnect": r.st.disconnect, "closing": r.st.shutdown,
             "manager closing": r.cal.shutdown}[end]()
    assert seen.after(t0) < 0.3
    if end == "stop":  # and it has ended whole: the step goes on
        assert s.state == "armed" and r.cal.active
        r.cal.sweep_record()
        _wait(r.lit, timeout=5, what="the lasers")
    else:
        assert s.state in ("stopped", "finished") and not r.cal.active and not any(t.is_alive() for t in getattr(s, "_threads", []))


def test_a_cancel_that_finds_the_step_saved_and_a_stop_that_comes_too_late_leave_nothing_half_ended(rigs, monkeypatch, short):
    _made_up_solve(monkeypatch, _result())
    r = rigs()
    s = r.start()
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    out: list = []

    def stop() -> None:
        try:
            out.append(r.cal.sweep_stop())
        except ApiError as e:
            out.append(e.detail)

    with held(r.st._lock, 0.5):
        both = [threading.Thread(target=stop) for _ in range(2)]
        for t in both:
            t.start()
    for t in both:
        t.join(10)
    assert "Nothing is being recorded." in out and len(out) == 2
    _wait(lambda: s.state == "result", timeout=20, what="the result")
    saving, go, real = threading.Event(), threading.Event(), s.mark_saved
    monkeypatch.setattr(s, "mark_saved", lambda saved: (saving.set(), go.wait(5), real(saved)))
    t = threading.Thread(target=r.cal.save)
    t.start()
    assert saving.wait(10)
    c = threading.Thread(target=r.cal.cancel)
    c.start()
    _wait(s._stop.is_set, timeout=5, what="the cancel")
    go.set()
    t.join(10)
    c.join(10)
    assert s.state == "saved" and not r.cal.active and set(_old(r).lasers) == set(LASERS4)
    assert r.start().state == "recording"


def test_nothing_is_recorded_any_more_once_the_end_has_begun(rigs):
    r = rigs()
    s = r.start(record=False)
    ready = s.prepare()
    r.cal.off_now()
    with pytest.raises(ApiError):
        s.begin(*ready)
    assert s.state == "armed" and s.kept == []


def test_lights_out_ends_the_steps_switching_too(rigs):
    r = rigs()
    s = r.start()
    lit_phase(r)
    r.st.lights_out()
    assert not r.lit() and s._stop.is_set(), "else its next switch is refused, and that is told as a fault of the board"
    r.st.shutdown()
    assert s.state == "stopped" and not any("laser switch" in m for _, m in r.told)


def test_closing_switches_off_before_it_waits_for_the_compaction(rigs):
    r = rigs()
    r.start()
    gate = threading.Event()
    r.st.compactor._thread = threading.Thread(target=lambda: gate.wait(1.5), daemon=True)  # a read that hangs
    r.st.compactor._thread.start()
    lit_phase(r)
    seen, t0 = Lit(r), time.perf_counter()
    r.st.shutdown()
    assert time.perf_counter() - t0 > 1.0 and seen.after(t0) < 0.3


def test_closing_switches_a_scans_lasers_off_first_and_saves_it(rigs):
    r = rigs()
    st = r.st
    pid = st.projects.create("Closed")["id"]
    st.start_scan(pid)
    _wait(r.lit, timeout=10, what="the lasers")
    time.sleep(0.5)
    seen, t0 = Lit(r), None

    def late_resume() -> None:  # a request that was under way
        time.sleep(0.4)
        st.devices.scan_emitters_on("markerless")
        st.devices.emitters_to((50.0, 50.0, 0.0))

    with held(st._lock):
        threading.Thread(target=late_resume, daemon=True).start()
        t0 = time.perf_counter()
        st.shutdown()
    assert seen.after(t0) < 0.3
    scan = st.projects.get(pid)["scans"][0]
    assert scan["status"] == "recorded" and scan["n_frames"] > 0 and st.session is None


def test_an_error_while_a_recording_ends_leaves_nothing_lit_and_a_way_on(rigs, monkeypatch):
    """No memory for one more thread: the state had moved on and the off was never reached, so they stayed lit."""
    r = rigs()
    s = r.start()
    monkeypatch.setattr(s, "stop_pressed", lambda: None, raising=False)  # the first off, which covers it as well
    real, rec, close = threading.Thread.start, s._rec, s._rec.close
    rec.closed = 0
    monkeypatch.setattr(rec, "close", lambda **k: (setattr(rec, "closed", rec.closed + 1), close(**k))[1])
    lit_phase(r)

    def start(self) -> None:
        if self.name == "ohs-calib-sweep-close":
            raise RuntimeError("can't start new thread")
        real(self)

    with monkeypatch.context() as m:
        m.setattr(threading.Thread, "start", start)
        with pytest.raises(RuntimeError):
            r.cal.sweep_stop()
    dark(r)
    assert s.state == "armed" and s.say == W.SHORT_TEXT and rec.closed == 1, "its files are closed all the same"
    r.cal.sweep_record()
    _wait(r.lit, timeout=5, what="the lasers")


@pytest.mark.parametrize("kind", ["sweep", "lasers"])
def test_a_lost_control_board_is_not_said_to_be_dark(rigs, kind):
    """Said 0.7 s before its watchdog had switched them off; a board whose program hangs has none."""
    r = rigs()
    if kind == "sweep":
        r.start()
        lit_phase(r)
    else:
        r.cal.start(kind)
        _wait(r.lit, timeout=10, what="the lasers")
    r.told.clear()
    r.sp.port.write = lambda data: (_ for _ in ()).throw(OSError("Write timeout"))
    want = "The control board disconnected. If the lasers are still lit after 2 seconds, unplug the scanner."
    _wait(lambda: any(m.startswith(want + " Check its USB cable, then press Connect again") for _, m in r.told), timeout=10, what="the notice")
    if kind == "lasers":
        assert ("warn", want + " Connect it again before you capture more views.") in r.told
    assert not any("lasers are off" in m and "could not confirm" not in m for _, m in r.told), r.told


def test_a_trigger_press_just_after_it_stopped_by_itself_is_not_a_record(rigs):
    r = rigs()
    s = r.start()
    s._fault("lamps")
    _wait(lambda: any("laser switch" in m for _, m in r.told), timeout=5, what="the stop")
    assert s.state == "armed"
    r.told.clear()
    r.sp.press()  # meant as Stop, a moment late: through the board and the events thread
    _wait(lambda: r.told, timeout=5, what="the notice")
    assert r.told == [("info", sentence(W.STOPPED_PRESS_TEXT))]
    dark(r)
    assert s.state == "armed" and len(s.kept) == 1
    s._t_fault -= 60.0
    r.cal.pressed_at = s._t_fault - 0.5  # down before it stopped, handled long after (another request had the lock)
    r.cal.on_trigger("short")
    assert s.state == "armed"
    r.cal.on_trigger("short")  # a press now is long after it
    assert s.state == "recording"
    s._fault("lamps")
    _wait(lambda: s.state == "armed", timeout=5, what="the stop")
    r.cal.sweep_record()  # the button on the screen is not held up
    assert s.state == "recording"
    r.cal.sweep_stop()  # the person's own stop: the next press records at once
    r.cal.on_trigger("short")
    assert s.state == "recording"


@pytest.mark.parametrize("how", ["failed", "cancelled", "cannot be saved"])
def test_the_trigger_does_not_record_after_a_solve_without_a_result(rigs, monkeypatch, short, how):
    """It may end with nobody at the screen; putting the scanner down then lit the lasers."""
    hold = threading.Event()

    def slowly(kw):
        while not hold.wait(0.02):
            kw["progress"]("cameras", 0.5)

    ran = _made_up_solve(monkeypatch, {"failed": RuntimeError("boom"), "cancelled": slowly, "cannot be saved":
                                       _result([{**CAMERAS_AGAIN, "why": ["swapped"]}], cameras=["swapped"])}[how], _result())
    r = rigs()
    s = r.start()
    _wait(lambda: s.seconds > 0.4, timeout=10, what="a little")
    r.cal.sweep_stop()
    if how == "cancelled":
        _wait(lambda: len(ran) == 1, timeout=10, what="the solve")
        r.cal.on_trigger("short")  # still working
        assert any("still being worked out" in m for _, m in r.told) and s.state == "solving"
        r.st.jobs.cancel(s.job_id)
    _wait(lambda: s.state == "armed", timeout=20, what="the end of the solve")
    for kind in ("short", "long"):
        r.told.clear()
        r.cal.on_trigger(kind)
        assert s.state == "armed" and len(s.kept) == 1 and ("info", sentence(W.SCREEN_PRESS_TEXT)) in r.told
    dark(r)
    r.cal.sweep_record()  # the button on the screen
    assert s.state == "recording"
    monkeypatch.setattr(W, "USABLE_S", 99.0)
    r.cal.on_trigger("short")  # stops it; too short
    assert s.state == "armed"
    r.cal.on_trigger("short")  # and the trigger records as before
    assert s.state == "recording"


@pytest.mark.parametrize("why", ["limit", "silent"])
def test_a_thread_that_hangs_in_a_picture_does_not_keep_them_flashing(rigs, monkeypatch, why):
    """Both rules were looked at by that thread only."""
    r = rigs()
    s = r.start()
    hang, busy = threading.Event(), threading.Event()
    real = calib_guide.BoardDetector.detect
    monkeypatch.setattr(calib_guide.BoardDetector, "detect", lambda *a, **k: (busy.set(), hang.wait(20), real(*a, **k))[2])
    assert busy.wait(5)
    if why == "limit":
        monkeypatch.setattr(W, "MAX_S", s.seconds + 0.3)
    else:
        monkeypatch.setattr(W, "NO_PICTURES_S", 0.5)
        monkeypatch.setattr(s, "on_frame", lambda *a: None)
    try:
        _wait(lambda: s.state != "recording", timeout=4, what="the stop")
        assert s._stopping == why
        dark(r)
    finally:
        hang.set()


def test_the_session_says_whether_the_board_confirmed_the_last_off(rigs, monkeypatch):
    r = rigs()
    s = r.start(record=False)
    said = lambda: s.to_dict()["sweep"]["lasers_off"]  # noqa: E731
    sent: list = []
    real = r.st.hub.publish_json
    monkeypatch.setattr(r.st.hub, "publish_json", lambda m: (sent.append(m["sweep"]["lasers_off"]) if m.get("type") == "calib_session" and
                                                             m.get("sweep") else None, real(m))[1])
    assert said() is True
    r.cal.sweep_record()
    assert said() is None and sent[-1] is None
    _wait(r.lit, timeout=5, what="the lasers")
    r.cal.sweep_stop()
    assert said() is True and sent[-1] is True
    r.cal.sweep_record()
    _wait(r.lit, timeout=5, what="the lasers")
    with monkeypatch.context() as m:
        m.setattr(type(r.st.devices), "emitters_to", lambda self, *a, **k: False)  # the board does not answer
        r.cal.sweep_stop()
        assert said() is False and sent[-1] is False
    s.switch_off()
    assert said() is True
    s.lamps.on = True
    assert said() is False, "lit since"
    s.lamps.on = False
    s.parts = ("cameras",)
    assert said() is None


def test_an_end_switches_off_once_more_after_everything_has_stopped(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    calls, stop, off = [], s.stop, s.switch_off
    monkeypatch.setattr(s, "stop", lambda: (stop(), calls.append("stopped")))
    monkeypatch.setattr(s, "switch_off", lambda: (calls.append("off"), off()))
    r.cal.cancel()
    assert "off" in calls[calls.index("stopped"):], calls


def test_stop_switches_off_by_itself_too(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    monkeypatch.setattr(s, "stop_pressed", lambda: None)  # the off before the lock, which covers it
    lit_phase(r)
    r.cal.sweep_stop()
    assert not r.lit()


def test_stop_alone_switches_the_lasers_off_first_too(rigs, monkeypatch):
    r = rigs()
    s = r.start()
    lit_phase(r)
    monkeypatch.setattr(W, "join_thread", lambda t, timeout: time.sleep(0.3))
    seen, t0 = Lit(r), time.perf_counter()
    s.stop()
    assert seen.after(t0) < 0.15


def test_nothing_is_relit_between_the_first_off_and_the_end(rigs):
    """The end of a solve lights the Lasers step's lasers from a thread of its own, and a view's end does: not once the end began."""
    r = rigs()
    r.cal.start("lasers")
    s = r.s
    _wait(r.lit, timeout=10, what="the lasers")
    r.cal._off_first(s)
    r.cal._emitters_on(s)
    s._relight()
    time.sleep(0.1)
    assert s.state == "capturing" and not r.lit()
    r.cal.cancel()


@pytest.mark.parametrize("how", ["the PC stood still", "an error in the board"])
def test_nothing_lights_the_lasers_again_after_a_safety_stop(rigs, how):
    """The board went dark by itself (its watchdog, an error) and the app lit it again 0.02 to 0.4 s later, on and on."""
    r = rigs()
    s = r.start()
    lit_phase(r)
    if how == "the PC stood still":
        pico, t0 = r.st.devices._conn.pico, time.perf_counter()
        real = pico._send

        def asleep(line):
            while time.perf_counter() - t0 < 2.3:
                time.sleep(0.01)
            return real(line)

        pico._send = asleep
    else:
        with r.sp.lock:
            r.sp.fw.fault("internal", RuntimeError("an error in the board"))
    _wait(lambda: s.state == "armed", timeout=10, what="the stop")
    dark(r)
    words = [" ".join(W.STOP_WORDS[k][1:]) for k in (("safety", "away") if how == "the PC stood still" else ("safety",))]
    assert s.say in words and ("warn", sentence(s.say)) in r.told, s.say
    r.cal.sweep_record()  # the way on: what the board did before does not count any more
    _wait(r.lit, timeout=10, what="the lasers")
    time.sleep(3 * W.PHASE_S)
    assert s.state == "recording"


def test_a_lamps_thread_that_was_away_does_not_go_on():
    sent, stops = [], [0]
    lamps = W.Lamps(sent.append, by_clock=True, stops=lambda: stops[0])
    lamps.ready()
    lamps.wanted = True
    lamps.tick()
    assert sent == [True]
    lamps._ticked -= 1.2
    with pytest.raises(W.LampsStopped) as e:
        lamps.tick()
    assert e.value.why == "away" and sent == [True]
    lamps.off()
    lamps.ready()
    lamps.wanted = True
    lamps._t -= 1.0
    lamps._ticked = time.perf_counter() - 60.0  # away while dark (the PC slept): nobody expects light when it wakes
    n = len(sent)
    with pytest.raises(W.LampsStopped) as e:
        lamps.tick()
    assert e.value.why == "away" and len(sent) == n
    lamps.ready()
    stops[0] = 1
    lamps._t -= 1.0
    n = len(sent)
    with pytest.raises(W.LampsStopped) as e:
        lamps.tick()
    assert e.value.why == "safety" and len(sent) == n


@pytest.mark.parametrize("reply_ms", [pytest.param(5, marks=pytest.mark.slow), pytest.param(20, marks=pytest.mark.slow), 50, 120, pytest.param(200, marks=pytest.mark.slow)])
def test_no_picture_is_kept_under_the_wrong_light_however_late_the_board_answers(monkeypatch, reply_ms):
    """The board switches 3 ms after the command and answers later (54 ms, up to 119 with busy threads): 60 pictures a second, 5 ms
    long, handed out 10 ms after their time. 36 of 255 were told the old light at 50 ms."""
    monkeypatch.setattr(W, "PHASE_S", 0.25)
    truth = [(0.0, False)]

    def send(on):
        time.sleep(0.003)
        truth.append((time.perf_counter(), on))
        time.sleep(reply_ms / 1000.0 - 0.003)

    lamps, stop = W.Lamps(send, by_clock=True), threading.Event()
    lamps.wanted = True

    def run():
        while not stop.is_set():
            stop.wait(min(lamps.tick(), 0.05))

    threading.Thread(target=run, daemon=True).start()
    told, t = [], time.perf_counter() + 0.1
    while len(told) < 180:
        while time.perf_counter() < t + 0.010:
            time.sleep(0.001)
        told.append((t, lamps.light_of(SimpleNamespace(t_host=t, index=0))))
        t += 1 / 60
    stop.set()
    kept = {"dark": 0, "lasers": 0}
    for t, light in told:
        if light is not None:
            kept[light] += 1
            during = {on for a, on in truth if t - 0.005 <= a <= t} | {[on for a, on in truth if a <= t - 0.005][-1]}
            assert during == {light == "lasers"}, (t, light, during)
    assert min(kept.values()) > 20, kept


# --------------------------------------------------------------------------- what else can be pressed
def test_the_other_buttons_say_what_to_do(rigs):
    r = rigs()
    with pytest.raises(ApiError):
        r.cal.sweep_record()
    s = r.start()
    for press in (r.cal.capture, r.cal.imu_start, r.cal.continue_, lambda: r.cal.delete_view(0), lambda: r.cal.set_auto(False),
                  r.cal.solve, r.cal.save, lambda: r.cal.start("lasers"), lambda: r.cal.start("sweep"), r.cal.sweep_record,
                  lambda: r.cal.thumb(0), lambda: r.st.set_emitters({"vertical": 100.0})):
        with pytest.raises(ApiError) as e:
            press()
        assert e.value.status in (404, 409) and s.state == "recording"
    n = len(s.kept)
    r.cal.on_trigger("short")
    assert s.state == "armed"
    r.cal.on_trigger("short")
    assert s.state == "recording" and len(s.kept) == n + 1


def test_the_trigger_never_gives_up_a_result(rigs, monkeypatch, short):
    """Putting the scanner down pressed it: the good result was gone and the lasers lit."""
    _made_up_solve(monkeypatch, _result())
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    n = len(s.kept)
    for kind in ("short", "long"):
        r.told.clear()
        r.cal.on_trigger(kind)
        assert s.state == "result" and s.result["ok"] and len(s.kept) == n and r.told == [("info", sentence(W.RESULT_PRESS_TEXT))]
    time.sleep(0.3)
    assert not r.lit()
    r.cal.save()


def test_record_without_the_control_board_says_so_and_keeps_the_result(rigs, monkeypatch, short):
    """The board lost while the result was shown: Record threw the result away, then blamed the USB cable after 0.6 s, for ever."""
    _made_up_solve(monkeypatch, _result([NEAR], lasers=["missing"]))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    first = s.result
    r.st._handle_lost("pico", "The control board disconnected.")
    assert s.state == "result"
    with pytest.raises(ApiError) as e:
        r.cal.sweep_record()
    assert e.value.detail == W.BOARD_GONE_TEXT and "Save the result or cancel" in e.value.hint and "Connect" in e.value.hint
    assert s.state == "result" and s.result is first and len(s.kept) == 1
    r.cal.save()


def test_a_firmware_too_old_for_the_wiring_is_refused_with_the_scans_own_reason(rigs, monkeypatch):
    from ohs.server.devices import _too_old_words

    r = rigs()
    monkeypatch.setattr(type(r.st.devices), "wiring_too_old", lambda self: "1.1.0")
    with pytest.raises(ApiError) as e:
        r.cal.start("sweep")
    assert (e.value.detail, e.value.hint) == _too_old_words("1.1.0") and not r.cal.active


def test_a_silent_motion_sensor_is_said_and_not_asked_to_turn(rigs):
    """200 s without a reading: "Now turn the scanner quicker" until the 4 minutes were over."""
    live = L.LiveSweep(SPEC, (1280, 800), names=(), paper="letter", parts=("cameras", "imu"))
    ids = np.arange(20, dtype=np.int32)
    views = [S.SweepView(0, k, k, 100.0 + 0.1 * k, "none", S._NO_UV, ids, S._NO_UV, ids) for k in range(60)]
    whats = lambda: [m["what"] for m in live.think(1.0)["missing"] if m["part"] == "imu"]  # noqa: E731
    live.views, live._bare = views[:15], [None] * 15
    assert whats() == ["turning"]
    live.views, live._bare = views, [None] * 60
    assert whats() == ["sensor"] and live.summary["missing"][0]["what"] == "sensor" and live.summary["urgent"] >= 1
    live.add_imu([SimpleNamespace(t_host=105.0, gyro=np.zeros(3))])
    assert whats() == ["turning"]
    r = rigs()  # and one that stops while recording
    s = r.start()
    with r.sp.lock:
        r.sp.fw.imu = None
    _wait(lambda: s._hint is not None and s._hint["what"] == "sensor", timeout=10, what="the hint")


@pytest.mark.parametrize("dn, where, end", [(4.0, "dark", W.EXPOSURE_RANGE[1]), (254.0, "bright", W.EXPOSURE_RANGE[0])])
def test_too_little_or_too_much_light_is_not_told_as_point_at_the_board(rigs, monkeypatch, dn, where, end):
    monkeypatch.setattr(W, "EXPOSURE_STEP_S", 0.05)
    r = rigs()
    r.cam._paper[:] = dn
    r.cam.peak = 0.0
    r.cal.start("sweep")
    s = r.s
    _wait(lambda: r.cam.applied and r.cam.applied[-1] == end, timeout=10, what="the end of the exposure's range")
    text = L.LIGHT_WORDS[where]
    _wait(lambda: r.msgs[-1]["sweep"]["hint"]["text"] == text, timeout=5, what="the hint before Record")
    r.cal.sweep_record()
    _wait(lambda: s.stage == "moving" and s._hint is not None and s._hint["what"] == "lighting", timeout=10, what="the hint")
    time.sleep(0.5)
    assert not any(m["what"] == "board" for m in s._live.summary["missing"]) and r.msgs[-1]["sweep"]["hint"]["text"] == text
    assert not any("light" in m and "Light" not in m for _, m in r.told if m == sentence(calib_guide.MORE_LIGHT_NOTICE)), "said once, as the hint"
    s._light_end = None
    dark_table = StereoFrame(1, 1.0, np.full((400, 640), 15, np.uint8), np.full((400, 640), 15, np.uint8))
    nothing = SimpleNamespace(T_cb=None, ids_l=[])
    assert s._too_little_or_much(dark_table, nothing) is None, "a dark table is not too little light while the exposure can grow"


def test_the_picture_and_the_buttons_go_on_while_record_gets_ready(rigs, monkeypatch, short):
    """The looks of three recordings took 3.7 s to go through, with every lock held."""
    _made_up_solve(monkeypatch, _result([NEAR], lasers=["missing"]))
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r)
    real, inside, go = W.LiveSweep, threading.Event(), threading.Event()
    monkeypatch.setattr(W, "LiveSweep", lambda *a, **k: (inside.set(), go.wait(10.0), real(*a, **k))[2])
    out: list = []

    def press():
        try:
            out.append(r.cal.sweep_record())
        except ApiError as e:
            out.append(e)

    t = threading.Thread(target=press)
    t.start()
    assert inside.wait(5.0)
    n = s._seen_index
    _wait(lambda: s._seen_index > n + 5, timeout=2, what="pictures")
    for lock in (r.st._lock, s._emit_lock, s._lock):
        assert lock.acquire(timeout=0.5)
        lock.release()
    with pytest.raises(ApiError, match="starting already"):
        r.cal.sweep_record()
    r.cal.cancel()  # meanwhile: the recording does not begin any more
    go.set()
    t.join(10.0)
    assert isinstance(out[0], ApiError) and s.state == "stopped" and len(s.kept) == 1 and not r.lit()
    placed = []
    monkeypatch.setattr(S, "place_views", lambda views, *a: placed.append(len(views)))
    old = [S.SweepView(0, k, k, 100.0 + k, "none", S._NO_UV, S._NO_IDS, S._NO_UV, S._NO_IDS, distance_mm=300.0) for k in range(50)]
    real(SPEC, (640, 400), names=(), paper="letter", parts=("cameras",), prior=[S.SweepScan("x", (640, 400), {}, old, {}, 50, {}, 0.0)])
    assert placed == [0], "what the solve has placed is not placed again"


def test_only_another_setup_is_called_other_settings(rigs, monkeypatch, short):
    ran = _made_up_solve(monkeypatch, _result([TURN], imu=["missing"]), np.linalg.LinAlgError("Singular matrix"), _result())
    r = rigs()
    r.start(record=False)
    _record_and_stop(r)
    s = _record_and_stop(r)
    assert s.say.startswith(W.FAILED_SOLVE_TEXT) and len(s.scans) == 2 and len(ran) == 2, "nothing is left out"
    s.scans[0].meta["board_scale"], s.scans[1].meta["board_scale"] = 1.0, 0.97
    r.cal.solve()
    _wait(lambda: s.result["ok"], timeout=10, what="the result")
    assert s.result["notes"] == [W.OTHER_NOTE] and ran[2][0] == [str(s.recording)]


def test_the_messages_have_what_the_screen_draws(rigs):
    r = rigs()
    r.start(record=False)
    _wait(lambda: any(m["kind"] == "sweep" for m in r.msgs), timeout=10, what="a message")
    m = [m for m in r.msgs if m["kind"] == "sweep"][-1]
    assert m["state"] == "armed" and m["sweep"]["hint"]["text"] == W.READY_TEXT and m["sweep"]["seconds"] == 0.0
    r.cal.sweep_record()
    _wait(lambda: r.msgs[-1].get("sweep", {}).get("to_go"), timeout=15, what="the list")
    w = r.msgs[-1]["sweep"]
    assert len(w["map"]["left"]) == len(w["map"]["right"]) == 9 and set(w["tilts"]) == set(S.TILTS) and set(w["distances"]) == set(S.DISTANCES)
    assert [x["name"] for x in w["lasers"]] == LASERS4 and not any(x["near"] or x["far"] for x in w["lasers"])
    _wait(lambda: r.msgs[-1]["sweep"]["hint"]["what"] == "board", timeout=10, what="that the board is not seen")
    d = r.cal.state()
    assert d["kind"] == "sweep" and d["state"] == "recording" and d["guidance"] == W.GUIDANCE_TEXT and d["sweep"]["recordings"]


# --------------------------------------------------------------------------- the result and Save
def _old(r: SweepRig) -> ScannerCalibration:
    return r.st.setup.load_calibration("device")


def test_a_good_result_is_saved_whole(rigs, monkeypatch, short):
    r = rigs()
    _made_up_solve(monkeypatch, _result(in_use={"compared": True, "why": None}))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["compared"] == "Against the calibration in use, on the same pictures, the cameras are as good and the lasers are as good or better."
    before = _old(r).id
    out = r.cal.save()
    new, p = _old(r), r.st.setup.calibration_path("device")
    assert out["session"]["state"] == "saved" and set(new.lasers) == set(LASERS4) and new.imu is not None and new.id != before
    assert set(new.steps) == {"stereo", "lasers", "imu"} and not any("carried" in x for x in new.steps.values())
    assert Path(p).with_name(Path(p).name + ".bak").is_file()
    parts = r.st.setup.state("device")["calibration"]["parts"]
    assert parts["stereo"]["summary"] == "0.11 px from 60 views" and "grade" not in parts["stereo"] and parts["imu"] and parts["lasers"]
    assert not r.cal.active and not r.lit() and r.st.devices.calib.id == new.id


def test_a_part_that_is_not_good_keeps_its_old_calibration(rigs, monkeypatch, short):
    r = rigs()
    old = _old(r)
    new = nominal_calibration((640, 400), lasers=4)
    new.imu.time_offset = 0.123
    _made_up_solve(monkeypatch, _result([TURN], imu=["missing"], calib=ScannerCalibration(old.stereo, new.lasers, new.imu)))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["saves"] == {"now": ["cameras", "lasers"], "anyway": ["cameras", "lasers", "imu"], "kept": ["imu"]}
    assert any("motion sensor calibration" in n for n in s.result["notes"]), s.result
    out = r.cal.save()  # not forced: the cameras and the lasers are good
    got = _old(r)
    assert got.imu.time_offset == old.imu.time_offset and got.steps["imu"]["carried"] and set(got.lasers) == set(LASERS4)
    assert any("motion sensor calibration was carried over" in n for n in out["session"]["saved"]["notes"])


def test_save_anyway_keeps_the_grade_and_cameras_that_are_not_good_need_it(rigs, monkeypatch, short):
    r = rigs()
    more = {"part": "cameras", "what": "more", "have": 40, "want": None}
    _made_up_solve(monkeypatch, _result([more, TURN], cameras=["loose"], imu=["missing"]))
    r.start(record=False)
    s, (p, was) = _record_and_stop(r), _file_of(r)
    assert s.result["grade"] == "usable" and s.result["saves"]["now"] == []
    with pytest.raises(ApiError, match="only usable"):
        r.cal.save()
    assert p.read_bytes() == was and s.state == "result"
    r.cal.save(force=True)
    parts = r.st.setup.state("device")["calibration"]["parts"]
    assert parts["stereo"]["grade"] == "usable" and parts["imu"]["grade"] == "usable" and "grade" not in parts["lasers"]


def test_a_part_with_nothing_old_is_dropped_and_said(rigs, monkeypatch, short):
    r = rigs()
    old = _old(r)
    ScannerCalibration(old.stereo, {}, None).save(r.st.setup.calibration_path("device"))
    _made_up_solve(monkeypatch, _result([NEAR, TURN], lasers=["missing"], imu=["missing"]))
    r.start(record=False)
    _record_and_stop(r)
    notes = r.cal.save()["session"]["saved"]["notes"]
    assert "The lasers are not calibrated yet." in notes and "The motion sensor is not calibrated yet." in notes
    assert _old(r).lasers == {} and _old(r).imu is None


def test_a_failed_write_harms_nothing_and_can_be_tried_again(rigs, monkeypatch, short):
    from ohs.app import capture

    r = rigs()
    _made_up_solve(monkeypatch)
    r.start(record=False)
    s, (p, was) = _record_and_stop(r), _file_of(r)
    with monkeypatch.context() as m:
        m.setattr(capture, "save_calibration", lambda *a: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(ApiError, match="could not be saved"):
            r.cal.save()
    assert p.read_bytes() == was and s.state == "result"
    r.cal.save()


def test_save_anyway_keeps_an_older_part_that_a_poor_one_would_replace_and_says_everything(rigs, monkeypatch, short):
    """A motion sensor just called wrong replaced the older one, and a laser without a plane was dropped, both without a word."""
    r = rigs()
    old = _old(r)
    new = nominal_calibration((640, 400), lasers=4)
    new.imu.time_offset = 0.123
    del new.lasers["vertical_2"]
    lost = {"part": "lasers", "what": "laser", "where": "vertical_2", "distance": None}

    def result(deg):
        res = _result([lost, IMU_AGAIN], lasers=["missing"], imu=["solve", "kept_out"], calib=ScannerCalibration(old.stereo, dict(new.lasers), new.imu))
        res.report["imu"]["kept_out"]["median_residual_deg"] = deg
        return res

    _made_up_solve(monkeypatch, result(0.8))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["parts"]["imu"]["grade"] == s.result["parts"]["lasers"]["grade"] == "poor"
    assert s.result["saves"] == {"now": ["cameras"], "anyway": ["cameras"], "kept": ["lasers", "imu"]}
    notes = r.cal.save(force=True)["session"]["saved"]["notes"]
    got = _old(r)
    assert got.imu.time_offset == old.imu.time_offset and set(got.lasers) == set(old.lasers)
    assert "The new calibration of the motion sensor is poor, so the older one was kept." in notes
    assert "The new calibration of the lasers is poor, so the older one was kept." in notes and any("carried over" in n for n in notes)
    # no older ones: written, with their grade, and each missing laser by its name
    ScannerCalibration(old.stereo, {}, None).save(r.st.setup.calibration_path("device"))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["saves"] == {"now": ["cameras"], "anyway": ["cameras", "lasers", "imu"], "kept": []}
    notes = r.cal.save(force=True)["session"]["saved"]["notes"]
    assert _old(r).imu.time_offset == 0.123 and "vertical_2" not in _old(r).lasers
    assert "The second vertical laser could not be calibrated from these recordings, so it is missing now." in notes
    assert "The new calibration of the motion sensor is only poor." in notes
    # a usable one does replace an older one, and that is said
    old.save(r.st.setup.calibration_path("device"))
    _made_up_solve(monkeypatch, result(0.3))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["saves"]["anyway"] == ["cameras", "imu"]
    notes = r.cal.save(force=True)["session"]["saved"]["notes"]
    assert _old(r).imu.time_offset == 0.123
    assert "The older calibration of the motion sensor was replaced by the new one, which is only usable." in notes


def test_a_disk_full_just_after_the_file_is_the_usual_sentence(rigs, monkeypatch, short):
    r = rigs()
    _made_up_solve(monkeypatch)
    r.start(record=False)
    s = _record_and_stop(r)
    with monkeypatch.context() as m:
        m.setattr(type(r.st.setup.store), "_save", lambda self: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        with pytest.raises(ApiError, match="could not be saved") as e:
            r.cal.save()
    assert e.value.hint and s.state == "result"
    assert r.cal.save()["session"]["state"] == "saved"


def test_worse_than_in_use_is_said_before_saving(rigs, monkeypatch, short):
    r = rigs()
    _made_up_solve(monkeypatch, _result(in_use={"compared": True, "why": None}, worse=["rows_px", "fit_px"], lasers_worse=["horizontal_2"]))
    r.start(record=False)
    s = _record_and_stop(r)
    assert s.result["worse"] == ["cameras", "lasers"]
    assert s.result["verdict"].endswith("the cameras are worse and the second horizontal laser is worse.")


@pytest.mark.parametrize("why, calib", [(["swapped"], True), (["not_solved", "missing"], False)])
def test_what_cannot_be_used_is_never_saved(rigs, monkeypatch, short, why, calib):
    again = {"part": "cameras", "what": "again", "why": why[:1], "where": None, "recordings": None}
    res = _result([again], cameras=why)
    if not calib:
        res = S.SweepResult(None, False, [{"part": "cameras", "what": "more", "have": 2, "want": 12}],
                            {"cameras": _part(False, why), "lasers": _part(False, ["no_cameras"]), "imu": _part(False, ["no_cameras"]), "in_use": None})
    _made_up_solve(monkeypatch, res)
    r = rigs()
    r.start(record=False)
    s = _record_and_stop(r, "armed")
    assert s.result["grade"] == "failed" and s.say == s.result["verdict"] and s.to_dict()["sweep"]["can_record"]
    with pytest.raises(ApiError):
        r.cal.save(force=True)


# --------------------------------------------------------------------------- over HTTP, and the whole on the simulator
def test_the_routes(tmp_path, sim_rec):  # noqa: F811
    requests = pytest.importorskip("requests")
    from test_server_calibration import _app

    from ohs.server.testing import ServerThread

    app = _app(tmp_path, tmp_path / "demo", camera_factory=lambda _c: SweepCamera(None), pico_factory=lambda _c: (_ for _ in ()).throw(ConnectionError("no")))
    with ServerThread(app) as srv:
        def post(path, body=None):
            return requests.post(srv.url + path, json=body, timeout=30)

        assert post("/api/calibration/sweep/record").status_code == 409
        assert post("/api/device/connect", {"source": "camera"}).status_code == 200
        assert post("/api/calibration/start", {"kind": "sweep"}).json()["state"] == "armed"
        _wait(lambda: app.state.studio.calibration.session.size is not None, timeout=10, what="a picture")
        assert post("/api/calibration/sweep/record").json()["state"] == "recording"
        assert post("/api/calibration/sweep/stop").json()["sweep"]["say"] == W.SHORT_TEXT
        assert post("/api/calibration/cancel").json()["state"] == "idle"


def test_the_simulated_hand_goes_where_it_is_asked_and_its_motion_sensor_follows():
    from ohs.sim.board_camera import SimBoardCamera

    cam = SimBoardCamera("sweep", realtime=False, seed=4)
    tour, t = cam._tour, 20.0
    assert max(tour.px_moved(0.1 * k, 0.1 * k + 0.1) for k in range(25)) < 2.0  # it holds still first
    speeds = [tour.px_moved(0.1 * k, 0.1 * k + 0.1) * 10 for k in range(30, 200)]
    assert 40 < np.median(speeds) < 100

    def at(entry, ok):
        nonlocal t
        cam.sweep_hint(entry)
        end = t + 40.0
        while t < end:
            t += 0.25
            T = tour.T_cb(t)[0]
            face = SimpleNamespace(face=-T[:3, 2], tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(T[2, 2]))))))
            c = T[:3, :3] @ tour.half + T[:3, 3]
            uv = c[:2] / c[2] * tour.K[0, 0] + tour.K[:2, 2]
            if ok(S._tilt_name(face, 20.0), float(np.linalg.norm(c)), [int(uv[0] / 1280 * 3), int(uv[1] / 800 * 3)]):
                return True
        return False

    for way in S.TILTS:
        assert at(_m("tilt", way), lambda tilt, z, where: tilt == way), way
    for where in ([0, 0], [2, 0], [1, 2]):
        assert at({**_m("place", where), "picture": "left"}, lambda tilt, z, got: got == where), where
    assert at(_m("distance", "near"), lambda tilt, z, where: z < 300) and at(_m("distance", "far"), lambda tilt, z, where: z >= 400)
    cam.sweep_hint(_m("turning", None, "imu"))
    tour.T_cb(t + 20.0)
    samples = [s for k in range(60) for s in cam.feed.take(100.0 + (t + 20.0) * (k + 1) / 60)[0]]
    ts = np.array([s.t_host for s in samples])
    assert (np.diff(ts) > 0).all() and abs(len(ts) / (ts[-1] - ts[0]) - 416) < 10
    quick = np.linalg.norm([s.gyro for s in samples if s.t_host > ts[-1] - 14.0], axis=1)
    assert tour.turned == 1 and np.sqrt((quick ** 2).mean()) > 0.3


@pytest.mark.slow
def test_a_simulated_session_is_good_at_the_first_try(tmp_path):
    """The scene the app's demo uses: the hand follows the hints, it stops by itself, and the result is near the truth."""
    from test_server_calibration import _app

    app = _app(tmp_path, tmp_path / "demo")
    st = app.state.studio
    from ohs.server.demo import DemoParams, demo_path, generate_demo

    generate_demo(demo_path(tmp_path / "demo"), DemoParams(n_frames=12, image_size=(640, 400)))
    st.startup()
    try:
        st.connect("sim")
        st.calibration.start("sweep")
        s = st.calibration.session
        _wait(lambda: s.size is not None, timeout=20, what="a picture")
        st.calibration.sweep_record()
        _wait(lambda: s.state != "recording", timeout=900, what="the recording to stop by itself")
        assert W.MIN_S <= s.seconds < W.MAX_S - 1.0, s.seconds
        _wait(lambda: s.state not in ("solving", "recording"), timeout=900, what="the result")
        assert s.state == "result" and s.result["ok"], (s.say, s.result)
        e = s.result["sim_truth_values"]
        assert abs(e["stereo"]["baseline_err_mm"]) < 0.3 and e["stereo"]["row_err_p95_px"] < 0.3
        out = st.calibration.save()
        saved = ScannerCalibration.load(out["session"]["saved"]["path"])
        assert set(saved.lasers) == {"vertical", "horizontal"} and saved.imu is not None
    finally:
        st.shutdown()
