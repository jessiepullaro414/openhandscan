"""The compiled laser point steps (``native/src/points.rs``) against the Python and SciPy code they stand in for.

Every number must be the same, bit for bit (``np.array_equal``): the stereo residual, the right camera's
measurement, the depth check, and ``laser_points`` as a whole, on synthetic scenes (with ties, boundaries, holes and
bad numbers) and, where the kept recording exists, on its real laser lines. Skipped where the module is not built."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ohs.vision.laser as L
from ohs.types import LaserPlane

native = pytest.importorskip("ohs_native")
pytestmark = pytest.mark.skipif(not hasattr(native, "stereo_residual"), reason="the module is built without the laser points")

RECORDING = Path("C:/Users/Garage/OpenHandScan/projects/test-4792/scans/scan-20261216-161108/recording")

K = np.array([[1010.0, 0.0, 641.3], [0.0, 1012.5, 402.1], [0.0, 0.0, 1.0]])
BASELINE = 59.94447831327668
PLANES = {  # the owner's four sheets (the recording's calibration)
    "vertical": LaserPlane("vertical", np.array([0.93675056, -0.16222214, 0.31013282]), -106.86733835689353),
    "horizontal": LaserPlane("horizontal", np.array([-0.05841938, -0.99619011, -0.06474904]), -61.588115397776214),
    "vertical_2": LaserPlane("vertical_2", np.array([-0.94551207, -0.11495639, 0.30461771]), -51.44714402327078),
    "horizontal_2": LaserPlane("horizontal_2", np.array([0.20600345, 0.9409725, 0.26857648]), -79.06934276758201),
}


def _both(monkeypatch: pytest.MonkeyPatch, fn):
    monkeypatch.setattr(L, "_NATIVE", False)
    ref = fn()
    monkeypatch.setattr(L, "_NATIVE", native)
    return ref, fn()


def _same(a, b) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a, b, equal_nan=True)


def _count_calls(monkeypatch: pytest.MonkeyPatch, names=("stereo_residual", "right_candidates", "depth_check")):
    calls = dict.fromkeys(names, 0)
    for name in names:
        fn = getattr(native, name)

        def spy(*a, _fn=fn, _n=name, **kw):
            calls[_n] += 1
            return _fn(*a, **kw)
        monkeypatch.setattr(native, name, spy, raising=False)
    return calls


def test_stereo_residual_boundary_and_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """With K = 1 and no baseline a point (x, y, 1) asks exactly at (x, y): the compiled search gives
    cKDTree's distances, also at and next to the tolerance's edge."""
    rng = np.random.default_rng(1)
    eye = np.eye(3)
    R = np.round(rng.uniform(0, 120, (600, 2)), 1)
    R = np.vstack([R, R[:50]])  # the same point twice
    qs = []
    for tol in (1.5, 1.0, 0.75):
        for _ in range(400):
            a = R[rng.integers(len(R))]
            ang = rng.uniform(0, 2 * np.pi)
            for r in (tol, np.nextafter(tol, 0), np.nextafter(tol, 9), tol * 0.5):
                qs.append((tol, a + r * np.array([np.cos(ang), np.sin(ang)])))
        for dx, dy in ((0.9, 1.2), (1.5, 0.0), (0.0, 1.5), (0.6, 0.8), (1.2, 0.9)):  # edges that are exact decimals
            for a in R[:30]:
                qs.append((tol, a + np.array([dx, dy])))
                qs.append((tol, a - np.array([dx, dy])))
    for tol in (1.5, 1.0, 0.75):
        Q = np.array([q for t, q in qs if t == tol])
        P = np.column_stack([Q, np.ones(len(Q))])
        ref, got = _both(monkeypatch, lambda P=P, tol=tol: L.stereo_residual(P, R, eye, 0.0, tol))
        _same(ref, got)
        assert np.isfinite(ref).sum() > 100 and np.isinf(ref).sum() > 20


def test_stereo_residual_bad_points(monkeypatch: pytest.MonkeyPatch) -> None:
    R = np.random.default_rng(2).uniform(0, 1280, (300, 2))
    P = np.random.default_rng(3).uniform(-100, 100, (500, 3)) + np.array([0, 0, 250.0])
    P[::7] = np.nan
    P[3::11, 2] = -5
    P[5::13, 2] = 0.0
    ref, got = _both(monkeypatch, lambda: L.stereo_residual(P, R, K, BASELINE, 1.5))
    _same(ref, got)
    for P0, R0 in ((P[:0], R), (P, R[:0])):
        ref, got = _both(monkeypatch, lambda P0=P0, R0=R0: L.stereo_residual(P0, R0, K, BASELINE, 1.5))
        _same(ref, got)


def _scene(seed: int, planes=("vertical", "vertical_2", "horizontal", "horizontal_2")):
    """Left and right lines of a bumpy surface 200-380 mm away, on the given sheets, with noise, gaps, segments,
    a few glints and the right lines' points moved a little."""
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    left = {"vertical": [], "horizontal": []}
    right = {"vertical": [], "horizontal": []}
    seg_l = {"vertical": [], "horizontal": []}
    seg_r = {"vertical": [], "horizontal": []}
    for si, name in enumerate(planes):
        pl = PLANES[name]
        n, d = pl.normal, pl.d
        fam = L.line_family(name)
        t = np.arange(0, 800 if fam == "vertical" else 1280)
        t = t[rng.random(len(t)) > 0.1]
        z = 290 + 60 * np.sin(t / rng.uniform(30, 90)) + rng.normal(0, 0.5, len(t))
        if fam == "vertical":
            v = t.astype(float)
            y = (v - cy) * z / fy
            x = -(n[1] * y + n[2] * z + d) / n[0]
            u = fx * x / z + cx
        else:
            u = t.astype(float)
            x = (u - cx) * z / fx
            y = -(n[0] * x + n[2] * z + d) / n[1]
            v = fy * y / z + cy
        for side, store, seg in ((0, left, seg_l), (1, right, seg_r)):
            uu = u - (fx * BASELINE / z if side else 0.0)
            vv = v.copy()
            if fam == "vertical":
                uu = uu + rng.normal(0, 0.15 if side == 0 else 0.3, len(uu))
            else:
                vv = vv + rng.normal(0, 0.15 if side == 0 else 0.3, len(vv))
            pts = np.stack([uu, vv], axis=1)
            cut = np.concatenate([[0], np.cumsum(np.abs(np.diff(t)) > 1)])
            store[fam].append(pts)
            seg[fam].append(cut + 1000 * si)
    glints = rng.uniform([0, 0], [1280, 800], (30, 2))
    out = []
    for store, seg in ((left, seg_l), (right, seg_r)):
        arrays = {}
        for fam in ("vertical", "horizontal"):
            pts = np.vstack(store[fam] + [glints[:15]]) if store[fam] else np.zeros((0, 2))
            sg = np.concatenate(seg[fam] + [np.arange(15) + 99999]) if store[fam] else np.zeros(0, int)
            arrays[fam] = (pts, sg.astype(np.int32))
        out.append(L.LaserLines(arrays["vertical"][0], arrays["horizontal"][0], np.ones(len(arrays["vertical"][0])),
                                np.ones(len(arrays["horizontal"][0])), arrays["vertical"][1], arrays["horizontal"][1]))
    return out


def _depth(seed: int):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:800, 0:1280]
    depth = (290 + 60 * np.sin(yy / 40.0) + rng.normal(0, 1.0, (800, 1280))).astype(np.float32)
    depth[rng.random((800, 1280)) < 0.1] = 0  # holes
    depth[:, :60] = 0
    sigma = rng.uniform(0.3, 1.2, (800, 1280)).astype(np.float32)
    return depth, sigma


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("which", ["all", "one_per_family"])
@pytest.mark.parametrize("with_depth", [False, True])
def test_laser_points_are_the_same(monkeypatch: pytest.MonkeyPatch, seed: int, which: str, with_depth: bool) -> None:
    names = ("vertical", "vertical_2", "horizontal", "horizontal_2") if which == "all" else ("vertical_2", "horizontal")
    planes = {k: PLANES[k] for k in names}
    ll, lr = _scene(seed, names)
    depth, sigma = _depth(seed) if with_depth else (None, None)
    img = np.zeros((800, 1280), np.uint8)
    calls = _count_calls(monkeypatch)

    def run():
        rej: dict[str, int] = {}
        gaps: dict[str, list] = {}
        left_out: dict = {}
        pts = L.laser_points(img, img, K, BASELINE, planes, L.LaserParams(), lines_left=ll, lines_right=lr, depth=depth,
                             depth_sigma=sigma, rejected=rej, depth_gaps=gaps, left_out_counts=left_out)
        return pts, rej, gaps, left_out

    (p0, r0, g0, o0), (p1, r1, g1, o1) = _both(monkeypatch, run)
    assert r0 == r1 and o0 == o1
    assert p0.keys() == p1.keys()
    for k in p0:
        _same(p0[k], p1[k])
    assert sum(len(v) for v in p0.values()) > 100  # the comparison is of something
    assert g0.keys() == g1.keys()
    for k in g0:
        for a, b in zip(g0[k], g1[k]):
            _same(a, b)
    assert calls["stereo_residual"] > 0 and calls["right_candidates"] > 0
    assert (calls["depth_check"] > 0) == with_depth


def test_left_out_sheet_and_no_right_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sheet left out (the label rules with the left-out tree) and a pass without a right picture."""
    names = ("vertical", "vertical_2", "horizontal", "horizontal_2")
    ll, lr = _scene(11, names)
    depth, sigma = _depth(11)
    img = np.zeros((800, 1280), np.uint8)
    for right, skip in ((lr, ("vertical_2",)), (None, ()), (lr, ("horizontal",))):
        def run(right=right, skip=skip):
            counts: dict = {}
            pts = L.laser_points(img, img, K, BASELINE, PLANES, L.LaserParams(), lines_left=ll, lines_right=right,
                                 depth=depth, depth_sigma=sigma, exclude=skip, left_out_counts=counts)
            return pts, counts
        (p0, c0), (p1, c1) = _both(monkeypatch, run)
        assert c0 == c1 and p0.keys() == p1.keys()
        for k in p0:
            _same(p0[k], p1[k])


def test_triangulate_right_directly_and_with_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    ll, lr = _scene(5, ("vertical_2",))
    plane = PLANES["vertical_2"]
    uv, R, seg = ll.vertical, lr.vertical, lr.vertical_segment
    for R2, seg2 in ((R, seg), (np.vstack([R, R[:200]]), np.concatenate([seg, seg[:200]])), (R, None),
                     (R, seg.astype(np.float64))):
        (P0, ok0), (P1, ok1) = _both(monkeypatch, lambda R2=R2, seg2=seg2: L.triangulate_right(uv, plane, K, BASELINE, R2, seg2))
        _same(P0, P1)
        _same(ok0, ok1)
        assert ok0.sum() > 100
    # a K that is not float64 stays in Python, and the answer is what it was
    K32 = K.astype(np.float32)
    (P0, ok0), (P1, ok1) = _both(monkeypatch, lambda: L.triangulate_right(uv, plane, K32, BASELINE, R, seg))
    _same(P0, P1)


@pytest.mark.parametrize("offset", [None, 3, 9])
@pytest.mark.parametrize("use_sigma", [False, True])
@pytest.mark.parametrize("cap", [None, 5.0, 0.4])
def test_depth_check_directly(monkeypatch: pytest.MonkeyPatch, offset, use_sigma: bool, cap) -> None:
    rng = np.random.default_rng(4)
    depth, sigma = _depth(4)
    P = np.column_stack([rng.uniform(-200, 200, 4000), rng.uniform(-150, 150, 4000), rng.uniform(200, 380, 4000)])
    P[::17] = np.nan
    P[3::19, 2] = -1.0
    P[5::23, 0] = 1e7  # far outside the picture
    P[7::29, 2] = 1e-3
    sg = sigma if use_sigma else None
    for k, mn in ((4.0, 1.0), (2.0, 0.3), (0.0, 0.0)):
        ref, got = _both(monkeypatch, lambda k=k, mn=mn: L.depth_check(P, depth, K, sg, k, mn, offset, cap_mm=cap))
        _same(ref, got)
        assert ref.any() and (~ref).any()
    # other map types stay in Python
    for d2 in (depth.astype(np.float64), np.asfortranarray(depth)):
        ref, got = _both(monkeypatch, lambda d2=d2: L.depth_check(P, d2, K, sg, 4.0, 1.0, offset, cap_mm=cap))
        _same(ref, got)


def test_switched_off_gives_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(L, "_NATIVE", False)
    calls = _count_calls(monkeypatch)
    ll, lr = _scene(2, ("vertical_2",))
    L.laser_points(np.zeros((800, 1280), np.uint8), None, K, BASELINE, {"vertical_2": PLANES["vertical_2"]},
                   lines_left=ll, lines_right=lr)
    assert not any(calls.values())


@pytest.mark.skipif(not RECORDING.exists(), reason="the kept recording is not on this PC")
def test_the_kept_recording_gives_the_same_points(monkeypatch: pytest.MonkeyPatch) -> None:
    from ohs.app.pipeline import FramePipeline, PipelineParams
    from ohs.io.recording import RecordingReader

    rd = RecordingReader(str(RECORDING))
    pl = FramePipeline(rd.calibration(), PipelineParams(tracking=False))
    n = 0
    for i in np.linspace(0, len(rd) - 1, 6).astype(int):
        f = rd.frame(int(i))
        left, right = pl.rectifier.rectify(f.left, f.right)
        ll = L.extract_laser_lines(left, pl.laser_params)
        lr = L.extract_laser_lines(right, pl.laser_params)
        rng = np.random.default_rng(int(i))
        depth = (290 + 20 * rng.random(left.shape[:2])).astype(np.float32)  # a stand-in depth map
        depth[rng.random(left.shape[:2]) < 0.2] = 0
        for dep in (None, depth):
            def run(dep=dep):
                rej: dict[str, int] = {}
                return L.laser_points(left, right, pl.K, pl.baseline, pl._laser_planes, pl.laser_params, lines_left=ll,
                                      lines_right=lr, depth=dep, depth_sigma=None, rejected=rej, exclude=pl._laser_skip), rej
            (p0, r0), (p1, r1) = _both(monkeypatch, run)
            assert r0 == r1 and p0.keys() == p1.keys()
            for k in p0:
                _same(p0[k], p1[k])
                n += len(p0[k])
    assert n > 0
