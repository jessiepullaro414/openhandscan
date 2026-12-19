"""Depth nearer than the matcher's cut, on the frames that need it (ohs.vision.near_depth, ohs.app.pipeline "Near
depth"; owner's scan 14, 2026-12-16: the part came nearer than 150 mm, dropped out of the depth, and the tracker slid
along the cloth and lost the scan for good).

The form under test: a quarter-size check on every frame decides; a frame it switches on gets its depth from the
pipeline's own matcher searching down to the near limit (2 f B / W) instead of 150 mm; every other frame's depth is
made exactly as without it. The check counts textured pixels only. Nothing is merged, no second matcher makes depth.

Scenes are ray-cast here (planes and spheres with world-fixed texture, 2x supersampled, sensor noise 2 DN) with the
owner's scanner's focal length and baseline, at the pipeline's size; the pipeline's rectification is bypassed (the
pairs are rectified already). Guards: a near plane gets its depth, with the wide matcher's own sigma; a pair with
nothing near gives the same arrays and never makes the wide matcher; beside a near block a far periodic background
keeps its values and a dark plain one gets no more false surface than beside a far block (the first form's faults,
slide_rev synth.py); with nothing near (a dark wall, a laser line on it, stripes) no near surface appears; a simulated
scan that comes to 120 mm keeps tracking (and loses it without the near search), and the pass at given poses fuses
the same depth; the switch's hysteresis is the same on a replay, is forgotten where it must be, and a pass at given
poses switches as the tracked pass did after an untracked frame; the depth cache's key names the wide search; a wide
matcher that fails leaves the ordinary one and says why; the live path (half size, depth begun ahead) checks before
the job starts; marker mode and positioning on targets stay off unless asked; the report says the effective near
limit."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from ohs.vision.near_depth import NearDepth, near_limit_mm

pytest.importorskip("open3d")

F_FULL, B = 1105.93, 59.94  # the owner's scanner (scan 14's calibration)
CUT = 150.0


def same_sigma(a, b, backend):
    """The processor's sub-pixel step (a Lucas-Kanade refiner in threads) does not give the same sigma twice: the same
    estimator on the same pair twice differs on a few hundred pixels by up to 0.002 mm (near2 diag3, part A; so does
    the tree before this change). Exact on the graphics card; on the processor where they are set, and within 0.01 mm."""
    if backend != "cpu":
        return np.array_equal(a, b)
    return np.array_equal(a > 0, b > 0) and np.allclose(a, b, rtol=0, atol=0.01)


# =============================================================================================== scenes
_GRID: np.ndarray | None = None
CELL = 0.4  # mm: texture cells over X -300..300, Y -200..200


def _noise(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    global _GRID
    if _GRID is None:
        g = np.random.default_rng(7).normal(0, 1, (1000, 1500)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        _GRID = g / g.std()
    gx = np.clip((X + 300.0) / CELL, 0, _GRID.shape[1] - 2).astype(np.float32)
    gy = np.clip((Y + 200.0) / CELL, 0, _GRID.shape[0] - 2).astype(np.float32)
    return cv2.remap(_GRID, gx, gy, cv2.INTER_LINEAR)


def tex_random(X, Y, Z):
    return 128 + 50 * _noise(X + 0.6 * Z, Y - 0.4 * Z)


def tex_stripes(P):
    return lambda X, Y, Z: 128 + 70 * np.tanh(3 * np.sin(2 * np.pi * X / P)) + 10.5 * _noise(X, Y)


def tex_plain(level):
    return lambda X, Y, Z: np.full_like(X, float(level))


def tex_laser_line(level, x0=20.0):
    """A plain background with one laser line on it (bright, 0.8 mm wide, along Y at X = ``x0``)."""
    return lambda X, Y, Z: float(level) + 200.0 * np.exp(-(((X - x0) / 0.4) ** 2))


class Plane:
    def __init__(self, z, tex, xr=(-1e9, 1e9), yr=(-1e9, 1e9)):
        self.z, self.tex, self.xr, self.yr = float(z), tex, xr, yr

    def t(self, o, dx, dy):
        t = np.full(dx.shape, (self.z - o[2]), np.float64)
        X, Y = o[0] + t * dx, o[1] + t * dy
        ok = (t > 1) & (X >= self.xr[0]) & (X <= self.xr[1]) & (Y >= self.yr[0]) & (Y <= self.yr[1])
        return np.where(ok, t, np.inf)


class Sphere:
    def __init__(self, c, r, tex):
        self.c, self.r, self.tex = np.asarray(c, float), float(r), tex

    def t(self, o, dx, dy):
        oc = np.asarray(o, float) - self.c
        a = dx * dx + dy * dy + 1.0
        b = dx * oc[0] + dy * oc[1] + oc[2]
        disc = b * b - a * (oc @ oc - self.r * self.r)
        t = (-b - np.sqrt(np.maximum(disc, 0))) / a
        return np.where((disc > 0) & (t > 1), t, np.inf)


def render(objs, K, size, cam, ss=2):
    """Picture (float) and depth along the axis of a camera at ``cam`` (no rotation)."""
    W, H = size
    u = (np.arange(W * ss) + 0.5) / ss - 0.5
    v = (np.arange(H * ss) + 0.5) / ss - 0.5
    dx = np.broadcast_to(((u - K[0, 2]) / K[0, 0])[None, :], (H * ss, W * ss))
    dy = np.broadcast_to(((v - K[1, 2]) / K[1, 1])[:, None], (H * ss, W * ss))
    best = np.full(dx.shape, np.inf)
    img = np.full(dx.shape, 20.0, np.float32)
    for ob in objs:
        t = ob.t(cam, dx, dy)
        closer = t < best
        if closer.any():
            X, Y, Z = cam[0] + t * dx, cam[1] + t * dy, cam[2] + t
            fin = np.isfinite(t)
            val = ob.tex(np.where(fin, X, 0).astype(np.float32), np.where(fin, Y, 0).astype(np.float32),
                         np.where(fin, Z, 0).astype(np.float32))
            img = np.where(closer, val, img)
            best = np.where(closer, t, best)
    img = cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    z = best[ss // 2::ss, ss // 2::ss]
    return img, np.where(np.isfinite(z), z, 0.0)


def pair(pipe, objs, cam=(0.0, 0.0, 0.0), seed=0):
    """The rectified pair a pipeline sees of ``objs`` from ``cam`` and the true depth of its left picture."""
    K, size, base = pipe.K, pipe.image_size, float(pipe.baseline)
    c = np.asarray(cam, float)
    L, Z = render(objs, K, size, c)
    R, _ = render(objs, K, size, c + np.array([base, 0.0, 0.0]))
    rng = np.random.default_rng(seed)
    L = np.clip(L + rng.normal(0, 2, L.shape), 0, 255).astype(np.uint8)
    R = np.clip(R + rng.normal(0, 2, R.shape), 0, 255).astype(np.uint8)
    return L, R, Z


def frame(L, R, index=0, t=0.0):
    from ohs.types import StereoFrame

    return StereoFrame(index, t, L, R)


def make_pipe(scale=0.5, near="auto", **kw):
    """A pipeline at ``scale`` with the default matcher settings (the processor or the graphics card as OHS_COMPUTE
    says) and the owner's focal length and baseline, lasers and gyro off, that takes rectified pairs."""
    from ohs.app.pipeline import FramePipeline, PipelineParams
    from ohs.sim.nominal import nominal_calibration

    calib = nominal_calibration(fx=F_FULL, baseline=B)
    pipe = FramePipeline(calib, PipelineParams(scale=scale, use_lasers=False, use_imu=False, near_depth=near, **kw))
    pipe.rectifier.rectify = lambda a, b: (a, b)
    return pipe


def near_block():
    return Plane(125.0, tex_random, xr=(-10, 30), yr=(-80, 80))


# =============================================================================================== the check
def test_near_limit_comes_from_the_calibration():
    z = near_limit_mm(F_FULL, B, 1280)
    assert 103 < z < 104.2
    assert near_limit_mm(F_FULL / 2, B, 640) == pytest.approx(z)


def test_the_switch_holds_at_the_line():
    w = NearDepth.wanted
    assert w(0.03, 0.02, False) and not w(0.029, 0.02, False)
    assert w(0.02, 0.01, True) and not w(0.02, 0.01, False)  # held once on, not switched on
    assert not w(0.014, 0.01, True) and not w(0.5, 0.004, True)  # off below the hold line
    assert not w(0.5, 0.009, False)  # too small a share of the picture to switch on


# =============================================================================================== one frame
def test_a_near_plane_gets_its_depth_with_the_wide_matchers_own_sigma():
    from ohs.vision.depth import DepthEstimator

    z = 125.0
    with make_pipe(recon="confidence") as pipe:
        L, R, Z = pair(pipe, [Plane(z, tex_random)], seed=1)
        res = pipe.process(frame(L, R))
        assert res.extra["near"]["wide"] and res.extra["near"]["share"] > 0.5
        d = float(pipe.K[0, 0]) * float(pipe.baseline) / z
        u = np.arange(L.shape[1])[None, :].repeat(L.shape[0], 0)
        overlap = u >= d + 8
        got = res.depth[overlap]
        good = np.abs(got - z) < 0.01 * z
        assert good.mean() > 0.6, f"only {good.mean():.0%} of the overlap has the near depth"
        assert np.count_nonzero((got > 0) & ~good) < 0.01 * got.size
        assert not np.any(res.depth[u < d - 4] > 0)  # no depth where no match can exist
        # the depth and its sigma are the wide matcher's own, untouched (its near end, its hole factor)
        wide = DepthEstimator(pipe.K, pipe.baseline, replace(pipe.depth_params, min_depth_mm=pipe.near.z_min))
        dw, sw = wide.compute_with_sigma(L, R)
        assert np.array_equal(res.depth, dw) and same_sigma(res.sigma, sw, wide.backend)
        assert res.extra["depth_profile"] == wide.sigma_profile
        assert pipe.fusion_params.depth_min_mm <= pipe.near.z_min and pipe.track_fusion_params.depth_min_mm <= pipe.near.z_min
    with make_pipe(near="off") as off:
        # the ordinary search has no right value there (what it gives is wrong, 150 to 450 mm: 2.6 % of the overlap on
        # the processor, 8.8 % on the card, as before this change)
        got = off.process(frame(L, R)).depth[overlap]
        assert np.count_nonzero(np.abs(got - z) < 0.01 * z) < 0.01 * overlap.sum()


def test_nothing_near_gives_the_same_arrays_and_never_makes_the_wide_matcher(monkeypatch):
    from ohs.app import pipeline as P

    made = []
    real = P.DepthEstimator

    class Counted(real):
        def __init__(self, *a, **k):
            made.append(1)
            super().__init__(*a, **k)

    objs = [Sphere((0, 0, 420), 150, tex_random), Plane(400.0, tex_random)]
    with make_pipe(near="off", recon="confidence") as off:
        L, R, _ = pair(off, objs, seed=2)
        a = off.process(frame(L, R))
    monkeypatch.setattr(P, "DepthEstimator", Counted)
    with make_pipe(recon="confidence") as on:
        assert len(made) == 1  # the ordinary matcher only
        b = on.process(frame(L, R))
        assert np.array_equal(a.depth, b.depth) and same_sigma(a.sigma, b.sigma, on.depth_estimator.backend)
        assert len(made) == 1 and on._wide is None and not (b.extra.get("near") or {}).get("wide")


def _false_and_kept(scene, scale):
    out = {}
    for near in ("off", "auto"):
        with make_pipe(scale=scale, near=near) as pipe:
            L, R, Z = pair(pipe, scene, seed=3)
            res = pipe.process(frame(L, R))
            D = res.depth
            tol = np.maximum(1.0, 0.01 * Z)
            far = Z >= CUT
            blk = cv2.dilate(((Z > 0) & (Z < CUT)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            out[near] = {"far_right": int(((D > 0) & far & (np.abs(D - Z) <= tol)).sum()),
                         "false_near": int(((D > 0) & (D < CUT) & ~blk).sum()),
                         "block_right": int(((D > 0) & (Z > 0) & (Z < CUT) & (np.abs(D - Z) <= tol)).sum()),
                         "wide": bool((res.extra.get("near") or {}).get("wide")), "px": int(D.size)}
    return out


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_a_far_periodic_background_beside_a_near_block_keeps_its_values(scale):
    r = _false_and_kept([near_block(), Plane(400.0, tex_stripes(60.0))], scale)
    assert r["auto"]["far_right"] >= 0.97 * r["off"]["far_right"], r  # the first form lost 78k of them (full size)
    assert r["auto"]["false_near"] <= 0.002 * r["auto"]["px"], r
    assert r["auto"]["block_right"] > 20 * max(r["off"]["block_right"], 1) and r["auto"]["wide"], r


def _beside(zb, near, scale):
    """Wrong depth on a dark plain background (300 mm) beside a block at ``zb``, off the block's (5x5 dilated) outline."""
    blockp = Plane(zb, tex_random, xr=(-10, 30), yr=(-80, 80))
    with make_pipe(scale=scale, near=near) as pipe:
        L, R, Z = pair(pipe, [blockp, Plane(300.0, tex_plain(12))], seed=3)
        res = pipe.process(frame(L, R))
    D = res.depth
    blk = cv2.dilate(((Z > 0) & (Z < 299)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    wrong = (D > 0) & ~blk & (np.abs(D - Z) > np.maximum(1.0, 0.01 * Z))
    right = (D > 0) & (Z < 299) & (np.abs(D - Z) <= np.maximum(1.0, 0.01 * Z))
    return int(wrong.sum()), int(right.sum()), bool((res.extra.get("near") or {}).get("wide"))


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_a_dark_plain_background_beside_a_near_block_gets_no_more_false_surface_than_beside_a_far_one(scale):
    # Any matcher fattens a block into a background without texture at the block's own depth. Measured wrong pixels,
    # near search beside a block at 125 mm against the ordinary search beside one at 170 mm (near2 q4.log; laptop):
    # processor 5330 / 10617 (half size), 6035 / 13695 (full); graphics card 5182 / 5179 (full). The near search may
    # not do worse than that by more than 0.1 % of the picture (the spread between the two matchers); the first form
    # put 7.8 % / 17.6 % of the picture there (slide_rev synth1)
    wrong_near, right_near, wide = _beside(125.0, "auto", scale)
    px = int(1280 * 800 * scale * scale)
    wrong_far, right_far, _ = _beside(170.0, "off", scale)
    assert wide and right_near > 0.9 * right_far, (right_near, right_far)
    assert wrong_near <= wrong_far + 0.001 * px, (wrong_near, wrong_far, px)


@pytest.mark.parametrize("scale", [0.5, 1.0])
@pytest.mark.parametrize("name", ["dark", "laser", "P3_300", "P3_400", "P6_300", "P6_400", "P12_300", "P12_400",
                                  "P25_300", "P25_400", "P60_300", "P60_400"])
def test_nothing_near_in_view_adds_no_near_surface(name, scale):
    """Nothing nearer than 300 mm: a dark plain wall or one laser line on it never switches the check on (it counts
    textured pixels only); stripes may (their period aliases in the quarter-size check), but the frame then keeps its
    right values and gets no near surface, except where the stripes are too fine for the ordinary search too."""
    if name == "dark":
        scene, z = [Plane(300.0, tex_plain(12))], 300.0
    elif name == "laser":
        scene, z = [Plane(300.0, tex_laser_line(15))], 300.0
    else:
        P, z = (float(v) for v in name[1:].split("_"))
        scene = [Plane(z, tex_stripes(P))]
    got = {}
    for near in ("off", "auto"):
        with make_pipe(scale=scale, near=near) as pipe:
            L, R, Z = pair(pipe, scene, seed=4)
            res = pipe.process(frame(L, R))
        D = res.depth
        got[near] = {"right": int(((D > 0) & (np.abs(D - z) <= 0.01 * z)).sum()), "false_near": int(((D > 0) & (D < CUT)).sum()),
                     "wide": bool((res.extra.get("near") or {}).get("wide")), "px": int(D.size)}
    if name in ("dark", "laser"):
        assert not got["auto"]["wide"], got
    # P3 at 400 mm switches the check on with nothing near (the 3 mm stripes alias at its quarter size: share 0.08 at
    # full size, 0.84 at half). Right pixels of the near search against the ordinary one there (near2 q4.log; laptop):
    # processor 1.003 (full), graphics card 0.959 (683678 of 712762, full: its census search over 512 disparities finds
    # more look-alike matches in fine stripes). Every other case 0.99-1.0. Limit: the card's 0.959 less 2 points; the
    # first form lost 9 % of P60 at 400 mm
    assert got["auto"]["right"] >= 0.94 * got["off"]["right"], got
    if got["off"]["right"] > 0.5 * got["off"]["px"]:  # stripes the ordinary search resolves
        assert got["auto"]["false_near"] <= 0.002 * got["auto"]["px"], got


# =============================================================================================== a scan
def _approach():
    """A big sphere with four bumps; the camera comes from 250 mm to 120 mm off its front, moves sideways there,
    and goes back."""
    R = 150.0
    C = np.array([0.0, 0.0, 250.0 + R])
    objs = [Sphere(C, R, tex_random)]
    for a, b in ((0.22, 0.12), (-0.18, 0.2), (0.05, -0.25), (-0.25, -0.1)):
        dv = np.array([a, b, -1.0])
        objs.append(Sphere(C + (R - 6.0) * dv / np.linalg.norm(dv), 16.0, tex_random))
    cams = [np.array([3 * np.sin(k / 3), 2 * np.cos(k / 4), 10.0 * k]) for k in range(14)]  # to z 130
    for k in range(1, 9):
        cams.append(cams[13] + np.array([3.0 * min(k, 9 - k), 0.0, 0.0]))
    for k in range(1, 10):
        cams.append(cams[21] - np.array([0.0, 0.0, 12.0 * k]))
    return objs, cams


@pytest.fixture(scope="module")
def approach():
    with make_pipe() as pipe:
        objs, cams = _approach()
        frames = [frame(*pair(pipe, objs, c, seed=10 + k)[:2], index=k, t=k / 30.0) for k, c in enumerate(cams)]
    return frames, cams


def _run(frames, near):
    out = []
    with make_pipe(near=near) as pipe:
        for f in frames:
            res = pipe.process(f)
            out.append((res.track.ok, np.asarray(res.track.T_wc, float).copy(), res.depth,
                        bool((res.extra.get("near") or {}).get("wide"))))
    return out


def test_a_scan_that_comes_to_120_mm_keeps_tracking_and_the_pass_at_given_poses_fuses_the_same_depth(approach):
    frames, cams = approach
    fix = _run(frames, "auto")
    # the tracker's first pose is the identity: the path is measured from the first camera (at y = 2 mm)
    err = [float(np.linalg.norm(T[:3, 3] - (c - cams[0]))) for (_, T, _, _), c in zip(fix, cams)]
    assert all(ok for ok, *_ in fix), [ok for ok, *_ in fix]
    # Up to 7.3 mm while the camera moves sideways at 114 mm from the sphere (frames 14-21, processor; near2 q2.log):
    # the depth there is right on 99 % of its pixels, the tracker flags the frames weak ("turn": a sideways move
    # before a sphere is nearly a turn about its centre), and the path comes back to 0.3 mm on the way out. So the
    # whole path is held under 10 mm and the way back under 1.5 mm
    assert max(err) < 10.0 and max(err[22:]) < 1.5, np.round(err, 1)
    assert any(w for *_, w in fix) and not fix[0][3]
    off = _run(frames, "off")
    lost = [k for k, (ok, *_) in enumerate(off) if not ok]
    assert len(lost) >= 5, lost  # without the near search the scan is lost there (9 frames, processor)
    # Make mesh's later passes fuse at the poses found: the same depth, frame by frame (switched the same way)
    with make_pipe(tracking=False) as later:
        assert later.near is not None  # "auto" is on there too (tracking off)
        for f, (_, T, D, w) in zip(frames, fix):
            res = later.process(f, pose=T)
            assert np.array_equal(res.depth, D) and bool((res.extra.get("near") or {}).get("wide")) == w


# =============================================================================================== the switch's memory
class _Scripted:
    """A near check that reports the given shares in turn (the switch is NearDepth.wanted's)."""

    def __init__(self, real, shares):
        self.real, self.shares, self.i = real, list(shares), 0
        self.cut, self.z_min = real.cut, real.z_min

    def check(self, left, right, was_on=False):
        from ohs.vision.near_depth import NearCheck

        s = self.shares[self.i % len(self.shares)]
        self.i += 1
        return NearCheck(s, s, NearDepth.wanted(s, s, was_on))


def test_the_switch_is_the_same_on_a_replay_and_forgets_where_it_must():
    # one static plane, fused at a given pose (the same picture again and again cannot be tracked: a plane leaves the
    # tracker without a hold along it, and an untracked frame clears the switch's memory)
    shares = [0.0, 0.02, 0.05, 0.02, 0.02, 0.01, 0.02]
    expect = [False, False, True, True, True, False, False]
    eye = np.eye(4)
    with make_pipe(tracking=False) as pipe:
        L, R, _ = pair(pipe, [Plane(300.0, tex_random)], seed=5)

        def run(p):
            p.near = _Scripted(p.near, shares)
            return [bool((p.process(frame(L, R, i, i / 30.0), pose=eye).extra.get("near") or {}).get("wide"))
                    for i in range(len(shares))]

        assert run(pipe) == expect
        with make_pipe(tracking=False) as again:
            assert run(again) == expect  # a replay of the same frames
        pipe.near = _Scripted(pipe.near.real, [0.05, 0.02])
        pipe.process(frame(L, R, 10, 1.0), pose=eye)
        pipe.forget_near()  # a rewind, a cut
        assert not pipe.process(frame(L, R, 11, 1.1), pose=eye).extra["near"]["wide"]
        pipe.near.i = 0
        pipe.process(frame(L, R, 12, 1.2), pose=eye)
        pipe.mark_lost("test")
        assert not pipe.process(frame(L, R, 13, 1.3), pose=eye).extra["near"]["wide"]


# =============================================================================================== the depth cache
def test_the_cache_key_names_the_wide_search(tmp_path):
    from ohs.app.pipeline import depth_cache_key
    from ohs.app.process import DepthCache

    # the ordinary pipeline fuses at a given pose: it cannot track the near plane it has no depth of, and only frames
    # that are tracked (or fused at a pose) are kept
    with make_pipe(near="off", tracking=False) as off, make_pipe() as on:
        Lf, Rf, _ = pair(on, [Plane(300.0, tex_random)], seed=6)
        Ln, Rn, _ = pair(on, [Plane(125.0, tex_random)], seed=7)
        far, near = frame(Lf, Rf, 0), frame(Ln, Rn, 1)
        assert depth_cache_key(on, far) == depth_cache_key(off, far)  # an ordinary frame: the key as before
        assert depth_cache_key(on, near, wide=True) != depth_cache_key(on, near)
        # a cache made without the wide search is not used for a frame that is switched on
        c = DepthCache(tmp_path / "dc")
        off.depth_cache = c
        assert off.process(near, pose=np.eye(4)).track.ok
        c.flush()
        on.depth_cache = c
        got = on.process(near)
        c.flush()
        assert c.stats()["hits"] == 0 and got.extra["near"]["wide"] and np.count_nonzero(got.depth > 0) > 0.3 * got.depth.size
    with make_pipe() as again:
        again.depth_cache = c
        res = again.process(near)
        assert c.stats()["hits"] == 1 and np.array_equal(res.depth, got.depth) and res.extra["near"]["wide"]
    c.remove()


def test_a_pass_at_given_poses_that_finds_the_frame_kept_does_not_make_the_wide_matcher(tmp_path):
    from ohs.app.process import DepthCache

    c = DepthCache(tmp_path / "dc")
    with make_pipe() as first:
        Ln, Rn, _ = pair(first, [Plane(125.0, tex_random)], seed=7)
        near = frame(Ln, Rn, 1)
        first.depth_cache = c
        made = first.process(near)
        c.flush()
        assert made.extra["near"]["wide"] and first._wide is not None
    with make_pipe(tracking=False) as later:
        later.depth_cache = c
        res = later.process(near, pose=np.eye(4))
        assert c.stats()["hits"] == 1 and np.array_equal(res.depth, made.depth) and res.extra["near"]["wide"]
        assert later._wide is None  # found kept: its matcher (1.1 GB on a graphics card at full size) is never made
        # the near check itself was read too, not made again: the same numbers, so the same switch
        assert c.stats()["near_hits"] == 1 and res.extra["near"] == made.extra["near"]
    c.remove()


# =============================================================================================== the wide matcher fails
def test_when_the_wide_matcher_fails_the_frame_is_redone_on_the_ordinary_one_and_the_report_says_why():
    with make_pipe(near="off", recon="confidence") as off:
        L, R, _ = pair(off, [Plane(125.0, tex_random)], seed=11)
        want = off.process(frame(L, R)).depth
    with make_pipe(recon="confidence") as pipe:
        wide = pipe._wide_matcher()

        def fails(*a, **k):  # as the graphics card's matcher raises (it has no processor fallback of its own)
            raise RuntimeError("the GPU matcher failed on a test card (out of memory)")

        wide.compute_with_sigma = wide.compute = wide.start = fails
        res = pipe.process(frame(L, R, 0, 0.0))
        assert not res.extra["near"]["wide"] and "out of memory" in res.extra["near"]["why_not"]
        assert np.array_equal(res.depth, want)  # the ordinary matcher's depth, the frame made again
        assert pipe._wide is None and pipe.depth_estimator is not None
        res2 = pipe.process(frame(L, R, 1, 0.1))  # not tried again
        assert not res2.extra["near"]["wide"] and pipe._wide is None
        rep = pipe.near_report()
        assert "out of memory" in rep["why_not"] and rep["near_limit_mm"] == 150.0 and rep["frames_wide"] == 0


# =============================================================================================== later passes
def test_a_pass_at_given_poses_switches_each_frame_as_the_tracked_pass_did_also_after_an_untracked_frame():
    from ohs.types import TrackResult

    shares = [0.05, 0.02, 0.02, 0.02, 0.05, 0.02]  # frame 2 is not tracked: the switch forgets it there
    with make_pipe() as pipe:
        L, R, _ = pair(pipe, [Plane(300.0, tex_random)], seed=12)
        pipe.near = _Scripted(pipe.near, shares)

        def track(depth, t, *a, **k):  # a stand-in for the tracker (a static plane cannot be tracked): frame 2 is lost
            return TrackResult(np.eye(4), abs(t - 2 / 30.0) > 1e-9, {"reason": "test"})

        pipe._track_markerless = track
        tracked = [pipe.process(frame(L, R, i, i / 30.0)) for i in range(len(shares))]
    seen = [bool((r.extra.get("near") or {}).get("wide")) for r in tracked]
    assert seen == [True, True, True, False, True, True], seen
    with make_pipe(tracking=False) as later:  # the frames with a pose; process_recording forgets after the gap
        later.near = _Scripted(later.near, [s for i, s in enumerate(shares) if i != 2])
        again = []
        for i, r in enumerate(tracked):
            if not r.track.ok:
                continue
            if i == 3:
                later.forget_near()
            again.append(bool((later.process(frame(L, R, i, i / 30.0), pose=r.track.T_wc).extra.get("near") or {}).get("wide")))
    assert again == [w for i, w in enumerate(seen) if i != 2]


def test_process_recording_forgets_the_switch_after_a_frame_without_a_pose(tmp_path, monkeypatch):
    from ohs.app import pipeline as PL
    from ohs.app.process import ProcessParams, process_recording
    from ohs.io.recording import RecordingReader
    from recordings import scan_recording

    rec = scan_recording(tmp_path / "rec", n_frames=5, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    idx = [int(i) for i in RecordingReader(rec).indices]
    calls, at = [], {"i": None}
    real_process, real_forget = PL.FramePipeline.process, PL.FramePipeline.forget_near

    def process(self, frame, *a, **k):
        at["i"] = int(frame.index)
        return real_process(self, frame, *a, **k)

    def forget(self):
        calls.append(at["i"])
        return real_forget(self)

    monkeypatch.setattr(PL.FramePipeline, "process", process)
    monkeypatch.setattr(PL.FramePipeline, "forget_near", forget)
    poses = {i: np.eye(4) for i in idx if i != idx[2]}
    process_recording(rec, tmp_path / "out", params=ProcessParams(export=()), poses=poses)
    # before frame idx[3] is processed (at given poses every frame is selected): the last frame processed is idx[1]
    assert [c for c in calls if c is not None] == [idx[1]], calls


# =============================================================================================== live
def test_the_live_scan_checks_the_frame_begun_ahead_before_its_job_starts():
    from ohs.app.config import Config
    from ohs.app.live import PipelineProcessor
    from ohs.app.pipeline import FramePipeline
    from ohs.sim.nominal import nominal_calibration

    calib = nominal_calibration(fx=F_FULL, baseline=B)
    cfg = Config()
    pp = PipelineProcessor(calib, cfg, use_imu=False, use_lasers=False).params()
    assert pp.scale == 0.5

    def live():
        pipe = FramePipeline(calib, pp)
        pipe.rectifier.rectify = lambda a, b: (a, b)
        return pipe

    with live() as a:
        assert a.near is not None and a.near.z_min == pytest.approx(near_limit_mm(F_FULL, B, 1280))
        Lf, Rf, _ = pair(a, [Plane(300.0, tex_random)], seed=8)
        Ln, Rn, _ = pair(a, [Plane(125.0, tex_random)], seed=9)
        f0, f1 = frame(Lf, Rf, 0, 0.0), frame(Ln, Rn, 1, 0.1)
        a.process(f0, ahead=lambda: f1)
        assert a.ahead_frame is f1 and a._ahead.est is a._wide is not None  # begun on the wide matcher
        r1 = a.process(f1)
        assert r1.extra.get("depth_ahead") and r1.extra["near"]["wide"]
    with live() as b:
        b.process(f0)
        r1b = b.process(f1)  # the same frame made in its own turn
    assert np.array_equal(r1.depth, r1b.depth)
    cfg.live.depth_min_mm = 200.0  # a near limit a person set keeps its meaning
    with FramePipeline(calib, PipelineProcessor(calib, cfg, use_imu=False, use_lasers=False).params()) as c:
        assert c.near is None


# =============================================================================================== where it is off
def test_marker_mode_and_positioning_on_targets_stay_off_unless_asked(tmp_path, monkeypatch):
    from ohs.app import process as P
    from ohs.app.pipeline import FramePipeline, PipelineParams, default_depth_params
    from ohs.sim.nominal import nominal_calibration
    from recordings import scan_recording

    calib = nominal_calibration(fx=F_FULL, baseline=B)
    with FramePipeline(calib, PipelineParams(mode="markers", use_lasers=False)) as m:
        assert m.near is None and m.fusion_params.depth_min_mm == 120.0
    with FramePipeline(calib, PipelineParams(mode="markers", use_lasers=False, near_depth="on")) as m:
        assert m.near is not None
    own = replace(default_depth_params(1.0), min_depth_mm=200.0)  # a near limit a person set
    with FramePipeline(calib, PipelineParams(use_lasers=False, depth=own)) as o:
        assert o.near is None and o.fusion_params.depth_min_mm == 120.0
    rec = scan_recording(tmp_path / "rec", n_frames=4, image_size=(640, 400), realistic=True, seed=1, depth_every=0,
                         light="in_turn")
    seen = []

    class Stop(Exception):
        pass

    def spy(calib, params, *a, **k):
        seen.append(params.near_depth)
        raise Stop

    monkeypatch.setattr(P, "FramePipeline", spy)
    for setting in ("auto", "on"):
        with pytest.raises(Stop):
            P.process_recording(rec, tmp_path / f"out_{setting}", params=P.ProcessParams(
                pipeline=PipelineParams(mode="dots", near_depth=setting)))
    assert seen == ["off", "on"]


def test_the_report_says_the_effective_near_limit(tmp_path):
    from ohs.app.process import ProcessParams, process_recording
    from ohs.io.recording import RecordingReader
    from recordings import scan_recording

    rec = scan_recording(tmp_path / "rec", n_frames=4, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    rep = process_recording(rec, tmp_path / "out", params=ProcessParams(export=("ply",)))
    nd = rep["params"]["near_depth"]
    st = RecordingReader(rec).calibration().stereo
    assert nd["setting"] == "auto" and nd["on"] is True and nd["cut_mm"] == 150.0
    assert nd["near_limit_mm"] < 150.0 and nd["frames_checked"] == rep["frames"]["processed"]
    assert nd["near_limit_mm"] == pytest.approx(rep["params"]["fusion"]["depth_min_mm"], abs=0.01)
    assert st is not None


def test_wall_and_hole_readings_use_the_near_end_the_scans_frames_reached(tmp_path):
    """A wall 120 mm away in a scan whose frames were searched down to 104 mm is in range: the readings' matcher runs
    down to the near end the scan's report names (ohs.server.processing._frames_inputs)."""
    import threading
    from types import SimpleNamespace

    from ohs.server.processing import ProcessManager
    from recordings import scan_recording

    rec = scan_recording(tmp_path / "rec", n_frames=2, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    (tmp_path / "s" / "track").mkdir(parents=True)
    (tmp_path / "s" / "track" / "trajectory.csv").write_text("index,t,ok\n")
    sp = SimpleNamespace(recording_dir=rec, dir=tmp_path / "s", result_dir=tmp_path / "s" / "result",
                         lock=threading.Lock(), state={})
    depth = {"min_depth_mm": 150.0, "max_depth_mm": 450.0}
    near = {"on": True, "near_limit_mm": 103.6, "frames_wide": 12}
    got, why = ProcessManager._frames_inputs(None, sp, {"params": {"depth": depth, "near_depth": near}})
    assert why is None and got["depth_range"] == (103.6, 450.0)
    got, _ = ProcessManager._frames_inputs(None, sp, {"params": {"depth": depth, "near_depth": {**near, "frames_wide": 0}}})
    assert got["depth_range"] == (150.0, 450.0)
    assert ProcessManager._frames_inputs(None, sp, {"params": {}})[0] is None


def test_where_the_frames_looked_from_counts_the_near_views():
    from ohs.server.processing import measured_depth_range

    depth = {"min_depth_mm": 150.0, "max_depth_mm": 450.0}
    near = {"on": True, "near_limit_mm": 103.6, "frames_wide": 12}
    assert measured_depth_range({"params": {"depth": depth}}) == (150.0, 450.0)  # an older report
    assert measured_depth_range({"params": {"depth": depth, "near_depth": near}}) == (103.6, 450.0)
    assert measured_depth_range({"params": {"depth": depth, "near_depth": {**near, "frames_wide": 0}}}) == (150.0, 450.0)
    assert measured_depth_range({"params": {}}) is None
