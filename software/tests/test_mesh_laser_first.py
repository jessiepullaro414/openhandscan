"""The laser lines decide where the surface is (ohs.mesh.laser_first): a gap is closed only where lines run on across it, a
wrong level is corrected, and what the lines cannot vouch for stays as it is: thin parts, ribs, grooves, slots, a stretch of
the scan whose path is off. First whole scans, then the guards one by one."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ohs.mesh import fill_holes
from ohs.mesh import laser_first as lf
from ohs.mesh.laser_first import LaserFirstParams, surface_from_lasers
from ohs.mesh.topology import face_areas, vertex_normals

pytest.importorskip("open3d")
HALF = 30  # mm: the plate's half size
P0 = LaserFirstParams()


def sheet(height=lambda x, y: 0.0 * x, up=True, without=None, h=1.0, half=HALF):
    """A square sheet of triangles with edges ``h`` at ``height(x, y)``, facing up or down; no faces where ``without(x, y)``."""
    g = np.arange(-half, half + h / 2, h)
    x, y = np.meshgrid(g, g, indexing="ij")
    V = np.stack([x, y, height(x, y) * np.ones_like(x)], axis=-1).reshape(-1, 3)
    n = len(g)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None]).reshape(-1)
    F = np.concatenate([np.stack([a, a + n, a + n + 1], 1), np.stack([a, a + n + 1, a + 1], 1)])
    if without is not None:
        c = V[F].mean(axis=1)
        F = F[~without(c[:, 0], c[:, 1])]
        used = np.unique(F)
        V, F = V[used], np.searchsorted(used, F)
    return V, F if up else F[:, ::-1]


def both(*meshes):
    n = np.cumsum([0] + [len(V) for V, _ in meshes])
    return np.concatenate([V for V, _ in meshes]), np.concatenate([F + k for (_, F), k in zip(meshes, n)])


def scan(height, seconds=36.0, side=1.0, seen=None, start=0.0, seed=0, fps=12.0, ways=(0, 1)):
    """Two crossing lines per frame, points every 0.5 mm at ``height(x, y, t)``, the camera 250 mm above (``side`` 1) or
    below (-1), wandering; ``seen(x, y, t)``: which points there are; ``ways``: along x, along y. The arguments of the step."""
    rng = np.random.default_rng(seed)
    t = start + np.arange(int(seconds * fps)) / fps
    eye = np.stack([70 * np.sin(0.5 * t), 70 * np.cos(0.37 * t), side * 250.0 + 0 * t], axis=1)
    s = np.arange(-HALF, HALF + 0.1, 0.5)
    P, fr, la = [], [], []
    for f in range(len(t)):
        for i, k in enumerate(ways):
            o = np.full_like(s, rng.uniform(-HALF, HALF))
            x, y = (s, o) if k == 0 else (o, s)
            z = height(x, y, t[f]) + rng.normal(0, 0.03, len(s))
            ok = np.ones(len(s), bool) if seen is None else seen(x, y, t[f])
            P.append(np.stack([x, y, z * np.ones_like(x)], 1)[ok])
            fr.append(np.full(ok.sum(), f))
            la.append(np.full(ok.sum(), i))
    return dict(P=np.concatenate(P), frame=np.concatenate(fr), laser=np.concatenate(la), frame_time=t, frame_eye=eye)


def add(a, b):
    n = len(a["frame_time"])
    return dict(P=np.concatenate([a["P"], b["P"]]), frame=np.concatenate([a["frame"], b["frame"] + n]),
                laser=np.concatenate([a["laser"], b["laser"]]), frame_time=np.concatenate([a["frame_time"], b["frame_time"]]),
                frame_eye=np.concatenate([a["frame_eye"], b["frame_eye"]]))


def run(mesh, lines, **kw):
    return surface_from_lasers(*mesh, **lines, params=LaserFirstParams(**kw))


def unchanged(r, mesh):
    """Nothing was changed, and the report says so."""
    q = r.report
    return (not q["changed"] and q["used"] == [] and bool(q["reason"]) and q["moved_mm2"] == q["closed_mm2"] == q["cut_mm2"] == 0.0
            and np.array_equal(r.V, mesh[0]) and np.array_equal(r.F, mesh[1]) and np.array_equal(r.source, np.arange(len(mesh[0]))))


def flat(x, y, t):
    return 0.0 * x


def disc(cx, cy, r):
    return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r


LUMP, GAP = disc(-16, -16, 8), disc(-16, -16, 7)  # what the step rightly corrects, away from what it must leave alone


# --------------------------------------------------------------------------- what it is for
def test_a_gap_is_closed_only_where_lines_cross_it():
    a, b = disc(-12, 0, 6), disc(14, 4, 6)
    mesh = sheet(without=lambda x, y: a(x, y) | b(x, y))
    r = run(mesh, scan(flat, seen=lambda x, y, t: ~disc(14, 4, 9)(x, y)))
    c = r.V[r.F[r.first_new:]].mean(axis=1)
    assert r.report["used"] == ["close"] and len(c)
    assert np.hypot(c[:, 0] + 12, c[:, 1]).max() < 8.0  # nothing in the gap no line crossed
    assert np.abs(c[:, 2]).max() < 0.15
    assert r.report["closed_mm2"] > 0.8 * np.pi * 36
    assert np.array_equal(r.F[: len(mesh[1])], mesh[1]) and np.array_equal(r.V[: len(mesh[0])], mesh[0])
    assert (r.source[: len(mesh[0])] == np.arange(len(mesh[0]))).all() and (r.source[len(mesh[0]):] == -1).all()


@pytest.mark.parametrize("h", [0.5, 1.0])
def test_a_wrong_level_goes_to_where_the_lasers_saw_the_surface(h):
    lump = disc(2, 3, 9)
    mesh = sheet(lambda x, y: 3.0 * lump(x, y), h=h, half=20)
    r = run(mesh, scan(flat))
    assert r.report["used"] == ["move"]
    assert np.percentile(np.abs(r.V[:, 2]), 99) < 0.15 and np.abs(mesh[0][:, 2]).max() == 3.0
    far = ~disc(2, 3, 16)(mesh[0][:, 0], mesh[0][:, 1])
    assert np.array_equal(r.V[far], mesh[0][far])


def test_a_real_step_stays():
    step = lambda x, y, t=0: 3.0 * disc(2, 3, 9)(x, y)  # noqa: E731
    mesh = sheet(step)
    assert unchanged(run(mesh, scan(step)), mesh)


# --------------------------------------------------------------------------- what it must leave alone
@pytest.mark.parametrize("wall", [0.5, 2.0])
def test_a_thin_plate_seen_from_both_sides_stays_as_it_is(wall):
    """The path was off by 1.2 mm while the front was scanned: the front's lines all lie behind it, on a thin plate
    even behind the back."""
    up, down = wall / 2, -wall / 2
    mesh = both(sheet(lambda x, y: up + 0 * x), sheet(lambda x, y: down + 0 * x, up=False))
    lines = add(scan(lambda x, y, t: up - 1.2 + 0 * x), scan(lambda x, y, t: down + 0 * x, side=-1.0, start=40.0))
    assert unchanged(run(mesh, lines), mesh)


def test_a_thin_plate_is_thin_even_when_the_lasers_saw_only_its_front():
    mesh = both(sheet(lambda x, y: 0.5 + 2.0 * disc(2, 3, 9)(x, y)), sheet(lambda x, y: -0.5 + 0 * x, up=False))
    lines = scan(lambda x, y, t: 0.5 + 0 * x)
    assert unchanged(run(mesh, dict(lines)), mesh)
    assert run(mesh, dict(lines), thin_mm=-9.0).report["used"] == ["move"]  # the guard is what holds it


@pytest.mark.parametrize("plate", [1.0, 3.5])
def test_a_plate_whose_back_only_the_lasers_saw_is_thin_too(plate):
    """Up to the 4 mm that are promised, however many cells of its own the front has."""
    mesh = sheet(lambda x, y: 2.0 * disc(2, 3, 9)(x, y))
    lines = add(scan(flat), scan(lambda x, y, t: -plate + 0 * x, side=-1.0, start=40.0))
    assert unchanged(run(mesh, lines, close=False), mesh)


def test_a_gap_in_a_plates_back_does_not_make_it_thick():
    """The front, 1.2 mm low in the lines, must not go through the back's level where the back has a gap (18 mm)."""
    r0 = 9
    back = sheet(lambda x, y: -0.5 + 0 * x, up=False, without=disc(0, 0, r0))
    mesh = both(sheet(lambda x, y: 0.5 + 0 * x), back)
    assert unchanged(run(mesh, scan(lambda x, y, t: -0.7 + 0 * x)), mesh)
    level = both(sheet(lambda x, y: 0.5 - 1.5 * disc(0, 0, r0 - 1)(x, y)), back)
    lines = scan(lambda x, y, t: 0.5 + 0 * x)
    assert unchanged(run(level, dict(lines)), level)
    assert run(level, dict(lines), thin_beside_mm=0.1).report["used"] == ["move"]  # the guard is what holds it


def test_a_gap_in_a_thin_plate_stays_open():
    front = sheet(lambda x, y: 0.5 + 0 * x, without=disc(0, 0, 6))
    mesh = both(front, sheet(lambda x, y: -0.5 + 0 * x, up=False))
    lines = add(scan(lambda x, y, t: 0.5 + 0 * x), scan(lambda x, y, t: -0.5 + 0 * x, side=-1.0, start=40.0))
    assert unchanged(run(mesh, dict(lines), gap_free_mm=0.3), mesh)
    assert run(mesh, dict(lines), thin_mm=-9.0, gap_free_mm=0.3).report["closed_mm2"] > 50


@pytest.mark.parametrize("width, height, h", [(1.0, 2.5, 1.0), (2.0, -1.5, 0.5)])
def test_a_rib_or_a_groove_the_lines_hardly_saw_stays_although_a_wrong_level_is_corrected(width, height, h):
    """All but one moment lose the line on it. Judged together with the wrong level elsewhere it would go."""
    it = lambda x, y: (np.abs(x - 12) < width / 2 + 0.01) & (np.abs(y) < 20)  # noqa: E731
    mesh = sheet(lambda x, y: height * it(x, y) + 3.0 * LUMP(x, y), h=h)
    r = run(mesh, scan(lambda x, y, t: height * it(x, y), seen=lambda x, y, t: ~it(x, y) | (8 <= t < 10)))
    assert r.report["used"] == ["move"]
    k = mesh[0][:, 0] > 2
    assert np.array_equal(r.V[k], mesh[0][k])


def test_a_real_slot_stays_open():
    """The lines break at both edges, or (all of them along it) none runs in it; the mesh's rim lies a little back."""
    it = lambda x, y, e=0.0: (np.abs(x - 12) < 0.75 + e) & (np.abs(y) < 15 + e)  # noqa: E731
    seen = lambda x, y, t: ~it(x, y)  # noqa: E731
    alone = sheet(without=lambda x, y: it(x, y, 0.25), h=0.5, half=22)
    assert unchanged(run(alone, scan(flat, seen=seen)), alone)
    mesh = sheet(without=lambda x, y: it(x, y, 0.25) | GAP(x, y), h=0.5)
    r = run(mesh, scan(flat, seen=seen, ways=(1, 1)))
    c = r.V[r.F[r.first_new:]].mean(axis=1)
    assert r.report["used"] == ["close"] and (c[:, 0] < 0).all()


@pytest.mark.parametrize("off", [0.9, 1.2])
def test_a_stretch_of_bad_path_moves_nothing(off):
    """The mesh is right; for 12 s the path is off, and only then do the lines cross the part right of x = 6."""
    late = lambda t: 24 <= t < 36  # noqa: E731
    lines = scan(lambda x, y, t: off * late(t) + 0 * x, seen=lambda x, y, t: (x > 6) if late(t) else (x < 4))
    mesh = sheet()
    assert unchanged(run(mesh, dict(lines)), mesh)
    mesh = sheet(lambda x, y: 3.0 * LUMP(x, y))
    r = run(mesh, dict(lines))
    k = mesh[0][:, 0] > 0
    assert r.report["used"] == ["move"] and np.array_equal(r.V[k], mesh[0][k])


def test_a_path_that_is_off_sideways_does_not_lift_a_slope():
    """The path is 2 mm off along x. The flat surface round the hill does not show it; the hill's sides would move."""
    hill = lambda x, y: np.clip(9.0 - np.hypot(x, y), 0.0, 5.0)  # noqa: E731
    lines = scan(lambda x, y, t: hill(x - 2.0, y))
    mesh = sheet(hill)
    assert unchanged(run(mesh, dict(lines)), mesh)
    assert run(mesh, dict(lines), tie_slope=9.0).report["used"] == ["move"]  # the guard is what holds it


def test_a_surface_seen_wrong_in_one_moment_does_not_close_a_gap():
    gap, on = disc(0, 0, 6), lambda t: 10 <= t < 12
    lines = scan(lambda x, y, t: 0.8 * np.exp(-(x * x + y * y) / 12.0) * on(t), seconds=12, seen=lambda x, y, t: ~gap(x, y) | on(t), fps=30.0)
    mesh = sheet(without=gap)
    assert unchanged(run(mesh, lines), mesh)


def test_a_level_does_not_go_through_another_part():
    """A large level is 3 mm too low; a loose plate, 3 mm square, lies 2 mm above it."""
    size = 3.0
    low = sheet(lambda x, y: -3.0 * ((np.abs(x) < 13) & (np.abs(y) < 13)), half=20)
    mesh = both(low, sheet(lambda x, y: -1.0 + 0 * x, up=False, half=size / 2, h=0.5), sheet(lambda x, y: -0.5 + 0 * x, half=size / 2, h=0.5))
    r = run(mesh, scan(flat))
    n = len(low[0])
    under = (np.abs(low[0][:, :2]) <= size / 2).all(axis=1)
    assert r.report["used"] == ["move"] and r.report["moved_mm2"] > 400
    assert r.V[:n][under, 2].max() < -1.0 - P0.clear_mm + 0.01 and np.array_equal(r.V[n:], mesh[0][n:])


def test_a_wall_that_goes_in_from_both_sides_is_measured_when_it_is_done():
    """5.2 mm thick; each side's lines lie 1.15 mm inside. One side can go, both together would leave 2.9 mm."""
    big = disc(0, 0, 12)
    mesh = both(sheet(), sheet(lambda x, y: -5.2 + 0 * x, up=False))
    lines = add(scan(lambda x, y, t: -1.15 * big(x, y)), scan(lambda x, y, t: -5.2 + 1.15 * big(x, y), side=-1.0, start=40.0))
    r = run(mesh, lines)
    n = len(mesh[0]) // 2
    k = np.hypot(*mesh[0][:n, :2].T) < 8
    assert (r.V[:n][k, 2] - r.V[n:][k, 2]).min() > P0.thin_mm - 0.05


def test_moments_that_disagree_move_nothing():
    """The lasers contradict the surface, but each moment puts it at another height."""
    lump = disc(2, 3, 9)
    mesh = sheet(lambda x, y: 5.0 * lump(x, y))
    assert unchanged(run(mesh, scan(lambda x, y, t: (1.1 * (t // 2.0 % 4)) * lump(x, y))), mesh)


def test_only_what_stood_the_trial_is_changed():
    """The lines of one half of the time alone saw the lump's true level: no other half to ask, so it stays, though the whole
    scan has moments enough. The other lump, seen in both, goes. The same for a gap."""
    lone, half = disc(14, 12, 8), lambda t: (t // 2.0) // P0.judge_moments % 2 == 1
    lines = scan(flat, seen=lambda x, y, t: ~disc(14, 12, 12)(x, y) | half(t))
    mesh = sheet(lambda x, y: 3.0 * lone(x, y) + 3.0 * LUMP(x, y))
    r = run(mesh, dict(lines))
    k = mesh[0][:, 0] > 2
    assert r.report["used"] == ["move"] and np.array_equal(r.V[k], mesh[0][k])
    r = run(sheet(without=lambda x, y: lone(x, y) | GAP(x, y)), dict(lines))
    assert r.report["used"] == ["close"] and (r.V[r.F[r.first_new:]].mean(axis=1)[:, 0] < 2).all()


def test_a_dark_spot_in_a_wrong_level_stays_as_it_was():
    """No line runs on across it: a rib or a pit would look the same."""
    mesh = sheet(lambda x, y: 3.0 * disc(2, 3, 9)(x, y))
    r = run(mesh, scan(flat, seen=lambda x, y, t: ~disc(2, 3, 3)(x, y)))
    moved = (r.V != mesh[0]).any(axis=1)
    assert r.report["used"] == ["move"] and np.hypot(*(mesh[0][moved, :2] - [2, 3]).T).min() > 3.0 - P0.inside_mm


def test_a_slot_that_runs_out_of_a_true_gap_stays_open():
    gap = disc(-8, 0, 7)
    slot = lambda x, y, e=0.0: (np.abs(y) < 0.75 + e) & (x > -8) & (x < 12 + e)  # noqa: E731
    mesh = sheet(without=lambda x, y: gap(x, y) | slot(x, y, 0.25), h=0.5, half=16)
    r = run(mesh, scan(flat, seen=lambda x, y, t: gap(x, y) | ~slot(x, y)))
    c = r.V[r.F[r.first_new:]].mean(axis=1)
    assert r.report["closed_mm2"] > 100 and not (slot(c[:, 0], c[:, 1]) & ~gap(c[:, 0], c[:, 1])).any()


def test_a_thin_place_does_not_grow_either():
    """A plate 1 mm thick in one place, 5.5 mm round it; the lines lie 4.5 mm above the place."""
    mesh = both(sheet(lambda x, y: 5.0 - 4.5 * disc(0, 0, 9)(x, y), half=20), sheet(lambda x, y: -0.5 + 0 * x, up=False, half=20))
    assert unchanged(run(mesh, scan(lambda x, y, t: 5.0 + 0 * x)), mesh)


def test_a_gap_whose_moments_disagree_is_closed_only_where_they_do_not():
    gap = disc(0, 0, 8)
    mesh = sheet(without=gap, half=20)
    r = run(mesh, scan(lambda x, y, t: 1.2 * gap(x, y) * (t % 4 < 2)))
    assert np.abs(r.V[len(mesh[0]):, 2]).max(initial=0.0) < 0.25


def test_a_small_open_hole_is_not_bridged_from_its_rim():
    hole = disc(0, 0, 1.6)
    mesh = sheet(without=hole)
    assert unchanged(run(mesh, scan(flat, seen=lambda x, y, t: ~hole(x, y)), judge_cells=1, close_mm2=1.0), mesh)


# --------------------------------------------------------------------------- limits on a place, each switched off once
def test_a_small_place_is_left_alone():
    mesh = sheet(lambda x, y: 3.0 * disc(0, 0, 4.0)(x, y), h=0.5, half=16)
    lines = scan(flat, fps=16.0, seconds=24)
    assert run(mesh, lines).report["used"] == ["move"] and unchanged(run(mesh, lines, move_mm2=40.0), mesh)
    mesh = sheet(without=disc(0, 0, 2.2), h=0.5, half=16)
    assert run(mesh, lines).report["used"] == ["close"] and unchanged(run(mesh, lines, close_mm2=20.0), mesh)


def test_two_moments_must_contradict():
    V, F = sheet(half=12)
    X = grid(2.0, 4, 0.5)
    for m, yes in ((np.zeros(len(X)), False), (np.arange(len(X)) % 2, True)):
        L = cells(X, m)
        off = lf._contradicted(V, vertex_normals(V, F), L, np.ones(len(X), bool), P0, lambda f, m: None)
        assert off.any() == yes and np.abs(V[off, :2]).max(initial=0) < 6
    assert not lf._contradicted(V, vertex_normals(V, F), cells(X - [0, 0, 1.4], np.arange(len(X)) % 2), np.ones(len(X), bool), P0,
                                lambda f, m: None).any()  # 0.6 mm off: no contradiction


def test_moments_that_look_through_a_new_surface_take_it_out_again():
    """A lid lay over the gap for two thirds of the scan; the rest looked 5 mm deeper."""
    gap = disc(0, 0, 6)
    mesh = sheet(without=gap)
    lines = scan(lambda x, y, t: -5.0 * gap(x, y) * (t % 12.0 >= 8.0))
    loose = dict(judge_worse=1.0, share=0.0, spread_mm=9.0)
    assert unchanged(run(mesh, dict(lines), **loose), mesh)
    assert run(mesh, dict(lines), through=99, **loose).report["used"] == ["close"]


def test_an_edge_beside_a_corrected_level_keeps_its_shape():
    """A real step of 0.7 mm runs past the lump. Its vertices lie where the lines are: nothing moves them."""
    step = lambda x, y: 0.7 * (x > 9.5)  # noqa: E731
    mesh = sheet(lambda x, y: step(x, y) + 3.0 * disc(0, 0, 9)(x, y), h=0.5, half=20)
    lines = scan(lambda x, y, t: step(x, y), fps=8.0)
    k = (np.hypot(mesh[0][:, 0], mesh[0][:, 1]) >= 9)
    r, off = run(mesh, lines), run(mesh, lines, more=0.0)
    assert r.report["used"] == ["move"] and np.abs(r.V - mesh[0])[k].max() < 0.1 < np.abs(off.V - mesh[0])[k].max()


def test_a_new_surface_close_to_one_in_front_is_not_made():
    gap = disc(0, 0, 6)
    mesh = both(sheet(without=gap), sheet(lambda x, y: 1.0 + 0 * x, half=7))
    lines = scan(flat, seconds=24)
    assert unchanged(run(mesh, lines, move=False), mesh)
    assert run(mesh, lines, move=False, clear_mm=-1.0).report["used"] == ["close"]


# --------------------------------------------------------------------------- the guards by themselves
def grid(z=0.0, half=10, step=1.0):
    g = np.arange(-half, half + step / 2, step)
    x, y = np.meshgrid(g, g, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, float(z))], axis=1)


def cells(X, m=0, N=(0.0, 0.0, 1.0)):
    N = np.broadcast_to(np.asarray(N, np.float32), X.shape).copy()
    return lf._Cells(X, X + 200.0 * N, np.broadcast_to(m, len(X)).astype(np.int64).copy(), N, np.zeros(len(X), np.int8))


def together(*cs):
    return lf._Cells(*[np.concatenate(q) for q in zip(*[(c.X, c.eye, c.m, c.N, c.half) for c in cs])])


def test_a_line_breaks_where_points_are_missing_or_jump():
    s = np.arange(-20, 20.1, 0.3)
    eye = np.array([[0.0, 0.0, 250.0]])

    def line(z, keep=None, order=None):
        P = np.stack([s, 0 * s, z(s) * np.ones_like(s)], 1)
        P = P if keep is None else P[keep(s)]
        P = P if order is None else P[order.permutation(len(P))]
        L = lf._Lines(P, np.zeros(len(P), np.int64), np.zeros(len(P), np.int64), eye, np.zeros(1, np.int64), P0)
        x = 0.5 * (L.P[1:, 0] + L.P[:-1, 0])
        return x[L.kind == 2], int((L.kind == 1).sum())

    assert len(line(lambda s: 0 * s)[0]) == 0
    assert len(line(lambda s: 1.5 * s)[0]) == 0  # a slope of 56 degrees
    x, on = line(lambda s: 0 * s, lambda s: np.abs(s - 5) > 0.5)
    assert len(x) == 1 and abs(x[0] - 5) < 0.2 and on > 120
    assert np.allclose(line(lambda s: 0 * s, lambda s: np.abs(s - 5) > 0.5, np.random.default_rng(0))[0], x)  # in any order
    x, _ = line(lambda s: 1.5 * (np.abs(s - 5) < 1))  # up on a rib and down again
    assert len(x) == 2 and np.allclose(np.sort(np.abs(x)), [4, 6], atol=0.3)
    x, _ = line(lambda s: 0 * s, lambda s: np.random.default_rng(1).random(len(s)) < 0.7)
    assert len(x) < 8  # a line that loses points everywhere


def test_a_place_is_crossed_when_unbroken_lines_pass_and_are_the_most():
    on = np.stack([np.arange(-5, 5.1, 0.25), np.zeros(41), np.zeros(41)], 1)
    at = np.array([[0.0, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]])
    assert lf._crossed(on, on[:0], at, P0).tolist() == [True, True, False, False]
    assert lf._crossed(on, on[:0], at, P0, np.ones(41, bool)).tolist() == [True, True, True, True]  # well inside: 1 mm
    twice = np.concatenate([on + [0, 0.05, 0], on - [0, 0.05, 0]])
    assert not lf._crossed(on, twice, at[:1], P0).any() and lf._crossed(twice, on, at[:1], P0).all()


def test_only_lines_of_tied_moments_speak_for_a_place_put_right_by_what_they_are_off():
    s = np.arange(-9, 9.1, 0.3)
    P = np.concatenate([np.stack([s, 0 * s, 0 * s + z], 1) for z in (0.4, 0.2)])  # moments 0 and 1
    f = np.repeat([0, 1], len(s))
    L = lf._Lines(P, f, 0 * f, np.array([[0.0, 0.0, 250.0]] * 2), np.array([0, 1]), P0)
    X, shift = np.array([[-5.0, 0, 0], [5.0, 0, 0]]), np.zeros((2, 2, 3))
    shift[0, 0] = [0, 0, 0.4]
    tied = np.array([[True, False], [False, True]])  # moment 0 at the left place, moment 1 at the right one
    on, broken, mine = L.near(X, np.ones(2, bool), X, np.arange(2), tied, shift)
    assert len(on) and not len(broken) and np.allclose(mine[mine[:, 0] < 0, 2], 0.0) and np.allclose(mine[mine[:, 0] > 0, 2], 0.2)
    assert len(L.near(X, np.array([False, True]), X, np.arange(2), tied, shift)[0]) == (on[:, 2] < 0.3).sum()  # of the moments asked for


def test_a_moment_is_tied_by_its_own_cells_round_the_place():
    V, F = sheet()
    scene, place = lf._scene(V, F), grid(half=3)
    lab, every = np.zeros(len(place), np.int64), np.ones(len(F), bool)
    ring = lambda z: (lambda X: X[np.hypot(X[:, 0], X[:, 1]) > 6])(grid(z, 9))  # noqa: E731

    def tied(R, C=grid(1.2, 3), N=(0, 0, 1.0), stays=every, moment=1):
        L = together(cells(R, 1), cells(C, moment, N))
        U = lf._ties(L, lf._on(L, scene, P0), stays, place, lab, P0)[1]
        return len(U) >= len(C) and np.isclose(U.X[:, 2].max(), C[0, 2] - np.median(R[:, 2]))  # and put right by what it is off

    assert tied(ring(0.0)) and tied(ring(0.4))
    assert not tied(ring(0.6))  # its path is off there
    assert not tied(ring(0.0)[:8])  # hardly any cells
    assert not tied(grid(half=1))  # only at the place itself, where the mesh is in doubt
    assert not tied(ring(0.0), stays=~every)  # what lies round it is in doubt too
    assert not tied(ring(0.0), moment=2)  # another moment's
    mixed = ring(0.0)
    mixed[::2, 2], mixed[1::2, 2] = 0.8, -0.8
    assert not tied(mixed)  # they lie nowhere
    lean = np.radians(35)
    assert not tied(ring(0.0), N=(np.sin(lean), 0, np.cos(lean)))  # a slope: the flat round it shows no error sideways


def test_thin_is_what_has_a_back_near_it():
    top, N = grid(0.0, 4), np.tile([0.0, 0.0, 1.0], (81, 1))
    far, none = np.full(81, np.inf), cells(np.zeros((0, 3)))

    def thin(B, behind=far, M=(0, 0, -1.0)):
        own = grid(0.0, 12, 0.5)
        NV = np.concatenate([np.tile([0.0, 0.0, 1.0], (len(own), 1)), np.broadcast_to(np.asarray(M, float), B.shape)])
        return lf._Backs(np.concatenate([own, B]), NV, none, top, P0)(top, N, behind)

    assert thin(grid(-3.5, 12)).all() and not thin(grid(-4.5, 12)).any()
    assert not thin(grid(-3.5, 12), M=(0, 0, 1.0)).any()  # faces the same way: no back
    ring = grid(-1.0, 14)
    ring = ring[np.hypot(ring[:, 0], ring[:, 1]) > 8]
    assert thin(ring).all()  # a gap in the back
    assert not thin(ring, behind=np.full(81, 9.0)).any()  # its thickness is known: 9 mm
    assert thin(ring[:0], behind=np.full(81, 3.0)).all()
    assert not thin(grid(-3.5, 0)).any()  # one stray point
    assert lf._Backs(top, N, cells(grid(-3.0, 12), 0, (0, 0, -1.0)), top, P0)(top, N, far).all()  # seen by the lasers alone


def measured(mesh, height, more=None, too=None):
    V, F = mesh if more is None else both(mesh, more)
    n = len(mesh[0])
    W, N = V.copy(), vertex_normals(V, F)
    W[:n, 2] = height(V[:n, 0], V[:n, 1])
    if too is not None:
        W[n:, 2] = too(V[n:, 0], V[n:, 1])
    return lf._measure(V, W, F, N, N, (W != V).any(axis=1), lf._scene(V, F), P0), V


def test_the_finished_surface_is_measured():
    down = lambda d: (lambda x, y: -d * disc(0, 0, 5)(x, y))  # noqa: E731
    mesh, back = sheet(half=12), sheet(lambda x, y: -6.0 + 0 * x, up=False, half=12)
    assert not measured(mesh, down(1.0), more=back)[0].any()
    bad, V = measured(mesh, down(2.5), more=back)  # 3.5 mm are left
    assert bad.sum() > 60 and np.hypot(*V[bad, :2].T).max() < 5
    roof = sheet(lambda x, y: 3.0 + 0 * x, up=False, half=3)
    assert not measured(mesh, down(-1.0), more=roof)[0].any() and measured(mesh, down(-2.0), more=roof)[0].any()  # near one in front
    slab = both(sheet(lambda x, y: 1.0 + 0 * x, up=False, half=3), sheet(lambda x, y: 1.2 + 0 * x, half=3))
    assert measured(mesh, down(-5.8), more=slab)[0].any()  # through a sheet, and out of its reach on the other side
    past = lambda x, y: -6.0 + 5.0 * disc(0, 0, 5)(x, y)  # noqa: E731
    bad, V = measured(mesh, down(5.0), more=back, too=past)  # the two sides of a wall past each other
    assert bad[np.hypot(*V[:, :2].T) < 2.5].all()
    assert not measured(mesh, down(1.0), more=sheet(lambda x, y: -11.0 + 0 * x, up=False, h=2.0))[0].any()
    level = sheet(lambda x, y: 3.0 * disc(0, 0, 5)(x, y), half=12, h=0.5)
    assert not measured(level, lambda x, y: 0 * x)[0].any()  # a wrong level may go
    V, F = mesh
    W, N = V.copy(), vertex_normals(V, F)
    k = np.flatnonzero((V[:, 0] == 0) & (V[:, 1] == 0))[0]
    W[k, 0] += 2.5  # over its neighbours: folded
    assert lf._measure(V, W, F, N, N, (W != V).any(axis=1), lf._scene(V, F), P0)[k]


def settled(V2, mesh, ok, core=None, lit=None):
    V, F = mesh
    N, A, area = vertex_normals(V, F), lf._links(F, len(V))[0], lf._vertex_areas(V, F)
    return lf._settle(V, V2, F, N, N, A, ok if core is None else core, ok, np.zeros(len(V), bool) if lit is None else lit, area,
                      lf._scene(V, F), P0, {"back_mm2": 0.0})


def test_a_change_runs_out_towards_what_stays_and_goes_back_when_it_fails(monkeypatch):
    mesh = sheet()
    V = mesh[0]
    r = np.hypot(V[:, 0], V[:, 1])
    ok = r < 10.2
    V2 = V + np.outer(ok, [0, 0, 3.0])
    W = settled(V2, mesh, ok)
    assert np.allclose(W[r < 7, 2], 3.0) and W[(r > 9.5) & ok, 2].max() < 1.8  # at 45 degrees ...
    assert np.allclose(settled(V2, mesh, ok, lit=~ok)[ok, 2], 3.0)  # ... but not where lines hold what stays
    assert np.array_equal(settled(V2, mesh, ok, core=r < 1.5), V)  # hardly any of it was wrong
    # one vertex of the place keeps failing: in the end the whole place goes back, the other one stays
    ok2, calls = ok | disc(20, 20, 6)(*V[:, :2].T), []

    def fails(V, W, F, N, D, moved, scene, p):
        calls.append(1)
        here = np.flatnonzero(moved & (r < 11))
        return lf._mask(here[:1], len(V))

    monkeypatch.setattr(lf, "_measure", fails)
    W = settled(V + np.outer(ok2, [0, 0, 1.0]), mesh, ok2)
    assert np.array_equal(W[r < 11], V[r < 11]) and W[ok2 & (r > 11), 2].max() == 1.0 and len(calls) <= 8


def judged(height, other, **kw):
    V, F = sheet()
    W = V.copy()
    W[:, 2] = height(V[:, 0], V[:, 1])
    report, may = lf._judge(V, lf._scene(V, F), np.abs(W[:, 2]), W, F, len(F), other, replace(P0, **kw))
    return report["move"], V[may["move"]]


def test_every_place_is_judged_by_itself_on_what_the_old_mesh_did_not_explain():
    a, b = disc(-14, 0, 6), disc(14, 0, 6)
    two = lambda x, y: 2.0 * (a(x, y) | b(x, y))  # noqa: E731
    X = grid(2.0, 4)
    left, right = X + [-14, 0, 0], X + [14, 0, 0]
    r, may = judged(two, cells(np.concatenate([left, right * [1, 1, 0]])))  # the right one is seen where it was
    assert r["places"] == 2 and r["stood"] == 1 and len(may) and (may[:, 0] < 0).all()
    assert judged(two, cells(np.concatenate([left, right])))[0]["stood"] == 2
    assert judged(two, cells(left[:9]))[0]["stood"] == 0 and judged(two, cells(left[:9]), judge_cells=9)[0]["stood"] == 1  # too few
    low = cells(left - [0, 0, 0.7])  # nearer to it than to the old one, and still far
    assert judged(two, low)[0]["stood"] == 0 and judged(two, low, judge_mm=0.75)[0]["stood"] == 1
    assert judged(two, low, judge_ratio=0.6)[0]["stood"] == 1
    third = left.copy()
    third[::3, 2] = 0.0  # a third says that the old place was right
    assert judged(two, cells(third))[0]["stood"] == 0 and judged(two, cells(third), judge_worse=0.5)[0]["stood"] == 1
    assert judged(lambda x, y: 0.4 * a(x, y), cells(left - [0, 0, 1.6]))[0]["stood"] == 0  # the old mesh explained them: no news
    may = judged(two, cells(grid(2.0, 1.5, 0.5) + [-18, 0, 0]))[1]
    assert len(may) and may[:, 0].max() < -12  # only what lies near the news


def test_the_halves_share_no_moment_and_no_normal(monkeypatch):
    t = np.r_[np.arange(400), np.arange(210)] / 10.0
    src = np.r_[np.zeros(400), np.ones(210)]
    m, half = lf._moments(t, src, P0)
    assert all(len(np.unique(half[m == q])) == 1 for q in np.unique(m)) and set(half) == {0, 1}
    assert not set(m[src == 0]) & set(m[src == 1])
    assert (np.diff(np.flatnonzero(np.diff(half[:400]))) == 40).all()  # two moments of 2 s in turn
    seen, real = [], lf._normals

    def spy(P, eye, p, say):
        seen.append(P[:, 0].copy())
        return real(P, eye, p, say)

    monkeypatch.setattr(lf, "_normals", spy)
    first = lambda t: (t // 2.0) // P0.judge_moments % 2 == 1  # noqa: E731
    run(sheet(), scan(flat, seen=lambda x, y, t: (x < 0) if first(t) else (x > 0)))
    assert seen[0].max() < 0.01 and seen[1].min() > -0.01  # each half's normals come from its own points


def test_a_laser_surface_needs_cells_all_round_that_agree():
    x, n = np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]])
    held = lambda X, m=0, N=(0, 0, 1.0), **kw: bool(lf._fit(cells(X, m, N), x, n, P0.fit_mm, replace(P0, **kw)).held[0])  # noqa: E731
    X = grid(0.3, 3)
    assert held(X) and abs(lf._fit(cells(X), x, n, P0.fit_mm, P0).at[0, 2] - 0.3) < 1e-6
    assert not held(X, N=(0, 0, -1.0))  # the other side's
    beside, line = X[X[:, 0] > 0.5], X[np.abs(X[:, 0]) < 0.1]
    assert not held(beside, plane_mm=0.0) and held(beside, plane_mm=0.0, side_mm=9.0)  # the lines end beside it
    line = line + np.outer((-1.0) ** np.arange(len(line)), [0.05, 0, 0])
    assert not held(line) and held(line, plane_mm=0.0)
    rough = grid(0.0, 3)
    rough[:, 2] = np.where((rough[:, 0] + rough[:, 1]) % 2 == 0, 0.48, -0.48)
    assert not held(rough) and held(rough, spread_mm=9.0)
    Y, m = np.concatenate([grid(h, 3) for h in (0.0, 0.0, 0.7, -0.7, 0.75)]), np.repeat(np.arange(5), 49)  # three of five moments are off
    assert not held(Y, m, spread_mm=9.0) and held(Y, m, spread_mm=9.0, share=0.0) and held(Y, m, spread_mm=9.0, agree_mm=9.0)


# --------------------------------------------------------------------------- holes under a skin (off unless asked for)
def _bored(x, y, t=0):
    return -5.0 * disc(0, 0, 3.5)(x, y)


def test_a_hole_under_a_skin_is_opened_and_not_closed_again():
    mesh = sheet()
    r = run(mesh, scan(_bored, seconds=60.0), cut=True)
    assert r.report["used"] == ["cut"]
    c = r.V[r.F].mean(axis=1)
    assert not (np.hypot(c[:, 0], c[:, 1]) < 2.0).any()
    lost = r.report["cut_mm2"]
    assert 0.5 * np.pi * 3.5 ** 2 < lost < 1.6 * np.pi * 3.5 ** 2
    assert np.array_equal(r.V, mesh[0][r.source])
    assert unchanged(run(mesh, scan(_bored, seconds=60.0)), mesh)  # off unless asked for


def test_dropped_lines_do_not_make_a_hole():
    mesh = sheet()
    dark = lambda x, y, t: ~disc(0, 0, 3.5)(x, y) & ~disc(12, -9, 2.5)(x, y)  # noqa: E731
    assert unchanged(run(mesh, scan(flat, seconds=40.0, seen=dark), cut=True), mesh)


def test_a_glint_does_not_make_a_hole():
    """Points behind the surface, each frame's at another depth."""
    deep = lambda x, y, t: -1.0 * disc(0, 0, 3.5)(x, y) * (2.0 + 7.0 * ((np.sin(t * 12.9898) * 43758.5) % 1.0))  # noqa: E731
    mesh = sheet()
    lines = scan(deep, seconds=40.0)
    assert unchanged(run(mesh, dict(lines), cut=True, move=False), mesh)
    r = run(mesh, dict(lines), cut=True, move=False, again=0.0)
    assert r.report["used"] == ["cut"]  # the guard is what holds it


def test_a_groove_under_a_skin_is_not_a_hole():
    slit = lambda x, y, t: -3.0 * ((np.abs(x) < 1.6) & (np.abs(y) < 11))  # noqa: E731
    mesh = sheet()
    lines = scan(slit, seconds=60.0)
    r = run(mesh, dict(lines), cut=True, move=False)
    assert unchanged(r, mesh) and any(h["left_because"] == "not_round" for h in r.report["holes"])
    r = run(mesh, dict(lines), cut=True, move=False, long=99.0, full=0.0)  # without the shape limits only the two halves
    assert {h["left_because"] for h in r.report["holes"]} == {"one_time_only"}  # of the time stand against it


def test_a_path_that_is_off_makes_no_holes():
    """In a third of the scan the path is 2 mm low: the whole plate is seen 2 mm deep there, again and again, and dark
    places break the lines."""
    dark = lambda x, y, t: ~disc(0, 0, 3.0)(x, y) | (t % 12.0 < 4.0)  # noqa: E731
    mesh = sheet()
    lines = scan(lambda x, y, t: -2.0 * (t % 12.0 < 4.0) + 0 * x, seconds=60.0, seen=dark)
    assert unchanged(run(mesh, lines, cut=True, move=False), mesh)


def test_a_recess_too_shallow_to_tell_is_left_alone():
    mesh = sheet()
    lines = scan(lambda x, y, t: -1.3 * disc(0, 0, 3.5)(x, y), seconds=60.0)
    r = run(mesh, dict(lines), cut=True, move=False)
    assert unchanged(r, mesh) and [h["left_because"] for h in r.report["holes"]] == ["too_shallow"]


# --------------------------------------------------------------------------- input, output, progress
def test_too_few_points_change_nothing():
    mesh = sheet(lambda x, y: 3.0 * disc(2, 3, 9)(x, y), without=disc(-14, 0, 5))
    r = run(mesh, scan(flat, seconds=2.0))
    assert unchanged(r, mesh) and r.report["reason"] == "few_lines"
    e = dict(P=np.zeros((0, 3)), frame=np.zeros(0, int), laser=np.zeros(0, int), frame_time=np.zeros(0), frame_eye=np.zeros((0, 3)))
    assert unchanged(run(mesh, e), mesh)
    n = scan(flat, seconds=2.0)
    n["frame_time"] = np.full_like(n["frame_time"], np.nan)
    assert run(mesh, n).report["reason"] == "no_times"


def test_odd_input():
    V, F = sheet(lambda x, y: 3.0 * disc(0, 0, 8)(x, y), half=18)
    lines = scan(flat, seconds=20)
    plain = run((V, F), lines)
    V1 = np.vstack([V, [[np.nan, np.inf, 0.0]]])  # a vertex no face uses may be anything
    r = run((V1, F), lines)
    assert plain.report["used"] == ["move"] and np.array_equal(r.V[:-1], plain.V) and np.array_equal(r.V[-1:], V1[-1:], equal_nan=True)
    V1 = V.copy()
    V1[F[0, 0]] = np.nan
    r = run((V1, F), lines)
    assert r.report["reason"] == "not_finite" and np.array_equal(r.V, V1, equal_nan=True)
    assert unchanged(run((V, F[:0]), lines), (V, F[:0]))
    bad = dict(lines, P=lines["P"].copy())
    bad["P"][::500], bad["P"][1::500] = 1e19, np.nan
    assert run((V, F), bad).report["used"] == ["move"]
    f = lines["frame"].copy()
    f[:5] = -1
    with pytest.raises(ValueError):
        run((V, F), dict(lines, frame=f))


def test_same_input_same_output_and_the_input_is_left_alone():
    mesh = sheet(lambda x, y: 3.0 * disc(8, 3, 9)(x, y), without=disc(-12, 0, 5), half=24)
    V, F = mesh[0].copy(), mesh[1].copy()
    lines = scan(lambda x, y, t: -0.4 + 0 * x, seconds=24)  # (a path that is off by this is seen round each place and taken off)
    a, b = (run(mesh, lines) for _ in range(2))
    assert np.abs(a.V[:, 2]).max() < 0.05
    assert a.report["used"] == ["close", "move"]
    assert np.array_equal(a.V, b.V) and np.array_equal(a.F, b.F) and np.array_equal(a.moved, b.moved)
    assert np.array_equal(mesh[0], V) and np.array_equal(mesh[1], F)
    assert np.allclose(a.moved[: len(V)], np.linalg.norm(a.V[: len(V)] - V, axis=1)) and not a.moved[len(V):].any()
    assert face_areas(a.V, a.F).min() > 1e-6


def test_progress_never_goes_back_and_a_cancel_comes_out():
    mesh = sheet(lambda x, y: 3.0 * disc(2, 3, 9)(x, y))
    seen = []
    surface_from_lasers(*mesh, **scan(flat), progress=lambda f, m: seen.append(f))
    assert seen == sorted(seen) and seen[-1] == 1.0

    class Stop(Exception):
        pass

    def stop(f, m):
        if f > 0.3:
            raise Stop

    with pytest.raises(Stop):
        surface_from_lasers(*mesh, **scan(flat), progress=stop)


def test_fill_holes_bare_above_and_among():
    """A hole with more edges than ``bare_above`` gets its triangulation only; the others are filled as before."""
    V, F = sheet(without=lambda x, y: disc(-12, 0, 8)(x, y) | disc(14, 4, 3)(x, y))
    V1, F1 = fill_holes(V, F, 100.0)
    V2, F2 = fill_holes(V, F, 100.0, bare_above=30)
    small = fill_holes(V, F, 30.0)
    only = fill_holes(V, F, 100.0, among=(V[:, 0] > 0))
    assert np.array_equal(only[0], small[0]) and np.array_equal(only[1], small[1])
    assert len(small[0]) - len(V) == len(V2) - len(V) and len(V1) > len(V2) and len(F1) > len(F2)
