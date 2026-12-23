"""ohs.mesh.laser_shape: the laser lines give the mesh its fine shape, the cameras keep its place.

Each test makes a surface with a known shape, a mesh of it with lumps (what the cameras leave on bare metal) and laser
lines that follow the TRUE surface, each line with its own random shift and tilt (its frame's pose, its laser's sheet):

* lumps on a plane and on a cylinder go; the shifts and tilts leave no trace;
* a groove, a step, a 0.5 mm wall and a 10 mm blind bore keep their size, and a plate seen from one side only keeps its
  back, whatever the pose error;
* lines that disagree, no lines, short lines, lines without times or without their camera's place: nothing is changed,
  with a reason; a patch where they disagree, or where the two halves of the time do, stays while the rest is shaped;
* "Refine with lasers" with the setting off writes the same files as before, with it on its report has the block.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("open3d")

import ohs.mesh as M  # noqa: E402
from mesh_shapes import grid  # noqa: E402
from ohs.mesh.topology import vertex_normals  # noqa: E402

FPS = 5.0


def lumps(u, v, size=0.12, seed=0):
    """Smooth lumps of 5 to 11 mm and about ``size`` mm (rms) over the plane (u, v)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(np.shape(u))
    for _ in range(24):
        a, w = rng.uniform(0, 2 * np.pi), 2 * np.pi / rng.uniform(5.0, 11.0)
        z = z + np.sin(w * (np.cos(a) * u + np.sin(a) * v) + rng.uniform(0, 2 * np.pi))
    return size * z / np.sqrt(12.0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def sweep(at, n_lines, rng, *, half_mm=20.0, shift=0.3, tilt=0.006, noise=0.02, step=0.25):
    """``n_lines`` lines over the square of ``half_mm`` around 0, along x and along y in turn, one per frame.
    ``at(u, v)`` gives the true surface points and their normals; each line is moved along the normals by its own
    shift (mm, sd) and tilt (mm per mm, sd). Returns the arguments of ``shape_from_lines`` after the mesh."""
    t = np.arange(-half_mm, half_mm, step)
    P, fr, la = [], [], []
    for i in range(n_lines):
        c = np.full(len(t), rng.uniform(-half_mm, half_mm))
        p, n = at(t, c) if i % 2 else at(c, t)
        ok = np.isfinite(p).all(axis=1)
        d = rng.normal(0, shift) + rng.normal(0, tilt) * t + rng.normal(0, noise, len(t))
        P.append((p + n * d[:, None])[ok])
        fr.append(np.full(int(ok.sum()), i))
        la.append(np.full(int(ok.sum()), i % 2))
    return (np.concatenate(P).astype(np.float32), np.concatenate(fr).astype(np.int32),
            np.concatenate(la).astype(np.uint8), np.arange(n_lines) / FPS)


def shape(V, F, P, fr, la, ft, eye=(0.0, 0.0, 300.0), **kw):
    """``shape_from_lines`` with the camera at ``eye`` (one place for all frames, or one per frame)."""
    eye = np.asarray(eye, np.float32)
    return M.shape_from_lines(V, F, P, fr, la, ft, frame_eye=np.tile(eye, (len(ft), 1)) if eye.ndim == 1 else eye, **kw)


def height_field(f):
    """A surface z = f(u, v) for :func:`sweep`."""
    def at(u, v):
        return np.stack([u, v, f(u, v)], axis=1), np.tile([0.0, 0.0, 1.0], (len(u), 1))
    return at


def sheet(f, half=25.0, step=1.0, **kw):
    """A mesh of z = f(x, y) with lumps, centred; its normals look up."""
    n = int(round(2 * half / step)) + 1
    V, F = grid(n, n, step)
    V[:, :2] -= half
    true = f(V[:, 0], V[:, 1])
    V[:, 2] = true + lumps(V[:, 0], V[:, 1], **kw)
    if vertex_normals(V, F)[:, 2].mean() < 0:
        F = F[:, ::-1]
    return V, F, true


def flat(u, v):
    return np.zeros(np.shape(u))


def test_lumps_on_a_plane_go_and_the_lines_places_leave_no_trace():
    V, F, _ = sheet(flat)
    V2, moved, rep = shape(V, F, *sweep(height_field(flat), 160, np.random.default_rng(1)))
    inner = np.abs(V[:, :2]).max(axis=1) < 16
    assert rep["changed"] and rep["reason"] is None, rep
    assert rms(V[inner, 2]) > 0.1 and rms(V2[inner, 2]) < 0.4 * rms(V[inner, 2]), (rms(V[inner, 2]), rms(V2[inner, 2]))
    assert abs(V2[inner, 2].mean() - V[inner, 2].mean()) < 0.02  # placed by the mesh, not by the lines (0.3 mm off)
    assert V2.shape == V.shape and np.allclose(moved, np.linalg.norm(V2 - V, axis=1)) and moved.max() <= 0.4 + 1e-9
    out = np.abs(V[:, :2]).max(axis=1) > 23.5  # no line came there
    assert np.array_equal(V2[out], V[out]) and not moved[out].any()
    assert rep["lump_after_mm"] < 0.6 * rep["lump_before_mm"] and rep["nearer"] > 0.2 and rep["agree"] > 0.5
    assert json.loads(json.dumps(rep)) == rep


def tube(radius, half=25.0, step=1.0, inward=False):
    """A lumpy open tube along y (radius mm): V, F, and each vertex's true radius."""
    n_a, n_y = int(round(2 * np.pi * radius / step)), int(round(2 * half / step)) + 1
    a, y = np.meshgrid(np.arange(n_a) * 2 * np.pi / n_a, np.linspace(-half, half, n_y))
    r = radius + lumps(a * radius, y)
    V = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=2).reshape(-1, 3)
    i = np.arange(n_y * n_a).reshape(n_y, n_a)
    p, q, s, t = i[:-1], np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    F = np.concatenate([np.stack([p, q, t], 2).reshape(-1, 3), np.stack([p, t, s], 2).reshape(-1, 3)])
    out = np.einsum("ij,ij->i", vertex_normals(V, F)[:, [0, 2]], V[:, [0, 2]]).mean() > 0
    return V, F if out != inward else F[:, ::-1]


def test_lumps_on_a_cylinder_go():
    R = 20.0
    V, F = tube(R)

    def at(u, v):
        n = np.stack([np.sin(u / R), np.zeros(len(u)), np.cos(u / R)], axis=1)
        return n * R + np.stack([np.zeros(len(u)), v, np.zeros(len(u))], axis=1), n

    V2, _, rep = shape(V, F, *sweep(at, 160, np.random.default_rng(2)))
    inner = (np.abs(V[:, 1]) < 16) & (np.abs(np.arctan2(V[:, 0], V[:, 2]) * R) < 16)
    e0, e1 = np.hypot(V[inner, 0], V[inner, 2]) - R, np.hypot(V2[inner, 0], V2[inner, 2]) - R
    assert rep["changed"], rep
    assert rms(e1) < 0.5 * rms(e0) and abs(e1.mean() - e0.mean()) < 0.03, (rms(e0), rms(e1), e0.mean(), e1.mean())


def test_a_groove_and_a_step_keep_their_depth():
    def groove(u, v):  # 1 mm deep, 3 mm wide, along y
        return np.where(np.abs(u) < 1.5, -1.0, 0.0)

    def step(u, v):
        return np.where(u > 0.25, 1.0, 0.0)

    for f, low, high, name in ((groove, lambda x: np.abs(x) < 0.8, lambda x: (np.abs(x) > 3) & (np.abs(x) < 8), "groove"),
                               (step, lambda x: (x < -1) & (x > -6), lambda x: (x > 1.5) & (x < 6), "step")):
        V, F, _ = sheet(f, step=0.5)
        V2, _, rep = shape(V, F, *sweep(height_field(f), 160, np.random.default_rng(3)))
        assert rep["changed"], (name, rep)
        ok = np.abs(V[:, 1]) < 16
        d0, d1 = (abs(X[ok & high(V[:, 0]), 2].mean() - X[ok & low(V[:, 0]), 2].mean()) for X in (V, V2))
        assert abs(d1 - d0) < 0.05 and abs(d1 - 1.0) < 0.08, (name, d0, d1)


def test_a_thin_wall_seen_from_both_sides_keeps_its_thickness():
    A, FA, _ = sheet(flat, size=0.05, seed=4)
    B, FB, _ = sheet(flat, size=0.05, seed=5)
    A[:, 2] += 0.25
    B[:, 2] -= 0.25
    V, F = np.vstack([A, B]), np.vstack([FA, FB[:, ::-1] + len(A)])
    rng = np.random.default_rng(6)

    def side(z):
        def at(u, v):
            return np.stack([u, v, np.full(len(u), z)], axis=1), np.tile([0.0, 0.0, np.sign(z)], (len(u), 1))
        return at

    top = sweep(side(0.25), 140, rng, shift=0.08, tilt=0.002)
    low = sweep(side(-0.25), 140, rng, shift=0.08, tilt=0.002)
    eye = np.repeat([[0.0, 0.0, 300.0], [0.0, 0.0, -300.0]], 140, axis=0)
    args = (np.vstack([top[0], low[0]]), np.r_[top[1], low[1] + 140], np.r_[top[2], low[2]], np.r_[top[3], low[3]])
    V2, _, rep = shape(V, F, *args, eye=eye)
    inner = np.abs(A[:, :2]).max(axis=1) < 16
    t0 = (V[: len(A), 2] - V[len(A):, 2])[inner]
    t1 = (V2[: len(A), 2] - V2[len(A):, 2])[inner]
    assert abs(t1.mean() - t0.mean()) < 0.02 and t1.min() > min(t0.min(), 0.4) - 0.02, (rep, t0.min(), t1.min(), t1.mean())


def plate(boss, size=0.04, thick=0.5):
    """A thin plate with a boss on its top only: V, F, the number of its top vertices."""
    A, FA, _ = sheet(boss, size=size, seed=4)
    B, FB, _ = sheet(flat, size=size, seed=5)
    A[:, 2] += thick / 2
    B[:, 2] -= thick / 2
    return np.vstack([A, B]), np.vstack([FA, FB[:, ::-1] + len(A)]), len(A)


@pytest.mark.parametrize("seen", ["from the top only", "from both sides"])
def test_a_thin_plate_keeps_its_back_whatever_the_pose_error(seen):
    """0.5 mm thick, a 0.25 mm boss on top, each line up to 0.3 mm (sd) off: many of the top's points lie closest to the
    back. They must not print the boss there, nor thin the plate."""
    def boss(u, v):
        return 0.25 * np.exp(-((u * u + v * v) / 16.0) ** 2)

    def top(u, v):
        return np.stack([u, v, 0.25 + boss(u, v)], axis=1), np.tile([0.0, 0.0, 1.0], (len(u), 1))

    def back(u, v):
        return np.stack([u, v, np.full(len(u), -0.25)], axis=1), np.tile([0.0, 0.0, -1.0], (len(u), 1))

    V, F, n = plate(boss)
    rng = np.random.default_rng(11)
    P, fr, la, ft = sweep(top, 160, rng, tilt=0.002)
    eye = np.tile([0.0, 0.0, 300.0], (160, 1))
    if seen == "from both sides":
        Q, fq, lq, _ = sweep(back, 160, rng, tilt=0.002)
        P, fr, la, ft = np.vstack([P, Q]), np.r_[fr, fq + 160], np.r_[la, lq], np.r_[ft, ft]
        eye = np.vstack([eye, -eye])
    V2, moved, rep = shape(V, F, P, fr, la, ft, eye=eye)
    assert rep["changed"] and rep["far_side_share"] > 0.1 and rep["left_out_share"] < rep["far_side_share"], rep
    assert rep["points"] > 0.95 * len(P), rep  # they are taken to the side their camera saw, not dropped
    r = np.hypot(V[:n, 0], V[:n, 1])
    at, round_ = r < 1.6, (r > 8) & (r < 13)
    thick = (V2[:n, 2] - V2[n:, 2])[at].mean()
    assert abs(thick - 0.75) < max(0.05, abs((V[:n, 2] - V[n:, 2])[at].mean() - 0.75)), thick
    print_ = (V2[n:, 2])[at].mean() - V2[n:, 2][round_].mean() - (V[n:, 2][at].mean() - V[n:, 2][round_].mean())
    if seen == "from the top only":
        assert not moved[n:].any()  # no line was on the back
    else:
        assert abs(V2[n:, 2][at].mean() - V2[n:, 2][round_].mean()) < 0.03, print_
    inner = np.abs(V[:n, :2]).max(axis=1) < 16
    assert rms((V2[:n, 2] - 0.25 - boss(V[:n, 0], V[:n, 1]))[inner]) < 0.03


def test_large_tilts_of_the_lines_leave_no_trace():
    V, F, _ = sheet(flat)
    V2, _, rep = shape(V, F, *sweep(height_field(flat), 100, np.random.default_rng(1), shift=0.05, tilt=0.06))
    inner = np.abs(V[:, :2]).max(axis=1) < 16
    assert rep["changed"] and rms(V2[inner, 2]) < 0.35 * rms(V[inner, 2]), (rep, rms(V2[inner, 2]))


def one_way(f, rng, half=40.0, passes=6):
    """Lines along y only, 1 mm apart, in ``passes`` passes that sit 0.4 mm (sd) apart and tilt differently, each line
    from its own height to its own height, 0.03 mm noise."""
    P, fr, i = [], [], 0
    for _ in range(passes):
        off, tl = rng.normal(0, 0.4), rng.normal(0, 0.004)
        for x in np.arange(-half + 1, half - 1, 1.0):
            a, b = np.sort(rng.uniform(-half, half, 2))
            y = np.arange(a, b, 0.25) if b - a > 30 else np.arange(-half, half, 0.25)
            u = np.full(len(y), x + rng.normal(0, 0.3))
            P.append(np.c_[u, y, f(u, y) + off + rng.normal(0, 0.05) + (tl + rng.normal(0, 0.001)) * y
                           + rng.normal(0, 0.03, len(y))])
            fr.append(np.full(len(y), i))
            i += 1
    return np.concatenate(P).astype(np.float32), np.concatenate(fr).astype(np.int32), np.zeros(sum(map(len, fr)), np.uint8), np.arange(i) / 30.0


def test_lines_of_one_direction_smooth_the_plate_both_ways():
    """No line crosses them, so nothing says how high each lies beside its neighbour: the ridges that leaves are far
    smaller than the lumps were."""
    V, F, _ = sheet(flat, half=60.0)
    V2, _, rep = shape(V, F, *one_way(flat, np.random.default_rng(1), half=60.0))
    k = np.abs(V[F].mean(axis=1)[:, :2]).max(axis=1) < 48

    def slopes(X):  # across and along the lines
        n = np.cross(X[F[k, 1]] - X[F[k, 0]], X[F[k, 2]] - X[F[k, 0]])
        return rms(n[:, 0] / n[:, 2]), rms(n[:, 1] / n[:, 2])

    (x0, y0), (x2, y2) = slopes(V), slopes(V2)
    assert rep["changed"] and y2 < 0.2 * y0 and x2 < 0.4 * x0, (x0, y0, x2, y2)


def test_camera_places_that_do_not_fit_the_lines_are_refused():
    """Every camera on the far side of the plate (another scan's, a mirrored file): the lines cannot be these."""
    V, F, n = plate(flat)
    P, fr, la, ft = sweep(lambda u, v: (np.stack([u, v, np.full(len(u), 0.25)], axis=1), np.tile([0.0, 0.0, 1.0], (len(u), 1))),
                          160, np.random.default_rng(11), shift=0.05, tilt=0.001)
    V2, _, rep = shape(V, F, P, fr, la, ft, eye=np.tile([0.0, 0.0, -300.0], (160, 1)))
    assert np.array_equal(V2, V) and rep["reason"] == "no_eyes" and rep["far_side_share"] > 0.9, rep


def test_a_groove_along_the_only_lines_stays():
    """They cannot see it, so it is the cameras' alone: 0.2 mm deep, 8 mm wide."""
    def groove(u, v):
        return np.where(np.abs(u) < 4.0, -0.2, 0.0)

    V, F, _ = sheet(groove, half=40.0, size=0.05)
    V2, _, rep = shape(V, F, *one_way(groove, np.random.default_rng(1)))
    ok = np.abs(V[:, 1]) < 32
    d0, d1 = (X[ok & (np.abs(V[:, 0]) > 5.5) & (np.abs(V[:, 0]) < 12), 2].mean() - X[ok & (np.abs(V[:, 0]) < 3), 2].mean()
              for X in (V, V2))
    assert rep["changed"] and abs(d1 - 0.2) < 0.03, (d0, d1)


def bump(u, v, at, size=0.5, r=3.0):
    return size * np.exp(-((u - at[0]) ** 2 + (v - at[1]) ** 2) / (2 * r * r))


def test_a_patch_where_the_lines_disagree_stays_while_the_rest_is_shaped():
    """One laser's lines always show a bump there that the other's never do (a reflection that stands still): both
    halves of the time agree on it, the lines do not."""
    V, F, _ = sheet(flat, size=0.12)
    r = np.hypot(V[:, 0] - 9, V[:, 1] - 9)
    V[:, 2] *= np.clip((r - 6) / 4, 0, 1)  # good where the bump is shown
    P, fr, la, ft = sweep(height_field(flat), 200, np.random.default_rng(1), shift=0.1)
    P[:, 2] += np.where(la == 0, bump(P[:, 0], P[:, 1], (9, 9), 1.2, 2.0), 0.0).astype(np.float32)
    V2, _, rep = shape(V, F, P, fr, la, ft)
    assert rep["changed"] and rms(V2[(r > 12) & (np.abs(V[:, :2]).max(axis=1) < 16), 2]) < 0.05, rep
    assert abs((V2 - V)[r < 1.2, 2].mean()) < 0.075, (V2 - V)[r < 1.2, 2].mean()  # (0.1 with the disagreement ignored)


def test_a_side_where_the_two_halves_of_the_time_disagree_stays_while_the_rest_is_shaped():
    """x < 12: a lumpy mesh. x > 12: a good one, where the lines of one half of the time have lumps of their own (all of
    them the same: they agree with each other, but not with the other half)."""
    V, F, _ = sheet(flat, half=40.0, size=0.0)
    V[:, 2] += np.where(V[:, 0] < 12, lumps(V[:, 0], V[:, 1], 0.12), 0.0)
    P, fr, la, ft = sweep(height_field(flat), 360, np.random.default_rng(1), half_mm=36.0, shift=0.1, tilt=0.002)
    own = M.time_halves(ft)[fr] == 1
    P[:, 2] += np.where(own & (P[:, 0] > 12), lumps(P[:, 0], P[:, 1], 0.2, seed=3), 0.0).astype(np.float32)
    V2, _, rep = shape(V, F, P, fr, la, ft)
    ok = np.abs(V[:, :2]).max(axis=1) < 34
    bad, good = ok & (V[:, 0] < 0), ok & (V[:, 0] > 26)
    assert rep["changed"] and rms(V2[bad, 2]) < 0.5 * rms(V[bad, 2]), (rep, rms(V2[bad, 2]))
    assert rms(V2[good, 2]) < 0.015, rms(V2[good, 2])


def test_no_vertex_moves_farther_than_the_cap():
    V, F, _ = sheet(flat, size=0.05)
    V[:, 2] += bump(V[:, 0], V[:, 1], (0, 0), 0.8)
    a = sweep(height_field(flat), 160, np.random.default_rng(1), shift=0.05)
    assert shape(V, F, *a, params=M.LaserShapeParams(most_mm=10.0))[1].max() > 0.5  # what the lines ask for
    far = shape(V, F, *a)[1].max()
    V2, moved, rep = shape(V, F, *a, params=M.LaserShapeParams(most_mm=0.2))
    assert rep["changed"] and 0.39 < far <= 0.4 + 1e-9 and 0.19 < moved.max() <= 0.2 + 1e-9 and rep["moved"]["max"] == 0.2, (far, rep)
    assert np.linalg.norm(V2 - V, axis=1).max() <= 0.2 + 1e-9


def test_the_meshs_own_fine_noise_goes_where_the_lines_shaped_it():
    """Noise from vertex to vertex (0.5 mm apart), finer than what 120 lines can say: the smoothing step's part."""
    V, F, _ = sheet(flat, size=0.1, step=0.5)
    V[:, 2] += np.random.default_rng(2).normal(0, 0.05, len(V))
    a = sweep(height_field(flat), 120, np.random.default_rng(1), shift=0.1)
    inner = np.abs(V[:, :2]).max(axis=1) < 16

    def fine(X):  # the part that changes from one vertex to the next
        Z = X[:, 2].reshape(101, 101)
        d = Z[1:-1, 1:-1] - 0.25 * (Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:])
        return rms(d[18:-18, 18:-18])

    V2, _, rep = shape(V, F, *a)
    V3, _, _ = shape(V, F, *a, params=M.LaserShapeParams(smooth=0.0))
    assert rep["changed"] and rms(V2[inner, 2]) < rms(V[inner, 2])
    assert fine(V2) < 0.3 * fine(V3), (fine(V), fine(V2), fine(V3))


def test_lines_are_cut_at_corners_far_sides_and_jumps():
    from ohs.mesh.laser_shape import LaserShapeParams, _pieces_of

    t = np.arange(0, 30, 0.25)
    P = np.stack([t, np.zeros(len(t)), np.zeros(len(t))], axis=1)
    line, up = np.zeros(len(t), np.int64), np.tile([0.0, 0.0, 1.0], (len(t), 1))

    def runs(off, nrm):
        i, _, _, run, _ = _pieces_of(P, line, off, nrm, LaserShapeParams())
        return [sorted(set(np.asarray(t[i[run == k]] < 15).tolist())) for k in np.unique(run)]

    zero = np.zeros(len(t))
    assert runs(zero, up) == [[False, True]]  # nothing to cut at
    for turn, cut in ((180.0, True), (90.0, True), (60.0, True), (25.0, False)):
        a = np.radians(np.where(t < 15, 0.0, turn))
        got = runs(zero, np.stack([np.sin(a), 0 * a, np.cos(a)], axis=1))
        assert got == ([[True], [False]] if cut else [[False, True]]), (turn, got)
    assert runs(np.where(t < 15, 0.0, 0.8), up) == [[True], [False]]  # onto another surface
    assert runs(np.where(t < 15, 0.0, 0.3), up) == [[False, True]]


@pytest.mark.parametrize("step", [0.7, 1.0])
def test_points_far_apart_along_the_lines_are_enough(step):
    V, F, _ = sheet(flat)
    V2, _, rep = shape(V, F, *sweep(height_field(flat), 160, np.random.default_rng(1), step=step))
    inner = np.abs(V[:, :2]).max(axis=1) < 16
    assert rep["changed"] and rms(V2[inner, 2]) < 0.5 * rms(V[inner, 2]), rep


def test_vertices_without_a_place_stay_and_do_no_harm():
    V, F, _ = sheet(flat)
    a = sweep(height_field(flat), 160, np.random.default_rng(1))
    X, _, _ = shape(V, F, *a)
    V2, moved, rep = shape(np.vstack([V, [[np.nan] * 3, [0.0, 0.0, 5.0]]]), F, *a)
    assert rep["changed"] and np.allclose(V2[: len(V)], X, atol=1e-6) and np.isnan(V2[-2]).all() and moved[-2] == 0


def test_a_blind_bore_keeps_its_diameter():
    """A 10 mm bore, 8 mm deep, in a lumpy plate: the lines cross the plate, the bore's floor and run down its wall."""
    R, DEPTH = 5.0, 8.0

    def profile(r):  # r of the unrolled surface -> (radius, z): plate, wall, floor
        rad = np.where(r > R + DEPTH, r - DEPTH, np.where(r > R, R, r))
        z = np.where(r > R + DEPTH, 0.0, np.where(r > R, r - R - DEPTH, -DEPTH))
        nr = np.where((r > R) & (r <= R + DEPTH), -1.0, 0.0)
        return rad, z, nr, 1.0 + nr

    rho = np.arange(0.5, 33.25, 0.5)
    n_a = 96
    a, r = np.meshgrid(np.arange(n_a) * 2 * np.pi / n_a, rho)
    rad, z, nr, nz = profile(r)
    d = lumps(r * np.cos(a), r * np.sin(a), size=0.1, seed=7)
    rad, z = rad + d * nr, z + d * nz
    V = np.stack([rad * np.cos(a), rad * np.sin(a), z], axis=2).reshape(-1, 3)
    i = np.arange(len(rho) * n_a).reshape(len(rho), n_a)
    p, q, s, t = i[:-1], np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    F = np.concatenate([np.stack([p, s, t], 2).reshape(-1, 3), np.stack([p, t, q], 2).reshape(-1, 3)])
    assert vertex_normals(V, F)[r.ravel() > R + DEPTH + 2, 2].mean() > 0.9

    def at(u, v):  # a straight laser sheet: over the plate, down the wall it can see, over the floor
        x, y, zz = [], [], []
        c = float(v[0]) if np.ptp(v) == 0 else float(u[0])
        w = float(np.sqrt(R * R - c * c)) if abs(c) < R else 0.0
        t_ = u if np.ptp(v) == 0 else v
        n = np.tile([0.0, 0.0, 1.0], (len(t_), 1))
        for j, tt in enumerate(t_):
            inside = abs(tt) < w
            wall = w > 0 and w <= tt < w + DEPTH  # the points of this stretch run down the wall instead
            x.append(w if wall else (tt - DEPTH if w > 0 and tt >= w + DEPTH else tt))
            y.append(c)
            zz.append(-(w + DEPTH - tt) if wall else (-DEPTH if inside else 0.0))
            if wall:
                n[j] = [-w / R, -c / R, 0.0]
        xy = np.stack([x, y], axis=1)
        if np.ptp(v) != 0:
            xy, n = xy[:, ::-1], n[:, [1, 0, 2]]
        return np.c_[xy, zz], n

    V2, _, rep = shape(V, F, *sweep(at, 240, np.random.default_rng(8), half_mm=22.0, shift=0.15))
    wall = ((r > R + 1) & (r < R + DEPTH - 1)).ravel()
    plate = ((r > R + DEPTH + 2) & (r < 24)).ravel()
    floor = (r < R - 1).ravel()
    d0, d1 = (2 * float(np.mean(np.hypot(X[wall, 0], X[wall, 1]))) for X in (V, V2))
    assert rep["changed"] and rms(V2[plate, 2]) < 0.7 * rms(V[plate, 2]), (rep, rms(V[plate, 2]), rms(V2[plate, 2]))
    assert abs(d1 - d0) < 0.05, (d0, d1)
    rim = ((r >= R + DEPTH - 0.5) & (r <= R + DEPTH + 0.5)).ravel()
    r0, r1 = (float(np.mean(np.hypot(X[rim, 0], X[rim, 1]))) for X in (V, V2))
    assert 2 * abs(r1 - r0) < 0.05, (r0, r1)
    assert abs(V2[floor, 2].mean() - V[floor, 2].mean()) < 0.05


def test_a_bore_with_a_rounded_rim_keeps_its_diameter_also_without_lines_in_it():
    """The rim as a mesh of 1 mm leaves it (1 mm round), the wall steep. Smoothing alone opens such a bore by 0.2 mm and
    more; lines that end at the rim must not drag the wall behind it along."""
    import open3d as o3d

    def bore(u, v, R=5.0, q=1.0):
        r = np.hypot(u, v)
        t = np.clip((r - R) / q, 0.0, 1.0)
        rim = -q * (1.0 - np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0)))
        return np.where(r >= R + q, 0.0, np.where(r >= R, rim, -q - np.clip((R - r) / 0.35, 0.0, 5.0)))

    def diameter(X, F, z):
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.core.Tensor(X.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        a = np.arange(72) * np.pi / 36
        o = np.stack([0 * a, 0 * a, 0 * a + z, np.cos(a), np.sin(a), 0 * a], axis=1)
        return 2.0 * float(np.mean(s.cast_rays(o3d.core.Tensor(o.astype(np.float32)))["t_hit"].numpy()))

    V, F, _ = sheet(bore, size=0.1)
    P, fr, la, ft = sweep(height_field(bore), 200, np.random.default_rng(3), shift=0.15)
    d0 = diameter(V, F, -1.0)  # truly 10 mm at this depth
    assert abs(d0 - 10.0) < 0.07
    plate = (np.hypot(V[:, 0], V[:, 1]) > 9) & (np.abs(V[:, :2]).max(axis=1) < 16)
    for k in (np.ones(len(P), bool), np.hypot(P[:, 0], P[:, 1]) > 5.3):
        V2, _, rep = shape(V, F, P[k], fr[k], la[k], ft)
        d1 = diameter(V2, F, -1.0)
        assert rep["changed"] and rms(V2[plate, 2]) < 0.4 * rms(V[plate, 2]), rep
        assert abs(d1 - 10.0) < 0.05, (d0, d1)


def test_lines_that_disagree_or_say_less_than_the_mesh_change_nothing():
    rng = np.random.default_rng(9)
    V, F, _ = sheet(flat, size=0.02)  # a good surface; every line has lumps of its own
    P, fr, la, ft = sweep(height_field(flat), 160, rng)
    P[:, 2] += np.concatenate([lumps(q[:, 0], q[:, 1], size=0.1, seed=100 + i)
                               for i, q in enumerate(P[fr == i] for i in range(160))]).astype(np.float32)
    V2, moved, rep = shape(V, F, P, fr, la, ft)
    assert np.array_equal(V2, V) and not moved.any()
    assert not rep["changed"] and rep["reason"] == "not_nearer" and rep["check"]["a"]["stretches"] >= 20, rep


def test_nothing_to_go_by_leaves_the_mesh_with_a_reason():
    V, F, _ = sheet(flat)
    P, fr, la, ft = sweep(height_field(flat), 60, np.random.default_rng(10))
    short = np.abs(P[:, 0] * (fr % 2 == 1) + P[:, 1] * (fr % 2 == 0)) < 1.4
    bad = P.copy()
    bad[:] = np.nan
    cases = {"no lines": ((P[:0], fr[:0], la[:0], ft), "no_lines"),
             "far away": ((P + np.float32(80), fr, la, ft), "no_lines"),
             "short lines": ((P[short], fr[short], la[short], ft), "no_lines"),
             "not finite": ((bad, fr, la, ft), "no_lines"),
             "no times": ((P, fr, la, np.full(len(ft), np.nan)), "no_times"),
             "one half only": ((P, fr, la, ft * 0.1), "few_lines"),
             "few lines": ((P[fr % 6 == 0], fr[fr % 6 == 0], la[fr % 6 == 0], ft), "few_lines")}
    for name, (args, why) in cases.items():
        V2, moved, rep = shape(V, F, *args)
        assert np.array_equal(V2, V) and V2 is not V and not moved.any(), name
        assert rep["changed"] is False and rep["reason"] == why, (name, rep)
    V2, _, rep = M.shape_from_lines(V, F, P, fr, la, ft)
    assert np.array_equal(V2, V) and rep["reason"] == "no_eyes"  # where the camera was is not known
    V2, _, rep = shape(V, F, P, fr, la, ft, eye=(np.nan, 0, 300))
    assert np.array_equal(V2, V) and rep["reason"] == "no_lines"
    with pytest.raises(ValueError, match="laser points"):
        shape(V, F, P, fr[:-1], la, ft)


def test_a_cancel_through_the_progress_comes_out():
    V, F, _ = sheet(flat)
    said = []

    def stop(f, text):
        said.append(f)
        if f > 0.6:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        shape(V, F, *sweep(height_field(flat), 160, np.random.default_rng(1)), progress=stop)
    assert said == sorted(said) and said[-1] < 0.8
    said.clear()
    shape(V, F, *sweep(height_field(flat), 160, np.random.default_rng(1)), progress=lambda f, m: said.append(f))
    assert said == sorted(said) and 0.9 < said[-1] <= 1.0


# --------------------------------------------------------------------------------------------- the stage in the app
def lumpy_stage(track, offset=0.0):
    """The track stage's mesh and laser files replaced by a lumpy sheet ``offset`` mm off its laser lines."""
    from ohs.track.export import save_mesh
    from ohs.track.fusion import LASER_LINES, LaserCloud, save_laser_lines

    V, F, _ = sheet(flat)
    V[:, 2] += offset
    P, fr, la, ft = sweep(height_field(flat), 160, np.random.default_rng(1), shift=0.03, tilt=0.001)
    cloud = LaserCloud()
    T = np.eye(4)
    T[2, 3] = 300.0  # the camera, 300 mm above
    for i, t in enumerate(ft):
        k = fr == i
        cloud.add_frame({"vertical" if la[k][0] else "horizontal": P[k] - [0, 0, 300.0]}, T, t=float(t))
    save_mesh(track / "mesh.ply", V, F, vertex_normals(V, F), quality=np.full(len(V), 0.05))
    cloud.save_ply(track / "laser_points.ply")
    save_laser_lines(track / LASER_LINES, cloud, track / "laser_points.ply")
    return V, F


def test_refine_with_lasers_takes_the_shape_only_with_the_setting(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("requests")
    import ohs.server.processing as SP
    from ohs.app.config import Config
    from ohs.server.app import create_app
    from ohs.server.testing import ServerThread
    from ohs.track.export import load_ply
    from recordings import scan_recording
    from test_server_process_studio import add_scan, base_url, get, post, run_job

    assert Config().process.laser_shape is True  # on since 2026-12-23
    rec = scan_recording(tmp_path / "rec", n_frames=10, image_size=(640, 400), seed=3, depth_every=0)
    cfg = Config()
    cfg.paths.calibration = str(tmp_path / "no-calibration.json")
    app = create_app(cfg, projects_dir=tmp_path / "projects", demo_dir=tmp_path / "demo", static_dir=tmp_path / "static",
                     data_dir=tmp_path / "data", config_path=tmp_path / "config.toml")
    with ServerThread(app) as srv:
        env = {"srv": srv, "url": srv.url, "root": tmp_path, "studio": app.state.studio, "rec": rec}
        pid, sid = add_scan(env, "Shape", rec)
        b = base_url(env, pid, sid)
        run_job(env, post(b + "/process/track", {"quality": "preview"}), "process_track")
        proc = tmp_path / "projects" / pid / "scans" / sid / "process"

        def refine(on):
            app.state.studio.cfg.process.laser_shape = on
            run_job(env, post(b + "/process/refine", {}), "process_refine")
            return get(b + "/process").json()["stages"]["refine"]

        def files():
            return {f.name: f.read_bytes() for f in (proc / "refine").iterdir() if f.name != "report.json"}

        # 0.4 mm off its lines: pulled onto them; off, exactly as without the second step (which is never asked)
        V, F = lumpy_stage(proc / "track", offset=0.4)
        with monkeypatch.context() as m:
            m.setattr(SP, "refine_shape", lambda *a, **k: pytest.fail("the setting is off"))
            st = refine(False)
        assert st["state"] == "done" and st["summary"].startswith("Pulled") and "fine shape" not in st["summary"], st
        off = files()
        P, halves, _ = SP.refine_points(proc / "track")
        V0, F0, S0, L0 = SP._read_stage_mesh(proc / "track" / "mesh.ply", with_looks=True)
        V1, _, _ = M.anchor_to_points(V0, F0, P, halves=halves)
        SP.save_refined_mesh(tmp_path / "as_before.ply", V1, F0, S0, L0)
        assert off["mesh.ply"] == (tmp_path / "as_before.ply").read_bytes()
        assert "laser_shape" not in json.loads((proc / "refine" / "report.json").read_text())["refine"]

        # on: the same, then the lines' shape on the pulled mesh
        st = refine(True)
        rep = json.loads((proc / "refine" / "report.json").read_text())["refine"]
        assert st["state"] == "done" and st["summary"].startswith("Pulled"), st
        fell = round(100 * rep["laser_shape"]["nearer"])
        assert "gave" in st["summary"] and "fine shape" in st["summary"], st
        assert f"checked on laser lines it was not made from, lumps fell by {fell} %" in st["summary"] and fell > 20, st
        assert rep["laser_shape"]["changed"] and rep["laser_shape"]["check"]["a"]["stretches"] >= 20
        d = load_ply(proc / "refine" / "mesh.ply")
        assert np.array_equal(d["faces"], F0) and np.allclose(d["quality"], 0.05)  # each vertex keeps its sigma
        inner = np.abs(V0[:, :2]).max(axis=1) < 16
        assert np.std(d["vertices"][inner, 2]) < 0.4 * np.std(V1[inner, 2])
        assert {k: v for k, v in files().items() if k != "mesh.ply"} == {k: v for k, v in off.items() if k != "mesh.ply"}

        # a surface that already lies on its lines: only its shape changes, and the stage counts as done
        lumpy_stage(proc / "track")
        monkeypatch.setattr(SP, "refine_changes", lambda rep: False)
        M_rep = M.anchor_to_points(V0, F0, P[:0])[2]
        assert refine(False)["state"] == "skipped"
        st = refine(True)
        assert st["state"] == "done" and "fine shape" in st["summary"] and "Pulled" not in st["summary"], st
        assert st["summary"].startswith("The surface already lies where the laser lines are"), st
        with monkeypatch.context() as m:  # ... or too few points lay on it for the pull to say anything
            m.setattr(SP, "MIN_LASER_POINTS", 40000)
            m.setattr(SP, "refine_points", lambda d: (np.tile(P, (2, 1)), None, "test"))
            m.setattr(M, "anchor_to_points", lambda V, F, P, **k: (V, None, {**M_rep, "used": 5}))
            st = refine(True)
        assert st["state"] == "done" and st["summary"].startswith("Too few laser points lie on the surface"), st

        # a file from before the camera places: the poses beside it at the frames' very times, or not at all
        def without_eyes():
            with np.load(proc / "track" / "laser_lines.npz") as z:
                old = {k: z[k] for k in z.files if k != "frame_eye"}
            with open(proc / "track" / "laser_lines.npz", "wb") as fh:
                np.savez(fh, **old)
            return old["frame_time"]

        ft = without_eyes()
        st = refine(True)  # (the trajectory there is the recording's: other times)
        assert st["state"] == "skipped" and "where the camera was" in st["summary"], st
        from ohs.track.posegraph import write_trajectory

        T = np.eye(4)
        T[2, 3] = 300.0
        T[1, 1] = T[2, 2] = -1.0  # it looks down
        write_trajectory(proc / "track" / "trajectory.csv", [(i, t, True, T) for i, t in enumerate(ft)])
        st = refine(True)
        assert st["state"] == "done" and "gave" in st["summary"], st
        T[2, 3] = -300.0  # poses that do not have the points in front of them
        write_trajectory(proc / "track" / "trajectory.csv", [(i, t, True, T) for i, t in enumerate(ft)])
        assert refine(True)["state"] == "skipped"

        # ... and with nothing to go by it says so and leaves the mesh; a step that fails costs only itself
        (proc / "track" / "laser_lines.npz").unlink()
        st = refine(True)
        assert st["state"] == "skipped" and "kept its fine shape" in st["summary"] and "make the mesh again" in st["summary"], st
        lumpy_stage(proc / "track")
        monkeypatch.setattr(M, "shape_from_lines", lambda *a, **k: 1 / 0)
        st = refine(True)
        assert st["state"] == "skipped" and "that step failed" in st["summary"], st
