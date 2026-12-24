"""Where laser lines crossed, they decide where the surface is; the cameras' depth fills in the rest.

A step after "Refine with lasers" (:func:`ohs.mesh.anchor_to_points`, :func:`ohs.mesh.shape_from_lines`): those two move
the surface by a fraction of a mm. Bare metal can put it millimetres off, close a hole with a skin or leave a gap where
the lasers saw a surface plainly. This step makes three kinds of change, each only where the lasers say so:

* **move**: a wrong surface goes to where the lasers saw it;
* **close**: a gap is closed where the laser lines run on across it, and only there;
* **cut**: a skin over a real hole is taken out. Off unless asked for (``LaserFirstParams.cut``): the evidence for a hole is
  weaker than for a surface.

It does less rather than harm: a doubt leaves a place as it is. What a place that is moved or closed must have, all of it:

1. **Moments that are tied to it.** The laser points are gathered into **cells**: one mean point per ``cell_mm`` and
   **moment** (``moment_s`` of the scan), with the normal of the laser surface around it, turned towards the camera that
   saw it. The points of one moment share the error of the camera's path, and so may the moments of a whole stretch of the
   scan: that several agree proves nothing. A moment counts at a place only when its own cells **round** the place lie on
   surface that stays (:func:`_ties`), within ``tie_mm``; what they are off by there is taken off. Flat surface round a place says nothing about a
   path that is off sideways, so cells on slopes that such an error would lift do not count either.
2. **Lines that run on across it** (:class:`_Lines`). The points of a line follow each other at even steps of the
   camera's sight. Where a line has a break the lasers did not see a surface: a slot, a groove or a rib they could not
   reach, a dark place. A changed place has an unbroken line within ``cross_mm`` of it (``inside_mm``, when that line runs
   well inside the gap or well off the old surface), breaks are in the minority there, and clearly more line lies on the
   new place than on the old.
3. **Room.** Nothing changes where the part is thin: a surface that faces the other way within ``thin_mm`` behind the
   place, in the mesh or in the laser cells; where nothing is found straight behind it, also up to ``thin_beside_mm`` to
   the side (a gap in a plate's back does not make it thick). The finished surface is measured again (:func:`_measure`, :func:`_close`): what became
   thin, came within ``clear_mm`` of a surface in front, went through another one or folded goes back.
4. **The other half of the time.** The changes are first made from half of the moments (``judge_moments`` in turn, with
   normals of their own) and every connected changed place is judged by itself on the cells of the other half that the
   old mesh did **not** explain (over ``judge_mm`` from it); too few of them say nothing. Then the same with the
   halves the other way round. The final mesh changes only where a place stood one of these trials.

Holes (``cut``). A line has a break, its two ends on the surface, and in the same moment its points between them lie deep
behind the surface: there the path is known to be right. Dark places give the break without the depth; a glint gives a
depth, but another one in each view, so the points behind must lie on a surface that several moments saw. The place must
be round enough (a long one is a groove), its rim flat and measured, and one half of the time must show it by itself while
the other half looks through it more often than it lies on it.

What it cannot do: close a bay in the outer border of an open piece (only holes in the surface are closed), see a hole
shallower than ``deep_mm``, mend a thin part, or correct a surface that is wrong as far as a moment's lines reach (nothing
that stays is left to tie them to). A path error that is nothing round a place and grows inside it is not seen; nor is a
slot or a rib narrower than about twice the distance between a line's points (0.5 mm on a real scan). A line that loses
points everywhere shows wide breaks only.

The vertices and faces that stay keep their order, the new ones come after them, and :attr:`LaserFirstResult.source` says
which old vertex each one was. Same input, same output. To cancel, raise from ``progress``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from ohs.mesh.holes import fill_holes
from ohs.mesh.topology import (as_mesh, compact, edge_components, edge_table, face_areas, face_normals, rows,
                               vertex_normals)

__all__ = ["LaserFirstParams", "LaserFirstResult", "surface_from_lasers"]

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class LaserFirstParams:
    move: bool = True  # the three kinds of change
    close: bool = True
    cut: bool = False
    # --- laser cells and moments
    moment_s: float = 2.0  # points this near in time share the path's error: they count once
    cell_mm: float = 1.0
    per_cell: int = 3  # moments kept of each cell, half of the time and side
    normal_mm: float = 2.5  # reach of a cell's normal
    facing: float = 0.5  # cells and surfaces belong together up to this cosine between their normals
    # --- a moment is tied to a place
    tie_mm: float = 0.5  # its cells round the place lie this near to the surface that stays; what they are off by is taken off
    tie_rest_mm: float = 0.3  # and then they lie this near to it, by the median
    tie_reach_mm: tuple[float, float] = (1.5, 10.0)  # round the place: from here to there
    tie_cells: int = 12  # so many of them, at least
    tie_slope: float = 0.3  # cells and vertices whose normals lean more than this (sine) out of what the tie can see do not count
    # --- a line runs on across a place
    break_ratio: float = 2.2  # a step along the line over this many times its usual one is a break
    break_mm: float = 15.0  # longer ones are not looked at: nothing runs on across there anyway
    cross_mm: float = 0.5  # an unbroken line passes this near ...
    inside_mm: float = 1.0  # one well inside a gap (this far from its rim) or a wrong place (off the old surface) speaks for so much
    breaks: float = 1.0  # ... and there is at most this much broken line for each unbroken
    # --- a laser surface at a place
    fit_mm: float = 2.5  # the cells within this make the local plane
    agree_mm: float = 0.5  # a moment agrees when its cells lie this near to the plane
    share: float = 0.6  # of the moments there, those that agree
    spread_mm: float = 0.45  # the cells' spread across the plane, at most ...
    plane_mm: float = 0.45  # ... and along its narrower direction, at least (one line alone is no surface)
    side_mm: float = 0.9  # the cells' middle beside the place, at most: no surface past where the lines end
    # --- thin parts and other surfaces
    thin_mm: float = 4.0  # nothing changes where another surface lies this near behind it ...
    thin_beside_mm: float = 10.0  # ... or, with no surface within this straight behind, behind a place this far to the side
    clear_mm: float = 1.5  # nor so that one in front comes nearer than this
    # --- move
    reach_mm: float = 6.0  # a wrong surface is looked for this far from the lasers
    front_mm: float = 0.8  # cells farther than this from the surface contradict it
    beside_mm: float = 1.5  # sideways reach of them
    contra: int = 2  # tied moments that contradict, at least (and unseen ones of the other half must confirm it)
    more: float = 2.0  # so many times more line lies on the new place than on the old (within cross_mm of each ...
    more_mm: float = 0.3  # ... or this, where the two are nearer to each other than front_mm)
    move_mm2: float = 15.0  # a smaller place is left alone
    along_mm: float = 2.5  # round a wrong place, what is a little off goes along, up to here
    # --- close
    max_rim_mm: float = 2000.0  # gaps with a longer rim are not triangulated
    edge_mm: float = 1.0  # of the new triangles
    gap_free_mm: float = 2.5  # cells nearer than this to a surface that faces them are no sign of a gap
    close_mm2: float = 6.0  # a smaller piece of new surface is left out
    through: int = 2  # moments that look through a new surface take it out again
    # --- cut
    own_mm: float = 0.6  # cells nearer than this lie on the surface
    ray_mm: float = 1.0  # a laser point this far behind the surface was seen through it
    gap_mm: tuple[float, float] = (2.5, 12.0)  # a line's break across a hole
    deep_mm: float = 1.6  # the points seen through a hole lie this deep, by the median
    core_mm2: float = 3.0  # of a hole that the breaks and the sight lines both show
    ring_mm: tuple[float, float] = (0.5, 2.5)  # the rim's face: from here to there around the hole
    ring_flat_mm: float = 0.6
    ring_share: float = 0.8  # of the ring that is flat and measured
    long: float = 2.5  # a hole is not longer than this many times its width (a slit is a groove, or two lines apart) ...
    full: float = 0.3  # ... and fills at least this share of the round area its spread says
    again: float = 0.6  # share of the points seen through that lie on a surface other moments saw too, or on the mesh
    # --- the check on the other half of the time, for each place
    judge_moments: int = 2  # the halves: so many moments each in turn
    judge_mm: float = 0.5  # unseen cells over this from the old mesh are news; by the median they lie within it of the new ...
    judge_ratio: float = 0.33  # ... or within this share of how far they lay from the old (their own path has an error too)
    judge_cells: int = 10  # so many news, at least: fewer say nothing, and the place stays as it was
    judge_worse: float = 0.2  # share of the unseen cells over the place that the old mesh fits better, at most
    judge_near_mm: float = 2.5  # and only what lies this near to such news is changed


@dataclass
class LaserFirstResult:
    V: np.ndarray
    F: np.ndarray
    source: np.ndarray  # (N,) the old vertex each one was, -1: new
    moved: np.ndarray  # (N,) how far each old vertex moved (mm), 0 for new ones
    first_new: int  # the faces from here on are new
    report: dict = field(default_factory=dict)


_CHUNK = 40_000  # places at a time (each with up to 64 cells)
_MOST = 160  # cells looked at round a place that many moments crossed
_POINTS = 500_000


# --------------------------------------------------------------------------- small helpers
def _scene(V: np.ndarray, F: np.ndarray):
    import open3d as o3d  # noqa: PLC0415 (optional dependency)

    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return s


def _cast(scene, O: np.ndarray, D: np.ndarray) -> dict:
    import open3d as o3d  # noqa: PLC0415

    return scene.cast_rays(o3d.core.Tensor(np.concatenate([O, D], axis=1).astype(np.float32)))


def _closest(scene, P: np.ndarray):
    """``(signed distance along the face's normal, distance, face, normal)`` of each point's closest place."""
    import open3d as o3d  # noqa: PLC0415

    h, d, f, n = (np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P), np.int64), np.zeros((len(P), 3), np.float32))
    for a in range(0, len(P), _POINTS):
        s = slice(a, a + _POINTS)
        c = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(P[s], np.float32)))
        e, n[s] = P[s] - c["points"].numpy(), c["primitive_normals"].numpy()
        f[s] = c["primitive_ids"].numpy()
        h[s], d[s] = np.einsum("ij,ij->i", e, n[s]), np.sqrt(np.einsum("ij,ij->i", e, e))
    return h, d, f, n


def _distinct(M: np.ndarray) -> np.ndarray:
    """How many different numbers >= 0 each row holds."""
    x = np.sort(M, axis=1)
    return ((x[:, 1:] != x[:, :-1]) & (x[:, 1:] >= 0)).sum(axis=1) + (x[:, 0] >= 0)


def _near(tree, Q: np.ndarray, k: int, r: float):
    """The ``k`` nearest within ``r``: ``(valid, index (0 where not), distance)``."""
    k = min(k, max(tree.n, 2))
    d, j = tree.query(Q, k=k, distance_upper_bound=r, workers=-1)
    ok = np.isfinite(d)
    return ok, np.where(ok, j, 0), d


def _links(F: np.ndarray, n: int):
    """The vertices' neighbours along edges (a sparse 0/1 matrix) and the open edges' vertices."""
    from scipy.sparse import coo_matrix  # noqa: PLC0415

    et = edge_table(F, n)
    a, b = et.v0, et.v1
    A = coo_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    rim = np.zeros(n, bool)
    open_ = et.counts == 1
    rim[a[open_]] = rim[b[open_]] = True
    return A, rim


def _places(A, sel: np.ndarray, area: np.ndarray):
    """Connected places of the vertices ``sel``: ``(vertices, place of each, area of each place)``."""
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    i = np.flatnonzero(sel)
    if not len(i):
        return i, i, np.zeros(0)
    _, lab = connected_components(A[i][:, i], directed=False)
    return i, lab, np.bincount(lab, area[i])


def _vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.bincount(F.reshape(-1), np.repeat(face_areas(V, F) / 3.0, 3), minlength=len(V))


def _ease(V: np.ndarray, A, move: np.ndarray, times: int, strength: float = 0.5) -> np.ndarray:
    """Vertices ``move`` go towards the mean of their neighbours."""
    i = np.flatnonzero(move)
    if not len(i):
        return V
    V, Ai = V.copy(), A[i]
    deg = np.maximum(np.asarray(Ai.sum(axis=1)), 1.0)
    for _ in range(times):
        V[i] += strength * (Ai @ V / deg - V[i])
    return V


def _round(x, d: int = 3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


# --------------------------------------------------------------------------- the laser cells
class _Cells:
    """One mean point per cell and moment: ``X``, its camera ``eye``, its moment ``m``, the normal ``N`` of the laser
    surface around it (0 where there is none) and ``half`` (1, 0, or -1: neither)."""

    def __init__(self, X, eye, m, N, half):
        from scipy.spatial import cKDTree  # noqa: PLC0415

        self.X, self.eye, self.m, self.N, self.half = X, eye, m, N, half
        self.tree = cKDTree(X) if len(X) else None

    def __len__(self) -> int:
        return len(self.X)

    def part(self, keep: np.ndarray) -> "_Cells":
        return _Cells(self.X[keep], self.eye[keep], self.m[keep], self.N[keep], self.half[keep])

    def together(self, cell_mm: float) -> "_Cells":
        """All moments as one: a mean cell per place and side, to go towards the laser surface quickly."""
        i = np.flatnonzero(self.N.any(axis=1))
        c = np.floor(self.X[i] / cell_mm).astype(np.int64)
        c -= c.min(axis=0)
        size = c.max(axis=0) + 1
        key = (((c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]) << 3) + (self.N[i] > 0) @ np.array([4, 2, 1])
        _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        k = len(n)
        return _Cells(_mean(self.X[i], inv, n), _mean(self.eye[i], inv, n), np.zeros(k, np.int64),
                      _unit(_mean(self.N[i], inv, n)).astype(np.float32), np.zeros(k, np.int8))


def _moments(frame_time: np.ndarray, source: np.ndarray | None, p: LaserFirstParams) -> tuple[np.ndarray, np.ndarray]:
    """The moment of each frame (-1: no time; those of another recording lie far away) and its half of the time (1, 0; -1:
    no time): ``judge_moments`` in turn, so that no moment is in both."""
    t = np.asarray(frame_time, np.float64).reshape(-1)
    src = np.zeros(len(t), np.int64) if source is None else np.asarray(source, np.int64).reshape(-1)
    out, half, start = np.full(len(t), -1, np.int64), np.full(len(t), -1, np.int8), 0
    for i, s in enumerate(np.unique(src[np.isfinite(t)])):
        k = np.isfinite(t) & (src == s)
        m = np.floor((t[k] - t[k].min()) / p.moment_s).astype(np.int64)
        out[k], half[k] = start + m, (m // p.judge_moments + i) % 2
        start = int(out[k].max()) + 1000
    return out, half


def _mean(A: np.ndarray, inv: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(inv, A[:, k]) for k in range(3)], axis=1) / n[:, None]


def _unit(A: np.ndarray) -> np.ndarray:
    return A / np.maximum(np.linalg.norm(A, axis=1), 1e-9)[:, None]


def _normals(P: np.ndarray, eye: np.ndarray, p: LaserFirstParams, say: Progress) -> np.ndarray:
    """The normal of the laser surface around each cell, towards its camera (0 where there is none). Only cells seen from
    about the same side make it; then again only those whose own first normal agrees: the two sides of a thin wall do
    not mix. Worked out on one mean point per ``cell_mm`` over all moments, for each side it was seen from (which way the
    sight goes along each axis): a place crossed fifty times has as many neighbours as one crossed twice."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    sight = _unit(eye - P)
    c = np.floor(P / p.cell_mm).astype(np.int64)
    c -= c.min(axis=0)
    size = c.max(axis=0) + 1
    side = (sight > 0) @ np.array([4, 2, 1])
    _, inv, n = np.unique((((c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]) << 3) + side, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    X, sight = _mean(P, inv, n), _unit(_mean(sight, inv, n))
    tree = cKDTree(X)
    N = np.zeros((len(X), 3), np.float32)
    for turn in (0, 1):
        N0 = N.copy()
        for a in range(0, len(X), 4 * _CHUNK):
            say((turn + a / max(len(X), 1)) / 2, "finding the laser surfaces")
            s = slice(a, a + 4 * _CHUNK)
            ok, j, _ = _near(tree, X[s], 24, p.normal_mm)
            ok &= np.einsum("nkj,nj->nk", sight[j], sight[s]) > 0.5
            if turn:
                ok &= np.einsum("nkj,nj->nk", N0[j], N0[s]) > p.facing
            c = ok.sum(axis=1)
            w = ok / np.maximum(c, 1)[:, None]
            Y = X[j] - X[s][:, None]
            Y -= np.einsum("nk,nkj->nj", w, Y)[:, None]
            ev, U = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w, Y, Y))
            n = U[:, :, 0]
            up = np.einsum("ij,ij->i", n, sight[s])
            n *= np.where(up < 0, -1.0, 1.0)[:, None]
            good = (c >= 5) & (ev[:, 1] > p.plane_mm ** 2 / 4) & (np.abs(up) > 0.1)
            N[s] = np.where(good[:, None], n, 0.0)
    return N[inv]


def _columns(column: Callable[[int], np.ndarray], inv: np.ndarray, n: np.ndarray) -> np.ndarray:
    """:func:`_mean` of three columns that are made one at a time."""
    return np.stack([np.bincount(inv, column(k)) for k in range(3)], axis=1) / n[:, None]


def _gather(P: np.ndarray, frame: np.ndarray, frame_eye: np.ndarray, frame_moment: np.ndarray, frame_half: np.ndarray,
            p: LaserFirstParams, say: Progress, normals: np.ndarray | None = None) -> _Cells:
    """The cells of the points ``P``, one laser ``frame`` number each; the rest is per frame. (Column by column: the
    points of a long scan are most of the memory this step needs.)"""
    key = np.zeros(len(P), np.int64)
    for k in range(3):
        c = np.floor(P[:, k] / p.cell_mm).astype(np.int64)
        c -= c.min()
        key *= int(c.max()) + 1
        key += c
    del c
    key *= int(frame_moment.max()) + 1
    key += frame_moment[frame]
    _, first, inv, n = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    del key
    inv = inv.reshape(-1).astype(np.int32)
    X, E = _columns(lambda k: P[:, k], inv, n), _columns(lambda k: frame_eye[frame, k], inv, n)
    N = None if normals is None else _unit(_columns(lambda k: np.nan_to_num(normals[:, k]), inv, n)).astype(np.float32)
    m, half = frame_moment[frame[first]], frame_half[frame[first]]
    del inv, n, first
    if N is None:
        N = _normals(X, E, p, say)
    keep = _enough(X, E, m, half, p)
    return _Cells(X[keep], E[keep], m[keep], N[keep], half[keep])


def _enough(X: np.ndarray, eye: np.ndarray, m: np.ndarray, half: np.ndarray, p: LaserFirstParams) -> np.ndarray:
    """At most ``per_cell`` moments of each cell, half of the time and side it was seen from, spread over the scan: more
    say nothing new, and the work at a place stays the same however long the scan was."""
    c = np.floor(X / p.cell_mm).astype(np.int64)
    c -= c.min(axis=0)
    size = c.max(axis=0) + 1
    side = (eye > X) @ np.array([4, 2, 1]) * 3 + half + 1
    key = ((c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]) * 32 + side
    o = np.lexsort((m, key))
    k = key[o]
    new = np.r_[True, k[1:] != k[:-1]]
    st = np.flatnonzero(new)
    n = np.diff(np.r_[st, len(k)])
    g = np.cumsum(new) - 1
    at = np.arange(len(k)) - st[g]
    q, n = p.per_cell, n[g]
    keep = np.zeros(len(X), bool)
    keep[o] = (n <= q) | (at * q // n != (at - 1) * q // n)
    return keep


# --------------------------------------------------------------------------- the lines
class _Near:
    """Which points lie near the places ``X``: a quick, coarse answer (all within ``r``, none over about 4 r away)."""

    def __init__(self, X: np.ndarray, r: float):
        self.r, self.lo = r, X.min(axis=0) - 2 * r
        c = ((X - self.lo) / r).astype(np.int64)
        self.size = c.max(axis=0) + 3
        g = np.zeros(self.size, bool)
        g[c[:, 0], c[:, 1], c[:, 2]] = True
        for a in range(3):
            g = g | np.roll(g, 1, axis=a) | np.roll(g, -1, axis=a)
        self.g = g

    def __call__(self, P: np.ndarray) -> np.ndarray:
        q = (P - self.lo) / self.r
        ok = ((q >= 0) & (q < self.size)).all(axis=1)
        c = q[ok].astype(np.int64)
        ok[ok] = self.g[c[:, 0], c[:, 1], c[:, 2]]
        return ok


class _Lines:
    """The points of each line (one laser in one frame) in the order the camera sees them, and which steps between
    neighbours are unbroken. The steps are measured as angles at the camera: a slope up to about 65 degrees makes no break,
    a missing stretch does, and so does a jump in depth (the edge of a rib or a groove)."""

    STEP = 0.25  # mm between the places at which the lines are looked at

    def __init__(self, P: np.ndarray, frame: np.ndarray, laser: np.ndarray, eye: np.ndarray, moment: np.ndarray,
                 p: LaserFirstParams):
        line = np.unique(frame * (int(laser.max()) + 1) + laser, return_inverse=True)[1].reshape(-1).astype(np.int32)
        k = int(line.max()) + 1
        n = np.bincount(line, minlength=k).astype(np.float64)
        u = np.empty((len(P), 3), np.float32)
        for a in range(0, len(P), _POINTS):
            s = slice(a, a + _POINTS)
            u[s] = _unit(P[s] - eye[frame[s]])
        mid = np.stack([np.bincount(line, u[:, c], k) for c in range(3)], axis=1) / n[:, None]
        C = np.empty((k, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                C[:, i, j] = C[:, j, i] = np.bincount(line, u[:, i].astype(np.float64) * u[:, j], k) / n - mid[:, i] * mid[:, j]
        t = np.einsum("ij,ij->i", u, np.linalg.eigh(C)[1][:, :, 2].astype(np.float32)[line])
        del u
        o = np.lexsort((t, line))
        self.P, self.m, line, t = np.asarray(P, np.float32)[o], moment[frame[o]].astype(np.int32), line[o], t[o]
        step = np.diff(t).astype(np.float64)
        same = line[1:] == line[:-1]
        i = np.flatnonzero(same)
        c = np.bincount(line[i], minlength=k)
        usual = np.zeros(k)
        if len(i):  # what three in four of the line's steps stay within (a line that loses points everywhere has no narrow breaks)
            q = i[np.lexsort((step[i], line[i]))]
            usual[c > 0] = step[q[(np.cumsum(c) - c + 3 * c // 4)[c > 0]]]
        usual = np.maximum(usual, 1e-9)[line[:-1]]
        times = step / usual
        far = np.linalg.norm(np.diff(self.P, axis=0), axis=1)
        flat = usual * np.linalg.norm(self.P[:-1] - eye[frame[o[:-1]]], axis=1)  # its usual length on a surface seen square on
        whole = (times <= p.break_ratio) & (far <= p.break_ratio * flat * np.maximum(times, 1.0) + 0.1)
        self.kind = np.where(same & (far <= p.break_mm), np.where(whole, 1, 2), 0).astype(np.int8)  # 0: none, 1: runs on, 2: break

    def near(self, X: np.ndarray, moments: np.ndarray, places: np.ndarray, lab: np.ndarray, tied: np.ndarray,
             shift: np.ndarray, r: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The lines of ``moments`` (bool per moment number) near ``X``, as points ``STEP`` apart: ``(unbroken stretches,
        breaks, the unbroken ones of moments that are tied to the place nearest to them, put right by what they are off there)``.
        ``places``, ``lab``: points of the places; ``tied``, ``shift``: :func:`_ties`."""
        from scipy.spatial import cKDTree  # noqa: PLC0415

        box, out, on = _Near(X, r), [], moments[self.m[:-1]]
        for kind in (1, 2):
            i = np.flatnonzero((self.kind == kind) & on)
            if kind == 1:
                i = i[box(self.P[i])]
            a, d = self.P[i].astype(np.float64), self.P[i + 1].astype(np.float64) - self.P[i]
            n = np.maximum(np.ceil(np.linalg.norm(d, axis=1) / self.STEP).astype(np.int64), 1)
            j = np.repeat(np.arange(len(i)), n)
            f = (np.arange(len(j)) - (np.cumsum(n) - n)[j] + 0.5) / n[j]
            Y = a[j] + f[:, None] * d[j]
            ok = box(Y)
            out.append((Y[ok], self.m[i[j[ok]]]))
        (on, m), (broken, _) = out
        c = lab[cKDTree(places).query(on, workers=-1)[1]] if len(on) else m
        k = tied[c, m]
        return on, broken, on[k] - shift[c[k], m[k]]


def _count(X: np.ndarray, Q: np.ndarray, r: float) -> np.ndarray:
    """How many of the points ``X`` lie within ``r`` of each of ``Q``."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    if not len(X) or not len(Q):
        return np.zeros(len(Q), np.int64)
    return np.asarray(cKDTree(X).query_ball_point(Q, r, workers=-1, return_length=True), np.int64)


def _crossed(on: np.ndarray, broken: np.ndarray, Q: np.ndarray, p: LaserFirstParams,
             inside: np.ndarray | None = None) -> np.ndarray:
    """Places ``Q`` that lines run on across (``on``: points of unbroken stretches, ``broken``: of breaks).
    ``inside``: those of ``on`` well inside a gap or a wrong place; they speak for ``inside_mm``."""
    n = _count(on, Q, p.cross_mm)
    seen = n > 0 if inside is None else (n > 0) | (_count(on[inside], Q, p.inside_mm) > 0)
    return seen & (_count(broken, Q, p.cross_mm) <= p.breaks * n)


# --------------------------------------------------------------------------- the laser surface
@dataclass
class _Fit:
    at: np.ndarray  # the place on the laser surface
    held: np.ndarray  # the lasers hold it (all the conditions)
    near: np.ndarray  # there is a laser surface to go towards


def _fit(L: _Cells, x: np.ndarray, n: np.ndarray, r: float, p: LaserFirstParams, some: int = 64, most: int = _MOST,
         moments: int = 1) -> _Fit:
    """The laser surface near the places ``x`` with about the normals ``n``: a plane through the cells within ``r`` that
    face the same way, on which at least ``moments`` agree. ``some`` cells are looked at, ``most`` where those do not reach
    out to ``r``."""
    out = _Fit(x.copy(), np.zeros(len(x), bool), np.zeros(len(x), bool))
    if not len(L):
        return out
    todo = [(np.arange(a, min(a + _CHUNK, len(x))), some) for a in range(0, len(x), _CHUNK)]
    while todo:
        s, k = todo.pop()
        xs, ns = x[s], n[s]
        ok, j, d = _near(L.tree, xs, k, r)
        full = ok.all(axis=1) if k < most and ok.shape[1] == k else np.zeros(len(s), bool)
        if full.any():  # crossed so often that the nearest cells do not reach out to ``r``: more of them
            i = s[full]
            todo += [(i[a:a + _CHUNK // 8], most) for a in range(0, len(i), _CHUNK // 8)]
            s, xs, ns, ok, j, d = s[~full], xs[~full], ns[~full], ok[~full], j[~full], d[~full]
            if not len(s):
                continue
        ok &= np.einsum("nkj,nj->nk", L.N[j], ns) > p.facing
        any_ = ok.sum(axis=1) >= 3
        if not any_.any():
            continue
        s, xs, ns, ok, j, d = s[any_], xs[any_], ns[any_], ok[any_], j[any_], d[any_]
        w = np.where(ok, np.exp(-np.where(ok, d, 0.0) ** 2 / (0.5 * r * r)), 0.0)
        W = w.sum(axis=1)
        good = W > 1e-6
        W = np.where(good, W, 1.0)
        Y = L.X[j] - xs[:, None]
        c = np.einsum("nk,nkj->nj", w, Y) / W[:, None]
        Y -= c[:, None]
        ev, U = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w, Y, Y) / W[:, None, None])
        nn = U[:, :, 0]
        nn *= np.where(np.einsum("ij,ij->i", nn, ns) < 0, -1.0, 1.0)[:, None]
        h = np.einsum("nkj,nj->nk", Y, nn)  # height over the plane; and beside the place
        up = np.einsum("ij,ij->i", c, nn)
        lat = Y + c[:, None] - (h + up[:, None])[..., None] * nn[:, None]
        use = ok & (np.einsum("nkj,nkj->nk", lat, lat) < 4.0)
        # each moment's mean height
        M = np.where(use, L.m[j], -1)
        o = np.argsort(M, axis=1, kind="stable")
        Ms, hs = np.take_along_axis(M, o, 1), np.take_along_axis(np.where(use, h, 0.0), o, 1)
        new = np.c_[np.ones(len(Ms), bool), Ms[:, 1:] != Ms[:, :-1]]
        g = np.cumsum(new.reshape(-1)) - 1
        cnt, tot = np.bincount(g), np.bincount(g, hs.reshape(-1))
        row = np.repeat(np.arange(len(Ms)), new.sum(axis=1))
        real = Ms[new] >= 0
        every = np.bincount(row, real, len(Ms))
        agree = np.bincount(row, real & (np.abs(tot / cnt) <= p.agree_mm), len(Ms))
        off = np.sqrt((np.einsum("nk,nkj->nj", w, lat) ** 2).sum(axis=1)) / W
        flat = good & (ev[:, 1] > p.plane_mm ** 2)
        out.at[s] = np.where(good[:, None], xs + up[:, None] * nn, xs)
        out.held[s] = flat & (agree >= np.maximum(p.share * every, moments)) & (ev[:, 0] < p.spread_mm ** 2) & (off < p.side_mm)
        out.near[s] = flat
    return out


# --------------------------------------------------------------------------- moments tied to a place
def _on(L: _Cells, scene, p: LaserFirstParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(height, face, on)`` of each cell over the surface ``scene`` under it that faces its camera."""
    h, d, f, n = _closest(scene, L.X)
    return h, f, (d < 3.0) & (np.abs(h) >= 0.9 * d) & (np.einsum("ij,ij->i", L.N, n) > p.facing)


def _ties(L: _Cells, over: tuple, stays: np.ndarray, X: np.ndarray, lab: np.ndarray, p: LaserFirstParams):
    """Which moments are tied to which place, the cells that count (put right by what their moment is off), and what the ties
    cannot see. ``over``: :func:`_on`; ``stays``: per face of that
    surface; ``X``, ``lab``: points of the places and the number of each. Returns ``(tied (places, moments), cells,
    blind (places, moments, 3, 3), shift (places, moments, 3))``: a cell counts for the place it is nearest to, when its moment's cells round that place lie on surface that
    stays, and when these would show a path error that lifts it (their normals reach where its own leans to). ``n @ blind @ n``:
    how far a normal ``n`` leans to where a moment's do not reach (sine squared). ``shift``: how far the moment is off there."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    n = int(lab.max()) + 1
    tied, usable = np.zeros((n, int(L.m.max()) + 1), bool), np.zeros(len(L), bool)
    dark, shift = np.zeros((*tied.shape, 3, 3), np.float32), np.zeros((*tied.shape, 3))
    at = np.zeros(len(L), np.int64)
    h, f, on = over
    lo, hi = p.tie_reach_mm
    box = np.flatnonzero(_Near(X, hi)(L.X))
    ring = box[on[box] & stays[f[box]]]
    d, j = cKDTree(X).query(L.X[box], distance_upper_bound=p.reach_mm + 2.0, workers=-1)
    k = np.isfinite(d)
    mine, whose = box[k], lab[j[k]]
    o = np.argsort(whose, kind="stable")
    mine, st = mine[o], np.searchsorted(whose[o], np.arange(n + 1))
    po = np.argsort(lab, kind="stable")
    ps = np.searchsorted(lab[po], np.arange(n + 1))
    R = L.X[ring]
    for c in range(n):
        Q, cells = X[po[ps[c]:ps[c + 1]]], mine[st[c]:st[c + 1]]
        if not len(Q) or not len(cells):
            continue
        k = np.flatnonzero(((R > Q.min(axis=0) - hi) & (R < Q.max(axis=0) + hi)).all(axis=1))
        if len(k) < p.tie_cells:
            continue
        e = cKDTree(Q).query(R[k], distance_upper_bound=hi, workers=-1 if len(k) > 5000 else 1)[0]
        i = ring[k[np.isfinite(e) & (e > lo)]]
        i = i[np.argsort(L.m[i], kind="stable")]
        for q in np.split(i, np.flatnonzero(np.diff(L.m[i])) + 1):
            if len(q) < p.tie_cells:
                continue
            mid = np.median(h[q])
            N = L.N[q].astype(np.float64)
            ev, U = np.linalg.eigh(N.T @ N / len(q))
            blind, see = U[:, ev < 0.1], U[:, ev >= 0.1]  # directions in which this moment may be off without its cells showing it ...
            off = see @ ((see.T @ (N.T @ np.clip(h[q], mid - p.agree_mm, mid + p.agree_mm))) / len(q) / ev[ev >= 0.1])  # ... and how far it is, in the others
            if np.median(np.abs(h[q] - N @ off)) > p.tie_rest_mm:
                continue
            w = cells[L.m[cells] == L.m[q[0]]]
            shift[c, L.m[q[0]]] = off
            dark[c, L.m[q[0]]] = blind @ blind.T
            usable[w] = (((L.N[w] @ blind) ** 2).sum(axis=1) < p.tie_slope ** 2) & (np.abs(L.N[w] @ off) < p.tie_mm)
            at[w], tied[c, L.m[q[0]]] = c, usable[w].any()
    U = L.part(usable)
    return tied, _Cells(U.X - shift[at[usable], U.m], U.eye, U.m, U.N, U.half), dark, shift


# --------------------------------------------------------------------------- thin parts
def _room(scene, X: np.ndarray, N: np.ndarray, skip: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """How far behind and in front of each place the next surface lies (mm; inf: none)."""
    out = []
    for s in (-1.0, 1.0):
        t = _cast(scene, X + s * skip * N, s * N)["t_hit"].numpy() + skip
        out.append(np.where(np.linalg.norm(N, axis=1) > 0.5, t, 0.0))
    return out[0], out[1]


class _Backs:
    """The surfaces of the mesh and of the laser cells near some places, thinned to one point per 2 mm and side, for the
    question which places are part of something thin. (The side is the main direction of the normal: a place asks only the
    points that face the other way, so its own surface never fills up the answer.)"""

    def __init__(self, V: np.ndarray, N: np.ndarray, L: _Cells, near: np.ndarray, p: LaserFirstParams):
        from scipy.spatial import cKDTree  # noqa: PLC0415

        box, X, D = _Near(near, p.thin_beside_mm + 2.0), [], []
        for Y, M in ((V, N), (L.X, L.N)):
            k = np.flatnonzero(M.any(axis=1))
            k = k[box(Y[k])]
            X.append(Y[k])
            D.append(np.asarray(M[k], np.float64))
        X, D = np.concatenate(X), np.concatenate(D)
        ax = np.argmax(np.abs(D), axis=1)
        key = np.c_[np.floor(X / 2.0).astype(np.int64), 2 * ax + (D[np.arange(len(ax)), ax] > 0)]
        _, inv, n = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        self.X, self.N, self.p, self.trees = _mean(X, inv, n), _unit(_mean(D, inv, n)), p, []
        for a in range(3):
            for s in (-1.0, 1.0):
                k = np.flatnonzero(s * self.N[:, a] > 0.25)
                self.trees.append((k, cKDTree(self.X[k]) if len(k) else None))

    def __call__(self, X: np.ndarray, N: np.ndarray, behind: np.ndarray) -> np.ndarray:
        """Places ``X`` (normals ``N``) that are thin: a surface straight ``behind`` them (mm, :func:`_room`) or at least three
        such points; where nothing lies behind within ``thin_beside_mm`` (the back has a gap, or was never seen) also points up to
        that far to the side."""
        p, out = self.p, np.zeros(len(X), bool)
        r = float(np.hypot(p.thin_mm, p.thin_beside_mm))
        side = np.where(behind > p.thin_beside_mm, p.thin_beside_mm, 2.0)
        ax = np.argmax(np.abs(N), axis=1)
        up = N[np.arange(len(N)), ax] > 0
        for a in range(3):
            for s in (0, 1):
                k, tree = self.trees[2 * a + 1 - s]  # those that face the other way
                w = np.flatnonzero((ax == a) & (up == bool(s)))
                for b in range(0, len(w) if tree is not None else 0, _CHUNK):
                    i = w[b:b + _CHUNK]
                    ok, j, _ = _near(tree, X[i], 96, r)
                    j = k[j]
                    ok &= np.einsum("nkj,nj->nk", self.N[j], N[i]) < -p.facing
                    e = self.X[j] - X[i][:, None]
                    h = np.einsum("nkj,nj->nk", e, N[i])
                    ok &= (h > -p.thin_mm) & (h < p.clear_mm) & (np.einsum("nkj,nkj->nk", e, e) - h * h < side[i, None] ** 2)
                    out[i] = ok.sum(axis=1) >= 3
        return out | (behind < p.thin_mm)


def _mask(i: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    out[i] = True
    return out


def _grow(A, sel: np.ndarray, rings: int) -> np.ndarray:
    for _ in range(rings):
        sel = sel | (A @ sel.astype(np.float32) > 0)
    return sel


# --------------------------------------------------------------------------- move
def _contradicted(V: np.ndarray, N: np.ndarray, L: _Cells, off: np.ndarray, p: LaserFirstParams, say: Progress,
                  lean: Callable | None = None) -> np.ndarray:
    """Vertices with a laser surface of several moments beside them (up to ``reach_mm``). ``off``: the cells that lie on no
    surface of their own; only near those is there anything to find. ``lean(vertices, moments)``: whether each moment says
    anything about each vertex."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    out = np.zeros(len(V), bool)
    if not off.any() or not len(V):
        return out
    near = np.flatnonzero(np.isfinite(cKDTree(L.X[off]).query(V, distance_upper_bound=p.reach_mm, workers=-1)[0]))
    for a in range(0, len(near), _CHUNK):
        say(a / len(near), "comparing the surface with the laser lines")
        s = near[a:a + _CHUNK]
        ok, j, _ = _near(L.tree, V[s], 96, p.reach_mm)
        ok &= np.einsum("nkj,nj->nk", L.N[j], N[s]) > p.facing
        e = L.X[j] - V[s][:, None]
        h = np.einsum("nkj,nj->nk", e, N[s])
        ok &= np.einsum("nkj,nkj->nk", e, e) - h * h < p.beside_mm ** 2
        if lean is not None:
            m, which = np.unique(L.m[j], return_inverse=True)
            ok &= np.take_along_axis(lean(s, m), which.reshape(j.shape), 1)
        m = lambda w: _distinct(np.where(ok & w, L.m[j], -1))  # noqa: E731, B023
        out[s] = np.maximum(m(h > p.front_mm), m(h < -p.front_mm)) >= p.contra
    return out


def _measure(V: np.ndarray, W: np.ndarray, F: np.ndarray, N: np.ndarray, D: np.ndarray, moved: np.ndarray, scene,
             p: LaserFirstParams) -> np.ndarray:
    """The ``moved`` vertices of the finished surface ``W`` (before: ``V``, normals ``N``, ``scene``) that cannot stay: thin
    behind, too near to a surface in front, gone through one on the way or past one that moved too, or folded (against
    ``D``, the way the surface there faces)."""
    bad = np.zeros(len(V), bool)
    f, v = np.flatnonzero(moved[F].any(axis=1)), np.flatnonzero(moved)
    n1, a1 = face_normals(W, F[f])
    n0, a0 = face_normals(V, F[f])
    fold = ((np.einsum("ij,ij->i", n1, D[F[f]].sum(axis=1)) <= 0.0) | (a1 < 1e-6)) & (a0 > 1e-6)
    bad[F[f[fold]].reshape(-1)] = True
    now = _scene(W, F[_Near(W[v], 4.0 * p.reach_mm)(W[F].mean(axis=1))])
    step = W[v] - V[v]
    far = np.linalg.norm(step, axis=1)
    for X, M, X0, M0, who in ((W[v], vertex_normals(W, F)[v], V[v], N[v], v[:, None]),
                              (W[F[f]].mean(axis=1), n1, V[F[f]].mean(axis=1), n0, F[f])):
        (b1, f1), (b0, f0) = _room(now, X, M), _room(scene, X0, M0)
        bad[who[((b1 < p.thin_mm) & (b1 < b0 - 0.1)) | ((f1 < p.clear_mm) & (f1 < f0 - 0.1))].reshape(-1)] = True
        lost = (b0 < 2.0 * p.reach_mm) & (b1 > b0 + 2.0 * p.reach_mm)  # its back is no longer behind it, though it faces the same way
        bad[who[lost & (np.einsum("ij,ij->i", M, M0) > 0.9)].reshape(-1)] = True
    d = step / np.maximum(far, 1e-9)[:, None]
    bad[v[(far > 0.1) & (_cast(scene, V[v] + 0.05 * d, d)["t_hit"].numpy() + 0.05 < far)]] = True
    return bad & moved


def _settle(V: np.ndarray, V2: np.ndarray, F: np.ndarray, N: np.ndarray, D: np.ndarray, A, core: np.ndarray, ok: np.ndarray,
            lit: np.ndarray, area: np.ndarray, scene, p: LaserFirstParams, count: dict) -> np.ndarray:
    """The mesh with the vertices ``ok`` at their new places ``V2``. Towards vertices that stay and have no line on them
    (``lit``: a line on it) the change runs out at 45 degrees. Then it is measured, and what fails goes back: first the
    vertices and their neighbours, in the end the whole place. A place keeps ``move_mm2`` of its ``core`` or goes back."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    for turn in range(8):
        i, lab, size = _places(A, ok, area)
        if not len(i):
            return V
        ok = _mask(i[(np.bincount(lab, core[i] * area[i], len(size)) >= p.move_mm2)[lab]], len(V))
        i = np.flatnonzero(ok)
        if not len(i):
            return V
        stay = np.flatnonzero(_grow(A, ok, 1) & ~ok & ~lit & (area > 0))
        step = V2[i] - V[i]
        most = cKDTree(V[stay]).query(V[i], workers=-1)[0] if len(stay) else np.full(len(i), np.inf)
        W = V.copy()
        W[i] += step * np.minimum(1.0, most / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]
        moved = (W != V).any(axis=1)
        if not moved.any():
            return V
        bad = _measure(V, W, F, N, D, moved, scene, p)
        if not bad.any():
            return W
        count["back_mm2"] += float(area[bad].sum())
        if turn < 4:
            ok &= ~_grow(A, bad, 1)
        else:
            i, lab, size = _places(A, ok, area)
            ok[i[(np.bincount(lab, bad[i], len(size)) > 0)[lab]]] = False
    return V


def _move(V: np.ndarray, F: np.ndarray, A, L: _Cells, lines: _Lines, use: np.ndarray, scene, fixed: np.ndarray,
          allowed: np.ndarray | None, wrong: np.ndarray, p: LaserFirstParams, count: dict,
          say: Progress) -> tuple[np.ndarray, np.ndarray]:
    """``(the vertices, those of a wrong surface moved to where the lasers saw it; which ones look wrong)``. ``use``: the
    moments of the lines, ``fixed``: vertices that stay, ``allowed``: only these may be wrong places, ``wrong``: those that
    were seen to look wrong before (no surface to tie a moment to)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    N, area = vertex_normals(V, F), _vertex_areas(V, F)
    over = _on(L, scene, p)
    off = L.N.any(axis=1) & ~(over[2] & (np.abs(over[0]) < p.front_mm))
    who = np.flatnonzero((area > 0) & ~fixed if allowed is None else allowed & (area > 0) & ~fixed)
    bad = np.zeros(len(V), bool)
    bad[who] = _contradicted(V[who], N[who], L, off, p, lambda f, m: say(0.4 * f, m))
    looks = bad | wrong
    i, lab, size = _places(A, _grow(A, looks, 2) & (area > 0), area)  # (a tie is asked for round the whole of what looks wrong)
    if not len(i):
        return V, looks
    keep = np.bincount(lab, bad[i] * area[i], len(size)) > 0
    i, lab = i[keep[lab]], (np.cumsum(keep) - 1)[lab[keep[lab]]]
    if not len(i):
        return V, looks
    # what is thin stays, and only moments that are tied to the place count there
    backs = _Backs(V, N, L, V[i], p)
    depth = np.zeros(len(V))
    depth[i] = _room(scene, V[i], N[i])[0]
    thin = _mask(i[backs(V[i], N[i], depth[i])], len(V))
    count["thin_mm2"] += float(area[thin & bad].sum())
    say(0.45, "comparing the surface with the laser lines")
    tied, T, blind, shift = _ties(L, over, ~_grow(A, looks, 2)[F].any(axis=1), V[i], lab, p)
    k = bad[i] & ~thin[i]
    w, at = i[k], lab[k]
    M = _unit(A[w] @ N + N[w])  # (the way the surface faces there, not every bump of it)
    lean = lambda s, m: np.einsum("ni,nkij,nj->nk", M[s], blind[at[s]][:, m], M[s]) < p.tie_slope ** 2  # noqa: E731
    core = np.zeros(len(V), bool)
    if len(T):
        core[w] = _contradicted(V[w], N[w], T, np.ones(len(T), bool), p, lambda f, m: None, lean)
    count["not_tied_mm2"] += float(area[bad & ~thin & ~core].sum())
    if not core.any():
        return V, looks
    # what lies round it goes along; smooth directions to go in, then towards the lasers in turns
    near = np.flatnonzero(_grow(A, core, 8) & (area > 0) & ~thin & ~fixed)
    c = np.flatnonzero(core)
    c = c[cKDTree(V[c]).query(V[near], workers=-1)[1]]
    e = V[near] - V[c]
    h = np.einsum("ij,ij->i", e, N[c])  # (the foot of a wrong level lies as far below it as the level is high)
    near = near[(np.abs(h) < p.reach_mm) & (np.einsum("ij,ij->i", e, e) - h * h < p.along_mm ** 2)]
    r = np.flatnonzero(core | _mask(near, len(V)))
    depth[r] = _room(scene, V[r], N[r])[0]
    region = _mask(r, len(V))
    Ar, D = A[r], N.copy()
    for _ in range(40):
        x = Ar @ D
        D[r] = x / np.maximum(np.linalg.norm(x, axis=1), 1e-9)[:, None]
    V2 = V.copy()
    for q in (5.0, 4.0, 3.0, p.fit_mm, p.fit_mm):
        f = _fit(T, V2[r], D[r], q, p)
        V2[r[f.held]] = f.at[f.held]
        V2 = _ease(V2, A, region, 2, 0.4)
    say(0.7, "laying the surface on the laser lines")
    f = _fit(T, V2[r], D[r], p.fit_mm, p)
    V2[r[f.held]] = f.at[f.held]
    # only where lines run on across the new place, and clearly more of them than over the old one
    on, broken, mine = lines.near(np.concatenate([V[r], V2[r]]), use, V[i], lab, tied, shift)
    lit = _mask(r[_count(on, V[r], p.cross_mm) > 0], len(V))
    good = _crossed(mine, broken, V2[r], p, _closest(scene, mine)[1] > p.front_mm)
    wide = np.linalg.norm(V2[r] - V[r], axis=1) > p.front_mm
    new, old = (np.where(wide, _count(mine, Q, p.cross_mm), _count(mine, Q, p.more_mm)) for Q in (V2[r], V[r]))
    good &= p.more * old < np.maximum(new, 1)
    k = r[good]
    good[good] = ~backs(V2[k], D[k], depth[k] + np.einsum("ij,ij->i", V2[k] - V[k], N[k]))  # not where it lay, but there
    count["not_crossed_mm2"] += float(area[r[core[r] & ~good]].sum())
    ok = _mask(r[good], len(V))
    ok |= core & (A @ (~ok & (area > 0)).astype(np.float32) == 0)  # the lines only missed it
    say(0.8, "measuring the new surface")
    return _settle(V, V2, F, N, D, A, core, ok, lit, area, scene, p, count), looks


# --------------------------------------------------------------------------- close
def _split(V: np.ndarray, N: np.ndarray, L: float, tree, facing: np.ndarray, reach: float, tick: Callable[[], None]):
    """The triangles ``N`` with their long inner edges cut until none is over ``L``; what no laser cell (``tree``, with
    the normals ``facing``) comes near that faces the same way is dropped instead (it will stay open). New vertices come
    after ``V``."""
    old = 0  # these were looked at before
    for turn in range(80):
        tick()
        T = N[old:]
        c = V[T].mean(axis=1)
        rad = np.linalg.norm(V[T] - c[:, None], axis=2).max(axis=1)
        k = rad > 10.0  # a large triangle: whatever way it faces, its parts may turn
        ok, j, d = _near(tree, c, 12, 60.0)
        ok &= d <= (rad + reach)[:, None]
        ok &= k[:, None] | (np.einsum("nkj,nj->nk", facing[j], face_normals(V, T)[0]) > 0.0)
        N = np.vstack([N[:old], T[ok.any(axis=1) | (rad > 50.0)]])
        if not len(N):
            break
        et = edge_table(N, len(V))
        he = et.he_edge.reshape(-1, 3)  # the edge from corner k to k + 1
        ln = np.linalg.norm(V[et.v0] - V[et.v1], axis=1)
        ln[et.counts != 2] = 0.0  # the rim stays
        big = ln[he].argmax(axis=1)
        e = he[np.arange(len(N)), big]
        want = ln[e] > L
        if not want.any():
            break
        votes = np.bincount(e[want], minlength=et.n_edges)
        cut = np.flatnonzero(votes == 2)  # the longest edge of both its triangles
        if len(cut) < 0.02 * want.sum():  # hardly any: the longest ones, one per triangle
            cand = np.flatnonzero(votes > 0)
            cand = cand[np.argsort(-ln[cand], kind="stable")]
            rank = np.full(et.n_edges, 1 << 40)
            rank[cand] = np.arange(len(cand))
            best = rank[he].min(axis=1)  # each triangle's longest wanted edge; cut where both choose it
            f0, f1 = (et.he_order[et.edge_start[cand] + s] // 3 for s in (0, 1))
            cut = np.sort(cand[(best[f0] == rank[cand]) & (best[f1] == rank[cand])])
        new = np.full(et.n_edges, -1, np.int64)
        new[cut] = len(V) + np.arange(len(cut))
        V = np.vstack([V, 0.5 * (V[et.v0[cut]] + V[et.v1[cut]])])
        me = new[he]
        hit = me.max(axis=1) >= 0
        out = [N[~hit]]
        old = len(out[0])
        for k in range(3):
            s = me[:, k] >= 0
            a, b, o, q = N[s, k], N[s, (k + 1) % 3], N[s, (k + 2) % 3], me[s, k]
            out += [np.c_[a, q, o], np.c_[q, b, o]]
        N = np.vstack(out)
    return V, N


def _looked_through(V: np.ndarray, N: np.ndarray, L: _Cells, margin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cells seen through the triangles ``N`` from their front, over ``margin`` behind them: ``(cell, the place on
    the triangles, the triangle)``."""
    X, E = L.X, L.eye
    d = X - E
    D = np.linalg.norm(d, axis=1)
    d = d / np.maximum(D, 1e-9)[:, None]
    r = _cast(_scene(V, N), E, d)
    t, n = r["t_hit"].numpy().astype(np.float64), r["primitive_normals"].numpy()
    k = np.flatnonzero(np.isfinite(t) & (t < D - margin) & (np.einsum("ij,ij->i", n, d) < -0.35))
    return k, E[k] + t[k, None] * d[k], r["primitive_ids"].numpy().astype(np.int64)[k]


def _close(V: np.ndarray, F: np.ndarray, doubt: np.ndarray, L: _Cells, lines: _Lines, use: np.ndarray,
           allowed: np.ndarray | None, p: LaserFirstParams, count: dict, say: Progress) -> tuple[np.ndarray, np.ndarray]:
    """``(V with new vertices after the old, new triangles)``: the gaps' surface where the lasers hold it and their lines
    run on across it. ``doubt``: vertices that were moved or look wrong (no surface to tie a moment to), ``allowed``: only
    near these places."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    n0, none = len(V), np.zeros((0, 3), np.int64)
    # only what the surface does not explain yet can close a gap: cells on a laser surface where there is none under them
    scene = _scene(V, F)
    over = _on(L, scene, p)
    news = L.N.any(axis=1) & ~(over[2] & (np.abs(over[0]) < p.gap_free_mm))
    if allowed is not None:
        news &= np.isfinite(cKDTree(allowed).query(L.X, distance_upper_bound=p.reach_mm, workers=-1)[0])
    if not news.any():
        return V, none
    # new surface hangs on the rim: only gaps with such cells beside their rim
    beside = np.isfinite(cKDTree(L.X[news]).query(V, distance_upper_bound=p.fit_mm + 1.3, workers=-1)[0])
    V1, F1 = fill_holes(V, F, p.max_rim_mm, bare_above=60, among=beside,
                        progress=lambda f, m: say(0.3 * f, "looking at the gaps"))
    N = F1[len(F):]
    if not len(N):
        return V, none
    V1, N = _split(V1, N, p.edge_mm, cKDTree(L.X[news]), L.N[news], p.reach_mm, lambda: say(0.35, "looking at the gaps"))
    if not len(N):
        return V, none
    # work on the filling alone: its rim is fixed, the rest free
    W, T, idx = compact(V1, N)
    free = idx >= n0
    A, _ = _links(T, len(W))
    W = _ease(W, A, free, 15)
    v = np.flatnonzero(free)
    if not len(v):
        return V, none
    lab = edge_components(T, len(W))[1]
    of = np.zeros(len(W), np.int64)
    of[T.reshape(-1)] = np.repeat(lab, 3)
    tied, U, _, shift = _ties(L, over, ~doubt[F].any(axis=1), W, of, p)
    count["close_not_tied"] += int((~tied.any(axis=1)).sum())
    if not len(U):
        return V, none
    S = U.together(p.cell_mm)
    for q in (6.0, 5.0, 4.0, 3.0, p.fit_mm, p.fit_mm):
        say(0.6, "laying the gaps' surface on the laser lines")
        f = _fit(S, W[v], vertex_normals(W, T)[v], q, p, 24, 24)
        step = f.at - W[v]
        step *= np.minimum(1.0, 2.0 / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]
        W[v[f.near]] += step[f.near]
        W = _ease(W, A, free, 2, 0.4)
        if q == 5.0:  # what found no laser surface by now will not: it only follows its neighbours
            v = v[f.near | _grow(A, _mask(v[f.near], len(W)), 4)[v]]
            if not len(v):
                return V, none
    say(0.8, "laying the gaps' surface on the laser lines")
    v = v[f.near]
    f = _fit(U, W[v], vertex_normals(W, T)[v], p.fit_mm, p)
    W[v[f.held]] = f.at[f.held]
    ok = ~free
    ok[v] = f.held
    fn, area = face_normals(W, T)
    c = W[T].mean(axis=1)
    keep = ok[T].all(axis=1) & (area > 1e-6)
    if allowed is not None:
        keep &= np.isfinite(cKDTree(allowed).query(c, distance_upper_bound=p.edge_mm, workers=-1)[0])
    k = np.flatnonzero(keep)
    if not len(k):
        return V, none
    # the lines run on across every part of a triangle: its middle and half way from there to each corner
    _, broken, on = lines.near(c[k], use, W, of, tied, shift)
    Q = np.concatenate([c[k]] + [0.5 * (c[k] + W[T[k, a]]) for a in range(3)])
    inside = cKDTree(W[~free]).query(on, workers=-1)[0] > p.inside_mm if len(on) else np.zeros(0, bool)
    yes = _crossed(on, broken, Q, p, inside).reshape(4, -1).all(axis=0)
    count["close_not_crossed_mm2"] += float(area[k[~yes]].sum())
    keep[k[~yes]] = False
    k = k[yes]
    if len(k):
        cell, at, _ = _looked_through(W, T[k], L, p.ray_mm)
        if len(cell):
            o, j, _ = _near(cKDTree(at), c[k], 32, 0.7)
            seen = _distinct(np.where(o, L.m[cell][j], -1)) >= p.through
            count["close_through_mm2"] += float(area[k[seen]].sum())
            keep[k[seen]] = False
    T = _tidy(W, T[keep], free, p)
    if len(T):  # measured on the finished mesh: nothing thin, nothing close in front
        fn, area = face_normals(W, T)
        c = W[T].mean(axis=1)
        behind, front = _room(_scene(np.vstack([V, W]), np.vstack([F, T + n0])), c, fn)
        tight = (front < p.clear_mm) | _Backs(V, vertex_normals(V, F), L, c, p)(c, fn, behind)
        count["close_near_other_mm2"] += float(area[tight].sum())
        T = _tidy(W, T[~tight], free, p)
    if not len(T):
        return V, none
    k = np.unique(T)
    k = k[free[k]]
    back = idx.copy()
    back[k] = n0 + np.arange(len(k))
    return np.vstack([V, W[k]]), back[T]


def _tidy(W: np.ndarray, T: np.ndarray, free: np.ndarray, p: LaserFirstParams) -> np.ndarray:
    """Without teeth (triangles with two open edges that are not the rim's), and only pieces of ``close_mm2`` that hang
    on the rim by an edge."""
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    for _ in range(4):
        if not len(T):
            return T
        et = edge_table(T, len(W))
        bare = (et.counts == 1) & (free[et.v0] | free[et.v1])
        tooth = bare[et.he_edge].reshape(-1, 3).sum(axis=1) >= 2
        if not tooth.any():
            break
        T = T[~tooth]
    if not len(T):
        return T
    et = edge_table(T, len(W))
    two = np.flatnonzero(et.counts == 2)
    a, b = (et.he_order[et.edge_start[two] + s] // 3 for s in (0, 1))
    _, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(T), len(T))), directed=False)
    hangs = np.bincount(lab, ((~free[et.v0] & ~free[et.v1] & (et.counts == 1))[et.he_edge].reshape(-1, 3)).any(axis=1)) > 0
    return T[(hangs & (np.bincount(lab, face_areas(W, T)) >= p.close_mm2))[lab]]


# --------------------------------------------------------------------------- cut
def _breaks(P: np.ndarray, line: np.ndarray, m: np.ndarray, scene, p: LaserFirstParams):
    """Places on the surface over which a line has no point although both ends of its break lie on the surface, with the
    moment of each. The points of a line are taken along its own direction."""
    o = np.argsort(line, kind="stable")
    l = np.cumsum(np.r_[True, line[o][1:] != line[o][:-1]]) - 1
    k = int(l[-1]) + 1
    cnt = np.bincount(l, minlength=k).astype(np.float64)
    q = P[o] - rows(np.stack([np.bincount(l, P[o][:, c], k) for c in range(3)], axis=1) / cnt[:, None], l)
    C = np.empty((k, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            C[:, i, j] = C[:, j, i] = np.bincount(l, q[:, i] * q[:, j], k)
    t = np.einsum("ij,ij->i", q, rows(np.linalg.eigh(C)[1][:, :, 2], l))
    s = np.lexsort((t, l))
    o, l, t = o[s], l[s], t[s]
    h, d, _, _ = _closest(scene, P[o])
    on = np.flatnonzero(d < 0.6)  # only these ends count: what lies deeper between them does not close the break
    a, b = on[:-1], on[1:]
    gap = np.linalg.norm(P[o[a]] - P[o[b]], axis=1)
    s = (l[a] == l[b]) & (gap > p.gap_mm[0]) & (gap < p.gap_mm[1]) & (np.abs(h[a] - h[b]) < 0.5)
    a, b = o[a[s]], o[b[s]]
    u = np.linspace(0.1, 0.9, 12)
    B = (P[a][:, None] * (1 - u)[:, None] + P[b][:, None] * u[:, None]).reshape(-1, 3)
    M = np.repeat(m[a], 12)
    if len(B):
        s = _closest(scene, B)[1] < 1.0  # there is a skin to take out
        B, M = B[s], M[s]
    return B, M


def _holes(V: np.ndarray, F: np.ndarray, A, L: _Cells, behind: _Cells, lines, scene, p: LaserFirstParams,
           count: dict, say: Progress) -> tuple[np.ndarray, list]:
    """The vertices of the skins over real holes, and every place looked at with what was found there. ``behind``: the
    cells that may be seen through the surface (every point a picture showed, or the measured ones)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    hole = np.zeros(len(V), bool)
    found: list[dict] = []
    say(0.0, "looking for closed holes")
    cell, at, _ = _looked_through(V, F, behind, p.ray_mm)
    B, bm = _breaks(*lines, scene, p)
    if not len(cell) or not len(B):
        return hole, found
    # only points seen through a break whose own two ends lie on the surface: there the same moment shows the rim at its
    # height, so the path's error there is small. (A path 2 mm off sees a whole plate 2 mm deep, again and again.)
    m = behind.m[cell]
    ok, j, _ = _near(cKDTree(B), at, 64, p.gap_mm[0] / 2)
    k = (ok & (bm[j] == m[:, None])).any(axis=1)
    cell, at, m = cell[k], at[k], m[k]
    if not len(cell):
        return hole, found
    # seen again: the points behind lie on a surface that other moments saw there too, or on the finished one, facing the
    # camera. A glint's points lie at another depth in each view: they fill a space, no surface
    X, E = behind.X[cell], behind.eye[cell]
    h, d, _, n = _closest(scene, X)
    again = (d < 0.6) & (np.einsum("ij,ij->i", E - X, n) > 0)
    deeper = behind.part(cell)
    deeper.N = _normals(X, E, p, lambda f, m: None)
    again |= _fit(deeper, X, deeper.N, p.fit_mm, replace(p, plane_mm=0.25, side_mm=p.fit_mm), moments=2).held
    deep = np.linalg.norm(X - at, axis=1)
    # moments per vertex
    N, area = vertex_normals(V, F), _vertex_areas(V, F)
    tt, tb, tv = cKDTree(at), cKDTree(B), cKDTree(V)
    near = np.zeros(len(V), bool)
    near[np.unique(np.concatenate(tv.query_ball_point(at, 1.0, workers=-1)).astype(np.int64))] = True
    i = np.flatnonzero(near & (area > 0))
    thr, brk, own = (np.zeros(len(V), np.int32) for _ in range(3))
    for a in range(0, len(i), _CHUNK):
        q = i[a:a + _CHUNK]
        o, j, _ = _near(tt, V[q], 48, 0.8)
        thr[q] = _distinct(np.where(o, m[j], -1))
        o, j, _ = _near(tb, V[q], 96, 0.8)
        brk[q] = _distinct(np.where(o, bm[j], -1))
        o, j, _ = _near(L.tree, V[q], 32, 0.8)
        o &= np.abs(np.einsum("nkj,nj->nk", L.X[j] - V[q][:, None], N[q])) < 0.5
        own[q] = _distinct(np.where(o, L.m[j], -1))
    seed = (thr >= 2) & (brk >= 3) & (thr + brk >= 1.5 * own)
    wide = seed | ((thr + brk >= 3) & (brk >= 2) & (thr + brk >= 0.8 * own))
    i, lab, size = _places(A, wide, area)
    core = np.bincount(lab, seed[i] * area[i], len(size)) if len(i) else size
    for c in np.flatnonzero(core >= p.core_mm2):
        v = i[lab == c]
        mid = V[v].mean(axis=0)
        around = np.unique(np.concatenate(tv.query_ball_point(V[v], p.ring_mm[1])).astype(np.int64))
        r = around[cKDTree(V[v]).query(V[around])[0] > p.ring_mm[0]]
        r = r[~np.isin(r, v)]
        if len(r) < 12:
            continue
        o, nr = np.median(V[r], axis=0), None
        X = V[r]
        for _ in range(4):
            y = X - X.mean(axis=0)
            nr = np.linalg.svd(y, full_matrices=False)[2][2]
            o, e = X.mean(axis=0), (V[r] - X.mean(axis=0)) @ nr
            X = V[r][np.abs(e) < 2.0 * np.median(np.abs(e)) + 0.1]
        e = (V[r] - o) @ nr
        ln = _near(L.tree, V[r], 8, 1.0)
        hr = np.abs(np.einsum("nkj,nj->nk", L.X[ln[1]] - V[r][:, None], N[r])) < 0.5
        flat = float(np.mean((np.abs(e) < p.ring_flat_mm) & (ln[0] & hr).any(axis=1)))
        ax = np.linalg.svd(nr[None])[2][1:]
        round_ = len(np.unique(np.floor(np.arctan2(*((V[r] - mid) @ ax.T).T) / (np.pi / 6))))
        t = np.unique(np.concatenate(tt.query_ball_point(V[v], 0.8)).astype(np.int64))
        depth, rep = float(np.median(deep[t])), float(np.mean(again[t]))
        q = (V[v] - mid) @ ax.T
        q -= np.average(q, axis=0, weights=area[v])
        a, b = np.sqrt(np.maximum(np.linalg.eigvalsh((q * area[v][:, None]).T @ q / area[v].sum()), 1e-6))
        long, full = float(b / a), float(min(1.0, area[v].sum() / (4.0 * np.pi * b * b)))
        why = ("not_round" if long > p.long or full < p.full else "rim_not_flat" if flat < p.ring_share or round_ < 11 else "too_shallow" if depth < p.deep_mm
               else "not_seen_again" if rep < p.again else "")
        found.append({"at": np.round(mid, 1).tolist(), "mm2": _round(size[c], 1), "rim_flat": _round(flat, 2), "round": round_,
                      "long": _round(long, 1), "full": _round(full, 2), "depth_mm": _round(depth, 1), "seen_again": _round(rep, 2), "left_because": why})
        if not why:
            hole[v] = True
        else:
            count[f"left_{why}"] = count.get(f"left_{why}", 0) + 1
    return hole, found


def _sure_holes(V, F, A, L: _Cells, behind: _Cells, lines, half: np.ndarray, scene, p: LaserFirstParams, count: dict,
                say: Progress) -> tuple[np.ndarray, list]:
    """The skins over holes that all moments show and that one half of the time shows by itself at the same place, while
    in the other half more moments look through the skin than lie on it. ``lines``: :func:`_breaks`' points, ``half`` of
    each."""
    hole, found = _holes(V, F, A, L, behind, lines, scene, p, count, lambda f, m: say(f / 3, m))
    good = [q for q in found if not q["left_because"]]
    if not good:
        return hole, found
    alone = {}
    for h in (1, 0):
        k = half == h
        alone[h] = _holes(V, F, A, L.part(L.half == h), behind.part(behind.half == h), tuple(x[k] for x in lines), scene, p,
                          {}, lambda f, m, h=h: say((2 - h + f) / 3, m))[0] if k.any() else np.zeros(len(V), bool)
    i, lab, _ = _places(A, hole, np.ones(len(V)))
    cell, at, _ = _looked_through(V, F, behind, p.ray_mm)
    _, d, _, _ = _closest(scene, L.X)
    keep = np.zeros(len(V), bool)
    for q in good:
        v = i[lab == lab[np.argmin(((V[i] - np.array(q["at"])) ** 2).sum(axis=1))]]
        mid = 0.6 * np.sqrt(q["mm2"] / np.pi)  # the middle of the skin: its edge lies on the rim
        near = lambda X: ((X - np.array(q["at"])) ** 2).sum(axis=1) < mid * mid  # noqa: E731, B023
        thr, on = cell[near(at)], np.flatnonzero(near(L.X) & (d < p.own_mm))
        moments = lambda C, k, h: len(np.unique(C.m[k][C.half[k] == h]))  # noqa: E731
        sure = any(alone[h][v].any() and moments(behind, thr, 1 - h) > moments(L, on, 1 - h) for h in (1, 0))
        if sure:
            keep[v] = True
        else:
            q["left_because"] = "one_time_only"
            count["left_one_time_only"] = count.get("left_one_time_only", 0) + 1
    return keep, found


# --------------------------------------------------------------------------- the trial and its judge
def _judge(V: np.ndarray, scene, moved: np.ndarray, Vn: np.ndarray, Fn: np.ndarray, first: int,
           other: _Cells, p: LaserFirstParams) -> tuple[dict, dict]:
    """What the cells of the other half say of each connected changed place, by itself. ``V``, ``scene``: the mesh before;
    ``(Vn, Fn)``: the trial, its faces from ``first`` on new. Returns ``(report per kind, {kind: where the final mesh
    may change})``: for "move" a mask over the old vertices, for "close" the middles of the new triangles that stood it."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    report, allowed = {}, {"move": np.zeros(len(V), bool), "close": np.zeros((0, 3))}
    before = _closest(scene, other.X)[1]
    mv = np.r_[moved > 0.3, np.zeros(len(Vn) - len(V), bool)]
    for kind, sel in (("move", np.flatnonzero(mv[Fn[:first]].all(axis=1))), ("close", np.arange(first, len(Fn)))):
        if not len(sel):
            continue
        G = Fn[sel]
        n, lab = edge_components(G, len(Vn))
        mid = Vn[G].mean(axis=1)
        r = {"places": n, "stood": 0, "cells": 0, "before_mm": None, "after_mm": None, "used": False}
        report[kind] = r
        h, d, f, nn = _closest(_scene(Vn, G), other.X)  # over the changed faces: the closest place on them alone
        k = np.flatnonzero((d < p.reach_mm) & (np.abs(h) >= 0.95 * d) & (np.einsum("ij,ij->i", other.N, nn) > p.facing))
        d, c = d[k], lab[f[k]]
        b = before[k]
        news, worse, stood = b > p.judge_mm, d > b + 0.3, np.zeros(n, bool)
        for q in np.unique(c[news]):
            w = c == q
            stood[q] = ((w & news).sum() >= p.judge_cells and worse[w].mean() <= p.judge_worse
                        and np.median(d[w & news]) <= max(p.judge_mm, p.judge_ratio * np.median(b[w & news])))
        s = news & stood[c]
        if not s.any():
            continue
        near = np.isfinite(cKDTree(other.X[k[s & (d <= p.judge_mm)]]).query(mid, distance_upper_bound=p.judge_near_mm)[0]) & stood[lab]
        r.update(stood=int(stood.sum()), cells=int(s.sum()), before_mm=_round(np.median(b[s])), after_mm=_round(np.median(d[s])), used=bool(near.any()))
        if kind == "move":
            allowed["move"][G[near].reshape(-1)] = True
        else:
            allowed["close"] = mid[near]
    return report, allowed


# --------------------------------------------------------------------------- main entry
def surface_from_lasers(V: np.ndarray, F: np.ndarray, P: np.ndarray, frame: np.ndarray, laser: np.ndarray,
                        frame_time: np.ndarray, frame_eye: np.ndarray, frame_source: np.ndarray | None = None,
                        params: LaserFirstParams | None = None, *, normals: np.ndarray | None = None,
                        others: tuple[np.ndarray, np.ndarray] | None = None,
                        progress: Progress | None = None) -> LaserFirstResult:
    """Let the laser lines decide where the surface of ``(V, F)`` is (module docstring), all in mm in one frame.

    ``P`` (M,3) are the laser points, ``frame`` and ``laser`` (M,) the laser frame and the laser each came from (together its
    line), ``frame_time`` (s), ``frame_eye`` ((K,3), where the camera was) and ``frame_source`` (recording) per frame number,
    as ``laser_lines.npz`` holds them (:func:`ohs.track.fusion.load_laser_lines`). ``normals`` (M,3): the surface's at each
    point, towards the camera, if the caller knows them. ``others`` ``(points, frame)``: further points of the lines that
    were not trusted as measurements (one camera alone saw them); they are evidence for a hole only.

    The report: ``changed``; ``reason`` when nothing was (``"no_points"``, ``"no_faces"``, ``"nothing_asked"``,
    ``"not_finite"``: a vertex of a face is not, ``"no_times"``: no finite point with a time and a camera place,
    ``"few_lines"``: too few in one half of the time to check, ``"nothing_to_change"``, ``"not_confirmed"``: no place stood the
    check); ``cells``, ``moments``; ``check`` per kind and half (the places of the trial, how many stood, how far the news lay
    from the old and the new surface there); ``used`` (the kinds of change that are in the result); ``moved_mm2`` (by over 0.3 mm),
    ``moved_most_mm``, ``closed_mm2``, ``cut_mm2``, ``holes`` (every place looked at, with ``left_because``); ``left`` (areas and
    counts of what was refused, by reason; those of the trial when the final mesh was not made); ``ms``.
    """
    p = params or LaserFirstParams()
    t0 = time.perf_counter()
    top = 0.0

    def say(f: float, m: str) -> None:
        nonlocal top
        top = max(top, min(f, 1.0))
        if progress is not None:
            progress(top, m)

    V, F = as_mesh(V, F)
    n, given = len(V), V
    report: dict = {"changed": False, "reason": None, "cells": 0, "moments": 0, "check": {}, "used": [], "moved_mm2": 0.0,
                    "moved_most_mm": 0.0, "closed_mm2": 0.0, "cut_mm2": 0.0, "holes": [], "left": {}, "ms": 0.0}

    def done(r: LaserFirstResult) -> LaserFirstResult:
        report["ms"] = round(1e3 * (time.perf_counter() - t0), 1)
        r.report = report
        return r

    def same(reason: str) -> LaserFirstResult:
        report["reason"] = reason
        return done(LaserFirstResult(given.copy(), F.copy(), np.arange(n), np.zeros(n), len(F)))

    P = np.asarray(P).reshape(-1, 3)
    frame, laser = np.asarray(frame).reshape(-1).astype(np.int64), np.asarray(laser).reshape(-1).astype(np.int64)
    eye = np.asarray(frame_eye, dtype=np.float64).reshape(-1, 3)
    times = len(np.reshape(frame_time, -1))
    if len(frame) != len(P) or len(laser) != len(P):
        raise ValueError(f"{len(frame)} frame and {len(laser)} laser numbers for {len(P)} laser points")
    if len(frame) and (len(eye) <= int(frame.max()) or int(frame.min()) < 0 or times != len(eye)):
        raise ValueError(f"{len(eye)} camera places and {times} times for laser frames {int(frame.min())} to {int(frame.max())}")
    kinds = {k for k in ("move", "close", "cut") if getattr(p, k)}
    if not len(P) or not len(F) or not kinds:
        return same("no_points" if not len(P) else "no_faces" if not len(F) else "nothing_asked")
    odd = ~np.isfinite(V).all(axis=1)
    if odd.any():  # a vertex no face uses may be anything: it comes out as it went in
        if odd[F].any():
            return same("not_finite")
        V = np.where(odd[:, None], 0.0, V)
    fm, fh = _moments(frame_time, frame_source, p)
    fm[~np.isfinite(eye).all(axis=1)] = -1

    def real(P: np.ndarray, frame: np.ndarray) -> np.ndarray:  # (a point a kilometre away is no measurement)
        return (np.abs(np.nan_to_num(P, nan=np.inf)) < 1e6).all(axis=1) & (fm[frame] >= 0)

    def cells(k, a: float, b: float) -> _Cells | None:
        if not len(P[k]):
            return None
        return _gather(P[k], frame[k], eye, fm, fh, p, lambda f, m: say(a + (b - a) * f, m), None if nrm is None else nrm[k])

    nrm = None if normals is None else np.asarray(normals).reshape(-1, 3)
    good = real(P, frame)
    if not good.all():
        P, frame, laser, nrm = P[good], frame[good], laser[good], None if nrm is None else nrm[good]
    if not len(P):
        return same("no_times")
    half = fh[frame]
    one, two = cells(half == 1, 0.0, 0.1), cells(half == 0, 0.1, 0.2)
    report.update(cells=sum(len(x) for x in (one, two) if x is not None), moments=int(len(np.unique(fm[frame]))))
    if one is None or two is None or min(len(one), len(two)) < p.judge_cells:
        return same("few_lines")
    A, _ = _links(F, n)
    scene = _scene(V, F)
    hole, places, seen = np.zeros(n, bool), [], {}
    if "cut" in kinds:
        L = behind = cells(slice(None), 0.2, 0.2)
        if others is not None and len(others[0]):
            Q, q = np.asarray(others[0]).reshape(-1, 3), np.asarray(others[1]).reshape(-1).astype(np.int64)
            k = real(Q, q)
            Q, q = np.concatenate([P, Q[k]]), np.concatenate([frame, q[k]])
            behind = _gather(Q, q, eye, fm, fh, p, lambda f, m: None, np.zeros((len(Q), 3), np.float32))
        line = frame * (int(laser.max()) + 1) + laser
        hole, places = _sure_holes(V, F, A, L, behind, (P.astype(np.float64), line, fm[frame]), half, scene, p, seen,
                                   lambda f, m: say(0.2 + 0.05 * f, m))
        report["check"]["cut"] = {"places": len(places), "used": bool(hole.any())}
        del L, behind
    F2 = F[~hole[F].any(axis=1)] if hole.any() else F
    fixed = _grow(A, hole, 1)
    lines = _Lines(P, frame, laser, eye, fm, p)
    count: dict = {}

    def build(L: _Cells, use: np.ndarray, allowed: dict | None, wrong: np.ndarray, a: float, b: float):
        count.clear()
        count.update(dict.fromkeys(("thin_mm2", "not_tied_mm2", "not_crossed_mm2", "back_mm2", "close_not_tied", "close_not_crossed_mm2",
                                    "close_through_mm2", "close_near_other_mm2"), 0.0))
        W, N = V, F[:0]
        if "move" in kinds and (allowed is None or allowed["move"].any()):
            W, wrong = _move(V, F, A, L, lines, use, scene, fixed, None if allowed is None else allowed["move"], wrong, p, count,
                             lambda f, m: say(a + 0.5 * (b - a) * f, m))
        moved = np.linalg.norm(W - V, axis=1)
        doubt = (moved > 0) | _grow(A, wrong, 2)
        if "close" in kinds and (allowed is None or len(allowed["close"])):
            W, N = _close(W, F2, doubt, L, lines, use, None if allowed is None else allowed["close"], p, count,
                          lambda f, m: say(a + (b - a) * (0.5 + 0.5 * f), m))
        return W, np.vstack([F2, N]) if len(N) else F2, moved, wrong

    # each half of the time makes the changes, and the other one judges every place by itself
    allowed, check, wrong = {"move": np.zeros(n, bool), "close": np.zeros((0, 3))}, {}, np.zeros(n, bool)
    left = lambda: {k: _round(v, 1) for k, v in {**count, **seen}.items() if v}  # noqa: E731
    for turn, (L, other, h) in enumerate(((one, two, 1), (two, one, 0))):
        a = 0.25 + 0.17 * turn
        Vn, Fn, moved, looks = build(L, np.isin(np.arange(int(fm.max()) + 1), fm[fh == h]), None, np.zeros(n, bool), a, a + 0.15)
        say(a + 0.15, "checking against the other laser lines")
        r, may = _judge(V, scene, moved, Vn, Fn, len(F2), other, p)
        wrong |= looks
        allowed["move"] |= may["move"]
        allowed["close"] = np.concatenate([allowed["close"], may["close"]])
        for k, q in r.items():
            check.setdefault(k, {"used": False})[f"half_{turn + 1}"] = q
            check[k]["used"] |= q["used"]
    report["check"].update(check)
    report.update(holes=places, left=left())
    if not check and not hole.any():
        return same("nothing_to_change")
    if not any(r["used"] for r in check.values()) and not hole.any():
        return same("not_confirmed")
    del one, two, L, other
    Vn, Fn, moved, _ = build(cells(slice(None), 0.59, 0.64), np.ones(int(fm.max()) + 1, bool), allowed, wrong, 0.64, 1.0)
    first = len(F2)
    new, area = face_areas(Vn, Fn[first:]), _vertex_areas(V, F)
    report["left"] = left()
    if not (moved.any() or len(new) or hole.any()):
        return same("nothing_to_change")
    report.update(changed=True, moved_mm2=_round(area[moved > 0.3].sum(), 1), moved_most_mm=_round(moved.max()), closed_mm2=_round(new.sum(), 1),
                  cut_mm2=_round(area[hole].sum(), 1), used=[k for k, x in (("close", len(new)), ("cut", hole.any()), ("move", moved.any())) if x])
    k = len(Vn) - n
    src, moved, gone = np.r_[np.arange(n), np.full(k, -1)], np.r_[moved, np.zeros(k)], np.r_[hole, np.zeros(k, bool)]
    if odd.any():
        Vn = np.vstack([np.where(odd[:, None], given, Vn[:n]), Vn[n:]])
    if gone.any():  # the skins' own vertices go; vertices no face ever used stay where they were
        still = np.zeros(len(Vn), bool)
        still[Fn.reshape(-1)] = True
        keep = ~gone | still
        Vn, Fn, src, moved = Vn[keep], (np.cumsum(keep) - 1)[Fn], src[keep], moved[keep]
    say(1.0, "the laser lines' surface is in place")
    return done(LaserFirstResult(Vn, Fn, src, moved, first, report))
