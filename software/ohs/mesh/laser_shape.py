"""The laser lines shape the surface: "the lasers shape, the cameras place" (``[process] laser_shape``; a second step
of "Refine with lasers", after :func:`ohs.mesh.anchor_to_points`).

Bare metal gives the cameras little to match, so the surface they place there is lumpy (0.1-0.2 mm over 5 to 25 mm).
A laser line is much smoother along itself, but where it lies depends on its frame's pose and its laser's sheet. So each
connected piece of a line gives only its **profile**: its own shift and tilt are unknowns of the fit, and an error of
the pose or the sheet cannot make a lump. Where the surface lies stays the cameras' answer.

1. **Pieces.** Each laser point goes to its closest place on the mesh, with its signed distance along that face's
   normal. A point was seen by its frame's camera (``frame_eye``), so a face that looks away from that camera is not
   its own: on a thin wall a pose error of half the wall puts the front's points closest to the back, and they would
   print the front's shape there. Such a point is taken to the face the camera sees through it, if that is within
   ``reach_mm``, and otherwise left out. A line is cut at gaps, at jumps of its distance and at corners (faces turned
   by more than 45 degrees: a shift of the line moves the two sides of a corner differently); pieces of ``min_mm`` to
   ``max_mm`` are kept. The vertices are those of the closest
   face, not the nearest ones in space: the two sides of a thin wall never mix. A vertex counts as shaped only where
   points lie at it, not when the lines ended before it (down the wall behind a rim).
2. **The shape.** The offsets of the vertices along their normals and each piece's shift and tilt are fitted in turns
   (robustly: a point ``robust_mm`` off counts half), starting from the mesh.
3. **Only where the lines agree.** Where lines leave the mean profile by about ``disagree_mm`` (edges, grooves,
   reflections) the mesh stays.
4. **Only where they show the surface wrong**, checked by halves of the time (:func:`ohs.mesh.time_halves`: alternating
   blocks of 3 s, different moments). The shape is fitted from each half alone. Near each vertex (over ``check_mm``) the
   share of the correction that both halves ask for is measured, ``4 <a b> / <(a + b)^2>``: 1 when they ask for the
   same, 0 when they have nothing in common. Under ``agree_none`` nothing moves, from ``agree_full`` on all of it does.
   Where only one half saw the surface the scan's own share is taken.
5. **The scan as a whole.** The shape from one half must bring the other half's lines nearer: the typical lump of the
   mesh along them (rms over ``judge_mm``, each stretch's own shift and tilt removed) must fall both ways, by
   ``nearer`` on average. Otherwise nothing is changed and the report says why: on a surface that is already good the
   lines' own noise is larger than its lumps. The result is then made from all the lines.
   A profile says nothing about how high its line lies, so where lines of one direction only cross, each piece keeps
   the mean of the mesh's lumps under it, another one than its neighbour's: faint stripes along the lines. So the fit
   is made a second time with pieces of up to ``long_mm``, whose means hold more lumps and sit better against each
   other, and each short piece takes its height and tilt, and only these, from that one.
6. **Smoothing, judged by the lines.** The shaped surface keeps the mesh's own fine noise. It is smoothed
   (:func:`ohs.mesh.smooth`, bilateral, edges kept), but each vertex keeps only the share of its smoothing step that the
   lines around it (``smooth_check_mm``) ask for too: the lines had no part in the smoothing, so a rim, a groove or a
   small bore that the smoothing would round is left as it is. Without a line near, nothing is smoothed.

A vertex no line shaped is not moved at all, and none by more than ``most_mm``. Faces and vertex order stay; each vertex keeps its sigma.

What it cannot see: lumps longer than about ``max_mm`` (a piece's shift and tilt take them up), and an error all lines
of a place share in shape, e.g. a reflection that stands still.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ohs.mesh.anchor import AnchorParams, _smoothstep, _wide_blur, time_halves
from ohs.mesh.smoothing import smooth
from ohs.mesh.topology import as_mesh, compact, edge_table, face_normals, rows, vertex_normals

__all__ = ["LaserShapeParams", "shape_from_lines"]

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class LaserShapeParams:
    min_mm: float = 4.0  # shorter pieces of a line say too little once their shift and tilt are free
    max_mm: float = 25.0  # longer pieces are cut: a pose error bends nothing over this length
    long_mm: float = 100.0  # pieces of the second fit, for how neighbouring lines sit against each other (0 = none)
    gap_mm: float = 1.2  # a line is cut where neighbouring points are farther apart ...
    jump_mm: float = 0.6  # ... or where their distance to the mesh jumps by more
    reach_mm: float = 1.0  # points farther from the mesh are not on this surface
    robust_mm: float = 0.15  # a point this far off the mean profile counts half
    hold: float = 5.0  # slows each round's step: n / (n + this) of it at a vertex with n points (not a pull back)
    rounds: int = 40
    fill_mm: float = 0.8  # a vertex between the lines takes the offsets this near ...
    fill: float = 20.0  # ... for as much as this many points of its own
    most_mm: float = 0.4  # no vertex moves farther than this: a lump is smaller, and a thin wall stays one
    disagree_mm: float = 0.15  # half strength where the lines leave the mean profile by this much on average
    check_mm: float = 12.0  # the reach of the check by halves
    agree_none: float = 0.1  # share of the correction both halves ask for: nothing moves up to this ...
    agree_full: float = 0.5  # ... all of it does from here
    judge_mm: float = 12.0  # the whole scan's check: stretches of this length
    judge_min: int = 20  # ... at least this many of each half's lines
    nearer: float = 0.03  # ... whose typical lump must fall by this share
    smooth: float = 0.5  # strength of the smoothing step (ohs.mesh.smooth); 0 = none
    smooth_check_mm: float = 3.0  # the reach over which the lines judge it


_CHUNK = 500_000  # points at a time
_RINGS = 4  # faces around the shaped part that its smoothing sees
#: the mean weight of a vertex's points, where they start to count as lying at it and where they do in full (0.5 where
#: lines cross its faces evenly)
_AT = (0.25, 0.45)
_CORNER = 0.7  # a line is cut where the faces under it turn by more than this cosine


def _closest(V: np.ndarray, F: np.ndarray, P: np.ndarray, frame: np.ndarray, eye: np.ndarray, reach: float, say: Progress):
    """For each laser point its closest face, its place on it (the weights of the corners), the signed distance along
    the face's normal, and whether it counts: it lies over the surface (not past an edge) within ``reach``, on a face its
    camera (``eye`` per ``frame``, mm) could see. ``(tri, W, off, ok, away, left)``: ``away`` points within reach had a
    closest face that looks away from their camera, ``left`` of them found no other."""
    import open3d as o3d  # noqa: PLC0415 (optional dependency)

    c = 0.5 * (V[F].reshape(-1, 3).min(axis=0) + V[F].reshape(-1, 3).max(axis=0))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    n = len(P)
    tri, W = np.zeros(n, np.int32), np.zeros((n, 3), np.float32)
    off, ok = np.zeros(n, np.float32), np.zeros(n, bool)
    away = left = 0

    def nearest(p: np.ndarray):
        a = scene.compute_closest_points(o3d.core.Tensor(p))
        q, m, uv = a["points"].numpy(), a["primitive_normals"].numpy(), a["primitive_uvs"].numpy()
        return a["primitive_ids"].numpy().astype(np.int64), q, m, np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)

    def over(d: np.ndarray, m: np.ndarray):
        dist, o = np.sqrt(np.einsum("ij,ij->i", d, d)), np.einsum("ij,ij->i", d, m)
        return o, np.isfinite(o) & (((dist < reach) & (np.abs(o) > 0.8 * dist)) | (dist < 0.1))
    for a in range(0, n, _CHUNK):
        say(a / n, "matching the laser lines to the surface")
        s = slice(a, min(n, a + _CHUNK))
        p = (np.asarray(P[s], dtype=np.float64) - c).astype(np.float32)
        fin = np.isfinite(p).all(axis=1)
        p[~fin] = 0.0
        e = (np.asarray(eye[frame[s]], dtype=np.float64) - c).astype(np.float32)
        fin &= np.isfinite(e).all(axis=1)
        t, q, m, w = nearest(p)
        o, good = over(p - q, m)
        good &= fin
        back = np.flatnonzero(good & (np.einsum("ij,ij->i", m, e - q) <= 0.0))
        good[back] = False
        away += len(back)
        if len(back):
            # the face the camera sees through the point, and the place on that side the point belongs to
            pb, eb = p[back], e[back]
            ray = pb - eb
            far = np.sqrt(np.einsum("ij,ij->i", ray, ray))
            ray /= np.maximum(far, 1e-6)[:, None]
            hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([eb, ray], axis=1).astype(np.float32)))
            th, mh = hit["t_hit"].numpy(), hit["primitive_normals"].numpy()
            th = np.where(np.isfinite(th), th, 1e6).astype(np.float32)
            down = np.einsum("ij,ij->i", ray * (far - th)[:, None], mh)
            t1, q1, m1, w1 = nearest((pb - down[:, None] * mh).astype(np.float32))
            o1, good1 = over(pb - q1, m1)
            good1 &= (np.abs(down) < reach) & (np.einsum("ij,ij->i", m1, eb - q1) > 0.0) & (np.einsum("ij,ij->i", mh, m1) > _CORNER)
            left += int((~good1).sum())
            b = back[good1]
            t[b], w[b], o[b], good[b] = t1[good1], w1[good1], o1[good1], True
        tri[s], W[s], off[s], ok[s] = t, w, o, good
    return tri, W, off, ok, away, left


def _pieces_of(P: np.ndarray, line: np.ndarray, off: np.ndarray, nrm: np.ndarray, p: LaserShapeParams):
    """The connected pieces of some whole lines (``line``: 0..k-1): ``(index, piece, along, run, s)`` of the points
    kept, ``along`` -0.5..0.5 over the piece, ``run`` the uncut connected stretch and ``s`` the place on it (mm)."""
    k = int(line.max()) + 1
    cnt = np.maximum(np.bincount(line, minlength=k), 1).astype(np.float64)
    q = P - rows(np.stack([np.bincount(line, P[:, c], minlength=k) for c in range(3)], axis=1) / cnt[:, None], line)
    C = np.empty((k, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            C[:, i, j] = C[:, j, i] = np.bincount(line, q[:, i] * q[:, j], minlength=k)
    t = np.einsum("ij,ij->i", q, rows(np.linalg.eigh(C)[1][:, :, 2], line))  # along the line's own direction
    o = np.lexsort((t, line))
    t, l, x, h, nn = t[o], line[o], rows(P, o), off[o], rows(nrm, o)
    gap = np.sqrt(((x[1:] - x[:-1]) ** 2).sum(axis=1))
    cut = np.r_[True, (l[1:] != l[:-1]) | (gap > p.gap_mm) | (np.abs(h[1:] - h[:-1]) > p.jump_mm)
                | (np.einsum("ij,ij->i", nn[1:], nn[:-1]) < _CORNER)]
    run = np.cumsum(cut) - 1
    st = np.flatnonzero(cut)
    en = np.r_[st[1:], len(t)]
    length = t[en - 1] - t[st]
    m = np.maximum(1, np.ceil(length / p.max_mm)).astype(np.int64)  # pieces of each run
    s = t - t[st][run]
    span = np.maximum(length / m, 1e-9)[run]
    u = np.minimum((s / span).astype(np.int64), m[run] - 1)
    piece = np.r_[0, np.cumsum(m)[:-1]][run] + u
    keep = ((en - st >= 10) & (length >= p.min_mm))[run] & (np.bincount(piece, minlength=int(m.sum()))[piece] >= 8)
    return o[keep], piece[keep], (s / span - u - 0.5)[keep], run[keep], s[keep]


def _pieces(P: np.ndarray, line: np.ndarray, off: np.ndarray, tri: np.ndarray, fn: np.ndarray, p: LaserShapeParams):
    """:func:`_pieces_of` over all lines, about :data:`_CHUNK` points at a time; piece and run numbered through."""
    order = np.argsort(line, kind="stable")
    l = line[order]
    new = np.r_[True, l[1:] != l[:-1]]
    st = np.r_[np.flatnonzero(new), len(l)]
    out: list[tuple] = []
    a = n_piece = n_run = 0
    while a < len(st) - 1:
        b = max(a + 1, int(np.searchsorted(st, st[a] + _CHUNK, side="right")) - 1)
        g = order[st[a]:st[b]]
        i, pc, al, run, s = _pieces_of(np.asarray(P[g], dtype=np.float64), np.cumsum(new[st[a]:st[b]]) - 1, off[g],
                                       rows(fn, tri[g]), p)
        if len(i):
            _, pc = np.unique(pc, return_inverse=True)
            _, run = np.unique(run, return_inverse=True)
            out.append((g[i], pc.reshape(-1).astype(np.int32) + n_piece, al.astype(np.float32),
                        run.reshape(-1).astype(np.int32) + n_run, s.astype(np.float32)))
            n_piece, n_run = int(out[-1][1].max()) + 1, int(out[-1][3].max()) + 1
        a = b
    if not out:
        z = np.zeros(0, np.int32)
        return np.zeros(0, np.int64), z, np.zeros(0, np.float32), z, np.zeros(0, np.float32)
    return tuple(np.concatenate(c) for c in zip(*out))


class _Lines:
    """Pieces of lines over the mesh's vertices: ``y`` the distances, ``A`` (points x vertices) the mesh's offset at
    each point, ``s`` each point's piece and ``a`` its place along it."""

    def __init__(self, corner: np.ndarray, W: np.ndarray, y: np.ndarray, piece: np.ndarray, along: np.ndarray, nv: int):
        from scipy.sparse import csr_matrix  # noqa: PLC0415

        n = len(y)
        self.A = csr_matrix((W.reshape(-1), corner.reshape(-1), np.arange(0, 3 * n + 1, 3, dtype=np.int32)), shape=(n, nv))
        self.At = self.A.T
        self.y, self.nv = y, nv
        self.cut(piece, along)
        self.own = np.zeros(n, np.float32)  # each piece's shift and tilt, at its points
        self.weight = self.At @ np.ones(n, np.float32)  # laser points per vertex
        # ... and those that lie at the vertex: when the points on its faces are all near the other corners (their mean
        # weight here is small), the vertex is past where the lines ended, e.g. down the wall behind a rim
        B = self.A.copy()
        B.data **= 2
        mean = np.divide(B.T @ np.ones(n, np.float32), self.weight, out=np.zeros(nv, np.float32), where=self.weight > 1e-6)
        self.at = self.weight * _smoothstep((mean - _AT[0]) / (_AT[1] - _AT[0])).astype(np.float32)

    def cut(self, piece: np.ndarray, along: np.ndarray) -> None:
        """The pieces with a shift and a tilt of their own."""
        _, s = np.unique(piece, return_inverse=True)
        self.s, self.a = s.reshape(-1).astype(np.int32), along
        self.k = int(self.s.max()) + 1 if len(self.s) else 0

    def unseen(self, x: np.ndarray) -> np.ndarray:
        """Of the offsets ``x`` (N,), what the pieces cannot see: their shifts and tilts of it, meant per vertex."""
        own = self._shift_and_tilt(self.A @ x, np.ones(len(self.y), np.float32))
        return np.divide(self.At @ own, self.weight, out=np.zeros(self.nv, np.float32), where=self.weight > 1e-6)

    def _shift_and_tilt(self, e: np.ndarray, w: np.ndarray) -> np.ndarray:
        s, k = self.s, self.k
        o = np.bincount(s, w * e, minlength=k) / np.maximum(np.bincount(s, w, minlength=k), 1e-9)
        b = np.bincount(s, w * (e - o[s]) * self.a, minlength=k) / np.maximum(np.bincount(s, w * self.a * self.a, minlength=k), 1e-9)
        return (o[s] + b[s] * self.a).astype(np.float32)

    def fit(self, p: LaserShapeParams, tick: Callable[[float], None]) -> np.ndarray:
        """The vertices' offsets (N,) that the profiles ask for; sets ``own``."""
        x = np.zeros(self.nv, np.float32)
        rw = np.ones(len(self.y), np.float32)
        for r in range(p.rounds):
            tick(r / p.rounds)
            e = self.y - self.A @ x
            self.own = self._shift_and_tilt(e, rw)
            f = e - self.own
            rw = 1.0 / (1.0 + (f / np.float32(p.robust_mm)) ** 2)
            den = self.At @ rw
            x += (self.At @ (rw * f)) / (den + np.float32(p.hold))
            x[den < 1.0] *= 0.98
        return x

    def spread(self, x: np.ndarray) -> np.ndarray:
        """Per vertex, the summed distance of its points from the mean profile (clipped at 1.5 mm)."""
        return self.At @ np.minimum(np.abs(self.y - self.own - self.A @ x), np.float32(1.5))

    def wants(self, x: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far the lines ask for ``step`` (N,) on top of the offsets ``x``: per vertex the sums of (what is left of
        a profile x the step's profile) and of (the step's profile squared)."""
        one = np.ones(len(self.y), np.float32)
        r = np.clip(self.y - self.own - self.A @ x, -0.5, 0.5)
        q = self.A @ step
        r, q = r - self._shift_and_tilt(r, one), q - self._shift_and_tilt(q, one)
        return self.At @ (r * q), self.At @ (q * q)


def _walk(v0: np.ndarray, v1: np.ndarray, n: int, h: float) -> Callable[[np.ndarray, float], np.ndarray]:
    """``blur(x, mm)``: heat diffusion along the surface (a lazy random walk on the mesh's edges)."""
    from scipy.sparse import coo_matrix, diags, identity  # noqa: PLC0415

    A = coo_matrix((np.ones(2 * len(v0), np.float32), (np.r_[v0, v1], np.r_[v1, v0])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    S = (0.2 * identity(n, format="csr", dtype=np.float32) + 0.8 * (diags((1.0 / deg).astype(np.float32)) @ A)).tocsr()

    def blur(x: np.ndarray, mm: float) -> np.ndarray:
        x = x.astype(np.float32)
        for _ in range(max(1, int(round(2.0 * mm * mm / (0.8 * h * h))))):
            x = S @ x
        return x

    return blur


def _long_pieces(run: np.ndarray, s: np.ndarray, long_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """The runs cut into equal pieces of up to ``long_mm`` (``run`` 0..k-1, ``s`` the place on it, mm): each point's
    piece and its place along it, -0.5..0.5."""
    length = np.zeros(int(run.max()) + 1, np.float32)
    np.maximum.at(length, run, s)
    m = np.maximum(1, np.ceil(length / long_mm)).astype(np.int64)
    span = np.maximum(length / m, 1e-6)[run]
    u = np.minimum((s / span).astype(np.int64), m[run] - 1)
    return np.r_[0, np.cumsum(m)[:-1]][run] + u, (s / span - u - 0.5).astype(np.float32)


class _Stretches:
    """The runs of lines cut into stretches of ``L`` mm: the mesh's lumps along them."""

    def __init__(self, run: np.ndarray, s: np.ndarray, L: float):
        w = (s / L).astype(np.int64)
        _, k = np.unique(run.astype(np.int64) * (int(w.max()) + 1 if len(w) else 1) + w, return_inverse=True)
        self.k = k.reshape(-1)
        self.n = int(self.k.max()) + 1 if len(self.k) else 0
        self.a = (s - (w + 0.5) * L) / L
        self.count = np.bincount(self.k, minlength=self.n).astype(np.float64)
        lo, hi = np.full(self.n, 9.0), np.full(self.n, -9.0)
        np.minimum.at(lo, self.k, self.a)
        np.maximum.at(hi, self.k, self.a)
        self.whole = (hi - lo >= 0.9) & (self.count >= 8)  # (the runs have no gap over ``gap_mm``)

    def mean(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.k, x, minlength=self.n) / np.maximum(self.count, 1.0)

    def rms(self, e: np.ndarray) -> np.ndarray:
        """Per stretch the rms of ``e`` with the stretch's own shift and tilt removed (robustly; mm)."""
        k, n, a = self.k, self.n, self.a
        rw, f = np.ones(len(e)), np.zeros(len(e))
        for _ in range(4):
            sw = np.maximum(np.bincount(k, rw, minlength=n), 1e-9)
            da = a - (np.bincount(k, rw * a, minlength=n) / sw)[k]
            de = e - (np.bincount(k, rw * e, minlength=n) / sw)[k]
            b = np.bincount(k, rw * da * de, minlength=n) / np.maximum(np.bincount(k, rw * da * da, minlength=n), 1e-9)
            f = de - b[k] * da
            rw = 1.0 / (1.0 + (f / 0.3) ** 2)
        return np.sqrt(self.mean(np.minimum(np.abs(f), 2.0) ** 2))


def _smoothing_step(V: np.ndarray, F: np.ndarray, part: np.ndarray, strength: float, progress: Progress) -> np.ndarray:
    """How far smoothing would move each vertex of ``part``: worked out on their faces and :data:`_RINGS` more around
    them, not the whole mesh (a scan's table and floor are most of it). 0 elsewhere."""
    step = np.zeros_like(V)
    take = part.copy()
    for _ in range(_RINGS):
        take[F[take[F].any(axis=1)]] = True
    V1, F1, idx = compact(V, F[take[F].all(axis=1)])
    if len(F1):
        X, _ = smooth(V1, F1, "bilateral", strength, progress=progress)
        step[idx] = X - V1
        step[~part] = 0.0
    return step


def _round(x: float | None, d: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def shape_from_lines(V: np.ndarray, F: np.ndarray, P: np.ndarray, frame: np.ndarray, laser: np.ndarray,
                     frame_time: np.ndarray, frame_source: np.ndarray | None = None,
                     params: LaserShapeParams | None = None, *, frame_eye: np.ndarray | None = None,
                     progress: Progress | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Give the mesh ``(V, F)`` the fine shape of the laser lines (module docstring), all in mm in one frame.

    ``P`` (M,3) are the laser points per frame, ``frame`` and ``laser`` (M,) the laser frame and the laser each came from
    (together: its line), ``frame_time`` (s) and ``frame_source`` (recording) per frame number, as
    ``laser_lines.npz`` holds them (:func:`ohs.track.fusion.load_laser_lines`), and ``frame_eye`` (F,3) where the camera
    was (mm, the mesh's frame): without it nothing is done, and points of a frame with a NaN there do not count.

    Returns ``(V2, moved, report)``: the vertices (same order), how far each moved (mm) and what happened: ``changed``;
    ``reason`` when nothing was (``"no_eyes"``: no ``frame_eye``, ``"no_lines"``: no piece of a line long enough on the surface, ``"no_times"``,
    ``"few_lines"``: too few in one half of the time to check, ``"not_nearer"``: one half's shape did not bring the other
    half's lines nearer, ``"no_place"``: nowhere did both ask for the same); ``points``, ``pieces``; ``far_side_share`` (of the points within
    reach, those whose closest face looks away from their camera) and ``left_out_share`` (those of them that found no
    face the camera sees); ``check`` (per half
    whose shape was tried: the other half's ``stretches``, their typical lump ``before_mm`` and ``after_mm``) and
    ``nearer`` (the mean fall, a share); ``agree`` (the share of the correction both halves ask for, whole scan);
    ``shaped_share`` (of the vertices); ``moved_share`` (by 0.01 mm or more) and ``moved`` (``median``, ``p95``, ``max``
    of those, mm); ``lump_before_mm`` / ``lump_after_mm`` (the typical lump along the very lines the shape was made
    from, so it flatters; ``nearer`` is the fall on lines it was not made from); ``ms``.
    """
    p = params or LaserShapeParams()
    t0 = time.perf_counter()
    top = 0.0

    def say(f: float, m: str) -> None:
        nonlocal top
        top = max(top, f)  # never back
        if progress is not None:
            progress(top, m)

    V, F = as_mesh(V, F)
    nv = len(V)
    given = V
    if not np.isfinite(V).all():  # such a vertex is kept as it is, with its faces out of the way
        whole = np.isfinite(V).all(axis=1)
        V, F = np.where(whole[:, None], V, 0.0), F[whole[F].all(axis=1)]
    P = np.asarray(P).reshape(-1, 3)
    frame = np.asarray(frame).reshape(-1).astype(np.int64)
    laser = np.asarray(laser).reshape(-1).astype(np.int64)
    if len(frame) != len(P) or len(laser) != len(P):
        raise ValueError(f"{len(frame)} frame and {len(laser)} laser numbers for {len(P)} laser points")
    if frame_eye is not None and (np.ndim(frame_eye) != 2 or np.shape(frame_eye)[1] != 3 or
                                  (len(frame) and len(frame_eye) <= int(frame.max()))):
        raise ValueError(f"camera places of shape {np.shape(frame_eye)} for laser frame {int(frame.max())}")
    report: dict = {"changed": False, "reason": None, "points": 0, "pieces": 0, "far_side_share": None,
                    "left_out_share": None, "check": None, "nearer": None, "agree": None,
                    "shaped_share": 0.0, "moved_share": 0.0, "moved": {"median": None, "p95": None, "max": None},
                    "lump_before_mm": None, "lump_after_mm": None, "ms": 0.0}

    def left(reason: str) -> tuple[np.ndarray, np.ndarray, dict]:
        report.update(reason=reason, ms=round(1e3 * (time.perf_counter() - t0), 1))
        return given.copy(), np.zeros(nv), report

    if frame_eye is None:
        return left("no_eyes")
    if nv == 0 or len(F) == 0 or len(P) == 0:
        return left("no_lines")
    half = time_halves(frame_time, frame_source)
    if len(half) <= int(frame.max()):
        raise ValueError(f"{len(half)} frame times for laser frame {int(frame.max())}")

    # 1. the pieces of the lines on the surface
    tri, W, off, ok, away, lost = _closest(V, F, P, frame, np.asarray(frame_eye), p.reach_mm, lambda f, m: say(0.15 * f, m))
    on = np.flatnonzero(ok)
    if len(on) + lost:
        report.update(far_side_share=_round(away / (len(on) + lost)), left_out_share=_round(lost / (len(on) + lost)))
    if not len(on):
        return left("no_lines")
    say(0.15, "finding the pieces of the laser lines")
    i, piece, along, run, s = _pieces(P[on], frame[on] * (int(laser.max()) + 1) + laser[on], off[on], tri[on],
                                      face_normals(V, F)[0].astype(np.float32), p)
    i = on[i]
    if not len(i):
        return left("no_lines")
    report.update(points=int(len(i)), pieces=int(piece.max()) + 1)
    corner, W, y, hv = rows(F, tri[i]).astype(np.int32), W[i], off[i], half[frame[i]]
    del tri, off, ok, on, i
    if not (hv >= 0).any():
        return left("no_times" if not np.isfinite(np.asarray(frame_time, dtype=np.float64)).any() else "few_lines")

    # 2. the shape from each half of the time
    N = vertex_normals(V, F)
    et = edge_table(F, nv)
    v0, v1 = et.v0.astype(np.int32), et.v1.astype(np.int32)
    del et
    h = max(float(np.median(np.linalg.norm(rows(V, v0) - rows(V, v1), axis=1))), 1e-3)
    blur = _walk(v0, v1, nv, h)

    def fit(k, a: float, b: float, long_mm: float = 0.0) -> tuple[_Lines, np.ndarray, np.ndarray, np.ndarray]:
        """The lines, their offsets, the same with the vertices few points lie at taking their neighbours' into account,
        and how well the lines cover each vertex."""
        L = _Lines(corner[k], W[k], y[k], piece[k], along[k], nv)
        far, b1 = None, a
        if long_mm > p.max_mm:
            b1 = 0.5 * (a + b)
            L.cut(*_long_pieces(run[k], s[k], long_mm))
            far = L.fit(p, lambda f: say(a + (b1 - a) * f, "taking the surface's shape from the laser lines"))
            L.cut(piece[k], along[k])
        x = L.fit(p, lambda f: say(b1 + (b - b1) * f, "taking the surface's shape from the laser lines"))
        if far is not None:
            x = x + L.unseen(far - x)
        cover = blur(np.minimum(L.at, 1.0), 1.0)
        near = blur(x * L.at, p.fill_mm) / np.maximum(blur(L.at, p.fill_mm), 1e-6)
        even = (x * L.at + near * p.fill) / (L.at + np.float32(p.fill))
        return L, x, even, cover

    x_half, cover_half = {}, {}
    for name, side, a in (("a", 1, 0.2), ("b", 0, 0.35)):
        k = np.flatnonzero(hv == side)
        if not len(k):
            return left("few_lines")
        _, _, x_half[name], cover_half[name] = fit(k, a, a + 0.15)

    # 3. the whole scan: does one half's shape bring the other half's lines nearer?
    say(0.5, "checking the laser lines against each other")
    check, falls = {}, []
    for name, other in (("a", 0), ("b", 1)):
        k = np.flatnonzero(hv == other)
        at = lambda u: np.einsum("ij,ij->i", u[corner[k]], W[k])  # noqa: E731, B023
        st = _Stretches(run[k], s[k], p.judge_mm)
        good = st.whole & (st.mean(at(cover_half[name])) > 0.4)
        r0, r1 = st.rms(y[k])[good], st.rms(y[k] - at(x_half[name]))[good]
        n = int(good.sum())
        m0, m1 = (float(np.median(r0)), float(np.median(r1))) if n else (float("nan"), float("nan"))
        check[name] = {"stretches": n, "before_mm": _round(m0), "after_mm": _round(m1)}
        falls.append((m0 - m1) / max(m0, 1e-9) if n else 0.0)
    report["check"] = check
    if min(c["stretches"] for c in check.values()) < p.judge_min:
        return left("few_lines")
    report["nearer"] = _round(float(np.mean(falls)))
    if min(falls) < p.nearer / 3.0 or float(np.mean(falls)) < p.nearer:
        return left("not_nearer")

    # 4. the shape from all lines, and where it counts
    L, x, even, cover = fit(slice(None), 0.52, 0.72, p.long_mm)
    say(0.72, "checking the laser lines against each other")
    seen = (L.weight > 1.0).astype(np.float32)
    apart = np.divide(L.spread(x), L.weight, out=np.zeros(nv, np.float32), where=seen > 0)
    apart = blur(apart * seen, 1.5) / np.maximum(blur(seen, 1.5), 1e-6)
    covered = _smoothstep((cover - 0.05) / 0.45)
    gate = covered / (1.0 + (apart / p.disagree_mm) ** 4)
    both = np.where(np.minimum(cover_half["a"], cover_half["b"]) > 0.3, gate, 0.0)
    same = 4.0 * x_half["a"] * x_half["b"] * both
    all_ = (x_half["a"] + x_half["b"]) ** 2 * both
    if not all_.sum() > 0:
        return left("no_place")
    agree = float(np.clip(same.sum() / all_.sum(), 0.0, 1.0))
    report["agree"] = _round(agree)
    wide = _wide_blur(V, N, v0, v1, nv, AnchorParams(check_mm=p.check_mm), h, 0.8,
                      lambda f, m: say(0.72 + 0.06 * f, m))
    few = 0.1 * float(all_.sum() / both.sum()) * wide(np.ones(nv))  # little seen by both: the scan's own share
    share = (wide(same) + few * agree) / np.maximum(wide(all_) + few, 1e-12)
    gate = gate * _smoothstep((share - p.agree_none) / (p.agree_full - p.agree_none))
    x = (np.clip(even, -p.most_mm, p.most_mm) * gate).astype(np.float32)
    del x_half, cover_half, both, same, all_, few, share, even, seen, apart, wide
    corner = W = piece = along = hv = v0 = v1 = None  # not needed any more: room for the smoothing
    V2 = V + x[:, None] * N

    # 5. the smoothing step, as far as the lines ask for it
    if p.smooth > 0:
        step = _smoothing_step(V2, F, covered > 0, p.smooth, lambda f, m: say(0.8 + 0.12 * f, "smoothing what the lines shaped"))
        want, size = L.wants(x, np.einsum("ij,ij->i", step, N).astype(np.float32))
        want, size = blur(want, p.smooth_check_mm), blur(size, p.smooth_check_mm)
        share = np.divide(want, size, out=np.zeros(nv, np.float32), where=size > 1e-12)
        V2 += step * (covered * _smoothstep(share / 0.5))[:, None]
    say(0.95, "moving the surface")
    d = V2 - V
    moved = np.sqrt(np.einsum("ij,ij->i", d, d))
    d *= np.minimum(1.0, p.most_mm / np.maximum(moved, 1e-12))[:, None]
    V2, moved = given + d, np.minimum(moved, p.most_mm)
    far = moved >= 0.01
    if not far.any():
        return left("no_place")
    st = _Stretches(run, s, p.judge_mm)
    good = st.whole
    before, after = st.rms(y), st.rms(y - L.A @ np.einsum("ij,ij->i", d, N).astype(np.float32))
    report.update(
        changed=True, shaped_share=_round(float(np.mean(gate > 0.5))), moved_share=_round(float(far.mean())),
        moved={"median": _round(np.median(moved[far])), "p95": _round(np.percentile(moved[far], 95)), "max": _round(moved.max())},
        lump_before_mm=_round(np.median(before[good])) if good.any() else None,
        lump_after_mm=_round(np.median(after[good])) if good.any() else None,
        ms=round(1e3 * (time.perf_counter() - t0), 1))
    return V2, moved, report
