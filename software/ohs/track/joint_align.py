"""One solve for a scan's camera path: tracking, the depth's places and the laser lines fit it together.

"Straighten" (:mod:`ohs.track.posegraph`) corrects the tracked path from depth alone. Comparing short stretches of frames
there (:func:`ohs.track.posegraph.stretch_params`) gives a path that is better nearly everywhere on bare metal, and worse
at a few moments where the depth had nothing to hold on to. Here the laser points take part in the fit, so that those
moments are held too, and laser points the fit never saw judge the result. Make mesh runs it in its Straighten stage
(:func:`straighten_with_lasers`) when ``[process] straighten_lasers`` is on.

The unknowns (:func:`_nodes`)
-----------------------------
A small motion of the world at nodes along the scan (every :attr:`JointParams.node_s`, at the frames of the depth's
places and on both sides of a loss); the frames between follow by :func:`ohs.track.posegraph.interpolate_poses`. The
first node stays. The solve starts from the path given (the stretch way's when there is one, else today's); the start
is only where the laser points look for their partners first, no term holds the path to it.

The terms (:func:`joint_align`)
-------------------------------
1. **Tracking**: the tracked motion from node to node, the pose graph's random walk at half its size
   (``drift_mm_per_frame``, ``drift_deg_per_frame``; a lost frame counts five times; scaled by ``drift_scale``).
2. **The depth's places** (:func:`depth_places`): the loops the pose graph kept, with their own information, held by a
   Geman-McClure weight at ``place_prune_mm``: a place that disagrees with the rest lets go.
3. **Laser points against laser points of other moments.** Every point gets the normal of its surroundings. A sample of
   each node's points looks for the nearest point in every stretch of ``stretch_s`` more than ``apart_s`` away, again at
   each round with a shorter reach. A match needs the same side of the surface, normals that agree and little distance
   sideways; its miss is taken along the mean of the two normals, so that a curved surface adds none. Both sides move.
   One node against one stretch is *one* measurement of ``laser_sigma_mm`` however many points it has (one within a
   sheet and one between two sheets).
   **Only measured directions move**: each such measurement keeps the directions its normals fix (above ``weak_rel`` of
   the strongest, about the middle of its points, turns scaled to mm at 250 mm); a slide along a plate or a turn about a
   bar is left to the other two terms.
   **A sheet of light a little off** must not bend the path: each sheet's plane has an unknown small shift and tilt
   (``sheets="offset"``), whose effect is along each point's line of sight. On a made-up scan with one sheet 0.3 deg /
   0.5 mm off, the true path then stays within 0.06 mm; with pairs within one sheet only (``"same"``) or all pairs and
   no unknown (``"all"``) it bends by 0.5 mm, since one sheet's own error changes with the height and the tilt it is
   seen at. The planes found are in the report and are not given back as a calibration: a wrong angle between the cameras,
   or a line whose middle is pulled where metal leans, looks the same as sheets that are off.

The check (:func:`choose_joint`)
--------------------------------
The scan is cut into pieces of ``fold_s``; the solve sees the laser points of every other piece, and
:class:`~ohs.track.path_choice.LaserJudge` compares today's path with the joint one on the points of the pieces left
out alone (samples and surfaces both); then the other way round. The rule of :mod:`ohs.track.path_choice` is asked once
for both (:func:`judge_unseen`; without the ends of the scan and of its tracked runs, where a fold has nothing beyond):
the gain must hold in each of the two, and no block of time may be worse, all its unseen
points together. Only then is the path fitted to all the points; that path is judged once more on everything, and the
depth pictures must not speak against it. Any doubt keeps today's path exactly.

Same input, same output. Units: mm, s; poses ``T_wc``.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ohs.geometry import invert_se3
from ohs.track import path_choice as pc
from ohs.track import posegraph as pg
from ohs.track.posegraph import TrajectoryRow

__all__ = ["JointParams", "Place", "depth_places", "starting_point", "joint_align", "choose_joint",
           "depth_say", "judge", "judge_unseen", "fold_of", "usable_lines", "measuring_eyes", "straighten_with_lasers", "NOT_TAKEN", "TOO_FEW", "COULD_NOT_TRY"]

log = logging.getLogger(__name__)

_KD_WORKERS = 4

#: said after Straighten's sentence when the joint path was compared with today's and not taken
NOT_TAKEN = "Fitting the camera path to the laser lines as well was not clearly better everywhere, so it was not used."
#: ... when there was too little to compare
TOO_FEW = "Too few laser lines from different passes meet to fit the camera path to them as well."
#: ... and when it could not be worked out
COULD_NOT_TRY = "Fitting the camera path to the laser lines as well could not finish, so it was not used."


@dataclass(frozen=True)
class JointParams:
    """Settings of :func:`joint_align` (module docstring; mm, s, degrees)."""

    node_s: float = 0.5
    max_nodes: int = 900
    # the laser points
    max_points: int = 400_000  # after thinning to one a frame, sheet and thin_mm
    thin_mm: float = 1.0
    samples: int = 120  # of a node, at each round
    stretch_s: float = 5.0  # a node is compared with stretches of this length (longer on long scans: max_stretches)
    max_stretches: int = 40
    apart_s: float = 3.0
    reach_mm: tuple[float, ...] = (8.0, 5.0, 3.0, 2.0, 2.0)  # the farthest partner, round by round
    side_mm: float = 2.0  # sideways distance of a match
    normal_cos: float = 0.85
    robust_mm: float = 0.4  # the smallest reach of the Tukey weight
    robust_k: float = 2.0  # ... else this many robust sigmas
    laser_sigma_mm: float = 0.3  # one node against one stretch
    full_matches: float = 20.0  # with fewer matches than this it counts for less, in proportion
    weak_rel: float = 0.01
    sheets: str = "offset"
    sheet_mm: float = 0.5  # a sheet's plane: how far off it may be ...
    sheet_deg: float = 0.3  # ... and how tilted (one sigma)
    common_mm: float = 3.0  # z0..z2: one sigma of the common error at 250 mm
    # tracking and places
    drift_mm_per_frame: float = 0.1
    drift_deg_per_frame: float = 0.025
    place_weight: float = 1.0
    place_prune_mm: float = 0.5
    place_sigma_mm: float = 0.15
    lever_mm: float = 250.0
    inner: int = 2  # solves a round
    max_matches: int = 300_000  # of a round: more (a scan that stays over one spot) only cost time
    min_matches: int = 1000  # fewer laser matches than this in the last round: the path is not touched
    fold_s: float = 2.0

    def __post_init__(self) -> None:
        if self.sheets not in ("offset", "same", "all", "z0", "z1", "z2"):  # z0..z2: one error common to all sheets, growing as that power of Z
            raise ValueError(f"sheets must be offset, same, all, z0, z1 or z2, got {self.sheets!r}")


@dataclass(frozen=True)
class Place:
    """A place where the scan comes back, measured by depth: frames ``a`` and ``b``, ``T_ba`` (points of ``a``'s frame
    into ``b``'s) and its information (6x6, rotation first, in ``a``'s frame)."""

    a: int
    b: int
    T_ba: np.ndarray
    info: np.ndarray


def depth_places(report: Mapping[str, Any], loops: Sequence[tuple] | None) -> list[Place]:
    """The places a run of :func:`ohs.track.posegraph._straighten_loops` kept (``report`` and its ``ctx["loops"]``); none
    when the depth pictures refuted its path or the graph could not agree."""
    if report.get("reason") not in ("straightened", "already_straight") or not loops:
        return []
    kf = report["keyframe_frames"]
    kept = [bool(c.get("kept")) for c in report["candidates"] if c["accepted"]]
    if len(kept) != len(loops):
        raise ValueError("the report and the loops are not of one run")
    return [Place(int(kf[a]), int(kf[b]), np.asarray(T, float), np.asarray(I, float))
            for (a, b, T, I), k in zip(loops, kept) if k]


def starting_point(*runs: tuple[Mapping[int, np.ndarray], Mapping[str, Any], Sequence[tuple] | None],
                   ) -> tuple[Mapping[int, np.ndarray], list[Place], float]:
    """``(start, places, drift_scale)`` from today's run and the second way's, each ``(poses, report, loops)``: the path
    and the drift of the last run that kept places (its path may be the tracked one, when the passes already line up),
    today's when none did; the places of all, each pair of frames once."""
    start, scale = runs[0][0], 1.0
    places: dict[tuple[int, int], Place] = {}  # one per pair of frames: the last run's (more depth on each side)
    for poses, report, loops in runs:
        got = depth_places(report, loops)
        if got:
            places.update({(q.a, q.b): q for q in got})
            start, scale = poses, max(1.0, float(report.get("drift_scale") or 1.0))
    return start, list(places.values()), scale


# --------------------------------------------------------------------------- small motions, many at a time
def _exp(w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    return Rotation.from_rotvec(w).as_matrix()


def _log(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    return Rotation.from_matrix(R).as_rotvec()


def _inv(T: np.ndarray) -> np.ndarray:
    out = np.zeros_like(T)
    R = np.swapaxes(T[:, :3, :3], 1, 2)
    out[:, :3, :3] = R
    out[:, :3, 3] = -np.einsum("nij,nj->ni", R, T[:, :3, 3])
    out[:, 3, 3] = 1.0
    return out


def _between(times: np.ndarray, T: np.ndarray, node_t: np.ndarray, C: np.ndarray) -> np.ndarray:
    """:func:`ohs.track.posegraph.interpolate_poses` for the nodes' motions ``C``, all frames at once."""
    j = np.searchsorted(node_t, times, side="right")
    a, b = np.clip(j - 1, 0, len(node_t) - 1), np.clip(j, 0, len(node_t) - 1)
    span = node_t[b] - node_t[a]
    u = np.where(span > 0, np.clip((times - node_t[a]) / np.where(span > 0, span, 1.0), 0.0, 1.0), 0.0)
    A, B = C[a] @ T, C[b] @ T
    out = A.copy()
    out[:, :3, :3] = A[:, :3, :3] @ _exp(u[:, None] * _log(np.swapaxes(A[:, :3, :3], 1, 2) @ B[:, :3, :3]))
    out[:, :3, 3] = (1 - u)[:, None] * A[:, :3, 3] + u[:, None] * B[:, :3, 3]
    return out


def _move(D: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", D[:, :3, :3], X) + D[:, :3, 3]


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    out[:, 1, 0], out[:, 2, 0], out[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return out


# --------------------------------------------------------------------------- the nodes
def _nodes(rows: Sequence[TrajectoryRow], good: np.ndarray, at: Sequence[int], p: JointParams) -> np.ndarray:
    """Positions in ``good`` (positions of the tracked rows) of the nodes: ends, ``at`` (positions in ``good``), both sides
    of a loss, and between them one every ``node_s``."""
    t = np.array([float(rows[k][1]) for k in good])
    loss = np.flatnonzero(np.diff(good) > 1)
    must = np.unique(np.concatenate([[0, len(good) - 1], np.asarray(at, dtype=np.int64), loss, loss + 1]).astype(np.int64))
    step = max(float(p.node_s), (t[-1] - t[0]) / max(p.max_nodes - len(must), 1))
    out = [must]
    for a, b in zip(must[:-1], must[1:]):
        n = int(math.ceil((t[b] - t[a]) / step - 1e-6))
        if n > 1 and b - a > 1:
            out.append(np.clip(np.searchsorted(t, np.linspace(t[a], t[b], n + 1)[1:-1]), a + 1, b - 1))
    return np.unique(np.concatenate(out))


# --------------------------------------------------------------------------- the laser points
class _Lasers:
    """The laser points the solve uses, thinned, with the surroundings' normals, and their matches."""

    def __init__(self, X: np.ndarray, frame: np.ndarray, t: np.ndarray, sheet: np.ndarray, ray: np.ndarray,
                 p: JointParams) -> None:
        self.X, self.frame, self.t, self.sheet, self.ray, self.p = X, frame, t, sheet, ray, p
        t0, dur = float(t.min()), float(np.ptp(t))
        self.stretch = ((t - t0) // max(p.stretch_s, dur / p.max_stretches)).astype(np.int64)

    def normals(self, W: np.ndarray, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(normal towards the camera, usable)`` of every point: the plane of its nearest points, those of its own
        few seconds first (space and time in one distance), else of any moment."""
        from scipy.spatial import cKDTree  # noqa: PLC0415

        N = np.zeros_like(W)
        good = np.zeros(len(W), dtype=bool)
        for mm_per_s in (4.0, 0.2):
            ask = np.flatnonzero(~good)
            if not len(ask):
                break
            Y = np.column_stack([W, self.t * mm_per_s])
            tree = cKDTree(Y, balanced_tree=False, compact_nodes=False)
            for s in range(0, len(ask), 100_000):
                k = ask[s:s + 100_000]
                d, j = tree.query(Y[k], k=32, distance_upper_bound=6.0, workers=_KD_WORKERS)
                has = np.isfinite(d)
                n = has.sum(axis=1)
                w = has.astype(np.float64)
                Q = W[np.where(has, j, 0)]
                mid = np.einsum("nk,nki->ni", w, Q) / np.maximum(n, 1)[:, None]
                A = (Q - mid[:, None]) * w[..., None]
                lam, V = np.linalg.eigh(np.einsum("nki,nkj->nij", A, A) / np.maximum(n, 1)[:, None, None])
                off = np.linalg.norm(W[k] - mid, axis=1)
                ok = ((n >= 12) & (lam[:, 0] < 0.2 ** 2) & (lam[:, 1] > 0.6 ** 2) & (lam[:, 0] < 0.05 * lam[:, 1]) & (off < 3.0))
                nrm = V[:, :, 0]
                nrm = nrm * np.where(np.einsum("ni,ni->n", nrm, eye[k] - W[k]) < 0, -1.0, 1.0)[:, None]
                N[k[ok]] = nrm[ok]
                good[k[ok]] = True
        return N, good

    def match(self, W: np.ndarray, N: np.ndarray, good: np.ndarray, ask: np.ndarray, reach: float,
              check: Callable[[], None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(i, j, n)``: samples ``i`` (of ``ask``), their nearest points ``j`` in each stretch, the mean normals."""
        from scipy.spatial import cKDTree  # noqa: PLC0415

        p = self.p
        I, J, M = [], [], []
        by_sheet = np.unique(self.sheet) if p.sheets != "all" else [None]
        for c in np.unique(self.stretch):
            check()
            for s in by_sheet:
                k = np.flatnonzero((self.stretch == c) & good & (True if s is None else self.sheet == s))
                q = ask[self.sheet[ask] == s] if p.sheets == "same" else ask
                if len(k) < 30 or not len(q):
                    continue
                tree = cKDTree(W[k], balanced_tree=False, compact_nodes=False)
                d, j = tree.query(W[q], k=1, distance_upper_bound=math.hypot(reach, p.side_mm), workers=_KD_WORKERS)
                f = np.isfinite(d)
                i, j = q[f], k[j[f]]
                n = N[i] + N[j]
                ln = np.linalg.norm(n, axis=1)
                n = n / np.maximum(ln, 1e-9)[:, None]
                v = W[i] - W[j]
                r = np.einsum("ni,ni->n", v, n)
                ok = ((np.einsum("ni,ni->n", N[i], N[j]) > p.normal_cos) & (np.abs(self.t[i] - self.t[j]) > p.apart_s)
                      & (np.abs(r) < reach) & (np.linalg.norm(v - r[:, None] * n, axis=1) < p.side_mm))
                I.append(i[ok]); J.append(j[ok]); M.append(n[ok])
        if not I:
            z = np.zeros(0, dtype=np.int64)
            return z, z, np.zeros((0, 3))
        return np.concatenate(I), np.concatenate(J), np.concatenate(M)


def _tukey(r: np.ndarray, floor: float, sigmas: float) -> np.ndarray:
    k = max(floor, sigmas * 1.4826 * float(np.median(np.abs(r)))) if len(r) else floor
    return np.where(np.abs(r) < k, (1.0 - (r / k) ** 2) ** 2, 0.0)


def _sums(key: np.ndarray, n: int, A: np.ndarray) -> np.ndarray:
    """Sum of the rows ``A`` (m, ...) by ``key``: (n, ...)."""
    F = A.reshape(len(A), -1)
    return np.stack([np.bincount(key, F[:, q], n) for q in range(F.shape[1])], axis=1).reshape((n,) + A.shape[1:])


def _measured(Jc: np.ndarray, w: np.ndarray, grp: np.ndarray, n_grp: int, weak: float) -> np.ndarray:
    """For every group the projection (6x6) onto the directions its rows ``Jc`` measure."""
    S = np.maximum(np.bincount(grp, w, n_grp), 1e-12)
    H = _sums(grp, n_grp, w[:, None, None] * Jc[:, :, None] * Jc[:, None, :]) / S[:, None, None]
    lam, U = np.linalg.eigh(H)
    keep = lam > weak * np.maximum(lam[:, -1:], 1e-12)
    return np.einsum("gik,gk,gjk->gij", U, keep.astype(np.float64), U)


# --------------------------------------------------------------------------- the solve
def _usual_s(points: int, nodes: int) -> tuple[float, float, float, float]:
    """The usual seconds of a solve's parts, for its progress: before the rounds, the normals, a round's matching, a step.
    Only their proportions matter (182 nodes: 1, 2.5, 0.3, 0.1 s; 899 nodes: 1, 2.8, 1.5, 1.9 s; 400,000 points)."""
    k, n = points / 400_000, nodes / 900
    return 0.1 + k, 0.1 + 2.5 * k, 0.05 + 1.5 * n, 0.03 + 1.8 * n * n


def _sheet_planes(P: np.ndarray, sheet: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each sheet of light's plane in the camera's frame, from its own points: ``(normal, 2 directions in it)``."""
    out = {}
    for s in np.unique(sheet):
        X = P[sheet == s].astype(np.float64)
        X = X[:: max(1, len(X) // 50_000)]
        A = X - X.mean(axis=0)
        V = np.linalg.eigh(A.T @ A)[1]
        out[int(s)] = (V[:, 0], V[:, 1:].T)
    return out


def joint_align(points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow],
                start: Mapping[int, np.ndarray], places: Sequence[Place], *, laser: np.ndarray | None = None,
                drift_scale: float = 1.0, params: JointParams | None = None, use: np.ndarray | None = None,
                check: Callable[[], None] | None = None, eyes: Mapping[int, np.ndarray] | None = None,
                progress: Callable[[float], None] | None = None) -> tuple[dict[int, np.ndarray], dict]:
    """The joint solve (module docstring): ``(poses, report)``, ``T_wc`` of every tracked frame.

    ``points`` (N,3): laser points in the world as the tracked path ``rows`` placed them, ``frame``, ``times``, ``laser``
    as :class:`~ohs.track.path_choice.LaserJudge` takes them; ``use``: the points the solve may see (None: all);
    ``start``: the path to start from; ``places``: :func:`depth_places` of today's and the second way's run;
    ``drift_scale``: how much more than the usual the tracking drifted (the pose graph's report); ``eyes``: for each value of
    ``laser`` where the camera that measured it sits, in the points' own frame (None: at its origin). With too few matches
    ``start`` comes back as it is (``report["reason"]`` ``few_points``). ``progress``: the share done, 0 to 1."""
    p = params or JointParams()
    check = check or (lambda: None)
    say = progress or (lambda f: None)
    clock = time.perf_counter()
    rep: dict[str, Any] = {"reason": "", "changed": False, "rounds": [], "params": asdict(p)}

    def unchanged(why: str) -> tuple[dict[int, np.ndarray], dict]:
        rep.update(reason=why, seconds=round(time.perf_counter() - clock, 2))
        return {int(i): np.asarray(T) for i, T in start.items()}, rep

    if not pc.usable_path(start, rows):
        return unchanged("failed")
    good = np.array([k for k, r in enumerate(rows) if r[2]], dtype=np.int64)
    if len(good) < 3:
        return unchanged("few_points")
    idx = [int(rows[k][0]) for k in good]
    rt = np.array([float(rows[k][1]) for k in good])
    if not np.all(np.diff(rt) > 0):
        return unchanged("times")
    RT = np.stack([np.asarray(rows[k][3], dtype=np.float64) for k in good])
    row_of = {i: k for k, i in enumerate(idx)}
    places = [q for q in places if q.a in row_of and q.b in row_of]

    # the points
    frame, times = np.asarray(frame), np.asarray(times, dtype=np.float64)
    mine = np.isfinite(times[frame]) if len(frame) else np.zeros(0, dtype=bool)
    if use is not None:
        mine = mine & np.asarray(use, dtype=bool)
    k = np.flatnonzero(mine)
    if len(k) < p.min_matches:
        return unchanged("few_points")
    sheet = np.zeros(len(k), np.int64) if laser is None else np.asarray(laser)[k].astype(np.int64)
    Xw, fr = np.asarray(points)[k].astype(np.float64), frame[k]
    row_of_frame = np.clip(np.searchsorted(rt, times), 1, len(rt) - 1)
    row_of_frame -= np.abs(rt[row_of_frame - 1] - times) < np.abs(rt[row_of_frame] - times)
    rr = row_of_frame[fr]
    Ti = _inv(RT)
    Pc = np.empty_like(Xw)
    for s in range(0, len(Pc), 200_000):
        q = slice(s, s + 200_000)
        Pc[q] = _move(Ti[rr[q]], Xw[q])
    planes = _sheet_planes(Pc, sheet)
    cell = np.column_stack([fr, sheet, np.floor(Pc / p.thin_mm).astype(np.int64)])
    _, keep = np.unique(cell, axis=0, return_index=True)
    keep = np.sort(keep)
    if len(keep) > p.max_points:
        keep = keep[np.sort(np.random.default_rng(0).choice(len(keep), p.max_points, replace=False))]
    Pc, sheet, rr = Pc[keep], sheet[keep], rr[keep]
    ray = Pc - (0.0 if eyes is None else np.stack([np.asarray(eyes.get(s, np.zeros(3)), float) for s in sorted(planes)])[np.searchsorted(sorted(planes), sheet)])
    ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    las = _Lasers(Pc, rr, rt[rr], sheet, ray, p)
    names = sorted(planes)
    col = np.searchsorted(names, sheet)
    nq = 3 if p.sheets == "offset" else 1
    n_sheet = 3 * len(names) if p.sheets == "offset" else int(p.sheets in ("z0", "z1", "z2"))
    if n_sheet == 1:
        col = np.zeros_like(col)
        shift = (Pc[:, 2:] / 250.0) ** int(p.sheets[1])
        prior_s = np.array([1.0 / p.common_mm ** 2])
    elif n_sheet:  # the shift along the line of sight by a unit shift and tilts of the sheet's plane (tilts: mm at lever_mm)
        nor = np.stack([planes[s][0] for s in names])[col]
        in_it = np.stack([planes[s][1] for s in names])[col]
        den = np.einsum("ni,ni->n", nor, ray)
        den = np.where(np.abs(den) < 0.02, np.where(den < 0, -0.02, 0.02), den)
        shift = np.column_stack([np.ones(len(Pc)), -np.einsum("nki,ni->nk", in_it, Pc) / p.lever_mm]) / den[:, None]
        prior_s = np.tile([1.0 / p.sheet_mm ** 2] + [1.0 / (p.lever_mm * math.radians(p.sheet_deg)) ** 2] * 2, len(names))

    # the nodes
    nd = _nodes(rows, good, [row_of[q.a] for q in places] + [row_of[q.b] for q in places], p)
    K = len(nd)
    if K > 1.5 * p.max_nodes:  # tracking lost and found again very often: the solve would take too much memory
        return unchanged("too_many_losses")
    nt, NT = rt[nd], RT[nd]
    node = np.clip(np.searchsorted(nt, las.t), 1, K - 1)
    node -= np.abs(nt[node - 1] - las.t) < np.abs(nt[node] - las.t)
    node_of = {int(v): q for q, v in enumerate(nd)}
    pa = np.array([node_of[row_of[q.a]] for q in places], dtype=np.int64)
    pb = np.array([node_of[row_of[q.b]] for q in places], dtype=np.int64)
    pX = np.stack([invert_se3(q.T_ba) for q in places]) if places else np.zeros((0, 4, 4))
    pI = np.stack([q.info for q in places]) if places else np.zeros((0, 6, 6))
    pos = good[nd]
    lost = np.cumsum([0] + [0 if r[2] else 1 for r in rows])
    n_fr = np.maximum(1.0, np.diff(pos) + (pg.LOST_FRAME_WEIGHT - 1.0) * (lost[pos[1:]] - lost[pos[:-1]]))
    scale = max(float(drift_scale), 1.0)
    odo = np.array([1.0 / (math.radians(p.drift_deg_per_frame) * scale) ** 2] * 3 + [1.0 / (p.drift_mm_per_frame * scale) ** 2] * 3)
    oI = odo[None, :] / n_fr[:, None]
    oX = _inv(_inv(NT[1:]) @ NT[:-1])

    S0 = np.stack([np.asarray(start[idx[k]], dtype=np.float64) for k in nd])
    T = NT[0] @ invert_se3(S0[0]) @ S0  # the first node stays where tracking put it
    T[0] = NT[0]
    o = np.median(Xw[keep], axis=0)
    L = float(p.lever_mm)
    dim = 6 * K + n_sheet
    delta = np.zeros(n_sheet)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(Pc))

    def adj(T_: np.ndarray) -> np.ndarray:
        """The motion of a frame (its own axes: turn, shift) by a node's motion (turn * L about ``o``, shift)."""
        A = np.zeros((len(T_), 6, 6))
        Rt = np.swapaxes(T_[:, :3, :3], 1, 2)
        A[:, :3, :3] = Rt / L
        A[:, 3:, 3:] = Rt
        A[:, 3:, :3] = -Rt @ _cross_matrix(T_[:, :3, 3] - o) / L
        return A

    def world() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = _between(rt, RT, nt, T @ _inv(NT))
        return _move(P[rr], Pc), P[rr, :3, 3], P

    def vec(E: np.ndarray) -> np.ndarray:
        return np.concatenate([_log(E[:, :3, :3]), E[:, :3, 3]], axis=1)

    N = use_n = None
    # how far the rounds are: each stretch matched, each solve and each look at the normals a share of its usual time
    n_match, n_normals = len(np.unique(las.stretch)), 1 + (len(p.reach_mm) > 2)
    s_start, s_normals, s_match, s_step = _usual_s(len(Pc), K)
    whole = s_start + n_normals * s_normals + len(p.reach_mm) * (s_match + p.inner * s_step)
    done = [0.0]

    def tick(part: float) -> None:
        done[0] += part / whole
        say(min(done[0], 1.0))

    def matched() -> None:
        check()
        tick(s_match / n_match)

    tick(s_start)
    for rnd, reach in enumerate(p.reach_mm):
        check()
        W, eye, P = world()
        if rnd in (0, 2):
            N, use_n = las.normals(W, eye)
            # the round's samples: the same number of each node's usable points, spread by a fixed shuffle
            q = order[use_n[order]]
            q = q[np.argsort(node[q], kind="stable")]
            first = np.concatenate([[0], np.flatnonzero(np.diff(node[q])) + 1]) if len(q) else np.zeros(0, np.int64)
            rank = np.arange(len(q)) - np.repeat(first, np.diff(np.append(first, len(q))))
            ask = np.sort(q[rank < p.samples])
            tick(s_normals)
        i, j, n = las.match(W, N, use_n, ask, float(reach), matched)
        if len(i) < p.min_matches:
            return unchanged("few_points")
        if len(i) > p.max_matches:
            k = np.sort(np.random.default_rng(rnd).choice(len(i), p.max_matches, replace=False))
            i, j, n = i[k], j[k], n[k]
        a, b = node[i], node[j]
        # one node against one stretch: a group
        # (within a sheet and between two sheets: two measurements, when the sheets have unknowns of their own)
        two = (sheet[i] != sheet[j]) & (n_sheet > 0)
        _, grp = np.unique((a * (las.stretch.max() + 1) + las.stretch[j]) * 2 + two, return_inverse=True)
        G = int(grp.max()) + 1
        pair, ab = np.unique(a * K + b, return_inverse=True)
        ua, ub = pair // K, pair % K
        Rp = P[:, :3, :3]
        if n_sheet:
            Js = np.zeros((len(i), n_sheet))
            m = np.arange(len(i))
            for sgn, k in ((1.0, i), (-1.0, j)):
                along = np.einsum("ni,nij,nj->n", n, Rp[rr[k]], ray[k])
                for q in range(nq):
                    Js[m, nq * col[k] + q] += sgn * along * shift[k, q]
        proj = None
        for it in range(p.inner):
            check()
            if it:
                W, eye, P = world()
            r = np.einsum("ni,ni->n", W[i] - W[j], n)
            r_all = r + (Js @ delta if n_sheet else 0.0)
            w = _tukey(r_all, p.robust_mm, p.robust_k)
            sw = np.bincount(grp, w, G)
            mid = 0.5 * (W[i] + W[j])
            c = np.stack([np.bincount(grp, w * mid[:, q], G) for q in range(3)], axis=1) / np.maximum(sw, 1e-9)[:, None]
            Jc = np.concatenate([np.cross(mid - c[grp], n) / L, n], axis=1)
            if proj is None:
                proj = _measured(Jc, w, grp, G, p.weak_rel)
            Jp = np.einsum("ni,nij->nj", Jc, proj[grp])
            J = np.concatenate([Jp[:, :3] + np.cross(c[grp] - o, Jp[:, 3:]) / L, Jp[:, 3:]], axis=1)
            wl = w * (np.minimum(1.0, sw / p.full_matches) / np.maximum(sw, 1e-9))[grp] / p.laser_sigma_mm ** 2

            H = np.zeros((dim, dim))
            g = np.zeros(dim)
            Hn = np.zeros((K, 6, 6))
            gn = np.zeros((K, 6))
            block = _sums(ab, len(pair), wl[:, None, None] * J[:, :, None] * J[:, None, :])
            np.add.at(Hn, ua, block)
            np.add.at(Hn, ub, block)
            gb = _sums(ab, len(pair), (wl * r_all)[:, None] * J)
            np.add.at(gn, ua, gb)
            np.add.at(gn, ub, -gb)
            view = H[:6 * K, :6 * K].reshape(K, 6, K, 6)
            six = np.arange(6)
            for x, y in ((ua, ub), (ub, ua)):  # each ordered pair of nodes is there once: no sums get lost
                view[x[:, None, None], six[None, :, None], y[:, None, None], six[None, None, :]] -= block
            if n_sheet:
                cross = _sums(a, K, wl[:, None, None] * J[:, :, None] * Js[:, None, :]) \
                    - _sums(b, K, wl[:, None, None] * J[:, :, None] * Js[:, None, :])
                H[:6 * K, 6 * K:] = cross.reshape(6 * K, n_sheet)
                H[6 * K:, :6 * K] = H[:6 * K, 6 * K:].T
                H[6 * K:, 6 * K:] = (Js * wl[:, None]).T @ Js + np.diag(prior_s)
                g[6 * K:] = Js.T @ (wl * r_all) + prior_s * delta
            # tracking, and the depth's places
            A = adj(T)
            for x, y, X, I, rob in ((np.arange(K - 1), np.arange(1, K), oX, oI[:, :, None] * np.eye(6), False), (pa, pb, pX, pI, True)):
                if not len(x):
                    continue
                e = vec(X @ _inv(T[y]) @ T[x])
                if rob:
                    chi = np.einsum("ni,nij,nj->n", e, I, e)
                    mu = (p.place_prune_mm / p.place_sigma_mm) ** 2
                    wp = (mu / (mu + chi)) ** 2
                    I = I * (p.place_weight * wp)[:, None, None]
                B = np.einsum("nki,nkl,nlj->nij", A[x], I, A[x])
                v = np.einsum("nki,nkl,nl->ni", A[x], I, e)
                np.add.at(Hn, x, B)
                np.add.at(Hn, y, B)
                np.add.at(gn, x, v)
                np.add.at(gn, y, -v)
                for s, u in ((x, y), (y, x)):
                    np.add.at(view, (s[:, None, None], six[None, :, None], u[:, None, None], six[None, None, :]), -B)
            view[np.arange(K), :, np.arange(K), :] += Hn
            g[:6 * K] = gn.reshape(-1)
            if n_sheet and rnd == len(p.reach_mm) - 1 and it == p.inner - 1:  # how well the sheets are known, the path left free
                hv = _solve(H[6:, 6:], np.eye(dim - 6)[:, 6 * K - 6:])
                cov = np.full((n_sheet, n_sheet), np.nan) if hv is None else hv[6 * K - 6:]
            step = _solve(H[6:, 6:], -g[6:])
            del H, view
            if step is None:
                return unchanged("failed")
            x6 = np.concatenate([np.zeros(6), step[:6 * K - 6]]).reshape(K, 6)
            E = np.tile(np.eye(4), (K, 1, 1))
            E[:, :3, :3] = _exp(x6[:, :3] / L)
            E[:, :3, 3] = x6[:, 3:] + o - E[:, :3, :3] @ o
            T = E @ T
            T[0] = NT[0]
            if n_sheet:
                delta = delta + step[6 * K - 6:]
            tick(s_step)
        rep["rounds"].append({"reach_mm": float(reach), "matches": int(len(i)), "groups": G, "node_pairs": int(len(pair)),
                              "miss_mm": round(float(np.median(np.abs(r))), 4), "used": round(float((w > 0).mean()), 3),
                              "step_mm": round(float(np.abs(x6[:, 3:]).max()), 4)})
    T_new = pg.interpolate_poses(rt, RT, nt, NT, T)
    if not np.all(np.isfinite(T_new)):
        return unchanged("failed")
    moved = np.linalg.norm(T_new[:, :3, 3] - RT[:, :3, 3], axis=1)
    ref = np.stack([np.asarray(start[i]) for i in idx])
    rep.update(reason="solved", changed=True, nodes=K, points=int(len(Pc)), with_normal=int(use_n.sum()), places=len(places),
               places_held=int(np.sum(wp > 0.25)) if len(places) else 0, moved_mm=round(float(moved.max()), 3),
               from_start_mm=round(float(np.linalg.norm(T_new[:, :3, 3] - ref[:, :3, 3], axis=1).max()), 3),
               sheets_off=[[round(float(v), 4) for v in delta[3 * s:3 * s + 3]] for s in range(n_sheet // 3)],
               common=float(delta[0]) if n_sheet == 1 else None,
               sheets_cov=cov.tolist() if n_sheet else None,
               sheet_planes={int(s): np.vstack([planes[s][0], planes[s][1]]).round(6).tolist() for s in names},
               seconds=round(time.perf_counter() - clock, 2))
    return {i: T_new[k] for k, i in enumerate(idx)}, rep


def _solve(H: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    from scipy.linalg import LinAlgError, cho_factor, cho_solve  # noqa: PLC0415

    H = np.asfortranarray(H)
    H[np.diag_indices(len(H))] += 1e-9
    try:
        x = cho_solve(cho_factor(H, lower=True, overwrite_a=True, check_finite=False), b, check_finite=False)
    except LinAlgError:
        return None
    return x if np.all(np.isfinite(x)) else None


# --------------------------------------------------------------------------- held out
def measuring_eyes(calib: Any, names: Sequence[str] | None) -> dict[int, np.ndarray]:
    """``eyes`` of :func:`joint_align`: the lasers (numbers of ``names``) whose points the right camera measures, with its
    place in the camera's frame. A sheet that is a little off moves a point along the sight line of the camera that measured
    it (:func:`ohs.vision.laser.measuring_camera`). Empty without a calibration that says."""
    from ohs.vision.laser import measuring_camera  # noqa: PLC0415

    lasers, stereo = getattr(calib, "lasers", None), getattr(calib, "stereo", None)
    if not names or not lasers or stereo is None:
        return {}
    base = float(stereo.baseline)
    return {i: np.array([base, 0.0, 0.0]) for i, n in enumerate(names) if n in lasers and measuring_camera(lasers[n], base) == "right"}


def fold_of(frame: np.ndarray, times: np.ndarray, fold_s: float) -> np.ndarray:
    """0 or 1 for every laser point: which of the two alternating sets of ``fold_s`` long pieces its moment is in."""
    t = np.asarray(times, dtype=np.float64)[np.asarray(frame)]
    return ((t - np.nanmin(t)) // fold_s).astype(np.int64) % 2


def _between_seen(t: np.ndarray, seen: np.ndarray, rows: Sequence[TrajectoryRow], fold_s: float) -> np.ndarray:
    """For every laser point (time ``t``): has the fold, which fits the points ``seen``, points before and after it, near in time
    and in the same tracked run? Beyond them its path is only a guess, which the path fitted to everything is not."""
    good = np.array([bool(r[2]) for r in rows])
    rt = np.array([float(r[1]) for r in rows])[good]
    run = np.cumsum(np.concatenate([[0], np.diff(np.flatnonzero(good)) > 1]))
    k = np.clip(np.searchsorted(rt, t), 1, len(rt) - 1)
    mine = run[k - (np.abs(rt[k - 1] - t) < np.abs(rt[k] - t))]
    # one axis on which the runs lie far apart
    far = float(np.ptp(rt)) + 10.0 * fold_s
    x, fit = t + mine * far, np.sort((t + mine * far)[seen])
    if not len(fit):
        return np.zeros(len(t), dtype=bool)
    j = np.searchsorted(fit, x)
    before = x - fit[np.clip(j - 1, 0, None)]
    after = fit[np.clip(j, None, len(fit) - 1)] - x
    return (j > 0) & (j < len(fit)) & (before <= 1.5 * fold_s) & (after <= 1.5 * fold_s)


def _part(progress: Callable[[float], None] | None, a: float, b: float) -> Callable[[float], None] | None:
    """The progress of a part that takes the share from ``a`` to ``b`` of ``progress``."""
    return None if progress is None else lambda f: progress(a + (b - a) * min(1.0, max(0.0, f)))


def judge(points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow],
          paths: Mapping[str, Mapping[int, np.ndarray]], laser: np.ndarray | None = None,
          check: Callable[[], None] | None = None, progress: Callable[[float], None] | None = None) -> dict:
    """:mod:`ohs.track.path_choice`'s measure and rule on every point: the first path of ``paths`` against each other
    one: ``{name: report}``."""
    j = pc.LaserJudge(points, frame, times, rows, check, laser)
    ref, *others = list(paths)
    if j.why:
        return {n: {"chosen": ref, "reason": j.why} for n in others}
    for k, n in enumerate(paths):
        j.add(n, paths[n], _part(progress, k / len(paths), (k + 1) / len(paths)))
    return {n: pc._compare(j, ref, n) for n in others}


class _Unseen:
    """The pairs of both folds as one judge for :func:`ohs.track.path_choice._compare`: each fold's points (samples and
    surfaces) placed by the path that did not see them; the rule's two halves are the two folds."""

    def __init__(self, judges: Sequence[pc.LaserJudge]) -> None:
        self.pairs = {n: np.concatenate([j.pairs[n] for j in judges]) for n in judges[0].pairs}
        self.same = {n: np.concatenate([j.same[n] for j in judges]) for n in judges[0].same}
        self.pair_half = np.concatenate([np.full(len(j.pair_block), f) for f, j in enumerate(judges)])
        self.pair_block = np.concatenate([j.pair_block for j in judges])
        self.blocks = sorted({b for j in judges for b in j.blocks})
        self.block_points = {b: sum(j.block_points.get(b, 0) for j in judges) for b in self.blocks}
        self.n_points = sum(j.n_points for j in judges)
        self.block_s = judges[0].block_s
        n = max(len(j.tracked) for j in judges)
        self.tracked = np.max([np.pad(j.tracked, (0, n - len(j.tracked))) for j in judges], axis=0)


def judge_unseen(points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow], half: np.ndarray,
                 paths: Sequence[Mapping[str, Mapping[int, np.ndarray]]], laser: np.ndarray | None = None,
                 check: Callable[[], None] | None = None, fold_s: float = JointParams.fold_s,
                 progress: Callable[[float], None] | None = None) -> dict:
    """The rule on points no fit saw: ``paths[f]`` are the paths to compare on the points with ``half != f`` (the first
    one against each other one), pooled over both folds: ``{name: report}``. Points where the fold had nothing before or
    nothing after (:func:`_between_seen`) make no pairs, and count as not covered."""
    t = np.asarray(times, dtype=np.float64)[np.asarray(frame)]
    span = (float(np.nanmin(t)), float(np.nanmax(t) - np.nanmin(t)))
    judges = []
    ref, *others = list(paths[0])
    for f in (0, 1):
        k = np.flatnonzero((half != f) & _between_seen(t, half == f, rows, fold_s))
        if not len(k):
            return {n: {"chosen": ref, "reason": "few_points"} for n in others}
        j = pc.LaserJudge(np.asarray(points)[k], np.asarray(frame)[k], times, rows, check,
                          None if laser is None else np.asarray(laser)[k], span)
        if j.why:
            return {n: {"chosen": ref, "reason": j.why} for n in others}
        for k, n in enumerate(paths[f]):
            m = 2 * len(paths[f])
            j.add(n, paths[f][n], _part(progress, (f * len(paths[f]) + k) / m, (f * len(paths[f]) + k + 1) / m))
        judges.append(j)
    both = _Unseen(judges)
    both.n_points = int(np.isfinite(t).sum())
    return {n: pc._compare(both, ref, n) for n in others}


#: the share of the time of the two fits on half the points, their judgement, the fit on every point and its judgement
#: (that scan: 9, 8, 8, 13, 6 s; a made-up one of 10 minutes with 5 million points: 36, 34, 185, 47, 112 s)
_CHOOSE = (0.18, 0.17, 0.24, 0.26, 0.15)


def choose_joint(points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow],
                 today: Mapping[int, np.ndarray], start: Mapping[int, np.ndarray], places: Sequence[Place], *,
                 laser: np.ndarray | None = None, drift_scale: float = 1.0, params: JointParams | None = None,
                 check: Callable[[], None] | None = None, depth: Callable[[Mapping[int, np.ndarray]], dict] | None = None,
                 eyes: Mapping[int, np.ndarray] | None = None, always_fit: bool = False, progress: Callable[[float], None] | None = None) -> tuple[dict[int, np.ndarray], dict]:
    """Today's path or the joint one (module docstring, "The check"): ``(poses, report)``. The report has ``chosen``
    (``today`` / ``joint``), ``reason`` (``nearer``, or why not: the rule's, or the solve's), ``folds`` (the two
    fits), ``unseen`` (the rule's report on the points left out), ``all`` (the finished path on every point), ``depth`` and ``fit``.
    ``depth``: the depth pictures' say on the finished path (:func:`depth_say`): the lasers cannot see a slide along a plate.
    ``eyes``: :func:`measuring_eyes`.
    ``always_fit``: fit and judge the whole path even when it was refused and put it in the report as ``path`` (a study's);
    the poses returned stay today's. ``progress``: the share done of the fits and the lasers' judgements (:data:`_CHOOSE`)."""
    p = params or JointParams()
    clock = time.perf_counter()
    kw = dict(laser=laser, drift_scale=drift_scale, params=p, check=check, eyes=eyes)
    rep: dict[str, Any] = {"chosen": "today", "reason": "", "folds": [], "unseen": None, "all": None, "depth": None, "fit": None}
    out = {int(i): np.asarray(T) for i, T in today.items()}
    if not len(frame) or not np.isfinite(np.asarray(times)[np.asarray(frame)]).any():
        rep["reason"] = "few_points"
        return out, rep
    if not pc.usable_path(today, rows) or not pc.usable_path(start, rows):
        rep["reason"] = "failed"
        return out, rep
    half = fold_of(frame, times, p.fold_s)
    say = [_part(progress, a, b) for a, b in zip(np.cumsum((0.0,) + _CHOOSE[:-1]), np.cumsum(_CHOOSE))]
    seen = []
    for f in (0, 1):
        new, fit = joint_align(points, frame, times, rows, start, places, use=half == f, progress=say[f], **kw)
        rep["folds"].append({k: v for k, v in fit.items() if k != "params"})
        if not fit["changed"]:
            rep["reason"] = fit["reason"]
            break
        seen.append({"today": today, "joint": new})
    if not rep["reason"]:
        rep["unseen"] = got = judge_unseen(points, frame, times, rows, half, seen, laser, check, p.fold_s, say[2])["joint"]
        rep["reason"] = "" if got["reason"] == "nearer" else got["reason"]
    if not rep["reason"] or always_fit:
        new, fit = joint_align(points, frame, times, rows, start, places, progress=say[3], **kw)
        rep["fit"] = fit
        if fit["changed"]:
            rep["all"] = judge(points, frame, times, rows, {"today": today, "joint": new}, laser, check, say[4])["joint"]
            if always_fit:
                rep["path"] = new
        rep["reason"] = rep["reason"] or (rep["all"] or fit)["reason"]
        if depth is not None and fit["changed"] and (rep["reason"] == "nearer" or always_fit):
            rep["depth"] = depth(new)
            if rep["reason"] == "nearer" and rep["depth"]["used"] != "straightened":
                rep["reason"] = "depth_disagrees"
        if rep["reason"] == "nearer":
            rep["chosen"], out = "joint", new
    rep["seconds"] = round(time.perf_counter() - clock, 1)
    return out, rep


def depth_say(rec_path: Any, calib: Any, rows: Sequence[TrajectoryRow], params: pg.StraightenParams | None = None,
              depth_params: Any = None, check: Callable[[], None] | None = None,
              progress: Callable[[float], None] | None = None) -> Callable[[Mapping[int, np.ndarray]], dict]:
    """The ``depth`` of :func:`choose_joint`: Straighten's depth check (:func:`ohs.track.posegraph.depth_check`) of a path
    against the tracked one, on the recording's pictures."""
    from ohs.io.recording import RecordingReader  # noqa: PLC0415

    p = params or pg.StraightenParams()

    def say(poses: Mapping[int, np.ndarray]) -> dict:
        kf = pg.select_keyframes(rows, p.kf_travel_mm, p.kf_rotation_deg, p.kf_max_gap_s, p.max_keyframes)
        return pg.depth_check(RecordingReader(rec_path), calib, rows, kf, dict(poses), p, depth_params, check, progress)

    return say


# --------------------------------------------------------------------------- Make mesh's step
#: the share of the time of the step's parts: today's way, the second way, the fits with the lasers' judgements, the depth check
#: (a hand scan of 80 s: 12, 48, 44 and 3 s on the processor)
_STEP = (0.1, 0.42, 0.45, 0.03)


def usable_lines(laser: Mapping[str, Any] | None) -> bool:
    """Whether :func:`ohs.track.fusion.load_laser_lines`' points can be fitted: with times, some points, all of one recording."""
    return bool(laser is not None and laser.get("frame_time") is not None and len(laser["points"]) > 0
                and len(np.unique(np.asarray(laser["frame_source"])[laser["frame"]])) == 1)


def straighten_with_lasers(
    rec_path: Any,
    calib: Any,
    trajectory: Any,
    laser: Mapping[str, Any] | None,
    *,
    params: pg.StraightenParams | None = None,
    depth_params: Any = None,
    joint: JointParams | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[dict[int, np.ndarray], dict]:
    """:func:`~ohs.track.posegraph.straighten_trajectory`, and with laser points the joint path when it stands the check.

    ``laser``: what :func:`ohs.track.fusion.load_laser_lines` returns (``points``, ``frame``, ``laser``, ``frame_time``,
    ``frame_source``) for the tracked path, or None. The other arguments, the poses and the report are
    ``straighten_trajectory``'s; ``progress`` stops short of the end when the step ends early. Without usable laser points
    (:func:`usable_lines`) its result comes back as it is. Else the report gets ``laser_fit``:
    ``chosen`` (``joint`` or ``today``), ``reason`` (:func:`choose_joint`'s, or ``tags``: tags were seen, which hold a scan
    better than its own shape; ``no_places``: the scan never comes back over an earlier part; ``failed``), ``tried``,
    ``near_mm`` ([before, after]: median distance of the laser lines of different moments, on points no fit saw), ``places``,
    ``said`` (a sentence for the user when it was tried and not taken, else None), the check's numbers and ``seconds``. When
    the joint path is taken, the report is its own (:func:`_taken`) and ``laser_fit["other"]`` keeps the fields it replaced;
    otherwise poses and report are today's to the last bit, ``laser_fit`` apart."""
    kw = dict(depth_params=depth_params, cancelled=cancelled)
    try:
        usable = usable_lines(laser)
    except Exception:  # noqa: BLE001 - whatever is wrong with the laser points, today's way runs
        log.exception("the laser points cannot be used to fit the camera path")
        usable = False
    if not usable:
        return pg.straighten_trajectory(rec_path, calib, trajectory, params=params, progress=progress, **kw)
    last = [0]
    ends = np.cumsum(_STEP)

    def part(n: int) -> Callable[[float], None] | None:
        """The progress (a share) of the step's part ``n``: never backwards."""
        if progress is None:
            return None

        def report(f: float) -> None:
            last[0] = max(last[0], int(round(1000 * (ends[n] - _STEP[n] * (1.0 - min(1.0, max(0.0, f)))))))
            progress(last[0], 1000)

        return report

    def counted(n: int) -> Callable[[int, int], None] | None:
        say = part(n)
        return None if say is None else lambda k, of: say(k / max(of, 1))

    def check() -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError("straightening cancelled")

    rows = pg._as_rows(trajectory)
    ctx: dict[str, Any] = {}
    today, rep = pg.straighten_trajectory(rec_path, calib, rows, params=params, progress=counted(0), ctx=ctx, **kw)
    rep = dict(rep or {})
    clock = time.perf_counter()
    fit: dict[str, Any] = {"chosen": "today", "reason": "", "tried": False, "said": None}
    try:
        poses, out = _joint_step(rec_path, calib, rows, laser, today, rep, ctx, fit, params, joint, depth_params, part, counted,
                                 check, cancelled)
    except InterruptedError:
        raise
    except Exception:  # noqa: BLE001 - whatever goes wrong here, today's result stands
        check()  # a cancel that came out as another error is a cancel
        log.exception("the joint fit of the camera path failed; Straighten's own result is used")
        poses, out = today, rep
        fit.update(chosen="today", reason="failed", said=COULD_NOT_TRY)
        fit.pop("other", None)
    fit["seconds"] = round(time.perf_counter() - clock, 1)
    return poses, {**out, "laser_fit": fit}


def _joint_step(rec_path: Any, calib: Any, rows: list[TrajectoryRow], laser: Mapping[str, Any], today: dict, rep: dict,
                ctx: dict, fit: dict, params: pg.StraightenParams | None, joint: JointParams | None, depth_params: Any,
                part: Callable, counted: Callable, check: Callable[[], None],
                cancelled: Callable[[], bool] | None) -> tuple[dict, dict]:
    """:func:`straighten_with_lasers` after today's path: ``(poses, report)`` to use; fills ``fit``. ``ctx``: what today's run left."""
    if (rep.get("tags") or {}).get("seen"):
        fit["reason"] = "tags"
        return today, rep
    if not rep.get("loop_candidates"):
        fit["reason"] = "no_places"
        return today, rep
    points, frame, times, names = laser["points"], laser["frame"], laser["frame_time"], laser.get("laser")
    if (why := pc.LaserJudge(points, frame, times, rows, check, names).why):  # the lasers could not say yes
        fit["reason"] = why
        return today, rep
    fit["tried"] = True
    ctx2: dict[str, Any] = {}
    second, srep = pg.straighten_trajectory(rec_path, calib, rows, params=pg.stretch_params(params), depth_params=depth_params,
                                            progress=counted(1), cancelled=cancelled, ctx=ctx2)
    start, places, scale = starting_point((today, rep, ctx.get("loops")), (second, srep, ctx2.get("loops")))
    poses, got = choose_joint(points, frame, times, rows, today, start, places, laser=names, drift_scale=scale, params=joint,
                              eyes=measuring_eyes(calib, laser.get("names")), check=check, depth=depth_say(rec_path, calib, rows, params, depth_params, check, part(3)),
                              progress=part(2))
    unseen = got.get("unseen") or {}
    fit.update(chosen=got["chosen"], reason=got["reason"], near_mm=unseen.get("near_mm"), places=len(places),
               second_way={k: srep.get(k) for k in ("reason", "loop_candidates", "loops_accepted", "depth_check")},
               unseen=got.get("unseen"), all=got.get("all"), depth=got.get("depth"),
               fit=None if got.get("fit") is None else {k: v for k, v in got["fit"].items() if k != "params"})
    if got["chosen"] != "joint":
        fit["said"] = (NOT_TAKEN if got["reason"] in ("not_clearly_nearer", "worse_somewhere", "depth_disagrees") else
                       TOO_FEW if got["reason"] in ("few_points", "short_scan") else COULD_NOT_TRY)
        return today, rep
    own = _taken(rows, poses, _held(places, poses, joint or JointParams()), rep, srep, got, ctx)
    fit["places_held"] = own["loops_accepted"]
    fit["other"] = {k: rep.get(k) for k in own}
    if (say := part(3)) is not None:
        say(1.0)
    return poses, {**rep, **own}


def _held(places: Sequence[Place], poses: Mapping[int, np.ndarray], p: JointParams) -> list[Place]:
    """The places the finished path holds: those whose Geman-McClure weight in :func:`joint_align` is above a quarter there."""
    out = []
    mu = (p.place_prune_mm / p.place_sigma_mm) ** 2
    for q in places:
        E = invert_se3(q.T_ba) @ invert_se3(np.asarray(poses[q.b])) @ np.asarray(poses[q.a])
        e = np.concatenate([_log(E[None, :3, :3])[0], E[:3, 3]])
        if (mu / (mu + float(e @ q.info @ e))) ** 2 > 0.25:
            out.append(q)
    return out


def _taken(rows: Sequence[TrajectoryRow], poses: Mapping[int, np.ndarray], held: Sequence[Place], rep: Mapping[str, Any],
           srep: Mapping[str, Any], got: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict:
    """The fields of Straighten's report that the joint path replaces: what it moved, the places it holds (``loops``) of all
    that both ways tried, the depth check of this very path and the error against a simulated scan's truth. The numbers of
    today's own solve (``residual_mm``, ``drift_scale``) are None: they say nothing about this path."""
    good = [r for r in rows if r[2]]
    old, new = np.stack([np.asarray(r[3], dtype=np.float64) for r in good]), np.stack([poses[int(r[0])] for r in good])
    turn = np.degrees(np.linalg.norm(_log(np.swapaxes(old[:, :3, :3], 1, 2) @ new[:, :3, :3]), axis=1))
    mm = float(np.linalg.norm(new[:, :3, 3] - old[:, :3, 3], axis=1).max())
    pairs = {(q.a, q.b) for q in held}
    both = {tuple(c["frames"]): c for r in (rep, srep) for c in r.get("candidates") or []}
    out = {"reason": "straightened", "changed": True, "correction_mm": mm, "correction_deg": float(turn.max()),
           "loop_candidates": max(len(both), int(rep.get("loop_candidates") or 0), int(srep.get("loop_candidates") or 0)),
           "loops_accepted": len(held), "loops": [[q.a, q.b] for q in held],
           "candidates": [{**c, "kept": k in pairs} for k, c in both.items()],
           "residual_mm": None, "drift_scale": None, "depth_check": got.get("depth"),
           "verdict": _words(len(held), got["unseen"]["near_mm"], mm)}
    gt, truth = ctx.get("gt"), rep.get("ground_truth")
    if gt and truth:
        from ohs.app.process import trajectory_errors  # noqa: PLC0415

        truth = {**truth, "after": pg._gt_summary(trajectory_errors(gt, [(int(r[0]), poses[int(r[0])], True) for r in good]))}
        if truth.get("revisits"):
            truth["revisits"] = {**truth["revisits"], "after": pg._revisit_errors(
                gt, poses, [tuple(c["frames"]) for c in rep["candidates"]], pg.StraightenParams.view_distance_mm, ctx.get("gaps") or {})}
        out["ground_truth"] = truth
    return out


def _words(places: int, near: Sequence[float], mm: float) -> str:
    """Straighten's sentence when the joint path was taken; ``places``: how many places it holds."""
    from_depth = f" and {pg._plural(places, 'place')} where the scan comes back" if places else ""
    return (f"Fitted the camera path to the laser lines{from_depth}: laser lines of different passes went from {near[0]:.2f} to "
            f"{near[1]:.2f} mm apart, and the camera moved by up to {mm:.1f} mm.")
