"""A scan mends its own calibration from its laser lines (FEATURE_PLAN X4s).

**What goes wrong.** Both cameras see the same laser line. With a right calibration, the line seen by the left
camera and the laser's sheet say where the line must be in the right picture. On the owner's scans of 2026-12-15 and
-16 whole lines were 0.6 to 1.0 px away from that place (1 px is about 2 mm of depth at 300 mm). The printed board
shows the same without any laser: between two views of one Lasers step the angle between the cameras changed by up to
1.4 px. So the stored calibration is not the scanner's while it scans, and no better calibration step can mend that;
the scan itself can, because every picture with a laser line measures it (the line's *closure*, in px). It needs no
camera path, no mesh, no board and no marks.

**What is fitted.** Small corrections, constant over the scan: the right camera's turn (3 angles) and each measuring
sheet's shift and two tilts. First-order model (the right camera's normalised picture point ``x, y``, turn ``w``)::

    du = f (x y wx - (1 + x^2) wy + y wz),   dv = f ((1 + y^2) wx - x y wy - x wz)
    a sheet changed by (dn, dd) moves the predicted point by  sh = f B / z^2 * -(dn . P + dd) / (n . ray)
    upright line:  e = du - s dv + sh        level line:  e = dv - s (du + sh)       (s: the line's slope there)

**Crossings inside one picture.** A level line runs along the direction between the cameras, so its closure says
little about its sheet's depth: on one scan the closures alone moved a level sheet by 1 mm almost at will. Where an
upright and a level line cross in one picture both sheets must give the same depth there, whatever the camera's path:
the difference (mm, level minus upright) is fitted with the closures.

**The ties (why this is not a free fit).** A wrong camera angle can be hidden by wrong sheets: every line then closes
and every depth is wrong. Two scans 3 minutes apart with one calibration, fitted freely, moved the depth by 3.6 mm and
0.6 mm. So every correction is tied to the calibration (:class:`SelfCalParams`, ``tie_*``), which closes the lines as
well and keeps the change to what the lines really ask for. They cannot tell the two apart fully: with only the
camera turned by 1 px (2 mm of stereo depth at 300 mm) and every sheet right, the sheets still follow by 0.1 to 0.6 mm
of depth (simulator). What the lines cannot see at all (the distance between
the cameras, so the size of everything) is never touched.

**When it is used.** Fitted on every other second of the scan and judged on the seconds between: only when the lines
there close clearly better (``min_gain``, ``min_gain_px``), and the crossings there do not part (their typical gap is
no larger and no more of them widen than narrow: a few false crossings cannot decide it), is the correction,
fitted again on everything, given back.
Otherwise the calibration comes back as it was, with the reason in the report. The stored file is never changed, and a
mended calibration has its own ``id`` and ``created`` (``report["stored_id"]`` names the one it came from).
"""

from __future__ import annotations

import copy
import logging
import os
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ohs.geometry import so3_exp
from ohs.types import LaserPlane, ScannerCalibration, StereoCalibration

__all__ = ["SelfCalParams", "Closures", "line_closures", "fit_corrections", "apply_corrections", "self_calibrate",
           "scan_calibration", "mended_words"]

log = logging.getLogger("ohs.calib.selfcal")

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class SelfCalParams:
    """Settings of :func:`self_calibrate`."""

    #: pictures read, spread evenly over the scan
    max_frames: int = 300
    #: every n-th point of a line is used (neighbours say the same)
    point_step: int = 6
    #: how far the corrections may go from the calibration (one standard deviation): the right camera's turn across
    #: and up/down (px in the picture), its roll (px at one focal length from the middle), a sheet's shift (mm) at the
    #: middle of its points, its tilts (mrad)
    tie_turn_px: float = 0.5
    tie_roll_px: float = 1.5
    tie_shift_mm: float = 0.3
    tie_tilt_mrad: float = 2.0
    #: one line in one picture counts as one measurement this good (px), and this many lines in a row say the same
    line_sigma_px: float = 0.2
    lines_alike: float = 5.0
    #: a point further off than this (px) is not the same line, and how far off (px) a line may be in the right picture
    #: to be taken for a sheet's at all (the scan's own rule, 1.5 px, would drop the very lines that show the error)
    max_error_px: float = 5.0
    assign_tol_px: float = 3.0
    #: an upright x level crossing in one picture counts as one measurement this good (mm), this many say the same;
    #: the crossings have a say in whether the correction is used when there are at least ``min_crossings``
    cross_sigma_mm: float = 0.3
    crossings_alike: float = 2.0
    min_crossings: int = 20
    #: lines needed, and the gain on the seconds kept aside for the judging: this share and this many px
    min_lines: int = 60
    min_gain: float = 0.15
    min_gain_px: float = 0.05
    #: length of the blocks of time that are fitted and judged in turn (s)
    block_s: float = 1.0
    #: measure, fit, measure again with the mended calibration (a line far off loses points the first time)
    rounds: int = 2
    #: threads that read the pictures and their lines; this default is the least: a processor with more cores gives
    #: more (:func:`_threads`). The result does not depend on it
    workers: int = 4
    #: after the tied mending each laser sheet is checked against the scan's own stereo depth beside its line and
    #: replaced when that shows it clearly wrong (:mod:`ohs.calib.sheetfit`); off: as before
    sheet_check: bool = True
    #: pictures read for it; points fitted at most per sheet; how far (mm at 1280 px width) a point may lie off the
    #: fitted sheet and still count for it
    sheet_frames: int = 60
    sheet_max_points: int = 30000
    sheet_inlier_mm: float = 0.7
    #: a well-founded fit: frames, points, and the tilt pinned down to this (one standard deviation, degrees)
    sheet_min_frames: int = 12
    sheet_min_points: int = 600
    sheet_max_tilt_sd_deg: float = 0.2
    #: the floor: a smaller change keeps the sheet (degrees of turn, mm of shift at the middle of its points)
    sheet_min_turn_deg: float = 1.0
    sheet_min_shift_mm: float = 2.0
    #: clearly better on the frames a fit did not see: the median distance (mm) from the stereo points to the fitted
    #: sheet this share of the one to the sheet as it is (and to it with the depth off by one disparity error), and
    #: this many mm smaller
    sheet_gain: float = 0.3
    sheet_gain_mm: float = 0.5
    #: steady: the fits on the first and the second half of the scan differ at most this much (degrees, mm)
    sheet_steady_deg: float = 0.5
    sheet_steady_mm: float = 1.5
    #: the report's finding that every well-founded sheet asks for one disparity error: at least this far from zero
    #: and this close to each other (px)
    sheet_offset_finding_px: float = 0.5
    #: a sheet the scan's own labels starve: fewer of its family's line pixels than this share of those that go to no
    #: laser (and at least ``sheet_min_points`` of those); it is fitted from its line in both pictures
    sheet_starved_share: float = 0.1
    #: that fit: its line pixels pass the second camera's check this many times as often as with the sheet as it is
    sheet_stereo_gain: float = 4.0


@dataclass
class Closures:
    """Laser-line points in both pictures: the right camera's measurement against the left camera's plus the sheet.

    One row a point: ``frame`` (position in the recording), ``t`` (s), ``laser`` (index into ``names``), ``level``
    (a level line), ``P`` (mm, frame C, on the sheet), ``x``/``y`` (its normalised place in the right picture),
    ``slope`` (of the line there) and ``error`` (px, across the line).
    """

    names: list[str]
    f: float
    baseline: float
    frame: np.ndarray
    t: np.ndarray
    laser: np.ndarray
    level: np.ndarray
    P: np.ndarray
    x: np.ndarray
    y: np.ndarray
    slope: np.ndarray
    error: np.ndarray
    #: upright x level crossings inside one picture, (M, 5): time (s), the upright and the level laser (indices into
    #: ``names``), the crossing's normalised place ``x, y`` in the left picture
    cross: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))

    def __len__(self) -> int:
        return len(self.error)

    @property
    def lines(self) -> np.ndarray:
        """Which line of which picture each point is on."""
        return self.frame.astype(np.int64) * max(len(self.names), 1) + self.laser

    def n_lines(self) -> int:
        return int(len(np.unique(self.lines)))


def _robust(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x))) if len(x) else float("nan")


def _line_error(c: Closures, r: np.ndarray) -> float:
    """Typical offset of a whole line (px): the median along it, over the lines."""
    if not len(r):
        return float("nan")
    _, inv = np.unique(c.lines, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    parts = np.split(r[order], np.flatnonzero(np.diff(inv[order])) + 1)
    return _robust(np.array([np.median(p) for p in parts]))


def _nearest_pair(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """``(i, j, distance)`` of the first nearest pair of ``a`` (N,2) and ``b`` (M,2): the least ``np.hypot`` of the
    N x M table, the first one in row-major order. With the compiled module (``ohs_native.crossing_candidates``) the
    table is never built: it names the few cells within 1e-9 (relative) of the least squared distance, and ``np.hypot``
    of just those decides, so the answer is NumPy's own. Without it, or with a number that is not finite, the whole
    table is made."""
    from ohs.vision.laser import native  # noqa: PLC0415

    nat = native()
    if nat is not None and hasattr(nat, "crossing_candidates") and a.dtype == np.float64 and b.dtype == np.float64:
        cand = nat.crossing_candidates(np.ascontiguousarray(a), np.ascontiguousarray(b))
        if cand is not None and len(cand):
            ci, cj = cand[:, 0], cand[:, 1]
            d = np.hypot(a[ci, 0] - b[cj, 0], a[ci, 1] - b[cj, 1])
            k = int(np.argmin(d))
            return int(ci[k]), int(cj[k]), float(d[k])
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return int(i), int(j), float(d[i, j])


def _crossing(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """Where the upright line ``a`` and the level line ``b`` (left-picture points, (N,2)) cross, or None: both must be
    seen on both sides of the crossing and run smoothly through it (the finder leaves a gap of about 15 px there)."""
    if len(a) < 25 or len(b) < 25:
        return None
    i, j, dij = _nearest_pair(a, b)
    if dij > 30.0:
        return None
    c = (a[i] + b[j]) / 2.0
    a, b = a[np.abs(a[:, 1] - c[1]) < 60.0], b[np.abs(b[:, 0] - c[0]) < 60.0]
    along_a, along_b = a[:, 1] - c[1], b[:, 0] - c[0]
    if any(int((s < -5.0).sum()) <= 5 or int((s > 5.0).sum()) <= 5 for s in (along_a, along_b)):
        return None
    fa, fb = np.polyfit(along_a, a[:, 0], 2), np.polyfit(along_b, b[:, 1], 2)
    if max(np.std(a[:, 0] - np.polyval(fa, along_a)), np.std(b[:, 1] - np.polyval(fb, along_b))) > 0.35:
        return None
    x, y = float(c[0]), float(c[1])
    for _ in range(10):
        x = float(np.polyval(fa, y - c[1]))
        y = float(np.polyval(fb, x - c[0]))
    return (x, y) if np.hypot(x - c[0], y - c[1]) < 25.0 else None


def _threads(workers: int) -> int:
    """How many threads :func:`line_closures` uses: ``SelfCalParams.workers`` when it was set; at its default two fewer
    than the processor has, at least the default and at most 8."""
    if workers != SelfCalParams.workers:
        return max(1, int(workers))
    return max(workers, min(8, (os.cpu_count() or 1) - 2))


def line_closures(reader: Any, calib: ScannerCalibration, params: SelfCalParams | None = None,
                  cancelled: Callable[[], bool] | None = None, progress: Callable[[float], None] | None = None
                  ) -> Closures:
    """The closure of every measuring laser line in up to ``max_frames`` pictures of the recording ``reader``."""
    from ohs.track.curve_ba import _curve_lasers  # noqa: PLC0415
    from ohs.vision.laser import assign_planes, extract_laser_lines, plane_family  # noqa: PLC0415

    p = params or SelfCalParams()
    rect, lp, planes, left_out = _curve_lasers(calib)
    lp = replace(lp, stereo_tol_px=max(float(p.assign_tol_px), float(lp.stereo_tol_px)))
    K, B, f = rect.K, float(rect.baseline), float(rect.K[0, 0])
    names = [n for n in planes if n not in left_out]
    families = {fam: [m for m in planes if plane_family(planes[m]) == fam] for fam in ("vertical", "horizontal")}
    lit = np.flatnonzero(~np.isin(reader.kinds(), ("dots", "dark", "mixed"))) if len(reader) else np.zeros(0, int)
    if len(lit) > p.max_frames:
        lit = lit[np.unique(np.linspace(0, len(lit) - 1, p.max_frames).round().astype(int))]
    times = np.asarray(reader.times(), dtype=np.float64)

    def one(pos: int) -> tuple[list[np.ndarray], list[tuple[float, ...]]]:
        if cancelled is not None and cancelled():
            return [], []
        fr = reader.frame(int(pos))
        left, right = rect.rectify(fr.left, fr.right)
        ll, lr = extract_laser_lines(left, lp), extract_laser_lines(right, lp)
        rows: list[np.ndarray] = []
        line_of: dict[str, np.ndarray] = {}
        for fam, members in families.items():
            uv, uv_r, seg = ll.get(fam), lr.get(fam), lr.segments(fam)
            if not members or len(uv) < 20 or len(uv_r) < 20:
                continue
            label = assign_planes(uv, [planes[m] for m in members], K, B, lp, uv_r,
                                  skip=[i for i, m in enumerate(members) if m in left_out], names=members)[1]
            line_of.update({m: uv[label == i] for i, m in enumerate(members) if m not in left_out})
            along, across = (1, 0) if fam == "vertical" else (0, 1)
            for i, m in enumerate(members):
                sel = np.flatnonzero(label == i)[:: p.point_step]
                if m in left_out or len(sel) < 5:
                    continue
                q = uv[sel]
                ray = np.column_stack([(q[:, 0] - K[0, 2]) / f, (q[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(q))])
                z = -planes[m].d / (ray @ planes[m].normal)
                pred = np.column_stack([q[:, 0] - f * B / z, q[:, 1]])
                for s in np.unique(seg):
                    c = uv_r[seg == s]
                    if len(c) < 25:
                        continue
                    c = c[np.argsort(c[:, along])]
                    at = pred[:, along]
                    ends = (at > c[4, along]) & (at < c[-5, along])
                    e = np.interp(at, c[:, along], c[:, across]) - pred[:, across]
                    slope = (np.interp(at + 4, c[:, along], c[:, across])
                             - np.interp(at - 4, c[:, along], c[:, across])) / 8.0
                    ok = ends & (np.abs(e) < p.max_error_px)
                    if ok.any():
                        n = int(ok.sum())
                        rows.append(np.column_stack([
                            np.full(n, pos), np.full(n, times[pos]), np.full(n, names.index(m)),
                            np.full(n, fam == "horizontal"), (ray * z[:, None])[ok],
                            (pred[ok, 0] - K[0, 2]) / f, ray[ok, 1], slope[ok], e[ok]]))
        met: list[tuple[float, ...]] = []
        for up in (m for m in families["vertical"] if m in line_of):
            for lev in (m for m in families["horizontal"] if m in line_of):
                at_px = _crossing(line_of[up], line_of[lev])
                if at_px is not None:
                    met.append((times[pos], names.index(up), names.index(lev), (at_px[0] - K[0, 2]) / f,
                                (at_px[1] - K[1, 2]) / K[1, 1]))
        return rows, met

    rows: list[np.ndarray] = []
    crossings: list[tuple[float, ...]] = []
    if names and len(lit):
        with ThreadPoolExecutor(max_workers=_threads(p.workers), thread_name_prefix="ohs-selfcal") as pool:
            try:
                for done, part in enumerate(pool.map(one, lit)):
                    rows += part[0]
                    crossings += part[1]
                    if progress is not None:
                        progress((done + 1) / len(lit))
            except BaseException:  # a picture that cannot be read: the ones still waiting are not read first
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    if cancelled is not None and cancelled():
        raise InterruptedError("cancelled")
    a = np.vstack(rows) if rows else np.zeros((0, 11))
    return Closures(names, f, B, a[:, 0].astype(int), a[:, 1], a[:, 2].astype(int), a[:, 3] > 0, a[:, 4:7], a[:, 7],
                    a[:, 8], a[:, 9], a[:, 10], np.array(crossings, dtype=np.float64).reshape(-1, 5))


@dataclass
class Corrections:
    """``turn``: rotation vector (rad) of the right camera's points; ``sheets``: laser -> (dn (3,), dd in mm)."""

    turn: np.ndarray
    sheets: dict[str, tuple[np.ndarray, float]]


def _pivots(c: Closures) -> dict[int, np.ndarray]:
    return {i: np.median(c.P[c.laser == i], axis=0) for i in np.unique(c.laser)}


def _tilt_axes(normal: np.ndarray) -> np.ndarray:
    """The two axes along which a sheet's normal may change (all but its largest part)."""
    return np.eye(3)[[k for k in range(3) if k != int(np.argmax(np.abs(normal)))]]


def _jacobian(c: Closures, planes: dict[str, LaserPlane], pivots: dict[int, np.ndarray]) -> np.ndarray:
    """(N, 3 + 3 L): px of error per rad of turn, then per laser: per unit of two tilts and per mm of shift."""
    x, y, s, f = c.x, c.y, c.slope[:, None], c.f
    du = f * np.column_stack([x * y, -(1.0 + x * x), y])
    dv = f * np.column_stack([1.0 + y * y, -x * y, -x])
    level = c.level[:, None]
    J = np.zeros((len(c), 3 + 3 * len(c.names)))
    J[:, :3] = np.where(level, dv - s * du, du - s * dv)
    for i, name in enumerate(c.names):
        q = c.laser == i
        if not q.any():
            continue
        n, z = planes[name].normal, c.P[q, 2]
        ax = _tilt_axes(n)
        along = (c.P[q] / z[:, None]) @ n
        move = -np.column_stack([(c.P[q] - pivots[i]) @ ax.T, np.ones(len(z))]) / along[:, None]
        move *= (f * c.baseline / z ** 2)[:, None]
        J[q, 3 + 3 * i: 6 + 3 * i] = np.where(level[q], -s[q] * move, move)
    return J


def _gaps(c: Closures, planes: dict[str, LaserPlane], pivots: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(gap, J)`` of the crossings: the level sheet's depth minus the upright's there (mm), and how much of it a
    correction explains (:func:`_jacobian`'s unknowns; the camera's turn has no part in it)."""
    X = c.cross
    ray = np.column_stack([X[:, 3], X[:, 4], np.ones(len(X))])
    J, gap = np.zeros((len(X), 3 + 3 * len(c.names))), np.zeros(len(X))
    for col, sign in ((2, 1.0), (1, -1.0)):
        for i in np.unique(X[:, col]).astype(int):
            q = X[:, col] == i
            if i not in pivots:  # no closure of this laser: nothing ties its sheet down here
                gap[q] = np.nan
                continue
            pl = planes[c.names[i]]
            along = ray[q] @ pl.normal
            z = -pl.d / along
            gap[q] += sign * z
            J[q, 3 + 3 * i: 6 + 3 * i] += sign * np.column_stack(
                [(ray[q] * z[:, None] - pivots[i]) @ _tilt_axes(pl.normal).T, np.ones(len(z))]) / along[:, None]
    return gap, J


def _ties(c: Closures, p: SelfCalParams) -> np.ndarray:
    tilt = p.tie_tilt_mrad * 1e-3
    return np.r_[np.array([p.tie_turn_px, p.tie_turn_px, p.tie_roll_px]) / c.f,
                 np.tile([tilt, tilt, p.tie_shift_mm], len(c.names))]


def _solve(c: Closures, J: np.ndarray, gap: np.ndarray, Jg: np.ndarray, use: np.ndarray, use_x: np.ndarray,
           ties: np.ndarray, start: np.ndarray, p: SelfCalParams) -> np.ndarray:
    """The correction to add to ``start`` (what was already applied): robust least squares on the points ``use`` and
    the crossings ``use_x``, ``start`` + it tied to 0. A laser none of them is on keeps its ``start``."""
    _, inv, n = np.unique(c.lines[use], return_inverse=True, return_counts=True)
    use_x = use_x & np.isfinite(gap)
    A, e = np.vstack([J[use], Jg[use_x]]), np.r_[c.error[use], gap[use_x]]
    w0 = np.r_[1.0 / (n[inv] * p.lines_alike * p.line_sigma_px ** 2),  # each line of a picture counts once
               np.full(int(use_x.sum()), 1.0 / (p.crossings_alike * p.cross_sigma_mm ** 2))]
    far = np.r_[np.full(int(use.sum()), 0.3), np.full(int(use_x.sum()), 0.5)]  # beyond this (px, mm) it counts less
    prior = 1.0 / ties ** 2
    pull = prior * start
    for k in range(3, A.shape[1], 3):
        if not A[:, k: k + 3].any():
            pull[k: k + 3] = 0.0
    w, sol = np.ones(len(e)), np.zeros(A.shape[1])
    for _ in range(15):
        Aw = A * (w0 * w)[:, None]
        sol = np.linalg.solve(A.T @ Aw + np.diag(prior), Aw.T @ e - pull)
        w = 1.0 / (1.0 + ((e - A @ sol) / far) ** 2)
    return sol


def _typical(x: np.ndarray) -> float:
    return _robust(x[np.isfinite(x)])


def fit_corrections(c: Closures, planes: dict[str, LaserPlane], params: SelfCalParams | None = None
                    ) -> tuple[np.ndarray, dict]:
    """``(correction vector, {"judged_before_px", "judged_after_px", "gap_before_mm", "gap_after_mm",
    "gaps_narrower"})`` (the last: the share of the crossings whose gap narrows) from the
    closures ``c``: the vector (:func:`_jacobian`'s unknowns) fitted on everything, and the typical error of a whole
    line and the typical gap at a crossing on the blocks of time a fit on the other blocks never saw, without and
    with that fit (both halves judged by each other)."""
    p = params or SelfCalParams()
    piv = _pivots(c)
    J, ties = _jacobian(c, planes, piv), _ties(c, p)
    gap, Jg = _gaps(c, planes, piv)
    zero = np.zeros(J.shape[1])
    t0 = c.t.min()
    odd = ((c.t - t0) / p.block_s).astype(int) % 2 == 1
    odd_x = np.floor((c.cross[:, 0] - t0) / p.block_s).astype(int) % 2 == 1
    left, left_x = np.full(len(c), np.nan), np.full(len(gap), np.nan)
    for half, half_x in ((odd, odd_x), (~odd, ~odd_x)):
        if half.any() and (~half).any():
            v = _solve(c, J, gap, Jg, ~half, ~half_x, ties, zero, p)
            left[half] = c.error[half] - J[half] @ v
            left_x[half_x] = gap[half_x] - Jg[half_x] @ v
    ok = np.isfinite(left)
    sub = replace(c, **{k: getattr(c, k)[ok] for k in ("frame", "t", "laser", "level", "P", "x", "y", "slope", "error")})
    seen = np.isfinite(left_x)
    narrower = float(np.mean(np.abs(left_x[seen]) < np.abs(gap[seen]))) if seen.any() else float("nan")
    every, every_x = np.ones(len(c), dtype=bool), np.ones(len(gap), dtype=bool)
    return _solve(c, J, gap, Jg, every, every_x, ties, zero, p), {
        "judged_before_px": _line_error(sub, sub.error), "judged_after_px": _line_error(sub, left[ok]),
        "gap_before_mm": _typical(gap[seen]), "gap_after_mm": _typical(left_x), "gaps_narrower": narrower}


def apply_corrections(calib: ScannerCalibration, names: Sequence[str], pivots: dict[int, np.ndarray], v: np.ndarray
                      ) -> ScannerCalibration:
    """``calib`` with the corrections ``v`` of the lasers ``names`` (the right camera's rectifying turn, the sheets)."""
    st = calib.stereo
    stereo = StereoCalibration.from_dict({**st.to_dict(), "R2": (so3_exp(v[:3]) @ np.asarray(st.R2)).tolist()})
    lasers = dict(calib.lasers)
    for i, name in enumerate(names):
        if i not in pivots:
            continue
        pl, (a, b, shift) = lasers[name], v[3 + 3 * i: 6 + 3 * i]
        dn = np.array([a, b]) @ _tilt_axes(pl.normal)
        lasers[name] = LaserPlane(pl.name, pl.normal + dn, pl.d + shift - float(dn @ pivots[i]), pl.rms, pl.n_points)
    return replace(calib, stereo=stereo, lasers=lasers)


def _summary(c: Closures, v: np.ndarray) -> dict:
    """The corrections in words a person can check: px and degrees of the camera, mm and degrees of each sheet."""
    used = set(np.unique(c.laser).tolist())
    return {"camera_turn_deg": [round(float(x), 4) for x in np.degrees(v[:3])],
            "camera_across_px": round(float(-v[1] * c.f), 2), "camera_up_down_px": round(float(v[0] * c.f), 2),
            "sheets": {n: {"shift_mm": round(float(v[5 + 3 * i]), 3),
                           "tilt_deg": round(float(np.degrees(np.hypot(*v[3 + 3 * i: 5 + 3 * i]))), 3)}
                       for i, n in enumerate(c.names) if i in used}}


def self_calibrate(reader: Any, calib: ScannerCalibration, params: SelfCalParams | None = None,
                   cancelled: Callable[[], bool] | None = None, progress: Progress | None = None
                   ) -> tuple[ScannerCalibration, dict]:
    """``(calibration to process this recording with, report)`` (module docstring).

    The calibration is ``calib`` itself (the same object) when nothing was mended: ``report["used"]`` False and
    ``report["reason"]`` says why. Otherwise ``report`` holds what the lines asked for (``corrections``) and the
    typical error of a whole line before and after (``line_error_px``), and on the time kept aside (``judged_px``).
    """
    p = params or SelfCalParams()
    rep: dict = {"used": False, "reason": None, "params": asdict(p)}

    def say(k: int) -> Callable[[float], None] | None:
        if progress is None:
            return None
        return lambda x: progress((k + x) / (p.rounds + 1), "checking the calibration against the laser lines")

    c0 = line_closures(reader, calib, p, cancelled, say(0))
    rep.update(lines=c0.n_lines(), points=len(c0), lasers=list(c0.names))
    if rep["lines"] < p.min_lines:
        rep["reason"] = f"too few laser lines seen by both cameras ({rep['lines']}, {p.min_lines} needed)"
        return calib, rep
    v, judged = fit_corrections(c0, calib.lasers, p)
    before, after = judged["judged_before_px"], judged["judged_after_px"]
    rep["judged_px"] = {"before": round(before, 3), "after": round(after, 3)}
    rep["crossings"] = len(c0.cross)
    if len(c0.cross):
        rep["judged_gap_mm"] = {"before": round(judged["gap_before_mm"], 3), "after": round(judged["gap_after_mm"], 3),
                                "narrower": round(judged["gaps_narrower"], 3)}
    if not np.isfinite(after):
        rep["judged_px"] = None
        rep["reason"] = "the scan is too short to check a mended calibration on a part it was not fitted to"
        return calib, rep
    if not ( before - after >= max(p.min_gain * before, p.min_gain_px)):
        rep["reason"] = f"the calibration fits this scan as well as a mended one would ({before:.2f} px, {after:.2f} px)"
        return calib, rep
    if len(c0.cross) >= p.min_crossings and not (judged["gap_after_mm"] <= judged["gap_before_mm"]
                                                 and judged["gaps_narrower"] >= 0.5):
        rep["reason"] = ("a mended calibration would move the lasers apart where they cross "
                         f"({judged['gap_before_mm']:.2f} mm, {judged['gap_after_mm']:.2f} mm)")
        return calib, rep
    piv, names = _pivots(c0), c0.names
    out = apply_corrections(calib, names, piv, v)
    c = line_closures(reader, out, p, cancelled, say(1))
    for k in range(1, p.rounds):
        if c.names != names or not set(np.unique(c.laser)) <= set(piv) or c.n_lines() < p.min_lines:
            break
        gap, Jg = _gaps(c, out.lasers, piv)
        v = v + _solve(c, _jacobian(c, out.lasers, piv), gap, Jg, np.ones(len(c), dtype=bool),
                       np.ones(len(gap), dtype=bool), _ties(c, p), v, p)
        out = apply_corrections(calib, names, piv, v)
        c = line_closures(reader, out, p, cancelled, say(k + 1))
    b, a = _line_error(c0, c0.error), _line_error(c, c.error)
    rep["line_error_px"] = {"before": round(b, 3), "after": round(a, 3)}
    rep["lines_after"], rep["points_after"] = c.n_lines(), len(c)
    rep["corrections"] = _summary(c0, v)
    if not (np.isfinite(a) and b - a >= max(p.min_gain * b, p.min_gain_px)):  # measured again: it must really hold
        rep["reason"] = f"the mended calibration did not close the lines better when measured again ({b:.2f} px, {a:.2f} px)"
        return calib, rep
    out = replace(out, id=uuid.uuid4().hex, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  steps=copy.deepcopy(calib.steps))
    rep["used"], rep["stored_id"] = True, calib.id
    log.info("calibration mended from the scan's laser lines: %.2f -> %.2f px (%d lines), %s", b, a, rep["lines"],
             rep["corrections"])
    return out, rep


def scan_calibration(report: dict | None, recording: str | Path) -> ScannerCalibration | None:
    """The calibration a scan was made with: the mended one its ``report.json`` carries
    (``report["self_calibration"]["calibration"]``, :func:`ohs.app.process.process_recording`), else the recording's
    own ``calibration.json``, else None. Whatever reads a made scan's pictures at its mesh's place must use this one."""
    block = (report or {}).get("self_calibration") if isinstance(report, dict) else None
    if isinstance(block, dict) and block.get("used") and isinstance(block.get("calibration"), dict):
        return ScannerCalibration.from_dict(block["calibration"])
    f = Path(recording) / "calibration.json"
    return ScannerCalibration.load(f) if f.is_file() else None


def _laser_words(name: str) -> str:
    """A laser's name as the app shows it ("Horizontal 2" for ``horizontal_2``): the mapping of the app's chips
    (``ohs.server.calibration._chip``), kept here so that the engine does not import the server."""
    from ohs.vision.laser import line_family  # noqa: PLC0415

    fam = line_family(name)
    rest = name[len(fam) + 1:].replace("_", " ")
    return fam.capitalize() + (f" {rest}" if rest else "")


def _sheet_words(block: dict) -> str | None:
    """The sheets the scan replaced from its own pictures (:mod:`ohs.calib.sheetfit`), in one sentence, or None."""
    sc = block.get("sheet_check")
    names = sc.get("replaced") if isinstance(sc, dict) else None
    if not names:
        return None
    floor = float(SelfCalParams.sheet_min_shift_mm)
    parts = []
    for k, n in enumerate(names):
        s = sc["sheets"][n]
        mm = f" and {abs(s['shift_mm']):.1f} mm" if abs(s["shift_mm"]) >= floor else ""
        parts.append(f"the {_laser_words(n)} laser{' was' if k == 0 else ''} {s['turn_deg']:.1f} degrees{mm} off")
    said = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return (said[0].upper() + said[1:] + "; this scan was corrected from its own pictures. Run the Lasers step in "
            "Setup again")


def mended_words(report: dict | None) -> str | None:
    """What the scan did to its calibration, in a sentence or two for a person, or None when it did nothing."""
    block = (report or {}).get("self_calibration") if isinstance(report, dict) else None
    if not (isinstance(block, dict) and block.get("used")):
        return None
    px = block.get("line_error_px") if block.get("lines_mended", True) else None
    lines = (f"The calibration was corrected from the laser lines: they were {px['before']:.1f} pixels off between the "
             f"cameras, now {px['after']:.1f}") if isinstance(px, dict) else None
    said = [w for w in (lines, _sheet_words(block)) if w]
    return ". ".join(said) if said else None
