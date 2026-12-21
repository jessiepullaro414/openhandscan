"""A scan checks each laser sheet against its own stereo depth beside the line (``SelfCalParams.sheet_check``).

**What goes wrong.** A laser point is one camera's ray through a line pixel, cut with that laser's calibrated sheet. A
sheet that is turned against the one the scan sees puts its points off the surface, most at the sides of the picture
(on the owner's piston scan of 2026-12-19 two level sheets were turned by 2 and 4.2 degrees: a median 2 to 2.6 mm off
the surface, up to 50 mm at the image sides). The tied mending (:mod:`ohs.calib.selfcal`) cannot see it: its crossings
sit where the wrong and the true sheet agree, and its tilt is tied to 0.11 degrees. The second camera's check cannot see
a depth error on a level line either.

**What is checked.** On frames spread over the scan, with the calibration as mended so far: dense depth from the pass's
matcher (its backend and settings, the processor's flip average included where the pass turns it on; not the near
search, which only adds depth nearer than the ordinary matcher's limit: the ordinary depth is the same, and points too
near for it are simply not used here), the laser lines with the engine's own extraction and labels, and for each line
pixel the dense depth just off the line (above and below a level line, beside an upright one: :data:`BESIDE_PX`, where
the matcher has the surface's texture, not the line). Those points lie on the sheet where the laser really is. Per sheet
a robust free fit of the plane (shift and tilt) through them.

**Three explanations, judged on frames a fit did not see** (fitted on every other frame, judged on the ones between,
both ways), by the distance (mm) from each stereo point to a sheet: A the sheet as it is; B the sheet as it is with the
stereo depth off by one sideways angle of the cameras and one depth scale (a disparity error ``c (1 + x^2) + k disp``,
``x`` the right picture's normalised place, ``c`` and ``k`` the sizes that best bring the depth onto the sheet: the most
generous form of "the depth is off, the sheet is right"); C the fitted sheet. ``c (1 + x^2)`` is the exact first order of
a turn of the right camera about the vertical; a turn of the left one changes the lasers in frame C too and has the form
``(1 + x_l^2)``, which differs from it by ``B / Z`` only, so B still explains it nearly. A sheet turned about its pointing
direction leaves a gap that changes along its line, which no such error explains; a sheet only shifted or pitched over a
narrow range of depth may be explained by it, and then the sheet stays and the report says the two cannot be told apart.

**When a sheet is replaced** (all of it, else it stays exactly as it was; :func:`check_sheets`' report says why): the
fit is no more than :data:`MAX_TURN_DEG` and :data:`MAX_SHIFT_MM` from the sheet (else it is not this laser's line),
is not another laser's sheet (nearer to it than to its own, in turn and shift together), is well founded (frames,
points, the tilt pinned down by the spread of the points over the sheet), is steady (fits on the first and the second half of the scan agree), is larger than a floor (below it the lasers stay independent of the
stereo depth, which Refine with lasers corrects with them), and C is clearly better than A and than B. The pixels
are labelled again for a second fit with the fits that are not another laser's line, within the cap and beyond the
floor (not only with those that pass every rule: a sheet far off first gets only the pixels where it nearly agrees with
the true one, too few and too alike to pass); every rule is then judged on the second fit. A sheet left out because
it passes too near the camera that would measure it is fitted too, and measures again if its fitted
sheet can. No sheet and no point is dropped by this.

**A starved sheet** (:func:`starved_sheets`): the scan's own labels (its tolerance, without the dense-depth check) give
it fewer than ``sheet_starved_share`` of the line pixels of its family that go to no laser, with at least
``sheet_min_points`` of those (the piston of 2026-12-19: ``vertical`` 61 of 24,416), while another sheet of the family
is not starved (when all are, the fault is not one sheet's: the stereo depth or the whole calibration may be off, and
the depth beside the line decides as for any sheet). Its own line is then labelled to no
sheet, so the depth beside the line may hold no fit of it (the few pixels it gets are another line's). For an upright
family the line is found in both pictures instead: each left segment that went to no laser paired with each right
segment on the rows they share (:func:`_pair_candidates`), and the sheet on which the most left segments have a partner,
each counted once, searched only within the caps of the stored sheet (:func:`_pair_fit`: where two lines of the family
cross, a left line paired with the other's right one lies near a sheet through the line where the two sheets meet, far
from either). That sheet labels the pixels again (if the depth beside the line has no fit of its own), and the sheet is
judged as any (:func:`_decide_starved`) with B taken for the whole family, plus its line pixels passing the second
camera's check with the fitted sheet on frames the fit did not see. A level line cannot be paired by row: a starved
level sheet is left as it is. With one sheet in a family (a two-laser scanner, or the other laser of the family not
lit: then both are starved) this way cannot run, since no other sheet shows that the stereo depth is right; the old
path decides, and the report says so. The search window is the general cap (:data:`MAX_TURN_DEG`,
:data:`MAX_SHIFT_MM`): on a scanner whose two sheets of a family are less than about 20 degrees apart, the false cross
sheet could fall inside it (this scanner's upright sheets are 39 to 40 degrees apart). Where nothing is starved only the count runs, and the result is as before.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from ohs.types import LaserPlane, ScannerCalibration

__all__ = ["BESIDE_PX", "MAX_SHIFT_MM", "MAX_TURN_DEG", "check_sheets", "fit_sheet", "sheet_change", "stereo_offset"]

log = logging.getLogger("ohs.calib.sheetfit")

#: how far off the line the dense depth is read (px at 1280 px width): on the line the matcher sees the line itself
BESIDE_PX = (6.0, 9.0)
#: a fit turned further from the calibrated sheet is not checked: its pixels are not this laser's line (a laser this far
#: off would not have its pixels labelled to it); the faults seen on real scans were 1.6 to 4.4 degrees
MAX_TURN_DEG = 10.0
MAX_SHIFT_MM = 10.0  # the same for a shift: a fit further from the sheet is not this laser's line
#: a fit this close to another laser's sheet (as given or as fitted from more points) is that laser's line
OTHER_TURN_DEG, OTHER_SHIFT_MM = 3.0, 5.0


def _beside(depth: np.ndarray, uv: np.ndarray, upright: bool, offs: tuple[int, ...]) -> np.ndarray:
    """The dense depth (mm) just off the line at each line pixel ``uv``: the median of the samples ``offs`` px to both
    sides across the line (left and right of an upright line, above and below a level one); NaN where none has one."""
    h, w = depth.shape[:2]
    ui, vi = np.rint(uv[:, 0]).astype(np.int64), np.rint(uv[:, 1]).astype(np.int64)
    rows = []
    for o in offs:
        for s in (-o, o):
            uu, vv = (ui + s, vi) if upright else (ui, vi + s)
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            d = np.full(len(uv), np.nan)
            d[inside] = depth[vv[inside], uu[inside]]
            rows.append(d)
    S = np.array(rows)
    S[~(S > 0)] = np.nan
    out = np.full(len(uv), np.nan)
    seen = np.isfinite(S).any(axis=0)
    if seen.any():
        out[seen] = np.nanmedian(S[:, seen], axis=0)
    return out


def _rays(uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    from ohs.geometry import pixels_to_rays  # noqa: PLC0415

    return pixels_to_rays(uv, K)


def _dist(X: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Distance (mm) of the points ``X`` from the sheet ``n . X + d = 0``; inf for a point that is not finite."""
    s = float(np.linalg.norm(n))
    out = np.abs(X @ (np.asarray(n, dtype=np.float64) / s) + float(d) / s)
    return np.where(np.isfinite(out), out, np.inf)


def _offset_depth(ray: np.ndarray, dz: np.ndarray, c: float | np.ndarray, fB: float, B: float,
                  k: float | np.ndarray = 0.0) -> np.ndarray:
    """The depth beside the line with the disparity less ``c (1 + x_r^2) + k disp`` px (``x_r``: the point's normalised
    place in the right picture): what one sideways angle error of the cameras (``c``) and one scale error of the depth
    (``k``: a baseline or focal length off by about ``-k``) add. ``c`` and ``k`` may be arrays of one shape: the result
    then has that shape in front. NaN where nothing is left."""
    xr = ray[:, 0] - B / dz
    disp = fB / dz
    c, k = np.asarray(c, dtype=np.float64), np.asarray(k, dtype=np.float64)
    shape = np.broadcast(c, k).shape
    disp2 = (np.multiply.outer(1.0 - np.broadcast_to(k, shape), disp)
             - np.multiply.outer(np.broadcast_to(c, shape), 1.0 + xr * xr))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(disp2 > 0, fB / disp2, np.nan)


#: the share of :func:`check_sheets`' progress the pictures take (the starved sheets' judge the rest)
SAMPLES_SHARE = 0.9
MAX_SCALE = 0.15  # the depth scale error B may take (a baseline or focal length off by up to 15 %)


def stereo_offset(ray: np.ndarray, dz: np.ndarray, plane: LaserPlane, fB: float, B: float,
                  max_points: int = 4000) -> tuple[float, float]:
    """``(c, k)``: the disparity error ``c (1 + x_r^2) + k disp`` (:func:`_offset_depth`; ``c`` px at the picture's
    middle, between -20 and 20; ``k`` a scale, within :data:`MAX_SCALE`) that best brings the stereo points
    ``ray * dz`` onto ``plane`` (least median distance). A coarse grid, then two finer ones around its best."""
    if not len(dz):
        return 0.0, 0.0
    step = max(1, int(np.ceil(len(dz) / max_points)))
    r, z = ray[::step], dz[::step]
    n, d = np.asarray(plane.normal, dtype=np.float64), float(plane.d)
    rn = (r @ n) / float(np.linalg.norm(n))
    dn = d / float(np.linalg.norm(n))

    def best(cs: np.ndarray, ks: np.ndarray) -> tuple[float, float]:
        C, Kk = np.meshgrid(cs, ks, indexing="ij")
        C, Kk = C.ravel(), Kk.ravel()
        med = np.empty(len(C))
        for a in range(0, len(C), 256):  # in blocks: a few MB at a time
            Z = _offset_depth(r, z, C[a:a + 256], fB, B, Kk[a:a + 256])
            D = np.abs(rn[None, :] * Z + dn)
            with np.errstate(all="ignore"):
                med[a:a + 256] = np.nanmedian(np.where(np.isfinite(D), D, np.nan), axis=1)
        med = np.where(np.isfinite(med), med, np.inf)
        i = int(np.argmin(med))
        return float(C[i]), float(Kk[i])

    c, k = best(np.arange(-20.0, 20.0001, 0.25), np.arange(-MAX_SCALE, MAX_SCALE + 1e-9, 0.01))
    c, k = best(np.arange(c - 0.3, c + 0.30001, 0.05), np.clip(np.arange(k - 0.012, k + 0.01201, 0.002),
                                                                -MAX_SCALE, MAX_SCALE))
    c, k = best(np.arange(c - 0.05, c + 0.05001, 0.005), np.clip(np.arange(k - 0.002, k + 0.00201, 0.0004),
                                                                  -MAX_SCALE, MAX_SCALE))
    return c, k


def fit_sheet(X: np.ndarray, inlier_mm: float, seed: int = 0) -> tuple[np.ndarray, float, np.ndarray] | None:
    """``(normal, d, inliers)`` of a robust plane through the points ``X`` (N, 3): the best of random three-point
    planes by the count within ``inlier_mm``, then least squares on those within it (four rounds). None with too few
    points. The same points give the same plane (a fixed ``seed``)."""
    if len(X) < 30:
        return None
    rng = np.random.default_rng(seed)
    best, most = None, -1
    for _ in range(300):
        s = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n = n / nn
        c = int((np.abs(X @ n - n @ s[0]) < inlier_mm).sum())
        if c > most:
            best, most = (n, -float(n @ s[0])), c
    if best is None:
        return None
    n, d = best
    inl = np.abs(X @ n + d) < inlier_mm
    for _ in range(4):
        if inl.sum() < 30:
            return None
        c = X[inl].mean(axis=0)
        n = np.linalg.eigh(np.cov((X[inl] - c).T))[1][:, 0]
        d = -float(n @ c)
        inl = np.abs(X @ n + d) < inlier_mm
    return n, d, inl


def sheet_change(old: LaserPlane, n: np.ndarray, d: float, at: np.ndarray) -> tuple[float, float]:
    """``(turn in degrees, shift in mm)`` from the sheet ``old`` to the sheet ``n . X + d = 0``: the angle between
    them, and how far the new sheet lies from the old one at ``at`` (the middle of the points; + = along ``old``'s
    normal)."""
    n0 = np.asarray(old.normal, dtype=np.float64)
    s0 = float(np.linalg.norm(n0))
    n0, d0 = n0 / s0, float(old.d) / s0
    n = np.asarray(n, dtype=np.float64)
    s = float(np.linalg.norm(n))
    n, d = n / s, float(d) / s
    if n @ n0 < 0:
        n, d = -n, -d
    turn = float(np.degrees(np.arccos(np.clip(n @ n0, -1.0, 1.0))))
    # the point of the new sheet nearest ``at`` along the old normal, measured from the old sheet
    on_new = at - (float(n @ at) + d) / float(n @ n0) * n0
    return turn, float(n0 @ on_new + d0)


def _tilt_sd_deg(X: np.ndarray, n: np.ndarray, frames: int) -> float:
    """How well the points ``X`` (a fit's inliers) pin down the sheet's tilt (one standard deviation, degrees): the
    scatter across the sheet over the spread along its narrower direction, with each frame counted as one measurement
    (the points of one line are not independent)."""
    c = X.mean(axis=0)
    r = (X - c) @ n
    w, v = np.linalg.eigh(np.cov((X - c).T))
    narrow = float(np.sqrt(max(w[1], 1e-12)))  # w[0] is across the sheet, w[1] its narrower spread within it
    return float(np.degrees(np.sqrt(np.mean(r ** 2)) / (narrow * np.sqrt(max(frames, 1)))))


def _samples(reader: Any, calib: ScannerCalibration, pipeline: Any, p: Any, cancelled: Callable[[], bool] | None,
             progress: Callable[[float], None] | None) -> tuple[dict, dict]:
    """``(context, per frame {family: (uv, uv_r, beside)})``: the lines in both pictures and the dense depth beside
    each left line pixel, on up to ``p.sheet_frames`` lit pictures spread over the recording. The matcher is released
    (its graphics card buffers too) before this returns, so none is alive when the pass makes its own."""
    from ohs.app.pipeline import (CPU_DEFAULTS_MIN_SCALE, PipelineParams, default_depth_params,  # noqa: PLC0415
                                  default_laser_params, effective_scale)
    from ohs.vision.depth import DepthEstimator  # noqa: PLC0415
    from ohs.vision.laser import extract_laser_lines, is_line_name, lines_per_family  # noqa: PLC0415
    from ohs.vision.rectify import Rectifier  # noqa: PLC0415

    pp = pipeline if pipeline is not None else PipelineParams()
    rect = Rectifier(calib.stereo, pp.scale)
    s_eff = effective_scale(rect.image_size[0])
    dp = pp.depth if pp.depth is not None else default_depth_params(s_eff)
    lp = pp.laser if pp.laser is not None else default_laser_params(s_eff)
    planes = {n: pl for n, pl in (calib.lasers or {}).items() if is_line_name(n)}
    if planes and lines_per_family(planes) != lp.lines_per_family:
        lp = replace(lp, lines_per_family=lines_per_family(planes))
    offs = tuple(sorted({max(2, int(round(o * rect.image_size[0] / 1280.0))) for o in BESIDE_PX}))
    lit = np.flatnonzero(~np.isin(reader.kinds(), ("dots", "dark", "mixed"))) if len(reader) else np.zeros(0, int)
    if len(lit) > p.sheet_frames:
        lit = lit[np.unique(np.linspace(0, len(lit) - 1, p.sheet_frames).round().astype(int))]
    est = DepthEstimator(rect.K, rect.baseline, dp)
    if dp.flip_average is None:  # what the pass resolves it to (FramePipeline: on for the processor at full size)
        est.params = replace(dp, flip_average=est.backend == "cpu" and s_eff >= CPU_DEFAULTS_MIN_SCALE)
    backend, flip = est.backend, bool(est.params.flip_average)
    out: dict[int, dict] = {}
    segs: dict[int, dict] = {}  # the lines' segment labels in both pictures (the starved sheets' pairing)
    try:
        for k, pos in enumerate(lit):
            if cancelled is not None and cancelled():
                raise InterruptedError("cancelled")
            fr = reader.frame(int(pos))
            left, right = rect.rectify(fr.left, fr.right)
            ll, lr = extract_laser_lines(left, lp), extract_laser_lines(right, lp)
            depth = est.compute(left, right)
            got = {}
            for fam in ("vertical", "horizontal"):
                uv, uv_r = ll.get(fam), lr.get(fam)
                if len(uv) >= 20:
                    got[fam] = (uv, uv_r, _beside(depth, uv, fam == "vertical", offs))
                    segs.setdefault(int(pos), {})[fam] = (ll.segments(fam), lr.segments(fam))
            out[int(pos)] = got
            if progress is not None:
                progress((k + 1) / len(lit))
    finally:
        est.close()
        est._gpu = None  # the card matcher's buffers go with it, not when the estimator happens to be collected
        del est
        gc.collect()
    ctx = {"K": rect.K, "B": float(rect.baseline), "lp": lp, "planes": planes, "width": int(rect.image_size[0]),
           "backend": backend, "flip_average": flip, "segs": segs}
    return ctx, out


def _labels(samples: dict, planes: dict[str, LaserPlane], ctx: dict, p: Any, engine: bool = False) -> dict:
    """``{frame: {family: label}}``: which sheet each left line pixel is on, by the engine's own rule
    (:func:`ohs.vision.laser.assign_planes` with the right picture; the tolerance of the tied mending, so that a line
    far off is still taken for its sheet), the sheets that cannot measure taking part as in a scan. ``engine``: with the
    scan's own tolerance instead (what the pass gives each laser, without its dense-depth check)."""
    from ohs.vision.laser import assign_planes, measuring_planes, plane_family  # noqa: PLC0415

    lp = ctx["lp"] if engine else replace(ctx["lp"], stereo_tol_px=max(float(p.assign_tol_px),
                                                                        float(ctx["lp"].stereo_tol_px)))
    _, left_out = measuring_planes(planes, ctx["B"], lp, right_image=bool(lp.stereo_check))
    fams = {fam: [m for m in planes if plane_family(planes[m]) == fam] for fam in ("vertical", "horizontal")}
    out: dict[int, dict] = {}
    for f, got in samples.items():
        out[f] = {}
        for fam, (uv, uv_r, _) in got.items():
            members = fams[fam]
            if not members or len(uv_r) < 20:
                continue
            label = assign_planes(uv, [planes[m] for m in members], ctx["K"], ctx["B"], lp, uv_r,
                                  skip=[i for i, m in enumerate(members) if m in left_out], names=members)[1]
            out[f][fam] = np.array([members[i] if i >= 0 else "" for i in label], dtype=object)
    return out


def _points(samples: dict, labels: dict, name: str, fam: str, K: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """``(rays, depth beside, frame)`` of the pixels labelled ``name`` that have a depth beside them."""
    R, Z, F = [], [], []
    for f, got in samples.items():
        if fam not in got or fam not in labels.get(f, {}):
            continue
        uv, _, dz = got[fam]
        m = (labels[f][fam] == name) & np.isfinite(dz)
        if m.any():
            R.append(_rays(uv[m], K))
            Z.append(dz[m])
            F.append(np.full(int(m.sum()), f))
    if not R:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    return np.vstack(R), np.concatenate(Z), np.concatenate(F)


def _fit(ray: np.ndarray, dz: np.ndarray, frame: np.ndarray, inlier_mm: float, max_points: int
         ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """``(normal, d, inlier points, their frames)`` of :func:`fit_sheet` on the points ``ray * dz``."""
    if not len(dz):
        return None
    step = max(1, int(np.ceil(len(dz) / max_points)))
    X, fr = (ray * dz[:, None])[::step], frame[::step]
    got = fit_sheet(X, inlier_mm)
    if got is None:
        return None
    n, d, inl = got
    return n, d, X[inl], fr[inl]


def _better(after: float, before: float, p: Any, margin_mm: float | None = None) -> bool:
    return bool(np.isfinite(after) and np.isfinite(before) and after <= p.sheet_gain * before
                and before - after >= (p.sheet_gain_mm if margin_mm is None else margin_mm))


def other_line(name: str, got: tuple, planes: dict[str, LaserPlane], every: dict) -> str | None:
    """Another laser whose sheet (as given, or as fitted from more points) the fit ``got`` = ``(normal, d, inliers,
    ...)`` of ``name`` is: its pixels were that laser's line (a line that is hardly in view takes the pixels of its
    neighbour). Only when the fit is within :data:`OTHER_TURN_DEG` and :data:`OTHER_SHIFT_MM` of it and nearer to it
    than to this laser's own sheet, turn and shift taken together (each over its own limit, the larger counts).
    ``every``: ``{laser: (..., fit or None)}`` as ``check_sheets`` keeps it."""
    at = got[2].mean(axis=0)

    def far(q: LaserPlane) -> float:
        t, sh = sheet_change(q, got[0], got[1], at)
        return max(t / OTHER_TURN_DEG, abs(sh) / OTHER_SHIFT_MM)

    own = far(planes[name])
    for other, pl in planes.items():
        if other == name:
            continue
        theirs = [pl]
        g = every[other][3]
        if g is not None and len(g[2]) > len(got[2]):
            theirs.append(LaserPlane(other, g[0], g[1]))
        if any(far(q) < min(1.0, own) for q in theirs):
            return other
    return None


# --------------------------------------------------------------------------- starved sheets: the line in both pictures


def starved_sheets(labels: dict, planes: dict[str, LaserPlane], p: Any) -> dict[str, dict]:
    """``{laser: {"labelled", "unlabelled"}}`` for each sheet that the scan's own labels (``labels``, with the engine's
    tolerance) give far fewer pixels than its family leaves to no laser: fewer than ``p.sheet_starved_share`` of them,
    with at least ``p.sheet_min_points`` left over. Such a sheet cannot be fitted from the depth beside its line (it gets
    hardly any line), only from the line itself."""
    from ohs.vision.laser import plane_family  # noqa: PLC0415

    count: dict[str, int] = {n: 0 for n in planes}
    none: dict[str, int] = {}
    for got in labels.values():
        for fam, lab in got.items():
            none[fam] = none.get(fam, 0) + int((lab == "").sum())
            for n in planes:
                if plane_family(planes[n]) == fam:
                    count[n] += int((lab == n).sum())
    out = {}
    for n, pl in planes.items():
        left = none.get(plane_family(pl), 0)
        if left >= p.sheet_min_points and count[n] < p.sheet_starved_share * left:
            out[n] = {"labelled": count[n], "unlabelled": left}
    return out


def _pair_candidates(samples: dict, segs: dict, labels: dict, fam: str, ctx: dict, frames: Any) -> list[dict]:
    """Each left segment of ``fam`` whose pixels mostly went to no laser, paired with each right segment on the rows
    they share (an upright line has one point per row in each picture): ``{frame, left, right, X}`` with ``X`` the
    points by their disparity (frame C), within the scan's depth range. A segment is on one line; which right segment
    is its own is left to :func:`_pair_fit` (the one whose points lie on one sheet with the other frames')."""
    K, B, lp = ctx["K"], ctx["B"], ctx["lp"]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    min_rows = max(15, int(round(30 * ctx["width"] / 1280.0)))
    out = []
    for f in frames:
        got, sg, lab = samples.get(f, {}).get(fam), segs.get(f, {}).get(fam), labels.get(f, {}).get(fam)
        if got is None or sg is None or lab is None:
            continue
        uv, uv_r, _ = got
        sl, sr = sg
        for a in np.unique(sl):
            ml = sl == a
            if (lab[ml] == "").mean() < 0.5:
                continue
            rl, il = np.unique(np.rint(uv[ml, 1]).astype(np.int64), return_index=True)
            ul = uv[ml, 0][il]
            for b in np.unique(sr):
                mr = sr == b
                rr, ir = np.unique(np.rint(uv_r[mr, 1]).astype(np.int64), return_index=True)
                rows, ja, jb = np.intersect1d(rl, rr, return_indices=True)
                if len(rows) < min_rows:
                    continue
                disp = ul[ja] - uv_r[mr, 0][ir][jb]
                if (disp <= 0).any():
                    continue
                Z = fx * B / disp
                keep = (Z >= lp.min_depth_mm) & (Z <= lp.max_depth_mm)
                if keep.sum() < min_rows:
                    continue
                Z, u, v = Z[keep], ul[ja][keep], rows[keep].astype(np.float64)
                out.append({"frame": int(f), "left": int(a), "right": int(b),
                            "X": np.stack([(u - cx) * Z / fx, (v - cy) * Z / fy, Z], axis=1)})
    return out


def _pair_fit(cands: list[dict], inlier_mm: float, near: LaserPlane, seed: int = 0, tries: int = 1000
              ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """``(normal, d, inlier points, their frames)``: the sheet on which the most left segments have a right partner,
    each left segment counted once (by its best partner), from three points of two segments of different frames
    (a segment's own points lie on a line: a pairing alone shows no sheet; a wrong pairing is on no sheet that the
    other frames share). Then each left segment keeps its best partner (more than half its points on the sheet; a right
    segment of a frame goes to one left segment), and :func:`fit_sheet` on their points. None without such a sheet.
    Only sheets within :data:`MAX_TURN_DEG` and :data:`MAX_SHIFT_MM` of ``near`` (the laser's calibrated sheet) are
    tried: where two lines of one family cross, a left line paired with the other line's right one lies near a sheet
    too (through the line where the two sheets meet), and that one gathers both lines' segments; it is far from either
    laser's sheet."""
    if len(cands) < 2 or len({c["frame"] for c in cands}) < 2:
        return None
    rng = np.random.default_rng(seed)
    groups = sorted({(c["frame"], c["left"]) for c in cands})
    gi = {g: i for i, g in enumerate(groups)}
    sub = [c["X"][np.unique(np.linspace(0, len(c["X"]) - 1, 60).round().astype(int))] for c in cands]
    Xs = np.vstack(sub)
    cid = np.concatenate([np.full(len(x), i) for i, x in enumerate(sub)])
    grp = np.array([gi[(c["frame"], c["left"])] for c in cands])
    size = np.array([len(x) for x in sub])
    frames = np.array([c["frame"] for c in cands])
    best, most = None, -1
    for _ in range(tries):
        i = int(rng.integers(len(cands)))
        others = np.flatnonzero(frames != frames[i])
        j = int(others[rng.integers(len(others))])
        a, b = sub[i][rng.choice(len(sub[i]), 2, replace=False)]
        c = sub[j][rng.integers(len(sub[j]))]
        n = np.cross(b - a, c - a)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n = n / nn
        turn, shift = sheet_change(near, n, -float(n @ a), (a + b + c) / 3.0)
        if turn > MAX_TURN_DEG or abs(shift) > MAX_SHIFT_MM:
            continue
        cnt = np.bincount(cid[np.abs(Xs @ n - n @ a) < inlier_mm], minlength=len(cands))
        score = np.zeros(len(groups))
        np.maximum.at(score, grp, cnt)
        if score.sum() > most:
            best, most = (n, -float(n @ a), cnt), float(score.sum())
    if best is None:
        return None
    n, d, cnt = best
    share = cnt / size
    chosen: dict[tuple, int] = {}  # (frame, left) -> candidate
    for k in np.argsort(-cnt, kind="stable"):
        g = (cands[k]["frame"], cands[k]["left"])
        if share[k] <= 0.5 or g in chosen:
            continue
        if any(cands[q]["frame"] == cands[k]["frame"] and cands[q]["right"] == cands[k]["right"] for q in chosen.values()):
            continue
        chosen[g] = int(k)
    if not chosen:
        return None
    X = np.vstack([cands[k]["X"] for k in chosen.values()])
    F = np.concatenate([np.full(len(cands[k]["X"]), cands[k]["frame"]) for k in chosen.values()])
    got = fit_sheet(X, inlier_mm, seed=seed)
    if got is None:
        return None
    n, d, inl = got
    return n, d, X[inl], F[inl]


def _best_partner(cands: list[dict], dist: Callable[[np.ndarray], np.ndarray]) -> dict[tuple, np.ndarray]:
    """``{(frame, left segment): distances}``: ``dist(X)`` of each left segment's points with the partner that suits
    that measure best (least median): each sheet judged with the pairing most generous to it."""
    by: dict[tuple, np.ndarray] = {}
    for c in cands:
        g = (c["frame"], c["left"])
        dd = dist(c["X"])
        if g not in by or np.median(dd) < np.median(by[g]):
            by[g] = dd
    return by


def _line_gaps(cands: list[dict], dists: list[Callable[[np.ndarray], np.ndarray]]) -> list[np.ndarray]:
    """Per measure in ``dists`` the distances of the left segments that are this laser's line by at least one of them
    (median within :data:`MAX_SHIFT_MM`: the family's other line, left over too where both are, is not judged), each
    with its own best partner."""
    by = [_best_partner(cands, f) for f in dists]
    keep = [g for g in by[0] if min(float(np.median(b[g])) for b in by) <= MAX_SHIFT_MM]
    return [np.concatenate([b[g] for g in keep]) if keep else np.zeros(0) for b in by]


def _stereo_pass(samples: dict, fam: str, sheets: list[LaserPlane], K: np.ndarray, B: float, tol: float, frames: Any,
                 c: float = 0.0, k: float = 0.0) -> int:
    """How many left line pixels of ``fam`` on ``frames`` pass the second camera's check on at least one of ``sheets``
    (cut with the sheet, their place in the right picture within ``tol`` px of a right line point, as
    :func:`ohs.vision.laser.stereo_residual`), with the disparity read as off by ``c (1 + x_r^2) + k disp``
    (:func:`_offset_depth`'s error; 0: as it is)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    fx = float(K[0, 0])
    total = 0
    for f in frames:
        got = samples.get(f, {}).get(fam)
        if got is None or len(got[1]) == 0:
            continue
        uv, uv_r, _ = got
        r = _rays(uv, K)
        tree = cKDTree(uv_r)
        passed = np.zeros(len(uv), dtype=bool)
        for pl in sheets:
            n, d = np.asarray(pl.normal, dtype=np.float64), float(pl.d)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = -d / (r @ n)
            ok = np.isfinite(z) & (z > 0)
            zz = np.where(ok, z, 1.0)
            xr = r[:, 0] - B / zz
            seen = (fx * B / zz + c * (1.0 + xr * xr)) / (1.0 - k)  # the disparity the pictures show if the depth is off
            q = np.stack([uv[:, 0] - seen, uv[:, 1]], axis=1)
            if ok.any():
                dd, _ = tree.query(q[ok], k=1, distance_upper_bound=tol)
                passed[np.flatnonzero(ok)[np.isfinite(dd)]] = True
        total += int(passed.sum())
    return total


def _family_counts(samples: dict, planes: dict[str, LaserPlane], fam: str, ctx: dict, frames: Any) -> dict[str, int]:
    """What the scan's own labels (engine tolerance, no depth check) give each sheet of ``fam`` on ``frames``."""
    lab = _labels({f: samples[f] for f in frames if f in samples}, planes, ctx, None, engine=True)
    out = {n: 0 for n in planes if _fam(planes[n]) == fam}
    for got in lab.values():
        if fam in got:
            for n in out:
                out[n] += int((got[fam] == n).sum())
    return out


def _fam(pl: LaserPlane) -> str:
    from ohs.vision.laser import plane_family  # noqa: PLC0415

    return plane_family(pl)


def judge_starved(name: str, samples: dict, ctx: dict, planes: dict[str, LaserPlane], eng: dict, half: dict,
                  inlier_mm: float, p: Any, stopped: Callable[[], None] = lambda: None) -> dict:
    """The starved sheet ``name`` judged from its line in both pictures, on the frames a fit did not see (each half by a
    fit made on the other): ``line_gap_mm`` {A, B, C} (median distance of the paired line points to the sheet as it is,
    to it with the depth off by the error that best explains them (fitted on the other half), to the fitted sheet; each
    with the pairing that suits it best), and ``stereo`` (the line pixels that pass the second camera's check:
    ``before`` / ``after`` by the scan's labels with the sheet as it is / fitted, ``other_before`` / ``other_after``
    for the family's other sheets; ``fitted`` / ``as_is`` / ``depth_off``: the family's line pixels that pass on one of
    its sheets, with this one fitted / every one as it is / every one as it is and the depth off by that error: the
    error is the stereo's, so it would show on every sheet, not on this one alone)."""
    K, B = ctx["K"], ctx["B"]
    fB = float(K[0, 0]) * B
    fam = _fam(planes[name])
    tol = float(ctx["lp"].stereo_tol_px)
    pl = planes[name]
    gA, gB, gC = [], [], []
    st = {"before": 0, "after": 0, "other_before": 0, "other_after": 0, "fitted": 0, "depth_off": 0, "as_is": 0}
    for h in (0, 1):
        stopped()
        train = [f for f in samples if half[f] != h]
        test = [f for f in samples if half[f] == h]
        fit = _pair_fit(_pair_candidates(samples, ctx["segs"], eng, fam, ctx, train), inlier_mm, pl)
        if fit is None:
            return {"why": "no sheet from the line in both pictures on one half of the frames"}
        n, d, Xin, _ = fit
        ray = Xin / Xin[:, 2:3]
        c, k = stereo_offset(ray, Xin[:, 2], pl, fB, B)
        cands = _pair_candidates(samples, ctx["segs"], eng, fam, ctx, test)

        def off(X: np.ndarray, c: float = c, k: float = k) -> np.ndarray:
            r = X / X[:, 2:3]
            return _dist(r * _offset_depth(r, X[:, 2], c, fB, B, k)[:, None], pl.normal, pl.d)

        ga, gb, gc = _line_gaps(cands, [lambda X: _dist(X, pl.normal, pl.d), off,
                                        lambda X, n=n, d=d: _dist(X, n, d)])
        gA.append(ga)
        gB.append(gb)
        gC.append(gc)
        fitted = LaserPlane(name, n, d)
        before = _family_counts(samples, planes, fam, ctx, test)
        after = _family_counts(samples, {**planes, name: fitted}, fam, ctx, test)
        st["before"] += before[name]
        st["after"] += after[name]
        st["other_before"] += sum(v for m, v in before.items() if m != name)
        st["other_after"] += sum(v for m, v in after.items() if m != name)
        rest = [q for m, q in planes.items() if m != name and _fam(q) == fam]
        st["fitted"] += _stereo_pass(samples, fam, [fitted, *rest], K, B, tol, test)
        st["depth_off"] += _stereo_pass(samples, fam, [pl, *rest], K, B, tol, test, c, k)
        st["as_is"] += _stereo_pass(samples, fam, [pl, *rest], K, B, tol, test)
    gaps = [np.concatenate(g) for g in (gA, gB, gC)]
    if min(len(g) for g in gaps) == 0:
        return {"why": "no paired line points on the frames the fit did not see", "stereo": st}
    a, b, cc = (float(np.median(g[np.isfinite(g)])) if np.isfinite(g).any() else float("nan") for g in gaps)
    return {"line_gap_mm": {"A": round(a, 3), "B": round(b, 3), "C": round(cc, 3)}, "stereo": st}


def _decide_starved(name: str, s: dict, js: dict, p: Any, seeded: bool) -> None:
    """The decision for a sheet fitted from its line in both pictures (``s`` from the judge on the pixels that fit labelled
    again, ``js`` from :func:`judge_starved`). Every rule of the judge holds as for any sheet (another laser's line, the
    caps, well founded, steady, the floor, clearly better than A on the depth beside the line) except B, which is
    judged here for the whole family: a disparity error is the stereo pair's, not one sheet's, so "the depth is off, the
    sheets are right" must hold for every sheet of the family at once. Its own best error is reported per sheet (B on
    the depth and on the line points), but cannot decide here: a sheet off mostly by a shift is matched by its own
    error on either (the piston's 0.49 deg and 2.6 mm: B 0.16 mm against C 0.06 on the line points, with an error of
    6.9 px that would put the family's other sheet off its line). Then the extra conditions of this way: clearly better
    than A on the line points too, its line pixels on unseen frames passing the second camera's check with the fitted
    sheet (``sheet_stereo_gain`` times as many as with the sheet as it is, and at least half ``sheet_min_points``), with
    the family's sheets as they are and the depth off by that error at least half a line fewer, and the family's other
    sheets losing none of theirs. A sheet the old path replaced from the depth beside its line stays replaced; one whose
    pixels were labelled by the fit from its line in both pictures (``seeded``) must pass these conditions too."""
    s["paired"] = js
    tie = bool(s.pop("_depth_b", False))  # set where the judge found its own depth error explains it as well
    if s["replaced"] and not seeded:  # replaced by the old path, from the depth beside its line: that stands
        return
    if not (s["replaced"] or tie):
        return
    s["replaced"] = False
    if "line_gap_mm" not in js:
        s["why"] = js.get("why", "no judge from the line in both pictures")
        return
    g, st = js["line_gap_mm"], js["stereo"]
    a, b, c = g["A"], g["B"], g["C"]
    if not _better(c, a, p):
        s["why"] = f"on the line points the fitted sheet is not clearly better (A {a:.2f}, C {c:.2f} mm)"
    elif st["after"] < p.sheet_stereo_gain * max(st["before"], 1) or st["after"] < p.sheet_min_points / 2:
        s["why"] = (f"its line pixels do not pass the second camera's check with the fitted sheet ({st['before']} -> "
                    f"{st['after']} on frames it did not see)")
    elif st["fitted"] - st["depth_off"] < 0.5 * st["after"]:
        s["why"] = (f"the stereo depth may be off instead: with one error for the stereo pair the family's sheets as they "
                    f"are pass the second camera's check nearly as well ({st['depth_off']} against {st['fitted']} "
                    "pixels); the two cannot be told apart")
    elif st["other_after"] < st["other_before"]:
        s["why"] = (f"the family's other sheets would lose points ({st['other_before']} -> {st['other_after']} on frames "
                    "it did not see)")
    else:
        s["replaced"] = True
        s["won"] = "C"
        s["why"] = (f"its line went to no laser; judged on that line in both pictures: turned {s['turn_deg']:.2f} deg "
                    f"and shifted {s['shift_mm']:.2f} mm; line points {a:.2f} mm -> {c:.2f} mm (its own depth error: {b:.2f}), line "
                    f"pixels passing the second camera's check {st['before']} -> {st['after']} on frames it did not see "
                    f"(with one depth error for the pair: {st['depth_off']} of the family's against {st['fitted']})")


def check_sheets(reader: Any, calib: ScannerCalibration, pipeline: Any = None, params: Any = None,
                 cancelled: Callable[[], bool] | None = None, progress: Callable[[float], None] | None = None
                 ) -> tuple[ScannerCalibration, dict]:
    """``(calibration, report)``: ``calib`` with every laser sheet replaced that the scan's own stereo depth shows to be
    clearly wrong (module docstring), or ``calib`` itself (the same object) when none is. ``pipeline``: the pass's
    :class:`~ohs.app.pipeline.PipelineParams` (its scale, matcher and laser settings), ``params`` a
    :class:`~ohs.calib.selfcal.SelfCalParams`. The report has ``replaced`` (names), ``frames``, ``backend``,
    ``flip_average``, ``labels_changed``, ``stereo_offset`` (a finding when every well-founded sheet asks for the same
    disparity error) and per sheet ``sheets[name]``: ``turn_deg``, ``shift_mm`` (fitted against ``calib``'s sheet),
    ``gap_mm`` {A, B, C} (median distance in mm from the stereo points to the sheet on the frames a fit did not see: as
    it is, as it is with the depth off by ``offset_px``, fitted), ``offset_px``, ``halves`` (turn, shift between the
    fits on the first and second half), ``points``, ``frames``, ``tilt_sd_deg``, ``fitted``, ``replaced``, ``why``."""
    from ohs.calib.selfcal import SelfCalParams  # noqa: PLC0415
    from ohs.vision.laser import measuring_planes, plane_family  # noqa: PLC0415

    p = params if params is not None else SelfCalParams()
    def stopped() -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")

    def tell(share: float) -> None:
        if progress is not None:
            progress(share)

    # the pictures take most of the time; the starved sheets (when any) the rest
    ctx, samples = _samples(reader, calib, pipeline, p, cancelled, lambda s: tell(SAMPLES_SHARE * s))
    planes, K, B = ctx["planes"], ctx["K"], ctx["B"]
    fB = float(K[0, 0]) * B
    rep: dict = {"replaced": [], "frames": len(samples), "backend": ctx["backend"],
                 "flip_average": ctx["flip_average"], "sheets": {}}
    if not planes or not samples:
        rep["why"] = "no laser sheets or no lit pictures"
        tell(1.0)
        return calib, rep
    inlier_mm = float(p.sheet_inlier_mm) * 1280.0 / ctx["width"]
    order = sorted(samples)
    half = {f: i % 2 for i, f in enumerate(order)}  # every other frame: fitted on one half, judged on the other
    early = set(order[: len(order) // 2])  # the first half of the scan in time, for the steadiness

    def fits(labels: dict) -> dict:
        out = {}
        for name, pl in planes.items():
            ray, dz, fr = _points(samples, labels, name, plane_family(pl), K)
            out[name] = (ray, dz, fr, _fit(ray, dz, fr, inlier_mm, p.sheet_max_points))
        return out

    def judge(every: dict) -> dict:
        """Per sheet what was measured and the decision (``replaced``, ``why``)."""
        out = {}
        for name, pl in planes.items():
            ray, dz, fr, got = every[name]
            s: dict = {"points": int(len(dz)), "frames": int(len(np.unique(fr))), "replaced": False}
            out[name] = s
            if got is None:
                s["why"] = "too few points beside its line to fit a sheet"
                continue
            n, d, Xin, fin = got
            nf = int(len(np.unique(fin)))
            at = Xin.mean(axis=0)
            turn, shift = sheet_change(pl, n, d, at)
            s.update(frames=nf, inliers=int(len(Xin)), tilt_sd_deg=round(_tilt_sd_deg(Xin, n, nf), 3),
                     turn_deg=round(turn, 3), shift_mm=round(shift, 3),
                     fitted={"normal": [round(float(x), 6) for x in n], "d": round(float(d), 4),
                             "at_mm": [round(float(x), 1) for x in at]},
                     **dict(zip(("offset_px", "scale"), (round(v, 4) for v in stereo_offset(ray, dz, pl, fB, B)))))
            # A, B, C on the frames a fit did not see: each half by a fit (and an offset) made on the other
            gA, gB, gC = [], [], []
            for h in (0, 1):
                train = np.array([half[int(f)] != h for f in fr], dtype=bool)
                got_h = _fit(ray[train], dz[train], fr[train], inlier_mm, p.sheet_max_points)
                if got_h is None or not (~train).any():
                    continue
                c, k = stereo_offset(ray[train], dz[train], pl, fB, B)
                r, z = ray[~train], dz[~train]
                X = r * z[:, None]
                gA.append(_dist(X, pl.normal, pl.d))
                gB.append(_dist(r * _offset_depth(r, z, c, fB, B, k)[:, None], pl.normal, pl.d))
                gC.append(_dist(X, got_h[0], got_h[1]))
            a = b = cc = float("nan")
            if len(gA) == 2:
                a, b, cc = (float(np.median(np.concatenate(g))) for g in (gA, gB, gC))
                s["gap_mm"] = {"A": round(a, 3), "B": round(b, 3), "C": round(cc, 3)}
            # steady: the fits on the first and the second half of the scan (in time) agree
            first = np.array([int(f) in early for f in fr], dtype=bool)
            g1 = _fit(ray[first], dz[first], fr[first], inlier_mm, p.sheet_max_points)
            g2 = _fit(ray[~first], dz[~first], fr[~first], inlier_mm, p.sheet_max_points)
            steady = False
            if g1 is not None and g2 is not None:
                ht, hs = sheet_change(LaserPlane(name, g1[0], g1[1]), g2[0], g2[1], at)
                s["halves"] = {"turn_deg": round(ht, 3), "shift_mm": round(hs, 3)}
                steady = ht <= p.sheet_steady_deg and abs(hs) <= p.sheet_steady_mm
            founded = (nf >= p.sheet_min_frames and len(Xin) >= p.sheet_min_points
                       and s["tilt_sd_deg"] <= p.sheet_max_tilt_sd_deg and np.isfinite(cc))
            theirs = other_line(name, got, planes, every)
            too_far = turn > MAX_TURN_DEG or abs(shift) > MAX_SHIFT_MM
            s["founded"] = bool(founded and not too_far and theirs is None)
            # good enough to label the pixels again with (not yet to replace the sheet): not another laser's line,
            # within the cap, beyond the floor. The count and "clearly better" cannot hold yet when the sheet is far
            # off: its first pixels are only those where the old and the true sheet nearly agree
            s["relabel"] = bool(theirs is None and not too_far
                                and (turn >= p.sheet_min_turn_deg or abs(shift) >= p.sheet_min_shift_mm))
            if theirs is not None:
                s["why"] = f"the points fitted lie on the {theirs} laser's sheet: its line, not this laser's"
            elif too_far:
                s["why"] = (f"not checked: the fit is {turn:.1f} deg and {abs(shift):.1f} mm from the calibration, too "
                            "far to be this laser's line")
            elif not founded:
                s["why"] = (f"the fit is not well founded ({nf} frames, {len(Xin)} points, tilt within "
                            f"{s['tilt_sd_deg']:.2f} deg; {p.sheet_min_frames}, {p.sheet_min_points}, "
                            f"{p.sheet_max_tilt_sd_deg:.2f} deg needed)")
            elif not steady:
                hv = s.get("halves")
                s["why"] = ("the fit is not steady over the scan (" + (
                    f"the halves differ {hv['turn_deg']:.2f} deg, {hv['shift_mm']:.2f} mm; "
                    f"{p.sheet_steady_deg:.2f} deg, {p.sheet_steady_mm:.2f} mm allowed)" if hv else
                    "a half cannot be fitted)"))
            elif not (turn >= p.sheet_min_turn_deg or abs(shift) >= p.sheet_min_shift_mm):
                s["why"] = (f"it differs less than the floor ({turn:.2f} deg, {shift:.2f} mm; "
                            f"{p.sheet_min_turn_deg:.2f} deg or {p.sheet_min_shift_mm:.2f} mm)")
            elif not _better(cc, a, p):
                s["why"] = f"the fitted sheet is not clearly better on frames it did not see (A {a:.2f}, C {cc:.2f} mm)"
            elif not _better(cc, b, p):
                scale = 1.0 / (1.0 - s["scale"])
                err = f"a disparity error of {s['offset_px']:.2f} px" + (
                    f" and the depth scaled by {scale:.3f}" if f"{scale:.3f}" != "1.000" else "")
                s["why"] = (f"the stereo depth may be off instead: {err} explains it nearly as well (B {b:.2f}, "
                            f"C {cc:.2f} mm); the two cannot be told apart")
                s["_depth_b"] = True
            else:
                s["replaced"] = True
                s["why"] = (f"turned {turn:.2f} deg and shifted {shift:.2f} mm against the scan's stereo depth; "
                            f"{a:.2f} mm -> {cc:.2f} mm on frames it did not see (depth off: {b:.2f} mm)")
            s["won"] = "C" if s["replaced"] else ("B" if np.isfinite(b) and b <= min(a, cc) else
                                                  "A" if np.isfinite(a) and a <= cc else "C (not used)")
        return out

    labels = _labels(samples, planes, ctx, p)
    first_fits = fits(labels)
    decided = judge(first_fits)
    final, changed = first_fits, False
    good = [n for n, s in decided.items() if s.get("relabel")]
    # a sheet the scan's own labels starve (its line goes to no laser) is fitted from its line in both pictures; that
    # fit labels the pixels again like the others (and is judged from them, and from the line, below)
    eng = _labels(samples, planes, ctx, p, engine=True)
    starved = starved_sheets(eng, planes, p)
    seeds: dict[str, LaserPlane] = {}
    by_line: list[str] = []  # the starved upright sheets, judged on their line in both pictures too
    for name, info in starved.items():
        stopped()
        fam = _fam(planes[name])
        info["points"] = {"before": _family_counts(samples, planes, fam, ctx, order)}
        if fam != "vertical":
            info["why"] = "starved, but a level line cannot be paired by row in the two pictures: left as it is"
            continue
        if sum(_fam(planes[m]) == fam for m in planes) < 2:
            info["why"] = ("only one sheet in its family: with no other sheet to show that the stereo depth is right, "
                           "its line in both pictures cannot be told from a depth error; left to the depth beside the "
                           "line, as any sheet")
            continue
        if all(m in starved for m in planes if _fam(planes[m]) == fam):
            info["why"] = ("every sheet of its family is starved: not one sheet's fault (the stereo depth or the whole "
                           "calibration may be off); left to the depth beside the line, as any sheet")
            continue
        if decided[name].get("relabel"):  # the depth beside its line already gives a fit to label again with
            info["fitted_from"] = "depth beside the line"
            by_line.append(name)
            continue
        got = _pair_fit(_pair_candidates(samples, ctx["segs"], eng, fam, ctx, order), inlier_mm, planes[name])
        if got is None:
            info["why"] = "its family's left-over line pixels form no sheet in the two pictures: left as it is"
            continue
        at = got[2].mean(axis=0)
        turn, shift = sheet_change(planes[name], got[0], got[1], at)
        theirs = other_line(name, got, planes, first_fits)
        info.update(paired={"turn_deg": round(turn, 3), "shift_mm": round(shift, 3), "inliers": int(len(got[2])),
                            "frames": int(len(np.unique(got[3])))})
        if theirs is not None:
            info["why"] = f"the left-over line is the {theirs} laser's: left as it is"
        elif turn > MAX_TURN_DEG or abs(shift) > MAX_SHIFT_MM:
            info["why"] = (f"the left-over line's sheet is {turn:.1f} deg and {abs(shift):.1f} mm from the calibration, "
                           "too far to be this laser's line: left as it is")
        else:
            seeds[name] = LaserPlane(name, got[0], got[1])
            info["fitted_from"] = "the line in both pictures"
            by_line.append(name)
    good = sorted(set(good) | set(seeds), key=list(planes).index)
    if good:  # the pixels labelled again with those fits, fitted again if a label changed, and judged again
        redo = {**planes, **{n: LaserPlane(n, first_fits[n][3][0], first_fits[n][3][1]) for n in good if n not in seeds},
                **seeds}
        labels2 = _labels(samples, redo, ctx, p)
        changed = any(not np.array_equal(labels[f].get(fam, ()), labels2[f].get(fam, ())) for f in labels
                      for fam in set(labels[f]) | set(labels2[f]))
        if changed:
            final = fits(labels2)
            decided = judge(final)
    rep["labels_changed"] = bool(changed)
    rep["sheets"] = decided
    for name, s in decided.items():
        s["from"] = "the line in both pictures" if name in seeds else "depth beside the line"
    for k, name in enumerate(by_line):
        steps = iter(range(2))

        def step(k: int = k) -> None:  # each half of the judge: a cancel is seen, the progress moves on
            stopped()
            tell(SAMPLES_SHARE + (1.0 - SAMPLES_SHARE) * (k + next(steps, 1) / 2.0) / len(by_line))

        _decide_starved(name, decided[name], judge_starved(name, samples, ctx, planes, eng, half, inlier_mm, p,
                                                           step), p, name in seeds)
        tell(SAMPLES_SHARE + (1.0 - SAMPLES_SHARE) * (k + 1) / len(by_line))
    for s in decided.values():
        s.pop("_depth_b", None)
    stopped()
    tell(1.0)
    if starved:
        rep["starved"] = starved
    # a finding only: every well-founded sheet that stays asks for the same disparity error, clearly away from zero
    cs = [s["offset_px"] for s in decided.values() if s.get("founded") and not s["replaced"]]
    if len(cs) >= 2:
        rep["stereo_offset"] = {"px": cs, "same": bool(min(np.abs(cs)) >= p.sheet_offset_finding_px and
                                                       (all(c > 0 for c in cs) or all(c < 0 for c in cs)) and
                                                       max(cs) - min(cs) <= p.sheet_offset_finding_px)}
        if rep["stereo_offset"]["same"]:
            rep["stereo_offset"]["finding"] = (f"every well-founded sheet asks for the stereo disparity to be off by "
                                               f"{np.mean(cs):.2f} px: the cameras' sideways angle may be off")
    lasers = dict(calib.lasers)
    for name in planes:
        s = decided[name]
        if not s["replaced"]:
            continue
        n, d, Xin, _ = final[name][3]
        old = planes[name]
        if float(np.asarray(n) @ np.asarray(old.normal)) < 0:  # the old sheet's sign
            n, d = -np.asarray(n), -d
        rms = float(np.sqrt(np.mean((Xin @ n + d) ** 2)))
        lasers[name] = LaserPlane(name, n, d, rms, int(len(Xin)))
        rep["replaced"].append(name)
    if not rep["replaced"]:
        return calib, rep
    out = replace(calib, lasers=lasers)
    kept, _ = measuring_planes({n: out.lasers[n] for n in planes}, B, ctx["lp"],
                               right_image=bool(ctx["lp"].stereo_check))
    for name in rep["replaced"]:
        rep["sheets"][name]["measures"] = name in kept
    for name, info in starved.items():  # what the scan's labels give its family after (no depth check)
        info["points"]["after"] = _family_counts(samples, {n: out.lasers[n] for n in planes}, _fam(planes[name]), ctx,
                                                 order)
    log.info("laser sheets replaced from the scan's stereo depth: %s",
             {n: (rep["sheets"][n]["turn_deg"], rep["sheets"][n]["shift_mm"]) for n in rep["replaced"]})
    return out, rep
