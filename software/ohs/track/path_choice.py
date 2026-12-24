"""Which of two camera paths of a scan do the laser lines say is better?

"Straighten" (:mod:`ohs.track.posegraph`) lines up the passes of a scan from depth alone. Another path, from another way
of comparing the depth or from the joint solve (:mod:`ohs.track.joint_align`), is better on some scans and worse on
others, and what it was made from cannot tell which. Laser points that took no part in it can. :func:`choose_path` takes
the second path only when the laser points say clearly that it is better; every doubt keeps the first one.

The measure (:class:`LaserJudge`)
---------------------------------
Every path puts the same laser points into the world. The scan is cut into blocks of time (a twelfth of it,
:data:`BLOCK_S` at least and at most). A sample of each block's points (:data:`SAMPLES`, the same ones for every path) is
held against the points of each other block, the neighbours in time left out: the distance to the plane through the
:data:`NEIGHBOURS` nearest points, when these make a patch (flat, wide enough, around the sample) and both were seen from
the same side, so that the two faces of a thin part are never compared. A *pair* is one sample against one block.

* ``near``: the median distance over the pairs that both paths bring together: the same points for both.
* ``all``: the median over the pairs that at least one path brings together, a pair that a path does not bring together
  counted as :data:`REACH_MM`: a path cannot get better by points leaving the count.
* ``same_sheet``: ``near`` over the pairs whose sample and patch come from one laser. A sheet of light that is a little
  off puts its points a constant distance from the other sheets' points, and a path bent by that much can bring the two
  together; the points of one sheet share the error.

The rule (:func:`choose_path`)
------------------------------
The other path is taken when, in each of two halves of the sample (alternate moments of the scan), ``near`` is at least
:data:`GAIN_SHARE` and :data:`GAIN_MM` smaller, ``same_sheet`` too, and ``all`` is not larger, and no block of time is worse: its ``near``
larger by more than :data:`BLOCK_MM`, or fewer than :data:`BLOCK_KEEP` of its pairs still brought together (one half of
the block's pairs alone: :data:`HALF_MM`, :data:`HALF_KEEP`). A block with fewer than :data:`BLOCK_PAIRS` common pairs, or
hardly any in one half, is set aside and counted; at least :data:`MIN_BLOCKS` blocks must be
left, holding :data:`MIN_SHARE` of the laser points and covering that share of the scan's tracked time, and :data:`MIN_PAIRS`
common pairs of one sheet in each half.

The numbers were set on three real scans (2026-12-23: one to take, two to refuse) and then tried on others. Two
conditions came after that, with the same numbers, and can only refuse: the share of the time, and ``same_sheet``. On a
made-up 20 s scan with one sheet 0.3 deg / 0.5 mm off, the rule without ``same_sheet`` took a path bent by 1 to 2 mm for
the true one.

What the lasers cannot see: a slide along a flat plate and a turn about a round part change no distance, so they give no
gain and today's path stays. A part that repeats (a plate full of equal holes) can fool them as it fools the depth: a
simulated plate's path 4.9 mm wrong had its laser lines nearer together than the right one (0.13 against 0.35 mm), so
the depth check of the path stays beside this choice (:func:`ohs.track.joint_align.choose_joint`). Units: mm, s.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ohs.track import posegraph as pg
from ohs.track.posegraph import TrajectoryRow

__all__ = ["LaserJudge", "choose_path", "usable_path"]

# the measure
BLOCK_S = (2.5, 15.0)  # a block of time: a twelfth of the scan, within these
BLOCKS = 12
SAMPLES = 8000  # points of a block held against each other block
NEIGHBOURS = 24
REACH_MM = 10.0  # the farthest of the nearest points; and what a pair counts that a path does not bring together
PATCH_THICK_MM = 0.2  # the patch is flat within this (RMS) ...
PATCH_WIDE_MM = 0.35  # ... wide in its narrower direction (RMS: not a single line) ...
PATCH_INSIDE_MM = 1.5  # ... and the sample lies this close to its middle
MIN_BLOCK_POINTS = 1000  # a block with fewer laser points is not looked at
# the rule
GAIN_SHARE = 0.05
GAIN_MM = 0.05
BLOCK_MM = 0.2
BLOCK_KEEP = 0.85
HALF_MM = 2 * BLOCK_MM  # one half of a block's pairs alone: half the data, twice the room
HALF_KEEP = 0.7
BLOCK_PAIRS = 200
MIN_BLOCKS = 4
MIN_SHARE = 2.0 / 3.0
MIN_PAIRS = 1000

_CHUNK = 200_000
_KD_WORKERS = 4


class LaserJudge:
    """How far the laser points of different moments of a scan lie from each other, by each path (module docstring).

    ``points`` (N,3): the laser points in the world as the tracked path placed them, ``frame`` (N,) the laser frame of
    each, ``times`` (F,) those frames' times and ``laser`` (N,) which laser each point is from (``laser_lines.npz``; None:
    all from one); ``rows``: the tracked path (``trajectory.csv``).
    ``span``: first moment and length (s) of the blocks' time, when the points are only a part of the scan's.
    ``why`` says why the points cannot judge, "" when they can be tried."""

    def __init__(self, points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow],
                 check: Callable[[], None] | None = None, laser: np.ndarray | None = None,
                 span: tuple[float, float] | None = None) -> None:
        self._check = check if check is not None else (lambda: None)
        self.pairs: dict[str, np.ndarray] = {}  # path -> distance of every pair (inf: not brought together)
        self.same: dict[str, np.ndarray] = {}  # path -> is the pair's patch all of the sample's own laser?
        self.why = ""
        good = [r for r in rows if r[2]]
        frame, times = np.asarray(frame), np.asarray(times, dtype=np.float64)
        ok = np.isfinite(times[frame]) if len(frame) else np.zeros(0, dtype=bool)
        self._P, frame = np.asarray(points)[ok], frame[ok]
        self._la = np.zeros(len(frame), np.uint8) if laser is None else np.asarray(laser)[ok]
        self.n_points = len(self._P)
        if len(good) < 2 or self.n_points < MIN_BLOCKS * MIN_BLOCK_POINTS:
            self.why = "few_points"
            return
        self._idx = [int(r[0]) for r in good]
        self._ts = np.array([float(r[1]) for r in good])
        self._T = np.stack([np.asarray(r[3], dtype=np.float64) for r in good])
        if not np.all(np.diff(self._ts) > 0):
            self.why = "times"
            return
        self._frames, self._fr = np.unique(frame, return_inverse=True)
        self._ft = times[self._frames]
        self.scan_s = float(self._ts[-1] - self._ts[0])
        t = self._ft[self._fr]
        t0, self.duration = (float(t.min()), float(np.ptp(t))) if span is None else (float(span[0]), float(span[1]))
        self.block_s = float(np.clip(self.duration / BLOCKS, *BLOCK_S))
        blk = ((t - t0) // self.block_s).astype(np.int64)
        # the tracked time of every block: the steps between tracked frames that are not across a loss
        step = np.diff(self._ts)
        step = np.where(np.diff([k for k, r in enumerate(rows) if r[2]]) == 1, step, 0.0)
        self.tracked = np.bincount(np.clip((self._ts[1:] - t0) // self.block_s, 0, None).astype(np.int64), step, int(blk.max()) + 1)
        n = np.bincount(blk)
        self.blocks = [int(b) for b in np.flatnonzero(n >= MIN_BLOCK_POINTS)]
        self.block_points = {b: int(n[b]) for b in self.blocks}
        if len(self.blocks) < MIN_BLOCKS:
            self.why = "short_scan" if self.duration < MIN_BLOCKS * BLOCK_S[0] else "few_points"
            return
        rng = np.random.default_rng(0)
        self._of = {b: np.flatnonzero(blk == b) for b in self.blocks}
        self._ask = {b: np.sort(rng.choice(k, min(SAMPLES, len(k)), replace=False)) for b, k in self._of.items()}
        # the pairs, in one fixed order: block of the sample, and which half its moment belongs to
        self._with = [(b, c) for b in self.blocks for c in self.blocks if abs(b - c) >= 2]
        self.pair_block = np.concatenate([np.full(len(self._ask[b]), b) for b, _ in self._with])
        eighth = {b: ((t[k] - t0) // (self.block_s / 8)).astype(np.int64) % 2 for b, k in self._ask.items()}
        self.pair_half = np.concatenate([eighth[b] for b, _ in self._with])

    def _placed(self, poses: Mapping[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The laser points in the world by ``poses`` and the camera centre of every laser frame."""
        new = np.stack([np.asarray(poses[i], dtype=np.float64) for i in self._idx])
        D = pg.interpolate_poses(self._ft, np.broadcast_to(np.eye(4), (len(self._ft), 4, 4)), self._ts, self._T, new)
        j = np.clip(np.searchsorted(self._ts, self._ft), 0, len(self._ts) - 1)
        eye = np.einsum("nij,nj->ni", D[:, :3, :3], self._T[j, :3, 3]) + D[:, :3, 3]
        W = np.empty((len(self._P), 3))
        for s in range(0, len(W), _CHUNK):
            q = slice(s, s + _CHUNK)
            k = self._fr[q]
            W[q] = np.einsum("nij,nj->ni", D[k, :3, :3], self._P[q].astype(np.float64)) + D[k, :3, 3]
        return W, eye

    def add(self, name: str, poses: Mapping[int, np.ndarray], progress: Callable[[float], None] | None = None) -> None:
        """Measure the path ``poses`` ({frame index: T_wc} of every tracked frame)."""
        from scipy.spatial import cKDTree  # noqa: PLC0415

        W, eye = self._placed(poses)
        made = {}
        for b, k in self._of.items():
            self._check()
            made[b] = (cKDTree(W[k], balanced_tree=False, compact_nodes=False), W[k], self._fr[k], self._la[k])
        out = []
        for n, (b, c) in enumerate(self._with):
            self._check()
            if progress is not None:
                progress(n / len(self._with))
            k = self._ask[b]
            out.append(_distances(W[k], eye[self._fr[k]], self._la[k], *made[c], eye))
        self.pairs[name] = np.concatenate([d for d, _ in out])
        self.same[name] = np.concatenate([m for _, m in out])

    def supported(self, name: str) -> bool:
        """Does the path ``name`` alone bring enough pairs together for the rule to be able to say yes?"""
        k = np.isfinite(self.pairs[name])
        return bool(min(np.sum(k & (self.pair_half == h)) for h in (0, 1)) >= MIN_PAIRS)


def _distances(Q: np.ndarray, eye_q: np.ndarray, la_q: np.ndarray, tree: Any, X: np.ndarray, fr: np.ndarray, la: np.ndarray,
               eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (mm) of the samples ``Q`` to the patch of their nearest points in ``X``, inf without a patch; and whether
    the whole patch is of the sample's own laser."""
    out = np.full(len(Q), np.inf, dtype=np.float32)
    same = np.zeros(len(Q), dtype=bool)
    d, j = tree.query(Q, k=NEIGHBOURS, distance_upper_bound=REACH_MM, workers=_KD_WORKERS)
    use = np.flatnonzero(np.isfinite(d[:, -1]))
    if not len(use):
        return out, same
    j = j[use]
    same[use] = np.all(la[j] == la_q[use, None], axis=1)
    patch = X[j]
    mid = patch.mean(axis=1)
    A = patch - mid[:, None]
    lam, V = np.linalg.eigh(np.einsum("nki,nkj->nij", A, A) / NEIGHBOURS)
    off = np.einsum("ni,nij->nj", Q[use] - mid, V)
    side_q = np.einsum("ni,ni->n", eye_q[use] - mid, V[:, :, 0])
    side_x = np.einsum("ni,ni->n", eye[fr[j]].mean(axis=1) - mid, V[:, :, 0])
    ok = ((lam[:, 0] < PATCH_THICK_MM ** 2) & (lam[:, 1] > PATCH_WIDE_MM ** 2)
          & (np.linalg.norm(off[:, 1:], axis=1) < PATCH_INSIDE_MM) & (side_q * side_x > 0))
    out[use[ok]] = np.abs(off[ok, 0])
    return out, same


def _compare(judge: LaserJudge, ref: str, other: str) -> dict:
    """The rule on two measured paths (module docstring): the report with ``chosen`` and ``reason``."""
    E = np.stack([judge.pairs[ref], judge.pairs[other]], axis=1)
    fin = np.isfinite(E)
    any_, both = fin.any(axis=1), fin.all(axis=1)
    full = np.where(fin, E, REACH_MM)

    def mid(A: np.ndarray, k: np.ndarray) -> list[float] | None:
        return [round(float(v), 4) for v in np.median(A[k], axis=0)] if k.any() else None

    one = both & judge.same[ref] & judge.same[other]
    halves = [{"pairs": int((both & h).sum()), "near": mid(E, both & h), "all": mid(full, any_ & h),
               "same_sheet_pairs": int((one & h).sum()), "same_sheet": mid(E, one & h)}
              for h in (judge.pair_half == 0, judge.pair_half == 1)]
    blocks, worse, aside = [], [], 0
    held = 0
    for b in judge.blocks:
        k = judge.pair_block == b
        n = int((both & k).sum())
        kept = fin[k].sum(axis=0)
        row = {"at_s": round(b * judge.block_s, 1), "pairs": n, "near": mid(E, both & k),
               "kept": round(float(kept[1] / max(kept[0], 1)), 3)}
        blocks.append(row)
        parts = [k & (judge.pair_half == h) for h in (0, 1)]
        n_part = [int((both & q).sum()) for q in parts]
        # partners the other path no longer brings together: worse, also when no common pair is left to measure
        lost = kept[0] >= BLOCK_PAIRS and row["kept"] < BLOCK_KEEP
        for q in parts:
            had = fin[q].sum(axis=0)
            lost |= bool(had[0] >= BLOCK_PAIRS and had[1] < HALF_KEEP * had[0])
        far = n >= BLOCK_PAIRS and row["near"][1] - row["near"][0] > BLOCK_MM
        for q, m in zip(parts, n_part):
            if m >= BLOCK_PAIRS:
                one_half = mid(E, both & q)
                far |= one_half[1] - one_half[0] > HALF_MM
        if not (lost or far) and (n < BLOCK_PAIRS or min(n_part) < BLOCK_PAIRS // 4):
            row["set_aside"] = True
            aside += 1
            continue
        held += judge.block_points[b]
        if lost or far:
            row["worse"] = True
            worse.append(row["at_s"])
    # of the laser points, and of the scan's tracked time: where no laser line fell the lasers say nothing about the path
    timed = sum(judge.tracked[b] for b, row in zip(judge.blocks, blocks) if not row.get("set_aside"))
    share = min(held / max(judge.n_points, 1), timed / max(float(judge.tracked.sum()), 1e-9))

    def nearer(v: list[float]) -> bool:
        return v[1] <= v[0] * (1.0 - GAIN_SHARE) and v[0] - v[1] >= GAIN_MM

    if min(h["same_sheet_pairs"] for h in halves) < MIN_PAIRS or len(blocks) - aside < MIN_BLOCKS or share < MIN_SHARE:
        reason = "few_points"
    elif not all(nearer(h["near"]) and nearer(h["same_sheet"]) and h["all"][1] <= h["all"][0] for h in halves):
        reason = "not_clearly_nearer"
    elif worse:
        reason = "worse_somewhere"
    else:
        reason = "nearer"
    return {"chosen": other if reason == "nearer" else ref, "reason": reason, "block_s": round(judge.block_s, 2),
            "near_mm": mid(E, both), "all_mm": mid(full, any_), "near_p90_mm": None if not both.any() else
            [round(float(v), 4) for v in np.percentile(E[both], 90, axis=0)],
            "pairs": int(both.sum()), "pairs_each": [int(v) for v in fin.sum(axis=0)], "halves": halves, "blocks": blocks,
            "blocks_set_aside": aside, "blocks_worse_at_s": worse, "share_judged": round(min(share, 1.0), 3)}


def usable_path(poses: Mapping[int, np.ndarray], rows: Sequence[TrajectoryRow]) -> bool:
    """Whether ``poses`` has a finite pose for every tracked frame of ``rows``."""
    return all(int(r[0]) in poses and bool(np.isfinite(np.asarray(poses[int(r[0])])).all()) for r in rows if r[2])


def choose_path(points: np.ndarray, frame: np.ndarray, times: np.ndarray, rows: Sequence[TrajectoryRow],
                paths: Mapping[str, Mapping[int, np.ndarray]], check: Callable[[], None] | None = None,
                laser: np.ndarray | None = None) -> tuple[str, dict]:
    """Which of two ``paths`` ({name: {frame index: T_wc}}, today's first) the laser points choose: ``(name, report)``.

    The other inputs are :class:`LaserJudge`'s. The first path stays unless the second is clearly better (module
    docstring, "The rule"); ``report``: ``chosen``, ``reason`` (``nearer``, ``not_clearly_nearer``, ``worse_somewhere``,
    ``few_points``, ``short_scan``, ``times``, ``failed``: a path with a pose missing or not a number) and the numbers, each pair of them [first, second]."""
    ref, other = list(paths)
    if not usable_path(paths[ref], rows) or not usable_path(paths[other], rows):
        return ref, {"chosen": ref, "reason": "failed"}
    judge = LaserJudge(points, frame, times, rows, check, laser)
    if judge.why:
        return ref, {"chosen": ref, "reason": judge.why}
    for name in (ref, other):
        judge.add(name, paths[name])
    rep = _compare(judge, ref, other)
    return rep["chosen"], rep
