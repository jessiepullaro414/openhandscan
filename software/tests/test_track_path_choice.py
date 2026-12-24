"""The laser lines choose between two camera paths (``ohs.track.path_choice``).

The laser points are made up (``laser_paths``): two sheets of light on a known surface from a known camera path, so the
true path is known, and every wrong one is the true one bent on purpose.

* The chooser never takes a path bent by 1 to 3 mm over part of the scan in place of the true one, also with one sheet
  0.3 deg / 0.5 mm off, the same for all moments of the scan. It takes the true one in place of the bent one; with a
  sheet off it may stay in doubt, and then the first path stays.
* What no laser line shows (a slide along a plain plate, a turn about a round bar) changes nothing: the first path stays.
* Too few points, a short scan, points that leave the count and a path that is better over the scan but worse at one
  moment: the first path stays, with the reason.
* A moment thrown far away, where no pair is left to measure, counts as worse, and so does a moment that is worse for one
  half of its pairs alone.
"""
from __future__ import annotations

import numpy as np
import pytest

from laser_paths import around, bent, cylinder, laser_scan, over, placed, plate, relief

from ohs.track import path_choice as C

LONG = 60.0  # seconds
OFF = {"right": {}, "sheet off": dict(off_deg=0.3, off_mm=0.5), "sheet off the other way": dict(off_deg=-0.3, off_mm=-0.5)}


class Scan:
    """A made-up scan: its laser points as a tracked path placed them, that path's rows, and the paths to choose from."""

    def __init__(self, surface, path, seconds, **sheet):
        self.t, self.T = path(seconds)
        self.P, self.F, self.L = laser_scan(surface, self.t, self.T, **sheet)

    def poses(self, T):
        return {k: T[k] for k in range(len(T))}

    def rows(self, T):
        return [(k, float(self.t[k]), True, T[k]) for k in range(len(T))]

    def choose(self, first, second, keep=slice(None)):
        W = placed(self.P, self.F, first).astype(np.float32)
        name, rep = C.choose_path(W[keep], self.F[keep], self.t, self.rows(first),
                                  {"first": self.poses(first), "second": self.poses(second)}, laser=self.L[keep])
        assert name == rep["chosen"]
        print("METRICS", name, rep["reason"], rep.get("near_mm"), rep.get("all_mm"),
              [h["same_sheet"] for h in rep.get("halves", [])], rep.get("blocks_worse_at_s"), rep.get("pairs"))
        return name, rep


@pytest.fixture(scope="module", params=list(OFF))
def bumpy(request):
    s = Scan(relief, over, LONG, **OFF[request.param])
    s.right = request.param == "right"
    return s


# --------------------------------------------------------------------------- bent and true
@pytest.mark.parametrize("mm", [1.0, 2.0, 3.0])
def test_a_bent_path_never_beats_the_true_one_and_loses_to_it(bumpy, mm):
    wrong = bent(bumpy.t, bumpy.T, mm)
    name, rep = bumpy.choose(bumpy.T, wrong)
    assert name == "first" and rep["near_mm"][1] > rep["near_mm"][0]
    name, rep = bumpy.choose(wrong, bumpy.T)
    if bumpy.right:
        assert name == "second" and rep["reason"] == "nearer" and not rep["blocks_worse_at_s"]
    else:  # with a sheet off by this much the lasers may stay in doubt (one moment looks worse): then the first path stays
        assert (name, rep["reason"]) in (("second", "nearer"), ("first", "worse_somewhere"))
        assert rep["near_mm"][1] < rep["near_mm"][0]


@pytest.mark.parametrize("sheet", list(OFF))
def test_a_short_scan_with_a_sheet_off_is_not_fooled(sheet):
    """20 s: few passes, so many pairs compare one sheet's points with the other's. With one sheet off, a bent path
    brings the two sheets nearer together than the true one (seen before the pairs of one sheet had to agree)."""
    s = Scan(relief, over, 20.0, **OFF[sheet])
    fooled = 0
    for mm in (1.0, 2.0, 3.0):
        for wrong in (bent(s.t, s.T, mm), bent(s.t, s.T, mm, along=(1.0, 0.0, 0.0)), bent(s.t, s.T, 0.0, deg=mm, axis=(0.0, 1.0, 0.0))):
            name, rep = s.choose(s.T, wrong)
            assert name == "first"
            fooled += rep["near_mm"][1] < 0.95 * rep["near_mm"][0]
    assert (fooled > 0) == (sheet != "right")  # the case is really in the test


def test_a_tilted_path_never_beats_the_true_one(bumpy):
    for deg in (0.5, 1.0):
        assert bumpy.choose(bumpy.T, bent(bumpy.t, bumpy.T, 0.0, deg=deg))[0] == "first"


@pytest.mark.parametrize("sheet", list(OFF))
def test_what_no_laser_line_shows_changes_nothing(sheet):
    flat = Scan(plate, over, 30.0, **OFF[sheet])
    slid = bent(flat.t, flat.T, 3.0, along=(1.0, 0.0, 0.0))
    bar = Scan(cylinder, around, 30.0, far=285.0, **OFF[sheet])
    turned = bent(bar.t, bar.T, 0.0, deg=3.0, axis=(0.0, 1.0, 0.0))
    for scan, other in ((flat, slid), (bar, turned)):
        for a, b in ((scan.T, other), (other, scan.T)):
            name, rep = scan.choose(a, b)
            assert name == "first" and rep["reason"] == "not_clearly_nearer"


# --------------------------------------------------------------------------- doubts
def test_too_few_points_and_a_short_scan_keep_the_first_path():
    s = Scan(relief, over, LONG)
    wrong = bent(s.t, s.T, 3.0)
    assert s.choose(wrong, s.T)[0] == "second"
    name, rep = s.choose(wrong, s.T, keep=slice(None, None, 60))
    assert (name, rep["reason"]) == ("first", "few_points")
    name, rep = s.choose(wrong, s.T, keep=s.F < 300)  # only the first quarter of the scan has laser lines
    assert name == "first"
    short = Scan(relief, over, 8.0)
    name, rep = short.choose(bent(short.t, short.T, 3.0), short.T)
    assert (name, rep["reason"]) == ("first", "short_scan")
    medium = Scan(relief, lambda s: over(s, fps=30.0), 20.0)  # a 20 s scan is long enough
    assert medium.choose(bent(medium.t, medium.T, 3.0), medium.T)[0] == "second"
    assert medium.choose(medium.T, bent(medium.t, medium.T, 3.0))[0] == "first"
    same = [(k, 5.0, True, s.T[k]) for k in range(len(s.T))]
    assert C.choose_path(s.P, s.F, s.t, same, {"a": s.poses(s.T), "b": s.poses(s.T)})[1]["reason"] == "times"


def test_a_path_does_not_get_better_by_points_leaving_the_count():
    """The first path is off by 1.5 mm in a third of the scan; the second one throws that third far away, where its
    points meet nothing: what is left is nearer, and the path is still not better."""
    s = Scan(relief, over, LONG)
    off, away = bent(s.t, s.T, 1.5), bent(s.t, s.T, 60.0)
    name, rep = s.choose(off, away)
    assert name == "first"
    assert min(b["kept"] for b in rep["blocks"]) < 0.5


def test_one_moment_much_worse_refuses_a_path_that_is_better_over_the_scan():
    s = Scan(relief, over, LONG)
    first = bent(s.t, s.T, 2.0, 0.15, 0.5)
    second = bent(s.t, s.T, 2.0, 0.85, 0.93)
    name, rep = s.choose(first, second)
    assert rep["near_mm"][1] < 0.8 * rep["near_mm"][0]
    assert (name, rep["reason"]) == ("first", "worse_somewhere") and all(at >= 0.75 * LONG for at in rep["blocks_worse_at_s"])


def test_the_two_faces_of_a_thin_part_are_not_compared():
    """Half of the scan sees a 1 mm plate from above, half from below; a path that pushes the two faces into each other
    brings the laser points nearer together, and must not be taken for it."""
    from ohs.geometry import make_se3

    t, T = over(LONG)
    n = len(t) // 2
    flip = make_se3(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, -1.0])  # the lower face lies at z = -1
    P, F, L = laser_scan(plate, t, T)
    true = np.stack([flip @ A if k >= n else A for k, A in enumerate(T)])
    squeezed = np.stack([make_se3(np.eye(3), [0.0, 0.0, 1.0]) @ A if k >= n else A for k, A in enumerate(true)])
    rows = [(k, float(t[k]), True, true[k]) for k in range(len(t))]
    name, rep = C.choose_path(placed(P, F, true).astype(np.float32), F, t, rows,
                              {"first": dict(enumerate(true)), "second": dict(enumerate(squeezed))}, laser=L)
    assert name == "first" and rep["near_mm"][0] < 0.1  # 1 mm would be the other face


@pytest.mark.parametrize("block", [3, 7, 11])
def test_a_moment_thrown_away_is_worse_not_set_aside(block):
    """One twelfth of the scan 15 mm off: its points meet nothing any more, so no common pair is left there."""
    s = Scan(relief, over, LONG)
    first = bent(s.t, s.T, 1.5, 0.0, 1.0, along=(0.0, 0.0, 1.0))
    first[: len(first) // 2] = s.T[: len(first) // 2]  # the second half is lifted: the true path is clearly better
    k = (s.t >= 5.0 * block) & (s.t < 5.0 * (block + 1))
    thrown = s.T.copy()
    thrown[k, 2, 3] += 15.0
    name, rep = s.choose(first, thrown)
    row = min(rep["blocks"], key=lambda b: abs(b["at_s"] - 5.0 * block))
    assert name == "first" and row["kept"] < 0.1 and row["worse"] and "set_aside" not in row
    assert s.choose(first, s.T)[0] == "second"


class _Pairs:
    """Made-up pairs of twelve blocks for the rule itself: normal distances of the size asked for, per block and half."""

    def __init__(self, first, second, n=2000):
        rng = np.random.default_rng(0)
        at = [(b, h) for b in range(12) for h in (0, 1)]
        far = lambda size: np.concatenate([np.abs(rng.normal(0.0, size(b, h) / 0.6745, n)) for b, h in at])  # noqa: E731
        self.pairs = {"first": far(first), "second": far(second)}
        self.same = {k: np.ones(len(at) * n, bool) for k in self.pairs}
        self.pair_block = np.repeat([b for b, _ in at], n)
        self.pair_half = np.repeat([h for _, h in at], n)
        self.blocks, self.block_points = list(range(12)), dict.fromkeys(range(12), 5000)
        self.n_points, self.block_s, self.tracked = 60000, 5.0, np.full(12, 5.0)


def test_one_half_of_a_moment_much_worse_is_not_hidden_by_the_other():
    def rule(second):
        return C._compare(_Pairs(lambda b, h: 0.7, second), "first", "second")

    assert rule(lambda b, h: 0.4)["chosen"] == "second"
    rep = rule(lambda b, h: 0.4 if b != 5 else (1.3 if h == 0 else 0.3))
    assert rep["blocks"][5]["near"][1] < 0.9  # both halves together: within the limit
    assert (rep["chosen"], rep["blocks_worse_at_s"]) == ("first", [25.0])


def test_a_pose_that_is_not_a_number_or_missing_keeps_the_first_path():
    s = Scan(relief, over, 20.0)
    rows, W = s.rows(s.T), placed(s.P, s.F, s.T).astype(np.float32)
    broken, short = s.poses(s.T.copy()), s.poses(s.T)
    broken[7][0, 3] = np.nan
    del short[7]
    for other in (broken, short):
        assert C.choose_path(W, s.F, s.t, rows, {"a": s.poses(s.T), "b": other}, laser=s.L) == ("a", {"chosen": "a", "reason": "failed"})


# --------------------------------------------------------------------------- lost partners
def lifted(s, T, mm, a, b):
    """``T`` with the moments from ``a`` to ``b`` seconds moved up."""
    out = T.copy()
    out[(s.t >= a) & (s.t < b), 2, 3] += mm
    return out


@pytest.mark.parametrize("seconds", [5.0, 1.5])
@pytest.mark.parametrize("mm", [1.0, 4.0])
def test_a_moment_the_first_path_has_off_is_still_protected(mm, seconds):
    """The first path has a moment (a whole block of time or a part of one) 1 or 4 mm off, the second one, true elsewhere, throws
    it 15 mm away. The first path's own partners there are not near, and yet it is the better one there."""
    s = Scan(relief, over, LONG)
    first = lifted(s, bent(s.t, s.T, 1.5, 0.0, 0.5), mm, 35.0, 35.0 + seconds)
    name, rep = s.choose(first, lifted(s, s.T, 15.0, 35.0, 35.0 + seconds))
    assert (name, rep["reason"]) == ("first", "worse_somewhere") and min(abs(at - 35.0) for at in rep["blocks_worse_at_s"]) < 0.5
    assert s.choose(first, s.T)[0] == "second"
