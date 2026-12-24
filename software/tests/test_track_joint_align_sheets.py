"""What the joint solve says about the sheets of light (``ohs.track.joint_align``): made-up scan, true path, sheets a little off.

* A sheet measured by the right camera moves its points along that camera's line of sight (``eyes``): the plane found is then the true one.
* The stated doubt of the planes (``sheets_cov``) covers what is left.
* One error common to all sheets (``sheets="z2"``) is found as one number."""
from __future__ import annotations

import numpy as np
import pytest

from laser_paths import laser_scan, over, placed, relief, sheets

from ohs.geometry import so3_exp
from ohs.track import joint_align as J

EYE = np.array([-60.0, 0.0, 0.0])  # the other camera, twice as far from sheet 0 (which starts at x = +60) as the first


def cut(X, eye, n, m):
    d = X - eye
    return eye + d * ((m - n @ eye) / (d @ n))[:, None]


@pytest.fixture(scope="module")
def scan():
    t, T = over(60.0)
    X, F, S = laser_scan(relief, t, T)
    return t, T, X, F, S


def solve(scan, P, **kw):
    t, T, _, F, S = scan
    rows = [(k, float(t[k]), True, T[k]) for k in range(len(t))]
    return J.joint_align(placed(P, F, T).astype(np.float32), F, t, rows, {k: T[k] for k in range(len(t))}, [], laser=S, **kw)[1]


def moved(rep, P, S, k, eye):
    """the points of sheet ``k`` on the plane found"""
    a, (off, *tilt) = np.array(rep["sheet_planes"][k]), rep["sheets_off"][k]
    n = a[0] + a[1:].T @ np.array(tilt) / 250.0
    return cut(P[S == k], eye, n, float((P[S == k] @ a[0]).mean()) + off)


def test_a_sheet_seen_by_the_other_camera_is_found_along_its_own_line_of_sight(scan):
    _, _, X, _, S = scan
    n, _ = sheets()[0]
    q = so3_exp(np.radians(0.6) * np.array([0.0, 1.0, 0.0])) @ n
    P = X.copy()
    P[S == 0] = cut(X[S == 0], EYE, q, float((X[S == 0] @ n).mean()) + 1.0)
    before = np.median(np.linalg.norm(P - X, axis=1)[S == 0])
    rep = solve(scan, P, eyes={0: EYE})
    left = np.median(np.linalg.norm(moved(rep, P, S, 0, EYE) - X[S == 0], axis=1))
    sd = np.sqrt(np.diag(np.array(rep["sheets_cov"])))
    old = solve(scan, P)  # along the first camera's line of sight, as it was
    left_old = np.median(np.linalg.norm(moved(old, P, S, 0, np.zeros(3)) - X[S == 0], axis=1))
    print("METRICS eyes", before, left, left_old, sd.round(3))
    assert before > 3.0  # two sigmas of what the solve expects of a sheet: a tenth may stay
    assert left < 0.1 * before and left < 0.7 * left_old
    assert np.all(np.isfinite(sd)) and np.all(sd > 0) and np.array(rep["sheets_cov"]).shape == (6, 6)


def test_one_common_error_is_found_as_one_number(scan):
    _, _, X, _, _ = scan
    P = X * (1.0 - X[:, 2:] / 250.0 ** 2)  # every point 1 mm too near at 250 mm, growing with the square of the distance
    rep = solve(scan, P, params=J.JointParams(sheets="z2"))
    sd = float(np.sqrt(np.array(rep["sheets_cov"])[0, 0]))
    print("METRICS common", rep["common"], sd)
    assert abs(rep["common"] - 1.0) < 0.3 and sd < 0.4
