"""Laser points of a made-up scan, for ``test_track_path_choice``: two sheets of light in the camera's frame, a surface
given by a function, a camera path of any length. The points are triangulated as the program does it (the point's line of
sight cut with the *calibrated* sheet), so a sheet that is a little off gives the error it really gives."""
from __future__ import annotations

import numpy as np

from ohs.geometry import make_se3, so3_exp

LEVER, AIM = 60.0, 250.0  # a laser sits this far from the camera and its sheet crosses the view there (mm)
DOWN = np.diag([1.0, -1.0, -1.0])  # a camera above the part, looking down


def relief(X):
    """A plate with bumps and dents in every direction: height above it (mm)."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    return z - 6.0 * np.sin(x / 17.0) * np.cos(y / 21.0) - 3.0 * np.sin((x + 2 * y) / 13.0)


def plate(X):
    return X[..., 2]


def cylinder(X, r=40.0):
    """A plain round bar along y."""
    return np.hypot(X[..., 0], X[..., 2]) - r


def over(seconds, fps=10.0, turn=0.0):
    """A camera 250 mm above, going to and fro over 120 x 80 mm, a little tilted: ``(times, T_wc)``."""
    t = np.arange(int(seconds * fps)) / fps
    T = [make_se3(so3_exp([0.2 * np.sin(0.31 * s), 0.2 * np.cos(0.23 * s), turn + 0.3 * np.sin(0.11 * s)]) @ DOWN,
                  [60 * np.sin(0.61 * s) + 50 * np.sin(0.2 * np.cos(0.23 * s)), 40 * np.sin(0.37 * s + 1.0), 250.0]) for s in t]
    return t, np.stack(T)


def around(seconds, fps=10.0, turns=4.0):
    """A camera going round the y axis at 250 mm from the bar's surface."""
    t = np.arange(int(seconds * fps)) / fps
    T = []
    for s in t:
        a = 2 * np.pi * turns * s / seconds
        R = so3_exp([0.0, a, 0.0])
        T.append(make_se3(R @ DOWN, R @ [0.0, 30 * np.sin(0.4 * s), 290.0]))
    return t, np.stack(T)


def sheets(off_deg=0.0, off_mm=0.0):
    """The two sheets as ``(normal, distance)`` in the camera's frame; the first turned and moved by this much."""
    out = []
    for k, (o, along) in enumerate((([LEVER, 0.0, 0.0], [0.0, 1.0, 0.0]), ([0.0, LEVER, 0.0], [1.0, 0.0, 0.0]))):
        o, along = np.array(o), np.array(along)
        n = np.cross([-o[0], -o[1], AIM], along)
        n /= np.linalg.norm(n)
        d = float(n @ o)
        if k == 0:
            n = so3_exp(np.radians(off_deg) * along) @ n
            d = float(n @ o) + off_mm
        out.append((n, d))
    return out


def laser_scan(surface, times, T_true, *, off_deg=0.0, off_mm=0.0, noise=0.03, half_mm=40.0, n=60, seed=0, far=330.0):
    """``(points in the camera's frame (N,3), frame number (N,), which sheet (N,))``."""
    rng = np.random.default_rng(seed)
    used = sheets(off_deg, off_mm)
    s = np.linspace(-half_mm, half_mm, n)
    P, F, S = [], [], []
    for f, T in enumerate(T_true):
        for k in (0, 1):
            def at(z):
                a = LEVER * (1.0 - z / AIM)
                return np.stack([a, s, z] if k == 0 else [s, a, z], axis=1)

            g = lambda z: surface(at(z) @ T[:3, :3].T + T[:3, 3])  # noqa: E731
            lo, hi = np.full(n, 150.0), np.full(n, far)
            glo, ghi = g(lo), g(hi)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                up = g(mid) > 0
                lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            ok = (glo > 0) & (ghi < 0)
            X = at(0.5 * (lo + hi))[ok]
            ray = X / X[:, 2:]
            m, d = used[k]
            z = d / (ray @ m) + rng.normal(0.0, noise, len(X))
            P.append(ray * z[:, None])
            F.append(np.full(len(X), f))
            S.append(np.full(len(X), k, np.uint8))
    return np.concatenate(P), np.concatenate(F), np.concatenate(S)


def placed(P, F, T):
    return np.einsum("nij,nj->ni", T[F, :3, :3], P) + T[F, :3, 3]


def bent(times, T, mm, a=0.35, b=0.65, along=(0.0, 0.0, 1.0), deg=0.0, axis=(1.0, 0.0, 0.0), centre=(0.0, 0.0, 0.0)):
    """``T`` moved by ``mm`` along ``along`` (world) and turned by ``deg`` about ``axis`` through ``centre`` between the
    shares ``a`` and ``b`` of the scan, coming and going within a twentieth of it."""
    u = (times - times[0]) / (times[-1] - times[0])
    w = np.clip(np.minimum(u - a, b - u) / 0.05 + 0.5, 0.0, 1.0)
    out = T.copy()
    c = np.asarray(centre, float)
    for k in np.flatnonzero(w):
        R = so3_exp(np.radians(deg) * w[k] * np.asarray(axis, float))
        out[k] = make_se3(R, c - R @ c + w[k] * mm * np.asarray(along, float)) @ T[k]
    return out
