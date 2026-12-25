"""The hand of the simulated "record and move" calibration: the scanner moved over the board lying still on the table.

:class:`SweepTour` gives the board's pose in the camera at any time from 0 on (:class:`~ohs.sim.board_camera.SimBoardCamera`,
script ``"sweep"``), made up as it goes, a quarter of a second at a time: the scanner holds still, then moves at a hand's speed
and shake from place to place, near and far, tilted each way, in an order that depends on the seed, and turns quicker when it is
asked to. :meth:`SweepTour.hint` is what the app asks for (an entry of :func:`ohs.app.calib_sweep.missing_views` and its
like): the next place is then one that gives it. ``habit``: a person who gets something wrong and does not listen (the tests').
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ohs.geometry import make_se3, so3_exp
from ohs.sim.trajectory import so3_exp_batch

__all__ = ["SweepTour", "HABITS"]

RATE = 400.0  # poses a second, straight between them
CHUNK_S = 0.25
STILL_S = 2.6
TURN_S = 14.0
SMOOTH_S = 0.5  # a hand turns a corner over this long
SPEED_PX_S = 75.0  # the board's corners in the picture (1280 px wide)
SHAKE_MM, SHAKE_DEG = 0.15, 0.02
SPOTS = ((.5, .5), (.2, .22), (.5, .2), (.8, .22), (.84, .5), (.8, .78), (.5, .8), (.2, .78), (.16, .5))
DISTANCES_MM = (235.0, 340.0, 440.0)
WAY = {"down": 0.0, "left": 90.0, "up": 180.0, "right": 270.0}  # the in-plane axis that turns the printed face there
#: what a person gets wrong: (speed px/s, the change to each place (u, v, z, tilt, way, roll), do they listen)
HABITS: dict[str, Any] = {
    "good": (SPEED_PX_S, lambda k: k, True),
    "fast": (520.0, lambda k: k, False),
    "side": (SPEED_PX_S, lambda k: (min(k[0], .38), *k[1:]), False),
    "flat": (SPEED_PX_S, lambda k: (*k[:3], 5.0, *k[4:]), False),
    "far": (SPEED_PX_S, lambda k: (*k[:2], 560.0 + 0.2 * (k[2] - 340.0), *k[3:]), False),
    "noturn": (SPEED_PX_S, lambda k: k, True),
}


class SweepTour:
    """Module docstring. Thread-safe."""

    def __init__(self, K: np.ndarray, size: tuple[int, int], board_mm: tuple[float, float], *, baseline: float = 60.0,
                 seed: int = 0, habit: str = "good") -> None:
        self.K, self.size = np.asarray(K, np.float64), (int(size[0]), int(size[1]))
        self.half = np.array([board_mm[0] / 2, board_mm[1] / 2, 0.0])
        self.speed, self._change, self.listens = HABITS[habit]
        self.habit, self._shift = habit, float(self.K[0, 0]) * float(baseline) / self.size[0]
        self._rng = np.random.default_rng([int(seed), 41])
        self._lock = threading.RLock()
        x, y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
        self._corners = np.stack([x.ravel() * self.half[0], y.ravel() * self.half[1], np.zeros(9)], axis=1)
        order = [(s, z) for z in DISTANCES_MM for s in SPOTS]
        ways = self._rng.permutation(4)
        self._keys = [(*order[i][0], order[i][1], 27.0, 90.0 * ways[k % 4], (-12.0, 0.0, 12.0)[k % 3])
                      for k, i in enumerate(self._rng.permutation(len(order)))]
        self._next = 0
        self._ph, self._f = self._rng.uniform(0, 6.28, (6, 3)), self._rng.uniform(1.5, 5.0, (6, 3))
        n = int(SMOOTH_S * RATE)
        self._w = np.hanning(n + 2)[1:-1]
        self._w /= self._w.sum()
        self._asked: dict | None = None
        self._start = self._param((*self._rng.uniform(.4, .6, 2), self._rng.uniform(290.0, 380.0), self._rng.uniform(0.0, 12.0),
                                   self._rng.uniform(0.0, 360.0), self._rng.uniform(-10.0, 10.0)))
        self._middle = self._param((.5, .5, 330.0, 5.0, 0.0, 0.0))
        self._path = np.tile(self._start, (n, 1))  # the target's path, SMOOTH_S ahead of the pose made from it
        self._turn = np.zeros((n, 3))  # the quick turning's own rotation, added to it
        self._x = np.zeros((0, 6))  # the poses, RATE a second from time 0
        self._still(STILL_S)
        self.turned = 0  # how often it turned

    # ------------------------------------------------------------------ what the app says
    def hint(self, entry: dict | None) -> None:
        with self._lock:
            self._asked = dict(entry) if entry else None

    def restart(self) -> None:
        """Back over the board's middle, hold still, then go on."""
        with self._lock:
            self._path, self._turn = self._path[:max(len(self._x), 1) + len(self._w)], self._turn[:max(len(self._x), 1) + len(self._w)]
            self._go(self._start, max(self.speed, 150.0) if self.listens else self.speed)
            self._still(STILL_S)

    # ------------------------------------------------------------------ the pose
    def T_cb(self, t: Any) -> np.ndarray:
        """The board's pose(s) in frame C at time(s) ``t`` (N, 4, 4)."""
        t = np.maximum(np.atleast_1d(np.asarray(t, np.float64)), 0.0)
        with self._lock:
            while len(self._x) < float(t.max()) * RATE + 2:
                self._more()
            k = np.minimum(np.floor(t * RATE).astype(int), len(self._x) - 2)
            a = (t * RATE - k)[:, None]
            x = (1.0 - a) * self._x[k] + a * self._x[k + 1]
        shake = np.sin(2 * np.pi * self._f[None] * t[:, None, None] + self._ph[None]).sum(2)
        x[:, :3] += SHAKE_MM * shake[:, :3]
        x[:, 3:] += np.radians(SHAKE_DEG) * shake[:, 3:]
        R = so3_exp_batch(x[:, 3:])
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = R, x[:, :3] - R @ self.half
        return T

    def poses(self, t: Any) -> np.ndarray:
        """The scanner's pose(s) in the world, the board lying face up (``ohs.sim.imu``'s trajectory)."""
        T = self.T_cb(t)
        out = np.tile(np.eye(4), (len(T), 1, 1))
        R = np.swapaxes(T[:, :3, :3], 1, 2)
        out[:, :3, :3], out[:, :3, 3] = R, -np.einsum("nij,nj->ni", R, T[:, :3, 3])
        return make_se3(np.diag([1.0, -1.0, -1.0])) @ out

    def pose(self, t: float) -> np.ndarray:
        return self.poses([t])[0]

    def px_moved(self, t0: float, t1: float) -> float:
        """How far the board's corners move in the picture from one time to the other."""
        a, b = (self._project(T[:3, 3] + (self._corners + self.half) @ T[:3, :3].T) for T in self.T_cb([t0, t1]))
        return float(np.linalg.norm(a - b, axis=1).max())

    # ------------------------------------------------------------------ making it up
    def _project(self, P: np.ndarray) -> np.ndarray:
        return P[..., :2] / np.maximum(P[..., 2:], 1.0) * self.K[0, 0]

    def _param(self, key: tuple) -> np.ndarray:
        """The board centre (mm) and rotation vector of a place ``(u, v, distance, tilt, way, roll)``."""
        import cv2

        u, v, z, tilt, way, roll = key
        c = z * np.array([(u * self.size[0] - self.K[0, 2]) / self.K[0, 0], (v * self.size[1] - self.K[1, 2]) / self.K[1, 1], 1.0])
        a = np.radians(way)
        R = so3_exp(np.array([np.cos(a), np.sin(a), 0.0]) * np.radians(tilt)) @ so3_exp(np.array([0.0, 0.0, np.radians(roll)]))
        return np.r_[c, cv2.Rodrigues(R)[0].ravel()]

    def _append(self, path: np.ndarray, turn: np.ndarray | None = None) -> None:
        self._path = np.concatenate([self._path, path])
        self._turn = np.concatenate([self._turn, np.zeros((len(path), 3)) if turn is None else turn])

    def _still(self, seconds: float) -> None:
        self._append(np.tile(self._path[-1], (int(seconds * RATE), 1)))

    def _go(self, to: np.ndarray, speed: float) -> None:
        a = self._path[-1]
        s = np.linspace(0.0, 1.0, 25)[:, None]
        x = (1.0 - s) * a + s * to
        uv = self._project(np.einsum("nij,kj->nki", so3_exp_batch(x[:, 3:]), self._corners) + x[:, None, :3])
        px = float(np.linalg.norm(np.diff(uv, axis=0), axis=2).max(axis=1).sum()) * 1280.0 / self.size[0]
        n = max(2, int(px / (speed * self._rng.uniform(0.8, 1.15)) * RATE))
        s = np.arange(1, n + 1)[:, None] / n
        self._append((1.0 - s) * a + s * to)

    def _quick(self) -> None:
        """Quick turning about every axis over the board's middle."""
        self.turned += 1
        self._go(self._middle, self.speed)
        g = np.arange(int(TURN_S * RATE)) / RATE
        env = np.clip(np.minimum(g, TURN_S - g), 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)
        way = self._rng.choice([-1.0, 1.0], 3)
        turn = np.stack([w * np.radians(a) * env * np.sin(2 * np.pi * f * g) for w, a, f in zip(way, (18, 18, 22), (.42, .33, .27))], axis=1)
        self._append(np.tile(self._path[-1], (len(g), 1)), turn)

    def _place(self) -> tuple:
        """The next place: what the app asks for, else the next one of the tour."""
        u, v, z, tilt, way, roll = self._keys[self._next % len(self._keys)]
        h = self._asked if self.listens else None
        what = (h or {}).get("what")
        off = lambda: float(self._rng.uniform(-0.05, 0.05))  # noqa: E731
        if what == "place":
            c, r = h["where"]
            u, v = (c + .5) / 3 + off(), (r + .5) / 3 + off()
            if h.get("picture") == "right":
                u += self._shift / z
        elif what == "tilt":
            tilt, way = 29.0, WAY[h["where"]]
        elif what == "distance":
            z = {"near": 240.0, "middle": 345.0, "far": 440.0}[h["where"]] + 200.0 * off()
        elif what == "laser":
            z = {"near": 203.0, "far": 420.0}.get(h.get("distance"), 300.0)
            u, v, tilt = .5 + 2 * off(), .5 + 2 * off(), self._rng.uniform(3.0, 15.0)  # flat enough for every line to reach the margin
        elif what == "board":
            u, v, tilt = .5, .5, 8.0
        else:
            self._next += 1
        return self._change((u, v, z, tilt, way, roll))

    def _more(self) -> None:
        """Another :data:`CHUNK_S` of poses."""
        n = int(CHUNK_S * RATE)
        lag = len(self._w)
        while len(self._path) < len(self._x) + n + lag:
            h = self._asked if self.listens else None
            if h and h.get("what") == "turning" and self.habit != "noturn":
                self._quick()
            else:
                self._go(self._param(self._place()), self.speed * (0.6 if (h or {}).get("what") == "slower" else 1.0))
        i = len(self._x)
        full = self._path[i:i + n + lag - 1]
        x = np.stack([np.convolve(full[:, k], self._w, mode="valid") for k in range(6)], axis=1)[:n]
        x[:, 3:] += self._turn[i + lag // 2:i + lag // 2 + len(x)]
        self._x = np.concatenate([self._x, x])
