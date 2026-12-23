"""Accumulation of laser-line points in the world frame.

:class:`LaserCloud` collects the per-frame laser points (camera frame ``C``, mm, as produced by
``ohs.vision.laser.laser_points``) together with the frame pose ``T_wc`` and stores them in the
world frame, grouped by laser name (``"vertical"`` / ``"horizontal"`` or any other label).

:meth:`LaserCloud.points` merges everything with voxel-average downsampling: points falling into
the same ``voxel_mm`` cube are replaced by their mean, which both thins the cloud and averages
the sub-pixel noise of repeated passes. ``min_count`` can additionally drop voxels seen fewer
than N times (isolated outliers).

:meth:`LaserCloud.lines` and :func:`save_laser_lines` keep the raw points with the laser frame each came from
(``laser_lines.npz`` beside ``laser_points.ply``, X4r-11): "Refine with lasers" checks its correction with one half
of the frames against the other (:func:`ohs.mesh.anchor_to_points`' ``halves``). :func:`load_laser_lines` reads it
back only when it belongs to the ``laser_points.ply`` beside it (written together, so at the same poses).
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from ohs.geometry import transform_points

__all__ = ["LASER_LINES", "LaserCloud", "load_laser_lines", "save_laser_lines", "voxel_average"]

log = logging.getLogger(__name__)

#: the laser points per frame beside a stage's ``laser_points.ply`` (:func:`save_laser_lines`)
LASER_LINES = "laser_lines.npz"
_LINES_VERSION = 2  # 2: with each frame's time and recording (X4r-11: the frame halves are blocks of time)

_KEY_BITS = 21  # per axis: +-2^20 voxels (+-210 m at 0.2 mm)
_KEY_OFF = 1 << (_KEY_BITS - 1)


def voxel_average(P: np.ndarray, voxel_mm: float, min_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Mean point of every occupied ``voxel_mm`` cube; returns ``(points (M,3), counts (M,))``."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0:
        return P.copy(), np.zeros(0, dtype=np.int64)
    k = np.floor(P / float(voxel_mm)).astype(np.int64) + _KEY_OFF
    if k.min() < 0 or k.max() >= (1 << _KEY_BITS):
        raise ValueError("points too far from the origin for this voxel size")
    key = (k[:, 0] << (2 * _KEY_BITS)) | (k[:, 1] << _KEY_BITS) | k[:, 2]
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.stack([np.bincount(inv, weights=P[:, a], minlength=len(counts)) for a in range(3)], axis=1)
    out /= counts[:, None]
    keep = counts >= int(min_count)
    return out[keep], counts[keep]


class LaserCloud:
    """World-frame laser point accumulator (mm)."""

    def __init__(self) -> None:
        self._chunks: dict[str, list[np.ndarray]] = {}
        self._frames: dict[str, list[int]] = {}  # per chunk: the number of the frame it came with (lines())
        self._times: list[float] = []  # per frame number: its time (s; NaN: not given)
        self._sources: list[int] = []  # ... and which recording it came from (:meth:`new_source`)
        self._eyes: list[np.ndarray] = []  # ... and where its camera was (:meth:`frame_eyes`)
        self._source = 0
        self._n_frames = 0
        self._n_additions = 0

    def __len__(self) -> int:
        """Number of raw (not downsampled) points."""
        return int(sum(c.shape[0] for chunks in self._chunks.values() for c in chunks))

    @property
    def names(self) -> list[str]:
        return list(self._chunks)

    @property
    def n_frames(self) -> int:
        """Number of frames that contributed points: each :meth:`add_frame` and each lone :meth:`add` call
        that added any (a frame with several laser lines counts once; frames at the same pose count apart)."""
        return self._n_frames

    @property
    def n_additions(self) -> int:
        """Number of point batches added (one per laser line of a frame, or per lone :meth:`add`)."""
        return self._n_additions

    def clear(self) -> None:
        self._chunks.clear()
        self._frames.clear()
        self._times.clear()
        self._sources.clear()
        self._eyes.clear()
        self._source = 0
        self._n_frames = 0
        self._n_additions = 0

    def add(self, pts_c: np.ndarray, T_wc: np.ndarray, name: str = "laser", t: float | None = None) -> int:
        """Add camera-frame points ``pts_c`` (N,3) seen at pose ``T_wc`` as one frame; NaN rows are skipped.
        A frame with several laser lines: :meth:`add_frame`. ``t``: the frame's time (s, the recording's clock).

        Returns the number of points added.
        """
        return self._count(self._add(pts_c, T_wc, name, self._n_frames), t, T_wc)

    def add_frame(self, pts_c: Mapping[str, np.ndarray], T_wc: np.ndarray, t: float | None = None) -> int:
        """Add one frame's camera-frame points per laser name (``{name: (N,3)}``) seen at pose ``T_wc``; NaN rows
        are skipped. The frame counts once in :attr:`n_frames` when any line gave points. ``t``: the frame's time
        (s, the recording's clock).

        Returns the number of points added.
        """
        return self._count(sum(self._add(P, T_wc, name, self._n_frames) for name, P in pts_c.items()), t, T_wc)

    def new_source(self) -> None:
        """The frames added from now on come from another recording (a merge): its clock is not this one's."""
        self._source += 1

    def frame_times(self) -> tuple[np.ndarray, np.ndarray]:
        """Per frame number (:meth:`lines`): its time (s, float64; NaN where none was given) and its recording
        (int32, 0, 1, ... as :meth:`new_source` counted them)."""
        return np.asarray(self._times, dtype=np.float64), np.asarray(self._sources, dtype=np.int32)

    def frame_eyes(self) -> np.ndarray:
        """Per frame number (:meth:`lines`): the camera's centre in the world, mm ((F,3) float32), at the pose its
        points were added with. The points of a frame were seen from there: a face turned away from it is not theirs."""
        return np.asarray(self._eyes, dtype=np.float32).reshape(-1, 3)

    def _count(self, n: int, t: float | None, T_wc: np.ndarray) -> int:
        if n > 0:
            self._times.append(float("nan") if t is None else float(t))
            self._sources.append(self._source)
            self._eyes.append(np.asarray(T_wc, dtype=np.float64).reshape(4, 4)[:3, 3].astype(np.float32))
            self._n_frames += 1
        return n

    def _add(self, pts_c: np.ndarray, T_wc: np.ndarray, name: str, frame: int) -> int:
        P = np.asarray(pts_c, dtype=np.float64).reshape(-1, 3)
        P = P[np.all(np.isfinite(P), axis=1)]
        if len(P) == 0:
            return 0
        T = np.asarray(T_wc, dtype=np.float64).reshape(4, 4)
        self._chunks.setdefault(name, []).append(transform_points(T, P))
        self._frames.setdefault(name, []).append(int(frame))
        self._n_additions += 1
        return int(len(P))

    def raw_counts(self) -> dict[str, int]:
        """Number of raw points per laser name (without joining the chunks)."""
        return {n: int(sum(c.shape[0] for c in chunks)) for n, chunks in self._chunks.items()}

    def raw_points(self, names: Iterable[str] | None = None) -> np.ndarray:
        """All accumulated world points (N,3), optionally only for the given laser names."""
        sel = self.names if names is None else [n for n in names if n in self._chunks]
        chunks = [c for n in sel for c in self._chunks[n]]
        return np.concatenate(chunks) if chunks else np.zeros((0, 3))

    def lines(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """The raw world points with where each came from: ``(P (N,3) float32, frame (N,) int32, laser (N,) uint8,
        names)``. ``frame`` numbers the frames that gave points in the order they were added (0, 1, 2, ...; not the
        recording's frame numbers, which a frame step can make all odd); ``laser`` indexes ``names``."""
        names = self.names
        P, fr, la = [], [], []
        for k, n in enumerate(names):
            for c, f in zip(self._chunks[n], self._frames[n]):
                P.append(c.astype(np.float32))
                fr.append(np.full(len(c), f, dtype=np.int32))
                la.append(np.full(len(c), k, dtype=np.uint8))
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8), names
        return np.concatenate(P), np.concatenate(fr), np.concatenate(la), names

    def points(self, voxel_mm: float | None = 0.2, names: Iterable[str] | None = None,
               min_count: int = 1) -> np.ndarray:
        """Merged world points (M,3), voxel-averaged with ``voxel_mm`` (``None``/0 = raw)."""
        P = self.raw_points(names)
        if not voxel_mm or voxel_mm <= 0 or len(P) == 0:
            return P
        out, _ = voxel_average(P, voxel_mm, min_count)
        return out

    def save_ply(self, path: str | Path, voxel_mm: float | None = 0.2, names: Iterable[str] | None = None,
                 min_count: int = 1) -> Path:
        """Write :meth:`points` as a binary PLY (no normals)."""
        from ohs.track.export import save_points_ply  # noqa: PLC0415 (keeps import graph flat)

        P = self.points(voxel_mm, names, min_count)
        log.info("LaserCloud: %d raw points -> %d after %s mm voxel averaging", len(self), len(P), voxel_mm)
        return save_points_ply(path, P)


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def save_laser_lines(path: str | Path, cloud: LaserCloud, cloud_ply: str | Path,
                     keep: np.ndarray | None = None, lines: tuple | None = None) -> dict:
    """Write the cloud's raw points per frame (:meth:`LaserCloud.lines`; ``keep``: a mask over them, e.g. without
    the table's) as ``laser_lines.npz``: ``points`` (N,3) float32 world mm, ``frame`` int32, ``laser`` uint8 (an
    index into ``names``), per frame number its time ``frame_time`` (float64 s) and recording ``frame_source`` (int32,
    :meth:`LaserCloud.frame_times`) and camera centre ``frame_eye`` ((F,3) float32 world mm,
    :meth:`LaserCloud.frame_eyes`), and the SHA-1 of ``cloud_ply``, the ``laser_points.ply`` written beside it from the same
    cloud (:func:`load_laser_lines` reads the file only with that one); ``lines``: ``cloud.lines()`` when the caller
    has it already. Returns ``{"points", "bytes"}``."""
    path = Path(path)
    P, fr, la, names = lines if lines is not None else cloud.lines()
    if keep is not None:
        keep = np.asarray(keep, dtype=bool).reshape(-1)
        P, fr, la = P[keep], fr[keep], la[keep]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:  # np.savez on a name would add ".npz"
        np.savez(fh, version=np.int32(_LINES_VERSION), points=np.asarray(P, np.float32),
                 frame=np.asarray(fr, np.int32), laser=np.asarray(la, np.uint8), names=np.array(names if names else [""], dtype=str),
                 frame_time=cloud.frame_times()[0], frame_source=cloud.frame_times()[1],
                 frame_eye=cloud.frame_eyes(),
                 cloud_sha1=np.array(_file_sha1(Path(cloud_ply))))
    tmp.replace(path)
    return {"points": int(len(P)), "bytes": int(path.stat().st_size)}


def load_laser_lines(path: str | Path, cloud_ply: str | Path) -> tuple[dict | None, str]:
    """``(lines, why)``: the file :func:`save_laser_lines` wrote (``{"points" (N,3) float32, "frame" (N,) int32,
    "laser" (N,) uint8, "names", "frame_time" (F,) float64 s, "frame_source" (F,) int32, "frame_eye" (F,3) float32}``, as stored; the first
    two per frame number are None in a file of version 1, which has no times, and ``frame_eye`` in one written before
    2026-12-23) and ``""``; or ``None`` and why not (missing, damaged, or written with another
    ``laser_points.ply`` than ``cloud_ply``: then its poses may not be the mesh's)."""
    path, cloud_ply = Path(path), Path(cloud_ply)
    if not path.is_file():
        return None, f"no {path.name}"
    if not cloud_ply.is_file():
        return None, f"no {cloud_ply.name} beside {path.name}"
    try:
        with np.load(path, allow_pickle=False) as z:
            version = int(z["version"])
            if version not in (1, _LINES_VERSION):
                return None, f"{path.name} has version {version}"
            P, fr, la = z["points"], z["frame"], z["laser"]
            ft, fs = (z["frame_time"], z["frame_source"]) if version >= 2 else (None, None)
            eye = z["frame_eye"] if version >= 2 and "frame_eye" in z.files else None
            names = [str(n) for n in z["names"]]
            sha = str(z["cloud_sha1"])
    except Exception as exc:  # noqa: BLE001 - a damaged file of any kind: the caller goes on without it
        return None, f"{path.name} could not be read ({type(exc).__name__})"
    if (P.dtype != np.float32 or fr.dtype != np.int32 or la.dtype != np.uint8 or P.ndim != 2 or P.shape[1] != 3
            or fr.shape != (len(P),) or la.shape != (len(P),)):
        return None, f"{path.name} is inconsistent"
    if not np.isfinite(P).all() or (len(la) and int(la.max()) >= len(names)) or (len(fr) and int(fr.min()) < 0):
        return None, f"{path.name} holds invalid values"
    if ft is not None and (ft.dtype != np.float64 or fs.dtype != np.int32 or ft.shape != fs.shape or ft.ndim != 1
                           or (len(fr) and int(fr.max()) >= len(ft))):
        return None, f"{path.name} has inconsistent frame times"
    if eye is not None and (eye.dtype != np.float32 or eye.shape != (len(ft), 3)):
        return None, f"{path.name} has inconsistent camera places"
    if sha != _file_sha1(cloud_ply):
        return None, f"{path.name} belongs to another {cloud_ply.name} (the poses may have changed)"
    return {"points": P, "frame": fr, "laser": la, "names": names, "frame_time": ft, "frame_source": fs,
            "frame_eye": eye}, ""
