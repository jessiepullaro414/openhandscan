"""Recording folder format (ARCHITECTURE.md section 6): write live/simulated sessions, read them back.

```
<rec>/meta.json, frames.csv, frames/000000.png (side-by-side gray, raw), imu.csv, events.csv,
      calibration.json (optional), ground_truth/poses.csv + ground_truth/depth/000000.npy (optional)
```
PNG encoding runs on a small thread pool (cv2.imwrite releases the GIL) so recording keeps up
with the camera.

``events.csv`` kinds: ``button`` (``down`` / ``up``), ``cut`` (``"t0,t1"``, a trimmed span) and
``temperature`` (the IMU chip in degC, about once a second, firmware 1.1+). When a recording has
temperatures, :meth:`RecordingWriter.close` also writes their summary to ``meta.json``
(``temperature_c``: ``first``, ``last``, ``min``, ``max``, ``n``).

A frame whose file could not be written (a full disk) is not listed in ``frames.csv``: its row goes
to ``frames_failed.csv`` (``index, t_host, file, error``) when the failure is found, and
:meth:`RecordingWriter.close` adds ``incomplete: true`` and ``n_frames_failed`` to ``meta.json``
(``n_frames`` stays the number of frames handed to the writer) before it raises the first failure.
The other frames keep their indices and timestamps, so the gap shows. ``meta.json`` is replaced
whole (temporary file, then a rename); :class:`RecordingReader` reads one that does not parse as
empty and sets :attr:`RecordingReader.meta_damaged`.

**What light a frame holds** (its *kind*, :data:`FRAME_KINDS`): ``both`` (the dots and the laser lines
for the whole exposure, as every recording before kinds), ``dots`` (dots only), ``lasers`` (laser lines
only), ``mixed`` (both, each for part of the exposure: the emitters were switched inside it) and
``dark`` (no emitter lit). A writer made with ``kinds=True`` adds a fourth column ``kind`` to
``frames.csv`` (and to ``frames_failed.csv``) and the count of each kind to ``meta.json``
(``frame_kinds``); :meth:`RecordingWriter.write_frame` takes each frame's kind. The kind is a column of
the frame's own row, not a file of its own, so it is written in the same line as the frame (a crash
can not leave a frame without its kind or a kind without its frame), the rows' crash and failed-write
handling covers it as it is, and code that reads the rows by column name (``csv.DictReader``) or
copies them whole (the server's thinning) keeps working. A writer without ``kinds`` writes the files
exactly as before; :meth:`RecordingReader.kinds` reads a recording without the column as all ``both``.

**Frame files** (:data:`FRAME_FORMATS`). Every frame's file is named in its ``frames.csv`` row and read with
``cv2.imread``, whatever its extension, so a reader needs nothing to know the format. A writer made with
``frame_format="pgm"`` writes ``000123.pgm`` (uncompressed, the same pixels bit for bit) and says so in ``meta.json``
(``frame_format``); :meth:`RecordingWriter.use_png` switches it to PNG for the frames that follow (``frame_format``
``mixed``, ``frame_format_switch`` says when and why). A writer made without ``frame_format`` writes PNG files and
``meta.json`` as before. :func:`compact_recording` turns a recording's ``pgm`` files into PNG files afterwards
(compression level 1, as a scan's PNG files are written), chunk by chunk; :class:`RecordingCompactor` runs it in the
background. A reader that listed a frame's ``.pgm`` file before it was compacted reads its ``.png`` file instead.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import math
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np

from ohs.types import Event, ImuSample, ScannerCalibration, StereoFrame

__all__ = ["RecordingWriter", "RecordingReader", "FORMAT_VERSION", "FRAME_KINDS", "FRAME_FORMATS", "recorded_frame_rate",
           "effective_frame_step", "needs_compaction", "compact_recording", "find_uncompressed",
           "RecordingCompactor", "COMPACT_WORKERS", "trim_torn_tail", "TORN_ROWS_FILE"]

log = logging.getLogger(__name__)
FORMAT_VERSION = 1
#: what light a frame holds (module docstring); ``both`` is every frame of a recording without kinds
FRAME_KINDS = ("both", "dots", "lasers", "mixed", "dark")
#: the frame files a writer can write (module docstring, "Frame files"): ``png`` (compression level ``png_compression``,
#: every recording before formats) and ``pgm`` (uncompressed: about a tenth of the processor time, 2.7 times the disk)
FRAME_FORMATS = ("png", "pgm")
#: ``cv2.imwrite`` parameters of a ``pgm`` frame file (binary P5, as OpenCV writes it by default)
_PGM_PARAMS = [cv2.IMWRITE_PXM_BINARY, 1]
#: the threads :func:`compact_recording` uses at most (each at a low priority)
COMPACT_WORKERS = 2


def recorded_frame_rate(frame_times: Iterable[float] | np.ndarray) -> float | None:
    """Frames per second of a recording: 1 / the median time between its frames (``RecordingReader.times()``,
    not the metadata). ``None`` for fewer than 2 frames."""
    t = np.asarray(list(frame_times) if not isinstance(frame_times, np.ndarray) else frame_times, dtype=np.float64)
    t = t.reshape(-1)
    t = t[np.isfinite(t)]
    if len(t) < 2:
        return None
    dt = float(np.median(np.diff(np.sort(t))))
    return 1.0 / dt if dt > 0 else None


def effective_frame_step(frame_times: Iterable[float] | np.ndarray, frame_step: int,
                         max_frame_rate: float) -> tuple[int, float | None]:
    """``(smallest gap between processed frames, recorded frame rate)``.

    With ``max_frame_rate > 0`` the gap is ``max(frame_step, round(recorded rate / max_frame_rate))``
    (at least 1, halves round up): every 2nd frame of a 60 fps recording at 30, every frame of a
    30 fps one. With ``max_frame_rate = 0``, or when the rate can not be measured, it is
    ``frame_step``.
    """
    step = max(1, int(frame_step))
    rate = recorded_frame_rate(frame_times)
    if max_frame_rate > 0 and rate is not None:
        step = max(step, int(math.floor(rate / float(max_frame_rate) + 0.5 + 1e-6)))  # 1e-6: a measured 1.5 is 1.4999...
    return step, rate


def _celsius(value: object) -> float | None:
    """A ``temperature`` event's value in degC, or None if it is not a finite number."""
    try:
        c = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return c if math.isfinite(c) else None


def _read_text(path: Path) -> str:
    """A text file of a recording, with its line ends as they are. Windows refuses to open a file just while the
    compactor puts a new one in its place (:func:`_replace_retry`): tried again for a second."""
    for attempt in range(50):
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                return fh.read()
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)
    raise AssertionError("not reached")


def _complete_lines(path: Path) -> list[str]:
    """The lines of a CSV file without a last line that has no line end: every writer ends its
    rows, so such a line was cut by a crash mid-scan."""
    lines = io.StringIO(_read_text(path), newline="").readlines()  # cut at the line ends a file is cut at
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines.pop()
    return lines


def _imwrite(path: str, img: np.ndarray, params: list[int]) -> None:
    """``cv2.imwrite`` that raises when it fails (it returns False, for example on a full disk)."""
    if not cv2.imwrite(path, img, params):
        raise OSError(f"could not write frame file {path}")


class RecordingWriter:
    """Write a recording folder. Use as a context manager or call :meth:`close`."""

    def __init__(
        self,
        path: str | Path,
        overwrite: bool = False,
        png_compression: int = 1,
        workers: int | None = None,
        source: str = "camera",
        kinds: bool = False,
        frame_format: str | None = None,
        **meta: object,
    ) -> None:
        """``kinds``: keep what light each frame holds (the ``kind`` column, module docstring); without it
        the files are written as before and every frame is ``both``. ``frame_format``: ``png`` or ``pgm``
        (module docstring, "Frame files"), noted in ``meta.json``; None writes PNG files and ``meta.json`` as before."""
        if frame_format is not None and frame_format not in FRAME_FORMATS:
            raise ValueError(f"unknown frame format {frame_format!r}; formats: {', '.join(FRAME_FORMATS)}")
        self.path = Path(path)
        if self.path.exists() and any(self.path.iterdir()) and not overwrite:
            raise FileExistsError(f"recording folder {self.path} is not empty")
        (self.path / "frames").mkdir(parents=True, exist_ok=True)
        self._png = [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)]
        workers = max(1, min(8, os.cpu_count() or 4) if workers is None else int(workers))
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rec-png")
        self._max_in_flight = 2 * workers  # write_frame waits beyond this many unwritten frames
        self._pending: deque[tuple[Future, list]] = deque()  # PNG writes in frame order, with their frames.csv row
        self._t_flush = time.monotonic()
        self.error: BaseException | None = None  # the first failed frame write
        self._n_failed = 0
        self._failed_fh = None  # frames_failed.csv, opened at the first failure
        self._lock = threading.Lock()
        self._frames = open(self.path / "frames.csv", "w", newline="", encoding="utf-8")
        self._imu = open(self.path / "imu.csv", "w", newline="", encoding="utf-8")
        self._events = open(self.path / "events.csv", "w", newline="", encoding="utf-8")
        self._fw, self._iw, self._ew = csv.writer(self._frames), csv.writer(self._imu), csv.writer(self._events)
        self._kinds: dict[str, int] | None = {} if kinds else None  # frames of each kind, for meta.json
        self._fw.writerow(["index", "t_host", "file"] + (["kind"] if kinds else []))
        self._iw.writerow(["t_host", "t_device", "gx", "gy", "gz", "ax", "ay", "az"])
        self._ew.writerow(["t_host", "kind", "value"])
        self._gt_poses = None
        self.meta: dict = {
            "format_version": FORMAT_VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "n_frames": 0,
            **meta,
        }
        self.frame_format = frame_format or "png"  # the format of the next frame's file
        if frame_format is not None:
            self.meta["frame_format"] = frame_format
        self._n = 0
        self._temps: list[float] = []  # temperature events (degC), for the meta.json summary
        self._closed = False
        self.close_steps = 0  # steps of close() done (and meta.json writes flushed): progress for Recorder.close
        self._write_meta()

    # ------------------------------------------------------------------ writing
    @property
    def backlog(self) -> int:
        """Frames handed to :meth:`write_frame` whose rows are not written yet (PNG queued or being written)."""
        return len(self._pending)

    def write_frame(self, frame: StereoFrame, kind: str | None = None) -> None:
        """Queue one frame's PNG. Waits for the oldest PNG write while twice the workers' frames are
        unwritten, so slow encoding can not pile up frames in memory here.

        ``kind``: what light the frame holds (:data:`FRAME_KINDS`; None = ``both``). Anything but ``both``
        needs a writer made with ``kinds=True``: elsewhere it would be lost, so it raises ``ValueError``."""
        kind = "both" if kind is None else str(kind)
        if kind not in FRAME_KINDS:
            raise ValueError(f"unknown frame kind {kind!r}; kinds: {', '.join(FRAME_KINDS)}")
        if self._kinds is None and kind != "both":
            raise ValueError(f"frame kind {kind!r} given to a recording writer made without kinds=True")
        fmt = self.frame_format
        name = f"{frame.index:06d}.{fmt}"
        params = self._png if fmt == "png" else _PGM_PARAMS
        while True:
            with self._lock:
                self._write_done_rows()
                if len(self._pending) < self._max_in_flight:
                    break
                oldest = self._pending[0][0]
            futures_wait([oldest])
        sbs = frame.to_sbs()
        if "image_size" not in self.meta:
            self.meta["image_size"] = list(frame.image_size)
        fut = self._pool.submit(_imwrite, str(self.path / "frames" / name), sbs, params)
        row = [frame.index, f"{frame.t_host:.6f}", name]
        with self._lock:
            if self._kinds is not None:
                row.append(kind)
                self._kinds[kind] = self._kinds.get(kind, 0) + 1
            self._pending.append((fut, row))
            self._n += 1
            self._write_done_rows()
            self._flush_now_and_then()

    def _write_done_rows(self) -> None:
        """Write the ``frames.csv`` rows of the PNG writes that have finished, in frame order (so a
        row never points at a PNG that is not yet complete). A failed write's row goes to
        ``frames_failed.csv`` instead, with the error, flushed at once. Hold ``self._lock``."""
        while self._pending and self._pending[0][0].done():
            fut, row = self._pending.popleft()
            exc = fut.exception()
            if exc is None:
                self._fw.writerow(row)
                continue
            if self.error is None:
                self.error = exc
            self._n_failed += 1
            log.error("frame %s not recorded: %s", row[0], exc)
            try:  # on a full disk this may fail too: the frame stays counted, the next rows go on
                if self._failed_fh is None:
                    fh = open(self.path / "frames_failed.csv", "w", newline="", encoding="utf-8")
                    self._failed_fh, self._failed_w = fh, csv.writer(fh)
                    self._failed_w.writerow(["index", "t_host", "file"] + (["kind"] if self._kinds is not None else [])
                                            + ["error"])
                self._failed_w.writerow([*row, str(exc)])
                self._failed_fh.flush()
            except Exception as e:  # noqa: BLE001  (logged; close() still reports the frame write's error)
                log.error("frame %s: frames_failed.csv could not be written either: %s", row[0], e)

    def use_png(self, why: str, **info: object) -> None:
        """Write the frames that follow as PNG files (module docstring, "Frame files"); the frames before keep
        their files. ``meta.json`` gets ``frame_format`` ``mixed`` and ``frame_format_switch`` (``why``, the frame
        count so far, ``info``). Nothing happens when the writer writes PNG files already."""
        with self._lock:
            if self.frame_format == "png":
                return
            self.frame_format = "png"
            self.meta["frame_format"] = "mixed" if self._n else "png"
            self.meta["frame_format_switch"] = {"why": str(why), "after_frames": int(self._n), **info}

    @property
    def n_handed(self) -> int:
        """Frames handed to :meth:`write_frame` and queued (``meta.json`` ``n_frames`` at close)."""
        return self._n

    @property
    def n_failed(self) -> int:
        """Frames whose file could not be written so far (found as their writes finish; all of them after
        :meth:`close`)."""
        return self._n_failed

    @property
    def n_writes_done(self) -> int:
        """Frame files whose write has ended (written or failed): how far the writing has come, for a caller that
        waits for it (``Recorder.close``)."""
        return self._n - sum(1 for fut, _ in list(self._pending) if not fut.done())

    def _flush_now_and_then(self) -> None:
        """Flush the CSV files about once a second (no fsync), so a crash loses little. Hold ``self._lock``."""
        if time.monotonic() - self._t_flush >= 1.0:
            self._flush()

    def _flush(self) -> None:
        self._write_done_rows()
        for fh in (self._frames, self._imu, self._events):
            fh.flush()
        self._t_flush = time.monotonic()

    def flush(self) -> None:
        """Write the rows of the finished frames and flush the CSV files (no fsync)."""
        with self._lock:
            self._flush()

    def write_imu(self, samples: Iterable[ImuSample]) -> None:
        with self._lock:
            for s in samples:
                g, a = np.asarray(s.gyro).reshape(3), np.asarray(s.accel).reshape(3)
                self._iw.writerow(
                    [f"{s.t_host:.6f}", f"{s.t_device:.6f}", *(f"{x:.6f}" for x in g), *(f"{x:.5f}" for x in a)]
                )
            self._flush_now_and_then()

    def write_event(self, event: Event) -> None:
        with self._lock:
            self._ew.writerow([f"{event.t_host:.6f}", event.kind, event.value])
            if event.kind == "temperature":
                c = _celsius(event.value)
                if c is not None:
                    self._temps.append(c)
            self._flush_now_and_then()

    def write_calibration(self, calib: ScannerCalibration) -> None:
        calib.save(self.path / "calibration.json")

    def write_ground_truth_pose(self, index: int, t_host: float, T_wc: np.ndarray) -> None:
        with self._lock:
            if self._gt_poses is None:
                (self.path / "ground_truth").mkdir(exist_ok=True)
                self._gt_file = open(self.path / "ground_truth" / "poses.csv", "w", newline="", encoding="utf-8")
                self._gt_poses = csv.writer(self._gt_file)
                self._gt_poses.writerow(["index", "t_host"] + [f"T{r}{c}" for r in range(4) for c in range(4)])
            self._gt_poses.writerow([index, f"{t_host:.6f}"] + [f"{x:.9g}" for x in np.asarray(T_wc).reshape(16)])

    def write_ground_truth_depth(self, index: int, depth_mm: np.ndarray) -> None:
        d = self.path / "ground_truth" / "depth"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{index:06d}.npy", np.asarray(depth_mm, dtype=np.float32))

    def update_meta(self, **kw: object) -> None:
        self.meta.update(kw)

    def save_meta(self, **extra: object) -> None:
        """Write ``meta.json`` now: :attr:`meta` with ``extra`` beside it (not kept in :attr:`meta`), through its own
        temporary file, flushed to the disk, then renamed over it. Takes none of the writer's locks, so it works while
        another thread is stuck in a write (``Recorder.close``'s note); :meth:`close` writes ``meta.json`` again."""
        data = json.dumps({**self.meta, **extra}, indent=2, default=str).encode("utf-8")
        tmp = self.path / "meta.json.save.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_retry(tmp, self.path / "meta.json")

    # ------------------------------------------------------------------ closing
    def _write_meta(self) -> None:
        """Replace ``meta.json`` whole: a temporary file in the folder, flushed to disk, then renamed over it."""
        tmp, dst = self.path / "meta.json.tmp", self.path / "meta.json"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(self.meta, indent=2, default=str))
            fh.flush()
            os.fsync(fh.fileno())
        self.close_steps += 1  # flushed to the disk: progress for a caller that waits (Recorder.close)
        for attempt in range(50):  # Windows: a reader (a virus scanner, the scan list) may hold the file a moment
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.02)

    def close(self) -> None:
        """Finish the PNG writes, close the files and write ``meta.json`` (last). Every step runs even when
        one before it failed; then the first error is raised (a failed frame write's first)."""
        if self._closed:
            return
        self._closed = True
        errors: list[BaseException] = []

        def step(fn) -> None:
            try:
                fn()
            except Exception as e:  # noqa: BLE001  (raised after the folder is closed)
                log.error("closing the recording %s: %s", self.path, e)
                errors.append(e)
            self.close_steps += 1

        def done_rows() -> None:
            with self._lock:
                self._write_done_rows()  # all are done now

        step(lambda: self._pool.shutdown(wait=True))
        step(done_rows)
        if self.error is not None:
            log.error("frame write failed: %s", self.error)
        for fh in (self._frames, self._imu, self._events):
            step(fh.close)
        if self._gt_poses is not None:
            step(self._gt_file.close)
        if self._failed_fh is not None:
            step(self._failed_fh.close)
        self.meta["n_frames"] = self._n
        if self._kinds is not None:  # every frame handed to the writer, as n_frames
            self.meta["frame_kinds"] = dict(sorted(self._kinds.items()))
        if self._n_failed:
            self.meta["incomplete"] = True
            self.meta["n_frames_failed"] = self._n_failed
        if self._temps:
            t = self._temps
            self.meta["temperature_c"] = {"first": round(t[0], 2), "last": round(t[-1], 2), "min": round(min(t), 2),
                                          "max": round(max(t), 2), "n": len(t)}
        if self.error is not None or errors:
            try:
                self._write_meta()
            except Exception as e:  # noqa: BLE001  (an earlier error is the one raised)
                log.error("recording %s: meta.json could not be written: %s", self.path, e)
                errors.append(e)
            raise self.error if self.error is not None else errors[0]  # after the folder is closed: it stays readable
        self._write_meta()

    def __enter__(self) -> "RecordingWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RecordingReader:
    """Read a recording folder written by :class:`RecordingWriter` (or the simulator)."""

    def __init__(self, path: str | Path, swap_lr: bool = False) -> None:
        self.path = Path(path)
        if not (self.path / "frames.csv").exists():
            raise FileNotFoundError(f"{self.path} is not a recording (frames.csv missing)")
        self.meta: dict = {}
        # True when meta.json is there but is not a JSON object (cut short, say): self.meta is then empty and the
        # callers' fallbacks apply (the image size from the first frame, no source or temperatures)
        self.meta_damaged = False
        meta_file = self.path / "meta.json"
        if meta_file.exists():
            try:
                meta = json.loads(_read_text(meta_file))
            except (UnicodeDecodeError, ValueError) as e:
                meta = e
            if isinstance(meta, dict):
                self.meta = meta
            else:
                self.meta_damaged = True
                log.warning("recording %s: meta.json is damaged (%s); its frames are read without it", self.path,
                            meta if isinstance(meta, Exception) else f"a JSON {type(meta).__name__}, not an object")
        self.swap_lr = swap_lr
        table = csv.DictReader(_complete_lines(self.path / "frames.csv"))
        rows = list(table)
        self._index = np.array([int(r["index"]) for r in rows], dtype=np.int64)
        self._times = np.array([float(r["t_host"]) for r in rows], dtype=np.float64)
        self._files = [r["file"] for r in rows]
        # what light each frame holds: the "kind" column, or all "both" for a recording written without it (an
        # empty cell, which no writer leaves, reads as "both" too)
        self.has_kinds = "kind" in (table.fieldnames or [])
        kinds = [r.get("kind") or "both" for r in rows] if self.has_kinds else ["both"] * len(rows)
        self._kinds = np.array(kinds, dtype=str) if kinds else np.zeros(0, dtype="<U6")
        self._imu_cache: dict[str, np.ndarray] | None = None
        self._told_png = False  # said once that a compacted frame was read from its PNG
        self._told_pgm = False  # said once that a frame whose listed PNG is gone was read from its pgm file

    def __len__(self) -> int:
        return len(self._files)

    def failed_frames(self) -> list[dict]:
        """The frames whose files could not be written (``frames_failed.csv``): ``[{"index", "t_host", "file",
        "error"}]`` in recording order; empty for a complete recording. They are not among the frames read."""
        f = self.path / "frames_failed.csv"
        if not f.exists():
            return []
        out = []
        for r in csv.DictReader(_complete_lines(f)):
            d = {"index": int(r["index"]), "t_host": float(r["t_host"]), "file": r["file"], "error": r["error"]}
            if "kind" in r:  # a recording with kinds: the failed frame's too
                d["kind"] = r["kind"] or "both"
            out.append(d)
        return out

    @property
    def incomplete(self) -> bool:
        """Some frames of the recording could not be written (:meth:`failed_frames`)."""
        return bool(self.meta.get("incomplete")) or bool(self.failed_frames())

    @property
    def indices(self) -> np.ndarray:
        return self._index.copy()

    def times(self) -> np.ndarray:
        """Host timestamps of all frames (s)."""
        return self._times.copy()

    def kinds(self) -> np.ndarray:
        """What light each frame holds (:data:`FRAME_KINDS`), a string array in recording order like
        :meth:`times`: all ``both`` for a recording written without kinds (:attr:`has_kinds` False). Read with
        the frame rows, so it costs a copy."""
        return self._kinds.copy()

    def frame(self, i: int) -> StereoFrame:
        """Frame at position ``i`` (0..len-1) in recording order."""
        name = self._files[i]
        img = cv2.imread(str(self.path / "frames" / name), cv2.IMREAD_GRAYSCALE)
        if img is None and name.lower().endswith(".pgm") and not (self.path / "frames" / name).exists():
            # compacted since this reader listed the frames (compact_recording): its PNG holds the same pixels
            img = cv2.imread(str(self.path / "frames" / (name[:-4] + ".png")), cv2.IMREAD_GRAYSCALE)
            if img is not None and not self._told_png:
                self._told_png = True
                log.info("recording %s was compacted while it was read: reading its PNG files", self.path)
        elif img is None and name.lower().endswith(".png") and (self.path / "frames" / (name[:-4] + ".pgm")).exists():
            # a listed PNG gone or empty while its pgm file is still there (compaction keeps it then; it makes the
            # PNG again next run): the pgm file holds the same pixels
            img = cv2.imread(str(self.path / "frames" / (name[:-4] + ".pgm")), cv2.IMREAD_GRAYSCALE)
            if img is not None and not self._told_pgm:
                self._told_pgm = True
                log.warning("recording %s: a listed PNG frame file cannot be read; reading its pgm file", self.path)
        if img is None:
            raise IOError(f"could not read frame file {name}")
        return StereoFrame.from_sbs(int(self._index[i]), float(self._times[i]), img, swap_lr=self.swap_lr)

    def iter_frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[StereoFrame]:
        for i in range(start, len(self) if stop is None else min(stop, len(self)), step):
            yield self.frame(i)

    def __iter__(self) -> Iterator[StereoFrame]:
        return self.iter_frames()

    def iter_ahead(self, positions: Iterable[int], ahead: int = 2,
                   begin: Callable[[int, StereoFrame], None] | None = None) -> Iterator[StereoFrame]:
        """The frames at ``positions``, in that order, read up to ``ahead`` frames before they are
        asked for.

        A thread reads and decodes the files (``cv2.imread`` releases Python's lock) while the
        caller works on the frame before, so the caller does not wait for the disk. At most
        ``ahead + 2`` frames are in memory at a time. An error while reading is raised here, at
        the frame it belongs to, after the frames before it. Close the iterator (or use it up)
        to end the thread; ``ahead <= 0`` reads in the caller's thread, like :meth:`frame`.

        ``begin(i, frame)`` (optional) is called once with each frame when it was read, in the thread
        that read it and before the frame is handed out: work on the frame that can start early. An
        error in it is raised like a reading error.
        """
        positions = [int(i) for i in positions]

        def frame_at(i: int) -> StereoFrame:
            frame = self.frame(i)
            if begin is not None:
                begin(i, frame)
            return frame

        if ahead <= 0 or len(positions) < 2:
            for i in positions:
                yield frame_at(i)
            return
        box: queue.Queue = queue.Queue(maxsize=int(ahead))
        stop = threading.Event()

        def read() -> None:
            for i in positions:
                try:
                    item: tuple = (frame_at(i), None)
                except Exception as e:  # noqa: BLE001  (handed to the caller, raised there)
                    item = (None, e)
                while not stop.is_set():
                    try:
                        box.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        pass
                if stop.is_set() or item[1] is not None:
                    return

        thread = threading.Thread(target=read, name="ohs-frame-reader", daemon=True)
        thread.start()
        try:
            for _ in positions:
                frame, error = box.get()
                if error is not None:
                    raise error
                yield frame
        finally:
            stop.set()
            thread.join()

    # ------------------------------------------------------------------ imu / events
    def imu_arrays(self) -> dict[str, np.ndarray]:
        """``{"t_host": (N,), "t_device": (N,), "gyro": (N,3), "accel": (N,3)}`` (empty arrays if none)."""
        if self._imu_cache is None:
            f = self.path / "imu.csv"
            data = np.zeros((0, 8))
            if f.exists() and f.stat().st_size > 0:
                rows = [list(map(float, r)) for r in csv.reader(_complete_lines(f)[1:]) if r]
                if rows:
                    data = np.asarray(rows, dtype=np.float64)
            self._imu_cache = {
                "t_host": data[:, 0].copy(),
                "t_device": data[:, 1].copy(),
                "gyro": data[:, 2:5].copy(),
                "accel": data[:, 5:8].copy(),
            }
        return {k: v.copy() for k, v in self._imu_cache.items()}

    def imu_samples(self, t0: float = -np.inf, t1: float = np.inf) -> list[ImuSample]:
        """IMU samples with ``t0 <= t_host <= t1``."""
        a = self.imu_arrays()
        m = (a["t_host"] >= t0) & (a["t_host"] <= t1)
        return [
            ImuSample(float(t), float(td), g, ac)
            for t, td, g, ac in zip(a["t_host"][m], a["t_device"][m], a["gyro"][m], a["accel"][m])
        ]

    def events(self) -> list[Event]:
        f = self.path / "events.csv"
        if not f.exists():
            return []
        return [Event(float(r["t_host"]), r["kind"], r["value"]) for r in csv.DictReader(_complete_lines(f))]

    def temperature(self) -> dict[str, np.ndarray]:
        """The IMU chip's temperature: ``{"t_host": (N,), "celsius": (N,)}`` from the
        ``temperature`` events, in time order (empty arrays when the recording has none)."""
        rows = sorted((e.t_host, c) for e in self.events() if e.kind == "temperature"
                      for c in [_celsius(e.value)] if c is not None)
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
        return {"t_host": a[:, 0].copy(), "celsius": a[:, 1].copy()}

    # ------------------------------------------------------------------ extras
    def calibration(self) -> ScannerCalibration | None:
        f = self.path / "calibration.json"
        return ScannerCalibration.load(f) if f.exists() else None

    def ground_truth_poses(self) -> dict[int, np.ndarray] | None:
        f = self.path / "ground_truth" / "poses.csv"
        if not f.exists():
            return None
        out: dict[int, np.ndarray] = {}
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.reader(fh)
            next(rd, None)
            for r in rd:
                if r:
                    out[int(r[0])] = np.asarray(list(map(float, r[2:18])), dtype=np.float64).reshape(4, 4)
        return out

    def ground_truth_depth(self, index: int) -> np.ndarray | None:
        f = self.path / "ground_truth" / "depth" / f"{index:06d}.npy"
        return np.load(f) if f.exists() else None


# --------------------------------------------------------------------------- a tail torn by a hard reset
#: where :func:`trim_torn_tail` keeps the rows it takes out of ``frames.csv``
TORN_ROWS_FILE = "frames.torn.csv"


def _has_bytes(p: Path) -> bool:
    """The file has bytes; False when it is missing or empty. Any other error (a drive not ready, a permission error,
    a share that dropped) is raised: it is not a missing file, and :func:`trim_torn_tail` leaves the recording alone."""
    try:
        return p.stat().st_size > 0
    except FileNotFoundError:
        return False


def _frame_file_there(fdir: Path, name: str) -> bool:
    """The row's frame can still be read from somewhere: its file has bytes, or its other format's file does (the
    reader reads a compacted ``.pgm`` row's PNG, and a ``.png`` row's ``pgm`` file while compaction keeps it)."""
    if _has_bytes(fdir / name):
        return True
    low = name.lower()
    if low.endswith(".pgm"):
        return _has_bytes(fdir / (name[:-4] + ".png"))
    if low.endswith(".png"):
        return _has_bytes(fdir / (name[:-4] + ".pgm"))
    return False


def _same_repair(a: object, b: dict) -> bool:
    return isinstance(a, dict) and all(a.get(k) == b[k] for k in ("rows", "first_index", "last_index"))


def trim_torn_tail(path: str | Path) -> int:
    """Repair the end of a recording cut by a hard reset (a crash or power loss while recording): ``frames.csv`` is
    flushed about once a second and the frame files are not flushed to the disk, so its last rows can name files that
    never got there (missing or empty), and reading the recording would fail at its end. Returns the rows taken out.

    Only the run of such rows at the very END goes, never a row in the middle (a hole there stays an error for the
    reader) and never a row whose frame file (or its other format's file) has bytes. When no row before them has its
    file (every file missing: not a torn end) nothing is done; an error while the files are checked other than a
    missing file (a drive not ready, a permission error) leaves the recording as it is too. The rows taken out, and a
    last line the reset cut short, are kept in :data:`TORN_ROWS_FILE` (header included, each line once); then
    ``meta.json`` gets a note in its ``torn_tail`` list (how many, which indices, their kinds, why; earlier notes are
    kept); then ``frames.csv`` is replaced whole. Each step is a temporary file flushed to the disk and renamed, in that
    order, so a reset between two of them leaves a recording the next run finishes (one note, each row once). A
    healthy recording is not touched (not a byte). Nothing is done to a recording whose compaction is
    under way (``meta.json`` ``compacting``: the compactor owns ``frames.csv`` then and keeps its frames readable
    itself), without a ``frames`` folder, or with an unreadable ``meta.json``. Meant to run once, where an
    interrupted recording is repaired (the app's start), before the compactor starts."""
    rec = Path(path)
    fcsv, fdir = rec / "frames.csv", rec / "frames"
    try:
        if not fcsv.is_file() or not fdir.is_dir():
            return 0
        meta = _read_meta(rec)
        if meta is None:
            log.warning("recording %s: meta.json unreadable: its frame rows are not checked for a torn end", rec)
            return 0
        if meta.get("compacting"):
            log.info("recording %s is being compacted: its frame rows are left to the compactor", rec)
            return 0
        with open(fcsv, newline="", encoding="utf-8") as fh:
            lines = fh.readlines()
        cut = lines.pop() if lines and not lines[-1].endswith(("\n", "\r")) else None
        if len(lines) < 2:
            return 0
        header = next(csv.reader([lines[0]]))
        if "file" not in header or "index" not in header:
            return 0
        fi, ii = header.index("file"), header.index("index")
        ki = header.index("kind") if "kind" in header else -1
        rows = list(csv.reader(lines[1:]))
        k = len(rows)
        while k > 0 and len(rows[k - 1]) > fi and not _frame_file_there(fdir, rows[k - 1][fi]):
            k -= 1
        if k == len(rows):
            return 0
        if k == 0:
            log.warning("recording %s: none of its %d listed frame files is there: not a torn end, left as it is", rec,
                        len(rows))
            return 0
        torn_lines = lines[1 + k:]
        torn = rows[k:]
        # 1. the rows taken out (each line once: a run cut off before frames.csv was replaced wrote them already)
        side = rec / TORN_ROWS_FILE
        old = _complete_lines(side) if side.is_file() else []
        keep = old if old else [lines[0]]
        new = [ln for ln in torn_lines if ln not in old]
        if cut is not None and cut + "\r\n" not in old:
            new.append(cut + "\r\n")
        if new or not old:
            _write_atomic(side, "".join(keep + new).encode("utf-8"))
        # 2. the note, before frames.csv: a reset between the two leaves the note and the rows still listed, and the
        # next run finishes the repair (it finds its own note there and adds none); 3. frames.csv without them
        kinds: dict[str, int] = {}
        if ki >= 0:
            for r in torn:
                kd = (r[ki] if len(r) > ki else "") or "both"
                kinds[kd] = kinds.get(kd, 0) + 1
        note = {"rows": len(torn), "first_index": _int_cell(torn[0], ii), "last_index": _int_cell(torn[-1], ii),
                "file": TORN_ROWS_FILE, "why": "their frame files were missing or empty after the recording was cut "
                "off (a crash or power loss): they never reached the disk",
                "repaired": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if kinds:
            note["kinds"] = dict(sorted(kinds.items()))
        if cut is not None:
            note["cut_line"] = True
        notes = meta.get("torn_tail")
        notes = [notes] if isinstance(notes, dict) else list(notes) if isinstance(notes, list) else []
        if not (notes and _same_repair(notes[-1], note)):
            meta["torn_tail"] = notes + [note]
            _write_atomic(rec / "meta.json", json.dumps(meta, indent=2, default=str).encode("utf-8"))
        _write_atomic(fcsv, "".join(lines[:1 + k]).encode("utf-8"))
        log.warning("recording %s: its last %d frame rows named files that never reached the disk (cut off by a crash "
                    "or power loss): moved to %s; the recording reads to its last whole frame", rec, len(torn),
                    TORN_ROWS_FILE)
        return len(torn)
    except (OSError, ValueError, csv.Error) as e:  # ValueError: a file that is not text (zeros a reset left)
        log.error("recording %s: its torn end could not be repaired, it is left as it is: %s", rec, e)
        return 0


def _int_cell(row: list[str], i: int) -> int | None:
    try:
        return int(row[i])
    except (IndexError, ValueError):
        return None


# --------------------------------------------------------------------------- compaction (pgm -> PNG)
#: ``cv2.imwrite`` parameters of a compacted frame file: PNG at compression level 1, as a scan's PNG files are written
COMPACT_PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 1]
#: ``meta.json`` ``frame_format`` values of a recording that has (or had) ``pgm`` frame files to compact
_UNCOMPRESSED = ("pgm", "mixed")
#: frames converted per chunk: their PNGs are written, ``frames.csv`` names them, then their pgm files go, before the
#: next chunk starts. 500 PNGs of 2560 x 800 are about 0.4 GB: what compaction needs beside the recording at a time
COMPACT_CHUNK = 500
#: free space the drive must keep: no chunk starts with less than this and the chunk's estimated PNG bytes free
COMPACT_MIN_FREE_BYTES = 2 << 30
#: deletions between two checks whether the app is busy again (the rest is left for the next run)
COMPACT_DELETE_CHECK = 50


def _compact_step(point: str, rec: Path) -> None:
    """Called at each step of :func:`compact_recording` (``png_written``, ``csv_replaced``, ``pgm_deleted``,
    ``chunk_done``, ``meta_written``): nothing here; tests use it to cut a run short at every point."""


def _disk_free(path: Path) -> int:
    import shutil  # noqa: PLC0415

    return int(shutil.disk_usage(path).free)


def _lower_priority() -> None:
    """Run the calling thread at a low priority (Windows: THREAD_PRIORITY_LOWEST; Linux: nice 10). Best effort."""
    try:
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.SetThreadPriority(k32.GetCurrentThread(), -2)
        elif hasattr(os, "setpriority"):
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except Exception as e:  # noqa: BLE001  (the work runs anyway, at the normal priority)
        log.debug("could not lower the thread's priority: %s", e)


def _replace_retry(tmp: Path, dst: Path) -> None:
    for attempt in range(50):  # Windows: a reader (a virus scanner, the scan list) may hold the file a moment
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def _fsync_path(path: Path) -> None:
    """Flush ``path`` to the disk (after a rename: a drive without a journal, exFAT, may otherwise lose it)."""
    with open(path, "r+b") as fh:
        os.fsync(fh.fileno())


def _write_atomic(dst: Path, data: bytes) -> None:
    """``dst`` replaced whole: a temporary file beside it, flushed to the disk, renamed over it, flushed again."""
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    _replace_retry(tmp, dst)
    _fsync_path(dst)


def _read_meta(rec: Path) -> dict | None:
    try:
        meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def needs_compaction(path: str | Path) -> bool:
    """A recording written with ``pgm`` frame files (``meta.json`` ``frame_format`` ``pgm`` or ``mixed``) whose
    compaction is not finished (``compacted`` ``done``). A recording without ``frame_format`` (every one written
    before formats), with an unreadable ``meta.json`` or without ``frames.csv`` (its frames were freed) never needs
    it."""
    rec = Path(path)
    meta = _read_meta(rec)
    if not meta or meta.get("frame_format") not in _UNCOMPRESSED or not (rec / "frames.csv").is_file():
        return False
    unfinished = meta.get("writer_unfinished")  # a Recorder's close gave up: its writer, in this process, still writes
    if isinstance(unfinished, dict) and unfinished.get("pid") == os.getpid():
        return False
    done = meta.get("compacted")
    return not (isinstance(done, dict) and done.get("done"))


def find_uncompressed(projects_dir: str | Path) -> list[Path]:
    """The recordings under the app's projects folder (``<project>/scans/<scan>/recording``) that need compaction."""
    root = Path(projects_dir)
    try:
        cands = sorted(root.glob("*/scans/*/recording"))
    except OSError:
        return []
    return [p for p in cands if needs_compaction(p)]


def _frame_rows(fcsv: Path) -> tuple[list[str], list[list[str]], int]:
    lines = _complete_lines(fcsv)
    if not lines:
        return [], [], -1
    rows = list(csv.reader(lines))
    header = rows[0]
    return header, rows[1:], header.index("file") if "file" in header else -1


class _Unreadable(Exception):
    """A listed frame file that holds no picture (empty, cut short) or is gone without its PNG: it stays as it is."""


def _same_pixels(a: np.ndarray | None, b: np.ndarray) -> bool:
    return a is not None and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


def _pgm_size(data: bytes) -> int | None:
    """The byte size a binary pgm file (``P5``) with this header has: header + width x height x (1 or 2 bytes); None
    when ``data`` does not start with a whole ``P5`` header."""
    if data[:2] != b"P5":
        return None
    vals: list[int] = []
    i, n = 2, len(data)
    while len(vals) < 3:
        while i < n and data[i:i + 1].isspace():
            i += 1
        if i < n and data[i:i + 1] == b"#":  # a comment, to the end of its line
            while i < n and data[i:i + 1] not in (b"\n", b"\r"):
                i += 1
            continue
        j = i
        while j < n and data[j:j + 1].isdigit():
            j += 1
        if j == i:
            return None
        vals.append(int(data[i:j]))
        i = j
    if i >= n or not data[i:i + 1].isspace():
        return None
    w, h, maxval = vals
    return i + 1 + w * h * (1 if maxval < 256 else 2)


def _convert_one(src: Path) -> tuple[int, int]:
    """``src`` (a pgm frame file) also as ``src.png``, the same pixels bit for bit: encoded, decoded again and
    compared, written to a temporary name, flushed, then renamed. A PNG already there with the same pixels (a
    conversion interrupted after its rename) is kept, flushed to the disk first (its flush may have failed then). The
    written PNG is read back from the disk and compared byte for byte with what was encoded. Returns (pgm bytes, png
    bytes). Raises :class:`_Unreadable` when ``src`` holds no picture (empty, or shorter or longer than its pgm header
    says: cut short by a power cut), ``OSError`` for anything that may pass (a file held open, a full disk, a PNG that
    does not read back the same)."""
    dst = src.with_suffix(".png")
    if not src.exists():
        if dst.exists() and cv2.imread(str(dst), cv2.IMREAD_UNCHANGED) is not None:
            _fsync_path(dst)
            return 0, dst.stat().st_size  # converted and its pgm deleted before frames.csv said so (not by this code)
        raise _Unreadable(f"{src.name} is missing")
    data = src.read_bytes()  # an OSError here (held open) may pass: tried again later
    want = _pgm_size(data)
    if want is not None and want != len(data):
        raise _Unreadable(f"{src.name} has {len(data)} bytes, its header says {want}")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if img is None:
        raise _Unreadable(f"{src.name} holds no picture ({len(data)} bytes)")
    if dst.exists() and _same_pixels(cv2.imread(str(dst), cv2.IMREAD_UNCHANGED), img):
        _fsync_path(dst)
        return src.stat().st_size, dst.stat().st_size
    ok, buf = cv2.imencode(".png", img, COMPACT_PNG_PARAMS)
    if not ok:
        raise OSError(f"could not encode frame file {src.name}")
    if not _same_pixels(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), img):
        raise OSError(f"the PNG of {src.name} does not hold the same pixels")
    png = buf.tobytes()
    _write_atomic(dst, png)
    if dst.read_bytes() != png:  # what is on the disk (about 0.6 ms a camera frame, from the cache)
        raise OSError(f"the PNG of {src.name} does not read back as written")
    return src.stat().st_size, len(png)


def _result(rec: Path) -> dict:
    return {"path": str(rec), "done": False, "stopped": False, "frames": 0, "bytes_before": 0, "bytes_after": 0,
            "error": None, "retry": None, "unconverted": [], "failed": 0}


def compact_recording(path: str | Path, should_stop: Callable[[], bool] = lambda: False,
                      workers: int = COMPACT_WORKERS, chunk: int = COMPACT_CHUNK) -> dict:
    """Turn the recording's ``pgm`` frame files into PNG files (level 1, the same pixels bit for bit), chunk by chunk.

    Each chunk of ``chunk`` frames: every frame's PNG is written to a temporary name, flushed and renamed (the pgm file
    stays, ``frames.csv`` still names it); then ``frames.csv`` is replaced whole (temporary file, rename, flushed) with
    those frames' PNG names; then their pgm files are deleted; then ``meta.json`` gets the progress (``compacting``).
    So the drive needs room for one chunk of PNGs at a time, and no chunk starts with less than
    :data:`COMPACT_MIN_FREE_BYTES` and the chunk's estimate free. A crash at any point leaves a recording that reads
    bit for bit the same (each row names a file that holds its frame); the next run goes on. ``meta.json`` keeps
    ``frame_format`` ``pgm`` / ``mixed`` until the end, then gets ``png`` (``mixed`` while a frame stays a pgm) and
    ``compacted`` (``done``, ``frames``, ``bytes_before``, ``bytes_after``, ``when``, ``unconverted``). It is changed
    only when it can be read: never written from nothing.

    A listed frame whose file holds no picture (empty or cut short after a power cut, or gone without its PNG) keeps
    its row and file as they are; the others are compacted; it is listed in ``compacted.unconverted`` and the result.
    Rows are never dropped. ``should_stop()`` is asked before every frame, after each ``frames.csv`` replace and every
    :data:`COMPACT_DELETE_CHECK` deletions (pgm files whose PNG is listed are safe to leave for the next run). At most
    ``workers`` threads (2 at most), each at a low priority.

    Returns ``{"path", "done", "stopped", "frames", "bytes_before", "bytes_after", "error", "retry", "unconverted",
    "failed"}``: ``retry`` "later" (an error that may pass: a file held open, a full disk) or "restart" (one that will
    not pass by waiting: ``meta.json`` or ``frames.csv`` unreadable); ``failed`` the frames that failed this run."""
    rec = Path(path)
    out = _result(rec)
    if not needs_compaction(rec):
        return out
    fdir, fcsv = rec / "frames", rec / "frames.csv"
    workers = max(1, min(int(workers), COMPACT_WORKERS))
    chunk = max(1, int(chunk))
    try:
        (rec / "frames.csv.tmp").unlink(missing_ok=True)  # left by a replace that was cut off (frames.csv is whole)
        meta = _read_meta(rec)
        if meta is None:
            out.update(error="meta.json cannot be read", retry="restart")
            return out
        header, rows, fi = _frame_rows(fcsv)
        if fi < 0:
            out.update(error="frames.csv has no file column", retry="restart")
            return out
        prog = dict(meta.get("compacting") or {})
        if "pgm_frames" not in prog:  # once, before anything changes: what there is to compact
            prog = {"pgm_frames": sum(1 for r in rows if len(r) > fi and r[fi].lower().endswith(".pgm")),
                    "deleted": 0, "bytes_before": 0, "bytes_after": 0}
            if not _save_meta(rec, out, compacting=prog):
                return out
        unconverted = set(meta.get("compacting_unconverted") or [])
        # pgm files whose PNG is listed already (a run stopped while deleting): they go first
        if not _delete_listed_pgm(rec, prog, should_stop, out):
            return out
        while True:
            header, rows, fi = _frame_rows(fcsv)
            todo = [r[fi] for r in rows if len(r) > fi and r[fi].lower().endswith(".pgm") and r[fi] not in unconverted]
            if not todo:
                break
            part = todo[:chunk]
            need = COMPACT_MIN_FREE_BYTES + sum(_size(fdir / n) for n in part) // 2  # PNGs: about a third of the pgm
            free = _disk_free(rec)
            if free < need:
                out.update(error=f"only {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed for the next chunk",
                           retry="later")
                return out
            converted, bad, failed = _convert_chunk(fdir, part, workers, should_stop, out)
            unconverted |= bad
            out["failed"] += len(bad) + len(failed)
            if bad:
                log.debug("compacting %s: unreadable frames kept as they are: %s", rec, sorted(bad))
            if converted:  # also on a stop: these PNGs are written, flushed and verified; their pgm files go next run
                _compact_step("png_written", rec)
                _rename_rows(fcsv, converted)
                _compact_step("csv_replaced", rec)
            if bad and not _save_meta(rec, out, compacting=prog, compacting_unconverted=sorted(unconverted)):
                return out
            if out["stopped"] or should_stop():
                out["stopped"] = True
                return out
            if not _delete_listed_pgm(rec, prog, should_stop, out):
                return out
            _compact_step("chunk_done", rec)
            if failed:
                out.update(error=f"{len(failed)} frame(s) could not be converted", retry="later")
                return out
        # finished: meta.json says so (only when it can be read)
        meta = _read_meta(rec)
        if meta is None:
            out.update(error="meta.json cannot be read", retry="restart")
            return out
        prog = dict(meta.get("compacting") or prog)
        n_done = int(prog.get("pgm_frames", 0)) - len(unconverted)
        meta.pop("compacting", None)
        meta.pop("compacting_unconverted", None)
        meta["frame_format"] = "mixed" if unconverted else "png"
        meta["compacted"] = {"done": True, "frames": n_done, "bytes_before": int(prog.get("bytes_before", 0)),
                             "bytes_after": int(prog.get("bytes_after", 0)),
                             "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "unconverted": sorted(unconverted)}
        _write_atomic(rec / "meta.json", json.dumps(meta, indent=2, default=str).encode("utf-8"))
        _compact_step("meta_written", rec)
        out.update(done=True, frames=n_done, bytes_before=meta["compacted"]["bytes_before"],
                   bytes_after=meta["compacted"]["bytes_after"], unconverted=sorted(unconverted))
        return out
    except OSError as e:  # a file held open (Windows), a full disk: the recording stays as it is
        out.update(error=str(e), retry="later")
        return out


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _convert_chunk(fdir: Path, names: list[str], workers: int, should_stop: Callable[[], bool],
                   out: dict) -> tuple[set[str], set[str], set[str]]:
    """Convert ``names``: (converted, unreadable, failed for a reason that may pass). One frame in hand per thread, so
    a stop waits for those only."""
    converted: set[str] = set()
    bad: set[str] = set()
    failed: set[str] = set()
    pending: deque[tuple[str, Future]] = deque()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rec-compact", initializer=_lower_priority)

    def drain(block_all: bool) -> None:
        while pending and (block_all or len(pending) >= workers or pending[0][1].done()):
            name, fut = pending.popleft()
            if fut.cancelled():
                continue
            try:
                fut.result()
                converted.add(name)
            except _Unreadable:
                bad.add(name)
            except Exception as e:  # noqa: BLE001  (that frame keeps its pgm file; tried again later)
                failed.add(name)
                log.debug("compacting: frame %s not converted: %s", name, e)

    try:
        for name in names:
            if should_stop():
                out["stopped"] = True
                for _, fut in pending:
                    fut.cancel()
                break
            pending.append((name, pool.submit(_convert_one, fdir / name)))
            drain(False)
        drain(True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return converted, bad, failed


def _rename_rows(fcsv: Path, converted: set[str]) -> None:
    """``frames.csv`` replaced whole, the ``converted`` pgm names as their PNG names (read again first: it may have
    changed); every other byte of each row stays."""
    header, rows, fi = _frame_rows(fcsv)
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        if len(r) > fi and r[fi] in converted:
            r = list(r)
            r[fi] = r[fi][:-4] + ".png"
        w.writerow(r)
    _write_atomic(fcsv, buf.getvalue().encode("utf-8"))


def _save_meta(rec: Path, out: dict, **kw: object) -> bool:
    """``meta.json`` with ``kw`` set, only when it can be read (never written from nothing)."""
    meta = _read_meta(rec)
    if meta is None:
        out.update(error="meta.json cannot be read", retry="restart")
        return False
    meta.update(kw)
    _write_atomic(rec / "meta.json", json.dumps(meta, indent=2, default=str).encode("utf-8"))
    _compact_step("meta_written", rec)
    return True


def _delete_listed_pgm(rec: Path, prog: dict, should_stop: Callable[[], bool], out: dict) -> bool:
    """Delete the pgm files whose PNG ``frames.csv`` names, and ``*.png.tmp`` left by a cut-off run; the progress goes
    into ``meta.json``. Asks ``should_stop()`` every :data:`COMPACT_DELETE_CHECK` deletions (the rest stays: the list
    names the PNGs, so those pgm files are read by nothing). ``frames.csv`` is flushed to the disk first (a run whose
    flush failed after the replace leaves it unflushed): when that fails, nothing is deleted. A pgm file whose listed
    PNG is gone or empty is never deleted: its PNG is made again from it, it goes next run (an error now, retry
    later; one log line). False when it stopped or failed (``out`` says why)."""
    fdir = rec / "frames"
    try:
        _fsync_path(rec / "frames.csv")
    except OSError as err:
        out.update(error=f"frames.csv could not be flushed to the disk yet: {err}", retry="later")
        return False
    header, rows, fi = _frame_rows(rec / "frames.csv")
    listed = {r[fi] for r in rows if len(r) > fi}
    lost: list[str] = []  # listed PNGs gone or empty: their pgm files stay
    try:
        entries = sorted(os.scandir(fdir), key=lambda e: e.name)
    except OSError:
        entries = []
    n = before = after = 0
    ok = True
    for e in entries:
        nm = e.name
        low = nm.lower()
        try:
            if low.endswith(".pgm") and nm[:-4] + ".png" in listed and nm not in listed:
                if _size(fdir / (nm[:-4] + ".png")) == 0:  # gone or empty: the pgm file is the frame now
                    lost.append(nm[:-4] + ".png")
                    try:
                        _convert_one(Path(e.path))  # its PNG again (verified); the pgm file goes next run
                    except (OSError, _Unreadable) as err:
                        log.debug("compacting %s: %s could not be made again: %s", rec, nm[:-4] + ".png", err)
                    continue
                if n and n % COMPACT_DELETE_CHECK == 0 and should_stop():
                    out["stopped"] = True
                    ok = False
                    break
                b = e.stat().st_size
                a = _size(fdir / (nm[:-4] + ".png"))
                os.remove(e.path)
                n, before, after = n + 1, before + b, after + a
                _compact_step("pgm_deleted", rec)
            elif low.endswith(".png.tmp"):
                os.remove(e.path)
        except OSError as err:  # held open (Windows): the next run removes it
            out.update(error=f"a frame file could not be removed yet: {err}", retry="later")
            ok = False
            break
    if lost:
        log.warning("compacting %s: %d listed PNG frame file(s) missing or empty (first %s); their pgm files are kept "
                    "and read instead, the PNGs made again", rec, len(lost), lost[0])
        out["failed"] += len(lost)
        if ok:
            out.update(error=f"{len(lost)} listed PNG frame file(s) missing or empty", retry="later")
        ok = False
    if n:
        prog.update(deleted=int(prog.get("deleted", 0)) + n, bytes_before=int(prog.get("bytes_before", 0)) + before,
                    bytes_after=int(prog.get("bytes_after", 0)) + after)
        if not _save_meta(rec, out, compacting=prog):
            return False
    return ok


class RecordingCompactor:
    """Compacts the app's uncompressed recordings (:func:`compact_recording`) in thread ``ohs-compact`` while the app
    has nothing else to do.

    ``find()`` lists the recordings to look at (e.g. ``lambda: find_uncompressed(projects_dir)``); ``idle()`` says
    whether the app is idle (no scan recording, no job queued or running). It is asked before every frame, so a
    scan or a job that starts stops the work within one frame; the work goes on at the next idle moment (every
    ``poll_s`` seconds, or at :meth:`kick`). ``skip(path)``: a recording to leave alone now (e.g. the replay device
    is reading it; asked before and during the work). ``on_compacted(path)``: called once after each run on a
    recording (its frame list may have changed), e.g. to drop a cached reader; a reader made before still reads
    every frame in between (:meth:`RecordingReader.frame` falls back to the other file). A recording whose run failed waits before the
    next try: ``backoff_s`` after the first failure, doubling up to an hour; one that failed for a reason waiting
    does not mend (``retry`` "restart") waits until the app starts again. One log line per run.
    ``with compactor.paused():`` holds the work off while something else changes a recording (it waits for the
    frame in hand, at most a moment)."""

    def __init__(self, find: Callable[[], Iterable[Path]], idle: Callable[[], bool], *, poll_s: float = 30.0,
                 workers: int = COMPACT_WORKERS, skip: Callable[[Path], bool] | None = None,
                 on_compacted: Callable[[Path], None] | None = None, backoff_s: float = 120.0) -> None:
        self._find, self._idle = find, idle
        self._skip, self._on_compacted = skip, on_compacted
        self.poll_s = float(poll_s)
        self.backoff_s = float(backoff_s)
        self.workers = max(1, min(int(workers), COMPACT_WORKERS))
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._holds = 0  # paused() calls in progress
        self._holds_lock = threading.Lock()
        self._work = threading.Lock()  # held while a recording is being compacted
        self._thread: threading.Thread | None = None
        self._failures: dict[str, tuple[int, float]] = {}  # path -> (failures in a row, monotonic time of next try)
        self.current: Path | None = None  # the recording being compacted now
        self.results: list[dict] = []  # each finished or interrupted run, newest last (the last 50)

    def start(self) -> "RecordingCompactor":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ohs-compact", daemon=True)
            self._thread.start()
        return self

    def kick(self) -> None:
        """Look for work now (e.g. when a scan or a job ended)."""
        self._wake.set()

    def close(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """No compaction inside this block: it starts once the work in hand stopped (within a frame)."""
        with self._holds_lock:
            self._holds += 1
        try:
            with self._work:
                yield
        finally:
            with self._holds_lock:
                self._holds -= 1
        self._wake.set()

    def _idle_now(self) -> bool:
        if self._stop.is_set() or self._holds:
            return False
        try:
            return bool(self._idle())
        except Exception:  # noqa: BLE001
            log.exception("compaction: could not tell whether the app is idle")
            return False

    def _skipped(self, rec: Path) -> bool:
        if self._skip is None:
            return False
        try:
            return bool(self._skip(rec))
        except Exception:  # noqa: BLE001  (when in doubt, leave it alone)
            log.exception("compaction: could not tell whether to leave %s alone", rec)
            return True

    def _run(self) -> None:
        _lower_priority()
        while not self._stop.is_set():
            self._wake.wait(self.poll_s)
            self._wake.clear()
            if not self._idle_now():
                continue
            try:
                recs = list(self._find())
            except Exception:  # noqa: BLE001
                log.exception("compaction: could not list the recordings")
                continue
            for rec in recs:
                if not self._idle_now():
                    break
                rec = Path(rec)
                n_fail, t_next = self._failures.get(str(rec), (0, 0.0))
                if time.monotonic() < t_next or self._skipped(rec):
                    continue
                try:
                    self._one(rec)
                except Exception:  # noqa: BLE001  (the recording stays as it is; tried again later)
                    log.exception("compacting the recording %s failed", rec)
                    self._failed(rec, "later")
                finally:
                    self.current = None

    def _failed(self, rec: Path, retry: str | None) -> None:
        n, _ = self._failures.get(str(rec), (0, 0.0))
        wait = math.inf if retry == "restart" else min(3600.0, self.backoff_s * 2 ** n)
        self._failures[str(rec)] = (n + 1, time.monotonic() + wait)

    def _changed(self, rec: Path) -> None:
        if self._on_compacted is not None:
            try:
                self._on_compacted(rec)
            except Exception:  # noqa: BLE001
                log.exception("compaction: telling that %s changed failed", rec)

    def _one(self, rec: Path) -> None:
        if not needs_compaction(rec):
            return
        self.current = rec
        try:
            n_pgm = sum(1 for e in os.scandir(rec / "frames") if e.name.lower().endswith(".pgm"))
        except OSError:
            n_pgm = 0
        log.info("compacting the recording %s (%d uncompressed frame files) while the app is idle", rec, n_pgm)
        with self._work:
            res = compact_recording(rec, should_stop=lambda: not self._idle_now() or self._skipped(rec),
                                    workers=self.workers)
        self.results = (self.results + [res])[-50:]
        self._changed(rec)
        if res["done"]:
            self._failures.pop(str(rec), None)
            saved = (res["bytes_before"] - res["bytes_after"]) / 1e9
            extra = f"; {len(res['unconverted'])} unreadable frame(s) kept as they are" if res["unconverted"] else ""
            log.info("recording %s compacted: %d frames, %.2f GB saved (%.2f GB -> %.2f GB)%s", rec, res["frames"],
                     saved, res["bytes_before"] / 1e9, res["bytes_after"] / 1e9, extra)
        elif res["stopped"]:
            log.info("compacting the recording %s paused (the app is busy); it goes on later", rec)
        elif res["error"]:
            self._failed(rec, res.get("retry"))
            n, t_next = self._failures[str(rec)]
            when = "when the app starts again" if math.isinf(t_next) else f"in {t_next - time.monotonic():.0f} s"
            log.warning("compacting the recording %s: %s (%d frame(s) failed this run); tried again %s", rec,
                        res["error"], int(res.get("failed", 0)), when)
