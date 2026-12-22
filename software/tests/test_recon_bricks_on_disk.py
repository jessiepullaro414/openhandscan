"""A scan larger than the computer's memory is still fused whole: the waiting bricks go to a file on disk (2026-12-22).

The owner's scan of a whole engine (567 s, 16,706 frames, 1 mm) filled the table of the bricks waiting in the computer's
memory at frame ~9,400 (225,812 bricks, 7.4 GB); the next move was refused and from then on "new surface is not fused":
the last 44 % of the scan was missing. Now a model that was given a folder (``spill_dir``) sends the bricks the
computer's memory cannot take to a file there, and they come back from it exactly as they went: the scan's size is
bounded by the disk, not by the memory, and the model and its mesh are the ones made with room for all. A scan that fits
in memory makes no file. When the disk is short too, the move is refused as before (counted), and the message names both
figures. The file goes with the model (close, reset, an error, a model dropped); a left-over one of a process that ended
is swept (:func:`ohs.track.recon_tsdf.sweep_brick_files`).

Free memory and free disk are faked here (``available_bytes``, ``disk_free_bytes``): nothing depends on this PC's.
"""
from __future__ import annotations

import gc
import logging
import os

import numpy as np
import pytest

import ohs.track.recon_tsdf as RT
from ohs.track.recon_tsdf import NVOX
from test_recon_pool_spill import _by_key, _frames, _fuse, _model, _small

PREFIX = ".mesh_bricks."


@pytest.fixture(autouse=True)
def _memory_not_known(monkeypatch):
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    monkeypatch.setattr(RT, "disk_free_bytes", lambda folder: None, raising=False)
    # small segments of the file (the default's segment is half a GB laid out channel by channel)
    monkeypatch.setattr(RT, "DISK_SEG_ROWS", 64, raising=False)
    monkeypatch.setattr(RT, "physical_memory_bytes", lambda: 24 << 30, raising=False)  # the disk margin: 12 GB


def _short_memory(monkeypatch, grows: int = 0) -> None:
    """The computer's memory lets the table of waiting bricks grow ``grows`` times, then has nothing free."""
    asked = [0]

    def avail():
        asked[0] += 1
        return None if asked[0] <= grows else 0

    monkeypatch.setattr(RT, "available_bytes", avail)


def _files(folder) -> list:
    return sorted(p for p in folder.iterdir() if p.name.startswith(PREFIX))


def _scene():
    fr = _frames()
    path = fr + fr[::-1] + fr  # bricks go away, come back and go again
    ref = _model("cpu")
    _fuse(ref, path)
    one = max(len(ref._frame_bricks(d, T)) for d, _, T in fr)
    return path, ref, one


def _same_bricks(a, b) -> None:
    (ka, ca), (kb, cb) = _by_key(a), _by_key(b)
    assert np.array_equal(ka, kb)
    assert set(ca) == set(cb)
    for c in ca:
        assert ca[c].tobytes() == cb[c].tobytes(), c


def _same_mesh(a, b) -> None:
    pytest.importorskip("open3d")
    ga = a.extract_mesh(with_sigma=True, with_looks=True)
    gb = b.extract_mesh(with_sigma=True, with_looks=True)
    assert len(ga[1]) > 1000
    for x, y in zip(ga, gb):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


@pytest.mark.parametrize("grows", [0, 2])
def test_short_memory_sends_the_waiting_bricks_to_disk_and_the_whole_scene_is_fused(monkeypatch, tmp_path, grows):
    """(a) The free memory faked small: the scene needs more waiting bricks than fit, and is fused whole (no brick
    refused), the same bricks byte for byte and the same mesh as with room for all; (b) bricks went to disk and came
    back. ``grows=2``: the memory takes some, the disk the rest."""
    path, ref, one = _scene()
    folder = tmp_path / "Scans with spaces \u00e4\u00f6 \u5927"  # spaces and letters beyond ASCII
    folder.mkdir()
    reads = []
    bf = getattr(RT, "_BrickFile", None)
    if bf is not None:
        real = bf.read
        monkeypatch.setattr(bf, "read", lambda self, rows, c, dt: reads.append(len(rows)) or real(self, rows, c, dt))
    _short_memory(monkeypatch, grows)
    m = _small("cpu", one + 300)
    m.spill_dir = str(folder)
    _fuse(m, path)
    monkeypatch.setattr(RT, "available_bytes", lambda: None)  # meshing below as with room
    st = m.capacity_status()
    assert st["bricks_refused"] == 0 and st["full"] is False and st["no_memory"] is False, st
    assert st["bricks"] == ref.n_bricks and st["on_host"] > 0 and st["brought_back"] > 0, st
    assert st["on_disk"] > 0 and st["disk_mb"] > 0, st
    assert sum(reads) > 0  # bricks came back from the file
    assert len(_files(folder)) == 1
    _same_bricks(m, ref)
    _same_mesh(m, ref)
    m.close()
    assert _files(folder) == []
    ref.close()


def test_meshing_in_parts_reads_the_file_piece_by_piece(monkeypatch, tmp_path):
    """Meshing in parts (``to_open3d(sel=...)``) reads the bricks on disk part by part, never all at once, and makes
    the mesh the model with room for all makes in the same parts."""
    pytest.importorskip("open3d")
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    _fuse(m, path)
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    on_disk = m.capacity_status()["on_disk"]
    assert on_disk > 400
    monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", 50)
    monkeypatch.setattr(RT, "MESH_MAX_PART_BRICKS", 150)
    monkeypatch.setattr(RT, "MESH_MIN_PART_BRICKS", 27)
    monkeypatch.setattr(RT, "MESH_PIECE_BRICKS", 64)
    reads = []
    real = RT._BrickFile.read
    monkeypatch.setattr(RT._BrickFile, "read", lambda self, rows, c, dt: reads.append(len(rows)) or real(self, rows, c, dt))
    _same_mesh(m, ref)
    assert reads and max(reads) <= 64 and sum(reads) >= on_disk
    m.close()


def test_bricks_to_disk_and_back_are_byte_for_byte(monkeypatch, tmp_path):
    """(b) Every bit pattern (NaNs with payloads, infinities, denormals) comes back as it went, in any order, across
    segments, after rows were freed and used again."""
    monkeypatch.setattr(RT, "DISK_SEG_ROWS", 8)
    ch = ("tsdf", "nobs", "luv")
    f = RT._BrickFile(tmp_path, ch)
    rng = np.random.default_rng(3)

    def bricks(n):
        return {c: (rng.integers(0, 2 ** 32, (n, NVOX), dtype=np.uint64).astype(np.uint32)
                    if c == "luv" else rng.integers(0, 2 ** 32, (n, NVOX), dtype=np.uint64).astype(np.uint32).view(np.float32))
                for c in ch}

    rows = f.reserve(37, "test")
    assert len(rows) == 37 and len(np.unique(rows)) == 37
    data = bricks(37)
    perm = rng.permutation(37)
    for part in (np.sort(perm[:20]), np.sort(perm[20:])):  # written in two scattered pieces
        for c in ch:
            f.write(rows[part], c, data[c][part])
    for _ in range(3):
        o = rng.permutation(37)
        for c in ch:
            got = f.read(rows[o], c, data[c].dtype)
            assert got.dtype == data[c].dtype and got.tobytes() == data[c][o].tobytes(), c
    gone = rows[::3]
    f.release(gone)
    keep = np.setdiff1d(rows, gone)
    again = f.reserve(len(gone), "test")
    assert set(again.tolist()) == set(gone.tolist())  # freed rows are used again
    new = bricks(len(again))
    for c in ch:
        f.write(again, c, new[c])
        assert f.read(again, c, new[c].dtype).tobytes() == new[c].tobytes()
        k = np.searchsorted(rows, keep)
        assert f.read(keep, c, data[c].dtype).tobytes() == data[c][k].tobytes()
    # every row freed: the file keeps its size and the same rows are used again, without growing (nor zero-filling)
    size, cap = f.nbytes, f.cap
    assert size > 0
    f.release(rows)
    assert f.live == 0 and f.nbytes == size
    again = f.reserve(37, "test")
    assert f.cap == cap and f.nbytes == size and set(again.tolist()) == set(rows.tolist())
    for c in ch:
        f.write(again, c, data[c])
        assert f.read(again, c, data[c].dtype).tobytes() == data[c].tobytes()
    p = f.path
    assert p.is_file()
    f.close()
    assert not p.exists()


def test_the_disk_margin_follows_the_machine(monkeypatch):
    """The file leaves the larger of 8 GB and half the physical memory free on its disk (the page file grows there
    when the memory is exhausted, exactly when the file is written)."""
    for mem, margin in ((4 << 30, 8 << 30), (32 << 30, 16 << 30), (None, 8 << 30)):
        monkeypatch.setattr(RT, "physical_memory_bytes", lambda m=mem: m)
        assert RT.disk_margin_bytes() == margin
    monkeypatch.undo()
    real = RT.physical_memory_bytes()
    assert real is None or real > 1 << 30


def _state(m) -> dict:
    """Everything a take may change: the pool (index, keys, bytes, ages), the waiting index and rows, the counters."""
    n = m.n_bricks
    s = {"n": n, "cap": m.capacity, "keys": m._keys[:n].copy(), "es": m._enc_sorted.copy(), "ss": m._slot_sorted.copy(),
         "he": m._h_enc.copy(), "hr": m._h_row.copy(), "hf": m._hfree.copy(), "last": m._last.copy(),
         "back": m._n_back, "spills": m._n_spills, "refused": m._refused_enc.copy(), "ni": m.n_integrated,
         "dfree": m._disk.free.copy(), "dlive": m._disk.live, "dkeys": m._disk.keys.copy()}
    for c in (*m._channels, "luv"):
        s["pool_" + c] = m._bufs[c][: m.capacity * NVOX].copy()
    return s


def _same_state(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            assert x.shape == y.shape and x.tobytes() == y.tobytes(), k
        else:
            assert x == y, k


class _ShortFile:
    """The brick file's handle, whose reads come back empty (as at the end of a file cut short)."""

    def __init__(self, f):
        self.f = f

    def readinto(self, mv):
        return 0

    def __getattr__(self, name):
        return getattr(self.f, name)


@pytest.mark.parametrize("fault", ["error", "short"])
def test_a_read_that_fails_while_bricks_come_back_leaves_the_model_as_it_was(monkeypatch, tmp_path, fault):
    """B1 (review): bricks coming back from the file are read before the model changes. A read that fails (an error,
    or a file that ends early) is raised and leaves the pool, its index, the waiting rows and the counters exactly as
    they were; with the fault gone the same frame and the rest fuse to the model with room for all, byte for byte."""
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    real = RT._BrickFile.read
    armed = [False]

    def read(self, rows, c, dt):
        if not armed[0]:
            return real(self, rows, c, dt)
        if fault == "error":
            raise OSError("the drive went away")
        f = self._state["f"]
        self._state["f"] = _ShortFile(f)
        try:
            return real(self, rows, c, dt)
        finally:
            self._state["f"] = f

    monkeypatch.setattr(RT._BrickFile, "read", read)
    failed_at = None
    for i, (d, s, T) in enumerate(path):
        before = _state(m) if m._disk is not None else None
        bytes_before = _by_key(m) if before is not None else None
        armed[0] = before is not None and m._disk.live > 0
        try:
            m.integrate(d, s, T)
        except OSError as e:
            assert ("went away" if fault == "error" else "ended early") in str(e)
            failed_at = i
            break
        finally:
            armed[0] = False
    assert failed_at is not None, "no brick came back from the file"
    _same_state(_state(m), before)
    (ka, ca), (kb, cb) = _by_key(m), bytes_before
    assert np.array_equal(ka, kb) and all(ca[c].tobytes() == cb[c].tobytes() for c in ca)
    _fuse(m, path[failed_at:])  # the fault gone: the same frame again, and the rest
    st = m.capacity_status()
    assert st["bricks_refused"] == 0 and st["brought_back"] > 0
    _same_bricks(m, ref)
    m.close()
    assert _files(tmp_path) == []


def test_a_read_that_fails_while_meshing_is_raised_and_changes_nothing(monkeypatch, tmp_path):
    """Meshing (in parts) that cannot read the file raises the error (no mesh, never a mesh with a hole); the model
    is untouched: with the fault gone its mesh is the one with room for all; the file goes with the model."""
    pytest.importorskip("open3d")
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    _fuse(m, path)
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    assert m.capacity_status()["on_disk"] > 0
    monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", 50)
    monkeypatch.setattr(RT, "MESH_MAX_PART_BRICKS", 150)
    monkeypatch.setattr(RT, "MESH_MIN_PART_BRICKS", 27)
    real = RT._BrickFile.read

    def broken(self, rows, c, dt):
        raise OSError("the drive went away")

    monkeypatch.setattr(RT._BrickFile, "read", broken)
    with pytest.raises(OSError, match="went away"):
        m.extract_mesh(with_sigma=True)
    monkeypatch.setattr(RT._BrickFile, "read", real)
    _same_mesh(m, ref)
    m.close()
    assert _files(tmp_path) == []


def test_a_drive_that_cannot_be_reached_ends_in_a_counted_refusal(monkeypatch, tmp_path, caplog):
    """A drive gone during a move (its size cannot be asked, writes fail): the move is refused and counted as a move
    without memory, with the reason in the log; no error ends the scan."""
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    _fuse(m, path[:12])
    assert m.capacity_status()["on_disk"] > 0

    def gone(self, *a):
        raise OSError("the device is not ready")

    monkeypatch.setattr(RT._BrickFile, "_size", gone)
    monkeypatch.setattr(RT._BrickFile, "write", gone)
    with caplog.at_level(logging.WARNING, logger=RT.log.name):
        _fuse(m, path[12:])
    st = m.capacity_status()
    assert st["no_memory"] is True and st["bricks_refused"] > 0, st
    said = [r.getMessage() for r in caplog.records if "no memory to move bricks off the card" in r.getMessage()]
    assert said and "not ready" in said[0], said
    m.close()
    assert _files(tmp_path) == []


def test_the_file_goes_with_the_model(monkeypatch, tmp_path):
    """(c) The file is removed on close, on reset, when the model is dropped without a close, and after an error."""
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    _fuse(m, path[:25])
    assert len(_files(tmp_path)) == 1
    m.reset()
    assert _files(tmp_path) == []
    _fuse(m, path[:25])
    assert len(_files(tmp_path)) == 1
    del m
    gc.collect()
    assert _files(tmp_path) == []
    # an error while bricks come back from the disk: the job fails (nothing is hidden), and the release removes the file
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)

    def broken(self, rows, c, dt):
        raise OSError("the drive went away")

    _fuse(m, path[:25])
    monkeypatch.setattr(RT._BrickFile, "read", broken)
    with pytest.raises(OSError, match="went away"):
        _fuse(m, path[25:])
    assert len(_files(tmp_path)) == 1
    m.close()
    assert _files(tmp_path) == []
    ref.close()


def test_a_write_that_fails_is_a_refused_move_and_nothing_else_changes(monkeypatch, tmp_path, caplog):
    """A write to the file that fails (a full or lost drive) moves nothing: the move is refused and counted as a move
    without memory is, the bricks stay where they were, and the file goes with the model."""
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)

    def broken(self, rows, c, a):
        raise OSError("no space left on the device")

    monkeypatch.setattr(RT._BrickFile, "write", broken)
    b = _small("cpu", one + 300)  # without a folder: the move is refused as today
    with caplog.at_level(logging.WARNING, logger=RT.log.name):
        _fuse(m, path)
    _fuse(b, path)
    sm, sb = m.capacity_status(), b.capacity_status()
    assert sm["bricks_refused"] > 0 and sm["no_memory"] is True and sm["on_disk"] == 0
    for k in ("bricks", "bricks_refused", "requests_refused", "calls_refused", "first_refused_call"):
        assert sm[k] == sb[k], k
    _same_bricks(m, b)
    assert any("no space left" in r.getMessage() for r in caplog.records)
    m.close()
    assert _files(tmp_path) == []


@pytest.mark.parametrize("first_ok", [False, True])
def test_a_short_disk_refuses_as_before_and_says_both_figures(monkeypatch, tmp_path, caplog, first_ok):
    """(d) The free disk faked small too: the move is refused through the path of today ("new surface is not fused",
    counted), the message names the memory's and the disk's figures, and nothing the model holds is corrupted: the
    bricks are those of a model without a folder that refused the same. ``first_ok``: the file's first growth has
    room, the later ones do not."""
    path, ref, one = _scene()
    asked = [0]

    def disk_free(folder):
        asked[0] += 1
        return None if first_ok and asked[0] == 1 else 4096

    _short_memory(monkeypatch, 0)
    monkeypatch.setattr(RT, "disk_free_bytes", disk_free)
    m = _small("cpu", one + 300)
    m.spill_dir = str(tmp_path)
    with caplog.at_level(logging.INFO, logger=RT.log.name):
        _fuse(m, path)
    st = m.capacity_status()
    assert st["full"] is True and st["bricks_refused"] > 0 and st["no_memory"] is True, st
    said = [r.getMessage() for r in caplog.records]
    assert any("new surface is not fused" in s for s in said)
    refusal = [s for s in said if "no memory to move bricks off the card" in s]
    assert refusal and "free on the disk" in refusal[0] and "GB" in refusal[0], said
    assert "12.0 GB kept free for the system" in refusal[0], refusal  # the margin: half of the faked 24 GB
    if not first_ok:
        b = _small("cpu", one + 300)
        _fuse(b, path)
        sb = b.capacity_status()
        for k in ("bricks", "bricks_refused", "requests_refused", "calls_refused", "first_refused_call"):
            assert st[k] == sb[k], k
        _same_bricks(m, b)
        assert _files(tmp_path) == []  # the empty file is not kept
    else:
        assert st["on_disk"] > 0, st  # what went to disk before it was short stays there, whole (read below)
    # every brick the model holds reads back whole (the download reads the file too)
    keys, ch = m.download()
    assert len(keys) == st["bricks"] and all(len(a) == len(keys) for a in ch.values())
    m.close()
    assert _files(tmp_path) == []


def test_a_scan_that_fits_makes_no_file_and_is_untouched(monkeypatch, tmp_path):
    """With memory to spare a model with a folder is the model of today: the same bricks in the same slots and rows,
    and no file."""
    path, ref, one = _scene()
    a = _small("cpu", one + 300)
    b = _small("cpu", one + 300)
    b.spill_dir = str(tmp_path)
    _fuse(a, path)
    _fuse(b, path)
    assert np.array_equal(a._keys[: a.n_bricks], b._keys[: b.n_bricks])
    assert np.array_equal(a._h_enc, b._h_enc) and np.array_equal(a._h_row, b._h_row)
    (ka, ca), (kb, cb) = a.download(), b.download()
    assert np.array_equal(ka, kb)
    for c in ca:
        assert ca[c].tobytes() == cb[c].tobytes(), c
    assert b.capacity_status()["on_disk"] == 0
    assert list(tmp_path.iterdir()) == []


def test_without_a_folder_a_short_memory_refuses_as_today(monkeypatch, tmp_path):
    """The live model (and every model not given a folder) never writes to disk: a move without memory is refused
    as it always was."""
    path, ref, one = _scene()
    _short_memory(monkeypatch, 0)
    m = _small("cpu", one + 300)
    assert m.spill_dir is None
    _fuse(m, path)
    st = m.capacity_status()
    assert st["bricks_refused"] > 0 and st["no_memory"] is True and st["on_disk"] == 0


def test_left_over_files_are_swept(tmp_path):
    """A file of a process that ended, or of this process but no model's any more, is removed; one of a running
    model, or of another process that is alive, is left; nothing else in the folder is touched."""
    me = os.getpid()
    dead = tmp_path / f"{PREFIX}999999.0.bin"
    other = tmp_path / f"{PREFIX}4242.0.bin"
    mine_old = tmp_path / f"{PREFIX}{me}.99999.bin"
    odd = tmp_path / f"{PREFIX}notapid.bin"
    unrelated = tmp_path / "mesh_bricks.bin"
    for p in (dead, other, mine_old, odd, unrelated):
        p.write_bytes(b"x")
    live = RT._BrickFile(tmp_path, ("tsdf",))
    gone = RT.sweep_brick_files(tmp_path, alive=lambda pid: pid in (4242, me))
    assert sorted(gone) == sorted([dead, mine_old])
    assert other.exists() and odd.exists() and unrelated.exists() and live.path.exists()
    live.close()
    assert RT.sweep_brick_files(tmp_path / "missing", alive=lambda pid: False) == []
