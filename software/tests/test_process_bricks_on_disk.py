"""``process_recording`` hands ``ProcessParams.brick_dir`` to the mesh model (``spill_dir``), so a pass whose model
outgrows the computer's memory lets its waiting bricks wait in a file there (ohs.track.recon_tsdf, "Bricks on disk"):
the pass's models are byte for byte those of a pass with room for all, and so are its files that are the same on every
run (the trajectory, the laser points; of the mesh its counts); nothing is refused, and no file is left in the folder.
Without ``brick_dir`` (tools, tests, the default) the model has no folder, as before.

On the processor the model's pool is the whole model (no moves); here it is made small (``resident_bricks``) so that it
moves bricks off, and the free memory is faked at nothing while a move asks for it (meshing is then not held back).
"""
from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("open3d")

import ohs.track.recon_tsdf as RT  # noqa: E402
from recordings import scan_recording  # noqa: E402

N = 6


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    return scan_recording(tmp_path_factory.mktemp("bricks") / "rec", n_frames=N, image_size=(640, 400), realistic=True,
                          seed=4, depth_every=0)


def _params(**kw):
    from ohs.app.pipeline import PipelineParams
    from ohs.app.process import ProcessParams

    # the confidence model on the processor too (left to "auto" it is the graphics card's model only)
    return ProcessParams(pipeline=PipelineParams(recon="confidence"), export=("ply",), **kw)


def _files(out):
    """The pass's files that are the same bytes on every run. ``mesh.ply`` is not, even on the base without any move
    (four runs of this pass gave four different files, 2026-12-22): only its header (the counts) is compared, and
    the model it is made of is compared byte for byte (:func:`_digest`)."""
    got = {n: (out / n).read_bytes() for n in ("trajectory.csv", "laser_points.ply") if (out / n).exists()}
    raw = (out / "mesh.ply").read_bytes()
    got["mesh.ply header"] = raw[: raw.index(b"end_header")]
    return got


RUN_TO_RUN = ("snh2",)  # differs between two runs of this pass on the base itself, without any move (2026-12-22)


def _digest(m) -> str:
    """Every brick of the model, by key, every channel but ``RUN_TO_RUN``: one digest (the bytes the mesh is made of;
    tests/test_recon_bricks_on_disk.py compares every channel, on scenes that are the same on every run)."""
    import hashlib

    import numpy as np

    keys, ch = m.download()
    o = np.argsort(RT._encode(keys), kind="stable")
    h = hashlib.sha256(np.ascontiguousarray(keys[o]).tobytes())
    for c in sorted(set(ch) - set(RUN_TO_RUN)):
        h.update(c.encode())
        h.update(np.ascontiguousarray(ch[c][o]).tobytes())
    return h.hexdigest()


class _Spy:
    """Every ConfidenceTsdf made: its resident limit forced (``resident``, None: as made), what it held at close."""

    def __init__(self, monkeypatch):
        self.resident: int | None = None
        self.closed: list[dict] = []
        self.frame_max = 0
        self.short = False  # the free memory faked at nothing while a move asks for it
        self.writes = 0
        spy = self
        init, close, slots = RT.ConfidenceTsdf.__init__, RT.ConfidenceTsdf.close, RT.ConfidenceTsdf._slots_for
        reserve = RT.ConfidenceTsdf._host_reserve

        def _init(self, *a, **k):
            if spy.resident is not None:  # a small pool that starts small (it would start at 4096 bricks)
                k["resident_bricks"], k["initial_bricks"] = spy.resident, 64
            init(self, *a, **k)

        def _close(self):
            if not getattr(self, "_spied", False):
                self._spied = True
                spy.closed.append({"spill_dir": self.spill_dir, **self.capacity_status(), "model": _digest(self)})
            close(self)

        def _slots(self, keys):
            spy.frame_max = max(spy.frame_max, len(keys))
            return slots(self, keys)

        def _reserve(self, m):
            monkeypatch.setattr(RT, "available_bytes", (lambda: 0) if spy.short else (lambda: None))
            try:
                return reserve(self, m)
            finally:
                monkeypatch.setattr(RT, "available_bytes", lambda: None)

        monkeypatch.setattr(RT.ConfidenceTsdf, "__init__", _init)
        monkeypatch.setattr(RT.ConfidenceTsdf, "close", _close)
        monkeypatch.setattr(RT.ConfidenceTsdf, "_slots_for", _slots)
        monkeypatch.setattr(RT.ConfidenceTsdf, "_host_reserve", _reserve)
        monkeypatch.setattr(RT, "available_bytes", lambda: None)
        bf = getattr(RT, "_BrickFile", None)
        if bf is not None:
            w = bf.write

            def _write(self, rows, c, a):
                spy.writes += 1
                return w(self, rows, c, a)

            monkeypatch.setattr(bf, "write", _write)


def test_the_pass_hands_its_folder_to_the_model_and_its_files_are_the_same(rec, tmp_path, monkeypatch):
    from ohs.app.process import process_recording

    monkeypatch.setattr(RT, "DISK_SEG_ROWS", 256, raising=False)
    spy = _Spy(monkeypatch)
    process_recording(rec, tmp_path / "whole", params=_params())  # room for all: the reference, and its sizes
    models = {"whole": [c["model"] for c in spy.closed]}
    total = max(c["bricks"] for c in spy.closed)
    assert total > spy.frame_max + 60, (total, spy.frame_max)  # the scene is larger than one frame's bricks
    assert all(c["spill_dir"] is None for c in spy.closed)  # without brick_dir: no folder
    spy.resident = spy.frame_max + (total - spy.frame_max) // 3
    spy.closed.clear()
    process_recording(rec, tmp_path / "memory", params=_params())  # moves to the computer's memory
    assert max(c["on_host"] for c in spy.closed) > 0 or max(c["spills"] for c in spy.closed) > 0
    models["memory"] = [c["model"] for c in spy.closed]
    folder = tmp_path / "bricks folder \u00e9"
    folder.mkdir()
    spy.closed.clear()
    spy.short = True
    rep = process_recording(rec, tmp_path / "disk", params=dataclasses.replace(_params(), brick_dir=str(folder)))
    fused = [c for c in spy.closed if c["spills"] > 0]
    assert fused, spy.closed
    assert all(c["spill_dir"] == str(folder) for c in spy.closed if c["spills"] > 0)
    assert spy.writes > 0  # bricks went to the file
    assert all(c["bricks_refused"] == 0 and not c["no_memory"] for c in spy.closed), spy.closed
    assert list(folder.iterdir()) == []  # the file went with the model
    models["disk"] = [c["model"] for c in spy.closed]
    assert models["disk"] == models["memory"] == models["whole"]  # every model of the pass, byte for byte
    assert _files(tmp_path / "disk") == _files(tmp_path / "memory") == _files(tmp_path / "whole")
    assert isinstance(rep, dict)
