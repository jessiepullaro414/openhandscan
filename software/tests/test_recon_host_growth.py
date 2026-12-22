"""The table of the bricks waiting in the computer's memory grows by a bounded step, and a move keeps back room for one
part of the meshing, not for the whole model's grid (2026-12-21).

A 445 s scan was refused a move with "4.1 GB free, 9.6 GB needed to move 16382 bricks": of the 9.6 GiB, about 4.1 GB
were rows the table would have grown by (half of itself) and 3.6 GB the grid meshing made of the whole model. The mesh
is now made in parts above ``MESH_WHOLE_MAX_BRICKS`` (tests/test_recon_mesh_parts.py), so a move keeps back one part's
grid (``MESH_MAX_PART_BRICKS``), and the table grows by at most ``HOST_GROW_ROWS`` rows beyond the move. The bricks
are the same, byte for byte, however many steps the table took.
"""
from __future__ import annotations

import numpy as np
import pytest

import ohs.track.recon_tsdf as RT
from ohs.track.recon_tsdf import NVOX, ConfidenceTsdf
from test_recon_pool_spill import _by_key, _frames, _fuse, _model, _small


def test_the_table_grows_in_bounded_steps_and_keeps_every_byte(monkeypatch):
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    fr = _frames()
    path = fr + fr[::-1] + fr  # bricks go to memory, come back and go again
    ref = _model("cpu")
    _fuse(ref, path)
    one = max(len(ref._frame_bricks(d, T)) for d, _, T in fr)
    monkeypatch.setattr(RT, "HOST_GROW_ROWS", 40, raising=False)
    grown = []
    real = ConfidenceTsdf._host_resize

    def resize(self, cap):
        if cap > self._hcap:
            grown.append((self._hcap, cap, len(self._h_row)))
        return real(self, cap)

    monkeypatch.setattr(ConfidenceTsdf, "_host_resize", resize)
    m = _small("cpu", one + 300)
    moved = []
    real_reserve = ConfidenceTsdf._host_reserve
    monkeypatch.setattr(ConfidenceTsdf, "_host_reserve", lambda self, k: moved.append(k) or real_reserve(self, k))
    _fuse(m, path)
    st = m.capacity_status()
    assert st["full"] is False and st["on_host"] > 0 and st["brought_back"] > 0
    assert len(grown) > 3, grown  # several steps
    for old, cap, live in grown[1:]:  # each step: what the move needs and at most 40 rows more
        assert cap - live <= max(moved) + 40, (old, cap, live)
    (ka, ca), (kb, cb) = _by_key(m), _by_key(ref)
    assert np.array_equal(ka, kb)
    for c in ca:
        assert ca[c].tobytes() == cb[c].tobytes(), c


def test_a_small_table_grows_as_before(monkeypatch):
    """``_host_reserve`` below the step's bound grows the table by half of itself (rows in use and the move), as it
    always did; above the bound, by the bound beyond the move."""
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    m = _small("cpu", 10 ** 6)
    caps = []
    real = ConfidenceTsdf._host_resize
    monkeypatch.setattr(ConfidenceTsdf, "_host_resize", lambda self, cap: caps.append(cap) or real(self, cap))

    def move(k):  # a move: k rows reserved, then in use (as _host_put makes them)
        rows = m._host_reserve(k)
        assert len(rows) == k
        m._h_row = np.concatenate([m._h_row, rows])

    for k in (100, 200, 250, 300, 500, 400, 900):
        live = len(m._h_row)
        grows = len(m._hfree) < k
        move(k)
        if grows:
            assert caps[-1] == int(np.ceil(1.5 * (live + k))), (live, k, caps)
    assert len(caps) >= 3
    monkeypatch.setattr(RT, "HOST_GROW_ROWS", 300, raising=False)
    live = len(m._h_row)
    move(len(m._hfree) + 1000)  # past the bound: the move and 300 rows more
    assert caps[-1] == len(m._h_row) + 300


def test_a_move_keeps_back_one_part_of_the_meshing(monkeypatch):
    """The free memory a move needs: the margin, the rows, and one part's grid, not the whole model's."""
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    m = _small("cpu", 10 ** 6)
    _fuse(m, _frames()[:6])
    total = m.n_bricks
    assert total > 400
    monkeypatch.setattr(RT, "MESH_MAX_PART_BRICKS", 100, raising=False)
    k = 50
    rows_needed = int(np.ceil(1.5 * k))
    per_row = NVOX * 4 * (len(m._channels) + 1) + 12
    need = rows_needed * per_row + RT.HOST_MARGIN_BYTES + k * per_row + 100 * (12 + 20 * NVOX)
    monkeypatch.setattr(RT, "available_bytes", lambda: need)  # enough for one part, short of the whole model's grid
    rows = m._host_reserve(k)
    assert len(rows) == k
    m2 = _small("cpu", 10 ** 6)
    m2._hcap = 0
    m2.n_bricks = total
    monkeypatch.setattr(RT, "available_bytes", lambda: need - 1)
    with pytest.raises(MemoryError, match="needed to move 50 bricks"):
        m2._host_reserve(k)
