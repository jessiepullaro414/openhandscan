"""A mesh model too large for the free memory is meshed in parts, and the parts make the same mesh (2026-12-21).

A 445 s scan's model reached about 347,000 bricks; Make mesh built one Open3D grid of all of them and the app died
inside Open3D. Now (``ohs.track.recon_tsdf``, module docstring "Meshing"): a model whose grid fits in the free memory
is meshed as before; a larger one in boxes of bricks with a border of one brick, each box keeping the triangles whose
centre lies in it, the boxes' meshes joined where they meet. These tests check:

* the parts give the mesh the whole grid gives, bit for bit after the fixed order (vertices, triangles, normals,
  sigma, looks), on a rendered scene with a 1 mm wall, a thick block and a table, with small parts forced (many
  borders across the wall); also with bricks waiting in the computer's memory, and on a stand-in graphics card;
* the way is chosen by the free memory (a figure the tests give, never this PC's): unknown or enough for the model's
  own grid, the whole grid as before (also with less than ``MESH_SPARE_BYTES`` free, and a model without bricks gives
  its empty mesh); short, parts; too short for even a part, :class:`MemoryError` saying what was needed and what was
  free; above ``MESH_WHOLE_MAX_BRICKS`` always parts; a live snapshot logs nothing and draws nothing on an error;
* twins (vertices Open3D makes once per edge at a grid point where the TSDF is exactly 0) join exactly; the one
  difference: coincident vertices of zero-area triangles are joined into one (no surface changes);
* Open3D's own out-of-memory (a ``RuntimeError`` the pipeline took for an empty model) is a :class:`MemoryError`,
  the whole grid failing that way falls back to parts, and the pipeline does not turn it into an empty mesh;
* the mesh's sigma terms worked out a block of vertices at a time are the same values.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("open3d")

import ohs.track.recon_tsdf as RT  # noqa: E402
from ohs.track.recon_tsdf import ConfidenceTsdf  # noqa: E402

W, H, F_PX = 320, 200, 180.0
K = np.array([[F_PX, 0.0, (W - 1) / 2], [0.0, F_PX, (H - 1) / 2], [0.0, 0.0, 1.0]])
TARGET = np.array([0.0, 0.0, 12.0])
# boxes (lo, hi) mm standing on the table z = 0: a thick block and a wall 1 mm thick
BOXES = [((-34.0, -14.0, 0.0), (-8.0, 14.0, 24.0)), ((6.0, -0.5, 0.0), (36.0, 0.5, 28.0))]


def _look_at(c: np.ndarray) -> np.ndarray:
    z = TARGET - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = c
    return T


def _depth(T: np.ndarray) -> np.ndarray:
    """Exact depth (mm along the view) of the table and the boxes."""
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(us - K[0, 2]) / F_PX, (vs - K[1, 2]) / F_PX, np.ones((H, W))], -1).reshape(-1, 3)
    D, o = rays @ T[:3, :3].T, T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / D[:, 2]
        t[~(t > 0)] = np.inf
        for lo, hi in BOXES:
            t1, t2 = (np.array(lo) - o) / D, (np.array(hi) - o) / D
            tn, tf = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
            t = np.minimum(t, np.where((tn < tf) & (tn > 0), tn, np.inf))
    return np.where(np.isfinite(t), t, 0.0).reshape(H, W).astype(np.float32)


def _poses() -> list:
    out = []
    for a in np.arange(0.0, 360.0, 30.0):
        r, e = np.radians(a), np.radians(40.0)
        out.append(_look_at(TARGET + 160.0 * np.array([np.sin(r) * np.cos(e), np.cos(r) * np.cos(e), np.sin(e)])))
    return out


def _model(**kw) -> ConfidenceTsdf:
    """The scene fused on the processor, every channel on (as a markerless scan)."""
    m = ConfidenceTsdf(K, (W, H), voxel_mm=1.0, trunc_mm=4.0, depth_min_mm=60.0, depth_max_mm=400.0, backend="cpu",
                       back_mm=2.0, opposite_mm=1.0, **kw)
    rng = np.random.default_rng(3)
    for T in _poses():
        d = _depth(T)
        m.integrate(d, rng.uniform(0.2, 1.0, d.shape).astype(np.float32), T)
    return m


@pytest.fixture(scope="module")
def scene():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RT, "available_bytes", lambda: None)  # the reference: the whole grid, whatever this PC has free
        m = _model()
        whole = m.extract_mesh(with_sigma=True, with_looks=True)
    return m, whole


def _total(m) -> int:
    return m.n_bricks + len(m._h_enc)


@pytest.fixture
def small_parts(monkeypatch):
    """``use(budget, m)``: a free-memory figure that makes parts of at most ``budget`` bricks of ``m`` (no spare,
    the joined mesh counted), short of the model's own grid."""
    monkeypatch.setattr(RT, "MESH_MIN_PART_BRICKS", 27, raising=False)
    monkeypatch.setattr(RT, "MESH_SPARE_BYTES", 0)

    def use(budget: int, m) -> None:
        free = getattr(RT, "MESH_JOIN_BYTES_PER_BRICK", 0) * _total(m) + 2 * RT.MESH_BYTES_PER_BRICK * budget + 1
        assert free < _total(m) * RT.MESH_BYTES_PER_BRICK
        monkeypatch.setattr(RT, "available_bytes", lambda: free)

    return use


def _same(a: tuple, b: tuple) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def _parts_said(caplog, final: bool = False) -> int:
    said = [r.getMessage() for r in caplog.records if "parts of at most" in r.getMessage()]
    assert said, "the mesh was not made in parts"
    if final:  # the final mesh says so in the app's log (INFO): on a real scan that line is the only proof
        assert all(r.levelno == logging.INFO for r in caplog.records if "parts of at most" in r.getMessage())
    return int(said[-1].split(" in ")[1].split()[0])


@pytest.mark.parametrize("budget", [60, 400])
def test_parts_make_the_same_mesh(scene, small_parts, caplog, budget):
    m, whole = scene
    assert len(whole[1]) > 20000 and m.n_bricks > 4 * budget
    # the wall stands in the mesh (both faces): the parts must not lose it
    V = whole[0]
    on_wall = (V[:, 0] > 10) & (V[:, 0] < 32) & (V[:, 2] > 4) & (V[:, 2] < 24) & (np.abs(V[:, 1]) < 2.5)
    assert (V[on_wall, 1] > 0).sum() > 300 and (V[on_wall, 1] < 0).sum() > 300
    small_parts(budget, m)
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        got = m.extract_mesh(with_sigma=True, with_looks=True)
    assert _parts_said(caplog, final=True) > (3 if budget == 400 else 20)
    _same(got, whole)
    _same(m.extract_mesh(), whole[:3])


def test_parts_unordered_and_points(scene, small_parts, caplog, monkeypatch):
    """``ordered=False`` (a live snapshot) and the points: the same content, in another order."""
    m, whole = scene
    monkeypatch.setattr(RT, "available_bytes", lambda: None)
    ref_u = m.extract_mesh(ordered=False)
    ref_p = m.extract_points(with_sigma=True)
    small_parts(100, m)
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        got_u = m.extract_mesh(ordered=False)
        got_p = m.extract_points(with_sigma=True)
    _parts_said(caplog)
    from ohs.mesh.order import order_mesh  # noqa: PLC0415

    _same(order_mesh(*got_u), order_mesh(*ref_u))

    def rows(p):
        r = np.column_stack([p[0], p[1], p[2].astype(np.float64)])
        return r[np.lexsort(r.T[::-1])]

    assert len(got_p[0]) == len(ref_p[0]) > 10000
    assert rows(got_p).tobytes() == rows(ref_p).tobytes()


def test_parts_with_bricks_in_the_computers_memory(small_parts, caplog, monkeypatch):
    """A model past the card's share (bricks waiting in the computer's memory, X4r-14) meshed in parts: the mesh of
    the same scene fused with room for all."""
    monkeypatch.setattr(RT, "available_bytes", lambda: None)  # the moves are not held back by this PC's memory
    ref = _model()
    whole = ref.extract_mesh(with_sigma=True, with_looks=True)
    one = max(len(ref._frame_bricks(_depth(T), T)) for T in _poses())
    m = _model(resident_bricks=one + 200)
    assert m.capacity_status()["on_host"] > 500
    small_parts(150, m)
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        got = m.extract_mesh(with_sigma=True, with_looks=True)
    _parts_said(caplog)
    _same(got, whole)


def test_parts_on_a_stand_in_card(scene, small_parts, caplog):
    """The pool on the graphics card (a stand-in whose buffers are numpy bytes): the parts read it piece by piece."""
    from test_recon_pool_spill import _on_fake_card  # noqa: PLC0415

    m, whole = scene
    g = _on_fake_card(m)
    g.self_check = lambda: None  # the stand-in has no canary or last launch
    small_parts(120, g)
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        got = g.extract_mesh(with_sigma=True, with_looks=True)
    _parts_said(caplog)
    _same(got, whole)


def test_the_way_is_chosen_by_the_free_memory(scene, monkeypatch):
    m, whole = scene
    calls = []
    real = ConfidenceTsdf.to_open3d

    def spy(self, o3d, o3c, sel=None):
        calls.append(sel is None)
        return real(self, o3d, o3c, sel)

    monkeypatch.setattr(ConfidenceTsdf, "to_open3d", spy)
    grid = m.n_bricks * RT.MESH_BYTES_PER_BRICK
    assert grid < RT.MESH_SPARE_BYTES  # a small model: its grid is under the spare
    # not known, or enough for the model's own grid (also less than the spare, as on a busy PC): the whole grid,
    # once, as before
    for free in (None, grid, RT.MESH_SPARE_BYTES - 1, 10 * RT.MESH_SPARE_BYTES):
        calls.clear()
        monkeypatch.setattr(RT, "available_bytes", lambda f=free: f)
        _same(m.extract_mesh(with_sigma=True, with_looks=True), whole)
        assert calls == [True]
    calls.clear()
    monkeypatch.setattr(RT, "MESH_SPARE_BYTES", 0)
    monkeypatch.setattr(RT, "available_bytes", lambda: grid - 1)  # short of its own grid: parts
    _same(m.extract_mesh(with_sigma=True, with_looks=True), whole)
    assert len(calls) >= 1 and not any(calls)
    # above the line, not even the smallest part: a MemoryError that says what was needed and what was free, no mesh
    monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", m.n_bricks - 1, raising=False)
    monkeypatch.setattr(RT, "available_bytes", lambda: 100 * RT.MESH_BYTES_PER_BRICK)
    with pytest.raises(MemoryError, match=r"needs at least .* GB of free memory .*; 0\.0 GB is free"):
        m.extract_mesh(with_sigma=True)
    with pytest.raises(MemoryError):
        m.extract_points()


@pytest.mark.parametrize("free_mb", [100, 300])
def test_too_little_for_parts_tries_the_whole_grid_as_before(scene, monkeypatch, free_mb):
    """Under the line, with less free than its own grid and no part plannable: the whole grid is tried, as the old
    code did (the page file may hold it), and gives the whole mesh byte for byte."""
    m, whole = scene
    monkeypatch.setattr(RT, "available_bytes", lambda: free_mb << 20)
    assert (free_mb << 20) < m.n_bricks * RT.MESH_BYTES_PER_BRICK
    _same(m.extract_mesh(with_sigma=True, with_looks=True), whole)
    if whole[0].size:
        assert len(m.extract_points()[0]) > 10000


def test_a_failed_whole_grid_with_no_part_plannable_is_a_memory_error(scene, monkeypatch):
    """... and when that whole grid fails, the MemoryError with the figures (no empty mesh)."""
    m, _ = scene
    real = ConfidenceTsdf.to_open3d

    def whole_fails(self, o3d, o3c, sel=None):
        if sel is None:
            raise MemoryError("Open3D had no memory for the grid")
        return real(self, o3d, o3c, sel)

    monkeypatch.setattr(ConfidenceTsdf, "to_open3d", whole_fails)
    monkeypatch.setattr(RT, "available_bytes", lambda: 100 << 20)
    with pytest.raises(MemoryError, match=r"needs at least .* GB of free memory .*; 0\.1 GB is free"):
        m.extract_mesh(with_sigma=True)


def test_a_model_without_bricks_gives_its_empty_mesh(monkeypatch):
    """Fused frames but no brick (nothing in range): the empty mesh and no points, as before, whatever is free."""
    m = ConfidenceTsdf(K, (W, H), voxel_mm=1.0, trunc_mm=4.0, depth_min_mm=60.0, depth_max_mm=400.0, backend="cpu")
    m.integrate(np.zeros((H, W), np.float32), np.ones((H, W), np.float32), _poses()[0])
    assert m.n_integrated >= 1 and m.n_bricks == 0
    for free in (None, 0, 1 << 20):
        monkeypatch.setattr(RT, "available_bytes", lambda f=free: f)
        V, F, N, S, L = m.extract_mesh(with_sigma=True, with_looks=True)
        assert len(V) == len(F) == 0
        assert len(m.extract_points()[0]) == 0


def test_a_live_snapshot_logs_nothing(scene, monkeypatch, caplog):
    """A live snapshot (``ordered=False``, every 1.5 s or more) writes no log line, whole or in parts."""
    m, _ = scene
    for line, free in ((m.n_bricks, None), (m.n_bricks, 1 << 40), (m.n_bricks - 1, None), (m.n_bricks - 1, 1 << 40)):
        monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", line, raising=False)
        monkeypatch.setattr(RT, "MESH_MAX_PART_BRICKS", 4000, raising=False)
        monkeypatch.setattr(RT, "available_bytes", lambda f=free: f)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=RT.log.name):
            assert len(m.extract_mesh(ordered=False)[1]) > 20000
        assert [r.getMessage() for r in caplog.records] == []


def test_open3d_without_memory_is_a_memory_error(scene, monkeypatch, caplog):
    m, whole = scene
    words = ("[Open3D Error] (void *__cdecl open3d::core::MemoryManagerCPU::Malloc(unsigned __int64,const class "
             "open3d::core::Device &)) MemoryManagerCPU.cpp:20: CPU malloc failed")

    def fail():
        raise RuntimeError(words)

    monkeypatch.setattr(RT, "available_bytes", lambda: 3 << 30)
    with pytest.raises(MemoryError, match=r"Open3D had no memory for the marching cubes \(about .* GB needed, 3\.0 GB"):
        RT._o3d_memory(fail, "the marching cubes", 5 << 30)
    with pytest.raises(RuntimeError, match="keys should"):  # other Open3D errors are left as they are
        RT._o3d_memory(lambda: (_ for _ in ()).throw(RuntimeError("Input number of keys should > 0")), "x", 1)
    # the whole grid failing so (the estimate was short) falls back to parts: the same mesh
    real = ConfidenceTsdf.to_open3d

    def whole_fails(self, o3d, o3c, sel=None):
        if sel is None:
            RT._o3d_memory(fail, "the grid", 1)
        return real(self, o3d, o3c, sel)

    monkeypatch.setattr(ConfidenceTsdf, "to_open3d", whole_fails)
    monkeypatch.setattr(RT, "MESH_MIN_PART_BRICKS", 27, raising=False)
    monkeypatch.setattr(RT, "available_bytes", lambda: 10 * (m.n_bricks * RT.MESH_BYTES_PER_BRICK + RT.MESH_SPARE_BYTES))
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        got = m.extract_mesh(with_sigma=True, with_looks=True)
    _parts_said(caplog)
    _same(got, whole)


def test_the_pipeline_does_not_hide_a_memory_error_but_the_snapshot_draws_nothing(caplog):
    """A MemoryError (the model's, or Open3D's own since 2026-12-21) ends Make mesh (``mesh_with_sigma``) instead of
    passing for an empty scan; the live snapshot (``mesh()``) draws nothing, as it did when Open3D's lack of memory was
    a RuntimeError: no error reaches the scan's frame loop."""
    from types import SimpleNamespace

    from ohs.app.pipeline import FramePipeline

    def extract_mesh(**kw):
        raise MemoryError("making the mesh needs at least 1.0 GB of free memory; 0.5 GB is free")

    for confidence in (True, False):
        fake = SimpleNamespace(_check_open=lambda: None, finish_start=lambda: None, finish_probation=lambda: None,
                               has_confidence=confidence,
                               markerless=SimpleNamespace(n_integrated=5, extract_mesh=extract_mesh))
        fake.mesh = lambda ordered=True, empty_on_error=True, f=fake: FramePipeline.mesh(f, ordered, empty_on_error)
        with pytest.raises(MemoryError):
            FramePipeline.mesh_with_sigma(fake, with_looks=True)
    V, F, N = FramePipeline.mesh(fake, ordered=False)
    assert len(V) == len(F) == 0


def test_a_large_model_is_meshed_in_parts_whatever_is_free(scene, monkeypatch, caplog):
    """Above ``MESH_WHOLE_MAX_BRICKS`` (the largest whole grid known to work) always parts of at most
    ``MESH_MAX_PART_BRICKS``, also when the free memory is plenty or not known."""
    m, whole = scene
    monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", m.n_bricks - 1, raising=False)
    monkeypatch.setattr(RT, "MESH_MAX_PART_BRICKS", 150, raising=False)
    monkeypatch.setattr(RT, "MESH_MIN_PART_BRICKS", 27, raising=False)
    for free in (None, 1 << 40):
        monkeypatch.setattr(RT, "available_bytes", lambda f=free: f)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=RT.log.name):
            got = m.extract_mesh(with_sigma=True, with_looks=True)
        assert _parts_said(caplog) > 5
        _same(got, whole)
    monkeypatch.setattr(RT, "MESH_WHOLE_MAX_BRICKS", m.n_bricks, raising=False)  # at the line: the whole grid
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=RT.log.name):
        _same(m.extract_mesh(with_sigma=True, with_looks=True), whole)
    assert not any("parts of at most" in r.getMessage() for r in caplog.records)


def test_the_job_does_not_keep_an_empty_mesh_for_an_open3d_failure():
    """``mesh_with_sigma`` (the mesh Make mesh keeps) raises Open3D's failures; only its refusal of a grid without
    blocks is an empty mesh. The live snapshot (``mesh()``) still draws nothing on an error, as before."""
    from types import SimpleNamespace

    from ohs.app.pipeline import FramePipeline

    def model(words):
        def extract_mesh(**kw):
            raise RuntimeError(words)
        return SimpleNamespace(n_integrated=5, extract_mesh=extract_mesh)

    def pipe(words, confidence):
        p = SimpleNamespace(_check_open=lambda: None, finish_start=lambda: None, finish_probation=lambda: None,
                            has_confidence=confidence, markerless=model(words))
        p.mesh = lambda ordered=True, empty_on_error=True: FramePipeline.mesh(p, ordered, empty_on_error)
        return p

    oom = "[Open3D Error] MemoryManagerCPU.cpp:20: CPU malloc failed"
    none = "[Open3D Error] HashMap.cpp:361: Input number of keys should > 0, but got 0."
    for confidence in (True, False):
        with pytest.raises(RuntimeError, match="malloc failed"):
            FramePipeline.mesh_with_sigma(pipe(oom, confidence), with_looks=True)
        V, F, N, S, L = FramePipeline.mesh_with_sigma(pipe(none, confidence), with_looks=True)
        assert len(V) == len(F) == 0
    V, F, N = FramePipeline.mesh(pipe(oom, True), ordered=False)  # the live snapshot: empty, as before
    assert len(V) == 0


def test_sigma_terms_in_blocks_are_the_same(scene, monkeypatch):
    m, whole = scene
    V, F, N = whole[:3]
    ref = RT.mesh_sigma_terms(V, F, N, voxel_mm=1.0, parts=True)
    monkeypatch.setattr(RT, "SIGMA_ROWS", 997, raising=False)  # many blocks, none on a round number
    assert len(V) > 20 * 997
    got = RT.mesh_sigma_terms(V, F, N, voxel_mm=1.0, parts=True)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    assert RT.mesh_sigma_terms(V, F, N, voxel_mm=1.0).tobytes() == (ref[0] + ref[1]).tobytes()


def test_boxes_cover_every_brick_once():
    rng = np.random.default_rng(5)
    keys = np.unique(rng.integers(-20, 20, (3000, 3)), axis=0)
    boxes = RT._mesh_boxes(keys, 200)
    owned = np.zeros(len(keys), dtype=int)
    for lo, hi, sel in boxes:
        own = np.all((keys >= lo) & (keys < hi), axis=1)
        owned += own
        border = np.all((keys >= lo - 1) & (keys <= hi), axis=1)
        assert np.array_equal(np.flatnonzero(border), sel) and len(sel) <= 200 or own.sum() == 1
    assert (owned == 1).all() and len(boxes) > 10


def _o3d_mesh(keys, values):
    """Open3D's marching cubes of a grid of ``keys`` (1 mm voxels) whose tsdf and colour ``values(keys)`` gives."""
    import open3d as o3d
    import open3d.core as o3c

    vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"),
                                        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                                        attr_channels=((1), (1), (3)), voxel_size=1.0, block_resolution=8,
                                        block_count=len(keys) + 64, device=o3c.Device("CPU:0"))
    buf, _ = vbg.hashmap().activate(o3c.Tensor(np.ascontiguousarray(keys, np.int32)))
    idx = buf.cpu().numpy().astype(np.int64)
    t, c = values(keys)
    vbg.attribute("tsdf").numpy()[idx] = t.reshape(-1, 8, 8, 8, 1)
    vbg.attribute("weight").numpy()[idx] = 10.0
    vbg.attribute("color").numpy()[idx] = c.reshape(-1, 8, 8, 8, 3)
    m = vbg.extract_triangle_mesh(weight_threshold=3.0)
    return (m.vertex.positions.numpy().copy(), m.triangle.indices.numpy().astype(np.int64),
            m.vertex.normals.numpy().copy(), m.vertex.colors.numpy().copy())


def _grid_points(keys):
    lz, ly, lx = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
    loc = np.stack([lx, ly, lz], -1).reshape(-1, 3)  # Open3D's voxel order in a block: x fastest
    return keys[:, None, :] * 8 + loc[None]


def _in_parts(keys, values, budget):
    parts = []
    for lo, hi, sel in RT._mesh_boxes(keys, budget):
        got = RT._part_mesh(*_o3d_mesh(keys[sel], values), lo * 8.0, hi * 8.0, 1.0)
        if got is not None:
            parts.append(got)
    return RT._join_parts(parts)


def test_twin_vertices_join_exactly(monkeypatch):
    """A hollow sphere whose TSDF is exactly 0 at grid points: Open3D makes a vertex there once per edge (twins with
    the same bits); whole and in parts are the same, byte for byte, after the fixed order (the stars' hash runs)."""
    from ohs.mesh.order import order_mesh

    R, cen = 13.0, np.array([20.0, 21.0, 19.0])
    keys = np.array([[i, j, k] for i in range(-1, 6) for j in range(-1, 6) for k in range(-1, 6)])

    def values(ks):
        g = _grid_points(ks)
        t = np.clip((R - np.linalg.norm(g - cen, axis=-1)) / 4.0, -1, 1).astype(np.float32)
        c = np.stack([np.float32(0.01) * (g[..., 0] % 7), np.float32(0.02) * (g[..., 1] % 5),
                      np.full(g.shape[:2], 0.3)], -1).astype(np.float32)
        return t, c

    V, F, N, C = _o3d_mesh(keys, values)
    _, cnt = np.unique(V, axis=0, return_counts=True)
    assert cnt[cnt > 1].sum() > 100  # twins
    ref = order_mesh(V.astype(np.float64), F, N.astype(np.float64), C)
    stars = []
    real = RT._star_hashes
    monkeypatch.setattr(RT, "_star_hashes", lambda *a, **k: stars.append(1) or real(*a, **k))
    for budget in (40, 80, 150):
        _same(order_mesh(*_in_parts(keys, values, budget)), ref)
    assert stars


def test_coincident_vertices_of_zero_area_triangles_are_joined():
    """The one difference from the whole grid's mesh (module docstring "Meshing"): a voxel exactly 0 among negative
    ones makes six vertices at one point (same bits, same star of eight zero-area triangles); near a box side the
    join makes them one. The triangles and every position are kept: no surface changes."""
    keys = np.array([[i, j, k] for i in range(3) for j in range(2) for k in range(2)])
    u = np.array([12, 7, 7])

    def values(ks):
        g = _grid_points(ks)
        t = np.where((g == u).all(-1), 0.0, -0.5).astype(np.float32)
        return t, np.full(g.shape[:2] + (3,), 0.1, np.float32)

    V, F, N, C = _o3d_mesh(keys, values)
    got = RT._part_mesh(V, F, N, C, np.array([-np.inf] * 3), np.array([13.0, np.inf, np.inf]), 1.0)
    J = RT._join_parts([got])
    assert len(V) == 6 and len(J[0]) == 1  # six coincident vertices joined into one
    assert len(J[1]) == len(F) == 8
    assert np.unique(V, axis=0).tobytes() == np.unique(J[0].astype(np.float32), axis=0).tobytes()

    def areas(V, F):
        return np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)

    assert (areas(V, F) == 0).all() and (areas(J[0], J[1]) == 0).all()
