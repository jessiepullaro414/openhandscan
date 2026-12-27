"""Work-group sizes of the GPU depth matcher (ohs.vision.depth_gpu) for any disparity range.

Each path line of the two aggregation kernels is a team of ``ND / DPT`` work-items; a work-group
holds ``lines_v`` (vertical) or ``lines_h`` (horizontal) such teams. The owner's real calibration
(rectified f 1095 px, baseline 59.8 mm, 150-450 mm) gives 304 disparities at 1280x800: 19 work-items
a line, 304 a vertical group with the default 16 lines, more than the 256 a Radeon 680M allows, and
the scan went to the processor. :func:`group_lines` now takes fewer lines per group where the default
does not fit; the lines of a group only share loads and barriers, so the depth is the same.

* CPU-only: the chooser (limits 256, 512, 1024, disparity counts including the owner's) and the
  matcher's setup on a fake 256-work-item device (the options it builds the program with).
* GPU (skipped without one; the planner runs them): smaller groups give the same disparity bit for
  bit, and a rig with the owner's focal length and baseline runs on the GPU and agrees with the
  processor matcher to the tolerance of test_vision_depth_gpu.test_gpu_matches_cpu_on_planes.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import test_vision_depth as tvd
from ohs import compute
from ohs.app.pipeline import default_depth_params, effective_scale
from ohs.vision.depth import DepthEstimator, DepthParams, disparity_range
from ohs.vision import depth_gpu
from ohs.vision.depth_gpu import GpuStereoMatcher, GpuTuning

OWNER_F, OWNER_B = 1095.11, 59.839  # rectified at 1280x800, from the owner's calibration.json (2026-12-14)
TEAM = dict(vertical="team", horizontal="team")  # the kernels whose groups these tests are about, not the default


def test_owner_range_is_304_disparities():
    assert disparity_range(OWNER_F, OWNER_B, 150.0, 450.0) == (136, 304)
    assert disparity_range(OWNER_F / 2, OWNER_B, 150.0, 450.0) == (62, 160)  # live half size: 10 x 16 = 160 fits


@pytest.mark.parametrize("limit", [256, 512, 1024])
def test_group_lines_fit_the_limit_and_keep_the_default_where_it_fits(limit):
    t = GpuTuning()
    for nd in list(range(16, 1025, 16)) + [304]:
        ts = nd // t.dpt
        for default in (t.lines_v, t.lines_h, 1, 3, 32):
            got = depth_gpu.group_lines(ts, default, limit)
            assert 1 <= got <= default and ts * got <= limit, (nd, default, got)
            if ts * default <= limit:
                assert got == default, (nd, default, got)  # today's size wherever it fits
            else:
                assert ts * (got + 1) > limit  # as many lines as fit


def test_group_lines_owner_rig():
    group_lines = depth_gpu.group_lines
    t = GpuTuning()
    ts = 304 // t.dpt
    assert ts == 19
    assert (group_lines(ts, t.lines_v, 256), group_lines(ts, t.lines_h, 256)) == (13, 2)
    assert (group_lines(ts, t.lines_v, 512), group_lines(ts, t.lines_h, 512)) == (16, 2)
    # the scorecard and simulated rigs (208 and 112 disparities) keep 16 and 2 on a 256 limit
    assert (group_lines(13, 16, 256), group_lines(7, 16, 256), group_lines(13, 2, 256)) == (16, 16, 2)


def test_group_lines_refuse_a_team_larger_than_the_limit():
    with pytest.raises(RuntimeError, match="work-items per group"):
        depth_gpu.group_lines(17, 16, 16)


# ------------------------------------------------------------------ the setup on a fake device
class _FakeKernel:
    def __init__(self, dev, name):
        self.dev, self.name = dev, name

    def get_work_group_info(self, param, device):
        return self.dev.kernel_limits.get(self.name, self.dev.device.max_work_group_size)

    def set_args(self, *args):
        pass


def _fake_device(limit, kernel_limits=None):
    """Just enough of ohs.compute.ComputeDevice and pyopencl for GpuStereoMatcher._setup (no GPU)."""
    dev = SimpleNamespace(name="fake", ctx=None, builds=[], kernel_limits=dict(kernel_limits or {}))
    dev.device = SimpleNamespace(max_work_group_size=limit, single_fp_config=1)
    dev.cl = SimpleNamespace(
        Kernel=lambda prg, name: _FakeKernel(dev, name),
        Buffer=lambda *a, **k: object(),
        kernel_work_group_info=SimpleNamespace(WORK_GROUP_SIZE=0),
        mem_flags=SimpleNamespace(READ_WRITE=1, READ_ONLY=2, COPY_HOST_PTR=4),
        device_fp_config=SimpleNamespace(CORRECTLY_ROUNDED_DIVIDE_SQRT=1),
    )
    dev.new_queue = lambda profiling=False: None
    dev.program = lambda src, opts: dev.builds.append(list(opts))
    return dev


def _opt(opts, key):
    return int(next(o for o in opts if o.startswith(f"-D{key}=")).split("=")[1])


def _local_sizes(m):
    return {name: ls for name, _, _, ls in m._calls}


def test_owner_range_sets_up_on_a_256_work_item_gpu():
    """The fault: 'the GPU allows 256 work-items per group, the matcher needs 304'."""
    dev = _fake_device(256)
    K = np.array([[OWNER_F, 0, 639.5], [0, OWNER_F, 399.5], [0, 0, 1.0]])
    m = GpuStereoMatcher(dev, K, OWNER_B, DepthParams(), 136, 304, tuning=GpuTuning(**TEAM))
    m._setup(800, 1280)
    opts = dev.builds[-1]
    assert (_opt(opts, "ND"), _opt(opts, "NV"), _opt(opts, "NHR")) == (304, 13, 1)  # one row: a team over 16
    ls = _local_sizes(m)
    assert ls["sgm_vertical"] == (19, 13) and ls["sgm_horizontal"] == (19, 1)
    assert m._calls[2][2] == (19, 99 * 13)  # vertical global size: whole groups covering 1280 columns


def test_default_ranges_keep_todays_options():
    """Where today's sizes fit, the program is built with the same options as before (same result)."""
    for f, (w, h) in ((720.0, (1280, 800)), (360.0, (640, 400))):
        dev = _fake_device(256)
        mind, nd = disparity_range(f, tvd.B, 150.0, 450.0)
        m = GpuStereoMatcher(dev, np.diag([f, f, 1.0]), tvd.B, DepthParams(), mind, nd, tuning=GpuTuning(**TEAM))
        m._setup(h, w)
        assert len(dev.builds) == 1
        opts = dev.builds[0]
        assert (_opt(opts, "NV"), _opt(opts, "NHR")) == (16, 2)
        assert _local_sizes(m)["sgm_vertical"] == (nd // 16, 16)


def test_a_kernel_limit_below_the_device_limit_takes_fewer_lines():
    """A kernel that allows fewer work-items than the device (e.g. for its registers) is rebuilt once
    with fewer lines; the other kernel keeps its size."""
    dev = _fake_device(1024, {"sgm_vertical": 256})
    m = GpuStereoMatcher(dev, np.diag([OWNER_F, OWNER_F, 1.0]), OWNER_B, DepthParams(), 136, 304,
                         tuning=GpuTuning(**TEAM))
    m._setup(800, 1280)
    assert [(_opt(o, "NV"), _opt(o, "NHR")) for o in dev.builds] == [(16, 1), (13, 1)]


@pytest.mark.parametrize("nd, rows", [(160, 2), (208, 2), (256, 2), (272, 1), (304, 1), (496, 1)])
def test_a_wide_range_takes_one_row_per_group_in_the_horizontal_kernel(nd, rows):
    """More than 256 disparities (a team over 16 work-items): one row per group, faster on the Radeon 680M
    (GpuTuning.lines_h_wide); up to 256 today's two. The tuning can ask for two again."""
    def built(**tuning):
        dev = _fake_device(1024)
        m = GpuStereoMatcher(dev, np.diag([OWNER_F, OWNER_F, 1.0]), OWNER_B, DepthParams(), 100, nd,
                             tuning=GpuTuning(**TEAM, **tuning))
        m._setup(800, 1280)
        return _opt(dev.builds[-1], "NHR"), _local_sizes(m)["sgm_horizontal"]

    assert built() == (rows, (nd // 16, rows))
    assert built(lines_h_wide=2) == (2, (nd // 16, 2))
    assert built(lines_h=1) == (1, (nd // 16, 1))


def test_a_gpu_below_256_work_items_still_goes_to_the_cpu():
    """The 16 x 16 kernels (census, filters) need 256 work-items per group: as before, no GPU matcher."""
    dev = _fake_device(128)
    m = GpuStereoMatcher(dev, np.diag([OWNER_F, OWNER_F, 1.0]), OWNER_B, DepthParams(), 136, 304,
                         tuning=GpuTuning(**TEAM))
    with pytest.raises(RuntimeError, match="work-items per group"):
        m._setup(800, 1280)


# ------------------------------------------------------------------ on the GPU (the planner runs these)
@pytest.fixture
def gpu():
    dev = compute.get_device()
    if dev is None:
        pytest.skip(f"no GPU: {compute.status()}")
    return dev


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_fewer_lines_per_group_give_the_same_disparity(gpu, scale):
    """The lines of a work-group are independent: 1 or 5 lines per group equal today's 16 and 2, bit for bit."""
    w = {0.5: 640, 1.0: 1280}[scale]
    rng = np.random.default_rng(21)
    inv_z = lambda u, v: 1 / 220.0 + (1 / 380.0 - 1 / 220.0) * np.asarray(u, float) / w + 2e-7 * np.asarray(v, float)  # noqa: E731
    left, right, z_true, d_true, K = tvd.make_pair(scale, inv_z, rng, vertical=True, horizontal=True)
    p = default_depth_params(effective_scale(w))
    mind, nd = disparity_range(float(K[0, 0]), tvd.B, p.min_depth_mm, p.max_depth_mm, p.disparity_margin)
    ref = GpuStereoMatcher(gpu, K, tvd.B, p, mind, nd, tuning=GpuTuning(**TEAM))
    want_d, want_s = ref.disparity_sigma(left, right)
    assert _local_sizes(ref)["sgm_vertical"] == (nd // 16, 16) and _local_sizes(ref)["sgm_horizontal"] == (nd // 16, 2)
    del ref
    # one line per group (a team of 13 or 7 in a wavefront of 32-64) wastes most lanes: only at the small size
    for lv, lh in ((5, 1), (13, 2)) + (((1, 1),) if scale == 0.5 else ()):
        m = GpuStereoMatcher(gpu, K, tvd.B, p, mind, nd, tuning=GpuTuning(**TEAM, lines_v=lv, lines_h=lh))
        d, s = m.disparity_sigma(left, right)
        assert _local_sizes(m)["sgm_vertical"] == (nd // 16, lv) and _local_sizes(m)["sgm_horizontal"] == (nd // 16, lh)
        assert np.array_equal(d, want_d, equal_nan=True) and np.array_equal(s, want_s, equal_nan=True), (lv, lh)
        del m


def test_owner_rig_runs_on_the_gpu_and_matches_the_cpu(gpu, monkeypatch, caplog):
    """A rig with the owner's focal length and baseline (304 disparities at 1280x800): the matcher starts,
    does not fall back, and agrees with the processor matcher as test_gpu_matches_cpu_on_planes asks.

    The plane runs from 220 to 300 mm across the width (not 220-380 as there): at f 1095 that has the same
    disparity slope as the planes test at f 720 (0.062 vs 0.065 px per px), where the absolute 0.1 px bound was
    set. The error of both matchers grows with the slope on these slanted planes; measured on the processor
    (OHS_COMPUTE=cpu, seed 11, 2026-12-14): median 0.104 px, 1.4 % over 1 px on the planes test at f 720;
    0.104 px, 1.5 % here; 0.136 px, 2.3 % on 220-380 mm at f 1095 (slope 0.098), where the GPU measured
    0.113 px: better than the processor, but over the 0.1 bound that belongs to the flatter slope."""
    w, h, _, sig = tvd.RES[1.0]
    monkeypatch.setitem(tvd.RES, 1.0, (w, h, OWNER_F, sig))
    monkeypatch.setattr(tvd, "B", OWNER_B)
    rng = np.random.default_rng(11)
    inv_z = lambda u, v: 1 / 220.0 + (1 / 300.0 - 1 / 220.0) * np.asarray(u, float) / w + 2e-7 * np.asarray(v, float)  # noqa: E731
    left, right, z_true, d_true, K = tvd.make_pair(1.0, inv_z, rng, vertical=True, horizontal=True)
    params = default_depth_params(effective_scale(w))
    est = DepthEstimator(K, OWNER_B, params)
    assert est.num_disparities == 304 and est.backend == "gpu"
    with caplog.at_level(logging.WARNING, logger="ohs.vision.depth"):
        g = est.disparity(left, right)
    assert est.backend == "gpu" and est.gpu_failure is None, est.backend_note
    assert not any("continuing on the CPU" in r.getMessage() for r in caplog.records)
    limit = int(gpu.device.max_work_group_size)
    ls = _local_sizes(est._gpu)
    for name, packed in zip(("sgm_vertical", "sgm_horizontal"), est._gpu._packed):
        assert ls[name][0] * ls[name][1] <= limit
        if packed:
            assert ls[name] == (packed, 19)  # whole teams of 19
    if not est._gpu._packed[0]:
        # a GPU can allow a built kernel fewer work-items than the device says (RTX 3070 Ti: 256 of 1024, 2026-12-16):
        # then fewer lines are right, but never fewer than 256 work-items hold
        assert min(16, min(limit, 256) // 19) <= ls["sgm_vertical"][1] <= min(16, limit // 19)
    c = DepthEstimator(K, OWNER_B, DepthParams(**{**params.__dict__, "backend": "cpu"})).disparity(left, right)
    ov = tvd.overlap_mask(d_true)
    both = ov & np.isfinite(g) & np.isfinite(c)
    assert both.mean() > 0.8 * ov.mean()
    assert np.median(np.abs(g - c)[both]) < 0.15
    eg, ec = np.abs(g - d_true)[ov & np.isfinite(g)], np.abs(c - d_true)[ov & np.isfinite(c)]
    assert np.median(eg) < 0.1 and np.median(eg) <= np.median(ec) + 0.02
    assert np.mean(eg > 1.0) <= np.mean(ec > 1.0) + 0.005
