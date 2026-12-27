"""The packed aggregation kernels of the GPU depth matcher (GpuTuning.vertical / horizontal = "packed",
ohs.vision.depth_gpu "Packed kernels") give the output of the team kernels bit for bit.

* CPU-only: a numpy model of every formula that differs (path step in saturating form, path start, the winner's
  16-bit key, the uniqueness bit mask, the parabola without svmin), each next to today's formula as the team kernels
  have it, over the whole range of values or the edges of it plus random ones, ties and saturation included. The
  model repeats the kernel text by hand, so the constants it uses are looked up in that text.
* CPU-only: the group shapes, and the setup on a fake device, also where the built kernels do not fit it.
* GPU (skipped without one; the planner runs them): packed against team.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

import test_vision_depth as tvd
from ohs import compute
from ohs.vision import depth_gpu
from ohs.vision.depth import DepthParams, disparity_range
from ohs.vision.depth_gpu import LOCAL_SPARE, GpuStereoMatcher, GpuTuning, packed_lines, packed_local_bytes
from test_vision_depth_gpu_groups import OWNER_B, OWNER_F, TEAM, _fake_device, _local_sizes, _opt

BIG, CMAX = 0x3FFF, 124
PACKED = dict(vertical="packed", horizontal="packed")
U16 = np.uint16


# ------------------------------------------------------------------ the path step
def sub_sat(a, b):
    return np.maximum(np.asarray(a, np.int64) - np.asarray(b, np.int64), 0).astype(U16)


def step_today(C, L, left, right, m, P1, P2):
    """sgm_step: C + min(L, min(left, right) + P1, m + P2) - m, 16 bits."""
    v = np.minimum(np.minimum(L, (np.minimum(left, right) + U16(P1)).astype(U16)), (m + U16(P2)).astype(U16))
    return (C + v - m).astype(U16)


def step_sat(C, L, left, right, m, P1, P2):
    """path_step with PSAT."""
    k = (m + U16(P2)).astype(U16)
    M, side = sub_sat(k, L), np.maximum(sub_sat(k, left), sub_sat(k, right))
    return ((C + U16(P2)).astype(U16) - np.maximum(M, sub_sat(side, U16(P1)))).astype(U16)


def step_plain(C, L, left, right, m, P1, P2):
    """path_step without PSAT: C - m may wrap, the sum does not."""
    v = np.minimum(np.minimum(L, (m + U16(P2)).astype(U16)), (np.minimum(left, right) + U16(P1)).astype(U16))
    return (v + ((np.asarray(C, np.int64) - np.asarray(m, np.int64)) & 0xFFFF).astype(U16)).astype(U16)


PENALTIES = [(10, 100), (1, 131), (30, 31), (0, 0), (100, 100), (0, 131)]


@pytest.mark.parametrize("P1, P2", PENALTIES)
def test_path_step_equals_todays_formula(P1, P2):
    """Every excess of L and of the nearer neighbour over the minimum (0 .. CMAX + P2, or no neighbour), for the
    smallest and largest minimum and cost; then random values with both neighbours."""
    e = np.arange(CMAX + P2 + 1, dtype=U16)
    for m in (0, 1, CMAX):
        L = (e[:, None] + U16(m)).astype(U16)
        n = np.append(e + U16(m), U16(BIG))[None, :]
        for C in (0, 1, 63, CMAX):
            for le, ri in ((n, U16(BIG)), (U16(BIG), n)):
                want = step_today(U16(C), L, le, ri, U16(m), P1, P2)
                assert np.array_equal(step_sat(U16(C), L, le, ri, U16(m), P1, P2), want)
                assert np.array_equal(step_plain(U16(C), L, le, ri, U16(m), P1, P2), want)
                assert want.max() <= CMAX + P2 <= 255
    rng = np.random.default_rng(5)
    size = 1_000_000
    m, C = (rng.integers(0, CMAX + 1, size).astype(U16) for _ in range(2))
    L, le, ri = ((m + rng.integers(0, CMAX + P2 + 1, size)).astype(U16) for _ in range(3))
    le[rng.random(size) < 0.1] = BIG
    ri[rng.random(size) < 0.1] = BIG
    want = step_today(C, L, le, ri, m, P1, P2)
    assert np.array_equal(step_sat(C, L, le, ri, m, P1, P2), want)
    assert np.array_equal(step_plain(C, L, le, ri, m, P1, P2), want)


@pytest.mark.parametrize("P1, P2", PENALTIES)
def test_a_path_that_starts_with_zeros_gives_the_costs(P1, P2):
    """Today's kernels take L = C at a path's first pixel; the packed ones run the step with L = left = right = m = 0."""
    C, z = np.arange(CMAX + 1, dtype=U16), U16(0)
    assert np.array_equal(step_sat(C, z, z, z, z, P1, P2), C)
    assert np.array_equal(step_plain(C, z, z, z, z, P1, P2), C)


# ------------------------------------------------------------------ winner, uniqueness, parabola
def finish_today(S, uniq):
    """One pixel as sgm_horizontal finishes it: (winner, violated, sm, sp, minS) from the full sums S[ND]."""
    minS = int(S.min())
    kb = int(np.flatnonzero(S == minS)[0])
    thr = max((minS * 100 + (99 - uniq)) // (100 - uniq), 1 if uniq > 0 else 0) & 0xFFFF
    k = np.arange(len(S))
    far = (k > kb + 1) | (k + 1 < kb)
    inner = 0 < kb < len(S) - 1
    return kb, bool((far & (S < thr)).any()), *((int(S[kb - 1]), int(S[kb + 1])) if inner else (None, None)), minS


def finish_packed(R, svm, uniq, dpt):
    """The same with the packed kernel's arithmetic: R = S - svmin, held as pairs (cell 2 j low, 2 j + 1 high)."""
    nd, np_ = len(R), dpt // 2
    pairs = [int(R[2 * j]) | (int(R[2 * j + 1]) << 16) for j in range(nd // 2)]
    red = []
    for t in range(nd // dpt):
        keys = []
        for j in range(np_):
            w = pairs[t * np_ + j] * dpt + ((2 * j) | ((2 * j + 1) << 16))
            assert w < 2**32 and (pairs[t * np_ + j] & 0xFFFF) * dpt + 2 * j < 2**16  # no carry between the halves
            keys += [w & 0xFFFF, w >> 16]
        km = min(keys)
        red.append(((km // dpt) << 16) | (t * dpt + km % dpt))
    best = min(red)
    kb, minR = best & 0xFFFF, best >> 16
    minS = minR + svm
    thr = max((minS * 100 + (99 - uniq)) // (100 - uniq), 1 if uniq > 0 else 0) & 0xFFFF
    tr = (0x8000 - min(max(thr - svm, 0), 0x7FFF)) * 0x00010001
    allc = ((1 << np_) - 1) * 0x00010001
    viol = False
    for t in range(nd // dpt):
        fine = 0
        for j in range(np_):
            s = pairs[t * np_ + j] + tr
            assert s < 2**32 and (pairs[t * np_ + j] & 0xFFFF) + (tr & 0xFFFF) < 2**16
            fine = (fine >> 1) | (s & 0x80008000)
        fine >>= 16 - np_
        rel = kb - t * dpt
        ex = 0
        if -1 <= rel <= dpt:
            ex = (((0x00010003 if rel & 1 else 0x00018001) << ((rel + 2) >> 1)) & 0xFFFFFFFF) >> 1
        viol |= ((fine | ex) & allc) != allc
    inner = 0 < kb < nd - 1
    return kb, viol, *((int(R[kb - 1]) + svm, int(R[kb + 1]) + svm) if inner else (None, None)), minS


@pytest.mark.parametrize("dpt", [8, 16])
@pytest.mark.parametrize("uniq", [0, 1, 5, 10, 50, 99])
def test_winner_and_uniqueness_equal_todays(dpt, uniq):
    rng = np.random.default_rng(100 * dpt + uniq)
    seen = {True: 0, False: 0}
    for i in range(3000):
        nd = 48
        svm = int(rng.integers(0, 2 * (CMAX + 131) + 1)) if i % 3 else 0
        low, span = int(rng.integers(0, 700)) if i % 4 else 0, int(rng.choice([1, 2, 3, 40, 66]))
        R = rng.integers(low, low + span, nd)          # many ties when the span is small
        if i % 2:  # one clear valley at a chosen place: every position next to a work-item's border comes up
            c = i // 2 % nd
            slope = (6, 60, 300)[i // 2 % 3]
            R = np.minimum(765, i % 7 * low // 6 + slope * np.abs(np.arange(nd) - c) + rng.integers(0, 3, nd))
            svm = 0 if i % 7 == 0 else svm
            if i % 5 == 0:
                R[int(rng.integers(0, nd))] = R.min()   # a second valley as deep
        if i % 97 == 0:
            R[:] = 0 if i % 2 else 765                  # the ends of the range: 255 + 2 * 255
        want = finish_today(R + svm, uniq)
        assert finish_packed(R, svm, uniq, dpt) == want, (i, R, svm)
        seen[want[1]] += 1
    # both answers were tested; at a ratio of 0 nothing is ever refused (no sum is below the smallest)
    assert seen[False] > 50 and (seen[True] > 50 if uniq else seen[True] == 0), seen


@pytest.mark.parametrize("dpt", [8, 16])
def test_the_exclusion_mask_leaves_out_the_winner_and_its_neighbours(dpt):
    np_ = dpt // 2
    for rel in range(-1, dpt + 1):
        ex = (((0x00010003 if rel & 1 else 0x00018001) << ((rel + 2) >> 1)) & 0xFFFFFFFF) >> 1
        got = {2 * j + h for j in range(np_) for h in (0, 1) if ex >> (j + 16 * h) & 1}
        assert got == {c for c in (rel - 1, rel, rel + 1) if 0 <= c < dpt}, rel


def test_the_models_constants_are_the_kernels():
    text = "".join(depth_gpu._SOURCE_PACKED.split())
    for part in ("(((rel&1)?0x00010003u:0x00018001u)<<((rel+2)>>1))>>1", "L[j]=CB[j]-max(M[j],sub_sat(max(a,b),(ushort2)(P1)))",
                 "(0x8000u-(uint)clamp((int)thr-(int)svm,0,0x7FFF))*0x00010001u", "fine=(fine>>1)|((as_uint(S[j])+tr)&0x80008000u)",
                 "as_uint(S[j])*DPT+(uint)((2*j)|((2*j+1)<<16))", "L[j]=v+(CB[j]-(ushort2)(m))"):
        assert part in text, part
    assert f"#define BIG 0x{BIG:X}" in depth_gpu._SOURCE


# ------------------------------------------------------------------ group shapes and setup
def test_packed_lines_owner_rig():
    """304 disparities, 256 work-items, 32 KB: 10 x 2 columns and 5 rows, 190 of 192 and 95 of 96 lanes."""
    assert packed_lines("vertical", 304, 16, 256, 32768, 2) == 10
    assert packed_lines("horizontal", 304, 16, 256, 32768) == 5
    assert packed_lines("horizontal", 304, 16, 256, 32768, want=3) == 3
    assert packed_lines("horizontal", 304, 16, 256, 32768, want=50) == 5


@pytest.mark.parametrize("local_mem", [16384, 32768, 49152])
@pytest.mark.parametrize("limit", [256, 1024])
def test_packed_groups_fit_the_device(limit, local_mem):
    for nd in range(16, 1025, 16):
        for dpt in (8, 16):
            for kernel, cols in (("vertical", 1), ("vertical", 2), ("vertical", 4), ("horizontal", 1)):
                n = packed_lines(kernel, nd, dpt, limit, local_mem, cols)
                one = nd // dpt <= limit and packed_local_bytes(kernel, nd, dpt, 1, cols) + LOCAL_SPARE <= local_mem
                assert (n >= 1) == one, (kernel, nd, dpt, cols)
                if n:
                    assert n * (nd // dpt) <= limit
                    assert packed_local_bytes(kernel, nd, dpt, n, cols) + LOCAL_SPARE <= local_mem


def _setup(tuning=None, limit=256, local_mem=32768, vendor="Advanced Micro Devices, Inc.", nd=304):
    dev = _fake_device(limit)
    dev.sources = []
    build = dev.program
    dev.program = lambda src, opts: (dev.sources.append(src), build(src, opts))[1]
    dev.device.local_mem_size, dev.vendor = local_mem, vendor
    dev.device.vendor = vendor
    dev.cl.kernel_work_group_info.LOCAL_MEM_SIZE = 1  # the fake kernels answer 256 to it: bytes that fit
    m = GpuStereoMatcher(dev, np.diag([OWNER_F, OWNER_F, 1.0]), OWNER_B, DepthParams(), 136, nd, tuning=tuning)
    m._setup(800, 1280)
    return m, dev


def test_the_default_is_packed():
    m, dev = _setup()
    packed, dev_p = _setup(GpuTuning(**PACKED))
    assert m._packed == packed._packed == (10, 5) and dev.sources == dev_p.sources != [depth_gpu._SOURCE]
    assert dev.builds == dev_p.builds


def test_team_is_the_program_without_the_packed_kernels():
    m, dev = _setup(GpuTuning(**TEAM))
    assert dev.sources == [depth_gpu._SOURCE]
    assert not any(o.startswith(("-DPACKED", "-DVC", "-DVQ", "-DHR", "-DPSAT")) for o in dev.builds[0])
    assert _local_sizes(m)["sgm_vertical"] == (19, 13)


def test_packed_setup_on_the_owner_rig():
    m, dev = _setup(GpuTuning(**PACKED))
    o = dev.builds[-1]
    assert [_opt(o, k) for k in ("PACKED_V", "PACKED_H", "VC", "VQ", "HR", "PSAT")] == [1, 1, 10, 2, 5, 1]
    calls = {c[0]: c for c in m._calls}
    assert calls["sgm_vertical"][2:4] == ((640, 19), (10, 19)) and calls["sgm_horizontal"][2:4] == ((800, 19), (5, 19))
    assert _opt(_setup(GpuTuning(**PACKED), vendor="NVIDIA Corporation")[1].builds[-1], "PSAT") == 0
    assert _opt(_setup(GpuTuning(**PACKED, packed_sat=True), vendor="NVIDIA Corporation")[1].builds[-1], "PSAT") == 1


def test_a_packed_kernel_that_does_not_fit_leaves_todays():
    m, dev = _setup(GpuTuning(**PACKED), local_mem=4096)
    assert m._packed == (0, 0) and dev.sources[-1] == depth_gpu._SOURCE
    assert _local_sizes(m)["sgm_vertical"] == (19, 13) and _local_sizes(m)["sgm_horizontal"] == (19, 1)


# ------------------------------------------------------------------ packed kernels the built program refuses
class _BuiltKernel:
    """A kernel that knows which program ("packed" or "team") it is from, with that program's limits."""

    def __init__(self, dev, prg, name):
        self.dev, self.prg, self.name = dev, prg, name

    def get_work_group_info(self, param, device):
        default = {"group": device.max_work_group_size, "local": 1024}[param]
        return self.dev.built_limits.get((*self.prg, self.name, param), self.dev.built_limits.get(
            (self.prg[0], None, self.name, param), default))

    def set_args(self, *args):
        pass


def _refusing_device(limits=None, no_build=()):
    """The fake device with what a real one says only once the program is built: ``limits`` by (program, build number
    of that program or None for all, kernel, "group" or "local"); the programs in ``no_build`` do not compile."""
    dev = _fake_device(256)
    dev.sources, dev.built_limits, count = [], dict(limits or {}), {"packed": 0, "team": 0}
    dev.device.local_mem_size, dev.vendor = 32768, "Advanced Micro Devices, Inc."
    dev.cl.kernel_work_group_info.WORK_GROUP_SIZE, dev.cl.kernel_work_group_info.LOCAL_MEM_SIZE = "group", "local"
    dev.cl.Kernel = lambda prg, name: _BuiltKernel(dev, prg, name)

    def program(src, opts):
        kind = "team" if src == depth_gpu._SOURCE else "packed"
        dev.sources.append(kind)
        dev.builds.append(list(opts))
        count[kind] += 1
        if kind in no_build:
            raise RuntimeError(f"clBuildProgram failed: BUILD_PROGRAM_FAILURE ({kind})\nBuild log:\n1: error")
        return kind, count[kind]

    dev.program = program
    return dev


def _owner_matcher(dev, tuning=None):
    return GpuStereoMatcher(dev, np.diag([OWNER_F, OWNER_F, 1.0]), OWNER_B, DepthParams(), 136, 304, tuning=tuning)


def _shapes(m):
    return [(name, gs, ls) for name, _, gs, ls in m._calls]


REFUSED = {  # what the packed program turns out to be on the device, and how often it is built until that is clear
    "does not build": (dict(no_build=("packed",)), 1),
    "vertical: not one team": (dict(limits={("packed", None, "sgm_vertical", "group"): 16}), 1),
    "horizontal: not one team": (dict(limits={("packed", None, "sgm_horizontal", "group"): 16}), 1),
    "fewer again after the rebuild": (dict(limits={("packed", 1, "sgm_vertical", "group"): 100,
                                                   ("packed", 2, "sgm_vertical", "group"): 60}), 2),
    "vertical: local memory": (dict(limits={("packed", None, "sgm_vertical", "local"): 32769}), 1),
    "horizontal: local memory": (dict(limits={("packed", None, "sgm_horizontal", "local"): 32769}), 1),
}


@pytest.mark.parametrize("why", REFUSED)
def test_a_built_packed_program_that_does_not_fit_leaves_todays(why, caplog):
    """The kernel's own limits are known only after the build. The matcher then takes the team kernels, exactly as if
    they had been chosen, and says so once; it does not raise (its caller would go on on the processor)."""
    fault, builds = REFUSED[why]
    today = _owner_matcher(_refusing_device(), GpuTuning(**TEAM))
    today._setup(800, 1280)
    dev = _refusing_device(**fault)
    m = _owner_matcher(dev, GpuTuning(**PACKED))
    with caplog.at_level(logging.INFO, logger="ohs.vision.depth_gpu"):
        m._setup(800, 1280)
        assert dev.sources == ["packed"] * builds + ["team"]
        assert dev.builds[-1] == today.dev.builds[-1] and _shapes(m) == _shapes(today)
        assert m._packed == (0, 0) and m._lines == today._lines == (13, 1)
        m._setup(400, 640)  # another image size: not tried and not said again
    assert dev.sources == ["packed"] * builds + ["team"] * 2
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "packed" in said[0] and "\n" not in said[0], said


@pytest.mark.parametrize("one", ["vertical", "horizontal"])
def test_one_packed_kernel_that_does_not_fit_leaves_todays(one):
    dev = _refusing_device(limits={("packed", None, "sgm_" + one, "local"): 40000})
    m = _owner_matcher(dev, GpuTuning(**dict(TEAM, **{one: "packed"})))
    m._setup(800, 1280)
    assert dev.sources == ["packed", "team"] and m._packed == (0, 0)


def test_a_packed_kernel_that_allows_fewer_work_items_stays_packed_with_fewer_lines(caplog):
    dev = _refusing_device(limits={("packed", None, "sgm_vertical", "group"): 100})
    m = _owner_matcher(dev, GpuTuning(**PACKED))
    with caplog.at_level(logging.INFO, logger="ohs.vision.depth_gpu"):
        m._setup(800, 1280)
    assert dev.sources == ["packed"] * 2 and m._packed == (5, 5) and not caplog.records
    assert [(_opt(o, "VC"), _opt(o, "HR")) for o in dev.builds] == [(10, 5), (5, 5)]


@pytest.mark.parametrize("tuning", [TEAM, PACKED])
@pytest.mark.parametrize("limits, no_build, match", [
    ({}, ("team", "packed"), r"BUILD_PROGRAM_FAILURE \(team\)"),
    ({(k, None, "census", "group"): 128 for k in ("team", "packed")}, (), "kernel census allows 128 work-items")])
def test_team_kernels_that_fail_raise_as_before(tuning, limits, no_build, match):
    """With and without packed kernels before them: the caller then goes on on the processor."""
    dev = _refusing_device(limits, no_build)
    m = _owner_matcher(dev, GpuTuning(**tuning))
    with pytest.raises(RuntimeError, match=match):
        m._setup(800, 1280)
    assert dev.sources == (["packed"] if tuning == PACKED else []) + ["team"]


@pytest.mark.parametrize("bad", [dict(vertical="fast"), dict(horizontal=""), dict(packed_cols=3), dict(packed_lines_v=-1)])
def test_unknown_packed_settings_are_refused(bad):
    with pytest.raises(ValueError, match="GpuTuning"):
        GpuStereoMatcher(_fake_device(256), np.eye(3), 60.0, DepthParams(), 0, 64, tuning=GpuTuning(**bad))


# ------------------------------------------------------------------ on the GPU (the planner runs these)
@pytest.fixture
def gpu():
    dev = compute.get_device()
    if dev is None:
        pytest.skip(f"no GPU: {compute.status()}")
    return dev


@pytest.mark.parametrize("f, dmin, nd", [(360.0, None, None), (OWNER_F / 2, 62, 160), (OWNER_F, 0, 336)])
def test_packed_equals_team_on_the_gpu(gpu, f, dmin, nd):
    """640x400: a textured plane, noise and a flat picture; every shape and both forms of the path step."""
    inv_z = lambda u, v: 1 / 220.0 + (1 / 380.0 - 1 / 220.0) * np.asarray(u, float) / 640 + 2e-7 * np.asarray(v, float)  # noqa: E731
    left, right, _, _, K = tvd.make_pair(0.5, inv_z, np.random.default_rng(4), vertical=True, horizontal=True)
    if nd is None:
        dmin, nd = disparity_range(f, tvd.B, 150.0, 450.0)
    pairs = [(left, right), tuple(np.random.default_rng(6).integers(0, 256, (2, *left.shape), dtype=np.uint8)),
             (np.full_like(left, 77),) * 2]
    team = GpuStereoMatcher(gpu, K, tvd.B, DepthParams(), dmin, nd, tuning=GpuTuning(**TEAM))
    assert team._packed == (0, 0)
    want = [team._run(*p, None, None, "disp", "sig", "depth", "sigz") for p in pairs]
    for t in (dict(PACKED), dict(PACKED, packed_sat=True, packed_cols=1), dict(PACKED, packed_sat=False, packed_cols=4),
              dict(PACKED, packed_lines_v=3, packed_lines_h=1), dict(TEAM, vertical="packed"),
              dict(TEAM, horizontal="packed")):
        m = GpuStereoMatcher(gpu, K, tvd.B, DepthParams(), dmin, nd, tuning=GpuTuning(**t))
        for p, w in zip(pairs, want):
            for a, b in zip(m._run(*p, None, None, "disp", "sig", "depth", "sigz"), w):
                assert np.array_equal(a, b, equal_nan=True), t
        assert (m._packed[0] > 0) == (t["vertical"] == "packed") and (m._packed[1] > 0) == (t["horizontal"] == "packed")
        del m
