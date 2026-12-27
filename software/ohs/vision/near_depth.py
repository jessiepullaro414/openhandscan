"""Which frames the matcher searches nearer than its cut: a quarter-size check on every frame.

**Why** (owner's scan 14, 2026-12-16; work folders ``D:/OpenHandScan-work/scratch/slide``, ``slide_rev``, ``near2``).
The matcher searches ``DepthParams.min_depth_mm`` (150 mm) .. ``max_depth_mm``. When the scanner comes nearer, the part
drops out of the depth: on scan 14 from 57.8 s 0.1-2 % of the picture had tracking depth while 12-44 % of the matched
view lay nearer than 150 mm; the tracker slid along the cloth and lost the scan for good. With the matcher itself
searching from about 100 mm the same replay tracked every frame. Searching that wide on every frame costs about twice
the matcher's work; this module says which frames need it.

**The check** (:meth:`NearDepth.check`): SGBM at a quarter of the pipeline's size over the disparities of
``z_min * 0.95`` .. twice the cut; its share of matched pixels nearer than the cut, and their share of the picture,
counted where the picture has texture (``TEXTURE_STD``).
**The verification** (near7; work folder ``D:/OpenHandScan-work/scratch/near7``): repeating detail (stripes, rows of
holes) at any depth aliases at quarter size and matches falsely nearer, by up to all of the matched view; near6's
half-size confirmation still let some through (a 3 mm stripe at 600 mm tilted: 9 %; rows of 4 mm holes at 600 mm held
the switch at 2.5 %) and removed true fine-pitch parts (stripes 2-3 mm apart at 120-145 mm). Where the quarter size
finds at least the hold line (``HOLD_SHARE``, ``HOLD_PICTURE``), up to ``VERIFY_BLOCKS`` of its near pixels are
matched again at full size, a block of ``W / 60`` pixels by normalised correlation over every disparity from the near
limit to ``VERIFY_FAR_MM``. The near pixels all count where at least ``VERIFY_AGREE`` of those blocks match best
nearer than the cut; else only the share of them equal to the share of blocks whose near match is better than the far
one by ``VERIFY_MARGIN`` (a far repeat's near and far matches score alike; a near part beside one wins by about 0.4);
with fewer than ``VERIFY_MIN_BLOCKS`` blocks none count. Measured on 212 rendered scenes (near7 explore7.py,
union7.py, recheck7.py; pitch 1-25 mm, 110-800 mm, tilted, low contrast, at 0.5 and full size): no false scene
switched on or held (near6: 4 and 8 at half size, 5 and 12 at full size; the largest false agreement 0.63), 38 of 92
true scenes switched on at half size (near6 46) and 63 at full size (near6 64). A fine pitch near part that aliases at
quarter size is as ambiguous at full size (its near and far matches score alike), so many such views stay unchanged
from before the near search: missed, as by the app without it; never switched on by a far one. A frame under the hold
line pays the quarter size only (8 ms at 1280 x 800 on the owner's mini PC, rendered scenes, near6 9 ms); one above it 21 ms,
at most 33 ms in all (near7 after2.log).
**The switch** (:meth:`NearDepth.wanted`): on when ``CHECK_SHARE`` of the matched pixels (and ``CHECK_PICTURE`` of the
picture) are near; once on, it stays on while ``HOLD_SHARE`` (and ``HOLD_PICTURE``) still are, so a view that hovers
at the line does not switch every frame. The memory is the previous frame's switch only, kept by the caller
(:class:`ohs.app.pipeline.FramePipeline`), and forgotten where the next frame is no ordinary successor (a new scan, a
lost stretch, a rewind or a cut): the same frames in the same order always switch the same way.

What a frame that is switched on gets is decided by the caller: the pipeline's own matcher, searching down to
``z_min`` instead of the cut (``ohs.app.pipeline``, "Near depth"). Nothing is merged and no other matcher makes depth:
the check only decides.

``z_min`` comes from the calibration: the depth whose disparity is ``NEAR_DISP_FRACTION`` (half) of the picture's
width, ``2 f B / W`` (103.6 mm for the owner's scanner at any scale): nearer than that less than half of the left
picture can have a match at all.

Processor only (OpenCV SGBM, ``cv2.setNumThreads`` as the caller has it); no graphics-card kernel.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["NEAR_VERSION", "NearDepth", "NearCheck", "near_limit_mm", "texture_std"]

#: changes when what a switched-on frame gets changes (it is part of the depth cache's key). 1: the first form (a
#: second, half-size near pass merged into the matcher's depth); 2: the matcher itself searches down to z_min
NEAR_VERSION = 2

#: the nearest depth used: disparity at most this share of the picture's width
NEAR_DISP_FRACTION = 0.5
#: the switch goes on when this share of the check's matched pixels is nearer than the cut ...
CHECK_SHARE = 0.03
#: ... and they cover at least this share of the picture
CHECK_PICTURE = 0.01
#: once on, it stays on while this share of matched pixels is near ...
HOLD_SHARE = 0.015
#: ... covering at least this share of the picture
HOLD_PICTURE = 0.005
#: the check counts only pixels whose 5x5 neighbourhood (at the check's quarter size) varies by at least this much
#: (standard deviation, grey levels): a match on a plain dark background or along a lone laser line is no evidence of
#: anything near (near2 mend.log: a dark plain wall at 300 mm switched the check on with share 1.0, and so did a laser
#: line on it; counted on texture only both stay off, scan 14's near frames stay on)
TEXTURE_STD = 3.0
#: the verification (module docstring): blocks matched again at full size ...
VERIFY_BLOCKS = 64
#: ... the share of them whose best match must lie nearer than the cut ...
VERIFY_AGREE = 0.7
#: ... or, in a view with fewer, the near pixels count in the share of blocks whose near match is better by this much
#: (a near part beside a far repeat: near6 test_a_far_periodic_background_beside_a_near_block_keeps_its_values) ...
VERIFY_MARGIN = 0.2
#: ... at least this many blocks with texture ...
VERIFY_MIN_BLOCKS = 16
#: ... searched from the near limit out to this depth (mm)
VERIFY_FAR_MM = 2000.0


def near_limit_mm(f_px: float, baseline_mm: float, width_px: int) -> float:
    """The nearest usable depth (mm): disparity ``NEAR_DISP_FRACTION`` of the picture's width."""
    return float(f_px) * float(baseline_mm) / (NEAR_DISP_FRACTION * float(width_px))


def texture_std(img: np.ndarray, window: int = 5) -> np.ndarray:
    """Standard deviation (grey levels, float32) of ``img`` over a ``window`` x ``window`` neighbourhood."""
    a = img.astype(np.float32)
    m = cv2.boxFilter(a, -1, (window, window))
    return np.sqrt(np.maximum(cv2.boxFilter(a * a, -1, (window, window)) - m * m, np.float32(0.0)))


@dataclass(frozen=True)
class NearCheck:
    """What :meth:`NearDepth.check` found in a frame, and the switch."""

    share: float  # the check's share of matched pixels nearer than the cut
    picture: float  # those pixels' share of the picture
    on: bool  # the frame is searched down to the near limit
    ms: float = 0.0  # the check's time
    agree: float | None = None  # the verified blocks' share matching best nearer than the cut (None: not verified)


class NearDepth:
    """See the module docstring. ``K`` and ``image_size`` of the rectified pictures the matcher sees, ``cut_mm`` its
    ``min_depth_mm``; ``z_min_mm`` None: :func:`near_limit_mm`; ``far_mm`` the matcher's ``max_depth_mm`` (None: twice
    the cut), kept for the caller: since the verification (near7) the quarter size searches out to twice the cut
    whatever the matcher's far end (it caught more true near parts, and the far repeats it adds are verified away)."""

    def __init__(self, K: np.ndarray, baseline_mm: float, image_size: tuple[int, int], cut_mm: float,
                 z_min_mm: float | None = None, far_mm: float | None = None) -> None:
        self.W, self.H = int(image_size[0]), int(image_size[1])
        self.fB = float(K[0, 0]) * float(baseline_mm)
        self.cut = float(cut_mm)
        self.z_min = float(z_min_mm) if z_min_mm is not None else near_limit_mm(K[0, 0], baseline_mm, self.W)
        if not 0 < self.z_min < self.cut:
            raise ValueError(f"the near limit {self.z_min:.1f} mm must lie under the cut {self.cut:.1f} mm")
        self.far = float(far_mm) if far_mm is not None else 2.0 * self.cut
        # quarter size: z_min*0.95 .. twice the cut (the class docstring)
        f = self.fB / 4.0
        lo = max(1, int(math.floor(f / (2.0 * self.cut))))
        hi = int(math.ceil(f / (0.95 * self.z_min)))
        self._q = (lo, int(math.ceil((hi - lo + 1) / 16.0)) * 16)
        self._sq = cv2.StereoSGBM_create(minDisparity=self._q[0], numDisparities=self._q[1], blockSize=5, P1=8 * 25,
                                         P2=32 * 25, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                                         speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        # the verification at full size (module docstring): block, disparities searched, the cut's disparity
        self._block = max(9, (self.W // 60) | 1)
        self._d_lo = max(1, int(math.floor(self.fB / VERIFY_FAR_MM)))
        self._d_hi = int(math.ceil(self.fB / (0.95 * self.z_min)))
        self._d_cut = self.fB / self.cut

    def twin(self) -> "NearDepth":
        """The same check with a matcher of its own, for another thread: OpenCV's matcher keeps buffers."""
        return NearDepth(np.diag([self.fB, self.fB, 1.0]), 1.0, (self.W, self.H), self.cut, self.z_min, self.far)

    @property
    def limits(self) -> tuple:
        """What a check's measurement depends on besides the pictures."""
        return self.W, self.H, self.fB, self.cut, self.z_min, self.far

    def _near(self, left_r: np.ndarray, right_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The matched (textured) pixels and those nearer than the cut, at a quarter of the size."""
        q, sgbm, div = self._q, self._sq, 4
        size = (max(1, self.W // div), max(1, self.H // div))
        L = cv2.resize(left_r, size, interpolation=cv2.INTER_AREA)
        R = cv2.resize(right_r, size, interpolation=cv2.INTER_AREA)
        pad = q[0] + q[1]
        Lp = cv2.copyMakeBorder(L, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        Rp = cv2.copyMakeBorder(R, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        d = sgbm.compute(Lp, Rp).astype(np.float32)[:, pad:] / 16.0
        u = np.arange(L.shape[1], dtype=np.float32)[None, :]
        ok = (d >= q[0]) & (u - d >= 2.0)  # only where the match lies inside the right picture
        ok &= texture_std(L) >= TEXTURE_STD  # and the picture has something to match (TEXTURE_STD)
        return ok, ok & (d > self.fB / float(div) / self.cut)  # nearer than the cut

    def check(self, left_r: np.ndarray, right_r: np.ndarray, was_on: bool = False) -> NearCheck:
        """The check of a rectified pair at the pipeline's size, and the switch given the previous frame's
        (``was_on``)."""
        t0 = time.perf_counter()
        ok, near = self._near(left_r, right_r)
        n = int(ok.sum())
        k = int(np.count_nonzero(near))
        agree = None
        if n and k / n >= HOLD_SHARE and k / float(near.size) >= HOLD_PICTURE:
            # could switch on (or hold) whatever the memory: verified at full size (module docstring). Under the
            # hold line the switch is off for any memory, and a verification can only lower the share
            agree, clear = self._agree(left_r, right_r, near)
            if agree < VERIFY_AGREE:  # a mixed view: only the share of blocks clearly nearer (module docstring)
                k = int(round(k * clear))
        share = k / n if n else 0.0
        picture = k / float(near.size)
        return NearCheck(share, picture, self.wanted(share, picture, was_on), 1e3 * (time.perf_counter() - t0), agree)

    def _agree(self, left_r: np.ndarray, right_r: np.ndarray, near: np.ndarray) -> tuple[float, float]:
        """The verification (module docstring): of up to ``VERIFY_BLOCKS`` blocks centred on near quarter-size pixels
        (evenly spaced in row order), the share whose best normalised correlation lies nearer than the cut, and the
        share whose best nearer one beats the best farther one by ``VERIFY_MARGIN``; both 0 with fewer than
        ``VERIFY_MIN_BLOCKS`` blocks that have texture."""
        vv, uu = np.nonzero(near)
        if len(uu) > VERIFY_BLOCKS:
            pick = np.linspace(0, len(uu) - 1, VERIFY_BLOCKS).round().astype(int)
            vv, uu = vv[pick], uu[pick]
        B, h = self._block, self._block // 2
        H, W = left_r.shape[:2]
        votes = []
        for u, v in zip((uu * 4 + 2).tolist(), (vv * 4 + 2).tolist()):
            if v - h < 0 or v + h >= H or u - h < 0 or u + h >= W:
                continue
            tpl = left_r[v - h:v + h + 1, u - h:u + h + 1].astype(np.float32)
            if tpl.std() < 1.0:
                continue
            x0, x1 = max(0, u - self._d_hi - h), min(W, u - self._d_lo + h + 1)
            if x1 - x0 < B + 1:
                continue
            s = cv2.matchTemplate(right_r[v - h:v + h + 1, x0:x1].astype(np.float32), tpl, cv2.TM_CCOEFF_NORMED)[0]
            d = u - (x0 + h + np.arange(len(s)))
            nearer = d > self._d_cut  # a block with no disparity on one side has the score -1 there
            votes.append(float(s[nearer].max() if nearer.any() else -1.0)
                         - float(s[~nearer].max() if not nearer.all() else -1.0))
        if len(votes) < VERIFY_MIN_BLOCKS:
            return 0.0, 0.0
        m = np.asarray(votes)
        return float(np.mean(m > 0.0)), float(np.mean(m > VERIFY_MARGIN))

    @staticmethod
    def wanted(share: float, picture: float, was_on: bool) -> bool:
        """The switch (module docstring): on at ``CHECK_SHARE`` / ``CHECK_PICTURE``; held at ``HOLD_SHARE`` /
        ``HOLD_PICTURE`` when the previous frame's was on."""
        if share >= CHECK_SHARE and picture >= CHECK_PICTURE:
            return True
        return bool(was_on) and share >= HOLD_SHARE and picture >= HOLD_PICTURE
