"""Dense stereo depth on the projected random-dot pattern (OpenCV StereoSGBM, or census SGM on the GPU).

Input: a rectified stereo pair (grayscale ``uint8``, frame C, see :mod:`ohs.vision.rectify`).
Output: a ``float32`` depth map in mm along the optical axis of the rectified left camera, with
``0`` marking invalid pixels.

Backends
--------
``DepthParams.backend`` chooses where the matching runs:

* ``"auto"`` (default): the GPU when :func:`ohs.compute.get_device` finds one (config
  ``compute.device``, environment ``OHS_COMPUTE``), else the CPU;
* ``"cpu"``: OpenCV's SGBM, described below;
* ``"gpu"``: the GPU, or the CPU with a logged warning when there is none.

The GPU backend (:mod:`ohs.vision.depth_gpu`) is a census semi-global matcher in OpenCL with the
same contract: same search range, validity rules, left strip, uniqueness, left-right check,
3x3 median, speckle filter, sub-pixel refinement and depth conversion. Its matching cost differs
(census instead of SGBM's block cost) and it aggregates 4 paths instead of 3; on simulated frames
it is more accurate than the CPU path (fewer outliers, no depth bias) and drops depth where no
dot falls. ``wls=True`` always runs on the CPU. :attr:`DepthEstimator.backend` and
:attr:`DepthEstimator.device` say what was chosen; if the GPU fails at run time, the estimator
logs a warning and continues on the CPU.

CPU pipeline
------------
1. Optional local contrast normalisation (LCN, ``normalize=True``): ``(I - mean) / sqrt(var + eps^2)``
   over a box window, re-quantised to ``uint8``. It is off by default because SGBM's own
   x-Sobel prefilter, clipped at ``pre_filter_cap``, already copes with dot-brightness falloff and
   with the bright laser lines. On sparse dots LCN tends to turn sensor noise into false texture.
2. Left padding (``pad_left=True``): SGBM marks the leftmost ``minDisparity + numDisparities``
   columns invalid. Padding both images on the left by ``numDisparities`` (replicated border)
   recovers that strip, 5-15% of the stereo overlap, for roughly 15% more SGBM time. Pixels
   whose match window would fall outside the right image (``u - d < block_size // 2``) are
   always invalidated, so the padding never produces depth where no correspondence exists.
3. StereoSGBM (``MODE_SGBM_3WAY`` by default: multi-threaded and about 4x faster than
   ``MODE_SGBM``/``HH4`` at the same accuracy on dot images). P1/P2 follow OpenCV's
   recommendation ``8*bs^2 / 32*bs^2``. Bad matches are rejected by the uniqueness ratio, the
   left-right consistency check (``disp12MaxDiff``) and speckle filtering.
4. Optional ``cv2.ximgproc`` WLS filtering (``wls=True``). It needs a second (right-view) SGBM
   pass. Pixels whose WLS confidence is below ``wls_min_confidence`` are invalidated, so the
   filter never fills holes with invented depth.
5. Optional sub-pixel refinement (``subpixel_refine=True``, default). SGBM's parabolic sub-pixel
   interpolation is strongly *pixel-locked*: disparities cluster at integers, with errors up to
   about 0.25 px that show up as depth terraces on slanted surfaces. One Gauss-Newton step of a dense,
   gain-invariant 1-D Lucas-Kanade is applied: both images are locally normalised (zero mean, unit
   variance), the right image is warped by the SGBM disparity, and the per-pixel update
   ``-sum(g*e)/sum(g^2)`` (symmetric gradient ``g``, residual ``e``) is accumulated over a Gaussian
   window. Each pixel's residual is taken at its *own* disparity, so the window averages
   corrections rather than disparities, and depth edges are not blurred. Updates larger than
   ``refine_max_step`` px, or in textureless windows, are discarded. On synthetic dot images this
   reduces the median disparity error by 30-60% and is robust to a 30% left/right gain mismatch.
6. ``z = f * B / d``. Depths outside ``[min_depth_mm, max_depth_mm]`` are set to 0.

Paths from above only
---------------------
OpenCV's SGBM sums its path costs in one pass down the image (all its modes but ``hh``/``hh4``): the
paths come from the left, the right and above, none from below. Where the matching cost has no texture
(between the projected dots) a pixel takes the disparity of the pixels above it, so on a surface whose
disparity changes down the image the result lags behind: too far where the disparity grows downwards (a
bench seen from above at an angle, the usual view), too near where it shrinks. On synthetic dots at
1280 x 800 a plane changing by 0.05 px a row read -0.06 px, by -0.05 px a row +0.07 px, a plane slanted
sideways 0.00 px. On the simulated scans the 3-way SGBM read 0.07-0.08 px too far over the whole image
after the sub-pixel step at 1280 x 800 (bracket, car panel, dark bracket; +0.10 to +0.14 mm of depth),
0.01 px at 640 x 400, and 0.10 px within 2 px of a hole. The sub-pixel step cannot mend it: it corrects
a pixel by its textured neighbours, which are right (``MAINTENANCE_PLAN.md`` F14). With
``flip_average`` (off in this class by default; the processing pipeline turns it on for the CPU matcher at
full resolution since 2026-11-20, :mod:`ohs.app.pipeline`, "The CPU path's defaults") SGBM also matches the pair turned upside down, where its paths come
from below and the lag has the other sign, and the two disparities are averaged (a pixel needs a
disparity in both). The bias left is 0.00-0.01 px over the image and -0.05 px within 2 px of a hole, for
twice the SGBM time. ``mode="hh4"`` (two passes) does as well at about three times the time.

Search range
------------
``d = f * B / z`` with ``f = K[0, 0]`` (pixels at the processed resolution) and ``B`` in mm, so
``max_depth_mm`` sets ``minDisparity`` and ``min_depth_mm`` sets the upper end. Both ends get
``disparity_margin`` px of slack so that the sub-pixel fit at the range limits stays valid.
``numDisparities`` is rounded up to a multiple of 16, and the rounding slack extends the far end
(see :func:`disparity_range`). At 1280x800 (f ~720, B ~60) the default 150..450 mm is 96..288 px
(``minDisparity=83, numDisparities=208``). At 640x400 it is 48..144 px (``35, 112``). Surfaces far
beyond the range (a wall at 1 m, say) can still yield a few percent of random false matches;
``uniqueness_ratio`` 12-15 reduces them at a small cost in coverage.

Pixel quantities (block size, speckle window) are in pixels *of the images passed in*: the defaults
suit the half-resolution live pipeline. Full resolution (sparser dots per pixel) gives cleaner
results with ``block_size=7`` and ``speckle_window_size`` around 200.

Assumptions: rectification with ``CALIB_ZERO_DISPARITY`` (equal principal points, as produced by
``StereoCalibration.build``), so disparity is ``u_left - u_right``. One estimator per thread,
because OpenCV matchers keep internal buffers (and the GPU matcher its command queue).

Depth one frame ahead
---------------------
:meth:`DepthEstimator.start` begins a pair's depth and returns at once; :meth:`DepthEstimator.collect` gives
what :meth:`~DepthEstimator.compute_with_sigma` (``sigma=True``) or :meth:`~DepthEstimator.compute` would
have, the same arrays. Meanwhile the caller does other work (the live pipeline tracks the frame before:
ENGINE_PLAN X4q-5, ``[live] depth_ahead``). On the CPU the depth is made in one worker thread
(``ohs-depth``; SGBM releases Python's lock); on the GPU the matcher's work is queued and nothing waits
until ``collect``. One job at a time: a new ``start``, any other call (``compute``, ``disparity``, ...),
:meth:`~DepthEstimator.drop` and :meth:`~DepthEstimator.close` first collect a pending job and drop it,
and ``collect`` of a job that is no longer pending raises, so a depth is never handed to another frame.
A GPU failure in a job switches to the CPU when it is collected (as ``compute`` would in its turn),
never at ``start``.
"""
from __future__ import annotations

import logging
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

__all__ = ["DepthParams", "DepthEstimator", "disparity_range", "BACKENDS", "SIGMA_UNREFINED_PX", "SIGMA_MODELS",
           "SigmaModel", "lk_window_n_eff"]

log = logging.getLogger(__name__)

BACKENDS = ("auto", "cpu", "gpu")
# Shared with ohs.vision.depth_gpu, which imports them from here (the one place they are defined).
GPU_MIN_SIZE = 32  # px: smaller images are matched on the CPU
LK_EPS2 = 16.0  # (4 DN)^2 noise floor of the sub-pixel step's local normalisation
LK_MIN_TEXTURE = 0.02  # minimum windowed mean of g^2 (normalised units)

_MODES = {
    "sgbm3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "sgbm": cv2.STEREO_SGBM_MODE_SGBM,
    "hh4": cv2.STEREO_SGBM_MODE_HH4,
    "hh": cv2.STEREO_SGBM_MODE_HH,
}


@dataclass
class DepthParams:
    """Parameters for :class:`DepthEstimator` (pixel quantities refer to the processed images)."""

    min_depth_mm: float = 150.0
    max_depth_mm: float = 450.0
    block_size: int = 5
    mode: str = "sgbm3way"  # "sgbm3way" | "sgbm" | "hh4" | "hh"
    p1: int | None = None  # None -> 8 * block_size**2
    p2: int | None = None  # None -> 32 * block_size**2
    uniqueness_ratio: int = 10
    disp12_max_diff: int = 1  # left-right consistency tolerance (px); <= 0 disables
    pre_filter_cap: int = 63
    speckle_window_size: int = 100  # px; 0 disables speckle filtering
    speckle_range: int = 2  # px (OpenCV multiplies by 16 internally)
    disparity_margin: int = 2  # extra search range (px) beyond the depth limits on both ends
    pad_left: bool = True
    # local contrast normalisation before matching
    normalize: bool = False
    normalize_radius: int = 7  # box half-width (px) of the local mean/variance window
    normalize_eps: float = 16.0  # DN; keeps sensor noise in dark areas from being amplified
    # sub-pixel refinement (gain-invariant 1-D Lucas-Kanade)
    subpixel_refine: bool = True
    refine_window_sigma: float = 2.3  # Gaussian accumulation window (px)
    refine_norm_radius: int = 3  # box radius (px) of the local mean/variance normalisation
    refine_max_step: float = 1.0  # px; larger updates are rejected
    # optional ximgproc WLS filter
    wls: bool = False
    wls_lambda: float = 8000.0
    wls_sigma_color: float = 1.5
    wls_min_confidence: float = 64.0  # 0..255, pixels below are invalidated
    # CPU only: match the pair upside down as well and average the two disparities, which takes out SGBM's
    # bias on surfaces slanted up and down the image (module docstring, "Paths from above only"). Twice the
    # SGBM time. The GPU matcher sums its paths both ways and ignores it. None: off here; the processing
    # pipeline turns it on for the CPU matcher at full resolution since 2026-11-20 (ohs.app.pipeline, "The CPU
    # path's defaults"; MAINTENANCE_PLAN F14, the owner's decision D7). False turns it off there too.
    flip_average: bool | None = None
    # where the matching runs: "auto" (the GPU if there is one), "cpu" or "gpu" (module docstring)
    backend: str = "auto"

    def __post_init__(self) -> None:
        if not (0 < self.min_depth_mm < self.max_depth_mm):
            raise ValueError("need 0 < min_depth_mm < max_depth_mm")
        if self.block_size < 1 or self.block_size % 2 == 0:
            raise ValueError("block_size must be a positive odd integer")
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")


def disparity_range(f_px: float, baseline_mm: float, min_depth_mm: float, max_depth_mm: float, margin: int = 2) -> tuple[int, int]:
    """``(minDisparity, numDisparities)`` covering depths ``[min_depth_mm, max_depth_mm]``.

    ``margin`` px of slack is added on both ends and ``numDisparities`` is rounded up to a multiple
    of 16. The rounding slack goes to the *far* end (lower ``minDisparity``), at no extra cost:
    surfaces slightly beyond ``max_depth_mm`` are then matched correctly and clipped by the depth
    range, instead of being forced onto a wrong in-range disparity.
    """
    fb = float(f_px) * float(baseline_mm)
    if fb <= 0:
        raise ValueError("focal length and baseline must be positive")
    d_lo = fb / float(max_depth_mm) if math.isfinite(max_depth_mm) else 0.0
    d_hi = fb / float(min_depth_mm)
    lo = max(0, int(math.floor(d_lo)) - int(margin))
    hi = int(math.ceil(d_hi)) + int(margin)
    num_d = max(16, int(math.ceil((hi - lo + 1) / 16.0)) * 16)
    min_d = max(0, hi - num_d + 1)
    return min_d, num_d


SIGMA_UNREFINED_PX = 0.1  # px: sigma_LK of disparities the sub-pixel step left alone (calibrated, SigmaModel)


@dataclass(frozen=True)
class SigmaModel:
    """Disparity standard deviation from what the matcher can see (module docstring, "Confidence"):

    ``sigma_d = sqrt(floor^2 + (lk_scale sigma_LK)^2) * (1 + hole_amp exp(-(h / hole_r)^2))
    * (1 + inc_amp exp(-(cos / inc_cos)^2)) * (1 + clip((near_mm - (z - z_min)) / near_mm, 0, 1))``

    ``h`` is the distance (px) to the nearest pixel without depth, ``cos`` the cosine of the
    incidence angle from the depth map's own gradients, ``z`` the depth.
    """

    floor_px: float
    lk_scale: float
    hole_amp: float
    hole_r_px: float
    inc_amp: float = 60.0
    inc_cos: float = 0.25
    near_mm: float = 50.0


# Calibrated on simulated frames with true depth (sphere, car panel, bracket; 1280x800 and 640x400):
# 2 sigma covers 96-97 % of pixels, and at least 93 % in every bin of sigma_LK, hole distance,
# incidence and depth (VALIDATION.md, "Depth confidence").
SIGMA_MODELS = {
    "gpu": SigmaModel(floor_px=0.14, lk_scale=2.8, hole_amp=120.0, hole_r_px=5.0),
    "cpu": SigmaModel(floor_px=0.15, lk_scale=2.6, hole_amp=60.0, hole_r_px=8.0),
}


def lk_window_n_eff(win_1d: np.ndarray) -> float:
    """Effective number of pixels ``1 / sum(w^2)`` of the 2-D window ``w1 w1^T`` (``w1`` normalised)."""
    w = np.asarray(win_1d, dtype=np.float64).ravel()
    w = w / w.sum()
    return float(1.0 / float(np.sum(w * w)) ** 2)


class _LKRefiner:
    """Dense gain-invariant 1-D Lucas-Kanade refinement of a disparity map (one Gauss-Newton step).

    All intermediate images live in buffers preallocated per image shape: at 1280x800, allocating
    fresh 4 MB arrays costs more than the arithmetic itself.
    """

    _BUFFERS = ("x", "xb", "mu", "sq", "ln", "rn", "mx", "rw", "g", "g2", "e", "e2", "E2", "num", "den", "t")
    _EPS2 = LK_EPS2
    _MIN_TEXTURE = LK_MIN_TEXTURE

    def __init__(self, params: DepthParams) -> None:
        self.p = params
        self._shape: tuple[int, int] | None = None
        self._buf: dict[str, np.ndarray] = {}
        self._uu = self._vv = np.empty((0, 0), np.float32)
        s = float(params.refine_window_sigma)
        self._win_k = cv2.getGaussianKernel(int(2 * math.ceil(2.5 * s) + 1), s).astype(np.float32)
        self._pre_k = cv2.getGaussianKernel(5, 1.0).astype(np.float32)
        self._box = 2 * int(params.refine_norm_radius) + 1
        self.n_eff = lk_window_n_eff(self._win_k)

    def _alloc(self, shape: tuple[int, int]) -> None:
        if self._shape == shape:
            return
        h, w = shape
        self._buf = {k: np.empty((h, w), np.float32) for k in self._BUFFERS}
        self._uu = np.tile(np.arange(w, dtype=np.float32), (h, 1))
        self._vv = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        self._shape = shape

    def _normalize(self, img: np.ndarray, out: np.ndarray) -> np.ndarray:
        """``(x - mean) / sqrt(var + eps^2)`` over a box window, after a sigma=1 pre-blur."""
        b, k = self._buf, (self._box, self._box)
        np.copyto(b["x"], img, casting="unsafe")
        cv2.sepFilter2D(b["x"], -1, self._pre_k, self._pre_k, dst=b["xb"])
        cv2.blur(b["xb"], k, dst=b["mu"])
        np.multiply(b["xb"], b["xb"], out=b["t"])
        cv2.blur(b["t"], k, dst=b["sq"])
        np.multiply(b["mu"], b["mu"], out=b["t"])
        np.subtract(b["sq"], b["t"], out=b["sq"])
        np.maximum(b["sq"], 0.0, out=b["sq"])
        b["sq"] += self._EPS2
        np.sqrt(b["sq"], out=b["sq"])
        np.subtract(b["xb"], b["mu"], out=out)
        np.divide(out, b["sq"], out=out)
        return out

    def refine(self, left: np.ndarray, right: np.ndarray, disp: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Return refined disparities (new float32 array); invalid pixels are passed through."""
        return self.refine_with_sigma(left, right, disp, valid, sigma=False)[0]

    def refine_with_sigma(self, left: np.ndarray, right: np.ndarray, disp: np.ndarray, valid: np.ndarray,
                          sigma: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Refined disparities and, with ``sigma``, the step's standard deviation ``sigma_LK`` (px).

        ``sigma_LK^2 = R / (n_eff * sum(w g^2))``: the windowed residual variance left after the
        step (``R = sum(w e^2) - sum(w g e)^2 / sum(w g^2)``) over the information, with ``n_eff``
        the window's effective number of pixels. Pixels the step leaves alone get
        :data:`SIGMA_UNREFINED_PX`; invalid ones NaN.
        """
        self._alloc(disp.shape)
        b = self._buf
        ln = self._normalize(left, b["ln"])
        rn = self._normalize(right, b["rn"])
        validf = b["t"]
        np.copyto(validf, valid, casting="unsafe")
        # warp the right image by the current disparity (invalid pixels -> d = 0, masked below)
        np.multiply(disp, validf, out=b["mx"])
        np.subtract(self._uu, b["mx"], out=b["mx"])
        cv2.remap(rn, b["mx"], self._vv, cv2.INTER_LINEAR, dst=b["rw"], borderMode=cv2.BORDER_REPLICATE)
        # symmetric gradient g = (dL/dx + dRw/dx) / 2, residual e = L - Rw
        cv2.Sobel(ln, cv2.CV_32F, 1, 0, dst=b["g"], ksize=1, scale=0.25)
        cv2.Sobel(b["rw"], cv2.CV_32F, 1, 0, dst=b["g2"], ksize=1, scale=0.25)
        np.add(b["g"], b["g2"], out=b["g"])
        np.multiply(b["g"], validf, out=b["g"])
        np.subtract(ln, b["rw"], out=b["e"])
        if sigma:  # windowed squared residual, over the same pixels as the step
            np.multiply(b["e"], b["e"], out=b["e2"])
            np.multiply(b["e2"], validf, out=b["e2"])
            cv2.sepFilter2D(b["e2"], -1, self._win_k, self._win_k, dst=b["E2"])
        np.multiply(b["g"], b["e"], out=b["e"])
        cv2.sepFilter2D(b["e"], -1, self._win_k, self._win_k, dst=b["num"])
        np.multiply(b["g"], b["g"], out=b["g"])
        cv2.sepFilter2D(b["g"], -1, self._win_k, self._win_k, dst=b["den"])
        # L(x) ~ Rw(x) - g*delta  =>  delta = -sum(g e)/sum(g^2);  d_new = d + delta
        np.maximum(b["den"], 1e-6, out=b["t"])
        np.divide(b["num"], b["t"], out=b["num"])
        ok = np.abs(b["num"]) < float(self.p.refine_max_step)
        ok &= b["den"] > self._MIN_TEXTURE
        ok &= valid
        out = disp.copy()
        np.subtract(disp, b["num"], out=out, where=ok)
        if not sigma:
            return out, None
        # R = E2 - delta^2 * den (b["num"] holds delta now, b["t"] max(den, eps))
        np.multiply(b["num"], b["num"], out=b["e2"])
        np.multiply(b["e2"], b["den"], out=b["e2"])
        np.subtract(b["E2"], b["e2"], out=b["e2"])
        np.maximum(b["e2"], 0.0, out=b["e2"])
        np.divide(b["e2"], b["t"], out=b["e2"])
        np.sqrt(b["e2"] / np.float32(self.n_eff), out=b["e2"])
        sig = np.where(ok, b["e2"], np.float32(SIGMA_UNREFINED_PX)).astype(np.float32)
        sig[~valid] = np.nan
        return out, sig


@dataclass(eq=False)
class DepthJob:
    """A depth begun by :meth:`DepthEstimator.start` (module docstring, "Depth one frame ahead")."""

    left: np.ndarray
    right: np.ndarray
    sigma: bool
    future: Future | None = None  # the CPU: the worker thread's
    card: tuple | None = None  # the GPU: what GpuStereoMatcher.start returned
    error: BaseException | None = None  # the GPU failed to queue it: the CPU takes over at collect


class DepthEstimator:
    """Rectified stereo pair -> depth map (mm, float32, 0 = invalid).

    Parameters
    ----------
    K:
        Rectified intrinsics at the processed resolution (``Rectifier.K``).
    baseline_mm:
        Rectified baseline in mm (``Rectifier.baseline``).
    params:
        :class:`DepthParams`; defaults suit 640x400 live processing.

    Attributes
    ----------
    backend:
        ``"gpu"`` or ``"cpu"``: where the matching runs (``DepthParams.backend``, module docstring).
    device:
        The GPU's name, or ``None`` on the CPU.
    backend_note:
        Plain-language reason for the choice (e.g. why it is the CPU).
    """

    def __init__(self, K: np.ndarray, baseline_mm: float, params: DepthParams | None = None) -> None:
        self.params = params if params is not None else DepthParams()
        p = self.params
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.f = float(self.K[0, 0])
        self.baseline = float(baseline_mm)
        if self.f <= 0 or self.baseline <= 0:
            raise ValueError("focal length and baseline must be positive")
        self.min_disparity, self.num_disparities = disparity_range(
            self.f, self.baseline, p.min_depth_mm, p.max_depth_mm, p.disparity_margin
        )
        bs = int(p.block_size)
        p1 = int(p.p1) if p.p1 is not None else 8 * bs * bs
        p2 = int(p.p2) if p.p2 is not None else 32 * bs * bs
        if p2 <= p1:
            raise ValueError("SGBM requires P2 > P1")
        self._sgbm_args = (p1, p2)
        self._sgbm = None
        self._right_matcher = None
        self._wls = None
        self._refiner: _LKRefiner | None = None
        self._cols: np.ndarray | None = None
        self.backend = "cpu"
        self.device: str | None = None
        self.backend_note = "DepthParams.backend = \"cpu\""
        self.gpu_failure: str | None = None  # why the GPU matcher failed mid-run (not for small images)
        self.gpu_failed_device: str | None = None  # ... and the device it ran on
        # True: when the GPU matcher fails, the CPU matcher that takes over averages with the flip (flip_average on;
        # set by the processing pipeline where the CPU path would have it on: ohs.app.pipeline, "The CPU path's
        # defaults")
        self.flip_on_fallback = False
        # False: a failure of the GPU matcher raises (RuntimeError) instead of going on on the CPU, and the estimator is
        # not used again (set by the processing pipeline for its near search, ohs.app.pipeline "Near depth": on the GPU
        # path a frame then keeps the ordinary depth rather than paying the processor's wide search)
        self.cpu_fallback = True
        # the matcher ("gpu" | "cpu") whose sigma model made the sigma compute_with_sigma last returned (SIGMA_MODELS)
        self.sigma_profile: str | None = None
        self._gpu = None
        self._job: DepthJob | None = None  # the job begun by start() and not collected yet
        self._pool: ThreadPoolExecutor | None = None  # the CPU's worker thread for start()
        self._local = threading.local()  # in_job: this thread runs a job (it must not wait for itself)
        if p.backend != "cpu":
            self._gpu, self.backend_note = self._start_gpu()
            if self._gpu is not None:
                self.backend, self.device = "gpu", self._gpu.device_name
            elif p.backend == "gpu":
                log.warning("depth: DepthParams.backend is \"gpu\" but %s; using the CPU", self.backend_note)
            else:
                log.debug("depth on the CPU: %s", self.backend_note)
        if self._gpu is None:
            self._init_cpu()
        log.debug(
            "DepthEstimator: f=%.2f px B=%.2f mm depth %.0f..%.0f mm -> minDisparity=%d numDisparities=%d (%s, mode %s, bs %d)",
            self.f, self.baseline, p.min_depth_mm, p.max_depth_mm, self.min_disparity, self.num_disparities,
            f"GPU {self.device}" if self._gpu is not None else "CPU", p.mode, bs,
        )

    def _start_gpu(self) -> tuple[object | None, str]:
        """The GPU matcher and why, or ``(None, reason)``. Never raises."""
        try:
            from ohs import compute
            from ohs.vision import depth_gpu
        except ImportError as e:  # pragma: no cover - part of the package
            return None, f"the GPU code could not be loaded ({e})"
        reason = depth_gpu.gpu_unsupported(self.params)
        if reason:
            return None, reason
        dev = compute.get_device()
        if dev is None:
            return None, compute.status()
        try:
            m = depth_gpu.GpuStereoMatcher(dev, self.K, self.baseline, self.params, self.min_disparity,
                                           self.num_disparities)
        except Exception as e:  # unsupported range or device limits: the CPU path still works
            return None, f"the GPU matcher cannot run here ({e})"
        return m, f"GPU: {m.device_name}"

    def _gpu_failed(self, exc: BaseException, quiet: bool = False) -> None:
        if not self.cpu_fallback and not quiet:
            raise RuntimeError(f"the GPU matcher failed on {self.device} ({exc})") from exc
        (log.debug if quiet else log.warning)("depth: the GPU matcher failed on %s (%s); continuing on the CPU",
                                              self.device, exc)
        device = self.device
        self._gpu = None
        self.backend, self.device = "cpu", None
        self.backend_note = f"the GPU matcher failed ({exc})"
        if not quiet:
            self.gpu_failure = str(exc)
            self.gpu_failed_device = None if device is None else str(device)
        if self.flip_on_fallback and not self.params.flip_average:
            self.params = replace(self.params, flip_average=True)
        self._init_cpu()

    def _drop_gpu_if_too_small(self, left_r: np.ndarray) -> None:
        """Images smaller than :data:`GPU_MIN_SIZE` are matched on the CPU: leave the GPU (quietly)."""
        if self._gpu is not None and left_r.ndim == 2 and min(left_r.shape) < GPU_MIN_SIZE:
            self._gpu_failed(ValueError(f"{left_r.shape[1]}x{left_r.shape[0]} images are too small for it"), quiet=True)

    def _init_cpu(self) -> None:
        if self._sgbm is not None:
            return
        p = self.params
        p1, p2 = self._sgbm_args
        bs = int(p.block_size)
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=self.min_disparity,
            numDisparities=self.num_disparities,
            blockSize=bs,
            P1=p1,
            P2=p2,
            disp12MaxDiff=int(p.disp12_max_diff),
            preFilterCap=int(p.pre_filter_cap),
            uniquenessRatio=int(p.uniqueness_ratio),
            speckleWindowSize=int(p.speckle_window_size),
            speckleRange=int(p.speckle_range),
            mode=_MODES[p.mode],
        )
        self._right_matcher = None
        self._wls = None
        if p.wls:
            ximgproc = getattr(cv2, "ximgproc", None)
            if ximgproc is None:
                raise RuntimeError("DepthParams.wls needs opencv-contrib (cv2.ximgproc)")
            self._right_matcher = ximgproc.createRightMatcher(self._sgbm)
            self._wls = ximgproc.createDisparityWLSFilter(self._sgbm)
            self._wls.setLambda(float(p.wls_lambda))
            self._wls.setSigmaColor(float(p.wls_sigma_color))
        self._refiner = _LKRefiner(p) if p.subpixel_refine else None

    # ------------------------------------------------------------------ helpers
    @property
    def max_disparity(self) -> int:
        """Largest disparity searched (px)."""
        return self.min_disparity + self.num_disparities - 1

    def _lcn(self, img: np.ndarray) -> np.ndarray:
        p = self.params
        k = (2 * int(p.normalize_radius) + 1,) * 2
        x = np.float32(img)
        mu = cv2.blur(x, k)
        sq = cv2.blur(cv2.multiply(x, x), k)
        var = cv2.max(cv2.subtract(sq, cv2.multiply(mu, mu)), 0.0)
        y = cv2.divide(cv2.subtract(x, mu), cv2.sqrt(cv2.add(var, float(p.normalize_eps) ** 2)))
        # 128 + 32 * y, saturated to uint8 (about +-4 normalised units of range)
        return cv2.addWeighted(y, 32.0, y, 0.0, 128.0, dtype=cv2.CV_8U)

    @staticmethod
    def _check_pair(left: np.ndarray, right: np.ndarray) -> None:
        if left.ndim != 2 or right.ndim != 2 or left.dtype != np.uint8 or right.dtype != np.uint8:
            raise ValueError("expected grayscale uint8 rectified images")
        if left.shape != right.shape:
            raise ValueError(f"left/right shapes differ: {left.shape} vs {right.shape}")

    def _match(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Raw SGBM (optionally WLS) disparity, int16 fixed point (x16), at the input size."""
        p = self.params
        pad = self.num_disparities if p.pad_left else 0
        if pad:
            lp = cv2.copyMakeBorder(left, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
            rp = cv2.copyMakeBorder(right, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        else:
            lp, rp = left, right
        disp = self._sgbm.compute(lp, rp)
        if self._wls is not None:
            disp_r = self._right_matcher.compute(rp, lp)
            disp = self._wls.filter(disp, lp, None, disp_r)
            conf = self._wls.getConfidenceMap()
            invalid = np.int16((self.min_disparity - 1) * 16)  # OpenCV's own "invalid" code
            disp = np.where(conf >= p.wls_min_confidence, disp, invalid).astype(np.int16)
        return disp[:, pad:] if pad else disp

    # ------------------------------------------------------------------ public API
    def disparity(self, left_r: np.ndarray, right_r: np.ndarray) -> np.ndarray:
        """Disparity map ``u_left - u_right`` in pixels (float32, NaN = invalid)."""
        return self.disparity_with_sigma(left_r, right_r, sigma=False)[0]

    def disparity_with_sigma(self, left_r: np.ndarray, right_r: np.ndarray,
                             sigma: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Disparity (px, NaN = invalid) and, with ``sigma``, the sub-pixel step's ``sigma_LK`` (px, NaN = invalid)."""
        self._settle()
        self._check_pair(left_r, right_r)
        p = self.params
        if p.normalize:
            ml, mr = self._lcn(left_r), self._lcn(right_r)
        else:
            ml, mr = left_r, right_r
        self._drop_gpu_if_too_small(left_r)
        if self._gpu is not None:
            try:
                if sigma:
                    return self._gpu.disparity_sigma(ml, mr, left_r, right_r)
                return self._gpu.disparity(ml, mr, left_r, right_r), None
            except Exception as e:  # out of device memory, lost device, driver error: keep going on the CPU
                self._gpu_failed(e)
        p = self.params  # read again: a switch to the CPU just now may have turned the flip on (flip_on_fallback)
        raw = self._match(ml, mr)
        valid = (raw >= self.min_disparity * 16) & (raw <= self.max_disparity * 16)
        if p.flip_average:  # the same pair upside down: SGBM's paths then come from below (module docstring)
            raw_up = self._match(np.ascontiguousarray(ml[::-1]), np.ascontiguousarray(mr[::-1]))[::-1]
            valid &= (raw_up >= self.min_disparity * 16) & (raw_up <= self.max_disparity * 16)
            disp = (raw.astype(np.float32) + raw_up.astype(np.float32)) * np.float32(1.0 / 32.0)
        else:
            disp = raw.astype(np.float32) * np.float32(1.0 / 16.0)
        # The match window must lie inside the right image: with left padding, SGBM can
        # otherwise propagate disparities into the left strip that has no correspondence.
        half = np.float32(self.params.block_size // 2)
        valid &= (self._columns(disp.shape[1]) - disp) >= half
        sig = None
        if self._refiner is not None and valid.any():
            disp, sig = self._refiner.refine_with_sigma(left_r, right_r, disp, valid, sigma=sigma)
        elif sigma:
            sig = np.where(valid, np.float32(SIGMA_UNREFINED_PX), np.float32(np.nan)).astype(np.float32)
        disp[~valid] = np.nan
        return disp, sig

    def _columns(self, width: int) -> np.ndarray:
        if self._cols is None or self._cols.shape[1] != width:
            self._cols = np.arange(width, dtype=np.float32)[None, :]
        return self._cols

    def depth_from_disparity(self, disp: np.ndarray) -> np.ndarray:
        """Convert a disparity map (px, NaN/<=0 invalid) to depth in mm (float32, 0 = invalid)."""
        p = self.params
        d = np.asarray(disp, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.float32(self.f * self.baseline) / d
        ok = np.isfinite(z) & (z >= p.min_depth_mm) & (z <= p.max_depth_mm)
        return np.where(ok, z, np.float32(0.0)).astype(np.float32)

    def compute(self, left_r: np.ndarray, right_r: np.ndarray) -> np.ndarray:
        """Depth map in mm (float32, same size as the inputs, 0 = invalid)."""
        self._settle()
        self._drop_gpu_if_too_small(left_r)
        if self._gpu is not None:
            self._check_pair(left_r, right_r)
            p = self.params
            ml, mr = (self._lcn(left_r), self._lcn(right_r)) if p.normalize else (left_r, right_r)
            try:
                depth = self._gpu.depth(ml, mr, left_r, right_r)
            except Exception as e:
                self._gpu_failed(e)
            else:
                if depth is not None:  # None: this GPU cannot divide exactly, convert on the CPU
                    return depth
        return self.depth_from_disparity(self.disparity(left_r, right_r))

    def compute_with_sigma(self, left_r: np.ndarray, right_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Depth (mm, float32, 0 = invalid; the same as :meth:`compute`) and its standard deviation
        ``sigma_z`` (mm, 0 where the depth is invalid), :class:`SigmaModel` of this backend. Which backend's
        model that was is :attr:`sigma_profile` until the next call (a fallback mid-call: the CPU's)."""
        self._settle()
        self._drop_gpu_if_too_small(left_r)
        if self._gpu is not None:
            self._check_pair(left_r, right_r)
            p = self.params
            ml, mr = (self._lcn(left_r), self._lcn(right_r)) if p.normalize else (left_r, right_r)
            try:
                out = self._gpu.depth_sigma(ml, mr, left_r, right_r)
            except Exception as e:
                self._gpu_failed(e)
            else:
                return self._from_card(*out)
        disp, sig = self.disparity_with_sigma(left_r, right_r, sigma=True)
        depth = self.depth_from_disparity(disp)
        self.sigma_profile = "gpu" if self.backend == "gpu" else "cpu"  # sigma_z's model
        return depth, self.sigma_z(depth, sig)

    def _from_card(self, disp: np.ndarray | None, depth: np.ndarray, sigz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`compute_with_sigma`'s result from what ``GpuStereoMatcher.depth_sigma`` gave."""
        if disp is not None:  # no exact division (the matcher sent the disparity): as compute(), convert on the CPU
            depth = self.depth_from_disparity(disp)
            sigz = np.where(depth > 0, sigz, np.float32(0.0)).astype(np.float32)
        self.sigma_profile = "gpu"
        return depth, sigz

    # ------------------------------------------------------------------ one frame ahead (module docstring)
    @property
    def pending(self) -> DepthJob | None:
        """The job :meth:`start` began and nobody collected or dropped yet."""
        return self._job

    def start(self, left_r: np.ndarray, right_r: np.ndarray, sigma: bool = True) -> DepthJob:
        """Begin the depth of a rectified pair and return at once; :meth:`collect` gives it: what
        :meth:`compute_with_sigma` gives (``sigma``), or ``(compute(...), None)``. A job still pending is
        dropped first. Raises as those methods do for pairs they refuse (shapes)."""
        self._settle()
        self._check_pair(left_r, right_r)
        job = DepthJob(left_r, right_r, bool(sigma))
        g = self._gpu
        small = left_r.ndim == 2 and min(left_r.shape) < GPU_MIN_SIZE
        if g is None:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ohs-depth")
            job.future = self._pool.submit(self._in_job, job)
        elif not small and (job.sigma or g.exact_division):
            p = self.params
            ml, mr = (self._lcn(left_r), self._lcn(right_r)) if p.normalize else (left_r, right_r)
            try:
                job.card = g.start("depth_sigma" if job.sigma else "depth", ml, mr, left_r, right_r)
            except Exception as e:  # the switch to the CPU waits for collect: the frame's own turn
                job.error = e
        # else (the GPU's rare cases: images too small for it, no exact division without sigma): made at collect
        self._job = job
        return job

    def collect(self, job: DepthJob) -> tuple[np.ndarray, np.ndarray | None]:
        """The depth (and sigma, else None) of the pair :meth:`start` began, waited for. Raises ``ValueError``
        if the job is no longer pending (dropped by another call, or collected already)."""
        if job is not self._job or job is None:
            raise ValueError("this depth job is no longer pending: it was dropped or collected already")
        self._job = None
        return self._finish(job)

    def drop(self) -> None:
        """Collect a pending job and throw its depth away (nothing it made is used: not even the GPU's buffer,
        :meth:`device_depth`)."""
        job, self._job = self._job, None
        if job is None:
            return
        try:
            self._finish(job)
        except Exception as e:  # noqa: BLE001 - an unwanted depth that failed: its failure is nobody's
            log.debug("a depth begun ahead and no longer wanted failed: %s", e)
        if self._gpu is not None:
            self._gpu._depth_fresh = False

    def close(self) -> None:
        """Drop a pending job and end the CPU's worker thread (the estimator still works synchronously)."""
        self.drop()
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True)

    def warm_up(self, w: int, h: int, buffers: bool = True) -> None:
        """Make ready what the first pair of ``w`` x ``h`` needs on the graphics card (``buffers`` False: its program
        only, no memory). Nothing to do on the processor. A failure is left to that first pair, which meets it again
        and goes on on the processor."""
        if self._gpu is None:
            return
        try:
            self._gpu.warm_up(w, h, buffers)
        except Exception as e:  # noqa: BLE001
            log.debug("the matcher could not be made ready ahead (%s)", e)

    def _settle(self) -> None:
        """Before any other use: a pending job is dropped (not from the worker thread running it)."""
        if self._job is not None and not getattr(self._local, "in_job", False):
            self.drop()

    def _in_job(self, job: DepthJob) -> tuple[np.ndarray, np.ndarray | None]:
        """The CPU's worker thread: the job, as the synchronous call makes it."""
        self._local.in_job = True
        try:
            return self._now(job)
        finally:
            self._local.in_job = False

    def _now(self, job: DepthJob) -> tuple[np.ndarray, np.ndarray | None]:
        if job.sigma:
            return self.compute_with_sigma(job.left, job.right)
        return self.compute(job.left, job.right), None

    def _finish(self, job: DepthJob) -> tuple[np.ndarray, np.ndarray | None]:
        if job.future is not None:
            return job.future.result()
        if job.card is not None:
            try:
                out = self._gpu.finish(job.card)
            except Exception as e:  # as compute_with_sigma: keep going on the CPU
                self._gpu_failed(e)
            else:
                return self._from_card(*out) if job.sigma else (out, None)
        elif job.error is not None:
            self._gpu_failed(job.error)
        return self._now(job)

    def forget_device_depth(self) -> None:
        """The depth map the caller uses now did not come from this estimator's last call (a depth kept by an earlier
        pass, ohs.app.pipeline "Depth kept between passes"): :meth:`device_depth` gives None until the next call."""
        if self._gpu is not None:
            self._gpu._depth_fresh = False

    def device_depth(self) -> tuple | None:
        """``(device, buffer)``: where on the GPU the depth map lies that :meth:`compute` or
        :meth:`compute_with_sigma` last returned (``float32``, the same values, unchanged until the
        next call), so that a later GPU stage need not upload it again. ``None`` when that map
        was not made there as it is."""
        g = self._gpu
        buf = g.device_depth() if g is not None else None
        return None if buf is None else (g.dev, buf)

    def sigma_z(self, depth: np.ndarray, sigma_lk: np.ndarray | None) -> np.ndarray:
        """Depth standard deviation (mm, float32, 0 where ``depth`` is 0): ``sigma_z = z^2 sigma_d / (f B)``
        with ``sigma_d`` from :class:`SigmaModel` (:data:`SIGMA_MODELS` of this backend; the GPU
        computes the same on the device, :meth:`compute_with_sigma`)."""
        m = SIGMA_MODELS["gpu" if self.backend == "gpu" else "cpu"]
        z = np.ascontiguousarray(depth, dtype=np.float32)
        hgt, wid = z.shape
        g = self._sigma_grids(wid, hgt)
        valid8 = (z > 0).astype(np.uint8)
        lk = (np.full(z.shape, SIGMA_UNREFINED_PX, np.float32) if sigma_lk is None
              else np.nan_to_num(np.asarray(sigma_lk, dtype=np.float32), nan=SIGMA_UNREFINED_PX))
        sd = cv2.magnitude(lk * np.float32(m.lk_scale), np.full(z.shape, m.floor_px, np.float32))
        # holes: 1 + amp exp(-(h / r)^2)
        h = cv2.distanceTransform(valid8, cv2.DIST_L2, 3)
        t = cv2.multiply(h, h, scale=-1.0 / (m.hole_r_px * m.hole_r_px))
        cv2.exp(t, t)
        cv2.scaleAdd(t, float(m.hole_amp), g["one"], t)
        cv2.multiply(sd, t, sd)
        # incidence: cos = z / (|(-fx z_u, -fy z_v, (u-cx) z_u + (v-cy) z_v + z)| |r|), 1 next to a hole
        K = self.K
        zu = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=1, scale=0.5, borderType=cv2.BORDER_REPLICATE)
        zv = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=1, scale=0.5, borderType=cv2.BORDER_REPLICATE)
        n3 = cv2.add(cv2.add(cv2.multiply(g["du"], zu), cv2.multiply(g["dv"], zv)), z)
        nn = cv2.magnitude(cv2.magnitude(zu * np.float32(K[0, 0]), zv * np.float32(K[1, 1])), n3)
        cos = cv2.divide(z, cv2.max(cv2.multiply(nn, g["rr"]), 1e-6))
        full = cv2.erode(valid8, g["cross"], borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cos[full == 0] = 1.0
        cv2.min(cos, 1.0, cos)
        t = cv2.multiply(cos, cos, scale=-1.0 / (m.inc_cos * m.inc_cos))
        cv2.exp(t, t)
        cv2.scaleAdd(t, float(m.inc_amp), g["one"], t)
        cv2.multiply(sd, t, sd)
        # the near end of the depth range: up to x2
        near = np.clip((np.float32(m.near_mm + self.params.min_depth_mm) - z) * np.float32(1.0 / m.near_mm), 0, 1)
        cv2.multiply(sd, cv2.add(near, g["one"]), sd)
        out = cv2.multiply(cv2.multiply(z, z), sd, scale=1.0 / (self.f * self.baseline))
        out[valid8 == 0] = 0.0
        return out

    def _sigma_grids(self, w: int, h: int) -> dict[str, np.ndarray]:
        """Per-size constants of :meth:`sigma_z`: pixel offsets from the principal point, |ray|, ones."""
        if getattr(self, "_sg_size", None) != (w, h):
            K = self.K
            du = np.tile(np.arange(w, dtype=np.float32) - np.float32(K[0, 2]), (h, 1))
            dv = np.tile((np.arange(h, dtype=np.float32) - np.float32(K[1, 2]))[:, None], (1, w))
            rr = np.sqrt(np.square(du / np.float32(K[0, 0])) + np.square(dv / np.float32(K[1, 1])) + 1.0).astype(np.float32)
            self._sg = {"du": du, "dv": dv, "rr": rr, "one": np.ones((h, w), np.float32),
                        "cross": cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))}
            self._sg_size = (w, h)
        return self._sg
