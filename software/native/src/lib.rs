//! Compiled parts of the OpenHandScan engine.
//!
//! Every function here gives the same numbers as the Python function it stands in for, bit for bit: the same
//! operations in the same order and the same number types (`tests/test_native.py` holds them against each other).
//! What it adds is that the work runs without Python's lock, so the engine's threads no longer wait for each other.
//!
//! The Python side (`ohs/vision/laser.py`) checks the array types before it calls in; anything else stays in Python.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod cross;
mod laser;
mod points;
mod selfcal;
mod track;

type Centres<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `ohs.vision.laser._row_candidates` on the columns `b .. w - b` of `resp`; the columns returned count from 0 of
/// `resp` (the Python function's, plus `b`).
#[pyfunction]
fn row_candidates<'py>(
    py: Python<'py>,
    resp: PyReadonlyArray2<'py, f32>,
    b: usize,
    thr: f32,
    n: usize,
    radius: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let (h, w) = (resp.shape()[0], resp.shape()[1]);
    if 2 * b >= w {
        return Err(PyValueError::new_err("the border is wider than the picture"));
    }
    let data = resp.as_slice().map_err(|_| PyValueError::new_err("resp is not contiguous"))?;
    let (t, j) = py.allow_threads(|| laser::row_candidates(data, h, w, b, thr, n, radius));
    Ok((t.into_pyarray(py), j.into_pyarray(py)))
}

/// The sub-pixel centres of `ohs.vision.laser._extract_axis`: `_half_level_centres` at `(t, j)`, once more where the
/// first estimate moves the window, then the selection by contrast and distance. Returns `(t, c, contrast, width)`.
#[pyfunction]
#[pyo3(signature = (img, t, j, window, b, min_contrast))]
fn centres<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
    t: PyReadonlyArray1<'py, i64>,
    j: PyReadonlyArray1<'py, i64>,
    window: usize,
    b: usize,
    min_contrast: f64,
) -> PyResult<Centres<'py>> {
    let (h, w) = (img.shape()[0], img.shape()[1]);
    let data = img.as_slice().map_err(|_| PyValueError::new_err("img is not contiguous"))?;
    let t = t.as_slice().map_err(|_| PyValueError::new_err("t is not contiguous"))?;
    let j = j.as_slice().map_err(|_| PyValueError::new_err("j is not contiguous"))?;
    if t.len() != j.len() {
        return Err(PyValueError::new_err("t and j differ in length"));
    }
    if window < 1 || b < window + 1 || w < 2 * b + 1 {
        return Err(PyValueError::new_err("the window does not fit in the picture"));
    }
    for (&ti, &ji) in t.iter().zip(j) {
        if ti < 0 || ti as usize >= h || ji < b as i64 || ji as usize > w - b - 1 {
            return Err(PyValueError::new_err("a candidate lies outside the picture"));
        }
    }
    let (to, c, con, wid) = py.allow_threads(|| laser::centres(data, w, t, j, window, b, min_contrast));
    Ok((to.into_pyarray(py), c.into_pyarray(py), con.into_pyarray(py), wid.into_pyarray(py)))
}

/// `ohs.vision.laser._link_tracks`.
#[pyfunction]
fn link_tracks<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, i64>,
    c: PyReadonlyArray1<'py, f64>,
    sep: f64,
    gap: i64,
    step: f64,
    hist: usize,
    rad: i64,
    min_segment: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let t = t.as_slice().map_err(|_| PyValueError::new_err("t is not contiguous"))?;
    let c = c.as_slice().map_err(|_| PyValueError::new_err("c is not contiguous"))?;
    if t.len() != c.len() || hist == 0 || t.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err("t and c differ in length, or t is not sorted"));
    }
    Ok(py.allow_threads(|| laser::link_tracks(t, c, sep, gap, step, hist, rad, min_segment)).into_pyarray(py))
}

/// `np.convolve(x, k, "same")` for a float64 `x` and an odd, shorter `k`, as this module sums it (in order, one
/// multiply and one add per tap). NumPy leaves the order of that sum to its BLAS library: `ohs.vision.laser` compares
/// the two once on this machine before it lets `axis_tail` stand in for the Python code.
#[pyfunction]
fn convolve_same<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f64>, k: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_slice().map_err(|_| PyValueError::new_err("x is not contiguous"))?;
    let k = k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?;
    if k.len() % 2 == 0 || k.len() > x.len() {
        return Err(PyValueError::new_err("the kernel must be odd and not longer than x"));
    }
    let mut out = vec![0.0; x.len()];
    py.allow_threads(|| laser::convolve_same(x, k, &mut out));
    Ok(out.into_pyarray(py))
}

/// The adaptive floor of `ohs.vision.laser._extract_axis` (median and MAD of a sample of the response between the
/// borders): `max(min_response, median + noise_k * noise)`.
#[pyfunction]
fn noise_threshold(py: Python<'_>, resp: PyReadonlyArray2<'_, f32>, b: usize, min_response: f64, noise_k: f64) -> PyResult<f64> {
    let (h, w) = (resp.shape()[0], resp.shape()[1]);
    if 2 * b >= w || h == 0 {
        return Err(PyValueError::new_err("the border is wider than the picture"));
    }
    let data = resp.as_slice().map_err(|_| PyValueError::new_err("resp is not contiguous"))?;
    py.allow_threads(|| laser::noise_threshold(data, h, w, b, min_response, noise_k))
        .ok_or_else(|| PyValueError::new_err("no samples"))
}

fn points(a: &[f64]) -> Vec<(f64, f64)> {
    a.chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

/// What `ohs.vision.laser.extract_laser_lines` does between the lines of the two families and `_revalidate`: the
/// points found by both families and the points of one near a line of the other. Returns `(keep_v, keep_h)`, or None
/// where a query depends on the order of scipy's `cKDTree` (two points equally near, or one on the edge of the
/// radius): Python then does the step itself.
#[pyfunction]
#[pyo3(signature = (vert, slv, segv, horz, slh, segh, multi, cross_radius, sin_cross, tol))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cross_stage<'py>(
    py: Python<'py>,
    vert: PyReadonlyArray2<'py, f64>,
    slv: PyReadonlyArray1<'py, f64>,
    segv: PyReadonlyArray1<'py, i64>,
    horz: PyReadonlyArray2<'py, f64>,
    slh: PyReadonlyArray1<'py, f64>,
    segh: PyReadonlyArray1<'py, i64>,
    multi: bool,
    cross_radius: f64,
    sin_cross: f64,
    tol: f64,
) -> PyResult<Option<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)>> {
    let bad = |what: &str| PyValueError::new_err(format!("{what} is not contiguous"));
    let (nv, nh) = (vert.shape()[0], horz.shape()[0]);
    if vert.shape()[1] != 2 || horz.shape()[1] != 2 {
        return Err(PyValueError::new_err("the points must be (N, 2)"));
    }
    let vs = vert.as_slice().map_err(|_| bad("vert"))?;
    let hs = horz.as_slice().map_err(|_| bad("horz"))?;
    let slv = slv.as_slice().map_err(|_| bad("slv"))?;
    let slh = slh.as_slice().map_err(|_| bad("slh"))?;
    let segv = segv.as_slice().map_err(|_| bad("segv"))?;
    let segh = segh.as_slice().map_err(|_| bad("segh"))?;
    if slv.len() != nv || segv.len() != nv || slh.len() != nh || segh.len() != nh {
        return Err(PyValueError::new_err("the arrays differ in length"));
    }
    if !(cross_radius.is_finite() && tol.is_finite() && tol > 0.0) {
        return Err(PyValueError::new_err("the radii must be finite numbers"));
    }
    let (vp, hp) = (points(vs), points(hs));
    let out = py.allow_threads(|| cross::cross_stage(&vp, slv, segv, &hp, slh, segh, multi, cross_radius, sin_cross, tol));
    Ok(out.ok().map(|(kv, kh)| (kv.into_pyarray(py), kh.into_pyarray(py))))
}

type Tail<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `ohs.vision.laser._extract_axis` from the centres on (the linking of tracks or the removal of dots, then the
/// checks of the segments, the fit along each line and the trimming of its ends). `fl` holds `family_sep`,
/// `max_step`, `max_gap`, `min_segment`, `width_tol`, `rel_contrast`, `outlier_px`, `max_slope`; `g`, `neg_dg`,
/// `ddg` are the fit's kernels as Python computes them. Returns `(t, c, strength, segment, slope)` or None where
/// Python returns the empty result.
#[pyfunction]
#[pyo3(signature = (t, c, con, wid, multi, fl, nms_radius, smooth_half, smooth, end_trim, g, neg_dg, ddg))]
#[allow(clippy::too_many_arguments)]
fn axis_tail<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, i64>,
    c: PyReadonlyArray1<'py, f64>,
    con: PyReadonlyArray1<'py, f64>,
    wid: PyReadonlyArray1<'py, f64>,
    multi: bool,
    fl: PyReadonlyArray1<'py, f64>,
    nms_radius: i64,
    smooth_half: i64,
    smooth: bool,
    end_trim: i64,
    g: PyReadonlyArray1<'py, f64>,
    neg_dg: PyReadonlyArray1<'py, f64>,
    ddg: PyReadonlyArray1<'py, f64>,
) -> PyResult<Option<Tail<'py>>> {
    let bad = |what: &str| PyValueError::new_err(format!("{what} is not contiguous"));
    let t = t.as_slice().map_err(|_| bad("t"))?;
    let c = c.as_slice().map_err(|_| bad("c"))?;
    let con = con.as_slice().map_err(|_| bad("con"))?;
    let wid = wid.as_slice().map_err(|_| bad("wid"))?;
    let fl = fl.as_slice().map_err(|_| bad("fl"))?;
    let (g, neg_dg, ddg) = (
        g.as_slice().map_err(|_| bad("g"))?,
        neg_dg.as_slice().map_err(|_| bad("neg_dg"))?,
        ddg.as_slice().map_err(|_| bad("ddg"))?,
    );
    if t.len() != c.len() || t.len() != con.len() || t.len() != wid.len() || fl.len() != 8 {
        return Err(PyValueError::new_err("the arrays differ in length"));
    }
    let half = if smooth_half > 0 { smooth_half } else { 3 };
    if g.len() != (2 * half + 1) as usize || neg_dg.len() != g.len() || ddg.len() != g.len() {
        return Err(PyValueError::new_err("the kernels do not fit the half window"));
    }
    if t.windows(2).any(|w| w[1] < w[0]) || end_trim < -1 || nms_radius < 0 {
        return Err(PyValueError::new_err("t is not sorted"));
    }
    let p = laser::Tail {
        family_sep: fl[0],
        nms_radius,
        refine: laser::Refine {
            multi,
            max_step: fl[1],
            max_gap: fl[2],
            min_segment: fl[3],
            width_tol: fl[4],
            rel_contrast: fl[5],
            smooth_half,
            smooth,
            outlier_px: fl[6],
            max_slope: fl[7],
            end_trim,
        },
    };
    let out = py.allow_threads(|| laser::axis_tail(t.to_vec(), c.to_vec(), con.to_vec(), wid.to_vec(), &p, g, neg_dg, ddg));
    Ok(out.map(|a| {
        let tf: Vec<f64> = a.t.iter().map(|&v| v as f64).collect();
        (tf.into_pyarray(py), a.c.into_pyarray(py), a.con.into_pyarray(py), a.seg.into_pyarray(py), a.slope.into_pyarray(py))
    }))
}

// ---------------------------------------------------------------------------------------------------------------
// The tracker's processor side (`track.rs`; `tests/test_native_track.py`).

fn flat1<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'a, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} is not contiguous")))
}

fn flat2<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'a, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} is not contiguous")))
}

fn mat<'py>(py: Python<'py>, v: Vec<f64>, cols: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = v.len() / cols;
    v.into_pyarray(py).reshape([rows, cols])
}

/// `ohs.app.pipeline.with_raw_depth` on contiguous float32 maps of one shape. None: no pixel changes.
#[pyfunction]
fn with_raw_depth<'py>(
    py: Python<'py>,
    filtered: PyReadonlyArray2<'py, f32>,
    raw: PyReadonlyArray2<'py, f32>,
) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
    if filtered.shape() != raw.shape() {
        return Err(PyValueError::new_err("the maps differ in shape"));
    }
    let (h, w) = (filtered.shape()[0], filtered.shape()[1]);
    let (f, r) = (flat2(&filtered, "filtered")?, flat2(&raw, "raw")?);
    let out = py.allow_threads(|| track::with_raw_depth(f, r));
    out.map(|v| v.into_pyarray(py).reshape([h, w])).transpose()
}

/// `MarkerlessTracker._clean_depth`'s masking of a float32 map; `lo` and `hi` as float32. None: no pixel changes.
#[pyfunction]
fn clean_depth<'py>(
    py: Python<'py>,
    depth: PyReadonlyArray2<'py, f32>,
    lo: f32,
    hi: f32,
) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
    let (h, w) = (depth.shape()[0], depth.shape()[1]);
    let d = flat2(&depth, "depth")?;
    let out = py.allow_threads(|| track::clean_depth(d, lo, hi));
    out.map(|v| v.into_pyarray(py).reshape([h, w])).transpose()
}

/// One level of `MarkerlessTracker._source_points`: `(P, N)`, both `n x 3`.
#[pyfunction]
fn source_level<'py>(
    py: Python<'py>,
    depth: PyReadonlyArray2<'py, f32>,
    o: usize,
    s: usize,
    rays: PyReadonlyArray3<'py, f64>,
    fx: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (h, w) = (depth.shape()[0], depth.shape()[1]);
    let (gh, gw) = (rays.shape()[0], rays.shape()[1]);
    if s < 1 || rays.shape()[2] != 3 || o >= h.max(1) || o >= w.max(1) || gh != (h - o).div_ceil(s) || gw != (w - o).div_ceil(s) {
        return Err(PyValueError::new_err("the rays do not fit the depth map and the level"));
    }
    let d = flat2(&depth, "depth")?;
    let r = rays.as_slice().map_err(|_| PyValueError::new_err("rays is not contiguous"))?;
    let (p, n) = py.allow_threads(|| track::source_level(d, w, o, s, r, gh, gw, fx));
    Ok((mat(py, p, 3)?, mat(py, n, 3)?))
}

type Gate<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<bool>>,
);

/// The first half of `_icp`'s `associate` (before `N[sel] @ R.T`); with the GPU model's `maps` and `rays`, or
/// with whole maps (`maps` None: `rays` is then the vertices and `dense_n` the normals). Returns
/// `(sel, Q[sel], V, N, near)`.
#[pyfunction]
#[pyo3(signature = (q, k, w, h, tvalid, rays, dmax, maps=None, dense_n=None))]
#[allow(clippy::too_many_arguments)]
fn associate<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    w: usize,
    h: usize,
    tvalid: PyReadonlyArray1<'py, bool>,
    rays: PyReadonlyArray2<'py, f64>,
    dmax: f64,
    maps: Option<PyReadonlyArray2<'py, f32>>,
    dense_n: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Gate<'py>> {
    let qs = flat2(&q, "q")?;
    if q.shape()[1] != 3 || rays.shape() != [h * w, 3] || tvalid.len() != h * w {
        return Err(PyValueError::new_err("the arrays do not fit the picture"));
    }
    let kk = flat1(&k, "k")?;
    if kk.len() != 5 {
        return Err(PyValueError::new_err("k is [K00, K01, K02, K11, K12]"));
    }
    let tv = flat1(&tvalid, "tvalid")?;
    let rs = flat2(&rays, "rays")?;
    let ms = match &maps {
        Some(m) => {
            if m.shape() != [h * w, 4] {
                return Err(PyValueError::new_err("maps do not fit the picture"));
            }
            Some(flat2(m, "maps")?)
        }
        None => None,
    };
    let dn = match &dense_n {
        Some(m) => {
            if m.shape() != [h * w, 3] {
                return Err(PyValueError::new_err("dense_n does not fit the picture"));
            }
            Some(flat2(m, "dense_n")?)
        }
        None => None,
    };
    let model = match (ms, dn) {
        (Some(maps), None) => track::Model::Maps { maps, rays: rs },
        (None, Some(n)) => track::Model::Dense { v: rs, n },
        _ => return Err(PyValueError::new_err("give maps or dense_n")),
    };
    let kf = [kk[0], kk[1], kk[2], kk[3], kk[4]];
    let f = py.allow_threads(|| track::associate(qs, kf, w, h, tv, &model, dmax));
    Ok((f.sel.into_pyarray(py), mat(py, f.q, 3)?, mat(py, f.vt, 3)?, mat(py, f.nt, 3)?, f.near.into_pyarray(py)))
}

/// The second half of `associate`: `nr = N[sel] @ R.T`; returns `(Q, V, N)` of the points that are near and agree in
/// normal (`dot > cos`).
#[pyfunction]
fn normal_gate<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    vt: PyReadonlyArray2<'py, f64>,
    nt: PyReadonlyArray2<'py, f64>,
    near: PyReadonlyArray1<'py, bool>,
    nr: PyReadonlyArray2<'py, f64>,
    cos: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let m = near.len();
    for a in [&q, &vt, &nt, &nr] {
        if a.shape() != [m, 3] {
            return Err(PyValueError::new_err("the arrays differ in length"));
        }
    }
    let found = track::Found {
        sel: Vec::new(),
        q: flat2(&q, "q")?.to_vec(),
        vt: flat2(&vt, "vt")?.to_vec(),
        nt: flat2(&nt, "nt")?.to_vec(),
        near: flat1(&near, "near")?.to_vec(),
    };
    let nrs = flat2(&nr, "nr")?;
    let (a, b, c) = py.allow_threads(|| track::normal_gate(&found, nrs, cos));
    Ok((mat(py, a, 3)?, mat(py, b, 3)?, mat(py, c, 3)?))
}

/// The rows of one Gauss-Newton step: `(r, J, Jw)` from `Q`, the model vertices `V` and normals `N` of the inliers.
#[pyfunction]
fn icp_rows<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    vt: PyReadonlyArray2<'py, f64>,
    nt: PyReadonlyArray2<'py, f64>,
    huber: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let m = q.shape()[0];
    for a in [&q, &vt, &nt] {
        if a.shape() != [m, 3] {
            return Err(PyValueError::new_err("the arrays differ in shape"));
        }
    }
    let (qs, vs, ns) = (flat2(&q, "q")?, flat2(&vt, "vt")?, flat2(&nt, "nt")?);
    let (r, j, jw) = py.allow_threads(|| track::icp_rows(qs, vs, ns, huber));
    Ok((r.into_pyarray(py), mat(py, j, 6)?, mat(py, jw, 6)?))
}

fn register_track(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(with_raw_depth, m)?)?;
    m.add_function(wrap_pyfunction!(clean_depth, m)?)?;
    m.add_function(wrap_pyfunction!(source_level, m)?)?;
    m.add_function(wrap_pyfunction!(associate, m)?)?;
    m.add_function(wrap_pyfunction!(normal_gate, m)?)?;
    m.add_function(wrap_pyfunction!(icp_rows, m)?)?;
    Ok(())
}

#[pymodule]
fn ohs_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(row_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(centres, m)?)?;
    m.add_function(wrap_pyfunction!(axis_tail, m)?)?;
    m.add_function(wrap_pyfunction!(convolve_same, m)?)?;
    m.add_function(wrap_pyfunction!(cross_stage, m)?)?;
    m.add_function(wrap_pyfunction!(noise_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(link_tracks, m)?)?;
    register_points(m)?;
    register_track(m)?;
    selfcal::register(m)?;
    Ok(())
}

// ---- laser points (`points.rs`; `ohs/vision/laser.py`: stereo_residual, triangulate_right, depth_check) ----


fn k5(k: &[f64]) -> PyResult<[f64; 5]> {
    <[f64; 5]>::try_from(k).map_err(|_| PyValueError::new_err("k wants f, skew, cx, fy, cy"))
}

fn flat<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>, cols: usize, what: &str) -> PyResult<&'a [T]> {
    if a.shape()[1] != cols {
        return Err(PyValueError::new_err(format!("{what} wants {cols} columns")));
    }
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} is not contiguous")))
}

/// `ohs.vision.laser.stereo_residual` (without a tree). `k`: `[K00, K01, K02, K11, K12]`. None where Python must
/// answer (a prediction that is not finite).
#[pyfunction]
fn stereo_residual<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    baseline: f64,
    tol: f64,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    let k = k5(k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?)?;
    let (p, r) = (flat(&p, 3, "p")?, flat(&r, 2, "r")?);
    Ok(py.allow_threads(|| points::stereo_residual(p, r, &k, baseline, tol)).map(|v| v.into_pyarray(py)))
}

/// The first half of `ohs.vision.laser.triangulate_right`: `(indices, right u)` or None where Python must answer.
#[pyfunction]
fn right_candidates<'py>(
    py: Python<'py>,
    uv: PyReadonlyArray2<'py, f64>,
    pl: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
    seg: PyReadonlyArray1<'py, i64>,
    k: PyReadonlyArray1<'py, f64>,
    baseline: f64,
    tol: f64,
) -> PyResult<Option<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)>> {
    let k = k5(k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?)?;
    let (uv, pl, r) = (flat(&uv, 2, "uv")?, flat(&pl, 3, "pl")?, flat(&r, 2, "r")?);
    let seg = seg.as_slice().map_err(|_| PyValueError::new_err("seg is not contiguous"))?;
    if uv.len() / 2 != pl.len() / 3 || seg.len() != r.len() / 2 || r.is_empty() {
        return Err(PyValueError::new_err("the arrays differ in length"));
    }
    Ok(py
        .allow_threads(|| points::right_candidates(uv, pl, r, seg, &k, baseline, tol))
        .map(|(i, u)| (i.into_pyarray(py), u.into_pyarray(py))))
}

/// The second half of `triangulate_right`: `(fine, Q)` from the rays and `rays @ normal`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn right_finish<'py>(
    py: Python<'py>,
    rays: PyReadonlyArray2<'py, f64>,
    den: PyReadonlyArray1<'py, f64>,
    u_left: PyReadonlyArray1<'py, f64>,
    n0: f64,
    d: f64,
    k: PyReadonlyArray1<'py, f64>,
    baseline: f64,
    tol: f64,
) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray2<f64>>)> {
    let k = k5(k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?)?;
    let rays = flat(&rays, 3, "rays")?;
    let den = den.as_slice().map_err(|_| PyValueError::new_err("den is not contiguous"))?;
    let u_left = u_left.as_slice().map_err(|_| PyValueError::new_err("u_left is not contiguous"))?;
    if rays.len() != 3 * den.len() || u_left.len() != den.len() {
        return Err(PyValueError::new_err("the arrays differ in length"));
    }
    let n = den.len();
    let (fine, q) = py.allow_threads(|| points::right_finish(rays, den, u_left, n0, d, &k, baseline, tol));
    let q = q.into_pyarray(py).reshape([n, 3])?;
    Ok((fine.into_pyarray(py), q))
}

/// `ohs.vision.laser.depth_check` for a float32 depth (and sigma) map; `o` the sample offset in pixels.
#[pyfunction]
#[pyo3(signature = (p, depth, sigma, k, kk, min_mm, o, rel))]
#[allow(clippy::too_many_arguments)]
fn depth_check<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    depth: PyReadonlyArray2<'py, f32>,
    sigma: Option<PyReadonlyArray2<'py, f32>>,
    k: PyReadonlyArray1<'py, f64>,
    kk: f64,
    min_mm: f64,
    o: i64,
    rel: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let k = k5(k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?)?;
    let p = flat(&p, 3, "p")?;
    let (h, w) = (depth.shape()[0], depth.shape()[1]);
    let dep = depth.as_slice().map_err(|_| PyValueError::new_err("depth is not contiguous"))?;
    let sig = match &sigma {
        Some(s) => {
            if s.shape() != [h, w] {
                return Err(PyValueError::new_err("sigma and depth differ in shape"));
            }
            Some(s.as_slice().map_err(|_| PyValueError::new_err("sigma is not contiguous"))?)
        }
        None => None,
    };
    let ok = py.allow_threads(|| points::depth_check(p, dep, sig, h, w, &k, kk, min_mm, o, rel));
    Ok(ok.into_pyarray(py))
}

/// `ohs.vision.laser.depth_check` with `cap_mm` (its tolerance bounded to `max(min_mm, cap_mm (z / at_mm)^2)`).
#[pyfunction]
#[pyo3(signature = (p, depth, sigma, k, kk, min_mm, o, rel, cap_mm, at_mm))]
#[allow(clippy::too_many_arguments)]
fn depth_check_capped<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    depth: PyReadonlyArray2<'py, f32>,
    sigma: Option<PyReadonlyArray2<'py, f32>>,
    k: PyReadonlyArray1<'py, f64>,
    kk: f64,
    min_mm: f64,
    o: i64,
    rel: f64,
    cap_mm: f64,
    at_mm: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let k = k5(k.as_slice().map_err(|_| PyValueError::new_err("k is not contiguous"))?)?;
    let p = flat(&p, 3, "p")?;
    let (h, w) = (depth.shape()[0], depth.shape()[1]);
    let dep = depth.as_slice().map_err(|_| PyValueError::new_err("depth is not contiguous"))?;
    let sig = match &sigma {
        Some(s) => {
            if s.shape() != [h, w] {
                return Err(PyValueError::new_err("sigma and depth differ in shape"));
            }
            Some(s.as_slice().map_err(|_| PyValueError::new_err("sigma is not contiguous"))?)
        }
        None => None,
    };
    let cap = Some((cap_mm, at_mm));
    let ok = py.allow_threads(|| points::depth_check_capped(p, dep, sig, h, w, &k, kk, min_mm, o, rel, cap));
    Ok(ok.into_pyarray(py))
}

fn register_points(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stereo_residual, m)?)?;
    m.add_function(wrap_pyfunction!(right_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(right_finish, m)?)?;
    m.add_function(wrap_pyfunction!(depth_check, m)?)?;
    m.add_function(wrap_pyfunction!(depth_check_capped, m)?)?;
    Ok(())
}
