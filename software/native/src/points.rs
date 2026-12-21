//! The laser points (`ohs/vision/laser.py`): the stereo residual, the right camera's measurement and the depth check,
//! number for number the same as the Python and SciPy code they stand in for.
//!
//! Three things are kept out of here on purpose, because their order of operations is the library's: the products of
//! the rays with a plane's normal (`rays @ n`, BLAS), and the choice among equally near right ridge points (SciPy's
//! tree). The first stay in Python and arrive as arguments (`den`); the second is detected (`None`) and Python's
//! own tree answers then.

/// The right ridge points, sorted by their first coordinate, for nearest-point queries within a distance.
pub struct Ridge {
    x: Vec<f64>,
    y: Vec<f64>,
    id: Vec<usize>,
}

impl Ridge {
    pub fn new(r: &[f64]) -> Ridge {
        let m = r.len() / 2;
        let mut id: Vec<usize> = (0..m).collect();
        id.sort_by(|&a, &b| r[2 * a].total_cmp(&r[2 * b]));
        Ridge { x: id.iter().map(|&i| r[2 * i]).collect(), y: id.iter().map(|&i| r[2 * i + 1]).collect(), id }
    }

    /// The nearest point to `(qx, qy)` closer than `ub` (as `cKDTree.query(distance_upper_bound=ub)`: the squared
    /// distance `dx*dx + dy*dy` against `ub*ub`, strictly less). `(squared distance, index, tie)`: `tie` when another
    /// point is exactly as near, where SciPy's choice cannot be told. None: nothing within `ub`.
    pub fn nearest(&self, qx: f64, qy: f64, ub: f64) -> Option<(f64, usize, bool)> {
        let ub2 = ub * ub;
        // a window that holds every point with dx*dx < ub2 (the margin covers rounding)
        let slack = ub + 1e-6 + ub * 1e-9;
        let mut i = self.x.partition_point(|&v| v < qx - slack);
        let mut best: Option<(f64, usize, bool)> = None;
        while i < self.x.len() && self.x[i] <= qx + slack {
            let dx = (self.x[i] - qx).abs();
            let dy = (self.y[i] - qy).abs();
            let d2 = dx * dx + dy * dy;
            if d2 < ub2 {
                match best {
                    None => best = Some((d2, self.id[i], false)),
                    Some((b, _, _)) if d2 < b => best = Some((d2, self.id[i], false)),
                    Some((b, j, _)) if d2 == b => best = Some((b, j.min(self.id[i]), true)),
                    _ => {}
                }
            }
            i += 1;
        }
        best
    }
}

/// `stereo_residual` without the tree: `P` (N,3), `r` (M,2) flat. None when a predicted position is not a finite
/// number (SciPy refuses such a query; Python then raises as before).
pub fn stereo_residual(p: &[f64], r: &[f64], k: &[f64; 5], baseline: f64, tol: f64) -> Option<Vec<f64>> {
    let [f, s, cx, fy, cy] = *k;
    let n = p.len() / 3;
    let ridge = Ridge::new(r);
    let mut out = vec![f64::INFINITY; n];
    for i in 0..n {
        let (px, py, pz) = (p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        if !(px.is_finite() && py.is_finite() && pz.is_finite() && pz > 0.0) {
            continue;
        }
        let (x, y) = (px / pz, py / pz);
        let v = fy * y + cy;
        let u_r = f * x + s * y + cx - f * baseline / pz;
        if !(u_r.is_finite() && v.is_finite()) {
            return None;
        }
        if let Some((d2, _, _)) = ridge.nearest(u_r, v, tol) {
            out[i] = d2.sqrt();
        }
    }
    Some(out)
}

/// The first half of `triangulate_right`: for each left point (`uv` (N,2), its left triangulation `pl` (N,3)) the
/// right ridge point nearest where that triangulation predicts it, moved along its segment to the point's row.
/// Returns `(indices of the points that have one, their right-image u)`; None when a tie or a non-finite
/// prediction makes Python's own answer necessary.
#[allow(clippy::too_many_arguments)]
pub fn right_candidates(
    uv: &[f64],
    pl: &[f64],
    r: &[f64],
    seg: &[i64],
    k: &[f64; 5],
    baseline: f64,
    tol: f64,
) -> Option<(Vec<i64>, Vec<f64>)> {
    let [f, s, cx, _fy, _cy] = *k;
    let n = uv.len() / 2;
    let m = r.len() / 2;
    let ridge = Ridge::new(r);
    let (mut idx, mut ur) = (Vec::new(), Vec::new());
    for i in 0..n {
        let (px, py, pz) = (pl[3 * i], pl[3 * i + 1], pl[3 * i + 2]);
        let good = px.is_finite() && py.is_finite() && pz.is_finite() && pz > 0.0;
        let zs = if good { pz } else { 1.0 };
        let (x, y) = (px / zs, py / zs);
        let u_pred = f * x + s * y + cx - f * baseline / zs;
        let v = uv[2 * i + 1];
        let qx = if good { u_pred } else { -1e9 };
        if !(qx.is_finite() && v.is_finite()) {
            return None;
        }
        let Some((_, j, tie)) = ridge.nearest(qx, v, tol) else { continue };
        if tie {
            return None;
        }
        let (uj, vj) = (r[2 * j], r[2 * j + 1]);
        let mut u_r = if vj == v { uj } else { f64::NAN };
        for step in [-1i64, 1] {
            let kk = (j as i64 + step).clamp(0, m as i64 - 1) as usize;
            let same = kk != j && seg[kk] == seg[j];
            let dv = r[2 * kk + 1] - vj;
            let across = same
                && (vj - v) * (r[2 * kk + 1] - v) < 0.0
                && dv.abs() > 1e-9
                && dv.abs() <= 4.0;
            let ui = uj + (v - vj) * (r[2 * kk] - uj) / dv;
            if u_r.is_nan() && across {
                u_r = ui;
            }
        }
        if u_r.is_finite() {
            idx.push(i as i64);
            ur.push(u_r);
        }
    }
    Some((idx, ur))
}

/// The second half of `triangulate_right`: each ray (`rays` (n,3), the right pixel's, with `den` = ray . normal from
/// Python) put on the plane from the right camera at `(baseline, 0, 0)`. `u_left` is the left point's u. Returns
/// `(fine, Q)`.
#[allow(clippy::too_many_arguments)]
pub fn right_finish(
    rays: &[f64],
    den: &[f64],
    u_left: &[f64],
    n0: f64,
    d: f64,
    k: &[f64; 5],
    baseline: f64,
    tol: f64,
) -> (Vec<bool>, Vec<f64>) {
    let [f, s, cx, _fy, _cy] = *k;
    let n = den.len();
    let mut fine = vec![false; n];
    let mut q = vec![0.0f64; 3 * n];
    let c0 = baseline * n0; // nrm . (B, 0, 0): the two zero terms add nothing, in any order
    for i in 0..n {
        let sc = -(c0 + d) / den[i];
        let qx = baseline + sc * rays[3 * i];
        let qy = 0.0 + sc * rays[3 * i + 1];
        let qz = 0.0 + sc * rays[3 * i + 2];
        q[3 * i] = qx;
        q[3 * i + 1] = qy;
        q[3 * i + 2] = qz;
        let mut ok = sc.is_finite() && sc > 0.0 && den[i].abs() > 1e-12 && qz > 0.0;
        if ok {
            let u_back = f * qx / qz + s * qy / qz + cx;
            ok = (u_back - u_left[i]).abs() <= tol;
        }
        fine[i] = ok;
    }
    (fine, q)
}

fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// `depth_check`: `p` (N,3) in frame C, `depth` (h,w) float32, `sigma` the same or None, the five sample offsets
/// `o`. `rel` is `DEPTH_SIGMA_REL`. Where there is no depth map around a point it passes.
#[allow(clippy::too_many_arguments)]
pub fn depth_check(
    p: &[f64],
    depth: &[f32],
    sigma: Option<&[f32]>,
    h: usize,
    w: usize,
    k: &[f64; 5],
    kk: f64,
    min_mm: f64,
    o: i64,
    rel: f64,
) -> Vec<bool> {
    depth_check_capped(p, depth, sigma, h, w, k, kk, min_mm, o, rel, None)
}

/// `depth_check` with the tolerance bounded to `max(min_mm, cap_mm (z / at_mm)^2)` at the point's depth `z`
/// (`cap`: `Some((cap_mm, at_mm))`; `ohs.vision.laser.depth_check`'s `cap_mm`, a level line's points).
#[allow(clippy::too_many_arguments)]
pub fn depth_check_capped(
    p: &[f64],
    depth: &[f32],
    sigma: Option<&[f32]>,
    h: usize,
    w: usize,
    k: &[f64; 5],
    kk: f64,
    min_mm: f64,
    o: i64,
    rel: f64,
    cap: Option<(f64, f64)>,
) -> Vec<bool> {
    let [f, s, cx, fy, cy] = *k;
    let n = p.len() / 3;
    let mut ok = vec![true; n];
    for i in 0..n {
        let (px, py, pz) = (p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        if !(px.is_finite() && py.is_finite() && pz.is_finite() && pz > 0.0) {
            continue;
        }
        let u = (f * px / pz + s * py / pz + cx).round_ties_even() as i64;
        let v = (fy * py / pz + cy).round_ties_even() as i64;
        let bound = cap.map(|(c, at)| {
            let q = pz / at;
            np_max(min_mm, c * (q * q))
        });
        let (mut seen, mut agree) = (false, false);
        for (du, dv) in [(0, 0), (0, -o), (0, o), (-o, 0), (o, 0)] {
            let (uu, vv) = (u.saturating_add(du), v.saturating_add(dv));
            if uu < 0 || uu >= w as i64 || vv < 0 || vv >= h as i64 {
                continue;
            }
            let at = vv as usize * w + uu as usize;
            let d = depth[at] as f64;
            if d > 0.0 {
                let sg = match sigma {
                    Some(sm) => sm[at] as f64,
                    None => rel * d,
                };
                let mut tol = np_max(min_mm, kk * sg);
                if let Some(bd) = bound {
                    tol = np_min(tol, bd);
                }
                seen = true;
                if (pz - d).abs() <= tol {
                    agree = true;
                }
            }
        }
        if seen {
            ok[i] = agree;
        }
    }
    ok
}
