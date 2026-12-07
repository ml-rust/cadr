//! Rational B-spline (NURBS) curves in 2D and 3D: evaluation, derivatives, refinement, splitting, and arcs.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::basis::{
    basis_funs, binomial_table, check_clamped_knots, check_domain_param, ders_basis_funs,
    find_span, find_span_named,
};
use crate::error::NurbsError;
use crate::fit::{averaged_knots, build_collocation_matrix, solve_linear_multi};

const AXIS_TOL: f64 = 1e-14;

/// A clamped 3D NURBS curve represented in homogeneous coordinates `[w*x, w*y, w*z, w]`.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsCurve {
    degree: usize,
    knots: Vec<f64>,
    ctrl_pts: Vec<[f64; 4]>,
}

impl NurbsCurve {
    /// Creates a NURBS curve from a clamped knot vector and homogeneous control points.
    ///
    /// Each control point is `[w * x, w * y, w * z, w]` with `w > 0.0` and all coordinates finite.
    pub fn new(
        degree: usize,
        knots: Vec<f64>,
        ctrl_pts: Vec<[f64; 4]>,
    ) -> Result<Self, NurbsError> {
        check_clamped_knots(&knots, degree, ctrl_pts.len())?;
        check_homogeneous_ctrl_pts(&ctrl_pts)?;
        Ok(Self {
            degree,
            knots,
            ctrl_pts,
        })
    }

    /// Creates a NURBS curve from Cartesian 3D control points and strictly positive weights.
    pub fn from_cartesian_weights(
        degree: usize,
        knots: Vec<f64>,
        points: &[[f64; 3]],
        weights: &[f64],
    ) -> Result<Self, NurbsError> {
        let ctrl_pts = to_homogeneous(points, weights)?;
        Self::new(degree, knots, ctrl_pts)
    }

    /// Polynomial degree `p` of the curve.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Clamped knot vector of length `num_control_points + degree + 1`.
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Homogeneous control points `[w * x, w * y, w * z, w]`.
    pub fn control_points(&self) -> &[[f64; 4]] {
        &self.ctrl_pts
    }

    /// Number of control points.
    pub fn num_control_points(&self) -> usize {
        self.ctrl_pts.len()
    }

    /// Parameter domain `(u_min, u_max)`.
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.ctrl_pts.len()])
    }

    /// Evaluates the Cartesian point `C(u)` on the curve (Piegl & Tiller A4.1).
    pub fn eval(&self, u: f64) -> Result<[f64; 3], NurbsError> {
        eval_rational_curve::<3, 4>(self.degree, &self.knots, &self.ctrl_pts, u)
    }

    /// Evaluates Cartesian derivatives `C^(0)(u), ..., C^(max_deriv)(u)` (Piegl & Tiller A4.2).
    pub fn eval_derivatives(&self, u: f64, max_deriv: usize) -> Result<Vec<[f64; 3]>, NurbsError> {
        eval_rational_curve_ders::<3, 4>(self.degree, &self.knots, &self.ctrl_pts, u, max_deriv)
    }

    /// Inserts knot `u` `times` times using Boehm's algorithm on homogeneous coordinates (A5.1).
    pub fn insert_knot(&self, u: f64, times: usize) -> Result<Self, NurbsError> {
        let data = insert_curve_knot(self.degree, &self.knots, &self.ctrl_pts, u, times)?;
        Ok(Self {
            degree: self.degree,
            knots: data.knots,
            ctrl_pts: data.ctrl_pts,
        })
    }

    /// Splits the curve into left `[u_min, u]` and right `[u, u_max]` clamped NURBS curves.
    pub fn split(&self, u: f64) -> Result<(Self, Self), NurbsError> {
        let (left, right) = split_curve_parts(self.degree, &self.knots, &self.ctrl_pts, u)?;
        Ok((
            Self::new(self.degree, left.knots, left.ctrl_pts)?,
            Self::new(self.degree, right.knots, right.ctrl_pts)?,
        ))
    }

    /// Reverses the curve parameterization over `[u_min, u_max]` so `C_rev(u) = C(u_min + u_max - u)`.
    pub fn reverse(&self) -> Self {
        let data = reverse_curve_parts(self.degree, &self.knots, &self.ctrl_pts);
        Self {
            degree: self.degree,
            knots: data.knots,
            ctrl_pts: data.ctrl_pts,
        }
    }

    /// Elevates the polynomial degree of the curve by `times` without changing its geometry
    /// or parameterization (Piegl & Tiller A5.9).
    pub fn elevate_degree(&self, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            return Ok(self.clone());
        }
        let data = elevate_curve_degree(self.degree, &self.knots, &self.ctrl_pts, times)?;
        Self::new(self.degree + times, data.knots, data.ctrl_pts)
    }

    /// Makes a non-empty slice of curves mutually compatible by affine reparameterization to
    /// `[0, 1]`, degree elevation to the maximum degree, and exact knot vector merging.
    pub fn make_compatible(curves: &[Self]) -> Result<Vec<Self>, NurbsError> {
        if curves.is_empty() {
            return Err(NurbsError::InvalidDefinition(
                "make_compatible requires at least one curve".to_string(),
            ));
        }
        let max_deg = curves.iter().map(Self::degree).max().unwrap_or(0);

        let mut elevated = Vec::with_capacity(curves.len());
        for curve in curves {
            let unit_knots =
                reparameterize_knots_unit(&curve.knots, curve.degree, curve.ctrl_pts.len())?;
            let unit_curve = Self::new(curve.degree, unit_knots, curve.ctrl_pts.clone())?;
            let delta = max_deg - unit_curve.degree;
            let elev = if delta > 0 {
                unit_curve.elevate_degree(delta)?
            } else {
                unit_curve
            };
            elevated.push(elev);
        }

        let merged = merge_interior_knots(
            &elevated
                .iter()
                .map(|c| (c.knots.as_slice(), c.degree, c.ctrl_pts.len()))
                .collect::<Vec<_>>(),
        );

        let mut out = Vec::with_capacity(elevated.len());
        for mut curve in elevated {
            // Align existing interior knots within KNOT_MERGE_TOL to canonical merged values
            // before insertion so near-duplicate knots never produce micro-spans.
            let n_ctrl = curve.ctrl_pts.len();
            let deg = curve.degree;
            for slot in &mut curve.knots[(deg + 1)..n_ctrl] {
                if let Some(&(u_val, _)) = merged
                    .iter()
                    .find(|&&(m_val, _)| (*slot - m_val).abs() <= KNOT_MERGE_TOL)
                {
                    *slot = u_val;
                }
            }
            for &(u_val, target_mult) in &merged {
                let existing =
                    interior_knot_multiplicity(&curve.knots, deg, curve.ctrl_pts.len(), u_val);
                let needed = target_mult.saturating_sub(existing);
                if needed > 0 {
                    curve = curve.insert_knot(u_val, needed)?;
                }
            }
            out.push(Self::new(max_deg, curve.knots, curve.ctrl_pts)?);
        }

        Ok(out)
    }

    /// Returns the tight axis-aligned bounding box `(min, max)` of the Cartesian control polygon.
    pub fn bounding_box(&self) -> ([f64; 3], [f64; 3]) {
        control_polygon_aabb::<3, 4>(&self.ctrl_pts)
    }

    /// Constructs an exact rational quadratic circular arc using 1 to 4 segments (A7.1).
    ///
    /// Orthonormalizes `(x_axis, y_axis)` via Gram-Schmidt; rejects non-finite, degenerate, or
    /// collinear inputs, `radius <= 0`, `sweep == 0`, and `|sweep| > 2*pi`.
    pub fn circle_arc(
        center: [f64; 3],
        x_axis: [f64; 3],
        y_axis: [f64; 3],
        radius: f64,
        start_angle: f64,
        sweep: f64,
    ) -> Result<Self, NurbsError> {
        check_finite3(center, "center")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "circle radius must be finite and positive, got {radius}"
            )));
        }
        if !start_angle.is_finite() {
            return Err(NurbsError::InvalidDefinition(format!(
                "start_angle must be finite, got {start_angle}"
            )));
        }

        let (ex, ey) = orthonormal_axes(x_axis, y_axis)?;
        let (narcs, dtheta, wm, knots) = quadratic_arc_layout(sweep)?;
        let mut ctrl_pts = Vec::with_capacity(2 * narcs + 1);

        for i in 0..=narcs {
            let theta = start_angle + (i as f64) * dtheta;
            let on_circle = add3(
                center,
                scale3(
                    add3(scale3(ex, theta.cos()), scale3(ey, theta.sin())),
                    radius,
                ),
            );
            ctrl_pts.push([on_circle[0], on_circle[1], on_circle[2], 1.0]);

            if i < narcs {
                let theta_mid = start_angle + ((i as f64) + 0.5) * dtheta;
                let dir_mid = add3(scale3(ex, theta_mid.cos()), scale3(ey, theta_mid.sin()));
                // Homogeneous corner control point: wm * (center + (radius / wm) * dir_mid)
                let p_mid_h = add3(scale3(center, wm), scale3(dir_mid, radius));
                ctrl_pts.push([p_mid_h[0], p_mid_h[1], p_mid_h[2], wm]);
            }
        }

        Self::new(2, knots, ctrl_pts)
    }

    /// Reparameterizes the curve to an approximate uniform arc-length B-spline over `[0, 1]`
    /// using `samples` (`>= 2`) arc-length-spaced interpolation points.
    pub fn reparameterize_arc_length(&self, samples: usize) -> Result<Self, NurbsError> {
        if samples < 2 {
            return Err(NurbsError::InvalidDefinition(format!(
                "reparameterize_arc_length requires at least 2 samples, got {samples}"
            )));
        }
        let (u0, u1) = self.domain();
        let span = u1 - u0;
        if !span.is_finite() || span <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot arc-length reparameterize degenerate domain [{u0}, {u1}]"
            )));
        }

        // Build a dense cumulative arc-length table via 3-point Simpson quadrature per sub-interval.
        let n_dense = (samples * 8).max(128);
        let mut u_tbl = Vec::with_capacity(n_dense + 1);
        let mut s_tbl = Vec::with_capacity(n_dense + 1);
        let mut accum = 0.0_f64;
        u_tbl.push(u0);
        s_tbl.push(0.0);
        let mut prev_u = u0;
        let mut prev_speed = norm3(self.eval_derivatives(u0, 1)?[1]);
        for i in 1..=n_dense {
            let curr_u = if i == n_dense {
                u1
            } else {
                u0 + span * ((i as f64) / (n_dense as f64))
            };
            let mid_u = 0.5 * (prev_u + curr_u);
            let mid_speed = norm3(self.eval_derivatives(mid_u, 1)?[1]);
            let curr_speed = norm3(self.eval_derivatives(curr_u, 1)?[1]);
            let ds = ((curr_u - prev_u) / 6.0) * (prev_speed + 4.0 * mid_speed + curr_speed);
            if ds.is_finite() && ds > 0.0 {
                accum += ds;
            }
            u_tbl.push(curr_u);
            s_tbl.push(accum);
            prev_u = curr_u;
            prev_speed = curr_speed;
        }
        if !accum.is_finite() || accum <= 1e-14 {
            return Err(NurbsError::InvalidDefinition(
                "cannot arc-length reparameterize zero-length curve".to_string(),
            ));
        }

        let mut pts = Vec::with_capacity(samples);
        let mut s_params = Vec::with_capacity(samples);
        let denom = (samples - 1) as f64;
        for k in 0..samples {
            let frac = if k == samples - 1 {
                1.0
            } else {
                (k as f64) / denom
            };
            s_params.push(frac);
            let target_s = frac * accum;
            let u_val = if k == 0 {
                u0
            } else if k == samples - 1 {
                u1
            } else {
                let idx = s_tbl
                    .partition_point(|&sv| sv < target_s)
                    .clamp(1, s_tbl.len() - 1);
                let s_lo = s_tbl[idx - 1];
                let s_hi = s_tbl[idx];
                let alpha = if s_hi > s_lo + 1e-15 {
                    ((target_s - s_lo) / (s_hi - s_lo)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                u_tbl[idx - 1] + alpha * (u_tbl[idx] - u_tbl[idx - 1])
            };
            pts.push(self.eval(u_val)?);
        }

        let deg = self.degree.clamp(1, 3).min(samples - 1);
        let knots = averaged_knots(&s_params, deg);
        let mut mat = build_collocation_matrix(&s_params, &knots, deg)?;
        let mut rhs = [pts];
        solve_linear_multi(&mut mat, samples, &mut rhs)?;
        let ctrl_pts = rhs[0].iter().map(|&p| [p[0], p[1], p[2], 1.0]).collect();
        Self::new(deg, knots, ctrl_pts)
    }

    /// Shifts the start/end seam of a closed NURBS curve to the point closest to `reference_start`
    /// without altering curve geometry, minimizing twist across closed section loops.
    pub fn align_closed_seam(&self, reference_start: [f64; 3]) -> Result<Self, NurbsError> {
        check_finite3(reference_start, "reference_start")?;
        let (u0, u1) = self.domain();
        let span = u1 - u0;
        if !span.is_finite() || span <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot align seam on degenerate domain [{u0}, {u1}]"
            )));
        }
        let p_start = self.eval(u0)?;
        let p_end = self.eval(u1)?;
        let close_gap = norm3(sub3(p_end, p_start));
        if !close_gap.is_finite() || close_gap > 1e-3 {
            return Err(NurbsError::InvalidDefinition(format!(
                "align_closed_seam requires a closed curve, endpoint gap is {close_gap}"
            )));
        }

        let (u_star, _, _) = self.project_point(reference_start, 1e-12)?;
        if (u_star - u0).abs() <= 1e-10 * span || (u1 - u_star).abs() <= 1e-10 * span {
            let unit_knots =
                reparameterize_knots_unit(&self.knots, self.degree, self.ctrl_pts.len())?;
            return Self::new(self.degree, unit_knots, self.ctrl_pts.clone());
        }

        let (left, right) = self.split(u_star)?;
        let p = self.degree;
        let split_frac = ((u1 - u_star) / span).clamp(1e-9, 1.0 - 1e-9);

        // Scale `left` homogeneous weights so the junction weight matches `right`'s end weight.
        let r_last = *right.ctrl_pts.last().ok_or_else(|| {
            NurbsError::InvalidDefinition("empty right split in align_closed_seam".to_string())
        })?;
        let l_first = *left.ctrl_pts.first().ok_or_else(|| {
            NurbsError::InvalidDefinition("empty left split in align_closed_seam".to_string())
        })?;
        let w_scale = r_last[3] / l_first[3];

        let mut new_ctrl = Vec::with_capacity(right.ctrl_pts.len() + left.ctrl_pts.len() - 1);
        new_ctrl.extend_from_slice(&right.ctrl_pts);
        if let Some(junc) = new_ctrl.last_mut() {
            // Average the junction point across any tiny original closure gap.
            let l_scaled = [
                l_first[0] * w_scale,
                l_first[1] * w_scale,
                l_first[2] * w_scale,
                l_first[3] * w_scale,
            ];
            for d in 0..4 {
                junc[d] = 0.5 * (junc[d] + l_scaled[d]);
            }
        }
        for &pt in &left.ctrl_pts[1..] {
            new_ctrl.push([
                pt[0] * w_scale,
                pt[1] * w_scale,
                pt[2] * w_scale,
                pt[3] * w_scale,
            ]);
        }

        let r_unit = reparameterize_knots_unit(&right.knots, p, right.ctrl_pts.len())?;
        let l_unit = reparameterize_knots_unit(&left.knots, p, left.ctrl_pts.len())?;
        let mut new_knots = Vec::with_capacity(new_ctrl.len() + p + 1);
        new_knots.resize(p + 1, 0.0);
        for &k in &r_unit[(p + 1)..right.ctrl_pts.len()] {
            new_knots.push((k * split_frac).clamp(0.0, split_frac));
        }
        new_knots.resize(new_knots.len() + p, split_frac);
        for &k in &l_unit[(p + 1)..left.ctrl_pts.len()] {
            new_knots.push((split_frac + k * (1.0 - split_frac)).clamp(split_frac, 1.0));
        }
        new_knots.resize(new_knots.len() + p + 1, 1.0);

        Self::new(p, new_knots, new_ctrl)
    }
}

/// A clamped 2D rational NURBS curve in `(u, v)` parameter space (`[w*u, w*v, w]`).
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsCurve2d {
    degree: usize,
    knots: Vec<f64>,
    ctrl_pts: Vec<[f64; 3]>,
}

impl NurbsCurve2d {
    /// Creates a 2D NURBS curve from a clamped knot vector and homogeneous `[w*u, w*v, w]` points.
    pub fn new(
        degree: usize,
        knots: Vec<f64>,
        ctrl_pts: Vec<[f64; 3]>,
    ) -> Result<Self, NurbsError> {
        check_clamped_knots(&knots, degree, ctrl_pts.len())?;
        check_homogeneous_pts(&ctrl_pts)?;
        Ok(Self {
            degree,
            knots,
            ctrl_pts,
        })
    }

    /// Creates a 2D NURBS curve from Cartesian `(u, v)` control points and positive weights.
    pub fn from_cartesian_weights(
        degree: usize,
        knots: Vec<f64>,
        points: &[[f64; 2]],
        weights: &[f64],
    ) -> Result<Self, NurbsError> {
        let ctrl_pts = to_homogeneous_pts::<2, 3>(points, weights)?;
        Self::new(degree, knots, ctrl_pts)
    }

    /// Polynomial degree `p` of the curve.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Clamped knot vector of length `num_control_points + degree + 1`.
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Homogeneous control points `[w * u, w * v, w]`.
    pub fn control_points(&self) -> &[[f64; 3]] {
        &self.ctrl_pts
    }

    /// Number of control points.
    pub fn num_control_points(&self) -> usize {
        self.ctrl_pts.len()
    }

    /// Parameter domain `(t_min, t_max)`.
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.ctrl_pts.len()])
    }

    /// Evaluates the Cartesian 2D point `C(u)` on the curve (Piegl & Tiller A4.1).
    pub fn eval(&self, u: f64) -> Result<[f64; 2], NurbsError> {
        eval_rational_curve::<2, 3>(self.degree, &self.knots, &self.ctrl_pts, u)
    }

    /// Evaluates Cartesian 2D derivatives `C^(0)(u), ..., C^(max_deriv)(u)` (Piegl & Tiller A4.2).
    pub fn eval_derivatives(&self, u: f64, max_deriv: usize) -> Result<Vec<[f64; 2]>, NurbsError> {
        eval_rational_curve_ders::<2, 3>(self.degree, &self.knots, &self.ctrl_pts, u, max_deriv)
    }

    /// Inserts knot `u` `times` times using Boehm's algorithm on homogeneous coordinates (A5.1).
    pub fn insert_knot(&self, u: f64, times: usize) -> Result<Self, NurbsError> {
        let data = insert_curve_knot(self.degree, &self.knots, &self.ctrl_pts, u, times)?;
        Ok(Self {
            degree: self.degree,
            knots: data.knots,
            ctrl_pts: data.ctrl_pts,
        })
    }

    /// Splits the curve into left `[t_min, u]` and right `[u, t_max]` clamped 2D NURBS curves.
    pub fn split(&self, u: f64) -> Result<(Self, Self), NurbsError> {
        let (left, right) = split_curve_parts(self.degree, &self.knots, &self.ctrl_pts, u)?;
        Ok((
            Self::new(self.degree, left.knots, left.ctrl_pts)?,
            Self::new(self.degree, right.knots, right.ctrl_pts)?,
        ))
    }

    /// Reverses the curve parameterization over `[t_min, t_max]` so `C_rev(t) = C(t_min + t_max - t)`.
    pub fn reverse(&self) -> Self {
        let data = reverse_curve_parts(self.degree, &self.knots, &self.ctrl_pts);
        Self {
            degree: self.degree,
            knots: data.knots,
            ctrl_pts: data.ctrl_pts,
        }
    }

    /// Returns the tight axis-aligned bounding box `(min, max)` of the 2D control polygon.
    pub fn bounding_box(&self) -> ([f64; 2], [f64; 2]) {
        control_polygon_aabb::<2, 3>(&self.ctrl_pts)
    }
}

pub(crate) struct CurveData<const H: usize> {
    pub(crate) knots: Vec<f64>,
    pub(crate) ctrl_pts: Vec<[f64; H]>,
}

fn eval_rational_curve<const D: usize, const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
    u: f64,
) -> Result<[f64; D], NurbsError> {
    let span = find_span(ctrl_pts.len(), degree, u, knots)?;
    let basis = basis_funs(span, u, degree, knots)?;
    let mut cw = [0.0; H];
    let base = span - degree;
    for (j, &n) in basis.iter().enumerate() {
        let pt = ctrl_pts[base + j];
        for h in 0..H {
            cw[h] += n * pt[h];
        }
    }
    project_homogeneous_arr::<D, H>(cw)
}

fn eval_rational_curve_ders<const D: usize, const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
    u: f64,
    max_deriv: usize,
) -> Result<Vec<[f64; D]>, NurbsError> {
    debug_assert_eq!(H, D + 1);
    let span = find_span(ctrl_pts.len(), degree, u, knots)?;
    let ders = ders_basis_funs(span, u, degree, max_deriv, knots)?;
    let du = max_deriv.min(degree);
    let base = span - degree;

    let mut a_ders = vec![[0.0; D]; max_deriv + 1];
    let mut w_ders = vec![0.0; max_deriv + 1];
    for k in 0..=du {
        let mut a = [0.0; D];
        let mut w = 0.0;
        for (j, &d) in ders[k].iter().enumerate() {
            let pt = ctrl_pts[base + j];
            for dim in 0..D {
                a[dim] += d * pt[dim];
            }
            w += d * pt[D];
        }
        a_ders[k] = a;
        w_ders[k] = w;
    }

    let w0 = w_ders[0];
    if !w0.is_finite() || w0 <= 0.0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "evaluated curve weight at u={u} is non-positive or non-finite ({w0})"
        )));
    }

    let binom = binomial_table(max_deriv);
    let mut ck = vec![[0.0; D]; max_deriv + 1];
    for k in 0..=max_deriv {
        let mut v = a_ders[k];
        for i in 1..=k {
            let coeff = binom[k][i] * w_ders[i];
            let prev = ck[k - i];
            for dim in 0..D {
                v[dim] -= coeff * prev[dim];
            }
        }
        for dim in 0..D {
            ck[k][dim] = v[dim] / w0;
        }
    }

    Ok(ck)
}

fn insert_curve_knot<const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
    u: f64,
    times: usize,
) -> Result<CurveData<H>, NurbsError> {
    if times == 0 {
        let u_min = knots[degree];
        let u_max = knots[ctrl_pts.len()];
        check_domain_param(u, u_min, u_max, "u")?;
        return Ok(CurveData {
            knots: knots.to_vec(),
            ctrl_pts: ctrl_pts.to_vec(),
        });
    }

    let plan = KnotInsertionPlan::prepare(degree, knots, ctrl_pts.len(), u, times, "u")?;
    let mut new_ctrl = vec![[0.0; H]; ctrl_pts.len() + times];
    plan.apply_strided(ctrl_pts, &mut new_ctrl, 1, 1, 0, 1, 0);

    Ok(CurveData {
        knots: plan.new_knots,
        ctrl_pts: new_ctrl,
    })
}

pub(crate) const KNOT_MERGE_TOL: f64 = 1e-12;

/// Affinely maps a clamped knot vector from `[u_min, u_max]` to `[0.0, 1.0]`.
pub(crate) fn reparameterize_knots_unit(
    knots: &[f64],
    degree: usize,
    num_ctrl: usize,
) -> Result<Vec<f64>, NurbsError> {
    let a = knots[degree];
    let b = knots[num_ctrl];
    let span = b - a;
    if !span.is_finite() || span <= 0.0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "cannot reparameterize degenerate knot domain [{a}, {b}]"
        )));
    }
    let mut out = vec![0.0; knots.len()];
    out[..=degree].fill(0.0);
    out[num_ctrl..].fill(1.0);
    for idx in (degree + 1)..num_ctrl {
        out[idx] = ((knots[idx] - a) / span).clamp(0.0, 1.0);
    }
    Ok(out)
}

/// Counts interior knot multiplicity of `u` within [`KNOT_MERGE_TOL`].
pub(crate) fn interior_knot_multiplicity(
    knots: &[f64],
    degree: usize,
    num_ctrl: usize,
    u: f64,
) -> usize {
    knots[(degree + 1)..num_ctrl]
        .iter()
        .filter(|&&k| (k - u).abs() <= KNOT_MERGE_TOL)
        .count()
}

/// Computes the union of interior knots `(u, max_multiplicity)` across clamped knot vectors on `[0, 1]`.
pub(crate) fn merge_interior_knots(specs: &[(&[f64], usize, usize)]) -> Vec<(f64, usize)> {
    let mut merged: Vec<(f64, usize)> = Vec::new();
    for &(knots, degree, num_ctrl) in specs {
        let interior = &knots[(degree + 1)..num_ctrl];
        let mut idx = 0usize;
        while idx < interior.len() {
            let val = interior[idx];
            let mut count = 1usize;
            while idx + count < interior.len()
                && (interior[idx + count] - val).abs() <= KNOT_MERGE_TOL
            {
                count += 1;
            }
            if let Some(entry) = merged
                .iter_mut()
                .find(|(existing, _)| (*existing - val).abs() <= KNOT_MERGE_TOL)
            {
                if count > entry.1 {
                    entry.1 = count;
                }
            } else {
                merged.push((val, count));
            }
            idx += count;
        }
    }
    merged.sort_by(|a, b| a.0.total_cmp(&b.0));
    merged
}

/// Elevates a clamped B-spline / NURBS curve in homogeneous coordinates by `times` (Piegl & Tiller A5.9).
pub(crate) fn elevate_curve_degree<const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
    times: usize,
) -> Result<CurveData<H>, NurbsError> {
    if times == 0 {
        return Ok(CurveData {
            knots: knots.to_vec(),
            ctrl_pts: ctrl_pts.to_vec(),
        });
    }

    let p = degree;
    let n = ctrl_pts.len() - 1;
    let m = n + p + 1;
    let ph = p + times;
    let ph2 = ph / 2;

    // Count distinct interior knots to pre-size the output buffers.
    let mut distinct_knots = 1usize; // start knot
    let mut idx = p + 1;
    while idx < m {
        if knots[idx] != knots[idx - 1] {
            distinct_knots += 1;
        }
        idx += 1;
    }
    if knots[m] != knots[m - 1] {
        distinct_knots += 1;
    }
    let out_knots_len = knots.len() + (distinct_knots + 1) * times;
    let mut uh = vec![0.0; out_knots_len];
    let mut qw = vec![[0.0; H]; out_knots_len];

    // Bezier degree elevation coefficients bezalfs[i][j].
    let binom = binomial_table(ph);
    let mut bezalfs = vec![vec![0.0; p + 1]; ph + 1];
    bezalfs[0][0] = 1.0;
    bezalfs[ph][p] = 1.0;
    for i in 1..=ph2 {
        let inv = 1.0 / binom[ph][i];
        let mpi = p.min(i);
        let j_start = i.saturating_sub(times);
        for j in j_start..=mpi {
            bezalfs[i][j] = inv * binom[p][j] * binom[times][i - j];
        }
    }
    for i in (ph2 + 1)..ph {
        let mpi = p.min(i);
        let j_start = i.saturating_sub(times);
        for j in j_start..=mpi {
            bezalfs[i][j] = bezalfs[ph - i][p - j];
        }
    }

    let mut bpts = vec![[0.0; H]; p + 1];
    let mut ebpts = vec![[0.0; H]; ph + 1];
    let mut nextbpts = vec![[0.0; H]; p.saturating_sub(1)];
    let mut alfs = vec![0.0; p.saturating_sub(1)];

    let mut mh = ph;
    let mut kind = ph + 1;
    let mut r: isize = -1;
    let mut a = p;
    let mut b = p + 1;
    let mut cind = 1usize;
    let mut ua = knots[0];

    qw[0] = ctrl_pts[0];
    for slot in uh.iter_mut().take(ph + 1) {
        *slot = ua;
    }
    bpts[..=p].copy_from_slice(&ctrl_pts[..=p]);

    while b < m {
        let i_start = b;
        while b < m && knots[b] == knots[b + 1] {
            b += 1;
        }
        let mul = b - i_start + 1;
        mh += mul + times;
        let ub = knots[b];
        let oldr = r;
        r = (p as isize) - (mul as isize);

        let lbz = if oldr > 0 {
            ((oldr + 2) / 2) as usize
        } else {
            1
        };
        let rbz = if r > 0 {
            ph - (r as usize).div_ceil(2)
        } else {
            ph
        };

        if r > 0 {
            let r_u = r as usize;
            let numer = ub - ua;
            for k in ((mul + 1)..=p).rev() {
                alfs[k - mul - 1] = numer / (knots[a + k] - ua);
            }
            for j in 1..=r_u {
                let save = r_u - j;
                let s = mul + j;
                for k in (s..=p).rev() {
                    let alpha = alfs[k - s];
                    bpts[k] = lerp_arr(bpts[k - 1], bpts[k], alpha);
                }
                nextbpts[save] = bpts[p];
            }
        }

        for i in lbz..=ph {
            let mut acc = [0.0; H];
            let mpi = p.min(i);
            let j_start = i.saturating_sub(times);
            for j in j_start..=mpi {
                let c = bezalfs[i][j];
                for d in 0..H {
                    acc[d] += c * bpts[j][d];
                }
            }
            ebpts[i] = acc;
        }

        if oldr > 1 {
            let oldr_u = oldr as usize;
            let mut first = kind - 2;
            let den = ub - ua;
            let bet = (ub - uh[kind - 1]) / den;
            for (last, tr) in (kind..).zip(1..oldr_u) {
                let mut i = first;
                let mut j = last;
                let mut kj = j - kind + 1;
                while (j as isize) - (i as isize) > (tr as isize) {
                    if i < cind {
                        let alf = (ub - uh[i]) / (ua - uh[i]);
                        qw[i] = lerp_arr(qw[i - 1], qw[i], alf);
                    }
                    if j >= lbz {
                        if j - tr <= kind - ph + oldr_u {
                            let gam = (ub - uh[j - tr]) / den;
                            ebpts[kj] = lerp_arr(ebpts[kj + 1], ebpts[kj], gam);
                        } else {
                            ebpts[kj] = lerp_arr(ebpts[kj + 1], ebpts[kj], bet);
                        }
                    }
                    i += 1;
                    j -= 1;
                    kj = kj.saturating_sub(1);
                }
                first -= 1;
            }
        }

        if a != p {
            let count = ph - (oldr.max(0) as usize);
            for _ in 0..count {
                uh[kind] = ua;
                kind += 1;
            }
        }
        for pt in &ebpts[lbz..=rbz] {
            qw[cind] = *pt;
            cind += 1;
        }

        if b < m {
            let r_u = r.max(0) as usize;
            bpts[..r_u].copy_from_slice(&nextbpts[..r_u]);
            for j in r_u..=p {
                bpts[j] = ctrl_pts[b - p + j];
            }
            a = b;
            b += 1;
            ua = ub;
        } else {
            for i in 0..=ph {
                uh[kind + i] = ub;
            }
        }
    }

    let new_num_ctrl = mh - ph;
    uh.truncate(mh + 1);
    qw.truncate(new_num_ctrl);

    Ok(CurveData {
        knots: uh,
        ctrl_pts: qw,
    })
}

pub(crate) fn split_clamped_knots(
    knots: &[f64],
    degree: usize,
    ref_span: usize,
    u: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    let split_ctrl_idx = ref_span - degree;

    let mut left_knots = Vec::with_capacity(ref_span + 2);
    left_knots.extend_from_slice(&knots[..=ref_span]);
    left_knots.push(u);

    let right_knot_start = ref_span + 1 - degree;
    let mut right_knots = Vec::with_capacity(1 + knots.len() - right_knot_start);
    right_knots.push(u);
    right_knots.extend_from_slice(&knots[right_knot_start..]);

    (left_knots, right_knots, split_ctrl_idx)
}

fn split_curve_parts<const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
    u: f64,
) -> Result<(CurveData<H>, CurveData<H>), NurbsError> {
    let u_min = knots[degree];
    let u_max = knots[ctrl_pts.len()];
    check_domain_param(u, u_min, u_max, "u")?;
    if u == u_min || u == u_max {
        return Err(NurbsError::InvalidDefinition(format!(
            "cannot split curve at domain boundary u={u}"
        )));
    }

    let span = find_span(ctrl_pts.len(), degree, u, knots)?;
    let mult = knot_multiplicity_at_span(knots, span, u);
    let needed = degree.saturating_sub(mult);
    let refined = if needed > 0 {
        insert_curve_knot(degree, knots, ctrl_pts, u, needed)?
    } else {
        CurveData {
            knots: knots.to_vec(),
            ctrl_pts: ctrl_pts.to_vec(),
        }
    };

    let ref_span = find_span(refined.ctrl_pts.len(), degree, u, &refined.knots)?;
    let (left_knots, right_knots, split_ctrl_idx) =
        split_clamped_knots(&refined.knots, degree, ref_span, u);
    let left_ctrl = refined.ctrl_pts[..=split_ctrl_idx].to_vec();
    let right_ctrl = refined.ctrl_pts[split_ctrl_idx..].to_vec();

    Ok((
        CurveData {
            knots: left_knots,
            ctrl_pts: left_ctrl,
        },
        CurveData {
            knots: right_knots,
            ctrl_pts: right_ctrl,
        },
    ))
}

fn reverse_curve_parts<const H: usize>(
    degree: usize,
    knots: &[f64],
    ctrl_pts: &[[f64; H]],
) -> CurveData<H> {
    let n_ctrl = ctrl_pts.len();
    let a = knots[degree];
    let b = knots[n_ctrl];
    let m = knots.len() - 1;
    let mut rev_knots = vec![0.0; knots.len()];
    rev_knots[..=degree].fill(a);
    rev_knots[n_ctrl..].fill(b);
    let opposite_sign = a.signum() != b.signum();
    for j in (degree + 1)..n_ctrl {
        let orig = knots[m - j];
        let mapped = if opposite_sign {
            (a + b) - orig
        } else {
            a + (b - orig)
        };
        rev_knots[j] = mapped.clamp(a, b);
    }
    let mut rev_ctrl = ctrl_pts.to_vec();
    rev_ctrl.reverse();
    CurveData {
        knots: rev_knots,
        ctrl_pts: rev_ctrl,
    }
}

pub(crate) fn control_polygon_aabb<const D: usize, const H: usize>(
    ctrl_pts: &[[f64; H]],
) -> ([f64; D], [f64; D]) {
    debug_assert_eq!(H, D + 1);
    let Some((first, rest)) = ctrl_pts.split_first() else {
        return ([0.0; D], [0.0; D]);
    };
    let mut min_pt = [0.0; D];
    let mut max_pt = [0.0; D];
    for d in 0..D {
        let v = first[d] / first[D];
        min_pt[d] = v;
        max_pt[d] = v;
    }
    for pt in rest {
        let w = pt[D];
        for d in 0..D {
            let v = pt[d] / w;
            min_pt[d] = min_pt[d].min(v);
            max_pt[d] = max_pt[d].max(v);
        }
    }
    (min_pt, max_pt)
}

/// Counts existing multiplicity of `u` ending at `span`.
pub(crate) fn knot_multiplicity_at_span(knots: &[f64], span: usize, u: f64) -> usize {
    let mut s = 0usize;
    let mut idx = span;
    while knots.get(idx).is_some_and(|&k| k == u) {
        s += 1;
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    s
}

/// Precomputed Boehm knot insertion plan reusable across multiple 1D control-point lines.
pub(crate) struct KnotInsertionPlan<'a> {
    degree: usize,
    knots: &'a [f64],
    num_ctrl: usize,
    u: f64,
    times: usize,
    span: usize,
    mult: usize,
    pub(crate) new_knots: Vec<f64>,
}

impl<'a> KnotInsertionPlan<'a> {
    /// Validates knot insertion at interior parameter `u` and builds the updated knot vector.
    pub(crate) fn prepare(
        degree: usize,
        knots: &'a [f64],
        num_ctrl: usize,
        u: f64,
        times: usize,
        param: &'static str,
    ) -> Result<Self, NurbsError> {
        let u_min = knots[degree];
        let u_max = knots[num_ctrl];
        check_domain_param(u, u_min, u_max, param)?;
        if u == u_min || u == u_max {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot insert knot at clamped boundary {param}={u}"
            )));
        }

        let span = find_span_named(num_ctrl, degree, u, knots, param)?;
        let mult = knot_multiplicity_at_span(knots, span, u);
        if times > degree.saturating_sub(mult) {
            return Err(NurbsError::InvalidDefinition(format!(
                "inserting knot {param}={u} {times} times with existing multiplicity {mult} \
                 exceeds degree {degree}"
            )));
        }

        let mut new_knots = Vec::with_capacity(knots.len() + times);
        new_knots.extend_from_slice(&knots[..=span]);
        new_knots.resize(span + 1 + times, u);
        new_knots.extend_from_slice(&knots[span + 1..]);

        Ok(Self {
            degree,
            knots,
            num_ctrl,
            u,
            times,
            span,
            mult,
            new_knots,
        })
    }

    /// Applies Boehm knot insertion (A5.1) uniformly across `num_lines` strided control lines.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_strided<const H: usize>(
        &self,
        src: &[[f64; H]],
        dst: &mut [[f64; H]],
        num_lines: usize,
        src_elem_stride: usize,
        src_line_stride: usize,
        dst_elem_stride: usize,
        dst_line_stride: usize,
    ) {
        let p = self.degree;
        let r = self.times;
        let k = self.span;
        let s = self.mult;
        let n = self.num_ctrl - 1;
        let mut rw = vec![[0.0; H]; p - s + 1];

        for line in 0..num_lines {
            let src_base = line * src_line_stride;
            let dst_base = line * dst_line_stride;

            for i in 0..=(k - p) {
                dst[dst_base + i * dst_elem_stride] = src[src_base + i * src_elem_stride];
            }
            for i in (k - s)..=n {
                dst[dst_base + (i + r) * dst_elem_stride] = src[src_base + i * src_elem_stride];
            }
            for (i, slot) in rw.iter_mut().enumerate() {
                *slot = src[src_base + (k - p + i) * src_elem_stride];
            }

            let mut left_idx = k - p;
            for j in 1..=r {
                left_idx = k - p + j;
                for i in 0..=(p - j - s) {
                    let denom = self.knots[i + k + 1] - self.knots[left_idx + i];
                    let alpha = (self.u - self.knots[left_idx + i]) / denom;
                    rw[i] = lerp_arr(rw[i], rw[i + 1], alpha);
                }
                dst[dst_base + left_idx * dst_elem_stride] = rw[0];
                dst[dst_base + (k + r - j - s) * dst_elem_stride] = rw[p - j - s];
            }

            for i in (left_idx + 1)..(k - s) {
                dst[dst_base + i * dst_elem_stride] = rw[i - left_idx];
            }
        }
    }
}

/// Computes `(narcs, dtheta, wm, knots)` for a 1..=4 quadratic rational circle arc on `[0, 1]`.
pub(crate) fn quadratic_arc_layout(sweep: f64) -> Result<(usize, f64, f64, Vec<f64>), NurbsError> {
    let abs_sweep = sweep.abs();
    if !sweep.is_finite() || abs_sweep == 0.0 || abs_sweep > TAU + 1e-12 {
        return Err(NurbsError::InvalidDefinition(format!(
            "circular sweep angle must be non-zero and in [-2*pi, 2*pi], got {sweep}"
        )));
    }

    let narcs = if abs_sweep <= FRAC_PI_2 {
        1
    } else if abs_sweep <= PI {
        2
    } else if abs_sweep <= 3.0 * FRAC_PI_2 {
        3
    } else {
        4
    };

    let dtheta = sweep / (narcs as f64);
    let wm = (dtheta * 0.5).cos();

    let mut knots = Vec::with_capacity(2 * narcs + 4);
    knots.extend_from_slice(&[0.0, 0.0, 0.0]);
    for i in 1..narcs {
        let u = (i as f64) / (narcs as f64);
        knots.push(u);
        knots.push(u);
    }
    knots.extend_from_slice(&[1.0, 1.0, 1.0]);

    Ok((narcs, dtheta, wm, knots))
}

pub(crate) fn check_homogeneous_pts<const H: usize>(
    ctrl_pts: &[[f64; H]],
) -> Result<(), NurbsError> {
    let w_idx = H - 1;
    for (idx, pt) in ctrl_pts.iter().enumerate() {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err(NurbsError::InvalidDefinition(format!(
                "control point [{idx}] contains non-finite coordinate"
            )));
        }
        if pt[w_idx] <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "control point [{idx}] weight must be strictly positive, got {}",
                pt[w_idx]
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_homogeneous_ctrl_pts(ctrl_pts: &[[f64; 4]]) -> Result<(), NurbsError> {
    check_homogeneous_pts(ctrl_pts)
}

pub(crate) fn to_homogeneous_pts<const D: usize, const H: usize>(
    points: &[[f64; D]],
    weights: &[f64],
) -> Result<Vec<[f64; H]>, NurbsError> {
    debug_assert_eq!(H, D + 1);
    if points.len() != weights.len() {
        return Err(NurbsError::InvalidDefinition(format!(
            "control point count {} does not match weight count {}",
            points.len(),
            weights.len()
        )));
    }
    let mut ctrl_pts = Vec::with_capacity(points.len());
    for (idx, (&pt, &w)) in points.iter().zip(weights.iter()).enumerate() {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err(NurbsError::InvalidDefinition(format!(
                "Cartesian control point [{idx}] contains non-finite coordinate"
            )));
        }
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "control point [{idx}] weight must be finite and positive, got {w}"
            )));
        }
        let mut h = [0.0; H];
        for d in 0..D {
            h[d] = pt[d] * w;
        }
        h[D] = w;
        ctrl_pts.push(h);
    }
    Ok(ctrl_pts)
}

pub(crate) fn to_homogeneous(
    points: &[[f64; 3]],
    weights: &[f64],
) -> Result<Vec<[f64; 4]>, NurbsError> {
    to_homogeneous_pts::<3, 4>(points, weights)
}

pub(crate) fn project_homogeneous_arr<const D: usize, const H: usize>(
    cw: [f64; H],
) -> Result<[f64; D], NurbsError> {
    debug_assert_eq!(H, D + 1);
    let w = cw[D];
    if !w.is_finite() || w <= 0.0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "evaluated homogeneous weight is non-positive or non-finite ({w})"
        )));
    }
    let mut out = [0.0; D];
    for d in 0..D {
        out[d] = cw[d] / w;
    }
    Ok(out)
}

pub(crate) fn project_homogeneous(cw: [f64; 4]) -> Result<[f64; 3], NurbsError> {
    project_homogeneous_arr::<3, 4>(cw)
}

#[inline]
fn lerp_arr<const H: usize>(a: [f64; H], b: [f64; H], alpha: f64) -> [f64; H] {
    let beta = 1.0 - alpha;
    let mut out = [0.0; H];
    for d in 0..H {
        out[d] = beta * a[d] + alpha * b[d];
    }
    out
}

#[inline]
pub(crate) fn sub_arr<const D: usize>(a: [f64; D], b: [f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for d in 0..D {
        out[d] = a[d] - b[d];
    }
    out
}

#[inline]
pub(crate) fn dot_arr<const D: usize>(a: [f64; D], b: [f64; D]) -> f64 {
    let mut sum = 0.0;
    for d in 0..D {
        sum += a[d] * b[d];
    }
    sum
}

#[inline]
pub(crate) fn norm_sq_arr<const D: usize>(a: [f64; D]) -> f64 {
    dot_arr(a, a)
}

#[inline]
pub(crate) fn norm_arr<const D: usize>(a: [f64; D]) -> f64 {
    norm_sq_arr(a).sqrt()
}

pub(crate) fn check_finite_arr<const D: usize>(v: [f64; D], label: &str) -> Result<(), NurbsError> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(NurbsError::InvalidDefinition(format!(
            "{label} contains non-finite coordinates"
        )))
    }
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

pub(crate) fn check_finite3(v: [f64; 3], label: &str) -> Result<(), NurbsError> {
    check_finite_arr(v, label)
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], NurbsError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len <= AXIS_TOL {
        return Err(NurbsError::InvalidDefinition(format!(
            "{label} is zero or degenerate"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

pub(crate) fn orthonormal_axes(
    x_axis: [f64; 3],
    y_axis: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), NurbsError> {
    let ex = normalize3(x_axis, "x_axis")?;
    check_finite3(y_axis, "y_axis")?;
    let y_proj = sub3(y_axis, scale3(ex, dot3(y_axis, ex)));
    let ey = normalize3(y_proj, "y_axis (must not be collinear with x_axis)")?;
    Ok((ex, ey))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use super::{NurbsCurve, NurbsCurve2d, cross3, dot3, norm3, scale3, sub3};
    use crate::error::NurbsError;

    #[test]
    fn circle_arc_exact_radius_tangents_curvature_and_high_derivatives() -> Result<(), NurbsError> {
        let center = [1.5, -2.0, 0.75];
        let radius = 3.25;
        // Non-orthogonal, unnormalized plane axes tested through Gram-Schmidt.
        let x_axis = [2.0, 0.0, 0.0];
        let y_axis = [3.0, 4.0, 0.0];

        for sweep in [FRAC_PI_2, PI, 1.5 * PI, TAU, -1.25 * PI] {
            let arc = NurbsCurve::circle_arc(center, x_axis, y_axis, radius, 0.3, sweep)?;
            for i in 0..=24 {
                let u = (i as f64) / 24.0;
                let ders = arc.eval_derivatives(u, 3)?;
                let radial = sub3(ders[0], center);
                assert!((norm3(radial) - radius).abs() < 1e-13);

                let d1 = ders[1];
                let d2 = ders[2];
                let speed = norm3(d1);
                assert!(speed > 0.0);
                // Radial vector and first derivative are strictly orthogonal.
                assert!(dot3(radial, d1).abs() < 1e-12);

                // Curvature |C' x C''| / |C'|^3 == 1 / radius.
                let kappa = norm3(cross3(d1, d2)) / (speed * speed * speed);
                assert!((kappa - 1.0 / radius).abs() < 1e-12);

                // For a constant-radius circle: d/du(C - O)^2 = 0 =>
                // d^3/du^3(|C - O|^2) = 2*(dot(r, C''') + 3*dot(C', C'')) == 0.
                let third_radial_identity = dot3(radial, ders[3]) + 3.0 * dot3(d1, d2);
                assert!(third_radial_identity.abs() < 1e-11);
            }
        }

        assert!(
            NurbsCurve::circle_arc(center, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], 1.0, 0.0, PI).is_err()
        );
        assert!(NurbsCurve::circle_arc(center, x_axis, y_axis, 0.0, 0.0, PI).is_err());
        assert!(NurbsCurve::circle_arc(center, x_axis, y_axis, 1.0, 0.0, 0.0).is_err());
        assert!(NurbsCurve::circle_arc(center, x_axis, y_axis, 1.0, 0.0, TAU + 0.1).is_err());
        Ok(())
    }

    #[test]
    fn rational_derivatives_match_analytic_quarter_circle() -> Result<(), NurbsError> {
        let r = 2.0;
        let arc = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            FRAC_PI_2,
        )?;
        // Check exact midpoint position, tangent, and second-derivative constant-radius identity.
        let ders_mid = arc.eval_derivatives(0.5, 2)?;
        let expected_pos = [
            r * (0.5 * FRAC_PI_2).cos(),
            r * (0.5 * FRAC_PI_2).sin(),
            0.0,
        ];
        assert!(norm3(sub3(ders_mid[0], expected_pos)) < 1e-14);
        let speed_mid = norm3(ders_mid[1]);
        let expected_tan = scale3([-expected_pos[1], expected_pos[0], 0.0], speed_mid / r);
        assert!(norm3(sub3(ders_mid[1], expected_tan)) < 1e-13);
        let radial_d2 = dot3(ders_mid[0], ders_mid[2]) + dot3(ders_mid[1], ders_mid[1]);
        assert!(radial_d2.abs() < 1e-13);
        Ok(())
    }

    #[test]
    fn knot_insertion_and_split_preserve_geometry_and_derivatives() -> Result<(), NurbsError> {
        let arc = NurbsCurve::circle_arc(
            [1.0, 2.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            2.5,
            0.2,
            1.7 * PI,
        )?;
        let refined = arc.insert_knot(0.37, 1)?.insert_knot(0.37, 1)?;
        assert_eq!(refined.num_control_points(), arc.num_control_points() + 2);
        for i in 0..=32 {
            let u = (i as f64) / 32.0;
            let orig = arc.eval_derivatives(u, 2)?;
            let ref_d = refined.eval_derivatives(u, 2)?;
            for order in 0..=2 {
                assert!(norm3(sub3(orig[order], ref_d[order])) < 1e-13);
            }
        }

        let u_split = 0.42;
        let (left, right) = arc.split(u_split)?;
        assert_eq!(left.domain(), (0.0, u_split));
        assert_eq!(right.domain(), (u_split, 1.0));
        for i in 0..=20 {
            let ul = (i as f64) / 20.0 * u_split;
            let ur = u_split + (i as f64) / 20.0 * (1.0 - u_split);
            assert!(norm3(sub3(arc.eval(ul)?, left.eval(ul)?)) < 1e-13);
            assert!(norm3(sub3(arc.eval(ur)?, right.eval(ur)?)) < 1e-13);
        }

        assert!(arc.insert_knot(0.0, 1).is_err());
        assert!(arc.insert_knot(0.5, 3).is_err());
        assert!(arc.split(0.0).is_err());
        assert!(arc.split(1.0).is_err());
        assert!(matches!(
            arc.split(1.2),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        Ok(())
    }

    #[test]
    fn reverse_and_bounding_box_preserve_curve_geometry() -> Result<(), NurbsError> {
        let arc = NurbsCurve::circle_arc(
            [1.0, -2.0, 0.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.5],
            2.5,
            0.2,
            1.4 * PI,
        )?;
        let (left, _) = arc.split(0.65)?;
        let rev = left.reverse();
        assert_eq!(rev.domain(), left.domain());

        let (u_min, u_max) = left.domain();
        for i in 0..=24 {
            let u = u_min + (u_max - u_min) * ((i as f64) / 24.0);
            let p_fwd = left.eval_derivatives(u, 2)?;
            let p_rev = rev.eval_derivatives(u_min + u_max - u, 2)?;
            assert!(norm3(sub3(p_fwd[0], p_rev[0])) < 1e-13);
            assert!(norm3(sub3(p_fwd[1], scale3(p_rev[1], -1.0))) < 1e-12);
            assert!(norm3(sub3(p_fwd[2], p_rev[2])) < 1e-12);
        }

        let (bb_min, bb_max) = arc.bounding_box();
        for i in 0..=40 {
            let u = (i as f64) / 40.0;
            let p = arc.eval(u)?;
            for d in 0..3 {
                assert!(p[d] >= bb_min[d] - 1e-14 && p[d] <= bb_max[d] + 1e-14);
            }
        }
        Ok(())
    }

    #[test]
    fn curve_2d_eval_derivatives_split_reverse_and_aabb() -> Result<(), NurbsError> {
        let w = (0.5 * FRAC_PI_2).cos();
        let r = 3.0;
        let qcircle = NurbsCurve2d::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[[r, 0.0], [r, r], [0.0, r]],
            &[1.0, w, 1.0],
        )?;

        assert_eq!(qcircle.domain(), (0.0, 1.0));
        let (bb_min, bb_max) = qcircle.bounding_box();
        assert_eq!(bb_min, [0.0, 0.0]);
        assert_eq!(bb_max, [r, r]);

        for i in 0..=20 {
            let u = (i as f64) / 20.0;
            let ders = qcircle.eval_derivatives(u, 2)?;
            let rad = ders[0][0].hypot(ders[0][1]);
            assert!((rad - r).abs() < 1e-13);
            assert!((ders[0][0] * ders[1][0] + ders[0][1] * ders[1][1]).abs() < 1e-13);
            let radial_d2 = ders[0][0] * ders[2][0]
                + ders[0][1] * ders[2][1]
                + ders[1][0] * ders[1][0]
                + ders[1][1] * ders[1][1];
            assert!(radial_d2.abs() < 1e-12);
        }

        let (left, right) = qcircle.split(0.35)?;
        assert_eq!(left.domain(), (0.0, 0.35));
        assert_eq!(right.domain(), (0.35, 1.0));
        for i in 0..=16 {
            let ul = 0.35 * (i as f64) / 16.0;
            let ur = 0.35 + 0.65 * (i as f64) / 16.0;
            let pl = left.eval(ul)?;
            let pr = right.eval(ur)?;
            let el = qcircle.eval(ul)?;
            let er = qcircle.eval(ur)?;
            assert!((pl[0] - el[0]).hypot(pl[1] - el[1]) < 1e-13);
            assert!((pr[0] - er[0]).hypot(pr[1] - er[1]) < 1e-13);
        }

        let rev = left.reverse();
        assert_eq!(rev.domain(), (0.0, 0.35));
        for i in 0..=16 {
            let u = 0.35 * (i as f64) / 16.0;
            let p1 = left.eval(u)?;
            let p2 = rev.eval(0.35 - u)?;
            assert!((p1[0] - p2[0]).hypot(p1[1] - p2[1]) < 1e-13);
        }

        assert!(matches!(
            qcircle.eval(1.1),
            Err(NurbsError::ParameterOutOfDomain { param: "u", .. })
        ));
        Ok(())
    }

    #[test]
    fn elevate_degree_and_make_compatible_preserve_geometry_and_derivatives()
    -> Result<(), NurbsError> {
        // 1. Rational circular arc (multi-span with interior double knots).
        let arc = NurbsCurve::circle_arc(
            [1.0, -0.5, 2.0],
            [1.0, 0.2, 0.0],
            [0.0, 1.0, 0.3],
            2.25,
            0.15,
            1.65 * PI,
        )?;
        for times in [0usize, 1, 2, 3] {
            let elev = arc.elevate_degree(times)?;
            assert_eq!(elev.degree(), arc.degree() + times);
            assert_eq!(elev.domain(), arc.domain());
            for i in 0..=32 {
                let u = (i as f64) / 32.0;
                let d0 = arc.eval_derivatives(u, 2)?;
                let d1 = elev.eval_derivatives(u, 2)?;
                for order in 0..=2 {
                    assert!(
                        norm3(sub3(d0[order], d1[order])) < 1e-12,
                        "circle elevate_degree({times}) order {order} err at u={u}"
                    );
                }
            }
        }

        // 2. Multi-span cubic B-spline with simple and double interior knots on non-unit domain.
        let cubic = NurbsCurve::from_cartesian_weights(
            3,
            vec![2.0, 2.0, 2.0, 2.0, 3.0, 4.5, 4.5, 6.0, 7.0, 7.0, 7.0, 7.0],
            &[
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 0.5],
                [2.5, 1.0, 1.5],
                [4.0, -1.0, 2.0],
                [5.5, 0.5, 1.0],
                [6.0, 2.5, -0.5],
                [7.5, 1.5, 0.0],
                [9.0, 0.0, 1.0],
            ],
            &[1.0, 1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 1.0],
        )?;
        for times in [1usize, 2] {
            let elev = cubic.elevate_degree(times)?;
            assert_eq!(elev.degree(), 3 + times);
            let (u0, u1) = cubic.domain();
            for i in 0..=40 {
                let u = u0 + (u1 - u0) * ((i as f64) / 40.0);
                let d0 = cubic.eval_derivatives(u, 2)?;
                let d1 = elev.eval_derivatives(u, 2)?;
                for order in 0..=2 {
                    assert!(
                        norm3(sub3(d0[order], d1[order])) < 1e-12,
                        "cubic elevate_degree({times}) order {order} err at u={u}"
                    );
                }
            }
        }

        // 3. make_compatible across degree-1 line, degree-2 rational arc, and degree-3 spline.
        let line = NurbsCurve::from_cartesian_weights(
            1,
            vec![-1.0, -1.0, 3.0, 3.0],
            &[[0.0, 0.0, 0.0], [4.0, 2.0, -1.0]],
            &[1.0, 1.0],
        )?;
        let inputs = vec![line.clone(), arc.clone(), cubic.clone()];
        let compat = NurbsCurve::make_compatible(&inputs)?;
        assert_eq!(compat.len(), 3);
        let shared_deg = compat[0].degree();
        let shared_knots = compat[0].knots();
        assert_eq!(shared_deg, 3);
        for (orig, c) in inputs.iter().zip(compat.iter()) {
            assert_eq!(c.degree(), shared_deg);
            assert_eq!(c.knots(), shared_knots);
            assert_eq!(c.domain(), (0.0, 1.0));
            let (a, b) = orig.domain();
            let scale = b - a;
            for i in 0..=30 {
                let t = (i as f64) / 30.0;
                let u_orig = a + t * scale;
                let d_orig = orig.eval_derivatives(u_orig, 2)?;
                let d_comp = c.eval_derivatives(t, 2)?;
                assert!(norm3(sub3(d_orig[0], d_comp[0])) < 1e-12);
                assert!(norm3(sub3(d_orig[1], scale3(d_comp[1], 1.0 / scale))) < 1e-12);
                assert!(norm3(sub3(d_orig[2], scale3(d_comp[2], 1.0 / (scale * scale)))) < 1e-12);
            }
        }

        assert!(NurbsCurve::make_compatible(&[]).is_err());
        Ok(())
    }

    #[test]
    fn reparameterize_arc_length_and_align_closed_seam() -> Result<(), NurbsError> {
        // Non-uniformly parameterized cubic curve along x = t^2 + 0.1*t, y = sin(t).
        let skewed = NurbsCurve::from_cartesian_weights(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[
                [0.0, 0.0, 0.0],
                [0.05, 0.02, 0.0],
                [0.2, 0.5, 0.0],
                [5.0, 2.0, 0.0],
            ],
            &[1.0, 1.0, 1.0, 1.0],
        )?;
        let arc_c = skewed.reparameterize_arc_length(25)?;
        assert_eq!(arc_c.domain(), (0.0, 1.0));
        // Speed ||C'(s)|| should be nearly constant across [0.1, 0.9].
        let s0 = norm3(arc_c.eval_derivatives(0.2, 1)?[1]);
        let s1 = norm3(arc_c.eval_derivatives(0.5, 1)?[1]);
        let s2 = norm3(arc_c.eval_derivatives(0.8, 1)?[1]);
        assert!((s1 - s0).abs() / s1 < 0.02);
        assert!((s2 - s1).abs() / s1 < 0.02);

        // Closed circle seam alignment to reference point near (0, R, 0).
        let r = 3.0;
        let circle = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            TAU,
        )?;
        let aligned = circle.align_closed_seam([0.0, r + 0.5, 0.0])?;
        assert!(norm3(sub3(aligned.eval(0.0)?, [0.0, r, 0.0])) < 1e-11);
        assert!(norm3(sub3(aligned.eval(1.0)?, [0.0, r, 0.0])) < 1e-11);
        for i in 0..=24 {
            let u = (i as f64) / 24.0;
            let p = aligned.eval(u)?;
            assert!((p[0].hypot(p[1]) - r).abs() < 1e-12);
        }
        Ok(())
    }
}
