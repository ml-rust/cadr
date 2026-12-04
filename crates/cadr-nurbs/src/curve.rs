//! Rational B-spline (NURBS) curves: evaluation, derivatives, knot insertion, splitting, and arcs.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::basis::{
    basis_funs, binomial_table, check_clamped_knots, check_domain_param, ders_basis_funs,
    find_span, find_span_named,
};
use crate::error::NurbsError;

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
        let span = find_span(self.ctrl_pts.len(), self.degree, u, &self.knots)?;
        let basis = basis_funs(span, u, self.degree, &self.knots)?;
        let mut cw = [0.0; 4];
        let base = span - self.degree;
        for (j, &n) in basis.iter().enumerate() {
            let pt = self.ctrl_pts[base + j];
            cw[0] += n * pt[0];
            cw[1] += n * pt[1];
            cw[2] += n * pt[2];
            cw[3] += n * pt[3];
        }
        project_homogeneous(cw)
    }

    /// Evaluates Cartesian derivatives `C^(0)(u), ..., C^(max_deriv)(u)` (Piegl & Tiller A4.2).
    pub fn eval_derivatives(&self, u: f64, max_deriv: usize) -> Result<Vec<[f64; 3]>, NurbsError> {
        let span = find_span(self.ctrl_pts.len(), self.degree, u, &self.knots)?;
        let ders = ders_basis_funs(span, u, self.degree, max_deriv, &self.knots)?;
        let du = max_deriv.min(self.degree);
        let base = span - self.degree;

        let mut a_ders = vec![[0.0; 3]; max_deriv + 1];
        let mut w_ders = vec![0.0; max_deriv + 1];
        for k in 0..=du {
            let mut a = [0.0; 3];
            let mut w = 0.0;
            for (j, &d) in ders[k].iter().enumerate() {
                let pt = self.ctrl_pts[base + j];
                a[0] += d * pt[0];
                a[1] += d * pt[1];
                a[2] += d * pt[2];
                w += d * pt[3];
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
        let mut ck = vec![[0.0; 3]; max_deriv + 1];
        for k in 0..=max_deriv {
            let mut v = a_ders[k];
            for i in 1..=k {
                let coeff = binom[k][i] * w_ders[i];
                let prev = ck[k - i];
                v[0] -= coeff * prev[0];
                v[1] -= coeff * prev[1];
                v[2] -= coeff * prev[2];
            }
            ck[k] = [v[0] / w0, v[1] / w0, v[2] / w0];
        }

        Ok(ck)
    }

    /// Inserts knot `u` `times` times using Boehm's algorithm on homogeneous coordinates (A5.1).
    pub fn insert_knot(&self, u: f64, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            let (u_min, u_max) = self.domain();
            check_domain_param(u, u_min, u_max, "u")?;
            return Ok(self.clone());
        }

        let plan = KnotInsertionPlan::prepare(
            self.degree,
            &self.knots,
            self.ctrl_pts.len(),
            u,
            times,
            "u",
        )?;
        let mut new_ctrl = vec![[0.0; 4]; self.ctrl_pts.len() + times];
        plan.apply_strided(&self.ctrl_pts, &mut new_ctrl, 1, 1, 0, 1, 0);

        Ok(Self {
            degree: self.degree,
            knots: plan.new_knots,
            ctrl_pts: new_ctrl,
        })
    }

    /// Splits the curve into left `[u_min, u]` and right `[u, u_max]` clamped NURBS curves.
    pub fn split(&self, u: f64) -> Result<(Self, Self), NurbsError> {
        let (u_min, u_max) = self.domain();
        check_domain_param(u, u_min, u_max, "u")?;
        if u == u_min || u == u_max {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot split curve at domain boundary u={u}"
            )));
        }

        let span = find_span(self.ctrl_pts.len(), self.degree, u, &self.knots)?;
        let mult = knot_multiplicity_at_span(&self.knots, span, u);
        let needed = self.degree.saturating_sub(mult);
        let refined_owned;
        let refined = if needed > 0 {
            refined_owned = self.insert_knot(u, needed)?;
            &refined_owned
        } else {
            self
        };

        let ref_span = find_span(refined.ctrl_pts.len(), refined.degree, u, &refined.knots)?;
        let split_ctrl_idx = ref_span - refined.degree;

        let mut left_knots = Vec::with_capacity(ref_span + 2);
        left_knots.extend_from_slice(&refined.knots[..=ref_span]);
        left_knots.push(u);
        let left_ctrl = refined.ctrl_pts[..=split_ctrl_idx].to_vec();

        let right_knot_start = ref_span + 1 - refined.degree;
        let mut right_knots = Vec::with_capacity(1 + refined.knots.len() - right_knot_start);
        right_knots.push(u);
        right_knots.extend_from_slice(&refined.knots[right_knot_start..]);
        let right_ctrl = refined.ctrl_pts[split_ctrl_idx..].to_vec();

        Ok((
            Self::new(refined.degree, left_knots, left_ctrl)?,
            Self::new(refined.degree, right_knots, right_ctrl)?,
        ))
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
}

/// Counts existing multiplicity of `u` ending at `span`.
pub(crate) fn knot_multiplicity_at_span(knots: &[f64], span: usize, u: f64) -> usize {
    let mut s = 0usize;
    let mut idx = span;
    while knots[idx] == u {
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
    pub(crate) fn apply_strided(
        &self,
        src: &[[f64; 4]],
        dst: &mut [[f64; 4]],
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
        let mut rw = vec![[0.0; 4]; p - s + 1];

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
                    rw[i] = lerp4(rw[i], rw[i + 1], alpha);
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

pub(crate) fn check_homogeneous_ctrl_pts(ctrl_pts: &[[f64; 4]]) -> Result<(), NurbsError> {
    for (idx, pt) in ctrl_pts.iter().enumerate() {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err(NurbsError::InvalidDefinition(format!(
                "control point [{idx}] contains non-finite coordinate"
            )));
        }
        if pt[3] <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "control point [{idx}] weight must be strictly positive, got {}",
                pt[3]
            )));
        }
    }
    Ok(())
}

pub(crate) fn to_homogeneous(
    points: &[[f64; 3]],
    weights: &[f64],
) -> Result<Vec<[f64; 4]>, NurbsError> {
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
        ctrl_pts.push([pt[0] * w, pt[1] * w, pt[2] * w, w]);
    }
    Ok(ctrl_pts)
}

pub(crate) fn project_homogeneous(cw: [f64; 4]) -> Result<[f64; 3], NurbsError> {
    let w = cw[3];
    if !w.is_finite() || w <= 0.0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "evaluated homogeneous weight is non-positive or non-finite ({w})"
        )));
    }
    Ok([cw[0] / w, cw[1] / w, cw[2] / w])
}

#[inline]
fn lerp4(a: [f64; 4], b: [f64; 4], alpha: f64) -> [f64; 4] {
    let beta = 1.0 - alpha;
    [
        beta * a[0] + alpha * b[0],
        beta * a[1] + alpha * b[1],
        beta * a[2] + alpha * b[2],
        beta * a[3] + alpha * b[3],
    ]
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
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(NurbsError::InvalidDefinition(format!(
            "{label} contains non-finite coordinates"
        )))
    }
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

    use super::{NurbsCurve, cross3, dot3, norm3, scale3, sub3};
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
}
