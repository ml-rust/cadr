//! Rational B-spline (NURBS) surfaces: evaluation, normals, refinement, and constructors.

use crate::basis::{
    basis_funs, binomial_table, check_clamped_knots, check_domain_param, ders_basis_funs,
    find_span_named,
};
use crate::curve::{
    KnotInsertionPlan, NurbsCurve, add3, check_finite3, check_homogeneous_ctrl_pts,
    control_polygon_aabb, cross3, dot3, knot_multiplicity_at_span, norm_sq3, norm3, normalize3,
    project_homogeneous, quadratic_arc_layout, scale3, split_clamped_knots, sub3, to_homogeneous,
};
use crate::error::NurbsError;

const POLE_RADIAL_TOL: f64 = 1e-14;
const NORMAL_DEGEN_TOL: f64 = 1e-12;

/// A clamped tensor-product 3D NURBS surface in homogeneous coordinates `[w*x, w*y, w*z, w]`.
///
/// Control points are stored in row-major `[u][v]` order (`index = i * num_v + j`).
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsSurface {
    degree_u: usize,
    degree_v: usize,
    knots_u: Vec<f64>,
    knots_v: Vec<f64>,
    num_u: usize,
    num_v: usize,
    ctrl_pts: Vec<[f64; 4]>,
}

impl NurbsSurface {
    /// Creates a NURBS surface from clamped knot vectors and homogeneous `[u][v]` control points.
    pub fn new(
        degree_u: usize,
        degree_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        num_u: usize,
        num_v: usize,
        ctrl_pts: Vec<[f64; 4]>,
    ) -> Result<Self, NurbsError> {
        check_clamped_knots(&knots_u, degree_u, num_u)?;
        check_clamped_knots(&knots_v, degree_v, num_v)?;
        let expected_ctrl = num_u.checked_mul(num_v).ok_or_else(|| {
            NurbsError::InvalidDefinition("surface control-point grid overflows usize".to_string())
        })?;
        if ctrl_pts.len() != expected_ctrl {
            return Err(NurbsError::InvalidDefinition(format!(
                "expected {expected_ctrl} ({num_u}x{num_v}) control points, got {}",
                ctrl_pts.len()
            )));
        }
        check_homogeneous_ctrl_pts(&ctrl_pts)?;

        Ok(Self {
            degree_u,
            degree_v,
            knots_u,
            knots_v,
            num_u,
            num_v,
            ctrl_pts,
        })
    }

    /// Creates a NURBS surface from Cartesian `[u][v]` points and strictly positive weights.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cartesian_weights(
        degree_u: usize,
        degree_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        num_u: usize,
        num_v: usize,
        points: &[[f64; 3]],
        weights: &[f64],
    ) -> Result<Self, NurbsError> {
        let ctrl_pts = to_homogeneous(points, weights)?;
        Self::new(degree_u, degree_v, knots_u, knots_v, num_u, num_v, ctrl_pts)
    }

    /// Polynomial degree in the `u` direction.
    pub fn degree_u(&self) -> usize {
        self.degree_u
    }

    /// Polynomial degree in the `v` direction.
    pub fn degree_v(&self) -> usize {
        self.degree_v
    }

    /// Clamped knot vector in the `u` direction.
    pub fn knots_u(&self) -> &[f64] {
        &self.knots_u
    }

    /// Clamped knot vector in the `v` direction.
    pub fn knots_v(&self) -> &[f64] {
        &self.knots_v
    }

    /// Number of control points in the `u` direction.
    pub fn num_u(&self) -> usize {
        self.num_u
    }

    /// Number of control points in the `v` direction.
    pub fn num_v(&self) -> usize {
        self.num_v
    }

    /// Homogeneous control points in row-major `[u][v]` order (`index = i * num_v + j`).
    pub fn control_points(&self) -> &[[f64; 4]] {
        &self.ctrl_pts
    }

    /// Parameter domain `(u_min, u_max)` along `u`.
    pub fn domain_u(&self) -> (f64, f64) {
        (self.knots_u[self.degree_u], self.knots_u[self.num_u])
    }

    /// Parameter domain `(v_min, v_max)` along `v`.
    pub fn domain_v(&self) -> (f64, f64) {
        (self.knots_v[self.degree_v], self.knots_v[self.num_v])
    }

    /// Evaluates the Cartesian surface point `S(u, v)` (Piegl & Tiller A4.3).
    pub fn eval(&self, u: f64, v: f64) -> Result<[f64; 3], NurbsError> {
        let (uspan, vspan) = self.find_uv_spans(u, v)?;
        let nu = basis_funs(uspan, u, self.degree_u, &self.knots_u)?;
        let nv = basis_funs(vspan, v, self.degree_v, &self.knots_v)?;

        let u_base = uspan - self.degree_u;
        let v_base = vspan - self.degree_v;
        let mut sw = [0.0; 4];

        for (l, &nv_val) in nv.iter().enumerate() {
            let mut temp = [0.0; 4];
            for (k, &nu_val) in nu.iter().enumerate() {
                add_scaled4(
                    &mut temp,
                    nu_val,
                    self.ctrl_pts[(u_base + k) * self.num_v + (v_base + l)],
                );
            }
            add_scaled4(&mut sw, nv_val, temp);
        }

        project_homogeneous(sw)
    }

    /// Evaluates rational surface partial derivatives up to total order `max_deriv` (A4.4).
    ///
    /// Returns `skl[k][l]` as a `[max_deriv + 1][max_deriv + 1]` table (`k + l <= max_deriv`).
    pub fn eval_derivatives(
        &self,
        u: f64,
        v: f64,
        max_deriv: usize,
    ) -> Result<Vec<Vec<[f64; 3]>>, NurbsError> {
        let (uspan, vspan) = self.find_uv_spans(u, v)?;
        let nu = ders_basis_funs(uspan, u, self.degree_u, max_deriv, &self.knots_u)?;
        let nv = ders_basis_funs(vspan, v, self.degree_v, max_deriv, &self.knots_v)?;

        let du = max_deriv.min(self.degree_u);
        let dv = max_deriv.min(self.degree_v);
        let u_base = uspan - self.degree_u;
        let v_base = vspan - self.degree_v;

        let mut a_ders = vec![vec![[0.0; 3]; max_deriv + 1]; max_deriv + 1];
        let mut w_ders = vec![vec![0.0; max_deriv + 1]; max_deriv + 1];
        let mut temp = vec![[0.0; 4]; self.degree_v + 1];

        for k in 0..=du {
            for (s, temp_slot) in temp.iter_mut().enumerate() {
                let mut acc = [0.0; 4];
                for (r, &nu_val) in nu[k].iter().enumerate() {
                    add_scaled4(
                        &mut acc,
                        nu_val,
                        self.ctrl_pts[(u_base + r) * self.num_v + (v_base + s)],
                    );
                }
                *temp_slot = acc;
            }
            let dd = (max_deriv - k).min(dv);
            for l in 0..=dd {
                let mut acc = [0.0; 4];
                for (s, &nv_val) in nv[l].iter().enumerate() {
                    add_scaled4(&mut acc, nv_val, temp[s]);
                }
                a_ders[k][l] = [acc[0], acc[1], acc[2]];
                w_ders[k][l] = acc[3];
            }
        }

        let w00 = w_ders[0][0];
        if !w00.is_finite() || w00 <= 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "evaluated surface weight at ({u}, {v}) is non-positive or non-finite ({w00})"
            )));
        }

        let binom = binomial_table(max_deriv);
        let mut skl = vec![vec![[0.0; 3]; max_deriv + 1]; max_deriv + 1];
        for k in 0..=max_deriv {
            for l in 0..=(max_deriv - k) {
                let mut val = a_ders[k][l];
                for i in 0..=k {
                    for j in 0..=l {
                        if i == 0 && j == 0 {
                            continue;
                        }
                        let coeff = binom[k][i] * binom[l][j] * w_ders[i][j];
                        let prev = skl[k - i][l - j];
                        val[0] -= coeff * prev[0];
                        val[1] -= coeff * prev[1];
                        val[2] -= coeff * prev[2];
                    }
                }
                skl[k][l] = [val[0] / w00, val[1] / w00, val[2] / w00];
            }
        }

        Ok(skl)
    }

    /// Evaluates the unit surface normal `normalize(dS/du x dS/dv)` at `(u, v)`.
    ///
    /// Rejects degenerate zero-norm points (such as revolution axis poles) with
    /// [`NurbsError::InvalidDefinition`].
    pub fn normal(&self, u: f64, v: f64) -> Result<[f64; 3], NurbsError> {
        let ders = self.eval_derivatives(u, v, 1)?;
        let (n, _, _, _) = unit_normal_from_tangents(ders[1][0], ders[0][1], u, v)?;
        Ok(n)
    }

    /// Evaluates the principal curvatures `(k1, k2)` ordered `k1 >= k2` at `(u, v)`.
    ///
    /// Curvature signs match `self.normal(u, v)` (`S'' . n > 0` yields positive curvature).
    /// Rejects degenerate zero-norm surface normals with [`NurbsError::InvalidDefinition`].
    pub fn principal_curvatures(&self, u: f64, v: f64) -> Result<(f64, f64), NurbsError> {
        let ders = self.eval_derivatives(u, v, 2)?;
        let su = ders[1][0];
        let sv = ders[0][1];
        let (n, len, e, g) = unit_normal_from_tangents(su, sv, u, v)?;

        let f = dot3(su, sv);
        let l = dot3(ders[2][0], n);
        let m = dot3(ders[1][1], n);
        let n_coef = dot3(ders[0][2], n);

        // Express the shape operator in an orthonormal tangent basis aligned with the longer
        // tangent vector so umbilical points compute `(w11 - w22) / 2` without `H^2 - K` cancellation.
        let (w11, w12, w22) = if e >= g {
            let alpha = f / e;
            let c_sq = (len / e) * len;
            let w11 = l / e;
            let w12 = (m - alpha * l) / len;
            let w22 = (n_coef - alpha * (2.0 * m - alpha * l)) / c_sq;
            (w11, w12, w22)
        } else {
            let beta = f / g;
            let c_sq = (len / g) * len;
            let w11 = n_coef / g;
            let w12 = (m - beta * n_coef) / len;
            let w22 = (l - beta * (2.0 * m - beta * n_coef)) / c_sq;
            (w11, w12, w22)
        };

        let half_trace = 0.5 * (w11 + w22);
        let half_diff = 0.5 * (w11 - w22);
        let disc = half_diff.hypot(w12);
        Ok((half_trace + disc, half_trace - disc))
    }

    /// Returns the tight axis-aligned bounding box `(min, max)` of the 3D control net.
    pub fn bounding_box(&self) -> ([f64; 3], [f64; 3]) {
        control_polygon_aabb::<3, 4>(&self.ctrl_pts)
    }

    /// Extracts the `v`-parameterized isocurve `C(v) = S(u, v)` at fixed parameter `u`.
    pub fn isocurve_u(&self, u: f64) -> Result<NurbsCurve, NurbsError> {
        let uspan = find_span_named(self.num_u, self.degree_u, u, &self.knots_u, "u")?;
        let nu = basis_funs(uspan, u, self.degree_u, &self.knots_u)?;
        let u_base = uspan - self.degree_u;

        let mut q_ctrl = vec![[0.0; 4]; self.num_v];
        for (k, &nu_val) in nu.iter().enumerate() {
            let row = &self.ctrl_pts[(u_base + k) * self.num_v..(u_base + k + 1) * self.num_v];
            for (q, &pt) in q_ctrl.iter_mut().zip(row.iter()) {
                add_scaled4(q, nu_val, pt);
            }
        }

        NurbsCurve::new(self.degree_v, self.knots_v.clone(), q_ctrl)
    }

    /// Extracts the `u`-parameterized isocurve `C(u) = S(u, v)` at fixed parameter `v`.
    pub fn isocurve_v(&self, v: f64) -> Result<NurbsCurve, NurbsError> {
        let vspan = find_span_named(self.num_v, self.degree_v, v, &self.knots_v, "v")?;
        let nv = basis_funs(vspan, v, self.degree_v, &self.knots_v)?;
        let v_base = vspan - self.degree_v;

        let mut q_ctrl = Vec::with_capacity(self.num_u);
        for row in self.ctrl_pts.chunks_exact(self.num_v) {
            let mut acc = [0.0; 4];
            for (l, &nv_val) in nv.iter().enumerate() {
                add_scaled4(&mut acc, nv_val, row[v_base + l]);
            }
            q_ctrl.push(acc);
        }

        NurbsCurve::new(self.degree_u, self.knots_u.clone(), q_ctrl)
    }

    /// Splits the surface along `u` into `[u_min, u]` and `[u, u_max]` sub-surfaces.
    pub fn split_u(&self, u: f64) -> Result<(Self, Self), NurbsError> {
        let (u_min, u_max) = self.domain_u();
        check_domain_param(u, u_min, u_max, "u")?;
        if u == u_min || u == u_max {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot split surface at domain boundary u={u}"
            )));
        }

        let span = find_span_named(self.num_u, self.degree_u, u, &self.knots_u, "u")?;
        let mult = knot_multiplicity_at_span(&self.knots_u, span, u);
        let needed = self.degree_u.saturating_sub(mult);
        let refined_owned;
        let refined = if needed > 0 {
            refined_owned = self.insert_knot_u(u, needed)?;
            &refined_owned
        } else {
            self
        };

        let ref_span = find_span_named(refined.num_u, refined.degree_u, u, &refined.knots_u, "u")?;
        let (left_knots_u, right_knots_u, split_idx) =
            split_clamped_knots(&refined.knots_u, refined.degree_u, ref_span, u);
        let left_num_u = split_idx + 1;
        let right_num_u = refined.num_u - split_idx;

        let left_ctrl = refined.ctrl_pts[..(left_num_u * refined.num_v)].to_vec();
        let right_ctrl = refined.ctrl_pts[(split_idx * refined.num_v)..].to_vec();

        Ok((
            Self::new(
                refined.degree_u,
                refined.degree_v,
                left_knots_u,
                refined.knots_v.clone(),
                left_num_u,
                refined.num_v,
                left_ctrl,
            )?,
            Self::new(
                refined.degree_u,
                refined.degree_v,
                right_knots_u,
                refined.knots_v.clone(),
                right_num_u,
                refined.num_v,
                right_ctrl,
            )?,
        ))
    }

    /// Splits the surface along `v` into `[v_min, v]` and `[v, v_max]` sub-surfaces.
    pub fn split_v(&self, v: f64) -> Result<(Self, Self), NurbsError> {
        let (v_min, v_max) = self.domain_v();
        check_domain_param(v, v_min, v_max, "v")?;
        if v == v_min || v == v_max {
            return Err(NurbsError::InvalidDefinition(format!(
                "cannot split surface at domain boundary v={v}"
            )));
        }

        let span = find_span_named(self.num_v, self.degree_v, v, &self.knots_v, "v")?;
        let mult = knot_multiplicity_at_span(&self.knots_v, span, v);
        let needed = self.degree_v.saturating_sub(mult);
        let refined_owned;
        let refined = if needed > 0 {
            refined_owned = self.insert_knot_v(v, needed)?;
            &refined_owned
        } else {
            self
        };

        let ref_span = find_span_named(refined.num_v, refined.degree_v, v, &refined.knots_v, "v")?;
        let (left_knots_v, right_knots_v, split_idx) =
            split_clamped_knots(&refined.knots_v, refined.degree_v, ref_span, v);
        let left_num_v = split_idx + 1;
        let right_num_v = refined.num_v - split_idx;

        let mut left_ctrl = Vec::with_capacity(refined.num_u * left_num_v);
        let mut right_ctrl = Vec::with_capacity(refined.num_u * right_num_v);
        for row in refined.ctrl_pts.chunks_exact(refined.num_v) {
            left_ctrl.extend_from_slice(&row[..left_num_v]);
            right_ctrl.extend_from_slice(&row[split_idx..]);
        }

        Ok((
            Self::new(
                refined.degree_u,
                refined.degree_v,
                refined.knots_u.clone(),
                left_knots_v,
                refined.num_u,
                left_num_v,
                left_ctrl,
            )?,
            Self::new(
                refined.degree_u,
                refined.degree_v,
                refined.knots_u.clone(),
                right_knots_v,
                refined.num_u,
                right_num_v,
                right_ctrl,
            )?,
        ))
    }

    /// Extracts the clamped sub-patch covering `[u0, u1] x [v0, v1]`.
    pub fn subpatch(&self, u0: f64, u1: f64, v0: f64, v1: f64) -> Result<Self, NurbsError> {
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        check_domain_param(u0, u_min, u_max, "u")?;
        check_domain_param(u1, u_min, u_max, "u")?;
        check_domain_param(v0, v_min, v_max, "v")?;
        check_domain_param(v1, v_min, v_max, "v")?;
        if u0 >= u1 {
            return Err(NurbsError::InvalidDefinition(format!(
                "subpatch u bounds must satisfy u0 < u1, got [{u0}, {u1}]"
            )));
        }
        if v0 >= v1 {
            return Err(NurbsError::InvalidDefinition(format!(
                "subpatch v bounds must satisfy v0 < v1, got [{v0}, {v1}]"
            )));
        }

        let mut owned: Option<Self> = None;
        if u0 > u_min {
            owned = Some(self.split_u(u0)?.1);
        }
        if u1 < u_max {
            owned = Some(owned.as_ref().unwrap_or(self).split_u(u1)?.0);
        }
        if v0 > v_min {
            owned = Some(owned.as_ref().unwrap_or(self).split_v(v0)?.1);
        }
        if v1 < v_max {
            owned = Some(owned.as_ref().unwrap_or(self).split_v(v1)?.0);
        }
        Ok(owned.unwrap_or_else(|| self.clone()))
    }

    /// Inserts knot `u` `times` times along `u` (Piegl & Tiller A5.3).
    pub fn insert_knot_u(&self, u: f64, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            let (u_min, u_max) = self.domain_u();
            check_domain_param(u, u_min, u_max, "u")?;
            return Ok(self.clone());
        }
        let plan =
            KnotInsertionPlan::prepare(self.degree_u, &self.knots_u, self.num_u, u, times, "u")?;
        let new_num_u = self.num_u + times;
        let mut new_ctrl = vec![[0.0; 4]; new_num_u * self.num_v];
        plan.apply_strided(
            &self.ctrl_pts,
            &mut new_ctrl,
            self.num_v,
            self.num_v,
            1,
            self.num_v,
            1,
        );

        Ok(Self {
            degree_u: self.degree_u,
            degree_v: self.degree_v,
            knots_u: plan.new_knots,
            knots_v: self.knots_v.clone(),
            num_u: new_num_u,
            num_v: self.num_v,
            ctrl_pts: new_ctrl,
        })
    }

    /// Inserts knot `v` `times` times along `v` (Piegl & Tiller A5.3).
    pub fn insert_knot_v(&self, v: f64, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            let (v_min, v_max) = self.domain_v();
            check_domain_param(v, v_min, v_max, "v")?;
            return Ok(self.clone());
        }
        let plan =
            KnotInsertionPlan::prepare(self.degree_v, &self.knots_v, self.num_v, v, times, "v")?;
        let new_num_v = self.num_v + times;
        let mut new_ctrl = vec![[0.0; 4]; self.num_u * new_num_v];
        plan.apply_strided(
            &self.ctrl_pts,
            &mut new_ctrl,
            self.num_u,
            1,
            self.num_v,
            1,
            new_num_v,
        );

        Ok(Self {
            degree_u: self.degree_u,
            degree_v: self.degree_v,
            knots_u: self.knots_u.clone(),
            knots_v: plan.new_knots,
            num_u: self.num_u,
            num_v: new_num_v,
            ctrl_pts: new_ctrl,
        })
    }

    /// Constructs a degree `(1, 1)` bilinear patch on `[0, 1] x [0, 1]` from corners
    /// `p00 = S(0, 0)`, `p10 = S(1, 0)`, `p01 = S(0, 1)`, `p11 = S(1, 1)`.
    pub fn bilinear_patch(
        p00: [f64; 3],
        p10: [f64; 3],
        p01: [f64; 3],
        p11: [f64; 3],
    ) -> Result<Self, NurbsError> {
        let ctrl_pts = vec![
            [p00[0], p00[1], p00[2], 1.0],
            [p01[0], p01[1], p01[2], 1.0],
            [p10[0], p10[1], p10[2], 1.0],
            [p11[0], p11[1], p11[2], 1.0],
        ];
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        Self::new(1, 1, knots.clone(), knots, 2, 2, ctrl_pts)
    }

    /// Extrudes `profile` along `direction` by `distance` to produce a ruled NURBS surface.
    ///
    /// Parameter `u` follows `profile` and `v` runs across `[0, 1]`.
    pub fn extrude_curve(
        profile: &NurbsCurve,
        direction: [f64; 3],
        distance: f64,
    ) -> Result<Self, NurbsError> {
        let unit_dir = normalize3(direction, "extrude direction")?;
        if !distance.is_finite() || distance == 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "extrusion distance must be finite and non-zero, got {distance}"
            )));
        }
        let offset = scale3(unit_dir, distance);
        let src_ctrl = profile.control_points();
        let mut ctrl_pts = Vec::with_capacity(src_ctrl.len() * 2);
        for &pt in src_ctrl {
            ctrl_pts.push(pt);
            ctrl_pts.push([
                pt[0] + pt[3] * offset[0],
                pt[1] + pt[3] * offset[1],
                pt[2] + pt[3] * offset[2],
                pt[3],
            ]);
        }

        Self::new(
            profile.degree(),
            1,
            profile.knots().to_vec(),
            vec![0.0, 0.0, 1.0, 1.0],
            profile.num_control_points(),
            2,
            ctrl_pts,
        )
    }

    /// Revolves `profile` around `(axis_origin, axis_dir)` by `sweep` radians.
    ///
    /// Parameter `u` follows `profile` and `v` runs across `[0, 1]` using 1 to 4 quadratic arcs.
    /// Control points on the axis (`r == 0`, such as sphere poles) keep finite positive weights
    /// without singular radial normalization.
    pub fn revolve_curve(
        profile: &NurbsCurve,
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        sweep: f64,
    ) -> Result<Self, NurbsError> {
        check_finite3(axis_origin, "axis_origin")?;
        let axis_unit = normalize3(axis_dir, "axis_dir")?;
        let (narcs, dtheta, wm, knots_v) = quadratic_arc_layout(sweep)?;

        let num_u = profile.num_control_points();
        let num_v = 2 * narcs + 1;
        let mut ctrl_pts = Vec::with_capacity(num_u * num_v);

        let mut arc_angles = [(0.0, 0.0); 5];
        for (k, slot) in arc_angles.iter_mut().take(narcs + 1).enumerate() {
            let theta = (k as f64) * dtheta;
            *slot = (theta.cos(), theta.sin());
        }
        let mut mid_angles = [(0.0, 0.0); 4];
        for (k, slot) in mid_angles.iter_mut().take(narcs).enumerate() {
            let theta = ((k as f64) + 0.5) * dtheta;
            *slot = (theta.cos(), theta.sin());
        }

        let mut any_off_axis = false;
        for &[wx, wy, wz, w] in profile.control_points() {
            let p = [wx / w, wy / w, wz / w];
            let dp = sub3(p, axis_origin);
            let axis_proj = add3(axis_origin, scale3(axis_unit, dot3(dp, axis_unit)));
            let radial = sub3(p, axis_proj);
            let r = norm3(radial);

            if r <= POLE_RADIAL_TOL * (1.0 + norm3(dp)) {
                for col in 0..num_v {
                    let weight = if col.is_multiple_of(2) { w } else { w * wm };
                    ctrl_pts.push([
                        axis_proj[0] * weight,
                        axis_proj[1] * weight,
                        axis_proj[2] * weight,
                        weight,
                    ]);
                }
                continue;
            }

            any_off_axis = true;
            let x_local = scale3(radial, 1.0 / r);
            let y_local = cross3(axis_unit, x_local);

            for (k, &(cos_k, sin_k)) in arc_angles.iter().take(narcs + 1).enumerate() {
                let dir_k = add3(scale3(x_local, cos_k), scale3(y_local, sin_k));
                let pt_k = add3(axis_proj, scale3(dir_k, r));
                ctrl_pts.push([pt_k[0] * w, pt_k[1] * w, pt_k[2] * w, w]);

                if let Some(&(cos_m, sin_m)) = mid_angles[..narcs.min(mid_angles.len())].get(k) {
                    let dir_m = add3(scale3(x_local, cos_m), scale3(y_local, sin_m));
                    let hw = w * wm;
                    let pt_m_h = add3(scale3(axis_proj, hw), scale3(dir_m, w * r));
                    ctrl_pts.push([pt_m_h[0], pt_m_h[1], pt_m_h[2], hw]);
                }
            }
        }

        if !any_off_axis {
            return Err(NurbsError::InvalidDefinition(
                "revolved profile lies entirely on the revolution axis".to_string(),
            ));
        }

        Self::new(
            profile.degree(),
            2,
            profile.knots().to_vec(),
            knots_v,
            num_u,
            num_v,
            ctrl_pts,
        )
    }

    fn find_uv_spans(&self, u: f64, v: f64) -> Result<(usize, usize), NurbsError> {
        let uspan = find_span_named(self.num_u, self.degree_u, u, &self.knots_u, "u")?;
        let vspan = find_span_named(self.num_v, self.degree_v, v, &self.knots_v, "v")?;
        Ok((uspan, vspan))
    }
}

#[inline]
fn add_scaled4(acc: &mut [f64; 4], s: f64, pt: [f64; 4]) {
    acc[0] += s * pt[0];
    acc[1] += s * pt[1];
    acc[2] += s * pt[2];
    acc[3] += s * pt[3];
}

fn unit_normal_from_tangents(
    su: [f64; 3],
    sv: [f64; 3],
    u: f64,
    v: f64,
) -> Result<([f64; 3], f64, f64, f64), NurbsError> {
    let cross = cross3(su, sv);
    let len = norm3(cross);
    let e = norm_sq3(su);
    let g = norm_sq3(sv);
    let ref_scale = e.max(g);
    if !len.is_finite() || len == 0.0 || len <= NORMAL_DEGEN_TOL * ref_scale {
        return Err(NurbsError::InvalidDefinition(format!(
            "degenerate zero-norm surface normal at ({u}, {v})"
        )));
    }
    Ok((scale3(cross, 1.0 / len), len, e, g))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use super::NurbsSurface;
    use crate::curve::{NurbsCurve, dot3, norm3, scale3, sub3};
    use crate::error::NurbsError;

    #[test]
    fn revolved_sphere_has_exact_radius_normals_and_pole_rejection() -> Result<(), NurbsError> {
        let center = [1.0, -0.5, 2.0];
        let radius = 2.5;
        let meridian = NurbsCurve::circle_arc(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            -FRAC_PI_2,
            PI,
        )?;
        let sphere = NurbsSurface::revolve_curve(&meridian, center, [0.0, 0.0, 1.0], TAU)?;

        for iu in 1..12 {
            let u = (iu as f64) / 12.0;
            for iv in 0..=16 {
                let v = (iv as f64) / 16.0;
                let p = sphere.eval(u, v)?;
                let radial = sub3(p, center);
                assert!((norm3(radial) - radius).abs() < 1e-13);

                let n = sphere.normal(u, v)?;
                assert!((norm3(n) - 1.0).abs() < 1e-13);
                // Sphere normal is radial (up to orientation sign).
                let expected_dir = scale3(radial, 1.0 / radius);
                assert!(dot3(n, expected_dir).abs() > 1.0 - 1e-13);
            }
        }

        // Exact south and north poles on revolution axis.
        assert!(norm3(sub3(sphere.eval(0.0, 0.35)?, [1.0, -0.5, 2.0 - radius])) < 1e-13);
        assert!(norm3(sub3(sphere.eval(1.0, 0.72)?, [1.0, -0.5, 2.0 + radius])) < 1e-13);
        assert!(matches!(
            sphere.normal(0.0, 0.35),
            Err(NurbsError::InvalidDefinition(_))
        ));
        assert!(matches!(
            sphere.normal(1.0, 0.72),
            Err(NurbsError::InvalidDefinition(_))
        ));

        // Profile lying entirely on revolution axis must be rejected.
        let axis_seg = NurbsCurve::from_cartesian_weights(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            &[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            &[1.0, 1.0],
        )?;
        assert!(
            NurbsSurface::revolve_curve(&axis_seg, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU).is_err()
        );
        Ok(())
    }

    #[test]
    fn extruded_cylinder_bilinear_patch_and_derivatives() -> Result<(), NurbsError> {
        let radius = 1.75;
        let circle = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            radius,
            0.0,
            TAU,
        )?;
        let height = 4.0;
        let cyl = NurbsSurface::extrude_curve(&circle, [0.0, 0.0, 2.0], height)?;

        for iu in 0..=12 {
            let u = (iu as f64) / 12.0;
            for iv in 0..=4 {
                let v = (iv as f64) / 4.0;
                let ders = cyl.eval_derivatives(u, v, 2)?;
                let p = ders[0][0];
                assert!((p[0].hypot(p[1]) - radius).abs() < 1e-13);
                assert!((p[2] - v * height).abs() < 1e-13);
                assert!(norm3(sub3(ders[0][1], [0.0, 0.0, height])) < 1e-13);
                assert!(norm3(ders[0][2]) < 1e-13);
                assert!(norm3(ders[1][1]) < 1e-13);

                let n = cyl.normal(u, v)?;
                assert!((norm3(n) - 1.0).abs() < 1e-13);
                assert!(n[2].abs() < 1e-13);
            }
        }

        let patch = NurbsSurface::bilinear_patch(
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [2.0, 3.0, 4.0],
        )?;
        assert!(norm3(sub3(patch.eval(0.5, 0.5)?, [1.0, 1.5, 1.0])) < 1e-14);
        let pders = patch.eval_derivatives(0.5, 0.5, 2)?;
        // Mixed derivative d^2 S / du dv == p11 - p10 - p01 + p00 == (0, 0, 4).
        assert!(norm3(sub3(pders[1][1], [0.0, 0.0, 4.0])) < 1e-14);
        Ok(())
    }

    #[test]
    fn knot_insertion_uv_preserves_surface_geometry_and_derivatives() -> Result<(), NurbsError> {
        let meridian = NurbsCurve::circle_arc(
            [3.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            0.0,
            TAU,
        )?;
        let torus = NurbsSurface::revolve_curve(&meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;
        let refined = torus.insert_knot_u(0.31, 1)?.insert_knot_v(0.63, 2)?;
        assert_eq!(refined.num_u(), torus.num_u() + 1);
        assert_eq!(refined.num_v(), torus.num_v() + 2);

        for iu in 0..=10 {
            let u = (iu as f64) / 10.0;
            for iv in 0..=10 {
                let v = (iv as f64) / 10.0;
                let orig = torus.eval_derivatives(u, v, 1)?;
                let ref_d = refined.eval_derivatives(u, v, 1)?;
                assert!(norm3(sub3(orig[0][0], ref_d[0][0])) < 1e-13);
                assert!(norm3(sub3(orig[1][0], ref_d[1][0])) < 1e-13);
                assert!(norm3(sub3(orig[0][1], ref_d[0][1])) < 1e-13);
            }
        }
        assert!(matches!(
            torus.eval(0.5, 1.5),
            Err(NurbsError::ParameterOutOfDomain { param: "v", .. })
        ));
        Ok(())
    }

    #[test]
    fn isocurves_splits_subpatch_and_bounding_box_preserve_geometry() -> Result<(), NurbsError> {
        let meridian = NurbsCurve::circle_arc(
            [3.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.25,
            0.0,
            TAU,
        )?;
        let torus = NurbsSurface::revolve_curve(&meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;

        let u_iso_param = 0.37;
        let v_iso_param = 0.61;
        let iso_u = torus.isocurve_u(u_iso_param)?;
        let iso_v = torus.isocurve_v(v_iso_param)?;
        assert_eq!(iso_u.domain(), torus.domain_v());
        assert_eq!(iso_v.domain(), torus.domain_u());

        for i in 0..=20 {
            let t = (i as f64) / 20.0;
            let su = torus.eval(u_iso_param, t)?;
            let cu = iso_u.eval(t)?;
            assert!(norm3(sub3(su, cu)) < 1e-13);

            let sv = torus.eval(t, v_iso_param)?;
            let cv = iso_v.eval(t)?;
            assert!(norm3(sub3(sv, cv)) < 1e-13);
        }

        let (left_u, right_u) = torus.split_u(0.41)?;
        assert_eq!(left_u.domain_u(), (0.0, 0.41));
        assert_eq!(right_u.domain_u(), (0.41, 1.0));
        let (bot_v, top_v) = torus.split_v(0.58)?;
        assert_eq!(bot_v.domain_v(), (0.0, 0.58));
        assert_eq!(top_v.domain_v(), (0.58, 1.0));

        for i in 0..=10 {
            let frac = (i as f64) / 10.0;
            for j in 0..=10 {
                let v = (j as f64) / 10.0;
                let ul = 0.41 * frac;
                let ur = 0.41 + 0.59 * frac;
                assert!(norm3(sub3(torus.eval(ul, v)?, left_u.eval(ul, v)?)) < 1e-13);
                assert!(norm3(sub3(torus.eval(ur, v)?, right_u.eval(ur, v)?)) < 1e-13);

                let u = frac;
                let vb = 0.58 * (j as f64) / 10.0;
                let vt = 0.58 + 0.42 * (j as f64) / 10.0;
                assert!(norm3(sub3(torus.eval(u, vb)?, bot_v.eval(u, vb)?)) < 1e-13);
                assert!(norm3(sub3(torus.eval(u, vt)?, top_v.eval(u, vt)?)) < 1e-13);
            }
        }

        let patch = torus.subpatch(0.18, 0.67, 0.22, 0.81)?;
        assert_eq!(patch.domain_u(), (0.18, 0.67));
        assert_eq!(patch.domain_v(), (0.22, 0.81));
        for iu in 0..=10 {
            let u = 0.18 + (0.67 - 0.18) * ((iu as f64) / 10.0);
            for iv in 0..=10 {
                let v = 0.22 + (0.81 - 0.22) * ((iv as f64) / 10.0);
                assert!(norm3(sub3(torus.eval(u, v)?, patch.eval(u, v)?)) < 1e-13);
            }
        }

        let (bb_min, bb_max) = torus.bounding_box();
        for iu in 0..=16 {
            let u = (iu as f64) / 16.0;
            for iv in 0..=16 {
                let v = (iv as f64) / 16.0;
                let p = torus.eval(u, v)?;
                for d in 0..3 {
                    assert!(p[d] >= bb_min[d] - 1e-14 && p[d] <= bb_max[d] + 1e-14);
                }
            }
        }

        assert!(torus.isocurve_u(-0.1).is_err());
        assert!(torus.isocurve_v(1.1).is_err());
        assert!(torus.split_u(0.0).is_err());
        assert!(torus.split_v(1.0).is_err());
        assert!(torus.subpatch(0.6, 0.4, 0.1, 0.9).is_err());
        assert!(torus.subpatch(0.1, 0.9, 0.5, 0.5).is_err());
        Ok(())
    }

    #[test]
    fn principal_curvatures_match_sphere_cylinder_and_saddle() -> Result<(), NurbsError> {
        let radius = 2.5;
        let center = [0.5, -1.0, 1.5];
        let meridian = NurbsCurve::circle_arc(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            -FRAC_PI_2,
            PI,
        )?;
        let sphere_inward = NurbsSurface::revolve_curve(&meridian, center, [0.0, 0.0, 1.0], TAU)?;
        let expected_k = 1.0 / radius;

        for iu in 1..10 {
            let u = (iu as f64) / 10.0;
            for iv in 0..=12 {
                let v = (iv as f64) / 12.0;
                let (k1, k2) = sphere_inward.principal_curvatures(u, v)?;
                assert!((k1 - expected_k).abs() < 1e-10);
                assert!((k2 - expected_k).abs() < 1e-10);
            }
        }
        assert!(sphere_inward.principal_curvatures(0.0, 0.5).is_err());

        // Extruding along -Z points the normal inward so k1 = 1/R, k2 = 0.
        let cyl_r = 1.75;
        let circle = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            cyl_r,
            0.0,
            TAU,
        )?;
        let cyl_inward = NurbsSurface::extrude_curve(&circle, [0.0, 0.0, -1.0], 3.0)?;
        let cyl_outward = NurbsSurface::extrude_curve(&circle, [0.0, 0.0, 1.0], 3.0)?;
        for iu in 0..=12 {
            let u = (iu as f64) / 12.0;
            for iv in 0..=4 {
                let v = (iv as f64) / 4.0;
                let (k1, k2) = cyl_inward.principal_curvatures(u, v)?;
                assert!((k1 - 1.0 / cyl_r).abs() < 1e-10);
                assert!(k2.abs() < 1e-10);

                let (ok1, ok2) = cyl_outward.principal_curvatures(u, v)?;
                assert!(ok1.abs() < 1e-10);
                assert!((ok2 + 1.0 / cyl_r).abs() < 1e-10);
            }
        }

        // Exact biquadratic hyperbolic paraboloid z = x^2 - y^2 on [-1, 1]^2: at (0, 0), k1=2, k2=-2.
        // For quadratic Bernstein on [-1, 1], f(t) = t^2 has Bezier ordinates (1, -1, 1).
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let coords = [(-1.0, 1.0), (0.0, -1.0), (1.0, 1.0)];
        let mut pts = Vec::with_capacity(9);
        let wts = vec![1.0; 9];
        for &(x, zx) in &coords {
            for &(y, zy) in &coords {
                pts.push([x, y, zx - zy]);
            }
        }
        let saddle =
            NurbsSurface::from_cartesian_weights(2, 2, knots.clone(), knots, 3, 3, &pts, &wts)?;
        let (k1, k2) = saddle.principal_curvatures(0.5, 0.5)?;
        assert!((k1 - 2.0).abs() < 1e-12);
        assert!((k2 + 2.0).abs() < 1e-12);
        Ok(())
    }
}
