//! Rational B-spline (NURBS) surfaces: evaluation, normals, refinement, and constructors.

use crate::basis::{
    basis_funs, binomial_table, check_clamped_knots, check_domain_param, ders_basis_funs,
    find_span_named,
};
use crate::curve::{
    KNOT_MERGE_TOL, KnotInsertionPlan, NurbsCurve, add3, check_finite3, check_homogeneous_ctrl_pts,
    control_polygon_aabb, cross3, dot3, elevate_curve_degree, interior_knot_multiplicity,
    knot_multiplicity_at_span, merge_interior_knots, norm_sq3, norm3, normalize3,
    project_homogeneous, quadratic_arc_layout, scale3, split_clamped_knots, sub3, to_homogeneous,
};
use crate::error::NurbsError;
use crate::fit::{averaged_knots, build_collocation_matrix, solve_linear_multi};

const POLE_RADIAL_TOL: f64 = 1e-14;
const NORMAL_DEGEN_TOL: f64 = 1e-12;
const CORNER_MATCH_TOL: f64 = 1e-7;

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

    /// Elevates the surface polynomial degree along `u` by `times` without altering geometry.
    pub fn elevate_degree_u(&self, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            return Ok(self.clone());
        }
        let mut new_knots_u = Vec::new();
        let mut cols: Vec<Vec<[f64; 4]>> = Vec::with_capacity(self.num_v);
        let mut col_buf = vec![[0.0; 4]; self.num_u];
        for j in 0..self.num_v {
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = self.ctrl_pts[i * self.num_v + j];
            }
            let data = elevate_curve_degree(self.degree_u, &self.knots_u, &col_buf, times)?;
            if j == 0 {
                new_knots_u = data.knots;
            }
            cols.push(data.ctrl_pts);
        }
        let new_num_u = cols[0].len();
        let mut new_ctrl = Vec::with_capacity(new_num_u * self.num_v);
        for i in 0..new_num_u {
            for col in &cols {
                new_ctrl.push(col[i]);
            }
        }
        Self::new(
            self.degree_u + times,
            self.degree_v,
            new_knots_u,
            self.knots_v.clone(),
            new_num_u,
            self.num_v,
            new_ctrl,
        )
    }

    /// Elevates the surface polynomial degree along `v` by `times` without altering geometry.
    pub fn elevate_degree_v(&self, times: usize) -> Result<Self, NurbsError> {
        if times == 0 {
            return Ok(self.clone());
        }
        let mut new_knots_v = Vec::new();
        let mut new_ctrl = Vec::new();
        let mut new_num_v = 0usize;
        for i in 0..self.num_u {
            let row = &self.ctrl_pts[i * self.num_v..(i + 1) * self.num_v];
            let data = elevate_curve_degree(self.degree_v, &self.knots_v, row, times)?;
            if i == 0 {
                new_knots_v = data.knots;
                new_num_v = data.ctrl_pts.len();
                new_ctrl.reserve(self.num_u * new_num_v);
            }
            new_ctrl.extend_from_slice(&data.ctrl_pts);
        }
        Self::new(
            self.degree_u,
            self.degree_v + times,
            self.knots_u.clone(),
            new_knots_v,
            self.num_u,
            new_num_v,
            new_ctrl,
        )
    }

    /// Constructs an exact bilinearly blended Coons patch `S_u + S_v - S_bilinear` bounded by
    /// `u0 = S(u, 0)`, `u1 = S(u, 1)`, `v0 = S(0, v)`, and `v1 = S(1, v)`.
    ///
    /// Reparameterizes opposing pairs to `[0, 1]`, checks corner consistency, elevates and merges
    /// knot vectors, and combines the three tensor-product surfaces in homogeneous space.
    pub fn coons_patch(
        u0: &NurbsCurve,
        u1: &NurbsCurve,
        v0: &NurbsCurve,
        v1: &NurbsCurve,
    ) -> Result<Self, NurbsError> {
        let u_compat = NurbsCurve::make_compatible(&[u0.clone(), u1.clone()])?;
        let v_compat = NurbsCurve::make_compatible(&[v0.clone(), v1.clone()])?;
        let (cu0, cu1) = (&u_compat[0], &u_compat[1]);
        let (cv0, cv1) = (&v_compat[0], &v_compat[1]);

        let p00_u = cu0.eval(0.0)?;
        let p10_u = cu0.eval(1.0)?;
        let p01_u = cu1.eval(0.0)?;
        let p11_u = cu1.eval(1.0)?;

        let p00_v = cv0.eval(0.0)?;
        let p01_v = cv0.eval(1.0)?;
        let p10_v = cv1.eval(0.0)?;
        let p11_v = cv1.eval(1.0)?;

        let corners = [
            ("P00 (u0(0) vs v0(0))", p00_u, p00_v),
            ("P10 (u0(1) vs v1(0))", p10_u, p10_v),
            ("P01 (u1(0) vs v0(1))", p01_u, p01_v),
            ("P11 (u1(1) vs v1(1))", p11_u, p11_v),
        ];
        for (label, a, b) in corners {
            let err = norm3(sub3(a, b));
            if err > CORNER_MATCH_TOL {
                return Err(NurbsError::InvalidDefinition(format!(
                    "Coons patch corner mismatch at {label}: distance {err} exceeds tolerance {CORNER_MATCH_TOL}"
                )));
            }
        }

        let p00 = scale3(add3(p00_u, p00_v), 0.5);
        let p10 = scale3(add3(p10_u, p10_v), 0.5);
        let p01 = scale3(add3(p01_u, p01_v), 0.5);
        let p11 = scale3(add3(p11_u, p11_v), 0.5);

        // Normalize boundary curves so corner weights are unit when all corner weights match.
        let su = ruled_surface_u(cu0, cu1)?;
        let sv = ruled_surface_v(cv0, cv1)?;
        let sb = Self::bilinear_patch(p00, p10, p01, p11)?;

        combine_boolean_sum(&su, &sv, &sb)
    }

    /// Constructs an exact Gordon surface `S_u + S_v - T` interpolating a compatible network of
    /// `u_curves` (`>= 2`, running along `u`) and `v_curves` (`>= 2`, running along `v`).
    pub fn gordon_surface(
        u_curves: &[NurbsCurve],
        v_curves: &[NurbsCurve],
    ) -> Result<Self, NurbsError> {
        Self::gordon_surface_tolerant(u_curves, v_curves, CORNER_MATCH_TOL)
    }

    /// Constructs a Gordon surface `S_u + S_v - T` interpolating a network of `u_curves` (`>= 2`)
    /// and `v_curves` (`>= 2`), absorbing rail intersection gaps up to `rail_tol_mm` via smooth
    /// intersection blending.
    pub fn gordon_surface_tolerant(
        u_curves: &[NurbsCurve],
        v_curves: &[NurbsCurve],
        rail_tol_mm: f64,
    ) -> Result<Self, NurbsError> {
        if !rail_tol_mm.is_finite() || rail_tol_mm < 0.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "Gordon surface rail_tol_mm must be finite and non-negative, got {rail_tol_mm}"
            )));
        }
        let m = u_curves.len();
        let n = v_curves.len();
        if m < 2 || n < 2 {
            return Err(NurbsError::InvalidDefinition(format!(
                "Gordon surface requires at least 2 u-curves and 2 v-curves, got {m} and {n}"
            )));
        }

        let mut u_compat = NurbsCurve::make_compatible(u_curves)?;
        let mut v_compat = NurbsCurve::make_compatible(v_curves)?;

        // Determine network intersection parameters u_bar[0..n] and v_bar[0..m].
        let mut u_bar = vec![0.0; n];
        u_bar[n - 1] = 1.0;
        for l in 1..(n - 1) {
            let pt = v_compat[l].eval(0.0)?;
            let (u_proj, _, dist) = u_compat[0].project_point(pt, 1e-13)?;
            if dist > rail_tol_mm {
                return Err(NurbsError::InvalidDefinition(format!(
                    "Gordon v-curve {l} start does not intersect u-curve 0 (distance {dist} > {rail_tol_mm})"
                )));
            }
            u_bar[l] = u_proj;
        }
        for pair in u_bar.windows(2) {
            if pair[1] <= pair[0] + 1e-12 {
                return Err(NurbsError::InvalidDefinition(
                    "Gordon v-curves must intersect u-curves at strictly increasing u parameters"
                        .to_string(),
                ));
            }
        }

        let mut v_bar = vec![0.0; m];
        v_bar[m - 1] = 1.0;
        for k in 1..(m - 1) {
            let pt = u_compat[k].eval(0.0)?;
            let (v_proj, _, dist) = v_compat[0].project_point(pt, 1e-13)?;
            if dist > rail_tol_mm {
                return Err(NurbsError::InvalidDefinition(format!(
                    "Gordon u-curve {k} start does not intersect v-curve 0 (distance {dist} > {rail_tol_mm})"
                )));
            }
            v_bar[k] = v_proj;
        }
        for pair in v_bar.windows(2) {
            if pair[1] <= pair[0] + 1e-12 {
                return Err(NurbsError::InvalidDefinition(
                    "Gordon u-curves must intersect v-curves at strictly increasing v parameters"
                        .to_string(),
                ));
            }
        }

        // Check every (l, k) intersection against rail_tol_mm and build reconciled grid Q[l][k].
        let mut q_grid = vec![vec![[0.0; 3]; m]; n];
        let mut max_gap = 0.0_f64;
        for (l, &u_val) in u_bar.iter().enumerate() {
            for (k, &v_val) in v_bar.iter().enumerate() {
                let pu = u_compat[k].eval(u_val)?;
                let pv = v_compat[l].eval(v_val)?;
                let err = norm3(sub3(pu, pv));
                if err > rail_tol_mm {
                    return Err(NurbsError::InvalidDefinition(format!(
                        "Gordon curve network mismatch at intersection (u_idx={l}, v_idx={k}): distance {err} > {rail_tol_mm}"
                    )));
                }
                if err > max_gap {
                    max_gap = err;
                }
                q_grid[l][k] = scale3(add3(pu, pv), 0.5);
            }
        }

        let deg_v_skin = 3.min(m - 1);
        let deg_u_skin = 3.min(n - 1);
        let knots_v_skin = averaged_knots(&v_bar, deg_v_skin);
        let knots_u_skin = averaged_knots(&u_bar, deg_u_skin);

        // Smoothly absorb rail intersection gaps > CORNER_MATCH_TOL by adding an interpolating
        // correction B-spline to each u-curve and v-curve so both networks meet at q_grid[l][k].
        if max_gap > CORNER_MATCH_TOL {
            for k in 0..m {
                let mut deltas = Vec::with_capacity(n);
                for l in 0..n {
                    let pu = u_compat[k].eval(u_bar[l])?;
                    deltas.push(sub3(q_grid[l][k], pu));
                }
                u_compat[k] =
                    blend_curve_deltas(&u_compat[k], &u_bar, deg_u_skin, &knots_u_skin, &deltas)?;
            }
            for l in 0..n {
                let mut deltas = Vec::with_capacity(m);
                for k in 0..m {
                    let pv = v_compat[l].eval(v_bar[k])?;
                    deltas.push(sub3(q_grid[l][k], pv));
                }
                v_compat[l] =
                    blend_curve_deltas(&v_compat[l], &v_bar, deg_v_skin, &knots_v_skin, &deltas)?;
            }
            u_compat = NurbsCurve::make_compatible(&u_compat)?;
            v_compat = NurbsCurve::make_compatible(&v_compat)?;
        }

        // S_u: skin u_compat along v using v_bar and knots_v_skin.
        let su = skin_u_curves(&u_compat, &v_bar, deg_v_skin, &knots_v_skin)?;
        // S_v: skin v_compat along u using u_bar and knots_u_skin.
        let sv = skin_v_curves(&v_compat, &u_bar, deg_u_skin, &knots_u_skin)?;
        // T: tensor-product interpolation through q_grid using the exact same parameters and knots.
        let t_surf = interpolate_grid_with_knots(
            &q_grid,
            &u_bar,
            &v_bar,
            deg_u_skin,
            deg_v_skin,
            &knots_u_skin,
            &knots_v_skin,
        )?;

        combine_boolean_sum(&su, &sv, &t_surf)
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

/// Smoothly shifts `curve` by a B-spline correction interpolating `deltas` at `params`.
fn blend_curve_deltas(
    curve: &NurbsCurve,
    params: &[f64],
    deg: usize,
    knots: &[f64],
    deltas: &[[f64; 3]],
) -> Result<NurbsCurve, NurbsError> {
    let n = params.len();
    let mut mat = build_collocation_matrix(params, knots, deg)?;
    let mut rhs = [deltas.to_vec()];
    solve_linear_multi(&mut mat, n, &mut rhs)?;
    let delta_ctrl: Vec<[f64; 4]> = rhs[0].iter().map(|&d| [d[0], d[1], d[2], 1.0]).collect();
    let delta_curve = NurbsCurve::new(deg, knots.to_vec(), delta_ctrl)?;

    let compat = NurbsCurve::make_compatible(&[curve.clone(), delta_curve])?;
    let base = &compat[0];
    let corr = &compat[1];
    let mut ctrl = Vec::with_capacity(base.num_control_points());
    for (&pb, &pc) in base
        .control_points()
        .iter()
        .zip(corr.control_points().iter())
    {
        let w = pb[3];
        let d = project_homogeneous(pc)?;
        ctrl.push([pb[0] + w * d[0], pb[1] + w * d[1], pb[2] + w * d[2], w]);
    }
    NurbsCurve::new(base.degree(), base.knots().to_vec(), ctrl)
}

fn ruled_surface_u(u0: &NurbsCurve, u1: &NurbsCurve) -> Result<NurbsSurface, NurbsError> {
    let num_u = u0.num_control_points();
    let mut ctrl = Vec::with_capacity(num_u * 2);
    for (p0, p1) in u0.control_points().iter().zip(u1.control_points().iter()) {
        ctrl.push(*p0);
        ctrl.push(*p1);
    }
    NurbsSurface::new(
        u0.degree(),
        1,
        u0.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        num_u,
        2,
        ctrl,
    )
}

fn ruled_surface_v(v0: &NurbsCurve, v1: &NurbsCurve) -> Result<NurbsSurface, NurbsError> {
    let num_v = v0.num_control_points();
    let mut ctrl = Vec::with_capacity(2 * num_v);
    ctrl.extend_from_slice(v0.control_points());
    ctrl.extend_from_slice(v1.control_points());
    NurbsSurface::new(
        1,
        v0.degree(),
        vec![0.0, 0.0, 1.0, 1.0],
        v0.knots().to_vec(),
        2,
        num_v,
        ctrl,
    )
}

fn skin_u_curves(
    u_compat: &[NurbsCurve],
    v_bar: &[f64],
    deg_v: usize,
    knots_v: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    let num_u = u_compat[0].num_control_points();
    let num_v = u_compat.len();
    let mut mat_v = build_collocation_matrix(v_bar, knots_v, deg_v)?;
    let mut cols: Vec<Vec<[f64; 4]>> = Vec::with_capacity(num_u);
    for i in 0..num_u {
        let mut col = Vec::with_capacity(num_v);
        for c in u_compat {
            col.push(c.control_points()[i]);
        }
        cols.push(col);
    }
    solve_linear_multi(&mut mat_v, num_v, &mut cols)?;
    let mut ctrl = Vec::with_capacity(num_u * num_v);
    for col in &cols {
        ctrl.extend_from_slice(col);
    }
    NurbsSurface::new(
        u_compat[0].degree(),
        deg_v,
        u_compat[0].knots().to_vec(),
        knots_v.to_vec(),
        num_u,
        num_v,
        ctrl,
    )
}

fn skin_v_curves(
    v_compat: &[NurbsCurve],
    u_bar: &[f64],
    deg_u: usize,
    knots_u: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    let num_u = v_compat.len();
    let num_v = v_compat[0].num_control_points();
    let mut mat_u = build_collocation_matrix(u_bar, knots_u, deg_u)?;
    let mut cols: Vec<Vec<[f64; 4]>> = Vec::with_capacity(num_v);
    for j in 0..num_v {
        let mut col = Vec::with_capacity(num_u);
        for c in v_compat {
            col.push(c.control_points()[j]);
        }
        cols.push(col);
    }
    solve_linear_multi(&mut mat_u, num_u, &mut cols)?;
    let mut ctrl = Vec::with_capacity(num_u * num_v);
    for i in 0..num_u {
        for col in &cols {
            ctrl.push(col[i]);
        }
    }
    NurbsSurface::new(
        deg_u,
        v_compat[0].degree(),
        knots_u.to_vec(),
        v_compat[0].knots().to_vec(),
        num_u,
        num_v,
        ctrl,
    )
}

fn interpolate_grid_with_knots(
    grid: &[Vec<[f64; 3]>],
    u_bar: &[f64],
    v_bar: &[f64],
    deg_u: usize,
    deg_v: usize,
    knots_u: &[f64],
    knots_v: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    let num_u = grid.len();
    let num_v = grid[0].len();
    let mut mat_v = build_collocation_matrix(v_bar, knots_v, deg_v)?;
    let mut rows_rhs = grid.to_vec();
    solve_linear_multi(&mut mat_v, num_v, &mut rows_rhs)?;

    let mut cols_rhs: Vec<Vec<[f64; 3]>> = vec![Vec::with_capacity(num_u); num_v];
    for row in &rows_rhs {
        for (j, &pt) in row.iter().enumerate() {
            cols_rhs[j].push(pt);
        }
    }
    let mut mat_u = build_collocation_matrix(u_bar, knots_u, deg_u)?;
    solve_linear_multi(&mut mat_u, num_u, &mut cols_rhs)?;

    let mut ctrl = Vec::with_capacity(num_u * num_v);
    for i in 0..num_u {
        for col in &cols_rhs {
            let p = col[i];
            ctrl.push([p[0], p[1], p[2], 1.0]);
        }
    }
    NurbsSurface::new(
        deg_u,
        deg_v,
        knots_u.to_vec(),
        knots_v.to_vec(),
        num_u,
        num_v,
        ctrl,
    )
}

fn make_surfaces_compatible(surfaces: &[NurbsSurface]) -> Result<Vec<NurbsSurface>, NurbsError> {
    let max_du = surfaces
        .iter()
        .map(NurbsSurface::degree_u)
        .max()
        .unwrap_or(0);
    let max_dv = surfaces
        .iter()
        .map(NurbsSurface::degree_v)
        .max()
        .unwrap_or(0);

    let mut elevated = Vec::with_capacity(surfaces.len());
    for s in surfaces {
        let s_u = s.elevate_degree_u(max_du - s.degree_u())?;
        let s_uv = s_u.elevate_degree_v(max_dv - s_u.degree_v())?;
        elevated.push(s_uv);
    }

    let merged_u = merge_interior_knots(
        &elevated
            .iter()
            .map(|s| (s.knots_u(), s.degree_u(), s.num_u()))
            .collect::<Vec<_>>(),
    );
    let merged_v = merge_interior_knots(
        &elevated
            .iter()
            .map(|s| (s.knots_v(), s.degree_v(), s.num_v()))
            .collect::<Vec<_>>(),
    );

    let mut out = Vec::with_capacity(elevated.len());
    for mut s in elevated {
        snap_surface_interior_knots(&mut s, &merged_u, &merged_v)?;
        for &(u_val, target_mult) in &merged_u {
            let existing = interior_knot_multiplicity(s.knots_u(), s.degree_u(), s.num_u(), u_val);
            let needed = target_mult.saturating_sub(existing);
            if needed > 0 {
                s = s.insert_knot_u(u_val, needed)?;
            }
        }
        for &(v_val, target_mult) in &merged_v {
            let existing = interior_knot_multiplicity(s.knots_v(), s.degree_v(), s.num_v(), v_val);
            let needed = target_mult.saturating_sub(existing);
            if needed > 0 {
                s = s.insert_knot_v(v_val, needed)?;
            }
        }
        out.push(s);
    }
    Ok(out)
}

fn snap_surface_interior_knots(
    s: &mut NurbsSurface,
    merged_u: &[(f64, usize)],
    merged_v: &[(f64, usize)],
) -> Result<(), NurbsError> {
    let mut ku = s.knots_u().to_vec();
    let du = s.degree_u();
    let nu = s.num_u();
    for slot in &mut ku[(du + 1)..nu] {
        if let Some(&(m_val, _)) = merged_u
            .iter()
            .find(|&&(val, _)| (*slot - val).abs() <= KNOT_MERGE_TOL)
        {
            *slot = m_val;
        }
    }
    let mut kv = s.knots_v().to_vec();
    let dv = s.degree_v();
    let nv = s.num_v();
    for slot in &mut kv[(dv + 1)..nv] {
        if let Some(&(m_val, _)) = merged_v
            .iter()
            .find(|&&(val, _)| (*slot - val).abs() <= KNOT_MERGE_TOL)
        {
            *slot = m_val;
        }
    }
    *s = NurbsSurface::new(du, dv, ku, kv, nu, nv, s.control_points().to_vec())?;
    Ok(())
}

fn combine_boolean_sum(
    su: &NurbsSurface,
    sv: &NurbsSurface,
    st: &NurbsSurface,
) -> Result<NurbsSurface, NurbsError> {
    let compat = make_surfaces_compatible(&[su.clone(), sv.clone(), st.clone()])?;
    let (a, b, c) = (&compat[0], &compat[1], &compat[2]);
    let mut ctrl = Vec::with_capacity(a.control_points().len());
    for ((&pa, &pb), &pc) in a
        .control_points()
        .iter()
        .zip(b.control_points().iter())
        .zip(c.control_points().iter())
    {
        ctrl.push([
            pa[0] + pb[0] - pc[0],
            pa[1] + pb[1] - pc[1],
            pa[2] + pb[2] - pc[2],
            pa[3] + pb[3] - pc[3],
        ]);
    }
    NurbsSurface::new(
        a.degree_u(),
        a.degree_v(),
        a.knots_u().to_vec(),
        a.knots_v().to_vec(),
        a.num_u(),
        a.num_v(),
        ctrl,
    )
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

    #[test]
    fn coons_and_gordon_reproduce_saddle_cylinder_and_bicubic_to_1e12() -> Result<(), NurbsError> {
        let line_curve = |a: [f64; 3], b: [f64; 3]| -> Result<NurbsCurve, NurbsError> {
            NurbsCurve::from_cartesian_weights(1, vec![0.0, 0.0, 1.0, 1.0], &[a, b], &[1.0, 1.0])
        };

        // 1. Bilinear saddle z = x * y on [0, 1]^2.
        let s_u0 = line_curve([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
        let s_u1 = line_curve([0.0, 1.0, 0.0], [1.0, 1.0, 1.0])?;
        let s_v0 = line_curve([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
        let s_v1 = line_curve([1.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let coons_saddle = NurbsSurface::coons_patch(&s_u0, &s_u1, &s_v0, &s_v1)?;
        let gordon_saddle = NurbsSurface::gordon_surface(&[s_u0, s_u1], &[s_v0, s_v1])?;
        for surf in [&coons_saddle, &gordon_saddle] {
            for iu in 0..=8 {
                let u = (iu as f64) / 8.0;
                for iv in 0..=8 {
                    let v = (iv as f64) / 8.0;
                    let p = surf.eval(u, v)?;
                    assert!(norm3(sub3(p, [u, v, u * v])) < 1e-12);
                    let n = surf.normal(u, v)?;
                    let raw_n = [-v, -u, 1.0];
                    let exp_n = scale3(raw_n, 1.0 / norm3(raw_n));
                    assert!(norm3(sub3(n, exp_n)) < 1e-12);
                }
            }
        }

        // 2. Cylinder arc patch (radius R = 2.0, height H = 3.0, quarter circle).
        let r = 2.0;
        let h = 3.0;
        let c_u0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            FRAC_PI_2,
        )?;
        let c_u1 = NurbsCurve::circle_arc(
            [0.0, 0.0, h],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            FRAC_PI_2,
        )?;
        let c_v0 = line_curve([r, 0.0, 0.0], [r, 0.0, h])?;
        let c_v1 = line_curve([0.0, r, 0.0], [0.0, r, h])?;
        let coons_cyl = NurbsSurface::coons_patch(&c_u0, &c_u1, &c_v0, &c_v1)?;
        let gordon_cyl = NurbsSurface::gordon_surface(&[c_u0, c_u1], &[c_v0, c_v1])?;
        for surf in [&coons_cyl, &gordon_cyl] {
            for iu in 0..=10 {
                let u = (iu as f64) / 10.0;
                for iv in 0..=6 {
                    let v = (iv as f64) / 6.0;
                    let p = surf.eval(u, v)?;
                    assert!((p[0].hypot(p[1]) - r).abs() < 1e-12);
                    assert!((p[2] - h * v).abs() < 1e-12);
                    let n = surf.normal(u, v)?;
                    let radial = [p[0] / r, p[1] / r, 0.0];
                    assert!(norm3(sub3(n, radial)) < 1e-12);
                }
            }
        }

        // 3. Bicubic polynomial z = x^3 - y^3 on [0, 1]^2 (exact for Coons & 4x4 Gordon).
        // Cubic Bernstein control values for t^3 on [0, 1] are [0, 0, 0, 1], and for t are [0, 1/3, 2/3, 1].
        let cubic_knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let u_cubic = |y: f64| -> Result<NurbsCurve, NurbsError> {
            let y3 = y * y * y;
            NurbsCurve::from_cartesian_weights(
                3,
                cubic_knots.clone(),
                &[
                    [0.0, y, -y3],
                    [1.0 / 3.0, y, -y3],
                    [2.0 / 3.0, y, -y3],
                    [1.0, y, 1.0 - y3],
                ],
                &[1.0, 1.0, 1.0, 1.0],
            )
        };
        let v_cubic = |x: f64| -> Result<NurbsCurve, NurbsError> {
            let x3 = x * x * x;
            NurbsCurve::from_cartesian_weights(
                3,
                cubic_knots.clone(),
                &[
                    [x, 0.0, x3],
                    [x, 1.0 / 3.0, x3],
                    [x, 2.0 / 3.0, x3],
                    [x, 1.0, x3 - 1.0],
                ],
                &[1.0, 1.0, 1.0, 1.0],
            )
        };

        let coons_cubic = NurbsSurface::coons_patch(
            &u_cubic(0.0)?,
            &u_cubic(1.0)?,
            &v_cubic(0.0)?,
            &v_cubic(1.0)?,
        )?;
        let gordon_cubic = NurbsSurface::gordon_surface(
            &[
                u_cubic(0.0)?,
                u_cubic(1.0 / 3.0)?,
                u_cubic(2.0 / 3.0)?,
                u_cubic(1.0)?,
            ],
            &[
                v_cubic(0.0)?,
                v_cubic(1.0 / 3.0)?,
                v_cubic(2.0 / 3.0)?,
                v_cubic(1.0)?,
            ],
        )?;
        for surf in [&coons_cubic, &gordon_cubic] {
            for iu in 0..=10 {
                let x = (iu as f64) / 10.0;
                for iv in 0..=10 {
                    let y = (iv as f64) / 10.0;
                    let p = surf.eval(x, y)?;
                    let expected_p = [x, y, x * x * x - y * y * y];
                    assert!(norm3(sub3(p, expected_p)) < 1e-12);
                    let n = surf.normal(x, y)?;
                    let raw_n = [-3.0 * x * x, 3.0 * y * y, 1.0];
                    let exp_n = scale3(raw_n, 1.0 / norm3(raw_n));
                    assert!(norm3(sub3(n, exp_n)) < 1e-12);
                }
            }
        }

        // Corner mismatch rejection.
        let bad_v1 = line_curve([1.0, 0.0, 0.5], [1.0, 1.0, 1.0])?;
        assert!(
            NurbsSurface::coons_patch(
                &line_curve([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
                &line_curve([0.0, 1.0, 0.0], [1.0, 1.0, 1.0])?,
                &line_curve([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])?,
                &bad_v1,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn gordon_surface_tolerant_absorbs_radical_rail_gaps() -> Result<(), NurbsError> {
        let line_curve = |a: [f64; 3], b: [f64; 3]| -> Result<NurbsCurve, NurbsError> {
            NurbsCurve::from_cartesian_weights(1, vec![0.0, 0.0, 1.0, 1.0], &[a, b], &[1.0, 1.0])
        };
        let u0 = line_curve([0.0, 0.0, 0.0], [2.0, 0.0, 0.0])?;
        let u1 = line_curve([0.0, 2.0, 0.0], [2.0, 2.0, 0.5])?;
        // Introduce a 5e-3 mm intersection gap on v0/v1 (fails strict 1e-7, passes 1e-2).
        let v0 = line_curve([0.0, 0.0, 0.005], [0.0, 2.0, -0.003])?;
        let v1 = line_curve([2.0, 0.0, -0.004], [2.0, 2.0, 0.504])?;

        assert!(
            NurbsSurface::gordon_surface(&[u0.clone(), u1.clone()], &[v0.clone(), v1.clone()])
                .is_err()
        );
        let surf = NurbsSurface::gordon_surface_tolerant(&[u0, u1], &[v0, v1], 1e-2)?;
        assert!(norm3(sub3(surf.eval(0.0, 0.0)?, [0.0, 0.0, 0.0025])) < 1e-10);
        assert!(norm3(sub3(surf.eval(1.0, 1.0)?, [2.0, 2.0, 0.502])) < 1e-10);
        Ok(())
    }
}
