//! Rational B-spline (NURBS) surfaces: evaluation, normals, refinement, and constructors.

use crate::basis::{
    basis_funs, binomial_table, check_clamped_knots, check_domain_param, ders_basis_funs,
    find_span_named,
};
use crate::curve::{
    KnotInsertionPlan, NurbsCurve, add3, check_finite3, check_homogeneous_ctrl_pts, cross3, dot3,
    norm_sq3, norm3, normalize3, project_homogeneous, quadratic_arc_layout, scale3, sub3,
    to_homogeneous,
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
                let pt = self.ctrl_pts[(u_base + k) * self.num_v + (v_base + l)];
                temp[0] += nu_val * pt[0];
                temp[1] += nu_val * pt[1];
                temp[2] += nu_val * pt[2];
                temp[3] += nu_val * pt[3];
            }
            sw[0] += nv_val * temp[0];
            sw[1] += nv_val * temp[1];
            sw[2] += nv_val * temp[2];
            sw[3] += nv_val * temp[3];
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
                    let pt = self.ctrl_pts[(u_base + r) * self.num_v + (v_base + s)];
                    acc[0] += nu_val * pt[0];
                    acc[1] += nu_val * pt[1];
                    acc[2] += nu_val * pt[2];
                    acc[3] += nu_val * pt[3];
                }
                *temp_slot = acc;
            }
            let dd = (max_deriv - k).min(dv);
            for l in 0..=dd {
                let mut acc = [0.0; 4];
                for (s, &nv_val) in nv[l].iter().enumerate() {
                    acc[0] += nv_val * temp[s][0];
                    acc[1] += nv_val * temp[s][1];
                    acc[2] += nv_val * temp[s][2];
                    acc[3] += nv_val * temp[s][3];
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
        let du = ders[1][0];
        let dv = ders[0][1];
        let cross = cross3(du, dv);
        let len = norm3(cross);
        let ref_scale = norm_sq3(du).max(norm_sq3(dv));
        if !len.is_finite() || len == 0.0 || len <= NORMAL_DEGEN_TOL * ref_scale {
            return Err(NurbsError::InvalidDefinition(format!(
                "degenerate zero-norm surface normal at ({u}, {v})"
            )));
        }
        Ok([cross[0] / len, cross[1] / len, cross[2] / len])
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

        let arc_angles: Vec<(f64, f64)> = (0..=narcs)
            .map(|k| {
                let theta = (k as f64) * dtheta;
                (theta.cos(), theta.sin())
            })
            .collect();
        let mid_angles: Vec<(f64, f64)> = (0..narcs)
            .map(|k| {
                let theta = ((k as f64) + 0.5) * dtheta;
                (theta.cos(), theta.sin())
            })
            .collect();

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

            for (k, &(cos_k, sin_k)) in arc_angles.iter().enumerate() {
                let dir_k = add3(scale3(x_local, cos_k), scale3(y_local, sin_k));
                let pt_k = add3(axis_proj, scale3(dir_k, r));
                ctrl_pts.push([pt_k[0] * w, pt_k[1] * w, pt_k[2] * w, w]);

                if let Some(&(cos_m, sin_m)) = mid_angles.get(k) {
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
}
