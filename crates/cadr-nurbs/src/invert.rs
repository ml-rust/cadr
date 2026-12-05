//! Point inversion and closest-point projection for NURBS curves and surfaces.

use crate::curve::{
    NurbsCurve, NurbsCurve2d, check_finite_arr, dot_arr, dot3, norm_arr, norm_sq_arr, norm_sq3,
    norm3, sub_arr, sub3,
};
use crate::error::NurbsError;
use crate::surface::NurbsSurface;

const MAX_NEWTON_ITERS: usize = 64;
const MAX_BACKTRACK_STEPS: usize = 32;
const MAX_CANDIDATES: usize = 4;
const ARMIJO_C1: f64 = 1e-4;

type SurfaceProjection = (f64, f64, [f64; 3], f64);

impl NurbsCurve {
    /// Projects `point` onto the 3D curve, returning `(u, closest_point, distance)`.
    ///
    /// Samples across every knot span (`max(2 * num_control_points, 16)` samples total) and
    /// refines top local-minimum candidates using domain-clamped damped Newton-Raphson with
    /// Armijo backtracking.
    pub fn project_point(
        &self,
        point: [f64; 3],
        tol: f64,
    ) -> Result<(f64, [f64; 3], f64), NurbsError> {
        project_point_curve(
            point,
            tol,
            self.knots(),
            self.degree(),
            self.num_control_points(),
            |u| self.eval(u),
            |u, max_deriv| self.eval_derivatives(u, max_deriv),
        )
    }
}

impl NurbsCurve2d {
    /// Projects `point` onto the 2D curve, returning `(u, closest_point, distance)`.
    ///
    /// Samples across every knot span (`max(2 * num_control_points, 16)` samples total) and
    /// refines top local-minimum candidates using domain-clamped damped Newton-Raphson with
    /// Armijo backtracking.
    pub fn project_point(
        &self,
        point: [f64; 2],
        tol: f64,
    ) -> Result<(f64, [f64; 2], f64), NurbsError> {
        project_point_curve(
            point,
            tol,
            self.knots(),
            self.degree(),
            self.num_control_points(),
            |u| self.eval(u),
            |u, max_deriv| self.eval_derivatives(u, max_deriv),
        )
    }
}

impl NurbsSurface {
    /// Projects `point` onto the surface, returning `(u, v, closest_point, distance)`.
    ///
    /// Performs a coarse 2D knot-span grid search followed by domain-clamped 2D damped
    /// Newton-Raphson on `0.5 * ||S(u, v) - P||^2` with Hessian regularization and Armijo
    /// backtracking.
    pub fn uv_project(
        &self,
        point: [f64; 3],
        tol: f64,
    ) -> Result<(f64, f64, [f64; 3], f64), NurbsError> {
        check_finite_arr(point, "point")?;
        check_tol(tol)?;

        let u_samples = sample_span_params(self.knots_u(), self.degree_u(), self.num_u());
        let v_samples = sample_span_params(self.knots_v(), self.degree_v(), self.num_v());
        let nu_s = u_samples.len();
        let nv_s = v_samples.len();

        let mut grid_pts = Vec::with_capacity(nu_s * nv_s);
        let mut grid_d2 = Vec::with_capacity(nu_s * nv_s);
        for &u in &u_samples {
            for &v in &v_samples {
                let pt = self.eval(u, v)?;
                let d2 = norm_sq3(sub3(pt, point));
                grid_pts.push(pt);
                grid_d2.push(d2);
            }
        }

        let candidates = select_grid_candidates_2d(&grid_d2, nu_s, nv_s);
        let Some(&first_idx) = candidates.first() else {
            return Err(NurbsError::InvalidDefinition(
                "surface projection found no sample candidates".to_string(),
            ));
        };
        let point_scale = 1.0 + norm3(point);
        let abs_tol = tol.max(1e-15 * point_scale);

        let mut best_u = u_samples[first_idx / nv_s];
        let mut best_v = v_samples[first_idx % nv_s];
        let mut best_pt = grid_pts[first_idx];
        let mut best_d2 = grid_d2[first_idx];

        for idx in candidates {
            let start_u = u_samples[idx / nv_s];
            let start_v = v_samples[idx % nv_s];
            let (cand_u, cand_v, cand_pt, cand_d2) = self.polish_uv_candidate(
                point,
                tol,
                abs_tol,
                start_u,
                start_v,
                grid_pts[idx],
                grid_d2[idx],
            )?;
            if cand_d2 < best_d2 {
                best_u = cand_u;
                best_v = cand_v;
                best_pt = cand_pt;
                best_d2 = cand_d2;
            }
            if best_d2.sqrt() <= 0.1 * abs_tol {
                break;
            }
        }

        Ok((best_u, best_v, best_pt, best_d2.sqrt()))
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_uv_candidate(
        &self,
        point: [f64; 3],
        tol: f64,
        abs_tol: f64,
        start_u: f64,
        start_v: f64,
        start_pt: [f64; 3],
        start_d2: f64,
    ) -> Result<(f64, f64, [f64; 3], f64), NurbsError> {
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let u_span = (u_max - u_min).max(1.0);
        let v_span = (v_max - v_min).max(1.0);

        let mut u = start_u;
        let mut v = start_v;
        let mut best_u = start_u;
        let mut best_v = start_v;
        let mut best_pt = start_pt;
        let mut best_d2 = start_d2;

        for _ in 0..MAX_NEWTON_ITERS {
            let ders = self.eval_derivatives(u, v, 2)?;
            let s0 = ders[0][0];
            let su = ders[1][0];
            let sv = ders[0][1];
            let r = sub3(s0, point);
            let d2 = norm_sq3(r);
            if d2 < best_d2 {
                best_u = u;
                best_v = v;
                best_pt = s0;
                best_d2 = d2;
            }

            let dist = d2.sqrt();
            if dist <= 0.1 * abs_tol {
                return Ok((u, v, s0, d2));
            }

            let gu = dot3(r, su);
            let gv = dot3(r, sv);
            let u_active = (u <= u_min && gu >= 0.0) || (u >= u_max && gu <= 0.0);
            let v_active = (v <= v_min && gv >= 0.0) || (v >= v_max && gv <= 0.0);
            if u_active && v_active {
                break;
            }

            let e = norm_sq3(su);
            let g_coef = norm_sq3(sv);
            let su_norm = e.sqrt();
            let sv_norm = g_coef.sqrt();
            let tang_ref = su_norm.max(sv_norm);

            let eff_gu = if u_active { 0.0 } else { gu };
            let eff_gv = if v_active { 0.0 } else { gv };
            let cos_u = if su_norm > 1e-14 * (1.0 + tang_ref) && dist > 0.0 {
                eff_gu.abs() / (dist * su_norm)
            } else {
                0.0
            };
            let cos_v = if sv_norm > 1e-14 * (1.0 + tang_ref) && dist > 0.0 {
                eff_gv.abs() / (dist * sv_norm)
            } else {
                0.0
            };

            let huu = e + dot3(r, ders[2][0]);
            let huv = dot3(su, sv) + dot3(r, ders[1][1]);
            let hvv = g_coef + dot3(r, ders[0][2]);
            let (step_u, step_v) = compute_uv_step(
                gu,
                gv,
                e,
                dot3(su, sv),
                g_coef,
                huu,
                huv,
                hvv,
                u_active,
                v_active,
            );

            if (cos_u <= tol
                && cos_v <= tol
                && step_u.abs() <= tol * u_span
                && step_v.abs() <= tol * v_span)
                || (step_u.abs() <= 1e-15 * u_span && step_v.abs() <= 1e-15 * v_span)
            {
                break;
            }

            let f = 0.5 * d2;
            let step_result = if let Some(accepted) = self.armijo_step_2d(
                point,
                u,
                v,
                f,
                gu,
                gv,
                step_u,
                step_v,
                (u_min, u_max),
                (v_min, v_max),
                MAX_BACKTRACK_STEPS,
            )? {
                Some(accepted)
            } else {
                // Box clamping can block a coupled 2D Newton direction; fall back to projected
                // steepest descent along active-free axes.
                let scale = (e + g_coef).max(1e-18);
                let sd_u = if u_active { 0.0 } else { -gu / scale };
                let sd_v = if v_active { 0.0 } else { -gv / scale };
                self.armijo_step_2d(
                    point,
                    u,
                    v,
                    f,
                    gu,
                    gv,
                    sd_u,
                    sd_v,
                    (u_min, u_max),
                    (v_min, v_max),
                    24,
                )?
            };
            let Some((next_u, next_v, next_pt, next_d2)) = step_result else {
                break;
            };
            u = next_u;
            v = next_v;
            if next_d2 < best_d2 {
                best_u = u;
                best_v = v;
                best_pt = next_pt;
                best_d2 = next_d2;
            }
        }

        Ok((best_u, best_v, best_pt, best_d2))
    }

    #[allow(clippy::too_many_arguments)]
    fn armijo_step_2d(
        &self,
        point: [f64; 3],
        u: f64,
        v: f64,
        f: f64,
        gu: f64,
        gv: f64,
        step_u: f64,
        step_v: f64,
        u_domain: (f64, f64),
        v_domain: (f64, f64),
        max_steps: usize,
    ) -> Result<Option<SurfaceProjection>, NurbsError> {
        let mut alpha = 1.0;
        for _ in 0..max_steps {
            let u_try = (u + alpha * step_u).clamp(u_domain.0, u_domain.1);
            let v_try = (v + alpha * step_v).clamp(v_domain.0, v_domain.1);
            let du = u_try - u;
            let dv = v_try - v;
            if du == 0.0 && dv == 0.0 {
                break;
            }
            let slope = gu * du + gv * dv;
            if slope < 0.0 {
                let pt_try = self.eval(u_try, v_try)?;
                let d2_try = norm_sq3(sub3(pt_try, point));
                if 0.5 * d2_try <= f + ARMIJO_C1 * slope {
                    return Ok(Some((u_try, v_try, pt_try, d2_try)));
                }
            }
            alpha *= 0.5;
        }
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_uv_step(
    gu: f64,
    gv: f64,
    e: f64,
    f_form: f64,
    g_coef: f64,
    huu: f64,
    huv: f64,
    hvv: f64,
    u_active: bool,
    v_active: bool,
) -> (f64, f64) {
    if u_active {
        let reg_v = 1e-12 * g_coef.max(1e-18);
        let hv = if hvv > reg_v { hvv } else { g_coef.max(1e-18) };
        return (0.0, -gv / hv);
    }
    if v_active {
        let reg_u = 1e-12 * e.max(1e-18);
        let hu = if huu > reg_u { huu } else { e.max(1e-18) };
        return (-gu / hu, 0.0);
    }

    let half_tr = 0.5 * (huu + hvv);
    let half_diff = 0.5 * (huu - hvv);
    let disc = half_diff.hypot(huv);
    let lam_min = half_tr - disc;
    let reg_floor = 1e-12 * (e + g_coef).max(1e-18);

    let (m00, m01, m11) = if lam_min > reg_floor {
        (huu, huv, hvv)
    } else {
        (e + reg_floor, f_form, g_coef + reg_floor)
    };

    let det = m00 * m11 - m01 * m01;
    if det > 0.0 && det.is_finite() {
        let du = -(m11 * gu - m01 * gv) / det;
        let dv = -(-m01 * gu + m00 * gv) / det;
        if gu * du + gv * dv < 0.0 {
            return (du, dv);
        }
    }

    let scale = (e + g_coef).max(1e-18);
    (-gu / scale, -gv / scale)
}

fn project_point_curve<const D: usize, F1, F2>(
    point: [f64; D],
    tol: f64,
    knots: &[f64],
    degree: usize,
    num_ctrl: usize,
    eval: F1,
    eval_ders: F2,
) -> Result<(f64, [f64; D], f64), NurbsError>
where
    F1: Fn(f64) -> Result<[f64; D], NurbsError>,
    F2: Fn(f64, usize) -> Result<Vec<[f64; D]>, NurbsError>,
{
    check_finite_arr(point, "point")?;
    check_tol(tol)?;

    let u_min = knots[degree];
    let u_max = knots[num_ctrl];
    let u_span = (u_max - u_min).max(1.0);
    let params = sample_span_params(knots, degree, num_ctrl);

    let mut pts = Vec::with_capacity(params.len());
    let mut dists_sq = Vec::with_capacity(params.len());
    for &u in &params {
        let pt = eval(u)?;
        let d2 = norm_sq_arr(sub_arr(pt, point));
        pts.push(pt);
        dists_sq.push(d2);
    }

    let candidates = select_grid_candidates_1d(&dists_sq);
    let Some(&first_idx) = candidates.first() else {
        return Err(NurbsError::InvalidDefinition(
            "curve projection found no sample candidates".to_string(),
        ));
    };
    let point_scale = 1.0 + norm_arr(point);
    let abs_tol = tol.max(1e-15 * point_scale);

    let mut best_u = params[first_idx];
    let mut best_pt = pts[first_idx];
    let mut best_d2 = dists_sq[first_idx];

    for idx in candidates {
        let mut u = params[idx];
        let mut cand_u = u;
        let mut cand_pt = pts[idx];
        let mut cand_d2 = dists_sq[idx];

        for _ in 0..MAX_NEWTON_ITERS {
            let ders = eval_ders(u, 2)?;
            let c0 = ders[0];
            let c1 = ders[1];
            let c2 = ders[2];
            let r = sub_arr(c0, point);
            let d2 = norm_sq_arr(r);
            if d2 < cand_d2 {
                cand_u = u;
                cand_pt = c0;
                cand_d2 = d2;
            }

            let dist = d2.sqrt();
            if dist <= 0.1 * abs_tol {
                cand_u = u;
                cand_pt = c0;
                cand_d2 = d2;
                break;
            }

            let g = dot_arr(r, c1);
            if (u <= u_min && g >= 0.0) || (u >= u_max && g <= 0.0) {
                break;
            }

            let d1_sq = norm_sq_arr(c1);
            let d1_norm = d1_sq.sqrt();
            if d1_norm <= 1e-15 * (1.0 + norm_arr(c0)) {
                break;
            }

            let cos_angle = g.abs() / (dist * d1_norm);
            let h = d1_sq + dot_arr(r, c2);
            let h_min = 1e-12 * d1_sq.max(1e-18);
            let denom = if h > h_min { h } else { d1_sq.max(1e-18) };
            let step = -g / denom;

            if (cos_angle <= tol && step.abs() <= tol * u_span) || step.abs() <= 1e-15 * u_span {
                break;
            }

            let f = 0.5 * d2;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..MAX_BACKTRACK_STEPS {
                let u_try = (u + alpha * step).clamp(u_min, u_max);
                let du = u_try - u;
                if du == 0.0 {
                    break;
                }
                let pt_try = eval(u_try)?;
                let d2_try = norm_sq_arr(sub_arr(pt_try, point));
                if 0.5 * d2_try <= f + ARMIJO_C1 * g * du {
                    u = u_try;
                    if d2_try < cand_d2 {
                        cand_u = u;
                        cand_pt = pt_try;
                        cand_d2 = d2_try;
                    }
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        if cand_d2 < best_d2 {
            best_u = cand_u;
            best_pt = cand_pt;
            best_d2 = cand_d2;
        }
        if best_d2.sqrt() <= 0.1 * abs_tol {
            break;
        }
    }

    Ok((best_u, best_pt, best_d2.sqrt()))
}

fn check_tol(tol: f64) -> Result<(), NurbsError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "projection tolerance must be finite and strictly positive, got {tol}"
        )));
    }
    Ok(())
}

fn sample_span_params(knots: &[f64], degree: usize, num_ctrl: usize) -> Vec<f64> {
    let u_min = knots[degree];
    let u_max = knots[num_ctrl];
    let span_count = (degree..num_ctrl)
        .filter(|&i| knots[i + 1] > knots[i])
        .count();

    let target = (2 * num_ctrl).max(16);
    let sub = target.div_ceil(span_count.max(1)).max(2);
    let mut params = Vec::with_capacity(1 + span_count * sub);
    params.push(u_min);
    for i in degree..num_ctrl {
        let a = knots[i];
        let b = knots[i + 1];
        if b > a {
            for s in 1..sub {
                params.push(a + (b - a) * ((s as f64) / (sub as f64)));
            }
            params.push(b);
        }
    }
    if let Some(last) = params.last_mut() {
        *last = u_max;
    }
    params
}

fn select_grid_candidates_1d(dists_sq: &[f64]) -> Vec<usize> {
    let m = dists_sq.len();
    if m == 0 {
        return Vec::new();
    }
    let mut minima = Vec::new();
    let mut best_idx = 0usize;

    for (k, &val) in dists_sq.iter().enumerate() {
        if val < dists_sq[best_idx] {
            best_idx = k;
        }
        let left_ok = k == 0 || val <= dists_sq[k - 1];
        let right_ok = k + 1 == m || val <= dists_sq[k + 1];
        if left_ok && right_ok {
            minima.push(k);
        }
    }
    finalize_candidates(minima, best_idx, dists_sq)
}

fn select_grid_candidates_2d(dists_sq: &[f64], nu: usize, nv: usize) -> Vec<usize> {
    let Some(expected) = nu.checked_mul(nv) else {
        return Vec::new();
    };
    if nu == 0 || nv == 0 || dists_sq.len() < expected {
        return Vec::new();
    }
    let mut minima = Vec::new();
    let mut best_idx = 0usize;

    for i in 0..nu {
        for j in 0..nv {
            let idx = i * nv + j;
            let val = dists_sq[idx];
            if val < dists_sq[best_idx] {
                best_idx = idx;
            }
            let mut is_min = true;
            let i_lo = i.saturating_sub(1);
            let i_hi = (i + 1).min(nu - 1);
            let j_lo = j.saturating_sub(1);
            let j_hi = (j + 1).min(nv - 1);
            for ni in i_lo..=i_hi {
                for nj in j_lo..=j_hi {
                    if (ni != i || nj != j) && val > dists_sq[ni * nv + nj] {
                        is_min = false;
                        break;
                    }
                }
                if !is_min {
                    break;
                }
            }
            if is_min {
                minima.push(idx);
            }
        }
    }

    finalize_candidates(minima, best_idx, dists_sq)
}

fn finalize_candidates(mut minima: Vec<usize>, best_idx: usize, dists_sq: &[f64]) -> Vec<usize> {
    if !minima.contains(&best_idx) {
        minima.push(best_idx);
    }
    minima.sort_by(|&a, &b| dists_sq[a].total_cmp(&dists_sq[b]));
    minima.truncate(MAX_CANDIDATES);
    minima
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use crate::curve::{NurbsCurve, NurbsCurve2d, add3, dot3, norm3, scale3, sub3};
    use crate::error::NurbsError;
    use crate::surface::NurbsSurface;

    #[test]
    fn curve_project_point_converges_on_circle_arc_and_boundaries() -> Result<(), NurbsError> {
        let center = [1.0, -2.0, 0.5];
        let radius = 2.75;
        let arc = NurbsCurve::circle_arc(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            radius,
            0.25,
            1.4 * PI,
        )?;

        for i in 0..=20 {
            let u_true = (i as f64) / 20.0;
            let p_on = arc.eval(u_true)?;
            let (u_proj, pt_proj, dist) = arc.project_point(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!(norm3(sub3(pt_proj, p_on)) < 1e-12);
            assert!(norm3(sub3(arc.eval(u_proj)?, pt_proj)) < 1e-14);
        }

        // Off-curve point radially outside the arc at u = 0.43.
        let p_mid = arc.eval(0.43)?;
        let radial = sub3(p_mid, center);
        let p_off = add3(center, scale3(radial, 1.8));
        let (u_proj, pt_proj, dist) = arc.project_point(p_off, 1e-13)?;
        assert!(norm3(sub3(pt_proj, p_mid)) < 1e-12);
        assert!((dist - 0.8 * radius).abs() < 1e-12);
        let tang = arc.eval_derivatives(u_proj, 1)?[1];
        assert!(dot3(sub3(pt_proj, p_off), tang).abs() < 1e-12);

        // Split curve (non-[0, 1] domain) and endpoint clamping.
        let (_, right) = arc.split(0.35)?;
        let p_right = right.eval(0.72)?;
        let (u_r, pt_r, dist_r) = right.project_point(p_right, 1e-13)?;
        assert!((u_r - 0.72).abs() < 1e-11);
        assert!(dist_r < 1e-12);
        assert!(norm3(sub3(pt_r, p_right)) < 1e-12);

        // Point extending past the start tangent clamps to u_min.
        let d_start = arc.eval_derivatives(0.0, 1)?;
        let past_start = sub3(d_start[0], scale3(d_start[1], 0.05));
        let (u_clamped, _, _) = arc.project_point(past_start, 1e-13)?;
        assert!(u_clamped < 1e-12);

        assert!(arc.project_point([f64::NAN, 0.0, 0.0], 1e-12).is_err());
        assert!(arc.project_point([0.0, 0.0, 0.0], 0.0).is_err());
        Ok(())
    }

    #[test]
    fn curve_2d_project_point_on_rational_arc() -> Result<(), NurbsError> {
        let w = (0.5 * FRAC_PI_2).cos();
        let r = 2.0;
        let qcircle = NurbsCurve2d::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[[r, 0.0], [r, r], [0.0, r]],
            &[1.0, w, 1.0],
        )?;

        for i in 0..=16 {
            let u_true = (i as f64) / 16.0;
            let p_on = qcircle.eval(u_true)?;
            let (u_proj, pt_proj, dist) = qcircle.project_point(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!((pt_proj[0] - p_on[0]).hypot(pt_proj[1] - p_on[1]) < 1e-12);
            assert!((u_proj - u_true).abs() < 1e-11);
        }

        let p_mid = qcircle.eval(0.5)?;
        let p_off = [2.0 * p_mid[0], 2.0 * p_mid[1]];
        let (_, pt_proj, dist) = qcircle.project_point(p_off, 1e-13)?;
        assert!((pt_proj[0] - p_mid[0]).hypot(pt_proj[1] - p_mid[1]) < 1e-12);
        assert!((dist - r).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn surface_uv_project_on_cylinder_sphere_torus_and_bicubic_patch() -> Result<(), NurbsError> {
        // 1. Extruded cylinder
        let circle = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.75,
            0.0,
            TAU,
        )?;
        let cyl = NurbsSurface::extrude_curve(&circle, [0.0, 0.0, 1.0], 4.0)?;
        for (u, v) in [(0.13, 0.25), (0.61, 0.78), (0.94, 0.5)] {
            let p_on = cyl.eval(u, v)?;
            let (up, vp, pt, dist) = cyl.uv_project(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!(norm3(sub3(pt, p_on)) < 1e-12);
            assert!(norm3(sub3(cyl.eval(up, vp)?, pt)) < 1e-14);
        }
        let p_cyl_off = [3.5, 0.0, 2.5];
        let (_, vp, pt, dist) = cyl.uv_project(p_cyl_off, 1e-13)?;
        assert!(norm3(sub3(pt, [1.75, 0.0, 2.5])) < 1e-12);
        assert!((dist - 1.75).abs() < 1e-12);
        assert!((vp - 2.5 / 4.0).abs() < 1e-12);

        // 2. Revolved sphere (including near-pole and pole)
        let center = [0.5, -1.0, 0.25];
        let radius = 2.25;
        let meridian = NurbsCurve::circle_arc(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            -FRAC_PI_2,
            PI,
        )?;
        let sphere = NurbsSurface::revolve_curve(&meridian, center, [0.0, 0.0, 1.0], TAU)?;
        for (u, v) in [(0.22, 0.17), (0.53, 0.69), (0.97, 0.41), (1.0, 0.3)] {
            let p_on = sphere.eval(u, v)?;
            let (_, _, pt, dist) = sphere.uv_project(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!(norm3(sub3(pt, p_on)) < 1e-12);
        }

        // 3. Revolved torus
        let torus_meridian = NurbsCurve::circle_arc(
            [3.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            0.0,
            TAU,
        )?;
        let torus =
            NurbsSurface::revolve_curve(&torus_meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;
        for (u, v) in [(0.18, 0.33), (0.47, 0.72), (0.83, 0.14)] {
            let p_on = torus.eval(u, v)?;
            let (_, _, pt, dist) = torus.uv_project(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!(norm3(sub3(pt, p_on)) < 1e-12);
        }

        // 4. Curved bicubic Bezier patch
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut pts = Vec::with_capacity(16);
        let wts = vec![1.0; 16];
        for i in 0..4 {
            let x = (i as f64) / 3.0;
            for j in 0..4 {
                let y = (j as f64) / 3.0;
                let z = 0.4 * (x * PI).sin() + 0.3 * (y * PI).sin() + 0.2 * x * y;
                pts.push([x * 3.0, y * 3.0, z]);
            }
        }
        let bicubic =
            NurbsSurface::from_cartesian_weights(3, 3, knots.clone(), knots, 4, 4, &pts, &wts)?;
        for (u, v) in [(0.23, 0.41), (0.58, 0.67), (0.88, 0.19)] {
            let p_on = bicubic.eval(u, v)?;
            let (up, vp, pt, dist) = bicubic.uv_project(p_on, 1e-13)?;
            assert!(dist < 1e-12);
            assert!(norm3(sub3(pt, p_on)) < 1e-12);
            assert!((up - u).abs() < 1e-11);
            assert!((vp - v).abs() < 1e-11);
        }

        // Off-patch point shifted along surface normal at (0.45, 0.55).
        let p0 = bicubic.eval(0.45, 0.55)?;
        let n0 = bicubic.normal(0.45, 0.55)?;
        let p_off = add3(p0, scale3(n0, 0.35));
        let (up, vp, pt, dist) = bicubic.uv_project(p_off, 1e-13)?;
        assert!(norm3(sub3(pt, p0)) < 1e-12);
        assert!((dist - 0.35).abs() < 1e-12);
        assert!((up - 0.45).abs() < 1e-11);
        assert!((vp - 0.55).abs() < 1e-11);

        assert!(
            bicubic
                .uv_project([f64::INFINITY, 0.0, 0.0], 1e-12)
                .is_err()
        );
        assert!(bicubic.uv_project([0.0, 0.0, 0.0], -1e-12).is_err());
        Ok(())
    }
}
