//! Global B-spline curve and surface interpolation (Piegl & Tiller Section 9.2, A9.1, A9.4).

use crate::basis::{basis_funs, ders_basis_funs, find_span};
use crate::curve::{
    CurveData, NurbsCurve, NurbsCurve2d, check_finite_arr, norm_arr, norm3, project_homogeneous,
    sub_arr, sub3,
};
use crate::error::NurbsError;
use crate::surface::NurbsSurface;

const PIVOT_TOL: f64 = 1e-14;

impl NurbsCurve {
    /// Interpolates a clamped 3D B-spline curve of `degree` passing through `points` (A9.1).
    ///
    /// Uses Lee's centripetal parameterization, knot averaging, and partial-pivoted Gaussian
    /// elimination.
    pub fn interpolate(points: &[[f64; 3]], degree: usize) -> Result<Self, NurbsError> {
        let data = interpolate_curve_pts::<3, 4>(points, degree)?;
        Self::new(degree, data.knots, data.ctrl_pts)
    }

    /// Interpolates a clamped 3D B-spline curve through `points` with optional prescribed first
    /// (`C'`) and second (`C''`) derivatives at the start (`u = 0`) and end (`u = 1`).
    ///
    /// Selects quintic degree (up to `min(5, num_ctrl - 1)`) when any second derivative is
    /// constrained, and cubic degree (up to `min(3, num_ctrl - 1)`) otherwise.
    pub fn interpolate_g2(
        points: &[[f64; 3]],
        start_d1: Option<[f64; 3]>,
        end_d1: Option<[f64; 3]>,
        start_d2: Option<[f64; 3]>,
        end_d2: Option<[f64; 3]>,
    ) -> Result<Self, NurbsError> {
        if points.len() < 2 {
            return Err(NurbsError::InvalidDefinition(format!(
                "G2 curve interpolation requires at least 2 points, got {}",
                points.len()
            )));
        }
        for &pt in points {
            check_finite_arr(pt, "G2 interpolation point")?;
        }
        if let Some(v) = start_d1 {
            check_finite_arr(v, "start_d1")?;
        }
        if let Some(v) = end_d1 {
            check_finite_arr(v, "end_d1")?;
        }
        if let Some(v) = start_d2 {
            check_finite_arr(v, "start_d2")?;
        }
        if let Some(v) = end_d2 {
            check_finite_arr(v, "end_d2")?;
        }

        let u_bar = centripetal_params(points)?;
        let (degree, knots, mut matrix) = build_g2_system(
            &u_bar,
            start_d1.is_some(),
            end_d1.is_some(),
            start_d2.is_some(),
            end_d2.is_some(),
        )?;
        let m = knots.len() - degree - 1;

        let mut rhs_vec = Vec::with_capacity(m);
        rhs_vec.extend_from_slice(points);
        if let Some(v) = start_d1 {
            rhs_vec.push(v);
        }
        if let Some(v) = start_d2 {
            rhs_vec.push(v);
        }
        if let Some(v) = end_d1 {
            rhs_vec.push(v);
        }
        if let Some(v) = end_d2 {
            rhs_vec.push(v);
        }

        let mut rhs = [rhs_vec];
        solve_linear_multi(&mut matrix, m, &mut rhs)?;

        let ctrl_pts = rhs[0].iter().map(|&p| [p[0], p[1], p[2], 1.0]).collect();
        Self::new(degree, knots, ctrl_pts)
    }
}

impl NurbsCurve2d {
    /// Interpolates a clamped 2D B-spline curve of `degree` passing through `points` (A9.1).
    ///
    /// Uses Lee's centripetal parameterization, knot averaging, and partial-pivoted Gaussian
    /// elimination.
    pub fn interpolate(points: &[[f64; 2]], degree: usize) -> Result<Self, NurbsError> {
        let data = interpolate_curve_pts::<2, 3>(points, degree)?;
        Self::new(degree, data.knots, data.ctrl_pts)
    }
}

impl NurbsSurface {
    /// Interpolates a clamped B-spline surface of degrees `(degree_u, degree_v)` passing
    /// through `grid` (`grid[i][j]` indexed `[u][v]`) via two-pass global interpolation (A9.4).
    pub fn interpolate(
        grid: &[Vec<[f64; 3]>],
        degree_u: usize,
        degree_v: usize,
    ) -> Result<Self, NurbsError> {
        if degree_u == 0 || degree_v == 0 {
            return Err(NurbsError::InvalidDefinition(
                "B-spline interpolation degrees must be at least 1".to_string(),
            ));
        }
        let num_u = grid.len();
        if num_u <= degree_u {
            return Err(NurbsError::InvalidDefinition(format!(
                "surface interpolation row count {num_u} must exceed degree_u {degree_u}"
            )));
        }
        let num_v = grid[0].len();
        if num_v <= degree_v {
            return Err(NurbsError::InvalidDefinition(format!(
                "surface interpolation column count {num_v} must exceed degree_v {degree_v}"
            )));
        }
        for (i, row) in grid.iter().enumerate() {
            if row.len() != num_v {
                return Err(NurbsError::InvalidDefinition(format!(
                    "surface grid row {i} has length {}, expected {num_v}",
                    row.len()
                )));
            }
            for &pt in row {
                check_finite_arr(pt, "surface interpolation grid point")?;
            }
        }

        let (u_bar, v_bar) = averaged_surface_params(grid, num_u, num_v)?;
        let knots_u = averaged_knots(&u_bar, degree_u);
        let knots_v = averaged_knots(&v_bar, degree_v);

        // Pass 1: interpolate every row along v using the shared v collocation matrix.
        let mut mat_v = build_collocation_matrix(&v_bar, &knots_v, degree_v)?;
        let mut rows_rhs: Vec<Vec<[f64; 3]>> = grid.to_vec();
        solve_linear_multi(&mut mat_v, num_v, &mut rows_rhs)?;

        // Pass 2: transpose intermediate points and interpolate every column along u.
        let mut cols_rhs: Vec<Vec<[f64; 3]>> = vec![Vec::with_capacity(num_u); num_v];
        for row in &rows_rhs {
            for (j, &pt) in row.iter().enumerate() {
                cols_rhs[j].push(pt);
            }
        }
        let mut mat_u = build_collocation_matrix(&u_bar, &knots_u, degree_u)?;
        solve_linear_multi(&mut mat_u, num_u, &mut cols_rhs)?;

        let mut ctrl_pts = Vec::with_capacity(num_u * num_v);
        for i in 0..num_u {
            for col in &cols_rhs {
                let pt = col[i];
                ctrl_pts.push([pt[0], pt[1], pt[2], 1.0]);
            }
        }

        Self::new(degree_u, degree_v, knots_u, knots_v, num_u, num_v, ctrl_pts)
    }

    /// Lofts (skins) a clamped NURBS surface through `sections` (`>= 2`) with optional first
    /// (`dS/dv`) and second (`d^2S/dv^2`) cross-derivative boundary profiles at `v = 0` and
    /// `v = 1`.
    ///
    /// Each derivative slice may have length `1` (broadcast uniformly across the entire boundary
    /// section) or match the compatible section control-point count `num_u`.
    pub fn interpolate_g2(
        sections: &[NurbsCurve],
        start_d1: Option<&[[f64; 3]]>,
        end_d1: Option<&[[f64; 3]]>,
        start_d2: Option<&[[f64; 3]]>,
        end_d2: Option<&[[f64; 3]]>,
    ) -> Result<Self, NurbsError> {
        if sections.len() < 2 {
            return Err(NurbsError::InvalidDefinition(format!(
                "G2 surface loft requires at least 2 sections, got {}",
                sections.len()
            )));
        }

        let compat = NurbsCurve::make_compatible(sections)?;
        let degree_u = compat[0].degree();
        let knots_u = compat[0].knots().to_vec();
        let num_u = compat[0].num_control_points();
        let num_sec = compat.len();

        let expand_deriv = |opt: Option<&[[f64; 3]]>,
                            label: &str|
         -> Result<Option<Vec<[f64; 3]>>, NurbsError> {
            let Some(slice) = opt else {
                return Ok(None);
            };
            for &v in slice {
                check_finite_arr(v, label)?;
            }
            if slice.len() == 1 {
                Ok(Some(vec![slice[0]; num_u]))
            } else if slice.len() == num_u {
                Ok(Some(slice.to_vec()))
            } else {
                Err(NurbsError::InvalidDefinition(format!(
                    "{label} length {} must be 1 or match compatible section control-point count {num_u}",
                    slice.len()
                )))
            }
        };

        let s_d1 = expand_deriv(start_d1, "start_d1")?;
        let e_d1 = expand_deriv(end_d1, "end_d1")?;
        let s_d2 = expand_deriv(start_d2, "start_d2")?;
        let e_d2 = expand_deriv(end_d2, "end_d2")?;

        // Compute averaged centripetal v parameters across Cartesian control-point columns.
        let mut v_sum = vec![0.0; num_sec];
        let mut valid_cols = 0usize;
        let mut segs = vec![0.0; num_sec - 1];
        for i in 0..num_u {
            let mut col_pts = Vec::with_capacity(num_sec);
            for sec in &compat {
                col_pts.push(project_homogeneous(sec.control_points()[i])?);
            }
            accumulate_centripetal_line(
                col_pts.into_iter(),
                &mut segs,
                &mut v_sum,
                &mut valid_cols,
            );
        }
        let v_bar = finalize_averaged_params(&v_sum, valid_cols, "loft section columns")?;

        let (degree_v, knots_v, mut mat_v) = build_g2_system(
            &v_bar,
            s_d1.is_some(),
            e_d1.is_some(),
            s_d2.is_some(),
            e_d2.is_some(),
        )?;
        let num_v = knots_v.len() - degree_v - 1;

        // Solve homogeneous 4D control-point columns along v. Setting dw/dv = 0 and d^2w/dv^2 = 0
        // with A_v = w_boundary * d1 and A_vv = w_boundary * d2 preserves exact Cartesian boundary
        // derivatives even on rational section curves.
        let mut cols_rhs: Vec<Vec<[f64; 4]>> = Vec::with_capacity(num_u);
        for i in 0..num_u {
            let mut col = Vec::with_capacity(num_v);
            for sec in &compat {
                col.push(sec.control_points()[i]);
            }
            let w0 = compat[0].control_points()[i][3];
            let w1 = compat[num_sec - 1].control_points()[i][3];
            if let Some(ref d1) = s_d1 {
                let v = d1[i];
                col.push([w0 * v[0], w0 * v[1], w0 * v[2], 0.0]);
            }
            if let Some(ref d2) = s_d2 {
                let v = d2[i];
                col.push([w0 * v[0], w0 * v[1], w0 * v[2], 0.0]);
            }
            if let Some(ref d1) = e_d1 {
                let v = d1[i];
                col.push([w1 * v[0], w1 * v[1], w1 * v[2], 0.0]);
            }
            if let Some(ref d2) = e_d2 {
                let v = d2[i];
                col.push([w1 * v[0], w1 * v[1], w1 * v[2], 0.0]);
            }
            cols_rhs.push(col);
        }

        solve_linear_multi(&mut mat_v, num_v, &mut cols_rhs)?;

        let mut ctrl_pts = Vec::with_capacity(num_u * num_v);
        for col in &cols_rhs {
            ctrl_pts.extend_from_slice(col);
        }

        Self::new(degree_u, degree_v, knots_u, knots_v, num_u, num_v, ctrl_pts)
    }
}

fn interpolate_curve_pts<const D: usize, const H: usize>(
    points: &[[f64; D]],
    degree: usize,
) -> Result<CurveData<H>, NurbsError> {
    debug_assert_eq!(H, D + 1);
    if degree == 0 {
        return Err(NurbsError::InvalidDefinition(
            "B-spline interpolation degree must be at least 1".to_string(),
        ));
    }
    if points.len() <= degree {
        return Err(NurbsError::InvalidDefinition(format!(
            "interpolation point count {} must exceed degree {degree}",
            points.len()
        )));
    }
    for &pt in points {
        check_finite_arr(pt, "interpolation point")?;
    }

    let u_bar = centripetal_params(points)?;
    let knots = averaged_knots(&u_bar, degree);
    let mut matrix = build_collocation_matrix(&u_bar, &knots, degree)?;
    let mut rhs = [points.to_vec()];
    solve_linear_multi(&mut matrix, points.len(), &mut rhs)?;

    let mut ctrl_pts = Vec::with_capacity(points.len());
    for pt in &rhs[0] {
        let mut h = [0.0; H];
        h[..D].copy_from_slice(&pt[..D]);
        h[D] = 1.0;
        ctrl_pts.push(h);
    }

    Ok(CurveData { knots, ctrl_pts })
}

fn centripetal_params<const D: usize>(points: &[[f64; D]]) -> Result<Vec<f64>, NurbsError> {
    let n = points.len() - 1;
    let mut segs = Vec::with_capacity(n);
    let mut total = 0.0;
    for pair in points.windows(2) {
        let len = norm_arr(sub_arr(pair[1], pair[0])).sqrt();
        if !len.is_finite() || len == 0.0 {
            return Err(NurbsError::InvalidDefinition(
                "consecutive interpolation points must be distinct and finite".to_string(),
            ));
        }
        segs.push(len);
        total += len;
    }
    if !total.is_finite() || total == 0.0 {
        return Err(NurbsError::InvalidDefinition(
            "interpolation points yield degenerate total chord length".to_string(),
        ));
    }

    let mut u_bar = vec![0.0; points.len()];
    u_bar[n] = 1.0;
    let mut acc = 0.0;
    for k in 1..n {
        acc += segs[k - 1];
        let u = acc / total;
        if u <= u_bar[k - 1] || u >= 1.0 {
            return Err(NurbsError::InvalidDefinition(
                "interpolation point spacing underflows floating-point parameter resolution"
                    .to_string(),
            ));
        }
        u_bar[k] = u;
    }
    Ok(u_bar)
}

fn averaged_surface_params(
    grid: &[Vec<[f64; 3]>],
    num_u: usize,
    num_v: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let mut u_sum = vec![0.0; num_u];
    let mut valid_cols = 0usize;
    let mut col_segs = vec![0.0; num_u - 1];
    for j in 0..num_v {
        accumulate_centripetal_line(
            grid.iter().map(|row| row[j]),
            &mut col_segs,
            &mut u_sum,
            &mut valid_cols,
        );
    }
    let u_bar = finalize_averaged_params(&u_sum, valid_cols, "surface interpolation columns")?;

    let mut v_sum = vec![0.0; num_v];
    let mut valid_rows = 0usize;
    let mut row_segs = vec![0.0; num_v - 1];
    for row in grid {
        accumulate_centripetal_line(
            row.iter().copied(),
            &mut row_segs,
            &mut v_sum,
            &mut valid_rows,
        );
    }
    let v_bar = finalize_averaged_params(&v_sum, valid_rows, "surface interpolation rows")?;

    Ok((u_bar, v_bar))
}

fn accumulate_centripetal_line(
    pts: impl Iterator<Item = [f64; 3]>,
    segs: &mut [f64],
    sums: &mut [f64],
    valid_count: &mut usize,
) {
    let mut iter = pts;
    let Some(mut prev) = iter.next() else {
        return;
    };
    let mut total = 0.0;
    for (seg, curr) in segs.iter_mut().zip(iter) {
        let d = norm3(sub3(curr, prev)).sqrt();
        *seg = d;
        total += d;
        prev = curr;
    }
    if total > 0.0 && total.is_finite() {
        *valid_count += 1;
        let mut acc = 0.0;
        for k in 1..(sums.len() - 1) {
            acc += segs[k - 1];
            sums[k] += acc / total;
        }
        sums[sums.len() - 1] += 1.0;
    }
}

fn finalize_averaged_params(
    sums: &[f64],
    valid_count: usize,
    label: &str,
) -> Result<Vec<f64>, NurbsError> {
    if valid_count == 0 {
        return Err(NurbsError::InvalidDefinition(format!(
            "all {label} are degenerate"
        )));
    }
    let n = sums.len();
    let mut params = vec![0.0; n];
    params[n - 1] = 1.0;
    let div = valid_count as f64;
    for k in 1..(n - 1) {
        let p = sums[k] / div;
        if p <= params[k - 1] || p >= 1.0 {
            return Err(NurbsError::InvalidDefinition(format!(
                "{label} yield degenerate parameterization"
            )));
        }
        params[k] = p;
    }
    Ok(params)
}

pub(crate) fn averaged_knots(u_bar: &[f64], degree: usize) -> Vec<f64> {
    let num_ctrl = u_bar.len();
    let num_knots = num_ctrl + degree + 1;
    let mut knots = vec![0.0; num_knots];
    knots[num_ctrl..].fill(1.0);
    let deg_f = degree as f64;
    for (offset, slot) in knots[(degree + 1)..num_ctrl].iter_mut().enumerate() {
        let j = offset + 1;
        let sum: f64 = u_bar[j..(j + degree)].iter().sum();
        *slot = sum / deg_f;
    }
    knots
}

pub(crate) fn build_collocation_matrix(
    u_bar: &[f64],
    knots: &[f64],
    degree: usize,
) -> Result<Vec<f64>, NurbsError> {
    let m = u_bar.len();
    let mut mat = vec![0.0; m * m];
    for (row, &u) in u_bar.iter().enumerate() {
        let span = find_span(m, degree, u, knots)?;
        let basis = basis_funs(span, u, degree, knots)?;
        let col_base = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[row * m + col_base + j] = val;
        }
    }
    Ok(mat)
}

pub(crate) fn solve_linear_multi<const D: usize>(
    a: &mut [f64],
    m: usize,
    rhs: &mut [Vec<[f64; D]>],
) -> Result<(), NurbsError> {
    for col in 0..m {
        let mut pivot_row = col;
        let mut max_abs = a[col * m + col].abs();
        for row in (col + 1)..m {
            let val = a[row * m + col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= PIVOT_TOL {
            return Err(NurbsError::InvalidDefinition(
                "singular B-spline interpolation linear system".to_string(),
            ));
        }
        if pivot_row != col {
            for k in col..m {
                a.swap(col * m + k, pivot_row * m + k);
            }
            for vec_rhs in rhs.iter_mut() {
                vec_rhs.swap(col, pivot_row);
            }
        }

        let pivot = a[col * m + col];
        for row in (col + 1)..m {
            let factor = a[row * m + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row * m + col] = 0.0;
            for k in (col + 1)..m {
                a[row * m + k] -= factor * a[col * m + k];
            }
            for vec_rhs in rhs.iter_mut() {
                let mut row_val = vec_rhs[row];
                let piv_val = vec_rhs[col];
                for d in 0..D {
                    row_val[d] -= factor * piv_val[d];
                }
                vec_rhs[row] = row_val;
            }
        }
    }

    for col in (0..m).rev() {
        let diag = a[col * m + col];
        for vec_rhs in rhs.iter_mut() {
            let mut sum = vec_rhs[col];
            for k in (col + 1)..m {
                let coeff = a[col * m + k];
                let x_k = vec_rhs[k];
                for d in 0..D {
                    sum[d] -= coeff * x_k[d];
                }
            }
            for slot in &mut sum {
                *slot /= diag;
            }
            vec_rhs[col] = sum;
        }
    }

    Ok(())
}

fn build_g2_system(
    u_bar: &[f64],
    has_start_d1: bool,
    has_end_d1: bool,
    has_start_d2: bool,
    has_end_d2: bool,
) -> Result<(usize, Vec<f64>, Vec<f64>), NurbsError> {
    let n_pts = u_bar.len();
    let n_start = usize::from(has_start_d1) + usize::from(has_start_d2);
    let n_end = usize::from(has_end_d1) + usize::from(has_end_d2);
    let m = n_pts + n_start + n_end;
    let max_deg = if has_start_d2 || has_end_d2 { 5 } else { 3 };
    let degree = max_deg.min(m - 1);

    // Augment parameter sequence with repeated boundary parameters for knot averaging.
    let mut t_aug = Vec::with_capacity(m);
    t_aug.resize(n_start, 0.0);
    t_aug.extend_from_slice(u_bar);
    t_aug.resize(m, 1.0);
    let knots = averaged_knots(&t_aug, degree);

    let mut mat = vec![0.0; m * m];
    for (row, &u) in u_bar.iter().enumerate() {
        let span = find_span(m, degree, u, &knots)?;
        let basis = basis_funs(span, u, degree, &knots)?;
        let col_base = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[row * m + col_base + j] = val;
        }
    }

    let mut next_row = n_pts;
    if has_start_d1 || has_start_d2 {
        let max_order = if has_start_d2 { 2 } else { 1 };
        let span = find_span(m, degree, 0.0, &knots)?;
        let ders = ders_basis_funs(span, 0.0, degree, max_order, &knots)?;
        let col_base = span - degree;
        if has_start_d1 {
            for (j, &val) in ders[1].iter().enumerate() {
                mat[next_row * m + col_base + j] = val;
            }
            next_row += 1;
        }
        if has_start_d2 {
            for (j, &val) in ders[2].iter().enumerate() {
                mat[next_row * m + col_base + j] = val;
            }
            next_row += 1;
        }
    }

    if has_end_d1 || has_end_d2 {
        let max_order = if has_end_d2 { 2 } else { 1 };
        let span = find_span(m, degree, 1.0, &knots)?;
        let ders = ders_basis_funs(span, 1.0, degree, max_order, &knots)?;
        let col_base = span - degree;
        if has_end_d1 {
            for (j, &val) in ders[1].iter().enumerate() {
                mat[next_row * m + col_base + j] = val;
            }
            next_row += 1;
        }
        if has_end_d2 {
            for (j, &val) in ders[2].iter().enumerate() {
                mat[next_row * m + col_base + j] = val;
            }
            let _ = next_row;
        }
    }

    Ok((degree, knots, mat))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::{averaged_surface_params, centripetal_params};
    use crate::curve::{NurbsCurve, NurbsCurve2d, norm3, sub3};
    use crate::error::NurbsError;
    use crate::surface::NurbsSurface;

    #[test]
    fn curve_interpolate_passes_through_all_points_for_degrees_1_to_3() -> Result<(), NurbsError> {
        let pts: Vec<[f64; 3]> = (0..9)
            .map(|i| {
                let t = (i as f64) / 8.0;
                let angle = 1.5 * TAU * t;
                [
                    (1.0 + 0.5 * t) * angle.cos(),
                    (1.0 + 0.5 * t) * angle.sin(),
                    2.0 * t + 0.3 * (3.0 * t).sin(),
                ]
            })
            .collect();
        let u_bar = centripetal_params(&pts)?;

        for degree in [1usize, 2, 3] {
            let curve = NurbsCurve::interpolate(&pts, degree)?;
            assert_eq!(curve.degree(), degree);
            assert_eq!(curve.num_control_points(), pts.len());
            assert_eq!(curve.domain(), (0.0, 1.0));

            for (&u, &expected) in u_bar.iter().zip(pts.iter()) {
                let evaluated = curve.eval(u)?;
                assert!(norm3(sub3(evaluated, expected)) < 1e-12);
                let (_, projected, dist) = curve.project_point(expected, 1e-13)?;
                assert!(dist < 1e-12);
                assert!(norm3(sub3(projected, expected)) < 1e-12);
            }
        }

        // Closed curve with identical first and last point must succeed.
        let closed_pts: Vec<[f64; 3]> = (0..=8)
            .map(|i| {
                let th = TAU * ((i as f64) / 8.0);
                [2.0 * th.cos(), 2.0 * th.sin(), 0.25 * (2.0 * th).sin()]
            })
            .collect();
        let closed = NurbsCurve::interpolate(&closed_pts, 3)?;
        assert!(norm3(sub3(closed.eval(0.0)?, closed.eval(1.0)?)) < 1e-12);

        // Invalid inputs
        assert!(NurbsCurve::interpolate(&pts, 0).is_err());
        assert!(NurbsCurve::interpolate(&pts[..3], 3).is_err());
        assert!(
            NurbsCurve::interpolate(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 2)
                .is_err()
        );
        assert!(NurbsCurve::interpolate(&[[0.0, f64::NAN, 0.0], [1.0, 0.0, 0.0]], 1).is_err());
        Ok(())
    }

    #[test]
    fn curve_2d_interpolate_passes_through_all_points() -> Result<(), NurbsError> {
        let pts: Vec<[f64; 2]> = (0..10)
            .map(|i| {
                let t = (i as f64) / 9.0;
                let ang = TAU * t * 0.85;
                [(1.2 + t) * ang.cos(), (0.8 + 0.6 * t) * ang.sin()]
            })
            .collect();
        let u_bar = centripetal_params(&pts)?;

        for degree in [1usize, 2, 3] {
            let curve = NurbsCurve2d::interpolate(&pts, degree)?;
            assert_eq!(curve.degree(), degree);
            assert_eq!(curve.num_control_points(), pts.len());

            for (&u, &expected) in u_bar.iter().zip(pts.iter()) {
                let eval_pt = curve.eval(u)?;
                assert!((eval_pt[0] - expected[0]).hypot(eval_pt[1] - expected[1]) < 1e-12);
                let (_, proj_pt, dist) = curve.project_point(expected, 1e-13)?;
                assert!(dist < 1e-12);
                assert!((proj_pt[0] - expected[0]).hypot(proj_pt[1] - expected[1]) < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn surface_interpolate_passes_through_grid_including_pinched_pole() -> Result<(), NurbsError> {
        let num_u = 6usize;
        let num_v = 7usize;
        let mut grid = Vec::with_capacity(num_u);
        for i in 0..num_u {
            let u = (i as f64) / ((num_u - 1) as f64);
            let mut row = Vec::with_capacity(num_v);
            for j in 0..num_v {
                let v = (j as f64) / ((num_v - 1) as f64);
                let x = 4.0 * (u - 0.5) + 0.15 * (TAU * v).sin();
                let y = 3.0 * (v - 0.5) + 0.1 * (TAU * u).cos();
                let z = 0.6 * (TAU * 0.5 * u).sin() * (TAU * 0.5 * v).cos() + 0.2 * u * v;
                row.push([x, y, z]);
            }
            grid.push(row);
        }

        let (u_bar, v_bar) = averaged_surface_params(&grid, num_u, num_v)?;
        let surf = NurbsSurface::interpolate(&grid, 3, 3)?;
        assert_eq!(surf.degree_u(), 3);
        assert_eq!(surf.degree_v(), 3);
        assert_eq!(surf.num_u(), num_u);
        assert_eq!(surf.num_v(), num_v);

        for (i, &u) in u_bar.iter().enumerate() {
            for (j, &v) in v_bar.iter().enumerate() {
                let target = grid[i][j];
                let eval_pt = surf.eval(u, v)?;
                assert!(norm3(sub3(eval_pt, target)) < 1e-12);
                let (_, _, proj_pt, dist) = surf.uv_project(target, 1e-13)?;
                assert!(dist < 1e-12);
                assert!(norm3(sub3(proj_pt, target)) < 1e-12);
            }
        }

        // Pinched pole row (i = 0 collapsed to single apex) with degree (2, 3).
        let mut cone_grid = Vec::with_capacity(5);
        for i in 0..5 {
            let r = (i as f64) / 4.0;
            let z = 2.0 * (1.0 - r);
            let mut row = Vec::with_capacity(6);
            for j in 0..6 {
                let ang = 0.7 * TAU * ((j as f64) / 5.0);
                row.push([r * ang.cos(), r * ang.sin(), z]);
            }
            cone_grid.push(row);
        }
        let (cu_bar, cv_bar) = averaged_surface_params(&cone_grid, 5, 6)?;
        let cone_surf = NurbsSurface::interpolate(&cone_grid, 2, 3)?;
        for (i, &u) in cu_bar.iter().enumerate() {
            for (j, &v) in cv_bar.iter().enumerate() {
                assert!(norm3(sub3(cone_surf.eval(u, v)?, cone_grid[i][j])) < 1e-12);
            }
        }

        // Reject ragged grids and invalid degrees.
        let mut ragged = grid.clone();
        ragged[2].pop();
        assert!(NurbsSurface::interpolate(&ragged, 3, 3).is_err());
        assert!(NurbsSurface::interpolate(&grid, 0, 3).is_err());
        assert!(NurbsSurface::interpolate(&grid[..3], 3, 3).is_err());
        Ok(())
    }

    #[test]
    fn curve_interpolate_g2_satisfies_prescribed_points_d1_and_d2() -> Result<(), NurbsError> {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.6, 0.2],
            [2.2, 0.4, 0.8],
            [3.5, -0.3, 1.1],
            [5.0, 0.2, 0.5],
        ];
        let start_d1 = [3.0, 2.5, 0.5];
        let end_d1 = [4.0, -1.5, -1.0];
        let start_d2 = [-1.0, 3.0, 2.0];
        let end_d2 = [2.0, -2.5, 1.5];

        let curve = NurbsCurve::interpolate_g2(
            &pts,
            Some(start_d1),
            Some(end_d1),
            Some(start_d2),
            Some(end_d2),
        )?;
        assert_eq!(curve.degree(), 5);
        assert_eq!(curve.domain(), (0.0, 1.0));

        let u_bar = centripetal_params(&pts)?;
        for (&u, &expected) in u_bar.iter().zip(pts.iter()) {
            assert!(norm3(sub3(curve.eval(u)?, expected)) < 1e-12);
        }

        let d_start = curve.eval_derivatives(0.0, 2)?;
        let d_end = curve.eval_derivatives(1.0, 2)?;
        assert!(norm3(sub3(d_start[0], pts[0])) < 1e-12);
        assert!(norm3(sub3(d_start[1], start_d1)) < 1e-10);
        assert!(norm3(sub3(d_start[2], start_d2)) < 1e-10);
        assert!(norm3(sub3(d_end[0], pts[4])) < 1e-12);
        assert!(norm3(sub3(d_end[1], end_d1)) < 1e-10);
        assert!(norm3(sub3(d_end[2], end_d2)) < 1e-10);

        // 2-point quintic Hermite curve with both d1 and d2 prescribed.
        let hermite = NurbsCurve::interpolate_g2(
            &[[0.0, 0.0, 0.0], [2.0, 1.0, -1.0]],
            Some([2.0, 0.0, 1.0]),
            Some([1.5, 2.0, 0.5]),
            Some([0.0, 4.0, -2.0]),
            Some([-3.0, 1.0, 2.0]),
        )?;
        assert_eq!(hermite.degree(), 5);
        let h0 = hermite.eval_derivatives(0.0, 2)?;
        let h1 = hermite.eval_derivatives(1.0, 2)?;
        assert!(norm3(sub3(h0[1], [2.0, 0.0, 1.0])) < 1e-11);
        assert!(norm3(sub3(h0[2], [0.0, 4.0, -2.0])) < 1e-11);
        assert!(norm3(sub3(h1[1], [1.5, 2.0, 0.5])) < 1e-11);
        assert!(norm3(sub3(h1[2], [-3.0, 1.0, 2.0])) < 1e-11);

        // Surface G2 loft of rational circles preserves exact boundary tangents and curvatures.
        let c0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            TAU,
        )?;
        let c1 = NurbsCurve::circle_arc(
            [0.0, 0.0, 4.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            TAU,
        )?;
        let loft = NurbsSurface::interpolate_g2(
            &[c0, c1],
            Some(&[[0.0, 0.0, 4.0]]),
            Some(&[[0.0, 0.0, 4.0]]),
            Some(&[[0.0, 0.0, 0.0]]),
            Some(&[[0.0, 0.0, 0.0]]),
        )?;
        for i in 0..=16 {
            let u = (i as f64) / 16.0;
            let d0 = loft.eval_derivatives(u, 0.0, 2)?;
            let d1 = loft.eval_derivatives(u, 1.0, 2)?;
            assert!(norm3(sub3(d0[0][1], [0.0, 0.0, 4.0])) < 1e-11);
            assert!(norm3(sub3(d0[0][2], [0.0, 0.0, 0.0])) < 1e-11);
            assert!(norm3(sub3(d1[0][1], [0.0, 0.0, 4.0])) < 1e-11);
            assert!(norm3(sub3(d1[0][2], [0.0, 0.0, 0.0])) < 1e-11);
            let mid = loft.eval(u, 0.5)?;
            assert!((mid[0].hypot(mid[1]) - 2.0).abs() < 1e-12);
            assert!((mid[2] - 2.0).abs() < 1e-12);
        }

        assert!(NurbsCurve::interpolate_g2(&[[0.0, 0.0, 0.0]], None, None, None, None).is_err());
        Ok(())
    }
}
