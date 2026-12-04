//! B-spline knot validation and Cox-de Boor basis evaluation (Piegl & Tiller A2.1-A2.3).

use crate::error::NurbsError;

/// Validates a clamped B-spline knot vector and returns its parameter domain `(u_min, u_max)`.
///
/// Enforces:
/// - `degree >= 1`
/// - `num_ctrl > degree`
/// - `knots.len() == num_ctrl + degree + 1`
/// - finite, non-decreasing knot values with `u_min < u_max`
/// - clamped endpoints of multiplicity exactly `degree + 1`
/// - interior knot multiplicity at most `degree`
pub fn check_clamped_knots(
    knots: &[f64],
    degree: usize,
    num_ctrl: usize,
) -> Result<(f64, f64), NurbsError> {
    if degree == 0 {
        return Err(NurbsError::InvalidDefinition(
            "B-spline degree must be at least 1".to_string(),
        ));
    }
    if num_ctrl <= degree {
        return Err(NurbsError::InvalidDefinition(format!(
            "control point count {num_ctrl} must exceed degree {degree}"
        )));
    }
    let expected_len = num_ctrl
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            NurbsError::InvalidDefinition("knot vector length overflows usize".to_string())
        })?;
    if knots.len() != expected_len {
        let got = knots.len();
        return Err(NurbsError::InvalidDefinition(format!(
            "expected {expected_len} knots for {num_ctrl} control points and degree {degree}, \
             got {got}"
        )));
    }

    for (idx, &k) in knots.iter().enumerate() {
        if !k.is_finite() {
            return Err(NurbsError::InvalidDefinition(format!(
                "knot[{idx}] is non-finite ({k})"
            )));
        }
    }
    for (idx, pair) in knots.windows(2).enumerate() {
        if pair[0] > pair[1] {
            return Err(NurbsError::InvalidDefinition(format!(
                "knots are non-monotonic at index {idx}: {} > {}",
                pair[0], pair[1]
            )));
        }
    }

    let u_min = knots[0];
    let u_max = knots[expected_len - 1];
    if u_min >= u_max {
        return Err(NurbsError::InvalidDefinition(format!(
            "degenerate knot domain [{u_min}, {u_max}]"
        )));
    }

    if knots[degree] != u_min || knots[degree + 1] <= u_min {
        return Err(NurbsError::InvalidDefinition(format!(
            "start knot {u_min} must be clamped with multiplicity {}",
            degree + 1
        )));
    }
    if knots[num_ctrl] != u_max || knots[num_ctrl - 1] >= u_max {
        return Err(NurbsError::InvalidDefinition(format!(
            "end knot {u_max} must be clamped with multiplicity {}",
            degree + 1
        )));
    }

    let mut run_len = 0usize;
    let mut prev_knot = f64::NAN;
    for &k in &knots[degree + 1..num_ctrl] {
        if k == prev_knot {
            run_len += 1;
        } else {
            prev_knot = k;
            run_len = 1;
        }
        if run_len > degree {
            return Err(NurbsError::InvalidDefinition(format!(
                "interior knot {k} multiplicity {run_len} exceeds degree {degree}"
            )));
        }
    }

    Ok((u_min, u_max))
}

/// Finds the knot span index `i` such that `u` lies in `[knots[i], knots[i + 1])`,
/// or `num_ctrl - 1` when `u == knots[num_ctrl]` (`u_max`).
///
/// Implements Piegl & Tiller, *The NURBS Book*, Algorithm A2.1.
pub fn find_span(
    num_ctrl: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<usize, NurbsError> {
    find_span_named(num_ctrl, degree, u, knots, "u")
}

/// Checks that `val` is finite and within `[min, max]`, returning `ParameterOutOfDomain` otherwise.
pub(crate) fn check_domain_param(
    val: f64,
    min: f64,
    max: f64,
    param: &'static str,
) -> Result<(), NurbsError> {
    if !val.is_finite() || val < min || val > max {
        return Err(NurbsError::ParameterOutOfDomain {
            param,
            value: val,
            min,
            max,
        });
    }
    Ok(())
}

/// Finds the knot span index `i` for parameter `u` labeled `param`.
pub(crate) fn find_span_named(
    num_ctrl: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    param: &'static str,
) -> Result<usize, NurbsError> {
    let expected_len = num_ctrl.checked_add(degree).and_then(|v| v.checked_add(1));
    if degree == 0 || num_ctrl <= degree || expected_len != Some(knots.len()) {
        return Err(NurbsError::InvalidDefinition(
            "invalid degree, control point count, or knot vector length for find_span".to_string(),
        ));
    }

    let u_min = knots[degree];
    let u_max = knots[num_ctrl];
    check_domain_param(u, u_min, u_max, param)?;
    if u_min >= u_max {
        return Err(NurbsError::InvalidDefinition(format!(
            "degenerate knot domain [{u_min}, {u_max}]"
        )));
    }

    if u == u_max {
        return Ok(num_ctrl - 1);
    }

    let mut low = degree;
    let mut high = num_ctrl;
    let mut mid = (low + high) / 2;
    for _ in 0..=knots.len() {
        if u >= knots[mid] && u < knots[mid + 1] {
            return Ok(mid);
        }
        if u < knots[mid] {
            high = mid;
        } else {
            low = mid;
        }
        let next_mid = (low + high) / 2;
        if next_mid == mid {
            break;
        }
        mid = next_mid;
    }

    Err(NurbsError::InvalidDefinition(
        "malformed knot vector prevented span binary search convergence".to_string(),
    ))
}

/// Evaluates the `degree + 1` non-zero B-spline basis functions at `u` in `span`.
///
/// Returns `[N_{span-degree, degree}(u), ..., N_{span, degree}(u)]`.
/// Implements Piegl & Tiller, *The NURBS Book*, Algorithm A2.2.
pub fn basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    let mut basis = vec![0.0; degree + 1];
    let mut left = vec![0.0; degree + 1];
    let mut right = vec![0.0; degree + 1];
    basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
    Ok(basis)
}

/// Evaluates the `degree + 1` non-zero B-spline basis functions into caller-provided buffers.
pub(crate) fn basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), NurbsError> {
    if !u.is_finite() {
        return Err(NurbsError::InvalidDefinition(format!(
            "basis parameter u is non-finite ({u})"
        )));
    }
    if span < degree
        || span
            .checked_add(degree)
            .is_none_or(|end| end >= knots.len())
    {
        return Err(NurbsError::InvalidDefinition(format!(
            "span {span} out of bounds for degree {degree} and {} knots",
            knots.len()
        )));
    }
    if basis.len() <= degree || left.len() <= degree || right.len() <= degree {
        return Err(NurbsError::InvalidDefinition(format!(
            "basis scratch buffer smaller than degree + 1 ({})",
            degree + 1
        )));
    }

    basis[0] = 1.0;

    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom == 0.0 { 0.0 } else { basis[r] / denom };
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }

    Ok(())
}

/// Evaluates B-spline basis functions and derivatives up to order `max_deriv` at `u` in `span`.
///
/// Returns `ders[k][j]` for `0 <= k <= max_deriv` and `0 <= j <= degree`, giving the `k`-th
/// derivative of `N_{span - degree + j, degree}(u)`.
/// Implements Piegl & Tiller, *The NURBS Book*, Algorithm A2.3.
pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    max_deriv: usize,
    knots: &[f64],
) -> Result<Vec<Vec<f64>>, NurbsError> {
    if !u.is_finite() {
        return Err(NurbsError::InvalidDefinition(format!(
            "basis parameter u is non-finite ({u})"
        )));
    }
    if span < degree
        || span
            .checked_add(degree)
            .is_none_or(|end| end >= knots.len())
    {
        return Err(NurbsError::InvalidDefinition(format!(
            "span {span} out of bounds for degree {degree} and {} knots",
            knots.len()
        )));
    }

    let p = degree;
    let mut ders = vec![vec![0.0; p + 1]; max_deriv + 1];
    let mut ndu = vec![vec![0.0; p + 1]; p + 1];
    let mut left = vec![0.0; p + 1];
    let mut right = vec![0.0; p + 1];
    ndu[0][0] = 1.0;

    for j in 1..=p {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            ndu[j][r] = denom;
            let temp = if denom == 0.0 {
                0.0
            } else {
                ndu[r][j - 1] / denom
            };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    for j in 0..=p {
        ders[0][j] = ndu[j][p];
    }

    let du = max_deriv.min(p);
    let mut a = [vec![0.0; p + 1], vec![0.0; p + 1]];

    for r in 0..=p {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0][0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let pk = p - k;

            if r >= k {
                let rk = r - k;
                let denom = ndu[pk + 1][rk];
                let val = if denom == 0.0 { 0.0 } else { a[s1][0] / denom };
                a[s2][0] = val;
                d = val * ndu[rk][pk];
            }

            let j1 = if r + 1 >= k { 1 } else { k - r };
            let j2 = if r <= pk + 1 { k - 1 } else { p - r };
            for j in j1..=j2 {
                let idx = j + r - k;
                let denom = ndu[pk + 1][idx];
                let val = if denom == 0.0 {
                    0.0
                } else {
                    (a[s1][j] - a[s1][j - 1]) / denom
                };
                a[s2][j] = val;
                d += val * ndu[idx][pk];
            }

            if r <= pk {
                let denom = ndu[pk + 1][r];
                let val = if denom == 0.0 {
                    0.0
                } else {
                    -a[s1][k - 1] / denom
                };
                a[s2][k] = val;
                d += val * ndu[r][pk];
            }

            ders[k][r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let mut factor = p as f64;
    for (k, row) in ders.iter_mut().enumerate().take(du + 1).skip(1) {
        for slot in row {
            *slot *= factor;
        }
        factor *= (p - k) as f64;
    }

    Ok(ders)
}

/// Builds Pascal's triangle of binomial coefficients `C(n, k)` up to order `max_order`.
pub(crate) fn binomial_table(max_order: usize) -> Vec<Vec<f64>> {
    let mut binom = vec![vec![0.0; max_order + 1]; max_order + 1];
    for (n, row) in binom.iter_mut().enumerate() {
        row[0] = 1.0;
        row[n] = 1.0;
    }
    for n in 2..=max_order {
        for k in 1..n {
            binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k];
        }
    }
    binom
}

#[cfg(test)]
mod tests {
    use super::{basis_funs, check_clamped_knots, ders_basis_funs, find_span};
    use crate::error::NurbsError;

    #[test]
    fn clamped_knots_reject_invalid_definitions() {
        assert!(check_clamped_knots(&[0.0, 1.0], 0, 1).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, 1.0, 1.0], 2, 2).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, 1.0], 1, 2).is_err());
        assert!(check_clamped_knots(&[0.0, 0.5, 0.25, 1.0, 1.0, 1.0], 2, 3).is_err());
        assert!(check_clamped_knots(&[0.0, 0.1, 0.0, 1.0, 1.0, 1.0], 2, 3).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, 0.0, 0.9, 1.0, 1.0], 2, 3).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2, 4).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], 2, 6).is_err());
        assert!(check_clamped_knots(&[1.0, 1.0, 1.0, 1.0], 1, 2).is_err());
        assert!(check_clamped_knots(&[0.0, 0.0, f64::NAN, 1.0], 1, 2).is_err());
    }

    #[test]
    fn basis_partition_of_unity_and_derivative_sum_zero() -> Result<(), NurbsError> {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 0.6, 1.0, 1.0, 1.0, 1.0];
        let degree = 3;
        let num_ctrl = 7;
        let (u_min, u_max) = check_clamped_knots(&knots, degree, num_ctrl)?;
        assert_eq!((u_min, u_max), (0.0, 1.0));

        for i in 0..=40 {
            let u = (i as f64) / 40.0;
            let span = find_span(num_ctrl, degree, u, &knots)?;
            let n = basis_funs(span, u, degree, &knots)?;
            let sum_n: f64 = n.iter().sum();
            assert!((sum_n - 1.0).abs() < 1e-14);
            assert!(n.iter().all(|&val| (-1e-15..=1.0 + 1e-15).contains(&val)));

            let ders = ders_basis_funs(span, u, degree, 4, &knots)?;
            for (j, &val) in n.iter().enumerate() {
                assert!((ders[0][j] - val).abs() < 1e-14);
            }
            for row in ders.iter().take(4).skip(1) {
                let sum_d: f64 = row.iter().sum();
                assert!(sum_d.abs() < 1e-12);
            }
            assert!(ders[4].iter().all(|&val| val == 0.0));
        }

        assert_eq!(find_span(num_ctrl, degree, 1.0, &knots)?, num_ctrl - 1);
        assert!(matches!(
            find_span(num_ctrl, degree, 1.1, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        Ok(())
    }

    #[test]
    fn basis_derivatives_match_analytic_cubic_bernstein() -> Result<(), NurbsError> {
        let knots = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let degree = 3;
        let num_ctrl = 4;
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let span = find_span(num_ctrl, degree, u, &knots)?;
            let ders = ders_basis_funs(span, u, degree, 3, &knots)?;
            let om = 1.0 - u;
            let expected_0 = [om * om * om, 3.0 * u * om * om, 3.0 * u * u * om, u * u * u];
            let expected_1 = [
                -3.0 * om * om,
                3.0 * om * (1.0 - 3.0 * u),
                3.0 * u * (2.0 - 3.0 * u),
                3.0 * u * u,
            ];
            let expected_2 = [
                6.0 * om,
                6.0 * (3.0 * u - 2.0),
                6.0 * (1.0 - 3.0 * u),
                6.0 * u,
            ];
            let expected_3 = [-6.0, 18.0, -18.0, 6.0];
            for j in 0..4 {
                assert!((ders[0][j] - expected_0[j]).abs() < 1e-13);
                assert!((ders[1][j] - expected_1[j]).abs() < 1e-13);
                assert!((ders[2][j] - expected_2[j]).abs() < 1e-13);
                assert!((ders[3][j] - expected_3[j]).abs() < 1e-13);
            }
        }
        Ok(())
    }
}
