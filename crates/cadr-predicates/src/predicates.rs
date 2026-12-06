//! Adaptive exact geometric predicates (Shewchuk 1997) with exact rational fallback.
//!
//! Provides IEEE-754 adaptive predicates [`orient2d`], [`orient3d`], [`incircle`], and
//! [`insphere`], exact expansion variants [`orient2d_exact_sign`] and [`orient3d_exact_sign`],
//! and zero-epsilon 2D/3D geometric helpers ([`point_in_segment_2d`],
//! [`segments_intersect_2d`], [`coplanar_3d`]).
//!
//! Stage A runs inline with Shewchuk's static error bounds, falling back to `#[cold]`
//! adaptive expansion Stages B/C/D and an exact arbitrary-precision [`ExactRational`]
//! fallback whenever extreme exponents or non-finite intermediates occur.

use crate::error::PredicateError;
use crate::expansion::{
    ExpansionBuffer, SmallExpansion, estimate, fast_expansion_sum_zeroelim,
    scale_expansion_zeroelim, sign, two_diff_tail, two_prod, two_two_diff,
};
use crate::rational::ExactRational;

/// Sign of an exact geometric orientation or circle/sphere inclusion predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Orientation {
    /// Positive determinant (counter-clockwise in 2D, positive orientation in 3D, or inside).
    Positive,
    /// Exactly zero determinant (collinear, coplanar, cocircular, or cospherical).
    Zero,
    /// Negative determinant (clockwise in 2D, negative orientation in 3D, or outside).
    Negative,
}

impl Orientation {
    #[inline]
    fn from_sign(s: i8) -> Self {
        if s > 0 {
            Self::Positive
        } else if s < 0 {
            Self::Negative
        } else {
            Self::Zero
        }
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        if v > 0.0 {
            Self::Positive
        } else if v < 0.0 {
            Self::Negative
        } else {
            Self::Zero
        }
    }

    #[inline]
    fn from_sign_nonzero(v: f64) -> Self {
        if v > 0.0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

/// Machine half-epsilon for IEEE-754 `f64` (`2^-53`).
pub const EPSILON: f64 = f64::EPSILON * 0.5;

/// Relative error bound for [`estimate`] on a Shewchuk expansion.
pub const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;

/// Shewchuk `orient2d` Stage A error bound.
pub const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;

/// Shewchuk `orient2d` Stage B error bound.
pub const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;

/// Shewchuk `orient2d` Stage C error bound.
pub const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;

/// Shewchuk `orient3d` Stage A error bound.
pub const O3DERRBOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;

/// Shewchuk `orient3d` Stage B error bound.
pub const O3DERRBOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;

/// Shewchuk `orient3d` Stage C error bound.
pub const O3DERRBOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;

/// Shewchuk `incircle` Stage A error bound.
pub const ICCERRBOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;

/// Shewchuk `incircle` Stage B error bound.
pub const ICCERRBOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;

/// Shewchuk `incircle` Stage C error bound.
pub const ICCERRBOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

/// Shewchuk `insphere` Stage A error bound.
pub const ISPERRBOUND_A: f64 = (16.0 + 224.0 * EPSILON) * EPSILON;

/// Shewchuk `insphere` Stage B error bound.
pub const ISPERRBOUND_B: f64 = (5.0 + 72.0 * EPSILON) * EPSILON;

/// Shewchuk `insphere` Stage C error bound.
pub const ISPERRBOUND_C: f64 = (71.0 + 1408.0 * EPSILON) * EPSILON * EPSILON;

const fn pow2_const(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

const SAFE_2D_MIN: f64 = pow2_const(-420);
const SAFE_2D_MAX: f64 = pow2_const(480);
const SAFE_3D_MIN: f64 = pow2_const(-250);
const SAFE_3D_MAX: f64 = pow2_const(320);
const SAFE_ICC_MIN: f64 = pow2_const(-160);
const SAFE_ICC_MAX: f64 = pow2_const(240);
const SAFE_ISP_MIN: f64 = pow2_const(-100);
const SAFE_ISP_MAX: f64 = pow2_const(190);
const SAFE_LIMB_MIN: f64 = pow2_const(-968);
const SAFE_LIMB_MAX: f64 = pow2_const(990);

#[inline]
fn all_safe(vals: &[f64], min_abs: f64, max_abs: f64) -> bool {
    vals.iter().all(|&x| {
        let ax = x.abs();
        x == 0.0 || (ax >= min_abs && ax <= max_abs)
    })
}

#[inline]
fn check_all_finite(vals: &[f64]) -> Result<(), PredicateError> {
    if vals.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(PredicateError::NonFiniteInput)
    }
}

#[inline]
fn expansion_limbs_safe(exp: &[f64]) -> bool {
    exp.iter().all(|&v| {
        v.is_finite() && (v == 0.0 || (v.abs() >= SAFE_LIMB_MIN && v.abs() <= SAFE_LIMB_MAX))
    })
}

#[inline]
fn two_two_diff_exp(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let (x3, x2, x1, x0) = two_two_diff(a1, a0, b1, b0);
    [x0, x1, x2, x3]
}

#[inline]
fn two_prod_diff_exp(a: f64, b: f64, c: f64, d: f64) -> [f64; 4] {
    let (p1, p0) = two_prod(a, b);
    let (q1, q0) = two_prod(c, d);
    two_two_diff_exp(p1, p0, q1, q0)
}

#[inline]
fn add_exp_in_place<const N: usize>(
    acc: &mut SmallExpansion<N>,
    scratch: &mut SmallExpansion<N>,
    term: &[f64],
) {
    fast_expansion_sum_zeroelim(acc.as_slice(), term, scratch);
    std::mem::swap(acc, scratch);
}

#[inline]
fn scale_and_add<const N: usize>(
    base: &[f64],
    scalar: f64,
    acc: &mut SmallExpansion<N>,
    scaled: &mut SmallExpansion<N>,
    scratch: &mut SmallExpansion<N>,
) {
    if scalar != 0.0 {
        scale_expansion_zeroelim(base, scalar, scaled);
        add_exp_in_place(acc, scratch, scaled.as_slice());
    }
}

#[inline]
fn lift_scale_and_add<const N: usize, const M: usize>(
    minor: &[f64],
    coords: &[f64],
    sign_mul: f64,
    acc: &mut SmallExpansion<N>,
    s1: &mut SmallExpansion<M>,
    s2: &mut SmallExpansion<M>,
    scratch: &mut SmallExpansion<N>,
) {
    for &coord in coords {
        if coord != 0.0 {
            scale_expansion_zeroelim(minor, coord, s1);
            scale_expansion_zeroelim(s1.as_slice(), sign_mul * coord, s2);
            add_exp_in_place(acc, scratch, s2.as_slice());
        }
    }
}

/// Adaptive exact 2D orientation test.
///
/// Computes the sign of `det([a - c; b - c])`:
/// - [`Orientation::Positive`] if `a -> b -> c` is counter-clockwise,
/// - [`Orientation::Zero`] if collinear,
/// - [`Orientation::Negative`] if clockwise.
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
#[inline]
pub fn orient2d(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> Result<Orientation, PredicateError> {
    if !all_safe(
        &[pa[0], pa[1], pb[0], pb[1], pc[0], pc[1]],
        SAFE_2D_MIN,
        SAFE_2D_MAX,
    ) {
        return orient2d_cold_fallback(pa, pb, pc);
    }

    let detleft = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    let detright = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    let det = detleft - detright;

    let detsum = if detleft > 0.0 {
        if detright <= 0.0 {
            return Ok(Orientation::from_sign_nonzero(det));
        }
        detleft + detright
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return Ok(Orientation::from_sign_nonzero(det));
        }
        -detleft - detright
    } else {
        return Ok(Orientation::from_f64(det));
    };

    let errbound = CCWERRBOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    orient2d_adapt(pa, pb, pc, detsum)
}

#[cold]
#[inline(never)]
fn orient2d_cold_fallback(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
) -> Result<Orientation, PredicateError> {
    check_all_finite(&[pa[0], pa[1], pb[0], pb[1], pc[0], pc[1]])?;
    orient2d_rational(pa, pb, pc)
}

#[cold]
#[inline(never)]
fn orient2d_adapt(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    detsum: f64,
) -> Result<Orientation, PredicateError> {
    let acx = pa[0] - pc[0];
    let bcx = pb[0] - pc[0];
    let acy = pa[1] - pc[1];
    let bcy = pb[1] - pc[1];

    let b_exp = two_prod_diff_exp(acx, bcy, acy, bcx);

    let mut det = estimate(&b_exp);
    let mut errbound = CCWERRBOUND_B * detsum;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let acxtail = two_diff_tail(pa[0], pc[0], acx);
    let bcxtail = two_diff_tail(pb[0], pc[0], bcx);
    let acytail = two_diff_tail(pa[1], pc[1], acy);
    let bcytail = two_diff_tail(pb[1], pc[1], bcy);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return Ok(Orientation::from_f64(det));
    }

    errbound = CCWERRBOUND_C * detsum + RESULTERRBOUND * det.abs();
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let mut c1 = SmallExpansion::<16>::new();
    let mut c2 = SmallExpansion::<16>::new();
    let u = two_prod_diff_exp(acxtail, bcy, acytail, bcx);
    fast_expansion_sum_zeroelim(&b_exp, &u, &mut c1);

    let u = two_prod_diff_exp(acx, bcytail, acy, bcxtail);
    add_exp_in_place(&mut c1, &mut c2, &u);

    let u = two_prod_diff_exp(acxtail, bcytail, acytail, bcxtail);
    add_exp_in_place(&mut c1, &mut c2, &u);

    if expansion_limbs_safe(c1.as_slice()) {
        Ok(Orientation::from_sign(sign(c1.as_slice())))
    } else {
        orient2d_rational(pa, pb, pc)
    }
}

/// Evaluates [`orient2d`] directly via exact non-adaptive expansion arithmetic
/// (with [`ExactRational`] fallback for extreme exponents).
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
pub fn orient2d_exact_sign(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
) -> Result<Orientation, PredicateError> {
    let coords = [pa[0], pa[1], pb[0], pb[1], pc[0], pc[1]];
    if !all_safe(&coords, SAFE_2D_MIN, SAFE_2D_MAX) {
        check_all_finite(&coords)?;
        return orient2d_rational(pa, pb, pc);
    }

    let ab = two_prod_diff_exp(pa[0], pb[1], pa[1], pb[0]);
    let bc = two_prod_diff_exp(pb[0], pc[1], pb[1], pc[0]);
    let ca = two_prod_diff_exp(pc[0], pa[1], pc[1], pa[0]);

    let mut tmp = SmallExpansion::<16>::new();
    fast_expansion_sum_zeroelim(&ab, &bc, &mut tmp);
    let mut res = SmallExpansion::<16>::new();
    fast_expansion_sum_zeroelim(tmp.as_slice(), &ca, &mut res);

    if expansion_limbs_safe(res.as_slice()) {
        Ok(Orientation::from_sign(sign(res.as_slice())))
    } else {
        orient2d_rational(pa, pb, pc)
    }
}

/// Adaptive exact 3D orientation test.
///
/// Computes the sign of `det([a - d; b - d; c - d])`:
/// - [`Orientation::Positive`] when `d` lies below the counter-clockwise plane `(a, b, c)`,
/// - [`Orientation::Zero`] when all four points are coplanar,
/// - [`Orientation::Negative`] when `d` lies above the plane `(a, b, c)`.
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
#[inline]
pub fn orient3d(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> Result<Orientation, PredicateError> {
    if !all_safe(
        &[
            pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2], pd[0], pd[1], pd[2],
        ],
        SAFE_3D_MIN,
        SAFE_3D_MAX,
    ) {
        return orient3d_cold_fallback(pa, pb, pc, pd);
    }

    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];
    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();

    let errbound = O3DERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return Ok(Orientation::from_sign_nonzero(det));
    }

    orient3d_adapt(pa, pb, pc, pd, permanent)
}

#[cold]
#[inline(never)]
fn orient3d_cold_fallback(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> Result<Orientation, PredicateError> {
    check_all_finite(&[
        pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2], pd[0], pd[1], pd[2],
    ])?;
    orient3d_rational(pa, pb, pc, pd)
}

#[cold]
#[inline(never)]
fn orient3d_adapt(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    permanent: f64,
) -> Result<Orientation, PredicateError> {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];
    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    let bc = two_prod_diff_exp(bdx, cdy, cdx, bdy);
    let ca = two_prod_diff_exp(cdx, ady, adx, cdy);
    let ab = two_prod_diff_exp(adx, bdy, bdx, ady);

    let mut adet = SmallExpansion::<16>::new();
    let mut bdet = SmallExpansion::<16>::new();
    let mut cdet = SmallExpansion::<16>::new();
    scale_expansion_zeroelim(&bc, adz, &mut adet);
    scale_expansion_zeroelim(&ca, bdz, &mut bdet);
    scale_expansion_zeroelim(&ab, cdz, &mut cdet);

    let mut abdet = SmallExpansion::<32>::new();
    fast_expansion_sum_zeroelim(adet.as_slice(), bdet.as_slice(), &mut abdet);

    let mut fin1 = SmallExpansion::<192>::new();
    fast_expansion_sum_zeroelim(abdet.as_slice(), cdet.as_slice(), &mut fin1);

    let mut det = estimate(fin1.as_slice());
    let mut errbound = O3DERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let adxtail = two_diff_tail(pa[0], pd[0], adx);
    let bdxtail = two_diff_tail(pb[0], pd[0], bdx);
    let cdxtail = two_diff_tail(pc[0], pd[0], cdx);
    let adytail = two_diff_tail(pa[1], pd[1], ady);
    let bdytail = two_diff_tail(pb[1], pd[1], bdy);
    let cdytail = two_diff_tail(pc[1], pd[1], cdy);
    let adztail = two_diff_tail(pa[2], pd[2], adz);
    let bdztail = two_diff_tail(pb[2], pd[2], bdz);
    let cdztail = two_diff_tail(pc[2], pd[2], cdz);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
        && adztail == 0.0
        && bdztail == 0.0
        && cdztail == 0.0
    {
        return Ok(Orientation::from_f64(det));
    }

    errbound = O3DERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += (adz * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + adztail * (bdx * cdy - bdy * cdx))
        + (bdz * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + bdztail * (cdx * ady - cdy * adx))
        + (cdz * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + cdztail * (adx * bdy - ady * bdx));
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let mut fin2 = SmallExpansion::<192>::new();
    let mut scaled = SmallExpansion::<192>::new();

    scale_and_add(&bc, adztail, &mut fin1, &mut scaled, &mut fin2);
    scale_and_add(&ca, bdztail, &mut fin1, &mut scaled, &mut fin2);
    scale_and_add(&ab, cdztail, &mut fin1, &mut scaled, &mut fin2);

    let a_xy_nonzero = adxtail != 0.0 || adytail != 0.0;
    let b_xy_nonzero = bdxtail != 0.0 || bdytail != 0.0;
    let c_xy_nonzero = cdxtail != 0.0 || cdytail != 0.0;

    let mut add_cross_z = |a: f64, b: f64, c: f64, d: f64, z1: f64, z2: f64| {
        let term = two_prod_diff_exp(a, b, c, d);
        scale_and_add(&term, z1, &mut fin1, &mut scaled, &mut fin2);
        scale_and_add(&term, z2, &mut fin1, &mut scaled, &mut fin2);
    };

    if a_xy_nonzero {
        add_cross_z(adxtail, bdy, adytail, bdx, cdz, cdztail);
        add_cross_z(cdx, adytail, cdy, adxtail, bdz, bdztail);
    }
    if b_xy_nonzero {
        add_cross_z(bdxtail, cdy, bdytail, cdx, adz, adztail);
        add_cross_z(adx, bdytail, ady, bdxtail, cdz, cdztail);
    }
    if c_xy_nonzero {
        add_cross_z(cdxtail, ady, cdytail, adx, bdz, bdztail);
        add_cross_z(bdx, cdytail, bdy, cdxtail, adz, adztail);
    }
    if b_xy_nonzero && c_xy_nonzero {
        add_cross_z(bdxtail, cdytail, bdytail, cdxtail, adz, adztail);
    }
    if c_xy_nonzero && a_xy_nonzero {
        add_cross_z(cdxtail, adytail, cdytail, adxtail, bdz, bdztail);
    }
    if a_xy_nonzero && b_xy_nonzero {
        add_cross_z(adxtail, bdytail, adytail, bdxtail, cdz, cdztail);
    }

    if expansion_limbs_safe(fin1.as_slice()) {
        Ok(Orientation::from_sign(sign(fin1.as_slice())))
    } else {
        orient3d_rational(pa, pb, pc, pd)
    }
}

fn orient3d_exact_cofactors_xy(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> (
    SmallExpansion<16>,
    SmallExpansion<16>,
    SmallExpansion<16>,
    SmallExpansion<16>,
) {
    let ab = two_prod_diff_exp(pa[0], pb[1], pa[1], pb[0]);
    let bc = two_prod_diff_exp(pb[0], pc[1], pb[1], pc[0]);
    let cd = two_prod_diff_exp(pc[0], pd[1], pc[1], pd[0]);
    let da = two_prod_diff_exp(pd[0], pa[1], pd[1], pa[0]);
    let ac = two_prod_diff_exp(pa[0], pc[1], pa[1], pc[0]);
    let bd = two_prod_diff_exp(pb[0], pd[1], pb[1], pd[0]);

    let mut tmp = SmallExpansion::<16>::new();

    let mut bcd = SmallExpansion::<16>::new();
    let neg_bd = [-bd[0], -bd[1], -bd[2], -bd[3]];
    fast_expansion_sum_zeroelim(&cd, &neg_bd, &mut tmp);
    fast_expansion_sum_zeroelim(&bc, tmp.as_slice(), &mut bcd);

    let mut cda = SmallExpansion::<16>::new();
    fast_expansion_sum_zeroelim(&cd, &da, &mut tmp);
    fast_expansion_sum_zeroelim(tmp.as_slice(), &ac, &mut cda);

    let mut dab = SmallExpansion::<16>::new();
    fast_expansion_sum_zeroelim(&da, &ab, &mut tmp);
    fast_expansion_sum_zeroelim(tmp.as_slice(), &bd, &mut dab);

    let mut abc = SmallExpansion::<16>::new();
    let neg_ac = [-ac[0], -ac[1], -ac[2], -ac[3]];
    fast_expansion_sum_zeroelim(&ab, &bc, &mut tmp);
    fast_expansion_sum_zeroelim(tmp.as_slice(), &neg_ac, &mut abc);

    (bcd, cda, dab, abc)
}

fn orient3d_exact_into<B: ExpansionBuffer>(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    out: &mut B,
) {
    let (bcd, cda, dab, abc) = orient3d_exact_cofactors_xy(pa, pb, pc, pd);
    let mut adet = SmallExpansion::<32>::new();
    let mut bdet = SmallExpansion::<32>::new();
    let mut cdet = SmallExpansion::<32>::new();
    let mut ddet = SmallExpansion::<32>::new();
    scale_expansion_zeroelim(bcd.as_slice(), pa[2], &mut adet);
    scale_expansion_zeroelim(cda.as_slice(), -pb[2], &mut bdet);
    scale_expansion_zeroelim(dab.as_slice(), pc[2], &mut cdet);
    scale_expansion_zeroelim(abc.as_slice(), -pd[2], &mut ddet);

    let mut abdet = SmallExpansion::<64>::new();
    let mut cddet = SmallExpansion::<64>::new();
    fast_expansion_sum_zeroelim(adet.as_slice(), bdet.as_slice(), &mut abdet);
    fast_expansion_sum_zeroelim(cdet.as_slice(), ddet.as_slice(), &mut cddet);
    fast_expansion_sum_zeroelim(abdet.as_slice(), cddet.as_slice(), out);
}

/// Evaluates [`orient3d`] directly via exact non-adaptive expansion arithmetic
/// (with [`ExactRational`] fallback for extreme exponents).
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
pub fn orient3d_exact_sign(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> Result<Orientation, PredicateError> {
    let coords = [
        pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2], pd[0], pd[1], pd[2],
    ];
    if !all_safe(&coords, SAFE_3D_MIN, SAFE_3D_MAX) {
        check_all_finite(&coords)?;
        return orient3d_rational(pa, pb, pc, pd);
    }

    let mut fin = SmallExpansion::<128>::new();
    orient3d_exact_into(pa, pb, pc, pd, &mut fin);
    if expansion_limbs_safe(fin.as_slice()) {
        Ok(Orientation::from_sign(sign(fin.as_slice())))
    } else {
        orient3d_rational(pa, pb, pc, pd)
    }
}

/// Adaptive exact 2D in-circle test.
///
/// Tests whether `d` lies inside, on, or outside the oriented circumcircle through `a`, `b`, `c`:
/// - When `orient2d(a, b, c) == Orientation::Positive`, returns [`Orientation::Positive`]
///   if `d` lies strictly inside, [`Orientation::Zero`] if cocircular, and
///   [`Orientation::Negative`] if outside.
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
#[inline]
pub fn incircle(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    pd: [f64; 2],
) -> Result<Orientation, PredicateError> {
    if !all_safe(
        &[pa[0], pa[1], pb[0], pb[1], pc[0], pc[1], pd[0], pd[1]],
        SAFE_ICC_MIN,
        SAFE_ICC_MAX,
    ) {
        return incircle_cold_fallback(pa, pb, pc, pd);
    }

    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * alift
        + (cdxady.abs() + adxcdy.abs()) * blift
        + (adxbdy.abs() + bdxady.abs()) * clift;

    let errbound = ICCERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return Ok(Orientation::from_sign_nonzero(det));
    }

    incircle_adapt(pa, pb, pc, pd, permanent)
}

#[cold]
#[inline(never)]
fn incircle_cold_fallback(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    pd: [f64; 2],
) -> Result<Orientation, PredicateError> {
    check_all_finite(&[pa[0], pa[1], pb[0], pb[1], pc[0], pc[1], pd[0], pd[1]])?;
    incircle_rational(pa, pb, pc, pd)
}

#[cold]
#[inline(never)]
fn incircle_adapt(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    pd: [f64; 2],
    permanent: f64,
) -> Result<Orientation, PredicateError> {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let bc = two_prod_diff_exp(bdx, cdy, cdx, bdy);
    let ca = two_prod_diff_exp(cdx, ady, adx, cdy);
    let ab = two_prod_diff_exp(adx, bdy, bdx, ady);

    let mut fin = SmallExpansion::<128>::new();
    let mut s1 = SmallExpansion::<64>::new();
    let mut s2 = SmallExpansion::<64>::new();
    let mut scratch = SmallExpansion::<128>::new();

    for &(minor, x_diff, y_diff) in &[(&bc, adx, ady), (&ca, bdx, bdy), (&ab, cdx, cdy)] {
        lift_scale_and_add(
            minor,
            &[x_diff, y_diff],
            1.0,
            &mut fin,
            &mut s1,
            &mut s2,
            &mut scratch,
        );
    }

    let mut det = estimate(fin.as_slice());
    let mut errbound = ICCERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let adxtail = two_diff_tail(pa[0], pd[0], adx);
    let adytail = two_diff_tail(pa[1], pd[1], ady);
    let bdxtail = two_diff_tail(pb[0], pd[0], bdx);
    let bdytail = two_diff_tail(pb[1], pd[1], bdy);
    let cdxtail = two_diff_tail(pc[0], pd[0], cdx);
    let cdytail = two_diff_tail(pc[1], pd[1], cdy);

    if adxtail == 0.0
        && adytail == 0.0
        && bdxtail == 0.0
        && bdytail == 0.0
        && cdxtail == 0.0
        && cdytail == 0.0
    {
        return Ok(Orientation::from_f64(det));
    }

    errbound = ICCERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += ((adx * adx + ady * ady)
        * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));

    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    incircle_exact(pa, pb, pc, pd)
}

#[cold]
#[inline(never)]
fn incircle_exact(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    pd: [f64; 2],
) -> Result<Orientation, PredicateError> {
    let (bcd, cda, dab, abc) = orient3d_exact_cofactors_xy(
        [pa[0], pa[1], 0.0],
        [pb[0], pb[1], 0.0],
        [pc[0], pc[1], 0.0],
        [pd[0], pd[1], 0.0],
    );

    let mut fin = SmallExpansion::<256>::new();
    let mut s1 = SmallExpansion::<256>::new();
    let mut s2 = SmallExpansion::<256>::new();
    let mut scratch = SmallExpansion::<256>::new();

    for (minor, pt, sign_mul) in [
        (bcd.as_slice(), pa, 1.0_f64),
        (cda.as_slice(), pb, -1.0_f64),
        (dab.as_slice(), pc, 1.0_f64),
        (abc.as_slice(), pd, -1.0_f64),
    ] {
        lift_scale_and_add(
            minor,
            &pt,
            sign_mul,
            &mut fin,
            &mut s1,
            &mut s2,
            &mut scratch,
        );
    }

    if expansion_limbs_safe(fin.as_slice()) {
        Ok(Orientation::from_sign(sign(fin.as_slice())))
    } else {
        incircle_rational(pa, pb, pc, pd)
    }
}

/// Adaptive exact 3D in-sphere test.
///
/// Tests whether `e` lies inside, on, or outside the oriented circumsphere through `a`, `b`,
/// `c`, `d`:
/// - When `orient3d(a, b, c, d) == Orientation::Positive`, returns [`Orientation::Positive`]
///   if `e` lies strictly inside, [`Orientation::Zero`] if cospherical, and
///   [`Orientation::Negative`] if outside.
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
#[inline]
pub fn insphere(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    pe: [f64; 3],
) -> Result<Orientation, PredicateError> {
    if !all_safe(
        &[
            pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2], pd[0], pd[1], pd[2],
            pe[0], pe[1], pe[2],
        ],
        SAFE_ISP_MIN,
        SAFE_ISP_MAX,
    ) {
        return insphere_cold_fallback(pa, pb, pc, pd, pe);
    }

    let aex = pa[0] - pe[0];
    let bex = pb[0] - pe[0];
    let cex = pc[0] - pe[0];
    let dex = pd[0] - pe[0];
    let aey = pa[1] - pe[1];
    let bey = pb[1] - pe[1];
    let cey = pc[1] - pe[1];
    let dey = pd[1] - pe[1];
    let aez = pa[2] - pe[2];
    let bez = pb[2] - pe[2];
    let cez = pc[2] - pe[2];
    let dez = pd[2] - pe[2];

    let aexbey = aex * bey;
    let bexaey = bex * aey;
    let ab = aexbey - bexaey;
    let bexcey = bex * cey;
    let cexbey = cex * bey;
    let bc = bexcey - cexbey;
    let cexdey = cex * dey;
    let dexcey = dex * cey;
    let cd = cexdey - dexcey;
    let dexaey = dex * aey;
    let aexdey = aex * dey;
    let da = dexaey - aexdey;
    let aexcey = aex * cey;
    let cexaey = cex * aey;
    let ac = aexcey - cexaey;
    let bexdey = bex * dey;
    let dexbey = dex * bey;
    let bd = bexdey - dexbey;

    let abc = aez * bc - bez * ac + cez * ab;
    let bcd = bez * cd - cez * bd + dez * bc;
    let cda = cez * da + dez * ac + aez * cd;
    let dab = dez * ab + aez * bd + bez * da;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

    let aez_abs = aez.abs();
    let bez_abs = bez.abs();
    let cez_abs = cez.abs();
    let dez_abs = dez.abs();
    let aexbey_abs = aexbey.abs() + bexaey.abs();
    let bexcey_abs = bexcey.abs() + cexbey.abs();
    let cexdey_abs = cexdey.abs() + dexcey.abs();
    let dexaey_abs = dexaey.abs() + aexdey.abs();
    let aexcey_abs = aexcey.abs() + cexaey.abs();
    let bexdey_abs = bexdey.abs() + dexbey.abs();

    let permanent = (cexdey_abs * bez_abs + bexdey_abs * cez_abs + bexcey_abs * dez_abs) * alift
        + (dexaey_abs * cez_abs + aexcey_abs * dez_abs + cexdey_abs * aez_abs) * blift
        + (aexbey_abs * dez_abs + bexdey_abs * aez_abs + dexaey_abs * bez_abs) * clift
        + (bexcey_abs * aez_abs + aexcey_abs * bez_abs + aexbey_abs * cez_abs) * dlift;

    let errbound = ISPERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return Ok(Orientation::from_sign_nonzero(det));
    }

    insphere_adapt(pa, pb, pc, pd, pe, permanent)
}

#[cold]
#[inline(never)]
fn insphere_cold_fallback(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    pe: [f64; 3],
) -> Result<Orientation, PredicateError> {
    check_all_finite(&[
        pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2], pd[0], pd[1], pd[2], pe[0],
        pe[1], pe[2],
    ])?;
    insphere_rational(pa, pb, pc, pd, pe)
}

#[cold]
#[inline(never)]
fn insphere_adapt(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    pe: [f64; 3],
    permanent: f64,
) -> Result<Orientation, PredicateError> {
    let aex = pa[0] - pe[0];
    let bex = pb[0] - pe[0];
    let cex = pc[0] - pe[0];
    let dex = pd[0] - pe[0];
    let aey = pa[1] - pe[1];
    let bey = pb[1] - pe[1];
    let cey = pc[1] - pe[1];
    let dey = pd[1] - pe[1];
    let aez = pa[2] - pe[2];
    let bez = pb[2] - pe[2];
    let cez = pc[2] - pe[2];
    let dez = pd[2] - pe[2];

    let ab = two_prod_diff_exp(aex, bey, bex, aey);
    let bc = two_prod_diff_exp(bex, cey, cex, bey);
    let cd = two_prod_diff_exp(cex, dey, dex, cey);
    let da = two_prod_diff_exp(dex, aey, aex, dey);
    let ac = two_prod_diff_exp(aex, cey, cex, aey);
    let bd = two_prod_diff_exp(bex, dey, dex, bey);

    let mut s1 = SmallExpansion::<256>::new();
    let mut s2 = SmallExpansion::<256>::new();
    let mut scratch = SmallExpansion::<256>::new();

    let mut abc_exp = SmallExpansion::<32>::new();
    let mut bcd_exp = SmallExpansion::<32>::new();
    let mut cda_exp = SmallExpansion::<32>::new();
    let mut dab_exp = SmallExpansion::<32>::new();
    let mut t1 = SmallExpansion::<32>::new();
    let mut t2 = SmallExpansion::<32>::new();

    scale_and_add(&bc, aez, &mut abc_exp, &mut t1, &mut t2);
    scale_and_add(&ac, -bez, &mut abc_exp, &mut t1, &mut t2);
    scale_and_add(&ab, cez, &mut abc_exp, &mut t1, &mut t2);

    scale_and_add(&cd, bez, &mut bcd_exp, &mut t1, &mut t2);
    scale_and_add(&bd, -cez, &mut bcd_exp, &mut t1, &mut t2);
    scale_and_add(&bc, dez, &mut bcd_exp, &mut t1, &mut t2);

    scale_and_add(&da, cez, &mut cda_exp, &mut t1, &mut t2);
    scale_and_add(&ac, dez, &mut cda_exp, &mut t1, &mut t2);
    scale_and_add(&cd, aez, &mut cda_exp, &mut t1, &mut t2);

    scale_and_add(&ab, dez, &mut dab_exp, &mut t1, &mut t2);
    scale_and_add(&bd, aez, &mut dab_exp, &mut t1, &mut t2);
    scale_and_add(&da, bez, &mut dab_exp, &mut t1, &mut t2);

    let mut fin = SmallExpansion::<256>::new();
    lift_scale_and_add(
        bcd_exp.as_slice(),
        &[aex, aey, aez],
        -1.0,
        &mut fin,
        &mut s1,
        &mut s2,
        &mut scratch,
    );
    lift_scale_and_add(
        cda_exp.as_slice(),
        &[bex, bey, bez],
        1.0,
        &mut fin,
        &mut s1,
        &mut s2,
        &mut scratch,
    );
    lift_scale_and_add(
        dab_exp.as_slice(),
        &[cex, cey, cez],
        -1.0,
        &mut fin,
        &mut s1,
        &mut s2,
        &mut scratch,
    );
    lift_scale_and_add(
        abc_exp.as_slice(),
        &[dex, dey, dez],
        1.0,
        &mut fin,
        &mut s1,
        &mut s2,
        &mut scratch,
    );

    let mut det = estimate(fin.as_slice());
    let mut errbound = ISPERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    let aextail = two_diff_tail(pa[0], pe[0], aex);
    let aeytail = two_diff_tail(pa[1], pe[1], aey);
    let aeztail = two_diff_tail(pa[2], pe[2], aez);
    let bextail = two_diff_tail(pb[0], pe[0], bex);
    let beytail = two_diff_tail(pb[1], pe[1], bey);
    let beztail = two_diff_tail(pb[2], pe[2], bez);
    let cextail = two_diff_tail(pc[0], pe[0], cex);
    let ceytail = two_diff_tail(pc[1], pe[1], cey);
    let ceztail = two_diff_tail(pc[2], pe[2], cez);
    let dextail = two_diff_tail(pd[0], pe[0], dex);
    let deytail = two_diff_tail(pd[1], pe[1], dey);
    let deztail = two_diff_tail(pd[2], pe[2], dez);

    if aextail == 0.0
        && aeytail == 0.0
        && aeztail == 0.0
        && bextail == 0.0
        && beytail == 0.0
        && beztail == 0.0
        && cextail == 0.0
        && ceytail == 0.0
        && ceztail == 0.0
        && dextail == 0.0
        && deytail == 0.0
        && deztail == 0.0
    {
        return Ok(Orientation::from_f64(det));
    }

    let ab_f = aex * bey - bex * aey;
    let bc_f = bex * cey - cex * bey;
    let cd_f = cex * dey - dex * cey;
    let da_f = dex * aey - aex * dey;
    let ac_f = aex * cey - cex * aey;
    let bd_f = bex * dey - dex * bey;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let ab_zl = aez * blift - bez * alift;
    let bc_zl = bez * clift - cez * blift;
    let cd_zl = cez * dlift - dez * clift;
    let da_zl = dez * alift - aez * dlift;
    let ac_zl = aez * clift - cez * alift;
    let bd_zl = bez * dlift - dez * blift;

    let abc_f = aez * bc_f - bez * ac_f + cez * ab_f;
    let bcd_f = bez * cd_f - cez * bd_f + dez * bc_f;
    let cda_f = cez * da_f + dez * ac_f + aez * cd_f;
    let dab_f = dez * ab_f + aez * bd_f + bez * da_f;

    let corr_a = aextail * (bey * cd_zl - cey * bd_zl + dey * bc_zl)
        - aeytail * (bex * cd_zl - cex * bd_zl + dex * bc_zl)
        + aeztail * (blift * cd_f - clift * bd_f + dlift * bc_f)
        - 2.0 * (aex * aextail + aey * aeytail + aez * aeztail) * bcd_f;

    let corr_b = -bextail * (aey * cd_zl + cey * da_zl + dey * ac_zl)
        + beytail * (aex * cd_zl + cex * da_zl + dex * ac_zl)
        - beztail * (alift * cd_f + clift * da_f + dlift * ac_f)
        + 2.0 * (bex * bextail + bey * beytail + bez * beztail) * cda_f;

    let corr_c = cextail * (aey * bd_zl + bey * da_zl + dey * ab_zl)
        - ceytail * (aex * bd_zl + bex * da_zl + dex * ab_zl)
        + ceztail * (alift * bd_f + blift * da_f + dlift * ab_f)
        - 2.0 * (cex * cextail + cey * ceytail + cez * ceztail) * dab_f;

    let corr_d = -dextail * (aey * bc_zl - bey * ac_zl + cey * ab_zl)
        + deytail * (aex * bc_zl - bex * ac_zl + cex * ab_zl)
        - deztail * (alift * bc_f - blift * ac_f + clift * ab_f)
        + 2.0 * (dex * dextail + dey * deytail + dez * deztail) * abc_f;

    errbound = ISPERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += corr_a + corr_b + corr_c + corr_d;
    if det >= errbound || -det >= errbound {
        return Ok(Orientation::from_f64(det));
    }

    insphere_exact(pa, pb, pc, pd, pe)
}

#[cold]
#[inline(never)]
fn insphere_exact(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    pe: [f64; 3],
) -> Result<Orientation, PredicateError> {
    let mut fin = SmallExpansion::<256>::new();
    let mut o3d = SmallExpansion::<128>::new();
    let mut s1 = SmallExpansion::<256>::new();
    let mut s2 = SmallExpansion::<256>::new();
    let mut scratch = SmallExpansion::<256>::new();

    for (quad, pt, sign_mul) in [
        ([pb, pc, pd, pe], pa, -1.0_f64),
        ([pa, pc, pd, pe], pb, 1.0_f64),
        ([pa, pb, pd, pe], pc, -1.0_f64),
        ([pa, pb, pc, pe], pd, 1.0_f64),
        ([pa, pb, pc, pd], pe, -1.0_f64),
    ] {
        orient3d_exact_into(quad[0], quad[1], quad[2], quad[3], &mut o3d);
        lift_scale_and_add(
            o3d.as_slice(),
            &pt,
            sign_mul,
            &mut fin,
            &mut s1,
            &mut s2,
            &mut scratch,
        );
    }

    if expansion_limbs_safe(fin.as_slice()) {
        Ok(Orientation::from_sign(sign(fin.as_slice())))
    } else {
        insphere_rational(pa, pb, pc, pd, pe)
    }
}

#[inline]
fn point_in_bbox_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Checks whether `p` lies on the closed 2D line segment `[a, b]` using zero epsilons.
///
/// Handles endpoint equality, horizontal/vertical segments, and degenerate zero-length
/// segments (`a == b`). Returns [`PredicateError::NonFiniteInput`] if any coordinate is
/// `NaN` or infinite.
pub fn point_in_segment_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Result<bool, PredicateError> {
    Ok(orient2d(a, b, p)? == Orientation::Zero && point_in_bbox_2d(p, a, b))
}

/// Checks whether closed 2D segments `[a, b]` and `[c, d]` intersect, using zero epsilons.
///
/// Handles proper crossings, T-junctions, shared endpoints, collinear overlaps, and
/// degenerate zero-length segments. Returns [`PredicateError::NonFiniteInput`] if any
/// coordinate is `NaN` or infinite.
pub fn segments_intersect_2d(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
) -> Result<bool, PredicateError> {
    check_all_finite(&[a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])?;

    if a[0].max(b[0]) < c[0].min(d[0])
        || c[0].max(d[0]) < a[0].min(b[0])
        || a[1].max(b[1]) < c[1].min(d[1])
        || c[1].max(d[1]) < a[1].min(b[1])
    {
        return Ok(false);
    }

    let o1 = orient2d(a, b, c)?;
    let o2 = orient2d(a, b, d)?;
    let o3 = orient2d(c, d, a)?;
    let o4 = orient2d(c, d, b)?;

    if o1 != Orientation::Zero
        && o2 != Orientation::Zero
        && o1 != o2
        && o3 != Orientation::Zero
        && o4 != Orientation::Zero
        && o3 != o4
    {
        return Ok(true);
    }

    Ok((o1 == Orientation::Zero && point_in_bbox_2d(c, a, b))
        || (o2 == Orientation::Zero && point_in_bbox_2d(d, a, b))
        || (o3 == Orientation::Zero && point_in_bbox_2d(a, c, d))
        || (o4 == Orientation::Zero && point_in_bbox_2d(b, c, d)))
}

/// Checks whether four 3D points `a`, `b`, `c`, `d` are exactly coplanar (`orient3d == Zero`).
///
/// Returns [`PredicateError::NonFiniteInput`] if any coordinate is `NaN` or infinite.
#[inline]
pub fn coplanar_3d(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> Result<bool, PredicateError> {
    Ok(orient3d(pa, pb, pc, pd)? == Orientation::Zero)
}

fn to_rat2(p: [f64; 2]) -> Result<[ExactRational; 2], PredicateError> {
    Ok([
        ExactRational::from_f64(p[0])?,
        ExactRational::from_f64(p[1])?,
    ])
}

fn to_rat3(p: [f64; 3]) -> Result<[ExactRational; 3], PredicateError> {
    Ok([
        ExactRational::from_f64(p[0])?,
        ExactRational::from_f64(p[1])?,
        ExactRational::from_f64(p[2])?,
    ])
}

#[cold]
#[inline(never)]
fn orient2d_rational(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
) -> Result<Orientation, PredicateError> {
    let ra = to_rat2(pa)?;
    let rb = to_rat2(pb)?;
    let rc = to_rat2(pc)?;

    let acx = &ra[0] - &rc[0];
    let acy = &ra[1] - &rc[1];
    let bcx = &rb[0] - &rc[0];
    let bcy = &rb[1] - &rc[1];
    let det = &(&acx * &bcy) - &(&acy * &bcx);
    Ok(Orientation::from_sign(det.signum()))
}

fn det3x3_rational(m: &[[ExactRational; 3]; 3]) -> ExactRational {
    let c0 = &(&m[1][1] * &m[2][2]) - &(&m[1][2] * &m[2][1]);
    let c1 = &(&m[1][0] * &m[2][2]) - &(&m[1][2] * &m[2][0]);
    let c2 = &(&m[1][0] * &m[2][1]) - &(&m[1][1] * &m[2][0]);
    &(&m[0][0] * &c0) - &(&m[0][1] * &c1) + &(&m[0][2] * &c2)
}

fn det4x4_rational(m: &[[ExactRational; 4]; 4]) -> ExactRational {
    let s0 = &(&m[0][0] * &m[1][1]) - &(&m[1][0] * &m[0][1]);
    let s1 = &(&m[0][0] * &m[1][2]) - &(&m[1][0] * &m[0][2]);
    let s2 = &(&m[0][0] * &m[1][3]) - &(&m[1][0] * &m[0][3]);
    let s3 = &(&m[0][1] * &m[1][2]) - &(&m[1][1] * &m[0][2]);
    let s4 = &(&m[0][1] * &m[1][3]) - &(&m[1][1] * &m[0][3]);
    let s5 = &(&m[0][2] * &m[1][3]) - &(&m[1][2] * &m[0][3]);

    let c5 = &(&m[2][2] * &m[3][3]) - &(&m[3][2] * &m[2][3]);
    let c4 = &(&m[2][1] * &m[3][3]) - &(&m[3][1] * &m[2][3]);
    let c3 = &(&m[2][1] * &m[3][2]) - &(&m[3][1] * &m[2][2]);
    let c2 = &(&m[2][0] * &m[3][3]) - &(&m[3][0] * &m[2][3]);
    let c1 = &(&m[2][0] * &m[3][2]) - &(&m[3][0] * &m[2][2]);
    let c0 = &(&m[2][0] * &m[3][1]) - &(&m[3][0] * &m[2][1]);

    &(&(&s0 * &c5) - &(&s1 * &c4)) + &(&(&s2 * &c3) + &(&s3 * &c2)) + &(&(&s5 * &c0) - &(&s4 * &c1))
}

#[cold]
#[inline(never)]
fn orient3d_rational(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
) -> Result<Orientation, PredicateError> {
    let ra = to_rat3(pa)?;
    let rb = to_rat3(pb)?;
    let rc = to_rat3(pc)?;
    let rd = to_rat3(pd)?;

    let m = [
        [&ra[0] - &rd[0], &ra[1] - &rd[1], &ra[2] - &rd[2]],
        [&rb[0] - &rd[0], &rb[1] - &rd[1], &rb[2] - &rd[2]],
        [&rc[0] - &rd[0], &rc[1] - &rd[1], &rc[2] - &rd[2]],
    ];
    Ok(Orientation::from_sign(det3x3_rational(&m).signum()))
}

#[cold]
#[inline(never)]
fn incircle_rational(
    pa: [f64; 2],
    pb: [f64; 2],
    pc: [f64; 2],
    pd: [f64; 2],
) -> Result<Orientation, PredicateError> {
    let ra = to_rat2(pa)?;
    let rb = to_rat2(pb)?;
    let rc = to_rat2(pc)?;
    let rd = to_rat2(pd)?;

    let row = |p: &[ExactRational; 2]| -> [ExactRational; 3] {
        let dx = &p[0] - &rd[0];
        let dy = &p[1] - &rd[1];
        let lift = &(&dx * &dx) + &(&dy * &dy);
        [dx, dy, lift]
    };

    let m = [row(&ra), row(&rb), row(&rc)];
    Ok(Orientation::from_sign(det3x3_rational(&m).signum()))
}

#[cold]
#[inline(never)]
fn insphere_rational(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    pe: [f64; 3],
) -> Result<Orientation, PredicateError> {
    let ra = to_rat3(pa)?;
    let rb = to_rat3(pb)?;
    let rc = to_rat3(pc)?;
    let rd = to_rat3(pd)?;
    let re = to_rat3(pe)?;

    let row = |p: &[ExactRational; 3]| -> [ExactRational; 4] {
        let dx = &p[0] - &re[0];
        let dy = &p[1] - &re[1];
        let dz = &p[2] - &re[2];
        let lift = &(&dx * &dx) + &(&(&dy * &dy) + &(&dz * &dz));
        [dx, dy, dz, lift]
    };

    let m = [row(&ra), row(&rb), row(&rc), row(&rd)];
    Ok(Orientation::from_sign(det4x4_rational(&m).signum()))
}

#[cfg(test)]
mod tests {
    use super::{
        Orientation, coplanar_3d, incircle, incircle_rational, insphere, insphere_rational,
        orient2d, orient2d_exact_sign, orient2d_rational, orient3d, orient3d_exact_sign,
        orient3d_rational, point_in_segment_2d, segments_intersect_2d,
    };
    use crate::error::PredicateError;

    fn flip(o: Orientation) -> Orientation {
        match o {
            Orientation::Positive => Orientation::Negative,
            Orientation::Zero => Orientation::Zero,
            Orientation::Negative => Orientation::Positive,
        }
    }

    #[test]
    fn orient2d_near_collinear_1ulp_and_exact_crosscheck() -> Result<(), PredicateError> {
        let a = [0.0, 0.0];
        let b = [1.0, 1.0];
        let c_on = [2.0, 2.0];
        let c_above = [2.0, f64::from_bits(2.0_f64.to_bits() + 1)];
        let c_below = [2.0, f64::from_bits(2.0_f64.to_bits() - 1)];

        assert_eq!(orient2d(a, b, c_on)?, Orientation::Zero);
        assert_eq!(orient2d_exact_sign(a, b, c_on)?, Orientation::Zero);
        assert_eq!(orient2d(a, b, c_above)?, Orientation::Positive);
        assert_eq!(orient2d_exact_sign(a, b, c_above)?, Orientation::Positive);
        assert_eq!(orient2d(a, b, c_below)?, Orientation::Negative);
        assert_eq!(orient2d_exact_sign(a, b, c_below)?, Orientation::Negative);

        // Adversarial collinearity around 1 + 1e-16 where naive f64 determinant fails
        let p0 = [1.0 + 3.0 * f64::EPSILON, 1.0 + 5.0 * f64::EPSILON];
        let p1 = [2.0 + 6.0 * f64::EPSILON, 2.0 + 10.0 * f64::EPSILON];
        let p2_exact = [4.0 + 12.0 * f64::EPSILON, 4.0 + 20.0 * f64::EPSILON];
        let p2_up = [p2_exact[0], f64::from_bits(p2_exact[1].to_bits() + 1)];
        let p2_dn = [p2_exact[0], f64::from_bits(p2_exact[1].to_bits() - 1)];

        for &pt in &[p2_exact, p2_up, p2_dn] {
            let expected = orient2d_rational(p0, p1, pt)?;
            assert_eq!(orient2d(p0, p1, pt)?, expected);
            assert_eq!(orient2d_exact_sign(p0, p1, pt)?, expected);
        }
        assert_eq!(orient2d(p0, p1, p2_exact)?, Orientation::Zero);
        assert_eq!(orient2d(p0, p1, p2_up)?, Orientation::Positive);
        assert_eq!(orient2d(p0, p1, p2_dn)?, Orientation::Negative);

        // Permutation anti-symmetry
        let o = orient2d(p0, p1, p2_up)?;
        assert_eq!(orient2d(p1, p0, p2_up)?, flip(o));
        assert_eq!(orient2d(p1, p2_up, p0)?, o);
        assert_eq!(orient2d(p2_up, p1, p0)?, flip(o));
        Ok(())
    }

    #[test]
    fn orient3d_near_coplanar_1ulp_and_antisymmetry() -> Result<(), PredicateError> {
        let a = [1.0 + f64::EPSILON, 0.0, 0.0];
        let b = [0.0, 1.0 + 3.0 * f64::EPSILON, 0.0];
        let c = [0.0, 0.0, 1.0 + 5.0 * f64::EPSILON];
        // Midpoint-like plane point: (a + b) / 2 lies exactly in plane (a, b, c)
        let d_on = [0.5 * a[0], 0.5 * b[1], 0.0];
        let d_up = [d_on[0], d_on[1], f64::from_bits(1)];
        let d_pert = [d_on[0], d_on[1], f64::EPSILON * 0.5];
        let d_neg = [d_on[0], d_on[1], -f64::EPSILON * 0.5];

        for &d in &[d_on, d_up, d_pert, d_neg] {
            let expected = orient3d_rational(a, b, c, d)?;
            assert_eq!(orient3d(a, b, c, d)?, expected);
            assert_eq!(orient3d_exact_sign(a, b, c, d)?, expected);
        }
        assert_eq!(orient3d(a, b, c, d_on)?, Orientation::Zero);
        assert!(coplanar_3d(a, b, c, d_on)?);
        assert!(!coplanar_3d(a, b, c, d_pert)?);

        // Anti-symmetry across swaps
        let o = orient3d(a, b, c, d_pert)?;
        assert_ne!(o, Orientation::Zero);
        assert_eq!(orient3d(b, a, c, d_pert)?, flip(o));
        assert_eq!(orient3d(b, c, a, d_pert)?, o);
        assert_eq!(orient3d(a, b, d_pert, c)?, flip(o));
        Ok(())
    }

    #[test]
    fn incircle_near_cocircular_and_antisymmetry() -> Result<(), PredicateError> {
        // Unit circle points (1,0), (0,1), (-1,0), (0,-1)
        let a = [1.0, 0.0];
        let b = [0.0, 1.0];
        let c = [-1.0, 0.0];
        let d_on = [0.0, -1.0];
        let d_in = [0.0, f64::from_bits((-1.0_f64).to_bits() - 1)]; // closer to origin
        let d_out = [0.0, f64::from_bits((-1.0_f64).to_bits() + 1)]; // farther from origin

        assert_eq!(incircle(a, b, c, d_on)?, Orientation::Zero);
        assert_eq!(incircle(a, b, c, d_in)?, Orientation::Positive);
        assert_eq!(incircle(a, b, c, d_out)?, Orientation::Negative);

        // Pythagorean triple circle: (3,4), (-3,4), (-3,-4), (5,0) all have norm^2 = 25
        let p0 = [3.0, 4.0];
        let p1 = [-3.0, 4.0];
        let p2 = [-3.0, -4.0];
        let p3_on = [5.0, 0.0];
        let p3_in = [f64::from_bits(5.0_f64.to_bits() - 1), 0.0];
        let p3_out = [f64::from_bits(5.0_f64.to_bits() + 1), 0.0];

        for &q in &[p3_on, p3_in, p3_out] {
            assert_eq!(incircle(p0, p1, p2, q)?, incircle_rational(p0, p1, p2, q)?);
        }
        assert_eq!(incircle(p0, p1, p2, p3_on)?, Orientation::Zero);
        assert_eq!(incircle(p0, p1, p2, p3_in)?, Orientation::Positive);
        assert_eq!(incircle(p0, p1, p2, p3_out)?, Orientation::Negative);

        // Permutation anti-symmetry
        let o = incircle(p0, p1, p2, p3_in)?;
        assert_eq!(incircle(p1, p0, p2, p3_in)?, flip(o));
        assert_eq!(incircle(p1, p2, p0, p3_in)?, o);
        Ok(())
    }

    #[test]
    fn insphere_near_cospherical_and_antisymmetry() -> Result<(), PredicateError> {
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let c = [0.0, 0.0, 1.0];
        let d = [0.0, 0.0, -1.0];
        assert_eq!(orient3d(a, b, c, d)?, Orientation::Positive);

        let e_on = [-1.0, 0.0, 0.0];
        let e_in = [f64::from_bits((-1.0_f64).to_bits() - 1), 0.0, 0.0];
        let e_out = [f64::from_bits((-1.0_f64).to_bits() + 1), 0.0, 0.0];

        for &e in &[e_on, e_in, e_out] {
            assert_eq!(insphere(a, b, c, d, e)?, insphere_rational(a, b, c, d, e)?);
        }
        assert_eq!(insphere(a, b, c, d, e_on)?, Orientation::Zero);
        assert_eq!(insphere(a, b, c, d, e_in)?, Orientation::Positive);
        assert_eq!(insphere(a, b, c, d, e_out)?, Orientation::Negative);

        // Shifted 1e-16 perturbed sphere on integer points of radius 3 (norm^2 = 9)
        let s0 = [2.0, 2.0, 1.0];
        let s1 = [2.0, -2.0, 1.0];
        let s2 = [-2.0, 2.0, 1.0];
        let s3 = [0.0, 0.0, -3.0];
        let s4_on = [1.0, 2.0, 2.0];
        let s4_in = [1.0, 2.0, f64::from_bits(2.0_f64.to_bits() - 1)];
        let s4_out = [1.0, 2.0, f64::from_bits(2.0_f64.to_bits() + 1)];

        for &e in &[s4_on, s4_in, s4_out] {
            assert_eq!(
                insphere(s0, s1, s2, s3, e)?,
                insphere_rational(s0, s1, s2, s3, e)?
            );
        }

        // Permutation anti-symmetry
        let o = insphere(a, b, c, d, e_in)?;
        assert_eq!(insphere(b, a, c, d, e_in)?, flip(o));
        assert_eq!(insphere(a, b, c, e_in, d)?, flip(o));
        Ok(())
    }

    #[test]
    fn extreme_exponents_and_non_finite_inputs() -> Result<(), PredicateError> {
        let tiny = 2.0_f64.powi(-900);
        let huge = 2.0_f64.powi(900);

        for scale in [tiny, huge, f64::MIN_POSITIVE, f64::from_bits(1)] {
            assert_eq!(
                orient2d([0.0, 0.0], [scale, 0.0], [0.0, scale])?,
                Orientation::Positive
            );
            assert_eq!(
                orient2d([0.0, 0.0], [scale, scale], [scale, scale])?,
                Orientation::Zero
            );
            assert_eq!(
                orient3d(
                    [scale, 0.0, 0.0],
                    [0.0, scale, 0.0],
                    [0.0, 0.0, scale],
                    [0.0, 0.0, 0.0],
                )?,
                Orientation::Positive
            );
            assert_eq!(
                incircle([scale, 0.0], [0.0, scale], [-scale, 0.0], [0.0, 0.0])?,
                Orientation::Positive
            );
            assert_eq!(
                insphere(
                    [scale, 0.0, 0.0],
                    [0.0, scale, 0.0],
                    [0.0, 0.0, scale],
                    [0.0, 0.0, -scale],
                    [0.0, 0.0, 0.0],
                )?,
                Orientation::Positive
            );
        }

        assert_eq!(
            orient2d([f64::NAN, 0.0], [1.0, 0.0], [0.0, 1.0]),
            Err(PredicateError::NonFiniteInput)
        );
        assert_eq!(
            orient3d(
                [f64::INFINITY, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0]
            ),
            Err(PredicateError::NonFiniteInput)
        );
        assert_eq!(
            incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [f64::NEG_INFINITY, 0.0]),
            Err(PredicateError::NonFiniteInput)
        );
        assert_eq!(
            insphere(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, f64::NAN, 0.0]
            ),
            Err(PredicateError::NonFiniteInput)
        );
        Ok(())
    }

    #[test]
    fn segment_helpers_cover_all_configurations() -> Result<(), PredicateError> {
        // point_in_segment_2d
        assert!(point_in_segment_2d([0.5, 0.5], [0.0, 0.0], [1.0, 1.0])?);
        assert!(point_in_segment_2d([0.0, 0.0], [0.0, 0.0], [1.0, 1.0])?);
        assert!(!point_in_segment_2d([1.5, 1.5], [0.0, 0.0], [1.0, 1.0])?);
        assert!(!point_in_segment_2d(
            [0.5, 0.5 + f64::EPSILON],
            [0.0, 0.0],
            [1.0, 1.0]
        )?);
        assert!(point_in_segment_2d([2.0, 3.0], [2.0, 3.0], [2.0, 3.0])?);
        assert!(!point_in_segment_2d([2.0, 3.1], [2.0, 3.0], [2.0, 3.0])?);

        // Proper crossing
        assert!(segments_intersect_2d(
            [0.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [2.0, 0.0]
        )?);
        // T-junction
        assert!(segments_intersect_2d(
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [1.0, 2.0]
        )?);
        // Collinear overlap
        assert!(segments_intersect_2d(
            [0.0, 0.0],
            [3.0, 0.0],
            [1.0, 0.0],
            [5.0, 0.0]
        )?);
        // Collinear disjoint
        assert!(!segments_intersect_2d(
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0]
        )?);
        // Zero-length on segment & off segment
        assert!(segments_intersect_2d(
            [0.0, 0.0],
            [2.0, 2.0],
            [1.0, 1.0],
            [1.0, 1.0]
        )?);
        assert!(!segments_intersect_2d(
            [0.0, 0.0],
            [2.0, 2.0],
            [1.0, 1.1],
            [1.0, 1.1]
        )?);
        // Disjoint crossing lines whose segments do not reach intersection
        assert!(!segments_intersect_2d(
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, -1.0],
            [2.0, 1.0]
        )?);
        Ok(())
    }

    #[test]
    fn stage_d_tail_cancellation_cases() -> Result<(), PredicateError> {
        let tiny_tail = 2.0_f64.powi(-60);

        // orient2d Stage D: non-zero difference tails with collinear/near-collinear points
        assert_eq!(
            orient2d([tiny_tail, tiny_tail], [1.0, 1.0], [2.0, 2.0])?,
            Orientation::Zero
        );
        assert_eq!(
            orient2d([tiny_tail, 2.0 * tiny_tail], [1.0, 1.0], [2.0, 2.0])?,
            Orientation::Positive
        );
        assert_eq!(
            orient2d([tiny_tail, 2.0 * tiny_tail], [1.0, 1.0], [2.0, 2.0])?,
            orient2d_rational([tiny_tail, 2.0 * tiny_tail], [1.0, 1.0], [2.0, 2.0])?
        );

        // orient3d Stage D: plane z = x - y shifted so difference tails cancel
        assert_eq!(
            orient3d(
                [tiny_tail, 0.0, tiny_tail],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, -1.0],
                [1.0, 1.0, 0.0],
            )?,
            Orientation::Zero
        );
        assert_eq!(
            orient3d(
                [tiny_tail, 0.0, 2.0 * tiny_tail],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, -1.0],
                [1.0, 1.0, 0.0],
            )?,
            orient3d_rational(
                [tiny_tail, 0.0, 2.0 * tiny_tail],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, -1.0],
                [1.0, 1.0, 0.0],
            )?
        );

        // incircle Stage D: exact cocircular rectangle [2^-60, 1] x [0, 1] with non-zero tails
        let ra = [tiny_tail, 0.0];
        let rb = [1.0, 0.0];
        let rc = [1.0, 1.0];
        let rd = [tiny_tail, 1.0];
        assert_eq!(incircle(ra, rb, rc, rd)?, Orientation::Zero);
        assert_eq!(
            incircle(ra, rb, rc, [2.0 * tiny_tail, 1.0])?,
            incircle_rational(ra, rb, rc, [2.0 * tiny_tail, 1.0])?
        );

        // insphere Stage D: exact cospherical box [2^-60, 1] x [0, 1] x [0, 1] with non-zero tails
        let ba = [tiny_tail, 0.0, 0.0];
        let bb = [1.0, 0.0, 0.0];
        let bc = [1.0, 1.0, 0.0];
        let bd = [tiny_tail, 0.0, 1.0];
        let be = [tiny_tail, 1.0, 1.0];
        assert_eq!(insphere(ba, bb, bc, bd, be)?, Orientation::Zero);
        assert_eq!(
            insphere(ba, bb, bc, bd, [2.0 * tiny_tail, 1.0, 1.0])?,
            insphere_rational(ba, bb, bc, bd, [2.0 * tiny_tail, 1.0, 1.0])?
        );
        Ok(())
    }

    #[test]
    fn zero_permanent_exact_zero_predicates() -> Result<(), PredicateError> {
        assert_eq!(
            orient2d([2000.0, 0.0], [3250.0, 0.0], [2000.0, 0.0])?,
            Orientation::Zero
        );
        assert_eq!(
            orient3d(
                [2000.0, 0.0, 300.0],
                [3250.0, 0.0, 0.0],
                [2000.0, 0.0, 0.0],
                [2000.0, 0.0, 600.0],
            )?,
            Orientation::Zero
        );
        assert_eq!(
            incircle([0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0])?,
            Orientation::Zero
        );
        assert_eq!(
            insphere(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 2.0, 0.0],
            )?,
            Orientation::Zero
        );
        Ok(())
    }
}
