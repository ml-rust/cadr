//! Exact arbitrary-precision integer, rational, and 3D plane intersection arithmetic.

use std::cmp::Ordering;
use std::ops::{Add, Mul, Neg, Sub};

use crate::error::PredicateError;

/// Arbitrary-precision signed integer represented as sign + little-endian base-`2^64` limbs.
///
/// Canonical invariants:
/// - Zero is represented by `sign == 0` and empty `limbs`.
/// - Non-zero integers have `sign` in `{-1, 1}` and a non-empty `limbs` vector whose
///   most significant limb is non-zero.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactInt {
    sign: i8,
    limbs: Vec<u64>,
}

impl Default for ExactInt {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl From<i64> for ExactInt {
    #[inline]
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<u64> for ExactInt {
    #[inline]
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl From<u128> for ExactInt {
    #[inline]
    fn from(value: u128) -> Self {
        Self::from_u128(value)
    }
}

impl ExactInt {
    /// Creates `0`.
    #[inline]
    pub const fn zero() -> Self {
        Self {
            sign: 0,
            limbs: Vec::new(),
        }
    }

    /// Creates `1`.
    #[inline]
    pub fn one() -> Self {
        Self {
            sign: 1,
            limbs: vec![1],
        }
    }

    /// Creates an [`ExactInt`] from a signed `i64`.
    #[inline]
    pub fn from_i64(value: i64) -> Self {
        match value.cmp(&0) {
            Ordering::Equal => Self::zero(),
            Ordering::Greater => Self {
                sign: 1,
                limbs: vec![value.unsigned_abs()],
            },
            Ordering::Less => Self {
                sign: -1,
                limbs: vec![value.unsigned_abs()],
            },
        }
    }

    /// Creates an [`ExactInt`] from an unsigned `u64`.
    #[inline]
    pub fn from_u64(value: u64) -> Self {
        if value == 0 {
            Self::zero()
        } else {
            Self {
                sign: 1,
                limbs: vec![value],
            }
        }
    }

    /// Creates an [`ExactInt`] from an unsigned `u128`.
    #[inline]
    pub fn from_u128(value: u128) -> Self {
        if value == 0 {
            return Self::zero();
        }
        let lo = value as u64;
        let hi = (value >> 64) as u64;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { sign: 1, limbs }
    }

    /// Returns `true` if `self == 0`.
    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.sign == 0
    }

    /// Returns `true` if `self == 1`.
    #[inline]
    fn is_one(&self) -> bool {
        self.sign == 1 && self.limbs.as_slice() == [1]
    }

    fn pow2(bits: usize) -> Self {
        let word_shift = bits / 64;
        let bit_shift = (bits % 64) as u32;
        let mut limbs = vec![0u64; word_shift + 1];
        if let Some(slot) = limbs.last_mut() {
            *slot = 1u64 << bit_shift;
        }
        Self { sign: 1, limbs }
    }

    /// Returns `-1`, `0`, or `1` according to the sign of `self`.
    #[inline]
    pub const fn signum(&self) -> i8 {
        self.sign
    }

    /// Returns the little-endian magnitude limbs (`limbs[0]` is least significant).
    #[inline]
    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    /// Returns the absolute value `|self|`.
    #[inline]
    pub fn abs(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: 1,
                limbs: self.limbs.clone(),
            }
        }
    }

    /// Returns `-self`.
    #[inline]
    pub fn neg(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: -self.sign,
                limbs: self.limbs.clone(),
            }
        }
    }

    /// Number of significant bits in `|self|` (`0` for `0`).
    #[inline]
    pub fn bit_len(&self) -> usize {
        bit_len_mag(&self.limbs)
    }

    /// Number of trailing zero bits in `|self|` (`0` for `0`).
    #[inline]
    pub fn trailing_zeros(&self) -> usize {
        trailing_zeros_mag(&self.limbs)
    }

    /// Shifts `self` left by `bits` bits (`self * 2^bits`).
    pub fn shl_bits(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        Self {
            sign: self.sign,
            limbs: shl_mag(&self.limbs, bits),
        }
    }

    /// Shifts the magnitude of `self` right by `bits` bits, preserving sign
    /// (`0` if all bits shift out).
    pub fn shr_bits(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let limbs = shr_mag(&self.limbs, bits);
        if limbs.is_empty() {
            Self::zero()
        } else {
            Self {
                sign: self.sign,
                limbs,
            }
        }
    }

    /// Computes truncated quotient and remainder `(q, r)` such that `self == q * rhs + r`
    /// and `|r| < |rhs|`.
    ///
    /// Returns [`PredicateError::DivisionByZero`] if `rhs == 0`.
    pub fn div_rem(&self, rhs: &Self) -> Result<(Self, Self), PredicateError> {
        if rhs.is_zero() {
            return Err(PredicateError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok((Self::zero(), Self::zero()));
        }
        let (q_mag, r_mag) = div_rem_mag(&self.limbs, &rhs.limbs);
        let q = if q_mag.is_empty() {
            Self::zero()
        } else {
            Self {
                sign: self.sign * rhs.sign,
                limbs: q_mag,
            }
        };
        let r = if r_mag.is_empty() {
            Self::zero()
        } else {
            Self {
                sign: self.sign,
                limbs: r_mag,
            }
        };
        Ok((q, r))
    }

    /// Computes the non-negative greatest common divisor via Stein's binary GCD algorithm.
    pub fn gcd(a: &Self, b: &Self) -> Self {
        if a.is_zero() {
            return b.abs();
        }
        if b.is_zero() {
            return a.abs();
        }
        let tz_a = trailing_zeros_mag(&a.limbs);
        let tz_b = trailing_zeros_mag(&b.limbs);
        let shift = tz_a.min(tz_b);
        let mut u = shr_mag(&a.limbs, tz_a);
        let mut v = shr_mag(&b.limbs, tz_b);

        loop {
            match cmp_mag(&u, &v) {
                Ordering::Equal => break,
                Ordering::Greater => std::mem::swap(&mut u, &mut v),
                Ordering::Less => {}
            }
            sub_mag_in_place(&mut v, &u);
            let tz = trailing_zeros_mag(&v);
            if tz > 0 {
                shr_mag_in_place(&mut v, tz);
            }
        }

        let limbs = shl_mag(&u, shift);
        if limbs.is_empty() {
            Self::zero()
        } else {
            Self { sign: 1, limbs }
        }
    }

    fn from_signed_mag(sign: i8, mut limbs: Vec<u64>) -> Self {
        trim_zeros(&mut limbs);
        if limbs.is_empty() || sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: if sign > 0 { 1 } else { -1 },
                limbs,
            }
        }
    }
}

impl Ord for ExactInt {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match self.sign.cmp(&other.sign) {
            Ordering::Equal => match self.sign {
                0 => Ordering::Equal,
                1 => cmp_mag(&self.limbs, &other.limbs),
                _ => cmp_mag(&other.limbs, &self.limbs),
            },
            ord => ord,
        }
    }
}

impl PartialOrd for ExactInt {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for ExactInt {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        if self.sign == 0 {
            self
        } else {
            Self {
                sign: -self.sign,
                limbs: self.limbs,
            }
        }
    }
}

impl Neg for &ExactInt {
    type Output = ExactInt;

    #[inline]
    fn neg(self) -> Self::Output {
        ExactInt::neg(self)
    }
}

impl Add for &ExactInt {
    type Output = ExactInt;

    fn add(self, rhs: Self) -> Self::Output {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if self.sign == rhs.sign {
            ExactInt::from_signed_mag(self.sign, add_mag(&self.limbs, &rhs.limbs))
        } else {
            match cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => ExactInt::zero(),
                Ordering::Greater => {
                    ExactInt::from_signed_mag(self.sign, sub_mag(&self.limbs, &rhs.limbs))
                }
                Ordering::Less => {
                    ExactInt::from_signed_mag(rhs.sign, sub_mag(&rhs.limbs, &self.limbs))
                }
            }
        }
    }
}

impl Add for ExactInt {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        &self + &rhs
    }
}

impl Add<&ExactInt> for ExactInt {
    type Output = Self;

    #[inline]
    fn add(self, rhs: &Self) -> Self::Output {
        &self + rhs
    }
}

impl Add<ExactInt> for &ExactInt {
    type Output = ExactInt;

    #[inline]
    fn add(self, rhs: ExactInt) -> Self::Output {
        self + &rhs
    }
}

impl Sub for &ExactInt {
    type Output = ExactInt;

    fn sub(self, rhs: Self) -> Self::Output {
        if rhs.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return -rhs;
        }
        if self.sign != rhs.sign {
            ExactInt::from_signed_mag(self.sign, add_mag(&self.limbs, &rhs.limbs))
        } else {
            match cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => ExactInt::zero(),
                Ordering::Greater => {
                    ExactInt::from_signed_mag(self.sign, sub_mag(&self.limbs, &rhs.limbs))
                }
                Ordering::Less => {
                    ExactInt::from_signed_mag(-self.sign, sub_mag(&rhs.limbs, &self.limbs))
                }
            }
        }
    }
}

impl Sub for ExactInt {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        if rhs.is_zero() {
            return self;
        }
        if self.is_zero() {
            return -rhs;
        }
        &self - &rhs
    }
}

impl Sub<&ExactInt> for ExactInt {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: &Self) -> Self::Output {
        &self - rhs
    }
}

impl Sub<ExactInt> for &ExactInt {
    type Output = ExactInt;

    #[inline]
    fn sub(self, rhs: ExactInt) -> Self::Output {
        self - &rhs
    }
}

impl Mul for &ExactInt {
    type Output = ExactInt;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.is_zero() || rhs.is_zero() {
            return ExactInt::zero();
        }
        ExactInt::from_signed_mag(self.sign * rhs.sign, mul_mag(&self.limbs, &rhs.limbs))
    }
}

impl Mul for ExactInt {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

impl Mul<&ExactInt> for ExactInt {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: &Self) -> Self::Output {
        &self * rhs
    }
}

impl Mul<ExactInt> for &ExactInt {
    type Output = ExactInt;

    #[inline]
    fn mul(self, rhs: ExactInt) -> Self::Output {
        self * &rhs
    }
}

fn trim_zeros(limbs: &mut Vec<u64>) {
    while limbs.last().is_some_and(|&v| v == 0) {
        limbs.pop();
    }
}

fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for (la, lb) in a.iter().zip(b.iter()).rev() {
                match la.cmp(lb) {
                    Ordering::Equal => {}
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn bit_len_mag(limbs: &[u64]) -> usize {
    let Some(&top) = limbs.last() else {
        return 0;
    };
    (limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize)
}

fn trailing_zeros_mag(limbs: &[u64]) -> usize {
    for (idx, &limb) in limbs.iter().enumerate() {
        if limb != 0 {
            return idx * 64 + limb.trailing_zeros() as usize;
        }
    }
    0
}

fn shl_mag(limbs: &[u64], bits: usize) -> Vec<u64> {
    if limbs.is_empty() {
        return Vec::new();
    }
    if bits == 0 {
        return limbs.to_vec();
    }
    let word_shift = bits / 64;
    let bit_shift = (bits % 64) as u32;
    let extra = usize::from(bit_shift > 0);
    let mut out = vec![0u64; word_shift + limbs.len() + extra];
    if bit_shift == 0 {
        if let Some(dst) = out.get_mut(word_shift..) {
            dst.copy_from_slice(limbs);
        }
    } else {
        let mut carry = 0u64;
        for (i, &limb) in limbs.iter().enumerate() {
            if let Some(slot) = out.get_mut(word_shift + i) {
                *slot = (limb << bit_shift) | carry;
            }
            carry = limb >> (64 - bit_shift);
        }
        if carry != 0
            && let Some(slot) = out.get_mut(word_shift + limbs.len())
        {
            *slot = carry;
        }
    }
    trim_zeros(&mut out);
    out
}

fn shr_mag(limbs: &[u64], bits: usize) -> Vec<u64> {
    if limbs.is_empty() {
        return Vec::new();
    }
    if bits == 0 {
        return limbs.to_vec();
    }
    let word_shift = bits / 64;
    if word_shift >= limbs.len() {
        return Vec::new();
    }
    let bit_shift = (bits % 64) as u32;
    let mut out = if bit_shift == 0 {
        limbs.get(word_shift..).unwrap_or(&[]).to_vec()
    } else {
        let mut v = Vec::with_capacity(limbs.len() - word_shift);
        for i in word_shift..limbs.len() {
            let lo = limbs.get(i).copied().unwrap_or(0) >> bit_shift;
            let hi = limbs.get(i + 1).map_or(0, |&next| next << (64 - bit_shift));
            v.push(lo | hi);
        }
        v
    };
    trim_zeros(&mut out);
    out
}

fn shr1_mag_in_place(limbs: &mut Vec<u64>) {
    let mut carry = 0u64;
    for limb in limbs.iter_mut().rev() {
        let next_carry = (*limb & 1) << 63;
        *limb = (*limb >> 1) | carry;
        carry = next_carry;
    }
    trim_zeros(limbs);
}

fn shr_mag_in_place(limbs: &mut Vec<u64>, bits: usize) {
    if limbs.is_empty() || bits == 0 {
        return;
    }
    let word_shift = bits / 64;
    if word_shift >= limbs.len() {
        limbs.clear();
        return;
    }
    let bit_shift = (bits % 64) as u32;
    let new_len = limbs.len() - word_shift;
    if bit_shift == 0 {
        limbs.copy_within(word_shift.., 0);
    } else {
        for i in 0..new_len {
            let lo = limbs.get(word_shift + i).copied().unwrap_or(0) >> bit_shift;
            let hi = limbs
                .get(word_shift + i + 1)
                .map_or(0, |&next| next << (64 - bit_shift));
            if let Some(slot) = limbs.get_mut(i) {
                *slot = lo | hi;
            }
        }
    }
    limbs.truncate(new_len);
    trim_zeros(limbs);
}

fn sub_mag_in_place(a: &mut Vec<u64>, b: &[u64]) {
    let mut borrow: u128 = 0;
    for (i, slot) in a.iter_mut().enumerate() {
        let av = u128::from(*slot);
        let bv = u128::from(b.get(i).copied().unwrap_or(0)) + borrow;
        if av >= bv {
            *slot = (av - bv) as u64;
            borrow = 0;
        } else {
            *slot = ((1u128 << 64) + av - bv) as u64;
            borrow = 1;
        }
        if borrow == 0 && i + 1 >= b.len() {
            break;
        }
    }
    trim_zeros(a);
}

fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let max_len = a.len().max(b.len());
    let mut out = Vec::with_capacity(max_len + 1);
    let mut carry: u128 = 0;
    for i in 0..max_len {
        let av = u128::from(a.get(i).copied().unwrap_or(0));
        let bv = u128::from(b.get(i).copied().unwrap_or(0));
        let sum = av + bv + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    trim_zeros(&mut out);
    out
}

fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow: u128 = 0;
    for i in 0..a.len() {
        let av = u128::from(a.get(i).copied().unwrap_or(0));
        let bv = u128::from(b.get(i).copied().unwrap_or(0)) + borrow;
        if av >= bv {
            out.push((av - bv) as u64);
            borrow = 0;
        } else {
            out.push(((1u128 << 64) + av - bv) as u64);
            borrow = 1;
        }
    }
    trim_zeros(&mut out);
    out
}

fn mul_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        let ai_u = u128::from(ai);
        let mut carry: u128 = 0;
        for (j, &bj) in b.iter().enumerate() {
            let cur = u128::from(out.get(i + j).copied().unwrap_or(0));
            let prod = ai_u * u128::from(bj) + cur + carry;
            if let Some(slot) = out.get_mut(i + j) {
                *slot = prod as u64;
            }
            carry = prod >> 64;
        }
        if let Some(slot) = out.get_mut(i + b.len()) {
            *slot = (u128::from(*slot) + carry) as u64;
        }
    }
    trim_zeros(&mut out);
    out
}

fn div_rem_mag(a: &[u64], b: &[u64]) -> (Vec<u64>, Vec<u64>) {
    match cmp_mag(a, b) {
        Ordering::Less => return (Vec::new(), a.to_vec()),
        Ordering::Equal => return (vec![1], Vec::new()),
        Ordering::Greater => {}
    }

    if b.len() == 1
        && let Some(&b0) = b.first()
    {
        let d = u128::from(b0);
        let mut q = vec![0u64; a.len()];
        let mut rem: u128 = 0;
        for i in (0..a.len()).rev() {
            let cur = (rem << 64) | u128::from(a.get(i).copied().unwrap_or(0));
            if let Some(slot) = q.get_mut(i) {
                *slot = (cur / d) as u64;
            }
            rem = cur % d;
        }
        trim_zeros(&mut q);
        let r = if rem == 0 {
            Vec::new()
        } else {
            vec![rem as u64]
        };
        return (q, r);
    }

    let a_bits = bit_len_mag(a);
    let b_bits = bit_len_mag(b);
    let shift = a_bits.saturating_sub(b_bits);
    let mut divisor = shl_mag(b, shift);
    let mut rem = a.to_vec();
    let mut q = vec![0u64; shift / 64 + 1];

    for s in (0..=shift).rev() {
        if cmp_mag(&rem, &divisor) != Ordering::Less {
            sub_mag_in_place(&mut rem, &divisor);
            if let Some(slot) = q.get_mut(s / 64) {
                *slot |= 1u64 << (s % 64);
            }
        }
        if s > 0 {
            shr1_mag_in_place(&mut divisor);
        }
    }

    trim_zeros(&mut q);
    trim_zeros(&mut rem);
    (q, rem)
}

/// Canonical exact rational number `num / den`.
///
/// Invariants:
/// - `den > 0`
/// - `gcd(|num|, den) == 1`
/// - Zero is canonically `0 / 1`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactRational {
    num: ExactInt,
    den: ExactInt,
}

impl Default for ExactRational {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl From<i64> for ExactRational {
    #[inline]
    fn from(value: i64) -> Self {
        Self {
            num: ExactInt::from_i64(value),
            den: ExactInt::one(),
        }
    }
}

impl From<ExactInt> for ExactRational {
    #[inline]
    fn from(value: ExactInt) -> Self {
        Self {
            num: value,
            den: ExactInt::one(),
        }
    }
}

impl ExactRational {
    /// Creates `0 / 1`.
    #[inline]
    pub fn zero() -> Self {
        Self {
            num: ExactInt::zero(),
            den: ExactInt::one(),
        }
    }

    /// Creates `1 / 1`.
    #[inline]
    pub fn one() -> Self {
        Self {
            num: ExactInt::one(),
            den: ExactInt::one(),
        }
    }

    /// Creates a reduced [`ExactRational`] from `num / den`.
    ///
    /// Returns [`PredicateError::DivisionByZero`] if `den == 0`.
    pub fn new(mut num: ExactInt, mut den: ExactInt) -> Result<Self, PredicateError> {
        if den.is_zero() {
            return Err(PredicateError::DivisionByZero);
        }
        if num.is_zero() {
            return Ok(Self::zero());
        }
        if den.signum() < 0 {
            num = -num;
            den = -den;
        }
        let g = ExactInt::gcd(&num, &den);
        if !g.is_one() {
            (num, _) = num.div_rem(&g)?;
            (den, _) = den.div_rem(&g)?;
        }
        Ok(Self { num, den })
    }

    /// Converts any finite `f64` into its exact canonical [`ExactRational`] via IEEE-754
    /// bit decomposition.
    ///
    /// Handles normal numbers, subnormals, and `-0.0` (mapped to `0 / 1`), stripping trailing
    /// binary zeros so no GCD computation is required.
    ///
    /// Returns [`PredicateError::NonFiniteInput`] if `x` is `NaN` or infinite.
    pub fn from_f64(x: f64) -> Result<Self, PredicateError> {
        if !x.is_finite() {
            return Err(PredicateError::NonFiniteInput);
        }
        if x == 0.0 {
            return Ok(Self::zero());
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac_bits = bits & ((1u64 << 52) - 1);

        let (mantissa, exp) = if exp_bits == 0 {
            (frac_bits, -1074_i32)
        } else {
            ((1u64 << 52) | frac_bits, exp_bits - 1075_i32)
        };

        let tz = mantissa.trailing_zeros() as i32;
        let odd_m = mantissa >> tz;
        let shifted_exp = exp + tz;

        let base_num = ExactInt::from_u64(odd_m);
        if shifted_exp >= 0 {
            let mag = base_num.shl_bits(shifted_exp as usize);
            Ok(Self {
                num: if neg { -mag } else { mag },
                den: ExactInt::one(),
            })
        } else {
            let den = ExactInt::pow2((-shifted_exp) as usize);
            Ok(Self {
                num: if neg { -base_num } else { base_num },
                den,
            })
        }
    }

    /// Converts `self` to the closest IEEE-754 `f64` using exact round-to-nearest-ties-to-even,
    /// including subnormals, exponent carry, overflow to infinity, and underflow to zero.
    pub fn to_f64_nearest(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let neg = self.num.signum() < 0;
        let n = self.num.abs();
        let d = &self.den;

        let n_bits = n.bit_len() as isize;
        let d_bits = d.bit_len() as isize;
        let est = n_bits - d_bits;

        let ge_est = if est >= 0 {
            n >= d.shl_bits(est as usize)
        } else {
            n.shl_bits((-est) as usize) >= *d
        };
        let e = if ge_est { est } else { est - 1 };

        if e >= 1024 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if e < -1075 {
            return if neg { -0.0 } else { 0.0 };
        }

        let shift_exp = (e - 52).max(-1074);
        let (q_mag, r_mag, den_cmp) = if shift_exp <= 0 {
            let num_scaled = n.shl_bits((-shift_exp) as usize);
            let (q, r) = div_rem_mag(&num_scaled.limbs, &d.limbs);
            (q, r, None)
        } else {
            let den_scaled = d.shl_bits(shift_exp as usize);
            let (q, r) = div_rem_mag(&n.limbs, &den_scaled.limbs);
            (q, r, Some(den_scaled))
        };

        let q_u64 = q_mag.first().copied().unwrap_or(0);
        let two_r = shl_mag(&r_mag, 1);
        let den_limbs = den_cmp.as_ref().map_or(d.limbs(), ExactInt::limbs);
        let round_up = match cmp_mag(&two_r, den_limbs) {
            Ordering::Greater => true,
            Ordering::Equal => (q_u64 & 1) == 1,
            Ordering::Less => false,
        };
        let m = if round_up { q_u64 + 1 } else { q_u64 };
        if m == 0 {
            return if neg { -0.0 } else { 0.0 };
        }

        let mag_bits = if shift_exp == -1074 {
            m
        } else {
            let (eff_e, mant) = if m == (1u64 << 53) {
                (e + 1, 1u64 << 52)
            } else {
                (e, m)
            };
            if eff_e >= 1024 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
            let exp_bits = (eff_e + 1023) as u64;
            let frac_bits = mant & ((1u64 << 52) - 1);
            (exp_bits << 52) | frac_bits
        };

        let bits = if neg {
            mag_bits | (1u64 << 63)
        } else {
            mag_bits
        };
        f64::from_bits(bits)
    }

    /// Returns `true` if `self == 0`.
    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Returns `-1`, `0`, or `1`.
    #[inline]
    pub const fn signum(&self) -> i8 {
        self.num.signum()
    }

    /// Returns `|self|`.
    #[inline]
    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    /// Returns `-self`.
    #[inline]
    pub fn neg(&self) -> Self {
        Self {
            num: -(&self.num),
            den: self.den.clone(),
        }
    }

    /// Returns the reduced numerator.
    #[inline]
    pub fn numerator(&self) -> &ExactInt {
        &self.num
    }

    /// Returns the strictly positive reduced denominator.
    #[inline]
    pub fn denominator(&self) -> &ExactInt {
        &self.den
    }

    /// Divides `self` by `rhs`, returning [`PredicateError::DivisionByZero`] if `rhs == 0`.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self, PredicateError> {
        if rhs.is_zero() {
            return Err(PredicateError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let g1 = ExactInt::gcd(&self.num, &rhs.num);
        let g2 = ExactInt::gcd(&self.den, &rhs.den);
        let (a_num, _) = self.num.div_rem(&g1)?;
        let (b_num, _) = rhs.num.div_rem(&g1)?;
        let (a_den, _) = self.den.div_rem(&g2)?;
        let (b_den, _) = rhs.den.div_rem(&g2)?;

        let mut num = &a_num * &b_den;
        let mut den = &a_den * &b_num;
        if den.signum() < 0 {
            num = -num;
            den = -den;
        }
        Ok(Self { num, den })
    }
}

impl Ord for ExactRational {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match self.signum().cmp(&other.signum()) {
            Ordering::Equal => {
                if self.is_zero() {
                    Ordering::Equal
                } else if self.den == other.den {
                    self.num.cmp(&other.num)
                } else {
                    (&self.num * &other.den).cmp(&(&other.num * &self.den))
                }
            }
            ord => ord,
        }
    }
}

impl PartialOrd for ExactRational {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for ExactRational {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Neg for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn neg(self) -> Self::Output {
        ExactRational::neg(self)
    }
}

fn add_sub_rational(lhs: &ExactRational, rhs: &ExactRational, negate_rhs: bool) -> ExactRational {
    if lhs.is_zero() {
        return if negate_rhs { -rhs } else { rhs.clone() };
    }
    if rhs.is_zero() {
        return lhs.clone();
    }
    if lhs.den == rhs.den {
        let sum = if negate_rhs {
            &lhs.num - &rhs.num
        } else {
            &lhs.num + &rhs.num
        };
        if sum.is_zero() {
            return ExactRational::zero();
        }
        if lhs.den.is_one() {
            return ExactRational {
                num: sum,
                den: ExactInt::one(),
            };
        }
        let g = ExactInt::gcd(&sum, &lhs.den);
        if g.is_one() {
            return ExactRational {
                num: sum,
                den: lhs.den.clone(),
            };
        }
        let num = exact_div_no_err(&sum, &g);
        let den = exact_div_no_err(&lhs.den, &g);
        return ExactRational { num, den };
    }
    let g = ExactInt::gcd(&lhs.den, &rhs.den);
    if g.is_one() {
        let a = &lhs.num * &rhs.den;
        let b = &rhs.num * &lhs.den;
        let num = if negate_rhs { &a - &b } else { &a + &b };
        if num.is_zero() {
            return ExactRational::zero();
        }
        return ExactRational {
            num,
            den: &lhs.den * &rhs.den,
        };
    }
    let d1_red = exact_div_no_err(&lhs.den, &g);
    let d2_red = exact_div_no_err(&rhs.den, &g);
    let a = &lhs.num * &d2_red;
    let b = &rhs.num * &d1_red;
    let t = if negate_rhs { &a - &b } else { &a + &b };
    if t.is_zero() {
        return ExactRational::zero();
    }
    let g2 = ExactInt::gcd(&t, &g);
    let num = exact_div_no_err(&t, &g2);
    let g_red = exact_div_no_err(&g, &g2);
    let den = &(&d1_red * &d2_red) * &g_red;
    ExactRational { num, den }
}

impl Add for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        add_sub_rational(self, rhs, false)
    }
}

impl Add for ExactRational {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        &self + &rhs
    }
}

impl Add<&ExactRational> for ExactRational {
    type Output = Self;

    #[inline]
    fn add(self, rhs: &Self) -> Self::Output {
        &self + rhs
    }
}

impl Add<ExactRational> for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn add(self, rhs: ExactRational) -> Self::Output {
        self + &rhs
    }
}

impl Sub for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        add_sub_rational(self, rhs, true)
    }
}

impl Sub for ExactRational {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        if rhs.is_zero() {
            return self;
        }
        if self.is_zero() {
            return -rhs;
        }
        &self - &rhs
    }
}

impl Sub<&ExactRational> for ExactRational {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: &Self) -> Self::Output {
        &self - rhs
    }
}

impl Sub<ExactRational> for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn sub(self, rhs: ExactRational) -> Self::Output {
        self - &rhs
    }
}

impl Mul for &ExactRational {
    type Output = ExactRational;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.is_zero() || rhs.is_zero() {
            return ExactRational::zero();
        }
        let g1 = ExactInt::gcd(&self.num, &rhs.den);
        let g2 = ExactInt::gcd(&rhs.num, &self.den);
        let n1 = exact_div_no_err(&self.num, &g1);
        let d2 = exact_div_no_err(&rhs.den, &g1);
        let n2 = exact_div_no_err(&rhs.num, &g2);
        let d1 = exact_div_no_err(&self.den, &g2);
        ExactRational {
            num: &n1 * &n2,
            den: &d1 * &d2,
        }
    }
}

impl Mul for ExactRational {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

impl Mul<&ExactRational> for ExactRational {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: &Self) -> Self::Output {
        &self * rhs
    }
}

impl Mul<ExactRational> for &ExactRational {
    type Output = ExactRational;

    #[inline]
    fn mul(self, rhs: ExactRational) -> Self::Output {
        self * &rhs
    }
}

#[inline]
fn exact_div_no_err(a: &ExactInt, b: &ExactInt) -> ExactInt {
    if b.is_one() {
        return a.clone();
    }
    let (q_mag, _) = div_rem_mag(&a.limbs, &b.limbs);
    ExactInt::from_signed_mag(a.sign * b.sign, q_mag)
}

/// Exact 3D plane defined by the implicit equation `normal · x + d == 0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactPlane {
    /// Non-zero normal vector `[nx, ny, nz]`.
    pub normal: [ExactRational; 3],
    /// Plane offset `d = -(normal · point)`.
    pub d: ExactRational,
}

impl ExactPlane {
    /// Constructs a plane passing through `point` with non-zero `normal`.
    ///
    /// Returns [`PredicateError::DegenerateGeometry`] if `normal` is the zero vector.
    pub fn from_point_normal(
        point: &[ExactRational; 3],
        normal: &[ExactRational; 3],
    ) -> Result<Self, PredicateError> {
        if normal[0].is_zero() && normal[1].is_zero() && normal[2].is_zero() {
            return Err(PredicateError::DegenerateGeometry);
        }
        let d = -dot3(normal, point);
        Ok(Self {
            normal: normal.clone(),
            d,
        })
    }

    /// Constructs a plane passing through three non-collinear points `a`, `b`, `c`.
    ///
    /// Normal orientation follows `(b - a) × (c - a)`.
    /// Returns [`PredicateError::DegenerateGeometry`] if the points are collinear.
    pub fn from_three_points(
        a: &[ExactRational; 3],
        b: &[ExactRational; 3],
        c: &[ExactRational; 3],
    ) -> Result<Self, PredicateError> {
        let ab = [&b[0] - &a[0], &b[1] - &a[1], &b[2] - &a[2]];
        let ac = [&c[0] - &a[0], &c[1] - &a[1], &c[2] - &a[2]];
        let normal = cross3(&ab, &ac);
        Self::from_point_normal(a, &normal)
    }

    /// Evaluates the exact signed plane residual `normal · point + d`.
    ///
    /// Returns `0` identically when `point` lies on the plane.
    pub fn eval(&self, point: &[ExactRational; 3]) -> ExactRational {
        dot3(&self.normal, point) + &self.d
    }
}

/// Intersects the infinite line through `a` and `b` with `plane` in exact rational arithmetic.
///
/// Returns [`PredicateError::DegenerateGeometry`] if `a == b` or the line is parallel to
/// (or lies within) `plane`.
pub fn intersect_line_plane_exact(
    a: &[ExactRational; 3],
    b: &[ExactRational; 3],
    plane: &ExactPlane,
) -> Result<[ExactRational; 3], PredicateError> {
    let d0 = plane.eval(a);
    let d1 = plane.eval(b);
    let denom = &d1 - &d0;
    if denom.is_zero() {
        return Err(PredicateError::DegenerateGeometry);
    }
    let t = (-&d0).checked_div(&denom)?;
    Ok([
        &a[0] + &(&t * &(&b[0] - &a[0])),
        &a[1] + &(&t * &(&b[1] - &a[1])),
        &a[2] + &(&t * &(&b[2] - &a[2])),
    ])
}

/// Computes the exact intersection point of three planes via 3x3 Cramer's rule.
///
/// Returns [`PredicateError::DegenerateGeometry`] if the plane normals are linearly dependent
/// (parallel or coaxial planes, zero 3x3 determinant).
pub fn intersect_three_planes_exact(
    p0: &ExactPlane,
    p1: &ExactPlane,
    p2: &ExactPlane,
) -> Result<[ExactRational; 3], PredicateError> {
    let c12 = cross3(&p1.normal, &p2.normal);
    let det = dot3(&p0.normal, &c12);
    if det.is_zero() {
        return Err(PredicateError::DegenerateGeometry);
    }
    let c20 = cross3(&p2.normal, &p0.normal);
    let c01 = cross3(&p0.normal, &p1.normal);

    let r0 = -&p0.d;
    let r1 = -&p1.d;
    let r2 = -&p2.d;

    let nx = &(&r0 * &c12[0]) + &(&(&r1 * &c20[0]) + &(&r2 * &c01[0]));
    let ny = &(&r0 * &c12[1]) + &(&(&r1 * &c20[1]) + &(&r2 * &c01[1]));
    let nz = &(&r0 * &c12[2]) + &(&(&r1 * &c20[2]) + &(&r2 * &c01[2]));

    Ok([
        nx.checked_div(&det)?,
        ny.checked_div(&det)?,
        nz.checked_div(&det)?,
    ])
}

#[inline]
fn dot3(u: &[ExactRational; 3], v: &[ExactRational; 3]) -> ExactRational {
    &(&u[0] * &v[0]) + &(&(&u[1] * &v[1]) + &(&u[2] * &v[2]))
}

#[inline]
fn cross3(u: &[ExactRational; 3], v: &[ExactRational; 3]) -> [ExactRational; 3] {
    [
        &(&u[1] * &v[2]) - &(&u[2] * &v[1]),
        &(&u[2] * &v[0]) - &(&u[0] * &v[2]),
        &(&u[0] * &v[1]) - &(&u[1] * &v[0]),
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        ExactInt, ExactPlane, ExactRational, intersect_line_plane_exact,
        intersect_three_planes_exact,
    };
    use crate::error::PredicateError;

    #[test]
    fn exact_int_arithmetic_shifts_div_and_gcd() -> Result<(), PredicateError> {
        let a = ExactInt::from_i64(i64::MIN);
        assert_eq!(a.signum(), -1);
        assert_eq!(a.bit_len(), 64);
        assert_eq!(a.trailing_zeros(), 63);
        assert_eq!(a.abs(), ExactInt::from_u64(1u64 << 63));

        let big = ExactInt::from_u128((1u128 << 100) + 12345);
        let shifted = big.shl_bits(70);
        assert_eq!(shifted.shr_bits(70), big);

        let d = ExactInt::from_u128((1u128 << 70) + 7);
        let (q, r) = shifted.div_rem(&d)?;
        assert_eq!(&(&q * &d) + &r, shifted);
        assert!(r.abs() < d.abs());

        let g_num1 = ExactInt::from_u64(48).shl_bits(130);
        let g_num2 = ExactInt::from_u64(180).shl_bits(128);
        assert_eq!(
            ExactInt::gcd(&g_num1, &g_num2),
            ExactInt::from_u64(12).shl_bits(128)
        );
        assert_eq!(
            ExactInt::zero().div_rem(&ExactInt::zero()),
            Err(PredicateError::DivisionByZero)
        );
        Ok(())
    }

    #[test]
    fn exact_rational_f64_roundtrip_and_ties_to_even() -> Result<(), PredicateError> {
        let edge_values = [
            0.0_f64,
            -0.0_f64,
            1.0_f64,
            -1.5_f64,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits((1u64 << 52) - 1),
            f64::MAX,
            f64::MIN,
            2.0_f64.powi(-900),
            2.0_f64.powi(900),
        ];
        for &val in &edge_values {
            let r = ExactRational::from_f64(val)?;
            let back = r.to_f64_nearest();
            if val == 0.0 {
                assert_eq!(r, ExactRational::zero());
                assert_eq!(back.to_bits(), 0.0_f64.to_bits());
            } else {
                assert_eq!(back.to_bits(), val.to_bits());
            }
        }

        // Subnormal midpoint tie-to-even: 0.5 * 2^-1074 -> 0.0 (even), 1.5 * 2^-1074 -> 2 * 2^-1074 (even)
        let two_1075 = ExactInt::one().shl_bits(1075);
        let half_sub = ExactRational::new(ExactInt::one(), two_1075.clone())?;
        assert_eq!(half_sub.to_f64_nearest().to_bits(), 0.0_f64.to_bits());

        let three_halves_sub = ExactRational::new(ExactInt::from_i64(3), two_1075)?;
        assert_eq!(three_halves_sub.to_f64_nearest().to_bits(), 2u64);

        // Normal tie-to-even at 1.0: 1 + 2^-53 -> 1.0 (even LSB), 1 + 3*2^-53 -> 1 + 2*eps
        let two_53 = ExactInt::one().shl_bits(53);
        let mid_even = ExactRational::new(&two_53 + ExactInt::one(), two_53.clone())?;
        assert_eq!(mid_even.to_f64_nearest().to_bits(), 1.0_f64.to_bits());

        let mid_odd = ExactRational::new(&two_53 + ExactInt::from_i64(3), two_53)?;
        assert_eq!(
            mid_odd.to_f64_nearest().to_bits(),
            (1.0 + 2.0 * f64::EPSILON).to_bits()
        );

        // Carry across exponent boundary: (2^53 - 0.5) -> 2^53
        let carry_val =
            ExactRational::new(ExactInt::from_u64((1u64 << 54) - 1), ExactInt::from_i64(2))?;
        assert_eq!(
            carry_val.to_f64_nearest().to_bits(),
            ((1u64 << 53) as f64).to_bits()
        );

        assert_eq!(
            ExactRational::from_f64(f64::NAN),
            Err(PredicateError::NonFiniteInput)
        );
        assert_eq!(
            ExactRational::from_f64(f64::INFINITY),
            Err(PredicateError::NonFiniteInput)
        );
        assert_eq!(
            ExactRational::one().checked_div(&ExactRational::zero()),
            Err(PredicateError::DivisionByZero)
        );
        Ok(())
    }

    #[test]
    fn exact_plane_and_intersections() -> Result<(), PredicateError> {
        let r = ExactRational::from_f64;
        let p0 = ExactPlane::from_three_points(
            &[r(1.0)?, r(0.0)?, r(0.0)?],
            &[r(0.0)?, r(2.0)?, r(0.0)?],
            &[r(0.0)?, r(0.0)?, r(3.0)?],
        )?;
        let p1 = ExactPlane::from_three_points(
            &[r(1.0 + f64::EPSILON)?, r(0.0)?, r(0.0)?],
            &[r(0.0)?, r(-1.0)?, r(1.0)?],
            &[r(2.0)?, r(1.0)?, r(5.0)?],
        )?;
        let p2 = ExactPlane::from_point_normal(
            &[r(0.25)?, r(-0.5)?, r(1.5)?],
            &[r(3.0)?, r(-7.0)?, r(11.0)?],
        )?;

        let pt = intersect_three_planes_exact(&p0, &p1, &p2)?;
        assert!(p0.eval(&pt).is_zero());
        assert!(p1.eval(&pt).is_zero());
        assert!(p2.eval(&pt).is_zero());

        // Line-plane intersection check
        let hit = intersect_line_plane_exact(
            &[r(-1.0)?, r(2.0)?, r(0.0)?],
            &[r(3.0)?, r(4.0)?, r(5.0)?],
            &p0,
        )?;
        assert!(p0.eval(&hit).is_zero());

        // Parallel planes -> DegenerateGeometry
        let parallel = ExactPlane::from_point_normal(
            &[r(1.0)?, r(1.0)?, r(1.0)?],
            &[r(6.0)?, r(-14.0)?, r(22.0)?],
        )?;
        assert_eq!(
            intersect_three_planes_exact(&p0, &p2, &parallel),
            Err(PredicateError::DegenerateGeometry)
        );

        // Coaxial planes sharing the Z-axis -> DegenerateGeometry
        let z0 = ExactPlane::from_point_normal(
            &[r(0.0)?, r(0.0)?, r(0.0)?],
            &[r(1.0)?, r(0.0)?, r(0.0)?],
        )?;
        let z1 = ExactPlane::from_point_normal(
            &[r(0.0)?, r(0.0)?, r(0.0)?],
            &[r(0.0)?, r(1.0)?, r(0.0)?],
        )?;
        let z2 = ExactPlane::from_point_normal(
            &[r(0.0)?, r(0.0)?, r(0.0)?],
            &[r(1.0)?, r(1.0)?, r(0.0)?],
        )?;
        assert_eq!(
            intersect_three_planes_exact(&z0, &z1, &z2),
            Err(PredicateError::DegenerateGeometry)
        );

        // Line parallel to plane -> DegenerateGeometry
        assert_eq!(
            intersect_line_plane_exact(
                &[r(0.0)?, r(0.0)?, r(0.0)?],
                &[r(7.0)?, r(3.0)?, r(0.0)?],
                &p2,
            ),
            Err(PredicateError::DegenerateGeometry)
        );
        Ok(())
    }
}
