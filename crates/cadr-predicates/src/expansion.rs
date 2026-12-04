//! Adaptive floating-point expansion arithmetic (Shewchuk 1997).
//!
//! Provides error-free transformations (`fast_two_sum`, `two_sum`, `two_diff`, `two_prod`,
//! `square`) and non-overlapping expansion operations backed by fixed-capacity stack
//! storage ([`Expansion`]) or inline-then-heap storage ([`SmallExpansion`]).

use std::ops::Deref;

/// Dekker-Veltkamp splitter constant (`2^27 + 1`) for 53-bit IEEE-754 `f64` significands.
pub const SPLITTER: f64 = 134_217_729.0_f64;

/// Computes `(sum, err)` such that `sum + err == a + b` exactly, assuming `|a| >= |b|`.
#[inline]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let bvirt = sum - a;
    let err = b - bvirt;
    (sum, err)
}

/// Computes `(sum, err)` such that `sum + err == a + b` exactly for arbitrary finite `a`, `b`.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let bvirt = sum - a;
    let avirt = sum - bvirt;
    let bround = b - bvirt;
    let around = a - avirt;
    let err = around + bround;
    (sum, err)
}

/// Computes `(diff, err)` such that `diff + err == a - b` exactly for arbitrary finite `a`, `b`.
#[inline]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let diff = a - b;
    let bvirt = a - diff;
    let avirt = diff + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    let err = around + bround;
    (diff, err)
}

/// Computes the exact low-order error tail of `a - b` given precomputed `diff = a - b`.
#[inline]
pub(crate) fn two_diff_tail(a: f64, b: f64, diff: f64) -> f64 {
    let bvirt = a - diff;
    let avirt = diff + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    around + bround
}

/// Splits `a` into two non-overlapping halves `(ahi, alo)` of at most 26 significant bits each,
/// satisfying `ahi + alo == a` exactly when no overflow occurs.
#[inline]
pub fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let abig = c - a;
    let ahi = c - abig;
    let alo = a - ahi;
    (ahi, alo)
}

/// Computes `(prod, err)` such that `prod + err == a * b` exactly (barring overflow/underflow).
#[cfg(target_feature = "fma")]
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let prod = a * b;
    let err = a.mul_add(b, -prod);
    (prod, err)
}

/// Computes `(prod, err)` such that `prod + err == a * b` exactly (barring overflow/underflow).
#[cfg(not(target_feature = "fma"))]
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let prod = a * b;
    let (ahi, alo) = split(a);
    let (bhi, blo) = split(b);
    let err1 = prod - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    let err = (alo * blo) - err3;
    (prod, err)
}

/// Computes `(prod, err)` using pre-split `(bhi, blo)` of `b`.
#[cfg(not(target_feature = "fma"))]
#[inline]
fn two_prod_presplit(a: f64, b: f64, bhi: f64, blo: f64) -> (f64, f64) {
    let prod = a * b;
    let (ahi, alo) = split(a);
    let err1 = prod - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    let err = (alo * blo) - err3;
    (prod, err)
}

/// Computes `(sq, err)` such that `sq + err == a * a` exactly (barring overflow/underflow).
#[cfg(target_feature = "fma")]
#[inline]
pub fn square(a: f64) -> (f64, f64) {
    let sq = a * a;
    let err = a.mul_add(a, -sq);
    (sq, err)
}

/// Computes `(sq, err)` such that `sq + err == a * a` exactly (barring overflow/underflow).
#[cfg(not(target_feature = "fma"))]
#[inline]
pub fn square(a: f64) -> (f64, f64) {
    let sq = a * a;
    let (ahi, alo) = split(a);
    let err1 = sq - (ahi * ahi);
    let err3 = err1 - ((ahi + ahi) * alo);
    let err = (alo * alo) - err3;
    (sq, err)
}

/// Adds scalar `b` to two-limb expansion `(a1, a0)` (`|a1| >= |a0|`).
///
/// Returns `(x2, x1, x0)` ordered from most significant (`x2`) to least significant (`x0`).
#[inline]
pub fn two_one_sum(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (carry, x0) = two_sum(a0, b);
    let (x2, x1) = two_sum(a1, carry);
    (x2, x1, x0)
}

/// Subtracts scalar `b` from two-limb expansion `(a1, a0)` (`|a1| >= |a0|`).
///
/// Returns `(x2, x1, x0)` ordered from most significant (`x2`) to least significant (`x0`).
#[inline]
pub fn two_one_diff(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (carry, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, carry);
    (x2, x1, x0)
}

/// Adds two-limb expansions `(a1, a0)` and `(b1, b0)` (`|a1| >= |a0|`, `|b1| >= |b0|`).
///
/// Returns `(x3, x2, x1, x0)` ordered from most significant (`x3`) to least significant (`x0`).
#[inline]
pub fn two_two_sum(a1: f64, a0: f64, b1: f64, b0: f64) -> (f64, f64, f64, f64) {
    let (j, mid, x0) = two_one_sum(a1, a0, b0);
    let (x3, x2, x1) = two_one_sum(j, mid, b1);
    (x3, x2, x1, x0)
}

/// Subtracts two-limb expansion `(b1, b0)` from `(a1, a0)` (`|a1| >= |a0|`, `|b1| >= |b0|`).
///
/// Returns `(x3, x2, x1, x0)` ordered from most significant (`x3`) to least significant (`x0`).
#[inline]
pub fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> (f64, f64, f64, f64) {
    let (j, mid, x0) = two_one_diff(a1, a0, b0);
    let (x3, x2, x1) = two_one_diff(j, mid, b1);
    (x3, x2, x1, x0)
}

/// Fixed-capacity, stack-allocated floating-point expansion.
///
/// Stores up to `N` non-overlapping `f64` limbs in ascending order of magnitude.
#[derive(Debug, Clone, Copy)]
pub struct Expansion<const N: usize> {
    buf: [f64; N],
    len: usize,
}

impl<const N: usize> Default for Expansion<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PartialEq for Expansion<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> Deref for Expansion<N> {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<const N: usize> Expansion<N> {
    /// Creates an empty expansion representing `0.0`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0.0; N],
            len: 0,
        }
    }

    /// Creates a single-limb expansion for `value`, or empty if `N == 0` or `value == 0.0`.
    #[inline]
    pub fn from_scalar(value: f64) -> Self {
        let mut out = Self::new();
        if value != 0.0 {
            let _ = out.try_push(value);
        }
        out
    }

    /// Builds an expansion from `slice`, returning `None` if `slice.len() > N`.
    #[inline]
    pub fn try_from_slice(slice: &[f64]) -> Option<Self> {
        if slice.len() > N {
            return None;
        }
        let mut out = Self::new();
        if let Some(dst) = out.buf.get_mut(..slice.len()) {
            dst.copy_from_slice(slice);
            out.len = slice.len();
        }
        Some(out)
    }

    /// Maximum number of limbs this expansion can store.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Number of stored limbs.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no limbs are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Resets the expansion length to zero.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Truncates the expansion to `new_len` limbs (no-op if `new_len >= len`).
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        self.len = self.len.min(new_len);
    }

    /// Appends a limb if capacity allows, returning `false` if full without panicking.
    #[inline]
    pub fn try_push(&mut self, value: f64) -> bool {
        if let Some(slot) = self.buf.get_mut(self.len) {
            *slot = value;
            self.len += 1;
            true
        } else {
            false
        }
    }

    /// Returns the active limbs as a slice (ordered least to most significant).
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        self.buf.get(..self.len).unwrap_or(&[])
    }

    /// Returns the active limbs as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        let end = self.len.min(N);
        self.buf.get_mut(..end).unwrap_or(&mut [])
    }

    /// Compresses the expansion in place using Shewchuk's two-pass `Compress`.
    #[inline]
    pub fn compress(&mut self) {
        let new_len = compress_slice(self.as_mut_slice());
        self.len = new_len;
    }

    /// Estimates the expansion value as an `f64` sum of its limbs.
    #[inline]
    pub fn estimate(&self) -> f64 {
        estimate(self.as_slice())
    }

    /// Returns the exact sign (`-1`, `0`, or `1`) of this non-overlapping expansion.
    #[inline]
    pub fn sign(&self) -> i8 {
        sign(self.as_slice())
    }
}

#[derive(Debug, Clone)]
enum SmallExpansionInner<const N: usize> {
    Inline { buf: [f64; N], len: usize },
    Heap(Vec<f64>),
}

/// Stack-first floating-point expansion that spills to `Vec<f64>` beyond `N` limbs.
///
/// Avoids heap allocation for typical Stage B/C predicates while safely handling
/// long expansions such as `insphere` Stage D without panicking.
#[derive(Debug, Clone)]
pub struct SmallExpansion<const N: usize> {
    inner: SmallExpansionInner<N>,
}

impl<const N: usize> Default for SmallExpansion<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PartialEq for SmallExpansion<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> Deref for SmallExpansion<N> {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<const N: usize> SmallExpansion<N> {
    /// Creates an empty inline expansion representing `0.0`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inner: SmallExpansionInner::Inline {
                buf: [0.0; N],
                len: 0,
            },
        }
    }

    /// Creates a single-limb expansion for `value`, or empty if `value == 0.0`.
    #[inline]
    pub fn from_scalar(value: f64) -> Self {
        let mut out = Self::new();
        if value != 0.0 {
            out.push(value);
        }
        out
    }

    /// Creates an expansion initialized from `slice`.
    #[inline]
    pub fn from_slice(slice: &[f64]) -> Self {
        if slice.len() <= N {
            let mut buf = [0.0; N];
            if let Some(dst) = buf.get_mut(..slice.len()) {
                dst.copy_from_slice(slice);
            }
            Self {
                inner: SmallExpansionInner::Inline {
                    buf,
                    len: slice.len(),
                },
            }
        } else {
            Self {
                inner: SmallExpansionInner::Heap(slice.to_vec()),
            }
        }
    }

    /// Number of stored limbs.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.inner {
            SmallExpansionInner::Inline { len, .. } => *len,
            SmallExpansionInner::Heap(vec) => vec.len(),
        }
    }

    /// Returns `true` if no limbs are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if storage has spilled to the heap `Vec<f64>`.
    #[inline]
    pub fn is_heap(&self) -> bool {
        matches!(self.inner, SmallExpansionInner::Heap(_))
    }

    /// Clears all limbs while preserving any heap buffer capacity.
    #[inline]
    pub fn clear(&mut self) {
        match &mut self.inner {
            SmallExpansionInner::Inline { len, .. } => *len = 0,
            SmallExpansionInner::Heap(vec) => vec.clear(),
        }
    }

    /// Truncates the expansion to `new_len` limbs.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        match &mut self.inner {
            SmallExpansionInner::Inline { len, .. } => *len = (*len).min(new_len),
            SmallExpansionInner::Heap(vec) => vec.truncate(new_len),
        }
    }

    /// Appends a limb, spilling inline storage to `Vec<f64>` when `N` is exceeded.
    #[inline]
    pub fn push(&mut self, value: f64) {
        match &mut self.inner {
            SmallExpansionInner::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = value;
                    *len += 1;
                } else {
                    let cap = N.saturating_mul(2).max(16);
                    let mut vec = Vec::with_capacity(cap);
                    if let Some(existing) = buf.get(..*len) {
                        vec.extend_from_slice(existing);
                    }
                    vec.push(value);
                    self.inner = SmallExpansionInner::Heap(vec);
                }
            }
            SmallExpansionInner::Heap(vec) => vec.push(value),
        }
    }

    /// Returns the active limbs as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match &self.inner {
            SmallExpansionInner::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            SmallExpansionInner::Heap(vec) => vec.as_slice(),
        }
    }

    /// Returns the active limbs as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match &mut self.inner {
            SmallExpansionInner::Inline { buf, len } => {
                let end = (*len).min(N);
                buf.get_mut(..end).unwrap_or(&mut [])
            }
            SmallExpansionInner::Heap(vec) => vec.as_mut_slice(),
        }
    }

    /// Compresses the expansion in place using Shewchuk's two-pass `Compress`.
    #[inline]
    pub fn compress(&mut self) {
        let new_len = compress_slice(self.as_mut_slice());
        self.truncate(new_len);
    }

    /// Estimates the expansion value as an `f64` sum of its limbs.
    #[inline]
    pub fn estimate(&self) -> f64 {
        estimate(self.as_slice())
    }

    /// Returns the exact sign (`-1`, `0`, or `1`) of this non-overlapping expansion.
    #[inline]
    pub fn sign(&self) -> i8 {
        sign(self.as_slice())
    }
}

/// Target buffer abstraction for variable-length expansion arithmetic.
pub trait ExpansionBuffer {
    /// Clears all limbs from the buffer.
    fn clear(&mut self);
    /// Appends one limb to the buffer.
    fn push(&mut self, value: f64);
    /// Returns the buffered limbs as an immutable slice.
    fn as_slice(&self) -> &[f64];
    /// Returns the buffered limbs as a mutable slice.
    fn as_mut_slice(&mut self) -> &mut [f64];
    /// Truncates the buffer to `new_len` limbs.
    fn truncate(&mut self, new_len: usize);
}

impl<const N: usize> ExpansionBuffer for SmallExpansion<N> {
    #[inline]
    fn clear(&mut self) {
        Self::clear(self);
    }

    #[inline]
    fn push(&mut self, value: f64) {
        Self::push(self, value);
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        Self::as_slice(self)
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        Self::as_mut_slice(self)
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        Self::truncate(self, new_len);
    }
}

impl ExpansionBuffer for Vec<f64> {
    #[inline]
    fn clear(&mut self) {
        Self::clear(self);
    }

    #[inline]
    fn push(&mut self, value: f64) {
        Self::push(self, value);
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        Self::as_slice(self)
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        Self::as_mut_slice(self)
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        Self::truncate(self, new_len);
    }
}

/// Adds scalar `b` to non-overlapping expansion `e`, writing the result into `h` (cleared first).
pub fn grow_expansion<B: ExpansionBuffer>(e: &[f64], b: f64, h: &mut B) {
    h.clear();
    let mut q = b;
    for &enow in e {
        let (qnew, hh) = two_sum(q, enow);
        q = qnew;
        h.push(hh);
    }
    h.push(q);
}

/// Sums non-overlapping expansions `e` and `f` into `h` (cleared first), eliminating zero limbs.
pub fn fast_expansion_sum_zeroelim<B: ExpansionBuffer>(e: &[f64], f: &[f64], h: &mut B) {
    h.clear();
    let (Some(&e0), Some(&f0)) = (e.first(), f.first()) else {
        let src = if e.is_empty() { f } else { e };
        for &v in src {
            if v != 0.0 {
                h.push(v);
            }
        }
        if h.as_slice().is_empty() {
            h.push(0.0);
        }
        return;
    };

    let mut eindex = 0usize;
    let mut findex = 0usize;
    let mut q = if (f0 > e0) == (f0 > -e0) {
        eindex += 1;
        e0
    } else {
        findex += 1;
        f0
    };

    if let (Some(&enow), Some(&fnow)) = (e.get(eindex), f.get(findex)) {
        let (qnew, hh) = if (fnow > enow) == (fnow > -enow) {
            eindex += 1;
            fast_two_sum(enow, q)
        } else {
            findex += 1;
            fast_two_sum(fnow, q)
        };
        q = qnew;
        if hh != 0.0 {
            h.push(hh);
        }
        while let (Some(&enow_l), Some(&fnow_l)) = (e.get(eindex), f.get(findex)) {
            let (qnew_l, hh_l) = if (fnow_l > enow_l) == (fnow_l > -enow_l) {
                eindex += 1;
                two_sum(q, enow_l)
            } else {
                findex += 1;
                two_sum(q, fnow_l)
            };
            q = qnew_l;
            if hh_l != 0.0 {
                h.push(hh_l);
            }
        }
    }

    while let Some(&enow) = e.get(eindex) {
        let (qnew, hh) = two_sum(q, enow);
        eindex += 1;
        q = qnew;
        if hh != 0.0 {
            h.push(hh);
        }
    }

    while let Some(&fnow) = f.get(findex) {
        let (qnew, hh) = two_sum(q, fnow);
        findex += 1;
        q = qnew;
        if hh != 0.0 {
            h.push(hh);
        }
    }

    if q != 0.0 || h.as_slice().is_empty() {
        h.push(q);
    }
}

/// Multiplies non-overlapping expansion `e` by scalar `b` into `h` (cleared first),
/// eliminating zero limbs.
pub fn scale_expansion_zeroelim<B: ExpansionBuffer>(e: &[f64], b: f64, h: &mut B) {
    h.clear();
    let Some((&e0, rest)) = e.split_first() else {
        h.push(0.0);
        return;
    };
    if b == 0.0 {
        h.push(0.0);
        return;
    }

    #[cfg(not(target_feature = "fma"))]
    let (bhi, blo) = split(b);

    #[cfg(target_feature = "fma")]
    let (mut q, hh0) = two_prod(e0, b);
    #[cfg(not(target_feature = "fma"))]
    let (mut q, hh0) = two_prod_presplit(e0, b, bhi, blo);

    if hh0 != 0.0 {
        h.push(hh0);
    }

    for &enow in rest {
        #[cfg(target_feature = "fma")]
        let (product1, product0) = two_prod(enow, b);
        #[cfg(not(target_feature = "fma"))]
        let (product1, product0) = two_prod_presplit(enow, b, bhi, blo);

        let (sum, hh1) = two_sum(q, product0);
        if hh1 != 0.0 {
            h.push(hh1);
        }
        let (qnew, hh2) = fast_two_sum(product1, sum);
        q = qnew;
        if hh2 != 0.0 {
            h.push(hh2);
        }
    }

    if q != 0.0 || h.as_slice().is_empty() {
        h.push(q);
    }
}

/// Compresses non-overlapping expansion `e` into `h` (cleared first) via Shewchuk's
/// two-pass `Compress` algorithm.
pub fn compress<B: ExpansionBuffer>(e: &[f64], h: &mut B) {
    h.clear();
    if e.is_empty() {
        return;
    }
    for &val in e {
        h.push(val);
    }
    let new_len = compress_slice(h.as_mut_slice());
    h.truncate(new_len);
}

fn compress_slice(slice: &mut [f64]) -> usize {
    let elen = slice.len();
    if elen <= 1 {
        return elen;
    }
    let mut bottom = elen - 1;
    let mut q = slice.get(bottom).copied().unwrap_or(0.0);
    for eindex in (0..(elen - 1)).rev() {
        let enow = slice.get(eindex).copied().unwrap_or(0.0);
        let (qnew, hh) = fast_two_sum(q, enow);
        if hh != 0.0 {
            if let Some(slot) = slice.get_mut(bottom) {
                *slot = qnew;
            }
            bottom = bottom.saturating_sub(1);
            q = hh;
        } else {
            q = qnew;
        }
    }
    let mut top = 0usize;
    for eindex in (bottom + 1)..elen {
        let enow = slice.get(eindex).copied().unwrap_or(0.0);
        let (qnew, hh) = fast_two_sum(enow, q);
        if hh != 0.0 {
            if let Some(slot) = slice.get_mut(top) {
                *slot = hh;
            }
            top += 1;
        }
        q = qnew;
    }
    if q != 0.0 || top == 0 {
        if let Some(slot) = slice.get_mut(top) {
            *slot = q;
        }
        top += 1;
    }
    top
}

/// Produces a single `f64` approximation to the expansion `e`.
#[inline]
pub fn estimate(e: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for &limb in e {
        acc += limb;
    }
    acc
}

/// Returns the exact sign (`-1`, `0`, or `1`) of a non-overlapping expansion `e`.
#[inline]
pub fn sign(e: &[f64]) -> i8 {
    for &limb in e.iter().rev() {
        if limb > 0.0 {
            return 1;
        }
        if limb < 0.0 {
            return -1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::{
        Expansion, SmallExpansion, compress, estimate, fast_expansion_sum_zeroelim, fast_two_sum,
        grow_expansion, scale_expansion_zeroelim, sign, split, square, two_diff, two_one_diff,
        two_one_sum, two_prod, two_sum, two_two_diff, two_two_sum,
    };

    #[test]
    fn two_sum_and_fast_two_sum_capture_exact_roundoff() {
        let a = 1.0_f64;
        let b = f64::EPSILON * 0.25;
        let (s, e) = two_sum(a, b);
        assert_eq!(s.to_bits(), 1.0_f64.to_bits());
        assert_eq!(e.to_bits(), b.to_bits());

        let (fs, fe) = fast_two_sum(a, b);
        assert_eq!(fs.to_bits(), s.to_bits());
        assert_eq!(fe.to_bits(), e.to_bits());

        // Asymmetric magnitudes across 53+ bits
        let x = 1.0 + f64::EPSILON;
        let y = f64::EPSILON * 0.75;
        let (sum, err) = two_sum(x, y);
        // Verify exact reconstruction in higher exponent scale via two_diff
        let (d1, d0) = two_diff(sum, x);
        let (r1, r0) = two_sum(d1, d0 + err);
        assert_eq!((r1 + r0).to_bits(), y.to_bits());
    }

    #[test]
    fn two_diff_exact_cancellation_and_residual() {
        let a = 1.0 + 3.0 * f64::EPSILON;
        let b = f64::EPSILON * 0.25;
        let (d, e) = two_diff(a, b);
        assert_eq!(d.to_bits(), a.to_bits());
        assert_eq!(e.to_bits(), (-b).to_bits());

        let (z, ze) = two_diff(a, a);
        assert_eq!(z, 0.0);
        assert_eq!(ze, 0.0);
    }

    #[test]
    fn split_and_two_prod_and_square_invariants() {
        let a = 1.0 + 7.0 * f64::EPSILON;
        let (ahi, alo) = split(a);
        assert_eq!((ahi + alo).to_bits(), a.to_bits());

        let b = 1.0 + 11.0 * f64::EPSILON;
        let (p, e) = two_prod(a, b);
        // Exact value: 1 + 18*eps + 77*eps^2
        let expected_hi = 1.0 + 18.0 * f64::EPSILON;
        let expected_lo = 77.0 * f64::EPSILON * f64::EPSILON;
        assert_eq!(p.to_bits(), expected_hi.to_bits());
        assert_eq!(e.to_bits(), expected_lo.to_bits());

        let (sq, sq_err) = square(a);
        let expected_sq_hi = 1.0 + 14.0 * f64::EPSILON;
        let expected_sq_lo = 49.0 * f64::EPSILON * f64::EPSILON;
        assert_eq!(sq.to_bits(), expected_sq_hi.to_bits());
        assert_eq!(sq_err.to_bits(), expected_sq_lo.to_bits());
    }

    #[test]
    fn two_one_and_two_two_operations() {
        let eps = f64::EPSILON;
        let (x2, x1, x0) = two_one_sum(1.0, eps * 0.5, eps * 0.25);
        assert_eq!(x2.to_bits(), (1.0 + eps).to_bits());
        assert_eq!((x1 + x0).to_bits(), (-eps * 0.25).to_bits());

        let (d2, d1, d0) = two_one_diff(1.0, eps * 0.5, eps * 0.5);
        assert_eq!(d2.to_bits(), 1.0_f64.to_bits());
        assert_eq!(d1, 0.0);
        assert_eq!(d0, 0.0);

        let (s3, s2, s1, s0) = two_two_sum(1.0, eps * 0.25, -1.0, eps * 0.125);
        assert_eq!(
            estimate(&[s0, s1, s2, s3]).to_bits(),
            (eps * 0.375).to_bits()
        );

        let (q3, q2, q1, q0) = two_two_diff(1.0, eps * 0.25, 1.0, -eps * 0.125);
        assert_eq!(
            estimate(&[q0, q1, q2, q3]).to_bits(),
            (eps * 0.375).to_bits()
        );
    }

    #[test]
    fn grow_sum_scale_and_compress_cancel_and_spill() {
        let mut g = SmallExpansion::<4>::new();
        let big = 1.0_f64;
        let tiny = 2.0_f64.powi(-100);
        grow_expansion(&[tiny, big], -big, &mut g);
        assert_eq!(sign(&g), 1);

        let mut c = SmallExpansion::<4>::new();
        compress(&g, &mut c);
        assert_eq!(c.len(), 1);
        assert_eq!(c.first().map(|v| v.to_bits()), Some(tiny.to_bits()));
        assert_eq!(estimate(&c).to_bits(), tiny.to_bits());

        // Sum canceling large terms down to tiny residual
        let mut s = SmallExpansion::<4>::new();
        fast_expansion_sum_zeroelim(&[tiny, big], &[-big], &mut s);
        assert_eq!(s.len(), 1);
        assert_eq!(s.first().map(|v| v.to_bits()), Some(tiny.to_bits()));

        // Scale expansion and verify sign and exactness
        let mut scaled = SmallExpansion::<2>::new();
        scale_expansion_zeroelim(&[tiny, big], -3.0, &mut scaled);
        assert_eq!(sign(&scaled), -1);

        // Spill test beyond N=2 inline capacity without panic
        let mut spilled = SmallExpansion::<2>::new();
        for k in 0..8 {
            spilled.push(2.0_f64.powi(-k * 60));
        }
        assert!(spilled.is_heap());
        assert_eq!(spilled.len(), 8);
        spilled.clear();
        assert_eq!(spilled.len(), 0);

        // Fixed stack Expansion try_push never panics on full
        let mut fixed = Expansion::<2>::new();
        assert!(fixed.try_push(1.0));
        assert!(fixed.try_push(2.0));
        assert!(!fixed.try_push(3.0));
        assert_eq!(fixed.len(), 2);
    }
}
