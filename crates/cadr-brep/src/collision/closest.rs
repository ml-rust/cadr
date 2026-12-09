//! Closest-point queries between points, segments, and triangles in `f64`.

use crate::surface::{add3, cross3, dot3, norm_sq3, scale3, sub3};

/// Segments whose squared length is at or below this value are treated as points.
const DEGENERATE_SEGMENT_SQ: f64 = 1e-18;
/// Squared distance below which an edge/plane crossing counts as lying on the triangle.
const CROSSING_ON_TRIANGLE_SQ: f64 = 1e-24;
/// Magnitude of the barycentric denominator at or below which a triangle counts as degenerate.
const DEGENERATE_TRIANGLE_DENOM: f64 = 1e-30;

/// Closest point on a triangle to a query point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestOnTriangle {
    /// Closest point on the triangle.
    pub point: [f64; 3],
    /// Barycentric weights `(u, v)` with `point = (1 - u - v) * a + u * b + v * c`.
    pub barycentric: [f64; 2],
}

/// Closest points between two segments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentClosest {
    /// Parameter in `[0, 1]` along the first segment.
    pub s: f64,
    /// Parameter in `[0, 1]` along the second segment.
    pub t: f64,
    /// Closest point on the first segment.
    pub point_a: [f64; 3],
    /// Closest point on the second segment.
    pub point_b: [f64; 3],
    /// Squared distance between `point_a` and `point_b`.
    pub distance_sq: f64,
}

/// Minimum distance between two triangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleDistance {
    /// Squared minimum distance (`0.0` when the triangles touch or intersect).
    pub distance_sq: f64,
    /// Closest point on the first triangle.
    pub point_a: [f64; 3],
    /// Closest point on the second triangle.
    pub point_b: [f64; 3],
}

/// Exact closest point on triangle `tri` to query point `p` via Voronoi region classification.
///
/// The barycentric weights `(u, v)` satisfy `point = (1 - u - v) * tri[0] + u * tri[1] + v * tri[2]`.
/// Degenerate (collinear) triangles return finite results.
#[inline]
#[must_use]
pub fn closest_point_on_triangle(p: [f64; 3], tri: &[[f64; 3]; 3]) -> ClosestOnTriangle {
    let (point, barycentric) = closest_on_triangle_raw(p, tri[0], tri[1], tri[2]);
    ClosestOnTriangle { point, barycentric }
}

/// Closest point on triangle `(a, b, c)` to `p`, as `(point, [u, v])`.
///
/// `u` and `v` are the barycentric weights of `b` and `c`, so
/// `point = (1 - u - v) * a + u * b + v * c`. Degenerate triangles return finite results.
#[inline]
pub(crate) fn closest_on_triangle_raw(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 2]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [0.0, 0.0]);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let u = if denom > 0.0 { d1 / denom } else { 0.0 };
        return (add3(a, scale3(ab, u)), [u, 0.0]);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let v = if denom > 0.0 { d2 / denom } else { 0.0 };
        return (add3(a, scale3(ac, v)), [0.0, v]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom > 0.0 { (d4 - d3) / denom } else { 0.0 };
        let bc = sub3(c, b);
        return (add3(b, scale3(bc, w)), [1.0 - w, w]);
    }

    let denom_sum = va + vb + vc;
    if denom_sum.abs() <= DEGENERATE_TRIANGLE_DENOM {
        return (a, [0.0, 0.0]);
    }
    let inv = 1.0 / denom_sum;
    let u = vb * inv;
    let v = vc * inv;
    let pt = add3(add3(a, scale3(ab, u)), scale3(ac, v));
    (pt, [u, v])
}

/// Closest points between segments `p0..p1` and `q0..q1`.
///
/// Segments with squared length at or below `1e-18` are treated as points. For parallel
/// segments the first segment's parameter is `0` unless clamping moves it.
#[must_use]
pub fn closest_points_segment_segment(
    p0: [f64; 3],
    p1: [f64; 3],
    q0: [f64; 3],
    q1: [f64; 3],
) -> SegmentClosest {
    let d1 = sub3(p1, p0);
    let d2 = sub3(q1, q0);
    let r = sub3(p0, q0);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= DEGENERATE_SEGMENT_SQ && e <= DEGENERATE_SEGMENT_SQ {
        (0.0, 0.0)
    } else if a <= DEGENERATE_SEGMENT_SQ {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= DEGENERATE_SEGMENT_SQ {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s_val = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };

    let point_a = add3(p0, scale3(d1, s));
    let point_b = add3(q0, scale3(d2, t));
    SegmentClosest {
        s,
        t,
        point_a,
        point_b,
        distance_sq: norm_sq3(sub3(point_a, point_b)),
    }
}

/// Returns the point where segment `p0..p1` crosses the plane of `tri` when that point lies on `tri`.
fn segment_triangle_crossing(p0: [f64; 3], p1: [f64; 3], tri: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    let n = cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0]));
    let d0 = dot3(n, sub3(p0, tri[0]));
    let d1 = dot3(n, sub3(p1, tri[0]));
    if d0 == d1 || (d0 > 0.0 && d1 > 0.0) || (d0 < 0.0 && d1 < 0.0) {
        return None;
    }
    let x = add3(p0, scale3(sub3(p1, p0), d0 / (d0 - d1)));
    let (cp, _) = closest_on_triangle_raw(x, tri[0], tri[1], tri[2]);
    (norm_sq3(sub3(x, cp)) <= CROSSING_ON_TRIANGLE_SQ).then_some(x)
}

/// Exact minimum distance between triangles `a` and `b`.
///
/// Checks edge-edge pairs and vertex-triangle pairs, plus edge-through-face crossings so
/// that interpenetrating triangles report a distance of exactly `0.0`.
#[must_use]
pub fn triangle_triangle_distance(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> TriangleDistance {
    for i in 0..3 {
        let a0 = a[i];
        let a1 = a[(i + 1) % 3];
        if let Some(x) = segment_triangle_crossing(a0, a1, b) {
            return TriangleDistance {
                distance_sq: 0.0,
                point_a: x,
                point_b: x,
            };
        }
        let b0 = b[i];
        let b1 = b[(i + 1) % 3];
        if let Some(x) = segment_triangle_crossing(b0, b1, a) {
            return TriangleDistance {
                distance_sq: 0.0,
                point_a: x,
                point_b: x,
            };
        }
    }

    let mut best_d2 = f64::INFINITY;
    let mut best_a = a[0];
    let mut best_b = b[0];

    for i in 0..3 {
        let a0 = a[i];
        let a1 = a[(i + 1) % 3];
        for j in 0..3 {
            let seg = closest_points_segment_segment(a0, a1, b[j], b[(j + 1) % 3]);
            if seg.distance_sq < best_d2 {
                best_d2 = seg.distance_sq;
                best_a = seg.point_a;
                best_b = seg.point_b;
            }
        }
    }

    for &v in a {
        let pb = closest_point_on_triangle(v, b).point;
        let d2 = norm_sq3(sub3(v, pb));
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = v;
            best_b = pb;
        }
    }

    for &v in b {
        let pa = closest_point_on_triangle(v, a).point;
        let d2 = norm_sq3(sub3(pa, v));
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = pa;
            best_b = v;
        }
    }

    TriangleDistance {
        distance_sq: best_d2,
        point_a: best_a,
        point_b: best_b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRI: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    fn close3(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
    }

    fn check(p: [f64; 3], point: [f64; 3], bary: [f64; 2]) {
        let r = closest_point_on_triangle(p, &TRI);
        assert!(close3(r.point, point, 1e-14), "{:?} vs {point:?}", r.point);
        assert!((r.barycentric[0] - bary[0]).abs() <= 1e-14);
        assert!((r.barycentric[1] - bary[1]).abs() <= 1e-14);
    }

    #[test]
    fn triangle_vertex_regions() {
        check([-1.0, -1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0]);
        check([2.0, -1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]);
        check([-1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0]);
    }

    #[test]
    fn triangle_edge_regions() {
        check([0.5, -1.0, 0.5], [0.5, 0.0, 0.0], [0.5, 0.0]);
        check([-1.0, 0.25, 0.0], [0.0, 0.25, 0.0], [0.0, 0.25]);
        check([1.0, 1.0, 0.5], [0.5, 0.5, 0.0], [0.5, 0.5]);
    }

    #[test]
    fn triangle_face_region() {
        check([0.25, 0.25, 2.0], [0.25, 0.25, 0.0], [0.25, 0.25]);
    }

    #[test]
    fn degenerate_triangle_is_finite() {
        let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        for p in [
            [1.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [3.0, 2.0, 1.0],
            [1.0, 0.0, 0.0],
        ] {
            let r = closest_point_on_triangle(p, &tri);
            assert!(r.point.iter().all(|v| v.is_finite()));
            assert!(r.barycentric.iter().all(|v| v.is_finite()));
        }
        let point_tri = [[1.0, 1.0, 1.0]; 3];
        let r = closest_point_on_triangle([0.0, 0.0, 0.0], &point_tri);
        assert!(r.point.iter().all(|v| v.is_finite()));
    }

    /// Verbatim copy of the barycentric variant used by the downstream collision code.
    /// Returns `(point, [u, v, w])` with `u` the weight of `a`.
    fn reference_bary(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let ap = sub3(p, a);

        let d1 = dot3(ab, ap);
        let d2 = dot3(ac, ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return (a, [1.0, 0.0, 0.0]);
        }

        let bp = sub3(p, b);
        let d3 = dot3(ab, bp);
        let d4 = dot3(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            return (b, [0.0, 1.0, 0.0]);
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            return (add3(a, scale3(ab, v)), [1.0 - v, v, 0.0]);
        }

        let cp = sub3(p, c);
        let d5 = dot3(ab, cp);
        let d6 = dot3(ac, cp);
        if d6 >= 0.0 && d5 <= d6 {
            return (c, [0.0, 0.0, 1.0]);
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            return (add3(a, scale3(ac, w)), [1.0 - w, 0.0, w]);
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return (add3(b, scale3(sub3(c, b), w)), [0.0, 1.0 - w, w]);
        }

        let denom = 1.0 / (va + vb + vc);
        let v = vb * denom;
        let w = vc * denom;
        let u = 1.0 - v - w;
        (add3(a, add3(scale3(ab, v), scale3(ac, w))), [u, v, w])
    }

    /// The two implementations differ only in weight layout (`[u, v, w]` with `u` for `a`
    /// versus `[u, v]` for `b` and `c`) and in degenerate-triangle guards (the reference
    /// divides by zero there). On non-degenerate triangles, including exact vertex and edge
    /// boundaries on this grid, they agree.
    #[test]
    fn matches_reference_on_grid() {
        let tris = [TRI, [[0.5, -0.25, 1.0], [2.0, 0.5, 0.0], [-0.5, 1.5, 0.75]]];
        for tri in &tris {
            for ix in -8..=8 {
                for iy in -8..=8 {
                    for iz in [-1.0, 0.0, 0.5, 2.0] {
                        let p = [f64::from(ix) * 0.25, f64::from(iy) * 0.25, iz];
                        let (rp, rb) = reference_bary(p, tri[0], tri[1], tri[2]);
                        let got = closest_point_on_triangle(p, tri);
                        assert!(close3(got.point, rp, 1e-12), "point mismatch at {p:?}");
                        assert!((got.barycentric[0] - rb[1]).abs() <= 1e-12, "u at {p:?}");
                        assert!((got.barycentric[1] - rb[2]).abs() <= 1e-12, "v at {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn segments_skew() {
        let r = closest_points_segment_segment(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, -1.0, 1.0],
            [0.5, 1.0, 1.0],
        );
        assert!((r.s - 0.5).abs() < 1e-14 && (r.t - 0.5).abs() < 1e-14);
        assert!((r.distance_sq - 1.0).abs() < 1e-14);
        assert!(close3(r.point_a, [0.5, 0.0, 0.0], 1e-14));
        assert!(close3(r.point_b, [0.5, 0.0, 1.0], 1e-14));
    }

    #[test]
    fn segments_parallel() {
        let r = closest_points_segment_segment(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        );
        assert!((r.distance_sq - 1.0).abs() < 1e-14);
    }

    #[test]
    fn segments_collinear_overlapping() {
        let r = closest_points_segment_segment(
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        );
        assert!(r.distance_sq <= 1e-28);
    }

    #[test]
    fn segments_intersecting() {
        let r = closest_points_segment_segment(
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        assert!(r.distance_sq <= 1e-28);
        assert!((r.s - 0.5).abs() < 1e-14 && (r.t - 0.5).abs() < 1e-14);
    }

    #[test]
    fn segments_degenerate() {
        let both =
            closest_points_segment_segment([0.0; 3], [0.0; 3], [3.0, 4.0, 0.0], [3.0, 4.0, 0.0]);
        assert!((both.distance_sq - 25.0).abs() < 1e-12);
        let first = closest_points_segment_segment(
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        assert!((first.t - 0.5).abs() < 1e-14 && (first.distance_sq - 1.0).abs() < 1e-14);
        let second = closest_points_segment_segment(
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        assert!((second.s - 0.5).abs() < 1e-14 && (second.distance_sq - 1.0).abs() < 1e-14);
    }

    #[test]
    fn triangles_separated_parallel() {
        let a = TRI;
        let b = [[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0]];
        let r = triangle_triangle_distance(&a, &b);
        assert!((r.distance_sq - 9.0).abs() < 1e-12);
        assert!((r.point_a[2]).abs() < 1e-12 && (r.point_b[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn triangles_edge_edge() {
        // Two edges on skew lines: x-axis edge at z = 0 and y-direction edge at z = 2.
        let a = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, -0.5]];
        let b = [[0.0, -1.0, 2.0], [0.0, 1.0, 2.0], [0.5, 0.0, 3.0]];
        let r = triangle_triangle_distance(&a, &b);
        assert!((r.distance_sq - 4.0).abs() < 1e-12);
        assert!(close3(r.point_a, [0.0, 0.0, 0.0], 1e-12));
        assert!(close3(r.point_b, [0.0, 0.0, 2.0], 1e-12));
    }

    #[test]
    fn triangles_intersecting() {
        // Edge of `b` pierces the face of `a`.
        let a = [[-1.0, -1.0, 0.0], [2.0, -1.0, 0.0], [-1.0, 2.0, 0.0]];
        let b = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [5.0, 0.0, 1.0]];
        assert_eq!(triangle_triangle_distance(&a, &b).distance_sq, 0.0);
        assert_eq!(triangle_triangle_distance(&b, &a).distance_sq, 0.0);
        // Coplanar overlap.
        let c = [[0.5, 0.5, 0.0], [2.0, 0.5, 0.0], [0.5, 2.0, 0.0]];
        let r = triangle_triangle_distance(&TRI, &c);
        assert!(r.distance_sq <= 1e-28);
    }
}
