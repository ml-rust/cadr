//! Gilbert-Johnson-Keerthi distance between convex shapes.

use crate::surface::{add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

use super::convex::ConvexShape;

/// Maximum GJK iterations before the current simplex is reduced and reported.
const MAX_GJK_ITERS: usize = 128;
/// Squared distance at or below which the origin counts as inside the Minkowski difference.
const ORIGIN_EPS_SQ: f64 = 1e-24;
/// Squared center offset above which it seeds the first search direction.
const INIT_DIR_MIN_SQ: f64 = 1e-24;
/// Relative progress gap at or below which GJK reports convergence.
const GJK_GAP_REL: f64 = 1e-10;
/// Squared distance at or below which a new support point duplicates a simplex vertex.
const GJK_DUP_EPS_SQ: f64 = 1e-22;
/// Segment parameter margin below which the closest point snaps to an endpoint.
const SEG_T_EPS: f64 = 1e-12;
/// Barycentric weight at or below which a triangle vertex is dropped from the simplex.
const BARY_KEEP_EPS: f64 = 1e-12;
/// Relative volume at or below which a tetrahedron face is treated as degenerate.
const TET_DEGENERATE_REL: f64 = 1e-18;
/// Relative signed margin below which the origin lies outside a tetrahedron face.
const TET_OUTSIDE_REL: f64 = -1e-20;

/// Vertex of the Minkowski difference with the support points that produced it.
#[derive(Debug, Clone, Copy)]
pub(super) struct MinkVertex {
    pub(super) v: [f64; 3],
    pub(super) a: [f64; 3],
    pub(super) b: [f64; 3],
}

impl MinkVertex {
    pub(super) const ZERO: Self = Self {
        v: [0.0; 3],
        a: [0.0; 3],
        b: [0.0; 3],
    };
}

/// Terminal GJK simplex enclosing the origin, consumed by [`epa_penetration`](super::epa_penetration).
#[derive(Debug, Clone)]
pub struct Simplex {
    pub(super) pts: [MinkVertex; 4],
    pub(super) len: usize,
}

/// Outcome of [`gjk_distance`].
#[derive(Debug, Clone)]
pub enum GjkResult {
    /// The shapes are disjoint.
    Separated {
        /// Minimum distance between the shapes.
        distance: f64,
        /// Closest point on the first shape.
        point_a: [f64; 3],
        /// Closest point on the second shape.
        point_b: [f64; 3],
    },
    /// The shapes touch or overlap; pass the simplex to [`epa_penetration`](super::epa_penetration).
    Intersecting(Box<Simplex>),
}

/// Copies element `i` of `verts`, or the zero vertex when out of range.
pub(super) fn vertex_at(verts: &[MinkVertex], i: usize) -> MinkVertex {
    verts.get(i).copied().unwrap_or(MinkVertex::ZERO)
}

/// Support point of the Minkowski difference `a - b` along `dir`.
pub(super) fn support_mink<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(
    a: &A,
    b: &B,
    dir: [f64; 3],
) -> MinkVertex {
    let pa = a.support(dir);
    let pb = b.support(scale3(dir, -1.0));
    MinkVertex {
        v: sub3(pa, pb),
        a: pa,
        b: pb,
    }
}

/// Computes the distance between two convex shapes with GJK.
///
/// Returns the closest point pair when the shapes are disjoint, or the terminal simplex when
/// they touch or overlap. Stops after 128 iterations and reports the current simplex. When
/// progress stalls (a repeated support point, or a full simplex that does not enclose the
/// origin) the closest pair found so far is reported as separated.
#[must_use]
pub fn gjk_distance<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(a: &A, b: &B) -> GjkResult {
    let init_dir = sub3(a.center(), b.center());
    let d0 = if norm_sq3(init_dir) > INIT_DIR_MIN_SQ {
        init_dir
    } else {
        [1.0, 0.0, 0.0]
    };

    let mut pts = [MinkVertex::ZERO; 4];
    pts[0] = support_mink(a, b, d0);
    let mut len = 1_usize;

    for _ in 0..MAX_GJK_ITERS {
        let (p, pa, pb, contains_origin) = reduce_simplex_and_closest(&mut pts, &mut len);
        let dist_sq = norm_sq3(p);
        if contains_origin || dist_sq <= ORIGIN_EPS_SQ {
            return GjkResult::Intersecting(Box::new(Simplex { pts, len }));
        }
        let dist = dist_sq.sqrt();
        let search_dir = scale3(p, -1.0 / dist);
        let w = support_mink(a, b, search_dir);

        let w_proj_along_p = dot3(w.v, p) / dist;
        let gap = dist - w_proj_along_p;
        if gap <= GJK_GAP_REL * (1.0 + dist) {
            return GjkResult::Separated {
                distance: dist,
                point_a: pa,
                point_b: pb,
            };
        }

        let dup = pts
            .iter()
            .take(len)
            .any(|s| norm_sq3(sub3(s.v, w.v)) <= GJK_DUP_EPS_SQ);
        if dup || len >= 4 {
            return GjkResult::Separated {
                distance: dist,
                point_a: pa,
                point_b: pb,
            };
        }

        if let Some(slot) = pts.get_mut(len) {
            *slot = w;
        }
        len += 1;
    }

    let (p, pa, pb, contains_origin) = reduce_simplex_and_closest(&mut pts, &mut len);
    if contains_origin || norm_sq3(p) <= ORIGIN_EPS_SQ {
        GjkResult::Intersecting(Box::new(Simplex { pts, len }))
    } else {
        GjkResult::Separated {
            distance: norm3(p),
            point_a: pa,
            point_b: pb,
        }
    }
}

type Reduced = ([f64; 3], [f64; 3], [f64; 3], bool);

/// Reduces the simplex to the feature nearest the origin; returns that point, its witnesses,
/// and whether the origin lies inside.
pub(super) fn reduce_simplex_and_closest(pts: &mut [MinkVertex; 4], len: &mut usize) -> Reduced {
    match *len {
        0 => ([0.0; 3], [0.0; 3], [0.0; 3], false),
        1 => {
            let v0 = pts[0];
            let inside = norm_sq3(v0.v) <= ORIGIN_EPS_SQ;
            (v0.v, v0.a, v0.b, inside)
        }
        2 => reduce_segment(pts, len),
        3 => reduce_triangle(pts, len),
        _ => reduce_tetrahedron(pts, len),
    }
}

/// Support-point witnesses `(on a, on b)` of the triangle point with barycentric weights `[u, v, w]`.
pub(super) fn barycentric_witness(
    tri: [MinkVertex; 3],
    [u, v, w]: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let [v0, v1, v2] = tri;
    let pa = add3(add3(scale3(v0.a, u), scale3(v1.a, v)), scale3(v2.a, w));
    let pb = add3(add3(scale3(v0.b, u), scale3(v1.b, v)), scale3(v2.b, w));
    (pa, pb)
}

fn reduce_segment(pts: &mut [MinkVertex; 4], len: &mut usize) -> Reduced {
    let v0 = pts[0];
    let v1 = pts[1];
    let ab = sub3(v1.v, v0.v);
    let denom = dot3(ab, ab);
    if denom <= ORIGIN_EPS_SQ {
        *len = 1;
        return (v0.v, v0.a, v0.b, norm_sq3(v0.v) <= ORIGIN_EPS_SQ);
    }
    let t = (-dot3(v0.v, ab) / denom).clamp(0.0, 1.0);
    if t <= SEG_T_EPS {
        *len = 1;
        return (v0.v, v0.a, v0.b, norm_sq3(v0.v) <= ORIGIN_EPS_SQ);
    }
    if t >= 1.0 - SEG_T_EPS {
        pts[0] = v1;
        *len = 1;
        return (v1.v, v1.a, v1.b, norm_sq3(v1.v) <= ORIGIN_EPS_SQ);
    }
    let w0 = 1.0 - t;
    let p = add3(scale3(v0.v, w0), scale3(v1.v, t));
    let pa = add3(scale3(v0.a, w0), scale3(v1.a, t));
    let pb = add3(scale3(v0.b, w0), scale3(v1.b, t));
    *len = 2;
    (p, pa, pb, norm_sq3(p) <= ORIGIN_EPS_SQ)
}

fn reduce_triangle(pts: &mut [MinkVertex; 4], len: &mut usize) -> Reduced {
    let v0 = pts[0];
    let v1 = pts[1];
    let v2 = pts[2];
    let (p, [u, v, w]) = closest_point_on_triangle_bary([0.0; 3], v0.v, v1.v, v2.v);
    let (pa, pb) = barycentric_witness([v0, v1, v2], [u, v, w]);

    let mut next_len = 0_usize;
    let mut kept = [v0; 4];
    for (weight, vert) in [(u, v0), (v, v1), (w, v2)] {
        if weight > BARY_KEEP_EPS {
            if let Some(slot) = kept.get_mut(next_len) {
                *slot = vert;
            }
            next_len += 1;
        }
    }
    if next_len == 0 {
        kept[0] = v0;
        next_len = 1;
    }
    for (dst, src) in pts.iter_mut().zip(kept.iter()).take(next_len) {
        *dst = *src;
    }
    *len = next_len;
    (p, pa, pb, norm_sq3(p) <= ORIGIN_EPS_SQ)
}

fn reduce_tetrahedron(pts: &mut [MinkVertex; 4], len: &mut usize) -> Reduced {
    const FACES: [(usize, usize, usize, usize); 4] =
        [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)];
    let orig = *pts;
    let mut best_d2 = f64::INFINITY;
    let mut best_face: Option<(usize, [MinkVertex; 4])> = None;
    let mut best_result = ([0.0; 3], [0.0; 3], [0.0; 3]);
    let mut any_outside = false;
    let mut degenerate = false;

    for (i0, i1, i2, i_opp) in FACES {
        let a = vertex_at(&orig, i0).v;
        let b = vertex_at(&orig, i1).v;
        let c = vertex_at(&orig, i2).v;
        let opp = vertex_at(&orig, i_opp).v;
        let n = cross3(sub3(b, a), sub3(c, a));
        let side_opp = dot3(n, sub3(opp, a));
        let side_origin = dot3(n, scale3(a, -1.0));
        let face_degenerate = side_opp.abs() <= TET_DEGENERATE_REL * norm3(n).max(1.0);
        if face_degenerate {
            degenerate = true;
        }
        let is_outside = if face_degenerate {
            true
        } else {
            side_opp * side_origin < TET_OUTSIDE_REL * norm_sq3(n).max(1.0)
        };
        if is_outside {
            if !face_degenerate {
                any_outside = true;
            }
            let mut face_pts = [
                vertex_at(&orig, i0),
                vertex_at(&orig, i1),
                vertex_at(&orig, i2),
                vertex_at(&orig, i0),
            ];
            let mut face_len = 3_usize;
            let (p, pa, pb, _) = reduce_triangle(&mut face_pts, &mut face_len);
            let d2 = norm_sq3(p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_face = Some((face_len, face_pts));
                best_result = (p, pa, pb);
            }
        }
    }

    if !any_outside && !degenerate {
        return ([0.0; 3], [0.0; 3], [0.0; 3], true);
    }

    if let Some((face_len, face_pts)) = best_face {
        if !any_outside && best_d2 <= ORIGIN_EPS_SQ {
            return ([0.0; 3], [0.0; 3], [0.0; 3], true);
        }
        *pts = face_pts;
        *len = face_len;
        return (
            best_result.0,
            best_result.1,
            best_result.2,
            best_d2 <= ORIGIN_EPS_SQ,
        );
    }

    ([0.0; 3], [0.0; 3], [0.0; 3], true)
}

/// Closest point on triangle `(a, b, c)` to `p` with barycentric weights `[u, v, w]`
/// (`u` for `a`).
///
/// Kept separate from `closest_on_triangle_raw`: its region arithmetic and degenerate-triangle
/// behaviour differ, and GJK/EPA results depend on those exact operations.
pub(super) fn closest_point_on_triangle_bary(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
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
