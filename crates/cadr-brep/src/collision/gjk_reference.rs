//! Verbatim copy of the downstream enum-based GJK + EPA, used only to check bitwise parity.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use crate::collision::Obb;
use crate::surface::{add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

const MAX_GJK_ITERS: usize = 128;
const MAX_EPA_ITERS: usize = 64;
const MAX_EPA_FACES: usize = 256;

#[derive(Debug, Clone, Copy)]
pub(super) enum ConvexShape<'a> {
    Obb(&'a Obb),
    // Kept so the copied match arms stay verbatim; the parity test only drives box pairs.
    #[allow(dead_code)]
    Tri([[f64; 3]; 3]),
}

impl ConvexShape<'_> {
    pub(super) fn center(self) -> [f64; 3] {
        match self {
            Self::Obb(obb) => obb.center,
            Self::Tri([v0, v1, v2]) => [
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0,
            ],
        }
    }

    pub(super) fn support(self, dir: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Obb(obb) => {
                let mut pt = obb.center;
                for k in 0..3 {
                    let sign = if dot3(dir, obb.axes[k]) >= 0.0 {
                        obb.half_extents[k]
                    } else {
                        -obb.half_extents[k]
                    };
                    pt = add3(pt, scale3(obb.axes[k], sign));
                }
                pt
            }
            Self::Tri([v0, v1, v2]) => {
                let d0 = dot3(dir, v0);
                let d1 = dot3(dir, v1);
                let d2 = dot3(dir, v2);
                if d0 >= d1 && d0 >= d2 {
                    v0
                } else if d1 >= d2 {
                    v1
                } else {
                    v2
                }
            }
        }
    }
}

fn midpoint3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

#[derive(Debug, Clone, Copy)]
struct MinkVertex {
    v: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
}

impl MinkVertex {
    const ZERO: Self = Self {
        v: [0.0; 3],
        a: [0.0; 3],
        b: [0.0; 3],
    };
}

enum GjkOutcome {
    Disjoint {
        distance: f64,
        point_a: [f64; 3],
        point_b: [f64; 3],
    },
    Intersecting(usize),
}

fn support_mink(a: ConvexShape<'_>, b: ConvexShape<'_>, dir: [f64; 3]) -> MinkVertex {
    let pa = a.support(dir);
    let pb = b.support(scale3(dir, -1.0));
    MinkVertex {
        v: sub3(pa, pb),
        a: pa,
        b: pb,
    }
}

/// Reference result: `Ok((distance, point_a, point_b))` when disjoint, `Err(depth, contact)` otherwise.
pub(super) fn reference_query(
    a: ConvexShape<'_>,
    b: ConvexShape<'_>,
) -> Result<(f64, [f64; 3], [f64; 3]), Option<(f64, [f64; 3])>> {
    let mut simplex = [MinkVertex::ZERO; 4];
    match gjk_closest_or_intersect(a, b, &mut simplex) {
        GjkOutcome::Disjoint {
            distance,
            point_a,
            point_b,
        } => Ok((distance, point_a, point_b)),
        GjkOutcome::Intersecting(len) => Err(epa_penetration(a, b, simplex, len)),
    }
}

fn gjk_closest_or_intersect(
    a: ConvexShape<'_>,
    b: ConvexShape<'_>,
    simplex: &mut [MinkVertex; 4],
) -> GjkOutcome {
    let init_dir = sub3(a.center(), b.center());
    let d0 = if norm_sq3(init_dir) > 1e-24 {
        init_dir
    } else {
        [1.0, 0.0, 0.0]
    };

    simplex[0] = support_mink(a, b, d0);
    let mut len = 1_usize;

    for _ in 0..MAX_GJK_ITERS {
        let (p, pa, pb, contains_origin) = reduce_simplex_and_closest(simplex, &mut len);
        let dist_sq = norm_sq3(p);
        if contains_origin || dist_sq <= 1e-24 {
            return GjkOutcome::Intersecting(len);
        }
        let dist = dist_sq.sqrt();
        let search_dir = scale3(p, -1.0 / dist);
        let w = support_mink(a, b, search_dir);

        let w_proj_along_p = dot3(w.v, p) / dist;
        let gap = dist - w_proj_along_p;
        if gap <= 1e-10 * (1.0 + dist) {
            return GjkOutcome::Disjoint {
                distance: dist,
                point_a: pa,
                point_b: pb,
            };
        }

        let dup = simplex[..len]
            .iter()
            .any(|s| norm_sq3(sub3(s.v, w.v)) <= 1e-22);
        if dup || len >= 4 {
            return GjkOutcome::Disjoint {
                distance: dist,
                point_a: pa,
                point_b: pb,
            };
        }

        simplex[len] = w;
        len += 1;
    }

    let (p, pa, pb, contains_origin) = reduce_simplex_and_closest(simplex, &mut len);
    if contains_origin || norm_sq3(p) <= 1e-24 {
        GjkOutcome::Intersecting(len)
    } else {
        GjkOutcome::Disjoint {
            distance: norm3(p),
            point_a: pa,
            point_b: pb,
        }
    }
}

fn reduce_simplex_and_closest(
    pts: &mut [MinkVertex; 4],
    len: &mut usize,
) -> ([f64; 3], [f64; 3], [f64; 3], bool) {
    match *len {
        0 => ([0.0; 3], [0.0; 3], [0.0; 3], false),
        1 => {
            let v0 = pts[0];
            let inside = norm_sq3(v0.v) <= 1e-24;
            (v0.v, v0.a, v0.b, inside)
        }
        2 => reduce_segment(pts, len),
        3 => reduce_triangle(pts, len),
        _ => reduce_tetrahedron(pts, len),
    }
}

fn reduce_segment(
    pts: &mut [MinkVertex; 4],
    len: &mut usize,
) -> ([f64; 3], [f64; 3], [f64; 3], bool) {
    let v0 = pts[0];
    let v1 = pts[1];
    let ab = sub3(v1.v, v0.v);
    let denom = dot3(ab, ab);
    if denom <= 1e-24 {
        *len = 1;
        return (v0.v, v0.a, v0.b, norm_sq3(v0.v) <= 1e-24);
    }
    let t = (-dot3(v0.v, ab) / denom).clamp(0.0, 1.0);
    if t <= 1e-12 {
        *len = 1;
        return (v0.v, v0.a, v0.b, norm_sq3(v0.v) <= 1e-24);
    }
    if t >= 1.0 - 1e-12 {
        pts[0] = v1;
        *len = 1;
        return (v1.v, v1.a, v1.b, norm_sq3(v1.v) <= 1e-24);
    }
    let w0 = 1.0 - t;
    let p = add3(scale3(v0.v, w0), scale3(v1.v, t));
    let pa = add3(scale3(v0.a, w0), scale3(v1.a, t));
    let pb = add3(scale3(v0.b, w0), scale3(v1.b, t));
    *len = 2;
    (p, pa, pb, norm_sq3(p) <= 1e-24)
}

fn reduce_triangle(
    pts: &mut [MinkVertex; 4],
    len: &mut usize,
) -> ([f64; 3], [f64; 3], [f64; 3], bool) {
    let v0 = pts[0];
    let v1 = pts[1];
    let v2 = pts[2];
    let (p, [u, v, w]) = closest_point_on_triangle_bary([0.0; 3], v0.v, v1.v, v2.v);
    let pa = add3(add3(scale3(v0.a, u), scale3(v1.a, v)), scale3(v2.a, w));
    let pb = add3(add3(scale3(v0.b, u), scale3(v1.b, v)), scale3(v2.b, w));

    let mut next_len = 0_usize;
    let mut kept = [v0; 4];
    for (weight, vert) in [(u, v0), (v, v1), (w, v2)] {
        if weight > 1e-12 {
            kept[next_len] = vert;
            next_len += 1;
        }
    }
    if next_len == 0 {
        kept[0] = v0;
        next_len = 1;
    }
    pts[..next_len].copy_from_slice(&kept[..next_len]);
    *len = next_len;
    (p, pa, pb, norm_sq3(p) <= 1e-24)
}

fn reduce_tetrahedron(
    pts: &mut [MinkVertex; 4],
    len: &mut usize,
) -> ([f64; 3], [f64; 3], [f64; 3], bool) {
    const FACES: [(usize, usize, usize, usize); 4] =
        [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)];
    let orig = *pts;
    let mut best_d2 = f64::INFINITY;
    let mut best_face: Option<(usize, [MinkVertex; 4])> = None;
    let mut best_result = ([0.0; 3], [0.0; 3], [0.0; 3]);
    let mut any_outside = false;
    let mut degenerate = false;

    for (i0, i1, i2, i_opp) in FACES {
        let a = orig[i0].v;
        let b = orig[i1].v;
        let c = orig[i2].v;
        let opp = orig[i_opp].v;
        let n = cross3(sub3(b, a), sub3(c, a));
        let side_opp = dot3(n, sub3(opp, a));
        let side_origin = dot3(n, scale3(a, -1.0));
        if side_opp.abs() <= 1e-18 * norm3(n).max(1.0) {
            degenerate = true;
        }
        let is_outside = if side_opp.abs() <= 1e-18 * norm3(n).max(1.0) {
            true
        } else {
            side_opp * side_origin < -1e-20 * norm_sq3(n).max(1.0)
        };
        if is_outside {
            if side_opp.abs() > 1e-18 * norm3(n).max(1.0) {
                any_outside = true;
            }
            let mut face_pts = [orig[i0], orig[i1], orig[i2], orig[i0]];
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
        if !any_outside && best_d2 <= 1e-24 {
            return ([0.0; 3], [0.0; 3], [0.0; 3], true);
        }
        *pts = face_pts;
        *len = face_len;
        return (
            best_result.0,
            best_result.1,
            best_result.2,
            best_d2 <= 1e-24,
        );
    }

    ([0.0; 3], [0.0; 3], [0.0; 3], true)
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: [f64; 3],
    dist: f64,
}

fn epa_penetration(
    a: ConvexShape<'_>,
    b: ConvexShape<'_>,
    mut simplex: [MinkVertex; 4],
    mut len: usize,
) -> Option<(f64, [f64; 3])> {
    if !inflate_to_tetrahedron(a, b, &mut simplex, &mut len) {
        let (_, pa, pb, _) = reduce_simplex_and_closest(&mut simplex, &mut len);
        return Some((0.0, midpoint3(pa, pb)));
    }

    let mut verts = simplex.to_vec();
    let interior = scale3(
        add3(add3(verts[0].v, verts[1].v), add3(verts[2].v, verts[3].v)),
        0.25,
    );

    let mut faces = Vec::with_capacity(32);
    for (i0, i1, i2) in [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)] {
        if let Some(f) = make_epa_face(&verts, interior, i0, i1, i2) {
            faces.push(f);
        }
    }
    if faces.len() < 4 {
        return Some((0.0, midpoint3(verts[0].a, verts[0].b)));
    }

    for _ in 0..MAX_EPA_ITERS {
        let Some((best_idx, best)) = faces
            .iter()
            .enumerate()
            .min_by(|(_, f0), (_, f1)| f0.dist.total_cmp(&f1.dist))
            .map(|(idx, f)| (idx, *f))
        else {
            break;
        };

        let w = support_mink(a, b, best.normal);
        let w_dist = dot3(w.v, best.normal);
        let duplicate = verts.iter().any(|v| norm_sq3(sub3(v.v, w.v)) <= 1e-18);
        if duplicate || w_dist - best.dist <= 1e-7 || faces.len() >= MAX_EPA_FACES {
            return Some(epa_face_contact(&verts, best));
        }

        let mut visible = vec![false; faces.len()];
        let mut any_vis = false;
        for (idx, face) in faces.iter().enumerate() {
            let v0 = verts[face.idx[0]].v;
            if dot3(face.normal, sub3(w.v, v0)) > 1e-10 {
                visible[idx] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            return Some(epa_face_contact(&verts, faces[best_idx]));
        }

        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut kept_faces = Vec::with_capacity(faces.len());
        for (idx, face) in faces.into_iter().enumerate() {
            if visible[idx] {
                for (ea, eb) in [
                    (face.idx[0], face.idx[1]),
                    (face.idx[1], face.idx[2]),
                    (face.idx[2], face.idx[0]),
                ] {
                    if let Some(pos) = edges.iter().position(|&(x, y)| x == eb && y == ea) {
                        edges.swap_remove(pos);
                    } else {
                        edges.push((ea, eb));
                    }
                }
            } else {
                kept_faces.push(face);
            }
        }
        faces = kept_faces;

        if edges.is_empty() {
            return Some(epa_face_contact(&verts, best));
        }

        let new_idx = verts.len();
        verts.push(w);
        for (ea, eb) in edges {
            if let Some(f) = make_epa_face(&verts, interior, ea, eb, new_idx) {
                faces.push(f);
            }
        }
        if faces.is_empty() {
            return Some(epa_face_contact(&verts, best));
        }
    }

    faces
        .iter()
        .min_by(|f0, f1| f0.dist.total_cmp(&f1.dist))
        .map(|&best| epa_face_contact(&verts, best))
}

fn inflate_to_tetrahedron(
    a: ConvexShape<'_>,
    b: ConvexShape<'_>,
    simplex: &mut [MinkVertex; 4],
    len: &mut usize,
) -> bool {
    const DIRS: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    if *len == 0 {
        return false;
    }
    if *len == 1 {
        for dir in DIRS {
            let w = support_mink(a, b, dir);
            if norm_sq3(sub3(w.v, simplex[0].v)) > 1e-16 {
                simplex[1] = w;
                *len = 2;
                break;
            }
        }
    }
    if *len == 2 {
        let edge = sub3(simplex[1].v, simplex[0].v);
        for dir in DIRS {
            let perp = cross3(edge, dir);
            if norm_sq3(perp) <= 1e-18 {
                continue;
            }
            for sgn in [1.0, -1.0] {
                let w = support_mink(a, b, scale3(perp, sgn));
                if norm_sq3(cross3(edge, sub3(w.v, simplex[0].v))) > 1e-14 {
                    simplex[2] = w;
                    *len = 3;
                    break;
                }
            }
            if *len == 3 {
                break;
            }
        }
    }
    if *len == 3 {
        let normal = cross3(
            sub3(simplex[1].v, simplex[0].v),
            sub3(simplex[2].v, simplex[0].v),
        );
        if norm_sq3(normal) <= 1e-20 {
            return false;
        }
        for sgn in [1.0, -1.0] {
            let w = support_mink(a, b, scale3(normal, sgn));
            let vol = dot3(normal, sub3(w.v, simplex[0].v)).abs();
            if vol > 1e-12 * norm3(normal) {
                simplex[3] = w;
                *len = 4;
                break;
            }
        }
    }
    *len == 4
}

fn make_epa_face(
    verts: &[MinkVertex],
    interior: [f64; 3],
    i0: usize,
    mut i1: usize,
    mut i2: usize,
) -> Option<EpaFace> {
    let v0 = verts.get(i0)?.v;
    let v1 = verts.get(i1)?.v;
    let v2 = verts.get(i2)?.v;
    let mut normal = cross3(sub3(v1, v0), sub3(v2, v0));
    let n_len = norm3(normal);
    if !n_len.is_finite() || n_len <= 1e-14 {
        return None;
    }
    normal = scale3(normal, 1.0 / n_len);
    if dot3(normal, sub3(v0, interior)) < 0.0 {
        std::mem::swap(&mut i1, &mut i2);
        normal = scale3(normal, -1.0);
    }
    let dist = dot3(normal, v0);
    Some(EpaFace {
        idx: [i0, i1, i2],
        normal,
        dist,
    })
}

fn epa_face_contact(verts: &[MinkVertex], face: EpaFace) -> (f64, [f64; 3]) {
    let v0 = verts[face.idx[0]];
    let v1 = verts[face.idx[1]];
    let v2 = verts[face.idx[2]];
    let (_, [u, v, w]) = closest_point_on_triangle_bary([0.0; 3], v0.v, v1.v, v2.v);
    let pa = add3(add3(scale3(v0.a, u), scale3(v1.a, v)), scale3(v2.a, w));
    let pb = add3(add3(scale3(v0.b, u), scale3(v1.b, v)), scale3(v2.b, w));
    (face.dist.max(0.0), midpoint3(pa, pb))
}

fn closest_point_on_triangle_bary(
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
