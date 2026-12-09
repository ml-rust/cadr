//! Expanding polytope algorithm: penetration depth of overlapping convex shapes.

use crate::surface::{add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

use super::convex::ConvexShape;
use super::gjk::{
    MinkVertex, Simplex, barycentric_witness, closest_point_on_triangle_bary,
    reduce_simplex_and_closest, support_mink, vertex_at,
};
use super::sat::midpoint3;

/// Maximum EPA expansion iterations.
const MAX_EPA_ITERS: usize = 64;
/// Face count at which EPA stops expanding.
const MAX_EPA_FACES: usize = 256;
/// Squared distance at or below which a new support point duplicates a polytope vertex.
const EPA_DUP_EPS_SQ: f64 = 1e-18;
/// Support-distance growth at or below which EPA reports convergence.
const EPA_CONVERGE_EPS: f64 = 1e-7;
/// Signed distance above which a face is visible from a new support point.
const EPA_VISIBLE_EPS: f64 = 1e-10;
/// Squared distance above which a probe support point is distinct from the simplex vertex.
const INFLATE_POINT_EPS_SQ: f64 = 1e-16;
/// Squared length at or below which an edge-direction cross product is skipped.
const INFLATE_PERP_EPS_SQ: f64 = 1e-18;
/// Squared area above which a probe support point lifts a segment into a triangle.
const INFLATE_AREA_EPS_SQ: f64 = 1e-14;
/// Squared normal length at or below which the triangle is degenerate.
const INFLATE_NORMAL_EPS_SQ: f64 = 1e-20;
/// Relative volume above which a probe support point lifts a triangle into a tetrahedron.
const INFLATE_VOLUME_REL: f64 = 1e-12;
/// Face normal length at or below which a candidate face is discarded.
const EPA_FACE_MIN_LEN: f64 = 1e-14;

/// Penetration of two overlapping convex shapes found by EPA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penetration {
    /// Penetration depth (`>= 0.0`).
    pub depth: f64,
    /// Unit direction of minimum penetration on the Minkowski difference `a - b`.
    ///
    /// Translating `a` by `-normal * depth` resolves the overlap. It is the zero vector when
    /// the simplex was too degenerate to build a polytope (`depth` is then `0.0`).
    pub normal: [f64; 3],
    /// Witness point on the first shape.
    pub point_a: [f64; 3],
    /// Witness point on the second shape.
    pub point_b: [f64; 3],
}

impl Penetration {
    /// Midpoint of the two witness points, used as the contact location.
    #[must_use]
    pub fn contact_point(&self) -> [f64; 3] {
        midpoint3(self.point_a, self.point_b)
    }
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: [f64; 3],
    dist: f64,
}

/// Computes the penetration depth of two overlapping convex shapes with EPA.
///
/// `simplex` is the terminal simplex from [`gjk_distance`](super::gjk_distance). Returns
/// `None` only if no polytope face survives. Stops after 64 iterations or 256 faces and
/// reports the closest face found so far.
#[must_use]
pub fn epa_penetration<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(
    a: &A,
    b: &B,
    simplex: &Simplex,
) -> Option<Penetration> {
    let mut pts = simplex.pts;
    let mut len = simplex.len;
    if !inflate_to_tetrahedron(a, b, &mut pts, &mut len) {
        let (_, pa, pb, _) = reduce_simplex_and_closest(&mut pts, &mut len);
        return Some(Penetration {
            depth: 0.0,
            normal: [0.0; 3],
            point_a: pa,
            point_b: pb,
        });
    }

    let mut verts = pts.to_vec();
    let interior = scale3(
        add3(add3(pts[0].v, pts[1].v), add3(pts[2].v, pts[3].v)),
        0.25,
    );

    let mut faces = Vec::with_capacity(32);
    for (i0, i1, i2) in [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)] {
        if let Some(f) = make_epa_face(&verts, interior, i0, i1, i2) {
            faces.push(f);
        }
    }
    if faces.len() < 4 {
        return Some(Penetration {
            depth: 0.0,
            normal: [0.0; 3],
            point_a: pts[0].a,
            point_b: pts[0].b,
        });
    }

    for _ in 0..MAX_EPA_ITERS {
        let Some(best) = closest_face(&faces) else {
            break;
        };

        let w = support_mink(a, b, best.normal);
        let w_dist = dot3(w.v, best.normal);
        let duplicate = verts
            .iter()
            .any(|v| norm_sq3(sub3(v.v, w.v)) <= EPA_DUP_EPS_SQ);
        if duplicate || w_dist - best.dist <= EPA_CONVERGE_EPS || faces.len() >= MAX_EPA_FACES {
            return Some(epa_face_contact(&verts, best));
        }

        let visible: Vec<bool> = faces
            .iter()
            .map(|face| {
                let v0 = vertex_at(&verts, face.idx[0]).v;
                dot3(face.normal, sub3(w.v, v0)) > EPA_VISIBLE_EPS
            })
            .collect();
        if !visible.iter().any(|&v| v) {
            return Some(epa_face_contact(&verts, best));
        }

        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut kept_faces = Vec::with_capacity(faces.len());
        for (face, is_visible) in faces.into_iter().zip(visible) {
            if is_visible {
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

    closest_face(&faces).map(|best| epa_face_contact(&verts, best))
}

/// Returns the face nearest the origin (first one on ties).
fn closest_face(faces: &[EpaFace]) -> Option<EpaFace> {
    faces
        .iter()
        .min_by(|f0, f1| f0.dist.total_cmp(&f1.dist))
        .copied()
}

/// Grows a 1-, 2-, or 3-vertex simplex to a tetrahedron; returns whether that succeeded.
fn inflate_to_tetrahedron<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(
    a: &A,
    b: &B,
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
            if norm_sq3(sub3(w.v, simplex[0].v)) > INFLATE_POINT_EPS_SQ {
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
            if norm_sq3(perp) <= INFLATE_PERP_EPS_SQ {
                continue;
            }
            for sgn in [1.0, -1.0] {
                let w = support_mink(a, b, scale3(perp, sgn));
                if norm_sq3(cross3(edge, sub3(w.v, simplex[0].v))) > INFLATE_AREA_EPS_SQ {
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
        if norm_sq3(normal) <= INFLATE_NORMAL_EPS_SQ {
            return false;
        }
        for sgn in [1.0, -1.0] {
            let w = support_mink(a, b, scale3(normal, sgn));
            let vol = dot3(normal, sub3(w.v, simplex[0].v)).abs();
            if vol > INFLATE_VOLUME_REL * norm3(normal) {
                simplex[3] = w;
                *len = 4;
                break;
            }
        }
    }
    *len == 4
}

/// Builds a face with its normal oriented away from `interior`, or `None` if degenerate.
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
    if !n_len.is_finite() || n_len <= EPA_FACE_MIN_LEN {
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

/// Penetration reported for `face`, with witnesses from the origin's projection onto it.
fn epa_face_contact(verts: &[MinkVertex], face: EpaFace) -> Penetration {
    let v0 = vertex_at(verts, face.idx[0]);
    let v1 = vertex_at(verts, face.idx[1]);
    let v2 = vertex_at(verts, face.idx[2]);
    let (_, [u, v, w]) = closest_point_on_triangle_bary([0.0; 3], v0.v, v1.v, v2.v);
    let (pa, pb) = barycentric_witness([v0, v1, v2], [u, v, w]);
    Penetration {
        depth: face.dist.max(0.0),
        normal: face.normal,
        point_a: pa,
        point_b: pb,
    }
}
