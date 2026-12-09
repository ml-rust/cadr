//! Triangle-triangle intersection and ray-parity containment tests for closed meshes.

use crate::surface::{add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

use super::closest::closest_on_triangle_raw;
use super::sat::{average_points, midpoint3};

/// Triangle areas (normal lengths) at or below this value are treated as degenerate.
const EPS_ZERO: f64 = 1e-12;
/// Signed plane distances with magnitude below this value are snapped to zero.
const PLANE_DIST_ZERO_TOL: f64 = 1e-11;
/// Squared length of the plane-plane line direction at or below which planes are coplanar.
const COPLANAR_LINE_DIR_SQ: f64 = 1e-16;
/// Slack on the overlap of the two intersection intervals along the plane-plane line.
const INTERVAL_OVERLAP_TOL: f64 = 1e-11;
/// Signed 2D area magnitude below which a point is treated as on a triangle edge.
const POINT_IN_TRI_2D_TOL: f64 = 1e-12;
/// 2D cross products at or below this magnitude mark segments as parallel.
const SEG_SEG_PARALLEL_TOL: f64 = 1e-14;
/// Slack on the segment parameters when intersecting 2D segments.
const SEG_SEG_PARAM_TOL: f64 = 1e-12;
/// Determinant magnitude at or below which a ray is parallel to the triangle plane.
const RAY_PARALLEL_TOL: f64 = 1e-14;
/// Minimum ray parameter for a hit to count (rejects the origin's own surface).
pub(crate) const RAY_HIT_MIN_T: f64 = 1e-12;
/// Meshes with fewer triangles than this cannot enclose a volume.
pub(crate) const MIN_CLOSED_MESH_TRIANGLES: usize = 4;

/// Relative `t` difference below which two ray hits count as one surface crossing.
const CROSSING_MERGE_REL_TOL: f64 = 1e-9;

/// Default ray direction for the parity tests: `+x`.
pub const DEFAULT_RAY_DIR: [f64; 3] = [1.0, 0.0, 0.0];

/// Contact between two intersecting triangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriTriContact {
    /// Penetration extent. For crossing triangles this is the smaller of the two
    /// plane-penetration extents; for coplanar triangles it is the diagonal of the box
    /// bounding the intersection points.
    pub depth: f64,
    /// Unit normal of the first triangle.
    pub normal: [f64; 3],
    /// Representative contact point on the intersection.
    pub point: [f64; 3],
}

/// Tests two triangles for intersection (Moeller 1997), including the coplanar case.
///
/// Returns `None` when the triangles are disjoint or either is degenerate.
#[must_use]
pub fn triangle_triangle_intersection(
    a: &[[f64; 3]; 3],
    b: &[[f64; 3]; 3],
) -> Option<TriTriContact> {
    let (depth, point) = moller_tri_tri_intersect(*a, *b)?;
    let n1_raw = cross3(sub3(a[1], a[0]), sub3(a[2], a[0]));
    let normal = scale3(n1_raw, 1.0 / norm3(n1_raw));
    Some(TriTriContact {
        depth,
        normal,
        point,
    })
}

/// Moeller triangle-triangle test returning `(penetration, point)`.
fn moller_tri_tri_intersect(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> Option<(f64, [f64; 3])> {
    let [v0, v1, v2] = t1;
    let [u0, u1, u2] = t2;

    let n2_raw = cross3(sub3(u1, u0), sub3(u2, u0));
    let n2_len = norm3(n2_raw);
    let n1_raw = cross3(sub3(v1, v0), sub3(v2, v0));
    let n1_len = norm3(n1_raw);
    if n1_len <= EPS_ZERO || n2_len <= EPS_ZERO {
        return None;
    }
    let n2 = scale3(n2_raw, 1.0 / n2_len);
    let n1 = scale3(n1_raw, 1.0 / n1_len);

    let d2 = -dot3(n2, u0);
    let dv = [
        clamp_zero_eps(dot3(n2, v0) + d2, PLANE_DIST_ZERO_TOL),
        clamp_zero_eps(dot3(n2, v1) + d2, PLANE_DIST_ZERO_TOL),
        clamp_zero_eps(dot3(n2, v2) + d2, PLANE_DIST_ZERO_TOL),
    ];
    if (dv[0] > 0.0 && dv[1] > 0.0 && dv[2] > 0.0) || (dv[0] < 0.0 && dv[1] < 0.0 && dv[2] < 0.0) {
        return None;
    }

    let d1 = -dot3(n1, v0);
    let du = [
        clamp_zero_eps(dot3(n1, u0) + d1, PLANE_DIST_ZERO_TOL),
        clamp_zero_eps(dot3(n1, u1) + d1, PLANE_DIST_ZERO_TOL),
        clamp_zero_eps(dot3(n1, u2) + d1, PLANE_DIST_ZERO_TOL),
    ];
    if (du[0] > 0.0 && du[1] > 0.0 && du[2] > 0.0) || (du[0] < 0.0 && du[1] < 0.0 && du[2] < 0.0) {
        return None;
    }

    let line_dir = cross3(n1, n2);
    if norm_sq3(line_dir) <= COPLANAR_LINE_DIR_SQ {
        return coplanar_tri_tri_intersect(t1, t2, n1);
    }

    let (t1_lo, t1_hi, p1_lo, p1_hi) = compute_interval_3d(t1, dv, line_dir)?;
    let (t2_lo, t2_hi, p2_lo, p2_hi) = compute_interval_3d(t2, du, line_dir)?;

    let lo = t1_lo.max(t2_lo);
    let hi = t1_hi.min(t2_hi);
    if lo > hi + INTERVAL_OVERLAP_TOL {
        return None;
    }

    let overlap_mid = if t1_lo >= t2_lo && t1_hi <= t2_hi {
        midpoint3(p1_lo, p1_hi)
    } else if t2_lo >= t1_lo && t2_hi <= t1_hi {
        midpoint3(p2_lo, p2_hi)
    } else if t1_lo >= t2_lo {
        midpoint3(p1_lo, p2_hi)
    } else {
        midpoint3(p2_lo, p1_hi)
    };

    let pen_a = plane_penetration_extent(dv);
    let pen_b = plane_penetration_extent(du);
    Some((pen_a.min(pen_b), overlap_mid))
}

/// Smaller of the largest positive and largest negative signed plane distance.
fn plane_penetration_extent(dists: [f64; 3]) -> f64 {
    let max_pos = dists.iter().copied().fold(0.0_f64, f64::max);
    let max_neg = dists.iter().map(|d| (-d).max(0.0)).fold(0.0_f64, f64::max);
    max_pos.min(max_neg)
}

/// Index of the component of `v` with the largest magnitude (first wins ties).
fn major_axis(v: [f64; 3]) -> usize {
    if v[0].abs() >= v[1].abs() && v[0].abs() >= v[2].abs() {
        0
    } else if v[1].abs() >= v[2].abs() {
        1
    } else {
        2
    }
}

/// Interval a triangle cuts on the plane-plane line, as `(lo, hi, lo_point, hi_point)`.
///
/// `d` holds the signed distances of the triangle's vertices to the other plane. The
/// interval is parameterized by the dominant axis of `line_dir`.
fn compute_interval_3d(
    tri: [[f64; 3]; 3],
    d: [f64; 3],
    line_dir: [f64; 3],
) -> Option<(f64, f64, [f64; 3], [f64; 3])> {
    let axis = major_axis(line_dir);
    let sgn = if line_dir[axis] >= 0.0 { 1.0 } else { -1.0 };
    let pts = [(tri[0], d[0]), (tri[1], d[1]), (tri[2], d[2])];

    // At most three cut points exist: vertices on the plane plus strict sign-change edges.
    let mut cut_pts = [(0.0, [0.0; 3]); 3];
    let mut cut_len = 0_usize;
    let mut push_cut = |item: (f64, [f64; 3])| {
        if let Some(slot) = cut_pts.get_mut(cut_len) {
            *slot = item;
            cut_len += 1;
        }
    };
    for &(p, dist) in &pts {
        if dist == 0.0 {
            push_cut((p[axis] * sgn, p));
        }
    }
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let (pa, da) = pts[i];
        let (pb, db) = pts[j];
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let alpha = da / (da - db);
            let p = add3(pa, scale3(sub3(pb, pa), alpha));
            push_cut((p[axis] * sgn, p));
        }
    }
    let first = *cut_pts.first().filter(|_| cut_len > 0)?;
    let mut lo = first;
    let mut hi = first;
    for &item in cut_pts.iter().take(cut_len).skip(1) {
        if item.0 < lo.0 {
            lo = item;
        }
        if item.0 > hi.0 {
            hi = item;
        }
    }
    Some((lo.0, hi.0, lo.1, hi.1))
}

/// Coplanar triangle overlap via projection to the plane's dominant 2D frame.
fn coplanar_tri_tri_intersect(
    t1: [[f64; 3]; 3],
    t2: [[f64; 3]; 3],
    normal: [f64; 3],
) -> Option<(f64, [f64; 3])> {
    let drop_axis = major_axis(normal);
    let ax_u = (drop_axis + 1) % 3;
    let ax_v = (drop_axis + 2) % 3;
    let p1 = t1.map(|p| [p[ax_u], p[ax_v]]);
    let p2 = t2.map(|p| [p[ax_u], p[ax_v]]);

    let mut hits = Vec::with_capacity(24);
    for (idx, &q) in p1.iter().enumerate() {
        if point_in_tri_2d(q, p2) {
            hits.push(t1[idx]);
        }
    }
    for (idx, &q) in p2.iter().enumerate() {
        if point_in_tri_2d(q, p1) {
            hits.push(t2[idx]);
        }
    }
    for i in 0..3 {
        let a0 = p1[i];
        let a1 = p1[(i + 1) % 3];
        let w0 = t1[i];
        let w1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = p2[j];
            let b1 = p2[(j + 1) % 3];
            if let Some(t) = seg_seg_2d_intersect(a0, a1, b0, b1) {
                hits.push(add3(w0, scale3(sub3(w1, w0), t)));
            }
        }
    }

    let first = *hits.first()?;
    let avg = average_points(&hits);
    // Estimate coplanar overlap depth from spread of intersection points.
    let mut min_p = first;
    let mut max_p = first;
    for p in &hits {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    let diag = norm3(sub3(max_p, min_p));
    Some((diag, avg))
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn clamp_zero_eps(val: f64, eps: f64) -> f64 {
    if val.abs() < eps { 0.0 } else { val }
}

/// Whether 2D point `p` lies inside or on the boundary of triangle `tri`.
fn point_in_tri_2d(p: [f64; 2], tri: [[f64; 2]; 3]) -> bool {
    let s0 = cross2(sub2(tri[1], tri[0]), sub2(p, tri[0]));
    let s1 = cross2(sub2(tri[2], tri[1]), sub2(p, tri[1]));
    let s2 = cross2(sub2(tri[0], tri[2]), sub2(p, tri[2]));
    let tol = POINT_IN_TRI_2D_TOL;
    let has_neg = s0 < -tol || s1 < -tol || s2 < -tol;
    let has_pos = s0 > tol || s1 > tol || s2 > tol;
    !(has_neg && has_pos)
}

/// Parameter along `a0`-`a1` where it crosses segment `b0`-`b1`, if they intersect.
fn seg_seg_2d_intersect(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> Option<f64> {
    let r = sub2(a1, a0);
    let s = sub2(b1, b0);
    let denom = cross2(r, s);
    if denom.abs() <= SEG_SEG_PARALLEL_TOL {
        return None;
    }
    let qmp = sub2(b0, a0);
    let t = cross2(qmp, s) / denom;
    let u = cross2(qmp, r) / denom;
    let range = -SEG_SEG_PARAM_TOL..=1.0 + SEG_SEG_PARAM_TOL;
    if range.contains(&t) && range.contains(&u) {
        Some(t.clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Tests whether `point` lies inside a closed triangle mesh by ray-crossing parity.
///
/// Casts one ray from `point` along `ray_dir` and checks for an odd number of triangle
/// surface crossings. Hits whose ray parameters agree within a relative `1e-9` are one
/// crossing, so a ray through an edge or vertex shared by several triangles counts once.
/// A ray that only touches a vertex tangentially still counts as a crossing; choose another
/// direction if that matters. Use [`DEFAULT_RAY_DIR`] unless that direction grazes mesh
/// edges. Returns `false` for meshes with fewer than four triangles.
#[must_use]
pub fn point_inside_closed_mesh(
    point: [f64; 3],
    triangles: &[[[f64; 3]; 3]],
    ray_dir: [f64; 3],
) -> bool {
    if triangles.len() < MIN_CLOSED_MESH_TRIANGLES {
        return false;
    }
    let mut ts: Vec<f64> = triangles
        .iter()
        .filter_map(|&tri| ray_tri_t(point, ray_dir, tri))
        .collect();
    count_surface_crossings(&mut ts) % 2 == 1
}

/// Counts distinct surface crossings among ray parameters `ts` (sorted in place).
///
/// Consecutive parameters closer than a relative `1e-9` merge into one crossing.
pub(crate) fn count_surface_crossings(ts: &mut [f64]) -> usize {
    ts.sort_by(f64::total_cmp);
    let mut count = 0;
    let mut prev: Option<f64> = None;
    for &t in ts.iter() {
        let distinct = prev.is_none_or(|p| t - p > CROSSING_MERGE_REL_TOL * p.abs());
        if distinct {
            count += 1;
        }
        prev = Some(t);
    }
    count
}

/// Depth of `point` inside a closed triangle mesh, or `None` when it is outside.
///
/// The point counts as inside only when rays along both `ray_dir` and `-ray_dir` cross an
/// odd number of triangles. The depth is the distance to the nearest triangle. Returns
/// `None` for meshes with fewer than four triangles.
#[must_use]
pub fn closed_mesh_containment_depth(
    point: [f64; 3],
    triangles: &[[[f64; 3]; 3]],
    ray_dir: [f64; 3],
) -> Option<f64> {
    if triangles.len() < MIN_CLOSED_MESH_TRIANGLES {
        return None;
    }
    let neg_dir = scale3(ray_dir, -1.0);
    let mut pos_hits = 0_usize;
    let mut neg_hits = 0_usize;
    let mut min_surf_dist = f64::INFINITY;

    for &tri in triangles {
        if ray_tri_hit(point, ray_dir, tri) {
            pos_hits += 1;
        }
        if ray_tri_hit(point, neg_dir, tri) {
            neg_hits += 1;
        }
        let (closest, _) = closest_on_triangle_raw(point, tri[0], tri[1], tri[2]);
        min_surf_dist = min_surf_dist.min(norm3(sub3(point, closest)));
    }
    if pos_hits % 2 == 1 && neg_hits % 2 == 1 {
        Some(min_surf_dist)
    } else {
        None
    }
}

/// Moeller-Trumbore ray-triangle hit test for forward hits only.
fn ray_tri_hit(origin: [f64; 3], dir: [f64; 3], tri: [[f64; 3]; 3]) -> bool {
    ray_tri_t(origin, dir, tri).is_some()
}

/// Ray parameter of the forward hit of `origin + t * dir` with `tri`, if any.
fn ray_tri_t(origin: [f64; 3], dir: [f64; 3], tri: [[f64; 3]; 3]) -> Option<f64> {
    let e1 = sub3(tri[1], tri[0]);
    let e2 = sub3(tri[2], tri[0]);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det.abs() <= RAY_PARALLEL_TOL {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(origin, tri[0]);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    (t > RAY_HIT_MIN_T).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];

    fn shifted(tri: [[f64; 3]; 3], d: [f64; 3]) -> [[f64; 3]; 3] {
        tri.map(|p| add3(p, d))
    }

    #[test]
    fn tri_tri_separated() {
        assert!(triangle_triangle_intersection(&BASE, &shifted(BASE, [0.0, 0.0, 5.0])).is_none());
    }

    #[test]
    fn tri_tri_crossing() {
        let vertical = [[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 0.0]];
        let hit = triangle_triangle_intersection(&BASE, &vertical);
        assert!(hit.is_some());
        let Some(hit) = hit else { return };
        assert!(hit.depth > 0.0);
        assert!((hit.normal[2].abs() - 1.0).abs() < 1e-12);
        assert!((hit.point[1] - 1.0).abs() < 1e-9 && hit.point[2].abs() < 1e-9);
    }

    #[test]
    fn tri_tri_coplanar_overlapping() {
        let other = shifted(BASE, [1.0, 1.0, 0.0]);
        let hit = triangle_triangle_intersection(&BASE, &other);
        assert!(hit.is_some_and(|h| h.depth > 0.0));
    }

    #[test]
    fn tri_tri_coplanar_disjoint() {
        let other = shifted(BASE, [10.0, 10.0, 0.0]);
        assert!(triangle_triangle_intersection(&BASE, &other).is_none());
    }

    /// Unit cube `[0, 1]^3` as 12 triangles.
    fn cube() -> Vec<[[f64; 3]; 3]> {
        let v = |i: usize| -> [f64; 3] {
            [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]
        };
        let quads = [
            [0, 2, 6, 4],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 1, 3, 2],
            [4, 5, 7, 6],
        ];
        let mut tris = Vec::new();
        for q in quads {
            tris.push([v(q[0]), v(q[1]), v(q[2])]);
            tris.push([v(q[0]), v(q[2]), v(q[3])]);
        }
        tris
    }

    #[test]
    fn point_in_cube_inside_outside_near_face() {
        let cube = cube();
        let inside = [0.3, 0.35, 0.6];
        let outside = [2.0, 0.35, 0.6];
        let near_face = [0.999, 0.35, 0.6];
        assert!(point_inside_closed_mesh(inside, &cube, DEFAULT_RAY_DIR));
        assert!(!point_inside_closed_mesh(outside, &cube, DEFAULT_RAY_DIR));
        assert!(point_inside_closed_mesh(near_face, &cube, DEFAULT_RAY_DIR));
        let depth = closed_mesh_containment_depth(inside, &cube, DEFAULT_RAY_DIR);
        assert!(depth.is_some_and(|d| (d - 0.3).abs() < 1e-12));
        assert!(closed_mesh_containment_depth(outside, &cube, DEFAULT_RAY_DIR).is_none());
        let near = closed_mesh_containment_depth(near_face, &cube, DEFAULT_RAY_DIR);
        assert!(near.is_some_and(|d| (d - 0.001).abs() < 1e-9));
    }

    #[test]
    fn point_in_cube_other_ray_direction() {
        let cube = cube();
        let dir = [0.0, 0.0, 1.0];
        assert!(point_inside_closed_mesh([0.3, 0.35, 0.6], &cube, dir));
        assert!(!point_inside_closed_mesh([0.3, 0.35, 2.0], &cube, dir));
    }

    #[test]
    fn open_mesh_is_never_inside() {
        let cube = cube();
        let few = &cube[..3];
        assert!(!point_inside_closed_mesh(
            [0.3, 0.35, 0.6],
            few,
            DEFAULT_RAY_DIR
        ));
    }
}
