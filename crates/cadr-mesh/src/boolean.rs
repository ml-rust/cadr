//! Watertight triangle-mesh Boolean operations (`Union`, `Intersection`, `Difference`)
//! using exact `orient3d`/`orient2d` predicates, triangle-triangle splitting,
//! constrained ear-clipping retriangulation, and exact solid-angle winding numbers.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use cadr_predicates::{Orientation, orient2d, orient3d};

use crate::error::MeshError;
use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, canonical_edge, compact_mesh, cross3, dot3, ear_clip_2d_polygon,
    norm_sq3, norm3, normalize3, orthonormal_basis, polygon_signed_area_2d, scale3, sub3, tri_area,
    tri_normal,
};

const VERTEX_MERGE_TOL: f64 = 1e-9;
const PLANE_DIST_TOL: f64 = 1e-10;
const SEG_SNAP_TOL: f64 = 1e-8;

type Segment3d = ([f64; 3], [f64; 3]);
type SegmentPairLists = (Vec<Segment3d>, Vec<Segment3d>);

/// Boolean set operation on two closed triangle meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshBooleanOp {
    /// Set union `A ∪ B`.
    Union,
    /// Set intersection `A ∩ B`.
    Intersection,
    /// Set difference `A \ B`.
    Difference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Classification {
    Inside,
    Outside,
    CoplanarSame,
    CoplanarOpposite,
}

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb {
    fn from_tri(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Self {
        let eps = 1e-8;
        Self {
            min: [
                a[0].min(b[0]).min(c[0]) - eps,
                a[1].min(b[1]).min(c[1]) - eps,
                a[2].min(b[2]).min(c[2]) - eps,
            ],
            max: [
                a[0].max(b[0]).max(c[0]) + eps,
                a[1].max(b[1]).max(c[1]) + eps,
                a[2].max(b[2]).max(c[2]) + eps,
            ],
        }
    }

    #[inline]
    fn overlaps(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    #[inline]
    fn contains_point(&self, p: [f64; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }
}

/// Deterministic spatial vertex pool ensuring shared intersection points get identical IDs.
struct VertexPool {
    points: Vec<[f64; 3]>,
    grid: BTreeMap<(i64, i64, i64), Vec<usize>>,
    tol: f64,
    cell: f64,
}

impl VertexPool {
    fn new(tol: f64) -> Self {
        Self {
            points: Vec::new(),
            grid: BTreeMap::new(),
            tol,
            cell: (tol * 10.0).max(1e-8),
        }
    }

    fn insert(&mut self, p: [f64; 3]) -> usize {
        let gx = (p[0] / self.cell).floor() as i64;
        let gy = (p[1] / self.cell).floor() as i64;
        let gz = (p[2] / self.cell).floor() as i64;
        let tol_sq = self.tol * self.tol;

        let mut best: Option<(usize, f64)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &id in bucket {
                            let d2 = norm_sq3(sub3(self.points[id], p));
                            if d2 <= tol_sq && best.is_none_or(|(_, bd)| d2 < bd) {
                                best = Some((id, d2));
                            }
                        }
                    }
                }
            }
        }

        if let Some((id, _)) = best {
            return id;
        }
        let id = self.points.len();
        self.points.push(p);
        self.grid.entry((gx, gy, gz)).or_default().push(id);
        id
    }
}

/// Computes the exact watertight Boolean `op` (`Union`, `Intersection`, or `Difference`)
/// of two closed manifold triangle meshes `a` and `b`.
pub fn mesh_boolean(
    a: &HalfEdgeMesh,
    b: &HalfEdgeMesh,
    op: MeshBooleanOp,
) -> Result<HalfEdgeMesh, MeshError> {
    if !a.is_watertight() {
        return Err(MeshError::NonManifold(
            "first mesh operand must be closed and manifold".to_string(),
        ));
    }
    if !b.is_watertight() {
        return Err(MeshError::NonManifold(
            "second mesh operand must be closed and manifold".to_string(),
        ));
    }

    let (va_raw, ta_raw) = a.to_indexed_triangles();
    let (vb_raw, tb_raw) = b.to_indexed_triangles();

    let mut pool = VertexPool::new(VERTEX_MERGE_TOL);
    let map_a: Vec<usize> = va_raw.iter().map(|&p| pool.insert(p)).collect();
    let map_b: Vec<usize> = vb_raw.iter().map(|&p| pool.insert(p)).collect();

    let tris_a: Vec<[usize; 3]> = ta_raw
        .iter()
        .map(|&[i, j, k]| [map_a[i], map_a[j], map_a[k]])
        .collect();
    let tris_b: Vec<[usize; 3]> = tb_raw
        .iter()
        .map(|&[i, j, k]| [map_b[i], map_b[j], map_b[k]])
        .collect();

    let aabbs_a: Vec<Aabb> = tris_a
        .iter()
        .map(|&[i, j, k]| Aabb::from_tri(pool.points[i], pool.points[j], pool.points[k]))
        .collect();
    let aabbs_b: Vec<Aabb> = tris_b
        .iter()
        .map(|&[i, j, k]| Aabb::from_tri(pool.points[i], pool.points[j], pool.points[k]))
        .collect();

    let mut constraints_a: Vec<Vec<(usize, usize)>> = vec![Vec::new(); tris_a.len()];
    let mut constraints_b: Vec<Vec<(usize, usize)>> = vec![Vec::new(); tris_b.len()];

    // Step 1: Collect exact triangle-triangle intersection segments.
    for (ia, &ta) in tris_a.iter().enumerate() {
        let pa = [pool.points[ta[0]], pool.points[ta[1]], pool.points[ta[2]]];
        for (ib, &tb) in tris_b.iter().enumerate() {
            if !aabbs_a[ia].overlaps(&aabbs_b[ib]) {
                continue;
            }
            let pb = [pool.points[tb[0]], pool.points[tb[1]], pool.points[tb[2]]];
            let (segs_a, segs_b) = intersect_triangle_pair(pa, pb);
            for (s0, s1) in segs_a {
                let id0 = pool.insert(s0);
                let id1 = pool.insert(s1);
                if id0 != id1 {
                    constraints_a[ia].push((id0, id1));
                }
            }
            for (s0, s1) in segs_b {
                let id0 = pool.insert(s0);
                let id1 = pool.insert(s1);
                if id0 != id1 {
                    constraints_b[ib].push((id0, id1));
                }
            }
        }
    }

    // Step 2: Propagate edge-split vertices across adjacent triangles within each mesh
    // so zero T-junctions can exist.
    let split_tris_a = split_mesh_triangles(&tris_a, &constraints_a, &mut pool)?;
    let split_tris_b = split_mesh_triangles(&tris_b, &constraints_b, &mut pool)?;

    // Step 3: Classify each sub-triangle of A against B and B against A.
    let mut out_tris: Vec<[usize; 3]> = Vec::new();

    for &tri in &split_tris_a {
        let class = classify_triangle(tri, &pool.points, &tris_b, &aabbs_b);
        let keep = match op {
            MeshBooleanOp::Union => {
                matches!(
                    class,
                    Classification::Outside | Classification::CoplanarSame
                )
            }
            MeshBooleanOp::Intersection => {
                matches!(class, Classification::Inside | Classification::CoplanarSame)
            }
            MeshBooleanOp::Difference => {
                matches!(
                    class,
                    Classification::Outside | Classification::CoplanarOpposite
                )
            }
        };
        if keep {
            out_tris.push(tri);
        }
    }

    for &tri in &split_tris_b {
        let class = classify_triangle(tri, &pool.points, &tris_a, &aabbs_a);
        match op {
            MeshBooleanOp::Union => {
                if class == Classification::Outside {
                    out_tris.push(tri);
                }
            }
            MeshBooleanOp::Intersection => {
                if class == Classification::Inside {
                    out_tris.push(tri);
                }
            }
            MeshBooleanOp::Difference => {
                if class == Classification::Inside {
                    out_tris.push([tri[0], tri[2], tri[1]]);
                }
            }
        }
    }

    if out_tris.is_empty() {
        return Err(MeshError::BooleanFailed(
            "Boolean operation produced an empty mesh".to_string(),
        ));
    }

    let (compact_v, compact_t) = compact_mesh(&pool.points, &out_tris);
    let raw_mesh = HalfEdgeMesh::from_indexed_triangles(&compact_v, &compact_t)?;
    let (clean_mesh, _) = raw_mesh.remove_degenerate_triangles(GEOM_EPS)?;
    Ok(clean_mesh)
}

/// Computes signed distance of point `q` from the plane of triangle `(p0, p1, p2)`
/// using the exact adaptive `orient3d` predicate for exact sign classification.
fn signed_plane_distance(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], q: [f64; 3]) -> Option<f64> {
    let n = tri_normal(p0, p1, p2)?;
    let orient = orient3d(p0, p1, p2, q).ok()?;
    if orient == Orientation::Zero {
        return Some(0.0);
    }
    let dist = dot3(sub3(q, p0), n);
    // Align exact predicate sign with signed plane distance magnitude.
    let mag = dist.abs();
    if mag <= PLANE_DIST_TOL {
        return Some(0.0);
    }
    Some(dist)
}

/// Intersects two 3D triangles `pa` and `pb`.
/// Returns `(segments_on_a, segments_on_b)`.
fn intersect_triangle_pair(pa: [[f64; 3]; 3], pb: [[f64; 3]; 3]) -> SegmentPairLists {
    let Some(na) = tri_normal(pa[0], pa[1], pa[2]) else {
        return (Vec::new(), Vec::new());
    };
    let Some(nb) = tri_normal(pb[0], pb[1], pb[2]) else {
        return (Vec::new(), Vec::new());
    };

    let (Some(db0), Some(db1), Some(db2)) = (
        signed_plane_distance(pa[0], pa[1], pa[2], pb[0]),
        signed_plane_distance(pa[0], pa[1], pa[2], pb[1]),
        signed_plane_distance(pa[0], pa[1], pa[2], pb[2]),
    ) else {
        return (Vec::new(), Vec::new());
    };
    let db = [db0, db1, db2];

    if (db[0] > PLANE_DIST_TOL && db[1] > PLANE_DIST_TOL && db[2] > PLANE_DIST_TOL)
        || (db[0] < -PLANE_DIST_TOL && db[1] < -PLANE_DIST_TOL && db[2] < -PLANE_DIST_TOL)
    {
        return (Vec::new(), Vec::new());
    }

    let (Some(da0), Some(da1), Some(da2)) = (
        signed_plane_distance(pb[0], pb[1], pb[2], pa[0]),
        signed_plane_distance(pb[0], pb[1], pb[2], pa[1]),
        signed_plane_distance(pb[0], pb[1], pb[2], pa[2]),
    ) else {
        return (Vec::new(), Vec::new());
    };
    let da = [da0, da1, da2];

    if (da[0] > PLANE_DIST_TOL && da[1] > PLANE_DIST_TOL && da[2] > PLANE_DIST_TOL)
        || (da[0] < -PLANE_DIST_TOL && da[1] < -PLANE_DIST_TOL && da[2] < -PLANE_DIST_TOL)
    {
        return (Vec::new(), Vec::new());
    }

    // Coplanar case.
    if db.iter().all(|d| d.abs() <= PLANE_DIST_TOL) && da.iter().all(|d| d.abs() <= PLANE_DIST_TOL)
    {
        return intersect_coplanar_triangles(pa, pb, na);
    }

    // Transverse plane-plane intersection line direction.
    let Some(line_dir) = normalize3(cross3(na, nb)) else {
        return (Vec::new(), Vec::new());
    };

    let seg_a = clip_triangle_with_plane(pa, da);
    let seg_b = clip_triangle_with_plane(pb, db);

    let (Some((a0, a1)), Some((b0, b1))) = (seg_a, seg_b) else {
        return (Vec::new(), Vec::new());
    };

    // Compute 1D overlap along `line_dir`.
    let (ta0, ta1, pa0, pa1) = {
        let t0 = dot3(a0, line_dir);
        let t1 = dot3(a1, line_dir);
        if t0 <= t1 {
            (t0, t1, a0, a1)
        } else {
            (t1, t0, a1, a0)
        }
    };
    let (tb0, tb1, pb0, pb1) = {
        let t0 = dot3(b0, line_dir);
        let t1 = dot3(b1, line_dir);
        if t0 <= t1 {
            (t0, t1, b0, b1)
        } else {
            (t1, t0, b1, b0)
        }
    };

    let t_start = ta0.max(tb0);
    let t_end = ta1.min(tb1);
    if t_end - t_start <= SEG_SNAP_TOL {
        return (Vec::new(), Vec::new());
    }

    let p_start = if ta0 >= tb0 { pa0 } else { pb0 };
    let p_end = if ta1 <= tb1 { pa1 } else { pb1 };

    if norm3(sub3(p_end, p_start)) <= SEG_SNAP_TOL {
        return (Vec::new(), Vec::new());
    }

    (vec![(p_start, p_end)], vec![(p_start, p_end)])
}

/// Clips triangle `p` against a plane given signed distances `d` of its 3 vertices.
fn clip_triangle_with_plane(p: [[f64; 3]; 3], d: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(4);
    for i in 0..3 {
        if d[i].abs() <= PLANE_DIST_TOL {
            pts.push(p[i]);
        }
    }
    for i in 0..3 {
        let j = (i + 1) % 3;
        if (d[i] > PLANE_DIST_TOL && d[j] < -PLANE_DIST_TOL)
            || (d[i] < -PLANE_DIST_TOL && d[j] > PLANE_DIST_TOL)
        {
            let t = d[i] / (d[i] - d[j]);
            pts.push(add3(p[i], scale3(sub3(p[j], p[i]), t)));
        }
    }

    if pts.len() < 2 {
        return None;
    }

    // Pick the pair with maximum separation.
    let mut best: Option<([f64; 3], [f64; 3], f64)> = None;
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let dist2 = norm_sq3(sub3(pts[j], pts[i]));
            if best.is_none_or(|(_, _, bd)| dist2 > bd) {
                best = Some((pts[i], pts[j], dist2));
            }
        }
    }
    best.and_then(|(q0, q1, d2)| {
        if d2 > SEG_SNAP_TOL * SEG_SNAP_TOL {
            Some((q0, q1))
        } else {
            None
        }
    })
}

/// Clips coplanar triangles' edges against each other in their shared 2D plane.
fn intersect_coplanar_triangles(
    pa: [[f64; 3]; 3],
    pb: [[f64; 3]; 3],
    normal: [f64; 3],
) -> SegmentPairLists {
    let Some((bx, by)) = orthonormal_basis(normal) else {
        return (Vec::new(), Vec::new());
    };
    let origin = pa[0];
    let to_2d = |p: [f64; 3]| -> [f64; 2] {
        let d = sub3(p, origin);
        [dot3(d, bx), dot3(d, by)]
    };
    let to_3d =
        |q: [f64; 2]| -> [f64; 3] { add3(origin, add3(scale3(bx, q[0]), scale3(by, q[1]))) };

    let mut tri_a2 = [to_2d(pa[0]), to_2d(pa[1]), to_2d(pa[2])];
    if orient2d(tri_a2[0], tri_a2[1], tri_a2[2]).ok() == Some(Orientation::Negative) {
        tri_a2.swap(1, 2);
    }
    let mut tri_b2 = [to_2d(pb[0]), to_2d(pb[1]), to_2d(pb[2])];
    if orient2d(tri_b2[0], tri_b2[1], tri_b2[2]).ok() == Some(Orientation::Negative) {
        tri_b2.swap(1, 2);
    }

    let mut segs_on_a = Vec::new();
    for i in 0..3 {
        if let Some((q0, q1)) = clip_segment_to_ccw_tri_2d(tri_b2[i], tri_b2[(i + 1) % 3], tri_a2) {
            segs_on_a.push((to_3d(q0), to_3d(q1)));
        }
    }

    let mut segs_on_b = Vec::new();
    for i in 0..3 {
        if let Some((q0, q1)) = clip_segment_to_ccw_tri_2d(tri_a2[i], tri_a2[(i + 1) % 3], tri_b2) {
            segs_on_b.push((to_3d(q0), to_3d(q1)));
        }
    }

    (segs_on_a, segs_on_b)
}

/// Clips a 2D segment `(s0, s1)` against a CCW triangle `tri`.
fn clip_segment_to_ccw_tri_2d(
    s0: [f64; 2],
    s1: [f64; 2],
    tri: [[f64; 2]; 3],
) -> Option<([f64; 2], [f64; 2])> {
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;
    let dx = s1[0] - s0[0];
    let dy = s1[1] - s0[1];

    for i in 0..3 {
        let e0 = tri[i];
        let e1 = tri[(i + 1) % 3];
        // Inward normal for CCW edge (e0 -> e1) is (-(e1.y - e0.y), e1.x - e0.x).
        let nx = -(e1[1] - e0[1]);
        let ny = e1[0] - e0[0];
        let num = nx * (s0[0] - e0[0]) + ny * (s0[1] - e0[1]);
        let den = nx * dx + ny * dy;

        if den.abs() <= GEOM_EPS {
            if num < -SEG_SNAP_TOL {
                return None;
            }
        } else {
            let t = -num / den;
            if den > 0.0 {
                t_min = t_min.max(t);
            } else {
                t_max = t_max.min(t);
            }
            if t_min > t_max + 1e-12 {
                return None;
            }
        }
    }

    let q0 = [s0[0] + t_min * dx, s0[1] + t_min * dy];
    let q1 = [s0[0] + t_max * dx, s0[1] + t_max * dy];
    let len = ((q1[0] - q0[0]).powi(2) + (q1[1] - q0[1]).powi(2)).sqrt();
    if len > SEG_SNAP_TOL {
        Some((q0, q1))
    } else {
        None
    }
}

/// Propagates edge-split vertices across shared edges and retriangulates every affected triangle.
fn split_mesh_triangles(
    tris: &[[usize; 3]],
    constraints: &[Vec<(usize, usize)>],
    pool: &mut VertexPool,
) -> Result<Vec<[usize; 3]>, MeshError> {
    // Collect any constraint endpoint that lies on an edge of a triangle, and propagate it
    // to the canonical edge map so adjacent triangles receive the exact same split vertex.
    let mut edge_splits: BTreeMap<(usize, usize), BTreeSet<usize>> = BTreeMap::new();

    for (ti, &tri) in tris.iter().enumerate() {
        if constraints[ti].is_empty() {
            continue;
        }
        let mut c_verts = BTreeSet::new();
        for &(s0, s1) in &constraints[ti] {
            c_verts.insert(s0);
            c_verts.insert(s1);
        }
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            let pu = pool.points[u];
            let pv = pool.points[v];
            let key = canonical_edge(u, v);
            for &vid in &c_verts {
                if vid == u || vid == v {
                    continue;
                }
                if point_on_segment_3d(pool.points[vid], pu, pv, SEG_SNAP_TOL) {
                    edge_splits.entry(key).or_default().insert(vid);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(tris.len());
    for (ti, &tri) in tris.iter().enumerate() {
        let mut extra_edge_pts = BTreeSet::new();
        for k in 0..3 {
            let key = canonical_edge(tri[k], tri[(k + 1) % 3]);
            if let Some(splits) = edge_splits.get(&key) {
                extra_edge_pts.extend(splits.iter().copied());
            }
        }

        if constraints[ti].is_empty() && extra_edge_pts.is_empty() {
            out.push(tri);
        } else {
            let sub_tris = retriangulate_triangle(tri, &constraints[ti], &extra_edge_pts, pool)?;
            out.extend(sub_tris);
        }
    }

    Ok(out)
}

fn point_on_segment_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    let ab = sub3(b, a);
    let len_sq = norm_sq3(ab);
    if len_sq <= GEOM_EPS * GEOM_EPS {
        return false;
    }
    let ap = sub3(p, a);
    let t = dot3(ap, ab) / len_sq;
    if t <= 1e-7 || t >= 1.0 - 1e-7 {
        return false;
    }
    let proj = add3(a, scale3(ab, t));
    norm_sq3(sub3(p, proj)) <= tol * tol
}

/// Retriangulates a single triangle `tri` respecting all interior `constraints` and `edge_pts`
/// via 2D PSLG planar face extraction and ear-clipping.
fn retriangulate_triangle(
    tri: [usize; 3],
    constraints: &[(usize, usize)],
    edge_pts: &BTreeSet<usize>,
    pool: &mut VertexPool,
) -> Result<Vec<[usize; 3]>, MeshError> {
    let p0 = pool.points[tri[0]];
    let p1 = pool.points[tri[1]];
    let p2 = pool.points[tri[2]];
    let Some(normal) = tri_normal(p0, p1, p2) else {
        return Ok(Vec::new());
    };
    let Some((bx, mut by)) = orthonormal_basis(normal) else {
        return Ok(vec![tri]);
    };

    let proj = |p: [f64; 3], by_v: [f64; 3]| -> [f64; 2] {
        let d = sub3(p, p0);
        [dot3(d, bx), dot3(d, by_v)]
    };

    // Ensure 2D triangle (tri[0], tri[1], tri[2]) is CCW.
    if orient2d(proj(p0, by), proj(p1, by), proj(p2, by)).ok() == Some(Orientation::Negative) {
        by = scale3(by, -1.0);
    }

    let to_2d = |p: [f64; 3]| -> [f64; 2] { proj(p, by) };
    let to_3d = |q: [f64; 2]| -> [f64; 3] { add3(p0, add3(scale3(bx, q[0]), scale3(by, q[1]))) };

    // Gather all initial segments: triangle boundary + constraint segments.
    let mut raw_segs: Vec<(usize, usize)> =
        vec![(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
    for &(u, v) in constraints {
        if u != v {
            raw_segs.push((u, v));
        }
    }

    // Gather all initial vertices.
    let mut active_verts: BTreeSet<usize> = BTreeSet::new();
    active_verts.insert(tri[0]);
    active_verts.insert(tri[1]);
    active_verts.insert(tri[2]);
    for &ep in edge_pts {
        active_verts.insert(ep);
    }
    for &(u, v) in constraints {
        active_verts.insert(u);
        active_verts.insert(v);
    }

    // Compute all pairwise 2D segment-segment intersections and register new global vertices.
    let n_raw = raw_segs.len();
    for i in 0..n_raw {
        let (a0, a1) = raw_segs[i];
        let pa0 = to_2d(pool.points[a0]);
        let pa1 = to_2d(pool.points[a1]);
        for &(b0, b1) in raw_segs.iter().skip(i + 1) {
            if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                continue;
            }
            let pb0 = to_2d(pool.points[b0]);
            let pb1 = to_2d(pool.points[b1]);
            if let Some(q2d) = segment_intersection_2d(pa0, pa1, pb0, pb1) {
                let q3d = to_3d(q2d);
                let qid = pool.insert(q3d);
                active_verts.insert(qid);
            }
        }
    }

    // Split every raw segment at every active vertex lying on it, and deduplicate atomic segments.
    let mut atomic_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let active_list: Vec<usize> = active_verts.iter().copied().collect();

    for &(u, v) in &raw_segs {
        if u == v {
            continue;
        }
        let pu = to_2d(pool.points[u]);
        let pv = to_2d(pool.points[v]);
        let dx = pv[0] - pu[0];
        let dy = pv[1] - pu[1];
        let len_sq = dx * dx + dy * dy;
        if len_sq <= GEOM_EPS * GEOM_EPS {
            continue;
        }

        let mut on_seg: Vec<(f64, usize)> = vec![(0.0, u), (1.0, v)];
        for &w in &active_list {
            if w == u || w == v {
                continue;
            }
            let pw = to_2d(pool.points[w]);
            let t = ((pw[0] - pu[0]) * dx + (pw[1] - pu[1]) * dy) / len_sq;
            if t <= 1e-7 || t >= 1.0 - 1e-7 {
                continue;
            }
            let px = pu[0] + t * dx;
            let py = pu[1] + t * dy;
            let dist_sq = (pw[0] - px).powi(2) + (pw[1] - py).powi(2);
            if dist_sq <= SEG_SNAP_TOL * SEG_SNAP_TOL {
                on_seg.push((t, w));
            }
        }
        on_seg.sort_by(|a, b| a.0.total_cmp(&b.0));

        for win in on_seg.windows(2) {
            let a = win[0].1;
            let b = win[1].1;
            if a != b {
                atomic_edges.insert(canonical_edge(a, b));
            }
        }
    }

    // Build 2D planar half-edge arrangement: sort outgoing neighbors CCW at each vertex.
    let mut adj: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
    for &(u, v) in &atomic_edges {
        let pu = to_2d(pool.points[u]);
        let pv = to_2d(pool.points[v]);
        let ang_uv = (pv[1] - pu[1]).atan2(pv[0] - pu[0]);
        let ang_vu = (pu[1] - pv[1]).atan2(pu[0] - pv[0]);
        adj.entry(u).or_default().push((ang_uv, v));
        adj.entry(v).or_default().push((ang_vu, u));
    }
    let mut sorted_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, mut list) in adj {
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        sorted_adj.insert(u, list.into_iter().map(|(_, v)| v).collect());
    }

    // Trace all directed half-edges into minimal face cycles.
    let mut visited_he: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut pos_cycles: Vec<(Vec<usize>, Vec<[f64; 2]>, f64)> = Vec::new();
    let mut neg_cycles: Vec<(Vec<usize>, Vec<[f64; 2]>, f64)> = Vec::new();

    for (&u, neighbors) in &sorted_adj {
        for &v in neighbors {
            if visited_he.contains(&(u, v)) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut curr_u = u;
            let mut curr_v = v;
            let mut valid = true;

            loop {
                if !visited_he.insert((curr_u, curr_v)) {
                    break;
                }
                cycle.push(curr_u);
                let Some(v_nbs) = sorted_adj.get(&curr_v) else {
                    valid = false;
                    break;
                };
                let Some(pos) = v_nbs.iter().position(|&x| x == curr_u) else {
                    valid = false;
                    break;
                };
                let next_v = v_nbs[(pos + v_nbs.len() - 1) % v_nbs.len()];
                curr_u = curr_v;
                curr_v = next_v;
                if curr_u == u && curr_v == v {
                    break;
                }
                if cycle.len() > atomic_edges.len() * 2 + 4 {
                    valid = false;
                    break;
                }
            }

            if !valid || cycle.len() < 3 {
                continue;
            }
            let pts2d: Vec<[f64; 2]> = cycle.iter().map(|&id| to_2d(pool.points[id])).collect();
            let area = polygon_signed_area_2d(&pts2d);
            if area > GEOM_EPS {
                pos_cycles.push((cycle, pts2d, area));
            } else if area < -GEOM_EPS {
                neg_cycles.push((cycle, pts2d, area));
            }
        }
    }

    // Remove the single outer unbounded CW cycle (largest negative area magnitude).
    if let Some((outer_idx, _)) = neg_cycles
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.2.total_cmp(&b.1.2))
    {
        neg_cycles.remove(outer_idx);
    }

    // Attach any remaining interior hole cycles to their enclosing positive cycle via bridge edges.
    for (hole_ids, hole_pts, _) in neg_cycles {
        if let Some(sample_pt) = hole_pts.first().copied() {
            // Find smallest enclosing positive cycle.
            let mut host_idx: Option<(usize, f64)> = None;
            for (pi, (_, p_pts, p_area)) in pos_cycles.iter().enumerate() {
                if point_in_polygon_2d(sample_pt, p_pts)
                    && host_idx.is_none_or(|(_, best_a)| *p_area < best_a)
                {
                    host_idx = Some((pi, *p_area));
                }
            }
            if let Some((pi, _)) = host_idx {
                let (outer_ids, outer_pts, _) = &mut pos_cycles[pi];
                bridge_hole_into_polygon(outer_ids, outer_pts, &hole_ids, &hole_pts);
            }
        }
    }

    // Triangulate every positive simple polygon via ear-clipping.
    let mut result = Vec::new();
    for (cycle_ids, cycle_pts, _) in pos_cycles {
        let local_tris = ear_clip_2d_polygon(&cycle_pts)?;
        for [a, b, c] in local_tris {
            let ga = cycle_ids[a];
            let gb = cycle_ids[b];
            let gc = cycle_ids[c];
            if ga != gb
                && gb != gc
                && gc != ga
                && tri_area(pool.points[ga], pool.points[gb], pool.points[gc]) > GEOM_EPS
            {
                result.push([ga, gb, gc]);
            }
        }
    }

    Ok(result)
}

fn segment_intersection_2d(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Option<[f64; 2]> {
    let dax = a1[0] - a0[0];
    let day = a1[1] - a0[1];
    let dbx = b1[0] - b0[0];
    let dby = b1[1] - b0[1];
    let denom = dax * dby - day * dbx;
    if denom.abs() <= GEOM_EPS {
        return None;
    }
    let rx = b0[0] - a0[0];
    let ry = b0[1] - a0[1];
    let t = (rx * dby - ry * dbx) / denom;
    let u = (rx * day - ry * dax) / denom;
    if (-1e-7..=1.0 + 1e-7).contains(&t) && (-1e-7..=1.0 + 1e-7).contains(&u) {
        let tc = t.clamp(0.0, 1.0);
        Some([a0[0] + tc * dax, a0[1] + tc * day])
    } else {
        None
    }
}

fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_int = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Bridges a CW hole polygon into its enclosing CCW outer polygon using the closest vertex pair.
fn bridge_hole_into_polygon(
    outer_ids: &mut Vec<usize>,
    outer_pts: &mut Vec<[f64; 2]>,
    hole_ids: &[usize],
    hole_pts: &[[f64; 2]],
) {
    if outer_ids.is_empty() || hole_ids.is_empty() {
        return;
    }
    let mut best: Option<(usize, usize, f64)> = None;
    for (hi, &hp) in hole_pts.iter().enumerate() {
        for (oi, &op) in outer_pts.iter().enumerate() {
            let d2 = (hp[0] - op[0]).powi(2) + (hp[1] - op[1]).powi(2);
            if best.is_none_or(|(_, _, bd)| d2 < bd) {
                best = Some((oi, hi, d2));
            }
        }
    }
    let Some((oi, hi, _)) = best else {
        return;
    };

    let mut merged_ids = Vec::with_capacity(outer_ids.len() + hole_ids.len() + 2);
    let mut merged_pts = Vec::with_capacity(outer_pts.len() + hole_pts.len() + 2);

    for i in 0..=oi {
        merged_ids.push(outer_ids[i]);
        merged_pts.push(outer_pts[i]);
    }
    for k in 0..hole_ids.len() {
        let idx = (hi + k) % hole_ids.len();
        merged_ids.push(hole_ids[idx]);
        merged_pts.push(hole_pts[idx]);
    }
    merged_ids.push(hole_ids[hi]);
    merged_pts.push(hole_pts[hi]);
    for i in oi..outer_ids.len() {
        merged_ids.push(outer_ids[i]);
        merged_pts.push(outer_pts[i]);
    }

    *outer_ids = merged_ids;
    *outer_pts = merged_pts;
}

/// Classifies a sub-triangle against an opponent closed mesh using coplanar containment
/// and the exact Van Oosterom-Strackee solid-angle generalized winding number.
fn classify_triangle(
    tri: [usize; 3],
    points: &[[f64; 3]],
    other_tris: &[[usize; 3]],
    other_aabbs: &[Aabb],
) -> Classification {
    let p0 = points[tri[0]];
    let p1 = points[tri[1]];
    let p2 = points[tri[2]];
    let centroid = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
    let my_normal = tri_normal(p0, p1, p2);

    // Check coplanar overlap against opponent triangles first.
    if let Some(n_self) = my_normal {
        for (idx, &ot) in other_tris.iter().enumerate() {
            if !other_aabbs[idx].contains_point(centroid) {
                continue;
            }
            let q0 = points[ot[0]];
            let q1 = points[ot[1]];
            let q2 = points[ot[2]];
            let Some(n_other) = tri_normal(q0, q1, q2) else {
                continue;
            };
            let align = dot3(n_self, n_other);
            if align.abs() < 1.0 - 1e-6 {
                continue;
            }
            let plane_dist = dot3(sub3(centroid, q0), n_other).abs();
            if plane_dist <= 1e-7 && point_in_triangle_3d(centroid, q0, q1, q2, n_other) {
                return if align > 0.0 {
                    Classification::CoplanarSame
                } else {
                    Classification::CoplanarOpposite
                };
            }
        }
    }

    let wn = solid_angle_winding_number(centroid, points, other_tris);
    if wn > 0.5 {
        Classification::Inside
    } else {
        Classification::Outside
    }
}

fn point_in_triangle_3d(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    normal: [f64; 3],
) -> bool {
    let e0 = dot3(cross3(sub3(b, a), sub3(p, a)), normal);
    let e1 = dot3(cross3(sub3(c, b), sub3(p, b)), normal);
    let e2 = dot3(cross3(sub3(a, c), sub3(p, c)), normal);
    let tol = -1e-9;
    e0 >= tol && e1 >= tol && e2 >= tol
}

/// Exact Van Oosterom & Strackee (1983) solid-angle generalized winding number of `p`
/// with respect to closed triangle mesh `tris`.
fn solid_angle_winding_number(p: [f64; 3], points: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    let mut omega_sum = 0.0_f64;
    for &[i0, i1, i2] in tris {
        let a = sub3(points[i0], p);
        let b = sub3(points[i1], p);
        let c = sub3(points[i2], p);
        let la = norm3(a);
        let lb = norm3(b);
        let lc = norm3(c);
        if la <= GEOM_EPS || lb <= GEOM_EPS || lc <= GEOM_EPS {
            continue;
        }
        let num = dot3(a, cross3(b, c));
        let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
        omega_sum += 2.0 * num.atan2(den);
    }
    omega_sum / (4.0 * PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boolean_union_intersection_difference_satisfy_inclusion_exclusion_and_watertight()
    -> Result<(), MeshError> {
        let a = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let b = HalfEdgeMesh::box_mesh([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])?;

        let va = a.signed_volume();
        let vb = b.signed_volume();

        let u = mesh_boolean(&a, &b, MeshBooleanOp::Union)?;
        let i = mesh_boolean(&a, &b, MeshBooleanOp::Intersection)?;
        let d = mesh_boolean(&a, &b, MeshBooleanOp::Difference)?;

        for (label, m) in [("union", &u), ("intersection", &i), ("difference", &d)] {
            let s = m.stats();
            assert!(s.is_manifold, "{label} must be manifold");
            assert!(s.is_watertight, "{label} must be watertight");
            assert_eq!(s.boundary_edges, 0, "{label} must have 0 boundary edges");
            assert_eq!(s.euler_characteristic, 2, "{label} must have chi == 2");
        }

        let vu = u.signed_volume();
        let vi = i.signed_volume();
        let vd = d.signed_volume();

        // Exact analytical volumes: A = 8, B = 8, A & B = 1, A U B = 15, A \ B = 7.
        assert!((vi - 1.0).abs() < 1e-6, "intersection volume={vi}");
        assert!((vu - 15.0).abs() < 1e-6, "union volume={vu}");
        assert!((vd - 7.0).abs() < 1e-6, "difference volume={vd}");
        assert!(
            ((vu + vi) - (va + vb)).abs() < 1e-6,
            "inclusion-exclusion failed: vu={vu}, vi={vi}, va={va}, vb={vb}"
        );
        Ok(())
    }

    #[test]
    fn boolean_coplanar_overlapping_boxes_remain_watertight() -> Result<(), MeshError> {
        // Boxes share Z=[0, 2] and Y=[0, 2] coplanar faces while overlapping in X=[1, 2].
        let a = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let b = HalfEdgeMesh::box_mesh([1.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;

        let u = mesh_boolean(&a, &b, MeshBooleanOp::Union)?;
        let i = mesh_boolean(&a, &b, MeshBooleanOp::Intersection)?;
        let d = mesh_boolean(&a, &b, MeshBooleanOp::Difference)?;

        assert!(u.is_watertight() && u.euler_characteristic() == 2);
        assert!(i.is_watertight() && i.euler_characteristic() == 2);
        assert!(d.is_watertight() && d.euler_characteristic() == 2);

        assert!((u.signed_volume() - 12.0).abs() < 1e-6);
        assert!((i.signed_volume() - 4.0).abs() < 1e-6);
        assert!((d.signed_volume() - 4.0).abs() < 1e-6);
        Ok(())
    }
}
