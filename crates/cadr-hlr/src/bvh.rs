//! Flat-array 12-bin SAH BVH and B-Rep solid tessellation for analytic occlusion queries.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_brep::{
    BrepError, BrepModel, Curve, Edge, EdgeId, Face, FaceId, LoopId, SolidId, Surface,
};
use cadr_predicates::{Orientation, orient2d};

use crate::error::HlrError;
use crate::projection::{
    Aabb3, SectionVolume, cross3, dot3, is_finite3, lerp3, norm_sq3, norm3, sub3,
};

const SAH_BINS: usize = 12;
const LEAF_MAX_TRIS: usize = 4;
const LEAF_FORCE_SPLIT_THRESHOLD: usize = 16;

/// Triangle primitive stored inside an occlusion [`Bvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhTriangle {
    /// First triangle vertex in 3D world space.
    pub v0: [f64; 3],
    /// Second triangle vertex in 3D world space.
    pub v1: [f64; 3],
    /// Third triangle vertex in 3D world space.
    pub v2: [f64; 3],
    /// Source B-Rep face handle (used for self-occlusion exclusion).
    pub face: FaceId,
    /// Source B-Rep solid handle.
    pub solid: SolidId,
    /// Triangle centroid `(v0 + v1 + v2) / 3`.
    pub centroid: [f64; 3],
    /// Tight world-space bounding box of the triangle.
    pub aabb: Aabb3,
}

impl BvhTriangle {
    /// Constructs a [`BvhTriangle`] and precomputes its centroid and bounding box.
    #[inline]
    pub fn new(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], face: FaceId, solid: SolidId) -> Self {
        let centroid = [
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0,
        ];
        let aabb = Aabb3::from_points(&[v0, v1, v2]);
        Self {
            v0,
            v1,
            v2,
            face,
            solid,
            centroid,
            aabb,
        }
    }
}

/// Closest ray-triangle intersection record returned by [`Bvh::closest_hit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Ray parameter `t` at the hit point (`origin + t * dir`).
    pub t: f64,
    /// Hit B-Rep face handle.
    pub face: FaceId,
    /// Hit B-Rep solid handle.
    pub solid: SolidId,
    /// Barycentric `(u, v)` coordinates on the hit triangle (`w = 1 - u - v`).
    pub barycentric: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: Aabb3,
    right_or_first: u32,
    count: u32,
}

/// Zero-`unsafe` flat-array 12-bin Surface Area Heuristic (SAH) Bounding Volume Hierarchy.
#[derive(Debug, Clone)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    triangles: Vec<BvhTriangle>,
}

impl Bvh {
    /// Builds a flat SAH BVH over `triangles`.
    pub fn build(mut triangles: Vec<BvhTriangle>) -> Self {
        if triangles.is_empty() {
            return Self {
                nodes: Vec::new(),
                triangles,
            };
        }
        let mut nodes = Vec::with_capacity(triangles.len().saturating_mul(2));
        build_recursive(&mut triangles, 0, &mut nodes);
        Self { nodes, triangles }
    }

    /// Returns the number of triangles indexed by this BVH.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Returns the root world-space bounding box, or `None` if the BVH is empty.
    #[inline]
    pub fn root_bounds(&self) -> Option<Aabb3> {
        self.nodes.first().map(|n| n.aabb)
    }

    /// Returns `true` if any triangle whose `face` is not in `ignore_faces` intersects the ray segment `[t_min, t_max]`.
    pub fn occludes(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        ignore_faces: &[FaceId],
    ) -> bool {
        if self.nodes.is_empty()
            || !is_finite3(origin)
            || !is_finite3(dir)
            || t_min > t_max
            || norm_sq3(dir) == 0.0
        {
            return false;
        }
        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        if ray_intersects_aabb(origin, inv_dir, &self.nodes[0].aabb, t_min, t_max).is_none() {
            return false;
        }

        let mut stack = TraversalStack::new(0);

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for tri in &self.triangles[start..end] {
                    if ignore_faces.contains(&tri.face) {
                        continue;
                    }
                    if ray_triangle(origin, dir, tri, t_min, t_max).is_some() {
                        return true;
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                if ray_intersects_aabb(origin, inv_dir, &self.nodes[left].aabb, t_min, t_max)
                    .is_some()
                {
                    stack.push(left);
                }
                if ray_intersects_aabb(origin, inv_dir, &self.nodes[right].aabb, t_min, t_max)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }
        false
    }

    /// Traces the ray `[t_min, t_max]` and returns the closest hit across all triangles.
    pub fn closest_hit(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<RayHit> {
        if self.nodes.is_empty()
            || !is_finite3(origin)
            || !is_finite3(dir)
            || t_min > t_max
            || norm_sq3(dir) == 0.0
        {
            return None;
        }
        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        ray_intersects_aabb(origin, inv_dir, &self.nodes[0].aabb, t_min, t_max)?;

        let mut best_t = t_max;
        let mut best_hit: Option<RayHit> = None;
        let mut stack = TraversalStack::new(0);

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if ray_intersects_aabb(origin, inv_dir, &node.aabb, t_min, best_t).is_none() {
                continue;
            }
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for tri in &self.triangles[start..end] {
                    if let Some((t, bary)) = ray_triangle(origin, dir, tri, t_min, best_t) {
                        best_t = t;
                        best_hit = Some(RayHit {
                            t,
                            face: tri.face,
                            solid: tri.solid,
                            barycentric: bary,
                        });
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                let t_left =
                    ray_intersects_aabb(origin, inv_dir, &self.nodes[left].aabb, t_min, best_t);
                let t_right =
                    ray_intersects_aabb(origin, inv_dir, &self.nodes[right].aabb, t_min, best_t);
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so closer child pops next.
                        if tl <= tr {
                            stack.push(right);
                            stack.push(left);
                        } else {
                            stack.push(left);
                            stack.push(right);
                        }
                    }
                    (Some(_), None) => stack.push(left),
                    (None, Some(_)) => stack.push(right),
                    (None, None) => {}
                }
            }
        }
        best_hit
    }
}

struct TraversalStack {
    inline: [usize; 64],
    len: usize,
    spill: Vec<usize>,
}

impl TraversalStack {
    #[inline]
    fn new(root: usize) -> Self {
        let mut inline = [0usize; 64];
        inline[0] = root;
        Self {
            inline,
            len: 1,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, idx: usize) {
        if self.len < self.inline.len() {
            self.inline[self.len] = idx;
            self.len += 1;
        } else {
            self.spill.push(idx);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if let Some(idx) = self.spill.pop() {
            Some(idx)
        } else if self.len > 0 {
            self.len -= 1;
            Some(self.inline[self.len])
        } else {
            None
        }
    }
}

struct SahSplit {
    cost: f64,
    axis: usize,
    split_bin: usize,
    c_min: f64,
    c_max: f64,
}

fn find_best_sah_split(
    tris: &[BvhTriangle],
    parent_area: f64,
    centroid_aabb: &Aabb3,
) -> Option<SahSplit> {
    if parent_area <= 0.0 {
        return None;
    }
    let mut best: Option<SahSplit> = None;

    for axis in 0..3 {
        let c_min = centroid_aabb.min[axis];
        let c_max = centroid_aabb.max[axis];
        let extent = c_max - c_min;
        if extent <= 1e-14 {
            continue;
        }
        let inv_extent = (SAH_BINS as f64) / extent;
        let mut bin_counts = [0usize; SAH_BINS];
        let mut bin_aabbs = [Aabb3::EMPTY; SAH_BINS];

        for tri in tris {
            let bin = (((tri.centroid[axis] - c_min) * inv_extent).floor() as isize)
                .clamp(0, (SAH_BINS - 1) as isize) as usize;
            bin_counts[bin] += 1;
            bin_aabbs[bin] = bin_aabbs[bin].union(tri.aabb);
        }

        let mut left_counts = [0usize; SAH_BINS - 1];
        let mut left_areas = [0.0_f64; SAH_BINS - 1];
        let mut acc_count = 0usize;
        let mut acc_aabb = Aabb3::EMPTY;
        for i in 0..(SAH_BINS - 1) {
            acc_count += bin_counts[i];
            acc_aabb = acc_aabb.union(bin_aabbs[i]);
            left_counts[i] = acc_count;
            left_areas[i] = acc_aabb.surface_area();
        }

        let mut right_counts = [0usize; SAH_BINS - 1];
        let mut right_areas = [0.0_f64; SAH_BINS - 1];
        acc_count = 0;
        acc_aabb = Aabb3::EMPTY;
        for i in (0..(SAH_BINS - 1)).rev() {
            acc_count += bin_counts[i + 1];
            acc_aabb = acc_aabb.union(bin_aabbs[i + 1]);
            right_counts[i] = acc_count;
            right_areas[i] = acc_aabb.surface_area();
        }

        for i in 0..(SAH_BINS - 1) {
            if left_counts[i] == 0 || right_counts[i] == 0 {
                continue;
            }
            let cost = 0.125
                + (left_counts[i] as f64 * left_areas[i] + right_counts[i] as f64 * right_areas[i])
                    / parent_area;
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                best = Some(SahSplit {
                    cost,
                    axis,
                    split_bin: i,
                    c_min,
                    c_max,
                });
            }
        }
    }

    best
}

fn build_recursive(tris: &mut [BvhTriangle], offset: usize, nodes: &mut Vec<BvhNode>) -> usize {
    let node_idx = nodes.len();
    let count = tris.len();

    let mut node_aabb = Aabb3::EMPTY;
    let mut centroid_aabb = Aabb3::EMPTY;
    for tri in tris.iter() {
        node_aabb = node_aabb.union(tri.aabb);
        centroid_aabb.expand_point(tri.centroid);
    }

    nodes.push(BvhNode {
        aabb: node_aabb,
        right_or_first: offset as u32,
        count: count as u32,
    });

    if count <= LEAF_MAX_TRIS {
        return node_idx;
    }

    let best = find_best_sah_split(tris, node_aabb.surface_area(), &centroid_aabb);
    if best.as_ref().is_none_or(|b| b.cost >= count as f64) && count <= LEAF_FORCE_SPLIT_THRESHOLD {
        return node_idx;
    }

    let mid = if let Some(split) = best {
        let inv_extent = (SAH_BINS as f64) / (split.c_max - split.c_min);
        let mut p = partition_tris(tris, |tri| {
            let bin = (((tri.centroid[split.axis] - split.c_min) * inv_extent).floor() as isize)
                .clamp(0, (SAH_BINS - 1) as isize) as usize;
            bin <= split.split_bin
        });
        if p == 0 || p == count {
            p = median_partition(tris, split.axis);
        }
        p
    } else {
        median_partition(tris, centroid_aabb.longest_axis())
    };

    let (left_slice, right_slice) = tris.split_at_mut(mid);
    build_recursive(left_slice, offset, nodes);
    let right_idx = build_recursive(right_slice, offset + mid, nodes);

    nodes[node_idx] = BvhNode {
        aabb: node_aabb,
        right_or_first: right_idx as u32,
        count: 0,
    };
    node_idx
}

fn partition_tris(tris: &mut [BvhTriangle], pred: impl Fn(&BvhTriangle) -> bool) -> usize {
    let mut left = 0usize;
    let mut right = tris.len();
    while left < right {
        if pred(&tris[left]) {
            left += 1;
        } else {
            right -= 1;
            tris.swap(left, right);
        }
    }
    left
}

fn median_partition(tris: &mut [BvhTriangle], axis: usize) -> usize {
    let mid = tris.len() / 2;
    tris.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    mid
}

#[inline]
fn ray_intersects_aabb(
    origin: [f64; 3],
    inv_dir: [f64; 3],
    aabb: &Aabb3,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    const AABB_PAD: f64 = 1e-12;
    let mut t0 = t_min;
    let mut t1 = t_max;
    for axis in 0..3 {
        let min_b = aabb.min[axis] - AABB_PAD;
        let max_b = aabb.max[axis] + AABB_PAD;
        let inv = inv_dir[axis];
        if inv.is_finite() {
            let mut near = (min_b - origin[axis]) * inv;
            let mut far = (max_b - origin[axis]) * inv;
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return None;
            }
        } else if origin[axis] < min_b || origin[axis] > max_b {
            return None;
        }
    }
    Some(t0)
}

#[inline]
fn ray_triangle(
    origin: [f64; 3],
    dir: [f64; 3],
    tri: &BvhTriangle,
    t_min: f64,
    t_max: f64,
) -> Option<(f64, [f64; 2])> {
    const EDGE_EPS: f64 = 1e-11;
    let e1 = sub3(tri.v1, tri.v0);
    let e2 = sub3(tri.v2, tri.v0);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    let scale = norm3(e1) * norm3(e2) * norm3(dir);
    if scale == 0.0 || det.abs() <= 1e-12 * scale {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(origin, tri.v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(-EDGE_EPS..=1.0 + EDGE_EPS).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < -EDGE_EPS || u + v > 1.0 + EDGE_EPS {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= t_min && t <= t_max {
        Some((t, [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]))
    } else {
        None
    }
}

/// Tessellates every face of `solid` into watertight triangles clipped to `clip` (if active).
pub fn tessellate_solid_occluders(
    model: &BrepModel,
    solid_id: SolidId,
    chord_tol: f64,
    clip: Option<&SectionVolume>,
) -> Result<Vec<BvhTriangle>, HlrError> {
    if !chord_tol.is_finite() || chord_tol <= 0.0 {
        return Err(HlrError::InvalidGeometry(format!(
            "chord_tol must be finite and positive, got {chord_tol}"
        )));
    }
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;

    let mut triangles = Vec::new();
    for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let sh = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sh_id:?}")))?;
        for &face_id in &sh.faces {
            let face = model
                .faces
                .get(face_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
            tessellate_face(
                model,
                solid_id,
                face_id,
                face,
                chord_tol,
                clip,
                &mut triangles,
            )?;
        }
    }
    Ok(triangles)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct QuadricDomain {
    pub u_min: f64,
    pub u_max: f64,
    pub is_full_u: bool,
    pub v_min: f64,
    pub v_max: f64,
    pub is_full_v: bool,
}

#[inline]
pub(crate) fn angle_in_domain(u: f64, dom_min: f64, dom_max: f64) -> bool {
    const ANG_EPS: f64 = 1e-7;
    for k in -2..=2 {
        let shifted = u + (k as f64) * TAU;
        if shifted >= dom_min - ANG_EPS && shifted <= dom_max + ANG_EPS {
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn circle_segments(radius: f64, chord_tol: f64) -> usize {
    if !radius.is_finite() || radius <= 0.0 || chord_tol >= 2.0 * radius {
        return 16;
    }
    let cos_half = (1.0 - chord_tol / radius).clamp(-1.0, 1.0);
    let dtheta = 2.0 * cos_half.acos();
    if !dtheta.is_finite() || dtheta <= 1e-6 {
        return 512;
    }
    ((TAU / dtheta).ceil() as usize).clamp(16, 512)
}

#[inline]
pub(crate) fn curve_radius_hint(curve: &Curve) -> Option<f64> {
    match curve {
        Curve::Line { .. } | Curve::Nurbs(_) => None,
        Curve::Circle { radius, .. } => Some(*radius),
        Curve::Ellipse { major_radius, .. } => Some(*major_radius),
    }
}

pub(crate) fn edge_endpoints(
    model: &BrepModel,
    edge: &Edge,
) -> Result<([f64; 3], [f64; 3]), HlrError> {
    let p_start = model
        .vertices
        .get(edge.start)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {:?}", edge.start)))?
        .point;
    let p_end = model
        .vertices
        .get(edge.end)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {:?}", edge.end)))?
        .point;
    Ok((p_start, p_end))
}

pub(crate) fn curve_arc_sampling(
    edge: &Edge,
    p_start: [f64; 3],
    p_end: [f64; 3],
    radius: f64,
    chord_tol: f64,
) -> Result<(f64, f64, usize), HlrError> {
    let (t0, _) = edge.curve.project(p_start)?;
    let (t1, _) = edge.curve.project(p_end)?;
    let is_closed = edge.start == edge.end;
    let span = if is_closed {
        TAU
    } else {
        let dt = (t1 - t0).rem_euclid(TAU);
        if dt <= 1e-12 { TAU } else { dt }
    };
    let full_n = circle_segments(radius, chord_tol);
    let min_n = if is_closed { 16 } else { 4 };
    let n_seg = (((span / TAU) * full_n as f64).ceil() as usize).max(min_n);
    Ok((t0, span, n_seg))
}

pub(crate) fn sample_curve_params(
    curve: &Curve,
    t0: f64,
    t1: f64,
    min_segs: usize,
    chord_tol: f64,
) -> Result<Vec<f64>, HlrError> {
    if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
        return Err(HlrError::InvalidGeometry(format!(
            "invalid curve parameter range ({t0}, {t1})"
        )));
    }
    let mut seeds = Vec::new();
    let eps = 1e-12 * (t1 - t0).max(1.0);
    seeds.push(t0);
    if let Curve::Nurbs(nc) = curve {
        for &k in nc.knots() {
            if k > t0 + eps
                && k < t1 - eps
                && seeds.last().is_none_or(|&prev| (k - prev).abs() > eps)
            {
                seeds.push(k);
            }
        }
    }
    let segs = min_segs.max(1);
    for k in 1..segs {
        let t = t0 + (t1 - t0) * (k as f64 / segs as f64);
        if seeds.iter().all(|&s| (s - t).abs() > eps) {
            seeds.push(t);
        }
    }
    seeds.push(t1);
    seeds.sort_by(f64::total_cmp);

    let mut out = Vec::with_capacity(seeds.len() * 2);
    for pair in seeds.windows(2) {
        out.push(pair[0]);
        subdivide_curve_span(curve, pair[0], pair[1], chord_tol, 0, &mut out)?;
    }
    if let Some(&last) = seeds.last() {
        out.push(last);
    }
    Ok(out)
}

fn subdivide_curve_span(
    curve: &Curve,
    ta: f64,
    tb: f64,
    chord_tol: f64,
    depth: usize,
    out: &mut Vec<f64>,
) -> Result<(), HlrError> {
    if depth >= 12 || tb - ta <= 1e-11 * (ta.abs() + tb.abs() + 1.0) {
        return Ok(());
    }
    let pa = curve.try_eval(ta)?;
    let pb = curve.try_eval(tb)?;
    let tm = 0.5 * (ta + tb);
    let pm = curve.try_eval(tm)?;
    let ab = sub3(pb, pa);
    let len_sq = norm_sq3(ab);
    let dev = if len_sq <= 1e-24 {
        norm3(sub3(pm, pa))
    } else {
        let frac = (dot3(sub3(pm, pa), ab) / len_sq).clamp(0.0, 1.0);
        norm3(sub3(pm, lerp3(pa, pb, frac)))
    };
    if dev > chord_tol {
        subdivide_curve_span(curve, ta, tm, chord_tol, depth + 1, out)?;
        out.push(tm);
        subdivide_curve_span(curve, tm, tb, chord_tol, depth + 1, out)?;
    }
    Ok(())
}

pub(crate) fn for_each_loop_sample_3d(
    model: &BrepModel,
    loop_id: LoopId,
    chord_tol: f64,
    mut emit: impl FnMut([f64; 3], Option<EdgeId>),
) -> Result<(), HlrError> {
    let coedges = model.loop_coedges(loop_id)?;
    for ce_id in coedges {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let (p_start, p_end) = edge_endpoints(model, edge)?;

        if matches!(edge.curve, Curve::Nurbs(_)) {
            let (t0, t1) = edge.t_range;
            let params = sample_curve_params(&edge.curve, t0, t1, 16, chord_tol)?;
            if ce.sense {
                if let Some((_, init)) = params.split_last() {
                    for (idx, &t) in init.iter().enumerate() {
                        let pt = if idx == 0 {
                            p_start
                        } else {
                            edge.curve.try_eval(t)?
                        };
                        emit(pt, None);
                    }
                }
            } else if let Some((_, rest)) = params.split_first() {
                for (rev_idx, &t) in rest.iter().rev().enumerate() {
                    let pt = if rev_idx == 0 {
                        p_end
                    } else {
                        edge.curve.try_eval(t)?
                    };
                    emit(pt, None);
                }
            }
            continue;
        }

        match curve_radius_hint(&edge.curve) {
            None => {
                emit(if ce.sense { p_start } else { p_end }, Some(ce.edge));
            }
            Some(radius) => {
                let (t0, span, n_seg) =
                    curve_arc_sampling(edge, p_start, p_end, radius, chord_tol)?;
                for k in 0..n_seg {
                    let pt = if k == 0 {
                        if ce.sense { p_start } else { p_end }
                    } else {
                        let frac = if ce.sense {
                            k as f64 / n_seg as f64
                        } else {
                            (n_seg - k) as f64 / n_seg as f64
                        };
                        edge.curve.eval(t0 + frac * span)
                    };
                    emit(pt, None);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn sample_loop_points_3d(
    model: &BrepModel,
    loop_id: LoopId,
    chord_tol: f64,
) -> Result<Vec<[f64; 3]>, HlrError> {
    let mut pts = Vec::new();
    for_each_loop_sample_3d(model, loop_id, chord_tol, |pt, _| pts.push(pt))?;
    Ok(pts)
}

pub(crate) fn quadric_uv_bounds(
    model: &BrepModel,
    face: &Face,
    chord_tol: f64,
) -> Result<QuadricDomain, HlrError> {
    let ces = model.loop_coedges(face.outer_loop)?;
    let mut edge_senses: BTreeMap<EdgeId, (bool, bool)> = BTreeMap::new();
    let mut has_closed_circle = false;

    for &ce_id in &ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        if edge.start == edge.end && !matches!(edge.curve, Curve::Line { .. }) {
            has_closed_circle = true;
        }
        let entry = edge_senses.entry(ce.edge).or_insert((false, false));
        if ce.sense {
            entry.0 = true;
        } else {
            entry.1 = true;
        }
    }
    let seam_pair_count = edge_senses.values().filter(|&&(a, b)| a && b).count();
    let mut is_full_u = has_closed_circle || seam_pair_count >= 1;
    let mut is_full_v = matches!(face.surface, Surface::Torus { .. }) && seam_pair_count >= 2;

    let samples = sample_loop_points_3d(model, face.outer_loop, chord_tol)?;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut prev_u: Option<f64> = None;

    for &pt in &samples {
        let (mut u, v) = face.surface.uv_project(pt)?;
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        if let Some(pu) = prev_u {
            while u - pu > PI {
                u -= TAU;
            }
            while u - pu < -PI {
                u += TAU;
            }
        }
        prev_u = Some(u);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
    }

    if !v_min.is_finite() || !v_max.is_finite() {
        return Err(HlrError::InvalidGeometry(
            "quadric face boundary loop produced non-finite UV bounds".to_string(),
        ));
    }
    if matches!(face.surface, Surface::Sphere { .. }) && (v_max - v_min) <= 1e-12 {
        v_min = -FRAC_PI_2;
        v_max = FRAC_PI_2;
        is_full_u = true;
    }
    if is_full_u || (u_max - u_min) >= TAU - 1e-6 {
        is_full_u = true;
        u_min = 0.0;
        u_max = TAU;
    }
    if matches!(face.surface, Surface::Torus { .. }) && (is_full_v || (v_max - v_min) >= TAU - 1e-6)
    {
        is_full_v = true;
        v_min = 0.0;
        v_max = TAU;
    }

    Ok(QuadricDomain {
        u_min,
        u_max,
        is_full_u,
        v_min,
        v_max,
        is_full_v,
    })
}

fn tessellate_face(
    model: &BrepModel,
    solid_id: SolidId,
    face_id: FaceId,
    face: &Face,
    chord_tol: f64,
    clip: Option<&SectionVolume>,
    out: &mut Vec<BvhTriangle>,
) -> Result<(), HlrError> {
    match &face.surface {
        Surface::Plane { .. } => {
            tessellate_planar_face(model, solid_id, face_id, face, chord_tol, clip, out)
        }
        Surface::Cylinder { radius, .. } => {
            let dom = quadric_uv_bounds(model, face, chord_tol)?;
            let full_n = circle_segments(*radius, chord_tol);
            let span = (dom.u_max - dom.u_min).abs();
            let n_u = (((span / TAU) * full_n as f64).ceil() as usize).max(4);
            tessellate_uv_grid(face, solid_id, face_id, dom, n_u, 1, clip, out);
            Ok(())
        }
        Surface::Cone { half_angle, .. } => {
            let dom = quadric_uv_bounds(model, face, chord_tol)?;
            let max_r = dom.v_min.abs().max(dom.v_max.abs()) * half_angle.sin();
            let full_n = circle_segments(max_r.max(chord_tol), chord_tol);
            let span = (dom.u_max - dom.u_min).abs();
            let n_u = (((span / TAU) * full_n as f64).ceil() as usize).max(4);
            tessellate_uv_grid(face, solid_id, face_id, dom, n_u, 1, clip, out);
            Ok(())
        }
        Surface::Sphere { radius, .. } => {
            let dom = quadric_uv_bounds(model, face, chord_tol)?;
            let full_n = circle_segments(*radius, chord_tol);
            let u_span = (dom.u_max - dom.u_min).abs();
            let v_span = (dom.v_max - dom.v_min).abs();
            let n_u = (((u_span / TAU) * full_n as f64).ceil() as usize).max(4);
            let n_v = (((v_span / TAU) * full_n as f64).ceil() as usize).max(4);
            tessellate_uv_grid(face, solid_id, face_id, dom, n_u, n_v, clip, out);
            Ok(())
        }
        Surface::Torus {
            major_radius,
            minor_radius,
            ..
        } => {
            let dom = quadric_uv_bounds(model, face, chord_tol)?;
            let n_u_full = circle_segments(*major_radius + *minor_radius, chord_tol);
            let n_v_full = circle_segments(*minor_radius, chord_tol);
            let u_span = (dom.u_max - dom.u_min).abs();
            let v_span = (dom.v_max - dom.v_min).abs();
            let n_u = (((u_span / TAU) * n_u_full as f64).ceil() as usize).max(4);
            let n_v = (((v_span / TAU) * n_v_full as f64).ceil() as usize).max(4);
            tessellate_uv_grid(face, solid_id, face_id, dom, n_u, n_v, clip, out);
            Ok(())
        }
        Surface::Nurbs(ns) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let (bb_min, bb_max) = ns.bounding_box();
            let diag = norm3(sub3(bb_max, bb_min)).max(chord_tol);
            let target_n = ((diag / chord_tol).sqrt().ceil() as usize).clamp(8, 32);
            let n_u = target_n.max(ns.num_u().saturating_mul(2)).min(48);
            let n_v = target_n.max(ns.num_v().saturating_mul(2)).min(48);
            let dom = QuadricDomain {
                u_min,
                u_max,
                is_full_u: false,
                v_min,
                v_max,
                is_full_v: false,
            };
            tessellate_uv_grid(face, solid_id, face_id, dom, n_u, n_v, clip, out);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_uv_grid(
    face: &Face,
    solid_id: SolidId,
    face_id: FaceId,
    dom: QuadricDomain,
    n_u: usize,
    n_v: usize,
    clip: Option<&SectionVolume>,
    out: &mut Vec<BvhTriangle>,
) {
    let du = (dom.u_max - dom.u_min) / (n_u as f64);
    let dv = (dom.v_max - dom.v_min) / (n_v as f64);
    for iu in 0..n_u {
        let u0 = dom.u_min + (iu as f64) * du;
        let u1 = if dom.is_full_u && iu + 1 == n_u {
            dom.u_min
        } else {
            dom.u_min + ((iu + 1) as f64) * du
        };
        for iv in 0..n_v {
            let v0 = dom.v_min + (iv as f64) * dv;
            let v1 = if dom.is_full_v && iv + 1 == n_v {
                dom.v_min
            } else {
                dom.v_min + ((iv + 1) as f64) * dv
            };
            let p00 = face.surface.eval(u0, v0);
            let p10 = face.surface.eval(u1, v0);
            let p11 = face.surface.eval(u1, v1);
            let p01 = face.surface.eval(u0, v1);

            let deg0 = norm_sq3(sub3(p10, p00)) <= 1e-24;
            let deg1 = norm_sq3(sub3(p11, p01)) <= 1e-24;

            if !deg0 {
                let tri = if face.sense {
                    [p00, p10, p11]
                } else {
                    [p00, p11, p10]
                };
                emit_clipped_triangle(tri, face_id, solid_id, clip, out);
            }
            if !deg1 {
                let tri = if face.sense {
                    [p00, p11, p01]
                } else {
                    [p00, p01, p11]
                };
                emit_clipped_triangle(tri, face_id, solid_id, clip, out);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PolyVertex {
    pub p2: [f64; 2],
    pub p3: [f64; 3],
}

fn tessellate_planar_face(
    model: &BrepModel,
    solid_id: SolidId,
    face_id: FaceId,
    face: &Face,
    chord_tol: f64,
    clip: Option<&SectionVolume>,
    out: &mut Vec<BvhTriangle>,
) -> Result<(), HlrError> {
    let outer_pts = sample_loop_points_3d(model, face.outer_loop, chord_tol)?;
    let outer = project_and_dedup(&outer_pts, |p| face.surface.uv_project(p))?;
    let mut holes = Vec::with_capacity(face.inner_loops.len());
    for &in_lid in &face.inner_loops {
        let in_pts = sample_loop_points_3d(model, in_lid, chord_tol)?;
        let hole = project_and_dedup(&in_pts, |p| face.surface.uv_project(p))?;
        if hole.len() >= 3 {
            holes.push(hole);
        }
    }

    let bridged = bridge_holes_2d(outer, holes)?;
    let tris = ear_clip_triangulate_2d(&bridged)?;
    for [a, b, c] in tris {
        let tri = if face.sense { [a, b, c] } else { [a, c, b] };
        emit_clipped_triangle(tri, face_id, solid_id, clip, out);
    }
    Ok(())
}

fn project_and_dedup(
    pts_3d: &[[f64; 3]],
    mut proj: impl FnMut([f64; 3]) -> Result<(f64, f64), BrepError>,
) -> Result<Vec<PolyVertex>, HlrError> {
    let mut out = Vec::with_capacity(pts_3d.len());
    for &p3 in pts_3d {
        let (u, v) = proj(p3)?;
        let p2 = [u, v];
        if let Some(last) = out.last().map(|pv: &PolyVertex| pv.p2)
            && (last[0] - p2[0]).hypot(last[1] - p2[1]) <= 1e-12
        {
            continue;
        }
        out.push(PolyVertex { p2, p3 });
    }
    if out.len() >= 2 {
        let first = out[0].p2;
        if let Some(last) = out.last().map(|pv| pv.p2)
            && (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-12
        {
            out.pop();
        }
    }
    Ok(out)
}

#[inline]
pub(crate) fn signed_twice_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - a[1] * b[0];
    }
    sum
}

#[inline]
fn signed_twice_area_poly(pts: &[PolyVertex]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i].p2;
        let b = pts[(i + 1) % n].p2;
        sum += a[0] * b[1] - a[1] * b[0];
    }
    sum
}

pub(crate) fn bridge_holes_2d(
    mut outer: Vec<PolyVertex>,
    holes: Vec<Vec<PolyVertex>>,
) -> Result<Vec<PolyVertex>, HlrError> {
    if outer.len() < 3 {
        return Ok(Vec::new());
    }
    if signed_twice_area_poly(&outer) < 0.0 {
        outer.reverse();
    }
    if holes.is_empty() {
        return Ok(outer);
    }

    let mut hole_records: Vec<(f64, usize, Vec<PolyVertex>)> = Vec::with_capacity(holes.len());
    for mut hole in holes {
        if hole.len() < 3 {
            continue;
        }
        if signed_twice_area_poly(&hole) > 0.0 {
            hole.reverse();
        }
        let mut max_idx = 0usize;
        for (idx, pv) in hole.iter().enumerate().skip(1) {
            if pv.p2[0] > hole[max_idx].p2[0]
                || (pv.p2[0] == hole[max_idx].p2[0] && pv.p2[1] > hole[max_idx].p2[1])
            {
                max_idx = idx;
            }
        }
        hole_records.push((hole[max_idx].p2[0], max_idx, hole));
    }
    hole_records.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, m_idx, hole) in hole_records {
        let m_pt = hole[m_idx].p2;
        let bridge_idx = find_bridge_vertex_2d(&outer, m_pt)?;
        let n_h = hole.len();
        let mut merged = Vec::with_capacity(outer.len() + n_h + 2);
        merged.extend_from_slice(&outer[..=bridge_idx]);
        merged.extend_from_slice(&hole[m_idx..]);
        merged.extend_from_slice(&hole[..=m_idx]);
        merged.push(outer[bridge_idx]);
        if bridge_idx + 1 < outer.len() {
            merged.extend_from_slice(&outer[(bridge_idx + 1)..]);
        }
        outer = merged;
    }
    Ok(outer)
}

fn find_bridge_vertex_2d(outer: &[PolyVertex], m_pt: [f64; 2]) -> Result<usize, HlrError> {
    let n = outer.len();
    let mut best_x = f64::INFINITY;
    let mut candidate_p_idx: Option<usize> = None;

    for i in 0..n {
        let j = (i + 1) % n;
        let a = outer[i].p2;
        let b = outer[j].p2;

        if (a[1] - m_pt[1]).abs() <= 1e-13 && (b[1] - m_pt[1]).abs() <= 1e-13 {
            let (near_x, near_idx) = if a[0] <= b[0] { (a[0], i) } else { (b[0], j) };
            if near_x >= m_pt[0] - 1e-12 && near_x < best_x {
                best_x = near_x.max(m_pt[0]);
                candidate_p_idx = Some(near_idx);
            }
            continue;
        }

        let crosses = (a[1] <= m_pt[1] && b[1] > m_pt[1]) || (b[1] <= m_pt[1] && a[1] > m_pt[1]);
        if !crosses {
            continue;
        }
        let t = (m_pt[1] - a[1]) / (b[1] - a[1]);
        let x_hit = a[0] + t * (b[0] - a[0]);
        if x_hit >= m_pt[0] - 1e-12 && x_hit < best_x {
            best_x = x_hit;
            candidate_p_idx = Some(if a[0] >= b[0] { i } else { j });
        }
    }

    let p_idx = candidate_p_idx.unwrap_or(0);
    let p_pt = outer[p_idx].p2;
    let i_pt = [best_x.min(p_pt[0]).max(m_pt[0]), m_pt[1]];

    if (p_pt[1] - m_pt[1]).abs() <= 1e-13 && p_pt[0] >= m_pt[0] {
        return Ok(p_idx);
    }

    // Check if any reflex vertex inside triangle (M, I, P) blocks direct segment M -> P.
    let tri_a = m_pt;
    let mut tri_b = i_pt;
    let mut tri_c = p_pt;
    if orient2d(tri_a, tri_b, tri_c)? == Orientation::Negative {
        std::mem::swap(&mut tri_b, &mut tri_c);
    }

    let mut best_reflex: Option<(f64, f64, usize)> = None;
    for k in 0..n {
        if k == p_idx {
            continue;
        }
        let prev = outer[(k + n - 1) % n].p2;
        let cur = outer[k].p2;
        let next = outer[(k + 1) % n].p2;
        if cur == p_pt {
            continue;
        }
        if orient2d(prev, cur, next)? == Orientation::Positive {
            continue;
        }
        let inside = orient2d(tri_a, tri_b, cur)? != Orientation::Negative
            && orient2d(tri_b, tri_c, cur)? != Orientation::Negative
            && orient2d(tri_c, tri_a, cur)? != Orientation::Negative;
        if !inside {
            continue;
        }
        let dx = cur[0] - m_pt[0];
        let dy = cur[1] - m_pt[1];
        let dist = dx.hypot(dy);
        if dist <= 1e-14 {
            continue;
        }
        let cos_angle = dx / dist;
        let better = match best_reflex {
            None => true,
            Some((best_cos, best_d, _)) => {
                cos_angle > best_cos + 1e-12
                    || ((cos_angle - best_cos).abs() <= 1e-12 && dist < best_d)
            }
        };
        if better {
            best_reflex = Some((cos_angle, dist, k));
        }
    }

    Ok(best_reflex.map_or(p_idx, |(_, _, idx)| idx))
}

fn ear_contains_other_vertex(
    poly: &[PolyVertex],
    ring: &[usize],
    pos: usize,
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
) -> Result<bool, HlrError> {
    let m = ring.len();
    let prev_pos = (pos + m - 1) % m;
    let next_pos = (pos + 1) % m;
    for (other_pos, &i_other) in ring.iter().enumerate() {
        if other_pos == prev_pos || other_pos == pos || other_pos == next_pos {
            continue;
        }
        let q = poly[i_other].p2;
        if q == a || q == b || q == c {
            continue;
        }
        if orient2d(a, b, q)? != Orientation::Negative
            && orient2d(b, c, q)? != Orientation::Negative
            && orient2d(c, a, q)? != Orientation::Negative
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn ear_clip_triangulate_2d(poly: &[PolyVertex]) -> Result<Vec<[[f64; 3]; 3]>, HlrError> {
    let n = poly.len();
    if n < 3 {
        return Ok(Vec::new());
    }
    let mut ring: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n + 16;

    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;

        for pos in 0..m {
            let i_prev = ring[(pos + m - 1) % m];
            let i_cur = ring[pos];
            let i_next = ring[(pos + 1) % m];

            let a = poly[i_prev].p2;
            let b = poly[i_cur].p2;
            let c = poly[i_next].p2;

            if orient2d(a, b, c)? != Orientation::Positive {
                continue;
            }

            if !ear_contains_other_vertex(poly, &ring, pos, a, b, c)? {
                tris.push([poly[i_prev].p3, poly[i_cur].p3, poly[i_next].p3]);
                ring.remove(pos);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Drop forward collinear vertex from T-junctions without emitting a zero-area triangle.
            for pos in 0..m {
                let i_prev = ring[(pos + m - 1) % m];
                let i_cur = ring[pos];
                let i_next = ring[(pos + 1) % m];
                let a = poly[i_prev].p2;
                let b = poly[i_cur].p2;
                let c = poly[i_next].p2;
                if orient2d(a, b, c)? == Orientation::Zero {
                    let dot_fwd = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]);
                    if dot_fwd >= 0.0 {
                        ring.remove(pos);
                        clipped = true;
                        break;
                    }
                }
            }
        }

        if !clipped {
            // Fallback: clip the first strictly convex ear to guarantee forward progress.
            let mut forced = false;
            for pos in 0..m {
                let i_prev = ring[(pos + m - 1) % m];
                let i_cur = ring[pos];
                let i_next = ring[(pos + 1) % m];
                if orient2d(poly[i_prev].p2, poly[i_cur].p2, poly[i_next].p2)?
                    == Orientation::Positive
                {
                    tris.push([poly[i_prev].p3, poly[i_cur].p3, poly[i_next].p3]);
                    ring.remove(pos);
                    forced = true;
                    break;
                }
            }
            if !forced {
                ring.remove(0);
            }
        }
    }

    if ring.len() == 3 {
        let a = poly[ring[0]].p2;
        let b = poly[ring[1]].p2;
        let c = poly[ring[2]].p2;
        if orient2d(a, b, c)? == Orientation::Positive {
            tris.push([poly[ring[0]].p3, poly[ring[1]].p3, poly[ring[2]].p3]);
        }
    }
    Ok(tris)
}

fn emit_clipped_triangle(
    tri: [[f64; 3]; 3],
    face: FaceId,
    solid: SolidId,
    clip: Option<&SectionVolume>,
    out: &mut Vec<BvhTriangle>,
) {
    let Some(vol) = clip else {
        let area2 = norm_sq3(cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0])));
        if area2 > 1e-24 {
            out.push(BvhTriangle::new(tri[0], tri[1], tri[2], face, solid));
        }
        return;
    };

    let mut poly =
        clip_polygon_halfspace(&tri, |p| vol.plane.signed_distance(p) - vol.front_offset);
    if poly.len() < 3 {
        return;
    }
    if let Some(back) = vol.back_depth {
        poly = clip_polygon_halfspace(&poly, |p| back - vol.plane.signed_distance(p));
        if poly.len() < 3 {
            return;
        }
    }
    let anchor = poly[0];
    for k in 1..(poly.len() - 1) {
        let b = poly[k];
        let c = poly[k + 1];
        let area2 = norm_sq3(cross3(sub3(b, anchor), sub3(c, anchor)));
        if area2 > 1e-24 {
            out.push(BvhTriangle::new(anchor, b, c, face, solid));
        }
    }
}

fn clip_polygon_halfspace(poly: &[[f64; 3]], signed_fn: impl Fn([f64; 3]) -> f64) -> Vec<[f64; 3]> {
    const CLIP_EPS: f64 = 1e-12;
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + 2);
    let mut prev = poly[n - 1];
    let mut prev_d = signed_fn(prev);
    let mut prev_in = prev_d >= -CLIP_EPS;

    for &cur in poly {
        let cur_d = signed_fn(cur);
        let cur_in = cur_d >= -CLIP_EPS;
        if cur_in != prev_in {
            let denom = prev_d - cur_d;
            let t = if denom.abs() > 1e-15 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push(lerp3(prev, cur, t));
        }
        if cur_in {
            out.push(cur);
        }
        prev = cur;
        prev_d = cur_d;
        prev_in = cur_in;
    }
    out
}

#[cfg(test)]
mod tests {
    use cadr_brep::{BooleanOp, BrepModel, boolean_solids};

    use super::{Bvh, BvhTriangle, tessellate_solid_occluders};
    use crate::error::HlrError;
    use crate::projection::{SectionPlane, SectionVolume};

    #[test]
    fn bvh_occlusion_and_large_multi_thousand_triangle_accuracy() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let b_solid = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let tris = tessellate_solid_occluders(&model, b_solid, 1e-2, None)?;
        assert_eq!(tris.len(), 12);

        let bvh = Bvh::build(tris);
        assert_eq!(bvh.triangle_count(), 12);

        // Ray straight through box center hits front face at t = 8.0 (from z=10 to z=2).
        let hit = bvh
            .closest_hit([1.0, 1.0, 10.0], [0.0, 0.0, -1.0], 0.0, 20.0)
            .ok_or_else(|| HlrError::InvalidGeometry("expected box ray hit".to_string()))?;
        assert!((hit.t - 8.0).abs() < 1e-12);
        assert!(bvh.occludes([1.0, 1.0, 10.0], [0.0, 0.0, -1.0], 0.0, 9.5, &[]));
        assert!(!bvh.occludes([1.0, 1.0, 10.0], [0.0, 0.0, -1.0], 0.0, 9.5, &[hit.face]));
        assert!(!bvh.occludes([5.0, 5.0, 10.0], [0.0, 0.0, -1.0], 0.0, 20.0, &[]));

        // Section clip removes foreground z > 1.0 geometry so ray to z = 1.5 no longer hits z = 2.0 top.
        let sec = SectionVolume::half_space(SectionPlane::horizontal(1.0)?);
        let clipped_tris = tessellate_solid_occluders(&model, b_solid, 1e-2, Some(&sec))?;
        let clipped_bvh = Bvh::build(clipped_tris);
        let clipped_hit = clipped_bvh
            .closest_hit([1.0, 1.0, 10.0], [0.0, 0.0, -1.0], 0.0, 20.0)
            .ok_or_else(|| {
                HlrError::InvalidGeometry("expected bottom hit after clip".to_string())
            })?;
        assert!((clipped_hit.t - 10.0).abs() < 1e-12);

        // Build and query a 4,096-triangle SAH BVH grid and verify exact closest hits.
        let mut wall_model = BrepModel::new();
        let dummy_solid = wall_model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let (dummy_face, _) = wall_model
            .faces
            .iter()
            .next()
            .ok_or_else(|| HlrError::InvalidGeometry("missing face".to_string()))?;
        let mut large = Vec::with_capacity(4096);
        for ix in 0..32 {
            for iy in 0..64 {
                let x0 = ix as f64;
                let y0 = iy as f64;
                let z = ((ix + iy) % 7) as f64;
                large.push(BvhTriangle::new(
                    [x0, y0, z],
                    [x0 + 1.0, y0, z],
                    [x0 + 1.0, y0 + 1.0, z],
                    dummy_face,
                    dummy_solid,
                ));
                large.push(BvhTriangle::new(
                    [x0, y0, z],
                    [x0 + 1.0, y0 + 1.0, z],
                    [x0, y0 + 1.0, z],
                    dummy_face,
                    dummy_solid,
                ));
            }
        }
        assert_eq!(large.len(), 4096);
        let large_bvh = Bvh::build(large);
        assert_eq!(large_bvh.triangle_count(), 4096);
        let grid_hit = large_bvh
            .closest_hit([10.5, 20.5, 20.0], [0.0, 0.0, -1.0], 0.0, 40.0)
            .ok_or_else(|| HlrError::InvalidGeometry("expected grid hit".to_string()))?;
        let expected_z = ((10 + 20) % 7) as f64;
        assert!((grid_hit.t - (20.0 - expected_z)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn wall_with_window_hole_tessellates_around_opening() -> Result<(), HlrError> {
        let mut wall_model = BrepModel::new();
        let wall = wall_model.make_box([-1.0, 0.0, -1.25], [2.0, 1.0, 2.5])?;
        let mut win_model = BrepModel::new();
        let window = win_model.make_box([-0.5, -0.5, -0.5], [1.0, 2.0, 1.0])?;
        let (out_model, _) =
            boolean_solids(&wall_model, wall, &win_model, window, BooleanOp::Difference)?;
        let (sid, _) = out_model
            .solids
            .iter()
            .next()
            .ok_or_else(|| HlrError::InvalidGeometry("missing boolean solid".to_string()))?;
        let tris = tessellate_solid_occluders(&out_model, sid, 1e-2, None)?;
        let bvh = Bvh::build(tris);

        // Ray straight through centered window opening at (0, *, 0) along +Y must NOT occlude!
        assert!(!bvh.occludes([0.0, -5.0, 0.0], [0.0, 1.0, 0.0], 0.0, 10.0, &[]));
        // Ray hitting solid wall pillar at (-0.75, *, 0) MUST occlude!
        assert!(bvh.occludes([-0.75, -5.0, 0.0], [0.0, 1.0, 0.0], 0.0, 10.0, &[]));
        Ok(())
    }
}
