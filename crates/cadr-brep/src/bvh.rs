//! Deterministic flat-array 12-bin SAH AABB Bounding Volume Hierarchy over 3D triangles.
//!
//! Shared across B-Rep ray-casting, surface intersection acceleration, assembly interference,
//! and mesh distance queries.

use crate::collision::{
    MIN_CLOSED_MESH_TRIANGLES, RAY_HIT_MIN_T, closest_on_triangle_raw, count_surface_crossings,
    is_inside_winding, winding_of_triangles,
};
use crate::surface::{cross3, dot3, norm_sq3, sub3};

const SAH_BINS: usize = 12;
const LEAF_MAX_TRIS: usize = 4;
const LEAF_FORCE_SPLIT_THRESHOLD: usize = 16;
const EXACT_BARY_EPS: f64 = 1e-12;
/// Determinant magnitude at or below which a ray is parallel to the triangle plane.
const RAY_PARALLEL_ABS_TOL: f64 = 1e-14;
/// Extra node-box padding for parity rays, absorbing the rounding of vertices that lie on the ray.
const PARITY_AABB_PAD: f64 = 1e-12;

/// Axis-aligned 3D bounding box in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhAabb {
    /// Minimum `(x, y, z)` corner.
    pub min: [f64; 3],
    /// Maximum `(x, y, z)` corner.
    pub max: [f64; 3],
}

impl BvhAabb {
    /// Returns an empty inverted bounding box suitable as a union identity.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    /// Constructs a degenerate bounding box containing a single point.
    #[inline]
    #[must_use]
    pub const fn from_point(p: [f64; 3]) -> Self {
        Self { min: p, max: p }
    }

    /// Constructs the tight bounding box enclosing triangle `(v0, v1, v2)`.
    #[inline]
    #[must_use]
    pub fn from_triangle(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> Self {
        Self {
            min: [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ],
            max: [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ],
        }
    }

    /// Constructs the tight bounding box enclosing a slice of 3D points.
    #[must_use]
    pub fn from_points(pts: &[[f64; 3]]) -> Self {
        let mut acc = Self::empty();
        for &p in pts {
            acc = acc.union(Self::from_point(p));
        }
        acc
    }

    /// Returns the smallest bounding box enclosing `self` and `other`.
    #[inline]
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    /// Expands all six faces of this box outward by `pad`.
    #[inline]
    #[must_use]
    pub fn expanded(self, pad: f64) -> Self {
        Self {
            min: [self.min[0] - pad, self.min[1] - pad, self.min[2] - pad],
            max: [self.max[0] + pad, self.max[1] + pad, self.max[2] + pad],
        }
    }

    /// Returns `true` if `self` and `other` overlap or touch.
    #[inline]
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    /// Returns the half surface area `dx*dy + dy*dz + dz*dx` (clamped at zero for empty boxes).
    #[inline]
    #[must_use]
    pub fn half_surface_area(&self) -> f64 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        dx * dy + dy * dz + dz * dx
    }

    /// Returns the squared Euclidean distance from `p` to the closest point in this box (`0.0` if inside).
    #[inline]
    #[must_use]
    pub fn distance_sq_to_point(&self, p: [f64; 3]) -> f64 {
        let mut d2 = 0.0;
        for k in 0..3 {
            if p[k] < self.min[k] {
                let d = self.min[k] - p[k];
                d2 += d * d;
            } else if p[k] > self.max[k] {
                let d = p[k] - self.max[k];
                d2 += d * d;
            }
        }
        d2
    }

    /// Returns the squared gap distance between this box and `other`.
    ///
    /// The gap is measured per axis and is `0.0` on any axis where the extents overlap or
    /// touch, so the result is `0.0` when the boxes overlap or touch.
    #[inline]
    #[must_use]
    pub fn distance_sq(&self, other: &Self) -> f64 {
        let mut d2 = 0.0;
        for k in 0..3 {
            let g = (self.min[k] - other.max[k])
                .max(other.min[k] - self.max[k])
                .max(0.0);
            d2 += g * g;
        }
        d2
    }

    /// Slab ray-AABB intersection test against `[t_min, t_max]`.
    ///
    /// Returns the entry parameter `t_enter >= t_min` when the ray intersects the box.
    #[inline]
    #[must_use]
    pub fn ray_intersect(
        &self,
        origin: [f64; 3],
        inv_dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<f64> {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for k in 0..3 {
            let inv = inv_dir[k];
            if inv.is_infinite() {
                if origin[k] < self.min[k] || origin[k] > self.max[k] {
                    return None;
                }
                continue;
            }
            let a = (self.min[k] - origin[k]) * inv;
            let b = (self.max[k] - origin[k]) * inv;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            if t0 > t1 {
                return None;
            }
        }
        Some(t0)
    }
}

/// Ray-triangle intersection hit returned by [`TriangleBvh::ray_intersect`] and [`TriangleBvh::ray_intersect_all`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhTriangleHit {
    /// Original index of the hit triangle in the input slice.
    pub triangle_index: usize,
    /// Ray parameter `t` at the intersection (`origin + t * dir`).
    pub t: f64,
    /// Barycentric `(u, v)` coordinates on the triangle (`w = 1 - u - v`,
    /// point `= w * v0 + u * v1 + v * v2`).
    pub barycentric: [f64; 2],
}

/// Closest-point query result returned by [`TriangleBvh::point_distance_sq`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhClosestPoint {
    /// Original index of the closest triangle in the input slice.
    pub triangle_index: usize,
    /// Minimum squared Euclidean distance from the query point to the triangle.
    pub distance_sq: f64,
    /// Closest 3D point on the triangle.
    pub point: [f64; 3],
    /// Barycentric `(u, v)` coordinates of `point` on the triangle (`w = 1 - u - v`).
    pub barycentric: [f64; 2],
}

/// Triangle-side culling for filtered ray queries.
///
/// The default [`TriangleBvh::ray_intersect`] is two-sided (`RayCull::None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RayCull {
    /// Hit both sides of every triangle.
    #[default]
    None,
    /// Skip triangles whose geometric normal `(v1 - v0) x (v2 - v0)` points along the ray
    /// direction (the ray sees the back of the triangle).
    Backface,
}

/// How a ray is classified as parallel to a triangle plane (such triangles are never hit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParallelTest {
    /// Parallel when `|det| <= tol`, with `det = e1 . (dir x e2)`. Depends on model units and
    /// ray length.
    Absolute(f64),
    /// Parallel when `|det| <= tol * |e1| * |e2| * |dir|`, a unit-independent test of the
    /// sine of the angle between the ray and the triangle plane.
    Relative(f64),
}

impl Default for ParallelTest {
    /// The absolute `1e-14` test used by [`TriangleBvh::ray_intersect`].
    fn default() -> Self {
        Self::Absolute(RAY_PARALLEL_ABS_TOL)
    }
}

/// Ray-triangle test options for [`TriangleBvh::ray_intersect_filtered`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayOptions {
    /// Side culling applied to every triangle.
    pub cull: RayCull,
    /// Barycentric boundary slack; hits within `bary_eps` outside the triangle edges are accepted.
    ///
    /// Node boxes are padded by the same amount (in model units) during traversal, so a
    /// triangle whose edge lies within the slack of the ray is never pruned before it is tested.
    pub bary_eps: f64,
    /// Parallel-ray classification.
    pub parallel: ParallelTest,
}

impl Default for RayOptions {
    /// Two-sided hits with the same barycentric slack as [`TriangleBvh::ray_intersect`].
    fn default() -> Self {
        Self {
            cull: RayCull::None,
            bary_eps: EXACT_BARY_EPS,
            parallel: ParallelTest::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Prim {
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    centroid: [f64; 3],
    aabb: BvhAabb,
    index: usize,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: BvhAabb,
    right_or_first: u32,
    count: u32,
}

/// Deterministic flat-array 12-bin SAH AABB Bounding Volume Hierarchy over 3D triangles.
#[derive(Debug, Clone)]
pub struct TriangleBvh {
    nodes: Vec<BvhNode>,
    prims: Vec<Prim>,
}

impl TriangleBvh {
    /// Builds a deterministic SAH BVH over `triangles`.
    #[must_use]
    pub fn build(triangles: &[[[f64; 3]; 3]]) -> Self {
        let mut prims: Vec<Prim> = triangles
            .iter()
            .enumerate()
            .map(|(index, &[v0, v1, v2])| Prim {
                v0,
                v1,
                v2,
                centroid: [
                    (v0[0] + v1[0] + v2[0]) / 3.0,
                    (v0[1] + v1[1] + v2[1]) / 3.0,
                    (v0[2] + v1[2] + v2[2]) / 3.0,
                ],
                aabb: BvhAabb::from_triangle(v0, v1, v2),
                index,
            })
            .collect();

        if prims.is_empty() {
            return Self {
                nodes: Vec::new(),
                prims,
            };
        }

        let mut nodes = Vec::with_capacity(prims.len().saturating_mul(2));
        build_recursive(&mut prims, 0, &mut nodes);
        Self { nodes, prims }
    }

    /// Builds a deterministic SAH BVH from an indexed triangle mesh `(positions, triangles)`.
    #[must_use]
    pub fn from_mesh(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> Self {
        let tris: Vec<[[f64; 3]; 3]> = triangles
            .iter()
            .filter_map(|&[ia, ib, ic]| {
                Some([
                    *positions.get(ia)?,
                    *positions.get(ib)?,
                    *positions.get(ic)?,
                ])
            })
            .collect();
        Self::build(&tris)
    }

    /// Returns the number of indexed triangles.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.prims.len()
    }

    /// Returns `true` if the BVH contains no triangles.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }

    /// Returns the root world-space bounding box, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn root_aabb(&self) -> Option<BvhAabb> {
        self.nodes.first().map(|n| n.aabb)
    }

    /// Traces ray `origin + t * dir` over `[t_min, t_max]` and returns the closest hit.
    ///
    /// Equal-`t` ties resolve to the lowest triangle index.
    #[must_use]
    pub fn ray_intersect(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<BvhTriangleHit> {
        self.ray_core(origin, dir, t_min, t_max, RayOptions::default(), &|_| true)
    }

    /// Like [`Self::ray_intersect`], but skips every triangle for which `filter(triangle_index)`
    /// returns `false` and applies `options` (side culling, barycentric slack).
    ///
    /// Equal-`t` ties resolve to the lowest triangle index. Use this for visibility allow/deny
    /// lists and for backface-culled picking.
    #[must_use]
    pub fn ray_intersect_filtered(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        options: RayOptions,
        filter: impl Fn(usize) -> bool,
    ) -> Option<BvhTriangleHit> {
        self.ray_core(origin, dir, t_min, t_max, options, &filter)
    }

    /// Returns `true` as soon as any triangle passing `filter` is hit by ray `origin + t * dir`
    /// with `t` in `[t_min, t_max]`.
    ///
    /// Answers exactly `ray_intersect_filtered(..).is_some()` (same interval, per-triangle test,
    /// `options` and `bary_eps` box padding) but stops at the first accepted hit and visits
    /// nodes without distance ordering. Use it for shadow rays and ambient-occlusion sampling,
    /// where only "blocked or not" matters. It returns a `bool`, so there is no hit ordering or
    /// equal-`t` tie rule.
    #[must_use]
    pub fn ray_occluded<F: Fn(usize) -> bool>(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        options: RayOptions,
        filter: F,
    ) -> bool {
        // Separate loop from `ray_core`: that routine shrinks its interval and orders children
        // by entry distance, and its results must stay untouched. Here the interval is fixed.
        if self.nodes.is_empty()
            || !is_finite3(origin)
            || !is_finite3(dir)
            || t_min > t_max
            || norm_sq3(dir) == 0.0
        {
            return false;
        }

        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        let pad = options.bary_eps.max(0.0);
        let mut stack = TraversalStack::new(0);

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if node
                .aabb
                .expanded(pad)
                .ray_intersect(origin, inv_dir, t_min, t_max)
                .is_none()
            {
                continue;
            }
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if filter(prim.index)
                        && moller_trumbore_cull(origin, dir, prim, t_min, t_max, options).is_some()
                    {
                        return true;
                    }
                }
            } else {
                stack.push(node.right_or_first as usize);
                stack.push(node_idx + 1);
            }
        }
        false
    }

    /// Tests whether `point` lies inside the closed triangle mesh by ray-crossing parity.
    ///
    /// Casts one ray from `point` along `ray_dir` through the BVH and checks for an odd number
    /// of surface crossings (hits with `t > 1e-12`; hits whose `t` agree within a relative `1e-9`
    /// are one crossing, so a ray through a shared edge or vertex counts once). Semantics match
    /// [`crate::collision::point_inside_closed_mesh`]: use
    /// [`crate::collision::DEFAULT_RAY_DIR`] unless that direction grazes mesh edges, and
    /// meshes with fewer than four triangles return `false`.
    #[must_use]
    pub fn point_inside_closed(&self, point: [f64; 3], ray_dir: [f64; 3]) -> bool {
        if self.prims.len() < MIN_CLOSED_MESH_TRIANGLES {
            return false;
        }
        let hits = self.ray_intersect_all(
            point,
            ray_dir,
            RAY_HIT_MIN_T,
            f64::INFINITY,
            0.0,
            PARITY_AABB_PAD,
        );
        let mut ts: Vec<f64> = hits
            .iter()
            .map(|h| h.t)
            .filter(|&t| t > RAY_HIT_MIN_T)
            .collect();
        count_surface_crossings(&mut ts) % 2 == 1
    }

    /// Generalized winding number of `point` over the triangles held by this BVH.
    ///
    /// Same value (up to floating-point summation order, since the BVH reorders triangles) and
    /// on-surface conventions as [`crate::collision::winding_number`], including [`crate::collision::WINDING_ON_VERTEX`] when `point` is on a vertex. It is an
    /// exact sum over every triangle, so the cost is `O(n)`: the hierarchy does not prune it.
    /// Triangles that [`Self::from_mesh`] dropped for invalid indices do not contribute.
    #[must_use]
    pub fn winding_number(&self, point: [f64; 3]) -> f64 {
        winding_of_triangles(
            point,
            self.prims.iter().map(|prim| [prim.v0, prim.v1, prim.v2]),
        )
    }

    /// Tests whether `point` lies inside by winding number (`|w| > 0.5`), tolerating grazing
    /// rays and small cracks.
    ///
    /// Same semantics as [`crate::collision::point_inside_by_winding`]; cost is `O(n)`, see
    /// [`Self::winding_number`].
    #[must_use]
    pub fn point_inside_by_winding(&self, point: [f64; 3]) -> bool {
        is_inside_winding(self.winding_number(point))
    }

    fn ray_core(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        options: RayOptions,
        filter: &impl Fn(usize) -> bool,
    ) -> Option<BvhTriangleHit> {
        if self.nodes.is_empty()
            || !is_finite3(origin)
            || !is_finite3(dir)
            || t_min > t_max
            || norm_sq3(dir) == 0.0
        {
            return None;
        }

        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        // Pad boxes by the barycentric slack so traversal never prunes a triangle that the
        // slackened triangle test would accept.
        let pad = options.bary_eps.max(0.0);
        self.nodes[0]
            .aabb
            .expanded(pad)
            .ray_intersect(origin, inv_dir, t_min, t_max)?;

        let mut best_t = t_max;
        let mut best_hit: Option<BvhTriangleHit> = None;
        let mut stack = TraversalStack::new(0);

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if node
                .aabb
                .expanded(pad)
                .ray_intersect(origin, inv_dir, t_min, best_t)
                .is_none()
            {
                continue;
            }
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if !filter(prim.index) {
                        continue;
                    }
                    if let Some((t, bary)) =
                        moller_trumbore_cull(origin, dir, prim, t_min, best_t, options)
                    {
                        let better = match best_hit {
                            None => true,
                            Some(prev) => {
                                t < prev.t || (t == prev.t && prim.index < prev.triangle_index)
                            }
                        };
                        if better {
                            best_t = t;
                            best_hit = Some(BvhTriangleHit {
                                triangle_index: prim.index,
                                t,
                                barycentric: bary,
                            });
                        }
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                let tl = self.nodes[left]
                    .aabb
                    .expanded(pad)
                    .ray_intersect(origin, inv_dir, t_min, best_t);
                let tr = self.nodes[right]
                    .aabb
                    .expanded(pad)
                    .ray_intersect(origin, inv_dir, t_min, best_t);
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        if a <= b {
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

    /// Traces ray `origin + t * dir` over `[t_min, t_max]` and returns all intersecting triangles
    /// sorted deterministically by `triangle_index`.
    ///
    /// `bary_eps` widens the barycentric boundary acceptance (use `0.0` or `1e-12` for exact hits,
    /// or `1e-3` for seam-tolerant Newton seeding), and `aabb_pad` expands node AABBs during traversal.
    #[must_use]
    pub fn ray_intersect_all(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
        bary_eps: f64,
        aabb_pad: f64,
    ) -> Vec<BvhTriangleHit> {
        let mut hits = Vec::new();
        if self.nodes.is_empty()
            || !is_finite3(origin)
            || !is_finite3(dir)
            || t_min > t_max
            || norm_sq3(dir) == 0.0
        {
            return hits;
        }

        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        if self.nodes[0]
            .aabb
            .expanded(aabb_pad)
            .ray_intersect(origin, inv_dir, t_min, t_max)
            .is_none()
        {
            return hits;
        }

        let mut stack = TraversalStack::new(0);
        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if let Some((t, bary)) =
                        moller_trumbore(origin, dir, prim, t_min, t_max, bary_eps)
                    {
                        hits.push(BvhTriangleHit {
                            triangle_index: prim.index,
                            t,
                            barycentric: bary,
                        });
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                if self.nodes[left]
                    .aabb
                    .expanded(aabb_pad)
                    .ray_intersect(origin, inv_dir, t_min, t_max)
                    .is_some()
                {
                    stack.push(left);
                }
                if self.nodes[right]
                    .aabb
                    .expanded(aabb_pad)
                    .ray_intersect(origin, inv_dir, t_min, t_max)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }

        hits.sort_by_key(|h| h.triangle_index);
        hits
    }

    /// Computes the exact minimum squared Euclidean distance from `point` to the indexed triangles.
    ///
    /// Equal-distance ties resolve to the lowest triangle index.
    #[must_use]
    pub fn point_distance_sq(&self, point: [f64; 3]) -> Option<BvhClosestPoint> {
        self.closest_core(point, f64::INFINITY, &|_| true)
    }

    /// Closest triangle to `point` within squared distance `max_dist_sq` (inclusive).
    ///
    /// Nodes farther than `max_dist_sq` are pruned. Returns `None` when no triangle lies within
    /// the cutoff, when `max_dist_sq` is negative or NaN, or when `point` is non-finite.
    /// Equal-distance ties resolve to the lowest triangle index.
    #[must_use]
    pub fn point_distance_sq_within(
        &self,
        point: [f64; 3],
        max_dist_sq: f64,
    ) -> Option<BvhClosestPoint> {
        self.closest_core(point, max_dist_sq, &|_| true)
    }

    /// Closest triangle to `point` within squared distance `max_dist_sq` (inclusive), skipping
    /// every triangle for which `filter(triangle_index)` returns `false`.
    ///
    /// Pass `f64::INFINITY` for no cutoff. Returns `None` when no accepted triangle lies within
    /// the cutoff. Equal-distance ties resolve to the lowest accepted triangle index. Use this
    /// for visibility allow/deny lists.
    #[must_use]
    pub fn point_distance_sq_filtered(
        &self,
        point: [f64; 3],
        max_dist_sq: f64,
        filter: impl Fn(usize) -> bool,
    ) -> Option<BvhClosestPoint> {
        self.closest_core(point, max_dist_sq, &filter)
    }

    fn closest_core(
        &self,
        point: [f64; 3],
        max_dist_sq: f64,
        filter: &impl Fn(usize) -> bool,
    ) -> Option<BvhClosestPoint> {
        if self.nodes.is_empty() || !is_finite3(point) || max_dist_sq.is_nan() || max_dist_sq < 0.0
        {
            return None;
        }

        let mut best_d2 = max_dist_sq;
        let mut best: Option<BvhClosestPoint> = None;
        let mut stack = TraversalStack::new(0);

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if node.aabb.distance_sq_to_point(point) > best_d2 {
                continue;
            }
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if !filter(prim.index) {
                        continue;
                    }
                    let (closest_pt, bary) =
                        closest_on_triangle_raw(point, prim.v0, prim.v1, prim.v2);
                    let d2 = norm_sq3(sub3(point, closest_pt));
                    let better = match best {
                        None => d2.is_nan() || d2 <= max_dist_sq,
                        Some(prev) => {
                            d2 < prev.distance_sq
                                || (d2 == prev.distance_sq && prim.index < prev.triangle_index)
                        }
                    };
                    if better {
                        best_d2 = d2;
                        best = Some(BvhClosestPoint {
                            triangle_index: prim.index,
                            distance_sq: d2,
                            point: closest_pt,
                            barycentric: bary,
                        });
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                let dl = self.nodes[left].aabb.distance_sq_to_point(point);
                let dr = self.nodes[right].aabb.distance_sq_to_point(point);
                // Push farther child first so closer child is visited first for tighter pruning.
                if dl <= dr {
                    if dr <= best_d2 {
                        stack.push(right);
                    }
                    if dl <= best_d2 {
                        stack.push(left);
                    }
                } else {
                    if dl <= best_d2 {
                        stack.push(left);
                    }
                    if dr <= best_d2 {
                        stack.push(right);
                    }
                }
            }
        }
        best
    }

    /// Returns the sorted original indices of all triangles whose AABBs overlap `query`.
    ///
    /// Allocates a new `Vec` per call; use [`Self::aabb_query_into`] to reuse a buffer.
    #[must_use]
    pub fn aabb_query(&self, query: &BvhAabb) -> Vec<usize> {
        let mut out = Vec::new();
        self.aabb_query_into(query, &mut out);
        out
    }

    /// Writes the ascending original indices of all triangles whose AABBs overlap `query`
    /// into `out`.
    ///
    /// `out` is cleared first and its capacity is reused, so repeated queries with one buffer
    /// avoid per-call allocation. The result equals [`Self::aabb_query`].
    pub fn aabb_query_into(&self, query: &BvhAabb, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() || !self.nodes[0].aabb.overlaps(query) {
            return;
        }

        let mut stack = TraversalStack::new(0);
        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            if !node.aabb.overlaps(query) {
                continue;
            }
            if node.count > 0 {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                for prim in &self.prims[start..end] {
                    if prim.aabb.overlaps(query) {
                        out.push(prim.index);
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.right_or_first as usize;
                if self.nodes[left].aabb.overlaps(query) {
                    stack.push(left);
                }
                if self.nodes[right].aabb.overlaps(query) {
                    stack.push(right);
                }
            }
        }

        out.sort_unstable();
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
    fn push(&mut self, value: usize) {
        if self.len < self.inline.len() {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            self.spill.push(value);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if let Some(v) = self.spill.pop() {
            return Some(v);
        }
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.inline[self.len])
    }
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn build_recursive(prims: &mut [Prim], first: usize, nodes: &mut Vec<BvhNode>) -> usize {
    let node_idx = nodes.len();
    let mut node_aabb = BvhAabb::empty();
    let mut cent_aabb = BvhAabb::empty();
    for p in prims.iter() {
        node_aabb = node_aabb.union(p.aabb);
        cent_aabb = cent_aabb.union(BvhAabb::from_point(p.centroid));
    }

    let count = prims.len();
    nodes.push(BvhNode {
        aabb: node_aabb,
        right_or_first: first as u32,
        count: count as u32,
    });

    if count <= LEAF_MAX_TRIS {
        return node_idx;
    }

    let parent_area = node_aabb.half_surface_area();
    let leaf_cost = count as f64;
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;
    let mut found_sah = false;

    if parent_area > 0.0 {
        for axis in 0..3 {
            let cmin = cent_aabb.min[axis];
            let cmax = cent_aabb.max[axis];
            let extent = cmax - cmin;
            if extent <= 1e-12 {
                continue;
            }
            let scale = (SAH_BINS as f64) / extent;
            let mut bin_bounds = [BvhAabb::empty(); SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            for p in prims.iter() {
                let raw = ((p.centroid[axis] - cmin) * scale) as usize;
                let b = raw.min(SAH_BINS - 1);
                bin_counts[b] += 1;
                bin_bounds[b] = bin_bounds[b].union(p.aabb);
            }

            let mut left_area = [0.0_f64; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut acc_box = BvhAabb::empty();
            let mut acc_cnt = 0usize;
            for i in 0..(SAH_BINS - 1) {
                acc_box = acc_box.union(bin_bounds[i]);
                acc_cnt += bin_counts[i];
                left_area[i] = acc_box.half_surface_area();
                left_count[i] = acc_cnt;
            }

            let mut right_box = BvhAabb::empty();
            let mut right_cnt = 0usize;
            for i in (1..SAH_BINS).rev() {
                right_box = right_box.union(bin_bounds[i]);
                right_cnt += bin_counts[i];
                let lc = left_count[i - 1];
                if lc == 0 || right_cnt == 0 {
                    continue;
                }
                let cost = 1.0
                    + (left_area[i - 1] * (lc as f64)
                        + right_box.half_surface_area() * (right_cnt as f64))
                        / parent_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = cmin + (i as f64) * (extent / (SAH_BINS as f64));
                    found_sah = true;
                }
            }
        }
    }

    let mid = if found_sah && (best_cost < leaf_cost || count > LEAF_FORCE_SPLIT_THRESHOLD) {
        let split_idx = partition_in_place(prims, |p| p.centroid[best_axis] < best_split_pos);
        if split_idx == 0 || split_idx == count {
            count / 2
        } else {
            split_idx
        }
    } else if count > LEAF_FORCE_SPLIT_THRESHOLD {
        // Fallback: split along longest centroid axis at median.
        let extents = [
            cent_aabb.max[0] - cent_aabb.min[0],
            cent_aabb.max[1] - cent_aabb.min[1],
            cent_aabb.max[2] - cent_aabb.min[2],
        ];
        let axis = if extents[1] > extents[0] && extents[1] >= extents[2] {
            1
        } else if extents[2] > extents[0] && extents[2] > extents[1] {
            2
        } else {
            0
        };
        let half = count / 2;
        prims.select_nth_unstable_by(half, |a, b| {
            a.centroid[axis]
                .total_cmp(&b.centroid[axis])
                .then_with(|| a.index.cmp(&b.index))
        });
        half
    } else {
        return node_idx;
    };

    let (left_slice, right_slice) = prims.split_at_mut(mid);
    let _left_idx = build_recursive(left_slice, first, nodes);
    let right_idx = build_recursive(right_slice, first + mid, nodes);

    nodes[node_idx].right_or_first = right_idx as u32;
    nodes[node_idx].count = 0;
    node_idx
}

fn partition_in_place<T, F: Fn(&T) -> bool>(slice: &mut [T], pred: F) -> usize {
    let mut i = 0usize;
    for j in 0..slice.len() {
        if pred(&slice[j]) {
            slice.swap(i, j);
            i += 1;
        }
    }
    i
}

#[inline]
fn moller_trumbore(
    origin: [f64; 3],
    dir: [f64; 3],
    prim: &Prim,
    t_min: f64,
    t_max: f64,
    bary_eps: f64,
) -> Option<(f64, [f64; 2])> {
    let options = RayOptions {
        bary_eps,
        ..RayOptions::default()
    };
    moller_trumbore_cull(origin, dir, prim, t_min, t_max, options)
}

#[inline]
fn moller_trumbore_cull(
    origin: [f64; 3],
    dir: [f64; 3],
    prim: &Prim,
    t_min: f64,
    t_max: f64,
    options: RayOptions,
) -> Option<(f64, [f64; 2])> {
    let RayOptions {
        cull,
        bary_eps,
        parallel,
    } = options;
    let e1 = sub3(prim.v1, prim.v0);
    let e2 = sub3(prim.v2, prim.v0);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    let is_parallel = match parallel {
        ParallelTest::Absolute(tol) => det.abs() <= tol,
        ParallelTest::Relative(tol) => {
            let scale = (norm_sq3(e1) * norm_sq3(e2) * norm_sq3(dir)).sqrt();
            scale == 0.0 || det.abs() <= tol * scale
        }
    };
    if is_parallel {
        return None;
    }
    // det > 0 means dir opposes the geometric normal (front face); det < 0 is a back face.
    if cull == RayCull::Backface && det < 0.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(origin, prim.v0);
    let u = dot3(tvec, pvec) * inv_det;
    if u < -bary_eps || u > 1.0 + bary_eps {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < -bary_eps || u + v > 1.0 + bary_eps {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t < t_min || t > t_max {
        return None;
    }
    Some((t, [u, v]))
}

#[cfg(test)]
mod tests;
