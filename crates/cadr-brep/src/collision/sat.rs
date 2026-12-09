//! Separating-axis overlap tests for oriented boxes and triangle-box pairs.

use crate::surface::{add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

use super::closest::closest_on_triangle_raw;

/// Squared length at or below which a cross-product axis is treated as parallel and skipped.
const EPS_PARALLEL: f64 = 1e-18;
/// Slack on the box half-extents when testing whether a corner lies inside the other box.
const CORNER_INSIDE_TOL: f64 = 1e-9;
/// Slack on the box bounds used while clipping an edge against the other box.
const CLIP_BOUND_TOL: f64 = 1e-12;
/// Edge-direction components at or below this magnitude count as parallel to a clip slab.
const CLIP_PARALLEL_TOL: f64 = 1e-15;
/// Triangle normals shorter than this are skipped as separating-axis candidates.
const TRI_NORMAL_MIN_LEN: f64 = 1e-12;

/// Corner index pairs of the 12 edges of a box, matching the order of [`Obb::corners`].
const BOX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Oriented bounding box in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obb {
    /// Box center.
    pub center: [f64; 3],
    /// Orthonormal local axes in world coordinates.
    pub axes: [[f64; 3]; 3],
    /// Half-extents along each local axis (`>= 0.0`).
    pub half_extents: [f64; 3],
}

impl Obb {
    /// Builds an axis-aligned box from its `min` and `max` corners.
    #[must_use]
    pub fn from_aabb(min: [f64; 3], max: [f64; 3]) -> Self {
        Self {
            center: [
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            ],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            half_extents: [
                (0.5 * (max[0] - min[0])).max(0.0),
                (0.5 * (max[1] - min[1])).max(0.0),
                (0.5 * (max[2] - min[2])).max(0.0),
            ],
        }
    }

    /// Returns the 8 corner vertices in world coordinates.
    #[must_use]
    pub fn corners(&self) -> [[f64; 3]; 8] {
        let mut out = [[0.0; 3]; 8];
        let mut idx = 0_usize;
        for sx in [-self.half_extents[0], self.half_extents[0]] {
            for sy in [-self.half_extents[1], self.half_extents[1]] {
                for sz in [-self.half_extents[2], self.half_extents[2]] {
                    out[idx] = [
                        self.center[0]
                            + self.axes[0][0] * sx
                            + self.axes[1][0] * sy
                            + self.axes[2][0] * sz,
                        self.center[1]
                            + self.axes[0][1] * sx
                            + self.axes[1][1] * sy
                            + self.axes[2][1] * sz,
                        self.center[2]
                            + self.axes[0][2] * sx
                            + self.axes[1][2] * sy
                            + self.axes[2][2] * sz,
                    ];
                    idx += 1;
                }
            }
        }
        out
    }

    /// Returns the closest point on or inside the box to world point `p`.
    #[must_use]
    pub fn closest_point(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [
            p[0] - self.center[0],
            p[1] - self.center[1],
            p[2] - self.center[2],
        ];
        let mut q = self.center;
        for k in 0..3 {
            let dist = dot3(d, self.axes[k]).clamp(-self.half_extents[k], self.half_extents[k]);
            q[0] += dist * self.axes[k][0];
            q[1] += dist * self.axes[k][1];
            q[2] += dist * self.axes[k][2];
        }
        q
    }

    /// Expresses world point `p` in the box-local frame (origin at the center, box axes).
    #[must_use]
    pub fn to_local(&self, p: [f64; 3]) -> [f64; 3] {
        let d = sub3(p, self.center);
        [
            dot3(d, self.axes[0]),
            dot3(d, self.axes[1]),
            dot3(d, self.axes[2]),
        ]
    }

    /// Converts box-local point `q` back to world coordinates.
    #[must_use]
    pub fn from_local(&self, q: [f64; 3]) -> [f64; 3] {
        add3(
            self.center,
            add3(
                add3(scale3(self.axes[0], q[0]), scale3(self.axes[1], q[1])),
                scale3(self.axes[2], q[2]),
            ),
        )
    }

    /// Maps a box-local direction to world coordinates (no translation).
    fn dir_from_local(&self, q: [f64; 3]) -> [f64; 3] {
        add3(
            add3(scale3(self.axes[0], q[0]), scale3(self.axes[1], q[1])),
            scale3(self.axes[2], q[2]),
        )
    }
}

/// Overlap of two oriented boxes found by the 15-axis separating-axis test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbOverlap {
    /// Minimum penetration depth over all candidate axes (`>= 0.0`).
    pub depth: f64,
    /// Unit axis of minimum penetration, oriented from the first box toward the second.
    pub axis: [f64; 3],
    /// Representative overlap point: the mean of the clipped corner and edge points.
    pub point: [f64; 3],
}

/// Overlap of a triangle with an oriented box found by the 13-axis separating-axis test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SatOverlap {
    /// Minimum penetration depth over all candidate axes (`>= 0.0`).
    pub depth: f64,
    /// Unit axis of minimum penetration in world coordinates. Its sign is not oriented toward
    /// either shape.
    pub axis: [f64; 3],
    /// Midpoint, in world coordinates, between the triangle centroid clamped into the box and
    /// that point's closest point on the triangle.
    pub point: [f64; 3],
}

/// Midpoint of two points.
#[inline]
pub(super) fn midpoint3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

/// Mean of a point set, or the origin when empty.
pub(super) fn average_points(pts: &[[f64; 3]]) -> [f64; 3] {
    if pts.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0; 3];
    for p in pts {
        sum = add3(sum, *p);
    }
    scale3(sum, 1.0 / (pts.len() as f64))
}

/// Tests two oriented boxes for overlap with the 15-axis separating-axis theorem.
///
/// Returns `None` when any axis separates the boxes. Otherwise returns the smallest
/// penetration over all non-separating axes with that axis, oriented from `a` toward
/// `b`, and a representative overlap point.
#[must_use]
pub fn obb_obb_overlap(a: &Obb, b: &Obb) -> Option<ObbOverlap> {
    let delta = sub3(b.center, a.center);
    let mut axes: [[f64; 3]; 15] = [[0.0; 3]; 15];
    let mut count = 0_usize;

    for ax in a.axes {
        axes[count] = ax;
        count += 1;
    }
    for ax in b.axes {
        axes[count] = ax;
        count += 1;
    }
    for ai in a.axes {
        for bj in b.axes {
            let c = cross3(ai, bj);
            let n2 = norm_sq3(c);
            if n2 > EPS_PARALLEL {
                let inv = 1.0 / n2.sqrt();
                axes[count] = scale3(c, inv);
                count += 1;
            }
        }
    }

    let mut max_sep = f64::NEG_INFINITY;
    let mut min_pen = f64::INFINITY;
    let mut min_axis = axes[0];

    for &axis in &axes[..count] {
        let dist_proj = dot3(delta, axis).abs();
        let ra = a.half_extents[0] * dot3(a.axes[0], axis).abs()
            + a.half_extents[1] * dot3(a.axes[1], axis).abs()
            + a.half_extents[2] * dot3(a.axes[2], axis).abs();
        let rb = b.half_extents[0] * dot3(b.axes[0], axis).abs()
            + b.half_extents[1] * dot3(b.axes[1], axis).abs()
            + b.half_extents[2] * dot3(b.axes[2], axis).abs();
        let sep = dist_proj - (ra + rb);
        if sep > 0.0 {
            max_sep = max_sep.max(sep);
        } else if -sep < min_pen {
            min_pen = -sep;
            min_axis = axis;
        }
    }

    if max_sep > 0.0 {
        return None;
    }
    if dot3(delta, min_axis) < 0.0 {
        min_axis = scale3(min_axis, -1.0);
    }
    Some(ObbOverlap {
        depth: min_pen.max(0.0),
        axis: min_axis,
        point: obb_overlap_midpoint(a, b),
    })
}

/// Mean of the corners of each box that lie inside the other and of each box edge clipped
/// against the other; falls back to the midpoint of the mutual closest points.
fn obb_overlap_midpoint(a: &Obb, b: &Obb) -> [f64; 3] {
    let mut pts = Vec::with_capacity(32);
    collect_obb_clipped_points(a, b, &mut pts);
    collect_obb_clipped_points(b, a, &mut pts);
    if pts.is_empty() {
        return midpoint3(a.closest_point(b.center), b.closest_point(a.center));
    }
    average_points(&pts)
}

/// Appends the corners of `src` inside `target` and the edges of `src` clipped to `target`.
fn collect_obb_clipped_points(src: &Obb, target: &Obb, out: &mut Vec<[f64; 3]>) {
    let corners = src.corners();
    let local_corners: [[f64; 3]; 8] = std::array::from_fn(|i| target.to_local(corners[i]));
    for lc in local_corners {
        if lc[0].abs() <= target.half_extents[0] + CORNER_INSIDE_TOL
            && lc[1].abs() <= target.half_extents[1] + CORNER_INSIDE_TOL
            && lc[2].abs() <= target.half_extents[2] + CORNER_INSIDE_TOL
        {
            out.push(target.from_local(lc));
        }
    }
    for (i0, i1) in BOX_EDGES {
        if let Some((q0, q1)) =
            clip_segment_aabb(local_corners[i0], local_corners[i1], target.half_extents)
        {
            out.push(target.from_local(q0));
            out.push(target.from_local(q1));
        }
    }
}

/// Clips segment `p0`-`p1` against the origin-centered box with the given half-extents.
fn clip_segment_aabb(
    p0: [f64; 3],
    p1: [f64; 3],
    half_extents: [f64; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let d = sub3(p1, p0);
    for k in 0..3 {
        let min_b = -half_extents[k] - CLIP_BOUND_TOL;
        let max_b = half_extents[k] + CLIP_BOUND_TOL;
        if d[k].abs() <= CLIP_PARALLEL_TOL {
            if p0[k] < min_b || p0[k] > max_b {
                return None;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut enter = (min_b - p0[k]) * inv;
            let mut exit = (max_b - p0[k]) * inv;
            if enter > exit {
                std::mem::swap(&mut enter, &mut exit);
            }
            t0 = t0.max(enter);
            t1 = t1.min(exit);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((add3(p0, scale3(d, t0)), add3(p0, scale3(d, t1))))
}

/// Tests a triangle against an oriented box with the 13-axis separating-axis theorem.
///
/// Returns `None` when an axis separates them. The triangle is moved into the box-local
/// frame, so touching configurations (zero penetration) count as overlapping.
#[must_use]
pub fn triangle_obb_overlap(tri: &[[f64; 3]; 3], obb: &Obb) -> Option<SatOverlap> {
    let local_tri = [
        obb.to_local(tri[0]),
        obb.to_local(tri[1]),
        obb.to_local(tri[2]),
    ];
    let (depth, local_axis, local_pt) = tri_local_aabb_sat(local_tri, obb.half_extents)?;
    Some(SatOverlap {
        depth,
        axis: obb.dir_from_local(local_axis),
        point: obb.from_local(local_pt),
    })
}

/// Running minimum of penetration over candidate axes (box-local frame).
struct MinPen {
    depth: f64,
    axis: [f64; 3],
}

impl MinPen {
    /// Records `pen` along `axis` when it is the smallest seen so far.
    fn update(&mut self, pen: f64, axis: [f64; 3]) {
        if pen < self.depth {
            self.depth = pen;
            self.axis = axis;
        }
    }
}

/// SAT of a box-local triangle against the origin-centered box with half-extents `h`.
///
/// Returns `(depth, local axis, local contact point)`.
fn tri_local_aabb_sat(tri: [[f64; 3]; 3], h: [f64; 3]) -> Option<(f64, [f64; 3], [f64; 3])> {
    let [v0, v1, v2] = tri;
    let e0 = sub3(v1, v0);
    let e1 = sub3(v2, v1);
    let e2 = sub3(v0, v2);
    let mut min = MinPen {
        depth: f64::INFINITY,
        axis: [0.0, 0.0, 1.0],
    };

    // 9 edge x cardinal-axis cross tests.
    let cardinals = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for edge in [e0, e1, e2] {
        for axis_c in cardinals {
            let raw = cross3(edge, axis_c);
            let n2 = norm_sq3(raw);
            if n2 <= EPS_PARALLEL {
                continue;
            }
            let axis = scale3(raw, 1.0 / n2.sqrt());
            let p0 = dot3(v0, axis);
            let p1 = dot3(v1, axis);
            let p2 = dot3(v2, axis);
            let t_min = p0.min(p1).min(p2);
            let t_max = p0.max(p1).max(p2);
            let r = h[0] * axis[0].abs() + h[1] * axis[1].abs() + h[2] * axis[2].abs();
            let pen = (r - t_min).min(t_max + r);
            if pen < 0.0 {
                return None;
            }
            min.update(pen, axis);
        }
    }

    // 3 box face normals.
    for k in 0..3 {
        let t_min = v0[k].min(v1[k]).min(v2[k]);
        let t_max = v0[k].max(v1[k]).max(v2[k]);
        let pen = (h[k] - t_min).min(t_max + h[k]);
        if pen < 0.0 {
            return None;
        }
        min.update(pen, cardinals[k]);
    }

    // 1 triangle plane normal.
    let tri_n = cross3(e0, e1);
    let tri_n_len = norm3(tri_n);
    if tri_n_len > TRI_NORMAL_MIN_LEN {
        let unit_n = scale3(tri_n, 1.0 / tri_n_len);
        let d = dot3(unit_n, v0);
        let r = h[0] * unit_n[0].abs() + h[1] * unit_n[1].abs() + h[2] * unit_n[2].abs();
        let pen = r - d.abs();
        if pen < 0.0 {
            return None;
        }
        min.update(pen, unit_n);
    }

    let tri_center = scale3(add3(add3(v0, v1), v2), 1.0 / 3.0);
    let clamped = [
        tri_center[0].clamp(-h[0], h[0]),
        tri_center[1].clamp(-h[1], h[1]),
        tri_center[2].clamp(-h[2], h[2]),
    ];
    let (closest_tri, _) = closest_on_triangle_raw(clamped, v0, v1, v2);
    Some((
        min.depth.max(0.0),
        min.axis,
        midpoint3(clamped, closest_tri),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotation about +z by `angle` radians.
    fn rot_z(angle: f64) -> [[f64; 3]; 3] {
        let (s, c) = angle.sin_cos();
        [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
    }

    fn aabb_box(center: [f64; 3], half: [f64; 3]) -> Obb {
        Obb::from_aabb(sub3(center, half), add3(center, half))
    }

    fn rotated_box(center: [f64; 3], half: [f64; 3], angle: f64) -> Obb {
        Obb {
            center,
            axes: rot_z(angle),
            half_extents: half,
        }
    }

    /// World AABB of an OBB, used to show broad-phase boxes can overlap while SAT separates.
    fn world_aabb(o: &Obb) -> ([f64; 3], [f64; 3]) {
        let mut min = [0.0; 3];
        let mut max = [0.0; 3];
        for k in 0..3 {
            let ext = o.half_extents[0] * o.axes[0][k].abs()
                + o.half_extents[1] * o.axes[1][k].abs()
                + o.half_extents[2] * o.axes[2][k].abs();
            min[k] = o.center[k] - ext;
            max[k] = o.center[k] + ext;
        }
        (min, max)
    }

    fn aabbs_overlap(a: &Obb, b: &Obb) -> bool {
        let (amin, amax) = world_aabb(a);
        let (bmin, bmax) = world_aabb(b);
        (0..3).all(|k| amin[k] <= bmax[k] && bmin[k] <= amax[k])
    }

    #[test]
    fn obb_separated() {
        let a = aabb_box([0.0; 3], [1.0; 3]);
        let b = aabb_box([3.0, 0.0, 0.0], [1.0; 3]);
        assert!(obb_obb_overlap(&a, &b).is_none());
    }

    #[test]
    fn obb_face_overlap_depth_axis_point() {
        let a = aabb_box([0.0; 3], [1.0; 3]);
        let b = aabb_box([1.5, 0.0, 0.0], [1.0; 3]);
        let hit = obb_obb_overlap(&a, &b);
        assert!(hit.is_some());
        let Some(hit) = hit else { return };
        assert!((hit.depth - 0.5).abs() < 1e-12);
        assert!((hit.axis[0] - 1.0).abs() < 1e-12);
        assert!((hit.point[0] - 0.75).abs() < 1e-9);
    }

    #[test]
    fn obb_edge_edge_contact() {
        // A cube rotated 45 degrees about z pokes an edge into an axis-aligned cube.
        let a = aabb_box([0.0; 3], [1.0; 3]);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let b = Obb {
            center: [1.0 + s * 2.0 - 0.1, 0.0, 0.0],
            axes: [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]],
            half_extents: [1.0; 3],
        };
        let hit = obb_obb_overlap(&a, &b);
        assert!(hit.is_some());
        let Some(hit) = hit else { return };
        assert!(hit.depth > 0.0 && hit.depth < 0.2);
    }

    #[test]
    fn obb_rotated_45_aabbs_overlap_but_sat_separates() {
        let s = std::f64::consts::FRAC_PI_4;
        let half = [2.0, 0.1, 0.1];
        let a = rotated_box([0.0; 3], half, s);
        // Parallel beam shifted 0.25 m perpendicular to the long axis: clear by 0.05 m.
        let b = rotated_box([0.25 * s.sin(), -0.25 * s.cos(), 0.0], half, s);
        assert!(aabbs_overlap(&a, &b));
        assert!(obb_obb_overlap(&a, &b).is_none());
        // Crossing beams do overlap.
        let crossing = rotated_box([0.0; 3], half, -s);
        assert!(obb_obb_overlap(&a, &crossing).is_some());
    }

    #[test]
    fn obb_rotated_45_overlapping_pair() {
        let a = rotated_box([0.0; 3], [1.0; 3], std::f64::consts::FRAC_PI_4);
        let b = aabb_box([1.6, 0.0, 0.0], [1.0; 3]);
        let hit = obb_obb_overlap(&a, &b);
        assert!(hit.is_some_and(|h| h.depth > 0.0));
    }

    const UNIT_BOX: Obb = Obb {
        center: [0.0; 3],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        half_extents: [1.0; 3],
    };

    #[test]
    fn tri_box_separated() {
        let tri = [[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0]];
        assert!(triangle_obb_overlap(&tri, &UNIT_BOX).is_none());
    }

    #[test]
    fn tri_box_through() {
        let tri = [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]];
        let hit = triangle_obb_overlap(&tri, &UNIT_BOX);
        assert!(hit.is_some_and(|h| h.depth > 0.0));
        let tri = [[0.5, 0.0, -3.0], [0.5, 0.2, 3.0], [0.7, 0.0, 3.0]];
        assert!(triangle_obb_overlap(&tri, &UNIT_BOX).is_some());
    }

    #[test]
    fn tri_box_touching() {
        let tri = [[1.0, -0.5, -0.5], [1.0, 0.5, -0.5], [1.0, 0.0, 0.5]];
        let hit = triangle_obb_overlap(&tri, &UNIT_BOX);
        assert!(hit.is_some_and(|h| h.depth.abs() < 1e-12));
    }

    #[test]
    fn tri_box_rotated_box_frame() {
        let b = rotated_box([0.0; 3], [1.0; 3], std::f64::consts::FRAC_PI_4);
        let tri = [[1.2, 0.0, -0.1], [1.4, 0.1, 0.0], [1.3, -0.1, 0.1]];
        // Corner of the rotated box reaches x = sqrt(2) ~ 1.414 along +x.
        assert!(triangle_obb_overlap(&tri, &b).is_some());
        let far = [[1.5, 0.0, -0.1], [1.6, 0.1, 0.0], [1.55, -0.1, 0.1]];
        assert!(triangle_obb_overlap(&far, &b).is_none());
    }

    // ---- Verbatim copy of the reference separating-axis kernel for the parity test. ----

    fn reference_sat(a: &Obb, b: &Obb) -> Result<f64, f64> {
        let delta = sub3(b.center, a.center);
        let mut axes: [[f64; 3]; 15] = [[0.0; 3]; 15];
        let mut count = 0_usize;
        for ax in a.axes {
            axes[count] = ax;
            count += 1;
        }
        for ax in b.axes {
            axes[count] = ax;
            count += 1;
        }
        for ai in a.axes {
            for bj in b.axes {
                let c = cross3(ai, bj);
                let n2 = norm_sq3(c);
                if n2 > 1e-18 {
                    let inv = 1.0 / n2.sqrt();
                    axes[count] = scale3(c, inv);
                    count += 1;
                }
            }
        }
        let mut max_sep = f64::NEG_INFINITY;
        let mut min_pen = f64::INFINITY;
        for &axis in &axes[..count] {
            let dist_proj = dot3(delta, axis).abs();
            let ra = a.half_extents[0] * dot3(a.axes[0], axis).abs()
                + a.half_extents[1] * dot3(a.axes[1], axis).abs()
                + a.half_extents[2] * dot3(a.axes[2], axis).abs();
            let rb = b.half_extents[0] * dot3(b.axes[0], axis).abs()
                + b.half_extents[1] * dot3(b.axes[1], axis).abs()
                + b.half_extents[2] * dot3(b.axes[2], axis).abs();
            let sep = dist_proj - (ra + rb);
            if sep > 0.0 {
                max_sep = max_sep.max(sep);
            } else {
                min_pen = min_pen.min(-sep);
            }
        }
        if max_sep > 0.0 {
            Err(max_sep)
        } else {
            Ok(min_pen.max(0.0))
        }
    }

    /// Tiny deterministic linear congruential generator returning values in `[0, 1)`.
    struct Lcg(u64);

    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn random_obb(rng: &mut Lcg) -> Obb {
        let yaw = rng.range(0.0, std::f64::consts::TAU);
        let pitch = rng.range(-1.0, 1.0);
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let u0 = [cy * cp, sy * cp, sp];
        let u1 = [-sy, cy, 0.0];
        let u2 = cross3(u0, u1);
        Obb {
            center: [
                rng.range(-2.0, 2.0),
                rng.range(-2.0, 2.0),
                rng.range(-2.0, 2.0),
            ],
            axes: [u0, u1, u2],
            half_extents: [
                rng.range(0.1, 1.5),
                rng.range(0.1, 1.5),
                rng.range(0.1, 1.5),
            ],
        }
    }

    #[test]
    fn obb_sat_matches_reference_bitwise() {
        let mut rng = Lcg(0x5EED_1234_ABCD_0001);
        let mut overlaps = 0_u32;
        let mut separated = 0_u32;
        for _ in 0..2000 {
            let a = random_obb(&mut rng);
            let b = random_obb(&mut rng);
            let reference = reference_sat(&a, &b);
            let kernel = obb_obb_overlap(&a, &b);
            assert_eq!(reference.is_ok(), kernel.is_some());
            match (reference, kernel) {
                (Ok(depth), Some(hit)) => {
                    overlaps += 1;
                    assert_eq!(depth.to_bits(), hit.depth.to_bits());
                }
                (Err(_), None) => separated += 1,
                _ => {}
            }
        }
        assert!(overlaps > 100 && separated > 100);
    }
}
