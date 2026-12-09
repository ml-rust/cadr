//! Convex shapes usable with the GJK distance and EPA penetration queries.

use crate::bvh::BvhAabb;
use crate::surface::{add3, dot3, norm3, scale3, sub3};

use super::sat::Obb;

/// Perpendicular length at or below which a cylinder support direction is axial.
const CYL_PERP_MIN_LEN: f64 = 1e-15;

/// A convex solid described by its support mapping.
///
/// Implement this trait to feed custom shapes to [`gjk_distance`](super::gjk_distance) and
/// [`epa_penetration`](super::epa_penetration).
pub trait ConvexShape {
    /// Returns a point of the shape that is extremal along `dir` (need not be unit length).
    fn support(&self, dir: [f64; 3]) -> [f64; 3];

    /// Returns an interior reference point used to seed the search direction.
    fn center(&self) -> [f64; 3];
}

/// A triangle usable as a flat convex shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle(pub [[f64; 3]; 3]);

/// Axis length at or below which a cylinder is treated as degenerate (axis `+Z`, zero length).
const CYL_AXIS_MIN_LEN: f64 = 1e-12;

/// A finite solid circular cylinder given by its two cap centres and radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cylinder {
    /// Centre of the first cap (axis start).
    pub p0: [f64; 3],
    /// Centre of the second cap (axis end).
    pub p1: [f64; 3],
    /// Radius (`>= 0.0`).
    pub radius: f64,
}

impl Cylinder {
    /// Returns the unit axis from `p0` to `p1` and the axis length.
    ///
    /// A non-finite or near-zero length yields axis `[0, 0, 1]` and length `0.0`.
    #[must_use]
    pub fn axis_and_length(&self) -> ([f64; 3], f64) {
        let d0 = self.p1[0] - self.p0[0];
        let d1 = self.p1[1] - self.p0[1];
        let d2 = self.p1[2] - self.p0[2];
        let len = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
        if !len.is_finite() || len <= CYL_AXIS_MIN_LEN {
            ([0.0, 0.0, 1.0], 0.0)
        } else {
            ([d0 / len, d1 / len, d2 / len], len)
        }
    }

    /// Returns the midpoint of the two cap centres.
    #[must_use]
    pub fn midpoint(&self) -> [f64; 3] {
        [
            0.5 * (self.p0[0] + self.p1[0]),
            0.5 * (self.p0[1] + self.p1[1]),
            0.5 * (self.p0[2] + self.p1[2]),
        ]
    }
}

impl ConvexShape for Obb {
    fn support(&self, dir: [f64; 3]) -> [f64; 3] {
        let mut pt = self.center;
        for (axis, half) in self.axes.iter().zip(self.half_extents) {
            let sign = if dot3(dir, *axis) >= 0.0 { half } else { -half };
            pt = add3(pt, scale3(*axis, sign));
        }
        pt
    }

    fn center(&self) -> [f64; 3] {
        self.center
    }
}

impl ConvexShape for Triangle {
    fn support(&self, dir: [f64; 3]) -> [f64; 3] {
        let [v0, v1, v2] = self.0;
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

    fn center(&self) -> [f64; 3] {
        let [v0, v1, v2] = self.0;
        [
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0,
        ]
    }
}

impl ConvexShape for BvhAabb {
    fn support(&self, dir: [f64; 3]) -> [f64; 3] {
        let pick = |lo: f64, hi: f64, d: f64| if d >= 0.0 { hi } else { lo };
        [
            pick(self.min[0], self.max[0], dir[0]),
            pick(self.min[1], self.max[1], dir[1]),
            pick(self.min[2], self.max[2], dir[2]),
        ]
    }

    fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }
}

impl ConvexShape for Cylinder {
    fn support(&self, dir: [f64; 3]) -> [f64; 3] {
        let (axis, _) = self.axis_and_length();
        let d_dot_u = dot3(dir, axis);
        let axial = if d_dot_u >= 0.0 { self.p1 } else { self.p0 };
        let perp = sub3(dir, scale3(axis, d_dot_u));
        let plen = norm3(perp);
        if plen > CYL_PERP_MIN_LEN {
            add3(axial, scale3(perp, self.radius / plen))
        } else {
            axial
        }
    }

    fn center(&self) -> [f64; 3] {
        self.midpoint()
    }
}
