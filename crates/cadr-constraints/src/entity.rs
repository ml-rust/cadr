//! Geometric entity definitions and typed handles for 2D and 3D constraint systems.

use crate::error::ConstraintError;

const MIN_NORMAL_NORM_SQ: f64 = 1e-24;

/// Typed identifier for a [`Point2`] entity inside a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Point2Id(pub(crate) usize);

impl Point2Id {
    /// Returns the zero-based slot index of this point handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Typed identifier for a [`Line2`] entity inside a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Line2Id(pub(crate) usize);

impl Line2Id {
    /// Returns the zero-based slot index of this line handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Typed identifier for a [`Circle2`] entity inside a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Circle2Id(pub(crate) usize);

impl Circle2Id {
    /// Returns the zero-based slot index of this circle handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Typed identifier for a [`Point3`] entity inside a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Point3Id(pub(crate) usize);

impl Point3Id {
    /// Returns the zero-based slot index of this 3D point handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Typed identifier for a [`Plane3`] entity inside a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Plane3Id(pub(crate) usize);

impl Plane3Id {
    /// Returns the zero-based slot index of this plane handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Unified identifier referencing any 2D or 3D entity in a constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EntityId {
    /// Identifier of a 2D point.
    Point2(Point2Id),
    /// Identifier of a 2D line segment.
    Line2(Line2Id),
    /// Identifier of a 2D circle.
    Circle2(Circle2Id),
    /// Identifier of a 3D point.
    Point3(Point3Id),
    /// Identifier of a 3D plane.
    Plane3(Plane3Id),
}

impl From<Point2Id> for EntityId {
    #[inline]
    fn from(id: Point2Id) -> Self {
        Self::Point2(id)
    }
}

impl From<Line2Id> for EntityId {
    #[inline]
    fn from(id: Line2Id) -> Self {
        Self::Line2(id)
    }
}

impl From<Circle2Id> for EntityId {
    #[inline]
    fn from(id: Circle2Id) -> Self {
        Self::Circle2(id)
    }
}

impl From<Point3Id> for EntityId {
    #[inline]
    fn from(id: Point3Id) -> Self {
        Self::Point3(id)
    }
}

impl From<Plane3Id> for EntityId {
    #[inline]
    fn from(id: Plane3Id) -> Self {
        Self::Plane3(id)
    }
}

/// Reference to a 2D point position owned by a point, line endpoint, or circle center.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PointRef2 {
    /// Standalone 2D point entity.
    Point(Point2Id),
    /// Start endpoint `p1` of a 2D line segment.
    LineStart(Line2Id),
    /// End endpoint `p2` of a 2D line segment.
    LineEnd(Line2Id),
    /// Center point of a 2D circle.
    CircleCenter(Circle2Id),
}

impl From<Point2Id> for PointRef2 {
    #[inline]
    fn from(id: Point2Id) -> Self {
        Self::Point(id)
    }
}

/// 2D point entity contributing two scalar variables `[x, y]` when not fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2 {
    /// X coordinate.
    pub x: f64,
    /// Y coordinate.
    pub y: f64,
    /// When `true`, coordinates remain constant during solving.
    pub fixed: bool,
}

impl Point2 {
    pub(crate) fn validate(&self) -> Result<(), ConstraintError> {
        if !self.x.is_finite() || !self.y.is_finite() {
            return Err(ConstraintError::InvalidEntity(
                "Point2 coordinates must be finite",
            ));
        }
        Ok(())
    }
}

/// 2D line segment entity contributing four scalar variables `[x1, y1, x2, y2]` when not fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line2 {
    /// Start point `[x1, y1]`.
    pub p1: [f64; 2],
    /// End point `[x2, y2]`.
    pub p2: [f64; 2],
    /// When `true`, endpoints remain constant during solving.
    pub fixed: bool,
}

impl Line2 {
    pub(crate) fn validate(&self) -> Result<(), ConstraintError> {
        if !all_finite(&self.p1) || !all_finite(&self.p2) {
            return Err(ConstraintError::InvalidEntity(
                "Line2 endpoint coordinates must be finite",
            ));
        }
        Ok(())
    }
}

/// 2D circle entity contributing three scalar variables `[cx, cy, radius]` when not fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Circle2 {
    /// Center coordinates `[cx, cy]`.
    pub center: [f64; 2],
    /// Positive circle radius.
    pub radius: f64,
    /// When `true`, center and radius remain constant during solving.
    pub fixed: bool,
}

impl Circle2 {
    pub(crate) fn validate(&self) -> Result<(), ConstraintError> {
        if !all_finite(&self.center) {
            return Err(ConstraintError::InvalidEntity(
                "Circle2 center coordinates must be finite",
            ));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(ConstraintError::InvalidEntity(
                "Circle2 radius must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// 3D point entity contributing three scalar variables `[x, y, z]` when not fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point3 {
    /// X coordinate.
    pub x: f64,
    /// Y coordinate.
    pub y: f64,
    /// Z coordinate.
    pub z: f64,
    /// When `true`, coordinates remain constant during solving.
    pub fixed: bool,
}

impl Point3 {
    pub(crate) fn validate(&self) -> Result<(), ConstraintError> {
        if !self.x.is_finite() || !self.y.is_finite() || !self.z.is_finite() {
            return Err(ConstraintError::InvalidEntity(
                "Point3 coordinates must be finite",
            ));
        }
        Ok(())
    }
}

/// 3D plane entity represented by an origin point and normal vector.
///
/// Internally parameterized in Hessian normal form `(nx, ny, nz, d)` with
/// `d = dot(normal, origin)` and automatic unit-normal constraint
/// `nx^2 + ny^2 + nz^2 - 1 = 0` when `!fixed`, yielding three true degrees of
/// freedom without in-plane origin gauge drift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane3 {
    /// Reference point lying on the plane.
    pub origin: [f64; 3],
    /// Plane normal vector (non-zero; normalized on solver writeback).
    pub normal: [f64; 3],
    /// When `true`, plane normal and offset remain constant during solving.
    pub fixed: bool,
}

impl Plane3 {
    pub(crate) fn validate(&self) -> Result<(), ConstraintError> {
        if !all_finite(&self.origin) {
            return Err(ConstraintError::InvalidEntity(
                "Plane3 origin coordinates must be finite",
            ));
        }
        if !all_finite(&self.normal) {
            return Err(ConstraintError::InvalidEntity(
                "Plane3 normal components must be finite",
            ));
        }
        let len_sq = self.normal[0] * self.normal[0]
            + self.normal[1] * self.normal[1]
            + self.normal[2] * self.normal[2];
        if !len_sq.is_finite() || len_sq <= MIN_NORMAL_NORM_SQ {
            return Err(ConstraintError::InvalidEntity(
                "Plane3 normal must be finite and non-zero",
            ));
        }
        Ok(())
    }

    /// Converts `(origin, normal)` to normalized Hessian normal form `(nx, ny, nz, d)`.
    pub(crate) fn hessian_form(&self) -> Result<[f64; 4], ConstraintError> {
        self.validate()?;
        let len = (self.normal[0] * self.normal[0]
            + self.normal[1] * self.normal[1]
            + self.normal[2] * self.normal[2])
            .sqrt();
        let nx = self.normal[0] / len;
        let ny = self.normal[1] / len;
        let nz = self.normal[2] / len;
        let d = nx * self.origin[0] + ny * self.origin[1] + nz * self.origin[2];
        Ok([nx, ny, nz, d])
    }

    /// Updates `normal` (unit length) and orthogonally projects `origin` onto `n_hat . p = d_hat`.
    pub(crate) fn apply_hessian_writeback(
        &mut self,
        nx: f64,
        ny: f64,
        nz: f64,
        d: f64,
    ) -> Result<(), ConstraintError> {
        let len_sq = nx * nx + ny * ny + nz * nz;
        if !len_sq.is_finite() || len_sq <= MIN_NORMAL_NORM_SQ || !d.is_finite() {
            return Err(ConstraintError::LinearSolveFailed(
                "solved Plane3 normal or offset is degenerate".to_string(),
            ));
        }
        let len = len_sq.sqrt();
        let n_hat = [nx / len, ny / len, nz / len];
        let d_hat = d / len;
        let signed_dist =
            n_hat[0] * self.origin[0] + n_hat[1] * self.origin[1] + n_hat[2] * self.origin[2]
                - d_hat;
        self.normal = n_hat;
        self.origin = [
            self.origin[0] - signed_dist * n_hat[0],
            self.origin[1] - signed_dist * n_hat[1],
            self.origin[2] - signed_dist * n_hat[2],
        ];
        Ok(())
    }
}

#[inline]
fn all_finite(coords: &[f64]) -> bool {
    coords.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::{Circle2, Plane3, Point2, Point3};
    use crate::error::ConstraintError;

    #[test]
    fn entity_validation_rejects_bad_inputs() -> Result<(), ConstraintError> {
        let bad_pt = Point2 {
            x: f64::NAN,
            y: 1.0,
            fixed: false,
        };
        assert!(matches!(
            bad_pt.validate(),
            Err(ConstraintError::InvalidEntity(_))
        ));

        let bad_circle = Circle2 {
            center: [0.0, 0.0],
            radius: 0.0,
            fixed: false,
        };
        assert!(matches!(
            bad_circle.validate(),
            Err(ConstraintError::InvalidEntity(_))
        ));

        let bad_pt3 = Point3 {
            x: 0.0,
            y: f64::INFINITY,
            z: 0.0,
            fixed: false,
        };
        assert!(matches!(
            bad_pt3.validate(),
            Err(ConstraintError::InvalidEntity(_))
        ));

        let bad_plane = Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 0.0],
            fixed: false,
        };
        assert!(matches!(
            bad_plane.validate(),
            Err(ConstraintError::InvalidEntity(_))
        ));

        let mut plane = Plane3 {
            origin: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 2.0],
            fixed: false,
        };
        let h = plane.hessian_form()?;
        assert!((h[2] - 1.0).abs() < 1e-12);
        assert!((h[3] - 3.0).abs() < 1e-12);

        plane.apply_hessian_writeback(0.0, 0.0, 1.0, 5.0)?;
        assert!((plane.origin[0] - 1.0).abs() < 1e-12);
        assert!((plane.origin[1] - 2.0).abs() < 1e-12);
        assert!((plane.origin[2] - 5.0).abs() < 1e-12);
        Ok(())
    }
}
