//! Camera projections, bounding boxes, 2D primitives, and 3D section planes/volumes.

use std::f64::consts::PI;

use cadr_brep::Surface;
use cadr_predicates::{ExactPlane, ExactRational};

use crate::error::HlrError;

const AXIS_PARALLEL_TOL: f64 = 1e-12;

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

#[inline]
pub(crate) fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub(crate) fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

pub(crate) fn normalize3_or_err(
    v: [f64; 3],
    make_err: impl FnOnce(String) -> HlrError,
    label: &str,
) -> Result<[f64; 3], HlrError> {
    if !is_finite3(v) {
        return Err(make_err(format!("{label} has non-finite coordinates")));
    }
    let len = norm3(v);
    if !len.is_finite() || len <= AXIS_PARALLEL_TOL {
        return Err(make_err(format!("{label} has zero or near-zero length")));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

/// Axis-aligned 2D bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb2 {
    /// Minimum `(x, y)` coordinates.
    pub min: [f64; 2],
    /// Maximum `(x, y)` coordinates.
    pub max: [f64; 2],
}

impl Default for Aabb2 {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb2 {
    /// Sentinel empty 2D bounding box whose `min > max`.
    pub const EMPTY: Self = Self {
        min: [f64::INFINITY, f64::INFINITY],
        max: [f64::NEG_INFINITY, f64::NEG_INFINITY],
    };

    /// Returns an empty 2D bounding box.
    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// Returns `true` when this box encloses no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1]
    }

    /// Builds the tightest [`Aabb2`] enclosing `points` (or [`Aabb2::EMPTY`] if empty).
    pub fn from_points(points: &[[f64; 2]]) -> Self {
        let mut aabb = Self::EMPTY;
        for &p in points {
            aabb.expand_point(p);
        }
        aabb
    }

    /// Expands this box in place to enclose `p`.
    #[inline]
    pub fn expand_point(&mut self, p: [f64; 2]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    pub fn union(&self, other: Self) -> Self {
        Self {
            min: [self.min[0].min(other.min[0]), self.min[1].min(other.min[1])],
            max: [self.max[0].max(other.max[0]), self.max[1].max(other.max[1])],
        }
    }

    /// Returns `true` when `self` and `other` overlap or touch.
    #[inline]
    pub fn intersects(&self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.max[0] >= other.min[0]
            && other.max[0] >= self.min[0]
            && self.max[1] >= other.min[1]
            && other.max[1] >= self.min[1]
    }

    /// Returns the centroid of the bounding box.
    #[inline]
    pub fn centroid(&self) -> [f64; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }

    /// Returns the index (`0` for X, `1` for Y) of the longest extent.
    #[inline]
    pub fn longest_axis(&self) -> usize {
        if (self.max[1] - self.min[1]) > (self.max[0] - self.min[0]) {
            1
        } else {
            0
        }
    }
}

/// Axis-aligned 3D bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3 {
    /// Minimum `(x, y, z)` coordinates.
    pub min: [f64; 3],
    /// Maximum `(x, y, z)` coordinates.
    pub max: [f64; 3],
}

impl Default for Aabb3 {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb3 {
    /// Sentinel empty 3D bounding box whose `min > max`.
    pub const EMPTY: Self = Self {
        min: [f64::INFINITY, f64::INFINITY, f64::INFINITY],
        max: [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
    };

    /// Returns an empty 3D bounding box.
    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// Returns `true` when this box encloses no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2]
    }

    /// Builds the tightest [`Aabb3`] enclosing `points` (or [`Aabb3::EMPTY`] if empty).
    pub fn from_points(points: &[[f64; 3]]) -> Self {
        let mut aabb = Self::EMPTY;
        for &p in points {
            aabb.expand_point(p);
        }
        aabb
    }

    /// Expands this box in place to enclose `p`.
    #[inline]
    pub fn expand_point(&mut self, p: [f64; 3]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.min[2] = self.min[2].min(p[2]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
        self.max[2] = self.max[2].max(p[2]);
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    pub fn union(&self, other: Self) -> Self {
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

    /// Returns `true` when `self` and `other` overlap or touch.
    #[inline]
    pub fn intersects(&self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.max[0] >= other.min[0]
            && other.max[0] >= self.min[0]
            && self.max[1] >= other.min[1]
            && other.max[1] >= self.min[1]
            && self.max[2] >= other.min[2]
            && other.max[2] >= self.min[2]
    }

    /// Returns the total surface area of the bounding box (`0.0` when empty).
    #[inline]
    pub fn surface_area(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    /// Returns the centroid of the bounding box.
    #[inline]
    pub fn centroid(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Returns the index (`0` for X, `1` for Y, `2` for Z) of the longest extent.
    #[inline]
    pub fn longest_axis(&self) -> usize {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        if dy > dx && dy >= dz {
            1
        } else if dz > dx && dz > dy {
            2
        } else {
            0
        }
    }
}

/// Directed 2D line segment from `a` to `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment2 {
    /// Start point in 2D projected coordinates.
    pub a: [f64; 2],
    /// End point in 2D projected coordinates.
    pub b: [f64; 2],
}

impl Segment2 {
    /// Returns the 2D bounding box of this segment.
    #[inline]
    pub fn aabb(&self) -> Aabb2 {
        Aabb2 {
            min: [self.a[0].min(self.b[0]), self.a[1].min(self.b[1])],
            max: [self.a[0].max(self.b[0]), self.a[1].max(self.b[1])],
        }
    }

    /// Returns the Euclidean length of this segment.
    #[inline]
    pub fn length(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }
}

/// Piecewise-linear 2D polyline or closed polygon contour.
#[derive(Debug, Clone, PartialEq)]
pub struct Polyline2 {
    /// Ordered 2D vertex coordinates.
    pub points: Vec<[f64; 2]>,
    /// Whether the final vertex connects back to `points[0]`.
    pub closed: bool,
}

impl Polyline2 {
    /// Expands the polyline into consecutive [`Segment2`] edges.
    pub fn segments(&self) -> Vec<Segment2> {
        if self.points.len() < 2 {
            return Vec::new();
        }
        let n = self.points.len();
        let count = if self.closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(Segment2 {
                a: self.points[i],
                b: self.points[(i + 1) % n],
            });
        }
        out
    }

    /// Returns the 2D bounding box enclosing all polyline points.
    pub fn aabb(&self) -> Aabb2 {
        Aabb2::from_points(&self.points)
    }
}

/// Classification of camera projection views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewKind {
    /// Top-down orthographic plan view.
    Plan,
    /// Orthographic view aligned with a cutting [`SectionPlane`].
    Section,
    /// Horizontal orthographic elevation view.
    Elevation,
    /// Oblique or isometric orthographic axonometric view.
    Axonometric,
    /// Central pinhole perspective projection.
    Perspective,
}

/// Camera and projection definition supporting orthographic and perspective HLR views.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewProjection {
    kind: ViewKind,
    eye: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    forward: [f64; 3],
    focal_length: Option<f64>,
}

impl ViewProjection {
    /// Constructs a top-down orthographic [`ViewKind::Plan`] looking along `-Z`.
    pub fn plan(target: [f64; 3], distance: f64) -> Result<Self, HlrError> {
        if !is_finite3(target) || !distance.is_finite() || distance <= 0.0 {
            return Err(HlrError::InvalidCamera(
                "plan view requires finite target and positive distance".to_string(),
            ));
        }
        Ok(Self {
            kind: ViewKind::Plan,
            eye: [target[0], target[1], target[2] + distance],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            focal_length: None,
        })
    }

    /// Constructs a horizontal orthographic [`ViewKind::Elevation`] looking along `view_dir` with world `+Z` up.
    pub fn elevation(
        target: [f64; 3],
        view_dir: [f64; 3],
        distance: f64,
    ) -> Result<Self, HlrError> {
        if !is_finite3(target) || !distance.is_finite() || distance <= 0.0 {
            return Err(HlrError::InvalidCamera(
                "elevation view requires finite target and positive distance".to_string(),
            ));
        }
        let forward = normalize3_or_err(view_dir, HlrError::InvalidCamera, "elevation view_dir")?;
        let world_up = [0.0, 0.0, 1.0];
        if dot3(forward, world_up).abs() > 1.0 - 1e-9 {
            return Err(HlrError::InvalidCamera(
                "elevation view direction cannot be parallel to world Z axis".to_string(),
            ));
        }
        let eye = sub3(target, scale3(forward, distance));
        let mut proj = Self::orthographic(eye, target, world_up)?;
        proj.kind = ViewKind::Elevation;
        Ok(proj)
    }

    /// Constructs an orthographic [`ViewKind::Section`] aligned with `plane` and looking along `plane.normal`.
    pub fn section(plane: &SectionPlane, distance: f64) -> Result<Self, HlrError> {
        if !distance.is_finite() || distance <= 0.0 {
            return Err(HlrError::InvalidCamera(
                "section view requires positive finite distance".to_string(),
            ));
        }
        let eye = sub3(plane.origin, scale3(plane.normal, distance));
        Ok(Self {
            kind: ViewKind::Section,
            eye,
            right: plane.u_axis,
            up: plane.v_axis,
            forward: plane.normal,
            focal_length: None,
        })
    }

    /// Constructs a standard CAD isometric [`ViewKind::Axonometric`] view looking toward `target` from `(+X, -Y, +Z)`.
    pub fn isometric(target: [f64; 3], distance: f64) -> Result<Self, HlrError> {
        if !is_finite3(target) || !distance.is_finite() || distance <= 0.0 {
            return Err(HlrError::InvalidCamera(
                "isometric view requires finite target and positive distance".to_string(),
            ));
        }
        let offset_dir = normalize3_or_err(
            [1.0, -1.0, 1.0],
            HlrError::InvalidCamera,
            "isometric offset",
        )?;
        let eye = add3(target, scale3(offset_dir, distance));
        Self::orthographic(eye, target, [0.0, 0.0, 1.0])
    }

    /// Constructs a general orthographic [`ViewKind::Axonometric`] projection from `eye`, `target`, and `up`.
    pub fn orthographic(eye: [f64; 3], target: [f64; 3], up: [f64; 3]) -> Result<Self, HlrError> {
        if !is_finite3(eye) || !is_finite3(target) || !is_finite3(up) {
            return Err(HlrError::InvalidCamera(
                "orthographic camera vectors must be finite".to_string(),
            ));
        }
        let forward = normalize3_or_err(
            sub3(target, eye),
            HlrError::InvalidCamera,
            "camera forward vector",
        )?;
        let right = normalize3_or_err(
            cross3(forward, up),
            HlrError::InvalidCamera,
            "camera right vector (up parallel to forward)",
        )?;
        let true_up = normalize3_or_err(
            cross3(right, forward),
            HlrError::InvalidCamera,
            "camera true up vector",
        )?;
        Ok(Self {
            kind: ViewKind::Axonometric,
            eye,
            right,
            up: true_up,
            forward,
            focal_length: None,
        })
    }

    /// Constructs a central pinhole [`ViewKind::Perspective`] projection with vertical field of view `fov_y_radians`.
    pub fn perspective(
        eye: [f64; 3],
        target: [f64; 3],
        up: [f64; 3],
        fov_y_radians: f64,
    ) -> Result<Self, HlrError> {
        if !fov_y_radians.is_finite() || fov_y_radians <= 0.0 || fov_y_radians >= PI {
            return Err(HlrError::InvalidCamera(format!(
                "perspective fov_y_radians must be in (0, pi), got {fov_y_radians}"
            )));
        }
        let mut proj = Self::orthographic(eye, target, up)?;
        proj.kind = ViewKind::Perspective;
        proj.focal_length = Some(1.0 / (0.5 * fov_y_radians).tan());
        Ok(proj)
    }

    /// Projects a 3D world point `p` into `(2D coordinates, view-space depth)`.
    pub fn project_point(&self, p: [f64; 3]) -> Result<([f64; 2], f64), HlrError> {
        if !is_finite3(p) {
            return Err(HlrError::InvalidGeometry(
                "projected 3D point has non-finite coordinates".to_string(),
            ));
        }
        let rel = sub3(p, self.eye);
        let depth = dot3(rel, self.forward);
        let rx = dot3(rel, self.right);
        let ry = dot3(rel, self.up);
        match self.focal_length {
            None => Ok(([rx, ry], depth)),
            Some(focal) => {
                if depth <= 1e-12 {
                    return Err(HlrError::InvalidCamera(
                        "point lies on or behind perspective camera plane".to_string(),
                    ));
                }
                Ok(([focal * rx / depth, focal * ry / depth], depth))
            }
        }
    }

    /// Returns `(ray_origin, unit_ray_dir, t_max)` from the camera plane or pinhole to `p`
    /// satisfying `ray_origin + t_max * unit_ray_dir == p`.
    pub fn view_ray_to(&self, p: [f64; 3]) -> ([f64; 3], [f64; 3], f64) {
        if self.focal_length.is_some() {
            let delta = sub3(p, self.eye);
            let dist = norm3(delta);
            if dist > 1e-15 {
                (self.eye, scale3(delta, 1.0 / dist), dist)
            } else {
                (self.eye, self.forward, 0.0)
            }
        } else {
            let depth = dot3(sub3(p, self.eye), self.forward);
            let origin = sub3(p, scale3(self.forward, depth));
            (origin, self.forward, depth)
        }
    }

    /// Returns the unit viewing direction pointing from camera toward `p`.
    #[inline]
    pub fn view_direction_at(&self, p: [f64; 3]) -> [f64; 3] {
        if self.focal_length.is_some() {
            let delta = sub3(p, self.eye);
            let dist = norm3(delta);
            if dist > 1e-15 {
                return scale3(delta, 1.0 / dist);
            }
        }
        self.forward
    }

    /// Returns the [`ViewKind`] classification of this projection.
    #[inline]
    pub const fn kind(&self) -> ViewKind {
        self.kind
    }

    #[inline]
    pub(crate) const fn is_perspective(&self) -> bool {
        self.focal_length.is_some()
    }

    #[inline]
    pub(crate) const fn eye(&self) -> [f64; 3] {
        self.eye
    }

    #[inline]
    pub(crate) const fn forward(&self) -> [f64; 3] {
        self.forward
    }
}

/// Oriented 3D section cutting plane with orthonormal `(u_axis, v_axis)` frame.
///
/// The unit `normal` points into the retained half-space (`signed_distance >= 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionPlane {
    /// Origin point on the plane where `(u, v) = (0, 0)`.
    pub origin: [f64; 3],
    /// Unit normal pointing into the kept half-space (viewing direction).
    pub normal: [f64; 3],
    /// Unit in-plane horizontal tangent axis (`u`).
    pub u_axis: [f64; 3],
    /// Unit in-plane vertical tangent axis (`v`).
    pub v_axis: [f64; 3],
}

impl SectionPlane {
    /// Constructs a [`SectionPlane`] from `origin` and `normal`, choosing a deterministic orthonormal frame.
    pub fn new(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, HlrError> {
        if !is_finite3(origin) {
            return Err(HlrError::InvalidSectionPlane(
                "section plane origin must be finite".to_string(),
            ));
        }
        let unit_n = normalize3_or_err(
            normal,
            HlrError::InvalidSectionPlane,
            "section plane normal",
        )?;
        let up_hint = if unit_n[2].abs() > 0.99 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let u_axis = normalize3_or_err(
            cross3(unit_n, up_hint),
            HlrError::InvalidSectionPlane,
            "section plane u_axis",
        )?;
        let v_axis = normalize3_or_err(
            cross3(u_axis, unit_n),
            HlrError::InvalidSectionPlane,
            "section plane v_axis",
        )?;
        Ok(Self {
            origin,
            normal: unit_n,
            u_axis,
            v_axis,
        })
    }

    /// Constructs a top-down horizontal floor-plan cutting plane at elevation `z` (`normal = -Z`, `u = +X`, `v = +Y`).
    pub fn horizontal(z: f64) -> Result<Self, HlrError> {
        if !z.is_finite() {
            return Err(HlrError::InvalidSectionPlane(
                "horizontal section elevation must be finite".to_string(),
            ));
        }
        Ok(Self {
            origin: [0.0, 0.0, z],
            normal: [0.0, 0.0, -1.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        })
    }

    /// Constructs a vertical section cutting plane with world `+Z` aligned to `v_axis`.
    pub fn vertical(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, HlrError> {
        if !is_finite3(origin) {
            return Err(HlrError::InvalidSectionPlane(
                "vertical section plane origin must be finite".to_string(),
            ));
        }
        let unit_n = normalize3_or_err(
            normal,
            HlrError::InvalidSectionPlane,
            "vertical section plane normal",
        )?;
        if unit_n[2].abs() > 1.0 - 1e-9 {
            return Err(HlrError::InvalidSectionPlane(
                "vertical section plane normal cannot point purely along Z".to_string(),
            ));
        }
        let u_axis = normalize3_or_err(
            cross3(unit_n, [0.0, 0.0, 1.0]),
            HlrError::InvalidSectionPlane,
            "vertical section plane u_axis",
        )?;
        let v_axis = normalize3_or_err(
            cross3(u_axis, unit_n),
            HlrError::InvalidSectionPlane,
            "vertical section plane v_axis",
        )?;
        Ok(Self {
            origin,
            normal: unit_n,
            u_axis,
            v_axis,
        })
    }

    /// Converts this section plane into a [`cadr_brep::Surface::Plane`].
    pub fn to_surface(&self) -> Result<Surface, HlrError> {
        Ok(Surface::plane_with_u(
            self.origin,
            self.normal,
            self.u_axis,
        )?)
    }

    /// Converts this section plane into an exact rational [`cadr_predicates::ExactPlane`].
    pub fn to_exact_plane(&self) -> Result<ExactPlane, HlrError> {
        let o = [
            ExactRational::from_f64(self.origin[0])?,
            ExactRational::from_f64(self.origin[1])?,
            ExactRational::from_f64(self.origin[2])?,
        ];
        let n = [
            ExactRational::from_f64(self.normal[0])?,
            ExactRational::from_f64(self.normal[1])?,
            ExactRational::from_f64(self.normal[2])?,
        ];
        Ok(ExactPlane::from_point_normal(&o, &n)?)
    }

    /// Returns the signed distance `(p - origin) · normal` into the kept half-space.
    #[inline]
    pub fn signed_distance(&self, p: [f64; 3]) -> f64 {
        dot3(sub3(p, self.origin), self.normal)
    }

    /// Projects `p` onto the section plane's 2D `(u, v)` coordinate system.
    #[inline]
    pub fn uv_2d(&self, p: [f64; 3]) -> [f64; 2] {
        let d = sub3(p, self.origin);
        [dot3(d, self.u_axis), dot3(d, self.v_axis)]
    }

    /// Evaluates the 3D point on the plane corresponding to 2D `(u, v)` coordinates.
    #[inline]
    pub(crate) fn point_from_uv(&self, uv: [f64; 2]) -> [f64; 3] {
        add3(
            self.origin,
            add3(scale3(self.u_axis, uv[0]), scale3(self.v_axis, uv[1])),
        )
    }
}

/// Half-space or finite-depth slab clipping volume defined by a [`SectionPlane`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionVolume {
    /// Reference cutting plane.
    pub plane: SectionPlane,
    /// Minimum signed distance along `plane.normal` kept (`front_offset <= signed_distance`).
    pub front_offset: f64,
    /// Optional maximum signed distance along `plane.normal` kept (`signed_distance <= back_depth`).
    pub back_depth: Option<f64>,
}

impl SectionVolume {
    /// Constructs a validated [`SectionVolume`] keeping `front_offset <= signed_distance <= back_depth`.
    pub fn new(
        plane: SectionPlane,
        front_offset: f64,
        back_depth: Option<f64>,
    ) -> Result<Self, HlrError> {
        if !front_offset.is_finite() {
            return Err(HlrError::InvalidSectionPlane(
                "section volume front_offset must be finite".to_string(),
            ));
        }
        if let Some(back) = back_depth
            && (!back.is_finite() || back <= front_offset)
        {
            return Err(HlrError::InvalidSectionPlane(
                "section volume back_depth must be finite and greater than front_offset"
                    .to_string(),
            ));
        }
        Ok(Self {
            plane,
            front_offset,
            back_depth,
        })
    }

    /// Constructs a semi-infinite half-space keeping geometry at `signed_distance >= 0.0`.
    #[inline]
    pub const fn half_space(plane: SectionPlane) -> Self {
        Self {
            plane,
            front_offset: 0.0,
            back_depth: None,
        }
    }

    /// Clips the 3D segment `[a, b]` to `front_offset <= signed_distance <= back_depth`.
    ///
    /// Returns `Some((clipped_a, clipped_b, a_was_clipped, b_was_clipped))` when a non-degenerate
    /// portion survives (or when the entire segment lies inside the boundary planes), and `None`
    /// when outside or grazing at a single point.
    pub fn clip_segment_3d(
        &self,
        a: [f64; 3],
        b: [f64; 3],
    ) -> Option<([f64; 3], [f64; 3], bool, bool)> {
        let da = self.plane.signed_distance(a);
        let db = self.plane.signed_distance(b);
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        let dd = db - da;

        const PLANE_EPS: f64 = 1e-12;
        if dd.abs() <= PLANE_EPS {
            if da < self.front_offset - PLANE_EPS {
                return None;
            }
            if let Some(back) = self.back_depth
                && da > back + PLANE_EPS
            {
                return None;
            }
            return Some((a, b, false, false));
        }

        // Front half-space: da + t * dd >= front_offset.
        let t_front = (self.front_offset - da) / dd;
        if dd > 0.0 {
            t0 = t0.max(t_front);
        } else {
            t1 = t1.min(t_front);
        }

        // Optional back half-space: da + t * dd <= back_depth.
        if let Some(back) = self.back_depth {
            let t_back = (back - da) / dd;
            if dd > 0.0 {
                t1 = t1.min(t_back);
            } else {
                t0 = t0.max(t_back);
            }
        }

        if t1 <= t0 + 1e-12 {
            return None;
        }
        let a_clipped = t0 > 0.0;
        let b_clipped = t1 < 1.0;
        let new_a = if a_clipped { lerp3(a, b, t0) } else { a };
        let new_b = if b_clipped { lerp3(a, b, t1) } else { b };
        Some((new_a, new_b, a_clipped, b_clipped))
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_3;

    use super::{Aabb2, Aabb3, SectionPlane, SectionVolume, ViewKind, ViewProjection, norm3, sub3};
    use crate::error::HlrError;

    #[test]
    fn aabb_operations_cover_points_union_and_queries() {
        let box_a = Aabb3::from_points(&[[0.0, 0.0, 0.0], [2.0, 1.0, 4.0]]);
        assert!(!box_a.is_empty());
        assert_eq!(box_a.longest_axis(), 2);
        assert!((box_a.surface_area() - 2.0 * (2.0 + 4.0 + 8.0)).abs() < 1e-12);
        assert_eq!(box_a.centroid(), [1.0, 0.5, 2.0]);

        let box_b = Aabb3::from_points(&[[1.0, -1.0, 3.0], [5.0, 2.0, 6.0]]);
        assert!(box_a.intersects(box_b));
        let u = box_a.union(box_b);
        assert_eq!(u.min, [0.0, -1.0, 0.0]);
        assert_eq!(u.max, [5.0, 2.0, 6.0]);

        let mut a2 = Aabb2::empty();
        assert!(a2.is_empty());
        a2.expand_point([1.0, 2.0]);
        a2.expand_point([4.0, 3.0]);
        assert_eq!(a2.longest_axis(), 0);
        assert_eq!(a2.centroid(), [2.5, 2.5]);
    }

    #[test]
    fn view_projections_and_section_volume_clipping() -> Result<(), HlrError> {
        let plan = ViewProjection::plan([0.0, 0.0, 0.0], 10.0)?;
        assert_eq!(plan.kind(), ViewKind::Plan);
        let (p2, depth) = plan.project_point([3.0, -4.0, 2.0])?;
        assert_eq!(p2, [3.0, -4.0]);
        assert!((depth - 8.0).abs() < 1e-12);
        let (ro, rd, tmax) = plan.view_ray_to([3.0, -4.0, 2.0]);
        let end = [
            ro[0] + rd[0] * tmax,
            ro[1] + rd[1] * tmax,
            ro[2] + rd[2] * tmax,
        ];
        assert!(norm3(sub3(end, [3.0, -4.0, 2.0])) < 1e-12);

        let persp = ViewProjection::perspective(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            FRAC_PI_3,
        )?;
        assert_eq!(persp.kind(), ViewKind::Perspective);
        let (pp, pz) = persp.project_point([2.0, 0.0, 5.0])?;
        assert!((pz - 5.0).abs() < 1e-12);
        let expected_focal = 1.0 / (0.5 * FRAC_PI_3).tan();
        assert!((pp[0] - expected_focal * 2.0 / 5.0).abs() < 1e-12);

        let sp = SectionPlane::horizontal(1.0)?;
        let sv = SectionVolume::new(sp, 0.0, Some(2.0))?;
        let clipped = sv
            .clip_segment_3d([0.0, 0.0, -2.0], [0.0, 0.0, 3.0])
            .ok_or_else(|| {
                HlrError::InvalidGeometry("expected surviving clipped segment".to_string())
            })?;
        assert!((clipped.0[2] - (-1.0)).abs() < 1e-12);
        assert!((clipped.1[2] - 1.0).abs() < 1e-12);
        assert!(clipped.2);
        assert!(clipped.3);
        Ok(())
    }
}
