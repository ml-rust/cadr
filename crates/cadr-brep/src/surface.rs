//! Analytic curves, analytic surfaces, and closed-form surface/curve intersections.

use std::f64::consts::{FRAC_PI_2, TAU};

use cadr_nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr_predicates::{ExactPlane, ExactRational};

use crate::error::BrepError;

const TOL_DEGEN: f64 = 1e-12;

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
pub(crate) fn neg3(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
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

pub(crate) fn check_finite2(v: [f64; 2], label: &str) -> Result<(), BrepError> {
    if v[0].is_finite() && v[1].is_finite() {
        Ok(())
    } else {
        Err(BrepError::DegenerateTopology(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

pub(crate) fn check_finite3(v: [f64; 3], label: &str) -> Result<(), BrepError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(BrepError::DegenerateTopology(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], BrepError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len == 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} has zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

/// Builds a right-handed orthonormal basis `(u, v)` orthogonal to unit vector `n`.
pub(crate) fn orthonormal_basis(n: [f64; 3]) -> Result<([f64; 3], [f64; 3]), BrepError> {
    let seed = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(seed, n), "orthonormal u-axis")?;
    let v = normalize3(cross3(n, u), "orthonormal v-axis")?;
    Ok((u, v))
}

fn resolve_axis_frame(
    axis: [f64; 3],
    ref_dir: Option<[f64; 3]>,
    axis_label: &str,
    ref_label: &str,
) -> Result<([f64; 3], [f64; 3]), BrepError> {
    let unit_axis = normalize3(axis, axis_label)?;
    let unit_ref = match ref_dir {
        Some(r) => project_orthogonal_unit(r, unit_axis, ref_label)?,
        None => orthonormal_basis(unit_axis)?.0,
    };
    Ok((unit_axis, unit_ref))
}

#[inline]
fn angle_2d(x: f64, y: f64) -> f64 {
    if x == 0.0 && y == 0.0 {
        0.0
    } else {
        y.atan2(x).rem_euclid(TAU)
    }
}

fn project_orthogonal_unit(
    hint: [f64; 3],
    axis: [f64; 3],
    label: &str,
) -> Result<[f64; 3], BrepError> {
    check_finite3(hint, label)?;
    let proj = sub3(hint, scale3(axis, dot3(hint, axis)));
    normalize3(proj, label)
}

#[inline]
fn clamp_nurbs_param_within_tol(t: f64, u0: f64, u1: f64) -> f64 {
    let tol = 1e-12 * (u1 - u0).max(1.0);
    if t < u0 && u0 - t <= tol {
        u0
    } else if t > u1 && t - u1 <= tol {
        u1
    } else {
        t
    }
}

/// Classification tag for [`Curve`] variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CurveKind {
    /// Infinite 3D line.
    Line,
    /// 3D circular curve.
    Circle,
    /// 3D elliptical curve.
    Ellipse,
    /// Clamped 3D rational B-spline (NURBS) curve.
    Nurbs,
}

/// Analytic 3D curve primitives.
#[derive(Debug, Clone, PartialEq)]
pub enum Curve {
    /// Infinite 3D line `origin + t * dir`.
    Line {
        /// Base point at `t = 0`.
        origin: [f64; 3],
        /// Direction vector (unit length when built via [`Curve::line`]).
        dir: [f64; 3],
    },
    /// 3D circle `center + radius * (cos(t) * ref_dir + sin(t) * (axis x ref_dir))`.
    Circle {
        /// Center point of the circle.
        center: [f64; 3],
        /// Unit normal vector of the circle plane.
        axis: [f64; 3],
        /// Unit radial reference direction at `t = 0`.
        ref_dir: [f64; 3],
        /// Circle radius (`> 0`).
        radius: f64,
    },
    /// 3D ellipse `center + major_radius * cos(t) * major_dir + minor_radius * sin(t) * (axis x major_dir)`.
    Ellipse {
        /// Center point of the ellipse.
        center: [f64; 3],
        /// Unit normal vector of the ellipse plane.
        axis: [f64; 3],
        /// Unit semi-major axis direction at `t = 0`.
        major_dir: [f64; 3],
        /// Semi-major radius (`>= minor_radius > 0`).
        major_radius: f64,
        /// Semi-minor radius (`> 0`).
        minor_radius: f64,
    },
    /// Clamped 3D rational B-spline (NURBS) curve.
    Nurbs(NurbsCurve),
}

impl Curve {
    /// Constructs a validated unit-direction [`Curve::Line`].
    pub fn line(origin: [f64; 3], dir: [f64; 3]) -> Result<Self, BrepError> {
        check_finite3(origin, "line origin")?;
        let unit_dir = normalize3(dir, "line direction")?;
        Ok(Self::Line {
            origin,
            dir: unit_dir,
        })
    }

    /// Constructs a validated [`Curve::Circle`] with an automatically chosen `ref_dir` if `None`.
    pub fn circle(
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: Option<[f64; 3]>,
        radius: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(center, "circle center")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "circle radius must be finite and positive, got {radius}"
            )));
        }
        let (unit_axis, unit_ref) =
            resolve_axis_frame(axis, ref_dir, "circle axis", "circle ref_dir")?;
        Ok(Self::Circle {
            center,
            axis: unit_axis,
            ref_dir: unit_ref,
            radius,
        })
    }

    /// Constructs a validated [`Curve::Ellipse`].
    pub fn ellipse(
        center: [f64; 3],
        axis: [f64; 3],
        major_dir: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(center, "ellipse center")?;
        if !major_radius.is_finite()
            || !minor_radius.is_finite()
            || major_radius <= 0.0
            || minor_radius <= 0.0
        {
            return Err(BrepError::DegenerateTopology(format!(
                "ellipse radii must be positive and finite, got ({major_radius}, {minor_radius})"
            )));
        }
        let unit_axis = normalize3(axis, "ellipse axis")?;
        let unit_major = project_orthogonal_unit(major_dir, unit_axis, "ellipse major_dir")?;
        if major_radius < minor_radius {
            let swapped_major = cross3(unit_axis, unit_major);
            return Ok(Self::Ellipse {
                center,
                axis: unit_axis,
                major_dir: swapped_major,
                major_radius: minor_radius,
                minor_radius: major_radius,
            });
        }
        Ok(Self::Ellipse {
            center,
            axis: unit_axis,
            major_dir: unit_major,
            major_radius,
            minor_radius,
        })
    }

    /// Wraps a [`NurbsCurve`] as [`Curve::Nurbs`].
    #[inline]
    pub const fn nurbs(curve: NurbsCurve) -> Self {
        Self::Nurbs(curve)
    }

    /// Returns the [`CurveKind`] tag of this curve.
    #[inline]
    pub const fn kind(&self) -> CurveKind {
        match self {
            Self::Line { .. } => CurveKind::Line,
            Self::Circle { .. } => CurveKind::Circle,
            Self::Ellipse { .. } => CurveKind::Ellipse,
            Self::Nurbs(_) => CurveKind::Nurbs,
        }
    }

    /// Evaluates the 3D point on the curve at parameter `t`.
    pub fn eval(&self, t: f64) -> [f64; 3] {
        match self {
            Self::Line { origin, dir } => add3(*origin, scale3(*dir, t)),
            Self::Circle {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (s, c) = t.sin_cos();
                let radial = add3(scale3(*ref_dir, c), scale3(v_dir, s));
                add3(*center, scale3(radial, *radius))
            }
            Self::Ellipse {
                center,
                axis,
                major_dir,
                major_radius,
                minor_radius,
            } => {
                let minor_dir = cross3(*axis, *major_dir);
                let (s, c) = t.sin_cos();
                add3(
                    *center,
                    add3(
                        scale3(*major_dir, *major_radius * c),
                        scale3(minor_dir, *minor_radius * s),
                    ),
                )
            }
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                nc.eval(clamp_nurbs_param_within_tol(t, u0, u1))
                    .unwrap_or([f64::NAN; 3])
            }
        }
    }

    /// Evaluates the 3D point on the curve at parameter `t`, checking finiteness and domain.
    pub fn try_eval(&self, t: f64) -> Result<[f64; 3], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "curve parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                Ok(nc.eval(clamp_nurbs_param_within_tol(t, u0, u1))?)
            }
            _ => {
                let p = self.eval(t);
                check_finite3(p, "evaluated curve point")?;
                Ok(p)
            }
        }
    }

    /// Evaluates the first parametric derivative `dC/dt` at parameter `t`.
    pub fn derivative(&self, t: f64) -> [f64; 3] {
        match self {
            Self::Line { dir, .. } => *dir,
            Self::Circle {
                axis,
                ref_dir,
                radius,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (s, c) = t.sin_cos();
                scale3(add3(scale3(*ref_dir, -s), scale3(v_dir, c)), *radius)
            }
            Self::Ellipse {
                axis,
                major_dir,
                major_radius,
                minor_radius,
                ..
            } => {
                let minor_dir = cross3(*axis, *major_dir);
                let (s, c) = t.sin_cos();
                add3(
                    scale3(*major_dir, -(*major_radius) * s),
                    scale3(minor_dir, *minor_radius * c),
                )
            }
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                match nc.eval_derivatives(clamp_nurbs_param_within_tol(t, u0, u1), 1) {
                    Ok(d) => d.get(1).copied().unwrap_or([f64::NAN; 3]),
                    Err(_) => [f64::NAN; 3],
                }
            }
        }
    }

    /// Evaluates the first parametric derivative `dC/dt` at `t`, checking finiteness and domain.
    pub fn try_derivative(&self, t: f64) -> Result<[f64; 3], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "curve parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                let ders = nc.eval_derivatives(clamp_nurbs_param_within_tol(t, u0, u1), 1)?;
                ders.get(1).copied().ok_or_else(|| {
                    BrepError::Nurbs("missing first derivative from NurbsCurve".to_string())
                })
            }
            _ => {
                let d = self.derivative(t);
                check_finite3(d, "evaluated curve derivative")?;
                Ok(d)
            }
        }
    }

    /// Evaluates the unit tangent vector along the curve at parameter `t`.
    pub fn tangent(&self, t: f64) -> Result<[f64; 3], BrepError> {
        normalize3(self.try_derivative(t)?, "curve tangent")
    }

    /// Projects a 3D `point` onto the curve, returning `(parameter, closest_point)`.
    pub fn project(&self, point: [f64; 3]) -> Result<(f64, [f64; 3]), BrepError> {
        check_finite3(point, "projection point")?;
        match self {
            Self::Line { origin, dir } => {
                let denom = norm_sq3(*dir);
                if denom == 0.0 || !denom.is_finite() {
                    return Err(BrepError::DegenerateTopology(
                        "line direction has zero norm".to_string(),
                    ));
                }
                let t = dot3(sub3(point, *origin), *dir) / denom;
                Ok((t, self.eval(t)))
            }
            Self::Circle {
                center,
                axis,
                ref_dir,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let rel = sub3(point, *center);
                let x = dot3(rel, *ref_dir);
                let y = dot3(rel, v_dir);
                let t = angle_2d(x, y);
                Ok((t, self.eval(t)))
            }
            Self::Ellipse {
                center,
                axis,
                major_dir,
                major_radius,
                minor_radius,
            } => {
                let minor_dir = cross3(*axis, *major_dir);
                let rel = sub3(point, *center);
                let x = dot3(rel, *major_dir);
                let y = dot3(rel, minor_dir);
                let t = project_point_to_ellipse_2d(x, y, *major_radius, *minor_radius);
                Ok((t, self.eval(t)))
            }
            Self::Nurbs(nc) => {
                let (t, q, _) = nc.project_point(point, 1e-13)?;
                Ok((t, q))
            }
        }
    }
}

/// 2D parametric curve in surface `(u, v)` parameter space (`pcurve`).
#[derive(Debug, Clone, PartialEq)]
pub enum Curve2d {
    /// 2D parametric line `origin + t * dir`.
    Line {
        /// Base `(u, v)` point at `t = 0`.
        origin: [f64; 2],
        /// Direction vector in `(u, v)` space.
        dir: [f64; 2],
    },
    /// 2D circle `center + radius * (cos(t), sin(t))`.
    Circle {
        /// Circle center in `(u, v)` space.
        center: [f64; 2],
        /// Circle radius (`> 0`).
        radius: f64,
    },
    /// Clamped 2D rational B-spline (NURBS) curve.
    Nurbs(NurbsCurve2d),
}

impl Curve2d {
    /// Constructs a validated [`Curve2d::Line`] preserving `dir` scaling.
    pub fn line(origin: [f64; 2], dir: [f64; 2]) -> Result<Self, BrepError> {
        check_finite2(origin, "2D line origin")?;
        check_finite2(dir, "2D line direction")?;
        let len = dir[0].hypot(dir[1]);
        if !len.is_finite() || len == 0.0 {
            return Err(BrepError::DegenerateTopology(
                "2D line direction has zero length".to_string(),
            ));
        }
        Ok(Self::Line { origin, dir })
    }

    /// Constructs a validated [`Curve2d::Circle`].
    pub fn circle(center: [f64; 2], radius: f64) -> Result<Self, BrepError> {
        check_finite2(center, "2D circle center")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "2D circle radius must be finite and positive, got {radius}"
            )));
        }
        Ok(Self::Circle { center, radius })
    }

    /// Wraps a [`NurbsCurve2d`] as [`Curve2d::Nurbs`].
    #[inline]
    pub const fn nurbs(curve: NurbsCurve2d) -> Self {
        Self::Nurbs(curve)
    }

    /// Evaluates the 2D `(u, v)` parameter point at parameter `t`.
    pub fn eval(&self, t: f64) -> Result<[f64; 2], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "2D curve parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Line { origin, dir } => {
                check_finite2(*origin, "2D line origin")?;
                check_finite2(*dir, "2D line direction")?;
                Ok([origin[0] + t * dir[0], origin[1] + t * dir[1]])
            }
            Self::Circle { center, radius } => {
                check_finite2(*center, "2D circle center")?;
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "2D circle radius must be finite and positive, got {radius}"
                    )));
                }
                let (s, c) = t.sin_cos();
                Ok([center[0] + radius * c, center[1] + radius * s])
            }
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                Ok(nc.eval(clamp_nurbs_param_within_tol(t, u0, u1))?)
            }
        }
    }

    /// Evaluates the first parametric derivative `(du/dt, dv/dt)` at parameter `t`.
    pub fn eval_derivative(&self, t: f64) -> Result<[f64; 2], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "2D curve parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Line { dir, .. } => {
                check_finite2(*dir, "2D line direction")?;
                Ok(*dir)
            }
            Self::Circle { radius, .. } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "2D circle radius must be finite and positive, got {radius}"
                    )));
                }
                let (s, c) = t.sin_cos();
                Ok([-radius * s, radius * c])
            }
            Self::Nurbs(nc) => {
                let (u0, u1) = nc.domain();
                let ders = nc.eval_derivatives(clamp_nurbs_param_within_tol(t, u0, u1), 1)?;
                ders.get(1).copied().ok_or_else(|| {
                    BrepError::Nurbs("missing first derivative from NurbsCurve2d".to_string())
                })
            }
        }
    }
}

/// Global closest-point projection onto `(a * cos t, b * sin t)` with `a >= b > 0`
/// via Eberly's monotone rational bisection.
fn project_point_to_ellipse_2d(x: f64, y: f64, a: f64, b: f64) -> f64 {
    if (a - b).abs() <= TOL_DEGEN * a {
        return angle_2d(x, y);
    }

    let x0 = x.abs();
    let y0 = y.abs();

    let (cx0, cy0) = if y0 == 0.0 {
        let evolute_x = (a * a - b * b) / a;
        if x0 < evolute_x {
            let cx = (a * a * x0) / (a * a - b * b);
            let ratio = (cx / a).min(1.0);
            let cy = b * (1.0 - ratio * ratio).max(0.0).sqrt();
            (cx, cy)
        } else {
            (a, 0.0)
        }
    } else if x0 == 0.0 {
        (0.0, b)
    } else {
        let z0 = x0 / a;
        let z1 = y0 / b;
        let g = z0 * z0 + z1 * z1 - 1.0;
        if g.abs() <= 1e-15 {
            (x0, y0)
        } else {
            let r0 = (a / b) * (a / b);
            let eval_g = |t: f64| -> f64 {
                let p0 = (r0 * z0) / (t + r0 - 1.0);
                let p1 = z1 / t;
                p0 * p0 + p1 * p1 - 1.0
            };

            let (mut lo, mut hi) = if g < 0.0 {
                (z1.min(0.5 * (1.0 + z1)).max(1e-16), 1.0)
            } else {
                let bound = ((r0 * z0).hypot(z1)).max(1.0) + 1.0;
                (1.0, bound)
            };

            while eval_g(lo) < 0.0 && lo > 1e-300 {
                lo *= 0.5;
            }
            while eval_g(hi) > 0.0 {
                hi *= 2.0;
            }

            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if eval_g(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let t = 0.5 * (lo + hi);
            ((r0 * x0) / (t + r0 - 1.0), y0 / t)
        }
    };

    let cx = if x < 0.0 { -cx0 } else { cx0 };
    let cy = if y < 0.0 { -cy0 } else { cy0 };
    (cy / b).atan2(cx / a).rem_euclid(TAU)
}

/// Classification tag for [`Surface`] variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SurfaceKind {
    /// Planar surface.
    Plane,
    /// Circular cylindrical surface.
    Cylinder,
    /// Circular conical surface.
    Cone,
    /// Spherical surface.
    Sphere,
    /// Toroidal surface.
    Torus,
    /// Clamped rational B-spline (NURBS) surface.
    Nurbs,
}

/// Surface position and partial derivatives up to second order at `(u, v)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceDerivatives {
    /// Surface point `S(u, v)`.
    pub p: [f64; 3],
    /// First partial derivative `dS/du`.
    pub du: [f64; 3],
    /// First partial derivative `dS/dv`.
    pub dv: [f64; 3],
    /// Second partial derivative `d^2 S / du^2`.
    pub duu: [f64; 3],
    /// Mixed second partial derivative `d^2 S / du dv`.
    pub duv: [f64; 3],
    /// Second partial derivative `d^2 S / dv^2`.
    pub dvv: [f64; 3],
}

/// Analytic and NURBS 3D surface primitives.
#[derive(Debug, Clone, PartialEq)]
pub enum Surface {
    /// Infinite plane `origin + u * u_axis + v * v_axis`.
    Plane {
        /// Point lying on the plane (`(u, v) = (0, 0)`).
        origin: [f64; 3],
        /// Unit plane normal satisfying `u_axis x v_axis = normal`.
        normal: [f64; 3],
        /// Unit in-plane `u` tangent direction.
        u_axis: [f64; 3],
        /// Unit in-plane `v` tangent direction.
        v_axis: [f64; 3],
    },
    /// Infinite circular cylinder of `radius` around `(origin, axis)`.
    Cylinder {
        /// Base point on the cylinder axis at `v = 0`.
        origin: [f64; 3],
        /// Unit cylinder axis direction.
        axis: [f64; 3],
        /// Unit radial reference direction at `u = 0`.
        ref_dir: [f64; 3],
        /// Cylinder radius (`> 0`).
        radius: f64,
    },
    /// Circular cone expanding from `apex` along `axis` with half-angle `half_angle`.
    Cone {
        /// Cone apex point (`v = 0`).
        apex: [f64; 3],
        /// Unit cone axis direction.
        axis: [f64; 3],
        /// Unit radial reference direction at `u = 0`.
        ref_dir: [f64; 3],
        /// Half-angle in radians in `(0, pi/2)`.
        half_angle: f64,
    },
    /// Sphere of `radius` centered at `center`.
    Sphere {
        /// Sphere center point.
        center: [f64; 3],
        /// Unit polar axis (`v = +/- pi/2` at poles).
        axis: [f64; 3],
        /// Unit prime-meridian reference direction (`u = 0, v = 0`).
        ref_dir: [f64; 3],
        /// Sphere radius (`> 0`).
        radius: f64,
    },
    /// Torus with `major_radius` and `minor_radius` around `(center, axis)`.
    Torus {
        /// Torus center point.
        center: [f64; 3],
        /// Unit symmetry axis normal to the major circle plane.
        axis: [f64; 3],
        /// Unit reference direction in the major circle plane at `u = 0`.
        ref_dir: [f64; 3],
        /// Distance from torus center to minor tube centerline (`> 0`).
        major_radius: f64,
        /// Minor tube radius (`> 0`).
        minor_radius: f64,
    },
    /// Clamped 3D rational B-spline (NURBS) surface.
    Nurbs(NurbsSurface),
}

impl Surface {
    /// Constructs a validated [`Surface::Plane`] with right-handed `(u_axis, v_axis)` frame.
    pub fn plane(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, BrepError> {
        check_finite3(origin, "plane origin")?;
        let unit_n = normalize3(normal, "plane normal")?;
        let (u_axis, v_axis) = orthonormal_basis(unit_n)?;
        Ok(Self::Plane {
            origin,
            normal: unit_n,
            u_axis,
            v_axis,
        })
    }

    /// Constructs a validated [`Surface::Plane`] using an explicit `u_hint` direction.
    pub fn plane_with_u(
        origin: [f64; 3],
        normal: [f64; 3],
        u_hint: [f64; 3],
    ) -> Result<Self, BrepError> {
        check_finite3(origin, "plane origin")?;
        let unit_n = normalize3(normal, "plane normal")?;
        let u_axis = project_orthogonal_unit(u_hint, unit_n, "plane u_axis")?;
        let v_axis = normalize3(cross3(unit_n, u_axis), "plane v_axis")?;
        Ok(Self::Plane {
            origin,
            normal: unit_n,
            u_axis,
            v_axis,
        })
    }

    /// Constructs a validated [`Surface::Cylinder`].
    pub fn cylinder(
        origin: [f64; 3],
        axis: [f64; 3],
        ref_dir: Option<[f64; 3]>,
        radius: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(origin, "cylinder origin")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "cylinder radius must be positive and finite, got {radius}"
            )));
        }
        let (unit_axis, unit_ref) =
            resolve_axis_frame(axis, ref_dir, "cylinder axis", "cylinder ref_dir")?;
        Ok(Self::Cylinder {
            origin,
            axis: unit_axis,
            ref_dir: unit_ref,
            radius,
        })
    }

    /// Constructs a validated [`Surface::Cone`].
    pub fn cone(
        apex: [f64; 3],
        axis: [f64; 3],
        ref_dir: Option<[f64; 3]>,
        half_angle: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(apex, "cone apex")?;
        if !half_angle.is_finite() || half_angle <= 0.0 || half_angle >= FRAC_PI_2 {
            return Err(BrepError::DegenerateTopology(format!(
                "cone half_angle must be in (0, pi/2), got {half_angle}"
            )));
        }
        let (unit_axis, unit_ref) = resolve_axis_frame(axis, ref_dir, "cone axis", "cone ref_dir")?;
        Ok(Self::Cone {
            apex,
            axis: unit_axis,
            ref_dir: unit_ref,
            half_angle,
        })
    }

    /// Constructs a validated [`Surface::Sphere`].
    pub fn sphere(
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: Option<[f64; 3]>,
        radius: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(center, "sphere center")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "sphere radius must be positive and finite, got {radius}"
            )));
        }
        let (unit_axis, unit_ref) =
            resolve_axis_frame(axis, ref_dir, "sphere axis", "sphere ref_dir")?;
        Ok(Self::Sphere {
            center,
            axis: unit_axis,
            ref_dir: unit_ref,
            radius,
        })
    }

    /// Constructs a validated [`Surface::Torus`].
    pub fn torus(
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: Option<[f64; 3]>,
        major_radius: f64,
        minor_radius: f64,
    ) -> Result<Self, BrepError> {
        check_finite3(center, "torus center")?;
        if !major_radius.is_finite()
            || !minor_radius.is_finite()
            || major_radius <= 0.0
            || minor_radius <= 0.0
        {
            return Err(BrepError::DegenerateTopology(format!(
                "torus radii must be positive and finite, got ({major_radius}, {minor_radius})"
            )));
        }
        let (unit_axis, unit_ref) =
            resolve_axis_frame(axis, ref_dir, "torus axis", "torus ref_dir")?;
        Ok(Self::Torus {
            center,
            axis: unit_axis,
            ref_dir: unit_ref,
            major_radius,
            minor_radius,
        })
    }

    /// Wraps a [`NurbsSurface`] as [`Surface::Nurbs`].
    #[inline]
    pub const fn nurbs(surface: NurbsSurface) -> Self {
        Self::Nurbs(surface)
    }

    /// Returns the [`SurfaceKind`] tag of this surface.
    #[inline]
    pub const fn kind(&self) -> SurfaceKind {
        match self {
            Self::Plane { .. } => SurfaceKind::Plane,
            Self::Cylinder { .. } => SurfaceKind::Cylinder,
            Self::Cone { .. } => SurfaceKind::Cone,
            Self::Sphere { .. } => SurfaceKind::Sphere,
            Self::Torus { .. } => SurfaceKind::Torus,
            Self::Nurbs(_) => SurfaceKind::Nurbs,
        }
    }

    /// Evaluates the 3D surface point at parameters `(u, v)`.
    pub fn eval(&self, u: f64, v: f64) -> [f64; 3] {
        match self {
            Self::Plane {
                origin,
                u_axis,
                v_axis,
                ..
            } => add3(*origin, add3(scale3(*u_axis, u), scale3(*v_axis, v))),
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                add3(*origin, add3(scale3(radial, *radius), scale3(*axis, v)))
            }
            Self::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sa, ca) = half_angle.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let dir = add3(scale3(*axis, ca), scale3(radial, sa));
                add3(*apex, scale3(dir, v))
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let unit = add3(scale3(radial, cv), scale3(*axis, sv));
                add3(*center, scale3(unit, *radius))
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let r_ring = *major_radius + *minor_radius * cv;
                add3(
                    *center,
                    add3(scale3(radial, r_ring), scale3(*axis, *minor_radius * sv)),
                )
            }
            Self::Nurbs(ns) => {
                let (u_min, u_max) = ns.domain_u();
                let (v_min, v_max) = ns.domain_v();
                let uc = clamp_nurbs_param_within_tol(u, u_min, u_max);
                let vc = clamp_nurbs_param_within_tol(v, v_min, v_max);
                ns.eval(uc, vc).unwrap_or([f64::NAN; 3])
            }
        }
    }

    /// Evaluates the 3D surface point at `(u, v)`, checking finiteness and NURBS domain bounds.
    pub fn try_eval(&self, u: f64, v: f64) -> Result<[f64; 3], BrepError> {
        if !u.is_finite() || !v.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "surface parameters ({u}, {v}) must be finite"
            )));
        }
        match self {
            Self::Nurbs(ns) => {
                let (u_min, u_max) = ns.domain_u();
                let (v_min, v_max) = ns.domain_v();
                let u_clamped = clamp_nurbs_param_within_tol(u, u_min, u_max);
                let v_clamped = clamp_nurbs_param_within_tol(v, v_min, v_max);
                Ok(ns.eval(u_clamped, v_clamped)?)
            }
            _ => {
                let p = self.eval(u, v);
                check_finite3(p, "evaluated surface point")?;
                Ok(p)
            }
        }
    }

    /// Evaluates the outward unit surface normal at parameters `(u, v)`.
    pub fn normal(&self, u: f64, v: f64) -> [f64; 3] {
        match self {
            Self::Plane { normal, .. } => *normal,
            Self::Cylinder { axis, ref_dir, .. } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                add3(scale3(*ref_dir, cu), scale3(v_dir, su))
            }
            Self::Cone {
                axis,
                ref_dir,
                half_angle,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sa, ca) = half_angle.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let out = sub3(scale3(radial, ca), scale3(*axis, sa));
                if v < 0.0 { neg3(out) } else { out }
            }
            Self::Sphere { axis, ref_dir, .. } | Self::Torus { axis, ref_dir, .. } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                add3(scale3(radial, cv), scale3(*axis, sv))
            }
            Self::Nurbs(ns) => {
                let (u_min, u_max) = ns.domain_u();
                let (v_min, v_max) = ns.domain_v();
                let uc = clamp_nurbs_param_within_tol(u, u_min, u_max);
                let vc = clamp_nurbs_param_within_tol(v, v_min, v_max);
                ns.normal(uc, vc).unwrap_or([f64::NAN; 3])
            }
        }
    }

    /// Evaluates the unit surface normal at `(u, v)`, returning an error if degenerate or out of domain.
    pub fn try_normal(&self, u: f64, v: f64) -> Result<[f64; 3], BrepError> {
        if !u.is_finite() || !v.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "surface parameters ({u}, {v}) must be finite"
            )));
        }
        match self {
            Self::Nurbs(ns) => {
                let (u_min, u_max) = ns.domain_u();
                let (v_min, v_max) = ns.domain_v();
                let uc = clamp_nurbs_param_within_tol(u, u_min, u_max);
                let vc = clamp_nurbs_param_within_tol(v, v_min, v_max);
                Ok(ns.normal(uc, vc)?)
            }
            _ => normalize3(self.normal(u, v), "surface normal"),
        }
    }

    /// Evaluates surface position and partial derivatives up to second order at `(u, v)`.
    pub fn derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives, BrepError> {
        if !u.is_finite() || !v.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "surface parameters ({u}, {v}) must be finite"
            )));
        }
        match self {
            Self::Plane {
                origin,
                u_axis,
                v_axis,
                ..
            } => Ok(SurfaceDerivatives {
                p: add3(*origin, add3(scale3(*u_axis, u), scale3(*v_axis, v))),
                du: *u_axis,
                dv: *v_axis,
                duu: [0.0, 0.0, 0.0],
                duv: [0.0, 0.0, 0.0],
                dvv: [0.0, 0.0, 0.0],
            }),
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let tang_u = add3(scale3(*ref_dir, -su), scale3(v_dir, cu));
                Ok(SurfaceDerivatives {
                    p: add3(*origin, add3(scale3(radial, *radius), scale3(*axis, v))),
                    du: scale3(tang_u, *radius),
                    dv: *axis,
                    duu: scale3(radial, -(*radius)),
                    duv: [0.0, 0.0, 0.0],
                    dvv: [0.0, 0.0, 0.0],
                })
            }
            Self::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sa, ca) = half_angle.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let tang_u = add3(scale3(*ref_dir, -su), scale3(v_dir, cu));
                let dir = add3(scale3(*axis, ca), scale3(radial, sa));
                Ok(SurfaceDerivatives {
                    p: add3(*apex, scale3(dir, v)),
                    du: scale3(tang_u, v * sa),
                    dv: dir,
                    duu: scale3(radial, -(v * sa)),
                    duv: scale3(tang_u, sa),
                    dvv: [0.0, 0.0, 0.0],
                })
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let tang_u = add3(scale3(*ref_dir, -su), scale3(v_dir, cu));
                let unit = add3(scale3(radial, cv), scale3(*axis, sv));
                let d_unit_dv = sub3(scale3(*axis, cv), scale3(radial, sv));
                Ok(SurfaceDerivatives {
                    p: add3(*center, scale3(unit, *radius)),
                    du: scale3(tang_u, *radius * cv),
                    dv: scale3(d_unit_dv, *radius),
                    duu: scale3(radial, -(*radius * cv)),
                    duv: scale3(tang_u, -(*radius * sv)),
                    dvv: scale3(unit, -(*radius)),
                })
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let tang_u = add3(scale3(*ref_dir, -su), scale3(v_dir, cu));
                let r_ring = *major_radius + *minor_radius * cv;
                Ok(SurfaceDerivatives {
                    p: add3(
                        *center,
                        add3(scale3(radial, r_ring), scale3(*axis, *minor_radius * sv)),
                    ),
                    du: scale3(tang_u, r_ring),
                    dv: add3(
                        scale3(radial, -(*minor_radius * sv)),
                        scale3(*axis, *minor_radius * cv),
                    ),
                    duu: scale3(radial, -r_ring),
                    duv: scale3(tang_u, -(*minor_radius * sv)),
                    dvv: add3(
                        scale3(radial, -(*minor_radius * cv)),
                        scale3(*axis, -(*minor_radius * sv)),
                    ),
                })
            }
            Self::Nurbs(ns) => {
                let (u_min, u_max) = ns.domain_u();
                let (v_min, v_max) = ns.domain_v();
                let uc = clamp_nurbs_param_within_tol(u, u_min, u_max);
                let vc = clamp_nurbs_param_within_tol(v, v_min, v_max);
                let skl = ns.eval_derivatives(uc, vc, 2)?;
                Ok(SurfaceDerivatives {
                    p: skl[0][0],
                    du: skl[1][0],
                    dv: skl[0][1],
                    duu: skl[2][0],
                    duv: skl[1][1],
                    dvv: skl[0][2],
                })
            }
        }
    }

    /// Offsets this surface along its outward normal by `distance`.
    pub fn offset(&self, distance: f64) -> Result<Self, BrepError> {
        if !distance.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "surface offset distance must be finite, got {distance}"
            )));
        }
        if distance == 0.0 {
            return Ok(self.clone());
        }
        match self {
            Self::Plane {
                origin,
                normal,
                u_axis,
                v_axis,
            } => {
                let shifted = add3(*origin, scale3(*normal, distance));
                check_finite3(shifted, "offset plane origin")?;
                Ok(Self::Plane {
                    origin: shifted,
                    normal: *normal,
                    u_axis: *u_axis,
                    v_axis: *v_axis,
                })
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let new_r = *radius + distance;
                if !new_r.is_finite() || new_r <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "offset cylinder radius must stay positive, got {new_r}"
                    )));
                }
                Ok(Self::Cylinder {
                    origin: *origin,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    radius: new_r,
                })
            }
            Self::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                // Moving apex along -axis by d/sin(alpha) shifts every positive ruling along N by +d.
                let new_apex = sub3(*apex, scale3(*axis, distance / half_angle.sin()));
                check_finite3(new_apex, "offset cone apex")?;
                Ok(Self::Cone {
                    apex: new_apex,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    half_angle: *half_angle,
                })
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let new_r = *radius + distance;
                if !new_r.is_finite() || new_r <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "offset sphere radius must stay positive, got {new_r}"
                    )));
                }
                Ok(Self::Sphere {
                    center: *center,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    radius: new_r,
                })
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let new_r = *minor_radius + distance;
                if !new_r.is_finite() || new_r <= 0.0 || new_r >= *major_radius {
                    return Err(BrepError::SelfIntersectingOffset(format!(
                        "offset torus minor_radius ({new_r}) must lie strictly in (0, major_radius={major_radius})"
                    )));
                }
                Ok(Self::Torus {
                    center: *center,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    major_radius: *major_radius,
                    minor_radius: new_r,
                })
            }
            Self::Nurbs(ns) => offset_nurbs_surface(ns, distance),
        }
    }

    /// Projects a 3D `point` onto the surface parameter domain `(u, v)`.
    pub fn uv_project(&self, point: [f64; 3]) -> Result<(f64, f64), BrepError> {
        check_finite3(point, "surface projection point")?;
        match self {
            Self::Plane {
                origin,
                u_axis,
                v_axis,
                ..
            } => {
                let d = sub3(point, *origin);
                Ok((dot3(d, *u_axis), dot3(d, *v_axis)))
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let d = sub3(point, *origin);
                let v = dot3(d, *axis);
                let x = dot3(d, *ref_dir);
                let y = dot3(d, v_dir);
                let u = angle_2d(x, y);
                Ok((u, v))
            }
            Self::Cone {
                apex,
                axis,
                ref_dir,
                half_angle,
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let d = sub3(point, *apex);
                let x = dot3(d, *ref_dir);
                let y = dot3(d, v_dir);
                let z = dot3(d, *axis);
                let rho = x.hypot(y);
                let u = angle_2d(x, y);
                let (sa, ca) = half_angle.sin_cos();
                let v = z * ca + rho * sa;
                Ok((u, v))
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let d = sub3(point, *center);
                let x = dot3(d, *ref_dir);
                let y = dot3(d, v_dir);
                let z = dot3(d, *axis);
                let rho = x.hypot(y);
                let u = angle_2d(x, y);
                let v = z.atan2(rho);
                Ok((u, v))
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                ..
            } => {
                let v_dir = cross3(*axis, *ref_dir);
                let d = sub3(point, *center);
                let x = dot3(d, *ref_dir);
                let y = dot3(d, v_dir);
                let z = dot3(d, *axis);
                let rho = x.hypot(y);
                let u = angle_2d(x, y);
                let v = z.atan2(rho - *major_radius).rem_euclid(TAU);
                Ok((u, v))
            }
            Self::Nurbs(ns) => {
                let (u, v, _, _) = ns.uv_project(point, 1e-13)?;
                Ok((u, v))
            }
        }
    }

    /// Converts a [`Surface::Plane`] into an exact [`ExactPlane`].
    ///
    /// Returns [`BrepError::UnsupportedSurface`] for non-planar surfaces.
    pub fn to_exact_plane(&self) -> Result<ExactPlane, BrepError> {
        match self {
            Self::Plane { origin, normal, .. } => {
                let o = [
                    ExactRational::from_f64(origin[0])?,
                    ExactRational::from_f64(origin[1])?,
                    ExactRational::from_f64(origin[2])?,
                ];
                let n = [
                    ExactRational::from_f64(normal[0])?,
                    ExactRational::from_f64(normal[1])?,
                    ExactRational::from_f64(normal[2])?,
                ];
                Ok(ExactPlane::from_point_normal(&o, &n)?)
            }
            other => Err(BrepError::UnsupportedSurface(format!(
                "to_exact_plane only supports Plane, got {:?}",
                other.kind()
            ))),
        }
    }
}

fn offset_nurbs_surface(ns: &NurbsSurface, distance: f64) -> Result<Surface, BrepError> {
    const OFFSET_RESIDUAL_TOL: f64 = 1e-7;
    const MAX_AXIS_SAMPLES: usize = 97;

    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    check_nurbs_offset_foldback(ns, distance, u_min, u_max, v_min, v_max)?;
    let mut us = initial_offset_axis_params(ns.knots_u(), u_min, u_max, ns.degree_u(), ns.num_u());
    let mut vs = initial_offset_axis_params(ns.knots_v(), v_min, v_max, ns.degree_v(), ns.num_v());

    let mut best_surf: Option<NurbsSurface> = None;

    for _pass in 0..8 {
        let nu = us.len();
        let nv = vs.len();
        let mut grid = Vec::with_capacity(nu);
        for &u in &us {
            let mut row = Vec::with_capacity(nv);
            for &v in &vs {
                row.push(eval_nurbs_offset_point(ns, u, v, distance)?);
            }
            grid.push(row);
        }

        let deg_u = 3usize.min(nu - 1);
        let deg_v = 3usize.min(nv - 1);
        let offset_surf = NurbsSurface::interpolate(&grid, deg_u, deg_v)?;

        let (u_bar, v_bar) = averaged_grid_centripetal_params(&grid);
        let mut err_u = vec![0.0_f64; nu - 1];
        let mut err_v = vec![0.0_f64; nv - 1];
        let mut max_err = 0.0_f64;

        for iu in 0..(nu - 1) {
            let u_mid = 0.5 * (us[iu] + us[iu + 1]);
            let u_off = 0.5 * (u_bar[iu] + u_bar[iu + 1]);
            for iv in 0..(nv - 1) {
                let v_mid = 0.5 * (vs[iv] + vs[iv + 1]);
                let v_off = 0.5 * (v_bar[iv] + v_bar[iv + 1]);
                let p_exact = eval_nurbs_offset_point(ns, u_mid, v_mid, distance)?;
                let p_approx = offset_surf.eval(u_off, v_off)?;
                let mut err = norm3(sub3(p_exact, p_approx));
                if err > OFFSET_RESIDUAL_TOL {
                    err = err.min(local_project_nurbs_err(&offset_surf, p_exact, u_off, v_off));
                }
                if err > max_err {
                    max_err = err;
                }
                if err > err_u[iu] {
                    err_u[iu] = err;
                }
                if err > err_v[iv] {
                    err_v[iv] = err;
                }
            }
        }

        if max_err < OFFSET_RESIDUAL_TOL {
            return Ok(Surface::Nurbs(offset_surf));
        }

        best_surf = Some(offset_surf);
        let next_us = refine_axis_params(&us, &err_u, OFFSET_RESIDUAL_TOL, MAX_AXIS_SAMPLES);
        let next_vs = refine_axis_params(&vs, &err_v, OFFSET_RESIDUAL_TOL, MAX_AXIS_SAMPLES);
        if next_us.len() == us.len() && next_vs.len() == vs.len() {
            break;
        }
        us = next_us;
        vs = next_vs;
    }

    match best_surf {
        Some(s) => Ok(Surface::Nurbs(s)),
        None => Err(BrepError::DegenerateTopology(
            "failed to construct adaptive NURBS offset surface".to_string(),
        )),
    }
}

fn check_nurbs_offset_foldback(
    ns: &NurbsSurface,
    distance: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
) -> Result<(), BrepError> {
    const CHECK_SAMPLES: usize = 16;
    let abs_d = distance.abs();
    for iu in 0..=CHECK_SAMPLES {
        let u = u_min + (u_max - u_min) * ((iu as f64) / (CHECK_SAMPLES as f64));
        for iv in 0..=CHECK_SAMPLES {
            let v = v_min + (v_max - v_min) * ((iv as f64) / (CHECK_SAMPLES as f64));
            let Ok((k1, k2)) = ns.principal_curvatures(u, v) else {
                continue;
            };
            for k in [k1, k2] {
                if k.is_finite() && k * distance > 0.0 {
                    let min_radius = 1.0 / k.abs();
                    if min_radius <= abs_d + 1e-12 {
                        return Err(BrepError::SelfIntersectingOffset(format!(
                            "NURBS offset distance {distance} folds surface at ({u:.4}, {v:.4}): \
                             min radius of curvature {min_radius:.6} <= |distance| ({abs_d:.6})"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn initial_offset_axis_params(
    knots: &[f64],
    d_min: f64,
    d_max: f64,
    degree: usize,
    num_ctrl: usize,
) -> Vec<f64> {
    let mut breaks = vec![d_min];
    for &k in knots {
        if k > *breaks.last().unwrap_or(&d_min) + 1e-12 && k < d_max - 1e-12 {
            breaks.push(k);
        }
    }
    breaks.push(d_max);
    let n_spans = breaks.len().saturating_sub(1).max(1);
    let min_total = (num_ctrl * 2).clamp(8, 24);
    let sub_per_span = (degree + 1)
        .max(3)
        .max(min_total.div_ceil(n_spans))
        .min((32 / n_spans).max(2));
    let mut out = Vec::with_capacity(n_spans * sub_per_span + 1);
    for (idx, w) in breaks.windows(2).enumerate() {
        let start = usize::from(idx > 0);
        for s in start..=sub_per_span {
            out.push(w[0] + (w[1] - w[0]) * ((s as f64) / (sub_per_span as f64)));
        }
    }
    out
}

fn refine_axis_params(
    params: &[f64],
    interval_err: &[f64],
    tol: f64,
    max_samples: usize,
) -> Vec<f64> {
    let budget = max_samples.saturating_sub(params.len());
    if budget == 0 {
        return params.to_vec();
    }
    let axis_max = interval_err.iter().copied().fold(0.0_f64, f64::max);
    let mark_thresh = (0.25 * axis_max).max(tol);
    let mut candidates: Vec<(usize, f64)> = interval_err
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e > mark_thresh)
        .map(|(i, &e)| (i, e))
        .collect();
    if candidates.is_empty() {
        candidates = interval_err
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e > tol)
            .map(|(i, &e)| (i, e))
            .collect();
    }
    // Refine the worst-error intervals first so adaptive resolution clusters at curvature jumps.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(budget);
    let mut split_flags = vec![false; interval_err.len()];
    for (idx, _) in candidates {
        split_flags[idx] = true;
    }
    let mut out = Vec::with_capacity(params.len() + budget);
    out.push(params[0]);
    for (i, w) in params.windows(2).enumerate() {
        if split_flags[i] {
            out.push(0.5 * (w[0] + w[1]));
        }
        out.push(w[1]);
    }
    out
}

fn eval_nurbs_offset_point(
    ns: &NurbsSurface,
    u: f64,
    v: f64,
    distance: f64,
) -> Result<[f64; 3], BrepError> {
    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    let du_eps = 1e-5 * (u_max - u_min);
    let dv_eps = 1e-5 * (v_max - v_min);
    let p = ns.eval(u, v)?;
    let n = match ns.normal(u, v) {
        Ok(n) => n,
        Err(_) => {
            let u_probe = if (u - u_min).abs() <= du_eps {
                u_min + du_eps
            } else if (u_max - u).abs() <= du_eps {
                u_max - du_eps
            } else {
                u
            };
            let v_probe = if (v - v_min).abs() <= dv_eps {
                v_min + dv_eps
            } else if (v_max - v).abs() <= dv_eps {
                v_max - dv_eps
            } else {
                v
            };
            if let Ok(n_in) = ns.normal(u_probe, v_probe) {
                n_in
            } else {
                let mut acc = [0.0, 0.0, 0.0];
                for k in 0..8 {
                    let s = (k as f64 + 0.5) / 8.0;
                    let vk = v_min + (v_max - v_min) * s;
                    if let Ok(nk) = ns.normal(u_probe, vk) {
                        acc = add3(acc, nk);
                    }
                }
                normalize3(acc, "NURBS pole offset normal")?
            }
        }
    };
    Ok(add3(p, scale3(n, distance)))
}

fn averaged_grid_centripetal_params(grid: &[Vec<[f64; 3]>]) -> (Vec<f64>, Vec<f64>) {
    let nu = grid.len();
    let nv = grid[0].len();
    let mut u_bar = vec![0.0_f64; nu];
    let mut u_count = 0usize;
    for j in 0..nv {
        let mut chord = vec![0.0_f64; nu];
        for i in 1..nu {
            chord[i] = chord[i - 1] + norm3(sub3(grid[i][j], grid[i - 1][j])).sqrt();
        }
        let total = chord[nu - 1];
        if total > 1e-14 {
            for i in 1..nu {
                u_bar[i] += chord[i] / total;
            }
            u_count += 1;
        }
    }
    if u_count > 0 {
        for val in &mut u_bar[1..nu - 1] {
            *val /= u_count as f64;
        }
        u_bar[nu - 1] = 1.0;
    } else {
        for (i, val) in u_bar.iter_mut().enumerate() {
            *val = (i as f64) / ((nu - 1) as f64);
        }
    }

    let mut v_bar = vec![0.0_f64; nv];
    let mut v_count = 0usize;
    for row in grid {
        let mut chord = vec![0.0_f64; nv];
        for j in 1..nv {
            chord[j] = chord[j - 1] + norm3(sub3(row[j], row[j - 1])).sqrt();
        }
        let total = chord[nv - 1];
        if total > 1e-14 {
            for j in 1..nv {
                v_bar[j] += chord[j] / total;
            }
            v_count += 1;
        }
    }
    if v_count > 0 {
        for val in &mut v_bar[1..nv - 1] {
            *val /= v_count as f64;
        }
        v_bar[nv - 1] = 1.0;
    } else {
        for (j, val) in v_bar.iter_mut().enumerate() {
            *val = (j as f64) / ((nv - 1) as f64);
        }
    }

    (u_bar, v_bar)
}

fn local_project_nurbs_err(surf: &NurbsSurface, target: [f64; 3], init_u: f64, init_v: f64) -> f64 {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let mut u = init_u.clamp(u0, u1);
    let mut v = init_v.clamp(v0, v1);
    let mut best = f64::INFINITY;
    for _ in 0..8 {
        let Ok(ders) = surf.eval_derivatives(u, v, 1) else {
            break;
        };
        let p = ders[0][0];
        let du = ders[1][0];
        let dv = ders[0][1];
        let r = sub3(p, target);
        let dist = norm3(r);
        if dist < best {
            best = dist;
        }
        if dist <= 1e-12 {
            break;
        }
        let j_uu = dot3(du, du) + 1e-14;
        let j_vv = dot3(dv, dv) + 1e-14;
        let j_uv = dot3(du, dv);
        let g_u = dot3(r, du);
        let g_v = dot3(r, dv);
        let det = j_uu * j_vv - j_uv * j_uv;
        if det.abs() <= 1e-28 {
            break;
        }
        let step_u = (-g_u * j_vv + g_v * j_uv) / det;
        let step_v = (-j_uu * g_v + j_uv * g_u) / det;
        let nu = (u + step_u).clamp(u0, u1);
        let nv = (v + step_v).clamp(v0, v1);
        if (nu - u).abs() <= 1e-14 && (nv - v).abs() <= 1e-14 {
            break;
        }
        u = nu;
        v = nv;
    }
    best
}

/// Closed-form result of intersecting two planes.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanePlaneIntersection {
    /// Parallel separated planes with no intersection.
    None,
    /// Coincident planes occupying the same 3D plane.
    Coincident,
    /// Transverse intersection along an infinite 3D line.
    Line(Curve),
}

/// Closed-form result of intersecting a line with a plane.
#[derive(Debug, Clone, PartialEq)]
pub enum LinePlaneIntersection {
    /// Line is parallel to the plane and does not lie on it.
    None,
    /// Line lies completely inside the plane.
    Coincident,
    /// Transverse intersection at parameter `t` and 3D `point`.
    Point {
        /// Curve parameter on the input line.
        t: f64,
        /// Exact intersection point in 3D.
        point: [f64; 3],
    },
}

/// Closed-form result of intersecting a line with a quadric surface (sphere or cylinder).
#[derive(Debug, Clone, PartialEq)]
pub enum LineQuadricIntersection {
    /// No real intersection points.
    None,
    /// Line is an exact ruling lying completely on the quadric surface.
    Coincident,
    /// Line is tangent to the surface at a single point.
    Tangent {
        /// Curve parameter on the input line.
        t: f64,
        /// Tangent contact point in 3D.
        point: [f64; 3],
    },
    /// Line pierces the surface at two distinct points ordered `t1 < t2`.
    TwoPoints {
        /// Smaller curve parameter on the input line.
        t1: f64,
        /// First intersection point.
        p1: [f64; 3],
        /// Larger curve parameter on the input line.
        t2: f64,
        /// Second intersection point.
        p2: [f64; 3],
    },
}

/// Closed-form result of intersecting a plane with a sphere.
#[derive(Debug, Clone, PartialEq)]
pub enum PlaneSphereIntersection {
    /// Plane does not intersect the sphere.
    None,
    /// Plane is tangent to the sphere at one point.
    TangentPoint([f64; 3]),
    /// Plane slices the sphere in a circle.
    Circle(Curve),
}

/// Closed-form result of intersecting a plane with a circular cylinder.
#[derive(Debug, Clone, PartialEq)]
pub enum PlaneCylinderIntersection {
    /// Plane parallel to cylinder axis outside radius `r`.
    None,
    /// Plane parallel and tangent to cylinder along one ruling line.
    TangentLine(Curve),
    /// Plane parallel to cylinder axis cutting two parallel ruling lines.
    TwoLines(Curve, Curve),
    /// Plane perpendicular to cylinder axis cutting a circle of radius `r`.
    Circle(Curve),
    /// Oblique plane cutting an ellipse on the cylinder.
    Ellipse(Curve),
}

/// Computes the closed-form intersection of two [`Surface::Plane`] surfaces.
pub fn intersect_plane_plane(
    a: &Surface,
    b: &Surface,
) -> Result<PlanePlaneIntersection, BrepError> {
    let (
        Surface::Plane {
            origin: o1,
            normal: n1,
            ..
        },
        Surface::Plane {
            origin: o2,
            normal: n2,
            ..
        },
    ) = (a, b)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_plane_plane requires two Plane surfaces".to_string(),
        ));
    };

    let cross = cross3(*n1, *n2);
    let cross_norm = norm3(cross);
    let n1_norm = norm3(*n1);
    let n2_norm = norm3(*n2);
    if cross_norm <= TOL_DEGEN * n1_norm * n2_norm {
        let sep = dot3(sub3(*o2, *o1), *n1).abs();
        let scale = dot3(*o1, *n1).abs().max(dot3(*o2, *n1).abs()).max(1.0) * n1_norm;
        if sep <= TOL_DEGEN * scale {
            return Ok(PlanePlaneIntersection::Coincident);
        }
        return Ok(PlanePlaneIntersection::None);
    }

    let s11 = dot3(*n1, *n1);
    let s22 = dot3(*n2, *n2);
    let s12 = dot3(*n1, *n2);
    let det = s11 * s22 - s12 * s12;
    let k1 = dot3(*n1, *o1);
    let k2 = dot3(*n2, *o2);
    let alpha = (k1 * s22 - k2 * s12) / det;
    let beta = (k2 * s11 - k1 * s12) / det;
    let p0 = add3(scale3(*n1, alpha), scale3(*n2, beta));
    Ok(PlanePlaneIntersection::Line(Curve::line(p0, cross)?))
}

/// Computes the closed-form intersection of a [`Curve::Line`] and a [`Surface::Plane`].
pub fn intersect_line_plane(
    line: &Curve,
    plane: &Surface,
) -> Result<LinePlaneIntersection, BrepError> {
    let (
        Curve::Line { origin, dir },
        Surface::Plane {
            origin: p0,
            normal: n,
            ..
        },
    ) = (line, plane)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_line_plane requires Line and Plane".to_string(),
        ));
    };

    let d_norm = norm3(*dir);
    let n_norm = norm3(*n);
    if d_norm == 0.0 || n_norm == 0.0 {
        return Err(BrepError::DegenerateTopology(
            "zero direction or normal in intersect_line_plane".to_string(),
        ));
    }

    let denom = dot3(*n, *dir);
    let numer = dot3(*n, sub3(*p0, *origin));
    if denom.abs() <= TOL_DEGEN * n_norm * d_norm {
        let scale = dot3(*p0, *n).abs().max(dot3(*origin, *n).abs()).max(1.0);
        if numer.abs() <= TOL_DEGEN * n_norm * scale {
            return Ok(LinePlaneIntersection::Coincident);
        }
        return Ok(LinePlaneIntersection::None);
    }

    let t = numer / denom;
    let point = add3(*origin, scale3(*dir, t));
    Ok(LinePlaneIntersection::Point { t, point })
}

/// Computes the closed-form intersection of a [`Curve::Line`] and a [`Surface::Sphere`].
pub fn intersect_line_sphere(
    line: &Curve,
    sphere: &Surface,
) -> Result<LineQuadricIntersection, BrepError> {
    let (Curve::Line { origin, dir }, Surface::Sphere { center, radius, .. }) = (line, sphere)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_line_sphere requires Line and Sphere".to_string(),
        ));
    };

    let aa = norm_sq3(*dir);
    if aa == 0.0 || !aa.is_finite() {
        return Err(BrepError::DegenerateTopology(
            "zero line direction in intersect_line_sphere".to_string(),
        ));
    }
    let m = sub3(*origin, *center);
    let t_mid = -dot3(m, *dir) / aa;
    let q = add3(*origin, scale3(*dir, t_mid));
    let d_perp_sq = norm_sq3(sub3(q, *center));
    let r2 = *radius * *radius;
    let delta = r2 - d_perp_sq;
    let tol = TOL_DEGEN * r2;

    if delta < -tol {
        Ok(LineQuadricIntersection::None)
    } else if delta.abs() <= tol {
        Ok(LineQuadricIntersection::Tangent { t: t_mid, point: q })
    } else {
        let dt = (delta / aa).sqrt();
        let t1 = t_mid - dt;
        let t2 = t_mid + dt;
        Ok(LineQuadricIntersection::TwoPoints {
            t1,
            p1: add3(*origin, scale3(*dir, t1)),
            t2,
            p2: add3(*origin, scale3(*dir, t2)),
        })
    }
}

/// Computes the closed-form intersection of a [`Curve::Line`] and a [`Surface::Cylinder`].
pub fn intersect_line_cylinder(
    line: &Curve,
    cylinder: &Surface,
) -> Result<LineQuadricIntersection, BrepError> {
    let (
        Curve::Line { origin, dir },
        Surface::Cylinder {
            origin: c0,
            axis,
            radius,
            ..
        },
    ) = (line, cylinder)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_line_cylinder requires Line and Cylinder".to_string(),
        ));
    };

    let dd = norm_sq3(*dir);
    if dd == 0.0 || !dd.is_finite() {
        return Err(BrepError::DegenerateTopology(
            "zero line direction in intersect_line_cylinder".to_string(),
        ));
    }

    let rel = sub3(*origin, *c0);
    let m = sub3(rel, scale3(*axis, dot3(rel, *axis)));
    let d_perp = sub3(*dir, scale3(*axis, dot3(*dir, *axis)));
    let aa = norm_sq3(d_perp);
    let r2 = *radius * *radius;
    let tol = TOL_DEGEN * r2;

    if aa <= TOL_DEGEN * TOL_DEGEN * dd {
        let dr_sq = norm_sq3(m);
        if (dr_sq - r2).abs() <= tol {
            return Ok(LineQuadricIntersection::Coincident);
        }
        return Ok(LineQuadricIntersection::None);
    }

    let t_mid = -dot3(m, d_perp) / aa;
    let m_mid = add3(m, scale3(d_perp, t_mid));
    let d_perp_sq = norm_sq3(m_mid);
    let delta = r2 - d_perp_sq;

    if delta < -tol {
        Ok(LineQuadricIntersection::None)
    } else if delta.abs() <= tol {
        Ok(LineQuadricIntersection::Tangent {
            t: t_mid,
            point: add3(*origin, scale3(*dir, t_mid)),
        })
    } else {
        let dt = (delta / aa).sqrt();
        let t1 = t_mid - dt;
        let t2 = t_mid + dt;
        Ok(LineQuadricIntersection::TwoPoints {
            t1,
            p1: add3(*origin, scale3(*dir, t1)),
            t2,
            p2: add3(*origin, scale3(*dir, t2)),
        })
    }
}

/// Computes the closed-form intersection of a [`Surface::Plane`] and a [`Surface::Sphere`].
pub fn intersect_plane_sphere(
    plane: &Surface,
    sphere: &Surface,
) -> Result<PlaneSphereIntersection, BrepError> {
    let (
        Surface::Plane {
            origin: p0,
            normal: n,
            ..
        },
        Surface::Sphere { center, radius, .. },
    ) = (plane, sphere)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_plane_sphere requires Plane and Sphere".to_string(),
        ));
    };

    let unit_n = normalize3(*n, "plane normal")?;
    let h = dot3(sub3(*center, *p0), unit_n);
    let c_proj = sub3(*center, scale3(unit_n, h));
    let abs_h = h.abs();
    let tol = TOL_DEGEN * *radius;

    if abs_h > *radius + tol {
        Ok(PlaneSphereIntersection::None)
    } else if (abs_h - *radius).abs() <= tol {
        Ok(PlaneSphereIntersection::TangentPoint(c_proj))
    } else {
        let circle_r = (*radius * *radius - h * h).max(0.0).sqrt();
        Ok(PlaneSphereIntersection::Circle(Curve::circle(
            c_proj, unit_n, None, circle_r,
        )?))
    }
}

/// Computes the closed-form intersection of a [`Surface::Plane`] and a [`Surface::Cylinder`].
pub fn intersect_plane_cylinder(
    plane: &Surface,
    cylinder: &Surface,
) -> Result<PlaneCylinderIntersection, BrepError> {
    let (
        Surface::Plane {
            origin: p0,
            normal: n,
            u_axis,
            ..
        },
        Surface::Cylinder {
            origin: c0,
            axis,
            radius,
            ..
        },
    ) = (plane, cylinder)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_plane_cylinder requires Plane and Cylinder".to_string(),
        ));
    };

    let unit_n = normalize3(*n, "plane normal")?;
    let unit_a = normalize3(*axis, "cylinder axis")?;
    let cos_theta = dot3(unit_n, unit_a);

    if cos_theta.abs() <= TOL_DEGEN {
        let dist = dot3(sub3(*c0, *p0), unit_n);
        let q = sub3(*c0, scale3(unit_n, dist));
        let abs_d = dist.abs();
        let tol = TOL_DEGEN * *radius;
        if abs_d > *radius + tol {
            return Ok(PlaneCylinderIntersection::None);
        }
        if (abs_d - *radius).abs() <= tol {
            return Ok(PlaneCylinderIntersection::TangentLine(Curve::line(
                q, unit_a,
            )?));
        }
        let w_dir = normalize3(cross3(unit_a, unit_n), "cylinder ruling offset")?;
        let w = (*radius * *radius - dist * dist).max(0.0).sqrt();
        let l1 = Curve::line(add3(q, scale3(w_dir, w)), unit_a)?;
        let l2 = Curve::line(sub3(q, scale3(w_dir, w)), unit_a)?;
        return Ok(PlaneCylinderIntersection::TwoLines(l1, l2));
    }

    let t = dot3(sub3(*p0, *c0), unit_n) / cos_theta;
    let center = add3(*c0, scale3(unit_a, t));
    let sin_sq = (1.0 - cos_theta * cos_theta).max(0.0);
    if sin_sq <= TOL_DEGEN * TOL_DEGEN {
        return Ok(PlaneCylinderIntersection::Circle(Curve::circle(
            center,
            unit_n,
            Some(*u_axis),
            *radius,
        )?));
    }

    let v_minor = normalize3(cross3(unit_n, unit_a), "ellipse minor axis")?;
    let u_major = normalize3(cross3(v_minor, unit_n), "ellipse major axis")?;
    let a_major = *radius / cos_theta.abs();
    Ok(PlaneCylinderIntersection::Ellipse(Curve::ellipse(
        center, unit_n, u_major, a_major, *radius,
    )?))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_4, PI};

    use cadr_nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};

    use super::{
        Curve, Curve2d, LinePlaneIntersection, LineQuadricIntersection, PlaneCylinderIntersection,
        PlanePlaneIntersection, PlaneSphereIntersection, Surface, SurfaceKind, add3, dot3,
        intersect_line_cylinder, intersect_line_plane, intersect_line_sphere,
        intersect_plane_cylinder, intersect_plane_plane, intersect_plane_sphere, norm3, scale3,
        sub3,
    };
    use crate::error::BrepError;

    fn assert_close3(a: [f64; 3], b: [f64; 3], tol: f64) {
        assert!(norm3(sub3(a, b)) <= tol, "expected {a:?} ~= {b:?}");
    }

    #[test]
    fn curve_and_surface_eval_normal_and_project() -> Result<(), BrepError> {
        let ell = Curve::ellipse([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 5.0, 2.0)?;
        let pt = ell.eval(0.7);
        let tan = ell.tangent(0.7)?;
        assert!((norm3(tan) - 1.0).abs() < 1e-12);
        let (t_proj, q) = ell.project([pt[0] + 0.2, pt[1] - 0.1, pt[2] + 3.0])?;
        assert!((t_proj - 0.7).abs() < 1e-3 || norm3(sub3(ell.eval(t_proj), q)) < 1e-12);
        let (t_exact, q_exact) = ell.project(pt)?;
        assert_close3(q_exact, pt, 1e-12);
        assert!((t_exact - 0.7).abs() < 1e-11);

        let surfaces = [
            Surface::plane([1.0, -2.0, 3.0], [0.0, 0.0, 2.0])?,
            Surface::cylinder([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], None, 2.5)?,
            Surface::cone([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, FRAC_PI_4)?,
            Surface::sphere([1.0, 1.0, 1.0], [0.0, 0.0, 1.0], None, 3.0)?,
            Surface::torus([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 4.0, 1.0)?,
        ];
        assert_eq!(surfaces[0].kind(), SurfaceKind::Plane);
        assert_eq!(surfaces[1].kind(), SurfaceKind::Cylinder);
        assert_eq!(surfaces[2].kind(), SurfaceKind::Cone);
        assert_eq!(surfaces[3].kind(), SurfaceKind::Sphere);
        assert_eq!(surfaces[4].kind(), SurfaceKind::Torus);

        for surf in &surfaces {
            let p = surf.eval(0.8, 0.6);
            let n = surf.normal(0.8, 0.6);
            assert!((norm3(n) - 1.0).abs() < 1e-12);
            let (u, v) = surf.uv_project(p)?;
            assert_close3(surf.eval(u, v), p, 1e-11);
        }

        let ep = surfaces[0].to_exact_plane()?;
        assert!(
            ep.eval(&[
                cadr_predicates::ExactRational::from_f64(1.0)?,
                cadr_predicates::ExactRational::from_f64(-2.0)?,
                cadr_predicates::ExactRational::from_f64(3.0)?,
            ])
            .is_zero()
        );
        assert!(matches!(
            surfaces[1].to_exact_plane(),
            Err(BrepError::UnsupportedSurface(_))
        ));
        Ok(())
    }

    #[test]
    fn analytic_plane_plane_and_line_plane_intersections() -> Result<(), BrepError> {
        let p1 = Surface::plane([2.0, 0.0, 0.0], [1.0, 1.0, 0.0])?;
        let p2 = Surface::plane([0.0, 0.0, 3.0], [0.0, 1.0, 1.0])?;
        let PlanePlaneIntersection::Line(line) = intersect_plane_plane(&p1, &p2)? else {
            return Err(BrepError::BooleanError("expected line".to_string()));
        };
        for t in [-5.0, 0.0, 3.5] {
            let x = line.eval(t);
            assert!((dot3(sub3(x, [2.0, 0.0, 0.0]), [1.0, 1.0, 0.0])).abs() < 1e-12);
            assert!((dot3(sub3(x, [0.0, 0.0, 3.0]), [0.0, 1.0, 1.0])).abs() < 1e-12);
        }

        let p1_dup = Surface::plane([1.0, 1.0, 5.0], [-2.0, -2.0, 0.0])?;
        assert_eq!(
            intersect_plane_plane(&p1, &p1_dup)?,
            PlanePlaneIntersection::Coincident
        );
        let p1_par = Surface::plane([3.0, 0.0, 0.0], [1.0, 1.0, 0.0])?;
        assert_eq!(
            intersect_plane_plane(&p1, &p1_par)?,
            PlanePlaneIntersection::None
        );

        let ray = Curve::line([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])?;
        let LinePlaneIntersection::Point { t, point } = intersect_line_plane(&ray, &p1)? else {
            return Err(BrepError::BooleanError("expected point".to_string()));
        };
        assert_close3(ray.eval(t), point, 1e-12);
        assert!((point[0] + point[1] - 2.0).abs() < 1e-12);

        let in_plane = Curve::line([2.0, 0.0, 0.0], [1.0, -1.0, 4.0])?;
        assert_eq!(
            intersect_line_plane(&in_plane, &p1)?,
            LinePlaneIntersection::Coincident
        );
        let off_plane = Curve::line([3.0, 0.0, 0.0], [1.0, -1.0, 4.0])?;
        assert_eq!(
            intersect_line_plane(&off_plane, &p1)?,
            LinePlaneIntersection::None
        );
        Ok(())
    }

    #[test]
    fn analytic_line_sphere_and_line_cylinder_intersections() -> Result<(), BrepError> {
        let sph = Surface::sphere([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], None, 5.0)?;
        let secant = Curve::line([1.0, 5.0, -10.0], [0.0, 0.0, 1.0])?;
        let LineQuadricIntersection::TwoPoints { t1, p1, t2, p2 } =
            intersect_line_sphere(&secant, &sph)?
        else {
            return Err(BrepError::BooleanError("expected two points".to_string()));
        };
        assert!(t1 < t2);
        assert!((norm3(sub3(p1, [1.0, 2.0, 3.0])) - 5.0).abs() < 1e-12);
        assert!((norm3(sub3(p2, [1.0, 2.0, 3.0])) - 5.0).abs() < 1e-12);

        let tangent = Curve::line([6.0, 2.0, 3.0], [0.0, 1.0, 0.0])?;
        assert!(matches!(
            intersect_line_sphere(&tangent, &sph)?,
            LineQuadricIntersection::Tangent { .. }
        ));
        let miss = Curve::line([7.0, 2.0, 0.0], [0.0, 1.0, 0.0])?;
        assert_eq!(
            intersect_line_sphere(&miss, &sph)?,
            LineQuadricIntersection::None
        );

        let cyl = Surface::cylinder([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 3.0)?;
        let cyl_secant = Curve::line([-5.0, 0.0, 2.0], [1.0, 0.0, 1.0])?;
        let LineQuadricIntersection::TwoPoints { p1: c1, p2: c2, .. } =
            intersect_line_cylinder(&cyl_secant, &cyl)?
        else {
            return Err(BrepError::BooleanError(
                "expected two cylinder points".to_string(),
            ));
        };
        assert!(((c1[0] - 1.0).hypot(c1[1]) - 3.0).abs() < 1e-12);
        assert!(((c2[0] - 1.0).hypot(c2[1]) - 3.0).abs() < 1e-12);

        let ruling = Curve::line([4.0, 0.0, -3.0], [0.0, 0.0, 1.0])?;
        assert_eq!(
            intersect_line_cylinder(&ruling, &cyl)?,
            LineQuadricIntersection::Coincident
        );
        let cyl_tan = Curve::line([4.0, -2.0, 1.0], [0.0, 1.0, 0.0])?;
        assert!(matches!(
            intersect_line_cylinder(&cyl_tan, &cyl)?,
            LineQuadricIntersection::Tangent { .. }
        ));
        let cyl_par_miss = Curve::line([2.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        assert_eq!(
            intersect_line_cylinder(&cyl_par_miss, &cyl)?,
            LineQuadricIntersection::None
        );
        Ok(())
    }

    #[test]
    fn analytic_plane_sphere_and_plane_cylinder_intersections() -> Result<(), BrepError> {
        let sph = Surface::sphere([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 5.0)?;
        let pl_cut = Surface::plane([0.0, 0.0, 3.0], [0.0, 0.0, 1.0])?;
        let PlaneSphereIntersection::Circle(circle) = intersect_plane_sphere(&pl_cut, &sph)? else {
            return Err(BrepError::BooleanError("expected circle".to_string()));
        };
        for theta in [0.0, 1.2, 2.9, 4.7] {
            let p = circle.eval(theta);
            assert!((p[2] - 3.0).abs() < 1e-12);
            assert!((norm3(p) - 5.0).abs() < 1e-12);
        }
        let pl_tan = Surface::plane([0.0, 0.0, 5.0], [0.0, 0.0, 1.0])?;
        assert_eq!(
            intersect_plane_sphere(&pl_tan, &sph)?,
            PlaneSphereIntersection::TangentPoint([0.0, 0.0, 5.0])
        );
        let pl_miss = Surface::plane([0.0, 0.0, 6.0], [0.0, 0.0, 1.0])?;
        assert_eq!(
            intersect_plane_sphere(&pl_miss, &sph)?,
            PlaneSphereIntersection::None
        );

        let cyl = Surface::cylinder([1.0, 2.0, 0.0], [0.0, 0.0, 1.0], None, 2.0)?;
        let oblique = Surface::plane([1.0, 2.0, 4.0], [0.0, 1.0, 1.0])?;
        let PlaneCylinderIntersection::Ellipse(ell) = intersect_plane_cylinder(&oblique, &cyl)?
        else {
            return Err(BrepError::BooleanError("expected ellipse".to_string()));
        };
        for theta in [0.0, 0.9, 2.1, 3.8, 5.3] {
            let p = ell.eval(theta);
            assert!((dot3(sub3(p, [1.0, 2.0, 4.0]), [0.0, 1.0, 1.0])).abs() < 1e-11);
            assert!(((p[0] - 1.0).hypot(p[1] - 2.0) - 2.0).abs() < 1e-11);
        }

        let perp = Surface::plane([0.0, 0.0, 7.0], [0.0, 0.0, 1.0])?;
        assert!(matches!(
            intersect_plane_cylinder(&perp, &cyl)?,
            PlaneCylinderIntersection::Circle(_)
        ));
        let par_two = Surface::plane([2.0, 2.0, 0.0], [1.0, 0.0, 0.0])?;
        assert!(matches!(
            intersect_plane_cylinder(&par_two, &cyl)?,
            PlaneCylinderIntersection::TwoLines(_, _)
        ));
        let par_tan = Surface::plane([3.0, 2.0, 0.0], [1.0, 0.0, 0.0])?;
        assert!(matches!(
            intersect_plane_cylinder(&par_tan, &cyl)?,
            PlaneCylinderIntersection::TangentLine(_)
        ));
        let par_miss = Surface::plane([4.0, 2.0, 0.0], [1.0, 0.0, 0.0])?;
        assert_eq!(
            intersect_plane_cylinder(&par_miss, &cyl)?,
            PlaneCylinderIntersection::None
        );
        Ok(())
    }

    #[test]
    fn nurbs_curves_curve2d_derivatives_and_offsets() -> Result<(), BrepError> {
        let arc = NurbsCurve::circle_arc(
            [1.0, -2.0, 0.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.25,
            0.0,
            PI,
        )?;
        let nurbs_c = Curve::nurbs(arc);
        let p_mid = nurbs_c.try_eval(0.5)?;
        assert_close3(p_mid, [1.0, 0.25, 0.5], 1e-12);
        let tan = nurbs_c.tangent(0.5)?;
        assert_close3(tan, [-1.0, 0.0, 0.0], 1e-12);
        let (t_p, q_p) = nurbs_c.project(p_mid)?;
        assert!((t_p - 0.5).abs() < 1e-11);
        assert_close3(q_p, p_mid, 1e-12);

        let c2_line = Curve2d::line([1.0, 2.0], [3.0, -4.0])?;
        assert_eq!(c2_line.eval(0.5)?, [2.5, 0.0]);
        assert_eq!(c2_line.eval_derivative(0.5)?, [3.0, -4.0]);

        let c2_circ = Curve2d::circle([0.5, -0.5], 2.0)?;
        let p2 = c2_circ.eval(FRAC_PI_4)?;
        let d2 = c2_circ.eval_derivative(FRAC_PI_4)?;
        let s = 2.0_f64.sqrt();
        assert!((p2[0] - (0.5 + s)).abs() < 1e-13);
        assert!((p2[1] - (-0.5 + s)).abs() < 1e-13);
        assert!((d2[0] + s).abs() < 1e-13);
        assert!((d2[1] - s).abs() < 1e-13);

        let n2 = NurbsCurve2d::interpolate(&[[0.0, 0.0], [0.5, 0.25], [1.0, 1.0], [1.5, 2.25]], 3)?;
        let c2_nurbs = Curve2d::nurbs(n2);
        let p2n = c2_nurbs.eval(0.5)?;
        let d2n = c2_nurbs.eval_derivative(0.5)?;
        let eps2 = 1e-6;
        let fd2 = [
            (c2_nurbs.eval(0.5 + eps2)?[0] - c2_nurbs.eval(0.5 - eps2)?[0]) / (2.0 * eps2),
            (c2_nurbs.eval(0.5 + eps2)?[1] - c2_nurbs.eval(0.5 - eps2)?[1]) / (2.0 * eps2),
        ];
        assert!((d2n[0] - fd2[0]).hypot(d2n[1] - fd2[1]) < 1e-7);
        assert!(p2n[0].is_finite() && p2n[1].is_finite());

        // Construct a curved bicubic NURBS patch.
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut pts = Vec::with_capacity(16);
        for i in 0..4 {
            let x = (i as f64) / 3.0;
            for j in 0..4 {
                let y = (j as f64) / 3.0;
                let z = 0.35 * (x * PI).sin() + 0.25 * (y * PI).sin();
                pts.push([3.0 * x, 3.0 * y, z]);
            }
        }
        let patch = NurbsSurface::from_cartesian_weights(
            3,
            3,
            knots.clone(),
            knots,
            4,
            4,
            &pts,
            &[1.0; 16],
        )?;
        let nurbs_s = Surface::nurbs(patch);
        assert_eq!(nurbs_s.kind(), SurfaceKind::Nurbs);

        let surfaces = [
            Surface::plane([1.0, -2.0, 3.0], [0.0, 0.0, 1.0])?,
            Surface::cylinder([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], None, 2.5)?,
            Surface::cone([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, FRAC_PI_4)?,
            Surface::sphere([1.0, 1.0, 1.0], [0.0, 0.0, 1.0], None, 3.0)?,
            Surface::torus([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 4.0, 1.5)?,
            nurbs_s,
        ];

        let h = 1e-6;
        for (idx, surf) in surfaces.iter().enumerate() {
            let (u, v) = if idx == 5 { (0.43, 0.61) } else { (0.7, 0.9) };
            let d = surf.derivatives(u, v)?;
            assert_close3(d.p, surf.try_eval(u, v)?, 1e-13);

            let du_fd = scale3(
                sub3(surf.try_eval(u + h, v)?, surf.try_eval(u - h, v)?),
                0.5 / h,
            );
            let dv_fd = scale3(
                sub3(surf.try_eval(u, v + h)?, surf.try_eval(u, v - h)?),
                0.5 / h,
            );
            assert_close3(d.du, du_fd, 1e-7);
            assert_close3(d.dv, dv_fd, 1e-7);

            let d_u_plus = surf.derivatives(u + h, v)?;
            let d_u_minus = surf.derivatives(u - h, v)?;
            let d_v_plus = surf.derivatives(u, v + h)?;
            let d_v_minus = surf.derivatives(u, v - h)?;
            assert_close3(
                d.duu,
                scale3(sub3(d_u_plus.du, d_u_minus.du), 0.5 / h),
                1e-7,
            );
            assert_close3(
                d.duv,
                scale3(sub3(d_u_plus.dv, d_u_minus.dv), 0.5 / h),
                1e-7,
            );
            assert_close3(
                d.dvv,
                scale3(sub3(d_v_plus.dv, d_v_minus.dv), 0.5 / h),
                1e-7,
            );

            let off_d = 0.25;
            let off_surf = surf.offset(off_d)?;
            let expected_pt = add3(d.p, scale3(surf.try_normal(u, v)?, off_d));
            let (uo, vo) = off_surf.uv_project(expected_pt)?;
            let proj_pt = off_surf.try_eval(uo, vo)?;
            let tol = if idx == 5 { 1e-7 } else { 1e-11 };
            assert!(norm3(sub3(proj_pt, expected_pt)) < tol);
        }
        Ok(())
    }

    #[test]
    fn adaptive_nurbs_offset_residual_gate() -> Result<(), BrepError> {
        let mut grid = Vec::new();
        for iu in 0..6 {
            let u = (iu as f64) / 5.0;
            let mut row = Vec::new();
            for iv in 0..6 {
                let v = (iv as f64) / 5.0;
                let x = 2.0 * u;
                let y = 2.0 * v;
                let z = 0.35 * (std::f64::consts::PI * u).sin() * (std::f64::consts::PI * v).sin()
                    + 0.1 * (u - 0.5).powi(2);
                row.push([x, y, z]);
            }
            grid.push(row);
        }
        let ns = NurbsSurface::interpolate(&grid, 3, 3)?;
        let surf = Surface::Nurbs(ns.clone());
        let d = 0.2;
        let off = surf.offset(d)?;
        let mut max_err = 0.0_f64;
        for iu in 1..10 {
            let u = (iu as f64) / 10.0;
            for iv in 1..10 {
                let v = (iv as f64) / 10.0;
                let exact = add3(ns.eval(u, v)?, scale3(ns.normal(u, v)?, d));
                let (uo, vo) = off.uv_project(exact)?;
                let approx = off.try_eval(uo, vo)?;
                max_err = max_err.max(norm3(sub3(exact, approx)));
            }
        }
        assert!(
            max_err < 1e-7,
            "adaptive NURBS offset max residual {max_err:.3e} >= 1e-7"
        );
        Ok(())
    }

    #[test]
    fn torus_and_nurbs_offset_reject_spindle_and_foldback() -> Result<(), BrepError> {
        let torus = Surface::torus([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 5.0, 2.0)?;
        // Valid outward and inward offsets stay strictly inside (0, major_radius).
        assert!(torus.offset(1.5).is_ok());
        assert!(torus.offset(-1.5).is_ok());
        // Outward spindle self-intersection: minor_radius + d >= major_radius.
        assert!(matches!(
            torus.offset(3.0),
            Err(BrepError::SelfIntersectingOffset(_))
        ));
        assert!(matches!(
            torus.offset(3.5),
            Err(BrepError::SelfIntersectingOffset(_))
        ));
        // Inward collapse: minor_radius + d <= 0.
        assert!(matches!(
            torus.offset(-2.0),
            Err(BrepError::SelfIntersectingOffset(_))
        ));
        assert!(matches!(
            torus.offset(-2.5),
            Err(BrepError::SelfIntersectingOffset(_))
        ));

        // Cylindrical NURBS patch of radius R = 2.0 (extruded along +Z -> outward normal, k2 = -1/R).
        let arc = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            std::f64::consts::FRAC_PI_2,
        )?;
        let cyl_nurbs = Surface::Nurbs(NurbsSurface::extrude_curve(&arc, [0.0, 0.0, 1.0], 3.0)?);
        // Outward offset expands the cylinder (valid); inward offset < R is valid.
        assert!(cyl_nurbs.offset(1.0).is_ok());
        assert!(cyl_nurbs.offset(-1.0).is_ok());
        // Inward offset >= R = 2.0 folds past the center of curvature.
        assert!(matches!(
            cyl_nurbs.offset(-2.0),
            Err(BrepError::SelfIntersectingOffset(_))
        ));
        assert!(matches!(
            cyl_nurbs.offset(-2.5),
            Err(BrepError::SelfIntersectingOffset(_))
        ));
        Ok(())
    }

    #[test]
    fn nurbs_endpoint_tolerance_snaps_within_1e12_and_rejects_out_of_domain()
    -> Result<(), BrepError> {
        let arc = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            2.0,
            0.0,
            PI,
        )?;
        let (u0, u1) = arc.domain();
        let curve = Curve::nurbs(arc);

        assert_close3(curve.try_eval(u0 - 1e-15)?, curve.try_eval(u0)?, 0.0);
        assert_close3(curve.try_eval(u1 + 1e-15)?, curve.try_eval(u1)?, 0.0);
        assert_close3(curve.eval(u1 + 1e-15), curve.try_eval(u1)?, 0.0);
        assert_close3(curve.tangent(u1 + 1e-15)?, curve.tangent(u1)?, 0.0);
        assert_close3(
            curve.try_derivative(u0 - 1e-15)?,
            curve.try_derivative(u0)?,
            0.0,
        );

        assert!(matches!(
            curve.try_eval(u0 - 1e-3),
            Err(BrepError::Nurbs(_))
        ));
        assert!(matches!(
            curve.try_eval(u1 + 1e-3),
            Err(BrepError::Nurbs(_))
        ));
        assert!(matches!(curve.tangent(u1 + 1e-3), Err(BrepError::Nurbs(_))));

        let n2 = NurbsCurve2d::interpolate(&[[0.0, 0.0], [0.5, 0.25], [1.0, 1.0], [1.5, 2.25]], 3)?;
        let (p0, p1) = n2.domain();
        let curve2d = Curve2d::nurbs(n2);
        assert_eq!(curve2d.eval(p0 - 1e-15)?, curve2d.eval(p0)?);
        assert_eq!(curve2d.eval(p1 + 1e-15)?, curve2d.eval(p1)?);
        assert_eq!(
            curve2d.eval_derivative(p1 + 1e-15)?,
            curve2d.eval_derivative(p1)?
        );
        assert!(matches!(curve2d.eval(p1 + 1e-3), Err(BrepError::Nurbs(_))));
        assert!(matches!(
            curve2d.eval_derivative(p0 - 1e-3),
            Err(BrepError::Nurbs(_))
        ));

        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let patch = NurbsSurface::from_cartesian_weights(
            1,
            1,
            knots.clone(),
            knots,
            2,
            2,
            &pts,
            &[1.0; 4],
        )?;
        let (su0, su1) = patch.domain_u();
        let (sv0, sv1) = patch.domain_v();
        let surf = Surface::nurbs(patch);
        assert_close3(
            surf.try_eval(su1 + 1e-15, sv1 + 1e-15)?,
            surf.try_eval(su1, sv1)?,
            0.0,
        );
        assert_close3(
            surf.try_normal(su0 - 1e-15, sv1 + 1e-15)?,
            surf.try_normal(su0, sv1)?,
            0.0,
        );
        assert!(matches!(
            surf.try_eval(su1 + 1e-3, sv0),
            Err(BrepError::Nurbs(_))
        ));
        assert!(matches!(
            surf.try_normal(su0, sv1 + 1e-3),
            Err(BrepError::Nurbs(_))
        ));

        Ok(())
    }
}
