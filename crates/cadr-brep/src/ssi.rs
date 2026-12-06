//! Hybrid analytic and marching Surface-Surface Intersection (SSI).

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_nurbs::{NurbsCurve, NurbsCurve2d};

use crate::error::BrepError;
use crate::surface::{
    Curve, Curve2d, PlaneCylinderIntersection, PlanePlaneIntersection, PlaneSphereIntersection,
    Surface, add3, check_finite3, cross3, dot3, intersect_plane_cylinder, intersect_plane_plane,
    intersect_plane_sphere, norm3, normalize3, scale3, sub3,
};

const TOL_DEGEN: f64 = 1e-12;
const NEWTON_TOL: f64 = 1e-12;
pub(crate) const RESIDUAL_TOL: f64 = 1e-8;
const REFINE_TARGET_TOL: f64 = 1e-9;
const MAX_NEWTON_ITERS: usize = 24;
const MAX_MARCH_STEPS: usize = 2048;

/// Single branch of a Surface-Surface Intersection (SSI) result.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum SsiBranch {
    /// 1D intersection curve branch with optional parameter bounds and 2D pcurves.
    Curve3d {
        /// 3D intersection curve geometry.
        curve: Curve,
        /// Optional valid parameter bounds `(t0, t1)` with `t0 < t1`.
        t_range: Option<(f64, f64)>,
        /// Optional 2D `(u, v)` parameter-space curve on the first surface.
        pcurve1: Option<Curve2d>,
        /// Optional 2D `(u, v)` parameter-space curve on the second surface.
        pcurve2: Option<Curve2d>,
    },
    /// Isolated tangent contact or cone apex intersection point.
    Point([f64; 3]),
    /// Both surfaces represent the same geometric locus.
    Coincident,
}

impl SsiBranch {
    /// Returns the underlying 3D [`Curve`] when this branch is [`SsiBranch::Curve3d`].
    #[inline]
    pub const fn as_curve(&self) -> Option<&Curve> {
        match self {
            Self::Curve3d { curve, .. } => Some(curve),
            Self::Point(_) | Self::Coincident => None,
        }
    }

    /// Returns `(pcurve1, pcurve2)` references when this branch is [`SsiBranch::Curve3d`].
    #[inline]
    pub const fn pcurves(&self) -> (Option<&Curve2d>, Option<&Curve2d>) {
        match self {
            Self::Curve3d {
                pcurve1, pcurve2, ..
            } => (pcurve1.as_ref(), pcurve2.as_ref()),
            Self::Point(_) | Self::Coincident => (None, None),
        }
    }

    fn swap_surfaces(self) -> Self {
        match self {
            Self::Curve3d {
                curve,
                t_range,
                pcurve1,
                pcurve2,
            } => Self::Curve3d {
                curve,
                t_range,
                pcurve1: pcurve2,
                pcurve2: pcurve1,
            },
            other => other,
        }
    }
}

/// Optional 2D `(u_min, u_max), (v_min, v_max)` parameter bounds for bounded SSI.
pub type ParameterDomain2d = ((f64, f64), (f64, f64));

/// Intersects two surfaces using closed-form analytic solvers first and adaptive 4D
/// Newton-Raphson marching for general quadric, torus, and NURBS surface pairs.
pub fn intersect_surfaces(s1: &Surface, s2: &Surface) -> Result<Vec<SsiBranch>, BrepError> {
    intersect_surfaces_bounded(s1, None, s2, None, RESIDUAL_TOL)
}

/// Intersects two surfaces with optional parameter domain bounds and fitting residual tolerance `tol`.
pub fn intersect_surfaces_bounded(
    s1: &Surface,
    dom1: Option<ParameterDomain2d>,
    s2: &Surface,
    dom2: Option<ParameterDomain2d>,
    tol: f64,
) -> Result<Vec<SsiBranch>, BrepError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "SSI tolerance must be finite and positive, got {tol}"
        )));
    }
    if let Some(d1) = dom1 {
        check_domain2d(d1, "dom1")?;
    }
    if let Some(d2) = dom2 {
        check_domain2d(d2, "dom2")?;
    }

    match (s1, s2) {
        (Surface::Plane { .. }, Surface::Plane { .. }) => intersect_plane_plane_ssi(s1, s2),
        (Surface::Plane { .. }, Surface::Sphere { .. }) => intersect_plane_sphere_ssi(s1, s2),
        (Surface::Sphere { .. }, Surface::Plane { .. }) => {
            Ok(swap_branches(intersect_plane_sphere_ssi(s2, s1)?))
        }
        (Surface::Plane { .. }, Surface::Cylinder { .. }) => intersect_plane_cylinder_ssi(s1, s2),
        (Surface::Cylinder { .. }, Surface::Plane { .. }) => {
            Ok(swap_branches(intersect_plane_cylinder_ssi(s2, s1)?))
        }
        (Surface::Plane { .. }, Surface::Cone { .. }) => {
            intersect_plane_cone_bounded(s1, s2, dom2.map(|(_, vr)| vr))
        }
        (Surface::Cone { .. }, Surface::Plane { .. }) => Ok(swap_branches(
            intersect_plane_cone_bounded(s2, s1, dom1.map(|(_, vr)| vr))?,
        )),
        (Surface::Sphere { .. }, Surface::Sphere { .. }) => intersect_sphere_sphere(s1, s2),
        (Surface::Sphere { .. }, Surface::Cylinder { .. }) => {
            if let Some(branches) = try_intersect_coaxial_sphere_cylinder(s1, s2)? {
                return Ok(branches);
            }
            march_surfaces(s1, dom1, s2, dom2, tol)
        }
        (Surface::Cylinder { .. }, Surface::Sphere { .. }) => {
            if let Some(branches) = try_intersect_coaxial_sphere_cylinder(s2, s1)? {
                return Ok(swap_branches(branches));
            }
            march_surfaces(s1, dom1, s2, dom2, tol)
        }
        (Surface::Cylinder { .. }, Surface::Cylinder { .. }) => {
            if let Some(branches) = try_intersect_analytic_cylinder_cylinder(s1, s2)? {
                return Ok(branches);
            }
            march_surfaces(s1, dom1, s2, dom2, tol)
        }
        _ => march_surfaces(s1, dom1, s2, dom2, tol),
    }
}

/// Computes the closed-form intersection of a [`Surface::Plane`] and a [`Surface::Cone`].
///
/// Emits circles, ellipses, bounded rational quadratic [`Curve::Nurbs`] parabolas/hyperbolas,
/// ruling lines, tangent lines, or the cone apex point.
pub fn intersect_plane_cone(plane: &Surface, cone: &Surface) -> Result<Vec<SsiBranch>, BrepError> {
    intersect_plane_cone_bounded(plane, cone, None)
}

/// Computes the closed-form intersection of two [`Surface::Sphere`] surfaces.
pub fn intersect_sphere_sphere(s1: &Surface, s2: &Surface) -> Result<Vec<SsiBranch>, BrepError> {
    let (
        Surface::Sphere {
            center: c1,
            radius: r1,
            ..
        },
        Surface::Sphere {
            center: c2,
            radius: r2,
            ..
        },
    ) = (s1, s2)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_sphere_sphere requires two Sphere surfaces".to_string(),
        ));
    };

    let d_vec = sub3(*c2, *c1);
    let d = norm3(d_vec);
    let scale = r1.max(*r2).max(1.0);
    let tol = TOL_DEGEN * scale;

    if d <= tol {
        if (*r1 - *r2).abs() <= tol {
            return Ok(vec![SsiBranch::Coincident]);
        }
        return Ok(Vec::new());
    }

    let u = scale3(d_vec, 1.0 / d);
    if d > *r1 + *r2 + tol || d < (*r1 - *r2).abs() - tol {
        return Ok(Vec::new());
    }
    if (d - (*r1 + *r2)).abs() <= tol {
        return Ok(vec![SsiBranch::Point(add3(*c1, scale3(u, *r1)))]);
    }
    if (d - (*r1 - *r2).abs()).abs() <= tol {
        let sign = if *r1 >= *r2 { 1.0 } else { -1.0 };
        return Ok(vec![SsiBranch::Point(add3(*c1, scale3(u, sign * *r1)))]);
    }

    let x = (d * d + *r1 * *r1 - *r2 * *r2) / (2.0 * d);
    let p_rad = add3(*c1, scale3(u, x));
    let r_cir = (*r1 * *r1 - x * x).max(0.0).sqrt();
    if r_cir <= tol {
        return Ok(vec![SsiBranch::Point(p_rad)]);
    }
    let circle = Curve::circle(p_rad, u, None, r_cir)?;
    Ok(vec![SsiBranch::Curve3d {
        curve: circle,
        t_range: Some((0.0, TAU)),
        pcurve1: None,
        pcurve2: None,
    }])
}

/// Computes the intersection of a [`Surface::Sphere`] and a [`Surface::Cylinder`].
///
/// Uses closed-form coaxial circle formulas when axes coincide and 4D Newton marching otherwise.
pub fn intersect_sphere_cylinder(
    sphere: &Surface,
    cylinder: &Surface,
) -> Result<Vec<SsiBranch>, BrepError> {
    if !matches!(sphere, Surface::Sphere { .. }) || !matches!(cylinder, Surface::Cylinder { .. }) {
        return Err(BrepError::UnsupportedSurface(
            "intersect_sphere_cylinder requires Sphere and Cylinder".to_string(),
        ));
    }
    if let Some(branches) = try_intersect_coaxial_sphere_cylinder(sphere, cylinder)? {
        return Ok(branches);
    }
    march_surfaces(sphere, None, cylinder, None, RESIDUAL_TOL)
}

/// Computes the intersection of two [`Surface::Cylinder`] surfaces.
///
/// Uses closed-form formulas for parallel cylinders and intersecting equal-radius cylinders,
/// falling back to 4D Newton marching for skew or unequal-radius cases.
pub fn intersect_cylinder_cylinder(
    c1: &Surface,
    c2: &Surface,
) -> Result<Vec<SsiBranch>, BrepError> {
    if !matches!(c1, Surface::Cylinder { .. }) || !matches!(c2, Surface::Cylinder { .. }) {
        return Err(BrepError::UnsupportedSurface(
            "intersect_cylinder_cylinder requires two Cylinder surfaces".to_string(),
        ));
    }
    if let Some(branches) = try_intersect_analytic_cylinder_cylinder(c1, c2)? {
        return Ok(branches);
    }
    march_surfaces(c1, None, c2, None, RESIDUAL_TOL)
}

fn swap_branches(branches: Vec<SsiBranch>) -> Vec<SsiBranch> {
    branches.into_iter().map(SsiBranch::swap_surfaces).collect()
}

fn check_domain2d(dom: ParameterDomain2d, label: &str) -> Result<(), BrepError> {
    let ((u0, u1), (v0, v1)) = dom;
    if !u0.is_finite() || !u1.is_finite() || !v0.is_finite() || !v1.is_finite() {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} has non-finite bounds"
        )));
    }
    if u0 >= u1 || v0 >= v1 {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} requires u0 < u1 and v0 < v1, got {dom:?}"
        )));
    }
    Ok(())
}

fn plane_pcurve_line(plane: &Surface, line: &Curve) -> Result<Option<Curve2d>, BrepError> {
    let (
        Surface::Plane {
            origin: po,
            u_axis,
            v_axis,
            ..
        },
        Curve::Line {
            origin: lo,
            dir: ld,
        },
    ) = (plane, line)
    else {
        return Ok(None);
    };
    let rel = sub3(*lo, *po);
    let o2 = [dot3(rel, *u_axis), dot3(rel, *v_axis)];
    let d2 = [dot3(*ld, *u_axis), dot3(*ld, *v_axis)];
    if d2[0].hypot(d2[1]) <= 1e-14 {
        return Ok(None);
    }
    Ok(Some(Curve2d::Line {
        origin: o2,
        dir: d2,
    }))
}

pub(crate) fn plane_pcurve_conic(
    plane: &Surface,
    curve: &Curve,
) -> Result<Option<Curve2d>, BrepError> {
    let Surface::Plane {
        origin: po,
        u_axis,
        v_axis,
        ..
    } = plane
    else {
        return Ok(None);
    };
    match curve {
        Curve::Line { .. } => plane_pcurve_line(plane, curve),
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let rel = sub3(*center, *po);
            let c2 = [dot3(rel, *u_axis), dot3(rel, *v_axis)];
            let r_aligned = norm3(sub3(*ref_dir, *u_axis)) <= 1e-11;
            let a_aligned = dot3(*axis, cross3(*u_axis, *v_axis)) > 1.0 - 1e-11;
            if r_aligned && a_aligned {
                return Ok(Some(Curve2d::Circle {
                    center: c2,
                    radius: *radius,
                }));
            }
            let v_dir = cross3(*axis, *ref_dir);
            let x2 = [dot3(*ref_dir, *u_axis), dot3(*ref_dir, *v_axis)];
            let y2 = [dot3(v_dir, *u_axis), dot3(v_dir, *v_axis)];
            let nc = rational_conic_2d_circle(c2, x2, y2, *radius)?;
            Ok(Some(Curve2d::Nurbs(nc)))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let rel = sub3(*center, *po);
            let c2 = [dot3(rel, *u_axis), dot3(rel, *v_axis)];
            let minor_dir = cross3(*axis, *major_dir);
            let x2 = [
                dot3(*major_dir, *u_axis) * *major_radius,
                dot3(*major_dir, *v_axis) * *major_radius,
            ];
            let y2 = [
                dot3(minor_dir, *u_axis) * *minor_radius,
                dot3(minor_dir, *v_axis) * *minor_radius,
            ];
            let nc = rational_conic_2d_ellipse(c2, x2, y2)?;
            Ok(Some(Curve2d::Nurbs(nc)))
        }
        Curve::Nurbs(nc3) => {
            let ctrl3 = nc3.control_points();
            let mut ctrl2 = Vec::with_capacity(ctrl3.len());
            for &[wx, wy, wz, w] in ctrl3 {
                let p = [wx / w, wy / w, wz / w];
                let rel = sub3(p, *po);
                let u = dot3(rel, *u_axis);
                let v = dot3(rel, *v_axis);
                ctrl2.push([u * w, v * w, w]);
            }
            Ok(Some(Curve2d::Nurbs(NurbsCurve2d::new(
                nc3.degree(),
                nc3.knots().to_vec(),
                ctrl2,
            )?)))
        }
    }
}

pub(crate) fn rational_conic_2d_circle(
    center: [f64; 2],
    x_dir: [f64; 2],
    y_dir: [f64; 2],
    radius: f64,
) -> Result<NurbsCurve2d, BrepError> {
    rational_conic_2d_ellipse(
        center,
        [x_dir[0] * radius, x_dir[1] * radius],
        [y_dir[0] * radius, y_dir[1] * radius],
    )
}

fn rational_conic_2d_ellipse(
    center: [f64; 2],
    u_vec: [f64; 2],
    v_vec: [f64; 2],
) -> Result<NurbsCurve2d, BrepError> {
    let wm = FRAC_PI_2.mul_add(0.5, 0.0).cos();
    let pts = [
        [center[0] + u_vec[0], center[1] + u_vec[1]],
        [
            center[0] + u_vec[0] + v_vec[0],
            center[1] + u_vec[1] + v_vec[1],
        ],
        [center[0] + v_vec[0], center[1] + v_vec[1]],
        [
            center[0] - u_vec[0] + v_vec[0],
            center[1] - u_vec[1] + v_vec[1],
        ],
        [center[0] - u_vec[0], center[1] - u_vec[1]],
        [
            center[0] - u_vec[0] - v_vec[0],
            center[1] - u_vec[1] - v_vec[1],
        ],
        [center[0] - v_vec[0], center[1] - v_vec[1]],
        [
            center[0] + u_vec[0] - v_vec[0],
            center[1] + u_vec[1] - v_vec[1],
        ],
        [center[0] + u_vec[0], center[1] + u_vec[1]],
    ];
    let wts = [1.0, wm, 1.0, wm, 1.0, wm, 1.0, wm, 1.0];
    let knots = vec![
        0.0,
        0.0,
        0.0,
        FRAC_PI_2,
        FRAC_PI_2,
        PI,
        PI,
        3.0 * FRAC_PI_2,
        3.0 * FRAC_PI_2,
        TAU,
        TAU,
        TAU,
    ];
    Ok(NurbsCurve2d::from_cartesian_weights(2, knots, &pts, &wts)?)
}

fn intersect_plane_plane_ssi(p1: &Surface, p2: &Surface) -> Result<Vec<SsiBranch>, BrepError> {
    match intersect_plane_plane(p1, p2)? {
        PlanePlaneIntersection::None => Ok(Vec::new()),
        PlanePlaneIntersection::Coincident => Ok(vec![SsiBranch::Coincident]),
        PlanePlaneIntersection::Line(line) => {
            let pc1 = plane_pcurve_line(p1, &line)?;
            let pc2 = plane_pcurve_line(p2, &line)?;
            Ok(vec![SsiBranch::Curve3d {
                curve: line,
                t_range: None,
                pcurve1: pc1,
                pcurve2: pc2,
            }])
        }
    }
}

fn intersect_plane_sphere_ssi(
    plane: &Surface,
    sphere: &Surface,
) -> Result<Vec<SsiBranch>, BrepError> {
    match intersect_plane_sphere(plane, sphere)? {
        PlaneSphereIntersection::None => Ok(Vec::new()),
        PlaneSphereIntersection::TangentPoint(pt) => Ok(vec![SsiBranch::Point(pt)]),
        PlaneSphereIntersection::Circle(circle) => {
            let pc1 = plane_pcurve_conic(plane, &circle)?;
            Ok(vec![SsiBranch::Curve3d {
                curve: circle,
                t_range: Some((0.0, TAU)),
                pcurve1: pc1,
                pcurve2: None,
            }])
        }
    }
}

fn intersect_plane_cylinder_ssi(
    plane: &Surface,
    cylinder: &Surface,
) -> Result<Vec<SsiBranch>, BrepError> {
    match intersect_plane_cylinder(plane, cylinder)? {
        PlaneCylinderIntersection::None => Ok(Vec::new()),
        PlaneCylinderIntersection::TangentLine(line) => {
            let pc1 = plane_pcurve_line(plane, &line)?;
            let pc2 = cylinder_ruling_pcurve(cylinder, &line)?;
            Ok(vec![SsiBranch::Curve3d {
                curve: line,
                t_range: None,
                pcurve1: pc1,
                pcurve2: pc2,
            }])
        }
        PlaneCylinderIntersection::TwoLines(l1, l2) => {
            let mut out = Vec::with_capacity(2);
            for line in [l1, l2] {
                let pc1 = plane_pcurve_line(plane, &line)?;
                let pc2 = cylinder_ruling_pcurve(cylinder, &line)?;
                out.push(SsiBranch::Curve3d {
                    curve: line,
                    t_range: None,
                    pcurve1: pc1,
                    pcurve2: pc2,
                });
            }
            Ok(out)
        }
        PlaneCylinderIntersection::Circle(circle) => {
            let pc1 = plane_pcurve_conic(plane, &circle)?;
            Ok(vec![SsiBranch::Curve3d {
                curve: circle,
                t_range: Some((0.0, TAU)),
                pcurve1: pc1,
                pcurve2: None,
            }])
        }
        PlaneCylinderIntersection::Ellipse(ellipse) => {
            let pc1 = plane_pcurve_conic(plane, &ellipse)?;
            Ok(vec![SsiBranch::Curve3d {
                curve: ellipse,
                t_range: Some((0.0, TAU)),
                pcurve1: pc1,
                pcurve2: None,
            }])
        }
    }
}

fn cylinder_ruling_pcurve(cylinder: &Surface, line: &Curve) -> Result<Option<Curve2d>, BrepError> {
    let (
        Surface::Cylinder { axis, .. },
        Curve::Line {
            origin: lo,
            dir: ld,
        },
    ) = (cylinder, line)
    else {
        return Ok(None);
    };
    let (u, v0) = cylinder.uv_project(*lo)?;
    let dv = dot3(*ld, *axis);
    if dv.abs() <= 1e-14 {
        return Ok(None);
    }
    Ok(Some(Curve2d::Line {
        origin: [u, v0],
        dir: [0.0, dv],
    }))
}

fn intersect_plane_cone_bounded(
    plane: &Surface,
    cone: &Surface,
    v_domain: Option<(f64, f64)>,
) -> Result<Vec<SsiBranch>, BrepError> {
    let (
        Surface::Plane {
            origin: p0,
            normal: n,
            ..
        },
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        },
    ) = (plane, cone)
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_plane_cone requires Plane and Cone".to_string(),
        ));
    };

    let unit_n = normalize3(*n, "plane normal")?;
    let unit_a = normalize3(*axis, "cone axis")?;
    let e1 = *ref_dir;
    let e2 = cross3(unit_a, e1);
    let (sa, ca) = half_angle.sin_cos();

    let h = dot3(sub3(*p0, *apex), unit_n);
    let c = dot3(unit_n, unit_a);
    let n1 = dot3(unit_n, e1);
    let n2 = dot3(unit_n, e2);
    let n_perp = n1.hypot(n2);

    let coeff_a = c * ca;
    let coeff_b = n_perp * sa;
    let h_scale = norm3(sub3(*p0, *apex)).max(1.0);

    if h.abs() <= TOL_DEGEN * h_scale {
        if let Some((v0, v1)) = v_domain
            && (v0 > 1e-12 || v1 < -1e-12)
        {
            return Ok(Vec::new());
        }
        if coeff_b <= TOL_DEGEN || coeff_a.abs() > coeff_b + TOL_DEGEN {
            return Ok(vec![SsiBranch::Point(*apex)]);
        }
        let phi = n2.atan2(n1);
        if (coeff_a.abs() - coeff_b).abs() <= TOL_DEGEN {
            let u_tan = if coeff_a * coeff_b > 0.0 {
                phi + PI
            } else {
                phi
            };
            let dir = add3(
                scale3(unit_a, ca),
                scale3(add3(scale3(e1, u_tan.cos()), scale3(e2, u_tan.sin())), sa),
            );
            let line = Curve::line(*apex, dir)?;
            let pc1 = plane_pcurve_line(plane, &line)?;
            return Ok(vec![SsiBranch::Curve3d {
                curve: line,
                t_range: v_domain,
                pcurve1: pc1,
                pcurve2: Some(Curve2d::Line {
                    origin: [u_tan.rem_euclid(TAU), 0.0],
                    dir: [0.0, 1.0],
                }),
            }]);
        }

        let delta = (-coeff_a / coeff_b).clamp(-1.0, 1.0).acos();
        let mut out = Vec::with_capacity(2);
        for u_r in [phi - delta, phi + delta] {
            let dir = add3(
                scale3(unit_a, ca),
                scale3(add3(scale3(e1, u_r.cos()), scale3(e2, u_r.sin())), sa),
            );
            let line = Curve::line(*apex, dir)?;
            let pc1 = plane_pcurve_line(plane, &line)?;
            out.push(SsiBranch::Curve3d {
                curve: line,
                t_range: v_domain,
                pcurve1: pc1,
                pcurve2: Some(Curve2d::Line {
                    origin: [u_r.rem_euclid(TAU), 0.0],
                    dir: [0.0, 1.0],
                }),
            });
        }
        return Ok(out);
    }

    if coeff_b <= TOL_DEGEN * coeff_a.abs().max(1.0) {
        let v0 = h / coeff_a;
        if let Some((vmin, vmax)) = v_domain
            && (v0 < vmin - 1e-11 || v0 > vmax + 1e-11)
        {
            return Ok(Vec::new());
        }
        let center = add3(*apex, scale3(unit_a, v0 * ca));
        let radius = v0.abs() * sa;
        if radius <= TOL_DEGEN {
            return Ok(vec![SsiBranch::Point(*apex)]);
        }
        let circle = Curve::circle(center, unit_a, Some(e1), radius)?;
        let pc1 = plane_pcurve_conic(plane, &circle)?;
        let pc2 = if v0 >= 0.0 {
            Some(Curve2d::Line {
                origin: [0.0, v0],
                dir: [1.0, 0.0],
            })
        } else {
            None
        };
        return Ok(vec![SsiBranch::Curve3d {
            curve: circle,
            t_range: Some((0.0, TAU)),
            pcurve1: pc1,
            pcurve2: pc2,
        }]);
    }

    let u_rad = add3(scale3(e1, n1 / n_perp), scale3(e2, n2 / n_perp));
    let w_lat = cross3(unit_a, u_rad);
    let denom_ab = coeff_a * coeff_a - coeff_b * coeff_b;
    let abs_tol = TOL_DEGEN * coeff_a.abs().max(coeff_b).max(1.0);

    if denom_ab > abs_tol {
        // Elliptical section.
        let x0 = -(h * n_perp * sa * sa) / denom_ab;
        let z0 = (h * c * ca * ca) / denom_ab;
        let center = add3(*apex, add3(scale3(u_rad, x0), scale3(unit_a, z0)));
        let a_major = (h.abs() * sa * ca) / denom_ab;
        let b_minor = (h.abs() * sa) / denom_ab.sqrt();
        let major_dir = normalize3(
            sub3(u_rad, scale3(unit_a, n_perp / c)),
            "cone ellipse major_dir",
        )?;
        let ellipse = Curve::ellipse(center, unit_n, major_dir, a_major, b_minor)?;
        let pc1 = plane_pcurve_conic(plane, &ellipse)?;
        return Ok(vec![SsiBranch::Curve3d {
            curve: ellipse,
            t_range: Some((0.0, TAU)),
            pcurve1: pc1,
            pcurve2: None,
        }]);
    }

    if denom_ab.abs() <= abs_tol {
        // Parabolic section: exact degree-2 non-rational Bezier (weights [1, 1, 1]).
        let p0_x = h / (2.0 * ca);
        let p2_x = -ca / (2.0 * h);
        let p0_z = h / (2.0 * c);
        let p2_z = (ca * ca) / (2.0 * c * h);

        let v_zero = p0_z / ca;
        let v_coeff = p2_z / ca;
        let s_max = if let Some((vmin, vmax)) = v_domain {
            // Find interval of s^2 where v_zero + v_coeff * s^2 lies in [vmin, vmax].
            let mut s_bound = 0.0_f64;
            let mut valid = false;
            if v_coeff > 0.0 {
                if vmax >= v_zero && vmin <= v_zero {
                    s_bound = ((vmax - v_zero) / v_coeff).max(0.0).sqrt();
                    valid = s_bound > 1e-12;
                }
            } else if v_coeff < 0.0 && vmin <= v_zero && vmax >= v_zero {
                s_bound = ((vmin - v_zero) / v_coeff).max(0.0).sqrt();
                valid = s_bound > 1e-12;
            }
            if !valid {
                return Ok(Vec::new());
            }
            s_bound
        } else {
            ((h.abs() / ca).max(1.0)) * 2.0
        };

        let p_const = add3(*apex, add3(scale3(u_rad, p0_x), scale3(unit_a, p0_z)));
        let p_lin = w_lat;
        let p_quad = add3(scale3(u_rad, p2_x), scale3(unit_a, p2_z));
        let s2 = s_max * s_max;

        let b0 = add3(sub3(p_const, scale3(p_lin, s_max)), scale3(p_quad, s2));
        let b1 = sub3(p_const, scale3(p_quad, s2));
        let b2 = add3(add3(p_const, scale3(p_lin, s_max)), scale3(p_quad, s2));

        let nc = NurbsCurve::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[b0, b1, b2],
            &[1.0, 1.0, 1.0],
        )?;
        let curve = Curve::Nurbs(nc);
        let pc1 = plane_pcurve_conic(plane, &curve)?;
        return Ok(vec![SsiBranch::Curve3d {
            curve,
            t_range: Some((0.0, 1.0)),
            pcurve1: pc1,
            pcurve2: None,
        }]);
    }

    // Hyperbolic section: exact rational quadratic Bezier branches with weights [1, cosh(e), 1].
    let m = -denom_ab;
    let k_quad = m / (ca * ca);
    let z0 = -(c * h) / k_quad;
    let x0 = (h - c * z0) / n_perp;
    let center = add3(*apex, add3(scale3(u_rad, x0), scale3(unit_a, z0)));
    let v_trans = sub3(unit_a, scale3(u_rad, c / n_perp));
    let a_z = (h.abs() * sa * ca * n_perp) / m;
    let b_y = (h.abs() * sa) / m.sqrt();

    let mut out = Vec::new();
    for sgn in [1.0_f64, -1.0_f64] {
        let e = if let Some((vmin, vmax)) = v_domain {
            let v_center = z0 / ca;
            let v_amp = (sgn * a_z) / ca;
            let (eta_ok, eta_lim) = bounded_hyperbola_eta(v_center, v_amp, vmin, vmax);
            if !eta_ok {
                continue;
            }
            eta_lim
        } else {
            1.5_f64
        };

        let u_vec = scale3(v_trans, sgn * a_z);
        let v_vec = scale3(w_lat, b_y);
        let ce = e.cosh();
        let se = e.sinh();

        let b0 = add3(center, sub3(scale3(u_vec, ce), scale3(v_vec, se)));
        let b1 = add3(center, scale3(u_vec, 1.0 / ce));
        let b2 = add3(center, add3(scale3(u_vec, ce), scale3(v_vec, se)));

        let nc = NurbsCurve::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[b0, b1, b2],
            &[1.0, ce, 1.0],
        )?;
        let curve = Curve::Nurbs(nc);
        let pc1 = plane_pcurve_conic(plane, &curve)?;
        out.push(SsiBranch::Curve3d {
            curve,
            t_range: Some((0.0, 1.0)),
            pcurve1: pc1,
            pcurve2: None,
        });
    }
    Ok(out)
}

fn bounded_hyperbola_eta(v_center: f64, v_amp: f64, vmin: f64, vmax: f64) -> (bool, f64) {
    if v_amp > 0.0 {
        let v_vertex = v_center + v_amp;
        if vmax <= v_vertex + 1e-12 {
            return (false, 0.0);
        }
        let cosh_max = ((vmax - v_center) / v_amp).max(1.0);
        let eta = cosh_max.acosh().clamp(1e-4, 3.0);
        let v_lo_ok = v_center + v_amp * eta.cosh() >= vmin;
        (v_lo_ok && eta > 1e-6, eta)
    } else {
        let v_vertex = v_center + v_amp;
        if vmin >= v_vertex - 1e-12 {
            return (false, 0.0);
        }
        let cosh_max = ((vmin - v_center) / v_amp).max(1.0);
        let eta = cosh_max.acosh().clamp(1e-4, 3.0);
        let v_hi_ok = v_center + v_amp * eta.cosh() <= vmax;
        (v_hi_ok && eta > 1e-6, eta)
    }
}

fn try_intersect_coaxial_sphere_cylinder(
    sphere: &Surface,
    cylinder: &Surface,
) -> Result<Option<Vec<SsiBranch>>, BrepError> {
    let (
        Surface::Sphere {
            center: c_s,
            radius: r_s,
            ..
        },
        Surface::Cylinder {
            origin: o_c,
            axis: a_c,
            radius: r_c,
            ..
        },
    ) = (sphere, cylinder)
    else {
        return Ok(None);
    };

    let rel = sub3(*c_s, *o_c);
    let perp = sub3(rel, scale3(*a_c, dot3(rel, *a_c)));
    let scale = r_s.max(*r_c).max(1.0);
    let tol = TOL_DEGEN * scale;
    if norm3(perp) > tol {
        return Ok(None);
    }

    if *r_c > *r_s + tol {
        return Ok(Some(Vec::new()));
    }
    if (*r_c - *r_s).abs() <= tol {
        let circle = Curve::circle(*c_s, *a_c, None, *r_c)?;
        let v_cyl = dot3(sub3(*c_s, *o_c), *a_c);
        return Ok(Some(vec![SsiBranch::Curve3d {
            curve: circle,
            t_range: Some((0.0, TAU)),
            pcurve1: None,
            pcurve2: Some(Curve2d::Line {
                origin: [0.0, v_cyl],
                dir: [1.0, 0.0],
            }),
        }]));
    }

    let h = (*r_s * *r_s - *r_c * *r_c).sqrt();
    let mut branches = Vec::with_capacity(2);
    for sign in [-1.0_f64, 1.0_f64] {
        let c_cir = add3(*c_s, scale3(*a_c, sign * h));
        let circle = Curve::circle(c_cir, *a_c, None, *r_c)?;
        let v_cyl = dot3(sub3(c_cir, *o_c), *a_c);
        branches.push(SsiBranch::Curve3d {
            curve: circle,
            t_range: Some((0.0, TAU)),
            pcurve1: None,
            pcurve2: Some(Curve2d::Line {
                origin: [0.0, v_cyl],
                dir: [1.0, 0.0],
            }),
        });
    }
    Ok(Some(branches))
}

fn try_intersect_analytic_cylinder_cylinder(
    c1: &Surface,
    c2: &Surface,
) -> Result<Option<Vec<SsiBranch>>, BrepError> {
    let (
        Surface::Cylinder {
            origin: o1,
            axis: a1,
            radius: r1,
            ..
        },
        Surface::Cylinder {
            origin: o2,
            axis: a2,
            radius: r2,
            ..
        },
    ) = (c1, c2)
    else {
        return Ok(None);
    };

    let cross = cross3(*a1, *a2);
    let cross_norm = norm3(cross);
    let scale = r1.max(*r2).max(1.0);
    let tol = TOL_DEGEN * scale;

    if cross_norm <= TOL_DEGEN {
        let rel = sub3(*o2, *o1);
        let d_vec = sub3(rel, scale3(*a1, dot3(rel, *a1)));
        let d = norm3(d_vec);
        if d <= tol {
            if (*r1 - *r2).abs() <= tol {
                return Ok(Some(vec![SsiBranch::Coincident]));
            }
            return Ok(Some(Vec::new()));
        }
        let u = scale3(d_vec, 1.0 / d);
        if d > *r1 + *r2 + tol || d < (*r1 - *r2).abs() - tol {
            return Ok(Some(Vec::new()));
        }
        if (d - (*r1 + *r2)).abs() <= tol {
            let line = Curve::line(add3(*o1, scale3(u, *r1)), *a1)?;
            let pcurve1 = cylinder_ruling_pcurve(c1, &line)?;
            let pcurve2 = cylinder_ruling_pcurve(c2, &line)?;
            return Ok(Some(vec![SsiBranch::Curve3d {
                curve: line,
                t_range: None,
                pcurve1,
                pcurve2,
            }]));
        }
        if (d - (*r1 - *r2).abs()).abs() <= tol {
            let sgn = if *r1 >= *r2 { 1.0 } else { -1.0 };
            let line = Curve::line(add3(*o1, scale3(u, sgn * *r1)), *a1)?;
            let pcurve1 = cylinder_ruling_pcurve(c1, &line)?;
            let pcurve2 = cylinder_ruling_pcurve(c2, &line)?;
            return Ok(Some(vec![SsiBranch::Curve3d {
                curve: line,
                t_range: None,
                pcurve1,
                pcurve2,
            }]));
        }

        let x = (d * d + *r1 * *r1 - *r2 * *r2) / (2.0 * d);
        let h = (*r1 * *r1 - x * x).max(0.0).sqrt();
        let w = cross3(*a1, u);
        let mut out = Vec::with_capacity(2);
        for sgn in [-1.0_f64, 1.0_f64] {
            let p = add3(*o1, add3(scale3(u, x), scale3(w, sgn * h)));
            let line = Curve::line(p, *a1)?;
            let pcurve1 = cylinder_ruling_pcurve(c1, &line)?;
            let pcurve2 = cylinder_ruling_pcurve(c2, &line)?;
            out.push(SsiBranch::Curve3d {
                curve: line,
                t_range: None,
                pcurve1,
                pcurve2,
            });
        }
        return Ok(Some(out));
    }

    // Intersecting axes with equal radii -> two orthogonal angle-bisector ellipses.
    let n_common = scale3(cross, 1.0 / cross_norm);
    let sep = dot3(sub3(*o2, *o1), n_common).abs();
    if sep <= tol && (*r1 - *r2).abs() <= tol {
        let cos_phi = dot3(*a1, *a2);
        let sin2 = (1.0 - cos_phi * cos_phi).max(1e-24);
        let rel = sub3(*o2, *o1);
        let rhs1 = dot3(rel, *a1);
        let rhs2 = dot3(rel, *a2);
        let s1 = (rhs1 - cos_phi * rhs2) / sin2;
        let s2 = (cos_phi * rhs1 - rhs2) / sin2;
        let p_int = scale3(
            add3(add3(*o1, scale3(*a1, s1)), add3(*o2, scale3(*a2, s2))),
            0.5,
        );

        let n_p1 = normalize3(sub3(*a1, *a2), "bisector plane 1 normal")?;
        let n_p2 = normalize3(add3(*a1, *a2), "bisector plane 2 normal")?;
        let mut out = Vec::with_capacity(2);
        for n_p in [n_p1, n_p2] {
            let pl = Surface::plane(p_int, n_p)?;
            let PlaneCylinderIntersection::Ellipse(ell) = intersect_plane_cylinder(&pl, c1)? else {
                return Ok(None);
            };
            out.push(SsiBranch::Curve3d {
                curve: ell,
                t_range: Some((0.0, TAU)),
                pcurve1: None,
                pcurve2: None,
            });
        }
        return Ok(Some(out));
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// General Marching + 4D Newton-Raphson SSI
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SurfaceBox {
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    periodic_u: bool,
    periodic_v: bool,
}

impl SurfaceBox {
    fn contains_uv(&self, u: f64, v: f64, eps: f64) -> bool {
        let u_ok = self.periodic_u || (u >= self.u_min - eps && u <= self.u_max + eps);
        let v_ok = self.periodic_v || (v >= self.v_min - eps && v <= self.v_max + eps);
        u_ok && v_ok
    }

    fn clamp_uv(&self, u: f64, v: f64) -> (f64, f64) {
        let cu = if self.periodic_u {
            u
        } else {
            u.clamp(self.u_min, self.u_max)
        };
        let cv = if self.periodic_v {
            v
        } else {
            v.clamp(self.v_min, self.v_max)
        };
        (cu, cv)
    }

    fn wrap_periodic_u(&self, u: f64, target: f64) -> f64 {
        if !self.periodic_u {
            return u;
        }
        let k = ((target - u) / TAU).round();
        u + k * TAU
    }

    fn wrap_periodic_v(&self, v: f64, target: f64) -> f64 {
        if !self.periodic_v {
            return v;
        }
        let k = ((target - v) / TAU).round();
        v + k * TAU
    }

    fn uv_tol_u(&self) -> f64 {
        if self.periodic_u {
            0.5
        } else {
            0.35 * (self.u_max - self.u_min).max(1.0)
        }
    }

    fn uv_tol_v(&self) -> f64 {
        if self.periodic_v {
            0.5
        } else {
            0.35 * (self.v_max - self.v_min).max(1.0)
        }
    }

    fn grid_counts(&self, surf: &Surface) -> (usize, usize) {
        match surf {
            Surface::Plane { .. } => (6, 6),
            Surface::Nurbs(ns) => {
                let su = nurbs_span_count(ns.knots_u(), self.u_min, self.u_max);
                let sv = nurbs_span_count(ns.knots_v(), self.v_min, self.v_max);
                let nu = (su * (ns.degree_u() + 2).max(4))
                    .max(ns.num_u() * 4)
                    .clamp(20, 96);
                let nv = (sv * (ns.degree_v() + 2).max(4))
                    .max(ns.num_v() * 4)
                    .clamp(20, 96);
                (nu, nv)
            }
            _ => (24, 24),
        }
    }
}

fn nurbs_span_count(knots: &[f64], d_min: f64, d_max: f64) -> usize {
    let mut prev = d_min;
    let mut count = 0usize;
    for &k in knots {
        if k > prev + 1e-12 && k < d_max - 1e-12 {
            count += 1;
            prev = k;
        }
    }
    count + 1
}

fn nurbs_span_samples(
    knots: &[f64],
    d_min: f64,
    d_max: f64,
    degree: usize,
    max_total: usize,
) -> Vec<f64> {
    let mut breaks = vec![d_min];
    for &k in knots {
        if k > *breaks.last().unwrap_or(&d_min) + 1e-12 && k < d_max - 1e-12 {
            breaks.push(k);
        }
    }
    breaks.push(d_max);
    let n_spans = breaks.len().saturating_sub(1).max(1);
    let sub_per_span = (degree + 2).max(4).min((max_total / n_spans).max(2));
    let mut params = Vec::with_capacity(n_spans * sub_per_span + 1);
    for (idx, w) in breaks.windows(2).enumerate() {
        let a = w[0];
        let b = w[1];
        let start = usize::from(idx > 0);
        for s in start..=sub_per_span {
            let t = a + (b - a) * ((s as f64) / (sub_per_span as f64));
            params.push(t);
        }
    }
    params
}

#[derive(Debug, Clone, Copy)]
struct TracePoint {
    p3: [f64; 3],
    uv1: [f64; 2],
    uv2: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct SeedCandidate {
    pt: TracePoint,
    tangent: [f64; 3],
    boundary: Option<BoundaryHit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundaryHit {
    U1Min,
    U1Max,
    V1Min,
    V1Max,
    U2Min,
    U2Max,
    V2Min,
    V2Max,
}

fn surface_aabb_hint(surf: &Surface) -> Option<([f64; 3], [f64; 3])> {
    match surf {
        Surface::Sphere { center, radius, .. } => Some((
            [
                center[0] - *radius,
                center[1] - *radius,
                center[2] - *radius,
            ],
            [
                center[0] + *radius,
                center[1] + *radius,
                center[2] + *radius,
            ],
        )),
        Surface::Torus {
            center,
            major_radius,
            minor_radius,
            ..
        } => {
            let r = *major_radius + *minor_radius;
            Some((
                [center[0] - r, center[1] - r, center[2] - *minor_radius],
                [center[0] + r, center[1] + r, center[2] + *minor_radius],
            ))
        }
        Surface::Nurbs(ns) => Some(ns.bounding_box()),
        _ => None,
    }
}

fn resolve_surface_box(
    surf: &Surface,
    explicit: Option<ParameterDomain2d>,
    partner: &Surface,
    partner_dom: Option<ParameterDomain2d>,
) -> Result<SurfaceBox, BrepError> {
    if let Some(((u_min, u1), (v_min, v1))) = explicit {
        let (periodic_u, periodic_v) = match surf {
            Surface::Cylinder { .. } | Surface::Cone { .. } | Surface::Sphere { .. } => {
                ((u1 - u_min - TAU).abs() <= 1e-9, false)
            }
            Surface::Torus { .. } => (
                (u1 - u_min - TAU).abs() <= 1e-9,
                (v1 - v_min - TAU).abs() <= 1e-9,
            ),
            Surface::Plane { .. } | Surface::Nurbs(_) => (false, false),
        };
        return Ok(SurfaceBox {
            u_min,
            u_max: u1,
            v_min,
            v_max: v1,
            periodic_u,
            periodic_v,
        });
    }

    match surf {
        Surface::Nurbs(ns) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            Ok(SurfaceBox {
                u_min,
                u_max,
                v_min,
                v_max,
                periodic_u: false,
                periodic_v: false,
            })
        }
        Surface::Sphere { .. } => Ok(SurfaceBox {
            u_min: 0.0,
            u_max: TAU,
            v_min: -FRAC_PI_2 + 1e-7,
            v_max: FRAC_PI_2 - 1e-7,
            periodic_u: true,
            periodic_v: false,
        }),
        Surface::Torus { .. } => Ok(SurfaceBox {
            u_min: 0.0,
            u_max: TAU,
            v_min: 0.0,
            v_max: TAU,
            periodic_u: true,
            periodic_v: true,
        }),
        Surface::Cylinder { origin, axis, .. } => {
            let (vmin, vmax) =
                if let Some((bmin, bmax)) = partner_aabb_or_sampled(partner, partner_dom)? {
                    let diag = norm3(sub3(bmax, bmin)).max(1.0);
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for sx in [bmin[0], bmax[0]] {
                        for sy in [bmin[1], bmax[1]] {
                            for sz in [bmin[2], bmax[2]] {
                                let z = dot3(sub3([sx, sy, sz], *origin), *axis);
                                lo = lo.min(z);
                                hi = hi.max(z);
                            }
                        }
                    }
                    (lo - 0.5 * diag, hi + 0.5 * diag)
                } else {
                    (-10.0, 10.0)
                };
            Ok(SurfaceBox {
                u_min: 0.0,
                u_max: TAU,
                v_min: vmin,
                v_max: vmax,
                periodic_u: true,
                periodic_v: false,
            })
        }
        Surface::Cone {
            apex,
            axis,
            half_angle,
            ..
        } => {
            let ca = half_angle.cos();
            let (vmin, vmax) =
                if let Some((bmin, bmax)) = partner_aabb_or_sampled(partner, partner_dom)? {
                    let diag = norm3(sub3(bmax, bmin)).max(1.0);
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for sx in [bmin[0], bmax[0]] {
                        for sy in [bmin[1], bmax[1]] {
                            for sz in [bmin[2], bmax[2]] {
                                let z = dot3(sub3([sx, sy, sz], *apex), *axis) / ca;
                                lo = lo.min(z);
                                hi = hi.max(z);
                            }
                        }
                    }
                    (lo - 0.5 * diag / ca, hi + 0.5 * diag / ca)
                } else {
                    (-10.0, 10.0)
                };
            Ok(SurfaceBox {
                u_min: 0.0,
                u_max: TAU,
                v_min: vmin,
                v_max: vmax,
                periodic_u: true,
                periodic_v: false,
            })
        }
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => {
            if let Some((bmin, bmax)) = partner_aabb_or_sampled(partner, partner_dom)? {
                let diag = norm3(sub3(bmax, bmin)).max(1.0);
                let pad = 0.25 * diag + 0.5;
                let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
                for sx in [bmin[0], bmax[0]] {
                    for sy in [bmin[1], bmax[1]] {
                        for sz in [bmin[2], bmax[2]] {
                            let rel = sub3([sx, sy, sz], *origin);
                            let u = dot3(rel, *u_axis);
                            let v = dot3(rel, *v_axis);
                            u0 = u0.min(u);
                            u1 = u1.max(u);
                            v0 = v0.min(v);
                            v1 = v1.max(v);
                        }
                    }
                }
                Ok(SurfaceBox {
                    u_min: u0 - pad,
                    u_max: u1 + pad,
                    v_min: v0 - pad,
                    v_max: v1 + pad,
                    periodic_u: false,
                    periodic_v: false,
                })
            } else {
                Ok(SurfaceBox {
                    u_min: -20.0,
                    u_max: 20.0,
                    v_min: -20.0,
                    v_max: 20.0,
                    periodic_u: false,
                    periodic_v: false,
                })
            }
        }
    }
}

type Aabb3 = ([f64; 3], [f64; 3]);

fn partner_aabb_or_sampled(
    surf: &Surface,
    dom: Option<ParameterDomain2d>,
) -> Result<Option<Aabb3>, BrepError> {
    if let Some(((u0, u1), (v0, v1))) = dom {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for i in 0..=8 {
            let u = u0 + (u1 - u0) * ((i as f64) / 8.0);
            for j in 0..=8 {
                let v = v0 + (v1 - v0) * ((j as f64) / 8.0);
                let p = surf.try_eval(u, v)?;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
        }
        return Ok(Some((bmin, bmax)));
    }
    Ok(surface_aabb_hint(surf))
}

#[derive(Debug, Clone, Copy)]
struct GridTri {
    p: [[f64; 3]; 3],
    uv: [[f64; 2]; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
}

fn build_surface_triangles(surf: &Surface, bx: &SurfaceBox) -> Result<Vec<GridTri>, BrepError> {
    let (us, vs) = match surf {
        Surface::Nurbs(ns) => (
            nurbs_span_samples(ns.knots_u(), bx.u_min, bx.u_max, ns.degree_u(), 96),
            nurbs_span_samples(ns.knots_v(), bx.v_min, bx.v_max, ns.degree_v(), 96),
        ),
        _ => {
            let (nu, nv) = bx.grid_counts(surf);
            let us: Vec<f64> = (0..=nu)
                .map(|i| bx.u_min + (bx.u_max - bx.u_min) * ((i as f64) / (nu as f64)))
                .collect();
            let vs: Vec<f64> = (0..=nv)
                .map(|j| bx.v_min + (bx.v_max - bx.v_min) * ((j as f64) / (nv as f64)))
                .collect();
            (us, vs)
        }
    };
    let nu = us.len().saturating_sub(1);
    let nv = vs.len().saturating_sub(1);
    let mut pts = Vec::with_capacity((nu + 1) * (nv + 1));
    let mut uvs = Vec::with_capacity((nu + 1) * (nv + 1));
    for &u in &us {
        for &v in &vs {
            pts.push(surf.try_eval(u, v)?);
            uvs.push([u, v]);
        }
    }

    let stride = nv + 1;
    let mut tris = Vec::with_capacity(nu * nv * 2);
    for i in 0..nu {
        for j in 0..nv {
            let i00 = i * stride + j;
            let i10 = (i + 1) * stride + j;
            let i01 = i * stride + (j + 1);
            let i11 = (i + 1) * stride + (j + 1);

            for tri_idx in [[i00, i10, i11], [i00, i11, i01]] {
                let p = [pts[tri_idx[0]], pts[tri_idx[1]], pts[tri_idx[2]]];
                let uv = [uvs[tri_idx[0]], uvs[tri_idx[1]], uvs[tri_idx[2]]];
                let (bmin, bmax) = tri_aabb(&p);
                tris.push(GridTri { p, uv, bmin, bmax });
            }
        }
    }
    Ok(tris)
}

fn tri_aabb(p: &[[f64; 3]; 3]) -> ([f64; 3], [f64; 3]) {
    let mut bmin = p[0];
    let mut bmax = p[0];
    for q in &p[1..] {
        for k in 0..3 {
            bmin[k] = bmin[k].min(q[k]);
            bmax[k] = bmax[k].max(q[k]);
        }
    }
    let pad = 1e-6;
    for k in 0..3 {
        bmin[k] -= pad;
        bmax[k] += pad;
    }
    (bmin, bmax)
}

fn aabb_overlap(amin: [f64; 3], amax: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> bool {
    amin[0] <= bmax[0]
        && amax[0] >= bmin[0]
        && amin[1] <= bmax[1]
        && amax[1] >= bmin[1]
        && amin[2] <= bmax[2]
        && amax[2] >= bmin[2]
}

fn tri_plane_uv_hits(
    tri_p: &[[f64; 3]; 3],
    tri_uv: &[[f64; 2]; 3],
    other_p: &[[f64; 3]; 3],
    other_uv: &[[f64; 2]; 3],
) -> Option<([f64; 2], [f64; 2])> {
    let n = cross3(sub3(other_p[1], other_p[0]), sub3(other_p[2], other_p[0]));
    let n_len = norm3(n);
    if n_len <= 1e-15 {
        return None;
    }
    let n_unit = scale3(n, 1.0 / n_len);
    let d = [
        dot3(sub3(tri_p[0], other_p[0]), n_unit),
        dot3(sub3(tri_p[1], other_p[0]), n_unit),
        dot3(sub3(tri_p[2], other_p[0]), n_unit),
    ];
    let tol = 1e-11;
    if (d[0] > tol && d[1] > tol && d[2] > tol) || (d[0] < -tol && d[1] < -tol && d[2] < -tol) {
        return None;
    }

    let mut hits = Vec::with_capacity(4);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        if d[i].abs() <= tol {
            if let Some(uv_o) = point_in_tri_uv(tri_p[i], other_p, other_uv) {
                hits.push((tri_uv[i], uv_o));
            }
        } else if (d[i] > 0.0 && d[j] < 0.0) || (d[i] < 0.0 && d[j] > 0.0) {
            let t = d[i] / (d[i] - d[j]);
            let p_hit = add3(tri_p[i], scale3(sub3(tri_p[j], tri_p[i]), t));
            if let Some(uv_o) = point_in_tri_uv(p_hit, other_p, other_uv) {
                let uv_t = [
                    tri_uv[i][0] + t * (tri_uv[j][0] - tri_uv[i][0]),
                    tri_uv[i][1] + t * (tri_uv[j][1] - tri_uv[i][1]),
                ];
                hits.push((uv_t, uv_o));
            }
        }
    }
    if hits.is_empty() {
        return None;
    }
    let inv = 1.0 / (hits.len() as f64);
    let mut sum1 = [0.0, 0.0];
    let mut sum2 = [0.0, 0.0];
    for (u1, u2) in hits {
        sum1[0] += u1[0];
        sum1[1] += u1[1];
        sum2[0] += u2[0];
        sum2[1] += u2[1];
    }
    Some((
        [sum1[0] * inv, sum1[1] * inv],
        [sum2[0] * inv, sum2[1] * inv],
    ))
}

fn point_in_tri_uv(p: [f64; 3], tri_p: &[[f64; 3]; 3], tri_uv: &[[f64; 2]; 3]) -> Option<[f64; 2]> {
    let v0 = sub3(tri_p[1], tri_p[0]);
    let v1 = sub3(tri_p[2], tri_p[0]);
    let v2 = sub3(p, tri_p[0]);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1e-24 {
        return None;
    }
    let b1 = (d11 * d20 - d01 * d21) / denom;
    let b2 = (d00 * d21 - d01 * d20) / denom;
    let b0 = 1.0 - b1 - b2;
    let eps = 1e-6;
    if b0 >= -eps && b1 >= -eps && b2 >= -eps {
        let u = b0 * tri_uv[0][0] + b1 * tri_uv[1][0] + b2 * tri_uv[2][0];
        let v = b0 * tri_uv[0][1] + b1 * tri_uv[1][1] + b2 * tri_uv[2][1];
        Some([u, v])
    } else {
        None
    }
}

fn tri_tri_seed(t1: &GridTri, t2: &GridTri) -> Option<([f64; 2], [f64; 2])> {
    if let Some((u1, u2)) = tri_plane_uv_hits(&t1.p, &t1.uv, &t2.p, &t2.uv) {
        return Some((u1, u2));
    }
    if let Some((u2, u1)) = tri_plane_uv_hits(&t2.p, &t2.uv, &t1.p, &t1.uv) {
        return Some((u1, u2));
    }
    None
}

fn march_surfaces(
    s1: &Surface,
    dom1: Option<ParameterDomain2d>,
    s2: &Surface,
    dom2: Option<ParameterDomain2d>,
    tol: f64,
) -> Result<Vec<SsiBranch>, BrepError> {
    let bx1 = resolve_surface_box(s1, dom1, s2, dom2)?;
    let bx2 = resolve_surface_box(s2, dom2, s1, dom1)?;

    let tris1 = build_surface_triangles(s1, &bx1)?;
    let tris2 = build_surface_triangles(s2, &bx2)?;

    let mut raw_seeds: Vec<SeedCandidate> = Vec::new();

    // 1. Boundary curve-surface intersection seeds on non-periodic edges of D1 and D2.
    collect_boundary_seeds(s1, &bx1, s2, &bx2, &tris2, true, &mut raw_seeds)?;
    collect_boundary_seeds(s2, &bx2, s1, &bx1, &tris1, false, &mut raw_seeds)?;

    // 2. Coarse (u1, v1, u2, v2) triangle-triangle intersection seeding.
    let pair_seeds: BTreeMap<usize, Vec<SeedCandidate>> = {
        let eval_row = |i1: usize| -> (usize, Vec<SeedCandidate>) {
            let t1 = &tris1[i1];
            let mut local = Vec::new();
            for t2 in &tris2 {
                if !aabb_overlap(t1.bmin, t1.bmax, t2.bmin, t2.bmax) {
                    continue;
                }
                if let Some((uv1_0, uv2_0)) = tri_tri_seed(t1, t2)
                    && let Some(cand) = polish_interior_seed(s1, &bx1, s2, &bx2, uv1_0, uv2_0)
                {
                    local.push(cand);
                }
            }
            (i1, local)
        };
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            (0..tris1.len()).into_par_iter().map(eval_row).collect()
        }
        #[cfg(not(feature = "rayon"))]
        {
            (0..tris1.len()).map(eval_row).collect()
        }
    };
    for (_, local) in pair_seeds {
        raw_seeds.extend(local);
    }

    if raw_seeds.is_empty() {
        return Ok(Vec::new());
    }

    // Deduplicate seeds close in 3D and UV with aligned tangents.
    let mut seeds: Vec<SeedCandidate> = Vec::new();
    for s in raw_seeds {
        let dup = seeds.iter().any(|existing| {
            norm3(sub3(existing.pt.p3, s.pt.p3)) < 1e-4
                && dot3(existing.tangent, s.tangent).abs() > 0.85
        });
        if !dup {
            seeds.push(s);
        }
    }

    let step_scale = estimate_step_scale(&tris1, &tris2);
    let mut traced_branches: Vec<(Vec<TracePoint>, bool)> = Vec::new();

    // Trace boundary seeds first for open curves, then remaining interior seeds for closed loops.
    for prefer_boundary in [true, false] {
        for seed in &seeds {
            if seed.boundary.is_some() != prefer_boundary {
                continue;
            }
            if seed_covered_by_branches(seed, &bx1, &bx2, &traced_branches, step_scale) {
                continue;
            }
            if let Some((pts, closed)) = trace_from_seed(s1, &bx1, s2, &bx2, *seed, step_scale)?
                && pts.len() >= 2
            {
                traced_branches.push((pts, closed));
            }
        }
    }

    let mut out = Vec::with_capacity(traced_branches.len());
    let target_tol = tol.min(RESIDUAL_TOL).min(REFINE_TARGET_TOL);
    for (pts, closed) in traced_branches {
        out.push(fit_branch_nurbs(
            s1, &bx1, s2, &bx2, pts, closed, target_tol,
        )?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn collect_boundary_seeds(
    sa: &Surface,
    bxa: &SurfaceBox,
    sb: &Surface,
    bxb: &SurfaceBox,
    tris_b: &[GridTri],
    sa_is_first: bool,
    out: &mut Vec<SeedCandidate>,
) -> Result<(), BrepError> {
    let mut fixed_specs: Vec<(bool, f64, BoundaryHit)> = Vec::new();
    if !bxa.periodic_u {
        fixed_specs.push((
            true,
            bxa.u_min,
            if sa_is_first {
                BoundaryHit::U1Min
            } else {
                BoundaryHit::U2Min
            },
        ));
        fixed_specs.push((
            true,
            bxa.u_max,
            if sa_is_first {
                BoundaryHit::U1Max
            } else {
                BoundaryHit::U2Max
            },
        ));
    }
    if !bxa.periodic_v {
        fixed_specs.push((
            false,
            bxa.v_min,
            if sa_is_first {
                BoundaryHit::V1Min
            } else {
                BoundaryHit::V2Min
            },
        ));
        fixed_specs.push((
            false,
            bxa.v_max,
            if sa_is_first {
                BoundaryHit::V1Max
            } else {
                BoundaryHit::V2Max
            },
        ));
    }

    let sb_boost = match sb {
        Surface::Nurbs(ns) => {
            let su = nurbs_span_count(ns.knots_u(), bxb.u_min, bxb.u_max);
            let sv = nurbs_span_count(ns.knots_v(), bxb.v_min, bxb.v_max);
            (su.max(sv) * (ns.degree_u().max(ns.degree_v()) + 2)).clamp(40, 128)
        }
        _ => 40usize,
    };
    for (is_u_fixed, fixed_val, b_tag) in fixed_specs {
        let (w0, w1) = if is_u_fixed {
            (bxa.v_min, bxa.v_max)
        } else {
            (bxa.u_min, bxa.u_max)
        };
        let n_seg = match sa {
            Surface::Nurbs(ns) => {
                let (spans, deg) = if is_u_fixed {
                    (nurbs_span_count(ns.knots_v(), w0, w1), ns.degree_v())
                } else {
                    (nurbs_span_count(ns.knots_u(), w0, w1), ns.degree_u())
                };
                (spans * (deg + 3).max(5)).max(sb_boost).clamp(40, 256)
            }
            _ => sb_boost,
        };
        for k in 0..n_seg {
            let wa = w0 + (w1 - w0) * ((k as f64) / (n_seg as f64));
            let wb = w0 + (w1 - w0) * (((k + 1) as f64) / (n_seg as f64));
            let (uva, uvb) = if is_u_fixed {
                ([fixed_val, wa], [fixed_val, wb])
            } else {
                ([wa, fixed_val], [wb, fixed_val])
            };
            let pa = sa.try_eval(uva[0], uva[1])?;
            let pb = sa.try_eval(uvb[0], uvb[1])?;
            let mut seg_min = [pa[0].min(pb[0]), pa[1].min(pb[1]), pa[2].min(pb[2])];
            let mut seg_max = [pa[0].max(pb[0]), pa[1].max(pb[1]), pa[2].max(pb[2])];
            for d in 0..3 {
                seg_min[d] -= 1e-6;
                seg_max[d] += 1e-6;
            }
            for tb in tris_b {
                if !aabb_overlap(seg_min, seg_max, tb.bmin, tb.bmax) {
                    continue;
                }
                if let Some((frac, uv_b0)) = segment_tri_hit(pa, pb, &tb.p, &tb.uv) {
                    let w_init = wa + frac * (wb - wa);
                    let uv_a0 = if is_u_fixed {
                        [fixed_val, w_init]
                    } else {
                        [w_init, fixed_val]
                    };
                    let (uv1_0, uv2_0) = if sa_is_first {
                        (uv_a0, uv_b0)
                    } else {
                        (uv_b0, uv_a0)
                    };
                    let (s1_ref, bx1_ref, s2_ref, bx2_ref) = if sa_is_first {
                        (sa, bxa, sb, bxb)
                    } else {
                        (sb, bxb, sa, bxa)
                    };
                    if let Some(pt) =
                        solve_boundary_3x3(s1_ref, bx1_ref, s2_ref, bx2_ref, b_tag, uv1_0, uv2_0)
                        && let Some(t) = intersection_tangent(s1_ref, s2_ref, pt.uv1, pt.uv2)
                    {
                        out.push(SeedCandidate {
                            pt,
                            tangent: t,
                            boundary: Some(b_tag),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn segment_tri_hit(
    pa: [f64; 3],
    pb: [f64; 3],
    tri_p: &[[f64; 3]; 3],
    tri_uv: &[[f64; 2]; 3],
) -> Option<(f64, [f64; 2])> {
    let n = cross3(sub3(tri_p[1], tri_p[0]), sub3(tri_p[2], tri_p[0]));
    let n_len = norm3(n);
    if n_len <= 1e-15 {
        return None;
    }
    let n_unit = scale3(n, 1.0 / n_len);
    let da = dot3(sub3(pa, tri_p[0]), n_unit);
    let db = dot3(sub3(pb, tri_p[0]), n_unit);
    let denom = da - db;
    if denom.abs() <= 1e-14 {
        return None;
    }
    let frac = da / denom;
    if !(-1e-6..=1.0 + 1e-6).contains(&frac) {
        return None;
    }
    let frac_c = frac.clamp(0.0, 1.0);
    let p_hit = add3(pa, scale3(sub3(pb, pa), frac_c));
    let uv = point_in_tri_uv(p_hit, tri_p, tri_uv)?;
    Some((frac_c, uv))
}

fn estimate_step_scale(tris1: &[GridTri], tris2: &[GridTri]) -> f64 {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for t in tris1.iter().chain(tris2.iter()) {
        for k in 0..3 {
            bmin[k] = bmin[k].min(t.bmin[k]);
            bmax[k] = bmax[k].max(t.bmax[k]);
        }
    }
    let diag = norm3(sub3(bmax, bmin));
    if diag.is_finite() && diag > 0.0 {
        (diag * 0.015).clamp(1e-3, 0.25)
    } else {
        0.05
    }
}

fn intersection_tangent(
    s1: &Surface,
    s2: &Surface,
    uv1: [f64; 2],
    uv2: [f64; 2],
) -> Option<[f64; 3]> {
    let d1 = s1.derivatives(uv1[0], uv1[1]).ok()?;
    let d2 = s2.derivatives(uv2[0], uv2[1]).ok()?;
    let n1 = normalize3(cross3(d1.du, d1.dv), "n1").ok()?;
    let n2 = normalize3(cross3(d2.du, d2.dv), "n2").ok()?;
    normalize3(cross3(n1, n2), "tangent").ok()
}

fn polish_interior_seed(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    uv1_0: [f64; 2],
    uv2_0: [f64; 2],
) -> Option<SeedCandidate> {
    let d1 = s1.derivatives(uv1_0[0], uv1_0[1]).ok()?;
    let d2 = s2.derivatives(uv2_0[0], uv2_0[1]).ok()?;
    let p_pred = scale3(add3(d1.p, d2.p), 0.5);
    let t = intersection_tangent(s1, s2, uv1_0, uv2_0)?;
    let (pt, _) = newton_4d_corrector(s1, bx1, s2, bx2, uv1_0, uv2_0, p_pred, t)?;
    let t_fin = intersection_tangent(s1, s2, pt.uv1, pt.uv2)?;
    Some(SeedCandidate {
        pt,
        tangent: t_fin,
        boundary: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn newton_4d_corrector(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    init_uv1: [f64; 2],
    init_uv2: [f64; 2],
    p_pred: [f64; 3],
    tangent: [f64; 3],
) -> Option<(TracePoint, usize)> {
    let (mut u1, mut v1) = bx1.clamp_uv(init_uv1[0], init_uv1[1]);
    let (mut u2, mut v2) = bx2.clamp_uv(init_uv2[0], init_uv2[1]);

    for iter in 0..MAX_NEWTON_ITERS {
        let d1 = s1.derivatives(u1, v1).ok()?;
        let d2 = s2.derivatives(u2, v2).ok()?;
        let diff = sub3(d1.p, d2.p);
        let plane_err = dot3(sub3(d1.p, p_pred), tangent);
        let res = norm3(diff).hypot(plane_err);

        if res <= NEWTON_TOL {
            return Some((
                TracePoint {
                    p3: scale3(add3(d1.p, d2.p), 0.5),
                    uv1: [u1, v1],
                    uv2: [u2, v2],
                },
                iter,
            ));
        }

        let j = [
            [d1.du[0], d1.dv[0], -d2.du[0], -d2.dv[0]],
            [d1.du[1], d1.dv[1], -d2.du[1], -d2.dv[1]],
            [d1.du[2], d1.dv[2], -d2.du[2], -d2.dv[2]],
            [dot3(d1.du, tangent), dot3(d1.dv, tangent), 0.0, 0.0],
        ];
        let rhs = [-diff[0], -diff[1], -diff[2], -plane_err];
        let dx = solve_linear(j, rhs)?;

        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..6 {
            let nu1 = u1 + alpha * dx[0];
            let nv1 = v1 + alpha * dx[1];
            let nu2 = u2 + alpha * dx[2];
            let nv2 = v2 + alpha * dx[3];
            if !bx1.contains_uv(nu1, nv1, 1e-6) || !bx2.contains_uv(nu2, nv2, 1e-6) {
                alpha *= 0.5;
                continue;
            }
            let (cu1, cv1) = bx1.clamp_uv(nu1, nv1);
            let (cu2, cv2) = bx2.clamp_uv(nu2, nv2);
            if let (Ok(p1n), Ok(p2n)) = (s1.try_eval(cu1, cv1), s2.try_eval(cu2, cv2)) {
                let res_n = norm3(sub3(p1n, p2n)).hypot(dot3(sub3(p1n, p_pred), tangent));
                if res_n < res || alpha <= 0.0625 {
                    u1 = cu1;
                    v1 = cv1;
                    u2 = cu2;
                    v2 = cv2;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            return None;
        }
    }

    let (d1, d2) = (s1.derivatives(u1, v1).ok()?, s2.derivatives(u2, v2).ok()?);
    let diff = norm3(sub3(d1.p, d2.p));
    let plane_err = dot3(sub3(d1.p, p_pred), tangent).abs();
    if diff <= 1e-10 && plane_err <= 1e-10 {
        Some((
            TracePoint {
                p3: scale3(add3(d1.p, d2.p), 0.5),
                uv1: [u1, v1],
                uv2: [u2, v2],
            },
            MAX_NEWTON_ITERS,
        ))
    } else {
        None
    }
}

fn predict_uv_step(
    s1: &Surface,
    s2: &Surface,
    uv1: [f64; 2],
    uv2: [f64; 2],
    tangent: [f64; 3],
    step: f64,
) -> Option<[f64; 4]> {
    let d1 = s1.derivatives(uv1[0], uv1[1]).ok()?;
    let d2 = s2.derivatives(uv2[0], uv2[1]).ok()?;
    let j = [
        [d1.du[0], d1.dv[0], -d2.du[0], -d2.dv[0]],
        [d1.du[1], d1.dv[1], -d2.du[1], -d2.dv[1]],
        [d1.du[2], d1.dv[2], -d2.du[2], -d2.dv[2]],
        [dot3(d1.du, tangent), dot3(d1.dv, tangent), 0.0, 0.0],
    ];
    solve_linear(j, [0.0, 0.0, 0.0, step])
}

#[allow(clippy::too_many_arguments)]
fn solve_boundary_3x3(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    hit: BoundaryHit,
    init_uv1: [f64; 2],
    init_uv2: [f64; 2],
) -> Option<TracePoint> {
    let mut x = [init_uv1[0], init_uv1[1], init_uv2[0], init_uv2[1]];
    let (fixed_idx, fixed_val) = match hit {
        BoundaryHit::U1Min => (0, bx1.u_min),
        BoundaryHit::U1Max => (0, bx1.u_max),
        BoundaryHit::V1Min => (1, bx1.v_min),
        BoundaryHit::V1Max => (1, bx1.v_max),
        BoundaryHit::U2Min => (2, bx2.u_min),
        BoundaryHit::U2Max => (2, bx2.u_max),
        BoundaryHit::V2Min => (3, bx2.v_min),
        BoundaryHit::V2Max => (3, bx2.v_max),
    };
    x[fixed_idx] = fixed_val;
    let free = match fixed_idx {
        0 => [1usize, 2, 3],
        1 => [0usize, 2, 3],
        2 => [0usize, 1, 3],
        _ => [0usize, 1, 2],
    };

    for _ in 0..MAX_NEWTON_ITERS {
        let d1 = s1.derivatives(x[0], x[1]).ok()?;
        let d2 = s2.derivatives(x[2], x[3]).ok()?;
        let f = sub3(d1.p, d2.p);
        let res = norm3(f);
        if res <= NEWTON_TOL {
            if !bx1.contains_uv(x[0], x[1], 1e-8) || !bx2.contains_uv(x[2], x[3], 1e-8) {
                return None;
            }
            let (u1, v1) = bx1.clamp_uv(x[0], x[1]);
            let (u2, v2) = bx2.clamp_uv(x[2], x[3]);
            return Some(TracePoint {
                p3: scale3(add3(d1.p, d2.p), 0.5),
                uv1: [u1, v1],
                uv2: [u2, v2],
            });
        }

        let cols = [d1.du, d1.dv, scale3(d2.du, -1.0), scale3(d2.dv, -1.0)];
        let j = [
            [cols[free[0]][0], cols[free[1]][0], cols[free[2]][0]],
            [cols[free[0]][1], cols[free[1]][1], cols[free[2]][1]],
            [cols[free[0]][2], cols[free[1]][2], cols[free[2]][2]],
        ];
        let dx = solve_linear(j, [-f[0], -f[1], -f[2]])?;

        let mut alpha = 1.0;
        let mut moved = false;
        for _ in 0..6 {
            let mut nx = x;
            nx[free[0]] += alpha * dx[0];
            nx[free[1]] += alpha * dx[1];
            nx[free[2]] += alpha * dx[2];
            if !bx1.contains_uv(nx[0], nx[1], 1e-8) || !bx2.contains_uv(nx[2], nx[3], 1e-8) {
                alpha *= 0.5;
                continue;
            }
            let (cu1, cv1) = bx1.clamp_uv(nx[0], nx[1]);
            let (cu2, cv2) = bx2.clamp_uv(nx[2], nx[3]);
            nx = [cu1, cv1, cu2, cv2];
            nx[fixed_idx] = fixed_val;
            if let (Ok(p1n), Ok(p2n)) = (s1.try_eval(nx[0], nx[1]), s2.try_eval(nx[2], nx[3]))
                && (norm3(sub3(p1n, p2n)) < res || alpha <= 0.0625)
            {
                x = nx;
                moved = true;
                break;
            }
            alpha *= 0.5;
        }
        if !moved {
            return None;
        }
    }
    None
}

fn first_crossed_boundary(
    curr_uv1: [f64; 2],
    curr_uv2: [f64; 2],
    next_uv1: [f64; 2],
    next_uv2: [f64; 2],
    bx1: &SurfaceBox,
    bx2: &SurfaceBox,
) -> Option<(BoundaryHit, f64)> {
    let mut best: Option<(BoundaryHit, f64)> = None;
    let mut check = |hit: BoundaryHit, a: f64, b: f64, bound: f64, is_min: bool| {
        let out = if is_min { b < bound } else { b > bound };
        if out && (b - a).abs() > 1e-15 {
            let alpha = ((bound - a) / (b - a)).clamp(0.0, 1.0);
            if best.is_none_or(|(_, ba)| alpha < ba) {
                best = Some((hit, alpha));
            }
        }
    };
    if !bx1.periodic_u {
        check(
            BoundaryHit::U1Min,
            curr_uv1[0],
            next_uv1[0],
            bx1.u_min,
            true,
        );
        check(
            BoundaryHit::U1Max,
            curr_uv1[0],
            next_uv1[0],
            bx1.u_max,
            false,
        );
    }
    if !bx1.periodic_v {
        check(
            BoundaryHit::V1Min,
            curr_uv1[1],
            next_uv1[1],
            bx1.v_min,
            true,
        );
        check(
            BoundaryHit::V1Max,
            curr_uv1[1],
            next_uv1[1],
            bx1.v_max,
            false,
        );
    }
    if !bx2.periodic_u {
        check(
            BoundaryHit::U2Min,
            curr_uv2[0],
            next_uv2[0],
            bx2.u_min,
            true,
        );
        check(
            BoundaryHit::U2Max,
            curr_uv2[0],
            next_uv2[0],
            bx2.u_max,
            false,
        );
    }
    if !bx2.periodic_v {
        check(
            BoundaryHit::V2Min,
            curr_uv2[1],
            next_uv2[1],
            bx2.v_min,
            true,
        );
        check(
            BoundaryHit::V2Max,
            curr_uv2[1],
            next_uv2[1],
            bx2.v_max,
            false,
        );
    }
    best
}

fn seed_covered_by_branches(
    seed: &SeedCandidate,
    bx1: &SurfaceBox,
    bx2: &SurfaceBox,
    branches: &[(Vec<TracePoint>, bool)],
    step_scale: f64,
) -> bool {
    let tol3 = (step_scale * 2.5).max(1e-3);
    for (pts, _) in branches {
        for (idx, p) in pts.iter().enumerate() {
            if norm3(sub3(p.p3, seed.pt.p3)) <= tol3 {
                let du1 = (bx1.wrap_periodic_u(seed.pt.uv1[0], p.uv1[0]) - p.uv1[0]).abs();
                let dv1 = (bx1.wrap_periodic_v(seed.pt.uv1[1], p.uv1[1]) - p.uv1[1]).abs();
                let du2 = (bx2.wrap_periodic_u(seed.pt.uv2[0], p.uv2[0]) - p.uv2[0]).abs();
                let dv2 = (bx2.wrap_periodic_v(seed.pt.uv2[1], p.uv2[1]) - p.uv2[1]).abs();
                if du1 < bx1.uv_tol_u()
                    && dv1 < bx1.uv_tol_v()
                    && du2 < bx2.uv_tol_u()
                    && dv2 < bx2.uv_tol_v()
                {
                    let prev = &pts[idx.saturating_sub(1)];
                    let next = &pts[(idx + 1).min(pts.len() - 1)];
                    let seg = sub3(next.p3, prev.p3);
                    let seg_len = norm3(seg);
                    if seg_len <= 1e-14
                        || dot3(scale3(seg, 1.0 / seg_len), seed.tangent).abs() > 0.7
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn trace_from_seed(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    seed: SeedCandidate,
    base_step: f64,
) -> Result<Option<(Vec<TracePoint>, bool)>, BrepError> {
    let mut init_dir = seed.tangent;
    if let Some(b_hit) = seed.boundary
        && let Some(dx) = predict_uv_step(s1, s2, seed.pt.uv1, seed.pt.uv2, init_dir, base_step)
    {
        let inward = match b_hit {
            BoundaryHit::U1Min => dx[0] >= 0.0,
            BoundaryHit::U1Max => dx[0] <= 0.0,
            BoundaryHit::V1Min => dx[1] >= 0.0,
            BoundaryHit::V1Max => dx[1] <= 0.0,
            BoundaryHit::U2Min => dx[2] >= 0.0,
            BoundaryHit::U2Max => dx[2] <= 0.0,
            BoundaryHit::V2Min => dx[3] >= 0.0,
            BoundaryHit::V2Max => dx[3] <= 0.0,
        };
        if !inward {
            init_dir = scale3(init_dir, -1.0);
        }
    }

    let (fwd, closed) = trace_one_direction(
        s1,
        bx1,
        s2,
        bx2,
        seed.pt,
        init_dir,
        base_step,
        seed.boundary.is_none(),
    );

    if closed {
        return Ok(Some((fwd, true)));
    }

    if seed.boundary.is_some() {
        return Ok(Some((fwd, false)));
    }

    let (mut back, _) = trace_one_direction(
        s1,
        bx1,
        s2,
        bx2,
        seed.pt,
        scale3(init_dir, -1.0),
        base_step,
        false,
    );
    if back.len() > 1 {
        back.remove(0);
        back.reverse();
        back.extend(fwd);
        Ok(Some((back, false)))
    } else {
        Ok(Some((fwd, false)))
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_one_direction(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    start: TracePoint,
    start_dir: [f64; 3],
    base_step: f64,
    allow_close: bool,
) -> (Vec<TracePoint>, bool) {
    let mut pts = vec![start];
    let mut curr = start;
    let mut t_curr = start_dir;
    let mut step = base_step;
    let min_step = (base_step * 1e-3).max(1e-5);
    let max_step = (base_step * 2.5).min(0.25);

    for _ in 0..MAX_MARCH_STEPS {
        if allow_close && pts.len() >= 8 {
            let d_start = norm3(sub3(curr.p3, start.p3));
            let approaching = dot3(sub3(start.p3, curr.p3), t_curr) > 0.0;
            if (approaching && d_start <= 1.8 * step) || d_start <= 0.9 * step {
                let u1_end = bx1.wrap_periodic_u(start.uv1[0], curr.uv1[0]);
                let v1_end = bx1.wrap_periodic_v(start.uv1[1], curr.uv1[1]);
                let u2_end = bx2.wrap_periodic_u(start.uv2[0], curr.uv2[0]);
                let v2_end = bx2.wrap_periodic_v(start.uv2[1], curr.uv2[1]);
                let uv_dist = (u1_end - curr.uv1[0])
                    .abs()
                    .max((v1_end - curr.uv1[1]).abs())
                    .max((u2_end - curr.uv2[0]).abs())
                    .max((v2_end - curr.uv2[1]).abs());
                if uv_dist < 0.75 {
                    if !approaching && pts.len() > 2 {
                        pts.pop();
                    }
                    pts.push(TracePoint {
                        p3: start.p3,
                        uv1: [u1_end, v1_end],
                        uv2: [u2_end, v2_end],
                    });
                    return (pts, true);
                }
            }
        }

        let Some(dx_pred) = predict_uv_step(s1, s2, curr.uv1, curr.uv2, t_curr, step) else {
            break;
        };
        let next_uv1 = [curr.uv1[0] + dx_pred[0], curr.uv1[1] + dx_pred[1]];
        let next_uv2 = [curr.uv2[0] + dx_pred[2], curr.uv2[1] + dx_pred[3]];

        if let Some((b_hit, alpha)) =
            first_crossed_boundary(curr.uv1, curr.uv2, next_uv1, next_uv2, bx1, bx2)
        {
            let b_uv1 = [
                curr.uv1[0] + alpha * dx_pred[0],
                curr.uv1[1] + alpha * dx_pred[1],
            ];
            let b_uv2 = [
                curr.uv2[0] + alpha * dx_pred[2],
                curr.uv2[1] + alpha * dx_pred[3],
            ];
            if let Some(b_pt) = solve_boundary_3x3(s1, bx1, s2, bx2, b_hit, b_uv1, b_uv2)
                && norm3(sub3(b_pt.p3, curr.p3)) > 1e-11
            {
                pts.push(b_pt);
            }
            return (pts, false);
        }

        let p_pred = add3(curr.p3, scale3(t_curr, step));
        let Some((next_pt, iters)) =
            newton_4d_corrector(s1, bx1, s2, bx2, next_uv1, next_uv2, p_pred, t_curr)
        else {
            if step <= min_step {
                break;
            }
            step = (step * 0.5).max(min_step);
            continue;
        };

        let Some(mut t_next) = intersection_tangent(s1, s2, next_pt.uv1, next_pt.uv2) else {
            break;
        };
        if dot3(t_next, t_curr) < 0.0 {
            t_next = scale3(t_next, -1.0);
        }

        let cos_ang = dot3(t_curr, t_next).clamp(-1.0, 1.0);
        let ang = cos_ang.acos();
        if ang > 0.12 && step > min_step {
            step = (step * 0.5).max(min_step);
            continue;
        }

        if norm3(sub3(next_pt.p3, curr.p3)) > 1e-11 {
            pts.push(next_pt);
            curr = next_pt;
            t_curr = t_next;
        } else {
            break;
        }

        if iters <= 3 && ang < 0.03 {
            step = (step * 1.25).min(max_step);
        }
    }
    (pts, false)
}

fn fit_branch_nurbs(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    mut pts: Vec<TracePoint>,
    closed: bool,
    target_tol: f64,
) -> Result<SsiBranch, BrepError> {
    dedup_trace_points(&mut pts, closed);
    if pts.len() < 2 {
        return match pts.first() {
            Some(first) => Ok(SsiBranch::Point(first.p3)),
            None => Err(BrepError::DegenerateTopology(
                "SSI branch trace produced zero points".to_string(),
            )),
        };
    }

    // Resample to equal arc-length intervals so Lee's centripetal parameterization keeps
    // unit parametric speed smooth and avoids step-jump Gibbs ringing near ends or closures.
    let init_segs = pts.len().saturating_sub(1).max(4);
    if let Some(mut uniform) = resample_equal_arc(s1, bx1, s2, bx2, &pts, init_segs) {
        dedup_trace_points(&mut uniform, closed);
        if uniform.len() >= 2 {
            pts = uniform;
        }
    }

    // Fallback midpoint insertion if arc length was too small to resample above.
    for _ in 0..3 {
        if pts.len() >= 5 {
            break;
        }
        let mut refined = Vec::with_capacity(pts.len() * 2 - 1);
        for w in pts.windows(2) {
            refined.push(w[0]);
            if let Some(mid) = refine_span_midpoint(s1, bx1, s2, bx2, w[0], w[1]) {
                refined.push(mid);
            }
        }
        if let Some(&last) = pts.last() {
            refined.push(last);
        }
        pts = refined;
        dedup_trace_points(&mut pts, closed);
    }
    if pts.len() < 2 {
        return match pts.first() {
            Some(first) => Ok(SsiBranch::Point(first.p3)),
            None => Err(BrepError::DegenerateTopology(
                "SSI branch trace collapsed after deduplication".to_string(),
            )),
        };
    }

    let deg = (pts.len() - 1).min(3);
    let mut curve3d = interpolate_3d(&pts, deg, closed, s1, s2)?;
    let mut pc1_fit = try_interpolate_pcurve(&pts, true, bx1)?;
    let mut pc2_fit = try_interpolate_pcurve(&pts, false, bx2)?;

    // Global uniform equal-arc refinement preserves O(h^4) convergence across all spans.
    let eval_tol = (target_tol * 0.2).min(1e-9);
    const MAX_FIT_SEGS: usize = 1024;
    for _ in 0..6 {
        let mut max_err = max_curve_residual(&curve3d, &pts, s1, bx1, s2, bx2)?;
        if let Some(ref fp1) = pc1_fit {
            max_err = max_err.max(max_pcurve_residual(fp1, s1, s2, bx2, target_tol)?);
        }
        if let Some(ref fp2) = pc2_fit {
            max_err = max_err.max(max_pcurve_residual(fp2, s2, s1, bx1, target_tol)?);
        }
        if max_err < eval_tol {
            break;
        }

        let n_curr = pts.len().saturating_sub(1);
        if n_curr >= MAX_FIT_SEGS {
            break;
        }
        let scale = (max_err / (0.25 * eval_tol)).powf(0.25).clamp(1.35, 2.8);
        let n_next = (((n_curr as f64) * scale).ceil() as usize).clamp(n_curr + 1, MAX_FIT_SEGS);
        let Some(mut next_pts) = resample_equal_arc(s1, bx1, s2, bx2, &pts, n_next) else {
            break;
        };
        dedup_trace_points(&mut next_pts, closed);
        if next_pts.len() <= pts.len() {
            break;
        }
        pts = next_pts;
        let next_deg = (pts.len() - 1).min(3);
        curve3d = interpolate_3d(&pts, next_deg, closed, s1, s2)?;
        pc1_fit = try_interpolate_pcurve(&pts, true, bx1)?;
        pc2_fit = try_interpolate_pcurve(&pts, false, bx2)?;
    }

    let dom = curve3d.domain();

    Ok(SsiBranch::Curve3d {
        curve: Curve::Nurbs(curve3d),
        t_range: Some(dom),
        pcurve1: pc1_fit.map(|f| Curve2d::Nurbs(f.curve)),
        pcurve2: pc2_fit.map(|f| Curve2d::Nurbs(f.curve)),
    })
}

struct FittedPcurve {
    curve: NurbsCurve2d,
    uv_pts: Vec<[f64; 2]>,
}

fn max_residual_over_u_bar(
    u_bar: &[f64],
    mut eval_err: impl FnMut(f64) -> Result<f64, BrepError>,
) -> Result<f64, BrepError> {
    let n_seg = u_bar.len().saturating_sub(1);
    let mut max_err = 0.0_f64;
    for (seg_idx, w) in u_bar.windows(2).enumerate() {
        let ta = w[0];
        let tb = w[1];
        if tb - ta <= 1e-14 {
            continue;
        }
        let fracs: &[f64] = if seg_idx < 4 || seg_idx + 4 >= n_seg {
            &[0.25, 0.5, 0.75]
        } else {
            &[0.5]
        };
        for &frac in fracs {
            let t = ta + frac * (tb - ta);
            max_err = max_err.max(eval_err(t)?);
        }
    }
    Ok(max_err)
}

fn max_curve_residual(
    curve3d: &NurbsCurve,
    pts: &[TracePoint],
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
) -> Result<f64, BrepError> {
    let u_bar = centripetal_params_3d(pts);
    max_residual_over_u_bar(&u_bar, |t| {
        let p = curve3d.eval(t)?;
        let err1 = surface_residual_near(s1, bx1, p)?;
        let err2 = surface_residual_near(s2, bx2, p)?;
        Ok(err1.max(err2))
    })
}

fn max_pcurve_residual(
    fp: &FittedPcurve,
    on_surf: &Surface,
    other_surf: &Surface,
    other_bx: &SurfaceBox,
    fail_penalty: f64,
) -> Result<f64, BrepError> {
    let u_bar = centripetal_params_2d(&fp.uv_pts);
    max_residual_over_u_bar(&u_bar, |t| {
        let uv = fp.curve.eval(t)?;
        match on_surf.try_eval(uv[0], uv[1]) {
            Ok(p) => surface_residual_near(other_surf, other_bx, p),
            Err(_) => Ok(fail_penalty),
        }
    })
}

fn resample_equal_arc(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    pts: &[TracePoint],
    n_seg: usize,
) -> Option<Vec<TracePoint>> {
    if pts.len() < 2 || n_seg == 0 {
        return None;
    }
    let mut arc = Vec::with_capacity(pts.len());
    arc.push(0.0);
    let mut total = 0.0_f64;
    for w in pts.windows(2) {
        total += norm3(sub3(w[1].p3, w[0].p3));
        arc.push(total);
    }
    if !total.is_finite() || total <= 1e-10 {
        return None;
    }
    let max_n = ((total / 1e-9).floor() as usize).max(1);
    let n = n_seg.min(1200).min(max_n);
    if n < 2 {
        return None;
    }

    let mut out = Vec::with_capacity(n + 1);
    out.push(pts[0]);
    let mut seg = 0usize;
    for k in 1..n {
        let s_target = total * ((k as f64) / (n as f64));
        while seg + 2 < arc.len() && arc[seg + 1] < s_target {
            seg += 1;
        }
        let span = arc[seg + 1] - arc[seg];
        let frac = if span > 1e-15 {
            ((s_target - arc[seg]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = pts[seg];
        let b = pts[seg + 1];
        let chord = sub3(b.p3, a.p3);
        let p_pred = add3(a.p3, scale3(chord, frac));
        let uv1_g = [
            a.uv1[0] + frac * delta_periodic(a.uv1[0], b.uv1[0], bx1.periodic_u),
            a.uv1[1] + frac * delta_periodic(a.uv1[1], b.uv1[1], bx1.periodic_v),
        ];
        let uv2_g = [
            a.uv2[0] + frac * delta_periodic(a.uv2[0], b.uv2[0], bx2.periodic_u),
            a.uv2[1] + frac * delta_periodic(a.uv2[1], b.uv2[1], bx2.periodic_v),
        ];
        let tang = normalize3(chord, "resample chord")
            .ok()
            .or_else(|| intersection_tangent(s1, s2, uv1_g, uv2_g))?;
        let (mut pt, _) = newton_4d_corrector(s1, bx1, s2, bx2, uv1_g, uv2_g, p_pred, tang)?;
        if let Some(&prev) = out.last() {
            pt.uv1[0] = bx1.wrap_periodic_u(pt.uv1[0], prev.uv1[0]);
            pt.uv1[1] = bx1.wrap_periodic_v(pt.uv1[1], prev.uv1[1]);
            pt.uv2[0] = bx2.wrap_periodic_u(pt.uv2[0], prev.uv2[0]);
            pt.uv2[1] = bx2.wrap_periodic_v(pt.uv2[1], prev.uv2[1]);
        }
        out.push(pt);
    }
    if let Some(&last) = pts.last() {
        let mut end_pt = last;
        if let Some(&prev) = out.last() {
            end_pt.uv1[0] = bx1.wrap_periodic_u(end_pt.uv1[0], prev.uv1[0]);
            end_pt.uv1[1] = bx1.wrap_periodic_v(end_pt.uv1[1], prev.uv1[1]);
            end_pt.uv2[0] = bx2.wrap_periodic_u(end_pt.uv2[0], prev.uv2[0]);
            end_pt.uv2[1] = bx2.wrap_periodic_v(end_pt.uv2[1], prev.uv2[1]);
        }
        out.push(end_pt);
    }
    Some(out)
}

fn interpolate_3d(
    pts: &[TracePoint],
    degree: usize,
    closed: bool,
    s1: &Surface,
    s2: &Surface,
) -> Result<NurbsCurve, BrepError> {
    let pts3: Vec<[f64; 3]> = pts.iter().map(|p| p.p3).collect();
    if closed && pts.len() >= 4 {
        // Enforce matched C1 endpoint tangents at the closure seam so closed loops have no kink.
        let p0 = pts[0];
        let mut total_arc = 0.0_f64;
        for w in pts3.windows(2) {
            total_arc += norm3(sub3(w[1], w[0]));
        }
        if total_arc > 1e-12
            && let (Ok(n1), Ok(n2)) = (
                s1.try_normal(p0.uv1[0], p0.uv1[1]),
                s2.try_normal(p0.uv2[0], p0.uv2[1]),
            )
        {
            let raw_t = cross3(n1, n2);
            let t_len = norm3(raw_t);
            if t_len > 1e-10 {
                let mut t_unit = scale3(raw_t, 1.0 / t_len);
                let chord = sub3(pts[1].p3, pts[0].p3);
                if dot3(t_unit, chord) < 0.0 {
                    t_unit = scale3(t_unit, -1.0);
                }
                let d1 = scale3(t_unit, total_arc);
                if let Ok(smooth) =
                    NurbsCurve::interpolate_g2(&pts3, Some(d1), Some(d1), None, None)
                {
                    return Ok(smooth);
                }
            }
        }
    }
    Ok(NurbsCurve::interpolate(&pts3, degree)?)
}

fn try_interpolate_pcurve(
    pts: &[TracePoint],
    first: bool,
    bx: &SurfaceBox,
) -> Result<Option<FittedPcurve>, BrepError> {
    let mut uv_pts: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        let mut uv = if first { p.uv1 } else { p.uv2 };
        if let Some(&prev) = uv_pts.last() {
            uv[0] = bx.wrap_periodic_u(uv[0], prev[0]);
            uv[1] = bx.wrap_periodic_v(uv[1], prev[1]);
            if (uv[0] - prev[0]).hypot(uv[1] - prev[1]) <= 1e-11 {
                continue;
            }
        }
        uv_pts.push(uv);
    }
    if uv_pts.len() < 2 {
        return Ok(None);
    }
    let deg = (uv_pts.len() - 1).min(3);
    match NurbsCurve2d::interpolate(&uv_pts, deg) {
        Ok(curve) => Ok(Some(FittedPcurve { curve, uv_pts })),
        Err(_) => Ok(None),
    }
}

fn dedup_trace_points(pts: &mut Vec<TracePoint>, closed: bool) {
    if pts.len() < 2 {
        return;
    }
    if pts.len() == 2 {
        if norm3(sub3(pts[1].p3, pts[0].p3)) <= 1e-11 {
            pts.pop();
        }
        return;
    }
    let mut out = Vec::with_capacity(pts.len());
    out.push(pts[0]);
    let last_idx = pts.len() - 1;
    for (idx, &p) in pts.iter().enumerate().skip(1) {
        let Some(&prev) = out.last() else {
            continue;
        };
        let is_final = idx == last_idx;
        if is_final && closed {
            if norm3(sub3(p.p3, prev.p3)) <= 1e-11 && out.len() > 2 {
                out.pop();
            }
            out.push(p);
        } else if norm3(sub3(p.p3, prev.p3)) > 1e-11 {
            out.push(p);
        }
    }
    *pts = out;
}

fn delta_periodic(a: f64, b: f64, periodic: bool) -> f64 {
    if !periodic {
        return b - a;
    }
    let mut d = (b - a) % TAU;
    if d > PI {
        d -= TAU;
    } else if d < -PI {
        d += TAU;
    }
    d
}

fn refine_span_midpoint(
    s1: &Surface,
    bx1: &SurfaceBox,
    s2: &Surface,
    bx2: &SurfaceBox,
    a: TracePoint,
    b: TracePoint,
) -> Option<TracePoint> {
    let uv1_m = [
        a.uv1[0] + 0.5 * delta_periodic(a.uv1[0], b.uv1[0], bx1.periodic_u),
        a.uv1[1] + 0.5 * delta_periodic(a.uv1[1], b.uv1[1], bx1.periodic_v),
    ];
    let uv2_m = [
        a.uv2[0] + 0.5 * delta_periodic(a.uv2[0], b.uv2[0], bx2.periodic_u),
        a.uv2[1] + 0.5 * delta_periodic(a.uv2[1], b.uv2[1], bx2.periodic_v),
    ];
    let p_pred = scale3(add3(a.p3, b.p3), 0.5);
    let chord = sub3(b.p3, a.p3);
    let chord_len = norm3(chord);
    let t = normalize3(chord, "span chord")
        .ok()
        .or_else(|| intersection_tangent(s1, s2, uv1_m, uv2_m))?;
    let (mid, _) = newton_4d_corrector(s1, bx1, s2, bx2, uv1_m, uv2_m, p_pred, t)?;
    if norm3(sub3(mid.p3, a.p3)) > 1e-11
        && norm3(sub3(mid.p3, b.p3)) > 1e-11
        && norm3(sub3(mid.p3, p_pred)) <= chord_len.max(1e-6)
    {
        Some(mid)
    } else {
        None
    }
}

fn surface_residual_near(surf: &Surface, _bx: &SurfaceBox, pt: [f64; 3]) -> Result<f64, BrepError> {
    check_finite3(pt, "residual point")?;
    match surf {
        Surface::Plane { origin, normal, .. } => Ok(dot3(sub3(pt, *origin), *normal).abs()),
        Surface::Sphere { center, radius, .. } => Ok((norm3(sub3(pt, *center)) - *radius).abs()),
        Surface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } => {
            let rel = sub3(pt, *origin);
            let perp = sub3(rel, scale3(*axis, dot3(rel, *axis)));
            Ok((norm3(perp) - *radius).abs())
        }
        Surface::Cone {
            apex,
            axis,
            half_angle,
            ..
        } => {
            let rel = sub3(pt, *apex);
            let z = dot3(rel, *axis);
            let perp = sub3(rel, scale3(*axis, z));
            let r_expected = z.abs() * half_angle.tan();
            Ok((norm3(perp) - r_expected).abs() * half_angle.cos())
        }
        Surface::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
            ..
        } => {
            let rel = sub3(pt, *center);
            let z = dot3(rel, *axis);
            let rho = norm3(sub3(rel, scale3(*axis, z)));
            Ok(((rho - *major_radius).hypot(z) - *minor_radius).abs())
        }
        Surface::Nurbs(ns) => {
            let (_, _, _, dist) = ns.uv_project(pt, 1e-12)?;
            Ok(dist)
        }
    }
}

fn centripetal_params<T>(pts: &[T], seg_len: impl Fn(&T, &T) -> f64) -> Vec<f64> {
    if pts.len() < 2 {
        return vec![0.0; pts.len()];
    }
    let n = pts.len() - 1;
    let mut segs = Vec::with_capacity(n);
    let mut total = 0.0;
    for w in pts.windows(2) {
        let len = seg_len(&w[0], &w[1]);
        segs.push(len);
        total += len;
    }
    let mut u_bar = vec![0.0; pts.len()];
    u_bar[n] = 1.0;
    if total > 0.0 {
        let mut acc = 0.0;
        for k in 1..n {
            acc += segs[k - 1];
            u_bar[k] = acc / total;
        }
    }
    u_bar
}

fn centripetal_params_3d(pts: &[TracePoint]) -> Vec<f64> {
    centripetal_params(pts, |a, b| norm3(sub3(b.p3, a.p3)).sqrt())
}

fn centripetal_params_2d(pts: &[[f64; 2]]) -> Vec<f64> {
    centripetal_params(pts, |a, b| (b[0] - a[0]).hypot(b[1] - a[1]).sqrt())
}

fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let val = r_vals[col].abs();
            if val > max_v {
                max_v = val;
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..N {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..N {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut sum = b[i];
        for j in (i + 1)..N {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_6, PI, TAU};

    use cadr_nurbs::NurbsSurface;

    use super::{
        SsiBranch, intersect_cylinder_cylinder, intersect_plane_cone, intersect_sphere_cylinder,
        intersect_sphere_sphere, intersect_surfaces,
    };
    use crate::error::BrepError;
    use crate::surface::{Curve, Surface, cross3, dot3, norm_sq3, norm3, scale3, sub3};

    fn implicit_residual(surf: &Surface, p: [f64; 3]) -> Result<f64, BrepError> {
        match surf {
            Surface::Plane { origin, normal, .. } => Ok(dot3(sub3(p, *origin), *normal)),
            Surface::Sphere { center, radius, .. } => {
                Ok(norm_sq3(sub3(p, *center)) - radius * radius)
            }
            Surface::Cylinder {
                origin,
                axis,
                radius,
                ..
            } => {
                let rel = sub3(p, *origin);
                let perp = sub3(rel, scale3(*axis, dot3(rel, *axis)));
                Ok(norm_sq3(perp) - radius * radius)
            }
            Surface::Cone {
                apex,
                axis,
                half_angle,
                ..
            } => {
                let rel = sub3(p, *apex);
                let z = dot3(rel, *axis);
                let perp = sub3(rel, scale3(*axis, z));
                let t = half_angle.tan();
                Ok(norm_sq3(perp) - z * z * t * t)
            }
            Surface::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
                ..
            } => {
                let rel = sub3(p, *center);
                let z = dot3(rel, *axis);
                let rho = norm3(sub3(rel, scale3(*axis, z)));
                Ok((rho - *major_radius).powi(2) + z * z - minor_radius * minor_radius)
            }
            Surface::Nurbs(ns) => {
                let (_, _, _, dist) = ns.uv_project(p, 1e-12)?;
                Ok(dist)
            }
        }
    }

    fn verify_branch_residuals(
        s1: &Surface,
        s2: &Surface,
        branch: &SsiBranch,
        tol: f64,
    ) -> Result<(), BrepError> {
        match branch {
            SsiBranch::Point(pt) => {
                assert!(implicit_residual(s1, *pt)?.abs() < tol);
                assert!(implicit_residual(s2, *pt)?.abs() < tol);
            }
            SsiBranch::Curve3d {
                curve,
                t_range,
                pcurve1,
                pcurve2,
            } => {
                let (t0, t1) = t_range.unwrap_or(match curve {
                    Curve::Line { .. } => (-2.0, 2.0),
                    Curve::Circle { .. } | Curve::Ellipse { .. } => (0.0, TAU),
                    Curve::Nurbs(nc) => nc.domain(),
                });
                for k in 0..=24 {
                    let t = t0 + (t1 - t0) * ((k as f64) / 24.0);
                    let p = curve.try_eval(t)?;
                    let r1 = implicit_residual(s1, p)?.abs();
                    let r2 = implicit_residual(s2, p)?.abs();
                    assert!(
                        r1 < tol && r2 < tol,
                        "curve residual exceeded tol={tol} at t={t}: r1={r1}, r2={r2}"
                    );
                }
                if let Some(pc1) = pcurve1 {
                    for k in 0..=16 {
                        let t = t0 + (t1 - t0) * ((k as f64) / 16.0);
                        let uv = pc1.eval(t)?;
                        let p = s1.try_eval(uv[0], uv[1])?;
                        assert!(implicit_residual(s2, p)?.abs() < tol);
                    }
                }
                if let Some(pc2) = pcurve2 {
                    for k in 0..=16 {
                        let t = t0 + (t1 - t0) * ((k as f64) / 16.0);
                        let uv = pc2.eval(t)?;
                        let p = s2.try_eval(uv[0], uv[1])?;
                        assert!(implicit_residual(s1, p)?.abs() < tol);
                    }
                }
            }
            SsiBranch::Coincident => {}
        }
        Ok(())
    }

    #[test]
    fn analytic_plane_cone_sections_and_symmetric_dispatch() -> Result<(), BrepError> {
        let cone = Surface::cone([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, FRAC_PI_6)?;

        // 1. Circle
        let pl_circle = Surface::plane([0.0, 0.0, 3.0], [0.0, 0.0, 1.0])?;
        let br_cir = intersect_plane_cone(&pl_circle, &cone)?;
        assert_eq!(br_cir.len(), 1);
        assert!(matches!(br_cir[0].as_curve(), Some(Curve::Circle { .. })));
        verify_branch_residuals(&pl_circle, &cone, &br_cir[0], 1e-11)?;

        // Symmetric Cone-Plane dispatch.
        let br_cir_swapped = intersect_surfaces(&cone, &pl_circle)?;
        assert_eq!(br_cir_swapped.len(), 1);
        verify_branch_residuals(&cone, &pl_circle, &br_cir_swapped[0], 1e-11)?;

        // 2. Ellipse
        let pl_ell = Surface::plane([0.0, 0.0, 4.0], [0.3, 0.0, 1.0])?;
        let br_ell = intersect_plane_cone(&pl_ell, &cone)?;
        assert_eq!(br_ell.len(), 1);
        assert!(matches!(br_ell[0].as_curve(), Some(Curve::Ellipse { .. })));
        verify_branch_residuals(&pl_ell, &cone, &br_ell[0], 1e-11)?;

        // 3. Parabola (plane parallel to cone ruling: |dot(n, axis)| == sin(half_angle))
        let (sa, ca) = FRAC_PI_6.sin_cos();
        let pl_par = Surface::plane([0.0, 0.0, 2.0], [ca, 0.0, sa])?;
        let br_par = intersect_plane_cone(&pl_par, &cone)?;
        assert_eq!(br_par.len(), 1);
        assert!(matches!(br_par[0].as_curve(), Some(Curve::Nurbs(_))));
        verify_branch_residuals(&pl_par, &cone, &br_par[0], 1e-11)?;

        // 4. Hyperbola (plane parallel to cone axis)
        let pl_hyp = Surface::plane([1.2, 0.0, 0.0], [1.0, 0.0, 0.0])?;
        let br_hyp = intersect_plane_cone(&pl_hyp, &cone)?;
        assert_eq!(br_hyp.len(), 2);
        for b in &br_hyp {
            assert!(matches!(b.as_curve(), Some(Curve::Nurbs(_))));
            verify_branch_residuals(&pl_hyp, &cone, b, 1e-11)?;
        }

        // 5. Apex point, tangent line, two lines through apex.
        let pl_apex = Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        let br_apex = intersect_plane_cone(&pl_apex, &cone)?;
        assert_eq!(br_apex, vec![SsiBranch::Point([0.0, 0.0, 0.0])]);

        let pl_tan = Surface::plane([0.0, 0.0, 0.0], [ca, 0.0, -sa])?;
        let br_tan = intersect_plane_cone(&pl_tan, &cone)?;
        assert_eq!(br_tan.len(), 1);
        assert!(matches!(br_tan[0].as_curve(), Some(Curve::Line { .. })));
        verify_branch_residuals(&pl_tan, &cone, &br_tan[0], 1e-11)?;

        let pl_two = Surface::plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
        let br_two = intersect_plane_cone(&pl_two, &cone)?;
        assert_eq!(br_two.len(), 2);
        for b in &br_two {
            assert!(matches!(b.as_curve(), Some(Curve::Line { .. })));
            verify_branch_residuals(&pl_two, &cone, b, 1e-11)?;
        }
        Ok(())
    }

    #[test]
    fn analytic_sphere_sphere_sphere_cylinder_and_cylinder_cylinder() -> Result<(), BrepError> {
        // Sphere-Sphere radical-plane circle & tangent point.
        let s1 = Surface::sphere([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 5.0)?;
        let s2 = Surface::sphere([6.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 5.0)?;
        let ss = intersect_sphere_sphere(&s1, &s2)?;
        assert_eq!(ss.len(), 1);
        assert!(
            matches!(ss[0].as_curve(), Some(Curve::Circle { radius, .. }) if (*radius - 4.0).abs() < 1e-12)
        );
        verify_branch_residuals(&s1, &s2, &ss[0], 1e-11)?;

        let s_tan = Surface::sphere([8.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 3.0)?;
        let ss_tan = intersect_sphere_sphere(&s1, &s_tan)?;
        assert_eq!(ss_tan, vec![SsiBranch::Point([5.0, 0.0, 0.0])]);

        // Coaxial Sphere-Cylinder -> two circles.
        let cyl_coax = Surface::cylinder([0.0, 0.0, -3.0], [0.0, 0.0, 1.0], None, 3.0)?;
        let sc = intersect_sphere_cylinder(&s1, &cyl_coax)?;
        assert_eq!(sc.len(), 2);
        for b in &sc {
            assert!(matches!(b.as_curve(), Some(Curve::Circle { .. })));
            verify_branch_residuals(&s1, &cyl_coax, b, 1e-11)?;
        }

        // Parallel Cylinder-Cylinder -> two parallel lines & tangent line.
        let cyl_a = Surface::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 2.5)?;
        let cyl_b = Surface::cylinder([3.0, 0.0, 1.0], [0.0, 0.0, 1.0], None, 2.5)?;
        let cc_par = intersect_cylinder_cylinder(&cyl_a, &cyl_b)?;
        assert_eq!(cc_par.len(), 2);
        for b in &cc_par {
            assert!(matches!(b.as_curve(), Some(Curve::Line { .. })));
            verify_branch_residuals(&cyl_a, &cyl_b, b, 1e-11)?;
        }

        let cyl_tan = Surface::cylinder([5.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 2.5)?;
        let cc_tan = intersect_cylinder_cylinder(&cyl_a, &cyl_tan)?;
        assert_eq!(cc_tan.len(), 1);
        verify_branch_residuals(&cyl_a, &cyl_tan, &cc_tan[0], 1e-11)?;

        // Intersecting-axis equal-radius Cylinder-Cylinder -> two ellipses.
        let cyl_x = Surface::cylinder([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], None, 2.0)?;
        let cyl_z = Surface::cylinder([1.0, 2.0, 3.0], [0.0, 0.5, 1.0], None, 2.0)?;
        let cc_ell = intersect_cylinder_cylinder(&cyl_x, &cyl_z)?;
        assert_eq!(cc_ell.len(), 2);
        for b in &cc_ell {
            assert!(matches!(b.as_curve(), Some(Curve::Ellipse { .. })));
            verify_branch_residuals(&cyl_x, &cyl_z, b, 1e-11)?;
        }
        Ok(())
    }

    #[test]
    fn marching_ssi_oblique_cylinder_sphere_nurbs_plane_and_nurbs_nurbs() -> Result<(), BrepError> {
        // 1. Oblique Cylinder-Sphere (non-coaxial) -> two closed NURBS intersection loops.
        let sph = Surface::sphere([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 3.0)?;
        let cyl_obl = Surface::cylinder([0.4, 0.0, 0.0], [0.3, 0.2, 1.0], None, 1.0)?;
        let sc_branches = intersect_surfaces(&sph, &cyl_obl)?;
        assert_eq!(sc_branches.len(), 2);
        for b in &sc_branches {
            assert!(matches!(b.as_curve(), Some(Curve::Nurbs(_))));
            verify_branch_residuals(&sph, &cyl_obl, b, 1e-8)?;
        }

        // 2. Curved bicubic NURBS patch intersected by a plane.
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut pts1 = Vec::with_capacity(16);
        for i in 0..4 {
            let x = (i as f64) / 3.0;
            for j in 0..4 {
                let y = (j as f64) / 3.0;
                let z = 0.5 * (x * PI).sin() * (y * PI).sin() + 0.4 * x;
                pts1.push([4.0 * x - 2.0, 4.0 * y - 2.0, z]);
            }
        }
        let nurbs1 = Surface::nurbs(NurbsSurface::from_cartesian_weights(
            3,
            3,
            knots.clone(),
            knots.clone(),
            4,
            4,
            &pts1,
            &[1.0; 16],
        )?);
        let cut_plane = Surface::plane([0.0, 0.0, 0.25], [0.1, -0.1, 1.0])?;
        let np_branches = intersect_surfaces(&nurbs1, &cut_plane)?;
        assert!(!np_branches.is_empty());
        for b in &np_branches {
            assert!(matches!(b.as_curve(), Some(Curve::Nurbs(_))));
            verify_branch_residuals(&nurbs1, &cut_plane, b, 1e-8)?;
        }

        // 3. Curved NURBS - NURBS transverse intersection.
        let mut pts2 = Vec::with_capacity(16);
        for i in 0..4 {
            let x = (i as f64) / 3.0;
            for j in 0..4 {
                let y = (j as f64) / 3.0;
                let z = 0.4 - 0.35 * (y - 0.5) * (y - 0.5) - 0.5 * (x - 0.5);
                pts2.push([4.0 * x - 2.0, 4.0 * y - 2.0, z]);
            }
        }
        let nurbs2 = Surface::nurbs(NurbsSurface::from_cartesian_weights(
            3,
            3,
            knots.clone(),
            knots,
            4,
            4,
            &pts2,
            &[1.0; 16],
        )?);
        let nn_branches = intersect_surfaces(&nurbs1, &nurbs2)?;
        assert!(!nn_branches.is_empty());
        for b in &nn_branches {
            assert!(matches!(b.as_curve(), Some(Curve::Nurbs(_))));
            verify_branch_residuals(&nurbs1, &nurbs2, b, 1e-8)?;
        }

        // Quick sanity check on normal/tangent cross helper usage.
        let d1 = nurbs1.derivatives(0.5, 0.5)?;
        let n_test = cross3(d1.du, d1.dv);
        assert!(norm3(n_test) > 0.0);
        Ok(())
    }
}
