//! Geometric constraint variants, exact analytic residuals, and sparse analytic Jacobians.

use crate::entity::{Circle2Id, EntityId, Line2Id, Plane3Id, Point2Id, Point3Id, PointRef2};
use crate::error::ConstraintError;

/// Planar 2D orientation guard preventing a triangle or polygon loop from flipping
/// chirality or collapsing below a minimum signed area during Levenberg-Marquardt steps.
#[derive(Debug, Clone, PartialEq)]
pub enum ChiralityGuard2 {
    /// Guards signed double-area `(b - a) x (c - a)` against sign flip or collapse below
    /// `min_double_area`.
    Triangle {
        /// First triangle vertex.
        a: PointRef2,
        /// Second triangle vertex.
        b: PointRef2,
        /// Third triangle vertex.
        c: PointRef2,
        /// Minimum allowed magnitude of `2 * signed_area` (`>= 0.0`).
        min_double_area: f64,
    },
    /// Guards Shoelace signed area of a closed 2D polygon loop against sign flip or collapse
    /// below `min_area`.
    PolygonLoop {
        /// Ordered closed loop vertices (at least 3).
        vertices: Vec<PointRef2>,
        /// Minimum allowed magnitude of polygon signed area (`>= 0.0`).
        min_area: f64,
    },
}

/// Geometric constraint applied to 2D or 3D entities in a constraint system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constraint {
    /// Fixes every scalar variable of an entity at its initial value (`v - v0 = 0`).
    Fixed(EntityId),
    /// Forces two 2D point references to coincide (`p1 - p2 = 0`, 2 equations).
    Coincident(PointRef2, PointRef2),
    /// Constrains Euclidean distance between two 2D point references (`||p1 - p2||^2 - d^2 = 0`).
    Distance(PointRef2, PointRef2, f64),
    /// Constrains the signed angle from `l1` to `l2` (`sin(theta)*(d1.d2) - cos(theta)*(d1 x d2) = 0`).
    Angle(Line2Id, Line2Id, f64),
    /// Constrains two 2D lines to be parallel (`dx1*dy2 - dy1*dx2 = 0`).
    Parallel(Line2Id, Line2Id),
    /// Constrains two 2D lines to be perpendicular (`dx1*dx2 + dy1*dy2 = 0`).
    Perpendicular(Line2Id, Line2Id),
    /// Constrains a 2D line to be horizontal (`y2 - y1 = 0`).
    Horizontal(Line2Id),
    /// Constrains a 2D line to be vertical (`x2 - x1 = 0`).
    Vertical(Line2Id),
    /// Constrains a 2D point reference to lie on the infinite line through `l` (`(p - p1) x (p2 - p1) = 0`).
    PointOnLine(PointRef2, Line2Id),
    /// Constrains a 2D point reference to lie on a 2D circle (`||p - c||^2 - r^2 = 0`).
    PointOnCircle(PointRef2, Circle2Id),
    /// Constrains a 2D line to be tangent to a 2D circle (`((c - p1) x d)^2 - r^2 * ||d||^2 = 0`).
    TangentLineCircle(Line2Id, Circle2Id),
    /// Constrains two 2D lines to have equal squared length (`||d1||^2 - ||d2||^2 = 0`).
    EqualLength(Line2Id, Line2Id),
    /// Constrains a 3D point to lie on a 3D plane (`n . p - d = 0`).
    PointOnPlane(Point3Id, Plane3Id),
    /// Constrains four 3D points to be coplanar (`(p2 - p1) . ((p3 - p1) x (p4 - p1)) = 0`).
    Coplanar(Point3Id, Point3Id, Point3Id, Point3Id),
    /// Constrains Euclidean distance between two 3D points (`||p1 - p2||^2 - d^2 = 0`).
    Distance3D(Point3Id, Point3Id, f64),
    /// Constrains two 3D planes to have parallel normals (two independent equations from `n1 x n2 = 0`).
    ParallelPlanes(Plane3Id, Plane3Id),
    /// Constrains two 3D planes to have perpendicular normals (`n1 . n2 = 0`).
    PerpendicularPlanes(Plane3Id, Plane3Id),
}

/// Reference to a scalar coordinate that is either a free solver variable or a fixed constant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ScalarRef {
    Var(usize),
    Const(f64),
}

impl ScalarRef {
    #[inline]
    pub(crate) fn eval(self, vars: &[f64]) -> f64 {
        match self {
            Self::Var(idx) => vars[idx],
            Self::Const(val) => val,
        }
    }

    #[inline]
    pub(crate) const fn is_var(self) -> bool {
        matches!(self, Self::Var(_))
    }

    #[inline]
    pub(crate) fn is_const_zero(self) -> bool {
        matches!(self, Self::Const(val) if val == 0.0)
    }
}

pub(crate) type LineRefs2 = ([ScalarRef; 2], [ScalarRef; 2]);

#[derive(Debug, Clone)]
pub(crate) enum EquationKind {
    FixedScalar {
        var: usize,
        target: f64,
    },
    LinearDiff {
        a: ScalarRef,
        b: ScalarRef,
    },
    DistanceSq2 {
        p1: [ScalarRef; 2],
        p2: [ScalarRef; 2],
        dist_sq: f64,
    },
    Angle2 {
        l1: LineRefs2,
        l2: LineRefs2,
        sin_theta: f64,
        cos_theta: f64,
    },
    Parallel2 {
        l1: LineRefs2,
        l2: LineRefs2,
    },
    Perpendicular2 {
        l1: LineRefs2,
        l2: LineRefs2,
    },
    PointOnLine2 {
        p: [ScalarRef; 2],
        l: LineRefs2,
    },
    PointOnCircle2 {
        p: [ScalarRef; 2],
        c: [ScalarRef; 2],
        r: ScalarRef,
    },
    TangentLineCircle2 {
        l: LineRefs2,
        c: [ScalarRef; 2],
        r: ScalarRef,
    },
    EqualLength2 {
        l1: LineRefs2,
        l2: LineRefs2,
    },
    UnitNormal3 {
        n: [ScalarRef; 3],
    },
    PointOnPlane3 {
        p: [ScalarRef; 3],
        n: [ScalarRef; 3],
        d: ScalarRef,
    },
    Coplanar3 {
        p1: [ScalarRef; 3],
        p2: [ScalarRef; 3],
        p3: [ScalarRef; 3],
        p4: [ScalarRef; 3],
    },
    DistanceSq3 {
        p1: [ScalarRef; 3],
        p2: [ScalarRef; 3],
        dist_sq: f64,
    },
    ParallelPlanesComp {
        n1: [ScalarRef; 3],
        n2: [ScalarRef; 3],
        slot: u8,
        drop_axis: usize,
    },
    PerpendicularPlanes3 {
        n1: [ScalarRef; 3],
        n2: [ScalarRef; 3],
    },
}

/// Compiled scalar equation with precomputed structural variable dependencies.
#[derive(Debug, Clone)]
pub(crate) struct CompiledEquation {
    pub(crate) kind: EquationKind,
    pub(crate) structural_vars: Vec<usize>,
}

impl CompiledEquation {
    pub(crate) fn new(kind: EquationKind, vars: &[f64]) -> Self {
        let structural_vars = compute_structural_vars(&kind, vars);
        Self {
            kind,
            structural_vars,
        }
    }

    pub(crate) fn refresh_axes(&mut self, vars: &[f64], active_vars: Option<&[bool]>) {
        if let EquationKind::ParallelPlanesComp {
            n1, n2, drop_axis, ..
        } = &mut self.kind
        {
            *drop_axis = choose_parallel_planes_drop_axis(*n1, *n2, vars, active_vars);
        }
    }

    pub(crate) fn is_unit_normal(&self) -> Option<[ScalarRef; 3]> {
        if let EquationKind::UnitNormal3 { n } = self.kind {
            Some(n)
        } else {
            None
        }
    }

    /// Evaluates residual and writes the sorted sparse analytic Jacobian row into `row`.
    pub(crate) fn eval_into(&self, vars: &[f64], row: &mut Vec<(usize, f64)>) -> f64 {
        row.clear();
        self.eval_impl(vars, Some(row))
    }

    /// Evaluates residual only at `vars`.
    pub(crate) fn eval_residual(&self, vars: &[f64]) -> f64 {
        self.eval_impl(vars, None)
    }

    fn eval_impl(&self, vars: &[f64], mut row: Option<&mut Vec<(usize, f64)>>) -> f64 {
        let res = match &self.kind {
            EquationKind::FixedScalar { var, target } => {
                if let Some(buf) = row.as_deref_mut() {
                    buf.push((*var, 1.0));
                }
                vars[*var] - *target
            }
            EquationKind::LinearDiff { a, b } => {
                add_term(&mut row, *a, 1.0);
                add_term(&mut row, *b, -1.0);
                a.eval(vars) - b.eval(vars)
            }
            EquationKind::DistanceSq2 { p1, p2, dist_sq } => {
                let dx = p1[0].eval(vars) - p2[0].eval(vars);
                let dy = p1[1].eval(vars) - p2[1].eval(vars);
                add_term(&mut row, p1[0], 2.0 * dx);
                add_term(&mut row, p1[1], 2.0 * dy);
                add_term(&mut row, p2[0], -2.0 * dx);
                add_term(&mut row, p2[1], -2.0 * dy);
                dx * dx + dy * dy - *dist_sq
            }
            EquationKind::Angle2 {
                l1,
                l2,
                sin_theta,
                cos_theta,
            } => {
                let dx1 = l1.1[0].eval(vars) - l1.0[0].eval(vars);
                let dy1 = l1.1[1].eval(vars) - l1.0[1].eval(vars);
                let dx2 = l2.1[0].eval(vars) - l2.0[0].eval(vars);
                let dy2 = l2.1[1].eval(vars) - l2.0[1].eval(vars);
                let dot = dx1 * dx2 + dy1 * dy2;
                let cross = dx1 * dy2 - dy1 * dx2;
                let s = *sin_theta;
                let c = *cos_theta;
                add_line_dir_derivs(&mut row, *l1, s * dx2 - c * dy2, s * dy2 + c * dx2);
                add_line_dir_derivs(&mut row, *l2, s * dx1 + c * dy1, s * dy1 - c * dx1);
                s * dot - c * cross
            }
            EquationKind::Parallel2 { l1, l2 } => {
                let dx1 = l1.1[0].eval(vars) - l1.0[0].eval(vars);
                let dy1 = l1.1[1].eval(vars) - l1.0[1].eval(vars);
                let dx2 = l2.1[0].eval(vars) - l2.0[0].eval(vars);
                let dy2 = l2.1[1].eval(vars) - l2.0[1].eval(vars);
                add_line_dir_derivs(&mut row, *l1, dy2, -dx2);
                add_line_dir_derivs(&mut row, *l2, -dy1, dx1);
                dx1 * dy2 - dy1 * dx2
            }
            EquationKind::Perpendicular2 { l1, l2 } => {
                let dx1 = l1.1[0].eval(vars) - l1.0[0].eval(vars);
                let dy1 = l1.1[1].eval(vars) - l1.0[1].eval(vars);
                let dx2 = l2.1[0].eval(vars) - l2.0[0].eval(vars);
                let dy2 = l2.1[1].eval(vars) - l2.0[1].eval(vars);
                add_line_dir_derivs(&mut row, *l1, dx2, dy2);
                add_line_dir_derivs(&mut row, *l2, dx1, dy1);
                dx1 * dx2 + dy1 * dy2
            }
            EquationKind::PointOnLine2 { p, l } => {
                let px = p[0].eval(vars);
                let py = p[1].eval(vars);
                let x1 = l.0[0].eval(vars);
                let y1 = l.0[1].eval(vars);
                let x2 = l.1[0].eval(vars);
                let y2 = l.1[1].eval(vars);
                let dx = x2 - x1;
                let dy = y2 - y1;
                let ux = px - x1;
                let uy = py - y1;
                add_term(&mut row, p[0], dy);
                add_term(&mut row, p[1], -dx);
                add_term(&mut row, l.0[0], py - y2);
                add_term(&mut row, l.0[1], x2 - px);
                add_term(&mut row, l.1[0], y1 - py);
                add_term(&mut row, l.1[1], ux);
                ux * dy - uy * dx
            }
            EquationKind::PointOnCircle2 { p, c, r } => {
                let dx = p[0].eval(vars) - c[0].eval(vars);
                let dy = p[1].eval(vars) - c[1].eval(vars);
                let rad = r.eval(vars);
                add_term(&mut row, p[0], 2.0 * dx);
                add_term(&mut row, p[1], 2.0 * dy);
                add_term(&mut row, c[0], -2.0 * dx);
                add_term(&mut row, c[1], -2.0 * dy);
                add_term(&mut row, *r, -2.0 * rad);
                dx * dx + dy * dy - rad * rad
            }
            EquationKind::TangentLineCircle2 { l, c, r } => {
                let cx = c[0].eval(vars);
                let cy = c[1].eval(vars);
                let rad = r.eval(vars);
                let x1 = l.0[0].eval(vars);
                let y1 = l.0[1].eval(vars);
                let x2 = l.1[0].eval(vars);
                let y2 = l.1[1].eval(vars);
                let dx = x2 - x1;
                let dy = y2 - y1;
                let ux = cx - x1;
                let uy = cy - y1;
                let cross = ux * dy - uy * dx;
                let len_sq = dx * dx + dy * dy;
                let r2 = rad * rad;
                let two_c = 2.0 * cross;
                let two_r2 = 2.0 * r2;
                add_term(&mut row, c[0], two_c * dy);
                add_term(&mut row, c[1], -two_c * dx);
                add_term(&mut row, *r, -2.0 * rad * len_sq);
                add_term(&mut row, l.0[0], two_c * (cy - y2) + two_r2 * dx);
                add_term(&mut row, l.0[1], two_c * (x2 - cx) + two_r2 * dy);
                add_term(&mut row, l.1[0], two_c * (y1 - cy) - two_r2 * dx);
                add_term(&mut row, l.1[1], two_c * (cx - x1) - two_r2 * dy);
                cross * cross - r2 * len_sq
            }
            EquationKind::EqualLength2 { l1, l2 } => {
                let dx1 = l1.1[0].eval(vars) - l1.0[0].eval(vars);
                let dy1 = l1.1[1].eval(vars) - l1.0[1].eval(vars);
                let dx2 = l2.1[0].eval(vars) - l2.0[0].eval(vars);
                let dy2 = l2.1[1].eval(vars) - l2.0[1].eval(vars);
                add_line_dir_derivs(&mut row, *l1, 2.0 * dx1, 2.0 * dy1);
                add_line_dir_derivs(&mut row, *l2, -2.0 * dx2, -2.0 * dy2);
                (dx1 * dx1 + dy1 * dy1) - (dx2 * dx2 + dy2 * dy2)
            }
            EquationKind::UnitNormal3 { n } => {
                let nx = n[0].eval(vars);
                let ny = n[1].eval(vars);
                let nz = n[2].eval(vars);
                add_term(&mut row, n[0], 2.0 * nx);
                add_term(&mut row, n[1], 2.0 * ny);
                add_term(&mut row, n[2], 2.0 * nz);
                nx * nx + ny * ny + nz * nz - 1.0
            }
            EquationKind::PointOnPlane3 { p, n, d } => {
                let pv = eval3(*p, vars);
                let nv = eval3(*n, vars);
                add_term3(&mut row, *p, nv);
                add_term3(&mut row, *n, pv);
                add_term(&mut row, *d, -1.0);
                nv[0] * pv[0] + nv[1] * pv[1] + nv[2] * pv[2] - d.eval(vars)
            }
            EquationKind::Coplanar3 { p1, p2, p3, p4 } => {
                let v1 = eval3(*p1, vars);
                let v2 = eval3(*p2, vars);
                let v3 = eval3(*p3, vars);
                let v4 = eval3(*p4, vars);
                let a = sub3(v2, v1);
                let b = sub3(v3, v1);
                let c = sub3(v4, v1);
                let bxc = cross3(b, c);
                let cxa = cross3(c, a);
                let axb = cross3(a, b);
                let dp1 = [
                    -(bxc[0] + cxa[0] + axb[0]),
                    -(bxc[1] + cxa[1] + axb[1]),
                    -(bxc[2] + cxa[2] + axb[2]),
                ];
                add_term3(&mut row, *p1, dp1);
                add_term3(&mut row, *p2, bxc);
                add_term3(&mut row, *p3, cxa);
                add_term3(&mut row, *p4, axb);
                a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2]
            }
            EquationKind::DistanceSq3 { p1, p2, dist_sq } => {
                let v1 = eval3(*p1, vars);
                let v2 = eval3(*p2, vars);
                let d = sub3(v1, v2);
                add_term3(&mut row, *p1, [2.0 * d[0], 2.0 * d[1], 2.0 * d[2]]);
                add_term3(&mut row, *p2, [-2.0 * d[0], -2.0 * d[1], -2.0 * d[2]]);
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - *dist_sq
            }
            EquationKind::ParallelPlanesComp {
                n1,
                n2,
                slot,
                drop_axis,
            } => {
                let comp = kept_cross_component(*drop_axis, *slot);
                eval_cross_component(*n1, *n2, comp, vars, &mut row)
            }
            EquationKind::PerpendicularPlanes3 { n1, n2 } => {
                let v1 = eval3(*n1, vars);
                let v2 = eval3(*n2, vars);
                add_term3(&mut row, *n1, v2);
                add_term3(&mut row, *n2, v1);
                v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
            }
        };
        if let Some(buf) = row {
            buf.sort_unstable_by_key(|&(col, _)| col);
        }
        res
    }
}

/// Validates constraint entity indices and numeric parameters using caller-provided lookup closures.
pub(crate) fn validate_constraint_ids_and_params(
    constraint: &Constraint,
    has_point2: impl Fn(Point2Id) -> bool,
    has_line2: impl Fn(Line2Id) -> bool,
    has_circle2: impl Fn(Circle2Id) -> bool,
    has_point3: impl Fn(Point3Id) -> bool,
    has_plane3: impl Fn(Plane3Id) -> bool,
) -> Result<(), ConstraintError> {
    let check_pt_ref2 =
        |r: PointRef2| check_point_ref2_exists(r, &has_point2, &has_line2, &has_circle2);

    match *constraint {
        Constraint::Fixed(id) => match id {
            EntityId::Point2(p) => check_exists(has_point2(p), "Point2Id", p.index()),
            EntityId::Line2(l) => check_exists(has_line2(l), "Line2Id", l.index()),
            EntityId::Circle2(c) => check_exists(has_circle2(c), "Circle2Id", c.index()),
            EntityId::Point3(p) => check_exists(has_point3(p), "Point3Id", p.index()),
            EntityId::Plane3(pl) => check_exists(has_plane3(pl), "Plane3Id", pl.index()),
        },
        Constraint::Coincident(p1, p2) => {
            check_pt_ref2(p1)?;
            check_pt_ref2(p2)
        }
        Constraint::Distance(p1, p2, d) => {
            check_pt_ref2(p1)?;
            check_pt_ref2(p2)?;
            if !d.is_finite() || d < 0.0 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "distance must be finite and non-negative, got {d}"
                )));
            }
            Ok(())
        }
        Constraint::Angle(l1, l2, theta) => {
            check_exists(has_line2(l1), "Line2Id", l1.index())?;
            check_exists(has_line2(l2), "Line2Id", l2.index())?;
            if !theta.is_finite() {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "angle must be finite, got {theta}"
                )));
            }
            Ok(())
        }
        Constraint::Parallel(l1, l2)
        | Constraint::Perpendicular(l1, l2)
        | Constraint::EqualLength(l1, l2) => {
            check_exists(has_line2(l1), "Line2Id", l1.index())?;
            check_exists(has_line2(l2), "Line2Id", l2.index())
        }
        Constraint::Horizontal(l) | Constraint::Vertical(l) => {
            check_exists(has_line2(l), "Line2Id", l.index())
        }
        Constraint::PointOnLine(p, l) => {
            check_pt_ref2(p)?;
            check_exists(has_line2(l), "Line2Id", l.index())
        }
        Constraint::PointOnCircle(p, c) => {
            check_pt_ref2(p)?;
            check_exists(has_circle2(c), "Circle2Id", c.index())
        }
        Constraint::TangentLineCircle(l, c) => {
            check_exists(has_line2(l), "Line2Id", l.index())?;
            check_exists(has_circle2(c), "Circle2Id", c.index())
        }
        Constraint::PointOnPlane(p, pl) => {
            check_exists(has_point3(p), "Point3Id", p.index())?;
            check_exists(has_plane3(pl), "Plane3Id", pl.index())
        }
        Constraint::Coplanar(p1, p2, p3, p4) => {
            check_exists(has_point3(p1), "Point3Id", p1.index())?;
            check_exists(has_point3(p2), "Point3Id", p2.index())?;
            check_exists(has_point3(p3), "Point3Id", p3.index())?;
            check_exists(has_point3(p4), "Point3Id", p4.index())
        }
        Constraint::Distance3D(p1, p2, d) => {
            check_exists(has_point3(p1), "Point3Id", p1.index())?;
            check_exists(has_point3(p2), "Point3Id", p2.index())?;
            if !d.is_finite() || d < 0.0 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "3D distance must be finite and non-negative, got {d}"
                )));
            }
            Ok(())
        }
        Constraint::ParallelPlanes(pl1, pl2) | Constraint::PerpendicularPlanes(pl1, pl2) => {
            check_exists(has_plane3(pl1), "Plane3Id", pl1.index())?;
            check_exists(has_plane3(pl2), "Plane3Id", pl2.index())
        }
    }
}

#[inline]
fn check_exists(exists: bool, kind: &str, index: usize) -> Result<(), ConstraintError> {
    if exists {
        Ok(())
    } else {
        Err(ConstraintError::InvalidConstraint(format!(
            "unknown {kind}({index})"
        )))
    }
}

#[inline]
fn check_point_ref2_exists(
    r: PointRef2,
    has_point2: &impl Fn(Point2Id) -> bool,
    has_line2: &impl Fn(Line2Id) -> bool,
    has_circle2: &impl Fn(Circle2Id) -> bool,
) -> Result<(), ConstraintError> {
    match r {
        PointRef2::Point(id) => check_exists(has_point2(id), "Point2Id", id.index()),
        PointRef2::LineStart(id) | PointRef2::LineEnd(id) => {
            check_exists(has_line2(id), "Line2Id", id.index())
        }
        PointRef2::CircleCenter(id) => check_exists(has_circle2(id), "Circle2Id", id.index()),
    }
}

/// Validates chirality guard entity references, vertex counts, and minimum area thresholds.
pub(crate) fn validate_chirality_guard2_ids_and_params(
    guard: &ChiralityGuard2,
    has_point2: impl Fn(Point2Id) -> bool,
    has_line2: impl Fn(Line2Id) -> bool,
    has_circle2: impl Fn(Circle2Id) -> bool,
) -> Result<(), ConstraintError> {
    let check_pt_ref2 =
        |r: PointRef2| check_point_ref2_exists(r, &has_point2, &has_line2, &has_circle2);

    match guard {
        ChiralityGuard2::Triangle {
            a,
            b,
            c,
            min_double_area,
        } => {
            check_pt_ref2(*a)?;
            check_pt_ref2(*b)?;
            check_pt_ref2(*c)?;
            if !min_double_area.is_finite() || *min_double_area < 0.0 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "chirality guard min_double_area must be finite and non-negative, got {min_double_area}"
                )));
            }
            Ok(())
        }
        ChiralityGuard2::PolygonLoop { vertices, min_area } => {
            if vertices.len() < 3 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "PolygonLoop chirality guard requires at least 3 vertices, got {}",
                    vertices.len()
                )));
            }
            if !min_area.is_finite() || *min_area < 0.0 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "chirality guard min_area must be finite and non-negative, got {min_area}"
                )));
            }
            for &v in vertices {
                check_pt_ref2(v)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn choose_parallel_planes_drop_axis(
    n1: [ScalarRef; 3],
    n2: [ScalarRef; 3],
    vars: &[f64],
    active_vars: Option<&[bool]>,
) -> usize {
    let n1_active = any_active3(n1, active_vars);
    let n2_active = any_active3(n2, active_vars);
    let ref_vec = if n1_active && !n2_active {
        eval3(n2, vars)
    } else if n2_active && !n1_active {
        eval3(n1, vars)
    } else {
        let v1 = eval3(n1, vars);
        let len1_sq = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2];
        if len1_sq > 1e-24 { v1 } else { eval3(n2, vars) }
    };
    argmax_abs3(ref_vec)
}

#[inline]
fn kept_cross_component(drop_axis: usize, slot: u8) -> usize {
    match (drop_axis, slot) {
        (0, 0) => 1,
        (0, _) => 2,
        (1, 0) => 0,
        (1, _) => 2,
        (_, 0) => 0,
        _ => 1,
    }
}

fn eval_cross_component(
    n1: [ScalarRef; 3],
    n2: [ScalarRef; 3],
    comp: usize,
    vars: &[f64],
    row: &mut Option<&mut Vec<(usize, f64)>>,
) -> f64 {
    let (i, j) = match comp {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    let a_i = n1[i].eval(vars);
    let a_j = n1[j].eval(vars);
    let b_i = n2[i].eval(vars);
    let b_j = n2[j].eval(vars);
    add_term(row, n1[i], b_j);
    add_term(row, n1[j], -b_i);
    add_term(row, n2[i], -a_j);
    add_term(row, n2[j], a_i);
    a_i * b_j - a_j * b_i
}

fn compute_structural_vars(kind: &EquationKind, vars: &[f64]) -> Vec<usize> {
    let mut out = Vec::new();
    match kind {
        EquationKind::FixedScalar { var, .. } => out.push(*var),
        EquationKind::LinearDiff { a, b } => {
            if a != b {
                push_if_var(*a, &mut out);
                push_if_var(*b, &mut out);
            }
        }
        EquationKind::DistanceSq2 { p1, p2, .. } => {
            if p1[0] != p2[0] {
                push_if_var(p1[0], &mut out);
                push_if_var(p2[0], &mut out);
            }
            if p1[1] != p2[1] {
                push_if_var(p1[1], &mut out);
                push_if_var(p2[1], &mut out);
            }
        }
        EquationKind::Angle2 {
            l1,
            l2,
            sin_theta,
            cos_theta,
        } => {
            if l1 == l2 {
                if *sin_theta != 0.0 {
                    collect_line_vars(*l1, &mut out);
                }
            } else {
                let dx1 = diff_active(l1.0[0], l1.1[0]);
                let dy1 = diff_active(l1.0[1], l1.1[1]);
                let dx2 = diff_active(l2.0[0], l2.1[0]);
                let dy2 = diff_active(l2.0[1], l2.1[1]);
                if *sin_theta != 0.0 {
                    add_diff_pair_vars(l1.0[0], l1.1[0], l2.0[0], l2.1[0], dx1, dx2, &mut out);
                    add_diff_pair_vars(l1.0[1], l1.1[1], l2.0[1], l2.1[1], dy1, dy2, &mut out);
                }
                if *cos_theta != 0.0 {
                    add_diff_pair_vars(l1.0[0], l1.1[0], l2.0[1], l2.1[1], dx1, dy2, &mut out);
                    add_diff_pair_vars(l1.0[1], l1.1[1], l2.0[0], l2.1[0], dy1, dx2, &mut out);
                }
            }
        }
        EquationKind::Parallel2 { l1, l2 } => {
            if l1 != l2 {
                let dx1 = diff_active(l1.0[0], l1.1[0]);
                let dy1 = diff_active(l1.0[1], l1.1[1]);
                let dx2 = diff_active(l2.0[0], l2.1[0]);
                let dy2 = diff_active(l2.0[1], l2.1[1]);
                add_diff_pair_vars(l1.0[0], l1.1[0], l2.0[1], l2.1[1], dx1, dy2, &mut out);
                add_diff_pair_vars(l1.0[1], l1.1[1], l2.0[0], l2.1[0], dy1, dx2, &mut out);
            }
        }
        EquationKind::Perpendicular2 { l1, l2 } => {
            let dx1 = diff_active(l1.0[0], l1.1[0]);
            let dy1 = diff_active(l1.0[1], l1.1[1]);
            let dx2 = diff_active(l2.0[0], l2.1[0]);
            let dy2 = diff_active(l2.0[1], l2.1[1]);
            add_diff_pair_vars(l1.0[0], l1.1[0], l2.0[0], l2.1[0], dx1, dx2, &mut out);
            add_diff_pair_vars(l1.0[1], l1.1[1], l2.0[1], l2.1[1], dy1, dy2, &mut out);
        }
        EquationKind::PointOnLine2 { p, l } => {
            if *p != l.0 && *p != l.1 && l.0 != l.1 {
                let dy = diff_active(l.0[1], l.1[1]);
                let dx = diff_active(l.0[0], l.1[0]);
                let ux = diff_active(l.0[0], p[0]);
                let uy = diff_active(l.0[1], p[1]);
                add_diff_pair_vars(l.0[0], p[0], l.0[1], l.1[1], ux, dy, &mut out);
                add_diff_pair_vars(l.0[1], p[1], l.0[0], l.1[0], uy, dx, &mut out);
            }
        }
        EquationKind::PointOnCircle2 { p, c, r } => {
            if p[0] != c[0] {
                push_if_var(p[0], &mut out);
                push_if_var(c[0], &mut out);
            }
            if p[1] != c[1] {
                push_if_var(p[1], &mut out);
                push_if_var(c[1], &mut out);
            }
            push_if_var(*r, &mut out);
        }
        EquationKind::TangentLineCircle2 { l, c, r } => {
            if l.0 != l.1 {
                collect_line_vars(*l, &mut out);
                push_if_var(c[0], &mut out);
                push_if_var(c[1], &mut out);
                push_if_var(*r, &mut out);
            }
        }
        EquationKind::EqualLength2 { l1, l2 } => {
            if l1 != l2 {
                if l1.0 != l1.1 {
                    collect_line_vars(*l1, &mut out);
                }
                if l2.0 != l2.1 {
                    collect_line_vars(*l2, &mut out);
                }
            }
        }
        EquationKind::UnitNormal3 { n } => {
            for &s in n {
                push_if_var(s, &mut out);
            }
        }
        EquationKind::PointOnPlane3 { p, n, d } => {
            for axis in 0..3 {
                add_bilinear_vars(p[axis], n[axis], &mut out);
            }
            push_if_var(*d, &mut out);
        }
        EquationKind::Coplanar3 { p1, p2, p3, p4 } => {
            let distinct = p1 != p2 && p1 != p3 && p1 != p4 && p2 != p3 && p2 != p4 && p3 != p4;
            if distinct {
                for p in [p1, p2, p3, p4] {
                    for &s in p {
                        push_if_var(s, &mut out);
                    }
                }
            }
        }
        EquationKind::DistanceSq3 { p1, p2, .. } => {
            for axis in 0..3 {
                if p1[axis] != p2[axis] {
                    push_if_var(p1[axis], &mut out);
                    push_if_var(p2[axis], &mut out);
                }
            }
        }
        EquationKind::ParallelPlanesComp { n1, n2, slot, .. } => {
            if n1 != n2 {
                let da = choose_parallel_planes_drop_axis(*n1, *n2, vars, None);
                let comp = kept_cross_component(da, *slot);
                let (i, j) = match comp {
                    0 => (1, 2),
                    1 => (2, 0),
                    _ => (0, 1),
                };
                add_bilinear_vars(n1[i], n2[j], &mut out);
                add_bilinear_vars(n1[j], n2[i], &mut out);
            }
        }
        EquationKind::PerpendicularPlanes3 { n1, n2 } => {
            for axis in 0..3 {
                add_bilinear_vars(n1[axis], n2[axis], &mut out);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffState {
    Zero,
    NonZeroConst,
    HasVar,
}

fn diff_active(a: ScalarRef, b: ScalarRef) -> DiffState {
    if a == b {
        return DiffState::Zero;
    }
    match (a, b) {
        (ScalarRef::Const(va), ScalarRef::Const(vb)) => {
            if va == vb {
                DiffState::Zero
            } else {
                DiffState::NonZeroConst
            }
        }
        _ => DiffState::HasVar,
    }
}

fn add_diff_pair_vars(
    a0: ScalarRef,
    a1: ScalarRef,
    b0: ScalarRef,
    b1: ScalarRef,
    da: DiffState,
    db: DiffState,
    out: &mut Vec<usize>,
) {
    if da == DiffState::HasVar && db != DiffState::Zero {
        push_if_var(a0, out);
        push_if_var(a1, out);
    }
    if db == DiffState::HasVar && da != DiffState::Zero {
        push_if_var(b0, out);
        push_if_var(b1, out);
    }
}

fn add_bilinear_vars(a: ScalarRef, b: ScalarRef, out: &mut Vec<usize>) {
    if a.is_var() && !b.is_const_zero() {
        push_if_var(a, out);
    }
    if b.is_var() && !a.is_const_zero() {
        push_if_var(b, out);
    }
}

fn collect_line_vars(l: LineRefs2, out: &mut Vec<usize>) {
    push_if_var(l.0[0], out);
    push_if_var(l.0[1], out);
    push_if_var(l.1[0], out);
    push_if_var(l.1[1], out);
}

#[inline]
fn push_if_var(s: ScalarRef, out: &mut Vec<usize>) {
    if let ScalarRef::Var(idx) = s {
        out.push(idx);
    }
}

fn any_active3(refs: [ScalarRef; 3], active_vars: Option<&[bool]>) -> bool {
    refs.iter().any(|&s| match (s, active_vars) {
        (ScalarRef::Var(idx), Some(mask)) => mask.get(idx).copied().unwrap_or(false),
        (ScalarRef::Var(_), None) => true,
        (ScalarRef::Const(_), _) => false,
    })
}

fn argmax_abs3(v: [f64; 3]) -> usize {
    let a0 = v[0].abs();
    let a1 = v[1].abs();
    let a2 = v[2].abs();
    if a0 >= a1 && a0 >= a2 {
        0
    } else if a1 >= a2 {
        1
    } else {
        2
    }
}

#[inline]
fn eval3(refs: [ScalarRef; 3], vars: &[f64]) -> [f64; 3] {
    [refs[0].eval(vars), refs[1].eval(vars), refs[2].eval(vars)]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn add_term(row: &mut Option<&mut Vec<(usize, f64)>>, s: ScalarRef, coeff: f64) {
    if let (Some(buf), ScalarRef::Var(col)) = (row.as_deref_mut(), s) {
        if let Some(entry) = buf.iter_mut().find(|(c, _)| *c == col) {
            entry.1 += coeff;
        } else {
            buf.push((col, coeff));
        }
    }
}

#[inline]
fn add_term3(row: &mut Option<&mut Vec<(usize, f64)>>, refs: [ScalarRef; 3], coeffs: [f64; 3]) {
    add_term(row, refs[0], coeffs[0]);
    add_term(row, refs[1], coeffs[1]);
    add_term(row, refs[2], coeffs[2]);
}

#[inline]
fn add_line_dir_derivs(
    row: &mut Option<&mut Vec<(usize, f64)>>,
    line: LineRefs2,
    ddx: f64,
    ddy: f64,
) {
    add_term(row, line.0[0], -ddx);
    add_term(row, line.1[0], ddx);
    add_term(row, line.0[1], -ddy);
    add_term(row, line.1[1], ddy);
}

#[cfg(test)]
mod tests {
    use super::{CompiledEquation, EquationKind, LineRefs2, ScalarRef};
    use crate::error::ConstraintError;

    fn assert_analytic_matches_fd(
        eq: &mut CompiledEquation,
        vars: &[f64],
        label: &str,
    ) -> Result<(), ConstraintError> {
        let h = 1e-6;
        eq.refresh_axes(vars, None);
        let mut sparse_row = Vec::new();
        eq.eval_into(vars, &mut sparse_row);
        let mut analytic = vec![0.0; vars.len()];
        for &(col, val) in &sparse_row {
            analytic[col] += val;
        }

        let mut work = vars.to_vec();
        for col in 0..vars.len() {
            let orig = work[col];
            work[col] = orig + h;
            let f_plus = eq.eval_residual(&work);
            work[col] = orig - h;
            let f_minus = eq.eval_residual(&work);
            work[col] = orig;

            let fd = (f_plus - f_minus) / (2.0 * h);
            let err = (analytic[col] - fd).abs();
            let scale = 1.0 + analytic[col].abs().max(fd.abs());
            if err > 1e-8 * scale {
                return Err(ConstraintError::LinearSolveFailed(format!(
                    "{label} col {col}: analytic={} fd={} err={err}",
                    analytic[col], fd
                )));
            }
        }
        Ok(())
    }

    #[test]
    fn analytic_jacobians_match_central_finite_differences_for_all_2d_variants()
    -> Result<(), ConstraintError> {
        // Variable layout:
        // 0..2: p_a (x, y)
        // 2..4: p_b (x, y)
        // 4..8: l_1 (x1, y1, x2, y2)
        // 8..12: l_2 (x1, y1, x2, y2)
        // 12..15: c_1 (cx, cy, r)
        let vars = vec![
            1.3, -0.7, // p_a
            -2.1, 3.4, // p_b
            0.5, 1.2, 4.1, -0.9, // l_1
            -1.4, -2.2, 2.7, 3.8, // l_2
            1.8, 2.5, 1.6, // c_1
        ];
        let p_a = [ScalarRef::Var(0), ScalarRef::Var(1)];
        let p_b = [ScalarRef::Var(2), ScalarRef::Var(3)];
        let l_1: LineRefs2 = (
            [ScalarRef::Var(4), ScalarRef::Var(5)],
            [ScalarRef::Var(6), ScalarRef::Var(7)],
        );
        let l_2: LineRefs2 = (
            [ScalarRef::Var(8), ScalarRef::Var(9)],
            [ScalarRef::Var(10), ScalarRef::Var(11)],
        );
        let c_center = [ScalarRef::Var(12), ScalarRef::Var(13)];
        let c_rad = ScalarRef::Var(14);

        let mut cases: Vec<(&str, CompiledEquation)> = vec![
            (
                "FixedScalar",
                CompiledEquation::new(
                    EquationKind::FixedScalar {
                        var: 0,
                        target: 0.4,
                    },
                    &vars,
                ),
            ),
            (
                "Coincident_x",
                CompiledEquation::new(
                    EquationKind::LinearDiff {
                        a: p_a[0],
                        b: p_b[0],
                    },
                    &vars,
                ),
            ),
            (
                "Coincident_y",
                CompiledEquation::new(
                    EquationKind::LinearDiff {
                        a: p_a[1],
                        b: p_b[1],
                    },
                    &vars,
                ),
            ),
            (
                "Distance",
                CompiledEquation::new(
                    EquationKind::DistanceSq2 {
                        p1: p_a,
                        p2: p_b,
                        dist_sq: 9.0,
                    },
                    &vars,
                ),
            ),
            (
                "Angle",
                CompiledEquation::new(
                    EquationKind::Angle2 {
                        l1: l_1,
                        l2: l_2,
                        sin_theta: 0.7_f64.sin(),
                        cos_theta: 0.7_f64.cos(),
                    },
                    &vars,
                ),
            ),
            (
                "Parallel",
                CompiledEquation::new(EquationKind::Parallel2 { l1: l_1, l2: l_2 }, &vars),
            ),
            (
                "Perpendicular",
                CompiledEquation::new(EquationKind::Perpendicular2 { l1: l_1, l2: l_2 }, &vars),
            ),
            (
                "Horizontal",
                CompiledEquation::new(
                    EquationKind::LinearDiff {
                        a: l_1.1[1],
                        b: l_1.0[1],
                    },
                    &vars,
                ),
            ),
            (
                "Vertical",
                CompiledEquation::new(
                    EquationKind::LinearDiff {
                        a: l_1.1[0],
                        b: l_1.0[0],
                    },
                    &vars,
                ),
            ),
            (
                "PointOnLine",
                CompiledEquation::new(EquationKind::PointOnLine2 { p: p_a, l: l_1 }, &vars),
            ),
            (
                "PointOnLine_shared_endpoint",
                CompiledEquation::new(EquationKind::PointOnLine2 { p: l_1.0, l: l_1 }, &vars),
            ),
            (
                "PointOnCircle",
                CompiledEquation::new(
                    EquationKind::PointOnCircle2 {
                        p: p_a,
                        c: c_center,
                        r: c_rad,
                    },
                    &vars,
                ),
            ),
            (
                "TangentLineCircle",
                CompiledEquation::new(
                    EquationKind::TangentLineCircle2 {
                        l: l_1,
                        c: c_center,
                        r: c_rad,
                    },
                    &vars,
                ),
            ),
            (
                "EqualLength",
                CompiledEquation::new(EquationKind::EqualLength2 { l1: l_1, l2: l_2 }, &vars),
            ),
        ];

        for (name, eq) in &mut cases {
            assert_analytic_matches_fd(eq, &vars, name)?;
        }
        Ok(())
    }

    #[test]
    fn analytic_jacobians_match_central_finite_differences_for_all_3d_variants()
    -> Result<(), ConstraintError> {
        // Variable layout:
        // 0..3: p1
        // 3..6: p2
        // 6..9: p3
        // 9..12: p4
        // 12..16: plane1 (nx, ny, nz, d)
        // 16..20: plane2 (nx, ny, nz, d)
        let vars = vec![
            1.1, -0.4, 2.3, // p1
            -1.5, 2.7, 0.8, // p2
            0.3, -2.1, -1.7, // p3
            2.4, 1.5, -0.9, // p4
            0.36, -0.48, 0.8, 1.25, // plane1
            -0.6, 0.28, 0.749, -0.9, // plane2
        ];
        let p1 = [ScalarRef::Var(0), ScalarRef::Var(1), ScalarRef::Var(2)];
        let p2 = [ScalarRef::Var(3), ScalarRef::Var(4), ScalarRef::Var(5)];
        let p3 = [ScalarRef::Var(6), ScalarRef::Var(7), ScalarRef::Var(8)];
        let p4 = [ScalarRef::Var(9), ScalarRef::Var(10), ScalarRef::Var(11)];
        let n1 = [ScalarRef::Var(12), ScalarRef::Var(13), ScalarRef::Var(14)];
        let d1 = ScalarRef::Var(15);
        let n2 = [ScalarRef::Var(16), ScalarRef::Var(17), ScalarRef::Var(18)];

        let mut cases: Vec<(&str, CompiledEquation)> = vec![
            (
                "UnitNormal3",
                CompiledEquation::new(EquationKind::UnitNormal3 { n: n1 }, &vars),
            ),
            (
                "PointOnPlane",
                CompiledEquation::new(
                    EquationKind::PointOnPlane3 {
                        p: p1,
                        n: n1,
                        d: d1,
                    },
                    &vars,
                ),
            ),
            (
                "Coplanar",
                CompiledEquation::new(EquationKind::Coplanar3 { p1, p2, p3, p4 }, &vars),
            ),
            (
                "Distance3D",
                CompiledEquation::new(
                    EquationKind::DistanceSq3 {
                        p1,
                        p2,
                        dist_sq: 16.0,
                    },
                    &vars,
                ),
            ),
            (
                "ParallelPlanes_slot0",
                CompiledEquation::new(
                    EquationKind::ParallelPlanesComp {
                        n1,
                        n2,
                        slot: 0,
                        drop_axis: 2,
                    },
                    &vars,
                ),
            ),
            (
                "ParallelPlanes_slot1",
                CompiledEquation::new(
                    EquationKind::ParallelPlanesComp {
                        n1,
                        n2,
                        slot: 1,
                        drop_axis: 2,
                    },
                    &vars,
                ),
            ),
            (
                "PerpendicularPlanes",
                CompiledEquation::new(EquationKind::PerpendicularPlanes3 { n1, n2 }, &vars),
            ),
        ];

        for (name, eq) in &mut cases {
            assert_analytic_matches_fd(eq, &vars, name)?;
        }

        // Check tied normal components on ParallelPlanes (all |n1[i]| equal).
        let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
        let tied_vars = vec![
            inv_sqrt3, inv_sqrt3, inv_sqrt3, 0.0, // n1, d1
            0.2, -0.5, 0.84, 1.0, // n2, d2
        ];
        let n1_t = [ScalarRef::Var(0), ScalarRef::Var(1), ScalarRef::Var(2)];
        let n2_t = [ScalarRef::Var(4), ScalarRef::Var(5), ScalarRef::Var(6)];
        for slot in [0u8, 1u8] {
            let mut eq = CompiledEquation::new(
                EquationKind::ParallelPlanesComp {
                    n1: n1_t,
                    n2: n2_t,
                    slot,
                    drop_axis: 0,
                },
                &tied_vars,
            );
            assert_analytic_matches_fd(&mut eq, &tied_vars, "ParallelPlanes_tied")?;
        }
        Ok(())
    }
}
