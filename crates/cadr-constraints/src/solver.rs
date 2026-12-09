//! Parametric geometric constraint system builder and damped Levenberg-Marquardt solver.

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::constraint::{
    ChiralityGuard2, CompiledEquation, Constraint, EquationKind, LineRefs2, ScalarRef,
    choose_parallel_planes_drop_axis, validate_chirality_guard2_ids_and_params,
    validate_constraint_ids_and_params,
};
use crate::entity::{
    Circle2, Circle2Id, EntityId, Line2, Line2Id, Plane3, Plane3Id, Point2, Point2Id, Point3,
    Point3Id, PointRef2,
};
use crate::error::ConstraintError;
use crate::graph::decompose_bipartite_slices;

const MAX_DAMPING: f64 = 1e16;
const MIN_DAMPING: f64 = 1e-15;

/// Diagnostic status of a constraint system after solving and SVD rank analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintStatus {
    /// All constraints are satisfied with zero remaining degrees of freedom and no redundancy.
    WellConstrained,
    /// Constraints are satisfied with `dof` remaining free degrees of freedom.
    UnderConstrained {
        /// Number of remaining free degrees of freedom (`n - rank`).
        dof: usize,
    },
    /// Constraints are consistent within tolerance but contain `redundant` dependent equations.
    OverConstrained {
        /// Number of redundant equations (`m - rank`).
        redundant: usize,
    },
    /// Constraints conflict and cannot be satisfied within `consistency_tol`.
    Inconsistent,
}

/// Configuration parameters controlling nonlinear solving and rank determination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOptions {
    /// Maximum Levenberg-Marquardt iterations per rigid cluster or block.
    pub max_iterations: usize,
    /// Residual L2 norm threshold terminating solver iterations early.
    pub residual_tol: f64,
    /// Step L2 norm threshold terminating solver iterations.
    pub step_tol: f64,
    /// Maximum residual L2 norm considered geometrically consistent.
    pub consistency_tol: f64,
    /// Initial Levenberg-Marquardt damping parameter (`lambda`).
    pub initial_damping: f64,
    /// Optional explicit singular-value threshold for numerical rank determination.
    pub rank_tol: Option<f64>,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            residual_tol: 1e-10,
            step_tol: 1e-12,
            consistency_tol: 1e-7,
            initial_damping: 1e-3,
            rank_tol: None,
        }
    }
}

/// Summary counts produced by Dulmage-Mendelsohn structural decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmSummary {
    /// Number of equations in the under-constrained component.
    pub under_equations: usize,
    /// Number of free variables in the under-constrained component.
    pub under_vars: usize,
    /// Number of strongly connected rigid clusters in the well-constrained core.
    pub well_clusters: usize,
    /// Number of equations in the over-constrained component.
    pub over_equations: usize,
    /// Number of free variables in the over-constrained component.
    pub over_vars: usize,
}

/// Result returned by [`ConstraintSystem::solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveResult {
    /// Final geometric constraint status.
    pub status: ConstraintStatus,
    /// Euclidean norm (`||r||_2`) of the final residual vector across all equations.
    pub residual_norm: f64,
    /// Total Levenberg-Marquardt iterations executed across all blocks.
    pub iterations: usize,
    /// Numerical rank of the final global analytic Jacobian via SVD.
    pub rank: usize,
    /// Remaining degrees of freedom (`n - rank`).
    pub dof: usize,
    /// Number of redundant equations (`m - rank`).
    pub redundant: usize,
    /// Structural summary from Dulmage-Mendelsohn decomposition.
    pub dm: DmSummary,
}

#[derive(Debug, Clone)]
struct ConstraintEntry {
    constraint: Constraint,
    fixed_target: Option<Vec<f64>>,
}

/// Parametric 2D and 3D geometric constraint system.
#[derive(Debug, Clone, Default)]
pub struct ConstraintSystem {
    points2: Vec<Point2>,
    lines2: Vec<Line2>,
    circles2: Vec<Circle2>,
    points3: Vec<Point3>,
    planes3: Vec<Plane3>,
    constraints: Vec<ConstraintEntry>,
    chirality_guards: Vec<ChiralityGuard2>,
}

impl ConstraintSystem {
    /// Creates an empty constraint system with no entities or constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a 2D point entity and returns its typed handle.
    pub fn add_point2(&mut self, point: Point2) -> Result<Point2Id, ConstraintError> {
        point.validate()?;
        let id = Point2Id(self.points2.len());
        self.points2.push(point);
        Ok(id)
    }

    /// Adds a 2D line segment entity and returns its typed handle.
    pub fn add_line2(&mut self, line: Line2) -> Result<Line2Id, ConstraintError> {
        line.validate()?;
        let id = Line2Id(self.lines2.len());
        self.lines2.push(line);
        Ok(id)
    }

    /// Adds a 2D circle entity and returns its typed handle.
    pub fn add_circle2(&mut self, circle: Circle2) -> Result<Circle2Id, ConstraintError> {
        circle.validate()?;
        let id = Circle2Id(self.circles2.len());
        self.circles2.push(circle);
        Ok(id)
    }

    /// Adds a 3D point entity and returns its typed handle.
    pub fn add_point3(&mut self, point: Point3) -> Result<Point3Id, ConstraintError> {
        point.validate()?;
        let id = Point3Id(self.points3.len());
        self.points3.push(point);
        Ok(id)
    }

    /// Adds a 3D plane entity and returns its typed handle.
    pub fn add_plane3(&mut self, plane: Plane3) -> Result<Plane3Id, ConstraintError> {
        plane.validate()?;
        let id = Plane3Id(self.planes3.len());
        self.planes3.push(plane);
        Ok(id)
    }

    /// Validates and registers a geometric constraint in the system.
    pub fn add_constraint(&mut self, constraint: Constraint) -> Result<(), ConstraintError> {
        validate_constraint_ids_and_params(
            &constraint,
            |id| id.index() < self.points2.len(),
            |id| id.index() < self.lines2.len(),
            |id| id.index() < self.circles2.len(),
            |id| id.index() < self.points3.len(),
            |id| id.index() < self.planes3.len(),
        )?;

        let fixed_target = match constraint {
            Constraint::Fixed(entity_id) => Some(self.snapshot_entity_vars(entity_id)?),
            _ => None,
        };
        self.constraints.push(ConstraintEntry {
            constraint,
            fixed_target,
        });
        Ok(())
    }

    /// Validates and registers a 2D chirality (signed-area orientation) guard in the system.
    pub fn add_chirality_guard2(&mut self, guard: ChiralityGuard2) -> Result<(), ConstraintError> {
        validate_chirality_guard2_ids_and_params(
            &guard,
            |id| id.index() < self.points2.len(),
            |id| id.index() < self.lines2.len(),
            |id| id.index() < self.circles2.len(),
        )?;
        self.chirality_guards.push(guard);
        Ok(())
    }

    /// Removes all registered 2D chirality guards from the system.
    pub fn clear_chirality_guards(&mut self) {
        self.chirality_guards.clear();
    }

    /// Returns a reference to the 2D point identified by `id`.
    pub fn point2(&self, id: Point2Id) -> Result<&Point2, ConstraintError> {
        self.points2
            .get(id.index())
            .ok_or(ConstraintError::InvalidEntity("unknown Point2Id"))
    }

    /// Returns a reference to the 2D line segment identified by `id`.
    pub fn line2(&self, id: Line2Id) -> Result<&Line2, ConstraintError> {
        self.lines2
            .get(id.index())
            .ok_or(ConstraintError::InvalidEntity("unknown Line2Id"))
    }

    /// Returns a reference to the 2D circle identified by `id`.
    pub fn circle2(&self, id: Circle2Id) -> Result<&Circle2, ConstraintError> {
        self.circles2
            .get(id.index())
            .ok_or(ConstraintError::InvalidEntity("unknown Circle2Id"))
    }

    /// Returns a reference to the 3D point identified by `id`.
    pub fn point3(&self, id: Point3Id) -> Result<&Point3, ConstraintError> {
        self.points3
            .get(id.index())
            .ok_or(ConstraintError::InvalidEntity("unknown Point3Id"))
    }

    /// Returns a reference to the 3D plane identified by `id`.
    pub fn plane3(&self, id: Plane3Id) -> Result<&Plane3, ConstraintError> {
        self.planes3
            .get(id.index())
            .ok_or(ConstraintError::InvalidEntity("unknown Plane3Id"))
    }

    /// Solves the constraint system on `client` in floating-point `dtype` (`F64` or `F32`)
    /// using structural decomposition, damped Levenberg-Marquardt, and SVD rank diagnostics.
    pub fn solve<R: Runtime<DType = DType>>(
        &mut self,
        client: &R::Client,
        dtype: DType,
        options: &SolveOptions,
    ) -> Result<SolveResult, ConstraintError>
    where
        R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
    {
        if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
            return Err(ConstraintError::UnsupportedDType(dtype));
        }
        validate_options(options)?;

        let mut layout = self.compile()?;
        let m = layout.equations.len();
        let n = layout.vars.len();

        if n == 0 {
            let r_all = eval_residual_subset(&layout.equations, &layout.vars);
            let residual_norm = l2_norm(&r_all);
            let status = classify_status(m, 0, 0, residual_norm, options.consistency_tol);
            return Ok(SolveResult {
                status,
                residual_norm,
                iterations: 0,
                rank: 0,
                dof: 0,
                redundant: m,
                dm: DmSummary {
                    under_equations: 0,
                    under_vars: 0,
                    well_clusters: 0,
                    over_equations: m,
                    over_vars: 0,
                },
            });
        }

        if m == 0 {
            return Ok(SolveResult {
                status: ConstraintStatus::UnderConstrained { dof: n },
                residual_norm: 0.0,
                iterations: 0,
                rank: 0,
                dof: n,
                redundant: 0,
                dm: DmSummary {
                    under_equations: 0,
                    under_vars: n,
                    well_clusters: 0,
                    over_equations: 0,
                    over_vars: 0,
                },
            });
        }

        let eq_vars: Vec<&[usize]> = layout
            .equations
            .iter()
            .map(|eq| eq.structural_vars.as_slice())
            .collect();
        let dm = decompose_bipartite_slices(m, n, &eq_vars);
        let dm_summary = DmSummary {
            under_equations: dm.under_equations.len(),
            under_vars: dm.under_vars.len(),
            well_clusters: dm.well_clusters.len(),
            over_equations: dm.over_equations.len(),
            over_vars: dm.over_vars.len(),
        };

        let mut total_iterations = 0usize;
        {
            let mut state = SolverState {
                vars: &mut layout.vars,
                equations: &mut layout.equations,
                is_radius_var: &layout.is_radius_var,
                guards: &layout.guards,
                options,
                dtype,
            };

            if !dm.over_equations.is_empty() && !dm.over_vars.is_empty() {
                total_iterations += solve_lm_block::<R>(
                    client,
                    &mut state,
                    LmBlock {
                        equations: &dm.over_equations,
                        vars_map: &dm.over_vars,
                        use_direct_solve: false,
                    },
                )?;
            }

            for cluster in &dm.well_clusters {
                if !cluster.equations.is_empty() && !cluster.vars.is_empty() {
                    total_iterations += solve_lm_block::<R>(
                        client,
                        &mut state,
                        LmBlock {
                            equations: &cluster.equations,
                            vars_map: &cluster.vars,
                            use_direct_solve: true,
                        },
                    )?;
                }
            }

            if !dm.under_equations.is_empty() && !dm.under_vars.is_empty() {
                total_iterations += solve_lm_block::<R>(
                    client,
                    &mut state,
                    LmBlock {
                        equations: &dm.under_equations,
                        vars_map: &dm.under_vars,
                        use_direct_solve: false,
                    },
                )?;
            }
        }

        for eq in &mut layout.equations {
            eq.refresh_axes(&layout.vars, None);
        }
        let all_eqs: Vec<usize> = (0..m).collect();
        let all_vars: Vec<usize> = (0..n).collect();
        let (r_all, j_all) =
            eval_block_residual_and_jacobian(&layout.equations, &layout.vars, &all_eqs, &all_vars);
        let residual_norm = l2_norm(&r_all);

        let j_tensor = upload_float_tensor::<R>(&j_all, &[m, n], dtype, client.device())?;
        let svd = client.svd_decompose(&j_tensor)?;
        let s_vals = download_float_vec(&svd.s, dtype)?;
        let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
        let eps = if dtype == DType::F32 { 1e-5 } else { 1e-10 };
        let tol = options
            .rank_tol
            .unwrap_or_else(|| (m.max(n) as f64) * eps * s_max);
        let rank = s_vals.iter().filter(|&&s| s.is_finite() && s > tol).count();
        let dof = n.saturating_sub(rank);
        let redundant = m.saturating_sub(rank);
        let status = classify_status(m, n, rank, residual_norm, options.consistency_tol);

        self.writeback(&layout)?;

        Ok(SolveResult {
            status,
            residual_norm,
            iterations: total_iterations,
            rank,
            dof,
            redundant,
            dm: dm_summary,
        })
    }

    fn snapshot_entity_vars(&self, id: EntityId) -> Result<Vec<f64>, ConstraintError> {
        match id {
            EntityId::Point2(pid) => {
                let p = self.point2(pid)?;
                Ok(if p.fixed { Vec::new() } else { vec![p.x, p.y] })
            }
            EntityId::Line2(lid) => {
                let l = self.line2(lid)?;
                Ok(if l.fixed {
                    Vec::new()
                } else {
                    vec![l.p1[0], l.p1[1], l.p2[0], l.p2[1]]
                })
            }
            EntityId::Circle2(cid) => {
                let c = self.circle2(cid)?;
                Ok(if c.fixed {
                    Vec::new()
                } else {
                    vec![c.center[0], c.center[1], c.radius]
                })
            }
            EntityId::Point3(pid) => {
                let p = self.point3(pid)?;
                Ok(if p.fixed {
                    Vec::new()
                } else {
                    vec![p.x, p.y, p.z]
                })
            }
            EntityId::Plane3(plid) => {
                let pl = self.plane3(plid)?;
                if pl.fixed {
                    Ok(Vec::new())
                } else {
                    Ok(pl.hessian_form()?.to_vec())
                }
            }
        }
    }

    fn compile(&self) -> Result<CompiledLayout, ConstraintError> {
        let mut vars = Vec::new();
        let mut is_radius_var = Vec::new();
        let mut equations = Vec::new();

        let mut pt2_spans = Vec::with_capacity(self.points2.len());
        for p in &self.points2 {
            p.validate()?;
            if p.fixed {
                pt2_spans.push(None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&[p.x, p.y]);
                is_radius_var.extend_from_slice(&[false, false]);
                pt2_spans.push(Some(base));
            }
        }

        let mut line2_spans = Vec::with_capacity(self.lines2.len());
        for l in &self.lines2 {
            l.validate()?;
            if l.fixed {
                line2_spans.push(None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&[l.p1[0], l.p1[1], l.p2[0], l.p2[1]]);
                is_radius_var.extend_from_slice(&[false, false, false, false]);
                line2_spans.push(Some(base));
            }
        }

        let mut circle2_spans = Vec::with_capacity(self.circles2.len());
        for c in &self.circles2 {
            c.validate()?;
            if c.fixed {
                circle2_spans.push(None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&[c.center[0], c.center[1], c.radius]);
                is_radius_var.extend_from_slice(&[false, false, true]);
                circle2_spans.push(Some(base));
            }
        }

        let mut pt3_spans = Vec::with_capacity(self.points3.len());
        for p in &self.points3 {
            p.validate()?;
            if p.fixed {
                pt3_spans.push(None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&[p.x, p.y, p.z]);
                is_radius_var.extend_from_slice(&[false, false, false]);
                pt3_spans.push(Some(base));
            }
        }

        let mut plane3_spans = Vec::with_capacity(self.planes3.len());
        let mut plane3_const = Vec::with_capacity(self.planes3.len());
        for pl in &self.planes3 {
            let h = pl.hessian_form()?;
            plane3_const.push(h);
            if pl.fixed {
                plane3_spans.push(None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&h);
                is_radius_var.extend_from_slice(&[false, false, false, false]);
                plane3_spans.push(Some(base));
                equations.push(CompiledEquation::new(
                    EquationKind::UnitNormal3 {
                        n: [
                            ScalarRef::Var(base),
                            ScalarRef::Var(base + 1),
                            ScalarRef::Var(base + 2),
                        ],
                    },
                    &vars,
                ));
            }
        }

        let refs = RefResolver {
            points2: &self.points2,
            lines2: &self.lines2,
            circles2: &self.circles2,
            points3: &self.points3,
            plane3_const: &plane3_const,
            pt2_spans: &pt2_spans,
            line2_spans: &line2_spans,
            circle2_spans: &circle2_spans,
            pt3_spans: &pt3_spans,
            plane3_spans: &plane3_spans,
        };

        for entry in &self.constraints {
            compile_constraint_entry(entry, &refs, &vars, &mut equations)?;
        }

        let mut guards = Vec::with_capacity(self.chirality_guards.len());
        for guard in &self.chirality_guards {
            guards.push(compile_chirality_guard2(guard, &refs, &vars)?);
        }

        Ok(CompiledLayout {
            vars,
            is_radius_var,
            equations,
            guards,
            pt2_spans,
            line2_spans,
            circle2_spans,
            pt3_spans,
            plane3_spans,
        })
    }

    fn writeback(&mut self, layout: &CompiledLayout) -> Result<(), ConstraintError> {
        for (p, &span) in self.points2.iter_mut().zip(&layout.pt2_spans) {
            if let Some(base) = span {
                p.x = layout.vars[base];
                p.y = layout.vars[base + 1];
            }
        }
        for (l, &span) in self.lines2.iter_mut().zip(&layout.line2_spans) {
            if let Some(base) = span {
                l.p1 = [layout.vars[base], layout.vars[base + 1]];
                l.p2 = [layout.vars[base + 2], layout.vars[base + 3]];
            }
        }
        for (c, &span) in self.circles2.iter_mut().zip(&layout.circle2_spans) {
            if let Some(base) = span {
                c.center = [layout.vars[base], layout.vars[base + 1]];
                c.radius = layout.vars[base + 2];
            }
        }
        for (p, &span) in self.points3.iter_mut().zip(&layout.pt3_spans) {
            if let Some(base) = span {
                p.x = layout.vars[base];
                p.y = layout.vars[base + 1];
                p.z = layout.vars[base + 2];
            }
        }
        for (pl, &span) in self.planes3.iter_mut().zip(&layout.plane3_spans) {
            if let Some(base) = span {
                pl.apply_hessian_writeback(
                    layout.vars[base],
                    layout.vars[base + 1],
                    layout.vars[base + 2],
                    layout.vars[base + 3],
                )?;
            }
        }
        Ok(())
    }
}

struct CompiledLayout {
    vars: Vec<f64>,
    is_radius_var: Vec<bool>,
    equations: Vec<CompiledEquation>,
    guards: Vec<CompiledChiralityGuard2>,
    pt2_spans: Vec<Option<usize>>,
    line2_spans: Vec<Option<usize>>,
    circle2_spans: Vec<Option<usize>>,
    pt3_spans: Vec<Option<usize>>,
    plane3_spans: Vec<Option<usize>>,
}

#[derive(Debug, Clone)]
enum CompiledGuardKind2 {
    Triangle {
        a: [ScalarRef; 2],
        b: [ScalarRef; 2],
        c: [ScalarRef; 2],
    },
    PolygonLoop {
        vertices: Vec<[ScalarRef; 2]>,
    },
}

#[derive(Debug, Clone)]
struct CompiledChiralityGuard2 {
    kind: CompiledGuardKind2,
    expected_sign: f64,
    min_threshold: f64,
    var_indices: Vec<usize>,
}

impl CompiledChiralityGuard2 {
    fn eval(&self, vars: &[f64]) -> f64 {
        match &self.kind {
            CompiledGuardKind2::Triangle { a, b, c } => {
                let ax = a[0].eval(vars);
                let ay = a[1].eval(vars);
                let bx = b[0].eval(vars);
                let by = b[1].eval(vars);
                let cx = c[0].eval(vars);
                let cy = c[1].eval(vars);
                (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            }
            CompiledGuardKind2::PolygonLoop { vertices } => {
                let Some(first) = vertices.first() else {
                    return 0.0;
                };
                let p0x = first[0].eval(vars);
                let p0y = first[1].eval(vars);
                let n = vertices.len();
                let mut double_area = 0.0_f64;
                for (i, cur) in vertices.iter().enumerate() {
                    let next = &vertices[(i + 1) % n];
                    let ux = cur[0].eval(vars) - p0x;
                    let uy = cur[1].eval(vars) - p0y;
                    let vx = next[0].eval(vars) - p0x;
                    let vy = next[1].eval(vars) - p0y;
                    double_area += ux * vy - uy * vx;
                }
                0.5 * double_area
            }
        }
    }

    #[inline]
    fn is_active_on(&self, active_mask: &[bool]) -> bool {
        self.var_indices
            .iter()
            .any(|&v| active_mask.get(v).copied().unwrap_or(false))
    }

    #[inline]
    fn is_satisfied(&self, vars: &[f64]) -> bool {
        let signed = self.expected_sign * self.eval(vars);
        signed.is_finite() && signed > 0.0 && signed >= self.min_threshold
    }
}

fn compile_chirality_guard2(
    guard: &ChiralityGuard2,
    refs: &RefResolver<'_>,
    vars: &[f64],
) -> Result<CompiledChiralityGuard2, ConstraintError> {
    let mut var_indices = Vec::new();
    let push_pt_vars = |pt: [ScalarRef; 2], out: &mut Vec<usize>| {
        for s in pt {
            if let ScalarRef::Var(idx) = s {
                out.push(idx);
            }
        }
    };

    let (kind, min_threshold) = match guard {
        ChiralityGuard2::Triangle {
            a,
            b,
            c,
            min_double_area,
        } => {
            if !min_double_area.is_finite() || *min_double_area < 0.0 {
                return Err(ConstraintError::InvalidConstraint(format!(
                    "chirality guard min_double_area must be finite and non-negative, got {min_double_area}"
                )));
            }
            let ra = refs.pt_ref2(*a)?;
            let rb = refs.pt_ref2(*b)?;
            let rc = refs.pt_ref2(*c)?;
            push_pt_vars(ra, &mut var_indices);
            push_pt_vars(rb, &mut var_indices);
            push_pt_vars(rc, &mut var_indices);
            (
                CompiledGuardKind2::Triangle {
                    a: ra,
                    b: rb,
                    c: rc,
                },
                *min_double_area,
            )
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
            let mut rverts = Vec::with_capacity(vertices.len());
            for &v in vertices {
                let rv = refs.pt_ref2(v)?;
                push_pt_vars(rv, &mut var_indices);
                rverts.push(rv);
            }
            (
                CompiledGuardKind2::PolygonLoop { vertices: rverts },
                *min_area,
            )
        }
    };

    var_indices.sort_unstable();
    var_indices.dedup();

    let mut compiled = CompiledChiralityGuard2 {
        kind,
        expected_sign: 1.0,
        min_threshold,
        var_indices,
    };
    let init_val = compiled.eval(vars);
    if !init_val.is_finite() || init_val.abs() < min_threshold || init_val.abs() <= 1e-15 {
        return Err(ConstraintError::InvalidConstraint(format!(
            "degenerate initial chirality guard orientation ({init_val:.3e}, min_threshold = {min_threshold:.3e})"
        )));
    }
    compiled.expected_sign = if init_val > 0.0 { 1.0 } else { -1.0 };
    Ok(compiled)
}

struct RefResolver<'a> {
    points2: &'a [Point2],
    lines2: &'a [Line2],
    circles2: &'a [Circle2],
    points3: &'a [Point3],
    plane3_const: &'a [[f64; 4]],
    pt2_spans: &'a [Option<usize>],
    line2_spans: &'a [Option<usize>],
    circle2_spans: &'a [Option<usize>],
    pt3_spans: &'a [Option<usize>],
    plane3_spans: &'a [Option<usize>],
}

impl RefResolver<'_> {
    fn get_entity<'a, T>(slice: &'a [T], idx: usize, kind: &str) -> Result<&'a T, ConstraintError> {
        slice
            .get(idx)
            .ok_or_else(|| ConstraintError::InvalidConstraint(format!("unknown {kind}({idx})")))
    }

    fn pt_ref2(&self, r: PointRef2) -> Result<[ScalarRef; 2], ConstraintError> {
        match r {
            PointRef2::Point(id) => {
                let idx = id.index();
                let p = Self::get_entity(self.points2, idx, "Point2Id")?;
                Ok(match self.pt2_spans[idx] {
                    Some(b) => [ScalarRef::Var(b), ScalarRef::Var(b + 1)],
                    None => [ScalarRef::Const(p.x), ScalarRef::Const(p.y)],
                })
            }
            PointRef2::LineStart(id) => {
                let idx = id.index();
                let l = Self::get_entity(self.lines2, idx, "Line2Id")?;
                Ok(match self.line2_spans[idx] {
                    Some(b) => [ScalarRef::Var(b), ScalarRef::Var(b + 1)],
                    None => [ScalarRef::Const(l.p1[0]), ScalarRef::Const(l.p1[1])],
                })
            }
            PointRef2::LineEnd(id) => {
                let idx = id.index();
                let l = Self::get_entity(self.lines2, idx, "Line2Id")?;
                Ok(match self.line2_spans[idx] {
                    Some(b) => [ScalarRef::Var(b + 2), ScalarRef::Var(b + 3)],
                    None => [ScalarRef::Const(l.p2[0]), ScalarRef::Const(l.p2[1])],
                })
            }
            PointRef2::CircleCenter(id) => {
                let idx = id.index();
                let c = Self::get_entity(self.circles2, idx, "Circle2Id")?;
                Ok(match self.circle2_spans[idx] {
                    Some(b) => [ScalarRef::Var(b), ScalarRef::Var(b + 1)],
                    None => [ScalarRef::Const(c.center[0]), ScalarRef::Const(c.center[1])],
                })
            }
        }
    }

    fn line2(&self, id: Line2Id) -> Result<LineRefs2, ConstraintError> {
        let idx = id.index();
        let l = Self::get_entity(self.lines2, idx, "Line2Id")?;
        Ok(match self.line2_spans[idx] {
            Some(b) => (
                [ScalarRef::Var(b), ScalarRef::Var(b + 1)],
                [ScalarRef::Var(b + 2), ScalarRef::Var(b + 3)],
            ),
            None => (
                [ScalarRef::Const(l.p1[0]), ScalarRef::Const(l.p1[1])],
                [ScalarRef::Const(l.p2[0]), ScalarRef::Const(l.p2[1])],
            ),
        })
    }

    fn circle2(&self, id: Circle2Id) -> Result<([ScalarRef; 2], ScalarRef), ConstraintError> {
        let idx = id.index();
        let c = Self::get_entity(self.circles2, idx, "Circle2Id")?;
        Ok(match self.circle2_spans[idx] {
            Some(b) => (
                [ScalarRef::Var(b), ScalarRef::Var(b + 1)],
                ScalarRef::Var(b + 2),
            ),
            None => (
                [ScalarRef::Const(c.center[0]), ScalarRef::Const(c.center[1])],
                ScalarRef::Const(c.radius),
            ),
        })
    }

    fn pt3(&self, id: Point3Id) -> Result<[ScalarRef; 3], ConstraintError> {
        let idx = id.index();
        let p = Self::get_entity(self.points3, idx, "Point3Id")?;
        Ok(match self.pt3_spans[idx] {
            Some(b) => [
                ScalarRef::Var(b),
                ScalarRef::Var(b + 1),
                ScalarRef::Var(b + 2),
            ],
            None => [
                ScalarRef::Const(p.x),
                ScalarRef::Const(p.y),
                ScalarRef::Const(p.z),
            ],
        })
    }

    fn plane3(&self, id: Plane3Id) -> Result<([ScalarRef; 3], ScalarRef), ConstraintError> {
        let idx = id.index();
        let h = Self::get_entity(self.plane3_const, idx, "Plane3Id")?;
        Ok(match self.plane3_spans[idx] {
            Some(b) => (
                [
                    ScalarRef::Var(b),
                    ScalarRef::Var(b + 1),
                    ScalarRef::Var(b + 2),
                ],
                ScalarRef::Var(b + 3),
            ),
            None => (
                [
                    ScalarRef::Const(h[0]),
                    ScalarRef::Const(h[1]),
                    ScalarRef::Const(h[2]),
                ],
                ScalarRef::Const(h[3]),
            ),
        })
    }

    fn entity_var_indices(&self, id: EntityId) -> Vec<usize> {
        match id {
            EntityId::Point2(p) => self.pt2_spans[p.index()]
                .map(|b| vec![b, b + 1])
                .unwrap_or_default(),
            EntityId::Line2(l) => self.line2_spans[l.index()]
                .map(|b| vec![b, b + 1, b + 2, b + 3])
                .unwrap_or_default(),
            EntityId::Circle2(c) => self.circle2_spans[c.index()]
                .map(|b| vec![b, b + 1, b + 2])
                .unwrap_or_default(),
            EntityId::Point3(p) => self.pt3_spans[p.index()]
                .map(|b| vec![b, b + 1, b + 2])
                .unwrap_or_default(),
            EntityId::Plane3(pl) => self.plane3_spans[pl.index()]
                .map(|b| vec![b, b + 1, b + 2, b + 3])
                .unwrap_or_default(),
        }
    }
}

fn compile_constraint_entry(
    entry: &ConstraintEntry,
    refs: &RefResolver<'_>,
    vars: &[f64],
    out: &mut Vec<CompiledEquation>,
) -> Result<(), ConstraintError> {
    let mut push = |kind: EquationKind| out.push(CompiledEquation::new(kind, vars));
    match entry.constraint {
        Constraint::Fixed(entity_id) => {
            let var_indices = refs.entity_var_indices(entity_id);
            if let Some(targets) = &entry.fixed_target {
                for (&var, &target) in var_indices.iter().zip(targets) {
                    push(EquationKind::FixedScalar { var, target });
                }
            }
        }
        Constraint::Coincident(r1, r2) => {
            let p1 = refs.pt_ref2(r1)?;
            let p2 = refs.pt_ref2(r2)?;
            push(EquationKind::LinearDiff { a: p1[0], b: p2[0] });
            push(EquationKind::LinearDiff { a: p1[1], b: p2[1] });
        }
        Constraint::Distance(r1, r2, d) => {
            let p1 = refs.pt_ref2(r1)?;
            let p2 = refs.pt_ref2(r2)?;
            push(EquationKind::DistanceSq2 {
                p1,
                p2,
                dist_sq: d * d,
            });
        }
        Constraint::Angle(id1, id2, theta) => {
            let l1 = refs.line2(id1)?;
            let l2 = refs.line2(id2)?;
            push(EquationKind::Angle2 {
                l1,
                l2,
                sin_theta: theta.sin(),
                cos_theta: theta.cos(),
            });
        }
        Constraint::Parallel(id1, id2) => {
            push(EquationKind::Parallel2 {
                l1: refs.line2(id1)?,
                l2: refs.line2(id2)?,
            });
        }
        Constraint::Perpendicular(id1, id2) => {
            push(EquationKind::Perpendicular2 {
                l1: refs.line2(id1)?,
                l2: refs.line2(id2)?,
            });
        }
        Constraint::Horizontal(id) => {
            let l = refs.line2(id)?;
            push(EquationKind::LinearDiff {
                a: l.1[1],
                b: l.0[1],
            });
        }
        Constraint::Vertical(id) => {
            let l = refs.line2(id)?;
            push(EquationKind::LinearDiff {
                a: l.1[0],
                b: l.0[0],
            });
        }
        Constraint::PointOnLine(r, lid) => {
            push(EquationKind::PointOnLine2 {
                p: refs.pt_ref2(r)?,
                l: refs.line2(lid)?,
            });
        }
        Constraint::PointOnCircle(r, cid) => {
            let p = refs.pt_ref2(r)?;
            let (c, rad) = refs.circle2(cid)?;
            push(EquationKind::PointOnCircle2 { p, c, r: rad });
        }
        Constraint::TangentLineCircle(lid, cid) => {
            let l = refs.line2(lid)?;
            let (c, rad) = refs.circle2(cid)?;
            push(EquationKind::TangentLineCircle2 { l, c, r: rad });
        }
        Constraint::EqualLength(id1, id2) => {
            push(EquationKind::EqualLength2 {
                l1: refs.line2(id1)?,
                l2: refs.line2(id2)?,
            });
        }
        Constraint::PointOnPlane(pid, plid) => {
            let p = refs.pt3(pid)?;
            let (n, d) = refs.plane3(plid)?;
            push(EquationKind::PointOnPlane3 { p, n, d });
        }
        Constraint::Coplanar(id1, id2, id3, id4) => {
            push(EquationKind::Coplanar3 {
                p1: refs.pt3(id1)?,
                p2: refs.pt3(id2)?,
                p3: refs.pt3(id3)?,
                p4: refs.pt3(id4)?,
            });
        }
        Constraint::Distance3D(id1, id2, d) => {
            push(EquationKind::DistanceSq3 {
                p1: refs.pt3(id1)?,
                p2: refs.pt3(id2)?,
                dist_sq: d * d,
            });
        }
        Constraint::ParallelPlanes(id1, id2) => {
            let (n1, _) = refs.plane3(id1)?;
            let (n2, _) = refs.plane3(id2)?;
            let drop_axis = choose_parallel_planes_drop_axis(n1, n2, vars, None);
            push(EquationKind::ParallelPlanesComp {
                n1,
                n2,
                slot: 0,
                drop_axis,
            });
            push(EquationKind::ParallelPlanesComp {
                n1,
                n2,
                slot: 1,
                drop_axis,
            });
        }
        Constraint::PerpendicularPlanes(id1, id2) => {
            let (n1, _) = refs.plane3(id1)?;
            let (n2, _) = refs.plane3(id2)?;
            push(EquationKind::PerpendicularPlanes3 { n1, n2 });
        }
    }
    Ok(())
}

struct SolverState<'a> {
    vars: &'a mut [f64],
    equations: &'a mut [CompiledEquation],
    is_radius_var: &'a [bool],
    guards: &'a [CompiledChiralityGuard2],
    options: &'a SolveOptions,
    dtype: DType,
}

struct LmBlock<'a> {
    equations: &'a [usize],
    vars_map: &'a [usize],
    use_direct_solve: bool,
}

fn solve_lm_block<R: Runtime<DType = DType>>(
    client: &R::Client,
    state: &mut SolverState<'_>,
    block: LmBlock<'_>,
) -> Result<usize, ConstraintError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let m_sub = block.equations.len();
    let n_sub = block.vars_map.len();
    let total_vars = state.vars.len();
    let mut active_mask = vec![false; total_vars];
    for &v in block.vars_map {
        active_mask[v] = true;
    }
    let active_guards: Vec<usize> = state
        .guards
        .iter()
        .enumerate()
        .filter_map(|(idx, g)| g.is_active_on(&active_mask).then_some(idx))
        .collect();

    let mut scratch = BlockEvalScratch::new(m_sub, n_sub, total_vars, block.vars_map);
    let mut vars_trial = vec![0.0_f64; total_vars];
    let mut r_trial = Vec::with_capacity(m_sub);
    let mut lambda = state.options.initial_damping;
    let mut nu = 2.0_f64;
    let mut iterations = 0usize;
    let mut rescued_zero_normal = false;

    for _ in 0..state.options.max_iterations {
        for &eq_idx in block.equations {
            state.equations[eq_idx].refresh_axes(state.vars, Some(&active_mask));
        }

        eval_block_residual_and_jacobian_into(
            state.equations,
            state.vars,
            block.equations,
            &mut scratch,
        );
        let r_norm = l2_norm(&scratch.r_vec);
        if !r_norm.is_finite() {
            return Err(ConstraintError::LinearSolveFailed(
                "non-finite residual during Levenberg-Marquardt iteration".to_string(),
            ));
        }
        if r_norm <= state.options.residual_tol {
            break;
        }

        if !rescued_zero_normal
            && is_zero_gradient(&scratch.r_vec, &scratch.j_flat, m_sub, n_sub)
            && try_rescue_zero_normal(state.equations, state.vars, &block, &active_mask)
        {
            rescued_zero_normal = true;
            lambda = state.options.initial_damping;
            nu = 2.0;
            continue;
        }

        let (delta, jtr_host) = solve_lm_step::<R>(
            client,
            &scratch,
            m_sub,
            lambda,
            state.dtype,
            block.use_direct_solve,
        )?;
        iterations += 1;

        if !delta.iter().all(|v| v.is_finite()) {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
            continue;
        }

        let step_norm = l2_norm(&delta);
        if step_norm <= state.options.step_tol {
            break;
        }

        let mut alpha = 1.0_f64;
        let mut step_accepted_guards = false;
        for _ in 0..16 {
            vars_trial.copy_from_slice(state.vars);
            let mut valid_trial = true;
            for (&global_col, &d) in block.vars_map.iter().zip(&delta) {
                let next_val = vars_trial[global_col] + alpha * d;
                if !next_val.is_finite() || (state.is_radius_var[global_col] && next_val <= 0.0) {
                    valid_trial = false;
                    break;
                }
                vars_trial[global_col] = next_val;
            }
            if valid_trial
                && active_guards
                    .iter()
                    .all(|&gi| state.guards[gi].is_satisfied(&vars_trial))
            {
                step_accepted_guards = true;
                break;
            }
            alpha *= 0.5;
        }

        if !step_accepted_guards {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
            continue;
        }

        eval_block_residual_into(state.equations, &vars_trial, block.equations, &mut r_trial);
        let r_trial_norm = l2_norm(&r_trial);
        let actual_red = 0.5 * (r_norm * r_norm - r_trial_norm * r_trial_norm);
        let pred_red = 0.5
            * alpha
            * delta
                .iter()
                .zip(&jtr_host)
                .map(|(&d, &g)| d * (alpha * lambda * d - (2.0 - alpha) * g))
                .sum::<f64>();

        let rho = if !r_trial_norm.is_finite() {
            -1.0
        } else if pred_red > 0.0 {
            actual_red / pred_red
        } else if actual_red > 0.0 {
            1.0
        } else {
            -1.0
        };

        if rho > 0.0 {
            state.vars.copy_from_slice(&vars_trial);
            if alpha == 1.0 {
                let t = 2.0 * rho - 1.0;
                let factor = (1.0 - t * t * t).max(1.0 / 3.0);
                lambda = (lambda * factor).max(MIN_DAMPING);
            }
            nu = 2.0;
        } else {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
        }
    }

    Ok(iterations)
}

fn solve_lm_step<R: Runtime<DType = DType>>(
    client: &R::Client,
    scratch: &BlockEvalScratch,
    m_sub: usize,
    lambda: f64,
    dtype: DType,
    use_direct_solve: bool,
) -> Result<(Vec<f64>, Vec<f64>), ConstraintError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let n_sub = scratch.n_sub;
    let device = client.device();
    let j_tensor = upload_float_tensor::<R>(&scratch.j_flat, &[m_sub, n_sub], dtype, device)?;
    let r_tensor = upload_float_tensor::<R>(&scratch.r_vec, &[m_sub, 1], dtype, device)?;
    let jt = j_tensor.transpose(0, 1)?.contiguous()?;
    let jtj = client.matmul(&jt, &j_tensor)?;
    let jtr = client.matmul(&jt, &r_tensor)?;
    let neg_jtr = client.mul_scalar(&jtr, -1.0)?;
    let eye = client.eye(n_sub, None, dtype)?;
    let damping = client.mul_scalar(&eye, lambda)?;
    let a_damped = client.add(&jtj, &damping)?;

    let solve_lstsq = || -> Result<Tensor<R>, ConstraintError> {
        Ok(client
            .lstsq_rcond(&a_damped, &neg_jtr, None)
            .map_err(|e| ConstraintError::LinearSolveFailed(e.to_string()))?
            .solution)
    };
    let delta_tensor = if use_direct_solve {
        match client.solve(&a_damped, &neg_jtr) {
            Ok(sol) => sol,
            Err(_) => solve_lstsq()?,
        }
    } else {
        solve_lstsq()?
    };

    let delta = download_float_vec(&delta_tensor, dtype)?;
    let jtr_host = download_float_vec(&jtr, dtype)?;
    Ok((delta, jtr_host))
}

fn is_zero_gradient(r_vec: &[f64], j_flat: &[f64], m_sub: usize, n_sub: usize) -> bool {
    let mut g_sq = 0.0;
    for col in 0..n_sub {
        let mut sum = 0.0;
        for (row, &rv) in r_vec.iter().enumerate().take(m_sub) {
            sum += j_flat[row * n_sub + col] * rv;
        }
        g_sq += sum * sum;
    }
    g_sq <= 1e-28
}

/// Rescues a `Plane3` normal collapsed to `[0, 0, 0]` by linearizing earlier clusters.
fn try_rescue_zero_normal(
    equations: &[CompiledEquation],
    vars: &mut [f64],
    block: &LmBlock<'_>,
    active_mask: &[bool],
) -> bool {
    let mut rescued = false;
    for &eq_idx in block.equations {
        if let Some(n_refs) = equations[eq_idx].is_unit_normal() {
            let nx = n_refs[0].eval(vars);
            let ny = n_refs[1].eval(vars);
            let nz = n_refs[2].eval(vars);
            if nx * nx + ny * ny + nz * nz < 1e-16 {
                for &s in n_refs.iter().rev() {
                    if let ScalarRef::Var(col) = s
                        && active_mask[col]
                    {
                        vars[col] = 1.0;
                        rescued = true;
                        break;
                    }
                }
            }
        }
    }
    rescued
}

fn eval_residual_subset(equations: &[CompiledEquation], vars: &[f64]) -> Vec<f64> {
    equations.iter().map(|eq| eq.eval_residual(vars)).collect()
}

struct BlockEvalScratch {
    n_sub: usize,
    r_vec: Vec<f64>,
    j_flat: Vec<f64>,
    global_to_local: Vec<Option<usize>>,
    row_buf: Vec<(usize, f64)>,
}

impl BlockEvalScratch {
    fn new(m_sub: usize, n_sub: usize, total_vars: usize, var_indices: &[usize]) -> Self {
        let mut global_to_local = vec![None; total_vars];
        for (local, &global) in var_indices.iter().enumerate() {
            global_to_local[global] = Some(local);
        }
        Self {
            n_sub,
            r_vec: Vec::with_capacity(m_sub),
            j_flat: vec![0.0_f64; m_sub * n_sub],
            global_to_local,
            row_buf: Vec::new(),
        }
    }
}

fn eval_block_residual_into(
    equations: &[CompiledEquation],
    vars: &[f64],
    eq_indices: &[usize],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.extend(
        eq_indices
            .iter()
            .map(|&idx| equations[idx].eval_residual(vars)),
    );
}

fn eval_block_residual_and_jacobian_into(
    equations: &[CompiledEquation],
    vars: &[f64],
    eq_indices: &[usize],
    scratch: &mut BlockEvalScratch,
) {
    scratch.r_vec.clear();
    scratch.j_flat.fill(0.0);
    for (local_row, &eq_idx) in eq_indices.iter().enumerate() {
        let res = equations[eq_idx].eval_into(vars, &mut scratch.row_buf);
        scratch.r_vec.push(res);
        let row_offset = local_row * scratch.n_sub;
        for &(global_col, coeff) in &scratch.row_buf {
            if let Some(local_col) = scratch.global_to_local[global_col] {
                scratch.j_flat[row_offset + local_col] += coeff;
            }
        }
    }
}

fn eval_block_residual_and_jacobian(
    equations: &[CompiledEquation],
    vars: &[f64],
    eq_indices: &[usize],
    var_indices: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let mut scratch =
        BlockEvalScratch::new(eq_indices.len(), var_indices.len(), vars.len(), var_indices);
    eval_block_residual_and_jacobian_into(equations, vars, eq_indices, &mut scratch);
    (scratch.r_vec, scratch.j_flat)
}

fn upload_float_tensor<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, ConstraintError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        _ => Err(ConstraintError::UnsupportedDType(dtype)),
    }
}

fn download_float_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    dtype: DType,
) -> Result<Vec<f64>, ConstraintError> {
    let contig = tensor.contiguous()?;
    match dtype {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        _ => Err(ConstraintError::UnsupportedDType(dtype)),
    }
}

fn validate_options(options: &SolveOptions) -> Result<(), ConstraintError> {
    if !options.residual_tol.is_finite() || options.residual_tol < 0.0 {
        return Err(ConstraintError::InvalidConstraint(
            "residual_tol must be finite and non-negative".to_string(),
        ));
    }
    if !options.step_tol.is_finite() || options.step_tol < 0.0 {
        return Err(ConstraintError::InvalidConstraint(
            "step_tol must be finite and non-negative".to_string(),
        ));
    }
    if !options.consistency_tol.is_finite() || options.consistency_tol < 0.0 {
        return Err(ConstraintError::InvalidConstraint(
            "consistency_tol must be finite and non-negative".to_string(),
        ));
    }
    if !options.initial_damping.is_finite() || options.initial_damping <= 0.0 {
        return Err(ConstraintError::InvalidConstraint(
            "initial_damping must be finite and positive".to_string(),
        ));
    }
    if let Some(rt) = options.rank_tol
        && (!rt.is_finite() || rt < 0.0)
    {
        return Err(ConstraintError::InvalidConstraint(
            "rank_tol must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn l2_norm(values: &[f64]) -> f64 {
    values.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn classify_status(
    m: usize,
    n: usize,
    rank: usize,
    residual_norm: f64,
    consistency_tol: f64,
) -> ConstraintStatus {
    if !residual_norm.is_finite() || residual_norm > consistency_tol {
        return ConstraintStatus::Inconsistent;
    }
    let redundant = m.saturating_sub(rank);
    let dof = n.saturating_sub(rank);
    if redundant > 0 {
        ConstraintStatus::OverConstrained { redundant }
    } else if dof > 0 {
        ConstraintStatus::UnderConstrained { dof }
    } else {
        ConstraintStatus::WellConstrained
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_4;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    use super::{ConstraintStatus, ConstraintSystem, SolveOptions};
    use crate::constraint::{ChiralityGuard2, Constraint};
    use crate::entity::{Circle2, Line2, Plane3, Point2, Point3, PointRef2};
    use crate::error::ConstraintError;

    fn cpu_client() -> CpuClient {
        let device = CpuDevice::new();
        CpuRuntime::default_client(&device)
    }

    fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        (dx * dx + dy * dy).sqrt()
    }

    fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[test]
    fn solve_2d_sss_triangle() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let mut sys = ConstraintSystem::new();
        let p0 = sys.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let p1 = sys.add_point2(Point2 {
            x: 3.0,
            y: 0.0,
            fixed: true,
        })?;
        let p2 = sys.add_point2(Point2 {
            x: 1.5,
            y: 2.0,
            fixed: false,
        })?;
        sys.add_constraint(Constraint::Distance(p0.into(), p2.into(), 4.0))?;
        sys.add_constraint(Constraint::Distance(p1.into(), p2.into(), 5.0))?;

        let res = sys.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert_eq!(res.dof, 0);
        assert_eq!(res.redundant, 0);
        assert!(res.residual_norm < 1e-10);
        let solved = sys.point2(p2)?;
        assert!(solved.x.abs() < 1e-10);
        assert!((solved.y - 4.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn solve_2d_constrained_rectangle() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let mut sys = ConstraintSystem::new();
        let origin = sys.add_point2(Point2 {
            x: 1.0,
            y: 2.0,
            fixed: true,
        })?;
        let l0 = sys.add_line2(Line2 {
            p1: [0.5, 1.5],
            p2: [5.5, 2.4],
            fixed: false,
        })?;
        let l1 = sys.add_line2(Line2 {
            p1: [5.2, 2.3],
            p2: [5.8, 4.9],
            fixed: false,
        })?;
        let l2 = sys.add_line2(Line2 {
            p1: [5.4, 5.1],
            p2: [0.8, 5.2],
            fixed: false,
        })?;
        let l3 = sys.add_line2(Line2 {
            p1: [0.9, 5.3],
            p2: [1.1, 1.9],
            fixed: false,
        })?;

        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineStart(l0),
            origin.into(),
        ))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineEnd(l0),
            PointRef2::LineStart(l1),
        ))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineEnd(l1),
            PointRef2::LineStart(l2),
        ))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineEnd(l2),
            PointRef2::LineStart(l3),
        ))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineEnd(l3),
            PointRef2::LineStart(l0),
        ))?;
        sys.add_constraint(Constraint::Horizontal(l0))?;
        sys.add_constraint(Constraint::Perpendicular(l0, l1))?;
        sys.add_constraint(Constraint::Horizontal(l2))?;
        sys.add_constraint(Constraint::Vertical(l3))?;
        sys.add_constraint(Constraint::Distance(
            PointRef2::LineStart(l0),
            PointRef2::LineEnd(l0),
            5.0,
        ))?;
        sys.add_constraint(Constraint::Distance(
            PointRef2::LineStart(l1),
            PointRef2::LineEnd(l1),
            3.0,
        ))?;

        let res = sys.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert!(res.residual_norm < 1e-10);
        let s0 = sys.line2(l0)?;
        let s2 = sys.line2(l2)?;
        assert!((s0.p1[0] - 1.0).abs() < 1e-9);
        assert!((s0.p1[1] - 2.0).abs() < 1e-9);
        assert!((s0.p2[0] - 6.0).abs() < 1e-9);
        assert!((s0.p2[1] - 2.0).abs() < 1e-9);
        assert!((s2.p1[0] - 6.0).abs() < 1e-9);
        assert!((s2.p1[1] - 5.0).abs() < 1e-9);
        assert!((s2.p2[0] - 1.0).abs() < 1e-9);
        assert!((s2.p2[1] - 5.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn solve_2d_circle_line_tangency_and_equal_length_angle() -> Result<(), ConstraintError> {
        let client = cpu_client();
        // Circle-line tangency + PointOnCircle + Fixed center X.
        let mut sys = ConstraintSystem::new();
        let line = sys.add_line2(Line2 {
            p1: [0.0, 0.0],
            p2: [10.0, 0.0],
            fixed: true,
        })?;
        let circle = sys.add_circle2(Circle2 {
            center: [3.2, 2.5],
            radius: 1.5,
            fixed: false,
        })?;
        let pt_on_circle = sys.add_point2(Point2 {
            x: 5.0,
            y: 2.0,
            fixed: true,
        })?;
        let x_anchor = sys.add_point2(Point2 {
            x: 3.0,
            y: 0.0,
            fixed: false,
        })?;
        let guide = sys.add_line2(Line2 {
            p1: [3.0, 0.0],
            p2: [3.2, 2.5],
            fixed: false,
        })?;
        sys.add_constraint(Constraint::Fixed(x_anchor.into()))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineStart(guide),
            x_anchor.into(),
        ))?;
        sys.add_constraint(Constraint::Coincident(
            PointRef2::LineEnd(guide),
            PointRef2::CircleCenter(circle),
        ))?;
        sys.add_constraint(Constraint::Vertical(guide))?;
        sys.add_constraint(Constraint::TangentLineCircle(line, circle))?;
        sys.add_constraint(Constraint::PointOnCircle(pt_on_circle.into(), circle))?;

        let res = sys.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert!(res.residual_norm < 1e-10);
        let c = sys.circle2(circle)?;
        // Circle tangent to y = 0 with center x = 3 and passing through (5, 2):
        // cy = r, (5 - 3)^2 + (2 - r)^2 = r^2 => 4 + 4 - 4r = 0 => r = 2, center = (3, 2).
        assert!((c.center[0] - 3.0).abs() < 1e-9);
        assert!((c.center[1] - 2.0).abs() < 1e-9);
        assert!((c.radius - 2.0).abs() < 1e-9);

        // Equal-length + Angle (45 deg) test.
        let mut sys2 = ConstraintSystem::new();
        let base = sys2.add_line2(Line2 {
            p1: [0.0, 0.0],
            p2: [4.0, 0.0],
            fixed: true,
        })?;
        let arm = sys2.add_line2(Line2 {
            p1: [0.2, 0.1],
            p2: [2.5, 3.1],
            fixed: false,
        })?;
        sys2.add_constraint(Constraint::Coincident(
            PointRef2::LineStart(arm),
            PointRef2::LineStart(base),
        ))?;
        sys2.add_constraint(Constraint::EqualLength(base, arm))?;
        sys2.add_constraint(Constraint::Angle(base, arm, FRAC_PI_4))?;

        let res2 = sys2.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res2.status, ConstraintStatus::WellConstrained);
        assert!(res2.residual_norm < 1e-10);
        let solved_arm = sys2.line2(arm)?;
        let expected = 4.0 * FRAC_PI_4.cos();
        assert!((solved_arm.p1[0]).abs() < 1e-9);
        assert!((solved_arm.p1[1]).abs() < 1e-9);
        assert!((solved_arm.p2[0] - expected).abs() < 1e-9);
        assert!((solved_arm.p2[1] - expected).abs() < 1e-9);
        assert!((dist2(solved_arm.p1, solved_arm.p2) - 4.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn solve_3d_point_on_plane_distance_and_coplanar() -> Result<(), ConstraintError> {
        let client = cpu_client();
        // Solve a free Plane3 through three fixed points (z = 2).
        let mut sys = ConstraintSystem::new();
        let a = sys.add_point3(Point3 {
            x: 1.0,
            y: 0.0,
            z: 2.0,
            fixed: true,
        })?;
        let b = sys.add_point3(Point3 {
            x: 0.0,
            y: 1.0,
            z: 2.0,
            fixed: true,
        })?;
        let c = sys.add_point3(Point3 {
            x: 0.0,
            y: 0.0,
            z: 2.0,
            fixed: true,
        })?;
        let plane = sys.add_plane3(Plane3 {
            origin: [3.0, -4.0, 0.5],
            normal: [0.3, -0.4, 0.86],
            fixed: false,
        })?;
        sys.add_constraint(Constraint::PointOnPlane(a, plane))?;
        sys.add_constraint(Constraint::PointOnPlane(b, plane))?;
        sys.add_constraint(Constraint::PointOnPlane(c, plane))?;

        // Free point q constrained coplanar with (0,0,0), (1,0,0), (0,1,0) (z = 0)
        // and distances to (0,0,0) = 5, (3,0,0) = 5.
        let o0 = sys.add_point3(Point3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            fixed: true,
        })?;
        let ox = sys.add_point3(Point3 {
            x: 3.0,
            y: 0.0,
            z: 0.0,
            fixed: true,
        })?;
        let oy = sys.add_point3(Point3 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            fixed: true,
        })?;
        let q = sys.add_point3(Point3 {
            x: 0.5,
            y: 3.5,
            z: 1.2,
            fixed: false,
        })?;
        sys.add_constraint(Constraint::Coplanar(o0, ox, oy, q))?;
        sys.add_constraint(Constraint::Distance3D(o0, q, 5.0))?;
        sys.add_constraint(Constraint::Distance3D(ox, q, 5.0))?;

        let res = sys.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert!(res.residual_norm < 1e-10);

        let pl = sys.plane3(plane)?;
        assert!(pl.normal[0].abs() < 1e-9);
        assert!(pl.normal[1].abs() < 1e-9);
        assert!((pl.normal[2].abs() - 1.0).abs() < 1e-9);
        // Orthogonal projection preserves origin x=3.0, y=-4.0 and projects z onto 2.0.
        assert!((pl.origin[0] - 3.0).abs() < 1e-9);
        assert!((pl.origin[1] + 4.0).abs() < 1e-9);
        assert!((pl.origin[2] - 2.0).abs() < 1e-9);

        let solved_q = sys.point3(q)?;
        assert!(solved_q.z.abs() < 1e-9);
        assert!((dist3([0.0, 0.0, 0.0], [solved_q.x, solved_q.y, solved_q.z]) - 5.0).abs() < 1e-9);
        assert!((dist3([3.0, 0.0, 0.0], [solved_q.x, solved_q.y, solved_q.z]) - 5.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn solve_3d_parallel_and_perpendicular_planes() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let mut sys = ConstraintSystem::new();
        let fixed_xy = sys.add_plane3(Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            fixed: true,
        })?;
        let fixed_yz = sys.add_plane3(Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            fixed: true,
        })?;
        // Start parallel_target at exact 90 degrees ([1, 0, 0]) to verify zero-normal rescue.
        let parallel_target = sys.add_plane3(Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            fixed: false,
        })?;
        let anchor_pt = sys.add_point3(Point3 {
            x: 1.0,
            y: 2.0,
            z: 5.0,
            fixed: true,
        })?;
        sys.add_constraint(Constraint::ParallelPlanes(fixed_xy, parallel_target))?;
        sys.add_constraint(Constraint::PointOnPlane(anchor_pt, parallel_target))?;

        // Also constrain a second free plane perpendicular to both fixed_xy and fixed_yz -> normal = +/- [0, 1, 0].
        let perp_target = sys.add_plane3(Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [0.2, 0.8, 0.5],
            fixed: false,
        })?;
        let pt_perp = sys.add_point3(Point3 {
            x: 0.0,
            y: 4.0,
            z: 0.0,
            fixed: true,
        })?;
        sys.add_constraint(Constraint::PerpendicularPlanes(fixed_xy, perp_target))?;
        sys.add_constraint(Constraint::PerpendicularPlanes(fixed_yz, perp_target))?;
        sys.add_constraint(Constraint::PointOnPlane(pt_perp, perp_target))?;

        let res = sys.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert!(res.residual_norm < 1e-10);

        let pl_par = sys.plane3(parallel_target)?;
        assert!(pl_par.normal[0].abs() < 1e-9);
        assert!(pl_par.normal[1].abs() < 1e-9);
        assert!((pl_par.normal[2].abs() - 1.0).abs() < 1e-9);
        assert!((pl_par.origin[2] - 5.0).abs() < 1e-9);

        let pl_perp = sys.plane3(perp_target)?;
        assert!(pl_perp.normal[0].abs() < 1e-9);
        assert!((pl_perp.normal[1].abs() - 1.0).abs() < 1e-9);
        assert!(pl_perp.normal[2].abs() < 1e-9);
        assert!((pl_perp.origin[1] - 4.0).abs() < 1e-9);

        // Both planes free: plane_a pinned to z = 1 via three points, plane_b parallel through (0, 0, 7).
        let mut sys_free = ConstraintSystem::new();
        let p_a = sys_free.add_point3(Point3 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
            fixed: true,
        })?;
        let p_b = sys_free.add_point3(Point3 {
            x: 1.0,
            y: 0.0,
            z: 1.0,
            fixed: true,
        })?;
        let p_c = sys_free.add_point3(Point3 {
            x: 0.0,
            y: 1.0,
            z: 1.0,
            fixed: true,
        })?;
        let p_d = sys_free.add_point3(Point3 {
            x: 0.0,
            y: 0.0,
            z: 7.0,
            fixed: true,
        })?;
        let plane_a = sys_free.add_plane3(Plane3 {
            origin: [0.0, 0.0, 0.0],
            normal: [0.2, -0.3, 0.9],
            fixed: false,
        })?;
        let plane_b = sys_free.add_plane3(Plane3 {
            origin: [2.0, -3.0, 4.0],
            normal: [0.6, 0.1, 0.7],
            fixed: false,
        })?;
        sys_free.add_constraint(Constraint::PointOnPlane(p_a, plane_a))?;
        sys_free.add_constraint(Constraint::PointOnPlane(p_b, plane_a))?;
        sys_free.add_constraint(Constraint::PointOnPlane(p_c, plane_a))?;
        sys_free.add_constraint(Constraint::ParallelPlanes(plane_a, plane_b))?;
        sys_free.add_constraint(Constraint::PointOnPlane(p_d, plane_b))?;

        let res_free =
            sys_free.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res_free.status, ConstraintStatus::WellConstrained);
        assert!(res_free.residual_norm < 1e-10);
        let solved_b = sys_free.plane3(plane_b)?;
        assert!(solved_b.normal[0].abs() < 1e-9);
        assert!(solved_b.normal[1].abs() < 1e-9);
        assert!((solved_b.normal[2].abs() - 1.0).abs() < 1e-9);
        assert!((solved_b.origin[2] - 7.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn validates_empty_systems_and_bad_constraints() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let mut empty = ConstraintSystem::new();
        let res_empty = empty.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res_empty.status, ConstraintStatus::WellConstrained);
        assert_eq!(res_empty.dof, 0);

        let pt = empty.add_point2(Point2 {
            x: 1.0,
            y: 2.0,
            fixed: false,
        })?;
        let res_unconstrained =
            empty.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(
            res_unconstrained.status,
            ConstraintStatus::UnderConstrained { dof: 2 }
        );

        assert!(matches!(
            empty.add_constraint(Constraint::Distance(pt.into(), pt.into(), -1.0)),
            Err(ConstraintError::InvalidConstraint(_))
        ));
        assert!(matches!(
            empty.add_constraint(Constraint::Distance(
                pt.into(),
                crate::entity::Point2Id(99).into(),
                1.0
            )),
            Err(ConstraintError::InvalidConstraint(_))
        ));
        assert!(matches!(
            empty.point2(crate::entity::Point2Id(99)),
            Err(ConstraintError::InvalidEntity(_))
        ));
        Ok(())
    }

    #[test]
    fn status_diagnostics_cover_under_over_inconsistent_and_fixed() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let opts = SolveOptions::default();

        // UnderConstrained { dof: 1 }
        let mut under = ConstraintSystem::new();
        let o = under.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let p = under.add_point2(Point2 {
            x: 3.0,
            y: 0.5,
            fixed: false,
        })?;
        under.add_constraint(Constraint::Distance(o.into(), p.into(), 5.0))?;
        let r_under = under.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(
            r_under.status,
            ConstraintStatus::UnderConstrained { dof: 1 }
        );
        assert_eq!(r_under.rank, 1);
        assert_eq!(r_under.dof, 1);
        assert_eq!(r_under.redundant, 0);
        assert!(r_under.residual_norm < 1e-10);

        // OverConstrained { redundant: 1 } (consistent)
        let mut over = ConstraintSystem::new();
        let o = over.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let x_ref = over.add_point2(Point2 {
            x: 3.0,
            y: 0.0,
            fixed: true,
        })?;
        let p = over.add_point2(Point2 {
            x: 1.0,
            y: 2.0,
            fixed: false,
        })?;
        over.add_constraint(Constraint::Distance(o.into(), p.into(), 5.0))?;
        over.add_constraint(Constraint::Distance(x_ref.into(), p.into(), 4.0))?;
        // Redundant distance to (0, 4):
        let y_ref = over.add_point2(Point2 {
            x: 0.0,
            y: 4.0,
            fixed: true,
        })?;
        over.add_constraint(Constraint::Distance(y_ref.into(), p.into(), 3.0))?;
        let r_over = over.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(
            r_over.status,
            ConstraintStatus::OverConstrained { redundant: 1 }
        );
        assert_eq!(r_over.rank, 2);
        assert_eq!(r_over.redundant, 1);
        assert!(r_over.residual_norm < 1e-10);

        // Inconsistent
        let mut bad = ConstraintSystem::new();
        let a = bad.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let b = bad.add_point2(Point2 {
            x: 10.0,
            y: 0.0,
            fixed: true,
        })?;
        let c = bad.add_point2(Point2 {
            x: 5.0,
            y: 1.0,
            fixed: false,
        })?;
        bad.add_constraint(Constraint::Distance(a.into(), c.into(), 2.0))?;
        bad.add_constraint(Constraint::Distance(b.into(), c.into(), 2.0))?;
        let r_bad = bad.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(r_bad.status, ConstraintStatus::Inconsistent);
        assert!(r_bad.residual_norm > opts.consistency_tol);

        // All fixed (n == 0): consistent -> OverConstrained { redundant: m }, inconsistent -> Inconsistent.
        let mut all_fixed = ConstraintSystem::new();
        let f1 = all_fixed.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let f2 = all_fixed.add_point2(Point2 {
            x: 3.0,
            y: 4.0,
            fixed: true,
        })?;
        all_fixed.add_constraint(Constraint::Distance(f1.into(), f2.into(), 5.0))?;
        let r_fixed_ok = all_fixed.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(
            r_fixed_ok.status,
            ConstraintStatus::OverConstrained { redundant: 1 }
        );

        all_fixed.add_constraint(Constraint::Distance(f1.into(), f2.into(), 6.0))?;
        let r_fixed_bad = all_fixed.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(r_fixed_bad.status, ConstraintStatus::Inconsistent);
        Ok(())
    }

    #[test]
    fn multi_dtype_f32_and_f64_solve_and_reject_i32() -> Result<(), ConstraintError> {
        let client = cpu_client();
        let build = || -> Result<(ConstraintSystem, crate::entity::Point2Id), ConstraintError> {
            let mut sys = ConstraintSystem::new();
            let p0 = sys.add_point2(Point2 {
                x: 0.0,
                y: 0.0,
                fixed: true,
            })?;
            let p1 = sys.add_point2(Point2 {
                x: 6.0,
                y: 0.0,
                fixed: true,
            })?;
            let p2 = sys.add_point2(Point2 {
                x: 2.0,
                y: 3.0,
                fixed: false,
            })?;
            sys.add_constraint(Constraint::Distance(p0.into(), p2.into(), 5.0))?;
            sys.add_constraint(Constraint::Distance(p1.into(), p2.into(), 5.0))?;
            Ok((sys, p2))
        };

        let (mut sys64, p64_id) = build()?;
        let res64 = sys64.solve::<CpuRuntime>(&client, DType::F64, &SolveOptions::default())?;
        assert_eq!(res64.status, ConstraintStatus::WellConstrained);
        let p64 = sys64.point2(p64_id)?;
        assert!((p64.x - 3.0).abs() < 1e-10);
        assert!((p64.y - 4.0).abs() < 1e-10);

        let (mut sys32, p32_id) = build()?;
        let res32 = sys32.solve::<CpuRuntime>(&client, DType::F32, &SolveOptions::default())?;
        assert_eq!(res32.status, ConstraintStatus::WellConstrained);
        let p32 = sys32.point2(p32_id)?;
        assert!((p32.x - 3.0).abs() < 1e-5);
        assert!((p32.y - 4.0).abs() < 1e-5);

        let (mut sys_bad, _) = build()?;
        let err = sys_bad.solve::<CpuRuntime>(&client, DType::I32, &SolveOptions::default());
        assert!(matches!(
            err,
            Err(ConstraintError::UnsupportedDType(DType::I32))
        ));
        Ok(())
    }

    fn triangle_double_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }

    fn polygon_signed_area(pts: &[[f64; 2]]) -> f64 {
        let Some(&p0) = pts.first() else {
            return 0.0;
        };
        let n = pts.len();
        let mut double_area = 0.0_f64;
        for (i, &cur) in pts.iter().enumerate() {
            let next = pts[(i + 1) % n];
            double_area +=
                (cur[0] - p0[0]) * (next[1] - p0[1]) - (cur[1] - p0[1]) * (next[0] - p0[0]);
        }
        0.5 * double_area
    }

    #[test]
    fn chirality_guard_triangle_prevents_quadrant_flip_under_aggressive_drag()
    -> Result<(), ConstraintError> {
        let client = cpu_client();
        let opts = SolveOptions::default();

        let build_dragged_triangle =
            || -> Result<(ConstraintSystem, [crate::entity::Point2Id; 3]), ConstraintError> {
                let mut sys = ConstraintSystem::new();
                let p0 = sys.add_point2(Point2 {
                    x: 0.0,
                    y: 0.0,
                    fixed: true,
                })?;
                let p1 = sys.add_point2(Point2 {
                    x: 10.0,
                    y: 0.0,
                    fixed: true,
                })?;
                let p2 = sys.add_point2(Point2 {
                    x: 5.0,
                    y: 3.0,
                    fixed: false,
                })?;
                let drag_target = sys.add_point2(Point2 {
                    x: 3.6,
                    y: -6.0,
                    fixed: true,
                })?;
                sys.add_constraint(Constraint::Distance(p0.into(), p2.into(), 6.0))?;
                sys.add_constraint(Constraint::Distance(p1.into(), p2.into(), 8.0))?;
                sys.add_constraint(Constraint::Distance(p2.into(), drag_target.into(), 0.0))?;
                Ok((sys, [p0, p1, p2]))
            };

        // Without guard, aggressive target drag across baseline flips p2 into the negative branch.
        let (mut unguarded, [_, _, p2_u]) = build_dragged_triangle()?;
        let _ = unguarded.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert!(unguarded.point2(p2_u)?.y < 0.0);

        // With Triangle chirality guard, p2 stays strictly on its initial CCW orientation branch.
        let (mut guarded, [p0, p1, p2]) = build_dragged_triangle()?;
        guarded.add_chirality_guard2(ChiralityGuard2::Triangle {
            a: p0.into(),
            b: p1.into(),
            c: p2.into(),
            min_double_area: 4.0,
        })?;
        let _ = guarded.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        let solved_p2 = guarded.point2(p2)?;
        let da = triangle_double_area([0.0, 0.0], [10.0, 0.0], [solved_p2.x, solved_p2.y]);
        assert!(solved_p2.y > 0.0);
        assert!(da >= 4.0 - 1e-12);

        // Clearing guards restores unguarded behavior.
        guarded.clear_chirality_guards();
        let _ = guarded.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert!(guarded.point2(p2)?.y < 0.0);

        // Well-constrained near-baseline triangle converges cleanly to the positive branch.
        let mut well = ConstraintSystem::new();
        let a = well.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let b = well.add_point2(Point2 {
            x: 10.0,
            y: 0.0,
            fixed: true,
        })?;
        let c = well.add_point2(Point2 {
            x: 3.6,
            y: 0.2,
            fixed: false,
        })?;
        well.add_constraint(Constraint::Distance(a.into(), c.into(), 6.0))?;
        well.add_constraint(Constraint::Distance(b.into(), c.into(), 8.0))?;
        well.add_chirality_guard2(ChiralityGuard2::Triangle {
            a: a.into(),
            b: b.into(),
            c: c.into(),
            min_double_area: 1.0,
        })?;
        let res = well.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert_eq!(res.status, ConstraintStatus::WellConstrained);
        assert!(res.residual_norm < 1e-10);
        let sc = well.point2(c)?;
        assert!((sc.x - 3.6).abs() < 1e-9);
        assert!((sc.y - 4.8).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn chirality_guard_polygon_loop_prevents_quadrilateral_inversion() -> Result<(), ConstraintError>
    {
        let client = cpu_client();
        let opts = SolveOptions::default();

        let build_dragged_quad =
            || -> Result<(ConstraintSystem, [crate::entity::Point2Id; 4]), ConstraintError> {
                let mut sys = ConstraintSystem::new();
                let p0 = sys.add_point2(Point2 {
                    x: 0.0,
                    y: 0.0,
                    fixed: true,
                })?;
                let p1 = sys.add_point2(Point2 {
                    x: 10.0,
                    y: 0.0,
                    fixed: true,
                })?;
                let p2 = sys.add_point2(Point2 {
                    x: 8.0,
                    y: 5.0,
                    fixed: false,
                })?;
                let p3 = sys.add_point2(Point2 {
                    x: 2.0,
                    y: 5.0,
                    fixed: false,
                })?;
                let drag2 = sys.add_point2(Point2 {
                    x: 8.0,
                    y: -7.0,
                    fixed: true,
                })?;
                let drag3 = sys.add_point2(Point2 {
                    x: 2.0,
                    y: -7.0,
                    fixed: true,
                })?;
                sys.add_constraint(Constraint::Distance(p1.into(), p2.into(), 6.0))?;
                sys.add_constraint(Constraint::Distance(p2.into(), p3.into(), 8.0))?;
                sys.add_constraint(Constraint::Distance(p3.into(), p0.into(), 6.0))?;
                sys.add_constraint(Constraint::Distance(p2.into(), drag2.into(), 0.0))?;
                sys.add_constraint(Constraint::Distance(p3.into(), drag3.into(), 0.0))?;
                Ok((sys, [p0, p1, p2, p3]))
            };

        let quad_area = |sys: &ConstraintSystem,
                         ids: [crate::entity::Point2Id; 4]|
         -> Result<f64, ConstraintError> {
            let mut pts = Vec::with_capacity(4);
            for id in ids {
                let p = sys.point2(id)?;
                pts.push([p.x, p.y]);
            }
            Ok(polygon_signed_area(&pts))
        };

        let (mut unguarded, ids_u) = build_dragged_quad()?;
        let _ = unguarded.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert!(quad_area(&unguarded, ids_u)? < 0.0);

        let (mut guarded, ids) = build_dragged_quad()?;
        guarded.add_chirality_guard2(ChiralityGuard2::PolygonLoop {
            vertices: ids.iter().map(|&id| id.into()).collect(),
            min_area: 4.0,
        })?;
        let _ = guarded.solve::<CpuRuntime>(&client, DType::F64, &opts)?;
        assert!(quad_area(&guarded, ids)? >= 4.0 - 1e-12);
        Ok(())
    }

    #[test]
    fn chirality_guard_rejects_degenerate_initial_state_and_bad_inputs()
    -> Result<(), ConstraintError> {
        let client = cpu_client();
        let opts = SolveOptions::default();

        let mut sys = ConstraintSystem::new();
        let a = sys.add_point2(Point2 {
            x: 0.0,
            y: 0.0,
            fixed: true,
        })?;
        let b = sys.add_point2(Point2 {
            x: 5.0,
            y: 0.0,
            fixed: true,
        })?;
        let c = sys.add_point2(Point2 {
            x: 10.0,
            y: 0.0,
            fixed: false,
        })?;

        // Invalid guard registration checks.
        assert!(matches!(
            sys.add_chirality_guard2(ChiralityGuard2::Triangle {
                a: crate::entity::Point2Id(99).into(),
                b: b.into(),
                c: c.into(),
                min_double_area: 1e-3,
            }),
            Err(ConstraintError::InvalidConstraint(_))
        ));
        assert!(matches!(
            sys.add_chirality_guard2(ChiralityGuard2::Triangle {
                a: a.into(),
                b: b.into(),
                c: c.into(),
                min_double_area: -1.0,
            }),
            Err(ConstraintError::InvalidConstraint(_))
        ));
        assert!(matches!(
            sys.add_chirality_guard2(ChiralityGuard2::PolygonLoop {
                vertices: vec![a.into(), b.into()],
                min_area: 1.0,
            }),
            Err(ConstraintError::InvalidConstraint(_))
        ));

        // Collinear initial triangle must fail compile/solve with InvalidConstraint.
        sys.add_chirality_guard2(ChiralityGuard2::Triangle {
            a: a.into(),
            b: b.into(),
            c: c.into(),
            min_double_area: 1e-3,
        })?;
        assert!(matches!(
            sys.solve::<CpuRuntime>(&client, DType::F64, &opts),
            Err(ConstraintError::InvalidConstraint(_))
        ));

        sys.clear_chirality_guards();
        sys.add_chirality_guard2(ChiralityGuard2::Triangle {
            a: a.into(),
            b: b.into(),
            c: c.into(),
            min_double_area: 0.0,
        })?;
        assert!(matches!(
            sys.solve::<CpuRuntime>(&client, DType::F64, &opts),
            Err(ConstraintError::InvalidConstraint(_))
        ));
        Ok(())
    }
}
