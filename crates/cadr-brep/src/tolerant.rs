//! Explicit vertex-edge-face tolerant B-Rep envelopes, inspection, and validation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::arena::{CoEdgeId, EdgeId, FaceId, SolidId, VertexId};
use crate::error::BrepError;
use crate::surface::{Curve, Curve2d, check_finite3, norm3, sub3};
use crate::topology::{BrepModel, Edge, Vertex};

/// Default geometric exactness floor (`1e-9`) applied when no looser tolerance is stored.
pub const DEFAULT_EXACT_TOL: f64 = 1e-9;

/// Default maximum sewing gap tolerance (`0.05`).
pub const DEFAULT_SEWING_MAX_TOL: f64 = 0.05;

pub(crate) const EDGE_SAMPLE_COUNT: usize = 17;
const DOMAIN_CLAMP_EPS: f64 = 1e-12;

/// Structured tolerance hierarchy or geometric deviation violation on a B-Rep solid.
#[derive(Debug, Clone, PartialEq)]
pub enum ToleranceViolation {
    /// Vertex tolerance is strictly smaller than an incident edge tolerance (`vertex_tol < edge_tol`).
    VertexEdgeHierarchy {
        /// Incident vertex handle.
        vertex: VertexId,
        /// Stored or default tolerance on `vertex`.
        vertex_tol: f64,
        /// Incident edge handle.
        edge: EdgeId,
        /// Stored or default tolerance on `edge`.
        edge_tol: f64,
    },
    /// Edge tolerance is strictly smaller than an adjacent face tolerance (`edge_tol < face_tol`).
    EdgeFaceHierarchy {
        /// Boundary edge handle.
        edge: EdgeId,
        /// Stored or default tolerance on `edge`.
        edge_tol: f64,
        /// Adjacent face handle.
        face: FaceId,
        /// Stored or default tolerance on `face`.
        face_tol: f64,
    },
    /// Distance from an edge curve endpoint to its topological vertex exceeds `vertex_tol`.
    VertexEdgeGap {
        /// Vertex handle at the edge endpoint.
        vertex: VertexId,
        /// Edge handle whose curve endpoint deviates from `vertex`.
        edge: EdgeId,
        /// `true` for `t_range.0` (`edge.start`); `false` for `t_range.1` (`edge.end`).
        is_start: bool,
        /// Measured 3D distance between vertex position and evaluated curve endpoint.
        gap: f64,
        /// Vertex tolerance threshold that `gap` exceeded.
        tolerance: f64,
    },
    /// Distance from a vertex position to an incident face surface exceeds `vertex_tol`.
    VertexSurfaceGap {
        /// Vertex handle lying off `face`.
        vertex: VertexId,
        /// Incident face handle.
        face: FaceId,
        /// Measured 3D distance from vertex position to closest point on `face.surface`.
        gap: f64,
        /// Vertex tolerance threshold that `gap` exceeded.
        tolerance: f64,
    },
    /// Maximum sampled 3D gap between an edge curve and an adjacent face surface exceeds `edge_tol`.
    EdgeSurfaceGap {
        /// Boundary edge handle.
        edge: EdgeId,
        /// Adjacent face handle.
        face: FaceId,
        /// Maximum sampled 3D deviation across 17 points along `edge`.
        max_gap: f64,
        /// Edge tolerance threshold that `max_gap` exceeded.
        tolerance: f64,
    },
    /// Maximum sampled 3D deviation between `surface(pcurve(t))` and `curve(t)` exceeds `edge_tol`.
    PcurveDeviation {
        /// CoEdge handle owning the out-of-sync 2D parameter-space curve.
        coedge: CoEdgeId,
        /// Underlying 3D edge handle.
        edge: EdgeId,
        /// Owning face handle.
        face: FaceId,
        /// Maximum sampled 3D deviation across 17 points along `coedge`.
        max_deviation: f64,
        /// Edge tolerance threshold that `max_deviation` exceeded.
        tolerance: f64,
    },
}

impl fmt::Display for ToleranceViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VertexEdgeHierarchy {
                vertex,
                vertex_tol,
                edge,
                edge_tol,
            } => write!(
                f,
                "vertex {vertex:?} tol {vertex_tol:.3e} < incident edge {edge:?} tol {edge_tol:.3e}"
            ),
            Self::EdgeFaceHierarchy {
                edge,
                edge_tol,
                face,
                face_tol,
            } => write!(
                f,
                "edge {edge:?} tol {edge_tol:.3e} < adjacent face {face:?} tol {face_tol:.3e}"
            ),
            Self::VertexEdgeGap {
                vertex,
                edge,
                is_start,
                gap,
                tolerance,
            } => write!(
                f,
                "vertex {vertex:?} to edge {edge:?} ({}) gap {gap:.3e} > tol {tolerance:.3e}",
                if *is_start { "start" } else { "end" }
            ),
            Self::VertexSurfaceGap {
                vertex,
                face,
                gap,
                tolerance,
            } => write!(
                f,
                "vertex {vertex:?} to face {face:?} gap {gap:.3e} > tol {tolerance:.3e}"
            ),
            Self::EdgeSurfaceGap {
                edge,
                face,
                max_gap,
                tolerance,
            } => write!(
                f,
                "edge {edge:?} to face {face:?} max gap {max_gap:.3e} > tol {tolerance:.3e}"
            ),
            Self::PcurveDeviation {
                coedge,
                edge,
                face,
                max_deviation,
                tolerance,
            } => write!(
                f,
                "coedge {coedge:?} (edge {edge:?}, face {face:?}) pcurve deviation {max_deviation:.3e} > tol {tolerance:.3e}"
            ),
        }
    }
}

/// Summary report of entity tolerance envelopes and geometric conformance checks.
#[derive(Debug, Clone, PartialEq)]
pub struct ToleranceReport {
    /// Maximum vertex tolerance across the inspected entity set.
    pub max_vertex_tol: f64,
    /// Maximum edge tolerance across the inspected entity set.
    pub max_edge_tol: f64,
    /// Maximum face tolerance across the inspected entity set.
    pub max_face_tol: f64,
    /// Maximum 3D distance between any edge endpoint and its bounding topological vertex.
    pub max_vertex_edge_deviation: f64,
    /// Maximum 3D distance between sampled edge points and adjacent face surfaces.
    pub max_edge_surface_deviation: f64,
    /// Maximum 3D distance between `surface(pcurve(t))` and `curve(t)` along coedges with pcurves.
    pub max_pcurve_deviation: f64,
    /// Count of vertices with tolerance strictly greater than [`DEFAULT_EXACT_TOL`].
    pub tolerant_vertex_count: usize,
    /// Count of edges with tolerance strictly greater than [`DEFAULT_EXACT_TOL`].
    pub tolerant_edge_count: usize,
    /// Count of faces with tolerance strictly greater than [`DEFAULT_EXACT_TOL`].
    pub tolerant_face_count: usize,
    /// `true` when all entities are exact (`<= DEFAULT_EXACT_TOL`) and `violations` is empty.
    pub is_exact: bool,
    /// Deterministic ordered list of tolerance hierarchy and geometric deviation violations.
    pub violations: Vec<ToleranceViolation>,
}

pub(crate) fn clamp_curve_param(curve: &Curve, t: f64) -> f64 {
    match curve {
        Curve::Nurbs(nc) => {
            let (tmin, tmax) = nc.domain();
            if t >= tmin - DOMAIN_CLAMP_EPS && t <= tmax + DOMAIN_CLAMP_EPS {
                t.clamp(tmin, tmax)
            } else {
                t
            }
        }
        Curve::Line { .. } | Curve::Circle { .. } | Curve::Ellipse { .. } => t,
    }
}

pub(crate) fn clamp_curve2d_param(curve: &Curve2d, t: f64) -> f64 {
    match curve {
        Curve2d::Nurbs(nc) => {
            let (tmin, tmax) = nc.domain();
            if t >= tmin - DOMAIN_CLAMP_EPS && t <= tmax + DOMAIN_CLAMP_EPS {
                t.clamp(tmin, tmax)
            } else {
                t
            }
        }
        Curve2d::Line { .. } | Curve2d::Circle { .. } => t,
    }
}

pub(crate) fn validate_and_clamp_tolerance(tol: f64, label: &str) -> Result<f64, BrepError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::ToleranceViolation(format!(
            "{label} tolerance must be finite and strictly positive, got {tol}"
        )));
    }
    Ok(tol.max(DEFAULT_EXACT_TOL))
}

#[inline]
fn sparse_tolerance<K: Ord>(map: &BTreeMap<K, f64>, id: K) -> f64 {
    map.get(&id)
        .copied()
        .unwrap_or(DEFAULT_EXACT_TOL)
        .max(DEFAULT_EXACT_TOL)
}

fn set_sparse_tolerance<K: Ord>(
    map: &mut BTreeMap<K, f64>,
    id: K,
    tol: f64,
    label: &str,
) -> Result<(), BrepError> {
    let clamped = validate_and_clamp_tolerance(tol, label)?;
    if clamped <= DEFAULT_EXACT_TOL {
        map.remove(&id);
    } else {
        map.insert(id, clamped);
    }
    Ok(())
}

impl BrepModel {
    /// Returns the explicit tolerance of `vertex`, or [`DEFAULT_EXACT_TOL`] if exact.
    #[inline]
    pub fn vertex_tolerance(&self, vertex: VertexId) -> f64 {
        sparse_tolerance(&self.vertex_tolerances, vertex)
    }

    /// Sets the tolerance of `vertex`, rejecting non-finite or `<= 0.0` values and clamping floor to [`DEFAULT_EXACT_TOL`].
    pub fn set_vertex_tolerance(&mut self, vertex: VertexId, tol: f64) -> Result<(), BrepError> {
        if !self.vertices.contains(vertex) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing vertex {vertex:?} in set_vertex_tolerance"
            )));
        }
        set_sparse_tolerance(&mut self.vertex_tolerances, vertex, tol, "vertex")
    }

    /// Returns the explicit tolerance of `edge`, or [`DEFAULT_EXACT_TOL`] if exact.
    #[inline]
    pub fn edge_tolerance(&self, edge: EdgeId) -> f64 {
        sparse_tolerance(&self.edge_tolerances, edge)
    }

    /// Sets the tolerance of `edge`, rejecting non-finite or `<= 0.0` values and clamping floor to [`DEFAULT_EXACT_TOL`].
    pub fn set_edge_tolerance(&mut self, edge: EdgeId, tol: f64) -> Result<(), BrepError> {
        if !self.edges.contains(edge) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing edge {edge:?} in set_edge_tolerance"
            )));
        }
        set_sparse_tolerance(&mut self.edge_tolerances, edge, tol, "edge")
    }

    /// Returns the explicit tolerance of `face`, or [`DEFAULT_EXACT_TOL`] if exact.
    #[inline]
    pub fn face_tolerance(&self, face: FaceId) -> f64 {
        sparse_tolerance(&self.face_tolerances, face)
    }

    /// Sets the tolerance of `face`, rejecting non-finite or `<= 0.0` values and clamping floor to [`DEFAULT_EXACT_TOL`].
    pub fn set_face_tolerance(&mut self, face: FaceId, tol: f64) -> Result<(), BrepError> {
        if !self.faces.contains(face) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing face {face:?} in set_face_tolerance"
            )));
        }
        set_sparse_tolerance(&mut self.face_tolerances, face, tol, "face")
    }

    /// Inserts a vertex at `point` with explicit tolerance `tol` (clamped to [`DEFAULT_EXACT_TOL`]).
    ///
    /// Vertices with `tol <= DEFAULT_EXACT_TOL` receive exact rational coordinates via [`BrepModel::add_vertex`];
    /// looser tolerant vertices leave `exact: None` and record `tol` in the sparse tolerance table.
    pub fn add_vertex_with_tolerance(
        &mut self,
        point: [f64; 3],
        tol: f64,
    ) -> Result<VertexId, BrepError> {
        check_finite3(point, "vertex position")?;
        let clamped = validate_and_clamp_tolerance(tol, "vertex")?;
        if clamped <= DEFAULT_EXACT_TOL {
            return self.add_vertex(point);
        }
        let id = self.vertices.insert(Vertex { point, exact: None });
        self.vertex_tolerances.insert(id, clamped);
        Ok(id)
    }

    /// Inserts an edge from `start` to `end` along `curve` over `t_range` with explicit tolerance `tol`.
    pub fn add_edge_with_tolerance(
        &mut self,
        start: VertexId,
        end: VertexId,
        curve: Curve,
        t_range: (f64, f64),
        tol: f64,
    ) -> Result<EdgeId, BrepError> {
        if !self.vertices.contains(start) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing start vertex {start:?} in add_edge_with_tolerance"
            )));
        }
        if !self.vertices.contains(end) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing end vertex {end:?} in add_edge_with_tolerance"
            )));
        }
        if !t_range.0.is_finite() || !t_range.1.is_finite() || t_range.0 >= t_range.1 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge t_range must be finite with t0 < t1, got {t_range:?}"
            )));
        }
        let clamped = validate_and_clamp_tolerance(tol, "edge")?;
        let _ = curve.try_eval(clamp_curve_param(&curve, t_range.0))?;
        let _ = curve.try_eval(clamp_curve_param(&curve, t_range.1))?;
        let id = self.edges.insert(Edge {
            start,
            end,
            curve,
            t_range,
            radial_head: None,
        });
        if clamped > DEFAULT_EXACT_TOL {
            self.edge_tolerances.insert(id, clamped);
        }
        Ok(id)
    }

    /// Inspects the vertex-edge-face tolerance hierarchy and 17-point geometric deviations across `solid`.
    pub fn inspect_tolerances(&self, solid: SolidId) -> Result<ToleranceReport, BrepError> {
        let sol = self
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid:?}")))?;
        let mut seen_shells = BTreeSet::new();
        let mut seen_faces = BTreeSet::new();
        let mut faces = Vec::new();
        for sid in std::iter::once(sol.outer_shell).chain(sol.inner_shells.iter().copied()) {
            if !seen_shells.insert(sid) {
                return Err(BrepError::DegenerateTopology(format!(
                    "duplicate shell {sid:?} in solid {solid:?}"
                )));
            }
            let sh = self
                .shells
                .get(sid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
            if sh.solid != solid {
                return Err(BrepError::DegenerateTopology(format!(
                    "shell {sid:?} belongs to {:?}, expected {solid:?}",
                    sh.solid
                )));
            }
            if sh.faces.is_empty() {
                return Err(BrepError::OpenShell(format!("shell {sid:?} has no faces")));
            }
            for &fid in &sh.faces {
                if !seen_faces.insert(fid) {
                    return Err(BrepError::DegenerateTopology(format!(
                        "duplicate face {fid:?} in solid {solid:?}"
                    )));
                }
                faces.push(fid);
            }
        }
        self.inspect_faces_tolerances(&faces)
    }

    /// Inspects tolerances on `solid` and returns [`BrepError::ToleranceViolation`] if any violation exists.
    pub fn validate_tolerances(&self, solid: SolidId) -> Result<ToleranceReport, BrepError> {
        let report = self.inspect_tolerances(solid)?;
        if let Some(first) = report.violations.first() {
            return Err(BrepError::ToleranceViolation(format!(
                "solid {solid:?} failed tolerance validation ({} violation(s)): {first}",
                report.violations.len()
            )));
        }
        Ok(report)
    }

    pub(crate) fn inspect_faces_tolerances(
        &self,
        faces: &[FaceId],
    ) -> Result<ToleranceReport, BrepError> {
        let mut solid_faces = BTreeSet::new();
        for &fid in faces {
            if !self.faces.contains(fid) {
                return Err(BrepError::InvalidEntityId(format!("missing face {fid:?}")));
            }
            solid_faces.insert(fid);
        }

        let mut solid_edges = BTreeSet::new();
        let mut solid_vertices = BTreeSet::new();
        let mut vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();
        let mut edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
        let mut coedges_list: Vec<(FaceId, CoEdgeId)> = Vec::new();

        for &fid in &solid_faces {
            let face = self
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in self.loop_coedges(lid)? {
                    let ce = self.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    let e = self.edges.get(ce.edge).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                    })?;
                    solid_edges.insert(ce.edge);
                    solid_vertices.insert(e.start);
                    solid_vertices.insert(e.end);
                    edge_faces.entry(ce.edge).or_default().insert(fid);
                    vertex_faces.entry(e.start).or_default().insert(fid);
                    vertex_faces.entry(e.end).or_default().insert(fid);
                    coedges_list.push((fid, ce_id));
                }
            }
        }

        let mut max_vertex_tol = 0.0_f64;
        let mut tolerant_vertex_count = 0usize;
        for &vid in &solid_vertices {
            let vt = self.vertex_tolerance(vid);
            max_vertex_tol = max_vertex_tol.max(vt);
            if vt > DEFAULT_EXACT_TOL {
                tolerant_vertex_count += 1;
            }
        }

        let mut max_edge_tol = 0.0_f64;
        let mut tolerant_edge_count = 0usize;
        for &eid in &solid_edges {
            let et = self.edge_tolerance(eid);
            max_edge_tol = max_edge_tol.max(et);
            if et > DEFAULT_EXACT_TOL {
                tolerant_edge_count += 1;
            }
        }

        let mut max_face_tol = 0.0_f64;
        let mut tolerant_face_count = 0usize;
        for &fid in &solid_faces {
            let ft = self.face_tolerance(fid);
            max_face_tol = max_face_tol.max(ft);
            if ft > DEFAULT_EXACT_TOL {
                tolerant_face_count += 1;
            }
        }

        let mut violations = Vec::new();
        let mut max_vertex_edge_deviation = 0.0_f64;
        let mut max_edge_surface_deviation = 0.0_f64;
        let mut max_pcurve_deviation = 0.0_f64;

        // 1. Vertex-edge-face tolerance hierarchy + 2. Vertex-to-edge endpoint 3D gaps.
        for (&eid, adj_faces) in &edge_faces {
            let edge = self
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            let e_tol = self.edge_tolerance(eid);
            if !edge.t_range.0.is_finite()
                || !edge.t_range.1.is_finite()
                || edge.t_range.0 >= edge.t_range.1
            {
                return Err(BrepError::DegenerateTopology(format!(
                    "edge {eid:?} has invalid parameter range {:?}",
                    edge.t_range
                )));
            }

            let endpoint_vertices = [
                Some(edge.start),
                (edge.end != edge.start).then_some(edge.end),
            ];
            for vid in endpoint_vertices.into_iter().flatten() {
                let v_tol = self.vertex_tolerance(vid);
                if v_tol < e_tol {
                    violations.push(ToleranceViolation::VertexEdgeHierarchy {
                        vertex: vid,
                        vertex_tol: v_tol,
                        edge: eid,
                        edge_tol: e_tol,
                    });
                }
            }

            for &fid in adj_faces {
                let f_tol = self.face_tolerance(fid);
                if e_tol < f_tol {
                    violations.push(ToleranceViolation::EdgeFaceHierarchy {
                        edge: eid,
                        edge_tol: e_tol,
                        face: fid,
                        face_tol: f_tol,
                    });
                }
            }

            let t0 = clamp_curve_param(&edge.curve, edge.t_range.0);
            let t1 = clamp_curve_param(&edge.curve, edge.t_range.1);
            let p_c0 = edge.curve.try_eval(t0)?;
            let p_c1 = edge.curve.try_eval(t1)?;
            let p_v0 = self.vertex_point(edge.start)?;
            let p_v1 = self.vertex_point(edge.end)?;
            check_finite3(p_v0, "start vertex position")?;
            check_finite3(p_v1, "end vertex position")?;

            let gap0 = norm3(sub3(p_c0, p_v0));
            let tol0 = self.vertex_tolerance(edge.start);
            max_vertex_edge_deviation = max_vertex_edge_deviation.max(gap0);
            if !gap0.is_finite() || gap0 > tol0 {
                violations.push(ToleranceViolation::VertexEdgeGap {
                    vertex: edge.start,
                    edge: eid,
                    is_start: true,
                    gap: gap0,
                    tolerance: tol0,
                });
            }

            let gap1 = norm3(sub3(p_c1, p_v1));
            let tol1 = self.vertex_tolerance(edge.end);
            max_vertex_edge_deviation = max_vertex_edge_deviation.max(gap1);
            if !gap1.is_finite() || gap1 > tol1 {
                violations.push(ToleranceViolation::VertexEdgeGap {
                    vertex: edge.end,
                    edge: eid,
                    is_start: false,
                    gap: gap1,
                    tolerance: tol1,
                });
            }
        }

        // 3. Vertex-to-surface 3D gaps.
        for (&vid, adj_faces) in &vertex_faces {
            let vp = self.vertex_point(vid)?;
            check_finite3(vp, "vertex position")?;
            let v_tol = self.vertex_tolerance(vid);
            for &fid in adj_faces {
                let face = self
                    .faces
                    .get(fid)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
                let (u, v) = face.surface.uv_project(vp)?;
                let q = face.surface.try_eval(u, v)?;
                let gap = norm3(sub3(vp, q));
                if !gap.is_finite() || gap > v_tol {
                    violations.push(ToleranceViolation::VertexSurfaceGap {
                        vertex: vid,
                        face: fid,
                        gap,
                        tolerance: v_tol,
                    });
                }
            }
        }

        // 4. 17-point sampled edge-to-surface deviation per unique (edge, face) pair.
        for (&eid, adj_faces) in &edge_faces {
            let edge = self
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            let e_tol = self.edge_tolerance(eid);
            let (t0, t1) = edge.t_range;
            for &fid in adj_faces {
                let face = self
                    .faces
                    .get(fid)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
                let mut max_es_gap = 0.0_f64;
                for k in 0..EDGE_SAMPLE_COUNT {
                    let t_raw = sample_edge_param(t0, t1, k, EDGE_SAMPLE_COUNT);
                    let t_c = clamp_curve_param(&edge.curve, t_raw);
                    let p_edge = edge.curve.try_eval(t_c)?;
                    let (u, v) = face.surface.uv_project(p_edge)?;
                    let p_surf = face.surface.try_eval(u, v)?;
                    let gap = norm3(sub3(p_edge, p_surf));
                    max_es_gap = max_es_gap.max(gap);
                    max_edge_surface_deviation = max_edge_surface_deviation.max(gap);
                }
                if !max_es_gap.is_finite() || max_es_gap > e_tol {
                    violations.push(ToleranceViolation::EdgeSurfaceGap {
                        edge: eid,
                        face: fid,
                        max_gap: max_es_gap,
                        tolerance: e_tol,
                    });
                }
            }
        }

        // 5. 17-point sampled edge-to-pcurve deviation per coedge carrying a pcurve.
        for (fid, ce_id) in coedges_list {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let Some(pc) = &ce.pcurve else {
                continue;
            };
            let edge = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            let face = self
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            let e_tol = self.edge_tolerance(ce.edge);
            let (t0, t1) = edge.t_range;
            let mut max_pc_dev = 0.0_f64;
            for k in 0..EDGE_SAMPLE_COUNT {
                let t_raw = sample_edge_param(t0, t1, k, EDGE_SAMPLE_COUNT);
                let p_edge = edge.curve.try_eval(clamp_curve_param(&edge.curve, t_raw))?;
                let uv = pc.eval(clamp_curve2d_param(pc, t_raw))?;
                let p_surf = face.surface.try_eval(uv[0], uv[1])?;
                let dev = norm3(sub3(p_edge, p_surf));
                max_pc_dev = max_pc_dev.max(dev);
                max_pcurve_deviation = max_pcurve_deviation.max(dev);
            }
            if !max_pc_dev.is_finite() || max_pc_dev > e_tol {
                violations.push(ToleranceViolation::PcurveDeviation {
                    coedge: ce_id,
                    edge: ce.edge,
                    face: fid,
                    max_deviation: max_pc_dev,
                    tolerance: e_tol,
                });
            }
        }

        let is_exact = tolerant_vertex_count == 0
            && tolerant_edge_count == 0
            && tolerant_face_count == 0
            && violations.is_empty();

        Ok(ToleranceReport {
            max_vertex_tol,
            max_edge_tol,
            max_face_tol,
            max_vertex_edge_deviation,
            max_edge_surface_deviation,
            max_pcurve_deviation,
            tolerant_vertex_count,
            tolerant_edge_count,
            tolerant_face_count,
            is_exact,
            violations,
        })
    }
}

#[inline]
pub(crate) fn sample_edge_param(t0: f64, t1: f64, k: usize, count: usize) -> f64 {
    if k == 0 || count <= 1 {
        t0
    } else if k + 1 >= count {
        t1
    } else {
        t0 + (t1 - t0) * ((k as f64) / ((count - 1) as f64))
    }
}

#[cfg(test)]
mod tests {
    use cadr_nurbs::NurbsCurve;

    use super::{DEFAULT_EXACT_TOL, ToleranceViolation};
    use crate::error::BrepError;
    use crate::surface::{Curve, Curve2d};
    use crate::topology::{BrepModel, make_cone, make_sphere, make_torus};

    #[test]
    fn exact_primitives_report_exact_tolerances_and_zero_violations() -> Result<(), BrepError> {
        let mut box_model = BrepModel::new();
        let box_solid = box_model.make_box([0.0, 0.0, 0.0], [2.0, 3.0, 4.0])?;
        let box_rep = box_model.validate_tolerances(box_solid)?;
        assert!(box_rep.is_exact);
        assert_eq!(box_rep.tolerant_vertex_count, 0);
        assert_eq!(box_rep.tolerant_edge_count, 0);
        assert_eq!(box_rep.tolerant_face_count, 0);
        assert!((box_rep.max_vertex_tol - DEFAULT_EXACT_TOL).abs() < 1e-18);
        assert!((box_rep.max_edge_tol - DEFAULT_EXACT_TOL).abs() < 1e-18);
        assert!((box_rep.max_face_tol - DEFAULT_EXACT_TOL).abs() < 1e-18);
        assert!(box_rep.max_vertex_edge_deviation < DEFAULT_EXACT_TOL);
        assert!(box_rep.max_edge_surface_deviation < DEFAULT_EXACT_TOL);
        assert!(box_rep.violations.is_empty());

        let mut prism_model = BrepModel::new();
        let l_profile = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
        ];
        let prism_solid = prism_model.make_extruded_prism(&l_profile, 2.5)?;
        assert!(prism_model.validate_tolerances(prism_solid)?.is_exact);

        let mut cyl_model = BrepModel::new();
        let cyl_solid = cyl_model.make_cylinder([1.0, 2.0, 0.0], [0.0, 0.0, 1.0], 1.5, 4.0)?;
        let cyl_rep = cyl_model.validate_tolerances(cyl_solid)?;
        assert!(cyl_rep.is_exact);
        assert!(cyl_rep.max_pcurve_deviation < DEFAULT_EXACT_TOL);

        let (sph_model, sph_solid) = make_sphere(2.0)?;
        assert!(sph_model.validate_tolerances(sph_solid)?.is_exact);

        let (cone_model, cone_solid) = make_cone(1.5, 3.0)?;
        assert!(cone_model.validate_tolerances(cone_solid)?.is_exact);

        let (tor_model, tor_solid) = make_torus(4.0, 1.2)?;
        assert!(tor_model.validate_tolerances(tor_solid)?.is_exact);
        Ok(())
    }

    #[test]
    fn tolerance_setters_validate_clamp_and_propagate_across_edge_split() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let Some((edge_id, _)) = model.edges.iter().next() else {
            return Err(BrepError::DegenerateTopology("missing edge".to_string()));
        };
        let (v0, v1) = {
            let e = model
                .edges
                .get(edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            (e.start, e.end)
        };
        let Some((face_id, _)) = model.faces.iter().next() else {
            return Err(BrepError::DegenerateTopology("missing face".to_string()));
        };

        assert!(matches!(
            model.set_vertex_tolerance(v0, 0.0),
            Err(BrepError::ToleranceViolation(_))
        ));
        assert!(matches!(
            model.set_edge_tolerance(edge_id, -1e-4),
            Err(BrepError::ToleranceViolation(_))
        ));
        assert!(matches!(
            model.set_face_tolerance(face_id, f64::NAN),
            Err(BrepError::ToleranceViolation(_))
        ));
        assert!(matches!(
            model.add_vertex_with_tolerance([0.0, 0.0, 0.0], f64::INFINITY),
            Err(BrepError::ToleranceViolation(_))
        ));

        model.set_vertex_tolerance(v0, 1e-12)?;
        assert!((model.vertex_tolerance(v0) - DEFAULT_EXACT_TOL).abs() < 1e-18);
        assert!(model.vertex_tolerances.is_empty());

        let v_tol = model.add_vertex_with_tolerance([5.0, 5.0, 5.0], 0.02)?;
        assert!((model.vertex_tolerance(v_tol) - 0.02).abs() < 1e-15);
        assert!(model.vertices.get(v_tol).is_some_and(|v| v.exact.is_none()));

        model.set_vertex_tolerance(v0, 0.01)?;
        model.set_vertex_tolerance(v1, 0.01)?;
        model.set_edge_tolerance(edge_id, 0.005)?;
        let p0 = model.vertex_point(v0)?;
        let p1 = model.vertex_point(v1)?;
        let mid = [
            0.5 * (p0[0] + p1[0]),
            0.5 * (p0[1] + p1[1]),
            0.5 * (p0[2] + p1[2]),
        ];
        let (mid_v, e1, e2) = model.split_edge(edge_id, mid)?;
        assert!((model.edge_tolerance(e1) - 0.005).abs() < 1e-15);
        assert!((model.edge_tolerance(e2) - 0.005).abs() < 1e-15);
        assert!((model.vertex_tolerance(mid_v) - 0.005).abs() < 1e-15);
        let rep = model.validate_tolerances(solid)?;
        assert!(!rep.is_exact);
        assert_eq!(rep.tolerant_vertex_count, 3);
        assert_eq!(rep.tolerant_edge_count, 2);
        Ok(())
    }

    #[test]
    fn tolerance_validation_catches_hierarchy_and_geometric_violations() -> Result<(), BrepError> {
        // 1. VertexEdgeHierarchy & EdgeFaceHierarchy.
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let Some((edge_id, _)) = model.edges.iter().next() else {
            return Err(BrepError::DegenerateTopology("missing edge".to_string()));
        };
        let (v_start, v_end) = {
            let e = model
                .edges
                .get(edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            (e.start, e.end)
        };
        model.set_edge_tolerance(edge_id, 1e-4)?;
        let rep_veh = model.inspect_tolerances(solid)?;
        assert!(
            rep_veh
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::VertexEdgeHierarchy { .. }))
        );
        assert!(matches!(
            model.validate_tolerances(solid),
            Err(BrepError::ToleranceViolation(_))
        ));

        model.set_vertex_tolerance(v_start, 1e-4)?;
        model.set_vertex_tolerance(v_end, 1e-4)?;
        let ce0 = model.edge_coedges(edge_id)?[0];
        let loop0 = model
            .coedges
            .get(ce0)
            .ok_or_else(|| BrepError::InvalidEntityId("missing coedge".to_string()))?
            .face_loop;
        let face0 = model
            .loops
            .get(loop0)
            .ok_or_else(|| BrepError::InvalidEntityId("missing loop".to_string()))?
            .face;
        model.set_face_tolerance(face0, 1e-3)?;
        let rep_efh = model.inspect_tolerances(solid)?;
        assert!(
            rep_efh
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::EdgeFaceHierarchy { .. }))
        );
        assert!(matches!(
            model.validate_tolerances(solid),
            Err(BrepError::ToleranceViolation(_))
        ));

        // 2. VertexEdgeGap & VertexSurfaceGap.
        let mut gap_model = BrepModel::new();
        let gap_solid = gap_model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let Some((v_bad, _)) = gap_model.vertices.iter().next() else {
            return Err(BrepError::DegenerateTopology("missing vertex".to_string()));
        };
        if let Some(v) = gap_model.vertices.get_mut(v_bad) {
            v.point[2] += 0.02;
        }
        let rep_gap = gap_model.inspect_tolerances(gap_solid)?;
        assert!(
            rep_gap
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::VertexEdgeGap { .. }))
        );
        assert!(
            rep_gap
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::VertexSurfaceGap { .. }))
        );
        assert!(matches!(
            gap_model.validate_tolerances(gap_solid),
            Err(BrepError::ToleranceViolation(_))
        ));

        // 3. EdgeSurfaceGap at interior sampled points while endpoints remain exact.
        let mut es_model = BrepModel::new();
        let es_solid = es_model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let mut target_edge = None;
        for (eid, e) in es_model.edges.iter() {
            let p0 = es_model.vertex_point(e.start)?;
            let p1 = es_model.vertex_point(e.end)?;
            if (p0[2] - 2.0).abs() < 1e-12
                && (p1[2] - 2.0).abs() < 1e-12
                && (p0[1] - 0.0).abs() < 1e-12
                && (p1[1] - 0.0).abs() < 1e-12
            {
                target_edge = Some((eid, p0, p1));
                break;
            }
        }
        let Some((bow_eid, p0, p1)) = target_edge else {
            return Err(BrepError::DegenerateTopology(
                "missing top front edge".to_string(),
            ));
        };
        let mid_bow = [
            0.5 * (p0[0] + p1[0]),
            0.5 * (p0[1] + p1[1]),
            0.5 * (p0[2] + p1[2]) + 0.05,
        ];
        let bowed_nurbs = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                [p0[0], p0[1], p0[2], 1.0],
                [mid_bow[0], mid_bow[1], mid_bow[2], 1.0],
                [p1[0], p1[1], p1[2], 1.0],
            ],
        )?;
        if let Some(e) = es_model.edges.get_mut(bow_eid) {
            e.curve = Curve::nurbs(bowed_nurbs);
            e.t_range = (0.0, 1.0);
        }
        let rep_es = es_model.inspect_tolerances(es_solid)?;
        assert!(
            !rep_es
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::VertexEdgeGap { .. }))
        );
        assert!(
            rep_es
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::EdgeSurfaceGap { .. }))
        );
        assert!(matches!(
            es_model.validate_tolerances(es_solid),
            Err(BrepError::ToleranceViolation(_))
        ));

        // 4. PcurveDeviation on cylinder cap coedge.
        let mut pc_model = BrepModel::new();
        let pc_solid = pc_model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, 2.0)?;
        let mut shifted = false;
        for (_, ce) in pc_model.coedges.iter_mut() {
            if let Some(Curve2d::Circle { center, .. }) = &mut ce.pcurve {
                center[0] += 0.05;
                shifted = true;
                break;
            }
        }
        if !shifted {
            return Err(BrepError::DegenerateTopology(
                "missing circular pcurve".to_string(),
            ));
        }
        let rep_pc = pc_model.inspect_tolerances(pc_solid)?;
        assert!(
            rep_pc
                .violations
                .iter()
                .any(|v| matches!(v, ToleranceViolation::PcurveDeviation { .. }))
        );
        assert!(matches!(
            pc_model.validate_tolerances(pc_solid),
            Err(BrepError::ToleranceViolation(_))
        ));
        Ok(())
    }
}
