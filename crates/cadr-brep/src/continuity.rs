//! Per-edge `G0`/`G1`/`G2` surface continuity measurement across B-Rep faces.

use std::collections::{BTreeMap, BTreeSet};

use crate::arena::{CoEdgeId, EdgeId, FaceId};
use crate::error::BrepError;
use crate::surface::{Curve2d, dot3, neg3, norm3, normalize3, sub3};
use crate::tolerant::{clamp_curve_param, clamp_curve2d_param};
use crate::topology::{BrepModel, Edge, Face};

const PCURVE_FAST_PATH_TOL: f64 = 1e-6;
const CURVATURE_DENOM_FLOOR: f64 = 1e-6;
const METRIC_DEGEN_TOL: f64 = 1e-24;

/// Geometric continuity classification along a topological edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContinuityGrade {
    /// Boundary edge incident to only one face in the measured face set.
    Open,
    /// Shared edge meeting only positional continuity (or failing `G0`/`G1` tolerances).
    G0,
    /// Shared edge meeting both `G0` position and `G1` tangent-normal tolerances.
    G1,
    /// Shared edge meeting `G0` position, `G1` normal, and `G2` curvature tolerances.
    G2,
}

/// Measured continuity metrics for one topological edge (or adjacent face pair on an edge).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeContinuitySample {
    /// Measured topological edge handle.
    pub edge_id: EdgeId,
    /// First incident face handle.
    pub face_a: FaceId,
    /// Second incident face handle, or `None` when `edge_id` is a boundary edge.
    pub face_b: Option<FaceId>,
    /// Strict continuity grade assigned to this edge.
    pub grade: ContinuityGrade,
    /// Maximum sampled 3D Euclidean position gap between `face_a` and `face_b` in millimeters.
    pub max_g0_gap_mm: f64,
    /// Maximum sampled oriented surface normal angle between `face_a` and `face_b` in degrees.
    pub max_g1_angle_deg: f64,
    /// Maximum sampled relative mean curvature jump between `face_a` and `face_b` in percent.
    pub max_g2_curvature_jump_pct: f64,
}

/// Sampling and tolerance thresholds controlling [`measure_surface_continuity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuityConfig {
    /// Number of interior parameter samples evaluated along each shared edge (`>= 1`).
    pub samples_per_edge: usize,
    /// Maximum allowable `G0` Euclidean gap in millimeters.
    pub g0_tol_mm: f64,
    /// Maximum allowable `G1` oriented normal angle in degrees.
    pub g1_tol_deg: f64,
    /// Maximum allowable `G2` relative mean curvature jump in percent.
    pub g2_tol_pct: f64,
}

impl Default for ContinuityConfig {
    fn default() -> Self {
        Self {
            samples_per_edge: 11,
            g0_tol_mm: 1e-2,
            g1_tol_deg: 0.5,
            g2_tol_pct: 5.0,
        }
    }
}

/// Aggregated per-edge continuity report across a set of B-Rep faces.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuityReport {
    /// Deterministic per-edge continuity samples ordered by `(edge_id, face_a, face_b)`.
    pub edges: Vec<EdgeContinuitySample>,
    /// Number of open boundary edges (`ContinuityGrade::Open`).
    pub open_edge_count: usize,
    /// Number of shared edges classified as `ContinuityGrade::G0`.
    pub g0_only_count: usize,
    /// Number of shared edges classified as `ContinuityGrade::G1`.
    pub g1_count: usize,
    /// Number of shared edges classified as `ContinuityGrade::G2`.
    pub g2_count: usize,
    /// Worst `max_g0_gap_mm` across all measured edges.
    pub worst_g0_gap_mm: f64,
    /// Worst `max_g1_angle_deg` across all measured edges.
    pub worst_g1_angle_deg: f64,
    /// Worst `max_g2_curvature_jump_pct` across all measured edges.
    pub worst_g2_curvature_jump_pct: f64,
}

/// Measures per-edge `G0`/`G1`/`G2` surface continuity across `faces` inside `model`.
///
/// Collects all boundary and interior shared edges incident to `faces` deterministically,
/// samples `config.samples_per_edge` interior points along each shared edge curve, and
/// evaluates Euclidean gap (`G0`), oriented normal angle (`G1`), and relative mean
/// curvature jump (`G2`).
pub fn measure_surface_continuity(
    model: &BrepModel,
    faces: &[FaceId],
    config: &ContinuityConfig,
) -> Result<ContinuityReport, BrepError> {
    validate_continuity_config(config)?;

    let mut face_set: BTreeSet<FaceId> = BTreeSet::new();
    for &fid in faces {
        if model.faces.get(fid).is_none() {
            return Err(BrepError::InvalidEntityId(format!("missing face {fid:?}")));
        }
        face_set.insert(fid);
    }

    let mut edge_incidents: BTreeMap<EdgeId, Vec<(FaceId, CoEdgeId)>> = BTreeMap::new();
    for fid in face_set {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        let mut loops = Vec::with_capacity(1 + face.inner_loops.len());
        loops.push(face.outer_loop);
        loops.extend(face.inner_loops.iter().copied());

        for lid in loops {
            let coedges = model.loop_coedges(lid)?;
            for ce_id in coedges {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                edge_incidents
                    .entry(ce.edge)
                    .or_default()
                    .push((fid, ce_id));
            }
        }
    }

    let mut samples = Vec::new();
    let mut open_edge_count = 0usize;
    let mut g0_only_count = 0usize;
    let mut g1_count = 0usize;
    let mut g2_count = 0usize;
    let mut worst_g0_gap_mm = 0.0_f64;
    let mut worst_g1_angle_deg = 0.0_f64;
    let mut worst_g2_curvature_jump_pct = 0.0_f64;

    for (edge_id, mut incidents) in edge_incidents {
        incidents.sort();
        incidents.dedup();

        if incidents.len() == 1 {
            let (face_a, _) = incidents[0];
            open_edge_count += 1;
            samples.push(EdgeContinuitySample {
                edge_id,
                face_a,
                face_b: None,
                grade: ContinuityGrade::Open,
                max_g0_gap_mm: 0.0,
                max_g1_angle_deg: 0.0,
                max_g2_curvature_jump_pct: 0.0,
            });
            continue;
        }

        let edge = model
            .edges
            .get(edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;

        for i in 0..incidents.len() {
            for j in (i + 1)..incidents.len() {
                let (face_a_id, ce_a_id) = incidents[i];
                let (face_b_id, ce_b_id) = incidents[j];
                let sample = measure_shared_edge_pair(
                    model, edge_id, edge, face_a_id, ce_a_id, face_b_id, ce_b_id, config,
                )?;
                match sample.grade {
                    ContinuityGrade::Open => open_edge_count += 1,
                    ContinuityGrade::G0 => g0_only_count += 1,
                    ContinuityGrade::G1 => g1_count += 1,
                    ContinuityGrade::G2 => g2_count += 1,
                }
                worst_g0_gap_mm = worst_g0_gap_mm.max(sample.max_g0_gap_mm);
                worst_g1_angle_deg = worst_g1_angle_deg.max(sample.max_g1_angle_deg);
                worst_g2_curvature_jump_pct =
                    worst_g2_curvature_jump_pct.max(sample.max_g2_curvature_jump_pct);
                samples.push(sample);
            }
        }
    }

    Ok(ContinuityReport {
        edges: samples,
        open_edge_count,
        g0_only_count,
        g1_count,
        g2_count,
        worst_g0_gap_mm,
        worst_g1_angle_deg,
        worst_g2_curvature_jump_pct,
    })
}

fn validate_continuity_config(config: &ContinuityConfig) -> Result<(), BrepError> {
    if config.samples_per_edge == 0 {
        return Err(BrepError::DegenerateTopology(
            "samples_per_edge must be at least 1".to_string(),
        ));
    }
    if !config.g0_tol_mm.is_finite() || config.g0_tol_mm < 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "g0_tol_mm must be finite and non-negative, got {}",
            config.g0_tol_mm
        )));
    }
    if !config.g1_tol_deg.is_finite() || config.g1_tol_deg < 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "g1_tol_deg must be finite and non-negative, got {}",
            config.g1_tol_deg
        )));
    }
    if !config.g2_tol_pct.is_finite() || config.g2_tol_pct < 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "g2_tol_pct must be finite and non-negative, got {}",
            config.g2_tol_pct
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure_shared_edge_pair(
    model: &BrepModel,
    edge_id: EdgeId,
    edge: &Edge,
    face_a_id: FaceId,
    ce_a_id: CoEdgeId,
    face_b_id: FaceId,
    ce_b_id: CoEdgeId,
    config: &ContinuityConfig,
) -> Result<EdgeContinuitySample, BrepError> {
    let face_a = model
        .faces
        .get(face_a_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_a_id:?}")))?;
    let face_b = model
        .faces
        .get(face_b_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_b_id:?}")))?;
    let ce_a = model
        .coedges
        .get(ce_a_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_a_id:?}")))?;
    let ce_b = model
        .coedges
        .get(ce_b_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_b_id:?}")))?;

    let (t0, t1) = edge.t_range;
    if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
        return Err(BrepError::DegenerateTopology(format!(
            "edge {edge_id:?} has invalid parameter range ({t0}, {t1})"
        )));
    }

    let n = config.samples_per_edge;
    let mut max_g0 = 0.0_f64;
    let mut max_g1 = 0.0_f64;
    let mut max_g2 = 0.0_f64;

    for k in 0..n {
        let frac = ((k as f64) + 1.0) / ((n as f64) + 1.0);
        let t_raw = t0 + (t1 - t0) * frac;
        let t_clamped = clamp_curve_param(&edge.curve, t_raw);
        let p_edge = edge.curve.try_eval(t_clamped)?;

        let (u_a, v_a, p_a) = resolve_face_uv(face_a, ce_a.pcurve.as_ref(), t_raw, p_edge)?;
        let (u_b, v_b, p_b) = resolve_face_uv(face_b, ce_b.pcurve.as_ref(), t_raw, p_edge)?;

        let g0 = norm3(sub3(p_a, p_b));

        let n_a = oriented_face_normal(face_a, u_a, v_a)?;
        let n_b = oriented_face_normal(face_b, u_b, v_b)?;
        let cos_angle = dot3(n_a, n_b).clamp(-1.0, 1.0);
        let g1 = cos_angle.acos().to_degrees();

        let h_a = oriented_mean_curvature(face_a, u_a, v_a, n_a)?;
        let h_b = oriented_mean_curvature(face_b, u_b, v_b, n_b)?;
        let h_denom = h_a.abs().max(h_b.abs()).max(CURVATURE_DENOM_FLOOR);
        let g2 = ((h_a - h_b).abs() / h_denom) * 100.0;

        max_g0 = max_g0.max(g0);
        max_g1 = max_g1.max(g1);
        max_g2 = max_g2.max(g2);
    }

    let grade = classify_continuity(max_g0, max_g1, max_g2, config);

    Ok(EdgeContinuitySample {
        edge_id,
        face_a: face_a_id,
        face_b: Some(face_b_id),
        grade,
        max_g0_gap_mm: max_g0,
        max_g1_angle_deg: max_g1,
        max_g2_curvature_jump_pct: max_g2,
    })
}

fn classify_continuity(g0: f64, g1: f64, g2: f64, config: &ContinuityConfig) -> ContinuityGrade {
    if g0 <= config.g0_tol_mm && g1 <= config.g1_tol_deg && g2 <= config.g2_tol_pct {
        ContinuityGrade::G2
    } else if g0 <= config.g0_tol_mm && g1 <= config.g1_tol_deg {
        ContinuityGrade::G1
    } else {
        ContinuityGrade::G0
    }
}

fn resolve_face_uv(
    face: &Face,
    pcurve: Option<&Curve2d>,
    t_raw: f64,
    p_edge: [f64; 3],
) -> Result<(f64, f64, [f64; 3]), BrepError> {
    let mut pc_candidate: Option<(f64, f64, [f64; 3], f64)> = None;
    if let Some(pc) = pcurve {
        let t_pc = clamp_curve2d_param(pc, t_raw);
        if let Ok(uv) = pc.eval(t_pc)
            && let Ok(p_surf) = face.surface.try_eval(uv[0], uv[1])
        {
            let dist = norm3(sub3(p_surf, p_edge));
            if dist <= PCURVE_FAST_PATH_TOL {
                return Ok((uv[0], uv[1], p_surf));
            }
            pc_candidate = Some((uv[0], uv[1], p_surf, dist));
        }
    }

    let (u_proj, v_proj) = face.surface.uv_project(p_edge)?;
    let p_proj = face.surface.try_eval(u_proj, v_proj)?;
    let dist_proj = norm3(sub3(p_proj, p_edge));

    if let Some((u_pc, v_pc, p_pc, dist_pc)) = pc_candidate
        && dist_pc <= dist_proj
    {
        return Ok((u_pc, v_pc, p_pc));
    }
    Ok((u_proj, v_proj, p_proj))
}

fn oriented_face_normal(face: &Face, u: f64, v: f64) -> Result<[f64; 3], BrepError> {
    let raw = face.surface.try_normal(u, v)?;
    let oriented = if face.sense { raw } else { neg3(raw) };
    normalize3(oriented, "oriented face normal")
}

fn oriented_mean_curvature(
    face: &Face,
    u: f64,
    v: f64,
    oriented_normal: [f64; 3],
) -> Result<f64, BrepError> {
    let d = face.surface.derivatives(u, v)?;
    let e_ff = dot3(d.du, d.du);
    let f_ff = dot3(d.du, d.dv);
    let g_ff = dot3(d.dv, d.dv);
    let denom = e_ff * g_ff - f_ff * f_ff;
    if !denom.is_finite() || denom <= METRIC_DEGEN_TOL {
        return Ok(0.0);
    }

    let l_ff = dot3(d.duu, oriented_normal);
    let m_ff = dot3(d.duv, oriented_normal);
    let n_ff = dot3(d.dvv, oriented_normal);
    let mean_curv = (e_ff * n_ff - 2.0 * f_ff * m_ff + g_ff * l_ff) / (2.0 * denom);
    if mean_curv.is_finite() {
        Ok(mean_curv)
    } else {
        Ok(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ContinuityConfig, ContinuityGrade, measure_surface_continuity};
    use crate::error::BrepError;
    use crate::fillet::fillet_edges;
    use crate::surface::SurfaceKind;
    use crate::topology::BrepModel;

    #[test]
    fn continuity_measures_90_deg_box_edges_as_g0_and_fillet_tangency_as_g1()
    -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let box_shell_id = model
            .solids
            .get(box_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing box solid".to_string()))?
            .outer_shell;
        let box_faces = model
            .shells
            .get(box_shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing box shell".to_string()))?
            .faces
            .clone();

        let config = ContinuityConfig::default();
        let box_report = measure_surface_continuity(&model, &box_faces, &config)?;
        assert_eq!(box_report.edges.len(), 12);
        assert_eq!(box_report.open_edge_count, 0);
        assert_eq!(box_report.g0_only_count, 12);
        assert_eq!(box_report.g1_count, 0);
        assert_eq!(box_report.g2_count, 0);
        for sample in &box_report.edges {
            assert_eq!(sample.grade, ContinuityGrade::G0);
            assert!(sample.face_b.is_some());
            assert!(
                sample.max_g0_gap_mm < 1e-9,
                "expected watertight box edge, got gap {}",
                sample.max_g0_gap_mm
            );
            assert!(
                (sample.max_g1_angle_deg - 90.0).abs() < 0.01,
                "expected 90.0 deg box edge angle, got {}",
                sample.max_g1_angle_deg
            );
        }

        // Pick one edge of the box and apply a constant-radius rolling-ball fillet.
        let target_edge = box_report.edges[0].edge_id;
        let (filleted_solid, _hist) = fillet_edges(&mut model, box_solid, &[target_edge], 2.0)?;
        let fil_shell_id = model
            .solids
            .get(filleted_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing filleted solid".to_string()))?
            .outer_shell;
        let fil_faces = model
            .shells
            .get(fil_shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing filleted shell".to_string()))?
            .faces
            .clone();

        let fil_report = measure_surface_continuity(&model, &fil_faces, &config)?;
        assert_eq!(fil_report.open_edge_count, 0);

        let mut tangency_seam_count = 0usize;
        for sample in &fil_report.edges {
            let Some(fb) = sample.face_b else {
                continue;
            };
            let kind_a = model
                .faces
                .get(sample.face_a)
                .ok_or_else(|| BrepError::InvalidEntityId("missing face_a".to_string()))?
                .surface
                .kind();
            let kind_b = model
                .faces
                .get(fb)
                .ok_or_else(|| BrepError::InvalidEntityId("missing face_b".to_string()))?
                .surface
                .kind();
            let is_plane_cyl = (kind_a == SurfaceKind::Plane && kind_b == SurfaceKind::Cylinder)
                || (kind_a == SurfaceKind::Cylinder && kind_b == SurfaceKind::Plane);
            if is_plane_cyl && sample.max_g1_angle_deg < 45.0 {
                tangency_seam_count += 1;
                assert!(
                    sample.max_g0_gap_mm < 1e-6,
                    "expected tight fillet seam gap, got {}",
                    sample.max_g0_gap_mm
                );
                assert!(
                    sample.max_g1_angle_deg < 0.05,
                    "expected tangent plane-to-cylinder seam (< 0.05 deg), got {}",
                    sample.max_g1_angle_deg
                );
                assert!(
                    matches!(sample.grade, ContinuityGrade::G1 | ContinuityGrade::G2),
                    "expected G1 or G2 on fillet tangency seam, got {:?}",
                    sample.grade
                );
            }
        }
        assert_eq!(
            tangency_seam_count, 2,
            "expected 2 plane-to-cylinder tangency seams on a single filleted box edge"
        );
        Ok(())
    }

    #[test]
    fn continuity_detects_open_boundary_edges_and_g2_cylinder_seam() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 4.0])?;
        let box_shell = model
            .solids
            .get(box_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing solid".to_string()))?
            .outer_shell;
        let single_face = model
            .shells
            .get(box_shell)
            .ok_or_else(|| BrepError::InvalidEntityId("missing shell".to_string()))?
            .faces[0];

        let open_report =
            measure_surface_continuity(&model, &[single_face], &ContinuityConfig::default())?;
        assert_eq!(open_report.edges.len(), 4);
        assert_eq!(open_report.open_edge_count, 4);
        assert!(
            open_report
                .edges
                .iter()
                .all(|e| e.grade == ContinuityGrade::Open && e.face_b.is_none())
        );

        let cyl_solid = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, 5.0)?;
        let cyl_shell = model
            .solids
            .get(cyl_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing cyl solid".to_string()))?
            .outer_shell;
        let cyl_faces = model
            .shells
            .get(cyl_shell)
            .ok_or_else(|| BrepError::InvalidEntityId("missing cyl shell".to_string()))?
            .faces
            .clone();
        let cyl_report =
            measure_surface_continuity(&model, &cyl_faces, &ContinuityConfig::default())?;
        assert_eq!(cyl_report.open_edge_count, 0);
        assert_eq!(cyl_report.g2_count, 1);
        assert_eq!(cyl_report.g0_only_count, 2);
        Ok(())
    }

    #[test]
    fn continuity_rejects_invalid_config() -> Result<(), BrepError> {
        let model = BrepModel::new();
        let bad_samples = ContinuityConfig {
            samples_per_edge: 0,
            ..ContinuityConfig::default()
        };
        assert!(measure_surface_continuity(&model, &[], &bad_samples).is_err());

        let bad_tol = ContinuityConfig {
            g1_tol_deg: -0.1,
            ..ContinuityConfig::default()
        };
        assert!(measure_surface_continuity(&model, &[], &bad_tol).is_err());
        Ok(())
    }
}
