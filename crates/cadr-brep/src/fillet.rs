//! Constant- and variable-radius rolling-ball edge fillets (`Cylinder`, `Torus`, `Sphere`
//! corners, NURBS variable-radius tubes, general `N >= 3` vertex setback blends) and
//! planar/analytic edge chamfers.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_nurbs::{NurbsCurve, NurbsSurface, basis_funs, find_span};

use crate::arena::{CoEdgeId, EdgeId, FaceId, SolidId, VertexId};
use crate::boolean::{
    CurvedInputEdge, EdgeSummary, SurvivingCurvedFace, point_on_curve_range,
    stitch_curved_faces_into,
};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature, TopoTag,
};
use crate::ssi::{ParameterDomain2d, SsiBranch, intersect_surfaces, intersect_surfaces_bounded};
use crate::surface::{
    Curve, Curve2d, LinePlaneIntersection, Surface, SurfaceKind, add3, check_finite3, cross3, dot3,
    intersect_line_plane, neg3, norm3, normalize3, scale3, sub3,
};
use crate::topology::BrepModel;
use crate::trim::{
    RawUvSeg, TrimCurveInput, TrimmedEdgeSegment, averaged_knots_over_params,
    build_synchronized_pcurve, extract_face_uv_segments, nurbs_closed_axes, reverse_curve_pair,
    reverse_trimmed_loop, solve_dense_linear, split_face_in_uv, split_uv_loops_internal,
    subsegment_curve3d, wrap_near,
};

#[derive(Debug, Clone)]
struct SolidTopologyInfo {
    faces: Vec<FaceId>,
    face_sigs: BTreeMap<FaceId, FaceSignature>,
    edges: Vec<EdgeId>,
    input_edges: Vec<CurvedInputEdge>,
    edge_adj: BTreeMap<EdgeId, [(FaceId, CoEdgeId, bool); 2]>,
    vertex_edges: BTreeMap<VertexId, Vec<EdgeId>>,
    vertex_faces: BTreeMap<VertexId, Vec<FaceId>>,
}

#[derive(Debug, Clone)]
struct TargetEdgeGeom {
    edge_id: EdgeId,
    f1: FaceId,
    f2: FaceId,
    is_convex: bool,
    s1_sign: f64,
    s2_sign: f64,
    n1_mid: [f64; 3],
    n2_mid: [f64; 3],
    m1_mid: [f64; 3],
    m2_mid: [f64; 3],
    dir1_mid: [f64; 3],
    p_mid: [f64; 3],
}

/// Radius variation law along a filleted edge parameterized over `t in [0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub enum RadiusLaw {
    /// Uniform constant radius across the entire edge.
    Constant(f64),
    /// Linear ramp from `start` at `t = 0` to `end` at `t = 1`.
    Linear {
        /// Radius at `t = 0`.
        start: f64,
        /// Radius at `t = 1`.
        end: f64,
    },
    /// Cubic Hermite radius law over `t in [0, 1]` with endpoint values and derivatives `dR/dt`.
    CubicHermite {
        /// Radius at `t = 0`.
        start: f64,
        /// Radius at `t = 1`.
        end: f64,
        /// Derivative `dR/dt` at `t = 0`.
        start_slope: f64,
        /// Derivative `dR/dt` at `t = 1`.
        end_slope: f64,
    },
    /// Piecewise cubic Hermite interpolation through `(t, radius)` sample knots with monotonic
    /// `t in [0, 1]` spanning `[0, 1]`.
    Samples(Vec<(f64, f64)>),
}

impl RadiusLaw {
    /// Evaluates the rolling-ball radius at normalized edge parameter `t in [0, 1]`.
    pub fn evaluate(&self, t: f64) -> Result<f64, BrepError> {
        if !t.is_finite() || !(-1e-12..=1.0 + 1e-12).contains(&t) {
            return Err(BrepError::DegenerateTopology(format!(
                "radius law parameter t must be in [0, 1], got {t}"
            )));
        }
        let s = t.clamp(0.0, 1.0);
        let r = match self {
            Self::Constant(r) => {
                if !r.is_finite() || *r <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "fillet radius must be finite and positive, got {r}"
                    )));
                }
                *r
            }
            Self::Linear { start, end } => {
                if !start.is_finite() || *start <= 0.0 || !end.is_finite() || *end <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "linear radius law endpoints must be finite and positive, got ({start}, {end})"
                    )));
                }
                (1.0 - s) * start + s * end
            }
            Self::CubicHermite {
                start,
                end,
                start_slope,
                end_slope,
            } => {
                if !start.is_finite()
                    || *start <= 0.0
                    || !end.is_finite()
                    || *end <= 0.0
                    || !start_slope.is_finite()
                    || !end_slope.is_finite()
                {
                    return Err(BrepError::DegenerateTopology(format!(
                        "cubic Hermite radius law parameters must be finite with positive endpoints, got start={start}, end={end}, slopes=({start_slope}, {end_slope})"
                    )));
                }
                let s2 = s * s;
                let s3 = s2 * s;
                let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                let h10 = s3 - 2.0 * s2 + s;
                let h01 = -2.0 * s3 + 3.0 * s2;
                let h11 = s3 - s2;
                h00 * start + h10 * start_slope + h01 * end + h11 * end_slope
            }
            Self::Samples(pts) => evaluate_pchip_samples(pts, s)?,
        };
        if !r.is_finite() || r <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "radius law evaluated to non-positive or non-finite value {r} at t={t}"
            )));
        }
        Ok(r)
    }

    /// Validates the radius law across `t in [0, 1]`.
    fn validate(&self) -> Result<(), BrepError> {
        let samples = 17usize;
        for k in 0..samples {
            let t = (k as f64) / ((samples - 1) as f64);
            let _ = self.evaluate(t)?;
        }
        Ok(())
    }

    /// Returns `Some(r)` when the law evaluates to a uniform constant radius `r`.
    fn constant_value(&self) -> Option<f64> {
        match self {
            Self::Constant(r) => Some(*r),
            Self::Linear { start, end } if (start - end).abs() < 1e-14 => Some(*start),
            Self::CubicHermite {
                start,
                end,
                start_slope,
                end_slope,
            } if (start - end).abs() < 1e-14
                && start_slope.abs() < 1e-14
                && end_slope.abs() < 1e-14 =>
            {
                Some(*start)
            }
            Self::Samples(pts) if pts.len() >= 2 => {
                let r0 = pts[0].1;
                if pts.iter().all(|&(_, r)| (r - r0).abs() < 1e-14) {
                    Some(r0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn evaluate_pchip_samples(pts: &[(f64, f64)], s: f64) -> Result<f64, BrepError> {
    let n = pts.len();
    if n < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "Samples radius law requires at least 2 knots, got {n}"
        )));
    }
    for (i, &(ti, ri)) in pts.iter().enumerate() {
        if !ti.is_finite() || !ri.is_finite() || ri <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "Samples radius law knot {i} must have finite t and positive radius, got ({ti}, {ri})"
            )));
        }
        if i > 0 && ti <= pts[i - 1].0 + 1e-14 {
            return Err(BrepError::DegenerateTopology(format!(
                "Samples radius law knots must have strictly increasing t, got {} <= {}",
                ti,
                pts[i - 1].0
            )));
        }
    }
    if pts[0].0.abs() > 1e-12 || (pts[n - 1].0 - 1.0).abs() > 1e-12 {
        return Err(BrepError::DegenerateTopology(format!(
            "Samples radius law knots must span [0, 1], got [{}, {}]",
            pts[0].0,
            pts[n - 1].0
        )));
    }

    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for k in 0..(n - 1) {
        let hk = pts[k + 1].0 - pts[k].0;
        let dk = (pts[k + 1].1 - pts[k].1) / hk;
        h.push(hk);
        delta.push(dk);
    }

    let mut m = vec![0.0_f64; n];
    if n == 2 {
        m[0] = delta[0];
        m[1] = delta[0];
    } else {
        for k in 1..(n - 1) {
            if delta[k - 1] * delta[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            }
        }
        let d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
        m[0] = clamp_pchip_end_slope(d0, delta[0], delta[1]);
        let dn = ((2.0 * h[n - 2] + h[n - 3]) * delta[n - 2] - h[n - 2] * delta[n - 3])
            / (h[n - 2] + h[n - 3]);
        m[n - 1] = clamp_pchip_end_slope(dn, delta[n - 2], delta[n - 3]);
    }

    let mut seg = n - 2;
    for k in 0..(n - 1) {
        if s <= pts[k + 1].0 + 1e-14 {
            seg = k;
            break;
        }
    }
    let hk = h[seg];
    let u = ((s - pts[seg].0) / hk).clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    Ok(h00 * pts[seg].1 + h10 * (hk * m[seg]) + h01 * pts[seg + 1].1 + h11 * (hk * m[seg + 1]))
}

fn clamp_pchip_end_slope(d: f64, delta_adj: f64, delta_next: f64) -> f64 {
    if d.signum() != delta_adj.signum() {
        0.0
    } else if delta_adj.signum() != delta_next.signum() && d.abs() > 3.0 * delta_adj.abs() {
        3.0 * delta_adj
    } else {
        d
    }
}

/// Applies planar or ruled-NURBS asymmetric chamfers of setback distances `(d1, d2)`
/// along `edges` of `solid` inside `model`, returning the resulting [`SolidId`] and
/// [`EvolutionHistory`].
pub fn chamfer_edges(
    model: &mut BrepModel,
    solid: SolidId,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "chamfer distances must be finite and positive, got ({d1}, {d2})"
        )));
    }
    let info = collect_solid_topology_info(model, solid)?;
    let target_ids = validate_target_edges(model, &info, edges)?;
    let target_geoms = analyze_target_edges(model, &info, &target_ids)?;
    validate_chamfer_distances(model, &target_geoms, d1, d2)?;

    let mut trims_per_face: BTreeMap<FaceId, Vec<TrimCurveInput>> = BTreeMap::new();
    let mut drop_pts_per_face: BTreeMap<FaceId, Vec<[f64; 3]>> = BTreeMap::new();
    let mut concave_pockets_per_face: BTreeMap<FaceId, Vec<ConcaveCapPocket>> = BTreeMap::new();
    let mut generated_faces: Vec<SurvivingCurvedFace> = Vec::new();
    let mut touched_faces: BTreeSet<FaceId> = BTreeSet::new();

    for tg in &target_geoms {
        let f1 = model
            .faces
            .get(tg.f1)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
        let f2 = model
            .faces
            .get(tg.f2)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;
        let e = model
            .edges
            .get(tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing target edge".to_string()))?;

        touched_faces.insert(tg.f1);
        touched_faces.insert(tg.f2);
        push_edge_drop_samples(model, e, &mut drop_pts_per_face, &[tg.f1, tg.f2])?;

        if f1.surface.kind() == SurfaceKind::Plane
            && f2.surface.kind() == SurfaceKind::Plane
            && matches!(e.curve, Curve::Line { .. })
        {
            build_planar_chamfer(
                model,
                &info,
                tg,
                e,
                d1,
                d2,
                &target_geoms,
                &mut trims_per_face,
                &mut drop_pts_per_face,
                &mut concave_pockets_per_face,
                &mut touched_faces,
                &mut generated_faces,
            )?;
        } else {
            build_curved_chamfer(
                model,
                &info,
                tg,
                e,
                &f1.surface,
                &f2.surface,
                d1,
                d2,
                &mut trims_per_face,
                &mut drop_pts_per_face,
                &mut touched_faces,
                &mut generated_faces,
            )?;
        }
    }

    finalize_feature_solid(
        model,
        &info,
        &target_ids,
        &touched_faces,
        &trims_per_face,
        &drop_pts_per_face,
        &concave_pockets_per_face,
        generated_faces,
    )
}

/// Applies constant-radius rolling-ball fillets of `radius` along `edges` of `solid`
/// inside `model`, using exact analytic `Cylinder` (`Plane-Plane`), `Torus` (`Plane-Cylinder`),
/// and `Sphere` (3-edge uniform planar corner) blends with variable/general rolling-ball NURBS
/// tubes and `N >= 3` vertex setback blends.
pub fn fillet_edges(
    model: &mut BrepModel,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "fillet radius must be finite and positive, got {radius}"
        )));
    }
    let edge_laws: Vec<(EdgeId, RadiusLaw)> = edges
        .iter()
        .map(|&eid| (eid, RadiusLaw::Constant(radius)))
        .collect();
    fillet_edges_variable(model, solid, &edge_laws)
}

/// Applies constant- or variable-radius rolling-ball fillets specified by `edge_laws` along
/// edges of `solid` inside `model`, returning the resulting closed [`SolidId`] and
/// [`EvolutionHistory`].
///
/// Constant-radius `Plane-Plane` straight edges, full `Plane-Cylinder` rings, and uniform
/// 3-edge planar corners use exact analytic `Cylinder`, `Torus`, and `Sphere` surfaces.
/// Variable-radius edges, curved adjacent faces, and general `N >= 3` vertex junctions use
/// rolling-ball spine marching, rational circular-arc NURBS skinning, and G1-continuous
/// setback vertex blends.
pub fn fillet_edges_variable(
    model: &mut BrepModel,
    solid: SolidId,
    edge_laws: &[(EdgeId, RadiusLaw)],
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if edge_laws.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "fillet_edges_variable requires at least one edge".to_string(),
        ));
    }
    let mut law_map: BTreeMap<EdgeId, RadiusLaw> = BTreeMap::new();
    let mut raw_edges: Vec<EdgeId> = Vec::with_capacity(edge_laws.len());
    for (eid, law) in edge_laws {
        law.validate()?;
        if let Some(prev) = law_map.get(eid) {
            if prev != law {
                return Err(BrepError::DegenerateTopology(format!(
                    "conflicting radius laws provided for edge {eid:?}"
                )));
            }
        } else {
            law_map.insert(*eid, law.clone());
            raw_edges.push(*eid);
        }
    }

    let info = collect_solid_topology_info(model, solid)?;
    let target_ids = validate_target_edges(model, &info, &raw_edges)?;
    let target_geoms = analyze_target_edges(model, &info, &target_ids)?;
    validate_fillet_radii(model, &target_geoms, &law_map)?;

    let mut trims_per_face: BTreeMap<FaceId, Vec<TrimCurveInput>> = BTreeMap::new();
    let mut drop_pts_per_face: BTreeMap<FaceId, Vec<[f64; 3]>> = BTreeMap::new();
    let mut concave_pockets_per_face: BTreeMap<FaceId, Vec<ConcaveCapPocket>> = BTreeMap::new();
    let mut generated_faces: Vec<SurvivingCurvedFace> = Vec::new();
    let mut touched_faces: BTreeSet<FaceId> = BTreeSet::new();

    // Group closed/split Plane-Cylinder circular edge chains sharing (f_plane, f_cyl)
    // with uniform constant radius into exact Torus fillets.
    let (torus_groups, remaining_indices) =
        group_plane_cylinder_rings_variable(model, &target_geoms, &law_map)?;

    for (group, radius) in torus_groups {
        build_plane_cylinder_torus_fillet(
            model,
            &target_geoms,
            &group,
            radius,
            &mut trims_per_face,
            &mut drop_pts_per_face,
            &mut touched_faces,
            &mut generated_faces,
        )?;
    }

    // Precompute fillet surface representations for all remaining edges.
    let mut plane_plane_cyls: BTreeMap<EdgeId, PlanePlaneFilletData> = BTreeMap::new();
    let mut edge_reps: BTreeMap<EdgeId, EdgeFilletRep> = BTreeMap::new();
    for &idx in &remaining_indices {
        let tg = &target_geoms[idx];
        let law = law_map.get(&tg.edge_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing radius law for {:?}", tg.edge_id))
        })?;
        let f1 = model
            .faces
            .get(tg.f1)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
        let f2 = model
            .faces
            .get(tg.f2)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;
        let e = model
            .edges
            .get(tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;

        if let Some(const_r) = law.constant_value()
            && f1.surface.kind() == SurfaceKind::Plane
            && f2.surface.kind() == SurfaceKind::Plane
            && matches!(e.curve, Curve::Line { .. })
        {
            let data = compute_plane_plane_fillet_data(tg, &f1.surface, &f2.surface, const_r)?;
            plane_plane_cyls.insert(tg.edge_id, data.clone());
            edge_reps.insert(tg.edge_id, EdgeFilletRep::PlanePlane(data));
        } else {
            let var_data =
                compute_variable_fillet_data(model, tg, e, &f1.surface, &f2.surface, law)?;
            edge_reps.insert(tg.edge_id, EdgeFilletRep::Variable(var_data));
        }
    }

    // Detect and build all N >= 3 vertex blends (exact Sphere fast path for 3-edge uniform
    // planar corners, general G1 setback blends for unequal/variable/curved/N>=4 corners).
    let (corner_spheres, setback_blends) = detect_and_build_vertex_blends(
        model,
        &info,
        &target_geoms,
        &remaining_indices,
        &edge_reps,
        &law_map,
    )?;

    for corner in &corner_spheres {
        generated_faces.push(corner.face.clone());
    }

    // Collect per-edge endpoint setbacks and emit setback corner patches and face trims.
    let mut edge_setbacks: BTreeMap<(EdgeId, VertexId), f64> = BTreeMap::new();
    for blend in &setback_blends {
        for (&eid, &s_cut) in &blend.edge_setbacks {
            edge_setbacks.insert((eid, blend.vertex), s_cut);
        }
        let v_pt = model.vertex_point(blend.vertex)?;
        for (fid, curve, range) in &blend.face_setback_trims {
            touched_faces.insert(*fid);
            trims_per_face
                .entry(*fid)
                .or_default()
                .push(TrimCurveInput {
                    curve3d: curve.clone(),
                    t_range: *range,
                    pcurve_hint: None,
                });
            drop_pts_per_face.entry(*fid).or_default().push(v_pt);
        }
        generated_faces.extend(blend.patch_faces.iter().cloned());
    }

    for &idx in &remaining_indices {
        let tg = &target_geoms[idx];
        let e = model
            .edges
            .get(tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;

        touched_faces.insert(tg.f1);
        touched_faces.insert(tg.f2);
        push_edge_drop_samples(model, e, &mut drop_pts_per_face, &[tg.f1, tg.f2])?;

        let start_setback = edge_setbacks.get(&(tg.edge_id, e.start)).copied();
        let end_setback = edge_setbacks.get(&(tg.edge_id, e.end)).copied();

        match edge_reps.get(&tg.edge_id) {
            Some(EdgeFilletRep::PlanePlane(pp_data)) => {
                emit_plane_plane_fillet(
                    model,
                    &info,
                    tg,
                    e,
                    pp_data,
                    &plane_plane_cyls,
                    &corner_spheres,
                    start_setback,
                    end_setback,
                    &mut trims_per_face,
                    &mut drop_pts_per_face,
                    &mut concave_pockets_per_face,
                    &mut touched_faces,
                    &mut generated_faces,
                )?;
            }
            Some(EdgeFilletRep::Variable(var_data)) => {
                emit_variable_fillet(
                    model,
                    &info,
                    tg,
                    e,
                    var_data,
                    start_setback,
                    end_setback,
                    &mut trims_per_face,
                    &mut drop_pts_per_face,
                    &mut concave_pockets_per_face,
                    &mut touched_faces,
                    &mut generated_faces,
                )?;
            }
            None => {
                return Err(BrepError::InvalidEntityId(format!(
                    "missing fillet representation for edge {:?}",
                    tg.edge_id
                )));
            }
        }
    }

    finalize_feature_solid(
        model,
        &info,
        &target_ids,
        &touched_faces,
        &trims_per_face,
        &drop_pts_per_face,
        &concave_pockets_per_face,
        generated_faces,
    )
}

fn collect_solid_topology_info(
    model: &BrepModel,
    solid_id: SolidId,
) -> Result<SolidTopologyInfo, BrepError> {
    let _ = model.check_manifold_and_euler(solid_id)?;
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;

    let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
    shell_ids.push(solid.outer_shell);
    shell_ids.extend_from_slice(&solid.inner_shells);

    let mut faces = Vec::new();
    let mut face_sigs = BTreeMap::new();
    let mut seen_edges = BTreeSet::new();
    let mut edges = Vec::new();
    let mut input_edges = Vec::new();
    let mut edge_coedge_map: BTreeMap<EdgeId, Vec<(FaceId, CoEdgeId, bool)>> = BTreeMap::new();
    let mut vertex_edges: BTreeMap<VertexId, Vec<EdgeId>> = BTreeMap::new();
    let mut vertex_faces: BTreeMap<VertexId, Vec<FaceId>> = BTreeMap::new();

    for sid in shell_ids {
        let sh = model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
        for &fid in &sh.faces {
            faces.push(fid);
            let (kind, normal, centroid, area) = model.face_centroid_and_area(fid)?;
            face_sigs.insert(
                fid,
                FaceSignature {
                    kind,
                    normal,
                    centroid,
                    area,
                },
            );
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in model.loop_coedges(lid)? {
                    let ce = model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    edge_coedge_map
                        .entry(ce.edge)
                        .or_default()
                        .push((fid, ce_id, ce.sense));
                    let e = model.edges.get(ce.edge).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                    })?;
                    for vid in [e.start, e.end] {
                        let vf = vertex_faces.entry(vid).or_default();
                        if !vf.contains(&fid) {
                            vf.push(fid);
                        }
                    }
                    if seen_edges.insert(ce.edge) {
                        edges.push(ce.edge);
                        input_edges.push(CurvedInputEdge {
                            tag: TopoTag::from_edge(0, ce.edge),
                            curve: e.curve.clone(),
                            t_range: e.t_range,
                        });
                        vertex_edges.entry(e.start).or_default().push(ce.edge);
                        if e.end != e.start {
                            vertex_edges.entry(e.end).or_default().push(ce.edge);
                        }
                    }
                }
            }
        }
    }

    let mut edge_adj = BTreeMap::new();
    for (eid, list) in edge_coedge_map {
        if list.len() == 2 {
            edge_adj.insert(eid, [list[0], list[1]]);
        }
    }

    Ok(SolidTopologyInfo {
        faces,
        face_sigs,
        edges,
        input_edges,
        edge_adj,
        vertex_edges,
        vertex_faces,
    })
}

fn validate_target_edges(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    edges: &[EdgeId],
) -> Result<Vec<EdgeId>, BrepError> {
    if edges.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "chamfer_edges / fillet_edges requires at least one edge".to_string(),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(edges.len());
    for &eid in edges {
        if !model.edges.contains(eid) {
            return Err(BrepError::InvalidEntityId(format!("missing edge {eid:?}")));
        }
        let Some(adj) = info.edge_adj.get(&eid) else {
            return Err(BrepError::InvalidEntityId(format!(
                "edge {eid:?} does not belong to solid or is non-manifold"
            )));
        };
        if adj[0].0 == adj[1].0 {
            return Err(BrepError::DegenerateTopology(format!(
                "cannot chamfer or fillet seam edge {eid:?}"
            )));
        }
        if seen.insert(eid) {
            out.push(eid);
        }
    }
    Ok(out)
}

fn analyze_target_edges(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    edges: &[EdgeId],
) -> Result<Vec<TargetEdgeGeom>, BrepError> {
    let mut out = Vec::with_capacity(edges.len());
    for &eid in edges {
        let adj = info
            .edge_adj
            .get(&eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing adj for {eid:?}")))?;
        let (f1_id, _, sense1) = adj[0];
        let (f2_id, _, _) = adj[1];
        let f1 = model
            .faces
            .get(f1_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
        let f2 = model
            .faces
            .get(f2_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;

        let (t0, t1) = e.t_range;
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 + 1e-12 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {eid:?} has degenerate parameter range ({t0}, {t1})"
            )));
        }
        let t_mid = 0.5 * (t0 + t1);
        let p_mid = e.curve.try_eval(t_mid)?;
        let p_start = model.vertex_point(e.start)?;
        let p_end = model.vertex_point(e.end)?;
        if dist3(p_start, p_mid) + dist3(p_mid, p_end) <= 1e-12 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {eid:?} has zero arc length"
            )));
        }
        let t_e = e.curve.tangent(t_mid)?;
        let dir1 = if sense1 { t_e } else { neg3(t_e) };

        let (u1, v1) = f1.surface.uv_project(p_mid)?;
        let (u2, v2) = f2.surface.uv_project(p_mid)?;
        let raw_n1 = f1.surface.try_normal(u1, v1)?;
        let raw_n2 = f2.surface.try_normal(u2, v2)?;
        let n1 = if f1.sense { raw_n1 } else { neg3(raw_n1) };
        let n2 = if f2.sense { raw_n2 } else { neg3(raw_n2) };

        if norm3(cross3(n1, n2)) <= 1e-7 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {eid:?} is smooth/tangent and cannot be chamfered or filleted"
            )));
        }
        let m1 = normalize3(cross3(n1, dir1), "inward m1")?;
        let m2 = normalize3(cross3(dir1, n2), "inward m2")?;
        let is_convex = dot3(cross3(n1, n2), dir1) > 0.0;

        let conv_sign = if is_convex { -1.0 } else { 1.0 };
        let s1_sign = conv_sign * if f1.sense { 1.0 } else { -1.0 };
        let s2_sign = conv_sign * if f2.sense { 1.0 } else { -1.0 };

        out.push(TargetEdgeGeom {
            edge_id: eid,
            f1: f1_id,
            f2: f2_id,
            is_convex,
            s1_sign,
            s2_sign,
            n1_mid: n1,
            n2_mid: n2,
            m1_mid: m1,
            m2_mid: m2,
            dir1_mid: dir1,
            p_mid,
        });
    }
    Ok(out)
}

fn max_law_radius(law: &RadiusLaw) -> Result<f64, BrepError> {
    if let Some(r) = law.constant_value() {
        let eval_r = law.evaluate(0.0)?;
        if !r.is_finite() || r <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "fillet radius must be finite and positive, got {r}"
            )));
        }
        return Ok(eval_r.max(r));
    }
    let samples = 17usize;
    let mut r_max = 0.0_f64;
    for k in 0..samples {
        let t = (k as f64) / ((samples - 1) as f64);
        let r = law.evaluate(t)?;
        r_max = r_max.max(r);
    }
    if !r_max.is_finite() || r_max <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "fillet radius law produced non-positive or non-finite maximum {r_max}"
        )));
    }
    Ok(r_max)
}

fn edge_tan_half_dihedral(tg: &TargetEdgeGeom) -> Result<f64, BrepError> {
    check_finite3(tg.n1_mid, "edge normal n1")?;
    check_finite3(tg.n2_mid, "edge normal n2")?;
    let l1 = norm3(tg.n1_mid);
    let l2 = norm3(tg.n2_mid);
    if l1 <= 1e-12 || l2 <= 1e-12 {
        return Err(BrepError::DegenerateTopology(format!(
            "degenerate face normal at edge {:?}",
            tg.edge_id
        )));
    }
    let cos_phi = (dot3(tg.n1_mid, tg.n2_mid) / (l1 * l2)).clamp(-0.999_999, 1.0);
    let tan_sq = ((1.0 - cos_phi) / (1.0 + cos_phi)).max(0.0);
    Ok(tan_sq.sqrt())
}

fn update_plane_clearance_segment(
    p_a: [f64; 3],
    p_b: [f64; 3],
    edge_id: EdgeId,
    p_mid: [f64; 3],
    e_dir: [f64; 3],
    m_dir: [f64; 3],
    best: &mut Option<(f64, EdgeId)>,
) -> Result<(), BrepError> {
    check_finite3(p_a, "face boundary segment start")?;
    check_finite3(p_b, "face boundary segment end")?;
    let da = sub3(p_a, p_mid);
    let db = sub3(p_b, p_mid);
    let xa = dot3(da, e_dir);
    let ya = dot3(da, m_dir);
    let xb = dot3(db, e_dir);
    let yb = dot3(db, m_dir);
    let dx = xb - xa;
    let y_hit = if dx.abs() > 1e-12 {
        if (xa <= 1e-9 && xb >= -1e-9) || (xb <= 1e-9 && xa >= -1e-9) {
            let t = (-xa / dx).clamp(0.0, 1.0);
            Some(ya + t * (yb - ya))
        } else {
            None
        }
    } else if xa.abs() <= 1e-9 {
        let y_min = ya.min(yb);
        let y_max = ya.max(yb);
        if y_min > 1e-7 {
            Some(y_min)
        } else if y_max > 1e-7 {
            Some(y_max)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(yh) = y_hit
        && yh.is_finite()
        && yh > 1e-7
        && best.is_none_or(|(b_dist, _)| yh < b_dist)
    {
        *best = Some((yh, edge_id));
    }
    Ok(())
}

fn compute_face_inward_clearance(
    model: &BrepModel,
    face_id: FaceId,
    self_edge: EdgeId,
    p_mid: [f64; 3],
    e_dir: [f64; 3],
    m_dir: [f64; 3],
) -> Result<Option<(f64, EdgeId)>, BrepError> {
    check_finite3(p_mid, "clearance midpoint")?;
    check_finite3(e_dir, "clearance edge direction")?;
    check_finite3(m_dir, "clearance inward direction")?;
    if norm3(e_dir) <= 1e-12 || norm3(m_dir) <= 1e-12 {
        return Err(BrepError::DegenerateTopology(format!(
            "degenerate clearance frame on face {face_id:?}"
        )));
    }
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    match &face.surface {
        Surface::Plane { .. } => {
            let mut best: Option<(f64, EdgeId)> = None;
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in model.loop_coedges(lid)? {
                    let ce = model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    if ce.edge == self_edge {
                        continue;
                    }
                    let edge = model.edges.get(ce.edge).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                    })?;
                    if matches!(edge.curve, Curve::Line { .. }) {
                        let p_a = model.vertex_point(edge.start)?;
                        let p_b = model.vertex_point(edge.end)?;
                        update_plane_clearance_segment(
                            p_a, p_b, ce.edge, p_mid, e_dir, m_dir, &mut best,
                        )?;
                    } else {
                        let segs = 16usize;
                        let (t0, t1) = edge.t_range;
                        if !t0.is_finite() || !t1.is_finite() {
                            return Err(BrepError::DegenerateTopology(format!(
                                "non-finite curve parameter range ({t0}, {t1}) on edge {:?}",
                                ce.edge
                            )));
                        }
                        let mut p_prev = edge.curve.try_eval(t0)?;
                        for k in 1..=segs {
                            let t = t0 + (t1 - t0) * ((k as f64) / (segs as f64));
                            let p_cur = edge.curve.try_eval(t)?;
                            update_plane_clearance_segment(
                                p_prev, p_cur, ce.edge, p_mid, e_dir, m_dir, &mut best,
                            )?;
                            p_prev = p_cur;
                        }
                    }
                }
            }
            Ok(best)
        }
        Surface::Cylinder { axis, .. } if dot3(m_dir, *axis).abs() > 1.0 - 1e-6 => {
            let mut best: Option<(f64, EdgeId)> = None;
            for ce_id in model.loop_coedges(face.outer_loop)? {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                if ce.edge == self_edge {
                    continue;
                }
                let edge = model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                for vid in [edge.start, edge.end] {
                    let pt = model.vertex_point(vid)?;
                    check_finite3(pt, "cylinder boundary vertex")?;
                    let y = dot3(sub3(pt, p_mid), m_dir);
                    if y.is_finite() && y > 1e-7 && best.is_none_or(|(b_dist, _)| y < b_dist) {
                        best = Some((y, ce.edge));
                    }
                }
            }
            Ok(best)
        }
        _ => Ok(None),
    }
}

fn validate_fillet_radii(
    model: &BrepModel,
    target_geoms: &[TargetEdgeGeom],
    law_map: &BTreeMap<EdgeId, RadiusLaw>,
) -> Result<(), BrepError> {
    let mut target_tan: BTreeMap<EdgeId, f64> = BTreeMap::new();
    let mut target_req: BTreeMap<EdgeId, f64> = BTreeMap::new();
    for tg in target_geoms {
        let law = law_map.get(&tg.edge_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing radius law for {:?}", tg.edge_id))
        })?;
        target_tan.insert(tg.edge_id, edge_tan_half_dihedral(tg)?);
        target_req.insert(tg.edge_id, max_law_radius(law)?);
    }

    for tg in target_geoms {
        let req_r = *target_req.get(&tg.edge_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing requested radius for {:?}", tg.edge_id))
        })?;
        let tan_half = *target_tan.get(&tg.edge_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing dihedral tangent for {:?}", tg.edge_id))
        })?;
        if !tan_half.is_finite() || tan_half <= 1e-12 {
            continue;
        }

        let mut max_radius_mm = f64::INFINITY;
        for (fid, m_dir, s_sign) in [
            (tg.f1, tg.m1_mid, tg.s1_sign),
            (tg.f2, tg.m2_mid, tg.s2_sign),
        ] {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            if let Surface::Cylinder { radius: cyl_r, .. } = face.surface
                && s_sign < 0.0
            {
                if !cyl_r.is_finite() || cyl_r <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "degenerate cylinder radius {cyl_r} on face {fid:?}"
                    )));
                }
                max_radius_mm = max_radius_mm.min(cyl_r);
            }

            if let Some((span, hit_eid)) =
                compute_face_inward_clearance(model, fid, tg.edge_id, tg.p_mid, tg.dir1_mid, m_dir)?
            {
                let face_max_r = if let (Some(&opp_tan), Some(&opp_r)) =
                    (target_tan.get(&hit_eid), target_req.get(&hit_eid))
                {
                    if (req_r - opp_r).abs() < 1e-12 {
                        span / (tan_half + opp_tan)
                    } else {
                        ((span - opp_r * opp_tan) / tan_half).max(0.0)
                    }
                } else {
                    span / tan_half
                };
                max_radius_mm = max_radius_mm.min(face_max_r);
            }
        }

        if max_radius_mm.is_finite() && req_r >= max_radius_mm - 1e-9 {
            return Err(BrepError::BallDoesNotFit {
                edge_id: tg.edge_id,
                requested_radius: req_r,
                max_radius_mm,
            });
        }
    }
    Ok(())
}

fn validate_chamfer_distances(
    model: &BrepModel,
    target_geoms: &[TargetEdgeGeom],
    d1: f64,
    d2: f64,
) -> Result<(), BrepError> {
    if !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "chamfer distances must be finite and positive, got ({d1}, {d2})"
        )));
    }
    let target_set: BTreeSet<EdgeId> = target_geoms.iter().map(|tg| tg.edge_id).collect();
    let d_max = d1.max(d2);
    for tg in target_geoms {
        for (fid, m_dir, req_d) in [(tg.f1, tg.m1_mid, d1), (tg.f2, tg.m2_mid, d2)] {
            if let Some((span, hit_eid)) =
                compute_face_inward_clearance(model, fid, tg.edge_id, tg.p_mid, tg.dir1_mid, m_dir)?
            {
                let max_d = if target_set.contains(&hit_eid) {
                    if (d1 - d2).abs() < 1e-12 {
                        0.5 * span
                    } else {
                        (span - d_max).max(0.0)
                    }
                } else {
                    span
                };
                if req_d >= max_d - 1e-9 {
                    return Err(BrepError::BallDoesNotFit {
                        edge_id: tg.edge_id,
                        requested_radius: req_d,
                        max_radius_mm: max_d,
                    });
                }
            }
        }
    }
    Ok(())
}

fn push_edge_drop_samples(
    model: &BrepModel,
    edge: &crate::topology::Edge,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    face_ids: &[FaceId],
) -> Result<(), BrepError> {
    let (t0, t1) = edge.t_range;
    let samples = [
        model.vertex_point(edge.start)?,
        edge.curve.try_eval(t0 + 0.25 * (t1 - t0))?,
        edge.curve.try_eval(0.5 * (t0 + t1))?,
        edge.curve.try_eval(t0 + 0.75 * (t1 - t0))?,
        model.vertex_point(edge.end)?,
    ];
    for &fid in face_ids {
        drop_pts_per_face.entry(fid).or_default().extend(samples);
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct ConcaveCapPocket {
    vertex_pt: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    arc_curve: Curve,
    arc_range: (f64, f64),
}

#[allow(clippy::too_many_arguments)]
fn build_planar_chamfer(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    d1: f64,
    d2: f64,
    all_targets: &[TargetEdgeGeom],
    trims_per_face: &mut BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &mut BTreeMap<FaceId, Vec<ConcaveCapPocket>>,
    touched_faces: &mut BTreeSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let p_start = model.vertex_point(edge.start)?;
    let p_end = model.vertex_point(edge.end)?;
    let t_e = normalize3(sub3(p_end, p_start), "planar chamfer edge dir")?;
    let edge_len = norm3(sub3(p_end, p_start));

    let q1_mid = add3(tg.p_mid, scale3(tg.m1_mid, d1));
    let q2_mid = add3(tg.p_mid, scale3(tg.m2_mid, d2));
    let raw_n = normalize3(cross3(sub3(q2_mid, q1_mid), tg.dir1_mid), "chamfer normal")?;
    let chamf_n = if dot3(raw_n, add3(tg.n1_mid, tg.n2_mid)) >= 0.0 {
        raw_n
    } else {
        neg3(raw_n)
    };
    let chamf_surf = Surface::plane_with_u(q1_mid, chamf_n, t_e)?;

    let rail1 = Curve::line(q1_mid, t_e)?;
    let rail2 = Curve::line(q2_mid, t_e)?;
    let pad_t = edge_len * 0.5 + d1.max(d2) * 2.0 + 0.5;

    trims_per_face
        .entry(tg.f1)
        .or_default()
        .push(TrimCurveInput {
            curve3d: rail1.clone(),
            t_range: (-edge_len - pad_t, edge_len + pad_t),
            pcurve_hint: None,
        });
    trims_per_face
        .entry(tg.f2)
        .or_default()
        .push(TrimCurveInput {
            curve3d: rail2.clone(),
            t_range: (-edge_len - pad_t, edge_len + pad_t),
            pcurve_hint: None,
        });

    // Build generous base rectangle on chamfer surface and collect all end-cap / miter cuts.
    let (_u1, v1) = chamf_surf.uv_project(q1_mid)?;
    let (_u2, v2) = chamf_surf.uv_project(q2_mid)?;
    let v_lo = v1.min(v2) - d1.max(d2) - 0.5;
    let v_hi = v1.max(v2) + d1.max(d2) + 0.5;
    let u_s = chamf_surf
        .uv_project(add3(p_start, scale3(tg.m1_mid, d1)))?
        .0;
    let u_e = chamf_surf.uv_project(add3(p_end, scale3(tg.m1_mid, d1)))?.0;
    let u_lo = u_s.min(u_e) - pad_t;
    let u_hi = u_s.max(u_e) + pad_t;

    let mut chamf_trims: Vec<TrimCurveInput> = vec![
        TrimCurveInput {
            curve3d: rail1.clone(),
            t_range: (-edge_len - pad_t, edge_len + pad_t),
            pcurve_hint: None,
        },
        TrimCurveInput {
            curve3d: rail2.clone(),
            t_range: (-edge_len - pad_t, edge_len + pad_t),
            pcurve_hint: None,
        },
    ];

    let target_set: BTreeSet<EdgeId> = all_targets.iter().map(|t| t.edge_id).collect();
    let mut keep_test_filters: Vec<(Surface, f64)> = Vec::new();
    let keep_side_pt = scale3(add3(q1_mid, q2_mid), 0.5);

    // Handle endpoint terminations at edge.start and edge.end.
    for (vid, v_pt) in [(edge.start, p_start), (edge.end, p_end)] {
        let mut incident_chamfers = Vec::new();
        if let Some(ve) = info.vertex_edges.get(&vid) {
            for &other_eid in ve {
                if other_eid != tg.edge_id && target_set.contains(&other_eid) {
                    incident_chamfers.push(other_eid);
                }
            }
        }

        if incident_chamfers.is_empty() {
            // Single-edge termination on cap face(s) touching vid (other than f1, f2).
            let cap_faces: Vec<FaceId> = info
                .vertex_faces
                .get(&vid)
                .map(|vf| {
                    vf.iter()
                        .copied()
                        .filter(|&fid| fid != tg.f1 && fid != tg.f2)
                        .collect()
                })
                .unwrap_or_default();

            for cap_fid in cap_faces {
                let cap_face = model
                    .faces
                    .get(cap_fid)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing cap face".to_string()))?;
                touched_faces.insert(cap_fid);
                let branches =
                    intersect_surfaces_bounded(&chamf_surf, None, &cap_face.surface, None, 1e-9)?;
                for br in branches {
                    if let SsiBranch::Curve3d { curve, .. } = br {
                        let LinePlaneIntersection::Point { point: q1_end, .. } =
                            intersect_line_plane(&rail1, &cap_face.surface)?
                        else {
                            continue;
                        };
                        let LinePlaneIntersection::Point { point: q2_end, .. } =
                            intersect_line_plane(&rail2, &cap_face.surface)?
                        else {
                            continue;
                        };
                        let seg_curve = Curve::line(q1_end, sub3(q2_end, q1_end))?;
                        let seg_range = (0.0, norm3(sub3(q2_end, q1_end)));
                        let (t_v, _) = curve.project(v_pt)?;

                        chamf_trims.push(TrimCurveInput {
                            curve3d: curve,
                            t_range: (t_v - edge_len - pad_t, t_v + edge_len + pad_t),
                            pcurve_hint: None,
                        });
                        if tg.is_convex {
                            trims_per_face
                                .entry(cap_fid)
                                .or_default()
                                .push(TrimCurveInput {
                                    curve3d: seg_curve,
                                    t_range: seg_range,
                                    pcurve_hint: None,
                                });
                            drop_pts_per_face.entry(cap_fid).or_default().push(v_pt);
                        } else {
                            concave_pockets
                                .entry(cap_fid)
                                .or_default()
                                .push(ConcaveCapPocket {
                                    vertex_pt: v_pt,
                                    p1: q1_end,
                                    p2: q2_end,
                                    arc_curve: seg_curve,
                                    arc_range: seg_range,
                                });
                        }
                    }
                }
                let cap_n = cap_face.face_normal_at(0.0, 0.0);
                let wanted_sign = if dot3(sub3(keep_side_pt, v_pt), cap_n) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                keep_test_filters.push((Surface::plane(v_pt, cap_n)?, wanted_sign));
            }
        } else {
            // Intersect with neighboring chamfer planes meeting at vid.
            for other_eid in incident_chamfers {
                if let Some(other_tg) = all_targets.iter().find(|t| t.edge_id == other_eid) {
                    let oq1 = add3(other_tg.p_mid, scale3(other_tg.m1_mid, d1));
                    let oq2 = add3(other_tg.p_mid, scale3(other_tg.m2_mid, d2));
                    let oraw_n =
                        normalize3(cross3(sub3(oq2, oq1), other_tg.dir1_mid), "other chamf n")?;
                    let ochamf_n = if dot3(oraw_n, add3(other_tg.n1_mid, other_tg.n2_mid)) >= 0.0 {
                        oraw_n
                    } else {
                        neg3(oraw_n)
                    };
                    let other_surf = Surface::plane(oq1, ochamf_n)?;
                    for br in intersect_surfaces(&chamf_surf, &other_surf)? {
                        if let SsiBranch::Curve3d { curve, .. } = br {
                            let (t_v, _) = curve.project(v_pt)?;
                            chamf_trims.push(TrimCurveInput {
                                curve3d: curve,
                                t_range: (t_v - edge_len - pad_t, t_v + edge_len + pad_t),
                                pcurve_hint: None,
                            });
                        }
                    }
                    let wanted_sign = if other_tg.is_convex { -1.0 } else { 1.0 };
                    keep_test_filters.push((other_surf, wanted_sign));
                }
            }

            // If a non-chamfered face also touches vid (2 chamfered edges at a 3-valent corner),
            // trim it by the intersection with this chamfer plane.
            if let Some(vf) = info.vertex_faces.get(&vid) {
                for &cap_fid in vf {
                    if cap_fid == tg.f1 || cap_fid == tg.f2 {
                        continue;
                    }
                    let cap_face = model.faces.get(cap_fid).ok_or_else(|| {
                        BrepError::InvalidEntityId("missing 3rd face".to_string())
                    })?;
                    if cap_face.surface.kind() == SurfaceKind::Plane {
                        for br in intersect_surfaces(&chamf_surf, &cap_face.surface)? {
                            if let SsiBranch::Curve3d { curve, .. } = br {
                                let (t_v, _) = curve.project(v_pt)?;
                                touched_faces.insert(cap_fid);
                                trims_per_face
                                    .entry(cap_fid)
                                    .or_default()
                                    .push(TrimCurveInput {
                                        curve3d: curve,
                                        t_range: (t_v - edge_len - pad_t, t_v + edge_len + pad_t),
                                        pcurve_hint: None,
                                    });
                                drop_pts_per_face.entry(cap_fid).or_default().push(v_pt);
                            }
                        }
                    }
                }
            }
        }
    }

    let rect_outer = build_plane_rect_loop(&chamf_surf, u_lo, u_hi, v_lo, v_hi)?;
    let regions = split_uv_loops_internal(&chamf_surf, &rect_outer, &[], true, &chamf_trims)?;
    let mut best_region = None;
    let mut best_dist = f64::INFINITY;
    for reg in regions {
        let p = chamf_surf.try_eval(reg.interior_uv[0], reg.interior_uv[1])?;
        let mut valid = true;
        for &(ref filter_plane, wanted_sign) in &keep_test_filters {
            if let Surface::Plane { origin, normal, .. } = filter_plane {
                let signed = dot3(sub3(p, *origin), *normal);
                if (wanted_sign < 0.0 && signed > 1e-6) || (wanted_sign > 0.0 && signed < -1e-6) {
                    valid = false;
                    break;
                }
            }
        }
        if !valid {
            continue;
        }
        let d = norm3(sub3(p, keep_side_pt));
        if d < best_dist {
            best_dist = d;
            best_region = Some(reg);
        }
    }
    let chosen = best_region.ok_or_else(|| {
        BrepError::BooleanError("failed to extract bounded planar chamfer face".to_string())
    })?;

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: chamf_surf,
        sense: true,
        outer: chosen.outer,
        inners: chosen.inners,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_curved_chamfer(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    s1: &Surface,
    s2: &Surface,
    d1: f64,
    d2: f64,
    trims_per_face: &mut BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    touched_faces: &mut BTreeSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let (t0, t1) = edge.t_range;
    let is_closed = edge.start == edge.end;
    let adj = info
        .edge_adj
        .get(&tg.edge_id)
        .ok_or_else(|| BrepError::InvalidEntityId("missing edge adj".to_string()))?;
    let sense1 = adj[0].2;
    let f1 = model
        .faces
        .get(tg.f1)
        .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
    let f2 = model
        .faces
        .get(tg.f2)
        .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;

    let n = 33usize;
    let mut ts = Vec::with_capacity(n);
    let mut q1_pts = Vec::with_capacity(n);
    let mut q2_pts = Vec::with_capacity(n);
    for k in 0..n {
        let frac = (k as f64) / ((n - 1) as f64);
        let t = if k + 1 == n {
            t1
        } else {
            t0 + frac * (t1 - t0)
        };
        let p = edge.curve.try_eval(t)?;
        let tan = edge.curve.tangent(t)?;
        let dir1 = if sense1 { tan } else { neg3(tan) };
        let (u1, v1) = s1.uv_project(p)?;
        let (u2, v2) = s2.uv_project(p)?;
        let n1 = f1.face_normal_at(u1, v1);
        let n2 = f2.face_normal_at(u2, v2);
        let m1 = normalize3(cross3(n1, dir1), "curved m1")?;
        let m2 = normalize3(cross3(dir1, n2), "curved m2")?;
        q1_pts.push(geodesic_setback_point(s1, p, m1, d1)?);
        q2_pts.push(geodesic_setback_point(s2, p, m2, d2)?);
        ts.push(t);
    }

    let (r1_curve, r2_curve, r_range, ruled_surf) = if let Curve::Circle {
        center,
        axis,
        ref_dir,
        ..
    } = edge.curve
        && is_closed
    {
        let z1 = dot3(sub3(q1_pts[0], center), axis);
        let z2 = dot3(sub3(q2_pts[0], center), axis);
        let c1 = add3(center, scale3(axis, z1));
        let c2 = add3(center, scale3(axis, z2));
        let perp1 = sub3(q1_pts[0], c1);
        let perp2 = sub3(q2_pts[0], c2);
        let rad1 = norm3(perp1);
        let rad2 = norm3(perp2);
        let r1_dir = if rad1 > 1e-12 {
            scale3(perp1, 1.0 / rad1)
        } else {
            ref_dir
        };
        let r2_dir = if rad2 > 1e-12 {
            scale3(perp2, 1.0 / rad2)
        } else {
            r1_dir
        };
        let arc1 = NurbsCurve::circle_arc(c1, r1_dir, cross3(axis, r1_dir), rad1, 0.0, TAU)?;
        let arc2 = NurbsCurve::circle_arc(c2, r2_dir, cross3(axis, r2_dir), rad2, 0.0, TAU)?;
        let ruled = ruled_nurbs_from_compatible_curves(&arc1, &arc2)?;
        (
            Curve::circle(c1, axis, Some(r1_dir), rad1)?,
            Curve::circle(c2, axis, Some(r2_dir), rad2)?,
            (0.0, TAU),
            Surface::nurbs(ruled),
        )
    } else {
        let nc1 = crate::trim::interpolate_3d_with_params(&q1_pts, &ts, 3)?;
        let nc2 = crate::trim::interpolate_3d_with_params(&q2_pts, &ts, 3)?;
        let ruled = ruled_nurbs_from_compatible_curves(&nc1, &nc2)?;
        (
            Curve::Nurbs(nc1),
            Curve::Nurbs(nc2),
            (t0, t1),
            Surface::nurbs(ruled),
        )
    };

    trims_per_face
        .entry(tg.f1)
        .or_default()
        .push(TrimCurveInput {
            curve3d: r1_curve.clone(),
            t_range: r_range,
            pcurve_hint: None,
        });
    trims_per_face
        .entry(tg.f2)
        .or_default()
        .push(TrimCurveInput {
            curve3d: r2_curve.clone(),
            t_range: r_range,
            pcurve_hint: None,
        });

    let Surface::Nurbs(ns) = &ruled_surf else {
        return Err(BrepError::UnsupportedSurface(
            "expected NurbsSurface".to_string(),
        ));
    };
    let (u_dom0, u_dom1) = ns.domain_u();
    let n_mid = ruled_surf.try_normal(0.5 * (u_dom0 + u_dom1), 0.5)?;
    let chamf_sense = dot3(n_mid, add3(tg.n1_mid, tg.n2_mid)) > 0.0;

    let mut outer = if is_closed {
        let v_seam = Curve::line(q1_pts[0], sub3(q2_pts[0], q1_pts[0]))?;
        let v_len = norm3(sub3(q2_pts[0], q1_pts[0]));
        vec![
            make_trimmed_seg(&ruled_surf, r1_curve, r_range, true)?,
            make_trimmed_seg(&ruled_surf, v_seam.clone(), (0.0, v_len), true)?,
            make_trimmed_seg(&ruled_surf, r2_curve, r_range, false)?,
            make_trimmed_seg(&ruled_surf, v_seam, (0.0, v_len), false)?,
        ]
    } else {
        let p_s1 = q1_pts[0];
        let p_s2 = q2_pts[0];
        let p_e1 = q1_pts[n - 1];
        let p_e2 = q2_pts[n - 1];
        let cap_s = Curve::line(p_s1, sub3(p_s2, p_s1))?;
        let cap_e = Curve::line(p_e1, sub3(p_e2, p_e1))?;
        let len_s = norm3(sub3(p_s2, p_s1));
        let len_e = norm3(sub3(p_e2, p_e1));

        for (vid, c_cap, c_range) in [
            (edge.start, cap_s.clone(), (0.0, len_s)),
            (edge.end, cap_e.clone(), (0.0, len_e)),
        ] {
            if let Some(vf) = info.vertex_faces.get(&vid) {
                let v_pt = model.vertex_point(vid)?;
                for &cap_fid in vf {
                    if cap_fid == tg.f1 || cap_fid == tg.f2 {
                        continue;
                    }
                    touched_faces.insert(cap_fid);
                    trims_per_face
                        .entry(cap_fid)
                        .or_default()
                        .push(TrimCurveInput {
                            curve3d: c_cap.clone(),
                            t_range: c_range,
                            pcurve_hint: None,
                        });
                    drop_pts_per_face.entry(cap_fid).or_default().push(v_pt);
                }
            }
        }
        vec![
            make_trimmed_seg(&ruled_surf, r1_curve, r_range, true)?,
            make_trimmed_seg(&ruled_surf, cap_e, (0.0, len_e), true)?,
            make_trimmed_seg(&ruled_surf, r2_curve, r_range, false)?,
            make_trimmed_seg(&ruled_surf, cap_s, (0.0, len_s), false)?,
        ]
    };

    if !chamf_sense {
        reverse_trimmed_loop(&mut outer);
    }

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: ruled_surf,
        sense: chamf_sense,
        outer,
        inners: Vec::new(),
    });
    Ok(())
}

fn geodesic_setback_point(
    surf: &Surface,
    start_p3: [f64; 3],
    inward_dir: [f64; 3],
    distance: f64,
) -> Result<[f64; 3], BrepError> {
    if matches!(surf, Surface::Plane { .. }) {
        return Ok(add3(start_p3, scale3(inward_dir, distance)));
    }
    let steps = 16usize;
    let ds = distance / (steps as f64);
    let mut p = start_p3;
    let mut dir = inward_dir;
    for _ in 0..steps {
        let p_guess = add3(p, scale3(dir, ds));
        let (u, v) = surf.uv_project(p_guess)?;
        let p_next = surf.try_eval(u, v)?;
        let n_next = surf.try_normal(u, v)?;
        let step_vec = sub3(p_next, p);
        let proj = sub3(step_vec, scale3(n_next, dot3(step_vec, n_next)));
        if norm3(proj) > 1e-13 {
            dir = normalize3(proj, "geodesic step dir")?;
        }
        p = p_next;
    }
    Ok(p)
}

fn ruled_nurbs_from_compatible_curves(
    c1: &NurbsCurve,
    c2: &NurbsCurve,
) -> Result<NurbsSurface, BrepError> {
    let ctrl1 = c1.control_points();
    let ctrl2 = c2.control_points();
    if ctrl1.len() != ctrl2.len() || c1.degree() != c2.degree() {
        return Err(BrepError::Nurbs(
            "ruled surface curves must share degree and control-point count".to_string(),
        ));
    }
    let num_u = ctrl1.len();
    let mut ctrl = Vec::with_capacity(num_u * 2);
    for (p1, p2) in ctrl1.iter().zip(ctrl2.iter()) {
        ctrl.push(*p1);
        ctrl.push(*p2);
    }
    Ok(NurbsSurface::new(
        c1.degree(),
        1,
        c1.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        num_u,
        2,
        ctrl,
    )?)
}

fn make_trimmed_seg(
    surf: &Surface,
    curve3d: Curve,
    t_range: (f64, f64),
    sense: bool,
) -> Result<TrimmedEdgeSegment, BrepError> {
    let pc = build_synchronized_pcurve(surf, &curve3d, t_range, None)?;
    let (t_s, t_e) = if sense {
        (t_range.0, t_range.1)
    } else {
        (t_range.1, t_range.0)
    };
    let start_uv = pc.eval(t_s)?;
    let end_uv = pc.eval(t_e)?;
    let start_p3 = curve3d.try_eval(t_s)?;
    let end_p3 = curve3d.try_eval(t_e)?;
    Ok(TrimmedEdgeSegment {
        curve3d: Some(curve3d),
        t_range,
        pcurve: pc,
        start_uv,
        end_uv,
        start_p3,
        end_p3,
        sense,
        is_virtual_pole: false,
    })
}

fn build_plane_rect_loop(
    plane: &Surface,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
) -> Result<Vec<RawUvSeg>, BrepError> {
    let corners_uv = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
    let mut out = Vec::with_capacity(4);
    for i in 0..4 {
        let a_uv = corners_uv[i];
        let b_uv = corners_uv[(i + 1) % 4];
        let p_a = plane.try_eval(a_uv[0], a_uv[1])?;
        let p_b = plane.try_eval(b_uv[0], b_uv[1])?;
        let len = norm3(sub3(p_b, p_a));
        let c3 = Curve::line(p_a, sub3(p_b, p_a))?;
        let dir2 = [(b_uv[0] - a_uv[0]) / len, (b_uv[1] - a_uv[1]) / len];
        out.push(RawUvSeg {
            curve3d: Some(c3),
            t_range: (0.0, len),
            pcurve: crate::surface::Curve2d::Line {
                origin: a_uv,
                dir: dir2,
            },
            start_uv: a_uv,
            end_uv: b_uv,
            is_virtual_pole: false,
            is_boundary: true,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fillet Fast Paths: Plane-Plane Cylinder, Plane-Cylinder Torus, 3-Edge Sphere
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PlanePlaneFilletData {
    p_spine: [f64; 3],
    t_spine: [f64; 3],
    cyl_surf: Surface,
    cyl_sense: bool,
    theta: f64,
    rail1: Curve,
    rail2: Curve,
    q1_mid: [f64; 3],
}

fn compute_plane_plane_fillet_data(
    tg: &TargetEdgeGeom,
    s1: &Surface,
    s2: &Surface,
    radius: f64,
) -> Result<PlanePlaneFilletData, BrepError> {
    let off1 = s1.offset(tg.s1_sign * radius)?;
    let off2 = s2.offset(tg.s2_sign * radius)?;
    let branches = intersect_surfaces(&off1, &off2)?;
    let spine_line = branches
        .into_iter()
        .find_map(|b| match b {
            SsiBranch::Curve3d { curve, .. } => Some(curve),
            _ => None,
        })
        .ok_or_else(|| BrepError::BooleanError("offset planes failed to intersect".to_string()))?;
    let Curve::Line {
        origin: _,
        dir: spine_d,
    } = spine_line
    else {
        return Err(BrepError::BooleanError(
            "expected Line spine from offset planes".to_string(),
        ));
    };

    let (Surface::Plane { normal: sn1, .. }, Surface::Plane { normal: sn2, .. }) = (s1, s2) else {
        return Err(BrepError::UnsupportedSurface("expected Planes".to_string()));
    };
    let (_, p_spine) = spine_line.project(tg.p_mid)?;
    let q1_mid = sub3(p_spine, scale3(*sn1, tg.s1_sign * radius));
    let q2_mid = sub3(p_spine, scale3(*sn2, tg.s2_sign * radius));

    let u1_dir = normalize3(sub3(q1_mid, p_spine), "cyl fillet u1")?;
    let u2_dir = normalize3(sub3(q2_mid, p_spine), "cyl fillet u2")?;
    let sin_th = dot3(cross3(spine_d, u1_dir), u2_dir);
    let cos_th = dot3(u1_dir, u2_dir);
    let mut theta = sin_th.atan2(cos_th);
    let mut t_spine = spine_d;
    if theta < 0.0 {
        t_spine = neg3(spine_d);
        theta = -theta;
    }

    let cyl_surf = Surface::cylinder(p_spine, t_spine, Some(u1_dir), radius)?;
    let cyl_n = cyl_surf.normal(0.5 * theta, 0.0);
    let cyl_sense = dot3(cyl_n, add3(tg.n1_mid, tg.n2_mid)) > 0.0;
    let rail1 = Curve::line(q1_mid, t_spine)?;
    let rail2 = Curve::line(q2_mid, t_spine)?;

    Ok(PlanePlaneFilletData {
        p_spine,
        t_spine,
        cyl_surf,
        cyl_sense,
        theta,
        rail1,
        rail2,
        q1_mid,
    })
}

#[derive(Debug, Clone)]
struct CornerSphereData {
    vertex: VertexId,
    center: [f64; 3],
    edges: [EdgeId; 3],
    face: SurvivingCurvedFace,
}

type CurveSpan = (Curve, (f64, f64));
type HalfCirclePair = (CurveSpan, CurveSpan);
type TorusRingGrouping = (Vec<(PlaneCylinderRingGroup, f64)>, Vec<usize>);
type RollingBallSolveResult = ([f64; 4], [f64; 3], [f64; 3], [f64; 3]);
type RollingBallResidual = ([f64; 4], [f64; 3], [f64; 3]);

#[derive(Debug, Clone)]
struct VertexSetbackBlend {
    vertex: VertexId,
    edge_setbacks: BTreeMap<EdgeId, f64>,
    face_setback_trims: Vec<(FaceId, Curve, (f64, f64))>,
    patch_faces: Vec<SurvivingCurvedFace>,
}

fn detect_and_build_vertex_blends(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    target_geoms: &[TargetEdgeGeom],
    remaining_indices: &[usize],
    edge_reps: &BTreeMap<EdgeId, EdgeFilletRep>,
    law_map: &BTreeMap<EdgeId, RadiusLaw>,
) -> Result<(Vec<CornerSphereData>, Vec<VertexSetbackBlend>), BrepError> {
    let rem_set: BTreeSet<EdgeId> = remaining_indices
        .iter()
        .map(|&idx| target_geoms[idx].edge_id)
        .collect();
    let target_map: BTreeMap<EdgeId, &TargetEdgeGeom> = target_geoms
        .iter()
        .filter(|t| rem_set.contains(&t.edge_id))
        .map(|t| (t.edge_id, t))
        .collect();

    let mut spheres = Vec::new();
    let mut setbacks = Vec::new();

    for (&vid, ve) in &info.vertex_edges {
        if ve.len() < 3 {
            continue;
        }
        let mut tgs = Vec::with_capacity(ve.len());
        let mut all_targets = true;
        for &eid in ve {
            if let Some(&tg) = target_map.get(&eid) {
                tgs.push(tg);
            } else {
                all_targets = false;
                break;
            }
        }
        if !all_targets || tgs.len() < 3 {
            continue;
        }

        // Fast path: N == 3, all adjacent faces are Plane, uniform constant radius, uniform convexity.
        let mut used_sphere = false;
        if tgs.len() == 3
            && tgs.iter().all(|t| t.is_convex == tgs[0].is_convex)
            && tgs.iter().all(|t| {
                matches!(
                    edge_reps.get(&t.edge_id),
                    Some(EdgeFilletRep::PlanePlane(_))
                )
            })
            && let Some(r0) = law_map
                .get(&tgs[0].edge_id)
                .and_then(RadiusLaw::constant_value)
            && tgs.iter().all(|t| {
                law_map
                    .get(&t.edge_id)
                    .and_then(RadiusLaw::constant_value)
                    .is_some_and(|r| (r - r0).abs() < 1e-9)
            })
            && let Some(sphere) = build_3edge_sphere_corner(model, vid, &tgs, r0)?
        {
            spheres.push(sphere);
            used_sphere = true;
        }

        if !used_sphere {
            let blend = build_n_edge_vertex_blend(model, vid, &tgs, edge_reps)?;
            setbacks.push(blend);
        }
    }

    Ok((spheres, setbacks))
}

fn build_3edge_sphere_corner(
    model: &BrepModel,
    vid: VertexId,
    tgs: &[&TargetEdgeGeom],
    radius: f64,
) -> Result<Option<CornerSphereData>, BrepError> {
    let mut faces_at_v = Vec::with_capacity(3);
    for tg in tgs {
        for fid in [tg.f1, tg.f2] {
            if !faces_at_v.contains(&fid) {
                faces_at_v.push(fid);
            }
        }
    }
    if faces_at_v.len() != 3 {
        return Ok(None);
    }

    let mut off_planes = Vec::with_capacity(3);
    let mut face_normals = Vec::with_capacity(3);
    for &fid in &faces_at_v {
        let f = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing corner face".to_string()))?;
        let Surface::Plane { normal: sn, .. } = f.surface else {
            return Ok(None);
        };
        let sign = if tgs[0].is_convex { -1.0 } else { 1.0 } * if f.sense { 1.0 } else { -1.0 };
        off_planes.push((sn, f.surface.offset(sign * radius)?, sign));
        face_normals.push(f.face_normal_at(0.0, 0.0));
    }

    let br = intersect_surfaces(&off_planes[0].1, &off_planes[1].1)?;
    let Some(SsiBranch::Curve3d { curve: l12, .. }) = br.into_iter().next() else {
        return Ok(None);
    };
    let LinePlaneIntersection::Point { point: c_sph, .. } =
        intersect_line_plane(&l12, &off_planes[2].1)?
    else {
        return Ok(None);
    };

    let u_vecs = [
        normalize3(
            sub3(
                sub3(c_sph, scale3(off_planes[0].0, off_planes[0].2 * radius)),
                c_sph,
            ),
            "sph u0",
        )?,
        normalize3(
            sub3(
                sub3(c_sph, scale3(off_planes[1].0, off_planes[1].2 * radius)),
                c_sph,
            ),
            "sph u1",
        )?,
        normalize3(
            sub3(
                sub3(c_sph, scale3(off_planes[2].0, off_planes[2].2 * radius)),
                c_sph,
            ),
            "sph u2",
        )?,
    ];
    let sum_n = add3(add3(face_normals[0], face_normals[1]), face_normals[2]);
    let expected_n = normalize3(sum_n, "corner sphere normal")?;
    let centroid_dir = normalize3(add3(add3(u_vecs[0], u_vecs[1]), u_vecs[2]), "sph center")?;
    let sph_axis = normalize3(cross3(centroid_dir, u_vecs[0]), "sph axis")?;
    let sph_ref = neg3(centroid_dir);
    let sph_surf = Surface::sphere(c_sph, sph_axis, Some(sph_ref), radius)?;

    let sph_sense = dot3(sph_surf.normal(PI, 0.0), expected_n) > 0.0;
    let ccw_order = dot3(
        cross3(sub3(u_vecs[1], u_vecs[0]), sub3(u_vecs[2], u_vecs[0])),
        expected_n,
    ) > 0.0;
    let ordered_idx = if ccw_order { [0, 1, 2] } else { [0, 2, 1] };

    let mut outer = Vec::with_capacity(3);
    for k in 0..3 {
        let i0 = ordered_idx[k];
        let i1 = ordered_idx[(k + 1) % 3];
        let ua = u_vecs[i0];
        let ub = u_vecs[i1];
        let arc_axis = normalize3(cross3(ua, ub), "sph arc axis")?;
        let angle = dot3(ua, ub).clamp(-1.0, 1.0).acos();
        let arc = Curve::circle(c_sph, arc_axis, Some(ua), radius)?;
        outer.push(make_trimmed_seg(&sph_surf, arc, (0.0, angle), true)?);
    }

    Ok(Some(CornerSphereData {
        vertex: vid,
        center: c_sph,
        edges: [tgs[0].edge_id, tgs[1].edge_id, tgs[2].edge_id],
        face: SurvivingCurvedFace {
            evo_tag: TopoTag::from_vertex(0, vid),
            evo_kind: EvolutionKind::Generated,
            surface: sph_surf,
            sense: sph_sense,
            outer,
            inners: Vec::new(),
        },
    }))
}

#[derive(Debug, Clone)]
struct IncidentEdgeCycleItem<'a> {
    tg: &'a TargetEdgeGeom,
    starts_at_v: bool,
    p_start: [f64; 3],
    p_end: [f64; 3],
    edge_len: f64,
    out_dir: [f64; 3],
}

impl IncidentEdgeCycleItem<'_> {
    #[inline]
    fn s_from_dist_frac(&self, t_from_v: f64) -> f64 {
        let tc = t_from_v.clamp(0.0, 1.0);
        if self.starts_at_v { tc } else { 1.0 - tc }
    }
}

fn build_n_edge_vertex_blend<'a>(
    model: &BrepModel,
    vid: VertexId,
    tgs: &[&'a TargetEdgeGeom],
    edge_reps: &BTreeMap<EdgeId, EdgeFilletRep>,
) -> Result<VertexSetbackBlend, BrepError> {
    let n = tgs.len();
    let v_pt = model.vertex_point(vid)?;

    // 1. Order incident edges and faces cyclically around vid:
    //    F_{n-1} -- E_0 -- F_0 -- E_1 -- F_1 -- ... -- E_{n-1} -- F_{n-1}.
    let mut used = vec![false; n];
    let mut ordered_edges: Vec<&TargetEdgeGeom> = Vec::with_capacity(n);
    let mut ordered_faces: Vec<FaceId> = Vec::with_capacity(n);
    used[0] = true;
    ordered_edges.push(tgs[0]);
    let first_prev_face = tgs[0].f1;
    let mut cur_face = tgs[0].f2;
    ordered_faces.push(cur_face);

    for _ in 1..n {
        let mut found = None;
        for (i, tg) in tgs.iter().enumerate() {
            if used[i] {
                continue;
            }
            if tg.f1 == cur_face {
                found = Some((i, tg.f2));
                break;
            } else if tg.f2 == cur_face {
                found = Some((i, tg.f1));
                break;
            }
        }
        let Some((next_i, next_face)) = found else {
            return Err(BrepError::DegenerateTopology(format!(
                "incident edges at vertex {vid:?} do not form a single face cycle"
            )));
        };
        used[next_i] = true;
        ordered_edges.push(tgs[next_i]);
        ordered_faces.push(next_face);
        cur_face = next_face;
    }
    if cur_face != first_prev_face {
        return Err(BrepError::DegenerateTopology(format!(
            "incident face cycle at vertex {vid:?} failed to close"
        )));
    }

    // Compute average outward face normal at vid and orient cycle CCW viewed from outside.
    let mut sum_n = [0.0_f64; 3];
    for &fid in &ordered_faces {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing vertex face".to_string()))?;
        let (u, v) = face.surface.uv_project(v_pt)?;
        sum_n = add3(sum_n, face.face_normal_at(u, v));
    }
    let n_avg = normalize3(sum_n, "vertex blend average normal")?;

    let build_items =
        |edges_list: &[&'a TargetEdgeGeom]| -> Result<Vec<IncidentEdgeCycleItem<'a>>, BrepError> {
            let mut items = Vec::with_capacity(edges_list.len());
            for &tg in edges_list {
                let e = model
                    .edges
                    .get(tg.edge_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing cycle edge".to_string()))?;
                let p_start = model.vertex_point(e.start)?;
                let p_end = model.vertex_point(e.end)?;
                let starts_at_v = e.start == vid;
                let (t_v, sign) = if starts_at_v {
                    let pe0 = e.curve.try_eval(e.t_range.0)?;
                    let pe1 = e.curve.try_eval(e.t_range.1)?;
                    if dist3(pe0, p_start) <= dist3(pe1, p_start) {
                        (e.t_range.0, 1.0)
                    } else {
                        (e.t_range.1, -1.0)
                    }
                } else {
                    let pe0 = e.curve.try_eval(e.t_range.0)?;
                    let pe1 = e.curve.try_eval(e.t_range.1)?;
                    if dist3(pe1, p_end) <= dist3(pe0, p_end) {
                        (e.t_range.1, -1.0)
                    } else {
                        (e.t_range.0, 1.0)
                    }
                };
                let out_dir = normalize3(scale3(e.curve.tangent(t_v)?, sign), "cycle out dir")?;
                let edge_len = estimate_edge_arc_length(e)?;
                items.push(IncidentEdgeCycleItem {
                    tg,
                    starts_at_v,
                    p_start,
                    p_end,
                    edge_len,
                    out_dir,
                });
            }
            Ok(items)
        };

    let mut cycle_items = build_items(&ordered_edges)?;
    let mut orient_sum = 0.0_f64;
    for k in 0..n {
        let d0 = cycle_items[k].out_dir;
        let d1 = cycle_items[(k + 1) % n].out_dir;
        orient_sum += dot3(cross3(d0, d1), n_avg);
    }
    if orient_sum < 0.0 {
        // Reverse cycle while preserving invariant: ordered_faces[k] lies between E_k and E_{k+1}.
        let mut rev_edges = Vec::with_capacity(n);
        rev_edges.push(ordered_edges[0]);
        for k in (1..n).rev() {
            rev_edges.push(ordered_edges[k]);
        }
        ordered_faces.reverse();
        ordered_edges = rev_edges;
        cycle_items = build_items(&ordered_edges)?;
    }

    // 2. Find rail-rail intersection I_k on each face F_k between E_k and E_{k+1}.
    let mut inter_params: Vec<(f64, f64, [f64; 3])> = Vec::with_capacity(n);
    for k in 0..n {
        let kn = (k + 1) % n;
        let fid = ordered_faces[k];
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing cycle face".to_string()))?;
        let rep_a = edge_reps
            .get(&cycle_items[k].tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge rep a".to_string()))?;
        let rep_b = edge_reps
            .get(&cycle_items[kn].tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge rep b".to_string()))?;
        let (ta, ub, p_inter) = find_rail_intersection_on_face(
            &face.surface,
            fid,
            &cycle_items[k],
            rep_a,
            &cycle_items[kn],
            rep_b,
        )?;
        inter_params.push((ta, ub, p_inter));
    }

    // 3. Choose setback parameter along each incident edge strictly past both adjacent rail
    //    intersections.
    let mut s_from_v = vec![0.0_f64; n];
    let mut s_cut = vec![0.0_f64; n];
    let mut edge_setbacks: BTreeMap<EdgeId, f64> = BTreeMap::new();
    for k in 0..n {
        let kp = (k + n - 1) % n;
        let s_left = inter_params[kp].1;
        let s_right = inter_params[k].0;
        let s_base = s_left.max(s_right).max(0.01);
        let rep = edge_reps
            .get(&cycle_items[k].tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge rep".to_string()))?;
        let r_local = rep.radius_at(cycle_items[k].s_from_dist_frac(s_base));
        let pad_s = (0.3 * r_local / cycle_items[k].edge_len.max(1e-6)).clamp(0.015, 0.12);
        let s_val = (s_base + pad_s).min(0.45);
        s_from_v[k] = s_val;
        let s_edge = cycle_items[k].s_from_dist_frac(s_val);
        s_cut[k] = s_edge;
        edge_setbacks.insert(cycle_items[k].tg.edge_id, s_edge);
    }

    // 4. Extract half-arcs (C_k^-, C_k^+), fillet midpoints M_k, and normals/tangents at M_k.
    let mut half_arcs: Vec<(NurbsCurve, NurbsCurve)> = Vec::with_capacity(n);
    let mut half_circles: Vec<Option<HalfCirclePair>> = Vec::with_capacity(n);
    let mut a_pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut b_pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut m_pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut m_normals: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut m_out_tangents: Vec<[f64; 3]> = Vec::with_capacity(n);

    for k in 0..n {
        let kp = (k + n - 1) % n;
        let f_prev = ordered_faces[kp];
        let f_next = ordered_faces[k];
        let item = &cycle_items[k];
        let rep = edge_reps
            .get(&item.tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge rep".to_string()))?;
        let (c_minus, c_plus) = rep.cross_section_half_arcs(
            item.tg,
            item.p_start,
            item.p_end,
            s_cut[k],
            f_prev,
            f_next,
        )?;
        let c_circs = rep.cross_section_half_circles(
            item.tg,
            item.p_start,
            item.p_end,
            s_cut[k],
            f_prev,
            f_next,
        )?;
        let a_pt = c_minus.eval(c_minus.domain().0)?;
        let m_pt = c_plus.eval(c_plus.domain().0)?;
        let b_pt = c_plus.eval(c_plus.domain().1)?;
        let (n_m, t_m_inc) = rep.cross_section_normal_and_tangent(
            item.tg,
            item.p_start,
            item.p_end,
            s_cut[k],
            f_prev,
            f_next,
            0.5,
        )?;
        let t_m_away = if item.starts_at_v {
            t_m_inc
        } else {
            neg3(t_m_inc)
        };

        half_arcs.push((c_minus, c_plus));
        half_circles.push(c_circs);
        a_pts.push(a_pt);
        b_pts.push(b_pt);
        m_pts.push(m_pt);
        m_normals.push(n_m);
        m_out_tangents.push(t_m_away);
    }

    // 5. Build G1 setback curves G_k = (G_k^-, G_k^+) on each face F_k from B_k to A_{k+1}.
    let mut g_halves: Vec<(NurbsCurve, NurbsCurve)> = Vec::with_capacity(n);
    let mut h_pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut h_normals: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut h_out_tangents: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut face_setback_trims: Vec<(FaceId, Curve, (f64, f64))> = Vec::with_capacity(2 * n);

    for k in 0..n {
        let kn = (k + 1) % n;
        let fid = ordered_faces[k];
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing setback face".to_string()))?;
        let rep_a = edge_reps
            .get(&cycle_items[k].tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing rep a".to_string()))?;
        let rep_b = edge_reps
            .get(&cycle_items[kn].tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing rep b".to_string()))?;

        let raw_da = rep_a.rail_deriv_on_face(
            cycle_items[k].tg,
            cycle_items[k].p_start,
            cycle_items[k].p_end,
            fid,
            s_cut[k],
        )?;
        let t_b_toward_v = normalize3(
            if cycle_items[k].starts_at_v {
                neg3(raw_da)
            } else {
                raw_da
            },
            "t_b toward v",
        )?;
        let raw_db = rep_b.rail_deriv_on_face(
            cycle_items[kn].tg,
            cycle_items[kn].p_start,
            cycle_items[kn].p_end,
            fid,
            s_cut[kn],
        )?;
        let t_a_away_v = normalize3(
            if cycle_items[kn].starts_at_v {
                raw_db
            } else {
                neg3(raw_db)
            },
            "t_a away v",
        )?;

        let i_pt = inter_params[k].2;
        let (g_minus, g_plus, g_minus_trim, g_plus_trim, h_pt, t_h_along_g) =
            build_face_setback_half_curves(
                &face.surface,
                b_pts[k],
                i_pt,
                a_pts[kn],
                t_b_toward_v,
                t_a_away_v,
            )?;
        let (uh, vh) = face.surface.uv_project(h_pt)?;
        let n_h = face.face_normal_at(uh, vh);
        // Outward tangent on F_k at H_k pointing away from V (perpendicular to G_k in T_{H_k} F_k).
        let raw_h_out = cross3(n_h, t_h_along_g);
        let h_out_cand = normalize3(raw_h_out, "h out dir")?;
        let h_out = if dot3(h_out_cand, sub3(h_pt, v_pt)) >= 0.0 {
            h_out_cand
        } else {
            neg3(h_out_cand)
        };

        face_setback_trims.push((
            fid,
            Curve::Nurbs(g_minus_trim.clone()),
            g_minus_trim.domain(),
        ));
        face_setback_trims.push((fid, Curve::Nurbs(g_plus_trim.clone()), g_plus_trim.domain()));
        g_halves.push((g_minus, g_plus));
        h_pts.push(h_pt);
        h_normals.push(n_h);
        h_out_tangents.push(h_out);
    }

    // 6. Compute central apex (P_center, N_center) using sphere-exact least squares.
    let mut n_center_acc = [0.0_f64; 3];
    let mut x_avg = [0.0_f64; 3];
    for k in 0..n {
        n_center_acc = add3(n_center_acc, add3(m_normals[k], h_normals[k]));
        x_avg = add3(x_avg, add3(m_pts[k], h_pts[k]));
    }
    let n_center = normalize3(n_center_acc, "vertex center normal").unwrap_or(n_avg);
    x_avg = scale3(x_avg, 1.0 / ((2 * n) as f64));

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for k in 0..n {
        for &(xm, nm) in &[(m_pts[k], m_normals[k]), (h_pts[k], h_normals[k])] {
            let n_sum = add3(nm, n_center);
            let a = dot3(n_center, n_sum);
            let b = dot3(sub3(xm, x_avg), n_sum);
            num += a * b;
            den += a * a;
        }
    }
    let alpha = if den > 1e-12 { num / den } else { 0.0 };
    let p_center = add3(x_avg, scale3(n_center, alpha));

    // 7. Build 2N radial cubic Bezier curves R_M(k) and R_H(k) from P_center to M_k and H_k.
    let mut r_m_curves: Vec<[[f64; 3]; 4]> = Vec::with_capacity(n);
    let mut r_h_curves: Vec<[[f64; 3]; 4]> = Vec::with_capacity(n);
    for k in 0..n {
        r_m_curves.push(build_radial_cubic_bezier(
            p_center,
            n_center,
            m_pts[k],
            m_out_tangents[k],
        )?);
        let h_out_aligned = if dot3(h_out_tangents[k], sub3(h_pts[k], p_center)) >= 0.0 {
            h_out_tangents[k]
        } else {
            neg3(h_out_tangents[k])
        };
        r_h_curves.push(build_radial_cubic_bezier(
            p_center,
            n_center,
            h_pts[k],
            h_out_aligned,
        )?);
    }

    // 8. Build the 2N G1-continuous rational bicubic NURBS quad patches.
    let mut patch_faces: Vec<SurvivingCurvedFace> = Vec::with_capacity(2 * n);
    for k in 0..n {
        let kn = (k + 1) % n;
        let kp = (k + n - 1) % n;
        let fid = ordered_faces[k];
        let face_k = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing quad face".to_string()))?;

        // Shared normal ribbons along internal radial curves R_M(k), R_M(kn), R_H(k).
        let n_rm_k = sample_radial_normals(&r_m_curves[k], n_center, m_normals[k])?;
        let n_rm_kn = sample_radial_normals(&r_m_curves[kn], n_center, m_normals[kn])?;
        let n_rh_k = sample_radial_normals(&r_h_curves[k], n_center, h_normals[k])?;

        // Quad Q_{k, right}: (0,0)=P_center, (1,0)=M_k, (1,1)=B_k, (0,1)=H_k
        {
            let rep_k = edge_reps
                .get(&cycle_items[k].tg.edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing rep k".to_string()))?;
            let mut n_arc = [[0.0_f64; 3]; 3];
            for (idx, t) in [0.25_f64, 0.5, 0.75].iter().enumerate() {
                n_arc[idx] = rep_k
                    .cross_section_normal_and_tangent(
                        cycle_items[k].tg,
                        cycle_items[k].p_start,
                        cycle_items[k].p_end,
                        s_cut[k],
                        ordered_faces[kp],
                        fid,
                        0.5 + 0.5 * t,
                    )?
                    .0;
            }

            let g_rev = g_halves[k].0.reverse();
            let v1_pts = nurbs_cubic_bezier_cartesian(&g_rev)?;
            let n_v1 = sample_face_normals_on_cubic(&face_k.surface, face_k.sense, &v1_pts)?;
            let u1_hom = nurbs_cubic_bezier_homogeneous(&half_arcs[k].1)?;

            let quad_ns = build_g1_rational_biquartic_quad(
                &r_h_curves[k],
                &u1_hom,
                &r_m_curves[k],
                &v1_pts,
                n_rh_k,
                n_arc,
                n_rm_k,
                n_v1,
            )?;
            let expected_n = normalize3(
                add3(add3(n_center, m_normals[k]), h_normals[k]),
                "quad right expected n",
            )
            .unwrap_or(n_center);
            let u1_override = half_circles[k]
                .as_ref()
                .map(|(_, c_plus_circ)| c_plus_circ.clone());
            patch_faces.push(make_quad_surviving_face(
                TopoTag::from_vertex(0, vid),
                quad_ns,
                expected_n,
                u1_override,
            )?);
        }

        // Quad Q_{k+1, left}: (0,0)=P_center, (1,0)=M_{k+1}, (1,1)=A_{k+1}, (0,1)=H_k
        {
            let rep_kn = edge_reps
                .get(&cycle_items[kn].tg.edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing rep kn".to_string()))?;
            let f_kn_next = ordered_faces[kn];
            let mut n_arc = [[0.0_f64; 3]; 3];
            for (idx, t) in [0.25_f64, 0.5, 0.75].iter().enumerate() {
                n_arc[idx] = rep_kn
                    .cross_section_normal_and_tangent(
                        cycle_items[kn].tg,
                        cycle_items[kn].p_start,
                        cycle_items[kn].p_end,
                        s_cut[kn],
                        fid,
                        f_kn_next,
                        0.5 - 0.5 * t,
                    )?
                    .0;
            }

            let v1_pts = nurbs_cubic_bezier_cartesian(&g_halves[k].1)?;
            let n_v1 = sample_face_normals_on_cubic(&face_k.surface, face_k.sense, &v1_pts)?;
            let c_minus_rev = half_arcs[kn].0.reverse();
            let u1_hom = nurbs_cubic_bezier_homogeneous(&c_minus_rev)?;

            let quad_ns = build_g1_rational_biquartic_quad(
                &r_h_curves[k],
                &u1_hom,
                &r_m_curves[kn],
                &v1_pts,
                n_rh_k,
                n_arc,
                n_rm_kn,
                n_v1,
            )?;
            let expected_n = normalize3(
                add3(add3(n_center, m_normals[kn]), h_normals[k]),
                "quad left expected n",
            )
            .unwrap_or(n_center);
            // u=1 runs M_{k+1} -> A_{k+1}, which is the reverse of c_minus_{k+1} (A_{k+1} -> M_{k+1}).
            let u1_override = half_circles[kn]
                .as_ref()
                .map(|(c_minus_circ, _)| (c_minus_circ.0.clone(), c_minus_circ.1));
            patch_faces.push(make_quad_surviving_face(
                TopoTag::from_vertex(0, vid),
                quad_ns,
                expected_n,
                u1_override,
            )?);
        }
    }

    Ok(VertexSetbackBlend {
        vertex: vid,
        edge_setbacks,
        face_setback_trims,
        patch_faces,
    })
}

fn estimate_edge_arc_length(edge: &crate::topology::Edge) -> Result<f64, BrepError> {
    let (t0, t1) = edge.t_range;
    let steps = 16usize;
    let mut prev = edge.curve.try_eval(t0)?;
    let mut total = 0.0_f64;
    for k in 1..=steps {
        let t = t0 + (t1 - t0) * ((k as f64) / (steps as f64));
        let cur = edge.curve.try_eval(t)?;
        total += dist3(prev, cur);
        prev = cur;
    }
    Ok(total.max(1e-9))
}

fn find_rail_intersection_on_face(
    face_surf: &Surface,
    fid: FaceId,
    item_a: &IncidentEdgeCycleItem<'_>,
    rep_a: &EdgeFilletRep,
    item_b: &IncidentEdgeCycleItem<'_>,
    rep_b: &EdgeFilletRep,
) -> Result<(f64, f64, [f64; 3]), BrepError> {
    let eval_a = |t: f64| -> Result<[f64; 3], BrepError> {
        rep_a.rail_point_on_face(
            item_a.tg,
            item_a.p_start,
            item_a.p_end,
            fid,
            item_a.s_from_dist_frac(t),
        )
    };
    let eval_b = |u: f64| -> Result<[f64; 3], BrepError> {
        rep_b.rail_point_on_face(
            item_b.tg,
            item_b.p_start,
            item_b.p_end,
            fid,
            item_b.s_from_dist_frac(u),
        )
    };
    let deriv_a = |t: f64| -> Result<[f64; 3], BrepError> {
        let d = rep_a.rail_deriv_on_face(
            item_a.tg,
            item_a.p_start,
            item_a.p_end,
            fid,
            item_a.s_from_dist_frac(t),
        )?;
        Ok(if item_a.starts_at_v { d } else { neg3(d) })
    };
    let deriv_b = |u: f64| -> Result<[f64; 3], BrepError> {
        let d = rep_b.rail_deriv_on_face(
            item_b.tg,
            item_b.p_start,
            item_b.p_end,
            fid,
            item_b.s_from_dist_frac(u),
        )?;
        Ok(if item_b.starts_at_v { d } else { neg3(d) })
    };

    // Coarse grid search on [0, 0.45]^2 to initialize Gauss-Newton.
    let grid = 12usize;
    let mut best_t = 0.05_f64;
    let mut best_u = 0.05_f64;
    let mut best_d2 = f64::INFINITY;
    for i in 0..=grid {
        let t = 0.45 * (i as f64) / (grid as f64);
        let pa = eval_a(t)?;
        for j in 0..=grid {
            let u = 0.45 * (j as f64) / (grid as f64);
            let pb = eval_b(u)?;
            let diff = sub3(pa, pb);
            let d2 = dot3(diff, diff);
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = t;
                best_u = u;
            }
        }
    }

    // Damped 2x2 Gauss-Newton refinement.
    let mut t = best_t;
    let mut u = best_u;
    for _ in 0..24 {
        let pa = eval_a(t)?;
        let pb = eval_b(u)?;
        let r = sub3(pa, pb);
        let r2 = dot3(r, r);
        if r2 < 1e-24 {
            break;
        }
        let ja = deriv_a(t)?;
        let jb = neg3(deriv_b(u)?);
        let g11 = dot3(ja, ja);
        let g12 = dot3(ja, jb);
        let g22 = dot3(jb, jb);
        let det = g11 * g22 - g12 * g12;
        if det.abs() < 1e-18 {
            break;
        }
        let b1 = -dot3(ja, r);
        let b2 = -dot3(jb, r);
        let dt = (g22 * b1 - g12 * b2) / det;
        let du = (-g12 * b1 + g11 * b2) / det;

        let mut step = 1.0_f64;
        let mut improved = false;
        for _ in 0..8 {
            let tc = (t + step * dt).clamp(0.0, 0.45);
            let uc = (u + step * du).clamp(0.0, 0.45);
            let rc = sub3(eval_a(tc)?, eval_b(uc)?);
            if dot3(rc, rc) < r2 {
                t = tc;
                u = uc;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }

    let mid = scale3(add3(eval_a(t)?, eval_b(u)?), 0.5);
    let (uf, vf) = face_surf.uv_project(mid)?;
    let p_inter = face_surf.try_eval(uf, vf)?;
    Ok((t, u, p_inter))
}

type FaceSetbackHalfCurves = (
    NurbsCurve,
    NurbsCurve,
    NurbsCurve,
    NurbsCurve,
    [f64; 3],
    [f64; 3],
);

fn build_face_setback_half_curves(
    surf: &Surface,
    b_pt: [f64; 3],
    i_pt: [f64; 3],
    a_pt: [f64; 3],
    t_b_toward_v: [f64; 3],
    t_a_away_v: [f64; 3],
) -> Result<FaceSetbackHalfCurves, BrepError> {
    if matches!(surf, Surface::Plane { .. }) {
        // Exact quadratic Bezier [B, I, A] split at t = 0.5 and elevated to degree 3.
        let m_bi = scale3(add3(b_pt, i_pt), 0.5);
        let m_ia = scale3(add3(i_pt, a_pt), 0.5);
        let h_pt = scale3(add3(m_bi, m_ia), 0.5);
        let q0 = quadratic_to_cubic_bezier(b_pt, m_bi, h_pt)?;
        let q1 = quadratic_to_cubic_bezier(h_pt, m_ia, a_pt)?;
        let t_h = normalize3(sub3(m_ia, m_bi), "plane setback mid tangent")?;
        return Ok((q0.clone(), q1.clone(), q0, q1, h_pt, t_h));
    }

    // Curved face: construct smooth UV quadratic Bezier midpoint, surface-accurate trim
    // curves, and G1-matched cubic Bezier halves for the corner quads.
    let (ub, vb) = surf.uv_project(b_pt)?;
    let (ui, vi) = surf.uv_project(i_pt)?;
    let (ua, va) = surf.uv_project(a_pt)?;
    let mut uv_seq = [[ub, vb], [ui, vi], [ua, va]];
    crate::trim::unwrap_periodic_uv_sequence(surf, &mut uv_seq);
    let eval_uv = |t: f64| -> [f64; 2] {
        let mt = 1.0 - t;
        [
            mt * mt * uv_seq[0][0] + 2.0 * mt * t * uv_seq[1][0] + t * t * uv_seq[2][0],
            mt * mt * uv_seq[0][1] + 2.0 * mt * t * uv_seq[1][1] + t * t * uv_seq[2][1],
        ]
    };
    let uv_h = eval_uv(0.5);
    let h_pt = surf.try_eval(uv_h[0], uv_h[1])?;
    let ders_h = surf.derivatives(uv_h[0], uv_h[1])?;
    let du_h = uv_seq[2][0] - uv_seq[0][0];
    let dv_h = uv_seq[2][1] - uv_seq[0][1];
    let t_h = normalize3(
        add3(scale3(ders_h.du, du_h), scale3(ders_h.dv, dv_h)),
        "curved setback mid tangent",
    )?;

    let uv_q1 = eval_uv(0.25);
    let uv_q3 = eval_uv(0.75);
    let m_q1 = surf.try_eval(uv_q1[0], uv_q1[1])?;
    let m_q3 = surf.try_eval(uv_q3[0], uv_q3[1])?;

    let (lb, lh1) = fit_cubic_handles_to_midpoint(b_pt, h_pt, t_b_toward_v, t_h, m_q1);
    let (lh2, la) = fit_cubic_handles_to_midpoint(h_pt, a_pt, t_h, t_a_away_v, m_q3);

    let g_minus = cubic_bezier_curve([
        b_pt,
        add3(b_pt, scale3(t_b_toward_v, lb)),
        sub3(h_pt, scale3(t_h, lh1)),
        h_pt,
    ])?;
    let g_plus = cubic_bezier_curve([
        h_pt,
        add3(h_pt, scale3(t_h, lh2)),
        sub3(a_pt, scale3(t_a_away_v, la)),
        a_pt,
    ])?;

    let n_trim = 17usize;
    let mut pts_m = Vec::with_capacity(n_trim);
    let mut pts_p = Vec::with_capacity(n_trim);
    let mut params = Vec::with_capacity(n_trim);
    for idx in 0..n_trim {
        let s = (idx as f64) / ((n_trim - 1) as f64);
        params.push(s);
        let uvm = eval_uv(0.5 * s);
        let uvp = eval_uv(0.5 + 0.5 * s);
        pts_m.push(surf.try_eval(uvm[0], uvm[1])?);
        pts_p.push(surf.try_eval(uvp[0], uvp[1])?);
    }
    let g_minus_trim = crate::trim::interpolate_3d_with_params(&pts_m, &params, 3)?;
    let g_plus_trim = crate::trim::interpolate_3d_with_params(&pts_p, &params, 3)?;

    Ok((g_minus, g_plus, g_minus_trim, g_plus_trim, h_pt, t_h))
}

fn fit_cubic_handles_to_midpoint(
    p0: [f64; 3],
    p3: [f64; 3],
    t0: [f64; 3],
    t3: [f64; 3],
    mid_target: [f64; 3],
) -> (f64, f64) {
    let chord = dist3(p0, p3).max(1e-9);
    let default_l = chord / 3.0;
    // C(0.5) = 0.5*(p0 + p3) + (3/8)*(l0 * t0 - l1 * t3) = mid_target
    let rhs = scale3(sub3(mid_target, scale3(add3(p0, p3), 0.5)), 8.0 / 3.0);
    let a = t0;
    let b = neg3(t3);
    let g11 = dot3(a, a);
    let g12 = dot3(a, b);
    let g22 = dot3(b, b);
    let det = g11 * g22 - g12 * g12;
    if det.abs() > 1e-10 {
        let r1 = dot3(a, rhs);
        let r2 = dot3(b, rhs);
        let l0 = (g22 * r1 - g12 * r2) / det;
        let l1 = (-g12 * r1 + g11 * r2) / det;
        let lo = 0.05 * chord;
        let hi = 0.95 * chord;
        if l0.is_finite() && l1.is_finite() && l0 >= lo && l0 <= hi && l1 >= lo && l1 <= hi {
            return (l0, l1);
        }
    }
    (default_l, default_l)
}

fn quadratic_to_cubic_bezier(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
) -> Result<NurbsCurve, BrepError> {
    let c1 = add3(scale3(p0, 1.0 / 3.0), scale3(p1, 2.0 / 3.0));
    let c2 = add3(scale3(p2, 1.0 / 3.0), scale3(p1, 2.0 / 3.0));
    cubic_bezier_curve([p0, c1, c2, p2])
}

fn cubic_bezier_curve(pts: [[f64; 3]; 4]) -> Result<NurbsCurve, BrepError> {
    let ctrl = vec![
        [pts[0][0], pts[0][1], pts[0][2], 1.0],
        [pts[1][0], pts[1][1], pts[1][2], 1.0],
        [pts[2][0], pts[2][1], pts[2][2], 1.0],
        [pts[3][0], pts[3][1], pts[3][2], 1.0],
    ];
    Ok(NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        ctrl,
    )?)
}

fn build_radial_cubic_bezier(
    p_center: [f64; 3],
    n_center: [f64; 3],
    p_end: [f64; 3],
    t_end: [f64; 3],
) -> Result<[[f64; 3]; 4], BrepError> {
    let chord_vec = sub3(p_end, p_center);
    let chord_len = norm3(chord_vec).max(1e-9);
    let proj_start = sub3(chord_vec, scale3(n_center, dot3(chord_vec, n_center)));
    let t_start = normalize3(proj_start, "radial start tangent")?;
    let handle = chord_len / 3.0;
    Ok([
        p_center,
        add3(p_center, scale3(t_start, handle)),
        sub3(p_end, scale3(t_end, handle)),
        p_end,
    ])
}

fn eval_cubic_bezier(pts: &[[f64; 3]; 4], t: f64) -> ([f64; 3], [f64; 3]) {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    let p = add3(
        add3(scale3(pts[0], mt2 * mt), scale3(pts[1], 3.0 * mt2 * t)),
        add3(scale3(pts[2], 3.0 * mt * t2), scale3(pts[3], t2 * t)),
    );
    let d = add3(
        add3(
            scale3(sub3(pts[1], pts[0]), 3.0 * mt2),
            scale3(sub3(pts[2], pts[1]), 6.0 * mt * t),
        ),
        scale3(sub3(pts[3], pts[2]), 3.0 * t2),
    );
    (p, d)
}

fn sample_radial_normals(
    pts: &[[f64; 3]; 4],
    n0: [f64; 3],
    n1: [f64; 3],
) -> Result<[[f64; 3]; 3], BrepError> {
    let mut out = [[0.0_f64; 3]; 3];
    for (idx, t) in [(0, 0.25), (1, 0.5), (2, 0.75)] {
        let (_, tang) = eval_cubic_bezier(pts, t);
        let t_unit = normalize3(tang, "radial normal tangent")?;
        let n_lerp = add3(scale3(n0, 1.0 - t), scale3(n1, t));
        let n_orth = sub3(n_lerp, scale3(t_unit, dot3(n_lerp, t_unit)));
        out[idx] = normalize3(n_orth, "radial seam normal")?;
    }
    Ok(out)
}

fn sample_face_normals_on_cubic(
    surf: &Surface,
    sense: bool,
    pts: &[[f64; 3]; 4],
) -> Result<[[f64; 3]; 3], BrepError> {
    let mut out = [[0.0_f64; 3]; 3];
    for (idx, t) in [(0, 0.25), (1, 0.5), (2, 0.75)] {
        let (p, _) = eval_cubic_bezier(pts, t);
        let (u, v) = surf.uv_project(p)?;
        let raw = surf.try_normal(u, v)?;
        out[idx] = if sense { raw } else { neg3(raw) };
    }
    Ok(out)
}

fn nurbs_cubic_bezier_cartesian(nc: &NurbsCurve) -> Result<[[f64; 3]; 4], BrepError> {
    let cp = nc.control_points();
    if cp.len() != 4 {
        return Err(BrepError::Nurbs(format!(
            "expected 4 control points for cubic Bezier, got {}",
            cp.len()
        )));
    }
    let mut out = [[0.0_f64; 3]; 4];
    for (i, c) in cp.iter().enumerate() {
        let w = c[3];
        out[i] = [c[0] / w, c[1] / w, c[2] / w];
    }
    Ok(out)
}

fn nurbs_cubic_bezier_homogeneous(nc: &NurbsCurve) -> Result<[[f64; 4]; 4], BrepError> {
    let cp = nc.control_points();
    if cp.len() != 4 {
        return Err(BrepError::Nurbs(format!(
            "expected 4 control points for rational cubic Bezier, got {}",
            cp.len()
        )));
    }
    Ok([cp[0], cp[1], cp[2], cp[3]])
}

fn bernstein4(t: f64) -> [f64; 5] {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    [
        mt2 * mt2,
        4.0 * mt2 * mt * t,
        6.0 * mt2 * t2,
        4.0 * mt * t2 * t,
        t2 * t2,
    ]
}

fn elevate_cubic_cartesian_to_quartic(c: &[[f64; 3]; 4]) -> [[f64; 3]; 5] {
    [
        c[0],
        add3(scale3(c[0], 0.25), scale3(c[1], 0.75)),
        add3(scale3(c[1], 0.50), scale3(c[2], 0.50)),
        add3(scale3(c[2], 0.75), scale3(c[3], 0.25)),
        c[3],
    ]
}

fn elevate_cubic_homogeneous_to_quartic(c: &[[f64; 4]; 4]) -> [[f64; 4]; 5] {
    let blend = |a: [f64; 4], wa: f64, b: [f64; 4], wb: f64| -> [f64; 4] {
        [
            wa * a[0] + wb * b[0],
            wa * a[1] + wb * b[1],
            wa * a[2] + wb * b[2],
            wa * a[3] + wb * b[3],
        ]
    };
    [
        c[0],
        blend(c[0], 0.25, c[1], 0.75),
        blend(c[1], 0.50, c[2], 0.50),
        blend(c[2], 0.75, c[3], 0.25),
        c[3],
    ]
}

fn solve_12x12(mut a: [[f64; 12]; 12], mut b: [f64; 12]) -> Option<[f64; 12]> {
    for col in 0..12 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, row_vals) in a.iter().enumerate().skip(col + 1) {
            let v = row_vals[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..12 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..12 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 12];
    for row in (0..12).rev() {
        let mut sum = b[row];
        for k in (row + 1)..12 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

#[allow(clippy::too_many_arguments)]
fn build_g1_rational_biquartic_quad(
    u0_pts_3: &[[f64; 3]; 4],
    u1_hom_3: &[[f64; 4]; 4],
    v0_pts_3: &[[f64; 3]; 4],
    v1_pts_3: &[[f64; 3]; 4],
    n_u0: [[f64; 3]; 3],
    n_u1: [[f64; 3]; 3],
    n_v0: [[f64; 3]; 3],
    n_v1: [[f64; 3]; 3],
) -> Result<NurbsSurface, BrepError> {
    let u0_pts = elevate_cubic_cartesian_to_quartic(u0_pts_3);
    let u1_hom = elevate_cubic_homogeneous_to_quartic(u1_hom_3);
    let v0_pts = elevate_cubic_cartesian_to_quartic(v0_pts_3);
    let v1_pts = elevate_cubic_cartesian_to_quartic(v1_pts_3);

    let mut p = [[[0.0_f64; 3]; 5]; 5];
    let mut w = [[1.0_f64; 5]; 5];
    let w_arc = [
        u1_hom[0][3],
        u1_hom[1][3],
        u1_hom[2][3],
        u1_hom[3][3],
        u1_hom[4][3],
    ];

    for j in 0..5 {
        p[0][j] = u0_pts[j];
        let wj = w_arc[j];
        p[4][j] = [u1_hom[j][0] / wj, u1_hom[j][1] / wj, u1_hom[j][2] / wj];
        w[0][j] = 1.0;
        w[1][j] = 1.0;
        w[2][j] = 0.5 * (1.0 + wj);
        w[3][j] = wj;
        w[4][j] = wj;
    }
    for i in 0..5 {
        p[i][0] = v0_pts[i];
        p[i][4] = v1_pts[i];
    }

    // Coons initialization for the 9 interior control points (i in 1..4, j in 1..4).
    // Interior index idx(i, j) = (i - 1) * 3 + (j - 1) in 0..9 -> 27 scalar unknowns.
    let mut x_init = [0.0_f64; 27];
    for i in 1..4 {
        let u = (i as f64) / 4.0;
        let mu = 1.0 - u;
        for j in 1..4 {
            let v = (j as f64) / 4.0;
            let mv = 1.0 - v;
            let ru = add3(scale3(p[0][j], mu), scale3(p[4][j], u));
            let rv = add3(scale3(p[i][0], mv), scale3(p[i][4], v));
            let bl = add3(
                add3(scale3(p[0][0], mu * mv), scale3(p[4][0], u * mv)),
                add3(scale3(p[0][4], mu * v), scale3(p[4][4], u * v)),
            );
            p[i][j] = sub3(add3(ru, rv), bl);
            let base = ((i - 1) * 3 + (j - 1)) * 3;
            x_init[base] = p[i][j][0];
            x_init[base + 1] = p[i][j][1];
            x_init[base + 2] = p[i][j][2];
        }
    }

    let ts = [0.25_f64, 0.5, 0.75];
    let s_v0 = [
        eval_cubic_bezier(v0_pts_3, ts[0]).0,
        eval_cubic_bezier(v0_pts_3, ts[1]).0,
        eval_cubic_bezier(v0_pts_3, ts[2]).0,
    ];
    let s_v1 = [
        eval_cubic_bezier(v1_pts_3, ts[0]).0,
        eval_cubic_bezier(v1_pts_3, ts[1]).0,
        eval_cubic_bezier(v1_pts_3, ts[2]).0,
    ];
    let bs = [bernstein4(ts[0]), bernstein4(ts[1]), bernstein4(ts[2])];

    // Assemble the 12x27 linear G1 constraint system A * x = rhs.
    let mut a_mat = [[0.0_f64; 27]; 12];
    let mut rhs = [0.0_f64; 12];
    let var_base = |i: usize, j: usize| -> usize { ((i - 1) * 3 + (j - 1)) * 3 };

    // Rows 0..3: u = 0 at v = 0.25, 0.5, 0.75 (w[1][j] == w[0][j] == 1).
    for (k, &b) in bs.iter().enumerate() {
        let n = n_u0[k];
        for (j, &bj) in b.iter().enumerate().take(4).skip(1) {
            let base = var_base(1, j);
            for c in 0..3 {
                a_mat[k][base + c] = bj * n[c];
            }
        }
        rhs[k] = dot3(sub3(p[0][0], p[1][0]), n) * b[0]
            + dot3(p[0][1], n) * b[1]
            + dot3(p[0][2], n) * b[2]
            + dot3(p[0][3], n) * b[3]
            + dot3(sub3(p[0][4], p[1][4]), n) * b[4];
    }

    // Rows 3..6: u = 1 at v = 0.25, 0.5, 0.75 (w[4][j] == w[3][j] == w_arc[j]).
    for (k, &b) in bs.iter().enumerate() {
        let row = 3 + k;
        let n = n_u1[k];
        for j in 1..4 {
            let base = var_base(3, j);
            for c in 0..3 {
                a_mat[row][base + c] = w_arc[j] * b[j] * n[c];
            }
        }
        rhs[row] = dot3(sub3(p[4][0], p[3][0]), n) * w_arc[0] * b[0]
            + dot3(p[4][1], n) * w_arc[1] * b[1]
            + dot3(p[4][2], n) * w_arc[2] * b[2]
            + dot3(p[4][3], n) * w_arc[3] * b[3]
            + dot3(sub3(p[4][4], p[3][4]), n) * w_arc[4] * b[4];
    }

    // Rows 6..9: v = 0 at u = 0.25, 0.5, 0.75.
    for (k, &b) in bs.iter().enumerate() {
        let row = 6 + k;
        let n = n_v0[k];
        for i in 1..4 {
            let base = var_base(i, 1);
            for c in 0..3 {
                a_mat[row][base + c] = w[i][1] * b[i] * n[c];
            }
        }
        let mut r = -w[0][1] * dot3(sub3(p[0][1], p[0][0]), n) * b[0]
            - w[4][1] * dot3(sub3(p[4][1], p[4][0]), n) * b[4];
        for i in 1..4 {
            r += w[i][1] * dot3(p[i][0], n) * b[i];
        }
        for i in 0..5 {
            r -= (w[i][1] - 1.0) * dot3(sub3(p[i][0], s_v0[k]), n) * b[i];
        }
        rhs[row] = r;
    }

    // Rows 9..12: v = 1 at u = 0.25, 0.5, 0.75.
    for (k, &b) in bs.iter().enumerate() {
        let row = 9 + k;
        let n = n_v1[k];
        for i in 1..4 {
            let base = var_base(i, 3);
            for c in 0..3 {
                a_mat[row][base + c] = w[i][3] * b[i] * n[c];
            }
        }
        let mut r = w[0][3] * dot3(sub3(p[0][4], p[0][3]), n) * b[0]
            + w[4][3] * dot3(sub3(p[4][4], p[4][3]), n) * b[4];
        for i in 1..4 {
            r += w[i][3] * dot3(p[i][4], n) * b[i];
        }
        for i in 0..5 {
            r += (1.0 - w[i][3]) * dot3(sub3(p[i][4], s_v1[k]), n) * b[i];
        }
        rhs[row] = r;
    }

    // Minimum-norm projection: x = x_init + A^T * (A * A^T + eps * I)^{-1} * (rhs - A * x_init).
    let mut residual = [0.0_f64; 12];
    for r in 0..12 {
        let mut ax = 0.0_f64;
        for c in 0..27 {
            ax += a_mat[r][c] * x_init[c];
        }
        residual[r] = rhs[r] - ax;
    }
    let mut aat = [[0.0_f64; 12]; 12];
    for r1 in 0..12 {
        for r2 in 0..12 {
            let mut sum = 0.0_f64;
            for c in 0..27 {
                sum += a_mat[r1][c] * a_mat[r2][c];
            }
            aat[r1][r2] = sum + if r1 == r2 { 1e-10 } else { 0.0 };
        }
    }

    if let Some(lam) = solve_12x12(aat, residual) {
        let mut x = x_init;
        for c in 0..27 {
            let mut corr = 0.0_f64;
            for r in 0..12 {
                corr += a_mat[r][c] * lam[r];
            }
            x[c] += corr;
        }
        for (i, row_p) in p.iter_mut().enumerate().take(4).skip(1) {
            for (j, slot_p) in row_p.iter_mut().enumerate().take(4).skip(1) {
                let base = var_base(i, j);
                *slot_p = [x[base], x[base + 1], x[base + 2]];
            }
        }
    }

    let mut ctrl = Vec::with_capacity(25);
    for i in 0..5 {
        for j in 0..5 {
            let wij = w[i][j];
            ctrl.push([wij * p[i][j][0], wij * p[i][j][1], wij * p[i][j][2], wij]);
        }
    }
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    Ok(NurbsSurface::new(4, 4, knots.clone(), knots, 5, 5, ctrl)?)
}

fn make_quad_surviving_face(
    evo_tag: TopoTag,
    quad_ns: NurbsSurface,
    expected_n: [f64; 3],
    u1_curve_override: Option<(Curve, (f64, f64))>,
) -> Result<SurvivingCurvedFace, BrepError> {
    let e_v0 = Curve::Nurbs(quad_ns.isocurve_v(0.0)?);
    let e_u1 = Curve::Nurbs(quad_ns.isocurve_u(1.0)?);
    let e_v1 = Curve::Nurbs(quad_ns.isocurve_v(1.0)?);
    let e_u0 = Curve::Nurbs(quad_ns.isocurve_u(0.0)?);

    let p00 = quad_ns.eval(0.0, 0.0)?;
    let p10 = quad_ns.eval(1.0, 0.0)?;
    let p11 = quad_ns.eval(1.0, 1.0)?;
    let p01 = quad_ns.eval(0.0, 1.0)?;

    let surf = Surface::nurbs(quad_ns);
    let n_mid = surf.try_normal(0.5, 0.5)?;
    let sense = dot3(n_mid, expected_n) > 0.0;

    let seg_u1 = if let Some((c_ov, r_ov)) = u1_curve_override {
        let ps = c_ov.try_eval(r_ov.0)?;
        let pe = c_ov.try_eval(r_ov.1)?;
        let fwd = dist3(ps, p10) <= dist3(pe, p10);
        make_trimmed_seg(&surf, c_ov, r_ov, fwd)?
    } else {
        TrimmedEdgeSegment {
            curve3d: Some(e_u1),
            t_range: (0.0, 1.0),
            pcurve: Curve2d::Line {
                origin: [1.0, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [1.0, 0.0],
            end_uv: [1.0, 1.0],
            start_p3: p10,
            end_p3: p11,
            sense: true,
            is_virtual_pole: false,
        }
    };

    let mut outer = vec![
        TrimmedEdgeSegment {
            curve3d: Some(e_v0),
            t_range: (0.0, 1.0),
            pcurve: Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [1.0, 0.0],
            },
            start_uv: [0.0, 0.0],
            end_uv: [1.0, 0.0],
            start_p3: p00,
            end_p3: p10,
            sense: true,
            is_virtual_pole: false,
        },
        seg_u1,
        TrimmedEdgeSegment {
            curve3d: Some(e_v1),
            t_range: (0.0, 1.0),
            pcurve: Curve2d::Line {
                origin: [0.0, 1.0],
                dir: [1.0, 0.0],
            },
            start_uv: [1.0, 1.0],
            end_uv: [0.0, 1.0],
            start_p3: p11,
            end_p3: p01,
            sense: false,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(e_u0),
            t_range: (0.0, 1.0),
            pcurve: Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [0.0, 1.0],
            end_uv: [0.0, 0.0],
            start_p3: p01,
            end_p3: p00,
            sense: false,
            is_virtual_pole: false,
        },
    ];
    if !sense {
        reverse_trimmed_loop(&mut outer);
    }

    Ok(SurvivingCurvedFace {
        evo_tag,
        evo_kind: EvolutionKind::Generated,
        surface: surf,
        sense,
        outer,
        inners: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_plane_plane_fillet(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    pp: &PlanePlaneFilletData,
    all_pp: &BTreeMap<EdgeId, PlanePlaneFilletData>,
    corners: &[CornerSphereData],
    start_setback: Option<f64>,
    end_setback: Option<f64>,
    trims_per_face: &mut BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &mut BTreeMap<FaceId, Vec<ConcaveCapPocket>>,
    touched_faces: &mut BTreeSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let p_start = model.vertex_point(edge.start)?;
    let p_end = model.vertex_point(edge.end)?;
    let edge_len = norm3(sub3(p_end, p_start));
    let pad = edge_len * 0.5 + 1.0;

    let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
    let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
    let v_dir_sign = if v1 >= v0 { 1.0 } else { -1.0 };
    let v_start_cut = start_setback.map(|s| v0 + s * (v1 - v0));
    let v_end_cut = end_setback.map(|s| v0 + s * (v1 - v0));

    let rail_t_start = v_start_cut.unwrap_or(v0 - v_dir_sign * pad);
    let rail_t_end = v_end_cut.unwrap_or(v1 + v_dir_sign * pad);
    let rail_range = (rail_t_start.min(rail_t_end), rail_t_start.max(rail_t_end));

    trims_per_face
        .entry(tg.f1)
        .or_default()
        .push(TrimCurveInput {
            curve3d: pp.rail1.clone(),
            t_range: rail_range,
            pcurve_hint: None,
        });
    trims_per_face
        .entry(tg.f2)
        .or_default()
        .push(TrimCurveInput {
            curve3d: pp.rail2.clone(),
            t_range: rail_range,
            pcurve_hint: None,
        });

    let v_lo = v0.min(v1) - pad;
    let v_hi = v0.max(v1) + pad;

    let cyl_rect = build_cyl_rect_loop(&pp.cyl_surf, 0.0, pp.theta, v_lo, v_hi)?;
    let mut cyl_trims: Vec<TrimCurveInput> = Vec::new();
    let mut v_filters: Vec<(bool, f64)> = Vec::new();

    for (vid, v_pt, setback_v) in [
        (edge.start, p_start, v_start_cut),
        (edge.end, p_end, v_end_cut),
    ] {
        if let Some(v_c) = setback_v {
            let c_pt = add3(pp.p_spine, scale3(pp.t_spine, v_c));
            let arc = Curve::circle(
                c_pt,
                pp.t_spine,
                Some(normalize3(sub3(pp.q1_mid, pp.p_spine), "u1")?),
                match pp.cyl_surf {
                    Surface::Cylinder { radius, .. } => radius,
                    _ => 1.0,
                },
            )?;
            cyl_trims.push(TrimCurveInput {
                curve3d: arc,
                t_range: (0.0, TAU),
                pcurve_hint: None,
            });
            let v_mid = 0.5 * (v0 + v1);
            v_filters.push((v_mid >= v_c, v_c));
            continue;
        }
        if let Some(corner) = corners
            .iter()
            .find(|c| c.vertex == vid && c.edges.contains(&tg.edge_id))
        {
            let v_c = dot3(sub3(corner.center, pp.p_spine), pp.t_spine);
            let arc = Curve::circle(
                corner.center,
                pp.t_spine,
                Some(normalize3(sub3(pp.q1_mid, pp.p_spine), "u1")?),
                match pp.cyl_surf {
                    Surface::Cylinder { radius, .. } => radius,
                    _ => 1.0,
                },
            )?;
            cyl_trims.push(TrimCurveInput {
                curve3d: arc,
                t_range: (0.0, TAU),
                pcurve_hint: None,
            });
            let v_mid = 0.5 * (v0 + v1);
            v_filters.push((v_mid >= v_c, v_c));
            continue;
        }

        let mut other_pp = Vec::new();
        if let Some(ve) = info.vertex_edges.get(&vid) {
            for &oe in ve {
                if oe != tg.edge_id
                    && let Some(op) = all_pp.get(&oe)
                {
                    other_pp.push(op);
                }
            }
        }

        if other_pp.is_empty() {
            let cap_faces: Vec<FaceId> = info
                .vertex_faces
                .get(&vid)
                .map(|vf| {
                    vf.iter()
                        .copied()
                        .filter(|&fid| fid != tg.f1 && fid != tg.f2)
                        .collect()
                })
                .unwrap_or_default();
            for cap_fid in cap_faces {
                let cap_face = model
                    .faces
                    .get(cap_fid)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing cap".to_string()))?;
                touched_faces.insert(cap_fid);
                let dom_cyl: ParameterDomain2d = ((0.0, pp.theta), (v_lo, v_hi));
                for br in intersect_surfaces_bounded(
                    &pp.cyl_surf,
                    Some(dom_cyl),
                    &cap_face.surface,
                    None,
                    1e-9,
                )? {
                    if let SsiBranch::Curve3d { curve, t_range, .. } = br {
                        let tr = t_range.unwrap_or((0.0, TAU));
                        let (mut q1_cap, mut q2_cap) = (v_pt, v_pt);
                        if let LinePlaneIntersection::Point { point, .. } =
                            intersect_line_plane(&pp.rail1, &cap_face.surface)?
                        {
                            q1_cap = point;
                        }
                        if let LinePlaneIntersection::Point { point, .. } =
                            intersect_line_plane(&pp.rail2, &cap_face.surface)?
                        {
                            q2_cap = point;
                        }
                        let aligned_curve = align_circle_to_plane(curve, &cap_face.surface)?;
                        let (arc_c, arc_r) =
                            extract_arc_between(&aligned_curve, tr, q1_cap, q2_cap)?;
                        cyl_trims.push(TrimCurveInput {
                            curve3d: arc_c.clone(),
                            t_range: arc_r,
                            pcurve_hint: None,
                        });
                        if tg.is_convex {
                            trims_per_face
                                .entry(cap_fid)
                                .or_default()
                                .push(TrimCurveInput {
                                    curve3d: arc_c,
                                    t_range: arc_r,
                                    pcurve_hint: None,
                                });
                            drop_pts_per_face.entry(cap_fid).or_default().push(v_pt);
                        } else {
                            concave_pockets
                                .entry(cap_fid)
                                .or_default()
                                .push(ConcaveCapPocket {
                                    vertex_pt: v_pt,
                                    p1: q1_cap,
                                    p2: q2_cap,
                                    arc_curve: arc_c,
                                    arc_range: arc_r,
                                });
                        }
                    }
                }
            }
        } else {
            for op in other_pp {
                let dom_a: ParameterDomain2d = ((0.0, pp.theta), (v_lo, v_hi));
                for br in
                    intersect_surfaces_bounded(&pp.cyl_surf, Some(dom_a), &op.cyl_surf, None, 1e-9)?
                {
                    if let SsiBranch::Curve3d { curve, t_range, .. } = br {
                        let tr = t_range.unwrap_or((0.0, TAU));
                        cyl_trims.push(TrimCurveInput {
                            curve3d: curve,
                            t_range: tr,
                            pcurve_hint: None,
                        });
                    }
                }
            }
            if let Some(vf) = info.vertex_faces.get(&vid) {
                for &cap_fid in vf {
                    if cap_fid == tg.f1 || cap_fid == tg.f2 {
                        continue;
                    }
                    let cap_face = model
                        .faces
                        .get(cap_fid)
                        .ok_or_else(|| BrepError::InvalidEntityId("missing cap".to_string()))?;
                    for br in intersect_surfaces_bounded(
                        &pp.cyl_surf,
                        Some(((0.0, pp.theta), (v_lo, v_hi))),
                        &cap_face.surface,
                        None,
                        1e-9,
                    )? {
                        if let SsiBranch::Curve3d { curve, t_range, .. } = br {
                            let aligned_curve = align_circle_to_plane(curve, &cap_face.surface)?;
                            touched_faces.insert(cap_fid);
                            trims_per_face
                                .entry(cap_fid)
                                .or_default()
                                .push(TrimCurveInput {
                                    curve3d: aligned_curve,
                                    t_range: t_range.unwrap_or((0.0, TAU)),
                                    pcurve_hint: None,
                                });
                            drop_pts_per_face.entry(cap_fid).or_default().push(v_pt);
                        }
                    }
                }
            }
        }
    }

    let regions = split_uv_loops_internal(&pp.cyl_surf, &cyl_rect, &[], true, &cyl_trims)?;
    let cyl_mid_pt = pp.cyl_surf.try_eval(0.5 * pp.theta, 0.5 * (v0 + v1))?;
    let mut best_reg = None;
    let mut best_d = f64::INFINITY;
    for reg in regions {
        let p = pp
            .cyl_surf
            .try_eval(reg.interior_uv[0], reg.interior_uv[1])?;
        let vc = reg.interior_uv[1];
        if vc < v0.min(v1) - 1e-4 || vc > v0.max(v1) + 1e-4 {
            continue;
        }
        let mut ok = true;
        for &(keep_above, v_cut) in &v_filters {
            if (keep_above && vc < v_cut - 1e-6) || (!keep_above && vc > v_cut + 1e-6) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let d = norm3(sub3(p, cyl_mid_pt));
        if d < best_d {
            best_d = d;
            best_reg = Some(reg);
        }
    }
    let mut chosen = best_reg.ok_or_else(|| {
        BrepError::BooleanError("failed to extract bounded cylinder fillet patch".to_string())
    })?;
    if !pp.cyl_sense {
        reverse_trimmed_loop(&mut chosen.outer);
    }

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: pp.cyl_surf.clone(),
        sense: pp.cyl_sense,
        outer: chosen.outer,
        inners: chosen.inners,
    });
    Ok(())
}

fn align_circle_to_plane(curve: Curve, surf: &Surface) -> Result<Curve, BrepError> {
    if let (
        Curve::Circle {
            center,
            axis,
            radius,
            ..
        },
        Surface::Plane { normal, u_axis, .. },
    ) = (&curve, surf)
        && dot3(*axis, *normal).abs() > 1.0 - 1e-11
    {
        return Curve::circle(*center, *normal, Some(*u_axis), *radius);
    }
    Ok(curve)
}

fn extract_arc_between(
    curve: &Curve,
    t_range: (f64, f64),
    p1: [f64; 3],
    p2: [f64; 3],
) -> Result<(Curve, (f64, f64)), BrepError> {
    let (mut t1, _) = curve.project(p1)?;
    let (mut t2, _) = curve.project(p2)?;
    if matches!(curve, Curve::Circle { .. } | Curve::Ellipse { .. }) {
        while t2 < t1 {
            t2 += TAU;
        }
        if t2 - t1 > PI {
            std::mem::swap(&mut t1, &mut t2);
            while t2 < t1 {
                t2 += TAU;
            }
        }
        return Ok((curve.clone(), (t1, t2)));
    }
    let lo = t1.min(t2).max(t_range.0);
    let hi = t1.max(t2).min(t_range.1);
    let sub = subsegment_curve3d(curve, lo, hi)?;
    Ok((sub, (lo, hi)))
}

fn build_cyl_rect_loop(
    cyl: &Surface,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
) -> Result<Vec<RawUvSeg>, BrepError> {
    let Surface::Cylinder {
        origin,
        axis,
        ref_dir,
        radius,
    } = cyl
    else {
        return Err(BrepError::UnsupportedSurface(
            "expected Cylinder".to_string(),
        ));
    };
    let c0 = add3(*origin, scale3(*axis, v0));
    let c1 = add3(*origin, scale3(*axis, v1));
    let p_u1_0 = cyl.try_eval(u1, 0.0)?;
    let p_u0_0 = cyl.try_eval(u0, 0.0)?;

    let bot_c = Curve::circle(c0, *axis, Some(*ref_dir), *radius)?;
    let top_c_fwd = Curve::circle(c1, *axis, Some(*ref_dir), *radius)?;
    let right_l = Curve::line(p_u1_0, *axis)?;
    let left_l_fwd = Curve::line(p_u0_0, *axis)?;

    let top_pc_fwd = Curve2d::Line {
        origin: [0.0, v1],
        dir: [1.0, 0.0],
    };
    let (top_c, top_pc, top_r) = reverse_curve_pair(&top_c_fwd, &top_pc_fwd, (u0, u1))?;

    let left_pc_fwd = Curve2d::Line {
        origin: [u0, 0.0],
        dir: [0.0, 1.0],
    };
    let (left_l, left_pc, left_r) = reverse_curve_pair(&left_l_fwd, &left_pc_fwd, (v0, v1))?;

    Ok(vec![
        RawUvSeg {
            curve3d: Some(bot_c),
            t_range: (u0, u1),
            pcurve: Curve2d::Line {
                origin: [0.0, v0],
                dir: [1.0, 0.0],
            },
            start_uv: [u0, v0],
            end_uv: [u1, v0],
            is_virtual_pole: false,
            is_boundary: true,
        },
        RawUvSeg {
            curve3d: Some(right_l),
            t_range: (v0, v1),
            pcurve: Curve2d::Line {
                origin: [u1, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [u1, v0],
            end_uv: [u1, v1],
            is_virtual_pole: false,
            is_boundary: true,
        },
        RawUvSeg {
            curve3d: Some(top_c),
            t_range: top_r,
            pcurve: top_pc,
            start_uv: [u1, v1],
            end_uv: [u0, v1],
            is_virtual_pole: false,
            is_boundary: true,
        },
        RawUvSeg {
            curve3d: Some(left_l),
            t_range: left_r,
            pcurve: left_pc,
            start_uv: [u0, v1],
            end_uv: [u0, v0],
            is_virtual_pole: false,
            is_boundary: true,
        },
    ])
}

#[derive(Debug, Clone)]
struct PlaneCylinderRingGroup {
    edge_indices: Vec<usize>,
    f_plane: FaceId,
    f_cyl: FaceId,
    is_convex: bool,
}

fn group_plane_cylinder_rings_variable(
    model: &BrepModel,
    target_geoms: &[TargetEdgeGeom],
    law_map: &BTreeMap<EdgeId, RadiusLaw>,
) -> Result<TorusRingGrouping, BrepError> {
    let mut by_pair: BTreeMap<(FaceId, FaceId, bool), Vec<(usize, f64)>> = BTreeMap::new();
    let mut remaining = Vec::new();

    for (idx, tg) in target_geoms.iter().enumerate() {
        let Some(const_r) = law_map.get(&tg.edge_id).and_then(RadiusLaw::constant_value) else {
            remaining.push(idx);
            continue;
        };
        let f1 = model
            .faces
            .get(tg.f1)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
        let f2 = model
            .faces
            .get(tg.f2)
            .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;
        let e = model
            .edges
            .get(tg.edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
        if !matches!(e.curve, Curve::Circle { .. }) {
            remaining.push(idx);
            continue;
        }
        let pair = match (&f1.surface, &f2.surface) {
            (Surface::Plane { normal, .. }, Surface::Cylinder { axis, .. })
                if dot3(*normal, *axis).abs() > 1.0 - 1e-8 =>
            {
                Some((tg.f1, tg.f2))
            }
            (Surface::Cylinder { axis, .. }, Surface::Plane { normal, .. })
                if dot3(*normal, *axis).abs() > 1.0 - 1e-8 =>
            {
                Some((tg.f2, tg.f1))
            }
            _ => None,
        };
        if let Some((fp, fc)) = pair {
            by_pair
                .entry((fp, fc, tg.is_convex))
                .or_default()
                .push((idx, const_r));
        } else {
            remaining.push(idx);
        }
    }

    let mut groups = Vec::new();
    for ((f_plane, f_cyl, is_convex), items) in by_pair {
        let r0 = items[0].1;
        let uniform_r = items.iter().all(|&(_, r)| (r - r0).abs() < 1e-12);
        let mut span = 0.0_f64;
        for &(idx, _) in &items {
            let e = model
                .edges
                .get(target_geoms[idx].edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            span += e.t_range.1 - e.t_range.0;
        }
        if uniform_r && (span - TAU).abs() <= 1e-4 {
            groups.push((
                PlaneCylinderRingGroup {
                    edge_indices: items.into_iter().map(|(i, _)| i).collect(),
                    f_plane,
                    f_cyl,
                    is_convex,
                },
                r0,
            ));
        } else {
            remaining.extend(items.into_iter().map(|(i, _)| i));
        }
    }
    Ok((groups, remaining))
}

#[allow(clippy::too_many_arguments)]
fn build_plane_cylinder_torus_fillet(
    model: &BrepModel,
    target_geoms: &[TargetEdgeGeom],
    group: &PlaneCylinderRingGroup,
    radius: f64,
    trims_per_face: &mut BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    touched_faces: &mut BTreeSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let f_plane = model
        .faces
        .get(group.f_plane)
        .ok_or_else(|| BrepError::InvalidEntityId("missing plane face".to_string()))?;
    let f_cyl = model
        .faces
        .get(group.f_cyl)
        .ok_or_else(|| BrepError::InvalidEntityId("missing cyl face".to_string()))?;

    let conv_sign = if group.is_convex { -1.0 } else { 1.0 };
    let sp = conv_sign * if f_plane.sense { 1.0 } else { -1.0 };
    let sc = conv_sign * if f_cyl.sense { 1.0 } else { -1.0 };

    let off_p = f_plane.surface.offset(sp * radius)?;
    let off_c = f_cyl.surface.offset(sc * radius)?;
    let branches = intersect_surfaces(&off_p, &off_c)?;
    let Some(SsiBranch::Curve3d {
        curve:
            Curve::Circle {
                center: spine_center,
                radius: major_radius,
                ..
            },
        ..
    }) = branches.into_iter().next()
    else {
        return Err(BrepError::BooleanError(
            "offset Plane-Cylinder failed to produce Torus spine circle".to_string(),
        ));
    };

    let Surface::Plane {
        origin: plane_origin,
        normal: plane_normal,
        ..
    } = f_plane.surface
    else {
        return Err(BrepError::UnsupportedSurface("expected Plane".to_string()));
    };
    let Surface::Cylinder {
        axis: cyl_axis,
        ref_dir: cyl_ref,
        radius: r_cyl,
        ..
    } = f_cyl.surface
    else {
        return Err(BrepError::UnsupportedSurface(
            "expected Cylinder".to_string(),
        ));
    };

    let d_axis = dot3(plane_normal, cyl_axis);
    if d_axis.abs() < 1e-8 {
        return Err(BrepError::BooleanError(
            "Plane-Cylinder torus requires plane normal parallel to cylinder axis".to_string(),
        ));
    }
    let rel_z = dot3(sub3(plane_origin, spine_center), plane_normal) / d_axis;

    let torus_surf = Surface::torus(spine_center, cyl_axis, Some(cyl_ref), major_radius, radius)?;

    // Determine exact [v_lo, v_hi] quarter-turn connecting Cylinder contact to Plane contact.
    let v_cyl = if r_cyl > major_radius { 0.0 } else { PI };
    let mut v_plane = if rel_z >= 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
    while v_plane - v_cyl > PI {
        v_plane -= TAU;
    }
    while v_plane - v_cyl < -PI {
        v_plane += TAU;
    }
    let (v_lo, v_hi) = if v_cyl < v_plane {
        (v_cyl, v_plane)
    } else {
        (v_plane, v_cyl)
    };
    let v_mid = 0.5 * (v_lo + v_hi);

    let tg0 = &target_geoms[group.edge_indices[0]];
    let (u_mid, _) = f_cyl.surface.uv_project(tg0.p_mid)?;
    let torus_sense = dot3(
        torus_surf.normal(u_mid, v_mid),
        add3(tg0.n1_mid, tg0.n2_mid),
    ) > 0.0;

    let p_plane_c = add3(spine_center, scale3(cyl_axis, rel_z));
    let plane_rail = Curve::circle(p_plane_c, cyl_axis, Some(cyl_ref), major_radius)?;
    let cyl_rail = Curve::circle(spine_center, cyl_axis, Some(cyl_ref), r_cyl)?;

    touched_faces.insert(group.f_plane);
    touched_faces.insert(group.f_cyl);
    trims_per_face
        .entry(group.f_plane)
        .or_default()
        .push(TrimCurveInput {
            curve3d: plane_rail.clone(),
            t_range: (0.0, TAU),
            pcurve_hint: None,
        });
    trims_per_face
        .entry(group.f_cyl)
        .or_default()
        .push(TrimCurveInput {
            curve3d: cyl_rail.clone(),
            t_range: (0.0, TAU),
            pcurve_hint: None,
        });

    for &idx in &group.edge_indices {
        let e = model
            .edges
            .get(target_geoms[idx].edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing torus ring edge".to_string()))?;
        push_edge_drop_samples(model, e, drop_pts_per_face, &[group.f_plane, group.f_cyl])?;
    }

    let (bot_c, bot_v, top_c, top_v) = if (v_lo - v_cyl).abs() < 1e-9 {
        (cyl_rail, v_lo, plane_rail, v_hi)
    } else {
        (plane_rail, v_lo, cyl_rail, v_hi)
    };
    // Match torus(0, v) = spine_center + (R + r*cos v)*cyl_ref + r*sin v * cyl_axis:
    // cross(cross(cyl_ref, cyl_axis), cyl_ref) = +cyl_axis.
    let seam_c = Curve::circle(
        add3(spine_center, scale3(cyl_ref, major_radius)),
        cross3(cyl_ref, cyl_axis),
        Some(cyl_ref),
        radius,
    )?;

    let p_0_bot = torus_surf.try_eval(0.0, bot_v)?;
    let p_0_top = torus_surf.try_eval(0.0, top_v)?;
    let mut outer = vec![
        TrimmedEdgeSegment {
            curve3d: Some(bot_c),
            t_range: (0.0, TAU),
            pcurve: Curve2d::Line {
                origin: [0.0, bot_v],
                dir: [1.0, 0.0],
            },
            start_uv: [0.0, bot_v],
            end_uv: [TAU, bot_v],
            start_p3: p_0_bot,
            end_p3: p_0_bot,
            sense: true,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(seam_c.clone()),
            t_range: (bot_v, top_v),
            pcurve: Curve2d::Line {
                origin: [TAU, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [TAU, bot_v],
            end_uv: [TAU, top_v],
            start_p3: p_0_bot,
            end_p3: p_0_top,
            sense: true,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(top_c),
            t_range: (0.0, TAU),
            pcurve: Curve2d::Line {
                origin: [0.0, top_v],
                dir: [1.0, 0.0],
            },
            start_uv: [TAU, top_v],
            end_uv: [0.0, top_v],
            start_p3: p_0_top,
            end_p3: p_0_top,
            sense: false,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(seam_c),
            t_range: (bot_v, top_v),
            pcurve: Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [0.0, top_v],
            end_uv: [0.0, bot_v],
            start_p3: p_0_top,
            end_p3: p_0_bot,
            sense: false,
            is_virtual_pole: false,
        },
    ];

    if !torus_sense {
        reverse_trimmed_loop(&mut outer);
    }

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg0.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: torus_surf,
        sense: torus_sense,
        outer,
        inners: Vec::new(),
    });
    Ok(())
}

#[derive(Debug, Clone)]
struct RollingBallStation {
    s: f64,
    center: [f64; 3],
    radius: f64,
}

#[derive(Debug, Clone)]
struct VariableFilletData {
    f1: FaceId,
    f2: FaceId,
    fillet_ns: NurbsSurface,
    fillet_sense: bool,
    rail1: NurbsCurve,
    rail2: NurbsCurve,
    stations: Vec<RollingBallStation>,
    is_closed: bool,
}

#[derive(Debug, Clone)]
enum EdgeFilletRep {
    PlanePlane(PlanePlaneFilletData),
    Variable(VariableFilletData),
}

impl EdgeFilletRep {
    fn rail_point_on_face(
        &self,
        tg: &TargetEdgeGeom,
        p_start: [f64; 3],
        p_end: [f64; 3],
        fid: FaceId,
        s: f64,
    ) -> Result<[f64; 3], BrepError> {
        let s_clamped = s.clamp(0.0, 1.0);
        match self {
            Self::PlanePlane(pp) => {
                let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
                let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
                let v = v0 + s_clamped * (v1 - v0);
                if fid == tg.f1 {
                    pp.rail1.try_eval(v)
                } else if fid == tg.f2 {
                    pp.rail2.try_eval(v)
                } else {
                    Err(BrepError::InvalidEntityId(format!(
                        "face {fid:?} not adjacent to edge {:?}",
                        tg.edge_id
                    )))
                }
            }
            Self::Variable(vd) => {
                if fid == vd.f1 {
                    Ok(vd.rail1.eval(s_clamped)?)
                } else if fid == vd.f2 {
                    Ok(vd.rail2.eval(s_clamped)?)
                } else {
                    Err(BrepError::InvalidEntityId(format!(
                        "face {fid:?} not adjacent to edge {:?}",
                        tg.edge_id
                    )))
                }
            }
        }
    }

    fn rail_deriv_on_face(
        &self,
        tg: &TargetEdgeGeom,
        p_start: [f64; 3],
        p_end: [f64; 3],
        fid: FaceId,
        s: f64,
    ) -> Result<[f64; 3], BrepError> {
        let s_clamped = s.clamp(0.0, 1.0);
        match self {
            Self::PlanePlane(pp) => {
                let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
                let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
                let _ = fid;
                let _ = tg;
                Ok(scale3(pp.t_spine, v1 - v0))
            }
            Self::Variable(vd) => {
                let curve = if fid == vd.f1 {
                    &vd.rail1
                } else if fid == vd.f2 {
                    &vd.rail2
                } else {
                    return Err(BrepError::InvalidEntityId(format!(
                        "face {fid:?} not adjacent to edge {:?}",
                        tg.edge_id
                    )));
                };
                let ders = curve.eval_derivatives(s_clamped, 1)?;
                Ok(ders[1])
            }
        }
    }

    fn radius_at(&self, s: f64) -> f64 {
        let s_clamped = s.clamp(0.0, 1.0);
        match self {
            Self::PlanePlane(pp) => match pp.cyl_surf {
                Surface::Cylinder { radius, .. } => radius,
                _ => 1.0,
            },
            Self::Variable(vd) => {
                let n = vd.stations.len();
                if n == 0 {
                    return 1.0;
                }
                let fidx = s_clamped * ((n - 1) as f64);
                let i0 = (fidx.floor() as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                let frac = fidx - (i0 as f64);
                vd.stations[i0].radius * (1.0 - frac) + vd.stations[i1].radius * frac
            }
        }
    }

    /// Returns `(half_from_to_mid, half_mid_to_to)` as degree-3 rational Bezier curves
    /// representing the exact fillet cross-section arc at `s` running from face `f_from`
    /// to face `f_to`.
    fn cross_section_half_arcs(
        &self,
        tg: &TargetEdgeGeom,
        p_start: [f64; 3],
        p_end: [f64; 3],
        s: f64,
        f_from: FaceId,
        f_to: FaceId,
    ) -> Result<(NurbsCurve, NurbsCurve), BrepError> {
        let s_clamped = s.clamp(0.0, 1.0);
        let arc_f1_to_f2 = match self {
            Self::PlanePlane(pp) => {
                let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
                let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
                let v = v0 + s_clamped * (v1 - v0);
                let c_pt = add3(pp.p_spine, scale3(pp.t_spine, v));
                let radius = match pp.cyl_surf {
                    Surface::Cylinder { radius, .. } => radius,
                    _ => 1.0,
                };
                let ex = normalize3(sub3(pp.q1_mid, pp.p_spine), "pp arc ex")?;
                let ey = cross3(pp.t_spine, ex);
                circle_arc_2span(c_pt, ex, ey, radius, pp.theta)?
            }
            Self::Variable(vd) => vd.fillet_ns.isocurve_u(s_clamped)?,
        };
        let ordered = if f_from == tg.f1 && f_to == tg.f2 {
            arc_f1_to_f2
        } else if f_from == tg.f2 && f_to == tg.f1 {
            arc_f1_to_f2.reverse()
        } else {
            return Err(BrepError::InvalidEntityId(format!(
                "faces ({f_from:?}, {f_to:?}) do not match edge {:?}",
                tg.edge_id
            )));
        };
        let (h0, h1) = ordered.split(0.5)?;
        let c0 = h0.elevate_degree(1)?;
        let c1 = h1.elevate_degree(1)?;
        Ok((c0, c1))
    }

    /// For analytic `PlanePlane` fillets, returns the two exact `Curve::Circle` half-arcs
    /// `(from_to_mid, mid_to_to)` so quad boundaries match the cylinder's analytic arc
    /// parameterization identically during edge canonicalization.
    fn cross_section_half_circles(
        &self,
        tg: &TargetEdgeGeom,
        p_start: [f64; 3],
        p_end: [f64; 3],
        s: f64,
        f_from: FaceId,
        f_to: FaceId,
    ) -> Result<Option<HalfCirclePair>, BrepError> {
        let Self::PlanePlane(pp) = self else {
            return Ok(None);
        };
        let s_clamped = s.clamp(0.0, 1.0);
        let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
        let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
        let v = v0 + s_clamped * (v1 - v0);
        let c_pt = add3(pp.p_spine, scale3(pp.t_spine, v));
        let radius = match pp.cyl_surf {
            Surface::Cylinder { radius, .. } => radius,
            _ => 1.0,
        };
        let ex = normalize3(sub3(pp.q1_mid, pp.p_spine), "pp arc ex")?;
        let half = 0.5 * pp.theta;
        let full_c = Curve::circle(c_pt, pp.t_spine, Some(ex), radius)?;
        if f_from == tg.f1 && f_to == tg.f2 {
            Ok(Some((
                (full_c.clone(), (0.0, half)),
                (full_c, (half, pp.theta)),
            )))
        } else if f_from == tg.f2 && f_to == tg.f1 {
            // Reversed orientation: from f2 (theta) -> mid (half) -> f1 (0).
            let rev_axis = neg3(pp.t_spine);
            let u2 = full_c.try_eval(pp.theta)?;
            let ex2 = normalize3(sub3(u2, c_pt), "pp arc ex2")?;
            let rev_c = Curve::circle(c_pt, rev_axis, Some(ex2), radius)?;
            Ok(Some((
                (rev_c.clone(), (0.0, half)),
                (rev_c, (half, pp.theta)),
            )))
        } else {
            Err(BrepError::InvalidEntityId(format!(
                "faces ({f_from:?}, {f_to:?}) do not match edge {:?}",
                tg.edge_id
            )))
        }
    }

    /// Evaluates the outward fillet face normal and unit longitudinal tangent (pointing in
    /// increasing `s`) at station `s` and cross-arc fraction `v_frac in [0, 1]` from `f_from`
    /// toward `f_to`.
    #[allow(clippy::too_many_arguments)]
    fn cross_section_normal_and_tangent(
        &self,
        tg: &TargetEdgeGeom,
        p_start: [f64; 3],
        p_end: [f64; 3],
        s: f64,
        f_from: FaceId,
        f_to: FaceId,
        v_frac: f64,
    ) -> Result<([f64; 3], [f64; 3]), BrepError> {
        let s_clamped = s.clamp(0.0, 1.0);
        let v_f1_to_f2 = if f_from == tg.f1 && f_to == tg.f2 {
            v_frac.clamp(0.0, 1.0)
        } else {
            (1.0 - v_frac).clamp(0.0, 1.0)
        };
        match self {
            Self::PlanePlane(pp) => {
                let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
                let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
                let v = v0 + s_clamped * (v1 - v0);
                let u = v_f1_to_f2 * pp.theta;
                let raw_n = pp.cyl_surf.try_normal(u, v)?;
                let out_n = if pp.cyl_sense { raw_n } else { neg3(raw_n) };
                let long_t = if v1 >= v0 {
                    pp.t_spine
                } else {
                    neg3(pp.t_spine)
                };
                Ok((out_n, long_t))
            }
            Self::Variable(vd) => {
                let ders = vd.fillet_ns.eval_derivatives(s_clamped, v_f1_to_f2, 1)?;
                let su = ders[1][0];
                let sv = ders[0][1];
                let raw_n = normalize3(cross3(su, sv), "var fillet normal")?;
                let out_n = if vd.fillet_sense { raw_n } else { neg3(raw_n) };
                let long_t = normalize3(su, "var fillet long tangent")?;
                Ok((out_n, long_t))
            }
        }
    }
}

fn clamp_surface_uv(surf: &Surface, u: f64, v: f64) -> (f64, f64) {
    if let Surface::Nurbs(ns) = surf {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        (u.clamp(u0, u1), v.clamp(v0, v1))
    } else {
        (u, v)
    }
}

fn wrap_or_clamp_surface_uv(surf: &Surface, u: f64, v: f64) -> (f64, f64) {
    if let Surface::Nurbs(ns) = surf {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        if u >= u0 && u <= u1 && v >= v0 && v <= v1 {
            return (u, v);
        }
        let closed = nurbs_closed_axes(ns);
        let uc = if closed.closed_u && (u < u0 || u > u1) && u1 > u0 {
            u0 + (u - u0).rem_euclid(u1 - u0)
        } else {
            u.clamp(u0, u1)
        };
        let vc = if closed.closed_v && (v < v0 || v > v1) && v1 > v0 {
            v0 + (v - v0).rem_euclid(v1 - v0)
        } else {
            v.clamp(v0, v1)
        };
        (uc, vc)
    } else {
        (u, v)
    }
}

fn offset_surface_point(
    surf: &Surface,
    sign: f64,
    radius: f64,
    u: f64,
    v: f64,
) -> Result<[f64; 3], BrepError> {
    let (uc, vc) = clamp_surface_uv(surf, u, v);
    let p = surf.try_eval(uc, vc)?;
    let n = surf.try_normal(uc, vc)?;
    Ok(add3(p, scale3(n, sign * radius)))
}

fn offset_surface_partials(
    surf: &Surface,
    sign: f64,
    radius: f64,
    u: f64,
    v: f64,
) -> Result<([f64; 3], [f64; 3]), BrepError> {
    let h = 1e-7_f64;
    let (du_lo, du_hi, dv_lo, dv_hi) = if let Surface::Nurbs(ns) = surf {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        (
            (u - h).max(u0),
            (u + h).min(u1),
            (v - h).max(v0),
            (v + h).min(v1),
        )
    } else {
        (u - h, u + h, v - h, v + h)
    };
    let ou_lo = offset_surface_point(surf, sign, radius, du_lo, v)?;
    let ou_hi = offset_surface_point(surf, sign, radius, du_hi, v)?;
    let ov_lo = offset_surface_point(surf, sign, radius, u, dv_lo)?;
    let ov_hi = offset_surface_point(surf, sign, radius, u, dv_hi)?;
    let du_inv = 1.0 / (du_hi - du_lo).max(1e-15);
    let dv_inv = 1.0 / (dv_hi - dv_lo).max(1e-15);
    Ok((
        scale3(sub3(ou_hi, ou_lo), du_inv),
        scale3(sub3(ov_hi, ov_lo), dv_inv),
    ))
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, row_vals) in a.iter().enumerate().skip(col + 1) {
            let v = row_vals[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..4 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..4 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 4];
    for row in (0..4).rev() {
        let mut sum = b[row];
        for k in (row + 1)..4 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

#[allow(clippy::too_many_arguments)]
fn solve_rolling_ball_station(
    s1: &Surface,
    s1_sign: f64,
    s2: &Surface,
    s2_sign: f64,
    p_edge: [f64; 3],
    t_edge: [f64; 3],
    radius: f64,
    init_uv: [f64; 4],
) -> Result<RollingBallSolveResult, BrepError> {
    let mut x = init_uv;
    let eval_res = |uv: [f64; 4]| -> Result<RollingBallResidual, BrepError> {
        let o1 = offset_surface_point(s1, s1_sign, radius, uv[0], uv[1])?;
        let o2 = offset_surface_point(s2, s2_sign, radius, uv[2], uv[3])?;
        let diff = sub3(o1, o2);
        let ortho = dot3(sub3(o1, p_edge), t_edge);
        Ok(([diff[0], diff[1], diff[2], ortho], o1, o2))
    };

    for _ in 0..32 {
        let (f_val, o1, o2) = eval_res(x)?;
        let res_norm =
            (f_val[0] * f_val[0] + f_val[1] * f_val[1] + f_val[2] * f_val[2] + f_val[3] * f_val[3])
                .sqrt();
        if res_norm < 1e-12 {
            let c_pt = scale3(add3(o1, o2), 0.5);
            let (u1c, v1c) = wrap_or_clamp_surface_uv(s1, x[0], x[1]);
            let (u2c, v2c) = wrap_or_clamp_surface_uv(s2, x[2], x[3]);
            let q1 = s1.try_eval(u1c, v1c)?;
            let q2 = s2.try_eval(u2c, v2c)?;
            return Ok(([u1c, v1c, u2c, v2c], c_pt, q1, q2));
        }

        let (do1_du, do1_dv) = offset_surface_partials(s1, s1_sign, radius, x[0], x[1])?;
        let (do2_du, do2_dv) = offset_surface_partials(s2, s2_sign, radius, x[2], x[3])?;

        let jac = [
            [do1_du[0], do1_dv[0], -do2_du[0], -do2_dv[0]],
            [do1_du[1], do1_dv[1], -do2_du[1], -do2_dv[1]],
            [do1_du[2], do1_dv[2], -do2_du[2], -do2_dv[2]],
            [dot3(do1_du, t_edge), dot3(do1_dv, t_edge), 0.0, 0.0],
        ];
        let rhs = [-f_val[0], -f_val[1], -f_val[2], -f_val[3]];
        let Some(delta) = solve_4x4(jac, rhs) else {
            return Err(BrepError::BooleanError(
                "singular Jacobian in rolling-ball spine Newton solver".to_string(),
            ));
        };

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..10 {
            let cand = [
                x[0] + alpha * delta[0],
                x[1] + alpha * delta[1],
                x[2] + alpha * delta[2],
                x[3] + alpha * delta[3],
            ];
            let (u1c, v1c) = wrap_or_clamp_surface_uv(s1, cand[0], cand[1]);
            let (u2c, v2c) = wrap_or_clamp_surface_uv(s2, cand[2], cand[3]);
            let cand_c = [u1c, v1c, u2c, v2c];
            if let Ok((fc, _, _)) = eval_res(cand_c) {
                let cn = (fc[0] * fc[0] + fc[1] * fc[1] + fc[2] * fc[2] + fc[3] * fc[3]).sqrt();
                if cn < res_norm || cn < 1e-12 {
                    x = cand_c;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let (f_val, o1, o2) = eval_res(x)?;
    let res_norm =
        (f_val[0] * f_val[0] + f_val[1] * f_val[1] + f_val[2] * f_val[2] + f_val[3] * f_val[3])
            .sqrt();
    if res_norm > 1e-7 {
        return Err(BrepError::BooleanError(format!(
            "rolling-ball spine Newton solver failed to converge (residual {res_norm})"
        )));
    }
    let c_pt = scale3(add3(o1, o2), 0.5);
    let (u1c, v1c) = wrap_or_clamp_surface_uv(s1, x[0], x[1]);
    let (u2c, v2c) = wrap_or_clamp_surface_uv(s2, x[2], x[3]);
    let q1 = s1.try_eval(u1c, v1c)?;
    let q2 = s2.try_eval(u2c, v2c)?;
    Ok(([u1c, v1c, u2c, v2c], c_pt, q1, q2))
}

fn compute_variable_fillet_data(
    model: &BrepModel,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    s1: &Surface,
    s2: &Surface,
    law: &RadiusLaw,
) -> Result<VariableFilletData, BrepError> {
    let f1 = model
        .faces
        .get(tg.f1)
        .ok_or_else(|| BrepError::InvalidEntityId("missing f1".to_string()))?;
    let f2 = model
        .faces
        .get(tg.f2)
        .ok_or_else(|| BrepError::InvalidEntityId("missing f2".to_string()))?;
    let is_closed = edge.start == edge.end;
    let p_start = model.vertex_point(edge.start)?;
    let (mut tau0, mut tau1) = edge.t_range;
    if !is_closed {
        let pe0 = edge.curve.try_eval(tau0)?;
        let pe1 = edge.curve.try_eval(tau1)?;
        if dist3(pe1, p_start) < dist3(pe0, p_start) {
            std::mem::swap(&mut tau0, &mut tau1);
        }
    }

    let t_mid_edge = 0.5 * (edge.t_range.0 + edge.t_range.1);
    let raw_t_mid = edge.curve.tangent(t_mid_edge)?;
    let f1_sense = dot3(raw_t_mid, tg.dir1_mid) >= 0.0;
    let seam_raw_t = if is_closed {
        let t_a = edge.curve.tangent(tau0)?;
        let t_b = edge.curve.tangent(tau1)?;
        let t_sum = add3(t_a, t_b);
        if norm3(t_sum) > 1e-12 {
            normalize3(t_sum, "var seam tangent")?
        } else {
            t_a
        }
    } else {
        [0.0; 3]
    };

    let n_u = if is_closed { 129usize } else { 33usize };
    let solve_station =
        |k: usize| -> Result<(f64, NurbsCurve, RollingBallStation, [f64; 4]), BrepError> {
            let s = if k + 1 == n_u {
                1.0
            } else {
                (k as f64) / ((n_u - 1) as f64)
            };
            let tau = tau0 + s * (tau1 - tau0);
            let r_k = law.evaluate(s)?;
            let p_e = edge.curve.try_eval(tau)?;
            let raw_t = if is_closed && k == 0 {
                seam_raw_t
            } else {
                edge.curve.tangent(tau)?
            };
            let t_e = if tau1 >= tau0 { raw_t } else { neg3(raw_t) };

            let (u1_0, v1_0) = s1.uv_project(p_e)?;
            let (u2_0, v2_0) = s2.uv_project(p_e)?;
            let n1 = f1.face_normal_at(u1_0, v1_0);
            let n2 = f2.face_normal_at(u2_0, v2_0);
            let dir1 = if f1_sense { raw_t } else { neg3(raw_t) };
            let m1 = normalize3(cross3(n1, dir1), "var init m1")?;
            let m2 = normalize3(cross3(dir1, n2), "var init m2")?;
            let cos_phi = dot3(n1, n2).clamp(-0.999, 0.999);
            let tan_half = ((1.0 - cos_phi) / (1.0 + cos_phi)).sqrt();
            let d_est = r_k * tan_half;
            let (iu1, iv1) = s1.uv_project(add3(p_e, scale3(m1, d_est)))?;
            let (iu2, iv2) = s2.uv_project(add3(p_e, scale3(m2, d_est)))?;
            let init_uv = [iu1, iv1, iu2, iv2];

            let (solved_uv, c_pt, q1, q2) =
                solve_rolling_ball_station(s1, tg.s1_sign, s2, tg.s2_sign, p_e, t_e, r_k, init_uv)?;

            let d1_dir = normalize3(sub3(q1, c_pt), "var arc d1")?;
            let d2_dir = normalize3(sub3(q2, c_pt), "var arc d2")?;
            let arc_n = normalize3(cross3(d1_dir, d2_dir), "var arc n")?;
            let y_dir = cross3(arc_n, d1_dir);
            let sweep = dot3(d1_dir, d2_dir).clamp(-1.0, 1.0).acos();
            let arc_k = circle_arc_2span(c_pt, d1_dir, y_dir, r_k, sweep)?;

            Ok((
                s,
                arc_k,
                RollingBallStation {
                    s,
                    center: c_pt,
                    radius: r_k,
                },
                solved_uv,
            ))
        };

    let solve_count = if is_closed { n_u - 1 } else { n_u };
    type StationOutcome = Result<(f64, NurbsCurve, RollingBallStation, [f64; 4]), BrepError>;
    let station_map: BTreeMap<usize, StationOutcome> = {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            (0..solve_count)
                .into_par_iter()
                .map(|k| (k, solve_station(k)))
                .collect()
        }
        #[cfg(not(feature = "rayon"))]
        {
            (0..solve_count).map(|k| (k, solve_station(k))).collect()
        }
    };

    let mut u_params = Vec::with_capacity(n_u);
    let mut arcs = Vec::with_capacity(n_u);
    let mut stations = Vec::with_capacity(n_u);
    let mut prev_uv: Option<[f64; 4]> = None;

    for (k, outcome) in station_map {
        let (s, arc_k, station, solved_uv) = match outcome {
            Ok(val) => val,
            Err(err) => {
                let Some(prev) = prev_uv else {
                    return Err(err);
                };
                let s = if k + 1 == n_u {
                    1.0
                } else {
                    (k as f64) / ((n_u - 1) as f64)
                };
                let tau = tau0 + s * (tau1 - tau0);
                let r_k = law.evaluate(s)?;
                let p_e = edge.curve.try_eval(tau)?;
                let raw_t = edge.curve.tangent(tau)?;
                let t_e = if tau1 >= tau0 { raw_t } else { neg3(raw_t) };
                let (solved_uv, c_pt, q1, q2) = solve_rolling_ball_station(
                    s1, tg.s1_sign, s2, tg.s2_sign, p_e, t_e, r_k, prev,
                )?;
                let d1_dir = normalize3(sub3(q1, c_pt), "var arc d1")?;
                let d2_dir = normalize3(sub3(q2, c_pt), "var arc d2")?;
                let arc_n = normalize3(cross3(d1_dir, d2_dir), "var arc n")?;
                let y_dir = cross3(arc_n, d1_dir);
                let sweep = dot3(d1_dir, d2_dir).clamp(-1.0, 1.0).acos();
                let arc_k = circle_arc_2span(c_pt, d1_dir, y_dir, r_k, sweep)?;
                (
                    s,
                    arc_k,
                    RollingBallStation {
                        s,
                        center: c_pt,
                        radius: r_k,
                    },
                    solved_uv,
                )
            }
        };
        prev_uv = Some(solved_uv);
        arcs.push(arc_k);
        u_params.push(s);
        stations.push(station);
    }

    if is_closed {
        let Some(arc_0) = arcs.first().cloned() else {
            return Err(BrepError::DegenerateTopology(
                "missing station 0 arc for closed variable fillet".to_string(),
            ));
        };
        let Some(st_0) = stations.first().cloned() else {
            return Err(BrepError::DegenerateTopology(
                "missing station 0 data for closed variable fillet".to_string(),
            ));
        };
        arcs.push(arc_0);
        u_params.push(1.0);
        stations.push(RollingBallStation {
            s: 1.0,
            center: st_0.center,
            radius: st_0.radius,
        });
    }

    let deg_u = 3usize;
    let nv = arcs[0].num_control_points();
    let deg_v = arcs[0].degree();
    let knots_v = arcs[0].knots().to_vec();
    let knots_u = averaged_knots_over_params(&u_params, deg_u);

    let mut basis_mat = vec![vec![0.0_f64; n_u]; n_u];
    for (row_idx, &u) in u_params.iter().enumerate() {
        let span = find_span(n_u, deg_u, u, &knots_u)?;
        let basis = basis_funs(span, u, deg_u, &knots_u)?;
        let base = span - deg_u;
        for (j, &val) in basis.iter().enumerate() {
            basis_mat[row_idx][base + j] = val;
        }
    }

    let mut cols: Vec<Vec<[f64; 4]>> = Vec::with_capacity(nv);
    for col in 0..nv {
        let mut mat_copy = basis_mat.clone();
        let mut rhs: Vec<[f64; 4]> = arcs.iter().map(|a| a.control_points()[col]).collect();
        solve_dense_linear(&mut mat_copy, &mut rhs)?;
        if is_closed {
            let first_cp = rhs.first().copied();
            if let (Some(first), Some(last)) = (first_cp, rhs.last_mut()) {
                *last = first;
            }
        }
        cols.push(rhs);
    }
    let mut ctrl_pts = Vec::with_capacity(n_u * nv);
    for i in 0..n_u {
        for col in &cols {
            ctrl_pts.push(col[i]);
        }
    }

    let fillet_ns = NurbsSurface::new(deg_u, deg_v, knots_u, knots_v, n_u, nv, ctrl_pts)?;
    let rail1 = fillet_ns.isocurve_v(0.0)?;
    let rail2 = fillet_ns.isocurve_v(1.0)?;

    let mid_st = &stations[n_u / 2];
    let p_mid_arc = fillet_ns.eval(mid_st.s, 0.5)?;
    let radial_out = if tg.is_convex {
        sub3(p_mid_arc, mid_st.center)
    } else {
        sub3(mid_st.center, p_mid_arc)
    };
    let sense_n = Surface::nurbs(fillet_ns.clone()).try_normal(mid_st.s, 0.5)?;
    let fillet_sense = dot3(sense_n, radial_out) > 0.0;

    Ok(VariableFilletData {
        f1: tg.f1,
        f2: tg.f2,
        fillet_ns,
        fillet_sense,
        rail1,
        rail2,
        stations,
        is_closed,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_variable_fillet(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    vd: &VariableFilletData,
    start_setback: Option<f64>,
    end_setback: Option<f64>,
    trims_per_face: &mut BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut BTreeMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &mut BTreeMap<FaceId, Vec<ConcaveCapPocket>>,
    touched_faces: &mut BTreeSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let s_lo = start_setback.unwrap_or(0.0);
    let s_hi = end_setback.unwrap_or(1.0);
    if s_hi <= s_lo + 1e-6 {
        return Err(BrepError::DegenerateTopology(format!(
            "variable fillet setback range [{s_lo}, {s_hi}] is degenerate on edge {:?}",
            tg.edge_id
        )));
    }

    let active_ns = if s_lo > 1e-12 || s_hi < 1.0 - 1e-12 {
        vd.fillet_ns.subpatch(s_lo, s_hi, 0.0, 1.0)?
    } else {
        vd.fillet_ns.clone()
    };
    let (u0, u1) = active_ns.domain_u();
    let r1_nc = active_ns.isocurve_v(0.0)?;
    let r2_nc = active_ns.isocurve_v(1.0)?;
    let cap0_nc = active_ns.isocurve_u(u0)?;
    let c0_r = cap0_nc.domain();
    let r1_c = Curve::Nurbs(r1_nc);
    let r2_c = Curve::Nurbs(r2_nc);
    let cap0 = Curve::Nurbs(cap0_nc);
    let p_00 = active_ns.eval(u0, 0.0)?;
    let p_01 = active_ns.eval(u0, 1.0)?;
    let is_full_closed = vd.is_closed && s_lo <= 1e-12 && s_hi >= 1.0 - 1e-12;
    let (p_10, p_11, cap1, c1_r) = if is_full_closed {
        (p_00, p_01, cap0.clone(), c0_r)
    } else {
        let cap1_nc = active_ns.isocurve_u(u1)?;
        let c1_r = cap1_nc.domain();
        (
            active_ns.eval(u1, 0.0)?,
            active_ns.eval(u1, 1.0)?,
            Curve::Nurbs(cap1_nc),
            c1_r,
        )
    };

    trims_per_face
        .entry(tg.f1)
        .or_default()
        .push(TrimCurveInput {
            curve3d: r1_c.clone(),
            t_range: (u0, u1),
            pcurve_hint: None,
        });
    trims_per_face
        .entry(tg.f2)
        .or_default()
        .push(TrimCurveInput {
            curve3d: r2_c.clone(),
            t_range: (u0, u1),
            pcurve_hint: None,
        });

    if !vd.is_closed {
        for (vid, has_setback, cap_c, cap_r, q1_end, q2_end) in [
            (
                edge.start,
                start_setback.is_some(),
                cap0.clone(),
                c0_r,
                p_00,
                p_01,
            ),
            (
                edge.end,
                end_setback.is_some(),
                cap1.clone(),
                c1_r,
                p_10,
                p_11,
            ),
        ] {
            if has_setback {
                continue;
            }
            if let Some(vf) = info.vertex_faces.get(&vid) {
                let vp = model.vertex_point(vid)?;
                for &cf in vf {
                    if cf != tg.f1 && cf != tg.f2 {
                        touched_faces.insert(cf);
                        if tg.is_convex {
                            trims_per_face.entry(cf).or_default().push(TrimCurveInput {
                                curve3d: cap_c.clone(),
                                t_range: cap_r,
                                pcurve_hint: None,
                            });
                            drop_pts_per_face.entry(cf).or_default().push(vp);
                        } else {
                            concave_pockets
                                .entry(cf)
                                .or_default()
                                .push(ConcaveCapPocket {
                                    vertex_pt: vp,
                                    p1: q1_end,
                                    p2: q2_end,
                                    arc_curve: cap_c.clone(),
                                    arc_range: cap_r,
                                });
                        }
                    }
                }
            }
        }
    }

    let fillet_surf = Surface::nurbs(active_ns);
    let mut outer = vec![
        TrimmedEdgeSegment {
            curve3d: Some(r1_c),
            t_range: (u0, u1),
            pcurve: Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [1.0, 0.0],
            },
            start_uv: [u0, 0.0],
            end_uv: [u1, 0.0],
            start_p3: p_00,
            end_p3: p_10,
            sense: true,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(cap1),
            t_range: c1_r,
            pcurve: Curve2d::Line {
                origin: [u1, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [u1, 0.0],
            end_uv: [u1, 1.0],
            start_p3: p_10,
            end_p3: p_11,
            sense: true,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(r2_c),
            t_range: (u0, u1),
            pcurve: Curve2d::Line {
                origin: [0.0, 1.0],
                dir: [1.0, 0.0],
            },
            start_uv: [u1, 1.0],
            end_uv: [u0, 1.0],
            start_p3: p_11,
            end_p3: p_01,
            sense: false,
            is_virtual_pole: false,
        },
        TrimmedEdgeSegment {
            curve3d: Some(cap0),
            t_range: c0_r,
            pcurve: Curve2d::Line {
                origin: [u0, 0.0],
                dir: [0.0, 1.0],
            },
            start_uv: [u0, 1.0],
            end_uv: [u0, 0.0],
            start_p3: p_01,
            end_p3: p_00,
            sense: false,
            is_virtual_pole: false,
        },
    ];
    if !vd.fillet_sense {
        reverse_trimmed_loop(&mut outer);
    }

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: fillet_surf,
        sense: vd.fillet_sense,
        outer,
        inners: Vec::new(),
    });
    Ok(())
}

fn circle_arc_2span(
    center: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    radius: f64,
    sweep: f64,
) -> Result<NurbsCurve, BrepError> {
    let half = 0.5 * sweep;
    let quarter = 0.25 * sweep;
    let wm = quarter.cos();
    let mut pts = Vec::with_capacity(5);
    let mut add_pt = |ang: f64, w: f64| {
        let dir = add3(scale3(ex, ang.cos()), scale3(ey, ang.sin()));
        let p = add3(scale3(center, w), scale3(dir, radius));
        pts.push([p[0], p[1], p[2], w]);
    };
    add_pt(0.0, 1.0);
    add_pt(quarter, wm);
    add_pt(half, 1.0);
    add_pt(half + quarter, wm);
    add_pt(sweep, 1.0);
    Ok(NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        pts,
    )?)
}

// ---------------------------------------------------------------------------
// Re-Trimming Touched Faces, Stitching, and Evolution History
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn finalize_feature_solid(
    model: &mut BrepModel,
    info: &SolidTopologyInfo,
    target_edges: &[EdgeId],
    touched_faces: &BTreeSet<FaceId>,
    trims_per_face: &BTreeMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &BTreeMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &BTreeMap<FaceId, Vec<ConcaveCapPocket>>,
    generated_faces: Vec<SurvivingCurvedFace>,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    let mut surviving: Vec<SurvivingCurvedFace> = Vec::new();

    for &fid in &info.faces {
        let (surface, sense) = {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            (face.surface.clone(), face.sense)
        };

        if !touched_faces.contains(&fid) {
            let (outer_raw, inners_raw, orig_ccw) = extract_face_uv_segments(model, fid)?;
            let regions =
                split_uv_loops_internal(&surface, &outer_raw, &inners_raw, orig_ccw, &[])?;
            for mut reg in regions {
                if !orig_ccw {
                    reverse_trimmed_loop(&mut reg.outer);
                    for inn in &mut reg.inners {
                        reverse_trimmed_loop(inn);
                    }
                }
                surviving.push(SurvivingCurvedFace {
                    evo_tag: TopoTag::from_face(0, fid),
                    evo_kind: EvolutionKind::Modified,
                    surface: surface.clone(),
                    sense,
                    outer: reg.outer,
                    inners: reg.inners,
                });
            }
            continue;
        }

        // Apply concave end-cap pocket expansion if present, otherwise standard UV split.
        let regions = if let Some(pockets) = concave_pockets.get(&fid) {
            let (mut outer_raw, inners_raw, orig_ccw) = extract_face_uv_segments(model, fid)?;
            splice_concave_pockets(&surface, &mut outer_raw, pockets)?;
            let face_trims = trims_per_face.get(&fid).map(Vec::as_slice).unwrap_or(&[]);
            split_uv_loops_internal(&surface, &outer_raw, &inners_raw, orig_ccw, face_trims)?
        } else {
            let face_trims = trims_per_face.get(&fid).map(Vec::as_slice).unwrap_or(&[]);
            split_face_in_uv(model, fid, face_trims)?
        };

        let drop_pts = drop_pts_per_face
            .get(&fid)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for mut reg in regions {
            if region_touches_dropped(&reg, drop_pts)? {
                continue;
            }
            if !reg.orig_uv_is_ccw {
                reverse_trimmed_loop(&mut reg.outer);
                for inn in &mut reg.inners {
                    reverse_trimmed_loop(inn);
                }
            }
            surviving.push(SurvivingCurvedFace {
                evo_tag: TopoTag::from_face(0, fid),
                evo_kind: EvolutionKind::Modified,
                surface: surface.clone(),
                sense,
                outer: reg.outer,
                inners: reg.inners,
            });
        }
    }

    surviving.extend(generated_faces);

    let (created_solids, face_map, out_edges) = stitch_curved_faces_into(model, &surviving)?;
    let &[new_solid] = created_solids.as_slice() else {
        return Err(BrepError::BooleanError(format!(
            "expected 1 solid from chamfer/fillet, got {}",
            created_solids.len()
        )));
    };
    let _ = model.check_manifold_and_euler(new_solid)?;

    let history = build_feature_history(info, target_edges, &surviving, &face_map, &out_edges)?;
    Ok((new_solid, history))
}

fn splice_concave_pockets(
    surface: &Surface,
    outer_raw: &mut Vec<RawUvSeg>,
    pockets: &[ConcaveCapPocket],
) -> Result<(), BrepError> {
    let periodic_u = !matches!(surface, Surface::Plane { .. } | Surface::Nurbs(_));
    for pk in pockets {
        let Some(v_pos) = find_vertex_in_raw_loop(surface, outer_raw, pk.vertex_pt)? else {
            continue;
        };
        let n = outer_raw.len();
        let prev_idx = (v_pos + n - 1) % n;
        let next_idx = v_pos;

        let p_prev_start = surface.try_eval(
            outer_raw[prev_idx].start_uv[0],
            outer_raw[prev_idx].start_uv[1],
        )?;
        let (p_prev_match, p_next_match) =
            if dist3(p_prev_start, pk.p1) < dist3(p_prev_start, pk.p2) {
                (pk.p1, pk.p2)
            } else {
                (pk.p2, pk.p1)
            };

        let uv_prev_s = outer_raw[prev_idx].start_uv;
        let uv_next_e = outer_raw[next_idx].end_uv;
        let (mut prev_u, prev_v) = surface.uv_project(p_prev_match)?;
        let (mut next_u, next_v) = surface.uv_project(p_next_match)?;
        if periodic_u {
            prev_u = wrap_near(prev_u, uv_prev_s[0]);
            next_u = wrap_near(next_u, uv_next_e[0]);
        }
        let p_prev_s = surface.try_eval(uv_prev_s[0], uv_prev_s[1])?;
        let p_next_e = surface.try_eval(uv_next_e[0], uv_next_e[1])?;

        let prev_line = Curve::line(p_prev_s, sub3(p_prev_match, p_prev_s))?;
        let prev_range = (0.0, norm3(sub3(p_prev_match, p_prev_s)));
        let seg_prev = RawUvSeg {
            curve3d: Some(prev_line.clone()),
            t_range: prev_range,
            pcurve: build_synchronized_pcurve(surface, &prev_line, prev_range, Some(uv_prev_s))?,
            start_uv: uv_prev_s,
            end_uv: [prev_u, prev_v],
            is_virtual_pole: false,
            is_boundary: true,
        };

        let raw_pc = build_synchronized_pcurve(
            surface,
            &pk.arc_curve,
            pk.arc_range,
            Some([prev_u, prev_v]),
        )?;
        let arc_p0 = pk.arc_curve.try_eval(pk.arc_range.0)?;
        let (arc_c, arc_pc, arc_r) = if dist3(arc_p0, p_prev_match) <= dist3(arc_p0, p_next_match) {
            (pk.arc_curve.clone(), raw_pc, pk.arc_range)
        } else {
            reverse_curve_pair(&pk.arc_curve, &raw_pc, pk.arc_range)?
        };
        let seg_arc = RawUvSeg {
            curve3d: Some(arc_c),
            t_range: arc_r,
            pcurve: arc_pc,
            start_uv: [prev_u, prev_v],
            end_uv: [next_u, next_v],
            is_virtual_pole: false,
            is_boundary: true,
        };

        let next_line = Curve::line(p_next_match, sub3(p_next_e, p_next_match))?;
        let next_range = (0.0, norm3(sub3(p_next_e, p_next_match)));
        let seg_next = RawUvSeg {
            curve3d: Some(next_line.clone()),
            t_range: next_range,
            pcurve: build_synchronized_pcurve(
                surface,
                &next_line,
                next_range,
                Some([next_u, next_v]),
            )?,
            start_uv: [next_u, next_v],
            end_uv: uv_next_e,
            is_virtual_pole: false,
            is_boundary: true,
        };
        outer_raw[prev_idx] = seg_prev;
        outer_raw[next_idx] = seg_next;
        outer_raw.insert(next_idx, seg_arc);
    }
    Ok(())
}

fn find_vertex_in_raw_loop(
    surface: &Surface,
    outer_raw: &[RawUvSeg],
    v_pt: [f64; 3],
) -> Result<Option<usize>, BrepError> {
    for (idx, seg) in outer_raw.iter().enumerate() {
        let ps = surface.try_eval(seg.start_uv[0], seg.start_uv[1])?;
        if dist3(ps, v_pt) < 1e-4 {
            return Ok(Some(idx));
        }
    }
    Ok(None)
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(sub3(a, b))
}

fn region_touches_dropped(
    reg: &crate::trim::TrimmedRegion2d,
    drop_pts: &[[f64; 3]],
) -> Result<bool, BrepError> {
    if drop_pts.is_empty() {
        return Ok(false);
    }
    for lp in std::iter::once(&reg.outer).chain(reg.inners.iter()) {
        for seg in lp {
            if seg.is_virtual_pole {
                continue;
            }
            let Some(c3) = &seg.curve3d else {
                continue;
            };
            let (t0, t1) = seg.t_range;
            for &dp in drop_pts {
                if dist3(seg.start_p3, dp) <= 1e-4 || dist3(seg.end_p3, dp) <= 1e-4 {
                    return Ok(true);
                }
                if let Ok((mut t_proj, q)) = c3.project(dp) {
                    if matches!(c3, Curve::Circle { .. } | Curve::Ellipse { .. }) {
                        while t_proj < t0 - 1e-5 {
                            t_proj += TAU;
                        }
                        while t_proj > t1 + 1e-5 {
                            t_proj -= TAU;
                        }
                    }
                    if dist3(dp, q) <= 1e-4 && t_proj >= t0 - 1e-4 && t_proj <= t1 + 1e-4 {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

fn build_feature_history(
    info: &SolidTopologyInfo,
    target_edges: &[EdgeId],
    surviving: &[SurvivingCurvedFace],
    face_map: &[FaceId],
    out_edges: &[EdgeSummary],
) -> Result<EvolutionHistory, BrepError> {
    let mut history = EvolutionHistory::new();
    let mut modified_results: BTreeMap<TopoTag, (EvolutionKind, Vec<FaceId>)> = BTreeMap::new();
    let mut generated_results: BTreeMap<TopoTag, Vec<FaceId>> = BTreeMap::new();
    for (idx, sf) in surviving.iter().enumerate() {
        if sf.evo_kind == EvolutionKind::Generated {
            generated_results
                .entry(sf.evo_tag)
                .or_default()
                .push(face_map[idx]);
        } else {
            let entry = modified_results
                .entry(sf.evo_tag)
                .or_insert_with(|| (sf.evo_kind, Vec::new()));
            entry.1.push(face_map[idx]);
        }
    }

    for &fid in &info.faces {
        let tag = TopoTag::from_face(0, fid);
        let sig = info.face_sigs.get(&fid).cloned();
        match modified_results.remove(&tag) {
            Some((kind, results)) => history.push_face(FaceEvolution {
                source: tag,
                kind,
                results,
                signature: sig,
            }),
            None => history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Deleted,
                results: Vec::new(),
                signature: sig,
            }),
        }
    }
    for (tag, (kind, results)) in modified_results {
        history.push_face(FaceEvolution {
            source: tag,
            kind,
            results,
            signature: None,
        });
    }
    for (tag, results) in generated_results {
        history.push_face(FaceEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results,
            signature: None,
        });
    }

    let target_set: BTreeSet<EdgeId> = target_edges.iter().copied().collect();
    let mut matched_out: BTreeSet<EdgeId> = BTreeSet::new();
    for (idx, ie) in info.input_edges.iter().enumerate() {
        let orig_eid = info.edges[idx];
        if target_set.contains(&orig_eid) {
            history.push_edge(EdgeEvolution {
                source: ie.tag,
                kind: EvolutionKind::Deleted,
                results: Vec::new(),
                signature: None,
            });
            continue;
        }
        let mut results = Vec::new();
        for &(eid, ps, pm, pe) in out_edges {
            if point_on_curve_range(&ie.curve, ie.t_range, ps, 1e-5)
                && point_on_curve_range(&ie.curve, ie.t_range, pm, 1e-5)
                && point_on_curve_range(&ie.curve, ie.t_range, pe, 1e-5)
            {
                results.push(eid);
                matched_out.insert(eid);
            }
        }
        if results.is_empty() {
            history.push_edge(EdgeEvolution {
                source: ie.tag,
                kind: EvolutionKind::Deleted,
                results: Vec::new(),
                signature: None,
            });
        } else {
            history.push_edge(EdgeEvolution {
                source: ie.tag,
                kind: EvolutionKind::Modified,
                results,
                signature: None,
            });
        }
    }

    let mut generated_edges = Vec::new();
    for &(eid, _, _, _) in out_edges {
        if !matched_out.contains(&eid) {
            generated_edges.push(eid);
        }
    }
    if !generated_edges.is_empty()
        && let Some(&first_eid) = target_edges.first()
    {
        let src_tag = TopoTag::from_edge(0, first_eid);
        history.push_edge(EdgeEvolution {
            source: src_tag,
            kind: EvolutionKind::Generated,
            results: generated_edges,
            signature: None,
        });
    }

    Ok(history)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{RadiusLaw, chamfer_edges, fillet_edges, fillet_edges_variable};
    use crate::boolean::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::generators::{
        ExtrudeConfig, Profile2d, ProfileLoop2d, ProfileSegment2d, extrude_profile,
    };
    use crate::history::OriginFeature;
    use crate::surface::{Curve, Surface, SurfaceKind, dot3, norm3, sub3};
    use crate::topology::BrepModel;

    fn verify_g1_continuity_across_generated_faces(
        model: &BrepModel,
        solid: crate::arena::SolidId,
        generated_faces: &[crate::arena::FaceId],
        tol: f64,
    ) -> Result<(), BrepError> {
        let sh_id = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let all_faces = &model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces;

        for &gf in generated_faces {
            let f_gen = model
                .faces
                .get(gf)
                .ok_or_else(|| BrepError::InvalidEntityId("gen face".to_string()))?;
            let mut checked_rails = 0usize;
            for ce_id in model.loop_coedges(f_gen.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("ce".to_string()))?;
                let ring = model.edge_coedges(ce.edge)?;
                assert_eq!(ring.len(), 2);
                let twin_id = if ring[0] == ce_id { ring[1] } else { ring[0] };
                let twin_ce = model
                    .coedges
                    .get(twin_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("twin".to_string()))?;
                let twin_lp = model
                    .loops
                    .get(twin_ce.face_loop)
                    .ok_or_else(|| BrepError::InvalidEntityId("twin lp".to_string()))?;
                if !all_faces.contains(&twin_lp.face) || twin_lp.face == gf {
                    continue;
                }
                let f_adj = model
                    .faces
                    .get(twin_lp.face)
                    .ok_or_else(|| BrepError::InvalidEntityId("adj face".to_string()))?;

                // Non-filleted perpendicular planar end caps meet fillet cylinders at 90 degrees;
                // every contact rail and spherical corner blend boundary must be G^1 continuous.
                if let (
                    crate::surface::Surface::Cylinder { axis, .. },
                    crate::surface::Surface::Plane { normal, .. },
                ) = (&f_gen.surface, &f_adj.surface)
                    && dot3(*normal, *axis).abs() > 1.0 - 1e-6
                {
                    continue;
                }
                checked_rails += 1;

                let edge = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?;
                for k in 1..4 {
                    let t = edge.t_range.0 + (edge.t_range.1 - edge.t_range.0) * ((k as f64) / 4.0);
                    let pt = edge.curve.try_eval(t)?;
                    let (u1, v1) = f_gen.surface.uv_project(pt)?;
                    let (u2, v2) = f_adj.surface.uv_project(pt)?;
                    let n1 = f_gen.face_normal_at(u1, v1);
                    let n2 = f_adj.face_normal_at(u2, v2);
                    assert!(
                        1.0 - dot3(n1, n2) < tol,
                        "G1 normal discontinuity across rail: n1={n1:?}, n2={n2:?}"
                    );
                }
            }
            assert!(
                checked_rails >= 2,
                "expected at least 2 contact rails on {gf:?}, found {checked_rails}"
            );
        }
        Ok(())
    }

    #[test]
    fn chamfer_single_box_edge_exact_volume_and_euler() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [4.0, 3.0, 2.0])?;
        let sh_id = model
            .solids
            .get(box_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let faces = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces
            .clone();

        // Pick an edge of length L = 4.0 along X (at y = 0, z = 0).
        let mut target_edge = None;
        for &fid in &faces {
            let f = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?;
            for ce_id in model.loop_coedges(f.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("ce".to_string()))?;
                let e = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?;
                let p0 = model.vertex_point(e.start)?;
                let p1 = model.vertex_point(e.end)?;
                if (p0[1].abs() < 1e-12 && p1[1].abs() < 1e-12)
                    && (p0[2].abs() < 1e-12 && p1[2].abs() < 1e-12)
                {
                    target_edge = Some(ce.edge);
                    break;
                }
            }
        }
        let eid = target_edge
            .ok_or_else(|| BrepError::DegenerateTopology("missing box X edge".to_string()))?;

        let d1 = 0.3_f64;
        let d2 = 0.5_f64;
        let (chamf_solid, hist) = chamfer_edges(&mut model, box_solid, &[eid], d1, d2)?;
        let rep = model.check_manifold_and_euler(chamf_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);
        let expected_vol = 4.0 * 3.0 * 2.0 - 0.5 * d1 * d2 * 4.0;
        assert!((rep.volume - expected_vol).abs() < 1e-9);
        assert!(!hist.faces.is_empty());
        Ok(())
    }

    #[test]
    fn fillet_single_box_edge_exact_volume_euler_and_g1() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [4.0, 3.0, 2.0])?;
        let sh_id = model
            .solids
            .get(box_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let faces = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces
            .clone();

        // Pick edge of length L = 4.0 along X (y=0, z=0).
        let mut target_edge = None;
        for &fid in &faces {
            let f = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?;
            for ce_id in model.loop_coedges(f.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("ce".to_string()))?;
                let e = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?;
                let p0 = model.vertex_point(e.start)?;
                let p1 = model.vertex_point(e.end)?;
                if p0[1].abs() < 1e-12
                    && p1[1].abs() < 1e-12
                    && p0[2].abs() < 1e-12
                    && p1[2].abs() < 1e-12
                {
                    target_edge = Some(ce.edge);
                    break;
                }
            }
        }
        let eid = target_edge
            .ok_or_else(|| BrepError::DegenerateTopology("missing X edge".to_string()))?;

        let r = 0.4_f64;
        let (fillet_solid, hist) = fillet_edges(&mut model, box_solid, &[eid], r)?;
        let rep = model.check_manifold_and_euler(fillet_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);

        let expected_vol = 24.0 - (1.0 - PI / 4.0) * r * r * 4.0;
        assert!(
            (rep.volume - expected_vol).abs() < 1e-7,
            "expected {expected_vol}, got {}",
            rep.volume
        );

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        assert_eq!(gen_faces.len(), 1);
        assert_eq!(
            model
                .faces
                .get(gen_faces[0])
                .ok_or_else(|| BrepError::InvalidEntityId("gen face".to_string()))?
                .surface
                .kind(),
            SurfaceKind::Cylinder
        );
        verify_g1_continuity_across_generated_faces(&model, fillet_solid, &gen_faces, 1e-9)?;
        Ok(())
    }

    #[test]
    fn fillet_three_edge_orthogonal_corner_sphere_blend() -> Result<(), BrepError> {
        let l = 4.0_f64;
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [l, l, l])?;

        // Find the vertex at (0, 0, 0) and collect its 3 orthogonal edges.
        let mut corner_vid = None;
        for (vid, v) in model.vertices.iter() {
            if sub3(v.point, [0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0] {
                corner_vid = Some(vid);
                break;
            }
        }
        let cv = corner_vid
            .ok_or_else(|| BrepError::DegenerateTopology("missing origin corner".to_string()))?;
        let mut corner_edges = Vec::new();
        for (eid, e) in model.edges.iter() {
            if e.start == cv || e.end == cv {
                corner_edges.push(eid);
            }
        }
        assert_eq!(corner_edges.len(), 3);

        let r = 0.5_f64;
        let (fillet_solid, hist) = fillet_edges(&mut model, box_solid, &corner_edges, r)?;
        let rep = model.check_manifold_and_euler(fillet_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);

        let expected_vol =
            l * l * l - 3.0 * (1.0 - PI / 4.0) * r * r * (l - r) - (1.0 - PI / 6.0) * r.powi(3);
        assert!(
            (rep.volume - expected_vol).abs() < 1e-7,
            "expected {expected_vol}, got {}",
            rep.volume
        );

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        let has_sphere = gen_faces.iter().any(|&fid| {
            model
                .faces
                .get(fid)
                .is_some_and(|f| f.surface.kind() == SurfaceKind::Sphere)
        });
        assert!(has_sphere);
        verify_g1_continuity_across_generated_faces(&model, fillet_solid, &gen_faces, 1e-9)?;
        Ok(())
    }

    #[test]
    fn fillet_plane_cylinder_boss_produces_exact_torus_and_g1() -> Result<(), BrepError> {
        // Plate [0, 8] x [0, 8] x [0, 2] union boss cylinder at (4, 4, 2), r = 1.5, h = 3.0.
        let mut plate_m = BrepModel::new();
        let plate_s = plate_m.make_box([0.0, 0.0, 0.0], [8.0, 8.0, 2.0])?;
        let r_cyl = 1.5_f64;
        let h_cyl = 3.0_f64;
        let mut boss_m = BrepModel::new();
        let boss_s = boss_m.make_cylinder([4.0, 4.0, 1.0], [0.0, 0.0, 1.0], r_cyl, h_cyl + 1.0)?;

        let (mut union_m, _) =
            boolean_solids(&plate_m, plate_s, &boss_m, boss_s, BooleanOp::Union)?;
        let Some((union_s, _)) = union_m.solids.iter().next() else {
            return Err(BrepError::BooleanError(
                "missing boss union solid".to_string(),
            ));
        };
        let v_union = union_m.check_manifold_and_euler(union_s)?.volume;

        // Collect all edges on z = 2.0 shared by Plane and Cylinder.
        let mut boss_base_edges = Vec::new();
        for (eid, e) in union_m.edges.iter() {
            let pm = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
            if (pm[2] - 2.0).abs() < 1e-6 && ((pm[0] - 4.0).hypot(pm[1] - 4.0) - r_cyl).abs() < 1e-6
            {
                boss_base_edges.push(eid);
            }
        }
        assert!(!boss_base_edges.is_empty());

        let r_fil = 0.4_f64;
        let (fil_s, hist) = fillet_edges(&mut union_m, union_s, &boss_base_edges, r_fil)?;
        let rep = union_m.check_manifold_and_euler(fil_s)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);

        let v_added =
            2.0 * PI * r_fil * r_fil * ((1.0 - PI / 4.0) * r_cyl + (5.0 / 6.0 - PI / 4.0) * r_fil);
        let expected_vol = v_union + v_added;
        assert!(
            (rep.volume - expected_vol).abs() < 1e-7,
            "expected {expected_vol}, got {}",
            rep.volume
        );

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        assert!(!gen_faces.is_empty());
        assert!(gen_faces.iter().all(|&fid| {
            union_m
                .faces
                .get(fid)
                .is_some_and(|f| f.surface.kind() == SurfaceKind::Torus)
        }));
        verify_g1_continuity_across_generated_faces(&union_m, fil_s, &gen_faces, 1e-9)?;
        Ok(())
    }

    fn verify_g1_for_setback_or_variable(
        model: &BrepModel,
        solid: crate::arena::SolidId,
        generated_faces: &[crate::arena::FaceId],
        tol: f64,
    ) -> Result<f64, BrepError> {
        let sh_id = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let all_faces = &model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces;

        let mut max_err = 0.0_f64;
        for &gf in generated_faces {
            let f_gen = model
                .faces
                .get(gf)
                .ok_or_else(|| BrepError::InvalidEntityId("gen face".to_string()))?;
            let mut checked_rails = 0usize;
            for ce_id in model.loop_coedges(f_gen.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("ce".to_string()))?;
                let ring = model.edge_coedges(ce.edge)?;
                assert_eq!(ring.len(), 2);
                let twin_id = if ring[0] == ce_id { ring[1] } else { ring[0] };
                let twin_ce = model
                    .coedges
                    .get(twin_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("twin".to_string()))?;
                let twin_lp = model
                    .loops
                    .get(twin_ce.face_loop)
                    .ok_or_else(|| BrepError::InvalidEntityId("twin lp".to_string()))?;
                if !all_faces.contains(&twin_lp.face) || twin_lp.face == gf {
                    continue;
                }
                let f_adj = model
                    .faces
                    .get(twin_lp.face)
                    .ok_or_else(|| BrepError::InvalidEntityId("adj face".to_string()))?;

                let edge = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?;
                let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
                let pt_mid = edge.curve.try_eval(t_mid)?;
                let (um1, vm1) = f_gen.surface.uv_project(pt_mid)?;
                let (um2, vm2) = f_adj.surface.uv_project(pt_mid)?;
                let nm1 = f_gen.face_normal_at(um1, vm1);
                let nm2 = f_adj.face_normal_at(um2, vm2);
                // Skip non-filleted perpendicular/oblique end caps (meeting at sharp angle).
                if !generated_faces.contains(&twin_lp.face) && dot3(nm1, nm2) < 0.5 {
                    continue;
                }
                checked_rails += 1;

                for k in 1..4 {
                    let t = edge.t_range.0 + (edge.t_range.1 - edge.t_range.0) * ((k as f64) / 4.0);
                    let pt = edge.curve.try_eval(t)?;
                    let (u1, v1) = f_gen.surface.uv_project(pt)?;
                    let (u2, v2) = f_adj.surface.uv_project(pt)?;
                    let n1 = f_gen.face_normal_at(u1, v1);
                    let n2 = f_adj.face_normal_at(u2, v2);
                    let err = 1.0 - dot3(n1, n2);
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(
                        err < tol,
                        "G1 normal discontinuity across seam: err={err:.3e}, n1={n1:?}, n2={n2:?}"
                    );
                }
            }
            assert!(
                checked_rails >= 2,
                "expected at least 2 G1 seams on {gf:?}, found {checked_rails}"
            );
        }
        Ok(max_err)
    }

    fn make_square_pyramid(
        model: &mut BrepModel,
        half_base: f64,
        height: f64,
    ) -> Result<(crate::arena::SolidId, crate::arena::VertexId), BrepError> {
        let a = half_base;
        let pts = [
            [-a, -a, 0.0],
            [a, -a, 0.0],
            [a, a, 0.0],
            [-a, a, 0.0],
            [0.0, 0.0, height],
        ];
        let v: Vec<_> = pts
            .iter()
            .map(|&p| model.add_vertex(p))
            .collect::<Result<_, _>>()?;
        let (solid, shell) = model.create_solid_shell();

        let add_line_edge =
            |m: &mut BrepModel, i: usize, j: usize| -> Result<crate::arena::EdgeId, BrepError> {
                let p0 = pts[i];
                let p1 = pts[j];
                let len = norm3(sub3(p1, p0));
                let c = Curve::line(p0, sub3(p1, p0))?;
                Ok(m.add_edge(v[i], v[j], c, (0.0, len)))
            };

        // Base edges 0..4 (CCW from +Z: 0->1->2->3->0).
        let eb0 = add_line_edge(model, 0, 1)?;
        let eb1 = add_line_edge(model, 1, 2)?;
        let eb2 = add_line_edge(model, 2, 3)?;
        let eb3 = add_line_edge(model, 3, 0)?;
        // Slant edges from base corner to apex (4).
        let es0 = add_line_edge(model, 0, 4)?;
        let es1 = add_line_edge(model, 1, 4)?;
        let es2 = add_line_edge(model, 2, 4)?;
        let es3 = add_line_edge(model, 3, 4)?;

        // Base face (outward normal -Z, loop CW from +Z: 0->3->2->1->0).
        let base_surf = Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])?;
        let _ = model.add_face_with_loops(
            shell,
            base_surf,
            true,
            &[
                (eb3, false, None),
                (eb2, false, None),
                (eb1, false, None),
                (eb0, false, None),
            ],
            &[],
        )?;

        // 4 triangular side faces (outward normals).
        let side_defs = [
            (0, 1, eb0, es1, es0),
            (1, 2, eb1, es2, es1),
            (2, 3, eb2, es3, es2),
            (3, 0, eb3, es0, es3),
        ];
        for (i0, i1, e_base, e_up, e_dn) in side_defs {
            let p0 = pts[i0];
            let p1 = pts[i1];
            let pa = pts[4];
            let n = crate::surface::normalize3(
                crate::surface::cross3(sub3(p1, p0), sub3(pa, p0)),
                "pyramid side n",
            )?;
            let surf = Surface::plane(p0, n)?;
            let _ = model.add_face_with_loops(
                shell,
                surf,
                true,
                &[
                    (e_base, true, None),
                    (e_up, true, None),
                    (e_dn, false, None),
                ],
                &[],
            )?;
        }
        Ok((solid, v[4]))
    }

    #[test]
    fn variable_fillet_linear_box_edge_exact_volume_euler_and_g1() -> Result<(), BrepError> {
        let l = 10.0_f64;
        let w = 6.0_f64;
        let h = 6.0_f64;
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;

        // Find edge along X at (y = 0, z = 0).
        let mut target_edge = None;
        for (eid, e) in model.edges.iter() {
            let p0 = model.vertex_point(e.start)?;
            let p1 = model.vertex_point(e.end)?;
            if p0[1].abs() < 1e-12
                && p1[1].abs() < 1e-12
                && p0[2].abs() < 1e-12
                && p1[2].abs() < 1e-12
            {
                target_edge = Some(eid);
                break;
            }
        }
        let eid = target_edge
            .ok_or_else(|| BrepError::DegenerateTopology("missing X edge".to_string()))?;

        let r0 = 0.5_f64;
        let r1 = 1.5_f64;
        let law = RadiusLaw::Linear { start: r0, end: r1 };
        let (fil_solid, hist) = fillet_edges_variable(&mut model, box_solid, &[(eid, law)])?;
        let rep = model.check_manifold_and_euler(fil_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);

        let expected_vol = l * w * h - (1.0 - PI / 4.0) * l * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
        let rel_err = (rep.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 1e-5,
            "linear variable fillet volume rel_err={rel_err:.3e} (expected {expected_vol}, got {})",
            rep.volume
        );

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        assert_eq!(gen_faces.len(), 1);
        let max_g1 = verify_g1_for_setback_or_variable(&model, fil_solid, &gen_faces, 1e-6)?;
        assert!(max_g1 < 1e-6);
        Ok(())
    }

    #[test]
    fn variable_fillet_cubic_hermite_and_samples_exact_volume_and_g1() -> Result<(), BrepError> {
        let l = 10.0_f64;
        let w = 6.0_f64;
        let h = 6.0_f64;

        // 8-point Gauss-Legendre nodes/weights on [0, 1] for exact polynomial integration up to degree 15.
        let gl_x = [
            0.019_855_071_751_231_884,
            0.101_666_761_293_186_63,
            0.237_233_795_041_835_5,
            0.408_282_678_752_175_1,
            0.591_717_321_247_825,
            0.762_766_204_958_164_5,
            0.898_333_238_706_813_4,
            0.980_144_928_248_768_1,
        ];
        let gl_w = [
            0.050_614_268_145_188_13,
            0.111_190_517_226_687_23,
            0.156_853_322_938_943_64,
            0.181_341_891_689_181,
            0.181_341_891_689_181,
            0.156_853_322_938_943_64,
            0.111_190_517_226_687_23,
            0.050_614_268_145_188_13,
        ];

        let laws = [
            RadiusLaw::CubicHermite {
                start: 0.5,
                end: 1.4,
                start_slope: 0.8,
                end_slope: -0.4,
            },
            RadiusLaw::Samples(vec![(0.0, 0.5), (0.35, 1.2), (0.7, 0.8), (1.0, 1.4)]),
        ];

        for law in laws {
            let mut model = BrepModel::new();
            let box_solid = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;
            let mut target_edge = None;
            for (eid, e) in model.edges.iter() {
                let p0 = model.vertex_point(e.start)?;
                let p1 = model.vertex_point(e.end)?;
                if p0[1].abs() < 1e-12
                    && p1[1].abs() < 1e-12
                    && p0[2].abs() < 1e-12
                    && p1[2].abs() < 1e-12
                {
                    target_edge = Some(eid);
                    break;
                }
            }
            let eid = target_edge
                .ok_or_else(|| BrepError::DegenerateTopology("missing X edge".to_string()))?;

            let (fil_solid, hist) =
                fillet_edges_variable(&mut model, box_solid, &[(eid, law.clone())])?;
            let rep = model.check_manifold_and_euler(fil_solid)?;
            assert_eq!(rep.euler_characteristic, 2);
            assert_eq!(rep.genus, 0);

            let mut r2_int = 0.0_f64;
            for (&t, &wt) in gl_x.iter().zip(gl_w.iter()) {
                let r = law.evaluate(t)?;
                r2_int += wt * r * r;
            }
            let expected_vol = l * w * h - (1.0 - PI / 4.0) * l * r2_int;
            let rel_err = (rep.volume - expected_vol).abs() / expected_vol;
            assert!(
                rel_err < 1e-5,
                "variable fillet volume rel_err={rel_err:.3e} (expected {expected_vol}, got {})",
                rep.volume
            );

            let gen_faces: Vec<_> = hist
                .faces
                .iter()
                .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
                .flat_map(|fe| fe.results.iter().copied())
                .collect();
            let max_g1 = verify_g1_for_setback_or_variable(&model, fil_solid, &gen_faces, 1e-6)?;
            assert!(max_g1 < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn fillet_three_edge_unequal_radii_box_corner_setback_g1() -> Result<(), BrepError> {
        let l = 8.0_f64;
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [l, l, l])?;
        let orig_vol = model.check_manifold_and_euler(box_solid)?.volume;

        let mut corner_vid = None;
        for (vid, v) in model.vertices.iter() {
            if norm3(v.point) < 1e-12 {
                corner_vid = Some(vid);
                break;
            }
        }
        let cv = corner_vid
            .ok_or_else(|| BrepError::DegenerateTopology("missing origin corner".to_string()))?;
        let mut corner_edges = Vec::new();
        for (eid, e) in model.edges.iter() {
            if e.start == cv || e.end == cv {
                corner_edges.push(eid);
            }
        }
        assert_eq!(corner_edges.len(), 3);

        let edge_laws = vec![
            (corner_edges[0], RadiusLaw::Constant(0.6)),
            (corner_edges[1], RadiusLaw::Constant(0.9)),
            (corner_edges[2], RadiusLaw::Constant(1.2)),
        ];
        let (fil_solid, hist) = fillet_edges_variable(&mut model, box_solid, &edge_laws)?;
        let rep = model.check_manifold_and_euler(fil_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);
        assert!(rep.volume > 0.0 && rep.volume < orig_vol);

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        // 3 cylinder fillets + 6 NURBS setback quads.
        assert_eq!(gen_faces.len(), 9);
        let max_g1 = verify_g1_for_setback_or_variable(&model, fil_solid, &gen_faces, 1e-4)?;
        assert!(max_g1 < 1e-4);
        Ok(())
    }

    #[test]
    fn fillet_three_edge_curved_cylinder_plane_plane_corner_setback_g1() -> Result<(), BrepError> {
        // Extruded quarter-disk of radius 4.0, height 4.0:
        // Vertex (4, 0, 4) joins Top Plane, Front Plane (y=0), and Cylinder (x^2+y^2=16).
        let r_cyl = 4.0_f64;
        let h = 4.0_f64;
        let profile = Profile2d {
            plane_origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
            outer: ProfileLoop2d {
                segments: vec![
                    ProfileSegment2d::Line {
                        start: [0.0, 0.0],
                        end: [r_cyl, 0.0],
                    },
                    ProfileSegment2d::Arc {
                        center: [0.0, 0.0],
                        radius: r_cyl,
                        start_angle: 0.0,
                        sweep: PI / 2.0,
                    },
                    ProfileSegment2d::Line {
                        start: [0.0, r_cyl],
                        end: [0.0, 0.0],
                    },
                ],
                segment_ids: vec![0, 1, 2],
            },
            holes: Vec::new(),
        };
        let mut model = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(h, false, OriginFeature::new(1, 0)),
        )?;
        let orig_vol = model.check_manifold_and_euler(solid)?.volume;

        let target_pt = [r_cyl, 0.0, h];
        let mut corner_vid = None;
        for (vid, v) in model.vertices.iter() {
            if norm3(sub3(v.point, target_pt)) < 1e-6 {
                corner_vid = Some(vid);
                break;
            }
        }
        let cv = corner_vid.ok_or_else(|| {
            BrepError::DegenerateTopology("missing cylinder-plane-plane corner".to_string())
        })?;
        let mut corner_edges = Vec::new();
        for (eid, e) in model.edges.iter() {
            if e.start == cv || e.end == cv {
                corner_edges.push(eid);
            }
        }
        assert_eq!(corner_edges.len(), 3);

        let edge_laws: Vec<_> = corner_edges
            .iter()
            .map(|&eid| (eid, RadiusLaw::Constant(0.45)))
            .collect();
        let (fil_solid, hist) = fillet_edges_variable(&mut model, solid, &edge_laws)?;
        let rep = model.check_manifold_and_euler(fil_solid)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);
        assert!(rep.volume > 0.0 && rep.volume < orig_vol);

        let gen_faces: Vec<_> = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .collect();
        assert_eq!(gen_faces.len(), 9);
        let max_g1 = verify_g1_for_setback_or_variable(&model, fil_solid, &gen_faces, 1e-4)?;
        assert!(max_g1 < 1e-4);
        Ok(())
    }

    #[test]
    fn fillet_four_edge_square_pyramid_apex_equal_and_unequal_radii() -> Result<(), BrepError> {
        let radii_cases: [[f64; 4]; 2] = [[0.35, 0.35, 0.35, 0.35], [0.25, 0.35, 0.45, 0.30]];

        for radii in radii_cases {
            let mut model = BrepModel::new();
            let (pyr_solid, apex_vid) = make_square_pyramid(&mut model, 3.0, 5.0)?;
            let orig_vol = model.check_manifold_and_euler(pyr_solid)?.volume;

            let mut apex_edges = Vec::new();
            for (eid, e) in model.edges.iter() {
                if e.start == apex_vid || e.end == apex_vid {
                    apex_edges.push(eid);
                }
            }
            assert_eq!(apex_edges.len(), 4);

            let edge_laws: Vec<_> = apex_edges
                .iter()
                .zip(radii.iter())
                .map(|(&eid, &r)| (eid, RadiusLaw::Constant(r)))
                .collect();
            let (fil_solid, hist) = fillet_edges_variable(&mut model, pyr_solid, &edge_laws)?;
            let rep = model.check_manifold_and_euler(fil_solid)?;
            assert_eq!(rep.euler_characteristic, 2);
            assert_eq!(rep.genus, 0);
            assert!(
                rep.volume.is_finite() && rep.volume > 0.0 && rep.volume < orig_vol,
                "expected 0 < vol < {orig_vol}, got {}",
                rep.volume
            );

            let gen_faces: Vec<_> = hist
                .faces
                .iter()
                .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
                .flat_map(|fe| fe.results.iter().copied())
                .collect();
            // 4 cylinder fillets + 8 NURBS setback quads.
            assert_eq!(gen_faces.len(), 12);
            let max_g1 = verify_g1_for_setback_or_variable(&model, fil_solid, &gen_faces, 1e-4)?;
            assert!(max_g1 < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn radius_law_validation_and_evaluation() -> Result<(), BrepError> {
        assert!(RadiusLaw::Constant(0.0).evaluate(0.5).is_err());
        assert!(RadiusLaw::Constant(-1.0).evaluate(0.5).is_err());
        assert!(RadiusLaw::Constant(f64::NAN).evaluate(0.5).is_err());
        assert!(RadiusLaw::Constant(1.0).evaluate(-0.1).is_err());
        assert!(RadiusLaw::Constant(1.0).evaluate(1.1).is_err());

        let lin = RadiusLaw::Linear {
            start: 0.5,
            end: 1.5,
        };
        assert!((lin.evaluate(0.0)? - 0.5).abs() < 1e-14);
        assert!((lin.evaluate(0.5)? - 1.0).abs() < 1e-14);
        assert!((lin.evaluate(1.0)? - 1.5).abs() < 1e-14);

        let herm = RadiusLaw::CubicHermite {
            start: 0.5,
            end: 1.5,
            start_slope: 0.0,
            end_slope: 0.0,
        };
        assert!((herm.evaluate(0.0)? - 0.5).abs() < 1e-14);
        assert!((herm.evaluate(0.5)? - 1.0).abs() < 1e-14);
        assert!((herm.evaluate(1.0)? - 1.5).abs() < 1e-14);

        let samples = RadiusLaw::Samples(vec![(0.0, 0.4), (0.5, 1.0), (1.0, 0.6)]);
        assert!((samples.evaluate(0.0)? - 0.4).abs() < 1e-14);
        assert!((samples.evaluate(0.5)? - 1.0).abs() < 1e-14);
        assert!((samples.evaluate(1.0)? - 0.6).abs() < 1e-14);

        assert!(
            RadiusLaw::Samples(vec![(0.0, 0.5), (0.5, 0.8), (0.4, 1.0)])
                .evaluate(0.5)
                .is_err()
        );
        assert!(RadiusLaw::Samples(vec![(0.0, 0.5)]).evaluate(0.5).is_err());
        Ok(())
    }

    #[test]
    fn oversized_fillet_reports_exact_ball_does_not_fit_max_radius() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let all_edges: Vec<_> = model.edges.iter().map(|(eid, _)| eid).collect();
        assert_eq!(all_edges.len(), 12);

        // All-edge fillet on 10x10x10 mm box: opposing rails meet at L / 2 = 5.0 mm.
        let err_all = fillet_edges(&mut model, box_solid, &all_edges, 8.0);
        let Err(BrepError::BallDoesNotFit {
            edge_id,
            requested_radius,
            max_radius_mm,
        }) = err_all
        else {
            return Err(BrepError::BooleanError(format!(
                "expected BallDoesNotFit for all-edge fillet, got {err_all:?}"
            )));
        };
        assert!(all_edges.contains(&edge_id));
        assert!((requested_radius - 8.0).abs() < 1e-12);
        assert!(
            (max_radius_mm - 5.0).abs() < 1e-3,
            "expected max_radius_mm = 5.0, got {max_radius_mm}"
        );

        // Single-edge fillet on 10x10x10 mm box: full adjacent face span is L = 10.0 mm.
        let single_eid = all_edges[0];
        let err_single = fillet_edges(&mut model, box_solid, &[single_eid], 12.0);
        let Err(BrepError::BallDoesNotFit {
            edge_id,
            requested_radius,
            max_radius_mm,
        }) = err_single
        else {
            return Err(BrepError::BooleanError(format!(
                "expected BallDoesNotFit for single-edge fillet, got {err_single:?}"
            )));
        };
        assert_eq!(edge_id, single_eid);
        assert!((requested_radius - 12.0).abs() < 1e-12);
        assert!(
            (max_radius_mm - 10.0).abs() < 1e-3,
            "expected max_radius_mm = 10.0, got {max_radius_mm}"
        );

        // Oversized chamfer on single edge reports the same 10.0 mm geometric limit.
        let err_chamfer = chamfer_edges(&mut model, box_solid, &[single_eid], 12.0, 12.0);
        let Err(BrepError::BallDoesNotFit {
            edge_id,
            requested_radius,
            max_radius_mm,
        }) = err_chamfer
        else {
            return Err(BrepError::BooleanError(format!(
                "expected BallDoesNotFit for single-edge chamfer, got {err_chamfer:?}"
            )));
        };
        assert_eq!(edge_id, single_eid);
        assert!((requested_radius - 12.0).abs() < 1e-12);
        assert!(
            (max_radius_mm - 10.0).abs() < 1e-3,
            "expected max_radius_mm = 10.0, got {max_radius_mm}"
        );

        Ok(())
    }

    #[test]
    fn fillet_closed_u_nurbs_blade_loft_concave_root_watertight() -> Result<(), BrepError> {
        use std::f64::consts::TAU;

        use cadr_nurbs::NurbsCurve;

        use crate::sweep::{EndCondition, NurbsLoftSpec, loft_nurbs_solid};

        let make_blade_section =
            |z: f64, rx: f64, ry: f64, twist_rad: f64| -> Result<NurbsCurve, BrepError> {
                let (st, ct) = twist_rad.sin_cos();
                let base = NurbsCurve::circle_arc(
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    1.0,
                    0.0,
                    TAU,
                )?;
                let ctrl: Vec<[f64; 4]> = base
                    .control_points()
                    .iter()
                    .map(|&[wx, wy, _wz, w]| {
                        let x = wx * rx;
                        let y = wy * ry;
                        let xr = x * ct - y * st;
                        let yr = x * st + y * ct;
                        [xr, yr, w * z, w]
                    })
                    .collect();
                Ok(NurbsCurve::new(base.degree(), base.knots().to_vec(), ctrl)?)
            };

        for twist_rad in [0.0_f64, 0.12_f64] {
            let mut plate_m = BrepModel::new();
            let plate_s = plate_m.make_box([-6.0, -6.0, 0.0], [12.0, 12.0, 2.0])?;

            let sec0 = make_blade_section(1.0, 2.4, 1.2, 0.0)?;
            let sec1 = make_blade_section(6.0, 1.5, 0.75, twist_rad)?;
            let mut boss_m = BrepModel::new();
            let (boss_s, _) = loft_nurbs_solid(
                &mut boss_m,
                &NurbsLoftSpec {
                    sections: vec![sec0, sec1],
                    start_condition: EndCondition::Free,
                    end_condition: EndCondition::Free,
                    guides: Vec::new(),
                },
            )?;

            let (mut union_m, _) =
                boolean_solids(&plate_m, plate_s, &boss_m, boss_s, BooleanOp::Union)?;
            assert_eq!(union_m.solids.len(), 1);
            let Some((union_s, _)) = union_m.solids.iter().next() else {
                return Err(BrepError::BooleanError(
                    "missing blade union solid".to_string(),
                ));
            };
            let v_union = union_m.check_manifold_and_euler(union_s)?.volume;

            let mut root_edges = Vec::new();
            for (eid, e) in union_m.edges.iter() {
                let pm = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
                if e.start == e.end
                    && (pm[2] - 2.0).abs() < 1e-5
                    && pm[0].abs() < 5.0
                    && pm[1].abs() < 5.0
                {
                    root_edges.push(eid);
                }
            }
            assert_eq!(root_edges.len(), 1);

            let (fil_s, hist) = fillet_edges(&mut union_m, union_s, &root_edges, 0.35)
                .map_err(|err| BrepError::BooleanError(format!("twist_rad={twist_rad}: {err}")))?;
            let rep = union_m.check_manifold_and_euler(fil_s)?;
            assert_eq!(rep.shells, 1);
            assert_eq!(rep.euler_characteristic, 2);
            assert_eq!(rep.genus, 0);
            assert!(rep.volume > v_union);

            let sh_id = union_m
                .solids
                .get(fil_s)
                .ok_or_else(|| BrepError::InvalidEntityId("missing filleted solid".to_string()))?
                .outer_shell;
            let sh_faces = &union_m
                .shells
                .get(sh_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing filleted shell".to_string()))?
                .faces;
            for &fid in sh_faces {
                let f = union_m
                    .faces
                    .get(fid)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing face".to_string()))?;
                for lid in std::iter::once(f.outer_loop).chain(f.inner_loops.iter().copied()) {
                    for ce_id in union_m.loop_coedges(lid)? {
                        let ce = union_m.coedges.get(ce_id).ok_or_else(|| {
                            BrepError::InvalidEntityId("missing coedge".to_string())
                        })?;
                        assert_eq!(union_m.edge_coedges(ce.edge)?.len(), 2);
                    }
                }
            }

            let gen_faces: Vec<_> = hist
                .faces
                .iter()
                .filter(|fe| fe.kind == crate::history::EvolutionKind::Generated)
                .flat_map(|fe| fe.results.iter().copied())
                .collect();
            assert_eq!(gen_faces.len(), 1);
            let max_g1 = verify_g1_for_setback_or_variable(&union_m, fil_s, &gen_faces, 1e-4)?;
            assert!(max_g1 < 1e-4);
        }

        Ok(())
    }
}
