//! Constant-radius rolling-ball edge fillets (`Cylinder`, `Torus`, `Sphere` corners, NURBS)
//! and planar/analytic edge chamfers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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
    Curve, Curve2d, LinePlaneIntersection, Surface, SurfaceKind, add3, cross3, dot3,
    intersect_line_plane, neg3, norm3, normalize3, scale3, sub3,
};
use crate::topology::BrepModel;
use crate::trim::{
    RawUvSeg, TrimCurveInput, TrimmedEdgeSegment, averaged_knots_over_params,
    build_synchronized_pcurve, extract_face_uv_segments, reverse_curve_pair, reverse_trimmed_loop,
    solve_dense_linear, split_face_in_uv, split_uv_loops_internal, subsegment_curve3d, wrap_near,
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

    let mut trims_per_face: HashMap<FaceId, Vec<TrimCurveInput>> = HashMap::new();
    let mut drop_pts_per_face: HashMap<FaceId, Vec<[f64; 3]>> = HashMap::new();
    let mut concave_pockets_per_face: HashMap<FaceId, Vec<ConcaveCapPocket>> = HashMap::new();
    let mut generated_faces: Vec<SurvivingCurvedFace> = Vec::new();
    let mut touched_faces: HashSet<FaceId> = HashSet::new();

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
/// and `Sphere` (3-edge planar corner) blends with `Surface::offset` + SSI general fallback.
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
    let info = collect_solid_topology_info(model, solid)?;
    let target_ids = validate_target_edges(model, &info, edges)?;
    let target_geoms = analyze_target_edges(model, &info, &target_ids)?;

    let mut trims_per_face: HashMap<FaceId, Vec<TrimCurveInput>> = HashMap::new();
    let mut drop_pts_per_face: HashMap<FaceId, Vec<[f64; 3]>> = HashMap::new();
    let mut concave_pockets_per_face: HashMap<FaceId, Vec<ConcaveCapPocket>> = HashMap::new();
    let mut generated_faces: Vec<SurvivingCurvedFace> = Vec::new();
    let mut touched_faces: HashSet<FaceId> = HashSet::new();

    // Detect 3-edge planar corners where 3 filleted Plane-Plane edges meet.
    let corner_spheres = detect_3edge_planar_corners(model, &info, &target_geoms, radius)?;

    // Group closed/split Plane-Cylinder circular edge chains sharing (f_plane, f_cyl).
    let (torus_groups, remaining_indices) = group_plane_cylinder_rings(model, &target_geoms)?;

    for group in torus_groups {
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

    // Precompute edge fillet cylinder/nurbs surfaces for remaining edges so 2-edge miters and
    // 3-edge corner spheres share exact contact arcs.
    let mut plane_plane_cyls: HashMap<EdgeId, PlanePlaneFilletData> = HashMap::new();
    for &idx in &remaining_indices {
        let tg = &target_geoms[idx];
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
        if f1.surface.kind() == SurfaceKind::Plane
            && f2.surface.kind() == SurfaceKind::Plane
            && matches!(e.curve, Curve::Line { .. })
        {
            let data = compute_plane_plane_fillet_data(tg, &f1.surface, &f2.surface, radius)?;
            plane_plane_cyls.insert(tg.edge_id, data);
        }
    }

    for corner in &corner_spheres {
        generated_faces.push(corner.face.clone());
    }

    for &idx in &remaining_indices {
        let tg = &target_geoms[idx];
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

        touched_faces.insert(tg.f1);
        touched_faces.insert(tg.f2);
        push_edge_drop_samples(model, e, &mut drop_pts_per_face, &[tg.f1, tg.f2])?;

        if let Some(pp_data) = plane_plane_cyls.get(&tg.edge_id) {
            emit_plane_plane_fillet(
                model,
                &info,
                tg,
                e,
                pp_data,
                &plane_plane_cyls,
                &corner_spheres,
                &mut trims_per_face,
                &mut drop_pts_per_face,
                &mut concave_pockets_per_face,
                &mut touched_faces,
                &mut generated_faces,
            )?;
        } else {
            build_general_offset_ssi_fillet(
                model,
                &info,
                tg,
                e,
                &f1.surface,
                &f2.surface,
                radius,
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
    let mut seen = HashSet::new();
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

        let t_mid = 0.5 * (e.t_range.0 + e.t_range.1);
        let p_mid = e.curve.try_eval(t_mid)?;
        let t_e = e.curve.tangent(t_mid)?;
        let dir1 = if sense1 { t_e } else { neg3(t_e) };

        let (u1, v1) = f1.surface.uv_project(p_mid)?;
        let (u2, v2) = f2.surface.uv_project(p_mid)?;
        let n1 = f1.face_normal_at(u1, v1);
        let n2 = f2.face_normal_at(u2, v2);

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

fn push_edge_drop_samples(
    model: &BrepModel,
    edge: &crate::topology::Edge,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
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
    trims_per_face: &mut HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &mut HashMap<FaceId, Vec<ConcaveCapPocket>>,
    touched_faces: &mut HashSet<FaceId>,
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

    let target_set: HashSet<EdgeId> = all_targets.iter().map(|t| t.edge_id).collect();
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
    trims_per_face: &mut HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
    touched_faces: &mut HashSet<FaceId>,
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

fn detect_3edge_planar_corners(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    target_geoms: &[TargetEdgeGeom],
    radius: f64,
) -> Result<Vec<CornerSphereData>, BrepError> {
    let target_map: HashMap<EdgeId, &TargetEdgeGeom> =
        target_geoms.iter().map(|t| (t.edge_id, t)).collect();
    let mut out = Vec::new();

    for (&vid, ve) in &info.vertex_edges {
        if ve.len() != 3 {
            continue;
        }
        let mut tgs = Vec::with_capacity(3);
        let mut all_targets = true;
        for &eid in ve {
            if let Some(&tg) = target_map.get(&eid) {
                tgs.push(tg);
            } else {
                all_targets = false;
                break;
            }
        }
        if !all_targets || tgs.len() != 3 {
            continue;
        }
        if tgs.iter().any(|t| t.is_convex != tgs[0].is_convex) {
            continue;
        }

        // Collect the 3 distinct planar faces meeting at vid.
        let mut faces_at_v = Vec::with_capacity(3);
        for tg in &tgs {
            for fid in [tg.f1, tg.f2] {
                if !faces_at_v.contains(&fid) {
                    faces_at_v.push(fid);
                }
            }
        }
        if faces_at_v.len() != 3 {
            continue;
        }

        let mut all_planes = true;
        let mut off_planes = Vec::with_capacity(3);
        let mut face_normals = Vec::with_capacity(3);
        for &fid in &faces_at_v {
            let f = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("missing corner face".to_string()))?;
            let Surface::Plane { normal: sn, .. } = f.surface else {
                all_planes = false;
                break;
            };
            // All 3 edges share convex or concave sign consistently.
            let sign = if tgs[0].is_convex { -1.0 } else { 1.0 } * if f.sense { 1.0 } else { -1.0 };
            off_planes.push((sn, f.surface.offset(sign * radius)?, sign));
            face_normals.push(f.face_normal_at(0.0, 0.0));
        }
        if !all_planes || off_planes.len() != 3 {
            continue;
        }

        let br = intersect_surfaces(&off_planes[0].1, &off_planes[1].1)?;
        let Some(SsiBranch::Curve3d { curve: l12, .. }) = br.into_iter().next() else {
            continue;
        };
        let LinePlaneIntersection::Point { point: c_sph, .. } =
            intersect_line_plane(&l12, &off_planes[2].1)?
        else {
            continue;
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

        out.push(CornerSphereData {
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
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_plane_plane_fillet(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    pp: &PlanePlaneFilletData,
    all_pp: &HashMap<EdgeId, PlanePlaneFilletData>,
    corners: &[CornerSphereData],
    trims_per_face: &mut HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &mut HashMap<FaceId, Vec<ConcaveCapPocket>>,
    touched_faces: &mut HashSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let p_start = model.vertex_point(edge.start)?;
    let p_end = model.vertex_point(edge.end)?;
    let edge_len = norm3(sub3(p_end, p_start));
    let pad = edge_len * 0.5 + 1.0;

    trims_per_face
        .entry(tg.f1)
        .or_default()
        .push(TrimCurveInput {
            curve3d: pp.rail1.clone(),
            t_range: (-edge_len - pad, edge_len + pad),
            pcurve_hint: None,
        });
    trims_per_face
        .entry(tg.f2)
        .or_default()
        .push(TrimCurveInput {
            curve3d: pp.rail2.clone(),
            t_range: (-edge_len - pad, edge_len + pad),
            pcurve_hint: None,
        });

    let v0 = dot3(sub3(p_start, pp.p_spine), pp.t_spine);
    let v1 = dot3(sub3(p_end, pp.p_spine), pp.t_spine);
    let v_lo = v0.min(v1) - pad;
    let v_hi = v0.max(v1) + pad;

    let cyl_rect = build_cyl_rect_loop(&pp.cyl_surf, 0.0, pp.theta, v_lo, v_hi)?;
    let mut cyl_trims: Vec<TrimCurveInput> = Vec::new();
    let mut v_filters: Vec<(bool, f64)> = Vec::new();

    for (vid, v_pt) in [(edge.start, p_start), (edge.end, p_end)] {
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

fn group_plane_cylinder_rings(
    model: &BrepModel,
    target_geoms: &[TargetEdgeGeom],
) -> Result<(Vec<PlaneCylinderRingGroup>, Vec<usize>), BrepError> {
    let mut by_pair: BTreeMap<(FaceId, FaceId, bool), Vec<usize>> = BTreeMap::new();
    let mut remaining = Vec::new();

    for (idx, tg) in target_geoms.iter().enumerate() {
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
            by_pair.entry((fp, fc, tg.is_convex)).or_default().push(idx);
        } else {
            remaining.push(idx);
        }
    }

    let mut groups = Vec::new();
    for ((f_plane, f_cyl, is_convex), indices) in by_pair {
        let mut span = 0.0_f64;
        for &idx in &indices {
            let e = model
                .edges
                .get(target_geoms[idx].edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            span += e.t_range.1 - e.t_range.0;
        }
        if (span - TAU).abs() <= 1e-4 {
            groups.push(PlaneCylinderRingGroup {
                edge_indices: indices,
                f_plane,
                f_cyl,
                is_convex,
            });
        } else {
            remaining.extend(indices);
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
    trims_per_face: &mut HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
    touched_faces: &mut HashSet<FaceId>,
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

#[allow(clippy::too_many_arguments)]
fn build_general_offset_ssi_fillet(
    model: &BrepModel,
    info: &SolidTopologyInfo,
    tg: &TargetEdgeGeom,
    edge: &crate::topology::Edge,
    s1: &Surface,
    s2: &Surface,
    radius: f64,
    trims_per_face: &mut HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &mut HashMap<FaceId, Vec<[f64; 3]>>,
    touched_faces: &mut HashSet<FaceId>,
    generated_faces: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    let off1 = s1.offset(tg.s1_sign * radius)?;
    let off2 = s2.offset(tg.s2_sign * radius)?;
    let branches = intersect_surfaces_bounded(&off1, None, &off2, None, 1e-8)?;

    let mut chosen_spine: Option<(Curve, (f64, f64))> = None;
    let mut best_dist = f64::INFINITY;
    for br in branches {
        if let SsiBranch::Curve3d { curve, t_range, .. } = br {
            let tr = t_range.unwrap_or(match &curve {
                Curve::Line { .. } => (-20.0, 20.0),
                Curve::Circle { .. } | Curve::Ellipse { .. } => (0.0, TAU),
                Curve::Nurbs(nc) => nc.domain(),
            });
            if let Ok((_, q)) = curve.project(tg.p_mid) {
                let d = norm3(sub3(q, tg.p_mid));
                if d < best_dist {
                    best_dist = d;
                    chosen_spine = Some((curve, tr));
                }
            }
        }
    }
    let Some((spine_c, spine_r)) = chosen_spine else {
        return Err(BrepError::BooleanError(
            "offset surfaces produced no rolling-ball spine curve".to_string(),
        ));
    };

    let is_closed = edge.start == edge.end;
    let p_start = model.vertex_point(edge.start)?;
    let p_end = model.vertex_point(edge.end)?;
    let n_u = 25usize;
    let (u0, u1) = if is_closed {
        spine_r
    } else {
        let (ts, _) = spine_c.project(p_start)?;
        let (mut te, _) = spine_c.project(p_end)?;
        if matches!(spine_c, Curve::Circle { .. } | Curve::Ellipse { .. }) {
            while te - ts > PI {
                te -= TAU;
            }
            while te - ts < -PI {
                te += TAU;
            }
        }
        (ts.min(te), ts.max(te))
    };

    let mut q1_pts = Vec::with_capacity(n_u);
    let mut q2_pts = Vec::with_capacity(n_u);
    let mut u_params = Vec::with_capacity(n_u);
    let mut arcs = Vec::with_capacity(n_u);

    for k in 0..n_u {
        let frac = (k as f64) / ((n_u - 1) as f64);
        let t = if k + 1 == n_u {
            u1
        } else {
            u0 + frac * (u1 - u0)
        };
        let c_pt = spine_c.try_eval(t)?;
        let (uu1, vv1) = s1.uv_project(c_pt)?;
        let (uu2, vv2) = s2.uv_project(c_pt)?;
        let p1 = s1.try_eval(uu1, vv1)?;
        let p2 = s2.try_eval(uu2, vv2)?;
        let d1_dir = normalize3(sub3(p1, c_pt), "arc d1")?;
        let d2_dir = normalize3(sub3(p2, c_pt), "arc d2")?;
        let arc_n = normalize3(cross3(d1_dir, d2_dir), "arc n")?;
        let y_dir = cross3(arc_n, d1_dir);
        let sweep = dot3(d1_dir, d2_dir).clamp(-1.0, 1.0).acos();
        let arc_k = circle_arc_2span(c_pt, d1_dir, y_dir, radius, sweep)?;
        arcs.push(arc_k);
        q1_pts.push(p1);
        q2_pts.push(p2);
        u_params.push(t);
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
        cols.push(rhs);
    }
    let mut ctrl_pts = Vec::with_capacity(n_u * nv);
    for i in 0..n_u {
        for col in &cols {
            ctrl_pts.push(col[i]);
        }
    }

    let fillet_ns = NurbsSurface::new(deg_u, deg_v, knots_u, knots_v, n_u, nv, ctrl_pts)?;
    let fillet_surf = Surface::nurbs(fillet_ns);

    let r1_c = Curve::Nurbs(crate::trim::interpolate_3d_with_params(
        &q1_pts, &u_params, 3,
    )?);
    let r2_c = Curve::Nurbs(crate::trim::interpolate_3d_with_params(
        &q2_pts, &u_params, 3,
    )?);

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

    let sense_n = fillet_surf.try_normal(0.5 * (u0 + u1), 0.5)?;
    let fillet_sense = dot3(sense_n, add3(tg.n1_mid, tg.n2_mid)) > 0.0;
    let cap0 = Curve::Nurbs(arcs[0].clone());
    let cap1 = Curve::Nurbs(arcs[n_u - 1].clone());
    let c0_r = arcs[0].domain();
    let c1_r = arcs[n_u - 1].domain();

    if !is_closed {
        for (vid, cap_c, cap_r) in [
            (edge.start, cap0.clone(), c0_r),
            (edge.end, cap1.clone(), c1_r),
        ] {
            if let Some(vf) = info.vertex_faces.get(&vid) {
                let vp = model.vertex_point(vid)?;
                for &cf in vf {
                    if cf != tg.f1 && cf != tg.f2 {
                        touched_faces.insert(cf);
                        trims_per_face.entry(cf).or_default().push(TrimCurveInput {
                            curve3d: cap_c.clone(),
                            t_range: cap_r,
                            pcurve_hint: None,
                        });
                        drop_pts_per_face.entry(cf).or_default().push(vp);
                    }
                }
            }
        }
    }

    let p_00 = q1_pts[0];
    let p_10 = q1_pts[n_u - 1];
    let p_11 = q2_pts[n_u - 1];
    let p_01 = q2_pts[0];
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
    if !fillet_sense {
        reverse_trimmed_loop(&mut outer);
    }

    generated_faces.push(SurvivingCurvedFace {
        evo_tag: TopoTag::from_edge(0, tg.edge_id),
        evo_kind: EvolutionKind::Generated,
        surface: fillet_surf,
        sense: fillet_sense,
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
    touched_faces: &HashSet<FaceId>,
    trims_per_face: &HashMap<FaceId, Vec<TrimCurveInput>>,
    drop_pts_per_face: &HashMap<FaceId, Vec<[f64; 3]>>,
    concave_pockets: &HashMap<FaceId, Vec<ConcaveCapPocket>>,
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

    use super::{chamfer_edges, fillet_edges};
    use crate::boolean::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::surface::{SurfaceKind, dot3, sub3};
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
}
