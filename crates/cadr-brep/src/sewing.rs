//! Deterministic surface sewing, vertex clustering, T-junction splitting, and orientation repair.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::TAU;

use crate::arena::{CoEdgeId, EdgeId, FaceId, LoopId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EdgeSignature, EntityKind, EvolutionHistory, EvolutionKind, FaceEvolution,
    FaceSignature, LocalRole, OriginFeature, PersistentRef, TopoTag, VertexEvolution,
    VertexSignature,
};
use crate::surface::{Curve, Surface, check_finite3, dot3, norm3, normalize3, sub3};
use crate::tolerant::{
    DEFAULT_EXACT_TOL, DEFAULT_SEWING_MAX_TOL, EDGE_SAMPLE_COUNT, ToleranceReport,
    clamp_curve_param, clamp_curve2d_param, sample_edge_param,
};
use crate::topology::{BrepModel, CoEdge, Edge, Shell, Solid};
use crate::trim::{build_synchronized_pcurve, subsegment_curve2d, subsegment_curve3d};

/// Configuration options controlling [`sew_faces`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SewConfig {
    /// Maximum allowable 3D gap distance for vertex clustering, T-junctions, and edge matching.
    pub max_tolerance: f64,
    /// Minimum working tolerance floor used for spatial grid sizing and degeneracy thresholds.
    pub min_tolerance: f64,
    /// Whether face normals (`Face::sense` and loop winding) may be flipped to repair shell coherence.
    pub allow_flip_normals: bool,
    /// Whether clustered free vertices lying interior to free edges split those edges at T-junctions.
    pub split_t_junctions: bool,
    /// Number of curve samples used to verify point and tangent agreement when matching edges.
    pub sample_count: usize,
    /// Optional originating modeling feature recorded into persistent naming provenance.
    pub origin_feature: Option<OriginFeature>,
}

impl Default for SewConfig {
    fn default() -> Self {
        Self {
            max_tolerance: DEFAULT_SEWING_MAX_TOL,
            min_tolerance: DEFAULT_EXACT_TOL,
            allow_flip_normals: true,
            split_t_junctions: true,
            sample_count: EDGE_SAMPLE_COUNT,
            origin_feature: None,
        }
    }
}

/// Summary report and provenance history produced by [`sew_faces`].
#[derive(Debug, Clone, PartialEq)]
pub struct SewReport {
    /// Closed manifold outward-oriented solids constructed by sewing.
    pub solids: Vec<SolidId>,
    /// Open, non-manifold, or unclosed face components placed into open shells.
    pub open_shells: Vec<ShellId>,
    /// Number of redundant vertices absorbed during spatial clustering.
    pub merged_vertices: usize,
    /// Number of redundant edges absorbed during curve matching and merging.
    pub merged_edges: usize,
    /// Number of new edge segments created by T-junction edge splitting.
    pub split_edges: usize,
    /// Net count of faces whose orientation changed relative to the input faces.
    pub flipped_faces: usize,
    /// Remaining boundary edges with radial degree `1`.
    pub free_edges: Vec<EdgeId>,
    /// Remaining non-manifold edges with radial degree `> 2`.
    pub non_manifold_edges: Vec<EdgeId>,
    /// Post-sewing tolerance inspection report across all surviving sewed faces.
    pub tolerance_report: ToleranceReport,
    /// Deterministic topological evolution history mapping input entities to sewn results.
    pub history: EvolutionHistory,
}

struct InitialSnapshot {
    faces: Vec<FaceId>,
    initial_vertices: BTreeSet<VertexId>,
    initial_edges: BTreeSet<EdgeId>,
    initial_edge_counts: BTreeMap<EdgeId, usize>,
    vertex_sigs: BTreeMap<VertexId, Option<VertexSignature>>,
    edge_sigs: BTreeMap<EdgeId, Option<EdgeSignature>>,
    face_sigs: BTreeMap<FaceId, Option<FaceSignature>>,
}

struct VertexClusterResult {
    clusters: BTreeMap<VertexId, Vec<VertexId>>,
    vertex_map: BTreeMap<VertexId, VertexId>,
    merged_vertices: usize,
    free_vertices: BTreeSet<VertexId>,
}

struct TJunctionCandidate {
    t_proj: f64,
    vertex: VertexId,
    dist: f64,
    point_on_curve: [f64; 3],
}

struct TJunctionResult {
    split_lineage: BTreeMap<EdgeId, Vec<EdgeId>>,
    split_edges: usize,
}

struct EdgeMatchPair {
    max_dev: f64,
    edge_a: EdgeId,
    edge_b: EdgeId,
}

struct EdgeMergeResult {
    edge_merge_map: BTreeMap<EdgeId, EdgeId>,
    merge_groups: BTreeMap<EdgeId, Vec<EdgeId>>,
    merged_edges: usize,
}

struct ShellBuildResult {
    solids: Vec<SolidId>,
    open_shells: Vec<ShellId>,
    flipped_faces: usize,
    free_edges: Vec<EdgeId>,
    non_manifold_edges: Vec<EdgeId>,
}

/// Sews disconnected or partially connected `faces` into closed [`Solid`]s and/or open [`Shell`]s.
///
/// Executes a deterministic 5-stage pipeline using `BTreeMap`/`BTreeSet` ordering:
/// 1. Free boundary extraction and initial signature snapshot.
/// 2. Spatial grid vertex clustering (`exact.is_some()` then lowest `VertexId`, no coordinate distortion).
/// 3. Optional T-junction edge splitting via `subsegment_curve3d` and `subsegment_curve2d`.
/// 4. Curve-sampled edge matching and merging with pcurve synchronization and vertex-edge-face tolerance propagation.
/// 5. Coherent BFS face orientation repair, signed-volume outward check, manifold/tolerance validation, and history emission.
pub fn sew_faces(
    model: &mut BrepModel,
    faces: &[FaceId],
    config: &SewConfig,
) -> Result<SewReport, BrepError> {
    validate_sew_config(config)?;
    let snap = extract_initial_snapshot(model, faces)?;

    let v_res = cluster_vertices(model, &snap.faces, config, &snap)?;
    let tj_res = split_t_junction_edges(model, &snap.faces, &v_res.free_vertices, config)?;
    let e_res = match_and_merge_edges(model, &snap.faces, config)?;
    cleanup_orphan_entities(model, &v_res, &e_res)?;
    let s_res = orient_and_build_shells(model, &snap.faces, config)?;
    let tolerance_report = model.inspect_faces_tolerances(&snap.faces)?;
    let history = build_sewing_history(model, &snap, &v_res, &tj_res, &e_res, config)?;

    Ok(SewReport {
        solids: s_res.solids,
        open_shells: s_res.open_shells,
        merged_vertices: v_res.merged_vertices,
        merged_edges: e_res.merged_edges,
        split_edges: tj_res.split_edges,
        flipped_faces: s_res.flipped_faces,
        free_edges: s_res.free_edges,
        non_manifold_edges: s_res.non_manifold_edges,
        tolerance_report,
        history,
    })
}

fn validate_sew_config(config: &SewConfig) -> Result<(), BrepError> {
    if !config.min_tolerance.is_finite() || config.min_tolerance <= 0.0 {
        return Err(BrepError::ToleranceViolation(format!(
            "SewConfig::min_tolerance must be finite and > 0, got {}",
            config.min_tolerance
        )));
    }
    if !config.max_tolerance.is_finite() || config.max_tolerance <= 0.0 {
        return Err(BrepError::ToleranceViolation(format!(
            "SewConfig::max_tolerance must be finite and > 0, got {}",
            config.max_tolerance
        )));
    }
    if config.min_tolerance > config.max_tolerance {
        return Err(BrepError::ToleranceViolation(format!(
            "SewConfig::min_tolerance ({}) exceeds max_tolerance ({})",
            config.min_tolerance, config.max_tolerance
        )));
    }
    if config.sample_count < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "SewConfig::sample_count must be >= 2, got {}",
            config.sample_count
        )));
    }
    Ok(())
}

fn extract_initial_snapshot(
    model: &BrepModel,
    faces: &[FaceId],
) -> Result<InitialSnapshot, BrepError> {
    if faces.is_empty() {
        return Err(BrepError::OpenShell(
            "sew_faces requires at least one face".to_string(),
        ));
    }

    let mut seen_faces = BTreeSet::new();
    let mut unique_faces = Vec::with_capacity(faces.len());
    for &fid in faces {
        if !model.faces.contains(fid) {
            return Err(BrepError::InvalidEntityId(format!("missing face {fid:?}")));
        }
        if seen_faces.insert(fid) {
            unique_faces.push(fid);
        }
    }

    let mut initial_vertices = BTreeSet::new();
    let mut initial_edges = BTreeSet::new();
    let mut initial_edge_counts: BTreeMap<EdgeId, usize> = BTreeMap::new();

    for &fid in &unique_faces {
        for ce_id in face_all_coedges(model, fid)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let edge = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            if !edge.t_range.0.is_finite()
                || !edge.t_range.1.is_finite()
                || edge.t_range.0 >= edge.t_range.1
            {
                return Err(BrepError::DegenerateTopology(format!(
                    "edge {:?} has invalid t_range {:?}",
                    ce.edge, edge.t_range
                )));
            }
            check_finite3(model.vertex_point(edge.start)?, "edge start vertex")?;
            check_finite3(model.vertex_point(edge.end)?, "edge end vertex")?;

            initial_edges.insert(ce.edge);
            initial_vertices.insert(edge.start);
            initial_vertices.insert(edge.end);
            *initial_edge_counts.entry(ce.edge).or_insert(0) += 1;
        }
    }

    let mut face_sigs = BTreeMap::new();
    for &fid in &unique_faces {
        face_sigs.insert(fid, FaceSignature::from_model(model, fid).ok());
    }
    let mut edge_sigs = BTreeMap::new();
    for &eid in &initial_edges {
        edge_sigs.insert(eid, EdgeSignature::from_model(model, 0, eid).ok());
    }
    let mut vertex_sigs = BTreeMap::new();
    for &vid in &initial_vertices {
        vertex_sigs.insert(vid, VertexSignature::from_model(model, 0, vid).ok());
    }

    Ok(InitialSnapshot {
        faces: unique_faces,
        initial_vertices,
        initial_edges,
        initial_edge_counts,
        vertex_sigs,
        edge_sigs,
        face_sigs,
    })
}

fn face_all_coedges(model: &BrepModel, fid: FaceId) -> Result<Vec<CoEdgeId>, BrepError> {
    let face = model
        .faces
        .get(fid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
    let mut out = model.loop_coedges(face.outer_loop)?;
    for &lid in &face.inner_loops {
        out.extend(model.loop_coedges(lid)?);
    }
    Ok(out)
}

fn collect_live_edges_and_counts(
    model: &BrepModel,
    faces: &[FaceId],
) -> Result<BTreeMap<EdgeId, Vec<(FaceId, CoEdgeId)>>, BrepError> {
    let mut map: BTreeMap<EdgeId, Vec<(FaceId, CoEdgeId)>> = BTreeMap::new();
    for &fid in faces {
        for ce_id in face_all_coedges(model, fid)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            map.entry(ce.edge).or_default().push((fid, ce_id));
        }
    }
    Ok(map)
}

#[inline]
fn grid_cell_index(coord: f64, cell_size: f64) -> i64 {
    (coord / cell_size).floor().clamp(-4.0e18, 4.0e18) as i64
}

fn grid_cell_coords(point: [f64; 3], cell_size: f64) -> [i64; 3] {
    [
        grid_cell_index(point[0], cell_size),
        grid_cell_index(point[1], cell_size),
        grid_cell_index(point[2], cell_size),
    ]
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while let Some(&px) = parent.get(x) {
        if px == x {
            break;
        }
        let grand = parent.get(px).copied().unwrap_or(px);
        if let Some(slot) = parent.get_mut(x) {
            *slot = grand;
        }
        x = grand;
    }
    x
}

fn cluster_vertices(
    model: &mut BrepModel,
    faces: &[FaceId],
    config: &SewConfig,
    snap: &InitialSnapshot,
) -> Result<VertexClusterResult, BrepError> {
    let tol = config.max_tolerance.max(config.min_tolerance);

    let mut initial_free_vertices = BTreeSet::new();
    for (&eid, &count) in &snap.initial_edge_counts {
        if count == 1
            && let Some(edge) = model.edges.get(eid)
        {
            initial_free_vertices.insert(edge.start);
            initial_free_vertices.insert(edge.end);
        }
    }

    // Prevent collapsing distinct endpoints of lines or tiny curved edges below `tol`.
    let mut blocked_neighbors: BTreeMap<VertexId, BTreeSet<VertexId>> = BTreeMap::new();
    for &eid in &snap.initial_edges {
        let edge = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        if edge.start == edge.end {
            continue;
        }
        let block = if matches!(edge.curve, Curve::Line { .. }) {
            true
        } else {
            let t_mid = clamp_curve_param(&edge.curve, 0.5 * (edge.t_range.0 + edge.t_range.1));
            let p_mid = edge.curve.try_eval(t_mid)?;
            let p_start = model.vertex_point(edge.start)?;
            norm3(sub3(p_mid, p_start)) <= tol
        };
        if block {
            blocked_neighbors
                .entry(edge.start)
                .or_default()
                .insert(edge.end);
            blocked_neighbors
                .entry(edge.end)
                .or_default()
                .insert(edge.start);
        }
    }

    let free_vec: Vec<VertexId> = initial_free_vertices.iter().copied().collect();
    let mut points = Vec::with_capacity(free_vec.len());
    let mut is_exact_vec = Vec::with_capacity(free_vec.len());
    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();

    for (idx, &vid) in free_vec.iter().enumerate() {
        let v = model
            .vertices
            .get(vid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vid:?}")))?;
        points.push(v.point);
        is_exact_vec.push(v.exact.is_some());
        grid.entry(grid_cell_coords(v.point, tol))
            .or_default()
            .push(idx);
    }

    let mut cand_pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (idx, &p) in points.iter().enumerate() {
        let [cx, cy, cz] = grid_cell_coords(p, tol);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&[cx + dx, cy + dy, cz + dz]) {
                        for &other_idx in bucket {
                            if idx >= other_idx {
                                continue;
                            }
                            let dist = norm3(sub3(p, points[other_idx]));
                            if dist.is_finite() && dist <= tol {
                                cand_pairs.push((dist, idx, other_idx));
                            }
                        }
                    }
                }
            }
        }
    }
    cand_pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    cand_pairs.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);

    let mut parent: Vec<usize> = (0..free_vec.len()).collect();
    let mut members: Vec<Vec<usize>> = (0..free_vec.len()).map(|i| vec![i]).collect();

    let pick_canon = |idxs: &[usize]| -> Result<usize, BrepError> {
        let (&first, rest) = idxs
            .split_first()
            .ok_or_else(|| BrepError::DegenerateTopology("empty vertex cluster".to_string()))?;
        let mut best = first;
        for &cand in rest {
            let best_key = (!is_exact_vec[best], free_vec[best]);
            let cand_key = (!is_exact_vec[cand], free_vec[cand]);
            if cand_key < best_key {
                best = cand;
            }
        }
        Ok(best)
    };

    for (_, ia, ib) in cand_pairs {
        let ra = find_root(&mut parent, ia);
        let rb = find_root(&mut parent, ib);
        if ra == rb {
            continue;
        }

        let mut is_blocked = false;
        for &ma in &members[ra] {
            if let Some(blk) = blocked_neighbors.get(&free_vec[ma]) {
                for &mb in &members[rb] {
                    if blk.contains(&free_vec[mb]) {
                        is_blocked = true;
                        break;
                    }
                }
            }
            if is_blocked {
                break;
            }
        }
        if is_blocked {
            continue;
        }

        let mut combined = Vec::with_capacity(members[ra].len() + members[rb].len());
        combined.extend_from_slice(&members[ra]);
        combined.extend_from_slice(&members[rb]);
        let canon_idx = pick_canon(&combined)?;
        let canon_pt = points[canon_idx];
        let within_radius = combined
            .iter()
            .all(|&m| norm3(sub3(points[m], canon_pt)) <= tol);
        if !within_radius {
            continue;
        }

        let (keep, absorb) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[absorb] = keep;
        let absorbed_members = std::mem::take(&mut members[absorb]);
        members[keep].extend(absorbed_members);
    }

    let mut vertex_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for &vid in &snap.initial_vertices {
        vertex_map.insert(vid, vid);
    }
    let mut clusters: BTreeMap<VertexId, Vec<VertexId>> = BTreeMap::new();
    let mut merged_vertices = 0usize;

    for (idx, group_members) in members.iter().enumerate() {
        if find_root(&mut parent, idx) != idx {
            continue;
        }
        let canon_idx = pick_canon(group_members)?;
        let canon_vid = free_vec[canon_idx];
        let mut group: Vec<VertexId> = group_members.iter().map(|&m| free_vec[m]).collect();
        group.sort();
        for &m_vid in &group {
            vertex_map.insert(m_vid, canon_vid);
        }
        if group.len() > 1 {
            merged_vertices += group.len() - 1;
        }
        clusters.insert(canon_vid, group);
    }

    // Remap edge endpoints across all edges of input faces.
    let mut edge_to_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    for &fid in faces {
        for ce_id in face_all_coedges(model, fid)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            edge_to_faces.entry(ce.edge).or_default().insert(fid);
        }
    }

    let mut vertex_to_edges: BTreeMap<VertexId, BTreeSet<EdgeId>> = BTreeMap::new();
    for &eid in edge_to_faces.keys() {
        let (new_s, new_e) = {
            let e = model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            (
                vertex_map.get(&e.start).copied().unwrap_or(e.start),
                vertex_map.get(&e.end).copied().unwrap_or(e.end),
            )
        };
        if let Some(e) = model.edges.get_mut(eid) {
            e.start = new_s;
            e.end = new_e;
        }
        vertex_to_edges.entry(new_s).or_default().insert(eid);
        vertex_to_edges.entry(new_e).or_default().insert(eid);
    }

    // Update vertex tolerances for every clustered vertex without altering exact coordinates.
    let tol_margin = tol + 1e-9;
    for (&canon_vid, group) in &clusters {
        let canon_pt = model.vertex_point(canon_vid)?;
        let mut req_tol = DEFAULT_EXACT_TOL;
        for &v in group {
            req_tol = req_tol.max(model.vertex_tolerance(v));
            let d = norm3(sub3(model.vertex_point(v)?, canon_pt));
            req_tol = req_tol.max(d);
        }

        if group.len() > 1
            && req_tol > DEFAULT_EXACT_TOL
            && let Some(inc_edges) = vertex_to_edges.get(&canon_vid)
        {
            for &eid in inc_edges {
                let edge = model
                    .edges
                    .get(eid)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
                if edge.start == canon_vid {
                    let p0 = edge
                        .curve
                        .try_eval(clamp_curve_param(&edge.curve, edge.t_range.0))?;
                    let gap = norm3(sub3(p0, canon_pt));
                    if gap <= tol_margin {
                        req_tol = req_tol.max(gap);
                    }
                }
                if edge.end == canon_vid {
                    let p1 = edge
                        .curve
                        .try_eval(clamp_curve_param(&edge.curve, edge.t_range.1))?;
                    let gap = norm3(sub3(p1, canon_pt));
                    if gap <= tol_margin {
                        req_tol = req_tol.max(gap);
                    }
                }
                if let Some(adj_faces) = edge_to_faces.get(&eid) {
                    for &fid in adj_faces {
                        let face = model.faces.get(fid).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing face {fid:?}"))
                        })?;
                        let (u, v) = face.surface.uv_project(canon_pt)?;
                        let q = face.surface.try_eval(u, v)?;
                        let gap = norm3(sub3(canon_pt, q));
                        if gap <= tol_margin {
                            req_tol = req_tol.max(gap);
                        }
                    }
                }
            }
        }
        model.set_vertex_tolerance(canon_vid, req_tol)?;
    }

    let mut free_vertices = BTreeSet::new();
    for (&eid, ces) in &collect_live_edges_and_counts(model, faces)? {
        if ces.len() == 1
            && let Some(e) = model.edges.get(eid)
        {
            free_vertices.insert(e.start);
            free_vertices.insert(e.end);
        }
    }

    Ok(VertexClusterResult {
        clusters,
        vertex_map,
        merged_vertices,
        free_vertices,
    })
}

fn project_onto_bounded_edge(edge: &Edge, point: [f64; 3]) -> Result<(f64, [f64; 3]), BrepError> {
    let (t0, t1) = edge.t_range;
    let (t_raw, _) = edge.curve.project(point)?;
    let t_clamped = match &edge.curve {
        Curve::Circle { .. } | Curve::Ellipse { .. } => wrap_param_into_range(t_raw, t0, t1),
        Curve::Line { .. } => t_raw.clamp(t0, t1),
        Curve::Nurbs(_) => clamp_curve_param(&edge.curve, t_raw.clamp(t0, t1)),
    };
    let q = edge
        .curve
        .try_eval(clamp_curve_param(&edge.curve, t_clamped))?;
    Ok((t_clamped, q))
}

fn wrap_param_into_range(theta: f64, t0: f64, t1: f64) -> f64 {
    let mid = 0.5 * (t0 + t1);
    let turns = ((mid - theta) / TAU).round();
    let mut t = theta + turns * TAU;
    if t < t0 {
        let cand = t + TAU;
        if (cand - t1).abs() < (t0 - t).abs() {
            t = cand;
        }
    } else if t > t1 {
        let cand = t - TAU;
        if (t0 - cand).abs() < (t - t1).abs() {
            t = cand;
        }
    }
    t.clamp(t0, t1)
}

fn split_t_junction_edges(
    model: &mut BrepModel,
    faces: &[FaceId],
    free_vertices: &BTreeSet<VertexId>,
    config: &SewConfig,
) -> Result<TJunctionResult, BrepError> {
    if !config.split_t_junctions {
        return Ok(TJunctionResult {
            split_lineage: BTreeMap::new(),
            split_edges: 0,
        });
    }

    let tol = config.max_tolerance.max(config.min_tolerance);
    let endpoint_min_sep = config.min_tolerance.max(1e-6);
    let edge_counts = collect_live_edges_and_counts(model, faces)?;

    let mut planned_splits: BTreeMap<EdgeId, Vec<TJunctionCandidate>> = BTreeMap::new();
    for (&eid, ces) in &edge_counts {
        if ces.len() != 1 {
            continue;
        }
        let edge = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let (t0, t1) = edge.t_range;
        let param_eps = 1e-9 * (t1 - t0).max(1.0);
        let p_c0 = edge.curve.try_eval(clamp_curve_param(&edge.curve, t0))?;
        let p_c1 = edge.curve.try_eval(clamp_curve_param(&edge.curve, t1))?;

        let mut cands: Vec<TJunctionCandidate> = Vec::new();
        for &vid in free_vertices {
            if vid == edge.start || vid == edge.end {
                continue;
            }
            let pv = model.vertex_point(vid)?;
            let (t_proj, q) = project_onto_bounded_edge(edge, pv)?;
            if t_proj <= t0 + param_eps || t_proj >= t1 - param_eps {
                continue;
            }
            let dist = norm3(sub3(pv, q));
            if !dist.is_finite() || dist > tol {
                continue;
            }
            if norm3(sub3(q, p_c0)) <= endpoint_min_sep || norm3(sub3(q, p_c1)) <= endpoint_min_sep
            {
                continue;
            }
            cands.push(TJunctionCandidate {
                t_proj,
                vertex: vid,
                dist,
                point_on_curve: q,
            });
        }

        if cands.is_empty() {
            continue;
        }
        cands.sort_by(|a, b| {
            a.t_proj
                .total_cmp(&b.t_proj)
                .then_with(|| a.dist.total_cmp(&b.dist))
                .then_with(|| a.vertex.cmp(&b.vertex))
        });

        let param_dedup = 1e-7 * (t1 - t0).max(1.0);
        let mut filtered: Vec<TJunctionCandidate> = Vec::with_capacity(cands.len());
        for cand in cands {
            if let Some(last) = filtered.last_mut() {
                let same_param = (cand.t_proj - last.t_proj).abs() <= param_dedup;
                let same_pt =
                    norm3(sub3(cand.point_on_curve, last.point_on_curve)) <= endpoint_min_sep;
                if same_param || same_pt {
                    if (cand.dist, cand.vertex) < (last.dist, last.vertex) {
                        *last = cand;
                    }
                    continue;
                }
            }
            filtered.push(cand);
        }
        if !filtered.is_empty() {
            planned_splits.insert(eid, filtered);
        }
    }

    let mut split_lineage: BTreeMap<EdgeId, Vec<EdgeId>> = BTreeMap::new();
    let mut split_edges = 0usize;

    for (eid, splits) in planned_splits {
        let orig_edge = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?
            .clone();
        let orig_edge_tol = model.edge_tolerance(eid);
        let ring = model.edge_coedges(eid)?;
        let (t0, t1) = orig_edge.t_range;

        let mut breaks: Vec<(f64, VertexId, f64)> = Vec::with_capacity(splits.len() + 2);
        breaks.push((t0, orig_edge.start, 0.0));
        for sp in &splits {
            breaks.push((sp.t_proj, sp.vertex, sp.dist));
        }
        breaks.push((t1, orig_edge.end, 0.0));

        let seg_count = breaks.len() - 1;
        let mut sub_edges = Vec::with_capacity(seg_count);
        let mut sub_ranges = Vec::with_capacity(seg_count);

        for (i, win) in breaks.windows(2).enumerate() {
            let &[(ta, va, _), (tb, vb, _)] = win else {
                continue;
            };
            let sub_c3 = subsegment_curve3d(&orig_edge.curve, ta, tb)?;
            let sub_range = match &sub_c3 {
                Curve::Nurbs(nc) => nc.domain(),
                _ => (ta, tb),
            };
            sub_ranges.push((ta, tb));

            if i == 0 {
                if let Some(e) = model.edges.get_mut(eid) {
                    e.start = va;
                    e.end = vb;
                    e.curve = sub_c3;
                    e.t_range = sub_range;
                }
                sub_edges.push(eid);
            } else {
                let new_eid = model.edges.insert(Edge {
                    start: va,
                    end: vb,
                    curve: sub_c3,
                    t_range: sub_range,
                    radial_head: None,
                });
                model.set_edge_tolerance(new_eid, orig_edge_tol)?;
                sub_edges.push(new_eid);
            }
        }

        // Update coedges across the edge's radial ring and splice into each owning loop.
        for orig_ce_id in ring {
            let (face_loop, sense, prev_id, next_id, orig_pc) = {
                let ce = model.coedges.get(orig_ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {orig_ce_id:?}"))
                })?;
                (ce.face_loop, ce.sense, ce.prev, ce.next, ce.pcurve.clone())
            };
            let owning_face = model
                .loops
                .get(face_loop)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing loop {face_loop:?}")))?
                .face;

            let mut seg_coedges = Vec::with_capacity(seg_count);
            for (i, (&(ta, tb), &sub_eid)) in sub_ranges.iter().zip(&sub_edges).enumerate() {
                let sub_pc = orig_pc
                    .as_ref()
                    .map(|pc| subsegment_curve2d(pc, ta, tb))
                    .transpose()?;
                if i == 0 {
                    if let Some(ce) = model.coedges.get_mut(orig_ce_id) {
                        ce.pcurve = sub_pc;
                    }
                    seg_coedges.push(orig_ce_id);
                } else {
                    let ce_new = model.coedges.insert(CoEdge {
                        edge: sub_eid,
                        face_loop,
                        sense,
                        pcurve: sub_pc,
                        next: orig_ce_id,
                        prev: orig_ce_id,
                        radial_next: orig_ce_id,
                        radial_prev: orig_ce_id,
                    });
                    if let Some(ce) = model.coedges.get_mut(ce_new) {
                        ce.radial_next = ce_new;
                        ce.radial_prev = ce_new;
                    }
                    model.link_radial(sub_eid, ce_new)?;
                    seg_coedges.push(ce_new);
                }
            }

            // Splice [seg_coedges] between prev_id and next_id respecting loop sense.
            let ordered_chain: Vec<CoEdgeId> = if sense {
                seg_coedges
            } else {
                seg_coedges.into_iter().rev().collect()
            };
            let (Some(&first_ce), Some(&last_ce)) = (ordered_chain.first(), ordered_chain.last())
            else {
                return Err(BrepError::DegenerateTopology(
                    "empty split coedge chain".to_string(),
                ));
            };
            if let Some(prev_ce) = model.coedges.get_mut(prev_id) {
                prev_ce.next = first_ce;
            }
            if let Some(next_ce) = model.coedges.get_mut(next_id) {
                next_ce.prev = last_ce;
            }
            for (idx, &cur) in ordered_chain.iter().enumerate() {
                let p_link = idx
                    .checked_sub(1)
                    .and_then(|i| ordered_chain.get(i).copied())
                    .unwrap_or(prev_id);
                let n_link = ordered_chain.get(idx + 1).copied().unwrap_or(next_id);
                if let Some(ce) = model.coedges.get_mut(cur) {
                    ce.prev = p_link;
                    ce.next = n_link;
                }
            }

            // Raise split vertex tolerances to satisfy hierarchy and vertex-surface envelopes.
            let mut vt_updates = Vec::with_capacity(splits.len());
            {
                let face_surf = &model
                    .faces
                    .get(owning_face)
                    .ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing face {owning_face:?}"))
                    })?
                    .surface;
                for sp in &splits {
                    let mut req_vt = model.vertex_tolerance(sp.vertex).max(orig_edge_tol);
                    if sp.dist > DEFAULT_EXACT_TOL && sp.dist <= tol + 1e-9 {
                        req_vt = req_vt.max(sp.dist);
                    }
                    let vp = model.vertex_point(sp.vertex)?;
                    let (u, v) = face_surf.uv_project(vp)?;
                    let q_surf = face_surf.try_eval(u, v)?;
                    let surf_gap = norm3(sub3(vp, q_surf));
                    if surf_gap > DEFAULT_EXACT_TOL && surf_gap <= tol + 1e-9 {
                        req_vt = req_vt.max(surf_gap);
                    }
                    vt_updates.push((sp.vertex, req_vt));
                }
            }
            for (vid, req_vt) in vt_updates {
                model.set_vertex_tolerance(vid, req_vt)?;
            }
        }

        split_edges += seg_count - 1;
        split_lineage.insert(eid, sub_edges);
    }

    Ok(TJunctionResult {
        split_lineage,
        split_edges,
    })
}

fn match_edges_geometry(
    model: &BrepModel,
    eid_a: EdgeId,
    eid_b: EdgeId,
    tol: f64,
    sample_count: usize,
) -> Result<Option<(bool, f64)>, BrepError> {
    let ea = model
        .edges
        .get(eid_a)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid_a:?}")))?;
    let eb = model
        .edges
        .get(eid_b)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid_b:?}")))?;

    let is_closed_a = ea.start == ea.end;
    let is_closed_b = eb.start == eb.end;
    if is_closed_a != is_closed_b {
        return Ok(None);
    }

    if !is_closed_a {
        if ea.start == eb.start && ea.end == eb.end {
            return Ok(
                check_directed_edge_match(ea, eb, true, tol, sample_count)?.map(|d| (true, d))
            );
        }
        if ea.start == eb.end && ea.end == eb.start {
            return Ok(
                check_directed_edge_match(ea, eb, false, tol, sample_count)?.map(|d| (false, d))
            );
        }
        return Ok(None);
    }

    if ea.start != eb.start {
        return Ok(None);
    }
    let fwd = check_directed_edge_match(ea, eb, true, tol, sample_count)?;
    let rev = check_directed_edge_match(ea, eb, false, tol, sample_count)?;
    match (fwd, rev) {
        (Some(df), Some(dr)) => Ok(Some(if df <= dr { (true, df) } else { (false, dr) })),
        (Some(df), None) => Ok(Some((true, df))),
        (None, Some(dr)) => Ok(Some((false, dr))),
        (None, None) => Ok(None),
    }
}

fn check_directed_edge_match(
    ea: &Edge,
    eb: &Edge,
    same_dir: bool,
    tol: f64,
    sample_count: usize,
) -> Result<Option<f64>, BrepError> {
    let n = sample_count.max(3);
    let is_closed = ea.start == ea.end;
    let d_ab = check_one_way_edge_match(ea, eb, same_dir, is_closed, tol, n)?;
    let Some(max_ab) = d_ab else {
        return Ok(None);
    };
    let d_ba = check_one_way_edge_match(eb, ea, same_dir, is_closed, tol, n)?;
    let Some(max_ba) = d_ba else {
        return Ok(None);
    };
    Ok(Some(max_ab.max(max_ba)))
}

fn check_one_way_edge_match(
    src: &Edge,
    dst: &Edge,
    same_dir: bool,
    is_closed: bool,
    tol: f64,
    n: usize,
) -> Result<Option<f64>, BrepError> {
    let (sa, sb) = src.t_range;
    let (da, db) = dst.t_range;
    let expected_sign = if same_dir { 1.0 } else { -1.0 };
    let mono_eps = 1e-9 * (db - da).abs().max(1.0);

    let mut max_dist = 0.0_f64;
    let mut projected_ts = Vec::with_capacity(n);

    for k in 0..n {
        let ts = clamp_curve_param(&src.curve, sample_edge_param(sa, sb, k, n));
        let ps = src.curve.try_eval(ts)?;
        let tan_s = normalize3(src.curve.try_derivative(ts)?, "source edge tangent")?;

        let (td, qd) = project_onto_bounded_edge(dst, ps)?;
        let dist = norm3(sub3(ps, qd));
        if !dist.is_finite() || dist > tol {
            return Ok(None);
        }
        let tan_d = normalize3(dst.curve.try_derivative(td)?, "target edge tangent")?;
        if dot3(tan_s, tan_d) * expected_sign < 0.5 {
            return Ok(None);
        }
        max_dist = max_dist.max(dist);
        projected_ts.push(td);
    }

    let check_start = usize::from(is_closed);
    let check_end = if is_closed { n.saturating_sub(1) } else { n };
    if let Some(slice) = projected_ts.get(check_start..check_end) {
        for win in slice.windows(2) {
            if let [t_prev, t_next] = *win {
                let ok = if same_dir {
                    t_prev <= t_next + mono_eps
                } else {
                    t_prev >= t_next - mono_eps
                };
                if !ok {
                    return Ok(None);
                }
            }
        }
    }

    Ok(Some(max_dist))
}

fn pick_canonical_edge(
    model: &BrepModel,
    bucket_edges: &[EdgeId],
    idxs: &[usize],
) -> Result<EdgeId, BrepError> {
    let (&first_idx, rest) = idxs
        .split_first()
        .ok_or_else(|| BrepError::DegenerateTopology("empty edge cluster".to_string()))?;
    let mut best = *bucket_edges.get(first_idx).ok_or_else(|| {
        BrepError::DegenerateTopology(format!("edge cluster index {first_idx} out of bounds"))
    })?;
    let best_edge = model
        .edges
        .get(best)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {best:?}")))?;
    let mut best_key = (matches!(best_edge.curve, Curve::Nurbs(_)), best);
    for &idx in rest {
        let eid = *bucket_edges.get(idx).ok_or_else(|| {
            BrepError::DegenerateTopology(format!("edge cluster index {idx} out of bounds"))
        })?;
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let key = (matches!(e.curve, Curve::Nurbs(_)), eid);
        if key < best_key {
            best = eid;
            best_key = key;
        }
    }
    Ok(best)
}

fn match_and_merge_edges(
    model: &mut BrepModel,
    faces: &[FaceId],
    config: &SewConfig,
) -> Result<EdgeMergeResult, BrepError> {
    let tol = config.max_tolerance.max(config.min_tolerance);
    let tol_margin = tol + 1e-9;

    let live_edge_map = collect_live_edges_and_counts(model, faces)?;
    let mut buckets: BTreeMap<(VertexId, VertexId), Vec<EdgeId>> = BTreeMap::new();
    for &eid in live_edge_map.keys() {
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let key = if e.start <= e.end {
            (e.start, e.end)
        } else {
            (e.end, e.start)
        };
        buckets.entry(key).or_default().push(eid);
    }

    let mut edge_merge_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut merge_groups: BTreeMap<EdgeId, Vec<EdgeId>> = BTreeMap::new();
    let mut merged_edges = 0usize;

    for bucket_edges in buckets.values() {
        if bucket_edges.len() < 2 {
            continue;
        }
        let m = bucket_edges.len();
        let mut pairs: Vec<EdgeMatchPair> = Vec::new();
        for (i, &ea) in bucket_edges.iter().enumerate() {
            if let Some(rest) = bucket_edges.get((i + 1)..) {
                for &eb in rest {
                    if let Some((_, max_dev)) =
                        match_edges_geometry(model, ea, eb, tol, config.sample_count)?
                    {
                        pairs.push(EdgeMatchPair {
                            max_dev,
                            edge_a: ea,
                            edge_b: eb,
                        });
                    }
                }
            }
        }
        pairs.sort_by(|a, b| {
            a.max_dev
                .total_cmp(&b.max_dev)
                .then_with(|| a.edge_a.cmp(&b.edge_a))
                .then_with(|| a.edge_b.cmp(&b.edge_b))
        });

        let idx_of: BTreeMap<EdgeId, usize> = bucket_edges
            .iter()
            .enumerate()
            .map(|(i, &eid)| (eid, i))
            .collect();
        let mut parent: Vec<usize> = (0..m).collect();
        let mut members: Vec<Vec<usize>> = (0..m).map(|i| vec![i]).collect();

        for pair in &pairs {
            let (Some(&ia), Some(&ib)) = (idx_of.get(&pair.edge_a), idx_of.get(&pair.edge_b))
            else {
                continue;
            };
            let ra = find_root(&mut parent, ia);
            let rb = find_root(&mut parent, ib);
            if ra == rb {
                continue;
            }
            let mut combined = Vec::with_capacity(members[ra].len() + members[rb].len());
            combined.extend_from_slice(&members[ra]);
            combined.extend_from_slice(&members[rb]);
            let canon_eid = pick_canonical_edge(model, bucket_edges, &combined)?;

            let mut all_match = true;
            for &mi in &combined {
                let eid = bucket_edges[mi];
                if eid != canon_eid
                    && match_edges_geometry(model, canon_eid, eid, tol, config.sample_count)?
                        .is_none()
                {
                    all_match = false;
                    break;
                }
            }
            if !all_match {
                continue;
            }

            let (keep, absorb) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[absorb] = keep;
            let absorbed = std::mem::take(&mut members[absorb]);
            members[keep].extend(absorbed);
        }

        for (root_idx, group_members) in members.iter().enumerate() {
            if find_root(&mut parent, root_idx) != root_idx || group_members.len() < 2 {
                continue;
            }
            let canon_eid = pick_canonical_edge(model, bucket_edges, group_members)?;
            let (canon_curve, canon_range, canon_start, canon_end) = {
                let ce = model.edges.get(canon_eid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {canon_eid:?}"))
                })?;
                (ce.curve.clone(), ce.t_range, ce.start, ce.end)
            };

            let mut group_eids: Vec<EdgeId> =
                group_members.iter().map(|&idx| bucket_edges[idx]).collect();
            group_eids.sort();

            let mut req_e_tol = DEFAULT_EXACT_TOL;
            for &eid in &group_eids {
                req_e_tol = req_e_tol.max(model.edge_tolerance(eid));
            }

            for &abs_eid in &group_eids {
                if abs_eid == canon_eid {
                    edge_merge_map.insert(canon_eid, canon_eid);
                    continue;
                }
                let Some((same_dir, match_dev)) =
                    match_edges_geometry(model, canon_eid, abs_eid, tol, config.sample_count)?
                else {
                    return Err(BrepError::DegenerateTopology(format!(
                        "internal edge group inconsistency between {canon_eid:?} and {abs_eid:?}"
                    )));
                };
                if match_dev > DEFAULT_EXACT_TOL {
                    req_e_tol = req_e_tol.max(match_dev);
                }

                let abs_range = model
                    .edges
                    .get(abs_eid)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {abs_eid:?}")))?
                    .t_range;

                let abs_coedges = model.edge_coedges(abs_eid)?;
                for ce_id in abs_coedges {
                    let (face_loop, old_sense, prev_ce_id, old_pc) = {
                        let ce = model.coedges.get(ce_id).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                        })?;
                        (ce.face_loop, ce.sense, ce.prev, ce.pcurve.clone())
                    };
                    let face_id = model
                        .loops
                        .get(face_loop)
                        .ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing loop {face_loop:?}"))
                        })?
                        .face;
                    let new_sense = if same_dir { old_sense } else { !old_sense };
                    let new_pc = {
                        let face_surf = &model
                            .faces
                            .get(face_id)
                            .ok_or_else(|| {
                                BrepError::InvalidEntityId(format!("missing face {face_id:?}"))
                            })?
                            .surface;
                        let needs_pc =
                            old_pc.is_some() || !matches!(face_surf, Surface::Plane { .. });
                        if needs_pc {
                            let start_uv_hint = match &old_pc {
                                Some(pc_old) => {
                                    let t_hint = if same_dir { abs_range.0 } else { abs_range.1 };
                                    pc_old.eval(clamp_curve2d_param(pc_old, t_hint)).ok()
                                }
                                None => prev_coedge_end_uv(model, prev_ce_id),
                            };
                            Some(build_synchronized_pcurve(
                                face_surf,
                                &canon_curve,
                                canon_range,
                                start_uv_hint,
                            )?)
                        } else {
                            None
                        }
                    };

                    if let Some(ce) = model.coedges.get_mut(ce_id) {
                        ce.sense = new_sense;
                        ce.pcurve = new_pc;
                    }
                    model.link_radial(canon_eid, ce_id)?;
                }

                edge_merge_map.insert(abs_eid, canon_eid);
                merged_edges += 1;
            }

            // Measure actual surface/pcurve deviations on canon_eid to keep tolerances consistent.
            let canon_coedges = model.edge_coedges(canon_eid)?;
            for ce_id in canon_coedges {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let face_id = model
                    .loops
                    .get(ce.face_loop)
                    .ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
                    })?
                    .face;
                let f_tol = model.face_tolerance(face_id);
                if f_tol <= tol_margin {
                    req_e_tol = req_e_tol.max(f_tol);
                }
                let face = model.faces.get(face_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {face_id:?}"))
                })?;

                for k in 0..EDGE_SAMPLE_COUNT {
                    let t_raw =
                        sample_edge_param(canon_range.0, canon_range.1, k, EDGE_SAMPLE_COUNT);
                    let p_edge = canon_curve.try_eval(clamp_curve_param(&canon_curve, t_raw))?;
                    let (u, v) = face.surface.uv_project(p_edge)?;
                    let p_surf = face.surface.try_eval(u, v)?;
                    let es_gap = norm3(sub3(p_edge, p_surf));
                    if es_gap > DEFAULT_EXACT_TOL && es_gap <= tol_margin {
                        req_e_tol = req_e_tol.max(es_gap);
                    }
                    if let Some(pc) = &ce.pcurve {
                        let uv = pc.eval(clamp_curve2d_param(pc, t_raw))?;
                        let p_pc = face.surface.try_eval(uv[0], uv[1])?;
                        let pc_dev = norm3(sub3(p_edge, p_pc));
                        if pc_dev > DEFAULT_EXACT_TOL && pc_dev <= tol_margin {
                            req_e_tol = req_e_tol.max(pc_dev);
                        }
                    }
                }
            }

            model.set_edge_tolerance(canon_eid, req_e_tol)?;

            // Enforce vertex-edge-face hierarchy: incident vertices >= canon_eid tolerance.
            let mut end_verts = vec![canon_start];
            if canon_end != canon_start {
                end_verts.push(canon_end);
            }
            for vid in end_verts {
                let mut req_v_tol = model.vertex_tolerance(vid).max(req_e_tol);
                let vp = model.vertex_point(vid)?;
                if vid == canon_start {
                    let p0 =
                        canon_curve.try_eval(clamp_curve_param(&canon_curve, canon_range.0))?;
                    let gap0 = norm3(sub3(p0, vp));
                    if gap0 > DEFAULT_EXACT_TOL && gap0 <= tol_margin {
                        req_v_tol = req_v_tol.max(gap0);
                    }
                }
                if vid == canon_end {
                    let p1 =
                        canon_curve.try_eval(clamp_curve_param(&canon_curve, canon_range.1))?;
                    let gap1 = norm3(sub3(p1, vp));
                    if gap1 > DEFAULT_EXACT_TOL && gap1 <= tol_margin {
                        req_v_tol = req_v_tol.max(gap1);
                    }
                }
                model.set_vertex_tolerance(vid, req_v_tol)?;
            }

            merge_groups.insert(canon_eid, group_eids);
        }
    }

    Ok(EdgeMergeResult {
        edge_merge_map,
        merge_groups,
        merged_edges,
    })
}

fn prev_coedge_end_uv(model: &BrepModel, prev_ce_id: CoEdgeId) -> Option<[f64; 2]> {
    let prev_ce = model.coedges.get(prev_ce_id)?;
    let pc = prev_ce.pcurve.as_ref()?;
    let prev_e = model.edges.get(prev_ce.edge)?;
    let t_end = if prev_ce.sense {
        prev_e.t_range.1
    } else {
        prev_e.t_range.0
    };
    pc.eval(clamp_curve2d_param(pc, t_end)).ok()
}

fn cleanup_orphan_entities(
    model: &mut BrepModel,
    v_res: &VertexClusterResult,
    e_res: &EdgeMergeResult,
) -> Result<(), BrepError> {
    for &eid in e_res.edge_merge_map.keys() {
        let is_canon = e_res.edge_merge_map.get(&eid).copied() == Some(eid);
        if is_canon {
            continue;
        }
        if let Some(e) = model.edges.get(eid)
            && e.radial_head.is_none()
        {
            model.edges.remove(eid);
            model.edge_tolerances.remove(&eid);
        }
    }

    let mut live_vertices = BTreeSet::new();
    for (_, e) in model.edges.iter() {
        live_vertices.insert(e.start);
        live_vertices.insert(e.end);
    }
    for &vid in v_res.vertex_map.keys() {
        let is_canon = v_res.vertex_map.get(&vid).copied() == Some(vid);
        if !is_canon && !live_vertices.contains(&vid) {
            model.vertices.remove(vid);
            model.vertex_tolerances.remove(&vid);
        }
    }
    Ok(())
}

fn flip_face_normal_only(model: &mut BrepModel, fid: FaceId) -> Result<(), BrepError> {
    let face = model
        .faces
        .get_mut(fid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
    face.sense = !face.sense;
    Ok(())
}

fn flip_face_full(model: &mut BrepModel, fid: FaceId) -> Result<(), BrepError> {
    let (outer_loop, inner_loops) = {
        let face = model
            .faces
            .get_mut(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        face.sense = !face.sense;
        (face.outer_loop, face.inner_loops.clone())
    };
    reverse_loop_ring(model, outer_loop)?;
    for lid in inner_loops {
        reverse_loop_ring(model, lid)?;
    }
    Ok(())
}

fn reverse_loop_ring(model: &mut BrepModel, lid: LoopId) -> Result<(), BrepError> {
    let ces = model.loop_coedges(lid)?;
    for ce_id in ces {
        let ce = model
            .coedges
            .get_mut(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        ce.sense = !ce.sense;
        std::mem::swap(&mut ce.next, &mut ce.prev);
    }
    Ok(())
}

fn prealign_planar_face_sense(model: &mut BrepModel, fid: FaceId) -> Result<bool, BrepError> {
    let (is_plane, outer_loop, face_n) = {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        (
            matches!(face.surface, Surface::Plane { .. }),
            face.outer_loop,
            face.face_normal_at(0.0, 0.0),
        )
    };
    if !is_plane {
        return Ok(false);
    }
    let outer_ces = model.loop_coedges(outer_loop)?;
    let area = {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        model.planar_loop_signed_area(face, &outer_ces, face_n)?
    };
    if area < 0.0 {
        flip_face_normal_only(model, fid)?;
        return Ok(true);
    }
    Ok(false)
}

fn compute_component_volume(model: &BrepModel, comp_faces: &[FaceId]) -> Result<f64, BrepError> {
    let mut total_volume = 0.0_f64;
    for &fid in comp_faces {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        let outer_ces = model.loop_coedges(face.outer_loop)?;
        let mut inner_ces = Vec::with_capacity(face.inner_loops.len());
        for &lid in &face.inner_loops {
            inner_ces.push(model.loop_coedges(lid)?);
        }
        let (_, vol_contrib) = model.face_area_and_volume(face, &outer_ces, &inner_ces)?;
        total_volume += vol_contrib;
    }
    Ok(total_volume)
}

struct ManifoldEdgeLink {
    other_face: FaceId,
    self_ce: CoEdgeId,
    other_ce: CoEdgeId,
}

fn insert_shell_and_bind_faces(
    model: &mut BrepModel,
    solid: SolidId,
    faces: Vec<FaceId>,
) -> ShellId {
    let shell_id = model.shells.insert(Shell { solid, faces });
    if let Some(sh) = model.shells.get(shell_id) {
        for &fid in &sh.faces {
            if let Some(f) = model.faces.get_mut(fid) {
                f.shell = shell_id;
            }
        }
    }
    shell_id
}

fn orient_and_build_shells(
    model: &mut BrepModel,
    faces: &[FaceId],
    config: &SewConfig,
) -> Result<ShellBuildResult, BrepError> {
    let edge_counts = collect_live_edges_and_counts(model, faces)?;
    let mut face_neighbors: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    for &fid in faces {
        face_neighbors.insert(fid, BTreeSet::new());
    }
    for ces in edge_counts.values() {
        if ces.len() >= 2 {
            for (i, &(fa, _)) in ces.iter().enumerate() {
                if let Some(rest) = ces.get((i + 1)..) {
                    for &(fb, _) in rest {
                        if fa != fb {
                            face_neighbors.entry(fa).or_default().insert(fb);
                            face_neighbors.entry(fb).or_default().insert(fa);
                        }
                    }
                }
            }
        }
    }

    let mut assigned = BTreeSet::new();
    let mut components: Vec<Vec<FaceId>> = Vec::new();
    for &start_fid in faces {
        if !assigned.insert(start_fid) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(start_fid);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            if let Some(nbs) = face_neighbors.get(&cur) {
                for &nb in nbs {
                    if assigned.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }
        }
        components.push(comp);
    }

    let mut solids = Vec::new();
    let mut open_shells = Vec::new();
    let mut flipped_faces = 0usize;

    for comp_faces in components {
        let comp_set: BTreeSet<FaceId> = comp_faces.iter().copied().collect();
        let mut net_flipped: BTreeMap<FaceId, bool> =
            comp_faces.iter().map(|&fid| (fid, false)).collect();

        if config.allow_flip_normals {
            for &fid in &comp_faces {
                if prealign_planar_face_sense(model, fid)?
                    && let Some(flag) = net_flipped.get_mut(&fid)
                {
                    *flag = !*flag;
                }
            }
        }

        // Build degree-2 manifold adjacency within component for coherent BFS orientation.
        let mut manifold_adj: BTreeMap<FaceId, Vec<ManifoldEdgeLink>> = BTreeMap::new();
        let mut comp_edges = BTreeSet::new();
        for &fid in &comp_faces {
            for ce_id in face_all_coedges(model, fid)? {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                comp_edges.insert(ce.edge);
            }
        }

        for &eid in &comp_edges {
            let Some(ces) = edge_counts.get(&eid) else {
                continue;
            };
            if let &[(fa, ca), (fb, cb)] = ces.as_slice()
                && fa != fb
            {
                manifold_adj.entry(fa).or_default().push(ManifoldEdgeLink {
                    other_face: fb,
                    self_ce: ca,
                    other_ce: cb,
                });
                manifold_adj.entry(fb).or_default().push(ManifoldEdgeLink {
                    other_face: fa,
                    self_ce: cb,
                    other_ce: ca,
                });
            }
        }

        let mut bfs_flip: BTreeMap<FaceId, bool> = BTreeMap::new();
        let mut orientable = true;
        for &seed_fid in &comp_faces {
            if bfs_flip.contains_key(&seed_fid) {
                continue;
            }
            bfs_flip.insert(seed_fid, false);
            let mut queue = VecDeque::new();
            queue.push_back(seed_fid);
            while let Some(fa) = queue.pop_front() {
                let flip_a = bfs_flip.get(&fa).copied().unwrap_or(false);
                let Some(links) = manifold_adj.get(&fa) else {
                    continue;
                };
                for link in links {
                    let s_a = model
                        .coedges
                        .get(link.self_ce)
                        .ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing coedge {:?}", link.self_ce))
                        })?
                        .sense;
                    let s_b = model
                        .coedges
                        .get(link.other_ce)
                        .ok_or_else(|| {
                            BrepError::InvalidEntityId(format!(
                                "missing coedge {:?}",
                                link.other_ce
                            ))
                        })?
                        .sense;
                    let expected_flip_b = (s_a ^ flip_a) == s_b;
                    match bfs_flip.get(&link.other_face).copied() {
                        None => {
                            bfs_flip.insert(link.other_face, expected_flip_b);
                            queue.push_back(link.other_face);
                        }
                        Some(prev_flip_b) => {
                            if prev_flip_b != expected_flip_b {
                                orientable = false;
                            }
                        }
                    }
                }
            }
        }

        if orientable && config.allow_flip_normals {
            for (&fid, &do_flip) in &bfs_flip {
                if do_flip {
                    flip_face_full(model, fid)?;
                    if let Some(flag) = net_flipped.get_mut(&fid) {
                        *flag = !*flag;
                    }
                }
            }
        }

        // Check whether component is a closed manifold candidate.
        let mut is_closed_manifold = orientable;
        if is_closed_manifold {
            for &eid in &comp_edges {
                let ring = model.edge_coedges(eid)?;
                let &[ce0, ce1] = ring.as_slice() else {
                    is_closed_manifold = false;
                    break;
                };
                let c0 = model
                    .coedges
                    .get(ce0)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce0:?}")))?;
                let c1 = model
                    .coedges
                    .get(ce1)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce1:?}")))?;
                let lp0 = model.loops.get(c0.face_loop).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing loop {:?}", c0.face_loop))
                })?;
                let lp1 = model.loops.get(c1.face_loop).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing loop {:?}", c1.face_loop))
                })?;
                if !comp_set.contains(&lp0.face)
                    || !comp_set.contains(&lp1.face)
                    || c0.sense == c1.sense
                {
                    is_closed_manifold = false;
                    break;
                }
            }
        }

        let mut open_comp_faces = Some(comp_faces);
        if is_closed_manifold
            && let Some(ref cf) = open_comp_faces
            && let Ok(mut vol) = compute_component_volume(model, cf)
        {
            if vol < 0.0 && config.allow_flip_normals {
                for &fid in cf {
                    flip_face_full(model, fid)?;
                    if let Some(flag) = net_flipped.get_mut(&fid) {
                        *flag = !*flag;
                    }
                }
                vol = compute_component_volume(model, cf)?;
            }
            if vol.is_finite()
                && vol > 0.0
                && let Some(cf_owned) = open_comp_faces.take()
            {
                let solid_id = model.solids.insert(Solid {
                    outer_shell: ShellId::new(u32::MAX, u32::MAX),
                    inner_shells: Vec::new(),
                });
                let shell_id = insert_shell_and_bind_faces(model, solid_id, cf_owned);
                if let Some(s) = model.solids.get_mut(solid_id) {
                    s.outer_shell = shell_id;
                }
                let _ = model.check_manifold_and_euler(solid_id)?;
                let _ = model.validate_tolerances(solid_id)?;
                solids.push(solid_id);
            }
        }

        if let Some(cf_owned) = open_comp_faces {
            let shell_id =
                insert_shell_and_bind_faces(model, SolidId::new(u32::MAX, u32::MAX), cf_owned);
            open_shells.push(shell_id);
        }

        flipped_faces += net_flipped.values().filter(|&&f| f).count();
    }

    let final_edges = collect_live_edges_and_counts(model, faces)?;
    let mut free_edges = Vec::new();
    let mut non_manifold_edges = Vec::new();
    for &eid in final_edges.keys() {
        let deg = model.edge_coedges(eid)?.len();
        match deg.cmp(&2) {
            Ordering::Less => free_edges.push(eid),
            Ordering::Greater => non_manifold_edges.push(eid),
            Ordering::Equal => {}
        }
    }

    Ok(ShellBuildResult {
        solids,
        open_shells,
        flipped_faces,
        free_edges,
        non_manifold_edges,
    })
}

fn build_sewing_history(
    model: &BrepModel,
    snap: &InitialSnapshot,
    v_res: &VertexClusterResult,
    tj_res: &TJunctionResult,
    e_res: &EdgeMergeResult,
    config: &SewConfig,
) -> Result<EvolutionHistory, BrepError> {
    let mut history = EvolutionHistory::new();

    for (&src_v, &canon_v) in &v_res.vertex_map {
        history.push_vertex(VertexEvolution {
            source: TopoTag::from_vertex(0, src_v),
            kind: EvolutionKind::Modified,
            results: vec![canon_v],
            signature: snap.vertex_sigs.get(&src_v).cloned().flatten(),
        });
    }
    for (&canon_v, group) in &v_res.clusters {
        if group.len() > 1 {
            let tags: Vec<TopoTag> = group.iter().map(|&v| TopoTag::from_vertex(0, v)).collect();
            history.record_vertex_merge(canon_v, tags);
        }
        if model.vertices.contains(canon_v)
            && let Ok(sig) = VertexSignature::from_model(model, 0, canon_v)
        {
            history.record_vertex_signature(canon_v, sig);
        }
    }

    let mut piece_to_orig: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    for &orig_e in &snap.initial_edges {
        if let Some(pieces) = tj_res.split_lineage.get(&orig_e) {
            for &p in pieces {
                piece_to_orig.insert(p, orig_e);
            }
        } else {
            piece_to_orig.insert(orig_e, orig_e);
        }
    }

    for &orig_e in &snap.initial_edges {
        let mut results = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(pieces) = tj_res.split_lineage.get(&orig_e) {
            for &p in pieces {
                let final_e = e_res.edge_merge_map.get(&p).copied().unwrap_or(p);
                if seen.insert(final_e) {
                    results.push(final_e);
                }
            }
        } else {
            let final_e = e_res.edge_merge_map.get(&orig_e).copied().unwrap_or(orig_e);
            results.push(final_e);
        }
        history.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, orig_e),
            kind: EvolutionKind::Modified,
            results,
            signature: snap.edge_sigs.get(&orig_e).cloned().flatten(),
        });
    }

    for (&canon_e, group) in &e_res.merge_groups {
        if group.len() > 1 {
            let mut src_tags = BTreeSet::new();
            for &piece_e in group {
                let orig = piece_to_orig.get(&piece_e).copied().unwrap_or(piece_e);
                src_tags.insert(TopoTag::from_edge(0, orig));
            }
            history.record_edge_merge(canon_e, src_tags);
        }
    }

    for &fid in &snap.faces {
        history.push_face(FaceEvolution {
            source: TopoTag::from_face(0, fid),
            kind: EvolutionKind::Modified,
            results: vec![fid],
            signature: snap.face_sigs.get(&fid).cloned().flatten(),
        });
        if let Ok(sig) = FaceSignature::from_model(model, fid) {
            history.record_face_signature(fid, sig);
        }
        for ce_id in face_all_coedges(model, fid)? {
            if let Some(ce) = model.coedges.get(ce_id)
                && model.edges.contains(ce.edge)
                && let Ok(sig) = EdgeSignature::from_model(model, 0, ce.edge)
            {
                history.record_edge_signature(ce.edge, sig);
            }
        }
    }

    if let Some(origin) = config.origin_feature {
        for (idx, &fid) in snap.faces.iter().enumerate() {
            let pref = PersistentRef::root(
                origin,
                EntityKind::Face,
                LocalRole::Body { index: idx as u32 },
            );
            history.record_face_source_ref(TopoTag::from_face(0, fid), pref);
            history.record_face_result_ref(fid, pref);
        }
        for (idx, &orig_e) in snap.initial_edges.iter().enumerate() {
            let pref = PersistentRef::root(
                origin,
                EntityKind::Edge,
                LocalRole::Side { index: idx as u32 },
            );
            history.record_edge_source_ref(TopoTag::from_edge(0, orig_e), pref);
            if let Some(pieces) = tj_res.split_lineage.get(&orig_e) {
                for (sp_idx, &p) in pieces.iter().enumerate() {
                    let final_e = e_res.edge_merge_map.get(&p).copied().unwrap_or(p);
                    if model.edges.contains(final_e) {
                        history.record_edge_result_ref(
                            final_e,
                            pref.derive_split(origin, sp_idx as u32),
                        );
                    }
                }
            } else {
                let final_e = e_res.edge_merge_map.get(&orig_e).copied().unwrap_or(orig_e);
                if model.edges.contains(final_e) {
                    history.record_edge_result_ref(final_e, pref);
                }
            }
        }
        for (idx, &orig_v) in snap.initial_vertices.iter().enumerate() {
            let pref = PersistentRef::root(
                origin,
                EntityKind::Vertex,
                LocalRole::Corner { index: idx as u32 },
            );
            history.record_vertex_source_ref(TopoTag::from_vertex(0, orig_v), pref);
            let canon_v = v_res.vertex_map.get(&orig_v).copied().unwrap_or(orig_v);
            if model.vertices.contains(canon_v) {
                history.record_vertex_result_ref(canon_v, pref);
            }
        }
    }

    Ok(history)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::{SewConfig, sew_faces};
    use crate::arena::{FaceId, LoopId, ShellId};
    use crate::error::BrepError;
    use crate::history::{
        OriginFeature, ResolveStatus, TopoTag, VertexQuery, resolve_vertex_in_model,
    };
    use crate::surface::{Curve, Curve2d, Surface, norm3, sub3};
    use crate::tolerant::DEFAULT_EXACT_TOL;
    use crate::topology::{BrepModel, Edge, Face};

    fn add_planar_quad(
        model: &mut BrepModel,
        corners: [[f64; 3]; 4],
        normal: [f64; 3],
        u_hint: [f64; 3],
        tol: Option<f64>,
    ) -> Result<FaceId, BrepError> {
        let mut vids = Vec::with_capacity(4);
        for p in corners {
            let vid = match tol {
                Some(t) => model.add_vertex_with_tolerance(p, t)?,
                None => model.add_vertex(p)?,
            };
            vids.push(vid);
        }
        let mut eids = Vec::with_capacity(4);
        for i in 0..4 {
            let next = (i + 1) % 4;
            let p0 = corners[i];
            let p1 = corners[next];
            let d = sub3(p1, p0);
            let eid = model.edges.insert(Edge {
                start: vids[i],
                end: vids[next],
                curve: Curve::line(p0, d)?,
                t_range: (0.0, norm3(d)),
                radial_head: None,
            });
            eids.push(eid);
        }
        let fid = model.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::plane_with_u(corners[0], normal, u_hint)?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let directed: Vec<_> = eids.into_iter().map(|e| (e, true)).collect();
        let lid = model.add_loop_from_edges(fid, true, &directed)?;
        if let Some(f) = model.faces.get_mut(fid) {
            f.outer_loop = lid;
        }
        Ok(fid)
    }

    struct FaceSpec {
        corners: [[f64; 3]; 4],
        normal: [f64; 3],
        u_hint: [f64; 3],
        tol: Option<f64>,
    }

    fn build_exploded_box(
        model: &mut BrepModel,
        size: [f64; 3],
        top_z_gap: Option<f64>,
        flipped_indices: &[usize],
    ) -> Result<Vec<FaceId>, BrepError> {
        let [lx, ly, lz] = size;
        let z_top = lz + top_z_gap.unwrap_or(0.0);
        let top_tol = top_z_gap.map(|g| g.abs().max(DEFAULT_EXACT_TOL));
        let face_specs = [
            // Bottom (-Z)
            FaceSpec {
                corners: [
                    [0.0, 0.0, 0.0],
                    [0.0, ly, 0.0],
                    [lx, ly, 0.0],
                    [lx, 0.0, 0.0],
                ],
                normal: [0.0, 0.0, -1.0],
                u_hint: [1.0, 0.0, 0.0],
                tol: None,
            },
            // Top (+Z, optionally gapped)
            FaceSpec {
                corners: [
                    [0.0, 0.0, z_top],
                    [lx, 0.0, z_top],
                    [lx, ly, z_top],
                    [0.0, ly, z_top],
                ],
                normal: [0.0, 0.0, 1.0],
                u_hint: [1.0, 0.0, 0.0],
                tol: top_tol,
            },
            // Front (-Y)
            FaceSpec {
                corners: [
                    [0.0, 0.0, 0.0],
                    [lx, 0.0, 0.0],
                    [lx, 0.0, lz],
                    [0.0, 0.0, lz],
                ],
                normal: [0.0, -1.0, 0.0],
                u_hint: [1.0, 0.0, 0.0],
                tol: None,
            },
            // Right (+X)
            FaceSpec {
                corners: [[lx, 0.0, 0.0], [lx, ly, 0.0], [lx, ly, lz], [lx, 0.0, lz]],
                normal: [1.0, 0.0, 0.0],
                u_hint: [0.0, 1.0, 0.0],
                tol: None,
            },
            // Back (+Y)
            FaceSpec {
                corners: [[lx, ly, 0.0], [0.0, ly, 0.0], [0.0, ly, lz], [lx, ly, lz]],
                normal: [0.0, 1.0, 0.0],
                u_hint: [-1.0, 0.0, 0.0],
                tol: None,
            },
            // Left (-X)
            FaceSpec {
                corners: [
                    [0.0, ly, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, lz],
                    [0.0, ly, lz],
                ],
                normal: [-1.0, 0.0, 0.0],
                u_hint: [0.0, -1.0, 0.0],
                tol: None,
            },
        ];

        let mut faces = Vec::with_capacity(6);
        for (idx, mut spec) in face_specs.into_iter().enumerate() {
            if flipped_indices.contains(&idx) {
                spec.corners.reverse();
                spec.normal = [-spec.normal[0], -spec.normal[1], -spec.normal[2]];
            }
            faces.push(add_planar_quad(
                model,
                spec.corners,
                spec.normal,
                spec.u_hint,
                spec.tol,
            )?);
        }
        Ok(faces)
    }

    #[test]
    fn sew_exploded_exact_box_yields_exact_manifold_solid() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let faces = build_exploded_box(&mut model, [2.0, 3.0, 4.0], None, &[])?;
        assert_eq!(model.vertices.len(), 24);
        assert_eq!(model.edges.len(), 24);

        let cfg = SewConfig {
            origin_feature: Some(OriginFeature::new(7, 0)),
            ..SewConfig::default()
        };
        let mut corner_query_v = None;
        for (vid, v) in model.vertices.iter() {
            if (v.point[0] - 2.0).abs() < 1e-12
                && (v.point[1] - 3.0).abs() < 1e-12
                && (v.point[2] - 4.0).abs() < 1e-12
            {
                corner_query_v = Some(vid);
                break;
            }
        }
        let Some(src_corner_v) = corner_query_v else {
            return Err(BrepError::DegenerateTopology("missing corner".to_string()));
        };

        let rep = sew_faces(&mut model, &faces, &cfg)?;
        assert_eq!(rep.solids.len(), 1);
        assert!(rep.open_shells.is_empty());
        assert_eq!(rep.merged_vertices, 16);
        assert_eq!(rep.merged_edges, 12);
        assert_eq!(rep.split_edges, 0);
        assert_eq!(rep.flipped_faces, 0);
        assert!(rep.free_edges.is_empty());
        assert!(rep.non_manifold_edges.is_empty());
        assert!(rep.tolerance_report.is_exact);
        assert_eq!(model.vertices.len(), 8);
        assert_eq!(model.edges.len(), 12);

        let solid = rep.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.vertices, 8);
        assert_eq!(topo.edges, 12);
        assert_eq!(topo.faces, 6);
        assert_eq!(topo.euler_characteristic, 2);
        assert!((topo.volume - 24.0).abs() < 1e-12);
        assert!((topo.surface_area - 52.0).abs() < 1e-12);
        assert!(model.validate_tolerances(solid)?.is_exact);

        let resolved = resolve_vertex_in_model(
            &model,
            &[rep.history],
            &VertexQuery::new(TopoTag::from_vertex(0, src_corner_v)),
        )?;
        assert!(matches!(resolved, ResolveStatus::Resolved { .. }));
        Ok(())
    }

    #[test]
    fn sew_gapped_vendor_box_sets_explicit_tolerances_and_preserves_exact_vertices()
    -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let faces = build_exploded_box(&mut model, [2.0, 3.0, 4.0], Some(0.02), &[])?;

        let rep = sew_faces(&mut model, &faces, &SewConfig::default())?;
        assert_eq!(rep.solids.len(), 1);
        assert!(rep.open_shells.is_empty());
        assert_eq!(rep.merged_vertices, 16);
        assert_eq!(rep.merged_edges, 12);
        assert!(rep.free_edges.is_empty());
        assert!(rep.non_manifold_edges.is_empty());
        assert!(!rep.tolerance_report.is_exact);
        assert!(rep.tolerance_report.max_vertex_tol >= 0.02 - 1e-12);
        assert!(rep.tolerance_report.max_vertex_tol <= 0.05);
        assert!(rep.tolerance_report.max_edge_tol >= 0.02 - 1e-12);
        assert!(rep.tolerance_report.max_edge_tol <= 0.05);

        let solid = rep.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.vertices, 8);
        assert_eq!(topo.edges, 12);
        assert_eq!(topo.faces, 6);
        assert!((topo.volume - 24.0).abs() < 1e-12);

        // Exact base vertices on z=4.0 must not have been averaged toward z=4.02.
        for (_, v) in model.vertices.iter() {
            assert!(
                v.point[2].abs() < 1e-12 || (v.point[2] - 4.0).abs() < 1e-12,
                "exact vertex z coordinate was distorted: {:?}",
                v.point
            );
            assert!(v.exact.is_some());
        }

        let val_rep = model.validate_tolerances(solid)?;
        assert!(!val_rep.is_exact);
        assert_eq!(val_rep.tolerant_vertex_count, 4);
        assert_eq!(val_rep.tolerant_edge_count, 4);
        Ok(())
    }

    #[test]
    fn sew_repairs_partially_flipped_and_fully_inverted_shells() -> Result<(), BrepError> {
        // Case A: 2 of 6 faces flipped.
        let mut model_a = BrepModel::new();
        let faces_a = build_exploded_box(&mut model_a, [2.0, 2.0, 2.0], None, &[1, 3])?;
        let rep_a = sew_faces(&mut model_a, &faces_a, &SewConfig::default())?;
        assert_eq!(rep_a.solids.len(), 1);
        assert_eq!(rep_a.flipped_faces, 2);
        let topo_a = model_a.check_manifold_and_euler(rep_a.solids[0])?;
        assert!((topo_a.volume - 8.0).abs() < 1e-12);

        // Case B: Completely inverted shell (all 6 faces inward).
        let mut model_b = BrepModel::new();
        let faces_b = build_exploded_box(&mut model_b, [2.0, 2.0, 2.0], None, &[0, 1, 2, 3, 4, 5])?;
        let rep_b = sew_faces(&mut model_b, &faces_b, &SewConfig::default())?;
        assert_eq!(rep_b.solids.len(), 1);
        assert_eq!(rep_b.flipped_faces, 6);
        let topo_b = model_b.check_manifold_and_euler(rep_b.solids[0])?;
        assert!((topo_b.volume - 8.0).abs() < 1e-12);

        // Case C: allow_flip_normals = false refuses to flip and yields no valid solid.
        let mut model_c = BrepModel::new();
        let faces_c = build_exploded_box(&mut model_c, [2.0, 2.0, 2.0], None, &[1, 3])?;
        let cfg_no_flip = SewConfig {
            allow_flip_normals: false,
            ..SewConfig::default()
        };
        let rep_c = sew_faces(&mut model_c, &faces_c, &cfg_no_flip)?;
        assert!(rep_c.solids.is_empty());
        assert_eq!(rep_c.open_shells.len(), 1);
        assert_eq!(rep_c.flipped_faces, 0);
        Ok(())
    }

    #[test]
    fn sew_splits_t_junction_partial_edge_overlap_into_closed_solid() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let lx = 2.0;
        let ly = 2.0;
        let lz = 2.0;

        let bot = add_planar_quad(
            &mut model,
            [
                [0.0, 0.0, 0.0],
                [0.0, ly, 0.0],
                [lx, ly, 0.0],
                [lx, 0.0, 0.0],
            ],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let top = add_planar_quad(
            &mut model,
            [[0.0, 0.0, lz], [lx, 0.0, lz], [lx, ly, lz], [0.0, ly, lz]],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        // Front face split into left [0..1] and right [1..2] halves creating T-junctions on bot & top.
        let front_left = add_planar_quad(
            &mut model,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, lz],
                [0.0, 0.0, lz],
            ],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let front_right = add_planar_quad(
            &mut model,
            [
                [1.0, 0.0, 0.0],
                [lx, 0.0, 0.0],
                [lx, 0.0, lz],
                [1.0, 0.0, lz],
            ],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let right = add_planar_quad(
            &mut model,
            [[lx, 0.0, 0.0], [lx, ly, 0.0], [lx, ly, lz], [lx, 0.0, lz]],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            None,
        )?;
        let back = add_planar_quad(
            &mut model,
            [[lx, ly, 0.0], [0.0, ly, 0.0], [0.0, ly, lz], [lx, ly, lz]],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            None,
        )?;
        let left = add_planar_quad(
            &mut model,
            [
                [0.0, ly, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, lz],
                [0.0, ly, lz],
            ],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            None,
        )?;

        let faces = vec![bot, top, front_left, front_right, right, back, left];
        let rep = sew_faces(&mut model, &faces, &SewConfig::default())?;
        assert_eq!(rep.solids.len(), 1);
        assert!(rep.open_shells.is_empty());
        assert_eq!(rep.split_edges, 2);
        assert!(rep.free_edges.is_empty());
        assert!(rep.non_manifold_edges.is_empty());

        let solid = rep.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.vertices, 10);
        assert_eq!(topo.edges, 15);
        assert_eq!(topo.faces, 7);
        assert_eq!(topo.euler_characteristic, 2);
        assert!((topo.volume - 8.0).abs() < 1e-12);
        assert!(model.validate_tolerances(solid)?.is_exact);
        Ok(())
    }

    #[test]
    fn sew_curved_cylinder_caps_and_lateral_with_opposite_arc_rejection() -> Result<(), BrepError> {
        let r = 2.0_f64;
        let h = 5.0_f64;
        let mut model = BrepModel::new();

        // Separate bottom cap (plane -Z, circle axis -Z).
        let v_bot_cap = model.add_vertex([r, 0.0, 0.0])?;
        let e_bot_cap = model.edges.insert(Edge {
            start: v_bot_cap,
            end: v_bot_cap,
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], Some([1.0, 0.0, 0.0]), r)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let f_bot = model.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::plane_with_u([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let l_bot = model.add_loop_from_iter(
            f_bot,
            true,
            [(
                e_bot_cap,
                true,
                Some(Curve2d::Circle {
                    center: [0.0, 0.0],
                    radius: r,
                }),
            )],
        )?;
        if let Some(f) = model.faces.get_mut(f_bot) {
            f.outer_loop = l_bot;
        }

        // Separate top cap (plane +Z, circle axis +Z).
        let v_top_cap = model.add_vertex([r, 0.0, h])?;
        let e_top_cap = model.edges.insert(Edge {
            start: v_top_cap,
            end: v_top_cap,
            curve: Curve::circle([0.0, 0.0, h], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let f_top = model.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::plane_with_u([0.0, 0.0, h], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let l_top = model.add_loop_from_iter(
            f_top,
            true,
            [(
                e_top_cap,
                true,
                Some(Curve2d::Circle {
                    center: [0.0, 0.0],
                    radius: r,
                }),
            )],
        )?;
        if let Some(f) = model.faces.get_mut(f_top) {
            f.outer_loop = l_top;
        }

        // Separate cylinder lateral face with its own independent boundary edges and seam.
        let v_lat_bot = model.add_vertex([r, 0.0, 0.0])?;
        let v_lat_top = model.add_vertex([r, 0.0, h])?;
        let e_lat_bot = model.edges.insert(Edge {
            start: v_lat_bot,
            end: v_lat_bot,
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_lat_top = model.edges.insert(Edge {
            start: v_lat_top,
            end: v_lat_top,
            curve: Curve::circle([0.0, 0.0, h], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_lat_seam = model.edges.insert(Edge {
            start: v_lat_bot,
            end: v_lat_top,
            curve: Curve::line([r, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            t_range: (0.0, h),
            radial_head: None,
        });
        let f_lat = model.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), r)?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let l_lat = model.add_loop_from_iter(
            f_lat,
            true,
            [
                (
                    e_lat_bot,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_lat_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_lat_top,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, h],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_lat_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
        )?;
        if let Some(f) = model.faces.get_mut(f_lat) {
            f.outer_loop = l_lat;
        }

        let rep = sew_faces(&mut model, &[f_bot, f_top, f_lat], &SewConfig::default())?;
        assert_eq!(rep.solids.len(), 1);
        assert!(rep.open_shells.is_empty());
        assert_eq!(rep.merged_vertices, 2);
        assert_eq!(rep.merged_edges, 2);
        assert!(rep.free_edges.is_empty());
        assert!(rep.non_manifold_edges.is_empty());

        let solid = rep.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.vertices, 2);
        assert_eq!(topo.edges, 3);
        assert_eq!(topo.faces, 3);
        assert_eq!(topo.euler_characteristic, 2);
        assert!((topo.volume - PI * r * r * h).abs() < 1e-10);
        assert!((topo.surface_area - 2.0 * PI * r * (r + h)).abs() < 1e-10);
        assert!(model.validate_tolerances(solid)?.is_exact);

        // Also check opposite arcs sharing identical endpoints (v0, v1) are NEVER merged,
        // both when traversing opposing directions and when sharing start/end vertices identically.
        let mut arc_model = BrepModel::new();
        let va0 = arc_model.add_vertex([1.0, 0.0, 0.0])?;
        let va1 = arc_model.add_vertex([-1.0, 0.0, 0.0])?;
        let e_upper = arc_model.edges.insert(Edge {
            start: va0,
            end: va1,
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 1.0)?,
            t_range: (0.0, PI),
            radial_head: None,
        });
        let e_lower = arc_model.edges.insert(Edge {
            start: va1,
            end: va0,
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 1.0)?,
            t_range: (PI, TAU),
            radial_head: None,
        });
        let disk = arc_model.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let l_disk =
            arc_model.add_loop_from_edges(disk, true, &[(e_upper, true), (e_lower, true)])?;
        if let Some(f) = arc_model.faces.get_mut(disk) {
            f.outer_loop = l_disk;
        }
        let arc_rep = sew_faces(&mut arc_model, &[disk], &SewConfig::default())?;
        assert_eq!(arc_rep.merged_edges, 0);
        assert_eq!(arc_rep.free_edges.len(), 2);

        // Same-direction endpoints (va0 -> va1) with opposite arc midpoints & tangents.
        let mut arc_model2 = BrepModel::new();
        let vb0 = arc_model2.add_vertex([1.0, 0.0, 0.0])?;
        let vb1 = arc_model2.add_vertex([-1.0, 0.0, 0.0])?;
        let e_up2 = arc_model2.edges.insert(Edge {
            start: vb0,
            end: vb1,
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 1.0)?,
            t_range: (0.0, PI),
            radial_head: None,
        });
        let e_dn2 = arc_model2.edges.insert(Edge {
            start: vb0,
            end: vb1,
            curve: Curve::circle(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                Some([1.0, 0.0, 0.0]),
                1.0,
            )?,
            t_range: (0.0, PI),
            radial_head: None,
        });
        let disk2 = arc_model2.faces.insert(Face {
            shell: ShellId::new(u32::MAX, u32::MAX),
            surface: Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let l_disk2 =
            arc_model2.add_loop_from_edges(disk2, true, &[(e_up2, true), (e_dn2, false)])?;
        if let Some(f) = arc_model2.faces.get_mut(disk2) {
            f.outer_loop = l_disk2;
        }
        let arc_rep2 = sew_faces(
            &mut arc_model2,
            &[disk2],
            &SewConfig {
                max_tolerance: 5.0,
                ..SewConfig::default()
            },
        )?;
        assert_eq!(arc_rep2.merged_edges, 0);
        assert_eq!(arc_rep2.free_edges.len(), 2);
        Ok(())
    }

    #[test]
    fn sew_reports_open_shell_non_manifold_edge_and_over_tolerance_gaps() -> Result<(), BrepError> {
        // 1. Open shell (box missing 1 face).
        let mut open_model = BrepModel::new();
        let all_faces = build_exploded_box(&mut open_model, [2.0, 2.0, 2.0], None, &[])?;
        let open_rep = sew_faces(&mut open_model, &all_faces[..5], &SewConfig::default())?;
        assert!(open_rep.solids.is_empty());
        assert_eq!(open_rep.open_shells.len(), 1);
        assert_eq!(open_rep.free_edges.len(), 4);
        assert!(open_rep.non_manifold_edges.is_empty());

        // 2. Non-manifold 3-face edge junction.
        let mut nm_model = BrepModel::new();
        let f1 = add_planar_quad(
            &mut nm_model,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let f2 = add_planar_quad(
            &mut nm_model,
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            None,
        )?;
        let f3 = add_planar_quad(
            &mut nm_model,
            [
                [0.0, 0.0, 0.0],
                [-1.0, -1.0, 0.0],
                [-1.0, -1.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            [1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
            None,
        )?;
        let nm_rep = sew_faces(&mut nm_model, &[f1, f2, f3], &SewConfig::default())?;
        assert!(nm_rep.solids.is_empty());
        assert_eq!(nm_rep.open_shells.len(), 1);
        assert_eq!(nm_rep.non_manifold_edges.len(), 1);
        assert_eq!(
            nm_model.edge_coedges(nm_rep.non_manifold_edges[0])?.len(),
            3
        );

        // 3. Over-tolerance gap (0.10 > 0.05) leaves edges unmerged as free edges.
        let mut gap_model = BrepModel::new();
        let fa = add_planar_quad(
            &mut gap_model,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let fb = add_planar_quad(
            &mut gap_model,
            [
                [0.0, 0.0, 0.1],
                [0.0, -1.0, 0.1],
                [1.0, -1.0, 0.1],
                [1.0, 0.0, 0.1],
            ],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            None,
        )?;
        let gap_rep = sew_faces(&mut gap_model, &[fa, fb], &SewConfig::default())?;
        assert!(gap_rep.solids.is_empty());
        assert_eq!(gap_rep.open_shells.len(), 2);
        assert_eq!(gap_rep.merged_vertices, 0);
        assert_eq!(gap_rep.merged_edges, 0);
        assert_eq!(gap_rep.free_edges.len(), 8);
        Ok(())
    }
}
