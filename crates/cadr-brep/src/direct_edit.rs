//! Direct B-Rep face editing operations: face tweaking, surface replacement,
//! normal and tangential face moves, and planar knife-imprinting.

use std::collections::{BTreeMap, BTreeSet};

use crate::arena::{EdgeId, FaceId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, TopoTag, VertexEvolution,
};
use crate::surface::{
    Curve, Curve2d, Surface, add3, check_finite3, cross3, dot3, neg3, norm3, normalize3, scale3,
    sub3,
};
use crate::topology::{BrepModel, CheckedSolidTopology};

const MIN_TRIPLE_DET: f64 = 1e-9;

#[derive(Debug, Clone)]
struct CoEdgeRecord {
    edge: EdgeId,
    sense: bool,
    pcurve: Option<Curve2d>,
}

#[derive(Debug, Clone)]
struct FaceRecord {
    id: FaceId,
    surface: Surface,
    sense: bool,
    outer_loop: Vec<CoEdgeRecord>,
    inner_loops: Vec<Vec<CoEdgeRecord>>,
}

#[derive(Debug, Clone)]
struct EdgeRecord {
    start: VertexId,
    end: VertexId,
    curve: Curve,
    t_range: (f64, f64),
}

#[derive(Debug, Clone)]
struct SolidSnapshot {
    shells: Vec<Vec<FaceRecord>>,
    edges: BTreeMap<EdgeId, EdgeRecord>,
    edge_order: Vec<EdgeId>,
    vertices: BTreeMap<VertexId, [f64; 3]>,
    vertex_order: Vec<VertexId>,
    face_order: Vec<FaceId>,
}

struct ImprintOuterLoop {
    verts: Vec<VertexId>,
    pts_3d: Vec<[f64; 3]>,
    pts_2d: Vec<[f64; 2]>,
}

struct ImprintCut {
    hit0: CutHit,
    hit1: CutHit,
    p_cut0: [f64; 3],
    chord_vec: [f64; 3],
    chord_len: f64,
}

#[derive(Debug, Clone, Copy)]
enum CutHit {
    EdgeInterior {
        loop_idx: usize,
        edge_id: EdgeId,
        point_3d: [f64; 3],
        tau: f64,
    },
    Vertex {
        loop_idx: usize,
        vertex_id: VertexId,
        point_3d: [f64; 3],
        tau: f64,
    },
}

impl CutHit {
    fn loop_idx(self) -> usize {
        match self {
            Self::EdgeInterior { loop_idx, .. } | Self::Vertex { loop_idx, .. } => loop_idx,
        }
    }

    fn point_3d(self) -> [f64; 3] {
        match self {
            Self::EdgeInterior { point_3d, .. } | Self::Vertex { point_3d, .. } => point_3d,
        }
    }

    fn tau(self) -> f64 {
        match self {
            Self::EdgeInterior { tau, .. } | Self::Vertex { tau, .. } => tau,
        }
    }
}

/// Replaces one or more face surfaces on `solid` and re-solves incident vertices and edges
/// to produce a new closed manifold solid and its [`EvolutionHistory`].
///
/// For planar/polyhedral solids where every face lies on a [`Surface::Plane`], each vertex is
/// re-solved from three well-conditioned incident face planes (checking any additional incident
/// planes within `tol * 100.0`). For solids with non-planar faces where analytic re-intersection
/// is not applicable, returns [`BrepError::UnsupportedSurface`].
pub fn tweak_faces(
    model: &mut BrepModel,
    solid: SolidId,
    replacements: &[(FaceId, Surface)],
    tol: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    validate_tol(tol, "tweak_faces")?;
    if replacements.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "tweak_faces requires at least one replacement face".to_string(),
        ));
    }

    let checked = model.check_solid_topology(solid)?;
    let mut replacement_map: BTreeMap<FaceId, Surface> = BTreeMap::new();
    for (fid, surf) in replacements {
        if !checked.faces.contains(fid) {
            return Err(BrepError::InvalidEntityId(format!(
                "face {fid:?} does not belong to solid {solid:?}"
            )));
        }
        if replacement_map.insert(*fid, surf.clone()).is_some() {
            return Err(BrepError::DegenerateTopology(format!(
                "duplicate replacement specified for face {fid:?}"
            )));
        }
    }

    let snap = snapshot_solid(model, &checked)?;
    let mut face_surfaces: BTreeMap<FaceId, Surface> = BTreeMap::new();
    for shell in &snap.shells {
        for f in shell {
            let surf = replacement_map
                .get(&f.id)
                .cloned()
                .unwrap_or_else(|| f.surface.clone());
            face_surfaces.insert(f.id, surf);
        }
    }

    let mut face_planes: BTreeMap<FaceId, ([f64; 3], [f64; 3])> = BTreeMap::new();
    for (&fid, surf) in &face_surfaces {
        match surf {
            Surface::Plane { origin, normal, .. } => {
                check_finite3(*origin, "replacement plane origin")?;
                let unit_n = normalize3(*normal, "replacement plane normal")?;
                face_planes.insert(fid, (*origin, unit_n));
            }
            _ => {
                return Err(BrepError::UnsupportedSurface(format!(
                    "tweak_faces does not support non-planar surface {:?} on face {fid:?}",
                    surf.kind()
                )));
            }
        }
    }

    let mut vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();
    for shell in &snap.shells {
        for f in shell {
            for ce in f
                .outer_loop
                .iter()
                .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
            {
                let e = snap.edges.get(&ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?} in snapshot", ce.edge))
                })?;
                vertex_faces.entry(e.start).or_default().insert(f.id);
                vertex_faces.entry(e.end).or_default().insert(f.id);
            }
        }
    }

    let mut inc: Vec<FaceId> = Vec::new();
    let mut new_positions: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for &vid in &snap.vertex_order {
        let inc_set = vertex_faces.get(&vid).ok_or_else(|| {
            BrepError::DegenerateTopology(format!("vertex {vid:?} has no incident faces"))
        })?;
        inc.clear();
        inc.extend(inc_set.iter().copied());
        if inc.len() < 3 {
            return Err(BrepError::DegenerateTopology(format!(
                "vertex {vid:?} has only {} incident planar faces (need >= 3)",
                inc.len()
            )));
        }
        let solved = solve_vertex_from_planes(vid, &inc, &face_planes, tol)?;
        new_positions.insert(vid, solved);
    }

    rebuild_polyhedral_solid(model, &snap, &face_surfaces, &new_positions, tol)
}

/// Replaces the surface of a single `face` on `solid` with `target_surface`.
///
/// Thin wrapper around [`tweak_faces`].
pub fn replace_face(
    model: &mut BrepModel,
    solid: SolidId,
    face: FaceId,
    target_surface: Surface,
    tol: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    tweak_faces(model, solid, &[(face, target_surface)], tol)
}

/// Translates one or more `faces` of `solid` by `delta`, returning a new closed manifold solid
/// and its [`EvolutionHistory`].
///
/// - When `delta` has a non-zero normal component on planar target faces, translates the target
///   face surfaces and delegates to [`tweak_faces`].
/// - When `delta` is purely tangential (`|dot(delta, normal)| <= tol`) on every planar target
///   face, translates the vertices of the moved faces by `delta` and refits incident side-wall
///   planes (producing slanted/sheared walls that preserve exact prism volume).
pub fn move_faces(
    model: &mut BrepModel,
    solid: SolidId,
    faces: &[FaceId],
    delta: [f64; 3],
    tol: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    validate_tol(tol, "move_faces")?;
    check_finite3(delta, "move_faces delta")?;
    let delta_norm = norm3(delta);
    if delta_norm <= tol {
        return Err(BrepError::DegenerateTopology(format!(
            "move_faces delta norm {delta_norm} must exceed tolerance {tol}"
        )));
    }
    if faces.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "move_faces requires at least one target face".to_string(),
        ));
    }

    let checked = model.check_solid_topology(solid)?;
    let mut target_set: BTreeSet<FaceId> = BTreeSet::new();
    for &fid in faces {
        if !checked.faces.contains(&fid) {
            return Err(BrepError::InvalidEntityId(format!(
                "face {fid:?} does not belong to solid {solid:?}"
            )));
        }
        target_set.insert(fid);
    }

    let snap = snapshot_solid(model, &checked)?;
    let mut all_planar = true;
    let mut all_targets_tangential = true;
    let mut replacements: Vec<(FaceId, Surface)> = Vec::with_capacity(target_set.len());

    for shell in &snap.shells {
        for f in shell {
            if !matches!(f.surface, Surface::Plane { .. }) {
                all_planar = false;
            }
            if target_set.contains(&f.id) {
                let translated = translate_surface(&f.surface, delta)?;
                if let Surface::Plane { normal, .. } = f.surface {
                    let unit_n = normalize3(normal, "target face normal")?;
                    if dot3(delta, unit_n).abs() > tol {
                        all_targets_tangential = false;
                    }
                } else {
                    all_targets_tangential = false;
                }
                replacements.push((f.id, translated));
            }
        }
    }

    if !all_planar || !all_targets_tangential {
        return tweak_faces(model, solid, &replacements, tol);
    }

    move_faces_tangential(model, &snap, &target_set, replacements, delta, tol)
}

/// Imprints a line segment (`p0 -> p1`) onto a planar `face` of `solid`, splitting `face` into
/// two CCW sub-faces and splitting the two intersected boundary edges across both `face` and its
/// adjacent neighbor faces.
///
/// Returns `(new_solid, vec![face_a, face_b], history)` after verifying manifoldness and
/// Euler-Poincare invariants via [`BrepModel::check_manifold_and_euler`].
pub fn imprint_segment_on_face(
    model: &mut BrepModel,
    solid: SolidId,
    face: FaceId,
    p0: [f64; 3],
    p1: [f64; 3],
    tol: f64,
) -> Result<(SolidId, Vec<FaceId>, EvolutionHistory), BrepError> {
    validate_tol(tol, "imprint_segment_on_face")?;
    check_finite3(p0, "imprint p0")?;
    check_finite3(p1, "imprint p1")?;

    let checked = model.check_solid_topology(solid)?;
    if !checked.faces.contains(&face) {
        return Err(BrepError::InvalidEntityId(format!(
            "face {face:?} does not belong to solid {solid:?}"
        )));
    }

    let snap = snapshot_solid(model, &checked)?;
    let target_face = find_face_in_snap(&snap, face)?;

    let (origin, u_axis, v_axis) = match target_face.surface {
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => (origin, u_axis, v_axis),
        _ => {
            return Err(BrepError::UnsupportedSurface(format!(
                "imprint_segment_on_face requires a planar face, got {:?}",
                target_face.surface.kind()
            )));
        }
    };

    // Build right-handed in-plane frame (e_u, e_v) whose cross product matches the outward normal.
    let e_u = u_axis;
    let e_v = if target_face.sense {
        v_axis
    } else {
        neg3(v_axis)
    };
    let to_2d = |p: [f64; 3]| -> [f64; 2] {
        let rel = sub3(p, origin);
        [dot3(rel, e_u), dot3(rel, e_v)]
    };

    let q0 = to_2d(p0);
    let q1 = to_2d(p1);
    let seg_vec = [q1[0] - q0[0], q1[1] - q0[1]];
    let seg_len = seg_vec[0].hypot(seg_vec[1]);
    if !seg_len.is_finite() || seg_len <= tol {
        return Err(BrepError::DegenerateTopology(
            "imprint segment projects to a degenerate point on the face plane".to_string(),
        ));
    }
    let line_dir = [seg_vec[0] / seg_len, seg_vec[1] / seg_len];
    let line_n = [-line_dir[1], line_dir[0]];
    let signed_dist_2d =
        |pt: [f64; 2]| -> f64 { (pt[0] - q0[0]) * line_n[0] + (pt[1] - q0[1]) * line_n[1] };
    let param_tau_2d =
        |pt: [f64; 2]| -> f64 { (pt[0] - q0[0]) * line_dir[0] + (pt[1] - q0[1]) * line_dir[1] };

    let eps_snap = tol * 100.0;

    let outer = collect_imprint_outer_loop(&snap, target_face, &to_2d)?;
    check_imprint_inner_loops_clear(&snap, target_face, &to_2d, &signed_dist_2d, eps_snap)?;

    let hits = intersect_imprint_line_with_outer_loop(
        target_face,
        &outer,
        &signed_dist_2d,
        &param_tau_2d,
        seg_len,
        eps_snap,
    )?;

    let hit0 = hits[0];
    let hit1 = hits[1];
    let m = outer.verts.len();
    if let (CutHit::Vertex { loop_idx: i0, .. }, CutHit::Vertex { loop_idx: i1, .. }) = (hit0, hit1)
        && ((i1 - i0) == 1 || (i0 == 0 && i1 + 1 == m))
    {
        return Err(BrepError::DegenerateTopology(
            "imprint line connects two adjacent vertices along the face boundary".to_string(),
        ));
    }

    let p_cut0 = hit0.point_3d();
    let p_cut1 = hit1.point_3d();
    let chord_vec = sub3(p_cut1, p_cut0);
    let chord_len = norm3(chord_vec);
    if !chord_len.is_finite() || chord_len <= tol {
        return Err(BrepError::DegenerateTopology(
            "imprint chord has zero length".to_string(),
        ));
    }

    let cut = ImprintCut {
        hit0,
        hit1,
        p_cut0,
        chord_vec,
        chord_len,
    };
    build_imprinted_solid(model, &snap, face, &cut, tol, &to_2d, &signed_dist_2d)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn move_faces_tangential(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    target_set: &BTreeSet<FaceId>,
    replacements: Vec<(FaceId, Surface)>,
    delta: [f64; 3],
    tol: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    // Pure tangential move on a planar/polyhedral solid: shift vertices of target faces
    // and refit planar side walls joining moved and stationary vertices.
    let mut moved_vertices: BTreeSet<VertexId> = BTreeSet::new();
    for shell in &snap.shells {
        for f in shell {
            if !target_set.contains(&f.id) {
                continue;
            }
            for ce in f
                .outer_loop
                .iter()
                .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
            {
                let e = snap.edges.get(&ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?} in snapshot", ce.edge))
                })?;
                moved_vertices.insert(e.start);
                moved_vertices.insert(e.end);
            }
        }
    }

    let mut new_positions: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for (&vid, &pt) in &snap.vertices {
        if moved_vertices.contains(&vid) {
            new_positions.insert(vid, add3(pt, delta));
        } else {
            new_positions.insert(vid, pt);
        }
    }

    let mut new_surfaces: BTreeMap<FaceId, Surface> = replacements.into_iter().collect();
    let mut outer_pts: Vec<[f64; 3]> = Vec::new();
    let plane_tol = tol * 100.0;
    for shell in &snap.shells {
        for f in shell {
            if target_set.contains(&f.id) {
                continue;
            }

            let mut touches_moved = false;
            outer_pts.clear();
            for ce in &f.outer_loop {
                let v_start = snap_coedge_start(snap, ce)?;
                if moved_vertices.contains(&v_start) {
                    touches_moved = true;
                }
                let pt = *new_positions.get(&v_start).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing vertex {v_start:?}"))
                })?;
                outer_pts.push(pt);
            }

            if !touches_moved {
                new_surfaces.insert(f.id, f.surface.clone());
                continue;
            }

            let outward_n = newell_unit_normal(&outer_pts, tol)?;
            let origin = outer_pts.first().copied().ok_or_else(|| {
                BrepError::DegenerateTopology(
                    "polygon requires at least 3 vertices to compute normal".to_string(),
                )
            })?;
            for pt in &outer_pts {
                let dist = dot3(sub3(*pt, origin), outward_n).abs();
                if dist > plane_tol {
                    return Err(BrepError::DegenerateTopology(format!(
                        "tangential move warps adjacent face {:?} out of planarity by {dist}",
                        f.id
                    )));
                }
            }
            for inner in &f.inner_loops {
                for ce in inner {
                    let v_start = snap_coedge_start(snap, ce)?;
                    let pt = *new_positions.get(&v_start).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing vertex {v_start:?}"))
                    })?;
                    let dist = dot3(sub3(pt, origin), outward_n).abs();
                    if dist > plane_tol {
                        return Err(BrepError::DegenerateTopology(format!(
                            "tangential move warps inner loop of face {:?} out of planarity by {dist}",
                            f.id
                        )));
                    }
                }
            }

            let surf_normal = if f.sense { outward_n } else { neg3(outward_n) };
            new_surfaces.insert(f.id, Surface::plane(origin, surf_normal)?);
        }
    }

    rebuild_polyhedral_solid(model, snap, &new_surfaces, &new_positions, tol)
}

fn collect_imprint_outer_loop<F>(
    snap: &SolidSnapshot,
    target_face: &FaceRecord,
    to_2d: &F,
) -> Result<ImprintOuterLoop, BrepError>
where
    F: Fn([f64; 3]) -> [f64; 2],
{
    let m = target_face.outer_loop.len();
    if m < 3 {
        return Err(BrepError::DegenerateTopology(
            "imprint_segment_on_face requires a polygonal outer loop with >= 3 edges".to_string(),
        ));
    }
    let mut verts: Vec<VertexId> = Vec::with_capacity(m);
    let mut pts_3d: Vec<[f64; 3]> = Vec::with_capacity(m);
    let mut pts_2d: Vec<[f64; 2]> = Vec::with_capacity(m);
    for ce in &target_face.outer_loop {
        let e = snap.edges.get(&ce.edge).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing edge {:?} in snapshot", ce.edge))
        })?;
        if !matches!(e.curve, Curve::Line { .. }) {
            return Err(BrepError::UnsupportedSurface(format!(
                "imprint_segment_on_face requires linear outer boundary edges, got {:?}",
                e.curve.kind()
            )));
        }
        let vid = if ce.sense { e.start } else { e.end };
        let pt3 = *snap.vertices.get(&vid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing vertex {vid:?} in snapshot"))
        })?;
        verts.push(vid);
        pts_3d.push(pt3);
        pts_2d.push(to_2d(pt3));
    }
    Ok(ImprintOuterLoop {
        verts,
        pts_3d,
        pts_2d,
    })
}

fn check_imprint_inner_loops_clear<F, G>(
    snap: &SolidSnapshot,
    target_face: &FaceRecord,
    to_2d: &F,
    signed_dist_2d: &G,
    eps_snap: f64,
) -> Result<(), BrepError>
where
    F: Fn([f64; 3]) -> [f64; 2],
    G: Fn([f64; 2]) -> f64,
{
    for inner in &target_face.inner_loops {
        let mut min_s = f64::INFINITY;
        let mut max_s = f64::NEG_INFINITY;
        for ce in inner {
            let vid = snap_coedge_start(snap, ce)?;
            let pt3 = *snap.vertices.get(&vid).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing vertex {vid:?} in snapshot"))
            })?;
            let s = signed_dist_2d(to_2d(pt3));
            min_s = min_s.min(s);
            max_s = max_s.max(s);
        }
        if min_s <= eps_snap && max_s >= -eps_snap {
            return Err(BrepError::DegenerateTopology(
                "imprint cut intersects an inner loop of the target face".to_string(),
            ));
        }
    }
    Ok(())
}

fn intersect_imprint_line_with_outer_loop<G, H>(
    target_face: &FaceRecord,
    outer: &ImprintOuterLoop,
    signed_dist_2d: &G,
    param_tau_2d: &H,
    seg_len: f64,
    eps_snap: f64,
) -> Result<[CutHit; 2], BrepError>
where
    G: Fn([f64; 2]) -> f64,
    H: Fn([f64; 2]) -> f64,
{
    let m = outer.verts.len();
    let mut hits: Vec<CutHit> = Vec::new();
    let mut seen_hit_verts: BTreeSet<usize> = BTreeSet::new();

    let push_vertex_hit = |idx: usize, seen: &mut BTreeSet<usize>, out: &mut Vec<CutHit>| {
        if seen.insert(idx) {
            out.push(CutHit::Vertex {
                loop_idx: idx,
                vertex_id: outer.verts[idx],
                point_3d: outer.pts_3d[idx],
                tau: param_tau_2d(outer.pts_2d[idx]),
            });
        }
    };

    for i in 0..m {
        let next = (i + 1) % m;
        let a2 = outer.pts_2d[i];
        let b2 = outer.pts_2d[next];
        let sa = signed_dist_2d(a2);
        let sb = signed_dist_2d(b2);

        if sa.abs() <= eps_snap && sb.abs() <= eps_snap {
            return Err(BrepError::DegenerateTopology(
                "imprint line is collinear with a boundary edge of the target face".to_string(),
            ));
        }

        if sa.abs() <= eps_snap {
            push_vertex_hit(i, &mut seen_hit_verts, &mut hits);
            continue;
        }

        if sb.abs() <= eps_snap {
            push_vertex_hit(next, &mut seen_hit_verts, &mut hits);
            continue;
        }

        if (sa < 0.0 && sb > 0.0) || (sa > 0.0 && sb < 0.0) {
            let u = sa / (sa - sb);
            let pt3 = add3(
                scale3(outer.pts_3d[i], 1.0 - u),
                scale3(outer.pts_3d[next], u),
            );
            let edge_len = norm3(sub3(outer.pts_3d[next], outer.pts_3d[i]));
            if u * edge_len <= eps_snap {
                push_vertex_hit(i, &mut seen_hit_verts, &mut hits);
            } else if (1.0 - u) * edge_len <= eps_snap {
                push_vertex_hit(next, &mut seen_hit_verts, &mut hits);
            } else {
                let pt2 = [a2[0] + u * (b2[0] - a2[0]), a2[1] + u * (b2[1] - a2[1])];
                hits.push(CutHit::EdgeInterior {
                    loop_idx: i,
                    edge_id: target_face.outer_loop[i].edge,
                    point_3d: pt3,
                    tau: param_tau_2d(pt2),
                });
            }
        }
    }

    if hits.len() > 2 {
        let seg_hits: Vec<CutHit> = hits
            .iter()
            .copied()
            .filter(|h| h.tau() >= -eps_snap && h.tau() <= seg_len + eps_snap)
            .collect();
        if seg_hits.len() == 2 {
            hits = seg_hits;
        }
    }

    if hits.len() != 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "imprint line must intersect face boundary in exactly 2 points, found {}",
            hits.len()
        )));
    }

    hits.sort_by_key(|h| h.loop_idx());
    Ok([hits[0], hits[1]])
}

fn build_imprinted_solid<F, G>(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    face: FaceId,
    cut: &ImprintCut,
    tol: f64,
    to_2d: &F,
    signed_dist_2d: &G,
) -> Result<(SolidId, Vec<FaceId>, EvolutionHistory), BrepError>
where
    F: Fn([f64; 3]) -> [f64; 2],
    G: Fn([f64; 2]) -> f64,
{
    let (new_solid, shell_ids) = init_solid_shells(model, snap.shells.len())?;

    let mut vertex_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for &vid in &snap.vertex_order {
        let pt = *snap.vertices.get(&vid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing vertex {vid:?} in snapshot"))
        })?;
        vertex_map.insert(vid, model.add_vertex(pt)?);
    }

    let mut split_edge_points: BTreeMap<EdgeId, ([f64; 3], VertexId)> = BTreeMap::new();
    let v_cut0 = match cut.hit0 {
        CutHit::EdgeInterior {
            edge_id, point_3d, ..
        } => {
            let vid = model.add_vertex(point_3d)?;
            split_edge_points.insert(edge_id, (point_3d, vid));
            vid
        }
        CutHit::Vertex { vertex_id, .. } => *vertex_map.get(&vertex_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped vertex {vertex_id:?}"))
        })?,
    };
    let v_cut1 = match cut.hit1 {
        CutHit::EdgeInterior {
            edge_id, point_3d, ..
        } => {
            if split_edge_points.contains_key(&edge_id) {
                return Err(BrepError::DegenerateTopology(
                    "imprint line intersects the same boundary edge twice".to_string(),
                ));
            }
            let vid = model.add_vertex(point_3d)?;
            split_edge_points.insert(edge_id, (point_3d, vid));
            vid
        }
        CutHit::Vertex { vertex_id, .. } => *vertex_map.get(&vertex_id).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped vertex {vertex_id:?}"))
        })?,
    };

    let mut edge_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut split_edge_map: BTreeMap<EdgeId, (VertexId, EdgeId, EdgeId, f64)> = BTreeMap::new();
    for &eid in &snap.edge_order {
        let e = snap.edges.get(&eid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing edge {eid:?} in snapshot"))
        })?;
        let new_s = *vertex_map.get(&e.start).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped start vertex {:?}", e.start))
        })?;
        let new_e = *vertex_map.get(&e.end).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped end vertex {:?}", e.end))
        })?;

        if let Some(&(p_split, v_mid)) = split_edge_points.get(&eid) {
            let p_start = *snap.vertices.get(&e.start).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing vertex {:?}", e.start))
            })?;
            let p_end = *snap
                .vertices
                .get(&e.end)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {:?}", e.end)))?;
            let d1 = sub3(p_split, p_start);
            let d2 = sub3(p_end, p_split);
            let len1 = norm3(d1);
            let len2 = norm3(d2);
            if len1 <= tol || len2 <= tol {
                return Err(BrepError::DegenerateTopology(
                    "imprint split point coincides with boundary edge endpoint".to_string(),
                ));
            }
            let e_first = model.add_edge(new_s, v_mid, Curve::line(p_start, d1)?, (0.0, len1));
            let e_second = model.add_edge(v_mid, new_e, Curve::line(p_split, d2)?, (0.0, len2));
            split_edge_map.insert(eid, (v_mid, e_first, e_second, len1));
        } else {
            let new_eid = model.add_edge(new_s, new_e, e.curve.clone(), e.t_range);
            edge_map.insert(eid, new_eid);
        }
    }

    let chord_edge = model.add_edge(
        v_cut0,
        v_cut1,
        Curve::line(cut.p_cut0, cut.chord_vec)?,
        (0.0, cut.chord_len),
    );

    let mut face_map: BTreeMap<FaceId, Vec<FaceId>> = BTreeMap::new();
    let mut split_result_faces: Vec<FaceId> = Vec::with_capacity(2);

    for (shell_idx, shell_faces) in snap.shells.iter().enumerate() {
        let target_shell = shell_ids[shell_idx];
        for f in shell_faces {
            if f.id != face {
                let is_planar = matches!(f.surface, Surface::Plane { .. });
                let outer = expand_loop_coedges(
                    &f.outer_loop,
                    snap,
                    &edge_map,
                    &split_edge_map,
                    is_planar,
                )?;
                let mut inners = Vec::with_capacity(f.inner_loops.len());
                for il in &f.inner_loops {
                    inners.push(expand_loop_coedges(
                        il,
                        snap,
                        &edge_map,
                        &split_edge_map,
                        is_planar,
                    )?);
                }
                let new_fid = model.add_face_with_loops(
                    target_shell,
                    f.surface.clone(),
                    f.sense,
                    &outer,
                    &inners,
                )?;
                face_map.insert(f.id, vec![new_fid]);
                continue;
            }

            // Target face: expand its outer loop and partition at v_cut0 and v_cut1.
            let expanded =
                expand_loop_coedges(&f.outer_loop, snap, &edge_map, &split_edge_map, true)?;
            let idx0 = find_coedge_starting_at(model, &expanded, v_cut0)?;
            let idx1 = find_coedge_starting_at(model, &expanded, v_cut1)?;
            if idx0 == idx1 {
                return Err(BrepError::DegenerateTopology(
                    "imprint split vertices coincide on expanded loop".to_string(),
                ));
            }

            let loop_a = build_split_loop(&expanded, idx0, idx1, chord_edge, false);
            let loop_b = build_split_loop(&expanded, idx1, idx0, chord_edge, true);

            // Partition any non-intersecting inner loops between face_a and face_b by signed side.
            let side_a = loop_signed_side(model, &loop_a, to_2d, signed_dist_2d)?;
            let mut inners_a: Vec<Vec<(EdgeId, bool, Option<Curve2d>)>> = Vec::new();
            let mut inners_b: Vec<Vec<(EdgeId, bool, Option<Curve2d>)>> = Vec::new();
            for il in &f.inner_loops {
                let expanded_in = expand_loop_coedges(il, snap, &edge_map, &split_edge_map, true)?;
                let side_in = loop_signed_side(model, &expanded_in, to_2d, signed_dist_2d)?;
                if side_in * side_a >= 0.0 {
                    inners_a.push(expanded_in);
                } else {
                    inners_b.push(expanded_in);
                }
            }

            let face_a = model.add_face_with_loops(
                target_shell,
                f.surface.clone(),
                f.sense,
                &loop_a,
                &inners_a,
            )?;
            let face_b = model.add_face_with_loops(
                target_shell,
                f.surface.clone(),
                f.sense,
                &loop_b,
                &inners_b,
            )?;
            split_result_faces.push(face_a);
            split_result_faces.push(face_b);
            face_map.insert(f.id, vec![face_a, face_b]);
        }
    }

    let _ = model.check_manifold_and_euler(new_solid)?;

    let history = record_imprint_history(
        snap,
        face,
        chord_edge,
        &face_map,
        &edge_map,
        &split_edge_map,
        &vertex_map,
    );

    Ok((new_solid, split_result_faces, history))
}

fn build_split_loop(
    expanded: &[(EdgeId, bool, Option<Curve2d>)],
    start_idx: usize,
    end_idx: usize,
    chord_edge: EdgeId,
    chord_sense: bool,
) -> Vec<(EdgeId, bool, Option<Curve2d>)> {
    let n_exp = expanded.len();
    let mut out = Vec::new();
    let mut cur = start_idx;
    while cur != end_idx {
        out.push(expanded[cur].clone());
        cur = (cur + 1) % n_exp;
    }
    out.push((chord_edge, chord_sense, None));
    out
}

fn record_imprint_history(
    snap: &SolidSnapshot,
    face: FaceId,
    chord_edge: EdgeId,
    face_map: &BTreeMap<FaceId, Vec<FaceId>>,
    edge_map: &BTreeMap<EdgeId, EdgeId>,
    split_edge_map: &BTreeMap<EdgeId, (VertexId, EdgeId, EdgeId, f64)>,
    vertex_map: &BTreeMap<VertexId, VertexId>,
) -> EvolutionHistory {
    let mut history = EvolutionHistory::new();
    for &fid in &snap.face_order {
        if let Some(results) = face_map.get(&fid) {
            history.push_face(FaceEvolution {
                source: TopoTag::from_face(0, fid),
                kind: EvolutionKind::Modified,
                results: results.clone(),
                signature: None,
            });
        }
    }
    for &eid in &snap.edge_order {
        if let Some(&(_, e_first, e_second, _)) = split_edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: TopoTag::from_edge(0, eid),
                kind: EvolutionKind::Modified,
                results: vec![e_first, e_second],
                signature: None,
            });
        } else if let Some(&new_eid) = edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: TopoTag::from_edge(0, eid),
                kind: EvolutionKind::Modified,
                results: vec![new_eid],
                signature: None,
            });
        }
    }
    history.push_edge(EdgeEvolution {
        source: TopoTag::from_face(0, face),
        kind: EvolutionKind::Generated,
        results: vec![chord_edge],
        signature: None,
    });
    for &vid in &snap.vertex_order {
        if let Some(&new_vid) = vertex_map.get(&vid) {
            history.push_vertex(VertexEvolution {
                source: TopoTag::from_vertex(0, vid),
                kind: EvolutionKind::Modified,
                results: vec![new_vid],
                signature: None,
            });
        }
    }
    for (&orig_eid, &(v_mid, _, _, _)) in split_edge_map {
        history.push_vertex(VertexEvolution {
            source: TopoTag::from_edge(0, orig_eid),
            kind: EvolutionKind::Generated,
            results: vec![v_mid],
            signature: None,
        });
    }
    history
}

fn init_solid_shells(
    model: &mut BrepModel,
    shell_count: usize,
) -> Result<(SolidId, Vec<crate::arena::ShellId>), BrepError> {
    let (new_solid, outer_shell) = model.create_solid_shell();
    let mut shell_ids = Vec::with_capacity(shell_count);
    shell_ids.push(outer_shell);
    for _ in 1..shell_count {
        shell_ids.push(model.add_void_shell(new_solid)?);
    }
    Ok((new_solid, shell_ids))
}

fn validate_tol(tol: f64, op_name: &str) -> Result<(), BrepError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "{op_name} tolerance must be finite and positive, got {tol}"
        )));
    }
    Ok(())
}

fn snapshot_solid(
    model: &BrepModel,
    checked: &CheckedSolidTopology,
) -> Result<SolidSnapshot, BrepError> {
    let mut shells: Vec<Vec<FaceRecord>> = Vec::with_capacity(checked.shell_faces.len());
    let mut face_order: Vec<FaceId> = Vec::with_capacity(checked.faces.len());

    for shell_fls in &checked.shell_faces {
        let mut face_recs = Vec::with_capacity(shell_fls.len());
        for fl in shell_fls {
            let f = model.faces.get(fl.face_id).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing face {:?}", fl.face_id))
            })?;
            let outer_loop = snapshot_coedge_list(model, &fl.outer_ces)?;
            let mut inner_loops = Vec::with_capacity(fl.inner_ces_list.len());
            for in_ces in &fl.inner_ces_list {
                inner_loops.push(snapshot_coedge_list(model, in_ces)?);
            }
            face_order.push(fl.face_id);
            face_recs.push(FaceRecord {
                id: fl.face_id,
                surface: f.surface.clone(),
                sense: f.sense,
                outer_loop,
                inner_loops,
            });
        }
        shells.push(face_recs);
    }

    let mut edges: BTreeMap<EdgeId, EdgeRecord> = BTreeMap::new();
    let mut edge_order: Vec<EdgeId> = Vec::with_capacity(checked.edges.len());
    for &eid in &checked.edges {
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        edge_order.push(eid);
        edges.insert(
            eid,
            EdgeRecord {
                start: e.start,
                end: e.end,
                curve: e.curve.clone(),
                t_range: e.t_range,
            },
        );
    }

    let mut vertices: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    let mut vertex_order: Vec<VertexId> = Vec::with_capacity(checked.vertices.len());
    for &vid in &checked.vertices {
        let pt = model.vertex_point(vid)?;
        vertex_order.push(vid);
        vertices.insert(vid, pt);
    }

    Ok(SolidSnapshot {
        shells,
        edges,
        edge_order,
        vertices,
        vertex_order,
        face_order,
    })
}

fn snapshot_coedge_list(
    model: &BrepModel,
    ces: &[crate::arena::CoEdgeId],
) -> Result<Vec<CoEdgeRecord>, BrepError> {
    let mut out = Vec::with_capacity(ces.len());
    for &ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        out.push(CoEdgeRecord {
            edge: ce.edge,
            sense: ce.sense,
            pcurve: ce.pcurve.clone(),
        });
    }
    Ok(out)
}

fn find_face_in_snap(snap: &SolidSnapshot, fid: FaceId) -> Result<&FaceRecord, BrepError> {
    for shell in &snap.shells {
        for f in shell {
            if f.id == fid {
                return Ok(f);
            }
        }
    }
    Err(BrepError::InvalidEntityId(format!(
        "face {fid:?} not found in solid snapshot"
    )))
}

fn snap_coedge_start(snap: &SolidSnapshot, ce: &CoEdgeRecord) -> Result<VertexId, BrepError> {
    let e = snap.edges.get(&ce.edge).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing edge {:?} in snapshot", ce.edge))
    })?;
    Ok(if ce.sense { e.start } else { e.end })
}

fn solve_three_planes(
    p0: ([f64; 3], [f64; 3]),
    p1: ([f64; 3], [f64; 3]),
    p2: ([f64; 3], [f64; 3]),
) -> Option<[f64; 3]> {
    let (o0, n0) = p0;
    let (o1, n1) = p1;
    let (o2, n2) = p2;
    let c0 = cross3(n1, n2);
    let c1 = cross3(n2, n0);
    let c2 = cross3(n0, n1);
    let det = dot3(n0, c0);
    if !det.is_finite() || det.abs() <= MIN_TRIPLE_DET {
        return None;
    }

    let d0 = dot3(n0, o0);
    let d1 = dot3(n1, o1);
    let d2 = dot3(n2, o2);
    let inv_det = 1.0 / det;
    let mut x = scale3(
        add3(add3(scale3(c0, d0), scale3(c1, d1)), scale3(c2, d2)),
        inv_det,
    );

    // One step of iterative refinement for full floating-point precision.
    let r0 = d0 - dot3(n0, x);
    let r1 = d1 - dot3(n1, x);
    let r2 = d2 - dot3(n2, x);
    let dx = scale3(
        add3(add3(scale3(c0, r0), scale3(c1, r1)), scale3(c2, r2)),
        inv_det,
    );
    x = add3(x, dx);
    if x[0].is_finite() && x[1].is_finite() && x[2].is_finite() {
        Some(x)
    } else {
        None
    }
}

fn solve_vertex_from_planes(
    vid: VertexId,
    incident_faces: &[FaceId],
    face_planes: &BTreeMap<FaceId, ([f64; 3], [f64; 3])>,
    tol: f64,
) -> Result<[f64; 3], BrepError> {
    let k = incident_faces.len();
    let mut planes: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(k);
    for &fid in incident_faces {
        let &plane = face_planes
            .get(&fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing plane for {fid:?}")))?;
        planes.push(plane);
    }

    let mut best_det = 0.0_f64;
    let mut best_triple: Option<(usize, usize, usize)> = None;

    for i in 0..k {
        let (_, n0) = planes[i];
        for j in (i + 1)..k {
            let (_, n1) = planes[j];
            let c = cross3(n0, n1);
            for (l, &(_, n2)) in planes.iter().enumerate().take(k).skip(j + 1) {
                let det_abs = dot3(c, n2).abs();
                if det_abs > best_det {
                    best_det = det_abs;
                    best_triple = Some((i, j, l));
                }
            }
        }
    }

    let Some((i, j, l)) = best_triple else {
        return Err(BrepError::DegenerateTopology(format!(
            "vertex {vid:?} has ill-conditioned incident planes (max |det| = {best_det})"
        )));
    };
    if best_det <= MIN_TRIPLE_DET {
        return Err(BrepError::DegenerateTopology(format!(
            "vertex {vid:?} incident planes are nearly singular (|det| = {best_det})"
        )));
    }

    let solved = solve_three_planes(planes[i], planes[j], planes[l]).ok_or_else(|| {
        BrepError::DegenerateTopology(format!("3x3 plane intersection failed at vertex {vid:?}"))
    })?;

    // If vertex has > 3 incident planes, check all remaining incident planes pass within tol * 100.
    let check_tol = tol * 100.0;
    for (idx, &(orig, norm)) in planes.iter().enumerate() {
        if idx == i || idx == j || idx == l {
            continue;
        }
        let residual = dot3(sub3(solved, orig), norm).abs();
        if residual > check_tol {
            let fid = incident_faces[idx];
            return Err(BrepError::DegenerateTopology(format!(
                "vertex {vid:?} with >3 incident planes has residual {residual} on {fid:?} (limit {check_tol})"
            )));
        }
    }

    Ok(solved)
}

fn rebuild_polyhedral_solid(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    face_surfaces: &BTreeMap<FaceId, Surface>,
    new_positions: &BTreeMap<VertexId, [f64; 3]>,
    tol: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    let (new_solid, shell_ids) = init_solid_shells(model, snap.shells.len())?;

    let mut vertex_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for &vid in &snap.vertex_order {
        let pt = *new_positions.get(&vid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing new position for vertex {vid:?}"))
        })?;
        vertex_map.insert(vid, model.add_vertex(pt)?);
    }

    let mut edge_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    for &eid in &snap.edge_order {
        let e = snap.edges.get(&eid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing edge {eid:?} in snapshot"))
        })?;
        let new_s = *vertex_map.get(&e.start).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped start vertex {:?}", e.start))
        })?;
        let new_e = *vertex_map.get(&e.end).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped end vertex {:?}", e.end))
        })?;
        let p0 = *new_positions.get(&e.start).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing position for {:?}", e.start))
        })?;
        let p1 = *new_positions.get(&e.end).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing position for {:?}", e.end))
        })?;
        let d = sub3(p1, p0);
        let len = norm3(d);
        if !len.is_finite() || len <= tol {
            return Err(BrepError::DegenerateTopology(format!(
                "rebuilt edge {eid:?} collapsed to length {len}"
            )));
        }
        let new_eid = model.add_edge(new_s, new_e, Curve::line(p0, d)?, (0.0, len));
        edge_map.insert(eid, new_eid);
    }

    let mut face_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();
    for (shell_idx, shell_faces) in snap.shells.iter().enumerate() {
        let target_shell = shell_ids[shell_idx];
        for f in shell_faces {
            let surf = face_surfaces.get(&f.id).cloned().ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing surface for face {:?}", f.id))
            })?;
            let outer = map_loop_coedges(&f.outer_loop, &edge_map)?;
            let mut inners = Vec::with_capacity(f.inner_loops.len());
            for il in &f.inner_loops {
                inners.push(map_loop_coedges(il, &edge_map)?);
            }
            let new_fid =
                model.add_face_with_loops(target_shell, surf, f.sense, &outer, &inners)?;
            face_map.insert(f.id, new_fid);
        }
    }

    let _ = model.check_manifold_and_euler(new_solid)?;

    let mut history = EvolutionHistory::new();
    for &fid in &snap.face_order {
        if let Some(&res) = face_map.get(&fid) {
            history.push_face(FaceEvolution {
                source: TopoTag::from_face(0, fid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }
    for &eid in &snap.edge_order {
        if let Some(&res) = edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: TopoTag::from_edge(0, eid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }
    for &vid in &snap.vertex_order {
        if let Some(&res) = vertex_map.get(&vid) {
            history.push_vertex(VertexEvolution {
                source: TopoTag::from_vertex(0, vid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }

    Ok((new_solid, history))
}

fn map_loop_coedges(
    orig: &[CoEdgeRecord],
    edge_map: &BTreeMap<EdgeId, EdgeId>,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let mut out = Vec::with_capacity(orig.len());
    for ce in orig {
        let new_eid = *edge_map.get(&ce.edge).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing mapped edge {:?}", ce.edge))
        })?;
        out.push((new_eid, ce.sense, None));
    }
    Ok(out)
}

fn translate_surface(surface: &Surface, delta: [f64; 3]) -> Result<Surface, BrepError> {
    match surface {
        Surface::Plane {
            origin,
            normal,
            u_axis,
            v_axis,
        } => Ok(Surface::Plane {
            origin: add3(*origin, delta),
            normal: *normal,
            u_axis: *u_axis,
            v_axis: *v_axis,
        }),
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::Cylinder {
            origin: add3(*origin, delta),
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        }),
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => Ok(Surface::Cone {
            apex: add3(*apex, delta),
            axis: *axis,
            ref_dir: *ref_dir,
            half_angle: *half_angle,
        }),
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => Ok(Surface::Sphere {
            center: add3(*center, delta),
            axis: *axis,
            ref_dir: *ref_dir,
            radius: *radius,
        }),
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => Ok(Surface::Torus {
            center: add3(*center, delta),
            axis: *axis,
            ref_dir: *ref_dir,
            major_radius: *major_radius,
            minor_radius: *minor_radius,
        }),
        Surface::Nurbs(_) => Err(BrepError::UnsupportedSurface(
            "move_faces does not support NURBS surface translation".to_string(),
        )),
    }
}

fn newell_unit_normal(pts: &[[f64; 3]], tol: f64) -> Result<[f64; 3], BrepError> {
    if pts.len() < 3 {
        return Err(BrepError::DegenerateTopology(
            "polygon requires at least 3 vertices to compute normal".to_string(),
        ));
    }
    let anchor = pts[0];
    let mut acc = [0.0, 0.0, 0.0];
    for i in 1..(pts.len() - 1) {
        let a = sub3(pts[i], anchor);
        let b = sub3(pts[i + 1], anchor);
        acc = add3(acc, cross3(a, b));
    }
    if norm3(acc) <= tol * tol {
        return Err(BrepError::DegenerateTopology(
            "sheared face collapsed to zero area".to_string(),
        ));
    }
    normalize3(acc, "sheared face normal")
}

fn expand_loop_coedges(
    orig: &[CoEdgeRecord],
    snap: &SolidSnapshot,
    edge_map: &BTreeMap<EdgeId, EdgeId>,
    split_edge_map: &BTreeMap<EdgeId, (VertexId, EdgeId, EdgeId, f64)>,
    is_planar: bool,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let mut out = Vec::with_capacity(orig.len() + 2);
    for ce in orig {
        if let Some(&(_, e_first, e_second, split_offset)) = split_edge_map.get(&ce.edge) {
            let (pc1, pc2) = if is_planar {
                (None, None)
            } else {
                let orig_range = snap
                    .edges
                    .get(&ce.edge)
                    .ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                    })?
                    .t_range;
                match &ce.pcurve {
                    Some(pcurve @ Curve2d::Line { dir, .. }) => {
                        let mid_uv = pcurve.eval(orig_range.0 + split_offset)?;
                        (
                            Some(pcurve.clone()),
                            Some(Curve2d::Line {
                                origin: mid_uv,
                                dir: *dir,
                            }),
                        )
                    }
                    _ => (None, None),
                }
            };

            if ce.sense {
                out.push((e_first, true, pc1));
                out.push((e_second, true, pc2));
            } else {
                out.push((e_second, false, pc2));
                out.push((e_first, false, pc1));
            }
        } else {
            let new_eid = *edge_map.get(&ce.edge).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing mapped edge {:?}", ce.edge))
            })?;
            let pc = if is_planar { None } else { ce.pcurve.clone() };
            out.push((new_eid, ce.sense, pc));
        }
    }
    Ok(out)
}

fn find_coedge_starting_at(
    model: &BrepModel,
    loop_coedges: &[(EdgeId, bool, Option<Curve2d>)],
    target_v: VertexId,
) -> Result<usize, BrepError> {
    for (idx, &(eid, sense, _)) in loop_coedges.iter().enumerate() {
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let start_v = if sense { e.start } else { e.end };
        if start_v == target_v {
            return Ok(idx);
        }
    }
    Err(BrepError::DegenerateTopology(format!(
        "split vertex {target_v:?} not found on expanded outer loop"
    )))
}

fn loop_signed_side<F, G>(
    model: &BrepModel,
    loop_coedges: &[(EdgeId, bool, Option<Curve2d>)],
    to_2d: &F,
    signed_dist_2d: &G,
) -> Result<f64, BrepError>
where
    F: Fn([f64; 3]) -> [f64; 2],
    G: Fn([f64; 2]) -> f64,
{
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &(eid, sense, _) in loop_coedges {
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let vid = if sense { e.start } else { e.end };
        let pt = model.vertex_point(vid)?;
        sum += signed_dist_2d(to_2d(pt));
        count += 1;
    }
    if count == 0 {
        return Ok(0.0);
    }
    Ok(sum / (count as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_top_face(model: &BrepModel, solid: SolidId) -> Result<FaceId, BrepError> {
        let shell_id = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing solid".to_string()))?
            .outer_shell;
        let shell = model
            .shells
            .get(shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing outer shell".to_string()))?;
        shell
            .faces
            .iter()
            .copied()
            .find(|&fid| {
                model.faces.get(fid).is_some_and(|f| {
                    matches!(f.surface, Surface::Plane { .. })
                        && f.face_normal_at(0.0, 0.0)[2] > 0.9
                })
            })
            .ok_or_else(|| BrepError::DegenerateTopology("missing top face".to_string()))
    }

    fn face_area(model: &BrepModel, fid: FaceId) -> Result<f64, BrepError> {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        let outer = model.loop_coedges(face.outer_loop)?;
        let mut inners = Vec::with_capacity(face.inner_loops.len());
        for &il in &face.inner_loops {
            inners.push(model.loop_coedges(il)?);
        }
        let (area, _) = model.face_area_and_volume(face, &outer, &inners)?;
        Ok(area)
    }

    #[test]
    fn tweak_faces_and_replace_face_tilted_top_matches_exact_trapezoidal_volume()
    -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0])?;
        let top_face = find_top_face(&model, box_id)?;

        // Tilted top plane: z(x) = 10 + 0.1 * x  =>  z(0) = 10, z(40) = 14.
        // Exact trapezoidal prism volume = 40 * 20 * (10 + 14) / 2 = 9600.0.
        let tilted_top = Surface::plane([0.0, 0.0, 10.0], [-0.1, 0.0, 1.0])?;
        let expected_volume = 40.0 * 20.0 * 0.5 * (10.0 + 14.0);

        let (tweaked, hist_tweak) =
            tweak_faces(&mut model, box_id, &[(top_face, tilted_top.clone())], 1e-6)?;
        let rep_tweak = model.check_manifold_and_euler(tweaked)?;
        assert_eq!(rep_tweak.vertices, 8);
        assert_eq!(rep_tweak.edges, 12);
        assert_eq!(rep_tweak.faces, 6);
        assert_eq!(rep_tweak.euler_characteristic, 2);
        assert!(
            (rep_tweak.volume - expected_volume).abs() < 1e-6,
            "tweak_faces volume got {}, expected {expected_volume}",
            rep_tweak.volume
        );
        assert_eq!(hist_tweak.faces.len(), 6);
        assert_eq!(
            hist_tweak.faces_for(TopoTag::from_face(0, top_face)).len(),
            1
        );

        let (replaced, hist_replace) =
            replace_face(&mut model, box_id, top_face, tilted_top, 1e-6)?;
        let rep_replace = model.check_manifold_and_euler(replaced)?;
        assert_eq!(rep_replace.euler_characteristic, 2);
        assert!(
            (rep_replace.volume - expected_volume).abs() < 1e-6,
            "replace_face volume got {}, expected {expected_volume}",
            rep_replace.volume
        );
        assert_eq!(hist_replace.faces.len(), 6);

        // Non-planar solid cleanly returns UnsupportedSurface instead of panicking.
        let cyl = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5.0, 10.0)?;
        let cyl_top = find_top_face(&model, cyl)?;
        let shifted = Surface::plane([0.0, 0.0, 12.0], [0.0, 0.0, 1.0])?;
        let err = tweak_faces(&mut model, cyl, &[(cyl_top, shifted)], 1e-6);
        assert!(matches!(err, Err(BrepError::UnsupportedSurface(_))));

        Ok(())
    }

    #[test]
    fn move_faces_tangential_shear_preserves_exact_volume_and_euler() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0])?;
        let top_face = find_top_face(&model, box_id)?;

        let (sheared, history) =
            move_faces(&mut model, box_id, &[top_face], [5.0, 0.0, 0.0], 1e-6)?;
        let rep = model.check_manifold_and_euler(sheared)?;
        assert_eq!(rep.vertices, 8);
        assert_eq!(rep.edges, 12);
        assert_eq!(rep.faces, 6);
        assert_eq!(rep.euler_characteristic, 2);
        assert!(
            (rep.volume - 8000.0).abs() < 1e-6,
            "tangential shear volume got {}, expected 8000.0",
            rep.volume
        );
        assert_eq!(history.faces.len(), 6);

        // Confirm the top face vertices actually shifted to x = 45.0.
        let checked_sheared = model.check_solid_topology(sheared)?;
        let mut max_x = f64::NEG_INFINITY;
        for &vid in &checked_sheared.vertices {
            max_x = max_x.max(model.vertex_point(vid)?[0]);
        }
        assert!(
            (max_x - 45.0).abs() < 1e-9,
            "expected sheared top max_x == 45.0, got {max_x}"
        );

        // Normal move delegates to tweak_faces and scales prism height to 12.0.
        let (raised, _) = move_faces(&mut model, box_id, &[top_face], [0.0, 0.0, 2.0], 1e-6)?;
        let rep_raised = model.check_manifold_and_euler(raised)?;
        assert_eq!(rep_raised.euler_characteristic, 2);
        assert!((rep_raised.volume - 9600.0).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn imprint_segment_on_face_splits_top_face_preserving_volume_area_and_euler()
    -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0])?;
        let top_face = find_top_face(&model, box_id)?;
        let orig_top_area = face_area(&model, top_face)?;
        assert!((orig_top_area - 800.0).abs() < 1e-9);

        let (imprinted, split_faces, history) = imprint_segment_on_face(
            &mut model,
            box_id,
            top_face,
            [20.0, 0.0, 10.0],
            [20.0, 20.0, 10.0],
            1e-6,
        )?;
        assert_eq!(split_faces.len(), 2);

        let rep = model.check_manifold_and_euler(imprinted)?;
        assert_eq!(rep.vertices, 10);
        assert_eq!(rep.edges, 15);
        assert_eq!(rep.faces, 7);
        assert_eq!(rep.euler_characteristic, 2);
        assert!(
            (rep.volume - 8000.0).abs() < 1e-6,
            "imprinted solid volume got {}, expected 8000.0",
            rep.volume
        );

        let area_a = face_area(&model, split_faces[0])?;
        let area_b = face_area(&model, split_faces[1])?;
        assert!(
            (area_a - 400.0).abs() < 1e-6,
            "face_a area got {area_a}, expected 400.0"
        );
        assert!(
            (area_b - 400.0).abs() < 1e-6,
            "face_b area got {area_b}, expected 400.0"
        );
        assert!((area_a + area_b - orig_top_area).abs() < 1e-6);

        let top_ev = history.faces_for(TopoTag::from_face(0, top_face));
        assert_eq!(top_ev.len(), 1);
        assert_eq!(top_ev[0].results, split_faces);

        Ok(())
    }
}
