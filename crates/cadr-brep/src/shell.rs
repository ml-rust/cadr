//! Solid shelling (hollowing / thin-walling) and uniform solid face offsetting.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use crate::arena::{EdgeId, FaceId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, TopoTag, VertexEvolution,
};
use crate::ssi::{ParameterDomain2d, SsiBranch, intersect_surfaces_bounded};
use crate::surface::{
    Curve, Curve2d, LinePlaneIntersection, Surface, add3, cross3, dot3, intersect_line_plane,
    norm3, normalize3, scale3, sub3,
};
use crate::topology::BrepModel;
use crate::trim::face_uv_loops_unwrapped;

/// Join style used where adjacent offset surfaces meet in shelling and solid offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShellJoinType {
    /// Extend and intersect adjacent offset surfaces directly to form sharp edges and corners.
    #[default]
    Intersection,
    /// Intersect adjacent offset surfaces and reject corners exceeding `mitre_limit * |thickness|`.
    Mitre,
}

/// Configuration for [`shell_solid`] and solid offset operations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellOffsetConfig {
    /// Geometric surface intersection and vertex fitting tolerance (positive, finite).
    pub tolerance: f64,
    /// Join style at edges and vertices where adjacent offset surfaces meet.
    pub join: ShellJoinType,
    /// Maximum allowed corner shift ratio (`||v_new - v_old|| / |thickness|`) when
    /// `join == ShellJoinType::Mitre`.
    pub mitre_limit: f64,
}

impl Default for ShellOffsetConfig {
    fn default() -> Self {
        Self {
            tolerance: 1e-7,
            join: ShellJoinType::Intersection,
            mitre_limit: 10.0,
        }
    }
}

/// Offsets every face of `solid` along its outward normal by `distance` (positive outward,
/// negative inward) and returns the resulting manifold solid and its [`EvolutionHistory`].
pub fn offset_solid(
    model: &mut BrepModel,
    solid: SolidId,
    distance: f64,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if !distance.is_finite() {
        return Err(BrepError::DegenerateTopology(format!(
            "offset_solid distance must be finite, got {distance}"
        )));
    }
    let config = ShellOffsetConfig::default();
    let (outer_snap, inner_snaps) = snapshot_solid_shells(model, solid)?;
    let empty_open: BTreeSet<FaceId> = BTreeSet::new();

    let (new_solid, outer_shell) = model.create_solid_shell();
    let mut history = EvolutionHistory::new();

    if distance == 0.0 {
        let built = clone_shell_subset(model, &outer_snap, outer_shell, &empty_open, false)?;
        append_offset_history(&mut history, &outer_snap, &built);
        for inner_snap in &inner_snaps {
            let void_shell = model.add_void_shell(new_solid)?;
            let inner_built =
                clone_shell_subset(model, inner_snap, void_shell, &empty_open, false)?;
            append_offset_history(&mut history, inner_snap, &inner_built);
        }
        let _ = model.check_manifold_and_euler(new_solid)?;
        return Ok((new_solid, history));
    }

    let offset_geom = solve_offset_geometry(&outer_snap, distance, &empty_open, &config)?;
    let built = insert_offset_shell_subset(
        model,
        &outer_snap,
        &offset_geom,
        outer_shell,
        &empty_open,
        false,
    )?;
    append_offset_history(&mut history, &outer_snap, &built);

    for inner_snap in &inner_snaps {
        let inner_geom = solve_offset_geometry(inner_snap, distance, &empty_open, &config)?;
        let void_shell = model.add_void_shell(new_solid)?;
        let inner_built = insert_offset_shell_subset(
            model,
            inner_snap,
            &inner_geom,
            void_shell,
            &empty_open,
            false,
        )?;
        append_offset_history(&mut history, inner_snap, &inner_built);
    }

    let _ = model.check_manifold_and_euler(new_solid)?;
    Ok((new_solid, history))
}

/// Shells `solid` into a thin-walled solid of wall `thickness` (positive inward, negative
/// outward), optionally opening the faces listed in `open_faces`.
///
/// - When `open_faces` is empty, produces a closed hollow solid with 2 shells (`outer_shell` +
///   1 void shell via [`BrepModel::add_void_shell`]).
/// - When `open_faces` is non-empty, removes those faces as openings, builds rim faces linking
///   outer and inner boundaries, and produces a single-shell manifold solid.
pub fn shell_solid(
    model: &mut BrepModel,
    solid: SolidId,
    thickness: f64,
    open_faces: &[FaceId],
    config: &ShellOffsetConfig,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    validate_config(config)?;
    if !thickness.is_finite() || thickness == 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "shell_solid thickness must be finite and non-zero, got {thickness}"
        )));
    }

    let (snap, inner_snaps) = snapshot_solid_shells(model, solid)?;
    let mut open_set = BTreeSet::new();
    for &fid in open_faces {
        if !snap.faces.contains_key(&fid) {
            return Err(BrepError::InvalidEntityId(format!(
                "open face {fid:?} does not belong to outer shell of solid {solid:?}"
            )));
        }
        open_set.insert(fid);
    }
    if open_set.len() >= snap.faces.len() {
        return Err(BrepError::DegenerateTopology(
            "shell_solid cannot open every face of the solid".to_string(),
        ));
    }

    // Positive thickness offsets inward (-thickness); negative thickness offsets outward (+|thickness|).
    let inward = thickness > 0.0;
    let signed_dist = -thickness;
    let offset_geom = solve_offset_geometry(&snap, signed_dist, &open_set, config)?;

    let (new_solid, outer_shell) = model.create_solid_shell();

    let mut history = if open_set.is_empty() {
        let void_shell = model.add_void_shell(new_solid)?;
        let (outer_built, inner_built) = if inward {
            let outer = clone_shell_subset(model, &snap, outer_shell, &open_set, false)?;
            let inner = insert_offset_shell_subset(
                model,
                &snap,
                &offset_geom,
                void_shell,
                &open_set,
                true,
            )?;
            (outer, inner)
        } else {
            let outer = insert_offset_shell_subset(
                model,
                &snap,
                &offset_geom,
                outer_shell,
                &open_set,
                false,
            )?;
            let inner = clone_shell_subset(model, &snap, void_shell, &open_set, true)?;
            (outer, inner)
        };
        build_shell_history(&snap, &outer_built, &inner_built, &BTreeMap::new())
    } else {
        // Open-face single-shell solid: retained outer faces + flipped inner offset faces + rim faces.
        let (outer_built, inner_built) = if inward {
            let outer = clone_shell_subset(model, &snap, outer_shell, &open_set, false)?;
            let inner = insert_offset_shell_subset(
                model,
                &snap,
                &offset_geom,
                outer_shell,
                &open_set,
                true,
            )?;
            (outer, inner)
        } else {
            let outer = insert_offset_shell_subset(
                model,
                &snap,
                &offset_geom,
                outer_shell,
                &open_set,
                false,
            )?;
            let inner = clone_shell_subset(model, &snap, outer_shell, &open_set, true)?;
            (outer, inner)
        };

        let mut bridge_edges: BTreeMap<(EdgeId, VertexId), EdgeId> = BTreeMap::new();
        let mut rim_faces: BTreeMap<FaceId, Vec<FaceId>> = BTreeMap::new();

        for &open_fid in &open_set {
            let f_snap = &snap.faces[&open_fid];
            let has_open_open = f_snap
                .outer_loop
                .iter()
                .any(|ce| is_open_open_edge(&snap, ce.edge, &open_set));

            if !has_open_open {
                let outer_loop = build_loop_coedges_from_map(
                    &f_snap.outer_loop,
                    &outer_built.edge_map,
                    &outer_built.pcurve_map,
                    open_fid,
                    false,
                )?;
                let inner_hole = build_loop_coedges_from_map(
                    &f_snap.outer_loop,
                    &inner_built.edge_map,
                    &inner_built.pcurve_map,
                    open_fid,
                    true,
                )?;
                let mut inner_loops = vec![inner_hole];
                for orig_inner in &f_snap.inner_loops {
                    inner_loops.push(build_loop_coedges_from_map(
                        orig_inner,
                        &outer_built.edge_map,
                        &outer_built.pcurve_map,
                        open_fid,
                        false,
                    )?);
                }
                let rim_fid = model.add_face_with_loops(
                    outer_shell,
                    f_snap.surface.clone(),
                    f_snap.sense,
                    &outer_loop,
                    &inner_loops,
                )?;
                rim_faces.entry(open_fid).or_default().push(rim_fid);
            } else {
                let chains = split_retained_chains(&snap, &f_snap.outer_loop, &open_set);
                for (prev_open_edge, chain, next_open_edge) in chains {
                    let v_start = coedge_start_vertex(&snap, &chain[0]);
                    let v_end = coedge_end_vertex(&snap, &chain[chain.len() - 1]);
                    let bridge_end = get_or_create_bridge_edge(
                        model,
                        &snap,
                        next_open_edge,
                        v_end,
                        &outer_built,
                        &inner_built,
                        config,
                        &mut bridge_edges,
                    )?;
                    let bridge_start = get_or_create_bridge_edge(
                        model,
                        &snap,
                        prev_open_edge,
                        v_start,
                        &outer_built,
                        &inner_built,
                        config,
                        &mut bridge_edges,
                    )?;

                    let mut rim_loop = build_loop_coedges_from_map(
                        &chain,
                        &outer_built.edge_map,
                        &outer_built.pcurve_map,
                        open_fid,
                        false,
                    )?;
                    rim_loop.push((bridge_end, true, None));
                    let inner_chain = build_loop_coedges_from_map(
                        &chain,
                        &inner_built.edge_map,
                        &inner_built.pcurve_map,
                        open_fid,
                        true,
                    )?;
                    rim_loop.extend(inner_chain);
                    rim_loop.push((bridge_start, false, None));

                    let rim_fid = model.add_face_with_loops(
                        outer_shell,
                        f_snap.surface.clone(),
                        f_snap.sense,
                        &rim_loop,
                        &[],
                    )?;
                    rim_faces.entry(open_fid).or_default().push(rim_fid);
                }
            }
        }

        build_shell_history(&snap, &outer_built, &inner_built, &rim_faces)
    };

    // Preserve any existing inner cavity shells from the multi-shell input solid.
    let empty_skip = BTreeSet::new();
    for inner_snap in &inner_snaps {
        let void_shell = model.add_void_shell(new_solid)?;
        let cloned_inner = clone_shell_subset(model, inner_snap, void_shell, &empty_skip, false)?;
        append_offset_history(&mut history, inner_snap, &cloned_inner);
    }

    let _ = model.check_manifold_and_euler(new_solid)?;
    Ok((new_solid, history))
}

fn validate_config(config: &ShellOffsetConfig) -> Result<(), BrepError> {
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "ShellOffsetConfig::tolerance must be finite and positive, got {}",
            config.tolerance
        )));
    }
    if !config.mitre_limit.is_finite() || config.mitre_limit < 1.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "ShellOffsetConfig::mitre_limit must be finite and >= 1.0, got {}",
            config.mitre_limit
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Immutable topology snapshot of the input solid
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CoEdgeSnap {
    edge: EdgeId,
    sense: bool,
    pcurve: Option<Curve2d>,
}

#[derive(Debug, Clone)]
struct FaceSnap {
    surface: Surface,
    sense: bool,
    outer_loop: Vec<CoEdgeSnap>,
    inner_loops: Vec<Vec<CoEdgeSnap>>,
    uv_dom: Option<ParameterDomain2d>,
}

#[derive(Debug, Clone)]
struct EdgeSnap {
    id: EdgeId,
    start: VertexId,
    end: VertexId,
    curve: Curve,
    t_range: (f64, f64),
    incident_faces: Vec<FaceId>,
    is_seam: bool,
}

#[derive(Debug, Clone)]
struct VertexSnap {
    id: VertexId,
    point: [f64; 3],
    incident_faces: Vec<FaceId>,
    incident_edges: Vec<EdgeId>,
}

#[derive(Debug, Clone)]
struct SolidSnapshot {
    face_order: Vec<FaceId>,
    edge_order: Vec<EdgeId>,
    vertex_order: Vec<VertexId>,
    faces: BTreeMap<FaceId, FaceSnap>,
    edges: BTreeMap<EdgeId, EdgeSnap>,
    vertices: BTreeMap<VertexId, VertexSnap>,
}

fn snapshot_solid_shells(
    model: &BrepModel,
    solid_id: SolidId,
) -> Result<(SolidSnapshot, Vec<SolidSnapshot>), BrepError> {
    let _ = model.check_manifold_and_euler(solid_id)?;
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
    let outer_shell_id = solid.outer_shell;
    let inner_shell_ids = solid.inner_shells.clone();

    let outer = snapshot_shell(model, outer_shell_id)?;
    let mut inners = Vec::with_capacity(inner_shell_ids.len());
    for sh_id in inner_shell_ids {
        inners.push(snapshot_shell(model, sh_id)?);
    }
    Ok((outer, inners))
}

fn snapshot_shell(model: &BrepModel, shell_id: ShellId) -> Result<SolidSnapshot, BrepError> {
    let sh = model
        .shells
        .get(shell_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {shell_id:?}")))?;

    let mut face_order = Vec::with_capacity(sh.faces.len());
    let mut faces = BTreeMap::new();
    let mut edge_faces: BTreeMap<EdgeId, Vec<FaceId>> = BTreeMap::new();
    let mut edge_order = Vec::new();
    let mut seen_edges = BTreeSet::new();
    let mut vertex_order = Vec::new();
    let mut seen_vertices = BTreeSet::new();
    let mut vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>> = BTreeMap::new();

    for &fid in &sh.faces {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        face_order.push(fid);

        let uv_dom = if matches!(face.surface, Surface::Nurbs(_)) {
            face_uv_loops_unwrapped(model, fid)
                .ok()
                .map(|(_, dom, _)| dom)
        } else {
            None
        };

        let mut read_loop = |lid| -> Result<Vec<CoEdgeSnap>, BrepError> {
            let ces = model.loop_coedges(lid)?;
            let mut out = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let e = model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                edge_faces.entry(ce.edge).or_default().push(fid);
                if seen_edges.insert(ce.edge) {
                    edge_order.push(ce.edge);
                }
                for vid in [e.start, e.end] {
                    if seen_vertices.insert(vid) {
                        vertex_order.push(vid);
                    }
                    vertex_faces.entry(vid).or_default().insert(fid);
                    vertex_edges.entry(vid).or_default().insert(ce.edge);
                }
                out.push(CoEdgeSnap {
                    edge: ce.edge,
                    sense: ce.sense,
                    pcurve: ce.pcurve.clone(),
                });
            }
            Ok(out)
        };

        let outer_loop = read_loop(face.outer_loop)?;
        let mut inner_loops = Vec::with_capacity(face.inner_loops.len());
        for &il in &face.inner_loops {
            inner_loops.push(read_loop(il)?);
        }

        faces.insert(
            fid,
            FaceSnap {
                surface: face.surface.clone(),
                sense: face.sense,
                outer_loop,
                inner_loops,
                uv_dom,
            },
        );
    }

    let mut edges = BTreeMap::new();
    for &eid in &edge_order {
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let inc = edge_faces.remove(&eid).unwrap_or_default();
        let is_seam = inc.len() == 2 && inc[0] == inc[1];
        let mut uniq_faces = inc;
        if is_seam {
            uniq_faces.truncate(1);
        }
        edges.insert(
            eid,
            EdgeSnap {
                id: eid,
                start: e.start,
                end: e.end,
                curve: e.curve.clone(),
                t_range: e.t_range,
                incident_faces: uniq_faces,
                is_seam,
            },
        );
    }

    let mut vertices = BTreeMap::new();
    for &vid in &vertex_order {
        let point = model.vertex_point(vid)?;
        let inc_f: Vec<FaceId> = vertex_faces
            .remove(&vid)
            .unwrap_or_default()
            .into_iter()
            .collect();
        let inc_e: Vec<EdgeId> = vertex_edges
            .remove(&vid)
            .unwrap_or_default()
            .into_iter()
            .collect();
        vertices.insert(
            vid,
            VertexSnap {
                id: vid,
                point,
                incident_faces: inc_f,
                incident_edges: inc_e,
            },
        );
    }

    Ok(SolidSnapshot {
        face_order,
        edge_order,
        vertex_order,
        faces,
        edges,
        vertices,
    })
}

// ---------------------------------------------------------------------------
// Offset geometry solver (surfaces, edges, vertices, pcurves)
// ---------------------------------------------------------------------------

struct SolvedEdge {
    curve: Curve,
    t_range: (f64, f64),
    pcurve_hints: BTreeMap<FaceId, Curve2d>,
}

struct OffsetGeometry {
    surfaces: BTreeMap<FaceId, Surface>,
    vertices: BTreeMap<VertexId, [f64; 3]>,
    edges: BTreeMap<EdgeId, SolvedEdge>,
}

fn solve_offset_geometry(
    snap: &SolidSnapshot,
    signed_dist: f64,
    open_set: &BTreeSet<FaceId>,
    config: &ShellOffsetConfig,
) -> Result<OffsetGeometry, BrepError> {
    let mut surfaces: BTreeMap<FaceId, Surface> = BTreeMap::new();
    for &fid in &snap.face_order {
        let f = &snap.faces[&fid];
        let surf = if open_set.contains(&fid) {
            f.surface.clone()
        } else {
            let sd = if f.sense { signed_dist } else { -signed_dist };
            f.surface.offset(sd)?
        };
        surfaces.insert(fid, surf);
    }

    // 1. Solve raw offset curves for every edge incident to at least one non-open face.
    let mut raw_edges: BTreeMap<EdgeId, (Curve, BTreeMap<FaceId, Curve2d>)> = BTreeMap::new();
    for &eid in &snap.edge_order {
        if is_open_open_edge(snap, eid, open_set) {
            continue;
        }
        let e = &snap.edges[&eid];
        let (curve, hints) =
            solve_offset_edge_curve(snap, e, &surfaces, signed_dist, open_set, config)?;
        raw_edges.insert(eid, (curve, hints));
    }

    // 2. Solve offset vertex coordinates for vertices incident to at least one non-open face.
    let mut vertices: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for &vid in &snap.vertex_order {
        let v = &snap.vertices[&vid];
        if v.incident_faces.iter().all(|fid| open_set.contains(fid)) {
            continue;
        }
        let pt = solve_offset_vertex(
            snap,
            v,
            &surfaces,
            &raw_edges,
            signed_dist,
            open_set,
            config,
        )?;
        if config.join == ShellJoinType::Mitre {
            let shift = norm3(sub3(pt, v.point));
            let max_shift = config.mitre_limit * signed_dist.abs() + config.tolerance;
            if shift > max_shift {
                return Err(BrepError::DegenerateTopology(format!(
                    "offset corner shift {shift:.3e} exceeds mitre limit {max_shift:.3e} at {vid:?}"
                )));
            }
        }
        vertices.insert(vid, pt);
    }

    // 3. Trim every offset edge curve to its solved start/end vertices and orient forward.
    let mut edges: BTreeMap<EdgeId, SolvedEdge> = BTreeMap::new();
    for &eid in &snap.edge_order {
        if is_open_open_edge(snap, eid, open_set) {
            continue;
        }
        let e = &snap.edges[&eid];
        let (raw_curve, hints) = raw_edges.remove(&eid).ok_or_else(|| {
            BrepError::DegenerateTopology(format!("missing solved raw curve for {eid:?}"))
        })?;
        let p0 = vertices[&e.start];
        let p1 = vertices[&e.end];
        let (curve, t_range) = trim_and_orient_offset_curve(e, raw_curve, p0, p1, config)?;
        edges.insert(
            eid,
            SolvedEdge {
                curve,
                t_range,
                pcurve_hints: hints,
            },
        );
    }

    Ok(OffsetGeometry {
        surfaces,
        vertices,
        edges,
    })
}

fn face_outward_normal_at(face: &FaceSnap, point: [f64; 3]) -> Result<[f64; 3], BrepError> {
    let (u, v) = face.surface.uv_project(point)?;
    let n = face.surface.try_normal(u, v)?;
    Ok(if face.sense { n } else { scale3(n, -1.0) })
}

fn solve_offset_edge_curve(
    snap: &SolidSnapshot,
    e: &EdgeSnap,
    surfaces: &BTreeMap<FaceId, Surface>,
    signed_dist: f64,
    open_set: &BTreeSet<FaceId>,
    config: &ShellOffsetConfig,
) -> Result<(Curve, BTreeMap<FaceId, Curve2d>), BrepError> {
    if e.is_seam {
        let fid = e.incident_faces[0];
        let f = &snap.faces[&fid];
        let s_new = &surfaces[&fid];
        let c = solve_seam_offset_curve(f, e, s_new)?;
        return Ok((c, BTreeMap::new()));
    }

    if e.incident_faces.len() != 2 {
        return Err(BrepError::NonManifoldEdge(format!(
            "edge {:?} has {} distinct incident faces",
            e.id,
            e.incident_faces.len()
        )));
    }
    let fa = e.incident_faces[0];
    let fb = e.incident_faces[1];
    let sa = &surfaces[&fa];
    let sb = &surfaces[&fb];

    let t_mid = 0.5 * (e.t_range.0 + e.t_range.1);
    let p_mid = e.curve.try_eval(t_mid)?;
    let p_hint = estimate_offset_edge_point(
        &snap.faces[&fa],
        &snap.faces[&fb],
        p_mid,
        if open_set.contains(&fa) {
            0.0
        } else {
            signed_dist
        },
        if open_set.contains(&fb) {
            0.0
        } else {
            signed_dist
        },
    );

    let dom_a = if matches!(sa, Surface::Nurbs(_)) {
        snap.faces[&fa].uv_dom
    } else {
        None
    };
    let dom_b = if matches!(sb, Surface::Nurbs(_)) {
        snap.faces[&fb].uv_dom
    } else {
        None
    };

    let branches = intersect_surfaces_bounded(sa, dom_a, sb, dom_b, config.tolerance)?;
    let mut best: Option<(f64, Curve, Option<Curve2d>, Option<Curve2d>)> = None;
    for branch in branches {
        if let SsiBranch::Curve3d {
            curve,
            pcurve1,
            pcurve2,
            ..
        } = branch
        {
            let d = curve_dist_to_point(&curve, p_hint);
            if best.as_ref().is_none_or(|b| d < b.0) {
                best = Some((d, curve, pcurve1, pcurve2));
            }
        }
    }

    let Some((_, curve, pc1, pc2)) = best else {
        return Err(BrepError::DegenerateTopology(format!(
            "offset surfaces for faces {fa:?} and {fb:?} do not intersect along {:?}",
            e.id
        )));
    };

    let mut hints = BTreeMap::new();
    if let Some(pc) = pc1 {
        hints.insert(fa, pc);
    }
    if let Some(pc) = pc2 {
        hints.insert(fb, pc);
    }
    Ok((curve, hints))
}

fn solve_seam_offset_curve(
    face: &FaceSnap,
    e: &EdgeSnap,
    s_new: &Surface,
) -> Result<Curve, BrepError> {
    match s_new {
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => match &e.curve {
            Curve::Circle {
                axis: c_axis,
                ref_dir: c_ref,
                ..
            } => Curve::circle(*center, *c_axis, Some(*c_ref), *radius),
            _ => {
                let c_axis = scale3(cross3(*axis, *ref_dir), -1.0);
                Curve::circle(*center, c_axis, Some(*ref_dir), *radius)
            }
        },
        Surface::Cylinder { axis, .. } => {
            let p_mid = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
            let (u_seam, v_mid) = face.surface.uv_project(p_mid)?;
            let new_pt = s_new.try_eval(u_seam, v_mid)?;
            let dir = match &e.curve {
                Curve::Line { dir, .. } => *dir,
                _ => *axis,
            };
            Curve::line(new_pt, dir)
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let p_mid = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
            let (u_seam, _) = face.surface.uv_project(p_mid)?;
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u_seam.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            let (sa, ca) = half_angle.sin_cos();
            let dir = add3(scale3(*axis, ca), scale3(radial, sa));
            Curve::line(*apex, dir)
        }
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => {
            let p_mid = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
            let (u_mid, v_mid) = face.surface.uv_project(p_mid)?;
            let p0 = e.curve.try_eval(e.t_range.0)?;
            let (u0, v0) = face.surface.uv_project(p0)?;
            if (u_mid - u0).abs() < (v_mid - v0).abs() {
                // Constant u meridian circle.
                let v_dir = cross3(*axis, *ref_dir);
                let (su, cu) = u0.sin_cos();
                let rad = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
                let c_center = add3(*center, scale3(rad, *major_radius));
                let c_axis = cross3(*axis, rad);
                Curve::circle(c_center, c_axis, Some(rad), *minor_radius)
            } else {
                // Constant v parallel circle.
                let (sv, cv) = v0.sin_cos();
                let c_center = add3(*center, scale3(*axis, *minor_radius * sv));
                let r = (*major_radius + *minor_radius * cv).abs();
                Curve::circle(c_center, *axis, Some(*ref_dir), r)
            }
        }
        Surface::Nurbs(ns) => {
            let p0 = e.curve.try_eval(e.t_range.0)?;
            let p1 = e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))?;
            let (u0, v0) = face.surface.uv_project(p0)?;
            let (u1, v1) = face.surface.uv_project(p1)?;
            let (nu0, nu1) = ns.domain_u();
            let (nv0, nv1) = ns.domain_v();
            if (u1 - u0).abs() < (v1 - v0).abs() {
                let u_iso = if (u0 - nu0).abs() < (u0 - nu1).abs() {
                    nu0
                } else {
                    nu1
                };
                Ok(Curve::Nurbs(ns.isocurve_u(u_iso)?))
            } else {
                let v_iso = if (v0 - nv0).abs() < (v0 - nv1).abs() {
                    nv0
                } else {
                    nv1
                };
                Ok(Curve::Nurbs(ns.isocurve_v(v_iso)?))
            }
        }
        Surface::Plane { .. } => Err(BrepError::DegenerateTopology(format!(
            "unexpected seam edge {:?} on planar face",
            e.id
        ))),
    }
}

fn estimate_offset_edge_point(
    fa: &FaceSnap,
    fb: &FaceSnap,
    p_mid: [f64; 3],
    da: f64,
    db: f64,
) -> [f64; 3] {
    let Ok(na) = face_outward_normal_at(fa, p_mid) else {
        return p_mid;
    };
    let Ok(nb) = face_outward_normal_at(fb, p_mid) else {
        return p_mid;
    };
    let dot_ab = dot3(na, nb);
    let det = 1.0 - dot_ab * dot_ab;
    if det.abs() > 1e-8 {
        let ca = (da - dot_ab * db) / det;
        let cb = (db - dot_ab * da) / det;
        add3(p_mid, add3(scale3(na, ca), scale3(nb, cb)))
    } else {
        add3(p_mid, scale3(add3(scale3(na, da), scale3(nb, db)), 0.5))
    }
}

fn curve_dist_to_point(curve: &Curve, pt: [f64; 3]) -> f64 {
    match curve {
        Curve::Line { origin, dir } => {
            let t = dot3(sub3(pt, *origin), *dir);
            let q = add3(*origin, scale3(*dir, t));
            norm3(sub3(pt, q))
        }
        Curve::Circle {
            center,
            axis,
            radius,
            ..
        } => {
            let d = sub3(pt, *center);
            let h = dot3(d, *axis);
            let rad = sub3(d, scale3(*axis, h));
            let rho = norm3(rad);
            h.hypot(rho - *radius)
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let mut best = f64::INFINITY;
            for k in 0..32 {
                let th = TAU * ((k as f64) / 32.0);
                let q = add3(
                    *center,
                    add3(
                        scale3(*major_dir, *major_radius * th.cos()),
                        scale3(minor_dir, *minor_radius * th.sin()),
                    ),
                );
                best = best.min(norm3(sub3(pt, q)));
            }
            best
        }
        Curve::Nurbs(nc) => match nc.project_point(pt, 1e-10) {
            Ok((_, _, dist)) => dist,
            Err(_) => f64::INFINITY,
        },
    }
}

fn solve_offset_vertex(
    snap: &SolidSnapshot,
    v: &VertexSnap,
    surfaces: &BTreeMap<FaceId, Surface>,
    raw_edges: &BTreeMap<EdgeId, (Curve, BTreeMap<FaceId, Curve2d>)>,
    signed_dist: f64,
    open_set: &BTreeSet<FaceId>,
    config: &ShellOffsetConfig,
) -> Result<[f64; 3], BrepError> {
    if v.incident_faces.is_empty() {
        return Err(BrepError::DegenerateTopology(format!(
            "vertex {:?} has no incident faces",
            v.id
        )));
    }

    // V1: Single incident face (e.g. sphere pole or torus seam vertex).
    if v.incident_faces.len() == 1 {
        let fid = v.incident_faces[0];
        let orig_f = &snap.faces[&fid];
        let s_new = &surfaces[&fid];
        let (u, vv) = orig_f.surface.uv_project(v.point)?;
        return s_new.try_eval(u, vv);
    }

    // V2: Two incident faces (e.g. cylinder seam vertex or cone apex).
    if v.incident_faces.len() == 2 {
        let f0 = v.incident_faces[0];
        let f1 = v.incident_faces[1];
        // Prefer exact intersection of a seam line with a planar cap.
        for &eid in &v.incident_edges {
            if snap.edges[&eid].is_seam
                && let Some((seam_c, _)) = raw_edges.get(&eid)
            {
                let seam_face = snap.edges[&eid].incident_faces[0];
                let other_face = if seam_face == f0 { f1 } else { f0 };
                let other_surf = &surfaces[&other_face];
                if matches!(seam_c, Curve::Line { .. })
                    && matches!(other_surf, Surface::Plane { .. })
                    && let LinePlaneIntersection::Point { point, .. } =
                        intersect_line_plane(seam_c, other_surf)?
                {
                    return Ok(point);
                }
            }
        }
        // General 2-face fallback: evaluate seam curve at parameter closest to non-seam curve.
        let p_hint = estimate_offset_edge_point(
            &snap.faces[&f0],
            &snap.faces[&f1],
            v.point,
            if open_set.contains(&f0) {
                0.0
            } else {
                signed_dist
            },
            if open_set.contains(&f1) {
                0.0
            } else {
                signed_dist
            },
        );
        if let Some(&non_seam_e) = v
            .incident_edges
            .iter()
            .find(|&&eid| !snap.edges[&eid].is_seam && raw_edges.contains_key(&eid))
            && let Some((c_int, _)) = raw_edges.get(&non_seam_e)
            && let Some(&seam_e) = v
                .incident_edges
                .iter()
                .find(|&&eid| snap.edges[&eid].is_seam && raw_edges.contains_key(&eid))
            && let Some((c_seam, _)) = raw_edges.get(&seam_e)
        {
            return intersect_two_curves_near(c_int, c_seam, p_hint, config.tolerance);
        }
        return project_onto_two_surfaces(&surfaces[&f0], &surfaces[&f1], p_hint, config.tolerance);
    }

    // V3: 3+ incident faces — pick the best-conditioned triple of faces.
    let mut best_triple: Option<(f64, FaceId, FaceId, FaceId)> = None;
    let nf = v.incident_faces.len();
    let mut normals: Vec<(FaceId, [f64; 3])> = Vec::with_capacity(nf);
    for &fid in &v.incident_faces {
        if let Ok(n) = face_outward_normal_at(&snap.faces[&fid], v.point) {
            normals.push((fid, n));
        }
    }
    for i in 0..normals.len() {
        for j in (i + 1)..normals.len() {
            for k in (j + 1)..normals.len() {
                let vol = dot3(normals[i].1, cross3(normals[j].1, normals[k].1)).abs();
                if best_triple.as_ref().is_none_or(|b| vol > b.0) {
                    best_triple = Some((vol, normals[i].0, normals[j].0, normals[k].0));
                }
            }
        }
    }
    let Some((det_n, f1, f2, f3)) = best_triple else {
        return Err(BrepError::DegenerateTopology(format!(
            "failed to find 3 valid incident face normals at {:?}",
            v.id
        )));
    };
    if det_n <= 1e-10 {
        return Err(BrepError::DegenerateTopology(format!(
            "coplanar or tangent incident faces at {:?} (|det| = {det_n:.3e})",
            v.id
        )));
    }

    let s1 = &surfaces[&f1];
    let s2 = &surfaces[&f2];
    let s3 = &surfaces[&f3];

    // Exact closed-form 3-plane intersection.
    if let (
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
        Surface::Plane {
            origin: o3,
            normal: n3,
            ..
        },
    ) = (s1, s2, s3)
    {
        let rhs = [dot3(*n1, *o1), dot3(*n2, *o2), dot3(*n3, *o3)];
        let mat = [*n1, *n2, *n3];
        if let Some(sol) = solve_3x3(mat, rhs) {
            return Ok(sol);
        }
    }

    // General 3-surface Newton solver initialized at the linearized plane-offset estimate.
    let mut x = v.point;
    let d_for = |fid: FaceId| -> f64 {
        if open_set.contains(&fid) {
            0.0
        } else {
            signed_dist
        }
    };
    if let (Ok(n1), Ok(n2), Ok(n3)) = (
        face_outward_normal_at(&snap.faces[&f1], v.point),
        face_outward_normal_at(&snap.faces[&f2], v.point),
        face_outward_normal_at(&snap.faces[&f3], v.point),
    ) && let Some(delta) = solve_3x3([n1, n2, n3], [d_for(f1), d_for(f2), d_for(f3)])
    {
        x = add3(v.point, delta);
    }

    for _ in 0..32 {
        let (r1, g1) = surface_signed_residual_and_normal(s1, x)?;
        let (r2, g2) = surface_signed_residual_and_normal(s2, x)?;
        let (r3, g3) = surface_signed_residual_and_normal(s3, x)?;
        let max_r = r1.abs().max(r2.abs()).max(r3.abs());
        if max_r <= config.tolerance.min(1e-11) {
            return Ok(x);
        }
        let Some(dx) = solve_3x3([g1, g2, g3], [-r1, -r2, -r3]) else {
            break;
        };
        x = add3(x, dx);
    }

    let (r1, _) = surface_signed_residual_and_normal(s1, x)?;
    let (r2, _) = surface_signed_residual_and_normal(s2, x)?;
    let (r3, _) = surface_signed_residual_and_normal(s3, x)?;
    if r1.abs().max(r2.abs()).max(r3.abs()) <= config.tolerance * 10.0 {
        Ok(x)
    } else {
        Err(BrepError::DegenerateTopology(format!(
            "3-surface offset corner solver failed to converge at {:?}",
            v.id
        )))
    }
}

fn surface_signed_residual_and_normal(
    surf: &Surface,
    pt: [f64; 3],
) -> Result<(f64, [f64; 3]), BrepError> {
    let (u, v) = surf.uv_project(pt)?;
    let q = surf.try_eval(u, v)?;
    let n = surf.try_normal(u, v)?;
    Ok((dot3(sub3(pt, q), n), n))
}

fn intersect_two_curves_near(
    c1: &Curve,
    c2: &Curve,
    hint: [f64; 3],
    tol: f64,
) -> Result<[f64; 3], BrepError> {
    let mut p = hint;
    for _ in 0..24 {
        let q1 = project_point_on_curve_3d(c1, p)?;
        let q2 = project_point_on_curve_3d(c2, q1)?;
        let err = norm3(sub3(q1, q2));
        p = scale3(add3(q1, q2), 0.5);
        if err <= tol.min(1e-11) {
            return Ok(p);
        }
    }
    Ok(p)
}

fn project_onto_two_surfaces(
    s1: &Surface,
    s2: &Surface,
    hint: [f64; 3],
    tol: f64,
) -> Result<[f64; 3], BrepError> {
    let mut p = hint;
    for _ in 0..32 {
        let (u1, v1) = s1.uv_project(p)?;
        let q1 = s1.try_eval(u1, v1)?;
        let (u2, v2) = s2.uv_project(q1)?;
        let q2 = s2.try_eval(u2, v2)?;
        let err = norm3(sub3(q1, q2));
        p = scale3(add3(q1, q2), 0.5);
        if err <= tol.min(1e-11) {
            return Ok(p);
        }
    }
    Ok(p)
}

fn project_point_on_curve_3d(curve: &Curve, pt: [f64; 3]) -> Result<[f64; 3], BrepError> {
    match curve {
        Curve::Line { origin, dir } => {
            let t = dot3(sub3(pt, *origin), *dir);
            Ok(add3(*origin, scale3(*dir, t)))
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let d = sub3(pt, *center);
            let h = dot3(d, *axis);
            let rad = sub3(d, scale3(*axis, h));
            let rho = norm3(rad);
            if rho > 1e-14 {
                Ok(add3(*center, scale3(rad, *radius / rho)))
            } else {
                Ok(add3(*center, scale3(*ref_dir, *radius)))
            }
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let d = sub3(pt, *center);
            let x = dot3(d, *major_dir) / *major_radius;
            let y = dot3(d, minor_dir) / *minor_radius;
            let th = y.atan2(x);
            Ok(add3(
                *center,
                add3(
                    scale3(*major_dir, *major_radius * th.cos()),
                    scale3(minor_dir, *minor_radius * th.sin()),
                ),
            ))
        }
        Curve::Nurbs(nc) => {
            let (t, _, _) = nc.project_point(pt, 1e-11)?;
            Ok(nc.eval(t)?)
        }
    }
}

fn trim_and_orient_offset_curve(
    orig: &EdgeSnap,
    raw: Curve,
    p0: [f64; 3],
    p1: [f64; 3],
    config: &ShellOffsetConfig,
) -> Result<(Curve, (f64, f64)), BrepError> {
    if orig.start == orig.end {
        // Closed periodic edge (e.g. cylinder end-cap circle).
        match raw {
            Curve::Circle {
                center,
                mut axis,
                radius,
                ..
            } => {
                if let Curve::Circle {
                    axis: orig_axis, ..
                } = orig.curve
                    && dot3(axis, orig_axis) < 0.0
                {
                    axis = scale3(axis, -1.0);
                }
                let radial = sub3(p0, center);
                let ref_dir = normalize3(
                    sub3(radial, scale3(axis, dot3(radial, axis))),
                    "offset closed circle ref_dir",
                )?;
                let c = Curve::circle(center, axis, Some(ref_dir), radius)?;
                return Ok((c, (0.0, TAU)));
            }
            Curve::Nurbs(nc) => {
                let dom = nc.domain();
                return Ok((Curve::Nurbs(nc), dom));
            }
            other => {
                return Ok((other, orig.t_range));
            }
        }
    }

    match raw {
        Curve::Line { .. } => {
            let seg = sub3(p1, p0);
            let len = norm3(seg);
            if len <= config.tolerance {
                return Err(BrepError::DegenerateTopology(format!(
                    "offset edge {:?} collapsed to length {len:.3e}",
                    orig.id
                )));
            }
            let dir = scale3(seg, 1.0 / len);
            Ok((Curve::Line { origin: p0, dir }, (0.0, len)))
        }
        Curve::Circle {
            center,
            mut axis,
            mut ref_dir,
            radius,
        } => {
            if let Curve::Circle {
                axis: orig_axis, ..
            } = orig.curve
                && dot3(axis, orig_axis) < 0.0
            {
                axis = scale3(axis, -1.0);
            }
            if orig.is_seam {
                // Keep exact meridian parameterization for sphere seams (`t_range = orig.t_range`).
                let c = Curve::circle(center, axis, Some(ref_dir), radius)?;
                let q0 = c.try_eval(orig.t_range.0)?;
                let q1 = c.try_eval(orig.t_range.1)?;
                if norm3(sub3(q0, p0)) <= config.tolerance * 10.0
                    && norm3(sub3(q1, p1)) <= config.tolerance * 10.0
                {
                    return Ok((c, orig.t_range));
                }
            }
            let r0 = sub3(p0, center);
            ref_dir = normalize3(sub3(r0, scale3(axis, dot3(r0, axis))), "offset arc ref_dir")?;
            let v_dir = cross3(axis, ref_dir);
            let r1 = sub3(p1, center);
            let mut a1 = dot3(r1, v_dir).atan2(dot3(r1, ref_dir));
            if a1 <= 1e-12 {
                a1 += TAU;
            }
            let c = Curve::circle(center, axis, Some(ref_dir), radius)?;
            Ok((c, (0.0, a1)))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(axis, major_dir);
            let ang = |p: [f64; 3]| -> f64 {
                let d = sub3(p, center);
                (dot3(d, minor_dir) / minor_radius).atan2(dot3(d, major_dir) / major_radius)
            };
            let t0 = ang(p0);
            let mut t1 = ang(p1);
            if t1 <= t0 + 1e-12 {
                t1 += TAU;
            }
            Ok((
                Curve::Ellipse {
                    center,
                    axis,
                    major_dir,
                    major_radius,
                    minor_radius,
                },
                (t0, t1),
            ))
        }
        Curve::Nurbs(nc) => {
            let (mut t0, _, _) = nc.project_point(p0, 1e-11)?;
            let (mut t1, _, _) = nc.project_point(p1, 1e-11)?;
            let curve = if t0 > t1 {
                let rev = nc.reverse();
                let (nt0, _, _) = rev.project_point(p0, 1e-11)?;
                let (nt1, _, _) = rev.project_point(p1, 1e-11)?;
                t0 = nt0;
                t1 = nt1;
                Curve::Nurbs(rev)
            } else {
                Curve::Nurbs(nc)
            };
            if t1 <= t0 + 1e-12 {
                return Err(BrepError::DegenerateTopology(format!(
                    "offset NURBS edge {:?} collapsed to degenerate range ({t0}, {t1})",
                    orig.id
                )));
            }
            Ok((curve, (t0, t1)))
        }
    }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if max_v <= 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for k in (i + 1)..3 {
            sum -= a[i][k] * x[k];
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// Shell builders (cloned retained shell & offset shell)
// ---------------------------------------------------------------------------

struct BuiltShellPart {
    vertex_map: BTreeMap<VertexId, VertexId>,
    edge_map: BTreeMap<EdgeId, EdgeId>,
    face_map: BTreeMap<FaceId, FaceId>,
    pcurve_map: BTreeMap<(FaceId, EdgeId, bool), Option<Curve2d>>,
}

fn clone_shell_subset(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    target_shell: ShellId,
    skip_faces: &BTreeSet<FaceId>,
    flip_orientation: bool,
) -> Result<BuiltShellPart, BrepError> {
    let mut needed_edges = BTreeSet::new();
    let mut needed_vertices = BTreeSet::new();
    for &fid in &snap.face_order {
        if skip_faces.contains(&fid) {
            continue;
        }
        let f = &snap.faces[&fid];
        for ce in f
            .outer_loop
            .iter()
            .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
        {
            needed_edges.insert(ce.edge);
            let e = &snap.edges[&ce.edge];
            needed_vertices.insert(e.start);
            needed_vertices.insert(e.end);
        }
    }

    let mut vertex_map = BTreeMap::new();
    for &vid in &snap.vertex_order {
        if !needed_vertices.contains(&vid) {
            continue;
        }
        let new_vid = model.add_vertex(snap.vertices[&vid].point)?;
        vertex_map.insert(vid, new_vid);
    }

    let mut edge_map = BTreeMap::new();
    for &eid in &snap.edge_order {
        if !needed_edges.contains(&eid) {
            continue;
        }
        let e = &snap.edges[&eid];
        let new_eid = model.add_edge(
            vertex_map[&e.start],
            vertex_map[&e.end],
            e.curve.clone(),
            e.t_range,
        );
        edge_map.insert(eid, new_eid);
    }

    let mut pcurve_map = BTreeMap::new();
    for &fid in &snap.face_order {
        let f = &snap.faces[&fid];
        for ce in f
            .outer_loop
            .iter()
            .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
        {
            pcurve_map.insert((fid, ce.edge, ce.sense), ce.pcurve.clone());
        }
    }

    let mut face_map = BTreeMap::new();
    for &fid in &snap.face_order {
        if skip_faces.contains(&fid) {
            continue;
        }
        let f = &snap.faces[&fid];
        let outer = build_loop_coedges_from_map(
            &f.outer_loop,
            &edge_map,
            &pcurve_map,
            fid,
            flip_orientation,
        )?;
        let mut inners = Vec::with_capacity(f.inner_loops.len());
        for il in &f.inner_loops {
            inners.push(build_loop_coedges_from_map(
                il,
                &edge_map,
                &pcurve_map,
                fid,
                flip_orientation,
            )?);
        }
        let sense = if flip_orientation { !f.sense } else { f.sense };
        let new_fid =
            model.add_face_with_loops(target_shell, f.surface.clone(), sense, &outer, &inners)?;
        face_map.insert(fid, new_fid);
    }

    Ok(BuiltShellPart {
        vertex_map,
        edge_map,
        face_map,
        pcurve_map,
    })
}

fn insert_offset_shell_subset(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    geom: &OffsetGeometry,
    target_shell: ShellId,
    skip_faces: &BTreeSet<FaceId>,
    flip_orientation: bool,
) -> Result<BuiltShellPart, BrepError> {
    let mut needed_edges = BTreeSet::new();
    let mut needed_vertices = BTreeSet::new();
    for &fid in &snap.face_order {
        if skip_faces.contains(&fid) {
            continue;
        }
        let f = &snap.faces[&fid];
        for ce in f
            .outer_loop
            .iter()
            .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
        {
            needed_edges.insert(ce.edge);
            let e = &snap.edges[&ce.edge];
            needed_vertices.insert(e.start);
            needed_vertices.insert(e.end);
        }
    }

    let mut vertex_map = BTreeMap::new();
    for &vid in &snap.vertex_order {
        if !needed_vertices.contains(&vid) {
            continue;
        }
        let new_vid = model.add_vertex(geom.vertices[&vid])?;
        vertex_map.insert(vid, new_vid);
    }

    let mut edge_map = BTreeMap::new();
    for &eid in &snap.edge_order {
        if !needed_edges.contains(&eid) {
            continue;
        }
        let e = &snap.edges[&eid];
        let solved = &geom.edges[&eid];
        let new_eid = model.add_edge(
            vertex_map[&e.start],
            vertex_map[&e.end],
            solved.curve.clone(),
            solved.t_range,
        );
        edge_map.insert(eid, new_eid);
    }

    let mut pcurve_map = BTreeMap::new();
    for &fid in &snap.face_order {
        let f = &snap.faces[&fid];
        let s_new = &geom.surfaces[&fid];
        for ce in f
            .outer_loop
            .iter()
            .chain(f.inner_loops.iter().flat_map(|l| l.iter()))
        {
            if !needed_edges.contains(&ce.edge) {
                continue;
            }
            let e_snap = &snap.edges[&ce.edge];
            let solved = &geom.edges[&ce.edge];
            let pc = compute_offset_pcurve(s_new, e_snap, solved, ce)?;
            pcurve_map.insert((fid, ce.edge, ce.sense), pc);
        }
    }

    let mut face_map = BTreeMap::new();
    for &fid in &snap.face_order {
        if skip_faces.contains(&fid) {
            continue;
        }
        let f = &snap.faces[&fid];
        let outer = build_loop_coedges_from_map(
            &f.outer_loop,
            &edge_map,
            &pcurve_map,
            fid,
            flip_orientation,
        )?;
        let mut inners = Vec::with_capacity(f.inner_loops.len());
        for il in &f.inner_loops {
            inners.push(build_loop_coedges_from_map(
                il,
                &edge_map,
                &pcurve_map,
                fid,
                flip_orientation,
            )?);
        }
        let sense = if flip_orientation { !f.sense } else { f.sense };
        let new_fid = model.add_face_with_loops(
            target_shell,
            geom.surfaces[&fid].clone(),
            sense,
            &outer,
            &inners,
        )?;
        face_map.insert(fid, new_fid);
    }

    Ok(BuiltShellPart {
        vertex_map,
        edge_map,
        face_map,
        pcurve_map,
    })
}

fn compute_offset_pcurve(
    surf: &Surface,
    e_snap: &EdgeSnap,
    solved: &SolvedEdge,
    ce: &CoEdgeSnap,
) -> Result<Option<Curve2d>, BrepError> {
    match surf {
        Surface::Plane { .. } => Ok(None),
        Surface::Sphere { .. } => Ok(ce.pcurve.clone()),
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            ..
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            if e_snap.is_seam {
                let Some(Curve2d::Line {
                    origin: orig_o,
                    dir: orig_d,
                }) = &ce.pcurve
                else {
                    return Ok(ce.pcurve.clone());
                };
                let p0 = solved.curve.try_eval(solved.t_range.0)?;
                let p1 = solved.curve.try_eval(solved.t_range.1)?;
                let v0 = dot3(sub3(p0, *origin), *axis);
                let v1 = dot3(sub3(p1, *origin), *axis);
                let dt = solved.t_range.1 - solved.t_range.0;
                let dv_dt = if dt.abs() > 1e-14 {
                    (v1 - v0) / dt
                } else {
                    orig_d[1]
                };
                return Ok(Some(Curve2d::Line {
                    origin: [orig_o[0], v0 - solved.t_range.0 * dv_dt],
                    dir: [0.0, dv_dt],
                }));
            }
            if let Curve::Circle {
                center,
                axis: c_axis,
                ref_dir: c_ref,
                ..
            } = solved.curve
            {
                let v_const = dot3(sub3(center, *origin), *axis);
                let x = dot3(c_ref, *ref_dir);
                let y = dot3(c_ref, v_dir);
                let u0 = y.atan2(x).rem_euclid(TAU);
                let dir_u = if dot3(c_axis, *axis) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                return Ok(Some(Curve2d::Line {
                    origin: [u0, v_const],
                    dir: [dir_u, 0.0],
                }));
            }
            Ok(solved.pcurve_hints.get(&e_snap.incident_faces[0]).cloned())
        }
        Surface::Cone { .. } | Surface::Torus { .. } | Surface::Nurbs(_) => {
            if let Some(hint) = solved.pcurve_hints.values().next() {
                return Ok(Some(hint.clone()));
            }
            Ok(ce.pcurve.clone())
        }
    }
}

fn build_loop_coedges_from_map(
    orig_loop: &[CoEdgeSnap],
    edge_map: &BTreeMap<EdgeId, EdgeId>,
    pcurve_map: &BTreeMap<(FaceId, EdgeId, bool), Option<Curve2d>>,
    face_id: FaceId,
    reverse_loop: bool,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let mut out = Vec::with_capacity(orig_loop.len());
    if reverse_loop {
        for ce in orig_loop.iter().rev() {
            let new_eid = *edge_map.get(&ce.edge).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing mapped edge {:?}", ce.edge))
            })?;
            let pc = pcurve_map
                .get(&(face_id, ce.edge, ce.sense))
                .cloned()
                .unwrap_or(None);
            out.push((new_eid, !ce.sense, pc));
        }
    } else {
        for ce in orig_loop {
            let new_eid = *edge_map.get(&ce.edge).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing mapped edge {:?}", ce.edge))
            })?;
            let pc = pcurve_map
                .get(&(face_id, ce.edge, ce.sense))
                .cloned()
                .unwrap_or(None);
            out.push((new_eid, ce.sense, pc));
        }
    }
    Ok(out)
}

fn is_open_open_edge(snap: &SolidSnapshot, eid: EdgeId, open_set: &BTreeSet<FaceId>) -> bool {
    let e = &snap.edges[&eid];
    !e.incident_faces.is_empty() && e.incident_faces.iter().all(|fid| open_set.contains(fid))
}

fn coedge_start_vertex(snap: &SolidSnapshot, ce: &CoEdgeSnap) -> VertexId {
    let e = &snap.edges[&ce.edge];
    if ce.sense { e.start } else { e.end }
}

fn coedge_end_vertex(snap: &SolidSnapshot, ce: &CoEdgeSnap) -> VertexId {
    let e = &snap.edges[&ce.edge];
    if ce.sense { e.end } else { e.start }
}

/// Splits a cyclic outer loop of an open face into maximal contiguous chains of retained
/// (non-open-open) coedges, returning `(prev_open_edge, chain, next_open_edge)` for each chain.
fn split_retained_chains(
    snap: &SolidSnapshot,
    outer_loop: &[CoEdgeSnap],
    open_set: &BTreeSet<FaceId>,
) -> Vec<(EdgeId, Vec<CoEdgeSnap>, EdgeId)> {
    let n = outer_loop.len();
    if n == 0 {
        return Vec::new();
    }
    let Some(first_open) = outer_loop
        .iter()
        .position(|ce| is_open_open_edge(snap, ce.edge, open_set))
    else {
        return Vec::new();
    };

    let mut chains = Vec::new();
    let mut offset = 0usize;
    while offset < n {
        let idx = (first_open + offset) % n;
        if is_open_open_edge(snap, outer_loop[idx].edge, open_set) {
            offset += 1;
            continue;
        }
        let prev_open_edge = outer_loop[(idx + n - 1) % n].edge;
        let mut chain = Vec::new();
        while offset < n {
            let cur_idx = (first_open + offset) % n;
            if is_open_open_edge(snap, outer_loop[cur_idx].edge, open_set) {
                break;
            }
            chain.push(outer_loop[cur_idx].clone());
            offset += 1;
        }
        let next_open_edge = outer_loop[(first_open + offset) % n].edge;
        chains.push((prev_open_edge, chain, next_open_edge));
    }
    chains
}

#[allow(clippy::too_many_arguments)]
fn get_or_create_bridge_edge(
    model: &mut BrepModel,
    snap: &SolidSnapshot,
    shared_eid: EdgeId,
    vid: VertexId,
    outer_built: &BuiltShellPart,
    inner_built: &BuiltShellPart,
    config: &ShellOffsetConfig,
    bridge_edges: &mut BTreeMap<(EdgeId, VertexId), EdgeId>,
) -> Result<EdgeId, BrepError> {
    if let Some(&existing) = bridge_edges.get(&(shared_eid, vid)) {
        return Ok(existing);
    }
    let v_out = *outer_built.vertex_map.get(&vid).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing outer vertex {vid:?} for bridge edge"))
    })?;
    let v_in = *inner_built.vertex_map.get(&vid).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing inner vertex {vid:?} for bridge edge"))
    })?;
    let p_out = model.vertex_point(v_out)?;
    let p_in = model.vertex_point(v_in)?;
    let orig_edge = &snap.edges[&shared_eid];
    let (curve, t_range) =
        trim_and_orient_offset_curve(orig_edge, orig_edge.curve.clone(), p_out, p_in, config)?;
    let bridge_eid = model.add_edge(v_out, v_in, curve, t_range);
    bridge_edges.insert((shared_eid, vid), bridge_eid);
    Ok(bridge_eid)
}

// ---------------------------------------------------------------------------
// EvolutionHistory builders
// ---------------------------------------------------------------------------

fn append_offset_history(
    history: &mut EvolutionHistory,
    snap: &SolidSnapshot,
    built: &BuiltShellPart,
) {
    for &fid in &snap.face_order {
        if let Some(&res) = built.face_map.get(&fid) {
            history.push_face(FaceEvolution {
                source: TopoTag::from_face(0, fid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }
    for &eid in &snap.edge_order {
        if let Some(&res) = built.edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: TopoTag::from_edge(0, eid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }
    for &vid in &snap.vertex_order {
        if let Some(&res) = built.vertex_map.get(&vid) {
            history.push_vertex(VertexEvolution {
                source: TopoTag::from_vertex(0, vid),
                kind: EvolutionKind::Modified,
                results: vec![res],
                signature: None,
            });
        }
    }
}

fn build_shell_history(
    snap: &SolidSnapshot,
    outer: &BuiltShellPart,
    inner: &BuiltShellPart,
    rim_faces: &BTreeMap<FaceId, Vec<FaceId>>,
) -> EvolutionHistory {
    let mut history = EvolutionHistory::new();
    for &fid in &snap.face_order {
        let tag = TopoTag::from_face(0, fid);
        if let Some(rim_ids) = rim_faces.get(&fid) {
            history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Modified,
                results: rim_ids.clone(),
                signature: None,
            });
            continue;
        }
        if let Some(&out_id) = outer.face_map.get(&fid) {
            history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Modified,
                results: vec![out_id],
                signature: None,
            });
        }
        if let Some(&in_id) = inner.face_map.get(&fid) {
            history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Generated,
                results: vec![in_id],
                signature: None,
            });
        }
    }
    for &eid in &snap.edge_order {
        let tag = TopoTag::from_edge(0, eid);
        if let Some(&out_id) = outer.edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: tag,
                kind: EvolutionKind::Modified,
                results: vec![out_id],
                signature: None,
            });
        }
        if let Some(&in_id) = inner.edge_map.get(&eid) {
            history.push_edge(EdgeEvolution {
                source: tag,
                kind: EvolutionKind::Generated,
                results: vec![in_id],
                signature: None,
            });
        }
    }
    for &vid in &snap.vertex_order {
        let tag = TopoTag::from_vertex(0, vid);
        if let Some(&out_id) = outer.vertex_map.get(&vid) {
            history.push_vertex(VertexEvolution {
                source: tag,
                kind: EvolutionKind::Modified,
                results: vec![out_id],
                signature: None,
            });
        }
        if let Some(&in_id) = inner.vertex_map.get(&vid) {
            history.push_vertex(VertexEvolution {
                source: tag,
                kind: EvolutionKind::Generated,
                results: vec![in_id],
                signature: None,
            });
        }
    }
    history
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use crate::error::BrepError;
    use crate::surface::Surface;
    use crate::topology::BrepModel;

    use super::{ShellOffsetConfig, offset_solid, shell_solid};

    #[test]
    fn closed_hollow_shell_box_and_sphere_exact_volume_and_euler() -> Result<(), BrepError> {
        // 1. Box [L, W, H] shelled inward by t.
        let (l, w, h, t) = (10.0, 6.0, 4.0, 0.5);
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;
        let (hollow_box, hist_box) =
            shell_solid(&mut model, box_id, t, &[], &ShellOffsetConfig::default())?;

        let rep = model.check_manifold_and_euler(hollow_box)?;
        assert_eq!(rep.shells, 2);
        assert_eq!(rep.euler_characteristic, 4);
        assert_eq!(rep.genus, 0);
        let expected_box_vol = l * w * h - (l - 2.0 * t) * (w - 2.0 * t) * (h - 2.0 * t);
        assert!(
            (rep.volume - expected_box_vol).abs() < 1e-10,
            "hollow box volume got {}, expected {expected_box_vol}",
            rep.volume
        );
        let mp = model.mass_properties(hollow_box, 1.0)?;
        assert!((mp.volume - expected_box_vol).abs() < 1e-10);
        assert_eq!(hist_box.faces.len(), 12);

        // 2. Sphere of radius R shelled inward by t.
        let (r, ts) = (3.0, 0.4);
        let mut sph_model = BrepModel::new();
        let sph_id = sph_model.make_sphere(r)?;
        let (hollow_sph, hist_sph) = shell_solid(
            &mut sph_model,
            sph_id,
            ts,
            &[],
            &ShellOffsetConfig::default(),
        )?;

        let srep = sph_model.check_manifold_and_euler(hollow_sph)?;
        assert_eq!(srep.shells, 2);
        assert_eq!(srep.euler_characteristic, 4);
        assert_eq!(srep.genus, 0);
        let expected_sph_vol = (4.0 / 3.0) * PI * (r.powi(3) - (r - ts).powi(3));
        assert!(
            (srep.volume - expected_sph_vol).abs() < 1e-7,
            "hollow sphere volume got {}, expected {expected_sph_vol}",
            srep.volume
        );
        let smp = sph_model.mass_properties(hollow_sph, 1.0)?;
        assert!((smp.volume - expected_sph_vol).abs() < 1e-7);
        assert_eq!(hist_sph.faces.len(), 2);
        Ok(())
    }

    #[test]
    fn open_face_shell_box_top_and_cylinder_caps_and_offset_solid() -> Result<(), BrepError> {
        // 1. Box [L, W, H] with 1 open top face (+Z).
        let (l, w, h, t) = (8.0, 5.0, 4.0, 0.5);
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;
        let top_face = model
            .shells
            .get(
                model
                    .solids
                    .get(box_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing box solid".to_string()))?
                    .outer_shell,
            )
            .ok_or_else(|| BrepError::InvalidEntityId("missing box shell".to_string()))?
            .faces
            .iter()
            .copied()
            .find(|&fid| {
                model.faces.get(fid).is_some_and(
                    |f| matches!(f.surface, Surface::Plane { normal, .. } if normal[2] > 0.9),
                )
            })
            .ok_or_else(|| BrepError::DegenerateTopology("missing top face".to_string()))?;

        let (open_box, hist_open) = shell_solid(
            &mut model,
            box_id,
            t,
            &[top_face],
            &ShellOffsetConfig::default(),
        )?;
        let orep = model.check_manifold_and_euler(open_box)?;
        assert_eq!(orep.shells, 1);
        assert_eq!(orep.euler_characteristic, 2);
        assert_eq!(orep.genus, 0);
        let expected_open_vol = l * w * h - (l - 2.0 * t) * (w - 2.0 * t) * (h - t);
        assert!(
            (orep.volume - expected_open_vol).abs() < 1e-10,
            "open box shell volume got {}, expected {expected_open_vol}",
            orep.volume
        );
        let omp = model.mass_properties(open_box, 1.0)?;
        assert!((omp.volume - expected_open_vol).abs() < 1e-10);
        assert!(!hist_open.faces.is_empty());

        // 2. Cylinder (R, H) with 2 open end caps -> annular tube (shells=1, genus=1).
        let (r, hc, tc) = (2.5, 6.0, 0.35);
        let mut cmodel = BrepModel::new();
        let cyl_id = cmodel.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, hc)?;
        let cap_faces: Vec<_> = cmodel
            .shells
            .get(
                cmodel
                    .solids
                    .get(cyl_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing cyl".to_string()))?
                    .outer_shell,
            )
            .ok_or_else(|| BrepError::InvalidEntityId("missing cyl shell".to_string()))?
            .faces
            .iter()
            .copied()
            .filter(|&fid| {
                cmodel
                    .faces
                    .get(fid)
                    .is_some_and(|f| matches!(f.surface, Surface::Plane { .. }))
            })
            .collect();
        assert_eq!(cap_faces.len(), 2);

        let (tube_id, hist_tube) = shell_solid(
            &mut cmodel,
            cyl_id,
            tc,
            &cap_faces,
            &ShellOffsetConfig::default(),
        )?;
        let trep = cmodel.check_manifold_and_euler(tube_id)?;
        assert_eq!(trep.shells, 1);
        assert_eq!(trep.genus, 1);
        assert_eq!(trep.euler_characteristic, 0);
        let expected_tube_vol = PI * (r * r - (r - tc) * (r - tc)) * hc;
        assert!(
            (trep.volume - expected_tube_vol).abs() < 1e-7,
            "annular tube volume got {}, expected {expected_tube_vol}",
            trep.volume
        );
        let tmp = cmodel.mass_properties(tube_id, 1.0)?;
        assert!((tmp.volume - expected_tube_vol).abs() < 1e-7);
        assert!(!hist_tube.faces.is_empty());

        // 3. offset_solid outward +d and inward -d on a box.
        let d = 0.25;
        let (out_box, hist_out) = offset_solid(&mut model, box_id, d)?;
        let out_rep = model.check_manifold_and_euler(out_box)?;
        let expected_out = (l + 2.0 * d) * (w + 2.0 * d) * (h + 2.0 * d);
        assert!(
            (out_rep.volume - expected_out).abs() < 1e-10,
            "outward offset box volume got {}, expected {expected_out}",
            out_rep.volume
        );
        assert_eq!(hist_out.faces.len(), 6);

        let (in_box, hist_in) = offset_solid(&mut model, box_id, -d)?;
        let in_rep = model.check_manifold_and_euler(in_box)?;
        let expected_in = (l - 2.0 * d) * (w - 2.0 * d) * (h - 2.0 * d);
        assert!(
            (in_rep.volume - expected_in).abs() < 1e-10,
            "inward offset box volume got {}, expected {expected_in}",
            in_rep.volume
        );
        assert_eq!(hist_in.faces.len(), 6);
        Ok(())
    }

    #[test]
    fn adjacent_open_faces_box_shell_exact_volume_and_euler() -> Result<(), BrepError> {
        let (l, w, h, t) = (10.0, 6.0, 4.0, 0.5);
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;
        let shell_faces = model
            .shells
            .get(
                model
                    .solids
                    .get(box_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing box".to_string()))?
                    .outer_shell,
            )
            .ok_or_else(|| BrepError::InvalidEntityId("missing shell".to_string()))?
            .faces
            .clone();

        // Open both top (+Z) and front (-Y) faces, which share an edge along y = 0, z = H.
        let top_face = shell_faces
            .iter()
            .copied()
            .find(|&fid| {
                model.faces.get(fid).is_some_and(
                    |f| matches!(f.surface, Surface::Plane { normal, .. } if normal[2] > 0.9),
                )
            })
            .ok_or_else(|| BrepError::DegenerateTopology("missing top face".to_string()))?;
        let front_face = shell_faces
            .iter()
            .copied()
            .find(|&fid| {
                model.faces.get(fid).is_some_and(
                    |f| matches!(f.surface, Surface::Plane { normal, .. } if normal[1] < -0.9),
                )
            })
            .ok_or_else(|| BrepError::DegenerateTopology("missing front face".to_string()))?;

        let (tray, hist) = shell_solid(
            &mut model,
            box_id,
            t,
            &[top_face, front_face],
            &ShellOffsetConfig::default(),
        )?;
        let rep = model.check_manifold_and_euler(tray)?;
        assert_eq!(rep.shells, 1);
        assert_eq!(rep.euler_characteristic, 2);
        assert_eq!(rep.genus, 0);

        let expected_vol = l * w * h - (l - 2.0 * t) * (w - t) * (h - t);
        assert!(
            (rep.volume - expected_vol).abs() < 1e-9,
            "2-open-face tray volume got {}, expected {expected_vol}",
            rep.volume
        );
        let mp = model.mass_properties(tray, 1.0)?;
        assert!((mp.volume - expected_vol).abs() < 1e-9);
        assert!(!hist.faces.is_empty());
        Ok(())
    }

    #[test]
    fn multi_shell_offset_and_shell_preserve_and_offset_cavities() -> Result<(), BrepError> {
        let (l, w, h, t) = (10.0, 8.0, 6.0, 1.0);
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [l, w, h])?;
        let (hollow_box, _) =
            shell_solid(&mut model, box_id, t, &[], &ShellOffsetConfig::default())?;

        // 1. offset_solid on a 2-shell hollow box offsets both outer and inner shells.
        let d = 0.25;
        let (offset_hollow, hist_off) = offset_solid(&mut model, hollow_box, d)?;
        let off_rep = model.check_manifold_and_euler(offset_hollow)?;
        assert_eq!(off_rep.shells, 2);
        assert_eq!(off_rep.euler_characteristic, 4);
        assert_eq!(off_rep.genus, 0);
        let expected_off_vol = (l + 2.0 * d) * (w + 2.0 * d) * (h + 2.0 * d)
            - (l - 2.0 * t - 2.0 * d) * (w - 2.0 * t - 2.0 * d) * (h - 2.0 * t - 2.0 * d);
        assert!(
            (off_rep.volume - expected_off_vol).abs() < 1e-9,
            "offset hollow box volume got {}, expected {expected_off_vol}",
            off_rep.volume
        );
        assert_eq!(hist_off.faces.len(), 12);

        // 2. shell_solid on a multi-shell input preserves existing cavity shells cleanly.
        let (hollow_small_cavity, _) =
            shell_solid(&mut model, box_id, 2.5, &[], &ShellOffsetConfig::default())?;
        let outer_top = model
            .shells
            .get(
                model
                    .solids
                    .get(hollow_small_cavity)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing hollow box".to_string()))?
                    .outer_shell,
            )
            .ok_or_else(|| BrepError::InvalidEntityId("missing outer shell".to_string()))?
            .faces
            .iter()
            .copied()
            .find(|&fid| {
                model.faces.get(fid).is_some_and(
                    |f| matches!(f.surface, Surface::Plane { normal, .. } if normal[2] > 0.9),
                )
            })
            .ok_or_else(|| BrepError::DegenerateTopology("missing top face".to_string()))?;

        let t2 = 0.5;
        let (reshelled, _) = shell_solid(
            &mut model,
            hollow_small_cavity,
            t2,
            &[outer_top],
            &ShellOffsetConfig::default(),
        )?;
        let res_rep = model.check_manifold_and_euler(reshelled)?;
        assert_eq!(res_rep.shells, 2);
        assert_eq!(res_rep.euler_characteristic, 4);
        let expected_res_vol = l * w * h
            - (l - 2.0 * t2) * (w - 2.0 * t2) * (h - t2)
            - (l - 5.0) * (w - 5.0) * (h - 5.0);
        assert!(
            (res_rep.volume - expected_res_vol).abs() < 1e-9,
            "reshelled multi-shell volume got {}, expected {expected_res_vol}",
            res_rep.volume
        );
        Ok(())
    }
}
