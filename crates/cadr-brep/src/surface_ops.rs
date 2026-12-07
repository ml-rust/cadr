//! Direct surface operations: mutual surface trim, tangential surface extend, and open-shell thickening.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use cadr_nurbs::{NurbsCurve, NurbsSurface};

use crate::arena::{EdgeId, FaceId, ShellId, SolidId};
use crate::error::BrepError;
use crate::sewing::{SewConfig, sew_faces};
use crate::ssi::{ParameterDomain2d, SsiBranch, intersect_surfaces_bounded};
use crate::surface::{Curve, Curve2d, Surface, add3, cross3, dot3, norm3, scale3, sub3};
use crate::topology::BrepModel;
use crate::trim::{
    TrimCurveInput, TrimmedEdgeSegment, TrimmedRegion2d, build_synchronized_pcurve,
    face_uv_loops_unwrapped, split_face_in_uv,
};

const PARAM_TOL: f64 = 1e-12;

/// Parametric boundary side along which [`extend_surface`] extends a face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SurfaceExtendSide {
    /// Extend at the minimum `u` boundary (`u_min`).
    UMin,
    /// Extend at the maximum `u` boundary (`u_max`).
    UMax,
    /// Extend at the minimum `v` boundary (`v_min`).
    VMin,
    /// Extend at the maximum `v` boundary (`v_max`).
    VMax,
}

/// Mutually trims `face_a` and `face_b` along their surface-surface intersection curves.
///
/// Uses [`intersect_surfaces_bounded`] and [`split_face_in_uv`] to partition each face into
/// sub-regions, keeping regions on the positive (`keep = true`) or negative (`keep = false`)
/// normal side of the opposing face. Returns `(kept_faces_a, kept_faces_b)`.
pub fn trim_mutual_surfaces(
    model: &mut BrepModel,
    face_a: FaceId,
    face_b: FaceId,
    keep_a: bool,
    keep_b: bool,
    tol: f64,
) -> Result<(Vec<FaceId>, Vec<FaceId>), BrepError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "trim_mutual_surfaces tolerance must be positive and finite, got {tol}"
        )));
    }

    let (surf_a, sense_a) = {
        let fa = model
            .faces
            .get(face_a)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face_a {face_a:?}")))?;
        (fa.surface.clone(), fa.sense)
    };
    let (surf_b, sense_b) = {
        let fb = model
            .faces
            .get(face_b)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face_b {face_b:?}")))?;
        (fb.surface.clone(), fb.sense)
    };

    let dom_a = face_uv_domain(model, face_a, &surf_a)?;
    let dom_b = face_uv_domain(model, face_b, &surf_b)?;
    let ssi_tol = tol.min(1e-6);
    let branches = intersect_surfaces_bounded(&surf_a, Some(dom_a), &surf_b, Some(dom_b), ssi_tol)?;

    let bbox_a = domain_aabb_3d(&surf_a, dom_a);
    let bbox_b = domain_aabb_3d(&surf_b, dom_b);

    let mut trims_a = Vec::new();
    let mut trims_b = Vec::new();
    for branch in branches {
        let SsiBranch::Curve3d {
            curve,
            t_range,
            pcurve1,
            pcurve2,
        } = branch
        else {
            continue;
        };
        let range_a = resolve_trim_t_range(&curve, t_range, bbox_a)?;
        let range_b = resolve_trim_t_range(&curve, t_range, bbox_b)?;
        trims_a.push(TrimCurveInput {
            curve3d: curve.clone(),
            t_range: range_a,
            pcurve_hint: pcurve1,
        });
        trims_b.push(TrimCurveInput {
            curve3d: curve,
            t_range: range_b,
            pcurve_hint: pcurve2,
        });
    }

    if trims_a.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "trim_mutual_surfaces found no 1D intersection curve between the two faces".to_string(),
        ));
    }

    let regions_a = split_face_in_uv(model, face_a, &trims_a)?;
    let regions_b = split_face_in_uv(model, face_b, &trims_b)?;

    let (_, shell_a) = model.create_solid_shell();
    let mut kept_a = Vec::new();
    for reg in &regions_a {
        let p = surf_a.try_eval(reg.interior_uv[0], reg.interior_uv[1])?;
        if classify_point_side(&surf_b, sense_b, p)? == keep_a {
            kept_a.push(build_face_from_trimmed_region(
                model,
                shell_a,
                surf_a.clone(),
                sense_a,
                reg,
            )?);
        }
    }

    let (_, shell_b) = model.create_solid_shell();
    let mut kept_b = Vec::new();
    for reg in &regions_b {
        let p = surf_b.try_eval(reg.interior_uv[0], reg.interior_uv[1])?;
        if classify_point_side(&surf_a, sense_a, p)? == keep_b {
            kept_b.push(build_face_from_trimmed_region(
                model,
                shell_b,
                surf_b.clone(),
                sense_b,
                reg,
            )?);
        }
    }

    Ok((kept_a, kept_b))
}

/// Extends a planar, cylindrical, conical, or NURBS face linearly/tangentially along `side` by
/// `distance_mm`, returning the newly created extended [`FaceId`].
pub fn extend_surface(
    model: &mut BrepModel,
    face: FaceId,
    side: SurfaceExtendSide,
    distance_mm: f64,
) -> Result<FaceId, BrepError> {
    if !distance_mm.is_finite() || distance_mm <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "extend_surface distance_mm must be finite and positive, got {distance_mm}"
        )));
    }

    let (surf, sense) = {
        let f = model
            .faces
            .get(face)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face:?}")))?;
        (f.surface.clone(), f.sense)
    };

    let (_, shell_id) = model.create_solid_shell();

    match surf {
        Surface::Plane { .. } => {
            let ((mut u0, mut u1), (mut v0, mut v1)) = face_uv_domain(model, face, &surf)?;
            match side {
                SurfaceExtendSide::UMin => u0 -= distance_mm,
                SurfaceExtendSide::UMax => u1 += distance_mm,
                SurfaceExtendSide::VMin => v0 -= distance_mm,
                SurfaceExtendSide::VMax => v1 += distance_mm,
            }
            build_analytic_uv_rect_face(model, shell_id, surf, sense, (u0, u1), (v0, v1))
        }
        Surface::Cylinder { radius, .. } => {
            let ((mut u0, mut u1), (mut v0, mut v1)) = face_uv_domain(model, face, &surf)?;
            let du_ang = (distance_mm / radius).min((TAU - (u1 - u0)).max(0.0));
            match side {
                SurfaceExtendSide::UMin => u0 -= du_ang,
                SurfaceExtendSide::UMax => u1 += du_ang,
                SurfaceExtendSide::VMin => v0 -= distance_mm,
                SurfaceExtendSide::VMax => v1 += distance_mm,
            }
            build_analytic_uv_rect_face(model, shell_id, surf, sense, (u0, u1), (v0, v1))
        }
        Surface::Cone { half_angle, .. } => {
            let ((mut u0, mut u1), (mut v0, mut v1)) = face_uv_domain(model, face, &surf)?;
            let r_mid = (0.5 * (v0 + v1)).abs().max(1e-6) * half_angle.sin();
            let du_ang = (distance_mm / r_mid).min((TAU - (u1 - u0)).max(0.0));
            match side {
                SurfaceExtendSide::UMin => u0 -= du_ang,
                SurfaceExtendSide::UMax => u1 += du_ang,
                SurfaceExtendSide::VMin => {
                    let next_v0 = v0 - distance_mm;
                    if v0 > 0.0 && next_v0 <= 1e-6 {
                        return Err(BrepError::DegenerateTopology(
                            "extending cone VMin crosses the cone apex".to_string(),
                        ));
                    }
                    v0 = next_v0;
                }
                SurfaceExtendSide::VMax => v1 += distance_mm,
            }
            build_analytic_uv_rect_face(model, shell_id, surf, sense, (u0, u1), (v0, v1))
        }
        Surface::Nurbs(ref ns) => {
            let extended = extend_nurbs_surface_tangential(ns, side, distance_mm)?;
            build_full_nurbs_face(model, shell_id, extended, sense)
        }
        other => Err(BrepError::UnsupportedSurface(format!(
            "extend_surface does not support {:?}",
            other.kind()
        ))),
    }
}

/// Thickens an open shell of `shell_faces` by `thickness_mm` (either one-sided along the face
/// normal when `symmetric == false`, or `+/- 0.5 * thickness_mm` when `symmetric == true`),
/// lofts boundary side walls along all free edges, and sews into a watertight [`SolidId`].
pub fn thicken_open_shell(
    model: &mut BrepModel,
    shell_faces: &[FaceId],
    thickness_mm: f64,
    symmetric: bool,
    tol: f64,
) -> Result<SolidId, BrepError> {
    if shell_faces.is_empty() {
        return Err(BrepError::OpenShell(
            "thicken_open_shell requires at least one face".to_string(),
        ));
    }
    if !thickness_mm.is_finite() || thickness_mm.abs() <= 1e-12 {
        return Err(BrepError::DegenerateTopology(format!(
            "thicken_open_shell thickness_mm must be finite and non-zero, got {thickness_mm}"
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "thicken_open_shell tolerance must be finite and positive, got {tol}"
        )));
    }

    let (d_top, d_bot) = if symmetric {
        let half = 0.5 * thickness_mm.abs();
        (half, -half)
    } else if thickness_mm > 0.0 {
        (thickness_mm, 0.0)
    } else {
        (0.0, thickness_mm)
    };

    // Snapshot every input face and count edge usage across the open shell to find free boundaries.
    let mut edge_use_count: BTreeMap<EdgeId, usize> = BTreeMap::new();
    let mut face_snapshots = Vec::with_capacity(shell_faces.len());

    for &fid in shell_faces {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell face {fid:?}")))?;
        let surf = face.surface.clone();
        let sense = face.sense;
        let outer_ces = model.loop_coedges(face.outer_loop)?;
        let mut inner_ces_list = Vec::with_capacity(face.inner_loops.len());
        for &lid in &face.inner_loops {
            inner_ces_list.push(model.loop_coedges(lid)?);
        }

        let mut outer_items = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            *edge_use_count.entry(ce.edge).or_insert(0) += 1;
            let edge = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            outer_items.push((
                ce.edge,
                ce.sense,
                ce.pcurve.clone(),
                edge.curve.clone(),
                edge.t_range,
            ));
        }

        let mut inner_items_list = Vec::with_capacity(inner_ces_list.len());
        for ces in inner_ces_list {
            let mut items = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                *edge_use_count.entry(ce.edge).or_insert(0) += 1;
                let edge = model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                items.push((
                    ce.edge,
                    ce.sense,
                    ce.pcurve.clone(),
                    edge.curve.clone(),
                    edge.t_range,
                ));
            }
            inner_items_list.push(items);
        }

        face_snapshots.push((surf, sense, outer_items, inner_items_list));
    }

    // Also detect geometrically shared edges between unsewn input faces by midpoint proximity.
    let mut free_boundary_pairs: Vec<(NurbsCurve, NurbsCurve)> = Vec::new();
    let mut all_faces: Vec<FaceId> = Vec::new();
    let (_, work_shell) = model.create_solid_shell();

    // Collect midpoints of every edge in the shell to detect unsewn shared edges.
    struct EdgeMidSample {
        face_idx: usize,
        edge_idx: usize,
        p0: [f64; 3],
        pm: [f64; 3],
        p1: [f64; 3],
    }
    let mut edge_midpoints: Vec<EdgeMidSample> = Vec::new();
    for (f_idx, (_, _, outer_items, _)) in face_snapshots.iter().enumerate() {
        for (e_idx, (_, _, _, curve, (t0, t1))) in outer_items.iter().enumerate() {
            let p0 = curve.try_eval(*t0)?;
            let pm = curve.try_eval(0.5 * (t0 + t1))?;
            let p1 = curve.try_eval(*t1)?;
            edge_midpoints.push(EdgeMidSample {
                face_idx: f_idx,
                edge_idx: e_idx,
                p0,
                pm,
                p1,
            });
        }
    }
    let is_geometrically_shared = |f_idx: usize, e_idx: usize| -> bool {
        let Some(sample) = edge_midpoints
            .iter()
            .find(|s| s.face_idx == f_idx && s.edge_idx == e_idx)
        else {
            return false;
        };
        edge_midpoints.iter().any(|other| {
            if other.face_idx == f_idx && other.edge_idx == e_idx {
                return false;
            }
            if norm3(sub3(sample.pm, other.pm)) > tol {
                return false;
            }
            let same =
                norm3(sub3(sample.p0, other.p0)) <= tol && norm3(sub3(sample.p1, other.p1)) <= tol;
            let rev =
                norm3(sub3(sample.p0, other.p1)) <= tol && norm3(sub3(sample.p1, other.p0)) <= tol;
            same || rev
        })
    };

    for (f_idx, (surf, sense, outer_items, inner_items_list)) in
        face_snapshots.into_iter().enumerate()
    {
        let signed_top = if sense { d_top } else { -d_top };
        let signed_bot = if sense { d_bot } else { -d_bot };
        let top_surf = surf.offset(signed_top)?;
        let bot_surf = surf.offset(signed_bot)?;

        let (top_fid, top_outer_curves, top_inner_curves) = build_offset_face_with_boundary_curves(
            model,
            work_shell,
            &surf,
            &top_surf,
            signed_top,
            sense,
            false,
            &outer_items,
            &inner_items_list,
        )?;
        let (bot_fid, bot_outer_curves, bot_inner_curves) = build_offset_face_with_boundary_curves(
            model,
            work_shell,
            &surf,
            &bot_surf,
            signed_bot,
            !sense,
            true,
            &outer_items,
            &inner_items_list,
        )?;

        all_faces.push(top_fid);
        all_faces.push(bot_fid);

        for (e_idx, (eid, _, _, _, _)) in outer_items.iter().enumerate() {
            let topo_free = edge_use_count.get(eid).copied().unwrap_or(0) == 1;
            if topo_free && !is_geometrically_shared(f_idx, e_idx) {
                free_boundary_pairs.push((
                    bot_outer_curves[e_idx].clone(),
                    top_outer_curves[e_idx].clone(),
                ));
            }
        }
        for (l_idx, inner_items) in inner_items_list.iter().enumerate() {
            for (e_idx, (eid, _, _, _, _)) in inner_items.iter().enumerate() {
                if edge_use_count.get(eid).copied().unwrap_or(0) == 1 {
                    free_boundary_pairs.push((
                        bot_inner_curves[l_idx][e_idx].clone(),
                        top_inner_curves[l_idx][e_idx].clone(),
                    ));
                }
            }
        }
    }

    for (c_bot, c_top) in free_boundary_pairs {
        let wall_fid = build_side_wall_face(model, work_shell, &c_bot, &c_top)?;
        all_faces.push(wall_fid);
    }

    let sew_cfg = SewConfig {
        max_tolerance: tol.max(1e-5),
        allow_flip_normals: true,
        split_t_junctions: true,
        ..SewConfig::default()
    };
    let report = sew_faces(model, &all_faces, &sew_cfg)?;
    if !report.free_edges.is_empty() || report.solids.len() != 1 {
        return Err(BrepError::OpenShell(format!(
            "thicken_open_shell failed to form a single watertight solid \
             (solids={}, free_edges={}, non_manifold_edges={})",
            report.solids.len(),
            report.free_edges.len(),
            report.non_manifold_edges.len()
        )));
    }

    let solid_id = report.solids[0];
    let _ = model.check_manifold_and_euler(solid_id)?;
    Ok(solid_id)
}

fn face_uv_domain(
    model: &BrepModel,
    face_id: FaceId,
    surf: &Surface,
) -> Result<ParameterDomain2d, BrepError> {
    if let Surface::Nurbs(ns) = surf {
        return Ok((ns.domain_u(), ns.domain_v()));
    }
    let (_, uv_bounds, _) = face_uv_loops_unwrapped(model, face_id)?;
    Ok(uv_bounds)
}

fn domain_aabb_3d(surf: &Surface, dom: ParameterDomain2d) -> ([f64; 3], [f64; 3]) {
    let ((u0, u1), (v0, v1)) = dom;
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for iu in 0..=4 {
        let u = u0 + (u1 - u0) * ((iu as f64) / 4.0);
        for iv in 0..=4 {
            let v = v0 + (v1 - v0) * ((iv as f64) / 4.0);
            if let Ok(p) = surf.try_eval(u, v) {
                for d in 0..3 {
                    mn[d] = mn[d].min(p[d]);
                    mx[d] = mx[d].max(p[d]);
                }
            }
        }
    }
    (mn, mx)
}

fn resolve_trim_t_range(
    curve: &Curve,
    t_range: Option<(f64, f64)>,
    bbox: ([f64; 3], [f64; 3]),
) -> Result<(f64, f64), BrepError> {
    if let Some(r) = t_range {
        return Ok(r);
    }
    match curve {
        Curve::Circle { .. } | Curve::Ellipse { .. } => Ok((0.0, TAU)),
        Curve::Nurbs(nc) => Ok(nc.domain()),
        Curve::Line { origin, dir } => {
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            let diag = norm3(sub3(bbox.1, bbox.0)).max(1.0);
            for ix in 0..2 {
                let x = if ix == 0 { bbox.0[0] } else { bbox.1[0] };
                for iy in 0..2 {
                    let y = if iy == 0 { bbox.0[1] } else { bbox.1[1] };
                    for iz in 0..2 {
                        let z = if iz == 0 { bbox.0[2] } else { bbox.1[2] };
                        let t = dot3(sub3([x, y, z], *origin), *dir);
                        t_min = t_min.min(t);
                        t_max = t_max.max(t);
                    }
                }
            }
            let pad = 0.5 * diag;
            Ok((t_min - pad, t_max + pad))
        }
    }
}

fn classify_point_side(
    opposing_surf: &Surface,
    opposing_sense: bool,
    point: [f64; 3],
) -> Result<bool, BrepError> {
    let (u, v) = opposing_surf.uv_project(point)?;
    let q = opposing_surf.try_eval(u, v)?;
    let raw_n = opposing_surf.try_normal(u, v)?;
    let n = if opposing_sense {
        raw_n
    } else {
        scale3(raw_n, -1.0)
    };
    Ok(dot3(sub3(point, q), n) >= 0.0)
}

fn build_face_from_trimmed_region(
    model: &mut BrepModel,
    shell_id: ShellId,
    surface: Surface,
    sense: bool,
    region: &TrimmedRegion2d,
) -> Result<FaceId, BrepError> {
    let outer_coedges = build_loop_from_trimmed_segments(model, &region.outer)?;
    let mut inner_loops = Vec::with_capacity(region.inners.len());
    for inner in &region.inners {
        inner_loops.push(build_loop_from_trimmed_segments(model, inner)?);
    }
    model.add_face_with_loops(shell_id, surface, sense, &outer_coedges, &inner_loops)
}

fn build_loop_from_trimmed_segments(
    model: &mut BrepModel,
    segs: &[TrimmedEdgeSegment],
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let active: Vec<&TrimmedEdgeSegment> = segs
        .iter()
        .filter(|s| !s.is_virtual_pole && s.curve3d.is_some())
        .collect();
    if active.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "trimmed region loop has no non-degenerate 3D edge segments".to_string(),
        ));
    }
    let mut verts = Vec::with_capacity(active.len());
    for seg in &active {
        verts.push(model.add_vertex(seg.start_p3)?);
    }
    let n = active.len();
    let mut coedges = Vec::with_capacity(n);
    for i in 0..n {
        let seg = active[i];
        let v_start = verts[i];
        let v_end = verts[(i + 1) % n];
        let curve = seg.curve3d.clone().ok_or_else(|| {
            BrepError::DegenerateTopology("missing 3D curve on trimmed segment".to_string())
        })?;
        let (e_start, e_end) = if seg.sense {
            (v_start, v_end)
        } else {
            (v_end, v_start)
        };
        let eid = model.add_edge(e_start, e_end, curve, seg.t_range);
        coedges.push((eid, seg.sense, Some(seg.pcurve.clone())));
    }
    Ok(coedges)
}

fn build_analytic_uv_rect_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    surf: Surface,
    sense: bool,
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> Result<FaceId, BrepError> {
    let (u0, u1) = u_dom;
    let (v0, v1) = v_dom;
    if u1 <= u0 + PARAM_TOL || v1 <= v0 + PARAM_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "degenerate UV rectangle [{u0}, {u1}] x [{v0}, {v1}]"
        )));
    }
    let du = u1 - u0;
    let dv = v1 - v0;

    let p00 = surf.try_eval(u0, v0)?;
    let p10 = surf.try_eval(u1, v0)?;
    let p11 = surf.try_eval(u1, v1)?;
    let p01 = surf.try_eval(u0, v1)?;

    let v00 = model.add_vertex(p00)?;
    let v10 = model.add_vertex(p10)?;
    let v11 = model.add_vertex(p11)?;
    let v01 = model.add_vertex(p01)?;

    let (c_bot, r_bot) = analytic_iso_v_curve(&surf, v0, (u0, u1))?;
    let (c_right, r_right) = analytic_iso_u_curve(&surf, u1, (v0, v1))?;
    let (c_top, r_top) = analytic_iso_v_curve(&surf, v1, (u0, u1))?;
    let (c_left, r_left) = analytic_iso_u_curve(&surf, u0, (v0, v1))?;

    let e0 = model.add_edge(v00, v10, c_bot, r_bot);
    let e1 = model.add_edge(v10, v11, c_right, r_right);
    let e2 = model.add_edge(v01, v11, c_top, r_top);
    let e3 = model.add_edge(v00, v01, c_left, r_left);

    let pc0 = Curve2d::Line {
        origin: [u0 - r_bot.0 * (du / (r_bot.1 - r_bot.0)), v0],
        dir: [du / (r_bot.1 - r_bot.0), 0.0],
    };
    let pc1 = Curve2d::Line {
        origin: [u1, v0 - r_right.0 * (dv / (r_right.1 - r_right.0))],
        dir: [0.0, dv / (r_right.1 - r_right.0)],
    };
    let pc2 = Curve2d::Line {
        origin: [u0 - r_top.0 * (du / (r_top.1 - r_top.0)), v1],
        dir: [du / (r_top.1 - r_top.0), 0.0],
    };
    let pc3 = Curve2d::Line {
        origin: [u0, v0 - r_left.0 * (dv / (r_left.1 - r_left.0))],
        dir: [0.0, dv / (r_left.1 - r_left.0)],
    };

    model.add_face_with_loops(
        shell_id,
        surf,
        sense,
        &[
            (e0, true, Some(pc0)),
            (e1, true, Some(pc1)),
            (e2, false, Some(pc2)),
            (e3, false, Some(pc3)),
        ],
        &[],
    )
}

fn analytic_iso_v_curve(
    surf: &Surface,
    v: f64,
    u_dom: (f64, f64),
) -> Result<(Curve, (f64, f64)), BrepError> {
    let (u0, u1) = u_dom;
    match surf {
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => {
            let p0 = add3(*origin, scale3(*v_axis, v));
            Ok((
                Curve::Line {
                    origin: p0,
                    dir: *u_axis,
                },
                (u0, u1),
            ))
        }
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let center = add3(*origin, scale3(*axis, v));
            Ok((
                Curve::Circle {
                    center,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    radius: *radius,
                },
                (u0, u1),
            ))
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let (sa, ca) = half_angle.sin_cos();
            let center = add3(*apex, scale3(*axis, v * ca));
            let r = (v * sa).abs();
            Ok((
                Curve::Circle {
                    center,
                    axis: *axis,
                    ref_dir: *ref_dir,
                    radius: r,
                },
                (u0, u1),
            ))
        }
        other => Err(BrepError::UnsupportedSurface(format!(
            "analytic_iso_v_curve does not support {:?}",
            other.kind()
        ))),
    }
}

fn analytic_iso_u_curve(
    surf: &Surface,
    u: f64,
    v_dom: (f64, f64),
) -> Result<(Curve, (f64, f64)), BrepError> {
    let (v0, v1) = v_dom;
    match surf {
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => {
            let p0 = add3(*origin, scale3(*u_axis, u));
            Ok((
                Curve::Line {
                    origin: p0,
                    dir: *v_axis,
                },
                (v0, v1),
            ))
        }
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            let base = add3(*origin, scale3(radial, *radius));
            Ok((
                Curve::Line {
                    origin: base,
                    dir: *axis,
                },
                (v0, v1),
            ))
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u.sin_cos();
            let (sa, ca) = half_angle.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            let dir = add3(scale3(*axis, ca), scale3(radial, sa));
            Ok((Curve::Line { origin: *apex, dir }, (v0, v1)))
        }
        other => Err(BrepError::UnsupportedSurface(format!(
            "analytic_iso_u_curve does not support {:?}",
            other.kind()
        ))),
    }
}

fn extend_nurbs_surface_tangential(
    ns: &NurbsSurface,
    side: SurfaceExtendSide,
    distance_mm: f64,
) -> Result<NurbsSurface, BrepError> {
    let pu = ns.degree_u();
    let pv = ns.degree_v();
    let nu = ns.num_u();
    let nv = ns.num_v();
    let src = ns.control_points();
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();

    let dehom = |pt: [f64; 4]| -> [f64; 3] { [pt[0] / pt[3], pt[1] / pt[3], pt[2] / pt[3]] };
    let unit_dir = |from: [f64; 3], to: [f64; 3]| -> Result<[f64; 3], BrepError> {
        let d = sub3(to, from);
        let l = norm3(d);
        if !l.is_finite() || l <= PARAM_TOL {
            return Err(BrepError::DegenerateTopology(
                "cannot tangentially extend NURBS surface across a degenerate boundary".to_string(),
            ));
        }
        Ok(scale3(d, 1.0 / l))
    };

    match side {
        SurfaceExtendSide::UMax => {
            let new_nu = nu + pu;
            let mut ctrl = Vec::with_capacity(new_nu * nv);
            ctrl.extend_from_slice(src);
            for step in 1..=pu {
                let frac = (step as f64) / (pu as f64);
                for j in 0..nv {
                    let prev = dehom(src[(nu - 2) * nv + j]);
                    let last_h = src[(nu - 1) * nv + j];
                    let last = dehom(last_h);
                    let w = last_h[3];
                    let dir = unit_dir(prev, last)?;
                    let p = add3(last, scale3(dir, distance_mm * frac));
                    ctrl.push([p[0] * w, p[1] * w, p[2] * w, w]);
                }
            }
            let ku = ns.knots_u();
            let mut new_ku = Vec::with_capacity(ku.len() + pu);
            new_ku.extend_from_slice(&ku[..nu]);
            new_ku.resize(new_ku.len() + pu, u1);
            let du = (u1 - u0) * 0.25;
            new_ku.resize(new_ku.len() + pu + 1, u1 + du);
            Ok(NurbsSurface::new(
                pu,
                pv,
                new_ku,
                ns.knots_v().to_vec(),
                new_nu,
                nv,
                ctrl,
            )?)
        }
        SurfaceExtendSide::UMin => {
            let new_nu = nu + pu;
            let mut ctrl = Vec::with_capacity(new_nu * nv);
            for step in (1..=pu).rev() {
                let frac = (step as f64) / (pu as f64);
                for j in 0..nv {
                    let first_h = src[j];
                    let first = dehom(first_h);
                    let next = dehom(src[nv + j]);
                    let w = first_h[3];
                    let dir = unit_dir(next, first)?;
                    let p = add3(first, scale3(dir, distance_mm * frac));
                    ctrl.push([p[0] * w, p[1] * w, p[2] * w, w]);
                }
            }
            ctrl.extend_from_slice(src);
            let ku = ns.knots_u();
            let du = (u1 - u0) * 0.25;
            let mut new_ku = Vec::with_capacity(ku.len() + pu);
            new_ku.resize(pu + 1, u0 - du);
            new_ku.resize(new_ku.len() + pu, u0);
            new_ku.extend_from_slice(&ku[(pu + 1)..]);
            Ok(NurbsSurface::new(
                pu,
                pv,
                new_ku,
                ns.knots_v().to_vec(),
                new_nu,
                nv,
                ctrl,
            )?)
        }
        SurfaceExtendSide::VMax => {
            let new_nv = nv + pv;
            let mut ctrl = Vec::with_capacity(nu * new_nv);
            for i in 0..nu {
                let row = &src[i * nv..(i + 1) * nv];
                ctrl.extend_from_slice(row);
                let prev = dehom(row[nv - 2]);
                let last_h = row[nv - 1];
                let last = dehom(last_h);
                let w = last_h[3];
                let dir = unit_dir(prev, last)?;
                for step in 1..=pv {
                    let frac = (step as f64) / (pv as f64);
                    let p = add3(last, scale3(dir, distance_mm * frac));
                    ctrl.push([p[0] * w, p[1] * w, p[2] * w, w]);
                }
            }
            let kv = ns.knots_v();
            let dv = (v1 - v0) * 0.25;
            let mut new_kv = Vec::with_capacity(kv.len() + pv);
            new_kv.extend_from_slice(&kv[..nv]);
            new_kv.resize(new_kv.len() + pv, v1);
            new_kv.resize(new_kv.len() + pv + 1, v1 + dv);
            Ok(NurbsSurface::new(
                pu,
                pv,
                ns.knots_u().to_vec(),
                new_kv,
                nu,
                new_nv,
                ctrl,
            )?)
        }
        SurfaceExtendSide::VMin => {
            let new_nv = nv + pv;
            let mut ctrl = Vec::with_capacity(nu * new_nv);
            for i in 0..nu {
                let row = &src[i * nv..(i + 1) * nv];
                let first_h = row[0];
                let first = dehom(first_h);
                let next = dehom(row[1]);
                let w = first_h[3];
                let dir = unit_dir(next, first)?;
                for step in (1..=pv).rev() {
                    let frac = (step as f64) / (pv as f64);
                    let p = add3(first, scale3(dir, distance_mm * frac));
                    ctrl.push([p[0] * w, p[1] * w, p[2] * w, w]);
                }
                ctrl.extend_from_slice(row);
            }
            let kv = ns.knots_v();
            let dv = (v1 - v0) * 0.25;
            let mut new_kv = Vec::with_capacity(kv.len() + pv);
            new_kv.resize(pv + 1, v0 - dv);
            new_kv.resize(new_kv.len() + pv, v0);
            new_kv.extend_from_slice(&kv[(pv + 1)..]);
            Ok(NurbsSurface::new(
                pu,
                pv,
                ns.knots_u().to_vec(),
                new_kv,
                nu,
                new_nv,
                ctrl,
            )?)
        }
    }
}

fn build_full_nurbs_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    surf: NurbsSurface,
    sense: bool,
) -> Result<FaceId, BrepError> {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let du = u1 - u0;
    let dv = v1 - v0;

    let v00 = model.add_vertex(surf.eval(u0, v0)?)?;
    let v10 = model.add_vertex(surf.eval(u1, v0)?)?;
    let v11 = model.add_vertex(surf.eval(u1, v1)?)?;
    let v01 = model.add_vertex(surf.eval(u0, v1)?)?;

    let e0 = model.add_edge(v00, v10, Curve::Nurbs(surf.isocurve_v(v0)?), (u0, u1));
    let e1 = model.add_edge(v10, v11, Curve::Nurbs(surf.isocurve_u(u1)?), (v0, v1));
    let e2 = model.add_edge(v01, v11, Curve::Nurbs(surf.isocurve_v(v1)?), (u0, u1));
    let e3 = model.add_edge(v00, v01, Curve::Nurbs(surf.isocurve_u(u0)?), (v0, v1));

    model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        sense,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                true,
                Some(Curve2d::Line {
                    origin: [u1, v0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e2,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e3,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )
}

type CoedgeTuple = (EdgeId, bool, Option<Curve2d>);
type CoedgeSnap = (EdgeId, bool, Option<Curve2d>, Curve, (f64, f64));
type OffsetFaceBuild = (FaceId, Vec<NurbsCurve>, Vec<Vec<NurbsCurve>>);
type OffsetLoopBuild = (Vec<CoedgeTuple>, Vec<NurbsCurve>);

#[allow(clippy::too_many_arguments)]
fn build_offset_face_with_boundary_curves(
    model: &mut BrepModel,
    shell_id: ShellId,
    orig_surf: &Surface,
    off_surf: &Surface,
    signed_dist: f64,
    new_sense: bool,
    reverse_loop: bool,
    outer_items: &[CoedgeSnap],
    inner_items_list: &[Vec<CoedgeSnap>],
) -> Result<OffsetFaceBuild, BrepError> {
    let (outer_coedges, outer_curves) = build_offset_loop(
        model,
        orig_surf,
        off_surf,
        signed_dist,
        reverse_loop,
        outer_items,
    )?;

    let mut inner_coedges_list = Vec::with_capacity(inner_items_list.len());
    let mut inner_curves_list = Vec::with_capacity(inner_items_list.len());
    for items in inner_items_list {
        let (ces, curves) =
            build_offset_loop(model, orig_surf, off_surf, signed_dist, reverse_loop, items)?;
        inner_coedges_list.push(ces);
        inner_curves_list.push(curves);
    }
    let fid = model.add_face_with_loops(
        shell_id,
        off_surf.clone(),
        new_sense,
        &outer_coedges,
        &inner_coedges_list,
    )?;
    Ok((fid, outer_curves, inner_curves_list))
}

fn build_offset_loop(
    model: &mut BrepModel,
    orig_surf: &Surface,
    off_surf: &Surface,
    signed_dist: f64,
    reverse_loop: bool,
    items: &[CoedgeSnap],
) -> Result<OffsetLoopBuild, BrepError> {
    // Build one oriented 3D curve and matching NurbsCurve on `off_surf` per original coedge.
    let n = items.len();
    let mut curve_entries: Vec<(Curve, (f64, f64), NurbsCurve)> = Vec::with_capacity(n);
    for (_, ce_sense, _, orig_curve, (t0, t1)) in items {
        curve_entries.push(offset_boundary_curve_exact(
            orig_surf,
            signed_dist,
            orig_curve,
            (*t0, *t1),
            *ce_sense,
        )?);
    }

    let mut verts = Vec::with_capacity(n);
    for (_, _, nc) in &curve_entries {
        let p0 = nc.eval(nc.domain().0)?;
        verts.push(model.add_vertex(p0)?);
    }

    let mut coedges = Vec::with_capacity(n);
    let mut oriented_nurbs = Vec::with_capacity(n);
    for (i, (curve3d, t_range, nc)) in curve_entries.into_iter().enumerate() {
        let v_start = verts[i];
        let v_end = verts[(i + 1) % n];
        let pcurve = build_synchronized_pcurve(off_surf, &curve3d, t_range, None)?;
        let eid = model.add_edge(v_start, v_end, curve3d, t_range);
        coedges.push((eid, true, Some(pcurve)));
        oriented_nurbs.push(nc);
    }

    if reverse_loop {
        coedges.reverse();
        for ce in &mut coedges {
            ce.1 = !ce.1;
        }
    }

    Ok((coedges, oriented_nurbs))
}

fn offset_boundary_curve_exact(
    orig_surf: &Surface,
    signed_dist: f64,
    curve: &Curve,
    t_range: (f64, f64),
    ce_sense: bool,
) -> Result<(Curve, (f64, f64), NurbsCurve), BrepError> {
    let (t_start, t_end) = if ce_sense {
        (t_range.0, t_range.1)
    } else {
        (t_range.1, t_range.0)
    };

    // Exact analytic offset for straight lines on planes, cylinders, and cones.
    if matches!(curve, Curve::Line { .. })
        && matches!(
            orig_surf,
            Surface::Plane { .. } | Surface::Cylinder { .. } | Surface::Cone { .. }
        )
    {
        let p0 = offset_point_on_surface(orig_surf, curve.try_eval(t_start)?, signed_dist)?;
        let p1 = offset_point_on_surface(orig_surf, curve.try_eval(t_end)?, signed_dist)?;
        let nc = NurbsCurve::from_cartesian_weights(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            &[p0, p1],
            &[1.0, 1.0],
        )?;
        let (c3, tr) = simplify_nurbs_to_line_or_nurbs(&nc)?;
        return Ok((c3, tr, nc));
    }

    // Exact analytic offset for circles on planes and cylinders.
    if let Curve::Circle {
        center,
        axis,
        ref_dir,
        radius,
    } = curve
    {
        match orig_surf {
            Surface::Plane { normal, .. } => {
                let off_center = add3(*center, scale3(*normal, signed_dist));
                let sweep = t_end - t_start;
                let y_axis = cross3(*axis, *ref_dir);
                let nc =
                    NurbsCurve::circle_arc(off_center, *ref_dir, y_axis, *radius, t_start, sweep)?;
                let (c_axis, c_t0, c_t1) = if sweep >= 0.0 {
                    (*axis, t_start, t_end)
                } else {
                    (scale3(*axis, -1.0), -t_start, -t_end)
                };
                let c3 = Curve::Circle {
                    center: off_center,
                    axis: c_axis,
                    ref_dir: *ref_dir,
                    radius: *radius,
                };
                return Ok((c3, (c_t0, c_t1), nc));
            }
            Surface::Cylinder { .. } => {
                let new_r = *radius + signed_dist;
                if !new_r.is_finite() || new_r <= 0.0 {
                    return Err(BrepError::SelfIntersectingOffset(format!(
                        "offset cylindrical boundary circle radius must stay positive, got {new_r}"
                    )));
                }
                let sweep = t_end - t_start;
                let y_axis = cross3(*axis, *ref_dir);
                let nc = NurbsCurve::circle_arc(*center, *ref_dir, y_axis, new_r, t_start, sweep)?;
                let (c_axis, c_t0, c_t1) = if sweep >= 0.0 {
                    (*axis, t_start, t_end)
                } else {
                    (scale3(*axis, -1.0), -t_start, -t_end)
                };
                let c3 = Curve::Circle {
                    center: *center,
                    axis: c_axis,
                    ref_dir: *ref_dir,
                    radius: new_r,
                };
                return Ok((c3, (c_t0, c_t1), nc));
            }
            _ => {}
        }
    }

    // General fallback: sample and interpolate offset points on NURBS / general curved surfaces.
    let n_samples = 17usize;
    let mut pts = Vec::with_capacity(n_samples);
    for k in 0..n_samples {
        let frac = (k as f64) / ((n_samples - 1) as f64);
        let t = t_start + (t_end - t_start) * frac;
        let p = curve.try_eval(t)?;
        pts.push(offset_point_on_surface(orig_surf, p, signed_dist)?);
    }
    let deg = 3.min(n_samples - 1);
    let nc = NurbsCurve::interpolate(&pts, deg)?;
    let (c3, tr) = simplify_nurbs_to_line_or_nurbs(&nc)?;
    Ok((c3, tr, nc))
}

fn offset_point_on_surface(
    surf: &Surface,
    point: [f64; 3],
    signed_dist: f64,
) -> Result<[f64; 3], BrepError> {
    if signed_dist == 0.0 {
        return Ok(point);
    }
    let (u, v) = surf.uv_project(point)?;
    let n = surf.try_normal(u, v)?;
    Ok(add3(point, scale3(n, signed_dist)))
}

fn simplify_nurbs_to_line_or_nurbs(nc: &NurbsCurve) -> Result<(Curve, (f64, f64)), BrepError> {
    if nc.degree() == 1 && nc.num_control_points() == 2 {
        let (u0, u1) = nc.domain();
        let p0 = nc.eval(u0)?;
        let p1 = nc.eval(u1)?;
        let seg = sub3(p1, p0);
        let len = norm3(seg);
        if len > PARAM_TOL {
            return Ok((
                Curve::Line {
                    origin: p0,
                    dir: scale3(seg, 1.0 / len),
                },
                (0.0, len),
            ));
        }
    }
    Ok((Curve::Nurbs(nc.clone()), nc.domain()))
}

fn build_side_wall_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    c_bot: &NurbsCurve,
    c_top: &NurbsCurve,
) -> Result<FaceId, BrepError> {
    let surf =
        NurbsSurface::interpolate_g2(&[c_bot.clone(), c_top.clone()], None, None, None, None)?;
    build_full_nurbs_face(model, shell_id, surf, true)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use cadr_nurbs::{NurbsCurve, NurbsSurface};

    use super::{SurfaceExtendSide, extend_surface, thicken_open_shell, trim_mutual_surfaces};
    use crate::error::BrepError;
    use crate::surface::{Curve, Curve2d, Surface, norm3, sub3};
    use crate::topology::BrepModel;

    fn make_planar_rect_face(
        model: &mut BrepModel,
        origin: [f64; 3],
        normal: [f64; 3],
        u_hint: [f64; 3],
        u_dom: (f64, f64),
        v_dom: (f64, f64),
    ) -> Result<crate::FaceId, BrepError> {
        let (_, shell_id) = model.create_solid_shell();
        let plane = Surface::plane_with_u(origin, normal, u_hint)?;
        super::build_analytic_uv_rect_face(model, shell_id, plane, true, u_dom, v_dom)
    }

    #[test]
    fn extend_and_thicken_open_shell_produces_watertight_solid() -> Result<(), BrepError> {
        // 1. Extend a 4x3 planar face along UMax by 2 mm -> 6x3 planar face, then thicken by 2 mm.
        let mut model = BrepModel::new();
        let base_face = make_planar_rect_face(
            &mut model,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            (0.0, 4.0),
            (0.0, 3.0),
        )?;
        let extended_face = extend_surface(&mut model, base_face, SurfaceExtendSide::UMax, 2.0)?;
        let solid_id = thicken_open_shell(&mut model, &[extended_face], 2.0, false, 1e-4)?;

        let topo = model.check_manifold_and_euler(solid_id)?;
        assert_eq!(topo.euler_characteristic, 2);
        assert_eq!(topo.genus, 0);
        let props = model.mass_properties(solid_id, 1.0)?;
        let expected_vol = 6.0 * 3.0 * 2.0;
        assert!(
            (props.volume - expected_vol).abs() / expected_vol < 0.01,
            "thickened planar plate volume {} != expected {}",
            props.volume,
            expected_vol
        );

        // 2. Extend a cylindrical quarter-shell axially by 2 mm (height 3 -> 5), then symmetrically
        //    thicken by 1 mm (R_in = 4.5, R_out = 5.5) -> exact volume = (pi/4)*(5.5^2 - 4.5^2)*5.
        let mut cmodel = BrepModel::new();
        let (_, cshell) = cmodel.create_solid_shell();
        let cyl = Surface::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 5.0)?;
        let cyl_face = super::build_analytic_uv_rect_face(
            &mut cmodel,
            cshell,
            cyl,
            true,
            (0.0, FRAC_PI_2),
            (0.0, 3.0),
        )?;
        let cyl_ext = extend_surface(&mut cmodel, cyl_face, SurfaceExtendSide::VMax, 2.0)?;
        let cyl_solid = thicken_open_shell(&mut cmodel, &[cyl_ext], 1.0, true, 1e-3)?;
        let ctopo = cmodel.check_manifold_and_euler(cyl_solid)?;
        assert_eq!(ctopo.euler_characteristic, 2);
        assert_eq!(ctopo.genus, 0);
        let cprops = cmodel.mass_properties(cyl_solid, 1.0)?;
        let exp_cyl_vol = 0.25 * std::f64::consts::PI * (5.5_f64.powi(2) - 4.5_f64.powi(2)) * 5.0;
        assert!(
            (cprops.volume - exp_cyl_vol).abs() / exp_cyl_vol < 0.01,
            "thickened cylindrical shell volume {} != expected {}",
            cprops.volume,
            exp_cyl_vol
        );

        // 3. Extend a NURBS patch tangentially by 1.5 mm and verify endpoint extension length.
        let mut nmodel = BrepModel::new();
        let (_, nshell) = nmodel.create_solid_shell();
        let arc = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
        )?;
        let ns = NurbsSurface::extrude_curve(&arc, [0.0, 0.0, 1.0], 2.0)?;
        let nface = super::build_full_nurbs_face(&mut nmodel, nshell, ns, true)?;
        let next_face = extend_surface(&mut nmodel, nface, SurfaceExtendSide::VMax, 1.5)?;
        let ext_face = nmodel
            .faces
            .get(next_face)
            .ok_or_else(|| BrepError::InvalidEntityId("missing extended NURBS face".to_string()))?;
        let Surface::Nurbs(ref ext_ns) = ext_face.surface else {
            return Err(BrepError::UnsupportedSurface("expected NURBS".to_string()));
        };
        let (eu0, _) = ext_ns.domain_u();
        let (_, ev1) = ext_ns.domain_v();
        let p_tip = ext_ns.eval(eu0, ev1)?;
        assert!(norm3(sub3(p_tip, [4.0, 0.0, 3.5])) < 1e-10);

        // 4. Mutual surface trim of two orthogonal crossing planar faces.
        let mut tmodel = BrepModel::new();
        let fa = make_planar_rect_face(
            &mut tmodel,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            (-2.0, 2.0),
            (-2.0, 2.0),
        )?;
        let fb = make_planar_rect_face(
            &mut tmodel,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            (-2.0, 2.0),
            (-2.0, 2.0),
        )?;
        let (ka, kb) = trim_mutual_surfaces(&mut tmodel, fa, fb, true, true, 1e-6)?;
        assert_eq!(ka.len(), 1);
        assert_eq!(kb.len(), 1);

        // Suppress unused import warnings in tests.
        let _ = (
            Curve::line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            Curve2d::line([0.0, 0.0], [1.0, 0.0])?,
        );
        Ok(())
    }
}
