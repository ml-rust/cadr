//! Analytic Hidden Line Removal (HLR), 2D crossing splitting, and visibility classification.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use cadr_brep::{BrepError, BrepModel, Curve, EdgeId, FaceId, SolidId, Surface, SurfaceKind};
use cadr_predicates::{Orientation, orient2d, segments_intersect_2d};

use crate::bvh::{
    Bvh, angle_in_domain, circle_segments, curve_arc_sampling, curve_radius_hint, edge_endpoints,
    quadric_uv_bounds, tessellate_solid_occluders,
};
use crate::error::HlrError;
use crate::projection::{
    Aabb2, Aabb3, SectionPlane, SectionVolume, ViewProjection, add3, cross3, dot3, lerp3, norm3,
    scale3, sub3,
};
use crate::section::{CutLoop, point_strictly_inside_ring_2d, slice_solids};

/// Visibility classification of a projected 2D vector segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegmentVisibility {
    /// Segment lies on the active section cut plane.
    Cut,
    /// Segment is directly visible from the camera without occlusion.
    Visible,
    /// Segment is occluded by foreground solid geometry.
    Hidden,
}

/// Alias for [`SegmentVisibility`].
pub type LineVisibility = SegmentVisibility;

/// Topological or analytic origin of a projected 2D drawing segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeOrigin {
    /// Segment originated from a topological B-Rep edge.
    BrepEdge(EdgeId),
    /// Segment originated from an analytic silhouette curve on a curved surface.
    Silhouette(FaceId),
    /// Segment originated from a section cut contour on a solid.
    SectionCut(SolidId),
}

/// Configuration parameters controlling HLR tessellation, silhouettes, and segment merging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HlrConfig {
    /// Chordal deviation tolerance for curved surfaces and edge sampling.
    pub chord_tol: f64,
    /// Minimum sample count for analytic silhouette curves.
    pub silhouette_samples: usize,
    /// Maximum angular deviation (radians) for merging contiguous collinear sub-segments.
    pub collinear_angle_tol: f64,
    /// Maximum endpoint gap for merging contiguous sub-segments.
    pub merge_gap_tol: f64,
    /// Whether `Hidden` segments are retained in [`ProjectedDrawing::segments`].
    pub include_hidden: bool,
}

impl Default for HlrConfig {
    #[inline]
    fn default() -> Self {
        Self {
            chord_tol: 1e-2,
            silhouette_samples: 32,
            collinear_angle_tol: 1e-6,
            merge_gap_tol: 1e-6,
            include_hidden: true,
        }
    }
}

/// Projected 2D drawing segment with visibility classification, topological origin, and depth range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedSegment {
    /// Start point in 2D projected drawing coordinates.
    pub a: [f64; 2],
    /// End point in 2D projected drawing coordinates.
    pub b: [f64; 2],
    /// Visibility classification (`Cut`, `Visible`, or `Hidden`).
    pub visibility: SegmentVisibility,
    /// Topological or analytic source of this segment.
    pub origin: EdgeOrigin,
    /// Minimum and maximum view-space depth `(min_depth, max_depth)` along the segment.
    pub depth_range: (f64, f64),
}

/// Complete 2D technical vector drawing produced by [`compute_hlr`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedDrawing {
    /// Closed section cut loops when a [`SectionVolume`] was supplied.
    pub cut_loops: Vec<CutLoop>,
    /// Classified 2D drawing segments.
    pub segments: Vec<ProjectedSegment>,
    /// Bounding box enclosing all emitted segments and cut loops.
    pub bounds: Aabb2,
}

#[derive(Debug, Clone)]
struct CandidateSegment {
    a2: [f64; 2],
    b2: [f64; 2],
    aabb2: Aabb2,
    p3_a: [f64; 3],
    p3_b: [f64; 3],
    depth_a: f64,
    depth_b: f64,
    origin: EdgeOrigin,
    ignore_faces: Vec<FaceId>,
    is_cut: bool,
}

/// Computes analytic Hidden Line Removal and optional section slicing for `solids` viewed by `view`.
pub fn compute_hlr(
    model: &BrepModel,
    solids: &[SolidId],
    view: &ViewProjection,
    section: Option<&SectionVolume>,
    config: &HlrConfig,
) -> Result<ProjectedDrawing, HlrError> {
    validate_config(config)?;
    for &solid_id in solids {
        if !model.solids.contains(solid_id) {
            return Err(BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")).into());
        }
    }

    // 1. Run section slicing if an active SectionVolume is present.
    let mut candidates = Vec::new();
    let mut cut_loops = Vec::new();
    let mut cut_plane_eff: Option<SectionPlane> = None;

    if let Some(vol) = section {
        let eff_origin = add3(vol.plane.origin, scale3(vol.plane.normal, vol.front_offset));
        let eff_plane = SectionPlane {
            origin: eff_origin,
            ..vol.plane
        };
        let sec_res = slice_solids(model, solids, &eff_plane, config.chord_tol)?;
        for lp in &sec_res.loops {
            let n = lp.world_points.len();
            for i in 0..n {
                let p3_a = lp.world_points[i];
                let p3_b = lp.world_points[(i + 1) % n];
                push_projected_candidate(
                    view,
                    p3_a,
                    p3_b,
                    EdgeOrigin::SectionCut(lp.solid),
                    Vec::new(),
                    true,
                    &mut candidates,
                )?;
            }
        }
        cut_loops = sec_res.loops;
        cut_plane_eff = Some(eff_plane);
    }

    // 2. Build clipped SAH BVH across all solids.
    let mut bvh_tris = Vec::new();
    for &solid_id in solids {
        let tris = tessellate_solid_occluders(model, solid_id, config.chord_tol, section)?;
        bvh_tris.extend(tris);
    }
    let bvh = Bvh::build(bvh_tris);
    let ortho_start_depth = compute_ortho_start_depth(view, bvh.root_bounds());

    // 3 & 4. Extract sharp B-Rep edges and analytic silhouettes, clipped and projected to 2D.
    extract_brep_edges(model, solids, view, section, config, &mut candidates)?;
    extract_analytic_silhouettes(model, solids, view, section, config, &mut candidates)?;

    // 5. Split non-cut projected segments at all 2D crossings / T-junctions.
    // 6. Classify every split sub-segment midpoint via BVH + section cap occlusion.
    let mut classified = Vec::with_capacity(candidates.len());
    let mut cut_loops_by_solid: HashMap<SolidId, Vec<&CutLoop>> = HashMap::new();
    for lp in &cut_loops {
        cut_loops_by_solid.entry(lp.solid).or_default().push(lp);
    }

    for (idx, seg) in candidates.iter().enumerate() {
        if seg.is_cut {
            classified.push(ProjectedSegment {
                a: seg.a2,
                b: seg.b2,
                visibility: SegmentVisibility::Cut,
                origin: seg.origin,
                depth_range: (seg.depth_a.min(seg.depth_b), seg.depth_a.max(seg.depth_b)),
            });
            continue;
        }

        let split_ts = collect_2d_splits(idx, seg, &candidates)?;
        for pair in split_ts.windows(2) {
            let t0 = pair[0];
            let t1 = pair[1];
            if t1 - t0 <= 1e-9 {
                continue;
            }
            let sub_a2 = lerp2(seg.a2, seg.b2, t0);
            let sub_b2 = lerp2(seg.a2, seg.b2, t1);
            if (sub_b2[0] - sub_a2[0]).hypot(sub_b2[1] - sub_a2[1]) <= 1e-12 {
                continue;
            }
            let (_, depth_a) = eval_3d_at_2d_param(view.is_perspective(), seg, t0);
            let (_, depth_b) = eval_3d_at_2d_param(view.is_perspective(), seg, t1);
            let t_mid = 0.5 * (t0 + t1);
            let (p3_mid, depth_mid) = eval_3d_at_2d_param(view.is_perspective(), seg, t_mid);

            let occluded = is_midpoint_occluded(
                model,
                view,
                &bvh,
                ortho_start_depth,
                p3_mid,
                depth_mid,
                &seg.ignore_faces,
                cut_plane_eff.as_ref(),
                &cut_loops_by_solid,
            )?;

            let visibility = if occluded {
                SegmentVisibility::Hidden
            } else {
                SegmentVisibility::Visible
            };
            if visibility == SegmentVisibility::Hidden && !config.include_hidden {
                continue;
            }
            classified.push(ProjectedSegment {
                a: sub_a2,
                b: sub_b2,
                visibility,
                origin: seg.origin,
                depth_range: (depth_a.min(depth_b), depth_a.max(depth_b)),
            });
        }
    }

    // 7. Merge contiguous collinear sub-segments of identical (origin, visibility) and compute bounds.
    let merged = merge_collinear_segments(classified, config);
    let mut bounds = Aabb2::EMPTY;
    for seg in &merged {
        bounds.expand_point(seg.a);
        bounds.expand_point(seg.b);
    }
    for lp in &cut_loops {
        for &wp in &lp.world_points {
            let (p2, _) = view.project_point(wp)?;
            bounds.expand_point(p2);
        }
    }

    Ok(ProjectedDrawing {
        cut_loops,
        segments: merged,
        bounds,
    })
}

fn validate_config(config: &HlrConfig) -> Result<(), HlrError> {
    if !config.chord_tol.is_finite() || config.chord_tol <= 0.0 {
        return Err(HlrError::InvalidGeometry(format!(
            "HlrConfig::chord_tol must be finite and positive, got {}",
            config.chord_tol
        )));
    }
    if config.silhouette_samples < 4 {
        return Err(HlrError::InvalidGeometry(format!(
            "HlrConfig::silhouette_samples must be at least 4, got {}",
            config.silhouette_samples
        )));
    }
    if !config.collinear_angle_tol.is_finite() || config.collinear_angle_tol < 0.0 {
        return Err(HlrError::InvalidGeometry(
            "HlrConfig::collinear_angle_tol must be finite and non-negative".to_string(),
        ));
    }
    if !config.merge_gap_tol.is_finite() || config.merge_gap_tol < 0.0 {
        return Err(HlrError::InvalidGeometry(
            "HlrConfig::merge_gap_tol must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

fn compute_ortho_start_depth(view: &ViewProjection, root_bounds: Option<Aabb3>) -> f64 {
    if view.is_perspective() {
        return 0.0;
    }
    let Some(bb) = root_bounds else {
        return 0.0;
    };
    let mut min_depth = f64::INFINITY;
    let eye = view.eye();
    let fwd = view.forward();
    for sx in [bb.min[0], bb.max[0]] {
        for sy in [bb.min[1], bb.max[1]] {
            for sz in [bb.min[2], bb.max[2]] {
                let d = dot3(sub3([sx, sy, sz], eye), fwd);
                min_depth = min_depth.min(d);
            }
        }
    }
    if min_depth.is_finite() {
        min_depth - 1.0
    } else {
        0.0
    }
}

fn push_projected_candidate(
    view: &ViewProjection,
    p3_a: [f64; 3],
    p3_b: [f64; 3],
    origin: EdgeOrigin,
    ignore_faces: Vec<FaceId>,
    is_cut: bool,
    out: &mut Vec<CandidateSegment>,
) -> Result<(), HlrError> {
    let (a2, depth_a) = view.project_point(p3_a)?;
    let (b2, depth_b) = view.project_point(p3_b)?;
    if (b2[0] - a2[0]).hypot(b2[1] - a2[1]) <= 1e-12 {
        return Ok(());
    }
    let aabb2 = Aabb2 {
        min: [a2[0].min(b2[0]), a2[1].min(b2[1])],
        max: [a2[0].max(b2[0]), a2[1].max(b2[1])],
    };
    out.push(CandidateSegment {
        a2,
        b2,
        aabb2,
        p3_a,
        p3_b,
        depth_a,
        depth_b,
        origin,
        ignore_faces,
        is_cut,
    });
    Ok(())
}

fn clip_and_push_edge_segment(
    view: &ViewProjection,
    p3_a: [f64; 3],
    p3_b: [f64; 3],
    section: Option<&SectionVolume>,
    origin: EdgeOrigin,
    ignore_faces: Vec<FaceId>,
    out: &mut Vec<CandidateSegment>,
) -> Result<(), HlrError> {
    let (ca, cb) = if let Some(vol) = section {
        let Some((pa, pb, _, _)) = vol.clip_segment_3d(p3_a, p3_b) else {
            return Ok(());
        };
        let da = (vol.plane.signed_distance(pa) - vol.front_offset).abs();
        let db = (vol.plane.signed_distance(pb) - vol.front_offset).abs();
        if da <= 1e-9 && db <= 1e-9 {
            return Ok(());
        }
        (pa, pb)
    } else {
        (p3_a, p3_b)
    };
    push_projected_candidate(view, ca, cb, origin, ignore_faces, false, out)
}

fn extract_brep_edges(
    model: &BrepModel,
    solids: &[SolidId],
    view: &ViewProjection,
    section: Option<&SectionVolume>,
    config: &HlrConfig,
    out: &mut Vec<CandidateSegment>,
) -> Result<(), HlrError> {
    let mut seen_edges = HashSet::new();
    for &solid_id in solids {
        let solid = model
            .solids
            .get(solid_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
        for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
            let sh = model
                .shells
                .get(sh_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sh_id:?}")))?;
            for &face_id in &sh.faces {
                let face = model.faces.get(face_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {face_id:?}"))
                })?;
                for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied())
                {
                    for ce_id in model.loop_coedges(lid)? {
                        let ce = model.coedges.get(ce_id).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                        })?;
                        if !seen_edges.insert(ce.edge) {
                            continue;
                        }
                        process_single_brep_edge(model, ce.edge, view, section, config, out)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn process_single_brep_edge(
    model: &BrepModel,
    edge_id: EdgeId,
    view: &ViewProjection,
    section: Option<&SectionVolume>,
    config: &HlrConfig,
    out: &mut Vec<CandidateSegment>,
) -> Result<(), HlrError> {
    let edge = model
        .edges
        .get(edge_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;
    let radial = model.edge_coedges(edge_id)?;
    let mut incident_faces = Vec::with_capacity(radial.len());

    for &ce_id in &radial {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let lp = model.loops.get(ce.face_loop).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
        })?;
        incident_faces.push(lp.face);
    }

    let (p_start, p_end) = edge_endpoints(model, edge)?;

    // Suppress smooth internal seam edges on quadrics where both coedges belong to the same smooth face
    // or span a G1-continuous quadric split.
    if radial.len() == 2 {
        let f0 = incident_faces[0];
        let f1 = incident_faces[1];
        let face0 = model
            .faces
            .get(f0)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f0:?}")))?;
        if f0 == f1 && face0.surface.kind() != SurfaceKind::Plane {
            return Ok(());
        }
        if f0 != f1 {
            let face1 = model
                .faces
                .get(f1)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f1:?}")))?;
            if face0.surface.kind() != SurfaceKind::Plane
                && face1.surface.kind() != SurfaceKind::Plane
            {
                let mid = lerp3(p_start, p_end, 0.5);
                let (u0, v0) = face0.surface.uv_project(mid)?;
                let (u1, v1) = face1.surface.uv_project(mid)?;
                if dot3(face0.face_normal_at(u0, v0), face1.face_normal_at(u1, v1)) >= 1.0 - 1e-5 {
                    return Ok(());
                }
            }
        }
    }

    incident_faces.sort_unstable();
    incident_faces.dedup();

    let origin = EdgeOrigin::BrepEdge(edge_id);
    match curve_radius_hint(&edge.curve) {
        None => {
            clip_and_push_edge_segment(view, p_start, p_end, section, origin, incident_faces, out)?;
        }
        Some(radius) => {
            let (t0, span, n_seg) =
                curve_arc_sampling(edge, p_start, p_end, radius, config.chord_tol)?;
            let is_closed = edge.start == edge.end;
            for k in 0..n_seg {
                let pa = if k == 0 {
                    p_start
                } else {
                    edge.curve.eval(t0 + (k as f64 / n_seg as f64) * span)
                };
                let pb = if k + 1 == n_seg {
                    if is_closed { p_start } else { p_end }
                } else {
                    edge.curve.eval(t0 + ((k + 1) as f64 / n_seg as f64) * span)
                };
                clip_and_push_edge_segment(
                    view,
                    pa,
                    pb,
                    section,
                    origin,
                    incident_faces.clone(),
                    out,
                )?;
            }
        }
    }
    Ok(())
}

fn extract_analytic_silhouettes(
    model: &BrepModel,
    solids: &[SolidId],
    view: &ViewProjection,
    section: Option<&SectionVolume>,
    config: &HlrConfig,
    out: &mut Vec<CandidateSegment>,
) -> Result<(), HlrError> {
    for &solid_id in solids {
        let solid = model
            .solids
            .get(solid_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
        for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
            let sh = model
                .shells
                .get(sh_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sh_id:?}")))?;
            for &face_id in &sh.faces {
                let face = model.faces.get(face_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {face_id:?}"))
                })?;
                match &face.surface {
                    Surface::Cylinder {
                        origin,
                        axis,
                        ref_dir,
                        radius,
                    } => {
                        let dom = quadric_uv_bounds(model, face, config.chord_tol)?;
                        let angles =
                            cylinder_silhouette_angles(view, *origin, *axis, *ref_dir, *radius);
                        for u_sil in angles {
                            if !dom.is_full_u && !angle_in_domain(u_sil, dom.u_min, dom.u_max) {
                                continue;
                            }
                            let pa = face.surface.eval(u_sil, dom.v_min);
                            let pb = face.surface.eval(u_sil, dom.v_max);
                            clip_and_push_edge_segment(
                                view,
                                pa,
                                pb,
                                section,
                                EdgeOrigin::Silhouette(face_id),
                                vec![face_id],
                                out,
                            )?;
                        }
                    }
                    Surface::Sphere { center, radius, .. } => {
                        let dom = quadric_uv_bounds(model, face, config.chord_tol)?;
                        if let Some((c_cir, n_cir, r_cir)) =
                            sphere_silhouette_circle(view, *center, *radius)
                        {
                            let circle = Curve::circle(c_cir, n_cir, None, r_cir)?;
                            let n_seg = config
                                .silhouette_samples
                                .max(circle_segments(r_cir, config.chord_tol));
                            for k in 0..n_seg {
                                let pa = circle.eval((k as f64 / n_seg as f64) * TAU);
                                let pb = circle.eval(((k + 1) as f64 / n_seg as f64) * TAU);
                                let mid = lerp3(pa, pb, 0.5);
                                let (um, vm) = face.surface.uv_project(mid)?;
                                if vm < dom.v_min - 1e-6 || vm > dom.v_max + 1e-6 {
                                    continue;
                                }
                                if !dom.is_full_u && !angle_in_domain(um, dom.u_min, dom.u_max) {
                                    continue;
                                }
                                clip_and_push_edge_segment(
                                    view,
                                    pa,
                                    pb,
                                    section,
                                    EdgeOrigin::Silhouette(face_id),
                                    vec![face_id],
                                    out,
                                )?;
                            }
                        }
                    }
                    Surface::Cone {
                        apex,
                        axis,
                        ref_dir,
                        half_angle,
                    } => {
                        let dom = quadric_uv_bounds(model, face, config.chord_tol)?;
                        let angles =
                            cone_silhouette_angles(view, *apex, *axis, *ref_dir, *half_angle);
                        for u_sil in angles {
                            if !dom.is_full_u && !angle_in_domain(u_sil, dom.u_min, dom.u_max) {
                                continue;
                            }
                            let pa = face.surface.eval(u_sil, dom.v_min);
                            let pb = face.surface.eval(u_sil, dom.v_max);
                            clip_and_push_edge_segment(
                                view,
                                pa,
                                pb,
                                section,
                                EdgeOrigin::Silhouette(face_id),
                                vec![face_id],
                                out,
                            )?;
                        }
                    }
                    Surface::Plane { .. } | Surface::Torus { .. } | Surface::Nurbs(_) => {}
                }
            }
        }
    }
    Ok(())
}

fn cylinder_silhouette_angles(
    view: &ViewProjection,
    origin: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
) -> Vec<f64> {
    let e2 = cross3(axis, ref_dir);
    if !view.is_perspective() {
        let dir = view.forward();
        let d_perp = sub3(dir, scale3(axis, dot3(dir, axis)));
        let x = dot3(d_perp, ref_dir);
        let y = dot3(d_perp, e2);
        let len = x.hypot(y);
        if len <= 1e-9 {
            return Vec::new();
        }
        let phi = y.atan2(x);
        vec![
            phi + std::f64::consts::FRAC_PI_2,
            phi - std::f64::consts::FRAC_PI_2,
        ]
    } else {
        let rel = sub3(view.eye(), origin);
        let d_perp = sub3(rel, scale3(axis, dot3(rel, axis)));
        let x = dot3(d_perp, ref_dir);
        let y = dot3(d_perp, e2);
        let dist = x.hypot(y);
        if dist <= radius + 1e-9 {
            return Vec::new();
        }
        let phi = y.atan2(x);
        let delta = (radius / dist).clamp(-1.0, 1.0).acos();
        vec![phi - delta, phi + delta]
    }
}

fn sphere_silhouette_circle(
    view: &ViewProjection,
    center: [f64; 3],
    radius: f64,
) -> Option<([f64; 3], [f64; 3], f64)> {
    if !view.is_perspective() {
        Some((center, view.forward(), radius))
    } else {
        let d = sub3(view.eye(), center);
        let dist = norm3(d);
        if dist <= radius + 1e-9 {
            return None;
        }
        let n = scale3(d, 1.0 / dist);
        let offset = (radius * radius) / dist;
        let c = add3(center, scale3(n, offset));
        let r = (radius * radius - offset * offset).max(0.0).sqrt();
        if r <= 1e-9 { None } else { Some((c, n, r)) }
    }
}

fn cone_silhouette_angles(
    view: &ViewProjection,
    apex: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    half_angle: f64,
) -> Vec<f64> {
    let dir = if view.is_perspective() {
        let delta = sub3(apex, view.eye());
        let len = norm3(delta);
        if len <= 1e-12 {
            return Vec::new();
        }
        scale3(delta, 1.0 / len)
    } else {
        view.forward()
    };
    let e2 = cross3(axis, ref_dir);
    let da = dot3(dir, axis);
    let d1 = dot3(dir, ref_dir);
    let d2 = dot3(dir, e2);
    let d_perp = d1.hypot(d2);
    if d_perp <= 1e-12 {
        return Vec::new();
    }
    let rhs = (da / d_perp) * half_angle.tan();
    if rhs.abs() >= 1.0 - 1e-9 {
        return Vec::new();
    }
    let phi = d2.atan2(d1);
    let delta = rhs.acos();
    vec![phi - delta, phi + delta]
}

fn collect_2d_splits(
    self_idx: usize,
    seg: &CandidateSegment,
    all: &[CandidateSegment],
) -> Result<Vec<f64>, HlrError> {
    const BBOX_PAD: f64 = 1e-11;
    let a = seg.a2;
    let b = seg.b2;
    let mut ts = vec![0.0_f64, 1.0_f64];
    let padded = Aabb2 {
        min: [seg.aabb2.min[0] - BBOX_PAD, seg.aabb2.min[1] - BBOX_PAD],
        max: [seg.aabb2.max[0] + BBOX_PAD, seg.aabb2.max[1] + BBOX_PAD],
    };
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ab_sq = ab[0] * ab[0] + ab[1] * ab[1];

    for (j, other) in all.iter().enumerate() {
        if j == self_idx || !padded.intersects(other.aabb2) {
            continue;
        }
        let c = other.a2;
        let d = other.b2;
        if !segments_intersect_2d(a, b, c, d)? {
            continue;
        }
        let o1 = orient2d(a, b, c)?;
        let o2 = orient2d(a, b, d)?;
        if o1 == Orientation::Zero && o2 == Orientation::Zero {
            if ab_sq > 0.0 {
                let tc = ((c[0] - a[0]) * ab[0] + (c[1] - a[1]) * ab[1]) / ab_sq;
                let td = ((d[0] - a[0]) * ab[0] + (d[1] - a[1]) * ab[1]) / ab_sq;
                for t in [tc, td] {
                    if t > 1e-9 && t < 1.0 - 1e-9 {
                        ts.push(t);
                    }
                }
            }
        } else {
            let cd = [d[0] - c[0], d[1] - c[1]];
            let denom = ab[0] * cd[1] - ab[1] * cd[0];
            if denom.abs() > 0.0 {
                let ac = [c[0] - a[0], c[1] - a[1]];
                let t = (ac[0] * cd[1] - ac[1] * cd[0]) / denom;
                if t > 1e-9 && t < 1.0 - 1e-9 {
                    ts.push(t);
                }
            }
        }
    }

    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    Ok(ts)
}

#[inline]
fn lerp2(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn eval_3d_at_2d_param(is_perspective: bool, seg: &CandidateSegment, t_2d: f64) -> ([f64; 3], f64) {
    let t_3d = if is_perspective {
        let w0 = (1.0 - t_2d) / seg.depth_a;
        let w1 = t_2d / seg.depth_b;
        let denom = w0 + w1;
        if denom.abs() > 1e-15 {
            w1 / denom
        } else {
            t_2d
        }
    } else {
        t_2d
    };
    let p3 = lerp3(seg.p3_a, seg.p3_b, t_3d);
    let depth = seg.depth_a + (seg.depth_b - seg.depth_a) * t_3d;
    (p3, depth)
}

#[allow(clippy::too_many_arguments)]
fn is_midpoint_occluded(
    model: &BrepModel,
    view: &ViewProjection,
    bvh: &Bvh,
    ortho_start_depth: f64,
    p3_mid: [f64; 3],
    depth_mid: f64,
    ignore_faces: &[FaceId],
    cut_plane: Option<&SectionPlane>,
    cut_loops_by_solid: &HashMap<SolidId, Vec<&CutLoop>>,
) -> Result<bool, HlrError> {
    let (ray_origin, ray_dir, t_max) = if view.is_perspective() {
        view.view_ray_to(p3_mid)
    } else {
        let dist = depth_mid - ortho_start_depth;
        (
            sub3(p3_mid, scale3(view.forward(), dist)),
            view.forward(),
            dist,
        )
    };

    if t_max <= 1e-12 {
        return Ok(false);
    }
    let t_bias = (1e-6 * t_max).clamp(1e-9, 1e-4);
    let t_query_max = (t_max - t_bias).max(0.0);

    let mut probe_ignore_buf = Vec::new();
    let probe_ignore: &[FaceId] = if ignore_faces.iter().all(|&fid| {
        model
            .faces
            .get(fid)
            .is_some_and(|f| f.surface.kind() == SurfaceKind::Plane)
    }) {
        ignore_faces
    } else {
        probe_ignore_buf.reserve(ignore_faces.len());
        for &fid in ignore_faces {
            let Some(face) = model.faces.get(fid) else {
                continue;
            };
            if face.surface.kind() == SurfaceKind::Plane {
                probe_ignore_buf.push(fid);
            } else {
                let (u, v) = face.surface.uv_project(p3_mid)?;
                let n = face.face_normal_at(u, v);
                if dot3(n, ray_dir) <= 1e-6 {
                    probe_ignore_buf.push(fid);
                }
            }
        }
        &probe_ignore_buf
    };

    if bvh.occludes(ray_origin, ray_dir, 0.0, t_query_max, probe_ignore) {
        return Ok(true);
    }

    if let Some(plane) = cut_plane {
        let denom = dot3(ray_dir, plane.normal);
        if denom.abs() > 1e-12 {
            let t_cut = -plane.signed_distance(ray_origin) / denom;
            if t_cut >= 0.0 && t_cut < t_query_max {
                let p_cut = add3(ray_origin, scale3(ray_dir, t_cut));
                let uv_cut = plane.uv_2d(p_cut);
                for loops in cut_loops_by_solid.values() {
                    let mut count = 0usize;
                    for lp in loops {
                        if point_strictly_inside_ring_2d(uv_cut, &lp.plane_points)? {
                            count += 1;
                        }
                    }
                    if !count.is_multiple_of(2) {
                        return Ok(true);
                    }
                }
            }
        }
    }

    Ok(false)
}

fn merge_collinear_segments(
    segments: Vec<ProjectedSegment>,
    config: &HlrConfig,
) -> Vec<ProjectedSegment> {
    let mut grouped: HashMap<(EdgeOrigin, SegmentVisibility), Vec<ProjectedSegment>> =
        HashMap::new();
    let mut order = Vec::new();
    for seg in segments {
        let key = (seg.origin, seg.visibility);
        if let Some(list) = grouped.get_mut(&key) {
            list.push(seg);
        } else {
            order.push(key);
            grouped.insert(key, vec![seg]);
        }
    }

    let cos_tol = config.collinear_angle_tol.cos();
    let gap_tol = config.merge_gap_tol;
    let mut out = Vec::new();

    for key in order {
        let Some(mut group) = grouped.remove(&key) else {
            continue;
        };
        if group.len() <= 1 {
            out.extend(group);
            continue;
        }
        loop {
            let mut merged_any = false;
            'outer: for i in 0..group.len() {
                for j in (i + 1)..group.len() {
                    if let Some(combined) = try_merge_pair(group[i], group[j], cos_tol, gap_tol) {
                        group[i] = combined;
                        group.remove(j);
                        merged_any = true;
                        break 'outer;
                    }
                }
            }
            if !merged_any {
                break;
            }
        }
        out.extend(group);
    }

    out
}

fn try_merge_pair(
    s1: ProjectedSegment,
    s2: ProjectedSegment,
    cos_tol: f64,
    gap_tol: f64,
) -> Option<ProjectedSegment> {
    let d1x = s1.b[0] - s1.a[0];
    let d1y = s1.b[1] - s1.a[1];
    let l1 = d1x.hypot(d1y);
    let d2x = s2.b[0] - s2.a[0];
    let d2y = s2.b[1] - s2.a[1];
    let l2 = d2x.hypot(d2y);
    if l1 <= 1e-12 || l2 <= 1e-12 {
        return None;
    }
    let u1 = [d1x / l1, d1y / l1];
    let u2 = [d2x / l2, d2y / l2];

    let merged_seg = |a: [f64; 2], b: [f64; 2]| ProjectedSegment {
        a,
        b,
        visibility: s1.visibility,
        origin: s1.origin,
        depth_range: (
            s1.depth_range.0.min(s2.depth_range.0),
            s1.depth_range.1.max(s2.depth_range.1),
        ),
    };

    if (s1.a[0] - s2.a[0]).hypot(s1.a[1] - s2.a[1]) <= gap_tol
        && (s1.b[0] - s2.b[0]).hypot(s1.b[1] - s2.b[1]) <= gap_tol
    {
        return Some(merged_seg(s1.a, s1.b));
    }

    let dot = u1[0] * u2[0] + u1[1] * u2[1];
    if dot < cos_tol {
        return None;
    }
    let cross_off = (u1[0] * (s2.a[1] - s1.a[1]) - u1[1] * (s2.a[0] - s1.a[0])).abs();
    if cross_off > gap_tol {
        return None;
    }

    let tail_to_head = (s1.b[0] - s2.a[0]).hypot(s1.b[1] - s2.a[1]) <= gap_tol;
    let head_to_tail = (s2.b[0] - s1.a[0]).hypot(s2.b[1] - s1.a[1]) <= gap_tol;
    if tail_to_head {
        Some(merged_seg(s1.a, s2.b))
    } else if head_to_tail {
        Some(merged_seg(s2.a, s1.b))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_3;

    use cadr_brep::BrepModel;

    use super::{EdgeOrigin, HlrConfig, SegmentVisibility, compute_hlr};
    use crate::error::HlrError;
    use crate::projection::{SectionPlane, SectionVolume, ViewProjection};

    #[test]
    fn box_isometric_has_exact_nine_visible_and_three_hidden_edges() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [2.0, 3.0, 4.0])?;
        let view = ViewProjection::isometric([1.0, 1.5, 2.0], 20.0)?;
        let drawing = compute_hlr(&model, &[box_id], &view, None, &HlrConfig::default())?;

        let visible_count = drawing
            .segments
            .iter()
            .filter(|s| s.visibility == SegmentVisibility::Visible)
            .count();
        let hidden_count = drawing
            .segments
            .iter()
            .filter(|s| s.visibility == SegmentVisibility::Hidden)
            .count();
        let cut_count = drawing
            .segments
            .iter()
            .filter(|s| s.visibility == SegmentVisibility::Cut)
            .count();

        assert_eq!(visible_count, 9);
        assert_eq!(hidden_count, 3);
        assert_eq!(cut_count, 0);
        assert_eq!(drawing.segments.len(), 12);
        Ok(())
    }

    #[test]
    fn overlapping_boxes_split_rear_edge_at_exact_t_junction_crossing() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        // Rear horizontal bar: x in [-1, 4], y in [1, 3], z in [0, 1].
        let rear = model.make_box([-1.0, 1.0, 0.0], [5.0, 2.0, 1.0])?;
        // Front vertical bar: x in [1, 3], y in [0, 4], z in [2, 3] sits in front of rear bar in plan view.
        let front = model.make_box([1.0, 0.0, 2.0], [2.0, 4.0, 1.0])?;

        let view = ViewProjection::plan([0.0, 0.0, 0.0], 20.0)?;
        let drawing = compute_hlr(&model, &[rear, front], &view, None, &HlrConfig::default())?;

        // Check rear top edge at y = 1.0 (from x = -1 to x = 4): split at x = 1.0 and x = 3.0
        // into [-1, 1] Visible, [1, 3] Hidden, [3, 4] Visible!
        let y1_segs: Vec<_> = drawing
            .segments
            .iter()
            .filter(|s| (s.a[1] - 1.0).abs() < 1e-9 && (s.b[1] - 1.0).abs() < 1e-9)
            .collect();

        let has_left_vis = y1_segs.iter().any(|s| {
            let (x0, x1) = (s.a[0].min(s.b[0]), s.a[0].max(s.b[0]));
            s.visibility == SegmentVisibility::Visible
                && (x0 - (-1.0)).abs() < 1e-9
                && (x1 - 1.0).abs() < 1e-9
        });
        let has_mid_hid = y1_segs.iter().any(|s| {
            let (x0, x1) = (s.a[0].min(s.b[0]), s.a[0].max(s.b[0]));
            s.visibility == SegmentVisibility::Hidden
                && (x0 - 1.0).abs() < 1e-9
                && (x1 - 3.0).abs() < 1e-9
        });
        let has_right_vis = y1_segs.iter().any(|s| {
            let (x0, x1) = (s.a[0].min(s.b[0]), s.a[0].max(s.b[0]));
            s.visibility == SegmentVisibility::Visible
                && (x0 - 3.0).abs() < 1e-9
                && (x1 - 4.0).abs() < 1e-9
        });

        assert!(has_left_vis, "missing visible left segment [-1, 1] at y=1");
        assert!(has_mid_hid, "missing hidden middle segment [1, 3] at y=1");
        assert!(has_right_vis, "missing visible right segment [3, 4] at y=1");
        Ok(())
    }

    #[test]
    fn cylinder_elevation_and_oblique_emit_silhouettes_and_suppress_seam() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let r = 2.0_f64;
        let h = 5.0_f64;
        let cyl = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, h)?;

        // Identify the smooth seam edge (used twice by the single lateral cylinder face).
        let mut seam_edge = None;
        for (eid, _) in model.edges.iter() {
            let ring = model.edge_coedges(eid)?;
            if ring.len() == 2 {
                let f0 = model
                    .loops
                    .get(
                        model
                            .coedges
                            .get(ring[0])
                            .ok_or_else(|| HlrError::InvalidGeometry("ce0".to_string()))?
                            .face_loop,
                    )
                    .ok_or_else(|| HlrError::InvalidGeometry("lp0".to_string()))?
                    .face;
                let f1 = model
                    .loops
                    .get(
                        model
                            .coedges
                            .get(ring[1])
                            .ok_or_else(|| HlrError::InvalidGeometry("ce1".to_string()))?
                            .face_loop,
                    )
                    .ok_or_else(|| HlrError::InvalidGeometry("lp1".to_string()))?
                    .face;
                if f0 == f1 {
                    seam_edge = Some(eid);
                }
            }
        }
        let seam_eid = seam_edge
            .ok_or_else(|| HlrError::InvalidGeometry("missing cylinder seam edge".to_string()))?;

        // 1. Side elevation looking along +X.
        let elev = ViewProjection::elevation([0.0, 0.0, 2.5], [1.0, 0.0, 0.0], 20.0)?;
        let elev_draw = compute_hlr(&model, &[cyl], &elev, None, &HlrConfig::default())?;
        let elev_sil: Vec<_> = elev_draw
            .segments
            .iter()
            .filter(|s| matches!(s.origin, EdgeOrigin::Silhouette(_)))
            .collect();
        assert_eq!(elev_sil.len(), 2);
        assert!(
            elev_sil
                .iter()
                .all(|s| s.visibility == SegmentVisibility::Visible)
        );
        let has_elev_seam = elev_draw
            .segments
            .iter()
            .any(|s| s.origin == EdgeOrigin::BrepEdge(seam_eid));
        assert!(!has_elev_seam);

        // 2. Oblique isometric view: 2 visible silhouette rulings + visible/hidden cap arcs, no seam.
        let iso = ViewProjection::isometric([0.0, 0.0, 2.5], 20.0)?;
        let iso_draw = compute_hlr(&model, &[cyl], &iso, None, &HlrConfig::default())?;
        let iso_sil: Vec<_> = iso_draw
            .segments
            .iter()
            .filter(|s| matches!(s.origin, EdgeOrigin::Silhouette(_)))
            .collect();
        assert_eq!(iso_sil.len(), 2);
        assert!(
            iso_sil
                .iter()
                .all(|s| s.visibility == SegmentVisibility::Visible)
        );
        let has_iso_seam = iso_draw
            .segments
            .iter()
            .any(|s| s.origin == EdgeOrigin::BrepEdge(seam_eid));
        assert!(!has_iso_seam);

        let cap_vis = iso_draw
            .segments
            .iter()
            .filter(|s| {
                matches!(s.origin, EdgeOrigin::BrepEdge(_))
                    && s.visibility == SegmentVisibility::Visible
            })
            .count();
        let cap_hid = iso_draw
            .segments
            .iter()
            .filter(|s| {
                matches!(s.origin, EdgeOrigin::BrepEdge(_))
                    && s.visibility == SegmentVisibility::Hidden
            })
            .count();
        assert!(cap_vis > 0, "expected visible cap arc segments");
        assert!(cap_hid > 0, "expected hidden bottom cap arc segments");
        Ok(())
    }

    #[test]
    fn sectioned_box_hlr_emits_cut_segments_and_culls_interior() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 4.0])?;
        let sec = SectionVolume::half_space(SectionPlane::horizontal(2.0)?);
        let view = ViewProjection::isometric([1.0, 1.0, 1.0], 20.0)?;
        let drawing = compute_hlr(&model, &[box_id], &view, Some(&sec), &HlrConfig::default())?;

        assert_eq!(drawing.cut_loops.len(), 1);
        let cut_segs = drawing
            .segments
            .iter()
            .filter(|s| {
                s.visibility == SegmentVisibility::Cut && s.origin == EdgeOrigin::SectionCut(box_id)
            })
            .count();
        assert_eq!(cut_segs, 4);

        // Front-lower edges survive visible; back-lower edges inside solid cut cap are hidden.
        let vis_segs = drawing
            .segments
            .iter()
            .filter(|s| s.visibility == SegmentVisibility::Visible)
            .count();
        let hid_segs = drawing
            .segments
            .iter()
            .filter(|s| s.visibility == SegmentVisibility::Hidden)
            .count();
        assert_eq!(vis_segs, 5);
        assert_eq!(hid_segs, 3);
        Ok(())
    }

    #[test]
    fn perspective_box_hlr_classifies_visible_and_hidden() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let view = ViewProjection::perspective(
            [10.0, -10.0, 10.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            FRAC_PI_3,
        )?;
        let no_hidden_cfg = HlrConfig {
            include_hidden: false,
            ..HlrConfig::default()
        };
        let drawing = compute_hlr(&model, &[box_id], &view, None, &no_hidden_cfg)?;
        assert_eq!(drawing.segments.len(), 9);
        let all_visible = drawing
            .segments
            .iter()
            .all(|s| s.visibility == SegmentVisibility::Visible);
        assert!(all_visible);
        Ok(())
    }
}
