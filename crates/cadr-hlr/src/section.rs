//! Exact 2D planar and analytic quadric section slicing.

use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use cadr_brep::{
    BrepError, BrepModel, Curve, Curve2d, EdgeId, Face, FaceId, LoopId, ParameterDomain2d,
    PlaneCylinderIntersection, PlanePlaneIntersection, PlaneSphereIntersection, SolidId, SsiBranch,
    Surface, intersect_plane_cylinder, intersect_plane_plane, intersect_plane_sphere,
    intersect_surfaces_bounded, unwrap_periodic_uv_sequence,
};
use cadr_predicates::{Orientation, orient2d};

use crate::bvh::{
    QuadricDomain, angle_in_domain, circle_segments, for_each_loop_sample_3d, quadric_uv_bounds,
    sample_curve_params, signed_twice_area_2d,
};
use crate::error::HlrError;
use crate::projection::{
    SectionPlane, add3, cross3, dot3, lerp3, norm_sq3, norm3, normalize3_or_err, scale3, sub3,
};

/// Closed planar contour obtained by slicing a B-Rep solid with a [`SectionPlane`].
#[derive(Debug, Clone, PartialEq)]
pub struct CutLoop {
    /// Source solid cut by the section plane.
    pub solid: SolidId,
    /// Single source face when the entire contour came from one face, otherwise `None`.
    pub face: Option<FaceId>,
    /// Ordered 2D points in [`SectionPlane`] `(u, v)` coordinates (CCW if `is_outer`, CW if hole).
    pub plane_points: Vec<[f64; 2]>,
    /// Ordered 3D world-space contour points lying on the section plane.
    pub world_points: Vec<[f64; 3]>,
    /// `true` for outer solid boundaries (CCW); `false` for interior holes (CW).
    pub is_outer: bool,
}

/// Complete output from slicing one or more B-Rep solids against a [`SectionPlane`].
#[derive(Debug, Clone, PartialEq)]
pub struct SectionResult {
    /// Oriented closed section loops (CCW outer contours and CW interior holes).
    pub loops: Vec<CutLoop>,
    /// Individual 3D cut segments `(source_edge_if_collinear, a, b)` emitted across sliced faces.
    pub cut_segments: Vec<(Option<EdgeId>, [f64; 3], [f64; 3])>,
}

#[derive(Debug, Clone)]
struct RawCutSegment {
    face: FaceId,
    edge: Option<EdgeId>,
    a3: [f64; 3],
    b3: [f64; 3],
    a2: [f64; 2],
    b2: [f64; 2],
}

/// Slices a single closed B-Rep `solid` with `plane`, trimming curves within `chord_tol`.
pub fn slice_solid(
    model: &BrepModel,
    solid_id: SolidId,
    plane: &SectionPlane,
    chord_tol: f64,
) -> Result<SectionResult, HlrError> {
    if !chord_tol.is_finite() || chord_tol <= 0.0 {
        return Err(HlrError::InvalidGeometry(format!(
            "chord_tol must be finite and positive, got {chord_tol}"
        )));
    }
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
    let plane_surf = plane.to_surface()?;

    let mut raw = Vec::new();
    for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let sh = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sh_id:?}")))?;
        for &face_id in &sh.faces {
            let face = model
                .faces
                .get(face_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
            slice_face(
                model,
                face_id,
                face,
                plane,
                &plane_surf,
                chord_tol,
                &mut raw,
            )?;
        }
    }

    let cleaned = deduplicate_and_cancel_segments(raw);
    let cut_segments = cleaned
        .iter()
        .map(|s| (s.edge, s.a3, s.b3))
        .collect::<Vec<_>>();
    let loops = chain_cut_loops(solid_id, plane, cleaned)?;

    Ok(SectionResult {
        loops,
        cut_segments,
    })
}

/// Slices multiple solids against `plane` and combines their loops and cut segments.
pub fn slice_solids(
    model: &BrepModel,
    solids: &[SolidId],
    plane: &SectionPlane,
    chord_tol: f64,
) -> Result<SectionResult, HlrError> {
    let mut all_loops = Vec::new();
    let mut all_segments = Vec::new();
    for &solid_id in solids {
        let res = slice_solid(model, solid_id, plane, chord_tol)?;
        all_loops.extend(res.loops);
        all_segments.extend(res.cut_segments);
    }
    Ok(SectionResult {
        loops: all_loops,
        cut_segments: all_segments,
    })
}

fn slice_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    plane_surf: &Surface,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    match &face.surface {
        Surface::Plane { .. } => {
            slice_planar_face(model, face_id, face, plane, plane_surf, chord_tol, out)
        }
        Surface::Cylinder { .. } => {
            slice_cylinder_face(model, face_id, face, plane, plane_surf, chord_tol, out)
        }
        Surface::Sphere { .. } => {
            slice_sphere_face(model, face_id, face, plane, plane_surf, chord_tol, out)
        }
        Surface::Cone { .. } => slice_cone_face(model, face_id, face, plane, chord_tol, out),
        Surface::Torus { .. } | Surface::Nurbs(_) => {
            slice_ssi_face(model, face_id, face, plane, plane_surf, chord_tol, out)
        }
    }
}

#[derive(Debug, Clone)]
enum PlanarLoopEdge {
    Line {
        a3: [f64; 3],
        b3: [f64; 3],
        a2: [f64; 2],
        b2: [f64; 2],
        edge: Option<EdgeId>,
        inward_3d: [f64; 3],
    },
    ClosedConic(Curve),
}

#[derive(Debug, Clone)]
struct PlanarLoopPoly {
    edges: Vec<PlanarLoopEdge>,
    poly_2d: Vec<([f64; 2], [f64; 2])>,
    closed_conic: Option<(Curve, bool)>,
}

fn extract_planar_loop(
    model: &BrepModel,
    face: &Face,
    loop_id: LoopId,
    want_ccw: bool,
    chord_tol: f64,
) -> Result<PlanarLoopPoly, HlrError> {
    let face_normal = face.face_normal_at(0.0, 0.0);
    let coedges = model.loop_coedges(loop_id)?;

    // Fast exact path for single closed Circle/Ellipse loops (e.g. cylinder/cone caps).
    if coedges.len() == 1 {
        let ce = model
            .coedges
            .get(coedges[0])
            .ok_or_else(|| BrepError::InvalidEntityId("missing coedge".to_string()))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
        if edge.start == edge.end
            && matches!(edge.curve, Curve::Circle { .. } | Curve::Ellipse { .. })
        {
            return Ok(PlanarLoopPoly {
                edges: vec![PlanarLoopEdge::ClosedConic(edge.curve.clone())],
                poly_2d: Vec::new(),
                closed_conic: Some((edge.curve.clone(), want_ccw)),
            });
        }
    }

    let mut pts3: Vec<([f64; 3], Option<EdgeId>)> = Vec::with_capacity(coedges.len());
    for_each_loop_sample_3d(model, loop_id, chord_tol, |pt, eid| pts3.push((pt, eid)))?;

    let mut pts2 = Vec::with_capacity(pts3.len());
    for (p3, _) in &pts3 {
        let (u, v) = face.surface.uv_project(*p3)?;
        pts2.push([u, v]);
    }
    let twice_area = signed_twice_area_2d(&pts2);
    let reverse = (want_ccw && twice_area < 0.0) || (!want_ccw && twice_area > 0.0);
    if reverse {
        pts3.reverse();
        pts2.reverse();
        if let Some(last_eid) = pts3.last().map(|item| item.1) {
            for i in (1..pts3.len()).rev() {
                pts3[i].1 = pts3[i - 1].1;
            }
            pts3[0].1 = last_eid;
        }
    }

    let n = pts3.len();
    let mut edges = Vec::with_capacity(n);
    let mut poly_2d = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let a3 = pts3[i].0;
        let b3 = pts3[j].0;
        let a2 = pts2[i];
        let b2 = pts2[j];
        let dir3 = sub3(b3, a3);
        let inward_raw = cross3(face_normal, dir3);
        let inward_len = norm3(inward_raw);
        let inward_3d = if inward_len > 1e-15 {
            scale3(inward_raw, 1.0 / inward_len)
        } else {
            [0.0, 0.0, 0.0]
        };
        edges.push(PlanarLoopEdge::Line {
            a3,
            b3,
            a2,
            b2,
            edge: pts3[i].1,
            inward_3d,
        });
        poly_2d.push((a2, b2));
    }
    Ok(PlanarLoopPoly {
        edges,
        poly_2d,
        closed_conic: None,
    })
}

fn intersect_3d_line_with_closed_conic(
    line_origin: [f64; 3],
    line_dir: [f64; 3],
    curve: &Curve,
) -> Option<(f64, f64)> {
    match curve {
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let rel = sub3(line_origin, *center);
            let ox = dot3(rel, *ref_dir);
            let oy = dot3(rel, v_dir);
            let dx = dot3(line_dir, *ref_dir);
            let dy = dot3(line_dir, v_dir);
            let a = dx * dx + dy * dy;
            if a <= 1e-24 {
                return None;
            }
            let b = ox * dx + oy * dy;
            let c = ox * ox + oy * oy - radius * radius;
            let disc = b * b - a * c;
            if disc <= 1e-12 * a * radius * radius {
                return None;
            }
            let s = disc.sqrt();
            Some(((-b - s) / a, (-b + s) / a))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let rel = sub3(line_origin, *center);
            let ox = dot3(rel, *major_dir) / *major_radius;
            let oy = dot3(rel, minor_dir) / *minor_radius;
            let dx = dot3(line_dir, *major_dir) / *major_radius;
            let dy = dot3(line_dir, minor_dir) / *minor_radius;
            let a = dx * dx + dy * dy;
            if a <= 1e-24 {
                return None;
            }
            let b = ox * dx + oy * dy;
            let c = ox * ox + oy * oy - 1.0;
            let disc = b * b - a * c;
            if disc <= 1e-12 * a {
                return None;
            }
            let s = disc.sqrt();
            Some(((-b - s) / a, (-b + s) / a))
        }
        Curve::Line { .. } | Curve::Nurbs(_) => None,
    }
}

fn point_inside_closed_conic(pt3: [f64; 3], curve: &Curve) -> bool {
    match curve {
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let rel = sub3(pt3, *center);
            let x = dot3(rel, *ref_dir);
            let y = dot3(rel, v_dir);
            x * x + y * y < radius * radius
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let rel = sub3(pt3, *center);
            let x = dot3(rel, *major_dir) / *major_radius;
            let y = dot3(rel, minor_dir) / *minor_radius;
            x * x + y * y < 1.0
        }
        Curve::Line { .. } | Curve::Nurbs(_) => false,
    }
}

fn slice_planar_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    plane_surf: &Surface,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let PlanePlaneIntersection::Line(line) = intersect_plane_plane(&face.surface, plane_surf)?
    else {
        return Ok(());
    };
    let Curve::Line {
        origin: l_origin, ..
    } = line
    else {
        return Ok(());
    };

    let face_normal = face.face_normal_at(0.0, 0.0);
    let Ok(l_dir) = normalize3_or_err(
        cross3(face_normal, plane.normal),
        HlrError::InvalidSectionPlane,
        "plane intersection direction",
    ) else {
        return Ok(());
    };

    let (o2_u, o2_v) = face.surface.uv_project(l_origin)?;
    let (p1_u, p1_v) = face.surface.uv_project(add3(l_origin, l_dir))?;
    let o2 = [o2_u, o2_v];
    let d2_raw = [p1_u - o2_u, p1_v - o2_v];
    let d2_len = d2_raw[0].hypot(d2_raw[1]);
    if d2_len <= 1e-15 {
        return Ok(());
    }
    let d2 = [d2_raw[0] / d2_len, d2_raw[1] / d2_len];

    let mut all_loops = Vec::with_capacity(1 + face.inner_loops.len());
    all_loops.push(extract_planar_loop(
        model,
        face,
        face.outer_loop,
        true,
        chord_tol,
    )?);
    for &in_lid in &face.inner_loops {
        all_loops.push(extract_planar_loop(model, face, in_lid, false, chord_tol)?);
    }

    let mut t_hits = Vec::new();
    let mut collinear_edges: Vec<(f64, f64, Option<EdgeId>, [f64; 3])> = Vec::new();
    const DIST_TOL: f64 = 1e-11;

    for lp in &all_loops {
        for edge in &lp.edges {
            match edge {
                PlanarLoopEdge::ClosedConic(curve) => {
                    if let Some((t1, t2)) =
                        intersect_3d_line_with_closed_conic(l_origin, l_dir, curve)
                    {
                        t_hits.push(t1);
                        t_hits.push(t2);
                    }
                }
                PlanarLoopEdge::Line {
                    a3,
                    b3,
                    a2,
                    b2,
                    edge: eid,
                    inward_3d,
                } => {
                    let ha = plane.signed_distance(*a3);
                    let hb = plane.signed_distance(*b3);
                    let edge_scale = norm3(sub3(*b3, *a3)).max(1.0);
                    let tol = DIST_TOL * edge_scale;

                    let sa = if ha.abs() <= tol {
                        0_i8
                    } else if ha > 0.0 {
                        1_i8
                    } else {
                        -1_i8
                    };
                    let sb = if hb.abs() <= tol {
                        0_i8
                    } else if hb > 0.0 {
                        1_i8
                    } else {
                        -1_i8
                    };

                    let ta = (a2[0] - o2[0]) * d2[0] + (a2[1] - o2[1]) * d2[1];
                    let tb = (b2[0] - o2[0]) * d2[0] + (b2[1] - o2[1]) * d2[1];

                    if sa == 0 && sb == 0 {
                        let t_lo = ta.min(tb);
                        let t_hi = ta.max(tb);
                        t_hits.push(t_lo);
                        t_hits.push(t_hi);
                        if t_hi - t_lo > 1e-11 {
                            collinear_edges.push((t_lo, t_hi, *eid, *inward_3d));
                        }
                    } else if (sa < 0 && sb > 0) || (sa > 0 && sb < 0) {
                        let frac = (-ha) / (hb - ha);
                        t_hits.push(ta + frac * (tb - ta));
                    } else {
                        if sa == 0 {
                            t_hits.push(ta);
                        }
                        if sb == 0 {
                            t_hits.push(tb);
                        }
                    }
                }
            }
        }
    }

    if t_hits.len() < 2 {
        return Ok(());
    }
    t_hits.sort_by(f64::total_cmp);
    t_hits.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);

    for pair in t_hits.windows(2) {
        let t0 = pair[0];
        let t1 = pair[1];
        if t1 - t0 <= 1e-9 {
            continue;
        }
        let t_mid = 0.5 * (t0 + t1);
        let p_mid_2d = [o2[0] + t_mid * d2[0], o2[1] + t_mid * d2[1]];
        let p_mid_3d = add3(l_origin, scale3(l_dir, t_mid));

        let mut collinear_match: Option<(Option<EdgeId>, [f64; 3])> = None;
        for &(c_lo, c_hi, c_edge, inward) in &collinear_edges {
            if t_mid >= c_lo - 1e-9 && t_mid <= c_hi + 1e-9 {
                collinear_match = Some((c_edge, inward));
                break;
            }
        }

        let emit_edge = if let Some((eid_opt, inward_3d)) = collinear_match {
            if dot3(inward_3d, plane.normal) > 1e-9 {
                Some(eid_opt)
            } else {
                None
            }
        } else if point_inside_planar_loops(p_mid_3d, &p_mid_2d, &all_loops)? {
            Some(None)
        } else {
            None
        };

        if let Some(edge_opt) = emit_edge {
            let a3 = add3(l_origin, scale3(l_dir, t0));
            let b3 = add3(l_origin, scale3(l_dir, t1));
            let a2 = plane.uv_2d(a3);
            let b2 = plane.uv_2d(b3);
            out.push(RawCutSegment {
                face: face_id,
                edge: edge_opt,
                a3,
                b3,
                a2,
                b2,
            });
        }
    }

    Ok(())
}

fn point_inside_planar_loops(
    pt3: [f64; 3],
    pt2: &[f64; 2],
    loops: &[PlanarLoopPoly],
) -> Result<bool, HlrError> {
    let mut winding = 0_isize;
    for lp in loops {
        if let Some((ref curve, want_ccw)) = lp.closed_conic {
            if point_inside_closed_conic(pt3, curve) {
                winding += if want_ccw { 1 } else { -1 };
            }
            continue;
        }
        for &(a2, b2) in &lp.poly_2d {
            winding += winding_step(a2, b2, *pt2)?;
        }
    }
    Ok(winding != 0)
}

#[inline]
fn winding_step(a: [f64; 2], b: [f64; 2], pt: [f64; 2]) -> Result<isize, HlrError> {
    if a[1] <= pt[1] {
        if b[1] > pt[1] && orient2d(a, b, pt)? == Orientation::Positive {
            return Ok(1);
        }
    } else if b[1] <= pt[1] && orient2d(a, b, pt)? == Orientation::Negative {
        return Ok(-1);
    }
    Ok(0)
}

fn slice_cylinder_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    plane_surf: &Surface,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let Surface::Cylinder {
        origin: cyl_origin,
        axis: cyl_axis,
        ..
    } = face.surface
    else {
        return Ok(());
    };
    let dom = quadric_uv_bounds(model, face, chord_tol)?;

    match intersect_plane_cylinder(plane_surf, &face.surface)? {
        PlaneCylinderIntersection::None | PlaneCylinderIntersection::TangentLine(_) => Ok(()),
        PlaneCylinderIntersection::TwoLines(l1, l2) => {
            for line in [l1, l2] {
                if let Curve::Line { origin, dir } = line {
                    let da = dot3(dir, cyl_axis);
                    if da.abs() <= 1e-12 {
                        continue;
                    }
                    let v0 = dot3(sub3(origin, cyl_origin), cyl_axis);
                    let t_a = (dom.v_min - v0) / da;
                    let t_b = (dom.v_max - v0) / da;
                    let pa = line.eval(t_a);
                    let pb = line.eval(t_b);
                    let mid = lerp3(pa, pb, 0.5);
                    let (u_mid, _) = face.surface.uv_project(mid)?;
                    if !dom.is_full_u && !angle_in_domain(u_mid, dom.u_min, dom.u_max) {
                        continue;
                    }
                    push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
                }
            }
            Ok(())
        }
        PlaneCylinderIntersection::Circle(curve) | PlaneCylinderIntersection::Ellipse(curve) => {
            // Express cylinder axial coordinate v(t) = v_c + k_cos * cos(t) + k_sin * sin(t)
            // and intersect against [dom.v_min, dom.v_max] in closed form.
            let (max_r, v_c, k_cos, k_sin) = match &curve {
                Curve::Circle {
                    center,
                    axis,
                    ref_dir,
                    radius: r,
                } => {
                    let v_dir = cross3(*axis, *ref_dir);
                    let vc = dot3(sub3(*center, cyl_origin), cyl_axis);
                    (
                        *r,
                        vc,
                        *r * dot3(*ref_dir, cyl_axis),
                        *r * dot3(v_dir, cyl_axis),
                    )
                }
                Curve::Ellipse {
                    center,
                    axis,
                    major_dir,
                    major_radius,
                    minor_radius,
                } => {
                    let minor_dir = cross3(*axis, *major_dir);
                    let vc = dot3(sub3(*center, cyl_origin), cyl_axis);
                    (
                        *major_radius,
                        vc,
                        *major_radius * dot3(*major_dir, cyl_axis),
                        *minor_radius * dot3(minor_dir, cyl_axis),
                    )
                }
                Curve::Line { .. } | Curve::Nurbs(_) => return Ok(()),
            };
            let t_intervals =
                cosine_band_intervals(v_c, k_cos, k_sin, dom.v_min - 1e-11, dom.v_max + 1e-11);
            let n_full = circle_segments(max_r, chord_tol);

            for (t_start, t_end) in t_intervals {
                let span = t_end - t_start;
                if span <= 1e-11 {
                    continue;
                }
                let n_seg = (((span / TAU) * n_full as f64).ceil() as usize).max(4);
                for k in 0..n_seg {
                    let ta = t_start + (k as f64 / n_seg as f64) * span;
                    let tb = t_start + ((k + 1) as f64 / n_seg as f64) * span;
                    let pa = curve.eval(ta);
                    let pb = curve.eval(tb);
                    let mid = lerp3(pa, pb, 0.5);
                    if !dom.is_full_u {
                        let (u_mid, _) = face.surface.uv_project(mid)?;
                        if !angle_in_domain(u_mid, dom.u_min, dom.u_max) {
                            continue;
                        }
                    }
                    push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
                }
            }
            Ok(())
        }
    }
}

fn slice_sphere_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    plane_surf: &Surface,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let dom = quadric_uv_bounds(model, face, chord_tol)?;
    let PlaneSphereIntersection::Circle(circle) =
        intersect_plane_sphere(plane_surf, &face.surface)?
    else {
        return Ok(());
    };
    let Curve::Circle { radius, .. } = circle else {
        return Ok(());
    };
    let n_seg = circle_segments(radius, chord_tol);
    for k in 0..n_seg {
        let ta = (k as f64 / n_seg as f64) * TAU;
        let tb = ((k + 1) as f64 / n_seg as f64) * TAU;
        let pa = circle.eval(ta);
        let pb = circle.eval(tb);
        let mid = lerp3(pa, pb, 0.5);
        let (u_mid, v_mid) = face.surface.uv_project(mid)?;
        if v_mid < dom.v_min - 1e-9 || v_mid > dom.v_max + 1e-9 {
            continue;
        }
        if !dom.is_full_u && !angle_in_domain(u_mid, dom.u_min, dom.u_max) {
            continue;
        }
        push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
    }
    Ok(())
}

fn effective_cone_domain(dom: QuadricDomain, trim_loops: Option<&UvTrimLoops>) -> QuadricDomain {
    let Some((outer_uv, _)) = trim_loops else {
        return dom;
    };
    let mut ou_min = f64::INFINITY;
    let mut ou_max = f64::NEG_INFINITY;
    let mut ov_min = f64::INFINITY;
    let mut ov_max = f64::NEG_INFINITY;
    for &[u, v] in outer_uv {
        ou_min = ou_min.min(u);
        ou_max = ou_max.max(u);
        ov_min = ov_min.min(v);
        ov_max = ov_max.max(v);
    }
    let is_full_u = dom.is_full_u || (ou_max - ou_min) >= TAU - 1e-6;
    let (u_min, u_max) = if is_full_u {
        (0.0, TAU)
    } else {
        (ou_min, ou_max)
    };
    QuadricDomain {
        u_min,
        u_max,
        is_full_u,
        v_min: dom.v_min.min(ov_min),
        v_max: dom.v_max.max(ov_max),
        is_full_v: dom.is_full_v,
    }
}

fn cone_ruling_v_seeds(
    u: f64,
    v_lo: f64,
    v_hi: f64,
    outer_uv: &[[f64; 2]],
    inner_uvs: &[Vec<[f64; 2]>],
) -> Vec<f64> {
    const N_UNIFORM: usize = 64;
    let mut v_seeds = Vec::with_capacity(N_UNIFORM + 4);
    for k in 0..=N_UNIFORM {
        v_seeds.push(v_lo + (v_hi - v_lo) * (k as f64 / N_UNIFORM as f64));
    }
    if v_lo < 0.0 && v_hi > 0.0 {
        v_seeds.push(0.0);
    }
    let mut v_crossings = Vec::new();
    for ring in std::iter::once(outer_uv).chain(inner_uvs.iter().map(Vec::as_slice)) {
        let n_pts = ring.len();
        for i in 0..n_pts {
            let a = ring[i];
            let b = ring[(i + 1) % n_pts];
            let du = b[0] - a[0];
            for ku in -2..=2 {
                let u_target = u + (ku as f64) * TAU;
                let crosses = (a[0] <= u_target && b[0] >= u_target)
                    || (b[0] <= u_target && a[0] >= u_target);
                if !crosses {
                    continue;
                }
                if du.abs() > 1e-12 {
                    let frac = ((u_target - a[0]) / du).clamp(0.0, 1.0);
                    let vc = a[1] + frac * (b[1] - a[1]);
                    if vc >= v_lo - 1e-9 && vc <= v_hi + 1e-9 {
                        v_crossings.push(vc.clamp(v_lo, v_hi));
                    }
                } else if (a[0] - u_target).abs() <= 1e-9 {
                    for vc in [a[1], b[1]] {
                        if vc >= v_lo - 1e-9 && vc <= v_hi + 1e-9 {
                            v_crossings.push(vc.clamp(v_lo, v_hi));
                        }
                    }
                }
            }
        }
    }
    v_crossings.sort_by(f64::total_cmp);
    v_crossings.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);
    for w in v_crossings.windows(2) {
        v_seeds.push(0.5 * (w[0] + w[1]));
    }
    v_seeds.sort_by(f64::total_cmp);
    v_seeds.dedup_by(|a, b| (*a - *b).abs() <= 1e-11 * (a.abs() + b.abs() + 1.0));
    v_seeds
}

fn slice_cone_ruling(
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    eff_dom: &QuadricDomain,
    trim_loops: Option<&UvTrimLoops>,
    u: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let domain_pad = if trim_loops.is_some() { 1e-4 } else { 0.0 };
    if !eff_dom.is_full_u
        && !angle_in_domain(u, eff_dom.u_min - domain_pad, eff_dom.u_max + domain_pad)
    {
        return Ok(());
    }
    let Some((outer_uv, inner_uvs)) = trim_loops else {
        let pa = face.surface.eval(u, eff_dom.v_min);
        let pb = face.surface.eval(u, eff_dom.v_max);
        if norm_sq3(sub3(pb, pa)) > 1e-24 {
            push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
        }
        return Ok(());
    };
    let v_lo = eff_dom.v_min;
    let v_hi = eff_dom.v_max;
    if v_hi - v_lo <= 1e-12 {
        return Ok(());
    }
    let v_seeds = cone_ruling_v_seeds(u, v_lo, v_hi, outer_uv, inner_uvs);
    let mut ruling_intervals: Vec<(f64, f64)> = Vec::new();
    for pair in v_seeds.windows(2) {
        let Some((va, vb)) = clip_param_segment_to_uv_trim(
            pair[0],
            pair[1],
            &face.surface,
            outer_uv,
            inner_uvs,
            &|v| Ok([u, v]),
        )?
        else {
            continue;
        };
        if vb - va <= 1e-12 {
            continue;
        }
        if let Some(last) = ruling_intervals.last_mut()
            && (va - last.1).abs() <= 1e-10 * (last.1.abs() + 1.0)
            && !(last.0 < -1e-12 && last.1 <= 1e-12 && va >= -1e-12 && vb > 1e-12)
        {
            last.1 = vb;
        } else {
            ruling_intervals.push((va, vb));
        }
    }
    for (v_enter, v_exit) in ruling_intervals {
        let pa = face.surface.eval(u, v_enter);
        let pb = face.surface.eval(u, v_exit);
        if norm_sq3(sub3(pb, pa)) > 1e-24 {
            push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
        }
    }
    Ok(())
}

fn slice_cone_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let Surface::Cone {
        apex,
        axis,
        ref_dir,
        half_angle,
    } = face.surface
    else {
        return Ok(());
    };
    let dom = quadric_uv_bounds(model, face, chord_tol)?;
    let trim_loops = extract_ssi_face_uv_trim(model, face, (chord_tol * 0.001).clamp(1e-6, 5e-5))?;
    let eff_dom = effective_cone_domain(dom, trim_loops.as_ref());

    let e1 = ref_dir;
    let e2 = cross3(axis, ref_dir);
    let n = plane.normal;
    let h = dot3(sub3(plane.origin, apex), n);

    let c = dot3(n, axis);
    let n1 = dot3(n, e1);
    let n2 = dot3(n, e2);
    let n_perp = n1.hypot(n2);
    let (sa, ca) = half_angle.sin_cos();

    let coeff_a = c * ca;
    let coeff_b = n_perp * sa;
    let phi = if n_perp > 1e-15 { n2.atan2(n1) } else { 0.0 };

    let h_scale = norm3(sub3(plane.origin, apex)).max(1.0);
    if h.abs() <= 1e-12 * h_scale {
        // Plane passes through the cone apex: either point, single tangent line, or two rulings.
        if coeff_b <= 1e-14 {
            return Ok(());
        }
        let ratio = -coeff_a / coeff_b;
        if ratio.abs() >= 1.0 - 1e-11 {
            return Ok(());
        }
        let delta = ratio.acos();
        for u in [phi - delta, phi + delta] {
            slice_cone_ruling(face_id, face, plane, &eff_dom, trim_loops.as_ref(), u, out)?;
        }
        return Ok(());
    }

    if coeff_b <= 1e-12 * coeff_a.abs().max(1.0) {
        // Plane is perpendicular to the cone axis -> circular section at constant v0.
        let v0 = h / coeff_a;
        if v0 < eff_dom.v_min - 1e-9 || v0 > eff_dom.v_max + 1e-9 || v0.abs() <= 1e-12 {
            return Ok(());
        }
        let v_clamped = v0.clamp(eff_dom.v_min, eff_dom.v_max);
        let circ_r = (v_clamped.abs() * sa).max(1e-9);
        let full_n = circle_segments(circ_r, chord_tol);
        let span = (eff_dom.u_max - eff_dom.u_min).abs();
        let min_segs = if trim_loops.is_some() { 32 } else { 16 };
        let n_seg = (((span / TAU) * full_n as f64).ceil() as usize).max(min_segs);
        for k in 0..n_seg {
            let ua = eff_dom.u_min + (k as f64 / n_seg as f64) * span;
            let ub = eff_dom.u_min + ((k + 1) as f64 / n_seg as f64) * span;
            let (u_start, u_end) = if let Some((ref outer_uv, ref inner_uvs)) = trim_loops {
                let Some(clipped) = clip_param_segment_to_uv_trim(
                    ua,
                    ub,
                    &face.surface,
                    outer_uv,
                    inner_uvs,
                    &|u| Ok([u, v_clamped]),
                )?
                else {
                    continue;
                };
                clipped
            } else {
                (ua, ub)
            };
            if (u_end - u_start).abs() <= 1e-12 {
                continue;
            }
            let pa = face.surface.eval(u_start, v_clamped);
            let pb = face.surface.eval(u_end, v_clamped);
            push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
        }
        return Ok(());
    }

    // General conic section (ellipse, parabola, or hyperbola branch): v(u) = h / (A + B * cos(u - phi)).
    let intervals = collect_cone_u_intervals(&eff_dom, h, coeff_a, coeff_b, phi);

    let eval_conic_v = |u: f64| -> f64 {
        let denom = coeff_a + coeff_b * (u - phi).cos();
        (h / denom).clamp(eff_dom.v_min, eff_dom.v_max)
    };
    let eval_conic = |u: f64| -> [f64; 3] { face.surface.eval(u, eval_conic_v(u)) };

    for (ua, ub) in intervals {
        let clipped_ranges = if eff_dom.is_full_u {
            vec![(ua, ub)]
        } else {
            intersect_periodic_interval(ua, ub, eff_dom.u_min, eff_dom.u_max)
        };

        for (ra, rb) in clipped_ranges {
            if rb - ra <= 1e-11 {
                continue;
            }
            let max_r = (eff_dom.v_min.abs().max(eff_dom.v_max.abs()) * sa).max(chord_tol);
            let n_full = circle_segments(max_r, chord_tol);
            let n_init = (((rb - ra) / TAU) * n_full as f64).ceil() as usize;
            let n_init = n_init.max(if trim_loops.is_some() { 32 } else { 16 });

            let mut params = Vec::with_capacity(n_init + 1);
            for k in 0..=n_init {
                params.push(ra + (k as f64 / n_init as f64) * (rb - ra));
            }
            let refined = refine_conic_params(&params, &eval_conic, chord_tol);
            for pair in refined.windows(2) {
                let (u_start, u_end) = if let Some((ref outer_uv, ref inner_uvs)) = trim_loops {
                    let Some(clipped) = clip_param_segment_to_uv_trim(
                        pair[0],
                        pair[1],
                        &face.surface,
                        outer_uv,
                        inner_uvs,
                        &|u| Ok([u, eval_conic_v(u)]),
                    )?
                    else {
                        continue;
                    };
                    clipped
                } else {
                    (pair[0], pair[1])
                };
                if (u_end - u_start).abs() <= 1e-12 {
                    continue;
                }
                let pa = eval_conic(u_start);
                let pb = eval_conic(u_end);
                push_oriented_quadric_segment(face_id, face, plane, pa, pb, out)?;
            }
        }
    }

    Ok(())
}

fn collect_cone_u_intervals(
    dom: &QuadricDomain,
    h: f64,
    coeff_a: f64,
    coeff_b: f64,
    phi: f64,
) -> Vec<(f64, f64)> {
    let mut intervals = Vec::new();
    let cos_bound = |v: f64| ((h / v) - coeff_a) / coeff_b;

    if dom.v_max > 1e-12 {
        let va = dom.v_min.max(0.0);
        let vb = dom.v_max;
        if va < vb {
            let (w_lo, w_hi) = if h > 0.0 {
                (
                    cos_bound(vb),
                    if va > 0.0 {
                        cos_bound(va)
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if va > 0.0 {
                        cos_bound(va)
                    } else {
                        f64::NEG_INFINITY
                    },
                    cos_bound(vb),
                )
            };
            collect_cos_intervals(phi, w_lo, w_hi, &mut intervals);
        }
    }
    if dom.v_min < -1e-12 {
        let va = dom.v_min;
        let vb = dom.v_max.min(0.0);
        if va < vb {
            let (w_lo, w_hi) = if h > 0.0 {
                (
                    if vb < 0.0 {
                        cos_bound(vb)
                    } else {
                        f64::NEG_INFINITY
                    },
                    cos_bound(va),
                )
            } else {
                (
                    cos_bound(va),
                    if vb < 0.0 {
                        cos_bound(vb)
                    } else {
                        f64::INFINITY
                    },
                )
            };
            collect_cos_intervals(phi, w_lo, w_hi, &mut intervals);
        }
    }
    intervals
}

fn refine_conic_params(
    initial: &[f64],
    eval_pt: &impl Fn(f64) -> [f64; 3],
    chord_tol: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(initial.len());
    for pair in initial.windows(2) {
        out.push(pair[0]);
        subdivide_conic_span(pair[0], pair[1], eval_pt, chord_tol, 0, &mut out);
    }
    if let Some(&last) = initial.last() {
        out.push(last);
    }
    out
}

fn subdivide_conic_span(
    ua: f64,
    ub: f64,
    eval_pt: &impl Fn(f64) -> [f64; 3],
    chord_tol: f64,
    depth: usize,
    out: &mut Vec<f64>,
) {
    if depth >= 8 || ub - ua <= 1e-9 {
        return;
    }
    let pa = eval_pt(ua);
    let pb = eval_pt(ub);
    let um = 0.5 * (ua + ub);
    let pm = eval_pt(um);
    let ab = sub3(pb, pa);
    let len_sq = norm_sq3(ab);
    let dev = if len_sq <= 1e-24 {
        norm3(sub3(pm, pa))
    } else {
        let t = (dot3(sub3(pm, pa), ab) / len_sq).clamp(0.0, 1.0);
        norm3(sub3(pm, lerp3(pa, pb, t)))
    };
    if dev > chord_tol {
        subdivide_conic_span(ua, um, eval_pt, chord_tol, depth + 1, out);
        out.push(um);
        subdivide_conic_span(um, ub, eval_pt, chord_tol, depth + 1, out);
    }
}

/// Solves `lo <= vc + k_cos * cos(t) + k_sin * sin(t) <= hi` over a full period `[0, TAU)`.
fn cosine_band_intervals(vc: f64, k_cos: f64, k_sin: f64, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let amp = k_cos.hypot(k_sin);
    if amp <= 1e-14 {
        return if vc >= lo && vc <= hi {
            vec![(0.0, TAU)]
        } else {
            Vec::new()
        };
    }
    let phi = k_sin.atan2(k_cos);
    let w_lo = (lo - vc) / amp;
    let w_hi = (hi - vc) / amp;
    let mut intervals = Vec::new();
    collect_cos_intervals(phi, w_lo, w_hi, &mut intervals);
    intervals
}

/// Appends `[u_a, u_b]` intervals satisfying `w_lo <= cos(u - phi) <= w_hi`.
fn collect_cos_intervals(phi: f64, w_lo: f64, w_hi: f64, out: &mut Vec<(f64, f64)>) {
    let a = w_lo.max(-1.0);
    let b = w_hi.min(1.0);
    if a > b + 1e-12 {
        return;
    }
    let a = a.clamp(-1.0, 1.0);
    let b = b.clamp(-1.0, 1.0);
    if a <= -1.0 + 1e-12 && b >= 1.0 - 1e-12 {
        out.push((phi - PI, phi + PI));
        return;
    }
    let theta_inner = b.acos();
    let theta_outer = a.acos();
    if theta_inner <= 1e-12 {
        out.push((phi - theta_outer, phi + theta_outer));
    } else {
        out.push((phi - theta_outer, phi - theta_inner));
        out.push((phi + theta_inner, phi + theta_outer));
    }
}

fn intersect_periodic_interval(ua: f64, ub: f64, dom_min: f64, dom_max: f64) -> Vec<(f64, f64)> {
    let mut res = Vec::new();
    for k in -2..=2 {
        let shift = (k as f64) * TAU;
        let lo = (ua + shift).max(dom_min);
        let hi = (ub + shift).min(dom_max);
        if hi > lo + 1e-11 {
            res.push((lo, hi));
        }
    }
    res
}

fn slice_ssi_face(
    model: &BrepModel,
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    plane_surf: &Surface,
    chord_tol: f64,
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    let face_dom = match &face.surface {
        Surface::Torus { .. } => ((0.0, TAU), (0.0, TAU)),
        Surface::Nurbs(ns) => (ns.domain_u(), ns.domain_v()),
        _ => return Ok(()),
    };

    // Sample the face domain to compute a tight 3D bounding box and reject non-straddling faces.
    let (u0, u1) = face_dom.0;
    let (v0, v1) = face_dom.1;
    let n_samp = 16usize;
    let mut min_dist = f64::INFINITY;
    let mut max_dist = f64::NEG_INFINITY;
    let mut pu_min = f64::INFINITY;
    let mut pu_max = f64::NEG_INFINITY;
    let mut pv_min = f64::INFINITY;
    let mut pv_max = f64::NEG_INFINITY;

    for i in 0..=n_samp {
        let u = u0 + (u1 - u0) * (i as f64 / n_samp as f64);
        for j in 0..=n_samp {
            let v = v0 + (v1 - v0) * (j as f64 / n_samp as f64);
            let p = face.surface.try_eval(u, v)?;
            let d = plane.signed_distance(p);
            min_dist = min_dist.min(d);
            max_dist = max_dist.max(d);
            let (pu, pv) = plane_surf.uv_project(p)?;
            pu_min = pu_min.min(pu);
            pu_max = pu_max.max(pu);
            pv_min = pv_min.min(pv);
            pv_max = pv_max.max(pv);
        }
    }

    // Also include boundary loop samples so NURBS control-hull curvature cannot clip tightly.
    let mut boundary_pts = Vec::new();
    for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
        for_each_loop_sample_3d(model, lid, chord_tol.max(1e-2), |pt, _| {
            boundary_pts.push(pt);
        })?;
    }
    for &p in &boundary_pts {
        let d = plane.signed_distance(p);
        min_dist = min_dist.min(d);
        max_dist = max_dist.max(d);
        let (pu, pv) = plane_surf.uv_project(p)?;
        pu_min = pu_min.min(pu);
        pu_max = pu_max.max(pu);
        pv_min = pv_min.min(pv);
        pv_max = pv_max.max(pv);
    }

    let span_u = (pu_max - pu_min).max(1e-3);
    let span_v = (pv_max - pv_min).max(1e-3);
    let scale = span_u.max(span_v).max(1.0);
    let straddle_pad = 0.05 * scale + 1e-4;
    if min_dist > straddle_pad || max_dist < -straddle_pad {
        return Ok(());
    }

    let pad_u = 0.1 * span_u + 1e-2;
    let pad_v = 0.1 * span_v + 1e-2;
    let plane_dom: ParameterDomain2d = (
        (pu_min - pad_u, pu_max + pad_u),
        (pv_min - pad_v, pv_max + pad_v),
    );

    let ssi_tol = (chord_tol * 0.05).clamp(1e-9, 1e-7);
    let branches = intersect_surfaces_bounded(
        plane_surf,
        Some(plane_dom),
        &face.surface,
        Some(face_dom),
        ssi_tol,
    )?;

    if branches.is_empty() {
        return Ok(());
    }

    let trim_loops = extract_ssi_face_uv_trim(model, face, chord_tol.max(1e-3))?;

    for branch in branches {
        let SsiBranch::Curve3d {
            curve,
            t_range,
            pcurve2,
            ..
        } = branch
        else {
            continue;
        };

        let (t0, t1) = match t_range {
            Some((a, b)) if a.is_finite() && b.is_finite() && b > a => (a, b),
            _ => match &curve {
                Curve::Nurbs(nc) => nc.domain(),
                Curve::Circle { .. } | Curve::Ellipse { .. } => (0.0, TAU),
                Curve::Line { .. } => continue,
            },
        };

        let params = sample_curve_params(&curve, t0, t1, 32, chord_tol)?;
        for pair in params.windows(2) {
            let ta = pair[0];
            let tb = pair[1];
            let pa = curve.try_eval(ta)?;
            let pb = curve.try_eval(tb)?;
            if norm_sq3(sub3(pb, pa)) <= 1e-24 {
                continue;
            }
            let tm = 0.5 * (ta + tb);

            let Some((ref outer_uv, ref inner_uvs)) = trim_loops else {
                let mid = curve.try_eval(tm)?;
                let uv = resolve_ssi_uv(&face.surface, pcurve2.as_ref(), tm, mid)?;
                push_oriented_ssi_segment(face_id, face, plane, pa, pb, uv, out);
                continue;
            };

            let Some((t_start, t_end)) =
                clip_param_segment_to_uv_trim(ta, tb, &face.surface, outer_uv, inner_uvs, &|t| {
                    let pt = curve.try_eval(t)?;
                    resolve_ssi_uv(&face.surface, pcurve2.as_ref(), t, pt)
                })?
            else {
                continue;
            };
            let p_start = curve.try_eval(t_start)?;
            let p_end = curve.try_eval(t_end)?;

            if norm_sq3(sub3(p_end, p_start)) <= 1e-24 {
                continue;
            }
            let t_uv = 0.5 * (t_start + t_end);
            let pt_uv = curve.try_eval(t_uv)?;
            let uv = resolve_ssi_uv(&face.surface, pcurve2.as_ref(), t_uv, pt_uv)?;
            push_oriented_ssi_segment(face_id, face, plane, p_start, p_end, uv, out);
        }
    }

    Ok(())
}

fn resolve_ssi_uv(
    surface: &Surface,
    pcurve: Option<&Curve2d>,
    t: f64,
    pt3: [f64; 3],
) -> Result<[f64; 2], HlrError> {
    if let Some(pc) = pcurve
        && let Ok(uv) = pc.eval(t)
        && let Ok(ps) = surface.try_eval(uv[0], uv[1])
        && norm3(sub3(ps, pt3)) <= 1e-4
    {
        return Ok(uv);
    }
    let (u, v) = surface.uv_project(pt3)?;
    Ok([u, v])
}

fn clip_param_segment_to_uv_trim(
    ta: f64,
    tb: f64,
    surface: &Surface,
    outer_uv: &[[f64; 2]],
    inner_uvs: &[Vec<[f64; 2]>],
    uv_at: &impl Fn(f64) -> Result<[f64; 2], HlrError>,
) -> Result<Option<(f64, f64)>, HlrError> {
    let is_inside = |t: f64| -> Result<bool, HlrError> {
        let uv = uv_at(t)?;
        uv_inside_ssi_face(uv, surface, outer_uv, inner_uvs)
    };
    let bisect_crossing = |mut t_in: f64, mut t_out: f64| -> Result<f64, HlrError> {
        for _ in 0..28 {
            let t = 0.5 * (t_in + t_out);
            if is_inside(t)? {
                t_in = t;
            } else {
                t_out = t;
            }
        }
        Ok(0.5 * (t_in + t_out))
    };

    let in_a = is_inside(ta)?;
    let in_b = is_inside(tb)?;

    let clipped = match (in_a, in_b) {
        (true, true) => Some((ta, tb)),
        (true, false) => Some((ta, bisect_crossing(ta, tb)?)),
        (false, true) => Some((bisect_crossing(tb, ta)?, tb)),
        (false, false) => {
            let tm = 0.5 * (ta + tb);
            if is_inside(tm)? {
                Some((bisect_crossing(tm, ta)?, bisect_crossing(tm, tb)?))
            } else {
                None
            }
        }
    };
    Ok(clipped)
}

#[inline]
fn wrap_near(val: f64, target: f64) -> f64 {
    let k = ((target - val) / TAU).round();
    val + k * TAU
}

fn subdivide_pcurve_span(
    pc: &Curve2d,
    ta: f64,
    tb: f64,
    uv_tol: f64,
    depth: usize,
    out: &mut Vec<f64>,
) -> Result<(), HlrError> {
    if depth >= 8 || tb - ta <= 1e-11 * (ta.abs() + tb.abs() + 1.0) {
        return Ok(());
    }
    let pa = pc.eval(ta)?;
    let pb = pc.eval(tb)?;
    let tm = 0.5 * (ta + tb);
    let pm = pc.eval(tm)?;
    let ab = [pb[0] - pa[0], pb[1] - pa[1]];
    let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
    let am = [pm[0] - pa[0], pm[1] - pa[1]];
    let dev = if len_sq <= 1e-24 {
        am[0].hypot(am[1])
    } else {
        let frac = ((am[0] * ab[0] + am[1] * ab[1]) / len_sq).clamp(0.0, 1.0);
        let dx = pm[0] - (pa[0] + frac * ab[0]);
        let dy = pm[1] - (pa[1] + frac * ab[1]);
        dx.hypot(dy)
    };
    if dev > uv_tol {
        subdivide_pcurve_span(pc, ta, tm, uv_tol, depth + 1, out)?;
        out.push(tm);
        subdivide_pcurve_span(pc, tm, tb, uv_tol, depth + 1, out)?;
    }
    Ok(())
}

fn append_sampled_pcurve_uv(
    pc: &Curve2d,
    t_range: (f64, f64),
    sense: bool,
    sample_tol: f64,
    out: &mut Vec<[f64; 2]>,
) -> Result<(), HlrError> {
    let (t0, t1) = t_range;
    if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
        return Err(HlrError::InvalidGeometry(format!(
            "invalid coedge parameter range ({t0}, {t1})"
        )));
    }

    let mut seeds = Vec::new();
    let eps = 1e-12 * (t1 - t0).max(1.0);
    seeds.push(t0);
    if let Curve2d::Nurbs(nc) = pc {
        for &k in nc.knots() {
            if k > t0 + eps
                && k < t1 - eps
                && seeds.last().is_none_or(|&prev| (k - prev).abs() > eps)
            {
                seeds.push(k);
            }
        }
    }
    seeds.push(t1);

    let min_segs = 16usize;
    if seeds.len().saturating_sub(1) < min_segs {
        for k in 1..min_segs {
            let t = t0 + (t1 - t0) * (k as f64 / min_segs as f64);
            if seeds.iter().all(|&s| (s - t).abs() > eps) {
                seeds.push(t);
            }
        }
        seeds.sort_by(f64::total_cmp);
    }

    let uv_tol = if sample_tol.is_finite() && sample_tol > 0.0 {
        (sample_tol * 0.1).clamp(1e-6, 1e-3)
    } else {
        1e-4
    };
    let mut params = Vec::with_capacity(seeds.len() * 2);
    for pair in seeds.windows(2) {
        params.push(pair[0]);
        subdivide_pcurve_span(pc, pair[0], pair[1], uv_tol, 0, &mut params)?;
    }
    if let Some(&last) = seeds.last() {
        params.push(last);
    }

    if sense {
        if let Some((_, init)) = params.split_last() {
            for &t in init {
                out.push(pc.eval(t)?);
            }
        }
    } else if let Some((_, rest)) = params.split_first() {
        for &t in rest.iter().rev() {
            out.push(pc.eval(t)?);
        }
    }
    Ok(())
}

type UvTrimLoops = (Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>);

fn extract_ssi_face_uv_trim(
    model: &BrepModel,
    face: &Face,
    sample_tol: f64,
) -> Result<Option<UvTrimLoops>, HlrError> {
    // Full periodic torus without inner holes covers the entire [0, TAU]^2 parameter domain.
    if matches!(face.surface, Surface::Torus { .. }) && face.inner_loops.is_empty() {
        let ces = model.loop_coedges(face.outer_loop)?;
        let mut edge_counts = std::collections::BTreeMap::new();
        for ce_id in &ces {
            let ce = model
                .coedges
                .get(*ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            *edge_counts.entry(ce.edge).or_insert(0usize) += 1;
        }
        if !edge_counts.is_empty() && edge_counts.values().all(|&c| c >= 2) {
            return Ok(None);
        }
    }

    let extract_loop = |loop_id: LoopId| -> Result<Vec<[f64; 2]>, HlrError> {
        let ces = model.loop_coedges(loop_id)?;
        let mut pcurve_edges = Vec::with_capacity(ces.len());
        let mut all_have_pcurves = !ces.is_empty();
        for &ce_id in &ces {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let Some(ref pc) = ce.pcurve else {
                all_have_pcurves = false;
                break;
            };
            let edge = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            pcurve_edges.push((pc, edge.t_range, ce.sense));
        }

        if all_have_pcurves {
            let per_u = matches!(
                face.surface,
                Surface::Cylinder { .. }
                    | Surface::Cone { .. }
                    | Surface::Sphere { .. }
                    | Surface::Torus { .. }
            );
            let per_v = matches!(face.surface, Surface::Torus { .. });
            let is_cone = matches!(face.surface, Surface::Cone { .. });
            let mut uvs = Vec::new();
            let mut prev_end_uv: Option<[f64; 2]> = None;

            for (pc, t_range, sense) in pcurve_edges {
                let mut block = Vec::new();
                append_sampled_pcurve_uv(pc, t_range, sense, sample_tol, &mut block)?;
                let t_end = if sense { t_range.1 } else { t_range.0 };
                let mut end_uv = pc.eval(t_end)?;

                if (per_u || per_v)
                    && let Some(pe) = prev_end_uv
                    && let Some(&first) = block.first()
                {
                    let at_cone_apex = is_cone && (pe[1].abs() <= 1e-7 || first[1].abs() <= 1e-7);
                    if !at_cone_apex {
                        let du = if per_u {
                            wrap_near(first[0], pe[0]) - first[0]
                        } else {
                            0.0
                        };
                        let dv = if per_v {
                            wrap_near(first[1], pe[1]) - first[1]
                        } else {
                            0.0
                        };
                        if du != 0.0 || dv != 0.0 {
                            for pt in &mut block {
                                pt[0] += du;
                                pt[1] += dv;
                            }
                            end_uv[0] += du;
                            end_uv[1] += dv;
                        }
                    }
                }

                prev_end_uv = Some(end_uv);
                uvs.extend(block);
            }
            return Ok(uvs);
        }

        let mut pts3 = Vec::new();
        for_each_loop_sample_3d(model, loop_id, sample_tol, |pt, _| pts3.push(pt))?;
        let mut uvs = Vec::with_capacity(pts3.len());
        for pt in pts3 {
            let (u, v) = face.surface.uv_project(pt)?;
            uvs.push([u, v]);
        }
        unwrap_periodic_uv_sequence(&face.surface, &mut uvs);
        Ok(uvs)
    };

    let outer = extract_loop(face.outer_loop)?;
    if outer.len() < 3 || signed_twice_area_2d(&outer).abs() <= 1e-10 {
        return Ok(None);
    }

    let mut inners = Vec::with_capacity(face.inner_loops.len());
    for &in_lid in &face.inner_loops {
        let inner = extract_loop(in_lid)?;
        if inner.len() >= 3 && signed_twice_area_2d(&inner).abs() > 1e-10 {
            inners.push(inner);
        }
    }

    Ok(Some((outer, inners)))
}

fn uv_inside_ssi_face(
    uv: [f64; 2],
    surface: &Surface,
    outer: &[[f64; 2]],
    inners: &[Vec<[f64; 2]>],
) -> Result<bool, HlrError> {
    let candidates: Vec<[f64; 2]> = match surface {
        Surface::Torus { .. } => {
            let mut c = Vec::with_capacity(25);
            for ku in -2..=2 {
                for kv in -2..=2 {
                    c.push([uv[0] + (ku as f64) * TAU, uv[1] + (kv as f64) * TAU]);
                }
            }
            c
        }
        Surface::Cylinder { .. } | Surface::Cone { .. } | Surface::Sphere { .. } => (-2..=2)
            .map(|ku| [uv[0] + (ku as f64) * TAU, uv[1]])
            .collect(),
        Surface::Plane { .. } | Surface::Nurbs(_) => vec![uv],
    };

    for cand in candidates {
        if point_inside_or_on_ring_2d(cand, outer, 1e-7)? {
            let mut in_hole = false;
            for hole in inners {
                if point_strictly_inside_ring_2d(cand, hole)? {
                    in_hole = true;
                    break;
                }
            }
            if !in_hole {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn point_inside_or_on_ring_2d(pt: [f64; 2], ring: &[[f64; 2]], tol: f64) -> Result<bool, HlrError> {
    let n = ring.len();
    if n < 3 {
        return Ok(false);
    }
    let mut winding = 0_isize;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
        if len_sq > 0.0 {
            let t = (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
            let dx = pt[0] - (a[0] + t * ab[0]);
            let dy = pt[1] - (a[1] + t * ab[1]);
            if dx.hypot(dy) <= tol {
                return Ok(true);
            }
        }
        winding += winding_step(a, b, pt)?;
    }
    Ok(winding != 0)
}

fn push_oriented_ssi_segment(
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    a3: [f64; 3],
    b3: [f64; 3],
    uv_mid: [f64; 2],
    out: &mut Vec<RawCutSegment>,
) {
    if norm_sq3(sub3(b3, a3)) <= 1e-24 {
        return;
    }
    let n_face = face.face_normal_at(uv_mid[0], uv_mid[1]);
    let desired = cross3(n_face, plane.normal);
    let (sa3, sb3) = if dot3(sub3(b3, a3), desired) >= 0.0 {
        (a3, b3)
    } else {
        (b3, a3)
    };
    out.push(RawCutSegment {
        face: face_id,
        edge: None,
        a3: sa3,
        b3: sb3,
        a2: plane.uv_2d(sa3),
        b2: plane.uv_2d(sb3),
    });
}

fn push_oriented_quadric_segment(
    face_id: FaceId,
    face: &Face,
    plane: &SectionPlane,
    a3: [f64; 3],
    b3: [f64; 3],
    out: &mut Vec<RawCutSegment>,
) -> Result<(), HlrError> {
    if norm_sq3(sub3(b3, a3)) <= 1e-24 {
        return Ok(());
    }
    let mid = lerp3(a3, b3, 0.5);
    let (u, v) = face.surface.uv_project(mid)?;
    let n_face = face.face_normal_at(u, v);
    let desired = cross3(n_face, plane.normal);
    let (sa3, sb3) = if dot3(sub3(b3, a3), desired) >= 0.0 {
        (a3, b3)
    } else {
        (b3, a3)
    };
    out.push(RawCutSegment {
        face: face_id,
        edge: None,
        a3: sa3,
        b3: sb3,
        a2: plane.uv_2d(sa3),
        b2: plane.uv_2d(sb3),
    });
    Ok(())
}

fn deduplicate_and_cancel_segments(raw: Vec<RawCutSegment>) -> Vec<RawCutSegment> {
    const SEG_EPS: f64 = 1e-8;
    let mut cancelled = vec![false; raw.len()];

    for i in 0..raw.len() {
        if cancelled[i] {
            continue;
        }
        let si = &raw[i];
        if (si.a2[0] - si.b2[0]).hypot(si.a2[1] - si.b2[1]) <= 1e-11 {
            cancelled[i] = true;
            continue;
        }
        for j in (i + 1)..raw.len() {
            if cancelled[j] {
                continue;
            }
            let sj = &raw[j];
            let opposite = (si.a2[0] - sj.b2[0]).hypot(si.a2[1] - sj.b2[1]) <= SEG_EPS
                && (si.b2[0] - sj.a2[0]).hypot(si.b2[1] - sj.a2[1]) <= SEG_EPS;
            let identical = (si.a2[0] - sj.a2[0]).hypot(si.a2[1] - sj.a2[1]) <= SEG_EPS
                && (si.b2[0] - sj.b2[0]).hypot(si.b2[1] - sj.b2[1]) <= SEG_EPS;
            if opposite {
                cancelled[i] = true;
                cancelled[j] = true;
                break;
            }
            if identical {
                cancelled[j] = true;
            }
        }
    }

    raw.into_iter()
        .enumerate()
        .filter_map(|(i, seg)| if cancelled[i] { None } else { Some(seg) })
        .collect()
}

#[derive(Debug, Clone)]
struct RawLoop {
    face: Option<FaceId>,
    pts2: Vec<[f64; 2]>,
    pts3: Vec<[f64; 3]>,
}

fn chain_cut_loops(
    solid: SolidId,
    plane: &SectionPlane,
    segments: Vec<RawCutSegment>,
) -> Result<Vec<CutLoop>, HlrError> {
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    const SNAP_TOL: f64 = 1e-5;
    // Tessellated curved face borders can sag up to ~10 um from analytic quadric cuts.
    const CURVED_SNAP_TOL: f64 = 2.5e-2;
    let mut used = vec![false; segments.len()];
    let mut raw_loops: Vec<RawLoop> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let first = &segments[start_idx];
        let mut pts2 = vec![first.a2, first.b2];
        let mut pts3 = vec![first.a3, first.b3];
        let mut faces_seen = BTreeSet::new();
        faces_seen.insert(first.face);

        let start2 = first.a2;
        let mut cur2 = first.b2;

        loop {
            let close_dist = (cur2[0] - start2[0]).hypot(cur2[1] - start2[1]);
            if pts2.len() >= 3 && close_dist <= SNAP_TOL {
                pts2.pop();
                pts3.pop();
                break;
            }

            let mut best_next: Option<(usize, bool, f64)> = None;
            for (idx, seg) in segments.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                let d_fwd = (seg.a2[0] - cur2[0]).hypot(seg.a2[1] - cur2[1]);
                if d_fwd <= SNAP_TOL && best_next.is_none_or(|(_, _, bd)| d_fwd < bd) {
                    best_next = Some((idx, false, d_fwd));
                }
            }
            if best_next.is_none() {
                for (idx, seg) in segments.iter().enumerate() {
                    if used[idx] {
                        continue;
                    }
                    let d_rev = (seg.b2[0] - cur2[0]).hypot(seg.b2[1] - cur2[1]);
                    if d_rev <= SNAP_TOL && best_next.is_none_or(|(_, _, bd)| d_rev < bd) {
                        best_next = Some((idx, true, d_rev));
                    }
                }
            }
            if best_next.is_none() {
                if pts2.len() >= 3 && close_dist <= CURVED_SNAP_TOL {
                    pts2.pop();
                    pts3.pop();
                    break;
                }
                for (idx, seg) in segments.iter().enumerate() {
                    if used[idx] {
                        continue;
                    }
                    let d_fwd = (seg.a2[0] - cur2[0]).hypot(seg.a2[1] - cur2[1]);
                    let d_rev = (seg.b2[0] - cur2[0]).hypot(seg.b2[1] - cur2[1]);
                    let (rev, d) = if d_fwd <= d_rev {
                        (false, d_fwd)
                    } else {
                        (true, d_rev)
                    };
                    if d <= CURVED_SNAP_TOL && best_next.is_none_or(|(_, _, bd)| d < bd) {
                        best_next = Some((idx, rev, d));
                    }
                }
            }

            let Some((next_idx, rev, _)) = best_next else {
                return Err(HlrError::OpenCutLoop(format!(
                    "cut chain at ({:.6}, {:.6}) failed to close within tolerance",
                    cur2[0], cur2[1]
                )));
            };
            used[next_idx] = true;
            let seg = &segments[next_idx];
            faces_seen.insert(seg.face);
            let (end2, end3) = if rev {
                (seg.a2, seg.a3)
            } else {
                (seg.b2, seg.b3)
            };
            pts2.push(end2);
            pts3.push(end3);
            cur2 = end2;
        }

        dedup_closed_ring(&mut pts2, &mut pts3);
        if pts2.len() < 3 || signed_twice_area_2d(&pts2).abs() <= 1e-11 {
            continue;
        }
        let face_opt = if faces_seen.len() == 1 {
            faces_seen.into_iter().next()
        } else {
            None
        };
        raw_loops.push(RawLoop {
            face: face_opt,
            pts2,
            pts3,
        });
    }

    // Orient outer loops CCW (even nesting depth) and hole loops CW (odd nesting depth).
    let n_loops = raw_loops.len();
    let mut depths = Vec::with_capacity(n_loops);
    for (i, lp) in raw_loops.iter().enumerate() {
        let test_pt = lp.pts2[0];
        let mut depth = 0usize;
        for (j, other) in raw_loops.iter().enumerate() {
            if i == j {
                continue;
            }
            if point_strictly_inside_ring_2d(test_pt, &other.pts2)? {
                depth += 1;
            }
        }
        depths.push(depth);
    }

    let mut loops = Vec::with_capacity(n_loops);
    for (raw_lp, depth) in raw_loops.into_iter().zip(depths) {
        let is_outer = depth.is_multiple_of(2);
        let mut p2 = raw_lp.pts2;
        let mut p3 = raw_lp.pts3;
        let area = signed_twice_area_2d(&p2);
        if (is_outer && area < 0.0) || (!is_outer && area > 0.0) {
            p2.reverse();
            p3.reverse();
        }
        // Recompute world points cleanly if plane frame precision drifted.
        for (wp, &pp) in p3.iter_mut().zip(p2.iter()) {
            let projected = plane.point_from_uv(pp);
            if norm3(sub3(*wp, projected)) <= 1e-9 {
                *wp = projected;
            }
        }
        loops.push(CutLoop {
            solid,
            face: raw_lp.face,
            plane_points: p2,
            world_points: p3,
            is_outer,
        });
    }

    Ok(loops)
}

fn dedup_closed_ring(pts2: &mut Vec<[f64; 2]>, pts3: &mut Vec<[f64; 3]>) {
    let mut out2: Vec<[f64; 2]> = Vec::with_capacity(pts2.len());
    let mut out3: Vec<[f64; 3]> = Vec::with_capacity(pts3.len());
    for (&p2, &p3) in pts2.iter().zip(pts3.iter()) {
        if let Some(&last) = out2.last()
            && (last[0] - p2[0]).hypot(last[1] - p2[1]) <= 1e-11
        {
            continue;
        }
        out2.push(p2);
        out3.push(p3);
    }
    if out2.len() >= 2
        && (out2[0][0] - out2[out2.len() - 1][0]).hypot(out2[0][1] - out2[out2.len() - 1][1])
            <= 1e-11
    {
        out2.pop();
        out3.pop();
    }
    *pts2 = out2;
    *pts3 = out3;
}

pub(crate) fn point_strictly_inside_ring_2d(
    pt: [f64; 2],
    ring: &[[f64; 2]],
) -> Result<bool, HlrError> {
    let n = ring.len();
    if n < 3 {
        return Ok(false);
    }
    let mut winding = 0_isize;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        // Boundary exclusion check.
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
        if len_sq > 0.0 {
            let t = (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
            let dx = pt[0] - (a[0] + t * ab[0]);
            let dy = pt[1] - (a[1] + t * ab[1]);
            if dx.hypot(dy) <= 1e-9 {
                return Ok(false);
            }
        }

        winding += winding_step(a, b, pt)?;
    }
    Ok(winding != 0)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_6, TAU};

    use cadr_brep::{BooleanOp, BrepModel, Curve, Edge, Face, Solid, Surface, boolean_solids};

    use super::slice_solid;
    use crate::bvh::signed_twice_area_2d;
    use crate::error::HlrError;
    use crate::projection::{SectionPlane, dot3, norm_sq3, norm3, scale3, sub3};

    #[test]
    fn horizontal_section_of_box_and_cylinder_yields_ccw_loops() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let b_solid = model.make_box([1.0, 2.0, 0.0], [3.0, 4.0, 5.0])?;
        let plane = SectionPlane::horizontal(2.5)?;

        let box_sec = slice_solid(&model, b_solid, &plane, 1e-3)?;
        assert_eq!(box_sec.loops.len(), 1);
        let lp = &box_sec.loops[0];
        assert!(lp.is_outer);
        assert_eq!(lp.plane_points.len(), 4);
        let box_area = 0.5 * signed_twice_area_2d(&lp.plane_points);
        assert!((box_area - 12.0).abs() < 1e-10);

        let r = 2.0_f64;
        let cyl_solid = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, 5.0)?;
        let cyl_sec = slice_solid(&model, cyl_solid, &plane, 1e-3)?;
        assert_eq!(cyl_sec.loops.len(), 1);
        let clp = &cyl_sec.loops[0];
        assert!(clp.is_outer);
        for p in &clp.world_points {
            assert!((p[2] - 2.5).abs() < 1e-11);
            assert!((p[0].hypot(p[1]) - r).abs() < 1e-11);
        }
        assert!(0.5 * signed_twice_area_2d(&clp.plane_points) > 0.0);
        Ok(())
    }

    #[test]
    fn section_of_wall_with_window_hole_yields_ccw_outer_and_cw_inner() -> Result<(), HlrError> {
        // Wall 2.0 x 1.0 x 2.5 with centered 1.0 x 2.0 x 1.0 window opening via boolean Difference.
        let mut wall_model = BrepModel::new();
        let wall = wall_model.make_box([-1.0, 0.0, -1.25], [2.0, 1.0, 2.5])?;
        let mut win_model = BrepModel::new();
        let window = win_model.make_box([-0.5, -0.5, -0.5], [1.0, 2.0, 1.0])?;
        let (out_model, _) =
            boolean_solids(&wall_model, wall, &win_model, window, BooleanOp::Difference)?;
        let (sid, _) = out_model
            .solids
            .iter()
            .next()
            .ok_or_else(|| HlrError::InvalidGeometry("missing boolean solid".to_string()))?;

        // Vertical section plane at y = 0.5 slices parallel to wall faces, showing outer wall + window hole.
        let sec_plane = SectionPlane::vertical([0.0, 0.5, 0.0], [0.0, 1.0, 0.0])?;
        let res = slice_solid(&out_model, sid, &sec_plane, 1e-3)?;
        assert_eq!(res.loops.len(), 2);

        let outer_count = res.loops.iter().filter(|l| l.is_outer).count();
        let inner_count = res.loops.iter().filter(|l| !l.is_outer).count();
        assert_eq!(outer_count, 1);
        assert_eq!(inner_count, 1);

        let outer = res
            .loops
            .iter()
            .find(|l| l.is_outer)
            .ok_or_else(|| HlrError::InvalidGeometry("missing outer loop".to_string()))?;
        let inner = res
            .loops
            .iter()
            .find(|l| !l.is_outer)
            .ok_or_else(|| HlrError::InvalidGeometry("missing inner loop".to_string()))?;

        let outer_area = 0.5 * signed_twice_area_2d(&outer.plane_points);
        let inner_area = 0.5 * signed_twice_area_2d(&inner.plane_points);
        assert!((outer_area - 5.0).abs() < 1e-10);
        assert!((inner_area - (-1.0)).abs() < 1e-10);

        // Also test horizontal section of a slab with a vertical through-shaft hole.
        let mut slab_model = BrepModel::new();
        let slab = slab_model.make_box([-2.0, -2.0, 0.0], [4.0, 4.0, 2.0])?;
        let mut shaft_model = BrepModel::new();
        let shaft = shaft_model.make_box([-0.5, -0.5, -0.5], [1.0, 1.0, 3.0])?;
        let (holed_model, _) = boolean_solids(
            &slab_model,
            slab,
            &shaft_model,
            shaft,
            BooleanOp::Difference,
        )?;
        let (hsid, _) = holed_model
            .solids
            .iter()
            .next()
            .ok_or_else(|| HlrError::InvalidGeometry("missing holed slab".to_string()))?;
        let horiz = slice_solid(&holed_model, hsid, &SectionPlane::horizontal(1.0)?, 1e-3)?;
        assert_eq!(horiz.loops.len(), 2);
        let h_outer = horiz
            .loops
            .iter()
            .find(|l| l.is_outer)
            .ok_or_else(|| HlrError::InvalidGeometry("missing horizontal outer".to_string()))?;
        let h_inner = horiz
            .loops
            .iter()
            .find(|l| !l.is_outer)
            .ok_or_else(|| HlrError::InvalidGeometry("missing horizontal inner".to_string()))?;
        assert!((0.5 * signed_twice_area_2d(&h_outer.plane_points) - 16.0).abs() < 1e-10);
        assert!((0.5 * signed_twice_area_2d(&h_inner.plane_points) - (-1.0)).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn analytic_plane_cone_oblique_section_satisfies_exact_cone_equation() -> Result<(), HlrError> {
        // Build a closed cone frustum/cap B-Rep around Z from v=1 to v=5 with half_angle = pi/6.
        let half_angle = FRAC_PI_6;
        let apex = [0.0, 0.0, 0.0];
        let axis = [0.0, 0.0, 1.0];
        let (sa, ca) = half_angle.sin_cos();
        let v_min = 1.0_f64;
        let v_max = 5.0_f64;
        let r_bot = v_min * sa;
        let z_bot = v_min * ca;
        let r_top = v_max * sa;
        let z_top = v_max * ca;

        let mut model = BrepModel::new();
        let cone_surf = Surface::cone(apex, axis, None, half_angle)?;
        let Surface::Cone { ref_dir: u_dir, .. } = cone_surf else {
            return Err(HlrError::InvalidGeometry("expected Cone".to_string()));
        };

        let p_bot = [u_dir[0] * r_bot, u_dir[1] * r_bot, z_bot];
        let p_top = [u_dir[0] * r_top, u_dir[1] * r_top, z_top];
        let v_bot = model.add_vertex(p_bot)?;
        let v_top = model.add_vertex(p_top)?;

        let e_bot = model.edges.insert(Edge {
            start: v_bot,
            end: v_bot,
            curve: Curve::circle([0.0, 0.0, z_bot], axis, Some(u_dir), r_bot)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_top = model.edges.insert(Edge {
            start: v_top,
            end: v_top,
            curve: Curve::circle([0.0, 0.0, z_top], axis, Some(u_dir), r_top)?,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let seam_dir = sub3(p_top, p_bot);
        let e_seam = model.edges.insert(Edge {
            start: v_bot,
            end: v_top,
            curve: Curve::line(p_bot, seam_dir)?,
            t_range: (0.0, norm3(seam_dir)),
            radial_head: None,
        });

        let ph_box = model.make_box([100.0, 100.0, 100.0], [1.0, 1.0, 1.0])?;
        let ph_shell = model
            .solids
            .get(ph_box)
            .ok_or_else(|| HlrError::InvalidGeometry("placeholder solid".to_string()))?
            .outer_shell;
        let ph_face = model
            .shells
            .get(ph_shell)
            .ok_or_else(|| HlrError::InvalidGeometry("placeholder shell".to_string()))?
            .faces[0];
        let ph_loop = model
            .faces
            .get(ph_face)
            .ok_or_else(|| HlrError::InvalidGeometry("placeholder face".to_string()))?
            .outer_loop;
        let ph_ce = model
            .loops
            .get(ph_loop)
            .ok_or_else(|| HlrError::InvalidGeometry("placeholder loop".to_string()))?
            .coedge;

        let solid_id = model.solids.insert(Solid {
            outer_shell: ph_shell,
            inner_shells: Vec::new(),
        });
        let shell_id = model.shells.insert(cadr_brep::Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = model.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let make_face = |m: &mut BrepModel,
                         surf: Surface,
                         edges: &[(cadr_brep::EdgeId, bool)]|
         -> Result<cadr_brep::FaceId, HlrError> {
            let fid = m.faces.insert(Face {
                shell: shell_id,
                surface: surf,
                exact_plane: None,
                outer_loop: ph_loop,
                inner_loops: Vec::new(),
                sense: true,
            });
            let mut ces = Vec::with_capacity(edges.len());
            for &(eid, sense) in edges {
                let cid = m.coedges.insert(cadr_brep::CoEdge {
                    edge: eid,
                    face_loop: ph_loop,
                    sense,
                    pcurve: None,
                    next: ph_ce,
                    prev: ph_ce,
                    radial_next: ph_ce,
                    radial_prev: ph_ce,
                });
                ces.push((eid, cid));
            }
            let lid = m.loops.insert(cadr_brep::Loop {
                face: fid,
                coedge: ces[0].1,
                is_outer: true,
            });
            for i in 0..ces.len() {
                let cur = ces[i].1;
                let next = ces[(i + 1) % ces.len()].1;
                let prev = ces[(i + ces.len() - 1) % ces.len()].1;
                if let Some(ce) = m.coedges.get_mut(cur) {
                    ce.face_loop = lid;
                    ce.next = next;
                    ce.prev = prev;
                    ce.radial_next = cur;
                    ce.radial_prev = cur;
                }
                m.link_radial(ces[i].0, cur)?;
            }
            if let Some(f) = m.faces.get_mut(fid) {
                f.outer_loop = lid;
            }
            Ok(fid)
        };

        let f_bot = make_face(
            &mut model,
            Surface::plane_with_u([0.0, 0.0, z_bot], [0.0, 0.0, -1.0], u_dir)?,
            &[(e_bot, false)],
        )?;
        let f_top = make_face(
            &mut model,
            Surface::plane_with_u([0.0, 0.0, z_top], [0.0, 0.0, 1.0], u_dir)?,
            &[(e_top, true)],
        )?;
        let f_lat = make_face(
            &mut model,
            cone_surf,
            &[
                (e_bot, true),
                (e_seam, true),
                (e_top, false),
                (e_seam, false),
            ],
        )?;
        if let Some(sh) = model.shells.get_mut(shell_id) {
            sh.faces = vec![f_bot, f_top, f_lat];
        }

        // Oblique ellipse cut: normal tilted 15 deg from -Z so all points lie inside frustum.
        let oblique = SectionPlane::new([0.0, 0.0, 2.5], [0.25, 0.0, -1.0])?;
        let sec = slice_solid(&model, solid_id, &oblique, 1e-3)?;
        assert_eq!(sec.loops.len(), 1);
        let ell_loop = &sec.loops[0];
        assert!(ell_loop.is_outer);
        assert!(ell_loop.world_points.len() >= 16);

        let tan_sq = half_angle.tan().powi(2);
        for &p in &ell_loop.world_points {
            assert!(oblique.signed_distance(p).abs() < 1e-11);
            let rel = sub3(p, apex);
            let axial = dot3(rel, axis);
            let perp = sub3(rel, scale3(axis, axial));
            let lhs = axial * axial * tan_sq;
            let rhs = norm_sq3(perp);
            assert!(
                (lhs - rhs).abs() < 1e-11,
                "cone equation mismatch: lhs={lhs}, rhs={rhs}"
            );
        }

        // Hyperbolic section parallel to cone axis (x = 0.8), intersecting top cap cleanly.
        let hyper_plane = SectionPlane::vertical([0.8, 0.0, 0.0], [-1.0, 0.0, 0.0])?;
        let hyper_sec = slice_solid(&model, solid_id, &hyper_plane, 1e-3)?;
        assert_eq!(hyper_sec.loops.len(), 1);
        assert!(hyper_sec.loops[0].is_outer);
        for &p in &hyper_sec.loops[0].world_points {
            assert!(hyper_plane.signed_distance(p).abs() < 1e-11);
            let axial = dot3(sub3(p, apex), axis);
            if (axial - z_top).abs() > 1e-9 && (axial - z_bot).abs() > 1e-9 {
                let rel = sub3(p, apex);
                let perp = sub3(rel, scale3(axis, axial));
                assert!((axial * axial * tan_sq - norm_sq3(perp)).abs() < 1e-11);
            }
        }
        assert!(norm3(sub3(hyper_sec.loops[0].world_points[0], apex)) > 0.0);
        Ok(())
    }

    #[test]
    fn torus_meridional_and_equatorial_sections_match_exact_analytical_area() -> Result<(), HlrError>
    {
        use std::f64::consts::PI;

        use cadr_brep::make_torus;

        let major_r = 3.0_f64;
        let minor_r = 1.0_f64;
        let (model, torus) = make_torus(major_r, minor_r)?;

        // Meridional cut (y = 0) yields two disjoint circles of radius r, total area 2 * pi * r^2.
        let meridional = SectionPlane::vertical([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
        let merid_sec = slice_solid(&model, torus, &meridional, 5e-6)?;
        assert_eq!(merid_sec.loops.len(), 2);
        let mut merid_area = 0.0;
        for lp in &merid_sec.loops {
            assert!(lp.is_outer);
            assert!(lp.plane_points.len() >= 16);
            merid_area += 0.5 * signed_twice_area_2d(&lp.plane_points);
            for &p in &lp.world_points {
                assert!(meridional.signed_distance(p).abs() < 1e-8);
                let rho = p[0].hypot(p[1]);
                let tube_r = (rho - major_r).hypot(p[2]);
                assert!(
                    (tube_r - minor_r).abs() < 1e-6,
                    "torus point off surface: tube_r={tube_r}, expected={minor_r}"
                );
            }
        }
        let expected_merid = 2.0 * PI * minor_r * minor_r;
        let merid_rel_err = (merid_area - expected_merid).abs() / expected_merid;
        assert!(
            merid_rel_err < 1e-5,
            "meridional torus area rel_err={merid_rel_err} (got {merid_area}, expected {expected_merid})"
        );

        // Equatorial cut (z = 0) yields two concentric circles (R + r outer, R - r inner).
        let equatorial = SectionPlane::horizontal(0.0)?;
        let eq_sec = slice_solid(&model, torus, &equatorial, 5e-6)?;
        assert_eq!(eq_sec.loops.len(), 2);
        assert_eq!(eq_sec.loops.iter().filter(|l| l.is_outer).count(), 1);
        assert_eq!(eq_sec.loops.iter().filter(|l| !l.is_outer).count(), 1);
        let eq_area: f64 = eq_sec
            .loops
            .iter()
            .map(|l| 0.5 * signed_twice_area_2d(&l.plane_points))
            .sum();
        let expected_eq = 4.0 * PI * major_r * minor_r;
        let eq_rel_err = (eq_area - expected_eq).abs() / expected_eq;
        assert!(
            eq_rel_err < 1e-5,
            "equatorial torus area rel_err={eq_rel_err} (got {eq_area}, expected {expected_eq})"
        );

        Ok(())
    }

    #[test]
    fn nurbs_loft_horizontal_section_produces_closed_loop_with_exact_area() -> Result<(), HlrError>
    {
        use std::f64::consts::PI;

        use cadr_brep::{EndCondition, NurbsLoftSpec, loft_nurbs_solid};
        use cadr_nurbs::NurbsCurve;

        let sec0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let sec1 = NurbsCurve::circle_arc(
            [0.0, 0.0, 1.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.5,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let sec2 = NurbsCurve::circle_arc(
            [0.0, 0.0, 3.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.5,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let mut model = BrepModel::new();
        let (loft_solid, _) = loft_nurbs_solid(
            &mut model,
            &NurbsLoftSpec {
                sections: vec![sec0, sec1, sec2],
                start_condition: EndCondition::Free,
                end_condition: EndCondition::Free,
                guides: Vec::new(),
            },
        )?;

        let plane = SectionPlane::horizontal(1.5)?;
        let res = slice_solid(&model, loft_solid, &plane, 5e-6)?;
        assert_eq!(res.loops.len(), 1);
        let lp = &res.loops[0];
        assert!(lp.is_outer);
        assert!(lp.plane_points.len() >= 16);

        let area = 0.5 * signed_twice_area_2d(&lp.plane_points);
        let expected = PI * 2.5 * 2.5;
        let rel_err = (area - expected).abs() / expected;
        assert!(
            rel_err < 1e-5,
            "NURBS loft section area rel_err={rel_err} (got {area}, expected {expected})"
        );
        Ok(())
    }

    #[test]
    fn chain_cut_loops_snaps_curved_chord_sag_and_rejects_open_loops() -> Result<(), HlrError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let (face, _) = model
            .faces
            .iter()
            .next()
            .ok_or_else(|| HlrError::InvalidGeometry("missing box face".to_string()))?;
        let plane = SectionPlane::horizontal(0.0)?;

        let make_seg = |a2: [f64; 2], b2: [f64; 2]| super::RawCutSegment {
            face,
            edge: None,
            a3: plane.point_from_uv(a2),
            b3: plane.point_from_uv(b2),
            a2,
            b2,
        };

        let closed_with_sag = vec![
            make_seg([0.0, 0.0], [10.0, 0.0]),
            make_seg([10.01, 0.0], [10.0, 10.0]),
            make_seg([10.0, 10.0], [0.0, 10.0]),
            make_seg([0.0, 10.0], [0.0, 0.01]),
        ];
        let loops = super::chain_cut_loops(solid, &plane, closed_with_sag)?;
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].plane_points.len(), 4);

        let genuinely_open = vec![
            make_seg([0.0, 0.0], [10.0, 0.0]),
            make_seg([10.2, 0.0], [10.0, 10.0]),
            make_seg([10.0, 10.0], [0.0, 10.0]),
            make_seg([0.0, 10.0], [0.0, 0.0]),
        ];
        let err = super::chain_cut_loops(solid, &plane, genuinely_open);
        assert!(matches!(err, Err(HlrError::OpenCutLoop(_))));
        Ok(())
    }

    #[test]
    fn slice_ssi_face_clips_boundary_crossing_segments_within_submicron() -> Result<(), HlrError> {
        use cadr_nurbs::NurbsSurface;

        // Curved degree-(2,1) NURBS patch over [0, 1]^2:
        // S(u, v) = (2*u, 2*v, 0.8*u*(1 - u)).
        let ns = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            3,
            2,
            vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 2.0, 0.0, 1.0],
                [1.0, 0.0, 0.4, 1.0],
                [1.0, 2.0, 0.4, 1.0],
                [2.0, 0.0, 0.0, 1.0],
                [2.0, 2.0, 0.0, 1.0],
            ],
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        // Trim the face in UV to [0.17, 0.83] x [0.23, 0.77] so the SSI curve at v = 0.5
        // (y = 1.0) crosses the trim loop strictly between sample grid points.
        let (u_lo, u_hi) = (0.17_f64, 0.83_f64);
        let (v_lo, v_hi) = (0.23_f64, 0.77_f64);
        let corners_uv = [[u_lo, v_lo], [u_hi, v_lo], [u_hi, v_hi], [u_lo, v_hi]];

        let mut model = BrepModel::new();
        let (_, shell_id) = model.create_solid_shell();
        let mut verts = Vec::with_capacity(4);
        let mut pts = Vec::with_capacity(4);
        for &[u, v] in &corners_uv {
            let p = ns
                .eval(u, v)
                .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
            pts.push(p);
            verts.push(model.add_vertex(p)?);
        }

        let mut outer_edges = Vec::with_capacity(4);
        for i in 0..4 {
            let j = (i + 1) % 4;
            let dir = sub3(pts[j], pts[i]);
            let eid = model.add_edge(
                verts[i],
                verts[j],
                Curve::line(pts[i], dir)?,
                (0.0, norm3(dir)),
            );
            outer_edges.push((eid, true, None));
        }

        let face_id =
            model.add_face_with_loops(shell_id, Surface::Nurbs(ns), true, &outer_edges, &[])?;
        let face = model
            .faces
            .get(face_id)
            .ok_or_else(|| HlrError::InvalidGeometry("missing trimmed NURBS face".to_string()))?;

        let plane = SectionPlane::vertical([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])?;
        let plane_surf = plane.to_surface()?;
        let mut raw = Vec::new();
        super::slice_ssi_face(&model, face_id, face, &plane, &plane_surf, 5e-3, &mut raw)?;
        assert!(!raw.is_empty());

        let x_min_expected = 2.0 * u_lo;
        let x_max_expected = 2.0 * u_hi;
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        for seg in &raw {
            for p in [seg.a3, seg.b3] {
                assert!(plane.signed_distance(p).abs() < 1e-7);
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
            }
        }
        assert!(
            (min_x - x_min_expected).abs() < 1e-5,
            "entry x={min_x} not clipped to {x_min_expected}"
        );
        assert!(
            (max_x - x_max_expected).abs() < 1e-5,
            "exit x={max_x} not clipped to {x_max_expected}"
        );
        Ok(())
    }

    #[test]
    fn extract_ssi_face_uv_trim_uses_seam_pcurves_on_closed_u_nurbs() -> Result<(), HlrError> {
        use cadr_brep::Curve2d;
        use cadr_nurbs::{NurbsCurve, NurbsSurface};

        let radius = 2.0_f64;
        let height = 10.0_f64;
        let circle = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            radius,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let ns = NurbsSurface::extrude_curve(&circle, [0.0, 0.0, 1.0], height)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let v_bot = 0.25_f64;
        let v_top = 0.75_f64;
        let p_bot = ns
            .eval(0.0, v_bot)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let p_top = ns
            .eval(0.0, v_top)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let mut model = BrepModel::new();
        let (_, shell_id) = model.create_solid_shell();
        let v_bot_id = model.add_vertex(p_bot)?;
        let v_top_id = model.add_vertex(p_top)?;

        let bot_curve = NurbsCurve::circle_arc(
            [0.0, 0.0, height * v_bot],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            radius,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let top_curve = NurbsCurve::circle_arc(
            [0.0, 0.0, height * v_top],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            radius,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let e_bot = model.add_edge(v_bot_id, v_bot_id, Curve::nurbs(bot_curve), (0.0, 1.0));
        let e_top = model.add_edge(v_top_id, v_top_id, Curve::nurbs(top_curve), (0.0, 1.0));
        let seam_dir = sub3(p_top, p_bot);
        let e_seam = model.add_edge(
            v_bot_id,
            v_top_id,
            Curve::line(p_bot, seam_dir)?,
            (0.0, 1.0),
        );

        let outer_edges = [
            (
                e_bot,
                true,
                Some(Curve2d::Line {
                    origin: [0.0, v_bot],
                    dir: [1.0, 0.0],
                }),
            ),
            (
                e_seam,
                true,
                Some(Curve2d::Line {
                    origin: [1.0, v_bot],
                    dir: [0.0, v_top - v_bot],
                }),
            ),
            (
                e_top,
                false,
                Some(Curve2d::Line {
                    origin: [0.0, v_top],
                    dir: [1.0, 0.0],
                }),
            ),
            (
                e_seam,
                false,
                Some(Curve2d::Line {
                    origin: [0.0, v_bot],
                    dir: [0.0, v_top - v_bot],
                }),
            ),
        ];

        let face_id =
            model.add_face_with_loops(shell_id, Surface::Nurbs(ns), true, &outer_edges, &[])?;
        let face = model
            .faces
            .get(face_id)
            .ok_or_else(|| HlrError::InvalidGeometry("missing closed-U NURBS face".to_string()))?;

        let trim = super::extract_ssi_face_uv_trim(&model, face, 1e-3)?;
        let (outer_uv, inners) = trim.ok_or_else(|| {
            HlrError::InvalidGeometry("expected Some(outer_uv) for closed-U NURBS face".to_string())
        })?;
        assert!(inners.is_empty());

        let twice_area = signed_twice_area_2d(&outer_uv);
        assert!(
            (twice_area - 2.0 * (v_top - v_bot)).abs() < 1e-10,
            "unexpected twice_area={twice_area}"
        );

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &[u, v] in &outer_uv {
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        assert!(u_min.abs() < 1e-12 && (u_max - 1.0).abs() < 1e-12);
        assert!((v_min - v_bot).abs() < 1e-12 && (v_max - v_top).abs() < 1e-12);

        assert!(super::uv_inside_ssi_face(
            [0.5, 0.5],
            &face.surface,
            &outer_uv,
            &inners
        )?);
        assert!(!super::uv_inside_ssi_face(
            [0.5, v_bot - 0.1],
            &face.surface,
            &outer_uv,
            &inners
        )?);

        let below_plane = SectionPlane::horizontal(height * (v_bot - 0.1))?;
        let below_surf = below_plane.to_surface()?;
        let mut below_raw = Vec::new();
        super::slice_ssi_face(
            &model,
            face_id,
            face,
            &below_plane,
            &below_surf,
            5e-3,
            &mut below_raw,
        )?;
        assert!(below_raw.is_empty());

        Ok(())
    }

    #[test]
    fn nurbs_trimmed_cone_vertical_axis_section_clips_ruling_to_boundary_and_closes()
    -> Result<(), HlrError> {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

        use cadr_brep::Curve2d;
        use cadr_nurbs::{NurbsCurve, NurbsSurface};

        let half_angle = FRAC_PI_6;
        let apex = [0.0, 0.0, 0.0];
        let axis = [0.0, 0.0, 1.0];
        let cone_surf = Surface::cone(apex, axis, Some([1.0, 0.0, 0.0]), half_angle)?;

        let (sa, ca) = half_angle.sin_cos();
        let v_bot = 2.0_f64;
        let r_bot = v_bot * sa;
        let z_bot = v_bot * ca;
        let x_back = 0.4_f64;

        let n_samples = 65usize;
        let mut top_pts = Vec::with_capacity(n_samples);
        let mut inner_pts = Vec::with_capacity(n_samples);
        for k in 0..n_samples {
            let u = -FRAC_PI_4 + (k as f64 / (n_samples - 1) as f64) * FRAC_PI_2;
            let v_top = 4.5 + 1.2 * (2.0 * u).cos() + 0.5 * u.sin();
            top_pts.push(cone_surf.eval(u, v_top));
            inner_pts.push([x_back, x_back * u.tan(), v_top * ca + 0.6]);
        }

        let c_inner_raw = NurbsCurve::interpolate(&inner_pts, 3)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let c_top_raw = NurbsCurve::interpolate(&top_pts, 3)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let compat = NurbsCurve::make_compatible(&[c_inner_raw, c_top_raw])
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let c_inner = compat[0].clone();
        let c_top = compat[1].clone();

        let num_u = c_top.num_control_points();
        let mut surf_ctrl = Vec::with_capacity(num_u * 3);
        for i in 0..num_u {
            let p_in = c_inner.control_points()[i];
            let p_out = c_top.control_points()[i];
            let ci = [p_in[0] / p_in[3], p_in[1] / p_in[3], p_in[2] / p_in[3]];
            let co = [
                p_out[0] / p_out[3],
                p_out[1] / p_out[3],
                p_out[2] / p_out[3],
            ];
            let cm = [
                0.5 * (ci[0] + co[0]),
                0.5 * (ci[1] + co[1]),
                0.5 * (ci[2] + co[2]) + 0.25,
                1.0,
            ];
            surf_ctrl.push(p_in);
            surf_ctrl.push(cm);
            surf_ctrl.push(p_out);
        }
        let s_top = NurbsSurface::new(
            c_top.degree(),
            2,
            c_top.knots().to_vec(),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            num_u,
            3,
            surf_ctrl,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let iso_u0 = s_top
            .isocurve_u(0.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let iso_u1 = s_top
            .isocurve_u(1.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let p_bl = [x_back, -x_back, z_bot];
        let p_br = [x_back, x_back, z_bot];
        let p_fl = cone_surf.eval(-FRAC_PI_4, v_bot);
        let p_fr = cone_surf.eval(FRAC_PI_4, v_bot);
        let p_tl_in = c_inner
            .eval(0.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let p_tr_in = c_inner
            .eval(1.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let p_tl_out = c_top
            .eval(0.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let p_tr_out = c_top
            .eval(1.0)
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;

        let mut model = BrepModel::new();
        let (solid_id, shell_id) = model.create_solid_shell();
        let v_bl = model.add_vertex(p_bl)?;
        let v_br = model.add_vertex(p_br)?;
        let v_fl = model.add_vertex(p_fl)?;
        let v_fr = model.add_vertex(p_fr)?;
        let v_tl_in = model.add_vertex(p_tl_in)?;
        let v_tr_in = model.add_vertex(p_tr_in)?;
        let v_tl_out = model.add_vertex(p_tl_out)?;
        let v_tr_out = model.add_vertex(p_tr_out)?;

        let add_line = |m: &mut BrepModel,
                        a,
                        b,
                        pa: [f64; 3],
                        pb: [f64; 3]|
         -> Result<cadr_brep::EdgeId, HlrError> {
            let d = sub3(pb, pa);
            Ok(m.add_edge(a, b, Curve::line(pa, d)?, (0.0, norm3(d))))
        };
        let e_bot_back = add_line(&mut model, v_bl, v_br, p_bl, p_br)?;
        let e_bot_right = add_line(&mut model, v_br, v_fr, p_br, p_fr)?;
        let e_bot_arc = model.add_edge(
            v_fl,
            v_fr,
            Curve::circle([0.0, 0.0, z_bot], axis, Some([1.0, 0.0, 0.0]), r_bot)?,
            (7.0 * FRAC_PI_4, 9.0 * FRAC_PI_4),
        );
        let e_bot_left = add_line(&mut model, v_fl, v_bl, p_fl, p_bl)?;
        let e_back_left = add_line(&mut model, v_bl, v_tl_in, p_bl, p_tl_in)?;
        let e_back_right = add_line(&mut model, v_br, v_tr_in, p_br, p_tr_in)?;
        let e_front_left = add_line(&mut model, v_fl, v_tl_out, p_fl, p_tl_out)?;
        let e_front_right = add_line(&mut model, v_fr, v_tr_out, p_fr, p_tr_out)?;
        let e_top_back = model.add_edge(v_tl_in, v_tr_in, Curve::Nurbs(c_inner), (0.0, 1.0));
        let e_top_right = model.add_edge(v_tr_in, v_tr_out, Curve::Nurbs(iso_u1), (0.0, 1.0));
        let e_top_front =
            model.add_edge(v_tl_out, v_tr_out, Curve::Nurbs(c_top.clone()), (0.0, 1.0));
        let e_top_left = model.add_edge(v_tl_in, v_tl_out, Curve::Nurbs(iso_u0), (0.0, 1.0));

        let _f_bot = model.add_face_with_loops(
            shell_id,
            Surface::plane_with_u([0.0, 0.0, z_bot], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])?,
            true,
            &[
                (e_bot_back, true, None),
                (e_bot_right, true, None),
                (e_bot_arc, false, None),
                (e_bot_left, true, None),
            ],
            &[],
        )?;
        let f_cone = model.add_face_with_loops(
            shell_id,
            cone_surf.clone(),
            true,
            &[
                (e_bot_arc, true, None),
                (e_front_right, true, None),
                (e_top_front, false, None),
                (e_front_left, false, None),
            ],
            &[],
        )?;
        let _f_back = model.add_face_with_loops(
            shell_id,
            Surface::plane_with_u(p_bl, [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?,
            true,
            &[
                (e_bot_back, false, None),
                (e_back_left, true, None),
                (e_top_back, true, None),
                (e_back_right, false, None),
            ],
            &[],
        )?;
        let _f_right = model.add_face_with_loops(
            shell_id,
            Surface::plane_with_u(
                p_br,
                [-FRAC_PI_4.sin(), FRAC_PI_4.cos(), 0.0],
                [FRAC_PI_4.cos(), FRAC_PI_4.sin(), 0.0],
            )?,
            true,
            &[
                (e_bot_right, false, None),
                (e_back_right, true, None),
                (e_top_right, true, None),
                (e_front_right, false, None),
            ],
            &[],
        )?;
        let _f_left = model.add_face_with_loops(
            shell_id,
            Surface::plane_with_u(
                p_bl,
                [-FRAC_PI_4.cos(), -FRAC_PI_4.sin(), 0.0],
                [FRAC_PI_4.cos(), -FRAC_PI_4.sin(), 0.0],
            )?,
            true,
            &[
                (e_bot_left, false, None),
                (e_front_left, true, None),
                (e_top_left, false, None),
                (e_back_left, false, None),
            ],
            &[],
        )?;
        let _f_top = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(s_top),
            false,
            &[
                (
                    e_top_back,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_top_left,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_top_front,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 1.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_top_right,
                    false,
                    Some(Curve2d::Line {
                        origin: [1.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
            &[],
        )?;

        // Check NURBS loop sampling emits >= 16 points per NURBS edge rather than 1 vertex.
        let cone_face = model
            .faces
            .get(f_cone)
            .ok_or_else(|| HlrError::InvalidGeometry("missing cone face".to_string()))?;
        let mut nurbs_sample_count = 0usize;
        crate::bvh::for_each_loop_sample_3d(&model, cone_face.outer_loop, 1e-3, |_, _| {
            nurbs_sample_count += 1;
        })?;
        assert!(nurbs_sample_count >= 32);

        // Slice with a vertical plane passing through the cone axis at u_cut = 0.2.
        let u_cut = 0.2_f64;
        let plane = SectionPlane::vertical(apex, [-u_cut.sin(), u_cut.cos(), 0.0])?;

        // Locate exact intersection of c_top with plane.
        let mut t_lo = 0.0_f64;
        let mut t_hi = 1.0_f64;
        let d_lo = plane.signed_distance(
            c_top
                .eval(t_lo)
                .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?,
        );
        for _ in 0..50 {
            let tm = 0.5 * (t_lo + t_hi);
            let dm = plane.signed_distance(
                c_top
                    .eval(tm)
                    .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?,
            );
            if (dm >= 0.0) == (d_lo >= 0.0) {
                t_lo = tm;
            } else {
                t_hi = tm;
            }
        }
        let p_hit_exact = c_top
            .eval(0.5 * (t_lo + t_hi))
            .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let p_bot_exact = cone_surf.eval(u_cut, v_bot);

        let mut cone_raw = Vec::new();
        super::slice_cone_face(&model, f_cone, cone_face, &plane, 1e-3, &mut cone_raw)?;
        assert_eq!(cone_raw.len(), 1);
        let seg = &cone_raw[0];
        let (low_pt, high_pt) = if seg.a3[2] <= seg.b3[2] {
            (seg.a3, seg.b3)
        } else {
            (seg.b3, seg.a3)
        };
        let bot_err = norm3(sub3(low_pt, p_bot_exact));
        let top_err = norm3(sub3(high_pt, p_hit_exact));
        assert!(
            bot_err < 1e-5,
            "cone ruling bottom endpoint error {bot_err} >= 1e-5"
        );
        assert!(
            top_err < 1e-5,
            "cone ruling top endpoint error {top_err} >= 1e-5"
        );

        let res = slice_solid(&model, solid_id, &plane, 1e-3)?;
        assert_eq!(res.loops.len(), 1);
        let lp = &res.loops[0];
        assert!(lp.is_outer);
        assert!(0.5 * signed_twice_area_2d(&lp.plane_points) > 0.0);
        for &wp in &lp.world_points {
            assert!(plane.signed_distance(wp).abs() < 1e-7);
        }
        let loop_top_err = lp
            .world_points
            .iter()
            .map(|&wp| norm3(sub3(wp, p_hit_exact)))
            .fold(f64::INFINITY, f64::min);
        assert!(
            loop_top_err < 1e-5,
            "closed loop vertex missed curved NURBS boundary by {loop_top_err}"
        );

        Ok(())
    }

    #[test]
    fn cone_pcurve_trim_aligns_across_tau_seam_and_skips_apex_singularity() -> Result<(), HlrError>
    {
        use cadr_brep::Curve2d;

        let half_angle = FRAC_PI_6;
        let cone_surf = Surface::cone(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some([1.0, 0.0, 0.0]),
            half_angle,
        )?;
        let (sa, ca) = half_angle.sin_cos();

        // Cone sector spanning u in [0.2, 4.5] (> PI) from apex (v = 0) to v = 5.0,
        // with coedge 1 shifted by +TAU so seam alignment must fix non-apex edges while
        // skipping wrap_near across the apex (v = 0).
        let u_a = 0.2_f64;
        let u_b = 4.5_f64;
        let v_top = 5.0_f64;

        let mut model = BrepModel::new();
        let (_, shell_id) = model.create_solid_shell();
        let p_apex = [0.0, 0.0, 0.0];
        let p_a = cone_surf.eval(u_a, v_top);
        let p_b = cone_surf.eval(u_b, v_top);
        let v_apex = model.add_vertex(p_apex)?;
        let va = model.add_vertex(p_a)?;
        let vb = model.add_vertex(p_b)?;

        let e_ruling_b =
            model.add_edge(vb, v_apex, Curve::line(p_b, sub3(p_apex, p_b))?, (0.0, 1.0));
        let e_ruling_a = model.add_edge(v_apex, va, Curve::line(p_apex, p_a)?, (0.0, 1.0));
        let e_top_arc = model.add_edge(
            va,
            vb,
            Curve::circle(
                [0.0, 0.0, v_top * ca],
                [0.0, 0.0, 1.0],
                Some([1.0, 0.0, 0.0]),
                v_top * sa,
            )?,
            (u_a, u_b),
        );

        let face_id = model.add_face_with_loops(
            shell_id,
            cone_surf,
            true,
            &[
                (
                    e_ruling_b,
                    true,
                    Some(Curve2d::Line {
                        origin: [u_b, v_top],
                        dir: [0.0, -v_top],
                    }),
                ),
                (
                    e_ruling_a,
                    true,
                    Some(Curve2d::Line {
                        origin: [u_a, 0.0],
                        dir: [0.0, v_top],
                    }),
                ),
                (
                    e_top_arc,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, v_top],
                        dir: [1.0, 0.0],
                    }),
                ),
            ],
            &[],
        )?;
        let face = model
            .faces
            .get(face_id)
            .ok_or_else(|| HlrError::InvalidGeometry("missing apex cone face".to_string()))?;

        let trim = super::extract_ssi_face_uv_trim(&model, face, 1e-3)?;
        let (outer_uv, inners) = trim.ok_or_else(|| {
            HlrError::InvalidGeometry("expected UV trim for cone sector".to_string())
        })?;
        assert!(inners.is_empty());

        // Mid-sector point (2.0, 2.5) and its -TAU shift must be inside; complementary sector (5.5, 2.5) must be outside.
        assert!(super::uv_inside_ssi_face(
            [2.0, 2.5],
            &face.surface,
            &outer_uv,
            &inners
        )?);
        assert!(super::uv_inside_ssi_face(
            [2.0 - TAU, 2.5],
            &face.surface,
            &outer_uv,
            &inners
        )?);
        assert!(!super::uv_inside_ssi_face(
            [5.5, 2.5],
            &face.surface,
            &outer_uv,
            &inners
        )?);

        Ok(())
    }

    #[test]
    fn slice_planar_face_splits_across_single_coedge_closed_nurbs_inner_hole()
    -> Result<(), HlrError> {
        use cadr_nurbs::NurbsCurve;

        let mut model = BrepModel::new();
        let (_, shell_id) = model.create_solid_shell();

        let outer_pts = [
            [-5.0, -5.0, 0.0],
            [5.0, -5.0, 0.0],
            [5.0, 5.0, 0.0],
            [-5.0, 5.0, 0.0],
        ];
        let mut outer_verts = Vec::with_capacity(4);
        for &p in &outer_pts {
            outer_verts.push(model.add_vertex(p)?);
        }
        let mut outer_edges = Vec::with_capacity(4);
        for i in 0..4 {
            let j = (i + 1) % 4;
            let dir = sub3(outer_pts[j], outer_pts[i]);
            let eid = model.add_edge(
                outer_verts[i],
                outer_verts[j],
                Curve::line(outer_pts[i], dir)?,
                (0.0, norm3(dir)),
            );
            outer_edges.push((eid, true, None));
        }

        let hole_r = 2.0_f64;
        let hole_curve = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            hole_r,
            0.0,
            TAU,
        )
        .map_err(|e| HlrError::InvalidGeometry(e.to_string()))?;
        let hole_domain = hole_curve.domain();
        let v_hole = model.add_vertex([hole_r, 0.0, 0.0])?;
        let e_hole = model.add_edge(v_hole, v_hole, Curve::nurbs(hole_curve), hole_domain);

        let face_id = model.add_face_with_loops(
            shell_id,
            Surface::plane_with_u([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?,
            true,
            &outer_edges,
            &[vec![(e_hole, false, None)]],
        )?;
        let face = model
            .faces
            .get(face_id)
            .ok_or_else(|| HlrError::InvalidGeometry("missing planar face".to_string()))?;

        let plane = SectionPlane::vertical([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
        let plane_surf = plane.to_surface()?;
        let mut raw = Vec::new();
        super::slice_planar_face(&model, face_id, face, &plane, &plane_surf, 1e-4, &mut raw)?;

        assert_eq!(raw.len(), 2);
        let mut spans: Vec<(f64, f64)> = raw
            .iter()
            .map(|seg| {
                for p in [seg.a3, seg.b3] {
                    assert!(p[1].abs() < 1e-11);
                    assert!(p[2].abs() < 1e-11);
                }
                (seg.a3[0].min(seg.b3[0]), seg.a3[0].max(seg.b3[0]))
            })
            .collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));

        assert!((spans[0].0 - (-5.0)).abs() < 1e-4);
        assert!((spans[0].1 - (-hole_r)).abs() < 1e-4);
        assert!((spans[1].0 - hole_r).abs() < 1e-4);
        assert!((spans[1].1 - 5.0).abs() < 1e-4);
        Ok(())
    }
}
