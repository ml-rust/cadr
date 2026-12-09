//! Exact planar Constructive Solid Geometry (CSG) Booleans using rational arithmetic.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, TAU};

use cadr_predicates::{ExactInt, ExactPlane, ExactRational, intersect_line_plane_exact};

use crate::arena::{EdgeId, FaceId, LoopId, ShellId, SolidId, VertexId};
use crate::bvh::TriangleBvh;
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature, TopoTag,
};
use crate::ssi::{ParameterDomain2d, SsiBranch, intersect_surfaces_bounded};
use crate::surface::{
    Curve, Curve2d, LinePlaneIntersection, LineQuadricIntersection, Surface, SurfaceKind, add3,
    cross3, dot3, intersect_line_cylinder, intersect_line_plane, intersect_line_sphere, norm_sq3,
    norm3, normalize3, scale3, sub3,
};
use crate::topology::{
    BrepModel, Edge, Face, Shell, Solid, cross3_rat, in_bbox_2d_rat, orient2d_rat,
    signed_twice_area_2d_exact, sub3_rat,
};
use crate::trim::{
    PointInUv, TrimCurveInput, TrimmedEdgeSegment, add_loop_with_pcurves,
    build_synchronized_pcurve, classify_uv_point_in_face, face_uv_loops_unwrapped,
    reverse_trimmed_loop, split_face_in_uv, surface_periodicity,
};

/// Boolean set operation between two closed B-Rep solids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BooleanOp {
    /// Solid union `A U B`.
    Union,
    /// Solid difference `A \ B`.
    Difference,
    /// Solid intersection `A & B`.
    Intersection,
}

type ExactPoint2 = [ExactRational; 2];
type ExactPoint3 = [ExactRational; 3];

#[derive(Debug, Clone)]
struct PlaneFrame {
    plane: ExactPlane,
    drop_axis: usize,
    u_axis: usize,
    v_axis: usize,
}

impl PlaneFrame {
    fn from_plane(plane: ExactPlane) -> Result<Self, BrepError> {
        let mut drop_axis = 0usize;
        let mut best = plane.normal[0].abs();
        for (i, comp) in plane.normal.iter().enumerate().skip(1) {
            let cand = comp.abs();
            if cand > best {
                best = cand;
                drop_axis = i;
            }
        }
        if best.is_zero() {
            return Err(BrepError::DegenerateTopology(
                "zero normal in PlaneFrame".to_string(),
            ));
        }
        let a = (drop_axis + 1) % 3;
        let b = (drop_axis + 2) % 3;
        let (u_axis, v_axis) = if plane.normal[drop_axis].signum() > 0 {
            (a, b)
        } else {
            (b, a)
        };
        Ok(Self {
            plane,
            drop_axis,
            u_axis,
            v_axis,
        })
    }

    fn project(&self, p: &ExactPoint3) -> ExactPoint2 {
        [p[self.u_axis].clone(), p[self.v_axis].clone()]
    }

    fn lift(&self, q: &ExactPoint2) -> Result<ExactPoint3, BrepError> {
        let nu = &self.plane.normal[self.u_axis];
        let nv = &self.plane.normal[self.v_axis];
        let nd = &self.plane.normal[self.drop_axis];
        let rhs = -(&self.plane.d + &(&(nu * &q[0]) + &(nv * &q[1])));
        let dropped = rhs.checked_div(nd)?;
        let mut out = [
            ExactRational::zero(),
            ExactRational::zero(),
            ExactRational::zero(),
        ];
        out[self.u_axis] = q[0].clone();
        out[self.v_axis] = q[1].clone();
        out[self.drop_axis] = dropped;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct InputFace {
    source: u32,
    face_id: FaceId,
    plane: ExactPlane,
    frame: PlaneFrame,
    bbox_min: ExactPoint3,
    bbox_max: ExactPoint3,
    outer_3d: Vec<ExactPoint3>,
    inners_3d: Vec<Vec<ExactPoint3>>,
    outer_2d: Vec<ExactPoint2>,
    inners_2d: Vec<Vec<ExactPoint2>>,
    signature: FaceSignature,
}

#[derive(Debug, Clone)]
struct InputEdge {
    tag: TopoTag,
    start: ExactPoint3,
    end: ExactPoint3,
}

#[derive(Debug, Clone)]
struct Cell2D {
    outer: Vec<ExactPoint2>,
    inners: Vec<Vec<ExactPoint2>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointInPoly {
    Outside,
    OnBoundary,
    Inside,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellClass {
    Outside,
    Inside,
    CoplanarSame,
    CoplanarOpposite,
}

#[derive(Debug, Clone)]
struct SurvivingFace {
    source: u32,
    src_face_id: FaceId,
    evo_kind: EvolutionKind,
    plane: ExactPlane,
    outer: Vec<ExactPoint3>,
    inners: Vec<Vec<ExactPoint3>>,
}

/// Computes a Boolean operation (`Union`, `Difference`, or `Intersection`) between two
/// closed B-Rep solids, returning the resulting [`BrepModel`] and [`EvolutionHistory`].
///
/// Purely planar solids with straight edges run on the exact rational pipeline; solids
/// containing curved surfaces (`Cylinder`, `Cone`, `Sphere`, `Torus`, `Nurbs`) or curved
/// edges run on the hybrid SSI + `(u, v)` trimming + ray-casting Boolean pipeline.
pub fn boolean_solids(
    model_a: &BrepModel,
    solid_a: SolidId,
    model_b: &BrepModel,
    solid_b: SolidId,
    op: BooleanOp,
) -> Result<(BrepModel, EvolutionHistory), BrepError> {
    let _ = model_a.check_manifold_and_euler(solid_a)?;
    let _ = model_b.check_manifold_and_euler(solid_b)?;

    if is_pure_planar_linear(model_a, solid_a)? && is_pure_planar_linear(model_b, solid_b)? {
        return boolean_solids_planar(model_a, solid_a, model_b, solid_b, op);
    }

    boolean_solids_curved(model_a, solid_a, model_b, solid_b, op)
}

fn is_pure_planar_linear(model: &BrepModel, solid_id: SolidId) -> Result<bool, BrepError> {
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
    let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
    shell_ids.push(solid.outer_shell);
    shell_ids.extend_from_slice(&solid.inner_shells);

    for sid in shell_ids {
        let sh = model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
        for &fid in &sh.faces {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            if face.surface.kind() != SurfaceKind::Plane {
                return Ok(false);
            }
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in model.loop_coedges(lid)? {
                    let ce = model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    let e = model.edges.get(ce.edge).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                    })?;
                    if !matches!(e.curve, Curve::Line { .. }) {
                        return Ok(false);
                    }
                }
            }
        }
    }
    Ok(true)
}

fn boolean_solids_planar(
    model_a: &BrepModel,
    solid_a: SolidId,
    model_b: &BrepModel,
    solid_b: SolidId,
    op: BooleanOp,
) -> Result<(BrepModel, EvolutionHistory), BrepError> {
    let (faces_a, edges_a) = extract_solid_data(model_a, solid_a, 0)?;
    let (faces_b, edges_b) = extract_solid_data(model_b, solid_b, 1)?;

    let mut surviving = Vec::new();
    process_operand(&faces_a, &faces_b, 0, op, &mut surviving)?;
    process_operand(&faces_b, &faces_a, 1, op, &mut surviving)?;

    let mut history = EvolutionHistory::new();
    if surviving.is_empty() {
        record_all_deleted(&faces_a, &edges_a, &mut history);
        record_all_deleted(&faces_b, &edges_b, &mut history);
        return Ok((BrepModel::new(), history));
    }

    resolve_t_junctions(&mut surviving)?;

    let (out_model, face_map, out_edges) = build_output_model(&surviving)?;
    populate_history(
        &faces_a,
        &faces_b,
        &edges_a,
        &edges_b,
        &surviving,
        &face_map,
        &out_edges,
        op,
        &mut history,
    )?;

    for (sid, _) in out_model.solids.iter() {
        let _ = out_model.check_manifold_and_euler(sid)?;
    }

    Ok((out_model, history))
}

fn extract_solid_data(
    model: &BrepModel,
    solid_id: SolidId,
    source: u32,
) -> Result<(Vec<InputFace>, Vec<InputEdge>), BrepError> {
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
    let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
    shell_ids.push(solid.outer_shell);
    shell_ids.extend_from_slice(&solid.inner_shells);

    let mut out_faces = Vec::new();
    let mut seen_edges = BTreeSet::new();
    let mut out_edges = Vec::new();

    for sid in shell_ids {
        let sh = model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
        for &fid in &sh.faces {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            if face.surface.kind() != SurfaceKind::Plane {
                return Err(BrepError::UnsupportedSurface(format!(
                    "planar Boolean only supports Plane faces, got {:?}",
                    face.surface.kind()
                )));
            }

            let plane = face.exact_plane_oriented()?;
            let frame = PlaneFrame::from_plane(plane.clone())?;
            let outer_3d = extract_loop_exact(
                model,
                face.outer_loop,
                &mut seen_edges,
                &mut out_edges,
                source,
            )?;
            let mut inners_3d = Vec::with_capacity(face.inner_loops.len());
            for &in_lid in &face.inner_loops {
                inners_3d.push(extract_loop_exact(
                    model,
                    in_lid,
                    &mut seen_edges,
                    &mut out_edges,
                    source,
                )?);
            }

            let mut outer_2d: Vec<ExactPoint2> =
                outer_3d.iter().map(|p| frame.project(p)).collect();
            let mut outer_3d_aligned = outer_3d;
            let outer_area = signed_twice_area_2d_exact(&outer_2d);
            if outer_area.is_zero() {
                return Err(BrepError::DegenerateTopology(format!(
                    "face {fid:?} has zero-area outer loop"
                )));
            }
            if outer_area.signum() < 0 {
                outer_2d.reverse();
                outer_3d_aligned.reverse();
            }

            let mut inners_2d = Vec::with_capacity(inners_3d.len());
            let mut inners_3d_aligned = Vec::with_capacity(inners_3d.len());
            for mut inner in inners_3d {
                let mut i2: Vec<ExactPoint2> = inner.iter().map(|p| frame.project(p)).collect();
                let area = signed_twice_area_2d_exact(&i2);
                if area.is_zero() {
                    return Err(BrepError::DegenerateTopology(format!(
                        "face {fid:?} has zero-area inner loop"
                    )));
                }
                if area.signum() > 0 {
                    i2.reverse();
                    inner.reverse();
                }
                inners_2d.push(i2);
                inners_3d_aligned.push(inner);
            }

            let (bbox_min, bbox_max) = bbox3(&outer_3d_aligned)?;
            let (kind, normal, centroid, area) = model.face_centroid_and_area(fid)?;

            out_faces.push(InputFace {
                source,
                face_id: fid,
                plane,
                frame,
                bbox_min,
                bbox_max,
                outer_3d: outer_3d_aligned,
                inners_3d: inners_3d_aligned,
                outer_2d,
                inners_2d,
                signature: FaceSignature {
                    kind,
                    normal,
                    centroid,
                    area,
                },
            });
        }
    }

    Ok((out_faces, out_edges))
}

fn extract_loop_exact(
    model: &BrepModel,
    loop_id: LoopId,
    seen_edges: &mut BTreeSet<EdgeId>,
    out_edges: &mut Vec<InputEdge>,
    source: u32,
) -> Result<Vec<ExactPoint3>, BrepError> {
    let ces = model.loop_coedges(loop_id)?;
    let mut pts = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let e = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        if !matches!(e.curve, Curve::Line { .. }) {
            return Err(BrepError::UnsupportedSurface(
                "planar Boolean only supports Line edges".to_string(),
            ));
        }

        if seen_edges.insert(ce.edge) {
            let start_pt = vertex_exact(model, e.start)?;
            let end_pt = vertex_exact(model, e.end)?;
            let pt = if ce.sense {
                start_pt.clone()
            } else {
                end_pt.clone()
            };
            out_edges.push(InputEdge {
                tag: TopoTag::from_edge(source, ce.edge),
                start: start_pt,
                end: end_pt,
            });
            pts.push(pt);
        } else {
            let vid = if ce.sense { e.start } else { e.end };
            pts.push(vertex_exact(model, vid)?);
        }
    }
    Ok(pts)
}

fn vertex_exact(model: &BrepModel, id: VertexId) -> Result<ExactPoint3, BrepError> {
    let v = model
        .vertices
        .get(id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {id:?}")))?;
    if let Some(ex) = &v.exact {
        Ok(ex.clone())
    } else {
        Ok([
            ExactRational::from_f64(v.point[0])?,
            ExactRational::from_f64(v.point[1])?,
            ExactRational::from_f64(v.point[2])?,
        ])
    }
}

fn process_operand(
    own_faces: &[InputFace],
    other_faces: &[InputFace],
    source: u32,
    op: BooleanOp,
    surviving: &mut Vec<SurvivingFace>,
) -> Result<(), BrepError> {
    for face in own_faces {
        let cells = subdivide_face_against_solid(face, other_faces)?;
        let mut kept_cells = Vec::new();
        let mut flipped_kept_cells = Vec::new();

        for cell in cells {
            let sample_2d = find_interior_point_2d(&cell.outer, &cell.inners)?;
            let sample_3d = face.frame.lift(&sample_2d)?;
            let class = classify_point_against_faces(&sample_3d, &face.plane.normal, other_faces)?;
            match (source, op, class) {
                (0, BooleanOp::Union, CellClass::Outside | CellClass::CoplanarSame)
                | (0, BooleanOp::Intersection, CellClass::Inside | CellClass::CoplanarSame)
                | (0, BooleanOp::Difference, CellClass::Outside | CellClass::CoplanarOpposite)
                | (1, BooleanOp::Union, CellClass::Outside)
                | (1, BooleanOp::Intersection, CellClass::Inside) => {
                    kept_cells.push(cell);
                }
                (1, BooleanOp::Difference, CellClass::Inside) => {
                    flipped_kept_cells.push(cell);
                }
                _ => {}
            }
        }

        let evo_kind = if source == 1 && op == BooleanOp::Difference {
            EvolutionKind::Generated
        } else {
            EvolutionKind::Modified
        };

        if !kept_cells.is_empty() {
            let merged = merge_adjacent_cells_2d(&kept_cells)?;
            for cell in merged {
                surviving.push(lift_cell(face, &cell, evo_kind, false)?);
            }
        }
        if !flipped_kept_cells.is_empty() {
            let merged = merge_adjacent_cells_2d(&flipped_kept_cells)?;
            for cell in merged {
                surviving.push(lift_cell(face, &cell, evo_kind, true)?);
            }
        }
    }
    Ok(())
}

fn lift_cell(
    face: &InputFace,
    cell: &Cell2D,
    evo_kind: EvolutionKind,
    flip: bool,
) -> Result<SurvivingFace, BrepError> {
    let mut outer: Vec<ExactPoint3> = cell
        .outer
        .iter()
        .map(|p| face.frame.lift(p))
        .collect::<Result<Vec<_>, _>>()?;
    let mut inners: Vec<Vec<ExactPoint3>> = cell
        .inners
        .iter()
        .map(|lp| {
            lp.iter()
                .map(|p| face.frame.lift(p))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;

    let plane = if flip {
        outer.reverse();
        for inner in &mut inners {
            inner.reverse();
        }
        ExactPlane {
            normal: [
                -&face.plane.normal[0],
                -&face.plane.normal[1],
                -&face.plane.normal[2],
            ],
            d: -&face.plane.d,
        }
    } else {
        face.plane.clone()
    };

    Ok(SurvivingFace {
        source: face.source,
        src_face_id: face.face_id,
        evo_kind,
        plane,
        outer,
        inners,
    })
}

fn subdivide_face_against_solid(
    face: &InputFace,
    other_faces: &[InputFace],
) -> Result<Vec<Cell2D>, BrepError> {
    let mut raw_segments: Vec<(ExactPoint2, ExactPoint2)> = Vec::new();
    push_loop_segments_2d(&face.outer_2d, &mut raw_segments);
    for inner in &face.inners_2d {
        push_loop_segments_2d(inner, &mut raw_segments);
    }

    for other in other_faces {
        if !bboxes_overlap(
            &face.bbox_min,
            &face.bbox_max,
            &other.bbox_min,
            &other.bbox_max,
        ) {
            continue;
        }
        let cross = cross3_rat(&face.plane.normal, &other.plane.normal);
        if cross[0].is_zero() && cross[1].is_zero() && cross[2].is_zero() {
            if let Some(v0) = other.outer_3d.first()
                && face.plane.eval(v0).is_zero()
            {
                push_projected_loop_segments_2d(&other.outer_3d, &face.frame, &mut raw_segments);
                for inner in &other.inners_3d {
                    push_projected_loop_segments_2d(inner, &face.frame, &mut raw_segments);
                }
            }
            continue;
        }

        let cut_segs = intersect_face_polygon_with_plane(other, &face.plane)?;
        for (p0, p1) in cut_segs {
            let q0 = face.frame.project(&p0);
            let q1 = face.frame.project(&p1);
            if q0 != q1 {
                raw_segments.push((q0, q1));
            }
        }
    }

    raw_segments.retain(|(a, b)| a != b);
    let split_segs = split_and_filter_segments_2d(&raw_segments, &face.outer_2d, &face.inners_2d)?;
    build_cells_from_segments(&split_segs, &face.outer_2d, &face.inners_2d)
}

fn push_loop_segments_2d(pts: &[ExactPoint2], out: &mut Vec<(ExactPoint2, ExactPoint2)>) {
    let n = pts.len();
    for i in 0..n {
        let a = pts[i].clone();
        let b = pts[(i + 1) % n].clone();
        if a != b {
            out.push((a, b));
        }
    }
}

fn push_projected_loop_segments_2d(
    pts: &[ExactPoint3],
    frame: &PlaneFrame,
    out: &mut Vec<(ExactPoint2, ExactPoint2)>,
) {
    let Some(first_3d) = pts.first() else {
        return;
    };
    let first = frame.project(first_3d);
    let mut prev = first.clone();
    for p3 in pts.iter().skip(1) {
        let cur = frame.project(p3);
        if prev != cur {
            out.push((prev, cur.clone()));
        }
        prev = cur;
    }
    if prev != first {
        out.push((prev, first));
    }
}

fn intersect_face_polygon_with_plane(
    poly: &InputFace,
    plane: &ExactPlane,
) -> Result<Vec<(ExactPoint3, ExactPoint3)>, BrepError> {
    let dir = cross3_rat(&plane.normal, &poly.plane.normal);
    let mut dom_axis = 0usize;
    let mut best = dir[0].abs();
    for (i, comp) in dir.iter().enumerate().skip(1) {
        let cand = comp.abs();
        if cand > best {
            best = cand;
            dom_axis = i;
        }
    }
    if best.is_zero() {
        return Ok(Vec::new());
    }

    let mut hit_pts: Vec<ExactPoint3> = Vec::new();
    collect_loop_plane_hits(&poly.outer_3d, plane, &mut hit_pts)?;
    for inner in &poly.inners_3d {
        collect_loop_plane_hits(inner, plane, &mut hit_pts)?;
    }

    if hit_pts.len() < 2 {
        return Ok(Vec::new());
    }

    hit_pts.sort_by(|a, b| a[dom_axis].cmp(&b[dom_axis]));
    hit_pts.dedup();
    if hit_pts.len() < 2 {
        return Ok(Vec::new());
    }

    let half = ExactRational::new(ExactInt::one(), ExactInt::from_i64(2))?;
    let u = poly.frame.u_axis;
    let v = poly.frame.v_axis;
    let mut out = Vec::new();
    for w in hit_pts.windows(2) {
        let a = &w[0];
        let b = &w[1];
        let mid_2d = [&(&a[u] + &b[u]) * &half, &(&a[v] + &b[v]) * &half];
        if classify_point_in_polygon(&mid_2d, &poly.outer_2d, &poly.inners_2d)
            != PointInPoly::Outside
        {
            out.push((a.clone(), b.clone()));
        }
    }
    Ok(out)
}

fn collect_loop_plane_hits(
    pts: &[ExactPoint3],
    plane: &ExactPlane,
    hits: &mut Vec<ExactPoint3>,
) -> Result<(), BrepError> {
    let n = pts.len();
    for i in 0..n {
        let a = &pts[i];
        let b = &pts[(i + 1) % n];
        let da = plane.eval(a);
        let db = plane.eval(b);
        let sa = da.signum();
        let sb = db.signum();
        if sa == 0 {
            hits.push(a.clone());
        }
        if sb == 0 {
            hits.push(b.clone());
        }
        if sa * sb < 0 {
            hits.push(intersect_line_plane_exact(a, b, plane)?);
        }
    }
    Ok(())
}

fn split_and_filter_segments_2d(
    segments: &[(ExactPoint2, ExactPoint2)],
    outer: &[ExactPoint2],
    inners: &[Vec<ExactPoint2>],
) -> Result<Vec<(ExactPoint2, ExactPoint2)>, BrepError> {
    let m = segments.len();
    let mut splits: Vec<Vec<(ExactRational, ExactPoint2)>> = vec![Vec::new(); m];

    for i in 0..m {
        let (a, b) = &segments[i];
        let (ax_min, ax_max) = minmax_rat(&a[0], &b[0]);
        let (ay_min, ay_max) = minmax_rat(&a[1], &b[1]);

        for j in (i + 1)..m {
            let (c, d) = &segments[j];
            let (cx_min, cx_max) = minmax_rat(&c[0], &d[0]);
            let (cy_min, cy_max) = minmax_rat(&c[1], &d[1]);
            if ax_max < cx_min || cx_max < ax_min || ay_max < cy_min || cy_max < ay_min {
                continue;
            }

            let o1 = orient2d_rat(a, b, c);
            let o2 = orient2d_rat(a, b, d);
            let o3 = orient2d_rat(c, d, a);
            let o4 = orient2d_rat(c, d, b);

            if o1 != 0 && o2 != 0 && o1 != o2 && o3 != 0 && o4 != 0 && o3 != o4 {
                let dx1 = &b[0] - &a[0];
                let dy1 = &b[1] - &a[1];
                let dx2 = &d[0] - &c[0];
                let dy2 = &d[1] - &c[1];
                let denom = &(&dx1 * &dy2) - &(&dy1 * &dx2);
                let cx = &c[0] - &a[0];
                let cy = &c[1] - &a[1];
                let t = (&(&cx * &dy2) - &(&cy * &dx2)).checked_div(&denom)?;
                let u = (&(&cx * &dy1) - &(&cy * &dx1)).checked_div(&denom)?;
                let p = [&a[0] + &(&t * &dx1), &a[1] + &(&t * &dy1)];
                splits[i].push((t, p.clone()));
                splits[j].push((u, p));
            } else {
                if o1 == 0 && c != a && c != b && in_bbox_2d_rat(c, a, b) {
                    splits[i].push((param_on_segment_2d(c, a, b)?, c.clone()));
                }
                if o2 == 0 && d != a && d != b && in_bbox_2d_rat(d, a, b) {
                    splits[i].push((param_on_segment_2d(d, a, b)?, d.clone()));
                }
                if o3 == 0 && a != c && a != d && in_bbox_2d_rat(a, c, d) {
                    splits[j].push((param_on_segment_2d(a, c, d)?, a.clone()));
                }
                if o4 == 0 && b != c && b != d && in_bbox_2d_rat(b, c, d) {
                    splits[j].push((param_on_segment_2d(b, c, d)?, b.clone()));
                }
            }
        }
    }

    let mut dedup_set = BTreeSet::new();
    let mut out = Vec::new();
    for ((a, b), seg_splits) in segments.iter().zip(splits) {
        let mut pts = Vec::with_capacity(seg_splits.len() + 2);
        pts.push((ExactRational::zero(), a.clone()));
        pts.push((ExactRational::one(), b.clone()));
        pts.extend(seg_splits);
        pts.sort_by(|x, y| x.0.cmp(&y.0));
        pts.dedup_by(|x, y| x.0 == y.0);

        for w in pts.windows(2) {
            let p0 = &w[0].1;
            let p1 = &w[1].1;
            if p0 == p1 {
                continue;
            }
            let mid = midpoint2(p0, p1)?;
            if classify_point_in_polygon(&mid, outer, inners) == PointInPoly::Outside {
                continue;
            }
            let key = if p0 < p1 {
                (p0.clone(), p1.clone())
            } else {
                (p1.clone(), p0.clone())
            };
            if dedup_set.insert(key.clone()) {
                out.push(key);
            }
        }
    }

    Ok(out)
}

fn build_cells_from_segments(
    segments: &[(ExactPoint2, ExactPoint2)],
    face_outer: &[ExactPoint2],
    face_inners: &[Vec<ExactPoint2>],
) -> Result<Vec<Cell2D>, BrepError> {
    let mut vert_map: BTreeMap<ExactPoint2, usize> = BTreeMap::new();
    let mut verts: Vec<ExactPoint2> = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(segments.len());

    for (a, b) in segments {
        let ua = get_or_insert_vert(a, &mut vert_map, &mut verts);
        let ub = get_or_insert_vert(b, &mut vert_map, &mut verts);
        if ua != ub {
            edges.push((ua, ub));
        }
    }

    loop {
        edges = prune_degree_one_edges(verts.len(), edges);
        if edges.is_empty() {
            return Ok(Vec::new());
        }

        let (cycles, bridge_edges) = extract_dcel_cycles(&verts, &edges)?;
        if !bridge_edges.is_empty() {
            let bridge_set: BTreeSet<usize> = bridge_edges.into_iter().collect();
            edges = edges
                .into_iter()
                .enumerate()
                .filter_map(|(idx, e)| (!bridge_set.contains(&idx)).then_some(e))
                .collect();
            continue;
        }

        return assemble_cells_from_cycles(&verts, &cycles, face_outer, face_inners);
    }
}

fn prune_degree_one_edges(num_verts: usize, mut edges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut deg = vec![0usize; num_verts];
    loop {
        deg.fill(0);
        for &(u, v) in &edges {
            deg[u] += 1;
            deg[v] += 1;
        }
        let before = edges.len();
        edges.retain(|&(u, v)| deg[u] >= 2 && deg[v] >= 2);
        if edges.len() == before {
            return edges;
        }
    }
}

fn extract_dcel_cycles(
    verts: &[ExactPoint2],
    edges: &[(usize, usize)],
) -> Result<(Vec<Vec<usize>>, Vec<usize>), BrepError> {
    let num_he = edges.len() * 2;
    let mut he_origin = vec![0usize; num_he];
    let mut he_dest = vec![0usize; num_he];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];

    for (eid, &(u, v)) in edges.iter().enumerate() {
        let h0 = 2 * eid;
        let h1 = 2 * eid + 1;
        he_origin[h0] = u;
        he_dest[h0] = v;
        he_origin[h1] = v;
        he_dest[h1] = u;
        adj[u].push(h0);
        adj[v].push(h1);
    }

    let mut pos_in_adj = vec![0usize; num_he];
    for (v_idx, list) in adj.iter_mut().enumerate() {
        let origin = &verts[v_idx];
        list.sort_by(|&h_a, &h_b| {
            let da = [
                &verts[he_dest[h_a]][0] - &origin[0],
                &verts[he_dest[h_a]][1] - &origin[1],
            ];
            let db = [
                &verts[he_dest[h_b]][0] - &origin[0],
                &verts[he_dest[h_b]][1] - &origin[1],
            ];
            cmp_ccw_dir(&da, &db)
        });
        for (pos, &he) in list.iter().enumerate() {
            pos_in_adj[he] = pos;
        }
    }

    let mut next_he = vec![0usize; num_he];
    for he in 0..num_he {
        let v = he_dest[he];
        let twin = he ^ 1;
        let deg = adj[v].len();
        if deg == 0 {
            return Err(BrepError::BooleanError(
                "isolated vertex in DCEL cycle extraction".to_string(),
            ));
        }
        let prev_idx = (pos_in_adj[twin] + deg - 1) % deg;
        next_he[he] = adj[v][prev_idx];
    }

    let mut cycle_of = vec![usize::MAX; num_he];
    let mut cycles: Vec<Vec<usize>> = Vec::new();
    for start in 0..num_he {
        if cycle_of[start] != usize::MAX {
            continue;
        }
        let cid = cycles.len();
        let mut cyc = Vec::new();
        let mut cur = start;
        for _ in 0..=num_he {
            if cycle_of[cur] != usize::MAX {
                break;
            }
            cycle_of[cur] = cid;
            cyc.push(he_origin[cur]);
            cur = next_he[cur];
            if cur == start {
                break;
            }
        }
        if cur != start {
            return Err(BrepError::BooleanError(
                "non-closing half-edge cycle in DCEL".to_string(),
            ));
        }
        cycles.push(cyc);
    }

    let mut bridges = Vec::new();
    for eid in 0..edges.len() {
        if cycle_of[2 * eid] == cycle_of[2 * eid + 1] {
            bridges.push(eid);
        }
    }
    Ok((cycles, bridges))
}

fn assemble_cells_from_cycles(
    verts: &[ExactPoint2],
    cycles: &[Vec<usize>],
    face_outer: &[ExactPoint2],
    face_inners: &[Vec<ExactPoint2>],
) -> Result<Vec<Cell2D>, BrepError> {
    let mut ccw_cycles: Vec<(Vec<ExactPoint2>, ExactRational)> = Vec::new();
    let mut cw_cycles: Vec<(Vec<ExactPoint2>, ExactRational)> = Vec::new();

    for cyc in cycles {
        if cyc.len() < 3 {
            continue;
        }
        let pts: Vec<ExactPoint2> = cyc.iter().map(|&idx| verts[idx].clone()).collect();
        let ta = signed_twice_area_2d_exact(&pts);
        match ta.signum() {
            1 => ccw_cycles.push((pts, ta)),
            -1 => cw_cycles.push((pts, -ta)),
            _ => {}
        }
    }

    // Nest CW hole cycles before interior sampling so hole-covered midpoints are avoided.
    let cells = nest_cw_holes(ccw_cycles, cw_cycles)?;
    let mut valid = Vec::with_capacity(cells.len());
    for cell in cells {
        let sample = find_interior_point_2d(&cell.outer, &cell.inners)?;
        if classify_point_in_polygon(&sample, face_outer, face_inners) == PointInPoly::Inside {
            valid.push(cell);
        }
    }
    Ok(valid)
}

fn nest_cw_holes(
    ccw: Vec<(Vec<ExactPoint2>, ExactRational)>,
    cw: Vec<(Vec<ExactPoint2>, ExactRational)>,
) -> Result<Vec<Cell2D>, BrepError> {
    let mut holes_for: Vec<Vec<Vec<ExactPoint2>>> = vec![Vec::new(); ccw.len()];
    for (cw_pts, cw_abs_area) in cw {
        let mut mid_sample = None;
        for i in 0..cw_pts.len() {
            let a = &cw_pts[i];
            let b = &cw_pts[(i + 1) % cw_pts.len()];
            if a != b {
                mid_sample = Some(midpoint2(a, b)?);
                break;
            }
        }
        let Some(mid) = mid_sample else {
            continue;
        };

        let mut best_parent: Option<(usize, &ExactRational)> = None;
        for (idx, (c_pts, c_area)) in ccw.iter().enumerate() {
            if *c_area <= cw_abs_area {
                continue;
            }
            if classify_point_in_polygon(&mid, c_pts, &[]) == PointInPoly::Inside
                && best_parent.is_none_or(|(_, best_area)| c_area < best_area)
            {
                best_parent = Some((idx, c_area));
            }
        }

        if let Some((parent_idx, _)) = best_parent {
            holes_for[parent_idx].push(cw_pts);
        }
    }

    Ok(ccw
        .into_iter()
        .zip(holes_for)
        .map(|((outer, _), inners)| Cell2D { outer, inners })
        .collect())
}

fn merge_adjacent_cells_2d(cells: &[Cell2D]) -> Result<Vec<Cell2D>, BrepError> {
    if cells.len() <= 1 {
        return Ok(cells.to_vec());
    }

    let mut vert_map: BTreeMap<ExactPoint2, usize> = BTreeMap::new();
    let mut verts: Vec<ExactPoint2> = Vec::new();
    let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for cell in cells {
        count_directed_loop(&cell.outer, &mut vert_map, &mut verts, &mut edge_counts);
        for inner in &cell.inners {
            count_directed_loop(inner, &mut vert_map, &mut verts, &mut edge_counts);
        }
    }

    let mut remaining: Vec<(usize, usize)> = Vec::new();
    for (&(u, v), &cnt) in &edge_counts {
        let rev_cnt = edge_counts.get(&(v, u)).copied().unwrap_or(0);
        if cnt > rev_cnt {
            for _ in 0..(cnt - rev_cnt) {
                remaining.push((u, v));
            }
        }
    }

    extract_cells_from_indexed_edges(&verts, &remaining)
}

fn count_directed_loop(
    pts: &[ExactPoint2],
    vert_map: &mut BTreeMap<ExactPoint2, usize>,
    verts: &mut Vec<ExactPoint2>,
    counts: &mut BTreeMap<(usize, usize), usize>,
) {
    let n = pts.len();
    for i in 0..n {
        let u = get_or_insert_vert(&pts[i], vert_map, verts);
        let v = get_or_insert_vert(&pts[(i + 1) % n], vert_map, verts);
        if u != v {
            *counts.entry((u, v)).or_insert(0) += 1;
        }
    }
}

fn extract_cells_from_indexed_edges(
    verts: &[ExactPoint2],
    edges: &[(usize, usize)],
) -> Result<Vec<Cell2D>, BrepError> {
    if edges.is_empty() {
        return Ok(Vec::new());
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    for (eid, &(u, _)) in edges.iter().enumerate() {
        adj[u].push(eid);
    }

    for (v_idx, list) in adj.iter_mut().enumerate() {
        let origin = &verts[v_idx];
        list.sort_by(|&e_a, &e_b| {
            let da = [
                &verts[edges[e_a].1][0] - &origin[0],
                &verts[edges[e_a].1][1] - &origin[1],
            ];
            let db = [
                &verts[edges[e_b].1][0] - &origin[0],
                &verts[edges[e_b].1][1] - &origin[1],
            ];
            cmp_ccw_dir(&da, &db)
        });
    }

    let mut used = vec![false; edges.len()];
    let mut cycles: Vec<Vec<ExactPoint2>> = Vec::new();
    for start_e in 0..edges.len() {
        if used[start_e] {
            continue;
        }
        let mut cyc = Vec::new();
        let mut cur_e = start_e;
        let start_v = edges[start_e].0;
        for _ in 0..=edges.len() {
            used[cur_e] = true;
            let (u, v) = edges[cur_e];
            cyc.push(verts[u].clone());
            if v == start_v && cyc.len() >= 3 {
                break;
            }
            let back_dir = [&verts[u][0] - &verts[v][0], &verts[u][1] - &verts[v][1]];
            let mut unused_iter = adj[v].iter().copied().rev().filter(|&eid| !used[eid]);
            let Some(first_unused) = unused_iter.next() else {
                break;
            };
            // Pick outgoing edge stepping clockwise from `back_dir` (keeps face interior on left).
            let mut chosen = first_unused;
            for cand in std::iter::once(first_unused).chain(unused_iter) {
                let d = [
                    &verts[edges[cand].1][0] - &verts[v][0],
                    &verts[edges[cand].1][1] - &verts[v][1],
                ];
                if cmp_ccw_dir(&d, &back_dir) == Ordering::Less {
                    chosen = cand;
                    break;
                }
            }
            cur_e = chosen;
        }
        if cyc.len() >= 3 {
            cycles.push(cyc);
        }
    }

    let mut ccw: Vec<(Vec<ExactPoint2>, ExactRational)> = Vec::new();
    let mut cw: Vec<(Vec<ExactPoint2>, ExactRational)> = Vec::new();
    for cyc in cycles {
        let ta = signed_twice_area_2d_exact(&cyc);
        match ta.signum() {
            1 => ccw.push((cyc, ta)),
            -1 => cw.push((cyc, -ta)),
            _ => {}
        }
    }

    nest_cw_holes(ccw, cw)
}

fn find_interior_point_2d(
    outer: &[ExactPoint2],
    inners: &[Vec<ExactPoint2>],
) -> Result<ExactPoint2, BrepError> {
    let mut ys: Vec<&ExactRational> = outer.iter().map(|p| &p[1]).collect();
    for inner in inners {
        ys.extend(inner.iter().map(|p| &p[1]));
    }
    ys.sort();
    ys.dedup();
    if ys.len() < 2 {
        return Err(BrepError::DegenerateTopology(
            "degenerate 2D cell with single y coordinate".to_string(),
        ));
    }

    let half = ExactRational::new(ExactInt::one(), ExactInt::from_i64(2))?;
    for w in ys.windows(2) {
        let y_mid = &(w[0] + w[1]) * &half;
        let mut xs = Vec::new();
        collect_scanline_x_crossings(outer, &y_mid, &mut xs)?;
        for inner in inners {
            collect_scanline_x_crossings(inner, &y_mid, &mut xs)?;
        }
        xs.sort();
        for pair in xs.as_chunks::<2>().0 {
            if pair[0] < pair[1] {
                let x_mid = &(&pair[0] + &pair[1]) * &half;
                return Ok([x_mid, y_mid]);
            }
        }
    }

    Err(BrepError::DegenerateTopology(
        "failed to find exact interior point in 2D cell".to_string(),
    ))
}

fn collect_scanline_x_crossings(
    pts: &[ExactPoint2],
    y_mid: &ExactRational,
    xs: &mut Vec<ExactRational>,
) -> Result<(), BrepError> {
    let n = pts.len();
    for i in 0..n {
        let a = &pts[i];
        let b = &pts[(i + 1) % n];
        if (&a[1] < y_mid && &b[1] > y_mid) || (&b[1] < y_mid && &a[1] > y_mid) {
            let t = (y_mid - &a[1]).checked_div(&(&b[1] - &a[1]))?;
            xs.push(&a[0] + &(&t * &(&b[0] - &a[0])));
        }
    }
    Ok(())
}

fn classify_point_against_faces(
    pt: &ExactPoint3,
    own_normal: &[ExactRational; 3],
    faces: &[InputFace],
) -> Result<CellClass, BrepError> {
    for other in faces {
        let cross = cross3_rat(own_normal, &other.plane.normal);
        if cross[0].is_zero()
            && cross[1].is_zero()
            && cross[2].is_zero()
            && other.plane.eval(pt).is_zero()
        {
            let p2 = other.frame.project(pt);
            if classify_point_in_polygon(&p2, &other.outer_2d, &other.inners_2d)
                == PointInPoly::Inside
            {
                let d = dot3_rat(own_normal, &other.plane.normal);
                return Ok(if d.signum() > 0 {
                    CellClass::CoplanarSame
                } else {
                    CellClass::CoplanarOpposite
                });
            }
        }
    }

    let inside = ray_cast_inside_faces(pt, faces)?;
    Ok(if inside {
        CellClass::Inside
    } else {
        CellClass::Outside
    })
}

fn ray_cast_inside_faces(pt: &ExactPoint3, faces: &[InputFace]) -> Result<bool, BrepError> {
    let mut k = 0_i64;
    loop {
        let dir = match k {
            0 => [
                ExactRational::one(),
                ExactRational::zero(),
                ExactRational::zero(),
            ],
            1 => [
                ExactRational::zero(),
                ExactRational::one(),
                ExactRational::zero(),
            ],
            2 => [
                ExactRational::zero(),
                ExactRational::zero(),
                ExactRational::one(),
            ],
            _ => {
                let m = k - 2;
                [
                    ExactRational::one(),
                    ExactRational::from(m),
                    ExactRational::from(m * m + 1),
                ]
            }
        };

        let mut clean = true;
        let mut hits = 0usize;
        for f in faces {
            let denom = dot3_rat(&f.plane.normal, &dir);
            let eval_pt = f.plane.eval(pt);
            if denom.is_zero() {
                if eval_pt.is_zero() {
                    clean = false;
                    break;
                }
                continue;
            }
            let t = (-eval_pt).checked_div(&denom)?;
            if t.signum() <= 0 {
                continue;
            }
            let u = f.frame.u_axis;
            let v = f.frame.v_axis;
            let h2 = [&pt[u] + &(&t * &dir[u]), &pt[v] + &(&t * &dir[v])];
            match classify_point_in_polygon(&h2, &f.outer_2d, &f.inners_2d) {
                PointInPoly::OnBoundary => {
                    clean = false;
                    break;
                }
                PointInPoly::Inside => {
                    hits += 1;
                }
                PointInPoly::Outside => {}
            }
        }

        if clean {
            return Ok(hits % 2 == 1);
        }
        k += 1;
        if k > 10_000 {
            return Err(BrepError::BooleanError(
                "exact ray-cast parity search exceeded deterministic candidate bound".to_string(),
            ));
        }
    }
}

fn resolve_t_junctions(faces: &mut [SurvivingFace]) -> Result<(), BrepError> {
    let mut all_verts_set: BTreeSet<ExactPoint3> = BTreeSet::new();
    for f in faces.iter() {
        for v in &f.outer {
            all_verts_set.insert(v.clone());
        }
        for inner in &f.inners {
            for v in inner {
                all_verts_set.insert(v.clone());
            }
        }
    }
    let mut all_verts: Vec<ExactPoint3> = all_verts_set.into_iter().collect();
    all_verts.sort_by(|a, b| {
        a[0].cmp(&b[0])
            .then_with(|| a[1].cmp(&b[1]))
            .then_with(|| a[2].cmp(&b[2]))
    });

    for f in faces {
        split_loop_t_junctions(&mut f.outer, &all_verts);
        for inner in &mut f.inners {
            split_loop_t_junctions(inner, &all_verts);
        }
    }
    Ok(())
}

fn split_loop_t_junctions(loop_pts: &mut Vec<ExactPoint3>, all_verts: &[ExactPoint3]) {
    let n = loop_pts.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = &loop_pts[i];
        let b = &loop_pts[(i + 1) % n];
        out.push(a.clone());

        let ab = sub3_rat(b, a);
        let ab_len_sq = dot3_rat(&ab, &ab);
        if ab_len_sq.is_zero() {
            continue;
        }
        let (x0, x1) = minmax_rat(&a[0], &b[0]);
        let (y0, y1) = minmax_rat(&a[1], &b[1]);
        let (z0, z1) = minmax_rat(&a[2], &b[2]);

        let lo = all_verts.partition_point(|v| &v[0] < x0);
        let mut interior: Vec<(ExactRational, &ExactPoint3)> = Vec::new();
        for v in &all_verts[lo..] {
            if &v[0] > x1 {
                break;
            }
            if v == a || v == b {
                continue;
            }
            if &v[1] < y0 || &v[1] > y1 || &v[2] < z0 || &v[2] > z1 {
                continue;
            }
            let av = sub3_rat(v, a);
            let cr = cross3_rat(&av, &ab);
            if cr[0].is_zero() && cr[1].is_zero() && cr[2].is_zero() {
                let proj = dot3_rat(&av, &ab);
                if proj.signum() > 0 && proj < ab_len_sq {
                    interior.push((proj, v));
                }
            }
        }
        if !interior.is_empty() {
            interior.sort_by(|p, q| p.0.cmp(&q.0));
            for (_, v) in interior {
                out.push(v.clone());
            }
        }
    }
    *loop_pts = out;
}

type OutputModelBuild = (
    BrepModel,
    Vec<FaceId>,
    Vec<(EdgeId, ExactPoint3, ExactPoint3)>,
);

fn build_output_model(surviving: &[SurvivingFace]) -> Result<OutputModelBuild, BrepError> {
    let mut model = BrepModel::new();
    let mut vert_map: BTreeMap<ExactPoint3, VertexId> = BTreeMap::new();
    let mut edge_map: BTreeMap<(VertexId, VertexId), EdgeId> = BTreeMap::new();
    let mut edge_records: Vec<(EdgeId, ExactPoint3, ExactPoint3)> = Vec::new();

    let placeholder_shell = model.shells.insert(Shell {
        solid: SolidId::new(0, 0),
        faces: Vec::new(),
    });

    let mut face_ids = Vec::with_capacity(surviving.len());
    let mut edge_to_faces: BTreeMap<EdgeId, Vec<usize>> = BTreeMap::new();

    for (f_idx, sf) in surviving.iter().enumerate() {
        let outer_dir = build_loop_directed_edges(
            &mut model,
            &mut vert_map,
            &mut edge_map,
            &mut edge_records,
            &mut edge_to_faces,
            f_idx,
            &sf.outer,
        )?;
        let mut inner_dirs = Vec::with_capacity(sf.inners.len());
        for inner in &sf.inners {
            inner_dirs.push(build_loop_directed_edges(
                &mut model,
                &mut vert_map,
                &mut edge_map,
                &mut edge_records,
                &mut edge_to_faces,
                f_idx,
                inner,
            )?);
        }

        let origin_vid = get_or_insert_model_vertex(&mut model, &mut vert_map, &sf.outer[0]);
        let origin_pt = model.vertex_point(origin_vid)?;
        let n_f64 = [
            sf.plane.normal[0].to_f64_nearest(),
            sf.plane.normal[1].to_f64_nearest(),
            sf.plane.normal[2].to_f64_nearest(),
        ];
        let surf = Surface::plane(origin_pt, n_f64)?;
        let fid = model.faces.insert(Face {
            shell: placeholder_shell,
            surface: surf,
            exact_plane: Some(sf.plane.clone()),
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let outer_lid = model.add_loop_from_edges(fid, true, &outer_dir)?;
        let mut inner_lids = Vec::with_capacity(inner_dirs.len());
        for in_dir in &inner_dirs {
            inner_lids.push(model.add_loop_from_edges(fid, false, in_dir)?);
        }
        if let Some(f) = model.faces.get_mut(fid) {
            f.outer_loop = outer_lid;
            f.inner_loops = inner_lids;
        }
        face_ids.push(fid);
    }

    // Group faces into connected components -> shells.
    let components = group_face_components(surviving.len(), &edge_to_faces);

    // Remove placeholder shell and allocate real shells/solids.
    model.shells.remove(placeholder_shell);

    let mut positive_solids: Vec<(SolidId, f64)> = Vec::new();
    let mut cavity_shells: Vec<(ShellId, ExactPoint3)> = Vec::new();

    for comp in components {
        let mut vol = 0.0_f64;
        let mut comp_faces = Vec::with_capacity(comp.len());
        for &f_idx in &comp {
            let fid = face_ids[f_idx];
            let (_, n, _, area) = model.face_centroid_and_area(fid)?;
            let p0 = [
                surviving[f_idx].outer[0][0].to_f64_nearest(),
                surviving[f_idx].outer[0][1].to_f64_nearest(),
                surviving[f_idx].outer[0][2].to_f64_nearest(),
            ];
            vol += (1.0 / 3.0) * dot3(p0, n) * area;
            comp_faces.push(fid);
        }

        let (solid_opt, sh_id) = insert_shell_component(&mut model, comp_faces, vol > 0.0);
        if let Some(solid_id) = solid_opt {
            positive_solids.push((solid_id, vol));
        } else {
            let sample = surviving[comp[0]].outer[0].clone();
            cavity_shells.push((sh_id, sample));
        }
    }

    if !cavity_shells.is_empty() {
        let mut positive_faces: Vec<(SolidId, f64, Vec<InputFace>)> =
            Vec::with_capacity(positive_solids.len());
        for (solid_id, vol) in positive_solids {
            let (shell_input_faces, _) = extract_solid_data(&model, solid_id, 0)?;
            positive_faces.push((solid_id, vol, shell_input_faces));
        }

        for (cav_sh, sample) in cavity_shells {
            let mut best: Option<(usize, f64)> = None;
            for (idx, (_, vol, faces)) in positive_faces.iter().enumerate() {
                if ray_cast_inside_faces(&sample, faces)? && best.is_none_or(|(_, bv)| *vol < bv) {
                    best = Some((idx, *vol));
                }
            }
            let Some((parent_idx, _)) = best else {
                return Err(BrepError::BooleanError(
                    "negative-volume cavity shell is not enclosed by any positive shell"
                        .to_string(),
                ));
            };
            let parent_solid = positive_faces[parent_idx].0;
            if let Some(sh) = model.shells.get_mut(cav_sh) {
                sh.solid = parent_solid;
            }
            if let Some(s) = model.solids.get_mut(parent_solid) {
                s.inner_shells.push(cav_sh);
            }
        }
    }

    Ok((model, face_ids, edge_records))
}

fn group_face_components(
    num_faces: usize,
    edge_to_faces: &BTreeMap<EdgeId, Vec<usize>>,
) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_faces];
    for f_list in edge_to_faces.values() {
        for &fa in f_list {
            for &fb in f_list {
                if fa != fb {
                    adj[fa].push(fb);
                }
            }
        }
    }

    let mut visited = vec![false; num_faces];
    let mut components: Vec<Vec<usize>> = Vec::new();
    for start in 0..num_faces {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for &nb in &adj[cur] {
                if !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        components.push(comp);
    }
    components
}

fn insert_shell_component(
    model: &mut BrepModel,
    comp_faces: Vec<FaceId>,
    is_positive: bool,
) -> (Option<SolidId>, ShellId) {
    let solid_opt = is_positive.then(|| {
        model.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        })
    });
    let sh_id = model.shells.insert(Shell {
        solid: solid_opt.unwrap_or_else(|| SolidId::new(0, 0)),
        faces: Vec::new(),
    });
    if let Some(solid_id) = solid_opt
        && let Some(s) = model.solids.get_mut(solid_id)
    {
        s.outer_shell = sh_id;
    }
    for &fid in &comp_faces {
        if let Some(f) = model.faces.get_mut(fid) {
            f.shell = sh_id;
        }
    }
    if let Some(sh) = model.shells.get_mut(sh_id) {
        sh.faces = comp_faces;
    }
    (solid_opt, sh_id)
}

fn get_or_insert_model_vertex(
    model: &mut BrepModel,
    vert_map: &mut BTreeMap<ExactPoint3, VertexId>,
    pt: &ExactPoint3,
) -> VertexId {
    if let Some(&id) = vert_map.get(pt) {
        id
    } else {
        let id = model.add_vertex_exact(pt.clone());
        vert_map.insert(pt.clone(), id);
        id
    }
}

fn build_loop_directed_edges(
    model: &mut BrepModel,
    vert_map: &mut BTreeMap<ExactPoint3, VertexId>,
    edge_map: &mut BTreeMap<(VertexId, VertexId), EdgeId>,
    edge_records: &mut Vec<(EdgeId, ExactPoint3, ExactPoint3)>,
    edge_to_faces: &mut BTreeMap<EdgeId, Vec<usize>>,
    f_idx: usize,
    pts: &[ExactPoint3],
) -> Result<Vec<(EdgeId, bool)>, BrepError> {
    let n = pts.len();
    let mut res = Vec::with_capacity(n);
    for i in 0..n {
        let pa = &pts[i];
        let pb = &pts[(i + 1) % n];
        let va = get_or_insert_model_vertex(model, vert_map, pa);
        let vb = get_or_insert_model_vertex(model, vert_map, pb);
        let (key, sense, p_start, p_end) = if va < vb {
            ((va, vb), true, pa, pb)
        } else {
            ((vb, va), false, pb, pa)
        };
        let eid = if let Some(&existing) = edge_map.get(&key) {
            existing
        } else {
            let ps_f64 = model.vertex_point(key.0)?;
            let pe_f64 = model.vertex_point(key.1)?;
            let diff_f64 = sub3(pe_f64, ps_f64);
            let len_f64 = norm3(diff_f64);
            let (dir, edge_len) = if len_f64 > 1e-15 {
                (diff_f64, len_f64)
            } else {
                if key.0 == key.1 {
                    return Err(BrepError::DegenerateTopology(
                        "zero-length edge with identical vertices".to_string(),
                    ));
                }
                let diff_rat = sub3_rat(p_end, p_start);
                let max_abs = diff_rat[0]
                    .abs()
                    .max(diff_rat[1].abs())
                    .max(diff_rat[2].abs());
                if max_abs.is_zero() {
                    return Err(BrepError::DegenerateTopology(
                        "zero-length exact edge".to_string(),
                    ));
                }
                let dir_f64 = [
                    diff_rat[0].checked_div(&max_abs)?.to_f64_nearest(),
                    diff_rat[1].checked_div(&max_abs)?.to_f64_nearest(),
                    diff_rat[2].checked_div(&max_abs)?.to_f64_nearest(),
                ];
                let exact_len = (max_abs.to_f64_nearest() * norm3(dir_f64)).max(f64::MIN_POSITIVE);
                (dir_f64, exact_len)
            };
            let eid = model.edges.insert(Edge {
                start: key.0,
                end: key.1,
                curve: Curve::line(ps_f64, dir)?,
                t_range: (0.0, edge_len),
                radial_head: None,
            });
            edge_map.insert(key, eid);
            edge_records.push((eid, p_start.clone(), p_end.clone()));
            eid
        };
        edge_to_faces.entry(eid).or_default().push(f_idx);
        res.push((eid, sense));
    }
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn populate_history(
    faces_a: &[InputFace],
    faces_b: &[InputFace],
    edges_a: &[InputEdge],
    edges_b: &[InputEdge],
    surviving: &[SurvivingFace],
    face_map: &[FaceId],
    out_edges: &[(EdgeId, ExactPoint3, ExactPoint3)],
    op: BooleanOp,
    history: &mut EvolutionHistory,
) -> Result<(), BrepError> {
    let mut face_results: BTreeMap<(u32, FaceId), (EvolutionKind, Vec<FaceId>)> = BTreeMap::new();
    for (idx, sf) in surviving.iter().enumerate() {
        let out_fid = face_map[idx];
        let entry = face_results
            .entry((sf.source, sf.src_face_id))
            .or_insert_with(|| (sf.evo_kind, Vec::new()));
        entry.1.push(out_fid);
    }

    for f in faces_a.iter().chain(faces_b.iter()) {
        let tag = TopoTag::from_face(f.source, f.face_id);
        match face_results.remove(&(f.source, f.face_id)) {
            Some((kind, results)) => history.push_face(FaceEvolution {
                source: tag,
                kind,
                results,
                signature: Some(f.signature.clone()),
            }),
            None => history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Deleted,
                results: Vec::new(),
                signature: Some(f.signature.clone()),
            }),
        }
    }

    let mut matched_out_edges: BTreeSet<EdgeId> = BTreeSet::new();
    for (edges, src_kind) in [
        (edges_a, EvolutionKind::Modified),
        (
            edges_b,
            if op == BooleanOp::Difference {
                EvolutionKind::Generated
            } else {
                EvolutionKind::Modified
            },
        ),
    ] {
        for ie in edges {
            let (x0, x1) = minmax_rat(&ie.start[0], &ie.end[0]);
            let (y0, y1) = minmax_rat(&ie.start[1], &ie.end[1]);
            let (z0, z1) = minmax_rat(&ie.start[2], &ie.end[2]);
            let ab = sub3_rat(&ie.end, &ie.start);
            let mut results = Vec::new();
            for (eid, oa, ob) in out_edges {
                if point_in_bbox_3d_rat(oa, x0, x1, y0, y1, z0, z1)
                    && point_in_bbox_3d_rat(ob, x0, x1, y0, y1, z0, z1)
                    && point_collinear_3d_rat(oa, &ie.start, &ab)
                    && point_collinear_3d_rat(ob, &ie.start, &ab)
                {
                    results.push(*eid);
                    matched_out_edges.insert(*eid);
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
                    kind: src_kind,
                    results,
                    signature: None,
                });
            }
        }
    }

    // Track newly generated intersection edges not derived from any existing edge.
    let mut generated_by_face: BTreeMap<TopoTag, Vec<EdgeId>> = BTreeMap::new();
    for (eid, oa, ob) in out_edges {
        if matched_out_edges.contains(eid) {
            continue;
        }
        let owner_tag = find_generating_face_tag(surviving, oa, ob);
        generated_by_face.entry(owner_tag).or_default().push(*eid);
    }
    for (tag, results) in generated_by_face {
        history.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results,
            signature: None,
        });
    }

    Ok(())
}

fn find_generating_face_tag(
    surviving: &[SurvivingFace],
    oa: &ExactPoint3,
    ob: &ExactPoint3,
) -> TopoTag {
    for sf in surviving {
        if sf.plane.eval(oa).is_zero() && sf.plane.eval(ob).is_zero() {
            return TopoTag::from_face(sf.source, sf.src_face_id);
        }
    }
    TopoTag::new(0, 0, 0)
}

fn record_all_deleted(faces: &[InputFace], edges: &[InputEdge], history: &mut EvolutionHistory) {
    for f in faces {
        history.push_face(FaceEvolution {
            source: TopoTag::from_face(f.source, f.face_id),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: Some(f.signature.clone()),
        });
    }
    for e in edges {
        history.push_edge(EdgeEvolution {
            source: e.tag,
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
    }
}

fn get_or_insert_vert(
    pt: &ExactPoint2,
    map: &mut BTreeMap<ExactPoint2, usize>,
    verts: &mut Vec<ExactPoint2>,
) -> usize {
    if let Some(&idx) = map.get(pt) {
        idx
    } else {
        let idx = verts.len();
        verts.push(pt.clone());
        map.insert(pt.clone(), idx);
        idx
    }
}

fn cmp_ccw_dir(a: &ExactPoint2, b: &ExactPoint2) -> Ordering {
    let half = |d: &ExactPoint2| -> u8 {
        let ys = d[1].signum();
        let xs = d[0].signum();
        if ys > 0 || (ys == 0 && xs > 0) { 0 } else { 1 }
    };
    half(a).cmp(&half(b)).then_with(|| {
        let cross = &(&a[0] * &b[1]) - &(&a[1] * &b[0]);
        0_i8.cmp(&cross.signum())
    })
}

fn point_on_segment_2d_rat(p: &ExactPoint2, a: &ExactPoint2, b: &ExactPoint2) -> bool {
    orient2d_rat(a, b, p) == 0 && in_bbox_2d_rat(p, a, b)
}

#[inline]
fn point_in_bbox_3d_rat(
    p: &ExactPoint3,
    x0: &ExactRational,
    x1: &ExactRational,
    y0: &ExactRational,
    y1: &ExactRational,
    z0: &ExactRational,
    z1: &ExactRational,
) -> bool {
    &p[0] >= x0 && &p[0] <= x1 && &p[1] >= y0 && &p[1] <= y1 && &p[2] >= z0 && &p[2] <= z1
}

fn point_collinear_3d_rat(p: &ExactPoint3, a: &ExactPoint3, ab: &ExactPoint3) -> bool {
    let ap = sub3_rat(p, a);
    let cr = cross3_rat(&ap, ab);
    cr[0].is_zero() && cr[1].is_zero() && cr[2].is_zero()
}

fn param_on_segment_2d(
    p: &ExactPoint2,
    a: &ExactPoint2,
    b: &ExactPoint2,
) -> Result<ExactRational, BrepError> {
    if a[0] != b[0] {
        Ok((&p[0] - &a[0]).checked_div(&(&b[0] - &a[0]))?)
    } else {
        Ok((&p[1] - &a[1]).checked_div(&(&b[1] - &a[1]))?)
    }
}

fn classify_point_in_polygon(
    pt: &ExactPoint2,
    outer: &[ExactPoint2],
    inners: &[Vec<ExactPoint2>],
) -> PointInPoly {
    if loop_contains_boundary_point(pt, outer) {
        return PointInPoly::OnBoundary;
    }
    for inner in inners {
        if loop_contains_boundary_point(pt, inner) {
            return PointInPoly::OnBoundary;
        }
    }

    let mut winding = loop_winding(pt, outer);
    for inner in inners {
        winding += loop_winding(pt, inner);
    }
    if winding != 0 {
        PointInPoly::Inside
    } else {
        PointInPoly::Outside
    }
}

fn loop_contains_boundary_point(pt: &ExactPoint2, pts: &[ExactPoint2]) -> bool {
    let n = pts.len();
    for i in 0..n {
        if point_on_segment_2d_rat(pt, &pts[i], &pts[(i + 1) % n]) {
            return true;
        }
    }
    false
}

fn loop_winding(pt: &ExactPoint2, pts: &[ExactPoint2]) -> isize {
    let mut wn = 0_isize;
    let n = pts.len();
    for i in 0..n {
        let a = &pts[i];
        let b = &pts[(i + 1) % n];
        if a[1] <= pt[1] {
            if b[1] > pt[1] && orient2d_rat(a, b, pt) > 0 {
                wn += 1;
            }
        } else if b[1] <= pt[1] && orient2d_rat(a, b, pt) < 0 {
            wn -= 1;
        }
    }
    wn
}

fn midpoint2(a: &ExactPoint2, b: &ExactPoint2) -> Result<ExactPoint2, BrepError> {
    let half = ExactRational::new(ExactInt::one(), ExactInt::from_i64(2))?;
    Ok([&(&a[0] + &b[0]) * &half, &(&a[1] + &b[1]) * &half])
}

fn dot3_rat(a: &ExactPoint3, b: &ExactPoint3) -> ExactRational {
    &(&a[0] * &b[0]) + &(&(&a[1] * &b[1]) + &(&a[2] * &b[2]))
}

#[inline]
fn minmax_rat<'a>(
    a: &'a ExactRational,
    b: &'a ExactRational,
) -> (&'a ExactRational, &'a ExactRational) {
    if a <= b { (a, b) } else { (b, a) }
}

fn bbox3(pts: &[ExactPoint3]) -> Result<(ExactPoint3, ExactPoint3), BrepError> {
    let Some(first) = pts.first() else {
        return Err(BrepError::DegenerateTopology(
            "empty loop for bounding box".to_string(),
        ));
    };
    let mut bmin = first.clone();
    let mut bmax = first.clone();
    for p in pts.iter().skip(1) {
        for k in 0..3 {
            if p[k] < bmin[k] {
                bmin[k] = p[k].clone();
            }
            if p[k] > bmax[k] {
                bmax[k] = p[k].clone();
            }
        }
    }
    Ok((bmin, bmax))
}

fn bboxes_overlap(
    amin: &ExactPoint3,
    amax: &ExactPoint3,
    bmin: &ExactPoint3,
    bmax: &ExactPoint3,
) -> bool {
    for k in 0..3 {
        if amax[k] < bmin[k] || bmax[k] < amin[k] {
            return false;
        }
    }
    true
}

// ===========================================================================
// Curved B-Rep Boolean Pipeline (SSI + 2D UV Trimming + Ray Classification)
// ===========================================================================

#[derive(Debug, Clone, Copy)]
struct TriPatch {
    p: [[f64; 3]; 3],
    uv: [[f64; 2]; 3],
}

#[derive(Debug, Clone)]
struct CurvedInputFace {
    source: u32,
    face_id: FaceId,
    surface: Surface,
    sense: bool,
    uv_loops: Vec<Vec<[f64; 2]>>,
    uv_dom: ParameterDomain2d,
    ssi_dom: ParameterDomain2d,
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    tris: Vec<TriPatch>,
    tri_bvh: TriangleBvh,
    signature: FaceSignature,
}

#[derive(Debug, Clone)]
pub(crate) struct CurvedInputEdge {
    pub(crate) tag: TopoTag,
    pub(crate) curve: Curve,
    pub(crate) t_range: (f64, f64),
}

#[derive(Debug, Clone)]
pub(crate) struct SurvivingCurvedFace {
    pub(crate) evo_tag: TopoTag,
    pub(crate) evo_kind: EvolutionKind,
    pub(crate) surface: Surface,
    pub(crate) sense: bool,
    pub(crate) outer: Vec<TrimmedEdgeSegment>,
    pub(crate) inners: Vec<Vec<TrimmedEdgeSegment>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RayStatus {
    Clear(usize),
    Graze,
}

fn boolean_solids_curved(
    model_a: &BrepModel,
    solid_a: SolidId,
    model_b: &BrepModel,
    solid_b: SolidId,
    op: BooleanOp,
) -> Result<(BrepModel, EvolutionHistory), BrepError> {
    let (faces_a, edges_a) = extract_curved_solid_data(model_a, solid_a, 0)?;
    let (faces_b, edges_b) = extract_curved_solid_data(model_b, solid_b, 1)?;

    let mut trims_a: Vec<Vec<TrimCurveInput>> = vec![Vec::new(); faces_a.len()];
    let mut trims_b: Vec<Vec<TrimCurveInput>> = vec![Vec::new(); faces_b.len()];

    let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
    for (ia, fa) in faces_a.iter().enumerate() {
        for (ib, fb) in faces_b.iter().enumerate() {
            if aabb_overlap3(fa.bbox_min, fa.bbox_max, fb.bbox_min, fb.bbox_max, 1e-4) {
                candidate_pairs.push((ia, ib));
            }
        }
    }

    let pair_branches: BTreeMap<(usize, usize), Vec<SsiBranch>> = {
        let eval_pair =
            |&(ia, ib): &(usize, usize)| -> Result<((usize, usize), Vec<SsiBranch>), BrepError> {
                let fa = &faces_a[ia];
                let fb = &faces_b[ib];
                let branches = intersect_surfaces_bounded(
                    &fa.surface,
                    Some(fa.ssi_dom),
                    &fb.surface,
                    Some(fb.ssi_dom),
                    1e-9,
                )?;
                Ok(((ia, ib), branches))
            };
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            candidate_pairs
                .par_iter()
                .map(eval_pair)
                .collect::<Result<BTreeMap<_, _>, BrepError>>()?
        }
        #[cfg(not(feature = "rayon"))]
        {
            candidate_pairs
                .iter()
                .map(eval_pair)
                .collect::<Result<BTreeMap<_, _>, BrepError>>()?
        }
    };

    for ((ia, ib), branches) in pair_branches {
        let fa = &faces_a[ia];
        let fb = &faces_b[ib];
        for branch in branches {
            match branch {
                SsiBranch::Point(_) => {}
                SsiBranch::Coincident => {
                    collect_face_boundary_trims(model_b, fb.face_id, &mut trims_a[ia])?;
                    collect_face_boundary_trims(model_a, fa.face_id, &mut trims_b[ib])?;
                }
                SsiBranch::Curve3d {
                    curve,
                    t_range,
                    pcurve1,
                    pcurve2,
                } => {
                    let clipped_range = match t_range {
                        Some(tr) if tr.0 < tr.1 && tr.0.is_finite() && tr.1.is_finite() => tr,
                        _ => {
                            let Some(tr) = clip_curve_to_aabbs(
                                &curve,
                                (fa.bbox_min, fa.bbox_max),
                                (fb.bbox_min, fb.bbox_max),
                            ) else {
                                continue;
                            };
                            tr
                        }
                    };
                    trims_a[ia].push(TrimCurveInput {
                        curve3d: curve.clone(),
                        t_range: clipped_range,
                        pcurve_hint: pcurve1,
                    });
                    trims_b[ib].push(TrimCurveInput {
                        curve3d: curve,
                        t_range: clipped_range,
                        pcurve_hint: pcurve2,
                    });
                }
            }
        }
    }

    let mut surviving = Vec::new();
    process_curved_operand(model_a, &faces_a, &trims_a, &faces_b, 0, op, &mut surviving)?;
    process_curved_operand(model_b, &faces_b, &trims_b, &faces_a, 1, op, &mut surviving)?;

    let mut history = EvolutionHistory::new();
    if surviving.is_empty() {
        record_all_deleted_curved(&faces_a, &edges_a, &mut history);
        record_all_deleted_curved(&faces_b, &edges_b, &mut history);
        return Ok((BrepModel::new(), history));
    }

    let (out_model, face_map, out_edges) = stitch_curved_faces(&surviving)?;
    populate_curved_history(
        &faces_a,
        &faces_b,
        &edges_a,
        &edges_b,
        &surviving,
        &face_map,
        &out_edges,
        op,
        &mut history,
    )?;

    for (sid, _) in out_model.solids.iter() {
        let _ = out_model.check_manifold_and_euler(sid)?;
    }

    Ok((out_model, history))
}

fn extract_curved_solid_data(
    model: &BrepModel,
    solid_id: SolidId,
    source: u32,
) -> Result<(Vec<CurvedInputFace>, Vec<CurvedInputEdge>), BrepError> {
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;
    let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
    shell_ids.push(solid.outer_shell);
    shell_ids.extend_from_slice(&solid.inner_shells);

    let mut faces = Vec::new();
    let mut seen_edges = BTreeSet::new();
    let mut edges = Vec::new();

    for sid in shell_ids {
        let sh = model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
        for &fid in &sh.faces {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            let (uv_loops, uv_dom, _) = face_uv_loops_unwrapped(model, fid)?;
            let (bbox_min, bbox_max) = compute_face_3d_bbox(model, face, &uv_loops, uv_dom)?;
            let ssi_dom = compute_ssi_domain(&face.surface, uv_dom, (bbox_min, bbox_max));
            let tris = build_ray_triangles(&face.surface, uv_dom)?;
            let tri_verts: Vec<[[f64; 3]; 3]> = tris.iter().map(|t| t.p).collect();
            let tri_bvh = TriangleBvh::build(&tri_verts);
            let (kind, normal, centroid, area) = model.face_centroid_and_area(fid)?;

            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                for ce_id in model.loop_coedges(lid)? {
                    let ce = model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    if seen_edges.insert(ce.edge) {
                        let e = model.edges.get(ce.edge).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                        })?;
                        edges.push(CurvedInputEdge {
                            tag: TopoTag::from_edge(source, ce.edge),
                            curve: e.curve.clone(),
                            t_range: e.t_range,
                        });
                    }
                }
            }

            faces.push(CurvedInputFace {
                source,
                face_id: fid,
                surface: face.surface.clone(),
                sense: face.sense,
                uv_loops,
                uv_dom,
                ssi_dom,
                bbox_min,
                bbox_max,
                tris,
                tri_bvh,
                signature: FaceSignature {
                    kind,
                    normal,
                    centroid,
                    area,
                },
            });
        }
    }

    Ok((faces, edges))
}

fn compute_face_3d_bbox(
    model: &BrepModel,
    face: &Face,
    uv_loops: &[Vec<[f64; 2]>],
    uv_dom: ParameterDomain2d,
) -> Result<([f64; 3], [f64; 3]), BrepError> {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut expand = |p: [f64; 3]| {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    };

    for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
        for ce_id in model.loop_coedges(lid)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            let n = if matches!(e.curve, Curve::Line { .. }) {
                2usize
            } else {
                24usize
            };
            for k in 0..=n {
                let t = e.t_range.0 + (e.t_range.1 - e.t_range.0) * ((k as f64) / (n as f64));
                expand(e.curve.try_eval(t)?);
            }
        }
    }

    if face.surface.kind() != SurfaceKind::Plane {
        let ((u0, u1), (v0, v1)) = uv_dom;
        for iu in 0..=10 {
            let u = u0 + (u1 - u0) * ((iu as f64) / 10.0);
            for iv in 0..=10 {
                let v = v0 + (v1 - v0) * ((iv as f64) / 10.0);
                if classify_uv_point_in_face(&face.surface, [u, v], uv_loops, uv_dom, 1e-6)
                    != PointInUv::Outside
                {
                    expand(face.surface.try_eval(u, v)?);
                }
            }
        }
    }

    Ok((bmin, bmax))
}

fn compute_ssi_domain(
    surf: &Surface,
    uv_dom: ParameterDomain2d,
    bbox: ([f64; 3], [f64; 3]),
) -> ParameterDomain2d {
    let diag = norm3(sub3(bbox.1, bbox.0)).max(1.0);
    let pad = 0.05 * diag;
    let ((u0, u1), (v0, v1)) = uv_dom;
    match surf {
        Surface::Plane { .. } => ((u0 - pad, u1 + pad), (v0 - pad, v1 + pad)),
        Surface::Cylinder { .. } => {
            let u_dom = if (u1 - u0 - TAU).abs() <= 1e-4 {
                (u0, u0 + TAU)
            } else {
                (u0 - 0.05, u1 + 0.05)
            };
            (u_dom, (v0 - pad, v1 + pad))
        }
        Surface::Cone { .. } => {
            let u_dom = if (u1 - u0 - TAU).abs() <= 1e-4 {
                (u0, u0 + TAU)
            } else {
                (u0 - 0.05, u1 + 0.05)
            };
            let va = if v0 >= 0.0 {
                (v0 - pad).max(1e-7)
            } else {
                v0 - pad
            };
            (u_dom, (va, v1 + pad))
        }
        Surface::Sphere { .. } => {
            let u_dom = if (u1 - u0 - TAU).abs() <= 1e-4 {
                (u0, u0 + TAU)
            } else {
                (u0 - 0.05, u1 + 0.05)
            };
            let va = (v0 - 0.05).max(-FRAC_PI_2 + 1e-7);
            let vb = (v1 + 0.05).min(FRAC_PI_2 - 1e-7);
            (u_dom, (va, vb.max(va + 1e-5)))
        }
        Surface::Torus { .. } => {
            let u_dom = if (u1 - u0 - TAU).abs() <= 1e-4 {
                (u0, u0 + TAU)
            } else {
                (u0 - 0.05, u1 + 0.05)
            };
            let v_dom = if (v1 - v0 - TAU).abs() <= 1e-4 {
                (v0, v0 + TAU)
            } else {
                (v0 - 0.05, v1 + 0.05)
            };
            (u_dom, v_dom)
        }
        Surface::Nurbs(ns) => {
            let (du0, du1) = ns.domain_u();
            let (dv0, dv1) = ns.domain_v();
            ((u0.max(du0), u1.min(du1)), (v0.max(dv0), v1.min(dv1)))
        }
    }
}

fn build_ray_triangles(
    surf: &Surface,
    uv_dom: ParameterDomain2d,
) -> Result<Vec<TriPatch>, BrepError> {
    let ((u0, u1), (v0, v1)) = uv_dom;
    let (us, vs) = match surf {
        Surface::Torus { .. } => {
            let nu = 24usize;
            let nv = 24usize;
            let us: Vec<f64> = (0..=nu)
                .map(|i| u0 + (u1 - u0) * ((i as f64) / (nu as f64)))
                .collect();
            let vs: Vec<f64> = (0..=nv)
                .map(|j| v0 + (v1 - v0) * ((j as f64) / (nv as f64)))
                .collect();
            (us, vs)
        }
        Surface::Nurbs(ns) => (
            nurbs_ray_axis_samples(ns.knots_u(), u0, u1, ns.degree_u(), 96),
            nurbs_ray_axis_samples(ns.knots_v(), v0, v1, ns.degree_v(), 96),
        ),
        _ => return Ok(Vec::new()),
    };
    let nu = us.len().saturating_sub(1);
    let nv = vs.len().saturating_sub(1);
    let mut pts = Vec::with_capacity((nu + 1) * (nv + 1));
    let mut uvs = Vec::with_capacity((nu + 1) * (nv + 1));
    for &u in &us {
        for &v in &vs {
            pts.push(surf.try_eval(u, v)?);
            uvs.push([u, v]);
        }
    }
    let stride = nv + 1;
    let mut tris = Vec::with_capacity(nu * nv * 2);
    for i in 0..nu {
        for j in 0..nv {
            let i00 = i * stride + j;
            let i10 = (i + 1) * stride + j;
            let i01 = i * stride + (j + 1);
            let i11 = (i + 1) * stride + (j + 1);
            for tri in [[i00, i10, i11], [i00, i11, i01]] {
                let p = [pts[tri[0]], pts[tri[1]], pts[tri[2]]];
                let uv = [uvs[tri[0]], uvs[tri[1]], uvs[tri[2]]];
                tris.push(TriPatch { p, uv });
            }
        }
    }
    Ok(tris)
}

fn nurbs_ray_axis_samples(
    knots: &[f64],
    d_min: f64,
    d_max: f64,
    degree: usize,
    max_total: usize,
) -> Vec<f64> {
    let mut breaks = vec![d_min];
    for &k in knots {
        if k > *breaks.last().unwrap_or(&d_min) + 1e-12 && k < d_max - 1e-12 {
            breaks.push(k);
        }
    }
    breaks.push(d_max);
    let n_spans = breaks.len().saturating_sub(1).max(1);
    let sub_per_span = (degree + 1).max(3).min((max_total / n_spans).max(2));
    let mut params = Vec::with_capacity(n_spans * sub_per_span + 1);
    for (idx, w) in breaks.windows(2).enumerate() {
        let a = w[0];
        let b = w[1];
        let start = usize::from(idx > 0);
        for s in start..=sub_per_span {
            params.push(a + (b - a) * ((s as f64) / (sub_per_span as f64)));
        }
    }
    params
}

fn collect_face_boundary_trims(
    model: &BrepModel,
    face_id: FaceId,
    out: &mut Vec<TrimCurveInput>,
) -> Result<(), BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
        for ce_id in model.loop_coedges(lid)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            out.push(TrimCurveInput {
                curve3d: e.curve.clone(),
                t_range: e.t_range,
                pcurve_hint: None,
            });
        }
    }
    Ok(())
}

fn clip_curve_to_aabbs(
    curve: &Curve,
    ba: ([f64; 3], [f64; 3]),
    bb: ([f64; 3], [f64; 3]),
) -> Option<(f64, f64)> {
    let (origin, dir) = match curve {
        Curve::Line { origin, dir } => (origin, dir),
        Curve::Circle { .. } | Curve::Ellipse { .. } => return Some((0.0, TAU)),
        Curve::Nurbs(nc) => return Some(nc.domain()),
    };
    let mut cmin = [
        ba.0[0].max(bb.0[0]),
        ba.0[1].max(bb.0[1]),
        ba.0[2].max(bb.0[2]),
    ];
    let mut cmax = [
        ba.1[0].min(bb.1[0]),
        ba.1[1].min(bb.1[1]),
        ba.1[2].min(bb.1[2]),
    ];
    let diag = norm3(sub3(cmax, cmin)).max(1.0);
    let pad = 0.05 * diag + 0.05;
    for k in 0..3 {
        cmin[k] -= pad;
        cmax[k] += pad;
    }

    let mut t_lo = f64::NEG_INFINITY;
    let mut t_hi = f64::INFINITY;
    for k in 0..3 {
        if dir[k].abs() <= 1e-14 {
            if origin[k] < cmin[k] || origin[k] > cmax[k] {
                return None;
            }
        } else {
            let t0 = (cmin[k] - origin[k]) / dir[k];
            let t1 = (cmax[k] - origin[k]) / dir[k];
            t_lo = t_lo.max(t0.min(t1));
            t_hi = t_hi.min(t0.max(t1));
        }
    }
    if t_lo.is_finite() && t_hi.is_finite() && t_hi > t_lo + 1e-9 {
        Some((t_lo, t_hi))
    } else {
        None
    }
}

fn process_curved_operand(
    model: &BrepModel,
    own_faces: &[CurvedInputFace],
    trims: &[Vec<TrimCurveInput>],
    other_faces: &[CurvedInputFace],
    source: u32,
    op: BooleanOp,
    surviving: &mut Vec<SurvivingCurvedFace>,
) -> Result<(), BrepError> {
    for (face, face_trims) in own_faces.iter().zip(trims.iter()) {
        let regions = split_face_in_uv(model, face.face_id, face_trims)?;
        let evo_kind = if source == 1 && op == BooleanOp::Difference {
            EvolutionKind::Generated
        } else {
            EvolutionKind::Modified
        };

        for mut reg in regions {
            let class = classify_curved_region(face, reg.interior_uv, other_faces)?;
            let keep_flip = match (source, op, class) {
                (0, BooleanOp::Union, CellClass::Outside | CellClass::CoplanarSame)
                | (0, BooleanOp::Intersection, CellClass::Inside | CellClass::CoplanarSame)
                | (0, BooleanOp::Difference, CellClass::Outside | CellClass::CoplanarOpposite)
                | (1, BooleanOp::Union, CellClass::Outside)
                | (1, BooleanOp::Intersection, CellClass::Inside) => Some(false),
                (1, BooleanOp::Difference, CellClass::Inside) => Some(true),
                _ => None,
            };
            let Some(flip) = keep_flip else {
                continue;
            };

            let want_ccw = reg.orig_uv_is_ccw ^ flip;
            if !want_ccw {
                reverse_trimmed_loop(&mut reg.outer);
                for inner in &mut reg.inners {
                    reverse_trimmed_loop(inner);
                }
            }

            surviving.push(SurvivingCurvedFace {
                evo_tag: TopoTag::from_face(face.source, face.face_id),
                evo_kind,
                surface: face.surface.clone(),
                sense: face.sense ^ flip,
                outer: reg.outer,
                inners: reg.inners,
            });
        }
    }
    Ok(())
}

fn classify_curved_region(
    face: &CurvedInputFace,
    interior_uv: [f64; 2],
    other_faces: &[CurvedInputFace],
) -> Result<CellClass, BrepError> {
    let p3 = face.surface.try_eval(interior_uv[0], interior_uv[1])?;
    let n_out = if face.sense {
        face.surface.try_normal(interior_uv[0], interior_uv[1])?
    } else {
        scale3(
            face.surface.try_normal(interior_uv[0], interior_uv[1])?,
            -1.0,
        )
    };

    for other in other_faces {
        if !point_in_aabb3(p3, other.bbox_min, other.bbox_max, 1e-5) {
            continue;
        }
        let Ok((ou, ov)) = other.surface.uv_project(p3) else {
            continue;
        };
        let Ok(q3) = other.surface.try_eval(ou, ov) else {
            continue;
        };
        if norm3(sub3(p3, q3)) > 1e-6 {
            continue;
        }
        let Ok(n_other_raw) = other.surface.try_normal(ou, ov) else {
            continue;
        };
        let n_other = if other.sense {
            n_other_raw
        } else {
            scale3(n_other_raw, -1.0)
        };
        let n_dot = dot3(n_out, n_other);
        if n_dot.abs() < 1.0 - 1e-4 {
            continue;
        }
        if classify_uv_point_in_face(
            &other.surface,
            [ou, ov],
            &other.uv_loops,
            other.uv_dom,
            1e-6,
        ) != PointInUv::Inside
        {
            continue;
        }
        // Check nearby interior surface probes to distinguish coincident surfaces from isolated tangency.
        let ((u0, u1), (v0, v1)) = face.uv_dom;
        let du_step = (1e-3 * (u1 - u0)).clamp(1e-6, 1e-2);
        let dv_step = (1e-3 * (v1 - v0)).clamp(1e-6, 1e-2);
        let du = if interior_uv[0] + du_step <= u1 - 1e-9 {
            du_step
        } else {
            -du_step
        };
        let dv = if interior_uv[1] + dv_step <= v1 - 1e-9 {
            dv_step
        } else {
            -dv_step
        };
        let mut valid_probes = 0usize;
        let mut coincident_probes = true;
        for (pu_off, pv_off) in [(du, 0.0), (0.0, dv), (du * 0.5, dv * 0.5)] {
            let u_p = (interior_uv[0] + pu_off).clamp(u0, u1);
            let v_p = (interior_uv[1] + pv_off).clamp(v0, v1);
            if (u_p - interior_uv[0]).abs() <= 1e-12 && (v_p - interior_uv[1]).abs() <= 1e-12 {
                continue;
            }
            let Ok(p_probe) = face.surface.try_eval(u_p, v_p) else {
                coincident_probes = false;
                break;
            };
            let Ok((ou_p, ov_p)) = other.surface.uv_project(p_probe) else {
                coincident_probes = false;
                break;
            };
            let Ok(q_probe) = other.surface.try_eval(ou_p, ov_p) else {
                coincident_probes = false;
                break;
            };
            if norm3(sub3(p_probe, q_probe)) > 1e-5 {
                coincident_probes = false;
                break;
            }
            if let (Ok(nf_raw), Ok(no_raw)) = (
                face.surface.try_normal(u_p, v_p),
                other.surface.try_normal(ou_p, ov_p),
            ) {
                let nf = if face.sense {
                    nf_raw
                } else {
                    scale3(nf_raw, -1.0)
                };
                let no = if other.sense {
                    no_raw
                } else {
                    scale3(no_raw, -1.0)
                };
                if dot3(nf, no) * n_dot <= 0.0 || dot3(nf, no).abs() < 1.0 - 1e-3 {
                    coincident_probes = false;
                    break;
                }
            }
            valid_probes += 1;
        }
        if coincident_probes && valid_probes >= 2 {
            return Ok(if n_dot > 0.0 {
                CellClass::CoplanarSame
            } else {
                CellClass::CoplanarOpposite
            });
        }
    }

    let inside = ray_cast_inside_curved_faces(p3, other_faces)?;
    Ok(if inside {
        CellClass::Inside
    } else {
        CellClass::Outside
    })
}

fn ray_cast_inside_curved_faces(
    origin: [f64; 3],
    faces: &[CurvedInputFace],
) -> Result<bool, BrepError> {
    const MAX_RAYS: usize = 192;
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653_3;

    for k in 0..MAX_RAYS {
        let z = 1.0 - 2.0 * (((k as f64) + 0.37) / (MAX_RAYS as f64));
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = (k as f64) * GOLDEN_ANGLE;
        let dir = normalize3([r * phi.cos(), r * phi.sin(), z], "ray dir")?;
        let ray = Curve::Line { origin, dir };

        let mut total_hits = 0usize;
        let mut grazed = false;
        for f in faces {
            match count_ray_hits_on_face(&ray, origin, dir, f)? {
                RayStatus::Graze => {
                    grazed = true;
                    break;
                }
                RayStatus::Clear(n) => total_hits += n,
            }
        }
        if !grazed {
            return Ok((total_hits & 1) == 1);
        }
    }

    Err(BrepError::BooleanError(
        "curved ray-cast parity search grazed on all deterministic ray directions".to_string(),
    ))
}

fn count_ray_hits_on_face(
    ray: &Curve,
    origin: [f64; 3],
    dir: [f64; 3],
    face: &CurvedInputFace,
) -> Result<RayStatus, BrepError> {
    if !ray_hits_aabb3(origin, dir, face.bbox_min, face.bbox_max, 1e-4) {
        return Ok(RayStatus::Clear(0));
    }

    let cand_hits: Vec<(f64, [f64; 2], [f64; 3])> = match &face.surface {
        Surface::Plane { .. } => match intersect_line_plane(ray, &face.surface)? {
            LinePlaneIntersection::None => Vec::new(),
            LinePlaneIntersection::Coincident => return Ok(RayStatus::Graze),
            LinePlaneIntersection::Point { t, point } => {
                let (u, v) = face.surface.uv_project(point)?;
                let n = face.surface.try_normal(u, v)?;
                vec![(t, [u, v], n)]
            }
        },
        Surface::Sphere { .. } | Surface::Cylinder { .. } => {
            let hit = match &face.surface {
                Surface::Sphere { .. } => intersect_line_sphere(ray, &face.surface)?,
                _ => intersect_line_cylinder(ray, &face.surface)?,
            };
            match hit {
                LineQuadricIntersection::None => Vec::new(),
                LineQuadricIntersection::Coincident => return Ok(RayStatus::Graze),
                LineQuadricIntersection::Tangent { t, point } => {
                    if t > -1e-6 {
                        let (u, v) = face.surface.uv_project(point)?;
                        if classify_uv_point_in_face(
                            &face.surface,
                            [u, v],
                            &face.uv_loops,
                            face.uv_dom,
                            1e-4,
                        ) != PointInUv::Outside
                        {
                            return Ok(RayStatus::Graze);
                        }
                    }
                    Vec::new()
                }
                LineQuadricIntersection::TwoPoints { t1, p1, t2, p2 } => {
                    let (u1, v1) = face.surface.uv_project(p1)?;
                    let (u2, v2) = face.surface.uv_project(p2)?;
                    vec![
                        (t1, [u1, v1], face.surface.try_normal(u1, v1)?),
                        (t2, [u2, v2], face.surface.try_normal(u2, v2)?),
                    ]
                }
            }
        }
        Surface::Cone { apex, axis, .. } => {
            match intersect_line_cone(origin, dir, &face.surface)? {
                ConeRayHits::None => Vec::new(),
                ConeRayHits::Graze => return Ok(RayStatus::Graze),
                ConeRayHits::Points(pts) => {
                    let mut out = Vec::with_capacity(pts.len());
                    for (t, p) in pts {
                        // Reject roots lying on the opposite nappe of the infinite double cone;
                        // for half_angle >= PI/4, Cone::uv_project folds the negative nappe into v >= 0.
                        let scale = norm3(sub3(p, *apex)).max(1.0);
                        if face.uv_dom.1.0 >= -1e-9 && dot3(sub3(p, *apex), *axis) < -1e-7 * scale {
                            continue;
                        }
                        let (u, v) = face.surface.uv_project(p)?;
                        let q = face.surface.try_eval(u, v)?;
                        if norm3(sub3(q, p)) > 1e-6 * scale {
                            continue;
                        }
                        if let Ok(n) = face.surface.try_normal(u, v) {
                            out.push((t, [u, v], n));
                        } else if t > -1e-6 {
                            return Ok(RayStatus::Graze);
                        }
                    }
                    out
                }
            }
        }
        Surface::Torus { .. } | Surface::Nurbs(_) => {
            match intersect_ray_subdiv_newton(origin, dir, face)? {
                SubdivRayHits::Graze => return Ok(RayStatus::Graze),
                SubdivRayHits::Hits(list) => list,
            }
        }
    };

    let mut count = 0usize;
    for (t, uv, n_surf) in cand_hits {
        if t < -1e-7 {
            continue;
        }
        if t.abs() <= 1e-7 {
            return Ok(RayStatus::Graze);
        }
        match classify_uv_point_in_face(&face.surface, uv, &face.uv_loops, face.uv_dom, 1e-5) {
            PointInUv::OnBoundary => return Ok(RayStatus::Graze),
            PointInUv::Inside => {
                if dot3(n_surf, dir).abs() < 1e-3 {
                    return Ok(RayStatus::Graze);
                }
                count += 1;
            }
            PointInUv::Outside => {}
        }
    }
    Ok(RayStatus::Clear(count))
}

enum ConeRayHits {
    None,
    Graze,
    Points(Vec<(f64, [f64; 3])>),
}

fn intersect_line_cone(
    origin: [f64; 3],
    dir: [f64; 3],
    cone: &Surface,
) -> Result<ConeRayHits, BrepError> {
    let Surface::Cone {
        apex,
        axis,
        half_angle,
        ..
    } = cone
    else {
        return Err(BrepError::UnsupportedSurface(
            "intersect_line_cone requires Cone surface".to_string(),
        ));
    };

    let m = sub3(origin, *apex);
    let ca = half_angle.cos();
    let ca2 = ca * ca;
    let da = dot3(dir, *axis);
    let ma = dot3(m, *axis);
    let dd = norm_sq3(dir);
    let md = dot3(m, dir);
    let mm = norm_sq3(m);

    let a = da * da - ca2 * dd;
    let b_half = da * ma - ca2 * md;
    let c = ma * ma - ca2 * mm;
    let scale_m = mm.max(1.0);

    if a.abs() <= 1e-12 * dd {
        if b_half.abs() <= 1e-12 * scale_m.sqrt() {
            if c.abs() <= 1e-12 * scale_m {
                return Ok(ConeRayHits::Graze);
            }
            return Ok(ConeRayHits::None);
        }
        let t = -c / (2.0 * b_half);
        let p = add3(origin, scale3(dir, t));
        if norm3(sub3(p, *apex)) <= 1e-7 {
            return Ok(ConeRayHits::Graze);
        }
        return Ok(ConeRayHits::Points(vec![(t, p)]));
    }

    let disc = b_half * b_half - a * c;
    let tol_d = 1e-11 * dd * scale_m;
    if disc < -tol_d {
        return Ok(ConeRayHits::None);
    }
    if disc.abs() <= tol_d {
        return Ok(ConeRayHits::Graze);
    }
    let sd = disc.sqrt();
    let t1 = (-b_half - sd) / a;
    let t2 = (-b_half + sd) / a;
    let p1 = add3(origin, scale3(dir, t1));
    let p2 = add3(origin, scale3(dir, t2));
    if norm3(sub3(p1, *apex)) <= 1e-7 || norm3(sub3(p2, *apex)) <= 1e-7 {
        return Ok(ConeRayHits::Graze);
    }
    Ok(ConeRayHits::Points(vec![(t1, p1), (t2, p2)]))
}

enum SubdivRayHits {
    Graze,
    Hits(Vec<(f64, [f64; 2], [f64; 3])>),
}

fn intersect_ray_subdiv_newton(
    origin: [f64; 3],
    dir: [f64; 3],
    face: &CurvedInputFace,
) -> Result<SubdivRayHits, BrepError> {
    let (per_u, per_v) = surface_periodicity(&face.surface);
    let mut hits: Vec<(f64, [f64; 2], [f64; 3])> = Vec::new();

    for hit in face
        .tri_bvh
        .ray_intersect_all(origin, dir, -1e-2, f64::INFINITY, 1e-3, 1e-4)
    {
        let tri = &face.tris[hit.triangle_index];
        let t0 = hit.t;
        let [b1, b2] = hit.barycentric;
        let b0 = 1.0 - b1 - b2;
        let u0 = b0 * tri.uv[0][0] + b1 * tri.uv[1][0] + b2 * tri.uv[2][0];
        let v0 = b0 * tri.uv[0][1] + b1 * tri.uv[1][1] + b2 * tri.uv[2][1];

        match polish_ray_surface_3x3(
            &face.surface,
            face.uv_dom,
            per_u,
            per_v,
            origin,
            dir,
            u0,
            v0,
            t0,
        )? {
            PolishHit::None => {}
            PolishHit::Graze => return Ok(SubdivRayHits::Graze),
            PolishHit::Root(t, uv, n) => {
                if !hits.iter().any(|&(et, _, _)| (et - t).abs() <= 1e-5) {
                    hits.push((t, uv, n));
                }
            }
        }
    }

    Ok(SubdivRayHits::Hits(hits))
}

enum PolishHit {
    None,
    Graze,
    Root(f64, [f64; 2], [f64; 3]),
}

#[allow(clippy::too_many_arguments)]
fn polish_ray_surface_3x3(
    surf: &Surface,
    uv_dom: ParameterDomain2d,
    per_u: bool,
    per_v: bool,
    origin: [f64; 3],
    dir: [f64; 3],
    init_u: f64,
    init_v: f64,
    init_t: f64,
) -> Result<PolishHit, BrepError> {
    let ((u_min, u_max), (v_min, v_max)) = uv_dom;
    let clamp_uv = |u: f64, v: f64| -> (f64, f64) {
        (
            if per_u { u } else { u.clamp(u_min, u_max) },
            if per_v { v } else { v.clamp(v_min, v_max) },
        )
    };
    let (mut u, mut v) = clamp_uv(init_u, init_v);
    let mut t = init_t;

    let mut nudged_pole = false;
    for iter in 0..24 {
        let Ok(d) = surf.derivatives(u, v) else {
            return Ok(PolishHit::None);
        };
        let ray_pt = add3(origin, scale3(dir, t));
        let f = sub3(d.p, ray_pt);
        let res = norm3(f);
        if res <= 1e-11 {
            let Ok(n) = surf.try_normal(u, v) else {
                return Ok(PolishHit::Graze);
            };
            return Ok(PolishHit::Root(t, [u, v], n));
        }

        // Detect singular/pinched poles where dS/du or dS/dv vanishes.
        let du_norm = norm3(d.du);
        let dv_norm = norm3(d.dv);
        if du_norm <= 1e-10 || dv_norm <= 1e-10 {
            if !nudged_pole && iter < 4 {
                nudged_pole = true;
                let u_mid = 0.5 * (u_min + u_max);
                let v_mid = 0.5 * (v_min + v_max);
                if !per_u {
                    u += 1e-3 * (u_mid - u);
                }
                if !per_v {
                    v += 1e-3 * (v_mid - v);
                }
                continue;
            }
            return Ok(if res <= 1e-2 && t > -1e-5 {
                PolishHit::Graze
            } else {
                PolishHit::None
            });
        }

        let j = [
            [d.du[0], d.dv[0], -dir[0]],
            [d.du[1], d.dv[1], -dir[1]],
            [d.du[2], d.dv[2], -dir[2]],
        ];
        let Some(dx) = solve_3x3(j, [-f[0], -f[1], -f[2]]) else {
            return Ok(if res <= 1e-3 && t > -1e-5 {
                PolishHit::Graze
            } else {
                PolishHit::None
            });
        };

        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let (nu, nv) = clamp_uv(u + alpha * dx[0], v + alpha * dx[1]);
            let nt = t + alpha * dx[2];
            if let Ok(p_try) = surf.try_eval(nu, nv) {
                let r_try = norm3(sub3(p_try, add3(origin, scale3(dir, nt))));
                if r_try < res || alpha <= 0.03125 {
                    u = nu;
                    v = nv;
                    t = nt;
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

    if let Ok(p_fin) = surf.try_eval(u, v) {
        let res = norm3(sub3(p_fin, add3(origin, scale3(dir, t))));
        if res <= 1e-8
            && let Ok(n) = surf.try_normal(u, v)
        {
            return Ok(PolishHit::Root(t, [u, v], n));
        }
    }
    Ok(PolishHit::None)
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
        if !max_v.is_finite() || max_v <= 1e-13 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
fn aabb_overlap3(amin: [f64; 3], amax: [f64; 3], bmin: [f64; 3], bmax: [f64; 3], pad: f64) -> bool {
    amin[0] - pad <= bmax[0]
        && amax[0] + pad >= bmin[0]
        && amin[1] - pad <= bmax[1]
        && amax[1] + pad >= bmin[1]
        && amin[2] - pad <= bmax[2]
        && amax[2] + pad >= bmin[2]
}

#[inline]
fn point_in_aabb3(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3], pad: f64) -> bool {
    p[0] >= bmin[0] - pad
        && p[0] <= bmax[0] + pad
        && p[1] >= bmin[1] - pad
        && p[1] <= bmax[1] + pad
        && p[2] >= bmin[2] - pad
        && p[2] <= bmax[2] + pad
}

fn ray_hits_aabb3(
    origin: [f64; 3],
    dir: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
    pad: f64,
) -> bool {
    let mut tmin = 0.0_f64;
    let mut tmax = f64::INFINITY;
    for k in 0..3 {
        let lo = bmin[k] - pad;
        let hi = bmax[k] + pad;
        if dir[k].abs() <= 1e-15 {
            if origin[k] < lo || origin[k] > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir[k];
            let mut t0 = (lo - origin[k]) * inv;
            let mut t1 = (hi - origin[k]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

// ===========================================================================
// Curved Manifold Solid Stitching, Cavity Nesting & History
// ===========================================================================

#[derive(Debug, Clone)]
struct IndexedSeg {
    v_t0: VertexId,
    v_t1: VertexId,
    curve3d: Curve,
    t_range: (f64, f64),
    pcurve: Curve2d,
    uv_t0: [f64; 2],
    uv_t1: [f64; 2],
    sense: bool,
}

#[derive(Debug, Clone)]
struct CanonicalEdgeRecord {
    edge_id: EdgeId,
    v_start: VertexId,
    v_end: VertexId,
    curve: Curve,
    t_range: (f64, f64),
    mid: [f64; 3],
    q1: [f64; 3],
    q3: [f64; 3],
}

pub(crate) type EdgeSummary = (EdgeId, [f64; 3], [f64; 3], [f64; 3]);

pub(crate) type CurvedBuildResult = (BrepModel, Vec<FaceId>, Vec<EdgeSummary>);

pub(crate) type CurvedIntoResult = (Vec<SolidId>, Vec<FaceId>, Vec<EdgeSummary>);

pub(crate) fn stitch_curved_faces(
    surviving: &[SurvivingCurvedFace],
) -> Result<CurvedBuildResult, BrepError> {
    let mut model = BrepModel::new();
    let (_, face_ids, edge_summaries) = stitch_curved_faces_into(&mut model, surviving)?;
    Ok((model, face_ids, edge_summaries))
}

pub(crate) fn stitch_curved_faces_into(
    model: &mut BrepModel,
    surviving: &[SurvivingCurvedFace],
) -> Result<CurvedIntoResult, BrepError> {
    // 1. Estimate adaptive vertex merge tolerance and cluster all loop vertices.
    let mut min_seg_len = f64::INFINITY;
    for sf in surviving {
        for lp in std::iter::once(&sf.outer).chain(sf.inners.iter()) {
            for seg in lp {
                if seg.is_virtual_pole {
                    continue;
                }
                let Some(c3) = &seg.curve3d else {
                    continue;
                };
                let tm = 0.5 * (seg.t_range.0 + seg.t_range.1);
                let pm = c3.try_eval(tm)?;
                let len = norm3(sub3(pm, seg.start_p3)) + norm3(sub3(seg.end_p3, pm));
                if len > 1e-12 {
                    min_seg_len = min_seg_len.min(len);
                }
            }
        }
    }
    let vert_tol = if min_seg_len.is_finite() {
        (1e-6_f64).min(0.05 * min_seg_len).max(1e-9)
    } else {
        1e-6
    };

    let mut clustered_verts: Vec<(VertexId, [f64; 3])> = Vec::new();
    let mut intern_vertex = |p: [f64; 3]| -> Result<VertexId, BrepError> {
        for &(vid, q) in &clustered_verts {
            if norm3(sub3(p, q)) <= vert_tol {
                return Ok(vid);
            }
        }
        let vid = model.add_vertex(p)?;
        clustered_verts.push((vid, p));
        Ok(vid)
    };

    struct FaceSegLoops {
        outer: Vec<IndexedSeg>,
        inners: Vec<Vec<IndexedSeg>>,
    }

    let mut face_loops: Vec<FaceSegLoops> = Vec::with_capacity(surviving.len());
    for sf in surviving {
        let mut to_indexed = |segs: &[TrimmedEdgeSegment]| -> Result<Vec<IndexedSeg>, BrepError> {
            let mut out = Vec::with_capacity(segs.len());
            for seg in segs {
                if seg.is_virtual_pole {
                    continue;
                }
                let Some(c3) = &seg.curve3d else {
                    continue;
                };
                let (p_t0, p_t1, uv_t0, uv_t1) = if seg.sense {
                    (seg.start_p3, seg.end_p3, seg.start_uv, seg.end_uv)
                } else {
                    (seg.end_p3, seg.start_p3, seg.end_uv, seg.start_uv)
                };
                let v_t0 = intern_vertex(p_t0)?;
                let v_t1 = intern_vertex(p_t1)?;
                out.push(IndexedSeg {
                    v_t0,
                    v_t1,
                    curve3d: c3.clone(),
                    t_range: seg.t_range,
                    pcurve: seg.pcurve.clone(),
                    uv_t0,
                    uv_t1,
                    sense: seg.sense,
                });
            }
            Ok(out)
        };
        let outer = to_indexed(&sf.outer)?;
        let mut inners = Vec::with_capacity(sf.inners.len());
        for inn in &sf.inners {
            inners.push(to_indexed(inn)?);
        }
        face_loops.push(FaceSegLoops { outer, inners });
    }

    // 2. 3D T-junction splitting pass across all vertices in the surviving solid.
    let split_tol = (vert_tol * 5.0).max(1e-6);
    for fl in &mut face_loops {
        split_indexed_loop_t_junctions(&mut fl.outer, &clustered_verts, split_tol)?;
        for inn in &mut fl.inners {
            split_indexed_loop_t_junctions(inn, &clustered_verts, split_tol)?;
        }
    }

    // 3. Two-pass edge canonicalization: register edges preferring analytic curves over NURBS.
    let edge_tol = 1e-5_f64;
    let mut edge_buckets: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
    let mut canonical_edges: Vec<CanonicalEdgeRecord> = Vec::new();

    for fl in &face_loops {
        for seg in fl
            .outer
            .iter()
            .chain(fl.inners.iter().flat_map(|v| v.iter()))
        {
            register_canonical_edge(
                model,
                seg,
                edge_tol,
                &mut edge_buckets,
                &mut canonical_edges,
            )?;
        }
    }

    // 4. Create Face / Loop / CoEdge entities with synchronized pcurves.
    let placeholder_shell = model.shells.insert(Shell {
        solid: SolidId::new(0, 0),
        faces: Vec::new(),
    });
    let mut face_ids = Vec::with_capacity(surviving.len());
    let mut edge_to_faces: BTreeMap<EdgeId, Vec<usize>> = BTreeMap::new();

    for (f_idx, (sf, fl)) in surviving.iter().zip(face_loops.iter()).enumerate() {
        let fid = model.faces.insert(Face {
            shell: placeholder_shell,
            surface: sf.surface.clone(),
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: sf.sense,
        });

        let mut outer_ces = match_loop_coedges(
            &sf.surface,
            &fl.outer,
            edge_tol,
            &edge_buckets,
            &canonical_edges,
            &mut edge_to_faces,
            f_idx,
        )?;
        if sf.surface.kind() != SurfaceKind::Plane && fl.inners.is_empty() {
            ensure_non_rect_curved_bypass(model, &mut outer_ces)?;
        }
        let outer_lid = add_loop_with_pcurves(model, fid, true, &outer_ces)?;

        let mut inner_lids = Vec::with_capacity(fl.inners.len());
        for inn in &fl.inners {
            let in_ces = match_loop_coedges(
                &sf.surface,
                inn,
                edge_tol,
                &edge_buckets,
                &canonical_edges,
                &mut edge_to_faces,
                f_idx,
            )?;
            inner_lids.push(add_loop_with_pcurves(model, fid, false, &in_ces)?);
        }

        if let Some(f) = model.faces.get_mut(fid) {
            f.outer_loop = outer_lid;
            f.inner_loops = inner_lids;
        }
        face_ids.push(fid);
    }

    // 5. Group faces into connected shell components, separate outer solids vs cavities, and nest.
    let components = group_face_components(surviving.len(), &edge_to_faces);

    model.shells.remove(placeholder_shell);

    let mut positive_solids: Vec<(SolidId, f64)> = Vec::new();
    let mut cavity_shells: Vec<(ShellId, [f64; 3])> = Vec::new();

    for comp in components {
        let mut vol = 0.0_f64;
        let mut comp_faces = Vec::with_capacity(comp.len());
        for &f_idx in &comp {
            let fid = face_ids[f_idx];
            vol += signed_face_volume_contrib(model, fid)?;
            comp_faces.push(fid);
        }

        let (solid_opt, sh_id) = insert_shell_component(model, comp_faces, vol >= 0.0);
        if let Some(solid_id) = solid_opt {
            positive_solids.push((solid_id, vol));
        } else {
            let sample_fid = face_ids[comp[0]];
            let sample_pt = sample_face_point(model, sample_fid)?;
            cavity_shells.push((sh_id, sample_pt));
        }
    }

    let mut created_solids: Vec<SolidId> = Vec::with_capacity(positive_solids.len());
    for &(sid, _) in &positive_solids {
        created_solids.push(sid);
    }

    if !cavity_shells.is_empty() {
        let mut positive_faces: Vec<(SolidId, f64, Vec<CurvedInputFace>)> =
            Vec::with_capacity(positive_solids.len());
        for (solid_id, vol) in positive_solids {
            let (shell_faces, _) = extract_curved_solid_data(model, solid_id, 0)?;
            positive_faces.push((solid_id, vol, shell_faces));
        }

        for (cav_sh, sample_pt) in cavity_shells {
            let mut best: Option<(usize, f64)> = None;
            for (idx, (_, vol, faces)) in positive_faces.iter().enumerate() {
                if ray_cast_inside_curved_faces(sample_pt, faces)?
                    && best.is_none_or(|(_, bv)| *vol < bv)
                {
                    best = Some((idx, *vol));
                }
            }
            let Some((parent_idx, _)) = best else {
                return Err(BrepError::BooleanError(
                    "negative-volume curved cavity shell is not enclosed by any positive shell"
                        .to_string(),
                ));
            };
            let parent_solid = positive_faces[parent_idx].0;
            if let Some(sh) = model.shells.get_mut(cav_sh) {
                sh.solid = parent_solid;
            }
            if let Some(s) = model.solids.get_mut(parent_solid) {
                s.inner_shells.push(cav_sh);
            }
        }
    }

    let mut edge_summaries = Vec::with_capacity(canonical_edges.len());
    for rec in canonical_edges {
        let ps = rec.curve.try_eval(rec.t_range.0)?;
        let pe = rec.curve.try_eval(rec.t_range.1)?;
        edge_summaries.push((rec.edge_id, ps, rec.mid, pe));
    }

    Ok((created_solids, face_ids, edge_summaries))
}

fn ensure_non_rect_curved_bypass(
    model: &BrepModel,
    outer_ces: &mut [(EdgeId, bool, Option<Curve2d>)],
) -> Result<(), BrepError> {
    if outer_ces.is_empty() {
        return Ok(());
    }
    let mut all_axis_lines = true;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut area = 0.0_f64;
    let mut first_start: Option<[f64; 2]> = None;
    let mut prev_end: Option<[f64; 2]> = None;

    for &(eid, sense, ref pc_opt) in outer_ces.iter() {
        let Some(Curve2d::Line { origin, dir }) = pc_opt else {
            all_axis_lines = false;
            break;
        };
        if dir[0].abs() > 1e-12 && dir[1].abs() > 1e-12 {
            all_axis_lines = false;
            break;
        }
        let e = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let p0 = [
            origin[0] + e.t_range.0 * dir[0],
            origin[1] + e.t_range.0 * dir[1],
        ];
        let p1 = [
            origin[0] + e.t_range.1 * dir[0],
            origin[1] + e.t_range.1 * dir[1],
        ];
        u_min = u_min.min(p0[0]).min(p1[0]);
        u_max = u_max.max(p0[0]).max(p1[0]);
        v_min = v_min.min(p0[1]).min(p1[1]);
        v_max = v_max.max(p0[1]).max(p1[1]);
        let (a, b) = if sense { (p0, p1) } else { (p1, p0) };
        if first_start.is_none() {
            first_start = Some(a);
        }
        if let Some(pe) = prev_end
            && (pe[0] - a[0]).hypot(pe[1] - a[1]) > 1e-10
        {
            area += 0.5 * (pe[0] * a[1] - pe[1] * a[0]);
        }
        area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
        prev_end = Some(b);
    }

    if !all_axis_lines {
        return Ok(());
    }
    if let (Some(fs), Some(pe)) = (first_start, prev_end)
        && (pe[0] - fs[0]).hypot(pe[1] - fs[1]) > 1e-10
    {
        area += 0.5 * (pe[0] * fs[1] - pe[1] * fs[0]);
    }
    let bbox_area = (u_max - u_min) * (v_max - v_min);
    if bbox_area <= 0.0 || area.abs() >= 0.999 * bbox_area {
        return Ok(());
    }
    // Non-rectangular axis-aligned UV region (e.g. L-shaped notch): represent one edge as a
    // degree-1 NURBS line so topology integration uses scanline quadrature instead of bbox.
    if let Some((eid, _, pc_slot)) = outer_ces.first_mut()
        && let Some(Curve2d::Line { origin, dir }) = pc_slot
    {
        let e = model
            .edges
            .get(*eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let (t0, t1) = e.t_range;
        let p0 = [origin[0] + t0 * dir[0], origin[1] + t0 * dir[1]];
        let p1 = [origin[0] + t1 * dir[0], origin[1] + t1 * dir[1]];
        let nc = cadr_nurbs::NurbsCurve2d::from_cartesian_weights(
            1,
            vec![t0, t0, t1, t1],
            &[p0, p1],
            &[1.0, 1.0],
        )?;
        *pc_slot = Some(Curve2d::Nurbs(nc));
    }
    Ok(())
}

fn split_indexed_loop_t_junctions(
    segs: &mut Vec<IndexedSeg>,
    verts: &[(VertexId, [f64; 3])],
    tol: f64,
) -> Result<(), BrepError> {
    let mut out = Vec::with_capacity(segs.len());
    for seg in segs.iter() {
        let (t0, t1) = seg.t_range;
        let span = t1 - t0;
        let is_periodic = matches!(seg.curve3d, Curve::Circle { .. } | Curve::Ellipse { .. });
        let seg_tol = if matches!(seg.curve3d, Curve::Nurbs(_)) {
            let p0 = seg.curve3d.try_eval(t0)?;
            let pm = seg.curve3d.try_eval(0.5 * (t0 + t1))?;
            let p1 = seg.curve3d.try_eval(t1)?;
            let arc_est = norm3(sub3(pm, p0)) + norm3(sub3(p1, pm));
            tol.max((5e-5_f64).min(0.1 * arc_est))
        } else {
            tol
        };

        let mut split_pts: Vec<(f64, VertexId)> = Vec::new();
        for &(vid, pt) in verts {
            if vid == seg.v_t0 || vid == seg.v_t1 {
                continue;
            }
            let Ok((mut t_proj, q)) = seg.curve3d.project(pt) else {
                continue;
            };
            if is_periodic {
                while t_proj < t0 - 1e-6 * span {
                    t_proj += TAU;
                }
                while t_proj >= t1 + 1e-6 * span {
                    t_proj -= TAU;
                }
            }
            if norm3(sub3(pt, q)) <= seg_tol
                && t_proj > t0 + 1e-7 * span
                && t_proj < t1 - 1e-7 * span
            {
                split_pts.push((t_proj, vid));
            }
        }

        if split_pts.is_empty() {
            out.push(seg.clone());
            continue;
        }

        split_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        split_pts.dedup_by(|a, b| (a.0 - b.0).abs() <= 1e-6 * span);

        let mut nodes: Vec<(f64, VertexId)> = Vec::with_capacity(split_pts.len() + 2);
        nodes.push((t0, seg.v_t0));
        nodes.extend(split_pts);
        nodes.push((t1, seg.v_t1));

        let mut pieces = Vec::with_capacity(nodes.len() - 1);
        for w in nodes.windows(2) {
            let (ta, va) = w[0];
            let (tb, vb) = w[1];
            if tb - ta <= 1e-9 * span {
                continue;
            }
            let sub_c3 = crate::trim::subsegment_curve3d(&seg.curve3d, ta, tb)?;
            let sub_pc = crate::trim::subsegment_curve2d(&seg.pcurve, ta, tb)?;
            let uv_a = sub_pc.eval(ta)?;
            let uv_b = sub_pc.eval(tb)?;
            pieces.push(IndexedSeg {
                v_t0: va,
                v_t1: vb,
                curve3d: sub_c3,
                t_range: (ta, tb),
                pcurve: sub_pc,
                uv_t0: uv_a,
                uv_t1: uv_b,
                sense: seg.sense,
            });
        }
        if !seg.sense {
            pieces.reverse();
        }
        out.extend(pieces);
    }
    *segs = out;
    Ok(())
}

fn edge_bucket_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a <= b { (a, b) } else { (b, a) }
}

#[inline]
fn is_analytic_curve(c: &Curve) -> bool {
    !matches!(c, Curve::Nurbs(_))
}

fn register_canonical_edge(
    model: &mut BrepModel,
    seg: &IndexedSeg,
    edge_tol: f64,
    buckets: &mut BTreeMap<(VertexId, VertexId), Vec<usize>>,
    records: &mut Vec<CanonicalEdgeRecord>,
) -> Result<(), BrepError> {
    let (t0, t1) = seg.t_range;
    let mid = seg.curve3d.try_eval(0.5 * (t0 + t1))?;
    let q1 = seg.curve3d.try_eval(t0 + 0.25 * (t1 - t0))?;
    let q3 = seg.curve3d.try_eval(t0 + 0.75 * (t1 - t0))?;
    let key = edge_bucket_key(seg.v_t0, seg.v_t1);

    if let Some(cands) = buckets.get(&key) {
        for &rec_idx in cands {
            let rec = &mut records[rec_idx];
            if norm3(sub3(mid, rec.mid)) > edge_tol {
                continue;
            }
            let fwd_match = seg.v_t0 == rec.v_start
                && seg.v_t1 == rec.v_end
                && norm3(sub3(q1, rec.q1)) <= edge_tol
                && norm3(sub3(q3, rec.q3)) <= edge_tol;
            let rev_match = seg.v_t0 == rec.v_end
                && seg.v_t1 == rec.v_start
                && norm3(sub3(q1, rec.q3)) <= edge_tol
                && norm3(sub3(q3, rec.q1)) <= edge_tol;
            if fwd_match || rev_match {
                if !is_analytic_curve(&rec.curve) && is_analytic_curve(&seg.curve3d) {
                    rec.curve = seg.curve3d.clone();
                    rec.t_range = seg.t_range;
                    rec.v_start = seg.v_t0;
                    rec.v_end = seg.v_t1;
                    rec.mid = mid;
                    rec.q1 = q1;
                    rec.q3 = q3;
                    if let Some(e) = model.edges.get_mut(rec.edge_id) {
                        e.start = seg.v_t0;
                        e.end = seg.v_t1;
                        e.curve = seg.curve3d.clone();
                        e.t_range = seg.t_range;
                    }
                }
                return Ok(());
            }
        }
    }

    let eid = model.edges.insert(Edge {
        start: seg.v_t0,
        end: seg.v_t1,
        curve: seg.curve3d.clone(),
        t_range: seg.t_range,
        radial_head: None,
    });
    let idx = records.len();
    records.push(CanonicalEdgeRecord {
        edge_id: eid,
        v_start: seg.v_t0,
        v_end: seg.v_t1,
        curve: seg.curve3d.clone(),
        t_range: seg.t_range,
        mid,
        q1,
        q3,
    });
    buckets.entry(key).or_default().push(idx);
    Ok(())
}

#[allow(clippy::type_complexity)]
fn match_loop_coedges(
    surface: &Surface,
    segs: &[IndexedSeg],
    edge_tol: f64,
    buckets: &BTreeMap<(VertexId, VertexId), Vec<usize>>,
    records: &[CanonicalEdgeRecord],
    edge_to_faces: &mut BTreeMap<EdgeId, Vec<usize>>,
    f_idx: usize,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let mut out = Vec::with_capacity(segs.len());
    for seg in segs {
        let (t0, t1) = seg.t_range;
        let mid = seg.curve3d.try_eval(0.5 * (t0 + t1))?;
        let q1 = seg.curve3d.try_eval(t0 + 0.25 * (t1 - t0))?;
        let q3 = seg.curve3d.try_eval(t0 + 0.75 * (t1 - t0))?;
        let key = edge_bucket_key(seg.v_t0, seg.v_t1);

        let mut found: Option<(usize, bool)> = None;
        if let Some(cands) = buckets.get(&key) {
            for &rec_idx in cands {
                let rec = &records[rec_idx];
                if norm3(sub3(mid, rec.mid)) > edge_tol {
                    continue;
                }
                if seg.v_t0 == rec.v_start
                    && seg.v_t1 == rec.v_end
                    && norm3(sub3(q1, rec.q1)) <= edge_tol
                    && norm3(sub3(q3, rec.q3)) <= edge_tol
                {
                    found = Some((rec_idx, true));
                    break;
                }
                if seg.v_t0 == rec.v_end
                    && seg.v_t1 == rec.v_start
                    && norm3(sub3(q1, rec.q3)) <= edge_tol
                    && norm3(sub3(q3, rec.q1)) <= edge_tol
                {
                    found = Some((rec_idx, false));
                    break;
                }
            }
        }
        let Some((rec_idx, same_edge_dir)) = found else {
            return Err(BrepError::BooleanError(
                "failed to match stitched canonical edge during B-Rep assembly".to_string(),
            ));
        };
        let rec = &records[rec_idx];
        let coedge_sense = if same_edge_dir { seg.sense } else { !seg.sense };

        let sync_pc = if seg.curve3d == rec.curve && seg.t_range == rec.t_range {
            seg.pcurve.clone()
        } else {
            let hint_at_t0 = if same_edge_dir { seg.uv_t0 } else { seg.uv_t1 };
            build_synchronized_pcurve(surface, &rec.curve, rec.t_range, Some(hint_at_t0))?
        };

        edge_to_faces.entry(rec.edge_id).or_default().push(f_idx);
        out.push((rec.edge_id, coedge_sense, Some(sync_pc)));
    }
    Ok(out)
}

fn signed_face_volume_contrib(model: &BrepModel, face_id: FaceId) -> Result<f64, BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let (uv_loops, uv_dom, _) = face_uv_loops_unwrapped(model, face_id)?;
    let (u0, u1) = uv_dom.0;
    if u1 <= u0 {
        return Ok(0.0);
    }

    let gl_nodes = [
        -0.932_469_514_203_152,
        -0.661_209_386_466_264_5,
        -0.238_619_186_083_196_9,
        0.238_619_186_083_196_9,
        0.661_209_386_466_264_5,
        0.932_469_514_203_152,
    ];
    let gl_weights = [
        0.171_324_492_379_170_4,
        0.360_761_573_048_138_6,
        0.467_913_934_572_691_1,
        0.467_913_934_572_691_1,
        0.360_761_573_048_138_6,
        0.171_324_492_379_170_4,
    ];

    let n_u = 8usize;
    let du = (u1 - u0) / (n_u as f64);
    let mut vol_raw = 0.0_f64;
    let mut crossings = Vec::new();

    for iu in 0..n_u {
        let ua = u0 + (iu as f64) * du;
        let ub = ua + du;
        let hu = 0.5 * (ub - ua);
        let cu = 0.5 * (ua + ub);
        for (&xu, &wu) in gl_nodes.iter().zip(gl_weights.iter()) {
            let u = cu + hu * xu;
            let w_u = hu * wu;
            crossings.clear();
            for ring in &uv_loops {
                let n = ring.len();
                for i in 0..n {
                    let a = ring[i];
                    let b = ring[(i + 1) % n];
                    if (a[0] < u && b[0] >= u) || (b[0] < u && a[0] >= u) {
                        let frac = (u - a[0]) / (b[0] - a[0]);
                        crossings.push(a[1] + frac * (b[1] - a[1]));
                    }
                }
            }
            crossings.sort_by(f64::total_cmp);
            for pair in crossings.as_chunks::<2>().0 {
                if pair[1] <= pair[0] {
                    continue;
                }
                let hv = 0.5 * (pair[1] - pair[0]);
                let cv = 0.5 * (pair[0] + pair[1]);
                for (&xv, &wv) in gl_nodes.iter().zip(gl_weights.iter()) {
                    let v = cv + hv * xv;
                    let w_uv = w_u * hv * wv;
                    let d = face.surface.derivatives(u, v)?;
                    vol_raw += w_uv * dot3(d.p, cross3(d.du, d.dv));
                }
            }
        }
    }

    let sense_sign = if face.sense { 1.0 } else { -1.0 };
    Ok((1.0 / 3.0) * sense_sign * vol_raw)
}

fn sample_face_point(model: &BrepModel, face_id: FaceId) -> Result<[f64; 3], BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let ces = model.loop_coedges(face.outer_loop)?;
    let Some(&ce_id) = ces.first() else {
        return face.surface.try_eval(0.0, 0.0);
    };
    let ce = model
        .coedges
        .get(ce_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
    let e = model
        .edges
        .get(ce.edge)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
    e.curve.try_eval(0.5 * (e.t_range.0 + e.t_range.1))
}

#[allow(clippy::too_many_arguments)]
fn populate_curved_history(
    faces_a: &[CurvedInputFace],
    faces_b: &[CurvedInputFace],
    edges_a: &[CurvedInputEdge],
    edges_b: &[CurvedInputEdge],
    surviving: &[SurvivingCurvedFace],
    face_map: &[FaceId],
    out_edges: &[EdgeSummary],
    op: BooleanOp,
    history: &mut EvolutionHistory,
) -> Result<(), BrepError> {
    let mut face_results: BTreeMap<TopoTag, (EvolutionKind, Vec<FaceId>)> = BTreeMap::new();
    for (idx, sf) in surviving.iter().enumerate() {
        let entry = face_results
            .entry(sf.evo_tag)
            .or_insert_with(|| (sf.evo_kind, Vec::new()));
        entry.1.push(face_map[idx]);
    }

    for f in faces_a.iter().chain(faces_b.iter()) {
        let tag = TopoTag::from_face(f.source, f.face_id);
        match face_results.remove(&tag) {
            Some((kind, results)) => history.push_face(FaceEvolution {
                source: tag,
                kind,
                results,
                signature: Some(f.signature.clone()),
            }),
            None => history.push_face(FaceEvolution {
                source: tag,
                kind: EvolutionKind::Deleted,
                results: Vec::new(),
                signature: Some(f.signature.clone()),
            }),
        }
    }

    let mut matched_out: BTreeSet<EdgeId> = BTreeSet::new();
    for (edges, src_kind) in [
        (edges_a, EvolutionKind::Modified),
        (
            edges_b,
            if op == BooleanOp::Difference {
                EvolutionKind::Generated
            } else {
                EvolutionKind::Modified
            },
        ),
    ] {
        for ie in edges {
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
                    kind: src_kind,
                    results,
                    signature: None,
                });
            }
        }
    }

    let mut gen_by_face: BTreeMap<TopoTag, Vec<EdgeId>> = BTreeMap::new();
    for &(eid, ps, pm, pe) in out_edges {
        if matched_out.contains(&eid) {
            continue;
        }
        let owner = find_generating_curved_face_tag(surviving, ps, pm, pe);
        gen_by_face.entry(owner).or_default().push(eid);
    }
    for (tag, results) in gen_by_face {
        history.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results,
            signature: None,
        });
    }

    Ok(())
}

pub(crate) fn point_on_curve_range(
    curve: &Curve,
    t_range: (f64, f64),
    p: [f64; 3],
    tol: f64,
) -> bool {
    let Ok((mut t, q)) = curve.project(p) else {
        return false;
    };
    if norm3(sub3(p, q)) > tol {
        return false;
    }
    if matches!(curve, Curve::Circle { .. } | Curve::Ellipse { .. }) {
        while t < t_range.0 - 1e-5 {
            t += TAU;
        }
        while t > t_range.1 + 1e-5 {
            t -= TAU;
        }
    }
    t >= t_range.0 - 1e-4 && t <= t_range.1 + 1e-4
}

fn find_generating_curved_face_tag(
    surviving: &[SurvivingCurvedFace],
    ps: [f64; 3],
    pm: [f64; 3],
    pe: [f64; 3],
) -> TopoTag {
    for sf in surviving {
        let on_pt = |p: [f64; 3]| -> bool {
            let Ok((u, v)) = sf.surface.uv_project(p) else {
                return false;
            };
            let Ok(q) = sf.surface.try_eval(u, v) else {
                return false;
            };
            norm3(sub3(p, q)) <= 1e-5
        };
        if on_pt(ps) && on_pt(pm) && on_pt(pe) {
            return sf.evo_tag;
        }
    }
    TopoTag::new(0, 0, 0)
}

fn record_all_deleted_curved(
    faces: &[CurvedInputFace],
    edges: &[CurvedInputEdge],
    history: &mut EvolutionHistory,
) {
    for f in faces {
        history.push_face(FaceEvolution {
            source: TopoTag::from_face(f.source, f.face_id),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: Some(f.signature.clone()),
        });
    }
    for e in edges {
        history.push_edge(EdgeEvolution {
            source: e.tag,
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use cadr_predicates::{ExactInt, ExactPlane, ExactRational};

    use super::{BooleanOp, boolean_solids};
    use crate::arena::{EdgeId, FaceId, LoopId, ShellId, SolidId, VertexId};
    use crate::error::BrepError;
    use crate::history::{EvolutionKind, TopoTag};
    use crate::mass_props::MassProperties;
    use crate::surface::{norm3, sub3};
    use crate::topology::BrepModel;

    fn first_solid(model: &BrepModel) -> Result<SolidId, BrepError> {
        let Some((sid, _)) = model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing output solid".to_string()));
        };
        Ok(sid)
    }

    #[derive(Debug, PartialEq, Eq)]
    struct FaceSnapshot {
        id: FaceId,
        shell: ShellId,
        sense: bool,
        outer_loop: LoopId,
        inner_loops: Vec<LoopId>,
        exact_plane: Option<ExactPlane>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct DeterminismSnapshot {
        mass_volume: u64,
        mass_surface_area: u64,
        mass_mass: u64,
        mass_density: u64,
        mass_centroid: [u64; 3],
        mass_inertia_origin: [[u64; 3]; 3],
        mass_inertia_centroid: [[u64; 3]; 3],
        mass_principal_moments: [u64; 3],
        mass_principal_axes: [[u64; 3]; 3],
        mass_bbox_min: [u64; 3],
        mass_bbox_max: [u64; 3],
        shells: Vec<(ShellId, SolidId, Vec<FaceId>)>,
        faces: Vec<FaceSnapshot>,
        edges: Vec<(EdgeId, VertexId, VertexId, u64, u64)>,
        vertices: Vec<(VertexId, [u64; 3], Option<[ExactRational; 3]>)>,
    }

    fn snapshot_model(model: &BrepModel, sid: SolidId) -> Result<DeterminismSnapshot, BrepError> {
        let mp: MassProperties = model.mass_properties(sid, 1.0)?;
        let mat_bits = |m: [[f64; 3]; 3]| m.map(|r| r.map(f64::to_bits));
        Ok(DeterminismSnapshot {
            mass_volume: mp.volume.to_bits(),
            mass_surface_area: mp.surface_area.to_bits(),
            mass_mass: mp.mass.to_bits(),
            mass_density: mp.density.to_bits(),
            mass_centroid: mp.centroid.map(f64::to_bits),
            mass_inertia_origin: mat_bits(mp.inertia_origin),
            mass_inertia_centroid: mat_bits(mp.inertia_centroid),
            mass_principal_moments: mp.principal_moments.map(f64::to_bits),
            mass_principal_axes: mat_bits(mp.principal_axes),
            mass_bbox_min: mp.bounding_box.0.map(f64::to_bits),
            mass_bbox_max: mp.bounding_box.1.map(f64::to_bits),
            shells: model
                .shells
                .iter()
                .map(|(sh_id, sh)| (sh_id, sh.solid, sh.faces.clone()))
                .collect(),
            faces: model
                .faces
                .iter()
                .map(|(fid, f)| FaceSnapshot {
                    id: fid,
                    shell: f.shell,
                    sense: f.sense,
                    outer_loop: f.outer_loop,
                    inner_loops: f.inner_loops.clone(),
                    exact_plane: f.exact_plane.clone(),
                })
                .collect(),
            edges: model
                .edges
                .iter()
                .map(|(eid, e)| {
                    (
                        eid,
                        e.start,
                        e.end,
                        e.t_range.0.to_bits(),
                        e.t_range.1.to_bits(),
                    )
                })
                .collect(),
            vertices: model
                .vertices
                .iter()
                .map(|(vid, v)| (vid, v.point.map(f64::to_bits), v.exact.clone()))
                .collect(),
        })
    }

    fn total_volume_and_check(model: &BrepModel) -> Result<(f64, usize, usize), BrepError> {
        let mut total_vol = 0.0;
        let mut max_genus = 0usize;
        let mut total_inner_loops = 0usize;
        for (sid, _) in model.solids.iter() {
            let rep = model.check_manifold_and_euler(sid)?;
            total_vol += rep.volume;
            max_genus = max_genus.max(rep.genus);
            total_inner_loops += rep.inner_loops;
        }
        Ok((total_vol, max_genus, total_inner_loops))
    }

    #[test]
    fn boolean_overlapping_boxes_inclusion_exclusion() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])?;

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        let (i_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;
        let (d_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Difference)?;

        assert_eq!(u_model.solids.len(), 1);
        assert_eq!(i_model.solids.len(), 1);
        assert_eq!(d_model.solids.len(), 1);

        let (vu, _, _) = total_volume_and_check(&u_model)?;
        let (vi, _, _) = total_volume_and_check(&i_model)?;
        let (vd, _, _) = total_volume_and_check(&d_model)?;

        assert!((vi - 1.0).abs() < 1e-12);
        assert!((vu - (8.0 + 8.0 - vi)).abs() < 1e-12);
        assert!((vd - (8.0 - vi)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn boolean_touching_coplanar_cubes_no_internal_septa() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([1.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        assert_eq!(u_model.solids.len(), 1);
        let (vu, genus, _) = total_volume_and_check(&u_model)?;
        assert!((vu - 2.0).abs() < 1e-12);
        assert_eq!(genus, 0);
        // 5 surviving faces from A + 5 from B (internal touching faces at x=1 dropped).
        assert_eq!(u_model.faces.len(), 10);

        let (i_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;
        assert_eq!(i_model.solids.len(), 0);

        let (d_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Difference)?;
        let (vd, _, _) = total_volume_and_check(&d_model)?;
        assert!((vd - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn boolean_identical_cubes_deduplicates_on_same_faces() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        assert_eq!(u_model.solids.len(), 1);
        assert_eq!(u_model.faces.len(), 6);
        let (vu, _, _) = total_volume_and_check(&u_model)?;
        assert!((vu - 1.0).abs() < 1e-12);

        let (i_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;
        assert_eq!(i_model.solids.len(), 1);
        assert_eq!(i_model.faces.len(), 6);
        let (vi, _, _) = total_volume_and_check(&i_model)?;
        assert!((vi - 1.0).abs() < 1e-12);

        let (d_model, hist) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Difference)?;
        assert_eq!(d_model.solids.len(), 0);
        assert!(
            hist.faces
                .iter()
                .all(|fe| fe.kind == EvolutionKind::Deleted)
        );
        Ok(())
    }

    #[test]
    fn boolean_disjoint_solids() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([5.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        assert_eq!(u_model.solids.len(), 2);
        let (vu, _, _) = total_volume_and_check(&u_model)?;
        assert!((vu - 2.0).abs() < 1e-12);

        let (i_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;
        assert_eq!(i_model.solids.len(), 0);
        Ok(())
    }

    #[test]
    fn boolean_wall_with_centered_window_produces_inner_loop_and_genus_one() -> Result<(), BrepError>
    {
        // Wall: 2.0 x 1.0 x 2.5 => Vol = 5.0. Window cutter: 1.0 x 2.0 x 1.0 => Vol inside wall = 1.0.
        // Resulting wall with centered window opening: Vol = 4.0, genus = 1, 2 faces with 1 inner loop each.
        let mut wall_model = BrepModel::new();
        let wall = wall_model.make_box([-1.0, 0.0, -1.25], [2.0, 1.0, 2.5])?;
        let mut win_model = BrepModel::new();
        let window = win_model.make_box([-0.5, -0.5, -0.5], [1.0, 2.0, 1.0])?;

        let (out_model, history) =
            boolean_solids(&wall_model, wall, &win_model, window, BooleanOp::Difference)?;

        assert_eq!(out_model.solids.len(), 1);
        let Some((sid, _)) = out_model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing output solid".to_string()));
        };
        let report = out_model.check_manifold_and_euler(sid)?;
        assert!((report.volume - 4.0).abs() < 1e-12);
        assert_eq!(report.genus, 1);
        assert_eq!(report.inner_loops, 2);
        assert_eq!(report.faces, 10);
        assert_eq!(report.vertices, 16);
        assert_eq!(report.edges, 24);

        let hole_faces: Vec<_> = out_model
            .faces
            .iter()
            .filter(|(_, f)| f.inner_loops.len() == 1)
            .collect();
        assert_eq!(hole_faces.len(), 2);

        // Check evolution history: all 6 wall faces survived (Modified); 4 tunnel faces from cutter Generated;
        // 2 cutter end-caps Deleted; 8 new window-opening edges Generated.
        let wall_sh = wall_model
            .solids
            .get(wall)
            .ok_or_else(|| BrepError::InvalidEntityId("wall solid".to_string()))?
            .outer_shell;
        let wall_face_ids = &wall_model
            .shells
            .get(wall_sh)
            .ok_or_else(|| BrepError::InvalidEntityId("wall shell".to_string()))?
            .faces;
        for &wf in wall_face_ids {
            let evos = history.faces_for(TopoTag::from_face(0, wf));
            assert_eq!(evos.len(), 1);
            assert_eq!(evos[0].kind, EvolutionKind::Modified);
            assert_eq!(evos[0].results.len(), 1);
        }

        let generated_faces: usize = history
            .faces
            .iter()
            .filter(|fe| fe.kind == EvolutionKind::Generated)
            .count();
        let deleted_faces: usize = history
            .faces
            .iter()
            .filter(|fe| fe.kind == EvolutionKind::Deleted)
            .count();
        assert_eq!(generated_faces, 4);
        assert_eq!(deleted_faces, 2);

        let generated_edges: usize = history
            .edges
            .iter()
            .filter(|ee| ee.kind == EvolutionKind::Generated)
            .map(|ee| ee.results.len())
            .sum();
        assert!(generated_edges >= 8);
        Ok(())
    }

    #[test]
    fn boolean_perturbed_epsilon_coplanar_overlap() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([0.0, 0.5, 0.0], [1.0 + f64::EPSILON, 1.0, 1.0])?;

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        assert_eq!(u_model.solids.len(), 1);
        let (vu, genus, _) = total_volume_and_check(&u_model)?;
        assert_eq!(genus, 0);
        // Box A (1.0) + Box B ((1 + eps) * 1 * 1) - Overlap ((1.0) * 0.5 * 1.0) = 1.5 + eps.
        let expected = 1.5 + f64::EPSILON;
        assert!((vu - expected).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn curved_boolean_box_minus_cylinder_through_hole_genus_one() -> Result<(), BrepError> {
        let mut box_model = BrepModel::new();
        let box_solid = box_model.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 2.0])?;

        let r = 1.0_f64;
        let h = 2.0_f64;
        let mut cyl_model = BrepModel::new();
        let cyl_solid = cyl_model.make_cylinder([2.0, 2.0, -1.0], [0.0, 0.0, 1.0], r, 4.0)?;

        let (diff_model, hist) = boolean_solids(
            &box_model,
            box_solid,
            &cyl_model,
            cyl_solid,
            BooleanOp::Difference,
        )?;
        assert_eq!(diff_model.solids.len(), 1);
        let Some((sid, _)) = diff_model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing output solid".to_string()));
        };
        let rep = diff_model.check_manifold_and_euler(sid)?;
        assert_eq!(rep.genus, 1);
        assert_eq!(rep.inner_loops, 2);
        let expected_vol = 4.0 * 4.0 * h - std::f64::consts::PI * r * r * h;
        assert!(
            (rep.volume - expected_vol).abs() < 1e-7,
            "expected {expected_vol}, got {}",
            rep.volume
        );
        assert!(
            hist.faces
                .iter()
                .any(|fe| fe.kind == EvolutionKind::Generated)
        );
        Ok(())
    }

    #[test]
    fn curved_boolean_box_sphere_inclusion_exclusion_and_euler() -> Result<(), BrepError> {
        let mut box_model = BrepModel::new();
        let box_solid = box_model.make_box([0.0, 0.0, 0.0], [3.0, 3.0, 3.0])?;
        let mut sph_model = BrepModel::new();
        let sph_solid = sph_model.make_sphere(1.8)?;

        let v_a = box_model.check_manifold_and_euler(box_solid)?.volume;
        let v_b = sph_model.check_manifold_and_euler(sph_solid)?.volume;

        let (u_model, _) = boolean_solids(
            &box_model,
            box_solid,
            &sph_model,
            sph_solid,
            BooleanOp::Union,
        )?;
        let (i_model, _) = boolean_solids(
            &box_model,
            box_solid,
            &sph_model,
            sph_solid,
            BooleanOp::Intersection,
        )?;
        let (d_model, _) = boolean_solids(
            &box_model,
            box_solid,
            &sph_model,
            sph_solid,
            BooleanOp::Difference,
        )?;

        assert_eq!(u_model.solids.len(), 1);
        assert_eq!(i_model.solids.len(), 1);
        assert_eq!(d_model.solids.len(), 1);

        let Some((su, _)) = u_model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing union solid".to_string()));
        };
        let Some((si, _)) = i_model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing inter solid".to_string()));
        };
        let Some((sd, _)) = d_model.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing diff solid".to_string()));
        };

        let rep_u = u_model.check_manifold_and_euler(su)?;
        let rep_i = i_model.check_manifold_and_euler(si)?;
        let rep_d = d_model.check_manifold_and_euler(sd)?;

        assert_eq!(rep_u.euler_characteristic, 2);
        assert_eq!(rep_i.euler_characteristic, 2);
        assert_eq!(rep_d.euler_characteristic, 2);
        assert!((rep_u.volume + rep_i.volume - (v_a + v_b)).abs() < 1e-6);
        assert!((rep_d.volume - (v_a - rep_i.volume)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn boolean_repeated_runs_bit_identical_mass_props_and_ordering() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [10.0, 6.0, 2.0])?;
        let mut mb = BrepModel::new();
        let sb = mb.make_box([2.0, 2.0, 1.0], [6.0, 2.0, 3.0])?;
        let mut mc = BrepModel::new();
        let sc = mc.make_box([4.0, -1.0, -1.0], [2.0, 8.0, 5.0])?;

        for op in [
            BooleanOp::Union,
            BooleanOp::Difference,
            BooleanOp::Intersection,
        ] {
            let mut baseline: Option<DeterminismSnapshot> = None;
            for _ in 0..8 {
                let (m1, _) = boolean_solids(&ma, sa, &mb, sb, op)?;
                let s1 = first_solid(&m1)?;
                let (m2, _) = boolean_solids(&m1, s1, &mc, sc, BooleanOp::Union)?;
                let s2 = first_solid(&m2)?;
                let snap = snapshot_model(&m2, s2)?;
                if let Some(ref base) = baseline {
                    assert_eq!(&snap, base);
                } else {
                    baseline = Some(snap);
                }
            }
        }

        let mut cyl_model = BrepModel::new();
        let cyl_solid = cyl_model.make_cylinder([5.0, 3.0, -1.0], [0.0, 0.0, 1.0], 1.25, 4.0)?;
        let mut curved_baseline: Option<DeterminismSnapshot> = None;
        for _ in 0..5 {
            let (diff_model, _) =
                boolean_solids(&ma, sa, &cyl_model, cyl_solid, BooleanOp::Difference)?;
            let sid = first_solid(&diff_model)?;
            let snap = snapshot_model(&diff_model, sid)?;
            if let Some(ref base) = curved_baseline {
                assert_eq!(&snap, base);
            } else {
                curved_baseline = Some(snap);
            }
        }

        Ok(())
    }

    #[test]
    fn boolean_centered_boss_and_linear_pattern_bosses_on_plate() -> Result<(), BrepError> {
        // 1. Plate with centered boss merged onto top face (creates inner loop covering midpoint),
        // followed by a second boss merged onto the same plate face.
        let mut acc_model = BrepModel::new();
        let mut acc_solid = acc_model.make_box([-10.0, -5.0, 0.0], [20.0, 10.0, 2.0])?;

        let mut boss_center_model = BrepModel::new();
        let boss_center = boss_center_model.make_box([-1.0, -1.0, 2.0], [2.0, 2.0, 3.0])?;
        (acc_model, _) = boolean_solids(
            &acc_model,
            acc_solid,
            &boss_center_model,
            boss_center,
            BooleanOp::Union,
        )?;
        acc_solid = first_solid(&acc_model)?;

        let mut boss_side_model = BrepModel::new();
        let boss_side = boss_side_model.make_box([4.0, -1.0, 2.0], [2.0, 2.0, 3.0])?;
        (acc_model, _) = boolean_solids(
            &acc_model,
            acc_solid,
            &boss_side_model,
            boss_side,
            BooleanOp::Union,
        )?;
        acc_solid = first_solid(&acc_model)?;

        assert_eq!(acc_model.solids.len(), 1);
        let rep_two = acc_model.check_manifold_and_euler(acc_solid)?;
        assert_eq!(rep_two.genus, 0);
        assert_eq!(rep_two.euler_characteristic, 2);
        assert_eq!(rep_two.inner_loops, 2);
        assert_eq!(rep_two.faces, 16);
        assert_eq!(rep_two.vertices, 24);
        assert_eq!(rep_two.edges, 36);
        assert!((rep_two.volume - 424.0).abs() < 1e-12);
        let mp_two = acc_model.mass_properties(acc_solid, 1.0)?;
        assert!((mp_two.volume - 424.0).abs() < 1e-12);

        // 2. Linear pattern of 5 bosses crossing the plate midpoint (x = -6, -3, 0, 3, 6).
        let mut pat_model = BrepModel::new();
        let mut pat_solid = pat_model.make_box([-10.0, -5.0, 0.0], [20.0, 10.0, 2.0])?;
        for xc in [-6.0, -3.0, 0.0, 3.0, 6.0] {
            let mut boss_m = BrepModel::new();
            let boss_s = boss_m.make_box([xc - 1.0, -1.0, 1.0], [2.0, 2.0, 4.0])?;
            (pat_model, _) =
                boolean_solids(&pat_model, pat_solid, &boss_m, boss_s, BooleanOp::Union)?;
            pat_solid = first_solid(&pat_model)?;
        }

        assert_eq!(pat_model.solids.len(), 1);
        let rep_pat = pat_model.check_manifold_and_euler(pat_solid)?;
        assert_eq!(rep_pat.genus, 0);
        assert_eq!(rep_pat.euler_characteristic, 2);
        assert_eq!(rep_pat.inner_loops, 5);
        assert_eq!(rep_pat.faces, 31);
        assert_eq!(rep_pat.vertices, 48);
        assert_eq!(rep_pat.edges, 72);
        assert!((rep_pat.volume - 460.0).abs() < 1e-12);
        let mp_pat = pat_model.mass_properties(pat_solid, 1.0)?;
        assert!((mp_pat.volume - 460.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn boolean_sub_ulp_exact_vertex_edge_guard() -> Result<(), BrepError> {
        let mut ma = BrepModel::new();
        let sa = ma.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;

        let mut mb = BrepModel::new();
        let sb = mb.make_box([0.0, 0.25, 0.0], [1.0, 0.5, 1.0])?;

        // Shift the +X face of solid B by 1e-17 (sub-ULP at x = 1.0 so f64 rounds to 1.0).
        let x_shift = ExactRational::one()
            + ExactRational::new(ExactInt::one(), ExactInt::from_i64(100_000_000_000_000_000))?;
        for (_, v) in mb.vertices.iter_mut() {
            if let Some(ex) = &mut v.exact
                && ex[0] == ExactRational::one()
            {
                ex[0] = x_shift.clone();
                v.point[0] = x_shift.to_f64_nearest();
            }
        }
        for (_, f) in mb.faces.iter_mut() {
            if let Some(ep) = &mut f.exact_plane
                && ep.normal[0].signum() > 0
                && ep.normal[1].is_zero()
                && ep.normal[2].is_zero()
            {
                *ep = ExactPlane::from_point_normal(
                    &[
                        x_shift.clone(),
                        ExactRational::zero(),
                        ExactRational::zero(),
                    ],
                    &ep.normal,
                )?;
            }
        }

        let (u_model, _) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        assert_eq!(u_model.solids.len(), 1);
        let sid = first_solid(&u_model)?;
        let rep = u_model.check_manifold_and_euler(sid)?;
        assert_eq!(rep.genus, 0);
        assert_eq!(rep.euler_characteristic, 2);

        let mut has_sub_ulp_edge = false;
        for (_, e) in u_model.edges.iter() {
            let p0 = u_model.vertex_point(e.start)?;
            let p1 = u_model.vertex_point(e.end)?;
            if e.start != e.end && norm3(sub3(p1, p0)) <= 1e-15 && e.t_range.1 > 0.0 {
                has_sub_ulp_edge = true;
                break;
            }
        }
        assert!(has_sub_ulp_edge);
        Ok(())
    }

    fn make_curved_coons_nurbs_block(
        origin: [f64; 3],
        size: [f64; 3],
        dome_height: f64,
    ) -> Result<(BrepModel, SolidId), BrepError> {
        use cadr_nurbs::NurbsCurve;

        use crate::knit::{boundary_surface, knit_faces};
        use crate::sewing::SewConfig;

        let [ox, oy, oz] = origin;
        let [lx, ly, lz] = size;

        let line_nurbs = |a: [f64; 3], b: [f64; 3]| -> Result<NurbsCurve, BrepError> {
            Ok(NurbsCurve::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[a, b],
                &[1.0, 1.0],
            )?)
        };
        let cubic_arch = |p0: [f64; 3], p1: [f64; 3], lift: f64| -> Result<NurbsCurve, BrepError> {
            let c1 = [
                p0[0] + (p1[0] - p0[0]) / 3.0,
                p0[1] + (p1[1] - p0[1]) / 3.0,
                p0[2] + (p1[2] - p0[2]) / 3.0 + lift,
            ];
            let c2 = [
                p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0,
                p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0,
                p0[2] + 2.0 * (p1[2] - p0[2]) / 3.0 + lift,
            ];
            Ok(NurbsCurve::from_cartesian_weights(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                &[p0, c1, c2, p1],
                &[1.0, 1.0, 1.0, 1.0],
            )?)
        };

        let b00 = [ox, oy, oz];
        let b10 = [ox + lx, oy, oz];
        let b11 = [ox + lx, oy + ly, oz];
        let b01 = [ox, oy + ly, oz];

        let t00 = [ox, oy, oz + lz];
        let t10 = [ox + lx, oy, oz + lz];
        let t11 = [ox + lx, oy + ly, oz + lz];
        let t01 = [ox, oy + ly, oz + lz];

        let top_front = cubic_arch(t00, t10, dome_height)?;
        let top_right = cubic_arch(t10, t11, dome_height)?;
        let top_back = cubic_arch(t11, t01, dome_height)?;
        let top_left = cubic_arch(t01, t00, dome_height)?;

        let mut model = BrepModel::new();
        let f_bot = boundary_surface(
            &mut model,
            &[
                line_nurbs(b00, b01)?,
                line_nurbs(b01, b11)?,
                line_nurbs(b11, b10)?,
                line_nurbs(b10, b00)?,
            ],
        )?;
        let f_front = boundary_surface(
            &mut model,
            &[
                line_nurbs(b00, b10)?,
                line_nurbs(b10, t10)?,
                top_front.reverse(),
                line_nurbs(t00, b00)?,
            ],
        )?;
        let f_right = boundary_surface(
            &mut model,
            &[
                line_nurbs(b10, b11)?,
                line_nurbs(b11, t11)?,
                top_right.reverse(),
                line_nurbs(t10, b10)?,
            ],
        )?;
        let f_back = boundary_surface(
            &mut model,
            &[
                line_nurbs(b11, b01)?,
                line_nurbs(b01, t01)?,
                top_back.reverse(),
                line_nurbs(t11, b11)?,
            ],
        )?;
        let f_left = boundary_surface(
            &mut model,
            &[
                line_nurbs(b01, b00)?,
                line_nurbs(b00, t00)?,
                top_left.reverse(),
                line_nurbs(t01, b01)?,
            ],
        )?;

        let report = knit_faces(
            &mut model,
            &[f_bot, f_front, f_right, f_back, f_left],
            &SewConfig::default(),
            true,
        )?;
        let solid = *report.solids.first().ok_or_else(|| {
            BrepError::DegenerateTopology("expected closed Coons-capped NURBS solid".to_string())
        })?;
        Ok((model, solid))
    }

    #[test]
    fn nurbs_nurbs_boolean_inclusion_exclusion_and_history() -> Result<(), BrepError> {
        let (ma, sa) = make_curved_coons_nurbs_block([0.0, 0.0, 0.0], [2.0, 2.0, 1.8], 0.45)?;
        let (mb, sb) = make_curved_coons_nurbs_block([0.85, 0.65, 0.25], [2.0, 2.0, 1.8], 0.55)?;

        let rep_a = ma.check_manifold_and_euler(sa)?;
        let rep_b = mb.check_manifold_and_euler(sb)?;
        let v_a = rep_a.volume;
        let v_b = rep_b.volume;

        let (mu, hu) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Union)?;
        let (mi, hi) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;
        let (md, hd) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Difference)?;

        let su = first_solid(&mu)?;
        let si = first_solid(&mi)?;
        let sd = first_solid(&md)?;

        let rep_u = mu.check_manifold_and_euler(su)?;
        let rep_i = mi.check_manifold_and_euler(si)?;
        let rep_d = md.check_manifold_and_euler(sd)?;

        assert_eq!(rep_u.genus, 0);
        assert_eq!(rep_i.genus, 0);
        assert_eq!(rep_d.genus, 0);
        assert_eq!(rep_u.euler_characteristic, 2);
        assert_eq!(rep_i.euler_characteristic, 2);
        assert_eq!(rep_d.euler_characteristic, 2);

        let ie_rel = (rep_u.volume + rep_i.volume - (v_a + v_b)).abs() / (v_a + v_b);
        assert!(
            ie_rel < 1e-5,
            "NURBS inclusion-exclusion rel err {ie_rel:.3e} (Vu={}, Vi={}, Va={v_a}, Vb={v_b})",
            rep_u.volume,
            rep_i.volume
        );
        let diff_rel = (rep_d.volume - (v_a - rep_i.volume)).abs() / v_a;
        assert!(
            diff_rel < 1e-5,
            "NURBS difference conservation rel err {diff_rel:.3e}"
        );

        assert!(!hu.faces.is_empty());
        assert!(!hi.faces.is_empty());
        assert!(!hd.faces.is_empty());
        Ok(())
    }

    #[test]
    fn nurbs_nurbs_through_cut_genus_one_and_volume() -> Result<(), BrepError> {
        use cadr_nurbs::NurbsCurve;

        use crate::sweep::{EndCondition, NurbsLoftSpec, loft_nurbs_solid};

        let (ma, sa) = make_curved_coons_nurbs_block([0.0, 0.0, 0.0], [3.0, 3.0, 2.0], 0.5)?;
        let rep_a = ma.check_manifold_and_euler(sa)?;

        // Build a NURBS lofted cylinder tube piercing cleanly through the NURBS dome block.
        let r = 0.55;
        let sec0 = NurbsCurve::circle_arc(
            [1.5, 1.5, -0.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            std::f64::consts::TAU,
        )?;
        let sec1 = NurbsCurve::circle_arc(
            [1.5, 1.5, 3.2],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            std::f64::consts::TAU,
        )?;
        let mut mb = BrepModel::new();
        let (sb, _) = loft_nurbs_solid(
            &mut mb,
            &NurbsLoftSpec {
                sections: vec![sec0, sec1],
                start_condition: EndCondition::Free,
                end_condition: EndCondition::Free,
                guides: Vec::new(),
            },
        )?;
        let _ = mb.check_manifold_and_euler(sb)?;

        let (md, hd) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Difference)?;
        let (mi, hi) = boolean_solids(&ma, sa, &mb, sb, BooleanOp::Intersection)?;

        let sd = first_solid(&md)?;
        let si = first_solid(&mi)?;
        let rep_d = md.check_manifold_and_euler(sd)?;
        let rep_i = mi.check_manifold_and_euler(si)?;

        assert_eq!(rep_d.genus, 1);
        assert_eq!(rep_d.euler_characteristic, 0);
        assert_eq!(rep_i.genus, 0);
        assert_eq!(rep_i.euler_characteristic, 2);

        let mp_a = ma.mass_properties(sa, 1.0)?;
        let mp_d = md.mass_properties(sd, 1.0)?;
        let mp_i = mi.mass_properties(si, 1.0)?;
        let cons_rel = (mp_d.volume + mp_i.volume - mp_a.volume).abs() / mp_a.volume;
        assert!(
            cons_rel < 1e-5,
            "NURBS through-cut conservation rel err {cons_rel:.3e} (mp: Vd={}, Vi={}, Va={}; topo: Vd={}, Vi={}, Va={})",
            mp_d.volume,
            mp_i.volume,
            mp_a.volume,
            rep_d.volume,
            rep_i.volume,
            rep_a.volume
        );
        assert!(!hd.faces.is_empty());
        assert!(!hi.faces.is_empty());
        Ok(())
    }

    #[test]
    fn boolean_revolved_hub_backplate_subtract_keyed_bore() -> Result<(), BrepError> {
        use std::f64::consts::{FRAC_PI_2, PI, TAU};

        use crate::continuity::{ContinuityConfig, measure_surface_continuity};
        use crate::generators::{
            ExtrudeConfig, Profile2d, ProfileLoop2d, ProfileSegment2d, RevolveConfig,
            extrude_profile, revolve_profile,
        };
        use crate::history::OriginFeature;

        let r_od = 70.0_f64;
        let r_hub = 24.0_f64;
        let t_plate = 10.0_f64;
        let h_total = 30.0_f64;

        let hub_loop = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [r_od, 0.0],
            },
            ProfileSegment2d::Line {
                start: [r_od, 0.0],
                end: [r_od, t_plate],
            },
            ProfileSegment2d::Line {
                start: [r_od, t_plate],
                end: [r_hub, t_plate],
            },
            ProfileSegment2d::Line {
                start: [r_hub, t_plate],
                end: [r_hub, h_total],
            },
            ProfileSegment2d::Line {
                start: [r_hub, h_total],
                end: [0.0, h_total],
            },
            ProfileSegment2d::Line {
                start: [0.0, h_total],
                end: [0.0, 0.0],
            },
        ])?;
        let hub_prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            hub_loop,
            Vec::new(),
        )?;
        let mut hub_model = BrepModel::new();
        let (hub_solid, _) = revolve_profile(
            &mut hub_model,
            &hub_prof,
            RevolveConfig::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                TAU,
                OriginFeature::new(100, 0),
            ),
        )?;
        let _ = hub_model.check_manifold_and_euler(hub_solid)?;

        // Keyed bore: r = 12 mm, keyway 8 x 3.3 mm (2 circular arcs + 3 keyway lines).
        let r_bore = 12.0_f64;
        let kw_half_w = 4.0_f64;
        let kw_depth = 3.3_f64;
        let y_chord = (r_bore * r_bore - kw_half_w * kw_half_w).sqrt();
        let y_top = r_bore + kw_depth;
        let theta_r = y_chord.atan2(kw_half_w);
        let theta_l = PI - theta_r;
        let arc_sweep = FRAC_PI_2 + theta_r;

        let bore_loop = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [kw_half_w, y_chord],
                end: [kw_half_w, y_top],
            },
            ProfileSegment2d::Line {
                start: [kw_half_w, y_top],
                end: [-kw_half_w, y_top],
            },
            ProfileSegment2d::Line {
                start: [-kw_half_w, y_top],
                end: [-kw_half_w, y_chord],
            },
            ProfileSegment2d::Arc {
                center: [0.0, 0.0],
                radius: r_bore,
                start_angle: theta_l,
                sweep: arc_sweep,
            },
            ProfileSegment2d::Arc {
                center: [0.0, 0.0],
                radius: r_bore,
                start_angle: -FRAC_PI_2,
                sweep: arc_sweep,
            },
        ])?;
        let bore_prof = Profile2d::new(
            [0.0, 0.0, -5.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            bore_loop,
            Vec::new(),
        )?;
        let mut bore_model = BrepModel::new();
        let (bore_solid, _) = extrude_profile(
            &mut bore_model,
            &bore_prof,
            ExtrudeConfig::new(40.0, false, OriginFeature::new(101, 0)),
        )?;
        let _ = bore_model.check_manifold_and_euler(bore_solid)?;

        let (out_model, _) = boolean_solids(
            &hub_model,
            hub_solid,
            &bore_model,
            bore_solid,
            BooleanOp::Difference,
        )?;
        assert_eq!(out_model.solids.len(), 1);
        let out_solid = first_solid(&out_model)?;
        let rep = out_model.check_manifold_and_euler(out_solid)?;
        assert_eq!(rep.genus, 1);
        assert_eq!(rep.euler_characteristic, 0);
        assert_eq!(rep.inner_loops, 3);

        let shell_id = out_model
            .solids
            .get(out_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing output solid".to_string()))?
            .outer_shell;
        let shell_faces = &out_model
            .shells
            .get(shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing output shell".to_string()))?
            .faces;
        let cont_cfg = ContinuityConfig::default();
        let cont = measure_surface_continuity(&out_model, shell_faces, &cont_cfg)?;
        assert_eq!(cont.open_edge_count, 0);

        let v_hub_plate = PI * r_od * r_od * t_plate + PI * r_hub * r_hub * (h_total - t_plate);
        let alpha = 2.0 * (kw_half_w / r_bore).asin();
        let a_bore = PI * r_bore * r_bore - 0.5 * r_bore * r_bore * alpha + 2.0 * kw_half_w * y_top
            - kw_half_w * y_chord;
        let expected_vol = v_hub_plate - a_bore * h_total;
        let rel_err = (rep.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 1e-6,
            "volume rel_err={rel_err:.3e} (got {}, expected {expected_vol})",
            rep.volume
        );
        let mp = out_model.mass_properties(out_solid, 1.0)?;
        let mp_rel_err = (mp.volume - expected_vol).abs() / expected_vol;
        assert!(
            mp_rel_err < 1e-6,
            "mass_properties volume rel_err={mp_rel_err:.3e} (got {}, expected {expected_vol})",
            mp.volume
        );
        Ok(())
    }
}
