//! Exact planar Constructive Solid Geometry (CSG) Booleans using rational arithmetic.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};

use cadr_predicates::{ExactInt, ExactPlane, ExactRational, intersect_line_plane_exact};

use crate::arena::{EdgeId, FaceId, LoopId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature, TopoTag,
};
use crate::surface::{Curve, Surface, SurfaceKind, dot3, norm3, sub3};
use crate::topology::{
    BrepModel, Edge, Face, Shell, Solid, cross3_rat, in_bbox_2d_rat, orient2d_rat,
    signed_twice_area_2d_exact, sub3_rat,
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

/// Computes an exact Boolean operation (`Union`, `Difference`, or `Intersection`) between two
/// closed planar B-Rep solids, returning the resulting [`BrepModel`] and [`EvolutionHistory`].
pub fn boolean_solids(
    model_a: &BrepModel,
    solid_a: SolidId,
    model_b: &BrepModel,
    solid_b: SolidId,
    op: BooleanOp,
) -> Result<(BrepModel, EvolutionHistory), BrepError> {
    let _ = model_a.check_manifold_and_euler(solid_a)?;
    let _ = model_b.check_manifold_and_euler(solid_b)?;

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
    let mut seen_edges = HashSet::new();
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
    seen_edges: &mut HashSet<EdgeId>,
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

    let mut dedup_set = HashSet::new();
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
    let mut vert_map: HashMap<ExactPoint2, usize> = HashMap::new();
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
            let bridge_set: HashSet<usize> = bridge_edges.into_iter().collect();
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
    loop {
        let mut deg = vec![0usize; num_verts];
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
            1 => {
                let sample = find_interior_point_2d(&pts, &[])?;
                if classify_point_in_polygon(&sample, face_outer, face_inners)
                    == PointInPoly::Inside
                {
                    ccw_cycles.push((pts, ta));
                }
            }
            -1 => cw_cycles.push((pts, -ta)),
            _ => {}
        }
    }

    nest_cw_holes(ccw_cycles, cw_cycles)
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

    let mut vert_map: HashMap<ExactPoint2, usize> = HashMap::new();
    let mut verts: Vec<ExactPoint2> = Vec::new();
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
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
    vert_map: &mut HashMap<ExactPoint2, usize>,
    verts: &mut Vec<ExactPoint2>,
    counts: &mut HashMap<(usize, usize), usize>,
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
        if xs.len() >= 2 && xs[0] < xs[1] {
            let x_mid = &(&xs[0] + &xs[1]) * &half;
            return Ok([x_mid, y_mid]);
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
    let mut all_verts_set: HashSet<ExactPoint3> = HashSet::new();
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
    all_verts.sort_by(|a, b| a[0].cmp(&b[0]));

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
    let mut vert_map: HashMap<ExactPoint3, VertexId> = HashMap::new();
    let mut edge_map: HashMap<(VertexId, VertexId), EdgeId> = HashMap::new();
    let mut edge_records: Vec<(EdgeId, ExactPoint3, ExactPoint3)> = Vec::new();

    let placeholder_shell = model.shells.insert(Shell {
        solid: SolidId::new(0, 0),
        faces: Vec::new(),
    });

    let mut face_ids = Vec::with_capacity(surviving.len());
    let mut edge_to_faces: HashMap<EdgeId, Vec<usize>> = HashMap::new();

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
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); surviving.len()];
    for f_list in edge_to_faces.values() {
        for &fa in f_list {
            for &fb in f_list {
                if fa != fb {
                    adj[fa].push(fb);
                }
            }
        }
    }

    let mut visited = vec![false; surviving.len()];
    let mut components: Vec<Vec<usize>> = Vec::new();
    for start in 0..surviving.len() {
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

        if vol > 0.0 {
            let solid_id = model.solids.insert(Solid {
                outer_shell: ShellId::new(0, 0),
                inner_shells: Vec::new(),
            });
            let sh_id = model.shells.insert(Shell {
                solid: solid_id,
                faces: Vec::new(),
            });
            if let Some(s) = model.solids.get_mut(solid_id) {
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
            positive_solids.push((solid_id, vol));
        } else {
            let sh_id = model.shells.insert(Shell {
                solid: SolidId::new(0, 0),
                faces: Vec::new(),
            });
            for &fid in &comp_faces {
                if let Some(f) = model.faces.get_mut(fid) {
                    f.shell = sh_id;
                }
            }
            if let Some(sh) = model.shells.get_mut(sh_id) {
                sh.faces = comp_faces;
            }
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

fn get_or_insert_model_vertex(
    model: &mut BrepModel,
    vert_map: &mut HashMap<ExactPoint3, VertexId>,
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
    vert_map: &mut HashMap<ExactPoint3, VertexId>,
    edge_map: &mut HashMap<(VertexId, VertexId), EdgeId>,
    edge_records: &mut Vec<(EdgeId, ExactPoint3, ExactPoint3)>,
    edge_to_faces: &mut HashMap<EdgeId, Vec<usize>>,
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
            let dir = sub3(pe_f64, ps_f64);
            let eid = model.edges.insert(Edge {
                start: key.0,
                end: key.1,
                curve: Curve::line(ps_f64, dir)?,
                t_range: (0.0, norm3(dir)),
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
    let mut face_results: HashMap<(u32, FaceId), (EvolutionKind, Vec<FaceId>)> = HashMap::new();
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

    let mut matched_out_edges: HashSet<EdgeId> = HashSet::new();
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
                });
            } else {
                history.push_edge(EdgeEvolution {
                    source: ie.tag,
                    kind: src_kind,
                    results,
                });
            }
        }
    }

    // Track newly generated intersection edges not derived from any existing edge.
    let mut generated_by_face: HashMap<TopoTag, Vec<EdgeId>> = HashMap::new();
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
        });
    }
}

fn get_or_insert_vert(
    pt: &ExactPoint2,
    map: &mut HashMap<ExactPoint2, usize>,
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

#[cfg(test)]
mod tests {
    use super::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::history::{EvolutionKind, TopoTag};
    use crate::topology::BrepModel;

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
}
