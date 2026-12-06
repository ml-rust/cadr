//! Boundary surface filling and open-sheet knitting into closed manifold B-Rep solids.

use std::collections::{BTreeMap, BTreeSet};

use cadr_nurbs::{NurbsCurve, NurbsSurface};

use crate::arena::{EdgeId, FaceId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::sewing::{SewConfig, SewReport, sew_faces};
use crate::surface::{Curve, Curve2d, Surface, add3, cross3, norm3, scale3, sub3};
use crate::tolerant::DEFAULT_SEWING_MAX_TOL;
use crate::topology::BrepModel;

const PARAM_TOL: f64 = 1e-12;

/// Specification for constructing a boundary-fill NURBS face over 2, 3, or 4 closed-loop curves.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryFillSpec {
    /// Boundary curves forming a closed loop (2, 3, or 4 curves).
    pub curves: Vec<NurbsCurve>,
    /// Maximum endpoint gap allowed while chaining boundary curves into a closed loop.
    pub tolerance: f64,
}

impl BoundaryFillSpec {
    /// Creates a boundary-fill specification using [`DEFAULT_SEWING_MAX_TOL`].
    pub fn new(curves: Vec<NurbsCurve>) -> Self {
        Self {
            curves,
            tolerance: DEFAULT_SEWING_MAX_TOL,
        }
    }
}

/// Summary report produced by [`knit_faces`].
#[derive(Debug, Clone, PartialEq)]
pub struct KnitReport {
    /// Closed manifold solids produced by knitting.
    pub solids: Vec<SolidId>,
    /// Open or unclosed shells remaining after knitting.
    pub open_shells: Vec<ShellId>,
    /// Newly created boundary-fill faces inserted to close 2-, 3-, or 4-edge holes.
    pub filled_faces: Vec<FaceId>,
    /// Remaining free (radial degree 1) boundary edges after knitting.
    pub free_edges: Vec<EdgeId>,
    /// Remaining non-manifold (radial degree > 2) edges after knitting.
    pub non_manifold_edges: Vec<EdgeId>,
    /// Sewing report from the final sewing pass.
    pub sew_report: SewReport,
}

/// Constructs a single `Surface::Nurbs` face spanning a closed loop of 2, 3, or 4 [`NurbsCurve`]s
/// via exact Coons/Gordon blending and inserts it into `model`.
pub fn boundary_surface(model: &mut BrepModel, curves: &[NurbsCurve]) -> Result<FaceId, BrepError> {
    boundary_surface_with_spec(model, &BoundaryFillSpec::new(curves.to_vec()))
}

/// Constructs a boundary-fill NURBS face using an explicit [`BoundaryFillSpec`].
pub fn boundary_surface_with_spec(
    model: &mut BrepModel,
    spec: &BoundaryFillSpec,
) -> Result<FaceId, BrepError> {
    let n = spec.curves.len();
    if !(2..=4).contains(&n) {
        return Err(BrepError::DegenerateTopology(format!(
            "boundary_surface requires 2, 3, or 4 boundary curves, got {n}"
        )));
    }
    if !spec.tolerance.is_finite() || spec.tolerance <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "boundary_surface tolerance must be positive and finite, got {}",
            spec.tolerance
        )));
    }

    let ordered = chain_closed_curves(&spec.curves, spec.tolerance)?;
    let (_, shell_id) = model.create_solid_shell();

    match ordered.len() {
        4 => build_quad_coons_face(model, shell_id, &ordered),
        3 => build_tri_coons_face(model, shell_id, &ordered),
        2 => build_bi_coons_face(model, shell_id, &ordered),
        other => Err(BrepError::DegenerateTopology(format!(
            "unexpected boundary curve count {other}"
        ))),
    }
}

/// Sews open NURBS and analytic `faces`, optionally fills remaining 2-, 3-, or 4-edge closed
/// boundary loops with [`boundary_surface`], and re-sews into closed [`SolidId`]s or open
/// [`ShellId`]s.
pub fn knit_faces(
    model: &mut BrepModel,
    faces: &[FaceId],
    config: &SewConfig,
    fill_holes: bool,
) -> Result<KnitReport, BrepError> {
    let mut report = sew_faces(model, faces, config)?;
    let mut filled_faces = Vec::new();

    if fill_holes && !report.free_edges.is_empty() {
        let loops = extract_free_edge_loops(model, &report.free_edges)?;
        for edge_loop in loops {
            if !(2..=4).contains(&edge_loop.len()) {
                continue;
            }
            let mut curves = Vec::with_capacity(edge_loop.len());
            for &(eid, forward) in &edge_loop {
                let mut c = edge_to_nurbs_curve(model, eid)?;
                if !forward {
                    c = c.reverse();
                }
                curves.push(c);
            }
            let spec = BoundaryFillSpec {
                curves,
                tolerance: config.max_tolerance.max(DEFAULT_SEWING_MAX_TOL),
            };
            let fill_fid = boundary_surface_with_spec(model, &spec)?;
            filled_faces.push(fill_fid);
        }

        if !filled_faces.is_empty() {
            let mut all_faces: Vec<FaceId> = Vec::with_capacity(faces.len() + filled_faces.len());
            let mut seen = BTreeSet::new();
            for &fid in faces.iter().chain(filled_faces.iter()) {
                if model.faces.contains(fid) && seen.insert(fid) {
                    all_faces.push(fid);
                }
            }
            report = sew_faces(model, &all_faces, config)?;
        }
    }

    Ok(KnitReport {
        solids: report.solids.clone(),
        open_shells: report.open_shells.clone(),
        filled_faces,
        free_edges: report.free_edges.clone(),
        non_manifold_edges: report.non_manifold_edges.clone(),
        sew_report: report,
    })
}

fn chain_closed_curves(curves: &[NurbsCurve], tol: f64) -> Result<Vec<NurbsCurve>, BrepError> {
    let n = curves.len();
    let mut used = vec![false; n];
    let mut ordered = Vec::with_capacity(n);

    // Start with curve 0 in its given orientation.
    used[0] = true;
    ordered.push(curves[0].clone());

    for _ in 1..n {
        let prev = &ordered[ordered.len() - 1];
        let (_, prev_u1) = prev.domain();
        let target = prev.eval(prev_u1)?;

        let mut best: Option<(usize, bool, f64)> = None;
        for (idx, cand) in curves.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let (u0, u1) = cand.domain();
            let d_start = norm3(sub3(cand.eval(u0)?, target));
            let d_end = norm3(sub3(cand.eval(u1)?, target));
            let (rev, dist) = if d_start <= d_end {
                (false, d_start)
            } else {
                (true, d_end)
            };
            if best.is_none_or(|(_, _, b_dist)| dist < b_dist) {
                best = Some((idx, rev, dist));
            }
        }

        let Some((next_idx, rev, dist)) = best else {
            return Err(BrepError::DegenerateTopology(
                "failed to chain boundary curves".to_string(),
            ));
        };
        if dist > tol {
            return Err(BrepError::DegenerateTopology(format!(
                "boundary curve chain gap {dist} exceeds tolerance {tol}"
            )));
        }
        used[next_idx] = true;
        let next_curve = if rev {
            curves[next_idx].reverse()
        } else {
            curves[next_idx].clone()
        };
        ordered.push(next_curve);
    }

    // Check loop closure between last curve end and first curve start.
    let first_start = ordered[0].eval(ordered[0].domain().0)?;
    let last_end = ordered[n - 1].eval(ordered[n - 1].domain().1)?;
    let close_gap = norm3(sub3(last_end, first_start));
    if close_gap > tol {
        return Err(BrepError::DegenerateTopology(format!(
            "boundary curves do not form a closed loop (closing gap {close_gap} > {tol})"
        )));
    }

    Ok(ordered)
}

fn build_quad_coons_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    ordered: &[NurbsCurve],
) -> Result<FaceId, BrepError> {
    let u0 = &ordered[0];
    let v1 = &ordered[1];
    let u1 = ordered[2].reverse();
    let v0 = ordered[3].reverse();
    let surf = NurbsSurface::coons_patch(u0, &u1, &v0, v1)?;

    let (su0, su1) = surf.domain_u();
    let (sv0, sv1) = surf.domain_v();
    let du = su1 - su0;
    let dv = sv1 - sv0;

    let v_00 = model.add_vertex(surf.eval(su0, sv0)?)?;
    let v_10 = model.add_vertex(surf.eval(su1, sv0)?)?;
    let v_11 = model.add_vertex(surf.eval(su1, sv1)?)?;
    let v_01 = model.add_vertex(surf.eval(su0, sv1)?)?;

    let e0 = model.add_edge(v_00, v_10, Curve::Nurbs(surf.isocurve_v(sv0)?), (su0, su1));
    let e1 = model.add_edge(v_10, v_11, Curve::Nurbs(surf.isocurve_u(su1)?), (sv0, sv1));
    let e2 = model.add_edge(v_01, v_11, Curve::Nurbs(surf.isocurve_v(sv1)?), (su0, su1));
    let e3 = model.add_edge(v_00, v_01, Curve::Nurbs(surf.isocurve_u(su0)?), (sv0, sv1));

    model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        true,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [su0, sv0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                true,
                Some(Curve2d::Line {
                    origin: [su1, sv0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e2,
                false,
                Some(Curve2d::Line {
                    origin: [su0, sv1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e3,
                false,
                Some(Curve2d::Line {
                    origin: [su0, sv0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )
}

fn build_tri_coons_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    ordered: &[NurbsCurve],
) -> Result<FaceId, BrepError> {
    let u0 = &ordered[0];
    let v1 = &ordered[1];
    let v0 = ordered[2].reverse();
    let apex = v1.eval(v1.domain().1)?;
    let u1 = constant_point_curve(apex)?;
    let surf = NurbsSurface::coons_patch(u0, &u1, &v0, v1)?;

    let (su0, su1) = surf.domain_u();
    let (sv0, sv1) = surf.domain_v();
    let du = su1 - su0;
    let dv = sv1 - sv0;

    let v_00 = model.add_vertex(surf.eval(su0, sv0)?)?;
    let v_10 = model.add_vertex(surf.eval(su1, sv0)?)?;
    let v_apex = model.add_vertex(apex)?;

    let e0 = model.add_edge(v_00, v_10, Curve::Nurbs(surf.isocurve_v(sv0)?), (su0, su1));
    let e1 = model.add_edge(
        v_10,
        v_apex,
        Curve::Nurbs(surf.isocurve_u(su1)?),
        (sv0, sv1),
    );
    let e2 = model.add_edge(
        v_00,
        v_apex,
        Curve::Nurbs(surf.isocurve_u(su0)?),
        (sv0, sv1),
    );

    model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        true,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [su0, sv0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                true,
                Some(Curve2d::Line {
                    origin: [su1, sv0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e2,
                false,
                Some(Curve2d::Line {
                    origin: [su0, sv0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )
}

fn build_bi_coons_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    ordered: &[NurbsCurve],
) -> Result<FaceId, BrepError> {
    let u0 = &ordered[0];
    let u1 = ordered[1].reverse();
    let p0 = u0.eval(u0.domain().0)?;
    let p1 = u0.eval(u0.domain().1)?;
    let v0 = constant_point_curve(p0)?;
    let v1 = constant_point_curve(p1)?;
    let surf = NurbsSurface::coons_patch(u0, &u1, &v0, &v1)?;

    let (su0, su1) = surf.domain_u();
    let (sv0, sv1) = surf.domain_v();
    let du = su1 - su0;

    let vert0 = model.add_vertex(p0)?;
    let vert1 = model.add_vertex(p1)?;
    let e0 = model.add_edge(
        vert0,
        vert1,
        Curve::Nurbs(surf.isocurve_v(sv0)?),
        (su0, su1),
    );
    let e1 = model.add_edge(
        vert0,
        vert1,
        Curve::Nurbs(surf.isocurve_v(sv1)?),
        (su0, su1),
    );

    model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        true,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [su0, sv0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                false,
                Some(Curve2d::Line {
                    origin: [su0, sv1],
                    dir: [du, 0.0],
                }),
            ),
        ],
        &[],
    )
}

fn constant_point_curve(p: [f64; 3]) -> Result<NurbsCurve, BrepError> {
    Ok(NurbsCurve::from_cartesian_weights(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        &[p, p],
        &[1.0, 1.0],
    )?)
}

fn extract_free_edge_loops(
    model: &BrepModel,
    free_edges: &[EdgeId],
) -> Result<Vec<Vec<(EdgeId, bool)>>, BrepError> {
    let mut adj: BTreeMap<VertexId, Vec<EdgeId>> = BTreeMap::new();
    for &eid in free_edges {
        let edge = model.edges.get(eid).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing free edge {eid:?} in knit_faces"))
        })?;
        adj.entry(edge.start).or_default().push(eid);
        if edge.end != edge.start {
            adj.entry(edge.end).or_default().push(eid);
        }
    }

    let mut visited: BTreeSet<EdgeId> = BTreeSet::new();
    let mut loops = Vec::new();

    for &start_edge in free_edges {
        if visited.contains(&start_edge) {
            continue;
        }
        let Some(first) = model.edges.get(start_edge) else {
            continue;
        };
        if first.start == first.end {
            visited.insert(start_edge);
            continue;
        }

        let start_v = first.start;
        let mut curr_v = first.end;
        let mut chain = vec![(start_edge, true)];
        visited.insert(start_edge);

        let mut closed = false;
        while curr_v != start_v {
            let Some(incident) = adj.get(&curr_v) else {
                break;
            };
            let next_edge = incident.iter().copied().find(|eid| !visited.contains(eid));
            let Some(neid) = next_edge else {
                break;
            };
            let Some(edge) = model.edges.get(neid) else {
                break;
            };
            visited.insert(neid);
            if edge.start == curr_v {
                chain.push((neid, true));
                curr_v = edge.end;
            } else {
                chain.push((neid, false));
                curr_v = edge.start;
            }
            if curr_v == start_v {
                closed = true;
                break;
            }
        }

        if closed {
            loops.push(chain);
        }
    }

    Ok(loops)
}

fn edge_to_nurbs_curve(model: &BrepModel, eid: EdgeId) -> Result<NurbsCurve, BrepError> {
    let edge = model.edges.get(eid).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing edge {eid:?} in edge_to_nurbs_curve"))
    })?;
    let (t0, t1) = edge.t_range;
    match &edge.curve {
        Curve::Line { origin, dir } => {
            let p0 = add3(*origin, scale3(*dir, t0));
            let p1 = add3(*origin, scale3(*dir, t1));
            Ok(NurbsCurve::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[p0, p1],
                &[1.0, 1.0],
            )?)
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let y_axis = cross3(*axis, *ref_dir);
            Ok(NurbsCurve::circle_arc(
                *center,
                *ref_dir,
                y_axis,
                *radius,
                t0,
                t1 - t0,
            )?)
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let unit_arc = NurbsCurve::circle_arc(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                t0,
                t1 - t0,
            )?;
            let mut ctrl = Vec::with_capacity(unit_arc.num_control_points());
            for &[wx, wy, _, w] in unit_arc.control_points() {
                let cx = wx / w;
                let cy = wy / w;
                let world = add3(
                    *center,
                    add3(
                        scale3(*major_dir, cx * major_radius),
                        scale3(minor_dir, cy * minor_radius),
                    ),
                );
                ctrl.push([world[0] * w, world[1] * w, world[2] * w, w]);
            }
            Ok(NurbsCurve::new(
                unit_arc.degree(),
                unit_arc.knots().to_vec(),
                ctrl,
            )?)
        }
        Curve::Nurbs(nc) => {
            let (d0, d1) = nc.domain();
            let mut sub = nc.clone();
            if t0 > d0 + PARAM_TOL {
                sub = sub.split(t0)?.1;
            }
            if t1 < d1 - PARAM_TOL {
                sub = sub.split(t1)?.0;
            }
            Ok(sub)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use cadr_nurbs::NurbsCurve;

    use super::{BoundaryFillSpec, boundary_surface, boundary_surface_with_spec, knit_faces};
    use crate::BrepError;
    use crate::sewing::SewConfig;
    use crate::topology::BrepModel;

    fn line_nurbs(a: [f64; 3], b: [f64; 3]) -> Result<NurbsCurve, BrepError> {
        Ok(NurbsCurve::from_cartesian_weights(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            &[a, b],
            &[1.0, 1.0],
        )?)
    }

    #[test]
    fn knit_faces_closes_open_5_face_box_into_manifold_solid() -> Result<(), BrepError> {
        // Build 5 separate faces of a 2 x 3 x 4 box (missing top face z = 4).
        let (lx, ly, lz) = (2.0, 3.0, 4.0);
        let p000 = [0.0, 0.0, 0.0];
        let p100 = [lx, 0.0, 0.0];
        let p110 = [lx, ly, 0.0];
        let p010 = [0.0, ly, 0.0];
        let p001 = [0.0, 0.0, lz];
        let p101 = [lx, 0.0, lz];
        let p111 = [lx, ly, lz];
        let p011 = [0.0, ly, lz];

        let mut model = BrepModel::new();
        let f_bot = boundary_surface(
            &mut model,
            &[
                line_nurbs(p000, p010)?,
                line_nurbs(p010, p110)?,
                line_nurbs(p110, p100)?,
                line_nurbs(p100, p000)?,
            ],
        )?;
        let f_front = boundary_surface(
            &mut model,
            &[
                line_nurbs(p000, p100)?,
                line_nurbs(p100, p101)?,
                line_nurbs(p101, p001)?,
                line_nurbs(p001, p000)?,
            ],
        )?;
        let f_right = boundary_surface(
            &mut model,
            &[
                line_nurbs(p100, p110)?,
                line_nurbs(p110, p111)?,
                line_nurbs(p111, p101)?,
                line_nurbs(p101, p100)?,
            ],
        )?;
        let f_back = boundary_surface(
            &mut model,
            &[
                line_nurbs(p110, p010)?,
                line_nurbs(p010, p011)?,
                line_nurbs(p011, p111)?,
                line_nurbs(p111, p110)?,
            ],
        )?;
        let f_left = boundary_surface(
            &mut model,
            &[
                line_nurbs(p010, p000)?,
                line_nurbs(p000, p001)?,
                line_nurbs(p001, p011)?,
                line_nurbs(p011, p010)?,
            ],
        )?;

        let report = knit_faces(
            &mut model,
            &[f_bot, f_front, f_right, f_back, f_left],
            &SewConfig::default(),
            true,
        )?;
        assert_eq!(report.filled_faces.len(), 1);
        assert!(report.free_edges.is_empty());
        assert!(report.non_manifold_edges.is_empty());
        assert_eq!(report.solids.len(), 1);
        assert!(report.open_shells.is_empty());

        let solid = report.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.euler_characteristic, 2);
        assert_eq!(topo.genus, 0);

        let props = model.mass_properties(solid, 1.0)?;
        let expected_vol = lx * ly * lz;
        assert!(
            (props.volume - expected_vol).abs() < 1e-10,
            "box volume got {}, expected {expected_vol}",
            props.volume
        );
        Ok(())
    }

    #[test]
    fn knit_faces_closes_curved_coons_capped_shell_with_exact_volume() -> Result<(), BrepError> {
        // 5-face open shell on [0, 1] x [0, 1] whose missing top face is bounded by
        // curved parabolic arcs z = 2 + x*(1 - x) + y*(1 - y) (bilinear-blended Coons patch).
        // Exact volume = integral_{[0,1]^2} (2 + x(1-x) + y(1-y)) dx dy = 2 + 1/6 + 1/6 = 7/3.
        let quad_arc =
            |p0: [f64; 3], pm: [f64; 3], p1: [f64; 3]| -> Result<NurbsCurve, BrepError> {
                // Quadratic Bezier passing through pm at t=0.5 has middle control point 2*pm - 0.5*(p0+p1).
                let c1 = [
                    2.0 * pm[0] - 0.5 * (p0[0] + p1[0]),
                    2.0 * pm[1] - 0.5 * (p0[1] + p1[1]),
                    2.0 * pm[2] - 0.5 * (p0[2] + p1[2]),
                ];
                Ok(NurbsCurve::from_cartesian_weights(
                    2,
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    &[p0, c1, p1],
                    &[1.0, 1.0, 1.0],
                )?)
            };

        let b00 = [0.0, 0.0, 0.0];
        let b10 = [1.0, 0.0, 0.0];
        let b11 = [1.0, 1.0, 0.0];
        let b01 = [0.0, 1.0, 0.0];

        let t00 = [0.0, 0.0, 2.0];
        let t10 = [1.0, 0.0, 2.0];
        let t11 = [1.0, 1.0, 2.0];
        let t01 = [0.0, 1.0, 2.0];

        let top_front = quad_arc(t00, [0.5, 0.0, 2.25], t10)?;
        let top_right = quad_arc(t10, [1.0, 0.5, 2.25], t11)?;
        let top_back = quad_arc(t11, [0.5, 1.0, 2.25], t01)?;
        let top_left = quad_arc(t01, [0.0, 0.5, 2.25], t00)?;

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
        assert_eq!(report.filled_faces.len(), 1);
        assert!(report.free_edges.is_empty());
        assert!(report.non_manifold_edges.is_empty());
        assert_eq!(report.solids.len(), 1);

        let solid = report.solids[0];
        let topo = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo.euler_characteristic, 2);
        assert_eq!(topo.genus, 0);

        let props = model.mass_properties(solid, 1.0)?;
        let expected_vol = 7.0 / 3.0;
        assert!(
            (props.volume - expected_vol).abs() < 1e-10,
            "curved shell volume got {}, expected {expected_vol}",
            props.volume
        );

        // Also test 2-curve and 3-curve boundary_surface directly.
        let tri_face = boundary_surface(
            &mut model,
            &[
                line_nurbs([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
                line_nurbs([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?,
                line_nurbs([0.0, 1.0, 0.0], [0.0, 0.0, 0.0])?,
            ],
        )?;
        assert!(model.faces.contains(tri_face));

        let arc_top = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            0.0,
            2.0 * FRAC_PI_2,
        )?;
        let bi_face = boundary_surface_with_spec(
            &mut model,
            &BoundaryFillSpec::new(vec![
                arc_top,
                line_nurbs([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            ]),
        )?;
        assert!(model.faces.contains(bi_face));
        Ok(())
    }
}
