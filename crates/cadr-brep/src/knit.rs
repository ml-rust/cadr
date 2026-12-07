//! Boundary surface filling and open-sheet knitting into closed manifold B-Rep solids.

use std::collections::{BTreeMap, BTreeSet};

use cadr_nurbs::{NurbsCurve, NurbsSurface, basis_funs, find_span};

use crate::arena::{EdgeId, FaceId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::sewing::{SewConfig, SewReport, sew_faces};
use crate::surface::{Curve, Curve2d, Surface, add3, cross3, dot3, norm3, scale3, sub3};
use crate::tolerant::DEFAULT_SEWING_MAX_TOL;
use crate::topology::BrepModel;

const PARAM_TOL: f64 = 1e-12;

/// Geometric continuity order enforced across a boundary-fill edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundaryContinuity {
    /// Positional continuity (G0).
    G0,
    /// Tangent-plane / unit-normal continuity (G1).
    G1,
    /// Curvature continuity (G2).
    G2,
}

/// Cross-boundary continuity constraint pairing a boundary curve index with a neighbor face.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryContinuityConstraint {
    /// Zero-based index into `BoundaryFillSpec::curves` (or `loop_edges`).
    pub boundary_index: usize,
    /// Requested continuity order across this boundary edge.
    pub continuity: BoundaryContinuity,
    /// Neighbor face whose normal and curvature fields govern the cross-boundary ribbon.
    pub neighbor_face: FaceId,
}

/// Specification for constructing boundary-fill face(s) over a closed loop of `N >= 2` curves.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryFillSpec {
    /// Boundary curves forming a closed loop (`N >= 2` curves).
    pub curves: Vec<NurbsCurve>,
    /// Maximum endpoint gap and coplanarity tolerance for boundary chaining and planar fitting.
    pub tolerance: f64,
    /// Optional per-boundary G0/G1/G2 continuity constraints against adjacent model faces.
    pub adjacent_tangents: Vec<BoundaryContinuityConstraint>,
}

impl BoundaryFillSpec {
    /// Creates a boundary-fill specification using [`DEFAULT_SEWING_MAX_TOL`].
    pub fn new(curves: Vec<NurbsCurve>) -> Self {
        Self {
            curves,
            tolerance: DEFAULT_SEWING_MAX_TOL,
            adjacent_tangents: Vec::new(),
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
    /// Newly created boundary-fill faces inserted to close open boundary loops.
    pub filled_faces: Vec<FaceId>,
    /// Remaining free (radial degree 1) boundary edges after knitting.
    pub free_edges: Vec<EdgeId>,
    /// Remaining non-manifold (radial degree > 2) edges after knitting.
    pub non_manifold_edges: Vec<EdgeId>,
    /// Sewing report from the final sewing pass.
    pub sew_report: SewReport,
}

/// Constructs a single boundary-fill face spanning a closed loop of `N >= 2` [`NurbsCurve`]s
/// (exact Coons/Gordon blending for 2–4 edges, or a planar trimmed face for coplanar `N >= 5`
/// loops) and inserts it into `model`.
pub fn boundary_surface(model: &mut BrepModel, curves: &[NurbsCurve]) -> Result<FaceId, BrepError> {
    boundary_surface_with_spec(model, &BoundaryFillSpec::new(curves.to_vec()))
}

/// Constructs a boundary-fill face using an explicit [`BoundaryFillSpec`].
///
/// For non-coplanar loops with `N >= 5` edges, constructs a radial fan of `N` Coons patches
/// meeting at the loop centroid and returns the first patch [`FaceId`]; use
/// [`boundary_surfaces_with_spec`] to retrieve all generated patch handles.
pub fn boundary_surface_with_spec(
    model: &mut BrepModel,
    spec: &BoundaryFillSpec,
) -> Result<FaceId, BrepError> {
    let faces = boundary_surfaces_with_spec(model, spec)?;
    faces.into_iter().next().ok_or_else(|| {
        BrepError::DegenerateTopology("boundary_surfaces_with_spec produced no faces".to_string())
    })
}

/// Constructs one or more boundary-fill faces spanning a closed loop of `N >= 2` [`NurbsCurve`]s:
///
/// - `2..=4` curves: single Coons/Gordon NURBS face.
/// - `N >= 5` coplanar curves (within `spec.tolerance`): single exact planar trimmed face.
/// - `N >= 5` non-coplanar curves: radial fan of `N` triangular Coons patches meeting at the loop
///   centroid without splitting boundary edges.
pub fn boundary_surfaces_with_spec(
    model: &mut BrepModel,
    spec: &BoundaryFillSpec,
) -> Result<Vec<FaceId>, BrepError> {
    let n = spec.curves.len();
    if n < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "boundary_surface requires at least 2 boundary curves, got {n}"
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
        4 => Ok(vec![build_quad_coons_face(model, shell_id, &ordered)?]),
        3 => Ok(vec![build_tri_coons_face(model, shell_id, &ordered)?]),
        2 => Ok(vec![build_bi_coons_face(model, shell_id, &ordered)?]),
        _ => {
            if let Some(plane) = fit_coplanar_plane(&ordered, spec.tolerance)? {
                Ok(vec![build_planar_ngon_face(
                    model,
                    shell_id,
                    &ordered,
                    plane.origin,
                    plane.normal,
                )?])
            } else {
                build_ngon_radial_coons_faces(model, shell_id, &ordered)
            }
        }
    }
}

/// Sews open NURBS and analytic `faces`, optionally fills remaining closed boundary loops of
/// `N >= 2` edges with [`boundary_surfaces_with_spec`], and re-sews into closed [`SolidId`]s or
/// open [`ShellId`]s.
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
            if edge_loop.len() < 2 {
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
                adjacent_tangents: Vec::new(),
            };
            let fill_fids = boundary_surfaces_with_spec(model, &spec)?;
            filled_faces.extend(fill_fids);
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

/// Constructs smooth G1/G2 cross-boundary blended fill patch(es) spanning `loop_edges` (or
/// `spec.curves` when `loop_edges` is empty), respecting `spec.adjacent_tangents`.
///
/// For `N >= 3` loops with G1/G2 constraints, solves a shared center star-vertex tangent plane
/// and rational-basis Greville collocation cross-boundary tangent/curvature fields so boundary
/// normal angle error stays well within `0.1°` while adjacent radial patches share identical
/// spoke curves.
pub fn fill_surface_g2(
    model: &mut BrepModel,
    loop_edges: &[EdgeId],
    spec: &BoundaryFillSpec,
) -> Result<Vec<FaceId>, BrepError> {
    if !spec.tolerance.is_finite() || spec.tolerance <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "fill_surface_g2 tolerance must be positive and finite, got {}",
            spec.tolerance
        )));
    }

    let raw_curves: Vec<NurbsCurve> = if loop_edges.is_empty() {
        spec.curves.clone()
    } else {
        let mut out = Vec::with_capacity(loop_edges.len());
        for &eid in loop_edges {
            out.push(edge_to_nurbs_curve(model, eid)?);
        }
        out
    };

    let n = raw_curves.len();
    if n < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "fill_surface_g2 requires at least 2 boundary curves, got {n}"
        )));
    }

    let has_smooth_constraint = spec
        .adjacent_tangents
        .iter()
        .any(|c| c.continuity != BoundaryContinuity::G0);
    if !has_smooth_constraint || n < 3 {
        let fallback_spec = BoundaryFillSpec {
            curves: raw_curves,
            tolerance: spec.tolerance,
            adjacent_tangents: Vec::new(),
        };
        return boundary_surfaces_with_spec(model, &fallback_spec);
    }

    let chained = chain_closed_curves_indexed(&raw_curves, spec.tolerance)?;
    let mut orig_to_chain = BTreeMap::new();
    for (chain_idx, &(orig_idx, _)) in chained.iter().enumerate() {
        orig_to_chain.insert(orig_idx, chain_idx);
    }

    // Collect neighbor face geometry for constrained boundary edges.
    let mut constraints: BTreeMap<usize, (BoundaryContinuity, Surface, bool)> = BTreeMap::new();
    for c in &spec.adjacent_tangents {
        if c.continuity == BoundaryContinuity::G0 {
            continue;
        }
        let Some(&chain_idx) = orig_to_chain.get(&c.boundary_index) else {
            return Err(BrepError::DegenerateTopology(format!(
                "boundary_index {} out of range for {n}-sided loop",
                c.boundary_index
            )));
        };
        let face = model.faces.get(c.neighbor_face).ok_or_else(|| {
            BrepError::InvalidEntityId(format!(
                "missing neighbor face {:?} in fill_surface_g2",
                c.neighbor_face
            ))
        })?;
        constraints.insert(chain_idx, (c.continuity, face.surface.clone(), face.sense));
    }

    // Refine each boundary curve to [0, 1], degree >= 3, and >= 9 control points (exact geometry).
    let mut refined = Vec::with_capacity(n);
    for (_, curve) in &chained {
        refined.push(refine_boundary_curve_for_g2(curve, 9)?);
    }

    // Compute loop Newell normal for consistent normal orientation across all constrained edges.
    let mut ring_pts = Vec::with_capacity(n * 2);
    let mut c0 = [0.0_f64; 3];
    for c in &refined {
        let p0 = c.eval(0.0)?;
        let pm = c.eval(0.5)?;
        ring_pts.push(p0);
        ring_pts.push(pm);
        c0 = add3(c0, add3(p0, pm));
    }
    c0 = scale3(c0, 1.0 / (ring_pts.len() as f64));
    let mut n_newell = [0.0_f64; 3];
    for i in 0..ring_pts.len() {
        let a = sub3(ring_pts[i], c0);
        let b = sub3(ring_pts[(i + 1) % ring_pts.len()], c0);
        n_newell = add3(n_newell, cross3(a, b));
    }
    let n_newell_len = norm3(n_newell);
    let ref_normal = if n_newell_len > 1e-12 {
        scale3(n_newell, 1.0 / n_newell_len)
    } else {
        [0.0, 0.0, 1.0]
    };

    // Determine consistent normal sign for each constrained neighbor face.
    let mut norm_signs: BTreeMap<usize, f64> = BTreeMap::new();
    for (&idx, (_, surf, sense)) in &constraints {
        let pm = refined[idx].eval(0.5)?;
        let n_mid = sample_face_unit_normal(surf, *sense, pm)?;
        let sign = if dot3(n_mid, ref_normal) < 0.0 {
            -1.0
        } else {
            1.0
        };
        norm_signs.insert(idx, sign);
    }

    // Compute corner positions P_i and consistent unit corner normals N_corner[i].
    let mut corners = Vec::with_capacity(n);
    let mut corner_normals = Vec::with_capacity(n);
    for i in 0..n {
        let p = refined[i].eval(0.0)?;
        corners.push(p);
        let prev = (i + n - 1) % n;
        let mut n_acc = [0.0_f64; 3];
        let mut count = 0usize;
        if let Some((_, surf, sense)) = constraints.get(&i) {
            let s = norm_signs[&i];
            n_acc = add3(n_acc, scale3(sample_face_unit_normal(surf, *sense, p)?, s));
            count += 1;
        }
        if let Some((_, surf, sense)) = constraints.get(&prev) {
            let s = norm_signs[&prev];
            n_acc = add3(n_acc, scale3(sample_face_unit_normal(surf, *sense, p)?, s));
            count += 1;
        }
        let n_c = if count > 0 && norm3(n_acc) > 1e-12 {
            scale3(n_acc, 1.0 / norm3(n_acc))
        } else {
            ref_normal
        };
        corner_normals.push(n_c);
    }

    // Solve center star-vertex tangent plane normal and quadratic dome height.
    let mut n_center_raw = [0.0_f64; 3];
    for &nc in &corner_normals {
        n_center_raw = add3(n_center_raw, nc);
    }
    let n_center = if norm3(n_center_raw) > 1e-12 {
        scale3(n_center_raw, 1.0 / norm3(n_center_raw))
    } else {
        ref_normal
    };

    let mut lift_sum = 0.0_f64;
    for i in 0..n {
        let cos_a = dot3(n_center, corner_normals[i]).max(0.25);
        let h_i = -0.5 * dot3(sub3(c0, corners[i]), corner_normals[i]) / cos_a;
        lift_sum += h_i;
    }
    let center = add3(c0, scale3(n_center, lift_sum / (n as f64)));

    // Shared corner spoke tangents V[i] (at v=0) and center star tangents W[i] (at v=1).
    let mut v_spokes = Vec::with_capacity(n);
    let mut w_spokes = Vec::with_capacity(n);
    for i in 0..n {
        let chord = sub3(center, corners[i]);
        let len = norm3(chord).max(1e-6);
        let v_proj = sub3(
            chord,
            scale3(corner_normals[i], dot3(chord, corner_normals[i])),
        );
        let v_dir = if norm3(v_proj) > 1e-12 {
            scale3(v_proj, 1.0 / norm3(v_proj))
        } else {
            scale3(chord, 1.0 / len)
        };
        v_spokes.push(scale3(v_dir, len));

        let w_proj = sub3(chord, scale3(n_center, dot3(chord, n_center)));
        let w_dir = if norm3(w_proj) > 1e-12 {
            scale3(w_proj, 1.0 / norm3(w_proj))
        } else {
            scale3(chord, 1.0 / len)
        };
        w_spokes.push(scale3(w_dir, len));
    }

    let use_g2 = constraints
        .values()
        .any(|(c, _, _)| *c == BoundaryContinuity::G2);

    // Build all N Hermite-blended radial NURBS patches.
    let mut surfaces = Vec::with_capacity(n);
    for i in 0..n {
        let next = (i + 1) % n;
        let b_curve = &refined[i];
        let num_u = b_curve.num_control_points();
        let grev = greville_abscissae(b_curve.knots(), b_curve.degree(), num_u);

        let mut d1_targets = Vec::with_capacity(num_u);
        let mut end_d1_targets = Vec::with_capacity(num_u);
        let mut d2_targets = Vec::with_capacity(num_u);

        for (k, &u_k) in grev.iter().enumerate() {
            let w_k = add3(scale3(w_spokes[i], 1.0 - u_k), scale3(w_spokes[next], u_k));
            end_d1_targets.push(w_k);

            let d1_k = if k == 0 {
                v_spokes[i]
            } else if k + 1 == num_u {
                v_spokes[next]
            } else {
                let raw = add3(scale3(v_spokes[i], 1.0 - u_k), scale3(v_spokes[next], u_k));
                if let Some((_, surf, sense)) = constraints.get(&i) {
                    let s = norm_signs[&i];
                    let p_k = b_curve.eval(u_k)?;
                    let n_k = scale3(sample_face_unit_normal(surf, *sense, p_k)?, s);
                    sub3(raw, scale3(n_k, dot3(raw, n_k)))
                } else {
                    raw
                }
            };
            d1_targets.push(d1_k);

            if use_g2 {
                let d2_k = if let Some((BoundaryContinuity::G2, surf, sense)) = constraints.get(&i)
                {
                    let s = norm_signs[&i];
                    let p_k = b_curve.eval(u_k)?;
                    sample_cross_boundary_d2(surf, *sense, s, p_k, d1_k)?
                } else {
                    [0.0, 0.0, 0.0]
                };
                d2_targets.push(d2_k);
            }
        }

        let start_d1 = solve_rational_collocation_vec3(b_curve, &grev, &d1_targets)?;
        let end_d1 = solve_rational_collocation_vec3(b_curve, &grev, &end_d1_targets)?;
        let start_d2 = if use_g2 {
            Some(solve_rational_collocation_vec3(
                b_curve,
                &grev,
                &d2_targets,
            )?)
        } else {
            None
        };

        // Construct apex curve with matching degree, knots, and weights so make_compatible is exact.
        let apex_ctrl: Vec<[f64; 4]> = b_curve
            .control_points()
            .iter()
            .map(|&[_, _, _, w]| [center[0] * w, center[1] * w, center[2] * w, w])
            .collect();
        let apex_curve = NurbsCurve::new(b_curve.degree(), b_curve.knots().to_vec(), apex_ctrl)?;

        let surf = NurbsSurface::interpolate_g2(
            &[b_curve.clone(), apex_curve],
            Some(&start_d1),
            Some(&end_d1),
            start_d2.as_deref(),
            None,
        )?;
        surfaces.push(surf);
    }

    // Assemble topological faces sharing corner vertices, center vertex, and spoke edges.
    let (_, shell_id) = model.create_solid_shell();
    let v_center = model.add_vertex(center)?;
    let mut verts = Vec::with_capacity(n);
    for &corner in &corners {
        verts.push(model.add_vertex(corner)?);
    }
    let mut e_spokes = Vec::with_capacity(n);
    for i in 0..n {
        let (su0, _) = surfaces[i].domain_u();
        let (sv0, sv1) = surfaces[i].domain_v();
        let spoke_iso = surfaces[i].isocurve_u(su0)?;
        let eid = model.add_edge(verts[i], v_center, Curve::Nurbs(spoke_iso), (sv0, sv1));
        e_spokes.push(eid);
    }

    let mut faces = Vec::with_capacity(n);
    for (i, surf) in surfaces.into_iter().enumerate() {
        let next = (i + 1) % n;
        let (su0, su1) = surf.domain_u();
        let (sv0, sv1) = surf.domain_v();
        let du = su1 - su0;
        let dv = sv1 - sv0;

        let sense = match surf.normal(0.5 * (su0 + su1), sv0 + 0.02 * dv) {
            Ok(n_patch) => dot3(n_patch, ref_normal) >= 0.0,
            Err(_) => true,
        };

        let e_outer = model.add_edge(
            verts[i],
            verts[next],
            Curve::Nurbs(surf.isocurve_v(sv0)?),
            (su0, su1),
        );
        let fid = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(surf),
            sense,
            &[
                (
                    e_outer,
                    true,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e_spokes[next],
                    true,
                    Some(Curve2d::Line {
                        origin: [su1, sv0],
                        dir: [0.0, dv],
                    }),
                ),
                (
                    e_spokes[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [0.0, dv],
                    }),
                ),
            ],
            &[],
        )?;
        faces.push(fid);
    }

    Ok(faces)
}

fn chain_closed_curves_indexed(
    curves: &[NurbsCurve],
    tol: f64,
) -> Result<Vec<(usize, NurbsCurve)>, BrepError> {
    let n = curves.len();
    let mut used = vec![false; n];
    let mut ordered = Vec::with_capacity(n);

    used[0] = true;
    ordered.push((0, curves[0].clone()));

    for _ in 1..n {
        let (_, ref prev) = ordered[ordered.len() - 1];
        let target = prev.eval(prev.domain().1)?;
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
        ordered.push((next_idx, next_curve));
    }

    let first_start = ordered[0].1.eval(ordered[0].1.domain().0)?;
    let last_end = ordered[n - 1].1.eval(ordered[n - 1].1.domain().1)?;
    let close_gap = norm3(sub3(last_end, first_start));
    if close_gap > tol {
        return Err(BrepError::DegenerateTopology(format!(
            "boundary curves do not form a closed loop (closing gap {close_gap} > {tol})"
        )));
    }
    Ok(ordered)
}

fn refine_boundary_curve_for_g2(
    curve: &NurbsCurve,
    min_ctrl: usize,
) -> Result<NurbsCurve, BrepError> {
    let mut c = NurbsCurve::make_compatible(std::slice::from_ref(curve))?
        .into_iter()
        .next()
        .ok_or_else(|| BrepError::Nurbs("empty compatible curve".to_string()))?;
    if c.degree() < 3 {
        c = c.elevate_degree(3 - c.degree())?;
    }
    while c.num_control_points() < min_ctrl {
        let knots = c.knots();
        let mut best_span = (0.0, 0.0, 0.0);
        for w in knots.windows(2) {
            let width = w[1] - w[0];
            if width > best_span.2 {
                best_span = (w[0], w[1], width);
            }
        }
        if best_span.2 <= 1e-12 {
            break;
        }
        let mid = 0.5 * (best_span.0 + best_span.1);
        c = c.insert_knot(mid, 1)?;
    }
    Ok(c)
}

fn sample_face_unit_normal(
    surf: &Surface,
    sense: bool,
    point: [f64; 3],
) -> Result<[f64; 3], BrepError> {
    let (u, v) = surf.uv_project(point)?;
    let n = surf.try_normal(u, v)?;
    Ok(if sense { n } else { scale3(n, -1.0) })
}

fn sample_cross_boundary_d2(
    surf: &Surface,
    sense: bool,
    sign: f64,
    point: [f64; 3],
    d1: [f64; 3],
) -> Result<[f64; 3], BrepError> {
    let (u, v) = surf.uv_project(point)?;
    let ders = surf.derivatives(u, v)?;
    let n = scale3(sample_face_unit_normal(surf, sense, point)?, sign);
    let e = dot3(ders.du, ders.du);
    let f = dot3(ders.du, ders.dv);
    let g = dot3(ders.dv, ders.dv);
    let det = e * g - f * f;
    if det.abs() <= 1e-20 {
        return Ok([0.0, 0.0, 0.0]);
    }
    let rhs_u = dot3(d1, ders.du);
    let rhs_v = dot3(d1, ders.dv);
    let a = (rhs_u * g - rhs_v * f) / det;
    let b = (e * rhs_v - f * rhs_u) / det;
    let d2_surf = add3(
        scale3(ders.duu, a * a),
        add3(scale3(ders.duv, 2.0 * a * b), scale3(ders.dvv, b * b)),
    );
    Ok(scale3(n, dot3(d2_surf, n)))
}

fn greville_abscissae(knots: &[f64], degree: usize, num_ctrl: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(num_ctrl);
    let deg_f = degree as f64;
    for j in 0..num_ctrl {
        if j == 0 {
            out.push(knots[degree]);
        } else if j + 1 == num_ctrl {
            out.push(knots[num_ctrl]);
        } else {
            let sum: f64 = knots[(j + 1)..=(j + degree)].iter().sum();
            out.push(sum / deg_f);
        }
    }
    out
}

fn solve_rational_collocation_vec3(
    curve: &NurbsCurve,
    params: &[f64],
    targets: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, BrepError> {
    let m = curve.num_control_points();
    let p = curve.degree();
    let knots = curve.knots();
    let ctrl = curve.control_points();

    let mut mat = vec![0.0_f64; m * m];
    for (row, &u) in params.iter().enumerate() {
        let span = find_span(m, p, u, knots)?;
        let basis = basis_funs(span, u, p, knots)?;
        let base = span - p;
        let mut w_sum = 0.0_f64;
        for (j, &n_val) in basis.iter().enumerate() {
            w_sum += n_val * ctrl[base + j][3];
        }
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(BrepError::Nurbs(
                "non-positive rational weight sum in G2 collocation".to_string(),
            ));
        }
        for (j, &n_val) in basis.iter().enumerate() {
            mat[row * m + base + j] = (n_val * ctrl[base + j][3]) / w_sum;
        }
    }

    let mut rhs = targets.to_vec();
    solve_linear_vec3(&mut mat, m, &mut rhs)?;
    Ok(rhs)
}

fn solve_linear_vec3(a: &mut [f64], m: usize, rhs: &mut [[f64; 3]]) -> Result<(), BrepError> {
    for col in 0..m {
        let mut pivot_row = col;
        let mut max_abs = a[col * m + col].abs();
        for row in (col + 1)..m {
            let val = a[row * m + col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-14 {
            return Err(BrepError::DegenerateTopology(
                "singular collocation system in fill_surface_g2".to_string(),
            ));
        }
        if pivot_row != col {
            for k in col..m {
                a.swap(col * m + k, pivot_row * m + k);
            }
            rhs.swap(col, pivot_row);
        }
        let pivot = a[col * m + col];
        for row in (col + 1)..m {
            let factor = a[row * m + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row * m + col] = 0.0;
            for k in (col + 1)..m {
                a[row * m + k] -= factor * a[col * m + k];
            }
            for d in 0..3 {
                rhs[row][d] -= factor * rhs[col][d];
            }
        }
    }
    for col in (0..m).rev() {
        let diag = a[col * m + col];
        for d in 0..3 {
            let mut sum = rhs[col][d];
            for k in (col + 1)..m {
                sum -= a[col * m + k] * rhs[k][d];
            }
            rhs[col][d] = sum / diag;
        }
    }
    Ok(())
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

fn linear_nurbs_curve(p0: [f64; 3], p1: [f64; 3]) -> Result<NurbsCurve, BrepError> {
    Ok(NurbsCurve::from_cartesian_weights(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        &[p0, p1],
        &[1.0, 1.0],
    )?)
}

struct FittedPlane {
    origin: [f64; 3],
    normal: [f64; 3],
}

/// Fits a plane to a closed loop of `N >= 3` curves using Newell's method and checks that every
/// sampled curve point and control point lies within `tol` of the fitted plane.
fn fit_coplanar_plane(ordered: &[NurbsCurve], tol: f64) -> Result<Option<FittedPlane>, BrepError> {
    const SAMPLES_PER_CURVE: usize = 4;
    let mut ring_pts = Vec::with_capacity(ordered.len() * SAMPLES_PER_CURVE);
    let mut centroid = [0.0_f64; 3];
    for c in ordered {
        let (u0, u1) = c.domain();
        for k in 0..SAMPLES_PER_CURVE {
            let u = u0 + ((k as f64) / (SAMPLES_PER_CURVE as f64)) * (u1 - u0);
            let p = c.eval(u)?;
            centroid = add3(centroid, p);
            ring_pts.push(p);
        }
    }
    if ring_pts.len() < 3 {
        return Ok(None);
    }
    centroid = scale3(centroid, 1.0 / (ring_pts.len() as f64));

    // Newell normal over the sampled loop polygon.
    let mut n_raw = [0.0_f64; 3];
    let m = ring_pts.len();
    for i in 0..m {
        let a = sub3(ring_pts[i], centroid);
        let b = sub3(ring_pts[(i + 1) % m], centroid);
        n_raw = add3(n_raw, cross3(a, b));
    }
    let n_len = norm3(n_raw);
    if !n_len.is_finite() || n_len <= 1e-12 {
        return Ok(None);
    }
    let normal = scale3(n_raw, 1.0 / n_len);

    // Check every sampled point and every curve control point against the plane.
    for &p in &ring_pts {
        if dot3(sub3(p, centroid), normal).abs() > tol {
            return Ok(None);
        }
    }
    for c in ordered {
        for &[wx, wy, wz, w] in c.control_points() {
            if w.abs() <= 1e-15 {
                continue;
            }
            let cp = [wx / w, wy / w, wz / w];
            if dot3(sub3(cp, centroid), normal).abs() > tol {
                return Ok(None);
            }
        }
    }

    Ok(Some(FittedPlane {
        origin: centroid,
        normal,
    }))
}

fn build_planar_ngon_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    ordered: &[NurbsCurve],
    origin: [f64; 3],
    normal: [f64; 3],
) -> Result<FaceId, BrepError> {
    let n = ordered.len();
    let mut corners = Vec::with_capacity(n);
    let mut verts = Vec::with_capacity(n);
    for c in ordered {
        let p = c.eval(c.domain().0)?;
        corners.push(p);
        verts.push(model.add_vertex(p)?);
    }

    let mut coedges = Vec::with_capacity(n);
    for i in 0..n {
        let v0 = verts[i];
        let v1 = verts[(i + 1) % n];
        let c = &ordered[i];
        let (curve, t_range) = if c.degree() == 1 && c.num_control_points() == 2 {
            let p0 = corners[i];
            let p1 = corners[(i + 1) % n];
            let seg = sub3(p1, p0);
            let len = norm3(seg);
            if len > PARAM_TOL {
                (
                    Curve::Line {
                        origin: p0,
                        dir: scale3(seg, 1.0 / len),
                    },
                    (0.0, len),
                )
            } else {
                (Curve::Nurbs(c.clone()), c.domain())
            }
        } else {
            (Curve::Nurbs(c.clone()), c.domain())
        };
        let eid = model.add_edge(v0, v1, curve, t_range);
        coedges.push((eid, true, None));
    }

    let surf = Surface::plane(origin, normal)?;
    model.add_face_with_loops(shell_id, surf, true, &coedges, &[])
}

fn build_ngon_radial_coons_faces(
    model: &mut BrepModel,
    shell_id: ShellId,
    ordered: &[NurbsCurve],
) -> Result<Vec<FaceId>, BrepError> {
    let n = ordered.len();
    let mut corners = Vec::with_capacity(n);
    let mut centroid = [0.0_f64; 3];
    for c in ordered {
        let (u0, u1) = c.domain();
        let p0 = c.eval(u0)?;
        let pm = c.eval(0.5 * (u0 + u1))?;
        corners.push(p0);
        centroid = add3(centroid, add3(p0, pm));
    }
    centroid = scale3(centroid, 1.0 / ((2 * n) as f64));

    // Create shared corner vertices, central apex vertex, and radial spoke edges once so
    // adjacent patches share exact analytic pcurves without re-projecting near the apex.
    let v_center = model.add_vertex(centroid)?;
    let mut verts = Vec::with_capacity(n);
    let mut spokes = Vec::with_capacity(n);
    let mut e_spokes = Vec::with_capacity(n);
    for &corner in &corners {
        let vid = model.add_vertex(corner)?;
        let spoke_curve = linear_nurbs_curve(corner, centroid)?;
        let dom = spoke_curve.domain();
        let eid = model.add_edge(vid, v_center, Curve::Nurbs(spoke_curve.clone()), dom);
        verts.push(vid);
        spokes.push(spoke_curve);
        e_spokes.push(eid);
    }

    let u1_apex = constant_point_curve(centroid)?;
    let mut faces = Vec::with_capacity(n);
    for i in 0..n {
        let next = (i + 1) % n;
        let surf = NurbsSurface::coons_patch(&ordered[i], &u1_apex, &spokes[i], &spokes[next])?;
        let (su0, su1) = surf.domain_u();
        let (sv0, sv1) = surf.domain_v();
        let du = su1 - su0;
        let dv = sv1 - sv0;

        let e_outer = model.add_edge(
            verts[i],
            verts[next],
            Curve::Nurbs(surf.isocurve_v(sv0)?),
            (su0, su1),
        );
        let fid = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(surf),
            true,
            &[
                (
                    e_outer,
                    true,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e_spokes[next],
                    true,
                    Some(Curve2d::Line {
                        origin: [su1, sv0],
                        dir: [0.0, dv],
                    }),
                ),
                (
                    e_spokes[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [0.0, dv],
                    }),
                ),
            ],
            &[],
        )?;
        faces.push(fid);
    }
    Ok(faces)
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

    #[test]
    fn knit_faces_closes_hexagonal_and_pentagonal_prisms_with_exact_volume() -> Result<(), BrepError>
    {
        use std::f64::consts::TAU;

        for n_sides in [5usize, 6usize] {
            let radius = 2.0_f64;
            let height = 5.0_f64;
            let mut bot_pts = Vec::with_capacity(n_sides);
            let mut top_pts = Vec::with_capacity(n_sides);
            for i in 0..n_sides {
                let ang = (i as f64 / n_sides as f64) * TAU;
                let (s, c) = ang.sin_cos();
                bot_pts.push([radius * c, radius * s, 0.0]);
                top_pts.push([radius * c, radius * s, height]);
            }

            let mut model = BrepModel::new();
            let mut open_faces = Vec::with_capacity(n_sides + 1);

            // Bottom N-gon cap via boundary_surface (testing N >= 5 directly).
            let mut bot_curves = Vec::with_capacity(n_sides);
            for i in 0..n_sides {
                let next = (i + 1) % n_sides;
                bot_curves.push(line_nurbs(bot_pts[i], bot_pts[next])?);
            }
            let f_bot = boundary_surface(&mut model, &bot_curves)?;
            open_faces.push(f_bot);

            // N lateral quad faces (leaving the top N-edge cap open).
            for i in 0..n_sides {
                let next = (i + 1) % n_sides;
                let f_side = boundary_surface(
                    &mut model,
                    &[
                        line_nurbs(bot_pts[i], bot_pts[next])?,
                        line_nurbs(bot_pts[next], top_pts[next])?,
                        line_nurbs(top_pts[next], top_pts[i])?,
                        line_nurbs(top_pts[i], bot_pts[i])?,
                    ],
                )?;
                open_faces.push(f_side);
            }

            let report = knit_faces(&mut model, &open_faces, &SewConfig::default(), true)?;
            assert_eq!(report.filled_faces.len(), 1);
            assert!(
                report.free_edges.is_empty(),
                "{n_sides}-prism left free edges: {:?}",
                report.free_edges
            );
            assert!(report.non_manifold_edges.is_empty());
            assert_eq!(report.solids.len(), 1);
            assert!(report.open_shells.is_empty());

            let solid = report.solids[0];
            let topo = model.check_manifold_and_euler(solid)?;
            assert_eq!(topo.euler_characteristic, 2);
            assert_eq!(topo.genus, 0);

            // Exact regular N-gon prism volume: (N / 2) * R^2 * sin(2*pi / N) * H.
            let expected_vol =
                0.5 * (n_sides as f64) * radius * radius * (TAU / (n_sides as f64)).sin() * height;
            let props = model.mass_properties(solid, 1.0)?;
            assert!(
                (props.volume - expected_vol).abs() < 1e-9,
                "{n_sides}-prism volume got {}, expected {expected_vol}",
                props.volume
            );
        }

        // Also test a non-coplanar 5-edge closed loop (radial Coons fan of 5 patches).
        let mut model = BrepModel::new();
        let mut open_faces = Vec::with_capacity(6);
        let r = 2.0_f64;
        let h_base = 3.0_f64;
        let mut bot = Vec::with_capacity(5);
        let mut top = Vec::with_capacity(5);
        for i in 0..5 {
            let ang = (i as f64 / 5.0) * TAU;
            let (s, c) = ang.sin_cos();
            bot.push([r * c, r * s, 0.0]);
            // Non-coplanar wavy top rim!
            let dz = if i % 2 == 0 { 0.4 } else { -0.2 };
            top.push([r * c, r * s, h_base + dz]);
        }
        let mut bot_curves = Vec::with_capacity(5);
        for i in 0..5 {
            bot_curves.push(line_nurbs(bot[i], bot[(i + 1) % 5])?);
        }
        open_faces.push(boundary_surface(&mut model, &bot_curves)?);
        for i in 0..5 {
            let next = (i + 1) % 5;
            open_faces.push(boundary_surface(
                &mut model,
                &[
                    line_nurbs(bot[i], bot[next])?,
                    line_nurbs(bot[next], top[next])?,
                    line_nurbs(top[next], top[i])?,
                    line_nurbs(top[i], bot[i])?,
                ],
            )?);
        }
        let report = knit_faces(&mut model, &open_faces, &SewConfig::default(), true)?;
        assert_eq!(report.filled_faces.len(), 5);
        assert!(report.free_edges.is_empty());
        assert!(report.non_manifold_edges.is_empty());
        assert_eq!(report.solids.len(), 1);
        let topo = model.check_manifold_and_euler(report.solids[0])?;
        assert_eq!(topo.euler_characteristic, 2);
        assert_eq!(topo.genus, 0);
        Ok(())
    }

    #[test]
    fn fill_surface_g2_five_sided_meets_g1_continuity_bound() -> Result<(), BrepError> {
        use std::f64::consts::TAU;

        use super::{BoundaryContinuity, BoundaryContinuityConstraint, fill_surface_g2};
        use crate::surface::{Curve, Surface, add3, dot3, norm3, scale3};

        // Cut a 5-sided curved pentagonal opening on a sphere of radius R = 10.0 around +Z.
        let radius = 10.0_f64;
        let sphere_surf = Surface::sphere([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, radius)?;
        let mut model = BrepModel::new();
        let (_, shell_id) = model.create_solid_shell();

        let theta = 0.45_f64; // polar angle from +Z
        let r_ring = radius * theta.sin();
        let z_ring = radius * theta.cos();
        let mut corners = Vec::with_capacity(5);
        for i in 0..5 {
            let phi = (i as f64 / 5.0) * TAU;
            corners.push([r_ring * phi.cos(), r_ring * phi.sin(), z_ring]);
        }

        // Build 5 curved boundary edges lying exactly on the sphere and 5 neighbor sphere faces.
        let mut loop_edges = Vec::with_capacity(5);
        let mut constraints = Vec::with_capacity(5);
        let mut curves = Vec::with_capacity(5);
        for i in 0..5 {
            let next = (i + 1) % 5;
            let mut pts = Vec::with_capacity(7);
            for k in 0..=6 {
                let t = (k as f64) / 6.0;
                let p_chord = add3(scale3(corners[i], 1.0 - t), scale3(corners[next], t));
                let p_sph = scale3(p_chord, radius / norm3(p_chord));
                pts.push(p_sph);
            }
            let c = NurbsCurve::interpolate(&pts, 3)?;
            let v0 = model.add_vertex(pts[0])?;
            let v1 = model.add_vertex(pts[6])?;
            let dom = c.domain();
            let eid = model.add_edge(v0, v1, Curve::Nurbs(c.clone()), dom);
            loop_edges.push(eid);
            curves.push(c);

            // Create a neighbor face carrying the exact sphere surface.
            let neighbor_fid = model.add_face_with_loops(
                shell_id,
                sphere_surf.clone(),
                true,
                &[(eid, true, None)],
                &[],
            )?;
            constraints.push(BoundaryContinuityConstraint {
                boundary_index: i,
                continuity: BoundaryContinuity::G2,
                neighbor_face: neighbor_fid,
            });
        }

        let spec = BoundaryFillSpec {
            curves,
            tolerance: 1e-4,
            adjacent_tangents: constraints,
        };
        let fill_faces = fill_surface_g2(&mut model, &loop_edges, &spec)?;
        assert_eq!(fill_faces.len(), 5);

        // Verify G1 normal angle error across every boundary edge is <= 0.1 degrees.
        let mut max_angle_deg = 0.0_f64;
        for &fid in &fill_faces {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("missing fill face".to_string()))?;
            let Surface::Nurbs(ref ns) = face.surface else {
                return Err(BrepError::UnsupportedSurface(
                    "expected NURBS fill face".to_string(),
                ));
            };
            let (u0, u1) = ns.domain_u();
            let (v0, _) = ns.domain_v();
            for k in 0..=16 {
                let u = u0 + (u1 - u0) * ((k as f64) / 16.0);
                let p = ns.eval(u, v0)?;
                let n_patch = face.face_normal_at(u, v0);
                let (su, sv) = sphere_surf.uv_project(p)?;
                let n_sphere = sphere_surf.try_normal(su, sv)?;
                let cos_ang = dot3(n_patch, n_sphere).abs().clamp(0.0, 1.0);
                let angle_deg = cos_ang.acos().to_degrees();
                if angle_deg > max_angle_deg {
                    max_angle_deg = angle_deg;
                }
            }
        }
        assert!(
            max_angle_deg <= 0.1,
            "5-sided G2 boundary fill max normal angle error {max_angle_deg:.4}° > 0.1°"
        );
        Ok(())
    }
}
