//! Solid extrusion generator (`extrude_profile`) with exact analytic surfaces and PTN.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use cadr_nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr_predicates::{ExactPlane, ExactRational};

use crate::arena::{EdgeId, FaceId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{EntityKind, EvolutionHistory, LocalRole, OriginFeature, PersistentRef};
use crate::surface::{Curve, Curve2d, Surface, add3, cross3, neg3, scale3, sub3};
use crate::topology::{BrepModel, Edge, Shell, Solid};

use super::profile::{
    DEGEN_LEN_TOL, Profile2d, ProfileLoop2d, ProfileSegment2d, insert_line_edge, record_solid_ptn,
};

/// Configuration parameters for [`extrude_profile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtrudeConfig {
    /// Total extrusion distance along the profile plane normal (`> 0.0`).
    pub distance: f64,
    /// When `true`, extrudes symmetrically across `[-distance / 2, +distance / 2]`.
    pub symmetric: bool,
    /// Originating modeling feature and step recorded in [`EvolutionHistory`].
    pub origin: OriginFeature,
}

impl ExtrudeConfig {
    /// Creates an [`ExtrudeConfig`].
    #[inline]
    pub const fn new(distance: f64, symmetric: bool, origin: OriginFeature) -> Self {
        Self {
            distance,
            symmetric,
            origin,
        }
    }
}

struct LoopExtrudeData {
    bot_origin: [f64; 3],
    top_origin: [f64; 3],
    bot_coedges: Vec<(EdgeId, bool)>,
    top_coedges: Vec<(EdgeId, bool)>,
    side_faces: Vec<FaceId>,
}

struct ExtrudeContext<'a> {
    shell_id: ShellId,
    prof: &'a Profile2d,
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    w_axis: [f64; 3],
    z0: f64,
    height: f64,
    exact_ctx: Option<&'a ExactExtrudePlanes>,
    origin: OriginFeature,
}

struct ExactExtrudePlanes {
    bot_plane: ExactPlane,
    top_plane: ExactPlane,
    drop_axis: usize,
    delta_rat: [ExactRational; 3],
}

/// Extrudes a closed 2D [`Profile2d`] (outer loop plus arbitrary disjoint holes) into a closed
/// manifold B-Rep [`Solid`] inside `model`, returning `(SolidId, EvolutionHistory)`.
///
/// Linear segments and end caps produce exact `Surface::Plane` faces (carrying `ExactPlane`
/// when the profile is linear-only); `Arc` and `Circle` segments produce exact `Surface::Cylinder`
/// faces; `Nurbs` segments produce exact ruled `Surface::Nurbs` faces via `NurbsSurface::extrude_curve`.
pub fn extrude_profile(
    model: &mut BrepModel,
    profile: &Profile2d,
    config: ExtrudeConfig,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if !config.distance.is_finite() || config.distance <= DEGEN_LEN_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "extrusion distance must be finite and positive, got {}",
            config.distance
        )));
    }

    let prof = profile.validate_and_normalize()?;
    let u_axis = prof.u_axis;
    let v_axis = prof.v_axis;
    let w_axis = prof.plane_normal()?;

    let (z0, z1) = if config.symmetric {
        (-0.5 * config.distance, 0.5 * config.distance)
    } else {
        (0.0, config.distance)
    };
    let height = z1 - z0;

    let is_linear_only = is_loop_linear(&prof.outer) && prof.holes.iter().all(is_loop_linear);
    let exact_ctx = if is_linear_only {
        Some(build_exact_extrude_planes(&prof, w_axis, z0, height)?)
    } else {
        None
    };

    let solid_id = model.solids.insert(Solid {
        outer_shell: ShellId::new(0, 0),
        inner_shells: Vec::new(),
    });
    let shell_id = model.shells.insert(Shell {
        solid: solid_id,
        faces: Vec::new(),
    });
    if let Some(s) = model.solids.get_mut(solid_id) {
        s.outer_shell = shell_id;
    }

    let mut face_roles: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    let mut edge_roles: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    let mut vertex_roles: BTreeMap<VertexId, PersistentRef> = BTreeMap::new();

    let mut shell_faces = Vec::new();

    let ctx = ExtrudeContext {
        shell_id,
        prof: &prof,
        u_axis,
        v_axis,
        w_axis,
        z0,
        height,
        exact_ctx: exact_ctx.as_ref(),
        origin: config.origin,
    };

    let outer_data = build_loop_walls(
        model,
        &ctx,
        &prof.outer,
        &mut face_roles,
        &mut edge_roles,
        &mut vertex_roles,
    )?;

    let mut hole_datas = Vec::with_capacity(prof.holes.len());
    for hole in &prof.holes {
        let hd = build_loop_walls(
            model,
            &ctx,
            hole,
            &mut face_roles,
            &mut edge_roles,
            &mut vertex_roles,
        )?;
        hole_datas.push(hd);
    }

    // Start cap (normal -w_axis).
    let bot_surf = Surface::plane_with_u(outer_data.bot_origin, neg3(w_axis), u_axis)?;
    let bot_exact = exact_ctx.as_ref().map(|ex| ex.bot_plane.clone());
    let bot_outer: Vec<(EdgeId, bool)> = outer_data
        .bot_coedges
        .iter()
        .rev()
        .map(|&(eid, _)| (eid, false))
        .collect();
    let cap_start_face = model.insert_planar_face(shell_id, bot_surf, bot_exact, &bot_outer)?;
    for hd in &hole_datas {
        let hole_rev: Vec<(EdgeId, bool)> = hd
            .bot_coedges
            .iter()
            .rev()
            .map(|&(eid, _)| (eid, false))
            .collect();
        let in_lid = model.add_loop_from_edges(cap_start_face, false, &hole_rev)?;
        if let Some(f) = model.faces.get_mut(cap_start_face) {
            f.inner_loops.push(in_lid);
        }
    }
    face_roles.insert(
        cap_start_face,
        PersistentRef::root(
            config.origin,
            EntityKind::Face,
            LocalRole::CapStart { index: 0 },
        ),
    );
    shell_faces.push(cap_start_face);

    // End cap (normal +w_axis).
    let top_surf = Surface::plane_with_u(outer_data.top_origin, w_axis, u_axis)?;
    let top_exact = exact_ctx.as_ref().map(|ex| ex.top_plane.clone());
    let cap_end_face =
        model.insert_planar_face(shell_id, top_surf, top_exact, &outer_data.top_coedges)?;
    for hd in &hole_datas {
        let in_lid = model.add_loop_from_edges(cap_end_face, false, &hd.top_coedges)?;
        if let Some(f) = model.faces.get_mut(cap_end_face) {
            f.inner_loops.push(in_lid);
        }
    }
    face_roles.insert(
        cap_end_face,
        PersistentRef::root(
            config.origin,
            EntityKind::Face,
            LocalRole::CapEnd { index: 0 },
        ),
    );
    shell_faces.push(cap_end_face);

    shell_faces.extend(outer_data.side_faces);
    for hd in hole_datas {
        shell_faces.extend(hd.side_faces);
    }

    if let Some(sh) = model.shells.get_mut(shell_id) {
        sh.faces = shell_faces;
    }

    let _ = model.check_manifold_and_euler(solid_id)?;
    let history = record_solid_ptn(model, solid_id, &face_roles, &edge_roles, &vertex_roles)?;
    Ok((solid_id, history))
}

#[inline]
fn is_loop_linear(lp: &ProfileLoop2d) -> bool {
    lp.segments
        .iter()
        .all(|s| matches!(s, ProfileSegment2d::Line { .. }))
}

fn build_exact_extrude_planes(
    prof: &Profile2d,
    w_axis: [f64; 3],
    z0: f64,
    height: f64,
) -> Result<ExactExtrudePlanes, BrepError> {
    let p_bot = prof.lift_point([0.0, 0.0], z0)?;
    let p_bot_rat = to_exact_point3(p_bot)?;
    let w_rat = to_exact_point3(w_axis)?;
    let neg_w_rat = [-&w_rat[0], -&w_rat[1], -&w_rat[2]];
    let bot_plane = ExactPlane::from_point_normal(&p_bot_rat, &neg_w_rat)?;

    let mut drop_axis = 0usize;
    let mut best = w_rat[0].abs();
    for (idx, comp) in w_rat.iter().enumerate().skip(1) {
        let cand = comp.abs();
        if cand > best {
            best = cand;
            drop_axis = idx;
        }
    }
    if best.is_zero() {
        return Err(BrepError::DegenerateTopology(
            "zero normal in exact extrude plane".to_string(),
        ));
    }

    let h_rat = ExactRational::from_f64(height)?;
    let delta_rat = [&w_rat[0] * &h_rat, &w_rat[1] * &h_rat, &w_rat[2] * &h_rat];
    let p_top_rat = [
        &p_bot_rat[0] + &delta_rat[0],
        &p_bot_rat[1] + &delta_rat[1],
        &p_bot_rat[2] + &delta_rat[2],
    ];
    let top_plane = ExactPlane::from_point_normal(&p_top_rat, &w_rat)?;

    Ok(ExactExtrudePlanes {
        bot_plane,
        top_plane,
        drop_axis,
        delta_rat,
    })
}

fn to_exact_point3(p: [f64; 3]) -> Result<[ExactRational; 3], BrepError> {
    Ok([
        ExactRational::from_f64(p[0])?,
        ExactRational::from_f64(p[1])?,
        ExactRational::from_f64(p[2])?,
    ])
}

fn lift_point_onto_exact_plane(
    plane: &ExactPlane,
    drop_axis: usize,
    p_f64: [f64; 3],
) -> Result<[ExactRational; 3], BrepError> {
    let mut q = to_exact_point3(p_f64)?;
    let u_ax = (drop_axis + 1) % 3;
    let v_ax = (drop_axis + 2) % 3;
    let rhs =
        -(&plane.d + &(&(&plane.normal[u_ax] * &q[u_ax]) + &(&plane.normal[v_ax] * &q[v_ax])));
    q[drop_axis] = rhs.checked_div(&plane.normal[drop_axis])?;
    Ok(q)
}

fn build_loop_walls(
    model: &mut BrepModel,
    ctx: &ExtrudeContext<'_>,
    lp: &ProfileLoop2d,
    face_roles: &mut BTreeMap<FaceId, PersistentRef>,
    edge_roles: &mut BTreeMap<EdgeId, PersistentRef>,
    vertex_roles: &mut BTreeMap<VertexId, PersistentRef>,
) -> Result<LoopExtrudeData, BrepError> {
    let w_axis = ctx.w_axis;
    let z0 = ctx.z0;
    let height = ctx.height;
    let z1 = z0 + height;
    let n = lp.segments.len();

    let mut bot_verts = Vec::with_capacity(n);
    let mut top_verts = Vec::with_capacity(n);
    let mut vert_edges = Vec::with_capacity(n);

    for (i, seg) in lp.segments.iter().enumerate() {
        let prev_seg = &lp.segments[(i + n - 1) % n];
        let p_prev_end = prev_seg.end_point()?;
        let p_cur_start = seg.start_point()?;
        let uv_mid = [
            0.5 * (p_prev_end[0] + p_cur_start[0]),
            0.5 * (p_prev_end[1] + p_cur_start[1]),
        ];

        let (vb, vt) = if let Some(ex) = ctx.exact_ctx {
            let p_bot_f64 = ctx.prof.lift_point(uv_mid, z0)?;
            let pb_rat = lift_point_onto_exact_plane(&ex.bot_plane, ex.drop_axis, p_bot_f64)?;
            let pt_rat = [
                &pb_rat[0] + &ex.delta_rat[0],
                &pb_rat[1] + &ex.delta_rat[1],
                &pb_rat[2] + &ex.delta_rat[2],
            ];
            (
                model.add_vertex_exact(pb_rat),
                model.add_vertex_exact(pt_rat),
            )
        } else {
            let pb = ctx.prof.lift_point(uv_mid, z0)?;
            let pt = ctx.prof.lift_point(uv_mid, z1)?;
            (model.add_vertex(pb)?, model.add_vertex(pt)?)
        };

        let e_v = insert_line_edge(model, vb, vt)?;

        let seg_id = lp.segment_ids[i];
        vertex_roles.entry(vb).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Vertex,
                LocalRole::CapStart { index: seg_id },
            )
        });
        vertex_roles.entry(vt).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Vertex,
                LocalRole::CapEnd { index: seg_id },
            )
        });
        edge_roles.entry(e_v).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Edge,
                LocalRole::Side { index: seg_id },
            )
        });

        bot_verts.push(vb);
        top_verts.push(vt);
        vert_edges.push(e_v);
    }

    let &first_bot = bot_verts.first().ok_or_else(|| {
        BrepError::DegenerateTopology("empty profile loop in extrusion".to_string())
    })?;
    let &first_top = top_verts.first().ok_or_else(|| {
        BrepError::DegenerateTopology("empty profile loop in extrusion".to_string())
    })?;
    let bot_origin = model.vertex_point(first_bot)?;
    let top_origin = model.vertex_point(first_top)?;

    let mut bot_coedges = Vec::with_capacity(n);
    let mut top_coedges = Vec::with_capacity(n);
    let mut side_faces = Vec::with_capacity(n);

    for (i, seg) in lp.segments.iter().enumerate() {
        let next = (i + 1) % n;
        let seg_id = lp.segment_ids[i];
        let vb0 = bot_verts[i];
        let vb1 = bot_verts[next];
        let vt0 = top_verts[i];
        let vt1 = top_verts[next];
        let ev0 = vert_edges[i];
        let ev1 = vert_edges[next];

        let (e_bot, e_top, side_face) = match seg {
            ProfileSegment2d::Line { .. } => {
                let pb0 = model.vertex_point(vb0)?;
                let pb1 = model.vertex_point(vb1)?;
                let d_bot = sub3(pb1, pb0);
                let e_bot = insert_line_edge(model, vb0, vb1)?;
                let e_top = insert_line_edge(model, vt0, vt1)?;

                let side_normal = cross3(d_bot, w_axis);
                let side_surf = Surface::plane_with_u(pb0, side_normal, d_bot)?;
                let side_exact = if ctx.exact_ctx.is_some() {
                    Some(ExactPlane::from_three_points(
                        model.vertex_exact_ref(vb0)?,
                        model.vertex_exact_ref(vb1)?,
                        model.vertex_exact_ref(vt0)?,
                    )?)
                } else {
                    None
                };
                let f_side = model.insert_planar_face(
                    ctx.shell_id,
                    side_surf,
                    side_exact,
                    &[(e_bot, true), (ev1, true), (e_top, false), (ev0, false)],
                )?;
                (e_bot, e_top, f_side)
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => build_extruded_arc_face(
                model,
                ctx,
                *center,
                *radius,
                *start_angle,
                *sweep,
                (vb0, vb1, vt0, vt1, ev0, ev1),
            )?,
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                let sweep = if *ccw { TAU } else { -TAU };
                build_extruded_arc_face(
                    model,
                    ctx,
                    *center,
                    *radius,
                    0.0,
                    sweep,
                    (vb0, vb1, vt0, vt1, ev0, ev1),
                )?
            }
            ProfileSegment2d::Nurbs(nc2) => {
                build_extruded_nurbs_face(model, ctx, nc2, (vb0, vb1, vt0, vt1, ev0, ev1))?
            }
        };

        edge_roles.entry(e_bot).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Edge,
                LocalRole::CapStart { index: seg_id },
            )
        });
        edge_roles.entry(e_top).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Edge,
                LocalRole::CapEnd { index: seg_id },
            )
        });
        face_roles.entry(side_face).or_insert_with(|| {
            PersistentRef::root(
                ctx.origin,
                EntityKind::Face,
                LocalRole::Side { index: seg_id },
            )
        });

        bot_coedges.push((e_bot, true));
        top_coedges.push((e_top, true));
        side_faces.push(side_face);
    }

    Ok(LoopExtrudeData {
        bot_origin,
        top_origin,
        bot_coedges,
        top_coedges,
        side_faces,
    })
}

fn build_extruded_arc_face(
    model: &mut BrepModel,
    ctx: &ExtrudeContext<'_>,
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
    topo: (VertexId, VertexId, VertexId, VertexId, EdgeId, EdgeId),
) -> Result<(EdgeId, EdgeId, FaceId), BrepError> {
    let u_axis = ctx.u_axis;
    let v_axis = ctx.v_axis;
    let w_axis = ctx.w_axis;
    let z0 = ctx.z0;
    let height = ctx.height;
    let z1 = z0 + height;
    let (vb0, vb1, vt0, vt1, ev0, ev1) = topo;

    let c_bot = ctx.prof.lift_point(center, z0)?;
    let c_top = ctx.prof.lift_point(center, z1)?;
    let (sa, ca) = start_angle.sin_cos();
    let ref_dir = add3(scale3(u_axis, ca), scale3(v_axis, sa));
    let abs_sweep = sweep.abs();
    let is_ccw = sweep > 0.0;
    let circle_axis = if is_ccw { w_axis } else { neg3(w_axis) };

    let c_bot_3d = Curve::circle(c_bot, circle_axis, Some(ref_dir), radius)?;
    let c_top_3d = Curve::circle(c_top, circle_axis, Some(ref_dir), radius)?;
    let e_bot = model.edges.insert(Edge {
        start: vb0,
        end: vb1,
        curve: c_bot_3d,
        t_range: (0.0, abs_sweep),
        radial_head: None,
    });
    let e_top = model.edges.insert(Edge {
        start: vt0,
        end: vt1,
        curve: c_top_3d,
        t_range: (0.0, abs_sweep),
        radial_head: None,
    });

    let cyl_surf = Surface::cylinder(c_bot, w_axis, Some(ref_dir), radius)?;
    let (pc_bot, pc_ev1, pc_top, pc_ev0) = if is_ccw {
        (
            Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [1.0, 0.0],
            },
            Curve2d::Line {
                origin: [abs_sweep, 0.0],
                dir: [0.0, 1.0],
            },
            Curve2d::Line {
                origin: [0.0, height],
                dir: [1.0, 0.0],
            },
            Curve2d::Line {
                origin: [0.0, 0.0],
                dir: [0.0, 1.0],
            },
        )
    } else {
        (
            Curve2d::Line {
                origin: [TAU, 0.0],
                dir: [-1.0, 0.0],
            },
            Curve2d::Line {
                origin: [TAU - abs_sweep, 0.0],
                dir: [0.0, 1.0],
            },
            Curve2d::Line {
                origin: [TAU, height],
                dir: [-1.0, 0.0],
            },
            Curve2d::Line {
                origin: [TAU, 0.0],
                dir: [0.0, 1.0],
            },
        )
    };

    let f_side = model.insert_face_with_coedges(
        ctx.shell_id,
        cyl_surf,
        None,
        &[
            (e_bot, true, Some(pc_bot)),
            (ev1, true, Some(pc_ev1)),
            (e_top, false, Some(pc_top)),
            (ev0, false, Some(pc_ev0)),
        ],
    )?;
    if let Some(f) = model.faces.get_mut(f_side) {
        f.sense = is_ccw;
    }
    Ok((e_bot, e_top, f_side))
}

fn build_extruded_nurbs_face(
    model: &mut BrepModel,
    ctx: &ExtrudeContext<'_>,
    nc2: &NurbsCurve2d,
    topo: (VertexId, VertexId, VertexId, VertexId, EdgeId, EdgeId),
) -> Result<(EdgeId, EdgeId, FaceId), BrepError> {
    let u_axis = ctx.u_axis;
    let v_axis = ctx.v_axis;
    let w_axis = ctx.w_axis;
    let z0 = ctx.z0;
    let height = ctx.height;
    let (vb0, vb1, vt0, vt1, ev0, ev1) = topo;

    let base_pt = ctx.prof.lift_point([0.0, 0.0], z0)?;
    let ctrl_3d: Vec<[f64; 4]> = nc2
        .control_points()
        .iter()
        .map(|&[wu, wv, w]| {
            [
                w * base_pt[0] + wu * u_axis[0] + wv * v_axis[0],
                w * base_pt[1] + wu * u_axis[1] + wv * v_axis[1],
                w * base_pt[2] + wu * u_axis[2] + wv * v_axis[2],
                w,
            ]
        })
        .collect();

    let c_bot_3d = NurbsCurve::new(nc2.degree(), nc2.knots().to_vec(), ctrl_3d)?;
    let extrude_surf = NurbsSurface::extrude_curve(&c_bot_3d, w_axis, height)?;
    let c_top_3d = extrude_surf.isocurve_v(1.0)?;
    let (u0, u1) = nc2.domain();

    let e_bot = model.edges.insert(Edge {
        start: vb0,
        end: vb1,
        curve: Curve::Nurbs(c_bot_3d),
        t_range: (u0, u1),
        radial_head: None,
    });
    let e_top = model.edges.insert(Edge {
        start: vt0,
        end: vt1,
        curve: Curve::Nurbs(c_top_3d),
        t_range: (u0, u1),
        radial_head: None,
    });

    let inv_h = 1.0 / height;
    let f_side = model.insert_face_with_coedges(
        ctx.shell_id,
        Surface::nurbs(extrude_surf),
        None,
        &[
            (
                e_bot,
                true,
                Some(Curve2d::Line {
                    origin: [0.0, 0.0],
                    dir: [1.0, 0.0],
                }),
            ),
            (
                ev1,
                true,
                Some(Curve2d::Line {
                    origin: [u1, 0.0],
                    dir: [0.0, inv_h],
                }),
            ),
            (
                e_top,
                false,
                Some(Curve2d::Line {
                    origin: [0.0, 1.0],
                    dir: [1.0, 0.0],
                }),
            ),
            (
                ev0,
                false,
                Some(Curve2d::Line {
                    origin: [u0, 0.0],
                    dir: [0.0, inv_h],
                }),
            ),
        ],
    )?;
    Ok((e_bot, e_top, f_side))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use cadr_nurbs::NurbsCurve2d;

    use super::{ExtrudeConfig, extrude_profile};
    use crate::error::BrepError;
    use crate::generators::profile::{Profile2d, ProfileLoop2d, ProfileSegment2d};
    use crate::history::{
        DisambiguationStage, EntityKind, FaceQuery, LocalRole, OriginFeature, PersistentRef,
        ResolveStatus, resolve_face_in_model,
    };
    use crate::surface::SurfaceKind;
    use crate::topology::BrepModel;

    #[test]
    fn extrude_plate_with_rect_and_circular_holes_genus_two() -> Result<(), BrepError> {
        let outer = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [20.0, 0.0],
                },
                ProfileSegment2d::Line {
                    start: [20.0, 0.0],
                    end: [20.0, 12.0],
                },
                ProfileSegment2d::Line {
                    start: [20.0, 12.0],
                    end: [0.0, 12.0],
                },
                ProfileSegment2d::Line {
                    start: [0.0, 12.0],
                    end: [0.0, 0.0],
                },
            ],
            vec![0, 1, 2, 3],
        )?;
        let rect_hole = ProfileLoop2d::polygon(&[[2.0, 3.0], [6.0, 3.0], [6.0, 6.0], [2.0, 6.0]])?
            .with_segment_ids(vec![10, 11, 12, 13])?;
        let circ_hole = ProfileLoop2d::circle([14.0, 6.0], 2.0)?.with_segment_ids(vec![20])?;

        let profile = Profile2d::new(
            [1.0, -2.0, 0.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            outer,
            vec![rect_hole, circ_hole],
        )?;

        let mut model = BrepModel::new();
        let origin = OriginFeature::new(42, 0);
        let depth = 3.5;
        let (solid, hist) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(depth, true, origin),
        )?;

        let topo_rep = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo_rep.genus, 2);
        assert_eq!(topo_rep.inner_loops, 4);
        assert_eq!(topo_rep.shells, 1);

        let tol_rep = model.validate_tolerances(solid)?;
        assert!(tol_rep.is_exact);

        let expected_base_area = 20.0 * 12.0 - 4.0 * 3.0 - PI * 4.0;
        let expected_perim = 2.0 * (20.0 + 12.0) + 2.0 * (4.0 + 3.0) + 4.0 * PI;
        let expected_vol = expected_base_area * depth;
        let expected_surf_area = 2.0 * expected_base_area + expected_perim * depth;

        let props = model.mass_properties(solid, 1.0)?;
        assert!((props.volume - expected_vol).abs() < 1e-9);
        assert!((props.surface_area - expected_surf_area).abs() < 1e-9);
        assert!((props.bounding_box.0[2] - (0.5 - 0.5 * depth)).abs() < 1e-12);
        assert!((props.bounding_box.1[2] - (0.5 + 0.5 * depth)).abs() < 1e-12);

        for role in [
            LocalRole::CapStart { index: 0 },
            LocalRole::CapEnd { index: 0 },
            LocalRole::Side { index: 1 },
            LocalRole::Side { index: 12 },
            LocalRole::Side { index: 20 },
        ] {
            let pref = PersistentRef::root(origin, EntityKind::Face, role);
            let res = resolve_face_in_model(
                &model,
                std::slice::from_ref(&hist),
                &FaceQuery::from_ref(pref),
            )?;
            assert!(matches!(
                res,
                ResolveStatus::Resolved {
                    stage: DisambiguationStage::Unambiguous,
                    candidates: 1,
                    ..
                }
            ));
        }

        let cyl_res = resolve_face_in_model(
            &model,
            &[hist],
            &FaceQuery::from_ref(PersistentRef::root(
                origin,
                EntityKind::Face,
                LocalRole::Side { index: 20 },
            )),
        )?;
        let ResolveStatus::Resolved { id: cyl_face, .. } = cyl_res else {
            return Err(BrepError::BooleanError(
                "missing circular hole face".to_string(),
            ));
        };
        let f_cyl = model
            .faces
            .get(cyl_face)
            .ok_or_else(|| BrepError::InvalidEntityId("hole face".to_string()))?;
        assert_eq!(f_cyl.surface.kind(), SurfaceKind::Cylinder);
        assert!(!f_cyl.sense);
        Ok(())
    }

    #[test]
    fn extrude_nurbs_cam_and_slot_with_exact_volume_and_tolerances() -> Result<(), BrepError> {
        // Closed cam/slot combining Line bottom, Arc right end, quadratic Bezier top, Line left.
        // Quadratic Bezier y(x) = 2 + 4*t*(1-t) on x = 4*t has exact integral 4 * (8/3) = 32/3.
        let nurbs_top = NurbsCurve2d::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[[4.0, 2.0], [2.0, 4.0], [0.0, 2.0]],
            &[1.0, 1.0, 1.0],
        )?;
        let cam_loop = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [4.0, 0.0],
            },
            ProfileSegment2d::Arc {
                center: [4.0, 1.0],
                radius: 1.0,
                start_angle: -FRAC_PI_2,
                sweep: PI,
            },
            ProfileSegment2d::Nurbs(nurbs_top),
            ProfileSegment2d::Line {
                start: [0.0, 2.0],
                end: [0.0, 0.0],
            },
        ])?;
        let profile = Profile2d::xy(cam_loop, Vec::new())?;

        let mut model = BrepModel::new();
        let origin = OriginFeature::new(77, 0);
        let height = 2.5;
        let (solid, hist) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(height, false, origin),
        )?;

        let topo_rep = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo_rep.genus, 0);
        assert_eq!(topo_rep.faces, 6);
        assert!(model.validate_tolerances(solid)?.is_exact);

        let expected_area = 32.0 / 3.0 + 0.5 * PI * 1.0;
        let expected_vol = expected_area * height;
        let props = model.mass_properties(solid, 1.0)?;
        assert!((props.volume - expected_vol).abs() < 1e-9);

        let nurbs_res = resolve_face_in_model(
            &model,
            &[hist],
            &FaceQuery::from_ref(PersistentRef::root(
                origin,
                EntityKind::Face,
                LocalRole::Side { index: 2 },
            )),
        )?;
        let ResolveStatus::Resolved { id: nurbs_fid, .. } = nurbs_res else {
            return Err(BrepError::BooleanError("missing NURBS face".to_string()));
        };
        assert_eq!(
            model
                .faces
                .get(nurbs_fid)
                .ok_or_else(|| BrepError::InvalidEntityId("nurbs face".to_string()))?
                .surface
                .kind(),
            SurfaceKind::Nurbs
        );
        Ok(())
    }

    #[test]
    fn extrude_linear_only_populates_exact_planes_and_rejects_bad_distance() -> Result<(), BrepError>
    {
        let sq = ProfileLoop2d::polygon(&[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])?;
        let prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            sq,
            Vec::new(),
        )?;

        let mut model = BrepModel::new();
        assert!(
            extrude_profile(
                &mut model,
                &prof,
                ExtrudeConfig::new(0.0, false, OriginFeature::new(1, 0))
            )
            .is_err()
        );
        assert!(
            extrude_profile(
                &mut model,
                &prof,
                ExtrudeConfig::new(-2.0, false, OriginFeature::new(1, 0))
            )
            .is_err()
        );

        let (solid, _) = extrude_profile(
            &mut model,
            &prof,
            ExtrudeConfig::new(3.0, false, OriginFeature::new(1, 0)),
        )?;
        let props = model.mass_properties(solid, 1.0)?;
        assert!((props.volume - 12.0).abs() < 1e-9);
        assert!(model.validate_tolerances(solid)?.is_exact);
        for (_, face) in model.faces.iter() {
            assert!(face.exact_plane.is_some());
        }
        Ok(())
    }
}
