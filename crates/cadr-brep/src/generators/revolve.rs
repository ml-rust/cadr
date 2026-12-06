//! Solid revolution generator (`revolve_profile`) with exact analytic quadrics, NURBS, and PTN.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface, basis_funs, find_span};

use crate::arena::{EdgeId, FaceId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{EntityKind, EvolutionHistory, LocalRole, OriginFeature, PersistentRef};
use crate::surface::{
    Curve, Curve2d, Surface, add3, check_finite3, cross3, dot3, neg3, norm3, normalize3, scale3,
    sub3,
};
use crate::topology::{BrepModel, Edge, Shell, Solid};

use super::profile::{
    AXIS_ORTHO_TOL, CLOSURE_TOL, DEGEN_LEN_TOL, Profile2d, ProfileLoop2d, ProfileSegment2d,
    clamp_nurbs_param, insert_line_edge, record_solid_ptn,
};

/// Configuration parameters for [`revolve_profile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevolveConfig {
    /// Point lying on the axis of revolution.
    pub axis_origin: [f64; 3],
    /// Revolution axis direction vector (right-hand rotation around `+axis_dir`).
    pub axis_dir: [f64; 3],
    /// Angular revolution sweep in radians (`0 < angle <= TAU`).
    pub angle: f64,
    /// Originating modeling feature and step recorded in [`EvolutionHistory`].
    pub origin: OriginFeature,
}

impl RevolveConfig {
    /// Creates a [`RevolveConfig`].
    #[inline]
    pub const fn new(
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        angle: f64,
        origin: OriginFeature,
    ) -> Self {
        Self {
            axis_origin,
            axis_dir,
            angle,
            origin,
        }
    }
}

#[derive(Debug, Clone)]
enum RzGeom {
    OnAxis {
        z0: f64,
    },
    Line {
        r0: f64,
        z0: f64,
    },
    Arc {
        r_c: f64,
        z_c: f64,
        radius: f64,
        r0: f64,
        z0: f64,
        alpha_start: f64,
        sweep_rz: f64,
        is_circle: bool,
    },
    Nurbs {
        r0: f64,
        z0: f64,
        curve_3d: NurbsCurve,
    },
}

impl RzGeom {
    fn start_rz(&self) -> [f64; 2] {
        match self {
            Self::OnAxis { z0 } => [0.0, *z0],
            Self::Line { r0, z0 } | Self::Arc { r0, z0, .. } | Self::Nurbs { r0, z0, .. } => {
                [*r0, *z0]
            }
        }
    }
}

struct RevolveRoles {
    faces: BTreeMap<FaceId, PersistentRef>,
    edges: BTreeMap<EdgeId, PersistentRef>,
    vertices: BTreeMap<VertexId, PersistentRef>,
}

struct RevolveFrame {
    axis_origin: [f64; 3],
    r_dir: [f64; 3],
    theta_dir: [f64; 3],
    z_dir: [f64; 3],
    angle: f64,
    is_full: bool,
    origin: OriginFeature,
}

impl RevolveFrame {
    fn rz_to_3d(&self, r: f64, z: f64, theta: f64) -> [f64; 3] {
        let (s, c) = theta.sin_cos();
        let radial = add3(scale3(self.r_dir, c), scale3(self.theta_dir, s));
        add3(
            self.axis_origin,
            add3(scale3(self.z_dir, z), scale3(radial, r)),
        )
    }

    fn uv_to_rz(&self, prof: &Profile2d, uv: [f64; 2]) -> Result<[f64; 2], BrepError> {
        let p = prof.lift_point(uv, 0.0)?;
        let dp = sub3(p, self.axis_origin);
        let r_raw = dot3(dp, self.r_dir);
        let z = dot3(dp, self.z_dir);
        let r = if r_raw.abs() <= CLOSURE_TOL {
            0.0
        } else {
            r_raw
        };
        Ok([r, z])
    }
}

struct RimEdgeData {
    edge: EdgeId,
    is_nurbs_rim: bool,
}

struct LoopRevolveResult {
    cap_start_coedges: Vec<(EdgeId, bool)>,
    cap_end_coedges: Vec<(EdgeId, bool)>,
    faces: Vec<FaceId>,
}

/// Revolves a coplanar 2D [`Profile2d`] around `(config.axis_origin, config.axis_dir)` by
/// `config.angle` in `(0, TAU]`, returning `(SolidId, EvolutionHistory)`.
///
/// Analytic segments map to exact analytic surfaces (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`);
/// `Nurbs` segments (and arcs whose center lies across the axis with `r_c < 0`) map to
/// `Surface::Nurbs` via `NurbsSurface::revolve_curve`.
pub fn revolve_profile(
    model: &mut BrepModel,
    profile: &Profile2d,
    config: RevolveConfig,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    check_finite3(config.axis_origin, "revolve axis_origin")?;
    let z_dir = normalize3(config.axis_dir, "revolve axis_dir")?;
    if !config.angle.is_finite() || config.angle <= DEGEN_LEN_TOL || config.angle > TAU + 1e-12 {
        return Err(BrepError::DegenerateTopology(format!(
            "revolve angle must be finite in (0, TAU], got {}",
            config.angle
        )));
    }
    let angle = config.angle.min(TAU);
    let is_full = (angle - TAU).abs() <= 1e-12;

    let prof = profile.validate_and_normalize()?;
    let w_axis = prof.plane_normal()?;

    if dot3(z_dir, w_axis).abs() > AXIS_ORTHO_TOL {
        return Err(BrepError::DegenerateTopology(
            "revolve axis direction is not parallel to profile plane".to_string(),
        ));
    }
    if dot3(sub3(config.axis_origin, prof.plane_origin), w_axis).abs() > AXIS_ORTHO_TOL {
        return Err(BrepError::DegenerateTopology(
            "revolve axis does not lie in profile plane".to_string(),
        ));
    }

    let n_perp = normalize3(cross3(w_axis, z_dir), "revolve radial axis")?;
    let (min_s, max_s) = compute_profile_radial_bounds(&prof, config.axis_origin, n_perp)?;
    if min_s < -CLOSURE_TOL && max_s > CLOSURE_TOL {
        return Err(BrepError::DegenerateTopology(
            "revolve profile crosses the revolution axis".to_string(),
        ));
    }
    if min_s.abs() <= CLOSURE_TOL && max_s.abs() <= CLOSURE_TOL {
        return Err(BrepError::DegenerateTopology(
            "revolve profile lies entirely on the revolution axis".to_string(),
        ));
    }

    let r_dir = if max_s >= -min_s {
        n_perp
    } else {
        neg3(n_perp)
    };
    let theta_dir = normalize3(cross3(z_dir, r_dir), "revolve theta_dir")?;

    let frame = RevolveFrame {
        axis_origin: config.axis_origin,
        r_dir,
        theta_dir,
        z_dir,
        angle,
        is_full,
        origin: config.origin,
    };

    let det_uv_rz = dot3(prof.u_axis, r_dir) * dot3(prof.v_axis, z_dir)
        - dot3(prof.u_axis, z_dir) * dot3(prof.v_axis, r_dir);

    let solid_id = model.solids.insert(Solid {
        outer_shell: ShellId::new(0, 0),
        inner_shells: Vec::new(),
    });
    let outer_shell = model.shells.insert(Shell {
        solid: solid_id,
        faces: Vec::new(),
    });
    if let Some(s) = model.solids.get_mut(solid_id) {
        s.outer_shell = outer_shell;
    }

    let mut roles = RevolveRoles {
        faces: BTreeMap::new(),
        edges: BTreeMap::new(),
        vertices: BTreeMap::new(),
    };

    let outer_loop_rz = orient_loop_capstart(&prof.outer, det_uv_rz);
    let outer_res = revolve_single_loop(
        model,
        outer_shell,
        &prof,
        &outer_loop_rz,
        &frame,
        &mut roles,
    )?;

    let mut outer_faces = outer_res.faces;
    let mut hole_results = Vec::with_capacity(prof.holes.len());
    let mut inner_shells = Vec::new();

    for hole in &prof.holes {
        let hole_rz = orient_loop_capstart(hole, det_uv_rz);
        let target_shell = if is_full {
            let cav = model.shells.insert(Shell {
                solid: solid_id,
                faces: Vec::new(),
            });
            inner_shells.push(cav);
            cav
        } else {
            outer_shell
        };
        let hr = revolve_single_loop(model, target_shell, &prof, &hole_rz, &frame, &mut roles)?;
        if is_full {
            if let Some(sh) = model.shells.get_mut(target_shell) {
                sh.faces = hr.faces;
            }
        } else {
            outer_faces.extend(hr.faces.iter().copied());
            hole_results.push(hr);
        }
    }

    if !is_full {
        let cap_start_surf = Surface::plane_with_u(config.axis_origin, neg3(theta_dir), r_dir)?;
        let cap_start = model.insert_planar_face(
            outer_shell,
            cap_start_surf,
            None,
            &outer_res.cap_start_coedges,
        )?;
        for hr in &hole_results {
            let in_lid = model.add_loop_from_edges(cap_start, false, &hr.cap_start_coedges)?;
            if let Some(f) = model.faces.get_mut(cap_start) {
                f.inner_loops.push(in_lid);
            }
        }
        roles.faces.insert(
            cap_start,
            PersistentRef::root(
                config.origin,
                EntityKind::Face,
                LocalRole::CapStart { index: 0 },
            ),
        );
        outer_faces.push(cap_start);

        let r_end = add3(scale3(r_dir, angle.cos()), scale3(theta_dir, angle.sin()));
        let theta_end = sub3(scale3(theta_dir, angle.cos()), scale3(r_dir, angle.sin()));
        let cap_end_surf = Surface::plane_with_u(config.axis_origin, theta_end, r_end)?;
        let cap_end_outer: Vec<(EdgeId, bool)> =
            outer_res.cap_end_coedges.iter().rev().copied().collect();
        let cap_end = model.insert_planar_face(outer_shell, cap_end_surf, None, &cap_end_outer)?;
        for hr in &hole_results {
            let hr_end: Vec<(EdgeId, bool)> = hr.cap_end_coedges.iter().rev().copied().collect();
            let in_lid = model.add_loop_from_edges(cap_end, false, &hr_end)?;
            if let Some(f) = model.faces.get_mut(cap_end) {
                f.inner_loops.push(in_lid);
            }
        }
        roles.faces.insert(
            cap_end,
            PersistentRef::root(
                config.origin,
                EntityKind::Face,
                LocalRole::CapEnd { index: 0 },
            ),
        );
        outer_faces.push(cap_end);
    }

    if let Some(sh) = model.shells.get_mut(outer_shell) {
        sh.faces = outer_faces;
    }
    if let Some(s) = model.solids.get_mut(solid_id) {
        s.inner_shells = inner_shells;
    }

    let _ = model.check_manifold_and_euler(solid_id)?;
    let history = record_solid_ptn(model, solid_id, &roles.faces, &roles.edges, &roles.vertices)?;
    Ok((solid_id, history))
}

fn compute_profile_radial_bounds(
    prof: &Profile2d,
    axis_origin: [f64; 3],
    n_perp: [f64; 3],
) -> Result<(f64, f64), BrepError> {
    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    for lp in std::iter::once(&prof.outer).chain(prof.holes.iter()) {
        for seg in &lp.segments {
            let (t0, t1) = seg.domain();
            let samples = match seg {
                ProfileSegment2d::Line { .. } => 2usize,
                _ => 64usize,
            };
            for k in 0..=samples {
                let t = t0 + (t1 - t0) * ((k as f64) / (samples as f64));
                let p = prof.lift_point(seg.eval(t)?, 0.0)?;
                let s = dot3(sub3(p, axis_origin), n_perp);
                min_s = min_s.min(s);
                max_s = max_s.max(s);
            }
            if let ProfileSegment2d::Circle { center, radius, .. } = seg {
                let pc = prof.lift_point(*center, 0.0)?;
                let sc = dot3(sub3(pc, axis_origin), n_perp);
                min_s = min_s.min(sc - radius);
                max_s = max_s.max(sc + radius);
            }
        }
    }
    Ok((min_s, max_s))
}

#[inline]
fn orient_loop_capstart(lp: &ProfileLoop2d, det_uv_rz: f64) -> ProfileLoop2d {
    if det_uv_rz >= 0.0 {
        lp.clone()
    } else {
        lp.reversed()
    }
}

#[inline]
fn wrap_signed_pi(mut a: f64) -> f64 {
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

fn build_rz_geoms(
    prof: &Profile2d,
    lp: &ProfileLoop2d,
    frame: &RevolveFrame,
) -> Result<Vec<RzGeom>, BrepError> {
    let n = lp.segments.len();
    let mut out = Vec::with_capacity(n);
    for (i, seg) in lp.segments.iter().enumerate() {
        let prev_seg = &lp.segments[(i + n - 1) % n];
        let next_seg = &lp.segments[(i + 1) % n];
        let prev_end = prev_seg.end_point()?;
        let cur_start = seg.start_point()?;
        let cur_end = seg.end_point()?;
        let next_start = next_seg.start_point()?;
        let p_start_uv = [
            0.5 * (prev_end[0] + cur_start[0]),
            0.5 * (prev_end[1] + cur_start[1]),
        ];
        let p_end_uv = [
            0.5 * (cur_end[0] + next_start[0]),
            0.5 * (cur_end[1] + next_start[1]),
        ];
        let [r0, z0] = frame.uv_to_rz(prof, p_start_uv)?;
        let [r1, z1] = frame.uv_to_rz(prof, p_end_uv)?;

        let geom = match seg {
            ProfileSegment2d::Line { .. } => {
                if r0 <= CLOSURE_TOL && r1 <= CLOSURE_TOL {
                    RzGeom::OnAxis { z0 }
                } else {
                    RzGeom::Line { r0, z0 }
                }
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                sweep,
                ..
            } => {
                let [r_c_raw, z_c] = frame.uv_to_rz(prof, *center)?;
                let r_c = if r_c_raw.abs() <= 1e-12 { 0.0 } else { r_c_raw };
                let [rs, zs] = frame.uv_to_rz(prof, cur_start)?;
                let [rm, zm] = frame.uv_to_rz(prof, seg.eval(0.5)?)?;
                let alpha_start = (zs - z_c).atan2(rs - r_c);
                let alpha_mid = (zm - z_c).atan2(rm - r_c);
                let half = wrap_signed_pi(alpha_mid - alpha_start);
                let is_circle = (sweep.abs() - TAU).abs() <= CLOSURE_TOL;
                let sweep_rz = if is_circle {
                    circle_sweep_rz(prof, seg, frame, r_c, z_c, alpha_start)?
                } else {
                    2.0 * half
                };
                RzGeom::Arc {
                    r_c,
                    z_c,
                    radius: *radius,
                    r0,
                    z0,
                    alpha_start,
                    sweep_rz,
                    is_circle,
                }
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                let [r_c_raw, z_c] = frame.uv_to_rz(prof, *center)?;
                let r_c = if r_c_raw.abs() <= 1e-12 { 0.0 } else { r_c_raw };
                let [rs, zs] = frame.uv_to_rz(prof, cur_start)?;
                let alpha_start = (zs - z_c).atan2(rs - r_c);
                let sweep_rz = circle_sweep_rz(prof, seg, frame, r_c, z_c, alpha_start)?;
                RzGeom::Arc {
                    r_c,
                    z_c,
                    radius: *radius,
                    r0,
                    z0,
                    alpha_start,
                    sweep_rz,
                    is_circle: true,
                }
            }
            ProfileSegment2d::Nurbs(nc2) => {
                let c3 = lift_nurbs_to_theta0(prof, nc2, frame, [r0, z0], [r1, z1])?;
                let all_on_axis = c3.control_points().iter().all(|&[wx, wy, wz, w]| {
                    let p = [wx / w, wy / w, wz / w];
                    let dp = sub3(p, frame.axis_origin);
                    let r = norm3(sub3(dp, scale3(frame.z_dir, dot3(dp, frame.z_dir))));
                    r <= CLOSURE_TOL
                });
                if all_on_axis {
                    RzGeom::OnAxis { z0 }
                } else {
                    RzGeom::Nurbs {
                        r0,
                        z0,
                        curve_3d: c3,
                    }
                }
            }
        };
        out.push(geom);
    }
    Ok(out)
}

fn circle_sweep_rz(
    prof: &Profile2d,
    seg: &ProfileSegment2d,
    frame: &RevolveFrame,
    r_c: f64,
    z_c: f64,
    alpha_start: f64,
) -> Result<f64, BrepError> {
    let [rq, zq] = frame.uv_to_rz(prof, seg.eval(0.25)?)?;
    let quarter = wrap_signed_pi((zq - z_c).atan2(rq - r_c) - alpha_start);
    Ok(if quarter >= 0.0 { TAU } else { -TAU })
}

fn lift_nurbs_to_theta0(
    prof: &Profile2d,
    nc2: &NurbsCurve2d,
    frame: &RevolveFrame,
    start_rz: [f64; 2],
    end_rz: [f64; 2],
) -> Result<NurbsCurve, BrepError> {
    let base = prof.lift_point([0.0, 0.0], 0.0)?;
    let n_ctrl = nc2.control_points().len();
    let mut ctrl_3d: Vec<[f64; 4]> = nc2
        .control_points()
        .iter()
        .enumerate()
        .map(|(idx, &[wu, wv, w])| {
            if idx == 0 && start_rz[0] <= CLOSURE_TOL {
                let p = frame.rz_to_3d(0.0, start_rz[1], 0.0);
                [p[0] * w, p[1] * w, p[2] * w, w]
            } else if idx + 1 == n_ctrl && end_rz[0] <= CLOSURE_TOL {
                let p = frame.rz_to_3d(0.0, end_rz[1], 0.0);
                [p[0] * w, p[1] * w, p[2] * w, w]
            } else {
                [
                    w * base[0] + wu * prof.u_axis[0] + wv * prof.v_axis[0],
                    w * base[1] + wu * prof.u_axis[1] + wv * prof.v_axis[1],
                    w * base[2] + wu * prof.u_axis[2] + wv * prof.v_axis[2],
                    w,
                ]
            }
        })
        .collect();
    // Ensure closed-single-segment NURBS endpoints match identically if needed.
    if n_ctrl >= 2 && start_rz[0] <= CLOSURE_TOL && end_rz[0] <= CLOSURE_TOL {
        let p0 = frame.rz_to_3d(0.0, start_rz[1], 0.0);
        let w0 = ctrl_3d[0][3];
        ctrl_3d[0] = [p0[0] * w0, p0[1] * w0, p0[2] * w0, w0];
    }
    Ok(NurbsCurve::new(
        nc2.degree(),
        nc2.knots().to_vec(),
        ctrl_3d,
    )?)
}

struct RevolveVertexCache<'a> {
    frame: &'a RevolveFrame,
    segment_ids: &'a [u32],
    start_opts: Vec<Option<VertexId>>,
    end_opts: Vec<Option<VertexId>>,
    vertex_roles: &'a mut BTreeMap<VertexId, PersistentRef>,
}

impl<'a> RevolveVertexCache<'a> {
    fn new(
        frame: &'a RevolveFrame,
        segment_ids: &'a [u32],
        vertex_roles: &'a mut BTreeMap<VertexId, PersistentRef>,
    ) -> Self {
        let n = segment_ids.len();
        Self {
            frame,
            segment_ids,
            start_opts: vec![None; n],
            end_opts: vec![None; n],
            vertex_roles,
        }
    }

    fn get_or_insert_start(
        &mut self,
        model: &mut BrepModel,
        idx: usize,
        rz: [f64; 2],
    ) -> Result<VertexId, BrepError> {
        if let Some(vid) = self.start_opts[idx] {
            return Ok(vid);
        }
        let pt = self.frame.rz_to_3d(rz[0], rz[1], 0.0);
        let vid = model.add_vertex(pt)?;
        let seg_id = self.segment_ids[idx];
        let role = if rz[0] <= CLOSURE_TOL {
            LocalRole::Apex { index: seg_id }
        } else if self.frame.is_full {
            LocalRole::Seam { index: seg_id }
        } else {
            LocalRole::CapStart { index: seg_id }
        };
        self.vertex_roles
            .entry(vid)
            .or_insert_with(|| PersistentRef::root(self.frame.origin, EntityKind::Vertex, role));
        self.start_opts[idx] = Some(vid);
        if rz[0] <= CLOSURE_TOL || self.frame.is_full {
            self.end_opts[idx] = Some(vid);
        }
        Ok(vid)
    }

    fn get_or_insert_end(
        &mut self,
        model: &mut BrepModel,
        idx: usize,
        rz: [f64; 2],
    ) -> Result<VertexId, BrepError> {
        if rz[0] <= CLOSURE_TOL || self.frame.is_full {
            return self.get_or_insert_start(model, idx, rz);
        }
        if let Some(vid) = self.end_opts[idx] {
            return Ok(vid);
        }
        let pt = self.frame.rz_to_3d(rz[0], rz[1], self.frame.angle);
        let vid = model.add_vertex(pt)?;
        let seg_id = self.segment_ids[idx];
        self.vertex_roles.entry(vid).or_insert_with(|| {
            PersistentRef::root(
                self.frame.origin,
                EntityKind::Vertex,
                LocalRole::CapEnd { index: seg_id },
            )
        });
        self.end_opts[idx] = Some(vid);
        Ok(vid)
    }
}

fn revolve_single_loop(
    model: &mut BrepModel,
    shell_id: ShellId,
    prof: &Profile2d,
    lp: &ProfileLoop2d,
    frame: &RevolveFrame,
    roles: &mut RevolveRoles,
) -> Result<LoopRevolveResult, BrepError> {
    let face_roles = &mut roles.faces;
    let edge_roles = &mut roles.edges;
    let geoms = build_rz_geoms(prof, lp, frame)?;
    let n = geoms.len();
    let mut verts = RevolveVertexCache::new(frame, &lp.segment_ids, &mut roles.vertices);

    // Pre-build NurbsSurface objects so any shared rim edge can use exact `isocurve_u`.
    let mut nurbs_surfs: Vec<Option<NurbsSurface>> = vec![None; n];
    for (i, g) in geoms.iter().enumerate() {
        match g {
            RzGeom::Nurbs { curve_3d, .. } => {
                nurbs_surfs[i] = Some(NurbsSurface::revolve_curve(
                    curve_3d,
                    frame.axis_origin,
                    frame.z_dir,
                    frame.angle,
                )?);
            }
            RzGeom::Arc {
                r_c,
                z_c,
                radius,
                alpha_start,
                sweep_rz,
                ..
            } if *r_c < -CLOSURE_TOL => {
                let c3_center = frame.rz_to_3d(*r_c, *z_c, 0.0);
                let arc_3d = NurbsCurve::circle_arc(
                    c3_center,
                    frame.r_dir,
                    frame.z_dir,
                    *radius,
                    *alpha_start,
                    *sweep_rz,
                )?;
                nurbs_surfs[i] = Some(NurbsSurface::revolve_curve(
                    &arc_3d,
                    frame.axis_origin,
                    frame.z_dir,
                    frame.angle,
                )?);
            }
            _ => {}
        }
    }

    // Build rim edges for every off-axis vertex `i`.
    let mut rim_edges: Vec<Option<RimEdgeData>> = Vec::with_capacity(n);
    for (i, g) in geoms.iter().enumerate() {
        let [r_i, z_i] = g.start_rz();
        if r_i <= CLOSURE_TOL {
            rim_edges.push(None);
            continue;
        }
        let vs = verts.get_or_insert_start(model, i, [r_i, z_i])?;
        let ve = verts.get_or_insert_end(model, i, [r_i, z_i])?;
        let prev = (i + n - 1) % n;

        let nurbs_iso = nurbs_surfs[i]
            .as_ref()
            .map(|ns| (ns, ns.domain_u().0))
            .or_else(|| nurbs_surfs[prev].as_ref().map(|ns| (ns, ns.domain_u().1)));
        let rim = if let Some((ns, u_param)) = nurbs_iso {
            let iso = ns.isocurve_u(u_param)?;
            let eid = model.edges.insert(Edge {
                start: vs,
                end: ve,
                curve: Curve::Nurbs(iso),
                t_range: (0.0, 1.0),
                radial_head: None,
            });
            RimEdgeData {
                edge: eid,
                is_nurbs_rim: true,
            }
        } else {
            let center_i = add3(frame.axis_origin, scale3(frame.z_dir, z_i));
            let eid = model.edges.insert(Edge {
                start: vs,
                end: ve,
                curve: Curve::circle(center_i, frame.z_dir, Some(frame.r_dir), r_i)?,
                t_range: (0.0, frame.angle),
                radial_head: None,
            });
            RimEdgeData {
                edge: eid,
                is_nurbs_rim: false,
            }
        };

        let seg_id = lp.segment_ids[i];
        edge_roles.entry(rim.edge).or_insert_with(|| {
            PersistentRef::root(
                frame.origin,
                EntityKind::Edge,
                LocalRole::Side { index: seg_id },
            )
        });
        rim_edges.push(Some(rim));
    }

    // Build cap/seam edges and faces for each segment `i`.
    let mut cap_coedges = CapCoedgeLists {
        start: Vec::new(),
        end: Vec::new(),
    };
    let mut faces = Vec::new();

    for (i, g) in geoms.iter().enumerate() {
        let next = (i + 1) % n;
        let seg_id = lp.segment_ids[i];
        let [r0, z0] = g.start_rz();
        let [r1, z1] = geoms[next].start_rz();

        let maybe_fid = match g {
            RzGeom::OnAxis { .. } => {
                if !frame.is_full {
                    let vs0 = verts.get_or_insert_start(model, i, [0.0, z0])?;
                    let vs1 = verts.get_or_insert_start(model, next, [0.0, z1])?;
                    let e_axis = insert_line_edge(model, vs0, vs1)?;
                    edge_roles.entry(e_axis).or_insert_with(|| {
                        PersistentRef::root(
                            frame.origin,
                            EntityKind::Edge,
                            LocalRole::Seam { index: seg_id },
                        )
                    });
                    cap_coedges.start.push((e_axis, true));
                    cap_coedges.end.push((e_axis, false));
                }
                None
            }
            RzGeom::Line { .. }
                if frame.is_full && (z1 - z0).abs() <= CLOSURE_TOL * (r1 - r0).abs().max(1.0) =>
            {
                let z_avg = 0.5 * (z0 + z1);
                let n_plane = if r1 > r0 {
                    neg3(frame.z_dir)
                } else {
                    frame.z_dir
                };
                let plane_origin = add3(frame.axis_origin, scale3(frame.z_dir, z_avg));
                let surf = Surface::plane_with_u(plane_origin, n_plane, frame.r_dir)?;
                let outer_sense = r1 < r0;

                let (rim_outer, rim_inner) = if r1 > r0 {
                    (rim_edges[next].as_ref(), rim_edges[i].as_ref())
                } else {
                    (rim_edges[i].as_ref(), rim_edges[next].as_ref())
                };
                let Some(outer_rim) = rim_outer else {
                    return Err(BrepError::DegenerateTopology(
                        "full-revolve planar disk missing outer rim edge".to_string(),
                    ));
                };
                let fid = model.insert_planar_face(
                    shell_id,
                    surf,
                    None,
                    &[(outer_rim.edge, outer_sense)],
                )?;
                if let Some(inner_rim) = rim_inner {
                    let in_lid =
                        model.add_loop_from_edges(fid, false, &[(inner_rim.edge, !outer_sense)])?;
                    if let Some(f) = model.faces.get_mut(fid) {
                        f.inner_loops.push(in_lid);
                    }
                }
                Some(fid)
            }
            RzGeom::Line { .. } if (z1 - z0).abs() <= CLOSURE_TOL * (r1 - r0).abs().max(1.0) => {
                // Partial revolve planar sector (!frame.is_full).
                let vs0 = verts.get_or_insert_start(model, i, [r0, z0])?;
                let vs1 = verts.get_or_insert_start(model, next, [r1, z1])?;
                let ve0 = verts.get_or_insert_end(model, i, [r0, z0])?;
                let ve1 = verts.get_or_insert_end(model, next, [r1, z1])?;

                let e_start = insert_line_edge(model, vs0, vs1)?;
                let e_end = insert_line_edge(model, ve0, ve1)?;
                record_cap_edge_roles(frame.origin, seg_id, e_start, Some(e_end), edge_roles);
                cap_coedges.start.push((e_start, true));
                cap_coedges.end.push((e_end, false));

                let z_avg = 0.5 * (z0 + z1);
                let n_plane = if r1 > r0 {
                    neg3(frame.z_dir)
                } else {
                    frame.z_dir
                };
                let plane_origin = add3(frame.axis_origin, scale3(frame.z_dir, z_avg));
                let surf = Surface::plane_with_u(plane_origin, n_plane, frame.r_dir)?;
                let mut edges_loop = Vec::with_capacity(4);
                if let Some(r_s) = &rim_edges[i] {
                    edges_loop.push((r_s.edge, true));
                }
                edges_loop.push((e_end, true));
                if let Some(r_e) = &rim_edges[next] {
                    edges_loop.push((r_e.edge, false));
                }
                edges_loop.push((e_start, false));
                Some(model.insert_planar_face(shell_id, surf, None, &edges_loop)?)
            }
            RzGeom::Line { .. } => {
                // Cylinder (parallel) or Cone (oblique).
                let dr = r1 - r0;
                let dz = z1 - z0;
                let seg_len = dr.hypot(dz);
                let vs0 = verts.get_or_insert_start(model, i, [r0, z0])?;
                let vs1 = verts.get_or_insert_start(model, next, [r1, z1])?;
                let e_start = insert_line_edge(model, vs0, vs1)?;
                let e_end = if frame.is_full {
                    e_start
                } else {
                    let ve0 = verts.get_or_insert_end(model, i, [r0, z0])?;
                    let ve1 = verts.get_or_insert_end(model, next, [r1, z1])?;
                    insert_line_edge(model, ve0, ve1)?
                };
                record_cap_edge_roles(
                    frame.origin,
                    seg_id,
                    e_start,
                    (!frame.is_full).then_some(e_end),
                    edge_roles,
                );
                if !frame.is_full {
                    cap_coedges.start.push((e_start, true));
                    cap_coedges.end.push((e_end, false));
                }

                let (face_sense, fid) = if dr.abs() <= 1e-12 * seg_len {
                    // Cylinder.
                    let radius = 0.5 * (r0 + r1);
                    let z_lo = z0.min(z1);
                    let h = dz.abs();
                    let is_up = dz > 0.0;
                    let v_start = if is_up { 0.0 } else { h };
                    let v_end = if is_up { h } else { 0.0 };
                    let dv_dt = if is_up { 1.0 } else { -1.0 };
                    let cyl_origin = add3(frame.axis_origin, scale3(frame.z_dir, z_lo));
                    let cyl_surf =
                        Surface::cylinder(cyl_origin, frame.z_dir, Some(frame.r_dir), radius)?;
                    let coedges = build_quadric_coedges(
                        frame.angle,
                        (0.0, 1.0),
                        (v_start, v_end, dv_dt),
                        (rim_edges[i].as_ref(), rim_edges[next].as_ref()),
                        (e_start, e_end),
                    )?;
                    let fid = model.insert_face_with_coedges(shell_id, cyl_surf, None, &coedges)?;
                    (is_up, fid)
                } else {
                    // Cone.
                    let z_apex = z0 - r0 * dz / dr;
                    let half_angle = dr.abs().atan2(dz.abs());
                    let z_mid = 0.5 * (z0 + z1);
                    let opens_pos = z_mid > z_apex;
                    let cone_axis = if opens_pos {
                        frame.z_dir
                    } else {
                        neg3(frame.z_dir)
                    };
                    let apex = add3(frame.axis_origin, scale3(frame.z_dir, z_apex));
                    let cone_surf = Surface::cone(apex, cone_axis, Some(frame.r_dir), half_angle)?;

                    let v_start = r0.hypot(z0 - z_apex);
                    let v_end = r1.hypot(z1 - z_apex);
                    let dv_dt = (v_end - v_start) / seg_len;
                    let (u_orig, u_dir) = if opens_pos { (0.0, 1.0) } else { (TAU, -1.0) };

                    let n_cone_0 = sub3(
                        scale3(frame.r_dir, half_angle.cos()),
                        scale3(cone_axis, half_angle.sin()),
                    );
                    let t_cap = normalize3(
                        add3(scale3(frame.r_dir, dr), scale3(frame.z_dir, dz)),
                        "cone cap tangent",
                    )?;
                    let n_out_0 = cross3(frame.theta_dir, t_cap);
                    let sense = dot3(n_cone_0, n_out_0) > 0.0;

                    let coedges = build_quadric_coedges(
                        frame.angle,
                        (u_orig, u_dir),
                        (v_start, v_end, dv_dt),
                        (rim_edges[i].as_ref(), rim_edges[next].as_ref()),
                        (e_start, e_end),
                    )?;
                    let fid =
                        model.insert_face_with_coedges(shell_id, cone_surf, None, &coedges)?;
                    (sense, fid)
                };
                if let Some(f) = model.faces.get_mut(fid) {
                    f.sense = face_sense;
                }
                Some(fid)
            }
            RzGeom::Arc {
                r_c,
                z_c,
                radius,
                alpha_start,
                sweep_rz,
                is_circle,
                ..
            } => {
                if let Some(ns) = &nurbs_surfs[i] {
                    let spec = NurbsRevolveSpec {
                        ns,
                        i,
                        next,
                        seg_id,
                        rz0: [r0, z0],
                        rz1: [r1, z1],
                        rim_start: rim_edges[i].as_ref(),
                        rim_end: rim_edges[next].as_ref(),
                    };
                    Some(emit_nurbs_revolve_face(
                        model,
                        shell_id,
                        frame,
                        &spec,
                        &mut verts,
                        &mut cap_coedges,
                        edge_roles,
                    )?)
                } else {
                    let is_ccw = *sweep_rz > 0.0;
                    let abs_sweep = sweep_rz.abs();
                    let vs0 = verts.get_or_insert_start(model, i, [r0, z0])?;
                    let vs1 = verts.get_or_insert_start(model, next, [r1, z1])?;

                    let center_0 = frame.rz_to_3d(*r_c, *z_c, 0.0);
                    let ref_0 =
                        normalize3(sub3(frame.rz_to_3d(r0, z0, 0.0), center_0), "arc ref_0")?;
                    let axis_0 = if is_ccw {
                        neg3(frame.theta_dir)
                    } else {
                        frame.theta_dir
                    };
                    let e_start = model.edges.insert(Edge {
                        start: vs0,
                        end: vs1,
                        curve: Curve::circle(center_0, axis_0, Some(ref_0), *radius)?,
                        t_range: (0.0, abs_sweep),
                        radial_head: None,
                    });

                    let e_end = if frame.is_full {
                        e_start
                    } else {
                        let ve0 = verts.get_or_insert_end(model, i, [r0, z0])?;
                        let ve1 = verts.get_or_insert_end(model, next, [r1, z1])?;
                        let center_e = frame.rz_to_3d(*r_c, *z_c, frame.angle);
                        let ref_e = normalize3(
                            sub3(frame.rz_to_3d(r0, z0, frame.angle), center_e),
                            "arc ref_e",
                        )?;
                        let theta_e = sub3(
                            scale3(frame.theta_dir, frame.angle.cos()),
                            scale3(frame.r_dir, frame.angle.sin()),
                        );
                        let axis_e = if is_ccw { neg3(theta_e) } else { theta_e };
                        model.edges.insert(Edge {
                            start: ve0,
                            end: ve1,
                            curve: Curve::circle(center_e, axis_e, Some(ref_e), *radius)?,
                            t_range: (0.0, abs_sweep),
                            radial_head: None,
                        })
                    };

                    record_cap_edge_roles(
                        frame.origin,
                        seg_id,
                        e_start,
                        (!frame.is_full).then_some(e_end),
                        edge_roles,
                    );
                    if !frame.is_full {
                        cap_coedges.start.push((e_start, true));
                        cap_coedges.end.push((e_end, false));
                    }

                    let (surf, v_start, v_end, dv_dt) = if r_c.abs() <= 1e-12 {
                        let sph_center = add3(frame.axis_origin, scale3(frame.z_dir, *z_c));
                        let sph =
                            Surface::sphere(sph_center, frame.z_dir, Some(frame.r_dir), *radius)?;
                        let v0 = (z0 - *z_c).atan2(r0.max(0.0)).clamp(-FRAC_PI_2, FRAC_PI_2);
                        let v1 = (v0 + *sweep_rz).clamp(-FRAC_PI_2, FRAC_PI_2);
                        let dv = if is_ccw { 1.0 } else { -1.0 };
                        (sph, v0, v1, dv)
                    } else {
                        let tor_center = add3(frame.axis_origin, scale3(frame.z_dir, *z_c));
                        let tor = Surface::torus(
                            tor_center,
                            frame.z_dir,
                            Some(frame.r_dir),
                            *r_c,
                            *radius,
                        )?;
                        let (v0, v1) = if *is_circle {
                            let base = alpha_start.rem_euclid(TAU);
                            if is_ccw {
                                (base, base + TAU)
                            } else {
                                (base + TAU, base)
                            }
                        } else {
                            let base = alpha_start.rem_euclid(TAU);
                            let end = base + *sweep_rz;
                            if end < 0.0 {
                                (base + TAU, end + TAU)
                            } else {
                                (base, end)
                            }
                        };
                        let dv = if is_ccw { 1.0 } else { -1.0 };
                        (tor, v0, v1, dv)
                    };

                    let coedges = build_quadric_coedges(
                        frame.angle,
                        (0.0, 1.0),
                        (v_start, v_end, dv_dt),
                        (rim_edges[i].as_ref(), rim_edges[next].as_ref()),
                        (e_start, e_end),
                    )?;
                    let fid = model.insert_face_with_coedges(shell_id, surf, None, &coedges)?;
                    if let Some(f) = model.faces.get_mut(fid) {
                        f.sense = is_ccw;
                    }
                    Some(fid)
                }
            }
            RzGeom::Nurbs { .. } => {
                let ns = nurbs_surfs[i].as_ref().ok_or_else(|| {
                    BrepError::Nurbs("missing revolved NURBS surface".to_string())
                })?;
                let spec = NurbsRevolveSpec {
                    ns,
                    i,
                    next,
                    seg_id,
                    rz0: [r0, z0],
                    rz1: [r1, z1],
                    rim_start: rim_edges[i].as_ref(),
                    rim_end: rim_edges[next].as_ref(),
                };
                Some(emit_nurbs_revolve_face(
                    model,
                    shell_id,
                    frame,
                    &spec,
                    &mut verts,
                    &mut cap_coedges,
                    edge_roles,
                )?)
            }
        };
        if let Some(fid) = maybe_fid {
            face_roles.insert(
                fid,
                PersistentRef::root(
                    frame.origin,
                    EntityKind::Face,
                    LocalRole::Side { index: seg_id },
                ),
            );
            faces.push(fid);
        }
    }

    Ok(LoopRevolveResult {
        cap_start_coedges: cap_coedges.start,
        cap_end_coedges: cap_coedges.end,
        faces,
    })
}

struct NurbsRevolveSpec<'a> {
    ns: &'a NurbsSurface,
    i: usize,
    next: usize,
    seg_id: u32,
    rz0: [f64; 2],
    rz1: [f64; 2],
    rim_start: Option<&'a RimEdgeData>,
    rim_end: Option<&'a RimEdgeData>,
}

struct CapCoedgeLists {
    start: Vec<(EdgeId, bool)>,
    end: Vec<(EdgeId, bool)>,
}

fn emit_nurbs_revolve_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    frame: &RevolveFrame,
    spec: &NurbsRevolveSpec<'_>,
    verts: &mut RevolveVertexCache<'_>,
    caps: &mut CapCoedgeLists,
    edge_roles: &mut BTreeMap<EdgeId, PersistentRef>,
) -> Result<FaceId, BrepError> {
    let ns = spec.ns;
    let i = spec.i;
    let next = spec.next;
    let seg_id = spec.seg_id;
    let [r0, z0] = spec.rz0;
    let [r1, z1] = spec.rz1;
    let rim_start = spec.rim_start;
    let rim_end = spec.rim_end;

    let vs0 = verts.get_or_insert_start(model, i, [r0, z0])?;
    let vs1 = verts.get_or_insert_start(model, next, [r1, z1])?;
    let (u0, u1) = ns.domain_u();
    let c_start = ns.isocurve_v(0.0)?;
    let e_start = model.edges.insert(Edge {
        start: vs0,
        end: vs1,
        curve: Curve::Nurbs(c_start),
        t_range: (u0, u1),
        radial_head: None,
    });
    let e_end = if frame.is_full {
        e_start
    } else {
        let ve0 = verts.get_or_insert_end(model, i, [r0, z0])?;
        let ve1 = verts.get_or_insert_end(model, next, [r1, z1])?;
        let c_end = ns.isocurve_v(1.0)?;
        model.edges.insert(Edge {
            start: ve0,
            end: ve1,
            curve: Curve::Nurbs(c_end),
            t_range: (u0, u1),
            radial_head: None,
        })
    };

    record_cap_edge_roles(
        frame.origin,
        seg_id,
        e_start,
        (!frame.is_full).then_some(e_end),
        edge_roles,
    );
    if !frame.is_full {
        caps.start.push((e_start, true));
        caps.end.push((e_end, false));
    }

    let mut coedges = Vec::with_capacity(4);
    if let Some(rs) = rim_start {
        coedges.push((
            rs.edge,
            true,
            Some(Curve2d::Line {
                origin: [u0, 0.0],
                dir: [0.0, 1.0],
            }),
        ));
    }
    coedges.push((
        e_end,
        true,
        Some(Curve2d::Line {
            origin: [0.0, 1.0],
            dir: [1.0, 0.0],
        }),
    ));
    if let Some(re) = rim_end {
        coedges.push((
            re.edge,
            false,
            Some(Curve2d::Line {
                origin: [u1, 0.0],
                dir: [0.0, 1.0],
            }),
        ));
    }
    coedges.push((
        e_start,
        false,
        Some(Curve2d::Line {
            origin: [0.0, 0.0],
            dir: [1.0, 0.0],
        }),
    ));

    let fid =
        model.insert_face_with_coedges(shell_id, Surface::nurbs(ns.clone()), None, &coedges)?;
    if let Some(f) = model.faces.get_mut(fid) {
        f.sense = false;
    }
    Ok(fid)
}

fn record_cap_edge_roles(
    origin: OriginFeature,
    seg_id: u32,
    e_start: EdgeId,
    e_end: Option<EdgeId>,
    edge_roles: &mut BTreeMap<EdgeId, PersistentRef>,
) {
    let start_role = if e_end.is_some() {
        LocalRole::CapStart { index: seg_id }
    } else {
        LocalRole::Seam { index: seg_id }
    };
    edge_roles
        .entry(e_start)
        .or_insert_with(|| PersistentRef::root(origin, EntityKind::Edge, start_role));
    if let Some(ee) = e_end {
        edge_roles.entry(ee).or_insert_with(|| {
            PersistentRef::root(
                origin,
                EntityKind::Edge,
                LocalRole::CapEnd { index: seg_id },
            )
        });
    }
}

fn build_quadric_coedges(
    angle: f64,
    u_map: (f64, f64),
    v_info: (f64, f64, f64),
    rim_pair: (Option<&RimEdgeData>, Option<&RimEdgeData>),
    seam_pair: (EdgeId, EdgeId),
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, BrepError> {
    let (u_orig, u_dir) = u_map;
    let (v_start, v_end, dv_dt) = v_info;
    let (rim_start, rim_end) = rim_pair;
    let (e_start, e_end) = seam_pair;

    let u_at_angle = u_orig + u_dir * angle;
    let mut coedges = Vec::with_capacity(4);

    if let Some(rs) = rim_start {
        let pc = if rs.is_nurbs_rim {
            build_revolve_angle_pcurve(angle, u_orig, u_dir, v_start)?
        } else {
            Curve2d::Line {
                origin: [u_orig, v_start],
                dir: [u_dir, 0.0],
            }
        };
        coedges.push((rs.edge, true, Some(pc)));
    }

    coedges.push((
        e_end,
        true,
        Some(Curve2d::Line {
            origin: [u_at_angle, v_start],
            dir: [0.0, dv_dt],
        }),
    ));

    if let Some(re) = rim_end {
        let pc = if re.is_nurbs_rim {
            build_revolve_angle_pcurve(angle, u_orig, u_dir, v_end)?
        } else {
            Curve2d::Line {
                origin: [u_orig, v_end],
                dir: [u_dir, 0.0],
            }
        };
        coedges.push((re.edge, false, Some(pc)));
    }

    coedges.push((
        e_start,
        false,
        Some(Curve2d::Line {
            origin: [u_orig, v_start],
            dir: [0.0, dv_dt],
        }),
    ));

    Ok(coedges)
}

/// Builds a piecewise-cubic `Curve2d::Nurbs` matching `theta(t)` of a `NurbsSurface::revolve_curve`
/// `isocurve_u` arc across `[0, 1]` to `< 1e-12` precision across all quadratic span boundaries.
fn build_revolve_angle_pcurve(
    angle: f64,
    u_orig: f64,
    u_dir: f64,
    v_const: f64,
) -> Result<Curve2d, BrepError> {
    let narcs = if angle <= FRAC_PI_2 {
        1usize
    } else if angle <= PI {
        2usize
    } else if angle <= 3.0 * FRAC_PI_2 {
        3usize
    } else {
        4usize
    };
    let dtheta = angle / (narcs as f64);
    let wm = (0.5 * dtheta).cos();
    let half_sin = (0.5 * dtheta).sin();
    let (d_sin, d_cos) = dtheta.sin_cos();

    const SUB: usize = 16;
    const DEG: usize = 3;
    let n_span = SUB + 1;
    let mut all_ctrl: Vec<[f64; 2]> = Vec::with_capacity(narcs * SUB + 1);
    let mut all_knots: Vec<f64> = Vec::with_capacity(narcs * (SUB - DEG + 3) + DEG + 2);

    for k in 0..narcs {
        let a = (k as f64) * dtheta;
        let t0 = (k as f64) / (narcs as f64);
        let t1 = ((k + 1) as f64) / (narcs as f64);
        let mut pts = Vec::with_capacity(n_span);
        let mut ts = Vec::with_capacity(n_span);
        for s_idx in 0..n_span {
            let s = (s_idx as f64) / (SUB as f64);
            let t = t0 + (t1 - t0) * s;
            let om = 1.0 - s;
            let x_loc = om * om + 2.0 * s * om * wm + s * s * d_cos;
            let y_loc = 2.0 * s * om * half_sin + s * s * d_sin;
            let theta = a + y_loc.atan2(x_loc);
            let u = u_orig + u_dir * theta;
            pts.push([u, v_const]);
            ts.push(t);
        }

        let span_knots = averaged_knots(&ts, DEG);
        let span_ctrl = solve_bspline_2d(&pts, &ts, &span_knots, DEG)?;
        if k == 0 {
            all_knots.extend(std::iter::repeat_n(0.0, DEG + 1));
            all_ctrl.extend_from_slice(&span_ctrl);
        } else {
            all_ctrl.extend_from_slice(&span_ctrl[1..]);
        }
        all_knots.extend_from_slice(&span_knots[(DEG + 1)..n_span]);
        if k + 1 < narcs {
            all_knots.extend(std::iter::repeat_n(t1, DEG));
        } else {
            all_knots.extend(std::iter::repeat_n(1.0, DEG + 1));
        }
    }

    let weights = vec![1.0; all_ctrl.len()];
    let nc2 = NurbsCurve2d::from_cartesian_weights(DEG, all_knots, &all_ctrl, &weights)?;
    Ok(Curve2d::Nurbs(nc2))
}

fn averaged_knots(params: &[f64], degree: usize) -> Vec<f64> {
    let n = params.len();
    let mut knots = vec![0.0; n + degree + 1];
    let u_min = params[0];
    let u_max = params[n - 1];
    for slot in knots.iter_mut().take(degree + 1) {
        *slot = u_min;
    }
    for slot in knots.iter_mut().skip(n) {
        *slot = u_max;
    }
    for j in 1..(n - degree) {
        let sum: f64 = params[j..(j + degree)].iter().sum();
        knots[j + degree] = sum / (degree as f64);
    }
    knots
}

fn solve_bspline_2d(
    pts: &[[f64; 2]],
    params: &[f64],
    knots: &[f64],
    degree: usize,
) -> Result<Vec<[f64; 2]>, BrepError> {
    let n = pts.len();
    if n == 0 || params.len() != n || knots.len() < n + degree + 1 {
        return Err(BrepError::Nurbs(
            "invalid collocation input dimensions in revolve angle pcurve".to_string(),
        ));
    }
    let mut mat = vec![vec![0.0; n]; n];
    for (row, &u) in params.iter().enumerate() {
        let uc = clamp_nurbs_param(u, knots[degree], knots[n]);
        let span = find_span(n, degree, uc, knots)?;
        let basis = basis_funs(span, uc, degree, knots)?;
        let base = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[row][base + j] = val;
        }
    }
    let mut rhs = pts.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = mat[col][col].abs();
        for (row, r_vals) in mat.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_v {
                max_v = r_vals[col].abs();
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-14 {
            return Err(BrepError::Nurbs(
                "singular collocation matrix in revolve angle pcurve".to_string(),
            ));
        }
        if piv != col {
            mat.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = mat[col][col];
        for row in (col + 1)..n {
            let f = mat[row][col] / diag;
            if f == 0.0 {
                continue;
            }
            mat[row][col] = 0.0;
            for k in (col + 1)..n {
                mat[row][k] -= f * mat[col][k];
            }
            rhs[row][0] -= f * rhs[col][0];
            rhs[row][1] -= f * rhs[col][1];
        }
    }
    for i in (0..n).rev() {
        for d in 0..2 {
            let mut sum = rhs[i][d];
            for j in (i + 1)..n {
                sum -= mat[i][j] * rhs[j][d];
            }
            rhs[i][d] = sum / mat[i][i];
        }
    }
    Ok(rhs)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use cadr_nurbs::NurbsCurve2d;

    use super::{RevolveConfig, revolve_profile};
    use crate::error::BrepError;
    use crate::generators::profile::{Profile2d, ProfileLoop2d, ProfileSegment2d};
    use crate::history::{
        DisambiguationStage, EdgeQuery, EntityKind, FaceQuery, LocalRole, OriginFeature,
        PersistentRef, ResolveStatus, VertexQuery, resolve_edge_in_model, resolve_face_in_model,
        resolve_vertex_in_model,
    };
    use crate::surface::SurfaceKind;
    use crate::topology::BrepModel;

    #[test]
    fn revolve_washer_and_stepped_flange_pappus_exact() -> Result<(), BrepError> {
        // Stepped flange with inner hole r = 2..5, height 4, with a fillet Arc at outer top corner.
        // Cross-section in XZ plane: (2,0) -> (5,0) -> (5,3) -> Arc(c=(4,3), r=1, 0..PI/2) -> (2,4) -> (2,0).
        let r_fil = 1.0;
        let flange_loop = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [2.0, 0.0],
                    end: [5.0, 0.0],
                },
                ProfileSegment2d::Line {
                    start: [5.0, 0.0],
                    end: [5.0, 3.0],
                },
                ProfileSegment2d::Arc {
                    center: [4.0, 3.0],
                    radius: r_fil,
                    start_angle: 0.0,
                    sweep: FRAC_PI_2,
                },
                ProfileSegment2d::Line {
                    start: [4.0, 4.0],
                    end: [2.0, 4.0],
                },
                ProfileSegment2d::Line {
                    start: [2.0, 4.0],
                    end: [2.0, 0.0],
                },
            ],
            vec![0, 1, 2, 3, 4],
        )?;

        let profile = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            flange_loop,
            Vec::new(),
        )?;

        let mut model = BrepModel::new();
        let origin = OriginFeature::new(10, 0);
        let (solid, hist) = revolve_profile(
            &mut model,
            &profile,
            RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
        )?;

        let topo_rep = model.check_manifold_and_euler(solid)?;
        assert_eq!(topo_rep.genus, 1);
        assert_eq!(topo_rep.euler_characteristic, 0);
        assert!(model.validate_tolerances(solid)?.is_exact);

        // Pappus volume: base washer (r in 2..5, h=4) minus corner cut (1x1 square - quarter circle).
        // Corner cut centroid in r: ( (0.5)*(1.0) - (4/(3*PI))*(PI/4) )? Wait:
        // Easier: decompose cross section into rect [2..5]x[0..3] + rect [2..4]x[3..4] + quarter disk c=(4,3), r=1!
        let v_rect1 = PI * (5.0_f64.powi(2) - 2.0_f64.powi(2)) * 3.0;
        let v_rect2 = PI * (4.0_f64.powi(2) - 2.0_f64.powi(2)) * 1.0;
        // Quarter disk r_c = 4, A = PI/4, r_bar = 4 + 4/(3*PI) -> V = TAU * r_bar * A.
        let v_quarter = TAU * (4.0 + 4.0 / (3.0 * PI)) * (0.25 * PI);
        let expected_vol = v_rect1 + v_rect2 + v_quarter;

        // Pappus surface area: bottom + outer cyl + torus quarter + top + inner cyl.
        let a_bot = PI * (5.0_f64.powi(2) - 2.0_f64.powi(2));
        let a_outer_cyl = TAU * 5.0 * 3.0;
        // Quarter torus: R=4, r=1, angle in [0, PI/2], centroid r_bar = 4 + 2/PI, arc len = PI/2.
        let a_torus = TAU * (4.0 + 2.0 / PI) * (0.5 * PI);
        let a_top = PI * (4.0_f64.powi(2) - 2.0_f64.powi(2));
        let a_inner_cyl = TAU * 2.0 * 4.0;
        let expected_area = a_bot + a_outer_cyl + a_torus + a_top + a_inner_cyl;

        let props = model.mass_properties(solid, 1.0)?;
        assert!((props.volume - expected_vol).abs() < 1e-9);
        assert!((props.surface_area - expected_area).abs() < 1e-9);

        let arc_res = resolve_face_in_model(
            &model,
            &[hist],
            &FaceQuery::from_ref(PersistentRef::root(
                origin,
                EntityKind::Face,
                LocalRole::Side { index: 2 },
            )),
        )?;
        let ResolveStatus::Resolved { id: tor_face, .. } = arc_res else {
            return Err(BrepError::BooleanError(
                "missing torus fillet face".to_string(),
            ));
        };
        assert_eq!(
            model
                .faces
                .get(tor_face)
                .ok_or_else(|| BrepError::InvalidEntityId("torus face".to_string()))?
                .surface
                .kind(),
            SurfaceKind::Torus
        );
        Ok(())
    }

    #[test]
    fn revolve_partial_quarter_sphere_cone_torus_and_shared_axis_edge() -> Result<(), BrepError> {
        // 1. Partial cone with on-axis segment revolved by PI / 2.
        let cone_loop = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [3.0, 0.0],
                },
                ProfileSegment2d::Line {
                    start: [3.0, 0.0],
                    end: [0.0, 4.0],
                },
                ProfileSegment2d::Line {
                    start: [0.0, 4.0],
                    end: [0.0, 0.0],
                },
            ],
            vec![0, 1, 2],
        )?;
        let cone_prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            cone_loop,
            Vec::new(),
        )?;
        let mut cone_model = BrepModel::new();
        let cone_orig = OriginFeature::new(21, 0);
        let (cone_sol, cone_hist) = revolve_profile(
            &mut cone_model,
            &cone_prof,
            RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FRAC_PI_2, cone_orig),
        )?;
        let cone_rep = cone_model.check_manifold_and_euler(cone_sol)?;
        assert_eq!(cone_rep.genus, 0);
        assert_eq!(cone_rep.faces, 4); // CapStart, CapEnd, bottom sector, cone sector
        assert!(cone_model.validate_tolerances(cone_sol)?.is_exact);
        let expected_cone_vol = 0.25 * (1.0 / 3.0) * PI * 9.0 * 4.0;
        let cone_props = cone_model.mass_properties(cone_sol, 1.0)?;
        assert!((cone_props.volume - expected_cone_vol).abs() < 1e-9);

        // Verify CapStart, CapEnd, Cone Side, shared on-axis Seam edge, and Apex vertex PTN.
        for role in [
            LocalRole::CapStart { index: 0 },
            LocalRole::CapEnd { index: 0 },
            LocalRole::Side { index: 1 },
        ] {
            let res = resolve_face_in_model(
                &cone_model,
                std::slice::from_ref(&cone_hist),
                &FaceQuery::from_ref(PersistentRef::root(cone_orig, EntityKind::Face, role)),
            )?;
            assert!(matches!(
                res,
                ResolveStatus::Resolved {
                    stage: DisambiguationStage::Unambiguous,
                    ..
                }
            ));
        }
        assert!(matches!(
            resolve_edge_in_model(
                &cone_model,
                std::slice::from_ref(&cone_hist),
                &EdgeQuery::from_ref(PersistentRef::root(
                    cone_orig,
                    EntityKind::Edge,
                    LocalRole::Seam { index: 2 }
                ))
            )?,
            ResolveStatus::Resolved { .. }
        ));
        assert!(matches!(
            resolve_vertex_in_model(
                &cone_model,
                &[cone_hist],
                &VertexQuery::from_ref(PersistentRef::root(
                    cone_orig,
                    EntityKind::Vertex,
                    LocalRole::Apex { index: 2 }
                ))
            )?,
            ResolveStatus::Resolved { .. }
        ));

        // 2. Partial sphere wedge (PI / 2).
        let r_s = 2.0;
        let sph_loop = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Arc {
                center: [0.0, 0.0],
                radius: r_s,
                start_angle: -FRAC_PI_2,
                sweep: PI,
            },
            ProfileSegment2d::Line {
                start: [0.0, r_s],
                end: [0.0, -r_s],
            },
        ])?;
        let sph_prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            sph_loop,
            Vec::new(),
        )?;
        let mut sph_model = BrepModel::new();
        let (sph_sol, _) = revolve_profile(
            &mut sph_model,
            &sph_prof,
            RevolveConfig::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                FRAC_PI_2,
                OriginFeature::new(22, 0),
            ),
        )?;
        assert_eq!(sph_model.check_manifold_and_euler(sph_sol)?.faces, 3);
        assert!(sph_model.validate_tolerances(sph_sol)?.is_exact);
        let sph_props = sph_model.mass_properties(sph_sol, 1.0)?;
        let exp_sph_vol = 0.25 * (4.0 / 3.0) * PI * r_s.powi(3);
        let exp_sph_area = 0.25 * 4.0 * PI * r_s * r_s + PI * r_s * r_s;
        assert!((sph_props.volume - exp_sph_vol).abs() < 1e-9);
        assert!((sph_props.surface_area - exp_sph_area).abs() < 1e-9);

        // 3. Partial torus elbow (PI / 2) from Circle.
        let tor_loop = ProfileLoop2d::circle([4.0, 0.0], 1.0)?;
        let tor_prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            tor_loop,
            Vec::new(),
        )?;
        let mut tor_model = BrepModel::new();
        let (tor_sol, _) = revolve_profile(
            &mut tor_model,
            &tor_prof,
            RevolveConfig::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                FRAC_PI_2,
                OriginFeature::new(23, 0),
            ),
        )?;
        let tor_rep = tor_model.check_manifold_and_euler(tor_sol)?;
        assert_eq!(tor_rep.faces, 3);
        assert_eq!(tor_rep.genus, 0);
        assert!(tor_model.validate_tolerances(tor_sol)?.is_exact);
        let exp_tor_vol = 0.25 * 2.0 * PI * PI * 4.0 * 1.0;
        assert!((tor_model.mass_properties(tor_sol, 1.0)?.volume - exp_tor_vol).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn revolve_nurbs_profile_and_rejects_invalid_axes() -> Result<(), BrepError> {
        // Revolved quadratic Bezier profile: x(t) = 2 + t*(1-t), z(t) = 2*t on [0,1].
        let curve = NurbsCurve2d::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[[2.0, 0.0], [2.5, 1.0], [2.0, 2.0]],
            &[1.0, 1.0, 1.0],
        )?;
        let lp = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [1.0, 0.0],
                end: [2.0, 0.0],
            },
            ProfileSegment2d::Nurbs(curve),
            ProfileSegment2d::Line {
                start: [2.0, 2.0],
                end: [1.0, 2.0],
            },
            ProfileSegment2d::Line {
                start: [1.0, 2.0],
                end: [1.0, 0.0],
            },
        ])?;
        let prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            lp,
            Vec::new(),
        )?;

        let mut model = BrepModel::new();
        let (sol, _) = revolve_profile(
            &mut model,
            &prof,
            RevolveConfig::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                TAU,
                OriginFeature::new(30, 0),
            ),
        )?;
        assert_eq!(model.check_manifold_and_euler(sol)?.genus, 1);
        assert!(model.validate_tolerances(sol)?.is_exact);

        // Exact volume by Pappus/washer integral: int_0^2 PI * ((2 + 0.5*z*(2-z)/2? Wait:
        // t = z/2 in [0,1], r(t) = 2*(1-t)^2 + 2.5*2*t*(1-t) + 2*t^2 = 2 + t*(1-t).
        // int_0^1 (r(t)^2 - 1) * 2 dt = 2 * int_0^1 (3 + 4t - 3t^2 - 2t^3 + t^4) dt = 2*(3 + 2 - 1 - 0.5 + 0.2) = 7.4.
        let exp_vol = PI * 7.4;
        assert!((model.mass_properties(sol, 1.0)?.volume - exp_vol).abs() < 1e-9);

        // Rejection tests: axis-crossing and non-coplanar axis.
        let crossing_lp =
            ProfileLoop2d::polygon(&[[-1.0, 0.0], [1.0, 0.0], [1.0, 2.0], [-1.0, 2.0]])?;
        let crossing_prof = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            crossing_lp,
            Vec::new(),
        )?;
        assert!(matches!(
            revolve_profile(
                &mut model,
                &crossing_prof,
                RevolveConfig::new(
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    TAU,
                    OriginFeature::new(31, 0)
                )
            ),
            Err(BrepError::DegenerateTopology(_))
        ));

        // Non-coplanar axis (normal to XZ plane, i.e. along Y).
        assert!(matches!(
            revolve_profile(
                &mut model,
                &prof,
                RevolveConfig::new(
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    TAU,
                    OriginFeature::new(32, 0)
                )
            ),
            Err(BrepError::DegenerateTopology(_))
        ));

        // Offset parallel axis not in profile plane (y = 1.0).
        assert!(matches!(
            revolve_profile(
                &mut model,
                &prof,
                RevolveConfig::new(
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    TAU,
                    OriginFeature::new(33, 0)
                )
            ),
            Err(BrepError::DegenerateTopology(_))
        ));
        Ok(())
    }
}
