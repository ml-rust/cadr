//! Exact mass properties via the shift-invariant Divergence Theorem, Green's theorem,
//! 16-point Gauss-Legendre quadrature, Steiner parallel-axis theorem, and Jacobi eigensolver.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::arena::{CoEdgeId, SolidId, VertexId};
use crate::error::BrepError;
use crate::surface::{
    Curve, Curve2d, Surface, SurfaceDerivatives, add3, cross3, dot3, neg3, norm3, normalize3,
    scale3, sub3,
};
use crate::topology::{
    BrepModel, CheckedFaceLoops, Face, UvRect, gauss_legendre_16, push_knot_panels,
    push_surface_u_panels, push_surface_v_panels, push_uniform_panels,
};
use crate::trim::{
    PointInUv, RawUvSeg, SignedFaceUvLoops, classify_uv_point_in_face,
    extract_face_uv_loops_signed, sample_uv_segs_polygon,
};

const CARDINAL_DIRS: [[f64; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

/// Mass, volume, surface area, centroid, inertia tensors, principal axes, and bounding box
/// of a closed B-Rep [`Solid`](crate::Solid).
#[derive(Debug, Clone, PartialEq)]
pub struct MassProperties {
    /// Enclosed volume (`> 0`).
    pub volume: f64,
    /// Total boundary surface area across outer and cavity shells (`> 0`).
    pub surface_area: f64,
    /// Total mass (`density * volume`).
    pub mass: f64,
    /// Material density (`> 0`).
    pub density: f64,
    /// Center of mass `[cx, cy, cz]` in global coordinates.
    pub centroid: [f64; 3],
    /// Symmetric 3x3 inertia tensor about the global origin `[0, 0, 0]`.
    pub inertia_origin: [[f64; 3]; 3],
    /// Symmetric 3x3 inertia tensor about [`Self::centroid`].
    pub inertia_centroid: [[f64; 3]; 3],
    /// Principal moments of inertia `[I_1, I_2, I_3]` sorted ascending (`I_1 <= I_2 <= I_3`).
    pub principal_moments: [f64; 3],
    /// Right-handed orthonormal principal axes `[e_1, e_2, e_3]` (`det = +1.0`).
    pub principal_axes: [[f64; 3]; 3],
    /// Tight axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`.
    pub bounding_box: ([f64; 3], [f64; 3]),
}

#[derive(Debug, Clone, Copy, Default)]
struct MomentAccum {
    area: f64,
    vol: f64,
    m1: [f64; 3],
    j: [[f64; 3]; 3],
}

#[derive(Debug, Clone, Copy, Default)]
struct FaceSurfaceAccum {
    area: f64,
    vol_x3: f64,
    m1_x4: [f64; 3],
    j_x5: [[f64; 3]; 3],
}

impl FaceSurfaceAccum {
    #[inline]
    fn add_sample(&mut self, q: [f64; 3], n_cross: [f64; 3], w_uv: f64, sense_sign: f64) {
        let da = norm3(n_cross);
        let qn = sense_sign * dot3(q, n_cross);
        self.area += w_uv * da;
        self.vol_x3 += w_uv * qn;
        add3_scaled(&mut self.m1_x4, q, w_uv * qn);
        outer_sym_add(&mut self.j_x5, q, w_uv * qn);
    }

    fn commit(self, label: &str, acc: &mut MomentAccum) -> Result<(), BrepError> {
        if !self.area.is_finite() || self.area <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "{label} has non-positive area {}",
                self.area
            )));
        }
        acc.area += self.area;
        acc.vol += (1.0 / 3.0) * self.vol_x3;
        add3_scaled(&mut acc.m1, self.m1_x4, 0.25);
        add_mat_scaled(&mut acc.j, &self.j_x5, 0.2);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct BboxAccum {
    min: [f64; 3],
    max: [f64; 3],
}

impl BboxAccum {
    fn new() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    #[inline]
    fn expand(&mut self, p: [f64; 3]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.min[2] = self.min[2].min(p[2]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
        self.max[2] = self.max[2].max(p[2]);
    }

    fn finish(self) -> Result<([f64; 3], [f64; 3]), BrepError> {
        let valid = self.min.iter().all(|v| v.is_finite())
            && self.max.iter().all(|v| v.is_finite())
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
            && self.min[2] <= self.max[2];
        if !valid {
            return Err(BrepError::DegenerateTopology(
                "solid has empty or non-finite bounding box".to_string(),
            ));
        }
        Ok((self.min, self.max))
    }
}

impl BrepModel {
    /// Computes exact mass properties of `solid` for uniform `density > 0` via the
    /// shift-invariant 3D Divergence Theorem, Green's theorem, and 16-point Gauss-Legendre quadrature.
    pub fn mass_properties(
        &self,
        solid: SolidId,
        density: f64,
    ) -> Result<MassProperties, BrepError> {
        if !density.is_finite() || density <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "density must be finite and strictly positive, got {density}"
            )));
        }

        let checked = self.check_solid_topology(solid)?;
        let mut bbox = BboxAccum::new();
        let p0 = compute_anchor_and_seed_vertices(self, &checked.vertices, &mut bbox)?;

        for &eid in &checked.edges {
            let e = self
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            expand_curve_bbox(&e.curve, e.t_range, &mut bbox)?;
        }

        let gl = gauss_legendre_16();
        let mut acc = MomentAccum::default();

        for faces_in_shell in &checked.shell_faces {
            for fl in faces_in_shell {
                let face = self.faces.get(fl.face_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {:?}", fl.face_id))
                })?;
                match &face.surface {
                    Surface::Plane { .. } => {
                        self.accumulate_planar_face(face, fl, p0, &gl, &mut acc)?;
                    }
                    Surface::Cylinder { .. }
                    | Surface::Cone { .. }
                    | Surface::Sphere { .. }
                    | Surface::Torus { .. }
                    | Surface::Nurbs(_) => {
                        if fl.inner_ces_list.is_empty()
                            && let Some(rect) = self.extract_rect_uv_domain(face, &fl.outer_ces)?
                        {
                            accumulate_rect_curved_face(face, rect, p0, &gl, &mut acc, &mut bbox)?;
                        } else {
                            let signed = extract_face_uv_loops_signed(self, fl.face_id)?;
                            accumulate_trimmed_curved_face(
                                face, &signed, p0, &gl, &mut acc, &mut bbox,
                            )?;
                        }
                    }
                }
            }
        }

        finalize_solid_moments(acc, density, p0, bbox.finish()?)
    }

    fn accumulate_planar_face(
        &self,
        face: &Face,
        fl: &CheckedFaceLoops,
        p0: [f64; 3],
        gl: &([f64; 16], [f64; 16]),
        acc: &mut MomentAccum,
    ) -> Result<(), BrepError> {
        let Surface::Plane {
            origin,
            normal,
            u_axis,
            v_axis,
        } = face.surface
        else {
            return Err(BrepError::UnsupportedSurface(
                "accumulate_planar_face requires Surface::Plane".to_string(),
            ));
        };

        let sense_sign = if face.sense { 1.0 } else { -1.0 };
        let face_n = if face.sense { normal } else { neg3(normal) };
        let ref_pt = if let Some(&first_ce) = fl.outer_ces.first() {
            let (v0, _) = self.coedge_vertices(first_ce)?;
            self.vertex_point(v0)?
        } else {
            origin
        };
        let h = dot3(sub3(ref_pt, p0), face_n);

        let outer_m = self.planar_loop_moments(&fl.outer_ces, u_axis, v_axis, p0, gl)?;
        let mut moments = scale_moments6(outer_m, sense_sign);
        if !moments[0].is_finite() || moments[0] <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "planar face outer loop has non-positive signed area {}",
                moments[0]
            )));
        }

        for in_ces in &fl.inner_ces_list {
            let raw_in = self.planar_loop_moments(in_ces, u_axis, v_axis, p0, gl)?;
            let in_m = scale_moments6(raw_in, sense_sign);
            if !in_m[0].is_finite() || in_m[0] >= 0.0 {
                return Err(BrepError::DegenerateTopology(format!(
                    "planar face inner loop has non-negative signed area {}",
                    in_m[0]
                )));
            }
            add_moments6(&mut moments, in_m);
        }

        let i00 = moments[0];
        if !i00.is_finite() || i00 <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "planar face has non-positive net area {i00}"
            )));
        }
        let i10 = moments[1];
        let i01 = moments[2];
        let i20 = moments[3];
        let i11 = moments[4];
        let i02 = moments[5];

        acc.area += i00;
        acc.vol += (1.0 / 3.0) * h * i00;

        let m1_face = add3(
            scale3(face_n, h * i00),
            add3(scale3(u_axis, i10), scale3(v_axis, i01)),
        );
        add3_scaled(&mut acc.m1, m1_face, 0.25 * h);

        let f_j = 0.2 * h;
        outer_sym_add(&mut acc.j, face_n, f_j * h * h * i00);
        outer_pair_sym_add(&mut acc.j, face_n, u_axis, f_j * h * i10);
        outer_pair_sym_add(&mut acc.j, face_n, v_axis, f_j * h * i01);
        outer_sym_add(&mut acc.j, u_axis, f_j * i20);
        outer_pair_sym_add(&mut acc.j, u_axis, v_axis, f_j * i11);
        outer_sym_add(&mut acc.j, v_axis, f_j * i02);

        Ok(())
    }

    fn planar_loop_moments(
        &self,
        ces: &[CoEdgeId],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
        p0: [f64; 3],
        gl: &([f64; 16], [f64; 16]),
    ) -> Result<[f64; 6], BrepError> {
        let mut m = [0.0_f64; 6];
        let mut panels = Vec::new();

        for &ce_id in ces {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;

            if matches!(e.curve, Curve::Line { .. }) {
                let (v0, v1) = self.coedge_vertices(ce_id)?;
                let q0 = sub3(self.vertex_point(v0)?, p0);
                let q1 = sub3(self.vertex_point(v1)?, p0);
                let a = [dot3(q0, u_axis), dot3(q0, v_axis)];
                let b = [dot3(q1, u_axis), dot3(q1, v_axis)];
                let d = a[0] * b[1] - a[1] * b[0];
                m[0] += 0.5 * d;
                m[1] += (1.0 / 6.0) * d * (a[0] + b[0]);
                m[2] += (1.0 / 6.0) * d * (a[1] + b[1]);
                m[3] += (1.0 / 12.0) * d * (a[0] * a[0] + a[0] * b[0] + b[0] * b[0]);
                m[4] += (1.0 / 24.0)
                    * d
                    * (2.0 * a[0] * a[1] + a[0] * b[1] + a[1] * b[0] + 2.0 * b[0] * b[1]);
                m[5] += (1.0 / 12.0) * d * (a[1] * a[1] + a[1] * b[1] + b[1] * b[1]);
                continue;
            }

            let (t0, t1) = e.t_range;
            match &e.curve {
                Curve::Nurbs(nc) => push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels),
                Curve::Circle { .. } | Curve::Ellipse { .. } => {
                    push_uniform_panels(t0, t1, FRAC_PI_2, &mut panels);
                }
                Curve::Line { .. } => {}
            }

            let dir_sign = if ce.sense { 1.0 } else { -1.0 };
            for &(ta, tb) in &panels {
                let ht = 0.5 * (tb - ta);
                let ct = 0.5 * (ta + tb);
                for (&xt, &wt) in gl.0.iter().zip(gl.1.iter()) {
                    let t = ct + ht * xt;
                    let w = dir_sign * ht * wt;
                    let q3 = eval_curve_shifted(&e.curve, t, p0)?;
                    let d3 = e.curve.try_derivative(t)?;
                    let xi = dot3(q3, u_axis);
                    let eta = dot3(q3, v_axis);
                    let dxi = dot3(d3, u_axis);
                    let deta = dot3(d3, v_axis);
                    let delta = xi * deta - eta * dxi;
                    m[0] += w * 0.5 * delta;
                    m[1] += w * (1.0 / 3.0) * xi * delta;
                    m[2] += w * (1.0 / 3.0) * eta * delta;
                    m[3] += w * 0.25 * xi * xi * delta;
                    m[4] += w * 0.25 * xi * eta * delta;
                    m[5] += w * 0.25 * eta * eta * delta;
                }
            }
        }
        Ok(m)
    }
}

/// Combines mass properties of disjoint solid components using exact Steiner parallel-axis shifts.
pub fn combine_mass_properties(parts: &[MassProperties]) -> Result<MassProperties, BrepError> {
    if parts.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "cannot combine an empty slice of MassProperties".to_string(),
        ));
    }

    let mut total_vol = 0.0_f64;
    let mut total_area = 0.0_f64;
    let mut total_mass = 0.0_f64;
    let mut weighted_c = [0.0_f64; 3];
    let mut bbox = BboxAccum::new();

    for (idx, part) in parts.iter().enumerate() {
        check_part_valid(part, idx)?;
        total_vol += part.volume;
        total_area += part.surface_area;
        total_mass += part.mass;
        add3_scaled(&mut weighted_c, part.centroid, part.mass);
        bbox.expand(part.bounding_box.0);
        bbox.expand(part.bounding_box.1);
    }

    if !total_vol.is_finite()
        || total_vol <= 0.0
        || !total_mass.is_finite()
        || total_mass <= 0.0
        || !total_area.is_finite()
        || total_area <= 0.0
    {
        return Err(BrepError::DegenerateTopology(
            "combined mass properties have non-positive or non-finite totals".to_string(),
        ));
    }

    let density = total_mass / total_vol;
    let centroid = scale3(weighted_c, 1.0 / total_mass);
    if !density.is_finite() || centroid.iter().any(|v| !v.is_finite()) {
        return Err(BrepError::DegenerateTopology(
            "combined centroid or density is non-finite".to_string(),
        ));
    }

    // Shift each component around the combined centroid via r_k = c_k - c to avoid cancellation.
    let mut inertia_centroid = [[0.0_f64; 3]; 3];
    for part in parts {
        let r = sub3(part.centroid, centroid);
        add_inertia_shifted(&mut inertia_centroid, &part.inertia_centroid, part.mass, r);
    }
    symmetrize_3x3(&mut inertia_centroid);

    let bounding_box = bbox.finish()?;
    build_mass_properties(
        total_vol,
        total_area,
        total_mass,
        density,
        centroid,
        inertia_centroid,
        bounding_box,
    )
}

fn check_part_valid(part: &MassProperties, idx: usize) -> Result<(), BrepError> {
    if !part.volume.is_finite()
        || part.volume <= 0.0
        || !part.surface_area.is_finite()
        || part.surface_area <= 0.0
        || !part.mass.is_finite()
        || part.mass <= 0.0
        || !part.density.is_finite()
        || part.density <= 0.0
        || part.centroid.iter().any(|v| !v.is_finite())
        || part
            .inertia_centroid
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        || part.bounding_box.0.iter().any(|v| !v.is_finite())
        || part.bounding_box.1.iter().any(|v| !v.is_finite())
        || part.bounding_box.0[0] > part.bounding_box.1[0]
        || part.bounding_box.0[1] > part.bounding_box.1[1]
        || part.bounding_box.0[2] > part.bounding_box.1[2]
    {
        return Err(BrepError::DegenerateTopology(format!(
            "mass properties entry {idx} contains non-positive or non-finite values"
        )));
    }
    Ok(())
}

fn compute_anchor_and_seed_vertices(
    model: &BrepModel,
    vertices: &BTreeSet<VertexId>,
    bbox: &mut BboxAccum,
) -> Result<[f64; 3], BrepError> {
    let mut v_bbox = BboxAccum::new();
    for &vid in vertices {
        let p = model.vertex_point(vid)?;
        if p.iter().any(|v| !v.is_finite()) {
            return Err(BrepError::DegenerateTopology(format!(
                "vertex {vid:?} has non-finite coordinates"
            )));
        }
        v_bbox.expand(p);
        bbox.expand(p);
    }
    let (vmin, vmax) = v_bbox.finish()?;
    Ok([
        0.5 * (vmin[0] + vmax[0]),
        0.5 * (vmin[1] + vmax[1]),
        0.5 * (vmin[2] + vmax[2]),
    ])
}

fn accumulate_rect_curved_face(
    face: &Face,
    rect: UvRect,
    p0: [f64; 3],
    gl: &([f64; 16], [f64; 16]),
    acc: &mut MomentAccum,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    let ((u_min, u_max), (v_min, v_max)) = rect;
    let sense_sign = if face.sense { 1.0 } else { -1.0 };

    let mut u_panels = Vec::new();
    let mut v_panels = Vec::new();
    push_surface_u_panels(&face.surface, u_min, u_max, &mut u_panels);
    push_surface_v_panels(&face.surface, v_min, v_max, &mut v_panels);

    let mut face_acc = FaceSurfaceAccum::default();
    let mut nurbs_seeds = NurbsBboxSeeds::new();

    for &(ua, ub) in &u_panels {
        let hu = 0.5 * (ub - ua);
        let cu = 0.5 * (ua + ub);
        for (&xu, &wu) in gl.0.iter().zip(gl.1.iter()) {
            let u = cu + hu * xu;
            let w_u = hu * wu;
            for &(va, vb) in &v_panels {
                let hv = 0.5 * (vb - va);
                let cv = 0.5 * (va + vb);
                for (&xv, &wv) in gl.0.iter().zip(gl.1.iter()) {
                    let v = cv + hv * xv;
                    let w_uv = w_u * hv * wv;
                    let d = eval_surface_derivatives_clamped(&face.surface, u, v)?;
                    bbox.expand(d.p);
                    if matches!(face.surface, Surface::Nurbs(_)) {
                        nurbs_seeds.record(u, v, d.p);
                    }
                    let q = shifted_surface_point(&face.surface, u, v, p0, d.p);
                    face_acc.add_sample(q, cross3(d.du, d.dv), w_uv, sense_sign);
                }
            }
        }
    }

    face_acc.commit("untrimmed curved face", acc)?;
    expand_surface_rect_extrema(&face.surface, rect, &nurbs_seeds, bbox)
}

fn accumulate_trimmed_curved_face(
    face: &Face,
    signed: &SignedFaceUvLoops,
    p0: [f64; 3],
    gl: &([f64; 16], [f64; 16]),
    acc: &mut MomentAccum,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    let sense_sign = if face.sense { 1.0 } else { -1.0 };
    let v_mid = 0.5 * (signed.uv_bounds.1.0 + signed.uv_bounds.1.1);
    let v_ref = clamp_surface_v(&face.surface, v_mid);

    let mut face_acc = FaceSurfaceAccum::default();
    let mut t_panels = Vec::new();
    let mut v_panels = Vec::new();

    let mut integrate_loop = |segs: &[RawUvSeg], loop_sign: f64| -> Result<(), BrepError> {
        for seg in segs {
            let (t0, t1) = seg.t_range;
            match &seg.pcurve {
                Curve2d::Line { dir, .. } => {
                    let p_a = eval_curve2d_clamped(&seg.pcurve, t0)?;
                    let p_b = eval_curve2d_clamped(&seg.pcurve, t1)?;
                    bbox.expand(eval_surface_point_clamped(&face.surface, p_a[0], p_a[1])?);
                    bbox.expand(eval_surface_point_clamped(&face.surface, p_b[0], p_b[1])?);
                    if dir[0] == 0.0 {
                        continue;
                    }
                    t_panels.clear();
                    t_panels.push((t0, t1));
                }
                Curve2d::Circle { .. } => push_uniform_panels(t0, t1, FRAC_PI_2, &mut t_panels),
                Curve2d::Nurbs(nc) => push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut t_panels),
            }

            for &(ta, tb) in &t_panels {
                let ht = 0.5 * (tb - ta);
                let ct = 0.5 * (ta + tb);
                for (&xt, &wt) in gl.0.iter().zip(gl.1.iter()) {
                    let t = ct + ht * xt;
                    let uv = eval_curve2d_clamped(&seg.pcurve, t)?;
                    let duv = eval_curve2d_deriv_clamped(&seg.pcurve, t)?;
                    bbox.expand(eval_surface_point_clamped(&face.surface, uv[0], uv[1])?);

                    let du_dt = duv[0];
                    if du_dt == 0.0 {
                        continue;
                    }
                    let v = uv[1];
                    let (v_lo, v_hi, v_dir) = if v >= v_ref {
                        (v_ref, v, 1.0)
                    } else {
                        (v, v_ref, -1.0)
                    };
                    if v_hi <= v_lo {
                        continue;
                    }

                    let outer_w = -loop_sign * (ht * wt) * du_dt * v_dir;
                    push_surface_v_panels(&face.surface, v_lo, v_hi, &mut v_panels);
                    for &(va, vb) in &v_panels {
                        let hv = 0.5 * (vb - va);
                        let cv = 0.5 * (va + vb);
                        for (&xv, &wv) in gl.0.iter().zip(gl.1.iter()) {
                            let eta = cv + hv * xv;
                            let w_uv = outer_w * hv * wv;
                            let d = eval_surface_derivatives_clamped(&face.surface, uv[0], eta)?;
                            let q = shifted_surface_point(&face.surface, uv[0], eta, p0, d.p);
                            face_acc.add_sample(q, cross3(d.du, d.dv), w_uv, sense_sign);
                        }
                    }
                }
            }
        }
        Ok(())
    };

    integrate_loop(&signed.outer, signed.outer_sign)?;
    for (inner, in_sign) in &signed.inners {
        integrate_loop(inner, *in_sign)?;
    }

    face_acc.commit("trimmed curved face", acc)?;
    expand_trimmed_surface_extrema(&face.surface, signed, bbox)
}

fn finalize_solid_moments(
    acc: MomentAccum,
    density: f64,
    p0: [f64; 3],
    bounding_box: ([f64; 3], [f64; 3]),
) -> Result<MassProperties, BrepError> {
    if !acc.vol.is_finite() || acc.vol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "solid has non-positive enclosed volume {}",
            acc.vol
        )));
    }
    if !acc.area.is_finite() || acc.area <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "solid has non-positive surface area {}",
            acc.area
        )));
    }

    let mass = density * acc.vol;
    let d = scale3(acc.m1, 1.0 / acc.vol);
    let centroid = add3(p0, d);
    if !mass.is_finite() || mass <= 0.0 || centroid.iter().any(|v| !v.is_finite()) {
        return Err(BrepError::DegenerateTopology(
            "solid mass or centroid overflowed".to_string(),
        ));
    }

    // Second central moment C = J_anchor - V * (d outer d).
    let mut cov = acc.j;
    outer_sym_add(&mut cov, d, -acc.vol);
    symmetrize_3x3(&mut cov);

    let trace_cov = cov[0][0] + cov[1][1] + cov[2][2];
    let mut inertia_centroid = [
        [
            density * (trace_cov - cov[0][0]),
            -density * cov[0][1],
            -density * cov[0][2],
        ],
        [
            -density * cov[1][0],
            density * (trace_cov - cov[1][1]),
            -density * cov[1][2],
        ],
        [
            -density * cov[2][0],
            -density * cov[2][1],
            density * (trace_cov - cov[2][2]),
        ],
    ];
    symmetrize_3x3(&mut inertia_centroid);

    build_mass_properties(
        acc.vol,
        acc.area,
        mass,
        density,
        centroid,
        inertia_centroid,
        bounding_box,
    )
}

fn build_mass_properties(
    volume: f64,
    surface_area: f64,
    mass: f64,
    density: f64,
    centroid: [f64; 3],
    inertia_centroid: [[f64; 3]; 3],
    bounding_box: ([f64; 3], [f64; 3]),
) -> Result<MassProperties, BrepError> {
    let mut inertia_origin = [[0.0_f64; 3]; 3];
    add_inertia_shifted(&mut inertia_origin, &inertia_centroid, mass, centroid);
    symmetrize_3x3(&mut inertia_origin);

    let (principal_moments, principal_axes) = jacobi_eigen_3x3(inertia_centroid)?;
    Ok(MassProperties {
        volume,
        surface_area,
        mass,
        density,
        centroid,
        inertia_origin,
        inertia_centroid,
        principal_moments,
        principal_axes,
        bounding_box,
    })
}

fn jacobi_eigen_3x3(mat: [[f64; 3]; 3]) -> Result<([f64; 3], [[f64; 3]; 3]), BrepError> {
    if mat.iter().flatten().any(|v| !v.is_finite()) {
        return Err(BrepError::DegenerateTopology(
            "inertia tensor contains non-finite entries".to_string(),
        ));
    }
    let mut a = mat;
    symmetrize_3x3(&mut a);

    let scale = a[0][0]
        .abs()
        .max(a[1][1].abs())
        .max(a[2][2].abs())
        .max(a[0][1].abs())
        .max(a[0][2].abs())
        .max(a[1][2].abs());
    if scale <= 0.0 || !scale.is_finite() {
        return Err(BrepError::DegenerateTopology(
            "degenerate zero inertia tensor".to_string(),
        ));
    }

    let inv_scale = 1.0 / scale;
    let mut m = [
        [
            a[0][0] * inv_scale,
            a[0][1] * inv_scale,
            a[0][2] * inv_scale,
        ],
        [
            a[1][0] * inv_scale,
            a[1][1] * inv_scale,
            a[1][2] * inv_scale,
        ],
        [
            a[2][0] * inv_scale,
            a[2][1] * inv_scale,
            a[2][2] * inv_scale,
        ],
    ];
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = m[0][1].abs();
        if m[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = m[0][2].abs();
        }
        if m[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = m[1][2].abs();
        }
        if max_off <= 1e-15 {
            break;
        }

        let mpq = m[p][q];
        let tau = (m[q][q] - m[p][p]) / (2.0 * mpq);
        let t = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;
        let r = 3 - p - q;

        m[p][p] -= t * mpq;
        m[q][q] += t * mpq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        let gpr = m[p][r];
        let gqr = m[q][r];
        let new_pr = c * gpr - s * gqr;
        let new_qr = s * gpr + c * gqr;
        m[p][r] = new_pr;
        m[r][p] = new_pr;
        m[q][r] = new_qr;
        m[r][q] = new_qr;

        let vp = vecs[p];
        let vq = vecs[q];
        vecs[p] = sub3(scale3(vp, c), scale3(vq, s));
        vecs[q] = add3(scale3(vp, s), scale3(vq, c));
    }

    let mut pairs = [
        (m[0][0] * scale, vecs[0]),
        (m[1][1] * scale, vecs[1]),
        (m[2][2] * scale, vecs[2]),
    ];
    pairs.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

    let e0 = normalize3(pairs[0].1, "principal axis 0")?;
    let e1_ortho = sub3(pairs[1].1, scale3(e0, dot3(pairs[1].1, e0)));
    let e1 = normalize3(e1_ortho, "principal axis 1")?;
    let e2 = normalize3(cross3(e0, e1), "principal axis 2")?;

    Ok(([pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2]))
}

#[derive(Debug, Clone, Copy)]
struct NurbsBboxSeeds {
    min_uv: [[f64; 2]; 3],
    min_val: [f64; 3],
    max_uv: [[f64; 2]; 3],
    max_val: [f64; 3],
    populated: bool,
}

impl NurbsBboxSeeds {
    fn new() -> Self {
        Self {
            min_uv: [[0.0; 2]; 3],
            min_val: [f64::INFINITY; 3],
            max_uv: [[0.0; 2]; 3],
            max_val: [f64::NEG_INFINITY; 3],
            populated: false,
        }
    }

    fn record(&mut self, u: f64, v: f64, p: [f64; 3]) {
        self.populated = true;
        if p[0] < self.min_val[0] {
            self.min_val[0] = p[0];
            self.min_uv[0] = [u, v];
        }
        if p[1] < self.min_val[1] {
            self.min_val[1] = p[1];
            self.min_uv[1] = [u, v];
        }
        if p[2] < self.min_val[2] {
            self.min_val[2] = p[2];
            self.min_uv[2] = [u, v];
        }
        if p[0] > self.max_val[0] {
            self.max_val[0] = p[0];
            self.max_uv[0] = [u, v];
        }
        if p[1] > self.max_val[1] {
            self.max_val[1] = p[1];
            self.max_uv[1] = [u, v];
        }
        if p[2] > self.max_val[2] {
            self.max_val[2] = p[2];
            self.max_uv[2] = [u, v];
        }
    }
}

fn expand_curve_bbox(
    curve: &Curve,
    t_range: (f64, f64),
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    let (t0, t1) = t_range;
    bbox.expand(curve.try_eval(t0)?);
    bbox.expand(curve.try_eval(t1)?);
    match curve {
        Curve::Line { .. } => {}
        Curve::Circle {
            axis,
            ref_dir,
            radius,
            ..
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let axes = [
                (ref_dir[0] * radius, v_dir[0] * radius),
                (ref_dir[1] * radius, v_dir[1] * radius),
                (ref_dir[2] * radius, v_dir[2] * radius),
            ];
            expand_trig_curve_extrema(curve, t0, t1, axes, bbox)?;
        }
        Curve::Ellipse {
            axis,
            major_dir,
            major_radius,
            minor_radius,
            ..
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let axes = [
                (major_dir[0] * major_radius, minor_dir[0] * minor_radius),
                (major_dir[1] * major_radius, minor_dir[1] * minor_radius),
                (major_dir[2] * major_radius, minor_dir[2] * minor_radius),
            ];
            expand_trig_curve_extrema(curve, t0, t1, axes, bbox)?;
        }
        Curve::Nurbs(nc) => {
            let mut panels = Vec::new();
            push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
            for &(ta, tb) in &panels {
                const SAMPLES: usize = 16;
                for k in 0..=SAMPLES {
                    let frac = (k as f64) / (SAMPLES as f64);
                    let t = ta + (tb - ta) * frac;
                    bbox.expand(curve.try_eval(t)?);
                }
            }
        }
    }
    Ok(())
}

fn expand_trig_curve_extrema(
    curve: &Curve,
    t0: f64,
    t1: f64,
    axes: [(f64, f64); 3],
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    for (cx, cy) in axes {
        if cx.hypot(cy) > 1e-15 {
            let t_base = cy.atan2(cx);
            for cand_base in [t_base, t_base + PI] {
                for t in periodic_in_interval(cand_base, t0, t1) {
                    bbox.expand(curve.try_eval(t)?);
                }
            }
        }
    }
    Ok(())
}

fn expand_surface_rect_extrema(
    surface: &Surface,
    rect: UvRect,
    seeds: &NurbsBboxSeeds,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    let ((u0, u1), (v0, v1)) = rect;
    for u in [u0, u1] {
        for v in [v0, v1] {
            bbox.expand(eval_surface_point_clamped(surface, u, v)?);
        }
    }

    match surface {
        Surface::Plane { .. } => {}
        Surface::Cylinder { axis, ref_dir, .. } | Surface::Cone { axis, ref_dir, .. } => {
            let v_dir = cross3(*axis, *ref_dir);
            expand_u_boundary_extrema(surface, *ref_dir, v_dir, rect, bbox)?;
        }
        Surface::Sphere { axis, ref_dir, .. } => {
            let v_dir = cross3(*axis, *ref_dir);
            for dir in CARDINAL_DIRS {
                let xv = dot3(dir, *ref_dir);
                let yv = dot3(dir, v_dir);
                let zv = dot3(dir, *axis).clamp(-1.0, 1.0);
                let v_cand = zv.asin();
                if v_cand >= v0 - 1e-13 && v_cand <= v1 + 1e-13 {
                    let vc = v_cand.clamp(v0, v1);
                    if xv.hypot(yv) <= 1e-15 {
                        bbox.expand(eval_surface_point_clamped(surface, 0.5 * (u0 + u1), vc)?);
                    } else {
                        for uc in periodic_in_interval(yv.atan2(xv), u0, u1) {
                            bbox.expand(eval_surface_point_clamped(surface, uc, vc)?);
                        }
                    }
                }
            }
            expand_axis_frame_boundary_extrema(surface, *axis, *ref_dir, v_dir, rect, bbox)?;
        }
        Surface::Torus { axis, ref_dir, .. } => {
            let v_dir = cross3(*axis, *ref_dir);
            for (uc, vc) in torus_extremum_uv_candidates(*axis, *ref_dir, v_dir, rect) {
                bbox.expand(eval_surface_point_clamped(surface, uc, vc)?);
            }
            expand_axis_frame_boundary_extrema(surface, *axis, *ref_dir, v_dir, rect, bbox)?;
        }
        Surface::Nurbs(_) => {
            if seeds.populated {
                for axis_idx in 0..=2 {
                    for (seed_uv, sign) in [
                        (seeds.min_uv[axis_idx], 1.0),
                        (seeds.max_uv[axis_idx], -1.0),
                    ] {
                        let (ru, rv) =
                            refine_nurbs_extremum_uv(surface, seed_uv, rect, axis_idx, sign)?;
                        bbox.expand(eval_surface_point_clamped(surface, ru, rv)?);
                    }
                }
            }
        }
    }
    Ok(())
}

fn expand_trimmed_surface_extrema(
    surface: &Surface,
    signed: &SignedFaceUvLoops,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    if matches!(surface, Surface::Plane { .. }) {
        return Ok(());
    }

    let mut uv_polys = Vec::with_capacity(1 + signed.inners.len());
    uv_polys.push(sample_uv_segs_polygon(&signed.outer)?);
    for (inn, _) in &signed.inners {
        uv_polys.push(sample_uv_segs_polygon(inn)?);
    }

    let dom = signed.uv_bounds;
    let ((u0, u1), (v0, v1)) = dom;

    let accept_if_inside = |u: f64,
                            v: f64,
                            bbox: &mut BboxAccum|
     -> Result<Option<[f64; 3]>, BrepError> {
        if classify_uv_point_in_face(surface, [u, v], &uv_polys, dom, 1e-7) != PointInUv::Outside {
            let p = eval_surface_point_clamped(surface, u, v)?;
            bbox.expand(p);
            return Ok(Some(p));
        }
        Ok(None)
    };

    match surface {
        Surface::Plane { .. } | Surface::Cylinder { .. } | Surface::Cone { .. } => {
            accept_if_inside(0.5 * (u0 + u1), 0.5 * (v0 + v1), bbox)?;
        }
        Surface::Sphere { axis, ref_dir, .. } => {
            let v_dir = cross3(*axis, *ref_dir);
            for dir in CARDINAL_DIRS {
                let xv = dot3(dir, *ref_dir);
                let yv = dot3(dir, v_dir);
                let zv = dot3(dir, *axis).clamp(-1.0, 1.0);
                let vc = zv.asin();
                if xv.hypot(yv) <= 1e-15 {
                    let has_pole = uv_polys
                        .iter()
                        .flatten()
                        .any(|pt| (pt[1] - vc).abs() <= 1e-5);
                    if has_pole {
                        bbox.expand(eval_surface_point_clamped(surface, 0.5 * (u0 + u1), vc)?);
                    }
                } else {
                    for uc in periodic_in_interval(yv.atan2(xv), u0, u1) {
                        accept_if_inside(uc, vc, bbox)?;
                    }
                }
            }
        }
        Surface::Torus { axis, ref_dir, .. } => {
            let v_dir = cross3(*axis, *ref_dir);
            for (uc, vc) in torus_extremum_uv_candidates(*axis, *ref_dir, v_dir, dom) {
                accept_if_inside(uc, vc, bbox)?;
            }
        }
        Surface::Nurbs(ns) => {
            let mut seeds = NurbsBboxSeeds::new();
            let (du0, du1) = ns.domain_u();
            let (dv0, dv1) = ns.domain_v();
            let (cu0, cu1) = (u0.max(du0), u1.min(du1));
            let (cv0, cv1) = (v0.max(dv0), v1.min(dv1));
            if cu1 > cu0 && cv1 > cv0 {
                const GRID: usize = 8;
                for iu in 0..=GRID {
                    let u = cu0 + (cu1 - cu0) * ((iu as f64) / (GRID as f64));
                    for iv in 0..=GRID {
                        let v = cv0 + (cv1 - cv0) * ((iv as f64) / (GRID as f64));
                        if let Some(p) = accept_if_inside(u, v, bbox)? {
                            seeds.record(u, v, p);
                        }
                    }
                }
                if seeds.populated {
                    let clamp_dom = ((cu0, cu1), (cv0, cv1));
                    for axis_idx in 0..=2 {
                        for (seed_uv, sign) in [
                            (seeds.min_uv[axis_idx], 1.0),
                            (seeds.max_uv[axis_idx], -1.0),
                        ] {
                            let (ru, rv) = refine_nurbs_extremum_uv(
                                surface, seed_uv, clamp_dom, axis_idx, sign,
                            )?;
                            accept_if_inside(ru, rv, bbox)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn torus_extremum_uv_candidates(
    axis: [f64; 3],
    ref_dir: [f64; 3],
    v_dir: [f64; 3],
    rect: UvRect,
) -> Vec<(f64, f64)> {
    let ((u0, u1), (v0, v1)) = rect;
    let mut out = Vec::new();
    for k in 0..=2 {
        let rk = ref_dir[k];
        let wk = v_dir[k];
        let ak = axis[k];
        let rho_k = rk.hypot(wk);
        let u_list = if rho_k > 1e-15 {
            let ub = wk.atan2(rk);
            vec![(ub, rho_k), (ub + PI, -rho_k)]
        } else {
            vec![(0.5 * (u0 + u1), 0.0)]
        };
        for (u_base, signed_rho) in u_list {
            let u_cands = if rho_k > 1e-15 {
                periodic_in_interval(u_base, u0, u1)
            } else {
                vec![u_base]
            };
            let v_base = ak.atan2(signed_rho);
            for vb in [v_base, v_base + PI] {
                for vc in periodic_in_interval(vb, v0, v1) {
                    for &uc in &u_cands {
                        out.push((uc, vc));
                    }
                }
            }
        }
    }
    out
}

fn expand_u_boundary_extrema(
    surface: &Surface,
    ref_dir: [f64; 3],
    v_dir: [f64; 3],
    rect: UvRect,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    let ((u0, u1), (v0, v1)) = rect;
    for k in 0..=2 {
        let rk = ref_dir[k];
        let wk = v_dir[k];
        if rk.hypot(wk) > 1e-15 {
            let ub = wk.atan2(rk);
            for base in [ub, ub + PI] {
                for uc in periodic_in_interval(base, u0, u1) {
                    for vc in [v0, v1] {
                        bbox.expand(eval_surface_point_clamped(surface, uc, vc)?);
                    }
                }
            }
        }
    }
    Ok(())
}

fn expand_axis_frame_boundary_extrema(
    surface: &Surface,
    axis: [f64; 3],
    ref_dir: [f64; 3],
    v_dir: [f64; 3],
    rect: UvRect,
    bbox: &mut BboxAccum,
) -> Result<(), BrepError> {
    expand_u_boundary_extrema(surface, ref_dir, v_dir, rect, bbox)?;
    let ((u0, u1), (v0, v1)) = rect;
    for k in 0..=2 {
        let rk = ref_dir[k];
        let wk = v_dir[k];
        let ak = axis[k];
        for uc in [u0, u1] {
            let (su, cu) = uc.sin_cos();
            let proj = rk * cu + wk * su;
            if ak.hypot(proj) > 1e-15 {
                let vb = ak.atan2(proj);
                for base in [vb, vb + PI] {
                    for vc in periodic_in_interval(base, v0, v1) {
                        bbox.expand(eval_surface_point_clamped(surface, uc, vc)?);
                    }
                }
            }
        }
    }
    Ok(())
}

fn periodic_in_interval(base: f64, lo: f64, hi: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let k_min = ((lo - base) / TAU).ceil() as i64;
    let k_max = ((hi - base) / TAU).floor() as i64;
    for k in k_min..=k_max {
        let val = base + (k as f64) * TAU;
        if val >= lo - 1e-13 && val <= hi + 1e-13 {
            out.push(val.clamp(lo, hi));
        }
    }
    out
}

fn refine_nurbs_extremum_uv(
    surface: &Surface,
    seed: [f64; 2],
    rect: UvRect,
    axis_idx: usize,
    sign: f64,
) -> Result<(f64, f64), BrepError> {
    let ((u0, u1), (v0, v1)) = rect;
    let mut u = seed[0].clamp(u0, u1);
    let mut v = seed[1].clamp(v0, v1);
    let span = (u1 - u0).hypot(v1 - v0).max(1e-12);

    for _ in 0..16 {
        let d = eval_surface_derivatives_clamped(surface, u, v)?;
        let f_cur = sign * d.p[axis_idx];
        let gu = sign * d.du[axis_idx];
        let gv = sign * d.dv[axis_idx];

        let pin_u = (u <= u0 + 1e-14 && gu >= 0.0) || (u >= u1 - 1e-14 && gu <= 0.0);
        let pin_v = (v <= v0 + 1e-14 && gv >= 0.0) || (v >= v1 - 1e-14 && gv <= 0.0);
        let eff_gu = if pin_u { 0.0 } else { gu };
        let eff_gv = if pin_v { 0.0 } else { gv };
        if eff_gu.hypot(eff_gv) <= 1e-13 {
            break;
        }

        let (mut du, mut dv) = if !pin_u && !pin_v {
            let h00 = sign * d.duu[axis_idx];
            let h01 = sign * d.duv[axis_idx];
            let h11 = sign * d.dvv[axis_idx];
            let det = h00 * h11 - h01 * h01;
            if det > 1e-12 && h00 > 0.0 {
                (
                    -(h11 * eff_gu - h01 * eff_gv) / det,
                    -(-h01 * eff_gu + h00 * eff_gv) / det,
                )
            } else {
                let gnorm = eff_gu.hypot(eff_gv);
                (-0.1 * span * eff_gu / gnorm, -0.1 * span * eff_gv / gnorm)
            }
        } else if !pin_u {
            let h00 = sign * d.duu[axis_idx];
            if h00 > 1e-12 {
                (-eff_gu / h00, 0.0)
            } else {
                (-0.1 * span * eff_gu.signum(), 0.0)
            }
        } else {
            let h11 = sign * d.dvv[axis_idx];
            if h11 > 1e-12 {
                (0.0, -eff_gv / h11)
            } else {
                (0.0, -0.1 * span * eff_gv.signum())
            }
        };

        if eff_gu * du + eff_gv * dv >= 0.0 {
            let gnorm = eff_gu.hypot(eff_gv);
            du = -0.1 * span * eff_gu / gnorm;
            dv = -0.1 * span * eff_gv / gnorm;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..16 {
            let nu = (u + alpha * du).clamp(u0, u1);
            let nv = (v + alpha * dv).clamp(v0, v1);
            let np = eval_surface_point_clamped(surface, nu, nv)?;
            if sign * np[axis_idx] < f_cur - 1e-15 {
                let moved = (nu - u).hypot(nv - v);
                u = nu;
                v = nv;
                accepted = moved > 1e-14;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Ok((u, v))
}

fn clamp_surface_v(surface: &Surface, v: f64) -> f64 {
    if let Surface::Nurbs(ns) = surface {
        let (v0, v1) = ns.domain_v();
        v.clamp(v0, v1)
    } else {
        v
    }
}

fn clamp_surface_uv(surface: &Surface, u: f64, v: f64) -> (f64, f64) {
    if let Surface::Nurbs(ns) = surface {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        let uc = if u >= u0 - 1e-10 && u <= u1 + 1e-10 {
            u.clamp(u0, u1)
        } else {
            u
        };
        let vc = if v >= v0 - 1e-10 && v <= v1 + 1e-10 {
            v.clamp(v0, v1)
        } else {
            v
        };
        (uc, vc)
    } else {
        (u, v)
    }
}

fn eval_surface_point_clamped(surface: &Surface, u: f64, v: f64) -> Result<[f64; 3], BrepError> {
    let (uc, vc) = clamp_surface_uv(surface, u, v);
    surface.try_eval(uc, vc)
}

fn eval_surface_derivatives_clamped(
    surface: &Surface,
    u: f64,
    v: f64,
) -> Result<SurfaceDerivatives, BrepError> {
    let (uc, vc) = clamp_surface_uv(surface, u, v);
    surface.derivatives(uc, vc)
}

fn clamp_curve2d_t(pc: &Curve2d, t: f64) -> f64 {
    if let Curve2d::Nurbs(nc) = pc {
        let (t0, t1) = nc.domain();
        if t >= t0 - 1e-10 && t <= t1 + 1e-10 {
            return t.clamp(t0, t1);
        }
    }
    t
}

fn eval_curve2d_clamped(pc: &Curve2d, t: f64) -> Result<[f64; 2], BrepError> {
    pc.eval(clamp_curve2d_t(pc, t))
}

fn eval_curve2d_deriv_clamped(pc: &Curve2d, t: f64) -> Result<[f64; 2], BrepError> {
    pc.eval_derivative(clamp_curve2d_t(pc, t))
}

fn eval_curve_shifted(curve: &Curve, t: f64, p0: [f64; 3]) -> Result<[f64; 3], BrepError> {
    match curve {
        Curve::Line { origin, dir } => Ok(add3(sub3(*origin, p0), scale3(*dir, t))),
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (s, c) = t.sin_cos();
            let radial = add3(scale3(*ref_dir, c), scale3(v_dir, s));
            Ok(add3(sub3(*center, p0), scale3(radial, *radius)))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let minor_dir = cross3(*axis, *major_dir);
            let (s, c) = t.sin_cos();
            Ok(add3(
                sub3(*center, p0),
                add3(
                    scale3(*major_dir, *major_radius * c),
                    scale3(minor_dir, *minor_radius * s),
                ),
            ))
        }
        Curve::Nurbs(nc) => Ok(sub3(nc.eval(t)?, p0)),
    }
}

fn shifted_surface_point(
    surface: &Surface,
    u: f64,
    v: f64,
    p0: [f64; 3],
    raw_p: [f64; 3],
) -> [f64; 3] {
    match surface {
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            add3(
                sub3(*origin, p0),
                add3(scale3(radial, *radius), scale3(*axis, v)),
            )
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
            add3(sub3(*apex, p0), scale3(dir, v))
        }
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u.sin_cos();
            let (sv, cv) = v.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            let unit = add3(scale3(radial, cv), scale3(*axis, sv));
            add3(sub3(*center, p0), scale3(unit, *radius))
        }
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => {
            let v_dir = cross3(*axis, *ref_dir);
            let (su, cu) = u.sin_cos();
            let (sv, cv) = v.sin_cos();
            let radial = add3(scale3(*ref_dir, cu), scale3(v_dir, su));
            let r_ring = *major_radius + *minor_radius * cv;
            add3(
                sub3(*center, p0),
                add3(scale3(radial, r_ring), scale3(*axis, *minor_radius * sv)),
            )
        }
        Surface::Plane { .. } | Surface::Nurbs(_) => sub3(raw_p, p0),
    }
}

#[inline]
fn scale_moments6(m: [f64; 6], s: f64) -> [f64; 6] {
    [m[0] * s, m[1] * s, m[2] * s, m[3] * s, m[4] * s, m[5] * s]
}

#[inline]
fn add_moments6(dst: &mut [f64; 6], src: [f64; 6]) {
    dst[0] += src[0];
    dst[1] += src[1];
    dst[2] += src[2];
    dst[3] += src[3];
    dst[4] += src[4];
    dst[5] += src[5];
}

#[inline]
fn add3_scaled(dst: &mut [f64; 3], v: [f64; 3], s: f64) {
    dst[0] += s * v[0];
    dst[1] += s * v[1];
    dst[2] += s * v[2];
}

#[inline]
fn outer_sym_add(dst: &mut [[f64; 3]; 3], v: [f64; 3], s: f64) {
    let sx = s * v[0];
    let sy = s * v[1];
    let sz = s * v[2];
    dst[0][0] += sx * v[0];
    dst[0][1] += sx * v[1];
    dst[0][2] += sx * v[2];
    dst[1][0] += sy * v[0];
    dst[1][1] += sy * v[1];
    dst[1][2] += sy * v[2];
    dst[2][0] += sz * v[0];
    dst[2][1] += sz * v[1];
    dst[2][2] += sz * v[2];
}

#[inline]
fn outer_pair_sym_add(dst: &mut [[f64; 3]; 3], a: [f64; 3], b: [f64; 3], s: f64) {
    dst[0][0] += s * 2.0 * a[0] * b[0];
    dst[1][1] += s * 2.0 * a[1] * b[1];
    dst[2][2] += s * 2.0 * a[2] * b[2];
    let c01 = s * (a[0] * b[1] + a[1] * b[0]);
    let c02 = s * (a[0] * b[2] + a[2] * b[0]);
    let c12 = s * (a[1] * b[2] + a[2] * b[1]);
    dst[0][1] += c01;
    dst[1][0] += c01;
    dst[0][2] += c02;
    dst[2][0] += c02;
    dst[1][2] += c12;
    dst[2][1] += c12;
}

#[inline]
fn add_mat_scaled(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3], s: f64) {
    dst[0][0] += s * src[0][0];
    dst[0][1] += s * src[0][1];
    dst[0][2] += s * src[0][2];
    dst[1][0] += s * src[1][0];
    dst[1][1] += s * src[1][1];
    dst[1][2] += s * src[1][2];
    dst[2][0] += s * src[2][0];
    dst[2][1] += s * src[2][1];
    dst[2][2] += s * src[2][2];
}

#[inline]
fn symmetrize_3x3(m: &mut [[f64; 3]; 3]) {
    let s01 = 0.5 * (m[0][1] + m[1][0]);
    let s02 = 0.5 * (m[0][2] + m[2][0]);
    let s12 = 0.5 * (m[1][2] + m[2][1]);
    m[0][1] = s01;
    m[1][0] = s01;
    m[0][2] = s02;
    m[2][0] = s02;
    m[1][2] = s12;
    m[2][1] = s12;
}

#[inline]
fn add_inertia_shifted(dst: &mut [[f64; 3]; 3], base: &[[f64; 3]; 3], mass: f64, r: [f64; 3]) {
    let r2 = dot3(r, r);
    dst[0][0] += base[0][0] + mass * (r2 - r[0] * r[0]);
    dst[1][1] += base[1][1] + mass * (r2 - r[1] * r[1]);
    dst[2][2] += base[2][2] + mass * (r2 - r[2] * r[2]);
    let d01 = mass * (-r[0] * r[1]);
    let d02 = mass * (-r[0] * r[2]);
    let d12 = mass * (-r[1] * r[2]);
    dst[0][1] += base[0][1] + d01;
    dst[1][0] += base[1][0] + d01;
    dst[0][2] += base[0][2] + d02;
    dst[2][0] += base[2][0] + d02;
    dst[1][2] += base[1][2] + d12;
    dst[2][1] += base[2][1] + d12;
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use cadr_nurbs::{NurbsCurve, NurbsSurface};

    use super::{MassProperties, combine_mass_properties};
    use crate::arena::{LoopId, ShellId};
    use crate::boolean::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::surface::{Curve, Curve2d, Surface, add3, cross3, dot3, norm3, scale3, sub3};
    use crate::topology::{
        BrepModel, Edge, Face, Shell, Solid, make_cone, make_sphere, make_torus,
    };

    fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
        let scale = expected.abs().max(1.0);
        let diff = (actual - expected).abs();
        assert!(
            diff <= rel_tol * scale,
            "{label}: expected {expected}, got {actual} (diff {diff}, rel {})",
            diff / scale
        );
    }

    fn assert_vec3_rel_close(actual: [f64; 3], expected: [f64; 3], rel_tol: f64, label: &str) {
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_rel_close(a, e, rel_tol, &format!("{label}[{idx}]"));
        }
    }

    fn assert_mat3_rel_close(
        actual: [[f64; 3]; 3],
        expected: [[f64; 3]; 3],
        rel_tol: f64,
        label: &str,
    ) {
        let scale = expected
            .iter()
            .flatten()
            .fold(1.0_f64, |acc, v| acc.max(v.abs()));
        for (i, (ra, re)) in actual.iter().zip(expected.iter()).enumerate() {
            for (j, (&a, &e)) in ra.iter().zip(re.iter()).enumerate() {
                let diff = (a - e).abs();
                assert!(
                    diff <= rel_tol * scale,
                    "{label}[{i}][{j}]: expected {e}, got {a} (diff {diff})"
                );
            }
        }
    }

    fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
    }

    fn check_eigendecomposition(mp: &MassProperties, rel_tol: f64) {
        let [m0, m1, m2] = mp.principal_moments;
        assert!(
            m0 <= m1 && m1 <= m2,
            "principal moments not sorted: {:?}",
            mp.principal_moments
        );

        let [e0, e1, e2] = mp.principal_axes;
        assert!((norm3(e0) - 1.0).abs() < 1e-12);
        assert!((norm3(e1) - 1.0).abs() < 1e-12);
        assert!((norm3(e2) - 1.0).abs() < 1e-12);
        assert!(dot3(e0, e1).abs() < 1e-12);
        assert!(dot3(e0, e2).abs() < 1e-12);
        assert!(dot3(e1, e2).abs() < 1e-12);
        let det = dot3(cross3(e0, e1), e2);
        assert!((det - 1.0).abs() < 1e-12, "principal axes det = {det}");

        assert_vec3_rel_close(
            mat3_mul_vec(mp.inertia_centroid, e0),
            scale3(e0, m0),
            rel_tol,
            "Ae0",
        );
        assert_vec3_rel_close(
            mat3_mul_vec(mp.inertia_centroid, e1),
            scale3(e1, m1),
            rel_tol,
            "Ae1",
        );
        assert_vec3_rel_close(
            mat3_mul_vec(mp.inertia_centroid, e2),
            scale3(e2, m2),
            rel_tol,
            "Ae2",
        );

        let mut recon = [[0.0_f64; 3]; 3];
        for (&val, &ax) in mp.principal_moments.iter().zip(mp.principal_axes.iter()) {
            super::outer_sym_add(&mut recon, ax, val);
        }
        assert_mat3_rel_close(
            recon,
            mp.inertia_centroid,
            rel_tol,
            "spectral reconstruction",
        );
    }

    fn steiner_origin_from_centroid(ic: [[f64; 3]; 3], mass: f64, c: [f64; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        super::add_inertia_shifted(&mut out, &ic, mass, c);
        out
    }

    #[test]
    fn mass_props_off_origin_box() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let origin = [3.0, -5.0, 7.0];
        let size = [2.0, 4.0, 6.0];
        let density = 2.5;
        let solid = model.make_box(origin, size)?;
        let mp = model.mass_properties(solid, density)?;

        let vol = 48.0;
        let area = 88.0;
        let mass = density * vol;
        let centroid = [4.0, -3.0, 10.0];
        let ic = [
            [mass * (16.0 + 36.0) / 12.0, 0.0, 0.0],
            [0.0, mass * (4.0 + 36.0) / 12.0, 0.0],
            [0.0, 0.0, mass * (4.0 + 16.0) / 12.0],
        ];
        let io = steiner_origin_from_centroid(ic, mass, centroid);

        assert_rel_close(mp.volume, vol, 1e-12, "box volume");
        assert_rel_close(mp.surface_area, area, 1e-12, "box area");
        assert_rel_close(mp.mass, mass, 1e-12, "box mass");
        assert_rel_close(mp.density, density, 1e-12, "box density");
        assert_vec3_rel_close(mp.centroid, centroid, 1e-12, "box centroid");
        assert_mat3_rel_close(mp.inertia_centroid, ic, 1e-12, "box inertia_centroid");
        assert_mat3_rel_close(mp.inertia_origin, io, 1e-12, "box inertia_origin");
        assert_vec3_rel_close(
            mp.principal_moments,
            [200.0, 400.0, 520.0],
            1e-12,
            "box principal_moments",
        );
        check_eigendecomposition(&mp, 1e-12);
        assert_vec3_rel_close(mp.bounding_box.0, origin, 1e-12, "box min");
        assert_vec3_rel_close(mp.bounding_box.1, [5.0, -1.0, 13.0], 1e-12, "box max");
        Ok(())
    }

    #[test]
    fn mass_props_tilted_off_origin_cylinder() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let origin = [2.0, -3.0, 1.5];
        let raw_axis = [1.0, 2.0, 2.0];
        let unit_axis = scale3(raw_axis, 1.0 / norm3(raw_axis));
        let r = 1.5_f64;
        let h = 5.0_f64;
        let density = 1.8_f64;

        let solid = model.make_cylinder(origin, raw_axis, r, h)?;
        let mp = model.mass_properties(solid, density)?;

        let vol = PI * r * r * h;
        let area = 2.0 * PI * r * (r + h);
        let mass = density * vol;
        let centroid = add3(origin, scale3(unit_axis, 0.5 * h));
        let i_par = 0.5 * mass * r * r;
        let i_perp = mass * (3.0 * r * r + h * h) / 12.0;

        let mut ic_expected = [[i_perp, 0.0, 0.0], [0.0, i_perp, 0.0], [0.0, 0.0, i_perp]];
        super::outer_sym_add(&mut ic_expected, unit_axis, i_par - i_perp);
        let io_expected = steiner_origin_from_centroid(ic_expected, mass, centroid);

        assert_rel_close(mp.volume, vol, 1e-11, "cyl volume");
        assert_rel_close(mp.surface_area, area, 1e-11, "cyl area");
        assert_rel_close(mp.mass, mass, 1e-11, "cyl mass");
        assert_vec3_rel_close(mp.centroid, centroid, 1e-11, "cyl centroid");
        assert_mat3_rel_close(mp.inertia_centroid, ic_expected, 1e-11, "cyl ic");
        assert_mat3_rel_close(mp.inertia_origin, io_expected, 1e-11, "cyl io");
        assert_vec3_rel_close(
            mp.principal_moments,
            [i_par, i_perp, i_perp],
            1e-11,
            "cyl principal_moments",
        );
        assert!((dot3(mp.principal_axes[0], unit_axis).abs() - 1.0).abs() < 1e-11);
        check_eigendecomposition(&mp, 1e-11);

        let top = add3(origin, scale3(unit_axis, h));
        let expected_min = [
            origin[0].min(top[0]) - r * (1.0 - unit_axis[0] * unit_axis[0]).sqrt(),
            origin[1].min(top[1]) - r * (1.0 - unit_axis[1] * unit_axis[1]).sqrt(),
            origin[2].min(top[2]) - r * (1.0 - unit_axis[2] * unit_axis[2]).sqrt(),
        ];
        let expected_max = [
            origin[0].max(top[0]) + r * (1.0 - unit_axis[0] * unit_axis[0]).sqrt(),
            origin[1].max(top[1]) + r * (1.0 - unit_axis[1] * unit_axis[1]).sqrt(),
            origin[2].max(top[2]) + r * (1.0 - unit_axis[2] * unit_axis[2]).sqrt(),
        ];
        assert_vec3_rel_close(mp.bounding_box.0, expected_min, 1e-11, "cyl bbox min");
        assert_vec3_rel_close(mp.bounding_box.1, expected_max, 1e-11, "cyl bbox max");
        Ok(())
    }

    #[test]
    fn mass_props_analytic_and_nurbs_sphere() -> Result<(), BrepError> {
        let r_a = 2.75_f64;
        let d_a = 3.0_f64;
        let (sph_model, sph_solid) = make_sphere(r_a)?;
        let mp_a = sph_model.mass_properties(sph_solid, d_a)?;

        let vol_a = (4.0 / 3.0) * PI * r_a.powi(3);
        let area_a = 4.0 * PI * r_a * r_a;
        let mass_a = d_a * vol_a;
        let i_a = 0.4 * mass_a * r_a * r_a;
        let ic_a = [[i_a, 0.0, 0.0], [0.0, i_a, 0.0], [0.0, 0.0, i_a]];

        assert_rel_close(mp_a.volume, vol_a, 1e-11, "analytic sphere vol");
        assert_rel_close(mp_a.surface_area, area_a, 1e-11, "analytic sphere area");
        assert_vec3_rel_close(
            mp_a.centroid,
            [0.0, 0.0, 0.0],
            1e-12,
            "analytic sphere centroid",
        );
        assert_mat3_rel_close(mp_a.inertia_centroid, ic_a, 1e-11, "analytic sphere ic");
        assert_vec3_rel_close(
            mp_a.principal_moments,
            [i_a, i_a, i_a],
            1e-11,
            "analytic sphere pm",
        );
        check_eigendecomposition(&mp_a, 1e-11);
        assert_vec3_rel_close(mp_a.bounding_box.0, [-r_a, -r_a, -r_a], 1e-12, "sphere min");
        assert_vec3_rel_close(mp_a.bounding_box.1, [r_a, r_a, r_a], 1e-12, "sphere max");

        // Revolved NURBS sphere with sense = false.
        let r_n = 2.0_f64;
        let d_n = 1.5_f64;
        let meridian = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            r_n,
            -FRAC_PI_2,
            PI,
        )?;
        let nurbs_sph =
            NurbsSurface::revolve_curve(&meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;
        let mut n_model = BrepModel::new();
        let v_south = n_model.add_vertex([0.0, 0.0, -r_n])?;
        let v_north = n_model.add_vertex([0.0, 0.0, r_n])?;
        let e_seam = n_model.edges.insert(Edge {
            start: v_south,
            end: v_north,
            curve: Curve::nurbs(meridian),
            t_range: (0.0, 1.0),
            radial_head: None,
        });
        let solid_id = n_model.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = n_model.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = n_model.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }
        let fid = n_model.faces.insert(Face {
            shell: shell_id,
            surface: Surface::nurbs(nurbs_sph),
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: false,
        });
        let lid = n_model.add_loop_from_iter(
            fid,
            true,
            [
                (
                    e_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 1.0],
                        dir: [1.0, 0.0],
                    }),
                ),
            ],
        )?;
        if let Some(f) = n_model.faces.get_mut(fid) {
            f.outer_loop = lid;
        }
        if let Some(sh) = n_model.shells.get_mut(shell_id) {
            sh.faces = vec![fid];
        }

        let mp_n = n_model.mass_properties(solid_id, d_n)?;
        let vol_n = (4.0 / 3.0) * PI * r_n.powi(3);
        let area_n = 4.0 * PI * r_n * r_n;
        let mass_n = d_n * vol_n;
        let i_n = 0.4 * mass_n * r_n * r_n;
        assert_rel_close(mp_n.volume, vol_n, 1e-10, "nurbs sphere vol");
        assert_rel_close(mp_n.surface_area, area_n, 1e-10, "nurbs sphere area");
        assert_vec3_rel_close(
            mp_n.centroid,
            [0.0, 0.0, 0.0],
            1e-11,
            "nurbs sphere centroid",
        );
        assert_vec3_rel_close(
            mp_n.principal_moments,
            [i_n, i_n, i_n],
            1e-10,
            "nurbs sphere pm",
        );
        check_eigendecomposition(&mp_n, 1e-10);
        assert_vec3_rel_close(
            mp_n.bounding_box.0,
            [-r_n, -r_n, -r_n],
            1e-11,
            "nurbs sphere min",
        );
        assert_vec3_rel_close(
            mp_n.bounding_box.1,
            [r_n, r_n, r_n],
            1e-11,
            "nurbs sphere max",
        );
        Ok(())
    }

    #[test]
    fn mass_props_cone() -> Result<(), BrepError> {
        let r = 2.25_f64;
        let h = 5.5_f64;
        let density = 2.0_f64;
        let (model, solid) = make_cone(r, h)?;
        let mp = model.mass_properties(solid, density)?;

        let vol = (1.0 / 3.0) * PI * r * r * h;
        let area = PI * r * (r + r.hypot(h));
        let mass = density * vol;
        let centroid = [0.0, 0.0, 0.25 * h];
        let i_zz = 0.3 * mass * r * r;
        let i_xx = 0.15 * mass * (r * r + 0.25 * h * h);
        let ic = [[i_xx, 0.0, 0.0], [0.0, i_xx, 0.0], [0.0, 0.0, i_zz]];
        let io = steiner_origin_from_centroid(ic, mass, centroid);

        assert_rel_close(mp.volume, vol, 1e-11, "cone vol");
        assert_rel_close(mp.surface_area, area, 1e-11, "cone area");
        assert_vec3_rel_close(mp.centroid, centroid, 1e-11, "cone centroid");
        assert_mat3_rel_close(mp.inertia_centroid, ic, 1e-11, "cone ic");
        assert_mat3_rel_close(mp.inertia_origin, io, 1e-11, "cone io");
        assert_vec3_rel_close(mp.principal_moments, [i_zz, i_xx, i_xx], 1e-11, "cone pm");
        check_eigendecomposition(&mp, 1e-11);
        assert_vec3_rel_close(mp.bounding_box.0, [-r, -r, 0.0], 1e-12, "cone min");
        assert_vec3_rel_close(mp.bounding_box.1, [r, r, h], 1e-12, "cone max");
        Ok(())
    }

    #[test]
    fn mass_props_torus() -> Result<(), BrepError> {
        let r_maj = 4.5_f64;
        let r_min = 1.35_f64;
        let density = 2.5_f64;
        let (model, solid) = make_torus(r_maj, r_min)?;
        let mp = model.mass_properties(solid, density)?;

        let vol = 2.0 * PI * PI * r_maj * r_min * r_min;
        let area = 4.0 * PI * PI * r_maj * r_min;
        let mass = density * vol;
        let i_zz = mass * (r_maj * r_maj + 0.75 * r_min * r_min);
        let i_xx = mass * (0.5 * r_maj * r_maj + 0.625 * r_min * r_min);
        let ic = [[i_xx, 0.0, 0.0], [0.0, i_xx, 0.0], [0.0, 0.0, i_zz]];

        assert_rel_close(mp.volume, vol, 1e-11, "torus vol");
        assert_rel_close(mp.surface_area, area, 1e-11, "torus area");
        assert_vec3_rel_close(mp.centroid, [0.0, 0.0, 0.0], 1e-12, "torus centroid");
        assert_mat3_rel_close(mp.inertia_centroid, ic, 1e-11, "torus ic");
        assert_vec3_rel_close(mp.principal_moments, [i_xx, i_xx, i_zz], 1e-11, "torus pm");
        check_eigendecomposition(&mp, 1e-11);
        assert_vec3_rel_close(
            mp.bounding_box.0,
            [-(r_maj + r_min), -(r_maj + r_min), -r_min],
            1e-12,
            "torus min",
        );
        assert_vec3_rel_close(
            mp.bounding_box.1,
            [r_maj + r_min, r_maj + r_min, r_min],
            1e-12,
            "torus max",
        );
        Ok(())
    }

    #[test]
    fn mass_props_hollow_box_off_center_inner_cavity() -> Result<(), BrepError> {
        let mut outer_m = BrepModel::new();
        let outer_s = outer_m.make_box([0.0, 0.0, 0.0], [10.0, 8.0, 6.0])?;
        let mut inner_m = BrepModel::new();
        let inner_s = inner_m.make_box([1.0, 2.0, 1.0], [3.0, 2.0, 2.0])?;

        let density = 2.0_f64;
        let mp_out = outer_m.mass_properties(outer_s, density)?;
        let mp_in = inner_m.mass_properties(inner_s, density)?;

        let (hollow_m, _) =
            boolean_solids(&outer_m, outer_s, &inner_m, inner_s, BooleanOp::Difference)?;
        assert_eq!(hollow_m.solids.len(), 1);
        let Some((hollow_id, hollow_sol)) = hollow_m.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing hollow solid".to_string()));
        };
        assert_eq!(hollow_sol.inner_shells.len(), 1);

        let mp = hollow_m.mass_properties(hollow_id, density)?;

        let expected_vol = mp_out.volume - mp_in.volume;
        let expected_area = mp_out.surface_area + mp_in.surface_area;
        let expected_mass = mp_out.mass - mp_in.mass;
        let expected_c = scale3(
            sub3(
                scale3(mp_out.centroid, mp_out.mass),
                scale3(mp_in.centroid, mp_in.mass),
            ),
            1.0 / expected_mass,
        );
        let mut expected_io = [[0.0_f64; 3]; 3];
        super::add_mat_scaled(&mut expected_io, &mp_out.inertia_origin, 1.0);
        super::add_mat_scaled(&mut expected_io, &mp_in.inertia_origin, -1.0);

        assert_rel_close(mp.volume, expected_vol, 1e-12, "hollow vol");
        assert_rel_close(mp.surface_area, expected_area, 1e-12, "hollow area");
        assert_rel_close(mp.mass, expected_mass, 1e-12, "hollow mass");
        assert_vec3_rel_close(mp.centroid, expected_c, 1e-12, "hollow centroid");
        assert_mat3_rel_close(mp.inertia_origin, expected_io, 1e-12, "hollow io");
        check_eigendecomposition(&mp, 1e-12);
        assert_vec3_rel_close(mp.bounding_box.0, [0.0, 0.0, 0.0], 1e-12, "hollow min");
        assert_vec3_rel_close(mp.bounding_box.1, [10.0, 8.0, 6.0], 1e-12, "hollow max");
        Ok(())
    }

    #[test]
    fn mass_props_genus_one_box_minus_cylinder() -> Result<(), BrepError> {
        let mut box_m = BrepModel::new();
        let box_s = box_m.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 2.0])?;
        let r = 1.0_f64;
        let h = 2.0_f64;
        let mut cyl_m = BrepModel::new();
        let cyl_s = cyl_m.make_cylinder([2.0, 2.0, -1.0], [0.0, 0.0, 1.0], r, 4.0)?;

        let (diff_m, _) = boolean_solids(&box_m, box_s, &cyl_m, cyl_s, BooleanOp::Difference)?;
        let Some((sid, _)) = diff_m.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing genus-1 solid".to_string()));
        };

        let density = 1.5_f64;
        let mp = diff_m.mass_properties(sid, density)?;

        let v_box = 4.0 * 4.0 * h;
        let v_cyl = PI * r * r * h;
        let expected_vol = v_box - v_cyl;
        let expected_area = 2.0 * (16.0 - PI * r * r) + 4.0 * 4.0 * h + 2.0 * PI * r * h;
        let m_box = density * v_box;
        let m_cyl = density * v_cyl;

        let ixx_box = m_box * (16.0 + h * h) / 12.0;
        let izz_box = m_box * (16.0 + 16.0) / 12.0;
        let ixx_cyl = m_cyl * (3.0 * r * r + h * h) / 12.0;
        let izz_cyl = 0.5 * m_cyl * r * r;
        let expected_ic = [
            [ixx_box - ixx_cyl, 0.0, 0.0],
            [0.0, ixx_box - ixx_cyl, 0.0],
            [0.0, 0.0, izz_box - izz_cyl],
        ];

        assert_rel_close(mp.volume, expected_vol, 1e-10, "genus1 vol");
        assert_rel_close(mp.surface_area, expected_area, 1e-10, "genus1 area");
        assert_vec3_rel_close(mp.centroid, [2.0, 2.0, 1.0], 1e-10, "genus1 centroid");
        assert_mat3_rel_close(mp.inertia_centroid, expected_ic, 1e-10, "genus1 ic");
        check_eigendecomposition(&mp, 1e-10);
        assert_vec3_rel_close(mp.bounding_box.0, [0.0, 0.0, 0.0], 1e-12, "genus1 min");
        assert_vec3_rel_close(mp.bounding_box.1, [4.0, 4.0, 2.0], 1e-12, "genus1 max");
        Ok(())
    }

    #[test]
    fn mass_props_trimmed_curved_box_sphere_conservation_law() -> Result<(), BrepError> {
        let mut box_m = BrepModel::new();
        let box_s = box_m.make_box([0.0, 0.0, 0.0], [3.0, 3.0, 3.0])?;
        let r = 1.8_f64;
        let mut sph_m = BrepModel::new();
        let sph_s = sph_m.make_sphere(r)?;

        let (u_m, _) = boolean_solids(&box_m, box_s, &sph_m, sph_s, BooleanOp::Union)?;
        let (i_m, _) = boolean_solids(&box_m, box_s, &sph_m, sph_s, BooleanOp::Intersection)?;
        let (d_m, _) = boolean_solids(&box_m, box_s, &sph_m, sph_s, BooleanOp::Difference)?;

        let Some((su, _)) = u_m.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing union solid".to_string()));
        };
        let Some((si, _)) = i_m.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing inter solid".to_string()));
        };
        let Some((sd, _)) = d_m.solids.iter().next() else {
            return Err(BrepError::BooleanError("missing diff solid".to_string()));
        };

        let density = 1.25_f64;
        let mp_a = box_m.mass_properties(box_s, density)?;
        let mp_b = sph_m.mass_properties(sph_s, density)?;
        let mp_u = u_m.mass_properties(su, density)?;
        let mp_i = i_m.mass_properties(si, density)?;
        let mp_d = d_m.mass_properties(sd, density)?;

        // Conservation laws: M_A + M_B == M_union + M_inter and M_diff == M_A - M_inter.
        assert_rel_close(
            mp_u.volume + mp_i.volume,
            mp_a.volume + mp_b.volume,
            1e-6,
            "vol conservation",
        );
        assert_rel_close(
            mp_d.volume,
            mp_a.volume - mp_i.volume,
            1e-6,
            "diff vol conservation",
        );
        assert_rel_close(
            mp_u.surface_area + mp_i.surface_area,
            mp_a.surface_area + mp_b.surface_area,
            1e-6,
            "area conservation",
        );
        assert_rel_close(
            mp_u.mass + mp_i.mass,
            mp_a.mass + mp_b.mass,
            1e-6,
            "mass conservation",
        );

        let mom1_ab = add3(
            scale3(mp_a.centroid, mp_a.mass),
            scale3(mp_b.centroid, mp_b.mass),
        );
        let mom1_ui = add3(
            scale3(mp_u.centroid, mp_u.mass),
            scale3(mp_i.centroid, mp_i.mass),
        );
        assert_vec3_rel_close(mom1_ui, mom1_ab, 1e-6, "first moment conservation");

        let mut io_ab = [[0.0_f64; 3]; 3];
        super::add_mat_scaled(&mut io_ab, &mp_a.inertia_origin, 1.0);
        super::add_mat_scaled(&mut io_ab, &mp_b.inertia_origin, 1.0);
        let mut io_ui = [[0.0_f64; 3]; 3];
        super::add_mat_scaled(&mut io_ui, &mp_u.inertia_origin, 1.0);
        super::add_mat_scaled(&mut io_ui, &mp_i.inertia_origin, 1.0);
        assert_mat3_rel_close(io_ui, io_ab, 1e-6, "inertia_origin conservation");

        // Analytical check on the first-octant sphere intersection.
        let m_oct = density * (PI / 6.0) * r.powi(3);
        let diag_io = 0.4 * m_oct * r * r;
        let off_io = -(2.0 / (5.0 * PI)) * m_oct * r * r;
        let oct_io = [
            [diag_io, off_io, off_io],
            [off_io, diag_io, off_io],
            [off_io, off_io, diag_io],
        ];
        assert_rel_close(mp_i.volume, (PI / 6.0) * r.powi(3), 1e-7, "octant vol");
        assert_rel_close(mp_i.surface_area, 1.25 * PI * r * r, 1e-7, "octant area");
        assert_vec3_rel_close(mp_i.centroid, [0.375 * r; 3], 1e-7, "octant centroid");
        assert_mat3_rel_close(mp_i.inertia_origin, oct_io, 1e-7, "octant inertia_origin");
        assert_vec3_rel_close(mp_i.bounding_box.0, [0.0, 0.0, 0.0], 1e-9, "inter min");
        assert_vec3_rel_close(mp_i.bounding_box.1, [r, r, r], 1e-9, "inter max");
        assert_vec3_rel_close(mp_u.bounding_box.0, [-r, -r, -r], 1e-9, "union min");
        assert_vec3_rel_close(mp_u.bounding_box.1, [3.0, 3.0, 3.0], 1e-9, "union max");

        check_eigendecomposition(&mp_u, 1e-10);
        check_eigendecomposition(&mp_i, 1e-10);
        check_eigendecomposition(&mp_d, 1e-10);
        Ok(())
    }

    #[test]
    fn mass_props_far_off_origin_steiner_combine_and_eigen() -> Result<(), BrepError> {
        let shift = [1.0e6, -2.0e6, 3.0e6];
        let size = [2.0, 3.0, 4.0];
        let density = 1.5_f64;

        let mut origin_m = BrepModel::new();
        let origin_box = origin_m.make_box([0.0, 0.0, 0.0], size)?;
        let mp_origin = origin_m.mass_properties(origin_box, density)?;

        let mut far_m = BrepModel::new();
        let far_box = far_m.make_box(shift, size)?;
        let mp_far_box = far_m.mass_properties(far_box, density)?;

        assert_rel_close(mp_far_box.volume, mp_origin.volume, 1e-12, "far vol");
        assert_mat3_rel_close(
            mp_far_box.inertia_centroid,
            mp_origin.inertia_centroid,
            1e-12,
            "far ic",
        );
        assert_vec3_rel_close(
            mp_far_box.principal_moments,
            mp_origin.principal_moments,
            1e-12,
            "far pm",
        );
        assert_vec3_rel_close(
            mp_far_box.centroid,
            [1.0e6 + 1.0, -2.0e6 + 1.5, 3.0e6 + 2.0],
            1e-12,
            "far centroid",
        );

        let mut cyl_m = BrepModel::new();
        let cyl_origin = [shift[0] + 5.0, shift[1] + 1.0, shift[2] - 2.0];
        let cyl = cyl_m.make_cylinder(cyl_origin, [1.0, 1.0, 0.0], 1.0, 3.0)?;
        let mp_far_cyl = cyl_m.mass_properties(cyl, 2.2_f64)?;

        let combined = combine_mass_properties(&[mp_far_box.clone(), mp_far_cyl.clone()])?;
        let expected_vol = mp_far_box.volume + mp_far_cyl.volume;
        let expected_mass = mp_far_box.mass + mp_far_cyl.mass;
        let expected_c = scale3(
            add3(
                scale3(mp_far_box.centroid, mp_far_box.mass),
                scale3(mp_far_cyl.centroid, mp_far_cyl.mass),
            ),
            1.0 / expected_mass,
        );

        let r1 = sub3(mp_far_box.centroid, expected_c);
        let r2 = sub3(mp_far_cyl.centroid, expected_c);
        let mut expected_ic = [[0.0_f64; 3]; 3];
        super::add_inertia_shifted(
            &mut expected_ic,
            &mp_far_box.inertia_centroid,
            mp_far_box.mass,
            r1,
        );
        super::add_inertia_shifted(
            &mut expected_ic,
            &mp_far_cyl.inertia_centroid,
            mp_far_cyl.mass,
            r2,
        );

        assert_rel_close(combined.volume, expected_vol, 1e-11, "combined vol");
        assert_rel_close(
            combined.surface_area,
            mp_far_box.surface_area + mp_far_cyl.surface_area,
            1e-11,
            "combined area",
        );
        assert_rel_close(combined.mass, expected_mass, 1e-11, "combined mass");
        assert_rel_close(
            combined.density,
            expected_mass / expected_vol,
            1e-11,
            "combined density",
        );
        assert_vec3_rel_close(combined.centroid, expected_c, 1e-11, "combined centroid");
        assert_mat3_rel_close(combined.inertia_centroid, expected_ic, 1e-11, "combined ic");
        check_eigendecomposition(&combined, 1e-11);
        Ok(())
    }

    #[test]
    fn mass_props_error_gates() -> Result<(), BrepError> {
        // 1. Invalid densities.
        let mut m = BrepModel::new();
        let s = m.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        for bad_d in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                m.mass_properties(s, bad_d),
                Err(BrepError::DegenerateTopology(_))
            ));
        }

        // 2. Stale SolidId.
        m.solids.remove(s);
        assert!(matches!(
            m.mass_properties(s, 1.0),
            Err(BrepError::InvalidEntityId(_))
        ));

        // 3. Open shell (unlinked boundary edges after removing one face from a box).
        let mut m_open = BrepModel::new();
        let s_open = m_open.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let sh_open = m_open
            .solids
            .get(s_open)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let popped_fid = m_open
            .shells
            .get_mut(sh_open)
            .and_then(|sh| sh.faces.pop())
            .ok_or_else(|| BrepError::DegenerateTopology("missing face".to_string()))?;
        let popped_loop = m_open
            .faces
            .get(popped_fid)
            .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?
            .outer_loop;
        for ce_id in m_open.loop_coedges(popped_loop)? {
            m_open.unlink_radial(ce_id)?;
        }
        assert!(matches!(
            m_open.mass_properties(s_open, 1.0),
            Err(BrepError::OpenShell(_))
        ));

        // 4. Non-manifold twin sense mismatch on a valid connected face loop.
        let mut m_nm = BrepModel::new();
        let s_nm = m_nm.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let sh_nm = m_nm
            .solids
            .get(s_nm)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let f0 = m_nm
            .shells
            .get(sh_nm)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces[0];
        let l0 = m_nm
            .faces
            .get(f0)
            .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?
            .outer_loop;
        for ce_id in m_nm.loop_coedges(l0)? {
            if let Some(ce) = m_nm.coedges.get_mut(ce_id) {
                std::mem::swap(&mut ce.next, &mut ce.prev);
                ce.sense = !ce.sense;
            }
        }
        assert!(matches!(
            m_nm.mass_properties(s_nm, 1.0),
            Err(BrepError::NonManifoldEdge(_))
        ));

        // 5. Disconnected shell (two disjoint boxes merged into one shell).
        let mut m_disc = BrepModel::new();
        let sa = m_disc.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let sb = m_disc.make_box([5.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let sha = m_disc
            .solids
            .get(sa)
            .ok_or_else(|| BrepError::InvalidEntityId("sa".to_string()))?
            .outer_shell;
        let shb = m_disc
            .solids
            .get(sb)
            .ok_or_else(|| BrepError::InvalidEntityId("sb".to_string()))?
            .outer_shell;
        let faces_b = m_disc
            .shells
            .get(shb)
            .ok_or_else(|| BrepError::InvalidEntityId("shb".to_string()))?
            .faces
            .clone();
        for &fid in &faces_b {
            if let Some(f) = m_disc.faces.get_mut(fid) {
                f.shell = sha;
            }
        }
        if let Some(sh) = m_disc.shells.get_mut(sha) {
            sh.faces.extend(faces_b);
        }
        assert!(matches!(
            m_disc.mass_properties(sa, 1.0),
            Err(BrepError::EulerMismatch(_))
        ));

        // 6. Inverted (negative-volume) sphere.
        let (mut m_inv, s_inv) = make_sphere(1.0)?;
        let sh_inv = m_inv
            .solids
            .get(s_inv)
            .ok_or_else(|| BrepError::InvalidEntityId("s_inv".to_string()))?
            .outer_shell;
        let f_inv = m_inv
            .shells
            .get(sh_inv)
            .ok_or_else(|| BrepError::InvalidEntityId("sh_inv".to_string()))?
            .faces[0];
        if let Some(f) = m_inv.faces.get_mut(f_inv) {
            f.sense = !f.sense;
        }
        assert!(matches!(
            m_inv.mass_properties(s_inv, 1.0),
            Err(BrepError::DegenerateTopology(_))
        ));

        // 7. Empty or invalid combine_mass_properties.
        assert!(matches!(
            combine_mass_properties(&[]),
            Err(BrepError::DegenerateTopology(_))
        ));
        let (valid_m, valid_s) = make_sphere(1.0)?;
        let mut bad_mp = valid_m.mass_properties(valid_s, 1.0)?;
        bad_mp.volume = 0.0;
        assert!(matches!(
            combine_mass_properties(&[bad_mp]),
            Err(BrepError::DegenerateTopology(_))
        ));
        Ok(())
    }
}
