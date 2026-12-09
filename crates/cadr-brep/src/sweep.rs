//! Swept and lofted closed manifold B-Rep solid builders.
//!
//! Sweeps transport a 2D cross-section along a 3D spine using Rotation-Minimizing Frames
//! (double-reflection method, Wang et al. 2008) so frames stay twist-free across inflection
//! points. Lofts connect ordered 3D cross-section polygons with triangulated ruled faces and
//! planar end caps.

use std::collections::{BTreeMap, BTreeSet};

use cadr_nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr_predicates::{ExactPlane, Orientation, orient2d};

use crate::arena::{EdgeId, ShellId, SolidId};
use crate::error::BrepError;
use crate::generators::profile::Profile2d;
use crate::history::{
    EdgeEvolution, EdgeSignature, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature,
    TopoTag, VertexEvolution, VertexSignature,
};
use crate::path::{PathChain, angle_between_units, profile_loop_to_local_nurbs};
use crate::surface::{
    Curve, Curve2d, Surface, add3, check_finite2, check_finite3, cross3, dot3, neg3, norm_sq3,
    norm3, scale3, sub3,
};
use crate::topology::{BrepModel, Edge, Shell, Solid};

const LEN_TOL: f64 = 1e-12;
const AREA_TOL: f64 = 1e-14;
const CLOSED_CURVE_TOL: f64 = 1e-7;

/// Specification for sweeping a 2D polygon along a 3D polyline spine.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepSpec {
    /// Counter-clockwise 2D cross-section vertices (`>= 3`, positive signed area).
    pub profile_2d: Vec<[f64; 2]>,
    /// Ordered 3D spine sample points (`>= 2`, or `>= 3` when `closed_spine` is `true`).
    pub spine_3d: Vec<[f64; 3]>,
    /// Connects the last spine ring back to the first when `true`, forming a closed torus/ring.
    pub closed_spine: bool,
}

/// Specification for lofting a closed solid through ordered 3D cross-section rings.
#[derive(Debug, Clone, PartialEq)]
pub struct LoftSpec {
    /// Ordered 3D cross-section polygons (`>= 2` sections, matching vertex count `>= 3`).
    pub sections: Vec<Vec<[f64; 3]>>,
}

/// Derivative continuity condition at a NURBS loft boundary section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EndCondition {
    /// Natural unconstrained boundary.
    Free,
    /// Prescribed first derivative `dS/dv` (G1 tangent continuity).
    Tangent([f64; 3]),
    /// Prescribed first and second derivatives `dS/dv` and `d^2S/dv^2` (G2 curvature continuity).
    Curvature {
        /// First cross-section derivative `dS/dv`.
        d1: [f64; 3],
        /// Second cross-section derivative `d^2S/dv^2`.
        d2: [f64; 3],
    },
}

/// Specification for sweeping a closed NURBS profile along a 3D NURBS spine.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsSweepSpec {
    /// Closed profile NURBS curve in local `(r, s, t)` frame coordinates (typically in `z = 0`).
    pub profile: NurbsCurve,
    /// Spine NURBS curve along which the profile is swept using double-reflection RMF frames.
    pub spine: NurbsCurve,
    /// Number of RMF frame samples along the spine (`0` selects an automatic default).
    pub spine_samples: usize,
}

/// Specification for lofting a closed NURBS solid through ordered closed 3D NURBS sections.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsLoftSpec {
    /// Ordered closed 3D NURBS cross-section curves (`>= 2`).
    pub sections: Vec<NurbsCurve>,
    /// Continuity condition at the start section (`v = 0`).
    pub start_condition: EndCondition,
    /// Continuity condition at the end section (`v = 1`).
    pub end_condition: EndCondition,
    /// Optional guide rail NURBS curves intersecting all sections (blended via Gordon skinning).
    pub guides: Vec<NurbsCurve>,
}

/// Right-handed orthonormal Rotation-Minimizing Frame `(r, s, t)` at a spine point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepFrame {
    /// Spine sample position.
    pub origin: [f64; 3],
    /// Unit reference normal axis (`x` in profile 2D coordinates).
    pub r: [f64; 3],
    /// Unit binormal axis (`y` in profile 2D coordinates, `s = t × r`).
    pub s: [f64; 3],
    /// Unit spine tangent (`r × s = t`).
    pub t: [f64; 3],
}

/// Computes Rotation-Minimizing Frames along `spine_3d` via the double-reflection method.
///
/// When `closed_spine` is `true`, distributes any global 3D holonomy angle smoothly by arc
/// length so the closing seam connects without a twist jump.
pub fn compute_rmf_frames(
    spine_3d: &[[f64; 3]],
    closed_spine: bool,
) -> Result<Vec<SweepFrame>, BrepError> {
    let m = spine_3d.len();
    let min_pts = if closed_spine { 3 } else { 2 };
    if m < min_pts {
        return Err(BrepError::DegenerateTopology(format!(
            "sweep spine requires at least {min_pts} points, got {m}"
        )));
    }
    for (idx, &p) in spine_3d.iter().enumerate() {
        check_finite3(p, &format!("spine point {idx}"))?;
    }

    let seg_count = if closed_spine { m } else { m - 1 };
    let mut seg_dirs = Vec::with_capacity(seg_count);
    let mut seg_lens = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let next = (i + 1) % m;
        let d = sub3(spine_3d[next], spine_3d[i]);
        let len = norm3(d);
        if !len.is_finite() || len <= LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "spine segment {i}->{next} has degenerate length {len}"
            )));
        }
        seg_dirs.push(scale3(d, 1.0 / len));
        seg_lens.push(len);
    }

    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let raw = if closed_spine {
            let prev_seg = (i + m - 1) % m;
            add3(seg_dirs[prev_seg], seg_dirs[i])
        } else if i == 0 {
            seg_dirs[0]
        } else if i == m - 1 {
            seg_dirs[m - 2]
        } else {
            add3(seg_dirs[i - 1], seg_dirs[i])
        };
        let t_len = norm3(raw);
        if !t_len.is_finite() || t_len <= LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "spine vertex {i} has a 180-degree reversal cusp"
            )));
        }
        tangents.push(scale3(raw, 1.0 / t_len));
    }

    let r0 = initial_normal(tangents[0])?;
    let s0 = cross3(tangents[0], r0);

    let mut frames = Vec::with_capacity(m);
    frames.push(SweepFrame {
        origin: spine_3d[0],
        r: r0,
        s: s0,
        t: tangents[0],
    });

    for i in 0..(m - 1) {
        let r_next = double_reflection_step(
            spine_3d[i],
            tangents[i],
            frames[i].r,
            spine_3d[i + 1],
            tangents[i + 1],
        )?;
        let s_next = cross3(tangents[i + 1], r_next);
        frames.push(SweepFrame {
            origin: spine_3d[i + 1],
            r: r_next,
            s: s_next,
            t: tangents[i + 1],
        });
    }

    if closed_spine {
        let r_return = double_reflection_step(
            spine_3d[m - 1],
            tangents[m - 1],
            frames[m - 1].r,
            spine_3d[0],
            tangents[0],
        )?;
        let holonomy = dot3(r_return, frames[0].s).atan2(dot3(r_return, frames[0].r));
        if holonomy.abs() > 1e-12 {
            let total_len: f64 = seg_lens.iter().sum();
            let mut accum = 0.0_f64;
            for i in 1..m {
                accum += seg_lens[i - 1];
                let angle = -holonomy * (accum / total_len);
                let (sin_a, cos_a) = angle.sin_cos();
                let r_old = frames[i].r;
                let s_old = frames[i].s;
                let r_new = add3(scale3(r_old, cos_a), scale3(s_old, sin_a));
                let r_unit = normalize3(sub3(r_new, scale3(frames[i].t, dot3(r_new, frames[i].t))))
                    .ok_or_else(|| {
                        BrepError::DegenerateTopology(
                            "closed spine holonomy correction collapsed frame".to_string(),
                        )
                    })?;
                frames[i].r = r_unit;
                frames[i].s = cross3(frames[i].t, r_unit);
            }
        }
    }

    Ok(frames)
}

/// Sweeps `spec` into a new closed, manifold, outward-oriented [`BrepModel`].
pub fn sweep_solid(spec: &SweepSpec) -> Result<(BrepModel, SolidId), BrepError> {
    let mut model = BrepModel::new();
    let solid_id = sweep_solid_into(&mut model, spec)?;
    Ok((model, solid_id))
}

/// Sweeps `spec` into an existing [`BrepModel`], returning the created [`SolidId`].
pub fn sweep_solid_into(model: &mut BrepModel, spec: &SweepSpec) -> Result<SolidId, BrepError> {
    validate_profile_2d(&spec.profile_2d)?;
    let frames = compute_rmf_frames(&spec.spine_3d, spec.closed_spine)?;

    let m = frames.len();
    let n = spec.profile_2d.len();
    let mut points = Vec::with_capacity(m * n);
    for frame in &frames {
        for &[px, py] in &spec.profile_2d {
            let world = add3(frame.origin, add3(scale3(frame.r, px), scale3(frame.s, py)));
            points.push(world);
        }
    }

    let strip_count = if spec.closed_spine { m } else { m - 1 };
    let cap_tris = if spec.closed_spine {
        Vec::new()
    } else {
        ear_clip_2d(&spec.profile_2d)?
    };

    let mut tris = Vec::with_capacity(strip_count * n * 2 + cap_tris.len() * 2);

    for ring in 0..strip_count {
        let next_ring = (ring + 1) % m;
        let base_a = ring * n;
        let base_b = next_ring * n;
        for j in 0..n {
            let j_next = (j + 1) % n;
            let a0 = base_a + j;
            let a1 = base_a + j_next;
            let b0 = base_b + j;
            let b1 = base_b + j_next;
            tris.push([a0, a1, b1]);
            tris.push([a0, b1, b0]);
        }
    }

    if !spec.closed_spine {
        // Start cap (outward normal -T_0, reversed winding).
        for &[a, b, c] in &cap_tris {
            tris.push([a, c, b]);
        }
        // End cap (outward normal +T_{m-1}, forward winding).
        let end_base = (m - 1) * n;
        for &[a, b, c] in &cap_tris {
            tris.push([end_base + a, end_base + b, end_base + c]);
        }
    }

    build_closed_triangulated_solid(model, &points, &tris)
}

/// Lofts `spec` into a new closed, manifold, outward-oriented [`BrepModel`].
pub fn loft_solid(spec: &LoftSpec) -> Result<(BrepModel, SolidId), BrepError> {
    let mut model = BrepModel::new();
    let solid_id = loft_solid_into(&mut model, spec)?;
    Ok((model, solid_id))
}

/// Lofts `spec` into an existing [`BrepModel`], returning the created [`SolidId`].
pub fn loft_solid_into(model: &mut BrepModel, spec: &LoftSpec) -> Result<SolidId, BrepError> {
    let m = spec.sections.len();
    if m < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "loft requires at least 2 sections, got {m}"
        )));
    }
    let n = spec.sections[0].len();
    if n < 3 {
        return Err(BrepError::DegenerateTopology(format!(
            "loft section requires at least 3 vertices, got {n}"
        )));
    }

    for (sec_idx, section) in spec.sections.iter().enumerate() {
        if section.len() != n {
            return Err(BrepError::DegenerateTopology(format!(
                "loft section {sec_idx} has {} vertices, expected {n}",
                section.len()
            )));
        }
        for (v_idx, &p) in section.iter().enumerate() {
            check_finite3(p, &format!("loft section {sec_idx} vertex {v_idx}"))?;
        }
        for j in 0..n {
            let j_next = (j + 1) % n;
            let len = norm3(sub3(section[j_next], section[j]));
            if !len.is_finite() || len <= LEN_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "loft section {sec_idx} edge {j}->{j_next} has degenerate length {len}"
                )));
            }
        }
    }

    for k in 0..(m - 1) {
        let mut max_sep = 0.0_f64;
        for j in 0..n {
            let sep = norm3(sub3(spec.sections[k + 1][j], spec.sections[k][j]));
            if !sep.is_finite() || sep <= LEN_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "loft sections {k} and {} coincide at vertex {j} (separation {sep})",
                    k + 1
                )));
            }
            max_sep = max_sep.max(sep);
        }
        if max_sep <= LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "loft sections {k} and {} have zero separation",
                k + 1
            )));
        }
    }

    // Orient sections so Newell normal aligns with the first loft step (CCW looking along loft).
    let n_start = newell_normal(&spec.sections[0])?;
    let c0 = centroid(&spec.sections[0]);
    let c1 = centroid(&spec.sections[1]);
    let step_dir = sub3(c1, c0);
    let reverse_winding = dot3(n_start, step_dir) < 0.0;

    let mut oriented: Vec<Vec<[f64; 3]>> = Vec::with_capacity(m);
    for section in &spec.sections {
        if reverse_winding {
            let mut rev = section.clone();
            rev.reverse();
            oriented.push(rev);
        } else {
            oriented.push(section.clone());
        }
    }

    let start_cap_tris = triangulate_section_3d(&oriented[0])?;
    let end_cap_tris = triangulate_section_3d(&oriented[m - 1])?;

    let mut points = Vec::with_capacity(m * n);
    for section in &oriented {
        points.extend_from_slice(section);
    }

    let mut tris = Vec::with_capacity((m - 1) * n * 2 + start_cap_tris.len() + end_cap_tris.len());
    for ring in 0..(m - 1) {
        let base_a = ring * n;
        let base_b = (ring + 1) * n;
        for j in 0..n {
            let j_next = (j + 1) % n;
            let a0 = base_a + j;
            let a1 = base_a + j_next;
            let b0 = base_b + j;
            let b1 = base_b + j_next;
            tris.push([a0, a1, b1]);
            tris.push([a0, b1, b0]);
        }
    }

    // Start cap (outward normal opposes section Newell normal).
    for &[a, b, c] in &start_cap_tris {
        tris.push([a, c, b]);
    }
    // End cap (outward normal agrees with section Newell normal).
    let end_base = (m - 1) * n;
    for &[a, b, c] in &end_cap_tris {
        tris.push([end_base + a, end_base + b, end_base + c]);
    }

    // Verify net signed volume is positive; if a non-convex loft direction flipped the global
    // orientation, reverse all triangles.
    let signed_vol = mesh_signed_volume(&points, &tris);
    if signed_vol < -AREA_TOL {
        for tri in &mut tris {
            tri.swap(1, 2);
        }
    }

    build_closed_triangulated_solid(model, &points, &tris)
}

/// Sweeps a closed NURBS profile along a 3D NURBS spine using double-reflection RMF frames.
///
/// Emits exact `Surface::Nurbs` side face(s) plus planar end caps for open spines, or a closed
/// periodic torus-like shell when the spine start and end coincide, together with
/// [`EvolutionHistory`].
pub fn sweep_nurbs_solid(
    model: &mut BrepModel,
    spec: &NurbsSweepSpec,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    validate_closed_nurbs_curve(&spec.profile, "sweep profile")?;

    let (t0, t1) = spec.spine.domain();
    let p_start = spec.spine.eval(t0)?;
    let p_end = spec.spine.eval(t1)?;
    let closed_spine = norm3(sub3(p_end, p_start)) <= CLOSED_CURVE_TOL;

    let sample_count = if spec.spine_samples == 0 {
        if closed_spine { 48 } else { 32 }
    } else {
        spec.spine_samples.max(if closed_spine { 8 } else { 2 })
    };

    let frames = compute_nurbs_spine_rmf(&spec.spine, sample_count, closed_spine)?;

    // Transform profile into each RMF frame.
    let mut sections: Vec<NurbsCurve> = Vec::with_capacity(frames.len());
    for frame in &frames {
        sections.push(transform_curve_to_frame(&spec.profile, frame)?);
    }

    let surf = if closed_spine {
        interpolate_periodic_nurbs_surface(&sections)?
    } else {
        NurbsSurface::interpolate_g2(&sections, None, None, None, None)?
    };

    let oriented_surf = orient_nurbs_tube_outward(&surf, &frames)?;
    let solid_id = if closed_spine {
        build_closed_periodic_nurbs_solid(model, oriented_surf)?
    } else {
        build_capped_nurbs_solid(model, oriented_surf)?
    };
    let history = build_generated_solid_history(model, solid_id)?;
    Ok((solid_id, history))
}

/// Lofts a closed manifold solid through `>= 2` closed 3D NURBS cross-sections with optional
/// G1/G2 end conditions and optional guide rail curves.
///
/// Emits an exact `Surface::Nurbs` lateral face and planar end caps, together with
/// [`EvolutionHistory`].
pub fn loft_nurbs_solid(
    model: &mut BrepModel,
    spec: &NurbsLoftSpec,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if spec.sections.len() < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "NURBS loft requires at least 2 sections, got {}",
            spec.sections.len()
        )));
    }
    for (idx, sec) in spec.sections.iter().enumerate() {
        validate_closed_nurbs_curve(sec, &format!("loft section {idx}"))?;
    }

    let (start_d1, start_d2) = end_condition_vectors(spec.start_condition)?;
    let (end_d1, end_d2) = end_condition_vectors(spec.end_condition)?;

    let surf = if spec.guides.is_empty() {
        let s1 = start_d1.map(|v| [v]);
        let e1 = end_d1.map(|v| [v]);
        let s2 = start_d2.map(|v| [v]);
        let e2 = end_d2.map(|v| [v]);
        NurbsSurface::interpolate_g2(
            &spec.sections,
            s1.as_ref().map(|a| a.as_slice()),
            e1.as_ref().map(|a| a.as_slice()),
            s2.as_ref().map(|a| a.as_slice()),
            e2.as_ref().map(|a| a.as_slice()),
        )?
    } else {
        // Order guides along section 0 and close the rail ring back to u = 1.
        let mut keyed: Vec<(f64, NurbsCurve)> = Vec::with_capacity(spec.guides.len());
        let first_sec = &spec.sections[0];
        let (u0, u1) = first_sec.domain();
        let u_span = u1 - u0;
        for guide in &spec.guides {
            let (g0, _) = guide.domain();
            let g_start = guide.eval(g0)?;
            let (u_proj, _, dist) = first_sec.project_point(g_start, 1e-12)?;
            if dist > 1e-5 {
                return Err(BrepError::DegenerateTopology(format!(
                    "loft guide start does not lie on section 0 (distance {dist})"
                )));
            }
            let u_norm = ((u_proj - u0) / u_span).clamp(0.0, 1.0);
            keyed.push((u_norm, guide.clone()));
        }
        keyed.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut rails: Vec<NurbsCurve> = keyed.into_iter().map(|(_, c)| c).collect();
        let last_start = rails[rails.len() - 1].eval(rails[rails.len() - 1].domain().0)?;
        let first_start = rails[0].eval(rails[0].domain().0)?;
        if rails.len() == 1 || norm3(sub3(last_start, first_start)) > 1e-6 {
            rails.push(rails[0].clone());
        }
        NurbsSurface::gordon_surface(&spec.sections, &rails)?
    };

    // Estimate section centers along v to verify outward normal orientation.
    let mut ref_frames = Vec::with_capacity(3);
    for &v in &[0.0, 0.5, 1.0] {
        let iso = surf.isocurve_v(v)?;
        let center = sample_curve_centroid(&iso, 16)?;
        ref_frames.push(SweepFrame {
            origin: center,
            r: [1.0, 0.0, 0.0],
            s: [0.0, 1.0, 0.0],
            t: [0.0, 0.0, 1.0],
        });
    }
    let oriented_surf = orient_nurbs_tube_outward(&surf, &ref_frames)?;
    let solid_id = build_capped_nurbs_solid(model, oriented_surf)?;
    let history = build_generated_solid_history(model, solid_id)?;
    Ok((solid_id, history))
}

/// Sweeps one or more cross-section NURBS profiles along a 3D NURBS spine into an open
/// [`NurbsSurface`], using cusp-safe double-reflection RMF frames.
///
/// Each entry in `profiles` is `(v_param, profile)` in local `(r, s, t)` frame coordinates with
/// `v_param` in `[0, 1]`. A single profile is held constant along the spine; multiple profiles
/// are smoothly blended across `v_param` via compatible control-point interpolation.
pub fn sweep_nurbs_surface(
    profiles: &[(f64, NurbsCurve)],
    spine: &NurbsCurve,
    spine_samples: usize,
) -> Result<NurbsSurface, BrepError> {
    if profiles.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "sweep_nurbs_surface requires at least one profile".to_string(),
        ));
    }
    let mut keyed: Vec<(f64, NurbsCurve)> = Vec::with_capacity(profiles.len());
    for &(v_param, ref curve) in profiles {
        if !v_param.is_finite() || !(0.0..=1.0).contains(&v_param) {
            return Err(BrepError::DegenerateTopology(format!(
                "sweep profile v_param must lie in [0, 1], got {v_param}"
            )));
        }
        keyed.push((v_param, curve.clone()));
    }
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let raw_curves: Vec<NurbsCurve> = keyed.iter().map(|(_, c)| c.clone()).collect();
    let compat = NurbsCurve::make_compatible(&raw_curves)?;
    let v_keys: Vec<f64> = keyed.iter().map(|(v, _)| *v).collect();
    for pair in v_keys.windows(2) {
        if pair[1] <= pair[0] + 1e-12 {
            return Err(BrepError::DegenerateTopology(
                "sweep_nurbs_surface profile v_params must be strictly increasing".to_string(),
            ));
        }
    }

    let (t0, t1) = spine.domain();
    let closed_spine = norm3(sub3(spine.eval(t1)?, spine.eval(t0)?)) <= CLOSED_CURVE_TOL;
    let sample_count = if spine_samples == 0 {
        if closed_spine { 48 } else { 32 }
    } else {
        spine_samples.max(if closed_spine { 8 } else { 2 })
    };
    let frames = compute_nurbs_spine_rmf(spine, sample_count, closed_spine)?;

    let m = frames.len();
    let denom = (m - 1) as f64;
    let mut sections = Vec::with_capacity(m);
    for (k, frame) in frames.iter().enumerate() {
        let frac = if k == m - 1 { 1.0 } else { (k as f64) / denom };
        let local_profile = interpolate_profile_at(&compat, &v_keys, frac)?;
        sections.push(transform_curve_to_frame(&local_profile, frame)?);
    }

    Ok(NurbsSurface::interpolate_g2(
        &sections, None, None, None, None,
    )?)
}

/// Sweeps an open or closed 3D NURBS `profile` along two guide rails (`rail1`, `rail2`) within
/// endpoint tolerance `tol`, producing an open [`NurbsSurface`] that interpolates both rails.
pub fn sweep_nurbs_two_rail_surface(
    profile: &NurbsCurve,
    rail1: &NurbsCurve,
    rail2: &NurbsCurve,
    tol: f64,
) -> Result<NurbsSurface, BrepError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BrepError::DegenerateTopology(format!(
            "two-rail sweep tolerance must be positive and finite, got {tol}"
        )));
    }

    let (pu0, pu1) = profile.domain();
    let p_start = profile.eval(pu0)?;
    let p_end = profile.eval(pu1)?;
    let r1_start = rail1.eval(rail1.domain().0)?;
    let r2_start = rail2.eval(rail2.domain().0)?;

    let d_fwd = norm3(sub3(p_start, r1_start)).max(norm3(sub3(p_end, r2_start)));
    let d_rev = norm3(sub3(p_start, r2_start)).max(norm3(sub3(p_end, r1_start)));
    let aligned_profile = if d_fwd <= tol {
        profile.clone()
    } else if d_rev <= tol {
        profile.reverse()
    } else {
        return Err(BrepError::DegenerateTopology(format!(
            "two-rail sweep profile endpoints do not meet rail starts within tol={tol} \
             (forward gap {d_fwd}, reversed gap {d_rev})"
        )));
    };

    const RAIL_ARC_SAMPLES: usize = 33;
    const SWEEP_STATIONS: usize = 25;
    let r1_arc = rail1.reparameterize_arc_length(RAIL_ARC_SAMPLES)?;
    let r2_arc = rail2.reparameterize_arc_length(RAIL_ARC_SAMPLES)?;

    struct TwoRailStation {
        a: [f64; 3],
        b: [f64; 3],
        ex: [f64; 3],
        ey: [f64; 3],
        ez: [f64; 3],
        len: f64,
    }
    let mut stations: Vec<TwoRailStation> = Vec::with_capacity(SWEEP_STATIONS);
    let mut prev_ez: Option<[f64; 3]> = None;
    let mut prev_tan: Option<[f64; 3]> = None;

    for k in 0..SWEEP_STATIONS {
        let v = (k as f64) / ((SWEEP_STATIONS - 1) as f64);
        let d1 = r1_arc.eval_derivatives(v, 1)?;
        let d2 = r2_arc.eval_derivatives(v, 1)?;
        let a_k = d1[0];
        let b_k = d2[0];
        let chord = sub3(b_k, a_k);
        let len_k = norm3(chord);
        if !len_k.is_finite() || len_k <= LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "two-rail sweep rails coincide at station v={v}"
            )));
        }
        let ex = scale3(chord, 1.0 / len_k);

        let raw_tan = add3(d1[1], d2[1]);
        let t_avg = normalize3_cusp(raw_tan)
            .or_else(|| normalize3_cusp(d1[1]))
            .or_else(|| normalize3_cusp(d2[1]))
            .or(prev_tan)
            .ok_or_else(|| {
                BrepError::DegenerateTopology(format!(
                    "two-rail sweep rails have degenerate tangent at v={v}"
                ))
            })?;
        prev_tan = Some(t_avg);

        let ez_raw = cross3(ex, t_avg);
        let mut ez = match normalize3_cusp(ez_raw) {
            Some(z) => z,
            None => match prev_ez {
                Some(pz) => {
                    let orth = sub3(pz, scale3(ex, dot3(pz, ex)));
                    match normalize3_cusp(orth) {
                        Some(z) => z,
                        None => initial_normal(ex)?,
                    }
                }
                None => initial_normal(ex)?,
            },
        };
        if let Some(pz) = prev_ez
            && dot3(ez, pz) < 0.0
        {
            ez = scale3(ez, -1.0);
        }
        let ey = cross3(ez, ex);
        prev_ez = Some(ez);
        stations.push(TwoRailStation {
            a: a_k,
            b: b_k,
            ex,
            ey,
            ez,
            len: len_k,
        });
    }

    let s0 = &stations[0];
    let n_ctrl = aligned_profile.num_control_points();
    let mut local_coords = Vec::with_capacity(n_ctrl);
    for &[wx, wy, wz, w] in aligned_profile.control_points() {
        let p = [wx / w, wy / w, wz / w];
        let rel = sub3(p, s0.a);
        local_coords.push((
            dot3(rel, s0.ex) / s0.len,
            dot3(rel, s0.ey) / s0.len,
            dot3(rel, s0.ez) / s0.len,
            w,
        ));
    }

    let mut sections = Vec::with_capacity(SWEEP_STATIONS);
    for st in &stations {
        let mut ctrl = Vec::with_capacity(n_ctrl);
        for (idx, &(alpha, beta, gamma, w)) in local_coords.iter().enumerate() {
            let world = if idx == 0 {
                st.a
            } else if idx + 1 == n_ctrl {
                st.b
            } else {
                add3(
                    st.a,
                    add3(
                        scale3(st.ex, alpha * st.len),
                        add3(scale3(st.ey, beta * st.len), scale3(st.ez, gamma * st.len)),
                    ),
                )
            };
            ctrl.push([world[0] * w, world[1] * w, world[2] * w, w]);
        }
        sections.push(NurbsCurve::new(
            aligned_profile.degree(),
            aligned_profile.knots().to_vec(),
            ctrl,
        )?);
    }

    Ok(NurbsSurface::interpolate_g2(
        &sections, None, None, None, None,
    )?)
}

/// Sweeps a validated [`Profile2d`] (outer loop and optional holes) along a composite
/// [`PathChain`] spine into a closed watertight manifold solid with [`EvolutionHistory`].
///
/// Uses Rotation-Minimizing Frames along smooth segments and mitered corner rings across
/// C0 tangent jumps. Open spines emit planar end caps; closed spines join seamlessly with
/// holonomy correction.
pub fn sweep_profile_along_chain(
    model: &mut BrepModel,
    profile: &Profile2d,
    spine: &PathChain,
    samples_per_segment: usize,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    let prof = profile.validate_and_normalize()?;
    let k = spine.segments().len();
    let mut seg_samples = Vec::with_capacity(k);
    for i in 0..k {
        let count = if spine.segment_is_line(i) {
            1
        } else if samples_per_segment == 0 {
            16
        } else {
            samples_per_segment.max(8)
        };
        seg_samples.push(count);
    }

    let p_norm = prof.plane_normal()?;
    let t0 = spine.try_tangent(0.0)?;
    let r_hint = if dot3(p_norm, t0) > 1.0 - 1e-6 {
        Some(prof.u_axis)
    } else {
        None
    };
    let seg_frames = spine.propagate_segment_frames(&seg_samples, r_hint)?;

    let closed = spine.is_closed();
    let num_junctions = if closed { k } else { k + 1 };
    let mut junction_normals: Vec<Option<[f64; 3]>> = Vec::with_capacity(num_junctions);
    for j in 0..num_junctions {
        if !closed && (j == 0 || j == k) {
            junction_normals.push(None);
            continue;
        }
        let prev_idx = (j + k - 1) % k;
        let next_idx = j % k;
        let t_in = seg_frames[prev_idx][seg_frames[prev_idx].len() - 1].t;
        let t_out = seg_frames[next_idx][0].t;
        let cos_dot = dot3(t_in, t_out);
        if cos_dot <= -1.0 + 1e-8 {
            return Err(BrepError::DegenerateTopology(format!(
                "PathChain spine has a 180-degree reversal cusp at junction {j}"
            )));
        }
        if angle_between_units(t_in, t_out) <= 1e-7 {
            junction_normals.push(None);
        } else {
            let n_m = normalize3(add3(t_in, t_out)).ok_or_else(|| {
                BrepError::DegenerateTopology(format!(
                    "failed to construct miter normal at junction {j}"
                ))
            })?;
            junction_normals.push(Some(n_m));
        }
    }

    let outer_local = profile_loop_to_local_nurbs(&prof.outer)?;
    let (outer_rings, outer_surfs) =
        build_chain_loop_surfaces(&outer_local, &seg_frames, &junction_normals, closed)?;

    let mut hole_rings = Vec::with_capacity(prof.holes.len());
    let mut hole_surfs = Vec::with_capacity(prof.holes.len());
    for hole in &prof.holes {
        let hole_local = profile_loop_to_local_nurbs(hole)?;
        let (h_rings, h_surfs) =
            build_chain_loop_surfaces(&hole_local, &seg_frames, &junction_normals, closed)?;
        hole_rings.push(h_rings);
        hole_surfs.push(h_surfs);
    }

    let (solid_id, outer_shell_id) = model.create_solid_shell();
    let outer_e_rings =
        insert_chain_tube_faces(model, outer_shell_id, &outer_rings, outer_surfs, closed)?;

    let mut hole_e_rings = Vec::with_capacity(hole_rings.len());
    for (h_rings, h_surfs) in hole_rings.iter().zip(hole_surfs) {
        let target_shell = if closed {
            model.add_void_shell(solid_id)?
        } else {
            outer_shell_id
        };
        let e_rings = insert_chain_tube_faces(model, target_shell, h_rings, h_surfs, closed)?;
        hole_e_rings.push(e_rings);
    }

    if !closed {
        let f_start = seg_frames[0][0];
        let last_seg = &seg_frames[k - 1];
        let f_end = last_seg[last_seg.len() - 1];

        let plane_bot = Surface::plane_with_u(f_start.origin, neg3(f_start.t), f_start.r)?;
        let pc_outer_bot = project_nurbs_to_plane_pcurve(&outer_rings[0], &plane_bot)?;
        let mut inner_bot = Vec::with_capacity(hole_rings.len());
        for (idx, h_rings) in hole_rings.iter().enumerate() {
            let pc_h = project_nurbs_to_plane_pcurve(&h_rings[0], &plane_bot)?;
            inner_bot.push(vec![(hole_e_rings[idx][0], false, Some(pc_h))]);
        }
        let _ = model.add_face_with_loops(
            outer_shell_id,
            plane_bot,
            true,
            &[(outer_e_rings[0], false, Some(pc_outer_bot))],
            &inner_bot,
        )?;

        let plane_top = Surface::plane_with_u(f_end.origin, f_end.t, f_end.r)?;
        let pc_outer_top = project_nurbs_to_plane_pcurve(&outer_rings[k], &plane_top)?;
        let mut inner_top = Vec::with_capacity(hole_rings.len());
        for (idx, h_rings) in hole_rings.iter().enumerate() {
            let pc_h = project_nurbs_to_plane_pcurve(&h_rings[k], &plane_top)?;
            inner_top.push(vec![(hole_e_rings[idx][k], true, Some(pc_h))]);
        }
        let _ = model.add_face_with_loops(
            outer_shell_id,
            plane_top,
            true,
            &[(outer_e_rings[k], true, Some(pc_outer_top))],
            &inner_top,
        )?;
    }

    let _ = model.check_manifold_and_euler(solid_id)?;
    let history = build_generated_solid_history(model, solid_id)?;
    Ok((solid_id, history))
}

/// Lofts a closed manifold solid through ordered closed [`PathChain`] sections with optional
/// guide [`PathChain`] rails and boundary continuity conditions.
///
/// Converts each section and guide via [`PathChain::to_nurbs_curve`] and delegates to
/// [`loft_nurbs_solid`].
pub fn loft_chains_solid(
    model: &mut BrepModel,
    sections: &[PathChain],
    guides: &[PathChain],
    start_condition: EndCondition,
    end_condition: EndCondition,
) -> Result<(SolidId, EvolutionHistory), BrepError> {
    if sections.len() < 2 {
        return Err(BrepError::DegenerateTopology(format!(
            "loft_chains_solid requires at least 2 sections, got {}",
            sections.len()
        )));
    }
    let mut section_curves = Vec::with_capacity(sections.len());
    for (idx, sec) in sections.iter().enumerate() {
        if !sec.is_closed() {
            return Err(BrepError::DegenerateTopology(format!(
                "loft section {idx} PathChain must be closed"
            )));
        }
        section_curves.push(sec.to_nurbs_curve()?);
    }

    let mut guide_curves = Vec::with_capacity(guides.len());
    for guide in guides {
        guide_curves.push(guide.to_nurbs_curve()?);
    }

    if guide_curves.is_empty() {
        let mut n_prev = estimate_closed_curve_normal(&section_curves[0])?;
        let mut ref_start = section_curves[0].eval(section_curves[0].domain().0)?;
        for sec in &mut section_curves[1..] {
            let mut n_cur = estimate_closed_curve_normal(sec)?;
            if dot3(n_prev, n_cur) < 0.0 {
                *sec = sec.reverse();
                n_cur = neg3(n_cur);
            }
            *sec = sec.align_closed_seam(ref_start)?;
            n_prev = n_cur;
            ref_start = sec.eval(sec.domain().0)?;
        }
    }

    loft_nurbs_solid(
        model,
        &NurbsLoftSpec {
            sections: section_curves,
            start_condition,
            end_condition,
            guides: guide_curves,
        },
    )
}

fn interpolate_profile_at(
    compat: &[NurbsCurve],
    v_keys: &[f64],
    frac: f64,
) -> Result<NurbsCurve, BrepError> {
    if compat.len() == 1 || frac <= v_keys[0] {
        return Ok(compat[0].clone());
    }
    let last = compat.len() - 1;
    if frac >= v_keys[last] {
        return Ok(compat[last].clone());
    }
    let hi = v_keys.partition_point(|&vk| vk < frac).clamp(1, last);
    let lo = hi - 1;
    let t = ((frac - v_keys[lo]) / (v_keys[hi] - v_keys[lo])).clamp(0.0, 1.0);
    let s = 1.0 - t;
    let c0 = &compat[lo];
    let c1 = &compat[hi];
    let mut ctrl = Vec::with_capacity(c0.num_control_points());
    for (&p0, &p1) in c0.control_points().iter().zip(c1.control_points().iter()) {
        ctrl.push([
            s * p0[0] + t * p1[0],
            s * p0[1] + t * p1[1],
            s * p0[2] + t * p1[2],
            s * p0[3] + t * p1[3],
        ]);
    }
    Ok(NurbsCurve::new(c0.degree(), c0.knots().to_vec(), ctrl)?)
}

const CUSP_TANGENT_TOL: f64 = 1e-10;

fn normalize3_cusp(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = norm3(v);
    if len.is_finite() && len >= CUSP_TANGENT_TOL {
        Some(scale3(v, 1.0 / len))
    } else {
        None
    }
}

type EndDerivPair = (Option<[f64; 3]>, Option<[f64; 3]>);

fn end_condition_vectors(cond: EndCondition) -> Result<EndDerivPair, BrepError> {
    match cond {
        EndCondition::Free => Ok((None, None)),
        EndCondition::Tangent(d1) => {
            check_finite3(d1, "EndCondition::Tangent")?;
            Ok((Some(d1), None))
        }
        EndCondition::Curvature { d1, d2 } => {
            check_finite3(d1, "EndCondition::Curvature::d1")?;
            check_finite3(d2, "EndCondition::Curvature::d2")?;
            Ok((Some(d1), Some(d2)))
        }
    }
}

fn validate_closed_nurbs_curve(curve: &NurbsCurve, label: &str) -> Result<(), BrepError> {
    let (u0, u1) = curve.domain();
    let p0 = curve.eval(u0)?;
    let p1 = curve.eval(u1)?;
    let gap = norm3(sub3(p1, p0));
    if !gap.is_finite() || gap > CLOSED_CURVE_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} must be a closed NURBS curve, endpoint gap is {gap}"
        )));
    }
    Ok(())
}

fn project_ctrl4(pt: [f64; 4]) -> [f64; 3] {
    [pt[0] / pt[3], pt[1] / pt[3], pt[2] / pt[3]]
}

fn compute_nurbs_spine_rmf(
    spine: &NurbsCurve,
    sample_count: usize,
    closed_spine: bool,
) -> Result<Vec<SweepFrame>, BrepError> {
    let (t0, t1) = spine.domain();
    let span = t1 - t0;
    let total_pts = if closed_spine {
        sample_count + 1
    } else {
        sample_count
    };
    let denom = (total_pts - 1) as f64;

    let mut origins = Vec::with_capacity(total_pts);
    let mut raw_tangents: Vec<Option<[f64; 3]>> = Vec::with_capacity(total_pts);
    let eps = (1e-6 * span).max(1e-12);
    for k in 0..total_pts {
        let t = if k == total_pts - 1 {
            t1
        } else {
            t0 + span * ((k as f64) / denom)
        };
        let ders = spine.eval_derivatives(t, 2)?;
        origins.push(ders[0]);
        let tan = normalize3_cusp(ders[1]).or_else(|| {
            // Cusp-safe tangent fallback when |T| < 1e-10: probe local chord then second derivative.
            let t_lo = (t - eps).max(t0);
            let t_hi = (t + eps).min(t1);
            if t_hi > t_lo
                && let (Ok(p_lo), Ok(p_hi)) = (spine.eval(t_lo), spine.eval(t_hi))
                && let Some(u) = normalize3_cusp(sub3(p_hi, p_lo))
            {
                return Some(u);
            }
            ders.get(2).copied().and_then(normalize3_cusp)
        });
        raw_tangents.push(tan);
    }

    // Clamp any remaining cusp tangents to the nearest valid neighbor tangent.
    let mut tangents = Vec::with_capacity(total_pts);
    let mut last_valid: Option<[f64; 3]> = None;
    for k in 0..total_pts {
        if let Some(t) = raw_tangents[k] {
            last_valid = Some(t);
            tangents.push(t);
        } else if let Some(prev) = last_valid {
            tangents.push(prev);
        } else if let Some(next) = raw_tangents[(k + 1)..].iter().flatten().next().copied() {
            last_valid = Some(next);
            tangents.push(next);
        } else {
            return Err(BrepError::DegenerateTopology(
                "sweep spine has degenerate zero tangent everywhere".to_string(),
            ));
        }
    }

    if closed_spine {
        origins[total_pts - 1] = origins[0];
        tangents[total_pts - 1] = tangents[0];
    }

    let r0 = initial_normal(tangents[0])?;
    let s0 = cross3(tangents[0], r0);
    let mut frames = Vec::with_capacity(total_pts);
    frames.push(SweepFrame {
        origin: origins[0],
        r: r0,
        s: s0,
        t: tangents[0],
    });

    for i in 0..(total_pts - 1) {
        let r_next = if norm_sq3(sub3(origins[i + 1], origins[i])) <= LEN_TOL * LEN_TOL {
            // Cusp-safe frame clamp when consecutive spine samples coincide.
            let r_orth = sub3(
                frames[i].r,
                scale3(tangents[i + 1], dot3(frames[i].r, tangents[i + 1])),
            );
            normalize3(r_orth).unwrap_or(frames[i].r)
        } else {
            double_reflection_step(
                origins[i],
                tangents[i],
                frames[i].r,
                origins[i + 1],
                tangents[i + 1],
            )?
        };
        let s_next = cross3(tangents[i + 1], r_next);
        frames.push(SweepFrame {
            origin: origins[i + 1],
            r: r_next,
            s: s_next,
            t: tangents[i + 1],
        });
    }

    if closed_spine {
        let last_r = frames[total_pts - 1].r;
        let holonomy = dot3(last_r, frames[0].s).atan2(dot3(last_r, frames[0].r));
        if holonomy.abs() > 1e-12 {
            let mut seg_lens = Vec::with_capacity(total_pts - 1);
            let mut total_len = 0.0_f64;
            for i in 0..(total_pts - 1) {
                let d = norm3(sub3(origins[i + 1], origins[i]));
                seg_lens.push(d);
                total_len += d;
            }
            let mut accum = 0.0_f64;
            for i in 1..total_pts {
                accum += seg_lens[i - 1];
                let angle = -holonomy * (accum / total_len);
                let (sin_a, cos_a) = angle.sin_cos();
                let r_old = frames[i].r;
                let s_old = frames[i].s;
                let r_new = add3(scale3(r_old, cos_a), scale3(s_old, sin_a));
                let r_unit = normalize3(sub3(r_new, scale3(frames[i].t, dot3(r_new, frames[i].t))))
                    .ok_or_else(|| {
                        BrepError::DegenerateTopology(
                            "closed NURBS spine holonomy correction collapsed frame".to_string(),
                        )
                    })?;
                frames[i].r = r_unit;
                frames[i].s = cross3(frames[i].t, r_unit);
            }
        }
        frames[total_pts - 1] = frames[0];
    }

    Ok(frames)
}

pub(crate) fn transform_curve_to_frame(
    profile: &NurbsCurve,
    frame: &SweepFrame,
) -> Result<NurbsCurve, BrepError> {
    let mut ctrl = Vec::with_capacity(profile.num_control_points());
    for &[wx, wy, wz, w] in profile.control_points() {
        let lx = wx / w;
        let ly = wy / w;
        let lz = wz / w;
        let world = add3(
            frame.origin,
            add3(
                scale3(frame.r, lx),
                add3(scale3(frame.s, ly), scale3(frame.t, lz)),
            ),
        );
        ctrl.push([world[0] * w, world[1] * w, world[2] * w, w]);
    }
    Ok(NurbsCurve::new(
        profile.degree(),
        profile.knots().to_vec(),
        ctrl,
    )?)
}

fn sample_curve_centroid(curve: &NurbsCurve, samples: usize) -> Result<[f64; 3], BrepError> {
    let (u0, u1) = curve.domain();
    let mut sum = [0.0; 3];
    for i in 0..samples {
        let u = u0 + (u1 - u0) * ((i as f64) / (samples as f64));
        sum = add3(sum, curve.eval(u)?);
    }
    Ok(scale3(sum, 1.0 / (samples as f64)))
}

fn orient_nurbs_tube_outward(
    surf: &NurbsSurface,
    frames: &[SweepFrame],
) -> Result<NurbsSurface, BrepError> {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let mut dot_sum = 0.0_f64;
    let nv = frames.len().clamp(1, 5);
    for iv in 0..nv {
        let frac = if nv == 1 {
            0.5
        } else {
            (iv as f64) / ((nv - 1) as f64)
        };
        let v = v0 + (v1 - v0) * frac;
        let frame_idx = ((frames.len() - 1) as f64 * frac).round() as usize;
        let center = frames[frame_idx.min(frames.len() - 1)].origin;
        for iu in 0..8 {
            let u = u0 + (u1 - u0) * (((iu as f64) + 0.5) / 8.0);
            if let Ok(n) = surf.normal(u, v) {
                let p = surf.eval(u, v)?;
                dot_sum += dot3(n, sub3(p, center));
            }
        }
    }
    if dot_sum < 0.0 {
        reverse_surface_u(surf)
    } else {
        Ok(surf.clone())
    }
}

fn reverse_surface_u(surf: &NurbsSurface) -> Result<NurbsSurface, BrepError> {
    let du = surf.degree_u();
    let nu = surf.num_u();
    let nv = surf.num_v();
    let ku = surf.knots_u();
    let a = ku[du];
    let b = ku[nu];
    let m = ku.len() - 1;
    let mut rev_ku = vec![0.0; ku.len()];
    rev_ku[..=du].fill(a);
    rev_ku[nu..].fill(b);
    for j in (du + 1)..nu {
        rev_ku[j] = (a + (b - ku[m - j])).clamp(a, b);
    }
    let mut rev_ctrl = Vec::with_capacity(nu * nv);
    let src = surf.control_points();
    for i in (0..nu).rev() {
        rev_ctrl.extend_from_slice(&src[i * nv..(i + 1) * nv]);
    }
    Ok(NurbsSurface::new(
        du,
        surf.degree_v(),
        rev_ku,
        surf.knots_v().to_vec(),
        nu,
        nv,
        rev_ctrl,
    )?)
}

fn build_closed_periodic_nurbs_solid(
    model: &mut BrepModel,
    surf: NurbsSurface,
) -> Result<SolidId, BrepError> {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let iso_u = surf.isocurve_v(v0)?;
    let iso_v = surf.isocurve_u(u0)?;

    let p00 = surf.eval(u0, v0)?;
    let vert = model.add_vertex(p00)?;

    let e_u = model.add_edge(vert, vert, Curve::Nurbs(iso_u), (u0, u1));
    let e_v = model.add_edge(vert, vert, Curve::Nurbs(iso_v), (v0, v1));

    let (solid_id, shell_id) = model.create_solid_shell();
    let du = u1 - u0;
    let dv = v1 - v0;
    let _ = model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        true,
        &[
            (
                e_u,
                true,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e_v,
                true,
                Some(Curve2d::Line {
                    origin: [u1, v0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e_u,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e_v,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )?;

    let _ = model.check_manifold_and_euler(solid_id)?;
    Ok(solid_id)
}

fn build_capped_nurbs_solid(
    model: &mut BrepModel,
    surf: NurbsSurface,
) -> Result<SolidId, BrepError> {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let iso_bot = surf.isocurve_v(v0)?;
    let iso_top = surf.isocurve_v(v1)?;
    let iso_seam = surf.isocurve_u(u0)?;

    let p_bot = surf.eval(u0, v0)?;
    let p_top = surf.eval(u0, v1)?;
    let v_bot = model.add_vertex(p_bot)?;
    let v_top = model.add_vertex(p_top)?;

    let e_bot = model.add_edge(v_bot, v_bot, Curve::Nurbs(iso_bot.clone()), (u0, u1));
    let e_top = model.add_edge(v_top, v_top, Curve::Nurbs(iso_top.clone()), (u0, u1));
    let e_seam = model.add_edge(v_bot, v_top, Curve::Nurbs(iso_seam), (v0, v1));

    let (plane_bot, pcurve_bot) = build_cap_plane_and_pcurve(&iso_bot, true)?;
    let (plane_top, pcurve_top) = build_cap_plane_and_pcurve(&iso_top, false)?;

    let (solid_id, shell_id) = model.create_solid_shell();
    let du = u1 - u0;
    let dv = v1 - v0;

    let _ = model.add_face_with_loops(
        shell_id,
        plane_bot,
        true,
        &[(e_bot, false, Some(pcurve_bot))],
        &[],
    )?;
    let _ = model.add_face_with_loops(
        shell_id,
        plane_top,
        true,
        &[(e_top, true, Some(pcurve_top))],
        &[],
    )?;
    let _ = model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        true,
        &[
            (
                e_bot,
                true,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e_seam,
                true,
                Some(Curve2d::Line {
                    origin: [u1, v0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e_top,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e_seam,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )?;

    let _ = model.check_manifold_and_euler(solid_id)?;
    Ok(solid_id)
}

fn build_cap_plane_and_pcurve(
    curve: &NurbsCurve,
    reverse_normal: bool,
) -> Result<(Surface, Curve2d), BrepError> {
    let (u0, u1) = curve.domain();
    let n_samples = 32usize;
    let mut pts = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let u = u0 + (u1 - u0) * ((i as f64) / (n_samples as f64));
        pts.push(curve.eval(u)?);
    }
    let origin = centroid(&pts);
    let mut normal = newell_normal(&pts)?;
    if reverse_normal {
        normal = scale3(normal, -1.0);
    }
    let u_dir = initial_normal(normal)?;
    let plane = Surface::plane_with_u(origin, normal, u_dir)?;
    let pc = project_nurbs_to_plane_pcurve(curve, &plane)?;
    Ok((plane, pc))
}

fn project_nurbs_to_plane_pcurve(
    curve: &NurbsCurve,
    plane: &Surface,
) -> Result<Curve2d, BrepError> {
    let Surface::Plane {
        origin,
        u_axis: pu,
        v_axis: pv,
        ..
    } = *plane
    else {
        return Err(BrepError::UnsupportedSurface(
            "expected Plane cap surface".to_string(),
        ));
    };

    let mut ctrl_2d = Vec::with_capacity(curve.num_control_points());
    for &[wx, wy, wz, w] in curve.control_points() {
        let p = [wx / w, wy / w, wz / w];
        let rel = sub3(p, origin);
        let uc = dot3(rel, pu);
        let vc = dot3(rel, pv);
        ctrl_2d.push([uc * w, vc * w, w]);
    }
    let pc = NurbsCurve2d::new(curve.degree(), curve.knots().to_vec(), ctrl_2d)?;
    Ok(Curve2d::Nurbs(pc))
}

fn interpolate_periodic_nurbs_surface(sections: &[NurbsCurve]) -> Result<NurbsSurface, BrepError> {
    let m = sections.len() - 1;
    let dt = 1.0 / (m as f64);
    let n_u = sections[0].num_control_points();
    let mut d1_vec = Vec::with_capacity(n_u);
    let mut d2_vec = Vec::with_capacity(n_u);
    for i in 0..n_u {
        let p_prev = project_ctrl4(sections[m - 1].control_points()[i]);
        let p_curr = project_ctrl4(sections[0].control_points()[i]);
        let p_next = project_ctrl4(sections[1].control_points()[i]);
        d1_vec.push(scale3(sub3(p_next, p_prev), 0.5 / dt));
        let sec_diff = add3(sub3(p_next, scale3(p_curr, 2.0)), p_prev);
        d2_vec.push(scale3(sec_diff, 1.0 / (dt * dt)));
    }
    Ok(NurbsSurface::interpolate_g2(
        sections,
        Some(&d1_vec),
        Some(&d1_vec),
        Some(&d2_vec),
        Some(&d2_vec),
    )?)
}

fn estimate_closed_curve_normal(curve: &NurbsCurve) -> Result<[f64; 3], BrepError> {
    let (u0, u1) = curve.domain();
    let n_samples = 32usize;
    let mut pts = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let u = u0 + (u1 - u0) * ((i as f64) / (n_samples as f64));
        pts.push(curve.eval(u)?);
    }
    newell_normal(&pts)
}

fn build_chain_loop_surfaces(
    local_curve: &NurbsCurve,
    seg_frames: &[Vec<SweepFrame>],
    junction_normals: &[Option<[f64; 3]>],
    closed: bool,
) -> Result<(Vec<NurbsCurve>, Vec<NurbsSurface>), BrepError> {
    let k = seg_frames.len();
    let num_rings = junction_normals.len();
    let n_ctrl = local_curve.num_control_points();
    let ctrl = local_curve.control_points();
    let degree = local_curve.degree();
    let knots = local_curve.knots();

    let mut rings = Vec::with_capacity(num_rings);
    for (j, junc_normal) in junction_normals.iter().enumerate() {
        let frame = if j < k {
            seg_frames[j][0]
        } else {
            let last_seg = &seg_frames[k - 1];
            last_seg[last_seg.len() - 1]
        };
        let ring = build_miter_ring_curve(ctrl, degree, knots, &frame, *junc_normal)?;
        rings.push(ring);
    }

    let mut surfs = Vec::with_capacity(k);
    for (i, frames_i) in seg_frames.iter().enumerate() {
        let n_sub = frames_i.len() - 1;
        let next_j = if closed { (i + 1) % k } else { i + 1 };
        let ring_start = rings[i].clone();
        let ring_end = rings[next_j].clone();

        let mut sections = Vec::with_capacity(n_sub + 1);
        sections.push(ring_start);

        if n_sub > 1 {
            let f_start = frames_i[0];
            let f_end = frames_i[n_sub];
            let mut delta_start = vec![0.0_f64; n_ctrl];
            let mut delta_end = vec![0.0_f64; n_ctrl];
            for (c, &[wx, wy, _, w]) in ctrl.iter().enumerate() {
                let lx = wx / w;
                let ly = wy / w;
                if let Some(n_m) = junction_normals[i] {
                    let rel = add3(scale3(f_start.r, lx), scale3(f_start.s, ly));
                    delta_start[c] = -dot3(rel, n_m) / dot3(f_start.t, n_m);
                }
                if let Some(n_m) = junction_normals[next_j] {
                    let rel = add3(scale3(f_end.r, lx), scale3(f_end.s, ly));
                    delta_end[c] = -dot3(rel, n_m) / dot3(f_end.t, n_m);
                }
            }

            let denom = n_sub as f64;
            for (m, frame) in frames_i.iter().enumerate().take(n_sub).skip(1) {
                let frac = (m as f64) / denom;
                let mut sec_ctrl = Vec::with_capacity(n_ctrl);
                for (c, &[wx, wy, wz, w]) in ctrl.iter().enumerate() {
                    let lx = wx / w;
                    let ly = wy / w;
                    let lz = wz / w;
                    let miter_off = (1.0 - frac) * delta_start[c] + frac * delta_end[c];
                    let world = add3(
                        frame.origin,
                        add3(
                            scale3(frame.r, lx),
                            add3(scale3(frame.s, ly), scale3(frame.t, lz + miter_off)),
                        ),
                    );
                    sec_ctrl.push([world[0] * w, world[1] * w, world[2] * w, w]);
                }
                sections.push(NurbsCurve::new(degree, knots.to_vec(), sec_ctrl)?);
            }
        }
        sections.push(ring_end);

        let surf = if k == 1 && closed && junction_normals[0].is_none() && sections.len() >= 4 {
            interpolate_periodic_nurbs_surface(&sections)?
        } else {
            NurbsSurface::interpolate_g2(&sections, None, None, None, None)?
        };
        surfs.push(surf);
    }

    Ok((rings, surfs))
}

fn build_miter_ring_curve(
    ctrl: &[[f64; 4]],
    degree: usize,
    knots: &[f64],
    frame: &SweepFrame,
    miter_normal: Option<[f64; 3]>,
) -> Result<NurbsCurve, BrepError> {
    let mut out_ctrl = Vec::with_capacity(ctrl.len());
    for &[wx, wy, wz, w] in ctrl {
        let lx = wx / w;
        let ly = wy / w;
        let lz = wz / w;
        let rel = add3(
            scale3(frame.r, lx),
            add3(scale3(frame.s, ly), scale3(frame.t, lz)),
        );
        let shift = match miter_normal {
            Some(n_m) => {
                let denom = dot3(frame.t, n_m);
                if denom.abs() <= 1e-8 {
                    return Err(BrepError::DegenerateTopology(
                        "miter plane is parallel to sweep tangent".to_string(),
                    ));
                }
                -dot3(rel, n_m) / denom
            }
            None => 0.0,
        };
        let world = add3(frame.origin, add3(rel, scale3(frame.t, shift)));
        out_ctrl.push([world[0] * w, world[1] * w, world[2] * w, w]);
    }
    Ok(NurbsCurve::new(degree, knots.to_vec(), out_ctrl)?)
}

fn insert_chain_tube_faces(
    model: &mut BrepModel,
    shell_id: ShellId,
    rings: &[NurbsCurve],
    surfs: Vec<NurbsSurface>,
    closed: bool,
) -> Result<Vec<EdgeId>, BrepError> {
    let num_rings = rings.len();
    let mut v_rings = Vec::with_capacity(num_rings);
    let mut e_rings = Vec::with_capacity(num_rings);

    for ring in rings {
        let (u0, u1) = ring.domain();
        let p_seam = ring.eval(u0)?;
        let v_id = model.add_vertex(p_seam)?;
        let e_id = model.add_edge(v_id, v_id, Curve::Nurbs(ring.clone()), (u0, u1));
        v_rings.push(v_id);
        e_rings.push(e_id);
    }

    for (i, surf) in surfs.into_iter().enumerate() {
        let next_r = if closed { (i + 1) % num_rings } else { i + 1 };
        let (u0, u1) = surf.domain_u();
        let (v0, v1) = surf.domain_v();
        let iso_seam = surf.isocurve_u(u0)?;
        let e_seam = model.add_edge(
            v_rings[i],
            v_rings[next_r],
            Curve::Nurbs(iso_seam),
            (v0, v1),
        );
        let du = u1 - u0;
        let dv = v1 - v0;
        let _ = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(surf),
            true,
            &[
                (
                    e_rings[i],
                    true,
                    Some(Curve2d::Line {
                        origin: [u0, v0],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [u1, v0],
                        dir: [0.0, dv],
                    }),
                ),
                (
                    e_rings[next_r],
                    false,
                    Some(Curve2d::Line {
                        origin: [u0, v1],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [u0, v0],
                        dir: [0.0, dv],
                    }),
                ),
            ],
            &[],
        )?;
    }

    Ok(e_rings)
}

pub(crate) fn build_generated_solid_history(
    model: &BrepModel,
    solid_id: SolidId,
) -> Result<EvolutionHistory, BrepError> {
    let solid = model.solids.get(solid_id).ok_or_else(|| {
        BrepError::InvalidEntityId(format!("missing solid {solid_id:?} in history builder"))
    })?;
    let mut face_ids = BTreeSet::new();
    let mut edge_ids = BTreeSet::new();
    let mut vert_ids = BTreeSet::new();

    for shell_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let Some(shell) = model.shells.get(shell_id) else {
            continue;
        };
        for &fid in &shell.faces {
            face_ids.insert(fid);
            let Some(face) = model.faces.get(fid) else {
                continue;
            };
            for loop_id in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied())
            {
                for ce_id in model.loop_coedges(loop_id)? {
                    if let Some(ce) = model.coedges.get(ce_id) {
                        edge_ids.insert(ce.edge);
                        if let Some(edge) = model.edges.get(ce.edge) {
                            vert_ids.insert(edge.start);
                            vert_ids.insert(edge.end);
                        }
                    }
                }
            }
        }
    }

    let mut history = EvolutionHistory::new();
    for fid in face_ids {
        let sig = FaceSignature::from_model(model, fid)?;
        let tag = TopoTag::from_face(0, fid);
        history.push_face(FaceEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![fid],
            signature: Some(sig.clone()),
        });
        history.record_face_signature(fid, sig);
    }
    for eid in edge_ids {
        let sig = EdgeSignature::from_model(model, 0, eid)?;
        let tag = TopoTag::from_edge(0, eid);
        history.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![eid],
            signature: Some(sig.clone()),
        });
        history.record_edge_signature(eid, sig);
    }
    for vid in vert_ids {
        let sig = VertexSignature::from_model(model, 0, vid)?;
        let tag = TopoTag::from_vertex(0, vid);
        history.push_vertex(VertexEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![vid],
            signature: Some(sig.clone()),
        });
        history.record_vertex_signature(vid, sig);
    }
    Ok(history)
}

pub(crate) fn double_reflection_step(
    x_i: [f64; 3],
    t_i: [f64; 3],
    r_i: [f64; 3],
    x_next: [f64; 3],
    t_next: [f64; 3],
) -> Result<[f64; 3], BrepError> {
    let v1 = sub3(x_next, x_i);
    let c1 = norm_sq3(v1);
    if !c1.is_finite() || c1 <= LEN_TOL * LEN_TOL {
        return Err(BrepError::DegenerateTopology(
            "RMF double reflection received coincident spine points".to_string(),
        ));
    }
    let r_l = sub3(r_i, scale3(v1, (2.0 / c1) * dot3(v1, r_i)));
    let t_l = sub3(t_i, scale3(v1, (2.0 / c1) * dot3(v1, t_i)));

    let v2 = sub3(t_next, t_l);
    let c2 = norm_sq3(v2);
    let r_raw = if c2 > 1e-24 {
        sub3(r_l, scale3(v2, (2.0 / c2) * dot3(v2, r_l)))
    } else {
        r_l
    };

    // Re-orthonormalize against t_next to eliminate floating-point drift.
    let r_orth = sub3(r_raw, scale3(t_next, dot3(r_raw, t_next)));
    normalize3(r_orth).ok_or_else(|| {
        BrepError::DegenerateTopology(
            "RMF normal collapsed during re-orthonormalization".to_string(),
        )
    })
}

pub(crate) fn initial_normal(t0: [f64; 3]) -> Result<[f64; 3], BrepError> {
    let ax = t0[0].abs();
    let ay = t0[1].abs();
    let az = t0[2].abs();
    let ref_axis = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let proj = sub3(ref_axis, scale3(t0, dot3(ref_axis, t0)));
    normalize3(proj).ok_or_else(|| {
        BrepError::DegenerateTopology("failed to construct initial RMF normal".to_string())
    })
}

pub(crate) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = norm3(v);
    if len.is_finite() && len > LEN_TOL {
        Some(scale3(v, 1.0 / len))
    } else {
        None
    }
}

fn validate_profile_2d(profile: &[[f64; 2]]) -> Result<(), BrepError> {
    let n = profile.len();
    if n < 3 {
        return Err(BrepError::DegenerateTopology(format!(
            "sweep profile requires at least 3 vertices, got {n}"
        )));
    }
    for (idx, &p) in profile.iter().enumerate() {
        check_finite2(p, &format!("profile vertex {idx}"))?;
    }
    let mut area2 = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        let dx = profile[j][0] - profile[i][0];
        let dy = profile[j][1] - profile[i][1];
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "profile edge {i}->{j} has degenerate length {len}"
            )));
        }
        area2 += profile[i][0] * profile[j][1] - profile[j][0] * profile[i][1];
    }
    if !area2.is_finite() || area2 <= 2.0 * AREA_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "sweep profile must have strictly positive CCW signed area, got {}",
            0.5 * area2
        )));
    }

    // Reject self-intersecting non-adjacent edges.
    for i in 0..n {
        let i_next = (i + 1) % n;
        for j in (i + 1)..n {
            let j_next = (j + 1) % n;
            if j == i || j == i_next || j_next == i {
                continue;
            }
            if segments_intersect_2d(profile[i], profile[i_next], profile[j], profile[j_next])? {
                return Err(BrepError::DegenerateTopology(format!(
                    "sweep profile is self-intersecting between edges {i}->{i_next} and {j}->{j_next}"
                )));
            }
        }
    }

    Ok(())
}

fn segments_intersect_2d(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Result<bool, BrepError> {
    let o1 = orient2d(a0, a1, b0)?;
    let o2 = orient2d(a0, a1, b1)?;
    let o3 = orient2d(b0, b1, a0)?;
    let o4 = orient2d(b0, b1, a1)?;

    let opp_12 = matches!(
        (o1, o2),
        (Orientation::Positive, Orientation::Negative)
            | (Orientation::Negative, Orientation::Positive)
    );
    let opp_34 = matches!(
        (o3, o4),
        (Orientation::Positive, Orientation::Negative)
            | (Orientation::Negative, Orientation::Positive)
    );
    if opp_12 && opp_34 {
        return Ok(true);
    }
    if o1 == Orientation::Zero && on_segment_2d(a0, a1, b0) {
        return Ok(true);
    }
    if o2 == Orientation::Zero && on_segment_2d(a0, a1, b1) {
        return Ok(true);
    }
    if o3 == Orientation::Zero && on_segment_2d(b0, b1, a0) {
        return Ok(true);
    }
    if o4 == Orientation::Zero && on_segment_2d(b0, b1, a1) {
        return Ok(true);
    }
    Ok(false)
}

fn on_segment_2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    p[0] >= a[0].min(b[0]) - LEN_TOL
        && p[0] <= a[0].max(b[0]) + LEN_TOL
        && p[1] >= a[1].min(b[1]) - LEN_TOL
        && p[1] <= a[1].max(b[1]) + LEN_TOL
}

fn ear_clip_2d(poly: &[[f64; 2]]) -> Result<Vec<[usize; 3]>, BrepError> {
    let n = poly.len();
    if n < 3 {
        return Err(BrepError::DegenerateTopology(
            "polygon triangulation requires at least 3 vertices".to_string(),
        ));
    }
    if n == 3 {
        return Ok(vec![[0, 1, 2]]);
    }

    let mut remaining: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);

    while remaining.len() > 3 {
        let m = remaining.len();
        let mut clipped = false;
        for idx in 0..m {
            let prev = remaining[(idx + m - 1) % m];
            let curr = remaining[idx];
            let next = remaining[(idx + 1) % m];

            let a = poly[prev];
            let b = poly[curr];
            let c = poly[next];

            if orient2d(a, b, c)? != Orientation::Positive {
                continue;
            }

            let mut contains_other = false;
            for &other in &remaining {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_triangle_inclusive_2d(poly[other], a, b, c)? {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                tris.push([prev, curr, next]);
                remaining.remove(idx);
                clipped = true;
                break;
            }
        }
        if !clipped {
            return Err(BrepError::DegenerateTopology(
                "ear-clipping triangulation failed on degenerate or non-simple polygon".to_string(),
            ));
        }
    }

    tris.push([remaining[0], remaining[1], remaining[2]]);
    Ok(tris)
}

fn point_in_triangle_inclusive_2d(
    p: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
) -> Result<bool, BrepError> {
    let o1 = orient2d(a, b, p)?;
    let o2 = orient2d(b, c, p)?;
    let o3 = orient2d(c, a, p)?;
    Ok(o1 != Orientation::Negative && o2 != Orientation::Negative && o3 != Orientation::Negative)
}

pub(crate) fn newell_normal(pts: &[[f64; 3]]) -> Result<[f64; 3], BrepError> {
    let c = centroid(pts);
    let n = pts.len();
    let mut acc = [0.0_f64; 3];
    for i in 0..n {
        let j = (i + 1) % n;
        let a = sub3(pts[i], c);
        let b = sub3(pts[j], c);
        acc = add3(acc, cross3(a, b));
    }
    normalize3(acc).ok_or_else(|| {
        BrepError::DegenerateTopology("loft section has zero projected area".to_string())
    })
}

fn centroid(pts: &[[f64; 3]]) -> [f64; 3] {
    let inv = 1.0 / (pts.len() as f64);
    let mut sum = [0.0_f64; 3];
    for &p in pts {
        sum = add3(sum, p);
    }
    scale3(sum, inv)
}

fn triangulate_section_3d(section: &[[f64; 3]]) -> Result<Vec<[usize; 3]>, BrepError> {
    let normal = newell_normal(section)?;
    let u = initial_normal(normal)?;
    let v = cross3(normal, u);
    let c = centroid(section);

    let projected: Vec<[f64; 2]> = section
        .iter()
        .map(|&p| {
            let rel = sub3(p, c);
            [dot3(rel, u), dot3(rel, v)]
        })
        .collect();
    validate_profile_2d(&projected)?;
    ear_clip_2d(&projected)
}

fn mesh_signed_volume(points: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    let mut vol6 = 0.0_f64;
    for &[i0, i1, i2] in tris {
        vol6 += dot3(points[i0], cross3(points[i1], points[i2]));
    }
    vol6 / 6.0
}

fn build_closed_triangulated_solid(
    model: &mut BrepModel,
    points: &[[f64; 3]],
    tris: &[[usize; 3]],
) -> Result<SolidId, BrepError> {
    let mut vert_ids = Vec::with_capacity(points.len());
    for &p in points {
        vert_ids.push(model.add_vertex(p)?);
    }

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

    let mut edge_map: BTreeMap<(usize, usize), EdgeId> = BTreeMap::new();
    let mut face_ids = Vec::with_capacity(tris.len());

    for (tri_idx, &[i0, i1, i2]) in tris.iter().enumerate() {
        let p0 = points[i0];
        let p1 = points[i1];
        let p2 = points[i2];
        let d01 = sub3(p1, p0);
        let d02 = sub3(p2, p0);
        let n = cross3(d01, d02);
        let n_len = norm3(n);
        if !n_len.is_finite() || n_len <= AREA_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "triangulated face {tri_idx} is degenerate (double area {n_len})"
            )));
        }

        let surface = Surface::plane_with_u(p0, n, d01)?;
        let e0 = model.vertex_exact_ref(vert_ids[i0])?.clone();
        let e1 = model.vertex_exact_ref(vert_ids[i1])?.clone();
        let e2 = model.vertex_exact_ref(vert_ids[i2])?.clone();
        let exact_plane = ExactPlane::from_three_points(&e0, &e1, &e2)?;

        let mut coedges = [(EdgeId::new(0, 0), true); 3];
        let pairs = [(i0, i1), (i1, i2), (i2, i0)];
        for (slot, &(a, b)) in pairs.iter().enumerate() {
            let (lo, hi, sense) = if a < b { (a, b, true) } else { (b, a, false) };
            let edge_id = if let Some(&existing) = edge_map.get(&(lo, hi)) {
                existing
            } else {
                let pa = points[lo];
                let pb = points[hi];
                let dir = sub3(pb, pa);
                let len = norm3(dir);
                if !len.is_finite() || len <= LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "edge ({lo}, {hi}) has degenerate length {len}"
                    )));
                }
                let eid = model.edges.insert(Edge {
                    start: vert_ids[lo],
                    end: vert_ids[hi],
                    curve: Curve::line(pa, dir)?,
                    t_range: (0.0, len),
                    radial_head: None,
                });
                edge_map.insert((lo, hi), eid);
                eid
            };
            coedges[slot] = (edge_id, sense);
        }

        let face_id = model.insert_planar_face(shell_id, surface, Some(exact_plane), &coedges)?;
        face_ids.push(face_id);
    }

    if let Some(sh) = model.shells.get_mut(shell_id) {
        sh.faces = face_ids;
    }

    let _ = model.check_manifold_and_euler(solid_id)?;
    Ok(solid_id)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use cadr_nurbs::NurbsCurve;

    use super::{
        EndCondition, LoftSpec, NurbsLoftSpec, NurbsSweepSpec, SweepSpec, compute_rmf_frames,
        loft_chains_solid, loft_nurbs_solid, loft_solid, sweep_nurbs_solid,
        sweep_profile_along_chain, sweep_solid,
    };
    use crate::BrepError;
    use crate::generators::profile::{Profile2d, ProfileLoop2d, ProfileSegment2d};
    use crate::path::{PathChain, PathSegment3d};
    use crate::surface::{Curve, Surface, dot3, norm3, sub3};
    use crate::topology::BrepModel;

    #[test]
    fn straight_sweep_exact_volume_euler_and_manifold() -> Result<(), BrepError> {
        let profile = vec![[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0]];
        let spine = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.5], [0.0, 0.0, 5.0]];
        let spec = SweepSpec {
            profile_2d: profile,
            spine_3d: spine,
            closed_spine: false,
        };
        let (model, solid) = sweep_solid(&spec)?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        // Area = 3 * 2 = 6, length = 5 => volume = 30.
        assert!((report.volume - 30.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn closed_torus_sweep_has_euler_zero_and_pappus_volume() -> Result<(), BrepError> {
        // Square profile centered at origin with side 0.4 => area = 0.16.
        let r_prof = 0.2;
        let profile = vec![
            [-r_prof, -r_prof],
            [r_prof, -r_prof],
            [r_prof, r_prof],
            [-r_prof, r_prof],
        ];
        // Circular spine in XY plane of radius R = 2.0 with N = 64 segments.
        let major_r = 2.0;
        let n_seg = 64;
        let spine: Vec<[f64; 3]> = (0..n_seg)
            .map(|i| {
                let theta = TAU * (i as f64) / (n_seg as f64);
                [major_r * theta.cos(), major_r * theta.sin(), 0.0]
            })
            .collect();
        let spec = SweepSpec {
            profile_2d: profile,
            spine_3d: spine,
            closed_spine: true,
        };
        let (model, solid) = sweep_solid(&spec)?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 0);
        assert_eq!(report.genus, 1);

        // Pappus theorem: V = 2 * pi * R * A = 2 * pi * 2.0 * 0.16.
        let expected_vol = TAU * major_r * (2.0 * r_prof) * (2.0 * r_prof);
        let rel_err = (report.volume - expected_vol).abs() / expected_vol;
        assert!(rel_err < 5e-3, "relative volume error {rel_err} too large");
        Ok(())
    }

    #[test]
    fn rmf_inflection_s_curve_stays_twist_free() -> Result<(), BrepError> {
        // Planar S-curve with inflection point at x = 0: y = sin(x), z = 0.
        let n = 41;
        let spine: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                let x = -3.0 + 6.0 * (i as f64) / ((n - 1) as f64);
                [x, x.sin(), 0.0]
            })
            .collect();
        let frames = compute_rmf_frames(&spine, false)?;
        assert_eq!(frames.len(), n);

        // For a planar curve in z=0, RMF must preserve frame continuity across the inflection point
        // with zero sudden 180-degree Frenet flip: dot(r_i, r_{i+1}) > 0.9 everywhere.
        for w in frames.windows(2) {
            assert!(
                dot3(w[0].r, w[1].r) > 0.9,
                "RMF flipped across inflection point"
            );
            assert!(dot3(w[0].s, w[1].s) > 0.9);
            assert!(dot3(w[0].r, w[0].t).abs() < 1e-12);
            assert!(dot3(w[0].s, w[0].t).abs() < 1e-12);
            assert!(dot3(w[0].r, w[0].s).abs() < 1e-12);
        }

        // Sweeping an L-shaped concave profile along the S-curve produces a valid manifold solid.
        let l_profile = vec![
            [-0.1, -0.1],
            [0.2, -0.1],
            [0.2, 0.0],
            [0.0, 0.0],
            [0.0, 0.2],
            [-0.1, 0.2],
        ];
        let (model, solid) = sweep_solid(&SweepSpec {
            profile_2d: l_profile,
            spine_3d: spine,
            closed_spine: false,
        })?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert!(report.volume > 0.0);
        Ok(())
    }

    #[test]
    fn rectangular_frustum_loft_exact_volume_and_euler() -> Result<(), BrepError> {
        // Bottom 4x2 (A1 = 8) at z = 0, top 2x1 (A2 = 2) at z = 6.
        // Frustum volume = h/3 * (A1 + A2 + sqrt(A1 * A2)) = 2 * (8 + 2 + 4) = 28.
        let s0 = vec![
            [-2.0, -1.0, 0.0],
            [2.0, -1.0, 0.0],
            [2.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
        ];
        let s1 = vec![
            [-1.0, -0.5, 6.0],
            [1.0, -0.5, 6.0],
            [1.0, 0.5, 6.0],
            [-1.0, 0.5, 6.0],
        ];
        let (model, solid) = loft_solid(&LoftSpec {
            sections: vec![s0, s1],
        })?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        let expected = (6.0 / 3.0) * (8.0 + 2.0 + (8.0_f64 * 2.0_f64).sqrt());
        assert!((report.volume - expected).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn sweep_and_loft_reject_degenerate_inputs() {
        // Profile with < 3 vertices.
        assert!(
            sweep_solid(&SweepSpec {
                profile_2d: vec![[0.0, 0.0], [1.0, 0.0]],
                spine_3d: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                closed_spine: false,
            })
            .is_err()
        );
        // CW (negative area) profile.
        assert!(
            sweep_solid(&SweepSpec {
                profile_2d: vec![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
                spine_3d: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                closed_spine: false,
            })
            .is_err()
        );
        // Zero-length spine segment.
        assert!(
            sweep_solid(&SweepSpec {
                profile_2d: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                spine_3d: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                closed_spine: false,
            })
            .is_err()
        );
        // Loft with mismatched section vertex counts.
        assert!(
            loft_solid(&LoftSpec {
                sections: vec![
                    vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    vec![
                        [0.0, 0.0, 1.0],
                        [1.0, 0.0, 1.0],
                        [1.0, 1.0, 1.0],
                        [0.0, 1.0, 1.0],
                    ],
                ],
            })
            .is_err()
        );
        // Loft with zero separation.
        assert!(
            loft_solid(&LoftSpec {
                sections: vec![
                    vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                ],
            })
            .is_err()
        );
    }

    #[test]
    fn sweep_nurbs_closed_circle_reproduces_exact_torus_volume_area_and_euler()
    -> Result<(), BrepError> {
        let major_r = 3.0;
        let minor_r = 0.75;
        let profile = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            minor_r,
            0.0,
            TAU,
        )?;
        let spine = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            major_r,
            0.0,
            TAU,
        )?;

        let mut model = BrepModel::new();
        let (solid, history) = sweep_nurbs_solid(
            &mut model,
            &NurbsSweepSpec {
                profile,
                spine,
                spine_samples: 64,
            },
        )?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 0);
        assert_eq!(report.genus, 1);
        assert!(!history.faces.is_empty());

        let props = model.mass_properties(solid, 1.0)?;
        let expected_vol = 2.0 * PI * PI * major_r * minor_r * minor_r;
        let expected_area = 4.0 * PI * PI * major_r * minor_r;
        let vol_rel_err = (props.volume - expected_vol).abs() / expected_vol;
        let area_rel_err = (props.surface_area - expected_area).abs() / expected_area;
        assert!(
            vol_rel_err < 1e-5,
            "torus volume rel_err={vol_rel_err} (got {}, expected {expected_vol})",
            props.volume
        );
        assert!(
            area_rel_err < 1e-5,
            "torus area rel_err={area_rel_err} (got {}, expected {expected_area})",
            props.surface_area
        );
        Ok(())
    }

    #[test]
    fn loft_nurbs_g2_frustum_and_cylinder_volume_area_and_c2_continuity() -> Result<(), BrepError> {
        // 1. G2 cylinder: r = 2.0, h = 5.0 with prescribed C' = [0, 0, 5] and C'' = [0, 0, 0].
        let r = 2.0;
        let h = 5.0;
        let c0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r,
            0.0,
            TAU,
        )?;
        let c1 =
            NurbsCurve::circle_arc([0.0, 0.0, h], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], r, 0.0, TAU)?;

        let mut model = BrepModel::new();
        let (cyl_solid, cyl_hist) = loft_nurbs_solid(
            &mut model,
            &NurbsLoftSpec {
                sections: vec![c0, c1],
                start_condition: EndCondition::Curvature {
                    d1: [0.0, 0.0, h],
                    d2: [0.0, 0.0, 0.0],
                },
                end_condition: EndCondition::Curvature {
                    d1: [0.0, 0.0, h],
                    d2: [0.0, 0.0, 0.0],
                },
                guides: Vec::new(),
            },
        )?;
        let cyl_rep = model.check_manifold_and_euler(cyl_solid)?;
        assert_eq!(cyl_rep.euler_characteristic, 2);
        assert_eq!(cyl_rep.genus, 0);
        assert_eq!(cyl_hist.faces.len(), 3);

        let cyl_props = model.mass_properties(cyl_solid, 1.0)?;
        let exp_cyl_vol = PI * r * r * h;
        let exp_cyl_area = 2.0 * PI * r * (r + h);
        assert!((cyl_props.volume - exp_cyl_vol).abs() / exp_cyl_vol < 1e-10);
        assert!((cyl_props.surface_area - exp_cyl_area).abs() / exp_cyl_area < 1e-10);

        // Verify C' and C'' continuity on the lateral NURBS face at v = 0 and v = 1.
        let shell_id = model
            .solids
            .get(cyl_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("missing cyl solid".to_string()))?
            .outer_shell;
        let faces = model
            .shells
            .get(shell_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing cyl shell".to_string()))?
            .faces
            .clone();
        let mut checked_nurbs = false;
        for fid in faces {
            if let Some(face) = model.faces.get(fid)
                && let Surface::Nurbs(ns) = &face.surface
            {
                checked_nurbs = true;
                for iu in 0..=8 {
                    let u = (iu as f64) / 8.0;
                    let d0 = ns.eval_derivatives(u, 0.0, 2)?;
                    let d1 = ns.eval_derivatives(u, 1.0, 2)?;
                    assert!(norm3(sub3(d0[0][1], [0.0, 0.0, h])) < 1e-10);
                    assert!(norm3(sub3(d0[0][2], [0.0, 0.0, 0.0])) < 1e-10);
                    assert!(norm3(sub3(d1[0][1], [0.0, 0.0, h])) < 1e-10);
                    assert!(norm3(sub3(d1[0][2], [0.0, 0.0, 0.0])) < 1e-10);
                }
            }
        }
        assert!(checked_nurbs);

        // 2. Circular frustum: r0 = 2.0 at z = 0, r1 = 1.0 at z = 4.0.
        let r0 = 2.0;
        let r1 = 1.0;
        let fh = 4.0;
        let f0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r0,
            0.0,
            TAU,
        )?;
        let f1 = NurbsCurve::circle_arc(
            [0.0, 0.0, fh],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            r1,
            0.0,
            TAU,
        )?;
        let mut fmodel = BrepModel::new();
        let (frustum_solid, _) = loft_nurbs_solid(
            &mut fmodel,
            &NurbsLoftSpec {
                sections: vec![f0, f1],
                start_condition: EndCondition::Free,
                end_condition: EndCondition::Free,
                guides: Vec::new(),
            },
        )?;
        let frep = fmodel.check_manifold_and_euler(frustum_solid)?;
        assert_eq!(frep.euler_characteristic, 2);
        let fprops = fmodel.mass_properties(frustum_solid, 1.0)?;
        let exp_fvol = (PI * fh / 3.0) * (r0 * r0 + r0 * r1 + r1 * r1);
        let slant = (fh * fh + (r0 - r1) * (r0 - r1)).sqrt();
        let exp_farea = PI * (r0 * r0 + r1 * r1 + (r0 + r1) * slant);
        assert!((fprops.volume - exp_fvol).abs() / exp_fvol < 1e-10);
        assert!((fprops.surface_area - exp_farea).abs() / exp_farea < 1e-10);
        Ok(())
    }

    #[test]
    fn two_rail_sweep_with_radical_guides_produces_valid_surface() -> Result<(), BrepError> {
        // Two radical 3D S-curved guide rails with varying separation and elevation.
        let rail1 = NurbsCurve::interpolate(
            &[
                [0.0, 0.0, 0.0],
                [3.0, -0.8, 0.6],
                [6.5, 0.9, 1.4],
                [10.0, -0.4, 2.0],
            ],
            3,
        )?;
        let rail2 = NurbsCurve::interpolate(
            &[
                [0.0, 4.0, 0.0],
                [3.2, 5.4, 1.1],
                [6.8, 3.6, 0.7],
                [10.0, 4.8, 2.5],
            ],
            3,
        )?;
        // Arched profile connecting rail1(0) to rail2(0) with a small 2e-3 mm start tolerance gap.
        let profile = NurbsCurve::interpolate(
            &[
                [0.0, 0.001, 0.0],
                [0.0, 1.3, 1.2],
                [0.0, 2.7, 1.2],
                [0.0, 3.999, 0.0],
            ],
            3,
        )?;

        let surf = super::sweep_nurbs_two_rail_surface(&profile, &rail1, &rail2, 1e-2)?;
        let (u0, u1) = surf.domain_u();
        let (v0, v1) = surf.domain_v();

        // Check that both rails are tracked along u0 and u1 and all surface normals are finite.
        for iv in 0..=12 {
            let v = v0 + (v1 - v0) * ((iv as f64) / 12.0);
            let p_r1 = surf.eval(u0, v)?;
            let (_, _, d1) = rail1.project_point(p_r1, 1e-11)?;
            assert!(d1 < 5e-3, "u=u0 deviates from rail1 by {d1}");

            let p_r2 = surf.eval(u1, v)?;
            let (_, _, d2) = rail2.project_point(p_r2, 1e-11)?;
            assert!(d2 < 5e-3, "u=u1 deviates from rail2 by {d2}");

            for iu in 0..=8 {
                let u = u0 + (u1 - u0) * ((iu as f64) / 8.0);
                let n = surf.normal(u, v)?;
                assert!((norm3(n) - 1.0).abs() < 1e-10);
            }
        }

        // Also check cusp-safe open-shell sweep_nurbs_surface with a cusp spine (zero tangent at t=0.5).
        let cusp_spine = NurbsCurve::from_cartesian_weights(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [4.0, 1.0, 0.0],
            ],
            &[1.0, 1.0, 1.0, 1.0],
        )?;
        let prof_a =
            NurbsCurve::interpolate(&[[-0.5, 0.0, 0.0], [0.0, 0.4, 0.0], [0.5, 0.0, 0.0]], 2)?;
        let prof_b =
            NurbsCurve::interpolate(&[[-1.0, 0.0, 0.0], [0.0, 0.8, 0.0], [1.0, 0.0, 0.0]], 2)?;
        let open_surf =
            super::sweep_nurbs_surface(&[(0.0, prof_a), (1.0, prof_b)], &cusp_spine, 17)?;
        let p_mid = open_surf.eval(0.5, 0.5)?;
        assert!(p_mid.iter().all(|c| c.is_finite()));
        Ok(())
    }

    #[test]
    fn sweep_profile_along_chain_g1_and_c0_corner_solids() -> Result<(), BrepError> {
        let square_loop =
            ProfileLoop2d::polygon(&[[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])?;
        let profile = Profile2d::xy(square_loop, Vec::new())?;

        // G1 line (20 mm) + 90-degree arc (radius 10 mm) in XY plane.
        let g1_chain = PathChain::new(vec![
            PathSegment3d::Sketch2d {
                segment: ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [20.0, 0.0],
                },
                plane_origin: [0.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
            },
            PathSegment3d::Sketch2d {
                segment: ProfileSegment2d::Arc {
                    center: [20.0, 10.0],
                    radius: 10.0,
                    start_angle: -FRAC_PI_2,
                    sweep: FRAC_PI_2,
                },
                plane_origin: [0.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
            },
        ])?;

        let mut model = BrepModel::new();
        let (solid, history) = sweep_profile_along_chain(&mut model, &profile, &g1_chain, 16)?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert!(!history.faces.is_empty());

        let props = model.mass_properties(solid, 1.0)?;
        let expected_vol = 16.0 * (20.0 + 5.0 * PI);
        let rel_err = (props.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "chain sweep volume rel_err={rel_err} (got {}, expected {expected_vol})",
            props.volume
        );

        // Multi-plane composite chain with sharp 90-degree C0 corner.
        let corner_chain = PathChain::new(vec![
            PathSegment3d::Curve {
                curve: Curve::line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
                t_range: (0.0, 15.0),
                sense: true,
            },
            PathSegment3d::Sketch2d {
                segment: ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [0.0, 15.0],
                },
                plane_origin: [15.0, 0.0, 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
            },
        ])?;
        let mut c_model = BrepModel::new();
        let (c_solid, _) = sweep_profile_along_chain(&mut c_model, &profile, &corner_chain, 4)?;
        let c_rep = c_model.check_manifold_and_euler(c_solid)?;
        assert_eq!(c_rep.euler_characteristic, 2);
        assert_eq!(c_rep.genus, 0);
        let expected_c_vol = 16.0 * 30.0;
        assert!((c_rep.volume - expected_c_vol).abs() / expected_c_vol < 1e-10);
        Ok(())
    }

    #[test]
    fn loft_chains_solid_square_to_circle_and_rejects_open_chain() -> Result<(), BrepError> {
        let sq_loop =
            ProfileLoop2d::polygon(&[[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])?;
        let circ_loop = ProfileLoop2d::circle([0.0, 0.0], 2.0)?;

        let sec_bot = PathChain::from_profile_loop(
            &sq_loop,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        )?;
        let sec_top = PathChain::from_profile_loop(
            &circ_loop,
            [0.0, 0.0, 20.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        )?;

        let mut model = BrepModel::new();
        let (solid, history) = loft_chains_solid(
            &mut model,
            &[sec_bot.clone(), sec_top],
            &[],
            EndCondition::Free,
            EndCondition::Free,
        )?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert_eq!(history.faces.len(), 3);
        let props = model.mass_properties(solid, 1.0)?;
        assert!(props.volume > 250.0 && props.volume < 320.0);

        let open_sec = PathChain::new(vec![PathSegment3d::Curve {
            curve: Curve::line([0.0, 0.0, 10.0], [1.0, 0.0, 0.0])?,
            t_range: (0.0, 4.0),
            sense: true,
        }])?;
        let mut bad_model = BrepModel::new();
        assert!(
            loft_chains_solid(
                &mut bad_model,
                &[sec_bot, open_sec],
                &[],
                EndCondition::Free,
                EndCondition::Free,
            )
            .is_err()
        );
        Ok(())
    }
}
