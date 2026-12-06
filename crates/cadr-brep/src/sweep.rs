//! Swept and lofted closed manifold B-Rep solid builders.
//!
//! Sweeps transport a 2D cross-section along a 3D spine using Rotation-Minimizing Frames
//! (double-reflection method, Wang et al. 2008) so frames stay twist-free across inflection
//! points. Lofts connect ordered 3D cross-section polygons with triangulated ruled faces and
//! planar end caps.

use std::collections::BTreeMap;

use cadr_predicates::{ExactPlane, Orientation, orient2d};

use crate::arena::{EdgeId, ShellId, SolidId};
use crate::error::BrepError;
use crate::surface::{
    Curve, Surface, add3, check_finite2, check_finite3, cross3, dot3, norm_sq3, norm3, scale3, sub3,
};
use crate::topology::{BrepModel, Edge, Shell, Solid};

const LEN_TOL: f64 = 1e-12;
const AREA_TOL: f64 = 1e-14;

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

fn double_reflection_step(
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

fn initial_normal(t0: [f64; 3]) -> Result<[f64; 3], BrepError> {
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

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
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

fn newell_normal(pts: &[[f64; 3]]) -> Result<[f64; 3], BrepError> {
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
    use std::f64::consts::TAU;

    use super::{LoftSpec, SweepSpec, compute_rmf_frames, loft_solid, sweep_solid};
    use crate::BrepError;
    use crate::surface::dot3;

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
}
