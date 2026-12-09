//! Exact 2D planar Boolean set operations (`Union`, `Intersection`, `Difference`) on `Profile2d`
//! and `ProfileLoop2d` boundaries (`Line`, `Arc`, `Circle`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::boolean::BooleanOp;
use crate::error::BrepError;
use crate::surface::{cross3, dot3, norm3, sub3};

use super::profile::{
    CLOSURE_TOL, DEGEN_LEN_TOL, MIN_AREA_TOL, Profile2d, ProfileLoop2d, ProfileSegment2d, dist2,
};

const COPLANAR_TOL: f64 = 1e-6;
const SNAP_TOL: f64 = 1e-7;
const INTERSECT_TOL: f64 = 1e-8;
const DEDUP_TOL: f64 = 1e-6;
const TANGENT_TOL: f64 = 1e-8;
const BOUNDARY_TOL: f64 = 1e-9;

/// Computes an exact 2D planar Boolean operation (`Union`, `Intersection`, or `Difference`)
/// between two coplanar [`Profile2d`] regions.
///
/// Supports `Line`, `Arc`, and `Circle` segments; returns [`BrepError::UnsupportedSurface`] if
/// either profile contains a `Nurbs` segment and [`BrepError::BooleanError`] if the profiles
/// are not coplanar within `1e-6`.
pub fn boolean_profiles_2d(
    lhs: &Profile2d,
    rhs: &Profile2d,
    op: BooleanOp,
) -> Result<Vec<Profile2d>, BrepError> {
    ensure_profile_no_nurbs(lhs)?;
    ensure_profile_no_nurbs(rhs)?;

    let lhs_norm = lhs.validate_and_normalize()?;
    let rhs_norm = rhs.validate_and_normalize()?;

    let n_lhs = lhs_norm.plane_normal()?;
    let n_rhs = rhs_norm.plane_normal()?;
    if norm3(cross3(n_lhs, n_rhs)) > COPLANAR_TOL {
        return Err(BrepError::BooleanError(
            "2D profile Boolean requires coplanar profiles with parallel normals".to_string(),
        ));
    }
    let plane_offset = dot3(sub3(rhs_norm.plane_origin, lhs_norm.plane_origin), n_lhs).abs();
    if plane_offset > COPLANAR_TOL {
        return Err(BrepError::BooleanError(format!(
            "2D profile Boolean requires coplanar profiles (plane offset {plane_offset:.3e} > {COPLANAR_TOL:.1e})"
        )));
    }

    let rhs_aligned = project_profile_into_frame(&rhs_norm, &lhs_norm)?;
    boolean_2d_aligned(&lhs_norm, &rhs_aligned, op)
}

/// Computes an exact 2D planar Boolean operation on raw XY-plane outer and hole loops,
/// returning validated [`Profile2d`] regions on the global XY plane.
pub fn boolean_profile_loops_2d(
    lhs_outer: &ProfileLoop2d,
    lhs_holes: &[ProfileLoop2d],
    rhs_outer: &ProfileLoop2d,
    rhs_holes: &[ProfileLoop2d],
    op: BooleanOp,
) -> Result<Vec<Profile2d>, BrepError> {
    ensure_loop_no_nurbs(lhs_outer)?;
    for hole in lhs_holes {
        ensure_loop_no_nurbs(hole)?;
    }
    ensure_loop_no_nurbs(rhs_outer)?;
    for hole in rhs_holes {
        ensure_loop_no_nurbs(hole)?;
    }

    let lhs = Profile2d::xy(lhs_outer.clone(), lhs_holes.to_vec())?;
    let rhs = Profile2d::xy(rhs_outer.clone(), rhs_holes.to_vec())?;
    boolean_profiles_2d(&lhs, &rhs, op)
}

fn ensure_profile_no_nurbs(profile: &Profile2d) -> Result<(), BrepError> {
    ensure_loop_no_nurbs(&profile.outer)?;
    for hole in &profile.holes {
        ensure_loop_no_nurbs(hole)?;
    }
    Ok(())
}

fn ensure_loop_no_nurbs(lp: &ProfileLoop2d) -> Result<(), BrepError> {
    for seg in &lp.segments {
        if matches!(seg, ProfileSegment2d::Nurbs(_)) {
            return Err(BrepError::UnsupportedSurface(
                "ProfileSegment2d::Nurbs is unsupported in 2D profile Booleans".to_string(),
            ));
        }
    }
    Ok(())
}

fn project_profile_into_frame(rhs: &Profile2d, lhs: &Profile2d) -> Result<Profile2d, BrepError> {
    if rhs.plane_origin == lhs.plane_origin && rhs.u_axis == lhs.u_axis && rhs.v_axis == lhs.v_axis
    {
        return Ok(rhs.clone());
    }

    let d_orig = sub3(rhs.plane_origin, lhs.plane_origin);
    let t0 = [dot3(d_orig, lhs.u_axis), dot3(d_orig, lhs.v_axis)];
    let ru_raw = [dot3(rhs.u_axis, lhs.u_axis), dot3(rhs.u_axis, lhs.v_axis)];
    let rv_raw = [dot3(rhs.v_axis, lhs.u_axis), dot3(rhs.v_axis, lhs.v_axis)];
    let det = ru_raw[0] * rv_raw[1] - ru_raw[1] * rv_raw[0];
    let ru_len = ru_raw[0].hypot(ru_raw[1]);
    if !ru_len.is_finite() || ru_len <= DEGEN_LEN_TOL {
        return Err(BrepError::BooleanError(
            "failed to project rhs u_axis onto lhs profile plane".to_string(),
        ));
    }
    let ru = [ru_raw[0] / ru_len, ru_raw[1] / ru_len];
    let reflected = det < 0.0;
    let rv = if reflected {
        [ru[1], -ru[0]]
    } else {
        [-ru[1], ru[0]]
    };
    let phi = ru[1].atan2(ru[0]);

    let map_pt = |p: [f64; 2]| -> [f64; 2] {
        [
            t0[0] + p[0] * ru[0] + p[1] * rv[0],
            t0[1] + p[0] * ru[1] + p[1] * rv[1],
        ]
    };

    let map_loop = |lp: &ProfileLoop2d| -> Result<ProfileLoop2d, BrepError> {
        let mut segs = Vec::with_capacity(lp.segments.len());
        for seg in &lp.segments {
            let mapped = match seg {
                ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
                    start: map_pt(*start),
                    end: map_pt(*end),
                },
                ProfileSegment2d::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                } => {
                    if reflected {
                        ProfileSegment2d::Arc {
                            center: map_pt(*center),
                            radius: *radius,
                            start_angle: phi - *start_angle,
                            sweep: -*sweep,
                        }
                    } else {
                        ProfileSegment2d::Arc {
                            center: map_pt(*center),
                            radius: *radius,
                            start_angle: *start_angle + phi,
                            sweep: *sweep,
                        }
                    }
                }
                ProfileSegment2d::Circle {
                    center,
                    radius,
                    ccw,
                } => ProfileSegment2d::Circle {
                    center: map_pt(*center),
                    radius: *radius,
                    ccw: if reflected { !*ccw } else { *ccw },
                },
                ProfileSegment2d::Nurbs(_) => {
                    return Err(BrepError::UnsupportedSurface(
                        "ProfileSegment2d::Nurbs is unsupported in 2D profile Booleans".to_string(),
                    ));
                }
            };
            segs.push(mapped);
        }
        ProfileLoop2d::new(segs, lp.segment_ids.clone())
    };

    let outer = map_loop(&rhs.outer)?;
    let mut holes = Vec::with_capacity(rhs.holes.len());
    for hole in &rhs.holes {
        holes.push(map_loop(hole)?);
    }
    Profile2d::new(lhs.plane_origin, lhs.u_axis, lhs.v_axis, outer, holes)
}

#[derive(Debug, Clone, Copy)]
enum Geom2d {
    Line {
        start: [f64; 2],
        end: [f64; 2],
    },
    Arc {
        center: [f64; 2],
        radius: f64,
        start_angle: f64,
        sweep: f64,
    },
}

impl Geom2d {
    #[inline]
    fn eval(self, t: f64) -> [f64; 2] {
        match self {
            Self::Line { start, end } => [
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
            ],
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let (s, c) = (start_angle + t * sweep).sin_cos();
                [center[0] + radius * c, center[1] + radius * s]
            }
        }
    }

    #[inline]
    fn start_pt(self) -> [f64; 2] {
        self.eval(0.0)
    }

    #[inline]
    fn end_pt(self) -> [f64; 2] {
        self.eval(1.0)
    }

    #[inline]
    fn length(self) -> f64 {
        match self {
            Self::Line { start, end } => dist2(start, end),
            Self::Arc { radius, sweep, .. } => radius * sweep.abs(),
        }
    }

    #[inline]
    fn reversed(self) -> Self {
        match self {
            Self::Line { start, end } => Self::Line {
                start: end,
                end: start,
            },
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => Self::Arc {
                center,
                radius,
                start_angle: start_angle + sweep,
                sweep: -sweep,
            },
        }
    }

    #[inline]
    fn subsegment(self, ta: f64, tb: f64) -> Self {
        match self {
            Self::Line { .. } => Self::Line {
                start: self.eval(ta),
                end: self.eval(tb),
            },
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => Self::Arc {
                center,
                radius,
                start_angle: start_angle + ta * sweep,
                sweep: (tb - ta) * sweep,
            },
        }
    }

    #[inline]
    fn outgoing_tangent_at_start(self) -> [f64; 2] {
        match self {
            Self::Line { start, end } => {
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let len = dx.hypot(dy).max(1e-18);
                [dx / len, dy / len]
            }
            Self::Arc {
                start_angle, sweep, ..
            } => {
                let (s, c) = start_angle.sin_cos();
                if sweep >= 0.0 { [-s, c] } else { [s, -c] }
            }
        }
    }

    #[inline]
    fn outgoing_curvature_at_start(self) -> f64 {
        match self {
            Self::Line { .. } => 0.0,
            Self::Arc { radius, sweep, .. } => {
                if sweep >= 0.0 {
                    1.0 / radius
                } else {
                    -1.0 / radius
                }
            }
        }
    }

    fn bbox(self) -> ([f64; 2], [f64; 2]) {
        let p0 = self.start_pt();
        let p1 = self.end_pt();
        let mut min_pt = [p0[0].min(p1[0]), p0[1].min(p1[1])];
        let mut max_pt = [p0[0].max(p1[0]), p0[1].max(p1[1])];
        if let Self::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } = self
        {
            for ang in [0.0, FRAC_PI_2, PI, -FRAC_PI_2] {
                if angle_strictly_inside_arc(ang, start_angle, sweep) {
                    let (s, c) = ang.sin_cos();
                    let px = center[0] + radius * c;
                    let py = center[1] + radius * s;
                    min_pt[0] = min_pt[0].min(px);
                    min_pt[1] = min_pt[1].min(py);
                    max_pt[0] = max_pt[0].max(px);
                    max_pt[1] = max_pt[1].max(py);
                }
            }
        }
        (min_pt, max_pt)
    }

    fn signed_area_contribution(self, anchor: [f64; 2]) -> f64 {
        match self {
            Self::Line { start, end } => {
                let ax = start[0] - anchor[0];
                let ay = start[1] - anchor[1];
                let bx = end[0] - anchor[0];
                let by = end[1] - anchor[1];
                0.5 * (ax * by - ay * bx)
            }
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let cx = center[0] - anchor[0];
                let cy = center[1] - anchor[1];
                let a = start_angle;
                let b = a + sweep;
                0.5 * (radius * radius * sweep
                    + radius * (cx * (b.sin() - a.sin()) - cy * (b.cos() - a.cos())))
            }
        }
    }

    #[inline]
    fn to_profile_segment(self) -> ProfileSegment2d {
        match self {
            Self::Line { start, end } => ProfileSegment2d::Line { start, end },
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
        }
    }
}

fn decompose_profile_geoms(profile: &Profile2d, out: &mut Vec<Geom2d>) -> Result<(), BrepError> {
    decompose_loop_geoms(&profile.outer, out)?;
    for hole in &profile.holes {
        decompose_loop_geoms(hole, out)?;
    }
    Ok(())
}

fn decompose_loop_geoms(lp: &ProfileLoop2d, out: &mut Vec<Geom2d>) -> Result<(), BrepError> {
    for seg in &lp.segments {
        match *seg {
            ProfileSegment2d::Line { start, end } => {
                out.push(Geom2d::Line { start, end });
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                if sweep.abs() > PI + 1e-9 {
                    let half = 0.5 * sweep;
                    out.push(Geom2d::Arc {
                        center,
                        radius,
                        start_angle,
                        sweep: half,
                    });
                    out.push(Geom2d::Arc {
                        center,
                        radius,
                        start_angle: start_angle + half,
                        sweep: half,
                    });
                } else {
                    out.push(Geom2d::Arc {
                        center,
                        radius,
                        start_angle,
                        sweep,
                    });
                }
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                let half = if ccw { PI } else { -PI };
                out.push(Geom2d::Arc {
                    center,
                    radius,
                    start_angle: 0.0,
                    sweep: half,
                });
                out.push(Geom2d::Arc {
                    center,
                    radius,
                    start_angle: half,
                    sweep: half,
                });
            }
            ProfileSegment2d::Nurbs(_) => {
                return Err(BrepError::UnsupportedSurface(
                    "ProfileSegment2d::Nurbs is unsupported in 2D profile Booleans".to_string(),
                ));
            }
        }
    }
    Ok(())
}

fn boolean_2d_aligned(
    lhs: &Profile2d,
    rhs: &Profile2d,
    op: BooleanOp,
) -> Result<Vec<Profile2d>, BrepError> {
    let mut raw_geoms = Vec::new();
    decompose_profile_geoms(lhs, &mut raw_geoms)?;
    decompose_profile_geoms(rhs, &mut raw_geoms)?;

    let split_geoms = split_all_geoms(&raw_geoms);
    let mut active_edges = snap_and_dedup_edges(&split_geoms);

    loop {
        active_edges = prune_degree_one_edges(active_edges);
        if active_edges.is_empty() {
            return Ok(Vec::new());
        }

        let dcel = build_planar_dcel(&active_edges)?;
        if !dcel.bridges.is_empty() {
            let bridge_set: BTreeSet<usize> = dcel.bridges.into_iter().collect();
            active_edges = active_edges
                .into_iter()
                .enumerate()
                .filter_map(|(idx, edge)| (!bridge_set.contains(&idx)).then_some(edge))
                .collect();
            continue;
        }

        let bounded_faces = extract_bounded_faces(&active_edges, &dcel)?;
        let mut active_hes = BTreeSet::new();

        for face in &bounded_faces {
            let in_lhs =
                point_in_profile_exact(face.sample_pt, lhs, BOUNDARY_TOL)? == PointClass2::Inside;
            let in_rhs =
                point_in_profile_exact(face.sample_pt, rhs, BOUNDARY_TOL)? == PointClass2::Inside;
            let selected = match op {
                BooleanOp::Union => in_lhs || in_rhs,
                BooleanOp::Intersection => in_lhs && in_rhs,
                BooleanOp::Difference => in_lhs && !in_rhs,
            };
            if selected {
                for &he in &face.outer_hes {
                    active_hes.insert(he);
                }
                for hole_hes in &face.hole_hes {
                    for &he in hole_hes {
                        active_hes.insert(he);
                    }
                }
            }
        }

        // Cancel shared internal twin half-edges between adjacent selected faces.
        let boundary_hes: BTreeSet<usize> = active_hes
            .iter()
            .copied()
            .filter(|&he| !active_hes.contains(&(he ^ 1)))
            .collect();

        if boundary_hes.is_empty() {
            return Ok(Vec::new());
        }

        let raw_loops = trace_boundary_loops(&active_edges, &dcel, &boundary_hes)?;
        return assemble_profiles(lhs, &raw_loops);
    }
}

fn split_all_geoms(geoms: &[Geom2d]) -> Vec<Geom2d> {
    let m = geoms.len();
    let bboxes: Vec<([f64; 2], [f64; 2])> = geoms.iter().map(|g| g.bbox()).collect();
    let mut splits: Vec<Vec<f64>> = vec![Vec::new(); m];

    for i in 0..m {
        let (amin, amax) = bboxes[i];
        for j in (i + 1)..m {
            let (bmin, bmax) = bboxes[j];
            if amax[0] + SNAP_TOL < bmin[0]
                || bmax[0] + SNAP_TOL < amin[0]
                || amax[1] + SNAP_TOL < bmin[1]
                || bmax[1] + SNAP_TOL < amin[1]
            {
                continue;
            }
            let (left, right) = splits.split_at_mut(j);
            intersect_geom_pair(geoms[i], geoms[j], &mut left[i], &mut right[0]);
        }
    }

    let mut out = Vec::with_capacity(m);
    for (&geom, seg_splits) in geoms.iter().zip(splits) {
        let total_len = geom.length();
        if total_len <= SNAP_TOL {
            continue;
        }
        let end_param_tol = (SNAP_TOL / total_len).min(0.25);
        let mut ts = Vec::with_capacity(seg_splits.len() + 2);
        ts.push(0.0_f64);
        for t in seg_splits {
            if t > end_param_tol && t < 1.0 - end_param_tol {
                ts.push(t);
            }
        }
        ts.push(1.0_f64);
        ts.sort_by(f64::total_cmp);

        let mut dedup_ts = Vec::with_capacity(ts.len());
        dedup_ts.push(0.0_f64);
        for t in ts {
            if let Some(&prev) = dedup_ts.last()
                && (t - prev) * total_len > SNAP_TOL
                && (1.0 - t) * total_len > SNAP_TOL
            {
                dedup_ts.push(t);
            }
        }
        dedup_ts.push(1.0_f64);

        for w in dedup_ts.windows(2) {
            let sub = geom.subsegment(w[0], w[1]);
            if sub.length() > DEGEN_LEN_TOL {
                out.push(sub);
            }
        }
    }
    out
}

fn intersect_geom_pair(a: Geom2d, b: Geom2d, splits_a: &mut Vec<f64>, splits_b: &mut Vec<f64>) {
    match (a, b) {
        (Geom2d::Line { start: a0, end: a1 }, Geom2d::Line { start: b0, end: b1 }) => {
            intersect_line_line_2d(a0, a1, b0, b1, splits_a, splits_b)
        }
        (
            Geom2d::Line { start, end },
            Geom2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
        ) => intersect_line_arc_2d(
            start,
            end,
            (center, radius, start_angle, sweep),
            splits_a,
            splits_b,
        ),
        (
            Geom2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
            Geom2d::Line { start, end },
        ) => intersect_line_arc_2d(
            start,
            end,
            (center, radius, start_angle, sweep),
            splits_b,
            splits_a,
        ),
        (
            Geom2d::Arc {
                center: c1,
                radius: r1,
                start_angle: sa1,
                sweep: sw1,
            },
            Geom2d::Arc {
                center: c2,
                radius: r2,
                start_angle: sa2,
                sweep: sw2,
            },
        ) => intersect_arc_arc_2d((c1, r1, sa1, sw1), (c2, r2, sa2, sw2), splits_a, splits_b),
    }

    for p in [a.start_pt(), a.end_pt()] {
        if let Some(tb) = project_point_to_geom(p, b, SNAP_TOL) {
            splits_b.push(tb);
        }
    }
    for q in [b.start_pt(), b.end_pt()] {
        if let Some(ta) = project_point_to_geom(q, a, SNAP_TOL) {
            splits_a.push(ta);
        }
    }
}

fn intersect_line_line_2d(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
    splits_a: &mut Vec<f64>,
    splits_b: &mut Vec<f64>,
) {
    let da = [a1[0] - a0[0], a1[1] - a0[1]];
    let db = [b1[0] - b0[0], b1[1] - b0[1]];
    let la = da[0].hypot(da[1]);
    let lb = db[0].hypot(db[1]);
    if la <= DEGEN_LEN_TOL || lb <= DEGEN_LEN_TOL {
        return;
    }

    let det = da[0] * db[1] - da[1] * db[0];
    let eps_s = INTERSECT_TOL / la;
    let eps_t = INTERSECT_TOL / lb;

    if det.abs() > 1e-12 * la * lb {
        let dp = [b0[0] - a0[0], b0[1] - a0[1]];
        let s = (dp[0] * db[1] - dp[1] * db[0]) / det;
        let t = (dp[0] * da[1] - dp[1] * da[0]) / det;
        if (-eps_s..=1.0 + eps_s).contains(&s) && (-eps_t..=1.0 + eps_t).contains(&t) {
            let sc = s.clamp(0.0, 1.0);
            let tc = t.clamp(0.0, 1.0);
            let pa = [a0[0] + sc * da[0], a0[1] + sc * da[1]];
            let pb = [b0[0] + tc * db[0], b0[1] + tc * db[1]];
            if dist2(pa, pb) <= SNAP_TOL {
                splits_a.push(sc);
                splits_b.push(tc);
            }
        }
        return;
    }

    let perp = ((b0[0] - a0[0]) * da[1] - (b0[1] - a0[1]) * da[0]).abs() / la;
    if perp > SNAP_TOL {
        return;
    }

    let la2 = da[0] * da[0] + da[1] * da[1];
    let lb2 = db[0] * db[0] + db[1] * db[1];
    for p in [b0, b1] {
        let s = ((p[0] - a0[0]) * da[0] + (p[1] - a0[1]) * da[1]) / la2;
        if (-eps_s..=1.0 + eps_s).contains(&s) {
            splits_a.push(s.clamp(0.0, 1.0));
        }
    }
    for p in [a0, a1] {
        let t = ((p[0] - b0[0]) * db[0] + (p[1] - b0[1]) * db[1]) / lb2;
        if (-eps_t..=1.0 + eps_t).contains(&t) {
            splits_b.push(t.clamp(0.0, 1.0));
        }
    }
}

fn intersect_line_arc_2d(
    a0: [f64; 2],
    a1: [f64; 2],
    arc: ArcSpec,
    splits_line: &mut Vec<f64>,
    splits_arc: &mut Vec<f64>,
) {
    let (center, radius, start_angle, sweep) = arc;
    let da = [a1[0] - a0[0], a1[1] - a0[1]];
    let aa = da[0] * da[0] + da[1] * da[1];
    if aa <= DEGEN_LEN_TOL * DEGEN_LEN_TOL {
        return;
    }
    let la = aa.sqrt();
    let mx = a0[0] - center[0];
    let my = a0[1] - center[1];
    let b_half = mx * da[0] + my * da[1];
    let c = mx * mx + my * my - radius * radius;
    let disc = b_half * b_half - aa * c;

    let mut roots = [0.0_f64; 2];
    let mut n_roots = 0usize;
    if disc >= 0.0 {
        let sd = disc.sqrt();
        roots[0] = (-b_half - sd) / aa;
        n_roots = 1;
        if sd > 1e-12 * aa {
            roots[1] = (-b_half + sd) / aa;
            n_roots = 2;
        }
    } else {
        let s_closest = -b_half / aa;
        let q = [a0[0] + s_closest * da[0], a0[1] + s_closest * da[1]];
        if (dist2(q, center) - radius).abs() <= INTERSECT_TOL {
            roots[0] = s_closest;
            n_roots = 1;
        }
    }

    let eps_s = INTERSECT_TOL / la;
    for &s in &roots[..n_roots] {
        if !(-eps_s..=1.0 + eps_s).contains(&s) {
            continue;
        }
        let sc = s.clamp(0.0, 1.0);
        let p = [a0[0] + sc * da[0], a0[1] + sc * da[1]];
        if let Some(ta) = angle_to_arc_param(p, center, radius, start_angle, sweep, SNAP_TOL) {
            splits_line.push(sc);
            splits_arc.push(ta);
        }
    }
}

type ArcSpec = ([f64; 2], f64, f64, f64);

fn intersect_arc_arc_2d(
    arc1: ArcSpec,
    arc2: ArcSpec,
    splits_a: &mut Vec<f64>,
    splits_b: &mut Vec<f64>,
) {
    let (c1, r1, sa1, sw1) = arc1;
    let (c2, r2, sa2, sw2) = arc2;
    let dx = c2[0] - c1[0];
    let dy = c2[1] - c1[1];
    let d = dx.hypot(dy);

    if d <= INTERSECT_TOL {
        if (r1 - r2).abs() <= SNAP_TOL {
            let g1 = Geom2d::Arc {
                center: c1,
                radius: r1,
                start_angle: sa1,
                sweep: sw1,
            };
            let g2 = Geom2d::Arc {
                center: c2,
                radius: r2,
                start_angle: sa2,
                sweep: sw2,
            };
            for p in [g1.start_pt(), g1.end_pt()] {
                if let Some(t2) = angle_to_arc_param(p, c2, r2, sa2, sw2, SNAP_TOL) {
                    splits_b.push(t2);
                }
            }
            for p in [g2.start_pt(), g2.end_pt()] {
                if let Some(t1) = angle_to_arc_param(p, c1, r1, sa1, sw1, SNAP_TOL) {
                    splits_a.push(t1);
                }
            }
        }
        return;
    }

    if d > r1 + r2 + SNAP_TOL || d < (r1 - r2).abs() - SNAP_TOL {
        return;
    }

    let ux = dx / d;
    let uy = dy / d;
    let x = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
    let h_sq = r1 * r1 - x * x;

    let (pts, n_pts) = if h_sq < 0.0 {
        let tan_ext = (d - (r1 + r2)).abs() <= SNAP_TOL;
        let tan_int = (d - (r1 - r2).abs()).abs() <= SNAP_TOL;
        if !tan_ext && !tan_int {
            return;
        }
        let xc = x.clamp(-r1, r1);
        ([[c1[0] + xc * ux, c1[1] + xc * uy], [0.0; 2]], 1usize)
    } else {
        let h = h_sq.sqrt();
        let base = [c1[0] + x * ux, c1[1] + x * uy];
        if h <= INTERSECT_TOL {
            ([base, [0.0; 2]], 1usize)
        } else {
            (
                [
                    [base[0] - h * uy, base[1] + h * ux],
                    [base[0] + h * uy, base[1] - h * ux],
                ],
                2usize,
            )
        }
    };

    for &p in &pts[..n_pts] {
        if let (Some(t1), Some(t2)) = (
            angle_to_arc_param(p, c1, r1, sa1, sw1, SNAP_TOL),
            angle_to_arc_param(p, c2, r2, sa2, sw2, SNAP_TOL),
        ) {
            splits_a.push(t1);
            splits_b.push(t2);
        }
    }
}

fn project_point_to_geom(pt: [f64; 2], geom: Geom2d, tol: f64) -> Option<f64> {
    match geom {
        Geom2d::Line { start, end } => {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let len2 = dx * dx + dy * dy;
            if len2 <= DEGEN_LEN_TOL * DEGEN_LEN_TOL {
                return None;
            }
            let t = (((pt[0] - start[0]) * dx + (pt[1] - start[1]) * dy) / len2).clamp(0.0, 1.0);
            let q = [start[0] + t * dx, start[1] + t * dy];
            (dist2(pt, q) <= tol).then_some(t)
        }
        Geom2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => angle_to_arc_param(pt, center, radius, start_angle, sweep, tol),
    }
}

fn angle_to_arc_param(
    pt: [f64; 2],
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
    tol: f64,
) -> Option<f64> {
    if (dist2(pt, center) - radius).abs() > tol {
        return None;
    }
    let abs_sweep = sweep.abs();
    if abs_sweep <= DEGEN_LEN_TOL {
        return None;
    }
    let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
    let eps_ang = tol / radius.max(1e-12);
    let delta = arc_angle_delta(ang, start_angle, sweep);
    if delta <= abs_sweep + eps_ang {
        Some((delta / abs_sweep).clamp(0.0, 1.0))
    } else if TAU - delta <= eps_ang {
        Some(0.0)
    } else {
        None
    }
}

#[inline]
fn arc_angle_delta(ang: f64, start_angle: f64, sweep: f64) -> f64 {
    if sweep >= 0.0 {
        (ang - start_angle).rem_euclid(TAU)
    } else {
        (start_angle - ang).rem_euclid(TAU)
    }
}

#[inline]
fn angle_strictly_inside_arc(ang: f64, start_angle: f64, sweep: f64) -> bool {
    let delta = arc_angle_delta(ang, start_angle, sweep);
    delta > 1e-11 && delta < sweep.abs() - 1e-11
}

struct SnapVertexTable {
    pts: Vec<[f64; 2]>,
    tol: f64,
}

impl SnapVertexTable {
    fn new(tol: f64) -> Self {
        Self {
            pts: Vec::new(),
            tol,
        }
    }

    fn get_or_insert(&mut self, p: [f64; 2]) -> usize {
        let mut best: Option<(usize, f64)> = None;
        for (idx, &q) in self.pts.iter().enumerate() {
            let d = dist2(p, q);
            if d <= self.tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((idx, d));
            }
        }
        if let Some((idx, _)) = best {
            return idx;
        }
        let idx = self.pts.len();
        self.pts.push(p);
        idx
    }
}

#[derive(Debug, Clone, Copy)]
struct GraphEdge {
    u: usize,
    v: usize,
    geom: Geom2d,
}

fn snap_and_dedup_edges(geoms: &[Geom2d]) -> Vec<GraphEdge> {
    let mut vtable = SnapVertexTable::new(SNAP_TOL);
    let mut edges: Vec<GraphEdge> = Vec::with_capacity(geoms.len());

    for &geom in geoms {
        let u = vtable.get_or_insert(geom.start_pt());
        let v = vtable.get_or_insert(geom.end_pt());
        if u == v {
            continue;
        }
        let snapped = match geom {
            Geom2d::Line { .. } => Geom2d::Line {
                start: vtable.pts[u],
                end: vtable.pts[v],
            },
            Geom2d::Arc { .. } => geom,
        };
        if !edges.iter().any(|ex| edges_coincide(*ex, u, v, snapped)) {
            edges.push(GraphEdge {
                u,
                v,
                geom: snapped,
            });
        }
    }

    edges
}

fn edges_coincide(ex: GraphEdge, u: usize, v: usize, cand: Geom2d) -> bool {
    let same_pair = (ex.u == u && ex.v == v) || (ex.u == v && ex.v == u);
    if !same_pair {
        return false;
    }
    match (ex.geom, cand) {
        (Geom2d::Line { .. }, Geom2d::Line { .. }) => true,
        (
            Geom2d::Arc {
                center: c1,
                radius: r1,
                ..
            },
            Geom2d::Arc {
                center: c2,
                radius: r2,
                ..
            },
        ) => {
            dist2(c1, c2) <= DEDUP_TOL
                && (r1 - r2).abs() <= DEDUP_TOL
                && dist2(ex.geom.eval(0.5), cand.eval(0.5)) <= DEDUP_TOL
        }
        _ => false,
    }
}

fn prune_degree_one_edges(mut edges: Vec<GraphEdge>) -> Vec<GraphEdge> {
    let max_v = edges.iter().flat_map(|e| [e.u, e.v]).max().unwrap_or(0);
    let mut deg = vec![0usize; max_v + 1];
    loop {
        deg.fill(0);
        for e in &edges {
            deg[e.u] += 1;
            deg[e.v] += 1;
        }
        let before = edges.len();
        edges.retain(|e| deg[e.u] >= 2 && deg[e.v] >= 2);
        if edges.len() == before {
            return edges;
        }
    }
}

struct HalfEdgeSortItem {
    he: usize,
    rel_ang: f64,
    kappa: f64,
}

struct PlanarDcel {
    adj: Vec<Vec<usize>>,
    pos_in_adj: Vec<usize>,
    cycles: Vec<Vec<usize>>,
    bridges: Vec<usize>,
}

fn build_planar_dcel(edges: &[GraphEdge]) -> Result<PlanarDcel, BrepError> {
    let num_verts = edges
        .iter()
        .flat_map(|e| [e.u, e.v])
        .max()
        .map_or(0, |m| m + 1);
    let num_he = edges.len() * 2;
    let mut he_dest = vec![0usize; num_he];
    let mut he_geom = Vec::with_capacity(num_he);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_verts];

    for (eid, edge) in edges.iter().enumerate() {
        let h0 = 2 * eid;
        let h1 = 2 * eid + 1;
        he_dest[h0] = edge.v;
        he_dest[h1] = edge.u;
        he_geom.push(edge.geom);
        he_geom.push(edge.geom.reversed());
        adj[edge.u].push(h0);
        adj[edge.v].push(h1);
    }

    let mut pos_in_adj = vec![0usize; num_he];
    for list in &mut adj {
        if list.len() > 1 {
            sort_outgoing_half_edges(list, &he_geom);
        }
        for (pos, &he) in list.iter().enumerate() {
            pos_in_adj[he] = pos;
        }
    }

    let mut next_he = vec![0usize; num_he];
    for (he, &v) in he_dest.iter().enumerate() {
        let twin = he ^ 1;
        let deg = adj[v].len();
        if deg == 0 {
            return Err(BrepError::BooleanError(
                "isolated vertex in 2D planar Boolean DCEL".to_string(),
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
            cyc.push(cur);
            cur = next_he[cur];
            if cur == start {
                break;
            }
        }
        if cur != start {
            return Err(BrepError::BooleanError(
                "non-closing half-edge cycle in 2D planar Boolean DCEL".to_string(),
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

    Ok(PlanarDcel {
        adj,
        pos_in_adj,
        cycles,
        bridges,
    })
}

fn sort_outgoing_half_edges(list: &mut [usize], he_geom: &[Geom2d]) {
    let mut raw_angs: Vec<f64> = list
        .iter()
        .map(|&he| {
            let t = he_geom[he].outgoing_tangent_at_start();
            t[1].atan2(t[0]).rem_euclid(TAU)
        })
        .collect();
    raw_angs.sort_by(f64::total_cmp);

    let m = raw_angs.len();
    let mut best_gap = -1.0_f64;
    let mut cut_angle = 0.0_f64;
    for (k, &a) in raw_angs.iter().enumerate() {
        let b = if k + 1 < m {
            raw_angs[k + 1]
        } else {
            raw_angs[0] + TAU
        };
        let gap = b - a;
        if gap > best_gap {
            best_gap = gap;
            cut_angle = (a + 0.5 * gap).rem_euclid(TAU);
        }
    }

    let mut items: Vec<HalfEdgeSortItem> = list
        .iter()
        .map(|&he| {
            let g = he_geom[he];
            let t = g.outgoing_tangent_at_start();
            let ang = t[1].atan2(t[0]).rem_euclid(TAU);
            HalfEdgeSortItem {
                he,
                rel_ang: (ang - cut_angle).rem_euclid(TAU),
                kappa: g.outgoing_curvature_at_start(),
            }
        })
        .collect();

    items.sort_by(|a, b| {
        a.rel_ang
            .total_cmp(&b.rel_ang)
            .then_with(|| a.he.cmp(&b.he))
    });

    let mut start = 0usize;
    while start < items.len() {
        let anchor_ang = items[start].rel_ang;
        let mut end = start + 1;
        while end < items.len() && (items[end].rel_ang - anchor_ang) <= TANGENT_TOL {
            end += 1;
        }
        if end - start > 1 {
            items[start..end].sort_by(|a, b| cmp_tangent_cluster(a, b, he_geom));
        }
        start = end;
    }

    for (dst, item) in list.iter_mut().zip(items) {
        *dst = item.he;
    }
}

fn cmp_tangent_cluster(a: &HalfEdgeSortItem, b: &HalfEdgeSortItem, he_geom: &[Geom2d]) -> Ordering {
    let k_diff = (a.kappa - b.kappa).abs();
    if k_diff > 1e-12 {
        return a.kappa.total_cmp(&b.kappa);
    }
    a.rel_ang
        .total_cmp(&b.rel_ang)
        .then_with(|| {
            let ga = he_geom[a.he];
            let gb = he_geom[b.he];
            let pa = ga.start_pt();
            let ma = ga.eval(0.5);
            let mb = gb.eval(0.5);
            let va = [ma[0] - pa[0], ma[1] - pa[1]];
            let vb = [mb[0] - pa[0], mb[1] - pa[1]];
            let cross = va[0] * vb[1] - va[1] * vb[0];
            if cross > 0.0 {
                Ordering::Less
            } else if cross < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .then_with(|| a.he.cmp(&b.he))
}

#[inline]
fn half_edge_geom(edges: &[GraphEdge], he: usize) -> Geom2d {
    let g = edges[he / 2].geom;
    if (he & 1) == 0 { g } else { g.reversed() }
}

fn cycle_geoms(edges: &[GraphEdge], hes: &[usize]) -> Vec<Geom2d> {
    hes.iter().map(|&he| half_edge_geom(edges, he)).collect()
}

fn cycle_signed_area(geoms: &[Geom2d]) -> f64 {
    let Some(first) = geoms.first() else {
        return 0.0;
    };
    let anchor = first.start_pt();
    geoms
        .iter()
        .map(|g| g.signed_area_contribution(anchor))
        .sum()
}

struct BoundedFace {
    outer_hes: Vec<usize>,
    hole_hes: Vec<Vec<usize>>,
    sample_pt: [f64; 2],
}

fn extract_bounded_faces(
    edges: &[GraphEdge],
    dcel: &PlanarDcel,
) -> Result<Vec<BoundedFace>, BrepError> {
    struct CycleRecord {
        hes: Vec<usize>,
        geoms: Vec<Geom2d>,
        area: f64,
    }

    let mut ccw_cycles: Vec<CycleRecord> = Vec::new();
    let mut cw_cycles: Vec<CycleRecord> = Vec::new();

    for cyc in &dcel.cycles {
        let geoms = cycle_geoms(edges, cyc);
        let area = cycle_signed_area(&geoms);
        if area.abs() <= MIN_AREA_TOL {
            continue;
        }
        if area > 0.0 {
            ccw_cycles.push(CycleRecord {
                hes: cyc.clone(),
                geoms,
                area,
            });
        } else {
            cw_cycles.push(CycleRecord {
                hes: cyc.clone(),
                geoms,
                area: -area,
            });
        }
    }

    let mut holes_for: Vec<Vec<Vec<usize>>> = vec![Vec::new(); ccw_cycles.len()];
    let mut hole_geoms_for: Vec<Vec<Vec<Geom2d>>> = vec![Vec::new(); ccw_cycles.len()];

    for cw in cw_cycles {
        let Some(probe) = longest_segment_midpoint(&cw.geoms) else {
            continue;
        };
        let mut best_parent: Option<(usize, f64)> = None;
        for (idx, ccw) in ccw_cycles.iter().enumerate() {
            if ccw.area <= cw.area + MIN_AREA_TOL {
                continue;
            }
            if point_in_geom_loop_exact(probe, &ccw.geoms, BOUNDARY_TOL) == PointClass2::Inside
                && best_parent.is_none_or(|(_, best_area)| ccw.area < best_area)
            {
                best_parent = Some((idx, ccw.area));
            }
        }
        if let Some((parent_idx, _)) = best_parent {
            holes_for[parent_idx].push(cw.hes);
            hole_geoms_for[parent_idx].push(cw.geoms);
        }
    }

    let mut faces = Vec::with_capacity(ccw_cycles.len());
    for (idx, ccw) in ccw_cycles.into_iter().enumerate() {
        let hole_geoms = &hole_geoms_for[idx];
        let Some(sample_pt) = find_interior_sample_point(&ccw.geoms, hole_geoms) else {
            return Err(BrepError::BooleanError(
                "failed to find interior sample point in bounded arrangement face".to_string(),
            ));
        };
        faces.push(BoundedFace {
            outer_hes: ccw.hes,
            hole_hes: std::mem::take(&mut holes_for[idx]),
            sample_pt,
        });
    }

    Ok(faces)
}

fn longest_segment_midpoint(geoms: &[Geom2d]) -> Option<[f64; 2]> {
    geoms
        .iter()
        .copied()
        .max_by(|a, b| a.length().total_cmp(&b.length()))
        .map(|g| g.eval(0.5))
}

fn find_interior_sample_point(outer: &[Geom2d], holes: &[Vec<Geom2d>]) -> Option<[f64; 2]> {
    let mut crit_y = Vec::new();
    for ring in std::iter::once(outer).chain(holes.iter().map(Vec::as_slice)) {
        for &g in ring {
            let p0 = g.start_pt();
            let p1 = g.end_pt();
            crit_y.push(p0[1]);
            crit_y.push(p1[1]);
            if let Geom2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } = g
            {
                if angle_strictly_inside_arc(FRAC_PI_2, start_angle, sweep) {
                    crit_y.push(center[1] + radius);
                }
                if angle_strictly_inside_arc(-FRAC_PI_2, start_angle, sweep) {
                    crit_y.push(center[1] - radius);
                }
            }
        }
    }

    crit_y.sort_by(f64::total_cmp);
    crit_y.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);
    if crit_y.len() < 2 {
        return None;
    }

    let mut scan_ys = Vec::new();
    for w in crit_y.windows(2) {
        let dy = w[1] - w[0];
        if dy <= 1e-12 {
            continue;
        }
        for frac in [0.25, 0.5, 0.75] {
            scan_ys.push(w[0] + frac * dy);
        }
    }

    let mut best_pt: Option<[f64; 2]> = None;
    let mut best_clearance = -1.0_f64;
    let mut xs = Vec::new();

    for y in scan_ys {
        xs.clear();
        scanline_crossings_geoms(outer, y, &mut xs);
        for hole in holes {
            scanline_crossings_geoms(hole, y, &mut xs);
        }
        xs.sort_by(f64::total_cmp);

        for &[x0, x1] in xs.as_chunks::<2>().0 {
            if x1 - x0 <= 1e-12 {
                continue;
            }
            let cand = [0.5 * (x0 + x1), y];
            if point_in_geom_face_exact(cand, outer, holes, 1e-12) != PointClass2::Inside {
                continue;
            }
            let clearance = min_dist_to_geom_face(cand, outer, holes);
            if clearance > best_clearance {
                best_clearance = clearance;
                best_pt = Some(cand);
            }
        }
    }

    best_pt
}

fn scanline_crossings_geoms(geoms: &[Geom2d], y: f64, xs: &mut Vec<f64>) {
    for &g in geoms {
        match g {
            Geom2d::Line { start, end } => {
                if (start[1] < y && end[1] > y) || (end[1] < y && start[1] > y) {
                    let t = (y - start[1]) / (end[1] - start[1]);
                    xs.push(start[0] + t * (end[0] - start[0]));
                }
            }
            Geom2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let dy = y - center[1];
                if dy.abs() >= radius {
                    continue;
                }
                let dx = (radius * radius - dy * dy).sqrt();
                for x in [center[0] - dx, center[0] + dx] {
                    let ang = dy.atan2(x - center[0]);
                    if angle_strictly_inside_arc(ang, start_angle, sweep) {
                        xs.push(x);
                    }
                }
            }
        }
    }
}

fn min_dist_to_geom_face(pt: [f64; 2], outer: &[Geom2d], holes: &[Vec<Geom2d>]) -> f64 {
    let mut best = f64::INFINITY;
    for ring in std::iter::once(outer).chain(holes.iter().map(Vec::as_slice)) {
        for &g in ring {
            best = best.min(point_to_geom_dist(pt, g));
        }
    }
    best
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointClass2 {
    Outside,
    Boundary,
    Inside,
}

fn point_in_profile_exact(
    pt: [f64; 2],
    profile: &Profile2d,
    tol: f64,
) -> Result<PointClass2, BrepError> {
    match point_in_profile_loop_exact(pt, &profile.outer, tol)? {
        PointClass2::Outside => return Ok(PointClass2::Outside),
        PointClass2::Boundary => return Ok(PointClass2::Boundary),
        PointClass2::Inside => {}
    }
    for hole in &profile.holes {
        match point_in_profile_loop_exact(pt, hole, tol)? {
            PointClass2::Inside => return Ok(PointClass2::Outside),
            PointClass2::Boundary => return Ok(PointClass2::Boundary),
            PointClass2::Outside => {}
        }
    }
    Ok(PointClass2::Inside)
}

fn point_in_profile_loop_exact(
    pt: [f64; 2],
    lp: &ProfileLoop2d,
    tol: f64,
) -> Result<PointClass2, BrepError> {
    if let [ProfileSegment2d::Circle { center, radius, .. }] = lp.segments.as_slice() {
        let d = dist2(pt, *center);
        if (d - *radius).abs() <= tol {
            return Ok(PointClass2::Boundary);
        }
        return Ok(if d < *radius {
            PointClass2::Inside
        } else {
            PointClass2::Outside
        });
    }

    let mut geoms = Vec::with_capacity(lp.segments.len() * 2);
    decompose_loop_geoms(lp, &mut geoms)?;
    Ok(point_in_geom_loop_exact(pt, &geoms, tol))
}

fn point_in_geom_face_exact(
    pt: [f64; 2],
    outer: &[Geom2d],
    holes: &[Vec<Geom2d>],
    tol: f64,
) -> PointClass2 {
    match point_in_geom_loop_exact(pt, outer, tol) {
        PointClass2::Outside => return PointClass2::Outside,
        PointClass2::Boundary => return PointClass2::Boundary,
        PointClass2::Inside => {}
    }
    for hole in holes {
        match point_in_geom_loop_exact(pt, hole, tol) {
            PointClass2::Inside => return PointClass2::Outside,
            PointClass2::Boundary => return PointClass2::Boundary,
            PointClass2::Outside => {}
        }
    }
    PointClass2::Inside
}

fn point_in_geom_loop_exact(pt: [f64; 2], geoms: &[Geom2d], tol: f64) -> PointClass2 {
    let mut total_angle = 0.0_f64;

    for &g in geoms {
        if point_to_geom_dist(pt, g) <= tol {
            return PointClass2::Boundary;
        }
        match g {
            Geom2d::Line { start, end } => {
                total_angle += signed_chord_angle(pt, start, end);
            }
            Geom2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                // Split arcs > PI/2 so each sub-arc chord + arc forms a single convex cap.
                let n_sub = if sweep.abs() > FRAC_PI_2 + 1e-9 {
                    2usize
                } else {
                    1usize
                };
                let sub_sw = sweep / (n_sub as f64);
                let inside_circle = dist2(pt, center) < radius;
                for k in 0..n_sub {
                    let sub = Geom2d::Arc {
                        center,
                        radius,
                        start_angle: start_angle + (k as f64) * sub_sw,
                        sweep: sub_sw,
                    };
                    let a = sub.start_pt();
                    let b = sub.end_pt();
                    let va = [a[0] - pt[0], a[1] - pt[1]];
                    let vb = [b[0] - pt[0], b[1] - pt[1]];
                    let cross = va[0] * vb[1] - va[1] * vb[0];
                    let dot = va[0] * vb[0] + va[1] * vb[1];
                    if cross == 0.0 && dot < 0.0 {
                        total_angle += PI;
                    } else {
                        total_angle += cross.atan2(dot);
                        if inside_circle {
                            if sub_sw > 0.0 && cross < 0.0 {
                                total_angle += TAU;
                            } else if sub_sw < 0.0 && cross > 0.0 {
                                total_angle -= TAU;
                            }
                        }
                    }
                }
            }
        }
    }

    let wn = (total_angle / TAU).round() as isize;
    if wn != 0 {
        PointClass2::Inside
    } else {
        PointClass2::Outside
    }
}

#[inline]
fn signed_chord_angle(pt: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let va = [a[0] - pt[0], a[1] - pt[1]];
    let vb = [b[0] - pt[0], b[1] - pt[1]];
    let cross = va[0] * vb[1] - va[1] * vb[0];
    let dot = va[0] * vb[0] + va[1] * vb[1];
    if cross == 0.0 && dot < 0.0 {
        PI
    } else {
        cross.atan2(dot)
    }
}

fn point_to_geom_dist(pt: [f64; 2], geom: Geom2d) -> f64 {
    match geom {
        Geom2d::Line { start, end } => {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let len2 = dx * dx + dy * dy;
            if len2 <= DEGEN_LEN_TOL * DEGEN_LEN_TOL {
                return dist2(pt, start);
            }
            let t = (((pt[0] - start[0]) * dx + (pt[1] - start[1]) * dy) / len2).clamp(0.0, 1.0);
            dist2(pt, [start[0] + t * dx, start[1] + t * dy])
        }
        Geom2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
            let delta = arc_angle_delta(ang, start_angle, sweep);
            if delta <= sweep.abs() || TAU - delta <= 1e-12 {
                (dist2(pt, center) - radius).abs()
            } else {
                dist2(pt, geom.start_pt()).min(dist2(pt, geom.end_pt()))
            }
        }
    }
}

fn trace_boundary_loops(
    edges: &[GraphEdge],
    dcel: &PlanarDcel,
    boundary_hes: &BTreeSet<usize>,
) -> Result<Vec<Vec<Geom2d>>, BrepError> {
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut loops = Vec::new();

    for &start_he in boundary_hes {
        if visited.contains(&start_he) {
            continue;
        }
        let mut loop_geoms = Vec::new();
        let mut cur = start_he;
        let max_steps = boundary_hes.len() + 1;
        let mut closed = false;

        for _ in 0..max_steps {
            if !visited.insert(cur) {
                break;
            }
            loop_geoms.push(half_edge_geom(edges, cur));

            let dest_v = if (cur & 1) == 0 {
                edges[cur / 2].v
            } else {
                edges[cur / 2].u
            };
            let twin = cur ^ 1;
            let adj_list = &dcel.adj[dest_v];
            let deg = adj_list.len();
            if deg == 0 {
                return Err(BrepError::BooleanError(
                    "dangling vertex while tracing 2D Boolean boundary loop".to_string(),
                ));
            }
            let pos = dcel.pos_in_adj[twin];
            let mut next_cand: Option<usize> = None;
            for step in 1..=deg {
                let idx = (pos + deg - step) % deg;
                let he_cand = adj_list[idx];
                if boundary_hes.contains(&he_cand) {
                    next_cand = Some(he_cand);
                    break;
                }
            }
            let Some(next) = next_cand else {
                return Err(BrepError::BooleanError(
                    "open boundary chain while tracing 2D Boolean boundary loop".to_string(),
                ));
            };
            cur = next;
            if cur == start_he {
                closed = true;
                break;
            }
        }

        if !closed || loop_geoms.is_empty() {
            return Err(BrepError::BooleanError(
                "failed to close traced 2D Boolean boundary loop".to_string(),
            ));
        }
        loops.push(loop_geoms);
    }

    Ok(loops)
}

fn merge_and_build_profile_loop(geoms: &[Geom2d]) -> Result<ProfileLoop2d, BrepError> {
    if geoms.is_empty() {
        return Err(BrepError::BooleanError(
            "cannot build ProfileLoop2d from empty traced cycle".to_string(),
        ));
    }

    let mut cur = geoms.to_vec();
    loop {
        if cur.len() == 2
            && let (Geom2d::Arc { .. }, Geom2d::Arc { .. }) = (cur[0], cur[1])
            && let Some(full_circle) = try_merge_full_circle(cur[0], cur[1])
        {
            return ProfileLoop2d::from_segments(vec![full_circle]);
        }

        let n = cur.len();
        if n <= 1 {
            break;
        }

        let mut merged_any = false;
        let mut i = 0usize;
        while i < cur.len() && cur.len() > 1 {
            let next = (i + 1) % cur.len();
            if let Some(combined) = try_merge_pair(cur[i], cur[next]) {
                if next > i {
                    cur[i] = combined;
                    cur.remove(next);
                } else {
                    cur[0] = combined;
                    cur.pop();
                }
                merged_any = true;
                break;
            }
            i += 1;
        }
        if !merged_any {
            break;
        }
    }

    if cur.len() == 1
        && let Geom2d::Arc {
            center,
            radius,
            sweep,
            ..
        } = cur[0]
        && (sweep.abs() - TAU).abs() <= 1e-7
    {
        return ProfileLoop2d::from_segments(vec![ProfileSegment2d::Circle {
            center,
            radius,
            ccw: sweep > 0.0,
        }]);
    }

    // Seal Line endpoints cleanly against adjacent Lines or Arcs before validation.
    let n = cur.len();
    for i in 0..n {
        let next = (i + 1) % n;
        match (cur[i], cur[next]) {
            (Geom2d::Line { start: s0, .. }, Geom2d::Line { start: s1, end: e1 }) => {
                let mid = [
                    0.5 * (cur[i].end_pt()[0] + s1[0]),
                    0.5 * (cur[i].end_pt()[1] + s1[1]),
                ];
                cur[i] = Geom2d::Line {
                    start: s0,
                    end: mid,
                };
                cur[next] = Geom2d::Line {
                    start: mid,
                    end: e1,
                };
            }
            (Geom2d::Line { start, .. }, Geom2d::Arc { .. }) => {
                cur[i] = Geom2d::Line {
                    start,
                    end: cur[next].start_pt(),
                };
            }
            (Geom2d::Arc { .. }, Geom2d::Line { end, .. }) => {
                cur[next] = Geom2d::Line {
                    start: cur[i].end_pt(),
                    end,
                };
            }
            (Geom2d::Arc { .. }, Geom2d::Arc { .. }) => {}
        }
    }

    let segments: Vec<ProfileSegment2d> = cur.into_iter().map(Geom2d::to_profile_segment).collect();
    ProfileLoop2d::from_segments(segments)
}

fn try_merge_full_circle(a: Geom2d, b: Geom2d) -> Option<ProfileSegment2d> {
    let (
        Geom2d::Arc {
            center: c1,
            radius: r1,
            sweep: sw1,
            ..
        },
        Geom2d::Arc {
            center: c2,
            radius: r2,
            sweep: sw2,
            ..
        },
    ) = (a, b)
    else {
        return None;
    };
    if dist2(c1, c2) > CLOSURE_TOL
        || (r1 - r2).abs() > CLOSURE_TOL
        || sw1 * sw2 <= 0.0
        || dist2(a.end_pt(), b.start_pt()) > 1e-7
        || dist2(b.end_pt(), a.start_pt()) > 1e-7
    {
        return None;
    }
    let total_abs = (sw1 + sw2).abs();
    if (total_abs - TAU).abs() <= 1e-7 {
        Some(ProfileSegment2d::Circle {
            center: c1,
            radius: r1,
            ccw: sw1 > 0.0,
        })
    } else {
        None
    }
}

fn try_merge_pair(a: Geom2d, b: Geom2d) -> Option<Geom2d> {
    match (a, b) {
        (Geom2d::Line { start: a0, end: a1 }, Geom2d::Line { start: b0, end: b1 }) => {
            if dist2(a1, b0) > 1e-7 {
                return None;
            }
            let da = [a1[0] - a0[0], a1[1] - a0[1]];
            let db = [b1[0] - b0[0], b1[1] - b0[1]];
            let la = da[0].hypot(da[1]);
            let lb = db[0].hypot(db[1]);
            let lc = dist2(a0, b1);
            if la <= DEGEN_LEN_TOL || lb <= DEGEN_LEN_TOL || lc <= DEGEN_LEN_TOL {
                return None;
            }
            let dot = (da[0] * db[0] + da[1] * db[1]) / (la * lb);
            let cross = (da[0] * db[1] - da[1] * db[0]).abs() / (la * lb);
            if dot >= 1.0 - 1e-11 && cross <= 1e-9 {
                let dc = [b1[0] - a0[0], b1[1] - a0[1]];
                let perp = ((a1[0] - a0[0]) * dc[1] - (a1[1] - a0[1]) * dc[0]).abs() / lc;
                if perp <= CLOSURE_TOL {
                    return Some(Geom2d::Line { start: a0, end: b1 });
                }
            }
            None
        }
        (
            Geom2d::Arc {
                center: c1,
                radius: r1,
                start_angle: sa1,
                sweep: sw1,
            },
            Geom2d::Arc {
                center: c2,
                radius: r2,
                sweep: sw2,
                ..
            },
        ) => {
            if dist2(c1, c2) > CLOSURE_TOL
                || (r1 - r2).abs() > CLOSURE_TOL
                || sw1 * sw2 <= 0.0
                || dist2(a.end_pt(), b.start_pt()) > 1e-7
            {
                return None;
            }
            let sum_sw = sw1 + sw2;
            if sum_sw.abs() >= TAU - 1e-7 {
                return None;
            }
            Some(Geom2d::Arc {
                center: c1,
                radius: r1,
                start_angle: sa1,
                sweep: sum_sw,
            })
        }
        _ => None,
    }
}

fn assemble_profiles(
    frame: &Profile2d,
    raw_loops: &[Vec<Geom2d>],
) -> Result<Vec<Profile2d>, BrepError> {
    struct LoopWithArea {
        lp: ProfileLoop2d,
        area: f64,
        key: (f64, f64, f64),
    }

    let mut outers: Vec<LoopWithArea> = Vec::new();
    let mut holes: Vec<LoopWithArea> = Vec::new();

    for raw in raw_loops {
        let lp = merge_and_build_profile_loop(raw)?;
        let area = lp.signed_area()?;
        let key = loop_sort_key(&lp, area)?;
        if area > MIN_AREA_TOL {
            outers.push(LoopWithArea { lp, area, key });
        } else if area < -MIN_AREA_TOL {
            holes.push(LoopWithArea {
                lp,
                area: -area,
                key,
            });
        }
    }

    let mut nested_holes: BTreeMap<usize, Vec<LoopWithArea>> = BTreeMap::new();
    for hole in holes {
        let probe = hole_probe_point(&hole.lp)?;
        let mut best_outer: Option<(usize, f64)> = None;
        for (idx, outer) in outers.iter().enumerate() {
            if outer.area <= hole.area + MIN_AREA_TOL {
                continue;
            }
            if point_in_profile_loop_exact(probe, &outer.lp, BOUNDARY_TOL)? == PointClass2::Inside
                && best_outer.is_none_or(|(_, ba)| outer.area < ba)
            {
                best_outer = Some((idx, outer.area));
            }
        }
        let Some((parent_idx, _)) = best_outer else {
            return Err(BrepError::BooleanError(
                "CW hole loop could not be nested inside any CCW outer loop".to_string(),
            ));
        };
        nested_holes.entry(parent_idx).or_default().push(hole);
    }

    let mut keyed_profiles: Vec<((f64, f64, f64), Profile2d)> = Vec::with_capacity(outers.len());
    for (idx, outer) in outers.into_iter().enumerate() {
        let mut hole_list = nested_holes.remove(&idx).unwrap_or_default();
        hole_list.sort_by(|a, b| cmp_loop_key(a.key, b.key));
        let hole_loops: Vec<ProfileLoop2d> = hole_list.into_iter().map(|h| h.lp).collect();
        let prof = Profile2d::new(
            frame.plane_origin,
            frame.u_axis,
            frame.v_axis,
            outer.lp,
            hole_loops,
        )?;
        keyed_profiles.push((outer.key, prof));
    }

    keyed_profiles.sort_by(|a, b| cmp_loop_key(a.0, b.0));
    Ok(keyed_profiles.into_iter().map(|(_, p)| p).collect())
}

fn hole_probe_point(lp: &ProfileLoop2d) -> Result<[f64; 2], BrepError> {
    let mut best_len = -1.0_f64;
    let mut best_pt = None;
    for seg in &lp.segments {
        let len = seg.length()?;
        if len > best_len {
            let (t0, t1) = seg.domain();
            best_pt = Some(seg.eval(0.5 * (t0 + t1))?);
            best_len = len;
        }
    }
    best_pt.ok_or_else(|| BrepError::BooleanError("empty hole loop in 2D Boolean".to_string()))
}

fn loop_sort_key(lp: &ProfileLoop2d, signed_area: f64) -> Result<(f64, f64, f64), BrepError> {
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    for seg in &lp.segments {
        let (t0, t1) = seg.domain();
        for f in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let p = seg.eval(t0 + f * (t1 - t0))?;
            min_u = min_u.min(p[0]);
            min_v = min_v.min(p[1]);
        }
    }
    Ok((min_u, min_v, signed_area.abs()))
}

#[inline]
fn cmp_loop_key(a: (f64, f64, f64), b: (f64, f64, f64)) -> Ordering {
    a.0.total_cmp(&b.0)
        .then_with(|| a.1.total_cmp(&b.1))
        .then_with(|| a.2.total_cmp(&b.2))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cadr_nurbs::NurbsCurve2d;

    use super::{boolean_profile_loops_2d, boolean_profiles_2d};
    use crate::boolean::BooleanOp;
    use crate::error::BrepError;
    use crate::generators::{Profile2d, ProfileLoop2d, ProfileSegment2d};

    fn total_profile_area(profiles: &[Profile2d]) -> Result<f64, BrepError> {
        let mut total = 0.0_f64;
        for p in profiles {
            total += p.outer.signed_area()?;
            for h in &p.holes {
                total += h.signed_area()?;
            }
        }
        Ok(total)
    }

    fn rect_profile(x0: f64, y0: f64, x1: f64, y1: f64) -> Result<Profile2d, BrepError> {
        let lp = ProfileLoop2d::polygon(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])?;
        Profile2d::xy(lp, Vec::new())
    }

    #[test]
    fn overlapping_squares_exact_areas() -> Result<(), BrepError> {
        let lhs = rect_profile(0.0, 0.0, 20.0, 20.0)?;
        let rhs = rect_profile(10.0, 0.0, 30.0, 20.0)?;

        let inter = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Intersection)?;
        assert_eq!(inter.len(), 1);
        assert!((total_profile_area(&inter)? - 200.0).abs() < 1e-6);

        let union = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Union)?;
        assert_eq!(union.len(), 1);
        assert!((total_profile_area(&union)? - 600.0).abs() < 1e-6);

        let diff = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Difference)?;
        assert_eq!(diff.len(), 1);
        assert!((total_profile_area(&diff)? - 200.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn overlapping_circles_match_closed_form_lens_area() -> Result<(), BrepError> {
        let r = 10.0_f64;
        let d = 10.0_f64;
        let lhs = Profile2d::xy(ProfileLoop2d::circle([0.0, 0.0], r)?, Vec::new())?;
        let rhs = Profile2d::xy(ProfileLoop2d::circle([d, 0.0], r)?, Vec::new())?;

        let lens = 2.0 * r * r * (d / (2.0 * r)).acos() - 0.5 * d * (4.0 * r * r - d * d).sqrt();
        let disk = PI * r * r;

        let inter = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Intersection)?;
        assert_eq!(inter.len(), 1);
        assert!((total_profile_area(&inter)? - lens).abs() < 1e-6);

        let union = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Union)?;
        assert_eq!(union.len(), 1);
        assert!((total_profile_area(&union)? - (2.0 * disk - lens)).abs() < 1e-6);

        let diff = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Difference)?;
        assert_eq!(diff.len(), 1);
        assert!((total_profile_area(&diff)? - (disk - lens)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn square_minus_smaller_concentric_circle_creates_hole() -> Result<(), BrepError> {
        let square = rect_profile(0.0, 0.0, 20.0, 20.0)?;
        let circle = Profile2d::xy(ProfileLoop2d::circle([10.0, 10.0], 5.0)?, Vec::new())?;

        let diff = boolean_profiles_2d(&square, &circle, BooleanOp::Difference)?;
        assert_eq!(diff.len(), 1);
        assert_eq!(diff[0].holes.len(), 1);
        assert!(diff[0].outer.signed_area()? > 0.0);
        assert!(diff[0].holes[0].signed_area()? < 0.0);
        let expected = 400.0 - PI * 25.0;
        assert!((total_profile_area(&diff)? - expected).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn disjoint_squares_union_intersection_difference() -> Result<(), BrepError> {
        let lhs = rect_profile(0.0, 0.0, 10.0, 10.0)?;
        let rhs = rect_profile(30.0, 0.0, 40.0, 10.0)?;

        let union = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Union)?;
        assert_eq!(union.len(), 2);
        assert!((total_profile_area(&union)? - 200.0).abs() < 1e-6);

        let inter = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Intersection)?;
        assert!(inter.is_empty());

        let diff = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Difference)?;
        assert_eq!(diff.len(), 1);
        assert!((total_profile_area(&diff)? - 100.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn edge_touching_squares_merge_in_union_and_empty_in_intersection() -> Result<(), BrepError> {
        let lhs = rect_profile(0.0, 0.0, 20.0, 20.0)?;
        let rhs = rect_profile(20.0, 0.0, 40.0, 20.0)?;

        let union = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Union)?;
        assert_eq!(union.len(), 1);
        assert_eq!(union[0].outer.segments.len(), 4);
        assert!((total_profile_area(&union)? - 800.0).abs() < 1e-6);

        let inter = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Intersection)?;
        assert!(inter.is_empty());
        Ok(())
    }

    #[test]
    fn coplanar_projection_loops_and_error_guards() -> Result<(), BrepError> {
        // Test rotated/shifted coplanar frame projection.
        let lhs = Profile2d::new(
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]])?,
            Vec::new(),
        )?;
        let rhs = Profile2d::new(
            [10.0, 0.0, 5.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, -20.0], [0.0, -20.0]])?,
            Vec::new(),
        )?;
        let inter = boolean_profiles_2d(&lhs, &rhs, BooleanOp::Intersection)?;
        assert_eq!(inter.len(), 1);
        assert!((total_profile_area(&inter)? - 200.0).abs() < 1e-6);

        // Test reflected (antiparallel normal) coplanar frame with an arc sector.
        let sector = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [10.0, 0.0],
            },
            ProfileSegment2d::Arc {
                center: [0.0, 0.0],
                radius: 10.0,
                start_angle: 0.0,
                sweep: std::f64::consts::FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [0.0, 10.0],
                end: [0.0, 0.0],
            },
        ])?;
        let rhs_reflected = Profile2d::new(
            [10.0, 10.0, 5.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            sector,
            Vec::new(),
        )?;
        let sector_inter = boolean_profiles_2d(&lhs, &rhs_reflected, BooleanOp::Intersection)?;
        assert_eq!(sector_inter.len(), 1);
        assert!((total_profile_area(&sector_inter)? - 25.0 * PI).abs() < 1e-6);

        let sector_diff = boolean_profiles_2d(&lhs, &rhs_reflected, BooleanOp::Difference)?;
        assert_eq!(sector_diff.len(), 2);
        assert!((total_profile_area(&sector_diff)? - (400.0 - 25.0 * PI)).abs() < 1e-6);

        // Test boolean_profile_loops_2d directly.
        let l_out = ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])?;
        let r_out = ProfileLoop2d::polygon(&[[5.0, 0.0], [15.0, 0.0], [15.0, 10.0], [5.0, 10.0]])?;
        let loop_union = boolean_profile_loops_2d(&l_out, &[], &r_out, &[], BooleanOp::Union)?;
        assert_eq!(loop_union.len(), 1);
        assert!((total_profile_area(&loop_union)? - 150.0).abs() < 1e-6);

        // Non-coplanar plane must return BooleanError.
        let non_coplanar = Profile2d::new(
            [0.0, 0.0, 5.0 + 1e-3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            l_out.clone(),
            Vec::new(),
        )?;
        assert!(matches!(
            boolean_profiles_2d(&lhs, &non_coplanar, BooleanOp::Union),
            Err(BrepError::BooleanError(_))
        ));

        // NURBS segment must return UnsupportedSurface.
        let nurbs_loop = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [4.0, 0.0],
            },
            ProfileSegment2d::Nurbs(NurbsCurve2d::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[[4.0, 0.0], [2.0, 3.0]],
                &[1.0, 1.0],
            )?),
            ProfileSegment2d::Line {
                start: [2.0, 3.0],
                end: [0.0, 0.0],
            },
        ])?;
        assert!(matches!(
            boolean_profile_loops_2d(&nurbs_loop, &[], &r_out, &[], BooleanOp::Union),
            Err(BrepError::UnsupportedSurface(_))
        ));

        Ok(())
    }
}
