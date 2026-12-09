//! Composite 3D path chains combining 3D curves and 2D sketch segments.

use std::f64::consts::FRAC_PI_2;

use cadr_nurbs::NurbsCurve;

use crate::error::BrepError;
use crate::generators::profile::{
    AXIS_ORTHO_TOL, DEGEN_LEN_TOL, ProfileLoop2d, ProfileSegment2d, clamp_nurbs_param,
};
use crate::surface::{
    Curve, add3, check_finite3, cross3, dot3, neg3, norm_sq3, norm3, normalize3 as normalize3_err,
    scale3, sub3,
};
use crate::sweep::{SweepFrame, double_reflection_step, initial_normal, normalize3};
use crate::topology::{gauss_legendre_16, push_knot_panels, push_uniform_panels};

const CHAIN_CONTINUITY_TOL: f64 = 1e-5;
const UNIT_AXIS_TOL: f64 = 1e-6;
const LEN_TOL: f64 = 1e-12;
const G1_MERGE_TOL_RAD: f64 = 1e-10;
const ARC_SUBDIV_TABLE_MIN: usize = 64;

/// Single segment in a composite 3D [`PathChain`].
#[derive(Debug, Clone, PartialEq)]
pub enum PathSegment3d {
    /// Trimmed 3D curve primitive traversed forward (`sense == true`) or reversed (`sense == false`).
    Curve {
        /// Underlying 3D analytic or NURBS curve.
        curve: Curve,
        /// Parameter interval `(t_min, t_max)` with `t_min < t_max`.
        t_range: (f64, f64),
        /// Traversal direction (`true` for `t_min -> t_max`, `false` for `t_max -> t_min`).
        sense: bool,
    },
    /// 2D sketch segment lifted onto a 3D orthonormal sketch plane `(plane_origin, u_axis, v_axis)`.
    Sketch2d {
        /// 2D sketch segment in local `(u, v)` coordinates.
        segment: ProfileSegment2d,
        /// 3D origin point of the sketch plane (`u = 0, v = 0`).
        plane_origin: [f64; 3],
        /// In-plane `u` axis direction.
        u_axis: [f64; 3],
        /// In-plane `v` axis direction orthogonal to `u_axis`.
        v_axis: [f64; 3],
    },
}

#[derive(Debug, Clone, PartialEq)]
enum SegmentEvalKind {
    Line {
        start: [f64; 3],
        end: [f64; 3],
        tangent: [f64; 3],
    },
    Circular {
        center: [f64; 3],
        ex: [f64; 3],
        ey: [f64; 3],
        radius: f64,
        start_angle: f64,
        sweep: f64,
    },
    Variable {
        t_bounds: (f64, f64),
        t_table: Vec<f64>,
        s_table: Vec<f64>,
        sense: bool,
        sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct SegmentCache {
    start_pt: [f64; 3],
    end_pt: [f64; 3],
    start_tan: [f64; 3],
    end_tan: [f64; 3],
    length: f64,
    is_line: bool,
    eval_kind: SegmentEvalKind,
}

/// Validated, C0-continuous composite 3D path of mixed 3D curves and planar 2D sketch segments.
#[derive(Debug, Clone, PartialEq)]
pub struct PathChain {
    segments: Vec<PathSegment3d>,
    caches: Vec<SegmentCache>,
    cum_lengths: Vec<f64>,
    total_length: f64,
    closed: bool,
}

impl PathChain {
    /// Builds and validates a composite [`PathChain`] from ordered [`PathSegment3d`] entries.
    ///
    /// Checks non-emptiness, valid parameter intervals, non-degenerate segment lengths, and C0
    /// endpoint continuity across consecutive segments within `1e-5` mm. Detects closure when
    /// the final endpoint lies within `1e-5` mm of the initial start point.
    pub fn new(segments: Vec<PathSegment3d>) -> Result<Self, BrepError> {
        if segments.is_empty() {
            return Err(BrepError::DegenerateTopology(
                "PathChain requires at least one segment".to_string(),
            ));
        }

        let mut caches: Vec<SegmentCache> = Vec::with_capacity(segments.len());
        let mut cum_lengths = Vec::with_capacity(segments.len() + 1);
        cum_lengths.push(0.0);
        let mut total_length = 0.0_f64;

        for (idx, seg) in segments.iter().enumerate() {
            let cache = build_segment_cache(seg, idx)?;
            if !cache.length.is_finite() || cache.length <= DEGEN_LEN_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "PathChain segment {idx} has degenerate length {}",
                    cache.length
                )));
            }
            if let Some(prev) = caches.last() {
                let gap = norm3(sub3(cache.start_pt, prev.end_pt));
                if !gap.is_finite() || gap > CHAIN_CONTINUITY_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "PathChain discontinuity between segment {} and {idx}: gap {gap:.3e} > {CHAIN_CONTINUITY_TOL:.1e}",
                        idx - 1
                    )));
                }
            }
            total_length += cache.length;
            cum_lengths.push(total_length);
            caches.push(cache);
        }

        if !total_length.is_finite() || total_length <= DEGEN_LEN_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "PathChain has degenerate total length {total_length}"
            )));
        }

        let close_gap = norm3(sub3(caches[caches.len() - 1].end_pt, caches[0].start_pt));
        let closed = close_gap.is_finite() && close_gap <= CHAIN_CONTINUITY_TOL;

        Ok(Self {
            segments,
            caches,
            cum_lengths,
            total_length,
            closed,
        })
    }

    /// Lifts a validated closed [`ProfileLoop2d`] onto `(plane_origin, u_axis, v_axis)` as a [`PathChain`].
    pub fn from_profile_loop(
        loop_2d: &ProfileLoop2d,
        plane_origin: [f64; 3],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
    ) -> Result<Self, BrepError> {
        loop_2d.validate()?;
        let (o, u, v) = orthonormal_sketch_plane(plane_origin, u_axis, v_axis)?;
        let segments = loop_2d
            .segments
            .iter()
            .map(|seg| PathSegment3d::Sketch2d {
                segment: seg.clone(),
                plane_origin: o,
                u_axis: u,
                v_axis: v,
            })
            .collect();
        Self::new(segments)
    }

    /// Returns the ordered segments forming this chain.
    #[inline]
    pub fn segments(&self) -> &[PathSegment3d] {
        &self.segments
    }

    /// Returns `true` when the chain end point lies within `1e-5` mm of its start point.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the total arc length of the chain in millimeters.
    #[inline]
    pub fn total_length(&self) -> f64 {
        self.total_length
    }

    /// Evaluates the 3D position at arc length `s`, clamping finite `s` to `[0, total_length]`.
    pub fn eval(&self, s: f64) -> Result<[f64; 3], BrepError> {
        let (idx, s_local) = self.locate_arc_length(s)?;
        eval_segment_at(&self.segments[idx], &self.caches[idx], s_local)
    }

    /// Evaluates the unit forward tangent vector at arc length `s`, clamping finite `s` to `[0, total_length]`.
    pub fn try_tangent(&self, s: f64) -> Result<[f64; 3], BrepError> {
        let (idx, s_local) = self.locate_arc_length(s)?;
        tangent_segment_at(&self.segments[idx], &self.caches[idx], s_local)
    }

    /// Computes Rotation-Minimizing Frames across all segments using double reflection.
    ///
    /// Samples `samples_per_segment` intervals per segment and handles C0 corners smoothly via
    /// minimal-rotation transport and miter tangent bisectors without NaNs or twist blowup.
    pub fn compute_rmf_frames(
        &self,
        samples_per_segment: usize,
    ) -> Result<Vec<SweepFrame>, BrepError> {
        if samples_per_segment == 0 {
            return Err(BrepError::DegenerateTopology(
                "PathChain::compute_rmf_frames requires samples_per_segment >= 1".to_string(),
            ));
        }

        let k = self.segments.len();
        let seg_samples = vec![samples_per_segment; k];
        let seg_frames = self.propagate_segment_frames(&seg_samples, None)?;

        let mut frames = Vec::with_capacity(k * samples_per_segment + 1);
        let first_frame = if self.closed {
            let last_seg = &seg_frames[k - 1];
            let incoming = last_seg[last_seg.len() - 1];
            let outgoing = seg_frames[0][0];
            build_corner_frame(incoming, outgoing.t)
        } else {
            seg_frames[0][0]
        };
        frames.push(first_frame);

        for i in 0..k {
            let ring_len = seg_frames[i].len();
            frames.extend_from_slice(&seg_frames[i][1..(ring_len - 1)]);
            let end_frame = if i + 1 < k {
                let incoming = seg_frames[i][ring_len - 1];
                let outgoing = seg_frames[i + 1][0];
                build_corner_frame(incoming, outgoing.t)
            } else if self.closed {
                first_frame
            } else {
                seg_frames[i][ring_len - 1]
            };
            frames.push(end_frame);
        }

        Ok(frames)
    }

    /// Converts all segments to degree-compatible rational NURBS curves and joins them
    /// C0-continuously into a single [`NurbsCurve`] over `[0, 1]`.
    pub fn to_nurbs_curve(&self) -> Result<NurbsCurve, BrepError> {
        let m = self.segments.len();
        let mut seg_curves = Vec::with_capacity(m);
        let mut intervals = Vec::with_capacity(m);

        for i in 0..m {
            let curve = segment_to_nurbs_curve(&self.segments[i], &self.caches[i], true)?;
            let u0 = if i == 0 {
                0.0
            } else {
                (self.cum_lengths[i] / self.total_length).clamp(0.0, 1.0)
            };
            let u1 = if i + 1 == m {
                1.0
            } else {
                (self.cum_lengths[i + 1] / self.total_length).clamp(0.0, 1.0)
            };
            if u1 <= u0 {
                return Err(BrepError::DegenerateTopology(format!(
                    "PathChain segment {i} collapsed under normalized parameter interval [{u0}, {u1}]"
                )));
            }
            seg_curves.push(curve);
            intervals.push((u0, u1));
        }

        join_nurbs_curves_c0(&seg_curves, &intervals)
    }

    /// Splits the chain at inter-segment tangent jumps whose angle exceeds `angle_tol_rad`.
    pub fn split_at_g1_corners(&self, angle_tol_rad: f64) -> Result<Vec<Self>, BrepError> {
        if !angle_tol_rad.is_finite() || angle_tol_rad < 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "angle_tol_rad must be finite and non-negative, got {angle_tol_rad}"
            )));
        }

        let mut split_indices = Vec::new();
        for i in 0..(self.segments.len() - 1) {
            let t_out = self.caches[i].end_tan;
            let t_in = self.caches[i + 1].start_tan;
            let angle = angle_between_units(t_out, t_in);
            if angle > angle_tol_rad {
                split_indices.push(i + 1);
            }
        }

        if split_indices.is_empty() {
            return Ok(vec![self.clone()]);
        }

        let mut out = Vec::with_capacity(split_indices.len() + 1);
        let mut start = 0usize;
        for end in split_indices {
            out.push(Self::new(self.segments[start..end].to_vec())?);
            start = end;
        }
        out.push(Self::new(self.segments[start..].to_vec())?);
        Ok(out)
    }

    pub(crate) fn segment_is_line(&self, idx: usize) -> bool {
        self.caches.get(idx).is_some_and(|c| c.is_line)
    }

    pub(crate) fn propagate_segment_frames(
        &self,
        seg_samples: &[usize],
        initial_r_hint: Option<[f64; 3]>,
    ) -> Result<Vec<Vec<SweepFrame>>, BrepError> {
        let k = self.segments.len();
        if seg_samples.len() != k {
            return Err(BrepError::DegenerateTopology(format!(
                "segment sample count {} does not match chain segment count {k}",
                seg_samples.len()
            )));
        }

        let mut seg_pts = Vec::with_capacity(k);
        let mut seg_tans = Vec::with_capacity(k);
        let mut seg_arcs = Vec::with_capacity(k);

        for (i, &n_sub) in seg_samples.iter().enumerate() {
            if n_sub == 0 {
                return Err(BrepError::DegenerateTopology(format!(
                    "segment {i} sample count must be at least 1"
                )));
            }
            let len_i = self.caches[i].length;
            let s_base = self.cum_lengths[i];
            let mut pts = Vec::with_capacity(n_sub + 1);
            let mut tans = Vec::with_capacity(n_sub + 1);
            let mut arcs = Vec::with_capacity(n_sub + 1);
            for j in 0..=n_sub {
                let s_local = if j == n_sub {
                    len_i
                } else {
                    len_i * ((j as f64) / (n_sub as f64))
                };
                pts.push(eval_segment_at(
                    &self.segments[i],
                    &self.caches[i],
                    s_local,
                )?);
                tans.push(tangent_segment_at(
                    &self.segments[i],
                    &self.caches[i],
                    s_local,
                )?);
                arcs.push(s_base + s_local);
            }
            seg_pts.push(pts);
            seg_tans.push(tans);
            seg_arcs.push(arcs);
        }

        let t0 = seg_tans[0][0];
        let r0 = match initial_r_hint {
            Some(hint) => {
                let proj = sub3(hint, scale3(t0, dot3(hint, t0)));
                match normalize3(proj) {
                    Some(u) => u,
                    None => initial_normal(t0)?,
                }
            }
            None => initial_normal(t0)?,
        };
        let s0 = cross3(t0, r0);

        let mut seg_frames: Vec<Vec<SweepFrame>> = Vec::with_capacity(k);
        let mut cur_r = r0;

        for i in 0..k {
            let n_sub = seg_samples[i];
            let mut frames_i = Vec::with_capacity(n_sub + 1);
            let t_start = seg_tans[i][0];
            if i > 0 {
                let prev_t = seg_tans[i - 1][seg_tans[i - 1].len() - 1];
                cur_r = minimal_rotation_transport(prev_t, cur_r, t_start);
            }
            let s_start = cross3(t_start, cur_r);
            frames_i.push(SweepFrame {
                origin: seg_pts[i][0],
                r: cur_r,
                s: s_start,
                t: t_start,
            });

            for j in 0..n_sub {
                let p_prev = seg_pts[i][j];
                let t_prev = seg_tans[i][j];
                let p_next = seg_pts[i][j + 1];
                let t_next = seg_tans[i][j + 1];
                let r_next = if norm_sq3(sub3(p_next, p_prev)) > LEN_TOL * LEN_TOL {
                    double_reflection_step(p_prev, t_prev, cur_r, p_next, t_next)?
                } else {
                    minimal_rotation_transport(t_prev, cur_r, t_next)
                };
                cur_r = r_next;
                frames_i.push(SweepFrame {
                    origin: p_next,
                    r: cur_r,
                    s: cross3(t_next, cur_r),
                    t: t_next,
                });
            }
            seg_frames.push(frames_i);
        }

        if self.closed {
            let t_end = seg_tans[k - 1][seg_tans[k - 1].len() - 1];
            let r_return = minimal_rotation_transport(t_end, cur_r, t0);
            let holonomy = dot3(r_return, s0).atan2(dot3(r_return, r0));
            if holonomy.abs() > 1e-12 {
                for (i, frames_i) in seg_frames.iter_mut().enumerate() {
                    for (j, frame) in frames_i.iter_mut().enumerate() {
                        let angle = -holonomy * (seg_arcs[i][j] / self.total_length);
                        let (sin_a, cos_a) = angle.sin_cos();
                        let r_rot = add3(scale3(frame.r, cos_a), scale3(frame.s, sin_a));
                        let r_orth = sub3(r_rot, scale3(frame.t, dot3(r_rot, frame.t)));
                        let r_unit = normalize3(r_orth).ok_or_else(|| {
                            BrepError::DegenerateTopology(
                                "closed PathChain holonomy correction collapsed frame".to_string(),
                            )
                        })?;
                        frame.r = r_unit;
                        frame.s = cross3(frame.t, r_unit);
                    }
                }
            }
        }

        Ok(seg_frames)
    }

    fn locate_arc_length(&self, s: f64) -> Result<(usize, f64), BrepError> {
        if !s.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "PathChain arc length s must be finite, got {s}"
            )));
        }
        let s_clamped = s.clamp(0.0, self.total_length);
        let n = self.segments.len();
        if s_clamped <= 0.0 {
            return Ok((0, 0.0));
        }
        if s_clamped >= self.total_length {
            return Ok((n - 1, self.caches[n - 1].length));
        }
        let idx = self
            .cum_lengths
            .partition_point(|&c| c <= s_clamped)
            .saturating_sub(1)
            .min(n - 1);
        let s_local = (s_clamped - self.cum_lengths[idx]).clamp(0.0, self.caches[idx].length);
        Ok((idx, s_local))
    }
}

/// Converts a validated [`ProfileLoop2d`] into a closed 3D [`NurbsCurve`] in local `(r, s, 0)` coordinates.
pub(crate) fn profile_loop_to_local_nurbs(
    loop_2d: &ProfileLoop2d,
) -> Result<NurbsCurve, BrepError> {
    loop_2d.validate()?;
    let m = loop_2d.segments.len();
    let mut seg_curves = Vec::with_capacity(m);
    let mut lengths = Vec::with_capacity(m);
    let mut total_len = 0.0_f64;

    for seg in &loop_2d.segments {
        let nc = profile_segment_to_nurbs_3d(
            seg,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            false,
        )?;
        let len = seg.length()?;
        total_len += len;
        seg_curves.push(nc);
        lengths.push(len);
    }
    if !total_len.is_finite() || total_len <= DEGEN_LEN_TOL {
        return Err(BrepError::DegenerateTopology(
            "profile loop has degenerate total length".to_string(),
        ));
    }

    let mut intervals = Vec::with_capacity(m);
    let mut accum = 0.0_f64;
    for (i, &len) in lengths.iter().enumerate() {
        let u0 = if i == 0 { 0.0 } else { accum / total_len };
        accum += len;
        let u1 = if i + 1 == m { 1.0 } else { accum / total_len };
        intervals.push((u0, u1));
    }
    join_nurbs_curves_c0(&seg_curves, &intervals)
}

/// Transports `v` (orthogonal to `t_from`) to the plane orthogonal to `t_to` via minimal rotation.
pub(crate) fn minimal_rotation_transport(
    t_from: [f64; 3],
    v: [f64; 3],
    t_to: [f64; 3],
) -> [f64; 3] {
    let c = dot3(t_from, t_to);
    let raw = if c <= -1.0 + 1e-10 {
        let s_axis = cross3(t_from, v);
        let proj = dot3(v, s_axis);
        sub3(scale3(s_axis, 2.0 * proj), v)
    } else {
        let w = cross3(t_from, t_to);
        let factor = dot3(w, v) / (1.0 + c);
        add3(scale3(v, c), add3(cross3(w, v), scale3(w, factor)))
    };
    let orth = sub3(raw, scale3(t_to, dot3(raw, t_to)));
    normalize3(orth).unwrap_or_else(|| initial_normal(t_to).unwrap_or(v))
}

#[inline]
pub(crate) fn angle_between_units(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(cross3(a, b)).atan2(dot3(a, b))
}

fn build_corner_frame(incoming: SweepFrame, outgoing_t: [f64; 3]) -> SweepFrame {
    let angle = angle_between_units(incoming.t, outgoing_t);
    if angle <= G1_MERGE_TOL_RAD {
        let r = minimal_rotation_transport(incoming.t, incoming.r, outgoing_t);
        return SweepFrame {
            origin: incoming.origin,
            r,
            s: cross3(outgoing_t, r),
            t: outgoing_t,
        };
    }
    let c = dot3(incoming.t, outgoing_t);
    if c <= -1.0 + 1e-10 {
        let t_mid = incoming.r;
        let r_mid = neg3(incoming.t);
        return SweepFrame {
            origin: incoming.origin,
            r: r_mid,
            s: cross3(t_mid, r_mid),
            t: t_mid,
        };
    }
    let sum_t = add3(incoming.t, outgoing_t);
    let t_mid = normalize3(sum_t).unwrap_or(outgoing_t);
    let r_mid = minimal_rotation_transport(incoming.t, incoming.r, t_mid);
    SweepFrame {
        origin: incoming.origin,
        r: r_mid,
        s: cross3(t_mid, r_mid),
        t: t_mid,
    }
}

type PlaneFrame = ([f64; 3], [f64; 3], [f64; 3]);

fn orthonormal_sketch_plane(
    plane_origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> Result<PlaneFrame, BrepError> {
    check_finite3(plane_origin, "sketch plane_origin")?;
    let u_unit = normalize3_err(u_axis, "sketch plane u_axis")?;
    let v_raw = normalize3_err(v_axis, "sketch plane v_axis")?;
    let ortho_dot = dot3(u_unit, v_raw);
    if ortho_dot.abs() > AXIS_ORTHO_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "sketch plane u_axis and v_axis are not orthogonal (dot = {ortho_dot:.3e})"
        )));
    }
    let normal = normalize3_err(cross3(u_unit, v_raw), "sketch plane normal")?;
    let v_unit = normalize3_err(cross3(normal, u_unit), "sketch plane v_axis")?;
    Ok((plane_origin, u_unit, v_unit))
}

fn check_unit_orthogonal_axes(
    axis: [f64; 3],
    ref_dir: [f64; 3],
    label: &str,
) -> Result<(), BrepError> {
    check_finite3(axis, label)?;
    check_finite3(ref_dir, label)?;
    let na = norm3(axis);
    let nr = norm3(ref_dir);
    if (na - 1.0).abs() > UNIT_AXIS_TOL || (nr - 1.0).abs() > UNIT_AXIS_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} axes must be unit length (norms {na}, {nr})"
        )));
    }
    let d = dot3(axis, ref_dir);
    if d.abs() > AXIS_ORTHO_TOL {
        return Err(BrepError::DegenerateTopology(format!(
            "{label} axes must be orthogonal (dot = {d:.3e})"
        )));
    }
    Ok(())
}

fn build_segment_cache(seg: &PathSegment3d, idx: usize) -> Result<SegmentCache, BrepError> {
    match seg {
        PathSegment3d::Curve {
            curve,
            t_range,
            sense,
        } => {
            let (t0, t1) = *t_range;
            if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
                return Err(BrepError::DegenerateTopology(format!(
                    "PathChain segment {idx} has invalid t_range ({t0}, {t1})"
                )));
            }
            match curve {
                Curve::Line { origin, dir } => {
                    check_finite3(*origin, "line origin")?;
                    check_finite3(*dir, "line dir")?;
                    let d_len = norm3(*dir);
                    if !d_len.is_finite() || d_len <= DEGEN_LEN_TOL {
                        return Err(BrepError::DegenerateTopology(format!(
                            "PathChain segment {idx} line direction is degenerate"
                        )));
                    }
                    let p0 = curve.try_eval(t0)?;
                    let p1 = curve.try_eval(t1)?;
                    let (start_pt, end_pt) = if *sense { (p0, p1) } else { (p1, p0) };
                    build_line_cache(start_pt, end_pt, "line tangent")
                }
                Curve::Circle {
                    center,
                    axis,
                    ref_dir,
                    radius,
                } => {
                    check_finite3(*center, "circle center")?;
                    if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                        return Err(BrepError::DegenerateTopology(format!(
                            "PathChain segment {idx} circle radius must be positive, got {radius}"
                        )));
                    }
                    check_unit_orthogonal_axes(*axis, *ref_dir, "circle")?;
                    let ey = cross3(*axis, *ref_dir);
                    let (start_angle, sweep) = if *sense {
                        (t0, t1 - t0)
                    } else {
                        (t1, -(t1 - t0))
                    };
                    Ok(build_circular_cache(
                        *center,
                        *ref_dir,
                        ey,
                        *radius,
                        start_angle,
                        sweep,
                    ))
                }
                Curve::Ellipse {
                    center,
                    axis,
                    major_dir,
                    major_radius,
                    minor_radius,
                } => {
                    check_finite3(*center, "ellipse center")?;
                    if !major_radius.is_finite()
                        || !minor_radius.is_finite()
                        || *major_radius <= DEGEN_LEN_TOL
                        || *minor_radius <= DEGEN_LEN_TOL
                    {
                        return Err(BrepError::DegenerateTopology(format!(
                            "PathChain segment {idx} ellipse radii must be positive"
                        )));
                    }
                    check_unit_orthogonal_axes(*axis, *major_dir, "ellipse")?;
                    build_variable_cache(seg, None, (t0, t1), *sense)
                }
                Curve::Nurbs(nc) => {
                    let (d0, d1) = nc.domain();
                    if t0 < d0 - 1e-12 || t1 > d1 + 1e-12 {
                        return Err(BrepError::DegenerateTopology(format!(
                            "PathChain segment {idx} t_range ({t0}, {t1}) outside NURBS domain ({d0}, {d1})"
                        )));
                    }
                    let ta = t0.clamp(d0, d1);
                    let tb = t1.clamp(d0, d1);
                    if ta >= tb {
                        return Err(BrepError::DegenerateTopology(format!(
                            "PathChain segment {idx} clamped NURBS range ({ta}, {tb}) is empty"
                        )));
                    }
                    build_variable_cache(seg, None, (ta, tb), *sense)
                }
            }
        }
        PathSegment3d::Sketch2d {
            segment,
            plane_origin,
            u_axis,
            v_axis,
        } => {
            segment.validate()?;
            let (origin, u_unit, v_unit) =
                orthonormal_sketch_plane(*plane_origin, *u_axis, *v_axis)?;
            match segment {
                ProfileSegment2d::Line { start, end } => {
                    let start_pt = lift_point2(origin, u_unit, v_unit, *start);
                    let end_pt = lift_point2(origin, u_unit, v_unit, *end);
                    build_line_cache(start_pt, end_pt, "sketch line tangent")
                }
                ProfileSegment2d::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                } => {
                    let c3 = lift_point2(origin, u_unit, v_unit, *center);
                    Ok(build_circular_cache(
                        c3,
                        u_unit,
                        v_unit,
                        *radius,
                        *start_angle,
                        *sweep,
                    ))
                }
                ProfileSegment2d::Circle {
                    center,
                    radius,
                    ccw,
                } => {
                    let c3 = lift_point2(origin, u_unit, v_unit, *center);
                    let sweep = if *ccw {
                        std::f64::consts::TAU
                    } else {
                        -std::f64::consts::TAU
                    };
                    Ok(build_circular_cache(
                        c3, u_unit, v_unit, *radius, 0.0, sweep,
                    ))
                }
                ProfileSegment2d::Nurbs(nc2) => {
                    let bounds = nc2.domain();
                    build_variable_cache(seg, Some((origin, u_unit, v_unit)), bounds, true)
                }
            }
        }
    }
}

fn build_line_cache(
    start_pt: [f64; 3],
    end_pt: [f64; 3],
    tan_label: &str,
) -> Result<SegmentCache, BrepError> {
    let diff = sub3(end_pt, start_pt);
    let length = norm3(diff);
    let tangent = normalize3_err(diff, tan_label)?;
    Ok(SegmentCache {
        start_pt,
        end_pt,
        start_tan: tangent,
        end_tan: tangent,
        length,
        is_line: true,
        eval_kind: SegmentEvalKind::Line {
            start: start_pt,
            end: end_pt,
            tangent,
        },
    })
}

fn build_circular_cache(
    center: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    radius: f64,
    start_angle: f64,
    sweep: f64,
) -> SegmentCache {
    let length = radius * sweep.abs();
    let start_pt = eval_circle_pt(center, ex, ey, radius, start_angle);
    let end_pt = eval_circle_pt(center, ex, ey, radius, start_angle + sweep);
    let start_tan = eval_circle_tan(ex, ey, start_angle, sweep);
    let end_tan = eval_circle_tan(ex, ey, start_angle + sweep, sweep);
    SegmentCache {
        start_pt,
        end_pt,
        start_tan,
        end_tan,
        length,
        is_line: false,
        eval_kind: SegmentEvalKind::Circular {
            center,
            ex,
            ey,
            radius,
            start_angle,
            sweep,
        },
    }
}

fn build_variable_cache(
    seg: &PathSegment3d,
    sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    t_bounds: (f64, f64),
    sense: bool,
) -> Result<SegmentCache, BrepError> {
    let (ta, tb) = t_bounds;
    let mut base_panels = Vec::new();
    match seg {
        PathSegment3d::Curve {
            curve: Curve::Nurbs(nc),
            ..
        } => {
            push_knot_panels(ta, tb, nc.knots(), 1e-14, &mut base_panels);
        }
        PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Nurbs(nc2),
            ..
        } => {
            push_knot_panels(ta, tb, nc2.knots(), 1e-14, &mut base_panels);
        }
        _ => {
            push_uniform_panels(ta, tb, FRAC_PI_2 / 4.0, &mut base_panels);
        }
    }

    let max_step = (tb - ta) / (ARC_SUBDIV_TABLE_MIN as f64);
    let mut t_table = Vec::with_capacity(ARC_SUBDIV_TABLE_MIN + base_panels.len() + 1);
    let mut s_table = Vec::with_capacity(ARC_SUBDIV_TABLE_MIN + base_panels.len() + 1);
    t_table.push(ta);
    s_table.push(0.0);

    let (nodes, weights) = gauss_legendre_16();
    let mut accum = 0.0_f64;
    for (pa, pb) in base_panels {
        let sub_n = (((pb - pa) / max_step).ceil() as usize).max(1);
        let step = (pb - pa) / (sub_n as f64);
        for k in 0..sub_n {
            let sub_a = pa + (k as f64) * step;
            let sub_b = if k + 1 == sub_n {
                pb
            } else {
                pa + ((k + 1) as f64) * step
            };
            let ds =
                integrate_speed_gl16(seg, sketch_frame, t_bounds, sub_a, sub_b, &nodes, &weights)?;
            accum += ds;
            t_table.push(sub_b);
            s_table.push(accum);
        }
    }

    let p_a = eval_raw_point(seg, sketch_frame, t_bounds, ta)?;
    let p_b = eval_raw_point(seg, sketch_frame, t_bounds, tb)?;
    let t_a = eval_raw_unit_tangent(seg, sketch_frame, t_bounds, ta, sense)?;
    let t_b = eval_raw_unit_tangent(seg, sketch_frame, t_bounds, tb, sense)?;

    let (start_pt, end_pt, start_tan, end_tan) = if sense {
        (p_a, p_b, t_a, t_b)
    } else {
        (p_b, p_a, t_b, t_a)
    };

    Ok(SegmentCache {
        start_pt,
        end_pt,
        start_tan,
        end_tan,
        length: accum,
        is_line: false,
        eval_kind: SegmentEvalKind::Variable {
            t_bounds,
            t_table,
            s_table,
            sense,
            sketch_frame,
        },
    })
}

fn integrate_speed_gl16(
    seg: &PathSegment3d,
    sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    t_bounds: (f64, f64),
    a: f64,
    b: f64,
    nodes: &[f64; 16],
    weights: &[f64; 16],
) -> Result<f64, BrepError> {
    if b <= a {
        return Ok(0.0);
    }
    let ht = 0.5 * (b - a);
    let ct = 0.5 * (a + b);
    let mut sum = 0.0_f64;
    for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
        let t = (ct + ht * xt).clamp(t_bounds.0, t_bounds.1);
        let d = eval_raw_deriv(seg, sketch_frame, t_bounds, t)?;
        sum += ht * wt * norm3(d);
    }
    Ok(sum)
}

fn eval_raw_point(
    seg: &PathSegment3d,
    sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    t_bounds: (f64, f64),
    t: f64,
) -> Result<[f64; 3], BrepError> {
    let tc = clamp_nurbs_param(t, t_bounds.0, t_bounds.1);
    match (seg, sketch_frame) {
        (PathSegment3d::Curve { curve, .. }, _) => curve.try_eval(tc),
        (
            PathSegment3d::Sketch2d {
                segment: ProfileSegment2d::Nurbs(nc2),
                ..
            },
            Some((o, u, v)),
        ) => {
            let p2 = nc2.eval(tc)?;
            Ok(lift_point2(o, u, v, p2))
        }
        _ => Err(BrepError::DegenerateTopology(
            "invalid segment variant in variable-speed evaluator".to_string(),
        )),
    }
}

fn eval_raw_deriv(
    seg: &PathSegment3d,
    sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    t_bounds: (f64, f64),
    t: f64,
) -> Result<[f64; 3], BrepError> {
    let tc = clamp_nurbs_param(t, t_bounds.0, t_bounds.1);
    match (seg, sketch_frame) {
        (PathSegment3d::Curve { curve, .. }, _) => curve.try_derivative(tc),
        (
            PathSegment3d::Sketch2d {
                segment: ProfileSegment2d::Nurbs(nc2),
                ..
            },
            Some((_, u, v)),
        ) => {
            let ders = nc2.eval_derivatives(tc, 1)?;
            let d2 = ders.get(1).copied().ok_or_else(|| {
                BrepError::Nurbs("missing first derivative from NurbsCurve2d".to_string())
            })?;
            Ok(add3(scale3(u, d2[0]), scale3(v, d2[1])))
        }
        _ => Err(BrepError::DegenerateTopology(
            "invalid segment variant in variable-speed derivative".to_string(),
        )),
    }
}

fn eval_raw_unit_tangent(
    seg: &PathSegment3d,
    sketch_frame: Option<([f64; 3], [f64; 3], [f64; 3])>,
    t_bounds: (f64, f64),
    t: f64,
    sense: bool,
) -> Result<[f64; 3], BrepError> {
    let d = eval_raw_deriv(seg, sketch_frame, t_bounds, t)?;
    let raw_unit = match normalize3(d) {
        Some(u) => u,
        None => {
            let span = t_bounds.1 - t_bounds.0;
            let eps = (1e-6 * span).max(1e-12);
            let t_lo = (t - eps).max(t_bounds.0);
            let t_hi = (t + eps).min(t_bounds.1);
            let p_lo = eval_raw_point(seg, sketch_frame, t_bounds, t_lo)?;
            let p_hi = eval_raw_point(seg, sketch_frame, t_bounds, t_hi)?;
            normalize3_err(sub3(p_hi, p_lo), "variable path tangent")?
        }
    };
    Ok(if sense { raw_unit } else { neg3(raw_unit) })
}

fn invert_arc_length_param(
    seg: &PathSegment3d,
    cache: &SegmentCache,
    s_local: f64,
) -> Result<f64, BrepError> {
    let SegmentEvalKind::Variable {
        t_bounds: (ta, tb),
        t_table,
        s_table,
        sense,
        sketch_frame,
    } = &cache.eval_kind
    else {
        return Err(BrepError::DegenerateTopology(
            "invert_arc_length_param called on non-variable segment".to_string(),
        ));
    };

    let s_fwd = if *sense {
        s_local.clamp(0.0, cache.length)
    } else {
        (cache.length - s_local).clamp(0.0, cache.length)
    };
    if s_fwd <= 0.0 {
        return Ok(*ta);
    }
    if s_fwd >= cache.length {
        return Ok(*tb);
    }

    let idx = s_table
        .partition_point(|&v| v < s_fwd)
        .clamp(1, s_table.len() - 1);
    let mut a_t = t_table[idx - 1];
    let mut b_t = t_table[idx];
    let lo_t = a_t;
    let lo_s = s_table[idx - 1];
    let hi_s = s_table[idx];
    let ds_target = s_fwd - lo_s;
    let frac = (ds_target / (hi_s - lo_s).max(1e-30)).clamp(0.0, 1.0);
    let mut t = a_t + frac * (b_t - a_t);

    let (nodes, weights) = gauss_legendre_16();
    let s_tol = 1e-13 * cache.length.max(1.0);
    let t_tol = 1e-14 * (*tb - *ta);

    for _ in 0..8 {
        let s_val =
            integrate_speed_gl16(seg, *sketch_frame, (*ta, *tb), lo_t, t, &nodes, &weights)?;
        let err = s_val - ds_target;
        if err.abs() <= s_tol || (b_t - a_t) <= t_tol {
            break;
        }
        if err < 0.0 {
            a_t = t;
        } else {
            b_t = t;
        }
        let sp = norm3(eval_raw_deriv(seg, *sketch_frame, (*ta, *tb), t)?);
        let newton = if sp.is_finite() && sp > DEGEN_LEN_TOL {
            t - err / sp
        } else {
            f64::NAN
        };
        t = if newton.is_finite() && newton > a_t && newton < b_t {
            newton
        } else {
            0.5 * (a_t + b_t)
        };
    }

    Ok(t.clamp(*ta, *tb))
}

fn eval_segment_at(
    seg: &PathSegment3d,
    cache: &SegmentCache,
    s_local: f64,
) -> Result<[f64; 3], BrepError> {
    match &cache.eval_kind {
        SegmentEvalKind::Line { start, end, .. } => {
            let u = (s_local / cache.length).clamp(0.0, 1.0);
            Ok(add3(*start, scale3(sub3(*end, *start), u)))
        }
        SegmentEvalKind::Circular {
            center,
            ex,
            ey,
            radius,
            start_angle,
            sweep,
        } => {
            let u = (s_local / cache.length).clamp(0.0, 1.0);
            let ang = start_angle + u * sweep;
            Ok(eval_circle_pt(*center, *ex, *ey, *radius, ang))
        }
        SegmentEvalKind::Variable {
            t_bounds,
            sketch_frame,
            ..
        } => {
            let t = invert_arc_length_param(seg, cache, s_local)?;
            eval_raw_point(seg, *sketch_frame, *t_bounds, t)
        }
    }
}

fn tangent_segment_at(
    seg: &PathSegment3d,
    cache: &SegmentCache,
    s_local: f64,
) -> Result<[f64; 3], BrepError> {
    match &cache.eval_kind {
        SegmentEvalKind::Line { tangent, .. } => Ok(*tangent),
        SegmentEvalKind::Circular {
            ex,
            ey,
            start_angle,
            sweep,
            ..
        } => {
            let u = (s_local / cache.length).clamp(0.0, 1.0);
            let ang = start_angle + u * sweep;
            Ok(eval_circle_tan(*ex, *ey, ang, *sweep))
        }
        SegmentEvalKind::Variable {
            t_bounds,
            sense,
            sketch_frame,
            ..
        } => {
            let t = invert_arc_length_param(seg, cache, s_local)?;
            eval_raw_unit_tangent(seg, *sketch_frame, *t_bounds, t, *sense)
        }
    }
}

#[inline]
fn lift_point2(origin: [f64; 3], u: [f64; 3], v: [f64; 3], uv: [f64; 2]) -> [f64; 3] {
    add3(origin, add3(scale3(u, uv[0]), scale3(v, uv[1])))
}

#[inline]
fn eval_circle_pt(
    center: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    radius: f64,
    angle: f64,
) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    add3(center, scale3(add3(scale3(ex, c), scale3(ey, s)), radius))
}

#[inline]
fn eval_circle_tan(ex: [f64; 3], ey: [f64; 3], angle: f64, sweep: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let dir = add3(scale3(ex, -s), scale3(ey, c));
    if sweep >= 0.0 { dir } else { neg3(dir) }
}

fn segment_to_nurbs_curve(
    seg: &PathSegment3d,
    cache: &SegmentCache,
    arc_length_subdiv: bool,
) -> Result<NurbsCurve, BrepError> {
    match (seg, &cache.eval_kind) {
        (_, SegmentEvalKind::Line { start, end, .. }) => Ok(NurbsCurve::from_cartesian_weights(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            &[*start, *end],
            &[1.0, 1.0],
        )?),
        (
            _,
            SegmentEvalKind::Circular {
                center,
                ex,
                ey,
                radius,
                start_angle,
                sweep,
            },
        ) => exact_conic_uniform_nurbs(
            *center,
            *ex,
            *ey,
            *radius,
            *radius,
            *start_angle,
            *sweep,
            arc_length_subdiv,
        ),
        (
            PathSegment3d::Curve {
                curve:
                    Curve::Ellipse {
                        center,
                        axis,
                        major_dir,
                        major_radius,
                        minor_radius,
                    },
                t_range: (t0, t1),
                sense: _,
            },
            SegmentEvalKind::Variable { .. },
        ) => {
            let ey = cross3(*axis, *major_dir);
            let r_eff = major_radius.max(*minor_radius);
            let narcs = conic_arc_count(t1 - t0, r_eff, arc_length_subdiv);
            let mut ts = Vec::with_capacity(narcs + 1);
            let mut fracs = Vec::with_capacity(narcs + 1);
            for k in 0..=narcs {
                let frac = if k == narcs {
                    1.0
                } else {
                    (k as f64) / (narcs as f64)
                };
                let t_k = invert_arc_length_param(seg, cache, frac * cache.length)?;
                ts.push(t_k);
                fracs.push(frac);
            }
            // Refine any step where parameter angle exceeds pi/2 so quadratic weights stay well-conditioned.
            let mut refined_ts = Vec::with_capacity(ts.len());
            let mut refined_fracs = Vec::with_capacity(fracs.len());
            refined_ts.push(ts[0]);
            refined_fracs.push(fracs[0]);
            for i in 0..(ts.len() - 1) {
                let dt = (ts[i + 1] - ts[i]).abs();
                if dt > FRAC_PI_2 {
                    let extra = (dt / FRAC_PI_2).ceil() as usize;
                    for j in 1..extra {
                        let f_sub =
                            fracs[i] + (fracs[i + 1] - fracs[i]) * ((j as f64) / (extra as f64));
                        let t_sub = invert_arc_length_param(seg, cache, f_sub * cache.length)?;
                        refined_ts.push(t_sub);
                        refined_fracs.push(f_sub);
                    }
                }
                refined_ts.push(ts[i + 1]);
                refined_fracs.push(fracs[i + 1]);
            }
            exact_ellipse_piecewise_nurbs(
                *center,
                *major_dir,
                ey,
                *major_radius,
                *minor_radius,
                &refined_ts,
                &refined_fracs,
            )
        }
        (
            PathSegment3d::Curve {
                curve: Curve::Nurbs(nc),
                sense,
                ..
            },
            SegmentEvalKind::Variable {
                t_bounds: (ta, tb), ..
            },
        ) => {
            let (d0, d1) = nc.domain();
            let mut sub = nc.clone();
            if *ta > d0 + 1e-12 {
                sub = sub.split(*ta)?.1;
            }
            if *tb < d1 - 1e-12 && *tb > sub.domain().0 + 1e-12 {
                sub = sub.split(*tb)?.0;
            }
            if !*sense {
                sub = sub.reverse();
            }
            let unit_knots = rescale_knots_to_interval(
                sub.knots(),
                sub.degree(),
                sub.num_control_points(),
                0.0,
                1.0,
            )?;
            Ok(NurbsCurve::new(
                sub.degree(),
                unit_knots,
                sub.control_points().to_vec(),
            )?)
        }
        (
            PathSegment3d::Sketch2d {
                segment,
                plane_origin,
                u_axis,
                v_axis,
            },
            _,
        ) => {
            let (o, u, v) = orthonormal_sketch_plane(*plane_origin, *u_axis, *v_axis)?;
            profile_segment_to_nurbs_3d(segment, o, u, v, arc_length_subdiv)
        }
        _ => Err(BrepError::DegenerateTopology(
            "mismatched segment and cache in segment_to_nurbs_curve".to_string(),
        )),
    }
}

fn profile_segment_to_nurbs_3d(
    segment: &ProfileSegment2d,
    origin: [f64; 3],
    u_unit: [f64; 3],
    v_unit: [f64; 3],
    arc_length_subdiv: bool,
) -> Result<NurbsCurve, BrepError> {
    match segment {
        ProfileSegment2d::Line { start, end } => {
            let p0 = lift_point2(origin, u_unit, v_unit, *start);
            let p1 = lift_point2(origin, u_unit, v_unit, *end);
            Ok(NurbsCurve::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[p0, p1],
                &[1.0, 1.0],
            )?)
        }
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let c3 = lift_point2(origin, u_unit, v_unit, *center);
            exact_conic_uniform_nurbs(
                c3,
                u_unit,
                v_unit,
                *radius,
                *radius,
                *start_angle,
                *sweep,
                arc_length_subdiv,
            )
        }
        ProfileSegment2d::Circle {
            center,
            radius,
            ccw,
        } => {
            let c3 = lift_point2(origin, u_unit, v_unit, *center);
            let sweep = if *ccw {
                std::f64::consts::TAU
            } else {
                -std::f64::consts::TAU
            };
            exact_conic_uniform_nurbs(
                c3,
                u_unit,
                v_unit,
                *radius,
                *radius,
                0.0,
                sweep,
                arc_length_subdiv,
            )
        }
        ProfileSegment2d::Nurbs(nc2) => {
            let ctrl_3d: Vec<[f64; 4]> = nc2
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| {
                    [
                        w * origin[0] + wu * u_unit[0] + wv * v_unit[0],
                        w * origin[1] + wu * u_unit[1] + wv * v_unit[1],
                        w * origin[2] + wu * u_unit[2] + wv * v_unit[2],
                        w,
                    ]
                })
                .collect();
            let unit_knots =
                rescale_knots_to_interval(nc2.knots(), nc2.degree(), ctrl_3d.len(), 0.0, 1.0)?;
            Ok(NurbsCurve::new(nc2.degree(), unit_knots, ctrl_3d)?)
        }
    }
}

fn conic_arc_count(abs_sweep: f64, r_eff: f64, arc_length_subdiv: bool) -> usize {
    let min_quads = (abs_sweep / FRAC_PI_2).ceil().max(1.0) as usize;
    if arc_length_subdiv {
        let max_step = 2.0 * (2e-6 / (0.032 * r_eff.max(1.0))).cbrt();
        ((abs_sweep / max_step).ceil() as usize).clamp(min_quads, 128)
    } else {
        min_quads
    }
}

#[allow(clippy::too_many_arguments)]
fn exact_conic_uniform_nurbs(
    center: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    rx: f64,
    ry: f64,
    start_angle: f64,
    sweep: f64,
    arc_length_subdiv: bool,
) -> Result<NurbsCurve, BrepError> {
    let narcs = conic_arc_count(sweep.abs(), rx.max(ry), arc_length_subdiv);
    let dtheta = sweep / (narcs as f64);
    let mut ts = Vec::with_capacity(narcs + 1);
    let mut fracs = Vec::with_capacity(narcs + 1);
    for i in 0..=narcs {
        let frac = if i == narcs {
            1.0
        } else {
            (i as f64) / (narcs as f64)
        };
        ts.push(start_angle + (i as f64) * dtheta);
        fracs.push(frac);
    }
    exact_ellipse_piecewise_nurbs(center, ex, ey, rx, ry, &ts, &fracs)
}

fn exact_ellipse_piecewise_nurbs(
    center: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    rx: f64,
    ry: f64,
    ts: &[f64],
    fracs: &[f64],
) -> Result<NurbsCurve, BrepError> {
    let narcs = ts.len().saturating_sub(1);
    if narcs == 0 || fracs.len() != ts.len() {
        return Err(BrepError::DegenerateTopology(
            "invalid conic piece breakpoints".to_string(),
        ));
    }

    let mut ctrl = Vec::with_capacity(2 * narcs + 1);
    let (s0, c0) = ts[0].sin_cos();
    let p0 = add3(center, add3(scale3(ex, rx * c0), scale3(ey, ry * s0)));
    ctrl.push([p0[0], p0[1], p0[2], 1.0]);

    for i in 0..narcs {
        let ta = ts[i];
        let tb = ts[i + 1];
        let half = 0.5 * (tb - ta);
        let tm = ta + half;
        let wm = half.cos();
        if !wm.is_finite() || wm <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "conic arc piece sweep {} exceeds pi",
                tb - ta
            )));
        }
        let (sm, cm) = tm.sin_cos();
        let pm_h = add3(
            scale3(center, wm),
            add3(scale3(ex, rx * cm), scale3(ey, ry * sm)),
        );
        ctrl.push([pm_h[0], pm_h[1], pm_h[2], wm]);

        let (sb, cb) = tb.sin_cos();
        let pb = add3(center, add3(scale3(ex, rx * cb), scale3(ey, ry * sb)));
        ctrl.push([pb[0], pb[1], pb[2], 1.0]);
    }

    let mut knots = Vec::with_capacity(2 * narcs + 4);
    knots.extend_from_slice(&[0.0, 0.0, 0.0]);
    for &u in &fracs[1..narcs] {
        knots.push(u);
        knots.push(u);
    }
    knots.extend_from_slice(&[1.0, 1.0, 1.0]);

    Ok(NurbsCurve::new(2, knots, ctrl)?)
}

fn rescale_knots_to_interval(
    knots: &[f64],
    degree: usize,
    num_ctrl: usize,
    a: f64,
    b: f64,
) -> Result<Vec<f64>, BrepError> {
    let orig_a = knots[degree];
    let orig_b = knots[num_ctrl];
    let orig_span = orig_b - orig_a;
    if !orig_span.is_finite() || orig_span <= 0.0 || !a.is_finite() || !b.is_finite() || a >= b {
        return Err(BrepError::DegenerateTopology(format!(
            "cannot rescale knot domain [{orig_a}, {orig_b}] to [{a}, {b}]"
        )));
    }
    let mut out = vec![0.0; knots.len()];
    out[..=degree].fill(a);
    out[num_ctrl..].fill(b);
    for idx in (degree + 1)..num_ctrl {
        let frac = ((knots[idx] - orig_a) / orig_span).clamp(0.0, 1.0);
        out[idx] = (a + frac * (b - a)).clamp(a, b);
    }
    Ok(out)
}

fn join_nurbs_curves_c0(
    curves: &[NurbsCurve],
    intervals: &[(f64, f64)],
) -> Result<NurbsCurve, BrepError> {
    if curves.is_empty() || curves.len() != intervals.len() {
        return Err(BrepError::DegenerateTopology(
            "join_nurbs_curves_c0 requires matching non-empty curves and intervals".to_string(),
        ));
    }

    let max_deg = curves.iter().map(NurbsCurve::degree).max().unwrap_or(1);
    let mut elevated = Vec::with_capacity(curves.len());
    for (curve, &(u0, u1)) in curves.iter().zip(intervals.iter()) {
        let delta = max_deg - curve.degree();
        let elev = curve.elevate_degree(delta)?;
        let knots =
            rescale_knots_to_interval(elev.knots(), max_deg, elev.num_control_points(), u0, u1)?;
        elevated.push(NurbsCurve::new(
            max_deg,
            knots,
            elev.control_points().to_vec(),
        )?);
    }

    if elevated.len() == 1 {
        return Ok(elevated.swap_remove(0));
    }

    let total_ctrl: usize = elevated
        .iter()
        .map(NurbsCurve::num_control_points)
        .sum::<usize>()
        - (elevated.len() - 1);
    let mut joined_ctrl = Vec::with_capacity(total_ctrl);
    let mut joined_knots = Vec::with_capacity(total_ctrl + max_deg + 1);

    let first = &elevated[0];
    joined_ctrl.extend_from_slice(first.control_points());
    joined_knots.resize(max_deg + 1, intervals[0].0);
    joined_knots.extend_from_slice(&first.knots()[(max_deg + 1)..first.num_control_points()]);

    for (seg, &(u_junc, _)) in elevated.iter().zip(intervals.iter()).skip(1) {
        let next_ctrl = seg.control_points();
        let prev_last = *joined_ctrl.last().ok_or_else(|| {
            BrepError::DegenerateTopology("empty control polygon in C0 NURBS join".to_string())
        })?;
        let next_first = next_ctrl[0];
        let w_scale = prev_last[3] / next_first[3];
        if let Some(junc) = joined_ctrl.last_mut() {
            for d in 0..4 {
                junc[d] = 0.5 * (junc[d] + next_first[d] * w_scale);
            }
        }
        for &pt in &next_ctrl[1..] {
            joined_ctrl.push([
                pt[0] * w_scale,
                pt[1] * w_scale,
                pt[2] * w_scale,
                pt[3] * w_scale,
            ]);
        }
        joined_knots.resize(joined_knots.len() + max_deg, u_junc);
        joined_knots.extend_from_slice(&seg.knots()[(max_deg + 1)..seg.num_control_points()]);
    }
    joined_knots.resize(
        joined_knots.len() + max_deg + 1,
        intervals[elevated.len() - 1].1,
    );

    Ok(NurbsCurve::new(max_deg, joined_knots, joined_ctrl)?)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use cadr_nurbs::{NurbsCurve, NurbsCurve2d};

    use super::{PathChain, PathSegment3d};
    use crate::error::BrepError;
    use crate::generators::profile::{ProfileLoop2d, ProfileSegment2d};
    use crate::surface::{Curve, dot3, norm3, sub3};

    #[test]
    fn multi_plane_composite_chain_eval_split_nurbs_and_rmf() -> Result<(), BrepError> {
        let seg_xy_line = PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [20.0, 0.0],
            },
            plane_origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        };
        let seg_xz_arc = PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Arc {
                center: [0.0, 10.0],
                radius: 10.0,
                start_angle: -FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            plane_origin: [20.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 0.0, 1.0],
        };
        let seg_3d_line = PathSegment3d::Curve {
            curve: Curve::line([30.0, 0.0, 10.0], [0.0, 1.0, 0.0])?,
            t_range: (0.0, 15.0),
            sense: true,
        };

        let chain = PathChain::new(vec![seg_xy_line, seg_xz_arc, seg_3d_line])?;
        assert!(!chain.is_closed());
        let expected_len = 20.0 + 5.0 * PI + 15.0;
        assert!((chain.total_length() - expected_len).abs() < 1e-12);

        // Endpoint and C0 junction evaluation (including clamping outside [0, L]).
        assert!(norm3(sub3(chain.eval(-1.0)?, [0.0, 0.0, 0.0])) < 1e-12);
        assert!(norm3(sub3(chain.eval(0.0)?, [0.0, 0.0, 0.0])) < 1e-12);
        assert!(norm3(sub3(chain.eval(20.0)?, [20.0, 0.0, 0.0])) < 1e-12);
        assert!(norm3(sub3(chain.eval(20.0 + 5.0 * PI)?, [30.0, 0.0, 10.0])) < 1e-12);
        assert!(norm3(sub3(chain.eval(expected_len)?, [30.0, 15.0, 10.0])) < 1e-12);
        assert!(norm3(sub3(chain.eval(expected_len + 5.0)?, [30.0, 15.0, 10.0])) < 1e-12);

        // split_at_g1_corners keeps G1 line+arc together and splits at the 90-degree corner.
        let pieces = chain.split_at_g1_corners(1e-4)?;
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].segments().len(), 2);
        assert_eq!(pieces[1].segments().len(), 1);
        assert!((pieces[0].total_length() - (20.0 + 5.0 * PI)).abs() < 1e-12);
        assert!((pieces[1].total_length() - 15.0).abs() < 1e-12);

        // to_nurbs_curve evaluates within 1e-5 of PathChain::eval along the entire chain.
        let nurbs = chain.to_nurbs_curve()?;
        assert_eq!(nurbs.domain(), (0.0, 1.0));
        for i in 0..=200 {
            let u = (i as f64) / 200.0;
            let p_nurbs = nurbs.eval(u)?;
            let p_chain = chain.eval(u * chain.total_length())?;
            let err = norm3(sub3(p_nurbs, p_chain));
            assert!(
                err < 1e-5,
                "to_nurbs_curve deviation {err} exceeds 1e-5 at u={u}"
            );
        }

        // RMF frames remain finite, orthonormal, and right-handed across C0 corner.
        let frames = chain.compute_rmf_frames(12)?;
        assert_eq!(frames.len(), 3 * 12 + 1);
        for f in &frames {
            assert!(f.origin.iter().all(|c| c.is_finite()));
            assert!((norm3(f.r) - 1.0).abs() < 1e-12);
            assert!((norm3(f.s) - 1.0).abs() < 1e-12);
            assert!((norm3(f.t) - 1.0).abs() < 1e-12);
            assert!(dot3(f.r, f.s).abs() < 1e-12);
            assert!(dot3(f.r, f.t).abs() < 1e-12);
            assert!(dot3(f.s, f.t).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn discontinuous_chain_errors_and_all_segment_variants_convert() -> Result<(), BrepError> {
        let gap_chain = PathChain::new(vec![
            PathSegment3d::Curve {
                curve: Curve::line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
                t_range: (0.0, 5.0),
                sense: true,
            },
            PathSegment3d::Curve {
                curve: Curve::line([5.0 + 2e-5, 0.0, 0.0], [0.0, 1.0, 0.0])?,
                t_range: (0.0, 5.0),
                sense: true,
            },
        ]);
        assert!(gap_chain.is_err());
        assert!(PathChain::new(Vec::new()).is_err());

        // Exercise Curve::{Ellipse, Circle, Nurbs} + Sketch2d::{Circle, Nurbs} + sense=false.
        let ell = Curve::ellipse([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 6.0, 3.0)?;
        let nc = NurbsCurve::interpolate(
            &[
                [0.0, 3.0, 0.0],
                [-1.0, 2.0, 0.5],
                [-2.0, 1.0, 0.5],
                [-3.0, 0.0, 0.0],
            ],
            3,
        )?;
        let mixed = PathChain::new(vec![
            PathSegment3d::Curve {
                curve: ell,
                t_range: (0.0, FRAC_PI_2),
                sense: true,
            },
            PathSegment3d::Curve {
                curve: Curve::Nurbs(nc),
                t_range: (0.0, 1.0),
                sense: true,
            },
            PathSegment3d::Curve {
                curve: Curve::line([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0])?,
                t_range: (-6.0, 3.0),
                sense: false,
            },
        ])?;
        assert!(mixed.is_closed());
        let mixed_nurbs = mixed.to_nurbs_curve()?;
        assert_eq!(mixed_nurbs.domain(), (0.0, 1.0));
        assert!(norm3(sub3(mixed_nurbs.eval(0.0)?, mixed_nurbs.eval(1.0)?)) < 1e-5);

        let circ_3d = PathChain::new(vec![PathSegment3d::Curve {
            curve: Curve::circle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 3.0)?,
            t_range: (0.0, FRAC_PI_2),
            sense: false,
        }])?;
        assert!((circ_3d.total_length() - 1.5 * PI).abs() < 1e-12);
        assert!(norm3(sub3(circ_3d.eval(0.0)?, [0.0, 3.0, 0.0])) < 1e-12);
        assert!(norm3(sub3(circ_3d.eval(circ_3d.total_length())?, [3.0, 0.0, 0.0])) < 1e-12);
        let circ_3d_nc = circ_3d.to_nurbs_curve()?;
        assert!(
            norm3(sub3(
                circ_3d_nc.eval(0.5)?,
                circ_3d.eval(0.5 * circ_3d.total_length())?
            )) < 1e-5
        );

        let nc2 = NurbsCurve2d::interpolate(&[[0.0, 0.0], [1.0, 1.0], [2.0, 0.5], [3.0, 0.0]], 3)?;
        let sk_nurbs = PathChain::new(vec![PathSegment3d::Sketch2d {
            segment: ProfileSegment2d::Nurbs(nc2),
            plane_origin: [0.0, 0.0, 1.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        }])?;
        let sk_nurbs_3d = sk_nurbs.to_nurbs_curve()?;
        assert!(norm3(sub3(sk_nurbs_3d.eval(0.0)?, [0.0, 0.0, 1.0])) < 1e-12);
        assert!(norm3(sub3(sk_nurbs_3d.eval(1.0)?, [3.0, 0.0, 1.0])) < 1e-12);

        let loop_2d = ProfileLoop2d::circle([1.0, 2.0], 4.0)?;
        let circle_chain = PathChain::from_profile_loop(
            &loop_2d,
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        )?;
        assert!(circle_chain.is_closed());
        assert!((circle_chain.total_length() - 8.0 * PI).abs() < 1e-12);
        let circ_nc = circle_chain.to_nurbs_curve()?;
        for i in 0..=64 {
            let u = (i as f64) / 64.0;
            assert!(
                norm3(sub3(
                    circ_nc.eval(u)?,
                    circle_chain.eval(u * circle_chain.total_length())?
                )) < 1e-5
            );
        }
        Ok(())
    }
}
