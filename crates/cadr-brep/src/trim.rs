//! 2D `(u, v)` curved face trimming, periodic seam unwrapping, curve-curve intersection,
//! and minimal region/loop extraction.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_2, TAU};

use cadr_nurbs::{NurbsCurve2d, NurbsSurface, basis_funs, find_span};

use crate::arena::{EdgeId, FaceId, LoopId};
use crate::error::BrepError;
use crate::ssi::ParameterDomain2d;
use crate::surface::{
    Curve, Curve2d, Surface, add3, check_finite2, cross3, dot3, norm3, scale3, sub3,
};
use crate::topology::{BrepModel, push_knot_panels, push_uniform_panels};

const UV_INTERSECT_TOL: f64 = 1e-10;
const LINE_FIT_TOL: f64 = 1e-11;

/// Classification of a 2D `(u, v)` query point relative to a trimmed face domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointInUv {
    /// Strictly outside the trimmed face domain.
    Outside,
    /// On a boundary loop edge or vertex within tolerance.
    OnBoundary,
    /// Strictly inside the trimmed face domain.
    Inside,
}

/// 3D curve and optional 2D `(u, v)` hint supplied to split a face.
#[derive(Debug, Clone)]
pub struct TrimCurveInput {
    /// 3D curve geometry lying on the target face's surface.
    pub curve3d: Curve,
    /// Valid parameter interval `(t0, t1)` with `t0 < t1`.
    pub t_range: (f64, f64),
    /// Optional 2D `(u, v)` hint curve on the target surface.
    pub pcurve_hint: Option<Curve2d>,
}

/// Oriented 2D/3D trimmed segment bounding an extracted sub-face loop.
#[derive(Debug, Clone)]
pub struct TrimmedEdgeSegment {
    /// Underlying 3D curve geometry (`None` for degenerate virtual pole/apex segments).
    pub curve3d: Option<Curve>,
    /// Valid parameter interval `(t0, t1)` along `curve3d` and `pcurve` (`t0 < t1`).
    pub t_range: (f64, f64),
    /// Parameter-synchronized 2D `(u, v)` curve on the face's surface over `t_range`.
    pub pcurve: Curve2d,
    /// Start point in 2D `(u, v)` following loop traversal orientation.
    pub start_uv: [f64; 2],
    /// End point in 2D `(u, v)` following loop traversal orientation.
    pub end_uv: [f64; 2],
    /// Start point in 3D following loop traversal orientation.
    pub start_p3: [f64; 3],
    /// End point in 3D following loop traversal orientation.
    pub end_p3: [f64; 3],
    /// Traversal sense (`true` traverses `t0 -> t1`; `false` traverses `t1 -> t0`).
    pub sense: bool,
    /// `true` when this segment bridges a degenerate pole (`Sphere`) or apex (`Cone`) in UV.
    pub is_virtual_pole: bool,
}

/// Minimal closed 2D face region extracted after splitting a face's `(u, v)` domain.
#[derive(Debug, Clone)]
pub struct TrimmedRegion2d {
    /// Counter-clockwise outer boundary loop in `(u, v)` space.
    pub outer: Vec<TrimmedEdgeSegment>,
    /// Zero or more clockwise interior hole loops nested inside `outer`.
    pub inners: Vec<Vec<TrimmedEdgeSegment>>,
    /// Representative `(u, v)` point strictly inside this region.
    pub interior_uv: [f64; 2],
    /// `true` when the original face's `outer_loop` had counter-clockwise UV orientation.
    pub orig_uv_is_ccw: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RawUvSeg {
    pub(crate) curve3d: Option<Curve>,
    pub(crate) t_range: (f64, f64),
    pub(crate) pcurve: Curve2d,
    pub(crate) start_uv: [f64; 2],
    pub(crate) end_uv: [f64; 2],
    pub(crate) is_virtual_pole: bool,
    pub(crate) is_boundary: bool,
}

/// Splits a B-Rep `face_id` in its unwrapped 2D `(u, v)` domain against `trim_curves`,
/// returning minimal closed sub-face regions with nested hole loops.
pub fn split_face_in_uv(
    model: &BrepModel,
    face_id: FaceId,
    trim_curves: &[TrimCurveInput],
) -> Result<Vec<TrimmedRegion2d>, BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let (outer_segs, inner_segs, orig_uv_is_ccw) = extract_face_uv_segments(model, face_id)?;
    split_uv_loops_internal(
        &face.surface,
        &outer_segs,
        &inner_segs,
        orig_uv_is_ccw,
        trim_curves,
    )
}

pub(crate) fn split_uv_loops_internal(
    surface: &Surface,
    orig_outer: &[RawUvSeg],
    orig_inners: &[Vec<RawUvSeg>],
    orig_uv_is_ccw: bool,
    trim_curves: &[TrimCurveInput],
) -> Result<Vec<TrimmedRegion2d>, BrepError> {
    if orig_outer.is_empty() {
        return Err(BrepError::DegenerateTopology(
            "cannot split face with empty outer UV loop".to_string(),
        ));
    }

    let (u_dom, v_dom) = compute_uv_bounds(orig_outer)?;
    let uv_span = (u_dom.1 - u_dom.0).max(v_dom.1 - v_dom.0).max(1.0);
    let uv_tol = (1e-7 * uv_span).clamp(1e-10, 1e-6);

    let (per_u, per_v) = surface_periodicity(surface);
    let mut all_segs: Vec<RawUvSeg> = Vec::new();
    all_segs.extend(orig_outer.iter().cloned());
    for inner in orig_inners {
        all_segs.extend(inner.iter().cloned());
    }

    // Map every 3D trimming curve into continuous unwrapped (u, v) segments inside the domain.
    for tc in trim_curves {
        let sing_pieces = split_at_surface_singularities(surface, &tc.curve3d, tc.t_range)?;
        let mut pieces = Vec::with_capacity(sing_pieces.len());
        for (sing_c3, sing_range) in sing_pieces {
            if sing_range.1 - sing_range.0 <= 1e-12 {
                continue;
            }
            pieces.extend(split_at_closed_nurbs_seams(surface, &sing_c3, sing_range)?);
        }
        for (sub_c3, sub_range) in pieces {
            if sub_range.1 - sub_range.0 <= 1e-12 {
                continue;
            }
            let base_pc = match &tc.pcurve_hint {
                Some(hint) if curves_approx_sync(surface, &sub_c3, hint, sub_range)? => {
                    subsegment_curve2d(hint, sub_range.0, sub_range.1)?
                }
                _ => build_synchronized_pcurve(surface, &sub_c3, sub_range, None)?,
            };

            let ((cu0, cu1), (cv0, cv1)) = curve2d_bbox(&base_pc, sub_range)?;
            let ku_range = if per_u {
                period_shift_range(cu0, cu1, u_dom.0 - 1e-3, u_dom.1 + 1e-3)
            } else {
                0..=0
            };
            let kv_range = if per_v {
                period_shift_range(cv0, cv1, v_dom.0 - 1e-3, v_dom.1 + 1e-3)
            } else {
                0..=0
            };

            for ku in ku_range {
                let du = (ku as f64) * TAU;
                for kv in kv_range.clone() {
                    let dv = (kv as f64) * TAU;
                    let pc = shift_curve2d(&base_pc, du, dv);
                    let start_uv = pc.eval(sub_range.0)?;
                    let end_uv = pc.eval(sub_range.1)?;
                    all_segs.push(RawUvSeg {
                        curve3d: Some(sub_c3.clone()),
                        t_range: sub_range,
                        pcurve: pc,
                        start_uv,
                        end_uv,
                        is_virtual_pole: false,
                        is_boundary: false,
                    });
                }
            }
        }
    }

    let split_segs =
        intersect_and_filter_uv_segments(surface, &all_segs, orig_outer, orig_inners, uv_tol)?;
    if split_segs.is_empty() {
        return Ok(Vec::new());
    }

    dcel_extract_regions(
        surface,
        &split_segs,
        orig_outer,
        orig_inners,
        orig_uv_is_ccw,
        uv_tol,
    )
}

pub(crate) fn surface_periodicity(surface: &Surface) -> (bool, bool) {
    match surface {
        Surface::Cylinder { .. } | Surface::Cone { .. } | Surface::Sphere { .. } => (true, false),
        Surface::Torus { .. } => (true, true),
        Surface::Plane { .. } | Surface::Nurbs(_) => (false, false),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NurbsClosedAxes {
    pub(crate) closed_u: bool,
    pub(crate) closed_v: bool,
    pub(crate) u_dom: (f64, f64),
    pub(crate) v_dom: (f64, f64),
}

impl NurbsClosedAxes {
    #[inline]
    pub(crate) fn axes(self) -> [(usize, bool, (f64, f64)); 2] {
        [
            (0, self.closed_u, self.u_dom),
            (1, self.closed_v, self.v_dom),
        ]
    }
}

pub(crate) fn nurbs_closed_axes(ns: &NurbsSurface) -> NurbsClosedAxes {
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let u_span = u1 - u0;
    let v_span = v1 - v0;
    let closed_u = [0.25, 0.5, 0.75].iter().all(|&f| {
        let v = v0 + f * v_span;
        matches!((ns.eval(u0, v), ns.eval(u1, v)), (Ok(a), Ok(b)) if norm3(sub3(a, b)) < 1e-7)
    });
    let closed_v = [0.25, 0.5, 0.75].iter().all(|&f| {
        let u = u0 + f * u_span;
        matches!((ns.eval(u, v0), ns.eval(u, v1)), (Ok(a), Ok(b)) if norm3(sub3(a, b)) < 1e-7)
    });
    NurbsClosedAxes {
        closed_u,
        closed_v,
        u_dom: (u0, u1),
        v_dom: (v0, v1),
    }
}

#[inline]
fn snap_nurbs_seam(val: f64, neighbor: f64, d0: f64, d1: f64, span: f64) -> f64 {
    let tol = 1e-5 * span;
    let mid = 0.5 * (d0 + d1);
    // Clamp across-seam projection jumps (e.g. 0.996 -> +2.1e-5) onto the matching seam side.
    if (val - neighbor).abs() > 0.5 * span {
        if (val - d0).abs() < 0.1 * span && neighbor >= mid {
            return d1;
        }
        if (val - d1).abs() < 0.1 * span && neighbor <= mid {
            return d0;
        }
    }
    if (val - d0).abs() <= tol && (d1 - neighbor).abs() < (val - neighbor).abs() {
        d1
    } else if (val - d1).abs() <= tol && (d0 - neighbor).abs() < (val - neighbor).abs() {
        d0
    } else {
        val
    }
}

/// Unwraps a continuous sequence of `(u, v)` coordinates across periodic `TAU` seams,
/// preserving `pts[0]` and snapping subsequent closed NURBS seam samples
/// (`u_min` / `u_max` or `v_min` / `v_max`) to the side continuous with `pts[i - 1]`.
pub fn unwrap_periodic_uv_sequence(surface: &Surface, pts: &mut [[f64; 2]]) {
    let (per_u, per_v) = surface_periodicity(surface);
    if per_u || per_v {
        let mut prev: Option<[f64; 2]> = None;
        for uv in pts.iter_mut() {
            if let Some(p) = prev {
                if per_u {
                    uv[0] = wrap_near(uv[0], p[0]);
                }
                if per_v {
                    uv[1] = wrap_near(uv[1], p[1]);
                }
            }
            prev = Some(*uv);
        }
        return;
    }
    if let Surface::Nurbs(ns) = surface
        && pts.len() >= 2
    {
        let closed_axes = nurbs_closed_axes(ns);
        for (ax, closed, (d0, d1)) in closed_axes.axes() {
            if !closed {
                continue;
            }
            let span = d1 - d0;
            for i in 1..pts.len() {
                pts[i][ax] = snap_nurbs_seam(pts[i][ax], pts[i - 1][ax], d0, d1, span);
            }
        }
    }
}

#[inline]
pub(crate) fn wrap_near(val: f64, target: f64) -> f64 {
    let k = ((target - val) / TAU).round();
    val + k * TAU
}

fn period_shift_range(
    c_min: f64,
    c_max: f64,
    d_min: f64,
    d_max: f64,
) -> std::ops::RangeInclusive<i32> {
    let k_lo = ((d_min - c_max) / TAU).floor() as i32;
    let k_hi = ((d_max - c_min) / TAU).ceil() as i32;
    k_lo..=k_hi
}

fn curves_approx_sync(
    surface: &Surface,
    curve3d: &Curve,
    pc: &Curve2d,
    t_range: (f64, f64),
) -> Result<bool, BrepError> {
    if let Curve2d::Nurbs(nc) = pc {
        let (d0, d1) = nc.domain();
        if t_range.0 < d0 - 1e-11 || t_range.1 > d1 + 1e-11 {
            return Ok(false);
        }
    }
    let sync_tol = crate::ssi::RESIDUAL_TOL;
    for k in 0..=12 {
        let t = if k == 12 {
            t_range.1
        } else {
            t_range.0 + (t_range.1 - t_range.0) * ((k as f64) / 12.0)
        };
        let Ok(uv) = pc.eval(t) else {
            return Ok(false);
        };
        let Ok(p_surf) = surface.try_eval(uv[0], uv[1]) else {
            return Ok(false);
        };
        let p_curve = curve3d.try_eval(t)?;
        if norm3(sub3(p_surf, p_curve)) > sync_tol {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) type UnwrappedFaceLoops = (Vec<Vec<[f64; 2]>>, ParameterDomain2d, bool);
pub(crate) type ExtractedFaceUvLoops = (Vec<RawUvSeg>, Vec<Vec<RawUvSeg>>, bool);
pub(crate) type SignedUvLoopEntry = (Vec<RawUvSeg>, f64);
type SplitCurvePieces = Vec<(Curve, (f64, f64))>;
type DcelCyclesResult = (Vec<Vec<(usize, bool)>>, Vec<usize>);

/// Unwrapped 2D `(u, v)` boundary loops with orientation signs preserving original pcurves.
#[derive(Debug, Clone)]
pub(crate) struct SignedFaceUvLoops {
    /// Outer loop UV segments in original traversal order.
    pub(crate) outer: Vec<RawUvSeg>,
    /// Multiplier (`+1.0` if CCW in UV, `-1.0` if CW) to orient `outer` counter-clockwise.
    pub(crate) outer_sign: f64,
    /// Interior hole loops paired with orientation sign (`+1.0` if CW in UV, `-1.0` if CCW).
    pub(crate) inners: Vec<SignedUvLoopEntry>,
    /// 2D parameter-space bounding domain of the outer loop.
    pub(crate) uv_bounds: ParameterDomain2d,
}

/// Returns unwrapped 2D boundary loops, 2D bounding domain, and original CCW orientation flag.
pub(crate) fn face_uv_loops_unwrapped(
    model: &BrepModel,
    face_id: FaceId,
) -> Result<UnwrappedFaceLoops, BrepError> {
    let (outer, inners, orig_ccw) = extract_face_uv_segments(model, face_id)?;
    let dom = compute_uv_bounds(&outer)?;
    let mut polys = Vec::with_capacity(1 + inners.len());
    polys.push(sample_uv_segs_polygon(&outer)?);
    for inner in &inners {
        polys.push(sample_uv_segs_polygon(inner)?);
    }
    Ok((polys, dom, orig_ccw))
}

/// Extracts unwrapped 2D `(u, v)` loops for `face_id` with signed orientation multipliers
/// so UV integrals keep original [`Curve2d`] segments without reversing circular pcurves.
pub(crate) fn extract_face_uv_loops_signed(
    model: &BrepModel,
    face_id: FaceId,
) -> Result<SignedFaceUvLoops, BrepError> {
    let face = model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;

    let extract_checked_loop =
        |lid: LoopId, label: &str| -> Result<(Vec<RawUvSeg>, f64), BrepError> {
            let segs = extract_single_loop_uv_segments(model, &face.surface, lid)?;
            let area = loop_signed_area_raw(&segs)?;
            if !area.is_finite() || area.abs() <= 1e-14 {
                return Err(BrepError::DegenerateTopology(format!(
                    "face {face_id:?} has degenerate zero-area UV {label} loop"
                )));
            }
            Ok((segs, area))
        };

    let (outer, area) = extract_checked_loop(face.outer_loop, "outer")?;
    let outer_sign = if area > 0.0 { 1.0 } else { -1.0 };

    let mut inners = Vec::with_capacity(face.inner_loops.len());
    for &in_lid in &face.inner_loops {
        let (inner, in_area) = extract_checked_loop(in_lid, "inner")?;
        let in_sign = if in_area < 0.0 { 1.0 } else { -1.0 };
        inners.push((inner, in_sign));
    }

    let uv_bounds = compute_uv_bounds(&outer)?;
    Ok(SignedFaceUvLoops {
        outer,
        outer_sign,
        inners,
        uv_bounds,
    })
}

/// Extracts `outer_loop` and `inner_loops` normalized to CCW outer / CW inner in 2D `(u, v)`.
pub(crate) fn extract_face_uv_segments(
    model: &BrepModel,
    face_id: FaceId,
) -> Result<ExtractedFaceUvLoops, BrepError> {
    let signed = extract_face_uv_loops_signed(model, face_id)?;
    let mut outer = signed.outer;
    let orig_uv_is_ccw = signed.outer_sign > 0.0;
    if !orig_uv_is_ccw {
        reverse_raw_loop(&mut outer)?;
    }

    let mut inners = Vec::with_capacity(signed.inners.len());
    for (mut inner, in_sign) in signed.inners {
        if in_sign < 0.0 {
            reverse_raw_loop(&mut inner)?;
        }
        inners.push(inner);
    }

    Ok((outer, inners, orig_uv_is_ccw))
}

fn extract_single_loop_uv_segments(
    model: &BrepModel,
    surface: &Surface,
    loop_id: LoopId,
) -> Result<Vec<RawUvSeg>, BrepError> {
    let ces = model.loop_coedges(loop_id)?;
    let (per_u, per_v) = surface_periodicity(surface);
    let nurbs_closed = match surface {
        Surface::Nurbs(ns) => Some(nurbs_closed_axes(ns)),
        _ => None,
    };
    let mut raw: Vec<RawUvSeg> = Vec::with_capacity(ces.len() + 2);
    let mut prev_end_uv: Option<[f64; 2]> = None;

    for &ce_id in &ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let t_range = edge.t_range;
        let t_start = if ce.sense { t_range.0 } else { t_range.1 };

        let mut pc = match &ce.pcurve {
            Some(existing)
                if curves_approx_sync(surface, &edge.curve, existing, t_range)?
                    && pcurve_matches_nurbs_seam_hint(
                        nurbs_closed,
                        existing,
                        t_start,
                        prev_end_uv,
                    )? =>
            {
                existing.clone()
            }
            _ => build_synchronized_pcurve_anchored(
                surface,
                &edge.curve,
                t_range,
                prev_end_uv,
                ce.sense,
            )?,
        };

        let uv_s = pc.eval(t_start)?;

        if let Some(pe) = prev_end_uv {
            let at_pole_jump = is_singular_uv(surface, pe) && is_singular_uv(surface, uv_s);
            if !at_pole_jump {
                let du = if per_u {
                    let shifted = wrap_near(uv_s[0], pe[0]);
                    shifted - uv_s[0]
                } else {
                    0.0
                };
                let dv = if per_v {
                    let shifted = wrap_near(uv_s[1], pe[1]);
                    shifted - uv_s[1]
                } else {
                    0.0
                };
                if du.abs() > 1e-6 || dv.abs() > 1e-6 {
                    pc = shift_curve2d(&pc, du, dv);
                }
            } else if (uv_s[0] - pe[0]).hypot(uv_s[1] - pe[1]) > 1e-7 {
                // Insert virtual pole/apex horizontal segment to close the 2D UV loop cleanly.
                let dir = [uv_s[0] - pe[0], uv_s[1] - pe[1]];
                raw.push(RawUvSeg {
                    curve3d: None,
                    t_range: (0.0, 1.0),
                    pcurve: Curve2d::Line { origin: pe, dir },
                    start_uv: pe,
                    end_uv: uv_s,
                    is_virtual_pole: true,
                    is_boundary: true,
                });
            }
        }

        // Orient each segment forward along the loop traversal (`start_uv -> end_uv`).
        let seg = orient_raw_seg(&edge.curve, t_range, &pc, ce.sense)?;
        prev_end_uv = Some(seg.end_uv);
        raw.push(seg);
    }

    // Close trailing virtual pole/apex gap back to first segment if needed.
    if let (Some(first), Some(last)) = (raw.first(), raw.last()) {
        let first_start = first.start_uv;
        let last_end = last.end_uv;
        let gap = (first_start[0] - last_end[0]).hypot(first_start[1] - last_end[1]);
        if gap > 1e-7 && is_singular_uv(surface, last_end) && is_singular_uv(surface, first_start) {
            let dir = [first_start[0] - last_end[0], first_start[1] - last_end[1]];
            raw.push(RawUvSeg {
                curve3d: None,
                t_range: (0.0, 1.0),
                pcurve: Curve2d::Line {
                    origin: last_end,
                    dir,
                },
                start_uv: last_end,
                end_uv: first_start,
                is_virtual_pole: true,
                is_boundary: true,
            });
        }
    }

    Ok(raw)
}

fn orient_raw_seg(
    curve3d: &Curve,
    t_range: (f64, f64),
    pc: &Curve2d,
    sense: bool,
) -> Result<RawUvSeg, BrepError> {
    if sense {
        return Ok(RawUvSeg {
            curve3d: Some(curve3d.clone()),
            t_range,
            pcurve: pc.clone(),
            start_uv: pc.eval(t_range.0)?,
            end_uv: pc.eval(t_range.1)?,
            is_virtual_pole: false,
            is_boundary: true,
        });
    }
    let (rev_c3, rev_pc, rev_range) = reverse_curve_pair(curve3d, pc, t_range)?;
    let start_uv = rev_pc.eval(rev_range.0)?;
    let end_uv = rev_pc.eval(rev_range.1)?;
    Ok(RawUvSeg {
        curve3d: Some(rev_c3),
        t_range: rev_range,
        pcurve: rev_pc,
        start_uv,
        end_uv,
        is_virtual_pole: false,
        is_boundary: true,
    })
}

pub(crate) fn reverse_curve_pair(
    curve3d: &Curve,
    pc: &Curve2d,
    t_range: (f64, f64),
) -> Result<(Curve, Curve2d, (f64, f64)), BrepError> {
    let (t0, t1) = t_range;
    let sum_t = t0 + t1;
    let (rev_c3, rev_range) = match curve3d {
        Curve::Line { origin, dir } => {
            let new_origin = add3(*origin, scale3(*dir, sum_t));
            let new_dir = scale3(*dir, -1.0);
            (
                Curve::Line {
                    origin: new_origin,
                    dir: new_dir,
                },
                (t0, t1),
            )
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            // C(t) = center + r*(cos(t)*ref_dir + sin(t)*(axis x ref_dir)).
            // Flip axis -> -axis and rotate ref_dir by sum_t so C_rev(u) = C(sum_t - u).
            let v_dir = cross3(*axis, *ref_dir);
            let (ss, cs) = sum_t.sin_cos();
            let new_ref = add3(scale3(*ref_dir, cs), scale3(v_dir, ss));
            let new_axis = scale3(*axis, -1.0);
            (
                Curve::Circle {
                    center: *center,
                    axis: new_axis,
                    ref_dir: new_ref,
                    radius: *radius,
                },
                (t0, t1),
            )
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            // Only reparameterize if sum_t == 0 or via NURBS / exact shifted ellipse?
            // Notice: for general sum_t on Ellipse, cos(sum_t - u) mixes major & minor!
            // Interpolating or fitting shifted NURBS or using shifted parametric if needed:
            let minor_dir = cross3(*axis, *major_dir);
            let n = 65usize;
            let mut pts = Vec::with_capacity(n);
            let mut ts = Vec::with_capacity(n);
            for k in 0..n {
                let u = t0 + (t1 - t0) * ((k as f64) / ((n - 1) as f64));
                let t = sum_t - u;
                let (s, c) = t.sin_cos();
                let p = add3(
                    *center,
                    add3(
                        scale3(*major_dir, *major_radius * c),
                        scale3(minor_dir, *minor_radius * s),
                    ),
                );
                pts.push(p);
                ts.push(u);
            }
            let nc3 = interpolate_3d_with_params(&pts, &ts, 3)?;
            (Curve::Nurbs(nc3), (t0, t1))
        }
        Curve::Nurbs(nc) => {
            let sub = subsegment_nurbs3(nc, t0, t1)?;
            let rev = sub.reverse();
            let dom = rev.domain();
            let rev_pc = reverse_curve2d_to_range(pc, t_range, dom)?;
            return Ok((Curve::Nurbs(rev), rev_pc, dom));
        }
    };

    let rev_pc = reverse_curve2d_to_range(pc, t_range, rev_range)?;
    Ok((rev_c3, rev_pc, rev_range))
}

fn reverse_curve2d_to_range(
    pc: &Curve2d,
    orig_range: (f64, f64),
    target_range: (f64, f64),
) -> Result<Curve2d, BrepError> {
    let (t0, t1) = orig_range;
    let (u0, u1) = target_range;
    match pc {
        Curve2d::Line { origin, dir } => {
            let p_start = [origin[0] + t1 * dir[0], origin[1] + t1 * dir[1]];
            let p_end = [origin[0] + t0 * dir[0], origin[1] + t0 * dir[1]];
            let du = u1 - u0;
            let new_dir = [(p_end[0] - p_start[0]) / du, (p_end[1] - p_start[1]) / du];
            let new_origin = [p_start[0] - u0 * new_dir[0], p_start[1] - u0 * new_dir[1]];
            Ok(Curve2d::Line {
                origin: new_origin,
                dir: new_dir,
            })
        }
        Curve2d::Circle { .. } | Curve2d::Nurbs(_) => {
            if let Curve2d::Nurbs(nc2) = pc {
                let sub = subsegment_nurbs2(nc2, t0, t1)?;
                let rev = sub.reverse();
                let (d0, d1) = rev.domain();
                if u0 >= d0 && u1 <= d1 && (d0 - u0).abs() <= 1e-12 && (d1 - u1).abs() <= 1e-12 {
                    return Ok(Curve2d::Nurbs(rev));
                }
            }
            let u_span = u1 - u0;
            if !u_span.is_finite() || u_span <= 0.0 {
                return Err(BrepError::DegenerateTopology(format!(
                    "invalid target_range {target_range:?} in reverse_curve2d_to_range"
                )));
            }
            let mut n = 65usize;
            for attempt in 0..3 {
                let mut pts = Vec::with_capacity(n);
                let mut ts = Vec::with_capacity(n);
                for k in 0..n {
                    let frac = (k as f64) / ((n - 1) as f64);
                    let (t, u) = if k == 0 {
                        (t1, u0)
                    } else if k + 1 == n {
                        (t0, u1)
                    } else {
                        (t1 - frac * (t1 - t0), u0 + frac * u_span)
                    };
                    pts.push(pc.eval(t)?);
                    ts.push(u);
                }
                let nc2 = interpolate_2d_with_params(&pts, &ts, 3)?;
                if attempt == 2 {
                    return Ok(Curve2d::Nurbs(nc2));
                }
                let mut max_err = 0.0_f64;
                for w in ts.windows(2) {
                    let um = 0.5 * (w[0] + w[1]);
                    let frac = (um - u0) / u_span;
                    let tm = t1 - frac * (t1 - t0);
                    let p_fit = nc2.eval(um)?;
                    let p_ref = pc.eval(tm)?;
                    max_err = max_err.max((p_fit[0] - p_ref[0]).hypot(p_fit[1] - p_ref[1]));
                }
                if max_err <= 1e-9 {
                    return Ok(Curve2d::Nurbs(nc2));
                }
                n = n * 2 - 1;
            }
            Err(BrepError::Nurbs(
                "failed to reverse 2D pcurve within tolerance".to_string(),
            ))
        }
    }
}

fn reverse_raw_loop(loop_segs: &mut [RawUvSeg]) -> Result<(), BrepError> {
    loop_segs.reverse();
    for seg in loop_segs.iter_mut() {
        if seg.is_virtual_pole {
            let origin = seg.end_uv;
            let dir = [
                seg.start_uv[0] - seg.end_uv[0],
                seg.start_uv[1] - seg.end_uv[1],
            ];
            seg.start_uv = origin;
            seg.end_uv = [origin[0] + dir[0], origin[1] + dir[1]];
            seg.pcurve = Curve2d::Line { origin, dir };
        } else if let Some(c3) = &seg.curve3d {
            let (rc3, rpc, rr) = reverse_curve_pair(c3, &seg.pcurve, seg.t_range)?;
            seg.curve3d = Some(rc3);
            seg.pcurve = rpc;
            seg.t_range = rr;
            std::mem::swap(&mut seg.start_uv, &mut seg.end_uv);
        }
    }
    Ok(())
}

fn is_singular_uv(surface: &Surface, uv: [f64; 2]) -> bool {
    match surface {
        Surface::Sphere { .. } => uv[1].abs() >= FRAC_PI_2 - 1e-7,
        Surface::Cone { .. } => uv[1].abs() <= 1e-7,
        _ => false,
    }
}

fn split_at_surface_singularities(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
) -> Result<SplitCurvePieces, BrepError> {
    let (t0, t1) = t_range;
    if !matches!(surface, Surface::Sphere { .. } | Surface::Cone { .. }) {
        return Ok(vec![(curve.clone(), t_range)]);
    }

    let n_probe = 64usize;
    let mut split_ts = Vec::new();
    let dt = (t1 - t0) / (n_probe as f64);

    let eval_rho = |t: f64| -> Result<f64, BrepError> {
        let p = curve.try_eval(t)?;
        match surface {
            Surface::Sphere { center, axis, .. } => {
                let d = sub3(p, *center);
                let z = dot3(d, *axis);
                Ok(norm3(sub3(d, scale3(*axis, z))))
            }
            Surface::Cone { apex, .. } => Ok(norm3(sub3(p, *apex))),
            _ => Ok(1.0),
        }
    };

    let tol_sing = 1e-7;
    let mut pp_t = t0;
    let mut prev_t = t0;
    let mut prev_rho = eval_rho(t0)?;
    for k in 1..=n_probe {
        let t = if k == n_probe {
            t1
        } else {
            t0 + (k as f64) * dt
        };
        let rho = eval_rho(t)?;
        if k > 1 && prev_rho < tol_sing && prev_t > t0 + 1e-9 && prev_t < t1 - 1e-9 {
            split_ts.push(prev_t);
        } else if rho > prev_rho {
            // Check local minimum between pp_t and t via golden section.
            let lo = pp_t.max(t0);
            let hi = t.min(t1);
            if let Ok((t_min, r_min)) = minimize_scalar(lo, hi, &eval_rho)
                && r_min < tol_sing
                && t_min > t0 + 1e-9
                && t_min < t1 - 1e-9
            {
                split_ts.push(t_min);
            }
        }
        pp_t = prev_t;
        prev_t = t;
        prev_rho = rho;
    }

    split_curve_at_params(curve, t_range, split_ts, 1e-9)
}

fn split_at_closed_nurbs_seams(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
) -> Result<SplitCurvePieces, BrepError> {
    let Surface::Nurbs(ns) = surface else {
        return Ok(vec![(curve.clone(), t_range)]);
    };
    let closed_axes = nurbs_closed_axes(ns);
    if !closed_axes.closed_u && !closed_axes.closed_v {
        return Ok(vec![(curve.clone(), t_range)]);
    }

    let (t0, t1) = t_range;
    let t_span = t1 - t0;
    let n_probe = 65usize;
    let mut ts = Vec::with_capacity(n_probe);
    let mut uvs = Vec::with_capacity(n_probe);
    for k in 0..n_probe {
        let frac = (k as f64) / ((n_probe - 1) as f64);
        let t = if k + 1 == n_probe {
            t1
        } else {
            t0 + frac * t_span
        };
        let p3 = curve.try_eval(t)?;
        let (u, v) = surface.uv_project(p3)?;
        ts.push(t);
        uvs.push([u, v]);
    }

    let end_guard = 2e-7 * t_span;
    let mut split_ts = Vec::new();
    for (ax, closed, (d0, d1)) in closed_axes.axes() {
        if !closed {
            continue;
        }
        let span = d1 - d0;
        let mid = 0.5 * (d0 + d1);
        let noise_tol = 1e-9 * span;
        let iso = if ax == 0 {
            ns.isocurve_u(d0)?
        } else {
            ns.isocurve_v(d0)?
        };
        let eval_seam_dist = |t: f64| -> Result<f64, BrepError> {
            let p = curve.try_eval(t)?;
            let (_, _, dist) = iso.project_point(p, 1e-12)?;
            Ok(dist)
        };
        for k in 1..n_probe {
            let u_prev = uvs[k - 1][ax];
            let u_curr = uvs[k][ax];
            if (u_curr - u_prev).abs() <= 0.5 * span {
                continue;
            }
            let noise_prev = (u_prev - d0).abs() <= noise_tol || (u_prev - d1).abs() <= noise_tol;
            let noise_curr = (u_curr - d0).abs() <= noise_tol || (u_curr - d1).abs() <= noise_tol;
            if noise_prev && noise_curr && eval_seam_dist(0.5 * (ts[k - 1] + ts[k]))? <= 1e-9 {
                continue;
            }
            let bisected = bisect_closed_nurbs_seam(
                surface,
                curve,
                ax,
                mid,
                (ts[k - 1], ts[k]),
                (u_prev >= mid, u_curr >= mid),
            )?;
            let t_seam_opt = match bisected {
                Some(t) if eval_seam_dist(t)? <= 1e-3 => Some(t),
                _ => match minimize_scalar(ts[k - 1], ts[k], &eval_seam_dist) {
                    Ok((t, dist_min)) if dist_min <= 1e-3 => Some(t),
                    _ => None,
                },
            };
            if let Some(t_seam) = t_seam_opt
                && t_seam > t0 + end_guard
                && t_seam < t1 - end_guard
            {
                split_ts.push(t_seam);
            }
        }
    }

    split_curve_at_params(curve, t_range, split_ts, end_guard)
}

/// Refines a closed-axis UV projection transition `[lo, hi]` by bisection so split endpoints
/// match `surface.uv_project` on both sides of the periodic NURBS seam.
fn bisect_closed_nurbs_seam(
    surface: &Surface,
    curve: &Curve,
    ax: usize,
    mid: f64,
    bounds: (f64, f64),
    sides: (bool, bool),
) -> Result<Option<f64>, BrepError> {
    let (mut lo, mut hi) = bounds;
    let (lo_hi, hi_hi) = sides;
    if lo_hi == hi_hi || hi <= lo {
        return Ok(None);
    }
    for _ in 0..56 {
        let m = 0.5 * (lo + hi);
        if m == lo || m == hi {
            break;
        }
        let p_m = curve.try_eval(m)?;
        let (u_m, v_m) = surface.uv_project(p_m)?;
        let coord_m = if ax == 0 { u_m } else { v_m };
        if (coord_m >= mid) == lo_hi {
            lo = m;
        } else {
            hi = m;
        }
    }
    Ok(Some(0.5 * (lo + hi)))
}

fn split_curve_at_params(
    curve: &Curve,
    t_range: (f64, f64),
    mut split_ts: Vec<f64>,
    min_end_gap: f64,
) -> Result<SplitCurvePieces, BrepError> {
    if split_ts.is_empty() {
        return Ok(vec![(curve.clone(), t_range)]);
    }
    let (t0, t1) = t_range;
    split_ts.sort_by(f64::total_cmp);
    split_ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-8 * (t1 - t0));

    let mut params = Vec::with_capacity(split_ts.len() + 2);
    params.push(t0);
    for t in split_ts {
        if t > t0 + min_end_gap && t < t1 - min_end_gap {
            params.push(t);
        }
    }
    params.push(t1);
    if params.len() <= 2 {
        return Ok(vec![(curve.clone(), t_range)]);
    }

    let mut out = Vec::with_capacity(params.len() - 1);
    for w in params.windows(2) {
        let sc = subsegment_curve3d(curve, w[0], w[1])?;
        out.push((sc, (w[0], w[1])));
    }
    Ok(out)
}

fn minimize_scalar(
    mut a: f64,
    mut b: f64,
    f: &impl Fn(f64) -> Result<f64, BrepError>,
) -> Result<(f64, f64), BrepError> {
    const PHI: f64 = 0.618_033_988_749_894_9;
    let mut x1 = b - PHI * (b - a);
    let mut x2 = a + PHI * (b - a);
    let mut f1 = f(x1)?;
    let mut f2 = f(x2)?;
    for _ in 0..40 {
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - PHI * (b - a);
            f1 = f(x1)?;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + PHI * (b - a);
            f2 = f(x2)?;
        }
    }
    let xm = 0.5 * (a + b);
    Ok((xm, f(xm)?))
}

/// Builds a parameter-synchronized 2D `(u, v)` curve matching `curve.eval(t)` across `t_range`.
pub(crate) fn build_synchronized_pcurve(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    start_uv_hint: Option<[f64; 2]>,
) -> Result<Curve2d, BrepError> {
    build_synchronized_pcurve_anchored(surface, curve, t_range, start_uv_hint, true)
}

fn pcurve_matches_nurbs_seam_hint(
    nurbs_closed: Option<NurbsClosedAxes>,
    pc: &Curve2d,
    t_start: f64,
    prev_end_uv: Option<[f64; 2]>,
) -> Result<bool, BrepError> {
    let (Some(closed_axes), Some(pe)) = (nurbs_closed, prev_end_uv) else {
        return Ok(true);
    };
    if !closed_axes.closed_u && !closed_axes.closed_v {
        return Ok(true);
    }
    let uv_s = pc.eval(t_start)?;
    for (ax, closed, (d0, d1)) in closed_axes.axes() {
        if closed && snap_nurbs_seam(uv_s[ax], pe[ax], d0, d1, d1 - d0) != uv_s[ax] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn align_nurbs_seam_start(
    uvs: &mut [[f64; 2]],
    closed_axes: NurbsClosedAxes,
    uv_hint: Option<[f64; 2]>,
) {
    if uvs.is_empty() {
        return;
    }
    for (ax, closed, (d0, d1)) in closed_axes.axes() {
        if !closed {
            continue;
        }
        let span = d1 - d0;
        let tol = 1e-5 * span;
        let mid = 0.5 * (d0 + d1);
        let strict_interior = uvs
            .iter()
            .skip(1)
            .map(|p| p[ax])
            .find(|&val| (val - d0).abs() > tol && (val - d1).abs() > tol);
        if let Some(prev) = uv_hint {
            let cand = snap_nurbs_seam(uvs[0][ax], prev[ax], d0, d1, span);
            uvs[0][ax] = match strict_interior {
                Some(int_v) if (cand - int_v).abs() > 0.5 * span => {
                    snap_nurbs_seam(uvs[0][ax], int_v, d0, d1, span)
                }
                _ => cand,
            };
        } else {
            let interior = strict_interior.or_else(|| {
                uvs.iter()
                    .skip(1)
                    .map(|p| p[ax])
                    .filter(|&val| {
                        (val - d0).abs() > 1e-12 * span && (val - d1).abs() > 1e-12 * span
                    })
                    .min_by(|a, b| (a - mid).abs().total_cmp(&(b - mid).abs()))
            });
            if let Some(int_v) = interior {
                uvs[0][ax] = snap_nurbs_seam(uvs[0][ax], int_v, d0, d1, span);
            }
        }
    }
}

fn nurbs2_midpoints_in_surface_domain(surface: &Surface, nc2: &NurbsCurve2d, ts: &[f64]) -> bool {
    let Surface::Nurbs(ns) = surface else {
        return true;
    };
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let in_dom = |uv: [f64; 2]| {
        uv[0] >= u0 - 1e-12 && uv[0] <= u1 + 1e-12 && uv[1] >= v0 - 1e-12 && uv[1] <= v1 + 1e-12
    };
    for &t in ts.first().into_iter().chain(ts.last()) {
        let Ok(uv) = nc2.eval(t) else {
            return false;
        };
        if !in_dom(uv) {
            return false;
        }
    }
    for w in ts.windows(2) {
        let tm = 0.5 * (w[0] + w[1]);
        let Ok(uv) = nc2.eval(tm) else {
            return false;
        };
        if !in_dom(uv) {
            return false;
        }
    }
    true
}

fn clamp_nurbs2_to_surface_domain(
    surface: &Surface,
    nc2: NurbsCurve2d,
) -> Result<NurbsCurve2d, BrepError> {
    let Surface::Nurbs(ns) = surface else {
        return Ok(nc2);
    };
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let ctrl = nc2.control_points();
    let out_of_domain = ctrl.iter().any(|&[wu, wv, w]| {
        let u = wu / w;
        let v = wv / w;
        u < u0 || u > u1 || v < v0 || v > v1
    });
    if !out_of_domain {
        return Ok(nc2);
    }
    let clamped: Vec<[f64; 3]> = ctrl
        .iter()
        .map(|&[wu, wv, w]| {
            let uc = (wu / w).clamp(u0, u1);
            let vc = (wv / w).clamp(v0, v1);
            [uc * w, vc * w, w]
        })
        .collect();
    Ok(NurbsCurve2d::new(
        nc2.degree(),
        nc2.knots().to_vec(),
        clamped,
    )?)
}

fn build_synchronized_pcurve_anchored(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    uv_hint: Option<[f64; 2]>,
    hint_at_t0: bool,
) -> Result<Curve2d, BrepError> {
    let (t0, t1) = t_range;
    if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
        return Err(BrepError::DegenerateTopology(format!(
            "invalid t_range {t_range:?} in build_synchronized_pcurve"
        )));
    }

    if matches!(surface, Surface::Plane { .. })
        && let Some(pc) = crate::ssi::plane_pcurve_conic(surface, curve)?
    {
        let check_ts: [f64; 13] = std::array::from_fn(|k| {
            if k == 12 {
                t1
            } else {
                t0 + (t1 - t0) * ((k as f64) / 12.0)
            }
        });
        let exact_cand = match pc {
            Curve2d::Line { .. } | Curve2d::Circle { .. } => {
                (max_pcurve_3d_err(surface, curve, &pc, &check_ts)? <= 1e-10).then_some(pc)
            }
            Curve2d::Nurbs(nc) => {
                let (d0, d1) = nc.domain();
                if t0 >= d0 && t1 <= d1 {
                    let sub = subsegment_nurbs2(&nc, t0, t1)?;
                    let (sd0, sd1) = sub.domain();
                    let sub_pc = Curve2d::Nurbs(sub);
                    (t0 >= sd0
                        && t1 <= sd1
                        && max_pcurve_3d_err(surface, curve, &sub_pc, &check_ts)? <= 1e-10)
                        .then_some(sub_pc)
                } else {
                    None
                }
            }
        };
        if let Some(cand) = exact_cand {
            return Ok(cand);
        }
    }

    let (per_u, per_v) = surface_periodicity(surface);
    let nurbs_closed = match surface {
        Surface::Nurbs(ns) => Some(nurbs_closed_axes(ns)),
        _ => None,
    };
    let mut n_samples = match curve {
        Curve::Line { .. } => 9usize,
        Curve::Circle { .. } | Curve::Ellipse { .. } => 33usize,
        Curve::Nurbs(nc) => (nc.num_control_points() * 2 + 1).clamp(17, 65),
    };

    for _attempt in 0..6 {
        let mut ts = Vec::with_capacity(n_samples);
        let mut uvs = Vec::with_capacity(n_samples);

        for k in 0..n_samples {
            let frac = (k as f64) / ((n_samples - 1) as f64);
            let t = if k + 1 == n_samples {
                t1
            } else {
                t0 + frac * (t1 - t0)
            };
            ts.push(t);
            let p3 = curve.try_eval(t)?;
            let mut uv = project_singular_aware(surface, curve, t, t_range, p3)?;
            let is_hint_sample = if hint_at_t0 {
                k == 0
            } else {
                k + 1 == n_samples
            };
            if is_hint_sample && let Some(prev) = uv_hint {
                if per_u {
                    uv[0] = wrap_near(uv[0], prev[0]);
                }
                if per_v {
                    uv[1] = wrap_near(uv[1], prev[1]);
                }
            }
            uvs.push(uv);
        }
        if uv_hint.is_some() && !hint_at_t0 {
            uvs.reverse();
            if let Some(closed_axes) = nurbs_closed {
                align_nurbs_seam_start(&mut uvs, closed_axes, uv_hint);
            }
            unwrap_periodic_uv_sequence(surface, &mut uvs);
            uvs.reverse();
        } else {
            if let Some(closed_axes) = nurbs_closed {
                align_nurbs_seam_start(&mut uvs, closed_axes, uv_hint);
            }
            unwrap_periodic_uv_sequence(surface, &mut uvs);
        }

        // Check if UV trajectory is an exact straight line in parameter space.
        let dt = t1 - t0;
        let du_dt = (uvs[n_samples - 1][0] - uvs[0][0]) / dt;
        let dv_dt = (uvs[n_samples - 1][1] - uvs[0][1]) / dt;
        if du_dt.hypot(dv_dt) > 1e-14 {
            let o2 = [uvs[0][0] - t0 * du_dt, uvs[0][1] - t0 * dv_dt];
            let d2 = [du_dt, dv_dt];
            let mut line_ok = true;
            for (k, &t) in ts.iter().enumerate() {
                let pred = [o2[0] + t * d2[0], o2[1] + t * d2[1]];
                if (pred[0] - uvs[k][0]).hypot(pred[1] - uvs[k][1]) > LINE_FIT_TOL {
                    line_ok = false;
                    break;
                }
            }
            if line_ok {
                let cand = Curve2d::Line {
                    origin: o2,
                    dir: d2,
                };
                if max_pcurve_3d_err(surface, curve, &cand, &ts)? <= 1e-10 {
                    return Ok(cand);
                }
            }
        }

        let deg = 3usize.min(n_samples - 1);
        let raw_nc2 = interpolate_2d_with_params(&uvs, &ts, deg)?;
        let nc2 = if n_samples >= 257 && !nurbs2_midpoints_in_surface_domain(surface, &raw_nc2, &ts)
        {
            clamp_nurbs2_to_surface_domain(surface, raw_nc2)?
        } else {
            raw_nc2
        };
        let cand = Curve2d::Nurbs(nc2);
        let max_err = max_pcurve_3d_err(surface, curve, &cand, &ts)?;
        if max_err <= 1e-9 || n_samples >= 257 {
            return Ok(cand);
        }
        n_samples = (n_samples * 2 - 1).min(257);
    }

    Err(BrepError::Nurbs(
        "failed to build synchronized 2D pcurve within tolerance".to_string(),
    ))
}

fn project_singular_aware(
    surface: &Surface,
    curve: &Curve,
    t: f64,
    t_range: (f64, f64),
    p3: [f64; 3],
) -> Result<[f64; 2], BrepError> {
    let (u, v) = surface.uv_project(p3)?;
    match surface {
        Surface::Sphere { .. } if v.abs() >= FRAC_PI_2 - 1e-7 => {
            let eps = 1e-5 * (t_range.1 - t_range.0);
            let t_in = if (t - t_range.0).abs() < eps {
                (t + eps).min(t_range.1)
            } else {
                (t - eps).max(t_range.0)
            };
            let (u_in, _) = surface.uv_project(curve.try_eval(t_in)?)?;
            Ok([u_in, v.clamp(-FRAC_PI_2, FRAC_PI_2)])
        }
        Surface::Cone { .. } if v.abs() <= 1e-7 => {
            let eps = 1e-5 * (t_range.1 - t_range.0);
            let t_in = if (t - t_range.0).abs() < eps {
                (t + eps).min(t_range.1)
            } else {
                (t - eps).max(t_range.0)
            };
            let (u_in, _) = surface.uv_project(curve.try_eval(t_in)?)?;
            Ok([u_in, 0.0])
        }
        _ => Ok([u, v]),
    }
}

fn max_pcurve_3d_err(
    surface: &Surface,
    curve: &Curve,
    pc: &Curve2d,
    ts: &[f64],
) -> Result<f64, BrepError> {
    let mut max_err = 0.0_f64;
    for w in ts.windows(2) {
        let tm = 0.5 * (w[0] + w[1]);
        let uv = pc.eval(tm)?;
        let Ok(p_surf) = surface.try_eval(uv[0], uv[1]) else {
            return Ok(f64::INFINITY);
        };
        let p_curve = curve.try_eval(tm)?;
        max_err = max_err.max(norm3(sub3(p_surf, p_curve)));
    }
    Ok(max_err)
}

pub(crate) fn averaged_knots_over_params(params: &[f64], degree: usize) -> Vec<f64> {
    let n = params.len();
    let m = n + degree + 1;
    let mut knots = vec![0.0; m];
    let u_min = params[0];
    let u_max = params[n - 1];
    for slot in knots.iter_mut().take(degree + 1) {
        *slot = u_min;
    }
    for slot in knots.iter_mut().skip(n) {
        *slot = u_max;
    }
    for j in 1..(n - degree) {
        let mut sum = 0.0;
        for &p in &params[j..(j + degree)] {
            sum += p;
        }
        knots[j + degree] = sum / (degree as f64);
    }
    knots
}

type BsplineCollocation<const D: usize> = (Vec<f64>, Vec<[f64; D]>, Vec<f64>);

fn solve_bspline_collocation<const D: usize>(
    pts: &[[f64; D]],
    params: &[f64],
    degree: usize,
    err_label: &str,
) -> Result<BsplineCollocation<D>, BrepError> {
    let n = pts.len();
    if n != params.len() || n <= degree || degree == 0 {
        return Err(BrepError::Nurbs(err_label.to_string()));
    }
    let knots = averaged_knots_over_params(params, degree);
    let mut mat = vec![vec![0.0; n]; n];
    for (row_idx, &u) in params.iter().enumerate() {
        let span = find_span(n, degree, u, &knots)?;
        let basis = basis_funs(span, u, degree, &knots)?;
        let base = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[row_idx][base + j] = val;
        }
    }
    let mut rhs = pts.to_vec();
    solve_dense_linear(&mut mat, &mut rhs)?;
    let wts = vec![1.0; n];
    Ok((knots, rhs, wts))
}

pub(crate) fn interpolate_2d_with_params(
    pts: &[[f64; 2]],
    params: &[f64],
    degree: usize,
) -> Result<NurbsCurve2d, BrepError> {
    let (knots, rhs, wts) = solve_bspline_collocation(
        pts,
        params,
        degree,
        "invalid parameter count or degree for 2D B-spline interpolation",
    )?;
    Ok(NurbsCurve2d::from_cartesian_weights(
        degree, knots, &rhs, &wts,
    )?)
}

pub(crate) fn interpolate_3d_with_params(
    pts: &[[f64; 3]],
    params: &[f64],
    degree: usize,
) -> Result<cadr_nurbs::NurbsCurve, BrepError> {
    let (knots, rhs, wts) = solve_bspline_collocation(
        pts,
        params,
        degree,
        "invalid parameter count or degree for 3D B-spline interpolation",
    )?;
    Ok(cadr_nurbs::NurbsCurve::from_cartesian_weights(
        degree, knots, &rhs, &wts,
    )?)
}

pub(crate) fn solve_dense_linear<const D: usize>(
    mat: &mut [Vec<f64>],
    rhs: &mut [[f64; D]],
) -> Result<(), BrepError> {
    let n = mat.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = mat[col][col].abs();
        for (row, r_vals) in mat.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-14 {
            return Err(BrepError::Nurbs(
                "singular collocation matrix in parameter interpolation".to_string(),
            ));
        }
        if piv != col {
            mat.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = mat[col][col];
        for row in (col + 1)..n {
            let factor = mat[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            mat[row][col] = 0.0;
            for k in (col + 1)..n {
                mat[row][k] -= factor * mat[col][k];
            }
            for d in 0..D {
                rhs[row][d] -= factor * rhs[col][d];
            }
        }
    }
    for i in (0..n).rev() {
        for d in 0..D {
            let mut sum = rhs[i][d];
            for j in (i + 1)..n {
                sum -= mat[i][j] * rhs[j][d];
            }
            rhs[i][d] = sum / mat[i][i];
        }
    }
    Ok(())
}

fn subsegment_nurbs2(nc: &NurbsCurve2d, ta: f64, tb: f64) -> Result<NurbsCurve2d, BrepError> {
    let (d0, d1) = nc.domain();
    let span = (d1 - d0).max(1e-12);
    let mut cur = nc.clone();
    if ta > d0 + 1e-11 * span && ta < d1 - 1e-11 * span {
        cur = cur.split(ta)?.1;
    }
    let (c0, c1) = cur.domain();
    if tb > c0 + 1e-11 * span && tb < c1 - 1e-11 * span {
        cur = cur.split(tb)?.0;
    }
    Ok(cur)
}

fn subsegment_nurbs3(
    nc: &cadr_nurbs::NurbsCurve,
    ta: f64,
    tb: f64,
) -> Result<cadr_nurbs::NurbsCurve, BrepError> {
    let (d0, d1) = nc.domain();
    let span = (d1 - d0).max(1e-12);
    let mut cur = nc.clone();
    if ta > d0 + 1e-11 * span && ta < d1 - 1e-11 * span {
        cur = cur.split(ta)?.1;
    }
    let (c0, c1) = cur.domain();
    if tb > c0 + 1e-11 * span && tb < c1 - 1e-11 * span {
        cur = cur.split(tb)?.0;
    }
    Ok(cur)
}

pub(crate) fn subsegment_curve2d(c: &Curve2d, ta: f64, tb: f64) -> Result<Curve2d, BrepError> {
    match c {
        Curve2d::Line { .. } | Curve2d::Circle { .. } => Ok(c.clone()),
        Curve2d::Nurbs(nc) => Ok(Curve2d::Nurbs(subsegment_nurbs2(nc, ta, tb)?)),
    }
}

pub(crate) fn subsegment_curve3d(c: &Curve, ta: f64, tb: f64) -> Result<Curve, BrepError> {
    match c {
        Curve::Line { .. } | Curve::Circle { .. } | Curve::Ellipse { .. } => Ok(c.clone()),
        Curve::Nurbs(nc) => Ok(Curve::Nurbs(subsegment_nurbs3(nc, ta, tb)?)),
    }
}

fn shift_curve2d(c: &Curve2d, du: f64, dv: f64) -> Curve2d {
    if du == 0.0 && dv == 0.0 {
        return c.clone();
    }
    match c {
        Curve2d::Line { origin, dir } => Curve2d::Line {
            origin: [origin[0] + du, origin[1] + dv],
            dir: *dir,
        },
        Curve2d::Circle { center, radius } => Curve2d::Circle {
            center: [center[0] + du, center[1] + dv],
            radius: *radius,
        },
        Curve2d::Nurbs(nc) => {
            let shifted_ctrl: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| [wu + w * du, wv + w * dv, w])
                .collect();
            match NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), shifted_ctrl) {
                Ok(shifted) => Curve2d::Nurbs(shifted),
                Err(_) => c.clone(),
            }
        }
    }
}

fn curve2d_bbox(c: &Curve2d, t_range: (f64, f64)) -> Result<ParameterDomain2d, BrepError> {
    let n = match c {
        Curve2d::Line { .. } => 1usize,
        _ => 32usize,
    };
    let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..=n {
        let t = t_range.0 + (t_range.1 - t_range.0) * ((k as f64) / (n as f64));
        let p = c.eval(t)?;
        u0 = u0.min(p[0]);
        u1 = u1.max(p[0]);
        v0 = v0.min(p[1]);
        v1 = v1.max(p[1]);
    }
    Ok(((u0, u1), (v0, v1)))
}

fn compute_uv_bounds(segs: &[RawUvSeg]) -> Result<ParameterDomain2d, BrepError> {
    let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
    for seg in segs {
        let ((su0, su1), (sv0, sv1)) = curve2d_bbox(&seg.pcurve, seg.t_range)?;
        u0 = u0.min(su0);
        u1 = u1.max(su1);
        v0 = v0.min(sv0);
        v1 = v1.max(sv1);
    }
    if !u0.is_finite() || !u1.is_finite() || !v0.is_finite() || !v1.is_finite() {
        return Err(BrepError::DegenerateTopology(
            "non-finite UV bounding box".to_string(),
        ));
    }
    Ok(((u0, u1), (v0, v1)))
}

pub(crate) fn sample_uv_segs_polygon(segs: &[RawUvSeg]) -> Result<Vec<[f64; 2]>, BrepError> {
    let mut pts = Vec::new();
    for seg in segs {
        let n = match seg.pcurve {
            Curve2d::Line { .. } => 1usize,
            _ => 48usize,
        };
        let (t0, t1) = seg.t_range;
        for k in 0..n {
            let t = t0 + (t1 - t0) * ((k as f64) / (n as f64));
            pts.push(seg.pcurve.eval(t)?);
        }
    }
    Ok(pts)
}

fn loop_signed_area_raw(segs: &[RawUvSeg]) -> Result<f64, BrepError> {
    let gl = gauss_legendre_8();
    let mut sum = 0.0_f64;
    let mut panels = Vec::new();
    for seg in segs {
        let (t0, t1) = seg.t_range;
        match &seg.pcurve {
            Curve2d::Line { .. } => {
                panels.clear();
                panels.push((t0, t1));
            }
            Curve2d::Circle { .. } => push_uniform_panels(t0, t1, FRAC_PI_2, &mut panels),
            Curve2d::Nurbs(nc) => push_knot_panels(t0, t1, nc.knots(), 1e-13, &mut panels),
        }
        for &(ta, tb) in &panels {
            let ht = 0.5 * (tb - ta);
            let ct = 0.5 * (ta + tb);
            for (&x, &w) in gl.0.iter().zip(gl.1.iter()) {
                let t = ct + ht * x;
                let p = seg.pcurve.eval(t)?;
                let dp = seg.pcurve.eval_derivative(t)?;
                sum += ht * w * 0.5 * (p[0] * dp[1] - p[1] * dp[0]);
            }
        }
    }
    Ok(sum)
}

fn gauss_legendre_8() -> ([f64; 8], [f64; 8]) {
    (
        [
            -0.960_289_856_497_536_3,
            -0.796_666_477_413_626_7,
            -0.525_532_409_916_329,
            -0.183_434_642_495_649_8,
            0.183_434_642_495_649_8,
            0.525_532_409_916_329,
            0.796_666_477_413_626_7,
            0.960_289_856_497_536_3,
        ],
        [
            0.101_228_536_290_376_3,
            0.222_381_034_453_374_5,
            0.313_706_645_877_887_3,
            0.362_683_783_378_362,
            0.362_683_783_378_362,
            0.313_706_645_877_887_3,
            0.222_381_034_453_374_5,
            0.101_228_536_290_376_3,
        ],
    )
}

fn intersect_and_filter_uv_segments(
    surface: &Surface,
    segs: &[RawUvSeg],
    orig_outer: &[RawUvSeg],
    orig_inners: &[Vec<RawUvSeg>],
    uv_tol: f64,
) -> Result<Vec<RawUvSeg>, BrepError> {
    let m = segs.len();
    let mut bboxes = Vec::with_capacity(m);
    for s in segs {
        bboxes.push(curve2d_bbox(&s.pcurve, s.t_range)?);
    }

    let mut splits: Vec<Vec<f64>> = vec![Vec::new(); m];
    for i in 0..m {
        let ((ax0, ax1), (ay0, ay1)) = bboxes[i];
        let pad = 1e-4;
        for j in (i + 1)..m {
            let ((bx0, bx1), (by0, by1)) = bboxes[j];
            if ax1 + pad < bx0 || bx1 + pad < ax0 || ay1 + pad < by0 || by1 + pad < ay0 {
                continue;
            }
            let hits = intersect_curves_2d(
                &segs[i].pcurve,
                segs[i].t_range,
                &segs[j].pcurve,
                segs[j].t_range,
                uv_tol,
            )?;
            for (ta, tb) in hits {
                splits[i].push(ta);
                splits[j].push(tb);
            }
        }
    }

    // Build original domain polygon once for fast interior / boundary segment filtering.
    let outer_poly = sample_uv_segs_polygon(orig_outer)?;
    let inner_polys: Vec<Vec<[f64; 2]>> = orig_inners
        .iter()
        .map(|inn| sample_uv_segs_polygon(inn))
        .collect::<Result<Vec<_>, _>>()?;

    let mut out: Vec<RawUvSeg> = Vec::new();
    for (seg, seg_splits) in segs.iter().zip(splits) {
        let (t0, t1) = seg.t_range;
        let span = t1 - t0;
        let mut ts = Vec::with_capacity(seg_splits.len() + 2);
        ts.push(t0);
        for t in seg_splits {
            if t > t0 + 1e-9 * span && t < t1 - 1e-9 * span {
                ts.push(t);
            }
        }
        ts.push(t1);
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-9 * span);

        for w in ts.windows(2) {
            let ta = w[0];
            let tb = w[1];
            if tb - ta <= 1e-10 * span {
                continue;
            }
            let p_a = seg.pcurve.eval(ta)?;
            let p_b = seg.pcurve.eval(tb)?;
            let tm = 0.5 * (ta + tb);
            let p_m = seg.pcurve.eval(tm)?;
            let chord = (p_b[0] - p_a[0]).hypot(p_b[1] - p_a[1]);
            let arc_est =
                (p_m[0] - p_a[0]).hypot(p_m[1] - p_a[1]) + (p_b[0] - p_m[0]).hypot(p_b[1] - p_m[1]);
            if arc_est <= uv_tol && chord <= uv_tol {
                continue;
            }

            if !seg.is_boundary
                && classify_2d_point_in_polys(p_m, &outer_poly, &inner_polys, uv_tol)
                    == PointInUv::Outside
            {
                continue;
            }

            let sub_pc = subsegment_curve2d(&seg.pcurve, ta, tb)?;
            let sub_c3 = match &seg.curve3d {
                Some(c3) => Some(subsegment_curve3d(c3, ta, tb)?),
                None => None,
            };
            let cand = RawUvSeg {
                curve3d: sub_c3,
                t_range: (ta, tb),
                pcurve: sub_pc,
                start_uv: p_a,
                end_uv: p_b,
                is_virtual_pole: seg.is_virtual_pole || is_pole_edge_2d(surface, p_a, p_m, p_b),
                is_boundary: seg.is_boundary,
            };

            // Deduplicate coincident segments regardless of direction.
            if let Some(existing_idx) = find_duplicate_seg(&out, &cand, uv_tol)? {
                let prefer_cand = should_prefer_seg(&cand, &out[existing_idx]);
                if prefer_cand {
                    out[existing_idx] = cand;
                }
            } else {
                out.push(cand);
            }
        }
    }

    Ok(out)
}

fn is_pole_edge_2d(surface: &Surface, a: [f64; 2], m: [f64; 2], b: [f64; 2]) -> bool {
    match surface {
        Surface::Sphere { .. } => {
            (a[1] - FRAC_PI_2).abs() < 1e-7
                && (m[1] - FRAC_PI_2).abs() < 1e-7
                && (b[1] - FRAC_PI_2).abs() < 1e-7
                || (a[1] + FRAC_PI_2).abs() < 1e-7
                    && (m[1] + FRAC_PI_2).abs() < 1e-7
                    && (b[1] + FRAC_PI_2).abs() < 1e-7
        }
        Surface::Cone { .. } => a[1].abs() < 1e-7 && m[1].abs() < 1e-7 && b[1].abs() < 1e-7,
        _ => false,
    }
}

fn should_prefer_seg(cand: &RawUvSeg, existing: &RawUvSeg) -> bool {
    if existing.curve3d.is_none() && cand.curve3d.is_some() {
        return true;
    }
    if existing.is_boundary && !cand.is_boundary {
        return false;
    }
    let cand_analytic = matches!(
        cand.curve3d,
        Some(Curve::Line { .. } | Curve::Circle { .. } | Curve::Ellipse { .. })
    );
    let exist_analytic = matches!(
        existing.curve3d,
        Some(Curve::Line { .. } | Curve::Circle { .. } | Curve::Ellipse { .. })
    );
    cand_analytic && !exist_analytic
}

fn find_duplicate_seg(
    list: &[RawUvSeg],
    cand: &RawUvSeg,
    uv_tol: f64,
) -> Result<Option<usize>, BrepError> {
    let tol = (uv_tol * 20.0).max(1e-6);
    let tm_c = 0.5 * (cand.t_range.0 + cand.t_range.1);
    let pm_c = cand.pcurve.eval(tm_c)?;
    for (idx, ex) in list.iter().enumerate() {
        let same_dir =
            dist2(ex.start_uv, cand.start_uv) <= tol && dist2(ex.end_uv, cand.end_uv) <= tol;
        let rev_dir =
            dist2(ex.start_uv, cand.end_uv) <= tol && dist2(ex.end_uv, cand.start_uv) <= tol;
        if !same_dir && !rev_dir {
            continue;
        }
        let tm_e = 0.5 * (ex.t_range.0 + ex.t_range.1);
        let pm_e = ex.pcurve.eval(tm_e)?;
        if dist2(pm_e, pm_c) <= tol {
            return Ok(Some(idx));
        }
    }
    Ok(None)
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[derive(Debug, Clone, Copy)]
struct UvHit {
    ta: f64,
    tb: f64,
    res: f64,
}

fn pairs_to_uv_hits(
    a: &Curve2d,
    b: &Curve2d,
    pairs: &[(f64, f64)],
    swap: bool,
) -> Result<Vec<UvHit>, BrepError> {
    let mut out = Vec::with_capacity(pairs.len());
    for &(p0, p1) in pairs {
        let (ta, tb) = if swap { (p1, p0) } else { (p0, p1) };
        let res = dist2(a.eval(ta)?, b.eval(tb)?);
        out.push(UvHit { ta, tb, res });
    }
    Ok(out)
}

/// Intersects two bounded 2D curves `a` and `b`, returning `(t_a, t_b)` parameter pairs.
pub(crate) fn intersect_curves_2d(
    a: &Curve2d,
    a_range: (f64, f64),
    b: &Curve2d,
    b_range: (f64, f64),
    uv_tol: f64,
) -> Result<Vec<(f64, f64)>, BrepError> {
    let mut hits: Vec<UvHit> = match (a, b) {
        (Curve2d::Nurbs(_), _) | (_, Curve2d::Nurbs(_)) => {
            intersect_general_2d(a, a_range, b, b_range, uv_tol)?
        }
        (
            Curve2d::Line {
                origin: o1,
                dir: d1,
            },
            Curve2d::Line {
                origin: o2,
                dir: d2,
            },
        ) => {
            let pairs = intersect_line_line_2d(*o1, *d1, a_range, *o2, *d2, b_range, uv_tol);
            pairs_to_uv_hits(a, b, &pairs, false)?
        }
        (Curve2d::Line { origin, dir }, Curve2d::Circle { center, radius }) => {
            let pairs =
                intersect_line_circle_2d(*origin, *dir, a_range, *center, *radius, b_range, uv_tol);
            pairs_to_uv_hits(a, b, &pairs, false)?
        }
        (Curve2d::Circle { center, radius }, Curve2d::Line { origin, dir }) => {
            let pairs =
                intersect_line_circle_2d(*origin, *dir, b_range, *center, *radius, a_range, uv_tol);
            pairs_to_uv_hits(a, b, &pairs, true)?
        }
        (
            Curve2d::Circle {
                center: c1,
                radius: r1,
            },
            Curve2d::Circle {
                center: c2,
                radius: r2,
            },
        ) => {
            let pairs = intersect_circle_circle_2d(*c1, *r1, a_range, *c2, *r2, b_range, uv_tol);
            pairs_to_uv_hits(a, b, &pairs, false)?
        }
    };

    // Endpoint-to-interior projection catches T-junctions & tangential touches cleanly.
    project_endpoints_2d(a, a_range, b, b_range, uv_tol, &mut hits)?;
    dedup_uv_hits(a, a_range, b, b_range, uv_tol, &mut hits)?;
    Ok(hits.into_iter().map(|h| (h.ta, h.tb)).collect())
}

fn intersect_line_line_2d(
    o1: [f64; 2],
    d1: [f64; 2],
    r1: (f64, f64),
    o2: [f64; 2],
    d2: [f64; 2],
    r2: (f64, f64),
    tol: f64,
) -> Vec<(f64, f64)> {
    let len1 = d1[0].hypot(d1[1]);
    let len2 = d2[0].hypot(d2[1]);
    if len1 == 0.0 || len2 == 0.0 {
        return Vec::new();
    }
    let det = d1[0] * d2[1] - d1[1] * d2[0];
    let eps1 = tol / len1.max(1e-12);
    let eps2 = tol / len2.max(1e-12);

    if det.abs() > 1e-12 * len1 * len2 {
        let rhs = [o2[0] - o1[0], o2[1] - o1[1]];
        let s = (rhs[0] * d2[1] - rhs[1] * d2[0]) / det;
        let t = (rhs[0] * d1[1] - rhs[1] * d1[0]) / det;
        if s >= r1.0 - eps1 && s <= r1.1 + eps1 && t >= r2.0 - eps2 && t <= r2.1 + eps2 {
            return vec![(s.clamp(r1.0, r1.1), t.clamp(r2.0, r2.1))];
        }
        return Vec::new();
    }

    // Parallel / collinear lines: project endpoints onto partner line.
    let perp = ((o2[0] - o1[0]) * d1[1] - (o2[1] - o1[1]) * d1[0]).abs() / len1;
    if perp > tol * 10.0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let d1_sq = d1[0] * d1[0] + d1[1] * d1[1];
    let d2_sq = d2[0] * d2[0] + d2[1] * d2[1];
    for t in [r2.0, r2.1] {
        let p = [o2[0] + t * d2[0], o2[1] + t * d2[1]];
        let s = ((p[0] - o1[0]) * d1[0] + (p[1] - o1[1]) * d1[1]) / d1_sq;
        if s >= r1.0 - eps1 && s <= r1.1 + eps1 {
            out.push((s.clamp(r1.0, r1.1), t));
        }
    }
    for s in [r1.0, r1.1] {
        let p = [o1[0] + s * d1[0], o1[1] + s * d1[1]];
        let t = ((p[0] - o2[0]) * d2[0] + (p[1] - o2[1]) * d2[1]) / d2_sq;
        if t >= r2.0 - eps2 && t <= r2.1 + eps2 {
            out.push((s, t.clamp(r2.0, r2.1)));
        }
    }
    out
}

fn intersect_line_circle_2d(
    origin: [f64; 2],
    dir: [f64; 2],
    r_line: (f64, f64),
    center: [f64; 2],
    radius: f64,
    r_circ: (f64, f64),
    tol: f64,
) -> Vec<(f64, f64)> {
    let aa = dir[0] * dir[0] + dir[1] * dir[1];
    if aa <= 1e-24 {
        return Vec::new();
    }
    let m = [origin[0] - center[0], origin[1] - center[1]];
    let b_half = m[0] * dir[0] + m[1] * dir[1];
    let c = m[0] * m[0] + m[1] * m[1] - radius * radius;
    let disc = b_half * b_half - aa * c;
    let disc_tol = 1e-11 * aa * radius.max(1.0) * radius.max(1.0);
    if disc < -disc_tol {
        return Vec::new();
    }

    let len = aa.sqrt();
    let eps_s = tol / len.max(1e-12);
    let eps_t = tol / radius.max(1e-12);

    let (s_roots, n_roots) = if disc.abs() <= disc_tol {
        ([-b_half / aa, 0.0], 1usize)
    } else {
        let sd = disc.max(0.0).sqrt();
        ([(-b_half - sd) / aa, (-b_half + sd) / aa], 2usize)
    };

    let mut out = Vec::new();
    for &s in &s_roots[..n_roots] {
        if s < r_line.0 - eps_s || s > r_line.1 + eps_s {
            continue;
        }
        let sc = s.clamp(r_line.0, r_line.1);
        let p = [origin[0] + sc * dir[0], origin[1] + sc * dir[1]];
        let theta = (p[1] - center[1]).atan2(p[0] - center[0]);
        for t in wrap_angles_into_range(theta, r_circ, eps_t) {
            out.push((sc, t));
        }
    }
    out
}

fn intersect_circle_circle_2d(
    c1: [f64; 2],
    r1: f64,
    range1: (f64, f64),
    c2: [f64; 2],
    r2: f64,
    range2: (f64, f64),
    tol: f64,
) -> Vec<(f64, f64)> {
    let dx = c2[0] - c1[0];
    let dy = c2[1] - c1[1];
    let d = dx.hypot(dy);
    let eps1 = tol / r1.max(1e-12);
    let eps2 = tol / r2.max(1e-12);

    if d <= 1e-10 {
        if (r1 - r2).abs() <= tol * 10.0 {
            let mut out = Vec::new();
            for s in [range1.0, range1.1] {
                for t in wrap_angles_into_range(s, range2, eps2) {
                    out.push((s, t));
                }
            }
            for t in [range2.0, range2.1] {
                for s in wrap_angles_into_range(t, range1, eps1) {
                    out.push((s, t));
                }
            }
            return out;
        }
        return Vec::new();
    }

    if d > r1 + r2 + tol * 10.0 || d < (r1 - r2).abs() - tol * 10.0 {
        return Vec::new();
    }

    let ux = dx / d;
    let uy = dy / d;
    let x = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
    let h_sq = (r1 * r1 - x * x).max(0.0);
    let h = h_sq.sqrt();
    let base = [c1[0] + x * ux, c1[1] + x * uy];
    let (pts, n_pts) = if h <= tol * 10.0 {
        ([base, [0.0; 2]], 1usize)
    } else {
        (
            [
                [base[0] - h * uy, base[1] + h * ux],
                [base[0] + h * uy, base[1] - h * ux],
            ],
            2usize,
        )
    };

    let mut out = Vec::new();
    for &p in &pts[..n_pts] {
        let th1 = (p[1] - c1[1]).atan2(p[0] - c1[0]);
        let th2 = (p[1] - c2[1]).atan2(p[0] - c2[0]);
        for s in wrap_angles_into_range(th1, range1, eps1) {
            for t in wrap_angles_into_range(th2, range2, eps2) {
                out.push((s, t));
            }
        }
    }
    out
}

fn wrap_angles_into_range(theta: f64, range: (f64, f64), eps: f64) -> Vec<f64> {
    let k_lo = ((range.0 - eps - theta) / TAU).ceil() as i32;
    let k_hi = ((range.1 + eps - theta) / TAU).floor() as i32;
    let mut out = Vec::new();
    for k in k_lo..=k_hi {
        let t = theta + (k as f64) * TAU;
        if t >= range.0 - eps && t <= range.1 + eps {
            out.push(t.clamp(range.0, range.1));
        }
    }
    out
}

fn intersect_general_2d(
    a: &Curve2d,
    a_range: (f64, f64),
    b: &Curve2d,
    b_range: (f64, f64),
    uv_tol: f64,
) -> Result<Vec<UvHit>, BrepError> {
    let samples_a = sample_curve2d_subdivisions(a, a_range)?;
    let samples_b = sample_curve2d_subdivisions(b, b_range)?;
    let mut hits = Vec::new();

    for wa in samples_a.windows(2) {
        let (sa, pa) = wa[0];
        let (sb, pb) = wa[1];
        let pad_a = 0.05 * dist2(pa, pb) + 1e-4;
        let ax0 = pa[0].min(pb[0]) - pad_a;
        let ax1 = pa[0].max(pb[0]) + pad_a;
        let ay0 = pa[1].min(pb[1]) - pad_a;
        let ay1 = pa[1].max(pb[1]) + pad_a;

        for wb in samples_b.windows(2) {
            let (ta, qa) = wb[0];
            let (tb, qb) = wb[1];
            let pad_b = 0.05 * dist2(qa, qb) + 1e-4;
            let bx0 = qa[0].min(qb[0]) - pad_b;
            let bx1 = qa[0].max(qb[0]) + pad_b;
            let by0 = qa[1].min(qb[1]) - pad_b;
            let by1 = qa[1].max(qb[1]) + pad_b;

            if ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0 {
                continue;
            }

            if let Some((fa, fb)) =
                segment_segment_seed_2d(pa, pb, qa, qb, (pad_a + pad_b).max(1e-3))
            {
                let s0 = sa + fa * (sb - sa);
                let t0 = ta + fb * (tb - ta);
                if let Some(hit) = refine_intersection_2d(a, a_range, b, b_range, s0, t0, uv_tol)? {
                    hits.push(hit);
                }
            }
        }
    }

    Ok(hits)
}

fn sample_curve2d_subdivisions(
    c: &Curve2d,
    t_range: (f64, f64),
) -> Result<Vec<(f64, [f64; 2])>, BrepError> {
    let (t0, t1) = t_range;
    let n = match c {
        Curve2d::Line { .. } => 8usize,
        Curve2d::Circle { .. } => 64usize,
        Curve2d::Nurbs(nc) => {
            let mut spans = 1usize;
            let mut prev = t0;
            for &k in nc.knots() {
                if k > prev + 1e-12 && k < t1 - 1e-12 {
                    spans += 1;
                    prev = k;
                }
            }
            (spans * (nc.degree() + 2).max(4))
                .max(nc.num_control_points() * 4)
                .clamp(48, 256)
        }
    };
    let mut out = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = if k == n {
            t1
        } else {
            t0 + (t1 - t0) * ((k as f64) / (n as f64))
        };
        out.push((t, c.eval(t)?));
    }
    Ok(out)
}

fn segment_segment_seed_2d(
    pa: [f64; 2],
    pb: [f64; 2],
    qa: [f64; 2],
    qb: [f64; 2],
    close_tol: f64,
) -> Option<(f64, f64)> {
    let d1 = [pb[0] - pa[0], pb[1] - pa[1]];
    let d2 = [qb[0] - qa[0], qb[1] - qa[1]];
    let det = d1[0] * (-d2[1]) - d1[1] * (-d2[0]);
    if det.abs() > 1e-14 {
        let rhs = [qa[0] - pa[0], qa[1] - pa[1]];
        let u = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det;
        let v = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det;
        if (-0.15..=1.15).contains(&u) && (-0.15..=1.15).contains(&v) {
            return Some((u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)));
        }
    }
    // Tangent/parallel fallback: closest approach between the two chords.
    let mut best = (0.5_f64, 0.5_f64, f64::INFINITY);
    for &u in &[0.0_f64, 0.5, 1.0] {
        let pu = [pa[0] + u * d1[0], pa[1] + u * d1[1]];
        let d2_sq = d2[0] * d2[0] + d2[1] * d2[1];
        let v = if d2_sq > 1e-24 {
            (((pu[0] - qa[0]) * d2[0] + (pu[1] - qa[1]) * d2[1]) / d2_sq).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let qv = [qa[0] + v * d2[0], qa[1] + v * d2[1]];
        let d = dist2(pu, qv);
        if d < best.2 {
            best = (u, v, d);
        }
    }
    if best.2 <= close_tol {
        Some((best.0, best.1))
    } else {
        None
    }
}

fn refine_intersection_2d(
    a: &Curve2d,
    a_range: (f64, f64),
    b: &Curve2d,
    b_range: (f64, f64),
    init_s: f64,
    init_t: f64,
    uv_tol: f64,
) -> Result<Option<UvHit>, BrepError> {
    let mut s = init_s.clamp(a_range.0, a_range.1);
    let mut t = init_t.clamp(b_range.0, b_range.1);
    let tol = uv_tol.min(UV_INTERSECT_TOL);

    for _ in 0..28 {
        let pa = a.eval(s)?;
        let pb = b.eval(t)?;
        let f = [pa[0] - pb[0], pa[1] - pb[1]];
        let res = f[0].hypot(f[1]);
        if res <= tol {
            return Ok(Some(UvHit { ta: s, tb: t, res }));
        }

        let da = a.eval_derivative(s)?;
        let db = b.eval_derivative(t)?;
        let det = da[0] * (-db[1]) - da[1] * (-db[0]);
        let scale = da[0].hypot(da[1]) * db[0].hypot(db[1]);
        if det.abs() <= 1e-12 * scale.max(1e-12) {
            break;
        }
        let ds = (-f[0] * (-db[1]) + f[1] * (-db[0])) / det;
        let dt = (da[0] * (-f[1]) - da[1] * (-f[0])) / det;

        let mut alpha = 1.0;
        let mut moved = false;
        for _ in 0..10 {
            let ns = (s + alpha * ds).clamp(a_range.0, a_range.1);
            let nt = (t + alpha * dt).clamp(b_range.0, b_range.1);
            let nres = dist2(a.eval(ns)?, b.eval(nt)?);
            if nres < res || alpha <= 0.015625 {
                s = ns;
                t = nt;
                moved = true;
                break;
            }
            alpha *= 0.5;
        }
        if !moved {
            break;
        }
    }

    // Damped Levenberg-Marquardt fallback for near-tangent or grazing pcurve contacts.
    let tight_tol = (uv_tol * 1e-4).clamp(1e-12, tol);
    let mut lambda = 1e-6_f64;
    for _ in 0..64 {
        let pa = a.eval(s)?;
        let pb = b.eval(t)?;
        let f = [pa[0] - pb[0], pa[1] - pb[1]];
        let res = f[0].hypot(f[1]);
        if res <= tight_tol {
            return Ok(Some(UvHit { ta: s, tb: t, res }));
        }
        let da = a.eval_derivative(s)?;
        let db = b.eval_derivative(t)?;
        // Normal equations for J = [da, -db]: (J^T J + lambda * scale * I) [ds, dt]^T = -J^T f.
        let j_ss = da[0] * da[0] + da[1] * da[1];
        let j_tt = db[0] * db[0] + db[1] * db[1];
        let j_st = -(da[0] * db[0] + da[1] * db[1]);
        let g_s = f[0] * da[0] + f[1] * da[1];
        let g_t = -(f[0] * db[0] + f[1] * db[1]);

        let diag_scale = (j_ss + j_tt).max(1e-12);
        let a00 = j_ss + lambda * diag_scale;
        let a11 = j_tt + lambda * diag_scale;
        let det_lm = a00 * a11 - j_st * j_st;
        if det_lm.abs() <= 1e-30 {
            lambda *= 10.0;
            if lambda > 1e6 {
                break;
            }
            continue;
        }
        let ds = (-g_s * a11 + g_t * j_st) / det_lm;
        let dt = (-a00 * g_t + j_st * g_s) / det_lm;

        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..10 {
            let ns = (s + alpha * ds).clamp(a_range.0, a_range.1);
            let nt = (t + alpha * dt).clamp(b_range.0, b_range.1);
            if dist2(a.eval(ns)?, b.eval(nt)?) < res {
                s = ns;
                t = nt;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if accepted {
            lambda = (lambda * 0.25).max(1e-12);
        } else {
            lambda *= 10.0;
            if lambda > 1e6 {
                break;
            }
        }
    }

    let final_res = dist2(a.eval(s)?, b.eval(t)?);
    if final_res <= uv_tol * 2.0 {
        Ok(Some(UvHit {
            ta: s,
            tb: t,
            res: final_res,
        }))
    } else {
        Ok(None)
    }
}

fn project_endpoints_2d(
    a: &Curve2d,
    a_range: (f64, f64),
    b: &Curve2d,
    b_range: (f64, f64),
    uv_tol: f64,
    hits: &mut Vec<UvHit>,
) -> Result<(), BrepError> {
    let pt_tol = (uv_tol * 5.0).max(1e-7);
    for &s in &[a_range.0, a_range.1] {
        let p = a.eval(s)?;
        if let Some(t) = closest_param_on_curve2d(b, b_range, p, pt_tol)? {
            let res = dist2(p, b.eval(t)?);
            hits.push(UvHit { ta: s, tb: t, res });
        }
    }
    for &t in &[b_range.0, b_range.1] {
        let q = b.eval(t)?;
        if let Some(s) = closest_param_on_curve2d(a, a_range, q, pt_tol)? {
            let res = dist2(a.eval(s)?, q);
            hits.push(UvHit { ta: s, tb: t, res });
        }
    }
    Ok(())
}

fn closest_param_on_curve2d(
    c: &Curve2d,
    range: (f64, f64),
    pt: [f64; 2],
    tol: f64,
) -> Result<Option<f64>, BrepError> {
    check_finite2(pt, "2D curve projection point")?;
    let (t0, t1) = range;
    match c {
        Curve2d::Line { origin, dir } => {
            let dd = dir[0] * dir[0] + dir[1] * dir[1];
            if dd <= 1e-24 {
                return Ok(None);
            }
            let t = ((pt[0] - origin[0]) * dir[0] + (pt[1] - origin[1]) * dir[1]) / dd;
            let eps = tol / dd.sqrt();
            if t >= t0 - eps && t <= t1 + eps {
                let tc = t.clamp(t0, t1);
                if dist2(c.eval(tc)?, pt) <= tol {
                    return Ok(Some(tc));
                }
            }
            Ok(None)
        }
        Curve2d::Circle { center, radius } => {
            let theta = (pt[1] - center[1]).atan2(pt[0] - center[0]);
            let eps = tol / radius.max(1e-12);
            for t in wrap_angles_into_range(theta, range, eps) {
                if dist2(c.eval(t)?, pt) <= tol {
                    return Ok(Some(t));
                }
            }
            Ok(None)
        }
        Curve2d::Nurbs(nc) => {
            let (t, q, d) = nc.project_point(pt, 1e-12)?;
            let span = t1 - t0;
            let eps = 1e-9 * span.max(1.0);
            if d <= tol && t >= t0 - eps && t <= t1 + eps {
                let tc = t.clamp(t0, t1);
                if dist2(q, pt) <= tol {
                    return Ok(Some(tc));
                }
            }
            Ok(None)
        }
    }
}

fn dedup_uv_hits(
    a: &Curve2d,
    ra: (f64, f64),
    b: &Curve2d,
    rb: (f64, f64),
    uv_tol: f64,
    hits: &mut Vec<UvHit>,
) -> Result<(), BrepError> {
    hits.sort_by(|x, y| x.res.total_cmp(&y.res));
    let span_a = (ra.1 - ra.0).max(1.0);
    let span_b = (rb.1 - rb.0).max(1.0);
    let eps_a = 1e-8 * span_a;
    let eps_b = 1e-8 * span_b;
    let graze_sep = (uv_tol * 25.0).max(5e-6);

    let mut out: Vec<UvHit> = Vec::with_capacity(hits.len());
    for &cand in hits.iter() {
        let mut is_dup = false;
        for &ex in &out {
            if (ex.ta - cand.ta).abs() <= eps_a && (ex.tb - cand.tb).abs() <= eps_b {
                is_dup = true;
                break;
            }
            if (ex.ta - cand.ta).abs() <= 0.05 * span_a
                && (ex.tb - cand.tb).abs() <= 0.05 * span_b
                && is_grazing_tangency_dup(a, b, ex, cand, graze_sep)?
            {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            out.push(cand);
        }
    }
    *hits = out;
    Ok(())
}

fn is_grazing_tangency_dup(
    a: &Curve2d,
    b: &Curve2d,
    ex: UvHit,
    cand: UvHit,
    graze_sep: f64,
) -> Result<bool, BrepError> {
    let pa = a.eval(cand.ta)?;
    let pe = a.eval(ex.ta)?;
    if dist2(pa, pe) > 5e-3 {
        return Ok(false);
    }
    let da = a.eval_derivative(cand.ta)?;
    let db = b.eval_derivative(cand.tb)?;
    let la = da[0].hypot(da[1]);
    let lb = db[0].hypot(db[1]);
    if la <= 1e-14 || lb <= 1e-14 {
        return Ok(false);
    }
    let sin_ang = ((da[0] * db[1] - da[1] * db[0]) / (la * lb)).abs();
    if sin_ang >= 0.08 {
        return Ok(false);
    }
    let ma = a.eval(0.5 * (cand.ta + ex.ta))?;
    let mb = b.eval(0.5 * (cand.tb + ex.tb))?;
    Ok(dist2(ma, mb) <= graze_sep)
}

/// Tests whether `pt` lies inside, on the boundary of, or outside sampled 2D polygons.
pub(crate) fn classify_2d_point_in_polys(
    pt: [f64; 2],
    outer: &[[f64; 2]],
    inners: &[Vec<[f64; 2]>],
    tol: f64,
) -> PointInUv {
    if poly_contains_boundary(pt, outer, tol) {
        return PointInUv::OnBoundary;
    }
    for inner in inners {
        if poly_contains_boundary(pt, inner, tol) {
            return PointInUv::OnBoundary;
        }
    }
    let mut wn = winding_2d(pt, outer);
    for inner in inners {
        wn += winding_2d(pt, inner);
    }
    if wn != 0 {
        PointInUv::Inside
    } else {
        PointInUv::Outside
    }
}

/// Tests whether a 2D point `(u, v)` lies inside a face's unwrapped `(u, v)` loops
/// accounting for periodic wrapping across `TAU`.
pub(crate) fn classify_uv_point_in_face(
    surface: &Surface,
    pt_uv: [f64; 2],
    loops: &[Vec<[f64; 2]>],
    dom: ParameterDomain2d,
    tol: f64,
) -> PointInUv {
    let Some(outer) = loops.first() else {
        return PointInUv::Outside;
    };
    let inners = &loops[1..];
    let (per_u, per_v) = surface_periodicity(surface);
    let ku_range = if per_u {
        period_shift_range(pt_uv[0], pt_uv[0], dom.0.0 - 1e-3, dom.0.1 + 1e-3)
    } else {
        0..=0
    };
    let kv_range = if per_v {
        period_shift_range(pt_uv[1], pt_uv[1], dom.1.0 - 1e-3, dom.1.1 + 1e-3)
    } else {
        0..=0
    };

    let mut best = PointInUv::Outside;
    for ku in ku_range {
        for kv in kv_range.clone() {
            let q = [pt_uv[0] + (ku as f64) * TAU, pt_uv[1] + (kv as f64) * TAU];
            match classify_2d_point_in_polys(q, outer, inners, tol) {
                PointInUv::Inside => return PointInUv::Inside,
                PointInUv::OnBoundary => best = PointInUv::OnBoundary,
                PointInUv::Outside => {}
            }
        }
    }
    best
}

fn poly_contains_boundary(pt: [f64; 2], poly: &[[f64; 2]], tol: f64) -> bool {
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_to_segment_dist2(pt, a, b) <= tol {
            return true;
        }
    }
    false
}

fn point_to_segment_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
    if len_sq <= 1e-24 {
        return dist2(p, a);
    }
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
    let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
    dist2(p, q)
}

fn winding_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> isize {
    let mut wn = 0_isize;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]);
        if a[1] <= pt[1] {
            if b[1] > pt[1] && cross > 0.0 {
                wn += 1;
            }
        } else if b[1] <= pt[1] && cross < 0.0 {
            wn -= 1;
        }
    }
    wn
}

#[derive(Debug, Clone)]
struct SnapVertTable {
    pts: Vec<[f64; 2]>,
    tol: f64,
}

impl SnapVertTable {
    fn new(tol: f64) -> Self {
        Self {
            pts: Vec::new(),
            tol,
        }
    }

    fn get_or_insert(&mut self, p: [f64; 2]) -> usize {
        for (idx, &q) in self.pts.iter().enumerate() {
            if dist2(p, q) <= self.tol {
                return idx;
            }
        }
        let idx = self.pts.len();
        self.pts.push(p);
        idx
    }
}

fn dcel_extract_regions(
    surface: &Surface,
    segs: &[RawUvSeg],
    orig_outer: &[RawUvSeg],
    orig_inners: &[Vec<RawUvSeg>],
    orig_uv_is_ccw: bool,
    uv_tol: f64,
) -> Result<Vec<TrimmedRegion2d>, BrepError> {
    let mut vtable = SnapVertTable::new((uv_tol * 10.0).max(1e-6));
    let mut active: Vec<(usize, usize, RawUvSeg)> = Vec::with_capacity(segs.len());
    for seg in segs {
        let u = vtable.get_or_insert(seg.start_uv);
        let v = vtable.get_or_insert(seg.end_uv);
        // Allow self-loops (u == v) when curve has genuine arc length (e.g. closed circle!).
        let tm = 0.5 * (seg.t_range.0 + seg.t_range.1);
        let pm = seg.pcurve.eval(tm)?;
        let span_est = dist2(seg.start_uv, pm) + dist2(pm, seg.end_uv);
        if u == v && span_est <= vtable.tol {
            continue;
        }
        active.push((u, v, seg.clone()));
    }

    loop {
        active = prune_degree_one_uv(&vtable.pts, active);
        if active.is_empty() {
            return Ok(Vec::new());
        }

        let (cycles, bridge_ids) = extract_curved_dcel_cycles(&vtable.pts, &active)?;
        if !bridge_ids.is_empty() {
            let bridge_set: HashSet<usize> = bridge_ids.into_iter().collect();
            active = active
                .into_iter()
                .enumerate()
                .filter_map(|(idx, e)| (!bridge_set.contains(&idx)).then_some(e))
                .collect();
            continue;
        }

        return assemble_trimmed_regions(
            surface,
            &active,
            &cycles,
            orig_outer,
            orig_inners,
            orig_uv_is_ccw,
            uv_tol,
        );
    }
}

fn prune_degree_one_uv(
    verts: &[[f64; 2]],
    mut edges: Vec<(usize, usize, RawUvSeg)>,
) -> Vec<(usize, usize, RawUvSeg)> {
    let mut deg = vec![0usize; verts.len()];
    loop {
        deg.fill(0);
        for &(u, v, _) in &edges {
            deg[u] += 1;
            deg[v] += 1;
        }
        let before = edges.len();
        edges.retain(|&(u, v, _)| deg[u] >= 2 && deg[v] >= 2);
        if edges.len() == before {
            return edges;
        }
    }
}

fn outgoing_tangent_at(seg: &RawUvSeg, forward: bool) -> Result<[f64; 2], BrepError> {
    let (t0, t1) = seg.t_range;
    let t = if forward { t0 } else { t1 };
    let sign = if forward { 1.0 } else { -1.0 };
    let d = seg.pcurve.eval_derivative(t)?;
    let v = [sign * d[0], sign * d[1]];
    let len = v[0].hypot(v[1]);
    if len > 1e-14 {
        return Ok([v[0] / len, v[1] / len]);
    }
    let dt = (t1 - t0) * 1e-3;
    let t_in = if forward { t0 + dt } else { t1 - dt };
    let p_end = seg.pcurve.eval(t)?;
    let p_in = seg.pcurve.eval(t_in)?;
    let dv = [p_in[0] - p_end[0], p_in[1] - p_end[1]];
    let l2 = dv[0].hypot(dv[1]).max(1e-18);
    Ok([dv[0] / l2, dv[1] / l2])
}

fn probe_outgoing_dir(seg: &RawUvSeg, forward: bool, r_probe: f64) -> Result<[f64; 2], BrepError> {
    let (t0, t1) = seg.t_range;
    let span = t1 - t0;
    let sign = if forward { 1.0 } else { -1.0 };
    let t_start = if forward { t0 } else { t1 };

    match &seg.pcurve {
        Curve2d::Line { dir, .. } => {
            let v = [sign * dir[0], sign * dir[1]];
            let len = v[0].hypot(v[1]);
            if len > 1e-14 {
                Ok([v[0] / len, v[1] / len])
            } else {
                outgoing_tangent_at(seg, forward)
            }
        }
        Curve2d::Circle { radius, .. } => {
            let dt = (2.0 * (0.5 * r_probe / radius.max(1e-12)).min(0.25).asin()).min(0.25 * span);
            let t_in = (t_start + sign * dt).clamp(t0, t1);
            let p0 = seg.pcurve.eval(t_start)?;
            let p1 = seg.pcurve.eval(t_in)?;
            let dv = [p1[0] - p0[0], p1[1] - p0[1]];
            let len = dv[0].hypot(dv[1]);
            if len > 1e-15 {
                Ok([dv[0] / len, dv[1] / len])
            } else {
                outgoing_tangent_at(seg, forward)
            }
        }
        Curve2d::Nurbs(_) => {
            let d0 = seg.pcurve.eval_derivative(t_start)?;
            let speed = d0[0].hypot(d0[1]);
            let mut dt = if speed > 1e-14 {
                (r_probe / speed).clamp(1e-6 * span, 0.25 * span)
            } else {
                0.01 * span
            };
            let p0 = seg.pcurve.eval(t_start)?;
            let mut p1 = seg.pcurve.eval((t_start + sign * dt).clamp(t0, t1))?;
            let mut dist = dist2(p0, p1);
            for _ in 0..3 {
                if dist > 0.5 * r_probe && dist < 2.0 * r_probe {
                    break;
                }
                if dist > 1e-15 {
                    dt = (dt * (r_probe / dist).clamp(0.25, 4.0)).clamp(1e-7 * span, 0.25 * span);
                } else {
                    dt = (dt * 4.0).clamp(1e-7 * span, 0.25 * span);
                }
                p1 = seg.pcurve.eval((t_start + sign * dt).clamp(t0, t1))?;
                dist = dist2(p0, p1);
            }
            let dv = [p1[0] - p0[0], p1[1] - p0[1]];
            let len = dv[0].hypot(dv[1]);
            if len > 1e-15 {
                Ok([dv[0] / len, dv[1] / len])
            } else {
                outgoing_tangent_at(seg, forward)
            }
        }
    }
}

fn lookahead_point_at(seg: &RawUvSeg, forward: bool, frac: f64) -> Result<[f64; 2], BrepError> {
    let (t0, t1) = seg.t_range;
    let t_base = if forward { t0 } else { t1 };
    let t_in = if forward {
        t0 + frac * (t1 - t0)
    } else {
        t1 - frac * (t1 - t0)
    };
    let p0 = seg.pcurve.eval(t_base)?;
    let p1 = seg.pcurve.eval(t_in)?;
    Ok([p1[0] - p0[0], p1[1] - p0[1]])
}

fn cmp_ccw_2d_vec(a: [f64; 2], b: [f64; 2]) -> Ordering {
    let half = |d: [f64; 2]| -> u8 {
        if d[1] > 0.0 || (d[1] == 0.0 && d[0] >= 0.0) {
            0
        } else {
            1
        }
    };
    half(a).cmp(&half(b)).then_with(|| {
        let cross = a[0] * b[1] - a[1] * b[0];
        if cross > 0.0 {
            Ordering::Less
        } else if cross < 0.0 {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    })
}

fn cmp_half_edge_ccw(
    a_seg: &RawUvSeg,
    a_fwd: bool,
    a_dir: [f64; 2],
    b_seg: &RawUvSeg,
    b_fwd: bool,
    b_dir: [f64; 2],
) -> Result<Ordering, BrepError> {
    let cross = a_dir[0] * b_dir[1] - a_dir[1] * b_dir[0];
    let dot = a_dir[0] * b_dir[0] + a_dir[1] * b_dir[1];
    if cross.abs() > 1e-11 || dot <= 0.0 {
        return Ok(cmp_ccw_2d_vec(a_dir, b_dir));
    }
    // Curves still hug closely at r_probe: separate at larger interior fractions.
    for frac in [0.05, 0.2, 0.5] {
        let va = lookahead_point_at(a_seg, a_fwd, frac)?;
        let vb = lookahead_point_at(b_seg, b_fwd, frac)?;
        let la = va[0].hypot(va[1]);
        let lb = vb[0].hypot(vb[1]);
        if la > 1e-14 && lb > 1e-14 {
            let ua = [va[0] / la, va[1] / la];
            let ub = [vb[0] / lb, vb[1] / lb];
            let c = ua[0] * ub[1] - ua[1] * ub[0];
            if c.abs() > 1e-9 {
                return Ok(cmp_ccw_2d_vec(ua, ub));
            }
        }
    }
    Ok(cmp_ccw_2d_vec(a_dir, b_dir))
}

fn extract_curved_dcel_cycles(
    verts: &[[f64; 2]],
    edges: &[(usize, usize, RawUvSeg)],
) -> Result<DcelCyclesResult, BrepError> {
    let num_he = edges.len() * 2;
    let mut he_dest = vec![0usize; num_he];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];

    for (eid, &(u, v, _)) in edges.iter().enumerate() {
        let h0 = 2 * eid;
        let h1 = 2 * eid + 1;
        he_dest[h0] = v;
        he_dest[h1] = u;
        adj[u].push(h0);
        adj[v].push(h1);
    }

    let mut pos_in_adj = vec![0usize; num_he];
    for list in &mut adj {
        let len = list.len();
        if len > 1 {
            let mut min_len = f64::INFINITY;
            for &he in list.iter() {
                let seg = &edges[he / 2].2;
                let pm = seg.pcurve.eval(0.5 * (seg.t_range.0 + seg.t_range.1))?;
                let l = dist2(seg.start_uv, pm) + dist2(pm, seg.end_uv);
                if l > 1e-12 {
                    min_len = min_len.min(l);
                }
            }
            let r_probe = if min_len.is_finite() {
                (0.05 * min_len).clamp(1e-12, 1e-3)
            } else {
                1e-4
            };
            let mut probed: Vec<(usize, [f64; 2])> = Vec::with_capacity(len);
            for &he in list.iter() {
                let dir = probe_outgoing_dir(&edges[he / 2].2, (he & 1) == 0, r_probe)?;
                probed.push((he, dir));
            }
            for i in 1..len {
                let mut j = i;
                while j > 0 {
                    let (ha, da) = probed[j - 1];
                    let (hb, db) = probed[j];
                    let ord = cmp_half_edge_ccw(
                        &edges[ha / 2].2,
                        (ha & 1) == 0,
                        da,
                        &edges[hb / 2].2,
                        (hb & 1) == 0,
                        db,
                    )?;
                    if ord == Ordering::Greater {
                        probed.swap(j - 1, j);
                        j -= 1;
                    } else {
                        break;
                    }
                }
            }
            for (pos, &(he, _)) in probed.iter().enumerate() {
                list[pos] = he;
            }
        }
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
                "isolated vertex in curved DCEL cycle extraction".to_string(),
            ));
        }
        let prev_idx = (pos_in_adj[twin] + deg - 1) % deg;
        next_he[he] = adj[v][prev_idx];
    }

    let mut cycle_of = vec![usize::MAX; num_he];
    let mut cycles: Vec<Vec<(usize, bool)>> = Vec::new();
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
            cyc.push((cur / 2, (cur & 1) == 0));
            cur = next_he[cur];
            if cur == start {
                break;
            }
        }
        if cur != start {
            return Err(BrepError::BooleanError(
                "non-closing half-edge cycle in curved DCEL".to_string(),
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

fn assemble_trimmed_regions(
    surface: &Surface,
    edges: &[(usize, usize, RawUvSeg)],
    cycles: &[Vec<(usize, bool)>],
    orig_outer: &[RawUvSeg],
    orig_inners: &[Vec<RawUvSeg>],
    orig_uv_is_ccw: bool,
    uv_tol: f64,
) -> Result<Vec<TrimmedRegion2d>, BrepError> {
    let orig_outer_poly = sample_uv_segs_polygon(orig_outer)?;
    let orig_inner_polys: Vec<Vec<[f64; 2]>> = orig_inners
        .iter()
        .map(|inn| sample_uv_segs_polygon(inn))
        .collect::<Result<Vec<_>, _>>()?;

    struct CycleInfo {
        segs: Vec<RawUvSeg>,
        poly: Vec<[f64; 2]>,
        area: f64,
    }

    let mut ccw_cycles: Vec<CycleInfo> = Vec::new();
    let mut cw_cycles: Vec<CycleInfo> = Vec::new();

    for cyc in cycles {
        let mut segs = Vec::with_capacity(cyc.len());
        for &(eid, fwd) in cyc {
            let base = &edges[eid].2;
            if fwd {
                segs.push(base.clone());
            } else if base.is_virtual_pole {
                let origin = base.end_uv;
                let dir = [
                    base.start_uv[0] - base.end_uv[0],
                    base.start_uv[1] - base.end_uv[1],
                ];
                segs.push(RawUvSeg {
                    curve3d: None,
                    t_range: (0.0, 1.0),
                    pcurve: Curve2d::Line { origin, dir },
                    start_uv: base.end_uv,
                    end_uv: base.start_uv,
                    is_virtual_pole: true,
                    is_boundary: base.is_boundary,
                });
            } else {
                let Some(c3) = &base.curve3d else {
                    continue;
                };
                let (rc3, rpc, rr) = reverse_curve_pair(c3, &base.pcurve, base.t_range)?;
                segs.push(RawUvSeg {
                    curve3d: Some(rc3),
                    t_range: rr,
                    pcurve: rpc,
                    start_uv: base.end_uv,
                    end_uv: base.start_uv,
                    is_virtual_pole: false,
                    is_boundary: base.is_boundary,
                });
            }
        }

        if segs.is_empty() {
            continue;
        }
        let area = loop_signed_area_raw(&segs)?;
        if area.abs() <= 1e-11 {
            continue;
        }
        let poly = sample_uv_segs_polygon(&segs)?;
        if area > 0.0 {
            ccw_cycles.push(CycleInfo { segs, poly, area });
        } else {
            cw_cycles.push(CycleInfo {
                segs,
                poly,
                area: -area,
            });
        }
    }

    // Nest CW hole loops inside their tightest enclosing CCW outer loop BEFORE filtering against
    // original holes so outer faces containing interior holes pick an actual face sample point.
    let mut holes_for: Vec<Vec<Vec<RawUvSeg>>> = vec![Vec::new(); ccw_cycles.len()];
    let mut hole_polys_for: Vec<Vec<Vec<[f64; 2]>>> = vec![Vec::new(); ccw_cycles.len()];

    for cw in cw_cycles {
        let Some(probe) = sample_cw_outside_probe(&cw.segs, uv_tol)? else {
            continue;
        };
        let mut best_parent: Option<(usize, f64)> = None;
        for (idx, ccw) in ccw_cycles.iter().enumerate() {
            if ccw.area <= cw.area + 1e-11 {
                continue;
            }
            if classify_2d_point_in_polys(probe, &ccw.poly, &[], uv_tol) == PointInUv::Inside
                && best_parent.is_none_or(|(_, ba)| ccw.area < ba)
            {
                best_parent = Some((idx, ccw.area));
            }
        }
        if let Some((parent_idx, _)) = best_parent {
            holes_for[parent_idx].push(cw.segs);
            hole_polys_for[parent_idx].push(cw.poly);
        }
    }

    let mut regions = Vec::with_capacity(ccw_cycles.len());
    for (idx, ccw) in ccw_cycles.into_iter().enumerate() {
        let inners_raw = &holes_for[idx];
        let inner_polys = &hole_polys_for[idx];
        let Some(interior_uv) = find_interior_uv_in_cell(&ccw.poly, inner_polys, uv_tol) else {
            continue;
        };
        if classify_2d_point_in_polys(interior_uv, &orig_outer_poly, &orig_inner_polys, uv_tol)
            != PointInUv::Inside
        {
            continue;
        }

        let outer = raw_segs_to_trimmed(surface, &ccw.segs)?;
        let mut inners = Vec::with_capacity(inners_raw.len());
        for inn in inners_raw {
            inners.push(raw_segs_to_trimmed(surface, inn)?);
        }

        regions.push(TrimmedRegion2d {
            outer,
            inners,
            interior_uv,
            orig_uv_is_ccw,
        });
    }

    Ok(regions)
}

fn sample_cw_outside_probe(
    cw_segs: &[RawUvSeg],
    uv_tol: f64,
) -> Result<Option<[f64; 2]>, BrepError> {
    // Pick midpoint of longest non-virtual segment and nudge slightly left (outward from CW hole).
    let mut best: Option<&RawUvSeg> = None;
    let mut best_len = 0.0_f64;
    for s in cw_segs {
        if s.is_virtual_pole {
            continue;
        }
        let tm = 0.5 * (s.t_range.0 + s.t_range.1);
        let pm = s.pcurve.eval(tm)?;
        let l = dist2(s.start_uv, pm) + dist2(pm, s.end_uv);
        if l > best_len {
            best_len = l;
            best = Some(s);
        }
    }
    let Some(seg) = best else {
        return Ok(None);
    };
    let tm = 0.5 * (seg.t_range.0 + seg.t_range.1);
    let pm = seg.pcurve.eval(tm)?;
    let dp = seg.pcurve.eval_derivative(tm)?;
    let len = dp[0].hypot(dp[1]);
    if len <= 1e-14 {
        return Ok(Some(pm));
    }
    let left_n = [-dp[1] / len, dp[0] / len];
    let eps = (best_len * 1e-4).clamp(uv_tol * 20.0, 1e-4);
    Ok(Some([pm[0] + eps * left_n[0], pm[1] + eps * left_n[1]]))
}

fn find_interior_uv_in_cell(
    outer: &[[f64; 2]],
    inners: &[Vec<[f64; 2]>],
    tol: f64,
) -> Option<[f64; 2]> {
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for p in outer {
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    if !v_min.is_finite() || !v_max.is_finite() || v_max <= v_min {
        return None;
    }

    let mut vs: Vec<f64> = Vec::with_capacity(32);
    for k in 1..=23 {
        vs.push(v_min + (v_max - v_min) * ((k as f64) / 24.0));
    }
    // Also add vertex midpoint scanlines for thin/small slivers.
    let mut y_verts: Vec<f64> = outer.iter().map(|p| p[1]).collect();
    y_verts.sort_by(f64::total_cmp);
    y_verts.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    for w in y_verts.windows(2) {
        vs.push(0.5 * (w[0] + w[1]));
    }

    let mut best_pt: Option<[f64; 2]> = None;
    let mut best_clearance = -1.0_f64;

    for y in vs {
        let mut xs = Vec::new();
        scanline_x_crossings_poly(outer, y, &mut xs);
        for inn in inners {
            scanline_x_crossings_poly(inn, y, &mut xs);
        }
        xs.sort_by(f64::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            if pair[1] - pair[0] <= tol * 4.0 {
                continue;
            }
            let cand = [0.5 * (pair[0] + pair[1]), y];
            if classify_2d_point_in_polys(cand, outer, inners, tol) != PointInUv::Inside {
                continue;
            }
            let clearance = min_dist_to_polys(cand, outer, inners);
            if clearance > best_clearance {
                best_clearance = clearance;
                best_pt = Some(cand);
            }
        }
    }

    best_pt
}

fn scanline_x_crossings_poly(poly: &[[f64; 2]], y: f64, xs: &mut Vec<f64>) {
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] < y && b[1] >= y) || (b[1] < y && a[1] >= y) {
            let t = (y - a[1]) / (b[1] - a[1]);
            xs.push(a[0] + t * (b[0] - a[0]));
        }
    }
}

fn min_dist_to_polys(pt: [f64; 2], outer: &[[f64; 2]], inners: &[Vec<[f64; 2]>]) -> f64 {
    let mut best = f64::INFINITY;
    for ring in std::iter::once(outer).chain(inners.iter().map(Vec::as_slice)) {
        let n = ring.len();
        for i in 0..n {
            best = best.min(point_to_segment_dist2(pt, ring[i], ring[(i + 1) % n]));
        }
    }
    best
}

fn raw_segs_to_trimmed(
    surface: &Surface,
    segs: &[RawUvSeg],
) -> Result<Vec<TrimmedEdgeSegment>, BrepError> {
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        let p_a = surface.try_eval(s.start_uv[0], s.start_uv[1])?;
        let p_b = surface.try_eval(s.end_uv[0], s.end_uv[1])?;
        out.push(TrimmedEdgeSegment {
            curve3d: s.curve3d.clone(),
            t_range: s.t_range,
            pcurve: s.pcurve.clone(),
            start_uv: s.start_uv,
            end_uv: s.end_uv,
            start_p3: p_a,
            end_p3: p_b,
            sense: true,
            is_virtual_pole: s.is_virtual_pole,
        });
    }
    Ok(out)
}

/// Reverses a trimmed loop in-place (traversal order, sense flags, and endpoints).
pub(crate) fn reverse_trimmed_loop(loop_segs: &mut [TrimmedEdgeSegment]) {
    loop_segs.reverse();
    for seg in loop_segs.iter_mut() {
        seg.sense = !seg.sense;
        std::mem::swap(&mut seg.start_uv, &mut seg.end_uv);
        std::mem::swap(&mut seg.start_p3, &mut seg.end_p3);
    }
}

/// Inserts a closed loop into `model` from `(EdgeId, sense, Option<Curve2d>)` tuples,
/// linking every coedge into its edge's radial ring.
pub(crate) fn add_loop_with_pcurves(
    model: &mut BrepModel,
    face: FaceId,
    is_outer: bool,
    coedges: &[(EdgeId, bool, Option<Curve2d>)],
) -> Result<LoopId, BrepError> {
    model.add_loop_from_iter(face, is_outer, coedges.iter().cloned())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use super::{
        TrimCurveInput, build_synchronized_pcurve, classify_uv_point_in_face,
        face_uv_loops_unwrapped, split_face_in_uv,
    };
    use crate::error::BrepError;
    use crate::surface::{Curve, norm3, sub3};
    use crate::topology::{BrepModel, make_sphere};

    #[test]
    fn trim_planar_square_with_interior_circle_produces_hole_and_disk() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_id = model.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 2.0])?;
        let sh_id = model
            .solids
            .get(box_id)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let faces = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces
            .clone();

        // Top face z = 2.0 (normal +Z).
        let top_fid = faces
            .into_iter()
            .find(|&fid| {
                model
                    .faces
                    .get(fid)
                    .is_some_and(|f| f.face_normal_at(0.0, 0.0)[2] > 0.9)
            })
            .ok_or_else(|| BrepError::BooleanError("missing top face".to_string()))?;

        let circ = Curve::circle([2.0, 2.0, 2.0], [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 1.0)?;
        let regions = split_face_in_uv(
            &model,
            top_fid,
            &[TrimCurveInput {
                curve3d: circ,
                t_range: (0.0, TAU),
                pcurve_hint: None,
            }],
        )?;

        assert_eq!(regions.len(), 2);
        let mut has_annulus = false;
        let mut has_disk = false;
        for reg in &regions {
            if reg.inners.len() == 1 && reg.outer.len() == 4 {
                has_annulus = true;
            } else if reg.inners.is_empty() && reg.outer.len() == 1 {
                has_disk = true;
            }
        }
        assert!(has_annulus && has_disk);
        Ok(())
    }

    #[test]
    fn trim_sphere_crossing_seam_and_pcurve_sync() -> Result<(), BrepError> {
        let (model, sph_solid) = make_sphere(2.0)?;
        let sh_id = model
            .solids
            .get(sph_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let sph_fid = model
            .shells
            .get(sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?
            .faces[0];

        // Vertical plane x = 0.5 cuts sphere across u = 0 / TAU seam.
        let r_cut = (4.0_f64 - 0.25).sqrt();
        let cut_circ = Curve::circle(
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            Some([0.0, 1.0, 0.0]),
            r_cut,
        )?;
        let regions = split_face_in_uv(
            &model,
            sph_fid,
            &[TrimCurveInput {
                curve3d: cut_circ.clone(),
                t_range: (0.0, TAU),
                pcurve_hint: None,
            }],
        )?;

        // Splits into x <= 0.5 region plus two seam-split x >= 0.5 halves.
        assert_eq!(regions.len(), 3);

        let sph_surf = &model
            .faces
            .get(sph_fid)
            .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?
            .surface;
        let pc = build_synchronized_pcurve(sph_surf, &cut_circ, (0.0, PI), None)?;
        for k in 0..=16 {
            let t = PI * ((k as f64) / 16.0);
            let uv = pc.eval(t)?;
            assert!(norm3(sub3(sph_surf.try_eval(uv[0], uv[1])?, cut_circ.eval(t))) < 1e-10);
        }

        let (loops, dom, _) = face_uv_loops_unwrapped(&model, sph_fid)?;
        assert_eq!(
            classify_uv_point_in_face(sph_surf, [PI, 0.0], &loops, dom, 1e-7),
            super::PointInUv::Inside
        );
        assert_eq!(
            classify_uv_point_in_face(sph_surf, [PI, FRAC_PI_2 - 0.1], &loops, dom, 1e-7),
            super::PointInUv::Inside
        );
        Ok(())
    }

    #[test]
    fn sequential_booleans_on_closed_u_nurbs_loft_preserve_seam_pcurves() -> Result<(), BrepError> {
        use cadr_nurbs::NurbsCurve;

        use crate::boolean::{BooleanOp, boolean_solids};
        use crate::surface::Surface;
        use crate::sweep::{EndCondition, NurbsLoftSpec, loft_nurbs_solid};

        let sec0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            TAU,
        )?;
        let sec1 = NurbsCurve::circle_arc(
            [0.0, 0.0, 4.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            0.0,
            TAU,
        )?;
        let mut loft_model = BrepModel::new();
        let (loft_solid, _) = loft_nurbs_solid(
            &mut loft_model,
            &NurbsLoftSpec {
                sections: vec![sec0, sec1],
                start_condition: EndCondition::Free,
                end_condition: EndCondition::Free,
                guides: Vec::new(),
            },
        )?;

        let loft_sh = loft_model
            .solids
            .get(loft_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("loft solid".to_string()))?
            .outer_shell;
        let loft_faces = &loft_model
            .shells
            .get(loft_sh)
            .ok_or_else(|| BrepError::InvalidEntityId("loft shell".to_string()))?
            .faces;
        let nurbs_surf = loft_faces
            .iter()
            .find_map(|&fid| match &loft_model.faces.get(fid)?.surface {
                s @ Surface::Nurbs(_) => Some(s.clone()),
                _ => None,
            })
            .ok_or_else(|| BrepError::BooleanError("missing lateral NURBS face".to_string()))?;

        // Direct checks for closed-U seam hinting and ULP-noise unwrapping.
        if let Surface::Nurbs(ns) = &nurbs_surf {
            let (u0, u1) = ns.domain_u();
            let (v0, v1) = ns.domain_v();
            let seam_curve = Curve::Nurbs(ns.isocurve_u(u0)?);

            let pc_min =
                build_synchronized_pcurve(&nurbs_surf, &seam_curve, (v0, v1), Some([u0, v0]))?;
            let pc_max =
                build_synchronized_pcurve(&nurbs_surf, &seam_curve, (v0, v1), Some([u1, v0]))?;
            for frac in [0.0, 0.5, 1.0] {
                let t = v0 + frac * (v1 - v0);
                assert!((pc_min.eval(t)?[0] - u0).abs() < 1e-9);
                assert!((pc_max.eval(t)?[0] - u1).abs() < 1e-9);
            }

            let mut pts = [[u0, v0], [u1 - 1e-14, 0.5 * (v0 + v1)], [u1, v1]];
            super::unwrap_periodic_uv_sequence(&nurbs_surf, &mut pts);
            assert_eq!(pts[0][0], u0);
            assert!((pts[1][0] - u0).abs() < 1e-12);
            assert!((pts[2][0] - u0).abs() < 1e-12);
        }

        let mut box1_model = BrepModel::new();
        let box1 = box1_model.make_box([-3.0, -3.0, 2.0], [6.0, 6.0, 3.0])?;
        let (m1, _) = boolean_solids(
            &loft_model,
            loft_solid,
            &box1_model,
            box1,
            BooleanOp::Difference,
        )?;
        let s1 = m1
            .solids
            .iter()
            .next()
            .map(|(id, _)| id)
            .ok_or_else(|| BrepError::BooleanError("missing solid after cut 1".to_string()))?;
        let rep1 = m1.check_manifold_and_euler(s1)?;
        assert_eq!(rep1.euler_characteristic, 2);
        assert_eq!(rep1.genus, 0);
        let exp_v1 = (PI * 2.0 / 3.0) * (2.0 * 2.0 + 2.0 * 1.5 + 1.5 * 1.5);
        let rel1 = (rep1.volume - exp_v1).abs() / exp_v1;
        assert!(
            rel1 < 1e-5,
            "cut 1 volume rel_err={rel1:.3e} (got {}, expected {exp_v1})",
            rep1.volume
        );

        // Verify reversed coedges without pcurves rebuild cleanly against prev_end_uv at t_range.1.
        let mut m1_rebuilt = m1.clone();
        let sh1 = m1_rebuilt
            .solids
            .get(s1)
            .ok_or_else(|| BrepError::InvalidEntityId("solid s1".to_string()))?
            .outer_shell;
        let f1_ids = m1_rebuilt
            .shells
            .get(sh1)
            .ok_or_else(|| BrepError::InvalidEntityId("shell s1".to_string()))?
            .faces
            .clone();
        let mut checked_rebuilt = false;
        for fid in f1_ids {
            let (is_nurbs, outer_lid, u_span) = {
                let face = m1_rebuilt
                    .faces
                    .get(fid)
                    .ok_or_else(|| BrepError::InvalidEntityId("face s1".to_string()))?;
                match &face.surface {
                    Surface::Nurbs(ns) => {
                        let (u0, u1) = ns.domain_u();
                        (true, face.outer_loop, u1 - u0)
                    }
                    _ => (false, face.outer_loop, 0.0),
                }
            };
            if !is_nurbs {
                continue;
            }
            let ces = m1_rebuilt.loop_coedges(outer_lid)?;
            let mut cleared_reversed = false;
            for (idx, &ce_id) in ces.iter().enumerate() {
                if idx > 0
                    && let Some(ce) = m1_rebuilt.coedges.get_mut(ce_id)
                    && !ce.sense
                {
                    ce.pcurve = None;
                    cleared_reversed = true;
                }
            }
            assert!(cleared_reversed);
            let (loops, dom, _) = face_uv_loops_unwrapped(&m1_rebuilt, fid)?;
            assert_eq!(loops.len(), 1);
            assert!((dom.0.1 - dom.0.0 - u_span).abs() < 1e-6);
            checked_rebuilt = true;
        }
        assert!(checked_rebuilt);

        let mut box2_model = BrepModel::new();
        let box2 = box2_model.make_box([-3.0, -3.0, 1.0], [6.0, 6.0, 3.0])?;
        let (m2, _) = boolean_solids(&m1, s1, &box2_model, box2, BooleanOp::Difference)?;
        let s2 = m2
            .solids
            .iter()
            .next()
            .map(|(id, _)| id)
            .ok_or_else(|| BrepError::BooleanError("missing solid after cut 2".to_string()))?;
        let rep2 = m2.check_manifold_and_euler(s2)?;
        assert_eq!(rep2.euler_characteristic, 2);
        assert_eq!(rep2.genus, 0);
        let exp_v2 = (PI / 3.0) * (2.0 * 2.0 + 2.0 * 1.75 + 1.75 * 1.75);
        let rel2 = (rep2.volume - exp_v2).abs() / exp_v2;
        assert!(
            rel2 < 1e-5,
            "cut 2 volume rel_err={rel2:.3e} (got {}, expected {exp_v2})",
            rep2.volume
        );

        let mut box3_model = BrepModel::new();
        let box3 = box3_model.make_box([-0.5, -0.5, -1.0], [1.0, 1.0, 3.0])?;
        let (m3, _) = boolean_solids(&m2, s2, &box3_model, box3, BooleanOp::Difference)?;
        let s3 = m3
            .solids
            .iter()
            .next()
            .map(|(id, _)| id)
            .ok_or_else(|| BrepError::BooleanError("missing solid after cut 3".to_string()))?;
        let rep3 = m3.check_manifold_and_euler(s3)?;
        assert_eq!(rep3.euler_characteristic, 0);
        assert_eq!(rep3.genus, 1);
        let exp_v3 = exp_v2 - 1.0;
        let rel3 = (rep3.volume - exp_v3).abs() / exp_v3;
        assert!(
            rel3 < 1e-5,
            "cut 3 topo volume rel_err={rel3:.3e} (got {}, expected {exp_v3})",
            rep3.volume
        );
        let mp3 = m3.mass_properties(s3, 1.0)?;
        // `mass_properties` integrates `Curve2d::Line` spans in one 16-pt GL panel without
        // splitting at interior `Surface::Nurbs` knots (`0.25, 0.5, 0.75`).
        let mp_rel3 = (mp3.volume - exp_v3).abs() / exp_v3;
        assert!(
            mp_rel3 < 5e-3,
            "cut 3 mass_properties volume rel_err={mp_rel3:.3e} (got {}, expected {exp_v3}, topo {})",
            mp3.volume,
            rep3.volume
        );
        Ok(())
    }

    #[test]
    fn closed_u_nurbs_trim_pcurve_and_unwrap_stay_monotone_across_seam() -> Result<(), BrepError> {
        use cadr_nurbs::NurbsCurve;

        use crate::surface::Surface;
        use crate::sweep::{EndCondition, NurbsLoftSpec, loft_nurbs_solid};

        let sec0 = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            0.0,
            TAU,
        )?;
        let sec1 = NurbsCurve::circle_arc(
            [0.0, 0.0, 4.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            0.0,
            TAU,
        )?;
        let mut loft_model = BrepModel::new();
        let (loft_solid, _) = loft_nurbs_solid(
            &mut loft_model,
            &NurbsLoftSpec {
                sections: vec![sec0, sec1],
                start_condition: EndCondition::Free,
                end_condition: EndCondition::Free,
                guides: Vec::new(),
            },
        )?;

        let loft_sh = loft_model
            .solids
            .get(loft_solid)
            .ok_or_else(|| BrepError::InvalidEntityId("loft solid".to_string()))?
            .outer_shell;
        let loft_faces = &loft_model
            .shells
            .get(loft_sh)
            .ok_or_else(|| BrepError::InvalidEntityId("loft shell".to_string()))?
            .faces;
        let (nurbs_fid, nurbs_surf) = loft_faces
            .iter()
            .find_map(|&fid| match &loft_model.faces.get(fid)?.surface {
                s @ Surface::Nurbs(_) => Some((fid, s.clone())),
                _ => None,
            })
            .ok_or_else(|| BrepError::BooleanError("missing lateral NURBS face".to_string()))?;

        // 1. Direct unwrap_periodic_uv_sequence checks for +2.1e-5 .. 0.996 wrap and endpoints.
        let mut open_seq = [
            [2.1e-5, 0.5],
            [0.25, 0.5],
            [0.5, 0.5],
            [0.75, 0.5],
            [0.996, 0.5],
        ];
        super::unwrap_periodic_uv_sequence(&nurbs_surf, &mut open_seq);
        for w in open_seq.windows(2) {
            assert!(w[1][0] >= w[0][0]);
        }
        assert!((open_seq[0][0] - 2.1e-5).abs() < 1e-12);
        assert!((open_seq[4][0] - 0.996).abs() < 1e-12);

        let mut wrap_seq = [
            [2.1e-5, 0.5],
            [0.25, 0.5],
            [0.5, 0.5],
            [0.75, 0.5],
            [0.996, 0.5],
            [2.1e-5, 0.5],
        ];
        super::unwrap_periodic_uv_sequence(&nurbs_surf, &mut wrap_seq);
        for w in wrap_seq.windows(2) {
            assert!(w[1][0] >= w[0][0]);
        }
        assert!((wrap_seq[5][0] - 1.0).abs() < 1e-12);

        // 2. Closed trim curve starting slightly past u = 0 (at ~+2.1e-5) stays monotone in [0, 1]
        //    and splits the closed-U NURBS face cleanly into two regions.
        let rot = TAU * 2.7e-5;
        let ex = [rot.cos(), rot.sin(), 0.0];
        let ey = [-rot.sin(), rot.cos(), 0.0];
        let shifted_c = Curve::Nurbs(NurbsCurve::circle_arc(
            [0.0, 0.0, 2.0],
            ex,
            ey,
            1.5,
            0.0,
            TAU,
        )?);
        let pc = build_synchronized_pcurve(&nurbs_surf, &shifted_c, (0.0, 1.0), None)?;
        let mut prev_u = -1.0_f64;
        for k in 0..=100 {
            let t = (k as f64) / 100.0;
            let uv = pc.eval(t)?;
            assert!(
                uv[0] >= -1e-12 && uv[0] <= 1.0 + 1e-12,
                "pcurve u={} out of [0, 1] at t={t}",
                uv[0]
            );
            assert!(
                uv[0] >= prev_u - 1e-9,
                "pcurve bounced backward across seam: prev={prev_u}, cur={} at t={t}",
                uv[0]
            );
            prev_u = uv[0];
        }
        let regions = split_face_in_uv(
            &loft_model,
            nurbs_fid,
            &[TrimCurveInput {
                curve3d: shifted_c,
                t_range: (0.0, 1.0),
                pcurve_hint: None,
            }],
        )?;
        assert_eq!(regions.len(), 2);
        Ok(())
    }

    #[test]
    fn planar_circle_pcurve_sync_and_reversed_circle() -> Result<(), BrepError> {
        use std::f64::consts::FRAC_PI_4;

        use cadr_nurbs::NurbsCurve2d;

        use crate::surface::{
            Curve2d, PlaneCylinderIntersection, Surface, intersect_plane_cylinder,
        };

        let plane = Surface::plane_with_u([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let cyl = Surface::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None, 12.0)?;
        let PlaneCylinderIntersection::Circle(c_cut) = intersect_plane_cylinder(&plane, &cyl)?
        else {
            return Err(BrepError::BooleanError(
                "expected circle intersection".to_string(),
            ));
        };
        assert!(matches!(
            crate::ssi::plane_pcurve_conic(&plane, &c_cut)?,
            Some(Curve2d::Circle { radius, .. }) if (radius - 12.0).abs() < 1e-12
        ));

        let c_rot = Curve::circle(
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            Some([0.0, 1.0, 0.0]),
            12.0,
        )?;
        assert!(crate::ssi::plane_pcurve_conic(&plane, &c_rot)?.is_none());
        let pc_rot = build_synchronized_pcurve(&plane, &c_rot, (0.0, TAU), None)?;
        for k in 0..=48 {
            let t = TAU * ((k as f64) / 48.0);
            let uv = pc_rot.eval(t)?;
            let err = norm3(sub3(plane.try_eval(uv[0], uv[1])?, c_rot.eval(t)));
            assert!(err < 1e-7, "rotated circle pcurve sync err {err} at t={t}");
        }

        let ell = Curve::ellipse([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 12.0, 7.0)?;
        assert!(crate::ssi::plane_pcurve_conic(&plane, &ell)?.is_none());
        let pc_ell = build_synchronized_pcurve(&plane, &ell, (0.0, TAU), None)?;
        for k in 0..=48 {
            let t = TAU * ((k as f64) / 48.0);
            let uv = pc_ell.eval(t)?;
            let err = norm3(sub3(plane.try_eval(uv[0], uv[1])?, ell.eval(t)));
            assert!(err < 1e-7, "ellipse pcurve sync err {err} at t={t}");
        }

        // Degree-2 rational Bezier circle matches (cos t, sin t) at k * PI/4, must be rejected.
        let r = 12.0_f64;
        let wm = FRAC_PI_4.cos();
        let pts = [
            [r, 0.0],
            [r, r],
            [0.0, r],
            [-r, r],
            [-r, 0.0],
            [-r, -r],
            [0.0, -r],
            [r, -r],
            [r, 0.0],
        ];
        let wts = [1.0, wm, 1.0, wm, 1.0, wm, 1.0, wm, 1.0];
        let knots = vec![
            0.0,
            0.0,
            0.0,
            FRAC_PI_2,
            FRAC_PI_2,
            PI,
            PI,
            3.0 * FRAC_PI_2,
            3.0 * FRAC_PI_2,
            TAU,
            TAU,
            TAU,
        ];
        let rat_pc = Curve2d::Nurbs(NurbsCurve2d::from_cartesian_weights(2, knots, &pts, &wts)?);
        assert!(!super::curves_approx_sync(
            &plane,
            &c_cut,
            &rat_pc,
            (0.0, TAU)
        )?);

        let (rev_c3, rev_pc, (rt0, rt1)) = super::reverse_curve_pair(
            &c_cut,
            &Curve2d::Circle {
                center: [0.0, 0.0],
                radius: r,
            },
            (0.0, TAU),
        )?;
        for k in 0..=48 {
            let t = rt0 + (rt1 - rt0) * ((k as f64) / 48.0);
            let uv = rev_pc.eval(t)?;
            let err = norm3(sub3(plane.try_eval(uv[0], uv[1])?, rev_c3.eval(t)));
            assert!(err < 1e-7, "reversed circle pcurve sync err {err} at t={t}");
        }
        Ok(())
    }
}
