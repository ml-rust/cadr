//! Validated 2D sketch profiles (`Profile2d`, `ProfileLoop2d`, `ProfileSegment2d`) and shared PTN helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use cadr_nurbs::NurbsCurve2d;
use cadr_predicates::{Orientation, orient2d, segments_intersect_2d};

use crate::arena::{EdgeId, FaceId, SolidId, VertexId};
use crate::error::BrepError;
use crate::history::{
    EdgeEvolution, EdgeSignature, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature,
    PersistentRef, TopoTag, VertexEvolution, VertexSignature,
};
use crate::surface::{Curve, check_finite2, check_finite3, cross3, dot3, norm3, normalize3, sub3};
use crate::topology::{BrepModel, Edge, gauss_legendre_16, push_knot_panels};

pub(crate) const CLOSURE_TOL: f64 = 1e-9;
pub(crate) const MIN_AREA_TOL: f64 = 1e-12;
pub(crate) const AXIS_ORTHO_TOL: f64 = 1e-9;
pub(crate) const DEGEN_LEN_TOL: f64 = 1e-12;

/// 2D sketch segment in profile `(u, v)` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum ProfileSegment2d {
    /// Straight line segment from `start` to `end`.
    Line {
        /// Start point `[u, v]`.
        start: [f64; 2],
        /// End point `[u, v]`.
        end: [f64; 2],
    },
    /// Circular arc centered at `center` with `radius` from `start_angle` over `sweep` radians.
    Arc {
        /// Circle center `[u, v]`.
        center: [f64; 2],
        /// Circle radius (`> 0`).
        radius: f64,
        /// Start angle in radians measured from `+u` toward `+v`.
        start_angle: f64,
        /// Signed angular sweep in radians (`0 < |sweep| <= TAU`).
        sweep: f64,
    },
    /// Full closed circle (`0..TAU`) centered at `center` with `radius`.
    Circle {
        /// Circle center `[u, v]`.
        center: [f64; 2],
        /// Circle radius (`> 0`).
        radius: f64,
        /// Orientation flag (`true` for counter-clockwise, `false` for clockwise).
        ccw: bool,
    },
    /// Clamped 2D rational B-spline (NURBS) curve segment.
    Nurbs(NurbsCurve2d),
}

impl ProfileSegment2d {
    /// Returns the natural parameter bounds `(t_min, t_max)` of this segment.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        match self {
            Self::Line { .. } | Self::Arc { .. } | Self::Circle { .. } => (0.0, 1.0),
            Self::Nurbs(nc) => nc.domain(),
        }
    }

    /// Evaluates the 2D point `[u, v]` at parameter `t` within [`Self::domain`].
    pub fn eval(&self, t: f64) -> Result<[f64; 2], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "profile segment parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Line { start, end } => Ok([
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
            ]),
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let ang = start_angle + t * sweep;
                let (s, c) = ang.sin_cos();
                Ok([center[0] + radius * c, center[1] + radius * s])
            }
            Self::Circle {
                center,
                radius,
                ccw,
            } => {
                let ang = if *ccw { t * TAU } else { -t * TAU };
                let (s, c) = ang.sin_cos();
                Ok([center[0] + radius * c, center[1] + radius * s])
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let tc = clamp_nurbs_param(t, t0, t1);
                Ok(nc.eval(tc)?)
            }
        }
    }

    /// Evaluates the 2D parametric tangent vector at `t` within [`Self::domain`].
    pub fn derivative(&self, t: f64) -> Result<[f64; 2], BrepError> {
        if !t.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "profile segment parameter t must be finite, got {t}"
            )));
        }
        match self {
            Self::Line { start, end } => Ok([end[0] - start[0], end[1] - start[1]]),
            Self::Arc {
                radius,
                start_angle,
                sweep,
                ..
            } => {
                let ang = start_angle + t * sweep;
                let (s, c) = ang.sin_cos();
                Ok([-radius * sweep * s, radius * sweep * c])
            }
            Self::Circle { radius, ccw, .. } => {
                let dir = if *ccw { TAU } else { -TAU };
                let ang = t * dir;
                let (s, c) = ang.sin_cos();
                Ok([-radius * dir * s, radius * dir * c])
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let tc = clamp_nurbs_param(t, t0, t1);
                let ders = nc.eval_derivatives(tc, 1)?;
                ders.get(1).copied().ok_or_else(|| {
                    BrepError::Nurbs("missing first derivative from NurbsCurve2d".to_string())
                })
            }
        }
    }

    /// Evaluates the start point of this segment.
    pub fn start_point(&self) -> Result<[f64; 2], BrepError> {
        let (t0, _) = self.domain();
        self.eval(t0)
    }

    /// Evaluates the end point of this segment.
    pub fn end_point(&self) -> Result<[f64; 2], BrepError> {
        let (_, t1) = self.domain();
        self.eval(t1)
    }

    /// Returns a copy of this segment with reversed traversal direction.
    pub fn reversed(&self) -> Self {
        match self {
            Self::Line { start, end } => Self::Line {
                start: *end,
                end: *start,
            },
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => Self::Arc {
                center: *center,
                radius: *radius,
                start_angle: start_angle + sweep,
                sweep: -sweep,
            },
            Self::Circle {
                center,
                radius,
                ccw,
            } => Self::Circle {
                center: *center,
                radius: *radius,
                ccw: !ccw,
            },
            Self::Nurbs(nc) => Self::Nurbs(nc.reverse()),
        }
    }

    /// Computes total 2D arc length of this segment.
    pub fn length(&self) -> Result<f64, BrepError> {
        match self {
            Self::Line { start, end } => Ok((end[0] - start[0]).hypot(end[1] - start[1])),
            Self::Arc { radius, sweep, .. } => Ok(radius * sweep.abs()),
            Self::Circle { radius, .. } => Ok(TAU * radius),
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let mut panels = Vec::new();
                push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                let (nodes, weights) = gauss_legendre_16();
                let mut total = 0.0_f64;
                for &(ta, tb) in &panels {
                    let ht = 0.5 * (tb - ta);
                    let ct = 0.5 * (ta + tb);
                    for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
                        let t = clamp_nurbs_param(ct + ht * xt, t0, t1);
                        let ders = nc.eval_derivatives(t, 1)?;
                        let d = ders.get(1).copied().ok_or_else(|| {
                            BrepError::Nurbs("missing derivative in NURBS length".to_string())
                        })?;
                        total += ht * wt * d[0].hypot(d[1]);
                    }
                }
                Ok(total)
            }
        }
    }

    /// Validates finiteness and non-degeneracy of this segment.
    pub fn validate(&self) -> Result<(), BrepError> {
        match self {
            Self::Line { start, end } => {
                check_finite2(*start, "profile line start")?;
                check_finite2(*end, "profile line end")?;
                let len = (end[0] - start[0]).hypot(end[1] - start[1]);
                if !len.is_finite() || len <= DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile line segment has degenerate length {len}"
                    )));
                }
                Ok(())
            }
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                check_finite2(*center, "profile arc center")?;
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile arc radius must be finite and positive, got {radius}"
                    )));
                }
                if !start_angle.is_finite()
                    || !sweep.is_finite()
                    || sweep.abs() <= DEGEN_LEN_TOL
                    || sweep.abs() > TAU + 1e-12
                {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile arc requires finite non-zero sweep in [-TAU, TAU], got {sweep}"
                    )));
                }
                Ok(())
            }
            Self::Circle { center, radius, .. } => {
                check_finite2(*center, "profile circle center")?;
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile circle radius must be finite and positive, got {radius}"
                    )));
                }
                Ok(())
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile NURBS curve has invalid domain ({t0}, {t1})"
                    )));
                }
                let p0 = nc.eval(t0)?;
                let p1 = nc.eval(t1)?;
                check_finite2(p0, "profile NURBS start")?;
                check_finite2(p1, "profile NURBS end")?;
                let len = self.length()?;
                if !len.is_finite() || len <= DEGEN_LEN_TOL {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile NURBS segment has degenerate length {len}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Computes this segment's Green's theorem contribution to signed area shifted by `anchor`.
    pub fn signed_area_contribution(&self, anchor: [f64; 2]) -> Result<f64, BrepError> {
        match self {
            Self::Line { start, end } => {
                let ax = start[0] - anchor[0];
                let ay = start[1] - anchor[1];
                let bx = end[0] - anchor[0];
                let by = end[1] - anchor[1];
                Ok(0.5 * (ax * by - ay * bx))
            }
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let cx = center[0] - anchor[0];
                let cy = center[1] - anchor[1];
                let a = *start_angle;
                let b = a + *sweep;
                let term = radius * radius * sweep
                    + radius * (cx * (b.sin() - a.sin()) - cy * (b.cos() - a.cos()));
                Ok(0.5 * term)
            }
            Self::Circle { radius, ccw, .. } => {
                let area = PI * radius * radius;
                Ok(if *ccw { area } else { -area })
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let mut panels = Vec::new();
                push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                let (nodes, weights) = gauss_legendre_16();
                let mut sum = 0.0_f64;
                for &(ta, tb) in &panels {
                    let ht = 0.5 * (tb - ta);
                    let ct = 0.5 * (ta + tb);
                    for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
                        let t = clamp_nurbs_param(ct + ht * xt, t0, t1);
                        let ders = nc.eval_derivatives(t, 1)?;
                        let [p, dp, ..] = ders.as_slice() else {
                            return Err(BrepError::Nurbs(
                                "missing derivative in NURBS signed_area_contribution".to_string(),
                            ));
                        };
                        let x = p[0] - anchor[0];
                        let y = p[1] - anchor[1];
                        sum += ht * wt * 0.5 * (x * dp[1] - y * dp[0]);
                    }
                }
                Ok(sum)
            }
        }
    }

    fn sample_chords(&self, arc_min_divs: usize) -> Result<Vec<[f64; 2]>, BrepError> {
        match self {
            Self::Line { start, end } => Ok(vec![*start, *end]),
            Self::Arc { sweep, .. } => {
                let n = (((sweep.abs() / (PI / 16.0)).ceil() as usize).max(arc_min_divs)).min(64);
                let mut pts = Vec::with_capacity(n + 1);
                for k in 0..=n {
                    let t = (k as f64) / (n as f64);
                    pts.push(self.eval(t)?);
                }
                Ok(pts)
            }
            Self::Circle { .. } => {
                let n = 64usize.max(arc_min_divs);
                let mut pts = Vec::with_capacity(n + 1);
                for k in 0..=n {
                    let t = (k as f64) / (n as f64);
                    pts.push(self.eval(t)?);
                }
                Ok(pts)
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let mut panels = Vec::new();
                push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                let per_panel = (48usize / panels.len().max(1)).clamp(8, 24);
                let mut pts = Vec::with_capacity(panels.len() * per_panel + 1);
                for (p_idx, &(ta, tb)) in panels.iter().enumerate() {
                    let start_k = usize::from(p_idx > 0);
                    for k in start_k..=per_panel {
                        let t = if k == per_panel {
                            tb
                        } else {
                            ta + (tb - ta) * ((k as f64) / (per_panel as f64))
                        };
                        pts.push(nc.eval(clamp_nurbs_param(t, t0, t1))?);
                    }
                }
                Ok(pts)
            }
        }
    }
}

/// Closed 2D loop of segments paired with persistent sketch segment identifiers.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileLoop2d {
    /// Ordered segments forming a closed simple 2D loop.
    pub segments: Vec<ProfileSegment2d>,
    /// Persistent user/sketch identifiers paired 1-to-1 with `segments`.
    pub segment_ids: Vec<u32>,
}

impl ProfileLoop2d {
    /// Builds and validates a [`ProfileLoop2d`] from explicit `segments` and unique `segment_ids`.
    pub fn new(segments: Vec<ProfileSegment2d>, segment_ids: Vec<u32>) -> Result<Self, BrepError> {
        let lp = Self {
            segments,
            segment_ids,
        };
        lp.validate()?;
        Ok(lp)
    }

    /// Builds and validates a [`ProfileLoop2d`] assigning sequential IDs `0..segments.len()`.
    pub fn from_segments(segments: Vec<ProfileSegment2d>) -> Result<Self, BrepError> {
        let ids: Vec<u32> = (0..segments.len())
            .map(|i| {
                u32::try_from(i).map_err(|_| {
                    BrepError::DegenerateTopology(
                        "profile loop segment count overflows u32".to_string(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(segments, ids)
    }

    /// Builds and validates a polygonal [`ProfileLoop2d`] from ordered 2D vertices.
    pub fn polygon(points: &[[f64; 2]]) -> Result<Self, BrepError> {
        if points.len() < 3 {
            return Err(BrepError::DegenerateTopology(format!(
                "polygon profile loop requires at least 3 points, got {}",
                points.len()
            )));
        }
        let n = points.len();
        let mut segments = Vec::with_capacity(n);
        for (i, &start) in points.iter().enumerate() {
            let end = points[(i + 1) % n];
            segments.push(ProfileSegment2d::Line { start, end });
        }
        Self::from_segments(segments)
    }

    /// Builds and validates a circular [`ProfileLoop2d`] centered at `center` with `radius` (CCW).
    pub fn circle(center: [f64; 2], radius: f64) -> Result<Self, BrepError> {
        Self::new(
            vec![ProfileSegment2d::Circle {
                center,
                radius,
                ccw: true,
            }],
            vec![0],
        )
    }

    /// Replaces `segment_ids` while checking length match and uniqueness.
    pub fn with_segment_ids(mut self, segment_ids: Vec<u32>) -> Result<Self, BrepError> {
        self.segment_ids = segment_ids;
        self.validate()?;
        Ok(self)
    }

    /// Computes exact signed 2D area via Green's theorem (`> 0` for CCW, `< 0` for CW).
    pub fn signed_area(&self) -> Result<f64, BrepError> {
        let Some(first) = self.segments.first() else {
            return Err(BrepError::DegenerateTopology(
                "cannot compute area of empty profile loop".to_string(),
            ));
        };
        let anchor = first.start_point()?;
        let mut total = 0.0_f64;
        for seg in &self.segments {
            total += seg.signed_area_contribution(anchor)?;
        }
        if !total.is_finite() {
            return Err(BrepError::DegenerateTopology(
                "profile loop signed area is non-finite".to_string(),
            ));
        }
        Ok(total)
    }

    /// Returns a reversed copy of this loop keeping `segment_ids` paired with their reversed segments.
    pub fn reversed(&self) -> Self {
        let segments: Vec<ProfileSegment2d> = self
            .segments
            .iter()
            .rev()
            .map(ProfileSegment2d::reversed)
            .collect();
        let segment_ids: Vec<u32> = self.segment_ids.iter().rev().copied().collect();
        Self {
            segments,
            segment_ids,
        }
    }

    /// Validates non-emptiness, unique `segment_ids`, segment validity, closure, non-zero area,
    /// and absence of self-intersections.
    pub fn validate(&self) -> Result<(), BrepError> {
        if self.segments.is_empty() {
            return Err(BrepError::DegenerateTopology(
                "profile loop must contain at least one segment".to_string(),
            ));
        }
        if self.segments.len() != self.segment_ids.len() {
            return Err(BrepError::DegenerateTopology(format!(
                "profile loop segments ({}) and segment_ids ({}) length mismatch",
                self.segments.len(),
                self.segment_ids.len()
            )));
        }

        let mut seen_ids = BTreeSet::new();
        for &id in &self.segment_ids {
            if !seen_ids.insert(id) {
                return Err(BrepError::DegenerateTopology(format!(
                    "duplicate segment_id {id} in profile loop"
                )));
            }
        }

        let n = self.segments.len();
        for seg in &self.segments {
            seg.validate()?;
            if n > 1 {
                match seg {
                    ProfileSegment2d::Circle { .. } => {
                        return Err(BrepError::DegenerateTopology(
                            "full Circle segment must be the sole segment in a loop".to_string(),
                        ));
                    }
                    ProfileSegment2d::Arc { sweep, .. }
                        if (sweep.abs() - TAU).abs() <= CLOSURE_TOL =>
                    {
                        return Err(BrepError::DegenerateTopology(
                            "full-sweep Arc must be the sole segment in a loop".to_string(),
                        ));
                    }
                    _ => {}
                }
            }
        }

        for (i, seg) in self.segments.iter().enumerate() {
            let next_seg = &self.segments[(i + 1) % n];
            let end_p = seg.end_point()?;
            let start_p = next_seg.start_point()?;
            let gap = dist2(end_p, start_p);
            if !gap.is_finite() || gap > CLOSURE_TOL {
                return Err(BrepError::DegenerateTopology(format!(
                    "profile loop not closed between segment {i} and {}: gap {gap:.3e} > {CLOSURE_TOL:.1e}",
                    (i + 1) % n
                )));
            }
        }

        let area = self.signed_area()?;
        if area.abs() <= MIN_AREA_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "profile loop has degenerate signed area {area:.3e}"
            )));
        }

        self.check_no_self_intersection()?;
        Ok(())
    }

    fn check_no_self_intersection(&self) -> Result<(), BrepError> {
        let n = self.segments.len();
        if n == 1 {
            if let [seg @ ProfileSegment2d::Nurbs(_)] = self.segments.as_slice() {
                let pts = seg.sample_chords(16)?;
                let m = pts.len().saturating_sub(1);
                for a in 0..m {
                    for b in (a + 2)..m {
                        if a == 0 && b + 1 == m {
                            continue;
                        }
                        if segments_intersect_2d(pts[a], pts[a + 1], pts[b], pts[b + 1])? {
                            return Err(BrepError::DegenerateTopology(
                                "closed NURBS profile loop self-intersects".to_string(),
                            ));
                        }
                    }
                }
            }
            return Ok(());
        }

        let chords: Vec<Vec<[f64; 2]>> = self
            .segments
            .iter()
            .map(|s| s.sample_chords(8))
            .collect::<Result<Vec<_>, _>>()?;

        for i in 0..n {
            for j in (i + 1)..n {
                let adj_fwd = j == i + 1;
                let adj_wrap = i == 0 && j + 1 == n;
                if check_segment_pair_intersect(
                    &self.segments[i],
                    &chords[i],
                    &self.segments[j],
                    &chords[j],
                    (adj_fwd, adj_wrap),
                )? {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile loop self-intersects between segments {i} and {j}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Oriented 3D sketch plane and outer/hole loops defining a closed planar 2D region.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile2d {
    /// 3D origin point of the sketch plane `(u = 0, v = 0)`.
    pub plane_origin: [f64; 3],
    /// Unit in-plane `u` axis direction.
    pub u_axis: [f64; 3],
    /// Unit in-plane `v` axis direction orthogonal to `u_axis`.
    pub v_axis: [f64; 3],
    /// Outer boundary loop (CCW after validation/normalization).
    pub outer: ProfileLoop2d,
    /// Zero or more interior hole loops strictly inside `outer` (CW after normalization).
    pub holes: Vec<ProfileLoop2d>,
}

impl Profile2d {
    /// Constructs, validates, and normalizes a [`Profile2d`] on `(plane_origin, u_axis, v_axis)`.
    ///
    /// Normalizes `outer` to CCW (`area > 0`) and every loop in `holes` to CW (`area < 0`)
    /// while keeping every `segment_id` paired with its segment.
    pub fn new(
        plane_origin: [f64; 3],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
        outer: ProfileLoop2d,
        holes: Vec<ProfileLoop2d>,
    ) -> Result<Self, BrepError> {
        let raw = Self {
            plane_origin,
            u_axis,
            v_axis,
            outer,
            holes,
        };
        raw.validate_and_normalize()
    }

    /// Constructs a validated [`Profile2d`] on the global XY plane (`z = 0`).
    pub fn xy(outer: ProfileLoop2d, holes: Vec<ProfileLoop2d>) -> Result<Self, BrepError> {
        Self::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            outer,
            holes,
        )
    }

    /// Returns the unit plane normal `u_axis x v_axis`.
    pub fn plane_normal(&self) -> Result<[f64; 3], BrepError> {
        normalize3(cross3(self.u_axis, self.v_axis), "profile plane normal")
    }

    /// Lifts a 2D point `[u, v]` onto the profile plane shifted along `plane_normal` by `offset`.
    pub fn lift_point(&self, uv: [f64; 2], offset: f64) -> Result<[f64; 3], BrepError> {
        check_finite2(uv, "profile 2D point")?;
        if !offset.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "profile lift offset must be finite, got {offset}"
            )));
        }
        let n = self.plane_normal()?;
        let p = [
            self.plane_origin[0] + uv[0] * self.u_axis[0] + uv[1] * self.v_axis[0] + offset * n[0],
            self.plane_origin[1] + uv[0] * self.u_axis[1] + uv[1] * self.v_axis[1] + offset * n[1],
            self.plane_origin[2] + uv[0] * self.u_axis[2] + uv[1] * self.v_axis[2] + offset * n[2],
        ];
        check_finite3(p, "lifted profile 3D point")?;
        Ok(p)
    }

    /// Validates plane axes, loops, closure, areas, non-intersection, and hole containment,
    /// returning a normalized copy with CCW `outer` and CW `holes`.
    pub fn validate_and_normalize(&self) -> Result<Self, BrepError> {
        check_finite3(self.plane_origin, "profile plane_origin")?;
        let u_unit = normalize3(self.u_axis, "profile u_axis")?;
        let v_unit_raw = normalize3(self.v_axis, "profile v_axis")?;
        let ortho_dot = dot3(u_unit, v_unit_raw);
        if ortho_dot.abs() > AXIS_ORTHO_TOL {
            return Err(BrepError::DegenerateTopology(format!(
                "profile u_axis and v_axis are not orthogonal (dot = {ortho_dot:.3e})"
            )));
        }
        let normal = normalize3(cross3(u_unit, v_unit_raw), "profile normal")?;
        let v_unit = normalize3(cross3(normal, u_unit), "profile v_axis")?;

        self.outer.validate()?;
        let outer_area = self.outer.signed_area()?;
        let outer = if outer_area < 0.0 {
            self.outer.reversed()
        } else {
            self.outer.clone()
        };

        let mut holes = Vec::with_capacity(self.holes.len());
        for (h_idx, hole) in self.holes.iter().enumerate() {
            hole.validate()?;
            let hole_area = hole.signed_area()?;
            let norm_hole = if hole_area > 0.0 {
                hole.reversed()
            } else {
                hole.clone()
            };

            if loops_intersect_or_touch(&outer, &norm_hole)? {
                return Err(BrepError::DegenerateTopology(format!(
                    "profile hole {h_idx} intersects or touches outer boundary"
                )));
            }
            let probe = loop_probe_point(&norm_hole)?;
            if point_in_loop_2d(probe, &outer)? != PointLoopClass::Inside {
                return Err(BrepError::DegenerateTopology(format!(
                    "profile hole {h_idx} lies outside outer boundary"
                )));
            }
            holes.push(norm_hole);
        }

        for (i, hole_i) in holes.iter().enumerate() {
            let probe_i = loop_probe_point(hole_i)?;
            for (j_rel, hole_j) in holes[(i + 1)..].iter().enumerate() {
                let j = i + 1 + j_rel;
                if loops_intersect_or_touch(hole_i, hole_j)? {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile holes {i} and {j} intersect or touch"
                    )));
                }
                let probe_j = loop_probe_point(hole_j)?;
                if point_in_loop_2d(probe_i, hole_j)? != PointLoopClass::Outside
                    || point_in_loop_2d(probe_j, hole_i)? != PointLoopClass::Outside
                {
                    return Err(BrepError::DegenerateTopology(format!(
                        "profile holes {i} and {j} are nested inside each other"
                    )));
                }
            }
        }

        Ok(Self {
            plane_origin: self.plane_origin,
            u_axis: u_unit,
            v_axis: v_unit,
            outer,
            holes,
        })
    }
}

#[inline]
fn loop_probe_point(lp: &ProfileLoop2d) -> Result<[f64; 2], BrepError> {
    let first = lp.segments.first().ok_or_else(|| {
        BrepError::DegenerateTopology("profile loop must contain at least one segment".to_string())
    })?;
    first.start_point()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointLoopClass {
    Outside,
    Boundary,
    Inside,
}

#[inline]
pub(crate) fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
pub(crate) fn clamp_nurbs_param(t: f64, t0: f64, t1: f64) -> f64 {
    if t >= t0 - 1e-12 && t <= t1 + 1e-12 {
        t.clamp(t0, t1)
    } else {
        t
    }
}

fn check_segment_pair_intersect(
    seg_a: &ProfileSegment2d,
    chords_a: &[[f64; 2]],
    seg_b: &ProfileSegment2d,
    chords_b: &[[f64; 2]],
    shared_ends: (bool, bool),
) -> Result<bool, BrepError> {
    let (share_end_start, share_start_end) = shared_ends;
    if !share_end_start && !share_start_end {
        if let Some(hit) = analytic_disjoint_pair_intersects(seg_a, seg_b) {
            return Ok(hit);
        }
        if let (
            ProfileSegment2d::Line { start: a0, end: a1 },
            ProfileSegment2d::Line { start: b0, end: b1 },
        ) = (seg_a, seg_b)
        {
            return Ok(segments_intersect_2d(*a0, *a1, *b0, *b1)?);
        }
        return check_chords_intersect(chords_a, chords_b, false, false);
    }

    if let (
        ProfileSegment2d::Line { start: a0, end: a1 },
        ProfileSegment2d::Line { start: b0, end: b1 },
    ) = (seg_a, seg_b)
    {
        if share_end_start && segments_fold_back(*a0, *a1, *b1)? {
            return Ok(true);
        }
        if share_start_end && segments_fold_back(*b0, *b1, *a1)? {
            return Ok(true);
        }
        if !(share_end_start && share_start_end) {
            // Two lines sharing one endpoint cannot cross elsewhere; overlap was already checked.
            return Ok(false);
        }
        return Ok(true);
    }

    if share_end_start {
        let la = chords_a.len();
        if la >= 2 && chords_b.len() >= 2 {
            let p_prev = chords_a[la - 2];
            let p_shared = chords_a[la - 1];
            let p_next = chords_b[1];
            if segments_fold_back(p_prev, p_shared, p_next)? {
                return Ok(true);
            }
        }
    }
    if share_start_end {
        let lb = chords_b.len();
        if lb >= 2 && chords_a.len() >= 2 {
            let p_prev = chords_b[lb - 2];
            let p_shared = chords_b[lb - 1];
            let p_next = chords_a[1];
            if segments_fold_back(p_prev, p_shared, p_next)? {
                return Ok(true);
            }
        }
    }

    check_chords_intersect(chords_a, chords_b, share_end_start, share_start_end)
}

fn analytic_disjoint_pair_intersects(
    seg_a: &ProfileSegment2d,
    seg_b: &ProfileSegment2d,
) -> Option<bool> {
    match (seg_a, seg_b) {
        (ProfileSegment2d::Line { start, end }, other)
        | (other, ProfileSegment2d::Line { start, end }) => match other {
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => Some(line_hits_arc(
                *start,
                *end,
                *center,
                *radius,
                Some((*start_angle, *sweep)),
            )),
            ProfileSegment2d::Circle { center, radius, .. } => {
                Some(line_hits_arc(*start, *end, *center, *radius, None))
            }
            _ => None,
        },
        (a, b) => {
            let ca = extract_arc_circle(a)?;
            let cb = extract_arc_circle(b)?;
            Some(arc_hits_arc(&ca, &cb))
        }
    }
}

struct CircleOrArc2d {
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
}

fn extract_arc_circle(seg: &ProfileSegment2d) -> Option<CircleOrArc2d> {
    match seg {
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Some(CircleOrArc2d {
            center: *center,
            radius: *radius,
            arc: Some((*start_angle, *sweep)),
        }),
        ProfileSegment2d::Circle { center, radius, .. } => Some(CircleOrArc2d {
            center: *center,
            radius: *radius,
            arc: None,
        }),
        _ => None,
    }
}

fn angle_on_arc(pt: [f64; 2], center: [f64; 2], radius: f64, arc: Option<(f64, f64)>) -> bool {
    let Some((start_angle, sweep)) = arc else {
        return true;
    };
    let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
    let eps = CLOSURE_TOL / radius.max(1.0);
    let delta = if sweep >= 0.0 {
        (ang - start_angle).rem_euclid(TAU)
    } else {
        (start_angle - ang).rem_euclid(TAU)
    };
    delta <= sweep.abs() + eps || TAU - delta <= eps
}

fn line_hits_arc(
    a: [f64; 2],
    b: [f64; 2],
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return false;
    }
    let mx = a[0] - center[0];
    let my = a[1] - center[1];
    let b_half = mx * dx + my * dy;
    let c = mx * mx + my * my - radius * radius;
    let t_seg = (-b_half / len2).clamp(0.0, 1.0);
    let q = [a[0] + t_seg * dx, a[1] + t_seg * dy];
    let d_min = dist2(q, center);
    if d_min > radius + CLOSURE_TOL {
        return false;
    }
    if (d_min - radius).abs() <= CLOSURE_TOL && angle_on_arc(q, center, radius, arc) {
        return true;
    }
    let disc = b_half * b_half - len2 * c;
    if disc < 0.0 {
        return false;
    }
    let sd = disc.sqrt();
    let eps_t = CLOSURE_TOL / len2.sqrt().max(1.0);
    for t in [(-b_half - sd) / len2, (-b_half + sd) / len2] {
        if t >= -eps_t && t <= 1.0 + eps_t {
            let tc = t.clamp(0.0, 1.0);
            let pt = [a[0] + tc * dx, a[1] + tc * dy];
            if angle_on_arc(pt, center, radius, arc) {
                return true;
            }
        }
    }
    false
}

fn arc_hits_arc(a: &CircleOrArc2d, b: &CircleOrArc2d) -> bool {
    let (c1, r1, arc1) = (a.center, a.radius, a.arc);
    let (c2, r2, arc2) = (b.center, b.radius, b.arc);
    let d = dist2(c1, c2);
    if d <= CLOSURE_TOL {
        if (r1 - r2).abs() > CLOSURE_TOL {
            return false;
        }
        let Some((s1, sw1)) = arc1 else {
            return true;
        };
        let Some((s2, sw2)) = arc2 else {
            return true;
        };
        let p10 = [c1[0] + r1 * s1.cos(), c1[1] + r1 * s1.sin()];
        let p11 = [c1[0] + r1 * (s1 + sw1).cos(), c1[1] + r1 * (s1 + sw1).sin()];
        let p20 = [c2[0] + r2 * s2.cos(), c2[1] + r2 * s2.sin()];
        let p21 = [c2[0] + r2 * (s2 + sw2).cos(), c2[1] + r2 * (s2 + sw2).sin()];
        return angle_on_arc(p10, c2, r2, arc2)
            || angle_on_arc(p11, c2, r2, arc2)
            || angle_on_arc(p20, c1, r1, arc1)
            || angle_on_arc(p21, c1, r1, arc1);
    }
    if d > r1 + r2 + CLOSURE_TOL || d < (r1 - r2).abs() - CLOSURE_TOL {
        return false;
    }
    let ux = (c2[0] - c1[0]) / d;
    let uy = (c2[1] - c1[1]) / d;
    let x = ((d * d + r1 * r1 - r2 * r2) / (2.0 * d)).clamp(-r1, r1);
    let h = (r1 * r1 - x * x).max(0.0).sqrt();
    for sign in [-1.0, 1.0] {
        let px = c1[0] + x * ux - sign * h * uy;
        let py = c1[1] + x * uy + sign * h * ux;
        let p = [px, py];
        if angle_on_arc(p, c1, r1, arc1) && angle_on_arc(p, c2, r2, arc2) {
            return true;
        }
    }
    false
}

fn segments_fold_back(
    p_prev: [f64; 2],
    p_shared: [f64; 2],
    p_next: [f64; 2],
) -> Result<bool, BrepError> {
    if orient2d(p_prev, p_shared, p_next)? == Orientation::Zero {
        let d1 = [p_shared[0] - p_prev[0], p_shared[1] - p_prev[1]];
        let d2 = [p_next[0] - p_shared[0], p_next[1] - p_shared[1]];
        if d1[0] * d2[0] + d1[1] * d2[1] < 0.0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn check_chords_intersect(
    chords_a: &[[f64; 2]],
    chords_b: &[[f64; 2]],
    skip_last_a_first_b: bool,
    skip_first_a_last_b: bool,
) -> Result<bool, BrepError> {
    let na = chords_a.len().saturating_sub(1);
    let nb = chords_b.len().saturating_sub(1);
    for (ia, pair_a) in chords_a.windows(2).enumerate() {
        for (ib, pair_b) in chords_b.windows(2).enumerate() {
            if skip_last_a_first_b && ia + 1 == na && ib == 0 {
                continue;
            }
            if skip_first_a_last_b && ia == 0 && ib + 1 == nb {
                continue;
            }
            if segments_intersect_2d(pair_a[0], pair_a[1], pair_b[0], pair_b[1])? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn loops_intersect_or_touch(a: &ProfileLoop2d, b: &ProfileLoop2d) -> Result<bool, BrepError> {
    if let (
        [
            ProfileSegment2d::Circle {
                center: c1,
                radius: r1,
                ..
            },
        ],
        [
            ProfileSegment2d::Circle {
                center: c2,
                radius: r2,
                ..
            },
        ],
    ) = (a.segments.as_slice(), b.segments.as_slice())
    {
        let d = dist2(*c1, *c2);
        return Ok(d <= r1 + r2 + CLOSURE_TOL && d >= (r1 - r2).abs() - CLOSURE_TOL);
    }

    let chords_a: Vec<Vec<[f64; 2]>> = a
        .segments
        .iter()
        .map(|s| s.sample_chords(16))
        .collect::<Result<Vec<_>, _>>()?;
    let chords_b: Vec<Vec<[f64; 2]>> = b
        .segments
        .iter()
        .map(|s| s.sample_chords(16))
        .collect::<Result<Vec<_>, _>>()?;

    for (seg_a, ca) in a.segments.iter().zip(chords_a.iter()) {
        for (seg_b, cb) in b.segments.iter().zip(chords_b.iter()) {
            if check_segment_pair_intersect(seg_a, ca, seg_b, cb, (false, false))? {
                return Ok(true);
            }
            for &pa in ca {
                for pair_b in cb.windows(2) {
                    if point_to_segment_dist2(pa, pair_b[0], pair_b[1]) <= CLOSURE_TOL {
                        return Ok(true);
                    }
                }
            }
            for &pb in cb {
                for pair_a in ca.windows(2) {
                    if point_to_segment_dist2(pb, pair_a[0], pair_a[1]) <= CLOSURE_TOL {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

fn point_in_loop_2d(pt: [f64; 2], lp: &ProfileLoop2d) -> Result<PointLoopClass, BrepError> {
    if let [ProfileSegment2d::Circle { center, radius, .. }] = lp.segments.as_slice() {
        let d = dist2(pt, *center);
        if (d - radius).abs() <= CLOSURE_TOL {
            return Ok(PointLoopClass::Boundary);
        }
        return Ok(if d < *radius {
            PointLoopClass::Inside
        } else {
            PointLoopClass::Outside
        });
    }

    let mut wn = 0_isize;
    for seg in &lp.segments {
        let pts = seg.sample_chords(24)?;
        for pair in pts.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if point_to_segment_dist2(pt, a, b) <= CLOSURE_TOL {
                return Ok(PointLoopClass::Boundary);
            }
            if a[1] <= pt[1] {
                if b[1] > pt[1] && orient2d(a, b, pt)? == Orientation::Positive {
                    wn += 1;
                }
            } else if b[1] <= pt[1] && orient2d(a, b, pt)? == Orientation::Negative {
                wn -= 1;
            }
        }
    }
    Ok(if wn != 0 {
        PointLoopClass::Inside
    } else {
        PointLoopClass::Outside
    })
}

#[inline]
fn point_to_segment_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 == 0.0 {
        return dist2(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    dist2(p, [a[0] + t * dx, a[1] + t * dy])
}

pub(crate) fn insert_line_edge(
    model: &mut BrepModel,
    v0: VertexId,
    v1: VertexId,
) -> Result<EdgeId, BrepError> {
    let p0 = model.vertex_point(v0)?;
    let p1 = model.vertex_point(v1)?;
    let d = sub3(p1, p0);
    Ok(model.edges.insert(Edge {
        start: v0,
        end: v1,
        curve: Curve::line(p0, d)?,
        t_range: (0.0, norm3(d)),
        radial_head: None,
    }))
}

pub(crate) struct SolidAdjacency {
    pub(crate) faces: Vec<FaceId>,
    pub(crate) edges: BTreeSet<EdgeId>,
    pub(crate) vertices: BTreeSet<VertexId>,
    pub(crate) face_adj_faces: BTreeMap<FaceId, BTreeSet<FaceId>>,
    pub(crate) edge_adj_faces: BTreeMap<EdgeId, BTreeSet<FaceId>>,
    pub(crate) vertex_adj_edges: BTreeMap<VertexId, BTreeSet<EdgeId>>,
    pub(crate) vertex_adj_faces: BTreeMap<VertexId, BTreeSet<FaceId>>,
}

pub(crate) fn collect_solid_adjacency(
    model: &BrepModel,
    solid_id: SolidId,
) -> Result<SolidAdjacency, BrepError> {
    let solid = model
        .solids
        .get(solid_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;

    let mut faces = Vec::new();
    for sid in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let sh = model
            .shells
            .get(sid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
        faces.extend_from_slice(&sh.faces);
    }

    let mut edges = BTreeSet::new();
    let mut vertices = BTreeSet::new();
    let mut face_adj_faces: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut edge_adj_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut vertex_adj_edges: BTreeMap<VertexId, BTreeSet<EdgeId>> = BTreeMap::new();
    let mut vertex_adj_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();

    for &fid in &faces {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in model.loop_coedges(lid)? {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                edges.insert(ce.edge);
                edge_adj_faces.entry(ce.edge).or_default().insert(fid);
                let e = model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                for vid in [e.start, e.end] {
                    vertices.insert(vid);
                    vertex_adj_edges.entry(vid).or_default().insert(ce.edge);
                    vertex_adj_faces.entry(vid).or_default().insert(fid);
                }
            }
        }
    }

    for adj_faces in edge_adj_faces.values() {
        for &fa in adj_faces {
            for &fb in adj_faces {
                if fa != fb {
                    face_adj_faces.entry(fa).or_default().insert(fb);
                }
            }
        }
    }

    Ok(SolidAdjacency {
        faces,
        edges,
        vertices,
        face_adj_faces,
        edge_adj_faces,
        vertex_adj_edges,
        vertex_adj_faces,
    })
}

/// Records complete semantic PTN records (evolutions, refs, signatures, adjacencies) for a generated solid.
pub(crate) fn record_solid_ptn(
    model: &BrepModel,
    solid_id: SolidId,
    face_roles: &BTreeMap<FaceId, PersistentRef>,
    edge_roles: &BTreeMap<EdgeId, PersistentRef>,
    vertex_roles: &BTreeMap<VertexId, PersistentRef>,
) -> Result<EvolutionHistory, BrepError> {
    let adj = collect_solid_adjacency(model, solid_id)?;
    let mut history = EvolutionHistory::new();

    for fid in adj.faces {
        let sig = FaceSignature::from_model(model, fid)?;
        let tag = TopoTag::from_face(0, fid);
        history.push_face(FaceEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![fid],
            signature: Some(sig.clone()),
        });
        history.record_face_signature(fid, sig);
        if let Some(&pref) = face_roles.get(&fid) {
            history.record_face_source_ref(tag, pref);
            history.record_face_result_ref(fid, pref);
        }
        if let Some(nbs) = adj.face_adj_faces.get(&fid) {
            let adj_refs: BTreeSet<PersistentRef> = nbs
                .iter()
                .filter_map(|nb| face_roles.get(nb).copied())
                .collect();
            if !adj_refs.is_empty() {
                history.record_face_adjacency(fid, adj_refs);
            }
        }
    }

    for eid in adj.edges {
        let mut sig = EdgeSignature::from_model(model, 0, eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_adj_faces
            .get(&eid)
            .into_iter()
            .flat_map(|set| set.iter())
            .filter_map(|fid| face_roles.get(fid).copied())
            .collect();
        sig.adjacent_face_refs = adj_refs.clone();
        sig.canonicalize();
        let tag = TopoTag::from_edge(0, eid);
        history.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![eid],
            signature: Some(sig.clone()),
        });
        history.record_edge_signature(eid, sig);
        if let Some(&pref) = edge_roles.get(&eid) {
            history.record_edge_source_ref(tag, pref);
            history.record_edge_result_ref(eid, pref);
        }
        if !adj_refs.is_empty() {
            history.record_edge_adjacency(eid, adj_refs);
        }
    }

    for vid in adj.vertices {
        let mut sig = VertexSignature::from_model(model, 0, vid)?;
        let inc_edge_refs: BTreeSet<PersistentRef> = adj
            .vertex_adj_edges
            .get(&vid)
            .into_iter()
            .flat_map(|set| set.iter())
            .filter_map(|eid| edge_roles.get(eid).copied())
            .collect();
        let inc_face_refs: BTreeSet<PersistentRef> = adj
            .vertex_adj_faces
            .get(&vid)
            .into_iter()
            .flat_map(|set| set.iter())
            .filter_map(|fid| face_roles.get(fid).copied())
            .collect();
        sig.incident_edge_refs = inc_edge_refs.clone();
        sig.incident_face_refs = inc_face_refs.clone();
        let tag = TopoTag::from_vertex(0, vid);
        history.push_vertex(VertexEvolution {
            source: tag,
            kind: EvolutionKind::Generated,
            results: vec![vid],
            signature: Some(sig.clone()),
        });
        history.record_vertex_signature(vid, sig);
        if let Some(&pref) = vertex_roles.get(&vid) {
            history.record_vertex_source_ref(tag, pref);
            history.record_vertex_result_ref(vid, pref);
        }
        let adj_refs: BTreeSet<PersistentRef> =
            inc_edge_refs.into_iter().chain(inc_face_refs).collect();
        if !adj_refs.is_empty() {
            history.record_vertex_adjacency(vid, adj_refs);
        }
    }

    Ok(history)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use cadr_nurbs::NurbsCurve2d;

    use super::{Profile2d, ProfileLoop2d, ProfileSegment2d};
    use crate::error::BrepError;

    #[test]
    fn profile_normalizes_winding_preserving_segment_ids() -> Result<(), BrepError> {
        let cw_outer = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [0.0, 4.0],
                },
                ProfileSegment2d::Line {
                    start: [0.0, 4.0],
                    end: [6.0, 4.0],
                },
                ProfileSegment2d::Line {
                    start: [6.0, 4.0],
                    end: [6.0, 0.0],
                },
                ProfileSegment2d::Line {
                    start: [6.0, 0.0],
                    end: [0.0, 0.0],
                },
            ],
            vec![10, 11, 12, 13],
        )?;
        assert!(cw_outer.signed_area()? < 0.0);

        let ccw_hole = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [1.0, 1.0],
                    end: [3.0, 1.0],
                },
                ProfileSegment2d::Line {
                    start: [3.0, 1.0],
                    end: [3.0, 2.0],
                },
                ProfileSegment2d::Line {
                    start: [3.0, 2.0],
                    end: [1.0, 2.0],
                },
                ProfileSegment2d::Line {
                    start: [1.0, 2.0],
                    end: [1.0, 1.0],
                },
            ],
            vec![20, 21, 22, 23],
        )?;
        assert!(ccw_hole.signed_area()? > 0.0);

        let prof = Profile2d::xy(cw_outer, vec![ccw_hole])?;
        assert!((prof.outer.signed_area()? - 24.0).abs() < 1e-12);
        assert!((prof.holes[0].signed_area()? + 2.0).abs() < 1e-12);
        assert_eq!(prof.outer.segment_ids, vec![13, 12, 11, 10]);
        assert_eq!(prof.holes[0].segment_ids, vec![23, 22, 21, 20]);
        Ok(())
    }

    #[test]
    fn profile_rejects_self_intersecting_hole_outside_and_bad_axes() -> Result<(), BrepError> {
        let bowtie = ProfileLoop2d::polygon(&[[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]]);
        assert!(matches!(bowtie, Err(BrepError::DegenerateTopology(_))));

        let unclosed = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [2.0, 0.0],
            },
            ProfileSegment2d::Line {
                start: [2.0, 0.0],
                end: [2.0, 2.0],
            },
            ProfileSegment2d::Line {
                start: [2.0, 2.0],
                end: [0.0, 0.1],
            },
        ]);
        assert!(matches!(unclosed, Err(BrepError::DegenerateTopology(_))));

        let dup_ids = ProfileLoop2d::new(
            vec![
                ProfileSegment2d::Line {
                    start: [0.0, 0.0],
                    end: [2.0, 0.0],
                },
                ProfileSegment2d::Line {
                    start: [2.0, 0.0],
                    end: [2.0, 2.0],
                },
                ProfileSegment2d::Line {
                    start: [2.0, 2.0],
                    end: [0.0, 0.0],
                },
            ],
            vec![1, 1, 2],
        );
        assert!(matches!(dup_ids, Err(BrepError::DegenerateTopology(_))));

        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]])?;
        let hole_outside = ProfileLoop2d::circle([7.0, 2.5], 1.0)?;
        assert!(matches!(
            Profile2d::xy(outer.clone(), vec![hole_outside]),
            Err(BrepError::DegenerateTopology(_))
        ));

        let hole_touching = ProfileLoop2d::circle([1.0, 2.5], 1.0)?;
        assert!(matches!(
            Profile2d::xy(outer.clone(), vec![hole_touching]),
            Err(BrepError::DegenerateTopology(_))
        ));

        let non_ortho = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 1.0, 0.0],
            outer.clone(),
            Vec::new(),
        );
        assert!(matches!(non_ortho, Err(BrepError::DegenerateTopology(_))));

        // Valid mixed Line + Arc + Nurbs slot area check.
        let slot = ProfileLoop2d::from_segments(vec![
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
            ProfileSegment2d::Nurbs(NurbsCurve2d::from_cartesian_weights(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                &[[4.0, 2.0], [0.0, 2.0]],
                &[1.0, 1.0],
            )?),
            ProfileSegment2d::Arc {
                center: [0.0, 1.0],
                radius: 1.0,
                start_angle: FRAC_PI_2,
                sweep: PI,
            },
        ])?;
        assert!((slot.signed_area()? - (8.0 + PI)).abs() < 1e-12);
        Ok(())
    }
}
