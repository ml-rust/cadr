//! Geometric and topological signatures for faces, edges, and vertices.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;

use cadr_predicates::ExactRational;

use crate::arena::{EdgeId, FaceId, VertexId};
use crate::error::BrepError;
use crate::surface::{
    Curve, CurveKind, SurfaceKind, check_finite3, dot3, neg3, norm3, normalize3, sub3,
};
use crate::topology::{BrepModel, gauss_legendre_16, push_knot_panels, push_uniform_panels};

use super::provenance::{PersistentRef, TopoTag};

#[inline]
pub(super) fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

pub(super) fn for_each_edge_face(
    model: &BrepModel,
    edge: EdgeId,
    mut f: impl FnMut(FaceId),
) -> Result<(), BrepError> {
    for ce_id in model.edge_coedges(edge)? {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let lp = model.loops.get(ce.face_loop).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
        })?;
        f(lp.face);
    }
    Ok(())
}

#[inline]
pub(super) fn canonical_vec3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_f64(v[0]),
        canonical_f64(v[1]),
        canonical_f64(v[2]),
    ]
}

#[inline]
pub(super) fn cmp_f64_canonical(a: f64, b: f64) -> Ordering {
    canonical_f64(a).total_cmp(&canonical_f64(b))
}

#[inline]
pub(super) fn cmp_vec3_canonical(a: &[f64; 3], b: &[f64; 3]) -> Ordering {
    cmp_f64_canonical(a[0], b[0])
        .then_with(|| cmp_f64_canonical(a[1], b[1]))
        .then_with(|| cmp_f64_canonical(a[2], b[2]))
}

#[inline]
fn all_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn unit_dot3(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    if !all_finite3(a) || !all_finite3(b) {
        return None;
    }
    let na = norm3(a);
    let nb = norm3(b);
    if !na.is_finite() || !nb.is_finite() || na == 0.0 || nb == 0.0 {
        return None;
    }
    Some((dot3(a, b) / (na * nb)).clamp(-1.0, 1.0))
}

fn clamp_curve_param(curve: &Curve, t: f64) -> f64 {
    match curve {
        Curve::Nurbs(nc) => {
            let (tmin, tmax) = nc.domain();
            if t >= tmin - 1e-12 && t <= tmax + 1e-12 {
                t.clamp(tmin, tmax)
            } else {
                t
            }
        }
        _ => t,
    }
}

fn dominant_sign_negative(v: [f64; 3]) -> Option<bool> {
    for c in v {
        if c.abs() > 1e-9 {
            return Some(c < 0.0);
        }
    }
    let mut best_abs = 0.0;
    let mut best_val = 0.0;
    for c in v {
        let a = c.abs();
        if a > best_abs {
            best_abs = a;
            best_val = c;
        }
    }
    if best_abs > 0.0 {
        Some(best_val < 0.0)
    } else {
        None
    }
}

fn edge_arc_length(curve: &Curve, t0: f64, t1: f64) -> Result<f64, BrepError> {
    match curve {
        Curve::Line { .. } => {
            let p0 = curve.try_eval(t0)?;
            let p1 = curve.try_eval(t1)?;
            Ok(norm3(sub3(p1, p0)))
        }
        Curve::Circle { radius, .. } => Ok((t1 - t0).abs() * *radius),
        Curve::Ellipse { .. } | Curve::Nurbs(_) => {
            let ta = clamp_curve_param(curve, t0);
            let tb = clamp_curve_param(curve, t1);
            let mut panels = Vec::new();
            match curve {
                Curve::Nurbs(nc) => push_knot_panels(ta, tb, nc.knots(), 1e-14, &mut panels),
                _ => push_uniform_panels(ta, tb, FRAC_PI_2, &mut panels),
            }
            let (nodes, weights) = gauss_legendre_16();
            let mut total = 0.0_f64;
            for &(pa, pb) in &panels {
                let ht = 0.5 * (pb - pa);
                let ct = 0.5 * (pa + pb);
                for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
                    let t = clamp_curve_param(curve, ct + ht * xt);
                    let deriv = curve.try_derivative(t)?;
                    total += ht * wt * norm3(deriv);
                }
            }
            Ok(total)
        }
    }
}

/// Geometric signature describing a face for downstream persistent naming.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceSignature {
    /// Analytic surface classification of the face.
    pub kind: SurfaceKind,
    /// Outward unit normal at the face evaluation origin.
    pub normal: [f64; 3],
    /// Approximate boundary centroid in 3D.
    pub centroid: [f64; 3],
    /// Surface area of the face.
    pub area: f64,
}

impl FaceSignature {
    /// Extracts a canonicalized [`FaceSignature`] from `face` inside `model`.
    pub fn from_model(model: &BrepModel, face: FaceId) -> Result<Self, BrepError> {
        let (kind, normal, centroid, area) = model.face_centroid_and_area(face)?;
        check_finite3(normal, "face signature normal")?;
        check_finite3(centroid, "face signature centroid")?;
        if !area.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "face {face:?} has non-finite area {area}"
            )));
        }
        Ok(Self {
            kind,
            normal: canonical_vec3(normal),
            centroid: canonical_vec3(centroid),
            area: canonical_f64(area),
        })
    }

    /// Computes compatibility-checked distance between two face signatures.
    ///
    /// Returns `None` when surface kinds differ, fields are non-finite, normals are degenerate,
    /// or `dot(normal_self, normal_other) < 0.5`.
    pub fn distance(&self, other: &Self) -> Option<f64> {
        if self.kind != other.kind {
            return None;
        }
        if !all_finite3(self.centroid)
            || !all_finite3(other.centroid)
            || !self.area.is_finite()
            || !other.area.is_finite()
        {
            return None;
        }
        let normal_dot = unit_dot3(self.normal, other.normal)?;
        if normal_dot < 0.5 {
            return None;
        }

        let centroid_dist = norm3(sub3(self.centroid, other.centroid));
        let normal_penalty = (1.0 - normal_dot).max(0.0);
        let area_scale = (self.area.abs() + other.area.abs()).max(1e-12);
        let area_penalty = (self.area - other.area).abs() / area_scale;
        let total = centroid_dist + normal_penalty + area_penalty;
        total.is_finite().then_some(canonical_f64(total))
    }

    /// Provides a strict total ordering over [`FaceSignature`] values for deterministic tie-breaking.
    pub fn cmp_deterministic(&self, other: &Self) -> Ordering {
        self.kind
            .cmp(&other.kind)
            .then_with(|| cmp_vec3_canonical(&self.normal, &other.normal))
            .then_with(|| cmp_vec3_canonical(&self.centroid, &other.centroid))
            .then_with(|| cmp_f64_canonical(self.area, other.area))
    }
}

/// Canonicalized geometric and adjacency signature describing an edge.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeSignature {
    /// Curve classification of the edge.
    pub kind: CurveKind,
    /// Topological tags of faces adjacent to this edge.
    pub adjacent_faces: BTreeSet<TopoTag>,
    /// Semantic persistent references of faces adjacent to this edge.
    pub adjacent_face_refs: BTreeSet<PersistentRef>,
    /// Canonicalized endpoint coordinates (sorted lexicographically after `-0.0 -> 0.0`).
    pub endpoints: [[f64; 3]; 2],
    /// Unit endpoint tangents aligned with `endpoints` (swapped+negated on endpoint swap, sign-normalized on closed loops).
    pub tangents: [[f64; 3]; 2],
    /// Midpoint coordinates evaluated along the curve domain.
    pub midpoint: [f64; 3],
    /// Total arc length of the edge.
    pub length: f64,
}

impl EdgeSignature {
    /// Extracts and canonicalizes an [`EdgeSignature`] from `edge` in model `source`.
    pub fn from_model(model: &BrepModel, source: u32, edge: EdgeId) -> Result<Self, BrepError> {
        let e = model
            .edges
            .get(edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?;
        let (t0, t1) = e.t_range;
        if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {edge:?} has invalid parameter range ({t0}, {t1})"
            )));
        }

        let p0 = model.vertex_point(e.start)?;
        let p1 = model.vertex_point(e.end)?;
        check_finite3(p0, "edge start point")?;
        check_finite3(p1, "edge end point")?;

        let t0_c = clamp_curve_param(&e.curve, t0);
        let t1_c = clamp_curve_param(&e.curve, t1);
        let tan0 = normalize3(e.curve.try_derivative(t0_c)?, "edge start tangent")?;
        let tan1 = normalize3(e.curve.try_derivative(t1_c)?, "edge end tangent")?;
        let t_mid = clamp_curve_param(&e.curve, 0.5 * (t0 + t1));
        let midpoint = e.curve.try_eval(t_mid)?;
        check_finite3(midpoint, "edge midpoint")?;
        let length = edge_arc_length(&e.curve, t0, t1)?;
        if !length.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {edge:?} has non-finite length {length}"
            )));
        }

        let mut adjacent_faces = BTreeSet::new();
        for_each_edge_face(model, edge, |fid| {
            adjacent_faces.insert(TopoTag::from_face(source, fid));
        })?;

        let mut sig = Self {
            kind: e.curve.kind(),
            adjacent_faces,
            adjacent_face_refs: BTreeSet::new(),
            endpoints: [p0, p1],
            tangents: [tan0, tan1],
            midpoint,
            length,
        };
        sig.canonicalize();
        Ok(sig)
    }

    /// Canonicalizes `-0.0 -> 0.0`, endpoint ordering, swapped/negated tangents, and closed-loop tangent signs.
    pub fn canonicalize(&mut self) {
        self.endpoints[0] = canonical_vec3(self.endpoints[0]);
        self.endpoints[1] = canonical_vec3(self.endpoints[1]);
        self.tangents[0] = canonical_vec3(self.tangents[0]);
        self.tangents[1] = canonical_vec3(self.tangents[1]);
        self.midpoint = canonical_vec3(self.midpoint);
        self.length = canonical_f64(self.length);

        match cmp_vec3_canonical(&self.endpoints[0], &self.endpoints[1]) {
            Ordering::Greater => {
                self.endpoints.swap(0, 1);
                let old0 = self.tangents[0];
                let old1 = self.tangents[1];
                self.tangents[0] = canonical_vec3(neg3(old1));
                self.tangents[1] = canonical_vec3(neg3(old0));
            }
            Ordering::Equal => {
                let fwd0 = self.tangents[0];
                let fwd1 = self.tangents[1];
                let rev0 = canonical_vec3(neg3(fwd1));
                let rev1 = canonical_vec3(neg3(fwd0));
                let flip = match (dominant_sign_negative(fwd0), dominant_sign_negative(rev0)) {
                    (Some(true), Some(false)) => true,
                    (Some(false), Some(true)) => false,
                    _ => {
                        cmp_vec3_canonical(&fwd0, &rev0)
                            .then_with(|| cmp_vec3_canonical(&fwd1, &rev1))
                            == Ordering::Less
                    }
                };
                if flip {
                    self.tangents = [rev0, rev1];
                }
            }
            Ordering::Less => {}
        }
    }

    /// Returns a canonicalized copy of `self`.
    pub fn canonicalized(mut self) -> Self {
        self.canonicalize();
        self
    }

    /// Computes compatibility-checked distance between two edge signatures.
    ///
    /// Returns `None` when curve kinds differ or geometric fields are non-finite.
    pub fn distance(&self, other: &Self) -> Option<f64> {
        if self.kind != other.kind {
            return None;
        }
        if !all_finite3(self.endpoints[0])
            || !all_finite3(self.endpoints[1])
            || !all_finite3(other.endpoints[0])
            || !all_finite3(other.endpoints[1])
            || !all_finite3(self.midpoint)
            || !all_finite3(other.midpoint)
            || !self.length.is_finite()
            || !other.length.is_finite()
        {
            return None;
        }

        let td0 = unit_dot3(self.tangents[0], other.tangents[0])?;
        let td1 = unit_dot3(self.tangents[1], other.tangents[1])?;
        let ep_direct = 0.5
            * (norm3(sub3(self.endpoints[0], other.endpoints[0]))
                + norm3(sub3(self.endpoints[1], other.endpoints[1])));
        let tan_direct = 0.5 * ((1.0 - td0) + (1.0 - td1));

        let tr0 = unit_dot3(self.tangents[0], neg3(other.tangents[1]))?;
        let tr1 = unit_dot3(self.tangents[1], neg3(other.tangents[0]))?;
        let ep_rev = 0.5
            * (norm3(sub3(self.endpoints[0], other.endpoints[1]))
                + norm3(sub3(self.endpoints[1], other.endpoints[0])));
        let tan_rev = 0.5 * ((1.0 - tr0) + (1.0 - tr1));

        let end_score = (ep_direct + 0.5 * tan_direct).min(ep_rev + 0.5 * tan_rev);
        let mid_dist = norm3(sub3(self.midpoint, other.midpoint));
        let len_scale = (self.length.abs() + other.length.abs()).max(1e-12);
        let len_pen = (self.length - other.length).abs() / len_scale;
        let total = end_score + mid_dist + len_pen;
        total.is_finite().then_some(canonical_f64(total))
    }

    /// Provides a strict total ordering over [`EdgeSignature`] values for deterministic tie-breaking.
    pub fn cmp_deterministic(&self, other: &Self) -> Ordering {
        self.kind
            .cmp(&other.kind)
            .then_with(|| cmp_vec3_canonical(&self.endpoints[0], &other.endpoints[0]))
            .then_with(|| cmp_vec3_canonical(&self.endpoints[1], &other.endpoints[1]))
            .then_with(|| cmp_vec3_canonical(&self.tangents[0], &other.tangents[0]))
            .then_with(|| cmp_vec3_canonical(&self.tangents[1], &other.tangents[1]))
            .then_with(|| cmp_vec3_canonical(&self.midpoint, &other.midpoint))
            .then_with(|| cmp_f64_canonical(self.length, other.length))
            .then_with(|| self.adjacent_face_refs.cmp(&other.adjacent_face_refs))
            .then_with(|| self.adjacent_faces.cmp(&other.adjacent_faces))
    }
}

/// Geometric and incidence signature describing a vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct VertexSignature {
    /// Floating-point 3D vertex coordinates (canonicalized with `-0.0 -> 0.0`).
    pub position: [f64; 3],
    /// Exact rational 3D coordinates when available on the vertex.
    pub exact_position: Option<[ExactRational; 3]>,
    /// Topological tags of edges incident to this vertex.
    pub incident_edges: BTreeSet<TopoTag>,
    /// Topological tags of faces incident to this vertex.
    pub incident_faces: BTreeSet<TopoTag>,
    /// Semantic persistent references of edges incident to this vertex.
    pub incident_edge_refs: BTreeSet<PersistentRef>,
    /// Semantic persistent references of faces incident to this vertex.
    pub incident_face_refs: BTreeSet<PersistentRef>,
}

impl VertexSignature {
    /// Extracts a [`VertexSignature`] including incident edges and faces from `vertex` in `model`.
    pub fn from_model(model: &BrepModel, source: u32, vertex: VertexId) -> Result<Self, BrepError> {
        let v = model
            .vertices
            .get(vertex)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vertex:?}")))?;
        check_finite3(v.point, "vertex signature position")?;

        let mut incident_edges = BTreeSet::new();
        let mut incident_faces = BTreeSet::new();
        for (eid, edge) in model.edges.iter() {
            if edge.start == vertex || edge.end == vertex {
                incident_edges.insert(TopoTag::from_edge(source, eid));
                for_each_edge_face(model, eid, |fid| {
                    incident_faces.insert(TopoTag::from_face(source, fid));
                })?;
            }
        }

        Ok(Self {
            position: canonical_vec3(v.point),
            exact_position: v.exact.clone(),
            incident_edges,
            incident_faces,
            incident_edge_refs: BTreeSet::new(),
            incident_face_refs: BTreeSet::new(),
        })
    }

    /// Computes distance between two vertex signatures (`0.0` on exact rational match, else Euclidean).
    ///
    /// Returns `None` if floating-point positions are non-finite when exact rationals do not match.
    pub fn distance(&self, other: &Self) -> Option<f64> {
        if let (Some(a), Some(b)) = (&self.exact_position, &other.exact_position)
            && a == b
        {
            return Some(0.0);
        }
        if !all_finite3(self.position) || !all_finite3(other.position) {
            return None;
        }
        let d = norm3(sub3(self.position, other.position));
        d.is_finite().then_some(canonical_f64(d))
    }

    /// Provides a strict total ordering over [`VertexSignature`] values for deterministic tie-breaking.
    pub fn cmp_deterministic(&self, other: &Self) -> Ordering {
        cmp_vec3_canonical(&self.position, &other.position)
            .then_with(|| self.exact_position.cmp(&other.exact_position))
            .then_with(|| self.incident_edge_refs.cmp(&other.incident_edge_refs))
            .then_with(|| self.incident_face_refs.cmp(&other.incident_face_refs))
            .then_with(|| self.incident_edges.cmp(&other.incident_edges))
            .then_with(|| self.incident_faces.cmp(&other.incident_faces))
    }
}
