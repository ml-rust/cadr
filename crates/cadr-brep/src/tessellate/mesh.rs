//! Edge-first adaptive watertight B-Rep tessellation and render-buffer export.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use cadr_predicates::{Orientation, orient2d};

use crate::arena::{CoEdgeId, EdgeId, FaceId, SolidId, VertexId};
use crate::error::BrepError;
use crate::surface::{
    Curve, Curve2d, Surface, add3, check_finite3, cross3, dot3, neg3, norm_sq3, norm3, normalize3,
    scale3, sub3,
};
use crate::topology::{BrepModel, CheckedFaceLoops, Edge, Face};
use crate::trim::{
    PointInUv, build_synchronized_pcurve, classify_2d_point_in_polys, surface_periodicity,
    unwrap_periodic_uv_sequence, wrap_near,
};

use super::cdt::{signed_twice_area_2d, triangulate_2d_cdt};

const SHARP_EDGE_ANGLE_RAD: f64 = 0.5 * PI / 180.0;
const MAX_CURVE_SUBDIV_DEPTH: usize = 14;
const UV_MERGE_TOL: f64 = 1e-7;
const POLE_BRIDGE_3D_TOL: f64 = 1e-6;

/// Two-tier adaptive tessellation level of detail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TessellationLod {
    /// Interactive coarse preview LOD for dragging and viewport navigation.
    Drag,
    /// High-precision engineering LOD with tight chordal and angular tolerances.
    Fine,
    /// Caller-supplied tolerance configuration.
    Custom(TessellationConfig),
}

impl TessellationLod {
    /// Resolves the [`TessellationConfig`] associated with this LOD preset.
    #[must_use]
    pub const fn config(self) -> TessellationConfig {
        match self {
            Self::Drag => TessellationConfig::drag(),
            Self::Fine => TessellationConfig::fine(),
            Self::Custom(cfg) => cfg,
        }
    }
}

/// Tolerance configuration governing adaptive curve and surface discretization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TessellationConfig {
    /// Maximum allowed chordal sagitta deviation in model units (`> 0.0`).
    pub chordal_tolerance: f64,
    /// Maximum allowed angular deviation in radians between consecutive tangents/normals (`> 0.0`).
    pub angular_tolerance: f64,
    /// Optional upper bound on discretized segment length (`> 0.0` when `Some`).
    pub max_edge_length: Option<f64>,
    /// Minimum subdivision count applied to each topological edge (`>= 1`).
    pub min_edge_subdivisions: usize,
}

impl Default for TessellationConfig {
    #[inline]
    fn default() -> Self {
        Self::fine()
    }
}

impl TessellationConfig {
    /// Coarse preset for interactive viewport manipulation.
    #[must_use]
    pub const fn drag() -> Self {
        Self {
            chordal_tolerance: 5e-2,
            angular_tolerance: PI / 6.0,
            max_edge_length: None,
            min_edge_subdivisions: 1,
        }
    }

    /// Fine preset targeting `< 0.5%` curved volume accuracy.
    #[must_use]
    pub const fn fine() -> Self {
        Self {
            chordal_tolerance: 2e-3,
            angular_tolerance: PI / 24.0,
            max_edge_length: None,
            min_edge_subdivisions: 1,
        }
    }

    /// Checks that all tolerances are finite and strictly positive.
    pub fn validate(&self) -> Result<(), BrepError> {
        if !self.chordal_tolerance.is_finite() || self.chordal_tolerance <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "chordal_tolerance must be finite and positive, got {}",
                self.chordal_tolerance
            )));
        }
        if !self.angular_tolerance.is_finite() || self.angular_tolerance <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "angular_tolerance must be finite and positive, got {}",
                self.angular_tolerance
            )));
        }
        if let Some(max_len) = self.max_edge_length
            && (!max_len.is_finite() || max_len <= 0.0)
        {
            return Err(BrepError::DegenerateTopology(format!(
                "max_edge_length must be finite and positive, got {max_len}"
            )));
        }
        Ok(())
    }
}

/// Discretized B-Rep edge polyline referencing [`TessellatedMesh::welded_positions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TessellatedEdge {
    /// Source topological edge handle.
    pub edge: EdgeId,
    /// Ordered indices into [`TessellatedMesh::welded_positions`] from `edge.start` to `edge.end`.
    pub vertex_indices: Vec<usize>,
    /// `true` when dihedral angle exceeds `0.5 deg` (or radial degree != 2);
    /// `false` on periodic seams and G1-continuous tangent blends.
    pub is_sharp: bool,
}

/// Relative-to-eye `f32` render buffers derived from a [`TessellatedMesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct RenderMeshF32 {
    /// Vertex positions shifted by `origin_shift` in `f64` prior to `f32` conversion.
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex outward unit normals matching `positions`.
    pub normals: Vec<[f32; 3]>,
    /// Flat triangle index buffer (`len == 3 * triangle_faces.len()`).
    pub indices: Vec<u32>,
    /// Source [`FaceId`] per triangle (`len == indices.len() / 3`).
    pub triangle_faces: Vec<FaceId>,
}

/// Watertight welded `f64` triangle mesh with exact topological provenance maps.
#[derive(Debug, Clone, PartialEq)]
pub struct TessellatedMesh {
    /// Welded 3D `f64` vertex coordinates shared across all incident edges and faces.
    pub welded_positions: Vec<[f64; 3]>,
    /// Outward-oriented triangle vertex triplets indexing `welded_positions`.
    pub welded_triangles: Vec<[usize; 3]>,
    /// Outward unit `f64` corner normals `[n0, n1, n2]` per triangle.
    pub face_normals: Vec<[[f64; 3]; 3]>,
    /// Source [`FaceId`] per triangle (`len == welded_triangles.len()`).
    pub triangle_faces: Vec<FaceId>,
    /// Discretized B-Rep edge polylines ordered by [`EdgeId`].
    pub edges: Vec<TessellatedEdge>,
    /// Map from each B-Rep [`VertexId`] to its index in `welded_positions`.
    pub vertices: BTreeMap<VertexId, usize>,
}

impl TessellatedMesh {
    /// Exports GPU-ready relative-to-eye `f32` render buffers shifted by `origin_shift`.
    ///
    /// Subtracts `origin_shift` in `f64` before casting to `f32` to eliminate large-coordinate
    /// precision jitter, and splits vertices across sharp edges where corner normals differ.
    pub fn to_render_buffers(&self, origin_shift: [f64; 3]) -> RenderMeshF32 {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut indices = Vec::with_capacity(self.welded_triangles.len() * 3);
        let mut corner_map: BTreeMap<(usize, [u32; 3]), u32> = BTreeMap::new();

        for (tri, nrm_tri) in self.welded_triangles.iter().zip(self.face_normals.iter()) {
            for (&vi, &n64) in tri.iter().zip(nrm_tri.iter()) {
                let p64 = self.welded_positions[vi];
                let shifted = [
                    (p64[0] - origin_shift[0]) as f32,
                    (p64[1] - origin_shift[1]) as f32,
                    (p64[2] - origin_shift[2]) as f32,
                ];
                let nf32 = normalize_f32([n64[0] as f32, n64[1] as f32, n64[2] as f32]);
                let key = (vi, canonical_f32_bits(nf32));
                let out_idx = if let Some(&existing) = corner_map.get(&key) {
                    existing
                } else {
                    let next_idx = u32::try_from(positions.len()).unwrap_or(u32::MAX);
                    positions.push(shifted);
                    normals.push(nf32);
                    corner_map.insert(key, next_idx);
                    next_idx
                };
                indices.push(out_idx);
            }
        }

        RenderMeshF32 {
            positions,
            normals,
            indices,
            triangle_faces: self.triangle_faces.clone(),
        }
    }

    /// Computes shift-invariant signed enclosed volume via the Divergence Theorem.
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let Some(&anchor) = self.welded_positions.first() else {
            return 0.0;
        };
        let mut sum = 0.0_f64;
        for &[ia, ib, ic] in &self.welded_triangles {
            let a = sub3(self.welded_positions[ia], anchor);
            let b = sub3(self.welded_positions[ib], anchor);
            let c = sub3(self.welded_positions[ic], anchor);
            sum += dot3(a, cross3(b, c));
        }
        sum / 6.0
    }

    /// Computes total surface area summed across all triangles.
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        let mut sum = 0.0_f64;
        for &[ia, ib, ic] in &self.welded_triangles {
            let ab = sub3(self.welded_positions[ib], self.welded_positions[ia]);
            let ac = sub3(self.welded_positions[ic], self.welded_positions[ia]);
            sum += 0.5 * norm3(cross3(ab, ac));
        }
        sum
    }
}

impl BrepModel {
    /// Tessellates closed manifold `solid_id` at `lod` into a watertight [`TessellatedMesh`].
    pub fn tessellate_solid(
        &self,
        solid_id: SolidId,
        lod: TessellationLod,
    ) -> Result<TessellatedMesh, BrepError> {
        tessellate_solid(self, solid_id, lod)
    }
}

/// Tessellates closed manifold `solid_id` in `model` at `lod` into a [`TessellatedMesh`].
pub fn tessellate_solid(
    model: &BrepModel,
    solid_id: SolidId,
    lod: TessellationLod,
) -> Result<TessellatedMesh, BrepError> {
    let config = lod.config();
    config.validate()?;

    let checked = model.check_solid_topology(solid_id)?;

    // 1. Vertex pass: deterministic BTreeSet order into welded_positions.
    let mut welded_positions = Vec::with_capacity(checked.vertices.len());
    let mut vertex_map: BTreeMap<VertexId, usize> = BTreeMap::new();
    for &vid in &checked.vertices {
        let v = model
            .vertices
            .get(vid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vid:?}")))?;
        check_finite3(v.point, "solid vertex")?;
        let idx = welded_positions.len();
        welded_positions.push(v.point);
        vertex_map.insert(vid, idx);
    }

    // 2. Edge pass: discretize each EdgeId once and evaluate edge sharpness.
    let mut edge_chains: BTreeMap<EdgeId, Vec<usize>> = BTreeMap::new();
    let mut edge_params: BTreeMap<EdgeId, Vec<f64>> = BTreeMap::new();
    let mut edges_out = Vec::with_capacity(checked.edges.len());

    for &eid in &checked.edges {
        let edge = model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let params = discretize_edge_params(edge, &config)?;
        let mut chain = Vec::with_capacity(params.len());
        let start_idx = *vertex_map.get(&edge.start).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing start vertex {:?}", edge.start))
        })?;
        let end_idx = *vertex_map.get(&edge.end).ok_or_else(|| {
            BrepError::InvalidEntityId(format!("missing end vertex {:?}", edge.end))
        })?;

        chain.push(start_idx);
        if params.len() > 2 {
            for &t in &params[1..(params.len() - 1)] {
                let p = edge.curve.try_eval(t)?;
                let idx = welded_positions.len();
                welded_positions.push(p);
                chain.push(idx);
            }
        }
        chain.push(end_idx);

        let is_sharp = compute_edge_sharpness(model, eid, edge)?;
        edges_out.push(TessellatedEdge {
            edge: eid,
            vertex_indices: chain.clone(),
            is_sharp,
        });
        edge_chains.insert(eid, chain);
        edge_params.insert(eid, params);
    }

    // 3. Face pass: watertight planar and curved tessellation sharing edge_chains.
    //    Per-face tessellation runs independently into a deterministic BTreeMap<FaceId, FaceTessellation>,
    //    followed by sequential BTreeMap-ordered vertex welding & index assembly for bit-identical output.
    let base_welded_len = welded_positions.len();
    let all_face_loops: Vec<&CheckedFaceLoops> = checked
        .shell_faces
        .iter()
        .flat_map(|sf| sf.iter())
        .collect();

    let face_results: BTreeMap<FaceId, FaceTessellation> = {
        let ctx = TessContext {
            model,
            config: &config,
            edge_chains: &edge_chains,
            edge_params: &edge_params,
            welded_positions: &welded_positions,
        };
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            all_face_loops
                .par_iter()
                .map(|fl| tessellate_face(&ctx, fl).map(|ft| (fl.face_id, ft)))
                .collect::<Result<BTreeMap<FaceId, FaceTessellation>, BrepError>>()?
        }
        #[cfg(not(feature = "rayon"))]
        {
            all_face_loops
                .iter()
                .map(|fl| tessellate_face(&ctx, fl).map(|ft| (fl.face_id, ft)))
                .collect::<Result<BTreeMap<FaceId, FaceTessellation>, BrepError>>()?
        }
    };

    let mut out = MeshBuffers::default();
    for (face_id, ft) in face_results {
        let steiner_offset = welded_positions.len();
        welded_positions.extend_from_slice(&ft.local_positions);
        let remap = |idx: usize| {
            if idx < base_welded_len {
                idx
            } else {
                steiner_offset + (idx - base_welded_len)
            }
        };
        for ([ia, ib, ic], nrm) in ft.welded_triangles.into_iter().zip(ft.face_normals) {
            out.welded_triangles.push([remap(ia), remap(ib), remap(ic)]);
            out.face_normals.push(nrm);
            out.triangle_faces.push(face_id);
        }
    }

    Ok(TessellatedMesh {
        welded_positions,
        welded_triangles: out.welded_triangles,
        face_normals: out.face_normals,
        triangle_faces: out.triangle_faces,
        edges: edges_out,
        vertices: vertex_map,
    })
}

#[derive(Default)]
struct MeshBuffers {
    welded_triangles: Vec<[usize; 3]>,
    face_normals: Vec<[[f64; 3]; 3]>,
    triangle_faces: Vec<FaceId>,
}

#[derive(Default)]
struct FaceTessellation {
    local_positions: Vec<[f64; 3]>,
    welded_triangles: Vec<[usize; 3]>,
    face_normals: Vec<[[f64; 3]; 3]>,
}

struct TessContext<'a> {
    model: &'a BrepModel,
    config: &'a TessellationConfig,
    edge_chains: &'a BTreeMap<EdgeId, Vec<usize>>,
    edge_params: &'a BTreeMap<EdgeId, Vec<f64>>,
    welded_positions: &'a [[f64; 3]],
}

#[derive(Debug, Clone, Copy)]
struct UvBoundaryNode {
    uv: [f64; 2],
    welded_idx: usize,
    virtual_pole_next: bool,
}

struct UvFaceBoundary {
    outer: Vec<UvBoundaryNode>,
    inners: Vec<Vec<UvBoundaryNode>>,
    seam_u: Vec<f64>,
    seam_v: Vec<f64>,
    has_seam: bool,
}

#[inline]
fn normalize_f32(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn canonical_f32_bits(v: [f32; 3]) -> [u32; 3] {
    [
        if v[0] == 0.0 { 0.0_f32 } else { v[0] }.to_bits(),
        if v[1] == 0.0 { 0.0_f32 } else { v[1] }.to_bits(),
        if v[2] == 0.0 { 0.0_f32 } else { v[2] }.to_bits(),
    ]
}

fn circle_arc_subdivs(
    radius: f64,
    sweep: f64,
    config: &TessellationConfig,
    is_closed_loop: bool,
) -> usize {
    let abs_sweep = sweep.abs();
    if abs_sweep <= 1e-14 {
        return config.min_edge_subdivisions.max(1);
    }
    let chord_step = if config.chordal_tolerance < radius && radius > 1e-15 {
        let ratio = (1.0 - config.chordal_tolerance / radius).clamp(-1.0, 1.0);
        (2.0 * ratio.acos()).max(1e-5)
    } else {
        PI
    };
    let mut step = chord_step.min(config.angular_tolerance);
    if let Some(max_len) = config.max_edge_length
        && radius > 1e-15
    {
        let len_step = if max_len < 2.0 * radius {
            (2.0 * (max_len / (2.0 * radius)).clamp(0.0, 1.0).asin()).max(1e-5)
        } else {
            PI
        };
        step = step.min(len_step);
    }

    let mut n = (abs_sweep / step).ceil().max(1.0) as usize;
    n = n.max(config.min_edge_subdivisions.max(1));
    if is_closed_loop {
        n = n.max(4);
    } else if abs_sweep > PI {
        n = n.max(2);
    }
    n
}

fn linear_subdivs(length: f64, config: &TessellationConfig) -> usize {
    let mut n = config.min_edge_subdivisions.max(1);
    if let Some(max_len) = config.max_edge_length
        && length > 0.0
    {
        n = n.max((length / max_len).ceil().max(1.0) as usize);
    }
    n
}

fn uniform_params(t0: f64, t1: f64, n_seg: usize) -> Vec<f64> {
    let n = n_seg.max(1);
    let mut out = Vec::with_capacity(n + 1);
    let dt = (t1 - t0) / (n as f64);
    for k in 0..=n {
        if k == n {
            out.push(t1);
        } else {
            out.push(t0 + (k as f64) * dt);
        }
    }
    out
}

fn discretize_edge_params(edge: &Edge, config: &TessellationConfig) -> Result<Vec<f64>, BrepError> {
    let (t0, t1) = edge.t_range;
    let is_closed = edge.start == edge.end;
    match &edge.curve {
        Curve::Line { dir, .. } => {
            let len = norm3(*dir) * (t1 - t0);
            Ok(uniform_params(t0, t1, linear_subdivs(len, config)))
        }
        Curve::Circle { radius, .. } => {
            let n = circle_arc_subdivs(*radius, t1 - t0, config, is_closed);
            Ok(uniform_params(t0, t1, n))
        }
        Curve::Ellipse { .. } => {
            let seed_count = config
                .min_edge_subdivisions
                .max(if is_closed { 8 } else { 4 });
            let seeds = uniform_params(t0, t1, seed_count);
            subdivide_curve_adaptive(&edge.curve, &seeds, config)
        }
        Curve::Nurbs(nc) => {
            let mut seeds = collect_knot_seeds(t0, t1, nc.knots(), nc.degree(), is_closed, config);
            if seeds.len() < 3 {
                let min_n = config
                    .min_edge_subdivisions
                    .max(if is_closed { 4 } else { 2 });
                seeds = uniform_params(t0, t1, min_n);
            }
            subdivide_curve_adaptive(&edge.curve, &seeds, config)
        }
    }
}

const MAX_SMOOTH_KNOT_SEEDS: usize = 16;

fn extract_interior_knots(t0: f64, t1: f64, knots: &[f64], degree: usize, eps: f64) -> Vec<f64> {
    let mut interior: Vec<(f64, usize)> = Vec::new();
    for &k in knots {
        if k > t0 + eps && k < t1 - eps {
            if let Some(last) = interior.last_mut()
                && (k - last.0).abs() <= eps
            {
                last.1 += 1;
            } else {
                interior.push((k, 1));
            }
        }
    }

    let corner_mult = degree.max(1);
    let mut corners = Vec::new();
    let mut smooth = Vec::new();
    for (k, mult) in interior {
        if mult >= corner_mult {
            corners.push(k);
        } else {
            smooth.push(k);
        }
    }

    let mut pts = Vec::with_capacity(corners.len() + smooth.len().min(MAX_SMOOTH_KNOT_SEEDS) + 2);
    pts.push(t0);
    pts.extend(corners);
    if smooth.len() <= MAX_SMOOTH_KNOT_SEEDS {
        pts.extend(smooth);
    } else {
        // Evenly stride smooth knots so adaptive subdivision refines to tolerance without
        // forcing O(N) vertices on dense C^2 splines.
        for i in 0..MAX_SMOOTH_KNOT_SEEDS {
            let idx = ((i + 1) * smooth.len()) / (MAX_SMOOTH_KNOT_SEEDS + 1);
            pts.push(smooth[idx]);
        }
    }
    pts.push(t1);
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| (*a - *b).abs() <= eps);
    pts
}

fn ensure_min_subdivisions(pts: &mut Vec<f64>, t0: f64, t1: f64, min_segs: usize, eps: f64) {
    if pts.len().saturating_sub(1) >= min_segs {
        return;
    }
    for u in uniform_params(t0, t1, min_segs) {
        if pts.iter().all(|&p| (p - u).abs() > eps) {
            pts.push(u);
        }
    }
    pts.sort_by(f64::total_cmp);
}

fn collect_knot_seeds(
    t0: f64,
    t1: f64,
    knots: &[f64],
    degree: usize,
    is_closed: bool,
    config: &TessellationConfig,
) -> Vec<f64> {
    let span = t1 - t0;
    let eps = 1e-12 * span.max(1.0);
    let mut pts = extract_interior_knots(t0, t1, knots, degree, eps);

    let min_segs = config
        .min_edge_subdivisions
        .max(if is_closed { 4 } else { 2 });
    ensure_min_subdivisions(&mut pts, t0, t1, min_segs, eps);
    pts
}

fn subdivide_curve_adaptive(
    curve: &Curve,
    seeds: &[f64],
    config: &TessellationConfig,
) -> Result<Vec<f64>, BrepError> {
    let mut out = Vec::with_capacity(seeds.len() * 2);
    if let Some(&first) = seeds.first() {
        out.push(first);
    }
    for pair in seeds.windows(2) {
        subdivide_curve_interval(curve, pair[0], pair[1], 0, config, &mut out)?;
    }
    if let (Some(&t0), Some(&t1)) = (seeds.first(), seeds.last()) {
        let min_segs = config.min_edge_subdivisions.max(1);
        ensure_min_subdivisions(&mut out, t0, t1, min_segs, 1e-11 * (t1 - t0).max(1.0));
    }
    Ok(out)
}

fn subdivide_curve_interval(
    curve: &Curve,
    ta: f64,
    tb: f64,
    depth: usize,
    config: &TessellationConfig,
    out: &mut Vec<f64>,
) -> Result<(), BrepError> {
    if depth >= MAX_CURVE_SUBDIV_DEPTH || (tb - ta).abs() <= 1e-13 * (ta.abs() + tb.abs() + 1.0) {
        out.push(tb);
        return Ok(());
    }
    let tm = 0.5 * (ta + tb);
    let pa = curve.try_eval(ta)?;
    let pm = curve.try_eval(tm)?;
    let pb = curve.try_eval(tb)?;

    let sagitta = point_to_segment_dist3(pm, pa, pb);
    let mut need_split = sagitta > config.chordal_tolerance;

    if !need_split
        && let (Ok(da), Ok(dm), Ok(db)) = (curve.tangent(ta), curve.tangent(tm), curve.tangent(tb))
    {
        let ang_am = unit_angle(da, dm);
        let ang_mb = unit_angle(dm, db);
        let ang_ab = unit_angle(da, db);
        if ang_am.max(ang_mb).max(ang_ab) > config.angular_tolerance {
            need_split = true;
        }
    }

    if !need_split
        && let Some(max_len) = config.max_edge_length
        && norm3(sub3(pm, pa)) + norm3(sub3(pb, pm)) > max_len
    {
        need_split = true;
    }

    if need_split {
        subdivide_curve_interval(curve, ta, tm, depth + 1, config, out)?;
        subdivide_curve_interval(curve, tm, tb, depth + 1, config, out)?;
    } else {
        out.push(tb);
    }
    Ok(())
}

#[inline]
fn unit_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    dot3(a, b).clamp(-1.0, 1.0).acos()
}

fn point_to_segment_dist3(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let len_sq = norm_sq3(ab);
    if len_sq <= 1e-24 {
        return norm3(sub3(p, a));
    }
    let t = (dot3(sub3(p, a), ab) / len_sq).clamp(0.0, 1.0);
    norm3(sub3(p, add3(a, scale3(ab, t))))
}

fn compute_edge_sharpness(
    model: &BrepModel,
    edge_id: EdgeId,
    edge: &Edge,
) -> Result<bool, BrepError> {
    let ring = model.edge_coedges(edge_id)?;
    let &[ce0_id, ce1_id] = ring.as_slice() else {
        return Ok(true);
    };

    let ce0 = model
        .coedges
        .get(ce0_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce0_id:?}")))?;
    let ce1 = model
        .coedges
        .get(ce1_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce1_id:?}")))?;
    let lp0 = model
        .loops
        .get(ce0.face_loop)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing loop {:?}", ce0.face_loop)))?;
    let lp1 = model
        .loops
        .get(ce1.face_loop)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing loop {:?}", ce1.face_loop)))?;

    if lp0.face == lp1.face {
        return Ok(false);
    }

    let f0 = model
        .faces
        .get(lp0.face)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {:?}", lp0.face)))?;
    let f1 = model
        .faces
        .get(lp1.face)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {:?}", lp1.face)))?;

    let (t0, t1) = edge.t_range;
    for frac in [0.15, 0.35, 0.5, 0.65, 0.85] {
        let t = t0 + frac * (t1 - t0);
        let p3 = edge.curve.try_eval(t)?;
        let n0 = face_normal_near_edge_sample(model, f0, ce0.pcurve.as_ref(), t, p3)?;
        let n1 = face_normal_near_edge_sample(model, f1, ce1.pcurve.as_ref(), t, p3)?;
        if unit_angle(n0, n1) > SHARP_EDGE_ANGLE_RAD {
            return Ok(true);
        }
    }
    Ok(false)
}

fn face_normal_near_edge_sample(
    model: &BrepModel,
    face: &Face,
    pcurve: Option<&Curve2d>,
    t: f64,
    p3: [f64; 3],
) -> Result<[f64; 3], BrepError> {
    if matches!(face.surface, Surface::Plane { .. }) {
        return Ok(face.face_normal_at(0.0, 0.0));
    }
    let uv = resolve_uv_at_param(&face.surface, pcurve, t, p3)?;
    if let Ok(n) = try_face_normal_clamped(face, uv) {
        return Ok(n);
    }
    let interior_uv = face_sample_interior_hint(model, face)?;
    outward_normal_with_probe(face, uv, interior_uv)
}

fn resolve_uv_at_param(
    surface: &Surface,
    pcurve: Option<&Curve2d>,
    t: f64,
    p3: [f64; 3],
) -> Result<[f64; 2], BrepError> {
    if let Some(pc) = pcurve
        && let Ok(uv) = pc.eval(t)
        && let Ok(p_surf) = surface.try_eval(uv[0], uv[1])
        && norm3(sub3(p_surf, p3)) <= 1e-5
    {
        return Ok(uv);
    }
    let (u, v) = surface.uv_project(p3)?;
    Ok([u, v])
}

fn face_sample_interior_hint(model: &BrepModel, face: &Face) -> Result<[f64; 2], BrepError> {
    if let Surface::Nurbs(ns) = &face.surface {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        return Ok([0.5 * (u0 + u1), 0.5 * (v0 + v1)]);
    }
    let ces = model.loop_coedges(face.outer_loop)?;
    let mut sum = [0.0_f64; 2];
    let mut count = 0usize;
    for ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let tm = 0.5 * (edge.t_range.0 + edge.t_range.1);
        let p3 = edge.curve.try_eval(tm)?;
        let uv = resolve_uv_at_param(&face.surface, ce.pcurve.as_ref(), tm, p3)?;
        sum[0] += uv[0];
        sum[1] += uv[1];
        count += 1;
    }
    if count > 0 {
        Ok([sum[0] / (count as f64), sum[1] / (count as f64)])
    } else {
        Ok([0.0, 0.0])
    }
}

fn tessellate_face(
    ctx: &TessContext<'_>,
    fl: &CheckedFaceLoops,
) -> Result<FaceTessellation, BrepError> {
    let face = ctx
        .model
        .faces
        .get(fl.face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {:?}", fl.face_id)))?;
    match &face.surface {
        Surface::Plane { .. } => tessellate_planar_face(ctx, fl.face_id, face, fl),
        Surface::Cylinder { .. }
        | Surface::Cone { .. }
        | Surface::Sphere { .. }
        | Surface::Torus { .. }
        | Surface::Nurbs(_) => tessellate_curved_face(ctx, face, fl),
    }
}

fn assemble_planar_loop_indices(
    ctx: &TessContext<'_>,
    ces: &[CoEdgeId],
) -> Result<Vec<usize>, BrepError> {
    let mut out = Vec::new();
    for &ce_id in ces {
        let ce = ctx
            .model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let chain = ctx
            .edge_chains
            .get(&ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        if chain.len() < 2 {
            return Err(BrepError::DegenerateTopology(format!(
                "edge {:?} discretized to fewer than 2 vertices",
                ce.edge
            )));
        }
        if ce.sense {
            for &vi in &chain[..(chain.len() - 1)] {
                if out.last().copied() != Some(vi) {
                    out.push(vi);
                }
            }
        } else {
            for &vi in chain[1..].iter().rev() {
                if out.last().copied() != Some(vi) {
                    out.push(vi);
                }
            }
        }
    }
    if out.len() >= 2 && out.first().copied() == out.last().copied() {
        out.pop();
    }
    Ok(out)
}

fn tessellate_planar_face(
    ctx: &TessContext<'_>,
    face_id: FaceId,
    face: &Face,
    fl: &CheckedFaceLoops,
) -> Result<FaceTessellation, BrepError> {
    let Surface::Plane {
        origin,
        u_axis,
        v_axis,
        ..
    } = face.surface
    else {
        return Err(BrepError::UnsupportedSurface(
            "tessellate_planar_face requires Plane".to_string(),
        ));
    };

    let face_normal = face.face_normal_at(0.0, 0.0);
    let outer_welded = assemble_planar_loop_indices(ctx, &fl.outer_ces)?;
    if outer_welded.len() < 3 {
        return Err(BrepError::DegenerateTopology(format!(
            "planar face {face_id:?} outer loop has fewer than 3 vertices"
        )));
    }

    let mut inner_welded_list = Vec::with_capacity(fl.inner_ces_list.len());
    for in_ces in &fl.inner_ces_list {
        let loop_indices = assemble_planar_loop_indices(ctx, in_ces)?;
        if loop_indices.len() >= 3 {
            inner_welded_list.push(loop_indices);
        }
    }

    let project_2d = |vi: usize| -> [f64; 2] {
        let d = sub3(ctx.welded_positions[vi], origin);
        [dot3(d, u_axis), dot3(d, v_axis)]
    };

    let mut face_out = FaceTessellation::default();

    // Fast path for 4-vertex simple planar quads (convex or single-reflex concave).
    if inner_welded_list.is_empty() && outer_welded.len() == 4 {
        let q = [
            project_2d(outer_welded[0]),
            project_2d(outer_welded[1]),
            project_2d(outer_welded[2]),
            project_2d(outer_welded[3]),
        ];
        if let Some(tris) = try_triangulate_simple_quad(&outer_welded, &q, ctx.welded_positions)? {
            for [a, b, c] in tris {
                emit_planar_tri(ctx, &mut face_out, face_normal, [a, b, c]);
            }
            return Ok(face_out);
        }
    }

    // General planar face: 2D CDT preserving all boundary vertices and inner holes.
    let mut pts_2d = Vec::new();
    let mut local_to_welded = Vec::new();
    let mut outer_local = Vec::with_capacity(outer_welded.len());
    for &wi in &outer_welded {
        outer_local.push(pts_2d.len());
        pts_2d.push(project_2d(wi));
        local_to_welded.push(wi);
    }

    let mut hole_locals = Vec::with_capacity(inner_welded_list.len());
    for hole in &inner_welded_list {
        let mut h_loc = Vec::with_capacity(hole.len());
        for &wi in hole {
            h_loc.push(pts_2d.len());
            pts_2d.push(project_2d(wi));
            local_to_welded.push(wi);
        }
        hole_locals.push(h_loc);
    }

    let cdt_tris = triangulate_2d_cdt(&pts_2d, &outer_local, &hole_locals, &[])?;
    for [a, b, c] in cdt_tris {
        let wa = local_to_welded[a];
        let wb = local_to_welded[b];
        let wc = local_to_welded[c];
        emit_planar_tri(ctx, &mut face_out, face_normal, [wa, wb, wc]);
    }
    Ok(face_out)
}

fn try_triangulate_simple_quad(
    w: &[usize],
    q: &[[f64; 2]; 4],
    positions: &[[f64; 3]],
) -> Result<Option<[[usize; 3]; 2]>, BrepError> {
    let o0 = orient2d(q[3], q[0], q[1])?;
    let o1 = orient2d(q[0], q[1], q[2])?;
    let o2 = orient2d(q[1], q[2], q[3])?;
    let o3 = orient2d(q[2], q[3], q[0])?;
    let os = [o0, o1, o2, o3];
    if os.contains(&Orientation::Zero) {
        return Ok(None);
    }

    let pos_cnt = os.iter().filter(|&&o| o == Orientation::Positive).count();
    let neg_cnt = 4 - pos_cnt;

    if pos_cnt == 4 || neg_cnt == 4 {
        let d02 = norm_sq3(sub3(positions[w[2]], positions[w[0]]));
        let d13 = norm_sq3(sub3(positions[w[3]], positions[w[1]]));
        if d02 <= d13 {
            return Ok(Some([[w[0], w[1], w[2]], [w[0], w[2], w[3]]]));
        }
        return Ok(Some([[w[1], w[2], w[3]], [w[1], w[3], w[0]]]));
    }

    // Single-reflex concave dart quad: diagonal must emanate from the reflex vertex.
    if pos_cnt == 1 || neg_cnt == 1 {
        let minority = if pos_cnt == 1 {
            Orientation::Positive
        } else {
            Orientation::Negative
        };
        if let Some(r) = os.iter().position(|&o| o == minority) {
            let r1 = (r + 1) % 4;
            let r2 = (r + 2) % 4;
            let r3 = (r + 3) % 4;
            return Ok(Some([[w[r], w[r1], w[r2]], [w[r], w[r2], w[r3]]]));
        }
    }

    Ok(None)
}

fn emit_planar_tri(
    ctx: &TessContext<'_>,
    face_out: &mut FaceTessellation,
    face_normal: [f64; 3],
    tri: [usize; 3],
) {
    let [ia, mut ib, mut ic] = tri;
    if ia == ib || ib == ic || ic == ia {
        return;
    }
    let pa = ctx.welded_positions[ia];
    let pb = ctx.welded_positions[ib];
    let pc = ctx.welded_positions[ic];
    let tri_cross = cross3(sub3(pb, pa), sub3(pc, pa));
    if dot3(tri_cross, face_normal) < 0.0 {
        std::mem::swap(&mut ib, &mut ic);
    }
    face_out.welded_triangles.push([ia, ib, ic]);
    face_out.face_normals.push([face_normal; 3]);
}

fn tessellate_curved_face(
    ctx: &TessContext<'_>,
    face: &Face,
    fl: &CheckedFaceLoops,
) -> Result<FaceTessellation, BrepError> {
    let mut boundary = extract_curved_uv_boundary(ctx, face, fl)?;
    let (u_dom, v_dom) = uv_nodes_bounds(&boundary.outer)?;

    let (u_grid, v_grid) = build_curved_interior_grids(face, &boundary, u_dom, v_dom, ctx.config)?;

    subdivide_virtual_poles(&mut boundary.outer, &u_grid, &v_grid);
    for inner in &mut boundary.inners {
        subdivide_virtual_poles(inner, &u_grid, &v_grid);
    }

    let outer_poly_ccw = orient_poly_copy(&boundary.outer, true);
    let hole_polys_cw: Vec<Vec<[f64; 2]>> = boundary
        .inners
        .iter()
        .map(|inn| orient_poly_copy(inn, false))
        .collect();

    let mut uv_pts = Vec::new();
    let mut local_is_boundary_welded: Vec<Option<usize>> = Vec::new();

    let mut outer_local = Vec::with_capacity(boundary.outer.len());
    for node in &boundary.outer {
        outer_local.push(uv_pts.len());
        uv_pts.push(node.uv);
        local_is_boundary_welded.push(Some(node.welded_idx));
    }

    let mut hole_locals = Vec::with_capacity(boundary.inners.len());
    for inner in &boundary.inners {
        let mut h_loc = Vec::with_capacity(inner.len());
        for node in inner {
            h_loc.push(uv_pts.len());
            uv_pts.push(node.uv);
            local_is_boundary_welded.push(Some(node.welded_idx));
        }
        hole_locals.push(h_loc);
    }

    let mut steiner_local = Vec::new();
    let du_cell = min_grid_gap(u_dom.0, u_dom.1, &u_grid);
    let dv_cell = min_grid_gap(v_dom.0, v_dom.1, &v_grid);
    let clearance = (0.1 * du_cell.min(dv_cell)).clamp(1e-7, 1e-2);

    for &u in &u_grid {
        for &v in &v_grid {
            let pt = [u, v];
            if classify_2d_point_in_polys(pt, &outer_poly_ccw, &hole_polys_cw, clearance)
                == PointInUv::Inside
            {
                steiner_local.push(uv_pts.len());
                uv_pts.push(pt);
                local_is_boundary_welded.push(None);
            }
        }
    }

    let cdt_tris = triangulate_2d_cdt(&uv_pts, &outer_local, &hole_locals, &steiner_local)?;

    // Lazily intern surviving interior Steiner points into local face storage.
    let base_len = ctx.welded_positions.len();
    let mut face_out = FaceTessellation::default();
    let mut steiner_welded: BTreeMap<usize, usize> = BTreeMap::new();
    let mut corner_welded = [0usize; 3];

    for [la, lb, lc] in cdt_tris {
        let locals = [la, lb, lc];
        for (slot, &loc) in corner_welded.iter_mut().zip(locals.iter()) {
            *slot = local_is_boundary_welded[loc].unwrap_or(usize::MAX);
        }
        let [w0, w1, w2] = corner_welded;
        if (w0 != usize::MAX && (w0 == w1 || w0 == w2)) || (w1 != usize::MAX && w1 == w2) {
            continue;
        }

        for (slot, &loc) in corner_welded.iter_mut().zip(locals.iter()) {
            if *slot == usize::MAX {
                if let Some(&existing) = steiner_welded.get(&loc) {
                    *slot = existing;
                } else {
                    let uv = uv_pts[loc];
                    let p3 = face.surface.try_eval(uv[0], uv[1])?;
                    let new_wi = base_len + face_out.local_positions.len();
                    face_out.local_positions.push(p3);
                    steiner_welded.insert(loc, new_wi);
                    *slot = new_wi;
                }
            }
        }

        let wa = corner_welded[0];
        let mut wb = corner_welded[1];
        let mut wc = corner_welded[2];
        if wa == wb || wb == wc || wc == wa {
            continue;
        }

        let uva = uv_pts[la];
        let mut uvb = uv_pts[lb];
        let mut uvc = uv_pts[lc];
        let uv_centroid = [
            (uva[0] + uvb[0] + uvc[0]) / 3.0,
            (uva[1] + uvb[1] + uvc[1]) / 3.0,
        ];
        let n_ref = outward_normal_with_probe(face, uv_centroid, uv_centroid)?;

        let pos_of = |idx: usize| {
            if idx < base_len {
                ctx.welded_positions[idx]
            } else {
                face_out.local_positions[idx - base_len]
            }
        };
        let pa = pos_of(wa);
        let pb = pos_of(wb);
        let pc = pos_of(wc);
        let tri_cross = cross3(sub3(pb, pa), sub3(pc, pa));
        if dot3(tri_cross, n_ref) < 0.0 {
            std::mem::swap(&mut wb, &mut wc);
            std::mem::swap(&mut uvb, &mut uvc);
        }

        let na = outward_normal_with_probe(face, uva, uv_centroid)?;
        let nb = outward_normal_with_probe(face, uvb, uv_centroid)?;
        let nc = outward_normal_with_probe(face, uvc, uv_centroid)?;

        face_out.welded_triangles.push([wa, wb, wc]);
        face_out.face_normals.push([na, nb, nc]);
    }

    Ok(face_out)
}

fn extract_curved_uv_boundary(
    ctx: &TessContext<'_>,
    face: &Face,
    fl: &CheckedFaceLoops,
) -> Result<UvFaceBoundary, BrepError> {
    let mut edge_counts: BTreeMap<EdgeId, usize> = BTreeMap::new();
    for &ce_id in fl
        .outer_ces
        .iter()
        .chain(fl.inner_ces_list.iter().flat_map(|v| v.iter()))
    {
        let ce = ctx
            .model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        *edge_counts.entry(ce.edge).or_insert(0) += 1;
    }

    let mut seam_u = Vec::new();
    let mut seam_v = Vec::new();
    let mut has_seam = false;

    let outer = extract_single_curved_uv_loop(
        ctx,
        face,
        &fl.outer_ces,
        &edge_counts,
        &mut seam_u,
        &mut seam_v,
        &mut has_seam,
    )?;
    if outer.len() < 3 {
        return Err(BrepError::DegenerateTopology(format!(
            "curved face {:?} outer UV loop has fewer than 3 vertices",
            fl.face_id
        )));
    }

    let (per_u, per_v) = surface_periodicity(&face.surface);
    let mut outer_poly: Option<Vec<[f64; 2]>> = None;
    let mut u_dom_cache: Option<UvBounds> = None;

    let mut inners = Vec::with_capacity(fl.inner_ces_list.len());
    for in_ces in &fl.inner_ces_list {
        let mut inner = extract_single_curved_uv_loop(
            ctx,
            face,
            in_ces,
            &edge_counts,
            &mut seam_u,
            &mut seam_v,
            &mut has_seam,
        )?;
        if inner.len() < 3 {
            continue;
        }
        if per_u || per_v {
            let poly = outer_poly.get_or_insert_with(|| orient_poly_copy(&outer, true));
            let (u_dom, v_dom) = match u_dom_cache {
                Some(bounds) => bounds,
                None => {
                    let bounds = uv_nodes_bounds(&outer)?;
                    u_dom_cache = Some(bounds);
                    bounds
                }
            };
            shift_inner_loop_into_outer(&mut inner, poly, u_dom, v_dom, per_u, per_v);
        }
        inners.push(inner);
    }

    Ok(UvFaceBoundary {
        outer,
        inners,
        seam_u,
        seam_v,
        has_seam,
    })
}

fn extract_single_curved_uv_loop(
    ctx: &TessContext<'_>,
    face: &Face,
    ces: &[CoEdgeId],
    edge_counts: &BTreeMap<EdgeId, usize>,
    seam_u: &mut Vec<f64>,
    seam_v: &mut Vec<f64>,
    has_seam: &mut bool,
) -> Result<Vec<UvBoundaryNode>, BrepError> {
    let (per_u, per_v) = surface_periodicity(&face.surface);
    let mut nodes: Vec<UvBoundaryNode> = Vec::new();

    for &ce_id in ces {
        let ce = ctx
            .model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = ctx
            .model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let chain = ctx
            .edge_chains
            .get(&ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing chain {:?}", ce.edge)))?;
        let params = ctx
            .edge_params
            .get(&ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing params {:?}", ce.edge)))?;

        let (pc, needs_unwrap): (Cow<'_, Curve2d>, bool) = match &ce.pcurve {
            Some(existing) if pcurve_matches_edge(&face.surface, edge, existing)? => {
                (Cow::Borrowed(existing), false)
            }
            _ => (
                Cow::Owned(build_synchronized_pcurve(
                    &face.surface,
                    &edge.curve,
                    edge.t_range,
                    None,
                )?),
                true,
            ),
        };

        let mut seg_uvs = Vec::with_capacity(params.len());
        let mut seg_welded = Vec::with_capacity(params.len());
        if ce.sense {
            for (&t, &wi) in params.iter().zip(chain.iter()) {
                seg_uvs.push(pc.eval(t)?);
                seg_welded.push(wi);
            }
        } else {
            for (&t, &wi) in params.iter().zip(chain.iter()).rev() {
                seg_uvs.push(pc.eval(t)?);
                seg_welded.push(wi);
            }
        }

        if needs_unwrap {
            unwrap_periodic_uv_sequence(&face.surface, &mut seg_uvs);
        }

        let Some(&cur_start) = seg_uvs.first() else {
            continue;
        };

        if let Some(prev) = nodes.last_mut() {
            let pe = prev.uv;
            let gap = (cur_start[0] - pe[0]).hypot(cur_start[1] - pe[1]);
            if gap > UV_MERGE_TOL {
                if is_virtual_pole_bridge(&face.surface, pe, cur_start)? {
                    prev.virtual_pole_next = true;
                } else if per_u || per_v {
                    let du = if per_u {
                        wrap_near(cur_start[0], pe[0]) - cur_start[0]
                    } else {
                        0.0
                    };
                    let dv = if per_v {
                        wrap_near(cur_start[1], pe[1]) - cur_start[1]
                    } else {
                        0.0
                    };
                    let shifted = [cur_start[0] + du, cur_start[1] + dv];
                    if (shifted[0] - pe[0]).hypot(shifted[1] - pe[1]) <= 1e-4 {
                        for uv in &mut seg_uvs {
                            uv[0] += du;
                            uv[1] += dv;
                        }
                    }
                }
            }
        }

        if edge_counts.get(&ce.edge).copied().unwrap_or(0) >= 2 && seg_uvs.len() >= 2 {
            *has_seam = true;
            let first = seg_uvs[0];
            let last = seg_uvs[seg_uvs.len() - 1];
            let du_span = (last[0] - first[0]).abs();
            let dv_span = (last[1] - first[1]).abs();
            if du_span <= 1e-6 && dv_span > 1e-6 {
                for uv in &seg_uvs[1..(seg_uvs.len() - 1)] {
                    seam_v.push(uv[1]);
                }
            } else if dv_span <= 1e-6 && du_span > 1e-6 {
                for uv in &seg_uvs[1..(seg_uvs.len() - 1)] {
                    seam_u.push(uv[0]);
                }
            }
        }

        let skip_first = if let Some(prev) = nodes.last() {
            (seg_uvs[0][0] - prev.uv[0]).hypot(seg_uvs[0][1] - prev.uv[1]) <= UV_MERGE_TOL
        } else {
            false
        };
        let start_idx = usize::from(skip_first);
        for (&uv, &wi) in seg_uvs[start_idx..]
            .iter()
            .zip(seg_welded[start_idx..].iter())
        {
            nodes.push(UvBoundaryNode {
                uv,
                welded_idx: wi,
                virtual_pole_next: false,
            });
        }
    }

    if nodes.len() >= 2 {
        let first_uv = nodes[0].uv;
        let last_uv = nodes[nodes.len() - 1].uv;
        let close_gap = (last_uv[0] - first_uv[0]).hypot(last_uv[1] - first_uv[1]);
        if close_gap <= UV_MERGE_TOL {
            nodes.pop();
        } else if is_virtual_pole_bridge(&face.surface, last_uv, first_uv)?
            && let Some(last) = nodes.last_mut()
        {
            last.virtual_pole_next = true;
        }
    }

    Ok(nodes)
}

fn pcurve_matches_edge(surface: &Surface, edge: &Edge, pc: &Curve2d) -> Result<bool, BrepError> {
    if let Curve2d::Nurbs(nc) = pc {
        let (d0, d1) = nc.domain();
        if edge.t_range.0 < d0 - 1e-9 || edge.t_range.1 > d1 + 1e-9 {
            return Ok(false);
        }
    }
    let (t0, t1) = edge.t_range;
    for frac in [0.0, 0.5, 1.0] {
        let t = t0 + frac * (t1 - t0);
        let Ok(uv) = pc.eval(t) else {
            return Ok(false);
        };
        let Ok(ps) = surface.try_eval(uv[0], uv[1]) else {
            return Ok(false);
        };
        let pe = edge.curve.try_eval(t)?;
        if norm3(sub3(ps, pe)) > 1e-5 {
            return Ok(false);
        }
    }
    Ok(true)
}

fn is_virtual_pole_bridge(
    surface: &Surface,
    uv_a: [f64; 2],
    uv_b: [f64; 2],
) -> Result<bool, BrepError> {
    let pa = surface.try_eval(uv_a[0], uv_a[1])?;
    let pb = surface.try_eval(uv_b[0], uv_b[1])?;
    if norm3(sub3(pa, pb)) > POLE_BRIDGE_3D_TOL {
        return Ok(false);
    }
    let q1 = [
        0.75 * uv_a[0] + 0.25 * uv_b[0],
        0.75 * uv_a[1] + 0.25 * uv_b[1],
    ];
    let pm = [0.5 * (uv_a[0] + uv_b[0]), 0.5 * (uv_a[1] + uv_b[1])];
    let p_q1 = surface.try_eval(q1[0], q1[1])?;
    let p_m = surface.try_eval(pm[0], pm[1])?;
    Ok(norm3(sub3(p_q1, pa)) <= POLE_BRIDGE_3D_TOL && norm3(sub3(p_m, pa)) <= POLE_BRIDGE_3D_TOL)
}

fn period_shift_range(
    periodic: bool,
    outer_dom: (f64, f64),
    inner_dom: (f64, f64),
) -> std::ops::RangeInclusive<i32> {
    if !periodic {
        return 0..=0;
    }
    let k0 = ((outer_dom.0 - inner_dom.1 - 1e-3) / TAU).floor() as i32;
    let k1 = ((outer_dom.1 - inner_dom.0 + 1e-3) / TAU).ceil() as i32;
    k0..=k1
}

fn shift_inner_loop_into_outer(
    inner: &mut [UvBoundaryNode],
    outer_poly: &[[f64; 2]],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
    per_u: bool,
    per_v: bool,
) {
    let Some(first_node) = inner.first() else {
        return;
    };
    let sample = first_node.uv;
    let Ok((iu_dom, iv_dom)) = uv_nodes_bounds(inner) else {
        return;
    };
    if classify_2d_point_in_polys(sample, outer_poly, &[], 1e-12) == PointInUv::Inside {
        return;
    }

    let ku_range = period_shift_range(per_u, u_dom, iu_dom);
    let kv_range = period_shift_range(per_v, v_dom, iv_dom);

    for ku in ku_range {
        let du = (ku as f64) * TAU;
        for kv in kv_range.clone() {
            let dv = (kv as f64) * TAU;
            let shifted = [sample[0] + du, sample[1] + dv];
            if classify_2d_point_in_polys(shifted, outer_poly, &[], 1e-12) == PointInUv::Inside {
                for node in inner.iter_mut() {
                    node.uv[0] += du;
                    node.uv[1] += dv;
                }
                return;
            }
        }
    }
}

type UvBounds = ((f64, f64), (f64, f64));

fn uv_nodes_bounds(nodes: &[UvBoundaryNode]) -> Result<UvBounds, BrepError> {
    let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
    for node in nodes {
        u0 = u0.min(node.uv[0]);
        u1 = u1.max(node.uv[0]);
        v0 = v0.min(node.uv[1]);
        v1 = v1.max(node.uv[1]);
    }
    if !u0.is_finite() || !u1.is_finite() || !v0.is_finite() || !v1.is_finite() {
        return Err(BrepError::DegenerateTopology(
            "non-finite curved UV loop bounds".to_string(),
        ));
    }
    Ok(((u0, u1), (v0, v1)))
}

fn build_curved_interior_grids(
    face: &Face,
    boundary: &UvFaceBoundary,
    u_dom: (f64, f64),
    v_dom: (f64, f64),
    config: &TessellationConfig,
) -> Result<(Vec<f64>, Vec<f64>), BrepError> {
    let (u0, u1) = u_dom;
    let (v0, v1) = v_dom;
    let u_span = (u1 - u0).abs();
    let v_span = (v1 - v0).abs();
    let has_holes = !boundary.inners.is_empty();
    let is_periodic = boundary.has_seam;

    let (raw_u, raw_v) = match &face.surface {
        Surface::Cylinder { radius, .. } => {
            let n_u = circle_arc_subdivs(*radius, u_span, config, is_periodic).max(4);
            let mut n_v = linear_subdivs(v_span, config);
            if has_holes {
                n_v = n_v.max(4);
            }
            (interior_uniform(u0, u1, n_u), interior_uniform(v0, v1, n_v))
        }
        Surface::Cone { half_angle, .. } => {
            let r_max = v0.abs().max(v1.abs()) * half_angle.sin();
            let n_u = circle_arc_subdivs(r_max.max(1e-6), u_span, config, is_periodic).max(4);
            let mut n_v = linear_subdivs(v_span, config);
            if has_holes {
                n_v = n_v.max(4);
            }
            (interior_uniform(u0, u1, n_u), interior_uniform(v0, v1, n_v))
        }
        Surface::Sphere { radius, .. } => {
            let n_u = circle_arc_subdivs(*radius, u_span, config, is_periodic).max(4);
            let n_v = circle_arc_subdivs(*radius, v_span, config, false).max(if has_holes {
                4
            } else {
                2
            });
            (interior_uniform(u0, u1, n_u), interior_uniform(v0, v1, n_v))
        }
        Surface::Torus {
            major_radius,
            minor_radius,
            ..
        } => {
            let n_u =
                circle_arc_subdivs(major_radius + minor_radius, u_span, config, is_periodic).max(4);
            let n_v = circle_arc_subdivs(*minor_radius, v_span, config, is_periodic).max(4);
            (interior_uniform(u0, u1, n_u), interior_uniform(v0, v1, n_v))
        }
        Surface::Nurbs(ns) => {
            let ug = adaptive_nurbs_grid(
                &face.surface,
                true,
                u_dom,
                v_dom,
                ns.knots_u(),
                ns.degree_u(),
                config,
                !boundary.seam_u.is_empty() || !boundary.seam_v.is_empty(),
            )?;
            let vg = adaptive_nurbs_grid(
                &face.surface,
                false,
                v_dom,
                u_dom,
                ns.knots_v(),
                ns.degree_v(),
                config,
                !boundary.seam_u.is_empty() || !boundary.seam_v.is_empty(),
            )?;
            (ug, vg)
        }
        Surface::Plane { .. } => (Vec::new(), Vec::new()),
    };

    let u_grid = merge_seam_coords(&boundary.seam_u, &raw_u, u0, u1);
    let v_grid = merge_seam_coords(&boundary.seam_v, &raw_v, v0, v1);
    Ok((u_grid, v_grid))
}

fn interior_uniform(a: f64, b: f64, n_seg: usize) -> Vec<f64> {
    if n_seg <= 1 || b <= a {
        return Vec::new();
    }
    let dt = (b - a) / (n_seg as f64);
    (1..n_seg).map(|k| a + (k as f64) * dt).collect()
}

fn merge_seam_coords(seam: &[f64], grid: &[f64], a: f64, b: f64) -> Vec<f64> {
    let span = (b - a).abs();
    if span <= 1e-14 {
        return Vec::new();
    }
    let edge_eps = 1e-9 * span;
    let mut seam_clean: Vec<f64> = seam
        .iter()
        .copied()
        .filter(|&x| x > a + edge_eps && x < b - edge_eps)
        .collect();
    seam_clean.sort_by(f64::total_cmp);
    seam_clean.dedup_by(|x, y| (*x - *y).abs() <= edge_eps);

    let grid_clean: Vec<f64> = grid
        .iter()
        .copied()
        .filter(|&x| x > a + edge_eps && x < b - edge_eps)
        .collect();

    let count_est = seam_clean.len().max(grid_clean.len()).max(1);
    let merge_tol = 0.25 * (span / ((count_est + 1) as f64));

    let mut out = seam_clean;
    for g in grid_clean {
        if out.iter().all(|&s| (s - g).abs() > merge_tol) {
            out.push(g);
        }
    }
    out.sort_by(f64::total_cmp);
    out
}

#[allow(clippy::too_many_arguments)]
fn adaptive_nurbs_grid(
    surface: &Surface,
    along_u: bool,
    primary_dom: (f64, f64),
    other_dom: (f64, f64),
    knots: &[f64],
    degree: usize,
    config: &TessellationConfig,
    has_seam: bool,
) -> Result<Vec<f64>, BrepError> {
    let (p0, p1) = primary_dom;
    let span = p1 - p0;
    if span <= 1e-14 {
        return Ok(Vec::new());
    }

    let eps = 1e-12 * span;
    let seeds = extract_interior_knots(p0, p1, knots, degree, eps);

    let probes = [
        other_dom.0 + 0.25 * (other_dom.1 - other_dom.0),
        other_dom.0 + 0.50 * (other_dom.1 - other_dom.0),
        other_dom.0 + 0.75 * (other_dom.1 - other_dom.0),
    ];

    let mut out = vec![p0];
    for pair in seeds.windows(2) {
        subdivide_nurbs_axis_interval(
            surface,
            along_u,
            &probes,
            (pair[0], pair[1]),
            0,
            config,
            &mut out,
        )?;
    }

    let is_curved_axis = out.len() > seeds.len() || has_seam;
    let min_segs = if is_curved_axis {
        config.min_edge_subdivisions.max(4)
    } else {
        config.min_edge_subdivisions.max(1)
    };
    ensure_min_subdivisions(&mut out, p0, p1, min_segs, 1e-9 * span);

    out.retain(|&x| x > p0 + 1e-9 * span && x < p1 - 1e-9 * span);
    Ok(out)
}

fn subdivide_nurbs_axis_interval(
    surface: &Surface,
    along_u: bool,
    probes: &[f64; 3],
    interval: (f64, f64),
    depth: usize,
    config: &TessellationConfig,
    out: &mut Vec<f64>,
) -> Result<(), BrepError> {
    let (ta, tb) = interval;
    if depth >= MAX_CURVE_SUBDIV_DEPTH || (tb - ta).abs() <= 1e-13 * (ta.abs() + tb.abs() + 1.0) {
        out.push(tb);
        return Ok(());
    }

    let tm = 0.5 * (ta + tb);
    let mut need_split = false;

    for &other in probes {
        let (uva, uvm, uvb) = if along_u {
            ([ta, other], [tm, other], [tb, other])
        } else {
            ([other, ta], [other, tm], [other, tb])
        };
        let pa = surface.try_eval(uva[0], uva[1])?;
        let pm = surface.try_eval(uvm[0], uvm[1])?;
        let pb = surface.try_eval(uvb[0], uvb[1])?;

        if point_to_segment_dist3(pm, pa, pb) > config.chordal_tolerance {
            need_split = true;
            break;
        }
        if let Some(max_len) = config.max_edge_length
            && norm3(sub3(pm, pa)) + norm3(sub3(pb, pm)) > max_len
        {
            need_split = true;
            break;
        }
        if let (Ok(na), Ok(nm), Ok(nb)) = (
            surface_tangent_dir(surface, uva, along_u),
            surface_tangent_dir(surface, uvm, along_u),
            surface_tangent_dir(surface, uvb, along_u),
        ) && unit_angle(na, nm)
            .max(unit_angle(nm, nb))
            .max(unit_angle(na, nb))
            > config.angular_tolerance
        {
            need_split = true;
            break;
        }
    }

    if need_split {
        subdivide_nurbs_axis_interval(surface, along_u, probes, (ta, tm), depth + 1, config, out)?;
        subdivide_nurbs_axis_interval(surface, along_u, probes, (tm, tb), depth + 1, config, out)?;
    } else {
        out.push(tb);
    }
    Ok(())
}

fn surface_tangent_dir(
    surface: &Surface,
    uv: [f64; 2],
    along_u: bool,
) -> Result<[f64; 3], BrepError> {
    let d = surface.derivatives(uv[0], uv[1])?;
    let v = if along_u { d.du } else { d.dv };
    normalize3(v, "surface axis tangent")
}

fn push_pole_axis_samples(
    out: &mut Vec<UvBoundaryNode>,
    grid: &[f64],
    start: f64,
    end: f64,
    fixed: f64,
    u_varies: bool,
    welded_idx: usize,
) {
    let lo = start.min(end) + 1e-9;
    let hi = start.max(end) - 1e-9;
    let push_coord = |out: &mut Vec<UvBoundaryNode>, x: f64| {
        out.push(UvBoundaryNode {
            uv: if u_varies { [x, fixed] } else { [fixed, x] },
            welded_idx,
            virtual_pole_next: false,
        });
    };
    if end < start {
        for &x in grid.iter().rev() {
            if x > lo && x < hi {
                push_coord(out, x);
            }
        }
    } else {
        for &x in grid {
            if x > lo && x < hi {
                push_coord(out, x);
            }
        }
    }
}

fn subdivide_virtual_poles(nodes: &mut Vec<UvBoundaryNode>, u_grid: &[f64], v_grid: &[f64]) {
    if nodes.len() < 2 {
        return;
    }
    let n = nodes.len();
    let mut out = Vec::with_capacity(n + u_grid.len() + v_grid.len());

    for (idx, &cur) in nodes.iter().enumerate() {
        out.push(UvBoundaryNode {
            uv: cur.uv,
            welded_idx: cur.welded_idx,
            virtual_pole_next: false,
        });
        if !cur.virtual_pole_next {
            continue;
        }
        let next = nodes[(idx + 1) % n];
        let du = (next.uv[0] - cur.uv[0]).abs();
        let dv = (next.uv[1] - cur.uv[1]).abs();
        if dv <= 1e-9 && du > 1e-9 {
            push_pole_axis_samples(
                &mut out,
                u_grid,
                cur.uv[0],
                next.uv[0],
                cur.uv[1],
                true,
                cur.welded_idx,
            );
        } else if du <= 1e-9 && dv > 1e-9 {
            push_pole_axis_samples(
                &mut out,
                v_grid,
                cur.uv[1],
                next.uv[1],
                cur.uv[0],
                false,
                cur.welded_idx,
            );
        }
    }

    *nodes = out;
}

fn orient_poly_copy(nodes: &[UvBoundaryNode], want_ccw: bool) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = nodes.iter().map(|n| n.uv).collect();
    if pts.len() < 3 {
        return pts;
    }
    let area2 = signed_twice_area_2d(&pts);
    if (want_ccw && area2 < 0.0) || (!want_ccw && area2 > 0.0) {
        pts.reverse();
    }
    pts
}

fn min_grid_gap(a: f64, b: f64, grid: &[f64]) -> f64 {
    let mut prev = a;
    let mut best = (b - a).abs();
    for &g in grid {
        best = best.min((g - prev).abs());
        prev = g;
    }
    best = best.min((b - prev).abs());
    best.max(1e-6)
}

fn try_face_normal_clamped(face: &Face, uv: [f64; 2]) -> Result<[f64; 3], BrepError> {
    let raw_n = match &face.surface {
        Surface::Nurbs(ns) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let uc = if uv[0] >= u_min - 1e-10 && uv[0] <= u_max + 1e-10 {
                uv[0].clamp(u_min, u_max)
            } else {
                uv[0]
            };
            let vc = if uv[1] >= v_min - 1e-10 && uv[1] <= v_max + 1e-10 {
                uv[1].clamp(v_min, v_max)
            } else {
                uv[1]
            };
            ns.normal(uc, vc)?
        }
        other => other.try_normal(uv[0], uv[1])?,
    };
    Ok(if face.sense { raw_n } else { neg3(raw_n) })
}

fn outward_normal_with_probe(
    face: &Face,
    uv: [f64; 2],
    tri_centroid: [f64; 2],
) -> Result<[f64; 3], BrepError> {
    let at_cone_apex = matches!(face.surface, Surface::Cone { .. }) && uv[1].abs() <= 1e-9;
    if !at_cone_apex && let Ok(n) = try_face_normal_clamped(face, uv) {
        return Ok(n);
    }
    for eps in [1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0] {
        let probe = [
            uv[0] + eps * (tri_centroid[0] - uv[0]),
            uv[1] + eps * (tri_centroid[1] - uv[1]),
        ];
        if let Ok(n) = try_face_normal_clamped(face, probe) {
            return Ok(n);
        }
    }
    Err(BrepError::DegenerateTopology(format!(
        "degenerate surface normal near UV ({}, {})",
        uv[0], uv[1]
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use cadr_nurbs::{NurbsCurve, NurbsSurface};

    use super::{TessellatedMesh, TessellationConfig, TessellationLod, tessellate_solid};
    use crate::arena::{EdgeId, LoopId, ShellId, SolidId};
    use crate::boolean::{BooleanOp, boolean_solids};
    use crate::error::BrepError;
    use crate::fillet::fillet_edges;
    use crate::generators::{ExtrudeConfig, Profile2d, ProfileLoop2d, extrude_profile};
    use crate::history::{EvolutionKind, OriginFeature};
    use crate::surface::{Curve, Curve2d, Surface, norm3, sub3};
    use crate::topology::{BrepModel, Face, Shell, Solid, make_cone, make_sphere, make_torus};

    fn check_watertight_manifold_and_euler(
        model: &BrepModel,
        solid_id: SolidId,
        mesh: &TessellatedMesh,
    ) -> Result<(), BrepError> {
        let topo = model.check_manifold_and_euler(solid_id)?;
        assert!(!mesh.welded_triangles.is_empty());
        assert_eq!(mesh.welded_triangles.len(), mesh.face_normals.len());
        assert_eq!(mesh.welded_triangles.len(), mesh.triangle_faces.len());
        assert_eq!(mesh.vertices.len(), topo.vertices);
        assert_eq!(mesh.edges.len(), topo.edges);

        for (&vid, &wi) in &mesh.vertices {
            let vp = model.vertex_point(vid)?;
            assert!(norm3(sub3(mesh.welded_positions[wi], vp)) < 1e-12);
        }

        for te in &mesh.edges {
            let e = model
                .edges
                .get(te.edge)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            assert!(te.vertex_indices.len() >= 2);
            assert_eq!(
                te.vertex_indices.first().copied(),
                mesh.vertices.get(&e.start).copied()
            );
            assert_eq!(
                te.vertex_indices.last().copied(),
                mesh.vertices.get(&e.end).copied()
            );
        }

        let mut directed_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut used_verts = BTreeSet::new();
        let mut undirected_edges = BTreeSet::new();

        for (tri, nrm_tri) in mesh.welded_triangles.iter().zip(mesh.face_normals.iter()) {
            let [a, b, c] = *tri;
            assert!(a != b && b != c && c != a);
            used_verts.insert(a);
            used_verts.insert(b);
            used_verts.insert(c);

            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                *directed_counts.entry((u, v)).or_insert(0) += 1;
                undirected_edges.insert(if u < v { (u, v) } else { (v, u) });
            }

            let pa = mesh.welded_positions[a];
            let pb = mesh.welded_positions[b];
            let pc = mesh.welded_positions[c];
            let area2 = norm3(crate::surface::cross3(sub3(pb, pa), sub3(pc, pa)));
            assert!(area2 > 0.0);

            for &n in nrm_tri {
                assert!((norm3(n) - 1.0).abs() < 1e-9);
            }
        }

        for (&(u, v), &cnt) in &directed_counts {
            assert_eq!(cnt, 1, "directed edge ({u}, {v}) appeared {cnt} times");
            assert_eq!(
                directed_counts.get(&(v, u)).copied().unwrap_or(0),
                1,
                "missing opposite twin edge ({v}, {u})"
            );
        }

        assert_eq!(used_verts.len(), mesh.welded_positions.len());
        let v_m = used_verts.len() as isize;
        let e_m = undirected_edges.len() as isize;
        let f_m = mesh.welded_triangles.len() as isize;
        let chi_m = v_m - e_m + f_m;
        let expected_chi = 2 * ((topo.shells as isize) - (topo.genus as isize));
        assert_eq!(
            chi_m, expected_chi,
            "mesh Euler V({v_m})-E({e_m})+F({f_m})={chi_m} != {expected_chi}"
        );
        Ok(())
    }

    #[test]
    fn tessellate_box_exact_geometry_id_maps_and_rte_buffers() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let origin = [1_000_000.0, 2_000_000.0, 3_000_000.0];
        let size = [2.0, 3.0, 4.0];
        let solid = model.make_box(origin, size)?;

        let mesh = model.tessellate_solid(solid, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&model, solid, &mesh)?;
        assert_eq!(mesh.welded_positions.len(), 8);
        assert_eq!(mesh.welded_triangles.len(), 12);
        assert!(mesh.edges.iter().all(|e| e.is_sharp));
        assert!((mesh.signed_volume() - 24.0).abs() < 1e-10);
        assert!((mesh.surface_area() - 52.0).abs() < 1e-10);

        let rte = mesh.to_render_buffers(origin);
        assert_eq!(rte.indices.len(), 36);
        assert_eq!(rte.triangle_faces.len(), 12);
        assert_eq!(rte.positions.len(), rte.normals.len());
        for &p in &rte.positions {
            assert!(p[0] >= -1e-6 && p[0] <= 2.0 + 1e-6);
            assert!(p[1] >= -1e-6 && p[1] <= 3.0 + 1e-6);
            assert!(p[2] >= -1e-6 && p[2] <= 4.0 + 1e-6);
        }
        for &n in &rte.normals {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn tessellate_quadrics_watertight_and_quadratic_volume_convergence() -> Result<(), BrepError> {
        // Cylinder: seam is smooth, cap rims are sharp.
        let mut cyl_m = BrepModel::new();
        let cyl_s = cyl_m.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, 3.5)?;
        let cyl_exact = cyl_m.mass_properties(cyl_s, 1.0)?.volume;
        let cyl_drag = cyl_m.tessellate_solid(cyl_s, TessellationLod::Drag)?;
        let cyl_fine = cyl_m.tessellate_solid(cyl_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&cyl_m, cyl_s, &cyl_drag)?;
        check_watertight_manifold_and_euler(&cyl_m, cyl_s, &cyl_fine)?;
        let cyl_err_drag = (cyl_drag.signed_volume() - cyl_exact).abs() / cyl_exact;
        let cyl_err_fine = (cyl_fine.signed_volume() - cyl_exact).abs() / cyl_exact;
        assert!(cyl_err_fine < 0.005);
        assert!(cyl_err_fine * 10.0 < cyl_err_drag);
        assert_eq!(cyl_fine.edges.iter().filter(|e| !e.is_sharp).count(), 1);
        assert_eq!(cyl_fine.edges.iter().filter(|e| e.is_sharp).count(), 2);

        // Cone: apex fan + base rim sharp + seam smooth.
        let (cone_m, cone_s) = make_cone(2.2, 5.0)?;
        let cone_exact = cone_m.mass_properties(cone_s, 1.0)?.volume;
        let cone_drag = cone_m.tessellate_solid(cone_s, TessellationLod::Drag)?;
        let cone_fine = cone_m.tessellate_solid(cone_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&cone_m, cone_s, &cone_drag)?;
        check_watertight_manifold_and_euler(&cone_m, cone_s, &cone_fine)?;
        let cone_err_drag = (cone_drag.signed_volume() - cone_exact).abs() / cone_exact;
        let cone_err_fine = (cone_fine.signed_volume() - cone_exact).abs() / cone_exact;
        assert!(cone_err_fine < 0.005);
        assert!(cone_err_fine * 10.0 < cone_err_drag);
        assert_eq!(cone_fine.edges.iter().filter(|e| !e.is_sharp).count(), 1);
        assert_eq!(cone_fine.edges.iter().filter(|e| e.is_sharp).count(), 1);

        // Sphere: both pole fans + seam smooth.
        let (sph_m, sph_s) = make_sphere(2.5)?;
        let sph_exact = sph_m.mass_properties(sph_s, 1.0)?.volume;
        let sph_drag = sph_m.tessellate_solid(sph_s, TessellationLod::Drag)?;
        let sph_fine = sph_m.tessellate_solid(sph_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&sph_m, sph_s, &sph_drag)?;
        check_watertight_manifold_and_euler(&sph_m, sph_s, &sph_fine)?;
        let sph_err_drag = (sph_drag.signed_volume() - sph_exact).abs() / sph_exact;
        let sph_err_fine = (sph_fine.signed_volume() - sph_exact).abs() / sph_exact;
        assert!(sph_err_fine < 0.005);
        assert!(sph_err_fine * 10.0 < sph_err_drag);
        assert!(sph_fine.edges.iter().all(|e| !e.is_sharp));

        // Torus: genus 1, both periodic seams smooth.
        let (tor_m, tor_s) = make_torus(4.0, 1.25)?;
        let tor_exact = tor_m.mass_properties(tor_s, 1.0)?.volume;
        let tor_drag = tor_m.tessellate_solid(tor_s, TessellationLod::Drag)?;
        let tor_fine = tor_m.tessellate_solid(tor_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&tor_m, tor_s, &tor_drag)?;
        check_watertight_manifold_and_euler(&tor_m, tor_s, &tor_fine)?;
        let tor_err_drag = (tor_drag.signed_volume() - tor_exact).abs() / tor_exact;
        let tor_err_fine = (tor_fine.signed_volume() - tor_exact).abs() / tor_exact;
        assert!(tor_err_fine < 0.005);
        assert!(tor_err_fine * 10.0 < tor_err_drag);
        assert!(tor_fine.edges.iter().all(|e| !e.is_sharp));

        Ok(())
    }

    #[test]
    fn tessellate_revolved_nurbs_sphere_handles_poles_and_volume() -> Result<(), BrepError> {
        let r = 2.0_f64;
        let meridian = NurbsCurve::circle_arc(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            r,
            -FRAC_PI_2,
            PI,
        )?;
        let nurbs_sph =
            NurbsSurface::revolve_curve(&meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;

        let mut model = BrepModel::new();
        let v_south = model.add_vertex([0.0, 0.0, -r])?;
        let v_north = model.add_vertex([0.0, 0.0, r])?;
        let e_seam = model.edges.insert(crate::topology::Edge {
            start: v_south,
            end: v_north,
            curve: Curve::nurbs(meridian),
            t_range: (0.0, 1.0),
            radial_head: None,
        });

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
        let fid = model.faces.insert(Face {
            shell: shell_id,
            surface: Surface::nurbs(nurbs_sph),
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: false,
        });
        let lid = model.add_loop_from_iter(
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
        if let Some(f) = model.faces.get_mut(fid) {
            f.outer_loop = lid;
        }
        if let Some(sh) = model.shells.get_mut(shell_id) {
            sh.faces = vec![fid];
        }

        let exact_vol = (4.0 / 3.0) * PI * r.powi(3);
        let mesh = model.tessellate_solid(solid_id, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&model, solid_id, &mesh)?;
        assert!((mesh.signed_volume() - exact_vol).abs() / exact_vol < 0.005);
        assert!(mesh.edges.iter().all(|e| !e.is_sharp));
        Ok(())
    }

    #[test]
    fn tessellate_genus_one_and_two_holes_and_booleans() -> Result<(), BrepError> {
        // 1. Extruded plate with rectangular and circular holes (genus 2).
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]])?;
        let rect_hole = ProfileLoop2d::polygon(&[[2.0, 3.0], [6.0, 3.0], [6.0, 6.0], [2.0, 6.0]])?;
        let circ_hole = ProfileLoop2d::circle([14.0, 6.0], 2.0)?;
        let profile = Profile2d::xy(outer, vec![rect_hole, circ_hole])?;

        let mut plate_m = BrepModel::new();
        let (plate_s, _) = extrude_profile(
            &mut plate_m,
            &profile,
            ExtrudeConfig::new(3.0, false, OriginFeature::new(1, 0)),
        )?;
        let plate_exact = plate_m.mass_properties(plate_s, 1.0)?.volume;
        let plate_mesh = plate_m.tessellate_solid(plate_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&plate_m, plate_s, &plate_mesh)?;
        assert!((plate_mesh.signed_volume() - plate_exact).abs() / plate_exact < 0.005);

        // 2. Box minus box (genus 1).
        let mut wall_m = BrepModel::new();
        let wall_s = wall_m.make_box([-1.0, 0.0, -1.25], [2.0, 1.0, 2.5])?;
        let mut win_m = BrepModel::new();
        let win_s = win_m.make_box([-0.5, -0.5, -0.5], [1.0, 2.0, 1.0])?;
        let (box_diff_m, _) =
            boolean_solids(&wall_m, wall_s, &win_m, win_s, BooleanOp::Difference)?;
        let (box_diff_s, _) = box_diff_m
            .solids
            .iter()
            .next()
            .ok_or_else(|| BrepError::BooleanError("missing box diff solid".to_string()))?;
        let box_diff_mesh = box_diff_m.tessellate_solid(box_diff_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&box_diff_m, box_diff_s, &box_diff_mesh)?;
        assert!((box_diff_mesh.signed_volume() - 4.0).abs() < 1e-10);

        // 3. Box minus cylinder (genus 1).
        let mut b_m = BrepModel::new();
        let b_s = b_m.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 2.0])?;
        let mut c_m = BrepModel::new();
        let c_s = c_m.make_cylinder([2.0, 2.0, -1.0], [0.0, 0.0, 1.0], 1.0, 4.0)?;
        let (bc_m, _) = boolean_solids(&b_m, b_s, &c_m, c_s, BooleanOp::Difference)?;
        let (bc_s, _) = bc_m
            .solids
            .iter()
            .next()
            .ok_or_else(|| BrepError::BooleanError("missing box-cyl solid".to_string()))?;
        let bc_exact = bc_m.mass_properties(bc_s, 1.0)?.volume;
        let bc_mesh = bc_m.tessellate_solid(bc_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&bc_m, bc_s, &bc_mesh)?;
        assert!((bc_mesh.signed_volume() - bc_exact).abs() / bc_exact < 0.005);

        Ok(())
    }

    #[test]
    fn tessellate_filleted_box_g1_rails_not_sharp_and_watertight() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [4.0, 3.0, 2.0])?;
        let mut target_edge: Option<EdgeId> = None;
        for (eid, e) in model.edges.iter() {
            let p0 = model.vertex_point(e.start)?;
            let p1 = model.vertex_point(e.end)?;
            if p0[1].abs() < 1e-12
                && p1[1].abs() < 1e-12
                && p0[2].abs() < 1e-12
                && p1[2].abs() < 1e-12
            {
                target_edge = Some(eid);
                break;
            }
        }
        let eid = target_edge
            .ok_or_else(|| BrepError::DegenerateTopology("missing target edge".to_string()))?;

        let (fillet_s, hist) = fillet_edges(&mut model, box_s, &[eid], 0.4)?;
        let exact_vol = model.mass_properties(fillet_s, 1.0)?.volume;
        let mesh = model.tessellate_solid(fillet_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&model, fillet_s, &mesh)?;
        assert!((mesh.signed_volume() - exact_vol).abs() / exact_vol < 0.005);

        // Find the generated cylindrical fillet face and check its two G1 contact rail edges.
        let gen_face = hist
            .faces
            .iter()
            .filter(|fe| fe.kind == EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .next()
            .ok_or_else(|| BrepError::BooleanError("missing fillet face".to_string()))?;

        let f = model
            .faces
            .get(gen_face)
            .ok_or_else(|| BrepError::InvalidEntityId("missing fillet face".to_string()))?;
        let mut g1_rails = 0usize;
        for ce_id in model.loop_coedges(f.outer_loop)? {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing coedge".to_string()))?;
            let e = model
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            if matches!(e.curve, Curve::Line { .. }) {
                let te = mesh
                    .edges
                    .iter()
                    .find(|te| te.edge == ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("missing tess edge".to_string()))?;
                assert!(
                    !te.is_sharp,
                    "G1 fillet rail edge must have is_sharp == false"
                );
                g1_rails += 1;
            }
        }
        assert_eq!(g1_rails, 2);

        // Also verify 3-edge corner fillet producing a spherical blend face.
        let mut corner_m = BrepModel::new();
        let cbox = corner_m.make_box([0.0, 0.0, 0.0], [4.0, 4.0, 4.0])?;
        let mut origin_edges = Vec::new();
        for (eid, e) in corner_m.edges.iter() {
            let p0 = corner_m.vertex_point(e.start)?;
            let p1 = corner_m.vertex_point(e.end)?;
            if norm3(p0) < 1e-12 || norm3(p1) < 1e-12 {
                origin_edges.push(eid);
            }
        }
        assert_eq!(origin_edges.len(), 3);
        let (cfil_s, cfil_hist) = fillet_edges(&mut corner_m, cbox, &origin_edges, 0.5)?;
        let cfil_exact = corner_m.mass_properties(cfil_s, 1.0)?.volume;
        let cfil_mesh = corner_m.tessellate_solid(cfil_s, TessellationLod::Fine)?;
        check_watertight_manifold_and_euler(&corner_m, cfil_s, &cfil_mesh)?;
        assert!((cfil_mesh.signed_volume() - cfil_exact).abs() / cfil_exact < 0.005);

        let sphere_face = cfil_hist
            .faces
            .iter()
            .filter(|fe| fe.kind == EvolutionKind::Generated)
            .flat_map(|fe| fe.results.iter().copied())
            .find(|&fid| {
                corner_m
                    .faces
                    .get(fid)
                    .is_some_and(|f| f.surface.kind() == crate::surface::SurfaceKind::Sphere)
            })
            .ok_or_else(|| {
                BrepError::BooleanError("missing corner sphere fillet face".to_string())
            })?;
        let sph_f = corner_m
            .faces
            .get(sphere_face)
            .ok_or_else(|| BrepError::InvalidEntityId("missing sphere face".to_string()))?;
        for ce_id in corner_m.loop_coedges(sph_f.outer_loop)? {
            let ce = corner_m
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId("missing sphere coedge".to_string()))?;
            let te = cfil_mesh
                .edges
                .iter()
                .find(|te| te.edge == ce.edge)
                .ok_or_else(|| {
                    BrepError::InvalidEntityId("missing sphere tess edge".to_string())
                })?;
            assert!(
                !te.is_sharp,
                "G1 corner sphere boundary edge must have is_sharp == false"
            );
        }
        Ok(())
    }

    #[test]
    fn tessellate_custom_config_and_invalid_config_rejection() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;

        let custom = TessellationConfig {
            chordal_tolerance: 1e-2,
            angular_tolerance: 0.2,
            max_edge_length: Some(0.9),
            min_edge_subdivisions: 3,
        };
        let mesh = tessellate_solid(&model, box_s, TessellationLod::Custom(custom))?;
        check_watertight_manifold_and_euler(&model, box_s, &mesh)?;
        assert!(mesh.edges.iter().all(|e| e.vertex_indices.len() >= 4));
        assert!((mesh.signed_volume() - 8.0).abs() < 1e-10);

        for bad_chord in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
            let bad = TessellationConfig {
                chordal_tolerance: bad_chord,
                ..TessellationConfig::fine()
            };
            assert!(matches!(
                tessellate_solid(&model, box_s, TessellationLod::Custom(bad)),
                Err(BrepError::DegenerateTopology(_))
            ));
        }

        for bad_ang in [0.0, -0.1, f64::NAN, f64::NEG_INFINITY] {
            let bad = TessellationConfig {
                angular_tolerance: bad_ang,
                ..TessellationConfig::fine()
            };
            assert!(matches!(
                tessellate_solid(&model, box_s, TessellationLod::Custom(bad)),
                Err(BrepError::DegenerateTopology(_))
            ));
        }

        for bad_len in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            let bad = TessellationConfig {
                max_edge_length: Some(bad_len),
                ..TessellationConfig::fine()
            };
            assert!(matches!(
                tessellate_solid(&model, box_s, TessellationLod::Custom(bad)),
                Err(BrepError::DegenerateTopology(_))
            ));
        }

        let stale = SolidId::new(999, 1);
        assert!(matches!(
            tessellate_solid(&model, stale, TessellationLod::Drag),
            Err(BrepError::InvalidEntityId(_))
        ));
        Ok(())
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_tessellation_bit_identical_single_vs_multi_thread() -> Result<(), BrepError> {
        use crate::fillet::fillet_edges;

        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [4.0, 3.0, 2.5])?;

        // Collect 3 orthogonal edges meeting at the origin corner to create cylindrical fillets
        // plus a spherical corner blend and trimmed planar faces.
        let origin_v = model
            .vertices
            .iter()
            .find(|(_, v)| {
                v.point[0].abs() < 1e-9 && v.point[1].abs() < 1e-9 && v.point[2].abs() < 1e-9
            })
            .map(|(vid, _)| vid)
            .ok_or_else(|| BrepError::DegenerateTopology("missing origin vertex".to_string()))?;
        let target_edges: Vec<EdgeId> = model
            .edges
            .iter()
            .filter(|(_, e)| e.start == origin_v || e.end == origin_v)
            .map(|(eid, _)| eid)
            .collect();
        assert_eq!(target_edges.len(), 3);

        let (filleted_solid, _) = fillet_edges(&mut model, box_s, &target_edges, 0.4)?;

        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|e| BrepError::DegenerateTopology(format!("thread pool error: {e}")))?;
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .map_err(|e| BrepError::DegenerateTopology(format!("thread pool error: {e}")))?;

        let mesh_1 =
            pool_1.install(|| tessellate_solid(&model, filleted_solid, TessellationLod::Fine))?;
        let mesh_4 =
            pool_4.install(|| tessellate_solid(&model, filleted_solid, TessellationLod::Fine))?;

        assert_eq!(mesh_1.welded_positions.len(), mesh_4.welded_positions.len());
        for (a, b) in mesh_1
            .welded_positions
            .iter()
            .zip(mesh_4.welded_positions.iter())
        {
            assert_eq!(
                [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()]
            );
        }
        assert_eq!(mesh_1.face_normals.len(), mesh_4.face_normals.len());
        for (na, nb) in mesh_1.face_normals.iter().zip(mesh_4.face_normals.iter()) {
            for (va, vb) in na.iter().zip(nb.iter()) {
                assert_eq!(
                    [va[0].to_bits(), va[1].to_bits(), va[2].to_bits()],
                    [vb[0].to_bits(), vb[1].to_bits(), vb[2].to_bits()]
                );
            }
        }
        assert_eq!(mesh_1.welded_triangles, mesh_4.welded_triangles);
        assert_eq!(mesh_1.triangle_faces, mesh_4.triangle_faces);
        assert_eq!(mesh_1.edges, mesh_4.edges);
        assert_eq!(mesh_1.vertices, mesh_4.vertices);
        Ok(())
    }

    #[test]
    fn smooth_129_knot_nurbs_avoids_overseeding_and_preserves_c0_corners() -> Result<(), BrepError>
    {
        use super::{adaptive_nurbs_grid, discretize_edge_params};
        use crate::arena::VertexId;
        use crate::topology::Edge;

        let coarse_cfg = TessellationConfig {
            chordal_tolerance: 0.5,
            angular_tolerance: PI / 4.0,
            max_edge_length: None,
            min_edge_subdivisions: 1,
        };

        // Smooth C^2 cubic B-spline with 129 knots (4 clamped + 121 interior + 4 clamped).
        let mut knots = Vec::with_capacity(129);
        knots.extend([0.0; 4]);
        for i in 0..121 {
            knots.push(((i + 1) as f64) / 122.0);
        }
        knots.extend([1.0; 4]);
        assert_eq!(knots.len(), 129);

        let n_ctrl = 125;
        let curve_pts: Vec<[f64; 3]> = (0..n_ctrl)
            .map(|i| {
                let t = (i as f64) / ((n_ctrl - 1) as f64);
                [10.0 * t, 0.1 * (PI * t).sin(), 0.0]
            })
            .collect();
        let curve_weights = vec![1.0; n_ctrl];
        let smooth_curve =
            NurbsCurve::from_cartesian_weights(3, knots.clone(), &curve_pts, &curve_weights)?;
        let edge = Edge {
            start: VertexId::new(0, 0),
            end: VertexId::new(1, 0),
            curve: Curve::nurbs(smooth_curve),
            t_range: (0.0, 1.0),
            radial_head: None,
        };
        let curve_params = discretize_edge_params(&edge, &coarse_cfg)?;
        assert!(
            curve_params.len() <= 18,
            "expected <= 18 coarse curve vertices on 129-knot C^2 spline, got {}",
            curve_params.len()
        );

        let mut surf_pts = Vec::with_capacity(n_ctrl * n_ctrl);
        for i in 0..n_ctrl {
            let u = (i as f64) / ((n_ctrl - 1) as f64);
            for j in 0..n_ctrl {
                let v = (j as f64) / ((n_ctrl - 1) as f64);
                let z = 0.05 * ((PI * u).sin() + (PI * v).sin());
                surf_pts.push([10.0 * u, 10.0 * v, z]);
            }
        }
        let surf_weights = vec![1.0; n_ctrl * n_ctrl];
        let smooth_surf = NurbsSurface::from_cartesian_weights(
            3,
            3,
            knots.clone(),
            knots.clone(),
            n_ctrl,
            n_ctrl,
            &surf_pts,
            &surf_weights,
        )?;
        let surf = Surface::nurbs(smooth_surf);
        let ug = adaptive_nurbs_grid(
            &surf,
            true,
            (0.0, 1.0),
            (0.0, 1.0),
            &knots,
            3,
            &coarse_cfg,
            false,
        )?;
        let vg = adaptive_nurbs_grid(
            &surf,
            false,
            (0.0, 1.0),
            (0.0, 1.0),
            &knots,
            3,
            &coarse_cfg,
            false,
        )?;
        assert!(
            ug.len() <= 16 && vg.len() <= 16,
            "expected <= 16 interior grid seeds per axis on 129-knot surface, got ({}, {})",
            ug.len(),
            vg.len()
        );

        // Multi-knot cubic curve with 36 smooth interior knots and a C^0 corner (mult == 3) at 0.37.
        let mut corner_knots = Vec::with_capacity(47);
        corner_knots.extend([0.0; 4]);
        for i in 0..17 {
            corner_knots.push(0.37 * ((i + 1) as f64) / 18.0);
        }
        corner_knots.extend([0.37; 3]);
        for i in 0..19 {
            corner_knots.push(0.37 + 0.63 * ((i + 1) as f64) / 20.0);
        }
        corner_knots.extend([1.0; 4]);
        assert_eq!(corner_knots.len(), 47);

        let corner_ctrl = 43;
        let mut corner_pts = Vec::with_capacity(corner_ctrl);
        for j in 0..=20 {
            corner_pts.push([5.0 * (j as f64) / 20.0, 0.0, 0.0]);
        }
        for j in 21..corner_ctrl {
            corner_pts.push([5.0, 5.0 * ((j - 20) as f64) / 22.0, 0.0]);
        }
        let corner_weights = vec![1.0; corner_ctrl];
        let corner_curve =
            NurbsCurve::from_cartesian_weights(3, corner_knots, &corner_pts, &corner_weights)?;
        assert!(norm3(sub3(corner_curve.eval(0.37)?, [5.0, 0.0, 0.0])) < 1e-12);

        let corner_edge = Edge {
            start: VertexId::new(2, 0),
            end: VertexId::new(3, 0),
            curve: Curve::nurbs(corner_curve),
            t_range: (0.0, 1.0),
            radial_head: None,
        };
        let corner_params = discretize_edge_params(&corner_edge, &coarse_cfg)?;
        assert!(
            corner_params.iter().any(|&t| (t - 0.37).abs() < 1e-12),
            "expected C^0 corner knot 0.37 to be preserved in {corner_params:?}"
        );
        assert!(
            corner_params.len() <= 36,
            "expected <= 36 vertices on 47-knot corner curve, got {}",
            corner_params.len()
        );
        Ok(())
    }
}
