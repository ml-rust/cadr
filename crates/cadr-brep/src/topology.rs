//! Non-manifold Radial-Edge B-Rep topology, primitive builders, and manifold/Euler checks.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_predicates::{ExactPlane, ExactRational};

use crate::arena::{CoEdgeId, EdgeId, FaceId, GenArena, LoopId, ShellId, SolidId, VertexId};
use crate::error::BrepError;
use crate::surface::{
    Curve, Curve2d, Surface, SurfaceKind, add3, check_finite3, cross3, dot3, neg3, norm3, scale3,
    sub3,
};

pub(crate) type UvRect = ((f64, f64), (f64, f64));

/// Topological vertex holding a 3D position and optional exact rational coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Vertex {
    /// Floating-point 3D position.
    pub point: [f64; 3],
    /// Exact rational 3D coordinates when constructed from exact geometry or Booleans.
    pub exact: Option<[ExactRational; 3]>,
}

/// Topological edge bounded by `start` and `end` vertices along `curve`.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    /// Start vertex handle.
    pub start: VertexId,
    /// End vertex handle (`== start` for closed loop curves such as full circles).
    pub end: VertexId,
    /// Underlying 3D curve geometry.
    pub curve: Curve,
    /// Valid curve parameter bounds `(t0, t1)` with `t0 < t1`.
    pub t_range: (f64, f64),
    /// Entry handle into the circular doubly-linked radial ring of coedges sharing this edge.
    pub radial_head: Option<CoEdgeId>,
}

/// Directed edge-use (`CoEdge`) inside a face loop and linked into its edge's radial ring.
#[derive(Debug, Clone, PartialEq)]
pub struct CoEdge {
    /// Underlying undirected topological edge.
    pub edge: EdgeId,
    /// Owning loop handle.
    pub face_loop: LoopId,
    /// Traversal orientation (`true`: `edge.start -> edge.end`; `false`: `edge.end -> edge.start`).
    pub sense: bool,
    /// Optional 2D `(u, v)` parameter-space curve on the owning face's surface.
    pub pcurve: Option<Curve2d>,
    /// Next coedge in the owning face loop.
    pub next: CoEdgeId,
    /// Previous coedge in the owning face loop.
    pub prev: CoEdgeId,
    /// Next coedge in the circular radial ring around `edge`.
    pub radial_next: CoEdgeId,
    /// Previous coedge in the circular radial ring around `edge`.
    pub radial_prev: CoEdgeId,
}

/// Closed boundary loop on a face (`outer_loop` or an `inner_loops` hole).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop {
    /// Owning face handle.
    pub face: FaceId,
    /// Entry coedge handle into the circular doubly-linked loop ring.
    pub coedge: CoEdgeId,
    /// `true` for the outer face boundary; `false` for an interior hole boundary.
    pub is_outer: bool,
}

/// Bounded topological face lying on an analytic `surface`.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// Owning shell handle.
    pub shell: ShellId,
    /// Underlying analytic surface geometry.
    pub surface: Surface,
    /// Optional exact rational plane for exact planar Boolean operations.
    pub exact_plane: Option<ExactPlane>,
    /// Outer boundary loop handle.
    pub outer_loop: LoopId,
    /// Zero or more interior hole boundary loops (`genus` holes or cavities).
    pub inner_loops: Vec<LoopId>,
    /// Orientation relative to `surface` normal (`true` agrees, `false` reversed).
    pub sense: bool,
}

impl Face {
    /// Returns the outward unit normal of the face at surface parameters `(u, v)`.
    pub fn face_normal_at(&self, u: f64, v: f64) -> [f64; 3] {
        let n = self.surface.normal(u, v);
        if self.sense { n } else { neg3(n) }
    }

    /// Returns the exact rational plane of this face (respecting `self.sense` orientation).
    pub fn exact_plane_oriented(&self) -> Result<ExactPlane, BrepError> {
        let plane = match &self.exact_plane {
            Some(ep) => ep.clone(),
            None => self.surface.to_exact_plane()?,
        };
        if self.sense {
            Ok(plane)
        } else {
            Ok(ExactPlane {
                normal: [-&plane.normal[0], -&plane.normal[1], -&plane.normal[2]],
                d: -&plane.d,
            })
        }
    }
}

/// Connected shell of faces forming an outer boundary or inner void cavity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shell {
    /// Owning solid handle.
    pub solid: SolidId,
    /// Faces belonging to this shell.
    pub faces: Vec<FaceId>,
}

/// Closed 3D B-Rep solid bounded by one outer shell and optional interior void shells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Solid {
    /// Exterior boundary shell.
    pub outer_shell: ShellId,
    /// Interior cavity shells (voids inside the solid).
    pub inner_shells: Vec<ShellId>,
}

/// Manifold, Euler-Poincare, and integral property report for a [`Solid`].
#[derive(Debug, Clone, PartialEq)]
pub struct TopologyReport {
    /// Count of distinct vertices `V` in the solid.
    pub vertices: usize,
    /// Count of distinct edges `E` in the solid.
    pub edges: usize,
    /// Count of distinct faces `F` across all shells of the solid.
    pub faces: usize,
    /// Count of inner hole loops `R` across all faces of the solid.
    pub inner_loops: usize,
    /// Count of shells `S` (`1 + inner_shells.len()`).
    pub shells: usize,
    /// Euler-Poincare characteristic `V - E + F - R`.
    pub euler_characteristic: isize,
    /// Topological genus `G` satisfying `V - E + F - R = 2(S - G)`.
    pub genus: usize,
    /// Signed analytic volume of the solid.
    pub volume: f64,
    /// Total surface area across all faces of the solid.
    pub surface_area: f64,
}

/// Checked loop coedge lists for one face of a solid.
#[derive(Debug, Clone)]
pub(crate) struct CheckedFaceLoops {
    /// Face handle.
    pub(crate) face_id: FaceId,
    /// Ordered coedges of `outer_loop`.
    pub(crate) outer_ces: Vec<CoEdgeId>,
    /// Ordered coedges for each loop in `inner_loops`.
    pub(crate) inner_ces_list: Vec<Vec<CoEdgeId>>,
}

/// Manifoldness and connectivity summary returned by [`BrepModel::check_solid_topology`].
#[derive(Debug, Clone)]
pub(crate) struct CheckedSolidTopology {
    /// Distinct vertex handles across all shells of the solid.
    pub(crate) vertices: BTreeSet<VertexId>,
    /// Distinct edge handles across all shells of the solid.
    pub(crate) edges: BTreeSet<EdgeId>,
    /// Distinct face handles across all shells of the solid.
    pub(crate) faces: BTreeSet<FaceId>,
    /// Count of interior hole loops across all faces.
    pub(crate) inner_loop_count: usize,
    /// Count of shells (`1 + inner_shells.len()`).
    pub(crate) shell_count: usize,
    /// Checked faces grouped by shell.
    pub(crate) shell_faces: Vec<Vec<CheckedFaceLoops>>,
}

/// Non-manifold Radial-Edge B-Rep model owning entity arenas.
#[derive(Debug, Clone, Default)]
pub struct BrepModel {
    /// Vertex storage.
    pub vertices: GenArena<Vertex>,
    /// Edge storage.
    pub edges: GenArena<Edge>,
    /// CoEdge storage.
    pub coedges: GenArena<CoEdge>,
    /// Loop storage.
    pub loops: GenArena<Loop>,
    /// Face storage.
    pub faces: GenArena<Face>,
    /// Shell storage.
    pub shells: GenArena<Shell>,
    /// Solid storage.
    pub solids: GenArena<Solid>,
    /// Sparse per-vertex tolerance envelopes (`> DEFAULT_EXACT_TOL`).
    pub(crate) vertex_tolerances: BTreeMap<VertexId, f64>,
    /// Sparse per-edge tolerance envelopes (`> DEFAULT_EXACT_TOL`).
    pub(crate) edge_tolerances: BTreeMap<EdgeId, f64>,
    /// Sparse per-face tolerance envelopes (`> DEFAULT_EXACT_TOL`).
    pub(crate) face_tolerances: BTreeMap<FaceId, f64>,
}

impl BrepModel {
    /// Creates an empty [`BrepModel`].
    #[inline]
    pub fn new() -> Self {
        Self {
            vertices: GenArena::new(),
            edges: GenArena::new(),
            coedges: GenArena::new(),
            loops: GenArena::new(),
            faces: GenArena::new(),
            shells: GenArena::new(),
            solids: GenArena::new(),
            vertex_tolerances: BTreeMap::new(),
            edge_tolerances: BTreeMap::new(),
            face_tolerances: BTreeMap::new(),
        }
    }

    /// Inserts a vertex at `point` with exact rational coordinates converted via [`ExactRational::from_f64`].
    pub fn add_vertex(&mut self, point: [f64; 3]) -> Result<VertexId, BrepError> {
        check_finite3(point, "vertex position")?;
        let exact = [
            ExactRational::from_f64(point[0])?,
            ExactRational::from_f64(point[1])?,
            ExactRational::from_f64(point[2])?,
        ];
        Ok(self.vertices.insert(Vertex {
            point,
            exact: Some(exact),
        }))
    }

    /// Inserts a vertex from exact rational coordinates, caching nearest `f64` position.
    pub fn add_vertex_exact(&mut self, exact: [ExactRational; 3]) -> VertexId {
        let point = [
            exact[0].to_f64_nearest(),
            exact[1].to_f64_nearest(),
            exact[2].to_f64_nearest(),
        ];
        self.vertices.insert(Vertex {
            point,
            exact: Some(exact),
        })
    }

    /// Inserts an undirected edge bounded by `start` and `end` along `curve` over `t_range`.
    pub fn add_edge(
        &mut self,
        start: VertexId,
        end: VertexId,
        curve: Curve,
        t_range: (f64, f64),
    ) -> EdgeId {
        self.edges.insert(Edge {
            start,
            end,
            curve,
            t_range,
            radial_head: None,
        })
    }

    /// Inserts a linked `(Solid, Shell)` pair with empty `faces` and `inner_shells`.
    pub fn create_solid_shell(&mut self) -> (SolidId, ShellId) {
        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }
        (solid_id, shell_id)
    }

    /// Creates a new inner void shell attached to `solid`'s `inner_shells`.
    pub fn add_void_shell(&mut self, solid: SolidId) -> Result<ShellId, BrepError> {
        if !self.solids.contains(solid) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing solid {solid:?} in add_void_shell"
            )));
        }
        let shell_id = self.shells.insert(Shell {
            solid,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid) {
            s.inner_shells.push(shell_id);
        }
        Ok(shell_id)
    }

    /// Inserts a face with an outer loop and zero or more inner loops into `shell`.
    ///
    /// Each loop entry `(edge, sense, pcurve)` creates a [`CoEdge`] linked into `edge`'s radial
    /// ring and appends the resulting [`FaceId`] to `shell.faces`.
    pub fn add_face_with_loops(
        &mut self,
        shell: ShellId,
        surface: Surface,
        sense: bool,
        outer_edges: &[(EdgeId, bool, Option<Curve2d>)],
        inner_loops: &[Vec<(EdgeId, bool, Option<Curve2d>)>],
    ) -> Result<FaceId, BrepError> {
        if !self.shells.contains(shell) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing shell {shell:?} in add_face_with_loops"
            )));
        }
        if outer_edges.is_empty() {
            return Err(BrepError::DegenerateTopology(
                "face outer loop must have at least one edge".to_string(),
            ));
        }
        for &(edge, _, _) in outer_edges {
            if !self.edges.contains(edge) {
                return Err(BrepError::InvalidEntityId(format!(
                    "missing edge {edge:?} in outer loop"
                )));
            }
        }
        for (idx, inner) in inner_loops.iter().enumerate() {
            if inner.is_empty() {
                return Err(BrepError::DegenerateTopology(format!(
                    "face inner loop {idx} must have at least one edge"
                )));
            }
            for &(edge, _, _) in inner {
                if !self.edges.contains(edge) {
                    return Err(BrepError::InvalidEntityId(format!(
                        "missing edge {edge:?} in inner loop {idx}"
                    )));
                }
            }
        }

        let face_id = self.faces.insert(Face {
            shell,
            surface,
            exact_plane: None,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::with_capacity(inner_loops.len()),
            sense,
        });

        let outer_loop_id = self.add_loop_from_iter(face_id, true, outer_edges.iter().cloned())?;
        let mut inner_loop_ids = Vec::with_capacity(inner_loops.len());
        for inner in inner_loops {
            let inner_id = self.add_loop_from_iter(face_id, false, inner.iter().cloned())?;
            inner_loop_ids.push(inner_id);
        }

        if let Some(f) = self.faces.get_mut(face_id) {
            f.outer_loop = outer_loop_id;
            f.inner_loops = inner_loop_ids;
        }
        if let Some(sh) = self.shells.get_mut(shell) {
            sh.faces.push(face_id);
        }

        Ok(face_id)
    }

    /// Links `coedge` into the circular radial ring of `edge`.
    ///
    /// If `coedge` is already linked into `edge`'s radial ring, this is a no-op.
    /// If `coedge` was linked into another edge's radial ring, it is unlinked first.
    pub fn link_radial(&mut self, edge: EdgeId, coedge: CoEdgeId) -> Result<(), BrepError> {
        if !self.edges.contains(edge) {
            return Err(BrepError::InvalidEntityId(format!(
                "missing edge {edge:?} in link_radial"
            )));
        }
        let prev_edge = self
            .coedges
            .get(coedge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {coedge:?}")))?
            .edge;

        if self.radial_ring_contains(edge, coedge)? {
            return Ok(());
        }

        if prev_edge != edge
            && self.edges.contains(prev_edge)
            && self.radial_ring_contains(prev_edge, coedge)?
        {
            self.unlink_radial(coedge)?;
        }

        if let Some(ce) = self.coedges.get_mut(coedge) {
            ce.edge = edge;
            ce.radial_next = coedge;
            ce.radial_prev = coedge;
        }

        let head_opt = self
            .edges
            .get(edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?
            .radial_head;

        match head_opt {
            None => {
                if let Some(e) = self.edges.get_mut(edge) {
                    e.radial_head = Some(coedge);
                }
            }
            Some(head) => {
                let tail = self
                    .coedges
                    .get(head)
                    .ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing radial head coedge {head:?}"))
                    })?
                    .radial_prev;

                if let Some(ce) = self.coedges.get_mut(coedge) {
                    ce.radial_prev = tail;
                    ce.radial_next = head;
                }
                if let Some(t) = self.coedges.get_mut(tail) {
                    t.radial_next = coedge;
                }
                if let Some(h) = self.coedges.get_mut(head) {
                    h.radial_prev = coedge;
                }
            }
        }
        Ok(())
    }

    /// Unlinks `coedge` from its edge's circular radial ring.
    pub fn unlink_radial(&mut self, coedge: CoEdgeId) -> Result<(), BrepError> {
        let (edge, rn, rp) = {
            let ce = self.coedges.get(coedge).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing coedge {coedge:?} in unlink_radial"))
            })?;
            (ce.edge, ce.radial_next, ce.radial_prev)
        };

        let head_opt = self
            .edges
            .get(edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?
            .radial_head;

        if head_opt.is_none() {
            return Ok(());
        }

        if rn == coedge && rp == coedge {
            if head_opt == Some(coedge)
                && let Some(e) = self.edges.get_mut(edge)
            {
                e.radial_head = None;
            }
        } else {
            if let Some(prev_ce) = self.coedges.get_mut(rp) {
                prev_ce.radial_next = rn;
            }
            if let Some(next_ce) = self.coedges.get_mut(rn) {
                next_ce.radial_prev = rp;
            }
            if head_opt == Some(coedge)
                && let Some(e) = self.edges.get_mut(edge)
            {
                e.radial_head = Some(rn);
            }
        }

        if let Some(ce) = self.coedges.get_mut(coedge) {
            ce.radial_next = coedge;
            ce.radial_prev = coedge;
        }
        Ok(())
    }

    fn radial_ring_contains(&self, edge: EdgeId, target: CoEdgeId) -> Result<bool, BrepError> {
        let e = self
            .edges
            .get(edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?;
        let Some(head) = e.radial_head else {
            return Ok(false);
        };
        let mut found = false;
        let mut cur = head;
        let max_steps = self.coedges.len().max(1);
        for _ in 0..max_steps {
            if cur == target {
                found = true;
            }
            let next = self
                .coedges
                .get(cur)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {cur:?}")))?
                .radial_next;
            if next == head {
                return Ok(found);
            }
            cur = next;
        }
        Err(BrepError::DegenerateTopology(format!(
            "corrupted non-terminating radial ring on edge {edge:?}"
        )))
    }

    /// Returns all [`CoEdgeId`] handles in the radial ring around `edge`.
    pub fn edge_coedges(&self, edge: EdgeId) -> Result<Vec<CoEdgeId>, BrepError> {
        let e = self
            .edges
            .get(edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?;
        let Some(head) = e.radial_head else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        let mut cur = head;
        let max_steps = self.coedges.len().max(1);
        for _ in 0..max_steps {
            out.push(cur);
            let next = self
                .coedges
                .get(cur)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {cur:?}")))?
                .radial_next;
            if next == head {
                return Ok(out);
            }
            cur = next;
        }
        Err(BrepError::DegenerateTopology(format!(
            "corrupted non-terminating radial ring on edge {edge:?}"
        )))
    }

    /// Returns all [`CoEdgeId`] handles around `loop_id` in traversal order.
    pub fn loop_coedges(&self, loop_id: LoopId) -> Result<Vec<CoEdgeId>, BrepError> {
        let lp = self
            .loops
            .get(loop_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing loop {loop_id:?}")))?;
        let head = lp.coedge;
        let mut out = Vec::new();
        let mut cur = head;
        let max_steps = self.coedges.len().max(1);
        for _ in 0..max_steps {
            out.push(cur);
            let next = self
                .coedges
                .get(cur)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {cur:?}")))?
                .next;
            if next == head {
                return Ok(out);
            }
            cur = next;
        }
        Err(BrepError::DegenerateTopology(format!(
            "corrupted non-terminating loop ring on loop {loop_id:?}"
        )))
    }

    /// Splits `edge` (`start -> end`) at `split_point` into `(mid_vertex, first_edge, second_edge)`,
    /// updating every coedge across the edge's radial ring.
    pub fn split_edge(
        &mut self,
        edge: EdgeId,
        split_point: [f64; 3],
    ) -> Result<(VertexId, EdgeId, EdgeId), BrepError> {
        check_finite3(split_point, "split_point")?;
        let exact = [
            ExactRational::from_f64(split_point[0])?,
            ExactRational::from_f64(split_point[1])?,
            ExactRational::from_f64(split_point[2])?,
        ];
        self.split_edge_exact(edge, split_point, Some(exact))
    }

    /// Splits `edge` at exact coordinates `exact` (or `split_point`), updating all radial coedges.
    pub fn split_edge_exact(
        &mut self,
        edge: EdgeId,
        split_point: [f64; 3],
        exact: Option<[ExactRational; 3]>,
    ) -> Result<(VertexId, EdgeId, EdgeId), BrepError> {
        check_finite3(split_point, "split_point")?;
        let (v_start, v_end, orig_curve, orig_range) = {
            let e = self
                .edges
                .get(edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge:?}")))?;
            (e.start, e.end, e.curve.clone(), e.t_range)
        };

        let p_start = self
            .vertices
            .get(v_start)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {v_start:?}")))?
            .point;
        let p_end = self
            .vertices
            .get(v_end)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {v_end:?}")))?
            .point;

        let (curve1, range1, curve2, range2, split_offset) = match &orig_curve {
            Curve::Line { .. } => {
                let d1 = sub3(split_point, p_start);
                let d2 = sub3(p_end, split_point);
                let len1 = norm3(d1);
                let len2 = norm3(d2);
                if len1 == 0.0 || len2 == 0.0 {
                    return Err(BrepError::DegenerateTopology(
                        "split_point coincides with edge endpoint".to_string(),
                    ));
                }
                (
                    Curve::line(p_start, d1)?,
                    (0.0, len1),
                    Curve::line(split_point, d2)?,
                    (0.0, len2),
                    Some(len1),
                )
            }
            Curve::Circle { .. } | Curve::Ellipse { .. } => {
                let (mut tm, _) = orig_curve.project(split_point)?;
                while tm <= orig_range.0 + 1e-12 {
                    tm += TAU;
                }
                while tm >= orig_range.1 - 1e-12 {
                    tm -= TAU;
                }
                if tm <= orig_range.0 || tm >= orig_range.1 {
                    return Err(BrepError::DegenerateTopology(
                        "split_point lies outside periodic edge parameter range".to_string(),
                    ));
                }
                (
                    orig_curve.clone(),
                    (orig_range.0, tm),
                    orig_curve,
                    (tm, orig_range.1),
                    None,
                )
            }
            Curve::Nurbs(nc) => {
                let (tm, _, _) = nc.project_point(split_point, 1e-12)?;
                if tm <= orig_range.0 || tm >= orig_range.1 {
                    return Err(BrepError::DegenerateTopology(
                        "split_point lies outside NURBS edge parameter range".to_string(),
                    ));
                }
                (
                    orig_curve.clone(),
                    (orig_range.0, tm),
                    orig_curve,
                    (tm, orig_range.1),
                    None,
                )
            }
        };

        let edge_tol = self.edge_tolerance(edge);
        let mid_tol = crate::tolerant::DEFAULT_EXACT_TOL.max(edge_tol);
        let mid_v = self.vertices.insert(Vertex {
            point: split_point,
            exact,
        });
        let ring = self.edge_coedges(edge)?;

        if let Some(e) = self.edges.get_mut(edge) {
            e.start = v_start;
            e.end = mid_v;
            e.curve = curve1;
            e.t_range = range1;
        }
        let edge2 = self.edges.insert(Edge {
            start: mid_v,
            end: v_end,
            curve: curve2,
            t_range: range2,
            radial_head: None,
        });
        self.set_edge_tolerance(edge2, edge_tol)?;
        self.set_vertex_tolerance(mid_v, mid_tol)?;

        for ce_id in ring {
            let (face_loop, sense, prev_id, next_id, orig_pcurve) = {
                let ce = self.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                (ce.face_loop, ce.sense, ce.prev, ce.next, ce.pcurve.clone())
            };

            let pcurve2 = match (orig_pcurve, split_offset) {
                (Some(Curve2d::Line { origin, dir }), Some(offset)) => {
                    let mid_uv = Curve2d::Line { origin, dir }.eval(orig_range.0 + offset)?;
                    Some(Curve2d::Line {
                        origin: mid_uv,
                        dir,
                    })
                }
                (_, Some(_)) => None,
                (other, None) => other,
            };

            let ce2_id = self.coedges.insert(CoEdge {
                edge: edge2,
                face_loop,
                sense,
                pcurve: pcurve2,
                next: ce_id,
                prev: ce_id,
                radial_next: ce_id,
                radial_prev: ce_id,
            });
            if let Some(ce2) = self.coedges.get_mut(ce2_id) {
                ce2.radial_next = ce2_id;
                ce2.radial_prev = ce2_id;
            }

            if sense {
                if let Some(ce2) = self.coedges.get_mut(ce2_id) {
                    ce2.prev = ce_id;
                    ce2.next = next_id;
                }
                if let Some(ce) = self.coedges.get_mut(ce_id) {
                    ce.next = ce2_id;
                }
                if let Some(next_ce) = self.coedges.get_mut(next_id) {
                    next_ce.prev = ce2_id;
                }
            } else {
                if let Some(ce2) = self.coedges.get_mut(ce2_id) {
                    ce2.prev = prev_id;
                    ce2.next = ce_id;
                }
                if let Some(ce) = self.coedges.get_mut(ce_id) {
                    ce.prev = ce2_id;
                }
                if let Some(prev_ce) = self.coedges.get_mut(prev_id) {
                    prev_ce.next = ce2_id;
                }
            }

            self.link_radial(edge2, ce2_id)?;
        }

        Ok((mid_v, edge, edge2))
    }

    /// Creates a closed loop from an ordered sequence of `(EdgeId, sense)` pairs and links
    /// every created coedge into its edge's radial ring.
    pub(crate) fn add_loop_from_edges(
        &mut self,
        face: FaceId,
        is_outer: bool,
        directed_edges: &[(EdgeId, bool)],
    ) -> Result<LoopId, BrepError> {
        self.add_loop_from_iter(
            face,
            is_outer,
            directed_edges
                .iter()
                .map(|&(edge, sense)| (edge, sense, None)),
        )
    }

    pub(crate) fn add_loop_from_iter<I>(
        &mut self,
        face: FaceId,
        is_outer: bool,
        directed_coedges: I,
    ) -> Result<LoopId, BrepError>
    where
        I: IntoIterator<Item = (EdgeId, bool, Option<Curve2d>)>,
        I::IntoIter: ExactSizeIterator,
    {
        let iter = directed_coedges.into_iter();
        if iter.len() == 0 {
            return Err(BrepError::DegenerateTopology(
                "cannot create an empty loop".to_string(),
            ));
        }

        let placeholder_loop = LoopId::new(0, 0);
        let placeholder_ce = CoEdgeId::new(0, 0);
        let mut ce_edges = Vec::with_capacity(iter.len());
        for (edge, sense, pcurve) in iter {
            if !self.edges.contains(edge) {
                return Err(BrepError::InvalidEntityId(format!(
                    "missing edge {edge:?} while creating loop"
                )));
            }
            let ce_id = self.coedges.insert(CoEdge {
                edge,
                face_loop: placeholder_loop,
                sense,
                pcurve,
                next: placeholder_ce,
                prev: placeholder_ce,
                radial_next: placeholder_ce,
                radial_prev: placeholder_ce,
            });
            if let Some(ce) = self.coedges.get_mut(ce_id) {
                ce.radial_next = ce_id;
                ce.radial_prev = ce_id;
            }
            ce_edges.push((edge, ce_id));
        }

        let loop_id = self.loops.insert(Loop {
            face,
            coedge: ce_edges[0].1,
            is_outer,
        });

        let n = ce_edges.len();
        for i in 0..n {
            let (edge, cur) = ce_edges[i];
            let next = ce_edges[(i + 1) % n].1;
            let prev = ce_edges[(i + n - 1) % n].1;
            if let Some(ce) = self.coedges.get_mut(cur) {
                ce.face_loop = loop_id;
                ce.next = next;
                ce.prev = prev;
            }
            self.link_radial(edge, cur)?;
        }

        Ok(loop_id)
    }

    /// Builds an axis-aligned box solid `[origin, origin + size]` (`V=8, E=12, F=6, chi=2, G=0`).
    pub fn make_box(&mut self, origin: [f64; 3], size: [f64; 3]) -> Result<SolidId, BrepError> {
        check_finite3(origin, "box origin")?;
        check_finite3(size, "box size")?;
        if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "box dimensions must be strictly positive, got {size:?}"
            )));
        }
        let x0 = origin[0];
        let y0 = origin[1];
        let x1 = x0 + size[0];
        let y1 = y0 + size[1];
        let profile = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        self.make_extruded_prism_at(&profile, origin[2], size[2])
    }

    /// Extrudes a simple 2D polygon `profile` (concave or convex, either winding) from `z = 0` to `z = height`.
    ///
    /// Winding order is determined via exact rational 2D signed area across all edges.
    pub fn make_extruded_prism(
        &mut self,
        profile: &[[f64; 2]],
        height: f64,
    ) -> Result<SolidId, BrepError> {
        self.make_extruded_prism_at(profile, 0.0, height)
    }

    fn make_extruded_prism_at(
        &mut self,
        profile: &[[f64; 2]],
        z0: f64,
        height: f64,
    ) -> Result<SolidId, BrepError> {
        if profile.len() < 3 {
            return Err(BrepError::DegenerateTopology(format!(
                "extrusion profile requires at least 3 vertices, got {}",
                profile.len()
            )));
        }
        if !z0.is_finite() || !height.is_finite() || height <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "extrusion z0 and positive height must be finite, got z0={z0}, height={height}"
            )));
        }

        let z1 = z0 + height;
        if !z1.is_finite() {
            return Err(BrepError::DegenerateTopology(
                "extrusion top z coordinate overflows f64".to_string(),
            ));
        }

        let mut pts_rat: Vec<[ExactRational; 2]> = Vec::with_capacity(profile.len());
        let mut seen = HashSet::with_capacity(profile.len());
        for &[x, y] in profile {
            let rx = ExactRational::from_f64(x)?;
            let ry = ExactRational::from_f64(y)?;
            let key = [rx, ry];
            if !seen.insert(key.clone()) {
                return Err(BrepError::DegenerateTopology(
                    "extrusion profile contains duplicate vertex".to_string(),
                ));
            }
            pts_rat.push(key);
        }

        let twice_area = signed_twice_area_2d_exact(&pts_rat);
        if twice_area.is_zero() {
            return Err(BrepError::DegenerateTopology(
                "extrusion profile has zero signed area".to_string(),
            ));
        }
        if twice_area.signum() < 0 {
            pts_rat.reverse();
        }

        let n = pts_rat.len();
        for i in 0..n {
            let a = &pts_rat[i];
            let b = &pts_rat[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = &pts_rat[j];
                let d = &pts_rat[(j + 1) % n];
                if segments_intersect_2d_exact(a, b, c, d) {
                    return Err(BrepError::DegenerateTopology(
                        "extrusion profile self-intersects".to_string(),
                    ));
                }
            }
        }

        let z0_rat = ExactRational::from_f64(z0)?;
        let z1_rat = ExactRational::from_f64(z1)?;

        let mut bot_v = Vec::with_capacity(n);
        let mut top_v = Vec::with_capacity(n);
        for [px, py] in pts_rat {
            let be = [px.clone(), py.clone(), z0_rat.clone()];
            let te = [px, py, z1_rat.clone()];
            bot_v.push(self.add_vertex_exact(be));
            top_v.push(self.add_vertex_exact(te));
        }

        let mut bot_e = Vec::with_capacity(n);
        let mut top_e = Vec::with_capacity(n);
        let mut side_e = Vec::with_capacity(n);
        for i in 0..n {
            let next = (i + 1) % n;
            let bp0 = self.vertex_point(bot_v[i])?;
            let bp1 = self.vertex_point(bot_v[next])?;
            let tp0 = self.vertex_point(top_v[i])?;
            let tp1 = self.vertex_point(top_v[next])?;

            let d_bot = sub3(bp1, bp0);
            let d_top = sub3(tp1, tp0);
            let d_side = sub3(tp0, bp0);
            bot_e.push(self.edges.insert(Edge {
                start: bot_v[i],
                end: bot_v[next],
                curve: Curve::line(bp0, d_bot)?,
                t_range: (0.0, norm3(d_bot)),
                radial_head: None,
            }));
            top_e.push(self.edges.insert(Edge {
                start: top_v[i],
                end: top_v[next],
                curve: Curve::line(tp0, d_top)?,
                t_range: (0.0, norm3(d_top)),
                radial_head: None,
            }));
            side_e.push(self.edges.insert(Edge {
                start: bot_v[i],
                end: top_v[i],
                curve: Curve::line(bp0, d_side)?,
                t_range: (0.0, norm3(d_side)),
                radial_head: None,
            }));
        }

        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let mut shell_faces = Vec::with_capacity(n + 2);

        // Bottom cap (outward normal -Z).
        let bot_origin = self.vertex_point(bot_v[0])?;
        let bot_plane = ExactPlane::from_point_normal(
            self.vertex_exact_ref(bot_v[0])?,
            &[
                ExactRational::zero(),
                ExactRational::zero(),
                ExactRational::from(-1),
            ],
        )?;
        let bot_edges: Vec<(EdgeId, bool)> = (0..n).rev().map(|i| (bot_e[i], false)).collect();
        let bot_face = self.insert_planar_face(
            shell_id,
            Surface::plane_with_u(bot_origin, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])?,
            Some(bot_plane),
            &bot_edges,
        )?;
        shell_faces.push(bot_face);

        // Top cap (outward normal +Z).
        let top_origin = self.vertex_point(top_v[0])?;
        let top_plane = ExactPlane::from_point_normal(
            self.vertex_exact_ref(top_v[0])?,
            &[
                ExactRational::zero(),
                ExactRational::zero(),
                ExactRational::one(),
            ],
        )?;
        let top_edges: Vec<(EdgeId, bool)> = (0..n).map(|i| (top_e[i], true)).collect();
        let top_face = self.insert_planar_face(
            shell_id,
            Surface::plane_with_u(top_origin, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?,
            Some(top_plane),
            &top_edges,
        )?;
        shell_faces.push(top_face);

        // Side quad faces.
        for i in 0..n {
            let next = (i + 1) % n;
            let p0 = self.vertex_point(bot_v[i])?;
            let p1 = self.vertex_point(bot_v[next])?;
            let edge_dir = sub3(p1, p0);
            let side_normal = [edge_dir[1], -edge_dir[0], 0.0];
            let side_plane = ExactPlane::from_three_points(
                self.vertex_exact_ref(bot_v[i])?,
                self.vertex_exact_ref(bot_v[next])?,
                self.vertex_exact_ref(top_v[i])?,
            )?;
            let side_surf = Surface::plane_with_u(p0, side_normal, edge_dir)?;
            let side_edges = [
                (bot_e[i], true),
                (side_e[next], true),
                (top_e[i], false),
                (side_e[i], false),
            ];
            let side_face =
                self.insert_planar_face(shell_id, side_surf, Some(side_plane), &side_edges)?;
            shell_faces.push(side_face);
        }

        if let Some(sh) = self.shells.get_mut(shell_id) {
            sh.faces = shell_faces;
        }
        Ok(solid_id)
    }

    pub(crate) fn insert_face_with_coedges(
        &mut self,
        shell: ShellId,
        surface: Surface,
        exact_plane: Option<ExactPlane>,
        outer_coedges: &[(EdgeId, bool, Option<Curve2d>)],
    ) -> Result<FaceId, BrepError> {
        self.insert_face_with_iter(shell, surface, exact_plane, outer_coedges.iter().cloned())
    }

    pub(crate) fn insert_planar_face(
        &mut self,
        shell: ShellId,
        surface: Surface,
        exact_plane: Option<ExactPlane>,
        outer_edges: &[(EdgeId, bool)],
    ) -> Result<FaceId, BrepError> {
        self.insert_face_with_iter(
            shell,
            surface,
            exact_plane,
            outer_edges.iter().map(|&(edge, sense)| (edge, sense, None)),
        )
    }

    fn insert_face_with_iter<I>(
        &mut self,
        shell: ShellId,
        surface: Surface,
        exact_plane: Option<ExactPlane>,
        outer_coedges: I,
    ) -> Result<FaceId, BrepError>
    where
        I: IntoIterator<Item = (EdgeId, bool, Option<Curve2d>)>,
        I::IntoIter: ExactSizeIterator,
    {
        let face_id = self.faces.insert(Face {
            shell,
            surface,
            exact_plane,
            outer_loop: LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let loop_id = self.add_loop_from_iter(face_id, true, outer_coedges)?;
        if let Some(f) = self.faces.get_mut(face_id) {
            f.outer_loop = loop_id;
        }
        Ok(face_id)
    }

    /// Builds a closed analytic circular cylinder solid (`V=2, E=3, F=3, chi=2, G=0`).
    pub fn make_cylinder(
        &mut self,
        origin: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        height: f64,
    ) -> Result<SolidId, BrepError> {
        check_finite3(origin, "cylinder origin")?;
        check_finite3(axis, "cylinder axis")?;
        if !radius.is_finite() || radius <= 0.0 || !height.is_finite() || height <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "cylinder radius and height must be positive and finite, got r={radius}, h={height}"
            )));
        }

        let cyl_surf = Surface::cylinder(origin, axis, None, radius)?;
        let Surface::Cylinder {
            axis: unit_axis,
            ref_dir: u_dir,
            ..
        } = cyl_surf
        else {
            return Err(BrepError::UnsupportedSurface(
                "expected Cylinder surface".to_string(),
            ));
        };

        let top_center = add3(origin, scale3(unit_axis, height));
        let p_bot = add3(origin, scale3(u_dir, radius));
        let p_top = add3(top_center, scale3(u_dir, radius));

        let v_bot = self.add_vertex(p_bot)?;
        let v_top = self.add_vertex(p_top)?;

        let c_bot = Curve::circle(origin, unit_axis, Some(u_dir), radius)?;
        let c_top = Curve::circle(top_center, unit_axis, Some(u_dir), radius)?;
        let c_seam = Curve::line(p_bot, unit_axis)?;

        let e_bot = self.edges.insert(Edge {
            start: v_bot,
            end: v_bot,
            curve: c_bot,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_top = self.edges.insert(Edge {
            start: v_top,
            end: v_top,
            curve: c_top,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_seam = self.edges.insert(Edge {
            start: v_bot,
            end: v_top,
            curve: c_seam,
            t_range: (0.0, height),
            radial_head: None,
        });

        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let f_bot = self.insert_planar_face(
            shell_id,
            Surface::plane_with_u(origin, neg3(unit_axis), u_dir)?,
            None,
            &[(e_bot, false)],
        )?;
        let f_top = self.insert_face_with_coedges(
            shell_id,
            Surface::plane_with_u(top_center, unit_axis, u_dir)?,
            None,
            &[(
                e_top,
                true,
                Some(Curve2d::Circle {
                    center: [0.0, 0.0],
                    radius,
                }),
            )],
        )?;
        let f_lat = self.insert_face_with_coedges(
            shell_id,
            cyl_surf,
            None,
            &[
                (
                    e_bot,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_top,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, height],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
        )?;

        if let Some(sh) = self.shells.get_mut(shell_id) {
            sh.faces = vec![f_bot, f_top, f_lat];
        }
        Ok(solid_id)
    }

    /// Builds a closed analytic sphere solid centered at the origin (`V=2, E=1, F=1, chi=2, G=0`).
    pub fn make_sphere(&mut self, radius: f64) -> Result<SolidId, BrepError> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "sphere radius must be finite and positive, got {radius}"
            )));
        }

        let sph_surf = Surface::sphere(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some([1.0, 0.0, 0.0]),
            radius,
        )?;
        let v_south = self.add_vertex([0.0, 0.0, -radius])?;
        let v_north = self.add_vertex([0.0, 0.0, radius])?;

        // Meridian circle at u = 0 in the XZ plane: t = -pi/2 -> south pole, t = +pi/2 -> north pole.
        let c_seam = Curve::circle(
            [0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            Some([1.0, 0.0, 0.0]),
            radius,
        )?;
        let e_seam = self.edges.insert(Edge {
            start: v_south,
            end: v_north,
            curve: c_seam,
            t_range: (-FRAC_PI_2, FRAC_PI_2),
            radial_head: None,
        });

        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let f_sph = self.insert_face_with_coedges(
            shell_id,
            sph_surf,
            None,
            &[
                (
                    e_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
        )?;

        if let Some(sh) = self.shells.get_mut(shell_id) {
            sh.faces = vec![f_sph];
        }
        Ok(solid_id)
    }

    /// Builds a closed upright circular cone solid with base on `z = 0` and apex at `(0, 0, height)`
    /// (`V=2, E=2, F=2, chi=2, G=0`).
    pub fn make_cone(&mut self, radius: f64, height: f64) -> Result<SolidId, BrepError> {
        if !radius.is_finite() || radius <= 0.0 || !height.is_finite() || height <= 0.0 {
            return Err(BrepError::DegenerateTopology(format!(
                "cone radius and height must be finite and positive, got r={radius}, h={height}"
            )));
        }

        let slant = radius.hypot(height);
        let half_angle = radius.atan2(height);
        let apex = [0.0, 0.0, height];
        let cone_axis = [0.0, 0.0, -1.0];
        let u_dir = [1.0, 0.0, 0.0];
        let p_base = [radius, 0.0, 0.0];

        let cone_surf = Surface::cone(apex, cone_axis, Some(u_dir), half_angle)?;
        let v_apex = self.add_vertex(apex)?;
        let v_base = self.add_vertex(p_base)?;

        let c_bot = Curve::circle([0.0, 0.0, 0.0], cone_axis, Some(u_dir), radius)?;
        let c_seam = Curve::line(apex, sub3(p_base, apex))?;

        let e_bot = self.edges.insert(Edge {
            start: v_base,
            end: v_base,
            curve: c_bot,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_seam = self.edges.insert(Edge {
            start: v_apex,
            end: v_base,
            curve: c_seam,
            t_range: (0.0, slant),
            radial_head: None,
        });

        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let f_bot = self.insert_face_with_coedges(
            shell_id,
            Surface::plane_with_u([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], u_dir)?,
            None,
            &[(
                e_bot,
                true,
                Some(Curve2d::Circle {
                    center: [0.0, 0.0],
                    radius,
                }),
            )],
        )?;
        let f_lat = self.insert_face_with_coedges(
            shell_id,
            cone_surf,
            None,
            &[
                (
                    e_seam,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_bot,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, slant],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_seam,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
        )?;

        if let Some(sh) = self.shells.get_mut(shell_id) {
            sh.faces = vec![f_bot, f_lat];
        }
        Ok(solid_id)
    }

    /// Builds a closed manifold torus solid around the Z axis (`V=1, E=2, F=1, chi=0, G=1`).
    pub fn make_torus(
        &mut self,
        major_radius: f64,
        minor_radius: f64,
    ) -> Result<SolidId, BrepError> {
        if !major_radius.is_finite()
            || !minor_radius.is_finite()
            || major_radius <= 0.0
            || minor_radius <= 0.0
            || minor_radius >= major_radius
        {
            return Err(BrepError::DegenerateTopology(format!(
                "torus requires 0 < minor_radius < major_radius, got R={major_radius}, r={minor_radius}"
            )));
        }

        let torus_surf = Surface::torus(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some([1.0, 0.0, 0.0]),
            major_radius,
            minor_radius,
        )?;
        let v0 = self.add_vertex([major_radius + minor_radius, 0.0, 0.0])?;

        let c_u = Curve::circle(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            Some([1.0, 0.0, 0.0]),
            major_radius + minor_radius,
        )?;
        let c_v = Curve::circle(
            [major_radius, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            Some([1.0, 0.0, 0.0]),
            minor_radius,
        )?;

        let e_u = self.edges.insert(Edge {
            start: v0,
            end: v0,
            curve: c_u,
            t_range: (0.0, TAU),
            radial_head: None,
        });
        let e_v = self.edges.insert(Edge {
            start: v0,
            end: v0,
            curve: c_v,
            t_range: (0.0, TAU),
            radial_head: None,
        });

        let solid_id = self.solids.insert(Solid {
            outer_shell: ShellId::new(0, 0),
            inner_shells: Vec::new(),
        });
        let shell_id = self.shells.insert(Shell {
            solid: solid_id,
            faces: Vec::new(),
        });
        if let Some(s) = self.solids.get_mut(solid_id) {
            s.outer_shell = shell_id;
        }

        let f_torus = self.insert_face_with_coedges(
            shell_id,
            torus_surf,
            None,
            &[
                (
                    e_u,
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_v,
                    true,
                    Some(Curve2d::Line {
                        origin: [TAU, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_u,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, TAU],
                        dir: [1.0, 0.0],
                    }),
                ),
                (
                    e_v,
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
        )?;

        if let Some(sh) = self.shells.get_mut(shell_id) {
            sh.faces = vec![f_torus];
        }
        Ok(solid_id)
    }

    pub(crate) fn vertex_point(&self, id: VertexId) -> Result<[f64; 3], BrepError> {
        Ok(self
            .vertices
            .get(id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {id:?}")))?
            .point)
    }

    pub(crate) fn vertex_exact_ref(&self, id: VertexId) -> Result<&[ExactRational; 3], BrepError> {
        self.vertices
            .get(id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {id:?}")))?
            .exact
            .as_ref()
            .ok_or_else(|| {
                BrepError::DegenerateTopology(format!("vertex {id:?} lacks exact coordinates"))
            })
    }

    pub(crate) fn coedge_vertices(
        &self,
        ce_id: CoEdgeId,
    ) -> Result<(VertexId, VertexId), BrepError> {
        let ce = self
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let e = self
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        if ce.sense {
            Ok((e.start, e.end))
        } else {
            Ok((e.end, e.start))
        }
    }

    /// Checks solid closedness, radial degree `== 2`, opposite twin `sense`, loop closure,
    /// and single-component shell connectivity without integrating face areas or volumes.
    pub(crate) fn check_solid_topology(
        &self,
        solid_id: SolidId,
    ) -> Result<CheckedSolidTopology, BrepError> {
        let solid = self
            .solids
            .get(solid_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {solid_id:?}")))?;

        let mut shell_ids = Vec::with_capacity(1 + solid.inner_shells.len());
        shell_ids.push(solid.outer_shell);
        shell_ids.extend_from_slice(&solid.inner_shells);

        let mut unique_shells = BTreeSet::new();
        for &sid in &shell_ids {
            if !unique_shells.insert(sid) {
                return Err(BrepError::DegenerateTopology(format!(
                    "duplicate shell {sid:?} in solid {solid_id:?}"
                )));
            }
            let sh = self
                .shells
                .get(sid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
            if sh.solid != solid_id {
                return Err(BrepError::DegenerateTopology(format!(
                    "shell {sid:?} belongs to {:?}, expected {solid_id:?}",
                    sh.solid
                )));
            }
            if sh.faces.is_empty() {
                return Err(BrepError::OpenShell(format!("shell {sid:?} has no faces")));
            }
        }

        let mut solid_faces = BTreeSet::new();
        let mut solid_edges = BTreeSet::new();
        let mut solid_vertices = BTreeSet::new();
        let mut inner_loop_count = 0usize;
        let mut shell_faces = Vec::with_capacity(shell_ids.len());

        for &sid in &shell_ids {
            let sh = self
                .shells
                .get(sid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing shell {sid:?}")))?;
            let mut shell_edge_to_faces: BTreeMap<EdgeId, Vec<FaceId>> = BTreeMap::new();
            let mut checked_faces = Vec::with_capacity(sh.faces.len());

            for &fid in &sh.faces {
                if !solid_faces.insert(fid) {
                    return Err(BrepError::DegenerateTopology(format!(
                        "duplicate face {fid:?} in solid {solid_id:?}"
                    )));
                }
                let face = self
                    .faces
                    .get(fid)
                    .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
                if face.shell != sid {
                    return Err(BrepError::DegenerateTopology(format!(
                        "face {fid:?} shell mismatch"
                    )));
                }

                let mut seen_loops = BTreeSet::new();
                let mut check_loop = |lid: LoopId,
                                      expected_outer: bool|
                 -> Result<Vec<CoEdgeId>, BrepError> {
                    if !seen_loops.insert(lid) {
                        return Err(BrepError::DegenerateTopology(format!(
                            "duplicate loop {lid:?} on face {fid:?}"
                        )));
                    }
                    let lp = self.loops.get(lid).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing loop {lid:?}"))
                    })?;
                    if lp.face != fid || lp.is_outer != expected_outer {
                        return Err(BrepError::DegenerateTopology(format!(
                            "loop {lid:?} ownership or is_outer flag mismatch"
                        )));
                    }
                    let ces = self.loop_coedges(lid)?;
                    if ces.is_empty() {
                        return Err(BrepError::DegenerateTopology(format!("empty loop {lid:?}")));
                    }

                    let mut all_lines = true;
                    let len = ces.len();
                    for (i, &ce_id) in ces.iter().enumerate() {
                        let ce = self.coedges.get(ce_id).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                        })?;
                        if ce.face_loop != lid {
                            return Err(BrepError::DegenerateTopology(format!(
                                "coedge {ce_id:?} loop mismatch"
                            )));
                        }
                        let e = self.edges.get(ce.edge).ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                        })?;
                        if !e.t_range.0.is_finite()
                            || !e.t_range.1.is_finite()
                            || e.t_range.0 >= e.t_range.1
                        {
                            return Err(BrepError::DegenerateTopology(format!(
                                "edge {:?} has invalid t_range {:?}",
                                ce.edge, e.t_range
                            )));
                        }
                        if !matches!(e.curve, Curve::Line { .. }) {
                            all_lines = false;
                        } else if e.start == e.end {
                            return Err(BrepError::DegenerateTopology(format!(
                                "zero-length line edge {:?}",
                                ce.edge
                            )));
                        }

                        solid_edges.insert(ce.edge);
                        solid_vertices.insert(e.start);
                        solid_vertices.insert(e.end);
                        shell_edge_to_faces.entry(ce.edge).or_default().push(fid);

                        let next_ce_id = ces.get((i + 1) % len).copied().ok_or_else(|| {
                            BrepError::DegenerateTopology(format!("empty loop {lid:?}"))
                        })?;
                        let (_, end_cur) = self.coedge_vertices(ce_id)?;
                        let (start_next, _) = self.coedge_vertices(next_ce_id)?;
                        if end_cur != start_next {
                            return Err(BrepError::DegenerateTopology(format!(
                                "disconnected loop {lid:?} between coedges {ce_id:?} and {next_ce_id:?}"
                            )));
                        }
                    }

                    if all_lines && len < 3 {
                        return Err(BrepError::DegenerateTopology(format!(
                            "polygonal loop {lid:?} has fewer than 3 edges"
                        )));
                    }
                    Ok(ces)
                };

                let outer_ces = check_loop(face.outer_loop, true)?;
                let mut inner_ces_list = Vec::with_capacity(face.inner_loops.len());
                for &in_lid in &face.inner_loops {
                    inner_ces_list.push(check_loop(in_lid, false)?);
                }
                inner_loop_count += face.inner_loops.len();

                checked_faces.push(CheckedFaceLoops {
                    face_id: fid,
                    outer_ces,
                    inner_ces_list,
                });
            }

            // Check single-component shell connectivity via face-edge adjacency.
            let Some(&start_face) = sh.faces.first() else {
                return Err(BrepError::OpenShell(format!("shell {sid:?} is empty")));
            };
            let mut face_adj: BTreeMap<FaceId, Vec<FaceId>> = BTreeMap::new();
            for adj_faces in shell_edge_to_faces.values() {
                for &fa in adj_faces {
                    for &fb in adj_faces {
                        if fa != fb {
                            face_adj.entry(fa).or_default().push(fb);
                        }
                    }
                }
            }
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::new();
            visited.insert(start_face);
            queue.push_back(start_face);
            while let Some(cur) = queue.pop_front() {
                if let Some(neighbors) = face_adj.get(&cur) {
                    for &nb in neighbors {
                        if visited.insert(nb) {
                            queue.push_back(nb);
                        }
                    }
                }
            }
            if visited.len() != sh.faces.len() {
                return Err(BrepError::EulerMismatch(format!(
                    "shell {sid:?} is disconnected ({} of {} faces reachable)",
                    visited.len(),
                    sh.faces.len()
                )));
            }
            shell_faces.push(checked_faces);
        }

        // Check every edge in solid has radial degree == 2 and opposite twin senses.
        for &eid in &solid_edges {
            let ring = self.edge_coedges(eid)?;
            let (ce0, ce1) = match ring.as_slice() {
                &[ce0, ce1] => (ce0, ce1),
                s if s.len() < 2 => {
                    return Err(BrepError::OpenShell(format!(
                        "edge {eid:?} is a boundary edge with degree {}",
                        s.len()
                    )));
                }
                s => {
                    return Err(BrepError::NonManifoldEdge(format!(
                        "edge {eid:?} is non-manifold with radial degree {}",
                        s.len()
                    )));
                }
            };
            for &ce_id in &ring {
                let ce = self.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let lp = self.loops.get(ce.face_loop).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
                })?;
                if !solid_faces.contains(&lp.face) {
                    return Err(BrepError::NonManifoldEdge(format!(
                        "edge {eid:?} links coedge belonging to external face {:?}",
                        lp.face
                    )));
                }
            }
            let s0 = self
                .coedges
                .get(ce0)
                .ok_or_else(|| BrepError::InvalidEntityId("missing coedge 0".to_string()))?
                .sense;
            let s1 = self
                .coedges
                .get(ce1)
                .ok_or_else(|| BrepError::InvalidEntityId("missing coedge 1".to_string()))?
                .sense;
            if s0 == s1 {
                return Err(BrepError::NonManifoldEdge(format!(
                    "edge {eid:?} twin coedges share identical sense ({s0})"
                )));
            }
        }

        Ok(CheckedSolidTopology {
            vertices: solid_vertices,
            edges: solid_edges,
            faces: solid_faces,
            inner_loop_count,
            shell_count: shell_ids.len(),
            shell_faces,
        })
    }

    /// Checks closedness, edge radial degree `== 2`, opposite twin `sense`, loop non-degeneracy,
    /// shell connectivity, and Euler-Poincare invariant `V - E + F - R = 2(S - G)`,
    /// returning a [`TopologyReport`] with volume and surface area.
    pub fn check_manifold_and_euler(&self, solid_id: SolidId) -> Result<TopologyReport, BrepError> {
        let checked = self.check_solid_topology(solid_id)?;
        let mut total_volume = 0.0_f64;
        let mut total_area = 0.0_f64;

        for faces_in_shell in &checked.shell_faces {
            for fl in faces_in_shell {
                let face = self.faces.get(fl.face_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {:?}", fl.face_id))
                })?;
                let (area, vol_contrib) =
                    self.face_area_and_volume(face, &fl.outer_ces, &fl.inner_ces_list)?;
                if !area.is_finite() || area <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "face {:?} has non-positive area {area}",
                        fl.face_id
                    )));
                }
                total_area += area;
                total_volume += vol_contrib;
            }
        }

        if total_volume <= 0.0 || !total_volume.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "solid {solid_id:?} has non-positive volume {total_volume}"
            )));
        }

        let v_cnt = checked.vertices.len();
        let e_cnt = checked.edges.len();
        let f_cnt = checked.faces.len();
        let r_cnt = checked.inner_loop_count;
        let s_cnt = checked.shell_count;

        let chi = (v_cnt as isize) - (e_cnt as isize) + (f_cnt as isize) - (r_cnt as isize);
        let diff = 2 * (s_cnt as isize) - chi;
        if diff < 0 || diff % 2 != 0 {
            return Err(BrepError::EulerMismatch(format!(
                "V={v_cnt} E={e_cnt} F={f_cnt} R={r_cnt} S={s_cnt} => chi={chi} violates 2(S-G)"
            )));
        }
        let genus = (diff / 2) as usize;

        Ok(TopologyReport {
            vertices: v_cnt,
            edges: e_cnt,
            faces: f_cnt,
            inner_loops: r_cnt,
            shells: s_cnt,
            euler_characteristic: chi,
            genus,
            volume: total_volume,
            surface_area: total_area,
        })
    }

    pub(crate) fn face_area_and_volume(
        &self,
        face: &Face,
        outer_ces: &[CoEdgeId],
        inner_ces_list: &[Vec<CoEdgeId>],
    ) -> Result<(f64, f64), BrepError> {
        match &face.surface {
            Surface::Plane { origin, .. } => {
                let face_n = face.face_normal_at(0.0, 0.0);
                let outer_area = self.planar_loop_signed_area(face, outer_ces, face_n)?;
                if outer_area <= 0.0 {
                    return Err(BrepError::DegenerateTopology(format!(
                        "planar face outer loop has non-positive signed area {outer_area}"
                    )));
                }
                let mut total_area = outer_area;
                for in_ces in inner_ces_list {
                    let hole_area = self.planar_loop_signed_area(face, in_ces, face_n)?;
                    if hole_area >= 0.0 {
                        return Err(BrepError::DegenerateTopology(format!(
                            "planar face inner hole loop has non-negative signed area {hole_area}"
                        )));
                    }
                    total_area += hole_area;
                }
                let ref_pt = if let Some(first_ce) = outer_ces.first() {
                    let (v0, _) = self.coedge_vertices(*first_ce)?;
                    self.vertex_point(v0)?
                } else {
                    *origin
                };
                let vol_contrib = (1.0 / 3.0) * dot3(ref_pt, face_n) * total_area;
                Ok((total_area, vol_contrib))
            }
            Surface::Cylinder { .. }
            | Surface::Cone { .. }
            | Surface::Sphere { .. }
            | Surface::Torus { .. }
            | Surface::Nurbs(_) => {
                self.curved_face_area_and_volume(face, outer_ces, inner_ces_list)
            }
        }
    }

    fn curved_face_area_and_volume(
        &self,
        face: &Face,
        outer_ces: &[CoEdgeId],
        inner_ces_list: &[Vec<CoEdgeId>],
    ) -> Result<(f64, f64), BrepError> {
        let (nodes, weights) = gauss_legendre_16();
        let sense_sign = if face.sense { 1.0 } else { -1.0 };

        let mut u_panels = Vec::new();
        let mut v_panels = Vec::new();

        if inner_ces_list.is_empty()
            && let Some(((u_min, u_max), (v_min, v_max))) =
                self.extract_rect_uv_domain(face, outer_ces)?
        {
            push_surface_u_panels(&face.surface, u_min, u_max, &mut u_panels);
            push_surface_v_panels(&face.surface, v_min, v_max, &mut v_panels);
            let mut area = 0.0_f64;
            let mut vol_raw = 0.0_f64;

            for &(ua, ub) in &u_panels {
                let hu = 0.5 * (ub - ua);
                let cu = 0.5 * (ua + ub);
                for (&xu, &wu) in nodes.iter().zip(weights.iter()) {
                    let u = cu + hu * xu;
                    let w_u = hu * wu;
                    for &(va, vb) in &v_panels {
                        let hv = 0.5 * (vb - va);
                        let cv = 0.5 * (va + vb);
                        for (&xv, &wv) in nodes.iter().zip(weights.iter()) {
                            let v = cv + hv * xv;
                            let w_uv = w_u * hv * wv;
                            let d = face.surface.derivatives(u, v)?;
                            let n_cross = cross3(d.du, d.dv);
                            area += w_uv * norm3(n_cross);
                            vol_raw += w_uv * dot3(d.p, n_cross);
                        }
                    }
                }
            }
            return Ok((area, (1.0 / 3.0) * sense_sign * vol_raw));
        }

        // General trimmed curved domain via 2D UV scanline intervals + 16-point Gauss-Legendre.
        let mut loops_2d = Vec::with_capacity(1 + inner_ces_list.len());
        loops_2d.push(self.sample_loop_uv_polygon(face, outer_ces)?);
        for in_ces in inner_ces_list {
            loops_2d.push(self.sample_loop_uv_polygon(face, in_ces)?);
        }

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        for pt in &loops_2d[0] {
            u_min = u_min.min(pt[0]);
            u_max = u_max.max(pt[0]);
        }
        if !u_min.is_finite() || !u_max.is_finite() || u_max <= u_min {
            return Err(BrepError::DegenerateTopology(
                "trimmed curved face has degenerate u range".to_string(),
            ));
        }

        push_trimmed_u_panels(&face.surface, u_min, u_max, &loops_2d, &mut u_panels);
        let mut area = 0.0_f64;
        let mut vol_raw = 0.0_f64;
        let mut crossings = Vec::new();

        for &(ua, ub) in &u_panels {
            let hu = 0.5 * (ub - ua);
            let cu = 0.5 * (ua + ub);
            for (&xu, &wu) in nodes.iter().zip(weights.iter()) {
                let u = cu + hu * xu;
                let w_u = hu * wu;
                crossings.clear();
                for ring in &loops_2d {
                    let n = ring.len();
                    for i in 0..n {
                        let a = ring[i];
                        let b = ring[(i + 1) % n];
                        if (a[0] < u && b[0] >= u) || (b[0] < u && a[0] >= u) {
                            let frac = (u - a[0]) / (b[0] - a[0]);
                            crossings.push(a[1] + frac * (b[1] - a[1]));
                        }
                    }
                }
                crossings.sort_by(f64::total_cmp);
                for &[va0, vb0] in crossings.as_chunks::<2>().0 {
                    if vb0 <= va0 {
                        continue;
                    }
                    push_surface_v_panels(&face.surface, va0, vb0, &mut v_panels);
                    for &(va, vb) in &v_panels {
                        let hv = 0.5 * (vb - va);
                        let cv = 0.5 * (va + vb);
                        for (&xv, &wv) in nodes.iter().zip(weights.iter()) {
                            let v = cv + hv * xv;
                            let w_uv = w_u * hv * wv;
                            let d = face.surface.derivatives(u, v)?;
                            let n_cross = cross3(d.du, d.dv);
                            area += w_uv * norm3(n_cross);
                            vol_raw += w_uv * dot3(d.p, n_cross);
                        }
                    }
                }
            }
        }
        Ok((area, (1.0 / 3.0) * sense_sign * vol_raw))
    }

    pub(crate) fn extract_rect_uv_domain(
        &self,
        face: &Face,
        outer_ces: &[CoEdgeId],
    ) -> Result<Option<UvRect>, BrepError> {
        let mut all_axis_lines = !outer_ces.is_empty();
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;

        for &ce_id in outer_ces {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            let Some(Curve2d::Line { origin, dir }) = &ce.pcurve else {
                all_axis_lines = false;
                break;
            };
            if dir[0].abs() > 1e-12 && dir[1].abs() > 1e-12 {
                all_axis_lines = false;
                break;
            }
            let p0 = [
                origin[0] + e.t_range.0 * dir[0],
                origin[1] + e.t_range.0 * dir[1],
            ];
            let p1 = [
                origin[0] + e.t_range.1 * dir[0],
                origin[1] + e.t_range.1 * dir[1],
            ];
            u_min = u_min.min(p0[0]).min(p1[0]);
            u_max = u_max.max(p0[0]).max(p1[0]);
            v_min = v_min.min(p0[1]).min(p1[1]);
            v_max = v_max.max(p0[1]).max(p1[1]);
        }

        if all_axis_lines
            && u_min.is_finite()
            && u_max.is_finite()
            && v_min.is_finite()
            && v_max.is_finite()
            && u_max > u_min + 1e-12
            && v_max > v_min + 1e-12
        {
            return Ok(Some(((u_min, u_max), (v_min, v_max))));
        }

        // Fallback when pcurves are absent on standard untrimmed quadrics or NURBS patches.
        let all_missing = outer_ces.iter().all(|&ce_id| {
            self.coedges
                .get(ce_id)
                .is_some_and(|ce| ce.pcurve.is_none())
        });
        if !all_missing {
            return Ok(None);
        }

        match &face.surface {
            Surface::Cylinder { origin, axis, .. } => {
                self.extract_iso_quadric_v_domain(outer_ces, |p| Ok(dot3(sub3(p, *origin), *axis)))
            }
            Surface::Cone { .. } => {
                self.extract_iso_quadric_v_domain(outer_ces, |p| Ok(face.surface.uv_project(p)?.1))
            }
            Surface::Sphere { .. } => Ok(Some(((0.0, TAU), (-FRAC_PI_2, FRAC_PI_2)))),
            Surface::Torus { .. } => Ok(Some(((0.0, TAU), (0.0, TAU)))),
            Surface::Nurbs(ns) => Ok(Some((ns.domain_u(), ns.domain_v()))),
            Surface::Plane { .. } => Ok(None),
        }
    }

    fn extract_iso_quadric_v_domain(
        &self,
        outer_ces: &[CoEdgeId],
        v_of_point: impl Fn([f64; 3]) -> Result<f64, BrepError>,
    ) -> Result<Option<UvRect>, BrepError> {
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        let mut has_full_circle = false;
        let mut all_iso = !outer_ces.is_empty();
        for &ce_id in outer_ces {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            if !matches!(e.curve, Curve::Circle { .. } | Curve::Line { .. }) {
                all_iso = false;
                break;
            }
            if e.start == e.end && matches!(e.curve, Curve::Circle { .. }) {
                has_full_circle = true;
            }
            for vid in [e.start, e.end] {
                let p = self.vertex_point(vid)?;
                let vc = v_of_point(p)?;
                vmin = vmin.min(vc);
                vmax = vmax.max(vc);
            }
        }
        if all_iso && has_full_circle && vmin.is_finite() && vmax.is_finite() && vmax > vmin {
            Ok(Some(((0.0, TAU), (vmin, vmax))))
        } else {
            Ok(None)
        }
    }

    fn sample_loop_uv_polygon(
        &self,
        face: &Face,
        ces: &[CoEdgeId],
    ) -> Result<Vec<[f64; 2]>, BrepError> {
        let mut pts = Vec::new();
        let mut prev_u: Option<f64> = None;
        for &ce_id in ces {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            let (t0, t1) = e.t_range;
            let n_sub = match (&ce.pcurve, &e.curve) {
                (Some(Curve2d::Line { .. }), _) | (None, Curve::Line { .. }) => 1usize,
                _ => 1024usize,
            };
            for k in 0..n_sub {
                let frac = (k as f64) / (n_sub as f64);
                let t = if ce.sense {
                    t0 + frac * (t1 - t0)
                } else {
                    t1 - frac * (t1 - t0)
                };
                let mut uv = match &ce.pcurve {
                    Some(pc) => pc.eval(t)?,
                    None => {
                        let p3 = e.curve.try_eval(t)?;
                        let (u, v) = face.surface.uv_project(p3)?;
                        [u, v]
                    }
                };
                if ce.pcurve.is_none()
                    && !matches!(face.surface, Surface::Plane { .. } | Surface::Nurbs(_))
                    && let Some(pu) = prev_u
                {
                    while uv[0] - pu > PI {
                        uv[0] -= TAU;
                    }
                    while uv[0] - pu < -PI {
                        uv[0] += TAU;
                    }
                }
                prev_u = Some(uv[0]);
                pts.push(uv);
            }
        }
        Ok(pts)
    }

    pub(crate) fn planar_loop_signed_area(
        &self,
        face: &Face,
        ces: &[CoEdgeId],
        face_normal: [f64; 3],
    ) -> Result<f64, BrepError> {
        if ces.len() == 1 {
            let ce = self
                .coedges
                .get(ces[0])
                .ok_or_else(|| BrepError::InvalidEntityId("missing coedge".to_string()))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId("missing edge".to_string()))?;
            match &e.curve {
                Curve::Circle { axis, radius, .. } => {
                    let sign = if (dot3(*axis, face_normal) > 0.0) == ce.sense {
                        1.0
                    } else {
                        -1.0
                    };
                    return Ok(sign * PI * radius * radius);
                }
                Curve::Ellipse {
                    axis,
                    major_radius,
                    minor_radius,
                    ..
                } => {
                    let sign = if (dot3(*axis, face_normal) > 0.0) == ce.sense {
                        1.0
                    } else {
                        -1.0
                    };
                    return Ok(sign * PI * major_radius * minor_radius);
                }
                Curve::Line { .. } => {
                    return Err(BrepError::DegenerateTopology(
                        "single-edge line loop".to_string(),
                    ));
                }
                Curve::Nurbs(_) => {}
            }
        }

        let mut all_lines = true;
        for &ce_id in ces {
            let ce = self
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let e = self
                .edges
                .get(ce.edge)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
            if !matches!(e.curve, Curve::Line { .. }) {
                all_lines = false;
                break;
            }
        }

        if !all_lines {
            return self.planar_loop_green_gl(face, ces);
        }

        let mut pts = Vec::with_capacity(ces.len());
        let mut all_exact = true;
        let mut exact_pts: Vec<&[ExactRational; 3]> = Vec::with_capacity(ces.len());
        for &ce_id in ces {
            let (v0, _) = self.coedge_vertices(ce_id)?;
            let vtx = self
                .vertices
                .get(v0)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {v0:?}")))?;
            pts.push(vtx.point);
            if all_exact {
                if let Some(ex) = &vtx.exact {
                    exact_pts.push(ex);
                } else {
                    all_exact = false;
                }
            }
        }

        if all_exact && exact_pts.len() >= 3 {
            let o = exact_pts[0];
            let mut sum = [
                ExactRational::zero(),
                ExactRational::zero(),
                ExactRational::zero(),
            ];
            for i in 1..(exact_pts.len() - 1) {
                let a = sub3_rat(exact_pts[i], o);
                let b = sub3_rat(exact_pts[i + 1], o);
                let c = cross3_rat(&a, &b);
                sum[0] = &sum[0] + &c[0];
                sum[1] = &sum[1] + &c[1];
                sum[2] = &sum[2] + &c[2];
            }
            if sum[0].is_zero() && sum[1].is_zero() && sum[2].is_zero() {
                return Ok(0.0);
            }
            let half = ExactRational::new(
                cadr_predicates::ExactInt::one(),
                cadr_predicates::ExactInt::from_i64(2),
            )?;
            let area_vec = [
                (&sum[0] * &half).to_f64_nearest(),
                (&sum[1] * &half).to_f64_nearest(),
                (&sum[2] * &half).to_f64_nearest(),
            ];
            let proj = dot3(area_vec, face_normal);
            if proj != 0.0 {
                return Ok(proj);
            }
        }

        let Some(&origin_pt) = pts.first() else {
            return Ok(0.0);
        };
        if pts.len() < 3 {
            return Ok(0.0);
        }
        let mut area_vec = [0.0, 0.0, 0.0];
        for i in 1..(pts.len() - 1) {
            let a = sub3(pts[i], origin_pt);
            let b = sub3(pts[i + 1], origin_pt);
            area_vec = add3(area_vec, scale3(cross3(a, b), 0.5));
        }
        Ok(dot3(area_vec, face_normal))
    }

    fn planar_loop_green_gl(&self, face: &Face, ces: &[CoEdgeId]) -> Result<f64, BrepError> {
        let Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } = face.surface
        else {
            return Err(BrepError::UnsupportedSurface(
                "planar_loop_green_gl requires a Plane surface".to_string(),
            ));
        };
        let (nodes, weights) = gauss_legendre_16();
        let mut sum_uv = 0.0_f64;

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
            let (t0, t1) = e.t_range;
            match (&ce.pcurve, &e.curve) {
                (Some(Curve2d::Nurbs(nc)), _) => {
                    push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                }
                (None, Curve::Nurbs(nc)) => {
                    push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                }
                _ => push_uniform_panels(t0, t1, FRAC_PI_2, &mut panels),
            }
            let dir_sign = if ce.sense { 1.0 } else { -1.0 };
            for &(ta, tb) in &panels {
                let ht = 0.5 * (tb - ta);
                let ct = 0.5 * (ta + tb);
                for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
                    let t = ct + ht * xt;
                    let w_t = ht * wt;
                    let (uv, duv) = match &ce.pcurve {
                        Some(pc) => (pc.eval(t)?, pc.eval_derivative(t)?),
                        None => {
                            let p3 = e.curve.try_eval(t)?;
                            let d3 = e.curve.try_derivative(t)?;
                            let rel = sub3(p3, origin);
                            (
                                [dot3(rel, u_axis), dot3(rel, v_axis)],
                                [dot3(d3, u_axis), dot3(d3, v_axis)],
                            )
                        }
                    };
                    sum_uv += dir_sign * w_t * 0.5 * (uv[0] * duv[1] - uv[1] * duv[0]);
                }
            }
        }
        let face_sign = if face.sense { 1.0 } else { -1.0 };
        Ok(face_sign * sum_uv)
    }

    fn planar_face_centroid(
        &self,
        face: &Face,
        outer_ces: &[CoEdgeId],
        inner_ces_list: &[Vec<CoEdgeId>],
    ) -> Result<Option<[f64; 3]>, BrepError> {
        let Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } = face.surface
        else {
            return Ok(None);
        };
        let Some(&first_ce) = outer_ces.first() else {
            return Ok(None);
        };
        let (v_ref, _) = self.coedge_vertices(first_ce)?;
        let rel_ref = sub3(self.vertex_point(v_ref)?, origin);
        let ref_uv = [dot3(rel_ref, u_axis), dot3(rel_ref, v_axis)];

        let (nodes, weights) = gauss_legendre_16();
        let mut panels = Vec::new();
        let mut signed_area2 = 0.0_f64;
        let mut moment_u = 0.0_f64;
        let mut moment_v = 0.0_f64;

        for ces in std::iter::once(outer_ces).chain(inner_ces_list.iter().map(Vec::as_slice)) {
            for &ce_id in ces {
                let ce = self.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let e = self.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                let (t0, t1) = e.t_range;
                match &e.curve {
                    Curve::Nurbs(nc) => {
                        push_knot_panels(t0, t1, nc.knots(), 1e-14, &mut panels);
                    }
                    _ => push_uniform_panels(t0, t1, FRAC_PI_2, &mut panels),
                }
                let dir_sign = if ce.sense { 1.0 } else { -1.0 };
                for &(ta, tb) in &panels {
                    let ht = 0.5 * (tb - ta);
                    let ct = 0.5 * (ta + tb);
                    for (&xt, &wt) in nodes.iter().zip(weights.iter()) {
                        let mut t = ct + ht * xt;
                        if let Curve::Nurbs(nc) = &e.curve {
                            let (d0, d1) = nc.domain();
                            if t >= d0 - 1e-12 && t <= d1 + 1e-12 {
                                t = t.clamp(d0, d1);
                            }
                        }
                        let w_t = ht * wt;
                        let rel = sub3(e.curve.try_eval(t)?, origin);
                        let d3 = e.curve.try_derivative(t)?;
                        let u = dot3(rel, u_axis) - ref_uv[0];
                        let v = dot3(rel, v_axis) - ref_uv[1];
                        let du = dot3(d3, u_axis);
                        let dv = dot3(d3, v_axis);
                        let elem = dir_sign * w_t * (u * dv - v * du);
                        signed_area2 += elem;
                        moment_u += (1.0 / 3.0) * u * elem;
                        moment_v += (1.0 / 3.0) * v * elem;
                    }
                }
            }
        }

        let signed_area = 0.5 * signed_area2;
        if !signed_area.is_finite() || signed_area.abs() <= 1e-14 {
            return Ok(None);
        }
        let cu = ref_uv[0] + moment_u / signed_area;
        let cv = ref_uv[1] + moment_v / signed_area;
        if !cu.is_finite() || !cv.is_finite() {
            return Ok(None);
        }
        Ok(Some(add3(
            origin,
            add3(scale3(u_axis, cu), scale3(v_axis, cv)),
        )))
    }

    /// Computes a geometric [`SurfaceKind`] + normal + centroid + area descriptor of `face_id`.
    pub(crate) fn face_centroid_and_area(
        &self,
        face_id: FaceId,
    ) -> Result<(SurfaceKind, [f64; 3], [f64; 3], f64), BrepError> {
        let face = self
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let outer_ces = self.loop_coedges(face.outer_loop)?;
        let mut inner_ces = Vec::with_capacity(face.inner_loops.len());
        for &lid in &face.inner_loops {
            inner_ces.push(self.loop_coedges(lid)?);
        }
        let (area, _) = self.face_area_and_volume(face, &outer_ces, &inner_ces)?;
        let centroid = if let Some(c) = self.planar_face_centroid(face, &outer_ces, &inner_ces)? {
            c
        } else {
            let mut sum = [0.0, 0.0, 0.0];
            let mut count = 0usize;
            for &ce_id in &outer_ces {
                let (v0, _) = self.coedge_vertices(ce_id)?;
                sum = add3(sum, self.vertex_point(v0)?);
                count += 1;
            }
            if count > 0 {
                scale3(sum, 1.0 / (count as f64))
            } else {
                [0.0, 0.0, 0.0]
            }
        };
        let mut normal = face.face_normal_at(0.0, 0.0);
        if (!normal[0].is_finite() || !normal[1].is_finite() || !normal[2].is_finite())
            && let Surface::Nurbs(ns) = &face.surface
        {
            let (u0, u1) = ns.domain_u();
            let (v0, v1) = ns.domain_v();
            normal = face.face_normal_at(0.5 * (u0 + u1), 0.5 * (v0 + v1));
        }
        Ok((face.surface.kind(), normal, centroid, area))
    }
}

/// Builds a closed sphere solid centered at the origin in a fresh [`BrepModel`].
pub fn make_sphere(radius: f64) -> Result<(BrepModel, SolidId), BrepError> {
    let mut model = BrepModel::new();
    let solid = model.make_sphere(radius)?;
    Ok((model, solid))
}

/// Builds a closed cone solid on `z = 0..height` in a fresh [`BrepModel`].
pub fn make_cone(radius: f64, height: f64) -> Result<(BrepModel, SolidId), BrepError> {
    let mut model = BrepModel::new();
    let solid = model.make_cone(radius, height)?;
    Ok((model, solid))
}

/// Builds a closed torus solid centered at the origin in a fresh [`BrepModel`].
pub fn make_torus(major_radius: f64, minor_radius: f64) -> Result<(BrepModel, SolidId), BrepError> {
    let mut model = BrepModel::new();
    let solid = model.make_torus(major_radius, minor_radius)?;
    Ok((model, solid))
}

pub(crate) fn gauss_legendre_16() -> ([f64; 16], [f64; 16]) {
    const N: usize = 16;
    let mut nodes = [0.0_f64; N];
    let mut weights = [0.0_f64; N];
    let m = N / 2;
    for i in 0..m {
        let mut x = (PI * ((i as f64) + 0.75) / ((N as f64) + 0.5)).cos();
        for _ in 0..16 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for k in 2..=N {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp = (N as f64) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() <= 1e-16 {
                break;
            }
        }
        let mut p0 = 1.0;
        let mut p1 = x;
        for k in 2..=N {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = pk;
        }
        let dp = (N as f64) * (x * p1 - p0) / (x * x - 1.0);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = -x;
        nodes[N - 1 - i] = x;
        weights[i] = w;
        weights[N - 1 - i] = w;
    }
    (nodes, weights)
}

pub(crate) fn push_uniform_panels(a: f64, b: f64, max_step: f64, out: &mut Vec<(f64, f64)>) {
    out.clear();
    let n = (((b - a).abs() / max_step).ceil() as usize).max(1);
    let step = (b - a) / (n as f64);
    for i in 0..n {
        let lo = a + (i as f64) * step;
        let hi = if i + 1 == n {
            b
        } else {
            a + ((i + 1) as f64) * step
        };
        out.push((lo, hi));
    }
}

pub(crate) fn push_knot_panels(a: f64, b: f64, knots: &[f64], eps: f64, out: &mut Vec<(f64, f64)>) {
    out.clear();
    let mut prev = a;
    for &k in knots {
        if k > a + eps && k < b - eps && (k - prev).abs() > eps {
            out.push((prev, k));
            prev = k;
        }
    }
    out.push((prev, b));
}

pub(crate) fn push_surface_u_panels(
    surface: &Surface,
    u_min: f64,
    u_max: f64,
    out: &mut Vec<(f64, f64)>,
) {
    match surface {
        Surface::Nurbs(ns) => push_knot_panels(u_min, u_max, ns.knots_u(), 1e-14, out),
        Surface::Plane { .. } => {
            out.clear();
            out.push((u_min, u_max));
        }
        _ => push_uniform_panels(u_min, u_max, FRAC_PI_2, out),
    }
}

fn push_trimmed_u_panels(
    surface: &Surface,
    u_min: f64,
    u_max: f64,
    loops_2d: &[Vec<[f64; 2]>],
    out: &mut Vec<(f64, f64)>,
) {
    push_surface_u_panels(surface, u_min, u_max, out);
    let mut breaks = Vec::with_capacity(out.len() + 16);
    breaks.push(u_min);
    breaks.push(u_max);
    for &(a, b) in out.iter() {
        breaks.push(a);
        breaks.push(b);
    }
    // Split at every polygon vertex where the u-direction reverses or turns sharply (corners and
    // hole extrema) so scanline v-intervals remain smooth across each Gauss-Legendre panel.
    for ring in loops_2d {
        let n = ring.len();
        if n < 3 {
            continue;
        }
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        for i in 0..n {
            let p_prev = ring[(i + n - 1) % n];
            let p_curr = ring[i];
            let p_next = ring[(i + 1) % n];
            r_min = r_min.min(p_curr[0]);
            r_max = r_max.max(p_curr[0]);
            let d0 = [p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]];
            let d1 = [p_next[0] - p_curr[0], p_next[1] - p_curr[1]];
            let l0 = d0[0].hypot(d0[1]);
            let l1 = d1[0].hypot(d1[1]);
            let u_reversal = (d0[0] * d1[0]) < 0.0 || d0[0].abs() <= 1e-12 || d1[0].abs() <= 1e-12;
            let corner =
                l0 > 1e-14 && l1 > 1e-14 && (d0[0] * d1[0] + d0[1] * d1[1]) / (l0 * l1) < 0.99;
            if (u_reversal || corner) && p_curr[0] > u_min + 1e-12 && p_curr[0] < u_max - 1e-12 {
                breaks.push(p_curr[0]);
            }
        }
        if r_min > u_min + 1e-12 && r_min < u_max - 1e-12 {
            breaks.push(r_min);
        }
        if r_max > u_min + 1e-12 && r_max < u_max - 1e-12 {
            breaks.push(r_max);
        }
    }
    breaks.sort_by(f64::total_cmp);
    out.clear();
    let mut prev = u_min;
    for b in breaks {
        if b > prev + 1e-9 && b <= u_max {
            out.push((prev, b));
            prev = b;
        }
    }
    if u_max > prev + 1e-12 {
        out.push((prev, u_max));
    }
    if out.is_empty() {
        out.push((u_min, u_max));
    }
}

pub(crate) fn push_surface_v_panels(
    surface: &Surface,
    v_min: f64,
    v_max: f64,
    out: &mut Vec<(f64, f64)>,
) {
    match surface {
        Surface::Nurbs(ns) => push_knot_panels(v_min, v_max, ns.knots_v(), 1e-14, out),
        Surface::Plane { .. } | Surface::Cylinder { .. } | Surface::Cone { .. } => {
            out.clear();
            out.push((v_min, v_max));
        }
        Surface::Sphere { .. } | Surface::Torus { .. } => {
            push_uniform_panels(v_min, v_max, FRAC_PI_2, out);
        }
    }
}

pub(crate) fn sub3_rat(a: &[ExactRational; 3], b: &[ExactRational; 3]) -> [ExactRational; 3] {
    [&a[0] - &b[0], &a[1] - &b[1], &a[2] - &b[2]]
}

pub(crate) fn cross3_rat(a: &[ExactRational; 3], b: &[ExactRational; 3]) -> [ExactRational; 3] {
    [
        &(&a[1] * &b[2]) - &(&a[2] * &b[1]),
        &(&a[2] * &b[0]) - &(&a[0] * &b[2]),
        &(&a[0] * &b[1]) - &(&a[1] * &b[0]),
    ]
}

pub(crate) fn signed_twice_area_2d_exact(pts: &[[ExactRational; 2]]) -> ExactRational {
    let n = pts.len();
    let mut sum = ExactRational::zero();
    for i in 0..n {
        let a = &pts[i];
        let b = &pts[(i + 1) % n];
        let term = &(&a[0] * &b[1]) - &(&a[1] * &b[0]);
        sum = &sum + &term;
    }
    sum
}

pub(crate) fn orient2d_rat(
    a: &[ExactRational; 2],
    b: &[ExactRational; 2],
    c: &[ExactRational; 2],
) -> i8 {
    let abx = &b[0] - &a[0];
    let aby = &b[1] - &a[1];
    let acx = &c[0] - &a[0];
    let acy = &c[1] - &a[1];
    let det = &(&abx * &acy) - &(&aby * &acx);
    det.signum()
}

pub(crate) fn in_bbox_2d_rat(
    p: &[ExactRational; 2],
    a: &[ExactRational; 2],
    b: &[ExactRational; 2],
) -> bool {
    let (min_x, max_x) = if a[0] <= b[0] {
        (&a[0], &b[0])
    } else {
        (&b[0], &a[0])
    };
    let (min_y, max_y) = if a[1] <= b[1] {
        (&a[1], &b[1])
    } else {
        (&b[1], &a[1])
    };
    &p[0] >= min_x && &p[0] <= max_x && &p[1] >= min_y && &p[1] <= max_y
}

fn segments_intersect_2d_exact(
    a: &[ExactRational; 2],
    b: &[ExactRational; 2],
    c: &[ExactRational; 2],
    d: &[ExactRational; 2],
) -> bool {
    let o1 = orient2d_rat(a, b, c);
    let o2 = orient2d_rat(a, b, d);
    let o3 = orient2d_rat(c, d, a);
    let o4 = orient2d_rat(c, d, b);

    if o1 != 0 && o2 != 0 && o1 != o2 && o3 != 0 && o4 != 0 && o3 != o4 {
        return true;
    }
    (o1 == 0 && in_bbox_2d_rat(c, a, b))
        || (o2 == 0 && in_bbox_2d_rat(d, a, b))
        || (o3 == 0 && in_bbox_2d_rat(a, c, d))
        || (o4 == 0 && in_bbox_2d_rat(b, c, d))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use cadr_nurbs::{NurbsCurve, NurbsSurface};

    use super::{
        BrepModel, CoEdge, Edge, Face, Loop, Shell, Solid, gauss_legendre_16, make_cone,
        make_sphere, make_torus,
    };
    use crate::arena::{LoopId, ShellId};
    use crate::error::BrepError;
    use crate::surface::{Curve, Curve2d, Surface, norm3, sub3};

    #[test]
    fn make_box_satisfies_euler_and_integral_properties() -> Result<(), BrepError> {
        let mut model = BrepModel::new();
        let solid = model.make_box([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.vertices, 8);
        assert_eq!(report.edges, 12);
        assert_eq!(report.faces, 6);
        assert_eq!(report.inner_loops, 0);
        assert_eq!(report.shells, 1);
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert!((report.volume - 24.0).abs() < 1e-12);
        assert!((report.surface_area - 52.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn make_extruded_prism_concave_l_shape_reversed_winding() -> Result<(), BrepError> {
        // Concave L-shape given in clockwise order so exact 2D signed area reverses it cleanly.
        let cw_l = [
            [0.0, 0.0],
            [0.0, 3.0],
            [1.0, 3.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [2.0, 0.0],
        ];
        let mut model = BrepModel::new();
        let solid = model.make_extruded_prism(&cw_l, 5.0)?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.vertices, 12);
        assert_eq!(report.edges, 18);
        assert_eq!(report.faces, 8);
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        // L-shape area: 1*3 + 1*1 = 4, volume = 4 * 5 = 20, surface area = 2*4 + perimeter(10)*5 = 58.
        assert!((report.volume - 20.0).abs() < 1e-12);
        assert!((report.surface_area - 58.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn make_cylinder_analytic_volume_and_area() -> Result<(), BrepError> {
        let r = 2.5_f64;
        let h = 4.0_f64;
        let mut model = BrepModel::new();
        let solid = model.make_cylinder([1.0, -1.0, 2.0], [1.0, 1.0, 1.0], r, h)?;
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.vertices, 2);
        assert_eq!(report.edges, 3);
        assert_eq!(report.faces, 3);
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        let expected_vol = PI * r * r * h;
        let expected_area = 2.0 * PI * r * (r + h);
        assert!((report.volume - expected_vol).abs() < 1e-11);
        assert!((report.surface_area - expected_area).abs() < 1e-11);
        Ok(())
    }

    #[test]
    fn split_edge_preserves_manifold_euler_and_detects_radial_degree_three() -> Result<(), BrepError>
    {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let Some((edge_id, _)) = model.edges.iter().next() else {
            return Err(BrepError::DegenerateTopology("missing edge".to_string()));
        };
        let p0 = model.vertex_point(
            model
                .edges
                .get(edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?
                .start,
        )?;
        let p1 = model.vertex_point(
            model
                .edges
                .get(edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?
                .end,
        )?;
        let mid = [
            0.5 * (p0[0] + p1[0]),
            0.5 * (p0[1] + p1[1]),
            0.5 * (p0[2] + p1[2]),
        ];
        let (_, e1, e2) = model.split_edge(edge_id, mid)?;
        assert_eq!(model.edge_coedges(e1)?.len(), 2);
        assert_eq!(model.edge_coedges(e2)?.len(), 2);
        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.vertices, 9);
        assert_eq!(report.edges, 13);
        assert_eq!(report.faces, 6);
        assert_eq!(report.euler_characteristic, 2);
        assert!((report.volume - 8.0).abs() < 1e-12);

        // Attach a third coedge to e1 to form a non-manifold cellular radial degree-3 junction.
        let shell_id = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?
            .outer_shell;
        let dummy_v = model.add_vertex([0.5, 0.5, 0.5])?;
        let e_extra = model.edges.insert(Edge {
            start: dummy_v,
            end: dummy_v,
            curve: Curve::line([0.5, 0.5, 0.5], [1.0, 0.0, 0.0])?,
            t_range: (0.0, 1.0),
            radial_head: None,
        });
        let dummy_face = model.faces.insert(Face {
            shell: shell_id,
            surface: Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            exact_plane: None,
            outer_loop: crate::arena::LoopId::new(0, 0),
            inner_loops: Vec::new(),
            sense: true,
        });
        let dummy_loop = model.loops.insert(Loop {
            face: dummy_face,
            coedge: crate::arena::CoEdgeId::new(0, 0),
            is_outer: true,
        });
        let ce3 = model.coedges.insert(CoEdge {
            edge: e_extra,
            face_loop: dummy_loop,
            sense: true,
            pcurve: None,
            next: crate::arena::CoEdgeId::new(0, 0),
            prev: crate::arena::CoEdgeId::new(0, 0),
            radial_next: crate::arena::CoEdgeId::new(0, 0),
            radial_prev: crate::arena::CoEdgeId::new(0, 0),
        });
        model.link_radial(e1, ce3)?;
        assert_eq!(model.edge_coedges(e1)?.len(), 3);
        assert!(matches!(
            model.check_manifold_and_euler(solid),
            Err(BrepError::NonManifoldEdge(_))
        ));
        Ok(())
    }

    fn verify_pcurves_match_3d_edges(
        model: &BrepModel,
        solid: crate::arena::SolidId,
    ) -> Result<(), BrepError> {
        let sol = model
            .solids
            .get(solid)
            .ok_or_else(|| BrepError::InvalidEntityId("solid".to_string()))?;
        let sh = model
            .shells
            .get(sol.outer_shell)
            .ok_or_else(|| BrepError::InvalidEntityId("shell".to_string()))?;
        for &fid in &sh.faces {
            let face = model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId("face".to_string()))?;
            for ce_id in model.loop_coedges(face.outer_loop)? {
                let ce = model
                    .coedges
                    .get(ce_id)
                    .ok_or_else(|| BrepError::InvalidEntityId("coedge".to_string()))?;
                let edge = model
                    .edges
                    .get(ce.edge)
                    .ok_or_else(|| BrepError::InvalidEntityId("edge".to_string()))?;
                if let Some(pc) = &ce.pcurve {
                    for k in 0..=8 {
                        let t =
                            edge.t_range.0 + (edge.t_range.1 - edge.t_range.0) * ((k as f64) / 8.0);
                        let uv = pc.eval(t)?;
                        let p_surf = face.surface.try_eval(uv[0], uv[1])?;
                        let p_edge = edge.curve.try_eval(t)?;
                        assert!(
                            norm3(sub3(p_surf, p_edge)) < 1e-12,
                            "pcurve mismatch at t={t}: surf={p_surf:?}, edge={p_edge:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gauss_legendre_16_integrates_polynomials_to_degree_31() {
        let (nodes, weights) = gauss_legendre_16();
        let mut sum_w = 0.0;
        for &w in &weights {
            sum_w += w;
        }
        assert!((sum_w - 2.0).abs() < 1e-15);
        for deg in (0..=30).step_by(2) {
            let mut sum = 0.0;
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                sum += w * x.powi(deg);
            }
            let exact = 2.0 / ((deg + 1) as f64);
            assert!((sum - exact).abs() < 1e-14);
        }
    }

    #[test]
    fn make_sphere_cone_torus_euler_pcurves_and_integral_properties() -> Result<(), BrepError> {
        let r_sph = 2.75_f64;
        let (sph_model, sph_solid) = make_sphere(r_sph)?;
        let sph_rep = sph_model.check_manifold_and_euler(sph_solid)?;
        assert_eq!(sph_rep.vertices, 2);
        assert_eq!(sph_rep.edges, 1);
        assert_eq!(sph_rep.faces, 1);
        assert_eq!(sph_rep.euler_characteristic, 2);
        assert_eq!(sph_rep.genus, 0);
        let expected_sph_area = 4.0 * PI * r_sph * r_sph;
        let expected_sph_vol = (4.0 / 3.0) * PI * r_sph.powi(3);
        assert!((sph_rep.surface_area - expected_sph_area).abs() < 1e-10);
        assert!((sph_rep.volume - expected_sph_vol).abs() < 1e-10);
        verify_pcurves_match_3d_edges(&sph_model, sph_solid)?;

        let r_cone = 2.25_f64;
        let h_cone = 5.5_f64;
        let (cone_model, cone_solid) = make_cone(r_cone, h_cone)?;
        let cone_rep = cone_model.check_manifold_and_euler(cone_solid)?;
        assert_eq!(cone_rep.vertices, 2);
        assert_eq!(cone_rep.edges, 2);
        assert_eq!(cone_rep.faces, 2);
        assert_eq!(cone_rep.euler_characteristic, 2);
        assert_eq!(cone_rep.genus, 0);
        let expected_cone_area = PI * r_cone * (r_cone + r_cone.hypot(h_cone));
        let expected_cone_vol = (1.0 / 3.0) * PI * r_cone * r_cone * h_cone;
        assert!((cone_rep.surface_area - expected_cone_area).abs() < 1e-10);
        assert!((cone_rep.volume - expected_cone_vol).abs() < 1e-10);
        verify_pcurves_match_3d_edges(&cone_model, cone_solid)?;

        let r_maj = 4.5_f64;
        let r_min = 1.35_f64;
        let (tor_model, tor_solid) = make_torus(r_maj, r_min)?;
        let tor_rep = tor_model.check_manifold_and_euler(tor_solid)?;
        assert_eq!(tor_rep.vertices, 1);
        assert_eq!(tor_rep.edges, 2);
        assert_eq!(tor_rep.faces, 1);
        assert_eq!(tor_rep.euler_characteristic, 0);
        assert_eq!(tor_rep.genus, 1);
        let expected_tor_area = 4.0 * PI * PI * r_maj * r_min;
        let expected_tor_vol = 2.0 * PI * PI * r_maj * r_min * r_min;
        assert!((tor_rep.surface_area - expected_tor_area).abs() < 1e-10);
        assert!((tor_rep.volume - expected_tor_vol).abs() < 1e-10);
        verify_pcurves_match_3d_edges(&tor_model, tor_solid)?;

        assert!(make_sphere(0.0).is_err());
        assert!(make_cone(1.0, -2.0).is_err());
        assert!(make_torus(2.0, 2.5).is_err());
        Ok(())
    }

    #[test]
    fn nurbs_revolved_sphere_solid_passes_manifold_and_quadrature() -> Result<(), BrepError> {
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
        let e_seam = model.edges.insert(Edge {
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

        // Revolved meridian has du x dv pointing inward, so sense = false orients outward.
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

        let rep = model.check_manifold_and_euler(solid_id)?;
        assert_eq!(rep.euler_characteristic, 2);
        assert!((rep.surface_area - 4.0 * PI * r * r).abs() < 1e-10);
        assert!((rep.volume - (4.0 / 3.0) * PI * r.powi(3)).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn public_builders_construct_unit_box_solid() -> Result<(), BrepError> {
        let mut model = BrepModel::new();

        let v000 = model.add_vertex([0.0, 0.0, 0.0])?;
        let v100 = model.add_vertex([1.0, 0.0, 0.0])?;
        let v110 = model.add_vertex([1.0, 1.0, 0.0])?;
        let v010 = model.add_vertex([0.0, 1.0, 0.0])?;
        let v001 = model.add_vertex([0.0, 0.0, 1.0])?;
        let v101 = model.add_vertex([1.0, 0.0, 1.0])?;
        let v111 = model.add_vertex([1.0, 1.0, 1.0])?;
        let v011 = model.add_vertex([0.0, 1.0, 1.0])?;

        let e_b0 = model.add_edge(
            v000,
            v100,
            Curve::line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_b1 = model.add_edge(
            v100,
            v110,
            Curve::line([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_b2 = model.add_edge(
            v110,
            v010,
            Curve::line([1.0, 1.0, 0.0], [-1.0, 0.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_b3 = model.add_edge(
            v010,
            v000,
            Curve::line([0.0, 1.0, 0.0], [0.0, -1.0, 0.0])?,
            (0.0, 1.0),
        );

        let e_t0 = model.add_edge(
            v001,
            v101,
            Curve::line([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_t1 = model.add_edge(
            v101,
            v111,
            Curve::line([1.0, 0.0, 1.0], [0.0, 1.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_t2 = model.add_edge(
            v111,
            v011,
            Curve::line([1.0, 1.0, 1.0], [-1.0, 0.0, 0.0])?,
            (0.0, 1.0),
        );
        let e_t3 = model.add_edge(
            v011,
            v001,
            Curve::line([0.0, 1.0, 1.0], [0.0, -1.0, 0.0])?,
            (0.0, 1.0),
        );

        let e_s0 = model.add_edge(
            v000,
            v001,
            Curve::line([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            (0.0, 1.0),
        );
        let e_s1 = model.add_edge(
            v100,
            v101,
            Curve::line([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])?,
            (0.0, 1.0),
        );
        let e_s2 = model.add_edge(
            v110,
            v111,
            Curve::line([1.0, 1.0, 0.0], [0.0, 0.0, 1.0])?,
            (0.0, 1.0),
        );
        let e_s3 = model.add_edge(
            v010,
            v011,
            Curve::line([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])?,
            (0.0, 1.0),
        );

        let (solid, shell) = model.create_solid_shell();

        model.add_face_with_loops(
            shell,
            Surface::plane([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])?,
            true,
            &[
                (e_b3, false, None),
                (e_b2, false, None),
                (e_b1, false, None),
                (e_b0, false, None),
            ],
            &[],
        )?;
        model.add_face_with_loops(
            shell,
            Surface::plane([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])?,
            true,
            &[
                (e_t0, true, None),
                (e_t1, true, None),
                (e_t2, true, None),
                (e_t3, true, None),
            ],
            &[],
        )?;
        model.add_face_with_loops(
            shell,
            Surface::plane([0.0, 0.0, 0.0], [0.0, -1.0, 0.0])?,
            true,
            &[
                (e_b0, true, None),
                (e_s1, true, None),
                (e_t0, false, None),
                (e_s0, false, None),
            ],
            &[],
        )?;
        model.add_face_with_loops(
            shell,
            Surface::plane([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            true,
            &[
                (e_b1, true, None),
                (e_s2, true, None),
                (e_t1, false, None),
                (e_s1, false, None),
            ],
            &[],
        )?;
        model.add_face_with_loops(
            shell,
            Surface::plane([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])?,
            true,
            &[
                (e_b2, true, None),
                (e_s3, true, None),
                (e_t2, false, None),
                (e_s2, false, None),
            ],
            &[],
        )?;
        model.add_face_with_loops(
            shell,
            Surface::plane([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0])?,
            true,
            &[
                (e_b3, true, None),
                (e_s0, true, None),
                (e_t3, false, None),
                (e_s3, false, None),
            ],
            &[],
        )?;

        let report = model.check_manifold_and_euler(solid)?;
        assert_eq!(report.vertices, 8);
        assert_eq!(report.edges, 12);
        assert_eq!(report.faces, 6);
        assert_eq!(report.euler_characteristic, 2);
        assert!((report.volume - 1.0).abs() < 1e-12);

        let props = model.mass_properties(solid, 1.0)?;
        assert!((props.volume - 1.0).abs() < 1e-12);
        Ok(())
    }
}
