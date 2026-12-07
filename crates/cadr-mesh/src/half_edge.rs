//! Indexed half-edge triangle mesh representation, topological queries, and mesh repair.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr_predicates::{Orientation, orient2d};

use crate::error::MeshError;

pub(crate) const GEOM_EPS: f64 = 1e-12;

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

pub(crate) fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let len = norm3(a);
    if !len.is_finite() || len <= GEOM_EPS {
        return None;
    }
    Some([a[0] / len, a[1] / len, a[2] / len])
}

pub(crate) fn orthonormal_basis(n: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let seed = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(seed, n))?;
    let v = normalize3(cross3(n, u))?;
    Some((u, v))
}

#[inline]
pub(crate) fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    0.5 * norm3(cross3(sub3(b, a), sub3(c, a)))
}

#[inline]
pub(crate) fn tri_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 3]> {
    normalize3(cross3(sub3(b, a), sub3(c, a)))
}

#[inline]
pub(crate) fn canonical_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// A vertex in a [`HalfEdgeMesh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfEdgeVertex {
    /// 3D Cartesian coordinates.
    pub position: [f64; 3],
    /// Index of one outgoing half-edge originating at this vertex, if any.
    pub outgoing: Option<usize>,
}

/// A directed half-edge in a [`HalfEdgeMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfEdge {
    /// Origin vertex index.
    pub origin: usize,
    /// Opposite twin half-edge index, or `None` on a boundary edge or non-manifold edge.
    pub twin: Option<usize>,
    /// Next half-edge index around the owning face.
    pub next: usize,
    /// Previous half-edge index around the owning face.
    pub prev: usize,
    /// Owning triangle face index.
    pub face: usize,
}

/// A triangular face in a [`HalfEdgeMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfEdgeFace {
    /// Index of one boundary half-edge of this triangle.
    pub half_edge: usize,
}

/// Topological and geometric summary for a [`HalfEdgeMesh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshStats {
    /// Number of vertices `V`.
    pub vertices: usize,
    /// Number of distinct undirected edges `E`.
    pub edges: usize,
    /// Number of triangular faces `F`.
    pub faces: usize,
    /// Number of boundary half-edges (undirected edges with degree 1).
    pub boundary_edges: usize,
    /// Number of non-manifold undirected edges (degree > 2 or conflicting orientation).
    pub non_manifold_edges: usize,
    /// Euler characteristic `V - E + F`.
    pub euler_characteristic: isize,
    /// True when every undirected edge has degree 1 or 2 with consistent opposite twins,
    /// and every vertex has a single fan.
    pub is_manifold: bool,
    /// True when manifold and `boundary_edges == 0` with `faces > 0`.
    pub is_watertight: bool,
    /// Signed enclosed volume via the divergence theorem.
    pub signed_volume: f64,
    /// Total triangle surface area.
    pub surface_area: f64,
}

/// Summary of operations performed by [`HalfEdgeMesh::repair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairReport {
    /// Number of duplicate vertices welded.
    pub welded_vertices: usize,
    /// Number of degenerate triangles removed.
    pub removed_degenerate_faces: usize,
    /// Number of triangles flipped to establish coherent outward normals.
    pub flipped_faces: usize,
    /// Number of boundary hole loops filled.
    pub filled_holes: usize,
    /// Number of new triangles inserted while filling holes.
    pub added_triangles: usize,
}

/// Indexed half-edge triangle mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct HalfEdgeMesh {
    vertices: Vec<HalfEdgeVertex>,
    half_edges: Vec<HalfEdge>,
    faces: Vec<HalfEdgeFace>,
    undirected_edge_count: usize,
    boundary_edge_count: usize,
    non_manifold_edge_count: usize,
    non_manifold_vertex_count: usize,
}

impl HalfEdgeMesh {
    /// Constructs a [`HalfEdgeMesh`] from 3D vertex positions and triangle index triples.
    pub fn from_indexed_triangles(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
    ) -> Result<Self, MeshError> {
        for (i, p) in vertices.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(MeshError::InvalidInput(format!(
                    "vertex {i} has non-finite coordinates"
                )));
            }
        }

        let mut he_vertices: Vec<HalfEdgeVertex> = vertices
            .iter()
            .map(|&position| HalfEdgeVertex {
                position,
                outgoing: None,
            })
            .collect();

        let mut half_edges = Vec::with_capacity(triangles.len() * 3);
        let mut faces = Vec::with_capacity(triangles.len());
        let mut undirected_map: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();

        for (fi, &tri) in triangles.iter().enumerate() {
            for &vi in &tri {
                if vi >= vertices.len() {
                    return Err(MeshError::InvalidInput(format!(
                        "triangle {fi} references vertex {vi} out of bounds ({})",
                        vertices.len()
                    )));
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return Err(MeshError::DegenerateGeometry(format!(
                    "triangle {fi} has repeated vertex indices {:?}",
                    tri
                )));
            }

            let base = half_edges.len();
            faces.push(HalfEdgeFace { half_edge: base });

            for k in 0..3 {
                let origin = tri[k];
                let dest = tri[(k + 1) % 3];
                let he_idx = base + k;
                half_edges.push(HalfEdge {
                    origin,
                    twin: None,
                    next: base + (k + 1) % 3,
                    prev: base + (k + 2) % 3,
                    face: fi,
                });
                if he_vertices[origin].outgoing.is_none() {
                    he_vertices[origin].outgoing = Some(he_idx);
                }
                let key = canonical_edge(origin, dest);
                let forward = origin < dest;
                undirected_map
                    .entry(key)
                    .or_default()
                    .push((he_idx, forward));
            }
        }

        let undirected_edge_count = undirected_map.len();
        let mut boundary_edge_count = 0usize;
        let mut non_manifold_edge_count = 0usize;

        for incidents in undirected_map.values() {
            match incidents.as_slice() {
                [_single] => {
                    boundary_edge_count += 1;
                }
                [(he_a, dir_a), (he_b, dir_b)] if dir_a != dir_b => {
                    half_edges[*he_a].twin = Some(*he_b);
                    half_edges[*he_b].twin = Some(*he_a);
                }
                _ => {
                    non_manifold_edge_count += 1;
                }
            }
        }

        // Check vertex manifoldness: each used vertex must have a single face fan.
        let mut incident_faces: Vec<Vec<usize>> = vec![Vec::new(); he_vertices.len()];
        for (fi, &tri) in triangles.iter().enumerate() {
            for &vi in &tri {
                incident_faces[vi].push(fi);
            }
        }

        let mut non_manifold_vertex_count = 0usize;
        for (vi, f_list) in incident_faces.iter().enumerate() {
            if f_list.len() <= 1 {
                continue;
            }
            let face_set: BTreeSet<usize> = f_list.iter().copied().collect();
            // Build local face adjacency around vertex `vi` using manifold twins.
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::new();
            if let Some(&start_f) = f_list.first() {
                visited.insert(start_f);
                queue.push_back(start_f);
            }
            while let Some(f) = queue.pop_front() {
                let h0 = faces[f].half_edge;
                let hes = [h0, half_edges[h0].next, half_edges[h0].prev];
                for he_idx in hes {
                    let he = half_edges[he_idx];
                    let dest = half_edges[he.next].origin;
                    if (he.origin == vi || dest == vi)
                        && let Some(twin) = he.twin
                    {
                        let nf = half_edges[twin].face;
                        if face_set.contains(&nf) && visited.insert(nf) {
                            queue.push_back(nf);
                        }
                    }
                }
            }
            if visited.len() != face_set.len() {
                non_manifold_vertex_count += 1;
            }
        }

        Ok(Self {
            vertices: he_vertices,
            half_edges,
            faces,
            undirected_edge_count,
            boundary_edge_count,
            non_manifold_edge_count,
            non_manifold_vertex_count,
        })
    }

    /// Exports vertex positions and triangle index triples.
    pub fn to_indexed_triangles(&self) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let verts = self.vertices.iter().map(|v| v.position).collect();
        let tris = self
            .faces
            .iter()
            .map(|f| self.face_vertices(f.half_edge))
            .collect();
        (verts, tris)
    }

    /// Returns the three vertex indices of the triangle containing `half_edge`.
    #[inline]
    pub fn face_vertices(&self, half_edge: usize) -> [usize; 3] {
        let h0 = half_edge;
        let h1 = self.half_edges[h0].next;
        let h2 = self.half_edges[h1].next;
        [
            self.half_edges[h0].origin,
            self.half_edges[h1].origin,
            self.half_edges[h2].origin,
        ]
    }

    /// Returns the vertex slice.
    pub fn vertices(&self) -> &[HalfEdgeVertex] {
        &self.vertices
    }

    /// Returns a mutable vertex slice for in-place geometric transforms and fairing.
    pub(crate) fn vertices_mut(&mut self) -> &mut [HalfEdgeVertex] {
        &mut self.vertices
    }

    /// Returns the half-edge slice.
    pub fn half_edges(&self) -> &[HalfEdge] {
        &self.half_edges
    }

    /// Returns the face slice.
    pub fn faces(&self) -> &[HalfEdgeFace] {
        &self.faces
    }

    /// Number of vertices `V`.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of distinct undirected edges `E`.
    pub fn edge_count(&self) -> usize {
        self.undirected_edge_count
    }

    /// Number of triangular faces `F`.
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Number of boundary edges (degree 1).
    pub fn boundary_edge_count(&self) -> usize {
        self.boundary_edge_count
    }

    /// Number of non-manifold edges.
    pub fn non_manifold_edge_count(&self) -> usize {
        self.non_manifold_edge_count
    }

    /// Returns `true` when every edge and vertex is manifold.
    pub fn is_manifold(&self) -> bool {
        self.non_manifold_edge_count == 0 && self.non_manifold_vertex_count == 0
    }

    /// Returns `true` when manifold, non-empty, and all edges are closed (`boundary_edges == 0`).
    pub fn is_watertight(&self) -> bool {
        !self.faces.is_empty() && self.is_manifold() && self.boundary_edge_count == 0
    }

    /// Euler characteristic `V - E + F` computed over referenced vertices, edges, and faces.
    pub fn euler_characteristic(&self) -> isize {
        let used_v = self
            .vertices
            .iter()
            .filter(|v| v.outgoing.is_some())
            .count() as isize;
        let e = self.undirected_edge_count as isize;
        let f = self.faces.len() as isize;
        used_v - e + f
    }

    /// Signed volume enclosed by the mesh via the divergence theorem.
    pub fn signed_volume(&self) -> f64 {
        let mut sum = 0.0_f64;
        for f in &self.faces {
            let [i0, i1, i2] = self.face_vertices(f.half_edge);
            let p0 = self.vertices[i0].position;
            let p1 = self.vertices[i1].position;
            let p2 = self.vertices[i2].position;
            sum += dot3(p0, cross3(p1, p2));
        }
        sum / 6.0
    }

    /// Total surface area of all triangles.
    pub fn surface_area(&self) -> f64 {
        let mut area = 0.0_f64;
        for f in &self.faces {
            let [i0, i1, i2] = self.face_vertices(f.half_edge);
            area += tri_area(
                self.vertices[i0].position,
                self.vertices[i1].position,
                self.vertices[i2].position,
            );
        }
        area
    }

    /// Computes full topological and geometric statistics.
    pub fn stats(&self) -> MeshStats {
        MeshStats {
            vertices: self.vertex_count(),
            edges: self.edge_count(),
            faces: self.face_count(),
            boundary_edges: self.boundary_edge_count,
            non_manifold_edges: self.non_manifold_edge_count,
            euler_characteristic: self.euler_characteristic(),
            is_manifold: self.is_manifold(),
            is_watertight: self.is_watertight(),
            signed_volume: self.signed_volume(),
            surface_area: self.surface_area(),
        }
    }

    /// Welds vertices within Euclidean distance `tol` and drops triangles that collapse.
    ///
    /// Returns the welded mesh and the count of removed duplicate vertices.
    pub fn weld_vertices(&self, tol: f64) -> Result<(Self, usize), MeshError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(MeshError::InvalidInput(format!(
                "weld tolerance must be finite and non-negative, got {tol}"
            )));
        }
        let cell_size = tol.max(1e-12);
        let tol_sq = tol * tol;

        let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
        let mut new_verts: Vec<[f64; 3]> = Vec::new();
        let mut remap = vec![0usize; self.vertices.len()];
        let mut welded = 0usize;

        for (vi, v) in self.vertices.iter().enumerate() {
            let p = v.position;
            let gx = (p[0] / cell_size).floor() as i64;
            let gy = (p[1] / cell_size).floor() as i64;
            let gz = (p[2] / cell_size).floor() as i64;

            let mut found: Option<usize> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &cand in bucket {
                                if norm_sq3(sub3(new_verts[cand], p)) <= tol_sq {
                                    found = Some(cand);
                                    break;
                                }
                            }
                        }
                        if found.is_some() {
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }

            if let Some(target) = found {
                remap[vi] = target;
                welded += 1;
            } else {
                let new_id = new_verts.len();
                new_verts.push(p);
                grid.entry((gx, gy, gz)).or_default().push(new_id);
                remap[vi] = new_id;
            }
        }

        let mut new_tris = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            let [i0, i1, i2] = self.face_vertices(f.half_edge);
            let t = [remap[i0], remap[i1], remap[i2]];
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                new_tris.push(t);
            }
        }

        let (compact_v, compact_t) = compact_mesh(&new_verts, &new_tris);
        let mesh = Self::from_indexed_triangles(&compact_v, &compact_t)?;
        Ok((mesh, welded))
    }

    /// Removes triangles whose area is at most `area_tol` and compacts unreferenced vertices.
    pub fn remove_degenerate_triangles(&self, area_tol: f64) -> Result<(Self, usize), MeshError> {
        if !area_tol.is_finite() || area_tol < 0.0 {
            return Err(MeshError::InvalidInput(format!(
                "area tolerance must be finite and non-negative, got {area_tol}"
            )));
        }
        let (verts, tris) = self.to_indexed_triangles();
        let mut kept = Vec::with_capacity(tris.len());
        let mut removed = 0usize;
        for tri in tris {
            let area = tri_area(verts[tri[0]], verts[tri[1]], verts[tri[2]]);
            if area > area_tol {
                kept.push(tri);
            } else {
                removed += 1;
            }
        }
        let (compact_v, compact_t) = compact_mesh(&verts, &kept);
        let mesh = Self::from_indexed_triangles(&compact_v, &compact_t)?;
        Ok((mesh, removed))
    }

    /// Consistently orients every edge-connected component and ensures closed components
    /// have positive signed volume (outward normals).
    pub fn orient_consistently_outward(&self) -> Result<(Self, usize), MeshError> {
        let (verts, mut tris) = self.to_indexed_triangles();
        let n_faces = tris.len();
        if n_faces == 0 {
            return Ok((self.clone(), 0));
        }

        // Build undirected edge -> incident (face_idx, forward_dir) map.
        let mut edge_faces: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();
        for (fi, &tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                edge_faces
                    .entry(canonical_edge(u, v))
                    .or_default()
                    .push((fi, u < v));
            }
        }

        // Build face adjacency list for manifold (degree-2) edges.
        let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n_faces];
        for incidents in edge_faces.values() {
            if let [(f0, d0), (f1, d1)] = incidents.as_slice() {
                // Opposite half-edge directions mean consistent orientation; same direction means flip needed.
                let same_dir = d0 == d1;
                adj[*f0].push((*f1, same_dir));
                adj[*f1].push((*f0, same_dir));
            }
        }

        let mut visited = vec![false; n_faces];
        let mut flipped = vec![false; n_faces];

        for start in 0..n_faces {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut queue = VecDeque::new();
            visited[start] = true;
            queue.push_back(start);

            while let Some(f) = queue.pop_front() {
                comp.push(f);
                for &(nf, needs_flip_rel) in &adj[f] {
                    if !visited[nf] {
                        visited[nf] = true;
                        flipped[nf] = flipped[f] ^ needs_flip_rel;
                        queue.push_back(nf);
                    }
                }
            }

            // Apply flips within this component.
            for &f in &comp {
                if flipped[f] {
                    tris[f].swap(1, 2);
                }
            }

            // Check if component is closed; if so, ensure positive signed volume.
            let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
            let mut is_closed = true;
            for &f in &comp {
                let tri = tris[f];
                for k in 0..3 {
                    let key = canonical_edge(tri[k], tri[(k + 1) % 3]);
                    let deg = edge_faces.get(&key).map_or(0, |v| {
                        v.iter().filter(|(fi, _)| comp_set.contains(fi)).count()
                    });
                    if deg != 2 {
                        is_closed = false;
                        break;
                    }
                }
                if !is_closed {
                    break;
                }
            }

            if is_closed {
                let mut vol6 = 0.0_f64;
                for &f in &comp {
                    let [i0, i1, i2] = tris[f];
                    vol6 += dot3(verts[i0], cross3(verts[i1], verts[i2]));
                }
                if vol6 < 0.0 {
                    for &f in &comp {
                        tris[f].swap(1, 2);
                        flipped[f] = !flipped[f];
                    }
                }
            }
        }

        let flipped_count = flipped.iter().filter(|&&b| b).count();
        let mesh = Self::from_indexed_triangles(&verts, &tris)?;
        Ok((mesh, flipped_count))
    }

    /// Extracts all closed boundary vertex loops (ordered along boundary half-edges).
    pub fn boundary_loops(&self) -> Vec<Vec<usize>> {
        let mut next_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (he_idx, he) in self.half_edges.iter().enumerate() {
            if he.twin.is_none() {
                let dest = self.half_edges[he.next].origin;
                next_map.entry(he.origin).or_default().push(dest);
                let _ = he_idx;
            }
        }

        let mut used_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut loops = Vec::new();

        for (&start, dests) in &next_map {
            for &first_next in dests {
                if !used_edges.insert((start, first_next)) {
                    continue;
                }
                let mut ring = vec![start];
                let mut curr = first_next;
                while curr != start {
                    ring.push(curr);
                    let next_opt = next_map.get(&curr).and_then(|cands| {
                        cands
                            .iter()
                            .copied()
                            .find(|&n| !used_edges.contains(&(curr, n)))
                    });
                    let Some(nxt) = next_opt else {
                        break;
                    };
                    used_edges.insert((curr, nxt));
                    curr = nxt;
                }
                if curr == start && ring.len() >= 3 {
                    loops.push(ring);
                }
            }
        }

        loops
    }

    /// Fills all closed boundary holes using projected 2D ear-clipping triangulation.
    ///
    /// Returns `(filled_mesh, filled_hole_count, added_triangle_count)`.
    pub fn fill_holes(&self) -> Result<(Self, usize, usize), MeshError> {
        let loops = self.boundary_loops();
        if loops.is_empty() {
            return Ok((self.clone(), 0, 0));
        }

        let (verts, mut tris) = self.to_indexed_triangles();
        let mut filled_holes = 0usize;
        let mut added_triangles = 0usize;

        for b_loop in loops {
            // Boundary half-edges run `u -> v` on existing faces; the hole cap must run in reverse
            // so its edges are opposite twins of the boundary half-edges.
            let mut rev_loop = b_loop;
            rev_loop.reverse();

            let cap_tris = ear_clip_3d_loop(&verts, &rev_loop)?;
            if !cap_tris.is_empty() {
                filled_holes += 1;
                added_triangles += cap_tris.len();
                tris.extend(cap_tris);
            }
        }

        let mesh = Self::from_indexed_triangles(&verts, &tris)?;
        Ok((mesh, filled_holes, added_triangles))
    }

    /// Runs the full mesh repair pipeline: vertex welding, degenerate triangle removal,
    /// consistent orientation, hole filling, and outward normal verification.
    pub fn repair(&self, weld_tol: f64) -> Result<(Self, RepairReport), MeshError> {
        let (welded_mesh, welded_vertices) = self.weld_vertices(weld_tol)?;
        let (clean_mesh, removed_degenerate_faces) =
            welded_mesh.remove_degenerate_triangles(GEOM_EPS)?;
        let (oriented_mesh, flips_1) = clean_mesh.orient_consistently_outward()?;
        let (filled_mesh, filled_holes, added_triangles) = oriented_mesh.fill_holes()?;
        let (final_mesh, flips_2) = filled_mesh.orient_consistently_outward()?;

        Ok((
            final_mesh,
            RepairReport {
                welded_vertices,
                removed_degenerate_faces,
                flipped_faces: flips_1 + flips_2,
                filled_holes,
                added_triangles,
            },
        ))
    }

    /// Builds a watertight axis-aligned box triangle mesh (8 vertices, 12 triangles).
    pub fn box_mesh(origin: [f64; 3], size: [f64; 3]) -> Result<Self, MeshError> {
        if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
            return Err(MeshError::InvalidInput(
                "box size components must be strictly positive".to_string(),
            ));
        }
        let [x0, y0, z0] = origin;
        let x1 = x0 + size[0];
        let y1 = y0 + size[1];
        let z1 = z0 + size[2];
        let verts = [
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward-facing CCW triangles.
        let tris = [
            // -Z
            [0, 2, 1],
            [0, 3, 2],
            // +Z
            [4, 5, 6],
            [4, 6, 7],
            // -Y
            [0, 1, 5],
            [0, 5, 4],
            // +Y
            [3, 7, 6],
            [3, 6, 2],
            // -X
            [0, 4, 7],
            [0, 7, 3],
            // +X
            [1, 2, 6],
            [1, 6, 5],
        ];
        Self::from_indexed_triangles(&verts, &tris)
    }

    /// Builds a watertight geodesic sphere by subdividing a regular octahedron (`8 * 4^subdivisions`
    /// triangles; `subdivisions = 3` yields 512 triangles).
    pub fn octasphere_mesh(
        center: [f64; 3],
        radius: f64,
        subdivisions: usize,
    ) -> Result<Self, MeshError> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(MeshError::InvalidInput(
                "sphere radius must be finite and positive".to_string(),
            ));
        }
        let verts = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let tris = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        subdivide_unit_sphere(verts, tris, center, radius, subdivisions)
    }

    /// Builds a watertight icosphere by subdividing a regular icosahedron (`20 * 4^subdivisions`
    /// triangles).
    pub fn icosphere_mesh(
        center: [f64; 3],
        radius: f64,
        subdivisions: usize,
    ) -> Result<Self, MeshError> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(MeshError::InvalidInput(
                "sphere radius must be finite and positive".to_string(),
            ));
        }
        let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
        let raw = [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ];
        let verts: Vec<[f64; 3]> = raw
            .iter()
            .map(|&p| {
                let len = norm3(p);
                [p[0] / len, p[1] / len, p[2] / len]
            })
            .collect();
        let tris = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        subdivide_unit_sphere(verts, tris, center, radius, subdivisions)
    }
}

fn subdivide_unit_sphere(
    mut verts: Vec<[f64; 3]>,
    mut tris: Vec<[usize; 3]>,
    center: [f64; 3],
    radius: f64,
    subdivisions: usize,
) -> Result<HalfEdgeMesh, MeshError> {
    for _ in 0..subdivisions {
        let mut midpoint_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);

        let mut get_mid = |u: usize, v: usize, verts: &mut Vec<[f64; 3]>| -> usize {
            let key = canonical_edge(u, v);
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let mid = add3(verts[u], verts[v]);
            let len = norm3(mid);
            let unit = [mid[0] / len, mid[1] / len, mid[2] / len];
            let idx = verts.len();
            verts.push(unit);
            midpoint_cache.insert(key, idx);
            idx
        };

        for &[a, b, c] in &tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    for v in &mut verts {
        *v = add3(center, scale3(*v, radius));
    }

    HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
}

pub(crate) fn compact_mesh(
    verts: &[[f64; 3]],
    tris: &[[usize; 3]],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_verts = Vec::new();
    let mut out_tris = Vec::with_capacity(tris.len());

    for &t in tris {
        let mut mapped = [0usize; 3];
        for (k, &vi) in t.iter().enumerate() {
            let next_id = out_verts.len();
            let id = *remap.entry(vi).or_insert_with(|| {
                out_verts.push(verts[vi]);
                next_id
            });
            mapped[k] = id;
        }
        out_tris.push(mapped);
    }

    (out_verts, out_tris)
}

/// Computes Newell's polygon normal for a 3D vertex ring.
fn newell_normal(verts: &[[f64; 3]], ring: &[usize]) -> Option<[f64; 3]> {
    let n = ring.len();
    if n < 3 {
        return None;
    }
    let mut acc = [0.0_f64; 3];
    for i in 0..n {
        let p = verts[ring[i]];
        let q = verts[ring[(i + 1) % n]];
        acc[0] += (p[1] - q[1]) * (p[2] + q[2]);
        acc[1] += (p[2] - q[2]) * (p[0] + q[0]);
        acc[2] += (p[0] - q[0]) * (p[1] + q[1]);
    }
    normalize3(acc)
}

/// Triangulates a simple 3D closed polygon ring using projected 2D ear-clipping.
pub(crate) fn ear_clip_3d_loop(
    verts: &[[f64; 3]],
    ring: &[usize],
) -> Result<Vec<[usize; 3]>, MeshError> {
    if ring.len() < 3 {
        return Ok(Vec::new());
    }
    if ring.len() == 3 {
        return Ok(vec![[ring[0], ring[1], ring[2]]]);
    }

    let normal = newell_normal(verts, ring).ok_or_else(|| {
        MeshError::DegenerateGeometry("boundary loop has degenerate Newell normal".to_string())
    })?;
    let (bx, mut by) = orthonormal_basis(normal).ok_or_else(|| {
        MeshError::DegenerateGeometry("failed to construct projection basis for loop".to_string())
    })?;

    let origin = verts[ring[0]];
    let mut pts2d: Vec<[f64; 2]> = ring
        .iter()
        .map(|&vi| {
            let d = sub3(verts[vi], origin);
            [dot3(d, bx), dot3(d, by)]
        })
        .collect();

    // Ensure 2D polygon is CCW so ear-clipping preserves the exact `ring` winding.
    let area2 = polygon_signed_area_2d(&pts2d);
    if area2 < 0.0 {
        by = scale3(by, -1.0);
        for (slot, &vi) in pts2d.iter_mut().zip(ring.iter()) {
            let d = sub3(verts[vi], origin);
            *slot = [dot3(d, bx), dot3(d, by)];
        }
    }

    let local_tris = ear_clip_2d_polygon(&pts2d)?;
    Ok(local_tris
        .into_iter()
        .map(|[a, b, c]| [ring[a], ring[b], ring[c]])
        .collect())
}

pub(crate) fn polygon_signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        sum += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * sum
}

/// Triangulates a simple CCW 2D polygon via deterministic ear-clipping with `orient2d`.
pub(crate) fn ear_clip_2d_polygon(pts: &[[f64; 2]]) -> Result<Vec<[usize; 3]>, MeshError> {
    let n = pts.len();
    if n < 3 {
        return Ok(Vec::new());
    }
    if n == 3 {
        return Ok(vec![[0, 1, 2]]);
    }

    let mut poly: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);

    while poly.len() > 3 {
        let m = poly.len();
        let mut best_ear: Option<(usize, f64)> = None;

        for i in 0..m {
            let prev = poly[(i + m - 1) % m];
            let curr = poly[i];
            let next = poly[(i + 1) % m];

            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];

            let Ok(orient) = orient2d(a, b, c) else {
                continue;
            };
            if orient != Orientation::Positive {
                continue;
            }
            let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

            // Reject if any other polygon vertex lies inside or on triangle (a, b, c).
            let mut contains_other = false;
            for &other in &poly {
                if other == prev || other == curr || other == next {
                    continue;
                }
                let p = pts[other];
                if point_in_tri_2d_inclusive(p, a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if contains_other {
                continue;
            }

            // Quality score: ratio of area to perimeter squared (favors well-shaped triangles).
            let e0 = hypot2(a, b);
            let e1 = hypot2(b, c);
            let e2 = hypot2(c, a);
            let perim = e0 + e1 + e2;
            let score = if perim > GEOM_EPS {
                area2 / (perim * perim)
            } else {
                0.0
            };

            if best_ear.is_none_or(|(_, best_s)| score > best_s) {
                best_ear = Some((i, score));
            }
        }

        if let Some((ear_idx, _)) = best_ear {
            let prev = poly[(ear_idx + m - 1) % m];
            let curr = poly[ear_idx];
            let next = poly[(ear_idx + 1) % m];
            out.push([prev, curr, next]);
            poly.remove(ear_idx);
        } else {
            // Fallback for collinear / nearly-flat boundary vertices: clip the smallest non-negative ear.
            let mut fallback: Option<(usize, f64)> = None;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = pts[prev];
                let b = pts[curr];
                let c = pts[next];
                let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if area2 >= -1e-12 && fallback.is_none_or(|(_, ba)| area2 > ba) {
                    fallback = Some((i, area2));
                }
            }
            let Some((ear_idx, _)) = fallback else {
                return Err(MeshError::DegenerateGeometry(
                    "ear-clipping failed to find a valid ear".to_string(),
                ));
            };
            let prev = poly[(ear_idx + m - 1) % m];
            let curr = poly[ear_idx];
            let next = poly[(ear_idx + 1) % m];
            out.push([prev, curr, next]);
            poly.remove(ear_idx);
        }
    }

    out.push([poly[0], poly[1], poly[2]]);
    Ok(out)
}

#[inline]
fn hypot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn point_in_tri_2d_inclusive(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let o0 = orient2d(a, b, p).unwrap_or(Orientation::Negative);
    let o1 = orient2d(b, c, p).unwrap_or(Orientation::Negative);
    let o2 = orient2d(c, a, p).unwrap_or(Orientation::Negative);
    o0 != Orientation::Negative && o1 != Orientation::Negative && o2 != Orientation::Negative
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_mesh_is_watertight_euler_two_and_exact_volume() -> Result<(), MeshError> {
        let mesh = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 3.0, 4.0])?;
        let stats = mesh.stats();
        assert!(stats.is_manifold);
        assert!(stats.is_watertight);
        assert_eq!(stats.boundary_edges, 0);
        assert_eq!(stats.euler_characteristic, 2);
        assert!((stats.signed_volume - 24.0).abs() < 1e-12);
        assert!((stats.surface_area - 52.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn repair_welds_duplicates_and_fills_open_cube_hole() -> Result<(), MeshError> {
        let box_m = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let (orig_v, orig_t) = box_m.to_indexed_triangles();

        // Remove the +Z face (2 triangles) to create a 4-edge open square hole,
        // and duplicate vertices (unwelded triangle soup) plus flip one triangle.
        let mut soup_v = Vec::new();
        let mut soup_t = Vec::new();
        for (fi, &tri) in orig_t.iter().enumerate() {
            if fi == 2 || fi == 3 {
                continue; // Drop +Z face.
            }
            let base = soup_v.len();
            soup_v.push(orig_v[tri[0]]);
            soup_v.push(orig_v[tri[1]]);
            soup_v.push(orig_v[tri[2]]);
            if fi == 0 {
                soup_t.push([base, base + 2, base + 1]); // Flipped face.
            } else {
                soup_t.push([base, base + 1, base + 2]);
            }
        }
        // Also inject a degenerate zero-area triangle.
        let deg_base = soup_v.len();
        soup_v.push([0.0, 0.0, 0.0]);
        soup_v.push([1.0, 0.0, 0.0]);
        soup_v.push([2.0, 0.0, 0.0]);
        soup_t.push([deg_base, deg_base + 1, deg_base + 2]);

        let broken = HalfEdgeMesh::from_indexed_triangles(&soup_v, &soup_t)?;
        assert!(!broken.is_watertight());

        let (repaired, report) = broken.repair(1e-9)?;
        assert!(report.welded_vertices > 0);
        assert_eq!(report.removed_degenerate_faces, 1);
        assert_eq!(report.filled_holes, 1);
        assert_eq!(report.added_triangles, 2);

        let stats = repaired.stats();
        assert!(stats.is_manifold);
        assert!(stats.is_watertight);
        assert_eq!(stats.boundary_edges, 0);
        assert_eq!(stats.euler_characteristic, 2);
        assert!((stats.signed_volume - 8.0).abs() < 1e-9);
        Ok(())
    }
}
