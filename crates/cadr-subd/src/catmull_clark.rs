//! Catmull-Clark subdivision control cage with semi-sharp edge creases,
//! exact subdivision refinement, exact limit-point and tangent evaluation,
//! and watertight quad-mesh export.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use crate::error::SubdError;

/// Maximum supported semi-sharp edge crease weight.
pub const MAX_CREASE_WEIGHT: f64 = 10.0;

/// Watertight quad mesh export pair: `(vertices, quad_indices)`.
pub type QuadMeshData = (Vec<[f64; 3]>, Vec<[usize; 4]>);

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
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline]
pub(crate) fn canonical_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// Ordered 1-ring neighborhood around an interior vertex of an all-quad mesh.
#[derive(Debug, Clone)]
pub(crate) struct QuadOneRing {
    /// Cyclic outgoing spoke neighbor vertex indices `e_0, e_1, ..., e_{n-1}`.
    pub(crate) spokes: Vec<usize>,
    /// Opposite diagonal vertex index `f_k` of the quad bounded by `(v, e_k, f_k, e_{k+1})`.
    pub(crate) diagonals: Vec<usize>,
}

/// Polygon/quad control cage for Catmull-Clark subdivision surfaces with semi-sharp creases.
#[derive(Debug, Clone, PartialEq)]
pub struct SubdControlMesh {
    vertices: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    creases: BTreeMap<(usize, usize), f64>,
}

impl SubdControlMesh {
    /// Creates a new Catmull-Clark control cage from 3D vertices and polygon faces.
    pub fn new(vertices: Vec<[f64; 3]>, faces: Vec<Vec<usize>>) -> Result<Self, SubdError> {
        if vertices.is_empty() || faces.is_empty() {
            return Err(SubdError::InvalidTopology(
                "control cage must have at least one vertex and one face".to_string(),
            ));
        }
        for (i, p) in vertices.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(SubdError::InvalidTopology(format!(
                    "vertex {i} has non-finite coordinates"
                )));
            }
        }

        let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (fi, face) in faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(SubdError::InvalidTopology(format!(
                    "face {fi} has {} vertices (minimum 3)",
                    face.len()
                )));
            }
            let mut seen = BTreeSet::new();
            for &vi in face {
                if vi >= vertices.len() {
                    return Err(SubdError::InvalidTopology(format!(
                        "face {fi} references vertex {vi} out of bounds ({})",
                        vertices.len()
                    )));
                }
                if !seen.insert(vi) {
                    return Err(SubdError::InvalidTopology(format!(
                        "face {fi} contains duplicate vertex {vi}"
                    )));
                }
            }
            let m = face.len();
            for k in 0..m {
                let key = canonical_edge(face[k], face[(k + 1) % m]);
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }

        for (&edge, &deg) in &edge_counts {
            if deg > 2 {
                return Err(SubdError::NonManifold(format!(
                    "edge {:?} is shared by {deg} faces (maximum 2)",
                    edge
                )));
            }
        }

        Ok(Self {
            vertices,
            faces,
            creases: BTreeMap::new(),
        })
    }

    /// Constructs a closed outward-oriented axis-aligned box control cage (8 vertices, 6 quads).
    pub fn cube(origin: [f64; 3], size: [f64; 3]) -> Result<Self, SubdError> {
        if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
            return Err(SubdError::InvalidTopology(
                "cube size components must be strictly positive".to_string(),
            ));
        }
        let [x0, y0, z0] = origin;
        let x1 = x0 + size[0];
        let y1 = y0 + size[1];
        let z1 = z0 + size[2];

        let vertices = vec![
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward-facing CCW quads.
        let faces = vec![
            vec![0, 3, 2, 1], // -Z
            vec![4, 5, 6, 7], // +Z
            vec![0, 1, 5, 4], // -Y
            vec![3, 7, 6, 2], // +Y
            vec![0, 4, 7, 3], // -X
            vec![1, 2, 6, 5], // +X
        ];
        Self::new(vertices, faces)
    }

    /// Sets the semi-sharp crease weight (`0.0..=10.0`) on edge `(u, v)`.
    pub fn set_edge_crease(&mut self, u: usize, v: usize, sharpness: f64) -> Result<(), SubdError> {
        if !sharpness.is_finite() || !(0.0..=MAX_CREASE_WEIGHT).contains(&sharpness) {
            return Err(SubdError::InvalidCrease(format!(
                "crease weight must be in 0.0..={MAX_CREASE_WEIGHT}, got {sharpness}"
            )));
        }
        let key = canonical_edge(u, v);
        let exists = self.faces.iter().any(|f| {
            let m = f.len();
            (0..m).any(|k| canonical_edge(f[k], f[(k + 1) % m]) == key)
        });
        if !exists {
            return Err(SubdError::InvalidCrease(format!(
                "edge {:?} does not exist in control cage",
                key
            )));
        }
        if sharpness == 0.0 {
            self.creases.remove(&key);
        } else {
            self.creases.insert(key, sharpness);
        }
        Ok(())
    }

    /// Returns the crease weight on edge `(u, v)` (`0.0` if smooth).
    pub fn edge_crease(&self, u: usize, v: usize) -> f64 {
        self.creases
            .get(&canonical_edge(u, v))
            .copied()
            .unwrap_or(0.0)
    }

    /// Returns the control vertices.
    pub fn vertices(&self) -> &[[f64; 3]] {
        &self.vertices
    }

    /// Returns the control faces.
    pub fn faces(&self) -> &[Vec<usize>] {
        &self.faces
    }

    /// Returns the edge crease weight map.
    pub fn creases(&self) -> &BTreeMap<(usize, usize), f64> {
        &self.creases
    }

    /// Returns `true` when every face is a quadrilateral.
    pub fn is_all_quads(&self) -> bool {
        !self.faces.is_empty() && self.faces.iter().all(|f| f.len() == 4)
    }

    /// Returns `true` when every edge has degree 2 with opposite half-edge orientations.
    pub fn is_closed_manifold(&self) -> bool {
        let mut edge_dirs: BTreeMap<(usize, usize), Vec<bool>> = BTreeMap::new();
        for f in &self.faces {
            let m = f.len();
            for k in 0..m {
                let u = f[k];
                let v = f[(k + 1) % m];
                edge_dirs
                    .entry(canonical_edge(u, v))
                    .or_default()
                    .push(u < v);
            }
        }
        !edge_dirs.is_empty()
            && edge_dirs
                .values()
                .all(|dirs| dirs.len() == 2 && dirs[0] != dirs[1])
    }

    /// Computes the Euler characteristic `V - E + F`.
    pub fn euler_characteristic(&self) -> isize {
        let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut used_v: BTreeSet<usize> = BTreeSet::new();
        for f in &self.faces {
            let m = f.len();
            for k in 0..m {
                used_v.insert(f[k]);
                edges.insert(canonical_edge(f[k], f[(k + 1) % m]));
            }
        }
        used_v.len() as isize - edges.len() as isize + self.faces.len() as isize
    }

    /// Performs `levels` uniform Catmull-Clark subdivision steps with DeRose-Kass-Truong
    /// semi-sharp crease rules.
    pub fn subdivide(&self, levels: usize) -> Result<Self, SubdError> {
        let mut current = self.clone();
        for _ in 0..levels {
            current = current.subdivide_once()?;
        }
        Ok(current)
    }

    fn subdivide_once(&self) -> Result<Self, SubdError> {
        let n_verts = self.vertices.len();
        let n_faces = self.faces.len();

        // 1. Face points: centroid of each face.
        let mut face_points = Vec::with_capacity(n_faces);
        for f in &self.faces {
            let mut acc = [0.0_f64; 3];
            for &vi in f {
                acc = add3(acc, self.vertices[vi]);
            }
            face_points.push(scale3(acc, 1.0 / (f.len() as f64)));
        }

        // Build edge -> incident faces and vertex -> incident faces/edges maps.
        let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        let mut vert_edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_verts];

        for (fi, f) in self.faces.iter().enumerate() {
            let m = f.len();
            for k in 0..m {
                let u = f[k];
                let v = f[(k + 1) % m];
                vert_faces[u].push(fi);
                vert_edges[u].insert(v);
                vert_edges[v].insert(u);
                edge_faces.entry(canonical_edge(u, v)).or_default().push(fi);
            }
        }

        // 2. Edge points with semi-sharp crease blending.
        let mut edge_point_idx: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut new_verts: Vec<[f64; 3]> = vec![[0.0; 3]; n_verts];

        // Append face points right after vertex points.
        let face_point_offset = n_verts;
        new_verts.extend_from_slice(&face_points);

        for (&(u, v), inc_faces) in &edge_faces {
            let sharp_pt = scale3(add3(self.vertices[u], self.vertices[v]), 0.5);
            let crease = self.edge_crease(u, v);

            let edge_pt = if inc_faces.len() < 2 || crease >= 1.0 {
                sharp_pt
            } else {
                let smooth_pt = scale3(
                    add3(
                        add3(self.vertices[u], self.vertices[v]),
                        add3(face_points[inc_faces[0]], face_points[inc_faces[1]]),
                    ),
                    0.25,
                );
                if crease > 0.0 {
                    add3(scale3(smooth_pt, 1.0 - crease), scale3(sharp_pt, crease))
                } else {
                    smooth_pt
                }
            };

            let idx = new_verts.len();
            new_verts.push(edge_pt);
            edge_point_idx.insert((u, v), idx);
        }

        // 3. Updated vertex points.
        for vi in 0..n_verts {
            let pos = self.vertices[vi];
            let inc_f = &vert_faces[vi];
            let inc_nb = &vert_edges[vi];
            if inc_f.is_empty() || inc_nb.is_empty() {
                new_verts[vi] = pos;
                continue;
            }

            // Collect sharp or boundary incident edges.
            let mut sharp_neighbors: Vec<(usize, f64)> = Vec::new();
            for &nb in inc_nb {
                let key = canonical_edge(vi, nb);
                let is_boundary = edge_faces.get(&key).is_none_or(|fs| fs.len() < 2);
                let c = if is_boundary {
                    MAX_CREASE_WEIGHT
                } else {
                    self.edge_crease(vi, nb)
                };
                if c > 0.0 {
                    sharp_neighbors.push((nb, c));
                }
            }

            // Smooth Catmull-Clark vertex rule: (F_avg + 2 R_avg + (n - 3) V) / n.
            let n = inc_f.len() as f64;
            let mut f_sum = [0.0_f64; 3];
            for &fi in inc_f {
                f_sum = add3(f_sum, face_points[fi]);
            }
            let f_avg = scale3(f_sum, 1.0 / n);

            let mut r_sum = [0.0_f64; 3];
            for &nb in inc_nb {
                r_sum = add3(r_sum, scale3(add3(pos, self.vertices[nb]), 0.5));
            }
            let r_avg = scale3(r_sum, 1.0 / (inc_nb.len() as f64));

            let v_smooth = scale3(
                add3(add3(f_avg, scale3(r_avg, 2.0)), scale3(pos, n - 3.0)),
                1.0 / n,
            );

            new_verts[vi] = match sharp_neighbors.len() {
                0 | 1 => v_smooth,
                2 => {
                    let (n0, c0) = sharp_neighbors[0];
                    let (n1, c1) = sharp_neighbors[1];
                    let v_crease = scale3(
                        add3(add3(self.vertices[n0], self.vertices[n1]), scale3(pos, 6.0)),
                        1.0 / 8.0,
                    );
                    let avg_c = 0.5 * (c0 + c1);
                    if avg_c >= 1.0 {
                        v_crease
                    } else {
                        add3(scale3(v_smooth, 1.0 - avg_c), scale3(v_crease, avg_c))
                    }
                }
                _ => pos, // Corner vertex (>= 3 sharp edges): pinned.
            };
        }

        // 4. Emit subdivided quad faces and propagate decremented creases.
        let mut new_faces = Vec::new();
        let mut new_creases: BTreeMap<(usize, usize), f64> = BTreeMap::new();

        for (fi, f) in self.faces.iter().enumerate() {
            let m = f.len();
            let fp_id = face_point_offset + fi;
            for k in 0..m {
                let v_curr = f[k];
                let v_next = f[(k + 1) % m];
                let v_prev = f[(k + m - 1) % m];
                let e_next = edge_point_idx
                    .get(&canonical_edge(v_curr, v_next))
                    .copied()
                    .ok_or_else(|| {
                        SubdError::InvalidTopology("missing subdivided edge point".to_string())
                    })?;
                let e_prev = edge_point_idx
                    .get(&canonical_edge(v_prev, v_curr))
                    .copied()
                    .ok_or_else(|| {
                        SubdError::InvalidTopology("missing subdivided edge point".to_string())
                    })?;

                new_faces.push(vec![v_curr, e_next, fp_id, e_prev]);

                let c_next = self.edge_crease(v_curr, v_next);
                if c_next > 1.0 {
                    new_creases.insert(canonical_edge(v_curr, e_next), c_next - 1.0);
                    new_creases.insert(canonical_edge(e_next, v_next), c_next - 1.0);
                }
            }
        }

        Ok(Self {
            vertices: new_verts,
            faces: new_faces,
            creases: new_creases,
        })
    }

    /// Computes the ordered cyclic 1-ring around `vertex_idx` in a closed all-quad mesh.
    pub(crate) fn quad_one_ring(&self, vertex_idx: usize) -> Result<QuadOneRing, SubdError> {
        if !self.is_all_quads() {
            return Err(SubdError::InvalidTopology(
                "quad_one_ring requires an all-quad mesh (subdivide at least once)".to_string(),
            ));
        }

        // Map outgoing spoke `e_k` -> `(diagonal f_k, next spoke e_{k+1})`.
        let mut spoke_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for f in &self.faces {
            for k in 0..4 {
                if f[k] == vertex_idx {
                    let e_k = f[(k + 1) % 4];
                    let diag = f[(k + 2) % 4];
                    let next_spoke = f[(k + 3) % 4];
                    spoke_map.insert(e_k, (diag, next_spoke));
                }
            }
        }

        let Some(&start_spoke) = spoke_map.keys().next() else {
            return Err(SubdError::InvalidTopology(format!(
                "vertex {vertex_idx} has no incident quads"
            )));
        };

        let mut spokes = Vec::with_capacity(spoke_map.len());
        let mut diagonals = Vec::with_capacity(spoke_map.len());
        let mut curr = start_spoke;

        for _ in 0..spoke_map.len() {
            let Some(&(diag, next_s)) = spoke_map.get(&curr) else {
                return Err(SubdError::NonManifold(format!(
                    "vertex {vertex_idx} does not have a closed 1-ring"
                )));
            };
            spokes.push(curr);
            diagonals.push(diag);
            curr = next_s;
        }

        if curr != start_spoke {
            return Err(SubdError::NonManifold(format!(
                "vertex {vertex_idx} 1-ring failed to close"
            )));
        }

        Ok(QuadOneRing { spokes, diagonals })
    }

    /// Evaluates the exact Catmull-Clark / Stam limit point at `vertex_idx`
    /// (requires an all-quad closed mesh).
    pub fn limit_point(&self, vertex_idx: usize) -> Result<[f64; 3], SubdError> {
        if vertex_idx >= self.vertices.len() {
            return Err(SubdError::InvalidTopology(format!(
                "vertex index {vertex_idx} out of bounds"
            )));
        }
        let ring = self.quad_one_ring(vertex_idx)?;
        let n = ring.spokes.len();
        let v_pos = self.vertices[vertex_idx];

        let sharp_spokes: Vec<usize> = ring
            .spokes
            .iter()
            .copied()
            .filter(|&nb| self.edge_crease(vertex_idx, nb) >= 1.0)
            .collect();

        if sharp_spokes.len() >= 3 {
            return Ok(v_pos);
        }
        if sharp_spokes.len() == 2 {
            let p0 = self.vertices[sharp_spokes[0]];
            let p1 = self.vertices[sharp_spokes[1]];
            return Ok(scale3(add3(add3(p0, p1), scale3(v_pos, 4.0)), 1.0 / 6.0));
        }

        // Exact Halstead-Kass-DeRose / Stam limit mask:
        // P_inf = (n^2 * V + 4 * sum(E_i) + sum(F_i)) / (n * (n + 5)).
        let nf = n as f64;
        let mut acc = scale3(v_pos, nf * nf);
        for &e in &ring.spokes {
            acc = add3(acc, scale3(self.vertices[e], 4.0));
        }
        for &f in &ring.diagonals {
            acc = add3(acc, self.vertices[f]);
        }
        Ok(scale3(acc, 1.0 / (nf * (nf + 5.0))))
    }

    /// Evaluates the exact Catmull-Clark limit tangent step `T_k / 3` along outgoing spoke
    /// `vertex_idx -> neighbor_idx` so `limit_point(vertex_idx) + step` is the exact cubic
    /// Bézier boundary control point (matches the uniform bicubic B-spline mask for valence 4).
    pub(crate) fn limit_bezier_edge_offset(
        &self,
        vertex_idx: usize,
        neighbor_idx: usize,
    ) -> Result<[f64; 3], SubdError> {
        let ring = self.quad_one_ring(vertex_idx)?;
        let n = ring.spokes.len();
        let Some(k) = ring.spokes.iter().position(|&s| s == neighbor_idx) else {
            return Err(SubdError::InvalidTopology(format!(
                "vertex {neighbor_idx} is not in the 1-ring of vertex {vertex_idx}"
            )));
        };

        let sharp_spokes: Vec<usize> = ring
            .spokes
            .iter()
            .copied()
            .filter(|&nb| self.edge_crease(vertex_idx, nb) >= 1.0)
            .collect();

        // Corner vertex: linear 1/3 chord toward neighbor.
        if sharp_spokes.len() >= 3 {
            return Ok(scale3(
                sub3(self.vertices[neighbor_idx], self.vertices[vertex_idx]),
                1.0 / 3.0,
            ));
        }

        // Crease vertex along a sharp edge: exact uniform cubic B-spline curve derivative / 3.
        if sharp_spokes.len() == 2 && self.edge_crease(vertex_idx, neighbor_idx) >= 1.0 {
            let other = if sharp_spokes[0] == neighbor_idx {
                sharp_spokes[1]
            } else {
                sharp_spokes[0]
            };
            return Ok(scale3(
                sub3(self.vertices[neighbor_idx], self.vertices[other]),
                1.0 / 6.0,
            ));
        }

        // Exact Catmull-Clark subdominant left eigenvector for any valence `n >= 3`:
        // p = cos(pi / n), denom = sqrt(4 + p^2)
        // alpha_E = (1 / 3) * (1 + p / denom), alpha_F = 1 / (3 * denom)
        // For n = 4: alpha_E / 4 = 1 / 9 = 4 / 36, alpha_F * cos(pi/4) / 4 = 1 / 36.
        let nf = n as f64;
        let p = (PI / nf).cos();
        let denom = (4.0 + p * p).sqrt();
        let alpha_e = (1.0 + p / denom) / (3.0 * nf);
        let alpha_f = 1.0 / (3.0 * nf * denom);

        let mut step = [0.0_f64; 3];
        for j in 0..n {
            let rel = ((j + n - k) % n) as f64;
            let w_e = alpha_e * (2.0 * PI * rel / nf).cos();
            let w_f = alpha_f * ((2.0 * rel + 1.0) * PI / nf).cos();
            step = add3(step, scale3(self.vertices[ring.spokes[j]], w_e));
            step = add3(step, scale3(self.vertices[ring.diagonals[j]], w_f));
        }
        Ok(step)
    }

    /// Evaluates the exact outward unit limit normal at `vertex_idx`.
    pub fn limit_normal(&self, vertex_idx: usize) -> Result<[f64; 3], SubdError> {
        let ring = self.quad_one_ring(vertex_idx)?;
        if ring.spokes.len() < 3 {
            return Err(SubdError::InvalidTopology(
                "vertex valence must be at least 3".to_string(),
            ));
        }
        let t0 = self.limit_bezier_edge_offset(vertex_idx, ring.spokes[0])?;
        let t1 = self.limit_bezier_edge_offset(vertex_idx, ring.spokes[1])?;
        let n = cross3(t0, t1);
        let len = norm3(n);
        if len <= 1e-12 {
            return Err(SubdError::InvalidTopology(
                "degenerate limit normal".to_string(),
            ));
        }
        Ok(scale3(n, 1.0 / len))
    }

    /// Projects all control vertices onto their exact Catmull-Clark limit positions.
    pub fn limit_surface_mesh(&self) -> Result<Self, SubdError> {
        let quad_mesh = if self.is_all_quads() {
            self.clone()
        } else {
            self.subdivide(1)?
        };
        let mut limit_verts = Vec::with_capacity(quad_mesh.vertices.len());
        for vi in 0..quad_mesh.vertices.len() {
            limit_verts.push(quad_mesh.limit_point(vi)?);
        }
        Ok(Self {
            vertices: limit_verts,
            faces: quad_mesh.faces,
            creases: quad_mesh.creases,
        })
    }

    /// Exports a watertight quad mesh `(vertices, quads)`.
    ///
    /// If the cage contains non-quad faces, performs one Catmull-Clark refinement first.
    pub fn to_watertight_quad_mesh(&self) -> Result<QuadMeshData, SubdError> {
        let quad_cage = if self.is_all_quads() {
            self.clone()
        } else {
            self.subdivide(1)?
        };
        if !quad_cage.is_closed_manifold() {
            return Err(SubdError::NonManifold(
                "control cage is not a closed manifold".to_string(),
            ));
        }
        let mut quads = Vec::with_capacity(quad_cage.faces.len());
        for f in &quad_cage.faces {
            quads.push([f[0], f[1], f[2], f[3]]);
        }
        Ok((quad_cage.vertices, quads))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_catmull_clark_subdivision_is_watertight_and_preserves_euler() -> Result<(), SubdError> {
        let cube = SubdControlMesh::cube([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0])?;
        assert!(cube.is_closed_manifold());
        assert_eq!(cube.euler_characteristic(), 2);

        let sub1 = cube.subdivide(1)?;
        assert_eq!(sub1.faces().len(), 24);
        assert!(sub1.is_all_quads());
        assert!(sub1.is_closed_manifold());
        assert_eq!(sub1.euler_characteristic(), 2);

        let sub2 = cube.subdivide(2)?;
        assert_eq!(sub2.faces().len(), 96);
        assert!(sub2.is_closed_manifold());
        assert_eq!(sub2.euler_characteristic(), 2);

        let (verts, quads) = sub2.to_watertight_quad_mesh()?;
        assert_eq!(verts.len(), sub2.vertices().len());
        assert_eq!(quads.len(), 96);
        Ok(())
    }

    #[test]
    fn limit_point_is_invariant_under_further_subdivision() -> Result<(), SubdError> {
        let cube = SubdControlMesh::cube([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0])?;
        let sub1 = cube.subdivide(1)?;
        let sub2 = sub1.subdivide(1)?;

        // Vertex 0 is an extraordinary corner (valence 3); its exact limit point must match
        // across subdivision levels.
        let p1 = sub1.limit_point(0)?;
        let p2 = sub2.limit_point(0)?;
        let diff = norm3(sub3(p1, p2));
        assert!(
            diff < 1e-12,
            "limit point must be invariant across subdivision levels, got diff={diff}"
        );
        Ok(())
    }

    #[test]
    fn crease_weights_pin_sharp_edges_and_corners() -> Result<(), SubdError> {
        let mut cube = SubdControlMesh::cube([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        // Crease all 3 edges incident to vertex 0 with max sharpness 10.0.
        cube.set_edge_crease(0, 1, 10.0)?;
        cube.set_edge_crease(0, 3, 10.0)?;
        cube.set_edge_crease(0, 4, 10.0)?;

        let sub2 = cube.subdivide(2)?;
        // Corner vertex 0 stays pinned at [0, 0, 0].
        assert!(norm3(sub2.vertices()[0]) < 1e-12);
        assert!(norm3(sub2.limit_point(0)?) < 1e-12);
        Ok(())
    }
}
