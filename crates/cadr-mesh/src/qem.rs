//! Garland-Heckbert Quadric Error Metric (QEM) mesh decimation with fold-over prevention
//! and manifold link-condition preservation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::error::MeshError;
use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, canonical_edge, compact_mesh, cross3, dot3, norm3, normalize3,
    scale3, sub3, tri_area, tri_normal,
};

const FOLD_OVER_COS_MIN: f64 = 0.2;
const BOUNDARY_WEIGHT: f64 = 100.0;

/// Symmetric 4x4 quadric error matrix stored in upper-triangular packed order.
#[derive(Debug, Clone, Copy, Default)]
struct SymMat4 {
    a00: f64,
    a01: f64,
    a02: f64,
    a03: f64,
    a11: f64,
    a12: f64,
    a13: f64,
    a22: f64,
    a23: f64,
    a33: f64,
}

impl SymMat4 {
    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self {
            a00: a * a,
            a01: a * b,
            a02: a * c,
            a03: a * d,
            a11: b * b,
            a12: b * c,
            a13: b * d,
            a22: c * c,
            a23: c * d,
            a33: d * d,
        }
    }

    fn add(self, o: Self) -> Self {
        Self {
            a00: self.a00 + o.a00,
            a01: self.a01 + o.a01,
            a02: self.a02 + o.a02,
            a03: self.a03 + o.a03,
            a11: self.a11 + o.a11,
            a12: self.a12 + o.a12,
            a13: self.a13 + o.a13,
            a22: self.a22 + o.a22,
            a23: self.a23 + o.a23,
            a33: self.a33 + o.a33,
        }
    }

    fn scale(self, s: f64) -> Self {
        Self {
            a00: self.a00 * s,
            a01: self.a01 * s,
            a02: self.a02 * s,
            a03: self.a03 * s,
            a11: self.a11 * s,
            a12: self.a12 * s,
            a13: self.a13 * s,
            a22: self.a22 * s,
            a23: self.a23 * s,
            a33: self.a33 * s,
        }
    }

    /// Evaluates `v^T Q v` for homogeneous point `[x, y, z, 1]`.
    fn eval(&self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        let q = self.a00 * x * x
            + 2.0 * self.a01 * x * y
            + 2.0 * self.a02 * x * z
            + 2.0 * self.a03 * x
            + self.a11 * y * y
            + 2.0 * self.a12 * y * z
            + 2.0 * self.a13 * y
            + self.a22 * z * z
            + 2.0 * self.a23 * z
            + self.a33;
        q.max(0.0)
    }

    /// Solves the 3x3 normal equations for the minimum-error position, if well-conditioned.
    fn solve_optimal(&self) -> Option<[f64; 3]> {
        let mut m = [
            [self.a00, self.a01, self.a02, -self.a03],
            [self.a01, self.a11, self.a12, -self.a13],
            [self.a02, self.a12, self.a22, -self.a23],
        ];

        for col in 0..3 {
            let mut pivot_row = col;
            let mut max_abs = m[col][col].abs();
            for (r, row) in m.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_abs {
                    max_abs = row[col].abs();
                    pivot_row = r;
                }
            }
            if !max_abs.is_finite() || max_abs < 1e-10 {
                return None;
            }
            if pivot_row != col {
                m.swap(col, pivot_row);
            }
            let piv = m[col][col];
            for r in (col + 1)..3 {
                let factor = m[r][col] / piv;
                for c in col..4 {
                    m[r][c] -= factor * m[col][c];
                }
            }
        }

        let mut x = [0.0_f64; 3];
        for r in (0..3).rev() {
            let mut rhs = m[r][3];
            for c in (r + 1)..3 {
                rhs -= m[r][c] * x[c];
            }
            let val = rhs / m[r][r];
            if !val.is_finite() {
                return None;
            }
            x[r] = val;
        }
        Some(x)
    }
}

/// Total-ordered wrapper around finite `f64` for deterministic `BTreeSet` queues.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OrderedF64(f64);

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct CollapseCandidate {
    pos: [f64; 3],
    cost: f64,
}

fn evaluate_collapse(q_sum: &SymMat4, pu: [f64; 3], pv: [f64; 3]) -> CollapseCandidate {
    let mid = scale3(add3(pu, pv), 0.5);
    let edge_len = norm3(sub3(pv, pu));

    if let Some(opt) = q_sum.solve_optimal() {
        let dist_from_mid = norm3(sub3(opt, mid));
        if dist_from_mid <= 1.5 * edge_len.max(1e-6) {
            let cost = q_sum.eval(opt);
            if cost.is_finite() {
                return CollapseCandidate { pos: opt, cost };
            }
        }
    }

    let cands = [pu, pv, mid];
    let mut best_pos = mid;
    let mut best_cost = q_sum.eval(mid);
    for p in cands {
        let c = q_sum.eval(p);
        if c < best_cost {
            best_cost = c;
            best_pos = p;
        }
    }
    CollapseCandidate {
        pos: best_pos,
        cost: best_cost,
    }
}

/// Decimates `mesh` toward `target_tris` triangles using exact Garland-Heckbert
/// Quadric Error Metric (QEM) edge collapses with fold-over prevention and
/// manifold link-condition preservation.
pub fn qem_decimate(mesh: &HalfEdgeMesh, target_tris: usize) -> Result<HalfEdgeMesh, MeshError> {
    if target_tris < 4 {
        return Err(MeshError::InvalidInput(format!(
            "target_tris must be at least 4, got {target_tris}"
        )));
    }
    if mesh.face_count() <= target_tris {
        return Ok(mesh.clone());
    }

    let (mut verts, raw_tris) = mesh.to_indexed_triangles();
    let n_verts = verts.len();
    let mut faces: Vec<Option<[usize; 3]>> = raw_tris.into_iter().map(Some).collect();
    let mut live_faces = faces.len();

    // Per-vertex incident live face sets.
    let mut vert_faces: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_verts];
    for (fi, f_opt) in faces.iter().enumerate() {
        if let Some([a, b, c]) = *f_opt {
            vert_faces[a].insert(fi);
            vert_faces[b].insert(fi);
            vert_faces[c].insert(fi);
        }
    }

    // Build initial per-vertex quadrics from incident triangle planes (area-weighted).
    let mut quadrics = vec![SymMat4::default(); n_verts];
    let mut edge_face_counts: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

    for (fi, f_opt) in faces.iter().enumerate() {
        let Some([a, b, c]) = *f_opt else {
            continue;
        };
        let pa = verts[a];
        let pb = verts[b];
        let pc = verts[c];
        let area = tri_area(pa, pb, pc);
        if let Some(n) = tri_normal(pa, pb, pc) {
            let d = -dot3(n, pa);
            let kp = SymMat4::from_plane(n[0], n[1], n[2], d).scale(area.max(1e-12));
            quadrics[a] = quadrics[a].add(kp);
            quadrics[b] = quadrics[b].add(kp);
            quadrics[c] = quadrics[c].add(kp);
        }
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            edge_face_counts
                .entry(canonical_edge(u, v))
                .or_default()
                .push(fi);
        }
    }

    // Add perpendicular penalty planes on any boundary edges to preserve open borders.
    let mut boundary_verts = vec![false; n_verts];
    for (&(u, v), inc) in &edge_face_counts {
        if inc.len() == 1 {
            boundary_verts[u] = true;
            boundary_verts[v] = true;
            if let Some([a, b, c]) = faces[inc[0]]
                && let Some(fnorm) = tri_normal(verts[a], verts[b], verts[c])
            {
                let edge_vec = sub3(verts[v], verts[u]);
                let edge_len = norm3(edge_vec);
                if let Some(bn) = normalize3(cross3(edge_vec, fnorm)) {
                    let d = -dot3(bn, verts[u]);
                    let kp = SymMat4::from_plane(bn[0], bn[1], bn[2], d)
                        .scale(BOUNDARY_WEIGHT * edge_len * edge_len);
                    quadrics[u] = quadrics[u].add(kp);
                    quadrics[v] = quadrics[v].add(kp);
                }
            }
        }
    }

    // Deterministic priority queue of (cost, u, v, version).
    let mut queue: BTreeSet<(OrderedF64, usize, usize, u64)> = BTreeSet::new();
    let mut edge_versions: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut next_version = 1u64;

    for &(u, v) in edge_face_counts.keys() {
        let q_sum = quadrics[u].add(quadrics[v]);
        let cand = evaluate_collapse(&q_sum, verts[u], verts[v]);
        let ver = next_version;
        next_version += 1;
        edge_versions.insert((u, v), ver);
        queue.insert((OrderedF64(cand.cost), u, v, ver));
    }

    let mut vert_alive = vec![true; n_verts];

    while live_faces > target_tris {
        let Some((_cost, u, v, ver)) = queue.pop_first() else {
            break;
        };
        if !vert_alive[u] || !vert_alive[v] {
            continue;
        }
        if edge_versions.get(&(u, v)).copied() != Some(ver) {
            continue;
        }

        // Gather faces incident to u and v, and faces containing edge (u, v).
        let shared_faces: Vec<usize> = vert_faces[u]
            .intersection(&vert_faces[v])
            .copied()
            .collect();
        if shared_faces.is_empty() || shared_faces.len() > 2 {
            continue;
        }

        // Do not collapse an interior edge bridging two boundary vertices.
        if shared_faces.len() == 2 && boundary_verts[u] && boundary_verts[v] {
            continue;
        }

        // Exact link condition: |N(u) ∩ N(v)| must equal shared_faces.len().
        let nu = vertex_neighbors(u, &vert_faces[u], &faces);
        let nv = vertex_neighbors(v, &vert_faces[v], &faces);
        let common_neighbors = nu.intersection(&nv).count();
        if common_neighbors != shared_faces.len() {
            continue;
        }

        // Recompute optimal position from current quadrics.
        let q_sum = quadrics[u].add(quadrics[v]);
        let cand = evaluate_collapse(&q_sum, verts[u], verts[v]);
        let new_pos = cand.pos;

        // Fold-over and degeneracy check on every surviving incident triangle of u or v.
        let mut valid_collapse = true;
        for &fi in vert_faces[u].union(&vert_faces[v]) {
            if shared_faces.contains(&fi) {
                continue;
            }
            let Some([a, b, c]) = faces[fi] else {
                continue;
            };
            let Some(old_n) = tri_normal(verts[a], verts[b], verts[c]) else {
                valid_collapse = false;
                break;
            };
            let pa = if a == u || a == v { new_pos } else { verts[a] };
            let pb = if b == u || b == v { new_pos } else { verts[b] };
            let pc = if c == u || c == v { new_pos } else { verts[c] };
            if tri_area(pa, pb, pc) <= GEOM_EPS {
                valid_collapse = false;
                break;
            }
            let Some(new_n) = tri_normal(pa, pb, pc) else {
                valid_collapse = false;
                break;
            };
            if dot3(old_n, new_n) < FOLD_OVER_COS_MIN {
                valid_collapse = false;
                break;
            }
        }
        if !valid_collapse {
            continue;
        }

        // Commit edge collapse: merge v into u at new_pos.
        verts[u] = new_pos;
        quadrics[u] = q_sum;
        boundary_verts[u] = boundary_verts[u] || boundary_verts[v];
        vert_alive[v] = false;

        // Remove collapsed faces containing both u and v.
        for &fi in &shared_faces {
            if let Some([a, b, c]) = faces[fi].take() {
                vert_faces[a].remove(&fi);
                vert_faces[b].remove(&fi);
                vert_faces[c].remove(&fi);
                live_faces = live_faces.saturating_sub(1);
            }
        }

        // Redirect remaining faces incident to v so they reference u instead.
        let v_faces_list: Vec<usize> = vert_faces[v].iter().copied().collect();
        vert_faces[v].clear();
        for fi in v_faces_list {
            if let Some(tri) = &mut faces[fi] {
                for slot in tri.iter_mut() {
                    if *slot == v {
                        *slot = u;
                    }
                }
                vert_faces[u].insert(fi);
            }
        }

        // Re-score all edges incident to u (and its 1-ring neighbors whose edges touched v).
        let updated_neighbors = vertex_neighbors(u, &vert_faces[u], &faces);
        for nb in updated_neighbors {
            if !vert_alive[nb] || nb == u {
                continue;
            }
            let key = canonical_edge(u, nb);
            let qs = quadrics[key.0].add(quadrics[key.1]);
            let c = evaluate_collapse(&qs, verts[key.0], verts[key.1]);
            let ver_new = next_version;
            next_version += 1;
            edge_versions.insert(key, ver_new);
            queue.insert((OrderedF64(c.cost), key.0, key.1, ver_new));
        }
    }

    let surviving_tris: Vec<[usize; 3]> = faces.into_iter().flatten().collect();
    let (compact_v, compact_t) = compact_mesh(&verts, &surviving_tris);
    HalfEdgeMesh::from_indexed_triangles(&compact_v, &compact_t)
}

fn vertex_neighbors(
    v: usize,
    inc_faces: &BTreeSet<usize>,
    faces: &[Option<[usize; 3]>],
) -> BTreeSet<usize> {
    let mut nb = BTreeSet::new();
    for &fi in inc_faces {
        if let Some([a, b, c]) = faces[fi] {
            if a != v {
                nb.insert(a);
            }
            if b != v {
                nb.insert(b);
            }
            if c != v {
                nb.insert(c);
            }
        }
    }
    nb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qem_decimates_512_tri_sphere_by_50_percent_preserving_volume_and_euler()
    -> Result<(), MeshError> {
        let sphere = HalfEdgeMesh::octasphere_mesh([0.0, 0.0, 0.0], 2.0, 3)?;
        assert_eq!(sphere.face_count(), 512);
        let orig_vol = sphere.signed_volume();

        let decimated = qem_decimate(&sphere, 256)?;
        let stats = decimated.stats();
        assert!(stats.faces <= 256);
        assert!(stats.is_manifold);
        assert!(stats.is_watertight);
        assert_eq!(stats.boundary_edges, 0);
        assert_eq!(stats.euler_characteristic, 2);

        let vol_err = (stats.signed_volume - orig_vol).abs() / orig_vol;
        assert!(
            vol_err < 0.02,
            "QEM volume error {vol_err:.4} exceeded 2% (orig={orig_vol}, dec={})",
            stats.signed_volume
        );
        Ok(())
    }

    #[test]
    fn qem_decimates_icosphere_preserving_manifold_and_volume() -> Result<(), MeshError> {
        let ico = HalfEdgeMesh::icosphere_mesh([1.0, -2.0, 0.5], 3.0, 2)?;
        assert_eq!(ico.face_count(), 320);
        let orig_vol = ico.signed_volume();

        let decimated = qem_decimate(&ico, 160)?;
        let stats = decimated.stats();
        assert!(stats.faces <= 160);
        assert!(stats.is_manifold);
        assert!(stats.is_watertight);
        assert_eq!(stats.euler_characteristic, 2);
        let vol_err = (stats.signed_volume - orig_vol).abs() / orig_vol;
        assert!(vol_err < 0.02);
        Ok(())
    }
}
