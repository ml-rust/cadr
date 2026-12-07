//! Scanner mesh transforms, plane cutting, volume-preserving Taubin fairing,
//! non-manifold fin removal, and noisy scan preparation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, canonical_edge, compact_mesh, cross3, dot3, ear_clip_3d_loop,
    normalize3, scale3, sub3, tri_area, tri_normal,
};

/// Summary of cleanup operations performed by [`HalfEdgeMesh::prepare_scan_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanPrepReport {
    /// Number of duplicate or cracked vertices welded.
    pub welded_vertices: usize,
    /// Number of degenerate zero-area triangles removed.
    pub removed_degenerate_faces: usize,
    /// Number of non-manifold fin or pincher triangles removed.
    pub removed_non_manifold_fins: usize,
    /// Number of triangles flipped to establish consistent outward orientation.
    pub flipped_faces: usize,
}

impl HalfEdgeMesh {
    /// Translates all mesh vertices in place by `delta`.
    pub fn translate(&mut self, delta: [f64; 3]) {
        if !delta[0].is_finite() || !delta[1].is_finite() || !delta[2].is_finite() {
            return;
        }
        for v in self.vertices_mut() {
            v.position = add3(v.position, delta);
        }
    }

    /// Rotates all mesh vertices in place around the axis `(origin, axis)` by `angle_rad`
    /// using Rodrigues' rotation formula.
    pub fn rotate(&mut self, origin: [f64; 3], axis: [f64; 3], angle_rad: f64) {
        if !origin[0].is_finite()
            || !origin[1].is_finite()
            || !origin[2].is_finite()
            || !angle_rad.is_finite()
        {
            return;
        }
        let Some(k) = normalize3(axis) else {
            return;
        };
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let one_minus_cos = 1.0 - cos_a;
        for v in self.vertices_mut() {
            let d = sub3(v.position, origin);
            let k_cross_d = cross3(k, d);
            let k_dot_d = dot3(k, d);
            let rot = add3(
                add3(scale3(d, cos_a), scale3(k_cross_d, sin_a)),
                scale3(k, k_dot_d * one_minus_cos),
            );
            v.position = add3(origin, rot);
        }
    }

    /// Scales all mesh vertices non-uniformly around `origin` by `factors = [sx, sy, sz]`.
    ///
    /// When `sx * sy * sz < 0.0`, triangle winding is flipped so outward normals are preserved.
    pub fn scale_xyz(&mut self, origin: [f64; 3], factors: [f64; 3]) {
        if !origin[0].is_finite()
            || !origin[1].is_finite()
            || !origin[2].is_finite()
            || !factors[0].is_finite()
            || !factors[1].is_finite()
            || !factors[2].is_finite()
        {
            return;
        }
        for v in self.vertices_mut() {
            let d = sub3(v.position, origin);
            v.position = [
                origin[0] + d[0] * factors[0],
                origin[1] + d[1] * factors[1],
                origin[2] + d[2] * factors[2],
            ];
        }
        if factors[0] * factors[1] * factors[2] < 0.0 {
            self.flip_all_winding();
        }
    }

    /// Reflects all mesh vertices across the plane `(plane_origin, plane_normal)` and flips
    /// triangle winding to preserve outward normals and positive signed volume.
    pub fn mirror(&mut self, plane_origin: [f64; 3], plane_normal: [f64; 3]) {
        if !plane_origin[0].is_finite()
            || !plane_origin[1].is_finite()
            || !plane_origin[2].is_finite()
        {
            return;
        }
        let Some(n) = normalize3(plane_normal) else {
            return;
        };
        for v in self.vertices_mut() {
            let dist = dot3(sub3(v.position, plane_origin), n);
            v.position = sub3(v.position, scale3(n, 2.0 * dist));
        }
        self.flip_all_winding();
    }

    /// Returns an independent deep copy of this mesh.
    pub fn duplicate(&self) -> Self {
        self.clone()
    }

    /// Clips the mesh against the plane `(plane_origin, plane_normal)`, discarding geometry on
    /// the negative side (`dot(p - plane_origin, n) < 0`) and splitting straddling triangles.
    ///
    /// When `cap_cut` is `true`, closed cut boundary loops lying on the plane are triangulated
    /// to cap the cross-section.
    pub fn plane_cut(
        &self,
        plane_origin: [f64; 3],
        plane_normal: [f64; 3],
        cap_cut: bool,
    ) -> HalfEdgeMesh {
        if !plane_origin[0].is_finite()
            || !plane_origin[1].is_finite()
            || !plane_origin[2].is_finite()
        {
            return self.clone();
        }
        let Some(n) = normalize3(plane_normal) else {
            return self.clone();
        };

        let (orig_verts, orig_tris) = self.to_indexed_triangles();
        let dists: Vec<f64> = orig_verts
            .iter()
            .map(|&p| dot3(sub3(p, plane_origin), n))
            .collect();

        let eps = 1e-12_f64;
        let mut out_verts = orig_verts.clone();
        let mut out_tris: Vec<[usize; 3]> = Vec::with_capacity(orig_tris.len());
        let mut edge_split_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();

        let mut split_edge = |u: usize, v: usize, verts: &mut Vec<[f64; 3]>| -> usize {
            let key = canonical_edge(u, v);
            if let Some(&idx) = edge_split_cache.get(&key) {
                return idx;
            }
            let du = dists[u];
            let dv = dists[v];
            let denom = du - dv;
            let t = if denom.abs() > GEOM_EPS {
                (du / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pu = orig_verts[u];
            let pv = orig_verts[v];
            let p_int = add3(pu, scale3(sub3(pv, pu), t));
            let idx = verts.len();
            verts.push(p_int);
            edge_split_cache.insert(key, idx);
            idx
        };

        for &[i0, i1, i2] in &orig_tris {
            let d = [dists[i0], dists[i1], dists[i2]];
            let inside = [d[0] >= -eps, d[1] >= -eps, d[2] >= -eps];
            let in_count = inside.iter().filter(|&&b| b).count();

            match in_count {
                0 => {}
                3 => {
                    out_tris.push([i0, i1, i2]);
                }
                1 => {
                    let rot = if inside[0] {
                        [i0, i1, i2]
                    } else if inside[1] {
                        [i1, i2, i0]
                    } else {
                        [i2, i0, i1]
                    };
                    let [a, b, c] = rot;
                    if dists[a] > eps {
                        let v_ab = split_edge(a, b, &mut out_verts);
                        let v_ac = split_edge(a, c, &mut out_verts);
                        if a != v_ab && v_ab != v_ac && v_ac != a {
                            out_tris.push([a, v_ab, v_ac]);
                        }
                    }
                }
                2 => {
                    let rot = if !inside[2] {
                        [i0, i1, i2]
                    } else if !inside[0] {
                        [i1, i2, i0]
                    } else {
                        [i2, i0, i1]
                    };
                    let [a, b, c] = rot;
                    let a_pos = dists[a] > eps;
                    let b_pos = dists[b] > eps;
                    match (a_pos, b_pos) {
                        (false, false) => {}
                        (false, true) => {
                            let v_bc = split_edge(b, c, &mut out_verts);
                            if a != b && b != v_bc && v_bc != a {
                                out_tris.push([a, b, v_bc]);
                            }
                        }
                        (true, false) => {
                            let v_ac = split_edge(a, c, &mut out_verts);
                            if a != b && b != v_ac && v_ac != a {
                                out_tris.push([a, b, v_ac]);
                            }
                        }
                        (true, true) => {
                            let v_bc = split_edge(b, c, &mut out_verts);
                            let v_ac = split_edge(a, c, &mut out_verts);
                            if a != b && b != v_bc && v_bc != a {
                                out_tris.push([a, b, v_bc]);
                            }
                            if a != v_bc && v_bc != v_ac && v_ac != a {
                                out_tris.push([a, v_bc, v_ac]);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let (compact_v, compact_t) = compact_mesh(&out_verts, &out_tris);
        let Ok(clipped) = Self::from_indexed_triangles(&compact_v, &compact_t) else {
            return Self::from_indexed_triangles(&[], &[]).unwrap_or_else(|_| self.clone());
        };

        if !cap_cut || clipped.face_count() == 0 {
            return clipped;
        }

        let loops = clipped.boundary_loops();
        if loops.is_empty() {
            return clipped;
        }

        let (mut cap_verts, mut cap_tris) = clipped.to_indexed_triangles();
        let plane_tol = 1e-6_f64;
        let cap_normal_expected = scale3(n, -1.0);
        let mut added_any = false;

        for b_loop in loops {
            let on_plane = b_loop
                .iter()
                .all(|&vi| dot3(sub3(cap_verts[vi], plane_origin), n).abs() <= plane_tol);
            if !on_plane || b_loop.len() < 3 {
                continue;
            }
            let mut rev_loop = b_loop;
            rev_loop.reverse();

            let mut loop_tris = match ear_clip_3d_loop(&cap_verts, &rev_loop) {
                Ok(tris) if !tris.is_empty() => tris,
                _ => {
                    // Fan cap fallback from loop centroid.
                    let mut center = [0.0; 3];
                    for &vi in &rev_loop {
                        center = add3(center, cap_verts[vi]);
                    }
                    center = scale3(center, 1.0 / (rev_loop.len() as f64));
                    let c_idx = cap_verts.len();
                    cap_verts.push(center);
                    let m = rev_loop.len();
                    let mut fan = Vec::with_capacity(m);
                    for i in 0..m {
                        fan.push([c_idx, rev_loop[i], rev_loop[(i + 1) % m]]);
                    }
                    fan
                }
            };

            // Verify cap triangle normals align with `-plane_normal`.
            let mut align_sum = 0.0_f64;
            for &[a, b, c] in &loop_tris {
                if let Some(tn) = tri_normal(cap_verts[a], cap_verts[b], cap_verts[c]) {
                    align_sum += dot3(tn, cap_normal_expected);
                }
            }
            if align_sum < 0.0 {
                for t in &mut loop_tris {
                    t.swap(1, 2);
                }
            }

            cap_tris.extend(loop_tris);
            added_any = true;
        }

        if !added_any {
            return clipped;
        }

        Self::from_indexed_triangles(&cap_verts, &cap_tris).unwrap_or(clipped)
    }

    /// Applies volume-preserving Taubin `lambda | mu` Laplacian fairing for `iterations` steps.
    ///
    /// Boundary vertices on open meshes remain fixed; all vertices on closed meshes are smoothed.
    pub fn taubin_smooth(&mut self, iterations: usize, lambda: f64, mu: f64) {
        if iterations == 0 || !lambda.is_finite() || !mu.is_finite() || self.vertex_count() == 0 {
            return;
        }

        let nv = self.vertex_count();
        let half_edges = self.half_edges();
        let mut neighbors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nv];
        let mut is_boundary = vec![false; nv];

        for he in half_edges {
            let u = he.origin;
            let v = half_edges[he.next].origin;
            neighbors[u].insert(v);
            neighbors[v].insert(u);
            if he.twin.is_none() {
                is_boundary[u] = true;
                is_boundary[v] = true;
            }
        }

        let adj: Vec<Vec<usize>> = neighbors
            .into_iter()
            .map(|set| set.into_iter().collect())
            .collect();

        let mut pos: Vec<[f64; 3]> = self.vertices().iter().map(|v| v.position).collect();
        let mut next_pos = pos.clone();

        let laplacian_step = |src: &[[f64; 3]], dst: &mut [[f64; 3]], factor: f64| {
            for i in 0..nv {
                if is_boundary[i] || adj[i].is_empty() {
                    dst[i] = src[i];
                    continue;
                }
                let mut avg = [0.0; 3];
                for &nb in &adj[i] {
                    avg = add3(avg, src[nb]);
                }
                avg = scale3(avg, 1.0 / (adj[i].len() as f64));
                let delta = sub3(avg, src[i]);
                dst[i] = add3(src[i], scale3(delta, factor));
            }
        };

        for _ in 0..iterations {
            laplacian_step(&pos, &mut next_pos, lambda);
            laplacian_step(&next_pos, &mut pos, mu);
        }

        for (v, p) in self.vertices_mut().iter_mut().zip(pos) {
            v.position = p;
        }
    }

    /// Removes non-manifold fin, duplicate, and pincher triangles cleanly and returns the count
    /// of removed triangles.
    pub fn remove_non_manifold_fins(&mut self) -> usize {
        if self.face_count() == 0 {
            return 0;
        }

        let (verts, tris) = self.to_indexed_triangles();
        let n_faces = tris.len();
        let mut active = vec![true; n_faces];
        let mut removed = 0usize;

        // Pass 1: Remove exact duplicate triangles (same sorted vertex triple).
        let mut seen_tris: BTreeSet<[usize; 3]> = BTreeSet::new();
        for (fi, &tri) in tris.iter().enumerate() {
            let mut key = tri;
            key.sort_unstable();
            if !seen_tris.insert(key) {
                active[fi] = false;
                removed += 1;
            }
        }

        // Precompute triangle areas for deterministic fin tie-breaking.
        let areas: Vec<f64> = tris
            .iter()
            .map(|&t| tri_area(verts[t[0]], verts[t[1]], verts[t[2]]))
            .collect();

        // Pass 2: Iteratively prune fin/bridge triangles incident to edges with degree > 2.
        loop {
            let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (fi, &tri) in tris.iter().enumerate() {
                if !active[fi] {
                    continue;
                }
                for k in 0..3 {
                    let key = canonical_edge(tri[k], tri[(k + 1) % 3]);
                    edge_faces.entry(key).or_default().push(fi);
                }
            }

            let mut candidates: BTreeSet<usize> = BTreeSet::new();
            for incidents in edge_faces.values() {
                if incidents.len() > 2 {
                    for &fi in incidents {
                        candidates.insert(fi);
                    }
                }
            }
            if candidates.is_empty() {
                break;
            }

            // Pick the most fin-like triangle: most boundary edges, fewest manifold edges,
            // most non-manifold edges, smallest area, highest face index.
            let mut worst_face: Option<(usize, usize, usize, usize, f64)> = None;
            for fi in candidates {
                let tri = tris[fi];
                let mut boundary_edges = 0usize;
                let mut manifold_edges = 0usize;
                let mut non_manifold_edges = 0usize;
                for k in 0..3 {
                    let key = canonical_edge(tri[k], tri[(k + 1) % 3]);
                    let deg = edge_faces.get(&key).map_or(0, Vec::len);
                    match deg {
                        1 => boundary_edges += 1,
                        2 => manifold_edges += 1,
                        d if d > 2 => non_manifold_edges += 1,
                        _ => {}
                    }
                }
                let cand = (
                    fi,
                    boundary_edges,
                    manifold_edges,
                    non_manifold_edges,
                    areas[fi],
                );
                let replace = match worst_face {
                    None => true,
                    Some((w_fi, w_bnd, w_man, w_nm, w_area)) => {
                        boundary_edges
                            .cmp(&w_bnd)
                            .then_with(|| w_man.cmp(&manifold_edges))
                            .then_with(|| non_manifold_edges.cmp(&w_nm))
                            .then_with(|| w_area.total_cmp(&areas[fi]))
                            .then_with(|| fi.cmp(&w_fi))
                            == Ordering::Greater
                    }
                };
                if replace {
                    worst_face = Some(cand);
                }
            }

            if let Some((drop_fi, _, _, _, _)) = worst_face {
                active[drop_fi] = false;
                removed += 1;
            } else {
                break;
            }
        }

        // Pass 3: Prune non-manifold pincher vertex fans (keep the largest fan at each vertex).
        loop {
            let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            let mut vert_faces: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (fi, &tri) in tris.iter().enumerate() {
                if !active[fi] {
                    continue;
                }
                for k in 0..3 {
                    vert_faces.entry(tri[k]).or_default().push(fi);
                    let key = canonical_edge(tri[k], tri[(k + 1) % 3]);
                    edge_faces.entry(key).or_default().push(fi);
                }
            }

            let mut to_remove: BTreeSet<usize> = BTreeSet::new();
            for (&vi, f_list) in &vert_faces {
                if f_list.len() <= 1 {
                    continue;
                }
                let face_set: BTreeSet<usize> = f_list.iter().copied().collect();
                let mut visited: BTreeSet<usize> = BTreeSet::new();
                let mut fans: Vec<Vec<usize>> = Vec::new();

                for &start_f in f_list {
                    if !visited.insert(start_f) {
                        continue;
                    }
                    let mut fan = Vec::new();
                    let mut queue = VecDeque::new();
                    queue.push_back(start_f);
                    while let Some(f) = queue.pop_front() {
                        fan.push(f);
                        let tri = tris[f];
                        for k in 0..3 {
                            let u = tri[k];
                            let v = tri[(k + 1) % 3];
                            if u != vi && v != vi {
                                continue;
                            }
                            if let Some(inc) = edge_faces.get(&canonical_edge(u, v)) {
                                for &nf in inc {
                                    if nf != f && face_set.contains(&nf) && visited.insert(nf) {
                                        queue.push_back(nf);
                                    }
                                }
                            }
                        }
                    }
                    fans.push(fan);
                }

                if fans.len() > 1 {
                    // Keep the fan with most faces, then largest area, then lowest min face index.
                    let mut best_idx = 0usize;
                    for idx in 1..fans.len() {
                        let best_area: f64 = fans[best_idx].iter().map(|&f| areas[f]).sum();
                        let cur_area: f64 = fans[idx].iter().map(|&f| areas[f]).sum();
                        let best_min = fans[best_idx].iter().copied().min().unwrap_or(usize::MAX);
                        let cur_min = fans[idx].iter().copied().min().unwrap_or(usize::MAX);
                        let cmp = fans[idx]
                            .len()
                            .cmp(&fans[best_idx].len())
                            .then_with(|| cur_area.total_cmp(&best_area))
                            .then_with(|| best_min.cmp(&cur_min));
                        if cmp == Ordering::Greater {
                            best_idx = idx;
                        }
                    }
                    for (idx, fan) in fans.iter().enumerate() {
                        if idx != best_idx {
                            for &f in fan {
                                to_remove.insert(f);
                            }
                        }
                    }
                }
            }

            if to_remove.is_empty() {
                break;
            }
            for fi in to_remove {
                if active[fi] {
                    active[fi] = false;
                    removed += 1;
                }
            }
        }

        if removed > 0 {
            let kept: Vec<[usize; 3]> = tris
                .into_iter()
                .enumerate()
                .filter_map(|(fi, tri)| active[fi].then_some(tri))
                .collect();
            let (compact_v, compact_t) = compact_mesh(&verts, &kept);
            if let Ok(rebuilt) = Self::from_indexed_triangles(&compact_v, &compact_t) {
                *self = rebuilt;
            }
        }

        removed
    }

    /// Prepares a noisy scanned mesh for downstream segmentation and B-Rep reconstruction by
    /// running tolerant vertex welding, degenerate triangle removal, non-manifold fin removal,
    /// and consistent outward orientation.
    pub fn prepare_scan_mesh(&mut self, weld_tol_mm: f64) -> ScanPrepReport {
        let tol = if weld_tol_mm.is_finite() && weld_tol_mm >= 0.0 {
            weld_tol_mm
        } else {
            0.0
        };

        let mut welded_vertices = 0usize;
        if let Ok((welded, count)) = self.weld_vertices(tol) {
            *self = welded;
            welded_vertices = count;
        }

        let mut removed_degenerate_faces = 0usize;
        if let Ok((clean, count)) = self.remove_degenerate_triangles(GEOM_EPS) {
            *self = clean;
            removed_degenerate_faces = count;
        }

        let removed_non_manifold_fins = self.remove_non_manifold_fins();

        let mut flipped_faces = 0usize;
        if let Ok((oriented, count)) = self.orient_consistently_outward() {
            *self = oriented;
            flipped_faces = count;
        }

        ScanPrepReport {
            welded_vertices,
            removed_degenerate_faces,
            removed_non_manifold_fins,
            flipped_faces,
        }
    }

    fn flip_all_winding(&mut self) {
        let (verts, mut tris) = self.to_indexed_triangles();
        for t in &mut tris {
            t.swap(1, 2);
        }
        if let Ok(rebuilt) = Self::from_indexed_triangles(&verts, &tris) {
            *self = rebuilt;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use crate::error::MeshError;
    use crate::half_edge::norm3;

    #[test]
    fn scan_ops_transform_plane_cut_and_taubin_smooth() -> Result<(), MeshError> {
        // 1. Exact translate, rotate, scale_xyz, mirror, and duplicate volume scaling.
        let base = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 3.0, 4.0])?;
        let base_vol = base.signed_volume();
        assert!((base_vol - 24.0).abs() < 1e-12);

        let mut copy = base.duplicate();
        copy.translate([10.0, -5.0, 2.5]);
        assert!((copy.signed_volume() - base_vol).abs() < 1e-12);
        copy.rotate([10.0, -5.0, 2.5], [0.0, 0.0, 1.0], FRAC_PI_2);
        assert!((copy.signed_volume() - base_vol).abs() < 1e-10);

        copy.scale_xyz([10.0, -5.0, 2.5], [2.0, 0.5, 3.0]);
        assert!(
            (copy.signed_volume() - base_vol * 3.0).abs() < 1e-9,
            "expected scaled volume {}, got {}",
            base_vol * 3.0,
            copy.signed_volume()
        );

        let vol_before_mirror = copy.signed_volume();
        copy.mirror([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(copy.is_watertight());
        assert!(
            (copy.signed_volume() - vol_before_mirror).abs() < 1e-9,
            "mirror must preserve positive signed volume: expected {}, got {}",
            vol_before_mirror,
            copy.signed_volume()
        );

        // 2. Plane cut at z = 1.0 on [0,2]x[0,3]x[0,4] keeps z in [1, 4] (volume = 2*3*3 = 18).
        let cut_capped = base.plane_cut([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], true);
        assert!(
            cut_capped.is_watertight(),
            "capped plane_cut must be watertight"
        );
        assert!(
            (cut_capped.signed_volume() - 18.0).abs() < 1e-9,
            "expected cut volume 18.0, got {}",
            cut_capped.signed_volume()
        );
        for v in cut_capped.vertices() {
            assert!(
                v.position[2] >= 1.0 - 1e-9 && v.position[2] <= 4.0 + 1e-9,
                "cut vertex out of z bounds [1, 4]: {:?}",
                v.position
            );
        }

        let cut_open = base.plane_cut([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], false);
        assert!(!cut_open.is_watertight(), "uncapped plane_cut must be open");
        assert_eq!(cut_open.boundary_loops().len(), 1);

        // 3. Taubin smoothing reduces radial noise on a sphere without volume shrinkage.
        let radius = 10.0_f64;
        let clean_sphere = HalfEdgeMesh::icosphere_mesh([0.0, 0.0, 0.0], radius, 2)?;
        let clean_vol = clean_sphere.signed_volume();
        let (mut noisy_verts, tris) = clean_sphere.to_indexed_triangles();
        for (i, p) in noisy_verts.iter_mut().enumerate() {
            // Deterministic high-frequency alternating radial noise (+/- 0.3 mm).
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let r = norm3(*p);
            let scale = (r + 0.3 * sign) / r;
            *p = scale3(*p, scale);
        }
        let mut noisy = HalfEdgeMesh::from_indexed_triangles(&noisy_verts, &tris)?;

        let radial_rms = |m: &HalfEdgeMesh| -> f64 {
            let sum_sq: f64 = m
                .vertices()
                .iter()
                .map(|v| {
                    let e = norm3(v.position) - radius;
                    e * e
                })
                .sum();
            (sum_sq / (m.vertex_count() as f64)).sqrt()
        };

        let rms_before = radial_rms(&noisy);
        noisy.taubin_smooth(10, 0.33, -0.34);
        let rms_after = radial_rms(&noisy);
        let vol_after = noisy.signed_volume();

        assert!(
            rms_after < rms_before * 0.5,
            "Taubin smooth should reduce radial noise by >50%: before={rms_before}, after={rms_after}"
        );
        let rel_vol_err = (vol_after - clean_vol).abs() / clean_vol;
        assert!(
            rel_vol_err < 0.02,
            "Taubin smooth should preserve volume within 2%: clean={clean_vol}, after={vol_after}"
        );
        Ok(())
    }
}
