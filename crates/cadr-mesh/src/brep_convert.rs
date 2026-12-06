//! Planar-region clustering and exact mesh-to-B-Rep solid reconstruction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr_brep::{BrepModel, Curve, FaceId, SewConfig, SolidId, Surface, sew_faces};

use crate::error::MeshError;
use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, cross3, dot3, norm3, normalize3, orthonormal_basis,
    polygon_signed_area_2d, scale3, sub3, tri_area, tri_normal,
};

/// Clusters coplanar triangles of a closed manifold `mesh` within `angle_tol_deg` degrees,
/// extracts simplified planar boundary loops, builds exact `Surface::Plane` B-Rep faces,
/// and sews them into a closed watertight [`SolidId`].
pub fn mesh_to_brep(
    mesh: &HalfEdgeMesh,
    angle_tol_deg: f64,
) -> Result<(BrepModel, SolidId), MeshError> {
    if !mesh.is_watertight() {
        return Err(MeshError::NonManifold(
            "mesh_to_brep requires a closed manifold triangle mesh".to_string(),
        ));
    }
    if !angle_tol_deg.is_finite() || !(0.0..89.0).contains(&angle_tol_deg) {
        return Err(MeshError::InvalidInput(format!(
            "angle_tol_deg must be in [0, 89), got {angle_tol_deg}"
        )));
    }

    let n_faces = mesh.face_count();
    let vertices = mesh.vertices();
    let half_edges = mesh.half_edges();
    let faces = mesh.faces();

    // Compute bounding box diagonal for plane distance tolerance.
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for v in vertices {
        for k in 0..3 {
            bmin[k] = bmin[k].min(v.position[k]);
            bmax[k] = bmax[k].max(v.position[k]);
        }
    }
    let bbox_diag = norm3(sub3(bmax, bmin)).max(1.0);
    let angle_tol_rad = angle_tol_deg.to_radians();
    let cos_tol = angle_tol_rad.cos();
    let sin_tol = angle_tol_rad.sin().max(1e-6);
    let plane_dist_tol = (1e-5 * bbox_diag).max(1e-7);

    // Precompute face normals, areas, and centroids.
    let mut face_normals = Vec::with_capacity(n_faces);
    let mut face_areas = Vec::with_capacity(n_faces);
    let mut face_centroids = Vec::with_capacity(n_faces);
    for f in faces {
        let [i0, i1, i2] = mesh.face_vertices(f.half_edge);
        let p0 = vertices[i0].position;
        let p1 = vertices[i1].position;
        let p2 = vertices[i2].position;
        let n = tri_normal(p0, p1, p2).ok_or_else(|| {
            MeshError::DegenerateGeometry("mesh contains a degenerate triangle".to_string())
        })?;
        face_normals.push(n);
        face_areas.push(tri_area(p0, p1, p2));
        face_centroids.push(scale3(add3(add3(p0, p1), p2), 1.0 / 3.0));
    }

    // Step 1: Deterministic BFS planar-region clustering.
    let mut face_cluster: Vec<Option<usize>> = vec![None; n_faces];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for seed in 0..n_faces {
        if face_cluster[seed].is_some() {
            continue;
        }
        let cid = clusters.len();
        let seed_n = face_normals[seed];
        let seed_p = face_centroids[seed];

        let mut members = Vec::new();
        let mut queue = VecDeque::new();
        face_cluster[seed] = Some(cid);
        queue.push_back(seed);

        while let Some(f) = queue.pop_front() {
            members.push(f);
            let h0 = faces[f].half_edge;
            let hes = [h0, half_edges[h0].next, half_edges[h0].prev];
            for he_idx in hes {
                if let Some(twin) = half_edges[he_idx].twin {
                    let nf = half_edges[twin].face;
                    if face_cluster[nf].is_some() {
                        continue;
                    }
                    let nn = face_normals[nf];
                    if dot3(seed_n, nn) < cos_tol || dot3(face_normals[f], nn) < cos_tol {
                        continue;
                    }
                    let [a, b, c] = mesh.face_vertices(faces[nf].half_edge);
                    let d_max = dot3(sub3(vertices[a].position, seed_p), seed_n)
                        .abs()
                        .max(dot3(sub3(vertices[b].position, seed_p), seed_n).abs())
                        .max(dot3(sub3(vertices[c].position, seed_p), seed_n).abs());
                    if d_max > plane_dist_tol {
                        continue;
                    }
                    face_cluster[nf] = Some(cid);
                    queue.push_back(nf);
                }
            }
        }

        clusters.push(members);
    }

    let face_cluster_id: Vec<usize> = face_cluster
        .into_iter()
        .map(|opt| opt.unwrap_or(0))
        .collect();

    // Count distinct clusters incident to each mesh vertex so true B-Rep corner vertices
    // (shared by >= 3 planar regions) are never collapsed during collinear simplification.
    let mut vert_clusters: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); vertices.len()];
    for (fi, f) in faces.iter().enumerate() {
        let cid = face_cluster_id[fi];
        for vi in mesh.face_vertices(f.half_edge) {
            vert_clusters[vi].insert(cid);
        }
    }

    // Step 2: Build exact planar B-Rep faces for each cluster.
    let mut model = BrepModel::new();
    let (_, staging_shell) = model.create_solid_shell();
    let mut face_ids: Vec<FaceId> = Vec::with_capacity(clusters.len());

    for (cid, members) in clusters.iter().enumerate() {
        // Area-weighted plane origin and normal.
        let mut area_sum = 0.0_f64;
        let mut n_acc = [0.0_f64; 3];
        let mut p_acc = [0.0_f64; 3];
        for &fi in members {
            let a = face_areas[fi];
            area_sum += a;
            n_acc = add3(n_acc, scale3(face_normals[fi], a));
            p_acc = add3(p_acc, scale3(face_centroids[fi], a));
        }
        let plane_normal = normalize3(n_acc).ok_or_else(|| {
            MeshError::BrepConversionFailed(format!("cluster {cid} has degenerate normal"))
        })?;
        let plane_origin = scale3(p_acc, 1.0 / area_sum.max(GEOM_EPS));

        // Collect all directed boundary edges of this cluster.
        let mut boundary_next: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &fi in members {
            let h0 = faces[fi].half_edge;
            let hes = [h0, half_edges[h0].next, half_edges[h0].prev];
            for he_idx in hes {
                let he = half_edges[he_idx];
                let crosses = match he.twin {
                    Some(twin) => face_cluster_id[half_edges[twin].face] != cid,
                    None => true,
                };
                if crosses {
                    let dest = half_edges[he.next].origin;
                    boundary_next.entry(he.origin).or_default().push(dest);
                }
            }
        }

        // Chain directed boundary edges into closed loops.
        let raw_loops = chain_boundary_loops(&boundary_next);
        if raw_loops.is_empty() {
            return Err(MeshError::BrepConversionFailed(format!(
                "cluster {cid} produced no closed boundary loops"
            )));
        }

        // Simplify collinear chains while preserving corner vertices (cluster degree >= 3).
        let mut simplified_loops = Vec::with_capacity(raw_loops.len());
        for raw in raw_loops {
            let simp = simplify_collinear_loop(&raw, vertices, &vert_clusters, sin_tol);
            if simp.len() >= 3 {
                simplified_loops.push(simp);
            }
        }
        if simplified_loops.is_empty() {
            return Err(MeshError::BrepConversionFailed(format!(
                "cluster {cid} collapsed to empty loops after simplification"
            )));
        }

        // Classify outer loop (largest positive 2D area) vs inner hole loops.
        let (bx, mut by) = orthonormal_basis(plane_normal).ok_or_else(|| {
            MeshError::BrepConversionFailed("failed to build cluster plane basis".to_string())
        })?;
        if dot3(cross3(bx, by), plane_normal) < 0.0 {
            by = scale3(by, -1.0);
        }

        let mut loop_areas: Vec<(usize, f64)> = Vec::with_capacity(simplified_loops.len());
        for (li, ring) in simplified_loops.iter().enumerate() {
            let pts2d: Vec<[f64; 2]> = ring
                .iter()
                .map(|&vi| {
                    let d = sub3(vertices[vi].position, plane_origin);
                    [dot3(d, bx), dot3(d, by)]
                })
                .collect();
            loop_areas.push((li, polygon_signed_area_2d(&pts2d)));
        }

        let (outer_idx, _) = loop_areas
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| {
                MeshError::BrepConversionFailed(format!("cluster {cid} has no outer loop"))
            })?;

        let outer_coedges = build_loop_coedges(&mut model, &simplified_loops[outer_idx], vertices)?;
        let mut inner_coedges_list = Vec::new();
        for (li, ring) in simplified_loops.iter().enumerate() {
            if li == outer_idx {
                continue;
            }
            inner_coedges_list.push(build_loop_coedges(&mut model, ring, vertices)?);
        }
        let surf = Surface::plane(plane_origin, plane_normal)?;
        let fid = model.add_face_with_loops(
            staging_shell,
            surf,
            true,
            &outer_coedges,
            &inner_coedges_list,
        )?;
        face_ids.push(fid);
    }

    // Step 3: Sew planar faces into a closed watertight B-Rep solid.
    let sew_cfg = SewConfig::default();
    let report = sew_faces(&mut model, &face_ids, &sew_cfg)?;
    if report.solids.len() != 1 || !report.free_edges.is_empty() {
        return Err(MeshError::BrepConversionFailed(format!(
            "sewing produced {} solids and {} free edges",
            report.solids.len(),
            report.free_edges.len()
        )));
    }

    Ok((model, report.solids[0]))
}

fn chain_boundary_loops(next_map: &BTreeMap<usize, Vec<usize>>) -> Vec<Vec<usize>> {
    let mut used: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut loops = Vec::new();

    for (&start, dests) in next_map {
        for &first_next in dests {
            if !used.insert((start, first_next)) {
                continue;
            }
            let mut ring = vec![start];
            let mut curr = first_next;
            while curr != start {
                ring.push(curr);
                let next_opt = next_map
                    .get(&curr)
                    .and_then(|cands| cands.iter().copied().find(|&n| !used.contains(&(curr, n))));
                let Some(nxt) = next_opt else {
                    break;
                };
                used.insert((curr, nxt));
                curr = nxt;
            }
            if curr == start && ring.len() >= 3 {
                loops.push(ring);
            }
        }
    }

    loops
}

fn simplify_collinear_loop(
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    vert_clusters: &[BTreeSet<usize>],
    sin_tol: f64,
) -> Vec<usize> {
    let mut cur = ring.to_vec();
    let mut changed = true;
    while changed && cur.len() > 3 {
        changed = false;
        let n = cur.len();
        for i in 0..n {
            let v_curr = cur[i];
            if vert_clusters[v_curr].len() >= 3 {
                continue;
            }
            let v_prev = cur[(i + n - 1) % n];
            let v_next = cur[(i + 1) % n];
            let d1 = normalize3(sub3(vertices[v_curr].position, vertices[v_prev].position));
            let d2 = normalize3(sub3(vertices[v_next].position, vertices[v_curr].position));
            if let (Some(u1), Some(u2)) = (d1, d2)
                && dot3(u1, u2) > 0.0
                && norm3(cross3(u1, u2)) <= sin_tol
            {
                cur.remove(i);
                changed = true;
                break;
            }
        }
    }
    cur
}

fn build_loop_coedges(
    model: &mut BrepModel,
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
) -> Result<Vec<(cadr_brep::EdgeId, bool, Option<cadr_brep::Curve2d>)>, MeshError> {
    let n = ring.len();
    let mut brep_verts = Vec::with_capacity(n);
    for &vi in ring {
        brep_verts.push(model.add_vertex(vertices[vi].position)?);
    }
    let mut coedges = Vec::with_capacity(n);
    for i in 0..n {
        let p0 = vertices[ring[i]].position;
        let p1 = vertices[ring[(i + 1) % n]].position;
        let seg = sub3(p1, p0);
        let len = norm3(seg);
        if len <= GEOM_EPS {
            return Err(MeshError::DegenerateGeometry(
                "zero-length boundary edge in planar loop".to_string(),
            ));
        }
        let dir = scale3(seg, 1.0 / len);
        let eid = model.add_edge(
            brep_verts[i],
            brep_verts[(i + 1) % n],
            Curve::Line { origin: p0, dir },
            (0.0, len),
        );
        coedges.push((eid, true, None));
    }
    Ok(coedges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_to_brep_converts_box_mesh_into_6_face_watertight_solid() -> Result<(), MeshError> {
        let box_mesh = HalfEdgeMesh::box_mesh([1.0, -2.0, 0.5], [3.0, 4.0, 5.0])?;
        assert_eq!(box_mesh.face_count(), 12);

        let (model, solid_id) = mesh_to_brep(&box_mesh, 1.0)?;
        let report = model.check_manifold_and_euler(solid_id)?;

        assert_eq!(report.faces, 6);
        assert_eq!(report.vertices, 8);
        assert_eq!(report.edges, 12);
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert!(
            (report.volume - 60.0).abs() < 1e-9,
            "expected volume 60.0, got {}",
            report.volume
        );
        Ok(())
    }

    #[test]
    fn mesh_to_brep_converts_boolean_l_bracket_into_watertight_brep() -> Result<(), MeshError> {
        use crate::boolean::{MeshBooleanOp, mesh_boolean};

        let a = HalfEdgeMesh::box_mesh([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;
        let b = HalfEdgeMesh::box_mesh([1.0, 1.0, 0.0], [2.0, 2.0, 2.0])?;
        let diff = mesh_boolean(&a, &b, MeshBooleanOp::Difference)?;

        let (model, solid_id) = mesh_to_brep(&diff, 1.0)?;
        let report = model.check_manifold_and_euler(solid_id)?;

        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.faces, 8); // L-shaped extruded prism has 6 side walls + top + bottom = 8 faces.
        assert!(
            (report.volume - 6.0).abs() < 1e-6,
            "expected volume 6.0, got {}",
            report.volume
        );
        Ok(())
    }
}
