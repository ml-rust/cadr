//! Planar, analytic quadric, and freeform NURBS mesh-to-B-Rep solid reconstruction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr_brep::{BrepModel, Curve, Curve2d, FaceId, SewConfig, SolidId, Surface, sew_faces};
use cadr_nurbs::{NurbsCurve, NurbsCurve2d, basis_funs, find_span};

use crate::error::MeshError;
use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, cross3, dot3, norm3, normalize3, orthonormal_basis,
    polygon_signed_area_2d, scale3, sub3, tri_area, tri_normal,
};
use crate::surface_fit::{
    FitConfig, FittedSurface, MeshFaceGeom, MeshToBRepReport, NurbsUvMap,
    collect_cluster_boundary_edges, decompose_patch_into_disks, fit_analytic_patch, fit_circle_2d,
    fit_nurbs_patch, jacobi_eigen_3x3, segment_mesh, solve_linear_multi, vertex_cluster_incidence,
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

/// Segments a manifold triangle `mesh` into smooth regions via dihedral angle and curvature
/// clustering, fits analytic (`Plane`, `Cylinder`, `Sphere`, `Cone`, `Torus`) or freeform `Nurbs`
/// surfaces within `config.tolerance_mm`, and sews the resulting faces into a B-Rep model.
///
/// Returns `(model, solid_id, report)` where `solid_id` is `Some` and `report.watertight` is
/// `true` when sewing yields a single closed watertight solid with zero free edges. Open
/// manifold sheets return `solid_id = None` and `report.watertight = false` while still
/// populating all fitted faces in `model`.
pub fn mesh_to_brep_analytic(
    mesh: &HalfEdgeMesh,
    config: &FitConfig,
) -> Result<(BrepModel, Option<SolidId>, MeshToBRepReport), MeshError> {
    config.check()?;
    if mesh.face_count() == 0 {
        return Err(MeshError::NonManifold(
            "mesh_to_brep_analytic requires a non-empty manifold triangle mesh".to_string(),
        ));
    }

    // Prepare a working copy so noisy scans with cracks, degenerate triangles, or non-manifold
    // fin triangles are cleaned deterministically before segmentation.
    let mut work_mesh = mesh.duplicate();
    let _prep = work_mesh.prepare_scan_mesh(config.weld_tolerance_mm);
    let mesh = &work_mesh;

    let stats = mesh.stats();
    if !stats.is_manifold || mesh.face_count() == 0 {
        return Err(MeshError::NonManifold(
            "mesh_to_brep_analytic requires a non-empty manifold triangle mesh".to_string(),
        ));
    }

    let geom = MeshFaceGeom::compute(mesh)?;
    let (raw_clusters, _) = segment_mesh(mesh, &geom, config);
    let vertices = mesh.vertices();

    // Fit analytic primitives first; decompose non-analytic patches with > 90 deg normal spread
    // or multiple boundary loops into genus-0 single-boundary disks before harmonic-UV NURBS fit.
    let mut clusters: Vec<Vec<usize>> = Vec::with_capacity(raw_clusters.len());
    let mut fitted_patches: Vec<FittedSurface> = Vec::with_capacity(raw_clusters.len());
    for members in raw_clusters {
        if let Some(analytic) = fit_analytic_patch(mesh, &geom, &members, config)? {
            clusters.push(members);
            fitted_patches.push(analytic);
        } else {
            let disks = decompose_patch_into_disks(mesh, &geom, &members);
            for disk in disks {
                let fit = fit_nurbs_patch(mesh, &geom, &disk, config)?;
                clusters.push(disk);
                fitted_patches.push(fit);
            }
        }
    }

    let mut face_cluster_id = vec![0usize; mesh.face_count()];
    for (cid, members) in clusters.iter().enumerate() {
        for &fi in members {
            face_cluster_id[fi] = cid;
        }
    }
    let vert_clusters = vertex_cluster_incidence(mesh, &face_cluster_id);

    let mut report = MeshToBRepReport {
        plane_count: 0,
        cylinder_count: 0,
        sphere_count: 0,
        cone_count: 0,
        torus_count: 0,
        nurbs_count: 0,
        max_fit_error_mm: 0.0,
        watertight: false,
    };
    let mut curved_clusters = BTreeSet::new();
    for (cid, fit) in fitted_patches.iter().enumerate() {
        report.max_fit_error_mm = report.max_fit_error_mm.max(fit.max_error);
        match &fit.surface {
            Surface::Plane { .. } => report.plane_count += 1,
            Surface::Cylinder { .. } => {
                report.cylinder_count += 1;
                curved_clusters.insert(cid);
            }
            Surface::Sphere { .. } => {
                report.sphere_count += 1;
                curved_clusters.insert(cid);
            }
            Surface::Cone { .. } => {
                report.cone_count += 1;
                curved_clusters.insert(cid);
            }
            Surface::Nurbs(_) => {
                report.nurbs_count += 1;
                curved_clusters.insert(cid);
            }
            Surface::Torus { .. } => {
                report.torus_count += 1;
                curved_clusters.insert(cid);
            }
        }
    }

    let mut model = BrepModel::new();
    let (_, staging_shell) = model.create_solid_shell();
    let mut face_ids: Vec<FaceId> = Vec::with_capacity(clusters.len());

    // Extract all cluster boundary loops up front and detect exact circular rims on
    // Cylinder / Cone interfaces so both adjacent faces emit matching Curve::Circle edges.
    let mut cluster_loops: Vec<Vec<Vec<usize>>> = Vec::with_capacity(clusters.len());
    let mut rim_circles: BTreeMap<BTreeSet<usize>, RimCircle> = BTreeMap::new();
    let rim_tol = (config.tolerance_mm * 2.0).max(1e-4);

    for (cid, (members, fit)) in clusters.iter().zip(fitted_patches.iter()).enumerate() {
        let boundary_next = collect_cluster_boundary_edges(mesh, members, &face_cluster_id, cid);
        let raw_loops = chain_boundary_loops(&boundary_next);
        if matches!(fit.surface, Surface::Cylinder { .. } | Surface::Cone { .. }) {
            for ring in &raw_loops {
                if let Some(rim) = detect_rim_circle(ring, vertices, &fit.surface, rim_tol)? {
                    let key: BTreeSet<usize> = ring.iter().copied().collect();
                    rim_circles.insert(key, rim);
                }
            }
        }
        cluster_loops.push(raw_loops);
    }

    // Tight collinearity threshold for planar boundary simplification so curved rims stay intact.
    let planar_sin_tol = 1e-3_f64;
    let curve_ctx = CurvedTrimContext {
        vert_clusters: &vert_clusters,
        corner_cos: config.feature_angle_deg.to_radians().cos(),
        tol: (config.tolerance_mm * 0.25).max(1e-4),
        bbox_diag: geom.bbox_diag,
    };

    for (cid, (raw_loops, fit)) in cluster_loops.iter().zip(fitted_patches.iter()).enumerate() {
        let fid = match &fit.surface {
            Surface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } if raw_loops.is_empty() => build_closed_sphere_face(
                &mut model,
                staging_shell,
                *center,
                *axis,
                *ref_dir,
                *radius,
                fit.sense,
            )?,
            Surface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } if raw_loops.is_empty() => build_closed_torus_face(
                &mut model,
                staging_shell,
                *center,
                *axis,
                *ref_dir,
                *major_radius,
                *minor_radius,
                fit.sense,
            )?,
            Surface::Cylinder { .. } if raw_loops.len() == 2 => {
                let key_a: BTreeSet<usize> = raw_loops[0].iter().copied().collect();
                let key_b: BTreeSet<usize> = raw_loops[1].iter().copied().collect();
                if let (Some(&rim_a), Some(&rim_b)) =
                    (rim_circles.get(&key_a), rim_circles.get(&key_b))
                {
                    build_exact_cylinder_face(
                        &mut model,
                        staging_shell,
                        &fit.surface,
                        fit.sense,
                        rim_a,
                        rim_b,
                    )?
                } else {
                    build_seamed_cylinder_face(
                        &mut model,
                        staging_shell,
                        &fit.surface,
                        fit.sense,
                        &raw_loops[0],
                        &raw_loops[1],
                        vertices,
                    )?
                }
            }
            Surface::Cone { .. } if raw_loops.len() == 1 => {
                let key: BTreeSet<usize> = raw_loops[0].iter().copied().collect();
                if let Some(&rim) = rim_circles.get(&key) {
                    build_exact_cone_face(&mut model, staging_shell, &fit.surface, fit.sense, rim)?
                } else {
                    build_cone_face(
                        &mut model,
                        staging_shell,
                        &fit.surface,
                        fit.sense,
                        &raw_loops[0],
                        vertices,
                        &curve_ctx,
                    )?
                }
            }
            Surface::Plane {
                origin,
                normal,
                u_axis,
                v_axis,
            } => {
                if raw_loops.is_empty() {
                    return Err(MeshError::BrepConversionFailed(format!(
                        "planar cluster {cid} produced no closed boundary loops"
                    )));
                }
                let mut loop_areas: Vec<(usize, f64)> = Vec::with_capacity(raw_loops.len());
                for (li, ring) in raw_loops.iter().enumerate() {
                    let pts2d: Vec<[f64; 2]> = ring
                        .iter()
                        .map(|&vi| {
                            let d = sub3(vertices[vi].position, *origin);
                            [dot3(d, *u_axis), dot3(d, *v_axis)]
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

                let face_normal = if fit.sense {
                    *normal
                } else {
                    scale3(*normal, -1.0)
                };
                let build_plane_loop = |model: &mut BrepModel,
                                        ring: &[usize],
                                        is_outer: bool|
                 -> Result<
                    Vec<(cadr_brep::EdgeId, bool, Option<Curve2d>)>,
                    MeshError,
                > {
                    let key: BTreeSet<usize> = ring.iter().copied().collect();
                    if let Some(&rim) = rim_circles.get(&key) {
                        let p_start = add3(rim.center, scale3(rim.ref_dir, rim.radius));
                        let v_start = model.add_vertex(p_start)?;
                        let c_rim =
                            Curve::circle(rim.center, rim.axis, Some(rim.ref_dir), rim.radius)?;
                        let e_rim = model.add_edge(v_start, v_start, c_rim, (0.0, TAU));
                        let aligned = dot3(rim.axis, face_normal) >= 0.0;
                        let ce_sense = if is_outer { aligned } else { !aligned };
                        return Ok(vec![(e_rim, ce_sense, None)]);
                    }
                    let touches_curved = ring.iter().any(|&vi| {
                        vert_clusters[vi]
                            .iter()
                            .any(|other| curved_clusters.contains(other))
                    });
                    if touches_curved {
                        return build_curved_loop_coedges(
                            model,
                            ring,
                            vertices,
                            &curve_ctx,
                            None::<&dyn Fn([f64; 3]) -> Result<[f64; 2], MeshError>>,
                            false,
                            false,
                        );
                    }
                    let simp = simplify_collinear_loop_preserving_curved(
                        ring,
                        vertices,
                        &vert_clusters,
                        &curved_clusters,
                        planar_sin_tol,
                    );
                    if simp.len() < 3 {
                        return Err(MeshError::BrepConversionFailed(format!(
                            "planar cluster {cid} collapsed to degenerate loop"
                        )));
                    }
                    build_loop_coedges(model, &simp, vertices)
                };

                let outer_coedges = build_plane_loop(&mut model, &raw_loops[outer_idx], true)?;
                let mut inner_coedges_list = Vec::new();
                for (li, ring) in raw_loops.iter().enumerate() {
                    if li == outer_idx {
                        continue;
                    }
                    inner_coedges_list.push(build_plane_loop(&mut model, ring, false)?);
                }
                let surf = Surface::plane(*origin, *normal)?;
                model.add_face_with_loops(
                    staging_shell,
                    surf,
                    fit.sense,
                    &outer_coedges,
                    &inner_coedges_list,
                )?
            }
            Surface::Nurbs(_) => {
                if raw_loops.is_empty() {
                    return Err(MeshError::BrepConversionFailed(format!(
                        "NURBS cluster {cid} produced no closed boundary loops"
                    )));
                }
                let uv_map = fit.nurbs_uv.as_ref().ok_or_else(|| {
                    MeshError::BrepConversionFailed(format!(
                        "NURBS cluster {cid} missing harmonic UV map"
                    ))
                })?;
                build_nurbs_face(
                    &mut model,
                    staging_shell,
                    fit.surface.clone(),
                    fit.sense,
                    raw_loops,
                    vertices,
                    uv_map,
                    &curve_ctx,
                )?
            }
            _ => {
                if raw_loops.is_empty() {
                    return Err(MeshError::BrepConversionFailed(format!(
                        "curved cluster {cid} produced no closed boundary loops"
                    )));
                }
                let periodic_u = matches!(
                    fit.surface,
                    Surface::Cylinder { .. }
                        | Surface::Cone { .. }
                        | Surface::Sphere { .. }
                        | Surface::Torus { .. }
                );
                let periodic_v = matches!(fit.surface, Surface::Torus { .. });
                let uv_proj = |p: [f64; 3]| -> Result<[f64; 2], MeshError> {
                    let (u, v) = fit.surface.uv_project(p)?;
                    Ok([u, v])
                };
                let outer_coedges = build_curved_loop_coedges(
                    &mut model,
                    &raw_loops[0],
                    vertices,
                    &curve_ctx,
                    Some(&uv_proj),
                    periodic_u,
                    periodic_v,
                )?;
                let mut inner_coedges_list = Vec::new();
                for ring in raw_loops.iter().skip(1) {
                    inner_coedges_list.push(build_curved_loop_coedges(
                        &mut model,
                        ring,
                        vertices,
                        &curve_ctx,
                        Some(&uv_proj),
                        periodic_u,
                        periodic_v,
                    )?);
                }
                model.add_face_with_loops(
                    staging_shell,
                    fit.surface.clone(),
                    fit.sense,
                    &outer_coedges,
                    &inner_coedges_list,
                )?
            }
        };

        face_ids.push(fid);
    }

    let sew_cfg = SewConfig {
        max_tolerance: config.sew_tolerance_mm.max(config.tolerance_mm * 2.0),
        ..SewConfig::default()
    };
    let solid_id = match sew_faces(&mut model, &face_ids, &sew_cfg) {
        Ok(sew_report) => {
            if sew_report.solids.len() == 1 && sew_report.free_edges.is_empty() {
                report.watertight = true;
                Some(sew_report.solids[0])
            } else {
                report.watertight = false;
                sew_report.solids.first().copied()
            }
        }
        Err(_) if report.nurbs_count > 0 => {
            report.watertight = false;
            None
        }
        Err(e) => return Err(e.into()),
    };

    Ok((model, solid_id, report))
}

fn build_closed_sphere_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
    sense: bool,
) -> Result<FaceId, MeshError> {
    let p_south = sub3(center, scale3(axis, radius));
    let p_north = add3(center, scale3(axis, radius));
    let v_south = model.add_vertex(p_south)?;
    let v_north = model.add_vertex(p_north)?;

    let circle_axis = cross3(ref_dir, axis);
    let c_seam = Curve::circle(center, circle_axis, Some(ref_dir), radius)?;
    let e_seam = model.add_edge(v_south, v_north, c_seam, (-FRAC_PI_2, FRAC_PI_2));

    let outer_coedges = vec![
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
    ];
    let surf = Surface::sphere(center, axis, Some(ref_dir), radius)?;
    Ok(model.add_face_with_loops(shell, surf, sense, &outer_coedges, &[])?)
}

#[allow(clippy::too_many_arguments)]
fn build_closed_torus_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    major_radius: f64,
    minor_radius: f64,
    sense: bool,
) -> Result<FaceId, MeshError> {
    if minor_radius >= major_radius {
        return Err(MeshError::DegenerateGeometry(format!(
            "closed torus requires minor_radius < major_radius, got R={major_radius}, r={minor_radius}"
        )));
    }
    let p0 = add3(center, scale3(ref_dir, major_radius + minor_radius));
    let v0 = model.add_vertex(p0)?;

    let c_u = Curve::circle(center, axis, Some(ref_dir), major_radius + minor_radius)?;
    let tube_center = add3(center, scale3(ref_dir, major_radius));
    let meridian_axis = cross3(ref_dir, axis);
    let c_v = Curve::circle(tube_center, meridian_axis, Some(ref_dir), minor_radius)?;

    let e_u = model.add_edge(v0, v0, c_u, (0.0, TAU));
    let e_v = model.add_edge(v0, v0, c_v, (0.0, TAU));

    let outer_coedges = vec![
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
    ];

    let surf = Surface::torus(center, axis, Some(ref_dir), major_radius, minor_radius)?;
    Ok(model.add_face_with_loops(shell, surf, sense, &outer_coedges, &[])?)
}

#[derive(Debug, Clone, Copy)]
struct RimCircle {
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
    v_param: f64,
}

fn detect_rim_circle(
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    surface: &Surface,
    tol: f64,
) -> Result<Option<RimCircle>, MeshError> {
    if ring.len() < 4 {
        return Ok(None);
    }
    let (u0, _) = surface.uv_project(vertices[ring[0]].position)?;
    let (_, u_end) = unwrap_ring_uvs(ring, vertices, surface, u0)?;
    if ((u_end - u0).abs() - TAU).abs() > 0.2 {
        return Ok(None);
    }

    match *surface {
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let mut v_sum = 0.0;
            for &vi in ring {
                v_sum += dot3(sub3(vertices[vi].position, origin), axis);
            }
            let v_mean = v_sum / (ring.len() as f64);
            let center = add3(origin, scale3(axis, v_mean));
            for &vi in ring {
                let d = sub3(vertices[vi].position, center);
                let ax = dot3(d, axis);
                let rad = norm3(sub3(d, scale3(axis, ax)));
                if ax.abs() > tol || (rad - radius).abs() > tol {
                    return Ok(None);
                }
            }
            Ok(Some(RimCircle {
                center,
                axis,
                ref_dir,
                radius,
                v_param: v_mean,
            }))
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let (sa, ca) = half_angle.sin_cos();
            let mut v_sum = 0.0;
            for &vi in ring {
                let t = dot3(sub3(vertices[vi].position, apex), axis);
                v_sum += t / ca;
            }
            let v_mean = v_sum / (ring.len() as f64);
            if v_mean <= GEOM_EPS {
                return Ok(None);
            }
            let center = add3(apex, scale3(axis, v_mean * ca));
            let radius = v_mean * sa;
            for &vi in ring {
                let d = sub3(vertices[vi].position, center);
                let ax = dot3(d, axis);
                let rad = norm3(sub3(d, scale3(axis, ax)));
                if ax.abs() > tol || (rad - radius).abs() > tol {
                    return Ok(None);
                }
            }
            Ok(Some(RimCircle {
                center,
                axis,
                ref_dir,
                radius,
                v_param: v_mean,
            }))
        }
        _ => Ok(None),
    }
}

fn build_exact_cylinder_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    surface: &Surface,
    sense: bool,
    rim_a: RimCircle,
    rim_b: RimCircle,
) -> Result<FaceId, MeshError> {
    let (bot, top) = if rim_a.v_param <= rim_b.v_param {
        (rim_a, rim_b)
    } else {
        (rim_b, rim_a)
    };
    let height = top.v_param - bot.v_param;
    if height <= GEOM_EPS {
        return Err(MeshError::DegenerateGeometry(
            "cylinder rims coincide axially".to_string(),
        ));
    }
    let p_bot = add3(bot.center, scale3(bot.ref_dir, bot.radius));
    let p_top = add3(top.center, scale3(top.ref_dir, top.radius));
    let v_bot = model.add_vertex(p_bot)?;
    let v_top = model.add_vertex(p_top)?;

    let c_bot = Curve::circle(bot.center, bot.axis, Some(bot.ref_dir), bot.radius)?;
    let c_top = Curve::circle(top.center, top.axis, Some(top.ref_dir), top.radius)?;
    let c_seam = Curve::line(p_bot, bot.axis)?;

    let e_bot = model.add_edge(v_bot, v_bot, c_bot, (0.0, TAU));
    let e_top = model.add_edge(v_top, v_top, c_top, (0.0, TAU));
    let e_seam = model.add_edge(v_bot, v_top, c_seam, (0.0, height));

    let coedges = vec![
        (
            e_bot,
            true,
            Some(Curve2d::Line {
                origin: [0.0, bot.v_param],
                dir: [1.0, 0.0],
            }),
        ),
        (
            e_seam,
            true,
            Some(Curve2d::Line {
                origin: [TAU, bot.v_param],
                dir: [0.0, 1.0],
            }),
        ),
        (
            e_top,
            false,
            Some(Curve2d::Line {
                origin: [0.0, top.v_param],
                dir: [1.0, 0.0],
            }),
        ),
        (
            e_seam,
            false,
            Some(Curve2d::Line {
                origin: [0.0, bot.v_param],
                dir: [0.0, 1.0],
            }),
        ),
    ];

    Ok(model.add_face_with_loops(shell, surface.clone(), sense, &coedges, &[])?)
}

fn build_exact_cone_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    surface: &Surface,
    sense: bool,
    rim: RimCircle,
) -> Result<FaceId, MeshError> {
    let Surface::Cone { apex, .. } = *surface else {
        return Err(MeshError::BrepConversionFailed(
            "build_exact_cone_face requires a Cone surface".to_string(),
        ));
    };
    let p_base = add3(rim.center, scale3(rim.ref_dir, rim.radius));
    let seam_vec = sub3(p_base, apex);
    let slant = norm3(seam_vec);
    if slant <= GEOM_EPS {
        return Err(MeshError::DegenerateGeometry(
            "degenerate cone slant height".to_string(),
        ));
    }
    let v_apex = model.add_vertex(apex)?;
    let v_base = model.add_vertex(p_base)?;

    let c_bot = Curve::circle(rim.center, rim.axis, Some(rim.ref_dir), rim.radius)?;
    let c_seam = Curve::line(apex, seam_vec)?;
    let e_bot = model.add_edge(v_base, v_base, c_bot, (0.0, TAU));
    let e_seam = model.add_edge(v_apex, v_base, c_seam, (0.0, slant));

    let coedges = vec![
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
    ];

    Ok(model.add_face_with_loops(shell, surface.clone(), sense, &coedges, &[])?)
}

fn build_seamed_cylinder_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    surface: &Surface,
    sense: bool,
    ring_a: &[usize],
    ring_b: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
) -> Result<FaceId, MeshError> {
    let mean_v = |ring: &[usize]| -> Result<f64, MeshError> {
        let mut acc = 0.0;
        for &vi in ring {
            let (_, v) = surface.uv_project(vertices[vi].position)?;
            acc += v;
        }
        Ok(acc / (ring.len().max(1) as f64))
    };
    let (bot_raw, top_raw) = if mean_v(ring_a)? <= mean_v(ring_b)? {
        (ring_a, ring_b)
    } else {
        (ring_b, ring_a)
    };

    // Choose matching seam vertices on bottom and top loops with closest azimuthal angle u.
    let (u_bot0, v_bot0) = surface.uv_project(vertices[bot_raw[0]].position)?;
    let mut best_top_idx = 0usize;
    let mut best_du = f64::INFINITY;
    for (ti, &vi) in top_raw.iter().enumerate() {
        let (u_t, _) = surface.uv_project(vertices[vi].position)?;
        let du = wrap_angle_pi(u_t - u_bot0).abs();
        if du < best_du {
            best_du = du;
            best_top_idx = ti;
        }
    }

    let mut top_ring = Vec::with_capacity(top_raw.len());
    top_ring.extend_from_slice(&top_raw[best_top_idx..]);
    top_ring.extend_from_slice(&top_raw[..best_top_idx]);
    let bot_ring = bot_raw;

    let (bot_uvs, bot_u_end) = unwrap_ring_uvs(bot_ring, vertices, surface, u_bot0)?;
    let (u_top_raw0, v_top0) = surface.uv_project(vertices[top_ring[0]].position)?;
    let u_top_start = bot_u_end + wrap_angle_pi(u_top_raw0 - bot_u_end);
    let (top_uvs, top_u_end) = unwrap_ring_uvs(&top_ring, vertices, surface, u_top_start)?;

    let mut bot_verts = Vec::with_capacity(bot_ring.len());
    for &vi in bot_ring {
        bot_verts.push(model.add_vertex(vertices[vi].position)?);
    }
    let mut top_verts = Vec::with_capacity(top_ring.len());
    for &vi in &top_ring {
        top_verts.push(model.add_vertex(vertices[vi].position)?);
    }

    let mut coedges = Vec::with_capacity(bot_ring.len() + top_ring.len() + 2);
    push_ring_coedges_with_uvs(
        model,
        bot_ring,
        &bot_verts,
        &bot_uvs,
        vertices,
        &mut coedges,
    )?;

    // Seam edge connecting bot_ring[0] -> top_ring[0].
    let p_bot = vertices[bot_ring[0]].position;
    let p_top = vertices[top_ring[0]].position;
    let seam_seg = sub3(p_top, p_bot);
    let seam_len = norm3(seam_seg);
    if seam_len <= GEOM_EPS {
        return Err(MeshError::DegenerateGeometry(
            "zero-length cylinder seam edge".to_string(),
        ));
    }
    let e_seam = model.add_edge(
        bot_verts[0],
        top_verts[0],
        Curve::Line {
            origin: p_bot,
            dir: scale3(seam_seg, 1.0 / seam_len),
        },
        (0.0, seam_len),
    );
    coedges.push((
        e_seam,
        true,
        Some(Curve2d::Line {
            origin: [bot_u_end, v_bot0],
            dir: [
                (u_top_start - bot_u_end) / seam_len,
                (v_top0 - v_bot0) / seam_len,
            ],
        }),
    ));

    push_ring_coedges_with_uvs(
        model,
        &top_ring,
        &top_verts,
        &top_uvs,
        vertices,
        &mut coedges,
    )?;

    coedges.push((
        e_seam,
        false,
        Some(Curve2d::Line {
            origin: [u_bot0, v_bot0],
            dir: [
                (top_u_end - u_bot0) / seam_len,
                (v_top0 - v_bot0) / seam_len,
            ],
        }),
    ));

    Ok(model.add_face_with_loops(shell, surface.clone(), sense, &coedges, &[])?)
}

fn build_cone_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    surface: &Surface,
    sense: bool,
    base_ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    curve_ctx: &CurvedTrimContext<'_>,
) -> Result<FaceId, MeshError> {
    let Surface::Cone { apex, .. } = *surface else {
        return Err(MeshError::BrepConversionFailed(
            "build_cone_face requires a Cone surface".to_string(),
        ));
    };

    let (u0, v0) = surface.uv_project(vertices[base_ring[0]].position)?;
    let (base_uvs, u_end) = unwrap_ring_uvs(base_ring, vertices, surface, u0)?;
    let total_angle = (u_end - u0).abs();

    // If the boundary loop wraps around the cone axis (~2*pi), connect to the apex with a seam edge.
    if total_angle > PI {
        let v_apex = model.add_vertex(apex)?;
        let mut base_verts = Vec::with_capacity(base_ring.len());
        for &vi in base_ring {
            base_verts.push(model.add_vertex(vertices[vi].position)?);
        }

        let p_b0 = vertices[base_ring[0]].position;
        let seam_seg = sub3(p_b0, apex);
        let seam_len = norm3(seam_seg);
        if seam_len <= GEOM_EPS {
            return Err(MeshError::DegenerateGeometry(
                "zero-length cone seam edge".to_string(),
            ));
        }
        let e_seam = model.add_edge(
            v_apex,
            base_verts[0],
            Curve::Line {
                origin: apex,
                dir: scale3(seam_seg, 1.0 / seam_len),
            },
            (0.0, seam_len),
        );

        let mut coedges = Vec::with_capacity(base_ring.len() + 2);
        coedges.push((
            e_seam,
            true,
            Some(Curve2d::Line {
                origin: [u0, 0.0],
                dir: [0.0, v0 / seam_len],
            }),
        ));
        push_ring_coedges_with_uvs(
            model,
            base_ring,
            &base_verts,
            &base_uvs,
            vertices,
            &mut coedges,
        )?;
        coedges.push((
            e_seam,
            false,
            Some(Curve2d::Line {
                origin: [u_end, 0.0],
                dir: [0.0, v0 / seam_len],
            }),
        ));

        return Ok(model.add_face_with_loops(shell, surface.clone(), sense, &coedges, &[])?);
    }

    let uv_proj = |p: [f64; 3]| -> Result<[f64; 2], MeshError> {
        let (u, v) = surface.uv_project(p)?;
        Ok([u, v])
    };
    let outer_coedges = build_curved_loop_coedges(
        model,
        base_ring,
        vertices,
        curve_ctx,
        Some(&uv_proj),
        true,
        false,
    )?;
    Ok(model.add_face_with_loops(shell, surface.clone(), sense, &outer_coedges, &[])?)
}

#[allow(clippy::too_many_arguments)]
fn build_nurbs_face(
    model: &mut BrepModel,
    shell: cadr_brep::ShellId,
    surface: Surface,
    sense: bool,
    raw_loops: &[Vec<usize>],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    uv_map: &NurbsUvMap,
    curve_ctx: &CurvedTrimContext<'_>,
) -> Result<FaceId, MeshError> {
    let mut loop_areas: Vec<(usize, f64)> = Vec::with_capacity(raw_loops.len());
    for (li, ring) in raw_loops.iter().enumerate() {
        let pts2d: Vec<[f64; 2]> = ring
            .iter()
            .map(|&vi| uv_map.vertex_uv(vi, vertices[vi].position))
            .collect();
        loop_areas.push((li, polygon_signed_area_2d(&pts2d)));
    }
    let (outer_idx, _) = loop_areas
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| {
            MeshError::BrepConversionFailed("NURBS patch has no outer boundary loop".to_string())
        })?;

    let Surface::Nurbs(ref ns) = surface else {
        return Err(MeshError::BrepConversionFailed(
            "build_nurbs_face requires a Surface::Nurbs".to_string(),
        ));
    };
    let uv_proj = |p: [f64; 3]| -> Result<[f64; 2], MeshError> { uv_map.project_on_nurbs(p, ns) };

    let outer_coedges = build_curved_loop_coedges(
        model,
        &raw_loops[outer_idx],
        vertices,
        curve_ctx,
        Some(&uv_proj),
        false,
        false,
    )?;
    let mut inner_coedges_list = Vec::new();
    for (li, ring) in raw_loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        inner_coedges_list.push(build_curved_loop_coedges(
            model,
            ring,
            vertices,
            curve_ctx,
            Some(&uv_proj),
            false,
            false,
        )?);
    }

    Ok(model.add_face_with_loops(shell, surface, sense, &outer_coedges, &inner_coedges_list)?)
}

struct CurvedTrimContext<'a> {
    vert_clusters: &'a [BTreeSet<usize>],
    corner_cos: f64,
    tol: f64,
    bbox_diag: f64,
}

fn build_curved_loop_coedges<F>(
    model: &mut BrepModel,
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    ctx: &CurvedTrimContext<'_>,
    uv_proj: Option<&F>,
    periodic_u: bool,
    periodic_v: bool,
) -> Result<Vec<(cadr_brep::EdgeId, bool, Option<Curve2d>)>, MeshError>
where
    F: Fn([f64; 3]) -> Result<[f64; 2], MeshError> + ?Sized,
{
    let n = ring.len();
    if n < 3 {
        return Err(MeshError::DegenerateGeometry(
            "curved boundary loop has fewer than 3 vertices".to_string(),
        ));
    }

    // Identify sharp geometric or topological corner indices along the closed ring.
    let mut corners = Vec::new();
    for i in 0..n {
        let vi = ring[i];
        if ctx.vert_clusters[vi].len() >= 3 {
            corners.push(i);
            continue;
        }
        let p_prev = vertices[ring[(i + n - 1) % n]].position;
        let p_curr = vertices[vi].position;
        let p_next = vertices[ring[(i + 1) % n]].position;
        if let (Some(d1), Some(d2)) = (
            normalize3(sub3(p_curr, p_prev)),
            normalize3(sub3(p_next, p_curr)),
        ) && dot3(d1, d2) < ctx.corner_cos
        {
            corners.push(i);
        }
    }

    // Smooth closed loop with no corners: try a single closed Curve::Circle first.
    if corners.is_empty() {
        let ring_pts: Vec<[f64; 3]> = ring.iter().map(|&vi| vertices[vi].position).collect();
        if let Some(arc) = try_fit_closed_circle_3d(&ring_pts, ctx.tol, ctx.bbox_diag) {
            let p_start = add3(arc.center, scale3(arc.ref_dir, arc.radius));
            let v_start = model.add_vertex(p_start)?;
            let curve = Curve::circle(arc.center, arc.axis, Some(arc.ref_dir), arc.radius)?;
            let t_range = (0.0, TAU);
            let eid = model.add_edge(v_start, v_start, curve.clone(), t_range);
            let pcurve = if let Some(proj) = uv_proj {
                let uv0 = proj(p_start)?;
                let (pc, _) = build_synchronized_pcurve_for_chain(
                    &curve, t_range, proj, periodic_u, periodic_v, uv0,
                )?;
                Some(pc)
            } else {
                None
            };
            return Ok(vec![(eid, true, pcurve)]);
        }

        // Smooth closed non-circular loop: split into two clamped NURBS halves.
        corners.push(0);
        corners.push(n / 2);
    }

    let m = corners.len();
    let mut corner_brep_verts = Vec::with_capacity(m);
    for &ci in &corners {
        corner_brep_verts.push(model.add_vertex(vertices[ring[ci]].position)?);
    }

    let mut uv_cursor = match uv_proj {
        Some(proj) => Some(proj(vertices[ring[corners[0]]].position)?),
        None => None,
    };

    let mut coedges = Vec::with_capacity(m);
    for k in 0..m {
        let start_idx = corners[k];
        let end_idx = corners[(k + 1) % m];
        let mut chain_pts = Vec::new();
        let mut idx = start_idx;
        loop {
            chain_pts.push(vertices[ring[idx]].position);
            if idx == end_idx {
                break;
            }
            idx = (idx + 1) % n;
        }

        let (curve, t_range) = fit_chain_curve_3d(&chain_pts, ctx.tol, ctx.bbox_diag)?;
        let eid = model.add_edge(
            corner_brep_verts[k],
            corner_brep_verts[(k + 1) % m],
            curve.clone(),
            t_range,
        );
        let pcurve = if let (Some(proj), Some(uv_start)) = (uv_proj, uv_cursor) {
            let (pc, uv_end) = build_synchronized_pcurve_for_chain(
                &curve, t_range, proj, periodic_u, periodic_v, uv_start,
            )?;
            uv_cursor = Some(uv_end);
            Some(pc)
        } else {
            None
        };
        coedges.push((eid, true, pcurve));
    }

    Ok(coedges)
}

fn is_collinear_chain(pts: &[[f64; 3]], tol: f64) -> bool {
    if pts.len() < 2 {
        return false;
    }
    let p0 = pts[0];
    let p_end = pts[pts.len() - 1];
    let seg = sub3(p_end, p0);
    let len = norm3(seg);
    if len <= GEOM_EPS {
        return false;
    }
    let dir = scale3(seg, 1.0 / len);
    let mut prev_t = 0.0_f64;
    for &p in &pts[1..pts.len() - 1] {
        let d = sub3(p, p0);
        let t = dot3(d, dir);
        if t < prev_t - tol || t > len + tol {
            return false;
        }
        prev_t = t;
        let perp = sub3(d, scale3(dir, t));
        if norm3(perp) > tol {
            return false;
        }
    }
    true
}

struct ChainPlane {
    origin: [f64; 3],
    normal: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
}

struct FittedCircleArc {
    center: [f64; 3],
    axis: [f64; 3],
    ref_dir: [f64; 3],
    radius: f64,
    sweep: f64,
}

fn fit_chain_plane(pts: &[[f64; 3]], tol: f64) -> Option<ChainPlane> {
    let n_pts = pts.len() as f64;
    let mut mean = [0.0; 3];
    for &p in pts {
        mean = add3(mean, p);
    }
    mean = scale3(mean, 1.0 / n_pts);

    let mut cov = [[0.0; 3]; 3];
    for &p in pts {
        let d = sub3(p, mean);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let (_evals, evecs) = jacobi_eigen_3x3(cov);
    let normal = evecs[0];
    for &p in pts {
        if dot3(sub3(p, mean), normal).abs() > tol {
            return None;
        }
    }
    let (bx, mut by) = orthonormal_basis(normal)?;
    if dot3(cross3(bx, by), normal) < 0.0 {
        by = scale3(by, -1.0);
    }
    Some(ChainPlane {
        origin: mean,
        normal,
        u_axis: bx,
        v_axis: by,
    })
}

fn try_fit_closed_circle_3d(pts: &[[f64; 3]], tol: f64, bbox_diag: f64) -> Option<FittedCircleArc> {
    if pts.len() < 4 {
        return None;
    }
    let plane = fit_chain_plane(pts, tol)?;
    let mut normal = plane.normal;
    let pts_2d: Vec<[f64; 2]> = pts
        .iter()
        .map(|&p| {
            let d = sub3(p, plane.origin);
            [dot3(d, plane.u_axis), dot3(d, plane.v_axis)]
        })
        .collect();
    let (cx, cy, radius) = fit_circle_2d(&pts_2d)?;
    if !radius.is_finite() || radius <= GEOM_EPS || radius > 1e3 * bbox_diag {
        return None;
    }
    for &[x, y] in &pts_2d {
        if ((x - cx).hypot(y - cy) - radius).abs() > tol {
            return None;
        }
    }

    let n = pts_2d.len();
    let mut sweep = 0.0_f64;
    for i in 0..n {
        let a = pts_2d[i];
        let b = pts_2d[(i + 1) % n];
        let v0 = [a[0] - cx, a[1] - cy];
        let v1 = [b[0] - cx, b[1] - cy];
        let cross = v0[0] * v1[1] - v0[1] * v1[0];
        let dot = v0[0] * v1[0] + v0[1] * v1[1];
        sweep += cross.atan2(dot);
    }
    if (sweep.abs() - TAU).abs() > 0.25 {
        return None;
    }
    if sweep < 0.0 {
        normal = scale3(normal, -1.0);
    }

    let center = add3(
        plane.origin,
        add3(scale3(plane.u_axis, cx), scale3(plane.v_axis, cy)),
    );
    let d0 = sub3(pts[0], center);
    let d0_in_plane = sub3(d0, scale3(normal, dot3(d0, normal)));
    let ref_dir = normalize3(d0_in_plane)?;
    let p_eval = add3(center, scale3(ref_dir, radius));
    if norm3(sub3(p_eval, pts[0])) > tol {
        return None;
    }
    Some(FittedCircleArc {
        center,
        axis: normal,
        ref_dir,
        radius,
        sweep: TAU,
    })
}

fn try_fit_circle_arc_3d(pts: &[[f64; 3]], tol: f64, bbox_diag: f64) -> Option<FittedCircleArc> {
    if pts.len() < 4 {
        return None;
    }
    let plane = fit_chain_plane(pts, tol)?;
    let mut normal = plane.normal;
    let pts_2d: Vec<[f64; 2]> = pts
        .iter()
        .map(|&p| {
            let d = sub3(p, plane.origin);
            [dot3(d, plane.u_axis), dot3(d, plane.v_axis)]
        })
        .collect();
    let (cx, cy, radius) = fit_circle_2d(&pts_2d)?;
    if !radius.is_finite() || radius <= GEOM_EPS || radius > 1e3 * bbox_diag {
        return None;
    }
    for &[x, y] in &pts_2d {
        if ((x - cx).hypot(y - cy) - radius).abs() > tol {
            return None;
        }
    }

    let mut sweep = 0.0_f64;
    let mut pos_steps = 0usize;
    let mut neg_steps = 0usize;
    for i in 0..(pts_2d.len() - 1) {
        let v0 = [pts_2d[i][0] - cx, pts_2d[i][1] - cy];
        let v1 = [pts_2d[i + 1][0] - cx, pts_2d[i + 1][1] - cy];
        let cross = v0[0] * v1[1] - v0[1] * v1[0];
        let dot = v0[0] * v1[0] + v0[1] * v1[1];
        let dtheta = cross.atan2(dot);
        if dtheta > 1e-4 {
            pos_steps += 1;
        } else if dtheta < -1e-4 {
            neg_steps += 1;
        }
        sweep += dtheta;
    }
    if (pos_steps > 0 && neg_steps > 0) || sweep.abs() <= 1e-3 || sweep.abs() >= TAU - 1e-3 {
        return None;
    }
    if sweep < 0.0 {
        normal = scale3(normal, -1.0);
        sweep = -sweep;
    }

    let center = add3(
        plane.origin,
        add3(scale3(plane.u_axis, cx), scale3(plane.v_axis, cy)),
    );
    let d0 = sub3(pts[0], center);
    let d0_in_plane = sub3(d0, scale3(normal, dot3(d0, normal)));
    let ref_dir = normalize3(d0_in_plane)?;
    let circle = Curve::circle(center, normal, Some(ref_dir), radius).ok()?;
    if norm3(sub3(circle.eval(0.0), pts[0])) > tol
        || norm3(sub3(circle.eval(sweep), pts[pts.len() - 1])) > tol
    {
        return None;
    }
    Some(FittedCircleArc {
        center,
        axis: normal,
        ref_dir,
        radius,
        sweep,
    })
}

fn fit_chain_curve_3d(
    pts: &[[f64; 3]],
    tol: f64,
    bbox_diag: f64,
) -> Result<(Curve, (f64, f64)), MeshError> {
    if pts.len() < 2 {
        return Err(MeshError::DegenerateGeometry(
            "boundary chain has fewer than 2 points".to_string(),
        ));
    }
    let p0 = pts[0];
    let p_end = pts[pts.len() - 1];
    if pts.len() == 2 || is_collinear_chain(pts, tol) {
        let seg = sub3(p_end, p0);
        let len = norm3(seg);
        if len <= GEOM_EPS {
            return Err(MeshError::DegenerateGeometry(
                "zero-length boundary chain".to_string(),
            ));
        }
        let dir = scale3(seg, 1.0 / len);
        return Ok((Curve::Line { origin: p0, dir }, (0.0, len)));
    }

    if let Some(arc) = try_fit_circle_arc_3d(pts, tol, bbox_diag) {
        let circle = Curve::circle(arc.center, arc.axis, Some(arc.ref_dir), arc.radius)?;
        return Ok((circle, (0.0, arc.sweep)));
    }

    let deg = 3.min(pts.len() - 1);
    let nc = NurbsCurve::interpolate(pts, deg).map_err(|e| {
        MeshError::BrepConversionFailed(format!("boundary NURBS curve interpolation failed: {e}"))
    })?;
    let domain = nc.domain();
    Ok((Curve::nurbs(nc), domain))
}

fn build_synchronized_pcurve_for_chain<F>(
    curve: &Curve,
    t_range: (f64, f64),
    uv_proj: &F,
    periodic_u: bool,
    periodic_v: bool,
    uv_hint_start: [f64; 2],
) -> Result<(Curve2d, [f64; 2]), MeshError>
where
    F: Fn([f64; 3]) -> Result<[f64; 2], MeshError> + ?Sized,
{
    const SAMPLES: usize = 17;
    let (t0, t1) = t_range;
    let dt = t1 - t0;
    if !dt.is_finite() || dt <= GEOM_EPS {
        return Err(MeshError::DegenerateGeometry(
            "degenerate curve parameter interval for pcurve".to_string(),
        ));
    }

    let mut ts = Vec::with_capacity(SAMPLES);
    let mut uvs = Vec::with_capacity(SAMPLES);
    let mut cur_uv = uv_hint_start;

    for j in 0..SAMPLES {
        let frac = (j as f64) / ((SAMPLES - 1) as f64);
        let t = t0 + dt * frac;
        let p = curve.try_eval(t)?;
        let raw_uv = uv_proj(p)?;
        let u = if periodic_u {
            cur_uv[0] + wrap_angle_pi(raw_uv[0] - cur_uv[0])
        } else {
            raw_uv[0]
        };
        let v = if periodic_v {
            cur_uv[1] + wrap_angle_pi(raw_uv[1] - cur_uv[1])
        } else {
            raw_uv[1]
        };
        cur_uv = [u, v];
        ts.push(t);
        uvs.push(cur_uv);
    }

    let uv_start = uvs[0];
    let uv_end = uvs[SAMPLES - 1];
    let du_dt = (uv_end[0] - uv_start[0]) / dt;
    let dv_dt = (uv_end[1] - uv_start[1]) / dt;

    let mut max_lin_dev = 0.0_f64;
    for j in 1..(SAMPLES - 1) {
        let s = ts[j] - t0;
        let u_lin = uv_start[0] + s * du_dt;
        let v_lin = uv_start[1] + s * dv_dt;
        let dev = (uvs[j][0] - u_lin).hypot(uvs[j][1] - v_lin);
        max_lin_dev = max_lin_dev.max(dev);
    }
    if max_lin_dev <= 1e-6 {
        return Ok((
            Curve2d::Line {
                origin: [uv_start[0] - t0 * du_dt, uv_start[1] - t0 * dv_dt],
                dir: [du_dt, dv_dt],
            },
            uv_end,
        ));
    }

    // Build a clamped cubic NurbsCurve2d parameterized identically on [t0, t1].
    let deg = 3usize;
    let m = SAMPLES;
    let mut knots = Vec::with_capacity(m + deg + 1);
    knots.extend(std::iter::repeat_n(t0, deg + 1));
    for j in 1..(m - deg) {
        let sum: f64 = ts[j..(j + deg)].iter().sum();
        knots.push(sum / (deg as f64));
    }
    knots.extend(std::iter::repeat_n(t1, deg + 1));

    let mut mat = vec![0.0_f64; m * m];
    let mut rhs_u = Vec::with_capacity(m);
    let mut rhs_v = Vec::with_capacity(m);
    for (row, &t) in ts.iter().enumerate() {
        let span = find_span(m, deg, t, &knots)
            .map_err(|e| MeshError::BrepConversionFailed(format!("pcurve span error: {e}")))?;
        let basis = basis_funs(span, t, deg, &knots)
            .map_err(|e| MeshError::BrepConversionFailed(format!("pcurve basis error: {e}")))?;
        let base = span - deg;
        for (a, &b_val) in basis.iter().enumerate() {
            mat[row * m + (base + a)] = b_val;
        }
        rhs_u.push(uvs[row][0]);
        rhs_v.push(uvs[row][1]);
    }

    let sols = solve_linear_multi(&mat, m, &[rhs_u, rhs_v]).ok_or_else(|| {
        MeshError::BrepConversionFailed("singular pcurve collocation system".to_string())
    })?;
    let mut ctrl_pts = Vec::with_capacity(m);
    for k in 0..m {
        ctrl_pts.push([sols[0][k], sols[1][k], 1.0]);
    }
    let nc2d = NurbsCurve2d::new(deg, knots, ctrl_pts).map_err(|e| {
        MeshError::BrepConversionFailed(format!("pcurve NURBS construction failed: {e}"))
    })?;
    Ok((Curve2d::nurbs(nc2d), uv_end))
}

fn wrap_angle_pi(mut d: f64) -> f64 {
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }
    d
}

fn unwrap_ring_uvs(
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    surface: &Surface,
    u_start: f64,
) -> Result<(Vec<[f64; 2]>, f64), MeshError> {
    let n = ring.len();
    let mut uvs = Vec::with_capacity(n + 1);
    let (_, v0) = surface.uv_project(vertices[ring[0]].position)?;
    uvs.push([u_start, v0]);
    let mut cur_u = u_start;

    for i in 1..=n {
        let vi = ring[i % n];
        let (u_raw, v_val) = surface.uv_project(vertices[vi].position)?;
        let du = wrap_angle_pi(u_raw - cur_u);
        cur_u += du;
        uvs.push([cur_u, v_val]);
    }
    Ok((uvs, cur_u))
}

fn push_ring_coedges_with_uvs(
    model: &mut BrepModel,
    ring: &[usize],
    brep_verts: &[cadr_brep::VertexId],
    uvs: &[[f64; 2]],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    out: &mut Vec<(cadr_brep::EdgeId, bool, Option<Curve2d>)>,
) -> Result<(), MeshError> {
    let n = ring.len();
    for i in 0..n {
        let p0 = vertices[ring[i]].position;
        let p1 = vertices[ring[(i + 1) % n]].position;
        let seg = sub3(p1, p0);
        let len = norm3(seg);
        if len <= GEOM_EPS {
            return Err(MeshError::DegenerateGeometry(
                "zero-length boundary edge in surface loop".to_string(),
            ));
        }
        let dir = scale3(seg, 1.0 / len);
        let eid = model.add_edge(
            brep_verts[i],
            brep_verts[(i + 1) % n],
            Curve::Line { origin: p0, dir },
            (0.0, len),
        );
        let uv0 = uvs[i];
        let uv1 = uvs[i + 1];
        let pcurve = Some(Curve2d::Line {
            origin: uv0,
            dir: [(uv1[0] - uv0[0]) / len, (uv1[1] - uv0[1]) / len],
        });
        out.push((eid, true, pcurve));
    }
    Ok(())
}

fn simplify_collinear_loop_preserving_curved(
    ring: &[usize],
    vertices: &[crate::half_edge::HalfEdgeVertex],
    vert_clusters: &[BTreeSet<usize>],
    curved_clusters: &BTreeSet<usize>,
    sin_tol: f64,
) -> Vec<usize> {
    let mut cur = ring.to_vec();
    let mut changed = true;
    while changed && cur.len() > 3 {
        changed = false;
        let n = cur.len();
        for i in 0..n {
            let v_curr = cur[i];
            if vert_clusters[v_curr].len() >= 3
                || vert_clusters[v_curr]
                    .iter()
                    .any(|cid| curved_clusters.contains(cid))
            {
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

    fn make_tessellated_cylinder(
        origin: [f64; 3],
        axis_raw: [f64; 3],
        radius: f64,
        height: f64,
        n_seg: usize,
    ) -> Result<HalfEdgeMesh, MeshError> {
        let axis = normalize3(axis_raw).ok_or_else(|| {
            MeshError::InvalidInput("zero cylinder axis in test helper".to_string())
        })?;
        let (u, v) = orthonormal_basis(axis).ok_or_else(|| {
            MeshError::InvalidInput("failed cylinder basis in test helper".to_string())
        })?;
        let mut verts = Vec::with_capacity(2 * n_seg + 2);
        let top_center = add3(origin, scale3(axis, height));
        verts.push(origin); // 0: bottom center
        verts.push(top_center); // 1: top center
        for i in 0..n_seg {
            let ang = TAU * (i as f64) / (n_seg as f64);
            let radial = add3(scale3(u, ang.cos()), scale3(v, ang.sin()));
            verts.push(add3(origin, scale3(radial, radius)));
        }
        for i in 0..n_seg {
            let ang = TAU * (i as f64) / (n_seg as f64);
            let radial = add3(scale3(u, ang.cos()), scale3(v, ang.sin()));
            verts.push(add3(top_center, scale3(radial, radius)));
        }
        let mut tris = Vec::with_capacity(4 * n_seg);
        for i in 0..n_seg {
            let j = (i + 1) % n_seg;
            let b0 = 2 + i;
            let b1 = 2 + j;
            let t0 = 2 + n_seg + i;
            let t1 = 2 + n_seg + j;
            // Bottom cap (outward normal = -axis).
            tris.push([0, b1, b0]);
            // Top cap (outward normal = +axis).
            tris.push([1, t0, t1]);
            // Lateral wall (outward normal = +radial).
            tris.push([b0, b1, t1]);
            tris.push([b0, t1, t0]);
        }
        HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
    }

    fn make_tessellated_sphere(
        center: [f64; 3],
        radius: f64,
        subdivisions: usize,
    ) -> Result<HalfEdgeMesh, MeshError> {
        let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
        let raw_verts = [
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
        let mut verts: Vec<[f64; 3]> = raw_verts
            .iter()
            .map(|&p| {
                let len = norm3(p);
                [p[0] / len, p[1] / len, p[2] / len]
            })
            .collect();
        let mut tris: Vec<[usize; 3]> = vec![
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
        for _ in 0..subdivisions {
            let mut mid_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            let mut get_mid = |a: usize, b: usize, vs: &mut Vec<[f64; 3]>| -> usize {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let m = add3(vs[a], vs[b]);
                let len = norm3(m);
                let idx = vs.len();
                vs.push([m[0] / len, m[1] / len, m[2] / len]);
                mid_cache.insert(key, idx);
                idx
            };
            for [a, b, c] in tris {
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

    fn make_tessellated_cone(
        base_center: [f64; 3],
        radius: f64,
        height: f64,
        n_seg: usize,
    ) -> Result<HalfEdgeMesh, MeshError> {
        let mut verts = Vec::with_capacity(n_seg + 2);
        verts.push(base_center); // 0: base center
        verts.push([base_center[0], base_center[1], base_center[2] + height]); // 1: apex
        for i in 0..n_seg {
            let ang = TAU * (i as f64) / (n_seg as f64);
            verts.push([
                base_center[0] + radius * ang.cos(),
                base_center[1] + radius * ang.sin(),
                base_center[2],
            ]);
        }
        let mut tris = Vec::with_capacity(2 * n_seg);
        for i in 0..n_seg {
            let j = (i + 1) % n_seg;
            let b0 = 2 + i;
            let b1 = 2 + j;
            tris.push([0, b1, b0]); // Base cap (-Z)
            tris.push([b0, b1, 1]); // Lateral face (outward)
        }
        HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
    }

    fn make_tessellated_torus(
        center: [f64; 3],
        axis_raw: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
        n_u: usize,
        n_v: usize,
    ) -> Result<HalfEdgeMesh, MeshError> {
        let axis = normalize3(axis_raw)
            .ok_or_else(|| MeshError::InvalidInput("zero torus axis in test helper".to_string()))?;
        let (u_dir, mut v_dir) = orthonormal_basis(axis).ok_or_else(|| {
            MeshError::InvalidInput("failed torus basis in test helper".to_string())
        })?;
        if dot3(cross3(u_dir, v_dir), axis) < 0.0 {
            v_dir = scale3(v_dir, -1.0);
        }

        let mut verts = Vec::with_capacity(n_u * n_v);
        for iu in 0..n_u {
            let u = TAU * (iu as f64) / (n_u as f64);
            let radial = add3(scale3(u_dir, u.cos()), scale3(v_dir, u.sin()));
            for iv in 0..n_v {
                let v = TAU * (iv as f64) / (n_v as f64);
                let r_ring = major_radius + minor_radius * v.cos();
                let p = add3(
                    center,
                    add3(scale3(radial, r_ring), scale3(axis, minor_radius * v.sin())),
                );
                verts.push(p);
            }
        }

        let mut tris = Vec::with_capacity(2 * n_u * n_v);
        for iu in 0..n_u {
            let iu_next = (iu + 1) % n_u;
            for iv in 0..n_v {
                let iv_next = (iv + 1) % n_v;
                let a = iu * n_v + iv;
                let b = iu_next * n_v + iv;
                let c = iu_next * n_v + iv_next;
                let d = iu * n_v + iv_next;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
    }

    fn make_tessellated_partial_cylinder(
        radius: f64,
        height: f64,
        sweep: f64,
        nu: usize,
        nv: usize,
    ) -> Result<HalfEdgeMesh, MeshError> {
        let mut verts = Vec::with_capacity((nu + 1) * (nv + 1));
        for iv in 0..=nv {
            let z = height * (iv as f64) / (nv as f64);
            for iu in 0..=nu {
                let ang = sweep * (iu as f64) / (nu as f64);
                verts.push([radius * ang.cos(), radius * ang.sin(), z]);
            }
        }
        let stride = nu + 1;
        let mut tris = Vec::with_capacity(2 * nu * nv);
        for iv in 0..nv {
            for iu in 0..nu {
                let v00 = iv * stride + iu;
                let v10 = v00 + 1;
                let v01 = v00 + stride;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
    }

    fn make_tessellated_saddle(nx: usize, ny: usize) -> Result<HalfEdgeMesh, MeshError> {
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            let y = -5.0 + 10.0 * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = -5.0 + 10.0 * (ix as f64) / (nx as f64);
                let z = 0.08 * (x * x - y * y);
                verts.push([x, y, z]);
            }
        }
        let stride = nx + 1;
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let v00 = iy * stride + ix;
                let v10 = v00 + 1;
                let v01 = v00 + stride;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        HalfEdgeMesh::from_indexed_triangles(&verts, &tris)
    }

    #[test]
    fn mesh_to_brep_analytic_recovers_tilted_cylinder() -> Result<(), MeshError> {
        let true_axis = normalize3([1.0, 2.0, 3.0])
            .ok_or_else(|| MeshError::InvalidInput("zero axis".to_string()))?;
        let true_radius = 12.5;
        let mesh = make_tessellated_cylinder([3.0, -4.0, 1.5], true_axis, true_radius, 30.0, 48)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            ..FitConfig::default()
        };
        let (model, solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(report.watertight, "cylinder B-Rep must be watertight");
        assert!(solid_id.is_some());
        assert_eq!(report.cylinder_count, 1);
        assert_eq!(report.plane_count, 2);
        assert_eq!(report.nurbs_count, 0);

        let mut found_cyl = false;
        for (_, face) in model.faces.iter() {
            if let Surface::Cylinder { axis, radius, .. } = face.surface {
                found_cyl = true;
                assert!(
                    (radius - true_radius).abs() < 1e-2,
                    "cylinder radius error too large: got {radius}, expected {true_radius}"
                );
                let axis_dot = dot3(axis, true_axis).abs();
                assert!(
                    axis_dot > 0.999,
                    "cylinder axis dot too low: got {axis_dot}"
                );
            }
        }
        assert!(found_cyl, "expected a Surface::Cylinder face in B-Rep");
        Ok(())
    }

    #[test]
    fn mesh_to_brep_analytic_recovers_sphere() -> Result<(), MeshError> {
        let true_center = [2.0, -3.0, 4.0];
        let true_radius = 15.0;
        let mesh = make_tessellated_sphere(true_center, true_radius, 2)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            ..FitConfig::default()
        };
        let (model, solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(report.watertight, "sphere B-Rep must be watertight");
        assert!(solid_id.is_some());
        assert_eq!(report.sphere_count, 1);
        assert_eq!(report.plane_count, 0);
        assert_eq!(report.nurbs_count, 0);

        let mut found_sphere = false;
        for (_, face) in model.faces.iter() {
            if let Surface::Sphere { center, radius, .. } = face.surface {
                found_sphere = true;
                assert!(
                    (radius - true_radius).abs() < 1e-2,
                    "sphere radius error too large: got {radius}, expected {true_radius}"
                );
                assert!(
                    norm3(sub3(center, true_center)) < 1e-2,
                    "sphere center error too large: got {center:?}"
                );
            }
        }
        assert!(found_sphere, "expected a Surface::Sphere face in B-Rep");
        Ok(())
    }

    #[test]
    fn mesh_to_brep_analytic_recovers_cone() -> Result<(), MeshError> {
        let radius = 10.0_f64;
        let height = 20.0_f64;
        let true_half_angle = radius.atan2(height);
        let mesh = make_tessellated_cone([1.0, -2.0, 0.5], radius, height, 48)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            ..FitConfig::default()
        };
        let (model, solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(report.watertight, "cone B-Rep must be watertight");
        assert!(solid_id.is_some());
        assert_eq!(report.cone_count, 1);
        assert_eq!(report.plane_count, 1);
        assert_eq!(report.nurbs_count, 0);

        let mut found_cone = false;
        for (_, face) in model.faces.iter() {
            if let Surface::Cone { half_angle, .. } = face.surface {
                found_cone = true;
                let angle_err_deg = (half_angle - true_half_angle).abs().to_degrees();
                assert!(
                    angle_err_deg < 1.0,
                    "cone half-angle error too large: {angle_err_deg} deg"
                );
            }
        }
        assert!(found_cone, "expected a Surface::Cone face in B-Rep");
        Ok(())
    }

    #[test]
    fn mesh_to_brep_analytic_falls_back_to_nurbs_on_saddle_patch() -> Result<(), MeshError> {
        let mesh = make_tessellated_saddle(16, 16)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            nurbs_grid_size: 6,
            nurbs_degree: 3,
            ..FitConfig::default()
        };
        let (model, solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(!report.watertight, "open saddle sheet is not watertight");
        assert!(solid_id.is_none());
        assert_eq!(report.nurbs_count, 1);
        assert_eq!(report.plane_count, 0);
        assert_eq!(report.cylinder_count, 0);
        assert_eq!(report.sphere_count, 0);
        assert_eq!(report.cone_count, 0);
        assert_eq!(report.torus_count, 0);
        assert!(
            report.max_fit_error_mm < cfg.tolerance_mm,
            "NURBS fit error {} exceeded tolerance {}",
            report.max_fit_error_mm,
            cfg.tolerance_mm
        );
        let has_nurbs = model
            .faces
            .iter()
            .any(|(_, f)| matches!(f.surface, Surface::Nurbs(_)));
        assert!(has_nurbs, "expected Surface::Nurbs face in B-Rep");

        let nurbs_edge_count = model
            .edges
            .iter()
            .filter(|(_, e)| matches!(e.curve, Curve::Nurbs(_)))
            .count();
        let line_edge_count = model
            .edges
            .iter()
            .filter(|(_, e)| matches!(e.curve, Curve::Line { .. }))
            .count();
        assert_eq!(
            nurbs_edge_count, 4,
            "expected 4 curved NURBS trim edges on saddle patch, got {nurbs_edge_count}"
        );
        assert_eq!(
            line_edge_count, 0,
            "saddle curved trim borders must not fall back to chordwise Curve::Line"
        );
        Ok(())
    }

    #[test]
    fn mesh_to_brep_analytic_recovers_torus() -> Result<(), MeshError> {
        let true_center = [1.5, -2.5, 3.0];
        let true_axis = normalize3([1.0, 2.0, 3.0])
            .ok_or_else(|| MeshError::InvalidInput("zero axis".to_string()))?;
        let true_major = 20.0;
        let true_minor = 5.0;
        let mesh = make_tessellated_torus(true_center, true_axis, true_major, true_minor, 48, 24)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            ..FitConfig::default()
        };
        let (model, solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(report.watertight, "torus B-Rep must be watertight");
        assert!(solid_id.is_some());
        assert_eq!(report.torus_count, 1);
        assert_eq!(report.plane_count, 0);
        assert_eq!(report.cylinder_count, 0);
        assert_eq!(report.sphere_count, 0);
        assert_eq!(report.cone_count, 0);
        assert_eq!(report.nurbs_count, 0);

        let mut found_torus = false;
        for (_, face) in model.faces.iter() {
            if let Surface::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
                ..
            } = face.surface
            {
                found_torus = true;
                assert!(
                    (major_radius - true_major).abs() < 1e-2,
                    "torus major radius error too large: got {major_radius}, expected {true_major}"
                );
                assert!(
                    (minor_radius - true_minor).abs() < 1e-2,
                    "torus minor radius error too large: got {minor_radius}, expected {true_minor}"
                );
                assert!(
                    norm3(sub3(center, true_center)) < 1e-2,
                    "torus center error too large: got {center:?}"
                );
                let axis_dot = dot3(axis, true_axis).abs();
                assert!(axis_dot > 0.999, "torus axis dot too low: got {axis_dot}");
            }
        }
        assert!(found_torus, "expected a Surface::Torus face in B-Rep");
        Ok(())
    }

    #[test]
    fn mesh_to_brep_analytic_partial_cylinder_emits_circular_arc_trims() -> Result<(), MeshError> {
        let mesh = make_tessellated_partial_cylinder(10.0, 20.0, FRAC_PI_2, 16, 16)?;
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            ..FitConfig::default()
        };
        let (model, _solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert_eq!(report.cylinder_count, 1);
        assert_eq!(report.plane_count, 0);
        assert_eq!(report.nurbs_count, 0);

        let circle_edges = model
            .edges
            .iter()
            .filter(|(_, e)| matches!(e.curve, Curve::Circle { .. }))
            .count();
        let line_edges = model
            .edges
            .iter()
            .filter(|(_, e)| matches!(e.curve, Curve::Line { .. }))
            .count();
        assert_eq!(
            circle_edges, 2,
            "expected 2 Curve::Circle arc trims on partial cylinder, got {circle_edges}"
        );
        assert_eq!(
            line_edges, 2,
            "expected 2 straight Curve::Line generator trims on partial cylinder, got {line_edges}"
        );
        Ok(())
    }

    #[test]
    fn noisy_scan_with_fins_and_cracks_converts_without_error() -> Result<(), MeshError> {
        let clean = make_tessellated_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, 25.0, 36)?;
        let (orig_v, orig_t) = clean.to_indexed_triangles();

        // Build an unwelded soup with 5e-5 mm vertex cracks on half the triangles.
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for (fi, &[a, b, c]) in orig_t.iter().enumerate() {
            let base = verts.len();
            let crack = if fi % 2 == 0 {
                [5e-5, 0.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            };
            verts.push(add3(orig_v[a], crack));
            verts.push(orig_v[b]);
            verts.push(orig_v[c]);
            tris.push([base, base + 1, base + 2]);
        }

        // Inject a degenerate zero-area triangle.
        let deg_base = verts.len();
        verts.push([10.0, 0.0, 0.0]);
        verts.push([10.0, 0.0, 5.0]);
        verts.push([10.0, 0.0, 10.0]);
        tris.push([deg_base, deg_base + 1, deg_base + 2]);

        // Inject a non-manifold fin triangle attached to an existing cylinder edge.
        let [e0, e1, _] = orig_t[0];
        let fin_base = verts.len();
        verts.push(orig_v[e0]);
        verts.push(orig_v[e1]);
        verts.push([15.0, 0.0, 12.5]);
        tris.push([fin_base, fin_base + 1, fin_base + 2]);

        let noisy = HalfEdgeMesh::from_indexed_triangles(&verts, &tris)?;
        assert!(!noisy.is_watertight());

        let cfg = FitConfig {
            tolerance_mm: 0.05,
            weld_tolerance_mm: 1e-4,
            ..FitConfig::default()
        };
        let (_model, solid_id, report) = mesh_to_brep_analytic(&noisy, &cfg)?;
        assert!(
            report.watertight,
            "cleaned noisy cylinder must sew watertight, got report: {report:?}"
        );
        assert!(solid_id.is_some());
        assert_eq!(report.cylinder_count, 1);
        assert_eq!(report.plane_count, 2);
        Ok(())
    }

    #[test]
    fn curved_120_deg_patch_fits_nurbs_without_uv_foldover() -> Result<(), MeshError> {
        use crate::surface_fit::compute_harmonic_uv;

        // Build a 120-degree polar double-curved dome/saddle patch (phi in [0, 120 deg] from +Z,
        // so normals turn 120 deg past the 90 deg equator overhang, with saddle modulation so
        // it cannot be classified as an analytic sphere/quadric/torus).
        let n_rings = 16usize;
        let n_seg = 32usize;
        let max_phi = 120.0_f64.to_radians();
        let radius = 20.0_f64;

        let mut verts = Vec::with_capacity(1 + n_rings * n_seg);
        verts.push([0.0, 0.0, radius]); // Apex at phi = 0.
        for ir in 1..=n_rings {
            let phi = max_phi * (ir as f64) / (n_rings as f64);
            let sin_p = phi.sin();
            let cos_p = phi.cos();
            for is in 0..n_seg {
                let theta = TAU * (is as f64) / (n_seg as f64);
                let r_mod = radius * (1.0 + 0.12 * sin_p * sin_p * (2.0 * theta).cos());
                verts.push([
                    r_mod * sin_p * theta.cos(),
                    r_mod * sin_p * theta.sin(),
                    r_mod * cos_p,
                ]);
            }
        }

        let mut tris = Vec::with_capacity(n_seg + 2 * (n_rings - 1) * n_seg);
        for is in 0..n_seg {
            let next_s = (is + 1) % n_seg;
            tris.push([0, 1 + is, 1 + next_s]);
        }
        for ir in 1..n_rings {
            let row0 = 1 + (ir - 1) * n_seg;
            let row1 = 1 + ir * n_seg;
            for is in 0..n_seg {
                let next_s = (is + 1) % n_seg;
                let a = row0 + is;
                let b = row1 + is;
                let c = row1 + next_s;
                let d = row0 + next_s;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }

        let mesh = HalfEdgeMesh::from_indexed_triangles(&verts, &tris)?;
        let geom = MeshFaceGeom::compute(&mesh)?;
        let all_faces: Vec<usize> = (0..mesh.face_count()).collect();

        // Disk decomposition splits the > 90 deg overhanging dome into clean disk sub-patches,
        // and sparse harmonic UV parameterization has zero flipped triangles on every disk.
        let disks = decompose_patch_into_disks(&mesh, &geom, &all_faces);
        assert!(
            disks.len() >= 2,
            "120-deg overhanging dome must decompose into >= 2 disk sub-patches, got {}",
            disks.len()
        );
        let cfg = FitConfig {
            tolerance_mm: 0.05,
            nurbs_grid_size: 8,
            nurbs_degree: 3,
            ..FitConfig::default()
        };
        for (di, disk) in disks.iter().enumerate() {
            let uv_res = compute_harmonic_uv(&mesh, disk)?;
            assert_eq!(
                uv_res.flipped_triangles, 0,
                "harmonic UV must have zero flipped triangles on disk sub-patch {di}"
            );
            let fit = fit_nurbs_patch(&mesh, &geom, disk, &cfg)?;
            assert!(
                fit.max_error < cfg.tolerance_mm,
                "disk {di} (faces={}) NURBS max_error={} exceeded tol={}",
                disk.len(),
                fit.max_error,
                cfg.tolerance_mm
            );
        }
        let (model, _solid_id, report) = mesh_to_brep_analytic(&mesh, &cfg)?;
        assert!(
            report.nurbs_count >= 2,
            "expected >= 2 NURBS faces from 120-deg dome decomposition, got {}",
            report.nurbs_count
        );
        assert!(
            report.max_fit_error_mm < cfg.tolerance_mm,
            "NURBS max fit error {} exceeded tolerance {} (report: {report:?})",
            report.max_fit_error_mm,
            cfg.tolerance_mm
        );
        assert!(
            model
                .faces
                .iter()
                .all(|(_, f)| matches!(f.surface, Surface::Nurbs(_)))
        );
        Ok(())
    }
}
