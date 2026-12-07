//! Deterministic region-growing segmentation and analytic/NURBS surface fitting
//! for reverse-engineering triangle meshes into B-Rep faces.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::FRAC_PI_2;

use cadr_brep::Surface;
use cadr_nurbs::{NurbsSurface, basis_funs, find_span};

use crate::error::MeshError;
use crate::half_edge::{
    GEOM_EPS, HalfEdgeMesh, add3, cross3, dot3, norm_sq3, norm3, normalize3, orthonormal_basis,
    scale3, sub3, tri_area, tri_normal,
};

const PIVOT_TOL: f64 = 1e-14;

/// Configuration for analytic and NURBS mesh-to-B-Rep surface reconstruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitConfig {
    /// Maximum allowable point-to-surface fitting deviation in model units (mm).
    pub tolerance_mm: f64,
    /// Dihedral angle threshold in degrees separating sharp feature edges from smooth patches.
    pub feature_angle_deg: f64,
    /// Relative principal curvature jump threshold in `(0, 1]` for region-growing segmentation.
    pub curvature_tol: f64,
    /// Minimum triangle count required for a patch to be classified as a curved quadric primitive.
    pub min_quadric_triangles: usize,
    /// Initial number of NURBS control points along each UV direction for freeform surface fitting.
    pub nurbs_grid_size: usize,
    /// Polynomial degree (clamped to `[1, 3]`) for freeform NURBS surface fitting.
    pub nurbs_degree: usize,
    /// Maximum sewing tolerance in model units (mm).
    pub sew_tolerance_mm: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            tolerance_mm: 0.05,
            feature_angle_deg: 30.0,
            curvature_tol: 0.5,
            min_quadric_triangles: 6,
            nurbs_grid_size: 6,
            nurbs_degree: 3,
            sew_tolerance_mm: 1e-2,
        }
    }
}

impl FitConfig {
    /// Checks that all configuration parameters are finite and in valid ranges.
    pub(crate) fn check(&self) -> Result<(), MeshError> {
        if !self.tolerance_mm.is_finite() || self.tolerance_mm <= 0.0 {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::tolerance_mm must be finite and positive, got {}",
                self.tolerance_mm
            )));
        }
        if !self.feature_angle_deg.is_finite() || !(0.0..89.0).contains(&self.feature_angle_deg) {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::feature_angle_deg must be in [0, 89), got {}",
                self.feature_angle_deg
            )));
        }
        if !self.curvature_tol.is_finite() || self.curvature_tol <= 0.0 || self.curvature_tol > 1.0
        {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::curvature_tol must be in (0, 1], got {}",
                self.curvature_tol
            )));
        }
        if self.nurbs_grid_size < 2 {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::nurbs_grid_size must be >= 2, got {}",
                self.nurbs_grid_size
            )));
        }
        if self.nurbs_degree == 0 || self.nurbs_degree > 3 {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::nurbs_degree must be in 1..=3, got {}",
                self.nurbs_degree
            )));
        }
        if !self.sew_tolerance_mm.is_finite() || self.sew_tolerance_mm <= 0.0 {
            return Err(MeshError::InvalidInput(format!(
                "FitConfig::sew_tolerance_mm must be finite and positive, got {}",
                self.sew_tolerance_mm
            )));
        }
        Ok(())
    }
}

/// Summary report produced by [`crate::mesh_to_brep_analytic`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshToBRepReport {
    /// Number of reconstructed planar faces.
    pub plane_count: usize,
    /// Number of reconstructed cylindrical faces.
    pub cylinder_count: usize,
    /// Number of reconstructed spherical faces.
    pub sphere_count: usize,
    /// Number of reconstructed conical faces.
    pub cone_count: usize,
    /// Number of reconstructed toroidal faces.
    pub torus_count: usize,
    /// Number of reconstructed freeform NURBS faces.
    pub nurbs_count: usize,
    /// Maximum point-to-surface fitting deviation across all reconstructed faces (mm).
    pub max_fit_error_mm: f64,
    /// Whether the sewn B-Rep forms a closed watertight solid with zero free edges.
    pub watertight: bool,
}

/// PCA UV projection frame retained when a patch is fitted as a NURBS surface.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PcaUvFrame {
    pub(crate) origin: [f64; 3],
    pub(crate) u_axis: [f64; 3],
    pub(crate) v_axis: [f64; 3],
    pub(crate) u_min: f64,
    pub(crate) u_span: f64,
    pub(crate) v_min: f64,
    pub(crate) v_span: f64,
}

impl PcaUvFrame {
    pub(crate) fn project(&self, p: [f64; 3]) -> [f64; 2] {
        let d = sub3(p, self.origin);
        let u = ((dot3(d, self.u_axis) - self.u_min) / self.u_span).clamp(0.0, 1.0);
        let v = ((dot3(d, self.v_axis) - self.v_min) / self.v_span).clamp(0.0, 1.0);
        [u, v]
    }
}

/// Result of fitting a surface to a single segmented triangle patch.
#[derive(Debug, Clone)]
pub(crate) struct FittedSurface {
    pub(crate) surface: Surface,
    pub(crate) sense: bool,
    pub(crate) max_error: f64,
    pub(crate) rms_error: f64,
    pub(crate) nurbs_frame: Option<PcaUvFrame>,
}

/// Precomputed per-face geometry for segmentation and fitting.
pub(crate) struct MeshFaceGeom {
    pub(crate) normals: Vec<[f64; 3]>,
    pub(crate) areas: Vec<f64>,
    pub(crate) centroids: Vec<[f64; 3]>,
    pub(crate) bbox_diag: f64,
}

impl MeshFaceGeom {
    pub(crate) fn compute(mesh: &HalfEdgeMesh) -> Result<Self, MeshError> {
        let vertices = mesh.vertices();
        let faces = mesh.faces();
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for v in vertices {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v.position[k]);
                bmax[k] = bmax[k].max(v.position[k]);
            }
        }
        let bbox_diag = norm3(sub3(bmax, bmin)).max(1.0);

        let mut normals = Vec::with_capacity(faces.len());
        let mut areas = Vec::with_capacity(faces.len());
        let mut centroids = Vec::with_capacity(faces.len());
        for f in faces {
            let [i0, i1, i2] = mesh.face_vertices(f.half_edge);
            let p0 = vertices[i0].position;
            let p1 = vertices[i1].position;
            let p2 = vertices[i2].position;
            let n = tri_normal(p0, p1, p2).ok_or_else(|| {
                MeshError::DegenerateGeometry("mesh contains a degenerate triangle".to_string())
            })?;
            normals.push(n);
            areas.push(tri_area(p0, p1, p2));
            centroids.push(scale3(add3(add3(p0, p1), p2), 1.0 / 3.0));
        }

        Ok(Self {
            normals,
            areas,
            centroids,
            bbox_diag,
        })
    }
}

/// Deterministic region-growing segmentation using dihedral angle and smooth-edge curvature.
///
/// Returns `(clusters, face_cluster_id)` where every cluster is a deterministic list of face
/// indices ordered by BFS discovery from the lowest unvisited face index.
pub(crate) fn segment_mesh(
    mesh: &HalfEdgeMesh,
    geom: &MeshFaceGeom,
    config: &FitConfig,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n_faces = mesh.face_count();
    let half_edges = mesh.half_edges();
    let faces = mesh.faces();
    let cos_feat = config.feature_angle_deg.to_radians().cos();

    // Estimate per-face principal curvature magnitude strictly across smooth (non-sharp) edges
    // so sharp 90-degree rims never bleed curvature into adjacent flat caps.
    let mut face_curv_max = vec![0.0_f64; n_faces];
    let mut face_curv_min = vec![0.0_f64; n_faces];
    let mut face_smooth_deg = vec![0usize; n_faces];

    for (fi, face) in faces.iter().enumerate() {
        let h0 = face.half_edge;
        let hes = [h0, half_edges[h0].next, half_edges[h0].prev];
        let nf_cur = geom.normals[fi];
        let cf_cur = geom.centroids[fi];

        let mut k_samples = [0.0_f64; 3];
        let mut k_count = 0usize;
        for he_idx in hes {
            if let Some(twin) = half_edges[he_idx].twin {
                let nb = half_edges[twin].face;
                let n_nb = geom.normals[nb];
                if dot3(nf_cur, n_nb) < cos_feat {
                    continue;
                }
                let dc = sub3(geom.centroids[nb], cf_cur);
                let dc_sq = norm_sq3(dc);
                if dc_sq <= GEOM_EPS * GEOM_EPS {
                    continue;
                }
                let dn = sub3(n_nb, nf_cur);
                // Normal curvature estimate along the dual edge between centroids.
                let k_est = dot3(dn, dc) / dc_sq;
                if k_count < 3 {
                    k_samples[k_count] = k_est;
                    k_count += 1;
                }
            }
        }
        face_smooth_deg[fi] = k_count;
        if k_count > 0 {
            let mut kmax = f64::NEG_INFINITY;
            let mut kmin = f64::INFINITY;
            for &val in &k_samples[..k_count] {
                kmax = kmax.max(val);
                kmin = kmin.min(val);
            }
            face_curv_max[fi] = kmax;
            face_curv_min[fi] = kmin;
        }
    }

    let flat_eps = 1e-3 / geom.bbox_diag;
    let k_ref = 1e-2 / geom.bbox_diag;
    let mut face_curv_mag = vec![0.0_f64; n_faces];
    for fi in 0..n_faces {
        face_curv_mag[fi] = face_curv_max[fi].abs().max(face_curv_min[fi].abs());
    }

    let mut face_cluster: Vec<Option<usize>> = vec![None; n_faces];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for seed in 0..n_faces {
        if face_cluster[seed].is_some() {
            continue;
        }
        let cid = clusters.len();
        let seed_flat = face_smooth_deg[seed] == 3 && face_curv_mag[seed] <= flat_eps;

        let mut members = Vec::new();
        let mut queue = VecDeque::new();
        face_cluster[seed] = Some(cid);
        queue.push_back(seed);

        while let Some(f) = queue.pop_front() {
            members.push(f);
            let h0 = faces[f].half_edge;
            let hes = [h0, half_edges[h0].next, half_edges[h0].prev];
            let mut neighbors = BTreeSet::new();
            for he_idx in hes {
                if let Some(twin) = half_edges[he_idx].twin {
                    neighbors.insert(half_edges[twin].face);
                }
            }

            for nf in neighbors {
                if face_cluster[nf].is_some() {
                    continue;
                }
                // Gate 1: sharp dihedral feature edge.
                if dot3(geom.normals[f], geom.normals[nf]) < cos_feat {
                    continue;
                }
                // Only apply curvature gates when both faces are fully interior (3 smooth
                // neighbors) so open/feature boundary triangles on ruled surfaces whose
                // remaining 2 smooth neighbors lie along flat rulings are not split off.
                if face_smooth_deg[f] == 3 && face_smooth_deg[nf] == 3 {
                    // Gate 2: flat vs curved separation (detects tangent plane-to-cylinder blends).
                    let nf_flat = face_curv_mag[nf] <= flat_eps;
                    if seed_flat != nf_flat {
                        let k_other = if seed_flat {
                            face_curv_mag[nf]
                        } else {
                            face_curv_mag[f]
                        };
                        if k_other > 5.0 * flat_eps {
                            continue;
                        }
                    }
                    // Gate 3: relative principal curvature jump across smooth edges.
                    if !seed_flat {
                        let ka = face_curv_mag[f];
                        let kb = face_curv_mag[nf];
                        let rel_jump = (ka - kb).abs() / (ka + kb + k_ref);
                        if rel_jump > config.curvature_tol {
                            continue;
                        }
                    }
                }

                face_cluster[nf] = Some(cid);
                queue.push_back(nf);
            }
        }

        clusters.push(members);
    }

    let face_cluster_id: Vec<usize> = face_cluster
        .into_iter()
        .map(|opt| opt.unwrap_or(0))
        .collect();
    (clusters, face_cluster_id)
}

/// Fits and classifies the best analytic or NURBS surface for a segmented triangle patch.
pub(crate) fn fit_patch_surface(
    mesh: &HalfEdgeMesh,
    geom: &MeshFaceGeom,
    members: &[usize],
    config: &FitConfig,
) -> Result<FittedSurface, MeshError> {
    let vertices = mesh.vertices();
    let faces = mesh.faces();

    let mut unique_vids = BTreeSet::new();
    for &fi in members {
        for vi in mesh.face_vertices(faces[fi].half_edge) {
            unique_vids.insert(vi);
        }
    }
    let points: Vec<[f64; 3]> = unique_vids
        .iter()
        .map(|&vi| vertices[vi].position)
        .collect();
    if points.len() < 3 {
        return Err(MeshError::DegenerateGeometry(
            "patch has fewer than 3 unique vertices".to_string(),
        ));
    }

    // 1. Always try Plane first (simplest canonical primitive).
    if let Some(plane_fit) = fit_plane(&points, geom, members)?
        && plane_fit.max_error <= config.tolerance_mm
    {
        return Ok(plane_fit);
    }

    // 2. Try analytic quadrics and torus when patch has enough triangles:
    //    Plane (above) -> Sphere / Cylinder / Cone -> Torus -> Nurbs.
    if members.len() >= config.min_quadric_triangles {
        let mut best_quadric: Option<FittedSurface> = None;
        let candidates = [
            fit_sphere(&points, geom, members)?,
            fit_cylinder(&points, geom, members)?,
            fit_cone(&points, geom, members)?,
        ];
        for cand in candidates.into_iter().flatten() {
            if cand.max_error <= config.tolerance_mm {
                let replace = match &best_quadric {
                    None => true,
                    Some(prev) => cand.rms_error < prev.rms_error,
                };
                if replace {
                    best_quadric = Some(cand);
                }
            }
        }
        if let Some(q) = best_quadric {
            return Ok(q);
        }

        if let Some(torus_fit) = fit_torus_patch(&points, geom, members)?
            && torus_fit.max_error <= config.tolerance_mm
        {
            return Ok(torus_fit);
        }
    }

    // 3. Fallback: fit a smooth clamped NURBS surface over the patch's PCA UV frame.
    fit_nurbs_patch(&points, geom, members, config)
}

/// Fits a plane via 3x3 point covariance eigendecomposition (`n . (p - c) = 0`).
fn fit_plane(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
) -> Result<Option<FittedSurface>, MeshError> {
    let n_pts = points.len() as f64;
    let mut centroid = [0.0; 3];
    for &p in points {
        centroid = add3(centroid, p);
    }
    centroid = scale3(centroid, 1.0 / n_pts);

    let mut cov = [[0.0; 3]; 3];
    for &p in points {
        let d = sub3(p, centroid);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }

    let (_evals, evecs) = jacobi_eigen_3x3(cov);
    let mut normal = evecs[0];

    let mut n_avg = [0.0; 3];
    for &fi in members {
        n_avg = add3(n_avg, scale3(geom.normals[fi], geom.areas[fi]));
    }
    if dot3(normal, n_avg) < 0.0 {
        normal = scale3(normal, -1.0);
    }

    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &p in points {
        let d = dot3(sub3(p, centroid), normal).abs();
        max_err = max_err.max(d);
        sum_sq += d * d;
    }
    let rms_err = (sum_sq / n_pts).sqrt();

    let surface = Surface::plane(centroid, normal)?;
    Ok(Some(FittedSurface {
        surface,
        sense: true,
        max_error: max_err,
        rms_error: rms_err,
        nurbs_frame: None,
    }))
}

/// Fits an algebraic + Gauss-Newton sphere (`|p - c|^2 = r^2`).
fn fit_sphere(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
) -> Result<Option<FittedSurface>, MeshError> {
    if points.len() < 4 {
        return Ok(None);
    }
    let n_pts = points.len() as f64;
    let mut mean = [0.0; 3];
    for &p in points {
        mean = add3(mean, p);
    }
    mean = scale3(mean, 1.0 / n_pts);

    // 4x4 normal equations for 2*c.q + (r^2 - |c|^2) = |q|^2.
    let mut ata = vec![0.0_f64; 16];
    let mut atb = vec![0.0_f64; 4];
    for &p in points {
        let q = sub3(p, mean);
        let row = [q[0], q[1], q[2], 1.0];
        let rhs = norm_sq3(q);
        for r in 0..4 {
            atb[r] += row[r] * rhs;
            for c in 0..4 {
                ata[r * 4 + c] += row[r] * row[c];
            }
        }
    }

    let Some(sol) = solve_linear_system(&ata, 4, &atb) else {
        return Ok(None);
    };
    let mut center = [
        mean[0] + 0.5 * sol[0],
        mean[1] + 0.5 * sol[1],
        mean[2] + 0.5 * sol[2],
    ];
    let c_local = [0.5 * sol[0], 0.5 * sol[1], 0.5 * sol[2]];
    let r_sq = sol[3] + norm_sq3(c_local);
    if !r_sq.is_finite() || r_sq <= GEOM_EPS {
        return Ok(None);
    }
    let mut radius = r_sq.sqrt();

    // Reject absurdly huge-radius spheres that degenerate into planes.
    if radius > 1e3 * geom.bbox_diag {
        return Ok(None);
    }

    // 5 iterations of geometric Gauss-Newton refinement minimizing sum (|p - c| - r)^2.
    for _ in 0..5 {
        let mut jtj = vec![0.0_f64; 16];
        let mut jtr = vec![0.0_f64; 4];
        for &p in points {
            let diff = sub3(p, center);
            let dist = norm3(diff);
            if dist <= GEOM_EPS {
                continue;
            }
            let u = scale3(diff, 1.0 / dist);
            let res = dist - radius;
            let jac = [-u[0], -u[1], -u[2], -1.0];
            for r in 0..4 {
                jtr[r] -= jac[r] * res;
                for c in 0..4 {
                    jtj[r * 4 + c] += jac[r] * jac[c];
                }
            }
        }
        let Some(delta) = solve_linear_system(&jtj, 4, &jtr) else {
            break;
        };
        let next_r = radius + delta[3];
        if !next_r.is_finite() || next_r <= GEOM_EPS {
            break;
        }
        center = [
            center[0] + delta[0],
            center[1] + delta[1],
            center[2] + delta[2],
        ];
        radius = next_r;
        if (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2] + delta[3] * delta[3])
            .sqrt()
            < 1e-11
        {
            break;
        }
    }

    // Check normal agreement with sphere radial normals.
    let mut area_sum = 0.0_f64;
    let mut dot_sum = 0.0_f64;
    let mut abs_dot_sum = 0.0_f64;
    for &fi in members {
        let Some(rad) = normalize3(sub3(geom.centroids[fi], center)) else {
            return Ok(None);
        };
        let d = dot3(geom.normals[fi], rad);
        let a = geom.areas[fi];
        area_sum += a;
        dot_sum += a * d;
        abs_dot_sum += a * d.abs();
    }
    if area_sum <= GEOM_EPS || (dot_sum.abs() / area_sum) < 0.85 || (abs_dot_sum / area_sum) < 0.85
    {
        return Ok(None);
    }
    let sense = dot_sum >= 0.0;

    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &p in points {
        let e = (norm3(sub3(p, center)) - radius).abs();
        max_err = max_err.max(e);
        sum_sq += e * e;
    }
    let rms_err = (sum_sq / n_pts).sqrt();

    let surface = Surface::sphere(center, [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), radius)?;
    Ok(Some(FittedSurface {
        surface,
        sense,
        max_error: max_err,
        rms_error: rms_err,
        nurbs_frame: None,
    }))
}

/// Fits a cylinder by normal covariance axis estimation and 2D Kasa + Gauss-Newton circle fit.
fn fit_cylinder(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
) -> Result<Option<FittedSurface>, MeshError> {
    if points.len() < 5 {
        return Ok(None);
    }

    // Step 1: Axis estimation from area-weighted normal covariance (smallest singular vector).
    let mut n_cov = [[0.0; 3]; 3];
    for &fi in members {
        let n = geom.normals[fi];
        let a = geom.areas[fi];
        for r in 0..3 {
            for c in 0..3 {
                n_cov[r][c] += a * n[r] * n[c];
            }
        }
    }
    let (evals, evecs) = jacobi_eigen_3x3(n_cov);
    if evals[2] <= GEOM_EPS || evals[0] > 0.1 * evals[2] || evals[1] < 1e-4 * evals[2] {
        return Ok(None);
    }
    let mut axis = evecs[0];

    // Step 2: Project vertices onto plane perpendicular to axis and fit 2D Kasa + GN circle.
    let n_pts = points.len() as f64;
    let mut mean = [0.0; 3];
    for &p in points {
        mean = add3(mean, p);
    }
    mean = scale3(mean, 1.0 / n_pts);

    let Some((u_dir, v_dir)) = orthonormal_basis(axis) else {
        return Ok(None);
    };
    let pts_2d: Vec<[f64; 2]> = points
        .iter()
        .map(|&p| {
            let d = sub3(p, mean);
            [dot3(d, u_dir), dot3(d, v_dir)]
        })
        .collect();

    let Some((cx, cy, mut radius)) = fit_circle_2d(&pts_2d) else {
        return Ok(None);
    };
    if radius > 1e3 * geom.bbox_diag {
        return Ok(None);
    }
    let mut origin = add3(mean, add3(scale3(u_dir, cx), scale3(v_dir, cy)));

    // Step 3: 5 iterations of 3D Gauss-Newton refinement on (c_u, c_v, d_u, d_v, r).
    for _ in 0..5 {
        let Some((bu, bv)) = orthonormal_basis(axis) else {
            break;
        };
        let mut jtj = vec![0.0_f64; 25];
        let mut jtr = vec![0.0_f64; 5];
        for &p in points {
            let d = sub3(p, origin);
            let z = dot3(d, axis);
            let rad = sub3(d, scale3(axis, z));
            let dist = norm3(rad);
            if dist <= GEOM_EPS {
                continue;
            }
            let r_hat = scale3(rad, 1.0 / dist);
            let res = dist - radius;
            let jac = [
                -dot3(r_hat, bu),
                -dot3(r_hat, bv),
                -z * dot3(r_hat, bu),
                -z * dot3(r_hat, bv),
                -1.0,
            ];
            for r in 0..5 {
                jtr[r] -= jac[r] * res;
                for c in 0..5 {
                    jtj[r * 5 + c] += jac[r] * jac[c];
                }
            }
        }
        // Small damping for numerical stability on partial arcs.
        for k in 0..5 {
            jtj[k * 5 + k] += 1e-12;
        }
        let Some(delta) = solve_linear_system(&jtj, 5, &jtr) else {
            break;
        };
        let next_r = radius + delta[4];
        if !next_r.is_finite() || next_r <= GEOM_EPS {
            break;
        }
        let next_axis_raw = add3(axis, add3(scale3(bu, delta[2]), scale3(bv, delta[3])));
        let Some(next_axis) = normalize3(next_axis_raw) else {
            break;
        };
        origin = add3(origin, add3(scale3(bu, delta[0]), scale3(bv, delta[1])));
        axis = next_axis;
        radius = next_r;
        let step_sq: f64 = delta.iter().map(|v| v * v).sum();
        if step_sq.sqrt() < 1e-11 {
            break;
        }
    }

    // Re-center origin at the projection of `mean` onto the cylinder axis.
    let z_mean = dot3(sub3(mean, origin), axis);
    origin = add3(origin, scale3(axis, z_mean));

    // Check normal consistency with cylinder radial direction.
    let mut area_sum = 0.0_f64;
    let mut dot_sum = 0.0_f64;
    let mut abs_dot_sum = 0.0_f64;
    for &fi in members {
        let d = sub3(geom.centroids[fi], origin);
        let rad = sub3(d, scale3(axis, dot3(d, axis)));
        let Some(r_hat) = normalize3(rad) else {
            return Ok(None);
        };
        let proj = dot3(geom.normals[fi], r_hat);
        let a = geom.areas[fi];
        area_sum += a;
        dot_sum += a * proj;
        abs_dot_sum += a * proj.abs();
    }
    if area_sum <= GEOM_EPS || (dot_sum.abs() / area_sum) < 0.85 || (abs_dot_sum / area_sum) < 0.85
    {
        return Ok(None);
    }
    let sense = dot_sum >= 0.0;

    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &p in points {
        let d = sub3(p, origin);
        let rad = sub3(d, scale3(axis, dot3(d, axis)));
        let e = (norm3(rad) - radius).abs();
        max_err = max_err.max(e);
        sum_sq += e * e;
    }
    let rms_err = (sum_sq / n_pts).sqrt();

    let surface = Surface::cylinder(origin, axis, None, radius)?;
    Ok(Some(FittedSurface {
        surface,
        sense,
        max_error: max_err,
        rms_error: rms_err,
        nurbs_frame: None,
    }))
}

/// 2D Kasa linear least-squares circle fit followed by Gauss-Newton geometric refinement.
pub(crate) fn fit_circle_2d(pts: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mut ata = vec![0.0_f64; 9];
    let mut atb = vec![0.0_f64; 3];
    for &[x, y] in pts {
        let row = [x, y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            atb[r] += row[r] * rhs;
            for c in 0..3 {
                ata[r * 3 + c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_linear_system(&ata, 3, &atb)?;
    let mut cx = 0.5 * sol[0];
    let mut cy = 0.5 * sol[1];
    let r_sq = sol[2] + cx * cx + cy * cy;
    if !r_sq.is_finite() || r_sq <= GEOM_EPS {
        return None;
    }
    let mut r = r_sq.sqrt();

    for _ in 0..5 {
        let mut jtj = vec![0.0_f64; 9];
        let mut jtr = vec![0.0_f64; 3];
        for &[x, y] in pts {
            let dx = x - cx;
            let dy = y - cy;
            let dist = dx.hypot(dy);
            if dist <= GEOM_EPS {
                continue;
            }
            let res = dist - r;
            let jac = [-dx / dist, -dy / dist, -1.0];
            for row in 0..3 {
                jtr[row] -= jac[row] * res;
                for col in 0..3 {
                    jtj[row * 3 + col] += jac[row] * jac[col];
                }
            }
        }
        let Some(delta) = solve_linear_system(&jtj, 3, &jtr) else {
            break;
        };
        let next_r = r + delta[2];
        if !next_r.is_finite() || next_r <= GEOM_EPS {
            break;
        }
        cx += delta[0];
        cy += delta[1];
        r = next_r;
        if (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt() < 1e-11 {
            break;
        }
    }

    Some((cx, cy, r))
}

/// Fits a circular cone via centered normal covariance (axis), tangent-plane intersection (apex),
/// and radial linear regression along the axis (half-angle & apex refinement).
fn fit_cone(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
) -> Result<Option<FittedSurface>, MeshError> {
    if points.len() < 5 {
        return Ok(None);
    }

    // Step 1: Axis from centered normal covariance (normals lie on a circle on the unit sphere).
    let mut area_sum = 0.0_f64;
    let mut n_mean = [0.0; 3];
    for &fi in members {
        let a = geom.areas[fi];
        area_sum += a;
        n_mean = add3(n_mean, scale3(geom.normals[fi], a));
    }
    if area_sum <= GEOM_EPS {
        return Ok(None);
    }
    n_mean = scale3(n_mean, 1.0 / area_sum);

    let mut cov = [[0.0; 3]; 3];
    for &fi in members {
        let dn = sub3(geom.normals[fi], n_mean);
        let a = geom.areas[fi];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += a * dn[r] * dn[c];
            }
        }
    }
    let (evals, evecs) = jacobi_eigen_3x3(cov);
    if evals[2] <= GEOM_EPS || evals[0] > 0.1 * evals[2] || evals[1] < 1e-4 * evals[2] {
        return Ok(None);
    }
    let mut axis = evecs[0];

    let sin_est = dot3(n_mean, axis).abs();
    let min_sin = 1.0_f64.to_radians().sin();
    let max_sin = 89.0_f64.to_radians().sin();
    if sin_est <= min_sin || sin_est >= max_sin {
        return Ok(None);
    }

    // Step 2: Apex from tangent-plane intersection: (sum w_j n_j n_j^T) A = sum w_j (n_j . m_j) n_j.
    let mut ata = vec![0.0_f64; 9];
    let mut atb = vec![0.0_f64; 3];
    for &fi in members {
        let n = geom.normals[fi];
        let m = geom.centroids[fi];
        let a = geom.areas[fi];
        let rhs = dot3(n, m);
        for r in 0..3 {
            atb[r] += a * n[r] * rhs;
            for c in 0..3 {
                ata[r * 3 + c] += a * n[r] * n[c];
            }
        }
    }
    let Some(apex_vec) = solve_linear_system(&ata, 3, &atb) else {
        return Ok(None);
    };
    let mut apex = [apex_vec[0], apex_vec[1], apex_vec[2]];

    // Step 3: Orient axis from apex toward the patch points, then run radial linear regression.
    let n_pts = points.len() as f64;
    let mut t_mean = 0.0_f64;
    for &p in points {
        t_mean += dot3(sub3(p, apex), axis);
    }
    t_mean /= n_pts;
    if t_mean < 0.0 {
        axis = scale3(axis, -1.0);
    }

    let mut sum_t = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut sum_tt = 0.0_f64;
    let mut sum_tr = 0.0_f64;
    for &p in points {
        let d = sub3(p, apex);
        let t = dot3(d, axis);
        let rad = norm3(sub3(d, scale3(axis, t)));
        sum_t += t;
        sum_r += rad;
        sum_tt += t * t;
        sum_tr += t * rad;
    }
    let denom = n_pts * sum_tt - sum_t * sum_t;
    if denom.abs() <= GEOM_EPS {
        return Ok(None);
    }
    let slope = (n_pts * sum_tr - sum_t * sum_r) / denom;
    let intercept = (sum_r - slope * sum_t) / n_pts;
    if !slope.is_finite() || slope <= 1e-3 {
        return Ok(None);
    }
    let half_angle = slope.atan();
    if !half_angle.is_finite()
        || half_angle <= 0.5_f64.to_radians()
        || half_angle >= FRAC_PI_2 - 0.5_f64.to_radians()
    {
        return Ok(None);
    }
    // Shift apex along axis so r(0) == 0.
    apex = add3(apex, scale3(axis, -intercept / slope));

    // Check normal consistency with Surface::Cone outward normal: cos(a)*radial - sin(a)*axis.
    let (sa, ca) = half_angle.sin_cos();
    let mut dot_sum = 0.0_f64;
    let mut abs_dot_sum = 0.0_f64;
    for &fi in members {
        let d = sub3(geom.centroids[fi], apex);
        let t = dot3(d, axis);
        let rad = sub3(d, scale3(axis, t));
        let Some(r_hat) = normalize3(rad) else {
            continue;
        };
        let n_expected = sub3(scale3(r_hat, ca), scale3(axis, sa));
        let proj = dot3(geom.normals[fi], n_expected);
        let a = geom.areas[fi];
        dot_sum += a * proj;
        abs_dot_sum += a * proj.abs();
    }
    if (dot_sum.abs() / area_sum) < 0.85 || (abs_dot_sum / area_sum) < 0.85 {
        return Ok(None);
    }
    let sense = dot_sum >= 0.0;

    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &p in points {
        let d = sub3(p, apex);
        let t = dot3(d, axis);
        let rad = norm3(sub3(d, scale3(axis, t)));
        let e = if t >= 0.0 {
            (rad * ca - t * sa).abs()
        } else {
            norm3(d)
        };
        max_err = max_err.max(e);
        sum_sq += e * e;
    }
    let rms_err = (sum_sq / n_pts).sqrt();

    let surface = Surface::cone(apex, axis, None, half_angle)?;
    Ok(Some(FittedSurface {
        surface,
        sense,
        max_error: max_err,
        rms_error: rms_err,
        nurbs_frame: None,
    }))
}

/// Fits a torus via Plucker axis estimation, meridional `(rho, z)` circle fit for `(R, r)`,
/// and damped 3D Gauss-Newton refinement on `(center, axis, major_radius, minor_radius)`.
fn fit_torus_patch(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
) -> Result<Option<FittedSurface>, MeshError> {
    if points.len() < 8 {
        return Ok(None);
    }

    let n_pts = points.len() as f64;
    let mut p_mean = [0.0; 3];
    for &p in points {
        p_mean = add3(p_mean, p);
    }
    p_mean = scale3(p_mean, 1.0 / n_pts);

    let mut sum_sq_scale = 0.0_f64;
    for &p in points {
        sum_sq_scale += norm_sq3(sub3(p, p_mean));
    }
    let scale = (sum_sq_scale / n_pts).sqrt();
    if !scale.is_finite() || scale <= GEOM_EPS {
        return Ok(None);
    }

    // Step 1: Surface-of-revolution Plucker moment matrix:
    // Every normal line intersects the torus axis, so ((q_i x n_i) . a) + (m . n_i) = 0.
    let mut plucker = [[0.0_f64; 6]; 6];
    for &fi in members {
        let q = scale3(sub3(geom.centroids[fi], p_mean), 1.0 / scale);
        let n = geom.normals[fi];
        let qn = cross3(q, n);
        let row = [qn[0], qn[1], qn[2], n[0], n[1], n[2]];
        let w = geom.areas[fi];
        for r in 0..6 {
            for c in 0..6 {
                plucker[r][c] += w * row[r] * row[c];
            }
        }
    }

    let (evals, evecs) = jacobi_eigen_6x6(plucker);
    if !evals[5].is_finite() || evals[5] <= GEOM_EPS || evals[0] > 0.1 * evals[5] {
        return Ok(None);
    }
    let eig = evecs[0];
    let a_raw = [eig[0], eig[1], eig[2]];
    let a_len = norm3(a_raw);
    if !a_len.is_finite() || a_len < 1e-4 {
        return Ok(None);
    }
    let mut axis = scale3(a_raw, 1.0 / a_len);
    let m_local = scale3([eig[3], eig[4], eig[5]], scale / a_len);
    let c_axis = add3(p_mean, cross3(axis, m_local));

    // Step 2: Project vertices into meridional half-plane (rho, z) and fit tube circle (R, z_c, r).
    let mut meridional = Vec::with_capacity(points.len());
    for &p in points {
        let d = sub3(p, c_axis);
        let z = dot3(d, axis);
        let rho = norm3(sub3(d, scale3(axis, z)));
        meridional.push([rho, z]);
    }
    let Some((mut major_radius, z_c, mut minor_radius)) = fit_circle_2d(&meridional) else {
        return Ok(None);
    };
    if !major_radius.is_finite()
        || !minor_radius.is_finite()
        || major_radius <= GEOM_EPS
        || minor_radius <= GEOM_EPS
        || major_radius > 1e3 * geom.bbox_diag
        || minor_radius > 1e3 * geom.bbox_diag
    {
        return Ok(None);
    }
    let mut center = add3(c_axis, scale3(axis, z_c));

    // Step 3: Damped 3D Gauss-Newton refinement minimizing sum (sqrt((rho - R)^2 + z^2) - r)^2.
    let eval_sse = |c: [f64; 3], ax: [f64; 3], r_maj: f64, r_min: f64| -> f64 {
        let mut sse = 0.0_f64;
        for &p in points {
            let d = sub3(p, c);
            let z = dot3(d, ax);
            let rho = norm3(sub3(d, scale3(ax, z)));
            let res = (rho - r_maj).hypot(z) - r_min;
            sse += res * res;
        }
        sse
    };

    let mut cur_sse = eval_sse(center, axis, major_radius, minor_radius);
    let mut damping = 1e-9_f64;

    for _ in 0..15 {
        let Some((bu, bv)) = orthonormal_basis(axis) else {
            break;
        };
        let mut jtj = vec![0.0_f64; 49];
        let mut jtr = vec![0.0_f64; 7];
        for &p in points {
            let d = sub3(p, center);
            let z = dot3(d, axis);
            let q = sub3(d, scale3(axis, z));
            let rho = norm3(q);
            if rho <= GEOM_EPS {
                continue;
            }
            let e_r = scale3(q, 1.0 / rho);
            let dr = rho - major_radius;
            let dist = dr.hypot(z);
            if dist <= GEOM_EPS {
                continue;
            }
            let res = dist - minor_radius;
            let n_r = dr / dist;
            let n_z = z / dist;
            let u_r = dot3(e_r, bu);
            let v_r = dot3(e_r, bv);
            let jac = [
                -n_r * u_r,
                -n_r * v_r,
                -n_z,
                major_radius * n_z * u_r,
                major_radius * n_z * v_r,
                -n_r,
                -1.0,
            ];
            for row in 0..7 {
                jtr[row] -= jac[row] * res;
                for col in 0..7 {
                    jtj[row * 7 + col] += jac[row] * jac[col];
                }
            }
        }
        for k in 0..7 {
            jtj[k * 7 + k] += damping;
        }
        let Some(delta) = solve_linear_system(&jtj, 7, &jtr) else {
            damping *= 10.0;
            if damping > 1e6 {
                break;
            }
            continue;
        };

        let next_r_maj = major_radius + delta[5];
        let next_r_min = minor_radius + delta[6];
        let next_center = add3(
            center,
            add3(
                add3(scale3(bu, delta[0]), scale3(bv, delta[1])),
                scale3(axis, delta[2]),
            ),
        );
        let next_axis_opt =
            normalize3(add3(axis, add3(scale3(bu, delta[3]), scale3(bv, delta[4]))));
        let valid = next_r_maj.is_finite()
            && next_r_min.is_finite()
            && next_r_maj > GEOM_EPS
            && next_r_min > GEOM_EPS
            && next_r_maj <= 1e3 * geom.bbox_diag
            && next_r_min <= 1e3 * geom.bbox_diag;

        if valid && let Some(next_axis) = next_axis_opt {
            let next_sse = eval_sse(next_center, next_axis, next_r_maj, next_r_min);
            if next_sse <= cur_sse {
                center = next_center;
                axis = next_axis;
                major_radius = next_r_maj;
                minor_radius = next_r_min;
                cur_sse = next_sse;
                damping = (damping * 0.3).max(1e-12);
                let step_sq: f64 = delta.iter().map(|v| v * v).sum();
                if step_sq.sqrt() < 1e-11 {
                    break;
                }
                continue;
            }
        }
        damping *= 10.0;
        if damping > 1e6 {
            break;
        }
    }

    // Reject degenerate tori that collapse to a sphere (R ~ 0).
    if major_radius <= 1e-2 * minor_radius {
        return Ok(None);
    }

    // Step 4: Check normal agreement with tube radial normals from tube centerline.
    let mut area_sum = 0.0_f64;
    let mut dot_sum = 0.0_f64;
    let mut abs_dot_sum = 0.0_f64;
    for &fi in members {
        let d = sub3(geom.centroids[fi], center);
        let z = dot3(d, axis);
        let q = sub3(d, scale3(axis, z));
        let Some(e_r) = normalize3(q) else {
            return Ok(None);
        };
        let tube_center = add3(center, scale3(e_r, major_radius));
        let Some(n_expected) = normalize3(sub3(geom.centroids[fi], tube_center)) else {
            return Ok(None);
        };
        let proj = dot3(geom.normals[fi], n_expected);
        let a = geom.areas[fi];
        area_sum += a;
        dot_sum += a * proj;
        abs_dot_sum += a * proj.abs();
    }
    if area_sum <= GEOM_EPS || (dot_sum.abs() / area_sum) < 0.85 || (abs_dot_sum / area_sum) < 0.85
    {
        return Ok(None);
    }
    let sense = dot_sum >= 0.0;

    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &p in points {
        let d = sub3(p, center);
        let z = dot3(d, axis);
        let rho = norm3(sub3(d, scale3(axis, z)));
        let e = ((rho - major_radius).hypot(z) - minor_radius).abs();
        max_err = max_err.max(e);
        sum_sq += e * e;
    }
    let rms_err = (sum_sq / n_pts).sqrt();

    let surface = Surface::torus(center, axis, None, major_radius, minor_radius)?;
    Ok(Some(FittedSurface {
        surface,
        sense,
        max_error: max_err,
        rms_error: rms_err,
        nurbs_frame: None,
    }))
}

/// Fits a smooth clamped NURBS surface over the patch's PCA UV parameterization via
/// regularized least-squares control-point grid solve.
fn fit_nurbs_patch(
    points: &[[f64; 3]],
    geom: &MeshFaceGeom,
    members: &[usize],
    config: &FitConfig,
) -> Result<FittedSurface, MeshError> {
    let n_pts = points.len() as f64;
    let mut centroid = [0.0; 3];
    for &p in points {
        centroid = add3(centroid, p);
    }
    centroid = scale3(centroid, 1.0 / n_pts);

    let mut cov = [[0.0; 3]; 3];
    for &p in points {
        let d = sub3(p, centroid);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let (_evals, evecs) = jacobi_eigen_3x3(cov);
    let u_axis = evecs[2];
    let mut v_axis = evecs[1];

    let mut n_avg = [0.0; 3];
    for &fi in members {
        n_avg = add3(n_avg, scale3(geom.normals[fi], geom.areas[fi]));
    }
    if dot3(cross3(u_axis, v_axis), n_avg) < 0.0 {
        v_axis = scale3(v_axis, -1.0);
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in points {
        let d = sub3(p, centroid);
        let u = dot3(d, u_axis);
        let v = dot3(d, v_axis);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let u_span = (u_max - u_min).max(1e-6);
    let v_span = (v_max - v_min).max(1e-6);
    let frame = PcaUvFrame {
        origin: centroid,
        u_axis,
        v_axis,
        u_min,
        u_span,
        v_min,
        v_span,
    };

    // Include patch vertices plus triangle centroids so the least-squares solve is well-conditioned.
    let mut samples: Vec<([f64; 2], [f64; 3])> = Vec::with_capacity(points.len() + members.len());
    for &p in points {
        samples.push((frame.project(p), p));
    }
    for &fi in members {
        let c = geom.centroids[fi];
        samples.push((frame.project(c), c));
    }

    let mut best_fit: Option<FittedSurface> = None;
    let start_grid = config.nurbs_grid_size.clamp(2, 10);
    for grid_n in [start_grid, (start_grid + 2).min(10), 10] {
        let deg = config.nurbs_degree.min(grid_n - 1).max(1);
        let knots_u = clamped_uniform_knots(grid_n, deg);
        let knots_v = clamped_uniform_knots(grid_n, deg);
        if let Some(ns) = solve_nurbs_ls(&samples, grid_n, grid_n, deg, deg, &knots_u, &knots_v)? {
            let mut max_err = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            for &p in points {
                let uv = frame.project(p);
                let q = ns.eval(uv[0], uv[1]).map_err(|e| {
                    MeshError::BrepConversionFailed(format!("NURBS eval failed: {e}"))
                })?;
                let e = norm3(sub3(p, q));
                max_err = max_err.max(e);
                sum_sq += e * e;
            }
            let rms_err = (sum_sq / n_pts).sqrt();
            let candidate = FittedSurface {
                surface: Surface::nurbs(ns),
                sense: true,
                max_error: max_err,
                rms_error: rms_err,
                nurbs_frame: Some(frame),
            };
            let is_better = match &best_fit {
                None => true,
                Some(prev) => candidate.max_error < prev.max_error,
            };
            if is_better {
                best_fit = Some(candidate);
            }
            if max_err <= config.tolerance_mm {
                break;
            }
        }
    }

    best_fit.ok_or_else(|| {
        MeshError::BrepConversionFailed("failed to solve least-squares NURBS surface".to_string())
    })
}

fn clamped_uniform_knots(num_ctrl: usize, degree: usize) -> Vec<f64> {
    let mut knots = Vec::with_capacity(num_ctrl + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    let interior = num_ctrl - degree - 1;
    let denom = (num_ctrl - degree) as f64;
    for k in 1..=interior {
        knots.push((k as f64) / denom);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    knots
}

fn solve_nurbs_ls(
    samples: &[([f64; 2], [f64; 3])],
    num_u: usize,
    num_v: usize,
    deg_u: usize,
    deg_v: usize,
    knots_u: &[f64],
    knots_v: &[f64],
) -> Result<Option<NurbsSurface>, MeshError> {
    let m = num_u * num_v;
    let mut ata = vec![0.0_f64; m * m];
    let mut atb_x = vec![0.0_f64; m];
    let mut atb_y = vec![0.0_f64; m];
    let mut atb_z = vec![0.0_f64; m];

    for &(uv, p) in samples {
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);
        let uspan = find_span(num_u, deg_u, u, knots_u)
            .map_err(|e| MeshError::BrepConversionFailed(format!("NURBS u-span error: {e}")))?;
        let vspan = find_span(num_v, deg_v, v, knots_v)
            .map_err(|e| MeshError::BrepConversionFailed(format!("NURBS v-span error: {e}")))?;
        let nu = basis_funs(uspan, u, deg_u, knots_u)
            .map_err(|e| MeshError::BrepConversionFailed(format!("NURBS u-basis error: {e}")))?;
        let nv = basis_funs(vspan, v, deg_v, knots_v)
            .map_err(|e| MeshError::BrepConversionFailed(format!("NURBS v-basis error: {e}")))?;

        let u_base = uspan - deg_u;
        let v_base = vspan - deg_v;

        let mut nz: Vec<(usize, f64)> = Vec::with_capacity((deg_u + 1) * (deg_v + 1));
        for (a, &bu) in nu.iter().enumerate() {
            for (b, &bv) in nv.iter().enumerate() {
                let w = bu * bv;
                if w.abs() > 1e-15 {
                    nz.push(((u_base + a) * num_v + (v_base + b), w));
                }
            }
        }
        for &(i, wi) in &nz {
            atb_x[i] += wi * p[0];
            atb_y[i] += wi * p[1];
            atb_z[i] += wi * p[2];
            for &(j, wj) in &nz {
                ata[i * m + j] += wi * wj;
            }
        }
    }

    // Thin-plate second-difference smoothness regularization so uncovered UV corners extrapolate smoothly.
    let reg = 1e-6 * (samples.len() as f64 / m as f64).max(1.0);
    // Second differences along u.
    if num_u >= 3 {
        for i in 1..(num_u - 1) {
            for j in 0..num_v {
                let idxs = [(i - 1) * num_v + j, i * num_v + j, (i + 1) * num_v + j];
                let coefs = [1.0, -2.0, 1.0];
                for a in 0..3 {
                    for b in 0..3 {
                        ata[idxs[a] * m + idxs[b]] += reg * coefs[a] * coefs[b];
                    }
                }
            }
        }
    }
    // Second differences along v.
    if num_v >= 3 {
        for i in 0..num_u {
            for j in 1..(num_v - 1) {
                let idxs = [i * num_v + (j - 1), i * num_v + j, i * num_v + (j + 1)];
                let coefs = [1.0, -2.0, 1.0];
                for a in 0..3 {
                    for b in 0..3 {
                        ata[idxs[a] * m + idxs[b]] += reg * coefs[a] * coefs[b];
                    }
                }
            }
        }
    }
    // Tiny first-difference fallback when grid is 2x2 plus diagonal jitter.
    for i in 0..num_u {
        for j in 0..num_v {
            let idx = i * num_v + j;
            ata[idx * m + idx] += 1e-10;
        }
    }

    let Some(sols) = solve_linear_multi(&ata, m, &[atb_x, atb_y, atb_z]) else {
        return Ok(None);
    };
    let mut ctrl_pts = Vec::with_capacity(m);
    for k in 0..m {
        ctrl_pts.push([sols[0][k], sols[1][k], sols[2][k]]);
    }
    let weights = vec![1.0_f64; m];
    let ns = NurbsSurface::from_cartesian_weights(
        deg_u,
        deg_v,
        knots_u.to_vec(),
        knots_v.to_vec(),
        num_u,
        num_v,
        &ctrl_pts,
        &weights,
    )
    .map_err(|e| MeshError::BrepConversionFailed(format!("NURBS construction failed: {e}")))?;

    Ok(Some(ns))
}

/// Cyclic Jacobi eigensolver for a 3x3 real symmetric matrix.
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending eigenvalue order
/// (`evals[0] <= evals[1] <= evals[2]`).
pub(crate) fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
        if max_off <= 1e-15 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut pairs = [
        (a[0][0], [v[0][0], v[1][0], v[2][0]]),
        (a[1][1], [v[0][1], v[1][1], v[2][1]]),
        (a[2][2], [v[0][2], v[1][2], v[2][2]]),
    ];
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

    let evals = [pairs[0].0, pairs[1].0, pairs[2].0];
    let evecs = [
        normalize3(pairs[0].1).unwrap_or([1.0, 0.0, 0.0]),
        normalize3(pairs[1].1).unwrap_or([0.0, 1.0, 0.0]),
        normalize3(pairs[2].1).unwrap_or([0.0, 0.0, 1.0]),
    ];
    (evals, evecs)
}

/// Cyclic Jacobi eigensolver for a 6x6 real symmetric matrix.
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending eigenvalue order.
fn jacobi_eigen_6x6(mut a: [[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut v = [[0.0_f64; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..100 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..6 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: [(f64, [f64; 6]); 6] = std::array::from_fn(|col| {
        let vec = std::array::from_fn(|row| v[row][col]);
        (a[col][col], vec)
    });
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

    let evals = std::array::from_fn(|i| pairs[i].0);
    let evecs = std::array::from_fn(|i| {
        let mut vec = pairs[i].1;
        let len = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len > GEOM_EPS {
            for x in &mut vec {
                *x /= len;
            }
        }
        vec
    });
    (evals, evecs)
}

/// Solves a single dense `n x n` linear system `A x = b` via partial-pivoted Gaussian elimination.
fn solve_linear_system(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut sols = solve_linear_multi(a, n, &[b.to_vec()])?;
    sols.pop()
}

/// Solves `A X = B` for multiple right-hand sides via partial-pivoted Gaussian elimination.
pub(crate) fn solve_linear_multi(
    a: &[f64],
    n: usize,
    rhs_cols: &[Vec<f64>],
) -> Option<Vec<Vec<f64>>> {
    if n == 0 || a.len() != n * n {
        return None;
    }
    for col in rhs_cols {
        if col.len() != n {
            return None;
        }
    }
    let mut mat = a.to_vec();
    let mut rhs: Vec<Vec<f64>> = rhs_cols.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let val = mat[row * n + col].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= PIVOT_TOL {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                mat.swap(col * n + k, pivot_row * n + k);
            }
            for b in &mut rhs {
                b.swap(col, pivot_row);
            }
        }
        let pivot = mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            mat[row * n + col] = 0.0;
            for k in (col + 1)..n {
                mat[row * n + k] -= factor * mat[col * n + k];
            }
            for b in &mut rhs {
                b[row] -= factor * b[col];
            }
        }
    }

    let mut x = vec![vec![0.0_f64; n]; rhs.len()];
    for row in (0..n).rev() {
        let diag = mat[row * n + row];
        if !diag.is_finite() || diag.abs() <= PIVOT_TOL {
            return None;
        }
        for (c_idx, b) in rhs.iter().enumerate() {
            let mut sum = b[row];
            for k in (row + 1)..n {
                sum -= mat[row * n + k] * x[c_idx][k];
            }
            let val = sum / diag;
            if !val.is_finite() {
                return None;
            }
            x[c_idx][row] = val;
        }
    }

    Some(x)
}

/// Maps each vertex index to the set of cluster IDs incident to it.
pub(crate) fn vertex_cluster_incidence(
    mesh: &HalfEdgeMesh,
    face_cluster_id: &[usize],
) -> Vec<BTreeSet<usize>> {
    let mut vert_clusters: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); mesh.vertex_count()];
    for (fi, f) in mesh.faces().iter().enumerate() {
        let cid = face_cluster_id[fi];
        for vi in mesh.face_vertices(f.half_edge) {
            vert_clusters[vi].insert(cid);
        }
    }
    vert_clusters
}

/// Collects directed boundary edges of a single cluster `cid` into a deterministic `BTreeMap`.
pub(crate) fn collect_cluster_boundary_edges(
    mesh: &HalfEdgeMesh,
    members: &[usize],
    face_cluster_id: &[usize],
    cid: usize,
) -> BTreeMap<usize, Vec<usize>> {
    let half_edges = mesh.half_edges();
    let faces = mesh.faces();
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
    boundary_next
}
