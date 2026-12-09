//! Brute-force cross-checks for [`super::TriangleBvh`].

use super::*;
use crate::error::BrepError;
use crate::tessellate::{TessellationLod, tessellate_solid};
use crate::topology::{make_sphere, make_torus};

fn brute_force_distance_sq(
    point: [f64; 3],
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, &[ia, ib, ic]) in triangles.iter().enumerate() {
        let (cp, _) = closest_on_triangle_raw(point, positions[ia], positions[ib], positions[ic]);
        let d2 = norm_sq3(sub3(point, cp));
        if best.is_none_or(|(_, bd2)| d2 < bd2) {
            best = Some((idx, d2));
        }
    }
    best
}

fn brute_force_ray(
    origin: [f64; 3],
    dir: [f64; 3],
    t_min: f64,
    t_max: f64,
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, &[ia, ib, ic]) in triangles.iter().enumerate() {
        let prim = Prim {
            v0: positions[ia],
            v1: positions[ib],
            v2: positions[ic],
            centroid: [0.0; 3],
            aabb: BvhAabb::empty(),
            index: idx,
        };
        if let Some((t, _)) = moller_trumbore(origin, dir, &prim, t_min, t_max, EXACT_BARY_EPS)
            && best.is_none_or(|(_, bt)| t < bt)
        {
            best = Some((idx, t));
        }
    }
    best
}

#[test]
fn bvh_matches_brute_force_on_tessellated_torus_and_sphere() -> Result<(), BrepError> {
    let (torus_model, torus) = make_torus(3.0, 1.0)?;
    let (sphere_model, sphere) = make_sphere(2.0)?;

    for (model, solid) in [(&torus_model, torus), (&sphere_model, sphere)] {
        let mesh = tessellate_solid(model, solid, TessellationLod::Fine)?;
        let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
        assert_eq!(bvh.len(), mesh.welded_triangles.len());
        assert!(!bvh.is_empty());

        // 1. Point distance queries across interior, surface-adjacent, and exterior points.
        let query_points = [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.2, 0.5, 0.3],
            [-2.5, 1.8, -1.4],
            [0.1, -3.1, 2.2],
            [10.0, -7.0, 5.0],
            [1.99, 0.01, -0.02],
            [-0.5, -0.5, 3.5],
        ];
        for &pt in &query_points {
            let Some(bvh_res) = bvh.point_distance_sq(pt) else {
                return Err(BrepError::DegenerateTopology("empty BVH query".to_string()));
            };
            let Some((_, bf_d2)) =
                brute_force_distance_sq(pt, &mesh.welded_positions, &mesh.welded_triangles)
            else {
                return Err(BrepError::DegenerateTopology("empty mesh".to_string()));
            };
            assert!(
                (bvh_res.distance_sq - bf_d2).abs() < 1e-12,
                "point_distance_sq mismatch at {pt:?}: bvh={}, bf={bf_d2}",
                bvh_res.distance_sq
            );
        }

        // 2. Ray intersection queries across diverse origins and directions.
        let rays = [
            ([-6.0, 0.1, 0.2], [1.0, 0.0, 0.0]),
            ([0.0, -6.0, 0.3], [0.0, 1.0, 0.0]),
            ([3.0, 0.0, -5.0], [0.0, 0.0, 1.0]),
            ([5.0, 5.0, 5.0], [-1.0, -1.0, -1.0]),
            ([0.0, 0.0, 0.0], [0.7, 0.3, -0.1]),
            ([10.0, 10.0, 10.0], [1.0, 0.0, 0.0]), // miss
        ];
        for &(orig, dir) in &rays {
            let bvh_hit = bvh.ray_intersect(orig, dir, 0.0, f64::INFINITY);
            let bf_hit = brute_force_ray(
                orig,
                dir,
                0.0,
                f64::INFINITY,
                &mesh.welded_positions,
                &mesh.welded_triangles,
            );
            match (bvh_hit, bf_hit) {
                (Some(bh), Some((_, bt))) => {
                    assert!(
                        (bh.t - bt).abs() < 1e-12,
                        "ray_intersect mismatch for orig={orig:?}, dir={dir:?}: bvh={}, bf={bt}",
                        bh.t
                    );
                }
                (None, None) => {}
                (b, f) => {
                    return Err(BrepError::DegenerateTopology(format!(
                        "ray hit/miss mismatch for orig={orig:?}, dir={dir:?}: bvh={b:?}, bf={f:?}"
                    )));
                }
            }
        }

        // 3. AABB query matches linear scan exactly.
        let qbox = BvhAabb {
            min: [1.5, -1.0, -1.0],
            max: [4.5, 1.0, 1.0],
        };
        let bvh_indices = bvh.aabb_query(&qbox);
        let mut bf_indices = Vec::new();
        for (idx, &[ia, ib, ic]) in mesh.welded_triangles.iter().enumerate() {
            let tb = BvhAabb::from_triangle(
                mesh.welded_positions[ia],
                mesh.welded_positions[ib],
                mesh.welded_positions[ic],
            );
            if tb.overlaps(&qbox) {
                bf_indices.push(idx);
            }
        }
        assert_eq!(bvh_indices, bf_indices);
    }

    Ok(())
}

type MeshFixture = (Vec<[f64; 3]>, Vec<[usize; 3]>);

fn mesh_fixtures() -> Result<Vec<MeshFixture>, BrepError> {
    let (torus_model, torus) = make_torus(3.0, 1.0)?;
    let (sphere_model, sphere) = make_sphere(2.0)?;
    let mut out = Vec::new();
    for (model, solid) in [(&torus_model, torus), (&sphere_model, sphere)] {
        let mesh = tessellate_solid(model, solid, TessellationLod::Fine)?;
        out.push((mesh.welded_positions, mesh.welded_triangles));
    }
    Ok(out)
}

fn tri_prim(positions: &[[f64; 3]], tri: [usize; 3], index: usize) -> Prim {
    Prim {
        v0: positions[tri[0]],
        v1: positions[tri[1]],
        v2: positions[tri[2]],
        centroid: [0.0; 3],
        aabb: BvhAabb::empty(),
        index,
    }
}

fn brute_closest_filtered(
    point: [f64; 3],
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    keep: impl Fn(usize) -> bool,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, &[ia, ib, ic]) in triangles.iter().enumerate() {
        if !keep(idx) {
            continue;
        }
        let (cp, _) = closest_on_triangle_raw(point, positions[ia], positions[ib], positions[ic]);
        let d2 = norm_sq3(sub3(point, cp));
        if best.is_none_or(|(_, bd2)| d2 < bd2) {
            best = Some((idx, d2));
        }
    }
    best
}

fn brute_ray_filtered(
    (origin, dir): ([f64; 3], [f64; 3]),
    (positions, triangles): (&[[f64; 3]], &[[usize; 3]]),
    options: RayOptions,
    keep: impl Fn(usize) -> bool,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, &tri) in triangles.iter().enumerate() {
        if !keep(idx) {
            continue;
        }
        let prim = tri_prim(positions, tri, idx);
        if let Some((t, _)) = moller_trumbore_cull(origin, dir, &prim, 0.0, f64::INFINITY, options)
            && best.is_none_or(|(_, bt)| t < bt)
        {
            best = Some((idx, t));
        }
    }
    best
}

const QUERY_POINTS: [[f64; 3]; 7] = [
    [0.0, 0.0, 0.0],
    [3.0, 0.0, 0.0],
    [4.2, 0.5, 0.3],
    [-2.5, 1.8, -1.4],
    [10.0, -7.0, 5.0],
    [1.99, 0.01, -0.02],
    [-0.5, -0.5, 3.5],
];

const QUERY_RAYS: [([f64; 3], [f64; 3]); 5] = [
    ([-6.0, 0.1, 0.2], [1.0, 0.0, 0.0]),
    ([0.0, -6.0, 0.3], [0.0, 1.0, 0.0]),
    ([3.0, 0.0, -5.0], [0.0, 0.0, 1.0]),
    ([5.0, 5.0, 5.0], [-1.0, -1.0, -1.0]),
    ([0.0, 0.0, 0.0], [0.7, 0.3, -0.1]),
];

#[test]
fn aabb_query_into_reuses_buffer_and_matches_aabb_query() -> Result<(), BrepError> {
    let (torus_model, torus) = make_torus(3.0, 1.0)?;
    let (sphere_model, sphere) = make_sphere(2.0)?;
    let queries = [
        BvhAabb {
            min: [1.5, -1.0, -1.0],
            max: [4.5, 1.0, 1.0],
        },
        BvhAabb {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        },
        BvhAabb {
            min: [-10.0, -10.0, -10.0],
            max: [10.0, 10.0, 10.0],
        },
        BvhAabb {
            min: [50.0, 50.0, 50.0],
            max: [51.0, 51.0, 51.0],
        },
        BvhAabb {
            min: [-3.5, -0.2, -1.2],
            max: [-2.0, 0.2, 1.2],
        },
    ];

    let mut buf = vec![usize::MAX; 7];
    for (model, solid) in [(&torus_model, torus), (&sphere_model, sphere)] {
        let mesh = tessellate_solid(model, solid, TessellationLod::Fine)?;
        let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
        for q in &queries {
            bvh.aabb_query_into(q, &mut buf);
            assert_eq!(buf, bvh.aabb_query(q));
            assert!(buf.windows(2).all(|w| w[0] < w[1]));
        }
    }
    Ok(())
}

#[test]
fn closest_point_cutoff_matches_brute_force() -> Result<(), BrepError> {
    for (positions, triangles) in mesh_fixtures()? {
        let bvh = TriangleBvh::from_mesh(&positions, &triangles);
        for &pt in &QUERY_POINTS {
            let Some((_, bf_d2)) = brute_closest_filtered(pt, &positions, &triangles, |_| true)
            else {
                return Err(BrepError::DegenerateTopology("empty mesh".to_string()));
            };
            // Inclusive cutoff at the true distance still finds the triangle.
            let at = bvh.point_distance_sq_within(pt, bf_d2);
            assert!(at.is_some_and(|h| (h.distance_sq - bf_d2).abs() < 1e-12));
            let loose = bvh.point_distance_sq_within(pt, bf_d2 * 4.0 + 1.0);
            assert!(loose.is_some_and(|h| (h.distance_sq - bf_d2).abs() < 1e-12));
            // Unbounded cutoff equals the plain query bit for bit.
            assert_eq!(
                bvh.point_distance_sq_within(pt, f64::INFINITY),
                bvh.point_distance_sq(pt)
            );
            // Cutoff below the true distance finds nothing.
            if bf_d2 > 1e-9 {
                assert!(bvh.point_distance_sq_within(pt, bf_d2 * 0.99).is_none());
            }
        }
        assert!(bvh.point_distance_sq_within([0.0; 3], -1.0).is_none());
        assert!(bvh.point_distance_sq_within([0.0; 3], f64::NAN).is_none());
    }
    Ok(())
}

#[test]
fn closest_point_filter_matches_brute_force() -> Result<(), BrepError> {
    for (positions, triangles) in mesh_fixtures()? {
        let bvh = TriangleBvh::from_mesh(&positions, &triangles);
        for &pt in &QUERY_POINTS {
            // Rejecting everything finds nothing.
            assert!(
                bvh.point_distance_sq_filtered(pt, f64::INFINITY, |_| false)
                    .is_none()
            );
            // Accept-all equals the unfiltered query bit for bit.
            let Some(plain) = bvh.point_distance_sq(pt) else {
                return Err(BrepError::DegenerateTopology("empty BVH query".to_string()));
            };
            assert_eq!(
                bvh.point_distance_sq_filtered(pt, f64::INFINITY, |_| true),
                Some(plain)
            );
            // Rejecting the true nearest triangle yields the next nearest.
            let nearest = plain.triangle_index;
            let next = bvh.point_distance_sq_filtered(pt, f64::INFINITY, |i| i != nearest);
            let bf_next = brute_closest_filtered(pt, &positions, &triangles, |i| i != nearest);
            let (Some(next), Some((_, bf_d2))) = (next, bf_next) else {
                return Err(BrepError::DegenerateTopology("missing next".to_string()));
            };
            assert_ne!(next.triangle_index, nearest);
            assert!(next.distance_sq >= plain.distance_sq);
            assert!((next.distance_sq - bf_d2).abs() < 1e-12);
            // Parity filter combined with a cutoff.
            let even = |i: usize| i.is_multiple_of(2);
            let bf_even = brute_closest_filtered(pt, &positions, &triangles, even);
            let got = bvh.point_distance_sq_filtered(pt, f64::INFINITY, even);
            assert_eq!(got.is_some(), bf_even.is_some());
            if let (Some(g), Some((_, bd2))) = (got, bf_even) {
                assert!((g.distance_sq - bd2).abs() < 1e-12);
                if bd2 > 1e-9 {
                    assert!(
                        bvh.point_distance_sq_filtered(pt, bd2 * 0.99, even)
                            .is_none()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ray_filter_matches_brute_force() -> Result<(), BrepError> {
    let two_sided = RayOptions::default();
    let culled = RayOptions {
        cull: RayCull::Backface,
        ..RayOptions::default()
    };
    for (positions, triangles) in mesh_fixtures()? {
        let bvh = TriangleBvh::from_mesh(&positions, &triangles);
        for &(orig, dir) in &QUERY_RAYS {
            let all = |_: usize| true;
            // Default query equals the filtered query with default options.
            assert_eq!(
                bvh.ray_intersect(orig, dir, 0.0, f64::INFINITY),
                bvh.ray_intersect_filtered(orig, dir, 0.0, f64::INFINITY, two_sided, all)
            );
            // Rejecting everything misses.
            assert!(
                bvh.ray_intersect_filtered(orig, dir, 0.0, f64::INFINITY, two_sided, |_| false)
                    .is_none()
            );
            for opts in [two_sided, culled] {
                let first = bvh.ray_intersect_filtered(orig, dir, 0.0, f64::INFINITY, opts, all);
                let bf = brute_ray_filtered((orig, dir), (&positions, &triangles), opts, all);
                assert_eq!(first.is_some(), bf.is_some());
                if let (Some(h), Some((_, bt))) = (first, bf) {
                    assert!((h.t - bt).abs() < 1e-12);
                    // Rejecting the first hit exposes the next one.
                    let skip = h.triangle_index;
                    let keep = |i: usize| i != skip;
                    let next =
                        bvh.ray_intersect_filtered(orig, dir, 0.0, f64::INFINITY, opts, keep);
                    let bf_next =
                        brute_ray_filtered((orig, dir), (&positions, &triangles), opts, keep);
                    assert_eq!(next.is_some(), bf_next.is_some());
                    if let (Some(n), Some((_, nt))) = (next, bf_next) {
                        assert!((n.t - nt).abs() < 1e-12);
                        assert!(n.t >= h.t);
                        assert_ne!(n.triangle_index, skip);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ray_occluded_matches_ray_intersect_filtered() -> Result<(), BrepError> {
    let two_sided = RayOptions::default();
    let culled = RayOptions {
        cull: RayCull::Backface,
        ..RayOptions::default()
    };
    let inf = f64::INFINITY;
    for (positions, triangles) in mesh_fixtures()? {
        let bvh = TriangleBvh::from_mesh(&positions, &triangles);
        let check = |orig: [f64; 3], dir: [f64; 3], t_max: f64, opts: RayOptions, skip: usize| {
            let filters: [&dyn Fn(usize) -> bool; 2] = [&|_| true, &|i| i != skip];
            for f in filters {
                assert_eq!(
                    bvh.ray_occluded(orig, dir, 0.0, t_max, opts, f),
                    bvh.ray_intersect_filtered(orig, dir, 0.0, t_max, opts, f)
                        .is_some(),
                    "orig {orig:?} dir {dir:?} t_max {t_max}"
                );
            }
        };
        let mut rays: Vec<([f64; 3], [f64; 3])> = QUERY_RAYS.to_vec();
        // Rays aimed at triangle edge midpoints and vertices (shared edges) from outside.
        for tri in triangles.iter().take(200) {
            let [a, b, c] = [positions[tri[0]], positions[tri[1]], positions[tri[2]]];
            let mid = [
                0.5 * (a[0] + b[0]),
                0.5 * (a[1] + b[1]),
                0.5 * (a[2] + b[2]),
            ];
            for target in [mid, a, c] {
                rays.push(([0.0, 0.0, 0.0], target));
                rays.push((
                    [target[0] * 3.0, target[1] * 3.0, target[2] * 3.0],
                    [-target[0], -target[1], -target[2]],
                ));
            }
        }
        // Rays that miss the mesh entirely.
        rays.push(([100.0, 100.0, 100.0], [1.0, 0.0, 0.0]));
        rays.push(([0.0, 0.0, 50.0], [0.0, 0.0, 1.0]));
        for (orig, dir) in rays {
            if norm_sq3(dir) == 0.0 {
                continue;
            }
            for opts in [two_sided, culled] {
                check(orig, dir, inf, opts, usize::MAX);
                let first = bvh.ray_intersect_filtered(orig, dir, 0.0, inf, opts, |_| true);
                let skip = first.map_or(usize::MAX, |h| h.triangle_index);
                check(orig, dir, inf, opts, skip);
                if let Some(h) = first {
                    // t_max just below, at, and just above the first hit.
                    for t_max in [h.t * (1.0 - 1e-9) - 1e-12, h.t, h.t * (1.0 + 1e-9) + 1e-12] {
                        check(orig, dir, t_max, opts, skip);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn backface_cull_skips_back_faces_only() {
    // Counter-clockwise triangle in the z = 0 plane with normal +z.
    let bvh = TriangleBvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
    let culled = RayOptions {
        cull: RayCull::Backface,
        ..RayOptions::default()
    };
    let all = |_: usize| true;
    let front = ([0.2, 0.2, 1.0], [0.0, 0.0, -1.0]);
    let back = ([0.2, 0.2, -1.0], [0.0, 0.0, 1.0]);
    let inf = f64::INFINITY;
    assert!(
        bvh.ray_intersect_filtered(front.0, front.1, 0.0, inf, culled, all)
            .is_some()
    );
    assert!(
        bvh.ray_intersect_filtered(back.0, back.1, 0.0, inf, culled, all)
            .is_none()
    );
    assert!(bvh.ray_intersect(back.0, back.1, 0.0, inf).is_some());
}

#[test]
fn point_inside_closed_matches_collision_parity() -> Result<(), BrepError> {
    use crate::collision::{DEFAULT_RAY_DIR, point_inside_closed_mesh};
    let (model, solid) = make_sphere(2.0)?;
    let mesh = tessellate_solid(&model, solid, TessellationLod::Fine)?;
    let tris: Vec<[[f64; 3]; 3]> = mesh
        .welded_triangles
        .iter()
        .map(|&[a, b, c]| {
            [
                mesh.welded_positions[a],
                mesh.welded_positions[b],
                mesh.welded_positions[c],
            ]
        })
        .collect();
    let bvh = TriangleBvh::build(&tris);
    let points = [
        [0.0, 0.0, 0.0],
        [0.5, 1.0, -0.5],
        [1.8, 0.1, 0.2],
        [1.95, 0.05, -0.05],
        [2.1, 0.05, 0.02],
        [-3.0, 1.0, 1.0],
        [10.0, 0.0, 0.0],
    ];
    for dir in [DEFAULT_RAY_DIR, [0.3, 0.7, 0.1]] {
        for &pt in &points {
            assert_eq!(
                bvh.point_inside_closed(pt, dir),
                point_inside_closed_mesh(pt, &tris, dir),
                "parity mismatch at {pt:?} dir {dir:?}"
            );
        }
    }
    assert!(bvh.point_inside_closed([0.0; 3], DEFAULT_RAY_DIR));
    assert!(!bvh.point_inside_closed([10.0, 0.0, 0.0], DEFAULT_RAY_DIR));
    let open = TriangleBvh::build(&tris[..3]);
    assert!(!open.point_inside_closed([0.0; 3], DEFAULT_RAY_DIR));
    Ok(())
}

#[test]
fn parallel_test_variants_scale_correctly() {
    let inf = f64::INFINITY;
    let all = |_: usize| true;
    let abs = RayOptions::default();
    let rel = RayOptions {
        parallel: ParallelTest::Relative(1e-12),
        ..RayOptions::default()
    };
    // Tiny triangle: det = 1e-16 is below the absolute tolerance, but the ray is
    // perpendicular to the plane.
    let s = 1e-8;
    let tiny = TriangleBvh::build(&[[[0.0, 0.0, 0.0], [s, 0.0, 0.0], [0.0, s, 0.0]]]);
    let o = [0.2 * s, 0.2 * s, s];
    let d = [0.0, 0.0, -1.0];
    assert!(
        tiny.ray_intersect_filtered(o, d, 0.0, inf, abs, all)
            .is_none()
    );
    assert!(
        tiny.ray_intersect_filtered(o, d, 0.0, inf, rel, all)
            .is_some()
    );
    // Large triangle with a nearly grazing ray: huge determinant, tiny angle.
    let s = 1e4;
    let big = TriangleBvh::build(&[[[0.0, 0.0, 0.0], [s, 0.0, 0.0], [0.0, s, 0.0]]]);
    let d = [1.0, 0.0, -1e-13];
    let o = [0.1 * s, 0.2 * s, 1e-13 * 0.1 * s];
    assert!(
        big.ray_intersect_filtered(o, d, 0.0, inf, abs, all)
            .is_some()
    );
    assert!(
        big.ray_intersect_filtered(o, d, 0.0, inf, rel, all)
            .is_none()
    );
    // A perpendicular ray hits at either scale under the relative test.
    let o = [0.2 * s, 0.2 * s, 5.0];
    assert!(
        big.ray_intersect_filtered(o, [0.0, 0.0, -1.0], 0.0, inf, rel, all)
            .is_some()
    );
}

fn octahedron() -> Vec<[[f64; 3]; 3]> {
    let mut tris = Vec::new();
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                tris.push([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, sz]]);
            }
        }
    }
    tris
}

#[test]
fn parity_counts_shared_vertex_and_edge_crossings_once() {
    use crate::collision::point_inside_closed_mesh;
    let tris = octahedron();
    let bvh = TriangleBvh::build(&tris);
    // +x from the centre passes through the vertex (1,0,0) shared by four triangles;
    // (1,1,0) passes through the edge shared by two triangles.
    for dir in [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, -1.0]] {
        assert!(bvh.point_inside_closed([0.0; 3], dir), "bvh dir {dir:?}");
        assert!(
            point_inside_closed_mesh([0.0; 3], &tris, dir),
            "bf dir {dir:?}"
        );
    }
    // Enters through one vertex and leaves through another: two crossings, outside.
    let out = [-3.0, 0.0, 0.0];
    assert!(!bvh.point_inside_closed(out, [1.0, 0.0, 0.0]));
    assert!(!point_inside_closed_mesh(out, &tris, [1.0, 0.0, 0.0]));
}

#[test]
fn ray_hit_on_shared_edge_survives_skipping_one_triangle() {
    let tris = octahedron();
    let bvh = TriangleBvh::build(&tris);
    let all = RayOptions::default();
    let inf = f64::INFINITY;
    let o = [0.0; 3];
    let d = [1.0, 1.0, 0.0];
    let first = bvh.ray_intersect(o, d, 0.0, inf);
    assert!(first.is_some(), "expected a hit");
    let Some(first) = first else { return };
    let next = bvh.ray_intersect_filtered(o, d, 0.0, inf, all, |i| i != first.triangle_index);
    assert!(next.is_some_and(|h| (h.t - first.t).abs() < 1e-12));
}

fn unit_box(offset: [f64; 3]) -> BvhAabb {
    BvhAabb {
        min: offset,
        max: [offset[0] + 1.0, offset[1] + 1.0, offset[2] + 1.0],
    }
}

#[test]
fn aabb_distance_sq_cases() {
    let a = unit_box([0.0, 0.0, 0.0]);
    // Overlapping and touching.
    assert_eq!(a.distance_sq(&unit_box([0.5, 0.5, 0.5])), 0.0);
    assert_eq!(a.distance_sq(&unit_box([1.0, 0.0, 0.0])), 0.0);
    // Separated on one, two, and three axes.
    assert_eq!(a.distance_sq(&unit_box([3.0, 0.0, 0.0])), 4.0);
    assert_eq!(a.distance_sq(&unit_box([3.0, 4.0, 0.0])), 4.0 + 9.0);
    assert_eq!(a.distance_sq(&unit_box([3.0, 4.0, 6.0])), 4.0 + 9.0 + 25.0);
    // Symmetric.
    let b = unit_box([3.0, -4.0, 6.0]);
    assert_eq!(a.distance_sq(&b), b.distance_sq(&a));
}
