//! Tests for GJK distance and EPA penetration.

#![allow(clippy::expect_used)]

use crate::bvh::BvhAabb;
use crate::surface::{norm3, sub3};

use super::gjk_reference::{ConvexShape as RefShape, reference_query};
use super::{
    ConvexShape, Cylinder, GjkResult, Obb, Triangle, epa_penetration, gjk_distance,
    obb_obb_overlap, triangle_obb_overlap, triangle_triangle_distance,
};

fn aabb_box(min: [f64; 3], max: [f64; 3]) -> Obb {
    Obb::from_aabb(min, max)
}

fn separated<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(
    a: &A,
    b: &B,
) -> (f64, [f64; 3], [f64; 3]) {
    match gjk_distance(a, b) {
        GjkResult::Separated {
            distance,
            point_a,
            point_b,
        } => (distance, point_a, point_b),
        GjkResult::Intersecting(_) => (f64::NAN, [f64::NAN; 3], [f64::NAN; 3]),
    }
}

fn penetration<A: ConvexShape + ?Sized, B: ConvexShape + ?Sized>(a: &A, b: &B) -> Option<f64> {
    match gjk_distance(a, b) {
        GjkResult::Intersecting(s) => epa_penetration(a, b, &s).map(|p| p.depth),
        GjkResult::Separated { .. } => None,
    }
}

fn close3(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    norm3(sub3(a, b)) <= tol
}

#[test]
fn separated_boxes_have_analytic_distance_and_witnesses() {
    let a = aabb_box([0.0; 3], [1.0; 3]);
    let b = aabb_box([3.0, 2.0, 3.0], [4.0, 3.0, 4.0]);
    let (d, pa, pb) = separated(&a, &b);
    assert!((d - 3.0).abs() <= 1e-9, "distance {d}");
    assert!(close3(pa, [1.0, 1.0, 1.0], 1e-9), "pa {pa:?}");
    assert!(close3(pb, [3.0, 2.0, 3.0], 1e-9), "pb {pb:?}");

    let c = aabb_box([3.0, 0.0, 0.0], [4.0, 1.0, 1.0]);
    let (d, pa, pb) = separated(&a, &c);
    assert!((d - 2.0).abs() <= 1e-9, "distance {d}");
    assert!((pa[0] - 1.0).abs() <= 1e-9 && (pb[0] - 3.0).abs() <= 1e-9);
}

#[test]
fn touching_boxes_report_zero_gap() {
    let a = aabb_box([0.0; 3], [1.0; 3]);
    let b = aabb_box([1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);
    match gjk_distance(&a, &b) {
        GjkResult::Separated { distance, .. } => assert!(distance <= 1e-9, "distance {distance}"),
        GjkResult::Intersecting(s) => {
            let p = epa_penetration(&a, &b, &s).expect("penetration");
            assert!(p.depth <= 1e-9, "depth {}", p.depth);
        }
    }
}

#[test]
fn epa_depth_matches_sat_for_axis_aligned_boxes() {
    let cases = [
        (
            aabb_box([0.0; 3], [2.0; 3]),
            aabb_box([1.5, 0.2, 0.3], [3.5, 2.2, 2.3]),
        ),
        (
            aabb_box([-1.0; 3], [1.0; 3]),
            aabb_box([-0.5, -0.5, 0.25], [0.5, 0.5, 3.0]),
        ),
        (
            aabb_box([0.0; 3], [4.0, 1.0, 1.0]),
            aabb_box([1.0, 0.6, -2.0], [2.0, 3.0, 2.0]),
        ),
    ];
    for (a, b) in &cases {
        let sat = obb_obb_overlap(a, b).expect("sat overlap");
        let depth = penetration(a, b).expect("epa depth");
        assert!(
            (depth - sat.depth).abs() <= 1e-9,
            "epa {depth} sat {}",
            sat.depth
        );
    }
}

#[test]
fn triangle_box_agrees_with_sat() {
    let b = aabb_box([0.0; 3], [2.0; 3]);
    let tris = [
        [[1.0, 1.0, 1.0], [1.5, 1.0, 1.0], [1.0, 1.5, 1.2]],
        [[-1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [1.0, 1.0, 3.0]],
        [[1.5, 1.5, 1.0], [4.0, 1.5, 1.0], [1.5, 4.0, 1.0]],
        [[3.0, 3.0, 3.0], [4.0, 3.0, 3.0], [3.0, 4.0, 3.0]],
        [[-3.0, 0.0, 0.0], [-3.0, 1.0, 0.0], [-3.0, 0.0, 1.0]],
        [[0.0, 0.0, 2.5], [2.0, 0.0, 2.5], [0.0, 2.0, 2.5]],
    ];
    for tri in &tris {
        let sat = triangle_obb_overlap(tri, &b).is_some();
        let gjk = matches!(
            gjk_distance(&Triangle(*tri), &b),
            GjkResult::Intersecting(_)
        );
        assert_eq!(sat, gjk, "triangle {tri:?}");
    }
}

#[test]
fn triangle_distance_matches_triangle_triangle_distance() {
    let base = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let others = [
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
        [[2.0, 0.2, 0.5], [3.0, 1.0, 0.7], [2.5, -1.0, 1.2]],
        [[1.5, 1.5, 0.0], [2.5, 1.5, 0.0], [1.5, 2.5, 0.5]],
        [[-2.0, -1.0, 0.3], [-1.0, -1.0, 0.2], [-1.5, 0.5, 1.0]],
        [[0.4, 0.4, 2.0], [0.4, 0.4, 3.0], [1.4, 0.6, 2.5]],
    ];
    for other in &others {
        let reference = triangle_triangle_distance(&base, other).distance_sq.sqrt();
        let (d, _, _) = separated(&Triangle(base), &Triangle(*other));
        assert!(
            (d - reference).abs() <= 1e-9,
            "gjk {d} ref {reference} for {other:?}"
        );
    }
}

fn z_cylinder() -> Cylinder {
    Cylinder {
        center: [0.0; 3],
        axis: [0.0, 0.0, 1.0],
        radius: 1.0,
        half_height: 1.0,
    }
}

#[test]
fn cylinder_box_distance_and_penetration() {
    let cyl = z_cylinder();
    let far = aabb_box([3.0, -0.5, -0.5], [4.0, 0.5, 0.5]);
    let (d, pa, pb) = separated(&cyl, &far);
    assert!((d - 2.0).abs() <= 1e-8, "distance {d}");
    assert!((pa[0] - 1.0).abs() <= 1e-8 && (pb[0] - 3.0).abs() <= 1e-8);

    let above = aabb_box([-0.5, -0.5, 2.5], [0.5, 0.5, 3.5]);
    let (d, _, _) = separated(&cyl, &above);
    assert!((d - 1.5).abs() <= 1e-8, "distance {d}");

    let overlapping = aabb_box([0.5, -0.5, -0.5], [1.5, 0.5, 0.5]);
    let depth = penetration(&cyl, &overlapping).expect("depth");
    assert!((depth - 0.5).abs() <= 1e-6, "depth {depth}");
}

#[test]
fn bvh_aabb_matches_equivalent_obb() {
    let a = BvhAabb {
        min: [0.0; 3],
        max: [1.0; 3],
    };
    let b = aabb_box([2.0, 0.0, 0.0], [3.0, 1.0, 1.0]);
    let (d, _, _) = separated(&a, &b);
    assert!((d - 1.0).abs() <= 1e-9);
    let c = BvhAabb {
        min: [0.5, 0.0, 0.0],
        max: [2.5, 1.0, 1.0],
    };
    let depth = penetration(&a, &c).expect("depth");
    assert!((depth - 0.5).abs() <= 1e-9, "depth {depth}");
}

#[test]
fn degenerate_shapes_do_not_panic() {
    let point = aabb_box([0.5; 3], [0.5; 3]);
    let other_point = aabb_box([2.0; 3], [2.0; 3]);
    let unit = aabb_box([0.0; 3], [1.0; 3]);
    let zero_tri = Triangle([[0.5; 3]; 3]);
    let line_tri = Triangle([[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    let flat_cyl = Cylinder {
        center: [0.5; 3],
        axis: [0.0, 0.0, 1.0],
        radius: 0.0,
        half_height: 0.0,
    };
    let shapes: [&dyn ConvexShape; 7] = [
        &point,
        &other_point,
        &unit,
        &zero_tri,
        &line_tri,
        &flat_cyl,
        &unit,
    ];
    for a in &shapes {
        for b in &shapes {
            if let GjkResult::Intersecting(s) = gjk_distance(*a, *b) {
                let p = epa_penetration(*a, *b, &s);
                if let Some(p) = p {
                    assert!(p.depth >= 0.0 || p.depth.is_nan());
                }
            }
        }
    }
    let (d, _, _) = separated(&point, &other_point);
    assert!((d - 1.5 * 3.0_f64.sqrt()).abs() <= 1e-9);
}

struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_unit()
    }

    fn obb(&mut self) -> Obb {
        let mut axis = [
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
        ];
        let mut len = norm3(axis);
        if len < 1e-3 {
            axis = [0.0, 0.0, 1.0];
            len = 1.0;
        }
        let k = [axis[0] / len, axis[1] / len, axis[2] / len];
        let angle = self.range(0.0, std::f64::consts::PI);
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let cols = [
            [
                t * k[0] * k[0] + c,
                t * k[0] * k[1] + s * k[2],
                t * k[0] * k[2] - s * k[1],
            ],
            [
                t * k[0] * k[1] - s * k[2],
                t * k[1] * k[1] + c,
                t * k[1] * k[2] + s * k[0],
            ],
            [
                t * k[0] * k[2] + s * k[1],
                t * k[1] * k[2] - s * k[0],
                t * k[2] * k[2] + c,
            ],
        ];
        Obb {
            center: [
                self.range(-2.0, 2.0),
                self.range(-2.0, 2.0),
                self.range(-2.0, 2.0),
            ],
            axes: cols,
            half_extents: [
                self.range(0.2, 1.5),
                self.range(0.2, 1.5),
                self.range(0.2, 1.5),
            ],
        }
    }
}

fn bits3(v: [f64; 3]) -> [u64; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

#[test]
fn matches_reference_implementation_bitwise() {
    let mut rng = Lcg(0x5EED_1234_ABCD_9876);
    let mut separated_count = 0_usize;
    let mut intersecting_count = 0_usize;
    let mut mismatches = 0_usize;
    for _ in 0..1000 {
        let a = rng.obb();
        let b = rng.obb();
        let reference = reference_query(RefShape::Obb(&a), RefShape::Obb(&b));
        match (gjk_distance(&a, &b), reference) {
            (
                GjkResult::Separated {
                    distance,
                    point_a,
                    point_b,
                },
                Ok((rd, ra, rb)),
            ) => {
                separated_count += 1;
                assert_eq!(distance.to_bits(), rd.to_bits());
                assert_eq!(bits3(point_a), bits3(ra));
                assert_eq!(bits3(point_b), bits3(rb));
            }
            (GjkResult::Intersecting(s), Err(rpen)) => {
                intersecting_count += 1;
                let pen = epa_penetration(&a, &b, &s);
                match (pen, rpen) {
                    (Some(p), Some((rdepth, rpoint))) => {
                        assert_eq!(p.depth.to_bits(), rdepth.to_bits());
                        assert_eq!(bits3(p.contact_point()), bits3(rpoint));
                    }
                    (None, None) => {}
                    _ => mismatches += 1,
                }
            }
            _ => mismatches += 1,
        }
    }
    assert_eq!(mismatches, 0, "outcome or EPA mismatches");
    assert!(separated_count > 100, "separated {separated_count}");
    assert!(
        intersecting_count > 100,
        "intersecting {intersecting_count}"
    );
}
