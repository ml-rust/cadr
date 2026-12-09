//! Exact closest-point and distance kernels, overlap tests, GJK/EPA queries, and mesh
//! containment (ray parity and generalized winding number) for triangles, segments, boxes, and
//! convex shapes.

mod closest;
mod convex;
mod epa;
mod gjk;
#[cfg(test)]
mod gjk_reference;
#[cfg(test)]
mod gjk_tests;
mod sat;
mod tri_tri;
mod winding;

pub(crate) use closest::closest_on_triangle_raw;
pub use closest::{
    ClosestOnTriangle, SegmentClosest, TriangleDistance, closest_point_on_triangle,
    closest_points_segment_segment, triangle_triangle_distance,
};
pub use convex::{ConvexShape, Cylinder, Triangle};
pub use epa::{Penetration, epa_penetration};
pub use gjk::{GjkResult, Simplex, gjk_distance};
pub use sat::{Obb, ObbOverlap, SatOverlap, obb_obb_overlap, triangle_obb_overlap};
pub use tri_tri::{
    DEFAULT_RAY_DIR, TriTriContact, closed_mesh_containment_depth, point_inside_closed_mesh,
    triangle_triangle_intersection,
};
pub(crate) use tri_tri::{MIN_CLOSED_MESH_TRIANGLES, RAY_HIT_MIN_T, count_surface_crossings};
pub use winding::{WINDING_ON_VERTEX, WINDING_VERTEX_TOL, point_inside_by_winding, winding_number};
pub(crate) use winding::{is_inside_winding, winding_of_triangles};
