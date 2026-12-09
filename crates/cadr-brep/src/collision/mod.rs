//! Exact closest-point and distance kernels and overlap tests for triangles, segments, and boxes.

mod closest;
mod sat;
mod tri_tri;

pub(crate) use closest::closest_on_triangle_raw;
pub use closest::{
    ClosestOnTriangle, SegmentClosest, TriangleDistance, closest_point_on_triangle,
    closest_points_segment_segment, triangle_triangle_distance,
};
pub use sat::{Obb, ObbOverlap, SatOverlap, obb_obb_overlap, triangle_obb_overlap};
pub use tri_tri::{
    DEFAULT_RAY_DIR, TriTriContact, closed_mesh_containment_depth, point_inside_closed_mesh,
    triangle_triangle_intersection,
};
