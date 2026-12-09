//! Exact closest-point and distance kernels for triangles, segments, and bounding boxes.

mod closest;

pub(crate) use closest::closest_on_triangle_raw;
pub use closest::{
    ClosestOnTriangle, SegmentClosest, TriangleDistance, closest_point_on_triangle,
    closest_points_segment_segment, triangle_triangle_distance,
};
