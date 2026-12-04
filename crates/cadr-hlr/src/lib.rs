//! Analytic Hidden Line Removal (HLR), section slicing, and 2D vector projection.

pub mod bvh;
pub mod error;
pub mod hlr;
pub mod projection;
pub mod section;

pub use bvh::{Bvh, BvhTriangle, RayHit, tessellate_solid_occluders};
pub use error::HlrError;
pub use hlr::{
    EdgeOrigin, HlrConfig, LineVisibility, ProjectedDrawing, ProjectedSegment, SegmentVisibility,
    compute_hlr,
};
pub use projection::{
    Aabb2, Aabb3, Polyline2, SectionPlane, SectionVolume, Segment2, ViewKind, ViewProjection,
};
pub use section::{CutLoop, SectionResult, slice_solid, slice_solids};
