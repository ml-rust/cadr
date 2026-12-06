//! Catmull-Clark subdivision surfaces with semi-sharp edge creases, exact limit evaluation,
//! and exact bicubic NURBS solid conversion.

mod catmull_clark;
mod error;
mod nurbs_convert;

pub use catmull_clark::{MAX_CREASE_WEIGHT, QuadMeshData, SubdControlMesh};
pub use error::SubdError;
pub use nurbs_convert::subd_to_nurbs_solid;
