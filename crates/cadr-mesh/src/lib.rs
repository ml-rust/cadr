//! Half-edge triangle mesh topology, repair, quadric error metric decimation,
//! exact triangle-mesh Booleans, and planar mesh-to-B-Rep conversion.

mod boolean;
mod brep_convert;
mod error;
mod half_edge;
mod qem;

pub use boolean::{MeshBooleanOp, mesh_boolean};
pub use brep_convert::mesh_to_brep;
pub use error::MeshError;
pub use half_edge::{
    HalfEdge, HalfEdgeFace, HalfEdgeMesh, HalfEdgeVertex, MeshStats, RepairReport,
};
pub use qem::qem_decimate;
