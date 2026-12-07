//! Half-edge triangle mesh topology, repair, quadric error metric decimation,
//! exact triangle-mesh Booleans, and analytic/NURBS mesh-to-B-Rep conversion.

mod boolean;
mod brep_convert;
mod error;
mod half_edge;
mod qem;
mod scan_ops;
mod surface_fit;

pub use boolean::{MeshBooleanOp, mesh_boolean};
pub use brep_convert::{mesh_to_brep, mesh_to_brep_analytic};
pub use error::MeshError;
pub use half_edge::{
    HalfEdge, HalfEdgeFace, HalfEdgeMesh, HalfEdgeVertex, MeshStats, RepairReport,
};
pub use qem::qem_decimate;
pub use scan_ops::ScanPrepReport;
pub use surface_fit::{FitConfig, MeshToBRepReport};
