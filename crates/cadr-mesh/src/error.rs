//! Error types for mesh topology, repair, decimation, Booleans, and B-Rep conversion.

use cadr_brep::BrepError;
use thiserror::Error;

/// Errors produced by `cadr-mesh` operations.
#[derive(Debug, Error)]
pub enum MeshError {
    /// Input mesh, parameter, or tolerance is invalid.
    #[error("invalid mesh input: {0}")]
    InvalidInput(String),

    /// Mesh violates manifold or watertight topology preconditions.
    #[error("non-manifold or open mesh topology: {0}")]
    NonManifold(String),

    /// Geometric degeneracy encountered during repair, decimation, or intersection.
    #[error("degenerate mesh geometry: {0}")]
    DegenerateGeometry(String),

    /// Mesh Boolean operation failed to produce a valid result.
    #[error("mesh Boolean failed: {0}")]
    BooleanFailed(String),

    /// Mesh-to-B-Rep conversion failed to construct a closed solid.
    #[error("mesh-to-B-Rep conversion failed: {0}")]
    BrepConversionFailed(String),

    /// Underlying B-Rep kernel error.
    #[error(transparent)]
    Brep(#[from] BrepError),
}
