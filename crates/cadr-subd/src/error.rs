//! Error types for Catmull-Clark subdivision and SubD-to-NURBS conversion.

use cadr_brep::BrepError;
use cadr_nurbs::NurbsError;
use thiserror::Error;

/// Errors produced by `cadr-subd` operations.
#[derive(Debug, Error)]
pub enum SubdError {
    /// Control mesh topology or input parameters are invalid.
    #[error("invalid subdivision topology: {0}")]
    InvalidTopology(String),

    /// Control mesh is open or non-manifold where a closed manifold mesh is required.
    #[error("non-manifold or open control cage: {0}")]
    NonManifold(String),

    /// Crease weight is outside `[0.0, 10.0]` or references a nonexistent edge.
    #[error("invalid edge crease: {0}")]
    InvalidCrease(String),

    /// Conversion from subdivision control cage to sewn NURBS solid failed.
    #[error("SubD-to-NURBS conversion failed: {0}")]
    NurbsConversionFailed(String),

    /// Underlying NURBS kernel error.
    #[error(transparent)]
    Nurbs(#[from] NurbsError),

    /// Underlying B-Rep kernel error.
    #[error(transparent)]
    Brep(#[from] BrepError),
}
