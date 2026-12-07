//! Error types for Radial-Edge B-Rep topology, analytic surfaces, and Booleans.

use cadr_nurbs::NurbsError;
use cadr_predicates::PredicateError;
use thiserror::Error;

/// Errors returned by B-Rep topology, analytic geometry, and Boolean operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BrepError {
    /// Exact geometric predicate or rational arithmetic error.
    #[error("exact geometric predicate error: {0}")]
    Predicate(#[from] PredicateError),
    /// NURBS evaluation, interpolation, or projection error.
    #[error("NURBS geometry error: {0}")]
    Nurbs(String),
    /// Entity handle is missing, out of bounds, or stale due to generation mismatch.
    #[error("invalid or stale entity handle: {0}")]
    InvalidEntityId(String),
    /// Edge has radial degree other than 2 or inconsistent twin coedge senses.
    #[error("non-manifold edge topology: {0}")]
    NonManifoldEdge(String),
    /// Shell is empty or contains a boundary edge with radial degree less than 2.
    #[error("open or empty shell: {0}")]
    OpenShell(String),
    /// Solid violates the Euler-Poincare relation `V - E + F - R = 2(S - G)` or shell connectivity.
    #[error("Euler-Poincare invariant mismatch: {0}")]
    EulerMismatch(String),
    /// Degenerate vertex, edge, loop, face, or surface parameters.
    #[error("degenerate B-Rep geometry or topology: {0}")]
    DegenerateTopology(String),
    /// Operation does not support the supplied curve or surface variant.
    #[error("unsupported curve or surface type: {0}")]
    UnsupportedSurface(String),
    /// Exact planar Boolean operation encountered inconsistent topology or classification.
    #[error("Boolean operation error: {0}")]
    BooleanError(String),
    /// Tolerant B-Rep hierarchy or geometric deviation violation.
    #[error("tolerance violation: {0}")]
    ToleranceViolation(String),
    /// Offset surface self-intersects (such as torus spindle collapse or NURBS curvature foldback).
    #[error("self-intersecting offset surface: {0}")]
    SelfIntersectingOffset(String),
}

impl From<NurbsError> for BrepError {
    fn from(err: NurbsError) -> Self {
        Self::Nurbs(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use cadr_predicates::PredicateError;

    use super::BrepError;

    #[test]
    fn error_converts_from_predicate_and_formats() {
        let err: BrepError = PredicateError::DivisionByZero.into();
        assert!(matches!(
            err,
            BrepError::Predicate(PredicateError::DivisionByZero)
        ));
        assert!(err.to_string().contains("division by zero"));

        let nm = BrepError::NonManifoldEdge("edge 4 has degree 3".to_string());
        assert!(nm.to_string().contains("degree 3"));
    }
}
