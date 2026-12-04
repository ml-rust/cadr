//! Rational B-spline (NURBS) curves and surfaces.

use thiserror::Error;

/// Errors returned while constructing or evaluating NURBS geometry.
#[derive(Debug, Error)]
pub enum NurbsError {
    /// Degree or knot vector invariants are violated.
    #[error("invalid NURBS definition: {0}")]
    InvalidDefinition(String),
}

#[cfg(test)]
mod tests {
    use super::NurbsError;

    #[test]
    fn error_formats_message() {
        let err = NurbsError::InvalidDefinition("non-monotonic knots".to_string());
        assert!(err.to_string().contains("non-monotonic knots"));
    }
}
