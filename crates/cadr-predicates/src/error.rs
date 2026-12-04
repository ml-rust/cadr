//! Error types for exact geometric predicates and rational arithmetic.

use thiserror::Error;

/// Error returned by geometric predicates and exact rational operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum PredicateError {
    /// Input coordinate is `NaN` or infinite.
    #[error("geometric predicate received NaN or infinite input")]
    NonFiniteInput,
    /// Division by zero in exact rational arithmetic.
    #[error("exact rational division by zero")]
    DivisionByZero,
    /// Degenerate geometry such as collinear plane points or zero determinant.
    #[error("degenerate geometry: zero determinant or linearly dependent configuration")]
    DegenerateGeometry,
}

#[cfg(test)]
mod tests {
    use super::PredicateError;

    #[test]
    fn error_variants_are_copy_and_distinct() {
        let a = PredicateError::NonFiniteInput;
        let b = a;
        assert_eq!(a, b);
        assert_ne!(a, PredicateError::DivisionByZero);
        assert_ne!(
            PredicateError::DivisionByZero,
            PredicateError::DegenerateGeometry
        );
    }
}
