//! Error types for the 2D and 3D geometric constraint solver.

use numr::dtype::DType;
use thiserror::Error;

/// Errors returned while constructing or solving a geometric constraint system.
#[derive(Debug, Error)]
pub enum ConstraintError {
    /// An entity parameter or entity identifier is invalid.
    #[error("invalid entity: {0}")]
    InvalidEntity(&'static str),

    /// A constraint parameter or referenced entity identifier is invalid.
    #[error("invalid constraint: {0}")]
    InvalidConstraint(String),

    /// The requested tensor dtype is unsupported by this solver or target runtime.
    #[error("unsupported tensor dtype: {0}")]
    UnsupportedDType(DType),

    /// Tensor allocation or linear algebra execution failed on the `numr` backend.
    #[error("tensor backend error: {0}")]
    Tensor(#[from] numr::error::Error),

    /// The linear or nonlinear solver step failed to converge or remain well-defined.
    #[error("linear solve failed: {0}")]
    LinearSolveFailed(String),
}

#[cfg(test)]
mod tests {
    use numr::dtype::DType;

    use super::ConstraintError;

    #[test]
    fn error_variants_format_and_convert() {
        let ent = ConstraintError::InvalidEntity("radius must be positive");
        assert!(ent.to_string().contains("radius must be positive"));

        let con = ConstraintError::InvalidConstraint("negative distance".to_string());
        assert!(con.to_string().contains("negative distance"));

        let dt = ConstraintError::UnsupportedDType(DType::I32);
        assert!(dt.to_string().contains("i32"));

        let ls = ConstraintError::LinearSolveFailed("singular Jacobian".to_string());
        assert!(ls.to_string().contains("singular Jacobian"));

        let tensor_err: ConstraintError = numr::error::Error::NotContiguous.into();
        assert!(matches!(tensor_err, ConstraintError::Tensor(_)));
    }
}
