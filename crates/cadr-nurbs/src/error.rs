//! Error types for NURBS curve and surface construction, refinement, and evaluation.

use numr::dtype::DType;
use thiserror::Error;

/// Errors returned while constructing, refining, or evaluating NURBS geometry.
#[derive(Debug, Error)]
pub enum NurbsError {
    /// Degree, knot vector, control-point count, weight, or geometry invariants are violated.
    #[error("invalid NURBS definition: {0}")]
    InvalidDefinition(String),

    /// Evaluation or refinement parameter lies outside the curve or surface domain.
    #[error("parameter '{param}' value {value} is outside domain [{min}, {max}]")]
    ParameterOutOfDomain {
        /// Name of the out-of-range parameter.
        param: &'static str,
        /// Supplied parameter value.
        value: f64,
        /// Minimum valid domain bound.
        min: f64,
        /// Maximum valid domain bound.
        max: f64,
    },

    /// Tensor backend allocation or kernel execution failed.
    #[error("tensor backend error: {0}")]
    Tensor(#[from] numr::error::Error),

    /// Target runtime cannot compute in the requested floating-point dtype.
    #[error("unsupported dtype {dtype} on runtime '{runtime}'")]
    UnsupportedDType {
        /// Requested tensor dtype.
        dtype: DType,
        /// Target runtime name.
        runtime: &'static str,
    },
}

#[cfg(test)]
mod tests {
    use numr::dtype::DType;

    use super::NurbsError;

    #[test]
    fn error_variants_format_expected_messages() {
        let def = NurbsError::InvalidDefinition("non-monotonic knots".to_string());
        assert!(def.to_string().contains("non-monotonic knots"));

        let oob = NurbsError::ParameterOutOfDomain {
            param: "u",
            value: 1.5,
            min: 0.0,
            max: 1.0,
        };
        let oob_msg = oob.to_string();
        assert!(oob_msg.contains("'u'"));
        assert!(oob_msg.contains("1.5"));

        let unsupported = NurbsError::UnsupportedDType {
            dtype: DType::F64,
            runtime: "wgpu",
        };
        let unsupported_msg = unsupported.to_string();
        assert!(unsupported_msg.contains("f64"));
        assert!(unsupported_msg.contains("wgpu"));

        let tensor_err: NurbsError = numr::error::Error::NotContiguous.into();
        assert!(matches!(tensor_err, NurbsError::Tensor(_)));
    }
}
