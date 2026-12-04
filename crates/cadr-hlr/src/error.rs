//! Error types for analytic Hidden Line Removal, section slicing, and 2D projection.

use cadr_brep::BrepError;
use cadr_predicates::PredicateError;
use thiserror::Error;

/// Errors returned by HLR projection, section slicing, and BVH occlusion queries.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HlrError {
    /// Underlying B-Rep topology or analytic surface error.
    #[error("B-Rep error: {0}")]
    Brep(#[from] BrepError),
    /// Exact geometric predicate or rational arithmetic error.
    #[error("geometric predicate error: {0}")]
    Predicate(#[from] PredicateError),
    /// Invalid camera origin, target, up vector, or focal configuration.
    #[error("invalid camera configuration: {0}")]
    InvalidCamera(String),
    /// Invalid section plane origin, normal, or cut volume depth bounds.
    #[error("invalid section plane: {0}")]
    InvalidSectionPlane(String),
    /// Cut segments on a section plane failed to close into valid loops.
    #[error("open section cut loop: {0}")]
    OpenCutLoop(String),
    /// Degenerate, non-finite, or unsupported geometry or configuration parameter.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),
}

#[cfg(test)]
mod tests {
    use cadr_brep::BrepError;
    use cadr_predicates::PredicateError;

    use super::HlrError;

    #[test]
    fn error_variants_convert_and_format() {
        let brep_err: HlrError = BrepError::OpenShell("missing face".to_string()).into();
        assert!(matches!(brep_err, HlrError::Brep(_)));
        assert!(brep_err.to_string().contains("missing face"));

        let pred_err: HlrError = PredicateError::NonFiniteInput.into();
        assert!(matches!(
            pred_err,
            HlrError::Predicate(PredicateError::NonFiniteInput)
        ));

        let cam = HlrError::InvalidCamera("coincident eye and target".to_string());
        assert!(cam.to_string().contains("coincident eye and target"));

        let sec = HlrError::InvalidSectionPlane("zero normal".to_string());
        assert!(sec.to_string().contains("zero normal"));

        let open = HlrError::OpenCutLoop("dangling endpoint".to_string());
        assert!(open.to_string().contains("dangling endpoint"));

        let geom = HlrError::InvalidGeometry("non-positive tolerance".to_string());
        assert!(geom.to_string().contains("non-positive tolerance"));
    }
}
