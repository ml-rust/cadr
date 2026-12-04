//! 2D and 3D parametric geometric constraint solver.

/// Diagnostic status of a constraint system after rank-deficiency analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintStatus {
    /// System is well-constrained with zero residual degrees of freedom.
    WellConstrained,
    /// System has remaining free degrees of freedom.
    UnderConstrained(usize),
    /// System contains redundant or conflicting constraints.
    OverConstrained(usize),
}

#[cfg(test)]
mod tests {
    use super::ConstraintStatus;

    #[test]
    fn constraint_status_distinguishes_dof() {
        assert_ne!(
            ConstraintStatus::WellConstrained,
            ConstraintStatus::UnderConstrained(1)
        );
    }
}
