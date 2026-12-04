//! Adaptive exact geometric predicates (`orient2d`, `orient3d`, `incircle`, `insphere`).

/// Sign of an exact geometric orientation test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Positive (counter-clockwise in 2D).
    Positive,
    /// Zero (collinear or coplanar).
    Zero,
    /// Negative (clockwise in 2D).
    Negative,
}

#[cfg(test)]
mod tests {
    use super::Orientation;

    #[test]
    fn orientation_variants_are_distinct() {
        assert_ne!(Orientation::Positive, Orientation::Negative);
    }
}
