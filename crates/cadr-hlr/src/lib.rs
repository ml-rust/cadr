//! Analytic Hidden Line Removal (HLR), section slicing, and 2D vector projection.

/// Visibility classification of a projected 2D curve segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentVisibility {
    /// Segment lies on the active section cut plane.
    Cut,
    /// Segment is visible beyond the cut plane.
    Visible,
    /// Segment is occluded by foreground solid geometry.
    Hidden,
}

#[cfg(test)]
mod tests {
    use super::SegmentVisibility;

    #[test]
    fn visibility_variants_are_distinct() {
        assert_ne!(SegmentVisibility::Cut, SegmentVisibility::Hidden);
    }
}
