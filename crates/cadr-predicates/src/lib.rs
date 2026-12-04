//! Adaptive exact geometric predicates (`orient2d`, `orient3d`, `incircle`, `insphere`)
//! and arbitrary-precision rational fallback arithmetic (`ExactInt`, `ExactRational`,
//! `ExactPlane`).

mod error;
mod expansion;
mod predicates;
mod rational;

pub use error::PredicateError;
pub use expansion::{
    Expansion, ExpansionBuffer, SPLITTER, SmallExpansion, compress, estimate,
    fast_expansion_sum_zeroelim, fast_two_sum, grow_expansion, scale_expansion_zeroelim, sign,
    split, square, two_diff, two_one_diff, two_one_sum, two_prod, two_sum, two_two_diff,
    two_two_sum,
};
pub use predicates::{
    CCWERRBOUND_A, CCWERRBOUND_B, CCWERRBOUND_C, EPSILON, ICCERRBOUND_A, ICCERRBOUND_B,
    ICCERRBOUND_C, ISPERRBOUND_A, ISPERRBOUND_B, ISPERRBOUND_C, O3DERRBOUND_A, O3DERRBOUND_B,
    O3DERRBOUND_C, Orientation, RESULTERRBOUND, coplanar_3d, incircle, insphere, orient2d,
    orient2d_exact_sign, orient3d, orient3d_exact_sign, point_in_segment_2d, segments_intersect_2d,
};
pub use rational::{
    ExactInt, ExactPlane, ExactRational, intersect_line_plane_exact, intersect_three_planes_exact,
};
