//! Core B-Rep solid generators (`extrude_profile`, `revolve_profile`, `hole_feature`) and 2D sketch profiles.

mod extrude;
mod hole;
pub(crate) mod profile;
mod profile_boolean;
mod revolve;

pub use extrude::{ExtrudeConfig, extrude_profile};
pub use hole::{
    HOLE_BOTTOM_ROLE, HOLE_CBORE_WALL_ROLE, HOLE_SEAT_ROLE, HOLE_TIP_ROLE, HOLE_WALL_ROLE,
    HoleKind, HoleSpec, hole_feature,
};
pub use profile::{Profile2d, ProfileLoop2d, ProfileSegment2d};
pub use profile_boolean::{boolean_profile_loops_2d, boolean_profiles_2d};
pub use revolve::{RevolveConfig, revolve_profile};
