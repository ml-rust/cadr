//! Pure-Rust CAD geometry kernel built on `numr` and `solvr`.

pub use cadr_brep as brep;
pub use cadr_brep::{
    LoftSpec, SweepFrame, SweepSpec, compute_rmf_frames, loft_solid, loft_solid_into, sweep_solid,
    sweep_solid_into,
};
pub use cadr_constraints as constraints;
pub use cadr_hlr as hlr;
pub use cadr_nurbs as nurbs;
pub use cadr_predicates as predicates;
