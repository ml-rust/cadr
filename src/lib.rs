//! Pure-Rust CAD geometry kernel built on `numr` and `solvr`.

pub use cadr_brep as brep;
pub use cadr_brep::{
    BooleanOp, BoundaryFillSpec, BvhAabb, BvhClosestPoint, BvhTriangleHit, EndCondition,
    KnitReport, LoftSpec, NurbsLoftSpec, NurbsSweepSpec, PathChain, PathSegment3d, Profile2d,
    ProfileLoop2d, ProfileSegment2d, RadiusLaw, ShellJoinType, ShellOffsetConfig, SweepFrame,
    SweepSpec, TriangleBvh, boolean_profile_loops_2d, boolean_profiles_2d, boundary_surface,
    boundary_surface_with_spec, compute_rmf_frames, fillet_edges_variable, knit_faces,
    loft_chains_solid, loft_nurbs_solid, loft_solid, loft_solid_into, offset_solid, shell_solid,
    sweep_nurbs_solid, sweep_profile_along_chain, sweep_solid, sweep_solid_into,
};
pub use cadr_constraints as constraints;
pub use cadr_hlr as hlr;
pub use cadr_mesh as mesh;
pub use cadr_nurbs as nurbs;
pub use cadr_predicates as predicates;
pub use cadr_subd as subd;
