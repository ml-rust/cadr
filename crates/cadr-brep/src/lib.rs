//! Non-manifold Radial-Edge B-Rep topology, analytic/NURBS surfaces, SSI, Booleans, and history.

mod arena;
mod boolean;
mod bvh;
pub mod collision;
pub mod continuity;
mod direct_edit;
mod error;
mod fillet;
mod generators;
mod history;
mod knit;
mod mass_props;
mod path;
mod sewing;
mod shell;
mod ssi;
mod surface;
mod surface_ops;
mod sweep;
mod tessellate;
mod tolerant;
mod topology;
mod trim;

pub use arena::{CoEdgeId, EdgeId, EntityId, FaceId, GenArena, LoopId, ShellId, SolidId, VertexId};
pub use boolean::{BooleanOp, boolean_solids};
pub use bvh::{
    BvhAabb, BvhClosestPoint, BvhTriangleHit, ParallelTest, RayCull, RayOptions, TriangleBvh,
};
pub use continuity::{
    ContinuityConfig, ContinuityGrade, ContinuityReport, EdgeContinuitySample,
    measure_surface_continuity,
};
pub use direct_edit::{imprint_segment_on_face, move_faces, replace_face, tweak_faces};
pub use error::BrepError;
pub use fillet::{RadiusLaw, chamfer_edges, fillet_edges, fillet_edges_variable};
pub use generators::{
    ExtrudeConfig, HOLE_BOTTOM_ROLE, HOLE_CBORE_WALL_ROLE, HOLE_SEAT_ROLE, HOLE_TIP_ROLE,
    HOLE_WALL_ROLE, HoleKind, HoleSpec, Profile2d, ProfileLoop2d, ProfileSegment2d, RevolveConfig,
    boolean_profile_loops_2d, boolean_profiles_2d, extrude_profile, hole_feature, revolve_profile,
};
pub use history::{
    DisambiguationStage, EdgeEvolution, EdgeQuery, EdgeSignature, EntityKind, EvolutionHistory,
    EvolutionKind, FaceEvolution, FaceQuery, FaceSignature, LocalRole, OriginFeature,
    PersistentRef, ResolveQuery, ResolveStatus, TopoTag, VertexEvolution, VertexQuery,
    VertexSignature, resolve_edge, resolve_edge_in_model, resolve_face, resolve_face_in_model,
    resolve_vertex, resolve_vertex_in_model,
};
pub use knit::{
    BoundaryContinuity, BoundaryContinuityConstraint, BoundaryFillSpec, KnitReport,
    boundary_surface, boundary_surface_with_spec, boundary_surfaces_with_spec, fill_surface_g2,
    knit_faces,
};
pub use mass_props::{MassProperties, combine_mass_properties};
pub use path::{PathChain, PathSegment3d};
pub use sewing::{SewConfig, SewReport, sew_faces};
pub use shell::{ShellJoinType, ShellOffsetConfig, offset_solid, shell_solid};
pub use ssi::{
    ParameterDomain2d, SsiBranch, intersect_cylinder_cylinder, intersect_plane_cone,
    intersect_sphere_cylinder, intersect_sphere_sphere, intersect_surfaces,
    intersect_surfaces_bounded,
};
pub use surface::{
    Curve, Curve2d, CurveKind, LinePlaneIntersection, LineQuadricIntersection,
    PlaneCylinderIntersection, PlanePlaneIntersection, PlaneSphereIntersection, Surface,
    SurfaceDerivatives, SurfaceKind, intersect_line_cylinder, intersect_line_plane,
    intersect_line_sphere, intersect_plane_cylinder, intersect_plane_plane, intersect_plane_sphere,
};
pub use surface_ops::{
    SurfaceExtendSide, extend_surface, thicken_open_shell, trim_mutual_surfaces,
};
pub use sweep::{
    EndCondition, LoftSpec, NurbsLoftSpec, NurbsSweepSpec, SweepFrame, SweepSpec,
    compute_rmf_frames, loft_chains_solid, loft_nurbs_solid, loft_solid, loft_solid_into,
    sweep_nurbs_solid, sweep_nurbs_surface, sweep_nurbs_two_rail_surface,
    sweep_profile_along_chain, sweep_solid, sweep_solid_into,
};
pub use tessellate::{
    RenderMeshF32, TessellatedEdge, TessellatedMesh, TessellationConfig, TessellationLod,
    tessellate_solid,
};
pub use tolerant::{
    DEFAULT_EXACT_TOL, DEFAULT_SEWING_MAX_TOL, ToleranceReport, ToleranceViolation,
};
pub use topology::{
    BrepModel, CoEdge, Edge, Face, Loop, Shell, Solid, TopologyReport, Vertex, make_cone,
    make_sphere, make_torus,
};
pub use trim::{
    PointInUv, TrimCurveInput, TrimmedEdgeSegment, TrimmedRegion2d, split_face_in_uv,
    unwrap_periodic_uv_sequence,
};
