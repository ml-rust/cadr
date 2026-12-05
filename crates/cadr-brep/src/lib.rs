//! Non-manifold Radial-Edge B-Rep topology, analytic/NURBS surfaces, SSI, Booleans, and history.

mod arena;
mod boolean;
mod error;
mod fillet;
mod history;
mod mass_props;
mod sewing;
mod ssi;
mod surface;
mod tolerant;
mod topology;
mod trim;

pub use arena::{CoEdgeId, EdgeId, EntityId, FaceId, GenArena, LoopId, ShellId, SolidId, VertexId};
pub use boolean::{BooleanOp, boolean_solids};
pub use error::BrepError;
pub use fillet::{chamfer_edges, fillet_edges};
pub use history::{
    DisambiguationStage, EdgeEvolution, EdgeQuery, EdgeSignature, EntityKind, EvolutionHistory,
    EvolutionKind, FaceEvolution, FaceQuery, FaceSignature, LocalRole, OriginFeature,
    PersistentRef, ResolveQuery, ResolveStatus, TopoTag, VertexEvolution, VertexQuery,
    VertexSignature, resolve_edge, resolve_edge_in_model, resolve_face, resolve_face_in_model,
    resolve_vertex, resolve_vertex_in_model,
};
pub use mass_props::{MassProperties, combine_mass_properties};
pub use sewing::{SewConfig, SewReport, sew_faces};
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
