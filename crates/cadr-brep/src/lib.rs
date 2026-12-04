//! Non-manifold Radial-Edge B-Rep topology, analytic surfaces, Booleans, and evolution history.

mod arena;
mod boolean;
mod error;
mod history;
mod surface;
mod topology;

pub use arena::{CoEdgeId, EdgeId, EntityId, FaceId, GenArena, LoopId, ShellId, SolidId, VertexId};
pub use boolean::{BooleanOp, boolean_solids};
pub use error::BrepError;
pub use history::{
    EdgeEvolution, EvolutionHistory, EvolutionKind, FaceEvolution, FaceSignature, TopoTag,
};
pub use surface::{
    Curve, LinePlaneIntersection, LineQuadricIntersection, PlaneCylinderIntersection,
    PlanePlaneIntersection, PlaneSphereIntersection, Surface, SurfaceKind, intersect_line_cylinder,
    intersect_line_plane, intersect_line_sphere, intersect_plane_cylinder, intersect_plane_plane,
    intersect_plane_sphere,
};
pub use topology::{BrepModel, CoEdge, Edge, Face, Loop, Shell, Solid, TopologyReport, Vertex};
