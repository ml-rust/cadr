//! Semantic persistent topological naming (PTN) and evolution history tracking.

mod provenance;
mod resolve;
mod signatures;

pub use provenance::{
    EdgeEvolution, EntityKind, EvolutionHistory, EvolutionKind, FaceEvolution, LocalRole,
    OriginFeature, PersistentRef, TopoTag, VertexEvolution,
};
pub use resolve::{
    DisambiguationStage, EdgeQuery, FaceQuery, ResolveQuery, ResolveStatus, VertexQuery,
    resolve_edge, resolve_edge_in_model, resolve_face, resolve_face_in_model, resolve_vertex,
    resolve_vertex_in_model,
};
pub use signatures::{EdgeSignature, FaceSignature, VertexSignature};
