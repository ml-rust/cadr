//! 2D and 3D parametric geometric constraint solver.

pub mod constraint;
pub mod entity;
pub mod error;
pub mod graph;
pub mod solver;

pub use constraint::{ChiralityGuard2, Constraint};
pub use entity::{
    Circle2, Circle2Id, EntityId, Line2, Line2Id, Plane3, Plane3Id, Point2, Point2Id, Point3,
    Point3Id, PointRef2,
};
pub use error::ConstraintError;
pub use graph::{DulmageMendelsohn, RigidCluster, decompose_bipartite};
pub use solver::{ConstraintStatus, ConstraintSystem, DmSummary, SolveOptions, SolveResult};
