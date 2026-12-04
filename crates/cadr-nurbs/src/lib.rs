//! Rational B-spline (NURBS) curves, surfaces, refinement, and multi-backend batch evaluation.

mod basis;
mod batch;
mod curve;
mod error;
mod surface;

pub use basis::{basis_funs, check_clamped_knots, ders_basis_funs, find_span};
pub use batch::{SurfaceMesh, eval_curve_batch, tessellate_surface_grid};
pub use curve::NurbsCurve;
pub use error::NurbsError;
pub use surface::NurbsSurface;
