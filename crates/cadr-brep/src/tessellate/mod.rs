//! Two-tier adaptive watertight B-Rep tessellation and 2D Constrained Delaunay Triangulation.

mod cdt;
mod mesh;

pub use mesh::{
    RenderMeshF32, TessellatedEdge, TessellatedMesh, TessellationConfig, TessellationLod,
    tessellate_solid,
};
