<div align="center">

# cadr

<h3>A pure-Rust 3D CAD geometry kernel. Exact, safe, and GPU-ready.</h3>

<p>
Solid modeling, Boolean operations, NURBS curves and surfaces, 2D/3D parametric constraints, and 2D hidden-line drawings in Rust, built on <a href="https://github.com/ml-rust/numr">numr</a>.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/cadr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/cadr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/cadr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/cadr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/cadr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`cadr` is a pure-Rust CAD kernel for building 3D modeling, architecture, engineering, and manufacturing tools without C++ or LGPL dependencies.

- Exact geometric math so Boolean operations and intersections stay reliable on touching and coplanar faces.
- Tracks how faces and edges evolve across edits so downstream features do not break when a model changes.
- Runs NURBS surface evaluation and constraint solving on CPU, CUDA, or WebGPU via [numr](https://github.com/ml-rust/numr).
- Serves as the geometry engine behind [aecr](https://github.com/ml-rust/aecr).

Not supported yet:

- Booleans between curved NURBS or quadric solids (planar solids work today).
- Fillets and chamfers.
- STEP CAD file import and export (use [ifcr](https://github.com/ml-rust/ifcr) for IFC models).

## Crates

| Crate | What it does |
| --- | --- |
| [`cadr-predicates`](crates/cadr-predicates) | Exact 2D and 3D geometric orientation and intersection checks |
| [`cadr-brep`](crates/cadr-brep) | Solid modeling, analytic shapes, Boolean operations, and edit history |
| [`cadr-nurbs`](crates/cadr-nurbs) | NURBS curves, surfaces, knot insertion, and batched GPU tessellation |
| [`cadr-constraints`](crates/cadr-constraints) | 2D and 3D geometric constraint solver with degrees-of-freedom diagnostics |
| [`cadr-hlr`](crates/cadr-hlr) | 2D section cuts and hidden-line removal for technical drawings |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend; works on WebAssembly without `rayon` |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Quick Start

Requires Rust 1.95 or newer.

Cut a window opening out of a wall solid and check its topology:

```rust
use cadr::brep::{boolean_solids, BooleanOp, BrepModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut wall_model = BrepModel::new();
    let wall = wall_model.make_box([0.0, 0.0, 0.0], [6.0, 0.2, 3.0])?;

    let mut cut_model = BrepModel::new();
    let window = cut_model.make_box([2.0, -0.1, 1.0], [2.0, 0.4, 1.2])?;

    let (result_model, result_solid, history) =
        boolean_solids(&wall_model, wall, &cut_model, window, BooleanOp::Difference)?;
    let report = result_model.check_manifold_and_euler(result_solid)?;
    println!("genus={}, faces={}, tracked={}", report.genus, report.faces, history.face_evolutions().len());
    Ok(())
}
```

Generate a 2D isometric hidden-line drawing from a 3D solid:

```rust
use cadr::brep::BrepModel;
use cadr::hlr::{compute_hlr, HlrConfig, SegmentVisibility, ViewProjection};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0])?;

    let view = ViewProjection::isometric([1.0, 1.0, 1.0], 10.0)?;
    let drawing = compute_hlr(&model, &[solid], &view, None, &HlrConfig::default())?;

    let visible = drawing.segments.iter().filter(|s| s.visibility == SegmentVisibility::Visible).count();
    let hidden = drawing.segments.iter().filter(|s| s.visibility == SegmentVisibility::Hidden).count();
    println!("visible edges: {visible}, hidden edges: {hidden}");
    Ok(())
}
```

## Building from Source

```bash
git clone https://github.com/ml-rust/cadr.git
cd cadr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
