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

`cadr` is a pure-Rust CAD geometry kernel for 3D modeling, architecture, engineering, and manufacturing tools with no C++ or LGPL dependencies.

- Exact geometric predicates keep planar and curved Boolean operations reliable on touching and coplanar faces.
- Solid modeling includes constant and variable-radius edge fillets, chamfers, hollowing (`shell`), solid offsets, and NURBS sweep and loft surfaces.
- Evolution history tracks how faces and edges split, merge, or survive across edits for persistent topological naming.
- Analytic hidden-line removal projects planar and curved B-Rep solids (including silhouettes and section cuts) into exact 2D line and curve segments.
- NURBS evaluation and geometric constraint solving run on CPU, CUDA, or WebGPU via [numr](https://github.com/ml-rust/numr).
- Powers [calibr](https://github.com/ml-rust/calibr) (mechanical CAD and STEP AP214/AP242) and [aecr](https://github.com/ml-rust/aecr) (AEC modeling with [ifcr](https://github.com/ml-rust/ifcr)).

## Crates

| Crate | What it does |
| --- | --- |
| [`cadr-predicates`](crates/cadr-predicates) | Exact 2D and 3D geometric orientation and intersection checks |
| [`cadr-brep`](crates/cadr-brep) | Radial-Edge B-Rep solid modeling, planar and curved Booleans, fillets, variable fillets, chamfers, shell, offset, sweep/loft, and evolution history |
| [`cadr-nurbs`](crates/cadr-nurbs) | NURBS curves, surfaces, knot insertion, surface-surface intersection, and batched GPU tessellation |
| [`cadr-constraints`](crates/cadr-constraints) | 2D and 3D geometric constraint solver with degrees-of-freedom diagnostics |
| [`cadr-hlr`](crates/cadr-hlr) | Analytic 2D section cuts, silhouette extraction, and hidden-line removal for planar and curved solids |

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
