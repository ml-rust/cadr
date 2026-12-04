<div align="center">

# cadr

<h3>Pure-Rust CAD geometry kernel. Exact predicates. Analytic B-Rep. GPU-native NURBS.</h3>

<p>
Adaptive Shewchuk predicates with rational fallback, Radial-Edge B-Rep Booleans with evolution history, GPU-native NURBS evaluation on <a href="https://github.com/ml-rust/numr">numr</a>, parametric constraint solving, and analytic Hidden Line Removal.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#what-works"><strong>What works</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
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

`cadr` is a pure-Rust (`#![forbid(unsafe_code)]`) solid modeling and geometric computing kernel. It replaces C++ and LGPL CAD kernels with exact geometric predicates, generational B-Rep topology, and multi-backend tensor compute on [numr](https://github.com/ml-rust/numr).

[aecr](https://github.com/ml-rust/aecr) builds architectural B-Rep authoring, parametric constraints, and 2D drawing projection directly on `cadr`.

```text
cadr-predicates (exact arithmetic)
   ├── cadr-brep        (Radial-Edge topology, analytic intersections, planar Booleans, EvolutionHistory)
   ├── cadr-hlr         (exact 2D section slicing + analytic HLR with 12-bin SAH BVH)
   ├── cadr-nurbs       (Piegl & Tiller NURBS + 2-GEMM GPU batch evaluation on numr)
   └── cadr-constraints (2D/3D analytic Jacobians, Dulmage-Mendelsohn + Tarjan SCC, damped LM on numr)
```

## Design invariants

- **Exactness over epsilon hacks**: `orient2d`, `orient3d`, `incircle`, and `insphere` use Shewchuk adaptive floating-point expansions with a cold arbitrary-precision `ExactRational` fallback.
- **Persistent topological naming**: Every B-Rep Boolean emits an `EvolutionHistory` (`Modified`, `Generated`, `Deleted`) with `TopoTag` and `FaceSignature` so downstream features never rely on raw face indices.
- **GPU-native from line one**: NURBS surface tessellation and parametric constraint solves dispatch directly over `numr::Runtime` (`CpuRuntime`, `CudaRuntime`, `WgpuRuntime`) in `F64` or `F32`.
- **Zero `unsafe`, zero panics**: Workspace lints forbid `unsafe_code` and deny `unwrap`, `expect`, and `panic` across both library and test code.

## Crates

| Crate | What it does |
| --- | --- |
| [`cadr-predicates`](crates/cadr-predicates) | Shewchuk 1997 adaptive expansions, exact `orient2d`/`orient3d`/`incircle`/`insphere`, arbitrary-precision `ExactInt`/`ExactRational`, and exact 3-plane / line-plane intersections |
| [`cadr-brep`](crates/cadr-brep) | Generational Radial-Edge B-Rep arena, analytic curves & surfaces (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`), Euler-Poincaré verification, `EvolutionHistory`, and exact rational planar CSG Booleans |
| [`cadr-nurbs`](crates/cadr-nurbs) | Rational B-spline curves and surfaces (Cox-de Boor, derivatives, knot insertion, splitting, exact circles, extrude/revolve) plus 2-GEMM `numr::Runtime` batch tessellation |
| [`cadr-constraints`](crates/cadr-constraints) | 2D/3D parametric geometric constraint solver with exact analytic Jacobians, Hopcroft-Karp + Dulmage-Mendelsohn + Tarjan SCC decomposition, `numr::Runtime` damped LM, and SVD rank DOF diagnostics |
| [`cadr-hlr`](crates/cadr-hlr) | Orthographic and perspective cameras, 12-bin SAH BVH, exact 2D plane section slicing (CCW outer / CW hole `CutLoop`s), and analytic Hidden Line Removal (`Cut`, `Visible`, `Hidden`) |

## What works

| Capability | Crate | Status |
| --- | --- | --- |
| Adaptive predicates + exact rational plane intersections | `cadr-predicates` | Works |
| Planar CSG Booleans (`Union`, `Difference`, `Intersection`) with inner loops (`genus >= 1`) | `cadr-brep` | Works |
| Exact NURBS evaluation, knot insertion, circle arcs, GPU batch tessellation | `cadr-nurbs` | Works (`F64`/`F32`) |
| 2D/3D constraint solver (17 constraint types) + rigid cluster decomposition + SVD DOF check | `cadr-constraints` | Works (`F64`/`F32`) |
| Exact section slicing (`Plane`, `Cylinder`, `Sphere`, `Cone`) + analytic HLR with BVH | `cadr-hlr` | Works |

### Not supported yet

- General curved-surface (NURBS-NURBS or quadric-quadric) B-Rep Booleans (`boolean_solids` currently operates on planar-faced solids).
- Fillet and chamfer topological blending operations.
- STEP AP214/AP242 CAD file import/export.

## Backends

`cadr` compiles cleanly with `--no-default-features` for `wasm32` targets.

| Runtime | Feature | `F64` | `F32` | Used by |
| --- | --- | --- | --- | --- |
| `CpuRuntime` | `default` (`rayon`) or `--no-default-features` | Yes | Yes | `cadr-nurbs`, `cadr-constraints` |
| `CudaRuntime` | `cuda` | Yes | Yes | `cadr-nurbs`, `cadr-constraints` |
| `WgpuRuntime` | `wgpu` | Rejected cleanly | Yes | `cadr-nurbs`, `cadr-constraints` |

## Quick Start

Requires Rust 1.95 or newer.

Cut a centered window opening out of a wall solid with exact rational Booleans and check the resulting genus and evolution history:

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
    println!("genus={}, faces={}, history_entries={}", report.genus, report.faces, history.face_evolutions().len());
    Ok(())
}
```

Project a solid into a 2D isometric drawing with analytic Hidden Line Removal:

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
cargo nextest run --workspace --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
