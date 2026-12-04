# AGENTS.md

Workspace rules for `cadr` — pure-Rust CAD geometry kernel on `numr` and `solvr`.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the entire workspace.
- **Multi-runtime & multi-DType (`numr`)**: Keep exact predicates and topological B-Rep in `f64` / rational arithmetic, and build data-parallel numeric kernels (batch NURBS evaluation, tessellation, spatial BVH, sparse constraint Jacobians/solves) generic over `R: numr::Runtime` (CPU, CUDA, WGPU, WASM) and multi-`DType` (`F64` engineering, `F32` GPU/WASM preview) so backends never need a second implementation.
- **Analytic-first exactness**: Keep planes, cylinders, cones, spheres, and tori exact. Solve analytic-analytic intersections in closed form, never NURBS approximation.
- **Exact adaptive predicates**: Use adaptive floating-point expansion arithmetic (`orient2d`, `orient3d`, `incircle`, `insphere`) with exact rational fallback for coplanar/tangent Booleans. Never snap vertices with epsilon hacks.
- **Evolution history**: Every topological operation emits explicit `Modified` / `Generated` / `Deleted` evolution maps so downstream parametric engines track topology without fragile index guesses.
- **Analytical gating**: Gate every predicate, NURBS evaluator, Boolean op, constraint solver, and HLR routine on fast analytical benchmarks before large-model runs.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` for local sibling `numr`/`solvr` paths.
- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
