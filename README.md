# cadr

Pure-Rust CAD geometry kernel built on `numr` and `solvr`.

## Workspace Layout

- `crates/cadr-predicates`: Adaptive exact geometric predicates (`orient2d`, `orient3d`, `incircle`, `insphere`) and rational fallback.
- `crates/cadr-brep`: Non-manifold Radial-Edge B-Rep topology, Booleans, and topological evolution history maps.
- `crates/cadr-nurbs`: Rational B-spline curves and surfaces (Cox-de Boor, knot insertion/elevation, intersections).
- `crates/cadr-constraints`: 2D/3D parametric constraint solver (Dulmage-Mendelsohn decomposition + sparse Levenberg-Marquardt).
- `crates/cadr-hlr`: Analytic Hidden Line Removal (HLR), section slicing, and vector drawing projection.

## Fresh Checkout

```sh
cp .cargo/config.toml.example .cargo/config.toml
cargo nextest run --workspace --all-targets
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
