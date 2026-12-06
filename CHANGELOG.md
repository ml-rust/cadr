# Changelog

All notable changes to `cadr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`cadr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-06

### Added

- `cadr-brep`: expose public topology builders (`add_edge`, `create_solid_shell`, `add_face_with_loops`).

### Fixed

- `cadr-predicates`: return `Orientation::Zero` instead of `Negative` when an adaptive filter exits with zero determinant and zero permanent.
- `cadr-brep`: fix Boolean determinism, nested hole sampling, exact planar face centroids, and conic pcurves.

## [0.3.0] - 2026-12-06

### Added

- `cadr-brep`: add Rotation-Minimizing Frame swept solids (`sweep_solid`, `SweepSpec`), multi-section lofted solids (`loft_solid`, `LoftSpec`), and a 1,000-case deterministic manifold and volume-conservation Boolean fuzz gate.

## [0.2.0] - 2026-12-05

### Added

- `cadr-brep`: add exact planar and curved Boolean operations, fillets, and face evolution history.
- `cadr-nurbs`, `cadr-constraints`, `cadr-hlr`: add Cox-de Boor NURBS, sparse Levenberg-Marquardt constraints, and analytic hidden-line removal.

[Unreleased]: https://github.com/ml-rust/cadr/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/ml-rust/cadr/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ml-rust/cadr/releases/tag/v0.3.0
