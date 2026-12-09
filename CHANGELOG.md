# Changelog

All notable changes to `cadr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`cadr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `collision`: exact closest-point and distance queries, separating-axis overlap tests, GJK distance and EPA penetration depth for convex shapes (user shapes plug in through a support-function trait), ray-parity containment in closed meshes, and winding-number containment that stays correct when a ray grazes an edge or vertex or the mesh has small cracks, under `cadr::brep::collision`. Call these for proximity, clearance, and clash checks on meshes and solids.
- `bvh`: closest-point queries accept a distance cutoff and a per-triangle filter, ray queries accept a filter and optional backface culling, closed-mesh containment runs through the BVH, and occlusion tests stop at the first hit. Call these for visibility-filtered picking, shadow and ambient-occlusion rays, scan-to-model deviation, and inside/outside tests on large meshes.

### Fixed

- `bvh`: ray queries no longer miss a hit that lands just beside a triangle edge. No action needed.

## [0.6.4] - 2026-12-09

### Added

- `cadr-brep`: add exact 2D planar `Profile2d` region Booleans (`boolean_profiles_2d`, `boolean_profile_loops_2d`) over line, arc, and circle loops. Call these functions for exact 2D union, difference, and intersection profiles.
- `cadr-brep`: add composite `PathChain` (`PathSegment3d`, `sweep_profile_along_chain`, `loft_chains_solid`) combining 2D sketch segments and 3D curves with C0 validation, RMF frames, and NURBS conversion. Use `PathChain` for multi-segment sweep and loft operations.
- `cadr-constraints`: add `ChiralityGuard2` (`Triangle`, `PolygonLoop`) and `ConstraintSystem::add_chirality_guard2` to reject orientation flips during Levenberg-Marquardt steps. Register guards before calling `solve` on dragged sketches.

## [0.6.3] - 2026-12-08

### Added

- `cadr-brep`: add typed `BrepError::BallDoesNotFit { edge_id, requested_radius, max_radius_mm }` with exact local adjacent-face clearance reporting on oversized fillets and chamfers. Match `BallDoesNotFit` to surface actionable maximum radius diagnostics.

## [0.6.2] - 2026-12-08

### Added

- `cadr-brep`: add direct-edit `tweak_faces`, `replace_face`, tangential/oblique `move_faces`, and `imprint_segment_on_face` (`direct_edit`). Call these ops for history-free B-Rep face editing.

## [0.5.0] - 2026-12-06

### Added

- `cadr-brep`: add `rayon` feature for deterministic parallel tessellation, SSI seeding, curved Boolean face-pair SSI, and rolling-ball fillet stations; add shared `TriangleBvh` (`ray_intersect`, `point_distance_sq`, `aabb_query`).
- `cadr-hlr`: add `Surface::Torus` and `Surface::Nurbs` section slicing in `section.rs`.
- `cadr-mesh`, `cadr-subd`: add workspace crates for half-edge mesh repair, Garland-Heckbert QEM decimation, watertight mesh Booleans, planar `mesh_to_brep`, Catmull-Clark subdivision, and watertight `subd_to_nurbs_solid`.

## [0.4.1] - 2026-12-06

### Added

- `cadr-hlr`: add `Surface::Torus` and `Surface::Nurbs` silhouette extraction and 2D spatial-grid visibility acceleration.
- `cadr-brep`: support multi-shell and adjacent-open-face solid shelling (`shell.rs`) and `N >= 5` polygon and radial-Coons boundary knitting (`knit.rs`).

### Changed

- `cadr-hlr`: replace `HashMap`/`HashSet` with `BTreeMap`/`BTreeSet` for bit-identical HLR determinism.

## [0.4.0] - 2026-12-06

### Added

- `cadr-nurbs`: add `NurbsCurve::elevate_degree`, `NurbsCurve::make_compatible`, `NurbsCurve::interpolate_g2`, `NurbsSurface::interpolate_g2`, `NurbsSurface::coons_patch`, and `NurbsSurface::gordon_surface`.
- `cadr-brep`: add G2 NURBS sweep and loft (`sweep_nurbs_solid`, `loft_nurbs_solid`), boundary surface fill and face knitting (`boundary_surface`, `knit_faces`), solid shelling and face offsetting (`shell_solid`, `offset_solid`), variable-radius fillets (`RadiusLaw`, `fillet_edges_variable`), and general `N >= 3` vertex setback blends.

### Changed

- `cadr-brep`: harden NURBS-NURBS SSI Booleans (knot-span adaptive seeding, periodic loop C1 closure, damped near-tangent trimming, pole-safe ray polishing) and adaptive NURBS surface offsetting.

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

[Unreleased]: https://github.com/ml-rust/cadr/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/ml-rust/cadr/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/ml-rust/cadr/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ml-rust/cadr/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/ml-rust/cadr/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ml-rust/cadr/releases/tag/v0.3.0
