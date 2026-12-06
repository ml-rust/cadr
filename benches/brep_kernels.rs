//! FluxBench suite for `cadr` B-Rep sweep, loft, and exact planar Boolean kernels.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::process::ExitCode;

use cadr::brep::{BooleanOp, BrepError, BrepModel, SolidId, boolean_solids};
use cadr::{LoftSpec, SweepSpec, loft_solid, sweep_solid};
use fluxbench::flux;
use fluxbench::prelude::*;

fn make_box_pair(
    origin_a: [f64; 3],
    size_a: [f64; 3],
    origin_b: [f64; 3],
    size_b: [f64; 3],
) -> Result<(BrepModel, SolidId, BrepModel, SolidId), BrepError> {
    let mut model_a = BrepModel::new();
    let solid_a = model_a.make_box(origin_a, size_a)?;
    let mut model_b = BrepModel::new();
    let solid_b = model_b.make_box(origin_b, size_b)?;
    Ok((model_a, solid_a, model_b, solid_b))
}

#[flux::bench(group = "brep_kernels")]
fn brep_sweep_straight_profile(b: &mut Bencher) {
    let spec = SweepSpec {
        profile_2d: vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        spine_3d: vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 6.0],
            [0.0, 0.0, 8.0],
            [0.0, 0.0, 10.0],
        ],
        closed_spine: false,
    };

    b.iter(|| sweep_solid(black_box(&spec)).map(|(model, _)| model.faces.len()));
}

#[flux::bench(group = "brep_kernels")]
fn brep_loft_frustum(b: &mut Bencher) {
    let spec = LoftSpec {
        sections: vec![
            vec![
                [-2.0, -2.0, 0.0],
                [2.0, -2.0, 0.0],
                [2.0, 2.0, 0.0],
                [-2.0, 2.0, 0.0],
            ],
            vec![
                [-1.5, -1.5, 2.0],
                [1.5, -1.5, 2.0],
                [1.5, 1.5, 2.0],
                [-1.5, 1.5, 2.0],
            ],
            vec![
                [-1.0, -1.0, 4.0],
                [1.0, -1.0, 4.0],
                [1.0, 1.0, 4.0],
                [-1.0, 1.0, 4.0],
            ],
        ],
    };

    b.iter(|| loft_solid(black_box(&spec)).map(|(model, _)| model.faces.len()));
}

#[flux::bench(group = "brep_kernels")]
fn brep_boolean_union_overlapping_boxes(b: &mut Bencher) {
    let Ok((model_a, solid_a, model_b, solid_b)) = make_box_pair(
        [0.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ) else {
        return;
    };

    b.iter(|| {
        boolean_solids(
            black_box(&model_a),
            solid_a,
            black_box(&model_b),
            solid_b,
            BooleanOp::Union,
        )
        .map(|(model, _)| model.faces.len())
    });
}

#[flux::bench(group = "brep_kernels")]
fn brep_boolean_difference_coplanar_boxes(b: &mut Bencher) {
    let Ok((model_a, solid_a, model_b, solid_b)) = make_box_pair(
        [0.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
        [0.0, 0.5, 0.0],
        [1.0, 1.0, 2.0],
    ) else {
        return;
    };

    b.iter(|| {
        boolean_solids(
            black_box(&model_a),
            solid_a,
            black_box(&model_b),
            solid_b,
            BooleanOp::Difference,
        )
        .map(|(model, _)| model.faces.len())
    });
}

fn main() -> ExitCode {
    if let Err(err) = fluxbench::run() {
        eprintln!("fluxbench error: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
