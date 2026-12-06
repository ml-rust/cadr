//! 1,000-case deterministic Boolean fuzz gate checking topology, manifoldness, and exact
//! volume conservation across general, coplanar, touching/disjoint, nested, and swept/lofted solids.

use cadr_brep::{
    BooleanOp, BrepError, BrepModel, LoftSpec, SolidId, SweepSpec, boolean_solids, loft_solid,
    sweep_solid,
};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Uniform float in `[lo, hi)`.
    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Quantized rational-friendly coordinate on a 1/16 grid.
    fn grid_f64(&mut self, lo_sixteenths: i32, hi_sixteenths: i32) -> f64 {
        let span = (hi_sixteenths - lo_sixteenths + 1) as u64;
        let offset = (self.next_u64() % span) as i32;
        f64::from(lo_sixteenths + offset) / 16.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

struct TripleVolumes {
    vol_a: f64,
    vol_b: f64,
    vol_u: Option<f64>,
    vol_i: f64,
    vol_d: f64,
}

fn total_volume_and_check_manifold(model: &BrepModel) -> Result<f64, BrepError> {
    let mut total = 0.0_f64;
    for (sid, _) in model.solids.iter() {
        let report = model.check_manifold_and_euler(sid)?;
        if report.volume <= 0.0 || !report.volume.is_finite() {
            return Err(BrepError::DegenerateTopology(format!(
                "non-positive solid volume {}",
                report.volume
            )));
        }
        total += report.volume;
    }
    Ok(total)
}

fn check_boolean_triple(
    label: &str,
    ma: &BrepModel,
    sa: SolidId,
    mb: &BrepModel,
    sb: SolidId,
    tol: f64,
    allow_non_manifold_touch_union: bool,
) -> Result<TripleVolumes, BrepError> {
    let vol_a = ma.check_manifold_and_euler(sa)?.volume;
    let vol_b = mb.check_manifold_and_euler(sb)?.volume;

    let (i_model, _) = boolean_solids(ma, sa, mb, sb, BooleanOp::Intersection)
        .map_err(|e| BrepError::BooleanError(format!("{label}: intersection failed: {e}")))?;
    let vol_i = total_volume_and_check_manifold(&i_model).map_err(|e| {
        BrepError::BooleanError(format!("{label}: intersection manifold check failed: {e}"))
    })?;

    let (d_model, _) = boolean_solids(ma, sa, mb, sb, BooleanOp::Difference)
        .map_err(|e| BrepError::BooleanError(format!("{label}: difference failed: {e}")))?;
    let vol_d = total_volume_and_check_manifold(&d_model).map_err(|e| {
        BrepError::BooleanError(format!("{label}: difference manifold check failed: {e}"))
    })?;

    let diff_err = (vol_d + vol_i - vol_a).abs();
    if diff_err > tol {
        return Err(BrepError::BooleanError(format!(
            "{label}: difference volume conservation error {diff_err:.3e} > {tol:.3e} \
             (vol_a={vol_a}, vol_i={vol_i}, vol_d={vol_d})"
        )));
    }

    let vol_u = match boolean_solids(ma, sa, mb, sb, BooleanOp::Union) {
        Ok((u_model, _)) => {
            let vu = total_volume_and_check_manifold(&u_model).map_err(|e| {
                BrepError::BooleanError(format!("{label}: union manifold check failed: {e}"))
            })?;
            let union_err = (vu + vol_i - (vol_a + vol_b)).abs();
            if union_err > tol {
                return Err(BrepError::BooleanError(format!(
                    "{label}: union volume conservation error {union_err:.3e} > {tol:.3e} \
                     (vol_a={vol_a}, vol_b={vol_b}, vol_i={vol_i}, vol_u={vu})"
                )));
            }
            Some(vu)
        }
        Err(BrepError::NonManifoldEdge(_)) if allow_non_manifold_touch_union => None,
        Err(e) => {
            return Err(BrepError::BooleanError(format!(
                "{label}: union failed: {e}"
            )));
        }
    };

    Ok(TripleVolumes {
        vol_a,
        vol_b,
        vol_u,
        vol_i,
        vol_d,
    })
}

fn make_box_model(origin: [f64; 3], size: [f64; 3]) -> Result<(BrepModel, SolidId), BrepError> {
    let mut m = BrepModel::new();
    let s = m.make_box(origin, size)?;
    Ok((m, s))
}

#[test]
fn fuzz_gate_250_general_overlapping_boxes() -> Result<(), BrepError> {
    let mut rng = SplitMix64::new(0xCADE_2026_0001);
    for case in 0..250 {
        let ox_a = rng.grid_f64(-32, 0);
        let oy_a = rng.grid_f64(-32, 0);
        let oz_a = rng.grid_f64(-32, 0);
        let sx_a = rng.grid_f64(8, 48);
        let sy_a = rng.grid_f64(8, 48);
        let sz_a = rng.grid_f64(8, 48);

        let ox_b = ox_a + rng.grid_f64(1, ((sx_a * 16.0) as i32 - 1).max(1));
        let oy_b = oy_a + rng.grid_f64(1, ((sy_a * 16.0) as i32 - 1).max(1));
        let oz_b = oz_a + rng.grid_f64(1, ((sz_a * 16.0) as i32 - 1).max(1));
        let sx_b = rng.grid_f64(8, 48);
        let sy_b = rng.grid_f64(8, 48);
        let sz_b = rng.grid_f64(8, 48);

        let (ma, sa) = make_box_model([ox_a, oy_a, oz_a], [sx_a, sy_a, sz_a])?;
        let (mb, sb) = make_box_model([ox_b, oy_b, oz_b], [sx_b, sy_b, sz_b])?;
        let vols = check_boolean_triple(
            &format!("general_overlap[{case}]"),
            &ma,
            sa,
            &mb,
            sb,
            1e-9,
            false,
        )?;
        assert!(vols.vol_i > 0.0);
        assert!(vols.vol_u.is_some());
    }
    Ok(())
}

#[test]
fn fuzz_gate_250_coplanar_face_boxes() -> Result<(), BrepError> {
    let mut rng = SplitMix64::new(0xCADE_2026_0002);
    for case in 0..250 {
        let ox_a = rng.grid_f64(-16, 16);
        let oy_a = rng.grid_f64(-16, 16);
        let oz_a = rng.grid_f64(-16, 16);
        let sx_a = rng.grid_f64(16, 48);
        let sy_a = rng.grid_f64(16, 48);
        let sz_a = rng.grid_f64(16, 48);

        let mut ox_b = ox_a + rng.grid_f64(-16, 24);
        let mut oy_b = oy_a + rng.grid_f64(-16, 24);
        let mut oz_b = oz_a + rng.grid_f64(-16, 24);
        let mut sx_b = rng.grid_f64(8, 40);
        let mut sy_b = rng.grid_f64(8, 40);
        let mut sz_b = rng.grid_f64(8, 40);

        let mask = 1 + (rng.next_u64() % 7);
        if (mask & 1) != 0 {
            match rng.next_usize(3) {
                0 => ox_b = ox_a,
                1 => ox_b = ox_a + sx_a - sx_b,
                _ => {
                    ox_b = ox_a;
                    sx_b = sx_a;
                }
            }
        }
        if (mask & 2) != 0 {
            match rng.next_usize(3) {
                0 => oy_b = oy_a,
                1 => oy_b = oy_a + sy_a - sy_b,
                _ => {
                    oy_b = oy_a;
                    sy_b = sy_a;
                }
            }
        }
        if (mask & 4) != 0 {
            match rng.next_usize(3) {
                0 => oz_b = oz_a,
                1 => oz_b = oz_a + sz_a - sz_b,
                _ => {
                    oz_b = oz_a;
                    sz_b = sz_a;
                }
            }
        }

        // Exact opposite-face touching on every 10th case (shared face with positive area).
        let is_face_touch = case % 10 == 0;
        if is_face_touch {
            // Ensure positive overlap on the other 2 axes so the touch is a 2D face, not an edge.
            ox_b = ox_a;
            oy_b = oy_a;
            oz_b = oz_a;
            match rng.next_usize(3) {
                0 => ox_b = ox_a + sx_a,
                1 => oy_b = oy_a + sy_a,
                _ => oz_b = oz_a + sz_a,
            }
        }

        let (ma, sa) = make_box_model([ox_a, oy_a, oz_a], [sx_a, sy_a, sz_a])?;
        let (mb, sb) = make_box_model([ox_b, oy_b, oz_b], [sx_b, sy_b, sz_b])?;
        let vols =
            check_boolean_triple(&format!("coplanar[{case}]"), &ma, sa, &mb, sb, 1e-9, false)?;
        if is_face_touch {
            assert_eq!(vols.vol_i, 0.0);
            assert!((vols.vol_d - vols.vol_a).abs() < 1e-9);
            if let Some(vu) = vols.vol_u {
                assert!((vu - (vols.vol_a + vols.vol_b)).abs() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn fuzz_gate_200_touching_and_disjoint_boxes() -> Result<(), BrepError> {
    let mut rng = SplitMix64::new(0xCADE_2026_0003);
    for case in 0..200 {
        let ox_a = rng.grid_f64(-16, 16);
        let oy_a = rng.grid_f64(-16, 16);
        let oz_a = rng.grid_f64(-16, 16);
        let sx_a = rng.grid_f64(8, 32);
        let sy_a = rng.grid_f64(8, 32);
        let sz_a = rng.grid_f64(8, 32);
        let sx_b = rng.grid_f64(8, 32);
        let sy_b = rng.grid_f64(8, 32);
        let sz_b = rng.grid_f64(8, 32);

        let (ob, is_non_manifold_touch) = match case % 3 {
            0 => {
                let gap = rng.grid_f64(2, 24);
                let ob = match rng.next_usize(3) {
                    0 => [ox_a + sx_a + gap, oy_a, oz_a],
                    1 => [ox_a, oy_a + sy_a + gap, oz_a],
                    _ => [ox_a, oy_a, oz_a + sz_a + gap],
                };
                (ob, false)
            }
            1 => {
                let ob = match rng.next_usize(3) {
                    0 => [ox_a + sx_a, oy_a + sy_a, oz_a + rng.grid_f64(0, 4)],
                    1 => [ox_a + sx_a, oy_a + rng.grid_f64(0, 4), oz_a + sz_a],
                    _ => [ox_a + rng.grid_f64(0, 4), oy_a + sy_a, oz_a + sz_a],
                };
                (ob, true)
            }
            _ => ([ox_a + sx_a, oy_a + sy_a, oz_a + sz_a], true),
        };

        let (ma, sa) = make_box_model([ox_a, oy_a, oz_a], [sx_a, sy_a, sz_a])?;
        let (mb, sb) = make_box_model(ob, [sx_b, sy_b, sz_b])?;
        let vols = check_boolean_triple(
            &format!("touch_or_disjoint[{case}]"),
            &ma,
            sa,
            &mb,
            sb,
            1e-9,
            is_non_manifold_touch,
        )?;
        assert_eq!(vols.vol_i, 0.0);
        assert!((vols.vol_d - vols.vol_a).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn fuzz_gate_150_nested_contained_boxes() -> Result<(), BrepError> {
    let mut rng = SplitMix64::new(0xCADE_2026_0004);
    for case in 0..150 {
        let ox_a = rng.grid_f64(-16, 16);
        let oy_a = rng.grid_f64(-16, 16);
        let oz_a = rng.grid_f64(-16, 16);
        let sx_a = rng.grid_f64(24, 64);
        let sy_a = rng.grid_f64(24, 64);
        let sz_a = rng.grid_f64(24, 64);

        let strictly_inside = case % 2 == 0;
        let (mx, my, mz) = if strictly_inside {
            (rng.grid_f64(2, 6), rng.grid_f64(2, 6), rng.grid_f64(2, 6))
        } else {
            (
                if rng.next_usize(2) == 0 {
                    0.0
                } else {
                    rng.grid_f64(2, 6)
                },
                if rng.next_usize(2) == 0 {
                    0.0
                } else {
                    rng.grid_f64(2, 6)
                },
                if rng.next_usize(2) == 0 {
                    0.0
                } else {
                    rng.grid_f64(2, 6)
                },
            )
        };

        let sx_b = (sx_a - 2.0 * mx).max(0.25);
        let sy_b = (sy_a - 2.0 * my).max(0.25);
        let sz_b = (sz_a - 2.0 * mz).max(0.25);

        let (ma, sa) = make_box_model([ox_a, oy_a, oz_a], [sx_a, sy_a, sz_a])?;
        let (mb, sb) = make_box_model([ox_a + mx, oy_a + my, oz_a + mz], [sx_b, sy_b, sz_b])?;
        let vols = check_boolean_triple(&format!("nested[{case}]"), &ma, sa, &mb, sb, 1e-9, false)?;
        assert!((vols.vol_i - vols.vol_b).abs() < 1e-9);
        assert!((vols.vol_d - (vols.vol_a - vols.vol_b)).abs() < 1e-9);
        if let Some(vu) = vols.vol_u {
            assert!((vu - vols.vol_a).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
fn fuzz_gate_150_swept_and_lofted_box_cuts() -> Result<(), BrepError> {
    let mut rng = SplitMix64::new(0xCADE_2026_0005);
    for case in 0..150 {
        let (ma, sa) = if case % 2 == 0 {
            let w = rng.grid_f64(16, 32);
            let h = rng.grid_f64(16, 32);
            let profile = vec![
                [-0.5 * w, -0.5 * h],
                [0.5 * w, -0.5 * h],
                [0.5 * w, 0.5 * h],
                [-0.5 * w, 0.5 * h],
            ];
            let len = rng.grid_f64(24, 48);
            let bend_x = if case % 4 == 0 {
                0.0
            } else {
                rng.grid_f64(-6, 6)
            };
            let bend_y = if case % 4 == 0 {
                0.0
            } else {
                rng.grid_f64(-6, 6)
            };
            let spine = vec![
                [0.0, 0.0, 0.0],
                [0.5 * bend_x, 0.5 * bend_y, 0.5 * len],
                [bend_x, bend_y, len],
            ];
            sweep_solid(&SweepSpec {
                profile_2d: profile,
                spine_3d: spine,
                closed_spine: false,
            })?
        } else {
            let w0 = rng.grid_f64(16, 32);
            let h0 = rng.grid_f64(16, 32);
            let w1 = rng.grid_f64(10, 24);
            let h1 = rng.grid_f64(10, 24);
            let dx = rng.grid_f64(-4, 4);
            let dy = rng.grid_f64(-4, 4);
            let z_top = rng.grid_f64(24, 48);
            let s0 = vec![
                [-0.5 * w0, -0.5 * h0, 0.0],
                [0.5 * w0, -0.5 * h0, 0.0],
                [0.5 * w0, 0.5 * h0, 0.0],
                [-0.5 * w0, 0.5 * h0, 0.0],
            ];
            let s1 = vec![
                [dx - 0.5 * w1, dy - 0.5 * h1, z_top],
                [dx + 0.5 * w1, dy - 0.5 * h1, z_top],
                [dx + 0.5 * w1, dy + 0.5 * h1, z_top],
                [dx - 0.5 * w1, dy + 0.5 * h1, z_top],
            ];
            loft_solid(&LoftSpec {
                sections: vec![s0, s1],
            })?
        };

        // Cutter box guaranteed to overlap the core of the swept/lofted solid.
        let bx = rng.range_f64(-0.35, 0.15);
        let by = rng.range_f64(-0.35, 0.15);
        let bz = rng.range_f64(0.25, 0.75);
        let bsx = rng.range_f64(0.5, 1.5);
        let bsy = rng.range_f64(0.5, 1.5);
        let bsz = rng.range_f64(0.5, 1.2);
        let (mb, sb) = make_box_model([bx, by, bz], [bsx, bsy, bsz])?;

        let vols = check_boolean_triple(
            &format!("sweep_loft_cut[{case}]"),
            &ma,
            sa,
            &mb,
            sb,
            1e-7,
            false,
        )?;
        assert!(vols.vol_i > 0.0, "sweep_loft_cut[{case}] had zero overlap");
        assert!(vols.vol_u.is_some());
    }
    Ok(())
}
