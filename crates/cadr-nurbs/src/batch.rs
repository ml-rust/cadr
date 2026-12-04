//! Multi-backend GPU/CPU batch evaluation and grid tessellation via `numr::Runtime`.

use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, NormalizationOps, ShapeOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::basis::{basis_funs_into, ders_basis_funs, find_span, find_span_named};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::surface::NurbsSurface;

const NORMAL_L2_EPS: f32 = 1e-12;

/// Tessellated surface mesh stored on a `numr::Runtime` device.
#[derive(Debug, Clone)]
pub struct SurfaceMesh<R: Runtime> {
    /// Vertex positions of shape `[samples_u * samples_v, 3]` in row-major `(u, v)` order.
    pub positions: Tensor<R>,
    /// Safe clamped unit normals of shape `[samples_u * samples_v, 3]` matching `positions`.
    pub normals: Tensor<R>,
    /// Counter-clockwise triangle indices of shape `[2*(Su-1)*(Sv-1), 3]` (`I32`).
    pub indices: Tensor<R>,
    /// Number of samples along `u`.
    pub samples_u: usize,
    /// Number of samples along `v`.
    pub samples_v: usize,
}

/// Evaluates a NURBS curve at `params_u` on `client` in floating-point `dtype` (`F64` or `F32`).
///
/// Returns a tensor of shape `[params_u.len(), 3]`.
pub fn eval_curve_batch<R: Runtime<DType = DType>>(
    client: &R::Client,
    curve: &NurbsCurve,
    params_u: &[f64],
    dtype: DType,
) -> Result<Tensor<R>, NurbsError>
where
    R::Client: TensorOps<R>,
{
    check_compute_float_dtype::<R>(dtype)?;
    if params_u.is_empty() {
        return Ok(Tensor::<R>::empty(&[0, 3], dtype, client.device())?);
    }

    let m = params_u.len();
    let n = curve.num_control_points();
    let p = curve.degree();
    let knots = curve.knots();

    let total = m.checked_mul(n).ok_or_else(|| {
        NurbsError::InvalidDefinition("curve batch basis matrix overflows usize".to_string())
    })?;
    let mut basis_f64 = vec![0.0f64; total];
    let mut left = vec![0.0f64; p + 1];
    let mut right = vec![0.0f64; p + 1];
    for (row, &u) in params_u.iter().enumerate() {
        let span = find_span(n, p, u, knots)?;
        let base = row * n + (span - p);
        basis_funs_into(
            span,
            u,
            p,
            knots,
            &mut basis_f64[base..=base + p],
            &mut left,
            &mut right,
        )?;
    }

    let b_tensor = upload_float_slice::<R>(&basis_f64, &[m, n], dtype, client.device())?;
    let p_tensor = upload_float_slice::<R>(
        curve.control_points().as_flattened(),
        &[n, 4],
        dtype,
        client.device(),
    )?;
    let cw = client.matmul(&b_tensor, &p_tensor)?;
    let (positions, _) = project_homogeneous_batch(client, &cw)?;
    Ok(positions)
}

/// Tessellates a NURBS surface on a uniform `samples_u x samples_v` grid on device `client`.
///
/// Contracts `[B_u; dB_u]` and `[B_v; dB_v]` through two 2D `matmul` dispatches, evaluates
/// rational positions, partial derivatives, cross products, and safe clamped unit normals,
/// and uploads `I32` counter-clockwise triangle indices.
pub fn tessellate_surface_grid<R: Runtime<DType = DType>>(
    client: &R::Client,
    surface: &NurbsSurface,
    samples_u: usize,
    samples_v: usize,
    dtype: DType,
) -> Result<SurfaceMesh<R>, NurbsError>
where
    R::Client: TensorOps<R>,
{
    check_compute_float_dtype::<R>(dtype)?;
    if samples_u < 2 || samples_v < 2 {
        return Err(NurbsError::InvalidDefinition(format!(
            "tessellation grid requires at least 2 samples per axis, got ({samples_u}, {samples_v})"
        )));
    }
    let num_verts = samples_u.checked_mul(samples_v).ok_or_else(|| {
        NurbsError::InvalidDefinition("tessellation vertex count overflows usize".to_string())
    })?;
    if num_verts > i32::MAX as usize {
        return Err(NurbsError::InvalidDefinition(format!(
            "tessellation vertex count {num_verts} exceeds i32 index limit"
        )));
    }

    let u_params = linspace_domain(surface.domain_u(), samples_u);
    let v_params = linspace_domain(surface.domain_v(), samples_v);

    let nu = surface.num_u();
    let nv = surface.num_v();
    let mu_data = build_basis_and_deriv_matrix(
        &u_params,
        nu,
        surface.degree_u(),
        surface.knots_u(),
        "u",
        false,
    )?;
    let mv_t_data = build_basis_and_deriv_matrix(
        &v_params,
        nv,
        surface.degree_v(),
        surface.knots_v(),
        "v",
        true,
    )?;

    let device = client.device();
    let mu = upload_float_slice::<R>(&mu_data, &[2 * samples_u, nu], dtype, device)?;
    let mv_t = upload_float_slice::<R>(&mv_t_data, &[nv, 2 * samples_v], dtype, device)?;
    let p_h = upload_float_slice::<R>(
        surface.control_points().as_flattened(),
        &[nu, nv * 4],
        dtype,
        device,
    )?;

    // Two 2D matmuls avoid WebGPU's 3D batch-dimension dispatch limits.
    let t1 = client.matmul(&mu, &p_h)?;
    let t1_perm = t1
        .reshape(&[2 * samples_u, nv, 4])?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(&[2 * samples_u * 4, nv])?;
    let t2 = client.matmul(&t1_perm, &mv_t)?;

    let h00 = extract_surface_component(&t2, 0, 0, samples_u, samples_v)?;
    let h10 = extract_surface_component(&t2, 1, 0, samples_u, samples_v)?;
    let h01 = extract_surface_component(&t2, 0, 1, samples_u, samples_v)?;

    let (positions, w00) = project_homogeneous_batch(client, &h00)?;
    let ds_du = rational_first_derivative(client, &h10, &positions, &w00)?;
    let ds_dv = rational_first_derivative(client, &h01, &positions, &w00)?;
    let cross = cross_product_batch(client, &ds_du, &ds_dv)?;
    let normals = client.l2_normalize(&cross, -1, NORMAL_L2_EPS)?;

    let (idx_data, num_tris) = build_grid_indices(samples_u, samples_v);
    let indices = Tensor::<R>::from_slice(&idx_data, &[num_tris, 3], device)?;

    Ok(SurfaceMesh {
        positions,
        normals,
        indices,
        samples_u,
        samples_v,
    })
}

fn check_compute_float_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<(), NurbsError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(NurbsError::UnsupportedDType {
            dtype,
            runtime: R::name(),
        });
    }
    Ok(())
}

fn upload_float_slice<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, NurbsError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        _ => Err(NurbsError::UnsupportedDType {
            dtype,
            runtime: R::name(),
        }),
    }
}

fn linspace_domain(domain: (f64, f64), samples: usize) -> Vec<f64> {
    let (lo, hi) = domain;
    let denom = (samples - 1) as f64;
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        if i == samples - 1 {
            out.push(hi);
        } else {
            out.push(lo + (hi - lo) * ((i as f64) / denom));
        }
    }
    out
}

fn build_basis_and_deriv_matrix(
    params: &[f64],
    num_ctrl: usize,
    degree: usize,
    knots: &[f64],
    param_name: &'static str,
    transpose: bool,
) -> Result<Vec<f64>, NurbsError> {
    let m = params.len();
    let mut out = vec![0.0f64; 2 * m * num_ctrl];
    let stride = if transpose { 2 * m } else { num_ctrl };

    for (sample_idx, &param) in params.iter().enumerate() {
        let span = find_span_named(num_ctrl, degree, param, knots, param_name)?;
        let ders = ders_basis_funs(span, param, degree, 1, knots)?;
        let ctrl_base = span - degree;

        for k in 0..=degree {
            let col = ctrl_base + k;
            if transpose {
                out[col * stride + sample_idx] = ders[0][k];
                out[col * stride + (m + sample_idx)] = ders[1][k];
            } else {
                out[sample_idx * stride + col] = ders[0][k];
                out[(m + sample_idx) * stride + col] = ders[1][k];
            }
        }
    }

    Ok(out)
}

fn extract_surface_component<R: Runtime>(
    t2: &Tensor<R>,
    row_block: usize,
    col_block: usize,
    samples_u: usize,
    samples_v: usize,
) -> Result<Tensor<R>, NurbsError> {
    let su4 = samples_u * 4;
    let block = t2
        .narrow(0, row_block * su4, su4)?
        .narrow(1, col_block * samples_v, samples_v)?
        .contiguous()?;
    let grid = block
        .reshape(&[samples_u, 4, samples_v])?
        .transpose(1, 2)?
        .contiguous()?;
    Ok(grid.reshape(&[samples_u * samples_v, 4])?)
}

fn project_homogeneous_batch<R: Runtime>(
    client: &R::Client,
    hw: &Tensor<R>,
) -> Result<(Tensor<R>, Tensor<R>), NurbsError>
where
    R::Client: TensorOps<R>,
{
    let xyz = hw.narrow(1, 0, 3)?.contiguous()?;
    let w = hw.narrow(1, 3, 1)?.contiguous()?;
    let positions = client.div(&xyz, &w)?;
    Ok((positions, w))
}

fn rational_first_derivative<R: Runtime>(
    client: &R::Client,
    dh: &Tensor<R>,
    positions: &Tensor<R>,
    w0: &Tensor<R>,
) -> Result<Tensor<R>, NurbsError>
where
    R::Client: TensorOps<R>,
{
    let da = dh.narrow(1, 0, 3)?.contiguous()?;
    let dw = dh.narrow(1, 3, 1)?.contiguous()?;
    let dw_pos = client.mul(&dw, positions)?;
    let num = client.sub(&da, &dw_pos)?;
    Ok(client.div(&num, w0)?)
}

fn cross_product_batch<R: Runtime>(
    client: &R::Client,
    a: &Tensor<R>,
    b: &Tensor<R>,
) -> Result<Tensor<R>, NurbsError>
where
    R::Client: TensorOps<R>,
{
    let ax = a.narrow(1, 0, 1)?.contiguous()?;
    let ay = a.narrow(1, 1, 1)?.contiguous()?;
    let az = a.narrow(1, 2, 1)?.contiguous()?;
    let bx = b.narrow(1, 0, 1)?.contiguous()?;
    let by = b.narrow(1, 1, 1)?.contiguous()?;
    let bz = b.narrow(1, 2, 1)?.contiguous()?;

    let cx = client.sub(&client.mul(&ay, &bz)?, &client.mul(&az, &by)?)?;
    let cy = client.sub(&client.mul(&az, &bx)?, &client.mul(&ax, &bz)?)?;
    let cz = client.sub(&client.mul(&ax, &by)?, &client.mul(&ay, &bx)?)?;

    Ok(client.cat(&[&cx, &cy, &cz], 1)?)
}

fn build_grid_indices(samples_u: usize, samples_v: usize) -> (Vec<i32>, usize) {
    let num_tris = 2 * (samples_u - 1) * (samples_v - 1);
    let mut indices = Vec::with_capacity(num_tris * 3);
    for iu in 0..(samples_u - 1) {
        for jv in 0..(samples_v - 1) {
            let v00 = (iu * samples_v + jv) as i32;
            let v10 = ((iu + 1) * samples_v + jv) as i32;
            let v01 = (iu * samples_v + jv + 1) as i32;
            let v11 = ((iu + 1) * samples_v + jv + 1) as i32;
            indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    (indices, num_tris)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{eval_curve_batch, tessellate_surface_grid};
    use crate::curve::{NurbsCurve, cross3, dot3, norm3, sub3};
    use crate::error::NurbsError;
    use crate::surface::NurbsSurface;

    #[test]
    fn eval_curve_batch_f64_f32_parity_empty_and_errors() -> Result<(), NurbsError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let arc = NurbsCurve::circle_arc(
            [1.0, -2.0, 0.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            2.25,
            0.25,
            1.6 * PI,
        )?;

        let params: Vec<f64> = (0..=24).map(|i| (i as f64) / 24.0).collect();

        let out_f64 = eval_curve_batch::<CpuRuntime>(&client, &arc, &params, DType::F64)?;
        assert_eq!(out_f64.shape(), &[25, 3]);
        let vals_f64: Vec<f64> = out_f64.try_to_vec()?;
        for (idx, &u) in params.iter().enumerate() {
            let expected = arc.eval(u)?;
            let got = [
                vals_f64[3 * idx],
                vals_f64[3 * idx + 1],
                vals_f64[3 * idx + 2],
            ];
            assert!(norm3(sub3(got, expected)) < 1e-12);
        }

        let out_f32 = eval_curve_batch::<CpuRuntime>(&client, &arc, &params, DType::F32)?;
        assert_eq!(out_f32.shape(), &[25, 3]);
        let vals_f32: Vec<f32> = out_f32.try_to_vec()?;
        for (idx, &u) in params.iter().enumerate() {
            let expected = arc.eval(u)?;
            let got = [
                f64::from(vals_f32[3 * idx]),
                f64::from(vals_f32[3 * idx + 1]),
                f64::from(vals_f32[3 * idx + 2]),
            ];
            assert!(norm3(sub3(got, expected)) < 1e-5);
        }

        let empty_f64 = eval_curve_batch::<CpuRuntime>(&client, &arc, &[], DType::F64)?;
        assert_eq!(empty_f64.shape(), &[0, 3]);
        let empty_f32 = eval_curve_batch::<CpuRuntime>(&client, &arc, &[], DType::F32)?;
        assert_eq!(empty_f32.shape(), &[0, 3]);

        assert!(matches!(
            eval_curve_batch::<CpuRuntime>(&client, &arc, &[1.5], DType::F64),
            Err(NurbsError::ParameterOutOfDomain { param: "u", .. })
        ));
        assert!(matches!(
            eval_curve_batch::<CpuRuntime>(&client, &arc, &[0.5], DType::I32),
            Err(NurbsError::UnsupportedDType {
                dtype: DType::I32,
                ..
            })
        ));
        assert!(matches!(
            eval_curve_batch::<CpuRuntime>(&client, &arc, &[0.5], DType::F16),
            Err(NurbsError::UnsupportedDType {
                dtype: DType::F16,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn tessellate_sphere_poles_stay_finite_and_match_f64_f32() -> Result<(), NurbsError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let center = [0.5, -1.0, 0.25];
        let meridian = NurbsCurve::circle_arc(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            2.25,
            -FRAC_PI_2,
            PI,
        )?;
        let sphere = NurbsSurface::revolve_curve(&meridian, center, [0.0, 0.0, 1.0], TAU)?;
        let su = 17usize;
        let sv = 25usize;

        let mesh_f64 = tessellate_surface_grid::<CpuRuntime>(&client, &sphere, su, sv, DType::F64)?;
        assert_eq!(mesh_f64.samples_u, su);
        assert_eq!(mesh_f64.samples_v, sv);
        assert_eq!(mesh_f64.positions.shape(), &[su * sv, 3]);
        assert_eq!(mesh_f64.normals.shape(), &[su * sv, 3]);
        assert_eq!(mesh_f64.indices.shape(), &[2 * (su - 1) * (sv - 1), 3]);
        assert_eq!(mesh_f64.indices.dtype(), DType::I32);

        let pos_f64: Vec<f64> = mesh_f64.positions.try_to_vec()?;
        let nrm_f64: Vec<f64> = mesh_f64.normals.try_to_vec()?;
        assert!(pos_f64.iter().all(|v| v.is_finite()));
        assert!(nrm_f64.iter().all(|v| v.is_finite()));

        for iu in 0..su {
            let u = (iu as f64) / ((su - 1) as f64);
            for iv in 0..sv {
                let v = (iv as f64) / ((sv - 1) as f64);
                let idx = iu * sv + iv;
                let p = [pos_f64[3 * idx], pos_f64[3 * idx + 1], pos_f64[3 * idx + 2]];
                let n = [nrm_f64[3 * idx], nrm_f64[3 * idx + 1], nrm_f64[3 * idx + 2]];
                assert!(norm3(sub3(p, sphere.eval(u, v)?)) < 1e-12);
                if iu > 0 && iu + 1 < su {
                    assert!(norm3(sub3(n, sphere.normal(u, v)?)) < 1e-12);
                } else {
                    assert!(norm3(n) <= 1.0 + 1e-12);
                }
            }
        }

        let mesh_f32 = tessellate_surface_grid::<CpuRuntime>(&client, &sphere, su, sv, DType::F32)?;
        let pos_f32: Vec<f32> = mesh_f32.positions.try_to_vec()?;
        let nrm_f32: Vec<f32> = mesh_f32.normals.try_to_vec()?;
        assert!(pos_f32.iter().all(|v| v.is_finite()));
        assert!(nrm_f32.iter().all(|v| v.is_finite()));

        for iu in 0..su {
            let u = (iu as f64) / ((su - 1) as f64);
            for iv in 0..sv {
                let v = (iv as f64) / ((sv - 1) as f64);
                let idx = iu * sv + iv;
                let p = [
                    f64::from(pos_f32[3 * idx]),
                    f64::from(pos_f32[3 * idx + 1]),
                    f64::from(pos_f32[3 * idx + 2]),
                ];
                let n = [
                    f64::from(nrm_f32[3 * idx]),
                    f64::from(nrm_f32[3 * idx + 1]),
                    f64::from(nrm_f32[3 * idx + 2]),
                ];
                assert!(norm3(sub3(p, sphere.eval(u, v)?)) < 1e-5);
                if iu > 0 && iu + 1 < su {
                    assert!(norm3(sub3(n, sphere.normal(u, v)?)) < 1e-5);
                }
            }
        }

        let tris: Vec<i32> = mesh_f64.indices.try_to_vec()?;
        let num_verts = (su * sv) as i32;
        assert!(tris.iter().all(|&i| i >= 0 && i < num_verts));
        // Check CCW triangle orientation matches surface normals on non-pole interior bands.
        for tri in tris.as_chunks::<3>().0 {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 / sv == 0 || i0 / sv == su - 1 || i1 / sv == su - 1 || i2 / sv == su - 1 {
                continue;
            }
            let p0 = [pos_f64[3 * i0], pos_f64[3 * i0 + 1], pos_f64[3 * i0 + 2]];
            let p1 = [pos_f64[3 * i1], pos_f64[3 * i1 + 1], pos_f64[3 * i1 + 2]];
            let p2 = [pos_f64[3 * i2], pos_f64[3 * i2 + 1], pos_f64[3 * i2 + 2]];
            let tri_n = cross3(sub3(p1, p0), sub3(p2, p0));
            let n0 = [nrm_f64[3 * i0], nrm_f64[3 * i0 + 1], nrm_f64[3 * i0 + 2]];
            assert!(dot3(tri_n, n0) > 0.0);
        }

        Ok(())
    }

    #[test]
    fn tessellate_torus_and_rejects_invalid_grid_and_dtype() -> Result<(), NurbsError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let meridian = NurbsCurve::circle_arc(
            [3.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            0.0,
            TAU,
        )?;
        let torus = NurbsSurface::revolve_curve(&meridian, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU)?;
        let su = 13usize;
        let sv = 17usize;

        let mesh_f64 = tessellate_surface_grid::<CpuRuntime>(&client, &torus, su, sv, DType::F64)?;
        let mesh_f32 = tessellate_surface_grid::<CpuRuntime>(&client, &torus, su, sv, DType::F32)?;
        let pos64: Vec<f64> = mesh_f64.positions.try_to_vec()?;
        let nrm64: Vec<f64> = mesh_f64.normals.try_to_vec()?;
        let pos32: Vec<f32> = mesh_f32.positions.try_to_vec()?;
        let nrm32: Vec<f32> = mesh_f32.normals.try_to_vec()?;

        for iu in 0..su {
            let u = (iu as f64) / ((su - 1) as f64);
            for iv in 0..sv {
                let v = (iv as f64) / ((sv - 1) as f64);
                let idx = iu * sv + iv;
                let expected_p = torus.eval(u, v)?;
                let expected_n = torus.normal(u, v)?;
                let p64 = [pos64[3 * idx], pos64[3 * idx + 1], pos64[3 * idx + 2]];
                let n64 = [nrm64[3 * idx], nrm64[3 * idx + 1], nrm64[3 * idx + 2]];
                let p32 = [
                    f64::from(pos32[3 * idx]),
                    f64::from(pos32[3 * idx + 1]),
                    f64::from(pos32[3 * idx + 2]),
                ];
                let n32 = [
                    f64::from(nrm32[3 * idx]),
                    f64::from(nrm32[3 * idx + 1]),
                    f64::from(nrm32[3 * idx + 2]),
                ];
                assert!(norm3(sub3(p64, expected_p)) < 1e-12);
                assert!(norm3(sub3(n64, expected_n)) < 1e-12);
                assert!(norm3(sub3(p32, expected_p)) < 1e-5);
                assert!(norm3(sub3(n32, expected_n)) < 1e-5);
            }
        }

        assert!(matches!(
            tessellate_surface_grid::<CpuRuntime>(&client, &torus, 1, 4, DType::F64),
            Err(NurbsError::InvalidDefinition(_))
        ));
        assert!(matches!(
            tessellate_surface_grid::<CpuRuntime>(&client, &torus, 4, 1, DType::F64),
            Err(NurbsError::InvalidDefinition(_))
        ));
        assert!(matches!(
            tessellate_surface_grid::<CpuRuntime>(&client, &torus, 4, 4, DType::I32),
            Err(NurbsError::UnsupportedDType {
                dtype: DType::I32,
                ..
            })
        ));
        assert!(matches!(
            tessellate_surface_grid::<CpuRuntime>(&client, &torus, 4, 4, DType::F16),
            Err(NurbsError::UnsupportedDType {
                dtype: DType::F16,
                ..
            })
        ));
        assert!(matches!(
            tessellate_surface_grid::<CpuRuntime>(&client, &torus, 4, 4, DType::Bool),
            Err(NurbsError::UnsupportedDType { dtype: DType::Bool, runtime })
                if runtime == CpuRuntime::name()
        ));
        Ok(())
    }
}
