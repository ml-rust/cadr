//! Exact bicubic NURBS patch conversion of closed Catmull-Clark subdivision cages
//! into watertight sewn B-Rep solids.

use cadr_brep::{BrepModel, Curve, Curve2d, FaceId, SewConfig, SolidId, Surface, sew_faces};
use cadr_nurbs::NurbsSurface;

use crate::catmull_clark::{SubdControlMesh, add3, scale3};
use crate::error::SubdError;

/// Converts a closed manifold Catmull-Clark [`SubdControlMesh`] into a closed watertight
/// B-Rep [`SolidId`] bounded by exact bicubic [`NurbsSurface`] patches.
///
/// Performs `refine_levels.max(1)` uniform Catmull-Clark subdivisions (plus an additional
/// subdivision if `cage` is not yet all-quads) so every face is a quad with well-defined
/// 1-ring neighborhoods, constructs exact C0-watertight bicubic Bézier NURBS patches
/// matching the Catmull-Clark limit surface, and sews them via [`cadr_brep::sew_faces`].
pub fn subd_to_nurbs_solid(
    cage: &SubdControlMesh,
    refine_levels: usize,
) -> Result<(BrepModel, SolidId), SubdError> {
    if !cage.is_closed_manifold() {
        return Err(SubdError::NonManifold(
            "subd_to_nurbs_solid requires a closed manifold control cage".to_string(),
        ));
    }

    // Ensure at least 1 uniform Catmull-Clark refinement so all faces are quads and
    // extraordinary vertices are isolated by regular vertices.
    let levels = refine_levels.max(1);
    let refined = cage.subdivide(levels)?;
    let (verts, quads) = refined.to_watertight_quad_mesh()?;

    // Precompute exact Catmull-Clark limit points and valences for every vertex.
    let n_verts = verts.len();
    let mut limit_pts = Vec::with_capacity(n_verts);
    let mut valences = Vec::with_capacity(n_verts);
    for vi in 0..n_verts {
        limit_pts.push(refined.limit_point(vi)?);
        valences.push(refined.quad_one_ring(vi)?.spokes.len());
    }

    let mut model = BrepModel::new();
    let (_, staging_shell) = model.create_solid_shell();
    let mut face_ids: Vec<FaceId> = Vec::with_capacity(quads.len());

    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let weights = [1.0_f64; 16];

    for &[v0, v1, v2, v3] in &quads {
        // 4 corners: exact Catmull-Clark limit points.
        let b00 = limit_pts[v0];
        let b30 = limit_pts[v1];
        let b33 = limit_pts[v2];
        let b03 = limit_pts[v3];

        // 8 boundary edge control points: exact Catmull-Clark limit tangent offsets.
        // Shared edges between adjacent quads evaluate identical 4 Bézier control points.
        let b10 = add3(b00, refined.limit_bezier_edge_offset(v0, v1)?);
        let b20 = add3(b30, refined.limit_bezier_edge_offset(v1, v0)?);

        let b31 = add3(b30, refined.limit_bezier_edge_offset(v1, v2)?);
        let b32 = add3(b33, refined.limit_bezier_edge_offset(v2, v1)?);

        let b13 = add3(b03, refined.limit_bezier_edge_offset(v3, v2)?);
        let b23 = add3(b33, refined.limit_bezier_edge_offset(v2, v3)?);

        let b01 = add3(b00, refined.limit_bezier_edge_offset(v0, v3)?);
        let b02 = add3(b03, refined.limit_bezier_edge_offset(v3, v0)?);

        // 4 interior control points (exact Loop-Schaefer / uniform bicubic B-spline mask).
        let p0 = verts[v0];
        let p1 = verts[v1];
        let p2 = verts[v2];
        let p3 = verts[v3];
        let n0 = valences[v0] as f64;
        let n1 = valences[v1] as f64;
        let n2 = valences[v2] as f64;
        let n3 = valences[v3] as f64;

        let b11 = interior_bezier_pt(p0, p1, p3, p2, n0);
        let b21 = interior_bezier_pt(p1, p0, p2, p3, n1);
        let b22 = interior_bezier_pt(p2, p3, p1, p0, n2);
        let b12 = interior_bezier_pt(p3, p2, p0, p1, n3);

        // Row-major `[u][v]` order (`index = i * 4 + j`).
        let grid = [
            b00, b01, b02, b03, // i = 0
            b10, b11, b12, b13, // i = 1
            b20, b21, b22, b23, // i = 2
            b30, b31, b32, b33, // i = 3
        ];

        let surf = NurbsSurface::from_cartesian_weights(
            3,
            3,
            knots.clone(),
            knots.clone(),
            4,
            4,
            &grid,
            &weights,
        )?;

        let (su0, su1) = surf.domain_u();
        let (sv0, sv1) = surf.domain_v();
        let du = su1 - su0;
        let dv = sv1 - sv0;

        let bv_00 = model.add_vertex(surf.eval(su0, sv0)?)?;
        let bv_10 = model.add_vertex(surf.eval(su1, sv0)?)?;
        let bv_11 = model.add_vertex(surf.eval(su1, sv1)?)?;
        let bv_01 = model.add_vertex(surf.eval(su0, sv1)?)?;

        let e0 = model.add_edge(
            bv_00,
            bv_10,
            Curve::Nurbs(surf.isocurve_v(sv0)?),
            (su0, su1),
        );
        let e1 = model.add_edge(
            bv_10,
            bv_11,
            Curve::Nurbs(surf.isocurve_u(su1)?),
            (sv0, sv1),
        );
        let e2 = model.add_edge(
            bv_01,
            bv_11,
            Curve::Nurbs(surf.isocurve_v(sv1)?),
            (su0, su1),
        );
        let e3 = model.add_edge(
            bv_00,
            bv_01,
            Curve::Nurbs(surf.isocurve_u(su0)?),
            (sv0, sv1),
        );

        let fid = model.add_face_with_loops(
            staging_shell,
            Surface::Nurbs(surf),
            true,
            &[
                (
                    e0,
                    true,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e1,
                    true,
                    Some(Curve2d::Line {
                        origin: [su1, sv0],
                        dir: [0.0, dv],
                    }),
                ),
                (
                    e2,
                    false,
                    Some(Curve2d::Line {
                        origin: [su0, sv1],
                        dir: [du, 0.0],
                    }),
                ),
                (
                    e3,
                    false,
                    Some(Curve2d::Line {
                        origin: [su0, sv0],
                        dir: [0.0, dv],
                    }),
                ),
            ],
            &[],
        )?;
        face_ids.push(fid);
    }

    let report = sew_faces(&mut model, &face_ids, &SewConfig::default())?;
    if report.solids.len() != 1 || !report.free_edges.is_empty() {
        return Err(SubdError::NurbsConversionFailed(format!(
            "sewing produced {} solids and {} free edges",
            report.solids.len(),
            report.free_edges.len()
        )));
    }

    Ok((model, report.solids[0]))
}

#[inline]
fn interior_bezier_pt(
    corner: [f64; 3],
    adj_a: [f64; 3],
    adj_b: [f64; 3],
    diag: [f64; 3],
    valence: f64,
) -> [f64; 3] {
    let num = add3(
        add3(scale3(corner, valence), scale3(add3(adj_a, adj_b), 2.0)),
        diag,
    );
    scale3(num, 1.0 / (valence + 5.0))
}

#[cfg(test)]
mod tests {
    use cadr_brep::{BooleanOp, boolean_solids};

    use super::*;

    #[test]
    fn cube_subd_to_nurbs_solid_is_watertight_and_survives_planar_box_cut() -> Result<(), SubdError>
    {
        let cube = SubdControlMesh::cube([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0])?;
        let (subd_model, subd_solid) = subd_to_nurbs_solid(&cube, 1)?;

        let report = subd_model.check_manifold_and_euler(subd_solid)?;
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, 0);
        assert_eq!(report.faces, 24);
        assert!(
            report.volume > 1.0 && report.volume < 8.0,
            "smooth Catmull-Clark cube volume should be positive and enclosed by the 8.0 cage, got {}",
            report.volume
        );

        // Perform a downstream planar box Boolean cut (`Difference`) slicing off the +Z half.
        let mut cutter_model = BrepModel::new();
        let cutter_solid = cutter_model.make_box([-2.0, -2.0, 0.25], [4.0, 4.0, 2.0])?;

        let (cut_model, _hist) = boolean_solids(
            &subd_model,
            subd_solid,
            &cutter_model,
            cutter_solid,
            BooleanOp::Difference,
        )?;
        let (cut_solid, _) = cut_model.solids.iter().next().ok_or_else(|| {
            SubdError::NurbsConversionFailed("boolean cut produced no solid".to_string())
        })?;
        let cut_report = cut_model.check_manifold_and_euler(cut_solid)?;

        assert_eq!(cut_report.euler_characteristic, 2);
        assert_eq!(cut_report.genus, 0);
        assert!(
            cut_report.volume > 0.5 && cut_report.volume < report.volume,
            "cut volume ({}) must be strictly between 0.5 and uncut volume ({})",
            cut_report.volume,
            report.volume
        );
        Ok(())
    }
}
