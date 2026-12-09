//! Generalized winding-number containment for triangle meshes.
//!
//! The winding number of a point is the sum of the signed solid angles its mesh triangles
//! subtend, divided by `4π`. Unlike ray-crossing parity it has no ray to graze an edge or
//! vertex, and it degrades smoothly on cracked or slightly open meshes: a missing triangle
//! only removes that triangle's share of the solid angle.

use std::f64::consts::PI;

use crate::error::BrepError;
use crate::surface::{cross3, dot3, norm3, sub3};

/// Distance from `p` to a triangle vertex at or below which the solid angle is undefined.
pub const WINDING_VERTEX_TOL: f64 = 1e-12;

/// Winding value returned when the query point coincides with a mesh vertex.
///
/// It is `f64::INFINITY`, so `w > 0.5` and `w.abs() > 0.5` both hold and a caller that
/// thresholds the value treats a point on a vertex as inside (the conservative choice for
/// clash and containment checks). Test for it with `w.is_infinite()` to handle it apart.
pub const WINDING_ON_VERTEX: f64 = f64::INFINITY;

/// Winding-number magnitude above which a point counts as inside.
const INSIDE_THRESHOLD: f64 = 0.5;

/// Signed solid angle of triangle `(a, b, c)` seen from `p`, or `None` when `p` is within
/// [`WINDING_VERTEX_TOL`] of a vertex.
///
/// Van Oosterom-Strackee: `tan(Ω / 2) = a·(b×c) / (|a||b||c| + (a·b)|c| + (b·c)|a| + (c·a)|b|)`
/// with `a, b, c` relative to `p`. Positive when the triangle is counter-clockwise seen from `p`.
fn triangle_solid_angle(p: [f64; 3], tri: [[f64; 3]; 3]) -> Option<f64> {
    let a = sub3(tri[0], p);
    let b = sub3(tri[1], p);
    let c = sub3(tri[2], p);
    let la = norm3(a);
    let lb = norm3(b);
    let lc = norm3(c);
    if la <= WINDING_VERTEX_TOL || lb <= WINDING_VERTEX_TOL || lc <= WINDING_VERTEX_TOL {
        return None;
    }
    let num = dot3(a, cross3(b, c));
    let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
    Some(2.0 * num.atan2(den))
}

/// Winding number of `p` over triangles given by their vertex coordinates.
///
/// Returns [`WINDING_ON_VERTEX`] when `p` coincides with any vertex. Shared by
/// [`winding_number`] and [`crate::bvh::TriangleBvh::winding_number`].
pub(crate) fn winding_of_triangles(
    p: [f64; 3],
    triangles: impl IntoIterator<Item = [[f64; 3]; 3]>,
) -> f64 {
    let mut omega = 0.0_f64;
    for tri in triangles {
        match triangle_solid_angle(p, tri) {
            Some(angle) => omega += angle,
            None => return WINDING_ON_VERTEX,
        }
    }
    omega / (4.0 * PI)
}

/// Generalized winding number of `p` with respect to an indexed triangle mesh.
///
/// Sums the signed Van Oosterom-Strackee solid angle of every triangle and divides by `4π`.
/// For a closed, outward-oriented (counter-clockwise from outside) shell the result is `1`
/// inside and `0` outside; an inward-oriented shell gives `-1` inside. Nested shells add, so
/// a point inside two same-oriented shells gets `2`, and a cavity shell oriented opposite to
/// its outer shell cancels to `0`. On a cracked or slightly open mesh the value drifts from
/// the integer only by the solid angle of the missing area, so thresholding at `0.5` stays
/// correct for small gaps. Rays play no part, so grazing edges and vertices does not matter.
///
/// # Points on the surface
///
/// - Within [`WINDING_VERTEX_TOL`] of any vertex the solid angle is undefined and the
///   function returns [`WINDING_ON_VERTEX`] (`f64::INFINITY`), which every `> 0.5` test reads
///   as inside. All indices are still checked first.
/// - On a face or edge interior the value is a jump discontinuity: expect a value between
///   the inside and outside integers (about `0.5` for a single shell), which may round either
///   way. Use a distance query when on-surface points need a definite answer.
/// - A non-finite `p` gives `NaN`.
///
/// Cost is `O(n)` in the triangle count.
///
/// # Errors
///
/// Returns [`BrepError::InvalidEntityId`] when a triangle references a vertex index outside
/// `positions`.
pub fn winding_number(
    p: [f64; 3],
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Result<f64, BrepError> {
    let mut omega = 0.0_f64;
    let mut on_vertex = false;
    for (tri_idx, &[ia, ib, ic]) in triangles.iter().enumerate() {
        let tri = [
            vertex(positions, tri_idx, ia)?,
            vertex(positions, tri_idx, ib)?,
            vertex(positions, tri_idx, ic)?,
        ];
        if on_vertex {
            continue;
        }
        match triangle_solid_angle(p, tri) {
            Some(angle) => omega += angle,
            None => on_vertex = true,
        }
    }
    if on_vertex {
        Ok(WINDING_ON_VERTEX)
    } else {
        Ok(omega / (4.0 * PI))
    }
}

/// Tests whether `p` lies inside an indexed triangle mesh by its generalized winding number.
///
/// Returns `true` when `|winding_number(p)| > 0.5`. Taking the magnitude makes the test
/// independent of shell orientation, so an inside-out mesh still contains its interior, while
/// an oppositely oriented cavity shell still excludes the cavity. Small cracks and grazing
/// configurations do not change the answer (see [`winding_number`]). A point on a vertex is
/// inside; a point on a face or edge interior may land either way. Cost is `O(n)`.
///
/// # Errors
///
/// Returns [`BrepError::InvalidEntityId`] when a triangle references a vertex index outside
/// `positions`.
pub fn point_inside_by_winding(
    p: [f64; 3],
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Result<bool, BrepError> {
    Ok(is_inside_winding(winding_number(p, positions, triangles)?))
}

/// Whether a winding value counts as inside (`|w| > 0.5`, so [`WINDING_ON_VERTEX`] is inside).
pub(crate) fn is_inside_winding(w: f64) -> bool {
    w.abs() > INSIDE_THRESHOLD
}

/// Position of vertex `idx` referenced by triangle `tri_idx`, or an index error.
fn vertex(positions: &[[f64; 3]], tri_idx: usize, idx: usize) -> Result<[f64; 3], BrepError> {
    positions.get(idx).copied().ok_or_else(|| {
        BrepError::InvalidEntityId(format!(
            "triangle {tri_idx} references vertex {idx}, but the mesh has {} positions",
            positions.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::TriangleBvh;
    use crate::collision::{DEFAULT_RAY_DIR, point_inside_closed_mesh};

    const TOL: f64 = 1e-12;

    /// Unit cube `[0, 1]^3`, outward-oriented, as indexed triangles.
    fn cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let positions: Vec<[f64; 3]> = (0..8_usize)
            .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
            .collect();
        let quads = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        let mut triangles = Vec::with_capacity(12);
        for [a, b, c, d] in quads {
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
        (positions, triangles)
    }

    /// Octahedron `|x| + |y| + |z| <= 1`, outward-oriented.
    fn octahedron() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let positions = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let mut triangles = Vec::with_capacity(8);
        for (x, sx) in [(0, 1), (1, -1)] {
            for (y, sy) in [(2, 1), (3, -1)] {
                for (z, sz) in [(4, 1), (5, -1)] {
                    if sx * sy * sz > 0 {
                        triangles.push([x, y, z]);
                    } else {
                        triangles.push([x, z, y]);
                    }
                }
            }
        }
        (positions, triangles)
    }

    fn winding(p: [f64; 3], positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
        winding_number(p, positions, triangles).unwrap_or(f64::NAN)
    }

    #[test]
    fn cube_centre_is_one_and_outside_is_zero() {
        let (pos, tris) = cube();
        assert!((winding([0.5, 0.5, 0.5], &pos, &tris) - 1.0).abs() < TOL);
        assert!((winding([0.3, 0.35, 0.6], &pos, &tris) - 1.0).abs() < TOL);
        assert!(winding([2.0, 0.5, 0.5], &pos, &tris).abs() < TOL);
        assert!(winding([-1.5, 3.0, 0.2], &pos, &tris).abs() < TOL);
        assert_eq!(
            point_inside_by_winding([0.5, 0.5, 0.5], &pos, &tris),
            Ok(true)
        );
        assert_eq!(
            point_inside_by_winding([2.0, 0.5, 0.5], &pos, &tris),
            Ok(false)
        );
    }

    #[test]
    fn cracked_cube_centre_stays_inside() {
        let (pos, tris) = cube();
        for skip in 0..tris.len() {
            let cracked: Vec<[usize; 3]> = tris
                .iter()
                .enumerate()
                .filter_map(|(i, &t)| (i != skip).then_some(t))
                .collect();
            let w = winding([0.5, 0.5, 0.5], &pos, &cracked);
            assert!(w > 0.5, "skip {skip}: {w}");
            assert!(w < 1.0, "skip {skip}: {w}");
            assert_eq!(
                point_inside_by_winding([0.5, 0.5, 0.5], &pos, &cracked),
                Ok(true)
            );
        }
    }

    #[test]
    fn grazing_edge_ray_fools_parity_but_not_winding() {
        let (pos, tris) = octahedron();
        // The +x ray from this outside point touches the edge (0, 1, 0)-(0, 0, 1) at its
        // midpoint without entering the solid; parity counts that touch as one crossing.
        let p = [-2.0, 0.5, 0.5];
        let soup: Vec<[[f64; 3]; 3]> = tris
            .iter()
            .map(|&[a, b, c]| [pos[a], pos[b], pos[c]])
            .collect();
        assert!(point_inside_closed_mesh(p, &soup, DEFAULT_RAY_DIR));
        assert!(winding(p, &pos, &tris).abs() < TOL);
        assert_eq!(point_inside_by_winding(p, &pos, &tris), Ok(false));
        assert!((winding([0.0, 0.0, 0.0], &pos, &tris) - 1.0).abs() < TOL);
        assert!((winding([-0.2, 0.1, 0.1], &pos, &tris) - 1.0).abs() < TOL);
    }

    #[test]
    fn nested_same_orientation_shells_give_two() {
        let (mut pos, mut tris) = cube();
        let inner: Vec<[f64; 3]> = pos.iter().map(|v| v.map(|x| 0.25 + 0.5 * x)).collect();
        let base = pos.len();
        let inner_tris: Vec<[usize; 3]> = tris.iter().map(|t| t.map(|i| i + base)).collect();
        pos.extend(inner);
        tris.extend(inner_tris);
        assert!((winding([0.5, 0.5, 0.5], &pos, &tris) - 2.0).abs() < TOL);
        assert!((winding([0.1, 0.5, 0.5], &pos, &tris) - 1.0).abs() < TOL);
        assert!(winding([3.0, 0.5, 0.5], &pos, &tris).abs() < TOL);
    }

    #[test]
    fn inverted_orientation_gives_minus_one() {
        let (pos, tris) = cube();
        let flipped: Vec<[usize; 3]> = tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
        assert!((winding([0.5, 0.5, 0.5], &pos, &flipped) + 1.0).abs() < TOL);
        assert_eq!(
            point_inside_by_winding([0.5, 0.5, 0.5], &pos, &flipped),
            Ok(true)
        );
    }

    #[test]
    fn invalid_index_is_an_error() {
        let (pos, mut tris) = cube();
        tris.push([0, 1, 8]);
        assert!(matches!(
            winding_number([0.5, 0.5, 0.5], &pos, &tris),
            Err(BrepError::InvalidEntityId(_))
        ));
        assert!(point_inside_by_winding([0.5, 0.5, 0.5], &pos, &tris).is_err());
        // Index errors win over the on-vertex sentinel.
        assert!(winding_number([0.0, 0.0, 0.0], &pos, &tris).is_err());
    }

    #[test]
    fn point_on_vertex_returns_sentinel_and_counts_inside() {
        let (pos, tris) = cube();
        let w = winding([1.0, 1.0, 1.0], &pos, &tris);
        assert!(w.is_infinite() && w > 0.0);
        assert_eq!(
            point_inside_by_winding([1.0, 1.0, 1.0], &pos, &tris),
            Ok(true)
        );
    }

    #[test]
    fn bvh_winding_matches_indexed() {
        let (pos, tris) = cube();
        let bvh = TriangleBvh::from_mesh(&pos, &tris);
        for p in [
            [0.5, 0.5, 0.5],
            [0.3, 0.35, 0.6],
            [2.0, 0.5, 0.5],
            [-0.4, 1.7, 0.9],
        ] {
            let direct = winding(p, &pos, &tris);
            assert!((bvh.winding_number(p) - direct).abs() < TOL);
            assert_eq!(bvh.point_inside_by_winding(p), is_inside_winding(direct));
        }
        assert!(bvh.winding_number([0.0, 1.0, 0.0]).is_infinite());
    }
}
