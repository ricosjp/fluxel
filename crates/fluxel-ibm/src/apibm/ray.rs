//! Dispatch a face cast to the Cartesian or cylindrical implementation.

use super::{cartesian, cylindrical};
use crate::{BoundaryState, IbmError};
use fluxel_core::Axis;
use fluxel_geometry::SpatialDomain;
use fluxel_mesh::GridContext;

#[derive(Debug)]
pub(super) struct SideHit {
    pub distance: f64,
    pub near: bool,
    pub anchor: usize,
    pub patch: usize,
    /// World intersection. This is not reconstructed from the clamped path length.
    pub point: [f64; 3],
    /// Unit tangent of the search path at the hit, in world components.
    pub tangent: [f64; 3],
    /// Unit triangle normal from vertex winding, in world components.
    pub normal: [f64; 3],
}

pub(super) struct HitGeometry {
    pub point: [f64; 3],
    pub tangent: [f64; 3],
    pub normal: [f64; 3],
}

/// Directed side of a topology face, including its periodic connection.
#[derive(Clone, Copy)]
pub(super) struct FaceRay {
    pub local: usize,
    pub other: usize,
    pub axis: Axis,
    pub sign: f64,
    pub wraps: bool,
}

/// Cast from one cell sample toward the other along that face's basis.
///
/// Cartesian rays resume at the opposite domain edge on periodic faces.
/// Cylindrical `r` and `z` casts
/// follow `e_r` and `e_z`. A cylindrical `θ` cast follows the arc at the caster's
/// own radius and height. Across a periodic seam the forward angle is measured
/// with `rem_euclid`.
pub(super) fn side(
    grid: &GridContext,
    boundary: &BoundaryState,
    ray: FaceRay,
    triangles: &[[[f64; 3]; 3]],
) -> Result<Option<SideHit>, IbmError> {
    if boundary.surface().is_none() {
        return Ok(None);
    }
    match grid.domain() {
        SpatialDomain::Cartesian(geometry) => {
            cartesian::Path::new(grid, geometry, ray).side(boundary, triangles)
        }
        SpatialDomain::Cylindrical(_) => cylindrical::side(
            grid, boundary, ray.local, ray.other, ray.axis, ray.sign, triangles,
        ),
    }
}

/// Complete the side whose ray missed, from the hit of the opposite side.
///
/// The surface is taken as the plane of the triangle the opposite ray hit, and the
/// missing side's path is where that plane meets its own axis ray, clamped to the
/// segment between the two cell samples. Only Cartesian domains are completed; a
/// cylindrical face returns `None` and stays an ordinary face.
pub(super) fn complete(
    grid: &GridContext,
    ray: FaceRay,
    opposite: &SideHit,
) -> Result<Option<SideHit>, IbmError> {
    match grid.domain() {
        SpatialDomain::Cartesian(geometry) => {
            cartesian::Path::new(grid, geometry, ray).complete(opposite)
        }
        SpatialDomain::Cylindrical(_) => Ok(None),
    }
}

pub(super) fn finish(
    grid: &GridContext,
    local: usize,
    axis: Axis,
    distance: f64,
    anchor: usize,
    patch: usize,
    geometry: HitGeometry,
) -> Result<Option<SideHit>, IbmError> {
    let width = grid.background().geometry().sizes()[local][axis.as_index()].abs();
    let length = grid.domain().domain_length();
    Ok(Some(SideHit {
        distance,
        near: distance / width <= width / length,
        anchor,
        patch,
        point: geometry.point,
        tangent: geometry.tangent,
        normal: geometry.normal,
    }))
}

/// Unit normal `AB × AC` of one world triangle. A degenerate triangle returns zero.
pub(super) fn triangle_normal(triangle: [[f64; 3]; 3]) -> [f64; 3] {
    let ab = [
        triangle[1][0] - triangle[0][0],
        triangle[1][1] - triangle[0][1],
        triangle[1][2] - triangle[0][2],
    ];
    let ac = [
        triangle[2][0] - triangle[0][0],
        triangle[2][1] - triangle[0][1],
        triangle[2][2] - triangle[0][2],
    ];
    let normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length = normal[0].hypot(normal[1]).hypot(normal[2]);
    if length == 0.0 {
        [0.0; 3]
    } else {
        [normal[0] / length, normal[1] / length, normal[2] / length]
    }
}
