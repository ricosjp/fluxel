//! Straight world-axis rays from a Cartesian cell sample.
//!
//! The cylindrical counterpart is [`super::cylindrical`].

use super::ray::{finish, triangle_normal, HitGeometry, SideHit};
use crate::{BoundaryState, IbmError};
use fluxel_core::Axis;
use fluxel_mesh::GridContext;

pub(super) fn side(
    grid: &GridContext,
    boundary: &BoundaryState,
    local: usize,
    other: usize,
    axis: Axis,
    sign: f64,
    triangles: &[[[f64; 3]; 3]],
) -> Result<Option<SideHit>, IbmError> {
    let Some(surface) = boundary.surface() else {
        return Ok(None);
    };
    let cells = grid.background().geometry();
    let center = cells.centers()[local];
    let target = cells.centers()[other];
    let ax = axis.as_index();
    let max_dist = (target[ax] - center[ax]).abs();
    // Start behind the sample so a surface through the center is still reported.
    let padding = 64.0 * f64::EPSILON * center.iter().map(|x| x.abs()).fold(max_dist, f64::max);
    let mut direction = [0.0; 3];
    direction[ax] = sign;
    let mut origin = center;
    origin[ax] -= sign * padding;
    let Some(hit) = surface.ray(
        origin,
        direction,
        max_dist + 2.0 * padding,
        &boundary.pose(),
    )?
    else {
        return Ok(None);
    };
    // Path length is measured from the sample. The point keeps the unpadded hit.
    let distance = (hit.distance - padding).clamp(0.0, max_dist);
    let point = [
        origin[0] + direction[0] * hit.distance,
        origin[1] + direction[1] * hit.distance,
        origin[2] + direction[2] * hit.distance,
    ];
    let normal = triangles
        .get(hit.anchor)
        .copied()
        .map(triangle_normal)
        .ok_or_else(|| IbmError::Query("ray hit did not match a surface triangle".into()))?;
    finish(
        grid,
        local,
        axis,
        distance,
        hit.anchor,
        hit.patch,
        HitGeometry {
            point,
            tangent: direction,
            normal,
        },
    )
}

/// Path from `local` along its axis ray to the plane of the opposite side's hit.
///
/// A plane parallel to the ray falls back to the hit's coordinate along the axis.
/// The path is clamped to `[0, |other - local|]` along the axis.
pub(super) fn complete(
    grid: &GridContext,
    local: usize,
    other: usize,
    axis: Axis,
    sign: f64,
    opposite: &SideHit,
) -> Result<Option<SideHit>, IbmError> {
    let cells = grid.background().geometry();
    let center = cells.centers()[local];
    let target = cells.centers()[other];
    let ax = axis.as_index();
    let max_dist = (target[ax] - center[ax]).abs();
    let normal = opposite.normal;
    let along = sign * normal[ax];
    let offset: f64 = (0..3)
        .map(|i| normal[i] * (opposite.point[i] - center[i]))
        .sum();
    let path = if along.abs() > 1e-12 {
        offset / along
    } else {
        sign * (opposite.point[ax] - center[ax])
    };
    let distance = if path.is_finite() {
        path.clamp(0.0, max_dist)
    } else {
        0.0
    };
    let mut point = center;
    point[ax] += sign * distance;
    let mut tangent = [0.0; 3];
    tangent[ax] = sign;
    finish(
        grid,
        local,
        axis,
        distance,
        opposite.anchor,
        opposite.patch,
        HitGeometry {
            point,
            tangent,
            normal,
        },
    )
}
