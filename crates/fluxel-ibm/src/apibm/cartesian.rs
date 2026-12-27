//! Straight world-axis rays from a Cartesian cell sample.
//!
//! The cylindrical counterpart is [`super::cylindrical`].

use super::ray::{finish, triangle_normal, FaceRay, HitGeometry, SideHit};
use crate::{BoundaryState, IbmError};
use fluxel_geometry::Geometry;
use fluxel_mesh::GridContext;

struct Segment {
    start: f64,
    length: f64,
}

/// One directed sample-to-sample path, split at the seam for periodic faces.
/// Segment coordinates stay in the physical domain. Distances accumulate along the path.
pub(super) struct Path<'a> {
    grid: &'a GridContext,
    ray: FaceRay,
    center: [f64; 3],
    first: Segment,
    second: Option<Segment>,
}

impl<'a> Path<'a> {
    pub(super) fn new(grid: &'a GridContext, geometry: &Geometry, ray: FaceRay) -> Self {
        let centers = grid.background().geometry().centers();
        let center = centers[ray.local];
        let ax = ray.axis.as_index();
        let start = center[ax];
        let target = centers[ray.other][ax];
        let (end, second) = if ray.wraps {
            let bounds = geometry.bounding_box();
            let (min, max) = (bounds.min()[ax], bounds.max()[ax]);
            let (end, restart) = if ray.sign > 0.0 {
                (max, min)
            } else {
                (min, max)
            };
            (
                end,
                Some(Segment {
                    start: restart,
                    length: (target - restart).abs(),
                }),
            )
        } else {
            (target, None)
        };
        let first = Segment {
            start,
            length: (end - start).abs(),
        };
        Self {
            grid,
            ray,
            center,
            first,
            second,
        }
    }

    pub(super) fn side(
        &self,
        boundary: &BoundaryState,
        triangles: &[[[f64; 3]; 3]],
    ) -> Result<Option<SideHit>, IbmError> {
        let Some(surface) = boundary.surface() else {
            return Ok(None);
        };
        let ray = self.ray;
        let ax = ray.axis.as_index();
        let mut direction = [0.0; 3];
        direction[ax] = ray.sign;
        let mut travelled = 0.0;
        for segment in std::iter::once(&self.first).chain(&self.second) {
            let mut origin = self.center;
            origin[ax] = segment.start;
            // Include hits at the sample and either endpoint of the seam.
            let padding = 64.0
                * f64::EPSILON
                * origin
                    .iter()
                    .map(|x| x.abs())
                    .fold(segment.length, f64::max);
            origin[ax] -= ray.sign * padding;
            let Some(hit) = surface.ray(
                origin,
                direction,
                segment.length + 2.0 * padding,
                &boundary.pose(),
            )?
            else {
                travelled += segment.length;
                continue;
            };
            let distance = travelled + (hit.distance - padding).clamp(0.0, segment.length);
            let mut point = origin;
            point[ax] += ray.sign * hit.distance;
            let normal = triangles
                .get(hit.anchor)
                .copied()
                .map(triangle_normal)
                .ok_or_else(|| {
                    IbmError::Query("ray hit did not match a surface triangle".into())
                })?;
            return finish(
                self.grid,
                ray.local,
                ray.axis,
                distance,
                hit.anchor,
                hit.patch,
                HitGeometry {
                    point,
                    tangent: direction,
                    normal,
                },
            );
        }
        Ok(None)
    }

    /// Intersect the missed ray with the opposite hit's plane in a continuous
    /// frame, then map the clamped path length back to a physical point.
    pub(super) fn complete(&self, opposite: &SideHit) -> Result<Option<SideHit>, IbmError> {
        let ray = self.ray;
        let ax = ray.axis.as_index();
        let length = self.first.length + self.second.as_ref().map_or(0.0, |s| s.length);
        let mut delta: [f64; 3] = std::array::from_fn(|i| opposite.point[i] - self.center[i]);
        if ray.wraps {
            // Both rays span the same axial interval, even on a 2:1 face.
            delta[ax] = ray.sign * (length - opposite.distance);
        }
        let normal = opposite.normal;
        let along = ray.sign * normal[ax];
        let offset: f64 = (0..3).map(|i| normal[i] * delta[i]).sum();
        let path = if along.abs() > 1e-12 {
            offset / along
        } else {
            ray.sign * delta[ax]
        };
        let distance = if path.is_finite() {
            path.clamp(0.0, length)
        } else {
            0.0
        };
        let mut point = self.center;
        point[ax] = match &self.second {
            Some(segment) if distance > self.first.length => {
                segment.start + ray.sign * (distance - self.first.length)
            }
            _ => self.first.start + ray.sign * distance,
        };
        let mut tangent = [0.0; 3];
        tangent[ax] = ray.sign;
        finish(
            self.grid,
            ray.local,
            ray.axis,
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
}
