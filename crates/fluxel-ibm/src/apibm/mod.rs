//! Compressed APIBM payload, independent of topology construction and sessions.
mod arc;
mod cartesian;
mod cylindrical;
mod payload;
mod ray;
use crate::{BoundaryState, IbmError, IntersectionMask};
use fluxel_mesh::GridContext;
pub use payload::ApIbmData;
use rayon::prelude::*;
/// Compute compressed first-hit data for internal faces of an immutable grid.
/// The mask must match this grid ID and boundary revision. Only faces adjacent to
/// an intersecting cell are tested. A face is immersed when either axis ray hits.
/// On a face between cells of one level both rays run along the same segment and
/// hit together; across a 2:1 face they run along different lines, and the surface
/// can cross one and miss the other. The missing side is then completed from the
/// plane of the triangle the other ray hit (Cartesian domains; a cylindrical face
/// still needs both rays). Leaving such a face uncut would join the two sides of
/// the surface through it. Cartesian periodic faces accumulate distance across
/// the seam and report hit points in the original domain. Distances use world
/// units and can be zero. The output
/// preserves topology face order and performs no fluid/solid classification or
/// boundary-condition enforcement.
///
/// # Errors
/// Returns `IbmError::StaleClassification` for a mismatched mask, or a query error
/// if a backend query fails. Boundary::None produces an all-false face mask and
/// empty compressed arrays. Inputs remain unchanged.
pub fn compute_apibm(
    grid: &GridContext,
    boundary: &BoundaryState,
    mask: &IntersectionMask,
) -> Result<ApIbmData, IbmError> {
    mask.validate(grid, boundary)?;
    let topology = grid.background().topology();
    let triangles = boundary
        .surface()
        .map(|surface| surface.world_triangles(&boundary.pose()))
        .unwrap_or_default();
    // Only keep hit pairs and their face indices. A dense Option per face
    // would reserve space for two full SideHits even far from the boundary.
    let hits: Result<Vec<_>, IbmError> = (0..topology.n_internal_faces())
        .into_par_iter()
        .map(|i| {
            let owner = topology.internal_owner()[i].index();
            let neighbour = topology.internal_neighbour()[i].index();
            if !mask.values()[owner] && !mask.values()[neighbour] {
                return Ok(None);
            }
            let forward = ray::FaceRay {
                local: owner,
                other: neighbour,
                axis: topology.internal_axis()[i],
                sign: 1.0,
                wraps: topology.internal_winding()[i] != 0,
            };
            let backward = ray::FaceRay {
                local: neighbour,
                other: owner,
                sign: -1.0,
                ..forward
            };
            let owner_hit = ray::side(grid, boundary, forward, &triangles)?;
            let neighbour_hit = ray::side(grid, boundary, backward, &triangles)?;
            let hit = match (owner_hit, neighbour_hit) {
                (Some(owner_hit), Some(neighbour_hit)) => Some((owner_hit, neighbour_hit)),
                (Some(owner_hit), None) => ray::complete(grid, backward, &owner_hit)?
                    .map(|neighbour_hit| (owner_hit, neighbour_hit)),
                (None, Some(neighbour_hit)) => ray::complete(grid, forward, &neighbour_hit)?
                    .map(|owner_hit| (owner_hit, neighbour_hit)),
                (None, None) => None,
            };
            Ok(hit.map(|(owner, neighbour)| (i, owner, neighbour)))
        })
        .filter_map(Result::transpose)
        .collect();
    let mut result = ApIbmData {
        is_immersed_face: vec![false; topology.n_internal_faces()],
        ..Default::default()
    };
    for (i, owner, neighbour) in hits? {
        result.is_immersed_face[i] = true;
        result.dist_owner_to_bnd.push(owner.distance);
        result.dist_neighbour_to_bnd.push(neighbour.distance);
        result.owner_near_boundary.push(owner.near);
        result.neighbour_near_boundary.push(neighbour.near);
        result.owner_bnd_anchor_id.push(owner.anchor);
        result.neighbour_bnd_anchor_id.push(neighbour.anchor);
        result.owner_bnd_patch_id.push(owner.patch);
        result.neighbour_bnd_patch_id.push(neighbour.patch);
        result.owner_bnd_point.push(owner.point);
        result.owner_bnd_tangent.push(owner.tangent);
        result.owner_bnd_normal.push(owner.normal);
        result.neighbour_bnd_point.push(neighbour.point);
        result.neighbour_bnd_tangent.push(neighbour.tangent);
        result.neighbour_bnd_normal.push(neighbour.normal);
    }
    Ok(result)
}
