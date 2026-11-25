use fluxel_core::Forest;
use fluxel_geometry::{BoundingBox, Geometry, RigidPose};
use fluxel_ibm::*;
use fluxel_mesh::GridContext;
use std::sync::Arc;
fn setup(scale: f64, sheets: &[f64]) -> (GridContext, Boundary) {
    let mut forest = Forest::new([2, 1, 1]).unwrap();
    forest.populate_root_cells();
    let grid = GridContext::new(
        forest,
        Geometry::new(BoundingBox::new([0.0; 3], [scale; 3]).unwrap(), [2, 1, 1]).unwrap(),
    )
    .unwrap();
    let mut vertices = vec![];
    let mut indices = vec![];
    for &x in sheets {
        let offset = vertices.len() as u32;
        vertices.extend([
            [x * scale, -scale, -scale],
            [x * scale, 3.0 * scale, -scale],
            [x * scale, -scale, 3.0 * scale],
        ]);
        indices.push([offset, offset + 1, offset + 2]);
    }
    let surface = BoundarySurface::new(
        &vertices,
        &indices,
        vec!["wall".into()],
        vec![0; sheets.len()],
    )
    .unwrap();
    (grid, Boundary::Surface(Arc::new(surface)))
}
fn compute(grid: &GridContext, boundary: Boundary, pose: RigidPose) -> ApIbmData {
    let state = BoundaryState::new(boundary, pose);
    let mask = classify_intersections(grid, &state).unwrap();
    compute_apibm(grid, &state, &mask).unwrap()
}
#[test]
fn center_endpoint_and_length_units_are_preserved() {
    for scale in [0.001, 1.0, 1000.0] {
        let (grid, boundary) = setup(scale, &[0.5]);
        let data = compute(
            &grid,
            boundary,
            RigidPose::from_translation([-0.25 * scale, 0.0, 0.0]).unwrap(),
        );
        assert_eq!(data.is_immersed_face(), &[true]);
        assert!(data.dist_owner_to_bnd()[0].abs() < 1e-12 * scale);
        assert!((data.dist_neighbour_to_bnd()[0] - 0.5 * scale).abs() < 1e-12 * scale);
        assert!(data.owner_near_boundary()[0]);
        let point = data.owner_bnd_point()[0];
        assert!((point[0] - 0.25 * scale).abs() < 1e-9 * scale);
        assert!((point[1] - 0.5 * scale).abs() < 1e-9 * scale);
        assert!((point[2] - 0.5 * scale).abs() < 1e-9 * scale);
        assert!(data.owner_bnd_tangent()[0][0] > 0.9);
        assert!(data.neighbour_bnd_tangent()[0][0] < -0.9);
        assert!(data.owner_bnd_normal()[0][0] > 0.9);
        assert!(data.neighbour_bnd_normal()[0][0] > 0.9);
    }
}
#[test]
fn near_wall_flag_does_not_change_physical_distance() {
    let (grid, boundary) = setup(1.0, &[0.5]);
    let data = compute(
        &grid,
        boundary,
        RigidPose::from_translation([-0.249, 0.0, 0.0]).unwrap(),
    );
    assert!((data.dist_owner_to_bnd()[0] - 0.001).abs() < 1e-14);
    assert!(data.owner_near_boundary()[0]);
}
#[test]
fn two_sheets_have_distinct_first_hits() {
    let (grid, boundary) = setup(1.0, &[0.4, 0.6]);
    let data = compute(&grid, boundary, RigidPose::identity());
    assert!((data.dist_owner_to_bnd()[0] - 0.15).abs() < 1e-14);
    assert!((data.dist_neighbour_to_bnd()[0] - 0.15).abs() < 1e-14);
    assert_ne!(data.owner_bnd_anchor_id(), data.neighbour_bnd_anchor_id());
}
#[test]
fn translated_outside_boundary_produces_empty_compressed_payload() {
    let (grid, boundary) = setup(1.0, &[0.5]);
    let data = compute(
        &grid,
        boundary,
        RigidPose::from_translation([10.0, 0.0, 0.0]).unwrap(),
    );
    assert_eq!(data.is_immersed_face(), &[false]);
    assert!(data.dist_owner_to_bnd().is_empty());
}
#[test]
fn a_two_to_one_face_is_cut_when_only_the_fine_ray_hits() {
    // Root cells [0, 1] and [1, 2] in x; the second is split once, so the
    // coarse cell meets four fine cells across x = 1. The sheet
    // x = 1.15 + 0.6 (y - 0.25) crosses the fine ray at y = 0.25 (x = 1.15)
    // but the coarse ray at y = 0.5 only at x = 1.3, past the fine centres.
    let mut forest = Forest::new([2, 1, 1]).unwrap();
    forest.populate_root_cells();
    forest.refine_by_flags(&[false, true]).unwrap();
    let grid = GridContext::new(
        forest,
        Geometry::new(
            BoundingBox::new([0.0; 3], [2.0, 1.0, 1.0]).unwrap(),
            [2, 1, 1],
        )
        .unwrap(),
    )
    .unwrap();
    let plane = |y: f64| 1.15 + 0.6 * (y - 0.25);
    let vertices = [
        [plane(-1.0), -1.0, -1.0],
        [plane(3.0), 3.0, -1.0],
        [plane(-1.0), -1.0, 3.0],
        [plane(3.0), 3.0, 3.0],
    ];
    let surface = BoundarySurface::new(
        &vertices,
        &[[0, 1, 2], [1, 3, 2]],
        vec!["sheet".into()],
        vec![0, 0],
    )
    .unwrap();
    let data = compute(
        &grid,
        Boundary::Surface(Arc::new(surface)),
        RigidPose::identity(),
    );
    let topology = grid.background().topology();
    let centers = grid.background().geometry().centers();
    let mut checked = 0;
    let mut slot = 0;
    for face in 0..topology.n_internal_faces() {
        let cut = data.is_immersed_face()[face];
        let owner = centers[topology.internal_owner()[face].index()];
        let neighbour = centers[topology.internal_neighbour()[face].index()];
        let coarse_to_fine = (owner[0] - 0.5).abs() < 1e-12 && (neighbour[0] - 1.25).abs() < 1e-12;
        if coarse_to_fine {
            // Only the fine cells at y = 0.25 lie past the sheet.
            let across = (neighbour[1] - 0.25).abs() < 1e-12;
            assert_eq!(cut, across, "coarse-to-fine face cut wrongly");
            if across {
                // The fine ray hits the sheet 0.1 away; the coarse side is
                // completed from the sheet's plane, clamped to its segment.
                let owner_distance = data.dist_owner_to_bnd()[slot];
                assert!(owner_distance > 0.0 && owner_distance <= 0.75 + 1e-12);
                assert!((data.dist_neighbour_to_bnd()[slot] - 0.1).abs() < 1e-9);
                checked += 1;
            }
        }
        if cut {
            slot += 1;
        }
    }
    assert_eq!(checked, 2);
}
