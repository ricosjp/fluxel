use fluxel_engine::*;
use fluxel_geometry::BoundingBox;
use fluxel_ibm::{Boundary, BoundarySurface};
use std::sync::Arc;

fn config(base: [u32; 3], limit: usize) -> MeshBuildConfig {
    MeshBuildConfig::new(
        BoundingBox::new([0.0; 3], [1.0; 3]).unwrap(),
        base,
        0,
        BuildLimits { max_cells: limit },
        [false; 3],
    )
    .unwrap()
}
fn plane() -> Boundary {
    Boundary::Surface(Arc::new(
        BoundarySurface::new(
            &[
                [0.6, -1.0, -1.0],
                [0.6, 2.0, -1.0],
                [0.6, 2.0, 2.0],
                [0.6, -1.0, 2.0],
            ],
            &[[0, 1, 2], [0, 2, 3]],
            vec!["wall".into()],
            vec![0, 0],
        )
        .unwrap(),
    ))
}
fn plan(level: u8) -> RefinementPlan {
    RefinementPlan::new(level, vec![]).unwrap()
}
#[test]
fn no_boundary_is_all_fluid_and_has_no_synthetic_patch() {
    let output = build_gcibm(
        &config([2; 3], usize::MAX),
        Boundary::None,
        plan(1),
        [0.1; 3],
    )
    .unwrap();
    assert_eq!(output.mesh.background().n_cells(), 8);
    assert!(output.mesh.payload().gc_is_fluid().iter().all(|&v| v));
    assert!(output.mesh.payload().gc_cell_ids().is_empty());
    assert!(output.mesh.patches().names().is_empty());
    assert!(build_gcibm(
        &config([1; 3], usize::MAX),
        Boundary::None,
        plan(0),
        [1.0; 3]
    )
    .is_err());
}
#[test]
fn region_refinement_uses_strict_volume_overlap() {
    let region =
        RefinementRegion::new(BoundingBox::new([0.0; 3], [0.5, 1.0, 1.0]).unwrap(), 1).unwrap();
    let output = build_apibm(
        &config([2, 1, 1], usize::MAX),
        Boundary::None,
        RefinementPlan::new(0, vec![region]).unwrap(),
    )
    .unwrap();
    assert_eq!(output.mesh.background().n_cells(), 9);
}
#[test]
fn default_spacing_expands_surface_flags_before_every_split() {
    let config = config([6, 1, 1], usize::MAX);
    let mesh = build_apibm(&config, plane(), plan(2)).unwrap().mesh;
    // Five roots split. At level one the plane hits four cells in one X
    // column. Two steps each way give five columns of four parents each.
    assert_eq!(mesh.background().n_cells(), 6 + 7 * (5 + 5 * 4));
    let cells = mesh.background().geometry();
    for (center, level) in cells.centers().iter().zip(cells.levels()) {
        assert_eq!(*level == 2, (5.0 / 12.0..10.0 / 12.0).contains(&center[0]));
    }
    let ordinary = config.with_cells_between_levels(0);
    let mesh = build_apibm(&ordinary, plane(), plan(2)).unwrap().mesh;
    assert_eq!(mesh.background().n_cells(), 6 + 7 * (2 + 4));
}
#[test]
fn ap_and_gc_share_the_same_topology_definition() {
    let config = config([2; 3], usize::MAX);
    let ap = build_apibm(&config, plane(), plan(1)).unwrap();
    let gc = build_gcibm(&config, plane(), plan(1), [0.1; 3]).unwrap();
    assert_eq!(
        ap.mesh.background().geometry().centers(),
        gc.mesh.background().geometry().centers()
    );
    assert_eq!(
        ap.mesh.background().topology().internal_owner(),
        gc.mesh.background().topology().internal_owner()
    );
    assert_eq!(
        ap.mesh.background().topology().internal_neighbour(),
        gc.mesh.background().topology().internal_neighbour()
    );
}
#[test]
fn updates_share_background_and_old_snapshots_survive_remesh() {
    let mut session = ApibmSession::new(config([2; 3], usize::MAX), plane(), plan(1)).unwrap();
    let before = session.mesh().clone();
    assert!(!before.payload().dist_owner_to_bnd().is_empty());
    let moved = session
        .update_ib(PoseUpdate {
            translation: Some([10.0, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap()
        .clone();
    assert!(Arc::ptr_eq(before.background(), moved.background()));
    assert!(moved.payload().dist_owner_to_bnd().is_empty());
    assert!(!before.payload().dist_owner_to_bnd().is_empty());
    session.remesh(RemeshRequest::default()).unwrap();
    assert_ne!(before.background().id(), session.mesh().background().id());
    assert_eq!(before.background().n_cells(), moved.background().n_cells());
}
#[test]
fn discarded_failed_foreign_and_stale_candidates_leave_state_unchanged() {
    let mut session = ApibmSession::new(config([2; 3], 64), plane(), plan(0)).unwrap();
    let before = session.mesh().clone();
    let update = session
        .prepare_update(PoseUpdate {
            translation: Some([0.1, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
    drop(update);
    assert_eq!(session.pose().translation(), [0.0; 3]);
    assert!(session
        .prepare_remesh(RemeshRequest {
            target_level: Some(4),
            ..Default::default()
        })
        .is_err());
    assert!(Arc::ptr_eq(
        before.background(),
        session.mesh().background()
    ));
    let mut other = ApibmSession::new(config([2; 3], 64), plane(), plan(0)).unwrap();
    let foreign = session.prepare_update(PoseUpdate::default()).unwrap();
    assert!(other.commit(foreign).is_err());
    let stale = session.prepare_update(PoseUpdate::default()).unwrap();
    session.update_ib(PoseUpdate::default()).unwrap();
    assert!(session.commit(stale).is_err());
}
#[test]
fn clearing_regions_differs_from_omitting_them() {
    let region =
        RefinementRegion::new(BoundingBox::new([0.0; 3], [0.5, 1.0, 1.0]).unwrap(), 1).unwrap();
    let mut session = ApibmSession::new(
        config([2, 1, 1], usize::MAX),
        Boundary::None,
        RefinementPlan::new(0, vec![region]).unwrap(),
    )
    .unwrap();
    assert_eq!(session.mesh().background().n_cells(), 9);
    session.remesh(RemeshRequest::default()).unwrap();
    assert_eq!(session.mesh().background().n_cells(), 9);
    session
        .remesh(RemeshRequest {
            regions: Some(vec![]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(session.mesh().background().n_cells(), 2);
}
#[test]
fn manual_and_automatic_regions_match_and_reject_invalid_inputs() {
    let mut grid = ManualGrid::new(
        BoundingBox::new([0.0; 3], [1.0; 3]).unwrap(),
        [2, 1, 1],
        BuildLimits::default(),
        [false; 3],
    )
    .unwrap();
    grid.refine_region(
        RefinementRegion::new(BoundingBox::new([0.0; 3], [0.5, 1.0, 1.0]).unwrap(), 1).unwrap(),
    )
    .unwrap();
    assert_eq!(grid.num_cells(), 9);
    assert!(grid.refine_by_flags(&[true]).is_err());
    assert!(grid.uniform_refinement(33).is_err());
    assert_eq!(grid.num_cells(), 9);
}
#[test]
fn cartesian_parameter_regions_require_ordered_y_bounds() {
    let config = config([1; 3], 8);
    let region = ParameterRegion::new([0.0, 0.75, 0.0], [1.0, 0.25, 1.0], 1).unwrap();
    let plan = RefinementPlan::from_parameter(0, vec![region]).unwrap();
    assert!(matches!(
        build_apibm(&config, Boundary::None, plan),
        Err(BuildError::InvalidInput(_))
    ));
}

#[test]
fn periodic_sector_still_rejects_wrapped_parameter_regions() {
    let sector = MeshBuildConfig::cylindrical(
        [0.0; 3],
        1.0,
        2.0,
        0.0,
        1.0,
        0.0,
        1.0,
        [1, 4, 1],
        0,
        BuildLimits::default(),
        [false, true, false],
    )
    .unwrap();
    let region = ParameterRegion::new([1.0, 0.875, 0.0], [2.0, 0.125, 1.0], 1).unwrap();
    let plan = RefinementPlan::from_parameter(0, vec![region]).unwrap();
    assert!(matches!(
        build_gcibm(&sector, Boundary::None, plan, [1.5, 0.1, 0.5]),
        Err(BuildError::InvalidInput(_))
    ));
}

#[test]
fn cylindrical_build_uses_parameter_regions_and_rejects_world_boxes() {
    let config = MeshBuildConfig::cylindrical(
        [0.0; 3],
        1.0,
        2.0,
        0.0,
        std::f64::consts::TAU,
        0.0,
        1.0,
        [1, 4, 1],
        0,
        BuildLimits::default(),
        [false, true, false],
    )
    .unwrap();
    let output = build_apibm(&config, Boundary::None, plan(0)).unwrap();
    let volume: f64 = output.mesh.background().geometry().volumes().iter().sum();
    assert!((volume - 3.0 * std::f64::consts::PI).abs() < 1e-9);
    let seeded = build_gcibm(&config, Boundary::None, plan(0), [1.5, 0.0, 0.5]).unwrap();
    assert!(seeded.mesh.background().n_cells() == 4);
    let region =
        ParameterRegion::new([1.0, 0.0, 0.0], [2.0, std::f64::consts::FRAC_PI_2, 1.0], 1).unwrap();
    let refined = build_apibm(
        &config,
        Boundary::None,
        RefinementPlan::from_parameter(0, vec![region]).unwrap(),
    )
    .unwrap();
    assert_eq!(refined.mesh.background().n_cells(), 11);
    // A full-turn interval crossing the seam selects the first and last roots.
    let wrapped = ParameterRegion::new([1.0, 6.0, 0.0], [2.0, 0.2, 1.0], 1).unwrap();
    let refined = build_apibm(
        &config,
        Boundary::None,
        RefinementPlan::from_parameter(0, vec![wrapped]).unwrap(),
    )
    .unwrap();
    assert_eq!(refined.mesh.background().n_cells(), 18);
    let world = RefinementRegion::new(BoundingBox::new([0.0; 3], [1.0; 3]).unwrap(), 1).unwrap();
    assert!(build_apibm(
        &config,
        Boundary::None,
        RefinementPlan::new(0, vec![world]).unwrap(),
    )
    .is_err());
}
