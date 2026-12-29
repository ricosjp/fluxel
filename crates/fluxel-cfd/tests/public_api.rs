use fluxel_cfd::{
    build_apibm, build_gcibm, Boundary, BoundingBox, BuildError, BuildLimits, MeshBuildConfig,
    RefinementPlan,
};

#[test]
fn both_methods_accept_the_same_in_memory_config() -> Result<(), BuildError> {
    let config = MeshBuildConfig::new(
        BoundingBox::new([0.0; 3], [1.0; 3])?,
        [2, 1, 1],
        0,
        BuildLimits::default(),
        [false; 3],
    )?;
    let plan = RefinementPlan::new(0, vec![])?;
    let ap = build_apibm(&config, Boundary::None, plan.clone())?;
    let gc = build_gcibm(&config, Boundary::None, plan, [0.25, 0.5, 0.5])?;
    assert_eq!(ap.mesh.payload().is_immersed_face(), &[false]);
    assert_eq!(gc.mesh.payload().gc_is_fluid(), &[true, true]);
    assert_eq!(
        ap.mesh.background().geometry().centers(),
        gc.mesh.background().geometry().centers()
    );
    Ok(())
}

#[cfg(feature = "mesh-io")]
#[test]
fn file_loading_uses_the_same_boundary_type() -> Result<(), BuildError> {
    let boundary: Boundary = fluxel_cfd::io::load_boundary(None)?;
    assert!(matches!(boundary, Boundary::None));
    Ok(())
}
