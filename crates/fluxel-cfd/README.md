# Fluxel for Rust

Generate adaptive Cartesian or cylindrical meshes for CFD solvers. Use
`build_apibm` for directed wall hits on internal faces or `build_gcibm` for
fluid classification and ghost-cell interpolation. Both return an immutable
mesh and a diagnostic report.

Install the package with `cargo add fluxel-cfd`. Import it as `fluxel_cfd`.

## Refine half a cube

Start with two roots and split the left one into eight children. Check the
cell count and the volume of the original unit cube.

```rust
use fluxel_cfd::{
    build_apibm, Boundary, BoundingBox, BuildError, BuildLimits, MeshBuildConfig,
    RefinementPlan, RefinementRegion,
};

fn main() -> Result<(), BuildError> {
    let domain = BoundingBox::new([0.0; 3], [1.0; 3])?;
    let config = MeshBuildConfig::new(
        domain, [2, 1, 1], 0, BuildLimits { max_cells: 100 }, [false; 3],
    )?;
    let left = BoundingBox::new([0.0; 3], [0.5, 1.0, 1.0])?;
    let plan = RefinementPlan::new(0, vec![RefinementRegion::new(left, 1)?])?;
    let result = build_apibm(&config, Boundary::None, plan)?;
    assert_eq!(result.report.n_cells, 9);
    let volumes = result.mesh.background().geometry().volumes();
    assert_eq!(volumes.iter().sum::<f64>(), 1.0);
    Ok(())
}
```

## Surface input

The default `mesh-io` feature enables STL and OBJ loading through
`fluxel_cfd::io::load_boundary`. Use `cargo add fluxel-cfd --no-default-features`
for in-memory builds with `BoundarySurface` or `Boundary::None`.

For lower-level work, the modules `amr`, `geometry`, `ibm`, `mesh` and `sfc`
expose the same types used by the engine. No Python runtime is required.
