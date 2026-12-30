# Fluxel

A hierarchical grid mesh generator for CFD solvers, with a Rust AMR and immersed-boundary engine and Python bindings built using PyO3 and Maturin.

## Getting started

Install the Python package with `python -m pip install fluxel-cfd` (Python 3.12+).
Try the [nine-cell example](docs/snippets/quickstart.py) or read the
[installation guide](docs/source/getting_started/index.md).

From a checkout with uv, stable Rust and a C linker, run `make document`
to build and check the documentation. Open `docs/build/html/index.html`.

## Workspace layout

| Crate | Responsibility |
|-------|----------------|
| `fluxel-sfc` | Morton keys and logical cells |
| `fluxel-core` | Forest, neighbours, refinement, coarsening, validated 2:1 balance |
| `fluxel-geometry` | Cartesian and cylindrical mappings, geometric measures, point location, rigid poses |
| `fluxel-mesh` | Immutable background topology and cell geometry, shared across methods |
| `fluxel-ibm` | Validated boundary surfaces, intersection classification, APIBM and GCIBM payloads |
| `fluxel-engine` | Build policy, file loading, manual AMR, reports, transactional sessions |
| `fluxel-cfd` | Rust entry point for mesh generation and lower-level library access |
| `fluxel-pyo3` | Existing Python API, error/warning translation, NumPy publication |

The engine has no Python dependencies. STL/OBJ loading is enabled by its `mesh-io` feature; in-memory builds work without that feature. `fluxel-export` has been removed: topology is built once in `fluxel-mesh`, method-specific data belongs to `fluxel-ibm`, and the engine composes the results.

Python names, arguments, array layouts and default writable snapshots are preserved. Rust APIs have been redesigned without compatibility wrappers.

## Spacing between refinement levels

Set `n_cells_between_levels` on `FluxelManager` or in either exporter YAML
file to extend the finest cells around a surface and control the width of
intermediate levels.

```yaml
target_level: 4
n_cells_between_levels: 3
n_leaf_refinement: 0
```

Before each surface split, Fluxel expands the intersection flags by the
specified number of parent-cell layers (default two), including face, edge
and corner neighbours. Set the width to zero for ordinary 2:1 balance.
Uniform refinement runs last. In Rust, use
`config.with_cells_between_levels(3)`. See the
[refinement guide](docs/source/guide/domain.md) for a worked example.

## Cell limits in YAML

The APIBM and GCIBM export scripts accept an optional top-level YAML setting:

```yaml
max_cells: 1000000
```

It must be a positive integer; omitting it or using `null` preserves the default
without a user-specified cell limit. The scripts pass it to
`FluxelManager(..., max_cells=...)`. The limit applies to initial cells, surface
and region refinement, level spacing, 2:1 balancing, and final uniform
refinement. It also applies to session remeshing. An operation that would
exceed the limit raises `ValueError`. Fluxel keeps the requested refinement
settings. Memory usage also depends on the mesh data and temporary storage.

## Moving boundaries and array ownership

```python
from fluxel import BoundingBox, FluxelManager

manager = FluxelManager(BoundingBox([0, 0, 0], [1, 1, 1]), [4, 4, 4], 0)
session = manager.create_axis_projected_session(None, target_level=0)

writable = session.mesh  # independent writable arrays
before = session.snapshot()  # read-only shared snapshot
after = session.update_ib([0.1, 0, 0], copy=False)
rebuilt = session.remesh(target_level=1, copy=False)
```

`update_ib` shares the Rust background grid and rebuilds only intersection and IBM data. `remesh` creates a new grid; cell and face indices must not be reused across remeshing. Existing snapshots remain valid after either operation or destruction of the session. Pose arguments are absolute, quaternion order is `[w, x, y, z]`, and omitted pose components retain their values.

The default `mesh`, `update_ib` and `remesh` results retain independent writable arrays. Opting into `snapshot()` or `copy=False` uses immutable NumPy storage cached by background ID and boundary revision. Initial publication copies to immutable byte buffers; repeated reads and fixed-grid updates reuse the background buffers. This is safe shared publication, not an end-to-end zero-copy claim. Fresh ndarray headers and patch dictionaries isolate user changes to array metadata from the cache.

Updates are prepared without changing current state. Python conversion and warnings complete before commit, so invalid inputs, failed remeshing and warnings promoted to exceptions leave the session unchanged. Concurrent or reentrant mutation of one Python session is rejected.

## Rust use

Add the Rust package with `cargo add fluxel-cfd` after publication. To try
this checkout from a separate Cargo project, use
`cargo add --path /path/to/fluxel/crates/fluxel-cfd`. The Rust import name
is `fluxel_cfd`.

```rust
use fluxel_cfd::{
    build_apibm, Boundary, BoundingBox, BuildError, BuildLimits, MeshBuildConfig, RefinementPlan,
};

fn main() -> Result<(), BuildError> {
    let config = MeshBuildConfig::new(
        BoundingBox::new([0.0; 3], [1.0; 3])?,
        [4; 3],
        0,
        BuildLimits { max_cells: 1_000_000 },
        [false; 3], // periodic axes
    )?;
    let plan = RefinementPlan::new(0, vec![])?;
    let result = build_apibm(&config, Boundary::None, plan)?;
    let centers = result.mesh.background().geometry().centers();
    assert_eq!(centers.len(), 64);
    Ok(())
}
```

`Boundary::None` builds a grid without a surface. `BoundarySurface::new`
accepts in-memory vertices, triangles and patch assignments. The default
`mesh-io` feature provides `fluxel_cfd::io::load_boundary` for STL and OBJ.
Use `--no-default-features` when adding the package for in-memory work only.
Results include immutable background and payload data plus a diagnostic
report. For moving boundaries, use `ApibmSession::prepare_update` or
`prepare_remesh`, then `commit` the candidate.

Geometry supports Cartesian boxes, annular sectors and full-turn cylindrical grids.
GCIBM uses weighted linear least-squares interpolation with an inverse-distance
fallback. Rust reports fallback and unresolved-stencil counts. Fluxel supplies
geometry and constraint candidates, leaving boundary conditions and solution
transfer after remeshing to the solver.

## Development

```sh
cargo test --workspace
cargo test -p fluxel-engine --no-default-features
cargo test -p fluxel-cfd --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
uv run maturin develop --release
uv run pytest tests
```

Build the native extension before running Python tests. Tests cover numerical cases, shared topology, stale candidate rejection, failure rollback, array ownership and crate dependency rules. Large geometry benchmarks remain opt-in with `make benchmark`.

## License

[Apache License 2.0](./LICENSE).
