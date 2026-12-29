# Development

## Trace a mesh build

A Python call enters the PyO3 binding in `crates/fluxel-pyo3/src/manager.rs`.
The Rust engine validates the build configuration, refines a forest and
builds an immutable background. Both methods can use that same background
representation. The selected method determines which extra arrays reach the
solver.

```{mermaid}
flowchart TD
    A["Python · FluxelManager"] --> B["fluxel-pyo3 · arguments and boundary input"]
    B --> C["fluxel-engine · build plan and limits"]
    C --> D["fluxel-core · balanced forest with Morton keys"]
    D --> E["fluxel-mesh · topology and physical measures"]
    E --> F["fluxel-ibm · cell intersection mask"]
    F -->|APIBM| G["Directed face hits"]
    F -->|GCIBM| H["Fluid classification and ghost stencils"]
    G --> I["fluxel-engine · mesh snapshot and report"]
    H --> I
    I --> J["fluxel-pyo3 · NumPy arrays and warnings"]
```

The engine also accepts in-memory surfaces from Rust. Its `mesh-io` feature
enables STL and OBJ loading. The [API reference](../api/index.rst) links to
each crate and to the Python classes.

## Find the code to change

Paths below are relative to `crates/`.

| Question | Starting point | Check |
|---|---|---|
| Which leaf contains a sample? | `fluxel-sfc/src/key.rs`, `fluxel-core/src/query.rs` | Key alignment and points on shared faces |
| Why did a region produce additional leaves? | `fluxel-engine/src/refinement.rs`, `fluxel-core/src/balance.rs` | [Level transitions](../gallery/plot_02_balance.rst) and limits |
| What is a radial face vector? | `fluxel-geometry/src/cylindrical/metrics.rs`, `fluxel-mesh/src/build.rs` | [Integrated measures](../theory/grid.md) and periodic connections |
| Which wall hit enters a row? | `fluxel-ibm/src/apibm/ray.rs` | [Directed searches](../theory/immersed.md) on both sides |
| Why is an interpolation row unusable? | `fluxel-ibm/src/gcibm/stencil.rs` | Candidate count and active indices |
| When do snapshots share data? | `fluxel-engine/src/session.rs`, `fluxel-pyo3/src/apibm_session.rs` | [Update and remesh](../guide/motion.md) |

For example, a change to a cylindrical face measure starts with a test of
the integral in `fluxel-geometry`. Then check orientation and additivity in
`fluxel-mesh` and the final NumPy array in `tests/integration/`. A change to
Python array ownership belongs in the binding layer. Keep previous snapshots
alive in the test so that stale references and unintended writes are visible.

Session changes have a commit boundary. Rust prepares an update or remesh
against the current revision. Python publishes arrays and handles warnings
before committing the candidate. Test both success and rollback, including
a warning promoted to an exception.

## Run the checks

Install uv, stable Rust with Clippy and rustfmt, a C linker and Make.
From the repository root, refresh the extension after Rust changes and
run the checks relevant to your change.

```bash
uv sync --group dev --reinstall-package fluxel-cfd
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p fluxel-engine --no-default-features
cargo test -p fluxel-cfd --no-default-features
uv run --group test python -m pytest tests/integration
make document
```

The last two Rust test commands exercise the engine and the Rust entry
point independently without file loading.
The documentation build runs rustdoc and Sphinx with warnings treated as
errors, executes the gallery, then runs `docs/tests/` against the generated
HTML. Open `docs/build/html/index.html`. For headless Linux rendering, install
Mesa with EGL support and use `VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow`.
The `docs` job in `.gitlab-ci.yml` lists the system packages used in CI.

## Contribute a page or example

1. Put narrative pages in `docs/source/` and add each page to its parent's
   `toctree`. Use `literalinclude` for executable snippets in `docs/snippets/`
   and check their results in `docs/tests/`.
2. Name each gallery script `docs/examples/plot_NN_topic.py`. Start with a
   title and a short explanation, use the shared `mesh_view` helpers, assert
   a numerical property, then render a figure. Keep fixtures small and
   include download links in `GALLERY_HEADER.rst` for any required inputs.
3. When changing the public Python API, update the PyO3 docstring, the
   `src/fluxel/_fluxel.pyi` stub and the package exports together. Add new
   public names to `docs/source/api/index.rst`. Write Rust API documentation
   on the public items in the owning crate.
4. Review the HTML and downloaded example. Generated files under
   `docs/source/gallery/`, `docs/source/api/generated/` and `docs/build/`
   are disposable. Submit the source files and include the checks and
   expected numerical results in the merge request.

The `docs` CI job saves an HTML artifact for review. On the default branch,
the manual `publish:docs` job can publish that artifact to GitLab Pages.

## Release Rust and Python packages

Use one version for the workspace and the Python distribution. When preparing
a release, update `[workspace.package].version` and the six local dependency
versions under `[workspace.dependencies]` in the root `Cargo.toml`, then set
`[project].version` in `pyproject.toml` to match. The architecture tests
check the versions after Cargo resolves the workspace manifests.

From a clean checkout, use Cargo 1.90 or newer to verify the Rust packages.

```bash
cargo publish --workspace --exclude fluxel-pyo3 --registry crates-io --dry-run
```

This builds the packaged sources without uploading them. Cargo orders the
six library crates and the `fluxel-cfd` entry point by dependency. The
`fluxel-pyo3` crate is reserved for the Python build.

1. Configure `CARGO_REGISTRY_TOKEN` in GitLab as a masked, protected CI/CD
   variable scoped to the `crates-io` environment. The account must be able
   to publish all seven crates, including new names on the first release.
2. Use a new protected tag matching both manifests, with an optional leading
   `v`. The tag pipeline checks the versions before the Rust dry run and
   the Python wheel build.
3. Review the output of `build:crates`. Run `publish:crates` manually for
   crates.io and `publish:pypi` separately for PyPI. The two registries
   use independent credentials.
4. Check the published versions on crates.io and the generated Rust API on
   docs.rs. If publication stops partway through, check which versions
   reached the registry before retrying. Published versions cannot be
   overwritten.
