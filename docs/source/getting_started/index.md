# Getting started

Generate your first mesh in Python or Rust. Both examples refine half a unit
cube and check the result before introducing any surface geometry.

## Use Fluxel in Rust

From your Cargo project, add the Rust package with `cargo add fluxel-cfd`
once it is published. To use a local checkout, run
`cargo add --path /path/to/fluxel/crates/fluxel-cfd` instead.
Open `fluxel_cfd` in the [API reference](../api/index.rst) for a Rust
example that builds nine cells without a Python runtime.

## Install the Python package

Use Python 3.12 or newer in a virtual environment. The distribution is named
`fluxel-cfd` and the module you import is `fluxel`.

```bash
python -m pip install fluxel-cfd
python -c "from fluxel import FluxelManager; print(FluxelManager.__name__)"
```

The second command should print `FluxelManager`. If pip builds from source,
install a Rust toolchain and a C linker first.

## Work from a checkout

From the directory containing `pyproject.toml` and `Cargo.toml`, use uv with
stable Rust. The project build backend compiles the PyO3 extension.

```bash
uv sync
uv run python docs/snippets/quickstart.py
```

After editing Rust files, rebuild the extension in the same environment before
checking Python behavior. Use `uv sync --reinstall-package fluxel-cfd`.
When an import fails, check which package your interpreter sees with
`python -c "import fluxel; print(fluxel.__file__)"`.

```{toctree}
:maxdepth: 1

quickstart
```
