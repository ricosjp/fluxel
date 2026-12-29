---
html_theme.sidebar_secondary.remove: true
---

# Fluxel

::::{container} fluxel-hero
:::{container} intro
**Python & Rust · {{ release }}**

Build adaptive meshes for CFD

Generate a Cartesian or cylindrical grid, resolve an immersed surface and
inspect the arrays that connect cells to faces.

[Build your first mesh](getting_started/quickstart.md) [Install](getting_started/index.md)
:::

```{figure} /gallery/images/sphx_glr_plot_03_annulus_001.png
:alt: Annular mesh with refined cells in teal on either side of a gold periodic seam.

[Explore the periodic seam](gallery/plot_03_annulus.rst)
```
::::

## Choose a starting point

::::{container} routes
:::{container} route
[Refine a region](getting_started/quickstart.md)

Split one root into eight children and account for every face at the interface.
:::
:::{container} route
[Find wall intersections](gallery/plot_04_baffle.rst)

Follow an axis-projected search through an annular grid to a radial baffle.
:::
:::{container} route
[Construct ghost cells](gallery/plot_05_ghost.rst)

Reflect samples across a closed obstacle and locate the interpolation rows.
:::
::::

## Connect to a solver

Fluxel supplies geometry, face connectivity and boundary data. Your solver
chooses the boundary conditions and transfers fields after a remesh.
Start with the [mesh data structure](guide/arrays.md) and use the
[API reference](api/index.rst) to find the Python and Rust entry points.
The [numerical methods](theory/index.md) explain the geometry and interpolation.
The [development guide](developer/index.md) traces the build through the Rust crates.

```{toctree}
:hidden:
:maxdepth: 2

Get started <getting_started/index>
guide/index
Gallery <gallery/index>
API <api/index>
Theory <theory/index>
developer/index
```
