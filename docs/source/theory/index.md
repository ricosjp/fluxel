# Numerical methods

Start with a mesh you can check by hand. In the [unit cube](../getting_started/quickstart.md),
one root splits into eight equal children. In the [annulus](../gallery/plot_03_annulus.rst),
one split still gives eight children, but those in the outer radial layer
occupy more volume than those in the inner layer.

```{toctree}
:maxdepth: 2

grid
immersed
```

## Glossary

| Term | Meaning in Fluxel |
|---|---|
| Tree | One root of the background grid and its descendants |
| Leaf | A cell with no children in the current forest |
| Sample | The mapped parameter midpoint used for queries and interpolation |
| Centroid | The first moment of a cell divided by its volume |
| Owner | The cell from which an internal face points along the positive logical axis |
| Winding | A marker for a connection across a periodic edge |
| Intersected cell | A leaf whose volume meets the surface, including its boundary |
| Immersed face | An internal connection with a pair of axis-projected hits |
| Ghost | A non-fluid cell with at least one fluid neighbour across a face |
| Stencil | Cell indices and coefficients for estimating a value at an image point |
