# Refine half a cube

Start with two cells that share a face at `x = 0.5`. Split only the left cell.
Before using a solver, check the number of cells, the number of faces between
different levels and the total volume.

```{literalinclude} ../../snippets/quickstart.py
:language: python
```

Expected output

```text
9 cells, 4 coarse-fine faces, volume 1.0
```

## Read the result

```{figure} /gallery/images/sphx_glr_plot_01_cells_001.png
:alt: Two equal cells on the left. On the right, eight teal children replace one of them.

The [split cube example](../gallery/plot_01_cells.rst) draws both meshes from their world corners.
```

- **9 cells.** The left root becomes eight children. The right root touches
  the refinement box on a face only, so it stays intact.
- **4 coarse-fine faces.** Four small faces cover the left side of the coarse
  cell. The same coarse cell index appears four times. Each row describes
  one part of the interface.
- **Volume 1.0.** The sum stays equal to the volume of the unit cube.

The array `split` has one entry per internal face. Use it to inspect just
the four interfaces, for example with `mesh.internal_faces_area[split]`.

## Try a different refinement

Set `refinement_regions=[]` and rerun. You should get two cells, no coarse-fine
faces and the same total volume. With no surface (`mesh_path=None`), raising
`target_level` alone has no effect. Setting `n_leaf_refinement=1` splits
**every** remaining leaf once, taking the original nine cells to 72.

```{tip}
Set `max_cells` on `FluxelManager` to catch unexpectedly large grids. A limit
of 8 rejects the nine-cell example with `ValueError`.
```
