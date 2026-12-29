# Use immersed-boundary data

Run this example from the checkout root. It builds two **different** meshes
using the baffle and the closed obstacle shipped under `examples/geometry/`.
Each result has its own cell indices.

```{literalinclude} ../../snippets/solver_arrays.py
:language: python
```

## APIBM · from a face to a hit

The axis-projected immersed boundary method stores hits on `mesh.ap`.
`np.flatnonzero` preserves the order of the true entries. For compressed row
`k`, `faces[k]` identifies the internal face and `owners[k]` selects a cell
in the owner field. Index the neighbour field in the same way.

Each side has its own distance, point, tangent, normal, triangle anchor and
patch ID. Multiple sheets can give different first hits on the two sides.
A distance of zero is valid at a sample on the surface. Near-boundary flags
identify candidates for a solver constraint. Your solver supplies the condition.

With `mesh_path=None`, the face mask has length F and contains only false
entries. The compressed arrays have zero rows. The Python patch map is
`{"empty": 0}`. See [the baffle](../gallery/plot_04_baffle.rst).

## GCIBM · from a ghost to its interpolation row

For the ghost-cell immersed boundary method, choose a world-space seed in a
non-intersecting cell in the fluid region. A seed inside a cell crossed by
the wall raises `ValueError` even if the point itself misses the wall.

Use `gc_cell_ids[k]` to locate the ghost. The two eight-column arrays give
the cell indices and coefficients at its reflected image point. Skip
zero-weight entries. Linear interpolation can have negative coefficients.

In this example, five of the ten rows have no contributing fluid cell.
The printed IDs are indices into the cell arrays. Inspect the wall and
the local resolution around these cells before using an interpolated value.

```{warning}
A row with no fluid candidates has a single weight of one on the ghost
itself. It passes a sum-to-one test. Check the active indices against
`gc_is_fluid` as above and provide a solver policy for unusable rows.
Rust reports `unresolved_stencils` and `interpolation_fallbacks` in
`BuildReport`. The one-shot Python API returns the mesh alone.
```

Without a surface a valid seed is still required. Every cell is fluid,
and the interpolation arrays keep their shape `(0, 8)`.
See [the reflected samples](../gallery/plot_05_ghost.rst) and
[the interpolation formula](../theory/immersed.md).
