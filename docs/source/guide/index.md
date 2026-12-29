# User guide

Choose the output your solver needs. Both methods start from the same
background-grid algorithm. You can try either method with `mesh_path=None`
to check connectivity before introducing a surface.

| Solver task | Call on `FluxelManager` | Result |
|---|---|---|
| Work with distances and intersection points on internal faces | `build_axis_projected_mesh` | `CfdAxisProjectedMesh` |
| Classify fluid and interpolate at reflected image points | `build_ghost_cell_mesh` | `CfdGhostCellMesh` |
| Move a rigid surface between time steps | `create_axis_projected_session` | `ApibmSession` |
| Explore manual refinement and coarsening | Create a separate `Forest` | Mutable Cartesian leaves |

```{toctree}
:maxdepth: 1

domain
arrays
immersed
motion
visualization
```
