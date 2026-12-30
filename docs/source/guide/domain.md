# Domains and refinement

## Select a coordinate system

| Quantity | `BoundingBox` | `Cylindrical` |
|---|---|---|
| Root counts and refinement bounds | X, Y, Z | Radius, angle in radians, axial offset |
| Default periodic axes | None | Angle for a full turn only |
| Cell samples, surface vertices and fluid seed | World coordinates | World coordinates |
| Face minima and maxima | World coordinates | Radius, angle, axial offset |

All lengths use the same units as the input surface. Cartesian bounds include
the lower face and exclude the upper face for point location. Each axis must
have positive finite extent. Each root count must be positive, with at most
$2^{26}$ roots in total.

An annulus revolves around a line through `origin` parallel to world Z.
Require `0 < r_min < r_max`, `z_min < z_max` and an angular span in
$(0,2\pi]$. A root may span at most $\pi/2$, so a full turn needs at least
four angular roots. A seed at radius 1.5 and angle $\pi$ with an origin of
zero has world coordinates `[-1.5, 0, z]`.

## Decide which cells to split

1. `base_res` sets the root counts. Cell indices are local to a particular build.
2. Before each split up to `target_level`, flag the cells intersecting the
   surface and expand those flags by `n_cells_between_levels` neighbour
   steps (default two). Without a surface this step requests no splits.
3. Each `refinement_regions` entry is `(min, max, level)`. Only positive-volume
   overlaps count. Where requests overlap, the finest requested level wins.
4. The same count sets the minimum width of each intermediate level.
   Use zero to disable expansion and keep ordinary 2:1 balance.
5. Balancing refines coarse neighbours until touching leaves differ by at most
   one level. This can refine cells outside your requested regions.
6. `n_leaf_refinement` applies to **all** remaining leaves. Start at zero.
   The default of three multiplies their count by $8^3 = 512$.

The largest requested level plus the uniform refinement count must be at most
32. Set `max_cells` to bound the number of leaves at every stage. Exceeding
it raises `ValueError`. Memory also depends on faces, surface data, temporary
arrays and snapshots.

## Extend the finest level around a surface

Suppose a plane cuts a single column of level 3 cells. With `target_level=4`
and `n_cells_between_levels=2`, Fluxel flags that column and two neighbours
on each side. All five columns split into level 4 cells. This gives ten
finest cells along the normal, before any final uniform refinement.

Each pass starts from fresh intersections. Only the split flags expand, so
neighbouring cells retain their actual boundary classification. A step can
cross a face, edge or corner. Layers wrap across periodic axes and stop at
physical boundaries. On cylinders the steps follow the logical radial,
angular and axial axes. Session remeshing repeats the expansion at the new
pose. A fixed-grid update leaves the refined area in place.

## Control the width of a level transition

For example, refine a thin slab next to the left wall to level 3. Request
at least three cells at level 2 and again at level 1 before returning to
the root grid.

```python
from fluxel import BoundingBox, FluxelManager

box = BoundingBox([0, 0, 0], [6, 1, 1])
manager = FluxelManager(
    box, [6, 1, 1], n_leaf_refinement=0, n_cells_between_levels=3
)
mesh = manager.build_axis_projected_mesh(
    None, target_level=0, refinement_regions=[([0, 0, 0], [0.25, 1, 1], 3)]
)
assert mesh.n_cells == 195
```

Each row shows the number of cells along a line parallel to X in this slab
example. Splitting a parent creates eight children, so level 1 can be wider
than requested.

| `n_cells_between_levels` | Level 3 | Level 2 | Level 1 | Level 0 |
|---|---:|---:|---:|---:|
| 0 or 1 | 2 | 1 | 1 | 5 |
| 2 (default) | 2 | 3 | 2 | 4 |
| 3 | 2 | 3 | 4 | 3 |

Region boxes keep their specified bounds. Only the intermediate levels
around them receive extra layers. These layers merge where they overlap
other region or surface requests.

## Connect periodic faces

```python
from fluxel import BoundingBox, FluxelManager

box = BoundingBox([0, 0, 0], [1, 1, 1])
manager = FluxelManager(box, [1, 1, 1], 1, periodic=(True, False, False))
mesh = manager.build_axis_projected_mesh(None, 0)
assert mesh.internal_faces_winding.sum() == 4
```

A periodic connection is an internal face. It joins the positive edge to the
negative edge. The two cells can even be the same cell on an unsplit axis.
Use `internal_faces_winding` to identify wraps. Compute displacements in the
appropriate periodic image before using centre differences.

On a full turn, `([1, 6.1, 0], [2, 0.15, 1], 1)` requests refinement on
both sides of the angular seam for `theta_start=0`. A Cartesian box or a
sector rejects a reversed interval, even if its second axis is periodic.

See [the periodic seam](../gallery/plot_03_annulus.rst) and
[the balance example](../gallery/plot_02_balance.rst).
