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
2. `target_level` splits cells intersecting a surface. Without a surface it
   requests no splits.
3. Each `refinement_regions` entry is `(min, max, level)`. Only positive-volume
   overlaps count. Where requests overlap, the finest requested level wins.
4. Balancing refines coarse neighbours until touching leaves differ by at most
   one level. This can refine cells outside your requested regions.
5. `n_leaf_refinement` applies to **all** remaining leaves. Start at zero.
   The default of three multiplies their count by $8^3 = 512$.

The largest requested level plus the uniform refinement count must be at most
32. Set `max_cells` to bound the number of leaves at every stage. Exceeding
it raises `ValueError`. Memory also depends on faces, surface data, temporary
arrays and snapshots.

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
