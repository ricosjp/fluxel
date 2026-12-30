# Export a mesh for ParaView

Run the exporters from the repository root. The YAML files and their OBJ
inputs are included in the checkout.

```bash
uv run --group examples python examples/export_apibm.py -c examples/configs/annulus_apibm.yaml
uv run --group examples python examples/export_gcibm.py -c examples/configs/annulus_gcibm.yaml
```

Open `examples/output/apibm/apibm_annulus.vtu` or
`examples/output/gcibm/gcibm_annulus.vtu` in ParaView. Select **Apply**,
choose **Surface With Edges** and inspect the finer cells near the wall.
A slice through the annulus makes it easier to distinguish angular and radial
subdivision.

The exporters create VTK hexahedra from `cell_corners`. In a cylindrical
mesh the straight edges of these elements are chords. For physical integration
use the original Fluxel measures.

Both exporters accept `n_cells_between_levels` as a top-level nonnegative
integer with a default of two. The [refinement guide](domain.md) compares
several widths.

The optional top-level YAML setting `max_cells` accepts a positive integer
or `null`. The baffle example uses parameter-space refinement regions. The
obstacle example specifies a fluid seed in world coordinates. To inspect
the same cases in Python, open the [gallery](../gallery/index.rst).
