"""
Split one of two cells
======================

The two meshes occupy the same unit cube. The navy outline on the left
shows the original two roots. On the right, the eight turquoise children
cover exactly half the volume. The coarse cell on the other side has four
neighbours across its left face.
"""

from mesh_view import INK, TEAL, grid, scene

from fluxel import BoundingBox, FluxelManager

manager = FluxelManager(BoundingBox([0, 0, 0], [1, 1, 1]), [2, 1, 1], 0)
original = manager.build_axis_projected_mesh(None, 0)
refined = manager.build_axis_projected_mesh(
    None, 0, [([0, 0, 0], [0.5, 1, 1], 1)]
)
assert original.n_cells == 2 and refined.n_cells == 9
assert original.cell_volumes.sum() == refined.cell_volumes.sum() == 1
print("Cell levels", refined.cell_levels)

# %%
# Translate only the display geometry to put both grids in the same view.

plot = scene()
for mesh, offset in [(original, 0), (refined, 1.6)]:
    cells = grid(mesh)
    cells.translate([offset, 0, 0], inplace=True)
    plot.add_mesh(
        cells,
        scalars="level",
        cmap=["#c3d7ec", TEAL],
        clim=(0, 1),
        show_scalar_bar=False,
        show_edges=True,
        edge_color=INK,
        line_width=2,
    )
plot.camera_position = [(0.2, -4, 2.5), (1.3, 0.5, 0.5), (0, 0, 1)]
plot.parallel_scale = 0.94
plot.show()
