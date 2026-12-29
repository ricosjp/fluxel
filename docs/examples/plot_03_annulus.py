"""
Trace a periodic seam
=====================

Build an annular grid with an inner radius of one and an outer radius of
two. The default for a full turn connects the final angular sector to the
first. A small refinement interval straddles that seam.
"""

import numpy as np
import pyvista as pv
from mesh_view import GOLD, INK, TEAL, annulus, grid, scene

mesh = annulus().build_axis_projected_mesh(
    None, 0, [([1, 6.1, 0], [2, 0.15, 1], 1)]
)
seam = mesh.internal_faces_winding == 1
assert seam.any()
assert np.all(mesh.internal_faces_axis[seam] == 1)
assert np.isclose(mesh.cell_volumes.sum(), 3 * np.pi)
print("Periodic faces", seam.sum())

# %%
# A gold spoke marks the seam. Teal sectors are finer on both sides.
# Display edges are straight chords between mapped corners. Fluxel computes
# the volume from the curved sector, so use the supplied cell volumes.

plot = scene()
plot.add_mesh(
    grid(mesh),
    scalars="level",
    cmap=["#bdd4ed", TEAL],
    show_scalar_bar=False,
    show_edges=True,
    edge_color=INK,
    line_width=1.5,
)
plot.add_mesh(pv.Line((1, 0, 1.01), (2, 0, 1.01)), color=GOLD, line_width=9)
plot.camera_position = [(4, -6, 6), (0, 0, 0.5), (0, 0, 1)]
plot.parallel_scale = 1.94
plot.show()
