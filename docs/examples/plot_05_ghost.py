"""
Reflect ghost cells across a wall
=================================

Start the flood fill at a world point on the negative X axis. The gold
samples lie in ghost cells. Each teal image point lies the same distance
past the nearest surface point on the line from the ghost sample.
"""

import numpy as np
import pyvista as pv
from mesh_view import GOLD, INK, TEAL, annulus, geometry, scene

obstacle = geometry("annulus_obstacle.obj")
mesh = annulus().build_ghost_cell_mesh(obstacle, 1, [-1.5, 0, 0.5])
ghosts = mesh.cell_centers[mesh.gc_cell_ids]
images = mesh.gc_image_points
assert len(ghosts) > 0
np.testing.assert_allclose(images, 2 * mesh.gc_bnd_intercepts - ghosts)
np.testing.assert_allclose(mesh.gc_interp_stencil_weights.sum(axis=1), 1)
print("Ghost rows and columns", mesh.gc_interp_stencil_indices.shape)

# %%
# Draw a separate line for each pair. A row summing to one can still
# reference the ghost itself if no fluid samples were found.

plot = scene()
plot.add_mesh(pv.read(obstacle), color="#9db6d8", opacity=0.28, show_edges=True)
pairs = np.stack((ghosts, images), axis=1).reshape(-1, 3)
plot.add_lines(pairs, color=INK, width=3)
plot.add_points(
    ghosts, color=GOLD, point_size=22, render_points_as_spheres=True
)
plot.add_points(
    images, color=TEAL, point_size=22, render_points_as_spheres=True
)
plot.view_isometric()
plot.show()
