"""
Inspect an APIBM wall hit
=========================

The baffle sits at an angle of 45 degrees. The angular search follows an
arc at the sample radius. Compare the compressed hit points with their
original face indices before sending them to the solver.
"""

import numpy as np
import pyvista as pv
from mesh_view import GOLD, INK, TEAL, annulus, geometry, grid, scene

wall = geometry("annulus_baffle.obj")
mesh = annulus().build_axis_projected_mesh(
    wall, 1, [([1.2, 0.6, 0.25], [1.8, 1.0, 0.75], 1)]
)
hits = mesh.ap
faces = np.flatnonzero(hits.is_immersed_face)
points = hits.owner_bnd_point
assert len(faces) == len(points) > 0
np.testing.assert_allclose(points[:, 0], points[:, 1], atol=1e-12)
print("First face, distance", faces[0], hits.dist_owner_to_bnd[0])

# %%
# Gold points show the owner hits. Each blue arrow follows a triangle
# normal. The arrow direction depends on the order of the triangle vertices.

plot = scene()
sector = grid(mesh).extract_cells(np.all(mesh.cell_centers[:, :2] > 0, axis=1))
plot.add_mesh(sector, style="wireframe", color=INK, opacity=0.24)
plot.add_mesh(pv.read(wall), color=TEAL, opacity=0.65)
plot.add_points(
    points, color=GOLD, point_size=16, render_points_as_spheres=True
)
plot.add_arrows(points, hits.owner_bnd_normal, mag=0.18, color="#184cc2")
plot.camera_position = [(3, -2, 2), (1.02, 1.02, 0.5), (0, 0, 1)]
plot.parallel_scale = 0.96
plot.show()
