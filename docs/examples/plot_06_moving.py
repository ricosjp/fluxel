"""
Move a wall on a fixed grid
===========================

Translate a square plate along X. The background stays fixed. The gold
markers follow the current compressed face hits, while the translucent
plate shows the posed OBJ surface. The translation is absolute.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyvista as pv
from mesh_view import GOLD, INK, TEAL, grid, scene

from fluxel import BoundingBox, FluxelManager

manager = FluxelManager(BoundingBox([0, 0, 0], [2, 1, 1]), [12, 6, 6], 0)
with TemporaryDirectory() as folder:
    wall = Path(folder) / "plate.obj"
    wall.write_text(
        "v 0 0.1 0.1\nv 0 0.9 0.1\nv 0 0.9 0.9\nv 0 0.1 0.9\nf 1 2 3\nf 1 3 4\n"
    )
    session = manager.create_axis_projected_session(str(wall), 0)
    plate = pv.read(wall)

# %%
# The grid does not change between frames. Keep its actor and move the
# plate. Replace the points because the set of cut faces can change.

before = session.snapshot()
plot = scene()
plot.add_mesh(grid(before), style="wireframe", color=INK, opacity=0.13)
actor = plot.add_mesh(plate, color=TEAL, opacity=0.85, show_edges=True)
plot.camera_position = [(4, -5, 3), (1, 0.5, 0.5), (0, 0, 1)]
plot.parallel_scale = 0.96
plot.open_gif("moving.gif", fps=12)
for phase in np.linspace(0, 2 * np.pi, 36, endpoint=False):
    x = 1 - 0.72 * np.cos(phase)
    mesh = session.update_ib([x, 0, 0], copy=False)
    assert np.shares_memory(mesh.cell_centers, before.cell_centers)
    hits = mesh.ap.owner_bnd_point
    assert len(hits) > 0
    np.testing.assert_allclose(hits[:, 0], x)
    actor.position = (x, 0, 0)
    plot.add_points(
        hits,
        name="hits",
        color=GOLD,
        point_size=14,
        render_points_as_spheres=True,
        reset_camera=False,
    )
    plot.write_frame()
plot.close()
