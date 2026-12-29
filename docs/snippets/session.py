import numpy as np

from fluxel import BoundingBox, FluxelManager

box = BoundingBox([-1, -1, -1], [3, 3, 2])
manager = FluxelManager(box, [8, 8, 6], 0, max_cells=100_000)
session = manager.create_axis_projected_session(
    "examples/geometry/annulus_obstacle.obj", target_level=0
)
before = session.snapshot()
after = session.update_ib(translation=[0.2, 0, 0], copy=False)
assert np.shares_memory(before.cell_centers, after.cell_centers)

rebuilt = session.remesh(target_level=1, copy=False)
assert not np.shares_memory(after.cell_centers, rebuilt.cell_centers)
assert rebuilt.n_cells > after.n_cells
