"""
Follow a 2:1 transition
=======================

A level-three request touches the interface between two roots. Compare
the manual forest before and after enforcing balance. Set the automatic
builder's ``n_cells_between_levels`` to zero to isolate the same balance step.
"""

import numpy as np
from mesh_view import BLUE, INK, TEAL, grid, scene

from fluxel import BoundingBox, FluxelManager, Forest

domain = BoundingBox([0, 0, 0], [2, 1, 1])
request = ([0.75, 0, 0], [1, 0.25, 0.25], 3)
forest = Forest(domain, [2, 1, 1])
forest.refine_by_bbox(*request)
before = forest.num_cells()
forest.enforce_2_to_1_balance()
mesh = FluxelManager(
    domain, [2, 1, 1], 0, n_cells_between_levels=0
).build_axis_projected_mesh(None, 0, [request])
assert before == 23 and forest.num_cells() == mesh.n_cells == 37
levels = mesh.cell_levels.astype(int)
jumps = (
    levels[mesh.internal_faces_owner] - levels[mesh.internal_faces_neighbour]
)
assert np.max(np.abs(jumps)) == 1
print(f"{before} requested leaves, {mesh.n_cells} balanced leaves")

# %%
# Cut close to the bottom of the box. Blue, teal and orange denote levels
# one, two and three. The fine cells trigger splits across the root interface.

section = grid(mesh).slice(normal="z", origin=[0, 0, 0.05])
plot = scene()
plot.add_mesh(
    section,
    scalars="level",
    cmap=[BLUE, TEAL, "#ffab49"],
    n_colors=3,
    show_scalar_bar=False,
    lighting=False,
    show_edges=True,
    edge_color=INK,
    line_width=3,
)
plot.view_xy()
plot.parallel_scale = 0.62
plot.show()
