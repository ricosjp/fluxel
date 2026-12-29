from math import tau

import numpy as np

from fluxel import Cylindrical, FluxelManager

domain = Cylindrical([0, 0, 0], 1, 2, 0, tau, 0, 1)
manager = FluxelManager(domain, [2, 8, 2], n_leaf_refinement=0)

ap = manager.build_axis_projected_mesh(
    "examples/geometry/annulus_baffle.obj", target_level=1
)
faces = np.flatnonzero(ap.ap.is_immersed_face)
owners = ap.internal_faces_owner[faces]
distances = ap.ap.dist_owner_to_bnd
assert len(faces) == len(distances)
# Row k uses faces[k], owners[k] and distances[k].

gc = manager.build_ghost_cell_mesh(
    "examples/geometry/annulus_obstacle.obj",
    target_level=1,
    fluid_seed_point=[-1.5, 0, 0.5],
)
ghosts = gc.gc_cell_ids
indices = gc.gc_interp_stencil_indices
weights = gc.gc_interp_stencil_weights
active = weights != 0
usable = np.all(~active | gc.gc_is_fluid[indices], axis=1)
print("Rows to handle separately", ghosts[~usable])
