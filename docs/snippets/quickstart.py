from fluxel import BoundingBox, FluxelManager

domain = BoundingBox([0, 0, 0], [1, 1, 1])
manager = FluxelManager(domain, base_res=[2, 1, 1], n_leaf_refinement=0)
mesh = manager.build_axis_projected_mesh(
    mesh_path=None,
    target_level=0,
    refinement_regions=[([0, 0, 0], [0.5, 1, 1], 1)],
)

owner = mesh.internal_faces_owner
neighbour = mesh.internal_faces_neighbour
split = mesh.cell_levels[owner] != mesh.cell_levels[neighbour]
print(
    f"{mesh.n_cells} cells, {split.sum()} coarse-fine faces, "
    f"volume {mesh.cell_volumes.sum()}"
)
