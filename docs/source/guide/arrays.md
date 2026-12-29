# Mesh data structure

Think of the result as separate tables. A row in one table may point to rows
in another. The counts below belong to the mesh you just built.

| Symbol | Count |
|---|---|
| C | `mesh.n_cells`, including non-fluid cells |
| F | `len(mesh.internal_faces_owner)` |
| B | `len(mesh.domain_bnd_faces_owner)` |
| H | `mesh.ap.is_immersed_face.sum()` for APIBM |
| G | `len(mesh.gc_cell_ids)` for GCIBM |

## Common arrays

| Array | Shape | NumPy dtype | Meaning |
|---|---|---|---|
| `cell_centers` | (C, 3) | float64 | World sample used by the solver |
| `cell_centroids` | (C, 3) | float64 | Volume centroid in world coordinates |
| `cell_sizes` | (C, 3) | float64 | Edge lengths or radial, arc and axial widths |
| `cell_volumes` | (C,) | float64 | Integrated physical volume |
| `cell_corners` | (C, 8, 3) | float64 | World points in VTK hexahedron order |
| `cell_levels` | (C,) | uint8 | Root level zero, increasing by one per split |
| `internal_faces_owner`, `internal_faces_neighbour` | (F,) | uintp | Cell indices |
| `internal_faces_axis` | (F,) | uint8 | Logical axis 0, 1 or 2 |
| `internal_faces_winding` | (F,) | int8 | One for a periodic wrap, zero otherwise |
| `internal_faces_area` | (F, 3) | float64 | Area vector toward increasing logical coordinate |
| `internal_faces_min`, `internal_faces_max` | (F, 3) | float64 | Parameter bounds of that face |
| `domain_bnd_faces_owner` | (B,) | uintp | Adjacent cell |
| `domain_bnd_faces_dir` | (B,) | uint8 | Minus and plus pairs, ordered by axis, codes 0–5 |
| `domain_bnd_faces_area` | (B, 3) | float64 | Outward area vector |
| `domain_bnd_faces_min`, `domain_bnd_faces_max` | (B, 3) | float64 | Parameter bounds |

A face between a coarse cell and four finer cells contributes four rows.
Use the area vector of each row exactly once. When accumulating a signed
flux, add it to the owner and subtract it from the neighbour, or use the
opposite convention consistently. Repeated cell indices require a reduction
such as `np.add.at`.

On an annulus the mapped parameter midpoint can differ from the volume
centroid. Use `cell_volumes` for integration and `cell_corners` for display.
The magnitude of an integrated normal can be smaller than the curved area.

## Method-specific arrays

| Array | Shape | NumPy dtype | Row key |
|---|---|---|---|
| `ap.is_immersed_face` | (F,) | bool | Internal face |
| `ap.dist_owner_to_bnd`, `ap.dist_neighbour_to_bnd` | (H,) | float64 | Compressed hit |
| `ap.owner_near_boundary`, `ap.neighbour_near_boundary` | (H,) | bool | Short distance on the indicated side |
| `ap.owner_bnd_anchor_id`, `ap.owner_bnd_patch_id` | (H,) | uintp | Triangle and patch, also available for neighbour |
| `ap.owner_bnd_point`, `ap.owner_bnd_normal`, `ap.owner_bnd_tangent` | (H, 3) | float64 | Compressed hit, also available for neighbour |
| `gc_is_fluid` | (C,) | bool | Cell |
| `gc_cell_ids` | (G,) | uintp | Ghost row to cell |
| `gc_bnd_anchor_ids`, `gc_bnd_patch_ids` | (G,) | uintp | Triangle and patch of the closest point |
| `gc_image_points`, `gc_bnd_intercepts` | (G, 3) | float64 | Ghost row |
| `gc_interp_stencil_indices` | (G, 8) | uintp | Ghost row to candidate cells |
| `gc_interp_stencil_weights` | (G, 8) | float64 | Coefficient for each candidate |

Look up the integer ID of a named patch in `mesh.patch_name_to_id`.
For example, if internal faces 2 and 6 are immersed, `ap.dist_owner_to_bnd[1]`
belongs to face 6. A ghost row stores its cell index explicitly in
`gc_cell_ids`. Read [the worked mapping](immersed.md) before indexing a field.
