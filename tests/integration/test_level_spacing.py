"""Minimum spacing between successive octree level changes."""

import numpy as np
import pytest

from fluxel import BoundingBox, Cylindrical, FluxelManager

BOX = BoundingBox([0, 0, 0], [6, 1, 1])
SLAB = [([0, 0, 0], [0.25, 1, 1], 3)]


def test_default_spacing_matches_two_layers() -> None:
    default = FluxelManager(BOX, [6, 1, 1], 0)
    explicit = FluxelManager(BOX, [6, 1, 1], 0, n_cells_between_levels=2)
    np.testing.assert_array_equal(
        default.build_axis_projected_mesh(None, 0, SLAB).cell_centers,
        explicit.build_axis_projected_mesh(None, 0, SLAB).cell_centers,
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (0, [3, 3, 2, 1, 0, 0, 0, 0, 0]),
        (1, [3, 3, 2, 1, 0, 0, 0, 0, 0]),
        (2, [3, 3, 2, 2, 2, 1, 1, 0, 0, 0, 0]),
        (3, [3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0]),
    ],
)
@pytest.mark.parametrize("uniform", [0, 1])
def test_spacing_before_uniform_refinement(
    width: int, expected: list[int], uniform: int
) -> None:
    manager = FluxelManager(
        BOX, [6, 1, 1], uniform, n_cells_between_levels=width
    )
    mesh = manager.build_axis_projected_mesh(None, 0, SLAB)
    # The slab spans Y and Z, so one sample per X column gives a cross-section.
    _, ids = np.unique(mesh.cell_centers[:, 0], return_index=True)
    np.testing.assert_array_equal(
        mesh.cell_levels[ids], np.repeat(expected, 2**uniform) + uniform
    )


def test_requested_and_buffer_layers_merge_across_build_methods() -> None:
    manager = FluxelManager(BOX, [6, 1, 1], 0, n_cells_between_levels=3)
    regions = [*SLAB, ([1.25, 0, 0], [1.5, 1, 1], 2)]
    ap = manager.build_axis_projected_mesh(None, 0, regions)
    gc = manager.build_ghost_cell_mesh(None, 0, [0.1] * 3, regions[::-1])
    np.testing.assert_array_equal(ap.cell_centers, gc.cell_centers)
    np.testing.assert_array_equal(ap.cell_levels, gc.cell_levels)
    # The second region extends the level-two layer to X=1.5. Its outer
    # edge now determines where the three level-one cells begin.
    _, ids = np.unique(ap.cell_centers[:, 0], return_index=True)
    np.testing.assert_array_equal(
        ap.cell_levels[ids], [3] * 2 + [2] * 5 + [1] * 3 + [0] * 3
    )


def test_spacing_survives_remesh_and_failed_cell_limit_check() -> None:
    # 2 level-three columns, 3 level-two, 4 level-one, and 3 roots.
    count = 2 * 8**2 + 3 * 4**2 + 4 * 2**2 + 3
    manager = FluxelManager(
        BOX, [6, 1, 1], 0, n_cells_between_levels=3, max_cells=count
    )
    session = manager.create_axis_projected_session(None, 0)
    assert session.remesh(refinement_regions=SLAB).n_cells == count
    assert session.remesh().n_cells == count

    limited = FluxelManager(
        BOX, [6, 1, 1], 0, n_cells_between_levels=3, max_cells=count - 1
    ).create_axis_projected_session(None, 0)
    with pytest.raises(ValueError, match="cell limit"):
        limited.remesh(refinement_regions=SLAB)
    assert limited.snapshot().n_cells == limited.remesh().n_cells == 6


def test_cylindrical_spacing_wraps_angular_seam() -> None:
    annulus = Cylindrical([0, 0, 0], 1, 2, 0, 2 * np.pi, 0, 1)
    manager = FluxelManager(annulus, [1, 8, 1], 0, n_cells_between_levels=3)
    region = ([1, 0, 0], [2, np.pi / 10, 1], 2)
    mesh = manager.build_axis_projected_mesh(None, 0, [region])
    # Three layers from the first angular half-root reach roots 6, 7, 0, 1.
    np.testing.assert_array_equal(np.bincount(mesh.cell_levels), [4, 28, 32])


@pytest.mark.parametrize("value", [-1, 1.5, "3"])
def test_spacing_requires_a_nonnegative_integer(
    value: int | float | str,
) -> None:
    with pytest.raises((OverflowError, TypeError)):
        FluxelManager(BOX, [6, 1, 1], 0, n_cells_between_levels=value)
