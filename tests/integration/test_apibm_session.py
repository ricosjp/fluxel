"""Integration tests for APIBM moving-boundary session APIs."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from fluxel import Axis, BoundingBox, FluxelManager, quaternion_from_axis_angle


@pytest.fixture
def manager() -> FluxelManager:
    bbox = BoundingBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    return FluxelManager(bbox, base_res=[4, 4, 4], n_leaf_refinement=0)


def test_create_session_and_update_ib_keeps_topology(
    manager: FluxelManager,
) -> None:
    session = manager.create_axis_projected_session(None, target_level=0)
    mesh0 = session.mesh
    n_faces = len(mesh0.internal_faces_owner)
    n_cells = mesh0.n_cells

    mesh1 = session.update_ib(
        translation=[0.01, 0.0, 0.0],
        warn_outside_refinement=False,
    )

    assert mesh1.n_cells == n_cells
    assert len(mesh1.internal_faces_owner) == n_faces
    assert len(mesh1.ap.is_immersed_face) == n_faces
    assert list(session.translation) == pytest.approx([0.01, 0.0, 0.0])


def test_update_ib_warn_outside_refinement_can_be_silenced(
    manager: FluxelManager,
) -> None:
    session = manager.create_axis_projected_session(None, target_level=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.update_ib(
            translation=[0.0, 0.0, 0.0],
            warn_outside_refinement=False,
        )
    assert caught == []


def test_ap_payload_is_nested(manager: FluxelManager) -> None:
    mesh = manager.build_axis_projected_mesh(None, target_level=0)
    assert hasattr(mesh, "ap")
    assert isinstance(mesh.ap.is_immersed_face, np.ndarray)
    assert len(mesh.ap.is_immersed_face) == len(mesh.internal_faces_owner)


def test_quaternion_from_axis_angle_y_45deg() -> None:
    q = quaternion_from_axis_angle(Axis.Y, 45.0, degrees=True)
    q_vec = quaternion_from_axis_angle([0.0, 2.0, 0.0], np.pi / 4.0)
    half = np.pi / 8.0
    expected = [np.cos(half), 0.0, np.sin(half), 0.0]
    assert q == pytest.approx(expected)
    assert q_vec == pytest.approx(expected)


def test_update_ib_accepts_axis_angle_quaternion(
    manager: FluxelManager,
) -> None:
    session = manager.create_axis_projected_session(None, target_level=0)
    q = quaternion_from_axis_angle(Axis.Z, 90.0, degrees=True)
    session.update_ib(
        rotation_quaternion=q,
        warn_outside_refinement=False,
    )
    assert list(session.rotation_quaternion) == pytest.approx(q)


def test_update_ib_crosses_a_periodic_seam(tmp_path: Path) -> None:
    wall = tmp_path / "wall.obj"
    wall.write_text("v 0 -1 -1\nv 0 3 -1\nv 0 -1 3\nf 1 2 3\n")
    manager = FluxelManager(
        BoundingBox([0, 0, 0], [1, 1, 1]),
        [4, 1, 1],
        0,
        periodic=(True, False, False),
    )
    session = manager.create_axis_projected_session(str(wall), 0)
    for x, owner, neighbour in [(0.95, 0.075, 0.175), (0.05, 0.175, 0.075)]:
        mesh = session.update_ib([x, 0, 0], copy=False)
        np.testing.assert_array_equal(
            mesh.ap.is_immersed_face, mesh.internal_faces_winding == 1
        )
        np.testing.assert_allclose(mesh.ap.dist_owner_to_bnd, [owner])
        np.testing.assert_allclose(mesh.ap.dist_neighbour_to_bnd, [neighbour])
        np.testing.assert_allclose(mesh.ap.owner_bnd_point[:, 0], [x])
        np.testing.assert_allclose(mesh.ap.neighbour_bnd_point[:, 0], [x])
