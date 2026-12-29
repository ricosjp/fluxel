"""Check the data behind the gallery figures and downloaded scripts."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import pyvista as pv
from docs.examples import mesh_view


def test_surface_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "annulus_baffle.obj"
    source = Path(mesh_view.geometry(name))
    assert source.is_file()

    wall = copyfile(source, tmp_path / name)
    monkeypatch.setattr(mesh_view, "__file__", str(tmp_path / "mesh_view.py"))
    assert Path(mesh_view.geometry(name)) == wall


def test_annular_hexahedra() -> None:
    mesh = mesh_view.annulus().build_axis_projected_mesh(None, 0)
    cells = mesh_view.grid(mesh)
    assert cells.n_cells == 32
    assert np.all(cells.celltypes == pv.CellType.HEXAHEDRON)
    np.testing.assert_allclose(cells.bounds, [-2, 2, -2, 2, 0, 1])
    np.testing.assert_allclose(mesh.cell_volumes.sum(), 3 * np.pi)
    np.testing.assert_array_equal(cells.cell_data["level"], mesh.cell_levels)
    np.testing.assert_array_equal(
        cells.points[cells.cells_dict[pv.CellType.HEXAHEDRON]],
        mesh.cell_corners,
    )


def test_camera() -> None:
    plot = mesh_view.scene()
    try:
        assert plot.camera.parallel_projection
        assert plot.window_size[0] > plot.window_size[1]
    finally:
        plot.close()
