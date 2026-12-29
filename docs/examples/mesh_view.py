"""Shared PyVista helpers for the Fluxel gallery."""

from pathlib import Path

import numpy as np
import pyvista as pv

from fluxel import Cylindrical, FluxelManager, ICfdMesh

INK = "#173349"
TEAL = "#28b9a7"
GOLD = "#ffab49"
BLUE = "#407dc1"


def geometry(name: str) -> str:
    """Find a downloaded OBJ next to this file or use the checkout fixture."""
    folder = Path(__file__).resolve().parent
    local = folder / name
    if local.is_file():
        return str(local)
    return str(folder.parents[1] / "examples" / "geometry" / name)


def annulus() -> FluxelManager:
    """A full turn of height one about the Z axis."""
    domain = Cylindrical([0, 0, 0], 1, 2, 0, 2 * np.pi, 0, 1)
    return FluxelManager(domain, [2, 8, 2], n_leaf_refinement=0)


def grid(mesh: ICfdMesh) -> pv.UnstructuredGrid:
    """Pack each row of eight world corners into a VTK hexahedron."""
    nodes = mesh.cell_corners.reshape(-1, 3)
    cells = np.arange(len(nodes)).reshape(-1, 8)
    result = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: cells}, nodes)
    result.cell_data["level"] = mesh.cell_levels
    return result


def scene() -> pv.Plotter:
    plot = pv.Plotter(window_size=(1080, 600))
    plot.set_background("#f2f7fa")
    plot.enable_parallel_projection()
    return plot
