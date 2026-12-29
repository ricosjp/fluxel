"""Exercise the examples and HTML produced by make document."""

import runpy
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

import fluxel

SITE = Path(__file__).resolve().parents[1] / "build" / "html"


def page(path: str) -> BeautifulSoup:
    return BeautifulSoup(
        (SITE / path).read_text(encoding="utf-8"), "html.parser"
    )


def test_home_page() -> None:
    home = page("index.html")
    assert "Fluxel" in home.title.get_text()
    assert home.select_one("main h1") is not None


def test_quickstart(capsys: pytest.CaptureFixture[str]) -> None:
    code = SITE.parents[1] / "snippets" / "quickstart.py"
    mesh = runpy.run_path(str(code))["mesh"]
    assert mesh.n_cells == 9
    assert mesh.cell_volumes.sum() == 1.0
    assert (
        capsys.readouterr().out.strip()
        == "9 cells, 4 coarse-fine faces, volume 1.0"
    )
    assert "FluxelManager" in page("getting_started/quickstart.html").get_text()


def test_api_links_and_public_names() -> None:
    index = page("api/index.html").select_one("main").get_text()
    for name in fluxel.__all__:
        assert name in index
    manager = page("api/generated/fluxel.FluxelManager.html")
    assert manager.find(id="fluxel.FluxelManager.build_axis_projected_mesh")
    assert manager.find(id="fluxel.FluxelManager.build_ghost_cell_mesh")
    mesh = page("api/generated/fluxel.CfdAxisProjectedMesh.html")
    assert mesh.find(id="fluxel.CfdAxisProjectedMesh.internal_faces_winding")
    assert "builtins.FluxelManager" not in manager.get_text()
    assert (SITE / "rust/fluxel_engine/fn.build_apibm.html").is_file()
