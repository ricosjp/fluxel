"""Exercise the examples and HTML produced by make document."""

import runpy
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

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
