"""Exercise the examples and HTML produced by make document."""

import runpy
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from bs4 import BeautifulSoup
from PIL import Image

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


def test_site_logo() -> None:
    home = page("index.html")
    brand = home.select_one("header .navbar-brand")
    assert brand.get_text(strip=True) == "Fluxel"
    icon = home.select_one('link[rel~="icon"]')
    assert icon is not None
    assert (SITE / icon["href"]).is_file()
    assert {img["src"] for img in brand.select("img")} == {icon["href"]}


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
    assert (SITE / "rust/fluxel_cfd/index.html").is_file()
    assert (SITE / "rust/fluxel_engine/fn.build_apibm.html").is_file()


def test_gallery_renders_all_examples() -> None:
    scripts = list((SITE.parents[1] / "examples").glob("plot_*.py"))
    assert scripts
    for script in scripts:
        gallery = page(f"gallery/{script.stem}.html")
        image = gallery.select_one("main img.sphx-glr-single-img")
        assert image, script
        with Image.open(SITE / "gallery" / image["src"]) as rendered:
            assert rendered.width >= 600
            assert rendered.convert("L").getextrema()[0] < 180
            if "moving" in script.name:
                assert rendered.n_frames > 1


def test_solver_examples() -> None:
    samples = SITE.parents[1] / "snippets"
    arrays = runpy.run_path(str(samples / "solver_arrays.py"))
    assert arrays["faces"].size > 0
    assert arrays["owners"].shape == arrays["distances"].shape
    assert arrays["weights"].shape == (len(arrays["ghosts"]), 8)
    assert len(arrays["ghosts"]) == 10
    assert np.count_nonzero(arrays["usable"]) == 5
    empty = arrays["manager"].build_ghost_cell_mesh(None, 0, [-1.5, 0, 0.5])
    assert empty.gc_is_fluid.all()
    assert empty.gc_interp_stencil_weights.shape == (0, 8)
    session = runpy.run_path(str(samples / "session.py"))
    assert np.shares_memory(
        session["before"].cell_centers, session["after"].cell_centers
    )
    assert not np.shares_memory(
        session["after"].cell_centers, session["rebuilt"].cell_centers
    )


def test_methods_and_development() -> None:
    for topic in ("grid", "immersed"):
        assert page(f"theory/{topic}.html").select_one("main .math")
    assert page("developer/index.html").select_one("main .mermaid")


def test_local_links() -> None:
    broken = []
    for source in SITE.rglob("*.html"):
        path = source.relative_to(SITE)
        if path.parts[0] == "rust":
            continue
        for tag in page(str(path)).select("a[href], img[src]"):
            target = urlsplit(tag.get("href") or tag.get("src") or "")
            if target.scheme or target.netloc or not target.path:
                continue
            if not (source.parent / unquote(target.path)).is_file():
                broken.append((path, target.path))
    assert not broken
