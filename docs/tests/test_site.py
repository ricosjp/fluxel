"""Exercise the examples and HTML produced by make document."""

from pathlib import Path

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
