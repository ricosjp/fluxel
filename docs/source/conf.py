"""Build the Fluxel documentation with the same package used in the examples."""

from importlib.metadata import version as package_version

project = "Fluxel"
author = "RICOS Co. Ltd."
version = release = package_version("fluxel-cfd")
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "numpydoc",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]
templates_path = ["_templates"]
autosummary_generate = ["api/index.rst"]
numpydoc_show_class_members = False
autodoc_member_order = "bysource"
myst_enable_extensions = ["colon_fence", "dollarmath"]
html_theme = "pydata_sphinx_theme"
html_title = f"Fluxel {release}"
html_theme_options = {
    "logo": {"text": "Fluxel"},
    "show_toc_level": 2,
    "header_links_before_dropdown": 6,
}
html_show_sourcelink = False
html_copy_source = False
html_last_updated_fmt = None
