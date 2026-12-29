"""Build the Fluxel documentation with the same package used in the examples."""

from importlib.metadata import version as package_version

import pyvista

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
    "sphinx_gallery.gen_gallery",
]
pyvista.BUILDING_GALLERY = True
pyvista.OFF_SCREEN = True
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "gallery",
    "ignore_pattern": r"mesh_view\.py$",
    "image_scrapers": ("pyvista",),
    "within_subsection_order": "FileNameSortKey",
    "run_stale_examples": True,
    "abort_on_example_error": True,
    "download_all_examples": False,
}
templates_path = ["_templates"]
autosummary_generate = ["api/index.rst"]
numpydoc_show_class_members = False
autodoc_member_order = "bysource"
myst_enable_extensions = ["colon_fence", "dollarmath", "substitution"]
myst_substitutions = {"release": release}
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["fluxel.css"]
html_logo = html_favicon = "_static/mark.svg"
html_title = f"Fluxel {release}"
html_theme_options = {
    "logo": {"text": "Fluxel"},
    "show_toc_level": 2,
    "header_links_before_dropdown": 6,
}
html_show_sourcelink = False
html_copy_source = False
html_last_updated_fmt = None
