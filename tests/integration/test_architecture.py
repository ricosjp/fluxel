"""Enforce crate boundaries independently of individual numerical algorithms."""

import json
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_rust_release_metadata() -> None:
    """Check the effective manifests after Cargo resolves inherited fields."""
    command = [
        "cargo",
        "metadata",
        "--format-version=1",
        "--no-deps",
        "--offline",
    ]
    metadata = json.loads(subprocess.check_output(command, cwd=ROOT))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for package in metadata["packages"]:
        assert package["version"] == project["version"]
        if package["name"] == "fluxel-pyo3":
            assert package["publish"] == []
            continue
        assert package["publish"] != []
        assert package["description"] and package["readme"]
        assert package["license"] == project["license"]
        assert package["repository"] == project["urls"]["Repository"]
        for dep in package["dependencies"]:
            if dep.get("path"):
                assert dep["req"] == f"^{project['version']}", dep["name"]


def test_crate_dependencies_follow_the_layer_boundaries() -> None:
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    allowed = {
        "fluxel-sfc": set(),
        "fluxel-core": {"fluxel-sfc"},
        "fluxel-geometry": {"fluxel-core", "fluxel-sfc"},
        "fluxel-mesh": {"fluxel-core", "fluxel-geometry"},
        "fluxel-ibm": {"fluxel-core", "fluxel-geometry", "fluxel-mesh"},
        "fluxel-engine": {
            "fluxel-core",
            "fluxel-sfc",
            "fluxel-geometry",
            "fluxel-mesh",
            "fluxel-ibm",
        },
        "fluxel-cfd": {
            "fluxel-engine",
            "fluxel-core",
            "fluxel-sfc",
            "fluxel-geometry",
            "fluxel-mesh",
            "fluxel-ibm",
        },
        "fluxel-pyo3": {
            "fluxel-engine",
            "fluxel-geometry",
            "fluxel-mesh",
            "fluxel-ibm",
        },
    }
    names = set()
    for member in workspace["members"]:
        manifest = tomllib.loads((ROOT / member / "Cargo.toml").read_text())
        name = manifest["package"]["name"]
        names.add(name)
        dependencies = manifest.get("dependencies", {})
        internal = {dep for dep in dependencies if dep.startswith("fluxel-")}
        assert internal <= allowed[name]
        if name != "fluxel-pyo3":
            assert not {"pyo3", "numpy"} & dependencies.keys()
        if name != "fluxel-engine":
            assert not {"stl_io", "wavefront_obj"} & dependencies.keys()
    assert names == allowed.keys()
    assert not (ROOT / "crates/fluxel-export/Cargo.toml").exists()
