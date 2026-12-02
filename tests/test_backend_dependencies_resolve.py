"""Contracts for dependency sets used by isolated metric backends."""

import os
import re
import subprocess

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from ayase.backend_dependencies import BACKEND_DEPENDENCIES, managed_pip_options
from ayase.managed_module import _managed_requirements


@pytest.mark.parametrize("name", sorted(BACKEND_DEPENDENCIES))
def test_managed_requirements_are_well_formed(name):
    requirements = _managed_requirements(BACKEND_DEPENDENCIES[name])
    parsed = [Requirement(item) for item in requirements]
    names = {item.name.lower().replace("_", "-") for item in parsed}
    assert not {"opencv-python", "opencv-python-headless"} <= names
    assert all(not re.search(r"(?:==|===)\s*$", item) for item in requirements)
    transformers = next((item for item in parsed if item.name.lower() == "transformers"), None)
    if transformers and any(
        spec.operator == "==" and Version(spec.version) < Version("4.30")
        for spec in transformers.specifier
    ):
        hub = next(item for item in parsed if item.name.lower() == "huggingface-hub")
        assert hub.specifier and Version("0.26") not in hub.specifier


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("AYASE_NETWORK_TESTS") != "1", reason="opt in to index access")
@pytest.mark.parametrize("name", sorted(BACKEND_DEPENDENCIES))
def test_managed_requirements_resolve(name):
    dependency = BACKEND_DEPENDENCIES[name]
    command = [
        "uv", "pip", "compile", "--index-strategy", "unsafe-best-match",
        "--python-version", dependency.python_version,
        # Open3D 0.20 publishes x86-64 wheels for glibc 2.35 and newer.
        "--python-platform", "x86_64-manylinux_2_35",
        *managed_pip_options(dependency),
    ]
    for requirements, options in (
        (_managed_requirements(dependency), []),
        (dependency.no_deps_requirements, ["--no-deps"]),
    ):
        if requirements:
            result = subprocess.run(
                [*command, *options, "-"], input="\n".join(requirements), text=True,
                capture_output=True, timeout=300,
            )
            assert result.returncode == 0, result.stderr
