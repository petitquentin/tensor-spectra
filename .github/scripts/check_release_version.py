"""Check that the version in pyproject.toml can be released to PyPI.

The version must not already be published and must be strictly greater than
every version already on PyPI. Prints the version on success, exits 1 otherwise.

Usage: python check_release_version.py [path/to/pyproject.toml]
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import tomllib
from packaging.version import Version

PYPI_URL = "https://pypi.org/pypi/{name}/json"


def published_versions(name: str) -> list[Version]:
    try:
        with urllib.request.urlopen(PYPI_URL.format(name=name), timeout=30) as response:
            releases = json.load(response)["releases"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:  # project not yet on PyPI
            return []
        raise
    return [Version(v) for v, files in releases.items() if files]


def main() -> int:
    pyproject = Path(sys.argv[1] if len(sys.argv) > 1 else "pyproject.toml")
    project = tomllib.loads(pyproject.read_text())["project"]
    name, version = project["name"], Version(project["version"])

    existing = published_versions(name)
    if version in existing:
        print(f"::error::{name} {version} is already on PyPI; bump project.version.")
        return 1
    latest = max(existing, default=None)
    if latest is not None and version <= latest:
        print(f"::error::{name} {version} must be greater than the latest PyPI release {latest}.")
        return 1
    print(version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
