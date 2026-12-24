"""Validate the release event before building and the artifact pair before testing."""

import os
import sys
import tarfile
import tomllib
import zipfile
from email import message_from_bytes
from pathlib import Path

from packaging.version import Version

project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
version = project["version"]
if project["name"] != "py-covx":
    raise SystemExit("Expected project py-covx")


def check_release():
    if any(c.startswith("Private ::") for c in project.get("classifiers", [])):
        raise SystemExit("Refusing to publish a private package")
    parsed = Version(version)
    if parsed.is_prerelease or parsed.local or os.environ["PRERELEASE"] != "false":
        raise SystemExit("Refusing a prerelease, development or local version")
    if os.environ["RELEASE_TAG"] != f"v{version}":
        raise SystemExit(f"Expected release tag v{version}")


def check_metadata(data):
    metadata = message_from_bytes(data)
    if metadata.get_all("Name") != ["py-covx"] or metadata.get_all("Version") != [version]:
        raise SystemExit("Distribution metadata does not match pyproject.toml")


def check_dist():
    stem = f"py_covx-{version}"
    wheel = Path(f"dist/{stem}-py3-none-any.whl")
    sdist = Path(f"dist/{stem}.tar.gz")
    if set(Path("dist").iterdir()) != {wheel, sdist}:
        raise SystemExit(f"Expected only {wheel} and {sdist}")
    with zipfile.ZipFile(wheel) as archive:
        check_metadata(archive.read(f"{stem}.dist-info/METADATA"))
    with tarfile.open(sdist) as archive:
        check_metadata(archive.extractfile(f"{stem}/PKG-INFO").read())


if sys.argv[1:] == ["release"]:
    check_release()
elif sys.argv[1:] == ["dist"]:
    check_dist()
else:
    raise SystemExit("Expected release or dist")
