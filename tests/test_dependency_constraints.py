"""Regression tests for security-sensitive package constraints."""

import re
from pathlib import Path

import tomllib
from packaging.markers import Marker

ROOT = Path(__file__).resolve().parents[1]
CERTIFI_FLOOR = (2026, 10, 19)


def _version_tuple(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")[:3]
    return int(major), int(minor), int(patch)


def test_certifi_constraint_and_lock_meet_security_floor() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text()
    lock = (ROOT / "poetry.lock").read_text()

    assert 'certifi = ">=2026.10.19"' in pyproject

    match = re.search(
        r'\[\[package\]\]\nname = "certifi"\nversion = "([^"]+)"',
        lock,
    )
    assert match is not None
    assert _version_tuple(match.group(1)) >= CERTIFI_FLOOR


def test_cost_and_all_extras_include_litellm_dependencies() -> None:
    with (ROOT / "poetry.lock").open("rb") as lock_file:
        packages = {package["name"]: package for package in tomllib.load(lock_file)["package"]}

    for name in ("litellm", "jinja2", "tiktoken", "tokenizers"):
        marker = Marker(packages[name]["markers"])
        for extra in ("cost", "all"):
            for minor in range(11, 16):
                version = f"3.{minor}"
                assert marker.evaluate(
                    {"extra": extra, "python_version": version, "python_full_version": f"{version}.0"}
                ), f"{name} is missing from the {extra} extra on Python {version}"
