# -*- coding: utf-8 -*-
"""The wheel must carry NO third-party asset. Ever.

Until 2026-08-16 this package shipped `unitport/sim_models/go2.xml` plus its
BSD-3-Clause LICENSE — a MuJoCo Menagerie derivative riding inside what is
supposed to be a connector. It was deleted; the canvas now derives the model
from the user's own Menagerie copy and delivers it with the `start-sim` command
(`sim_review._resolve_model`, `runner._build_sim`).

This guard is written against what the package DECLARES and what is on disk,
because the failure mode is a file quietly reappearing next to the code that
wants it.
"""

from __future__ import annotations

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "unitport"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# Containers that carry someone else's geometry, materials or scene description.
ASSET_SUFFIXES = {".xml", ".mjcf", ".urdf", ".usd", ".usda", ".usdc", ".usdz",
                  ".stl", ".obj", ".dae", ".msh", ".ply", ".glb", ".gltf",
                  ".png", ".jpg", ".jpeg", ".tga", ".exr", ".npz"}


def test_no_asset_files_inside_the_package():
    found = [p.relative_to(PKG).as_posix()
             for p in PKG.rglob("*")
             if p.is_file() and p.suffix.lower() in ASSET_SUFFIXES]
    assert not found, (
        "third-party asset containers found inside the wheel: " + ", ".join(found)
        + " — this package is a connector and ships no robot data; deliver the "
          "model with the command instead (see sim_review._resolve_model)"
    )


#: Third-party CODE the training payload carries (isaaclab_targets_design.md IT-D7),
#: each with the licence its terms require to travel with it. Code, never assets:
#: every file under these directories must be source or text, checked below.
THIRD_PARTY_CODE = PKG / "remote_payload" / "third_party"
THIRD_PARTY_PACKAGES = {"rsl_rl", "unitport_isaaclab_rl_cfg"}
CODE_SUFFIXES = {".py", ".txt"}


def _declared_code_licence(p: Path) -> bool:
    try:
        rel = p.relative_to(THIRD_PARTY_CODE)
    except ValueError:
        return False
    return len(rel.parts) == 2 and rel.parts[0] in THIRD_PARTY_PACKAGES


def test_no_third_party_license_files_inside_the_package():
    """A LICENSE file in here means someone else's content came with it -- which is
    allowed only for a declared third-party CODE package, whose licence must ship."""
    found = [p.relative_to(PKG).as_posix()
             for p in PKG.rglob("*")
             if p.is_file() and ("LICENSE" in p.name.upper() or "COPYING" in p.name.upper())
             and not _declared_code_licence(p)]
    assert not found, (
        "third-party licence files inside the wheel: " + ", ".join(found)
        + " — they are only ever needed because an asset is shipping alongside them"
    )


def test_vendored_third_party_code_is_code_only():
    """The licence exemption above holds only while those packages carry no data."""
    present = {p.name for p in THIRD_PARTY_CODE.iterdir() if p.is_dir() and p.name != "__pycache__"} \
        if THIRD_PARTY_CODE.is_dir() else set()
    assert present <= THIRD_PARTY_PACKAGES, (
        f"undeclared third-party package(s) {sorted(present - THIRD_PARTY_PACKAGES)}: "
        "declare them here and in third_party/README.txt, or remove them")
    bad = [p.relative_to(PKG).as_posix() for p in THIRD_PARTY_CODE.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in CODE_SUFFIXES]
    assert not bad, f"non-code files in vendored third-party code: {bad}"


def test_package_data_declares_no_assets():
    """Belt and braces: even if the file is absent today, the manifest must not
    invite it back."""
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(r"\[tool\.setuptools\.package-data\](.*?)(?=\n\[|\Z)", text, re.S)
    assert block, "package-data block missing from pyproject.toml"
    body = block.group(1)
    entries = re.findall(r'"([^"]+)"', body)
    bad = [e for e in entries
           if Path(e).suffix.lower() in ASSET_SUFFIXES or "sim_models" in e]
    assert not bad, f"package-data would ship asset files: {bad}"


def test_sim_review_has_no_bundled_model_fallback():
    src = (PKG / "sim_review.py").read_text(encoding="utf-8")
    assert "sim_models" not in src, (
        "sim_review still reaches for a package-local model directory"
    )
    assert "--model" in src, "the model must arrive as an enumerated argument"
