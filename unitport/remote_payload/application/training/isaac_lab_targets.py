"""The Isaac Lab generations UnitPort compiles for (isaaclab_targets_design.md IT-D1).

THE ONLY PLACE A GENERATION IS DEFINED OR DERIVED. The compiler, the bundle
finalizer, the server agent and the local helper all import this module (the
helper and agent load it from the training payload by path), so a version
number can never be mapped to a generation in two different ways.

Two generations, decided per run from the machine that will train:

* ``il3`` — Isaac Lab 3.0 GA. The official fleet. Newton and PhysX.
* ``il2`` — Isaac Lab 2.3.x. Users' own machines. PhysX only.

Isaac Lab 3.0 betas (isaaclab 6.x) and 2.2 and older are refused by name.

Stdlib only: this file is executed by the helper daemon outside any Isaac Lab
interpreter.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

__all__ = [
    "IL3", "IL2", "TARGETS", "DEFAULT_TARGET", "TargetError",
    "is_target", "normalize", "generation_of", "engines", "display",
    "ngc_tag", "quat_order", "describe",
]

IL3 = "il3"
IL2 = "il2"

#: Ordered with the default first.
TARGETS: Tuple[str, ...] = (IL3, IL2)

#: The fleet's generation, and what an old page that sends no target gets.
DEFAULT_TARGET = IL3

_TABLE: Dict[str, Dict[str, object]] = {
    IL3: {
        "display": "Isaac Lab 3.0",
        # NGC image the official fleet is built FROM (provenance, not a gate).
        "ngc_tag": "3.0.0",
        # Measured 2026-11-03 inside nvcr.io/nvidia/isaac-lab:3.0.0: isaaclab 28.0.0.
        "isaaclab_min": (28, 0),
        "isaaclab_below": (1000, 0),
        "engines": ("newton", "physx"),
        "quat_order": "xyzw",
    },
    IL2: {
        "display": "Isaac Lab 2.3",
        "ngc_tag": "2.3.2",
        # v2.3.0 = isaaclab 0.47.2, v2.3.1 = 0.48.0, v2.3.2 = 0.54.2 (extension.toml);
        # v2.2.1 = 0.45.9 is out.
        "isaaclab_min": (0, 47),
        "isaaclab_below": (1, 0),
        "engines": ("physx",),
        "quat_order": "wxyz",
    },
}


class TargetError(ValueError):
    """An unknown generation id, or an installed version no generation covers."""


def is_target(value: object) -> bool:
    return isinstance(value, str) and value in _TABLE


def normalize(value: object, *, default: Optional[str] = DEFAULT_TARGET) -> str:
    """A generation id from a request field. Absent -> ``default``; unknown -> refusal."""
    key = str(value or "").strip().lower()
    if not key:
        if default is None:
            raise TargetError("no Isaac Lab generation was given")
        return default
    if key not in _TABLE:
        raise TargetError(
            f"unknown Isaac Lab generation {key!r}; known: {', '.join(TARGETS)}")
    return key


def _version_tuple(version: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"\s*v?(\d+)\.(\d+)", str(version or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def generation_of(isaaclab_version: object) -> str:
    """The generation an installed ``isaaclab`` distribution version belongs to.

    Reads the PACKAGE version (``importlib.metadata.version('isaaclab')``), not
    the Isaac Lab release name: 3.0 GA reports 28.0.0, 2.3.2 reports 0.54.2.
    """
    vt = _version_tuple(str(isaaclab_version or ""))
    if vt is None:
        raise TargetError(
            f"cannot read an Isaac Lab version from {isaaclab_version!r}")
    for gen in TARGETS:
        row = _TABLE[gen]
        if row["isaaclab_min"] <= vt < row["isaaclab_below"]:  # type: ignore[operator]
            return gen
    raise TargetError(
        f"Isaac Lab with isaaclab {isaaclab_version} is not supported. Install "
        f"Isaac Lab 2.3.x or 3.0 (pre-release 3.0 betas are not supported).")


def engines(target: str) -> Tuple[str, ...]:
    return tuple(_TABLE[normalize(target)]["engines"])  # type: ignore[arg-type]


def display(target: str) -> str:
    """Baked English label; a caller with a vocabulary resolver asks it first."""
    return str(_TABLE[normalize(target)]["display"])


def ngc_tag(target: str) -> str:
    return str(_TABLE[normalize(target)]["ngc_tag"])


def quat_order(target: str) -> str:
    return str(_TABLE[normalize(target)]["quat_order"])


def describe() -> Dict[str, Dict[str, object]]:
    """JSON-safe summary for /api/health and the node's capabilities."""
    return {g: {"display": display(g), "engines": list(engines(g)),
                "ngc_tag": ngc_tag(g)} for g in TARGETS}
