"""IRA-17–21 component archetypes and semantic namespaces.

Morphology strings are presentation metadata; this registry never accepts a
family argument. Defaults are editor proposals, not validator fallbacks.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from .address import CORE_COMPONENTS, AddressError

ACTUATION = frozenset({"driven", "held", "scripted", "passive"})
# What the target of a non-passive joint IS. A row states only "velocity"; absent means position.
DRIVES = ("position", "velocity")
PARTICIPATION = frozenset({"inertial", "collidable", "sensing", "visual_only"})
CORE_TAGS = frozenset({
    "base", "hip", "thigh", "knee", "ankle", "foot", "contact_endpoint",
    "shoulder", "elbow", "wrist", "hand", "finger", "thumb", "index_finger",
    "middle_finger", "ring_finger", "little_finger", "fingertip", "waist",
    "pelvis", "torso", "neck", "head", "tail", "spine_joint", "trunk_segment",
    "end_effector", "sensor_mount", "drive_wheel", "caster", "decoration",
})
_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z", re.ASCII)
_TAG = re.compile(r"(core|user|community):([A-Za-z0-9_][A-Za-z0-9_.-]{0,95})\Z", re.ASCII)


def validate_participation(value: Any, *, where: str = "participation") -> None:
    if not isinstance(value, list) or not value or any(v not in PARTICIPATION for v in value):
        raise AddressError("IRA-24", f"{where} requires one or more known participation flags")
    if len(value) != len(set(value)):
        raise AddressError("IRA-23", f"{where} contains duplicate flags")
    if "visual_only" in value and {"inertial", "collidable"}.intersection(value):
        raise AddressError("IRA-23", f"{where}: visual_only excludes inertial and collidable")


def validate_tags(tags: Any) -> None:
    if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
        raise AddressError("IRA-20", "tags must be a list of namespaced strings")
    if len(tags) != len(set(tags)):
        raise AddressError("IRA-20", "tags must be unique")
    for tag in tags:
        match = _TAG.fullmatch(tag)
        if match is None:
            raise AddressError("IRA-20", f"invalid tag namespace or spelling {tag!r}")
        if match.group(1) == "core" and match.group(2) not in CORE_TAGS:
            raise AddressError("IRA-20", f"unknown official tag {tag!r}")


class ComponentRegistry:
    """Core archetypes plus explicit, single-hop extension declarations."""

    def __init__(self, extensions: list[dict] | None = None):
        self._extensions: dict[str, dict] = {}
        for extension in extensions or []:
            self.register(extension)

    @property
    def names(self) -> frozenset[str]:
        return CORE_COMPONENTS | self._extensions.keys()

    def register(self, declaration: dict) -> None:
        required = {"name", "parent_archetype", "default_actuation", "default_participation"}
        allowed = required | {"pd_template", "description"}
        if not isinstance(declaration, dict) or not required.issubset(declaration):
            raise AddressError("IRA-18", f"component needs fields {sorted(required)}")
        if set(declaration) - allowed:
            raise AddressError("IRA-18", f"unknown component fields {sorted(set(declaration) - allowed)}")
        name, parent = declaration["name"], declaration["parent_archetype"]
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise AddressError("IRA-18", f"invalid component name {name!r}")
        if name in self.names:
            raise AddressError("IRA-18", f"component {name!r} is already declared")
        if parent not in CORE_COMPONENTS or parent == "free":
            raise AddressError("IRA-19", f"{name}: parent must be a non-free core archetype")
        if declaration["default_actuation"] not in ACTUATION:
            raise AddressError("IRA-18", f"{name}: unknown default actuation")
        validate_participation(declaration["default_participation"], where=f"{name}.default_participation")
        if "description" in declaration and not isinstance(declaration["description"], str):
            raise AddressError("IRA-18", f"{name}: description must be a string")
        if "pd_template" in declaration and not isinstance(declaration["pd_template"], dict):
            raise AddressError("IRA-18", f"{name}: pd_template must be an object")
        self._extensions[name] = deepcopy(declaration)

    def archetype(self, component: str) -> str:
        if component in CORE_COMPONENTS:
            return component
        if component not in self._extensions:
            raise AddressError("IRA-02", f"unregistered component {component!r}")
        return self._extensions[component]["parent_archetype"]

    def proposal(self, component: str) -> dict:
        """Return editable values; consumers must explicitly save/validate them."""
        archetype = self.archetype(component)
        if component in self._extensions:
            declaration = self._extensions[component]
            result = {"actuation": declaration["default_actuation"],
                      "participation": list(declaration["default_participation"])}
            if "pd_template" in declaration:
                result["pd"] = deepcopy(declaration["pd_template"])
            return result
        if archetype == "free":
            return {}
        if archetype == "mount":
            return {"actuation": "scripted", "participation": ["inertial", "collidable", "sensing"]}
        return {"actuation": "driven", "participation": ["inertial"] if archetype == "rotor" else ["inertial", "collidable"]}

    def export(self) -> dict:
        return {"schema": "unitport/components@1", "extensions": deepcopy(list(self._extensions.values()))}

    @classmethod
    def from_document(cls, document: dict) -> "ComponentRegistry":
        if document.get("schema") != "unitport/components@1" or set(document) != {"schema", "extensions"}:
            raise AddressError("IRA-18", "unknown component document schema or fields")
        if not isinstance(document["extensions"], list):
            raise AddressError("IRA-18", "extensions must be a list")
        return cls(document["extensions"])
