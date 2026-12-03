"""IRA-01–16: stable logical addresses and explicit normalization proposals.

This module never writes a robot document. A normalization proposal is evidence
for the migration diff, not authorization to apply it (IRA-42/45).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
import re


CORE_COMPONENTS = frozenset({
    "limb", "wheel", "track", "rotor", "segment", "spine", "head", "mount",
    "effector", "payload", "free",
})
AXES = ("roll", "pitch", "yaw", "spin", "slide", "grip")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]{1,32}\Z", re.ASCII)
_INDEX = re.compile(r"[0-9]+\Z", re.ASCII)
_POSITION = re.compile(r"([LRC])([0-9]+)\Z", re.ASCII)
_OLD_POSITIONS = {
    "FL": ("L1", "IRA-11"), "FR": ("R1", "IRA-11"),
    "RL": ("L2", "IRA-11"), "RR": ("R2", "IRA-11"),
    "L": ("L1", "IRA-12"), "R": ("R1", "IRA-12"),
    "": ("C1", "IRA-13"), "C": ("C1", "IRA-13"),
}


class AddressError(ValueError):
    """A named contract violation, with a machine-readable clause."""

    def __init__(self, clause: str, message: str):
        self.clause = clause
        self.message = message
        super().__init__(f"{clause}: {message}")


@dataclass(frozen=True)
class Address:
    """Parsed immutable value; persist ``canonical``, not the split fields."""

    component: str
    instance: str
    index: int
    axis: str | None = None

    @property
    def kind(self) -> str:
        return "body" if self.axis is None else "joint"

    @property
    def canonical(self) -> str:
        value = f"{self.component}.{self.instance}/{self.index}"
        return value if self.axis is None else f"{value}/{self.axis}"

    @property
    def sort_key(self) -> tuple[str, str, int, int]:
        # Bodies sort before axes at the same chain index, outside action order.
        return (self.component, self.instance, self.index,
                -1 if self.axis is None else AXES.index(self.axis))

    def __str__(self) -> str:
        return self.canonical


@dataclass(frozen=True)
class NormalizationChange:
    clause: str
    field: str
    before: str
    after: str


@dataclass(frozen=True)
class NormalizationProposal:
    address: Address
    changes: tuple[NormalizationChange, ...]


def _split_address(value: str, kind: str | None) -> tuple[str, str, str, str | None]:
    if not isinstance(value, str):
        raise AddressError("IRA-01", "address must be a string")
    if kind not in (None, "joint", "body"):
        raise AddressError("IRA-10B", f"unknown address kind {kind!r}")
    parts = [part.strip() for part in value.strip().split("/")]
    if len(parts) not in (2, 3):
        raise AddressError("IRA-01", "expected component.instance/index[/axis]")
    if parts[0].count(".") != 1:
        raise AddressError("IRA-01", "component and instance must be separated by one '.'")
    component, instance = (part.strip() for part in parts[0].split("."))
    axis = parts[2] if len(parts) == 3 else None
    if kind == "joint" and axis is None:
        raise AddressError("IRA-10B", f"body address {value!r} cannot identify a joint DOF")
    if kind == "body" and axis is not None:
        raise AddressError("IRA-10B", f"joint address {value!r} cannot identify a body")
    return component, instance, parts[1], axis


def _normalized_instance(instance: str) -> tuple[str, str | None]:
    if instance in _OLD_POSITIONS:
        return _OLD_POSITIONS[instance]
    position = _POSITION.fullmatch(instance)
    if position:
        number = int(position.group(2))
        if number < 1:
            raise AddressError("IRA-14", f"position numbering starts at 1: {instance!r}")
        normalized = f"{position.group(1)}{number}"
        return normalized, "IRA-03" if normalized != instance else None
    return instance, None


def parse_address(
    value: str, *, components: Collection[str] = CORE_COMPONENTS,
    canonical: bool = True, kind: str | None = None,
) -> Address:
    """Validate a body/joint address without changing semantic identity.

    Display whitespace and leading zeroes in a numeric index are serialized
    consistently. ``canonical=False`` permits legacy *instance* spellings for
    proposal generation, but does not normalize them. Empty instance remains
    invalid here; only ``normalize_address`` may propose the IRA-13 mapping.
    """
    component, instance, index, axis = _split_address(value, kind)
    if component not in components:
        raise AddressError("IRA-02", f"unregistered component {component!r}; available: {', '.join(sorted(components))}")
    if not _IDENTIFIER.fullmatch(instance):
        raise AddressError("IRA-03", f"instance {instance!r} must contain 1–32 ASCII letters, digits or underscores")
    normalized, clause = _normalized_instance(instance)
    if canonical and clause is not None:
        raise AddressError(clause, f"instance {instance!r} requires migration diff to {normalized!r}")
    if not _INDEX.fullmatch(index):
        raise AddressError("IRA-04", f"index {index!r} must be a nonnegative integer")
    if axis is not None and axis not in AXES:
        raise AddressError("IRA-05", f"axis {axis!r} must be one of {', '.join(AXES)}")
    return Address(component, instance, int(index), axis)


def normalize_address(
    value: str, *, components: Collection[str] = CORE_COMPONENTS,
    kind: str | None = None,
) -> NormalizationProposal:
    """Return a deterministic, immutable proposal; retain named singletons."""
    component, instance, index, axis = _split_address(value, kind)
    normalized, clause = _normalized_instance(instance)
    candidate = f"{component}.{normalized}/{index}"
    if axis is not None:
        candidate += f"/{axis}"
    address = parse_address(candidate, components=components, kind=kind)
    changes: list[NormalizationChange] = []
    if clause is not None:
        changes.append(NormalizationChange(clause, "instance", instance, normalized))
    if value != address.canonical:
        changes.append(NormalizationChange("IRA-01", "address", value, address.canonical))
    return NormalizationProposal(address, tuple(changes))


@dataclass(frozen=True)
class AddressBinding:
    """One logical address bound to one physical entity in one format.

    ``physical_axis`` distinguishes axes of multi-DOF joints. The discovery
    layer must supply its actual axis identity; do not infer it from ir_role.
    Bodies and scalar joints may omit this field.
    """

    address: str
    format: str
    physical_name: str
    physical_axis: str | None = None


def validate_unique_bindings(
    bindings: Iterable[AddressBinding], *, components: Collection[str] = CORE_COMPONENTS,
) -> None:
    """Reject duplicate addresses/physical DOFs; allow cross-format aliases.

    Each address may bind once per format. A multi-DOF physical joint may bind
    several distinct physical axes; an unsplit binding cannot coexist with an
    axis binding of that joint. Joint and body physical names have separate
    namespaces, as in model formats that reuse a name for both.
    """
    by_address: dict[tuple[str, str], AddressBinding] = {}
    by_physical: dict[tuple[str, str, str, str | None], AddressBinding] = {}
    by_entity: dict[tuple[str, str, str], list[AddressBinding]] = {}
    for binding in bindings:
        address = parse_address(binding.address, components=components)
        if not binding.format or not binding.physical_name:
            raise AddressError("IRA-06", f"binding {binding.address!r} needs format and physical name")
        if binding.physical_axis is not None and (not isinstance(binding.physical_axis, str) or not binding.physical_axis):
            raise AddressError("IRA-07", f"{binding.physical_name!r} has an invalid physical axis")
        if address.kind == "body" and binding.physical_axis is not None:
            raise AddressError("IRA-10B", f"body {binding.physical_name!r} cannot bind a DOF axis")
        address_key = (binding.format, address.canonical)
        previous = by_address.get(address_key)
        if previous is not None:
            raise AddressError("IRA-06", f"address {address.canonical!r} conflicts between {previous.physical_name!r} ({previous.physical_axis!r}) and {binding.physical_name!r} ({binding.physical_axis!r}) in {binding.format}")
        entity_key = (binding.format, address.kind, binding.physical_name)
        physical_key = (*entity_key, binding.physical_axis)
        previous = by_physical.get(physical_key)
        if previous is not None:
            raise AddressError("IRA-06", f"physical {binding.physical_name!r} axis {binding.physical_axis!r} has two addresses: {previous.address!r}, {address.canonical!r}")
        siblings = by_entity.get(entity_key, [])
        if siblings and (binding.physical_axis is None or any(item.physical_axis is None for item in siblings)):
            raise AddressError("IRA-07", f"physical joint {binding.physical_name!r} mixes unsplit and axis bindings: {siblings[0].address!r}, {address.canonical!r}")
        if siblings:
            sibling_address = parse_address(siblings[0].address, components=components)
            if (address.component, address.instance, address.index) != (sibling_address.component, sibling_address.instance, sibling_address.index):
                raise AddressError("IRA-07", f"axes of physical joint {binding.physical_name!r} must share component, instance and index: {siblings[0].address!r}, {address.canonical!r}")
        by_address[address_key] = binding
        by_physical[physical_key] = binding
        by_entity.setdefault(entity_key, []).append(binding)


def validate_ring_convention(
    addresses: Iterable[Address | str], convention: Mapping[str, str] | None,
    *, components: Collection[str] = CORE_COMPONENTS,
) -> None:
    """Validate an explicitly selected ring; never guess ring from ``R1``.

    The card selects which instances form a ring and declares
    ``{"start": "front", "direction": "clockwise"}``. Repeated instance names
    across joint axes and bodies are expected and do not change the numbering.
    """
    if convention is None or convention.get("start") != "front" or convention.get("direction") != "clockwise":
        raise AddressError("IRA-15", "ring must declare start='front', direction='clockwise'")
    instances: set[str] = set()
    for value in addresses:
        address = parse_address(value.canonical if isinstance(value, Address) else value, components=components)
        if re.fullmatch(r"R[1-9][0-9]*", address.instance, re.ASCII) is None:
            raise AddressError("IRA-15", f"ring instance {address.instance!r} must use R1 through Rn")
        instances.add(address.instance)
    if not instances:
        raise AddressError("IRA-15", "ring declaration must select at least one instance")
    indices = sorted(int(instance[1:]) for instance in instances)
    if any(number != position for position, number in enumerate(indices, 1)):
        raise AddressError("IRA-15", f"ring numbering must start at R1 and be consecutive: {', '.join(sorted(instances))}")
