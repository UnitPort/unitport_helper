"""Versioned IRA document structure; physical bindings and tags are independent."""
from __future__ import annotations

from .address import AddressBinding, AddressError, parse_address, validate_unique_bindings, validate_ring_convention
from .components import ComponentRegistry, validate_tags

SCHEMA = "unitport/ira@1"
FORMATS = frozenset({"MJCF", "URDF", "USD"})
FIELDS = frozenset({"schema", "components", "morphology", "joints", "bodies", "sensors",
                    "pd_groups", "pd_overrides", "discovery", "joint_order", "rings",
                    "capabilities", "unresolved", "migration", "pd_exemptions",
                    "effort_envelopes"})


def validate_structure(document: dict) -> ComponentRegistry:
    """Validate address identity without using morphology for admission.

    Empty drafts are structurally readable; IRA-34 is enforced by readiness.
    No normalization or migration writes occur in this function.
    """
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise AddressError("IRA-01", f"expected schema {SCHEMA}")
    if set(document) - FIELDS:
        raise AddressError("IRA-01", f"unknown IRA fields: {sorted(set(document) - FIELDS)}")
    components = document.get("components", [])
    if not isinstance(components, list):
        raise AddressError("IRA-18", "components must be extension declarations")
    registry = ComponentRegistry(components)
    morphology = document.get("morphology", [])
    if not isinstance(morphology, list) or any(not isinstance(t, str) or not t.strip() for t in morphology):
        raise AddressError("IRA-20", "morphology must contain nonempty display tags")
    bindings = []
    all_addresses = {}
    for key, kind in (("joints", "joint"), ("bodies", "body")):
        table = document.get(key)
        if not isinstance(table, dict):
            raise AddressError("IRA-01", f"{key} must be an address-keyed object")
        for value, record in table.items():
            address = parse_address(value, components=registry.names, kind=kind)
            if value != address.canonical:
                raise AddressError("IRA-01", f"persist canonical address {address.canonical!r}, not {value!r}")
            if address.component == "rotor" and kind == "joint" and address.axis != "spin":
                raise AddressError("IRA-17", f"rotor {value} must use spin")
            if registry.archetype(address.component) == "rotor" and kind == "joint" and address.axis != "spin":
                raise AddressError("IRA-17", f"rotor archetype {value} must use spin")
            if not isinstance(record, dict):
                raise AddressError("IRA-01", f"{value}: expected an object")
            allowed = {"bindings", "tags", "participation", "legacy_role", "legacy_roles_per_format",
                       "actuation", "drive", "target", "signal", "passive", "initial_position", "metadata"}
            if set(record) - allowed:
                raise AddressError("IRA-01", f"{value}: unknown fields {sorted(set(record) - allowed)}")
            if kind == "body" and any(k in record for k in ("actuation", "drive", "target", "signal", "passive")):
                raise AddressError("IRA-10B", f"{value}: bodies do not have a control class")
            validate_tags(record.get("tags", []))
            if "legacy_role" in record and not isinstance(record["legacy_role"], str):
                raise AddressError("IRA-43", f"{value}: legacy_role is a read-only original string")
            formats = record.get("bindings")
            if not isinstance(formats, dict) or not formats:
                raise AddressError("IRA-06", f"{value}: needs a physical binding")
            for fmt, physical in formats.items():
                if fmt not in FORMATS or not isinstance(physical, dict):
                    raise AddressError("IRA-06", f"{value}: invalid binding format {fmt!r}")
                identity_key = "dof_id" if kind == "joint" else "body_id"
                required = {"name", identity_key} | ({"axis_index"} if kind == "joint" else set())
                if not required.issubset(physical) or any(not isinstance(physical[k], str) or not physical[k] for k in ("name", identity_key)):
                    raise AddressError("IRA-06", f"{value}/{fmt}: needs {sorted(required)}")
                if set(physical) - required:
                    raise AddressError("IRA-06", f"{value}/{fmt}: unknown binding fields")
                axis = physical.get("axis_index")
                if kind == "joint" and (not isinstance(axis, int) or isinstance(axis, bool) or axis < 0):
                    raise AddressError("IRA-07", f"{value}: physical axis_index must be a nonnegative integer")
                bindings.append(AddressBinding(value, fmt, physical["name"], str(axis) if kind == "joint" else None))
            all_addresses[value] = address
    validate_unique_bindings(bindings, components=registry.names)
    rings = document.get("rings", [])
    if not isinstance(rings, list):
        raise AddressError("IRA-15", "rings must be explicit ring declarations")
    for ring in rings:
        if not isinstance(ring, dict) or set(ring) != {"addresses", "convention"}:
            raise AddressError("IRA-15", "ring requires addresses and convention")
        if any(a not in all_addresses for a in ring["addresses"]):
            raise AddressError("IRA-15", "ring references an undeclared address")
        validate_ring_convention(ring["addresses"], ring["convention"], components=registry.names)
    return registry


def preserve_legacy_archive(previous: dict, proposed: dict) -> None:
    """Editing/deletion cannot erase archived original roles (IRA-43)."""
    for kind in ("joints", "bodies", "sensors"):
        for address, old in previous.get(kind, {}).items():
            for field in ("legacy_role", "legacy_roles_per_format"):
                if field in old and proposed.get(kind, {}).get(address, {}).get(field) != old[field]:
                    raise AddressError("IRA-43", f"{address}: archived {field} cannot be changed or deleted")
    for field, value in previous.get("migration", {}).items():
        if "legacy" in field and proposed.get("migration", {}).get(field) != value:
            raise AddressError("IRA-43", f"migration.{field}: archived provenance cannot be changed or deleted")
