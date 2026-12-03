"""IRA-08/09/22–26: action membership, explicit control and predicate PD."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .address import AXES, AddressError, parse_address
from .components import ACTUATION, ComponentRegistry, validate_participation, validate_tags
from .model import validate_structure


def _finite(value: Any, where: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AddressError("IRA-26", f"{where}: expected a finite number")
    if minimum is not None and value < minimum:
        raise AddressError("IRA-26", f"{where}: must be at least {minimum}")
    return float(value)


def drive_of(row: dict) -> str:
    """The target kind of a joint row: "velocity" only when the row says so."""
    return row.get("drive", "position")


def validate_pd(value: dict, where: str, drive: str = "position") -> dict:
    """A position drive is (omega_n, zeta); a velocity drive is its bandwidth omega_v alone."""
    if drive == "velocity":
        if not isinstance(value, dict) or set(value) != {"omega_v"}:
            raise AddressError("IRA-26", f"{where}: a velocity drive requires only omega_v")
        omega = _finite(value["omega_v"], f"{where}.omega_v", minimum=0)
        if omega == 0:
            raise AddressError("IRA-26", f"{where}: omega_v must be positive")
        return {"omega_v": omega}
    if not isinstance(value, dict) or set(value) != {"omega_n", "zeta"}:
        raise AddressError("IRA-26", f"{where}: PD requires only omega_n and zeta")
    omega = _finite(value["omega_n"], f"{where}.omega_n", minimum=0)
    zeta = _finite(value["zeta"], f"{where}.zeta", minimum=0)
    if omega == 0:
        raise AddressError("IRA-26", f"{where}: omega_n must be positive")
    return {"omega_n": omega, "zeta": zeta}


def validate_controls(document: dict, registry: ComponentRegistry | None = None) -> None:
    registry = registry or validate_structure(document)
    for kind in ("joints", "bodies"):
        for address, row in document[kind].items():
            validate_participation(row.get("participation"), where=address)
            if kind == "bodies":
                continue
            category = row.get("actuation")
            if not isinstance(category, str) or category not in ACTUATION:
                raise AddressError("IRA-24", f"{address}: explicitly select one control class")
            if "drive" in row and (row["drive"] != "velocity" or category == "passive"):
                # Stored only when it differs from the default, so an all-position document keeps its bytes.
                raise AddressError("IRA-24", f"{address}: drive is stated only as velocity, on a joint that has a motor")
            if "initial_position" in row:
                _finite(row["initial_position"], f"{address}.initial_position")
            if category == "held" and row.get("drive") == "velocity":
                # A held velocity drive is a brake at zero speed; it has no angle to hold.
                if "target" in row:
                    raise AddressError("IRA-22", f"{address}: a held velocity drive takes no target")
            elif category == "held":
                _finite(row.get("target"), f"{address}.target")
            elif category == "scripted":
                signal = row.get("signal")
                if not isinstance(signal, dict) or not isinstance(signal.get("source"), str) or not signal["source"].strip():
                    raise AddressError("IRA-22", f"{address}: scripted control needs a signal source")
                if signal["source"] in ("constant_velocity", "constant_position"):
                    if set(signal) != {"source", "value"}:
                        raise AddressError("IRA-22", f"{address}: constant signal requires source and value")
                    _finite(signal["value"], f"{address}.signal.value")
                elif not isinstance(signal.get("channel"), str) or not signal["channel"].strip():
                    raise AddressError("IRA-22", f"{address}: external signal needs a channel")
            elif category == "passive":
                passive = row.get("passive")
                if not isinstance(passive, dict) or set(passive) != {"damping", "limits"}:
                    raise AddressError("IRA-22", f"{address}: passive control requires damping and limits")
                _finite(passive["damping"], f"{address}.damping", minimum=0)
                limits = passive["limits"]
                if limits != {"continuous": True}:
                    if not isinstance(limits, dict) or set(limits) != {"lower", "upper"}:
                        raise AddressError("IRA-22", f"{address}: declare lower/upper limits or continuous=true")
                    low = _finite(limits["lower"], f"{address}.lower")
                    high = _finite(limits["upper"], f"{address}.upper")
                    if low > high:
                        raise AddressError("IRA-22", f"{address}: lower limit exceeds upper limit")
            irrelevant = {"held": {"signal", "passive"}, "scripted": {"target", "passive"},
                          "passive": {"target", "signal"}, "driven": {"target", "signal", "passive"}}[category]
            if irrelevant.intersection(row):
                raise AddressError("IRA-22", f"{address}: fields incompatible with {category}: {sorted(irrelevant.intersection(row))}")
    from .effort_envelope import validate_envelopes
    validate_envelopes(document)


def _validate_predicate(where: dict, registry: ComponentRegistry) -> None:
    fields = {"component", "instance", "index", "axis", "axis_not", "actuation", "tags_all", "addresses"}
    if not isinstance(where, dict) or not where or set(where) - fields:
        raise AddressError("IRA-26", "PD predicate needs known structural selectors")
    for key, value in where.items():
        values = value if isinstance(value, list) else [value]
        if not values:
            raise AddressError("IRA-26", f"empty PD selector {key}")
        if key == "component" and any(not isinstance(v, str) or v not in registry.names for v in values):
            raise AddressError("IRA-26", "PD predicate references an unregistered component")
        if key == "index" and any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values):
            raise AddressError("IRA-26", "PD index selector requires nonnegative integers")
        if key in ("axis", "axis_not") and any(not isinstance(v, str) or v not in AXES for v in values):
            raise AddressError("IRA-26", "PD axis selector requires a controlled axis")
        if key == "actuation" and any(not isinstance(v, str) or v not in ACTUATION for v in values):
            raise AddressError("IRA-26", "PD actuation selector requires an explicit control class")
        if key == "instance":
            for value in values:
                if not isinstance(value, str):
                    raise AddressError("IRA-26", "PD instance selector requires a canonical instance")
                parse_address(f"limb.{value}/0/pitch")
        if key == "tags_all":
            validate_tags(values)
            if any(not v.startswith("core:") for v in values):
                raise AddressError("IRA-20", "user/community tags cannot establish PD admission coverage; select explicit addresses")
        if key == "addresses":
            for address in values:
                parse_address(address, components=registry.names, kind="joint")


def _matches(address: str, row: dict, where: dict, registry: ComponentRegistry) -> bool:
    parsed = parse_address(address, components=registry.names, kind="joint")
    for key, expected in where.items():
        values = expected if isinstance(expected, list) else [expected]
        if key == "tags_all":
            if not set(values).issubset(row.get("tags", [])):
                return False
        elif key == "addresses":
            if address not in values:
                return False
        elif key == "component":
            if parsed.component not in values and registry.archetype(parsed.component) not in values:
                return False
        elif key == "axis_not":
            if parsed.axis in values:
                return False
        else:
            actual = row["actuation"] if key == "actuation" else getattr(parsed, key)
            if actual not in values:
                return False
    return True


def _group_drive(group: dict) -> str:
    return "velocity" if "omega_v" in group else "position"


@dataclass(frozen=True)
class PDResolution:
    by_address: dict[str, dict]
    missing: tuple[str, ...]
    exemptions: dict[str, str]


def resolve_pd(document: dict, *, format: str | None = None, source: str = "user", strict: bool = True) -> PDResolution:
    registry = validate_structure(document)
    validate_controls(document, registry)
    groups = document.get("pd_groups", [])
    if not isinstance(groups, list):
        raise AddressError("IRA-26", "pd_groups must be a list")
    seen = set()
    for group in groups:
        shape = set(group) - {"id", "where"} if isinstance(group, dict) else set()
        if not isinstance(group, dict) or not {"id", "where"} <= set(group) or shape not in ({"omega_n", "zeta"}, {"omega_v"}):
            raise AddressError("IRA-26", "PD group needs id, where and either omega_n + zeta or omega_v")
        if not isinstance(group["id"], str) or not group["id"] or group["id"] in seen:
            raise AddressError("IRA-26", "PD group ids must be nonempty and unique")
        seen.add(group["id"])
        _validate_predicate(group["where"], registry)
        validate_pd({k: group[k] for k in shape}, group["id"], _group_drive(group))
    overrides = document.get("pd_overrides", {})
    exemptions = document.get("pd_exemptions", {})
    for label, values in (("pd_overrides", overrides), ("pd_exemptions", exemptions)):
        if not isinstance(values, dict) or set(values) - set(document["joints"]):
            raise AddressError("IRA-26", f"{label} references an absent joint address")
    if exemptions and (source != "official" or any(not isinstance(v, str) or not v.strip() for v in exemptions.values())):
        raise AddressError("IRA-37", "PD exemptions require individually named official reasons")
    resolved, missing, applied_exemptions = {}, [], {}
    for address, row in document["joints"].items():
        if format is not None and format not in row["bindings"]:
            continue
        if row["actuation"] == "passive":
            if address in overrides or address in exemptions:
                raise AddressError("IRA-26", f"{address}: passive joint cannot have a drive PD override or exemption")
            continue
        drive = drive_of(row)
        if address in overrides:
            resolved[address] = {**validate_pd(overrides[address], address, drive), "group": "explicit"}
            continue
        free = parse_address(address, components=registry.names).component == "free"
        # A group speaks for the joints of its own drive kind only: a bandwidth is not a PD pair.
        hits = [g for g in groups if _group_drive(g) == drive and _matches(address, row, g["where"], registry)
                and (not free or "addresses" in g["where"])]
        if len(hits) > 1:
            raise AddressError("IRA-26", f"{address}: ambiguous PD groups {[g['id'] for g in hits]}")
        if hits:
            group = hits[0]
            keys = ("omega_v",) if drive == "velocity" else ("omega_n", "zeta")
            resolved[address] = {**{k: float(group[k]) for k in keys}, "group": group["id"]}
        elif address in exemptions:
            applied_exemptions[address] = exemptions[address]
        else:
            missing.append(address)
    if strict and missing:
        raise AddressError("IRA-37", f"PD coverage missing for addresses {sorted(missing)}")
    return PDResolution(resolved, tuple(sorted(missing)), applied_exemptions)


def action_addresses(document: dict, *, format: str | None = None) -> list[str]:
    registry = validate_structure(document)
    validate_controls(document, registry)
    values = [a for a, row in document["joints"].items() if row["actuation"] == "driven"
              and (format is None or format in row["bindings"])]
    return sorted(values, key=lambda a: parse_address(a, components=registry.names).sort_key)


def action_kinds(document: dict, *, format: str | None = None) -> list[str]:
    """The target kind of each action column, in action order."""
    return [drive_of(document["joints"][a]) for a in action_addresses(document, format=format)]


def execution_plan(document: dict, format: str, *, source: str = "user") -> dict:
    """One authoritative control projection for exporters and runtime adapters."""
    pd = resolve_pd(document, format=format, source=source)
    canonical = action_addresses(document, format=format)
    order = document.get("joint_order", {})
    if not isinstance(order, dict):
        raise AddressError("IRA-08", "joint_order must explicitly map formats to permutations")
    physical_order = order.get(format, canonical)
    if not isinstance(physical_order, list) or len(physical_order) != len(canonical) or set(physical_order) != set(canonical):
        raise AddressError("IRA-08", f"{format}: joint_order must be a permutation of driven addresses")
    rows = []
    for address, row in document["joints"].items():
        if format not in row["bindings"]:
            continue
        rows.append({"address": address, **row["bindings"][format], "actuation": row["actuation"],
                     "participation": list(row["participation"]),
                     **{k: row[k] for k in ("drive", "target", "signal", "passive", "initial_position") if k in row},
                     **({"pd": pd.by_address[address]} if address in pd.by_address else {})})
    # A velocity row changes what an action column means, so a reader of @1 must not accept it.
    schema = "unitport/ira_execution@2" if any("drive" in r for r in rows) else "unitport/ira_execution@1"
    return {"schema": schema, "format": format,
            "action_addresses": canonical, "physical_order": list(physical_order),
            "physical_from_canonical": [canonical.index(a) for a in physical_order],
            "joints": rows, "pd_exemptions": pd.exemptions}


def check_policy(document: dict, policy: dict, *, format: str) -> None:
    expected = action_addresses(document, format=format)
    actual = policy.get("action_addresses")
    if not isinstance(actual, list) or actual != expected or policy.get("action_dim") != len(expected):
        actual_set = set(actual) if isinstance(actual, list) and all(isinstance(a, str) for a in actual) else set()
        raise AddressError("IRA-39", f"policy action mismatch: missing={sorted(set(expected)-actual_set)}, "
                           f"extra={sorted(actual_set-set(expected))}, expected_order={expected}, supplied_order={actual}, "
                           f"expected_dim={len(expected)}, supplied_dim={policy.get('action_dim')}")
