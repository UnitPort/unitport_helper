"""IRA-33–40 set invariants; callers supply independently measured evidence."""
from __future__ import annotations

from .address import AddressError
from .control import action_addresses, check_policy, resolve_pd, validate_controls
from .evidence import validate_snapshot
from .model import validate_structure
from .sensors import CAPABILITIES, capability_evidence, validate_sensors


def evaluate(document: dict, *, format: str, measurement: dict | None = None,
             asset_available: bool = False, task_required: dict | None = None,
             policy: dict | None = None, source: str = "user") -> dict:
    """Separate structural validity, recorded discovery and actual verification.

    A document's cached snapshot never establishes training readiness by itself.
    Compilation must parse the resolved active asset and pass ``measurement``.
    All five sets use physical identities or explicit address references.
    """
    registry = validate_structure(document)
    validate_controls(document, registry)
    pd = resolve_pd(document, format=format, source=source, strict=False)
    sensors = validate_sensors(document)
    capabilities = capability_evidence(document, format=format)
    actions = action_addresses(document, format=format)
    rows = {a: r for a, r in document["joints"].items() if format in r["bindings"]}
    bodies = {a: r for a, r in document["bodies"].items() if format in r["bindings"]}
    addressed = {r["bindings"][format]["dof_id"] for r in rows.values()}
    tagged = sorted(a for a, r in rows.items() if r.get("tags"))
    problems = []
    def problem(clause, code, message, addresses=(), physical_names=()):
        problems.append({"clause": clause, "code": code, "message": message,
                         "addresses": list(addresses), "physical_names": list(physical_names)})
    if not rows:
        problem("IRA-34", "no_addresses", "No internal joint addresses have been assigned.")
    if len(addressed) != len(rows):
        conflicts = {}
        for address, row in rows.items():
            conflicts.setdefault(row["bindings"][format]["dof_id"], []).append(address)
        for physical, addresses in conflicts.items():
            if len(addresses) > 1:
                problem("IRA-35", "duplicate_physical_dof", f"Physical axis {physical} has multiple addresses.", addresses, [physical])
    for address in pd.missing:
        problem("IRA-37", "pd_uncovered", f"PD parameters are missing for {address}.", [address], [rows[address]["bindings"][format]["name"]])
    unresolved = document.get("unresolved", [])
    if not isinstance(unresolved, list):
        raise AddressError("IRA-44", "unresolved must be a list")
    if unresolved:
        problem("IRA-44", "migration_unresolved", "Review the unresolved migration entries before training.")
    observed = measurement if measurement is not None else document.get("discovery", {}).get(format)
    discovered, actuated = set(), set()
    if observed is not None:
        validate_snapshot(observed)
        if observed["format"] != format:
            raise AddressError("IRA-33", f"measurement format {observed['format']} cannot verify {format}")
        physical = {r["id"]: r for r in observed["dofs"]}
        physical_bodies = {r["id"]: r for r in observed["bodies"]}
        discovered = set(physical)
        if any(not isinstance(r.get("actuated"), bool) for r in physical.values()):
            raise AddressError("IRA-33", "measurement needs explicit drive evidence for each internal axis")
        actuated = {identity for identity, r in physical.items() if r["actuated"]}
        for identity in sorted(discovered - addressed):
            code = "actuated_unaddressed" if identity in actuated else "passive_unaddressed"
            problem("IRA-36" if identity in actuated else "IRA-21", code,
                    f"Physical axis {identity} has no address.", physical_names=[physical[identity]["joint_name"]])
        for address, row in rows.items():
            binding = row["bindings"][format]
            axis = physical.get(binding["dof_id"])
            if axis is None:
                problem("IRA-33", "unknown_physical_dof", f"{address} references an absent physical axis.", [address], [binding["name"]])
                continue
            if axis["joint_name"] != binding["name"] or axis["axis_index"] != binding["axis_index"]:
                problem("IRA-07", "axis_binding_mismatch", f"{address} has inconsistent physical name/axis identity.", [address], [axis["joint_name"], binding["name"]])
            if axis["actuated"] != (row["actuation"] != "passive"):
                said = ("the model drives this joint but its address is passive" if axis["actuated"]
                        else "its address is driven but the model declares no actuator on this joint")
                problem("IRA-33", "drive_evidence_mismatch", f"{address}: {said}; re-run Auto Match or change its control class.", [address], [axis["joint_name"]])
            if row["actuation"] == "passive" and "damping" in axis:
                import math
                if not math.isclose(row["passive"]["damping"], axis["damping"], rel_tol=1e-9, abs_tol=1e-12):
                    problem("IRA-22", "passive_physics_mismatch", f"{address}: passive damping differs from the asset; update its physical definition before compilation.", [address], [axis["joint_name"]])
        for address, row in bodies.items():
            binding = row["bindings"][format]
            physical_body = physical_bodies.get(binding["body_id"])
            if physical_body is None or physical_body["name"] != binding["name"]:
                problem("IRA-10B", "unknown_physical_body", f"{address} references an absent physical body.", [address], [binding["name"]])
                continue
            if "geoms" in physical_body:
                collides = any(g.get("contype") or g.get("conaffinity") for g in physical_body["geoms"])
                if "collidable" in row["participation"] and not collides:
                    problem("IRA-23", "collision_participation_mismatch", f"{address}: collidable is declared but the asset supplies no enabled collision geometry.", [address], [binding["name"]])
                if "visual_only" in row["participation"] and (collides or physical_body.get("mass", 0) > 0):
                    problem("IRA-23", "visual_participation_mismatch", f"{address}: visual_only disagrees with the physical asset; change its physical definition first.", [address], [binding["name"]])
    else:
        problem("IRA-33", "discovery_missing", "Parse the active model to discover its internal axes.")
    required = task_required or {}
    if not isinstance(required, dict):
        raise AddressError("IRA-38", "task requirements must map capabilities to counts or references")
    required_refs = set()
    for capability, request in required.items():
        if capability not in CAPABILITIES:
            raise AddressError("IRA-38", f"unknown task capability {capability!r}")
        available = capabilities.get(capability, [])
        if isinstance(request, int) and not isinstance(request, bool) and request > 0:
            required_refs.update(available[:request])
            if len(available) < request:
                problem("IRA-38", "capability_missing", f"Task requires {request} {capability}; found {len(available)}. Annotate the relevant body or attachment.")
        elif isinstance(request, list) and request and all(isinstance(a, str) for a in request):
            required_refs.update(request)
            missing = set(request) - set(available)
            if missing:
                problem("IRA-38", "capability_references_missing", f"Task capability {capability} is missing required references {sorted(missing)}.", sorted(missing))
        else:
            raise AddressError("IRA-38", f"invalid requirement for {capability}")
    if policy is not None:
        check_policy(document, policy, format=format)
    independent = measurement is not None
    if not asset_available:
        problem("IRA-40", "asset_unavailable", "The active asset is not available for compilation.")
    if not independent:
        problem("IRA-33", "not_checked", "Physical completeness has not been independently measured for this compilation.")
    if not actuated and observed is not None:
        problem("IRA-33", "not_trainable",
                f"The {format} model drives none of its {len(discovered)} joint axes: give every joint the policy "
                "controls an actuator (an MJCF <actuator> entry or joint actuatorfrcrange, a URDF transmission).")
    elif not actions:
        problem("IRA-33", "not_trainable", "No joint address is policy-controlled: every joint is passive in the robot's address table.")
    bad_address = {"no_addresses", "duplicate_physical_dof", "actuated_unaddressed", "passive_unaddressed",
                   "unknown_physical_dof", "axis_binding_mismatch", "unknown_physical_body"}
    address_ok = bool(rows) and not any(p["code"] in bad_address for p in problems)
    pd_ok = address_ok and not pd.missing
    compilable = not problems
    states = {
        "parseable": {"status": "ready" if observed is not None and asset_available else "not_checked", "verified": independent},
        "addressed": {"status": "ready" if address_ok else "incomplete", "count": len(addressed)},
        "tagged": {"status": "ready" if tagged else "optional", "count": len(tagged), "required": False},
        "pd_covered": {"status": "ready" if pd_ok else "incomplete", "count": len(pd.by_address), "exemptions": pd.exemptions},
        "compilable": {"status": "ready" if compilable else "blocked"},
        "trainable": {"status": "ready" if compilable else "blocked"},
    }
    return {"schema": "unitport/ira_readiness@1", "format": format, "states": states,
            "sets": {"discovered": sorted(discovered), "actuated": sorted(actuated), "addressed": sorted(addressed),
                     "tagged": tagged, "task_required": sorted(required_refs)},
            "capabilities": capabilities, "action_addresses": actions, "action_dim": len(actions),
            "pd_addresses": sorted(pd.by_address), "sensor_count": len(sensors),
            "problems": problems, "verified": independent, "compilable": compilable}


def require_ready(document: dict, **kwargs) -> dict:
    report = evaluate(document, **kwargs)
    if not report["compilable"]:
        messages = [f"{p['clause']} {p['message']}" for p in report["problems"]]
        raise AddressError("IRA-40", "; ".join(messages))
    return report
