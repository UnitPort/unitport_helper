"""IRA-41–46: pure, reversible migration proposals and hash-bound confirmation.

Importing or calling this module never writes files. Legacy admission is not
physical evidence: only supplied discovery snapshots establish DOF identities.
Uncertain mappings remain readable drafts and are named in ``unresolved``.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from .address import normalize_address
from .components import ACTUATION, validate_participation
from .evidence import snapshot_digest, validate_snapshot
from .model import SCHEMA, validate_structure
from .sensors import SENSOR_TYPES, validate_sensors

PROPOSAL_SCHEMA = "unitport/ira-migration-proposal@1"
_SIDES = "FL|FR|RL|RR|L|R"


class MigrationError(ValueError):
    """Migration input or confirmation does not match its reviewed proposal."""


def document_digest(document: dict) -> str:
    return snapshot_digest(document)


def _identifier(name: str) -> str:
    """Deterministic named singleton, retaining uniqueness after sanitization."""
    if re.fullmatch(r"[A-Za-z0-9_]{1,32}", name):
        return name
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", name)[:20]
    return prefix + "_" + snapshot_digest(name)[:10]


def _physical_axis(dof: dict) -> str | None:
    if dof["joint_type"] in ("slide", "prismatic"):
        return "slide"
    if dof["joint_type"] == "continuous":
        return "spin"
    vector = dof.get("axis_vector")
    if isinstance(vector, list) and len(vector) == 3:
        indices = [i for i, x in enumerate(vector) if abs(float(x)) > 1e-8]
        if len(indices) == 1:
            return ("roll", "pitch", "yaw")[indices[0]]
    return None


def legacy_role_address(role: str, *, kind: str, physical: dict,
                        canonical_humanoid: bool = False) -> tuple[str, list[str]] | None:
    """Known legacy vocabulary mapping; ambiguity returns None, never a guess.

    Aggregate axes require physical evidence. Arm instances are explicitly
    named ``arm_L1``/``arm_R1`` so an arm never collides with a leg's identity.
    Multi-axis physical joints require caller-provided per-axis mappings.
    """
    is_body = kind == "bodies"
    if role in ("base", "pelvis", "torso") and is_body:
        return f"spine.trunk/{ {'base': 0, 'pelvis': 1, 'torso': 2}[role]}", ["core:" + role]
    if role in ("head", "neck") and is_body:
        return "head.C1/0", ["core:" + role]
    match = re.fullmatch(rf"(hip|thigh|calf|knee|ankle|foot)(?:_(roll|pitch|yaw))?_({_SIDES})", role)
    if match:
        part, axis, side = match.groups()
        # IRA-46 corrects the named canonical skeleton defect only. A foot body
        # remains a foot; an arbitrary motor labelled foot is not assumed ankle.
        if part == "foot" and not is_body:
            if not canonical_humanoid or physical["joint_name"] not in ("L_ankle", "R_ankle"):
                return None
            part = "ankle"
        index = {"hip": 0, "thigh": 1, "calf": 2, "knee": 1, "ankle": 2, "foot": 3}[part]
        tag = {"calf": "knee"}.get(part, part)
        if side in ("FL", "FR", "RL", "RR"):
            axis = axis or {"hip": "roll", "thigh": "pitch", "calf": "pitch"}.get(part)
        axis = axis or (None if is_body else _physical_axis(physical))
        if not is_body and axis is None:
            return None
        address = f"limb.{side}/{index}" + ("" if is_body else f"/{axis}")
        tags = ["core:" + tag]
        if part == "foot":
            tags.append("core:contact_endpoint")
        return address, tags
    match = re.fullmatch(r"(shoulder|elbow|wrist|hand)(?:_(roll|pitch|yaw))?_([LR])", role)
    if match:
        part, axis, side = match.groups()
        axis = axis or (None if is_body else _physical_axis(physical))
        if not is_body and axis is None:
            return None
        index = {"shoulder": 0, "elbow": 1, "wrist": 2, "hand": 3}[part]
        return f"limb.arm_{side}1/{index}" + ("" if is_body else f"/{axis}"), ["core:" + part]
    match = re.fullmatch(r"(waist|neck|head)(?:_(roll|pitch|yaw))?", role)
    if match:
        part, axis = match.groups()
        axis = axis or (None if is_body else _physical_axis(physical))
        if not is_body and axis is None:
            return None
        stem = "spine.trunk/1" if part == "waist" else "head.C1/0"
        return stem + ("" if is_body else f"/{axis}"), ["core:" + part]
    match = re.fullmatch(r"(thumb|index|middle|ring|little)_(0|[1-9][0-9]*)_([LR])", role)
    if match:
        finger, _, side = match.groups()
        axis = None if is_body else _physical_axis(physical)
        if not is_body and axis is None:
            return None
        tag = "thumb" if finger == "thumb" else finger + "_finger"
        # Legacy numbering varies between zero and one based vocabularies.
        # This is only a group identity; _topology_indices supplies chain order.
        return (f"effector.{finger}_{side}1/0" + ("" if is_body else f"/{axis}"),
                ["core:finger", "core:" + tag])
    match = re.fullmatch(r"joint_?([1-9][0-9]*)", role)
    if match:
        axis = None if is_body else _physical_axis(physical)
        if not is_body and axis is None:
            return None
        return f"limb.C1/{int(match[1])-1}" + ("" if is_body else f"/{axis}"), []
    if is_body and role in ("misc", "__out_of_scope__", ""):
        return f"free.{_identifier(physical['name'])}/0", []
    if is_body and role.startswith("sensor_") and role[7:] in SENSOR_TYPES:
        return f"mount.{_identifier(physical['name'])}/0", ["core:sensor_mount"]
    return None


def _topology_indices(entry: dict, snapshot: dict, fmt: str, mappings: dict,
                      canonical: bool) -> tuple[dict, dict]:
    """IRA-04: index addressed bodies by ancestry, never registry/name order.

    Explicit mappings participate in the chain but are never rewritten. When
    they disagree with consecutive chain indices, automatic peers need review.
    """
    bodies = {body["name"]: body for body in snapshot["bodies"]}
    groups: dict[tuple[str, str], list[tuple]] = {}
    for kind, source_key in (("joints", "joints_per_format"), ("bodies", "bodies_per_format")):
        table = (entry.get(source_key) or {}).get(fmt) or {}
        if not isinstance(table, dict):
            raise MigrationError(f"IRA-41: {source_key}/{fmt} must be an object")
        for row in table.values():
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                raise MigrationError(f"IRA-41: malformed physical row {source_key}/{fmt}")
            role = row.get("legacy_role", row.get("ir_role", ""))
            facts = [p for p in snapshot["dofs" if kind == "joints" else "bodies"]
                     if p.get("joint_name" if kind == "joints" else "name") == row["name"]]
            for physical in facts:
                key = physical["id"] if kind == "joints" else "body:" + physical["id"]
                explicit = mappings.get(key, {}).get("address")
                auto = None if kind == "joints" and len(facts) > 1 else legacy_role_address(
                    role, kind=kind, physical=physical, canonical_humanoid=canonical)
                raw = explicit if explicit is not None else auto[0] if auto else None
                if raw is None:
                    continue
                parsed = normalize_address(raw, kind="joint" if kind == "joints" else "body").address
                body_name = physical.get("body") if kind == "joints" else physical["name"]
                groups.setdefault((parsed.component, parsed.instance), []).append(
                    ((kind, physical["id"]), body_name, parsed.index if explicit is not None else None))
    indices, errors = {}, {}
    for group, members in groups.items():
        paths, reason = {}, None
        for _, name, _ in members:
            if name in paths:
                continue
            ancestors, current = [], name
            while current not in (None, "", "world"):
                if current in ancestors:
                    reason = "cyclic body ancestry requires explicit address mappings"
                    break
                if current not in bodies or "parent" not in bodies[current]:
                    reason = "missing body ancestry requires explicit address mappings"
                    break
                ancestors.append(current)
                current = bodies[current]["parent"]
            if name not in bodies:
                reason = "missing joint body evidence requires explicit address mappings"
            paths[name] = ancestors
        if reason is None and any(a not in paths[b] and b not in paths[a]
                                  for a in paths for b in paths if a != b):
            reason = "branched component instance requires explicit address mappings"
        ordered = sorted(paths, key=lambda name: len(paths[name])) if reason is None else []
        ranks = {name: index for index, name in enumerate(ordered)}
        if reason is None and any(explicit is not None and explicit != ranks[name]
                                  for _, name, explicit in members):
            reason = "explicit indices differ from body chain; automatic peers require explicit address mappings"
        for key, name, _ in members:
            if reason is None:
                indices[key] = ranks[name]
            else:
                errors[key] = f"{group[0]}.{group[1]}: {reason}"
    return indices, errors


def _participation(physical: dict) -> list[str] | None:
    """Only report physical flags when discovery actually measured them."""
    if "mass" not in physical or "geoms" not in physical:
        return None
    flags = []
    if physical["mass"] > 0:
        flags.append("inertial")
    if any(g.get("contype") or g.get("conaffinity") for g in physical["geoms"]):
        flags.append("collidable")
    return flags or ["visual_only"]


def _archive(row: dict) -> None:
    if "ir_role" in row:
        role = row["ir_role"]
        if not isinstance(role, str):
            raise MigrationError("IRA-43: legacy ir_role must be a string")
        if "legacy_role" in row and row["legacy_role"] != role:
            raise MigrationError("IRA-43: existing legacy_role cannot be overwritten")
        row["legacy_role"] = row.pop("ir_role")


def _diff(before: Any, after: Any, path: str = "") -> list[dict]:
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            pointer = path + "/" + str(key).replace("~", "~0").replace("/", "~1")
            if key not in before:
                result.append({"path": pointer, "op": "add", "after": deepcopy(after[key])})
            elif key not in after:
                result.append({"path": pointer, "op": "remove", "before": deepcopy(before[key])})
            else:
                result.extend(_diff(before[key], after[key], pointer))
        return result
    return [{"path": path, "op": "replace", "before": deepcopy(before), "after": deepcopy(after)}]


def _preserve_archives(before: Any, after: Any, path: str = "") -> None:
    if isinstance(before, dict):
        for key, value in before.items():
            other = after.get(key) if isinstance(after, dict) else None
            if key == "ir_role" and (not isinstance(after, dict) or after.get("legacy_role", after.get("ir_role")) != value):
                raise MigrationError(f"IRA-43: original role must remain archived at {path}")
            if key in ("legacy_role", "legacy_roles_per_format") and other != value:
                raise MigrationError(f"IRA-43: archive cannot change or disappear at {path}/{key}")
            _preserve_archives(value, other, f"{path}/{key}")
    elif isinstance(before, list):
        for i, item in enumerate(before):
            _preserve_archives(item, after[i] if isinstance(after, list) and i < len(after) else None, f"{path}/{i}")


def propose_entry(entry: dict, discoveries: dict[str, dict] | None = None,
                  mappings: dict[str, dict] | None = None) -> dict:
    """Return migrated entry plus normalized identities and unresolved findings.

    Explicit mappings are keyed by format then ``dof_id`` or ``body:<body_id>``;
    each supplies address and optionally tags/controls/participation/PD. They
    are still a proposal requiring confirmation, never an admission override.
    """
    if entry.get("ira", {}).get("schema") == SCHEMA:
        validate_structure(entry["ira"])
        return {"candidate": deepcopy(entry), "normalization": [], "unresolved": deepcopy(entry["ira"].get("unresolved", []))}
    discoveries, mappings = discoveries or {}, mappings or {}
    candidate = deepcopy(entry)
    document = {"schema": SCHEMA, "components": [], "morphology": list(entry.get("families") or []),
                "joints": {}, "bodies": {}, "sensors": {}, "pd_groups": [], "pd_overrides": {},
                "discovery": deepcopy(discoveries), "unresolved": [], "migration": {"legacy_schema": entry.get("schema")}}
    unresolved, changes = document["unresolved"], []
    canonical = entry.get("sku") == "75ca186d1735" or (entry.get("brand") == "canonical" and entry.get("model") == "humanoid")
    for fmt, snapshot in discoveries.items():
        validate_snapshot(snapshot)
        if snapshot.get("format") != fmt:
            raise MigrationError(f"IRA-33: discovery format {snapshot.get('format')} does not match {fmt}")
        physical_ids = {p["id"] for p in snapshot["dofs"]} | {"body:" + p["id"] for p in snapshot["bodies"]}
        unknown = set(mappings.get(fmt, {})) - physical_ids
        if unknown:
            raise MigrationError(f"IRA-41: mappings name undiscovered physical IDs in {fmt}: {sorted(unknown)}")
    if set(mappings) - set(discoveries):
        raise MigrationError("IRA-33: mappings require discovery for every mapped format")
    topology = {fmt: _topology_indices(candidate, snapshot, fmt, mappings.get(fmt, {}), canonical)
                for fmt, snapshot in discoveries.items()}
    for kind, source_key in (("joints", "joints_per_format"), ("bodies", "bodies_per_format")):
        for fmt, table in (candidate.get(source_key) or {}).items():
            if table is None:
                continue
            if not isinstance(table, dict):
                raise MigrationError(f"IRA-41: {source_key}/{fmt} must be an object")
            snapshot = discoveries.get(fmt)
            for uid, row in table.items():
                if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                    raise MigrationError(f"IRA-41: malformed physical row {source_key}/{fmt}/{uid}")
                _archive(row)
                role, name = row.get("legacy_role", ""), row["name"]
                where = {"format": fmt, "kind": kind, "name": name, "legacy_role": role}
                if snapshot is None:
                    if canonical and kind == "joints" and (name, role) in (("L_ankle", "foot_L"), ("R_ankle", "foot_R")):
                        correction = {**where, "clause": "IRA-46", "component": "limb",
                                      "instance": name[0] + "1", "index": 2, "tags": ["core:ankle"],
                                      "status": "unresolved_physical_axis"}
                        document["migration"].setdefault("skeleton_corrections", []).append(correction)
                        changes.append({**where, "clause": "IRA-46", "field": "ankle_semantics",
                                        "before": role, "after": deepcopy(correction)})
                    unresolved.append({**where, "clause": "IRA-33", "reason": "physical discovery required"})
                    continue
                facts = [p for p in snapshot["dofs" if kind == "joints" else "bodies"]
                         if p.get("joint_name" if kind == "joints" else "name") == name]
                if not facts:
                    base = snapshot.get("base", {})
                    if kind == "joints" and base.get("joint_name") == name:
                        document["migration"].setdefault("base_legacy", []).append(where)
                        continue
                    unresolved.append({**where, "clause": "IRA-44", "reason": "row is not a discovered entity of this kind"})
                    continue
                for physical in facts:
                    key = physical["id"] if kind == "joints" else "body:" + physical["id"]
                    explicit = deepcopy(mappings.get(fmt, {}).get(key, {}))
                    auto = None if kind == "joints" and len(facts) > 1 else legacy_role_address(role, kind=kind, physical=physical, canonical_humanoid=canonical)
                    raw_address = explicit.pop("address", None)
                    if raw_address is None and auto is not None:
                        indices, errors = topology[fmt]
                        identity = (kind, physical["id"])
                        if identity in errors:
                            unresolved.append({**where, "physical_id": physical["id"], "clause": "IRA-04",
                                               "reason": errors[identity]})
                            continue
                        parts = auto[0].split("/")
                        index = str(indices[identity])
                        if parts[1] != index:
                            changes.append({**where, "clause": "IRA-04", "field": "index",
                                            "before": int(parts[1]), "after": int(index)})
                        parts[1] = index
                        raw_address = "/".join(parts)
                    if raw_address is None:
                        unresolved.append({**where, "physical_id": physical["id"], "clause": "IRA-44", "reason": "explicit address and control classification required"})
                        continue
                    normalized = normalize_address(raw_address, kind="joint" if kind == "joints" else "body")
                    address = normalized.address.canonical
                    changes.extend({**where, "field": c.field, "before": c.before, "after": c.after, "clause": c.clause} for c in normalized.changes)
                    binding = {"name": name, "dof_id" if kind == "joints" else "body_id": physical["id"]}
                    if kind == "joints":
                        binding["axis_index"] = physical["axis_index"]
                    physical_body = next((b for b in snapshot["bodies"] if b["name"] == physical.get("body")), None) if kind == "joints" else physical
                    participation = explicit.pop("participation", _participation(physical_body) if physical_body else None)
                    record = {"bindings": {fmt: binding}, "tags": explicit.pop("tags", auto[1] if auto else []),
                              "legacy_role": role, "legacy_roles_per_format": {fmt: role}}
                    if participation is not None:
                        validate_participation(participation, where=address)
                        record["participation"] = participation
                    else:
                        unresolved.append({**where, "address": address, "clause": "IRA-23", "reason": "participation requires measured or explicitly declared flags"})
                    if kind == "joints":
                        control = explicit.pop("actuation", None)
                        # Known legacy motor roles were policy-controlled. A misc
                        # motor or sensor motor never inherits this classification.
                        if control is None and auto is not None and role not in ("misc", "__out_of_scope__", "") and not role.startswith("sensor"):
                            control = "driven" if physical.get("actuated") else "passive"
                        if control is not None:
                            if control not in ACTUATION:
                                raise MigrationError(f"IRA-22: invalid actuation {control!r} at {address}")
                            record["actuation"] = control
                        else:
                            unresolved.append({**where, "address": address, "clause": "IRA-22", "reason": "actuation requires explicit classification"})
                        if control == "passive":
                            limits = physical.get("limits")
                            if physical.get("limited") is False or physical.get("joint_type") == "continuous":
                                limits = {"continuous": True}
                            elif isinstance(limits, list) and len(limits) == 2:
                                limits = {"lower": limits[0], "upper": limits[1]}
                            elif isinstance(limits, dict) and {"lower", "upper"}.issubset(limits):
                                limits = {"lower": float(limits["lower"]), "upper": float(limits["upper"])}
                            record["passive"] = {"damping": physical.get("damping"), "limits": deepcopy(limits)}
                        for field in ("target", "signal", "passive", "initial_position"):
                            if field in explicit:
                                record[field] = explicit.pop(field)
                        required_control = {"held": "target", "scripted": "signal"}.get(control)
                        if required_control and required_control not in record:
                            unresolved.append({**where, "address": address, "clause": "IRA-22",
                                               "reason": f"{control} requires an explicit {required_control}"})
                        if control == "passive" and (record["passive"]["limits"] is None or record["passive"]["damping"] is None):
                            unresolved.append({**where, "address": address, "clause": "IRA-22",
                                               "reason": "passive damping and limits require explicit evidence"})
                        pd = explicit.pop("pd", None)
                        if pd is not None:
                            from .control import validate_pd
                            pd = validate_pd(pd, address)
                            if address in document["pd_overrides"] and document["pd_overrides"][address] != pd:
                                raise MigrationError(f"IRA-26: conflicting PD values across formats at {address}")
                            document["pd_overrides"][address] = pd
                        elif control != "passive":
                            unresolved.append({**where, "address": address, "clause": "IRA-37", "reason": "PD tuning requires explicit migration mapping"})
                    if explicit:
                        raise MigrationError(f"IRA-41: unknown mapping fields at {fmt}/{key}: {sorted(explicit)}")
                    sensor_body = kind == "bodies" and role.startswith("sensor_") and role[7:] in SENSOR_TYPES
                    if sensor_body and "sensing" not in record.setdefault("participation", []):
                        record["participation"].append("sensing")
                    existing = document[kind].get(address)
                    if existing is not None:
                        comparable = lambda r: {k: v for k, v in r.items() if k not in ("bindings", "legacy_role", "legacy_roles_per_format")}
                        if fmt in existing["bindings"] or comparable(existing) != comparable(record):
                            unresolved.append({**where, "address": address, "clause": "IRA-06", "reason": "conflicting physical binding or cross-format semantics", "conflicts_with": deepcopy(existing["bindings"])})
                            continue
                        existing["bindings"].update(record["bindings"])
                        existing["legacy_roles_per_format"][fmt] = role
                    else:
                        document[kind][address] = record
                    if sensor_body:
                        identity = f"sensor:{role[7:]}.{_identifier(name)}"
                        sensor = {"body": address, "calibration": "uncalibrated", "legacy_role": role}
                        if identity in document["sensors"] and document["sensors"][identity] != sensor:
                            raise MigrationError(f"IRA-27: conflicting legacy sensor identity {identity}")
                        document["sensors"][identity] = sensor
                    if canonical and role in ("foot_L", "foot_R") and kind == "joints":
                        changes.append({**where, "clause": "IRA-46", "field": "ankle_semantics", "before": role, "after": address})
    if not any(entry.get("assets", {}).values()):
        unresolved.append({"clause": "IRA-46", "reason": "no physical asset reference; skeleton is not ready"})
    # Source pose/PD payloads remain archived and cannot silently become active
    # address-keyed settings. Default poses that identify exactly one new address
    # can be carried without inventing an angle or merging ambiguous role names.
    poses = entry.get("default_init_joint_angles") or {}
    for role, value in poses.items():
        addresses = [a for a, r in document["joints"].items() if role in r["legacy_roles_per_format"].values()]
        if len(addresses) == 1:
            row = document["joints"][addresses[0]]
            if "initial_position" not in row:
                row["initial_position"] = value
        else:
            unresolved.append({"clause": "IRA-41", "legacy_role": role,
                               "reason": "default pose does not resolve to exactly one address"})
    candidate["ira"] = document
    validate_structure(document)
    validate_sensors(document)
    return {"candidate": candidate, "normalization": changes, "unresolved": deepcopy(unresolved)}


def propose_registry(source: dict, *, discoveries: dict | None = None, mappings: dict | None = None) -> dict:
    """Create a reviewable registry proposal, including archived overlay intents.

    Overlay role/out-of-scope intents are converted only when a matching physical
    binding exists. Nonsemantic physical corrections remain byte-equivalent JSON
    values. No production overlay hook is called or mutated here.
    """
    if not isinstance(source, dict) or not isinstance(source.get("robots"), dict):
        raise MigrationError("IRA-41: expected a registry object with robots")
    candidate, reports = deepcopy(source), {}
    for sku, entry in source["robots"].items():
        result = propose_entry(entry, (discoveries or {}).get(sku), (mappings or {}).get(sku))
        candidate["robots"][sku] = result.pop("candidate")
        reports[sku] = {**result, "diff": _diff(entry, candidate["robots"][sku])}
    overlay_proposals = {}
    for sku, formats in source.get("robot_overlays", {}).items():
        per_format = {}
        for fmt, block in formats.items():
            intents = []
            for role, name in block.get("roles", {}).items():
                matches = [(a, r) for kind in ("joints", "bodies") for a, r in candidate.get("robots", {}).get(sku, {}).get("ira", {}).get(kind, {}).items()
                           if r["bindings"].get(fmt, {}).get("name") == name]
                intents.append({"legacy_role": role, "physical_name": name,
                                "addresses": [a for a, _ in matches], "status": "review" if len(matches) == 1 else "unresolved"})
            for name in block.get("out_of_scope", []):
                intents.append({"legacy_role": "__out_of_scope__", "physical_name": name,
                                "addresses": [], "status": "unresolved"})
            if intents:
                per_format[fmt] = {"legacy_overlay": deepcopy(block), "intents": intents,
                                   "status": "requires_explicit_address_overlay"}
        if per_format:
            overlay_proposals[sku] = per_format
    # Old overlay blocks stay archived/unapplied; production must not replay
    # role-slot deletion against new IRA bindings (IRA-45).
    if overlay_proposals:
        candidate["ira_overlay_migration"] = overlay_proposals
        for sku, formats in overlay_proposals.items():
            for fmt in formats:
                if sku in candidate["robots"]:
                    candidate["robots"][sku]["ira"]["unresolved"].append({
                        "clause": "IRA-45", "format": fmt,
                        "reason": "legacy overlay semantics require explicit address overlay review"})
                for field in ("roles", "out_of_scope"):
                    candidate["robot_overlays"][sku][fmt].pop(field, None)
        for sku in reports:
            reports[sku]["unresolved"] = deepcopy(candidate["robots"][sku]["ira"]["unresolved"])
            reports[sku]["diff"] = _diff(source["robots"][sku], candidate["robots"][sku])
    proposal = {"schema": PROPOSAL_SCHEMA, "source_sha256": document_digest(source),
                "source": deepcopy(source), "candidate": candidate, "robots": reports,
                "overlay_proposals": overlay_proposals, "diff": _diff(source, candidate)}
    proposal["proposal_sha256"] = document_digest(proposal)
    return proposal


def apply_proposal(source: dict, proposal: dict, *, confirmation: str | None = None) -> dict:
    """Return a confirmed candidate; this API has no filesystem side effects."""
    if proposal.get("schema") != PROPOSAL_SCHEMA:
        raise MigrationError("IRA-45: unknown migration proposal schema")
    expected = document_digest({k: v for k, v in proposal.items() if k != "proposal_sha256"})
    if proposal.get("proposal_sha256") != expected:
        raise MigrationError("IRA-45: proposal changed; generate and review a new diff")
    if not confirmation or confirmation != expected:
        raise MigrationError("IRA-45: explicit user confirmation must name this proposal SHA-256")
    if document_digest(source) != proposal["source_sha256"] or source != proposal["source"]:
        raise MigrationError("IRA-45: source changed since review; generate a new proposal")
    candidate = proposal["candidate"]
    if proposal["diff"] != _diff(source, candidate):
        raise MigrationError("IRA-45: reviewed diff does not describe the candidate")
    _preserve_archives(source, candidate)
    for entry in candidate["robots"].values():
        validate_structure(entry["ira"])
        validate_sensors(entry["ira"])
    return deepcopy(candidate)


def reverse_proposal(current: dict, proposal: dict, *, confirmation: str | None = None) -> dict:
    """Explicit rollback returns the retained original; never silently executes."""
    apply_proposal(proposal["source"], proposal, confirmation=confirmation)
    if current != proposal["candidate"]:
        raise MigrationError("IRA-45: migrated document changed; rollback needs a new diff")
    restored = deepcopy(proposal["source"])
    # Rollback restores legacy semantics but must not erase the migration's
    # read-only provenance, including sensor and root archives (IRA-43).
    restored["ira_legacy_archive"] = deepcopy(current)
    return restored
