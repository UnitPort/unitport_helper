"""Measured actuator limits: one projection for cards, review and compilation.

Physical evidence and a user's control ceiling are deliberately separate.
Historical discovery records without limit evidence remain readable as unknown.
"""
from __future__ import annotations

from copy import deepcopy
import math

from .evidence import validate_snapshot, snapshot_digest

_UNSET = object()


def quantity(value=None, source=None) -> dict:
    """A finite nonnegative physical cap; absence never becomes zero."""
    if value is None:
        return {"value": None, "state": "unknown", "source": None}
    if isinstance(value, bool):
        raise ValueError("Physical actuator limits must be numbers")
    value = float(value)
    if not math.isfinite(value):
        return {"value": None, "state": "unknown", "source": None}
    if value < 0:
        raise ValueError("Physical actuator limits cannot be negative")
    return {"value": value, "state": "measured", "source": source}


def _range(values, enabled):
    if not enabled:
        return None
    low, high = map(float, values)
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        return None
    return low, high


def mjcf_configured_drives(model) -> dict:
    """``{joint id: (low, high)}`` for joints the file declares driven WITHOUT an actuator.

    A model with no ``<actuator>`` section at all leaves its actuators to
    configuration (the mjlab convention) and states each motor joint's torque
    cap as ``actuatorfrcrange``. That attribute only means "actuators act on
    this joint, clamped to this range", so it is the file's own drive evidence.
    A model that declares any actuator answers through its transmissions
    alone. Hinge and slide joints only: a multi-axis cap is not per-axis.
    """
    if int(model.nu) or not hasattr(model, "jnt_actfrclimited"):
        return {}
    out = {}
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) not in (2, 3):
            continue
        bounds = _range(model.jnt_actfrcrange[joint], model.jnt_actfrclimited[joint])
        if bounds is not None:
            out[joint] = bounds
    return out


def mjcf_model_limits(model) -> dict:
    """Extract joint-axis caps from the ORIGINAL compiled model, never a viewer.

Fixed-gain direct force controls include their gain and transmission gear.
Multiple actuator contributions add; a joint actuator-force clamp bounds the
sum. Position/velocity control ranges are never interpreted as force ranges.
"""
    contributions = {}
    for actuator in range(model.nu):
        force = _range(model.actuator_forcerange[actuator], model.actuator_forcelimited[actuator])
        control = _range(model.actuator_ctrlrange[actuator], model.actuator_ctrllimited[actuator])
        direct = (int(model.actuator_gaintype[actuator]) == 0
                  and int(model.actuator_biastype[actuator]) == 0
                  and int(model.actuator_dyntype[actuator]) == 0)
        source = "MJCF.actuator.forcerange" if force else None
        if direct and control is not None:
            gain = float(model.actuator_gainprm[actuator][0])
            scaled = sorted(v * gain for v in control)
            if all(math.isfinite(v) for v in scaled):
                force = tuple(min(max(v, force[0]), force[1]) for v in scaled) if force else tuple(scaled)
                source = "MJCF.actuator.forcerange+ctrlrange" if source else "MJCF.actuator.ctrlrange"
        gear = [float(v) for v in model.actuator_gear[actuator]]
        target, kind = int(model.actuator_trnid[actuator][0]), int(model.actuator_trntype[actuator])
        axes = []
        if kind in (0, 1):
            jt = int(model.jnt_type[target])
            count = 6 if jt == 0 else 3 if jt == 1 else 1
            if kind == 0 or count == 1:
                axes = [(target, axis, gear[axis]) for axis in range(count) if gear[axis] != 0]
        elif kind == 3:
            start, count = int(model.tendon_adr[target]), int(model.tendon_num[target])
            wraps = range(start, start + count)
            if all(int(model.wrap_type[w]) == 1 for w in wraps):
                axes = [(int(model.wrap_objid[w]), 0, gear[0] * float(model.wrap_prm[w]))
                        for w in range(start, start + count) if gear[0] * float(model.wrap_prm[w]) != 0]
        evidence = {"actuator_index": actuator, "transmission": kind, "gear": gear,
                    "force_limited": bool(model.actuator_forcelimited[actuator]),
                    "force_range": [float(v) for v in model.actuator_forcerange[actuator]],
                    "control_limited": bool(model.actuator_ctrllimited[actuator]),
                    "control_range": [float(v) for v in model.actuator_ctrlrange[actuator]],
                    "gain_type": int(model.actuator_gaintype[actuator]),
                    "bias_type": int(model.actuator_biastype[actuator]),
                    "dynamics_type": int(model.actuator_dyntype[actuator]),
                    "fixed_gain": float(model.actuator_gainprm[actuator][0])}
        for joint, axis, coefficient in axes:
            interval = tuple(sorted(v * coefficient for v in force)) if force else None
            contributions.setdefault((joint, axis), []).append((interval, source, dict(evidence, coefficient=coefficient)))
    result = {}
    for joint in range(model.njnt):
        jt = int(model.jnt_type[joint])
        count = 6 if jt == 0 else 3 if jt == 1 else 1
        for axis in range(count):
            terms = contributions.get((joint, axis), [])
            bounds = None
            source = None
            if terms and all(term[0] is not None for term in terms):
                bounds = (sum(term[0][0] for term in terms), sum(term[0][1] for term in terms))
                source = "+".join(sorted({term[1] for term in terms})) + "*transmission"
            joint_range = None
            if count == 1 and hasattr(model, "jnt_actfrclimited"):
                joint_range = _range(model.jnt_actfrcrange[joint], model.jnt_actfrclimited[joint])
            if joint_range is not None:
                bounds = (tuple(min(max(v, joint_range[0]), joint_range[1]) for v in bounds)
                          if bounds is not None else joint_range)
                source = (source + "+" if source else "") + "MJCF.joint.actuatorfrcrange"
            if bounds is not None and bounds[0] > bounds[1]:
                raise ValueError("MJCF actuator and joint force limits have an empty intersection")
            result[(joint, axis)] = {
                "effort": quantity(max(abs(v) for v in bounds), source) if bounds is not None else quantity(),
                "velocity": quantity(), "actuator_evidence": [term[2] for term in terms],
                "joint_actuator_force_range": list(joint_range) if joint_range is not None else None,
            }
    return result


def _fact_limit(fact, field, format):
    evidence = fact.get("actuator_limits") or {}
    if field in evidence:
        row = evidence[field]
        if not isinstance(row, dict) or row.get("state") not in ("measured", "unknown"):
            raise ValueError("Invalid actuator limit evidence")
        return quantity(row.get("value"), row.get("source")) if row["state"] == "measured" else quantity()
    # The older URDF discovery already retained authored SI limit attributes.
    limits = fact.get("limits")
    if format == "URDF" and isinstance(limits, dict) and field in limits:
        return quantity(limits[field], "URDF.joint.limit." + field)
    return quantity()


def project_physical_limits(snapshot: dict | None, *, format: str | None = None) -> dict:
    """Project all physical axes, including axes not yet assigned an address."""
    if snapshot is not None:
        validate_snapshot(snapshot)
        if format is not None and snapshot["format"] != format:
            raise ValueError("Actuator limit snapshot format mismatch")
        format = snapshot["format"]
    by_id, by_name = {}, {}
    for fact in (snapshot or {}).get("dofs", []):
        row = {"name": fact["joint_name"], "physical_id": fact["id"],
               "axis_index": fact["axis_index"], "actuated": fact["actuated"],
               "effort": _fact_limit(fact, "effort", format),
               "velocity": _fact_limit(fact, "velocity", format)}
        by_id[fact["id"]] = row
        # A multi-axis name is not a scalar cap: only by_physical_id is valid.
        if row["name"] not in by_name:
            by_name[row["name"]] = row
        else:
            by_name[row["name"]] = None
    return {"schema": "unitport/actuator_limits@1", "format": format,
            "snapshot_sha256": (snapshot or {}).get("sha256"),
            "state": "measured" if by_id else "unknown",
            "by_physical_id": by_id, "by_name": {k: v for k, v in by_name.items() if v is not None},
            "missing_effort": sorted({r["name"] for r in by_id.values() if r["actuated"] and r["effort"]["value"] is None}),
            "missing_velocity": sorted({r["name"] for r in by_id.values() if r["actuated"] and r["velocity"]["value"] is None})}


def _own_rows(document: dict, format: str, snapshot, active: str) -> dict:
    """``{address: physical row}`` for one sibling format's own evidence.

    Bound by the document's binding for that format when it has one. Most
    robots are bound in their MAIN format only, so otherwise the joint's name
    in the active format is the identity -- the same rule the importer's
    cross-fill applies between the files of one package (UPRobotIR.crossFill:
    names are the only identity). Scalar joints only; a multi-axis name is not
    a cap (``project_physical_limits`` already drops those from ``by_name``).
    """
    physical = project_physical_limits(snapshot, format=format)
    rows = {}
    for address, joint in document.get("joints", {}).items():
        bindings = joint.get("bindings", {})
        binding = bindings.get(format)
        if binding is not None:
            row = physical["by_physical_id"].get(binding["dof_id"])
            if row is not None and (row["name"] != binding["name"] or row["axis_index"] != binding["axis_index"]):
                raise ValueError("Actuator limit binding differs from physical evidence")
        else:
            mine = bindings.get(active)
            if mine is None or mine.get("axis_index") != 0:
                continue
            row = physical["by_name"].get(mine["name"])
        rows[address] = row
    return rows


def _sibling_value(address: str, field: str, siblings: dict):
    """What the robot's OTHER model files state for one address, or why nothing.

    User ruling 2026-09-28: a number the user's files state is used, not left
    Unknown. A package ships one robot as several files, and a format that
    cannot express a quantity (MJCF has no joint velocity limit) is not
    evidence that the robot has none. Returns ``(quantity, None)``,
    ``(None, "disagree")`` when two files state different numbers -- taking
    either would be choosing between the user's files -- or ``(None, None)``.
    """
    stated = []
    for fmt in sorted(siblings):
        row = siblings[fmt].get(address)
        cap = (row or {}).get(field) or {}
        if cap.get("state") == "measured" and cap.get("value") is not None:
            stated.append((fmt, cap))
    if not stated:
        return None, None
    first = stated[0][1]["value"]
    if any(not math.isclose(cap["value"], first, rel_tol=1e-6, abs_tol=1e-9) for _f, cap in stated):
        return None, "disagree"
    fmt, cap = stated[0]
    also = [f for f, _c in stated[1:]]
    source = "%s (from the %s file%s)" % (cap.get("source") or fmt, fmt,
                                          (", same in " + ", ".join(also)) if also else "")
    return {**quantity(first, source), "from_format": fmt}, None


def project_limits(document: dict, format: str, *, snapshot=_UNSET, siblings=None) -> dict:
    """One format's caps by address; a quantity it does not state comes from a sibling.

    ``siblings`` maps OTHER formats of the same robot to their snapshots. The
    active format's own statement always wins; only a gap is filled, and each
    filled value names the file it came from.
    """
    snapshot = document.get("discovery", {}).get(format) if snapshot is _UNSET else snapshot
    result = project_physical_limits(snapshot, format=format)
    result.update(by_address={}, missing_effort=[], missing_velocity=[], sibling_conflicts=[])
    others = {fmt: _own_rows(document, fmt, snap, format) for fmt, snap in (siblings or {}).items()
              if fmt != format and snap is not None}
    for address, joint in document.get("joints", {}).items():
        binding = joint.get("bindings", {}).get(format)
        if binding is None:
            continue
        physical = result["by_physical_id"].get(binding["dof_id"])
        if physical is not None and (physical["name"] != binding["name"] or physical["axis_index"] != binding["axis_index"]):
            raise ValueError("Actuator limit binding differs from physical evidence")
        row = deepcopy(physical) if physical else {"name": binding["name"], "physical_id": binding["dof_id"],
              "axis_index": binding["axis_index"], "effort": quantity(), "velocity": quantity()}
        row["actuation"] = joint["actuation"]
        # Asset evidence the model file cannot state; present only on the joints that have one.
        envelope = document.get("effort_envelopes", {}).get(address)
        if envelope is not None and joint["actuation"] != "passive":
            row["effort_envelope"] = deepcopy(envelope)
        result["by_address"][address] = row
        if joint["actuation"] != "passive":
            for field in ("effort", "velocity"):
                if row[field]["value"] is None and others:
                    filled, why = _sibling_value(address, field, others)
                    if filled is not None:
                        row[field] = filled
                    elif why:
                        result["sibling_conflicts"].append({"address": address, "field": field})
                if row[field]["value"] is None:
                    result["missing_" + field].append(address)
    return result


def attach_card_limits(card: dict, snapshots: dict | None = None, document: dict | None = None) -> dict:
    """Attach a read-only projection; never retain baked scalar physical caps."""
    document = document if document is not None else card.get("ira")
    snapshots = snapshots if snapshots is not None else (document or {}).get("discovery", {})
    formats = set(card.get("models", {})) | set(snapshots)
    card["actuator_limits_per_format"] = {
        fmt: project_limits(document, fmt, snapshot=snapshots.get(fmt), siblings=snapshots) if document is not None
        else project_physical_limits(snapshots.get(fmt), format=fmt) for fmt in sorted(formats)}
    pd = card.get("pd_group", {})
    for key in ("effort_limit", "velocity_limit", "caps_origin"):
        pd.pop(key, None)
    return card


def effective_limit(measured: dict, control=None) -> dict:
    """A user ceiling constrains control; it never supplies physical evidence."""
    if control is not None:
        if isinstance(control, bool):
            raise ValueError("A control limit must be positive and finite")
        control = float(control)
        if not math.isfinite(control) or control <= 0:
            raise ValueError("A control limit must be positive and finite")
    physical = measured["value"]
    value = min(physical, control) if physical is not None and control is not None else physical if physical is not None else control
    return {"value": value, "physical": deepcopy(measured), "control": control,
            "source": "physical+control" if physical is not None and control is not None
                      else "physical" if physical is not None else "user_control" if control is not None else "unknown"}


def measure_mjcf_limits(path) -> dict:
    """Fresh source-only limit snapshot for compiler callers without web code."""
    import hashlib
    from pathlib import Path
    import mujoco
    path = Path(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    configured = mjcf_configured_drives(model)
    facts = []
    for (jid, axis), cap in mjcf_model_limits(model).items():
        if int(model.jnt_type[jid]) == 0:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name:
            raise ValueError("Actuator limits require named source joints")
        facts.append({"id": f"{name}#{axis}", "joint_name": name, "axis_index": axis,
                      "actuated": bool(cap["actuator_evidence"]) or jid in configured,
                      "actuator_limits": cap})
    snapshot = {"schema": "unitport/discovery@1", "format": "MJCF", "dofs": facts, "bodies": [],
                "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    snapshot["sha256"] = snapshot_digest(snapshot)
    return snapshot
