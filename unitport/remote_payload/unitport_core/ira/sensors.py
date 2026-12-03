"""IRA-27–32 sensor attachments and evidence-backed capability references."""
from __future__ import annotations

import re
from .address import AddressError, parse_address
from .control import _finite, drive_of
from .model import validate_structure

SENSOR_TYPES = frozenset({"imu", "lidar", "camera", "depth", "radar", "sonar", "gps",
                          "force", "tactile", "encoder", "rgbd"})
SENSING_CAPABILITIES = frozenset("sensing." + name for name in SENSOR_TYPES if name != "rgbd")
CAPABILITIES = SENSING_CAPABILITIES | {"contact.endpoint", "locomotion.legged", "locomotion.rolling", "manipulation.grasp", "manipulation.serial"}
_IDENTITY = re.compile(r"sensor:([a-z]+)\.([A-Za-z0-9_]{1,32})\Z", re.ASCII)


def parse_sensor_identity(value: str) -> tuple[str, str]:
    match = _IDENTITY.fullmatch(value) if isinstance(value, str) else None
    if match is None or match.group(1) not in SENSOR_TYPES:
        raise AddressError("IRA-28", f"invalid sensor identity {value!r}; types: {sorted(SENSOR_TYPES)}")
    return match.group(1), match.group(2)


def parse_attachment(value: str, *, components=None) -> tuple[str, str]:
    if not isinstance(value, str) or value.count("@") != 1:
        raise AddressError("IRA-27", "attachment must be sensor:type.instance @ body.address/index")
    identity, body = (part.strip() for part in value.split("@"))
    parse_sensor_identity(identity)
    kwargs = {} if components is None else {"components": components}
    return identity, parse_address(body, kind="body", **kwargs).canonical


def validate_sensors(document: dict) -> dict[str, dict]:
    registry = validate_structure(document)
    sensors = document.get("sensors", {})
    if not isinstance(sensors, dict):
        raise AddressError("IRA-27", "sensors must be keyed by sensor:type.instance")
    result = {}
    for identity, record in sensors.items():
        kind, instance = parse_sensor_identity(identity)
        if not isinstance(record, dict) or set(record) - {"body", "extrinsics", "calibration", "source", "legacy_role"}:
            raise AddressError("IRA-27", f"{identity}: invalid attachment fields")
        body = record.get("body")
        parse_address(body, components=registry.names, kind="body")
        if body not in document["bodies"] or "sensing" not in document["bodies"][body].get("participation", []):
            raise AddressError("IRA-27", f"{identity}: {body!r} must be a declared sensing body")
        calibration = record.get("calibration", "uncalibrated")
        if calibration not in ("calibrated", "uncalibrated"):
            raise AddressError("IRA-31", f"{identity}: invalid calibration state")
        extrinsics = record.get("extrinsics")
        if extrinsics is not None:
            if not isinstance(extrinsics, dict) or set(extrinsics) != {"pos", "rpy"}:
                raise AddressError("IRA-31", f"{identity}: extrinsics need pos and rpy")
            for field in ("pos", "rpy"):
                vec = extrinsics[field]
                if not isinstance(vec, list) or len(vec) != 3:
                    raise AddressError("IRA-31", f"{identity}.{field}: expected three coordinates")
                for value in vec:
                    _finite(value, f"{identity}.{field}")
            if record.get("source") not in ("asset", "user"):
                raise AddressError("IRA-31", f"{identity}: declare asset or user extrinsic source")
        elif calibration == "calibrated":
            raise AddressError("IRA-31", f"{identity}: absent extrinsics cannot be calibrated")
        result[identity] = {"type": kind, "instance": instance, "body": body,
                            "calibration": calibration, "extrinsics": extrinsics}
    return result


def capability_evidence(document: dict, *, format: str | None = None) -> dict[str, list[str]]:
    registry = validate_structure(document)
    sensors = validate_sensors(document)
    result: dict[str, list[str]] = {}
    def add(capability, identity):
        if identity not in result.setdefault(capability, []):
            result[capability].append(identity)
    available = {a for kind in ("joints", "bodies") for a, r in document[kind].items()
                 if format is None or format in r["bindings"]}
    for identity, sensor in sensors.items():
        if sensor["body"] not in available:
            continue
        types = ("camera", "depth") if sensor["type"] == "rgbd" else (sensor["type"],)
        for kind in types:
            add("sensing." + kind, identity)
    for address, row in document["bodies"].items():
        if address not in available or registry.archetype(parse_address(address, components=registry.names).component) == "free":
            continue
        if "core:contact_endpoint" in row.get("tags", []) and "collidable" in row.get("participation", []):
            add("contact.endpoint", address)
    # A wheel is a contact endpoint whose own chain link turns on a velocity-driven joint (same component.instance/index).
    carried = {parse_address(a, components=registry.names).canonical.rsplit("/", 1)[0]
               for a, r in document["joints"].items()
               if a in available and r.get("actuation") == "driven" and drive_of(r) == "velocity"}
    for address in result.get("contact.endpoint", []):
        if address in carried:
            add("locomotion.rolling", address)
    for address, row in document["joints"].items():
        if address not in available or row.get("actuation") != "driven":
            continue
        parsed = parse_address(address, components=registry.names)
        archetype = registry.archetype(parsed.component)
        if archetype == "free":
            continue
        if parsed.axis == "grip":
            add("manipulation.grasp", address)
        if archetype == "limb" and result.get("contact.endpoint"):
            add("locomotion.legged", address)
    declared = document.get("capabilities", {})
    if not isinstance(declared, dict):
        raise AddressError("IRA-38", "explicit capabilities must map names to declared address evidence")
    for capability, references in declared.items():
        if capability not in CAPABILITIES:
            raise AddressError("IRA-38", f"unknown capability {capability!r}")
        if not isinstance(references, list) or not references or any(not isinstance(a, str) or a not in available for a in references):
            raise AddressError("IRA-38", f"{capability}: explicit capability needs existing address evidence")
        # Explicit capabilities cover the deliberate free-component escape.
        # Ordinary archetypes must satisfy the official derivation above.
        for reference in references:
            parsed = parse_address(reference, components=registry.names)
            if registry.archetype(parsed.component) != "free" and reference not in result.get(capability, []):
                raise AddressError("IRA-38", f"{capability}: no physical/semantic evidence at {reference}")
            add(capability, reference)
    return result
