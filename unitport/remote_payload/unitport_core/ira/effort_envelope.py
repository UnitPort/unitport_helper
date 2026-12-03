"""Speed-dependent effort envelopes: a driven joint's torque cap as a function of its speed.

A servo is not always a constant cap. A measured torque-speed curve (flat to a
corner speed, then decaying) is asset evidence, read from the robot's own files
by the importer (``shared/gain-config.js.html``) and stored per address in the
IRA document's ``effort_envelopes``, in SI units, with the file, key and the
values as the file stated them. Nothing here invents or defaults a number: a
joint without an envelope keeps its constant effort limit.

``effort_envelope_limit`` is the only Python statement of the curve math. It is
written in operators that Python floats and torch tensors share, so the Isaac
Lab emit embeds this very function (``runtime_source``) rather than a second
copy. The browser twin is ``js/sim/effort_envelope.mjs``; a parity test holds
the two to the same samples.
"""
from __future__ import annotations

import inspect
import math

from .address import AddressError

#: Shape name -> the SI fields that define it. The names are the file's own
#: ``torque_speed.model`` words, so a file that names another shape is refused,
#: never approximated by one of these.
SHAPES = {
    "exp_decay_with_cutoff": ("plateau_nm", "corner_rad_s", "decay_rad_s", "cutoff_rad_s"),
    "linear_decay": ("plateau_nm", "corner_rad_s", "zero_rad_s"),
}
_OPTIONAL = {"linear_decay": ("torque_basis",)}


def _envelope_relu(x):
    return (x + abs(x)) * 0.5


def effort_envelope_limit(speed, envelope, exp):
    """Torque magnitude [N*m] the envelope allows at joint speed ``speed`` [rad/s].

    Symmetric in the sign of speed and torque. ``exp`` is ``math.exp`` for a
    float and ``torch.exp`` for a tensor; everything else is an operator both
    understand. exp_decay_with_cutoff is zero at and above the cutoff.
    """
    w = abs(speed)
    plateau, corner = envelope["plateau_nm"], envelope["corner_rad_s"]
    if envelope["shape"] == "exp_decay_with_cutoff":
        return plateau * exp(-_envelope_relu(w - corner) / envelope["decay_rad_s"]) * (w < envelope["cutoff_rad_s"])
    x = (envelope["zero_rad_s"] - w) / (envelope["zero_rad_s"] - corner)
    return plateau * (_envelope_relu(x) - _envelope_relu(x - 1.0))


def limit_at(speed: float, envelope: dict) -> float:
    """The float form, for compile-time checks and tests."""
    return float(effort_envelope_limit(float(speed), envelope, math.exp))


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AddressError("IRA-26", f"{where}: expected a finite number")
    return float(value)


def validate_envelope(value: dict, where: str) -> dict:
    """One stored envelope, checked; returns it unchanged (no normalization)."""
    if not isinstance(value, dict) or value.get("shape") not in SHAPES:
        raise AddressError("IRA-26", f"{where}: effort envelope shape must be one of {sorted(SHAPES)}")
    shape = value["shape"]
    fields = SHAPES[shape]
    allowed = {"shape", "source", *fields, *_OPTIONAL.get(shape, ())}
    missing = [k for k in fields if k not in value]
    if missing or set(value) - allowed or "source" not in value:
        raise AddressError("IRA-26", f"{where}: effort envelope {shape} needs exactly {sorted(fields)} and source")
    nums = {k: _number(value[k], f"{where}.{k}") for k in fields}
    if nums["plateau_nm"] <= 0:
        raise AddressError("IRA-26", f"{where}: plateau_nm must be positive")
    end = nums.get("cutoff_rad_s", nums.get("zero_rad_s"))
    if not 0.0 <= nums["corner_rad_s"] < end:
        raise AddressError("IRA-26", f"{where}: need 0 <= corner speed < {'cutoff' if 'cutoff_rad_s' in nums else 'zero-torque'} speed")
    if shape == "exp_decay_with_cutoff" and nums["decay_rad_s"] <= 0:
        raise AddressError("IRA-26", f"{where}: decay_rad_s must be positive")
    if "torque_basis" in value and (not isinstance(value["torque_basis"], str) or not value["torque_basis"]):
        raise AddressError("IRA-26", f"{where}: torque_basis must be the file's own word")
    source = value["source"]
    if (not isinstance(source, dict) or not isinstance(source.get("path"), str) or not source["path"]
            or not isinstance(source.get("key"), str) or not isinstance(source.get("stated"), dict)
            or set(source) - {"path", "key", "line", "stated"}):
        raise AddressError("IRA-26", f"{where}: effort envelope source needs the file path, key and stated values")
    line = source.get("line")
    if line is not None and (isinstance(line, bool) or not isinstance(line, int) or line < 1):
        raise AddressError("IRA-26", f"{where}: source line must be a positive integer")
    return value


def validate_envelopes(document: dict) -> dict:
    """The document's ``effort_envelopes`` table: driven, held or scripted joints only."""
    table = document.get("effort_envelopes", {})
    if not isinstance(table, dict):
        raise AddressError("IRA-26", "effort_envelopes must be an address-keyed object")
    joints = document.get("joints", {})
    for address, value in table.items():
        row = joints.get(address)
        if row is None:
            raise AddressError("IRA-26", f"effort_envelopes references an absent joint address {address!r}")
        if row.get("actuation") == "passive":
            raise AddressError("IRA-26", f"{address}: a passive joint has no motor, so it has no effort envelope")
        validate_envelope(value, f"effort_envelopes.{address}")
    return table


def runtime_source() -> str:
    """The curve functions as source, for a generated file that imports nothing of ours."""
    return inspect.getsource(_envelope_relu) + "\n\n" + inspect.getsource(effort_envelope_limit)
