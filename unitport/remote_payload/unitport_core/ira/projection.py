"""Address based registry views; archived roles never drive these projections."""
from copy import deepcopy

from .address import parse_address
from .model import validate_structure
from .control import action_addresses, execution_plan
from .sensors import capability_evidence


def format_tables(document: dict) -> tuple[dict, dict]:
    registry = validate_structure(document)
    result = []
    for kind in ("joints", "bodies"):
        formats = {}
        for address in sorted(document[kind], key=lambda a: parse_address(a, components=registry.names).sort_key):
            row = document[kind][address]
            for fmt, binding in row["bindings"].items():
                formats.setdefault(fmt, {})[address] = {
                    **deepcopy(binding), "address": address, "tags": list(row.get("tags", [])),
                    "participation": list(row["participation"]),
                    **({"actuation": row["actuation"]} if kind == "joints" else {}),
                }
        result.append(formats)
    return result[0], result[1]


def action_bindings(document: dict, format: str) -> list[dict]:
    return [{"address": a, **document["joints"][a]["bindings"][format]}
            for a in action_addresses(document, format=format)]


def training_fields(document: dict, format: str) -> dict:
    joints, bodies = format_tables(document)
    actions = action_bindings(document, format)
    return {"ira": deepcopy(document), "ira_execution": execution_plan(document, format),
            "joints_per_format": joints, "bodies_per_format": bodies,
            "joint_order": [r["name"] for r in actions],
            "joint_ir_roles": [r["address"] for r in actions],
            "body_role_map": {}, "capabilities": capability_evidence(document, format=format)}
