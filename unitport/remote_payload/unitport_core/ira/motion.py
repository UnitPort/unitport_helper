"""Explicit, ordered motion-channel address contracts (IRA-08/10/41)."""
from .address import AddressError
from .model import validate_structure


def propose_motion_map(source: dict, *, sku: str, format_id: str,
                       active_format: str, channels: list[dict],
                       source_reference: str, source_bytes: bytes) -> dict:
    """Propose an ordered physical-channel binding; never apply or infer it.

    The supplied channel declaration is review input. Its reference bytes are
    hashed as provenance, not executed. Existing proposal confirmation checks
    bind the complete source registry, declaration and resulting diff.
    """
    from copy import deepcopy
    import hashlib
    import re
    from .migration import PROPOSAL_SCHEMA, MigrationError, document_digest, _diff

    if not isinstance(source, dict) or not isinstance(source.get("robots"), dict) or sku not in source["robots"]:
        raise MigrationError("IRA-41: motion mapping needs an existing registry robot")
    if not isinstance(format_id, str) or not format_id or not isinstance(active_format, str) or not active_format:
        raise MigrationError("IRA-41: motion and physical formats must be explicit")
    if not isinstance(source_reference, str) or not source_reference or not isinstance(source_bytes, bytes) or not source_bytes:
        raise MigrationError("IRA-41: motion mapping needs source reference bytes")
    if source_reference.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", source_reference) or source_reference.lower().startswith("file:"):
        raise MigrationError("IRA-41: source reference must not be a local absolute path")
    if not isinstance(channels, list) or not channels:
        raise MigrationError("IRA-41: ordered physical channels must be nonempty")
    document = source["robots"][sku].get("ira")
    validate_structure(document)
    addresses = []
    source_names = set()
    for channel in channels:
        if not isinstance(channel, dict) or set(channel) != {"source_name", "name", "axis_index"}:
            raise MigrationError("IRA-41: each channel requires source_name, target name and axis_index")
        source_name = channel["source_name"]
        if not isinstance(source_name, str) or not source_name or source_name in source_names:
            raise MigrationError("IRA-41: source channel names must be nonempty and unique")
        source_names.add(source_name)
        name, axis = channel["name"], channel["axis_index"]
        if not isinstance(name, str) or not name or type(axis) is not int or axis < 0:
            raise MigrationError("IRA-41: invalid physical channel name or axis")
        hits = [(address, row) for address, row in document["joints"].items()
                if row["bindings"].get(active_format, {}).get("name") == name
                and row["bindings"][active_format].get("axis_index") == axis]
        if len(hits) != 1:
            raise MigrationError(f"IRA-41: {active_format}/{name}/{axis} has no unique IRA binding")
        address, row = hits[0]
        if row.get("actuation") != "driven":
            raise MigrationError(f"IRA-41: motion channel {address} is not policy-controlled")
        if address in addresses:
            raise MigrationError(f"IRA-08: motion repeats address {address}")
        addresses.append(address)
    candidate = deepcopy(source)
    migration = candidate["robots"][sku]["ira"].setdefault("migration", {})
    migration.setdefault("motion_address_maps", {})[format_id] = addresses
    migration.setdefault("motion_address_sources", {})[format_id] = {
        "source_reference": source_reference,
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "active_format": active_format, "channels": deepcopy(channels),
    }
    motion_addresses(candidate["robots"][sku]["ira"], format_id, active_format=active_format)
    changes = _diff(source, candidate)
    proposal = {"schema": PROPOSAL_SCHEMA, "source_sha256": document_digest(source),
                "source": deepcopy(source), "candidate": candidate,
                "robots": {sku: {"diff": _diff(source["robots"][sku], candidate["robots"][sku])}},
                "overlay_proposals": {}, "diff": changes}
    proposal["proposal_sha256"] = document_digest(proposal)
    return proposal


def motion_addresses(document: dict, format_id: str, *, active_format: str) -> list[str]:
    """Read a reviewed clip-format migration, never infer from archived roles.

    Clip channel order is kept exactly; canonical action sorting must not
    reorder a recorded motion's columns.
    """
    validate_structure(document)
    contracts = document.get("migration", {}).get("motion_address_maps", {})
    addresses = contracts.get(format_id)
    if not isinstance(addresses, list) or not addresses or any(not isinstance(a, str) for a in addresses):
        raise AddressError("IRA-41", f"motion format {format_id!r} needs a reviewed motion_address_maps address contract")
    if len(set(addresses)) != len(addresses):
        raise AddressError("IRA-08", f"motion format {format_id!r} repeats an address")
    for address in addresses:
        row = document["joints"].get(address)
        if row is None or active_format not in row["bindings"]:
            raise AddressError("IRA-10", f"motion address {address!r} is absent in {active_format}")
    return list(addresses)


def runtime_motion_contract(document: dict, format_id: str, *, active_format: str) -> dict:
    """Freeze the reviewed column order, independently of action ordering."""
    from .migration import document_digest
    from .control import execution_plan
    from application.training.policy_interface import ira_execution_fingerprint
    addresses = motion_addresses(document, format_id, active_format=active_format)
    source = document.get('migration', {}).get('motion_address_sources', {}).get(format_id)
    if not isinstance(source, dict) or source.get('active_format') != active_format:
        raise AddressError('IRA-41', 'motion channel source declaration is missing for the active format')
    channels = source.get('channels')
    if not isinstance(channels, list) or len(channels) != len(addresses):
        raise AddressError('IRA-41', 'motion source declaration width differs from the reviewed addresses')
    names = []
    for address, channel in zip(addresses, channels):
        row = document['joints'][address]
        binding = row['bindings'][active_format]
        if not isinstance(channel, dict) or type(channel.get('axis_index')) is not int or row['actuation'] != 'driven' or channel.get('name') != binding['name'] or channel.get('axis_index') != binding['axis_index']:
            raise AddressError('IRA-41', 'motion source column differs from the reviewed physical address binding')
        if binding['axis_index'] != 0:
            raise AddressError('IRA-41', 'motion runtime currently requires scalar physical joint bindings')
        names.append(binding['name'])
    result = {'schema': 'unitport.motion_address_map@1', 'format_id': format_id,
              'active_format': active_format, 'addresses': addresses, 'joint_names': names,
              'source_sha256': source.get('sha256'), 'source_reference': source.get('source_reference'),
              'ira_execution_sha256': ira_execution_fingerprint(execution_plan(document, active_format))}
    result['sha256'] = document_digest(result)
    validate_runtime_motion_contract(result)
    return result


def validate_runtime_motion_contract(value: dict) -> None:
    """Verify a frozen compiler projection without inventing a robot mapping."""
    import re
    from .migration import document_digest
    fields = {'schema', 'format_id', 'active_format', 'addresses', 'joint_names', 'source_sha256', 'source_reference', 'ira_execution_sha256', 'sha256'}
    if not isinstance(value, dict) or set(value) != fields or value.get('schema') != 'unitport.motion_address_map@1':
        raise AddressError('IRA-41', 'invalid runtime motion address contract')
    for key in ('format_id', 'active_format', 'source_reference'):
        if not isinstance(value[key], str) or not value[key]:
            raise AddressError('IRA-41', f'invalid motion contract {key}')
    for key in ('addresses', 'joint_names'):
        rows = value[key]
        if not isinstance(rows, list) or not rows or any(not isinstance(x, str) or not x for x in rows) or len(set(rows)) != len(rows):
            raise AddressError('IRA-41', f'invalid ordered motion {key}')
    if len(value['addresses']) != len(value['joint_names']):
        raise AddressError('IRA-41', 'runtime motion address/name width differs')
    for key in ('source_sha256', 'ira_execution_sha256'):
        if not isinstance(value[key], str) or re.fullmatch('[0-9a-f]{64}', value[key]) is None:
            raise AddressError('IRA-41', f'runtime motion {key} is missing')
    if value['sha256'] != document_digest({k: v for k, v in value.items() if k != 'sha256'}):
        raise AddressError('IRA-41', 'runtime motion mapping hash mismatch')


def verify_runtime_motion_contract(value: dict, ira_execution: dict) -> None:
    """Bind compiler metadata to the actual run's addressed action config."""
    from application.training.policy_interface import ira_execution_fingerprint
    validate_runtime_motion_contract(value)
    if ira_execution_fingerprint(ira_execution) != value['ira_execution_sha256']:
        raise AddressError('IRA-41', 'runtime motion IRA identity differs from the actual action configuration')
    if ira_execution.get('format') != value['active_format']:
        raise AddressError('IRA-41', 'runtime motion active format differs from the actual action configuration')
    rows = {row['address']: row for row in ira_execution['joints']}
    for address, name in zip(value['addresses'], value['joint_names']):
        row = rows.get(address)
        if row is None or row['name'] != name or row['axis_index'] != 0 or row['actuation'] != 'driven':
            raise AddressError('IRA-41', 'runtime motion column binding differs from the actual action configuration')
