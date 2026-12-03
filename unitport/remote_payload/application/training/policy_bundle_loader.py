"""Read actual PolicyBundle ZIP bytes at the dependency-equipped execution boundary."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import PurePosixPath
import stat
from zipfile import ZipFile

from application.training.manifest_schema import validate_manifest
from application.training.policy_interface_consumer import validate_contract, validate_policy_artifact


@dataclass(frozen=True)
class LoadedPolicyBundle:
    bundle_sha256: str
    manifest_sha256: str
    policy_sha256: str
    manifest: dict
    policy_bytes: bytes
    interface_verified: bool


def _finite_tree(value, _active=None, _budget=None, _depth=0):
    active = set() if _active is None else _active
    budget = [100_000] if _budget is None else _budget
    budget[0] -= 1
    if _depth > 64 or budget[0] < 0 or id(value) in active:
        raise ValueError('policy_bundle_manifest_structure_budget')
    if isinstance(value, dict):
        active.add(id(value))
        if any(not isinstance(k, str) for k in value):
            raise ValueError('policy_bundle_manifest_key_invalid')
        for child in value.values():
            _finite_tree(child, active, budget, _depth + 1)
        active.remove(id(value))
    elif isinstance(value, list):
        active.add(id(value))
        for child in value:
            _finite_tree(child, active, budget, _depth + 1)
        active.remove(id(value))
    elif type(value) is float and not math.isfinite(value):
        raise ValueError('policy_bundle_nonfinite')
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ValueError('policy_bundle_manifest_type_invalid')


def _manifest(raw):
    import yaml

    class UniqueSafeLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        rows = loader.construct_pairs(node, deep=deep)
        result = {}
        for key, value in rows:
            if not isinstance(key, str) or key in result:
                raise ValueError('policy_bundle_manifest_duplicate_key')
            result[key] = value
        return result

    UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    result = yaml.load(raw.decode('utf-8'), Loader=UniqueSafeLoader)
    _finite_tree(result)
    if not isinstance(result, dict):
        raise ValueError('policy_bundle_manifest_invalid')
    return result


def _entries(payload, *, max_uncompressed_bytes):
    if type(max_uncompressed_bytes) is not int or max_uncompressed_bytes <= 0:
        raise ValueError('policy_bundle_budget_invalid')
    with ZipFile(BytesIO(payload)) as archive:
        names, output, total, components = set(), {}, 0, {}
        for row in archive.infolist():
            name = row.orig_filename
            path = PurePosixPath(name)
            if (not name or '\0' in name or name.startswith('/') or '\\' in name or ':' in name
                    or any(p in ('', '.', '..') for p in name.rstrip('/').split('/'))
                    or str(path) != name.rstrip('/') or name.casefold() in names):
                raise ValueError('policy_bundle_path_invalid_or_duplicate')
            names.add(name.casefold())
            parts = name.rstrip('/').split('/')
            for count in range(1, len(parts) + 1):
                prefix = '/'.join(parts[:count])
                declaration = (prefix, count < len(parts) or row.is_dir())
                if prefix.casefold() in components and components[prefix.casefold()] != declaration:
                    raise ValueError('policy_bundle_path_component_conflict')
                components[prefix.casefold()] = declaration
            mode = row.external_attr >> 16
            if stat.S_ISLNK(mode) or row.flag_bits & 1:
                raise ValueError('policy_bundle_link_or_encryption_unsupported')
            if row.is_dir():
                continue
            if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                raise ValueError('policy_bundle_nonregular_entry')
            total += row.file_size
            if total > max_uncompressed_bytes:
                raise ValueError('policy_bundle_uncompressed_budget_exceeded')
            output[name] = archive.read(row)
        return output


def load_policy_bundle(payload, *, expected_sha256, expected_bytes, max_uncompressed_bytes, robot_identity,
                       expected_model=None, expected_actor_fingerprint=None, required_method=None):
    """Inspection accepts old bundles; downstream admission requires a verified sealed ABI."""
    if (type(payload) is not bytes or type(expected_bytes) is not int
            or len(payload) != expected_bytes or sha256(payload).hexdigest() != expected_sha256):
        raise ValueError('policy_bundle_hash_mismatch')
    entries = _entries(payload, max_uncompressed_bytes=max_uncompressed_bytes)
    raw = entries['manifest.yaml']
    manifest_digest = sha256(raw).hexdigest()
    if entries['manifest.sha256'].decode('ascii').strip() != manifest_digest:
        raise ValueError('policy_bundle_manifest_hash_mismatch')
    manifest = _manifest(raw)
    validate_manifest(manifest, robot_identity=robot_identity)
    if manifest['robot']['sku'] != robot_identity.get('sku'):
        raise ValueError('policy_bundle_robot_mismatch')
    record = {key: manifest['policy'].get(key) for key in ('file', 'sha256', 'bytes')}
    validate_policy_artifact(record)
    policy = entries[record['file']]
    validate_policy_artifact(record, policy)
    if manifest['policy'].get('format') != 'onnx':
        raise ValueError('policy_bundle_format_unsupported')
    import onnx
    model = onnx.load_model_from_string(policy)
    if any(row.external_data for row in model.graph.initializer):
        raise ValueError('policy_bundle_external_tensor_unsupported')
    onnx.checker.check_model(model)
    inputs, outputs = model.graph.input, model.graph.output
    obs_dim, action_dim = manifest['observation_space']['dim'], manifest['action_space']['dim']
    if (not inputs or not outputs or len(inputs[0].type.tensor_type.shape.dim) != 2
            or inputs[0].type.tensor_type.shape.dim[1].dim_value != obs_dim
            or len(outputs[0].type.tensor_type.shape.dim) != 2
            or outputs[0].type.tensor_type.shape.dim[1].dim_value != action_dim):
        raise ValueError('policy_bundle_network_shape_mismatch')
    contract = manifest['deploy_contract']
    sealed = validate_contract(contract, obs_dim=obs_dim, action_dim=action_dim)
    if sealed:
        from application.training.policy_interface_consumer import validate_normalizer_proof
        validate_normalizer_proof(contract.get('policy_interface_normalizers'), contract['policy_interface'])
    provenance = manifest.get('training_provenance', {})
    motion = provenance.get('motion_address_maps')
    if motion is not None:
        from unitport_core.ira.motion import verify_runtime_motion_contract
        validate_policy_artifact({key: motion.get(key) for key in ('file', 'sha256', 'bytes')})
        data = entries[motion['file']]
        validate_policy_artifact({key: motion[key] for key in ('file', 'sha256', 'bytes')}, data)
        maps = json.loads(data)
        if not maps or list(maps) != motion['formats']:
            raise ValueError('policy_bundle_motion_map_mismatch')
        for key, value in maps.items():
            verify_runtime_motion_contract(value, contract['ira_execution'])
            if key != value['format_id'] or value['ira_execution_sha256'] != motion['ira_execution_sha256']:
                raise ValueError('policy_bundle_motion_map_mismatch')
    if required_method is not None and provenance.get('method_descriptor') != required_method:
        raise ValueError('policy_bundle_source_mismatch')
    if required_method is not None or expected_model is not None or expected_actor_fingerprint is not None:
        if not sealed:
            raise ValueError('policy_bundle_interface_unverified')
        interface = contract['policy_interface']
        if expected_model is None or interface['actor']['model'] != expected_model:
            raise ValueError('policy_bundle_robot_mismatch')
        if expected_actor_fingerprint is None or interface['fingerprints']['actor'] != expected_actor_fingerprint:
            raise ValueError('policy_bundle_abi_mismatch')
    return LoadedPolicyBundle(expected_sha256, manifest_digest, record['sha256'], manifest, policy, sealed)
