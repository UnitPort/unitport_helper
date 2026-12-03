"""Validate sealed policy interfaces against the actual exported consumer data.

Hashing and model provenance remain owned by policy_interface. These checks
never reseal a changed export or infer an absent model identity.
"""
from copy import deepcopy
import math
import hashlib
import re

from . import policy_interface as abi


def _equal(actual, expected, path):
    if isinstance(actual, bool) != isinstance(expected, bool):
        raise ValueError('policy_interface_consumer_mismatch: ' + path)
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError('policy_interface_consumer_mismatch: ' + path + '.keys')
        for key in actual:
            _equal(actual[key], expected[key], path + '.' + key)
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError('policy_interface_consumer_mismatch: ' + path)
        for index, (left, right) in enumerate(zip(actual, expected)):
            _equal(left, right, path + '[' + str(index) + ']')
    if actual != expected:
        raise ValueError('policy_interface_consumer_mismatch: ' + path)


def _required(container, observations):
    flag = container.get('policy_interface_required', False)
    if type(flag) is not bool:
        raise ValueError('policy_interface_required must be boolean')
    capabilities = container.get('policy_interface_capabilities', [])
    if (not isinstance(capabilities, list) or any(not isinstance(value, str) for value in capabilities)
            or len(set(capabilities)) != len(capabilities)
            or any(value not in abi.CAPABILITIES for value in capabilities)):
        raise ValueError('policy_interface_capabilities invalid')
    return flag or bool(capabilities) or any(row.get('source') == 'constant' or 'values' in row for row in observations)


def _sealed(container, observations):
    stored = container.get('policy_interface')
    required = _required(container, observations)
    if stored is None:
        if required:
            raise ValueError('policy_interface_missing')
        return None
    if not isinstance(stored, dict):
        raise ValueError('policy_interface must be an object')
    if set(stored) != {'schema', 'actor', 'training', 'fingerprints'}:
        raise ValueError('policy_interface structure invalid')
    expected = {key: stored[key] for key in ('schema', 'actor', 'training')}
    abi.verify(expected, stored, projection='actor', required=required)
    provenance = container.get('model_provenance')
    abi.validate_model_provenance(provenance)
    model = stored['actor']['model']
    _equal(model['sha256'], provenance['source_sha256'], 'model.source_sha256')
    _equal(model['ira_sha256'], provenance['ira_execution_sha256'], 'model.ira_execution_sha256')
    return stored


def _observations(actual, expected, obs_dim):
    _equal([row['name'] for row in actual], [row['name'] for row in expected], 'observations.order')
    for row, target in zip(actual, expected):
        allowed = {'name', 'dim', 'scale', 'clip', 'history_length', 'source', 'frame', 'encoding', 'unit', 'params', 'values', 'joints'}
        if set(row) - allowed:
            raise ValueError('policy_interface_consumer_mismatch: observations unknown fields')
        for field in ('dim', 'scale', 'clip', 'history_length', 'source', 'frame', 'encoding', 'unit', 'params', 'joints'):
            _equal(row.get(field), target.get(field), 'observations.' + row['name'] + '.' + field)
        if target['source'] == 'constant' or 'source' in row or 'values' in row:
            for field in ('source', 'values'):
                _equal(row.get(field), target.get(field), 'observations.' + row['name'] + '.' + field)
    width = sum(row['dim'] * row['history_length'] for row in expected)
    _equal(obs_dim, width, 'observations.total_dim')


def attach(metadata, contract, *, obs_dim):
    """Carry compiler metadata into parsed YAML only after checking real layout."""
    metadata = metadata or {}
    rows = [dict(name=name, **row) for name, row in contract['observations'].items()]
    stored = _sealed(metadata, rows)
    if stored is None:
        return
    _observations(rows, stored['actor']['observations'], obs_dim)
    for field in ('policy_interface', 'model_provenance'):
        contract[field] = deepcopy(metadata[field])
    contract['policy_interface_required'] = _required(metadata, rows)
    contract['policy_interface_capabilities'] = deepcopy(metadata.get('policy_interface_capabilities', []))


#: Sealed actor rows whose source is a Mimic (DeepMimic) reference observation; they read the training timeline.
MIMIC_SOURCE = '_unitport_task_mimic_'
#: Sealed rows of a BeyondMimic reference; their spec's Motion Signals must be the ones a tracking binding records.
TRACKING_SOURCE = '_unitport_task_tracking_'
REFERENCE_BINDING_SCHEMA = 'unitport.reference_binding@1'


def _bare_file(name, path):
    if (not isinstance(name, str) or not name or '/' in name or '\\' in name or ':' in name
            or name in ('.', '..')):
        raise ValueError('policy_interface_consumer_mismatch: ' + path)


def reference_binding(rows, binding, *, recorded=True):
    """A policy whose actor reads a Mimic reference carries the binding of the timeline it was trained against
    (new_task_design.md §R.15.2 item 6): the same clips, reference settings and key bodies its rows were sealed with,
    and, once exported (``recorded``), the timeline file's digest and size. ``recorded=False`` is the compile side,
    where no timeline exists yet. Returns the binding, or None when no actor row reads a Mimic reference."""
    mimic = [row for row in rows if str(row.get('source') or '').startswith(MIMIC_SOURCE)]
    if not mimic:
        tracking = [row for row in rows if str(row.get('source') or '').startswith(TRACKING_SOURCE)]
        if tracking and isinstance(binding, dict) and binding.get('runtime') == 'task_tracking':
            for row in tracking:
                _equal(binding.get('signals'), ((row.get('params') or {}).get('spec') or {}).get('signals'),
                       'reference_binding.signals')
        return None
    if not isinstance(binding, dict) or binding.get('runtime') != 'task_mimic':
        raise ValueError('mimic_timeline_missing: the policy reads a Mimic reference but records no reference timeline')
    _equal(binding.get('schema'), REFERENCE_BINDING_SCHEMA, 'reference_binding.schema')
    _bare_file(binding.get('timeline'), 'reference_binding.timeline')
    clips = binding.get('clips')
    if not isinstance(clips, list) or not clips or any(not isinstance(clip, dict) for clip in clips):
        raise ValueError('policy_interface_consumer_mismatch: reference_binding.clips')
    for row in mimic:
        spec = (row.get('params') or {}).get('spec')
        if not isinstance(spec, dict) or not isinstance(spec.get('clips'), list):
            raise ValueError('policy_interface_consumer_mismatch: observations.' + str(row.get('name')) + '.spec')
        _equal([clip.get('sha256') for clip in clips], [clip.get('sha256') for clip in spec['clips']],
               'reference_binding.clips')
        _equal(binding.get('obs'), spec.get('obs'), 'reference_binding.obs')
        _equal(binding.get('key_body_names'), spec.get('key_bodies_resolved'), 'reference_binding.key_body_names')
        _equal(binding.get('signals'), spec.get('signals'), 'reference_binding.signals')
    stamped = {key for key in ('timeline_sha256', 'timeline_bytes') if key in binding}
    if not recorded:
        if stamped:
            raise ValueError('policy_interface_consumer_mismatch: reference_binding records a timeline before training')
        return binding
    digest, size = binding.get('timeline_sha256'), binding.get('timeline_bytes')
    if digest is None or size is None:
        raise ValueError('mimic_timeline_missing: the reference timeline is not bound by its digest')
    if not isinstance(digest, str) or re.fullmatch('[a-f0-9]{64}', digest) is None:
        raise ValueError('policy_interface_consumer_mismatch: reference_binding.timeline_sha256')
    if type(size) is not int or size <= 0:
        raise ValueError('policy_interface_consumer_mismatch: reference_binding.timeline_bytes')
    return binding


def validate_reference_timeline(binding, payload):
    """The timeline file's bytes are the ones its binding recorded at export."""
    if (not isinstance(payload, (bytes, bytearray)) or len(payload) != binding.get('timeline_bytes')
            or hashlib.sha256(payload).hexdigest() != binding.get('timeline_sha256')):
        raise ValueError('mimic_timeline_mismatch: the reference timeline is not the one this policy was exported with')


def _recurrent(value):
    if not value:
        return None
    return dict(type=value['rnn_type'], num_layers=value['num_layers'], hidden_size=value['hidden_size'])


def _action_drive(pd_param, names, action, declared_type, declared_kinds):
    """The exported design inputs and per-column kinds are the sealed action's: frequency / damping ratio on a
    position column, bandwidth on a velocity column, and the action type that says which columns are which."""
    _equal(abi.pd_for_addresses(pd_param, names), action['pd_param'], 'action.pd_param')
    _equal(abi.omega_v_for_addresses(pd_param, names), action.get('omega_v'), 'action.omega_v')
    _equal(declared_type, action['type'], 'action.type')
    _equal(declared_kinds, action.get('target_kind'), 'action.target_kind')


def validate_contract(contract, *, obs_dim, action_dim):
    """Check final post-permutation manifest data; never bless a changed layout."""
    rows = [dict(name=name, **row) for name, row in contract['observations'].items()]
    stored = _sealed(contract, rows)
    if stored is None:
        return False
    actor = stored['actor']
    _observations(rows, actor['observations'], obs_dim)
    reference_binding(actor['observations'], contract.get('reference_binding'))
    action = actor['action']
    _equal(action_dim, len(action['joint_sdk_names']), 'action.dim')
    for field in ('joint_sdk_names', 'joint_ids_map', 'default_joint_pos', 'effort_limit'):
        _equal(contract.get(field), action[field], 'action.' + field)
    _action_drive(contract.get('pd_param'), contract['joint_sdk_names'], action,
                  contract['action'].get('type', 'joint_position'), contract['action'].get('target_kind'))
    for field in ('scale', 'clip', 'offset_mode'):
        _equal(contract['action'].get(field), action[field], 'action.' + field)
    for field in ('step_dt', 'sim_dt', 'decimation'):
        _equal(contract.get(field), actor['clock'][field], 'clock.' + field)
    _equal(_recurrent(contract.get('recurrent')), actor['recurrent'], 'recurrent')
    return True


def carry_action_kinds(contract, deploy):
    """A ``joint_target`` contract tells the player what each action column commands and which joints each joint
    observation covers; a joint-position contract adds nothing, so its player artifact keeps its bytes."""
    action = contract.get('action') or {}
    if action.get('type', 'joint_position') == 'joint_position':
        return
    deploy['action_type'] = action['type']
    deploy['action_target_kind'] = list(action['target_kind'])
    recorded = contract.get('observations') or {}
    for row in deploy['obs_terms']:
        covered = (recorded.get(row['name']) or {}).get('joints')
        if covered is not None:
            row['joints'] = list(covered)


def carry_deploy(contract, deploy, policy=None):
    """Persist the original seal and provenance into the actual player artifact."""
    carry_action_kinds(contract, deploy)
    if 'reference_binding' in contract:
        deploy['reference_binding'] = deepcopy(contract['reference_binding'])
    if 'hierarchy' in contract:
        # navigation_design.md §4.4 D2: the upper / lower chain, read by the page and the local review.
        from . import policy_hierarchy
        policy_hierarchy.validate(contract['hierarchy'])
        policy_hierarchy.check_upper_rows(contract['hierarchy'], deploy['obs_terms'])
        deploy['hierarchy'] = deepcopy(contract['hierarchy'])
    if 'policy_interface' not in contract:
        if _required(contract, deploy['obs_terms']):
            raise ValueError('policy_interface_missing')
        return
    for field in ('policy_interface', 'policy_interface_required', 'policy_interface_capabilities', 'model_provenance', 'joint_ids_map', 'pd_param', 'policy_interface_normalizers'):
        deploy[field] = deepcopy(contract[field])
    deploy['action_clip'] = deepcopy(contract['action']['clip'])
    deploy['action_type'] = contract['action'].get('type', 'joint_position')
    if not isinstance(policy, dict):
        raise ValueError('policy_artifact_missing')
    deploy['policy_artifact'] = {key: policy.get(key) for key in ('file', 'sha256', 'bytes')}
    validate_deploy(deploy)


def validate_deploy(deploy):
    """Check fields the player actually consumes before loading any weights."""
    rows = deploy['obs_terms']
    stored = _sealed(deploy, rows)
    if stored is None:
        return False
    validate_normalizer_proof(deploy.get('policy_interface_normalizers'),stored)
    validate_policy_artifact(deploy.get('policy_artifact'))
    actor = stored['actor']
    _observations(rows, actor['observations'], deploy['obs_dim'])
    reference_binding(actor['observations'], deploy.get('reference_binding'))
    action = actor['action']
    _equal(deploy['action_dim'], len(action['joint_sdk_names']), 'action.dim')
    for field in ('joint_sdk_names', 'joint_ids_map', 'default_joint_pos', 'effort_limit'):
        _equal(deploy.get(field), action[field], 'action.' + field)
    _action_drive(deploy.get('pd_param'), deploy['joint_sdk_names'], action,
                  deploy.get('action_type'), deploy.get('action_target_kind'))
    _equal(deploy.get('action_scale'), action['scale'], 'action.scale')
    _equal(deploy.get('action_clip'), action['clip'], 'action.clip')
    _equal(deploy.get('action_offset_default'), action['offset_mode'] == 'default_joint_pos', 'action.offset_mode')
    if 'action_offset_mode' in deploy:
        _equal(deploy['action_offset_mode'], action['offset_mode'], 'action.offset_mode')
    if deploy.get('action_offset') is not None:
        raise ValueError('policy_interface_consumer_mismatch: unsupported explicit action offset')
    if deploy.get('mujoco_joint_friction') is not None:
        raise ValueError('policy_interface_consumer_mismatch: unsupported joint friction override')
    for field in ('sim_dt', 'decimation'):
        _equal(deploy.get(field), actor['clock'][field], 'clock.' + field)
    frequency = deploy.get('control_frequency_hz')
    if (isinstance(frequency, bool) or not isinstance(frequency, (float, int)) or not math.isfinite(frequency)
            or not math.isclose(frequency * actor['clock']['step_dt'], 1, rel_tol=1e-12)):
        raise ValueError('policy_interface_consumer_mismatch: clock.control_frequency_hz')
    _equal(_recurrent(deploy.get('recurrent')), actor['recurrent'], 'recurrent')
    return True


def validate_policy_artifact(record, payload=None):
    """Validate the actual exported ONNX identity before opening a session."""
    if not isinstance(record, dict) or set(record) != {'file', 'sha256', 'bytes'}:
        raise ValueError('policy_artifact_invalid')
    path = record['file']
    if (not isinstance(path, str) or not path or path.startswith('/') or '\\' in path or ':' in path
            or any(part in ('', '.', '..') for part in path.split('/'))):
        raise ValueError('policy_artifact_path_invalid')
    if not isinstance(record['sha256'], str) or re.fullmatch('[a-f0-9]{64}', record['sha256']) is None:
        raise ValueError('policy_artifact_digest_invalid')
    if type(record['bytes']) is not int or record['bytes'] <= 0:
        raise ValueError('policy_artifact_size_invalid')
    if payload is not None:
        if len(payload) != record['bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
            raise ValueError('policy_artifact_mismatch')


def validate_yaml_observations(config, stored):
    """Verify the saved runtime configuration independently of the sidecar."""
    from .observation_semantics import TRAINING_WRAPPERS, observation_function, observation_runtime_reference
    from .isaac_lab.task_targets import constant_target_metadata
    for row in stored['actor']['observations']:
        raw = config[row['name']]
        if raw.get('modifiers') is not None:
            raise ValueError('policy_observation_modifiers_unsupported')
        _equal(list(raw['clip']) if raw.get('clip') is not None else None,row['clip'],'yaml.clip')
        scale = raw.get('scale')
        _equal(list(scale) if isinstance(scale,tuple) else (1 if scale is None else scale),row['scale'],'yaml.scale')
        _equal(raw.get('history_length') or 1,row['history_length'],'yaml.history')
        params = deepcopy(raw.get('params') or {})
        if row['source'] == 'constant':
            function = raw['func']
            if not isinstance(function, str) or not function.startswith('unitport_env_cfg:'):
                raise ValueError('yaml.constant.func requires the generated runtime module')
            measured = constant_target_metadata(function.removeprefix('unitport_env_cfg:'), params)
            for field in ('values', 'dim', 'unit', 'frame', 'encoding'):
                _equal(measured[field], row[field], 'yaml.constant.' + field)
            _equal(params,row.get('params') or {},'yaml.constant.params')
        elif row['name'] == 'velocity_command' and 'channels' in (row.get('params') or {}):
            from .observation_semantics import velocity_axes_semantic, VELOCITY_AXES_FUNCTION
            expected = velocity_axes_semantic(row['params']['channels'])
            for field in ('source', 'unit', 'frame', 'encoding'):
                _equal(row[field], expected[field], 'yaml.velocity_axes.' + field)
            _equal(raw['func'], 'unitport_env_cfg:' + VELOCITY_AXES_FUNCTION, 'yaml.func')
            _equal(params, expected['params'], 'yaml.params')
        elif str(row['source']).startswith('_unitport_task_'):
            # a Task row (target errors, Mimic / BeyondMimic references): the env cfg's own generated function
            _equal(raw['func'], 'unitport_env_cfg:' + row['source'], 'yaml.func')
            _equal(params, row.get('params') or {}, 'yaml.params')
        else:
            function = observation_function(row['name'])
            _equal(row['source'],'isaaclab.envs.mdp.'+function,'yaml.semantic.source')
            emitted = raw['func'].removeprefix('unitport_env_cfg:') if str(raw['func']).startswith('unitport_env_cfg:') else None
            if emitted in TRAINING_WRAPPERS:
                # a training-only wrapper (encoder bias) deploys as the function it wraps
                _equal(TRAINING_WRAPPERS[emitted],function,'yaml.func')
            else:
                _equal(raw['func'],observation_runtime_reference(row['name']),'yaml.func')
            asset = params.get('asset_cfg')
            if asset is not None:
                for key in ('joint_ids','fixed_tendon_ids','body_ids','object_collection_ids'):
                    if key in asset:
                        _equal(asset.pop(key),slice(None),'yaml.asset_cfg.'+key)
                for key in ('fixed_tendon_names','body_names','object_collection_names'):
                    if key in asset:
                        _equal(asset.pop(key),None,'yaml.asset_cfg.'+key)
            _equal(params,row.get('params') or {},'yaml.params')


def attach_export_proof(contract, export_meta):
    stored = contract.get('policy_interface')
    if stored is None:
        return
    if not isinstance(export_meta,dict):
        raise ValueError('policy_interface_export_proof_missing')
    abi.verify({key:stored[key] for key in ('schema','actor','training')},export_meta.get('policy_interface'),projection='actor',required=True)
    proof = export_meta.get('policy_interface_normalizers')
    validate_normalizer_proof(proof,stored)
    contract['policy_interface_normalizers'] = deepcopy(proof)


def validate_normalizer_proof(proof, stored):
    """The exported graph embeds exactly the actor normalizers the interface declares (none, or the folded one)."""
    expected = [row for row in stored['training']['normalizers'] if row['scope']=='actor']
    _equal(proof,{'layout':deepcopy(expected),'embedded':True},'export.normalizers')
