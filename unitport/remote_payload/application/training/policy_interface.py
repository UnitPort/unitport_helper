"""Pure policy ABI specification; production save/load wiring is a separate gate.

Callers supply measured compiler/manifest fields, including model and IRA hashes.
This module neither infers those fields nor trusts an authored legacy exemption.
Only this ABI normalizes numbers; historical document identities are untouched.
"""
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import math
import re

SCHEMA = 'unitport.policy_interface@1'
PROJECTIONS = ('actor', 'training')
CAPABILITIES = ('task_runtime_plan', 'task_ports', 'task_flow', 'constant_observations', 'reference_timeline',
                'pd_torque_estimate', 'base_heading', 'navigation_goal')
#: What an action column commands. ``joint_position``: every column is a joint angle. ``joint_target``: each
#: column states its own kind (``target_kind``), an angle or a joint speed (wheel_legged_design.md W7).
ACTION_TYPES = ('joint_position', 'joint_target')
TARGET_KINDS = ('position', 'velocity')


def _keys(value, required, optional=(), path='$'):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError(f'{path}: unknown or missing fields')


def _text(value, path):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{path}: expected nonempty string')


def _number(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{path}: expected finite number')


def _integer(value, path, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{path}: expected integer >= {minimum}')


def _vector(value, size, path):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f'{path}: expected {size} numbers')
    for element in value:
        _number(element, path)


def _scale(value, size, path):
    if isinstance(value, list):
        _vector(value, size, path)
    else:
        _number(value, path)


def _clip(value, path):
    if value is None:
        return
    _vector(value, 2, path)
    if value[0] > value[1]:
        raise ValueError(f'{path}: reversed clip bounds')


def _json(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            _text(key, path)
            _json(child, path + '.' + key)
    elif isinstance(value, list):
        for child in value:
            _json(child, path)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        _number(value, path)
    elif value is not None and not isinstance(value, (str, bool)):
        raise ValueError(f'{path}: expected JSON value')


def _observations(rows, path, joints=None):
    """``joints`` is the action's address list when its type is ``joint_target``: only then may a row state the
    joints it covers (``joints``), and each must be one the action drives."""
    if not isinstance(rows, list):
        raise ValueError(f'{path}: expected ordered array')
    names = set()
    for row in rows:
        _keys(row, ('name', 'source', 'dim', 'scale', 'clip', 'history_length', 'frame', 'encoding', 'unit'),
              ('values', 'params') if joints is None else ('values', 'params', 'joints'), path)
        if 'joints' in row:
            covered = row['joints']
            if (not isinstance(covered, list) or not covered or len(set(covered)) != len(covered)
                    or any(address not in joints for address in covered)):
                raise ValueError(f'{path}: joints must be distinct action addresses')
            if len(covered) != row['dim']:
                raise ValueError(f'{path}: joints must match dim')
        for field in ('name', 'source', 'encoding'):
            _text(row[field], path + '.' + field)
        if row['name'] in names:
            raise ValueError(f'{path}: duplicate observation name')
        names.add(row['name'])
        _integer(row['dim'], path + '.dim')
        _integer(row['history_length'], path + '.history_length')
        _scale(row['scale'], row['dim'], path + '.scale')
        _clip(row['clip'], path + '.clip')
        units = row['unit'] if isinstance(row['unit'], list) else [row['unit']]
        frames = row['frame'] if isinstance(row['frame'], list) else [row['frame']]
        if isinstance(row['unit'], list) and len(units) != row['dim'] or isinstance(row['frame'], list) and len(frames) != row['dim']:
            raise ValueError(f'{path}: component metadata must match dim')
        for unit in units:
            _text(unit, path + '.unit')
        if any(frame not in ('body', 'world', 'scalar', 'joint_space') for frame in frames):
            raise ValueError(f'{path}: unknown frame')
        if row['source'] == 'constant':
            if 'values' not in row:
                raise ValueError(f'{path}: constant values are required')
            _vector(row['values'], row['dim'], path + '.values')
        elif 'values' in row:
            raise ValueError(f'{path}: values require constant source')
        if 'params' in row:
            if not isinstance(row['params'], dict):
                raise ValueError(f'{path}: params must be an object')
            _json(row['params'], path + '.params')


def validate(interface):
    """Validate a caller-provided ABI projection without repairing or inferring it."""
    _keys(interface, ('schema', 'actor', 'training'))
    if interface['schema'] != SCHEMA:
        raise ValueError('Unknown policy interface schema')
    actor = interface['actor']
    _keys(actor, ('observations', 'action', 'model', 'clock', 'recurrent'), path='actor')
    action = actor['action']
    covered = action.get('joint_sdk_names') if isinstance(action, dict) and action.get('type') == 'joint_target' else None
    _observations(actor['observations'], 'actor.observations', covered)
    if not actor['observations']:
        raise ValueError('Actor observations must not be empty')
    if not isinstance(action, dict) or action.get('type') not in ACTION_TYPES:
        raise ValueError('policy_interface_action_unsupported: the action is neither joint_position nor joint_target')
    mixed = action['type'] == 'joint_target'
    _keys(action, ('type', 'joint_sdk_names', 'joint_ids_map', 'scale', 'clip', 'offset_mode', 'default_joint_pos', 'effort_limit', 'pd_param')
          + (('target_kind', 'omega_v') if mixed else ()), path='actor.action')
    names = action['joint_sdk_names']
    if not isinstance(names, list) or not names:
        raise ValueError('Action joints must be a nonempty ordered array')
    for name in names:
        _text(name, 'actor.action.joint_sdk_names')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate action joint')
    size = len(names)
    indexes = action['joint_ids_map']
    if not isinstance(indexes, list) or any(type(index) is not int for index in indexes) or sorted(indexes) != list(range(size)):
            raise ValueError('Action joint_ids_map must be a permutation of the controlled deploy order')
    _scale(action['scale'], size, 'actor.action.scale')
    if action['clip'] is not None:
        if not isinstance(action['clip'], list) or len(action['clip']) != size:
            raise ValueError('Action clip must contain bounds for every joint')
        for bounds in action['clip']:
            if bounds is None:
                raise ValueError('Action clip bounds cannot be null')
            _clip(bounds, 'actor.action.clip')
    if action['offset_mode'] not in ('default_joint_pos', 'zero'):
        raise ValueError('Unknown action offset_mode')
    for field in ('default_joint_pos', 'effort_limit'):
        _vector(action[field], size, 'actor.action.' + field)
    if any(limit <= 0 for limit in action['effort_limit']):
        raise ValueError('Action effort_limit must be positive')
    pd = action['pd_param']
    _keys(pd, ('omega_n', 'zeta'), path='actor.action.pd_param')
    if mixed:
        _joint_target(action, size)
    for field in ('omega_n', 'zeta'):
        values = pd[field]
        if mixed:
            # A velocity column has no position loop: its frequency and damping ratio are null.
            if not isinstance(values, list) or len(values) != size or any(
                    (value is None) != (kind == 'velocity') for value, kind in zip(values, action['target_kind'])):
                raise ValueError('actor.action.pd_param.' + field + ': null exactly on velocity columns')
            values = [value for value in values if value is not None]
            for value in values:
                _number(value, 'actor.action.pd_param.' + field)
        else:
            _vector(values, size, 'actor.action.pd_param.' + field)
        if any(value < 0 or field == 'omega_n' and value == 0 for value in values):
            raise ValueError('PD frequency must be positive and damping ratio nonnegative')
    model = actor['model']
    _keys(model, ('sha256', 'version', 'ira_sha256'), path='actor.model')
    for field in ('sha256', 'ira_sha256'):
        if not isinstance(model[field], str) or re.fullmatch('[a-f0-9]{64}', model[field]) is None:
            raise ValueError('Model and IRA identity require measured SHA256')
    if model['version'] is not None:
        _text(model['version'], 'actor.model.version')
    clock = actor['clock']
    _keys(clock, ('step_dt', 'sim_dt', 'decimation'), path='actor.clock')
    _integer(clock['decimation'], 'actor.clock.decimation')
    for field in ('step_dt', 'sim_dt'):
        _number(clock[field], 'actor.clock.' + field)
        if clock[field] <= 0:
            raise ValueError('Clock periods must be positive')
    if not math.isclose(clock['step_dt'], clock['sim_dt'] * clock['decimation'], rel_tol=1e-12, abs_tol=0):
        raise ValueError('Clock periods and decimation disagree')
    recurrent = actor['recurrent']
    if recurrent is not None:
        _keys(recurrent, ('type', 'num_layers', 'hidden_size'), path='actor.recurrent')
        if recurrent['type'] not in ('gru', 'lstm'):
            raise ValueError('Unknown recurrent type')
        for field in ('num_layers', 'hidden_size'):
            _integer(recurrent[field], 'actor.recurrent.' + field)
    training = interface['training']
    _keys(training, ('critic_observations', 'normalizers', 'amp_features'), path='training')
    _observations(training['critic_observations'], 'training.critic_observations', covered)
    _observations(training['amp_features'], 'training.amp_features', covered)
    if not isinstance(training['normalizers'], list):
        raise ValueError('Normalizers must be an ordered array')
    names = set()
    for row in training['normalizers']:
        _keys(row, ('name', 'shape', 'kind', 'scope'), path='training.normalizers')
        if row['scope'] not in ('actor', 'critic', 'amp'):
            raise ValueError('Unknown normalizer scope')
        for field in ('name', 'kind'):
            _text(row[field], 'training.normalizers.' + field)
        if row['name'] in names:
            raise ValueError('Duplicate normalizer name')
        names.add(row['name'])
        if not isinstance(row['shape'], list) or not row['shape']:
            raise ValueError('Normalizer shape must be a nonempty ordered array')
        for dimension in row['shape']:
            _integer(dimension, 'training.normalizers.shape')


def _joint_target(action, size):
    """The per-column facts of a ``joint_target`` action: a kind per column, at least one of them a speed."""
    kinds = action['target_kind']
    if not isinstance(kinds, list) or len(kinds) != size or any(kind not in TARGET_KINDS for kind in kinds):
        raise ValueError('actor.action.target_kind: one of position / velocity per action column')
    if 'velocity' not in kinds:
        raise ValueError('actor.action.target_kind: an all-position action is joint_position')
    if not isinstance(action['scale'], list):
        raise ValueError('actor.action.scale: a joint_target action is scaled per column')
    bandwidth = action['omega_v']
    if not isinstance(bandwidth, list) or len(bandwidth) != size:
        raise ValueError('actor.action.omega_v: one entry per action column')
    for value, kind, start in zip(bandwidth, kinds, action['default_joint_pos']):
        if kind == 'position':
            if value is not None:
                raise ValueError('actor.action.omega_v: null on position columns')
            continue
        _number(value, 'actor.action.omega_v')
        if value <= 0:
            raise ValueError('actor.action.omega_v: a velocity bandwidth must be positive')
        if start != 0:
            raise ValueError('actor.action.default_joint_pos: zero on velocity columns')


def _canonical(value):
    if isinstance(value, dict):
        return '{' + ','.join(json.dumps(key, ensure_ascii=True) + ':' + _canonical(value[key]) for key in sorted(value)) + '}'
    if isinstance(value, list):
        return '[' + ','.join(_canonical(child) for child in value) + ']'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        _number(value, '$')
        if value == 0:
            return '0'
        number = format(Decimal(str(value)), 'f')
        return number.rstrip('0').rstrip('.') if '.' in number else number
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def fingerprint(interface, projection):
    """Hash ordered semantics; actor compatibility excludes critic/AMP state."""
    validate(interface)
    if projection not in PROJECTIONS:
        raise ValueError('Unknown policy interface projection')
    payload = dict(schema=SCHEMA, actor=interface['actor'])
    payload['actor_normalizers'] = [row for row in interface['training']['normalizers'] if row['scope'] == 'actor']
    if projection == 'training':
        payload['training'] = interface['training']
    return hashlib.sha256(_canonical(payload).encode('ascii')).hexdigest()


def seal(interface):
    """Create an immutable-by-copy artifact with both derived projections."""
    return dict(deepcopy(interface), fingerprints={kind: fingerprint(interface, kind) for kind in PROJECTIONS})


def verify(expected, stored, *, projection, required):
    """Check before consuming weights; required comes from trusted capability.

    A missing legacy artifact is explicitly unverified, never a successful ABI
    match. An authored field cannot switch this gate off.
    """
    expected_digest = fingerprint(expected, projection)
    if type(required) is not bool:
        raise ValueError('required must be a trusted boolean capability')
    if stored is None:
        if required:
            raise ValueError('policy_interface_missing')
        return dict(verified=False, legacy=True, projection=projection)
    _keys(stored, ('schema', 'actor', 'training', 'fingerprints'))
    _keys(stored['fingerprints'], PROJECTIONS, path='fingerprints')
    interface = {key: stored[key] for key in ('schema', 'actor', 'training')}
    for kind in PROJECTIONS:
        observed = fingerprint(interface, kind)
        if stored['fingerprints'][kind] != observed:
            raise ValueError('policy_interface_digest_invalid: ' + kind)
    observed = stored['fingerprints'][projection]
    if observed != expected_digest:
        raise ValueError('policy_interface_mismatch: ' + projection)
    return dict(verified=True, legacy=False, projection=projection)


def source_fingerprint(version, source_files):
    """Preserve the existing training-USD source-set identity byte algorithm."""
    raw = [version, [(entry['path'], entry['sha256']) for entry in source_files]]
    return hashlib.sha256(json.dumps(raw, separators=(',', ':')).encode()).hexdigest()


def ira_execution_json(plan):
    """Keep Python integer/float spellings across browser transport as text."""
    if not isinstance(plan, dict) or not plan:
        raise ValueError('policy_model_ira_execution_missing')
    return json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False)


def ira_execution_fingerprint(plan):
    """Preserve the training asset's existing execution-graph identity bytes."""
    return hashlib.sha256(ira_execution_json(plan).encode()).hexdigest()


def _pd_rows(pd_param, addresses):
    _keys(pd_param, ('schema', 'by_address'))
    if pd_param['schema'] != 'unitport/ira_pd@1' or not isinstance(pd_param['by_address'], dict):
        raise ValueError('policy_pd_source_unverified')
    rows = []
    for address in addresses:
        row = pd_param['by_address'].get(address)
        # A velocity-driven joint's design input is its bandwidth alone; a position-driven joint's is the pair.
        if isinstance(row, dict) and 'omega_v' in row:
            _keys(row, ('omega_v',), ('group',))
            _number(row['omega_v'], 'pd.omega_v')
            if row['omega_v'] <= 0:
                raise ValueError('policy_pd_input_invalid')
        else:
            _keys(row, ('omega_n', 'zeta'), ('group',))
        if 'group' in row:
            _text(row['group'], 'pd.group')
        rows.append(row)
    return rows


def target_kinds_for_addresses(pd_param, addresses):
    """What each address is driven to, read off the shape of its design input: "position" or "velocity"."""
    return ['velocity' if 'omega_v' in row else 'position' for row in _pd_rows(pd_param, addresses)]


def omega_v_for_addresses(pd_param, addresses):
    """The velocity bandwidth per address (None on a position-driven one), or None when none is velocity-driven."""
    rows = _pd_rows(pd_param, addresses)
    if not any('omega_v' in row for row in rows):
        return None
    return [row.get('omega_v') for row in rows]


def pd_for_addresses(pd_param, addresses):
    """Project actual addressed design inputs, never inverse derived gains.

    A velocity-driven address has neither a frequency nor a damping ratio: both entries are None there."""
    result = {'omega_n': [], 'zeta': []}
    for row in _pd_rows(pd_param, addresses):
        if 'omega_v' in row:
            for key in result:
                result[key].append(None)
            continue
        for key in result:
            _number(row[key], 'pd.' + key)
            if row[key] < 0 or key == 'omega_n' and row[key] == 0:
                raise ValueError('policy_pd_input_invalid')
            result[key].append(row[key])
    return result


def validate_model_provenance(provenance):
    """Check a recorded source chain; this alone does not inspect player files."""
    _keys(provenance, ('schema', 'source_sku', 'source_format', 'source_path',
        'source_sha256', 'converter', 'artifact', 'resource_object', 'source_files',
        'fingerprint_version', 'ira_execution_sha256', 'source_root'))
    if provenance['schema'] != 'unitport.training-asset/v1':
        raise ValueError('policy_model_provenance_schema')
    for field in ('source_sku', 'source_format', 'source_path', 'converter', 'resource_object', 'fingerprint_version'):
        _text(provenance[field], field)
    def digest(value):
        return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None
    if not digest(provenance['source_sha256']):
        raise ValueError('policy_model_source_digest')
    artifact = provenance['artifact']
    _keys(artifact, ('object', 'name', 'sha256', 'bytes'))
    for field in ('object', 'name'):
        _text(artifact[field], 'artifact.' + field)
    if not digest(artifact['sha256']):
        raise ValueError('policy_model_artifact_digest')
    _integer(artifact['bytes'], 'artifact.bytes')
    files = provenance['source_files']
    if not isinstance(files, list) or not files:
        raise ValueError('policy_model_source_files_missing')
    def relative_parts(value, *, root=False):
        if root and value == '':
            return ()
        _text(value, 'source path')
        if value.startswith('/') or '\\' in value or ':' in value or any(part in ('', '.', '..') for part in value.split('/')):
            raise ValueError('policy_model_source_path')
        return tuple(value.split('/'))
    root_parts = relative_parts(provenance['source_root'], root=True)
    source_parts = relative_parts(provenance['source_path'])
    if source_parts[:len(root_parts)] != root_parts or len(source_parts) <= len(root_parts):
        raise ValueError('policy_model_source_root_mismatch')
    paths = set()
    for entry in files:
        _keys(entry, ('path', 'sha256', 'bytes'))
        path = entry['path']
        _text(path, 'source_files.path')
        relative_parts(path)
        if path in paths:
            raise ValueError('policy_model_source_path')
        paths.add(path)
        if not digest(entry['sha256']):
            raise ValueError('policy_model_source_file_digest')
        _integer(entry['bytes'], 'source_files.bytes', minimum=0)
    if '/'.join(source_parts[len(root_parts):]) not in paths:
        raise ValueError('policy_model_source_entry_missing')
    observed = source_fingerprint(provenance['fingerprint_version'], files)
    if observed != provenance['source_sha256']:
        raise ValueError('policy_model_source_chain_invalid')
    ira = provenance['ira_execution_sha256']
    if ira is not None and (not digest(ira) or ':ira:' + ira + ':' not in provenance['fingerprint_version']):
        raise ValueError('policy_model_ira_chain_invalid')
    return deepcopy(provenance)


def verify_model_provenance(provenance, *, source_files, ira_execution_sha256):
    """Compare recorded provenance with independently measured current sources."""
    validate_model_provenance(provenance)
    if ira_execution_sha256 is None or ira_execution_sha256 != provenance['ira_execution_sha256']:
        raise ValueError('policy_model_ira_mismatch')
    if not isinstance(source_files, list):
        raise ValueError('policy_model_source_unverified')
    expected = {row['path']: row for row in provenance['source_files']}
    measured = {}
    for row in source_files:
        _keys(row, ('path', 'sha256', 'bytes'))
        if row['path'] in measured:
            raise ValueError('policy_model_source_duplicate')
        measured[row['path']] = row
    if measured != expected:
        raise ValueError('policy_model_source_mismatch')
    return dict(sha256=provenance['source_sha256'], version=None, ira_sha256=ira_execution_sha256)
