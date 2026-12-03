"""Post-training evaluation on the existing environment, preserving its randomization."""
from __future__ import annotations
import json
import base64
import math
import operator
import os
import random
import re
import time
from pathlib import Path
from types import MethodType

OPS = {'<': operator.lt, '<=': operator.le, '>': operator.gt, '>=': operator.ge}


class MetricUnavailable(ValueError):
    """The live environment cannot provide this metric's declared inputs."""


def command_axes(point):
    """Canonical z and the frozen legacy yaw spelling share one physical axis."""
    axes = [('lin_vel_x', 0), ('lin_vel_y', 1)]
    keys = set(point.get('physical', {})) | set(point.get('scales', {}))
    if 'ang_vel_z' in keys and 'ang_vel_yaw' in keys:
        for field in ('physical', 'scales'):
            values = point.get(field, {})
            if values.get('ang_vel_z') != values.get('ang_vel_yaw'):
                raise ValueError('Conflicting canonical and legacy yaw commands')
    axes.append(('ang_vel_z' if 'ang_vel_z' in keys else 'ang_vel_yaw', 2))
    return axes


def ground_is_known(terrain):
    """Read the active importer and its compiler-proven collision contract."""
    cfg = getattr(terrain, 'cfg', None)
    kind = getattr(cfg, 'terrain_type', None)
    if kind == 'plane':
        return True
    if kind != 'generator':
        return False
    method = getattr(terrain, 'import_mesh', None)
    function = getattr(method, '__func__', None)
    source = getattr(function, '__globals__', {})
    return source.get('UNITPORT_FLAT_GROUND_COLLIDER') == 'plane' and source.get('UNITPORT_BOUNDARY_MODE') == 'periodic'


def torch_view(value):
    """Use the installed Newton ProxyArray's explicit Torch view before tensor operations."""
    import torch
    tensor = value if isinstance(value, torch.Tensor) else getattr(value, 'torch', None)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError('Simulator data has no supported Torch tensor view')
    return tensor


def _tilt(ctx):
    torch, data = ctx['torch'], ctx['data']
    return torch.acos(torch.clamp(-torch_view(data.projected_gravity_b)[:, 2], -1.0, 1.0))


def _heading_error(ctx):
    torch, velocity = ctx['torch'], ctx['velocity']
    if velocity is None or not hasattr(velocity, '_heading_target'):
        raise MetricUnavailable('The live command does not expose a heading target.')
    error = (torch_view(velocity._heading_target) - torch_view(ctx['data'].heading_w)) % (2.0 * torch.pi)
    return torch.abs(error - 2.0 * torch.pi * (error > torch.pi))


def _base_height_error(ctx):
    if not ctx['ground_known'] or ctx['target_height'] is None:
        raise MetricUnavailable('A measured stand height and known ground elevation are required.')
    return ctx['torch'].abs(torch_view(ctx['data'].root_pos_w)[:, 2] - torch_view(ctx['raw'].scene.env_origins)[:, 2] - float(ctx['target_height']))


def _command_error(ctx):
    torch, data = ctx['torch'], ctx['data']
    linear, angular = torch_view(data.root_lin_vel_b), torch_view(data.root_ang_vel_b)
    actual = torch.stack((linear[:, 0], linear[:, 1], angular[:, 2]), dim=1)
    errors = torch.zeros_like(ctx['fixed'])
    for index, point in enumerate(ctx['batch']):
        for domain, axis in command_axes(point):
            if domain in point['scales']:
                scale = point['scales'][domain]
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError('Command error requires positive finite physical scales')
                mask = ctx['groups'] == index
                errors[mask, axis] = (ctx['fixed'][mask, axis] - actual[mask, axis]) / scale
    return torch.linalg.vector_norm(errors, dim=1)


def _yaw_frame_velocity(ctx):
    """(vx, vy, yaw rate) in the base yaw-aligned frame: pitch and roll removed (new_task_design.md §6.2.1)."""
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    torch, data = ctx['torch'], ctx['data']
    linear = quat_apply_inverse(yaw_quat(torch_view(data.root_quat_w)), torch_view(data.root_lin_vel_w)[:, :3])
    return torch.stack((linear[:, 0], linear[:, 1], torch_view(data.root_ang_vel_w)[:, 2]), dim=1)


def _axis_error(ctx, axis):
    """|command - measured| on one axis; an unchecked axis is commanded 0, so this measures its drift."""
    velocity = ctx['velocity']
    command = torch_view(velocity._command) if velocity is not None and hasattr(velocity, '_command') else ctx['fixed']
    return ctx['torch'].abs(command[:, axis] - _yaw_frame_velocity(ctx)[:, axis])


def _body_position_error(ctx):
    declaration = ctx['plan'].get('metric_sources', {}).get(ctx['item'], {}).get('body_pos_error')
    if not declaration or declaration.get('frame') != 'world':
        raise MetricUnavailable('A live world-frame body reference is required.')
    name, bodies = declaration.get('term'), declaration.get('bodies')
    if name not in ctx['raw'].command_manager.active_terms or not bodies:
        raise MetricUnavailable('The declared body reference command or body selection is unavailable.')
    reference = ctx['raw'].command_manager.get_term(name)
    robot = ctx['robot']
    if not hasattr(reference, 'body_names') or not hasattr(reference, 'body_pos_w') or not hasattr(robot.data, 'body_pos_w'):
        raise MetricUnavailable('The live reference does not expose named world-frame body positions.')
    if any(body not in reference.body_names or body not in robot.body_names for body in bodies):
        raise MetricUnavailable('A selected body is missing from the robot or reference.')
    reference_positions, robot_positions = torch_view(reference.body_pos_w), torch_view(robot.data.body_pos_w)
    if any(value.ndim != 3 or value.shape[-1] != 3 for value in (reference_positions, robot_positions)):
        raise MetricUnavailable('Body reference positions require N by body by xyz tensors.')
    if len(set(reference.body_names)) != len(reference.body_names) or len(set(robot.body_names)) != len(robot.body_names):
        raise MetricUnavailable('Body names must identify distinct measured bodies.')
    target = reference_positions[:, [reference.body_names.index(body) for body in bodies], :]
    actual = robot_positions[:, [robot.body_names.index(body) for body in bodies], :]
    if target.shape != actual.shape or target.ndim != 3 or target.shape[-1] != 3:
        raise MetricUnavailable('Body reference shape does not match the measured robot bodies.')
    return ctx['torch'].linalg.vector_norm(target - actual, dim=-1).mean(dim=1)


def _xy_drift(ctx):
    return ctx['torch'].linalg.vector_norm(torch_view(ctx['data'].root_pos_w)[:, :2] - ctx['initial_xy'], dim=1)


def _fall_rate(ctx):
    return ctx['first_failure'].float()


def _survival(ctx):
    return ctx['survival']


def _settle_time(ctx):
    return ctx['settled']


def _task_target_error(ctx, target_id):
    from application.training.isaac_lab.task_targets import target_errors, validate_targets
    row = ctx['plan'].get('task_runtime_plan', {}).get('items', {}).get(ctx['item'])
    if row is None:
        raise MetricUnavailable('The frozen Task runtime target is unavailable.')
    targets = row['targets']
    validate_targets(targets)
    ids = [target['id'] for target in targets]
    if target_id not in ids:
        raise MetricUnavailable('The requested physical target is not declared by the Task.')
    terms = [term for term in row['runtime_terms'] if 'ground_z' in term.get('params', {})]
    if not terms:
        raise MetricUnavailable('The Task has no measured ground reference.')
    params = terms[0]['params']
    if any(term['params']['ground_z'] != params['ground_z'] or term['params'].get('asset_name') != params.get('asset_name') for term in terms):
        raise ValueError('Task runtime terms disagree on the measurement reference')
    asset = ctx['raw'].scene[params['asset_name']]
    errors = target_errors(asset, targets, params['ground_z'], ctx['raw'].scene.env_origins)
    return ctx['torch'].abs(errors[:, ids.index(target_id)])


def validate_disturbances(plan):
    events, recovery = plan.get('disturbances'), plan.get('recovery')
    if not isinstance(events, list) or not events or not isinstance(recovery, dict):
        raise ValueError('Disturbance evaluation requires explicit events and recovery criteria')
    for name in ('tilt_max_rad', 'speed_max_m_s', 'hold_s'):
        value = recovery.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Recovery criteria must be positive finite authored values: ' + name)
    previous = -1
    for event in events:
        at = event.get('at_s')
        delta = event.get('delta_velocity_w', {})
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at) or at < 0 or at <= previous:
            raise ValueError('Disturbance event times must be finite, nonnegative and strictly increasing')
        if set(delta) != {'x', 'y', 'z'} or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in delta.values()) or not any(delta.values()):
            raise ValueError('Disturbance requires a nonzero finite world COM velocity change')
        if any(at + recovery['hold_s'] >= point['hold_s'] for point in plan['command_points']):
            raise ValueError('Disturbance event leaves no recovery measurement interval')
        previous = at


def apply_disturbance(robot, event, env_ids):
    """Add world COM linear velocity before stepping; preserve all angular axes."""
    import torch
    from application.training.isaac_lab import il_compat
    writable = hasattr(robot, 'write_root_com_velocity_to_sim_index') or hasattr(robot, 'write_root_com_velocity_to_sim')
    if not hasattr(robot.data, 'root_com_vel_w') or not writable:
        raise ValueError('The simulator has no verified world COM velocity write interface')
    current = torch_view(robot.data.root_com_vel_w)
    if current.ndim != 2 or current.shape[1] != 6 or not torch.isfinite(current[env_ids]).all():
        raise ValueError('The live world COM velocity buffer is invalid')
    velocity = current[env_ids].clone()
    delta = event['delta_velocity_w']
    velocity[:, :3] += torch.tensor([delta[a] for a in 'xyz'], device=velocity.device, dtype=velocity.dtype)
    il_compat.write_root_com_velocity(robot, velocity, env_ids=env_ids)


DEFAULT_WINDOW_S = 1.0
TASK_TARGET_METRICS = {'base_height_err': 'task_height_error', 'base_roll_err': 'task_roll_error', 'base_pitch_err': 'task_pitch_error', 'joint_err': 'joint_error',
                       'recover_tilt': 'tilt', 'recover_height': 'recover_height_error', 'recover_pose': 'recover_pose_error',
                       'recover_done': 'recovery_rate',
                       'mimic_joint_pos': 'mimic_joint_pose_error', 'mimic_joint_vel': 'mimic_joint_velocity_error',
                       'mimic_root_pose': 'mimic_root_pose_error', 'mimic_root_vel': 'mimic_root_velocity_error',
                       'mimic_key_pos': 'mimic_key_body_error', 'mimic_done': 'completion_rate',
                       'tracking_joint_pos': 'tracking_joint_pos_error', 'tracking_anchor_pos': 'tracking_anchor_pos_error',
                       'tracking_anchor_ori': 'tracking_anchor_ori_error', 'tracking_body_pos': 'tracking_body_pos_error',
                       'tracking_body_ori': 'tracking_body_ori_error', 'tracking_body_lin_vel': 'tracking_body_lin_vel_error',
                       'tracking_body_ang_vel': 'tracking_body_ang_vel_error', 'tracking_joint_vel': 'tracking_joint_vel_error',
                       'react_progress': 'react_progress', 'react_heading': 'react_heading',
                       'react_collision': 'collision_rate', 'react_clearance': 'min_clearance',
                       'nav_progress': 'path_efficiency', 'nav_reach': 'time_to_goal', 'nav_collision': 'collision_rate'}
#: Targets an item's own criteria already judge (Navigation's success_rate: arrival, hold, heading, follow), so they have
#: no separate diagnostic row.
JUDGED_BY_CRITERIA = frozenset({'nav_hold', 'nav_heading', 'nav_follow'})


def task_diagnostics(runtime):
    rows = []
    if not runtime:
        return rows
    for iid in runtime['order']:
        item = runtime['items'][iid]
        if not item['mask']['enabled']:
            continue
        for target in item['targets']:
            if target['id'] in JUDGED_BY_CRITERIA:
                continue
            metric = TASK_TARGET_METRICS.get(target['id'])
            if metric is None:
                raise ValueError('Task target has no registered independent diagnostic: ' + target['id'])
            rows.append(dict(item=iid, metric=metric, target=target['id'], aggregate='mean', window_s=DEFAULT_WINDOW_S))
    return rows


def validate_task_diagnostics(plan):
    expected = task_diagnostics(plan.get('task_runtime_plan'))
    if plan.get('diagnostics', []) != expected:
        raise ValueError('Evaluation diagnostics do not cover the frozen runtime targets')
    if expected and plan['digest'] != diagnostic_plan_digest(plan):
        raise ValueError('Evaluation runtime measurement declaration digest differs')
    for row in expected:
        definition = metric_definition(plan, row['metric'])
        target = next(t for t in plan['task_runtime_plan']['items'][row['item']]['targets'] if t['id'] == row['target'])
        if definition is None or (definition[0], definition[3]) != (target['unit'], target['frame']):
            raise ValueError('Task diagnostic implementation differs from its physical target')


def diagnostic_plan_digest(plan):
    import hashlib
    encoded = json.dumps({key: plan[key] for key in ('criteria', 'diagnostics', 'task_runtime_plan', 'metric_definitions')},
                         sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _recovery(name, *args):
    def read(ctx):
        from application.training.isaac_lab import task_recovery
        if getattr(ctx['raw'], '_unitport_recovery', None) is None:
            raise MetricUnavailable('The run has no Recovery start event.')
        return getattr(task_recovery, name)(ctx['raw'], *[ctx[arg] for arg in args])
    return read


def _mimic(name):
    def read(ctx):
        from application.training.isaac_lab import task_mimic
        if getattr(ctx['raw'], '_unitport_mimic', None) is None:
            raise MetricUnavailable('The run has no Mimic start event.')
        return getattr(task_mimic, name)(ctx['raw'])
    return read


def _tracking(name):
    def read(ctx):
        from application.training.isaac_lab import task_tracking
        if getattr(ctx['raw'], '_unitport_tracking', None) is None:
            raise MetricUnavailable('The run has no BeyondMimic start event.')
        return getattr(task_tracking, name)(ctx['raw'])
    return read


def _react_spec(ctx):
    item = ctx['plan'].get('task_runtime_plan', {}).get('items', {}).get(ctx['item'])
    term = next((t for t in (item or {}).get('runtime_terms', []) if t.get('key') == 'task_react_command'), None)
    if term is None or getattr(ctx['raw'], '_up_react_cmd', None) is None:
        raise MetricUnavailable('The run has no Reaction command.')
    return term['params']['spec']


def _react_call(name):
    """A Reaction runtime measurement (task_react), per env, as a float."""
    def read(ctx):
        from application.training.isaac_lab import task_react
        return getattr(task_react, name)(ctx['raw'], _react_spec(ctx)).float()
    return read


def _clearance(ctx):
    from application.training.isaac_lab import task_react
    if getattr(ctx['raw'], '_up_obs_active', None) is None and task_react._scene_walls(ctx['raw']) is None:
        raise MetricUnavailable('The run has no obstacle pool and no scene walls.')
    return task_react.obstacle_clearance(ctx['raw']).float()


#: The termination each item type's collision_rate counts (Reaction, Navigation).
COLLISION_TERMS = ('task_react_collision', 'task_nav_collision')


def _nav(field):
    """Episode: a Navigation record (task_navigate.episode_record) of the window's first episode, per env."""
    def read(ctx):
        from application.training.isaac_lab import task_navigate
        record = task_navigate.episode_record(ctx['raw'])
        if record is None:
            raise MetricUnavailable('The run has no Navigation goal.')
        return record[field].float()
    return read


def _collision_rate(ctx):
    """Episode: the measured window ended on a collision termination (Navigation: its first episode's record)."""
    item_id = ctx['item']
    item = ctx['plan'].get('task_runtime_plan', {}).get('items', {}).get(item_id) or {}
    from application.training.isaac_lab.task_targets import task_term_names
    term_names = task_term_names(ctx['plan'].get('task_runtime_plan')) if item else {}
    names = [term_names[(item_id, index)] for index, term in enumerate(item.get('runtime_terms', []))
             if term.get('kind') == 'termination' and term.get('key') in COLLISION_TERMS
             and (item_id, index) in term_names]
    if not names:
        raise MetricUnavailable('The item has no collision termination.')
    if any(term.get('key') == 'task_nav_collision' for term in item.get('runtime_terms', [])):
        return _nav('collided')(ctx)  # the window's first episode, as success_rate counts it
    hit = None
    for name in names:
        if name not in ctx['fail_by_term']:
            raise MetricUnavailable('The collision termination is not active in this run.')
        hit = ctx['fail_by_term'][name] if hit is None else hit | ctx['fail_by_term'][name]
    return hit.float()


def _react_along(ctx):
    """Per step: metres travelled from the episode's spawn along its commanded direction (task_react.along)."""
    _react_spec(ctx)
    from application.training.isaac_lab import task_react
    return task_react.along(ctx['raw'])


def _react_stop_flags(ctx):
    """Per step: (N, 3) halted-in-band, obstacle-in-braking-zone, metres along (task_react.stop_flags)."""
    from application.training.isaac_lab import task_react
    return task_react.stop_flags(ctx['raw'], _react_spec(ctx))


def _stop_rate(ctx):
    """Episode (P0-D6): a policy told to stop came to a halt inside the stop band and ended no window on a failure.

    An episode in which an obstacle entered the braking zone counts only if the robot halted inside the band at some
    live step; one that never met an obstacle in the cone counts if it travelled cross_m (it had nothing to stop for,
    so it has to get somewhere). A collision ends the episode on a termination, so it never counts. A blinded policy
    that freezes fails every episode without an obstacle close ahead; one that walks on collides.
    """
    spec = _react_spec(ctx)
    peak = ctx['peak']
    met = peak[:, 1] >= 1.0
    passed = (met & (peak[:, 0] >= 1.0)) | (~met & (peak[:, 2] >= float(spec.get('cross_m', 2.0))))
    return (passed & ~ctx['first_failure']).float()


def _crossing_rate(ctx):
    """Episode: survived the window having travelled at least cross_m along the commanded direction at some step.

    Read from the running peak (EPISODE_PEAKS), never from the final state: an episode that survives the window
    times out on its last step and Isaac Lab resets it inside that same step, so the final position is a new spawn.
    """
    spec = _react_spec(ctx)
    return ((ctx['peak'] >= float(spec.get('cross_m', 2.0))) & ~ctx['first_failure']).float()


def _unwrapped_xy(raw):
    """Robot base xy in continuous ground coordinates: a periodic terrain's rebase is added back (UnitPortBoundaryEnv)."""
    position = getattr(raw, 'unitport_unwrapped_root_position', None)
    if position is not None:
        return torch_view(position())[:, :2]
    return torch_view(raw.scene['robot'].data.root_pos_w)[:, :2]


def _spawn_distance(ctx):
    """Per step: metres from the episode's spawn in the ground plane, across periodic-terrain rebases."""
    return ctx['torch'].linalg.vector_norm(_unwrapped_xy(ctx['raw']) - ctx['initial_xy'], dim=1)


def _terrain_level(ctx):
    """Episode (S5 Terrain Scanner; LDR-D14 main metric): the episode keeps its terrain level.

    The stock velocity curriculum (terrain_levels_vel) demotes an env that covered less than half its commanded
    distance; the evaluation holds every env at the level training left it on, so the per-episode measurement is
    that rule's verdict: survived the window and the farthest distance from the spawn (running peak, unwrapped)
    reached half of |command xy| x window. A zero command asks only for survival.
    """
    if ctx.get('velocity') is None:
        raise MetricUnavailable('The run has no base velocity command.')
    commanded = ctx['torch'].linalg.vector_norm(ctx['fixed'][:, :2], dim=1) * ctx['window_s']
    return ((ctx['peak'] >= 0.5 * commanded) & ~ctx['first_failure']).float()


def _joint_target_error(ctx):
    from application.training.isaac_lab.task_joint_targets import joint_target_l1
    item = ctx['plan'].get('task_runtime_plan', {}).get('items', {}).get(ctx['item'])
    if item is None or not item.get('bindings', {}).get('joints'):
        raise MetricUnavailable('The frozen joint target binding is unavailable.')
    terms = [term for term in item['runtime_terms'] if 'joint_targets' in term.get('params', {})]
    if not terms or any(term['params']['joint_targets'] != item['bindings']['joints'] for term in terms):
        raise ValueError('Task runtime terms disagree on the physical joint targets')
    return joint_target_l1(ctx['raw'].scene['robot'], item['bindings']['joints'])


METRICS = {
    'cmd_tracking_error': ('1', 'step', _command_error, 'body'),
    'cmd_error_lin_vel_x': ('m/s', 'step', lambda ctx: _axis_error(ctx, 0), 'base_yaw'),
    'cmd_error_lin_vel_y': ('m/s', 'step', lambda ctx: _axis_error(ctx, 1), 'base_yaw'),
    'cmd_error_yaw': ('rad/s', 'step', lambda ctx: _axis_error(ctx, 2), 'base_yaw'),
    'heading_error': ('rad', 'step', _heading_error, 'world'),
    'tilt': ('rad', 'step', _tilt, 'body'),
    'base_height_error': ('m', 'step', _base_height_error, 'body'),
    'body_pos_error': ('m', 'step', _body_position_error, 'world'),
    'xy_drift': ('m', 'step', _xy_drift, 'world'),
    'fall_rate': ('1', 'episode', _fall_rate, 'scalar'),
    'survival_s': ('s', 'episode', _survival, 'scalar'),
    'settle_time': ('s', 'episode', _settle_time, 'scalar'),
    'task_height_error': ('m', 'step', lambda ctx: _task_target_error(ctx, 'base_height_err'), 'world'),
    'task_roll_error': ('rad', 'step', lambda ctx: _task_target_error(ctx, 'base_roll_err'), 'world'),
    'task_pitch_error': ('rad', 'step', lambda ctx: _task_target_error(ctx, 'base_pitch_err'), 'world'),
    'joint_error': ('rad', 'step', _joint_target_error, 'joint_space'),
    'recovery_rate': ('1', 'episode', _recovery('recovery_rate'), 'scalar'),
    'time_to_recover': ('s', 'episode', _recovery('time_to_recover', 'window_s'), 'scalar'),
    'second_failure_rate': ('1', 'episode', _recovery('second_failure_rate'), 'scalar'),
    'recover_height_error': ('m', 'step', _recovery('height_error'), 'world'),
    'recover_pose_error': ('rad', 'step', _recovery('pose_error'), 'joint_space'),
    'completion_rate': ('1', 'episode', _mimic('completion_rate'), 'scalar'),
    'mimic_joint_pose_error': ('rad', 'step', _mimic('joint_pos_error'), 'joint_space'),
    'mimic_joint_velocity_error': ('rad/s', 'step', _mimic('joint_vel_error'), 'joint_space'),
    'mimic_root_pose_error': ('m', 'step', _mimic('root_pos_error'), 'world'),
    'mimic_root_velocity_error': ('m/s', 'step', _mimic('root_vel_error'), 'world'),
    'mimic_key_body_error': ('m', 'step', _mimic('key_body_error'), 'body'),
    # BeyondMimic (choreography_design.md §4.3); its fall rate is the shared fall_rate.
    'tracking_joint_pos_error': ('rad', 'step', _tracking('joint_pos_error'), 'joint_space'),
    'tracking_anchor_pos_error': ('m', 'step', _tracking('anchor_pos_error'), 'world'),
    'tracking_anchor_ori_error': ('rad', 'step', _tracking('anchor_ori_error'), 'world'),
    'tracking_body_pos_error': ('m', 'step', _tracking('body_pos_error'), 'body'),
    'tracking_body_ori_error': ('rad', 'step', _tracking('body_ori_error'), 'body'),
    'tracking_body_lin_vel_error': ('m/s', 'step', _tracking('body_lin_vel_error'), 'world'),
    'tracking_body_ang_vel_error': ('rad/s', 'step', _tracking('body_ang_vel_error'), 'world'),
    'tracking_joint_vel_error': ('rad/s', 'step', _tracking('joint_vel_error'), 'joint_space'),
    # Reaction (new_task_design.md §R.13; sensors_design.md LDR-D14).
    'react_progress': ('1', 'step', _react_call('progress'), 'body'),
    'react_heading': ('1', 'step', _react_call('heading'), 'body'),
    'collision_rate': ('1', 'episode', _collision_rate, 'scalar'),
    'crossing_rate': ('1', 'episode', _crossing_rate, 'scalar'),
    'stop_rate': ('1', 'episode', _stop_rate, 'scalar'),
    'min_clearance': ('m', 'step', _clearance, 'world'),
    # Navigation (navigation_design.md §2.5): the window's first episode per env.
    'success_rate': ('1', 'episode', _nav('success'), 'scalar'),
    'time_to_goal': ('s', 'episode', _nav('time_to_goal'), 'scalar'),
    'path_efficiency': ('1', 'episode', _nav('path_efficiency'), 'scalar'),
    # Steering Terrain Scanner (new_task_design.md §R.13 S5).
    'terrain_level': ('1', 'episode', _terrain_level, 'scalar'),
}
UNITS = {key: definition[0] for key, definition in METRICS.items()}
LEGACY_UNITS = dict(UNITS, cmd_tracking_error='normalized', fall_rate='ratio')
LEGACY_METRICS = frozenset(('cmd_tracking_error', 'heading_error', 'tilt', 'base_height_error', 'body_pos_error', 'fall_rate', 'survival_s'))


#: An episode metric that needs a running maximum of a per-step value over the live part of the window.
EPISODE_PEAKS = {'crossing_rate': _react_along, 'stop_rate': _react_stop_flags, 'terrain_level': _spawn_distance}
#: Columns of a peak whose per-step value is (N, k); a metric absent here is (N,).
EPISODE_PEAK_CHANNELS = {'stop_rate': 3}


def metric_definition(plan, metric):
    """New plans pin vocabulary metadata; historical plans keep their frozen keys."""
    definitions = plan.get('metric_definitions')
    if definitions is None:
        if metric not in LEGACY_METRICS:
            raise ValueError('A new evaluation metric requires a frozen definition: ' + metric)
        implementation = METRICS.get(metric)
        return implementation
    declaration = definitions.get(metric)
    if declaration is None:
        raise ValueError('Evaluation metric definition is missing: ' + metric)
    implementation = METRICS.get(declaration['computed_by'])
    if implementation is None:
        return None
    if declaration['unit'] != implementation[0] or declaration['frame'] != implementation[3]:
        raise ValueError('Evaluation metric unit/frame does not match its implementation: ' + metric)
    return implementation


def report_run_id(log_dir: str | Path) -> str:
    run_id = os.environ['UNITPORT_RUN_ID'] if 'UNITPORT_RUN_ID' in os.environ else Path(log_dir).name
    if not isinstance(run_id, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', run_id) is None:
        raise ValueError('Evaluation requires a valid controlled run identity')
    return run_id

def aggregate(values: list[float], mode: str) -> float:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError('Evaluation aggregation requires finite measured samples')
    if mode in ('mean', 'rate'):
        return sum(values) / len(values)
    if mode == 'max':
        return max(values)
    if mode == 'min':
        return min(values)
    if mode == 'final':
        return values[-1]
    raise ValueError(f'Unknown evaluation aggregate: {mode}')


def evaluation_doc_digest(plan: dict) -> str:
    digest = plan.get('doc_digest')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise ValueError('Evaluation requires the frozen document identity')
    return digest


def pipeline_owners(plan: dict) -> dict:
    """{item: {'member', 'method'}} of a composite Training Pipeline (training_pipeline_design.md §4.6, A7); {} for a
    one-method plan. Every judged item must be bound to a listed member: a verdict is reported per item, under the
    method that trained it, and an item no member trained has no such method."""
    pipe = plan.get('pipeline')
    if pipe is None:
        return {}
    if not isinstance(pipe, dict) or pipe.get('mode') != 'composite':
        raise ValueError('Evaluation pipeline record must be a composite pipeline')
    members = {row.get('inst'): row for row in pipe.get('members') or [] if isinstance(row, dict)}
    bindings = pipe.get('bindings') or {}
    out = {}
    for item in dict.fromkeys(criterion['item'] for criterion in plan['criteria']):
        row = members.get(bindings.get(item))
        if row is None:
            raise ValueError('Evaluation item ' + json.dumps(item) + ' is not bound to a listed pipeline member')
        out[item] = {'member': row['inst'], 'method': row['method']}
    return out


#: A runtime-term parameter stored once in the plan's ``shared_params`` table: ``{SHARED_REF: <key>}`` in its place.
SHARED_REF = '$shared'
#: Parameters shorter than this (canonical JSON characters) stay inline: a reference would not be smaller.
SHARED_MIN = 64


def _runtime_params(plan):
    runtime = plan.get('task_runtime_plan')
    items = runtime.get('items') if isinstance(runtime, dict) else None
    for item in (items.values() if isinstance(items, dict) else ()):
        for term in ((item.get('runtime_terms') or []) if isinstance(item, dict) else []):
            params = term.get('params') if isinstance(term, dict) else None
            if isinstance(params, dict):
                yield params


def compact_shared_params(plan):
    """The plan as it travels on the command line: every large runtime-term parameter (a Mimic spec repeated in each
    of its terms) stored once in ``shared_params`` and referenced by key. :func:`expand_shared_params` inverts it,
    so the digests are those of the expanded plan. A plan without a runtime plan is returned unchanged."""
    import copy
    import hashlib
    out = copy.deepcopy(plan)
    table = {}
    for params in _runtime_params(out):
        for key, value in params.items():
            if isinstance(value, dict) and SHARED_REF in value:
                raise ValueError('A runtime parameter uses the reserved key ' + SHARED_REF)
            if not isinstance(value, (dict, list)):
                continue
            text = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            if len(text) < SHARED_MIN:
                continue
            ref = hashlib.sha256(text.encode()).hexdigest()[:16]
            if ref in table and table[ref] != value:
                raise ValueError('Two runtime parameters share a reference key')
            table[ref] = value
            params[key] = {SHARED_REF: ref}
    if table:
        out['shared_params'] = table
    return out


def expand_shared_params(plan):
    """Put every ``shared_params`` entry back into the runtime terms that reference it and drop the table. A plan
    written before the table existed (every parameter inline) is read unchanged."""
    import copy
    table = plan.pop('shared_params', None)
    if table is not None and not (isinstance(table, dict) and all(isinstance(v, (dict, list)) for v in table.values())):
        raise ValueError('Evaluation shared parameters must map keys to objects or lists')
    for params in _runtime_params(plan):
        for key, value in params.items():
            if isinstance(value, dict) and SHARED_REF in value:
                ref = value[SHARED_REF]
                if set(value) != {SHARED_REF} or table is None or not isinstance(ref, str) or ref not in table:
                    raise ValueError('Evaluation runtime parameter references an unknown shared entry')
                params[key] = copy.deepcopy(table[ref])
    return plan


def parse_eval_plan(encoded: str) -> dict:
    plan = json.loads(base64.b64decode(encoded, validate=True))
    if not isinstance(plan, dict):
        raise ValueError('Evaluation plan must be an object')
    expand_shared_params(plan)
    evaluation_doc_digest(plan)
    validate_task_diagnostics(plan)
    pipeline_owners(plan)
    return plan

def make_report(plan: dict, samples: dict, unavailable: dict, *, run_id: str,
                checkpoint_iteration: int, seconds: float, scenario: dict, censored: set) -> dict:
    doc_digest = evaluation_doc_digest(plan)
    validate_task_diagnostics(plan)
    trained_by = pipeline_owners(plan)
    # Keys carry the variant (item, metric, window, variant); a normal-variant key may arrive without it.
    samples = {(k + ('normal',) if len(k) == 3 else k): v for k, v in samples.items()}
    unavailable = {(k + ('normal',) if len(k) == 3 else k): v for k, v in unavailable.items()}
    rows, grouped = [], {}
    for criterion in plan['criteria']:
        item, metric = criterion['item'], criterion['metric']
        variant = criterion.get('variant', 'normal')
        key = (item, metric, float(criterion.get('window_s') or DEFAULT_WINDOW_S), variant)
        threshold = criterion['threshold']
        definition = metric_definition(plan, metric)
        declared = plan.get('metric_definitions', {}).get(metric)
        unit = declared['unit'] if declared else LEGACY_UNITS.get(metric)
        allowed_units = {'1': {'1', 'ratio', 'normalized'}, 'normalized': {'normalized', '1'}, 'ratio': {'ratio', '1'}}.get(unit, {unit})
        if unit is None or threshold['unit'] not in allowed_units:
            raise ValueError(f'Evaluation threshold unit does not match metric {metric}')
        if threshold['op'] not in OPS:
            raise ValueError('Unknown evaluation threshold operation')
        values = samples.get(key, [])
        row = {'item': item, 'metric': metric, 'aggregate': criterion['aggregate'],
               'threshold': threshold, 'unit': threshold['unit'], 'value': None,
               'passed': None, 'status': 'unavailable', 'reason': unavailable.get(key, 'No complete measurement window.')}
        if values and key not in unavailable:
            row['value'] = aggregate(values, criterion['aggregate'])
            row['passed'] = bool(OPS[threshold['op']](row['value'], threshold['v']))
            row['status'] = 'available'
            row.pop('reason')
        if metric == 'survival_s':
            row['censored'] = item in censored
        if variant != 'normal':
            row['variant'] = variant
        rows.append(row)
        grouped.setdefault(item, {'rule': criterion.get('success_rule', 'all'), 'rows': []})['rows'].append(row)
    items = []
    for item, group in grouped.items():
        verdicts = [row['passed'] for row in group['rows']]
        passed = sum(value is True for value in verdicts)
        if group['rule'] == 'all':
            verdict = 'failed' if False in verdicts else 'unavailable' if None in verdicts else 'passed'
        elif group['rule'] == 'any':
            verdict = 'passed' if True in verdicts else 'unavailable' if None in verdicts else 'failed'
        else:
            raise ValueError('Unknown Task evaluation success rule')
        items.append(dict({'item': item, 'verdict': verdict, 'criteria_passed': passed, 'criteria_total': len(verdicts)},
                          **trained_by.get(item, {})))
    report = {'schema': 'unitport.training_contract/eval_report@1', 'contract_version': plan['contract_version'],
            'evaluator': 'evaluator@1', 'digest': doc_digest, 'run_id': run_id,
            'checkpoint_iteration': int(checkpoint_iteration), 'seconds': seconds,
            'scenario': scenario, 'per_criterion': rows, 'per_item': items}
    if plan.get('diagnostics'):
        diagnostics = []
        for declaration in plan['diagnostics']:
            key = (declaration['item'], declaration['metric'], float(declaration['window_s']), declaration.get('variant', 'normal'))
            definition = plan['metric_definitions'][declaration['metric']]
            row = dict(declaration, unit=definition['unit'], frame=definition['frame'], value=None, status='unavailable')
            values = samples.get(key, [])
            if values and key not in unavailable:
                row.update(value=aggregate(values, declaration['aggregate']), status='available')
            else:
                row['reason'] = unavailable.get(key, 'No complete measurement window.')
            diagnostics.append(row)
        report['diagnostics'] = diagnostics
    comparisons = masked_comparisons(rows)
    if comparisons:
        named = {(c['item'], c['metric'], c['aggregate']): sorted(c['blank_sensors']) for c in plan['criteria']
                 if c.get('variant') == 'blank' and c.get('blank_sensors')}
        for entry in comparisons:
            if (entry['item'], entry['metric'], entry['aggregate']) in named:
                entry['blank_sensors'] = named[(entry['item'], entry['metric'], entry['aggregate'])]
        report['comparisons'] = comparisons
    return report


def blank_passes(plan):
    """Blank-variant criterion key -> the rigs its pass blanks (frozenset), or None for every ray (LDR-D14; S5)."""
    out = {}
    for criterion in plan['criteria'] + plan.get('diagnostics', []):
        if criterion.get('variant', 'normal') != 'blank':
            if 'blank_sensors' in criterion:
                raise ValueError('Only a blank-variant criterion names the sensors it blanks')
            continue
        sensors = criterion.get('blank_sensors')
        if sensors is not None and (not isinstance(sensors, list) or not sensors
                                    or not all(isinstance(s, str) and s for s in sensors)):
            raise ValueError('A blank criterion names its sensors as a non-empty list of rig ids')
        key = (criterion['item'], criterion['metric'], float(criterion.get('window_s') or DEFAULT_WINDOW_S), 'blank')
        value = frozenset(sensors) if sensors else None
        if out.get(key, value) != value:
            raise ValueError('One blank criterion names two sensor sets')
        out[key] = value
    return out


#: Direction in which a metric gets worse, for the masked comparison (LDR-D14).
WORSE_WHEN = {'collision_rate': 'higher', 'min_clearance': 'lower', 'crossing_rate': 'lower', 'stop_rate': 'lower',
              'react_progress': 'lower', 'terrain_level': 'lower'}
#: LDR-D14: blanking the rays must worsen the main metric by at least this share of the normal value.
MASKED_MIN_DEGRADATION = 0.3
#: Denominator floor, so a near-zero normal value (no collisions at all) still yields a finite share.
MASKED_FLOOR = 0.05


def masked_comparisons(rows):
    """Pair each normal row with its blank-sensor row; report how much worse the blank one is."""
    normal = {(r['item'], r['metric'], r['aggregate']): r for r in rows if r.get('variant', 'normal') == 'normal'}
    out = []
    for row in rows:
        if row.get('variant') != 'blank':
            continue
        base = normal.get((row['item'], row['metric'], row['aggregate']))
        direction = WORSE_WHEN.get(row['metric'])
        if base is None or direction is None:
            continue
        entry = {'item': row['item'], 'metric': row['metric'], 'aggregate': row['aggregate'],
                 'normal': base['value'], 'blank': row['value'], 'degradation': None, 'passed': None}
        if base['value'] is not None and row['value'] is not None:
            worse = row['value'] - base['value'] if direction == 'higher' else base['value'] - row['value']
            entry['degradation'] = worse / max(abs(base['value']), MASKED_FLOOR)
            entry['passed'] = entry['degradation'] >= MASKED_MIN_DEGRADATION
        out.append(entry)
    return out

def _policy_observations(observations, device):
    if isinstance(observations, tuple):
        observations = observations[0]
    if hasattr(observations, 'to'):
        return observations.to(device)
    if isinstance(observations, dict):
        observations = observations['policy']
    import torch
    return torch.as_tensor(observations, device=device)

def _restore(obj, name, present, value):
    if present:
        setattr(obj, name, value)
    else:
        delattr(obj, name)

def run_evaluation(runner, plan: dict, log_dir: str | Path, *, checkpoint_iteration: int) -> dict:
    evaluation_doc_digest(plan)
    run_id = report_run_id(log_dir)
    import numpy as np
    import torch
    if plan.get('scenario') not in ('training', 'disturbance') or plan.get('deterministic') is not True:
        raise ValueError('Evaluator requires an implemented scenario and deterministic policy')
    disturbed = plan['scenario'] == 'disturbance'
    if disturbed:
        validate_disturbances(plan)
    if plan.get('schema') != 'unitport.training_contract/eval_plan@1':
        raise ValueError('Unsupported evaluation plan schema')
    env = runner.env
    raw = env.unwrapped
    device = torch.device(runner.device)
    n, dt = int(raw.num_envs), float(raw.step_dt)
    if n <= 0 or dt <= 0:
        raise ValueError('Evaluation requires a live environment with positive dimensions')
    robot = raw.scene['robot']
    manager = raw.command_manager
    names = list(manager.active_terms)
    velocity = manager.get_term('base_velocity') if 'base_velocity' in names else None
    validate_task_diagnostics(plan)
    # A criterion may name a variant: 'blank' evaluates with every ray read as a miss (LDR-D14 masked comparison).
    all_keys = {(c['item'], c['metric'], float(c.get('window_s') or DEFAULT_WINDOW_S), c.get('variant', 'normal'))
                for c in plan['criteria'] + plan.get('diagnostics', [])}
    variants = sorted({key[3] for key in all_keys}, key=lambda v: (v != 'normal', v))
    if set(variants) - {'normal', 'blank'}:
        raise ValueError('Unknown evaluation variant')
    blank_sets = blank_passes(plan)
    passes = ([('normal', None)] if 'normal' in variants else []) + [
        ('blank', sensors) for sensors in sorted(set(blank_sets.values()), key=lambda s: (s is not None, sorted(s or ())))]
    criterion_keys = all_keys
    samples = {key: [] for key in all_keys}
    unavailable, censored = {}, set()
    curriculum = getattr(raw, 'curriculum_manager', None)
    curriculum_present = curriculum is not None and 'compute' in vars(curriculum)
    curriculum_old = vars(curriculum).get('compute') if curriculum is not None else None
    old_counter = getattr(raw, 'common_step_counter', None)
    py_rng, np_rng = random.getstate(), np.random.get_state()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    started = time.monotonic()
    print('[UnitPort][EVAL] plan received (evaluator v1)', flush=True)
    if curriculum is not None:
        curriculum.compute = lambda *args, **kwargs: None
    terrain = getattr(raw.scene, 'terrain', None)
    terrain_cfg = getattr(terrain, 'cfg', None)
    ground_known = ground_is_known(terrain)
    target_height = plan.get('robot', {}).get('globals', {}).get('stand_height')
    policy = runner.get_inference_policy(device=device)
    overrides = []
    applied_events = []
    policy_owner = getattr(policy, '__self__', policy)
    def reset_policy(dones):
        if hasattr(policy_owner, 'reset'):
            policy_owner.reset(dones)
    observation_adapter = getattr(runner, 'prepare_inference_observations', None)
    def adapt_observations(current):
        if observation_adapter is not None:
            return observation_adapter(current, device=device)
        return _policy_observations(current, device)
    def observations():
        # Isaac Lab 3.0 GA's wrapper returns the cached obs_buf; recompute so a just-fixed command is observed.
        observation_manager = getattr(raw, 'observation_manager', None)
        if observation_manager is not None:
            raw.obs_buf = observation_manager.compute()
        return adapt_observations(env.get_observations())
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
            for variant, sensors in passes:
                # S5: a blank pass names the rigs it blanks (ray_sensing reads a set), or blanks every ray (True).
                raw._up_ray_blank = variant == 'blank' and (True if sensors is None else sensors)
                criterion_keys = {key for key in all_keys if key[3] == variant
                                  and (variant == 'normal' or blank_sets[key] == sensors)}
                for seed in plan['seeds']:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if device.type == 'cuda':
                        torch.cuda.manual_seed_all(seed)
                    seeded_points = [p for p in plan['command_points'] if p['seed'] == seed]
                    seeded_points = seeded_points * int(plan['episodes'])
                    for offset in range(0, len(seeded_points), n):
                        batch = seeded_points[offset:offset + n]
                        groups = torch.arange(n, device=device) % len(batch)
                        raw._unitport_eval = True
                        if velocity is not None and getattr(velocity, '_owner', None) is not None:
                            # Several Task categories: each env trains the category of its test point for the whole window.
                            order = list(velocity.item_ids)
                            velocity._forced_owner = torch.tensor([order.index(p['item']) for p in batch], device=device)[groups]
                        env.reset()
                        for hook in raw.__dict__.get('_unitport_eval_begin', ()):
                            hook(raw)  # a Task runtime's per-window records start here (task_navigate.eval_begin)
                        initial_xy = torch_view(robot.data.root_pos_w)[:, :2].clone()
                        reset_policy(torch.ones(n, dtype=torch.bool, device=device))
                        fixed = torch.zeros((n, 3), device=device)
                        durations = torch.tensor([p['hold_s'] for p in batch], device=device)[groups]
                        warmups = torch.tensor([p.get('exclude_s', p['hold_s'] * .2) for p in batch], device=device)[groups]
                        for point_index, point in enumerate(batch):
                            mask = groups == point_index
                            for domain, axis in command_axes(point):
                                fixed[mask, axis] = point['physical'].get(domain, 0.0)
                        overrides = []
                        if velocity is not None:
                            if not hasattr(velocity, '_command') or not hasattr(velocity, '_recompute_active_mask'):
                                raise ValueError('Live velocity command lacks the fixed-command predicate interface')
                            def fixed_velocity(self, step_dt):
                                self._command[:] = fixed
                                if any('heading' in p['physical'] for p in batch):
                                    for j, point in enumerate(batch):
                                        if 'heading' in point['physical']:
                                            self._heading_target[groups == j] = point['physical']['heading']
                                    self._recompute_heading_yaw()
                                self._recompute_active_mask()
                            overrides.append((velocity, 'compute' in vars(velocity), vars(velocity).get('compute')))
                            velocity.compute = MethodType(fixed_velocity, velocity)
                            fixed_velocity(velocity, dt)
                        # Trigger parameters retain the seeded reset sample; only the selected row fires.
                        ages = torch.zeros(n, device=device)
                        for name in names:
                            if name == 'base_velocity':
                                continue
                            term = manager.get_term(name)
                            if not hasattr(term.cfg, 'trigger_prob'):
                                continue
                            selected = torch.tensor([p['item'] == name for p in batch], device=device)[groups]
                            locked = term.command.clone()
                            def fixed_trigger(self, step_dt, selected=selected, locked=locked):
                                self._command[:] = locked
                                self._command[:, 0] = selected.float() * torch.clamp(1.0 - ages / float(self.cfg.window_s), min=0.0)
                            overrides.append((term, 'compute' in vars(term), vars(term).get('compute')))
                            term.compute = MethodType(fixed_trigger, term)
                            fixed_trigger(term, dt)
                        accum = {key: torch.zeros(n, device=device) for key in criterion_keys}
                        counts = {key: torch.zeros(n, dtype=torch.long, device=device) for key in criterion_keys}
                        elapsed = torch.zeros(n, device=device)
                        first_failure = torch.zeros(n, dtype=torch.bool, device=device)
                        fail_by_term = {name: torch.zeros(n, dtype=torch.bool, device=device)
                                        for name in getattr(raw.termination_manager, 'active_terms', ())}
                        peaks = {key: torch.full((n, EPISODE_PEAK_CHANNELS[key[1]]) if key[1] in EPISODE_PEAK_CHANNELS
                                                 else (n,), float('-inf'), device=device)
                                 for key in criterion_keys if key[1] in EPISODE_PEAKS}
                        survival = durations - warmups
                        settled = torch.full((n,), float('nan'), device=device)
                        stable_for = torch.zeros(n, device=device)
                        disturbed_at = None
                        disturbed_failed = torch.zeros(n, dtype=torch.bool, device=device)
                        next_event = 0
                        obs = observations()
                        print(f'[UnitPort][EVAL] inference observations={type(obs).__module__}.{type(obs).__name__}', flush=True)
                        steps = math.ceil(max(p['hold_s'] for p in batch) / dt)
                        try:
                            for step in range(steps):
                                if disturbed and next_event < len(plan['disturbances']):
                                    event = plan['disturbances'][next_event]
                                    if step * dt + 1e-9 >= event['at_s']:
                                        if disturbed_at is not None:
                                            for key in criterion_keys:
                                                if key[1] == 'settle_time':
                                                    mask = torch.tensor([p['item'] == key[0] for p in batch], device=device)[groups] & (torch.arange(n, device=device) < len(batch))
                                                    if torch.isfinite(settled[mask]).all():
                                                        samples[key].extend(settled[mask].tolist())
                                                    else:
                                                        unavailable[key] = 'A disturbance did not recover before the next event.'
                                        env_ids = torch.arange(len(batch), device=device)
                                        apply_disturbance(robot, event, env_ids)
                                        applied_events.append(dict(seed=seed, batch=offset // n, at_s=event['at_s'], applied_at_s=step * dt,
                                                                   delta_velocity_w=event['delta_velocity_w'], env_ids=env_ids.tolist()))
                                        disturbed_at = step * dt
                                        stable_for.zero_()
                                        settled.fill_(float('nan'))
                                        disturbed_failed.zero_()
                                        next_event += 1
                                result = env.step(policy(obs))
                                obs = adapt_observations(result[0])
                                if len(result) == 4:
                                    dones = torch.as_tensor(result[2], device=device).bool().reshape(n)
                                elif len(result) == 5:
                                    dones = (torch.as_tensor(result[2], device=device).bool() | torch.as_tensor(result[3], device=device).bool()).reshape(n)
                                else:
                                    raise ValueError('Unsupported live environment step arity')
                                reset_policy(dones)
                                elapsed += dt
                                ages += dt
                                ages[dones] = 0
                                if velocity is not None:
                                    fixed_velocity(velocity, dt)
                                measured = (elapsed > warmups) & (elapsed <= durations) & (torch.arange(n, device=device) < len(batch))
                                failures = raw.termination_manager.terminated.bool().reshape(n) & measured
                                fresh = failures & ~first_failure
                                for name in fail_by_term:
                                    fail_by_term[name] |= fresh & torch.as_tensor(
                                        raw.termination_manager.get_term(name), device=device).bool().reshape(n)
                                survival[fresh] = (elapsed[fresh] - warmups[fresh])
                                first_failure |= failures
                                data = robot.data
                                if disturbed_at is not None:
                                    recovery = plan['recovery']
                                    disturbed_failed |= raw.termination_manager.terminated.bool().reshape(n)
                                    stable = (_tilt(dict(torch=torch, data=data)) <= recovery['tilt_max_rad']) & (torch.linalg.vector_norm(torch_view(data.root_lin_vel_b), dim=1) <= recovery['speed_max_m_s']) & ~disturbed_failed
                                    stable_for = torch.where(stable, stable_for + dt, torch.zeros_like(stable_for))
                                    recovered = (stable_for >= recovery['hold_s']) & ~torch.isfinite(settled)
                                    settled[recovered] = elapsed[recovered] - disturbed_at
                                for key in criterion_keys:
                                    item, metric, window, _variant = key
                                    item_mask = torch.tensor([p['item'] == item for p in batch], device=device)[groups] & measured
                                    if not item_mask.any():
                                        continue
                                    definition = metric_definition(plan, metric)
                                    if definition is None:
                                        unavailable[key] = 'No registered implementation for the frozen metric.'
                                        continue
                                    if definition[1] == 'episode':
                                        if key in peaks:
                                            try:
                                                step_value = EPISODE_PEAKS[metric](dict(raw=raw, plan=plan, item=item, torch=torch,
                                                                                        initial_xy=initial_xy))
                                            except MetricUnavailable as exc:
                                                unavailable[key] = str(exc)
                                                continue
                                            live = item_mask & ~first_failure
                                            if step_value.shape != peaks[key].shape:
                                                raise ValueError('Episode peak of ' + metric + ' has the wrong shape')
                                            live = live.reshape((n,) + (1,) * (step_value.dim() - 1))
                                            peaks[key] = torch.where(live, torch.maximum(peaks[key], step_value), peaks[key])
                                        continue
                                    context = dict(torch=torch, data=data, raw=raw, robot=robot, velocity=velocity,
                                                   ground_known=ground_known, target_height=target_height, fixed=fixed,
                                                   batch=batch, groups=groups, plan=plan, item=item, initial_xy=initial_xy)
                                    try:
                                        values = definition[2](context)
                                    except MetricUnavailable as exc:
                                        unavailable[key] = str(exc)
                                        continue
                                    if values.shape != (n,) or not torch.isfinite(values[item_mask]).all():
                                        unavailable[key] = 'The metric produced invalid or non-finite measured samples.'
                                        continue
                                    accum[key][item_mask] += values[item_mask]
                                    counts[key][item_mask] += 1
                                    window_steps = max(1, math.ceil(window / dt))
                                    ready = item_mask & (counts[key] >= window_steps)
                                    if ready.any():
                                        samples[key].extend((accum[key][ready] / counts[key][ready]).tolist())
                                        accum[key][ready] = 0
                                        counts[key][ready] = 0
                                if step % max(1, math.ceil(1.0 / dt)) == 0:
                                    print(f'[UnitPort][EVAL] seed={seed} batch={offset // n + 1} step={step + 1}/{steps}', flush=True)
                            for key in criterion_keys:
                                item, metric, _, _variant = key
                                mask = torch.tensor([p['item'] == item for p in batch], device=device)[groups] & (torch.arange(n, device=device) < len(batch))
                                definition = metric_definition(plan, metric)
                                if definition is None:
                                    unavailable[key] = 'No registered implementation for the frozen metric.'
                                    continue
                                if definition[1] == 'episode':
                                    try:
                                        values = definition[2](dict(first_failure=first_failure, survival=survival, settled=settled,
                                                                    raw=raw, window_s=durations, plan=plan, item=item,
                                                                    torch=torch, fixed=fixed, velocity=velocity,
                                                                    fail_by_term=fail_by_term, peak=peaks.get(key)))
                                    except MetricUnavailable as exc:
                                        unavailable[key] = str(exc)
                                        continue
                                    if torch.isfinite(values[mask]).all():
                                        samples[key].extend(values[mask].tolist())
                                    else:
                                        unavailable[key] = 'No complete recovery after an applied disturbance.'
                                if metric == 'survival_s':
                                    if (~first_failure[mask]).any():
                                        censored.add(item)
                        finally:
                            for term, present, previous in overrides:
                                _restore(term, 'compute', present, previous)
                            overrides = []
                env.reset()
                reset_policy(torch.ones(n, dtype=torch.bool, device=device))
    finally:
        for term, present, previous in overrides:
            _restore(term, 'compute', present, previous)
        if curriculum is not None:
            _restore(curriculum, 'compute', curriculum_present, curriculum_old)
        raw.__dict__.pop('_unitport_eval', None)
        raw.__dict__.pop('_up_ray_blank', None)
        if velocity is not None and getattr(velocity, '_owner', None) is not None:
            velocity._forced_owner = None
        if old_counter is not None:
            raw.common_step_counter = old_counter
        random.setstate(py_rng)
        np.random.set_state(np_rng)
    levels = getattr(terrain, 'terrain_levels', None)
    scenario = {'name': plan['scenario'], 'domain_randomization': 'retained', 'observation_noise': 'retained',
                'seed_scope': 'sampling, reset and noise; existing environment retained',
                'terrain_levels': levels.tolist() if levels is not None else None, 'ground_known': ground_known}
    if disturbed:
        scenario['disturbances'] = applied_events
        scenario['recovery'] = plan['recovery']
    report = make_report(plan, samples, unavailable, run_id=run_id,
                         checkpoint_iteration=checkpoint_iteration, seconds=time.monotonic() - started,
                         scenario=scenario, censored=censored)
    path = Path(log_dir) / 'eval_report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    print('[UnitPort][EVALREPORT] ' + json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':')), flush=True)
    return report
