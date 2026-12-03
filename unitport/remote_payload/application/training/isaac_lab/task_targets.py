# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""UnitPort physical Task targets shared by training and independent evaluation."""

import math
import re

MEASUREMENTS = {
    'root_height_above_ground': ('m', 'world'),
    'root_roll': ('rad', 'world'),
    'root_pitch': ('rad', 'world'),
    'joint_l1': ('rad', 'joint_space'),
    'anchor_xy_distance': ('m', 'world'),
    'root_tilt': ('rad', 'body'),
    'root_height_flat': ('m', 'world'),
    'joint_rms_default': ('rad', 'joint_space'),
    'recovered_on_time': ('1', 'scalar'),
    # Mimic tracking errors against the reference timeline (new_task_design.md §R.12.2 item 6).
    'mimic_joint_pose_error': ('rad', 'joint_space'),
    'mimic_joint_velocity_error': ('rad/s', 'joint_space'),
    'mimic_root_pose_error': ('m', 'world'),
    'mimic_root_velocity_error': ('m/s', 'world'),
    'mimic_key_body_error': ('m', 'body'),
    'mimic_completion': ('1', 'scalar'),
    # BeyondMimic tracking errors against the reference (choreography_design.md §4.3).
    'tracking_joint_pos_error': ('rad', 'joint_space'),
    'tracking_anchor_pos_error': ('m', 'world'),
    'tracking_anchor_ori_error': ('rad', 'world'),
    'tracking_body_pos_error': ('m', 'body'),
    'tracking_body_ori_error': ('rad', 'body'),
    'tracking_body_lin_vel_error': ('m/s', 'world'),
    'tracking_body_ang_vel_error': ('rad/s', 'world'),
    'tracking_joint_vel_error': ('rad/s', 'joint_space'),
    # Reaction (new_task_design.md §R.13): read by its runtime terms, never an actor input.
    'react_progress': ('1', 'body'),
    'react_heading': ('1', 'body'),
    'react_collision': ('1', 'scalar'),
    'react_clearance': ('m', 'world'),
    # Navigation (navigation_design.md §2.5): read by its runtime terms (task_navigate), never an actor input.
    'goal_dist': ('m', 'body'),
    'goal_heading_err': ('rad', 'body'),
    'follow_err': ('m', 'body'),
    'collision': ('1', 'body'),
    'path_efficiency': ('1', 'scalar'),
    'time_to_goal': ('s', 'scalar'),
    'nav_collision': ('1', 'scalar'),
}


def validate_targets(targets):
    if not isinstance(targets, list) or not targets:
        raise ValueError('Task targets must be a nonempty array')
    identities = set()
    for target in targets:
        if target['id'] in identities:
            raise ValueError('Duplicate Task target identity')
        identities.add(target['id'])
        if (target['unit'], target['frame']) != MEASUREMENTS[target['measurement']]:
            raise ValueError('Task target unit/frame does not match the measurement')
        band = target['range']
        if not isinstance(band, list) or len(band) != 2 or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in band) or band[0] > band[1]:
            raise ValueError('Task target requires a finite ordered physical range')


def target_values(asset, targets, ground_z, env_origins):
    """Root height, roll and pitch; the root-link quaternion is read canonical (x, y, z, w)."""
    import torch
    from application.training.isaac_lab import il_compat as _ilc
    data = asset.data
    q = _ilc.quat_from_sim(_ilc.t(data.root_link_quat_w))
    if not torch.isfinite(q).all() or not torch.allclose(torch.sum(q * q, dim=-1), torch.ones_like(q[:, 0]), atol=1e-3, rtol=0):
        raise ValueError('Task target quaternion must be finite and unit length')
    x, y, z, w = q.unbind(dim=-1)
    measurements = {
        'root_height_above_ground': _ilc.t(data.root_pos_w)[:, 2] - _ilc.t(env_origins)[:, 2] - ground_z,
        'root_roll': torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        'root_pitch': torch.asin(torch.clamp(2 * (w * y - z * x), -1, 1)),
    }
    return torch.stack([measurements[target['measurement']] for target in targets], dim=-1)


def target_errors(asset, targets, ground_z, env_origins):
    """Signed distance outside each inclusive band, exactly zero inside."""
    import torch
    values = target_values(asset, targets, ground_z, env_origins)
    bounds = torch.tensor([target['range'] for target in targets], dtype=values.dtype, device=values.device)
    return torch.minimum(values - bounds[:, 0], torch.zeros_like(values)) + torch.maximum(
        values - bounds[:, 1], torch.zeros_like(values))


def target_observation(env, targets, ground_z, asset_name='robot'):
    return target_errors(env.scene[asset_name], targets, ground_z, env.scene.env_origins)


def target_command(env, targets):
    """Public authored targets; no simulator-only measurement enters the actor."""
    import torch
    values = torch.tensor(target_band_values(targets), device=env.device)
    return values.unsqueeze(0).expand(env.num_envs, -1)


def target_band_values(targets):
    validate_targets(targets)
    return [value for target in targets for value in target['range']]


def constant_target_values(function, params):
    """Actual emitted Task constant functions and their shared physical readers."""
    if function == '_unitport_task_target_band':
        if set(params) != {'targets'}:
            raise ValueError('Task band constant has unknown parameters')
        return target_band_values(params['targets'])
    if function == '_unitport_task_joint_target':
        from .task_joint_targets import joint_target_values
        if set(params) != {'targets', 'joint_targets'}:
            raise ValueError('Task joint constant has unknown parameters')
        validate_targets(params['targets'])
        return joint_target_values(params['joint_targets'])
    raise ValueError('Unknown emitted Task constant function: ' + str(function))


def constant_target_metadata(function, params):
    values = constant_target_values(function, params)
    if function == '_unitport_task_target_band':
        targets = params['targets']
        units = [target['unit'] for target in targets for _ in target['range']]
        frames = [target['frame'] for target in targets for _ in target['range']]
        encoding = 'target_range_bounds'
    else:
        units = [row['unit'] for row in params['joint_targets']]
        frames = ['joint_space'] * len(units)
        encoding = 'absolute_joint_targets'
    return dict(source='constant', values=values, dim=len(values), unit=units, frame=frames, encoding=encoding)


def target_reward(env, targets, ground_z, scales, asset_name='robot'):
    """Dimensionless exponential band tracking; caller supplies physical scales."""
    import torch
    errors = target_errors(env.scene[asset_name], targets, ground_z, env.scene.env_origins)
    normalizer = torch.tensor(scales, dtype=errors.dtype, device=errors.device)
    return torch.exp(-torch.sum(torch.square(errors / normalizer), dim=-1))


def task_term_names(plan, taken=None):
    """{(item id, term index): config attribute name} of every enabled item's runtime terms.

    A term is named by its registry key, so the training log reads ``Episode_Reward/task_tracking_anchor_pos``. A key
    that occurs more than once within one kind (two categories carrying it) gets ``_1``, ``_2``... in plan order, so
    no field shares its function's name with another field that calls the same function. ``taken``: {kind: names
    the base config class already defines}; such a name is suffixed as well, never overridden."""
    names = {}
    if plan is None:
        return names
    enabled = [iid for iid in plan['order'] if plan['items'][iid]['mask']['enabled'] is not False]
    counts = {}
    for iid in enabled:
        for term in plan['items'][iid]['runtime_terms']:
            counts[(term['kind'], term['key'])] = counts.get((term['kind'], term['key']), 0) + 1
    used = {kind: set(values) for kind, values in (taken or {}).items()}
    seen = {}
    for iid in enabled:
        for index, term in enumerate(plan['items'][iid]['runtime_terms']):
            kind, key = term['kind'], term['key']
            if not re.fullmatch(r'[a-z][a-z0-9_]*', key):
                raise ValueError('Invalid Task runtime term key: ' + repr(key))
            base = key if key.startswith('task_') else 'task_' + key
            seen[(kind, key)] = seen.get((kind, key), 0) + 1
            name = base if counts[(kind, key)] == 1 else f'{base}_{seen[(kind, key)]}'
            pool = used.setdefault(kind, set())
            extra = 1
            while name in pool:
                extra += 1
                name = f'{base}_{extra}'
            pool.add(name)
            names[(iid, index)] = name
    return names
