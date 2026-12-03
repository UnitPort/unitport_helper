# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Addressed scalar joint targets, shared by Task learning and evaluation."""
import math


def resolve_joint_targets(addresses, targets, plan, discovery, *, default_targets=None):
    """Freeze absolute joint angles against the actual IRA/discovery binding."""
    from unitport_core.ira.evidence import validate_snapshot
    from .ira_emit import runtime_name
    validate_snapshot(discovery)
    if plan.get('schema') not in ('unitport/ira_execution@1', 'unitport/ira_execution@2') or discovery['format'] != plan['format']:
        raise ValueError('Task joint target requires the current execution/discovery format')
    if not isinstance(addresses, list) or not addresses or any(not isinstance(a, str) for a in addresses):
        raise ValueError('Task joint targets require an ordered address list')
    if len(set(addresses)) != len(addresses):
        raise ValueError('Task joint target addresses must be unique')
    if not isinstance(targets, dict):
        raise ValueError('Task joint targets must be an address map')
    defaults = default_targets if default_targets is not None else {}
    rows = {row['address']: row for row in plan['joints']}
    if len(rows) != len(plan['joints']):
        raise ValueError('Task joint execution addresses are duplicated')
    physical = {row['id']: row for row in discovery['dofs']}
    result = []
    for address in dict.fromkeys([*addresses, *targets]):
        if address not in rows:
            raise ValueError('Task joint address is absent from the execution plan: ' + address)
        row = rows[address]
        measured = physical.get(row['dof_id'])
        if measured is None or (measured['joint_name'], measured['axis_index']) != (row['name'], row['axis_index']):
            raise ValueError('Task joint address differs from measured physical binding: ' + address)
        if measured['joint_type'] not in ('hinge', 'revolute', 'continuous') or measured['qpos_size'] != 1:
            raise ValueError('Task angular target requires a measured scalar angular joint: ' + address)
        value = targets[address] if address in targets else defaults.get(address)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Task joint target needs an explicit finite angle or measured initial-pose value: ' + address)
        if measured.get('limited'):
            low, high = measured['limits']
            if value < low or value > high:
                raise ValueError('Task joint target is outside measured limits: ' + address)
        if address in addresses:
            result.append(dict(address=address, name=runtime_name(plan, row), dof_id=row['dof_id'],
                               axis_index=row['axis_index'], unit='rad', target=float(value)))
    if len({row['name'] for row in result}) != len(result) or len({row['dof_id'] for row in result}) != len(result):
        raise ValueError('Task joint targets alias a physical coordinate')
    return result


def validate_joint_targets(bindings):
    if not isinstance(bindings, list) or not bindings:
        raise ValueError('Task joint bindings must be nonempty')
    expected = {'address', 'name', 'dof_id', 'axis_index', 'unit', 'target'}
    for row in bindings:
        if not isinstance(row, dict) or set(row) != expected or row['unit'] != 'rad':
            raise ValueError('Task joint target binding has an invalid shape/unit')
        if any(not isinstance(row[key], str) or not row[key] for key in ('address', 'name', 'dof_id')):
            raise ValueError('Task joint target binding needs physical identities')
        if type(row['axis_index']) is not int or row['axis_index'] < 0:
            raise ValueError('Task joint target axis must be a nonnegative integer')
        if isinstance(row['target'], bool) or not isinstance(row['target'], (int, float)) or not math.isfinite(row['target']):
            raise ValueError('Task joint target angle must be finite')
    for key in ('address', 'name', 'dof_id'):
        if len({row[key] for row in bindings}) != len(bindings):
            raise ValueError('Task joint target binding identities must be unique')


def joint_target_errors(asset, bindings):
    """Signed absolute-coordinate error; no wrapping or hidden tolerance band."""
    import torch
    from .evaluator import torch_view
    validate_joint_targets(bindings)
    names = list(asset.joint_names)
    if len(names) != len(set(names)) or any(row['name'] not in names for row in bindings):
        raise ValueError('Task joint target is absent or ambiguous in the actual articulation')
    actual = torch_view(asset.data.joint_pos)
    if actual.ndim != 2 or actual.shape[1] != len(names) or not torch.isfinite(actual).all():
        raise ValueError('Task joint position tensor is invalid')
    selected = actual[:, [names.index(row['name']) for row in bindings]]
    targets = torch.tensor([row['target'] for row in bindings], dtype=selected.dtype, device=selected.device)
    return selected - targets


def joint_target_l1(asset, bindings):
    return joint_target_errors(asset, bindings).abs().mean(dim=-1)


def joint_target_values(bindings):
    validate_joint_targets(bindings)
    return [row['target'] for row in bindings]


def joint_command(env, targets, joint_targets):
    import torch
    values = torch.tensor(joint_target_values(joint_targets), device=env.device)
    return values.unsqueeze(0).expand(env.num_envs, -1)


def joint_error_observation(env, targets, joint_targets, asset_name='robot'):
    return joint_target_errors(env.scene[asset_name], joint_targets)


def joint_reward(env, targets, joint_targets, asset_name='robot'):
    return joint_target_l1(env.scene[asset_name], joint_targets)
