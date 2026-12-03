"""Shared semantic declarations for the existing Isaac Lab observation bindings.

Joint units must come from measured joint types; source names alone cannot tell
rotational from prismatic axes. Custom observations require their own declaration.
"""
from copy import deepcopy


_STANDARD = {
    'base_lin_vel': ('base_lin_vel', 'm/s', 'body', 'cartesian_xyz'),
    'base_ang_vel': ('base_ang_vel', 'rad/s', 'body', 'cartesian_xyz'),
    'projected_gravity': ('projected_gravity', '1', 'body', 'normalized_gravity_xyz'),
    'velocity_command': ('generated_commands', ['m/s', 'm/s', 'rad/s'], 'body', 'velocity_xy_yaw_rate'),
    'joint_pos': ('joint_pos_rel', None, 'scalar', 'relative_default_joint_position'),
    'joint_vel': ('joint_vel_rel', None, 'scalar', 'relative_default_joint_velocity'),
    'last_action': ('last_action', '1', 'scalar', 'previous_policy_action'),
    'height_scan': ('height_scan', 'm', 'world', 'ray_height_offset'),
}


# A training-only wrapper deploys as the function it wraps (encoder bias perturbs training, the robot reads its encoder).
TRAINING_WRAPPERS = {'_unitport_joint_pos_biased': 'joint_pos_rel'}


#: Standard rows laid out one value per joint. A joint that turns without bound has no angle to report, so on a
#: robot with velocity-driven joints the angle row covers the position-driven columns only (wheel_legged_design.md W3).
JOINT_TERMS = ('joint_pos', 'joint_vel')
ANGLE_TERMS = ('joint_pos',)


def joint_term_columns(name, kinds):
    """The action columns one standard joint row covers, in order; None when the row is not laid out per joint.

    ``kinds`` is the action's per-column kind ("position" / "velocity")."""
    if name not in JOINT_TERMS:
        return None
    return [index for index, kind in enumerate(kinds) if kind == 'position' or name not in ANGLE_TERMS]


def observation_function(name):
    """Canonical binding used by both emitter and semantic declarations."""
    return _STANDARD[name][0] if name in _STANDARD else name


def observation_runtime_reference(name):
    if name not in _STANDARD:
        raise ValueError('policy_observation_semantics_unavailable: ' + str(name))
    return 'isaaclab.envs.mdp.observations:' + _STANDARD[name][0]


VELOCITY_AXES_FUNCTION = '_unitport_velocity_command_axes'


def velocity_axes_semantic(channels):
    """velocity_command restricted to the checked Tracking axes (new_task_design.md §6.2.1, T02.08)."""
    if (not isinstance(channels, list) or not channels or len(set(channels)) != len(channels)
            or any(type(c) is not int or c not in (0, 1, 2) for c in channels) or channels != sorted(channels)):
        raise ValueError('policy_velocity_axes_invalid')
    unit = ['m/s', 'm/s', 'rad/s']
    return dict(source='unitport_env_cfg.' + VELOCITY_AXES_FUNCTION, unit=[unit[c] for c in channels], frame='base_yaw',
                encoding='velocity_axes', params={'command_name': 'base_velocity', 'channels': list(channels)})


def semantic_for_observation(name, *, joint_units=None, joint_names=None, channels=None):
    if name == 'velocity_command' and channels is not None:
        return velocity_axes_semantic(channels)
    if name not in _STANDARD:
        raise ValueError('policy_observation_semantics_unavailable: ' + str(name))
    function, unit, frame, encoding = _STANDARD[name]
    if unit is None:
        if not isinstance(joint_units, list) or not joint_units or any(value not in ('rad', 'm') for value in joint_units):
            raise ValueError('policy_joint_units_unverified: ' + name)
        unit = [value + '/s' for value in joint_units] if name == 'joint_vel' else list(joint_units)
    result = dict(source='isaaclab.envs.mdp.' + function, unit=deepcopy(unit), frame=frame, encoding=encoding)
    if name == 'velocity_command':
        result['params'] = {'command_name': 'base_velocity'}
    elif name == 'last_action':
        result['params'] = {'action_name': 'joint_pos'}
    elif name in ('joint_pos', 'joint_vel'):
        if not isinstance(joint_names, list) or len(joint_names) != len(joint_units) or any(not isinstance(value, str) or not value for value in joint_names):
            raise ValueError('policy_joint_order_unverified: ' + name)
        result['params'] = {'asset_cfg': {'name': 'robot', 'joint_names': list(joint_names), 'preserve_order': True}}
    return result
