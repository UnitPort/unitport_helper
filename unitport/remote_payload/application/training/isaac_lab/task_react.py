# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Reaction task runtime (react@1, new_task_design.md §R.13): command, rewards, terminations, obstacle queries.

A platform module, imported by the Reaction registry entries
(``scripts/{events,rewards,terminations}``), exactly as Recovery imports
``task_recovery``: their source therefore names an ``application`` hook, so the
reward editor serves it read-only and never redraws it as a blueprint (D15).
The evaluator reads the same functions. Only the obstacle pool's placement and
crossing events stay inlined in the env cfg (``scripts/sensors/obstacle_runtime.py``);
the pool's state is shared through the env (``_up_obs_active``, ``_up_obs_radius``).

The command is a desired travel direction in the WORLD (drawn per episode
around the spawn heading) and a speed. Every control step it is written into
the ``base_velocity`` command in the BASE frame -- (speed along, speed across,
a yaw rate that turns toward the direction) -- so the policy reads it through
the ordinary velocity-command observation, exactly what a joystick gives a
deployed robot. The policy may leave the command: a Reaction policy is allowed
to turn away from an obstacle (``detour``) or must hold the line and brake in
front of it (``stop``).

Positions are compared in the env's world frame: on a periodic terrain the robot, the obstacle pool and the spawn
reference all move by the same period when the terrain rebases (``_unitport_rebase_hooks``), so every distance here
is unchanged by a rebase.
"""
from __future__ import annotations

import math

import torch

from . import il_compat as _ilc

_t = _ilc.t


def _state(env):
    if getattr(env, "_up_react_cmd", None) is None:
        env._up_react_cmd = torch.zeros(env.num_envs, 2, device=env.device)  # heading (world, rad), speed (m/s)
        env._up_react_start = torch.zeros(env.num_envs, 2, device=env.device)
        env._up_react_collided = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # A periodic terrain moves the robot back by one period mid-episode (terrain_boundary_runtime); the spawn
        # reference moves with it, so the distance along the command never jumps.
        env.__dict__.setdefault("_unitport_rebase_hooks", []).append(_rebase)
    return env


def _rebase(env, env_ids, shift_xy):
    env._up_react_start[env_ids] -= shift_xy


def _base(env):
    d = env.scene["robot"].data
    pos = _t(d.root_pos_w)
    q = _ilc.quat_from_sim(_t(d.root_quat_w))  # canonical (x, y, z, w)
    yaw = torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))
    vel = _t(d.root_lin_vel_w)
    return pos, yaw, vel


#: Width of the stop speed-tracking kernel, m/s: Isaac Lab's velocity-tracking std (exp(-err / 0.5**2)). A width
#: tied to the commanded speed (0.25 x speed) paid ~0 to any untrained gait and the stop row learned to fall
#: (Spark 2026-11-14, sensors_design.md §22 续十四).
STOP_TRACK_STD_MPS = 0.5


#: The contact sensor whose partners are a scene asset's obstacle colliders (walls, blocks: P0-D7).
SCENE_OBSTACLE_SENSOR = "scene_obstacle_contact"


def _scene_walls(env):
    """The reach grid's wall field on a scene asset (reach_runtime), else None."""
    grid = getattr(getattr(env.scene, "terrain", None), "unitport_reach", None)
    return grid if grid is not None and grid.wall_m is not None else None


def obstacle_clearance(env, max_value=10.0):
    """(N,) metres from the robot base to the nearest active obstacle's footprint circle, or, on a scene asset, to
    the nearest wall / drop cell of its reach grid (capped at reach_runtime.WALL_CAP_M), whichever is nearer."""
    base = _t(env.scene["robot"].data.root_pos_w)[:, :2]
    best = torch.full((env.num_envs,), float(max_value), device=env.device)
    if getattr(env, "_up_obs_active", None) is not None:
        cols = []
        for s in range(env._up_obs_active.shape[1]):
            p = _t(env.scene[f"obstacle_{s}"].data.root_pos_w)[:, :2]
            cols.append(torch.linalg.norm(base - p, dim=-1) - env._up_obs_radius[s])
        d = torch.stack(cols, dim=1)
        d = torch.where(env._up_obs_active, d, torch.full_like(d, float(max_value)))
        best = torch.minimum(best, d.min(dim=1).values)
    walls = _scene_walls(env)
    if walls is not None:
        best = torch.minimum(best, walls.wall_clearance(base).to(best.dtype))
    return torch.clamp(best, max=float(max_value))


def _pushed(env, sensor_name, threshold):
    fm = _t(env.scene.sensors[sensor_name].data.force_matrix_w)
    if fm is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (torch.linalg.norm(fm, dim=-1).reshape(env.num_envs, -1) > float(threshold)).any(dim=1)


def obstacle_collided(env, threshold=1.0, sensor_name="obstacle_contact"):
    """(N,) bool: any robot body pushes on any obstacle harder than ``threshold`` newtons -- a pool slot, or on a
    scene asset one of its obstacle colliders (the second sensor exists only there)."""
    hit = _pushed(env, sensor_name, threshold)
    if SCENE_OBSTACLE_SENSOR in env.scene.sensors:
        hit = hit | _pushed(env, SCENE_OBSTACLE_SENSOR, threshold)
    return hit


def command_reset(env, env_ids, spec):
    """Reset event: draw this episode's travel direction (around the spawn heading) and speed."""
    _state(env)
    env_ids = _ilc.env_ids_tensor(env_ids, env.num_envs, env.device)
    n = len(env_ids)
    pos, yaw, _vel = _base(env)
    h_lo, h_hi = (math.radians(float(v)) for v in spec["heading_deg"])
    s_lo, s_hi = (float(v) for v in spec["speed_mps"])
    u = torch.rand(n, 2, device=env.device)
    env._up_react_cmd[env_ids, 0] = yaw[env_ids] + h_lo + u[:, 0] * (h_hi - h_lo)
    env._up_react_cmd[env_ids, 1] = s_lo + u[:, 1] * (s_hi - s_lo)
    env._up_react_start[env_ids] = pos[env_ids, :2]
    env._up_react_collided[env_ids] = False
    command_step(env, None, spec)


def command_step(env, env_ids, spec):
    """Interval event (every step, after the command manager): the travel command in the base frame.

    (vx, vy) is the commanded speed along the world direction, rotated into the base; the yaw rate turns the
    base toward that direction (gain ``yaw_gain``, capped at ``yaw_max``), as a heading command does.
    """
    _state(env)
    _pos, yaw, _vel = _base(env)
    rel = torch.atan2(torch.sin(env._up_react_cmd[:, 0] - yaw), torch.cos(env._up_react_cmd[:, 0] - yaw))
    s = env._up_react_cmd[:, 1]
    wz = (float(spec.get("yaw_gain", 0.5)) * rel).clamp(-float(spec.get("yaw_max", 1.0)), float(spec.get("yaw_max", 1.0)))
    term = env.command_manager.get_term("base_velocity")
    buf = next((b for b in (getattr(term, "_command", None), getattr(term, "vel_command_b", None)) if b is not None), None)
    if buf is None:
        raise RuntimeError("Reaction: the base_velocity command exposes no writable buffer")
    buf[:, 0] = s * torch.cos(rel)
    buf[:, 1] = s * torch.sin(rel)
    buf[:, 2] = wz


def _dir(env):
    h = env._up_react_cmd[:, 0]
    return torch.stack([torch.cos(h), torch.sin(h)], dim=-1)


def ahead(env, spec):
    """(N,) metres to the nearest active obstacle footprint inside the cone around the travel direction."""
    big = float(spec.get("look_m", 6.0))
    if getattr(env, "_up_obs_active", None) is None:
        return torch.full((env.num_envs,), big, device=env.device)
    pos, _yaw, _vel = _base(env)
    d = _dir(env)
    half = math.radians(float(spec.get("cone_deg", 30.0)))
    best = torch.full((env.num_envs,), big, device=env.device)
    for s in range(env._up_obs_active.shape[1]):
        p = _t(env.scene[f"obstacle_{s}"].data.root_pos_w)[:, :2] - pos[:, :2]
        dist = torch.linalg.norm(p, dim=-1)
        cosang = (p * d).sum(-1) / dist.clamp(min=1e-6)
        inside = env._up_obs_active[:, s] & (cosang >= math.cos(half))
        gap = dist - env._up_obs_radius[s]
        best = torch.where(inside, torch.minimum(best, gap), best)
    return best.clamp(min=0.0)


def progress(env, spec):
    """Detour: velocity along the travel direction, as a share of the commanded speed, capped at 1.

    Stop: closeness of that velocity to a target that falls to zero at the stop distance in front of an obstacle
    (a time-to-contact limit), and no sideways travel, so going round is not paid.
    """
    _state(env)
    _pos, _yaw, vel = _base(env)
    d = _dir(env)
    speed = env._up_react_cmd[:, 1].clamp(min=1e-3)
    along = (vel[:, :2] * d).sum(-1)
    if spec.get("response") == "stop":
        brake = max(float(spec["brake_m"]), 1e-3)
        target = speed * ((ahead(env, spec) - float(spec["stop_m"])) / brake).clamp(0.0, 1.0)
        side = (vel[:, :2] * torch.stack([-d[:, 1], d[:, 0]], dim=-1)).sum(-1)
        err = (along - target) ** 2 + side ** 2
        return torch.exp(-err / STOP_TRACK_STD_MPS ** 2)
    return (along / speed).clamp(-1.0, 1.0)


def along(env):
    """(N,) metres travelled from the episode's spawn along its commanded direction."""
    _state(env)
    pos, _yaw, _vel = _base(env)
    return ((pos[:, :2] - env._up_react_start) * _dir(env)).sum(-1)


def stop_flags(env, spec):
    """(N, 3) per step, for the stop metric (sensors_design.md LDR-D14, P0-D6):

    0 -- halted inside the stop band: an obstacle in the cone ahead whose footprint is within ``stop_tol_m`` of the stop
         distance, and planar speed at most ``stop_speed_share`` of the commanded speed (never below
         ``stop_speed_floor_mps``, a standing legged base sways);
    1 -- an obstacle in the cone has come inside the braking zone (stop distance + braking room): from then on the
         episode is judged on stopping;
    2 -- metres travelled along the command (an episode that never meets an obstacle is judged on getting somewhere).
    """
    _state(env)
    _pos, _yaw, vel = _base(env)
    a = ahead(env, spec)
    look, stop_m = float(spec.get("look_m", 6.0)), float(spec["stop_m"])
    seen = a < look
    limit = torch.clamp(env._up_react_cmd[:, 1] * float(spec["stop_speed_share"]), min=float(spec["stop_speed_floor_mps"]))
    halted = torch.linalg.norm(vel[:, :2], dim=-1) <= limit
    in_band = seen & ((a - stop_m).abs() <= float(spec["stop_tol_m"]))
    braking = seen & (a <= stop_m + float(spec["brake_m"]))
    return torch.stack([(in_band & halted).float(), braking.float(), along(env)], dim=-1)


def heading(env, spec):
    """cos of the angle between the base heading and the travel direction."""
    _state(env)
    _pos, yaw, _vel = _base(env)
    return torch.cos(env._up_react_cmd[:, 0] - yaw)


def collision(env, spec):
    """1 on every step a robot body pushes on an obstacle."""
    hit = obstacle_collided(env, float(spec.get("contact_n", 1.0)))
    _state(env)
    env._up_react_collided |= hit
    return hit.float()


def clearance(env, spec):
    """How far inside the safety margin around the nearest obstacle the base is, as a share of the margin."""
    margin = max(float(spec["margin_m"]), 1e-3)
    c = obstacle_clearance(env, max_value=margin)
    return ((margin - c) / margin).clamp(0.0, 1.0)


def collision_done(env, spec):
    return obstacle_collided(env, float(spec.get("contact_n", 1.0)))


def gap_fall(env, spec):
    """The base dropped below the spawn ground by more than the fall depth (into a gap)."""
    pos, _yaw, _vel = _base(env)
    ground = _t(env.scene.env_origins)[:, 2]
    return pos[:, 2] < ground - float(spec["fall_m"])
