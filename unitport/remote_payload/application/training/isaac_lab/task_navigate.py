# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Navigation task runtime (navigate@1, navigation_design.md §2, §4.3 R2-R9): goal, arrival, rewards, terminations.

A platform module imported by the Navigation registry entries (``scripts/{events,rewards,terminations,observations}``,
``task_nav_*``), as Reaction imports ``task_react``. Every term passes the item's frozen ``spec`` (built by the
contract adapter ``app/training_contract/task_types/navigate.py``); nothing here reads the canvas.

The run is hierarchical: the env's action is the UPPER policy's (``frozen_policy_runtime.FrozenPolicyAction``, term
``lower``); this module only gives that policy its goal and judges it. Per episode (``goal_reset``):

* a goal is drawn on the reach plane FIRST, then the spawn on the same connected component at a distance inside the
  curriculum's band (``reach_runtime.reach_spawn_goal``), and the robot is moved there (its yaw is the reset's);
* ``point`` -- one goal (and, with ``heading``, a goal yaw); ``path`` -- a chain of waypoints, each ``spacing_m`` (+-20 %)
  from the one before, on the same component; ``moving`` -- a target that starts at the goal and moves in a straight
  line at ``speed_pct`` of the lower policy's full forward stick, turning back when its next position leaves the reach
  plane.

Each env step, once (``_tick``, first caller wins; the terminations are computed before the rewards):

* arrival -- inside the reach distance (the curriculum's ``reach_tolerance``), slower than ``still_mps`` and, for a
  point with heading, within ``heading_tol_rad``; held for ``hold_s`` it is success. A moving target is "reached"
  while the distance is within the reach distance of ``follow_m`` (no stillness). Success ends the episode as a
  truncation (the critic bootstraps it); a path succeeds only at its last waypoint;
* progress -- the best distance so far is improved in steps of ``progress_step_m``; each step is paid once;
* reach -- a path's closeness counts the segments still ahead (``_path_rest``), so holding a waypoint and moving on to
  the next never lowers it; scored on the current waypoint alone, hovering at the first one out-earned finishing;
* the episode record the evaluator reads (success, time to goal, distance travelled, collision, clearance).

After the resets (``goal_step``, an interval event): a path advances to its next waypoint once the current one is
held (the progress baseline restarts at the new distance -- Leatherback's switch-step spike is not repeated); a
moving target moves; the policy's goal observation is pushed through its per-episode delay ring (0-2 upper steps)
with Gaussian position noise. The critic's ``goal_exact`` is the same goal noise-free and undelayed, with the time left
and the obstacle clearance.

Positions are world-frame (a periodic terrain's rebase moves the robot and every goal by the same period, through
``_unitport_rebase_hooks``); observations are in the base's yaw frame.
"""
from __future__ import annotations

import math
import types

import torch

from . import il_compat as _ilc
from .navigate_spec import nav_curricula, nav_goal_width

_t = _ilc.t

#: The FrozenPolicyAction term that carries the upper action (app/compile/frozen_policy.py).
LOWER_TERM = "lower"
#: The lower command channel whose trained high is a moving target's 100 %.
FORWARD_CHANNEL = "lin_vel_x"
#: A path's waypoint spacing is drawn within +- this share of ``spacing_m``.
SPACING_JITTER = 0.2
#: Obstacle clearance is reported up to this many metres (reach_runtime.WALL_CAP_M).
CLEARANCE_CAP_M = 2.0
#: The upper's proprioception (task_nav_proprio): base linear velocity, angular velocity, projected gravity, each 3
#: values in the base frame, with the uniform noise key of spec.proprio_noise each block draws.
PROPRIO_BLOCKS = (("lin_vel_mps", 3), ("ang_vel_rps", 3), ("gravity", 3))
PROPRIO_WIDTH = sum(n for _k, n in PROPRIO_BLOCKS)
#: Env steps between two training telemetry lines (``[UnitPort][CMDMETRICS] nav.*``, the Statistics Navigation view).
REPORT_EVERY = 240
#: The telemetry keys, in print order (canvas.html GV.FIXED routes them; the evaluator's metric names without ``nav.``).
TELEMETRY = ("success_rate", "time_to_goal", "path_efficiency", "collision_rate", "min_clearance")
#: The Playground obstacle pool's reset event (obstacle_runtime) and the free radius kept around every goal beyond the
#: reach distance, metres.
OBSTACLE_EVENT = "up_obstacles_place"
GOAL_KEEP_M = 0.3


# ---------------------------------------------------------------- state
def _new_state(env, spec):
    n, dev = env.num_envs, env.device
    k = int(spec["waypoints"]["count"][1]) if spec.get("waypoints") else 1
    lo, hi = (int(v) for v in spec.get("delay_steps") or (0, 0))
    z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
    b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
    s = types.SimpleNamespace(
        wp=z(n, k, 2), wp_n=torch.ones(n, dtype=torch.long, device=dev), wp_i=torch.zeros(n, dtype=torch.long, device=dev),
        goal_yaw=z(n), tgt_vel=z(n, 2), hold_t=z(n), best=z(n), paid=z(n), inside=b(), arrived=b(), held=b(),
        t=z(n), budget=torch.full((n,), float(spec["budget_s"]) + float(spec["hold_s"]), device=dev),
        hit=b(), travelled=z(n), straight=z(n), prev_xy=z(n, 2), prev_u=None, rate=z(n),
        delay=torch.zeros(n, dtype=torch.long, device=dev), ring=z(n, hi + 1, nav_goal_width(spec)),
        pdelay=torch.zeros(n, dtype=torch.long, device=dev), pring=z(n, hi + 1, PROPRIO_WIDTH),
        delay_range=(lo, hi), placed=torch.ones(n, dtype=torch.bool, device=dev), tick=None,
        rec_done=b(), rec_success=b(), rec_t=z(n), rec_eff=z(n), rec_collided=b(),
        rec_clear=torch.full((n,), float("inf"), device=dev), unplaced=0,
        ep_hit=b(), ep_clear=torch.full((n,), float("inf"), device=dev), broken=b(), tally=dict.fromkeys(TELEMETRY, 0.0),
        tally_n=0, tally_succ=0, reported_at=0,
        comp=torch.full((n,), -1, dtype=torch.long, device=dev))
    return s


def _state(env, spec):
    s = getattr(env, "_up_nav", None)
    if s is None:
        s = env._up_nav = _new_state(env, spec)
        pos, _yaw, _vel = _base(env)
        s.wp[:, 0] = pos[:, :2]
        s.prev_xy = pos[:, :2].clone()
        env.__dict__.setdefault("_unitport_rebase_hooks", []).append(_rebase)
        env.__dict__.setdefault("_unitport_eval_begin", []).append(eval_begin)
    return s


def _rebase(env, env_ids, shift_xy):
    s = env._up_nav
    s.wp[env_ids] -= shift_xy.unsqueeze(1)
    s.prev_xy[env_ids] -= shift_xy


def _base(env):
    d = env.scene["robot"].data
    pos = _t(d.root_pos_w)
    q = _ilc.quat_from_sim(_t(d.root_quat_w))  # canonical (x, y, z, w)
    yaw = torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))
    return pos, yaw, _t(d.root_lin_vel_w)


def _to_yaw(vec, yaw):
    """World (N, 2) vectors in the base's yaw frame."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * vec[:, 0] + s * vec[:, 1], -s * vec[:, 0] + c * vec[:, 1]], dim=-1)


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


# ---------------------------------------------------------------- curriculum (curriculum_runtime dims)
def _level(env, dim):
    from . import curriculum_runtime as _cr
    return min(1.0, max(0.0, float(_cr.level(env, dim))))


def _ramp(env, spec, dim):
    row = next(r for r in nav_curricula(spec) if r["dim"] == dim)
    return row["start"], row["end"], _level(env, dim)


def distance_band(env, spec):
    """The spawn-to-goal distance band now (``goal_distance``: level 0 = the plan row's start, 1 = its end; without a
    curriculum plan, the end)."""
    (lo0, hi0), (lo1, hi1), k = _ramp(env, spec, "goal_distance")
    return lo0 + (lo1 - lo0) * k, hi0 + (hi1 - hi0) * k


def reach_now(env, spec):
    """The reach distance now: from the loose one to the authored one (``reach_tolerance``)."""
    start, end, k = _ramp(env, spec, "reach_tolerance")
    return start + (end - start) * k


# ---------------------------------------------------------------- the goal
def _forward_speed(env):
    """m/s (the lower's command unit) of a 100 % forward stick: its trained high on ``lin_vel_x``."""
    term = env.action_manager.get_term(LOWER_TERM)
    shape = getattr(term, "_shape", None)
    for i, row in enumerate(dict(term.cfg.policy).get("channels") or [] if shape is not None else []):
        if row.get("name") == FORWARD_CHANNEL:
            return float(shape.high[i])
    raise RuntimeError("Navigation: a moving target needs the lower policy's forward direction (lin_vel_x)")


def _component(env, xy):
    """(N,) the reach-plane component under world points; -1 (matches none) off the grid or off the reach plane."""
    from . import reach_runtime as _rr
    grid = _rr.grid_of(env)
    idx = grid.index(xy[:, :2].to(grid.device))
    safe = idx.clamp(min=0)
    on = (idx >= 0) & grid.reach[safe]
    return torch.where(on, grid.labels[safe], torch.full_like(safe, -1))


def goal_reset(env, env_ids, spec):
    """Reset event: goal (or first waypoint / target start) first, then the spawn on its component, then the rest."""
    from . import reach_runtime as _rr
    s = _state(env, spec)
    ids = _ilc.env_ids_tensor(env_ids, env.num_envs, env.device)
    if ids.numel() == 0:
        return
    s.rec_done[ids] |= s.t[ids] > 0  # an episode that ran has ended: the evaluator keeps its first one
    _tally(env, s, ids)
    n, dev = len(ids), env.device
    band = distance_band(env, spec)
    ok = _rr.reach_spawn_goal(env, ids, band).to(dev)
    goal = env._up_reach_goal[ids].to(dev)
    spawn = env._up_reach_spawn[ids].to(dev)
    robot = env.scene["robot"]
    if bool((~ok).any()):
        # No spawn on the goal's component inside the band: keep the reset's spawn and draw the goal around it; an env
        # that finds none keeps a goal it cannot reach (``placed`` False: it never arrives) and is counted.
        bad = (~ok).nonzero(as_tuple=False).squeeze(-1)
        here = _t(robot.data.root_pos_w)[ids[bad]]
        g2, ok2, _ = _rr.reach_sample(env, ids[bad], near_xy=here, dist_range=band, component=_component(env, here),
                                      plane="goal")
        g2 = g2.to(dev)
        goal[bad] = torch.where(ok2.to(dev).unsqueeze(-1), g2, here)
        spawn[bad] = here
        s.unplaced += int((~ok2).sum())
        s.placed[ids[bad]] = ok2.to(dev)
        s.placed[ids[ok]] = True
        # the spawn / goal this reset kept, not the sampler's placeholder (cell 0) for a row it did not find
        env._up_reach_goal[ids] = goal.to(env._up_reach_goal.device)
        env._up_reach_spawn[ids] = spawn.to(env._up_reach_spawn.device)
    else:
        s.placed[ids] = True
    pose = _ilc.root_pose_w(robot)[ids].clone()
    z0 = _ilc.default_root_state(robot)[ids, 2]
    pose[:, 0:2] = spawn[:, :2]
    pose[:, 2] = z0 + spawn[:, 2]
    _ilc.write_root_pose(robot, pose, env_ids=ids)
    _ilc.write_root_velocity(robot, torch.zeros((n, 6), device=dev), env_ids=ids)
    origins = getattr(env.scene, "env_origins", None)
    if origins is not None:
        origins[ids] = spawn.to(origins.dtype)
    s.wp[ids] = 0.0
    s.wp[ids, 0] = goal[:, :2]
    s.comp[ids] = _component(env, goal).to(dev)
    s.wp_i[ids] = 0
    s.wp_n[ids] = 1
    length = torch.linalg.norm(goal[:, :2] - spawn[:, :2], dim=-1)
    sub = spec["subtype"]
    if sub == "path":
        c_lo, c_hi = (int(v) for v in spec["waypoints"]["count"])
        count = torch.randint(c_lo, c_hi + 1, (n,), device=dev)
        gap = float(spec["waypoints"]["spacing_m"])
        prev, live = goal, torch.ones(n, dtype=torch.bool, device=dev)
        comp = _component(env, goal)
        for k in range(1, c_hi):
            nxt, okk, _ = _rr.reach_sample(env, ids, near_xy=prev, dist_range=(gap * (1 - SPACING_JITTER),
                                                                                 gap * (1 + SPACING_JITTER)),
                                           component=comp, plane="goal")
            nxt, okk = nxt.to(dev), okk.to(dev)
            live = live & okk & (count > k)
            s.wp[ids, k] = torch.where(live.unsqueeze(-1), nxt[:, :2], s.wp[ids, k - 1])
            length = length + torch.where(live, torch.linalg.norm(nxt[:, :2] - prev[:, :2], dim=-1), torch.zeros_like(length))
            s.wp_n[ids] += live.long()
            prev = torch.where(live.unsqueeze(-1), nxt, prev)
    if sub == "point" and spec.get("heading"):
        s.goal_yaw[ids] = (torch.rand(n, device=dev) * 2 - 1) * math.pi
    if sub == "moving":
        ang = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        speed = float(spec["target"]["speed_pct"]) / 100.0 * _forward_speed(env)
        s.tgt_vel[ids] = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * speed
    s.straight[ids] = length
    s.budget[ids] = torch.clamp(float(spec["timeout"]["per_m_s"]) * length, min=float(spec["timeout"]["floor_s"]))
    s.budget[ids] = torch.minimum(s.budget[ids], torch.full_like(s.budget[ids], float(spec["budget_s"]))) + float(spec["hold_s"])
    s.t[ids] = 0.0
    s.hold_t[ids] = 0.0
    s.inside[ids] = False
    s.arrived[ids] = False
    s.held[ids] = False
    s.hit[ids] = False
    s.ep_hit[ids] = False
    s.ep_clear[ids] = float("inf")
    s.broken[ids] = False
    s.paid[ids] = 0.0
    s.travelled[ids] = 0.0
    s.prev_xy[ids] = spawn[:, :2]
    s.rate[ids] = 0.0
    if s.prev_u is not None:
        s.prev_u[ids] = 0.0
    s.best[ids] = _goal_distance(env, s, ids, xy=spawn[:, :2])
    lo, hi = s.delay_range
    s.delay[ids] = torch.randint(lo, hi + 1, (n,), device=dev)
    enc = _encode(env, s, spec, noisy=True)[ids]
    s.ring[ids] = enc.unsqueeze(1).expand(-1, s.ring.shape[1], -1)
    s.pdelay[ids] = torch.randint(lo, hi + 1, (n,), device=dev)
    s.pring[ids] = _proprio(env, spec, noisy=True)[ids].unsqueeze(1).expand(-1, s.pring.shape[1], -1)
    _place_obstacles(env, ids, s, spec)


def _place_obstacles(env, ids, s, spec):
    """The obstacle pool's own reset event ran before this one, around the pose the robot had before its spawn was
    drawn: place the pool again around the spawn (its clearance now protects the real start), then park every active
    slot whose footprint covers a goal (reach distance + GOAL_KEEP_M), so no goal sits inside an obstacle."""
    manager = getattr(env, "event_manager", None)
    if manager is None:
        return
    try:
        cfg = manager.get_term_cfg(OBSTACLE_EVENT)
    except (KeyError, ValueError):  # no obstacle pool in this run
        return
    cfg.func(env, ids, **cfg.params)
    active = getattr(env, "_up_obs_active", None)
    if active is None:
        return
    dev = env.device
    keep = float(spec["reach_m"]) + GOAL_KEEP_M
    hide_z = float(cfg.func.__globals__.get("_UP_OBS_HIDE_Z", 300.0))
    live = torch.arange(s.wp.shape[1], device=dev).unsqueeze(0) < s.wp_n[ids].unsqueeze(1)
    for k, name in enumerate(cfg.params["names"]):
        asset = env.scene[name]
        pose = _ilc.root_pose_w(asset)[ids].clone()
        d = torch.linalg.norm(pose[:, None, :2] - s.wp[ids], dim=-1).masked_fill(~live, float("inf")).amin(dim=1)
        bad = active[ids, k].to(dev) & (d < float(env._up_obs_radius[k]) + keep)
        if not bool(bad.any()):
            continue
        pose[bad, 2] = hide_z + 3.0 * k
        _ilc.write_root_pose(asset, pose[bad], env_ids=ids[bad])
        active[ids[bad], k] = False


def _tally(env, s, ids):
    """Training telemetry: the episodes ending now (``ids`` that ran) are counted; every REPORT_EVERY env steps one
    ``[UnitPort][CMDMETRICS] nav.<metric>=v`` line reports their success share, mean time to goal and path efficiency
    over the successful ones, collision share and mean minimum clearance, then the counts restart."""
    if getattr(env, "_unitport_eval", False) or int(getattr(env, "common_step_counter", 0) or 0) == 0:
        return
    # An episode the non-finite guard cut (nonfinite_guard.py) is no navigation outcome; it is not counted.
    ran = ids[(s.t[ids] > 0) & ~s.broken[ids]]
    if ran.numel():
        ok = s.arrived[ran]
        n, succ = int(ran.numel()), int(ok.sum())
        s.tally_n += n
        s.tally_succ += succ
        s.tally["success_rate"] += float(succ)
        s.tally["collision_rate"] += float(s.ep_hit[ran].float().sum())
        s.tally["min_clearance"] += float(torch.clamp(s.ep_clear[ran], max=CLEARANCE_CAP_M).sum())
        if succ:
            s.tally["time_to_goal"] += float(s.t[ran][ok].sum())
            eff = s.straight[ran][ok] / torch.maximum(s.travelled[ran][ok], s.straight[ran][ok]).clamp(min=1e-6)
            s.tally["path_efficiency"] += float(eff.sum())
    step = int(env.common_step_counter)
    if step - s.reported_at < REPORT_EVERY or s.tally_n == 0:
        return
    s.reported_at = step
    per = {"success_rate": s.tally_n, "collision_rate": s.tally_n, "min_clearance": s.tally_n,
           "time_to_goal": s.tally_succ, "path_efficiency": s.tally_succ}
    parts = ["nav." + k + "=" + format(s.tally[k] / per[k], ".5f") for k in TELEMETRY if per[k]]
    s.tally = dict.fromkeys(TELEMETRY, 0.0)
    s.tally_n = s.tally_succ = 0
    print("[UnitPort][CMDMETRICS] " + " ".join(parts), flush=True)


def eval_begin(env):
    """The evaluator starts a measured window (after its env.reset()): every env's record is open again."""
    s = env._up_nav
    s.rec_done[:] = False
    s.rec_success[:] = False
    s.rec_collided[:] = False
    s.rec_t[:] = 0.0
    s.rec_eff[:] = 0.0
    s.rec_clear[:] = float("inf")


def _goal_xy(s):
    """(N, 2) the current goal: the current waypoint (a moving target's position)."""
    return s.wp[torch.arange(s.wp.shape[0], device=s.wp.device), s.wp_i]


def _goal_distance(env, s, ids=None, xy=None):
    if xy is None:
        xy = _t(env.scene["robot"].data.root_pos_w)[:, :2]
        if ids is not None:
            xy = xy[ids]
    g = _goal_xy(s) if ids is None else _goal_xy(s)[ids]
    return torch.linalg.norm(g - xy, dim=-1)


def _path_rest(s):
    """(N,) metres of a path beyond the current waypoint: the segments still ahead (0 for one goal)."""
    k = s.wp.shape[1]
    if k < 2:
        return torch.zeros(s.wp.shape[0], device=s.wp.device)
    seg = torch.linalg.norm(s.wp[:, 1:] - s.wp[:, :-1], dim=-1)
    j = torch.arange(k - 1, device=s.wp.device).unsqueeze(0)
    ahead = (j >= s.wp_i.unsqueeze(1)) & (j < (s.wp_n - 1).unsqueeze(1))
    return (seg * ahead).sum(-1)


def _target_error(env, s, spec, d):
    """How far the robot is from where it should be: the goal distance, or a moving target's follow error."""
    if spec["subtype"] == "moving":
        return (d - float(spec["target"]["follow_m"])).abs()
    return d


def _tick(env, spec):
    """Once per env step: arrival, progress, travel, collision and the episode record."""
    s = _state(env, spec)
    step = getattr(env, "common_step_counter", None)
    if step is not None and s.tick == step:
        return s
    s.tick = step
    dt = float(env.step_dt)
    pos, yaw, vel = _base(env)
    d = _goal_distance(env, s)
    err = _target_error(env, s, spec, d)
    reach = reach_now(env, spec)
    inside = err <= reach
    if spec["subtype"] != "moving":
        inside &= torch.linalg.norm(vel[:, :2], dim=-1) <= float(spec["still_mps"])
    if spec["subtype"] == "point" and spec.get("heading"):
        inside &= _wrap(s.goal_yaw - yaw).abs() <= float(spec["heading_tol_rad"])
    s.inside = inside
    s.t += dt
    s.hold_t = torch.where(inside, s.hold_t + dt, torch.zeros_like(s.hold_t))
    s.held = inside & (s.hold_t + 1e-6 >= float(spec["hold_s"]))
    s.arrived = s.held & (s.wp_i >= s.wp_n - 1) & s.placed
    gain = torch.clamp(torch.floor((s.best - d) / float(spec["progress_step_m"])), min=0.0)
    s.paid = gain
    s.best = s.best - gain * float(spec["progress_step_m"])
    # A non-finite world (reset by nonfinite_guard this step) adds no travel, no clearance and no record.
    fin = torch.isfinite(pos[:, :2]).all(-1)
    s.broken |= ~fin
    s.travelled += torch.where(fin, torch.linalg.norm(pos[:, :2] - s.prev_xy, dim=-1), torch.zeros_like(s.travelled))
    s.prev_xy = torch.where(fin.unsqueeze(-1), pos[:, :2], s.prev_xy).clone()
    s.hit = _collided(env, float(spec["contact_n"]))
    u = _upper(env)
    if u is not None:
        if s.prev_u is None or s.prev_u.shape != u.shape:
            s.prev_u = u.clone()
        s.rate = ((u - s.prev_u) ** 2).sum(-1)
        s.prev_u = u.clone()
    live = ~s.rec_done
    done_now = live & s.arrived & ~s.rec_success
    s.rec_success |= done_now
    s.rec_t = torch.where(done_now, s.t, s.rec_t)
    s.rec_eff = torch.where(done_now, s.straight / torch.maximum(s.travelled, s.straight).clamp(min=1e-6), s.rec_eff)
    s.rec_collided |= live & s.hit
    clear = clearance(env)
    seen = torch.isfinite(clear) & fin
    s.ep_hit |= s.hit
    s.ep_clear = torch.where(seen, torch.minimum(s.ep_clear, clear), s.ep_clear)
    s.rec_clear = torch.where(live & seen, torch.minimum(s.rec_clear, clear), s.rec_clear)
    return s


def _upper(env):
    """(N, D) the upper policy's squashed output (tanh of its action), or None outside a hierarchical run."""
    am = getattr(env, "action_manager", None)
    if am is None:
        return None
    try:
        term = am.get_term(LOWER_TERM)
    except (KeyError, ValueError, AttributeError):
        return None
    raw = getattr(term, "raw_actions", None)
    return None if raw is None else torch.tanh(raw)


def _collided(env, threshold):
    from . import task_react as _react
    sensors = getattr(env.scene, "sensors", {}) or {}
    names = [k for k in ("obstacle_contact", _react.SCENE_OBSTACLE_SENSOR) if k in sensors]
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in names:
        hit |= _react._pushed(env, name, threshold)
    return hit


def clearance(env):
    """(N,) metres to the nearest obstacle (pool slot or scene wall), capped at CLEARANCE_CAP_M; the cap when the run
    has neither."""
    from . import task_react as _react
    return _react.obstacle_clearance(env, max_value=CLEARANCE_CAP_M).to(torch.float32)


def goal_step(env, env_ids, spec):
    """Interval event (every env step, after the resets): advance waypoints, move the target, push the observation."""
    s = _state(env, spec)
    _tick(env, spec)
    advance = s.held & (s.wp_i < s.wp_n - 1)
    if bool(advance.any()):
        s.wp_i = torch.where(advance, s.wp_i + 1, s.wp_i)
        s.hold_t = torch.where(advance, torch.zeros_like(s.hold_t), s.hold_t)
        s.held = s.held & ~advance
        s.best = torch.where(advance, _goal_distance(env, s), s.best)
    if spec["subtype"] == "moving":
        _move_target(env, s)
    enc = _encode(env, s, spec, noisy=True)
    s.ring = torch.cat([enc.unsqueeze(1), s.ring[:, :-1]], dim=1)
    s.pring = torch.cat([_proprio(env, spec, noisy=True).unsqueeze(1), s.pring[:, :-1]], dim=1)


def _move_target(env, s):
    """The target moves on: on the reach plane, on its start's component and, on a built-in terrain, inside the env's
    own tile; where the next step would leave them it turns (90-270 deg) and waits a step."""
    from . import reach_runtime as _rr
    dt = float(env.step_dt)
    nxt = s.wp[:, 0] + s.tgt_vel * dt
    grid = getattr(getattr(env.scene, "terrain", None), "unitport_reach", None)
    if grid is not None:
        idx = grid.index(nxt.to(grid.device))
        safe = idx.clamp(min=0)
        okc = (idx >= 0) & grid.goal[safe]
        comp = s.comp.to(grid.device)
        okc &= (comp < 0) | (grid.labels[safe] == comp)
        zone = _rr.env_zone(env, torch.arange(env.num_envs, device=grid.device)) if grid.zone_of is not None else None
        if zone is not None:
            okc &= grid.zone_of[safe] == zone.to(grid.device)
        okc = okc.to(env.device)
        if bool((~okc).any()):
            turn = math.pi * (0.5 + torch.rand(env.num_envs, device=env.device))
            c, sn = torch.cos(turn), torch.sin(turn)
            v = s.tgt_vel
            rot = torch.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1]], dim=-1)
            s.tgt_vel = torch.where(okc.unsqueeze(-1), v, rot)
            nxt = torch.where(okc.unsqueeze(-1), nxt, s.wp[:, 0])
    s.wp[:, 0] = nxt


# ---------------------------------------------------------------- observations
def _encode(env, s, spec, noisy):
    """(N, nav_goal_width(spec)) the goal in the base yaw frame: unit direction + log(distance + 1) per goal row, then
    the goal heading cos / sin (point with heading), the next waypoint (path) or the target velocity (moving)."""
    pos, yaw, _vel = _base(env)
    rows = torch.arange(env.num_envs, device=env.device)
    sigma = float(spec.get("goal_noise_m") or 0.0) if noisy else 0.0

    def cell(xy):
        if sigma > 0:
            xy = xy + torch.randn_like(xy) * sigma
        rel = _to_yaw(xy - pos[:, :2], yaw)
        d = torch.linalg.norm(rel, dim=-1, keepdim=True)
        return torch.cat([rel / d.clamp(min=1e-6), torch.log1p(d)], dim=-1)

    parts = [cell(s.wp[rows, s.wp_i])]
    sub = spec["subtype"]
    if sub == "point" and spec.get("heading"):
        e = _wrap(s.goal_yaw - yaw)
        parts.append(torch.stack([torch.cos(e), torch.sin(e)], dim=-1))
    if sub == "path":
        parts.append(cell(s.wp[rows, torch.minimum(s.wp_i + 1, s.wp_n - 1)]))
    if sub == "moving":
        parts.append(_to_yaw(s.tgt_vel, yaw))
    out = torch.cat(parts, dim=-1)
    if out.shape[1] != nav_goal_width(spec):
        raise RuntimeError(f"Navigation goal observation has {out.shape[1]} values, its layout {nav_goal_width(spec)}")
    return out


def _rotate_inverse(q, v):
    """World (N, 3) vectors in the frame of canonical (x, y, z, w) quaternions."""
    xyz, w = q[:, :3], q[:, 3:4]
    return v * (2.0 * w ** 2 - 1.0) - torch.cross(xyz, v, dim=-1) * w * 2.0 + xyz * (xyz * v).sum(-1, keepdim=True) * 2.0


def _proprio(env, spec, noisy):
    """(N, 9) base linear velocity (m/s), angular velocity (rad/s) and projected gravity in the base frame; with
    ``noisy``, each block plus uniform noise of its spec.proprio_noise half-width."""
    d = env.scene["robot"].data
    q = _ilc.quat_from_sim(_t(d.root_quat_w))
    lin = _t(d.root_lin_vel_w)[:, :3]
    ang = _t(d.root_ang_vel_w)[:, :3]
    down = torch.zeros_like(lin)
    down[:, 2] = -1.0
    out = torch.cat([_rotate_inverse(q, lin), _rotate_inverse(q, ang), _rotate_inverse(q, down)], dim=-1)
    if noisy:
        half = spec.get("proprio_noise") or {}
        scale = torch.cat([torch.full((n,), float(half.get(k) or 0.0), device=out.device) for k, n in PROPRIO_BLOCKS])
        out = out + (torch.rand_like(out) * 2.0 - 1.0) * scale
    return out


def proprio(env, spec):
    """Policy: the upper's proprioception (base velocity, angular velocity, projected gravity), noisy and delayed by
    its episode's own 0-2 upper steps."""
    s = _state(env, spec)
    return s.pring[torch.arange(env.num_envs, device=env.device), s.pdelay.clamp(max=s.pring.shape[1] - 1)]


def last_action(env, spec):
    """Policy and critic: the upper policy's previous action as it output it (the frozen action term's raw input)."""
    raw = getattr(env.action_manager.get_term(LOWER_TERM), "raw_actions", None)
    if raw is None:
        raise RuntimeError("Navigation: the upper's last action needs the frozen lower policy's action term")
    return raw


def goal_observation(env, spec):
    """Policy: the goal as the upper policy sees it -- noisy and delayed by its episode's 0-2 upper steps."""
    s = _state(env, spec)
    return s.ring[torch.arange(env.num_envs, device=env.device), s.delay.clamp(max=s.ring.shape[1] - 1)]


def time_left(env, spec):
    """Policy: (N, 1) the share of the episode's goal budget still left."""
    s = _state(env, spec)
    return torch.clamp((s.budget - s.t) / s.budget.clamp(min=1e-6), 0.0, 1.0).unsqueeze(-1)


def goal_exact(env, spec):
    """Critic: the goal noise-free and undelayed, the time left, the obstacle clearance (m, capped) and the exact
    proprioception (task_nav_proprio without noise or delay)."""
    s = _state(env, spec)
    return torch.cat([_encode(env, s, spec, noisy=False), time_left(env, spec), clearance(env).unsqueeze(-1),
                      _proprio(env, spec, noisy=False)], dim=-1)


# ---------------------------------------------------------------- rewards (per env, weighted by the reward manager)
def progress(env, spec):
    """Each ``progress_step_m`` the best distance to the goal improves, once."""
    return _tick(env, spec).paid


def reach(env, spec):
    """Closeness to the goal on two scales: the loose reach distance and the one in force (each 1 at the goal); a path
    adds the segments still ahead, so only its last waypoint scores 1."""
    s = _tick(env, spec)
    err = _target_error(env, s, spec, _goal_distance(env, s)) + _path_rest(s)
    loose, now = float(spec["reach_loose_m"]), max(reach_now(env, spec), 1e-3)
    return 0.5 * (1.0 / (1.0 + (err / loose) ** 2) + 1.0 / (1.0 + (err / now) ** 2))


def hold(env, spec):
    """1 on every step the robot is inside the reach distance and still (the arrival hold)."""
    return _tick(env, spec).inside.float()


def heading(env, spec):
    """Inside the loose reach distance: closeness of the base yaw to the goal yaw (1 aligned, 0 opposite)."""
    s = _tick(env, spec)
    _pos, yaw, _vel = _base(env)
    near = _goal_distance(env, s) <= float(spec["reach_loose_m"])
    return near.float() * 0.5 * (1.0 + torch.cos(_wrap(s.goal_yaw - yaw)))


def follow(env, spec):
    """Moving target: closeness of the distance to ``follow_m`` (1 on it, 0.5 one reach distance off)."""
    s = _tick(env, spec)
    err = _target_error(env, s, spec, _goal_distance(env, s))
    return 1.0 / (1.0 + (err / max(float(spec["reach_m"]), 1e-3)) ** 2)


def action_rate(env, spec):
    """Squared change of the upper policy's squashed output since the previous env step."""
    return _tick(env, spec).rate


def backward(env, spec):
    """Backward speed in the base yaw frame (m/s; 0 going forward)."""
    _pos, yaw, vel = _base(env)
    return torch.clamp(-_to_yaw(vel[:, :2], yaw)[:, 0], min=0.0)


def lateral(env, spec):
    """Sideways speed in the base yaw frame (m/s)."""
    _pos, yaw, vel = _base(env)
    return _to_yaw(vel[:, :2], yaw)[:, 1].abs()


def collision(env, spec):
    """1 on every step a robot body pushes on an obstacle."""
    return _tick(env, spec).hit.float()


def failure(env, spec):
    """1 on the step an episode ends in failure (any termination that is not a time-out or an arrival)."""
    tm = getattr(env, "termination_manager", None)
    if tm is None:
        return torch.zeros(env.num_envs, device=env.device)
    return tm.terminated.float()


# ---------------------------------------------------------------- terminations
def reached_done(env, spec):
    """Success: the last goal held for ``hold_s`` (a truncation)."""
    return _tick(env, spec).arrived


def timeout_done(env, spec):
    """The episode's goal budget is spent (a truncation): max(floor, per metre x path length) + hold time."""
    s = _tick(env, spec)
    return s.t + 1e-6 >= s.budget


def collision_done(env, spec):
    return _tick(env, spec).hit


# ---------------------------------------------------------------- evaluator reads (episode records)
def episode_record(env):
    """{success, time_to_goal, path_efficiency, collided, min_clearance} per env for the evaluated window's first
    episode (a running one counts as not reached; its time is its budget)."""
    s = getattr(env, "_up_nav", None)
    if s is None:
        return None
    return dict(success=s.rec_success.float(), time_to_goal=torch.where(s.rec_success, s.rec_t, s.budget),
                path_efficiency=torch.where(s.rec_success, s.rec_eff, torch.zeros_like(s.rec_eff)),
                collided=s.rec_collided.float(), min_clearance=s.rec_clear)
