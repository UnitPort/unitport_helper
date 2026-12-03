"""Record the effective training state and preserve Isaac Lab episode statistics."""
from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path

from application.training.amp.utils.torch_bridge import as_torch


def report_evaluation_file(path, note=print):
    """Consume the persisted post-training evaluation and surface its limits."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    count = int(result["eval_episodes"])
    reward = float(result["mean_reward"])
    length = float(result["mean_episode_length"])
    if count <= 0 or not math.isfinite(reward) or not math.isfinite(length):
        raise ValueError("Post-training evaluation has no finite completed-episode summary")
    summary = {
        "actor": "deterministic_mean" if result["deterministic"] else "stochastic",
        "episodes": count, "mean_reward": reward, "mean_episode_length": length,
        "scope": "episode reward only; use periodic deterministic probe for command tracking and foot cycling",
    }
    note("[UnitPort][EVAL][SUMMARY] " + json.dumps(summary, allow_nan=False))
    return summary


def snapshot_episode_statistics(infos):
    """Copy reset statistics now: simulator buffers may change on the next step."""
    values = dict(infos.get("episode", {}))
    values.update(infos.get("log", {}))
    result = {}
    for name, value in values.items():
        if isinstance(value, Real):
            result[name] = float(value)
        else:
            tensor = as_torch(value).detach()
            if tensor.numel():
                result[name] = float(tensor.float().mean().item())
    return result


def mean_episode_statistics(samples):
    """Average each reported key over its samples, without inventing missing zeros."""
    totals, counts = {}, {}
    for sample in samples:
        for name, value in sample.items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in sorted(totals)}


def write_startup_diagnostics(env, log_dir, joint_names_by_ir=None):
    """Audit live names and effective reset values for both PPO and AMP."""
    from application.training.isaac_lab import il_compat
    from application.training.isaac_lab.joint_order_capture import resolve_articulation_joint_order

    base = env.unwrapped
    robot = base.scene["robot"]
    order = resolve_articulation_joint_order(base)
    names = list(robot.joint_names)
    role_map = dict(joint_names_by_ir or {})
    missing = sorted(set(role_map.values()) - set(names))
    if missing or len(set(role_map.values())) != len(role_map):
        raise ValueError(f"IR joint mapping does not match the live robot: missing={missing}, mapping={role_map}")
    if len(set(names)) != len(names):
        raise ValueError(f"Live robot has duplicate joint names: {names}")
    default_pos = as_torch(robot.data.default_joint_pos)[0].detach().cpu().tolist()
    if len(default_pos) != len(names):
        raise ValueError("Live default joint positions and joint names have different lengths")
    report = {
        "joint_order": order,
        "joint_names_by_ir": role_map,
        "default_joint_pos_by_name": dict(zip(names, default_pos)),
        "configured_root_pos": list(base.cfg.scene.robot.init_state.pos),
        "default_root_state": as_torch(il_compat.default_root_state(robot))[0].detach().cpu().tolist(),
        "root_pos_relative_to_env": (
            as_torch(robot.data.root_pos_w)[0] - as_torch(base.scene.env_origins)[0]
        ).detach().cpu().tolist(),
        "joint_pos_by_name": dict(zip(names, as_torch(robot.data.joint_pos)[0].detach().cpu().tolist())),
        "solver_joint_parameters": {
            field: {
                name: str(value) if field == "joint_effort_limits" and math.isinf(value) else value
                for name, value in zip(names, as_torch(getattr(robot.data, field))[0].detach().cpu().tolist())
            }
            for field in ("joint_stiffness", "joint_damping", "joint_armature", "joint_effort_limits")
        },
        "physics_dt": float(base.cfg.sim.dt),
        "decimation": int(base.cfg.decimation),
        "control_dt": float(base.step_dt),
        "max_episode_steps": int(base.max_episode_length),
        "terminations": list(base.termination_manager.active_terms),
    }
    path = Path(log_dir) / "training_startup.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("[UnitPort][STARTUP] " + json.dumps(report, allow_nan=False), flush=True)
    return report
