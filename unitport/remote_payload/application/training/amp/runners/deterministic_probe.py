"""Bounded actor-mean measurements between completed AMP updates.

The training environment is reset afterwards; partial training episodes are
discarded by the caller. Optimizers, rollout/replay buffers and normalizers are
never called. Observation noise and domain randomization remain those of the
training environment: deterministic describes the actor, not the simulator.
"""
from __future__ import annotations

import json
import time
import random
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from application.training.amp.utils.torch_bridge import as_torch, normalize_obs


COMMANDS = (
    ("stand", (0., 0., 0.)), ("forward", (.6, 0., 0.)),
    ("backward", (-.5, 0., 0.)), ("left", (0., .3, 0.)),
    ("right", (0., -.3, 0.)), ("turn_left", (0., 0., .6)),
    ("turn_right", (0., 0., -.6)),
)


def weighted_reward_contributions(task, style, lerp, motion_tag_ids):
    """Actual stochastic mix inputs, including task-only movement routing.

These are per-step means before the final mixed-reward safety clamp, not
current lerp multiplied by historical episode returns from older schedules.
"""
    task_part, style_part = lerp * task, (1.0 - lerp) * style
    if motion_tag_ids is not None:
        task_only = motion_tag_ids.reshape(task.shape) == -2
        task_part = torch.where(task_only, task, task_part)
        style_part = torch.where(task_only, 0., style_part)
    return torch.stack((task_part.mean(), style_part.mean()))


def read_training_observations(env, device):
    """Refresh policy, privileged and AMP state after a real environment reset."""
    manager = getattr(env.unwrapped, "observation_manager", None)
    critic = None
    if manager is not None:
        groups = manager.compute()
        policy = normalize_obs(groups["policy"])
        if "critic" in groups:
            critic = normalize_obs(groups["critic"])
    else:
        policy = normalize_obs(env.get_observations())
        if hasattr(env, "get_privileged_observations"):
            privileged = env.get_privileged_observations()
            if privileged is not None:
                critic = normalize_obs(privileged)
    amp = normalize_obs(env.get_amp_observations())
    return tuple(value.to(device).clone() for value in
                 (policy, critic if critic is not None else policy, amp))


def _restore_attribute(obj, name, previous, existed):
    if existed:
        setattr(obj, name, previous)
    else:
        delattr(obj, name)


def _contact_carriers(env, sensor):
    """Use declared contact feet, never infer calf/ankle names from a model."""
    frames = getattr(env, "unitport_amp_foot_frames", None)
    if frames:
        names = [frames[leg]["body_name"] for leg in ("FL", "FR", "RL", "RR")]
    else:
        names = None
        rewards = getattr(env.unwrapped.cfg, "rewards", None)
        if rewards is not None:
            for name in dir(rewards):
                if not (name == "gait" or name.startswith("gait__") or
                        name == "feet_air_time" or name.startswith("feet_air_time__")):
                    continue
                config = getattr(rewards, name)
                params = getattr(config, "params", {})
                sensor_cfg = params.get("sensor_cfg")
                declared = getattr(sensor_cfg, "body_names", None)
                if isinstance(declared, (list, tuple)) and declared:
                    names = list(declared)
                    break
        if names is None:
            return None
    if len(names) != len(set(names)) or any(n not in sensor.body_names for n in names):
        raise ValueError(f"Deterministic probe contact carriers disagree with sensor: {names}")
    return names, [sensor.body_names.index(name) for name in names]


@torch.inference_mode()
def run_probe(runner, iteration, *, warmup_steps=100, measurement_steps=500):
    """Return (report, refreshed observations), or (unsupported report, None).

Reset both before and after measurement. Freeze curriculum during all probe
    resets, restore the training step counter and RNG only after the final reset
    and fresh observation read. This is an explicit episode boundary, not an
    attempt to snapshot and restore an incomplete physics state.

    Match the rollout's inference context: environment terms may own persistent
    tensors first allocated during collection and update those tensors in place.
    no_grad alone does not permit writing such inference tensors.
"""
    env = runner.env
    raw = env.unwrapped
    manager = getattr(raw, "command_manager", None)
    names = list(getattr(manager, "active_terms", [])) if manager is not None else []
    report = {"iteration": int(iteration), "actor": "deterministic_mean",
              "iteration_convention": "zero-based completed update, matching model_<iteration>.pt filename",
              "best_checkpoint_basis": "stochastic_episode_reward",
              "warmup_steps": warmup_steps, "measurement_steps": measurement_steps,
              "rows": []}
    if "base_velocity" not in names:
        return dict(report, status="unsupported", reason="no base_velocity command"), None
    term = manager.get_term("base_velocity")
    if not hasattr(term, "_recompute_active_mask") or not hasattr(term, "_command"):
        return dict(report, status="unsupported", reason="no fixed movement predicate interface"), None
    if warmup_steps < 0 or measurement_steps <= 0:
        raise ValueError("Probe needs nonnegative warmup and positive measurement steps")
    actor = runner.alg.actor_critic
    robot = raw.scene["robot"]
    device = torch.device(runner.device)
    n = int(raw.num_envs)
    requested = torch.tensor([v for _, v in COMMANDS], device=device)
    groups = torch.arange(n, device=device) % len(COMMANDS)
    fixed = requested[groups]
    sensors = getattr(raw.scene, "sensors", {})
    sensor = sensors.get("contact_forces")
    carriers = _contact_carriers(env, sensor) if sensor is not None else None
    report["foot_contact_carriers"] = carriers[0] if carriers else []
    report["foot_metrics"] = "available" if carriers else "unavailable: no declared contact feet"
    report["step_dt"] = float(raw.step_dt)
    report["warmup_seconds"] = warmup_steps * float(raw.step_dt)
    report["measurement_seconds"] = measurement_steps * float(raw.step_dt)
    report["command_range_membership"] = "not verified; these fixed diagnostic targets may be outside authored training support"
    report["method"] = "actor mean; fixed commands; training observation noise and domain randomization retained"
    report["contact_method"] = "force > 1 N after at least 3 consecutive airborne control steps"
    existed = "compute" in vars(term)
    original = vars(term).get("compute")
    curriculum = getattr(raw, "curriculum_manager", None)
    curriculum_existed = curriculum is not None and "compute" in vars(curriculum)
    curriculum_original = vars(curriculum).get("compute") if curriculum is not None else None
    old_step = getattr(raw, "common_step_counter", None)
    training = actor.training
    py_rng, np_rng = random.getstate(), np.random.get_state()
    sums = torch.zeros((n, 3), device=device)
    errors = torch.zeros_like(sums)
    failed = torch.zeros(n, dtype=torch.bool, device=device)
    warmup_failed = torch.zeros_like(failed)
    foot_count = len(carriers[0]) if carriers else 0
    air_steps = torch.zeros((n, foot_count), dtype=torch.long, device=device)
    touchdowns = torch.zeros_like(air_steps)

    def fixed_compute(self, dt):
        self._command[:] = fixed
        self._recompute_active_mask()

    def reset_actor(dones):
        if getattr(actor, "is_recurrent", False):
            actor.reset(dones)

    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        term.compute = MethodType(fixed_compute, term)
        if curriculum is not None:
            curriculum.compute = lambda *args, **kwargs: None
        try:
            actor.eval()
            env.reset()
            reset_actor(torch.ones(n, dtype=torch.bool, device=device))
            fixed_compute(term, raw.step_dt)
            obs, _, _ = read_training_observations(env, device)
            for step in range(warmup_steps + measurement_steps):
                if not torch.allclose(term.command, fixed):
                    raise RuntimeError("Deterministic probe command changed during measurement")
                result = env.step(actor.act_inference(obs))
                obs = normalize_obs(result[0]).to(device)
                if len(result) == 4:
                    dones = as_torch(result[2]).bool().reshape(n)
                elif len(result) == 5:
                    dones = (as_torch(result[2]).bool() | as_torch(result[3]).bool()).reshape(n)
                else:
                    raise ValueError(f"Unsupported probe step arity: {len(result)}")
                reset_actor(dones)
                # Auto-reset observations may have sampled fresh commands.
                # Reassert and recompute policy obs before the next action.
                if dones.any():
                    fixed_compute(term, raw.step_dt)
                    obs, _, _ = read_training_observations(env, device)
                timeouts = as_torch(raw.termination_manager.time_outs).bool().reshape(n)
                fallen = dones & ~timeouts
                if step < warmup_steps:
                    warmup_failed |= fallen
                    continue
                failed |= fallen
                velocity = torch.cat((as_torch(robot.data.root_lin_vel_b)[:, :2],
                                      as_torch(robot.data.root_ang_vel_b)[:, 2:3]), dim=1)
                if not torch.isfinite(velocity).all():
                    raise ValueError("Nonfinite body velocity in deterministic probe")
                sums += velocity
                errors += (velocity - fixed).abs()
                if carriers:
                    contact = as_torch(sensor.data.net_forces_w)[:, carriers[1]].norm(dim=-1) > 1.0
                    touchdowns += contact & (air_steps >= 3) & ~dones[:, None]
                    air_steps = torch.where(contact | dones[:, None], 0, air_steps + 1)
            for i, (name, _) in enumerate(COMMANDS):
                mask = groups == i
                count = int(mask.sum())
                if not count:
                    continue
                stable = mask & ~failed & ~warmup_failed
                row = {"direction": name, "command": requested[i].tolist(), "envs": count,
                       "survived_fraction": float(stable.sum()) / count,
                       "mean_velocity_all": (sums[mask].mean(0) / measurement_steps).tolist(),
                       "mae_all": (errors[mask].mean(0) / measurement_steps).tolist()}
                if stable.any():
                    row["mean_velocity"] = (sums[stable].mean(0) / measurement_steps).tolist()
                    row["mae"] = (errors[stable].mean(0) / measurement_steps).tolist()
                    if carriers:
                        row["each_foot_touchdowns"] = touchdowns[stable].float().mean(0).tolist()
                        row["all_feet_cycling_fraction"] = float((touchdowns[stable] >= 2).all(1).float().mean())
                report["rows"].append(row)
            report["status"] = "measured"
        finally:
            _restore_attribute(term, "compute", original, existed)
            if old_step is not None:
                raw.common_step_counter = old_step
            try:
                env.reset()
                reset_actor(torch.ones(n, dtype=torch.bool, device=device))
                refreshed = read_training_observations(env, device)
                if hasattr(env, "_pre_step_amp_obs"):
                    env._pre_step_amp_obs = refreshed[2].clone()
            finally:
                if curriculum is not None:
                    _restore_attribute(curriculum, "compute", curriculum_original, curriculum_existed)
                actor.train(training)
                random.setstate(py_rng)
                np.random.set_state(np_rng)
    return report, refreshed


#: What the probe costs, so the decision below can be stated rather than felt.
#: Measured 2026-09-15 on a 4096-env Go2 AMP run: the default 100+500 steps add
#: about 28 SECONDS to an iteration boundary, during which nothing was printed —
#: so the run read as frozen, three separate times, and was reported as a hang.
#: The cost is real and the silence was the defect.
PROBE_DEFAULT_STEPS = 500
#: Warmup is DERIVED, not a fourth knob: it exists to let the fixed command
#: settle before anything is measured, and one fifth of the measurement is the
#: ratio the original 100/500 already used.
PROBE_WARMUP_FRACTION = 0.2


def probe_plan(runner, iteration, total):
    """``(run_it, why)`` — whether this iteration gets a probe, and in words.

    THE DEFAULT IS THE LAST ITERATION AND NOTHING ELSE (user ruling
    2026-09-15). The probe used to run at every `save_interval` boundary, which
    on a 1000-iteration run is ten stalls of half a minute each, and its value
    is highest at exactly one moment: just before the policy is exported, which
    is the policy a person will actually deploy. An interval is available for
    watching the deterministic policy DRIFT during training, and it is the
    user's to ask for.

    `probe_interval` is independent of `save_interval` on purpose. They used to
    be the same number by accident of where the call sat, so "how often do I
    checkpoint" and "how often do I stop to measure" could not be answered
    separately — and the expensive one was being driven by the cheap one.
    """
    cfg = getattr(runner, "cfg", None) or {}
    if not bool(cfg.get("probe_enabled", True)):
        return False, "off"
    final = total is not None and iteration >= int(total) - 1
    if final:
        return True, "the last iteration before export"
    try:
        interval = int(cfg.get("probe_interval", 0) or 0)
    except (TypeError, ValueError):
        interval = 0
    if interval > 0 and iteration > 0 and iteration % interval == 0:
        return True, f"every {interval} iterations"
    return False, ""


def record_probe(runner, iteration, total=None, **kwargs):
    """Persist and expose the same measured values to the run log and curves.

    SAYS WHAT IT IS ABOUT TO DO, and that is not decoration. This pauses
    training for tens of seconds and prints nothing while it runs; measured,
    that silence was read as a hung process three times, and once it was
    reported as a dead run with the GPU stuck. A line before and a line after
    cost nothing and turn a freeze into a step.
    """
    go, why = probe_plan(runner, iteration, total)
    if not go:
        return None
    cfg = getattr(runner, "cfg", None) or {}
    try:
        steps = int(cfg.get("probe_steps", PROBE_DEFAULT_STEPS) or PROBE_DEFAULT_STEPS)
    except (TypeError, ValueError):
        steps = PROBE_DEFAULT_STEPS
    steps = max(1, steps)
    kwargs.setdefault("measurement_steps", steps)
    kwargs.setdefault("warmup_steps", max(0, int(steps * PROBE_WARMUP_FRACTION)))
    n_env = int(getattr(getattr(runner, "env", None), "num_envs", 0) or 0)
    print(
        f"[UnitPort][DETERMINISTIC] measuring the deterministic policy "
        f"({why}): {len(COMMANDS)} fixed commands over "
        f"{kwargs['warmup_steps']} + {kwargs['measurement_steps']} steps"
        + (f" on {n_env} environments" if n_env else "")
        + ". Training is paused for this and resumes by itself; the next "
          "iteration line may be a while.",
        flush=True)
    started = time.time()
    report, refreshed = run_probe(runner, iteration, **kwargs)
    report["seconds"] = round(time.time() - started, 2)
    report["reason"] = why
    mean_reward = getattr(runner, "_last_mean_reward", float("nan"))
    report["stochastic_mean_episode_reward"] = float(mean_reward) if np.isfinite(mean_reward) else None
    print("[UnitPort][DETERMINISTIC] " + json.dumps(report, allow_nan=False), flush=True)
    for row in report["rows"]:
        writer = getattr(runner, "writer", None)
        if writer is not None:
            for axis, value in zip(("vx", "vy", "yaw"), row["mean_velocity_all"]):
                writer.add_scalar(f"Deterministic/{row['direction']}/{axis}", value, iteration)
            writer.add_scalar(f"Deterministic/{row['direction']}/survived_fraction", row["survived_fraction"], iteration)
    if runner.log_dir is not None:
        with (Path(runner.log_dir) / "deterministic_probe.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, allow_nan=False) + "\n")
    runner._last_deterministic_probe = report
    # The same sentence a person can read, beside the machine-parseable line
    # above: which way it went and how long it cost.
    moved = [r for r in report.get("rows", [])
             if r.get("direction") != "stand"
             and max(abs(v) for v in (r.get("mean_velocity_all") or [0.0])) > 0.05]
    print(
        f"[UnitPort][DETERMINISTIC] done in {report['seconds']}s — "
        f"{len(moved)} of {len(report.get('rows', []))} commands produced "
        f"motion above 0.05. Training resumes.",
        flush=True)
    return refreshed
