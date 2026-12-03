# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Vendored into UnitPort from:
#   custom_mods/archives/AMP_for_hardware/rsl_rl/rsl_rl/runners/amp_on_policy_runner.py
# See src/system/training/amp/algorithms/discriminator.py for the full
# BSD-3 header (Copyright 2021 NVIDIA / ETH Zurich / Nikita Rudin).
#
# Changes from upstream:
#   - Imports the UnitPort-vendored AMPDiscriminator, Normalizer, and
#     AMPPPO (all under src.system.training.amp.*) instead of the
#     AMP_for_hardware rsl_rl fork's copies.
#   - ActorCritic and VecEnv are still pulled from the system rsl_rl
#     (Isaac venv) so we inherit whatever Isaac Lab ships.
#   - The rollout inner loop reads the pre-step and corrected-post-step
#     amp_obs from ``infos["amp"]`` as produced by our
#     AmpRslRlVecEnvWrapper (see §4.amp_backend.vec_env_wrapper), rather
#     than calling ``env.get_amp_observations()`` twice per step. This
#     is the clean-room reconciliation with our wrapper contract.
#   - Heavy rsl_rl imports are deferred to __init__ so this module can
#     be *loaded* from the main venv (tests) even though it cannot be
#     *instantiated* there.

"""AMP-flavored on-policy runner — top-level training loop.

Responsibilities
----------------
1. Build the actor_critic, AMPDiscriminator, Normalizer, and AMPPPO
   from the compiled config.
2. Drive rollout / compute_returns / update for each iteration.
3. Log to TensorBoard + stdout.
4. Save / load checkpoints (actor, discriminator, optimizer, normalizer).

Only usable inside the Isaac Sim venv. Main-venv tests may import this
module (the heavy rsl_rl imports are deferred) but MUST NOT instantiate
``AMPOnPolicyRunner``.
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from application.training.amp.utils.torch_bridge import (
    as_torch,
    normalize_obs,
    torch_device,
)

from application.training.amp.algorithms.rsl_amp_ppo import AMPPPO
from application.training.amp.algorithms.actor_critic import ActorCritic
from application.training.amp.algorithms.discriminator import AMPDiscriminator
from application.training.amp.utils.normalizer import Normalizer


# Per-step reward magnitude bound applied at the runner boundary.
#
# Background: Isaac Lab's stock L2 reward terms (lin_vel_z_l2, joint_acc_l2,
# joint_torques_l2, ang_vel_xy_l2, base_height) are proportional to state
# squared and have no intrinsic ceiling. Under a rare physics instability
# (contact blow-up, NaN state, reset-time pose with high actuator gains) a
# single env's per-step task reward can spike to thousands — which in turn
# produces GAE returns in the 1e5+ range, poisons the value-function target,
# and drives Value function loss to 1e6+ for many iterations while the critic
# tries to unlearn the outlier. Mean task reward jumps from O(1) to O(1e4)
# for the iteration where the affected episode completes.
#
# The previous guard clamped only the *mixed* reward at ±1e4, which still
# let 24 rollout steps stack into 2e5-magnitude returns. We tighten it to
# ±50 per step and apply it to the raw task and style rewards *before*
# mixing, so both the training signal and the logged buffers are bounded.
#
# ±50 is deliberately generous: nominal per-step task_r during normal
# walking is in roughly [-5, +3] and legitimate failure-mode penalties
# (falling, slipping) peak around -30/step. 50 gives ≈ 1.5× headroom on
# legitimate signal while still catching physics explosions that otherwise
# reach 1e3 - 1e6 per step.
_REWARD_CLAMP_PER_STEP: float = 50.0


# MOVED to `application.training.amp.utils.torch_bridge.normalize_obs`
# (2026-09-13), unchanged. It was private here while the post-training
# eval in `il_train_launcher` needed exactly the same coercion and did not
# have it: `_obs, _ = env.get_observations()` unpacked a
# (num_envs, num_obs) tensor and died with "too many values to unpack
# (expected 2)" on every run with more than two environments. A second
# copy over there would have been a second opinion about an API this
# docstring has already measured five shapes of, so the implementation
# moved to the shim both modules import and the old name stays an alias --
# every call site below is untouched.
from application.training.amp.runners.deterministic_probe import record_probe
from application.training.amp.share_curriculum import (
    ShareSchedule, TaskProgressMeter, spec_from_legacy,
)
from application.training.amp.algorithms.actor_critic import adapt_value_heads



_normalize_obs = normalize_obs


# ---------------------------------------------------------------------------
# Reward sanitization
# ---------------------------------------------------------------------------

_REWARD_CLAMP_WARNED: Dict[str, int] = {}


def _sanitize_reward(r, *, tag: str, bound: float = _REWARD_CLAMP_PER_STEP):
    """Scrub NaN/Inf and clamp per-step rewards to ``[-bound, +bound]``.

    Applied to ``task_r`` and ``style_r`` before they enter mixing, GAE,
    or the episodic logging deques. See ``_REWARD_CLAMP_PER_STEP`` for
    the rationale behind the default bound.

    Emits a one-per-tag warning the first time any element is actually
    clipped, so a user can see on stdout when the runner is papering
    over a physics instability rather than silently masking it.
    """
    r = torch.nan_to_num(r, nan=0.0, posinf=bound, neginf=-bound)
    if tag not in _REWARD_CLAMP_WARNED:
        over = bool(torch.any(torch.abs(r) > bound).item())
        if over:
            max_mag = float(torch.max(torch.abs(r)).item())
            print(
                f"[UnitPort][AMP][WARN] {tag!r} per-step reward exceeded "
                f"±{bound} (max |r|={max_mag:.2f}) — clamping to protect "
                f"the value function. This usually indicates a physics "
                f"instability (L2 penalty blow-up, NaN state, or runaway "
                f"reset). Lower actuator gains / tighten termination "
                f"thresholds if this warning persists. (printed once per tag)",
                flush=True,
            )
            _REWARD_CLAMP_WARNED[tag] = 1
    return torch.clamp(r, min=-bound, max=bound)


def _resolve_step_dt(env) -> float:
    """The env's control step in seconds, which the style reward is scaled by.

    Isaac Lab's RewardManager multiplies every task term by ``step_dt``
    (``value * weight * dt``), so a task weight is a rate per SECOND and one
    control step pays ``weight * 0.02``. The discriminator's style reward is
    computed here, per step, and must be put on the same footing or the mix
    ``(1-l)*style + l*task`` is a mix of two different units.

    MEASURED, NOT HYPOTHESISED (Go2 AMP, 2026-10-16, run go2-amp-82dffde0):
    without the factor the episode sums were style 1539 vs task 19.7, a task
    share of ~1.3% at ``task_reward_lerp = 0.5`` -- the policy ignored its
    commands and stood. The Isaac Lab reference (engineai_rl_lab
    ``algorithms/amp.py``: ``style = step_dt * style_reward_scale * f(d)``)
    applies exactly this factor; the legged_gym references reach the same
    balance by multiplying their task scales by dt instead.

    No silent default: a fallback of 1.0 is the defect this function removes.
    """
    for e in (env, getattr(env, "unwrapped", None), getattr(env, "env", None)):
        if e is None:
            continue
        try:
            dt = float(getattr(e, "step_dt"))
        except (AttributeError, TypeError, ValueError):
            continue
        if dt > 0.0 and dt == dt and dt != float("inf"):
            return dt
    raise AttributeError(
        "AMPOnPolicyRunner: cannot determine the env control step. Tried "
        "env.step_dt, env.unwrapped.step_dt and env.env.step_dt; the style "
        "reward cannot be put on the task reward's per-second scale without it."
    )


def _resolve_env_dim(env, attrs, group_key=None):
    """Resolve a dimension (obs / actions) from a VecEnv across rsl_rl versions.

    Tries each name in *attrs* via ``getattr`` first (rsl_rl 1.x style),
    then falls back to:
      1. ``env.observation_space`` / ``env.action_space`` shape lookup
      2. ``env.unwrapped.observation_manager.group_obs_dim[group_key]``
         (Isaac Lab 2.x style — only for obs, requires group_key)

    Returns ``None`` when nothing matches; callers handle the fallback.
    """
    for name in attrs:
        val = getattr(env, name, None)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass

    # Fall through to gym Spaces
    if "obs" in attrs[0] or "observation" in attrs[0]:
        space = getattr(env, "observation_space", None)
        if space is not None:
            try:
                shape = getattr(space, "shape", None)
                if shape is not None and len(shape) > 0:
                    return int(shape[-1])
                # Dict space — pick the named group
                if hasattr(space, "spaces") and group_key:
                    sub = space.spaces.get(group_key)
                    if sub is not None and hasattr(sub, "shape"):
                        return int(sub.shape[-1])
            except Exception:
                pass
    else:
        space = getattr(env, "action_space", None)
        if space is not None:
            shape = getattr(space, "shape", None)
            if shape is not None and len(shape) > 0:
                try:
                    return int(shape[-1])
                except Exception:
                    pass

    # Last resort: query the underlying ManagerBasedRLEnv directly
    if group_key is not None:
        try:
            inner = getattr(env, "unwrapped", env)
            obs_mgr = getattr(inner, "observation_manager", None)
            if obs_mgr is not None:
                group_dims = getattr(obs_mgr, "group_obs_dim", {}) or {}
                dim = group_dims.get(group_key)
                if dim is not None:
                    if hasattr(dim, "__iter__"):
                        return int(list(dim)[-1])
                    return int(dim)
        except Exception:
            pass

    return None


def _resolve_num_obs(env) -> int:
    """Find policy-side obs dimension. Hard-error if all heuristics fail."""
    dim = _resolve_env_dim(
        env,
        attrs=["num_obs", "obs_dim", "observation_dim"],
        group_key="policy",
    )
    if dim is None or dim <= 0:
        raise AttributeError(
            "AMPOnPolicyRunner: cannot determine the policy obs dim from "
            "the env. Tried env.num_obs / env.obs_dim / env.observation_dim, "
            "env.observation_space.shape, and "
            "env.unwrapped.observation_manager.group_obs_dim['policy']."
        )
    return dim


def _resolve_num_actions(env) -> int:
    """Find action dim. Hard-error if all heuristics fail."""
    dim = _resolve_env_dim(env, attrs=["num_actions", "action_dim"])
    if dim is None or dim <= 0:
        raise AttributeError(
            "AMPOnPolicyRunner: cannot determine the action dim from the env. "
            "Tried env.num_actions / env.action_dim and env.action_space.shape."
        )
    return dim


def _resolve_num_envs(env) -> int:
    """Find num_envs. Hard-error if missing — fundamental for batching."""
    n = getattr(env, "num_envs", None)
    if n is None:
        try:
            n = int(env.unwrapped.scene.num_envs)
        except Exception:
            pass
    if n is None or n <= 0:
        raise AttributeError(
            "AMPOnPolicyRunner: cannot determine env.num_envs."
        )
    return int(n)


def owner_term(env):
    """The velocity command term when the env draws ONE Task category per episode (G8 owner mode), else None.

    Owner mode is a fact of the built env (``UnitportEpisodeOwnerCommand`` carries ``owner_onehot``), so the AMP
    runner and the RSI event read it from there rather than from a second launch flag that could disagree."""
    inner = env.unwrapped if hasattr(env, "unwrapped") else env
    try:
        term = inner.command_manager.get_term("base_velocity")
    except Exception:  # noqa: BLE001 - an env without the velocity term has no owners
        return None
    return term if hasattr(term, "owner_onehot") and hasattr(term, "_owner") else None


def amp_owned_items(term, owned_ids) -> List[int]:
    """Indices of the sampler items the AMP member trains (training_pipeline_design.md §4.4 item 1).

    ``owned_ids`` is the compiled ``PPORunnerCfg.amp_owned_items`` (the pipeline's owners of the AMP member). A gait
    channel (``<item>__<gait>``) belongs to the item it was split from."""
    from application.training.amp.tag_router import GROUP_SEP
    owned = {str(i) for i in owned_ids}
    return [i for i, row in enumerate(term.cfg.items)
            if str(row["id"]) in owned or str(row["id"]).split(GROUP_SEP)[0] in owned]


def gate_style_to_owned(term, owned, tags, weights, tag_b, weight_b, fill) -> None:
    """In owner mode an env whose item in force belongs to another category leaves the discriminator: NO_REFERENCE
    tag (task reward only, dropped from the discriminator batch), no second reference, no style share to fill. The
    item in force is the episode owner, except a state-triggered owner out of its phase (new_task_design.md §R.10.8)."""
    from application.training.amp.tag_router import NO_REFERENCE_TAG_ID
    owner = getattr(term, "_active_item", None)
    owner = (term._owner if owner is None else owner).to(tags.device)
    mine = torch.zeros_like(owner, dtype=torch.bool)
    for index in owned:
        mine |= owner == int(index)
    other = (owner >= 0) & ~mine
    if not bool(other.any()):
        return
    tags[other] = NO_REFERENCE_TAG_ID
    weights[other] = 0.0
    if tag_b is not None:
        tag_b[other] = NO_REFERENCE_TAG_ID
    if weight_b is not None:
        weight_b[other] = 0.0
    if fill is not None:
        fill[other] = 0.0


def check_discriminator_columns(loaded, registry, path) -> None:
    """A full resume keeps the discriminator, so its movement columns must be this canvas's, in order.

    An IF branch is a column of its own (project_upgrade_design.md §20.4): adding, removing or reordering IF rows
    changes the network's input, and so does a checkpoint written before columns were recorded when this canvas
    routes branches. Refused by name, before the weights are touched."""
    now = list(registry.id_to_name) if registry is not None else []
    saved = loaded.get("amp_tags") if isinstance(loaded, dict) else None
    if saved is None:
        branches = [n for n in now if "~" in n]
        if branches:
            raise RuntimeError(
                f"[AMP] {path!r} was saved before IF branches existed, and this canvas trains the branch "
                f"reference(s) {branches}: the discriminator cannot carry over. Start a new run, or use Start "
                f"Point load_mode='warm_start_actor' to keep only the policy.")
        return
    if list(saved) != now:
        gone = [n for n in saved if n not in now]
        new = [n for n in now if n not in saved]
        raise RuntimeError(
            f"[AMP] {path!r} scores motions against other references than this canvas (removed {gone or 'none'}, "
            f"added {new or 'none'}{', reordered' if not gone and not new else ''}): the discriminator cannot carry "
            f"over. Start a new run, or use Start Point load_mode='warm_start_actor' to keep only the policy.")


def _resolve_actor_critic_classes():
    """Return the vendored UnitPort actor-critic classes.

    Originally this helper iterated rsl_rl import paths trying to find
    the moving ``ActorCritic`` class across versions. Modern rsl_rl 2.x
    dropped that god-class entirely (see the diagnostic dump in any
    pre-vendor commit's error message — only ``CNN``, ``MLP``, ``RNN``,
    ``GaussianDistribution``, etc. survive). Rather than chase rsl_rl's
    moving target, UnitPort now ships the AMP_for_hardware-style
    ``ActorCritic`` in-tree at ``amp/algorithms/actor_critic.py``. The
    helper kept its name + signature so the runner constructor below
    didn't need to change.

    缺口① — ``ActorCriticRecurrent`` is now vendored
    (``amp/algorithms/actor_critic_recurrent.py``): a GRU/LSTM actor + MLP
    critic that lights up the dormant ``is_recurrent`` branches in
    ``rsl_amp_ppo.py`` / ``rollout_storage.py``. The runner cfg sets
    ``policy_class_name = "ActorCriticRecurrent"`` + rnn params when the
    canvas's il_policy_network picks a recurrent type.
    """
    from application.training.amp.algorithms.actor_critic_recurrent import (
        ActorCriticRecurrent,
    )
    return ActorCritic, ActorCriticRecurrent


class AMPOnPolicyRunner:
    """Orchestrates an AMP-PPO training run on a VecEnv-compatible env.

    Parameters
    ----------
    env:
        ``AmpRslRlVecEnvWrapper`` instance (or any env that exposes
        ``num_amp_obs``, ``get_amp_observations()``, and returns
        ``infos["amp"] = {"obs", "obs_next"}`` from ``step()``).
    train_cfg:
        Runner configuration dict. Expected shape mirrors the AMP_for_
        hardware format — ``runner`` / ``algorithm`` / ``policy`` sub-
        dicts. The launcher builds this from AMPConfig + AlgorithmConfig.
    amp_data:
        ``MotionAmpData`` from :mod:`application.training.amp.data_provider`.
    log_dir:
        Where to write TensorBoard events and checkpoints. ``None``
        disables logging (useful for sanity tests).
    device:
        Torch device.
    """

    def _update_curriculum(self, it: int) -> None:
        """Dispatch per-iter curriculum scalars.

        Resolves each enabled dimension's value at the current iter
        and applies it to the right target:

        - ``entropy_coef`` → mutates ``self.alg.entropy_coef`` directly
          (mutable float attribute; value_at uses the runner's cached
          baseline so consecutive calls lerp against the original PPO
          hyperparam, not the previous iter's override).

        - Every other dimension → routed through
          :meth:`AmpRslRlVecEnvWrapper.apply_curriculum_scales` which
          knows how to mutate Isaac Lab's command_manager /
          action_manager / termination_manager / observation_manager.

        The first call per training session logs exactly which
        dimensions are active so the run log tells an operator what to
        expect without having to grep the generated config.
        """
        scales: Dict[str, float] = {}
        entropy_target: Optional[float] = None

        for dim, sched in self._curriculum.items():
            alpha = min(1.0, float(it) / float(sched["ramp_iters"]))
            resolved = sched["start"] + (sched["end"] - sched["start"]) * alpha
            if dim == "entropy_coef":
                entropy_target = float(resolved)
            else:
                scales[dim] = float(resolved)

        if entropy_target is not None and hasattr(self.alg, "entropy_coef"):
            self.alg.entropy_coef = entropy_target

        if scales and hasattr(self.env, "apply_curriculum_scales"):
            try:
                applied = self.env.apply_curriculum_scales(scales)
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"[UnitPort][Curriculum] apply_curriculum_scales "
                    f"raised {type(exc).__name__}: {exc}. Dropping this "
                    f"iter's command/action/termination/obs scalars.",
                    stacklevel=2,
                )
                applied = {k: False for k in scales}
        else:
            applied = {k: False for k in scales}

        if not self._curriculum_logged_start:
            self._curriculum_logged_start = True
            parts: List[str] = []
            for dim, sched in self._curriculum.items():
                status = "ok"
                if dim != "entropy_coef" and not applied.get(dim, False):
                    status = "no-op"
                parts.append(
                    f"{dim}: {sched['start']:.3g}→{sched['end']:.3g}/"
                    f"{sched['ramp_iters']} ({status})"
                )
            print(
                f"[UnitPort][Curriculum] iter={it} "
                + " | ".join(parts),
                flush=True,
            )

    def _mix_coefficients(self, lerp, task_r, motion_tag_ids):
        """``(c_task, c_style)`` per env for this step: ``mixed = c_task * task + c_style * style``.

        ``c_task = l + (1 - l) * fill``: the style share no reference covers (a direction with no clip) is paid
        as task reward, so ``fill == 1`` is the pure-task shape of a NO_REFERENCE env and ``fill == 0`` (every env
        outside direction matching) leaves the mix at ``l``. ``c_style = 1 - l``. A NO_REFERENCE env (tag -2) is
        pure task: 1 / 0. The same pair weighs the two value heads' advantages (CS-D4), so the mix the policy is
        paid and the mix it is trained towards cannot disagree.
        """
        lerp = float(lerp)
        c_task = torch.full_like(task_r, lerp)
        c_style = torch.full_like(task_r, 1.0 - lerp)
        fill = getattr(self, "_motion_task_fill", None)
        if fill is not None:
            c_task = c_task + (1.0 - lerp) * fill.reshape(task_r.shape).to(task_r.dtype)
        if motion_tag_ids is not None:
            task_only = motion_tag_ids.reshape(task_r.shape) == -2
            c_task = torch.where(task_only, torch.ones_like(c_task), c_task)
            c_style = torch.where(task_only, torch.zeros_like(c_style), c_style)
        return c_task, c_style

    def _blend_second_reference(self, style_r, pre_obs, next_obs):
        """Mix in the second reference for headings that sit between two.

        The first pass has already been scaled by ``w_a``; this adds
        ``w_b * style_b``, and ``w_a + w_b == 1`` on exactly the envs that have
        a second reference (``w_b == 0`` everywhere else, so every other env is
        untouched and a canvas with no blended heading pays the same as before).

        TWO PASSES, ONE-HOT EACH. Conditioning the discriminator on a SOFT
        mixture instead would be cheaper by one forward pass and wrong: the
        expert side is always a one-hot movement, so a soft policy-side vector
        is a feature that separates policy from expert on its own, which is the
        blindness the conditioning work was built to remove.
        """
        refs = [(getattr(self, "_motion_tag_b", None), getattr(self, "_motion_style_weights_b", None))]
        # An IF branch fading into another adds up to two more one-hot passes (project_upgrade_design.md §20.4).
        refs += list(getattr(self, "_motion_refs_extra", None) or [])
        for k, (tag_b, w_b) in enumerate(refs):
            if tag_b is None or w_b is None or not bool((w_b > 0).any()):
                continue
            style_b, _ = self.alg.discriminator.predict_amp_reward(
                pre_obs, next_obs,
                normalizer=self.alg.amp_normalizer,
                tag_ids=tag_b,
            )
            if style_b.dim() > style_r.dim():
                style_b = style_b.squeeze(-1)
            style_b = _sanitize_reward(style_b, tag="style_r_b" if k == 0 else f"style_r_{k + 1}",
                                       bound=self._reward_clamp_per_step)
            style_r = style_r + style_b * w_b.reshape(style_r.shape)
        return style_r

    def _compute_motion_tag_ids(self) -> Optional[torch.Tensor]:
        """Resolve each env's current velocity command → task id.

        Returns a ``(num_envs,)`` int64 tensor on ``self.device``, or
        ``None`` if the runner wasn't configured with task_items (in
        which case ``process_env_step`` falls back to legacy uniform
        sampling — a -1 tag is written into the replay buffer).

        Fast path: caches the command_manager accessor so each call is
        a single attribute read + a pure-Python point-in-box check.
        """
        if self._tag_registry is None:
            return None
        # A composite pipeline forces the routing that reads the sampler's own masks: the command-box router below
        # would tag another category's env by its command alone and feed it to the discriminator.
        owned_ids = self.cfg.get("amp_owned_items")
        owners = owner_term(self.env) if owned_ids is not None else None
        if owners is not None or any(getattr(item, "activation", None) for item in self._task_items):
            from application.training.amp.tag_router import runtime_motion_routing
            inner = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
            # Still: a command inside the Task's Idle buffer on every channel is standing (its Still
            # clip, or the task reward alone); the router reads the buffer from the command term (D22).
            extras = []
            tags, weights, tag_b, weight_b, fill = runtime_motion_routing(
                inner.command_manager, self._task_items, self._tag_registry, extras=extras)
            if owners is not None:
                if getattr(self, "_amp_owned", None) is None:
                    self._amp_owned = amp_owned_items(owners, owned_ids)
                    if not self._amp_owned:
                        raise RuntimeError(f"[UnitPort][AMP] the AMP member owns {list(owned_ids)!r}, which names no "
                                           f"category of this env: its discriminator would train on nothing")
                gate_style_to_owned(owners, self._amp_owned, tags, weights, tag_b, weight_b, fill)
                gone = tags == -2
                extras = [(torch.where(gone, torch.full_like(t, -2), t), torch.where(gone, torch.zeros_like(w), w))
                          for t, w in extras]
            # IF branches fading into each other: the references past the second, one pass each.
            self._motion_refs_extra = extras
            self._motion_style_weights = weights
            # The style share no reference covers (a direction with no clip) returns to
            # the task reward rather than diluting it; zero everywhere else.
            self._motion_task_fill = fill
            # A heading BETWEEN two referenced ones carries both, weighted by
            # where it sits between them. The pair is kept apart rather than
            # folded into one soft conditioning vector: the expert side is
            # always a one-hot movement, so a soft policy-side vector would let
            # the discriminator separate policy from expert on the conditioning
            # alone. Two passes, one-hot each, mixed afterwards.
            self._motion_tag_b = tag_b
            self._motion_style_weights_b = weight_b
            return tags

        # Lazy-resolve the command accessor on first call. We try two
        # Isaac Lab API surfaces because the command_manager location
        # has shifted across Isaac Lab releases.
        if self._cmd_accessor_cached is False:
            acc = None
            try:
                inner = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
                cm = getattr(inner, "command_manager", None)
                if cm is not None and hasattr(cm, "get_command"):
                    acc = lambda: cm.get_command("base_velocity")  # noqa: E731
            except Exception:
                acc = None
            self._cmd_accessor_cached = acc
            if acc is None:
                print(
                    "[UnitPort][AMP][WARN] command_manager not accessible; "
                    "tag routing disabled. Falling back to uniform expert "
                    "sampling.",
                    flush=True,
                )

        acc = self._cmd_accessor_cached
        if acc is None:
            return None

        try:
            cmd = acc()  # (num_envs, >=3) tensor
        except Exception:
            return None

        from application.training.amp.tag_router import command_to_tag_id_batch
        tag_ids_np = command_to_tag_id_batch(
            cmd, self._task_items, self._tag_registry
        )
        return torch.as_tensor(
            tag_ids_np, dtype=torch.int64, device=self.device
        )

    def __init__(
        self,
        env,
        train_cfg: Dict[str, Any],
        amp_data,
        log_dir: Optional[str] = None,
        device: str = "cpu",
        task_items: Optional[Sequence[Any]] = None,
        unitport_curriculum: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """
        Parameters
        ----------
        task_items:
            Optional ordered list of ``TaskItem``-shaped objects
            (``.id``, ``.motion_tag``, ``.command_ranges``,
            ``.clip_ref``). When provided, the runner builds a
            command-conditioned AMP sampling path: each env's current
            velocity command → task id → expert sub-buffer. When
            ``None`` or empty, the runner falls back to the legacy
            uniform expert sampling (preserves existing behaviour for
            any call site that doesn't know about task_items).
        unitport_curriculum:
            Optional UnitPort cold-start curriculum dict compiled from
            the canvas (see :class:`IsaacLabConfigCompiler`._unitport_
            curriculum_cfg). Shape: ``{dimension_name: {"start": float,
            "end": float, "ramp_iters": int}}``. Dispatched at the top
            of each outer iter via :meth:`_update_curriculum`. Empty /
            ``None`` = no curriculum (every dimension uses its static
            baseline value).
        """
        # Deferred rsl_rl imports — only succeed inside Isaac venv.
        # ``ActorCritic`` lives at one of two paths depending on the
        # rsl_rl version:
        #   - rsl_rl 1.x  (AMP_for_hardware fork era):
        #         from rsl_rl.modules import ActorCritic
        #   - rsl_rl 2.x  (current Isaac Lab default):
        #         from rsl_rl.modules.actor_critic import ActorCritic
        # The 2.x version stopped re-exporting at the package root, so
        # the legacy path raises ImportError. Try both, in newest-first
        # order so production setups don't pay for the fallback.
        ActorCritic, ActorCriticRecurrent = _resolve_actor_critic_classes()
        from torch.utils.tensorboard import SummaryWriter as _SW  # noqa: F401

        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self._top_train_cfg = train_cfg  # kept for staged training dispatch
        self.device = torch_device(device)
        self.env = env
        self._style_step_dt = _resolve_step_dt(env)

        # ── Defensive env attribute reads ──
        # The vendored AMP_for_hardware runner was written against the
        # rsl_rl 1.x VecEnv contract which exposed direct attributes:
        #   num_obs, num_actions, num_privileged_obs, num_envs,
        #   include_history_steps, dof_pos_limits, episode_length_buf,
        #   max_episode_length, get_observations,
        #   get_privileged_observations, reset, step
        #
        # Modern Isaac Lab's ``RslRlVecEnvWrapper`` (and our subclass
        # ``AmpRslRlVecEnvWrapper``) exposes ONLY: ``num_envs``,
        # ``device``, ``observation_space``, ``action_space``. The
        # legacy direct dim attributes are gone — they're now derived
        # from the obs manager's group dims.
        #
        # _resolve_num_obs / _resolve_num_actions / _resolve_num_envs
        # try every known path to extract these dims, raising a clear
        # error when all fail. _resolve_env_dim with group_key="critic"
        # finds the privileged obs dim if a "critic" group exists.
        num_obs_local = _resolve_num_obs(self.env)
        num_actions_local = _resolve_num_actions(self.env)
        num_envs_local = _resolve_num_envs(self.env)
        # Cache them so the rest of the runner doesn't have to re-resolve.
        self._num_obs = num_obs_local
        self._num_actions = num_actions_local
        self._num_envs = num_envs_local

        # Privileged (critic) obs — None means symmetric AC (critic uses
        # the same obs vector as the actor). RolloutStorage handles None
        # by skipping the privileged_observations buffer entirely.
        num_privileged_obs = _resolve_env_dim(
            self.env,
            attrs=["num_privileged_obs", "num_critic_obs"],
            group_key="critic",
        )
        if num_privileged_obs is not None:
            num_critic_obs = num_privileged_obs
        else:
            num_critic_obs = num_obs_local

        # ``policy_class_name`` is a string from the runner cfg dict
        # (e.g. "ActorCritic" / "ActorCriticRecurrent"). Resolve it
        # against the locally-imported class objects above instead of
        # ``eval()``-ing into module globals — eval would fail because
        # the names live inside this method's scope, not module scope.
        _local_classes = {
            "ActorCritic": ActorCritic,
            "ActorCriticRecurrent": ActorCriticRecurrent,
        }
        policy_class_name = self.cfg["policy_class_name"]
        actor_critic_class = _local_classes.get(policy_class_name)
        if actor_critic_class is None:
            raise ValueError(
                f"AMPOnPolicyRunner: unknown policy_class_name "
                f"{policy_class_name!r}. Known: {list(_local_classes)}"
            )
        if getattr(self.env, "include_history_steps", None) is not None:
            num_actor_obs = num_obs_local * int(self.env.include_history_steps)
        else:
            num_actor_obs = num_obs_local

        actor_critic = actor_critic_class(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions_local,
            **self.policy_cfg,
        ).to(self.device)

        # ── Optional preload to burn expert transitions into memory ──
        # The default ``num_preload_transitions = 2_000_000`` from
        # AMP_for_hardware was sized for their multi-clip dog dataset
        # (~50k frames). For our typical 6-clip pool of ~240 frames
        # this is gross overkill — and even with the vectorised
        # MotionClip._sample_amp_obs_batch path the preload still does
        # 2M numpy lookups. Print a sentinel so the user can see what's
        # happening (otherwise looks like Isaac Sim is hanging) and
        # report elapsed time.
        preload_n = int(self.cfg.get("amp_num_preload_transitions", 0))
        if preload_n > 0 and hasattr(amp_data, "preload_transitions"):
            print(
                f"[UnitPort][AMP] Preloading {preload_n:,} expert AMP "
                f"transitions from {amp_data.num_motions} clip(s)…",
                flush=True,
            )
            _t0 = time.time()
            amp_data.preload_transitions(preload_n)
            print(
                f"[UnitPort][AMP] Preload done in {time.time() - _t0:.1f}s "
                f"(observation_dim={amp_data.observation_dim}).",
                flush=True,
            )

        # ── Command-conditioned AMP sampling setup ──
        # When task_items is provided, build a {task_id → tag_id}
        # registry and partition ``amp_data.clips`` into per-tag
        # sub-buffers. From this point the env's current command is
        # threaded every step into ``process_env_step`` so the disc
        # sees expert transitions drawn from the matching sub-buffer.
        # If task_items is missing/empty, ``self._tag_registry`` stays
        # None and the runner preserves the legacy uniform-sampling
        # path end-to-end.
        self._task_items = list(task_items) if task_items else []
        self._tag_registry = None
        if self._task_items:
            from application.training.amp.tag_router import build_tag_registry
            try:
                self._tag_registry = build_tag_registry(self._task_items)
                amp_data.initialize_sub_buffers(
                    self._task_items,
                    self._tag_registry,
                    num_preload_transitions=preload_n,
                )
            except Exception as exc:
                if any(getattr(item, "activation", None) for item in self._task_items):
                    raise RuntimeError("reference-conditioned AMP initialization failed") from exc
                print(
                    f"[UnitPort][AMP][WARN] command-conditioned sampling "
                    f"init failed ({exc}); falling back to uniform expert "
                    f"sampling.",
                    flush=True,
                )
                self._tag_registry = None
        # Motion Signals (project_upgrade_design.md §20.4): the IF rows switching at a clip's end, or reading its
        # progress, need each branch clip's length, and the loaded clips are here.
        if self._tag_registry is not None and any(
                (getattr(t, "activation", None) or {}).get("type") == "branch" for t in self._task_items):
            from application.training.isaac_lab.motion_signal_runtime import branch_clip_durations
            inner = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
            try:
                msig_term = inner.command_manager.get_term("motion_signals")
            except Exception as exc:  # noqa: BLE001 - a branch item without its evaluator routes nothing
                raise RuntimeError("[UnitPort][AMP] the style motions route IF branches and the env has no "
                                   "motion_signals command term; recompile the canvas") from exc
            msig_term.set_clip_durations(branch_clip_durations(self._task_items, amp_data.clips))
        if self.cfg.get("amp_owned_items") is not None and self._tag_registry is None:
            # Uniform expert sampling tags no env, so every other member's episode would reach the discriminator.
            raise RuntimeError("[UnitPort][AMP] a composite pipeline's AMP member needs reference-conditioned "
                               "sampling (task items), and none was built")

        amp_normalizer = Normalizer(amp_data.observation_dim)

        # THE DISCRIMINATOR IS CONDITIONED ON THE MOVEMENT. Its extra input
        # columns are the tag registry built a few lines above, in tag-id
        # order, so the same integer means the same movement to the router,
        # to `sample_tagged`, and to the network. An empty registry (a canvas
        # whose items declare no activation) leaves the disc unconditioned,
        # which is the pre-existing shape and the pre-existing behaviour.
        _disc_tags = tuple(self._tag_registry.id_to_name) if self._tag_registry else ()
        discriminator = AMPDiscriminator(
            input_dim=amp_data.observation_dim * 2,
            amp_reward_coef=self.cfg["amp_reward_coef"],
            hidden_layer_sizes=self.cfg["amp_discr_hidden_dims"],
            device=self.device,
            task_reward_lerp=self.cfg.get("amp_task_reward_lerp", 0.0),
            logit_clamp_max=float(self.cfg.get("amp_discr_logit_clamp_max", 4.0)),
            user_overrides_file=str(self.cfg.get("amp_disc_overrides_file", "") or ""),
            tag_names=_disc_tags,
        ).to(self.device)
        print(
            f"[UnitPort][AMP] discriminator input = {amp_data.observation_dim * 2} "
            f"obs + {len(_disc_tags)} movement column(s) "
            f"{list(_disc_tags) if _disc_tags else '(unconditioned)'}",
            flush=True,
        )
        print(
            f"[UnitPort][AMP] style reward = amp_reward_coef x score x step_dt "
            f"({self.cfg['amp_reward_coef']} x score x {self._style_step_dt:g} s)",
            flush=True,
        )
        # Per-step reward clamp — read once into runner state so all four
        # call sites use the same Canvas-supplied bound. Was previously
        # the module-level _REWARD_CLAMP_PER_STEP constant.
        self._reward_clamp_per_step = float(
            self.cfg.get("amp_reward_clamp_per_step", _REWARD_CLAMP_PER_STEP)
        )

        # min_std — lower bound on the actor noise std. Without this, the
        # KL-adaptive LR schedule can push std upward (observed 2.09 in a
        # crashed Go2 AMP run) while its downward moves are also unbounded,
        # letting std decay past numerical stability when training finally
        # converges. A scalar default of 0.05 is safe across assets; canvas
        # configs that specify ``min_normalized_std`` still get the exact
        # per-DoF fraction-of-range behaviour via the dof_pos_limits branch.
        cfg_min_std = self.cfg.get("min_normalized_std", 0.05)
        if hasattr(self.env, "dof_pos_limits") and self.env.dof_pos_limits is not None:
            min_std = (
                torch.tensor(cfg_min_std, device=self.device)
                * torch.abs(
                    self.env.dof_pos_limits[:, 1] - self.env.dof_pos_limits[:, 0]
                )
            )
        else:
            # No per-DoF range info — apply the scalar directly.
            min_std = torch.tensor(float(cfg_min_std), device=self.device)

        self.alg = AMPPPO(
            actor_critic=actor_critic,
            discriminator=discriminator,
            amp_data=amp_data,
            amp_normalizer=amp_normalizer,
            device=self.device,
            min_std=min_std,
            **self.alg_cfg,
        )

        self.num_steps_per_env = int(self.cfg["num_steps_per_env"])
        self.save_interval = int(self.cfg["save_interval"])

        # Cache the command-manager accessor. Resolved lazily on first
        # use so runners that wrap mock envs (tests) don't crash at
        # init time.
        self._cmd_accessor_cached: Any = False  # sentinel: not-yet-resolved

        # ── Task share curriculum (training_design.md Part 5) ──
        # ONE schedule decides `l` every iteration; the legacy lerp fields reach it only through the one conversion.
        raw_share = self.cfg.get("amp_share_schedule")
        if raw_share:
            share_spec = json.loads(raw_share) if isinstance(raw_share, str) else dict(raw_share)
            if self.cfg.get("amp_lerp_schedule"):
                print("[UnitPort][SHARE] both a Task share schedule and a legacy lerp schedule arrived; the Task "
                      "share schedule is used and the lerp schedule is ignored", flush=True)
        else:
            share_spec = spec_from_legacy(self.cfg.get("amp_lerp_schedule", "") or "", "",
                                          float(self.cfg.get("amp_task_reward_lerp", 0.0)))
        self._share_spec = share_spec
        self._share = ShareSchedule.from_spec(share_spec)
        plan = self.cfg.get("amp_share_eval_plan")
        if isinstance(plan, str) and plan:
            from application.training.isaac_lab.evaluator import parse_eval_plan
            plan = parse_eval_plan(plan)
        self._share_plan = plan or None
        self._share_meter = TaskProgressMeter(share_spec, self._share_plan, num_envs=num_envs_local)
        self._share_progress: Optional[float] = None
        self._share_status = self._share.status
        self._share_disc_acc: Optional[float] = None
        self._share_resume_notice: Optional[str] = None
        self._stage_idx = 0
        self._current_training_mode = "AMP_PPO"
        self._first_act_logged = False
        self.alg.discriminator.task_reward_lerp = float(self._share.l)
        print(
            f"[UnitPort][SHARE] schedule mode={self._share.mode} measure={self._share_meter.measure} "
            f"l0={self._share.l:.4f} criteria={len(self._share_meter.criteria)} "
            f"reward_terms={len(self._share_meter.reward_terms)}",
            flush=True,
        )

        # ── UnitPort cold-start curriculum (command/action/entropy/term/obs) ──
        # ``unitport_curriculum`` is a dict of dimension → schedule spec
        # supplied by the launcher (from the generated config's
        # UNITPORT_CURRICULUM constant). Dimensions absent from the dict
        # are treated as disabled. We snapshot the algorithm's baseline
        # entropy_coef here so the entropy schedule resolves against a
        # fixed reference instead of compounding across iters — matching
        # the behaviour of the stage-schedule path further below.
        self._curriculum: Dict[str, Dict[str, float]] = {}
        if unitport_curriculum:
            for dim, spec in unitport_curriculum.items():
                if not isinstance(spec, dict):
                    continue
                try:
                    self._curriculum[str(dim)] = {
                        "start": float(spec["start"]),
                        "end": float(spec["end"]),
                        "ramp_iters": max(1, int(spec.get("ramp_iters", 1))),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
        self._curriculum_entropy_baseline = float(
            getattr(self.alg, "entropy_coef", 0.0) or 0.0
        )
        self._curriculum_logged_start = False

        # ``num_privileged_obs`` may be None — RolloutStorage's
        # ``privileged_observations`` buffer is then skipped (see the
        # ``if privileged_obs_shape[0] is not None:`` branch in the
        # vendored rollout_storage.py).
        self.alg.init_storage(
            num_envs_local,
            self.num_steps_per_env,
            [num_actor_obs],
            [num_privileged_obs],   # may be None — handled downstream
            [num_actions_local],
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        _, _ = self.env.reset()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def learn(
        self, num_learning_iterations: int, init_at_random_ep_len: bool = False
    ) -> None:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore

        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

        # ── Staged training dispatch ──
        # When the top-level train_cfg carries a stage_schedule, the runner
        # iterates through stages in order. V2 (StageSwitchNode) carries a
        # full train_pipe per stage; V1 (legacy Trainer-embedded) carries
        # parameter overrides only.
        _top_cfg = getattr(self, "_top_train_cfg", None)
        if _top_cfg and isinstance(_top_cfg.get("stage_schedule"), dict):
            sched = _top_cfg["stage_schedule"]
            # H0 default lock — defensive re-check at the final consumer
            # boundary so a hand-built train_cfg cannot bypass the
            # launcher decoder + spec_compiler populate guards.
            from application.training.training_spec import (
                validate_stage_schedule_dict_h0,
            )
            validate_stage_schedule_dict_h0(sched)
            stages = sched.get("stages", [])
            if isinstance(stages, list) and stages:
                version = int(sched.get("version", 1))
                if version >= 2:
                    self._learn_staged_v2(stages, sched, init_at_random_ep_len)
                else:
                    self._learn_staged(stages, sched, init_at_random_ep_len)
                return

        if init_at_random_ep_len and hasattr(self.env, "episode_length_buf"):
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # ``get_observations`` API drift across rsl_rl versions:
        #   rsl_rl 1.x  → returns a single tensor
        #   rsl_rl 2.x  → returns a tuple ``(obs_tensor, extras_dict)``
        # Handle both. Modern Isaac Lab's RslRlVecEnvWrapper is on the
        # 2.x contract, so this normally takes the second branch.
        # ── Verbose obs diagnostic dump (first-call only) ──
        # Three independent reads to triangulate the source of any
        # shape/type mismatch:
        #   (a) env.get_observations() — what the wrapper exposes
        #   (b) obs_manager.compute() — raw output of the manager
        #   (c) obs_manager.group_obs_dim — declared shape per group
        diag_lines: List[str] = []

        # (a) wrapper output
        try:
            raw_obs = self.env.get_observations()
            diag_lines.append(
                f"[UnitPort][AMP][diag] (a) env.get_observations() type="
                f"{type(raw_obs).__name__}"
            )
            if isinstance(raw_obs, tuple):
                diag_lines.append(
                    f"[UnitPort][AMP][diag]     tuple len={len(raw_obs)} "
                    f"first_type={type(raw_obs[0]).__name__}"
                )
                if hasattr(raw_obs[0], "shape"):
                    diag_lines.append(
                        f"[UnitPort][AMP][diag]     tuple[0].shape={tuple(raw_obs[0].shape)}"
                    )
                if isinstance(raw_obs[0], dict):
                    for k, v in raw_obs[0].items():
                        s = tuple(v.shape) if hasattr(v, "shape") else "?"
                        diag_lines.append(f"[UnitPort][AMP][diag]     tuple[0][{k!r}].shape={s}")
            elif isinstance(raw_obs, dict):
                for k, v in raw_obs.items():
                    s = tuple(v.shape) if hasattr(v, "shape") else "?"
                    diag_lines.append(f"[UnitPort][AMP][diag]     dict[{k!r}].shape={s}")
            elif hasattr(raw_obs, "shape"):
                diag_lines.append(
                    f"[UnitPort][AMP][diag]     tensor.shape={tuple(raw_obs.shape)}"
                )
        except Exception as exc:
            raw_obs = None
            diag_lines.append(f"[UnitPort][AMP][diag] (a) get_observations() FAILED: {exc}")

        # (b) raw obs manager output — bypass the wrapper entirely
        mgr_compute_result = None
        try:
            inner = getattr(self.env, "unwrapped", self.env)
            obs_mgr = getattr(inner, "observation_manager", None)
            if obs_mgr is not None:
                mgr_compute_result = obs_mgr.compute()
                diag_lines.append(
                    f"[UnitPort][AMP][diag] (b) obs_manager.compute() type="
                    f"{type(mgr_compute_result).__name__}"
                )
                if isinstance(mgr_compute_result, dict):
                    for gk, gv in mgr_compute_result.items():
                        if hasattr(gv, "shape"):
                            diag_lines.append(
                                f"[UnitPort][AMP][diag]     [{gk!r}] tensor shape={tuple(gv.shape)}"
                            )
                        elif isinstance(gv, dict):
                            for tk, tv in gv.items():
                                s = tuple(tv.shape) if hasattr(tv, "shape") else "?"
                                diag_lines.append(
                                    f"[UnitPort][AMP][diag]     [{gk!r}][{tk!r}] shape={s}"
                                )
                        else:
                            diag_lines.append(
                                f"[UnitPort][AMP][diag]     [{gk!r}] type={type(gv).__name__}"
                            )
        except Exception as exc:
            diag_lines.append(f"[UnitPort][AMP][diag] (b) obs_manager.compute() FAILED: {exc}")

        # (c) declared dimensions
        try:
            inner = getattr(self.env, "unwrapped", self.env)
            obs_mgr = getattr(inner, "observation_manager", None)
            if obs_mgr is not None:
                group_dims = getattr(obs_mgr, "group_obs_dim", None)
                diag_lines.append(
                    f"[UnitPort][AMP][diag] (c) obs_manager.group_obs_dim={group_dims}"
                )
                # Also list active obs term names per group if exposed
                active_terms = getattr(obs_mgr, "active_terms", None)
                if active_terms is not None:
                    diag_lines.append(
                        f"[UnitPort][AMP][diag]     active_terms={active_terms}"
                    )
        except Exception as exc:
            diag_lines.append(f"[UnitPort][AMP][diag] (c) group_obs_dim FAILED: {exc}")

        # Also dump observation_space for completeness
        try:
            obs_space = getattr(self.env, "observation_space", None)
            diag_lines.append(
                f"[UnitPort][AMP][diag] (d) env.observation_space={obs_space}"
            )
        except Exception:
            pass

        for line in diag_lines:
            print(line, flush=True)

        # ── Wrapper bypass ──
        # The Isaac Lab RslRlVecEnvWrapper / AmpRslRlVecEnvWrapper has been
        # observed to return a TensorDict of shape ``(num_envs,)`` from both
        # ``get_observations()`` AND from ``step()`` in this Isaac Lab
        # release — see triangulation dump above. The underlying
        # observation_manager.compute() returns the *correct* dict
        # ``{"policy": tensor(num_envs, num_obs), ...}``. Rather than
        # repeatedly try to massage the wrapper's broken output, we bypass
        # it: read obs directly from the obs manager every time we need
        # them. This closure is used at init AND after every env.step().
        inner_env = getattr(self.env, "unwrapped", self.env)
        obs_mgr_ref = getattr(inner_env, "observation_manager", None)
        has_critic_group = (
            obs_mgr_ref is not None
            and "critic" in (getattr(obs_mgr_ref, "group_obs_dim", {}) or {})
        )

        def _read_obs_direct():
            """Bypass the wrapper; read obs straight from obs_manager.

            Returns ``(policy_obs, critic_obs_or_None)``. Both are plain
            ``torch.Tensor`` instances of shape ``(num_envs, dim)``.
            """
            result = obs_mgr_ref.compute()
            if not isinstance(result, dict) or "policy" not in result:
                raise RuntimeError(
                    f"[UnitPort][AMP] obs_manager.compute() returned "
                    f"unexpected shape: type={type(result).__name__}"
                )
            pol = _normalize_obs(result["policy"])
            crit = _normalize_obs(result["critic"]) if has_critic_group else None
            return pol, crit

        # Prefer the wrapper's output if it actually returned a sane tensor;
        # otherwise read straight from the obs manager. In every Isaac Lab
        # release we've tested, the wrapper path is broken, so the bypass
        # is the de-facto default.
        obs = _normalize_obs(raw_obs)
        if obs is None or len(obs.shape) < 2 or obs.shape[-1] == 0:
            print(
                "[UnitPort][AMP][diag] Wrapper produced empty obs — "
                "bypassing wrapper, reading from obs_manager directly.",
                flush=True,
            )
            if obs_mgr_ref is not None:
                obs, _crit_init = _read_obs_direct()

        # Cross-check against the dim the runner used to build ActorCritic.
        # If they don't match, the actor MLP will fail at the first matmul
        # with the cryptic ``mat1 and mat2 shapes cannot be multiplied``
        # error — surface the mismatch here with a clear message that
        # also embeds the diagnostic dump so it can't be missed.
        if obs is None or len(obs.shape) < 2 or obs.shape[-1] != self._num_obs:
            actual = tuple(obs.shape) if obs is not None else None
            raise RuntimeError(
                f"\n[UnitPort][AMP] Observation shape mismatch!\n"
                f"  Resolved at construction time: num_obs={self._num_obs}\n"
                f"  Actual at first get_observations(): shape={actual}\n"
                f"\n"
                + "\n".join(diag_lines)
                + "\n\n"
                f"  Most likely causes:\n"
                f"  1. The compiled UnitPortEnvCfg's PolicyCfg has 0 obs terms\n"
                f"     emitted (obs_terms JSON in il_observation node was empty\n"
                f"     or all terms got filtered).\n"
                f"  2. concatenate_terms is False so obs comes back as a dict\n"
                f"     and _normalize_obs produced a wrong concatenation.\n"
                f"  3. The wrapper's observation_space lies about the shape.\n"
            )

        # ``get_privileged_observations`` was rsl_rl 1.x only — modern
        # versions removed it (privileged data is fetched via the obs
        # manager's "critic" group instead). Prefer the obs manager
        # bypass when a "critic" group is declared; fall back to the
        # legacy method if present; otherwise reuse policy obs.
        privileged_obs = None
        if has_critic_group and obs_mgr_ref is not None:
            try:
                _, privileged_obs = _read_obs_direct()
            except Exception:
                privileged_obs = None
        if privileged_obs is None and hasattr(self.env, "get_privileged_observations"):
            try:
                privileged_obs = _normalize_obs(self.env.get_privileged_observations())
            except Exception:
                privileged_obs = None

        amp_obs = _normalize_obs(self.env.get_amp_observations())
        critic_obs = privileged_obs if privileged_obs is not None else obs

        obs = obs.to(self.device)
        critic_obs = critic_obs.to(self.device)
        amp_obs = amp_obs.to(self.device)

        print(
            f"[UnitPort][AMP] First obs:     type={type(obs).__name__} "
            f"shape={tuple(obs.shape)} device={obs.device} dtype={obs.dtype}",
            flush=True,
        )
        print(
            f"[UnitPort][AMP] First amp_obs: type={type(amp_obs).__name__} "
            f"shape={tuple(amp_obs.shape)} device={amp_obs.device} dtype={amp_obs.dtype}",
            flush=True,
        )
        print(
            f"[UnitPort][AMP] Resolved dims: num_obs={self._num_obs} "
            f"num_actions={self._num_actions} num_envs={self._num_envs}",
            flush=True,
        )

        # One-time pre-rollout shape sanity check — last line of defence
        # before we feed the actor.
        print(
            f"[UnitPort][AMP] Pre-rollout obs check: "
            f"obs.shape={tuple(obs.shape)} dtype={obs.dtype} device={obs.device}",
            flush=True,
        )
        self._obs_mgr = obs_mgr_ref
        self._has_critic_group = has_critic_group
        self._init_iteration_state(obs, critic_obs, amp_obs)
        self._check_share_usable([])

        # THE ONE ITERATION BODY (CS-D5): the staged loops call the same `_train_one_iteration`.
        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            self._train_one_iteration(it, tot_iter)

        if self.log_dir is not None:
            self.save(
                os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt")
            )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, locs: Dict[str, Any], width: int = 80, pad: int = 35) -> None:
        self.tot_timesteps += self.num_steps_per_env * self._num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        if self.writer is not None:
            # B4 (AMP fix plan): scalar names aligned with spec §5.
            # Old names kept commented for traceability:
            #   Loss/AMP          → Loss/amp_loss
            #   Loss/AMP_grad     → Loss/grad_pen_loss
            #   AMP/policy_pred   → Loss/policy_pred
            #   AMP/expert_pred   → Loss/expert_pred
            # New: Loss/accuracy_policy, Loss/accuracy_expert,
            #      Train/mean_style_reward, Train/mean_task_reward.
            self.writer.add_scalar("Loss/value_function", locs["mean_value_loss"], locs["it"])
            self.writer.add_scalar("Loss/surrogate", locs["mean_surrogate_loss"], locs["it"])
            self.writer.add_scalar("Loss/amp_loss", locs["mean_amp_loss"], locs["it"])
            self.writer.add_scalar("Loss/grad_pen_loss", locs["mean_grad_pen_loss"], locs["it"])
            self.writer.add_scalar("Loss/policy_pred", locs["mean_policy_pred"], locs["it"])
            self.writer.add_scalar("Loss/expert_pred", locs["mean_expert_pred"], locs["it"])
            self.writer.add_scalar("Loss/accuracy_policy", locs["mean_accuracy_policy"], locs["it"])
            self.writer.add_scalar("Loss/accuracy_expert", locs["mean_accuracy_expert"], locs["it"])
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
            self.writer.add_scalar(
                "AMP/task_reward_lerp",
                float(self.alg.discriminator.task_reward_lerp),
                locs["it"],
            )
            if len(locs["rewbuffer"]) > 0:
                self.writer.add_scalar(
                    "Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"]
                )
                self.writer.add_scalar(
                    "Train/mean_episode_length",
                    statistics.mean(locs["lenbuffer"]),
                    locs["it"],
                )
            if len(locs["style_rewbuffer"]) > 0:
                self.writer.add_scalar(
                    "Train/mean_style_reward",
                    statistics.mean(locs["style_rewbuffer"]),
                    locs["it"],
                )
            if len(locs["task_rewbuffer"]) > 0:
                self.writer.add_scalar(
                    "Train/mean_task_reward",
                    statistics.mean(locs["task_rewbuffer"]),
                    locs["it"],
                )

        from application.training.isaac_lab.training_diagnostics import mean_episode_statistics
        episode_stats = mean_episode_statistics(locs.get("ep_infos", []))
        if self.writer is not None:
            for name, value in episode_stats.items():
                self.writer.add_scalar(name if "/" in name else f"Episode/{name}", value, locs["it"])

        # ── PER-TERM REWARD, ON THE LINE THE PARENT ALREADY PARSES ──────────
        # The reward manager has been computing this the whole time and it went
        # only to a TensorBoard file, so "which term is making this movement
        # negative" could only ever be answered by rebuilding the terms offline
        # against a reconstructed command distribution. Measured 2026-09-17 on
        # the Go2 AMP canvas, that reconstruction disagreed with the run by
        # more than an order of magnitude and there was nothing to reconcile it
        # against. `[UnitPort][CMDMETRICS]` is a `key=value` line the agent's
        # `parse_metric_line` already turns into metrics.jsonl entries, so
        # emitting here needs no parser change and no new channel.
        _terms = {}
        for name, value in episode_stats.items():
            tail = str(name).rsplit("/", 1)[-1]
            if "reward" not in str(name).lower() and not tail.startswith("rew"):
                continue
            key = "rew_" + "".join(
                c if (c.isalnum() or c == "_") else "_" for c in tail)
            try:
                _terms[key] = float(value)
            except (TypeError, ValueError):
                continue
        _tail = getattr(self, "_adv_tail_frac", None)
        if _tail is not None:
            _terms["adv_tail_gt5"] = float(_tail)
        if _terms:
            print("[UnitPort][CMDMETRICS] " + " ".join(
                f"{k}={v:.5f}" for k, v in sorted(_terms.items())), flush=True)

        # Pull running mean reward / episode length out of the deques so the
        # parent process's metric parser has them. Empty deque → NaN sentinel
        # which the parser treats as "no data this iter" (carry-forward).
        rewbuf = locs.get("rewbuffer")
        style_buf = locs.get("style_rewbuffer")
        task_buf = locs.get("task_rewbuffer")
        lenbuf = locs.get("lenbuffer")
        mean_reward = statistics.mean(rewbuf) if rewbuf and len(rewbuf) > 0 else float("nan")
        mean_style = statistics.mean(style_buf) if style_buf and len(style_buf) > 0 else float("nan")
        mean_task = statistics.mean(task_buf) if task_buf and len(task_buf) > 0 else float("nan")
        mean_ep_len = statistics.mean(lenbuf) if lenbuf and len(lenbuf) > 0 else float("nan")
        tot_iter_local = locs.get("tot_iter", 0)
        # The two parts of the mix the policy is paid, per step, before the final clamp (fill included).
        contributions = locs.get("weighted_contributions")
        weighted_task = weighted_style = None
        if contributions is not None:
            weighted_task, weighted_style = (contributions / self.num_steps_per_env).tolist()
        share_l = float(locs.get("share_l", self.alg.discriminator.task_reward_lerp))
        progress = getattr(self, "_share_progress", None)
        if self.writer is not None:
            self.writer.add_scalar("AMP/task_share", share_l, locs["it"])
            if progress is not None:
                self.writer.add_scalar("AMP/task_progress", progress, locs["it"])
            if weighted_task is not None:
                self.writer.add_scalar("AMP/weighted_task_per_step", weighted_task, locs["it"])
                self.writer.add_scalar("AMP/weighted_style_per_step", weighted_style, locs["it"])
        # The schedule's state, one parseable line per iteration (protocol/agent_schema.json shareRegex).
        status = getattr(self, "_share_status", None)
        if status is not None:
            print(f"[UnitPort][SHARE] status={status} stage={int(getattr(self, '_stage_idx', 0))}", flush=True)

        # Single-line, machine-parseable. The parent UI's
        # ``isaac_lab_backend._AMP_LINE_RE`` matches this exact format —
        # if you change the field names or order, update that regex AND
        # ``parse_amp_line()`` AND ``TrainingPanel.on_metrics()`` in the
        # same commit (the three consumers must agree on the wire format).
        _tag = "PPO" if getattr(self, "_current_training_mode", "AMP_PPO") == "PPO" else "AMP"

        # rsl_rl-style multi-line box (Isaac Lab original format).
        try:
            _mean_std = float(self.alg.actor_critic.std.mean().item())
        except Exception:
            _mean_std = float("nan")

        # Numerical-health diagnostics. When any of these exceeds its sane
        # range the run is on the path to the Normal(NaN, std) crash we
        # hit at iter 232. Printed inline so the crash trail is visible
        # directly in stdout without having to open TensorBoard — we
        # found the original crash was silent for ~200 iters because
        # value_loss=1e32 was noise in the logs.
        _storage = getattr(self.alg, "storage", None)
        _vmax = _rmax = _amax = float("nan")
        _nan_flag = 0
        if _storage is not None:
            try:
                import torch as _th
                _v = getattr(_storage, "values", None)
                _r = getattr(_storage, "returns", None)
                _a = getattr(_storage, "advantages", None)
                if _v is not None:
                    _vmax = float(_v.abs().max().item())
                    if not _th.isfinite(_v).all():
                        _nan_flag |= 1
                if _r is not None:
                    _rmax = float(_r.abs().max().item())
                    if not _th.isfinite(_r).all():
                        _nan_flag |= 2
                if _a is not None:
                    _amax = float(_a.abs().max().item())
                    if not _th.isfinite(_a).all():
                        _nan_flag |= 4
            except Exception:
                pass
        if (
            _vmax > 150.0
            or _rmax > 150.0
            or _amax > 50.0
            or _mean_std > 2.0
            or _nan_flag != 0
        ):
            print(
                f"[UnitPort][AMP][HEALTH] iter={locs['it']} "
                f"|v|max={_vmax:.1f} |r|max={_rmax:.1f} |adv|max={_amax:.1f} "
                f"std_mean={_mean_std:.3f} nan_flag={_nan_flag} — out of sane "
                f"range, training may be diverging. Check RSI pool, "
                f"termination conditions, and reward weights.",
                flush=True,
            )
        # Separability alarm (§8): a large, persistent discriminator LOGIT
        # MARGIN (expert_pred − policy_pred) is the fingerprint of a
        # structurally-separable expert/policy AMP obs distribution (RC-1
        # leg swap / RC-2 toe frame / normalization), NOT a hyperparameter
        # problem. Keyed on the margin (NOT Disc acc, which saturates at
        # ~1.00 even on a healthy run). Fire once, loudly.
        if "mean_policy_pred" in locs and "mean_expert_pred" in locs:
            try:
                from application.training.amp.joint_alignment import (
                    amp_separability_warning,
                )
                _sep = amp_separability_warning(
                    int(locs["it"]),
                    float(locs["mean_policy_pred"]),
                    float(locs["mean_expert_pred"]),
                )
                if _sep is not None and not getattr(
                    self, "_separability_warned", False
                ):
                    print(_sep, flush=True)
                    self._separability_warned = True
            except Exception:
                pass
        _ct = float(locs.get("collection_time", 0.0))
        _lt = float(locs.get("learn_time", 0.0))
        _fps = int(self.num_steps_per_env * self._num_envs / max(_ct + _lt, 1e-9))
        _width = 80
        _pad = 35
        _header = f" \033[1m Learning iteration {locs['it']}/{tot_iter_local} [{_tag}] \033[0m "
        _box_lines = [
            "#" * _width,
            _header.center(_width, " "),
            "",
            f"{'Computation:':>{_pad}} {_fps} steps/s (collection: {_ct:.3f}s, learning {_lt:.3f}s)",
            f"{'Value function loss:':>{_pad}} {locs['mean_value_loss']:.4f}",
            f"{'Surrogate loss:':>{_pad}} {locs['mean_surrogate_loss']:.4f}",
            f"{'Mean action noise std:':>{_pad}} {_mean_std:.2f}",
            f"{'Mean reward:':>{_pad}} {mean_reward:.2f}",
            f"{'Mean episode length:':>{_pad}} {mean_ep_len:.2f}",
        ]
        _box_lines.extend(f"{name:>{_pad}}: {value:.4f}" for name, value in episode_stats.items())
        # Task share and what it is paid: plain `key: value` lines every parser already reads.
        _box_lines.append(f"{'Task share:':>{_pad}} {share_l:.4f}")
        if progress is not None:
            _box_lines.append(f"{'Task progress:':>{_pad}} {progress:.4f}")
        if weighted_task is not None:
            _box_lines += [
                f"{'Task part per step:':>{_pad}} {weighted_task:.6f}",
                f"{'Style part per step:':>{_pad}} {weighted_style:.6f}",
            ]
        if _tag == "AMP":
            _box_lines += [
                f"{'Mean style reward:':>{_pad}} {mean_style:.2f}",
                f"{'Mean task reward:':>{_pad}} {mean_task:.2f}",
                f"{'AMP loss:':>{_pad}} {locs['mean_amp_loss']:.4f}",
                f"{'Grad penalty:':>{_pad}} {locs['mean_grad_pen_loss']:.4f}",
                f"{'Disc acc (policy/expert):':>{_pad}} {locs['mean_accuracy_policy']:.2f} / {locs['mean_accuracy_expert']:.2f}",
            ]
        _eta = (self.tot_time / max(locs['it'] + 1, 1)) * max(tot_iter_local - locs['it'], 0)
        _box_lines += [
            "-" * _width,
            f"{'Total timesteps:':>{_pad}} {self.tot_timesteps}",
            f"{'Iteration time:':>{_pad}} {iteration_time:.2f}s",
            f"{'Total time:':>{_pad}} {self.tot_time:.2f}s",
            f"{'ETA:':>{_pad}} {_eta:.1f}s",
        ]
        print("\n".join(_box_lines), flush=True)

        # Single-line AMP summary disabled — IsaacLab box log above is sufficient.
        # print(
        #     f"[{_tag}] it={locs['it']:>4d}/{tot_iter_local}  "
        #     f"rew={mean_reward:.3f}  "
        #     f"style={mean_style:.3f}  "
        #     f"task={mean_task:.3f}  "
        #     f"len={mean_ep_len:.1f}  "
        #     f"vf={locs['mean_value_loss']:.3f}  "
        #     f"surr={locs['mean_surrogate_loss']:.3f}  "
        #     f"amp={locs['mean_amp_loss']:.3f}  "
        #     f"gp={locs['mean_grad_pen_loss']:.3f}  "
        #     f"pol={locs['mean_policy_pred']:+.2f}  "
        #     f"exp={locs['mean_expert_pred']:+.2f}  "
        #     f"acc_p={locs['mean_accuracy_policy']:.2f}  "
        #     f"acc_e={locs['mean_accuracy_expert']:.2f}  "
        #     f"t={iteration_time:.2f}s",
        #     flush=True,
        # )

    # ------------------------------------------------------------------
    # Staged training (STAGE_NODE_DESIGN.yaml §2.5)
    # ------------------------------------------------------------------

    def _learn_staged(
        self,
        stages: List[Dict[str, Any]],
        schedule: Dict[str, Any],
        init_at_random_ep_len: bool = False,
    ) -> None:
        """Run multi-stage training loop.

        Each stage applies parameter overrides, trains for its configured
        number of iterations (or until advance criteria are met), saves a
        checkpoint, then moves to the next stage.
        """
        import json as _json

        ckpt_strategy = str(schedule.get("checkpoint_strategy", "both"))
        global_iter = self.current_learning_iteration
        total_all_stages = sum(
            int(s.get("iterations", 0)) for s in stages if isinstance(s, dict)
        )

        print(
            f"\n{'=' * 70}\n"
            f"[UnitPort][STAGE] Staged training: {len(stages)} stages, "
            f"{total_all_stages} total iters\n"
            f"{'=' * 70}",
            flush=True,
        )

        # ── Snapshot baseline config for override/restore ──
        self._baseline_amp_reward_coef = float(self.alg.discriminator.amp_reward_coef)
        self._baseline_lr = float(self.alg.learning_rate)
        self._baseline_entropy_coef = float(self.alg.entropy_coef)
        self._baseline_clip_param = float(self.alg.clip_param)
        self._current_training_mode = "AMP_PPO"
        self._baseline_disc_lr = float(self.alg_cfg.get("amp_disc_lr", 1e-4))
        self._baseline_disc_grad_penalty = float(
            self.alg_cfg.get("amp_disc_grad_penalty", 10.0)
        )
        self._baseline_disc_label_smoothing = float(
            self.alg_cfg.get("amp_disc_label_smoothing", 0.9)
        )
        self._stage_best_reward: Dict[int, float] = {}
        self._check_share_usable(stages)

        for stage_idx, stage in enumerate(stages):
            if not isinstance(stage, dict):
                continue
            stage_id = stage.get("stage_id", f"stage_{stage_idx}")
            display = stage.get("display_name", stage_id)
            stage_iters = int(stage.get("iterations", 1000))
            eval_interval = max(1, int(stage.get("eval_interval", 50)))
            overrides = stage.get("overrides", {})
            if isinstance(overrides, str):
                try:
                    overrides = _json.loads(overrides)
                except Exception:
                    overrides = {}

            print(
                f"\n{'─' * 70}\n"
                f"[UnitPort][STAGE] Stage {stage_idx}/{len(stages) - 1}: "
                f"{display}  ({stage_iters} iters)\n"
                f"[UnitPort][STAGE] Overrides: {list(overrides.keys())}\n"
                f"{'─' * 70}",
                flush=True,
            )

            # ── Apply overrides ──
            self._stage_idx = stage_idx
            self._apply_stage_overrides(overrides, stage_idx)
            print(f"[UnitPort][STAGE] stage={stage_idx} iter={global_iter} name={display}", flush=True)

            # ── Log stage transition to TensorBoard ──
            if self.writer is not None:
                self.writer.add_scalar(
                    "Stage/current_stage", stage_idx, global_iter
                )
                self.writer.add_text(
                    "Stage/transition",
                    f"Stage {stage_idx}: {display} "
                    f"(iters={stage_iters}, overrides={list(overrides.keys())})",
                    global_iter,
                )

            # ── Stage training loop ──
            best_reward_this_stage = float("-inf")
            stage_start_iter = global_iter

            for local_iter in range(stage_iters):
                # Run one iteration of the existing learn() inner loop.
                # We call the iteration directly rather than re-entering
                # learn() to avoid re-initializing buffers.
                self._train_one_iteration(global_iter, total_all_stages)
                global_iter += 1

                # ── Track best reward for this stage ──
                if hasattr(self, "_last_mean_reward"):
                    if self._last_mean_reward > best_reward_this_stage:
                        best_reward_this_stage = self._last_mean_reward
                        if ckpt_strategy in ("save_best_per_stage", "both"):
                            if self.log_dir:
                                self.save(
                                    os.path.join(
                                        self.log_dir,
                                        f"model_best_stage{stage_idx}.pt",
                                    ),
                                    infos={"stage_id": stage_id, "stage_idx": stage_idx},
                                )

                # ── Manual advance (external request) ──
                if getattr(self, "_manual_advance_event", None) is not None \
                        and self._manual_advance_event.is_set():
                    self._manual_advance_event.clear()
                    print(
                        f"[UnitPort][STAGE] Manual advance from stage "
                        f"{stage_idx} at local_iter={local_iter}",
                        flush=True,
                    )
                    break

                # ── Check advance criteria ──
                if (
                    local_iter > 0
                    and local_iter % eval_interval == 0
                ):
                    ok, reason = self._check_advance_criteria(stage, local_iter)
                    if ok:
                        print(
                            f"[UnitPort][STAGE] Auto-advancing from stage "
                            f"{stage_idx} at local_iter={local_iter} "
                            f"(reason={reason})",
                            flush=True,
                        )
                        break

            # ── Stage complete — save checkpoint ──
            self._stage_best_reward[stage_idx] = best_reward_this_stage
            if ckpt_strategy in ("save_on_advance", "both"):
                if self.log_dir:
                    self.save(
                        os.path.join(
                            self.log_dir,
                            f"model_stage{stage_idx}_end.pt",
                        ),
                        infos={"stage_id": stage_id, "stage_idx": stage_idx},
                    )

            print(
                f"[UnitPort][STAGE] Stage {stage_idx} ({display}) complete. "
                f"best_reward={best_reward_this_stage:.3f}  "
                f"iters={global_iter - stage_start_iter}",
                flush=True,
            )

        # ── All stages done — final save ──
        self.current_learning_iteration = global_iter
        if self.log_dir:
            self.save(
                os.path.join(self.log_dir, f"model_{global_iter}.pt"),
                infos={"staged_training_complete": True},
            )

        print(
            f"\n{'=' * 70}\n"
            f"[UnitPort][STAGE] All {len(stages)} stages complete. "
            f"Total iters: {global_iter}\n"
            f"{'=' * 70}",
            flush=True,
        )

    def _learn_staged_v2(
        self,
        stages: List[Dict[str, Any]],
        schedule: Dict[str, Any],
        init_at_random_ep_len: bool = False,
    ) -> None:
        """Run v2 multi-stage training loop (StageSwitchNode).

        Each stage carries a complete ``train_pipe`` dict from its own
        Trainer node.  At each stage transition, the runner reconfigures
        the full pipeline (trainer params, rewards, obs, reference, DR,
        termination, commands) from the stage's ``train_pipe``.
        """
        ckpt_strategy = str(schedule.get("checkpoint_strategy", "both"))
        global_iter = self.current_learning_iteration
        total_all_stages = sum(
            int(s.get("iterations", 0)) for s in stages if isinstance(s, dict)
        )

        # Lazily init the manual-advance event. External callers (e.g.
        # an "Advance Now" button) flip it via ``request_manual_advance``;
        # the loop below honours it per the stage's advance_mode.
        if not hasattr(self, "_manual_advance_event"):
            self._manual_advance_event = threading.Event()
        else:
            self._manual_advance_event.clear()

        print(
            f"\n{'=' * 70}\n"
            f"[UnitPort][STAGE-V2] Staged training: {len(stages)} stages, "
            f"{total_all_stages} total iters\n"
            f"{'=' * 70}",
            flush=True,
        )

        # Snapshot baseline config for potential restore
        self._baseline_amp_reward_coef = float(self.alg.discriminator.amp_reward_coef)
        self._baseline_lr = float(self.alg.learning_rate)
        self._baseline_entropy_coef = float(self.alg.entropy_coef)
        self._baseline_clip_param = float(self.alg.clip_param)
        self._baseline_disc_lr = float(self.alg_cfg.get("amp_disc_lr", 1e-4))
        self._baseline_disc_grad_penalty = float(
            self.alg_cfg.get("amp_disc_grad_penalty", 10.0)
        )
        self._baseline_disc_label_smoothing = float(
            self.alg_cfg.get("amp_disc_label_smoothing", 0.9)
        )
        self._stage_best_reward: Dict[int, float] = {}
        self._check_share_usable(stages)

        for stage_idx, stage in enumerate(stages):
            if not isinstance(stage, dict):
                continue

            pipe = stage.get("train_pipe", {})
            stage_iters = int(stage.get("iterations", 500))
            eval_interval = max(1, int(stage.get("eval_interval", 50)))
            stage_index = int(stage.get("stage_index", stage_idx))

            print(
                f"\n{'─' * 70}\n"
                f"[UnitPort][STAGE-V2] Stage {stage_idx}/{len(stages) - 1} "
                f"(port stage_{stage_index})  ({stage_iters} iters)\n"
                f"[UnitPort][STAGE-V2] Trainer: {pipe.get('node_type', '?')} "
                f"mode={pipe.get('training_mode', '?')}\n"
                f"{'─' * 70}",
                flush=True,
            )

            # ── Reconfigure pipeline from this stage's train_pipe ──
            self._stage_idx = stage_idx
            self._reconfigure_pipeline_v2(pipe, stage_idx)
            print(f"[UnitPort][STAGE] stage={stage_idx} iter={global_iter} name=stage_{stage_index}", flush=True)

            # ── Resume from prior stage's checkpoint (curriculum) ──
            if stage_idx > 0:
                self._resume_from_prior_stage(
                    stage_idx, pipe, ckpt_strategy, global_iter
                )

            # ── Log stage transition to TensorBoard ──
            if self.writer is not None:
                self.writer.add_scalar(
                    "Stage/current_stage", stage_idx, global_iter
                )
                self.writer.add_text(
                    "Stage/transition",
                    f"Stage {stage_idx}: port={stage_index} "
                    f"trainer={pipe.get('node_type', '?')} "
                    f"mode={pipe.get('training_mode', '?')} "
                    f"iters={stage_iters}",
                    global_iter,
                )

            # ── Stage training loop ──
            best_reward_this_stage = float("-inf")
            stage_start_iter = global_iter

            for local_iter in range(stage_iters):
                self._train_one_iteration(global_iter, total_all_stages)
                global_iter += 1

                if hasattr(self, "_last_mean_reward"):
                    if self._last_mean_reward > best_reward_this_stage:
                        best_reward_this_stage = self._last_mean_reward
                        if ckpt_strategy in ("save_best_per_stage", "both"):
                            if self.log_dir:
                                self.save(
                                    os.path.join(
                                        self.log_dir,
                                        f"model_best_stage{stage_idx}.pt",
                                    ),
                                    infos={
                                        "stage_idx": stage_idx,
                                        "stage_index": stage_index,
                                    },
                                )

                # Manual-advance event (set from outside): honoured at
                # any iteration — no need to wait for eval_interval when
                # the user explicitly asks to advance.
                if self._manual_advance_event.is_set():
                    self._manual_advance_event.clear()
                    mode_here = str(stage.get("advance_mode", "auto")).strip().lower()
                    if mode_here in ("manual", "hybrid", "auto"):
                        print(
                            f"[UnitPort][STAGE-V2] Manual advance from stage "
                            f"{stage_idx} at local_iter={local_iter} "
                            f"(mode={mode_here})",
                            flush=True,
                        )
                        break

                if (
                    local_iter > 0
                    and local_iter % eval_interval == 0
                ):
                    ok, reason = self._check_advance_criteria(stage, local_iter)
                    if ok:
                        print(
                            f"[UnitPort][STAGE-V2] Auto-advancing from stage "
                            f"{stage_idx} at local_iter={local_iter} "
                            f"(reason={reason})",
                            flush=True,
                        )
                        break

            self._stage_best_reward[stage_idx] = best_reward_this_stage
            if ckpt_strategy in ("save_on_advance", "both"):
                if self.log_dir:
                    self.save(
                        os.path.join(
                            self.log_dir,
                            f"model_stage{stage_idx}_end.pt",
                        ),
                        infos={
                            "stage_idx": stage_idx,
                            "stage_index": stage_index,
                        },
                    )

            print(
                f"[UnitPort][STAGE-V2] Stage {stage_idx} complete. "
                f"best_reward={best_reward_this_stage:.3f}  "
                f"iters={global_iter - stage_start_iter}",
                flush=True,
            )

        self.current_learning_iteration = global_iter
        if self.log_dir:
            self.save(
                os.path.join(self.log_dir, f"model_{global_iter}.pt"),
                infos={"staged_training_v2_complete": True},
            )

        print(
            f"\n{'=' * 70}\n"
            f"[UnitPort][STAGE-V2] All {len(stages)} stages complete. "
            f"Total iters: {global_iter}\n"
            f"{'=' * 70}",
            flush=True,
        )

    def _reconfigure_pipeline_v2(
        self, pipe: Dict[str, Any], stage_idx: int
    ) -> None:
        """Hot-swap the full pipeline config from a stage's train_pipe.

        Applies trainer-level parameters (the same as v1 overrides) from
        the complete train_pipe dict.  Environment-level reconfiguration
        (rewards, obs, noise, reference motion, domain rand, termination,
        commands) will be implemented as the env exposes ``swap_*`` APIs.
        """
        if stage_idx == 0:
            self._init_staged_buffers()

        # ── Trainer-level parameters (same as v1 _apply_stage_overrides) ──
        overrides: Dict[str, Any] = {}

        # Map train_pipe keys to the override format
        _PIPE_TO_OVERRIDE = {
            "training_mode": "training_mode",
            "amp_reward_coef": "amp_reward_coef",
            "share_schedule": "share_schedule",
            "task_reward_lerp": "task_reward_lerp",
            "disc_lr": "disc_lr",
            "disc_grad_penalty": "disc_grad_penalty",
            "disc_label_smoothing": "disc_label_smoothing",
            "learning_rate": "learning_rate",
            "entropy_coef": "entropy_coef",
            "clip_param": "clip_param",
            "lerp_schedule": "lerp_schedule",
            "lerp_schedule_json": "lerp_schedule_json",
        }
        for pipe_key, override_key in _PIPE_TO_OVERRIDE.items():
            if pipe_key in pipe:
                overrides[override_key] = pipe[pipe_key]

        # A legacy lerp key (preset name, custom + JSON) is converted by `_legacy_share_spec`, one place.
        # Apply through the existing v1 mechanism
        self._apply_stage_overrides(overrides, stage_idx)

        _pipe_mode = str(pipe.get("training_mode", "")).strip()
        if _pipe_mode in ("PPO", "AMP_PPO"):
            self._current_training_mode = _pipe_mode

        # ── Environment-level reconfiguration ──
        # Dispatch each present section to the wrapper's swap_* API.
        # The wrapper routes to the inner env (UnitreeGymEnv exposes
        # the full family) or to Isaac Lab's reward_manager for weight
        # updates.  Missing swap methods surface as a per-section warning
        # from the wrapper — the training run continues.
        _ENV_SWAPS: List[Tuple[str, str]] = [
            ("reward_terms",            "swap_reward_terms"),
            ("termination_config",      "swap_termination"),
            ("domain_rand_config",      "swap_domain_rand"),
            ("reference_motion_config", "swap_reference_motion"),
            ("commands",                "swap_commands"),
            ("noise_config",            "swap_noise"),
            ("obs_action_config",       "swap_obs_action_config"),
        ]
        applied: List[str] = []
        skipped: List[str] = []
        for pipe_key, swap_method in _ENV_SWAPS:
            if pipe_key not in pipe:
                continue
            payload = pipe[pipe_key]
            fn = getattr(self.env, swap_method, None)
            if not callable(fn):
                skipped.append(pipe_key)
                continue
            try:
                ok = fn(payload)
            except Exception as exc:
                print(
                    f"[UnitPort][STAGE-V2]   {swap_method}({pipe_key}) "
                    f"raised {type(exc).__name__}: {exc}",
                    flush=True,
                )
                skipped.append(pipe_key)
                continue
            if ok is False:
                skipped.append(pipe_key)
            else:
                applied.append(pipe_key)

        if applied:
            print(
                f"[UnitPort][STAGE-V2]   env swap applied: {applied}",
                flush=True,
            )
        if skipped:
            print(
                f"[UnitPort][STAGE-V2]   env swap skipped (no handler): "
                f"{skipped}",
                flush=True,
            )

    def _resume_from_prior_stage(
        self,
        stage_idx: int,
        pipe: Dict[str, Any],
        ckpt_strategy: str,
        global_iter: int,
    ) -> None:
        """Load the prior stage's checkpoint to continue curriculum training.

        Search order: ``model_best_stage{N-1}.pt`` first (preferred for
        curriculum quality), then ``model_stage{N-1}_end.pt`` as fallback.
        When neither exists (e.g. stage 0 never hit ``_last_mean_reward``
        or the user pruned checkpoints) the stage starts from whatever
        weights are currently in memory — i.e. continues from stage 0's
        final in-memory state, which is still the correct behaviour.

        The per-stage ``train_pipe`` may declare ``load_mode``:
          * ``full_resume`` (default) — load actor, discriminator,
            amp_normalizer, and optimizer. Preserves momentum across
            stages; appropriate when the task/reward layout is similar.
          * ``warm_start_actor`` — load only actor-critic weights;
            discriminator / optimizer reset. Use when the reward layout
            changes drastically or the next stage switches from pure PPO
            to AMP.
        """
        if not self.log_dir:
            return

        prior = stage_idx - 1
        candidates: List[str] = []
        if ckpt_strategy in ("save_best_per_stage", "both"):
            candidates.append(f"model_best_stage{prior}.pt")
        if ckpt_strategy in ("save_on_advance", "both"):
            candidates.append(f"model_stage{prior}_end.pt")
        # Defensive fallback: also try the other name if strategy lied
        for extra in (
            f"model_best_stage{prior}.pt",
            f"model_stage{prior}_end.pt",
        ):
            if extra not in candidates:
                candidates.append(extra)

        resume_path: Optional[str] = None
        for name in candidates:
            path = os.path.join(self.log_dir, name)
            if os.path.isfile(path):
                resume_path = path
                break

        if resume_path is None:
            print(
                f"[UnitPort][STAGE-V2]   no prior-stage checkpoint found "
                f"(searched {candidates}); continuing from in-memory weights",
                flush=True,
            )
            return

        load_mode = str(pipe.get("load_mode", "full_resume")).strip().lower()
        warm = load_mode == "warm_start_actor"

        try:
            self.load(resume_path, warm_start_actor=warm)
        except KeyError as exc:
            # Full resume can fail if prior stage produced an actor-only
            # ckpt (e.g. pure PPO). Fall back to warm-start.
            print(
                f"[UnitPort][STAGE-V2]   full resume from "
                f"{os.path.basename(resume_path)} failed ({exc}); "
                f"falling back to warm_start_actor",
                flush=True,
            )
            self.load(resume_path, warm_start_actor=True)
            warm = True

        # ``load()`` rewrites ``self.current_learning_iteration`` from the
        # checkpoint. The outer staged loop accounts iteration via the
        # local ``global_iter`` variable, so restore the counter to keep
        # intermediate saves (``model_best_stage{idx}.pt``) tagged with
        # the correct global iter rather than the stale loaded value.
        self.current_learning_iteration = global_iter

        print(
            f"[UnitPort][STAGE-V2]   resumed from "
            f"{os.path.basename(resume_path)} "
            f"(mode={'warm_start_actor' if warm else 'full_resume'})",
            flush=True,
        )

    def _train_one_iteration(self, it: int, tot_iter: int) -> None:
        """One iteration: share, rollout, returns, update, bookkeeping, log, save, probe.

        THE ONLY ITERATION BODY (CS-D5). Single-stage ``learn`` and both staged loops call it, so the curriculum,
        the episode statistics, the Task-share schedule, the telemetry and ``current_learning_iteration`` behave
        the same on every path (B5, B8, B3).
        """
        start = time.time()
        lerp = self._advance_share()

        # ── UnitPort cold-start curriculum ── no-op when ``_curriculum`` is empty.
        if self._curriculum:
            self._update_curriculum(it)

        obs = self._last_obs
        critic_obs = self._last_critic_obs
        amp_obs = self._last_amp_obs

        from application.training.isaac_lab.training_diagnostics import snapshot_episode_statistics
        ep_infos: list = []
        # Per-step means of the two parts of the mix the policy is paid (fill included), before the final clamp.
        weighted_contributions = torch.zeros(2, device=self.device)
        with torch.inference_mode():
            for i in range(self.num_steps_per_env):
                if not self._first_act_logged:
                    self._first_act_logged = True
                    self._log_first_act(obs, critic_obs, amp_obs)
                try:
                    actions = self.alg.act(obs, critic_obs, amp_obs)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"\n[UnitPort][AMP] alg.act() crashed at "
                        f"iter={it} step={i}\n"
                        f"  obs.shape       = {tuple(obs.shape)}\n"
                        f"  critic.shape    = {tuple(critic_obs.shape)}\n"
                        f"  amp.shape       = {tuple(amp_obs.shape)}\n"
                        f"  resolved num_obs= {self._num_obs}\n"
                        f"  resolved n_acts = {self._num_actions}\n"
                        f"  underlying err  : {exc}\n"
                    ) from exc

                # The tags of the transition about to be scored, taken before env.step alongside its observation.
                motion_tag_ids = self._compute_motion_tag_ids()
                ret = self.env.step(actions)
                # AmpRslRlVecEnvWrapper.step returns (obs, rewards, dones, infos); the rsl_rl 1.x 5-tuple
                # (obs, priv_obs, rewards, dones, infos) is also accepted.
                if len(ret) == 5:
                    step_obs, privileged_raw, rewards, dones, infos = ret
                elif len(ret) == 4:
                    step_obs, rewards, dones, infos = ret
                    privileged_raw = None
                else:
                    raise RuntimeError(
                        f"[UnitPort][AMP] unexpected env.step return length "
                        f"{len(ret)} (expected 4 or 5)"
                    )
                obs, critic_obs = self._read_obs(step_obs, privileged_raw)
                rewards = rewards.to(self.device)
                dones = dones.to(self.device)

                amp_info = infos.get("amp", {}) if isinstance(infos, dict) else {}
                pre_amp_obs = _normalize_obs(amp_info.get("obs", amp_obs)).to(self.device)
                next_amp_obs = amp_info.get("obs_next")
                if next_amp_obs is None:
                    next_amp_obs = self.env.get_amp_observations()
                next_amp_obs = _normalize_obs(next_amp_obs).to(self.device)

                # Reward mixing happens HERE, not inside the discriminator: `rewards` from env.step() is the pure
                # task reward, the style reward comes from the discriminator, each is clamped on its own.
                task_r = rewards
                style_r, _d = self.alg.discriminator.predict_amp_reward(
                    pre_amp_obs,
                    next_amp_obs,
                    normalizer=self.alg.amp_normalizer,
                    tag_ids=motion_tag_ids,
                )
                if style_r.dim() > task_r.dim():
                    style_r = style_r.squeeze(-1)
                elif task_r.dim() > style_r.dim():
                    task_r = task_r.squeeze(-1)
                task_r = _sanitize_reward(task_r, tag="task_r", bound=self._reward_clamp_per_step)
                style_r = _sanitize_reward(style_r, tag="style_r", bound=self._reward_clamp_per_step)
                if hasattr(self, "_motion_style_weights"):
                    style_r = style_r * self._motion_style_weights.reshape(style_r.shape)
                style_r = self._blend_second_reference(style_r, pre_amp_obs, next_amp_obs)
                # Per second, like every Isaac Lab task term: see _resolve_step_dt.
                style_r = style_r * self._style_step_dt
                c_task, c_style = self._mix_coefficients(lerp, task_r, motion_tag_ids)
                task_part, style_part = c_task * task_r, c_style * style_r
                weighted_contributions += torch.stack((task_part.mean(), style_part.mean()))
                mixed_r = torch.clamp(
                    task_part + style_part,
                    min=-self._reward_clamp_per_step,
                    max=self._reward_clamp_per_step,
                )

                amp_obs = next_amp_obs.clone()
                # Two value heads (CS-D4): the task and style rewards go in apart, with the coefficients that mix
                # their advantages; the mixed reward above is what the episode statistics report.
                self.alg.process_env_step(
                    torch.stack((task_r, style_r), dim=-1), dones, infos, next_amp_obs,
                    motion_tag_ids=motion_tag_ids,
                    reward_coefs=torch.stack((c_task, c_style), dim=-1),
                )
                self._share_meter.observe_step(
                    self.env, dones, infos.get("time_outs") if isinstance(infos, dict) else None)
                episode_stats = snapshot_episode_statistics(infos)
                if episode_stats:
                    ep_infos.append(episode_stats)
                self._track_episodes(mixed_r, style_r, task_r, dones)

            stop = time.time()
            collection_time = stop - start

            # ── Learning step ──
            start = stop
            # Sanitize the critic's bootstrap obs BEFORE GAE: a single NaN / Inf slot propagates into every return
            # through the backward recursion and is then squared in the value loss.
            critic_obs = torch.nan_to_num(
                critic_obs, nan=0.0, posinf=100.0, neginf=-100.0
            ).clamp(-100.0, 100.0)
            self.alg.compute_returns(critic_obs)
            # Post-GAE scrub: the stored values or the new returns can carry Inf from a mid-rollout physics
            # explosion. Clamped to a range 4x wider than any legitimate return magnitude, but finite.
            storage = getattr(self.alg, "storage", None)
            if storage is not None:
                for attr in ("values", "returns", "advantages"):
                    tensor = getattr(storage, attr, None)
                    if tensor is not None:
                        torch.nan_to_num_(
                            tensor, nan=0.0, posinf=200.0, neginf=-200.0
                        )
                        tensor.clamp_(-200.0, 200.0)
                # ADVANTAGE TAIL, measured and not clipped: |A| > 5 is a five-sigma sample of the normalized batch.
                _adv = getattr(storage, "advantages", None)
                if _adv is not None and _adv.numel():
                    self._adv_tail_frac = float(
                        (_adv.abs() > 5.0).float().mean())

        (
            mean_value_loss,
            mean_surrogate_loss,
            mean_amp_loss,
            mean_grad_pen_loss,
            mean_policy_pred,
            mean_expert_pred,
            mean_accuracy_policy,
            mean_accuracy_expert,
        ) = self.alg.update()
        stop = time.time()
        learn_time = stop - start

        # ── Every iteration, on every path (B8): what the stage gates and the probe read ──
        self._last_mean_reward = (
            statistics.mean(self._rewbuffer) if self._rewbuffer else float("-inf")
        )
        self._last_mean_ep_len = (
            statistics.mean(self._lenbuffer) if self._lenbuffer else 0.0
        )
        self._last_disc_accuracy = (mean_accuracy_policy + mean_accuracy_expert) / 2.0
        if self._current_training_mode != "PPO":
            self._share_disc_acc = self._last_disc_accuracy

        from application.training.isaac_lab.training_diagnostics import mean_episode_statistics
        self._share_meter.observe_episode_stats(mean_episode_statistics(ep_infos))
        self._share_progress = self._share_meter.progress()
        for key, why in self._share_meter.changed_unavailable().items():
            print(f"[UnitPort][SHARE] progress criterion {key} not counted: {why}", flush=True)

        # Completed iterations, advanced HERE so a periodic checkpoint and a stop-save carry the real count (B3).
        self.current_learning_iteration = it + 1

        if self.log_dir is not None:
            self._log({
                "it": it,
                "tot_iter": tot_iter,
                "collection_time": collection_time,
                "learn_time": learn_time,
                "mean_value_loss": mean_value_loss,
                "mean_surrogate_loss": mean_surrogate_loss,
                "mean_amp_loss": mean_amp_loss,
                "mean_grad_pen_loss": mean_grad_pen_loss,
                "mean_policy_pred": mean_policy_pred,
                "mean_expert_pred": mean_expert_pred,
                "mean_accuracy_policy": mean_accuracy_policy,
                "mean_accuracy_expert": mean_accuracy_expert,
                "rewbuffer": self._rewbuffer,
                "lenbuffer": self._lenbuffer,
                "style_rewbuffer": self._style_rewbuffer,
                "task_rewbuffer": self._task_rewbuffer,
                "weighted_contributions": weighted_contributions,
                "ep_infos": ep_infos,
                "share_l": lerp,
            })

        if (it % self.save_interval == 0 or it == tot_iter - 1) and self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
        # OUTSIDE the save branch: `probe_plan` owns the cadence and answers False for all but the asked iterations.
        if self.log_dir is not None:
            refreshed = record_probe(self, it, total=tot_iter)
            if refreshed is not None:
                obs, critic_obs, amp_obs = refreshed
                for partial in (self._cur_reward_sum, self._cur_style_sum, self._cur_task_sum, self._cur_episode_length):
                    partial.zero_()
                self._share_meter.reset_episodes()

        # Store obs for next iteration
        self._last_obs = obs
        self._last_critic_obs = critic_obs
        self._last_amp_obs = amp_obs

    def _track_episodes(self, mixed_r, style_r, task_r, dones) -> None:
        """Episode sums -> the reward / length deques, on every path whether or not anything is logged."""
        self._cur_reward_sum += mixed_r
        self._cur_style_sum += style_r
        self._cur_task_sum += task_r
        self._cur_episode_length += 1
        new_ids = (dones > 0).nonzero(as_tuple=False)
        if new_ids.numel() == 0:
            return
        self._rewbuffer.extend(self._cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
        self._style_rewbuffer.extend(self._cur_style_sum[new_ids][:, 0].cpu().numpy().tolist())
        self._task_rewbuffer.extend(self._cur_task_sum[new_ids][:, 0].cpu().numpy().tolist())
        self._lenbuffer.extend(self._cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
        self._cur_reward_sum[new_ids] = 0
        self._cur_style_sum[new_ids] = 0
        self._cur_task_sum[new_ids] = 0
        self._cur_episode_length[new_ids] = 0

    def _log_first_act(self, obs, critic_obs, amp_obs) -> None:
        """The shapes the first act() sees, so a mismatch is readable in the log without a debugger."""
        print(
            f"[UnitPort][AMP] @first act(): "
            f"obs.shape={tuple(obs.shape)} obs.dtype={obs.dtype} obs.device={obs.device} "
            f"obs.is_contiguous={obs.is_contiguous()}",
            flush=True,
        )
        print(
            f"[UnitPort][AMP] @first act(): "
            f"critic.shape={tuple(critic_obs.shape)} amp.shape={tuple(amp_obs.shape)}",
            flush=True,
        )
        try:
            first_linear = next(m for m in self.alg.actor_critic.actor.modules() if hasattr(m, "in_features"))
            print(
                f"[UnitPort][AMP] @first act(): actor.first_linear.in_features="
                f"{first_linear.in_features} out_features={first_linear.out_features}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            print(f"[UnitPort][AMP] (could not introspect actor: {exc})", flush=True)

    # ------------------------------------------------------------------
    # Task share (training_design.md Part 5)
    # ------------------------------------------------------------------

    def _advance_share(self) -> float:
        """``l`` for the iteration about to run. A PPO stage pays the task alone and pauses the schedule."""
        if self._current_training_mode == "PPO":
            lerp, self._share_status = 1.0, "paused_ppo"
        else:
            lerp, self._share_status = self._share.step(None, self._share_progress, self._share_disc_acc)
        self.alg.discriminator.task_reward_lerp = float(lerp)
        return float(lerp)

    def _set_share_schedule(self, spec, origin: str) -> None:
        """A stage's own schedule, counted from the stage's first iteration (B4). The progress EMAs belong to the
        signal, not to a schedule, so they carry over."""
        schedule = ShareSchedule.from_spec(spec)
        meter = self._meter_for(schedule.spec)
        if meter is not self._share_meter:
            # Another measure is another signal: its progress starts unknown rather than inheriting a reading.
            self._share_meter = meter
            self._share_progress = None
        else:
            schedule.ema_progress = self._share.ema_progress
        schedule.ema_disc_acc = self._share.ema_disc_acc
        self._share = schedule
        print(f"[UnitPort][STAGE]   share_schedule → mode={schedule.mode} l0={schedule.l:.4f} ({origin})", flush=True)

    def _meter_for(self, spec: Dict[str, Any]) -> TaskProgressMeter:
        """The progress meter a schedule reads. A stage schedule carries no item list: the Method's applies."""
        if spec.get("measure", "goals") == self._share_meter.measure:
            return self._share_meter
        full = dict(spec, progress=spec.get("progress") or self._share_spec.get("progress"))
        return TaskProgressMeter(full, self._share_plan, num_envs=self._num_envs)

    def _legacy_share_spec(self, overrides: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A pre-``share_schedule`` stage override, converted; ``None`` when it names none of the legacy keys."""
        if all(overrides.get(key) in (None, "") for key in ("task_reward_lerp", "lerp_schedule", "lerp_schedule_json")):
            return None
        base = overrides.get("task_reward_lerp")
        if base is None:
            base = self._share.spec["constant"]["share"]
        return spec_from_legacy(overrides.get("lerp_schedule", "") or "",
                                overrides.get("lerp_schedule_json", "") or "", float(base), stage=True)

    def _stage_share_specs(self, stages) -> List[Tuple[int, Dict[str, Any]]]:
        """Every stage's share schedule, parsed (v1 ``overrides`` / v2 ``train_pipe``)."""
        out = []
        for index, stage in enumerate(stages or []):
            if not isinstance(stage, dict):
                continue
            src = stage.get("train_pipe") if isinstance(stage.get("train_pipe"), dict) else stage.get("overrides", {})
            if isinstance(src, str):
                try:
                    src = json.loads(src)
                except ValueError:
                    src = {}
            if not isinstance(src, dict):
                continue
            spec = src.get("share_schedule")
            if isinstance(spec, str) and spec:
                spec = json.loads(spec)
            if not spec:
                spec = self._legacy_share_spec(src)
            if spec:
                out.append((index, spec))
        return out

    def _check_share_usable(self, stages) -> None:
        """Refuse at launch -- not hours in -- a schedule that cannot run: an invalid stage schedule, or an
        adaptive one with no progress signal to adapt to (it would hold ``hi`` for the whole run)."""
        specs = [(None, self._share_spec)] + self._stage_share_specs(stages)
        for index, spec in specs:
            where = "the Method" if index is None else f"stage {index}"
            try:
                schedule = ShareSchedule.from_spec(spec)
            except ValueError as exc:
                raise RuntimeError(f"[UnitPort][SHARE] {where}'s Task share schedule is invalid: {exc}") from exc
            meter = self._meter_for(schedule.spec)
            if schedule.mode == "adaptive" and not meter.usable():
                raise RuntimeError(f"[UnitPort][SHARE] {where} adapts the Task share to Task progress, but "
                                   f"{meter.explain_unusable()}")

    # ------------------------------------------------------------------
    # Observation state shared by every path
    # ------------------------------------------------------------------

    def _resolve_obs_manager(self) -> None:
        inner = getattr(self.env, "unwrapped", self.env)
        self._obs_mgr = getattr(inner, "observation_manager", None)
        self._has_critic_group = (
            self._obs_mgr is not None
            and "critic" in (getattr(self._obs_mgr, "group_obs_dim", {}) or {})
        )

    def _read_obs(self, step_obs=None, privileged_raw=None):
        """``(policy_obs, critic_obs)`` after a step: straight from the observation manager when the env has one
        (the wrapper's own obs return has been unreliable in every Isaac Lab release measured), else from what
        env.step returned."""
        mgr = getattr(self, "_obs_mgr", None)
        if mgr is not None:
            result = mgr.compute()
            if not isinstance(result, dict) or "policy" not in result:
                raise RuntimeError(
                    f"[UnitPort][AMP] obs_manager.compute() returned "
                    f"unexpected shape: type={type(result).__name__}"
                )
            obs = _normalize_obs(result["policy"])
            critic = _normalize_obs(result["critic"]) if getattr(self, "_has_critic_group", False) else None
        else:
            obs = _normalize_obs(step_obs)
            critic = _normalize_obs(privileged_raw) if privileged_raw is not None else None
        obs = obs.to(self.device)
        return obs, (critic.to(self.device) if critic is not None else obs)

    def _init_iteration_state(self, obs, critic_obs, amp_obs) -> None:
        """Episode deques, partial sums and the observations the first iteration starts from."""
        self._rewbuffer: deque = deque(maxlen=100)
        self._lenbuffer: deque = deque(maxlen=100)
        # Style-only and task-only episodic means: whether style dominates, whether task signal flows.
        self._style_rewbuffer: deque = deque(maxlen=100)
        self._task_rewbuffer: deque = deque(maxlen=100)
        zeros = lambda: torch.zeros(self._num_envs, dtype=torch.float, device=self.device)  # noqa: E731
        self._cur_reward_sum = zeros()
        self._cur_style_sum = zeros()
        self._cur_task_sum = zeros()
        self._cur_episode_length = zeros()
        self._last_mean_reward = float("-inf")
        self._last_mean_ep_len = 0.0
        self._last_disc_accuracy = 0.5
        self._last_obs = obs
        self._last_critic_obs = critic_obs
        self._last_amp_obs = amp_obs
        self.alg.actor_critic.train()
        self.alg.discriminator.train()

    def _init_staged_buffers(self) -> None:
        """The iteration state for a staged run, read the same way the single-stage path reads it."""
        self._resolve_obs_manager()
        privileged = None
        if self._obs_mgr is None and hasattr(self.env, "get_privileged_observations"):
            privileged = self.env.get_privileged_observations()
        obs, critic_obs = self._read_obs(self.env.get_observations(), privileged)
        amp_obs = _normalize_obs(self.env.get_amp_observations()).to(self.device)
        self._init_iteration_state(obs, critic_obs, amp_obs)

    def _apply_stage_overrides(
        self, overrides: Dict[str, Any], stage_idx: int
    ) -> None:
        """Apply a stage's parameter overrides to the running training state.

        Called at the beginning of each stage. Modifies the discriminator,
        optimizer, and algorithm parameters in-place.
        """
        # Initialize buffers on first stage
        if stage_idx == 0:
            self._init_staged_buffers()

        # ── AMP reward coefficient ──
        if "amp_reward_coef" in overrides:
            val = float(overrides["amp_reward_coef"])
            self.alg.discriminator.amp_reward_coef = val
            print(f"[UnitPort][STAGE]   amp_reward_coef → {val}", flush=True)

        # ── Task share schedule (CS-D8): counted from this stage's first iteration ──
        if "share_schedule" in overrides:
            spec = overrides["share_schedule"]
            self._set_share_schedule(json.loads(spec) if isinstance(spec, str) else spec, "stage override")
        elif "task_reward_lerp" in overrides or "lerp_schedule" in overrides:
            # A v1 document's lerp keys, converted by the one legacy conversion -- never applied raw.
            legacy = self._legacy_share_spec(overrides)
            if legacy is not None:
                self._set_share_schedule(legacy, "converted legacy override")

        # ── Discriminator learning rate ──
        if "disc_lr" in overrides:
            val = float(overrides["disc_lr"])
            for pg in self.alg.optimizer.param_groups:
                if pg.get("name", "").startswith("amp"):
                    pg["lr"] = val
            print(f"[UnitPort][STAGE]   disc_lr → {val}", flush=True)

        # ── Discriminator gradient penalty ──
        if "disc_grad_penalty" in overrides:
            val = float(overrides["disc_grad_penalty"])
            self.alg.amp_disc_grad_penalty = val
            print(f"[UnitPort][STAGE]   disc_grad_penalty → {val}", flush=True)

        # ── Discriminator label smoothing ──
        if "disc_label_smoothing" in overrides:
            val = float(overrides["disc_label_smoothing"])
            self.alg.amp_disc_label_smoothing = val
            print(f"[UnitPort][STAGE]   disc_label_smoothing → {val}", flush=True)

        # ── PPO learning rate ──
        if "learning_rate" in overrides:
            val = float(overrides["learning_rate"])
            # Update base + non-discriminator param groups
            self.alg.learning_rate = val
            for pg in self.alg.optimizer.param_groups:
                if not pg.get("name", "").startswith("amp"):
                    pg["lr"] = val
            print(f"[UnitPort][STAGE]   learning_rate → {val}", flush=True)

        # ── Entropy coefficient ──
        if "entropy_coef" in overrides:
            val = float(overrides["entropy_coef"])
            self.alg.entropy_coef = val
            print(f"[UnitPort][STAGE]   entropy_coef → {val}", flush=True)

        # ── Clip param ──
        if "clip_param" in overrides:
            val = float(overrides["clip_param"])
            self.alg.clip_param = val
            print(f"[UnitPort][STAGE]   clip_param → {val}", flush=True)

        # ── Training mode (PPO ↔ AMP_PPO) ──
        # PPO: the task reward alone (l = 1), the discriminator really frozen (B7), the schedule paused.
        # AMP_PPO: the discriminator trains again and the schedule resumes where it paused.
        if "training_mode" in overrides:
            mode = str(overrides["training_mode"]).strip()
            if mode == "PPO":
                self._current_training_mode = "PPO"
                self.alg.discriminator_frozen = True
                self.alg.discriminator.task_reward_lerp = 1.0
                print("[UnitPort][STAGE]   training_mode → PPO (l=1.0, discriminator frozen, schedule paused)",
                      flush=True)
            elif mode == "AMP_PPO":
                self._current_training_mode = "AMP_PPO"
                self.alg.discriminator_frozen = False
                print(f"[UnitPort][STAGE]   training_mode → AMP_PPO (schedule {self._share.mode}, "
                      f"l={self._share.l:.4f})", flush=True)

    def request_manual_advance(self) -> None:
        """Request the current stage to advance at the next loop check.

        Thread-safe: intended to be called from the UI / telemetry
        thread (e.g. an "Advance Now" button in the training workspace)
        while the training loop runs on a worker thread. Honoured by
        both the v1 (``_learn_staged``) and v2 (``_learn_staged_v2``)
        stage loops. In ``hybrid`` mode this doubles as the visual-check
        approval signal — criteria that otherwise gate on
        ``visual_check_required`` are released when the event fires.
        """
        if not hasattr(self, "_manual_advance_event"):
            self._manual_advance_event = threading.Event()
        self._manual_advance_event.set()

    def _check_advance_criteria(
        self, stage: Dict[str, Any], local_iter: int
    ) -> Tuple[bool, str]:
        """Evaluate whether to advance to the next stage.

        Returns ``(ok, reason)``. ``ok`` is True when all configured
        gates pass and the advance mode allows auto-advance. ``reason``
        is a short string — which gate failed (on False) or which gates
        passed (on True) — surfaced in the runner log so users can tell
        why a stage ended early.
        """
        mode = str(stage.get("advance_mode", "auto")).strip().lower()
        if mode == "manual":
            return False, "manual_mode"

        criteria = stage.get("advance_criteria", {})
        if isinstance(criteria, str):
            import json as _json
            try:
                criteria = _json.loads(criteria)
            except Exception:
                criteria = {}
        if not isinstance(criteria, dict):
            return False, "criteria_not_mapping"

        passed: List[str] = []

        # ── min_iterations ──
        min_iter = int(criteria.get("min_iterations", 0))
        if local_iter < min_iter:
            return False, f"min_iterations({local_iter}<{min_iter})"
        if min_iter > 0:
            passed.append(f"min_iterations>={min_iter}")

        # ── min_mean_episode_length ──
        min_ep_len = float(criteria.get("min_mean_episode_length", 0))
        if min_ep_len > 0:
            if self._last_mean_ep_len < min_ep_len:
                return False, (
                    f"min_mean_episode_length("
                    f"{self._last_mean_ep_len:.1f}<{min_ep_len:.1f})"
                )
            passed.append(f"ep_len>={min_ep_len:.1f}")

        # ── min_mean_reward ──
        min_rew = criteria.get("min_mean_reward")
        if min_rew is not None:
            if self._last_mean_reward < float(min_rew):
                return False, (
                    f"min_mean_reward("
                    f"{self._last_mean_reward:.3f}<{float(min_rew):.3f})"
                )
            passed.append(f"reward>={float(min_rew):.3f}")

        # ── disc_accuracy_range ──
        disc_range = criteria.get("disc_accuracy_range")
        if disc_range and isinstance(disc_range, (list, tuple)) and len(disc_range) == 2:
            lo, hi = float(disc_range[0]), float(disc_range[1])
            if not (lo <= self._last_disc_accuracy <= hi):
                return False, (
                    f"disc_accuracy({self._last_disc_accuracy:.3f} "
                    f"not in [{lo:.2f},{hi:.2f}])"
                )
            passed.append(f"disc_acc∈[{lo:.2f},{hi:.2f}]")

        # ── min_task_progress: the same Task-progress signal the share schedule reads (CS-D8) ──
        min_prog = criteria.get("min_task_progress")
        if min_prog is not None:
            prog = self._share.ema_progress
            if prog is None or prog < float(min_prog):
                shown = "unavailable" if prog is None else f"{prog:.3f}"
                return False, f"min_task_progress({shown}<{float(min_prog):.3f})"
            passed.append(f"task_progress>={float(min_prog):.3f}")

        # ── Hybrid: visual check gate ──
        # Released by request_manual_advance() — when the event is set
        # (and will be cleared by the caller after this returns True)
        # the visual-check requirement is considered approved.
        if mode == "hybrid" and criteria.get("visual_check_required"):
            ev = getattr(self, "_manual_advance_event", None)
            if ev is None or not ev.is_set():
                # Rate-limit the reminder: only log on every eval window
                # that criteria passed — not spammed every iteration.
                print(
                    f"[UnitPort][STAGE] Criteria met but "
                    f"visual_check_required=true. Waiting for manual "
                    f"approval (call request_manual_advance).",
                    flush=True,
                )
                return False, "awaiting_visual_approval"
            passed.append("visual_approved")

        reason = ",".join(passed) if passed else "no_gates_configured"
        return True, reason

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save(self, path: str, infos: Optional[Dict[str, Any]] = None) -> None:
        from application.training.policy_checkpoint import stamp_checkpoint
        torch.save(
            stamp_checkpoint(self, {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "discriminator_state_dict": self.alg.discriminator.state_dict(),
                "amp_normalizer": self.alg.amp_normalizer.state_dict()
                if hasattr(self.alg.amp_normalizer, "state_dict")
                else self.alg.amp_normalizer,
                "iter": self.current_learning_iteration,
                "infos": infos,
                # The Task-share schedule's own state (CS-D6), so a resumed run continues the same `l`.
                "share": self._share_checkpoint_state(),
                # The discriminator's movement columns, by name: a resume must find the same ones.
                "amp_tags": list(self._tag_registry.id_to_name) if self._tag_registry is not None else [],
            }),
            path,
        )

    @staticmethod
    def _translate_rsl_rl_ppo_state_dict(loaded: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
        """Translate a stock RSL-RL PPO checkpoint to this runner's key layout.

        Stock RSL-RL (the ``OnPolicyRunner`` / ``MLPModel`` path) saves
        the actor and critic under separate top-level keys with MLP
        weights named ``mlp.N.weight`` / ``mlp.N.bias``:

            {
              "actor_state_dict":  {"mlp.0.weight": ..., "mlp.0.bias": ...,
                                    ..., "distribution.std_param": ...},
              "critic_state_dict": {"mlp.0.weight": ..., ...},
              "optimizer_state_dict": ...,
              "iter": ...,
            }

        This runner's ``ActorCritic`` uses ``nn.Sequential`` for actor /
        critic, so its state_dict keys are ``actor.N.weight``,
        ``critic.N.weight``, and a top-level ``std`` parameter.

        Returns a merged ``model_state_dict``-shaped dict when the input
        looks like the stock format, or ``None`` when it does not (in
        which case the caller should fall back to the native format).
        """
        if not isinstance(loaded, dict):
            return None
        if "actor_state_dict" not in loaded or "critic_state_dict" not in loaded:
            return None

        actor_sd = loaded["actor_state_dict"]
        critic_sd = loaded["critic_state_dict"]
        merged: Dict[str, torch.Tensor] = {}
        for k, v in actor_sd.items():
            if k.startswith("mlp."):
                merged[f"actor.{k[len('mlp.'):]}"] = v
            elif k == "distribution.std_param":
                # RSL-RL stores the learned std here; this runner uses
                # a top-level ``std`` Parameter of the same shape.
                merged["std"] = v
        for k, v in critic_sd.items():
            if k.startswith("mlp."):
                merged[f"critic.{k[len('mlp.'):]}"] = v
        return merged

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        *,
        warm_start_actor: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Load a checkpoint.

        Parameters
        ----------
        path
            Absolute path to a ``.pt`` produced by either this runner
            (full AMP state) or by a pure PPO ``OnPolicyRunner``.
        load_optimizer
            Whether to restore optimizer state. Ignored when
            ``warm_start_actor`` is True.
        warm_start_actor
            When True, load only the actor-critic weights and keep the
            discriminator, amp_normalizer, optimizer, and iteration
            counter freshly initialized. This is the path used to seed
            an AMP-PPO run from a pure PPO checkpoint (which has no
            ``discriminator_state_dict``), and also to reset optimizer
            momentum when switching tasks / reward layouts while
            keeping the actor weights.

            The actor-critic load uses ``strict=False`` so extra keys
            in the checkpoint (e.g. unused heads from an older code
            path) do not abort the load. Shape mismatch is still
            raised — that is a genuine architecture error the user
            must fix by aligning ``actor_hidden_dims`` / observation
            layout with the source checkpoint.
        """
        # The path argument arrives from the launcher's resume / warm-start
        # arg, which is wired to the GUI's checkpoint picker. The picker can
        # point at any file the user chose, so this is an untrusted-possible
        # pickle path. Funnel through load_checkpoint_safely: a matching
        # .sha256 sidecar unlocks weights_only=False; otherwise the loader
        # first tries weights_only=True and falls back only after explicit
        # user consent. Plan P1-1.
        from application.training._ckpt_safety import load_checkpoint_safely
        loaded = load_checkpoint_safely(path)
        from application.training.policy_checkpoint import guard_checkpoint
        guard_checkpoint(self, loaded, warm=warm_start_actor)

        # Detect checkpoint format. Two shapes are accepted:
        #
        #   (a) Native AMP runner format — ``model_state_dict`` key
        #       (produced by this runner's own ``save()``).
        #   (b) Stock RSL-RL PPO format — separate ``actor_state_dict``
        #       and ``critic_state_dict`` keys with ``mlp.N.*`` naming.
        #       Translated to (a) via ``_translate_rsl_rl_ppo_state_dict``.
        #       Only valid for warm-start (no discriminator / amp_normalizer).
        model_sd: Optional[Dict[str, torch.Tensor]] = None
        if "model_state_dict" in loaded:
            model_sd = loaded["model_state_dict"]
        else:
            translated = self._translate_rsl_rl_ppo_state_dict(loaded)
            if translated is not None:
                if not warm_start_actor:
                    raise KeyError(
                        f"Checkpoint at {path!r} is a stock RSL-RL PPO "
                        f"checkpoint (actor_state_dict / critic_state_dict "
                        f"format). Full resume into AMP-PPO is not possible "
                        f"because the checkpoint has no discriminator / "
                        f"optimizer-for-discriminator state. Set Start Point "
                        f"load_mode='warm_start_actor' to seed the actor "
                        f"from this checkpoint instead."
                    )
                model_sd = translated
                print(
                    f"[UnitPort][AMP] Translated RSL-RL PPO checkpoint "
                    f"(mlp.N.* → actor.N.* / critic.N.*), "
                    f"{len(model_sd)} tensors.",
                    flush=True,
                )

        if model_sd is None:
            raise KeyError(
                f"Checkpoint at {path!r} has no 'model_state_dict' key and "
                f"is not in stock RSL-RL PPO format — cannot be loaded by "
                f"AmpOnPolicyRunner. Keys present: "
                f"{sorted(loaded.keys()) if isinstance(loaded, dict) else type(loaded).__name__}"
            )

        # A one-head critic checkpoint (before the task / style value heads) seeds both heads from its one head.
        model_sd, widened = adapt_value_heads(self.alg.actor_critic, model_sd)
        if widened:
            print(f"[UnitPort][AMP] {os.path.basename(path)} has a one-head critic; both value heads (task, "
                  f"style) start from it and the optimizer state is not restored", flush=True)
        try:
            if warm_start_actor and getattr(self, '_unitport_policy_interface', None) is not None:
                model_sd = {key: value for key, value in model_sd.items() if key.startswith(('actor.', 'memory_a.')) or key == 'std'}
            self.alg.actor_critic.load_state_dict(
                model_sd, strict=not warm_start_actor
            )
        except RuntimeError as exc:
            # Shape mismatch — almost always an architecture mismatch
            # between the canvas ``il_policy_network`` and the source
            # run's saved dims. Surface a clear, actionable message.
            raise RuntimeError(
                f"[AMP] actor-critic load_state_dict failed against "
                f"checkpoint {path!r}. Typical cause: the current canvas's "
                f"actor/critic hidden dims or the observation layout do "
                f"not match the source run. Underlying error: {exc}"
            ) from exc

        if warm_start_actor:
            # Actor-only warm start: discriminator, amp_normalizer, and
            # optimizer stay freshly initialized; iteration counter
            # resets so the new run's logs start at 0.
            self.current_learning_iteration = 0
            return loaded.get("infos")

        # ── Full resume (AMP ckpt expected) ─────────────────────────
        disc_state = loaded.get("discriminator_state_dict")
        if disc_state is None:
            raise KeyError(
                f"Checkpoint {path!r} has no 'discriminator_state_dict' — "
                f"this looks like a pure PPO checkpoint, not an AMP run. "
                f"Use warm_start_actor=True (Start Point load_mode="
                f"'warm_start_actor') to seed an AMP run from a PPO "
                f"checkpoint."
            )
        check_discriminator_columns(loaded, self._tag_registry, path)
        try:
            self.alg.discriminator.load_state_dict(disc_state)
        except RuntimeError as exc:
            raise RuntimeError(
                f"[AMP] the discriminator in {path!r} has a different shape from this canvas's (its movement "
                f"columns or its style features changed). Start a new run, or use Start Point load_mode="
                f"'warm_start_actor' to keep only the policy. Underlying error: {exc}") from exc

        norm_state = loaded.get("amp_normalizer")
        if isinstance(norm_state, dict) and hasattr(self.alg.amp_normalizer, "load_state_dict"):
            self.alg.amp_normalizer.load_state_dict(norm_state)
        elif norm_state is not None:
            # Legacy checkpoints stored the whole Normalizer object
            self.alg.amp_normalizer = norm_state

        if load_optimizer and "optimizer_state_dict" in loaded and not widened:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        self.current_learning_iteration = int(loaded.get("iter", 0))
        self._restore_share(loaded.get("share"), path)
        return loaded.get("infos")

    def _share_checkpoint_state(self) -> Optional[Dict[str, Any]]:
        """``None`` for a runner built without a schedule (a hand-assembled runner that only saves weights)."""
        share = getattr(self, "_share", None)
        if share is None:
            return None
        return dict(share.state_dict(), stage=int(getattr(self, "_stage_idx", 0)),
                    training_mode=getattr(self, "_current_training_mode", "AMP_PPO"))

    def _restore_share(self, state, path: str) -> None:
        """The checkpoint's Task-share state (B2, CS-D6). A changed schedule restarts from the new spec and says so
        once; a checkpoint from before the schedule existed restarts it too, and says that."""
        if getattr(self, "_share", None) is None:
            return
        name = os.path.basename(path)
        if isinstance(state, dict) and int(state.get("stage", 0)) != int(self._stage_idx):
            # A stage carry: the previous stage's state, while this stage already holds its own schedule.
            print(f"[UnitPort][SHARE] {name} holds stage {int(state.get('stage', 0))}'s Task share; stage "
                  f"{int(self._stage_idx)} keeps its own schedule (l={self._share.l:.4f})", flush=True)
            return
        if state is None:
            self._share_resume_notice = f"{name} predates the Task share schedule; it starts from its first value"
        elif self._share.load_state_dict(state):
            self._share_resume_notice = None
            print(f"[UnitPort][SHARE] resumed from {name}: l={self._share.l:.4f} "
                  f"stage_local_iter={self._share.stage_local_iter} status={self._share.status}", flush=True)
            self.alg.discriminator.task_reward_lerp = float(self._share.l)
            return
        else:
            self._share_resume_notice = (f"the Task share schedule changed since {name} was saved; it restarts "
                                         f"from the new schedule")
        print(f"[UnitPort][SHARE] {self._share_resume_notice}", flush=True)

    def prepare_inference_observations(self, observations, device=None):
        """Use the AMP training tensor boundary for deterministic inference."""
        obs = _normalize_obs(observations)
        if obs is None or obs.ndim != 2 or obs.shape[-1] != self._num_obs:
            actual = tuple(obs.shape) if obs is not None else None
            raise ValueError(f"AMP inference observation shape {actual} does not match (num_envs, {self._num_obs})")
        return obs.to(self.device if device is None else device)

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
