"""Advantage normalization for one policy trained on several Task categories (training_pipeline_design.md §4.4 item 3).

``global`` is the PPO default: every advantage of the rollout shares one mean and one std. ``grouped`` normalizes
each Task category on its own, the category being the env's episode owner as the ``task_mode`` observation states
it. The reason is scale: an AMP-trained category earns ``(1-lerp)*style + lerp*task`` while a PPO-trained one
earns the task reward alone, so one global std lets the larger group set the step size of every other group.

One implementation for both trainers: the rsl_rl PPO subclass (``rsl_grouped_ppo``) and the vendored AMP-PPO
(``amp.algorithms.rsl_amp_ppo``) call :func:`normalize` with the group ids :func:`group_ids` reads off the stored
observations, at the column range :func:`task_mode_columns` measured on the built observation manager.
"""
from __future__ import annotations

import math

GLOBAL = "global"
GROUPED = "grouped"
MODES = (GLOBAL, GROUPED)
#: rsl_rl PPO.compute_returns and the vendored AMP RolloutStorage both divide by (std + 1e-8).
EPS = 1e-8
#: The observation term the compiler emits for the episode owner (env_cfg_compiler ``_task_mode_obs_terms``).
TASK_MODE_TERM = "task_mode"


def check_mode(mode):
    """The configured mode, or a refusal naming the allowed values."""
    if mode not in MODES:
        raise ValueError(f"advantage_norm must be one of {list(MODES)}, got {mode!r}")
    return mode


def task_mode_columns(observation_manager, group="policy", term=TASK_MODE_TERM):
    """``{"obs_group", "start", "stop"}``: where the ``task_mode`` one-hot sits in the flat observation of ``group``.

    Measured on the built manager (term order and widths), never re-derived from the canvas. A group without the
    term cannot be grouped: the env has no episode owner, so ``grouped`` is refused rather than silently global."""
    names = list(observation_manager.active_terms.get(group, []))
    dims = list(observation_manager.group_obs_term_dim.get(group, []))
    if term not in names or len(names) != len(dims):
        raise ValueError(f"advantage_norm_grouped_needs_task_mode: observation group {group!r} has no {term!r} term; "
                         "grouped advantages need a Task with several categories sharing the environments")
    index = names.index(term)
    start = sum(int(math.prod(d)) for d in dims[:index])
    return {"obs_group": group, "start": start, "stop": start + int(math.prod(dims[index]))}


def launch_group(observation_manager, declared):
    """The column range for the compiled ``PPORunnerCfg.advantage_group_obs`` (``{group, term, modes}``), checked
    against the built env: the one-hot must be exactly as wide as the Task categories the compiler listed."""
    if not isinstance(declared, dict) or not declared.get("group") or not declared.get("term"):
        raise ValueError("advantage_norm grouped needs advantage_group_obs {group, term, modes} in the compiled cfg")
    cols = task_mode_columns(observation_manager, str(declared["group"]), str(declared["term"]))
    modes = declared.get("modes")
    if isinstance(modes, list) and modes and len(modes) != cols["stop"] - cols["start"]:
        raise ValueError(f"advantage_norm: the compiled cfg lists {len(modes)} Task categories, the built "
                         f"{declared['term']!r} observation is {cols['stop'] - cols['start']} wide")
    return cols


def group_ids(observations, start, stop):
    """Per-sample owner id from the one-hot columns ``[start, stop)``; ``-1`` where no column is set (not drawn yet)."""
    import torch
    onehot = observations[..., start:stop]
    if onehot.shape[-1] < 1:
        raise ValueError("advantage_norm: the task_mode column range is empty")
    ids = onehot.argmax(dim=-1)
    return torch.where(onehot.amax(dim=-1) > 0.5, ids, torch.full_like(ids, -1))


def normalize(advantages, groups=None, mode=GLOBAL, eps=EPS):
    """Normalized advantages. ``global`` is byte-for-byte the PPO formula; ``grouped`` applies it within each group
    (a group of one sample is centred only, since a one-sample std is undefined)."""
    check_mode(mode)
    if mode == GLOBAL:
        return (advantages - advantages.mean()) / (advantages.std() + eps)
    if groups is None:
        raise ValueError("advantage_norm grouped needs a group id per sample")
    ids = groups.reshape(advantages.shape) if groups.numel() == advantages.numel() else None
    if ids is None:
        raise ValueError(f"advantage_norm: {groups.numel()} group ids for {advantages.numel()} advantages")
    out = advantages.clone()
    for gid in ids.unique():
        rows = ids == gid
        part = advantages[rows]
        if part.numel() < 2:
            out[rows] = part - part.mean()
        else:
            out[rows] = (part - part.mean()) / (part.std() + eps)
    return out
