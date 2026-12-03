"""PPO learning-rate groups (training_method_panel_design.md §6.2): fixed critic rate, adaptive-rate bounds.

Used by ``rsl_grouped_ppo.UnitportPPO`` and ``amp/algorithms/rsl_amp_ppo.AMPPPO``. ``state_dict()`` keeps the
optimizer's original group layout, so checkpoints load with or without these fields. No heavy imports.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


def check(critic_learning_rate: Optional[float], lr_min: Optional[float], lr_max: Optional[float]) -> tuple:
    """Each value None (unset) or a positive finite rate; ``lr_min <= lr_max`` when both are set."""
    out = []
    for name, v in (("critic_learning_rate", critic_learning_rate), ("lr_min", lr_min), ("lr_max", lr_max)):
        if v is None:
            out.append(None)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be a positive learning rate, got {v!r}")
        out.append(float(v))
    if out[1] is not None and out[2] is not None and out[1] > out[2]:
        raise ValueError(f"lr_min {out[1]} is above lr_max {out[2]}")
    return tuple(out)


def active(critic_learning_rate, lr_min, lr_max) -> bool:
    return any(v is not None for v in (critic_learning_rate, lr_min, lr_max))


def _ids(params) -> List[int]:
    return [id(p) for p in params]


def install(alg: Any, *, original: Sequence[Sequence[Any]], groups: Sequence[Dict[str, Any]], actor: int,
            critic: Optional[int], critic_learning_rate: Optional[float], lr_min: Optional[float],
            lr_max: Optional[float]) -> None:
    """Replace ``alg.optimizer`` (still empty: call right after construction).

    ``original``: the parameter lists of the optimizer's own groups, in order (the checkpoint layout).
    ``groups``: the new groups as ``{"params": [...], **hyperparameters}``; ``actor`` / ``critic`` index them.
    The adaptive bounds apply only while ``alg.schedule == "adaptive"``: a fixed rate is the user's own number.
    """
    old = alg.optimizer
    if any(old.state.values()):
        raise RuntimeError("lr_groups.install must run before the first optimizer step")
    base = type(old)
    orig_ids = [_ids(g) for g in original]
    new_ids = [_ids(g["params"]) for g in groups]
    if sorted(i for g in orig_ids for i in g) != sorted(i for g in new_ids for i in g):
        raise ValueError("lr_groups: the new groups must hold exactly the optimizer's parameters")
    owner = {i: n for n, g in enumerate(new_ids) for i in g}
    orig_owner = {i: k for k, g in enumerate(orig_ids) for i in g}
    # Hyperparameters of an original group come from the new group holding its first parameter (the actor's).
    orig_src = [owner[g[0]] for g in orig_ids]
    new_src = [orig_owner[g[0]] for g in new_ids]

    def enforce(opt) -> None:
        g0 = opt.param_groups[actor]
        if (lr_min is not None or lr_max is not None) and getattr(alg, "schedule", None) == "adaptive":
            lr = float(g0["lr"])
            if lr_min is not None:
                lr = max(lr_min, lr)
            if lr_max is not None:
                lr = min(lr_max, lr)
            g0["lr"] = lr
            alg.learning_rate = lr
        if critic is not None and critic_learning_rate is not None:
            opt.param_groups[critic]["lr"] = critic_learning_rate

    def remap(sd: Dict[str, Any], src_ids, dst_ids, dst_src) -> Dict[str, Any]:
        src_flat = [i for g in src_ids for i in g]
        dst_pos = {i: n for n, i in enumerate(i for g in dst_ids for i in g)}
        state = {dst_pos[pid]: sd["state"][n] for n, pid in enumerate(src_flat) if n in sd["state"]}
        out, start = [], 0
        for k, g in enumerate(dst_ids):
            row = {key: v for key, v in sd["param_groups"][dst_src[k]].items() if key != "params"}
            row["params"] = list(range(start, start + len(g)))
            start += len(g)
            out.append(row)
        return {"state": state, "param_groups": out}

    def step(self, closure=None):
        enforce(self)
        return base.step(self, closure)

    def state_dict(self):
        return remap(base.state_dict(self), new_ids, orig_ids, orig_src)

    def load_state_dict(self, sd):
        if len(sd["param_groups"]) == len(orig_ids) and \
                [len(g["params"]) for g in sd["param_groups"]] == [len(g) for g in orig_ids]:
            sd = remap(sd, orig_ids, new_ids, new_src)
        base.load_state_dict(self, sd)
        enforce(self)

    cls = type("UnitportLrGroups" + base.__name__, (base,),
               {"step": step, "state_dict": state_dict, "load_state_dict": load_state_dict,
                "_unitport_lr_groups": True})
    alg.optimizer = cls([dict(g) for g in groups], **dict(old.defaults))
    enforce(alg.optimizer)


def split_actor_critic(group: Dict[str, Any], critic_params, critic_learning_rate: float) -> List[Dict[str, Any]]:
    """One actor-critic group -> [actor (every parameter not in ``critic_params``, std included), critic]."""
    critic_ids = set(_ids(critic_params))
    params = list(group["params"])
    hyper = {k: v for k, v in group.items() if k != "params"}
    actor_g = dict(hyper, params=[p for p in params if id(p) not in critic_ids])
    critic_g = dict(hyper, params=[p for p in params if id(p) in critic_ids], lr=critic_learning_rate)
    if "name" in hyper:
        critic_g["name"] = "critic"
    if not critic_g["params"] or not actor_g["params"]:
        raise ValueError("lr_groups: the actor-critic group holds no critic or no actor parameters")
    return [actor_g, critic_g]
