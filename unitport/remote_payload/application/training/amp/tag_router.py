# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""Command → motion_tag routing for command-conditioned AMP sampling.

Connects the Training Motion Node's design intent (each task_item binds a
command range to a reference clip) to the discriminator's expert
sampling: when env *i* is tracking a command that falls inside task
``T``'s ``command_ranges``, the disc's expert transitions for env *i*
must come from the clip(s) bound to task ``T`` — **not** a uniform mix
over all enabled clips.

Without this routing, policy tracking "walk +x" is compared by the
discriminator against a random mix of stand / trot / turn expert
transitions. No policy can match that union, so ``disc_acc`` floors at
~0.93/1.00 regardless of how close policy motion gets to the trot
mocap. This module is the missing link.

Pure Python + numpy + torch. No Isaac Lab / no RSL-RL deps so it's
unit-testable in the main venv.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Sentinel for "no matching task" — callers should treat this as a
# fallback (e.g., skip sampling for that row or fall back to uniform).
UNKNOWN_TAG_ID: int = -1
NO_REFERENCE_TAG_ID: int = -2


def runtime_motion_tags(command_manager, task_items, registry):
    """``(tags, weights, tag_b, weight_b)``; see :func:`runtime_motion_routing`."""
    return runtime_motion_routing(command_manager, task_items, registry)[:4]


def runtime_motion_routing(command_manager, task_items, registry, extras=None):
    """Route by the sampler's actual masks and each trigger's live envelope.

    Called BEFORE env.step: post-step commands may already belong to the next
    interval or the reset episode. A refinement overrides its referenced parent.
    Trigger windows override continuous style while their envelope is positive.
    The fifth value, ``fill``, is the share of each env's style reward that no reference
    covers and that goes back to the task reward instead (direction matching).

    ``extras``: a list the caller passes to receive the references beyond ``tag_b`` as
    ``(tag, weight)`` pairs; an IF branch fading into another can score one env against
    up to four references (two spokes x two branches, project_upgrade_design.md §20.4).
    """
    import torch

    base = command_manager.get_term("base_velocity")
    masks = base._active_mask
    ids = {str(item["id"]): i for i, item in enumerate(base.cfg.items)}
    tags = torch.full((masks.shape[0],), NO_REFERENCE_TAG_ID,
                      dtype=torch.long, device=masks.device)
    weights = torch.zeros((masks.shape[0],), device=masks.device)
    # A Still or Slot reference is not a movement the sampler draws: it is where a
    # movement's commands are routed (by size or by direction), so it never owns a mask.
    continuous = [t for t in task_items
                  if t.activation.get("type") not in ("triggered",) + ROUTED_TYPES]
    by_id = {t.id: t for t in continuous}

    def depth(item):
        n, parent, seen = 0, item.activation.get("parent"), {item.id}
        while parent:
            if parent in seen:
                raise ValueError(f"cyclic reference refinement at {parent!r}")
            seen.add(parent)
            n += 1
            parent = by_id[parent].activation.get("parent") if parent in by_id else None
        return n

    for item in sorted(continuous, key=depth):
        if item.id not in ids:
            raise ValueError(f"reference move {item.id!r} is absent from sampler items")
        active = masks[:, ids[item.id]].bool()
        tags[active] = registry.get_id(item.id)
        weights[active] = 1.0
    trigger_weight = torch.zeros_like(weights)
    for item in task_items:
        if item.activation.get("type") != "triggered":
            continue
        envelope = command_manager.get_term(item.id).command[:, 0]
        active = envelope > trigger_weight
        tags[active] = registry.get_id(item.id)
        weights[active] = envelope[active]
        trigger_weight = torch.maximum(trigger_weight, envelope)

    tag_b, weight_b = _blend_unreferenced_headings(
        base, continuous, registry, tags, weights)
    fill = torch.zeros_like(weights)
    # Still first: a standing env leaves its movement's tag, so direction routing skips it.
    _route_still(base, task_items, registry, tags, weights, tag_b, weight_b, fill,
                 trigger_weight > 0)
    _route_slots(base, task_items, registry, tags, weights, tag_b, weight_b, fill,
                 trigger_weight > 0)
    # Last: the reference each resolved slot stands for is swapped for the IF row in force (D22).
    _route_branches(command_manager, task_items, registry, tags, weights, tag_b, weight_b, fill,
                    extras)
    return tags, weights, tag_b, weight_b, fill


# A Slot reference teaches one direction of one movement; a Still reference teaches the
# zero command. Both are routed to here from the movement the sampler drew. A Branch
# reference is one IF row of a slot: routed to from the slot's own reference.
ROUTED_TYPES = ("slot", "still", "branch")


def branch_table(task_items, registry):
    """``{anchor tag: (if id, {row: branch tag})}`` from the compiled ``branch`` items."""
    table = {}
    for item in task_items:
        act = item.activation
        if act.get("type") != "branch":
            continue
        bt, at = registry.get_id(item.id), registry.get_id(str(act.get("anchor", "")))
        if bt < 0 or at < 0:
            continue
        fid, rows = table.setdefault(at, (str(act.get("if")), {}))
        if fid != str(act.get("if")):
            raise ValueError(f"reference {act.get('anchor')!r} is fed by two IFs ({fid}, {act.get('if')})")
        rows[int(act["row"])] = bt
    return table


def _route_branches(command_manager, task_items, registry, tags, weights, tag_b, weight_b, fill, extras):
    """An IF decides which clip a slot uses now: the slot's tag becomes its passing row's branch tag.

    Read from the ``motion_signals`` command term (motion_signal_runtime.py): per env and IF the row in
    force, the row it fades out of and how far the fade has come. During a fade the old row keeps
    ``1 - alpha`` of the slot's weight and the new one ``alpha``. A slot whose IF passes no row (and has no
    Otherwise) has no reference: its share of the style reward goes back to the task reward (``fill``),
    and an env left with no reference at all trains on the task reward alone (``NO_REFERENCE``).
    """
    import torch

    table = branch_table(task_items, registry)
    if not table:
        return
    term = command_manager.get_term("motion_signals")
    if_ids, cur, prev, alpha = term.branch_state()
    col = {str(f): i for i, f in enumerate(if_ids)}
    device = tags.device
    n_tags = max(int(registry.num_tags), 1)
    rmax = max(max(rows) + 1 for _, rows in table.values())
    anchor_if = torch.full((n_tags,), -1, dtype=torch.long, device=device)
    lut = torch.full((n_tags, rmax), NO_REFERENCE_TAG_ID, dtype=torch.long, device=device)
    for at, (fid, rows) in table.items():
        if fid not in col:
            raise ValueError(f"{fid} feeds a slot and the motion_signals term does not evaluate it")
        anchor_if[at] = col[fid]
        for r, bt in rows.items():
            lut[at, r] = bt
    cur, prev, alpha = cur.to(device), prev.to(device), alpha.to(device).to(weights.dtype)

    def resolve(t, w):
        safe = t.clamp_min(0)
        ci = anchor_if[safe]
        hit = (t >= 0) & (ci >= 0)
        ci = ci.clamp_min(0).unsqueeze(1)
        c, p, a = cur.gather(1, ci)[:, 0], prev.gather(1, ci)[:, 0], alpha.gather(1, ci)[:, 0]

        def tag_of(r):
            ok = (r >= 0) & (r < rmax)
            return torch.where(ok, lut[safe, r.clamp(0, rmax - 1)], torch.full_like(r, NO_REFERENCE_TAG_ID))

        fade = (a < 1.0) & (p >= 0)
        a = torch.where(fade, a, torch.ones_like(a))
        return hit, (tag_of(c), w * a), (torch.where(fade, tag_of(p), torch.full_like(p, NO_REFERENCE_TAG_ID)),
                                         w * (1.0 - a))

    hit_a, a_cur, a_prev = resolve(tags, weights)
    hit_b, b_cur, b_prev = resolve(tag_b, weight_b)
    touched = hit_a | hit_b
    if not bool(touched.any()):
        if extras is not None:
            extras.extend([(torch.full_like(tags, NO_REFERENCE_TAG_ID), torch.zeros_like(weights))] * 2)
        return
    keep_a = (tags, weights)
    keep_b = (tag_b, weight_b)
    none_t = torch.full_like(tags, NO_REFERENCE_TAG_ID)
    none_w = torch.zeros_like(weights)
    cand_t = torch.stack([torch.where(hit_a, a_cur[0], keep_a[0]), torch.where(hit_a, a_prev[0], none_t),
                          torch.where(hit_b, b_cur[0], keep_b[0]), torch.where(hit_b, b_prev[0], none_t)], dim=1)
    cand_w = torch.stack([torch.where(hit_a, a_cur[1], keep_a[1]), torch.where(hit_a, a_prev[1], none_w),
                          torch.where(hit_b, b_cur[1], keep_b[1]), torch.where(hit_b, b_prev[1], none_w)], dim=1)
    valid = (cand_t >= 0) & (cand_w > 0)
    lost = torch.where(valid, torch.zeros_like(cand_w), cand_w).sum(dim=1)
    order = torch.sort((~valid).to(torch.int8), dim=1, stable=True).indices
    cand_t = torch.where(valid, cand_t, torch.full_like(cand_t, NO_REFERENCE_TAG_ID)).gather(1, order)
    cand_w = torch.where(valid, cand_w, torch.zeros_like(cand_w)).gather(1, order)
    any_ref = valid.any(dim=1)
    idx = touched.nonzero(as_tuple=True)[0]
    tags[idx] = cand_t[idx, 0]
    weights[idx] = cand_w[idx, 0]
    tag_b[idx] = cand_t[idx, 1]
    weight_b[idx] = cand_w[idx, 1]
    fill[idx] = torch.where(any_ref[idx], (fill[idx] + lost[idx]).clamp(0.0, 1.0), torch.zeros_like(lost[idx]))
    if extras is not None:
        for k in (2, 3):
            t = torch.where(touched, cand_t[:, k], none_t)
            w = torch.where(touched, cand_w[:, k], none_w)
            extras.append((t, w))
ANY_SLOT = ""
STILL_SLOT = "still"
# The four planar spokes, counter-clockwise from forward, and the two turns.
_SPOKES = (("lin_vel_x.pos", 0.0), ("lin_vel_y.pos", 0.5 * math.pi),
           ("lin_vel_x.neg", math.pi), ("lin_vel_y.neg", 1.5 * math.pi))


def _item_reach(base, ids, item_id):
    """(planar, yaw) magnitudes that count as a full command for this movement."""
    i = ids.get(str(item_id))
    rng = (base.cfg.items[i].get("ranges") if i is not None and isinstance(base.cfg.items[i], dict) else None) or {}

    def top(*keys):
        vals = [abs(float(v)) for k in keys for v in (rng.get(k) or ()) if v is not None]
        return max(vals) if vals and max(vals) > 1e-6 else 1.0
    return top("lin_vel_x", "lin_vel_y"), top("ang_vel_z")


def _route_slots(base, task_items, registry, tags, weights, tag_b, weight_b, fill, triggered):
    """Direction matching (style match = Direction): a movement's env is scored against the
    Slot reference its command points at.

    A planar command sits between two neighbouring spokes and is scored against both, mixed
    by angle (the two one-hot passes the heading blend already uses). A spoke with no clip
    falls back to the movement's Any clip, or else contributes no style: its share of the
    style reward goes back to the task reward (``fill``), so an uncovered direction trains
    on the task reward alone instead of on a diluted mix. A turn-dominated command is
    scored against its turn slot the same way.
    """
    import torch

    slots = {}
    for item in task_items:
        act = item.activation
        if act.get("type") != "slot":
            continue
        tid = registry.get_id(item.id)
        if tid >= 0:
            slots.setdefault(str(act.get("parent")), {})[str(act.get("slot", ""))] = tid
    if not slots:
        return
    ids = {str(item["id"]): i for i, item in enumerate(base.cfg.items)}
    cmd = base.command
    two_pi = 2.0 * math.pi
    for parent, by_slot in slots.items():
        ptid = registry.get_id(parent)
        if ptid < 0:
            continue
        rows = (tags == ptid) & ~triggered
        if not bool(rows.any()):
            continue
        any_tag = by_slot.get(ANY_SLOT, NO_REFERENCE_TAG_ID)
        v_top, w_top = _item_reach(base, ids, parent)
        c = cmd[rows]
        planar = c[:, :2].norm(dim=1) / v_top
        yaw = c[:, 2].abs() / w_top
        n = int(c.shape[0])
        ta = torch.full((n,), NO_REFERENCE_TAG_ID, dtype=torch.long, device=tags.device)
        tb = torch.full_like(ta, NO_REFERENCE_TAG_ID)
        wa = torch.zeros((n,), device=weights.device)
        wb = torch.zeros_like(wa)

        def pick(slot):
            return by_slot.get(slot, any_tag)

        turn = (yaw >= planar) & (yaw > 1e-4)
        for sign, slot in ((1.0, "yaw.pos"), (-1.0, "yaw.neg")):
            m = turn & ((c[:, 2] * sign) > 0)
            t = pick(slot)
            if t >= 0 and bool(m.any()):
                ta[m] = t
                wa[m] = 1.0
        move = ~turn & (planar > 1e-4)
        if bool(move.any()):
            theta = torch.atan2(c[:, 1], c[:, 0]) % two_pi
            for k, (slot_a, ang_a) in enumerate(_SPOKES):
                slot_b, _ = _SPOKES[(k + 1) % len(_SPOKES)]
                frac = ((theta - ang_a) % two_pi) / (0.5 * math.pi)
                inside = move & (frac >= 0.0) & (frac < 1.0)
                if not bool(inside.any()):
                    continue
                t_a, t_b = pick(slot_a), pick(slot_b)
                w_a, w_b = (1.0 - frac).clamp(0.0, 1.0), frac.clamp(0.0, 1.0)
                if t_a >= 0 and t_b >= 0 and t_a == t_b:
                    ta[inside], wa[inside] = t_a, 1.0
                    continue
                if t_a < 0:
                    t_a, t_b, w_a, w_b = t_b, t_a, w_b, w_a
                if t_a >= 0:
                    ta[inside] = t_a
                    wa[inside] = w_a[inside]
                if t_b >= 0:
                    tb[inside] = t_b
                    wb[inside] = w_b[inside]
        idx = rows.nonzero(as_tuple=True)[0]
        tags[idx] = ta
        weights[idx] = wa
        tag_b[idx] = tb
        weight_b[idx] = wb
        fill[idx] = torch.where(ta >= 0, (1.0 - wa - wb).clamp(0.0, 1.0), torch.zeros_like(wa))


def idle_band(base):
    """(lo, hi) per channel: the Idle buffer the command term samples against, in its own units.

    project_upgrade_design.md D22 20.3: the one buffer the Task authors (Cruise axes in m/s through the
    reference scale, Push axes in stick travel). A term compiled before ``idle_band()`` existed exposes
    the same band as its neutral tables; one with neither has no Idle to route.
    """
    if hasattr(base, "idle_band"):
        return base.idle_band()
    lo, hi = getattr(base, "_neutral_lo", None), getattr(base, "_neutral_hi", None)
    if lo is None or hi is None or lo.numel() == 0:
        return None
    return lo.min(dim=0).values, hi.max(dim=0).values


def _route_still(base, task_items, registry, tags, weights, tag_b, weight_b, fill, triggered):
    """A command inside the Idle buffer on every channel is standing, not a slow movement.

    Scored against the movement's Still clip when the canvas wired one; otherwise it trains
    on the task reward alone (tag ``NO_REFERENCE``), so the discriminator never judges
    standing against a walking clip. Always on: the buffer is the Task's, never a switch.
    """
    import torch

    band = idle_band(base)
    if band is None:
        return
    lo, hi = band
    cmd = base.command[:, :3]
    inside = ((cmd > lo.to(cmd.device)) & (cmd < hi.to(cmd.device))).all(dim=1)
    still = inside & ~triggered & (tags != NO_REFERENCE_TAG_ID)
    if not bool(still.any()):
        return
    by_group = {}
    for item in task_items:
        act = item.activation
        if act.get("type") == "still":
            tid = registry.get_id(item.id)
            if tid >= 0:
                by_group[str(act.get("group", ""))] = tid
    owner = {}
    for item in task_items:
        if item.activation.get("type") in ROUTED_TYPES:
            continue
        tid = registry.get_id(item.id)
        if tid >= 0:
            owner[tid] = by_group.get(str(item.id).split(GROUP_SEP)[0], by_group.get("", NO_REFERENCE_TAG_ID))
    for item in task_items:
        if item.activation.get("type") == "slot":
            tid = registry.get_id(item.id)
            if tid >= 0:
                owner[tid] = by_group.get(str(item.activation.get("parent", "")).split(GROUP_SEP)[0],
                                          by_group.get("", NO_REFERENCE_TAG_ID))
    target = torch.full_like(tags, NO_REFERENCE_TAG_ID)
    for tid, st in owner.items():
        target[tags == tid] = st
    idx = still.nonzero(as_tuple=True)[0]
    tags[idx] = target[idx]
    weights[idx] = (target[idx] >= 0).to(weights.dtype)
    tag_b[idx] = NO_REFERENCE_TAG_ID
    weight_b[idx] = 0.0
    fill[idx] = 0.0


# A Steering split into gait channels names its items `<item>__<gait>` (gait_channels.SEP);
# its Still clip belongs to every one of them.
GROUP_SEP = "__"


def _blend_unreferenced_headings(base, continuous, registry, tags, weights):
    """A heading between two referenced ones is scored against BOTH.

    THE SHAPE (user ruling 2026-09-17). A diagonal is not a third animation
    mechanically stitched from its neighbours -- nothing is blended in motion
    space. The command domain is: the transition is handed to the forward
    discriminator AND to the lateral one, and the two style rewards are mixed
    by where the heading actually sits between them. Exactly 45 degrees is
    50/50; 22.5 degrees is 75/25. Posture transitions because the policy is
    looking for the motion that scores well against both at once, not because
    somebody averaged two clips.

    WHY THIS REGION EXISTS AT ALL. A refinement owns the dial cells it names,
    so the four axis directions belong to the four referenced movements and
    the diagonals fall to the parent -- which correctly has no clip of its own,
    because no diagonal was ever recorded. Before this they were trained as
    plain PPO with no style supervision at all, which the compile announced in
    a NOTE nobody was reading.

    ONE-HOT TWICE, NEVER A SOFT VECTOR. The expert side of the discriminator is
    always a one-hot movement, so feeding a soft conditioning vector on the
    policy side would let it separate policy from expert on the conditioning
    alone -- the exact blindness the conditioning work removed. The caller runs
    two passes and mixes the rewards.
    """
    import torch

    device = tags.device
    tag_b = torch.full_like(tags, NO_REFERENCE_TAG_ID)
    weight_b = torch.zeros_like(weights)

    # Every referenced movement that speaks for a PLANAR heading, as an angle.
    spokes = []
    for item in continuous:
        tid = registry.get_id(item.id)
        if tid < 0 or not getattr(item, "clip_ref", ""):
            continue
        rng = getattr(item, "command_ranges", None) or {}
        x = _mid(rng.get("lin_vel_x"))
        y = _mid(rng.get("lin_vel_y"))
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            continue                      # a turn: not a heading on this dial
        spokes.append((math.atan2(y, x), tid))
    if len(spokes) < 2:
        return tag_b, weight_b
    spokes.sort()

    cmd = base.command
    planar = cmd[:, :2]
    unreferenced = (tags == NO_REFERENCE_TAG_ID) & (planar.norm(dim=1) > 1e-4)
    if not bool(unreferenced.any()):
        return tag_b, weight_b

    theta = torch.atan2(planar[:, 1], planar[:, 0])
    two_pi = 2.0 * math.pi
    for i, (a_ang, a_tag) in enumerate(spokes):
        b_ang, b_tag = spokes[(i + 1) % len(spokes)]
        span = (b_ang - a_ang) % two_pi
        if span <= 1e-6:
            continue
        # How far round the arc from spoke A to spoke B this heading sits.
        frac = ((theta - a_ang) % two_pi) / span
        inside = unreferenced & (frac > 1e-6) & (frac < 1.0 - 1e-6)
        if not bool(inside.any()):
            continue
        w_a = (1.0 - frac).clamp(0.0, 1.0)
        tags[inside] = a_tag
        weights[inside] = w_a[inside]
        tag_b[inside] = b_tag
        weight_b[inside] = (1.0 - w_a)[inside]
    return tag_b, weight_b


def _mid(span):
    """The midpoint of a command range, or 0.0 when there is none."""
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return 0.0
    try:
        return 0.5 * (float(span[0]) + float(span[1]))
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class TagRegistry:
    """Stable ``{task_item.id → int}`` mapping built once at runner init.

    The int ids are indices into the ordered list of task_items that
    fed the builder, so they stay stable across a single training run.
    They are NOT meant to persist across runs (a checkpoint reload with
    a different task_items order will remap).
    """

    name_to_id: Dict[str, int]
    id_to_name: Tuple[str, ...]

    @property
    def num_tags(self) -> int:
        return len(self.id_to_name)

    def get_id(self, name: str) -> int:
        return self.name_to_id.get(name, UNKNOWN_TAG_ID)


def build_tag_registry(task_items: Sequence[Any]) -> TagRegistry:
    """Build ``{id → int}`` in the order task_items were declared.

    Each element of *task_items* must expose ``.id`` (string).
    """
    names = tuple(str(getattr(t, "id", "")) for t in task_items)
    if any(not n for n in names):
        raise ValueError(
            "build_tag_registry: all task_items must have a non-empty id"
        )
    return TagRegistry(
        name_to_id={n: i for i, n in enumerate(names)},
        id_to_name=names,
    )


# ---------------------------------------------------------------------------
# Command → tag matching
# ---------------------------------------------------------------------------


_ZERO_CMD_ABS_TOL: float = 0.05
_DEFAULT_STAND_TAG_NAME: str = "stand"


def command_to_task_id(
    command: Sequence[float],
    task_items: Sequence[Any],
    *,
    zero_tol: float = _ZERO_CMD_ABS_TOL,
) -> Optional[str]:
    """Point-in-box lookup: which ``task_item.id`` does *command* belong to?

    Parameters
    ----------
    command:
        3-float sequence ``(lin_vel_x, lin_vel_y, ang_vel_z)``.
    task_items:
        Ordered list of objects with ``.id`` (str) and
        ``.command_ranges`` (``Dict[channel_name → (lo, hi)]``).
    zero_tol:
        Absolute tolerance for the zero-command fast path. When all
        channels are within ``±zero_tol`` of zero, returns the task
        whose id is ``"stand"`` (if present), bypassing range checks.
        Zero-command carries no direction signal, so trusting the
        point-in-box on three noisy zeros would coin-flip between
        overlapping tasks.

    Returns
    -------
    The matching ``task_item.id``, or ``None`` if no task's
    ``command_ranges`` contain the point.

    Ordering semantics: stable — first match wins (iteration order of
    *task_items*). If the user wants a specific priority, they should
    list the more specific task first. Overlapping ranges are a canvas
    design choice.
    """
    lin_vel_x, lin_vel_y, ang_vel_z = (float(command[0]), float(command[1]), float(command[2]))

    # Zero-command fast path — map to "stand" if it exists.
    if (
        abs(lin_vel_x) < zero_tol
        and abs(lin_vel_y) < zero_tol
        and abs(ang_vel_z) < zero_tol
    ):
        for t in task_items:
            if str(getattr(t, "id", "")) == _DEFAULT_STAND_TAG_NAME:
                return _DEFAULT_STAND_TAG_NAME
        # Fall through if no explicit stand task exists.

    channels = {
        "lin_vel_x": lin_vel_x,
        "lin_vel_y": lin_vel_y,
        "ang_vel_z": ang_vel_z,
    }

    for t in task_items:
        ranges = getattr(t, "command_ranges", None) or {}
        if not ranges:
            continue
        inside = True
        for ch_name, value in channels.items():
            rng = ranges.get(ch_name)
            if rng is None:
                # Missing channel = no constraint on that axis.
                continue
            try:
                lo, hi = float(rng[0]), float(rng[1])
            except (TypeError, ValueError, IndexError):
                inside = False
                break
            # Small slop so boundary values don't fall through.
            if value < lo - zero_tol or value > hi + zero_tol:
                inside = False
                break
        if inside:
            return str(getattr(t, "id", ""))

    return None


def command_to_tag_id_batch(
    commands: "np.ndarray | Any",
    task_items: Sequence[Any],
    registry: TagRegistry,
    *,
    zero_tol: float = _ZERO_CMD_ABS_TOL,
) -> np.ndarray:
    """Vectorised ``command_to_task_id`` over a batch of envs.

    Parameters
    ----------
    commands:
        ``(num_envs, >=3)`` numpy array or torch tensor. Only the first
        three columns (lin_vel_x, lin_vel_y, ang_vel_z) are read.
    task_items:
        Same semantics as ``command_to_task_id``.
    registry:
        Built once via ``build_tag_registry``.
    zero_tol:
        Forwarded to ``command_to_task_id``.

    Returns
    -------
    ``(num_envs,)`` int64 numpy array of tag ids. Envs whose command
    matches no task get ``UNKNOWN_TAG_ID = -1``.
    """
    # Accept both numpy and torch tensors.
    if hasattr(commands, "detach"):
        cmd_np = commands.detach().cpu().numpy()
    else:
        cmd_np = np.asarray(commands)
    if cmd_np.ndim != 2 or cmd_np.shape[1] < 3:
        raise ValueError(
            f"command_to_tag_id_batch: expected (num_envs, >=3), "
            f"got shape {cmd_np.shape}"
        )

    num_envs = cmd_np.shape[0]
    out = np.full((num_envs,), UNKNOWN_TAG_ID, dtype=np.int64)
    for i in range(num_envs):
        name = command_to_task_id(cmd_np[i, :3], task_items, zero_tol=zero_tol)
        if name is not None:
            tid = registry.get_id(name)
            if tid >= 0:
                out[i] = tid
    return out


# ---------------------------------------------------------------------------
# Clip partitioning by task_item
# ---------------------------------------------------------------------------


def partition_clips_by_task_item(
    clips: Sequence[Any],
    task_items: Sequence[Any],
) -> Dict[str, List[Any]]:
    """Group loaded clips into the expert pool for each task_item.

    A clip belongs to task ``T``'s pool if **either**:

    1. its loaded source filename equals the tail of ``T.clip_ref``
       (explicit user binding from the canvas);  OR
    2. its ``task_tag`` attribute equals ``T.motion_tag`` (tag-based
       match, covers users who point ``clip_ref`` at a pack directory
       and rely on the tag registry).

    Returns a dict keyed by ``task_item.id``. Tasks with no matching
    clips are omitted — the caller decides whether to error, skip, or
    fall back.
    """
    result: Dict[str, List[Any]] = {}
    for ti in task_items:
        t_id = str(getattr(ti, "id", ""))
        if not t_id:
            continue
        activation = getattr(ti, "activation", None) or {}
        if "source_indices" in activation:
            # A pooled movement (style match = Pool) or a Direction movement's whole set:
            # every listed source file, each resolving to exactly one loaded clip.
            pool = []
            for index in activation["source_indices"]:
                matching = [c for c in clips
                            if (getattr(c, "metadata", None) or {}).get("unitport_source_index") == index
                            and not (getattr(c, "metadata", None) or {}).get("unitport_mirrored", False)]
                if len(matching) != 1:
                    raise ValueError(f"move {t_id!r}: source index {index} resolved to {len(matching)} clips")
                pool.extend(matching)
            if pool:
                result[t_id] = pool
            continue
        if "source_index" in activation:
            index = activation["source_index"]
            matching = [c for c in clips
                        if (getattr(c, "metadata", None) or {}).get("unitport_source_index") == index
                        and not (getattr(c, "metadata", None) or {}).get("unitport_mirrored", False)]
            if len(matching) != 1:
                raise ValueError(f"move {t_id!r}: source index {index} resolved to {len(matching)} clips")
            result[t_id] = matching
            continue
        clip_ref = getattr(ti, "clip_ref", None) or ""
        motion_tag = getattr(ti, "motion_tag", None) or ""
        ref_tail = ""
        if clip_ref:
            # Parse "pack:<pkg>:<subdir>/<file>" or absolute path.
            ref_tail = Path(clip_ref.replace("pack:", "").split(":")[-1]).name

        matching: List[Any] = []
        seen_ids = set()
        for c in clips:
            cid = id(c)
            # Explicit clip_ref filename match
            if ref_tail:
                src_path = ""
                meta = getattr(c, "metadata", None) or {}
                if isinstance(meta, dict):
                    src_path = str(meta.get("source_path", ""))
                if src_path and Path(src_path).name == ref_tail:
                    matching.append(c)
                    seen_ids.add(cid)
                    continue
            # Tag match fallback
            c_tag = getattr(c, "task_tag", "") or ""
            if not ref_tail and motion_tag and c_tag == motion_tag and cid not in seen_ids:
                matching.append(c)
                seen_ids.add(cid)

        if matching:
            result[t_id] = matching
    return result
