"""The AMP Task-share curriculum: the schedule of ``l`` and the Task progress that drives it.

``mixed = (1 - l) * style + l * task`` (per env, fill and NO_REFERENCE adjust it in the runner). ``l`` is the
discriminator's ``task_reward_lerp``; this module decides it every iteration (training_design.md Part 5, §5.3):

* ``constant`` -- ``l = share``.
* ``ramp``     -- ``l = from + (to - from) * min(1, it_local / iters)``.
* ``adaptive`` -- ``p = EMA(progress)``, ``g = smoothstep((p - b0) / (b1 - b0))``, ``l* = hi - (hi - lo) * g``,
  ``l += clip(l* - l, +-max_step)``; ``hi`` during warmup; when the discriminator-accuracy EMA exceeds
  ``saturation`` ``l`` may only rise (CS-D7); with no progress signal ``l`` holds (never a default).

Task progress (CS-D10) has two measures, both reduced to one number in [0, 1]:

* ``goals``  -- the Task's own evaluation criteria (the frozen eval plan), measured on the training env with the
  evaluator's own metric kernels (``isaac_lab.evaluator``); no second implementation of any metric.
* ``reward`` -- the go2 command-curriculum ratio: ``sum w * min(1, R / w) / sum w`` over the listed bounded task
  reward terms, ``R`` being Isaac Lab's ``Episode_Reward/<term>`` (episode sum per second).

IMPORTABLE WITHOUT TORCH. The compile service (``app.compile._vendor.application.training.amp.share_curriculum``)
reads ``spec_from_legacy`` / ``validate_spec`` / ``DEFAULT_ADAPTIVE`` from here, so the schedule shape has one
source on both sides of the wire. torch and the evaluator are imported only by the env-facing methods.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

MODES = ("constant", "ramp", "adaptive")
MEASURES = ("goals", "reward")
READINGS = ("push_track",)  # a reward term read through its own bounded reading rather than Episode_Reward / weight
STATUSES = ("warmup", "tracking", "held_saturated", "held_unavailable", "paused_ppo")

#: The legacy lerp-schedule presets, as ramps (from, to, iters). The names survive only here, as the one
#: conversion an old compile image's argv and an old stage override go through.
LEGACY_PRESETS: Dict[str, Tuple[float, float, int]] = {
    "slow_anneal": (0.75, 0.3, 3000),
    "fast_anneal": (0.75, 0.3, 1000),
    "warmup_then_anneal": (0.2, 0.6, 2000),
}

DEFAULT_CONSTANT = {"share": 0.5}
DEFAULT_RAMP = {"from": 0.75, "to": 0.3, "iters": 3000}
#: ``band`` here is the goals default; the reward measure's band default is [0.5, 0.8] (§5.2.3, the go2 0.8 line).
DEFAULT_ADAPTIVE = {"share": [0.3, 0.8], "band": [0.5, 0.9], "window": 50,
                    "max_step": 0.002, "warmup": 200, "saturation": 0.95}
DEFAULT_BAND = {"goals": [0.5, 0.9], "reward": [0.5, 0.8]}
#: A satisfaction ratio's denominator floor (a measured value of exactly 0 under a positive ``<=`` threshold).
EPS = 1e-9
#: Below this window-mean active share a masked reward term is not counted (its R / share is noise).
MASK_FRACTION_FLOOR = 1e-6


# ── spec ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _integral(value) -> bool:
    return _num(value) and float(value).is_integer()


def _pair(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(_num(v) for v in value)


def validate_spec(spec, stage: bool = False) -> List[str]:
    """Every reason ``spec`` cannot drive a run, as ``"<issue_code>: <what>"`` strings; ``[]`` when it can.

    The complete shape is required (mode, measure and all three mode blocks; switching mode keeps the other
    blocks' values, so all of them are judged). ``stage=True`` judges a stage override (``share_schedule``):
    ``progress`` must be ABSENT, since a stage moves ``l`` and never the progress signal. ``stage=False``
    requires ``progress`` = ``{items, reward_terms}``. Mirrored rule for rule by the page
    (``UPTC.shareSpecProblems``) under a parity test: change both or neither."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError:
            return ["share_spec_invalid: the share schedule is not JSON"]
    if not isinstance(spec, dict):
        return ["share_spec_invalid: the share schedule must be an object"]
    errors: List[str] = []
    if spec.get("mode") not in MODES:
        errors.append(f"share_spec_invalid: mode must be one of {list(MODES)}, got {spec.get('mode')!r}")
    if spec.get("measure") not in MEASURES:
        errors.append(f"share_spec_invalid: measure must be one of {list(MEASURES)}, got {spec.get('measure')!r}")
    blocks = {}
    for name in ("constant", "ramp", "adaptive"):
        block = spec.get(name)
        if not isinstance(block, dict):
            errors.append(f"share_spec_invalid: {name} must be an object")
            block = {}
        blocks[name] = block
    v = blocks["constant"].get("share")
    if not _num(v) or not 0.0 <= float(v) <= 1.0:
        errors.append(f"share_range_invalid: constant.share must be in [0, 1], got {v!r}")
    r = blocks["ramp"]
    for key in ("from", "to"):
        if not _num(r.get(key)) or not 0.0 <= float(r[key]) <= 1.0:
            errors.append(f"share_range_invalid: ramp.{key} must be in [0, 1], got {r.get(key)!r}")
    if not _integral(r.get("iters")) or int(r["iters"]) < 1:
        errors.append(f"share_spec_invalid: ramp.iters must be an integer >= 1, got {r.get('iters')!r}")
    a = blocks["adaptive"]
    share, band = a.get("share"), a.get("band")
    if not _pair(share) or not (0.0 <= float(share[0]) < float(share[1]) <= 1.0):
        errors.append(f"share_range_invalid: adaptive.share must be [lo, hi] with 0 <= lo < hi <= 1, got {share!r}")
    if not _pair(band) or not (0.0 <= float(band[0]) < float(band[1]) <= 1.0):
        errors.append(f"share_band_invalid: adaptive.band must be [b0, b1] with 0 <= b0 < b1 <= 1, got {band!r}")
    if not _integral(a.get("window")) or int(a["window"]) < 1:
        errors.append(f"share_spec_invalid: adaptive.window must be an integer >= 1, got {a.get('window')!r}")
    if not _num(a.get("max_step")) or not 0.0 < float(a["max_step"]) <= 1.0:
        errors.append(f"share_spec_invalid: adaptive.max_step must be in (0, 1], got {a.get('max_step')!r}")
    if not _integral(a.get("warmup")) or int(a["warmup"]) < 0:
        errors.append(f"share_spec_invalid: adaptive.warmup must be an integer >= 0, got {a.get('warmup')!r}")
    if not _num(a.get("saturation")) or not 0.5 < float(a["saturation"]) <= 1.0:
        errors.append(f"share_spec_invalid: adaptive.saturation must be in (0.5, 1], got {a.get('saturation')!r}")
    if stage:
        if "progress" in spec:
            errors.append("share_spec_invalid: a stage override may not carry progress")
        return errors
    progress = spec.get("progress")
    if not isinstance(progress, dict) or not isinstance(progress.get("items"), list) \
            or not isinstance(progress.get("reward_terms"), list):
        errors.append("share_spec_invalid: progress must be {items: list, reward_terms: list}")
        return errors
    for row in progress["items"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) \
                or not _num(row.get("share")) or float(row["share"]) < 0:
            errors.append(f"share_spec_invalid: progress item {row!r} needs an id and a share >= 0")
    for row in progress["reward_terms"]:
        if not isinstance(row, dict) or not isinstance(row.get("term"), str) \
                or not _num(row.get("weight")) or float(row["weight"]) <= 0 \
                or not (row.get("item") is None or isinstance(row.get("item"), str)):
            errors.append(f"share_spec_invalid: reward term {row!r} needs a term, a weight > 0 and an item id or null")
        elif row.get("reading") is not None and (row.get("reading") not in READINGS
                                                 or not isinstance(row.get("source"), str) or not row["source"]):
            errors.append(f"share_spec_invalid: reward term {row!r} reads {row.get('reading')!r}; a reading must be "
                          f"one of {list(READINGS)} and name its source")
    return errors


def complete_spec(mode: str, *, measure: str = "goals", constant=None, ramp=None, adaptive=None,
                  progress=None, stage: bool = False) -> Dict[str, Any]:
    """A complete spec from its parts, every unnamed block at its default (``band`` by ``measure``)."""
    out = {"mode": mode, "measure": measure,
           "constant": dict(DEFAULT_CONSTANT, **(constant or {})),
           "ramp": dict(DEFAULT_RAMP, **(ramp or {})),
           "adaptive": dict(DEFAULT_ADAPTIVE, **dict({"band": list(DEFAULT_BAND[measure])}, **(adaptive or {})))}
    if not stage:
        out["progress"] = copy.deepcopy(progress) if progress is not None else {"items": [], "reward_terms": []}
    return out


def _ramp_spec(start, end, iters, share, stage) -> Dict[str, Any]:
    return complete_spec("ramp", constant={"share": float(share)},
                         ramp={"from": float(start), "to": float(end), "iters": int(iters)}, stage=stage)


def spec_from_legacy(lerp_schedule="", lerp_schedule_json="", task_reward_lerp: float = 0.5,
                     stage: bool = False) -> Dict[str, Any]:
    """The share schedule an old ``lerp_schedule`` (preset name, ``custom`` + JSON, or a resolved JSON string /
    dict) means. ``none`` / empty is the constant ``task_reward_lerp``; a custom ramp without ``over_iters`` takes 1,
    which is what the old runtime did with it. An unreadable value is refused, never treated as ``none``.
    The result is complete; ``stage=True`` leaves out ``progress`` (a stage override's shape)."""
    share = float(task_reward_lerp)
    raw = lerp_schedule
    if isinstance(raw, str):
        raw = raw.strip()
        if raw == "custom":
            raw = (lerp_schedule_json or "").strip() if isinstance(lerp_schedule_json, str) else lerp_schedule_json
    if raw in (None, "", "none") or (isinstance(raw, str) and not raw):
        return complete_spec("constant", constant={"share": share}, stage=stage)
    if isinstance(raw, str) and raw in LEGACY_PRESETS:
        start, end, iters = LEGACY_PRESETS[raw]
        return _ramp_spec(start, end, iters, share, stage)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"share_legacy_invalid: lerp schedule {lerp_schedule!r} is neither a preset nor JSON") from exc
    if not isinstance(raw, dict) or "start" not in raw or "end" not in raw:
        raise ValueError(f"share_legacy_invalid: lerp schedule {lerp_schedule!r} has no start/end")
    over = raw.get("over_iters", 1)
    if not _integral(over) or int(over) < 1:
        raise ValueError(f"share_legacy_invalid: over_iters must be an integer >= 1, got {over!r}")
    return _ramp_spec(raw["start"], raw["end"], int(over), share, stage)


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


# ── schedule ─────────────────────────────────────────────────────────────────────────────────────────────────

class ShareSchedule:
    """``l`` for one stage of one run. ``step`` is called once per AMP iteration; a PPO stage does not call it
    (the runner forces ``l = 1`` and reports ``paused_ppo``), so the schedule resumes where it paused."""

    def __init__(self, spec: Dict[str, Any]):
        if isinstance(spec, str):
            spec = json.loads(spec)
        problems = validate_spec(spec, stage=isinstance(spec, dict) and "progress" not in spec)
        if problems:
            raise ValueError("; ".join(problems))
        self.spec = copy.deepcopy(spec)
        self.mode = self.spec["mode"]
        a = self.spec["adaptive"]
        self.lo, self.hi = float(a["share"][0]), float(a["share"][1])
        self.b0, self.b1 = float(a["band"][0]), float(a["band"][1])
        self.alpha = 2.0 / (int(a["window"]) + 1.0)
        self.max_step = float(a["max_step"])
        self.warmup = int(a["warmup"])
        self.saturation = float(a["saturation"])
        self.stage_local_iter = 0
        self.ema_progress: Optional[float] = None
        self.ema_disc_acc: Optional[float] = None
        self.status = "warmup" if self.mode == "adaptive" and self.warmup > 0 else "tracking"
        self.l = self._initial()

    @classmethod
    def from_spec(cls, spec) -> "ShareSchedule":
        return cls(spec)

    def _initial(self) -> float:
        if self.mode == "constant":
            return float(self.spec["constant"]["share"])
        if self.mode == "ramp":
            return float(self.spec["ramp"]["from"])
        return self.hi

    def digest(self) -> str:
        """Identity of what decides ``l``: the mode, its own block, the measure and the progress declaration."""
        s = self.spec
        body = {"mode": self.mode, self.mode: s[self.mode], "measure": s.get("measure"),
                "progress": s.get("progress")}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def target(self, progress: float) -> float:
        g = smoothstep((float(progress) - self.b0) / (self.b1 - self.b0))
        return self.hi - (self.hi - self.lo) * g

    def step(self, it_local: Optional[int] = None, progress: Optional[float] = None,
             disc_acc: Optional[float] = None) -> Tuple[float, str]:
        """Advance one iteration; returns ``(l, status)`` for the iteration about to run.

        ``it_local`` defaults to the schedule's own stage-local counter (the runner's usage), so a paused PPO
        stage does not consume ramp or warmup iterations."""
        it = self.stage_local_iter if it_local is None else int(it_local)
        if progress is not None and math.isfinite(float(progress)):
            p = min(1.0, max(0.0, float(progress)))
            self.ema_progress = p if self.ema_progress is None else \
                self.ema_progress + self.alpha * (p - self.ema_progress)
        if disc_acc is not None and math.isfinite(float(disc_acc)):
            self.ema_disc_acc = float(disc_acc) if self.ema_disc_acc is None else \
                self.ema_disc_acc + self.alpha * (float(disc_acc) - self.ema_disc_acc)
        if self.mode == "constant":
            self.l, self.status = float(self.spec["constant"]["share"]), "tracking"
        elif self.mode == "ramp":
            r = self.spec["ramp"]
            frac = min(1.0, it / float(int(r["iters"])))
            self.l = float(r["from"]) + (float(r["to"]) - float(r["from"])) * frac
            self.status = "tracking"
        elif it < self.warmup:
            self.l, self.status = self.hi, "warmup"
        elif self.ema_progress is None:
            self.status = "held_unavailable"
        else:
            delta = max(-self.max_step, min(self.max_step, self.target(self.ema_progress) - self.l))
            saturated = (self.saturation < 1.0 and self.ema_disc_acc is not None
                         and self.ema_disc_acc > self.saturation)
            if saturated and delta < 0.0:
                delta, self.status = 0.0, "held_saturated"
            else:
                self.status = "tracking"
            self.l = min(1.0, max(0.0, self.l + delta))
        self.stage_local_iter = it + 1
        return self.l, self.status

    def state_dict(self) -> Dict[str, Any]:
        return {"l": float(self.l), "ema_progress": self.ema_progress, "ema_disc_acc": self.ema_disc_acc,
                "stage_local_iter": int(self.stage_local_iter), "spec_digest": self.digest(),
                "status": self.status}

    def load_state_dict(self, state: Dict[str, Any]) -> bool:
        """Restore a checkpoint's schedule. ``False`` (state untouched) when the spec changed since it was saved:
        the caller restarts the schedule from the new spec and says so once (CS-D6)."""
        if not isinstance(state, dict) or state.get("spec_digest") != self.digest():
            return False
        self.l = float(state["l"])
        self.ema_progress = None if state.get("ema_progress") is None else float(state["ema_progress"])
        self.ema_disc_acc = None if state.get("ema_disc_acc") is None else float(state["ema_disc_acc"])
        self.stage_local_iter = int(state.get("stage_local_iter", 0))
        self.status = str(state.get("status", self.status))
        return True


# ── progress: pure parts ─────────────────────────────────────────────────────────────────────────────────────

def criterion_satisfaction(value: float, op: str, threshold: float) -> float:
    """How far one measured value is towards its criterion, in [0, 1]. ``<=``/``<``: ``thr / v``; ``>=``/``>``:
    ``v / thr``. A zero threshold forms no ratio, so there it is pass/fail (1 when met within 1e-9, else 0)."""
    v, thr = float(value), float(threshold)
    if op in ("<=", "<"):
        if abs(thr) <= EPS:
            return 1.0 if v <= thr + EPS else 0.0
        return min(1.0, max(0.0, thr / max(v, EPS)))
    if op in (">=", ">"):
        if abs(thr) <= EPS:
            return 1.0 if v >= thr - EPS else 0.0
        return min(1.0, max(0.0, v / thr))
    raise ValueError(f"unknown criterion operation {op!r}")


def combine_item(satisfactions: Sequence[float], rule: str = "all") -> Optional[float]:
    """An item's progress from its available criteria: ``all`` -> the weakest, ``any`` -> the strongest."""
    if not satisfactions:
        return None
    return max(satisfactions) if rule == "any" else min(satisfactions)


def weighted_progress(item_progress: Dict[str, Optional[float]], shares: Dict[str, float]) -> Optional[float]:
    """Share-weighted mean over the items that have a value; ``None`` when none has. Shares renormalize over the
    available items; an all-zero share set weighs them equally."""
    rows = [(iid, p) for iid, p in item_progress.items() if p is not None]
    if not rows:
        return None
    weights = [max(0.0, float(shares.get(iid, 0.0))) for iid, _ in rows]
    if sum(weights) <= 0.0:
        weights = [1.0] * len(rows)
    return sum(w * p for w, (_, p) in zip(weights, rows)) / sum(weights)


def term_mask(row: Dict[str, Any]) -> Optional[Tuple[int, ...]]:
    """The item-index tuple a reward term is masked by (its unitport_item_mask / _blend wrapper), or ``None``."""
    mask = row.get("mask")
    if not isinstance(mask, (list, tuple)) or not mask:
        return None
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in mask):
        return None
    return tuple(sorted(set(mask)))


def reward_ratio(terms: Sequence[Dict[str, Any]], episode_reward: Dict[str, float],
                 active_fraction: Optional[Dict[Tuple[int, ...], float]] = None,
                 readings: Optional[Dict[str, float]] = None) -> Optional[float]:
    """``sum w * clip(R / w, 0, 1) / sum w`` over the terms whose ``Episode_Reward`` value is known.

    A masked term's ``Episode_Reward`` is diluted by the share of env-steps its mask was in force, so ``R`` is
    divided by that share (``active_fraction[mask]``); a term whose mask was (almost) never in force is skipped.
    A mask with no measured share counts the term unmasked. A term with a ``reading`` (Push) is already a [0, 1]
    value, taken from ``readings[term]`` as is."""
    num = den = 0.0
    for row in terms:
        if row.get("reading"):
            v = (readings or {}).get(row["term"])
            if v is None or not math.isfinite(float(v)):
                continue
            w = float(row["weight"])
            num += w * min(1.0, max(0.0, float(v)))
            den += w
            continue
        r = episode_reward.get(row["term"])
        if r is None or not math.isfinite(float(r)):
            continue
        mask = term_mask(row)
        if mask is not None and active_fraction and mask in active_fraction:
            frac = float(active_fraction[mask])
            if not frac >= MASK_FRACTION_FLOOR:
                continue
            r = float(r) / frac
        w = float(row["weight"])
        num += w * min(1.0, max(0.0, float(r) / w))
        den += w
    return None if den <= 0.0 else num / den


# ── progress meter ───────────────────────────────────────────────────────────────────────────────────────────

class TaskProgressMeter:
    """One Task-progress number per iteration (or ``None``: no signal this iteration).

    ``goals``: :meth:`observe_step` after every rollout step; ``reward``: :meth:`observe_episode_stats` once per
    iteration with the mean ``Episode_*`` statistics. :meth:`progress` closes the iteration."""

    def __init__(self, spec: Dict[str, Any], plan: Optional[Dict[str, Any]] = None, *, num_envs: int = 0):
        s = json.loads(spec) if isinstance(spec, str) else spec
        self.measure = s.get("measure", "goals")
        prog = s.get("progress") or {}
        self.plan = plan
        self.num_envs = int(num_envs)
        self.shares: Dict[str, float] = {str(r["id"]): float(r.get("share", 1.0)) for r in prog.get("items") or []}
        self.reward_terms = [dict(r) for r in prog.get("reward_terms") or []]
        self.criteria: List[Dict[str, Any]] = []
        if self.measure == "goals" and plan:
            for c in plan.get("criteria") or []:
                if self.shares and c["item"] not in self.shares:
                    continue
                self.criteria.append(c)
            if not self.shares:
                for c in self.criteria:
                    self.shares.setdefault(c["item"], 1.0)
        self.unavailable: Dict[str, str] = {}
        self.item_progress: Dict[str, Optional[float]] = {}
        self._episode_reward: Dict[str, float] = {}
        self._env_state = None
        maxlen = max(100, self.num_envs)
        self._samples = {self.key(c): deque(maxlen=maxlen) for c in self.criteria}
        self._reported: Dict[str, str] = {}
        # reward measure: per mask, the summed per-step share of envs the mask is in force on, and the step count.
        self._masks = sorted({m for m in (term_mask(r) for r in self.reward_terms) if m is not None})
        self._mask_sum: Dict[Tuple[int, ...], float] = {m: 0.0 for m in self._masks}
        self._mask_steps = 0
        self._mask_reader = None
        self._push_rows = [r for r in self.reward_terms if r.get("reading") == "push_track"]
        self._push_env = None

    @staticmethod
    def key(criterion: Dict[str, Any]) -> str:
        return f"{criterion['item']}/{criterion['metric']}#{criterion.get('index', 0)}"

    def usable(self) -> bool:
        """Whether this meter can ever produce a number: goals need criteria, reward needs terms."""
        return bool(self.criteria) if self.measure == "goals" else bool(self.reward_terms)

    def explain_unusable(self) -> str:
        if self.measure == "goals":
            return ("the goals measure has no evaluation criteria for the listed items" if self.plan
                    else "the goals measure needs the Task's evaluation plan and the run has none")
        return "the reward measure lists no bounded task reward terms"

    # reward ----------------------------------------------------------------------------------------------------
    def observe_episode_stats(self, stats: Dict[str, float]) -> None:
        for name, value in (stats or {}).items():
            name = str(name)
            if name.startswith("Episode_Reward/"):
                try:
                    v = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    self._episode_reward[name.split("/", 1)[1]] = v

    def _observe_masks(self, env) -> None:
        """One step of the item activation the reward masks read: per mask, the share of envs it is in force on
        (the same ``_active_mask`` columns and package gate ``unitport_item_mask`` multiplies the term by)."""
        if not self._masks:
            return
        if self._mask_reader is None:
            raw = getattr(env, "unwrapped", env)
            try:
                cmd = raw.command_manager.get_term("base_velocity")
            except Exception:  # noqa: BLE001 - no velocity command term: masks cannot be read
                cmd = None
            self._mask_reader = cmd if cmd is not None and getattr(cmd, "_active_mask", None) is not None else False
            if self._mask_reader is False:
                for m in self._masks:
                    self.unavailable[f"mask{list(m)}"] = ("the item activation is not readable on this env; the "
                                                          "masked reward terms count unmasked")
        if self._mask_reader is False:
            return
        active = self._mask_reader._active_mask
        opened = getattr(self._mask_reader, "package_open_mask", None)
        opened = opened() if callable(opened) else None
        cols = active.shape[1]
        for m in self._masks:
            on = None
            for idx in m:
                if idx >= cols:
                    continue
                col = active[:, idx]
                if opened is not None and idx < opened.shape[1]:
                    col = col & opened[:, idx]
                on = col if on is None else (on | col)
            self._mask_sum[m] += 0.0 if on is None else float(on.float().mean())
        self._mask_steps += 1

    def _active_fraction(self) -> Optional[Dict[Tuple[int, ...], float]]:
        """The window-mean active share per mask since the last iteration closed, then reset."""
        if not self._mask_steps:
            return None
        out = {m: self._mask_sum[m] / self._mask_steps for m in self._masks}
        self._mask_sum = {m: 0.0 for m in self._masks}
        self._mask_steps = 0
        return out

    def _push_readings(self) -> Dict[str, float]:
        """Per Push term, the mean bounded reading its reward recorded since the last iteration closed, then the
        record is dropped (the reward starts a new one): summed over the term's item columns, or every column."""
        out: Dict[str, float] = {}
        if not self._push_rows or self._push_env is None:
            return out
        raw = getattr(self._push_env, "unwrapped", self._push_env)
        try:
            acc = getattr(raw.command_manager.get_term("base_velocity"), "_unitport_push_track", None)
        except Exception:  # noqa: BLE001 - no velocity command term: nothing recorded
            acc = None
        if not acc:
            self.unavailable.setdefault("push_track", "the Push rewards recorded no reading on this env")
            return out
        self.unavailable.pop("push_track", None)
        for row in self._push_rows:
            pair = acc.get(row["source"])
            if pair is None:
                continue
            total, count = pair
            cols = term_mask(row)
            if cols is not None:
                cols = [i for i in cols if i < total.shape[0]]
                s, c = float(total[list(cols)].sum()), float(count[list(cols)].sum())
            else:
                s, c = float(total.sum()), float(count.sum())
            if c > 0:
                out[row["term"]] = s / c
        acc.clear()  # dropped, not zeroed: the reward wrote it under inference mode, where only it may update it
        return out

    def _reward_progress(self) -> Optional[float]:
        if not self.reward_terms:
            return None
        fractions = self._active_fraction()
        readings = self._push_readings()
        if not self.shares:
            p = reward_ratio(self.reward_terms, self._episode_reward, fractions, readings)
            self.item_progress = {"*": p}
            return p
        self.item_progress = {}
        for iid in self.shares:
            terms = [r for r in self.reward_terms if r.get("item") in (None, iid)]
            self.item_progress[iid] = reward_ratio(terms, self._episode_reward, fractions, readings)
        return weighted_progress(self.item_progress, self.shares)

    # goals -----------------------------------------------------------------------------------------------------
    def _bind(self, env):
        """Resolve the env handles once (lazy: torch and the evaluator exist only on the training machine)."""
        import torch
        from application.training.isaac_lab import evaluator as E
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        n = int(raw.num_envs)
        device = raw.device if hasattr(raw, "device") else "cpu"
        manager = raw.command_manager
        names = list(getattr(manager, "active_terms", []))
        velocity = manager.get_term("base_velocity") if "base_velocity" in names else None
        robot = raw.scene["robot"]
        points: Dict[str, Dict[str, Any]] = {}
        for p in (self.plan or {}).get("command_points") or []:
            points.setdefault(p["item"], p)
        self._env_state = dict(
            torch=torch, E=E, raw=raw, n=n, device=device, velocity=velocity, robot=robot,
            ground_known=E.ground_is_known(getattr(raw.scene, "terrain", None)),
            target_height=((self.plan or {}).get("robot", {}).get("globals", {}) or {}).get("stand_height"),
            points=points, dt=float(raw.step_dt),
            elapsed=torch.zeros(n, device=device),
            initial_xy=E.torch_view(robot.data.root_pos_w)[:, :2].clone(),
            accum={k: torch.zeros(n, device=device) for k in self._samples},
            counts={k: torch.zeros(n, dtype=torch.long, device=device) for k in self._samples},
        )
        return self._env_state

    def _item_masks(self, st) -> Dict[str, Any]:
        """Which envs train each item: the velocity sampler's item in force (the episode owner when there is one,
        a gait channel ``<item>__<gait>`` counting for its item). One item and no mapping means every env."""
        torch, n, velocity = st["torch"], st["n"], st["velocity"]
        items = list(dict.fromkeys(c["item"] for c in self.criteria))
        masks: Dict[str, Any] = {}
        ids = list(getattr(velocity, "item_ids", []) or []) if velocity is not None else []
        current = getattr(velocity, "_current_item_id", None) if velocity is not None else None
        owner = getattr(velocity, "_active_item", None) if velocity is not None else None
        if owner is None and velocity is not None:
            owner = getattr(velocity, "_owner", None)
        index = None
        if ids and current is not None:
            index = current.long()
            if owner is not None:
                index = torch.where(owner.long() >= 0, owner.long(), index)
        from application.training.amp.tag_router import GROUP_SEP
        for iid in items:
            columns = [k for k, sid in enumerate(ids) if str(sid) == iid or str(sid).split(GROUP_SEP)[0] == iid]
            if index is not None and columns:
                m = torch.zeros(n, dtype=torch.bool, device=index.device)
                for k in columns:
                    m |= index == k
                masks[iid] = m
            elif len(items) == 1:
                masks[iid] = torch.ones(n, dtype=torch.bool, device=st["device"])
            else:
                masks[iid] = None
        return masks

    def observe_step(self, env, dones, time_outs=None) -> None:
        """Sample every criterion on the step that just ran. Step metrics accumulate window means over the
        settled part of each episode (``exclude_s`` of the item's evaluation point); episode metrics sample each
        episode that ended, a fall being a termination that is not a time-out."""
        if self.measure == "reward":
            self._observe_masks(env)
            if self._push_rows and self._push_env is None:
                self._push_env = env
            return
        if not self.criteria:
            return
        st = self._env_state or self._bind(env)
        # The state is first written inside the rollout's inference mode and reset outside it (the probe), so every
        # write runs in inference mode: in-place updates are then legal on tensors created on either side.
        with st["torch"].inference_mode():
            self._observe_goals(st, env, dones, time_outs)

    def _observe_goals(self, st, env, dones, time_outs) -> None:
        torch, E, raw, n = st["torch"], st["E"], st["raw"], st["n"]
        dones = torch.as_tensor(dones, device=st["device"]).reshape(n).bool()
        st["elapsed"] += st["dt"]
        masks = self._item_masks(st)
        data = st["robot"].data
        velocity = st["velocity"]
        fixed = torch.zeros((n, 3), device=st["device"])
        if velocity is not None and hasattr(velocity, "_command"):
            live = E.torch_view(velocity._command)
            fixed[:, :min(3, live.shape[1])] = live[:, :3]
        terminated = torch.as_tensor(raw.termination_manager.terminated, device=st["device"]).reshape(n).bool()
        if time_outs is None:
            time_outs = getattr(raw.termination_manager, "time_outs", torch.zeros(n, dtype=torch.bool))
        time_outs = torch.as_tensor(time_outs, device=st["device"]).reshape(n).bool()
        fail_by_term = {name: torch.as_tensor(raw.termination_manager.get_term(name), device=st["device"]).reshape(n).bool()
                        for name in getattr(raw.termination_manager, "active_terms", ())}
        for c in self.criteria:
            key, iid = self.key(c), c["item"]
            mask = masks.get(iid)
            if mask is None:
                self.unavailable[key] = "no environment trains this item"
                continue
            definition = E.metric_definition(self.plan, c["metric"])
            if definition is None:
                self.unavailable[key] = "no registered implementation for the frozen metric"
                continue
            point = st["points"].get(iid)
            if definition[1] == "episode":
                ended = mask & dones
                if not bool(ended.any()):
                    continue
                ctx = dict(first_failure=terminated & ~time_outs, survival=st["elapsed"].clone(),
                           settled=torch.full((n,), float("nan"), device=st["device"]), raw=raw,
                           window_s=st["elapsed"].clone(), plan=self.plan, item=iid,
                           fail_by_term=fail_by_term, peak=None)
                try:
                    values = definition[2](ctx)
                except E.MetricUnavailable as exc:
                    self.unavailable[key] = str(exc)
                    continue
                except (ValueError, KeyError, TypeError) as exc:
                    # A kernel that cannot read this env (a missing sensor, a shape it does not expect).
                    self.unavailable[key] = f"{type(exc).__name__}: {exc}"
                    continue
                values = torch.as_tensor(values, device=st["device"]).float().reshape(-1)
                if values.shape != (n,) or not bool(torch.isfinite(values[ended]).all()):
                    self.unavailable[key] = "the metric is measured only in the evaluation scenario"
                    continue
                self._samples[key].extend(values[ended].tolist())
                self.unavailable.pop(key, None)
                continue
            exclude = float(point.get("exclude_s", point.get("hold_s", 0.0) * 0.2)) if point else 0.0
            measured = mask & (st["elapsed"] > exclude) & ~dones
            if bool(measured.any()):
                ctx = dict(torch=torch, data=data, raw=raw, robot=st["robot"], velocity=velocity,
                           ground_known=st["ground_known"], target_height=st["target_height"], fixed=fixed,
                           batch=[point] if point else [], groups=torch.zeros(n, dtype=torch.long, device=st["device"]),
                           plan=self.plan, item=iid, initial_xy=st["initial_xy"])
                if c["metric"] == "cmd_tracking_error" and not (point and point.get("scales")):
                    self.unavailable[key] = "the item declares no command reference scale"
                    continue
                try:
                    values = definition[2](ctx)
                except E.MetricUnavailable as exc:
                    self.unavailable[key] = str(exc)
                    continue
                except (ValueError, KeyError, TypeError) as exc:
                    # A kernel that cannot read this env (a missing sensor, a shape it does not expect).
                    self.unavailable[key] = f"{type(exc).__name__}: {exc}"
                    continue
                if values.shape != (n,) or not bool(torch.isfinite(values[measured]).all()):
                    self.unavailable[key] = "the metric produced invalid or non-finite samples"
                    continue
                self.unavailable.pop(key, None)
                st["accum"][key][measured] += values[measured]
                st["counts"][key][measured] += 1
                window_steps = max(1, math.ceil(float(c.get("window_s") or E.DEFAULT_WINDOW_S) / st["dt"]))
                ready = measured & (st["counts"][key] >= window_steps)
                if bool(ready.any()):
                    self._samples[key].extend((st["accum"][key][ready] / st["counts"][key][ready]).tolist())
                    st["accum"][key][ready] = 0
                    st["counts"][key][ready] = 0
            st["accum"][key][dones] = 0
            st["counts"][key][dones] = 0
        if bool(dones.any()):
            st["elapsed"][dones] = 0
            st["initial_xy"][dones] = E.torch_view(data.root_pos_w)[dones, :2]

    def reset_episodes(self) -> None:
        """Every env was reset outside the rollout (the deterministic probe): partial windows are discarded."""
        st = self._env_state
        if st is None:
            return
        with st["torch"].inference_mode():  # see observe_step: the state is only ever written in inference mode
            st["elapsed"].zero_()
            st["initial_xy"] = st["E"].torch_view(st["robot"].data.root_pos_w)[:, :2].clone()
            for k in st["accum"]:
                st["accum"][k].zero_()
                st["counts"][k].zero_()

    def _goals_progress(self) -> Optional[float]:
        from application.training.isaac_lab.evaluator import aggregate
        by_item: Dict[str, List[float]] = {}
        rules: Dict[str, str] = {}
        for c in self.criteria:
            key = self.key(c)
            rules[c["item"]] = c.get("success_rule", "all")
            samples = list(self._samples[key])
            if key in self.unavailable or not samples:
                self.unavailable.setdefault(key, "no complete measurement window yet")
                continue
            value = aggregate(samples, c["aggregate"])
            by_item.setdefault(c["item"], []).append(
                criterion_satisfaction(value, c["threshold"]["op"], c["threshold"]["v"]))
        self.item_progress = {iid: combine_item(by_item.get(iid, []), rules.get(iid, "all")) for iid in self.shares}
        return weighted_progress(self.item_progress, self.shares)

    def progress(self) -> Optional[float]:
        p = self._goals_progress() if self.measure == "goals" else self._reward_progress()
        return None if p is None or not math.isfinite(p) else min(1.0, max(0.0, p))

    def changed_unavailable(self) -> Dict[str, str]:
        """The unavailable criteria whose reason changed since last asked (printed once each, not per iteration)."""
        out = {k: v for k, v in self.unavailable.items() if self._reported.get(k) != v}
        self._reported = dict(self.unavailable)
        return out
