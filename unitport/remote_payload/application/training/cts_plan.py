"""cts_plan -- the plan of a concurrent teacher-student PPO run (``paradigm: cts``, sensors_design.md LDR-8 c).

Contract: knowledges/sensors_design.md §22 continuation 11 and knowledges/training_design.md §5.11.

Stdlib only: the canvas expander, the compile service, the launcher and the exporter import it; the learner itself
is ``cts_ppo`` (rsl_rl) and the networks are ``cts_net`` (torch). What it owns:

* ``validate`` -- the Training Method's CTS settings (``trainer.paradigm`` / ``trainer.cts_*``) checked by range and
  shape, refusing by key. ``BOUNDS`` is the one range table; the contract fields carry the same ranges and a parity
  test compares them;
* ``schedule`` -- teacher-only until ``warmup[0]``, then the student's share of the environments and the weight of
  its surrogate loss ramp linearly to ``student_env_ratio`` / 1 at ``warmup[1]``;
* ``student_count`` -- how many environments act through the student at a given iteration (never all of them: the
  teacher keeps at least one);
* ``head_index`` -- which columns of the student's flat observation feed the shared action head beside the latent:
  the current frame of every term that is not a perception term (LiDAR ``ray__*`` and ``height_scan`` reach the
  policy only through the encoders), measured on the built observation manager;
* ``record`` / ``check_record`` -- ``params/unitport_cts.json``, the run's own record the exporter rebuilds the
  student from.

The teacher observes the critic's observation set (clean proprioception, every LiDAR's critic view and the critic-only
terms); the student observes the policy's set (the deployed observation, with the proprioceptive history this plan
sets). Only the student encoder and the shared head are exported.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

SCHEMA = "unitport.cts@1"
PARADIGMS = ("standard", "cts")
CLASS_NAME = "application.training.cts_ppo:UnitportCTSPPO"
#: The launcher's record of the built networks, written beside agent.yaml (``params/``).
RUN_RECORD = "unitport_cts.json"
RUN_SCHEMA = "unitport.cts_actor@1"
#: The observation key the algorithm adds to every stored observation: 1 on a student environment's rows.
STUDENT_KEY = "unitport_cts_student"
#: Observation terms that reach the student only through its encoder (never the shared head).
PERCEPTION_PREFIXES = ("ray__",)
PERCEPTION_TERMS = ("height_scan",)

#: trainer store key -> plan key. ``paradigm`` itself is ``trainer.paradigm``.
STORE_KEYS: Dict[str, str] = {
    "cts_student_ratio": "student_env_ratio",
    "cts_warmup": "warmup",
    "cts_teacher_hidden_dims": "teacher_hidden_dims",
    "cts_student_hidden_dims": "student_hidden_dims",
    "cts_history": "history",
    "cts_latent_dim": "latent_dim",
    "cts_latent_coef": "latent_coef",
    "cts_student_learning_rate": "student_learning_rate",
}
#: plan key -> closed range (numbers) or per-element range (lists). The contract fields declare the same ranges.
BOUNDS: Dict[str, Tuple[float, float]] = {
    "student_env_ratio": (0.05, 0.95),
    "warmup": (0, 20000),
    "teacher_hidden_dims": (1, 2048),
    "student_hidden_dims": (1, 2048),
    "history": (1, 50),
    "latent_dim": (4, 256),
    "latent_coef": (0.0, 100.0),
    "student_learning_rate": (1e-6, 1e-2),
}
MAX_LAYERS = 4


class CTSPlanError(ValueError):
    """A CTS setting that cannot run as written; the message names the trainer key."""


def _num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)


def _store_key(plan_key: str) -> str:
    return "trainer." + next(k for k, p in STORE_KEYS.items() if p == plan_key)


def _in(plan_key: str, v: float) -> bool:
    lo, hi = BOUNDS[plan_key]
    return lo <= v <= hi


def _layers(plan_key: str, v: Any) -> List[int]:
    if not isinstance(v, list) or not 1 <= len(v) <= MAX_LAYERS or not all(_int(x) and _in(plan_key, x) for x in v):
        lo, hi = BOUNDS[plan_key]
        raise CTSPlanError(f"{_store_key(plan_key)} must list 1 to {MAX_LAYERS} layer widths, each a whole number in "
                           f"[{lo}, {hi}], got {v!r}")
    return [int(x) for x in v]


def validate(trainer: Mapping[str, Any]) -> Dict[str, Any]:
    """``{}`` for the standard paradigm, else the CTS plan from the Trainer's stored values (every key present)."""
    paradigm = trainer.get("paradigm", "standard")
    if paradigm not in PARADIGMS:
        raise CTSPlanError(f"trainer.paradigm must be one of {list(PARADIGMS)}, got {paradigm!r}")
    if paradigm == "standard":
        return {}
    missing = [k for k in STORE_KEYS if k not in trainer]
    if missing:
        raise CTSPlanError("teacher-student training needs " + ", ".join("trainer." + k for k in missing))
    raw = {plan: trainer[store] for store, plan in STORE_KEYS.items()}
    ratio = raw["student_env_ratio"]
    if not (_num(ratio) and _in("student_env_ratio", ratio)):
        raise CTSPlanError(f"trainer.cts_student_ratio must be a share in {list(BOUNDS['student_env_ratio'])}, got {ratio!r}")
    warm = raw["warmup"]
    if not (isinstance(warm, list) and len(warm) == 2 and all(_num(x) and float(x) == int(x) and _in("warmup", x)
                                                              for x in warm)) or warm[0] > warm[1]:
        raise CTSPlanError("trainer.cts_warmup must be [teacher-only until, full share from] in whole iterations with "
                           f"0 <= first <= second <= {BOUNDS['warmup'][1]}, got {warm!r}")
    for key in ("history", "latent_dim"):
        v = raw[key]
        if not (_int(v) and _in(key, v)):
            raise CTSPlanError(f"{_store_key(key)} must be a whole number in {list(BOUNDS[key])}, got {v!r}")
    for key in ("latent_coef", "student_learning_rate"):
        v = raw[key]
        if not (_num(v) and _in(key, v)):
            raise CTSPlanError(f"{_store_key(key)} must be a number in {list(BOUNDS[key])}, got {v!r}")
    if raw["latent_coef"] <= 0.0:
        raise CTSPlanError("trainer.cts_latent_coef must be above 0: without the latent loss the student encoder "
                           "never learns and the exported policy acts on an untrained latent")
    return {
        "schema": SCHEMA,
        "paradigm": "cts",
        "student_env_ratio": float(ratio),
        "warmup": [int(warm[0]), int(warm[1])],
        "teacher_hidden_dims": _layers("teacher_hidden_dims", raw["teacher_hidden_dims"]),
        "student_hidden_dims": _layers("student_hidden_dims", raw["student_hidden_dims"]),
        "history": int(raw["history"]),
        "latent_dim": int(raw["latent_dim"]),
        "latent_coef": float(raw["latent_coef"]),
        "student_learning_rate": float(raw["student_learning_rate"]),
    }


def check_plan(plan: Any) -> Dict[str, Any]:
    """A compiled plan (``PPORunnerCfg.unitport_cts``) read back: the same checks as ``validate``."""
    if not isinstance(plan, Mapping) or plan.get("schema") != SCHEMA or plan.get("paradigm") != "cts":
        raise CTSPlanError(f"unitport_cts is not a {SCHEMA} plan: {plan!r}")
    trainer = {"paradigm": "cts"}
    trainer.update({store: plan.get(key) for store, key in STORE_KEYS.items()})
    out = validate(trainer)
    groups = plan.get("obs_groups")
    if not isinstance(groups, Mapping) or not all(isinstance(groups.get(s), list) and groups.get(s)
                                                  for s in ("actor", "teacher", "critic")):
        raise CTSPlanError("unitport_cts.obs_groups must name the actor, teacher and critic observation groups")
    out["obs_groups"] = {s: [str(g) for g in groups[s]] for s in ("actor", "teacher", "critic")}
    out["cnn_cfg"] = {str(k): dict(v) for k, v in dict(plan.get("cnn_cfg") or {}).items()}
    return out


def schedule(plan: Mapping[str, Any], iteration: int) -> float:
    """The ramp progress at ``iteration``: 0 until ``warmup[0]``, 1 from ``warmup[1]``, linear between."""
    lo, hi = plan["warmup"]
    it = int(iteration)
    if it < lo:
        return 0.0
    if it >= hi:
        return 1.0
    return (it - lo) / float(hi - lo)


def student_count(plan: Mapping[str, Any], num_envs: int, iteration: int) -> int:
    """Environments acting through the student at ``iteration``: the ramp times the share, rounded; the teacher
    always keeps at least one environment."""
    n = int(num_envs)
    if n < 2:
        raise CTSPlanError(f"teacher-student training needs at least 2 environments, got {n}")
    target = int(round(n * float(plan["student_env_ratio"])))
    target = max(1, min(n - 1, target))
    return int(round(target * schedule(plan, iteration)))


def is_perception(name: str) -> bool:
    return name in PERCEPTION_TERMS or any(name.startswith(p) for p in PERCEPTION_PREFIXES)


def head_index(terms: Iterable[Tuple[str, int, int]]) -> List[int]:
    """Columns of the flat observation that feed the shared head: the newest frame of every non-perception term.

    ``terms`` is ``(name, flat width, history length)`` in group order, the width including the history (Isaac Lab
    flattens a term's history oldest first, so the newest frame is the last ``width / history`` columns)."""
    out: List[int] = []
    offset = 0
    for name, width, history in terms:
        width, history = int(width), max(1, int(history or 1))
        if width <= 0 or width % history:
            raise CTSPlanError(f"observation term {name!r} is {width} wide, not a whole number of its {history} frames")
        frame = width // history
        if not is_perception(name):
            out.extend(range(offset + width - frame, offset + width))
        offset += width
    if not out:
        raise CTSPlanError("the policy observation has no proprioceptive term for the shared head")
    return out


def manager_terms(observation_manager, group: str) -> List[Tuple[str, int, int]]:
    """``(name, flat width, history length)`` of a built Isaac Lab observation group, in order."""
    names = list(observation_manager.active_terms.get(group, []))
    dims = list(observation_manager.group_obs_term_dim.get(group, []))
    cfgs = list(observation_manager._group_obs_term_cfgs.get(group, []))
    if not names or len(names) != len(dims) or len(names) != len(cfgs):
        raise CTSPlanError(f"observation group {group!r} is missing or its terms, widths and configs disagree")
    return [(n, int(math.prod(d)), max(1, int(getattr(c, "history_length", 0) or 0))) for n, d, c in zip(names, dims, cfgs)]


def record(plan: Mapping[str, Any], *, obs_dim: int, teacher_dim: int, action_dim: int, head: Sequence[int],
           head_hidden_dims: Sequence[int], activation: str, normalized: bool, images: Sequence[Mapping[str, Any]],
           teacher_images: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """``params/unitport_cts.json``: what the exporter needs to rebuild the student and the head from the weights."""
    return {
        "schema": RUN_SCHEMA,
        "plan": {k: plan[k] for k in ("student_env_ratio", "warmup", "teacher_hidden_dims", "student_hidden_dims",
                                      "history", "latent_dim", "latent_coef", "student_learning_rate")},
        "obs_groups": dict(plan["obs_groups"]),
        "obs_dim": int(obs_dim),
        "teacher_dim": int(teacher_dim),
        "action_dim": int(action_dim),
        "head_index": [int(i) for i in head],
        "head_hidden_dims": [int(h) for h in head_hidden_dims],
        "activation": str(activation),
        "normalized": bool(normalized),
        "images": [dict(i) for i in images],
        "teacher_images": [dict(i) for i in teacher_images],
    }


def check_record(rec: Any) -> Dict[str, Any]:
    """A record read back for export; refuses a record the exporter could not rebuild a student from."""
    if not isinstance(rec, Mapping) or rec.get("schema") != RUN_SCHEMA:
        raise CTSPlanError(f"{RUN_RECORD} is not a {RUN_SCHEMA} record")
    for key in ("obs_dim", "action_dim", "teacher_dim"):
        if not (_int(rec.get(key)) and rec[key] > 0):
            raise CTSPlanError(f"{RUN_RECORD}.{key} must be a positive whole number")
    head = rec.get("head_index")
    if not isinstance(head, list) or not head or not all(_int(i) and 0 <= i < rec["obs_dim"] for i in head) \
            or len(set(head)) != len(head):
        raise CTSPlanError(f"{RUN_RECORD}.head_index must list distinct columns of the {rec['obs_dim']}-wide observation")
    for i in rec.get("images") or []:
        if not isinstance(i, Mapping) or not str(i.get("group", "")).startswith("ray__") \
                or str(i.get("group")).endswith("__critic") or len(i.get("shape") or []) != 3:
            raise CTSPlanError(f"{RUN_RECORD}.images holds a group the student does not observe: {i!r}")
    if len(rec.get("images") or []) > 4:
        raise CTSPlanError(f"{RUN_RECORD}: a student takes at most 4 LiDAR images")
    return dict(rec)
