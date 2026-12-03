"""curriculum_runtime -- the Trainer's curriculum objects, dispatched by iteration and by stage (LDR-8 a).

Contract: knowledges/sensors_design.md §22 continuation 10 and knowledges/training_design.md "Trainer curriculum".

ONE LEVEL PER DIMENSION, READ BY ITS CONSUMER. A dimension is a unitless level; the code that owns the
thing being scaled reads ``level(env, dim)`` every time it uses it:

    sensor_noise      ray rigs' sensor view: dropout and range noise are multiplied (scripts/sensors/ray_sensing.py)
    push              the push_robot event's velocity ranges are multiplied (the env cfg's ``_up_push_scaled``)
    obstacle_density  the obstacle pool's active-count upper end moves from its low to its high value
                      (scripts/sensors/obstacle_runtime.py); the ramp itself is the Playground block's own
    goal_distance     a Navigation item's spawn-to-goal band moves from its curriculum row's start to its end
    reach_tolerance   a Navigation item's reach distance moves from the loose one to the authored one
                      (both task_navigate.py; the ramps are the Task item's ``curricula`` rows, over half the run)

WHERE THE LEVEL COMES FROM, in this order:

    1. a stage pin  -- the PPO stage loop (il_train_launcher) pins a dimension for one stage
                       (stage_schedule.PPO_OVERRIDE_KEYS: sensor_noise_scale / push_scale / obstacle_density);
                       every stage clears the pins of the stage before it
    2. the ramp     -- linear from ``start`` to ``end`` over ``ramp_iters`` training iterations; the iteration is
                       ``start_iteration + common_step_counter // steps_per_iter`` (a resumed run continues the
                       ramp, a warm start restarts it)
    3. 1.0          -- no plan, or a dimension the plan does not ramp: the authored value, unscaled

``finish(env)`` clears the pins and puts every ramp at its end: the post-training evaluation measures the policy
at the curriculum's final difficulty, whether or not training ran long enough to get there.

The plan is compiled into the env cfg (``plan`` param of the ``up_curriculum`` CurrTerm, see ``validate_plan``) and
installed on the env the first time the curriculum manager runs, which Isaac Lab does before the reset events of the
first reset. Stdlib only at import (no torch, no Isaac Lab): the compile container imports this module to validate
plans, ramps and stage pins, the training node imports it from the env cfg and the launcher.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional

SCHEMA = "unitport.curriculum_plan@1"

#: Every dimension and the closed interval its level lives in.
BOUNDS: Dict[str, tuple] = {
    "sensor_noise": (0.0, 4.0),
    "push": (0.0, 4.0),
    "obstacle_density": (0.0, 1.0),
    "goal_distance": (0.0, 1.0),
    "reach_tolerance": (0.0, 1.0),
}
#: Dimensions a Task item's own ``curricula`` rows ramp (resolved_plan@1), level 0 -> its start, 1 -> its end.
TASK_RAMPS = ("goal_distance", "reach_tolerance")
#: The Trainer's own ramps (trainer.curriculum_ramps). obstacle_density's ramp is the Playground obstacle block's.
TRAINER_RAMPS = ("sensor_noise", "push")
#: PPO stage-override key -> the dimension it pins for that stage.
STAGE_KEYS: Dict[str, str] = {
    "sensor_noise_scale": "sensor_noise",
    "push_scale": "push",
    "obstacle_density": "obstacle_density",
}
RAMP_KEYS = ("start", "end", "ramp_iters")
#: Longest ramp accepted, in iterations (the longest run the Trainer offers is far shorter).
MAX_RAMP_ITERS = 1_000_000

_PLAN = "_up_curriculum_plan"
_PINS = "_up_curriculum_pins"
_ITER0 = "_up_curriculum_iter0"
_DONE = "_up_curriculum_done"


class CurriculumError(ValueError):
    """A curriculum setting that would not do what it says (the setting and the legal values are named)."""


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise CurriculumError(f"{where} must be a number, got {value!r}")
    return float(value)


def check_level(dim: str, value: Any, where: str) -> float:
    """``value`` as a level of ``dim``, or a refusal naming the interval."""
    if dim not in BOUNDS:
        raise CurriculumError(f"{where}: no curriculum dimension {dim!r}; known: {', '.join(sorted(BOUNDS))}")
    level = _number(value, where)
    lo, hi = BOUNDS[dim]
    if not lo <= level <= hi:
        raise CurriculumError(f"{where}={level!r} is outside [{lo:g}, {hi:g}]")
    return level


def validate_ramp(dim: str, spec: Any, where: str) -> Dict[str, Any]:
    """``{start, end, ramp_iters}`` of one dimension, checked, as plain numbers."""
    if not isinstance(spec, Mapping):
        raise CurriculumError(f"{where} must be an object with {', '.join(RAMP_KEYS)}, got {type(spec).__name__}")
    extra = sorted(set(spec) - set(RAMP_KEYS))
    missing = [k for k in RAMP_KEYS if k not in spec]
    if extra or missing:
        raise CurriculumError(f"{where} takes exactly {', '.join(RAMP_KEYS)}"
                              + (f"; unknown: {', '.join(extra)}" if extra else "")
                              + (f"; missing: {', '.join(missing)}" if missing else ""))
    iters = spec["ramp_iters"]
    if isinstance(iters, bool) or not isinstance(iters, int) or not 1 <= iters <= MAX_RAMP_ITERS:
        raise CurriculumError(f"{where}.ramp_iters must be a whole number of iterations in [1, {MAX_RAMP_ITERS}], "
                              f"got {iters!r}")
    return {"start": check_level(dim, spec["start"], where + ".start"),
            "end": check_level(dim, spec["end"], where + ".end"),
            "ramp_iters": int(iters)}


def validate_trainer_ramps(spec: Any) -> Dict[str, Dict[str, Any]]:
    """``trainer.curriculum_ramps``: a map from a Trainer dimension to its ramp; ``{}`` = none."""
    if spec in (None, {}):
        return {}
    if not isinstance(spec, Mapping):
        raise CurriculumError(f"trainer.curriculum_ramps must be an object keyed by dimension, got {type(spec).__name__}")
    out = {}
    for dim, ramp in spec.items():
        if dim not in TRAINER_RAMPS:
            raise CurriculumError(f"trainer.curriculum_ramps.{dim}: the Trainer ramps {', '.join(TRAINER_RAMPS)}"
                                  + (" (the obstacle ramp is the Playground obstacle block's)"
                                     if dim == "obstacle_density" else ""))
        out[dim] = validate_ramp(dim, ramp, f"trainer.curriculum_ramps.{dim}")
    return out


def validate_plan(plan: Any) -> Dict[str, Any]:
    """The compiled plan: ``{schema, steps_per_iter, ramps: {dim: ramp}, pinnable: [dim]}``."""
    if not isinstance(plan, Mapping) or plan.get("schema") != SCHEMA:
        raise CurriculumError(f"curriculum plan must carry schema {SCHEMA!r}")
    extra = sorted(set(plan) - {"schema", "steps_per_iter", "ramps", "pinnable"})
    if extra:
        raise CurriculumError(f"curriculum plan has unknown key(s) {extra}")
    steps = plan.get("steps_per_iter")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise CurriculumError(f"curriculum plan steps_per_iter must be a whole number >= 1, got {steps!r}")
    ramps = plan.get("ramps") or {}
    if not isinstance(ramps, Mapping):
        raise CurriculumError("curriculum plan ramps must be an object")
    pinnable = list(plan.get("pinnable") or [])
    for dim in pinnable:
        if dim not in STAGE_KEYS.values():
            raise CurriculumError(f"curriculum plan pins {dim!r}, which no stage key names")
    return {"schema": SCHEMA, "steps_per_iter": steps,
            "ramps": {dim: validate_ramp(dim, r, f"curriculum plan ramps.{dim}") for dim, r in ramps.items()},
            "pinnable": sorted(set(pinnable))}


def ramp_value(ramp: Mapping[str, Any], iteration: int) -> float:
    """The ramp's level at ``iteration`` (0 = start; ``ramp_iters`` and beyond = end)."""
    done = min(1.0, max(0.0, float(iteration) / float(ramp["ramp_iters"])))
    return float(ramp["start"]) + (float(ramp["end"]) - float(ramp["start"])) * done


def iteration(env) -> int:
    """The training iteration the env is in, as the ramps count it."""
    plan = getattr(env, _PLAN, None)
    steps = int(plan["steps_per_iter"]) if plan else 1
    return int(getattr(env, _ITER0, 0) or 0) + int(getattr(env, "common_step_counter", 0) or 0) // steps


def level(env, dim: str) -> float:
    """The level of ``dim`` now: the stage pin, else the ramp, else 1.0 (see the module docstring)."""
    pins = getattr(env, _PINS, None)
    if pins and dim in pins:
        return float(pins[dim])
    plan = getattr(env, _PLAN, None)
    ramp = (plan or {}).get("ramps", {}).get(dim)
    if ramp is None or getattr(env, _DONE, False):
        return final_level(plan, dim)
    return ramp_value(ramp, iteration(env))


def final_level(plan: Optional[Mapping[str, Any]], dim: str) -> float:
    """The level of ``dim`` after ``finish``: the ramp's end, or 1.0 when the plan does not ramp it (stage pins are
    cleared). What the post-training evaluation measures, and so what a bundle records about its sensors."""
    ramp = ((plan or {}).get("ramps") or {}).get(dim)
    return 1.0 if ramp is None else float(ramp["end"])


def install(env, plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Put a checked plan on the env (idempotent: the same plan twice is one install)."""
    checked = validate_plan(plan)
    current = getattr(env, _PLAN, None)
    if current != checked:
        setattr(env, _PLAN, checked)
    return checked


def compiled_plan(env) -> Optional[Dict[str, Any]]:
    """The plan compiled into this env's ``up_curriculum`` CurrTerm, or None when the env cfg has none."""
    term = getattr(getattr(getattr(env, "cfg", None), "curriculum", None), "up_curriculum", None)
    params = getattr(term, "params", None)
    return params.get("plan") if isinstance(params, Mapping) else None


def attach(env) -> Optional[Dict[str, Any]]:
    """Launcher side: install the compiled plan before the first stage pin (the CurrTerm would only install it at the
    first reset). None when the env cfg carries no curriculum plan."""
    plan = compiled_plan(env)
    return install(env, plan) if plan is not None else None


def set_start_iteration(env, start: int) -> None:
    """The runner's iteration when training (re)starts: a resume continues every ramp from there."""
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise CurriculumError(f"start iteration must be a whole number >= 0, got {start!r}")
    setattr(env, _ITER0, int(start))


def pin_stage(env, overrides: Optional[Mapping[str, Any]], *, stage: str = "stage") -> Dict[str, float]:
    """Pin this stage's dimensions from its PPO overrides; the previous stage's pins are cleared.

    A key that names a dimension the compiled env has no consumer for is refused: the compiler refuses it first,
    so reaching here means the argv and the env cfg come from different compiles."""
    plan = getattr(env, _PLAN, None)
    pinnable = set((plan or {}).get("pinnable") or [])
    pins: Dict[str, float] = {}
    for key, value in (overrides or {}).items():
        dim = STAGE_KEYS.get(key)
        if dim is None:
            continue
        if dim not in pinnable:
            raise CurriculumError(f"{stage}.{key}: this env has nothing it scales ({dim}); "
                                  f"the stage schedule and the env cfg come from different compiles")
        pins[dim] = check_level(dim, value, f"{stage}.{key}")
    setattr(env, _PINS, pins)
    return dict(pins)


def finish(env) -> None:
    """End of training: no pin, every ramp at its end (the evaluation's fixed difficulty)."""
    setattr(env, _PINS, {})
    setattr(env, _DONE, True)


def scale_ranges(ranges: Mapping[str, Iterable[float]], factor: float) -> Dict[str, tuple]:
    """``{axis: (lo, hi)}`` with both ends multiplied by ``factor`` (a push's velocity ranges)."""
    return {axis: tuple(float(v) * float(factor) for v in pair) for axis, pair in ranges.items()}


def scaled_noise(noise: Mapping[str, Any], factor: float) -> Dict[str, float]:
    """A ray rig's ``{range_std, dropout}`` at ``factor``; dropout stays a probability."""
    return {"range_std": float(noise.get("range_std", 0.0)) * float(factor),
            "dropout": min(1.0, float(noise.get("dropout", 0.0)) * float(factor))}


def curriculum_term(env, env_ids, plan):
    """The ``up_curriculum`` CurrTerm: installs the plan and returns every dimension's level (Isaac Lab logs a
    returned dict as Curriculum/up_curriculum/<dim>, so the levels reach the run's curves)."""
    checked = install(env, plan)
    dims = set(checked["ramps"]) | set(checked["pinnable"])
    return {dim: level(env, dim) for dim in sorted(dims)}
