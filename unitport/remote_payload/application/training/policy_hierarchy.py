"""A hierarchical policy bundle: the contract and the deploy runtime (navigation_design.md §4.4 D1, D2, D4).

Stdlib only. One module, read by three places:

* the finalizer (``bundle_finalizer``) -- ``build`` turns the compile's frozen-policy record, the run's record and the
  upper policy's deploy rows into ``deploy_contract.hierarchy``; ``validate`` refuses a malformed one by name;
* ``policy_interface_consumer.carry_deploy`` -- carries it into ``deploy.json`` (``validate`` again);
* the helper's local review (``sim_review``) -- ``Shaper`` and ``GoalRuntime``, the scalar twins of
  ``frozen_policy_runtime.UpperShaper`` and ``task_navigate`` that a deployed stack runs. The page runs the same
  steps in ``js/training/policy_hierarchy.mjs``; ``backend/tests/test_policy_hierarchy_parity.py`` holds all three to
  the training runtime.

THE STACK. The upper policy acts every ``rate_div`` lower control periods. Its action (one value per direction the lower
was trained on) is squashed (tanh), capped per direction and low-passed (``shaping``), then written into the lower's
command cells in the lower's own units. The lower acts every period on its own observation (``lower.obs_terms``, its
bundle's deploy rows): the row ``lower.rows.command`` reads the shaped command, ``lower.rows.last_action`` the lower's
own last output, ``lower.rows.task_mode`` the gait column the run fixed, ``lower.rows.gait_clock`` /
``lower.rows.gait_command`` the lower's own gait clock (``lower.gait_clock``, ``LowerClock``: the chosen gait's timing,
its commanded quantities held at their authored rest); every other row is the robot's own state.

THE GOAL. ``goal.spec`` is the item's goal spec as the run read it. The goal reaches the upper policy in the base's yaw
frame (unit direction + log(distance + 1) per goal row; heading cos / sin for a point with heading; the next waypoint
for a path; the target velocity for a moving target). At deploy there is no goal noise and no delay, and the reach
distance is the authored one (the curriculum's end). A Point policy may be handed a queue of goals: each is handed over
when the one before is held for ``hold_s`` (user ruling 2026-11-15, Q2), as a new episode (its own time budget).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

SCHEMA = "unitport.hierarchy@1"
#: The lower policy's deploy copy, beside ``policy.onnx`` in the bundle.
LOWER_FILE = "policy_lower.onnx"
CAPABILITY = "navigation_goal"
GOAL_PREFIX = "nav_goal_"
TIME_LEFT = "nav_time_left"
FRAME = "base_yaw"
SUBTYPES = ("point", "path", "moving")
#: The per-episode spread training drew around the authored smoothing (frozen_policy_runtime.SMOOTHING_BAND).
SMOOTHING_BAND = 0.1
#: The lower command channel whose trained high is a moving target's 100 % (task_navigate.FORWARD_CHANNEL).
FORWARD_CHANNEL = "lin_vel_x"
#: Layout functions of the upper's own last action (the Navigation upper group reads task_nav_last_action) and of a
#: (canvas) velocity command (app/compile/frozen_policy.py; the Navigation upper reads none).
LAST_ACTION_FUNCS = ("mdp.last_action", "_unitport_task_nav_last_action")
COMMAND_FUNCS = ("mdp.generated_commands",)
#: The upper row encoding of task_nav_last_action: the block must name it as the upper's last action.
LAST_ACTION_ENCODING = "nav_last_action"
#: A deploy row reading a LiDAR rig is named this prefix + the rig id (manifest_parser.RAY_ROW_PREFIX); a height scan
#: reads the one ``height_scanner``.
RAY_ROW_PREFIX = "ray__"
HEIGHT_ROW, HEIGHT_ID = "height_scan", "height_scanner"
SENSOR_KINDS = ("lidar", HEIGHT_ID)
#: The lower's gait clock rows (env_cfg_compiler: _unitport_gait_clock_obs / _unitport_gait_command_obs) and the
#: quantities a gait channel may command, in the gait_command row's order.
GAIT_CLOCK_OBS, GAIT_COMMAND_OBS = "_unitport_gait_clock_obs", "_unitport_gait_command_obs"
GAIT_QUANTITIES = ("frequency_hz", "body_height", "step_height")


class HierarchyError(ValueError):
    pass


def _fail(msg: str) -> None:
    raise HierarchyError("hierarchy_invalid: " + msg)


def _num(v, path, lo=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
            or (lo is not None and float(v) < lo):
        _fail(f"{path} is not a finite number{'' if lo is None else ' >= ' + str(lo)}")
    return float(v)


def _int(v, path, lo=1):
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        _fail(f"{path} is not a whole number >= {lo}")
    return v


def _digest(v, path):
    if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
        _fail(f"{path} is not a sha256")


def goal_width(spec: Dict[str, Any]) -> int:
    """Values in the goal observation (navigate_spec.nav_goal_width, restated: this module ships to the deploy side)."""
    sub = spec["subtype"]
    return 3 + (2 if sub == "point" and spec.get("heading") else 0) + (3 if sub == "path" else 0) \
        + (2 if sub == "moving" else 0)


# ---------------------------------------------------------------- the contract
def upper_roles(group: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """``{last_action, command}``: the upper's rows (by name) that read its own last action and the run's velocity
    command, from this run's frozen observation layout (``deploy_meta.obs_layout.groups.policy``)."""
    terms = list((group or {}).get("terms") or [])
    pick = lambda funcs: next((t.get("name") for t in terms if t.get("func") in funcs), None)  # noqa: E731
    return {"last_action": pick(LAST_ACTION_FUNCS), "command": pick(COMMAND_FUNCS)}


def build(frozen: Dict[str, Any], run_record: Dict[str, Any], lower_onnx: Dict[str, Any], *,
          upper_rows: Sequence[Dict[str, Any]], upper_roles: Dict[str, Optional[str]], upper_step_dt: float,
          upper_action_dim: int) -> Dict[str, Any]:
    """``deploy_contract.hierarchy`` of a finished hierarchical run.

    ``frozen`` is ``deploy_meta.frozen_policies`` (app/compile/frozen_policy.py ``finish``), ``run_record`` the run's
    ``params/unitport_frozen.json``, ``lower_onnx`` the deploy copy it names (``{sha256, bytes, obs_dim, action_dim}``),
    ``upper_rows`` the upper policy's deploy observation rows in order and ``upper_roles`` which of them is its own last
    action / its velocity command (``{last_action, command}``)."""
    policies = (frozen or {}).get("policies") or {}
    if len(policies) != 1:
        _fail(f"a hierarchical bundle runs exactly one lower policy, the run names {sorted(policies)}")
    (key, row), = policies.items()
    for field in ("deploy_rows", "rows", "lower_decimation", "lower_sim_dt", "channels", "cells", "neutral"):
        if row.get(field) is None:
            _fail(f"the compile's record of the lower policy lacks {field}; compile and train it again")
    measured = ((run_record or {}).get("policies") or {}).get(key) or {}
    goal_rows = [r for r in upper_rows if str(r.get("encoding") or "").startswith(GOAL_PREFIX)]
    if len(goal_rows) != 1:
        _fail(f"the upper policy reads {len(goal_rows)} goal rows; a hierarchical bundle has one")
    spec = (goal_rows[0].get("params") or {}).get("spec")
    time_rows = [r["name"] for r in upper_rows if r.get("encoding") == TIME_LEFT]
    caps = row.get("caps") or [100.0] * len(row["channels"])
    lower_step = float(row["lower_sim_dt"]) * int(row["lower_decimation"])
    gait_index = int(row.get("gait_index", -1))
    out = {
        "schema": SCHEMA,
        "rate_div": int(frozen.get("rate_div") or row.get("rate_div") or 0),
        "upper": {"step_dt": float(upper_step_dt), "action_dim": int(upper_action_dim),
                  "rows": {"last_action": upper_roles.get("last_action"), "command": upper_roles.get("command")}},
        "shaping": {"squash": "tanh", "smoothing": float(row.get("smoothing") or 0.0), "smoothing_band": SMOOTHING_BAND,
                    "channels": [{"name": c["name"], "low": float(c["low"]), "high": float(c["high"]),
                                  "cap_pct": float(cap)} for c, cap in zip(row["channels"], caps)],
                    "cells": list(row["cells"]), "neutral": [float(v) for v in row["neutral"]]},
        "lower": {"key": key, "file": LOWER_FILE, "sha256": lower_onnx["sha256"], "bytes": int(lower_onnx["bytes"]),
                  "obs_dim": int(lower_onnx["obs_dim"]), "action_dim": int(lower_onnx["action_dim"]),
                  "checkpoint": {"resource": row.get("resource"), "file": row.get("file"), "sha256": row.get("sha256"),
                                 "measured_sha256": measured.get("sha256")},
                  "layout_digest": row.get("layout_digest"), "decimation": int(row["lower_decimation"]),
                  "sim_dt": float(row["lower_sim_dt"]), "step_dt": lower_step,
                  "obs_terms": [dict(r) for r in row["deploy_rows"]], "rows": dict(row["rows"]),
                  "task_mode": ({"gait": row.get("gait"), "column": gait_index, "modes": list(row.get("modes") or [])}
                                if gait_index >= 0 else None),
                  "sensors": [dict(s) for s in row.get("sensors") or []],
                  "gait_clock": dict(row["gait_clock"]) if isinstance(row.get("gait_clock"), dict) else None,
                  "bundle": row.get("bundle") or None, "display_name": row.get("display_name") or None},
        "goal": {"capability": CAPABILITY, "row": goal_rows[0]["name"], "encoding": goal_rows[0].get("encoding"),
                 "frame": FRAME, "time_left_row": time_rows[0] if time_rows else None, "spec": spec},
    }
    validate(out)
    return out


def validate(h: Dict[str, Any]) -> Dict[str, Any]:
    """Refuse a hierarchy block a deployed stack could not run exactly as it trained; returns it."""
    if not isinstance(h, dict) or h.get("schema") != SCHEMA:
        _fail(f"schema is not {SCHEMA}")
    rate = _int(h.get("rate_div"), "rate_div")
    up, sh, lo, goal = h.get("upper"), h.get("shaping"), h.get("lower"), h.get("goal")
    if not all(isinstance(x, dict) for x in (up, sh, lo, goal)):
        _fail("upper, shaping, lower and goal are required")
    adim = _int(up.get("action_dim"), "upper.action_dim")
    chans, cells, neutral = sh.get("channels"), sh.get("cells"), sh.get("neutral")
    if sh.get("squash") != "tanh":
        _fail("shaping.squash must be tanh")
    if not isinstance(chans, list) or len(chans) != adim:
        _fail(f"shaping names {len(chans) if isinstance(chans, list) else 0} directions, the upper outputs {adim}")
    if not isinstance(cells, list) or not cells or not isinstance(neutral, list) or len(neutral) != len(cells):
        _fail("shaping.cells and shaping.neutral must be the lower command's cells and their rest values")
    for i, c in enumerate(chans):
        if not isinstance(c, dict) or c.get("name") not in cells:
            _fail(f"shaping.channels[{i}] is not a cell of the lower command")
        low, high, cap = _num(c.get("low"), "low"), _num(c.get("high"), "high"), _num(c.get("cap_pct"), "cap_pct")
        if not high > low or not 0.0 < cap <= 100.0:
            _fail(f"shaping.channels[{i}] has range [{low}, {high}] and cap {cap} %")
    smooth = _num(sh.get("smoothing"), "shaping.smoothing", 0.0)
    if smooth >= 1.0:
        _fail("shaping.smoothing must be below 1")
    if lo.get("file") != LOWER_FILE:
        _fail(f"lower.file must be {LOWER_FILE}")
    _digest(lo.get("sha256"), "lower.sha256")
    _int(lo.get("bytes"), "lower.bytes")
    _int(lo.get("action_dim"), "lower.action_dim")
    odim = _int(lo.get("obs_dim"), "lower.obs_dim")
    dec = _int(lo.get("decimation"), "lower.decimation")
    sim_dt, step = _num(lo.get("sim_dt"), "lower.sim_dt", 0.0), _num(lo.get("step_dt"), "lower.step_dt", 0.0)
    if not math.isclose(step, sim_dt * dec, rel_tol=1e-9):
        _fail("lower.step_dt is not sim_dt x decimation")
    if not math.isclose(_num(up.get("step_dt"), "upper.step_dt", 0.0), step * rate, rel_tol=1e-9):
        _fail("upper.step_dt is not the lower's period x rate_div")
    terms = lo.get("obs_terms")
    if not isinstance(terms, list) or not terms:
        _fail("lower.obs_terms are required")
    width = 0
    for t in terms:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str):
            _fail("lower.obs_terms rows need a name")
        width += _int(t.get("dim"), f"lower.obs_terms.{t.get('name')}.dim") * int(t.get("history_length") or 1)
    if width != odim:
        _fail(f"lower.obs_terms are {width} values wide, the lower reads {odim}")
    names = {t["name"]: t for t in terms}
    rows = lo.get("rows") or {}
    cmd = rows.get("command")
    if cmd not in names or int(names[cmd]["dim"]) != len(cells):
        _fail("lower.rows.command must name the lower's command row, one value per command cell")
    for role in ("last_action", "task_mode", "gait_clock", "gait_command"):
        if rows.get(role) is not None and rows[role] not in names:
            _fail(f"lower.rows.{role} names no lower row")
    if rows.get("last_action") is not None and int(names[rows["last_action"]]["dim"]) != int(lo["action_dim"]):
        _fail("lower.rows.last_action is not one value per lower action")
    tm = lo.get("task_mode")
    if rows.get("task_mode") is not None:
        if not isinstance(tm, dict) or not 0 <= _int(tm.get("column"), "lower.task_mode.column", 0) \
                < int(names[rows["task_mode"]]["dim"]):
            _fail("the lower reads a gait column but lower.task_mode names none inside it")
    _check_lower_clock(lo, names, rows)
    _check_lower_sensors(lo, terms)
    for f in ("bundle", "display_name"):
        if lo.get(f) is not None and (not isinstance(lo[f], str) or not lo[f]):
            _fail(f"lower.{f} is not a name")
    if goal.get("capability") != CAPABILITY or goal.get("frame") != FRAME:
        _fail(f"goal must declare the {CAPABILITY} capability in the {FRAME} frame")
    spec = goal.get("spec")
    if not isinstance(spec, dict) or spec.get("subtype") not in SUBTYPES:
        _fail(f"goal.spec.subtype must be one of {list(SUBTYPES)}")
    if goal.get("encoding") != GOAL_PREFIX + spec["subtype"]:
        _fail("goal.encoding is not the goal spec's subtype")
    for f in ("reach_m", "hold_s", "still_mps", "heading_tol_rad", "budget_s"):
        _num(spec.get(f), "goal.spec." + f, 0.0)
    t = spec.get("timeout") or {}
    _num(t.get("per_m_s"), "goal.spec.timeout.per_m_s", 0.0)
    _num(t.get("floor_s"), "goal.spec.timeout.floor_s", 0.0)
    if spec["subtype"] == "moving":
        _num((spec.get("target") or {}).get("follow_m"), "goal.spec.target.follow_m", 0.0)
        _num((spec.get("target") or {}).get("speed_pct"), "goal.spec.target.speed_pct", 0.0)
        if FORWARD_CHANNEL not in [c["name"] for c in chans]:
            _fail("a moving target needs the lower's forward direction")
    return h


def lower_clock_spec(record: Any, terms: Sequence[Dict[str, Any]], gait: str = "") -> tuple:
    """(``lower.gait_clock`` or None, problem): the lower's own gait clock, from its ``deploy_meta.gait_clock`` record,
    for the gait the run drives (``gait``, a Task item id) or its only timed one. None when the lower reads no clock row.
    ``{item, feet, hz, duty, offsets, commands}``: foot keys in the row's order, the gait's frequency (Hz) and stance
    share, each foot's phase offset (None: a foot it does not time, read as 0), and per commanded quantity its range and
    the authored rest u (env_cfg_compiler ``_gait_command_meta``) the run holds it at: no upper policy commands it."""
    funcs = {t.get("func") for t in terms or []}
    if GAIT_CLOCK_OBS not in funcs and GAIT_COMMAND_OBS not in funcs:
        return None, None
    if not isinstance(record, dict) or record.get("encoding") != "sin_cos_per_foot" or not record.get("feet") \
            or not isinstance(record.get("items"), dict) or not record["items"]:
        return None, "it reads a gait clock but its record carries no gait timing; train it again"
    items = record["items"]
    if gait and gait in items:
        iid = gait
    elif len(items) == 1:
        iid = next(iter(items))
    else:
        return None, f"it times several gaits {sorted(items)}; choose the gait the upper policy drives"
    row = items[iid]
    if not isinstance(row, list) or len(row) < 3 or not isinstance(row[2], dict):
        return None, f"its gait {iid!r} records no timing; train it again"
    feet = [str(f[1]) for f in record["feet"]]
    cmds = ((record.get("commands") or {}).get("items") or {}).get(iid) or {}
    if len(row) > 3 and row[3] and not cmds:
        return None, "it reads gait commands but its record carries no command ranges; train it again"
    spec = {"item": iid, "feet": feet, "hz": float(row[0]), "duty": float(row[1]),
            "offsets": [float(row[2][f]) if isinstance(row[2].get(f), (int, float)) else None for f in feet],
            "commands": {q: {"range": [float(e["range"][0]), float(e["range"][1])], "rest": float(e["rest"])}
                         for q, e in cmds.items() if q in GAIT_QUANTITIES}}
    return spec, None


def _check_lower_clock(lo: Dict[str, Any], names: Dict[str, Any], rows: Dict[str, Any]) -> None:
    """``lower.gait_clock``: required, well formed and as wide as its rows exactly when the lower reads one."""
    gc = lo.get("gait_clock")
    if rows.get("gait_clock") is None and rows.get("gait_command") is None:
        if gc is not None:
            _fail("lower.gait_clock is set but the lower reads no gait clock row")
        return
    if not isinstance(gc, dict) or not isinstance(gc.get("feet"), list) or not gc["feet"]:
        _fail("the lower reads a gait clock but lower.gait_clock names no feet")
    _num(gc.get("hz"), "lower.gait_clock.hz", 0.0)
    duty = _num(gc.get("duty"), "lower.gait_clock.duty", 0.0)
    offs = gc.get("offsets")
    if not isinstance(offs, list) or len(offs) != len(gc["feet"]) or duty > 1.0:
        _fail("lower.gait_clock.offsets must be one per foot")
    for i, o in enumerate(offs):
        if o is not None:
            _num(o, f"lower.gait_clock.offsets[{i}]")
    cmds = gc.get("commands")
    if not isinstance(cmds, dict):
        _fail("lower.gait_clock.commands must be an object")
    for q, e in cmds.items():
        if q not in GAIT_QUANTITIES or not isinstance(e, dict) or not isinstance(e.get("range"), list) \
                or len(e["range"]) != 2:
            _fail(f"lower.gait_clock.commands.{q} is not a commanded gait quantity")
        low = _num(e["range"][0], f"lower.gait_clock.commands.{q}.range")
        high = _num(e["range"][1], f"lower.gait_clock.commands.{q}.range")
        if high < low or abs(_num(e.get("rest"), f"lower.gait_clock.commands.{q}.rest")) > 1.0:
            _fail(f"lower.gait_clock.commands.{q} has an invalid range or rest")
    if rows.get("gait_clock") is not None and int(names[rows["gait_clock"]]["dim"]) != 2 * len(gc["feet"]):
        _fail("lower.rows.gait_clock is not sin and cos per timed foot")
    if rows.get("gait_command") is not None and int(names[rows["gait_command"]]["dim"]) != len(GAIT_QUANTITIES):
        _fail("lower.rows.gait_command is not one value per gait quantity")


def clock_rate(spec: Dict[str, Any]) -> float:
    """The clock's frequency (Hz): the gait's own, or its commanded frequency held at the authored rest; 0 holds it."""
    hz = float(spec["hz"])
    f = (spec.get("commands") or {}).get("frequency_hz")
    if not f or hz <= 0:
        return hz
    return f["range"][0] + (float(f["rest"]) + 1.0) * 0.5 * (f["range"][1] - f["range"][0])


class LowerClock:
    """The lower's own gait clock in one environment (the deploy twin of ``frozen_policy_runtime.LowerClockTorch``):
    ``values`` / ``command`` are its two rows now; ``tick(dt)`` advances it one lower period, after the lower acted."""

    def __init__(self, spec: Dict[str, Any], phase: float = 0.0):
        self.spec, self.start = spec, float(phase)
        cmds = spec.get("commands") or {}
        self.u = [float(cmds[q]["rest"]) if q in cmds else 0.0 for q in GAIT_QUANTITIES]
        self.has = [1.0 if q in cmds else 0.0 for q in GAIT_QUANTITIES]
        self.hz = clock_rate(spec)
        self.on = 1.0 if float(spec["hz"]) > 0 else 0.0
        self.reset()

    def reset(self, phase: Optional[float] = None) -> None:
        self.phase = self.start if phase is None else float(phase)

    def values(self) -> List[float]:
        ang = [None if o is None else 2.0 * math.pi * ((self.phase + o) % 1.0) for o in self.spec["offsets"]]
        return ([0.0 if a is None else math.sin(a) * self.on for a in ang]
                + [0.0 if a is None else math.cos(a) * self.on for a in ang])

    def command(self) -> List[float]:
        return [u * h for u, h in zip(self.u, self.has)]

    def tick(self, dt: float) -> None:
        self.phase = (self.phase + float(dt) * self.hz) % 1.0


def lower_sensor_reads(terms: Sequence[Dict[str, Any]]) -> List[str]:
    """The lower's deploy rows that read an exteroceptive sensor (a LiDAR rig's ray row, a live height scan)."""
    return [str(t.get("name")) for t in terms if isinstance(t, dict) and (
        (t.get("name") == HEIGHT_ROW and t.get("source") != "constant")
        or str(t.get("name") or "").startswith(RAY_ROW_PREFIX))]


def lower_deploy_rows(contract: Any, names: Sequence[str]) -> tuple:
    """(the lower's deploy observation rows in order, problem): its bundle's own ``deploy_contract.observations``,
    whose names must be its observation layout's (``names``) in order -- the deploy side rebuilds the lower's input from
    them as the run rebuilt it from the layout. Read by the compile (a Library lower) and the finalizer (a lower an
    upstream Trainer of the same canvas trained, filled in by the orchestrator)."""
    obs = contract.get("observations") if isinstance(contract, dict) else None
    if not isinstance(obs, dict) or not obs:
        return [], "the bundle records no deploy observation rows; export it again"
    out = [dict(row, name=name) for name, row in obs.items() if isinstance(row, dict)]
    if [r["name"] for r in out] != list(names):
        return [], (f"its deploy rows {[r['name'] for r in out][:6]} are not its observation layout "
                    f"{list(names)[:6]}")
    return out, None


def lower_sensor_specs(contract: Any, deploy_rows: Sequence[Dict[str, Any]]) -> tuple:
    """(the specs of the LiDAR / height scan the lower's own rows read, problem): its bundle's
    ``deploy_contract.sensors``, one per such row, carried so the stack's deploy contract names them (D3)."""
    reads = lower_sensor_reads(deploy_rows)
    if not reads:
        return [], None
    specs = contract.get("sensors") if isinstance(contract, dict) else None
    if not isinstance(specs, list):
        return [], (f"its rows {reads[:3]} read a LiDAR / height scan but the bundle records no sensor spec; "
                    f"export it again")
    by_obs = {s.get("observation"): s for s in specs if isinstance(s, dict) and "observation" in s}
    gone = [n for n in reads if n not in by_obs]
    if gone:
        return [], f"its rows {gone[:3]} read a sensor its deploy contract names no spec for; export it again"
    return [dict(by_obs[n]) for n in reads], None


def _check_lower_sensors(lo: Dict[str, Any], terms: Sequence[Dict[str, Any]]) -> None:
    """``lower.sensors``: one spec per sensor-reading lower row, named after the row it feeds (D3). A block written
    before the field existed has none, which is right only for a lower that reads no LiDAR / height scan."""
    sens = lo.get("sensors", [])
    if not isinstance(sens, list):
        _fail("lower.sensors must be a list")
    have = {}
    for i, s in enumerate(sens):
        if not isinstance(s, dict) or s.get("kind") not in SENSOR_KINDS or not isinstance(s.get("observation"), str):
            _fail(f"lower.sensors[{i}] is not a LiDAR / height-scan spec naming the row it feeds")
        obs = s["observation"]
        if obs in have:
            _fail(f"lower.sensors names {obs} twice")
        want = HEIGHT_ID if obs == HEIGHT_ROW else obs[len(RAY_ROW_PREFIX):] if obs.startswith(RAY_ROW_PREFIX) else None
        if want is None or s.get("id") != want:
            _fail(f"lower.sensors[{i}] feeds {obs} but names sensor {s.get('id')!r}")
        have[obs] = s
    reads = lower_sensor_reads(terms)
    if sorted(have) != sorted(reads):
        _fail(f"lower.sensors name {sorted(have)}, the lower's rows read {sorted(reads)}; finalize the run again")


def check_upper_rows(h: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> None:
    """The bundle's upper rows hold the goal / time / last-action / command rows the block names, at their widths."""
    names = {r.get("name"): r for r in rows}
    goal = h["goal"]
    g = names.get(goal["row"])
    if g is None or int(g.get("dim") or 0) != goal_width(goal["spec"]) or g.get("encoding") != goal["encoding"]:
        _fail("goal.row is not the upper's goal row at the spec's width")
    if goal.get("time_left_row") is not None and int((names.get(goal["time_left_row"]) or {}).get("dim") or 0) != 1:
        _fail("goal.time_left_row is not a one-value upper row")
    roles = h["upper"].get("rows") or {}
    la = roles.get("last_action")
    if la is not None and int((names.get(la) or {}).get("dim") or 0) != int(h["upper"]["action_dim"]):
        _fail("upper.rows.last_action is not one value per upper action")
    unnamed = [r.get("name") for r in rows if r.get("encoding") == LAST_ACTION_ENCODING and r.get("name") != la]
    if unnamed:
        _fail(f"upper row {unnamed[0]} is the upper's last action but upper.rows.last_action names {la}; "
              f"finalize the run again")
    if roles.get("command") is not None and roles["command"] not in names:
        _fail("upper.rows.command names no upper row")


# ---------------------------------------------------------------- the deploy runtime
def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _to_yaw(x: float, y: float, yaw: float):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x + s * y, -s * x + c * y


class Shaper:
    """tanh -> per-direction cap -> low-pass -> the lower's command cells (frozen_policy_runtime.UpperShaper at the
    authored smoothing: training drew it per episode within ``smoothing_band``)."""

    def __init__(self, shaping: Dict[str, Any]):
        self.cells = list(shaping["cells"])
        self.neutral = [float(v) for v in shaping["neutral"]]
        self.chans = [dict(c) for c in shaping["channels"]]
        self.cols = [self.cells.index(c["name"]) for c in self.chans]
        self.alpha = float(shaping.get("smoothing") or 0.0)
        self.reset()

    def reset(self) -> None:
        self.frac = [0.0] * len(self.chans)
        self.command = list(self.neutral)

    def step(self, raw: Sequence[float]) -> List[float]:
        if len(raw) != len(self.chans):
            raise HierarchyError(f"the upper policy output {len(raw)} values for {len(self.chans)} directions")
        cmd = list(self.neutral)
        for i, c in enumerate(self.chans):
            target = math.tanh(float(raw[i])) * c["cap_pct"] / 100.0
            self.frac[i] = self.alpha * self.frac[i] + (1.0 - self.alpha) * target
            f = self.frac[i]
            v = f * c["high"] if f >= 0 else -f * c["low"]
            cmd[self.cols[i]] = min(max(v, c["low"]), c["high"])
        self.command = cmd
        return cmd

    def percent(self) -> List[float]:
        """The stick each direction holds now, in percent of the lower's full stick (what the page shows)."""
        return [100.0 * f for f in self.frac]


class GoalRuntime:
    """Goal, arrival and the goal observation of a deployed Navigation policy (task_navigate without noise, delay or
    curriculum). Positions are world metres; ``robot`` is ``{"xy": (x, y), "yaw": rad, "vel": (vx, vy)}``."""

    def __init__(self, spec: Dict[str, Any], *, forward_high: Optional[float] = None):
        self.spec = dict(spec)
        self.sub = spec["subtype"]
        self.forward_high = forward_high
        self.goals: List[Dict[str, float]] = []
        self.target_vel = (0.0, 0.0)
        self._clear_state()

    def _clear_state(self) -> None:
        self.index = 0
        self.t = 0.0
        self.hold_t = 0.0
        self.budget = float(self.spec["budget_s"]) + float(self.spec["hold_s"])
        self.inside = self.held = self.arrived = False
        self.started = False

    # -- the goal queue
    def _budget(self, length: float) -> float:
        s = self.spec
        t = min(max(float(s["timeout"]["per_m_s"]) * length, float(s["timeout"]["floor_s"])), float(s["budget_s"]))
        return t + float(s["hold_s"])

    def _length(self, start, goals) -> float:
        pts = [tuple(start)] + [(g["x"], g["y"]) for g in goals]
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))

    def set_goals(self, goals: Sequence[Dict[str, float]], robot_xy) -> None:
        """A new goal (point / moving target) or route (path, or a Point policy's queue); the episode restarts."""
        self.goals = [{"x": float(g["x"]), "y": float(g["y"]), "yaw": float(g.get("yaw") or 0.0)} for g in goals]
        self._clear_state()
        self._anchor = tuple(float(v) for v in robot_xy)
        self.budget = self._budget(self._length(self._anchor, self.goals if self.sub == "path" else self.goals[:1]))

    def push_goal(self, goal: Dict[str, float], robot_xy) -> None:
        """Append a goal: a path's next waypoint, or the next goal a Point policy is handed on arrival (Q2)."""
        if not self.goals or self.arrived:
            return self.set_goals([goal], robot_xy)
        self.goals.append({"x": float(goal["x"]), "y": float(goal["y"]), "yaw": float(goal.get("yaw") or 0.0)})
        if self.sub == "path":
            self.budget = self._budget(self._length(self._anchor, self.goals))

    def set_target(self, x: float, y: float, vx: float, vy: float) -> None:
        """A moving target's position and velocity (m, m/s), as the user drags it."""
        if not self.goals:
            self.goals = [{"x": float(x), "y": float(y), "yaw": 0.0}]
        else:
            self.goals[0].update(x=float(x), y=float(y))
        self.target_vel = (float(vx), float(vy))

    def target_speed(self, pct: float) -> float:
        """m/s of ``pct`` % of the lower's full forward stick (a moving target's speed, task_navigate._forward_speed)."""
        if self.forward_high is None:
            raise HierarchyError("a moving target needs the lower policy's forward direction")
        return float(pct) / 100.0 * self.forward_high

    def current(self) -> Optional[Dict[str, float]]:
        return self.goals[self.index] if self.goals else None

    # -- one upper step
    def _error(self, robot) -> float:
        g = self.current()
        d = math.hypot(g["x"] - robot["xy"][0], g["y"] - robot["xy"][1])
        return abs(d - float(self.spec["target"]["follow_m"])) if self.sub == "moving" else d

    def tick(self, robot, dt: float) -> None:
        """After the physics of one upper step: arrival (inside reach, still, aligned; held for hold_s)."""
        if not self.goals:
            return
        s = self.spec
        inside = self._error(robot) <= float(s["reach_m"])
        if self.sub != "moving":
            inside = inside and math.hypot(*robot["vel"]) <= float(s["still_mps"])
        if self.sub == "point" and s.get("heading"):
            inside = inside and abs(_wrap(self.current()["yaw"] - robot["yaw"])) <= float(s["heading_tol_rad"])
        self.inside = inside
        self.t += dt
        self.hold_t = self.hold_t + dt if inside else 0.0
        self.held = inside and self.hold_t + 1e-6 >= float(s["hold_s"])
        self.arrived = self.held and self.index >= len(self.goals) - 1

    def advance(self, robot) -> bool:
        """After ``tick``: hand over the next goal once the current one is held. A path keeps its clock; a Point
        policy's next goal is a new episode with its own budget."""
        if not (self.held and self.index < len(self.goals) - 1):
            return False
        self.index += 1
        self.hold_t = 0.0
        self.held = False
        if self.sub != "path":
            self.t = 0.0
            self.budget = self._budget(self._length(robot["xy"], [self.goals[self.index]]))
        return True

    def move_target(self, dt: float) -> None:
        if self.sub == "moving" and self.goals:
            g = self.goals[0]
            g["x"] += self.target_vel[0] * dt
            g["y"] += self.target_vel[1] * dt

    def upper_step(self, robot, dt: float) -> List[float]:
        """One upper step: arrival and hand-over for the step that just ran (none before the first), the target moved,
        then the goal observation the upper policy reads now."""
        if self.started:
            self.tick(robot, dt)
            self.advance(robot)
            self.move_target(dt)
        self.started = True
        return self.encode(robot)

    def encode(self, robot) -> List[float]:
        g = self.current()
        if g is None:
            raise HierarchyError("no goal is set")
        x, y, yaw = robot["xy"][0], robot["xy"][1], robot["yaw"]

        def cell(p):
            rx, ry = _to_yaw(p["x"] - x, p["y"] - y, yaw)
            d = math.hypot(rx, ry)
            return [rx / max(d, 1e-6), ry / max(d, 1e-6), math.log1p(d)]

        out = cell(g)
        if self.sub == "point" and self.spec.get("heading"):
            e = _wrap(g["yaw"] - yaw)
            out += [math.cos(e), math.sin(e)]
        if self.sub == "path":
            out += cell(self.goals[min(self.index + 1, len(self.goals) - 1)])
        if self.sub == "moving":
            out += list(_to_yaw(self.target_vel[0], self.target_vel[1], yaw))
        return out

    def time_left(self) -> float:
        return min(max((self.budget - self.t) / max(self.budget, 1e-6), 0.0), 1.0)

    def state(self) -> Dict[str, Any]:
        return {"index": self.index, "count": len(self.goals), "t": self.t, "budget": self.budget,
                "inside": self.inside, "held": self.held, "arrived": self.arrived}


def forward_high(h: Dict[str, Any]) -> Optional[float]:
    for c in h["shaping"]["channels"]:
        if c["name"] == FORWARD_CHANNEL:
            return float(c["high"])
    return None


__all__ = ["CAPABILITY", "FORWARD_CHANNEL", "GoalRuntime", "HierarchyError", "LOWER_FILE", "SCHEMA", "Shaper", "build",
           "check_upper_rows", "forward_high", "goal_width", "lower_sensor_reads", "upper_roles", "validate"]
