"""frozen_policy_runtime -- a frozen, already trained policy executed inside the environment.

Contract: knowledges/training_pipeline_design.md §5.3 (frozen policies) and knowledges/navigation_design.md §4.1
(B2-B5, B7). The compile side is ``app/compile/frozen_policy.py``; this module is what the compiled env-cfg imports.

* ``FrozenPolicyAction`` -- an action term for a hierarchical run. The env's action is the UPPER policy's: one value
  per direction the lower policy was trained on, in stick percent. Each env step it is shaped (tanh -> per-direction
  cap -> per-episode low-pass) into the lower's own command cells. Inside the step the lower runs at its own control
  period (``lower_decimation`` physics steps; the env decimation is that times ``rate_div``): its observation group,
  rebuilt by the compile from the bundle's frozen ``deploy_meta.obs_layout`` without noise, is computed by a private
  observation manager, the lower actor (``policy_checkpoint.load_actor`` through ``routed_distillation.FrozenTeacher``,
  deterministic mean) maps it to joint actions, and the lower's own action terms write the joint targets.
* observation functions the rebuilt groups use in place of what the lower read in its own run: ``lower_command``
  (the shaped upper action in place of ``generated_commands``), ``lower_last_action`` (the lower's own last output in
  place of ``last_action``) and ``task_mode`` (the lower's category one-hot: a constant column for a chosen gait, or the
  run's own one-hot mapped onto the lower's columns -- a distillation teacher, training_pipeline_design.md §5.3),
  ``lower_gait_clock`` / ``lower_gait_command`` (the lower's own gait clock, ``LowerClockTorch``: the chosen gait's
  timing with its commanded quantities held at their authored rest; read, then advanced one lower period after the
  lower acts, from a random phase each episode as in the lower's own run; twins ``policy_hierarchy.LowerClock``).
* ``bind`` / ``write_record`` -- the launcher hands over ``--unitport_frozen_policies`` (``{key: staged path}``); the
  term refuses a file whose sha256 is not the compiled one (when the compile names one; staging checks it against
  ``needs`` either way), and the measured digests are written to
  ``params/unitport_frozen.json`` for the finalizer's provenance cross-check, together with the deploy copy of each
  lower policy (``params/unitport_frozen_<key>.onnx``: the actor exactly as the run executes it, normalizer folded in;
  navigation_design.md §4.4 D1). A copy that cannot be exported is recorded as ``onnx_error`` and finalize stops on it
  by name; training is never stopped over the deploy copy.

Importing this module imports torch only; the Isaac Lab term classes are built on first access.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence

import torch

SCHEMA = "unitport.frozen_policies@1"
RUN_SCHEMA = "unitport.frozen_run@1"
PATHS_FLAG = "--unitport_frozen_policies"
RUN_RECORD = "unitport_frozen.json"
#: The per-episode spread around the authored smoothing (sru-navigation-sim randomises its action filter likewise).
SMOOTHING_BAND = 0.1
SMOOTHING_MAX = 0.95

#: The deploy copy of a lower policy, beside the run record (navigation_design.md §4.4 D1).
ONNX_PATTERN = "unitport_frozen_{key}.onnx"
ONNX_INPUT = "obs"
ONNX_OUTPUT = "actions"

_PATHS: Dict[str, str] = {}
_MEASURED: Dict[str, Dict[str, Any]] = {}
_LOADED: Dict[str, "LowerPolicy"] = {}


class FrozenPolicyError(ValueError):
    pass


# ---------------------------------------------------------------- staged files
def parse_paths(raw: str) -> Dict[str, str]:
    """``{key: path}`` from ``--unitport_frozen_policies``; an unsubstituted placeholder is refused by name."""
    try:
        table = json.loads(raw)
    except ValueError as exc:
        raise FrozenPolicyError(f"{PATHS_FLAG} is not JSON: {exc}") from None
    if not isinstance(table, dict) or not table:
        raise FrozenPolicyError(f"{PATHS_FLAG} must be a JSON object {{policy key: checkpoint path}}")
    for key, path in table.items():
        if not isinstance(path, str) or not path or "{{" in path:
            raise FrozenPolicyError(f"{PATHS_FLAG} has no staged file for {key!r}: {path!r}")
    return dict(table)


def bind(table: Dict[str, str]) -> None:
    _PATHS.clear()
    _PATHS.update(table)


def bound_path(key: str) -> str:
    path = _PATHS.get(key)
    if not path:
        raise FrozenPolicyError(f"the frozen policy {key!r} was not handed to this run ({PATHS_FLAG})")
    if not os.path.isfile(path):
        raise FrozenPolicyError(f"the frozen policy {key!r} is not at {path}")
    return path


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measured() -> Dict[str, Dict[str, Any]]:
    return {k: dict(v) for k, v in _MEASURED.items()}


def onnx_name(key: str) -> str:
    return ONNX_PATTERN.format(key=key)


def export_onnx(teacher, path: str) -> Dict[str, Any]:
    """The lower actor as the run executes it -- deterministic mean, its observation normalizer in front as constants
    -- written to ``path`` as a self-contained ONNX (``obs`` -> ``actions``). ``teacher`` is the loaded
    ``routed_distillation.FrozenTeacher``. Returns ``{file, sha256, bytes, obs_dim, action_dim}``."""
    import copy
    from application.training.isaac_lab.onnx_export import export_self_contained
    if getattr(teacher, "recurrent", None) is not None:
        raise FrozenPolicyError("a recurrent lower policy has no feed-forward deploy copy")
    mean = getattr(teacher, "obs_mean", None)
    den = getattr(teacher, "obs_den", None)

    class _Deployed(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.actor = actor
            self.folded = mean is not None
            if self.folded:
                self.register_buffer("obs_mean", mean.detach().cpu().clone())
                self.register_buffer("obs_den", den.detach().cpu().clone())

        def forward(self, obs):
            return self.actor((obs - self.obs_mean) / self.obs_den if self.folded else obs)

    graph = _Deployed(copy.deepcopy(teacher.actor).cpu()).eval()
    obs_dim = int(teacher.layout["obs_dim"])
    export_self_contained(graph, torch.zeros(1, obs_dim, dtype=torch.float32), path, input_names=[ONNX_INPUT],
                          output_names=[ONNX_OUTPUT], dynamic_axes={ONNX_INPUT: {0: "batch"}, ONNX_OUTPUT: {0: "batch"}},
                          opset_version=17, do_constant_folding=True)
    return {"file": os.path.basename(path), "sha256": file_sha256(path), "bytes": os.path.getsize(path),
            "obs_dim": obs_dim, "action_dim": int(teacher.layout["action_dim"])}


def write_record(params_dir: str) -> Optional[str]:
    """``params/unitport_frozen.json``: the sha256 this run measured on each frozen policy it loaded, and the deploy
    copy of each (``onnx``: ``{file, sha256, bytes, obs_dim, action_dim}``, or ``onnx_error`` naming why not)."""
    if not _MEASURED:
        return None
    os.makedirs(params_dir, exist_ok=True)
    policies = measured()
    for key, row in policies.items():
        core = _LOADED.get(key)
        try:
            if core is None:
                raise FrozenPolicyError("the loaded lower policy is not held by this process")
            row["onnx"] = export_onnx(core.teacher, os.path.join(params_dir, onnx_name(key)))
        except Exception as exc:  # noqa: BLE001 - the deploy copy never stops training; finalize names it
            row["onnx_error"] = f"{type(exc).__name__}: {exc}"
    path = os.path.join(params_dir, RUN_RECORD)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"schema": RUN_SCHEMA, "policies": policies}, fh, indent=2)
    return path


def lower_onnx(run_record: Dict[str, Any], key: str, params_dir: str) -> Dict[str, Any]:
    """The deploy copy the run record names for ``key``, read and checked: ``{file, sha256, bytes, obs_dim, action_dim,
    body}``. Raises by name when the run exported none, the file is gone, or its bytes are not the recorded ones."""
    row = ((run_record or {}).get("policies") or {}).get(key) or {}
    if row.get("onnx_error"):
        raise FrozenPolicyError(f"frozen_lower_onnx_failed: the run could not export the lower policy {key!r}: "
                                f"{row['onnx_error']}")
    rec = row.get("onnx")
    if not isinstance(rec, dict) or not isinstance(rec.get("file"), str):
        raise FrozenPolicyError(f"frozen_lower_onnx_missing: the run record names no deploy copy of the lower policy "
                                f"{key!r}; this run trained before hierarchical bundles, train it again")
    path = os.path.join(params_dir, os.path.basename(rec["file"]))
    try:
        with open(path, "rb") as fh:
            body = fh.read()
    except OSError as exc:
        raise FrozenPolicyError(f"frozen_lower_onnx_missing: {path} ({exc})") from None
    if hashlib.sha256(body).hexdigest() != rec.get("sha256") or len(body) != rec.get("bytes"):
        raise FrozenPolicyError(f"frozen_lower_onnx_mismatch: {os.path.basename(path)} is not the copy the run recorded")
    return dict(rec, body=body)


def provenance(record: Dict[str, Any], run_record: Optional[Dict[str, Any]] = None,
               joint_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """``manifest.training_provenance.frozen_policies``: ``[{key, role, resource, file, sha256}]`` from
    ``deploy_meta.frozen_policies``; the run's record is required (B7, ``frozen_run_record_missing``), every measured
    sha256 must equal the compiled one, and with
    this run's action joints (manifest ``robot.joint_names``) the lower policy's must be the same, in the same order."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise FrozenPolicyError(f"deploy_meta.frozen_policies is not a {SCHEMA} record")
    policies = record.get("policies")
    if not isinstance(policies, dict) or not policies:
        raise FrozenPolicyError("deploy_meta.frozen_policies lists no policy")
    if run_record is None:
        raise FrozenPolicyError(f"frozen_run_record_missing: a hierarchical run leaves params/{RUN_RECORD} (the sha256 "
                                f"it measured on the lower policy it executed); without it the bundle can not prove "
                                f"which lower policy trained it")
    seen = None
    if run_record is not None:
        if not isinstance(run_record, dict) or run_record.get("schema") != RUN_SCHEMA:
            raise FrozenPolicyError(f"the run record is not a {RUN_SCHEMA} record")
        seen = run_record.get("policies") or {}
        if set(seen) != set(policies):
            raise FrozenPolicyError(f"the run loaded frozen policies {sorted(seen)}, the bundle was compiled for "
                                    f"{sorted(policies)}")
    out = []
    for key, row in policies.items():
        entry = {"key": key, "role": row.get("role"), "resource": row.get("resource"), "file": row.get("file"),
                 "sha256": row.get("sha256")}
        if not all(isinstance(v, str) and v for v in entry.values()):
            raise FrozenPolicyError(f"deploy_meta.frozen_policies[{key!r}] lacks role, resource, file or sha256")
        theirs = list(row.get("joint_names") or [])
        if theirs and joint_names is not None and list(joint_names) != theirs:
            raise FrozenPolicyError(f"frozen policy {key!r} acts on joints {theirs}, this run's actions are "
                                    f"{list(joint_names)}")
        if seen is not None and (seen.get(key) or {}).get("sha256") != entry["sha256"]:
            raise FrozenPolicyError(f"frozen policy {key!r}: the run loaded sha256 {(seen.get(key) or {}).get('sha256')}, "
                                    f"the bundle was compiled against {entry['sha256']}")
        out.append(entry)
    return out


# ---------------------------------------------------------------- the upper action
def sample_smoothing(base: float, count: int, device=None) -> torch.Tensor:
    """Per-episode smoothing coefficients: ``base`` +- ``SMOOTHING_BAND``, kept in [0, SMOOTHING_MAX]; 0 stays 0."""
    if base <= 0.0:
        return torch.zeros(count, device=device)
    noise = (torch.rand(count, device=device) * 2.0 - 1.0) * SMOOTHING_BAND
    return (base + noise).clamp(0.0, SMOOTHING_MAX)


def to_command_units(frac: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Stick fraction in [-1, 1] -> the lower's command value: +1 is its trained high, -1 its trained low, 0 is 0."""
    return torch.where(frac >= 0, frac * high, -frac * low).clamp(min=low, max=high)


class UpperShaper:
    """tanh -> per-direction cap -> low-pass, then the lower's full command vector (directions it was not trained on
    held at their neutral value). ``spec``: ``cells`` (the command vector's channel names, in order), ``channels``
    (``[{name, low, high}]`` the upper drives, in action order) and ``caps`` (percent per direction)."""

    def __init__(self, spec: Dict[str, Any], num_envs: int, device, smoothing: float):
        cells = list(spec["cells"])
        chans = list(spec["channels"])
        if not chans:
            raise FrozenPolicyError("the lower policy was trained on no direction the upper policy could command")
        index = {name: i for i, name in enumerate(cells)}
        missing = [c["name"] for c in chans if c["name"] not in index]
        if missing:
            raise FrozenPolicyError(f"directions {missing} are not cells of the lower policy's command")
        self.device = device
        self.num_envs = num_envs
        self.smoothing = float(smoothing)
        self.columns = torch.as_tensor([index[c["name"]] for c in chans], device=device, dtype=torch.long)
        self.low = torch.as_tensor([float(c["low"]) for c in chans], device=device)
        self.high = torch.as_tensor([float(c["high"]) for c in chans], device=device)
        caps = list(spec.get("caps") or [100.0] * len(chans))
        if len(caps) != len(chans) or any(not (0.0 < float(c) <= 100.0) for c in caps):
            raise FrozenPolicyError(f"direction caps must be one percent in (0, 100] per direction, got {caps}")
        self.caps = torch.as_tensor([float(c) / 100.0 for c in caps], device=device)
        neutral = [float(v) for v in spec.get("neutral") or [0.0] * len(cells)]
        self.neutral = torch.as_tensor(neutral, device=device).unsqueeze(0)
        self.frac = torch.zeros(num_envs, len(chans), device=device)
        self.alpha = sample_smoothing(self.smoothing, num_envs, device)
        self.command = self.neutral.repeat(num_envs, 1)

    @property
    def dim(self) -> int:
        return int(self.columns.numel())

    def step(self, raw: torch.Tensor) -> torch.Tensor:
        target = torch.tanh(raw) * self.caps
        a = self.alpha.unsqueeze(1)
        self.frac = a * self.frac + (1.0 - a) * target
        cmd = self.neutral.repeat(raw.shape[0], 1)
        cmd[:, self.columns] = to_command_units(self.frac, self.low, self.high)
        self.command = cmd
        return cmd

    def reset(self, ids: torch.Tensor) -> None:
        self.frac[ids] = 0.0
        self.command[ids] = self.neutral
        self.alpha[ids] = sample_smoothing(self.smoothing, int(ids.numel()), self.device)


class LowerClockTorch:
    """The lower policy's own gait clock, per environment (``spec``: ``policy_hierarchy.lower_clock_spec``)."""

    def __init__(self, spec: Dict[str, Any], num_envs: int, device):
        from application.training import policy_hierarchy as PH
        cmds = spec.get("commands") or {}
        self.hz = float(PH.clock_rate(spec))
        self.on = 1.0 if float(spec["hz"]) > 0 else 0.0
        offs = spec["offsets"]
        self.offsets = torch.as_tensor([0.0 if o is None else float(o) for o in offs], device=device).unsqueeze(0)
        self.mask = torch.as_tensor([0.0 if o is None else 1.0 for o in offs], device=device).unsqueeze(0)
        self.cmd = torch.as_tensor([float(cmds[q]["rest"]) if q in cmds else 0.0 for q in PH.GAIT_QUANTITIES],
                                   device=device).unsqueeze(0).repeat(num_envs, 1)
        self.phase = torch.rand(num_envs, device=device)

    def values(self) -> torch.Tensor:
        ang = ((self.phase.unsqueeze(-1) + self.offsets) % 1.0) * (2.0 * math.pi)
        on = self.mask * self.on
        return torch.cat([torch.sin(ang) * on, torch.cos(ang) * on], dim=-1)

    def command(self) -> torch.Tensor:
        return self.cmd

    def tick(self, dt: float) -> None:
        self.phase = (self.phase + float(dt) * self.hz) % 1.0

    def reset(self, ids: torch.Tensor) -> None:
        self.phase[ids] = torch.rand(int(ids.numel()), device=self.phase.device)


class LowerPolicy:
    """The lower actor (deterministic mean, its own normalizer) and its last output, independent of Isaac Lab."""

    def __init__(self, spec: Dict[str, Any], path: str, device):
        from application.training.routed_distillation import FrozenTeacher
        got = file_sha256(path)
        # training_flow_design.md B2: a compile may leave the sha256 to staging (needs) and the finalizer (record).
        if spec.get("sha256") and got != spec["sha256"]:
            raise FrozenPolicyError(f"frozen policy {spec['key']!r}: {os.path.basename(path)} has sha256 {got[:16]}..., "
                                    f"the run was compiled against {spec['sha256'][:16]}...")
        _MEASURED[spec["key"]] = {"sha256": got, "file": os.path.basename(path), "role": spec.get("role")}
        self.teacher = FrozenTeacher.load({"key": spec["key"], "path": path, "activation": spec["activation"],
                                           "obs_group": spec.get("obs_group", "lower"), "obs_dim": spec.get("obs_dim")},
                                          device)
        _LOADED[spec["key"]] = self
        self.action_dim = int(self.teacher.layout["action_dim"])
        self.last: Optional[torch.Tensor] = None

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        action = self.teacher(obs)
        self.last = action
        return action

    def reset(self, ids: torch.Tensor, num_envs: int) -> None:
        if self.last is not None:
            self.last[ids] = 0.0
        mask = torch.zeros(num_envs, dtype=torch.bool, device=ids.device)
        mask[ids] = True
        self.teacher.reset(mask)


# ---------------------------------------------------------------- observation functions
def lower_command(env, term: str = "lower"):
    """The shaped upper action, in the lower's command units (replaces its ``generated_commands`` cells)."""
    return env.action_manager.get_term(term).command


def lower_last_action(env, term: str = "lower", start: int = 0, stop: int = -1):
    """The lower policy's own last action (replaces its ``last_action``), optionally one action term's slice."""
    t = env.action_manager.get_term(term)
    last = t.lower_last
    return last[:, start:] if stop < 0 else last[:, start:stop]


def lower_gait_clock(env, term: str = "lower"):
    """The lower's own gait clock: sin and cos of each timed foot's phase (replaces its ``_unitport_gait_clock_obs``)."""
    return env.action_manager.get_term(term).gait_clock.values()


def lower_gait_command(env, term: str = "lower"):
    """The lower's commanded gait quantities, held at their authored rest (replaces ``_unitport_gait_command_obs``)."""
    return env.action_manager.get_term(term).gait_clock.command()


def task_mode(env, width: int, columns: Sequence[int] = (), const_index: int = -1,
              command_name: str = "base_velocity"):
    """A frozen policy's category one-hot over ITS OWN columns: constant column ``const_index`` (a gait the user
    chose), or column ``j`` = the run's commanded one-hot column ``columns[j]`` (-1: never on)."""
    n = env.num_envs
    out = torch.zeros(n, int(width), device=env.device)
    if const_index >= 0:
        out[:, int(const_index)] = 1.0
        return out
    src = env.command_manager.get_term(command_name).commanded_onehot()
    for j, c in enumerate(columns):
        if int(c) >= 0:
            out[:, j] = src[:, int(c)]
    return out


def _compute_group(manager, name: str):
    try:
        return manager.compute_group(name, update_history=True)
    except TypeError:  # Isaac Lab before the update_history keyword appends on every call
        return manager.compute_group(name)


# ---------------------------------------------------------------- the Isaac Lab term
def _build_term_classes() -> None:  # pragma: no cover - exercised on a training machine
    """Define ``FrozenPolicyAction`` / ``FrozenPolicyActionCfg`` on first use, so importing this module (the compile
    service, the finalizer, offline tests) never imports Isaac Lab."""
    from isaaclab.managers import ActionTerm, ActionTermCfg
    from isaaclab.utils import configclass
    from application.training.isaac_lab import il_compat as _ilc

    class FrozenPolicyAction(ActionTerm):
        """The upper policy's action term; the lower policy and its own action terms run inside it."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            spec = dict(cfg.policy)
            self._dec = int(spec["lower_decimation"])
            if self._dec < 1 or int(env.cfg.decimation) != self._dec * int(spec["rate_div"]):
                raise FrozenPolicyError(f"the env decimation {env.cfg.decimation} is not the lower policy's "
                                        f"{self._dec} x rate {spec['rate_div']}")
            self._inner = [(name, c.class_type(c, env)) for name, c in dict(cfg.inner).items()]
            self._core = LowerPolicy(spec, bound_path(spec["key"]), env.device)
            dims = [int(t.action_dim) for _, t in self._inner]
            if sum(dims) != self._core.action_dim:
                raise FrozenPolicyError(f"the lower policy outputs {self._core.action_dim} values, its action terms "
                                        f"take {sum(dims)}")
            self._splits, start = [], 0
            for d in dims:
                self._splits.append((start, start + d))
                start += d
            # The joints the lower drives, in its action order: the run's action joints (joint_order_capture reads them).
            names = [str(j) for _, t in self._inner for j in (getattr(t, "_joint_names", None) or [])]
            if names and len(names) == self._core.action_dim:
                self._joint_names = names
                self._joint_ids = list(self._asset.find_joints(names, preserve_order=True)[0])
            self._core.last = torch.zeros(env.num_envs, self._core.action_dim, device=env.device)
            self._shape = UpperShaper(spec, env.num_envs, env.device, float(spec.get("smoothing", 0.0)))
            self._raw = torch.zeros(env.num_envs, self._shape.dim, device=env.device)
            self._obs = None
            self._sub = 0
            clock = spec.get("gait_clock")
            self._clock = LowerClockTorch(clock, env.num_envs, env.device) if clock else None
            self._lower_dt = float(env.physics_dt) * self._dec

        @property
        def action_dim(self) -> int:
            return self._shape.dim

        @property
        def raw_actions(self):
            return self._raw

        @property
        def processed_actions(self):
            return self._shape.command

        @property
        def command(self):
            return self._shape.command

        @property
        def lower_last(self):
            return self._core.last

        @property
        def gait_clock(self):
            if self._clock is None:
                raise FrozenPolicyError("the lower policy reads a gait clock the compile did not record")
            return self._clock

        def process_actions(self, actions):
            self._raw[:] = actions
            self._shape.step(actions)
            self._sub = 0

        def apply_actions(self):
            if self._sub % self._dec == 0:
                if self._obs is None:
                    from isaaclab.managers import ObservationManager
                    self._obs = ObservationManager(self.cfg.obs_cfg, self._env)
                action = self._core.act(_compute_group(self._obs, "lower"))
                for (_, term), (a, b) in zip(self._inner, self._splits):
                    term.process_actions(action[:, a:b])
                if self._clock is not None:
                    self._clock.tick(self._lower_dt)
            for _, term in self._inner:
                term.apply_actions()
            self._sub += 1

        def reset(self, env_ids=None):
            ids = _ilc.env_ids_tensor(env_ids, self.num_envs, self.device)
            self._raw[ids] = 0.0
            self._shape.reset(ids)
            self._core.reset(ids, self.num_envs)
            if self._clock is not None:
                self._clock.reset(ids)
            for _, term in self._inner:
                term.reset(env_ids)
            if self._obs is not None:
                self._obs.reset(env_ids)

    @configclass
    class FrozenPolicyActionCfg(ActionTermCfg):
        class_type: type = FrozenPolicyAction
        asset_name: str = "robot"
        #: key, role, sha256, activation, obs_dim, lower_decimation, rate_div, smoothing, cells, channels, caps, neutral,
        #: gait_clock (``policy_hierarchy.lower_clock_spec``, or absent)
        policy: dict = {}
        #: the lower policy's own action terms, in its action order
        inner: dict = {}
        #: the rebuilt observation group container (one group, ``lower``)
        obs_cfg: object = None

    for cls in (FrozenPolicyAction, FrozenPolicyActionCfg):
        cls.__qualname__ = cls.__name__  # module-level names, so a dumped or pickled cfg resolves them
    globals().update(FrozenPolicyAction=FrozenPolicyAction, FrozenPolicyActionCfg=FrozenPolicyActionCfg)


def __getattr__(name: str):
    if name in ("FrozenPolicyAction", "FrozenPolicyActionCfg"):
        _build_term_classes()
        return globals()[name]
    raise AttributeError(name)


__all__ = ["FrozenPolicyError", "LowerClockTorch", "LowerPolicy", "ONNX_PATTERN", "PATHS_FLAG", "RUN_RECORD", "RUN_SCHEMA", "SCHEMA",
           "UpperShaper", "bind", "bound_path", "export_onnx", "file_sha256", "lower_command", "lower_gait_clock", "lower_gait_command", "lower_last_action",
           "lower_onnx", "measured", "onnx_name", "parse_paths", "provenance", "sample_smoothing", "task_mode",
           "to_command_units", "write_record"]
