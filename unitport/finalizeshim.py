# -*- coding: utf-8 -*-
"""S1 bundle finalizer bridge: trained run dir -> exported **policy bundle**.

This is the training-side finalizer (``simulation_design.md`` §S1 / ``export_chain_design.md``
stage 6). It turns a finished Isaac Lab run (``model_*.pt`` +
``params/env.yaml`` + ``params/agent.yaml``) into a deploy bundle:
``policy.onnx`` (+ optional TorchScript) + a schema-v2 ``DeployContract`` +
``manifest.yaml``.

**Vendor-by-calling, never re-implement (CLAUDE.md).** The desktop app already
does exactly this — ``application.training.isaac_lab.bundle_finalizer.
finalize_isaac_lab_bundle`` converts the ``.pt`` to ONNX *in-process* (pure
torch, no Isaac Sim / rsl_rl) and composes the manifest + DeployContract via the
MuJoCo mass-weighted PD solver. So this module runs THAT code, unchanged, in a
subprocess of an interpreter that has ``torch + onnx + onnxruntime + mujoco``
(the desktop app's own venv is the byte-identical match), with the desktop
``src`` tree on the path — the same pattern ``compileshim`` uses for the env-cfg.

The reconstructed ``TrainingSpec`` (needed for robot SKU / joint IR roles /
decimation / PD params) is built from the run's ``canvas.v1.json`` through the
desktop ``canvas_to_ir`` -> ``compile_training_spec`` chain, so the exported
numerics match what training actually used.

Fail LOUD with an actionable message when the interpreter / desktop tree / baked
data is missing — never a silent skip (the Export node's include_* switches
promise these files).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as _config
from .errors import RunError


# The script runs INSIDE the finalize interpreter (desktop venv). It bootstraps
# the desktop registry exactly like app.compile.hydrate (_bootstrap): set
# Paths.USER_CONFIG_DIR + load the robots domain + the user's USD overlay, then
# rebuild the TrainingSpec from the v1 canvas and call the real finalizer.
_FINALIZE_SCRIPT = r"""
import sys, os, json
from pathlib import Path

# ONE json argv, written to a file by the caller. Not a `-c` payload: on Windows
# the Isaac interpreter is routinely a .bat, CreateProcess runs a .bat through
# cmd.exe, and cmd re-parses a multi-line -c string containing quotes and `&`.
# A script path also yields real tracebacks instead of "<string>".
_a = json.loads(open(sys.argv[1], encoding="utf-8").read())
run_dir      = _a["run_dir"]
export_root  = _a["export_root"]
bundle_name  = _a["bundle_name"]
version      = _a["version"]
overwrite    = _a["overwrite"]
run_id       = _a["run_id"]

# The SHIPPED payload — not a desktop src tree. The payload IS the desktop
# finalize code (all four files md5-identical across the four trees), and it is
# what makes this work on a machine that only ran `pip install -U unitport`.
sys.path.insert(0, _a["payload_root"])

# 1. The TrainingSpec, rehydrated from the dict the CLOUD compiled and shipped.
#    It is NOT recompiled here and cannot be: the payload deliberately carries
#    neither `registers/` nor `application/compiler/` nor `spec_compiler` (they
#    reach PyQt6 and will not import inside Kit), so this interpreter has
#    `TrainingSpec.from_dict` and no way whatsoever to produce the dict to feed
#    it. That is exactly why the compile service ships one. No registry
#    bootstrap: the payload never reads a user_config_dir.
from application.training.training_spec import TrainingSpec
with open(_a["training_spec"], encoding="utf-8") as fh:
    spec = TrainingSpec.from_dict(json.load(fh))

# AMP bundles archive their discriminator — detect from the resolved spec.
_algo = getattr(getattr(spec, "algorithm", None), "training_mode", "") or ""
is_amp = str(_algo).upper() == "AMP_PPO"

# 3. Minimal ProjectInfo stub — finalize only needs `.path` (export sink root).
class _Proj:
    def __init__(self, p):
        self.path = Path(p)
_proj = _Proj(export_root)

from application.training.isaac_lab.bundle_finalizer import finalize_isaac_lab_bundle
res = finalize_isaac_lab_bundle(
    exported_dir=Path(run_dir),
    bundle_name=bundle_name,
    version=version,
    overwrite=bool(overwrite),
    project=_proj,
    spec=spec,
    run_id=run_id,
    is_amp=is_amp,
)

# 4. Parse manifest.yaml (this venv has yaml; the helper is stdlib-only) and
#    report the deploy-facing fields + on-disk file list back to the helper.
import yaml
bundle_dir = Path(res.bundle_path)
with open(res.manifest_path, encoding="utf-8") as fh:
    man = yaml.safe_load(fh) or {}
dc = man.get("deploy_contract") or {}
audit = dc.get("sim2sim_audit") or {}
amp_meta = man.get("amp_metadata") or {}

# 4a. Emit a compact deploy.json (browser-fetchable; the in-page MuJoCo player
#     needs the deploy contract as JSON, not YAML) BEFORE the file scan so it is
#     included in the uploaded bundle.
_act = dc.get("action") or {}
# sim2sim verdict (S4): the export-time calibration verdict lives under
# pd_derivation.calibration (pass/warn/fail). Map to the user-facing kinds the
# Resource layer uses. A shipped bundle is pass/warn (fail aborts export).
_cal = ((dc.get("pd_derivation") or {}).get("calibration") or {})
_verdict = str(_cal.get("verdict") or "").lower()
_sim2sim_kind = {"pass": "clean", "warn": "needs_ack", "fail": "chaotic"}.get(_verdict) or None
_dr = dc.get("sim2sim_dr_provenance") or {}
_sim2sim = {
    "kind": _sim2sim_kind,               # clean | needs_ack | chaotic | None
    "verdict": _verdict or None,         # pass | warn | fail
    "blocking": bool(_cal.get("blocking")),
    "calibration_skipped": bool((dc.get("sim2sim_audit") or {}).get("calibration_skipped")),
    "dr_measured": bool((_dr.get("friction_residual") or {}).get("measured_for_this_sku")),
} if (_verdict or _sim2sim_kind) else None
_deploy = {
    "robot_sku": (man.get("robot") or {}).get("sku"),
    "obs_dim": (man.get("observation_space") or {}).get("dim"),
    "action_dim": (man.get("action_space") or {}).get("dim"),
    "joint_sdk_names": dc.get("joint_sdk_names"),
    "joint_array_format": man.get("joint_array_format"),
    "default_joint_pos": dc.get("default_joint_pos"),
    "action_scale": _act.get("scale", 0.25),
    "action_offset_default": _act.get("offset_mode") == "default_joint_pos",
    "control_frequency_hz": (man.get("runtime") or {}).get("control_frequency_hz"),
    "decimation": dc.get("decimation"),
    "sim_dt": dc.get("sim_dt"),
    "mujoco_pd_gains": dc.get("mujoco_pd_gains"),
    "mujoco_pd_damping": dc.get("mujoco_pd_damping"),
    "effort_limit": dc.get("effort_limit"),
    # ── DEPLOY-FIDELITY FIELDS (2026-07-20 incident). These were dropped from
    # deploy.json while living in the contract, and their absence is what made
    # a policy that survived 1000-1500 steps in PhysX die within ~20 control
    # steps in MuJoCo ("spawns, legs snap straight, dies"). Measured on the
    # real bundle: restoring BOTH keeps it upright for the whole rollout;
    # restoring either one alone still dies. Do not drop them again.
    #
    #   velocity_limit / saturation_effort — training runs an IsaacLab
    #     ImplicitActuator whose joint speed PhysX clamps (Go2 calf 15.7 rad/s).
    #     MuJoCo has no equivalent, so without the desktop PDController's
    #     torque-speed envelope the joints ran to 94 rad/s (6x the trained
    #     ceiling) and the legs snapped out ballistically.
    "velocity_limit": dc.get("velocity_limit"),
    "saturation_effort": dc.get("saturation_effort"),
    #   init_base_pos — the training spawn height (feet OFF the ground).
    #     Playback resets to the MJCF keyframe instead (feet loaded), so the
    #     same leg extension becomes a push-off against the floor.
    "init_base_pos": dc.get("init_base_pos"),
    #   mujoco_deploy_unsupported — the desktop runtime refuses MuJoCo deploy
    #     on this flag; invisible to the web players until it is carried here.
    "mujoco_deploy_unsupported": dc.get("mujoco_deploy_unsupported"),
    #   recurrent — {rnn_type, hidden_size, num_layers, reset} for a GRU/LSTM
    #     policy, absent for a plain MLP. bundle_finalizer calls this "what
    #     makes a recurrent bundle self-contained": the exporter emits the ONNX
    #     with explicit h_in/h_out ports (obs, h_in) -> (action, h_out), shaped
    #     (num_layers, batch, hidden_size) with batch on axis 1, and the deploy
    #     stack needs these numbers to allocate and thread the hidden state.
    #     Dropping it is not a degraded replay, it is no replay at all: the
    #     player feeds one input, ORT rejects the run for a missing required
    #     input, and the step loop swallows it. Third field in this list to be
    #     dropped after velocity_limit and the per-term obs clip — the pattern,
    #     not the field, is the bug.
    "recurrent": dc.get("recurrent"),
    #   commands — the v1 CommandContract, and specifically its
    #     `reference_scale` block (CDB-27). A command is authored NORMALIZED:
    #     the canvas says 0.8, and what 0.8 MEANS in m/s is the user's declared
    #     calibration. Without this block the in-page player has no calibration
    #     at all, so its sliders invent their own range -- and "two engines
    #     resolving 0.8 to different physical targets" is `realized ==
    #     designed` failing silently, which is the exact class the invariant
    #     exists to catch. It was declined-OPEN in
    #     backend/tests/test_deploy_contract_carry.py on the argument that the
    #     player's own ranges were merely permissive; that argument stops
    #     holding the moment the number in the bundle is a fraction rather than
    #     a speed, because then the player is not being permissive, it is
    #     guessing the units.
    #
    #     Carried whole rather than reference_scale alone: channel order is
    #     load-bearing (the runtime feeds a positional [vx, vy, vyaw]), and the
    #     per-channel low/high is the trained envelope the player should clamp
    #     to. Cherry-picking one key out of a contract is the hand-picked-subset
    #     pattern this whole file is a monument to.
    "commands": dc.get("commands"),
    "sim2sim": _sim2sim,
    # Per-term `clip` and `history_length` are part of the observation
    # contract, not decoration: every IsaacLab ObsTerm here carries
    # clip=(-100,100), and `last_action` feeds the raw network output straight
    # back in. Unclipped, that feedback self-amplified 89 -> 181 -> 367 -> ...
    # -> 10050 in four control steps. Emitting scale without clip silently
    # ships a DIFFERENT observation contract than the one trained against.
    "obs_terms": [
        {"name": k, "dim": v.get("dim"), "scale": v.get("scale"),
         "clip": v.get("clip"), "history_length": v.get("history_length"),
         **{key: v[key] for key in ("source", "values", "frame", "unit", "encoding", "params") if key in v}}
        for k, v in (dc.get("observations") or {}).items()
    ],
}
# Fail loud rather than ship an obs contract the players cannot reproduce:
# a term layout whose dims do not sum to obs_dim means a term was skipped
# upstream, which shifts every later slot and zero-fills the tail.
_term_dim = sum(int(t["dim"] or 0) * int(t.get("history_length") or 1)
                for t in _deploy["obs_terms"])
if _deploy["obs_dim"] and _term_dim != int(_deploy["obs_dim"]):
    raise SystemExit(
        f"deploy.json: obs_terms sum to {_term_dim} but obs_dim is "
        f"{_deploy['obs_dim']} — the observation layout is incomplete, the "
        f"players would silently mis-slice every term after the gap.")
from application.training.policy_interface_consumer import carry_deploy
carry_deploy(dc, _deploy, man.get("policy"))
(bundle_dir / "deploy.json").write_text(json.dumps(_deploy, ensure_ascii=False), encoding="utf-8")

files = sorted(p.name for p in bundle_dir.iterdir() if p.is_file())
fields = {
    "name": man.get("name"),
    "version": man.get("version"),
    "policy_format": (man.get("policy") or {}).get("format"),
    "policy_file": (man.get("policy") or {}).get("file"),
    "obs_dim": (man.get("observation_space") or {}).get("dim"),
    "action_dim": (man.get("action_space") or {}).get("dim"),
    "action_type": (man.get("action_space") or {}).get("type"),
    "control_frequency_hz": (man.get("runtime") or {}).get("control_frequency_hz"),
    "decimation": (man.get("runtime") or {}).get("decimation"),
    "robot_sku": (man.get("robot") or {}).get("sku"),
    "joint_names": (man.get("robot") or {}).get("joint_names") or [],
    "algorithm": man.get("algorithm"),
    "inference_convention": man.get("inference_convention"),
    "joint_array_format": man.get("joint_array_format"),
    "deploy_contract_version": dc.get("schema_version"),
    "normalization": bool(man.get("normalization")),
    "sim2sim": _sim2sim_kind,   # clean | needs_ack | chaotic (from calibration verdict)
    "amp_source": amp_meta.get("source_checkpoint") if amp_meta else None,
}
print("UNITPORT_FINALIZE_JSON:" + json.dumps({
    "bundle_dir": str(bundle_dir),
    "manifest_path": str(res.manifest_path),
    "policy_path": str(res.policy_path),
    "files": files,
    "is_amp": is_amp,
    "fields": fields,
}))
"""


#: What the FINALIZE path actually needs, measured rather than assumed:
#:   torch        — the .pt -> ONNX export branch (skipped when the run already
#:                  carries a policy.onnx, but a run that does not needs it)
#:   onnxruntime  — `_validate_onnx_obs_dim` raises on it UNCONDITIONALLY
#:                  (bundle_finalizer.py), and the old probe never asked
#:   yaml         — manifest_parser imports it at module scope; the manifest
#:                  IS YAML
#: NOT mujoco: with the compile service's precomputed PD stash present the whole
#: finalize completes with mujoco/torch/isaaclab/rsl_rl blocked — measured by
#: backend/tests/test_payload_finalize_artifact.py (A8). mujoco is needed only on
#: the `_precomputed_pd_mismatch` fallthrough, where a payload-only interpreter
#: fails LOUDLY instead of shipping a wrong bundle.
_FINALIZE_PKGS = ("torch", "onnxruntime", "yaml")
#: The local MuJoCo viewer is a DIFFERENT job with a different package set:
#: sim_review.py imports mujoco and onnxruntime. Split rather than widened, so
#: neither probe can take the other's machine out of service.
_VIEWER_PKGS = ("mujoco", "onnxruntime", "numpy")


def _find_python(cfg: Dict[str, Any], need, what: str):
    """(path, reason) — reason names the MISSING package, never a bare None.

    A refusal that cannot say which package is missing is unactionable, and
    this is the one message a user ever sees when an export does not happen.
    """
    from . import capabilities as _caps

    explicit = (cfg.get("compile", {}) or {}).get("finalize_python")
    if explicit and Path(explicit).exists():
        info = _caps.probe_python(str(explicit)) or {}
        pk = info.get("packages", {}) or {}
        miss = [m for m in need if not pk.get(m)]
        if not miss:
            return _config._norm_path(str(explicit)), None
        return None, ("the configured finalize python %s is missing %s"
                      % (explicit, ", ".join(miss)))

    # The interpreter that JUST TRAINED this run is the best candidate: it is
    # the one whose package set the run already proved.
    seen = []
    isaac = ((cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}).get("python")
    cands = ([{"python": isaac}] if isaac else []) + list(_caps.discover_pythons(cfg))
    for env in cands:
        py = env.get("python")
        if not py:
            continue
        pk = env.get("packages")
        if pk is None:
            pk = (_caps.probe_python(str(py)) or {}).get("packages", {}) or {}
        miss = [m for m in need if not pk.get(m)]
        if not miss:
            return py, None
        seen.append("%s (missing %s)" % (py, ", ".join(miss)))
    if seen:
        return None, "no interpreter has %s: %s" % (" + ".join(need), "; ".join(seen[:4]))
    return None, "no python interpreter was discovered at all (need %s)" % " + ".join(need)


def find_finalize_python(cfg: Dict[str, Any]):
    """(path, reason) for an interpreter that can FINALIZE a policy bundle."""
    return _find_python(cfg, _FINALIZE_PKGS, "finalize")


def find_viewer_python(cfg: Dict[str, Any]):
    """(path, reason) for an interpreter that can run the local MuJoCo viewer."""
    return _find_python(cfg, _VIEWER_PKGS, "viewer")


def status(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Report whether policy-bundle finalize is wired (banner / doctor / caps).

    No `user_config_dir` in the predicate: the payload never reads one, so
    gating on <dir>/registers/robots_custom.json gated on a desktop artifact
    that has nothing to do with whether an export can run. Measured — the whole
    finalize completes with no user_config_dir anywhere.
    """
    cfg = cfg if cfg is not None else _config.load_config()
    from . import payload as _payload

    # local_dir() RAISES when the wheel is broken rather than returning None;
    # a status probe must report that, not propagate it into the banner.
    try:
        root = _payload.local_dir()
    except Exception as exc:  # noqa: BLE001
        root, _perr = None, str(exc)
    else:
        _perr = None
    py, reason = find_finalize_python(cfg)
    if root is None:
        reason = _perr or "the shipped finalize payload is missing from this install"
    return {
        "available": bool(root and py),
        "payload_root": str(root) if root else None,
        "finalize_python": py,
        "reason": reason,
    }


def finalize_run(
    run_dir: Path,
    *,
    bundle_name: str,
    version: str = "v1",
    overwrite: bool = True,
    cfg: Optional[Dict[str, Any]] = None,
    export_root: Optional[Path] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Finalize a trained Isaac Lab run dir into a policy bundle on disk.

    Returns the parsed report ``{bundle_dir, manifest_path, policy_path, files,
    is_amp}``. Fail-loud (RunError) on any missing prerequisite or a finalize
    error — the message is the desktop finalizer's own, surfaced verbatim.
    """
    cfg = cfg if cfg is not None else _config.load_config()
    run_dir = Path(run_dir)
    run_id = run_id or run_dir.name

    from . import payload as _payload
    from . import compileshim as _cs

    payload_root = _payload.local_dir()      # fails loud on a broken wheel
    py, why = find_finalize_python(cfg)
    if py is None:
        raise RunError(
            "no interpreter can export the policy: " + (why or "none found")
            + ". The finalize needs torch + onnxruntime + PyYAML (NOT mujoco — "
            "the PD gains arrive precomputed from the compile service). Point at "
            "one with  `unitport config finalize-python <python.exe>`."
        )

    # The two compile artifacts the finalizer needs. Both are laid down by
    # bundle.materialize from the dispatch bundle (cloud-precompiled path) or
    # written directly by compileshim (local-compile path). A run that carries
    # neither was dispatched by a compile service that did not return them —
    # say THAT, because "re-run training" is useless advice against a server
    # that will drop them again (2026-08-10).
    training_spec = run_dir / "training_spec.json"
    if not training_spec.exists():
        raise RunError(
            f"policy finalize needs {training_spec.name} (the compiled TrainingSpec) "
            "and this run does not have one. It should have arrived in the dispatch "
            "bundle as `training_spec`. This interpreter CANNOT rebuild it: the "
            "shipped payload carries TrainingSpec.from_dict and deliberately no "
            "compiler (registers / application.compiler / spec_compiler all reach "
            "PyQt6 and will not import here). An older compile service does not send "
            "it, and re-running training will not change that — the compile service "
            "has to be redeployed."
        )
    if not (run_dir / "deploy_meta.json").exists():
        # Without it the desktop finalizer cannot resolve the observation
        # layout and dies as "obs_dim/action_dim must be positive (got 0/12)",
        # which names neither the missing file nor who was supposed to send it.
        raise RunError(
            "policy finalize needs deploy_meta.json (the compiler's PD/deploy sidecar) "
            "and this run does not have one. It should have arrived in the dispatch "
            "bundle as `deploy_meta`; an older compile service does not send it and the "
            "compile service has to be redeployed."
        )

    export_root = Path(export_root) if export_root else (run_dir / "_export")
    export_root.mkdir(parents=True, exist_ok=True)

    # A script FILE plus an args FILE, never `-c`. On Windows the Isaac
    # interpreter is routinely a .bat; CreateProcess runs a .bat through
    # cmd.exe, which re-parses a multi-line -c payload containing quotes and
    # `&`. A real file also gives real tracebacks instead of "<string>".
    import tempfile
    import shutil as _shutil

    _tmp = tempfile.mkdtemp(prefix="up_finalize_")
    try:
        _script = Path(_tmp) / "finalize_bridge.py"
        _script.write_text(_FINALIZE_SCRIPT, encoding="utf-8")
        _argsf = Path(_tmp) / "args.json"
        _argsf.write_text(json.dumps({
            "payload_root": str(payload_root),
            "training_spec": str(training_spec),
            "run_dir": str(run_dir),
            "export_root": str(export_root),
            "bundle_name": str(bundle_name),
            "version": str(version),
            "overwrite": bool(overwrite),
            "run_id": str(run_id),
        }), encoding="utf-8")
        args = [str(py), "-X", "utf8", "-E", str(_script), str(_argsf)]
        try:
            proc = subprocess.run(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=900,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RunError(f"could not run finalize python {py!r}: {exc}") from exc
    finally:
        _shutil.rmtree(_tmp, ignore_errors=True)

    if proc.returncode != 0:
        raise RunError(f"policy finalize failed: {_cs._extract_error(proc.stderr or proc.stdout)}")

    report = _parse_report(proc.stdout)
    if report is None:
        raise RunError(
            f"policy finalize produced no report (rc=0): {(proc.stderr or proc.stdout or '')[-300:]}"
        )
    return report


def _parse_report(stdout: str) -> Optional[Dict[str, Any]]:
    for line in (stdout or "").splitlines():
        if line.startswith("UNITPORT_FINALIZE_JSON:"):
            try:
                return json.loads(line[len("UNITPORT_FINALIZE_JSON:"):])
            except Exception:  # noqa: BLE001
                return None
    return None


