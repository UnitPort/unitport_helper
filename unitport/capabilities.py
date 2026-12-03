# -*- coding: utf-8 -*-
"""Capability manifest (``report-capabilities`` verb, design §5).

Probes the host for training engines + GPU and emits the
``unitport.helper.capabilities@1`` payload the cloud uses to light up
`BTN:helper` and gate which backends are dispatchable (no Isaac Lab → Isaac
dispatch disabled, fail-loud rather than silent downgrade).

Probing is intentionally **fail-soft**: a missing engine/command reports
``installed: false`` (or an empty list), never raises. This is capability
*discovery*, distinct from the §7 security red line (which is fail-loud).
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

from . import lanes
from . import CAPABILITIES_SCHEMA
from . import config as _config
from . import protocol as _protocol

# A probe importing a heavy engine could hang; keep every subprocess bounded.
_PROBE_TIMEOUT = 20  # seconds
_TOOL_TIMEOUT = 10


def _run(cmd: List[str], timeout: int) -> Optional[str]:
    """Run ``cmd``, return stripped stdout or None on any failure/timeout."""
    try:
        out = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return (out.stdout or "").strip()


def _probe_import(python_exe: str, module: str, version_expr: str) -> Dict[str, Any]:
    """Probe ``module`` inside ``python_exe``; report installed + version.

    Runs an isolated one-liner (``-I``) so we don't inherit our own site-packages
    when probing a *different* interpreter. Fail-soft.
    """
    code = (
        f"import importlib,sys\n"
        f"try:\n"
        f"    m=importlib.import_module({module!r})\n"
        f"    print({version_expr})\n"
        f"except Exception:\n"
        f"    sys.exit(3)\n"
    )
    ver = _run([python_exe, "-I", "-c", code], _PROBE_TIMEOUT)
    if ver is None:
        return {"installed": False, "version": None}
    return {"installed": True, "version": ver or "unknown"}


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------
def detect_isaac_lab(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Isaac Lab lives behind its OWN interpreter (Isaac Sim's python), declared
    via ``[installs.isaac_lab].python``. We report installed by path existence;
    we do NOT import ``isaaclab`` here (it needs the Kit runtime and can hang) —
    a deep version probe is deferred to `doctor`/training launch."""
    entry = (cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}
    py = entry.get("python")
    if not py:
        return {"installed": False, "version": None, "python": None}
    from pathlib import Path

    exists = Path(py).exists()
    # IT-D11: the installed distribution's version, read WITHOUT importing isaaclab
    # (no Kit boot); its generation comes from the payload's one table.
    version = (_run([py, "-c", "import importlib.metadata as m; print(m.version('isaaclab'))"],
                    _PROBE_TIMEOUT) or None) if exists else None
    if version:
        version = version.splitlines()[-1].strip() or None
    return {
        "installed": bool(exists),
        "version": version,
        "python": _config._norm_path(py) if py else None,
        "python_exists": bool(exists),
        **isaac_lab_generation(version),
    }


def _lane_generations(cfg: Dict[str, Any], isaac_lab: Dict[str, Any]) -> Dict[str, Any]:
    local = isaac_lab.get("generation")
    remote = {str(k): v.get("isaac_lab_target")
              for k, v in ((cfg.get("remote_targets") or {}).items()) if isinstance(v, dict)
              and v.get("isaac_lab_target")}
    return {"local": local, "remote": remote}


def isaac_lab_generation(version: Optional[str]) -> Dict[str, Any]:
    """``{generation, engines, generation_reason}`` for a measured isaaclab version."""
    if not version:
        return {"generation": None, "engines": None, "generation_reason": None}
    try:
        from . import payload as _payload
        import importlib.util as _ilu

        path = _payload.local_dir() / "application" / "training" / "isaac_lab_targets.py"
        spec = _ilu.spec_from_file_location("_up_isaac_lab_targets", path)
        mod = _ilu.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        gen = mod.generation_of(version)
        return {"generation": gen, "engines": list(mod.engines(gen)), "generation_reason": None}
    except Exception as exc:  # noqa: BLE001 - an unsupported version is reported, not raised
        return {"generation": None, "engines": None, "generation_reason": str(exc)}


def discover_isaac() -> Dict[str, Optional[str]]:
    """Best-effort scan for an Isaac Sim interpreter + Isaac Lab root when the
    user hasn't declared one. Curated candidate roots + env vars only — NO deep
    filesystem walk (would be slow and surprising). Returns ``{python,
    isaac_lab_path}`` with None where nothing plausible was found. Fail-soft:
    this only *suggests* a ``unitport config`` command; nothing is auto-applied.
    """
    import os as _os
    from pathlib import Path

    home = Path.home()
    roots: List[Path] = []
    for ev in ("ISAACLAB_PATH", "ISAAC_LAB_PATH", "ISAAC_SIM_PATH", "ISAACSIM_PATH"):
        v = _os.environ.get(ev)
        if v:
            roots.append(Path(v))
    roots += [
        Path("A:/Isaac"), Path("A:/Isaac/IsaacLab"),
        Path("C:/isaacsim"), Path("C:/isaac-sim"), Path("C:/IsaacLab"),
        home / "isaacsim", home / "IsaacLab", home / "isaaclab",
    ]

    def _first_existing(cands: List[Path]) -> Optional[Path]:
        for p in cands:
            try:
                if p.exists():
                    return p
            except Exception:
                continue
        return None

    isaac_lab_path = None
    for r in roots:
        try:
            if (r / "isaaclab.bat").exists() or (r / "isaaclab.sh").exists() or (r / "source" / "isaaclab").exists():
                isaac_lab_path = r
                break
        except Exception:
            continue

    py_cands: List[Path] = [Path("A:/Isaac/venv/Scripts/python.exe")]
    for r in roots:
        py_cands += [
            r / "venv" / "Scripts" / "python.exe",
            r / "venv" / "bin" / "python",
            r / "python.bat",
            r / "python.sh",
            r / "_isaac_sim" / "python.bat",
            r / "kit" / "python.bat",
        ]
    python = _first_existing(py_cands)

    # The launcher self-injects its own tree onto sys.path (parents[4]), so
    # whichever copy is chosen also chooses the ENTIRE application/ tree the
    # training subprocess imports. Order:
    #   1. $UNITPORT_ISAAC_LAUNCHER — an explicit statement of intent, wins.
    #   2. a desktop checkout at ~/UnitPort/src — the portable developer layout.
    #   3. nothing here: the SHIPPED payload is the no-configuration default and
    #      is resolved at RUN time by runner._build_isaac, not written into the
    #      user's config. Writing a site-packages path into config would go
    #      stale the moment the venv moves or is rebuilt.
    # The hardcoded absolute launcher path that used to sit at the top of
    # this list was the author's own machine, shipped inside a wheel — the same
    # defect class W1-1 removed from finalizeshim.py.
    launcher_env = _os.environ.get("UNITPORT_ISAAC_LAUNCHER")
    launcher_cands: List[Path] = []
    if launcher_env:
        launcher_cands.append(Path(launcher_env))
    launcher_cands += [
        home / "UnitPort" / "src" / "application" / "training" / "isaac_lab" / "launcher" / "il_train_launcher.py",
    ]
    launcher = _first_existing(launcher_cands)
    # Reported so the banner can say a run is possible with no config at all.
    launcher_shipped = None
    try:
        from . import payload as _payload
        launcher_shipped = _config._norm_path(str(_payload.local_dir() / _payload.LAUNCHER_REL))
    except Exception:  # noqa: BLE001 — a broken wheel must not break discovery
        launcher_shipped = None

    # Workspace suggestion under the desktop PROJECTS_DIR (Isaac launcher gates
    # on --unitport_config living there), derived from ~/.unitport_paths.ini.
    ws_suggest = None
    ucd = _config.desktop_user_config_dir()
    if ucd:
        ws_suggest = _config._norm_path(str(Path(ucd) / "projects" / "unitport_web"))

    # Compile python: needs numpy+mujoco (the PD solver). LOCAL COMPILE IS
    # OPT-IN ONLY (compile.allow_local) and, since A2 moved the PD derivation to
    # the cloud, the normal path never needs it at all — the gains arrive in
    # deploy_meta.unitport_pd_param.mujoco_pd_precomputed. So this is a
    # dev/offline convenience, and it is probed LAST rather than first: an
    # author-machine path auto-written into a user's config is the defect this
    # pass exists to remove. $UNITPORT_COMPILE_PYTHON is the portable override.
    compile_py = None
    _cp_cands = []
    _cp_env = _os.environ.get("UNITPORT_COMPILE_PYTHON")
    if _cp_env:
        _cp_cands.append(Path(_cp_env))
    _cp_cands.append(home / "UnitPort" / ".venv311" / "Scripts" / "python.exe")
    for dv in _cp_cands:
        if dv.exists():
            info = probe_python(str(dv))
            pk = (info or {}).get("packages", {}) or {}
            if pk.get("numpy") and pk.get("mujoco"):
                compile_py = _config._norm_path(str(dv))
                break

    return {
        "python": _config._norm_path(str(python)) if python else None,
        "isaac_lab_path": _config._norm_path(str(isaac_lab_path)) if isaac_lab_path else None,
        "launcher": _config._norm_path(str(launcher)) if launcher else None,
        # The wheel's own copy. Always present on a healthy install, and what
        # runner._build_isaac uses when nothing is configured.
        "launcher_shipped": launcher_shipped,
        "workspace": ws_suggest,
        "compile_python": compile_py,
    }


def probe_python(path: str) -> Optional[Dict[str, Any]]:
    """Probe ONE interpreter (subprocess): env kind (venv/conda/global) + which of
    numpy/mujoco/torch/isaaclab it provides. Uses ``find_spec`` (never imports
    isaaclab — that can boot Kit). Fail-soft → None."""
    code = (
        "import sys,os,json\n"
        "import importlib.util as u\n"
        "try:\n import importlib.metadata as md\n"
        "except Exception:\n md=None\n"
        "def cap(m,dist=None):\n"
        " if u.find_spec(m) is None: return None\n"
        " if md is None: return 'yes'\n"
        " try: return md.version(dist or m)\n"
        " except Exception: return 'yes'\n"
        "kind='venv' if sys.prefix!=sys.base_prefix else 'global'\n"
        "if os.path.isdir(os.path.join(sys.prefix,'conda-meta')): kind='conda'\n"
        "print(json.dumps({'python':sys.executable,'version':'%d.%d.%d'%sys.version_info[:3],"
        "'kind':kind,'prefix':sys.prefix,'packages':{'numpy':cap('numpy'),'mujoco':cap('mujoco'),"
        "'torch':cap('torch'),'isaaclab':cap('isaaclab'),"
        # W1-1: the finalize path hard-requires onnxruntime
        # (_validate_onnx_obs_dim raises on it, on the unconditional path) and
        # PyYAML (manifest_parser imports yaml at module scope; the manifest IS
        # YAML). The old probe asked for neither, so "no python with
        # torch+mujoco" was both wrong and unactionable — it named a package the
        # export does not need and stayed silent about the two it does.
        "'onnxruntime':cap('onnxruntime'),'onnx':cap('onnx'),'yaml':cap('yaml','PyYAML')}}))\n"
    )
    # -E (not -I): ignore env vars like PYTHONPATH, but KEEP user site-packages —
    # pip --user installs (common for a global python) live there; -I/-s would hide
    # them and make a capable interpreter look empty.
    out = _run([path, "-X", "utf8", "-E", "-c", code], _PROBE_TIMEOUT)
    if not out:
        return None
    import json

    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return None


def discover_pythons(cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Discover candidate interpreters on this box + their capabilities so the
    helper can pick the right env PER TASK — compile needs numpy+mujoco, Isaac
    training needs isaaclab — and the GUI can show/override
    them. Candidates: declared engine pythons, the compile python, the desktop
    app venv, and python/python3 on PATH. Each entry = probe_python() output."""
    import shutil
    from pathlib import Path

    cfg = cfg if cfg is not None else _config.load_config()
    installs = cfg.get("installs", {}) or {}
    cands: List[str] = []
    for eng in ("isaac_lab", "mujoco"):
        p = (installs.get(eng, {}) or {}).get("python")
        if p:
            cands.append(p)
    cp = (cfg.get("compile", {}) or {}).get("python")
    if cp:
        cands.append(cp)
    # Dev convenience, tried LAST and portable: a desktop checkout at
    # ~/UnitPort. The absolute `A:/111/...` that used to sit here was the
    # author's own machine shipped inside a wheel.
    cands.append(str(Path.home() / "UnitPort" / ".venv311" / "Scripts" / "python.exe"))
    for name in ("python", "python3"):
        w = shutil.which(name)
        if w:
            cands.append(w)

    seen = set()
    envs: List[Dict[str, Any]] = []
    for c in cands:
        if not c:
            continue
        try:
            key = str(Path(c).resolve()).lower()
        except Exception:
            key = str(c).lower()
        if key in seen:
            continue
        seen.add(key)
        if not (Path(c).exists() or shutil.which(c)):
            continue
        info = probe_python(c)
        if info:
            envs.append(info)
    return envs


def find_compile_python(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Pick an interpreter that can COMPILE (needs numpy+mujoco for the PD solver):
    explicit ``compile.python`` > first discovered env with numpy+mujoco. None if
    nothing qualifies (the GUI then tells the user to point at one)."""
    from pathlib import Path

    cfg = cfg if cfg is not None else _config.load_config()
    explicit = (cfg.get("compile", {}) or {}).get("python")
    if explicit and Path(explicit).exists():
        return explicit
    for env in discover_pythons(cfg):
        pk = env.get("packages", {}) or {}
        if pk.get("numpy") and pk.get("mujoco"):
            return env.get("python")
    return None


def detect_mujoco(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """MuJoCo is a REVIEW/solver dependency, never a training backend (SB3/MuJoCo
    training is retired): it drives the sim2sim viewer (``start-sim``
    engine=mujoco) and the mass-weighted PD solver behind compile + finalize. It
    can run in the helper's own interpreter or a declared one — probe the
    declared interpreter if present, else ``sys.executable``."""
    py = ((cfg.get("installs", {}) or {}).get("mujoco", {}) or {}).get("python") or sys.executable
    return _probe_import(py, "mujoco", "getattr(m,'__version__','unknown')")


def detect_conda_envs() -> List[str]:
    if not shutil.which("conda"):
        return []
    out = _run(["conda", "env", "list", "--json"], _TOOL_TIMEOUT)
    if not out:
        return []
    try:
        import json

        envs = json.loads(out).get("envs", [])
    except Exception:
        return []
    names = []
    for path in envs:
        name = str(path).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if name:
            names.append(name)
    return names


# ---------------------------------------------------------------------------
# GPU (nvidia-smi)
# ---------------------------------------------------------------------------
def detect_gpu() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"nvidia_smi": []}
    cuda = _detect_cuda_version(smi)
    out = _run(
        [
            smi,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        _TOOL_TIMEOUT,
    )
    gpus: List[Dict[str, Any]] = []
    if out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            name, mem, driver = parts[0], parts[1], parts[2]
            try:
                mem_mb = int(float(mem))
            except ValueError:
                mem_mb = None
            gpus.append({"name": name, "mem_mb": mem_mb, "driver": driver, "cuda": cuda})
    return {"nvidia_smi": gpus}


def _detect_cuda_version(smi: str) -> Optional[str]:
    banner = _run([smi], _TOOL_TIMEOUT)
    if not banner:
        return None
    m = re.search(r"CUDA Version:\s*([0-9.]+)", banner)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _os_name() -> str:
    sysname = platform.system().lower()
    if sysname.startswith("win"):
        return "windows"
    if sysname == "linux":
        return "linux"
    return sysname or "unknown"


def build_manifest(cfg: Optional[Dict[str, Any]] = None, device_id: Optional[str] = None) -> Dict[str, Any]:
    """Assemble the full capability manifest payload (design §5)."""
    cfg = cfg if cfg is not None else _config.load_config()
    device_id = device_id or _config.get_or_create_device_id()
    # Helper build version rides the manifest so the canvas can flag stale
    # daemons — a pre-S3 wheel silently lacking start-sim(mujoco)/finalize/
    # sync-runs cost a whole debugging round (2026-07-19). Lazy import: the
    # package __init__ must stay import-light and cycle-free.
    try:
        from unitport import __version__ as _helper_version
    except Exception:  # pragma: no cover — version is best-effort telemetry
        _helper_version = "unknown"
    isaac_lab = detect_isaac_lab(cfg)
    return {
        "schema": CAPABILITIES_SCHEMA,
        "device_id": device_id,
        # `verbs` is CAPABILITY, not version (2026-08-16, U1 §5). Version skew
        # used to be undetectable: `helper_version` was reported and consumed by
        # nobody, so the cloud's only way to discover that a helper predates a
        # feature was to send the verb and read the refusal — which arrives
        # worded "forbidden", i.e. as a permission failure rather than "update
        # your helper". Comparing version STRINGS would work but is the wrong
        # question; what the caller needs to know is whether this daemon can do
        # the thing. An OLDER helper omits the key entirely, and absence is
        # exactly the signal: it means "this daemon predates capability
        # reporting", which is itself a skew answer.
        "verbs": sorted(_protocol.CLOUD_TO_HELPER),
        "helper": {"version": _helper_version},
        "host": {
            "os": _os_name(),
            "arch": platform.machine() or "unknown",
            "hostname": platform.node() or "unknown",
        },
        "engines": {
            "isaac_lab": isaac_lab,
            # mujoco = the local sim2sim review viewer, not a training backend
            "mujoco": detect_mujoco(cfg),
        },
        # W1-3. A CAPABILITY LIST, not a version — same doctrine as `verbs`
        # above: an older daemon omits the key entirely, and that ABSENCE is
        # the skew answer the page acts on. Named `fills` and NOT
        # `placeholders` on purpose: the cloud's `launch.placeholders` is a
        # name->literal MAP, this is a list of what this daemon can fill.
        # W1-6 adds `robot_usd`: this daemon can stage a user-generated robot
        # USD from a signed URL and point the launcher at it. Absence is the
        # skew answer, exactly as for the four before it.
        # W1-6 + the SSH lane (2026-09-02). `fills` keeps its exact meaning —
        # what THIS machine's own GPU lane can fill — because canvas.html reads
        # that flat key and treats its absence as the skew answer. `fills_by_lane`
        # is purely additive and keyed by the PAGE's target ids, so an older
        # daemon simply omits it and the page reads that absence as "this helper
        # predates per-lane reporting" rather than as a capability claim.
        #
        # Built FROM `lanes.FILLS`, not restated: the declaration and the code
        # that answers the same question (`runner._launch_args`) disagreed for
        # months precisely because they were two literals.
        "launch": {"fills": list(lanes.FILLS[lanes.LANE_LOCAL]),
                   "fills_by_lane": {k: list(v) for k, v in sorted(lanes.FILLS.items())}},
        # IT-D11: the measured Isaac Lab generation each lane trains on, so the page compiles
        # for it. `remote` is keyed by cloud target id from the last Test of that server.
        "isaac_lab_targets": _lane_generations(cfg, isaac_lab),
        # Training Flow (training_flow_design.md §5.1): this daemon orchestrates a multi-Trainer flow itself
        # (`start-flow` / `flow-action`, status `flow-status`). Absence = it cannot; the page then refuses.
        "flows": {"status": "unitport.pipeline_status@1", "lanes": sorted(lanes.FILLS),
                  "actions": ["continue", "retrain", "stop"]},
        "conda_envs": detect_conda_envs(),
        "gpu": detect_gpu(),
        "reported_at": _config.now_iso(),
    }
