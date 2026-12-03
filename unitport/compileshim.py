# -*- coding: utf-8 -*-
"""Local compile bridge: ``unitport.webcanvas/v1`` doc -> backend config artifact.

Contract (design §8): the helper normally consumes a **precompiled** artifact —
the CLOUD runs the compile chain and ships it inside the DispatchBundle
(``bundle.py`` handles that path directly). This module is the alternative for
``Run -> Local`` today, before a cloud compile service exists: the canvas
dispatches a *raw* ``webcanvas`` doc and the helper compiles it HERE.

It routes through ``app.compile.compile_config`` — the web backend's single
compile entry. That entry is IsaacLab-only since the fixed pipeline
(2026-08-11) and answers a doc with any other backend with a loud
``ValueError`` (surfaced here verbatim by ``_extract_error``):

  * ``isaac_lab``  -> generated env-cfg ``.py`` source

``compile_config`` also hydrates registry-derived blanks (init pose) and strips
Note annotations, so the artifact matches the cloud/golden-test output exactly.
That chain needs two things on this machine:

  * the web repo's ``backend/`` tree (has ``app/``, ``registers/``,
    ``unitport_sdk``, and the vendored desktop compiler under ``app/compile/_vendor``);
  * a "user config dir" holding baked robot USD data
    (``<dir>/registers/robots_custom.json``).

Both are auto-detected (config > env > derived-from-workspace > curated guess) and
fail LOUD with a fix-it command when absent — never a silent fake. On a generic
GPU box without the repo, the correct path is the cloud-precompiled bundle.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from . import config as _config
from .errors import VerbError


def _repo_backend(cfg: Dict[str, Any]) -> Optional[Path]:
    """Locate the web repo's ``backend/`` dir (the one containing ``app/compile``)."""
    c = cfg.get("compile", {}) or {}

    explicit = c.get("backend_dir")
    if explicit and (Path(explicit) / "app" / "compile").is_dir():
        return Path(explicit)

    env = os.environ.get("UNITPORT_WEB_BACKEND")
    if env and (Path(env) / "app" / "compile").is_dir():
        return Path(env)

    repo = c.get("repo_dir") or os.environ.get("UNITPORT_WEB_REPO")
    if repo and (Path(repo) / "backend" / "app" / "compile").is_dir():
        return Path(repo) / "backend"

    # No hardcoded fallback: local direct-compile is a DEV/OFFLINE opt-in
    # (bundle._local_compile_opted_in), never auto-enabled by a machine-specific
    # path baked into the shipped wheel. A developer points at their checkout via
    # `unitport config compile-backend <...>` / UNITPORT_WEB_BACKEND.
    return None


def _user_config_dir(cfg: Dict[str, Any]) -> Optional[Path]:
    """Locate the dir holding baked robot USD data (registers/robots_custom.json)."""
    c = cfg.get("compile", {}) or {}

    explicit = c.get("user_config_dir")
    if explicit and (Path(explicit) / "registers" / "robots_custom.json").exists():
        return Path(explicit)

    # Derive from the configured workspace by walking up to the dir that owns the
    # registry overlay (workspace is usually <user_config_dir>/projects/<name>).
    ws = (cfg.get("workspace", {}) or {}).get("dir")
    if ws:
        base = Path(ws)
        for cand in [base, *base.parents]:
            if (cand / "registers" / "robots_custom.json").exists():
                return cand

    env = os.environ.get("UNITPORT_USER_CONFIG_DIR")
    if env and (Path(env) / "registers" / "robots_custom.json").exists():
        return Path(env)

    # Desktop app's own bootstrap: ~/.unitport_paths.ini [Resources] user_config_dir
    # points straight at the baked-data / projects dir. Zero user config.
    ini_dir = _config.desktop_user_config_dir()
    if ini_dir and (Path(ini_dir) / "registers" / "robots_custom.json").exists():
        return Path(ini_dir)
    return None


def status(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Report whether local compile is wired (used by `status`/`up` banner).
    Cheap: does NOT subprocess-probe every python (banner must be fast) — it only
    checks the explicit compile.python or the curated desktop venv exists."""
    cfg = cfg if cfg is not None else _config.load_config()
    backend = _repo_backend(cfg)
    ucd = _user_config_dir(cfg)
    cp = (cfg.get("compile", {}) or {}).get("python")
    if cp and not Path(cp).exists():
        cp = None
    if not cp:
        # Dev/offline convenience only, and PORTABLE. Local compile is opt-in
        # (compile.allow_local) and, since A2 moved the PD derivation to the
        # cloud, the normal path never needs it — the gains arrive in
        # deploy_meta.unitport_pd_param.mujoco_pd_precomputed. The absolute
        # interpreter path that used to be hardcoded here was the
        # author's own machine, shipped inside the wheel.
        for dv in (Path(os.environ["UNITPORT_COMPILE_PYTHON"])
                   if os.environ.get("UNITPORT_COMPILE_PYTHON") else None,
                   Path.home() / "UnitPort" / ".venv311" / "Scripts" / "python.exe"):
            if dv is not None and dv.exists():
                cp = str(dv)
                break
    return {
        "available": bool(backend and ucd and cp),
        "backend_dir": str(backend) if backend else None,
        "user_config_dir": str(ucd) if ucd else None,
        "compile_python": cp,
    }


def available(cfg: Optional[Dict[str, Any]] = None) -> bool:
    return status(cfg)["available"]


# Compile runs in a SEPARATE interpreter (subprocess) — the PD solver needs
# numpy+mujoco which the helper's own stdlib-only env lacks, and the Isaac
# venv lacks mujoco too. This script runs inside the chosen compile python.
# It calls compile_config (NOT compile_env_cfg directly): that entry hydrates
# the doc and validates its backend, so a retired-backend doc fails loud there
# instead of being quietly codegen-ed as IsaacLab.
_COMPILE_SCRIPT = (
    "import sys, json, pathlib\n"
    "backend_dir, webdoc_path, ucd, out_dir, file_name = sys.argv[1:6]\n"
    "sys.path.insert(0, backend_dir)\n"
    "from app.compile import compile_config\n"
    "with open(webdoc_path, encoding='utf-8') as fh: webdoc = json.load(fh)\n"
    "res = compile_config(webdoc, user_config_dir=ucd, out_dir=out_dir)\n"
    "out = pathlib.Path(out_dir) / file_name\n"
    "if res['kind'] == 'isaac_lab_env_cfg':\n"
    "    out.write_text(res['env_cfg_source'], encoding='utf-8')\n"
    "else:\n"
    "    raise SystemExit('unknown compile_config kind: %r' % (res.get('kind'),))\n"
    # Persist the v1 canvas next to the artifact — the S1 policy finalizer
    # rebuilds the TrainingSpec from it (finalizeshim). Best-effort: a compile
    # that omits 'canvas' must not fail the training launch.\n
    "cv = res.get('canvas')\n"
    "if cv is not None:\n"
    "    (pathlib.Path(out_dir) / 'canvas.v1.json').write_text(json.dumps(cv, ensure_ascii=False), encoding='utf-8')\n"
)


def _extract_error(text: str) -> str:
    """Pull the real exception (type + FULL, possibly multi-line message) out of a
    subprocess traceback. Compiler errors span many lines, so returning just the
    ``XxxError:`` line drops the message (that was the empty ``ValueError:`` bug)."""
    import re

    raw = (text or "").rstrip()
    if not raw:
        return "unknown compile error"
    lines = raw.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"^\w*(Error|Exception|Warning):", ln):
            start = i
    if start is not None:
        msg = "\n".join(l.rstrip() for l in lines[start:]).strip()
        return msg or lines[start].strip()
    return lines[-1].strip()


def compile_webcanvas(
    webdoc: Dict[str, Any],
    out_dir: Path,
    cfg: Optional[Dict[str, Any]] = None,
    file_name: str = "unitport_env_cfg.py",
) -> str:
    """Compile a webcanvas doc to the IsaacLab env-cfg ``.py`` source (also
    written to ``out_dir/file_name``). Runs the compile chain in a numpy+mujoco
    interpreter (subprocess) — mujoco is needed by the PD solver, not by any
    training backend. Fail-loud with an actionable message if the
    tree/data/compile-python is missing or the compile itself raises (a doc
    declaring the retired sb3_mujoco backend is refused by compile_config)."""
    import json
    import subprocess

    cfg = cfg if cfg is not None else _config.load_config()

    backend = _repo_backend(cfg)
    if backend is None:
        raise VerbError(
            "local direct-compile is a DEV/OFFLINE fallback and no web backend tree is "
            "configured. The normal path is cloud precompile (the bundle carries "
            "env_cfg.source); the helper does not compile canvases. [dev only: "
            "`unitport config compile-backend <.../UnitPort - Web/backend>` + "
            "UNITPORT_DEV_LOCAL_COMPILE=1]"
        )
    ucd = _user_config_dir(cfg)
    if ucd is None:
        raise VerbError(
            "local compile unavailable: baked robot data dir not found (needs "
            "<dir>/registers/robots_custom.json)."
        )

    from . import capabilities as _caps

    py = _caps.find_compile_python(cfg)
    if py is None:
        raise VerbError(
            "no Python with numpy+mujoco found to compile the env-cfg (the PD solver "
            "reads the MJCF via mujoco). The Isaac Lab venv usually lacks mujoco — "
            "point at the desktop app's venv or a MuJoCo env with "
            "`unitport config compile-python <python.exe>`."
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    webdoc_path = out / "_webcanvas_in.json"
    webdoc_path.write_text(json.dumps(webdoc), encoding="utf-8")

    try:
        proc = subprocess.run(
            # -E (not -I): keep user site-packages so a pip --user numpy/mujoco is found.
            # -X utf8: force UTF-8 stdio (Windows stderr is GBK; -E ignores PYTHONIOENCODING)
            # so multi-byte chars in compiler errors don't come back as U+FFFD.
            [str(py), "-X", "utf8", "-E", "-c", _COMPILE_SCRIPT, str(backend), str(webdoc_path), str(ucd), str(out), file_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VerbError(f"could not run compile python {py!r}: {exc}") from exc

    if proc.returncode != 0:
        raise VerbError(f"canvas compile failed: {_extract_error(proc.stderr or proc.stdout)}")

    out_file = out / file_name
    if not out_file.exists():
        raise VerbError(f"canvas compile produced no output (rc=0): {(proc.stderr or '')[-200:]}")
    source = out_file.read_text(encoding="utf-8")
    if not source.strip():
        raise VerbError("canvas compile produced empty output")
    return source
