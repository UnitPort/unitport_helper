# -*- coding: utf-8 -*-
"""DispatchBundle model + materialization (contract C4 / design §8, LH-P4).

A DispatchBundle is what the cloud sends via ``receive-bundle``. It is the
complete, executable payload the compile chain produced
(``export_chain_design.md`` §6): env-cfg source + TrainingSpec + asset URI
list + provenance + run_id. Large asset bodies never ride inside it — they are
referenced by D2 URIs (``github://`` / ``helper://`` / ``storage://``) and
resolved locally at materialize time.

Wire shape (payload of the ``receive-bundle`` frame)::

    {
      "run_id":   "r-abc123",
      "backend":  "isaac_lab",   # the ONLY backend (fixed pipeline, 2026-08-11)
      "provenance": { "owner_uid": "<uuid>", "canvas_project": "...", "signed_at": "..." },
      "env_cfg":  { "file_name": "unitport_env_cfg.py", "source": "<python source>" },
                  # the config artifact — an env-cfg is an IsaacLab artifact
      "webcanvas": { ... },       # raw doc, compiled locally (dev/offline only)
      "spec":     { "algorithm": "PPO"|"AMP_PPO", "max_iterations": 100, "seed": 1,
                    "robot_sku": "...", "robot_family": "...",
                    "resume_checkpoint": null | "helper://.../model_X.pt",
                        # SUPERSEDED (W1-3) by spec.launch.resume =
                        # {ref, load_mode}, which the cloud compile mints.
                        # Nothing writes this field today. A bundle carrying
                        # it is still REFUSED loudly on the remote path
                        # (runner._build_remote) rather than ignored — a
                        # superseded field left undocumented is how the next
                        # reader concludes the guard reading it is dead.
                    "warm_start_actor": false },
      "assets":   [ { "uri": "helper://<registered-path>", "dest": "assets/go2.xml" }, ... ]
    }

``isaac_lab`` is the only backend. The retired ``sb3_mujoco`` backend is
REFUSED LOUDLY, never silently converted (D-P6): an SB3 bundle carries a
TrainingSpec that has no IsaacLab equivalent, so running it as IsaacLab would
be a different experiment wearing the user's run id. The same refusal covers a
raw ``webcanvas`` doc that declares the retired backend, and a doc whose
``backend`` simply disagrees with the bundle's is still rejected loud.

``materialize`` verifies provenance (own-canvas), lays out the run dir, writes
the config artifact + spec + metadata, and resolves ``helper://`` assets against
the registered roots. It does NOT launch training (that is ``runner.start``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

from . import config as _config
from . import security
from .errors import VerbError

VALID_BACKENDS = frozenset({"isaac_lab"})

# Retired backends are tracked SEPARATELY from "unknown" on purpose. A bundle
# built before the fixed pipeline names a backend that genuinely used to work,
# and "unknown backend 'sb3_mujoco'" would send its owner hunting for a corrupt
# payload or an out-of-date helper. Naming the retirement is the difference
# between an error a user can act on and one that wastes their afternoon.
RETIRED_BACKENDS = frozenset({"sb3_mujoco"})


def retired_backend_error(backend: str, what: str = "bundle") -> str:
    """The one wording every retired-backend refusal uses (D-P6: refuse loudly,
    never silently convert). Mirrors the cloud compiler's message
    (``app/compile/__init__.py``) so a user who hits both halves reads one story."""
    return (
        f"this {what} was built for the retired SB3/MuJoCo backend ({backend!r}). "
        "IsaacLab is the only backend UnitPort trains on since the fixed pipeline "
        "(2026-08-11), and an SB3 configuration has no IsaacLab equivalent — it is "
        "refused, never converted. Re-create the project on IsaacLab and dispatch "
        "a fresh run."
    )


class MaterializedRun:
    """Result of materializing a bundle — everything ``runner`` needs."""

    def __init__(self, run_id: str, backend: str, run_dir: Path, config_file: Path, spec: Dict[str, Any]):
        self.run_id = run_id
        self.backend = backend
        self.run_dir = run_dir
        # the compiled config artifact: the IsaacLab env-cfg .py
        self.config_file = config_file
        self.spec = spec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "backend": self.backend,
            "run_dir": str(self.run_dir),
            "config_file": str(self.config_file),
            "spec": self.spec,
        }


def _require(bundle: Dict[str, Any], key: str) -> Any:
    if key not in bundle or bundle[key] in (None, ""):
        raise VerbError(f"bundle missing required field: {key!r}")
    return bundle[key]


def run_root(cfg: Dict[str, Any], backend: str, run_id: str) -> Path:
    ws = Path((cfg.get("workspace", {}) or {}).get("dir") or (_config.config_dir() / "workspace")).expanduser()
    return ws / "training" / "runs" / backend / run_id


def _local_compile_opted_in(cfg: Dict[str, Any]) -> bool:
    """Whether local direct-compile is explicitly enabled (default OFF).

    Shipped users consume the cloud-precompiled ``env_cfg.source``; compiling a
    raw webcanvas here would import the web ``backend/`` tree from the user's
    machine (the B10 red line). This escape hatch is for a developer running
    offline against a checked-out repo — never the normal path.
    """
    if str(os.environ.get("UNITPORT_DEV_LOCAL_COMPILE", "")).lower() in ("1", "true", "yes", "on"):
        return True
    return bool((cfg.get("compile", {}) or {}).get("allow_local"))


# Both become path components: run_root(..., run_id) and run_dir / file_name.
# A plain name only — `..`, a separator or an absolute path would place the
# bundle's source anywhere on this disk (audit SEC-06).
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_FILE_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\.py")


def precheck(bundle: Dict[str, Any], paired_uid: str) -> Dict[str, Any]:
    """Everything that can refuse a bundle without touching the disk, run BEFORE
    the user is asked to allow it (a bundle that cannot run is not worth a
    question). Returns the fields the question and ``materialize`` use."""
    run_id = str(_require(bundle, "run_id"))
    if not _RUN_ID_RE.fullmatch(run_id):
        raise VerbError(f"bundle run_id {run_id[:80]!r} is not a plain name")
    backend = str(_require(bundle, "backend"))
    if backend in RETIRED_BACKENDS:
        raise VerbError(retired_backend_error(backend))
    if backend not in VALID_BACKENDS:
        raise VerbError(f"unknown backend {backend!r} (allowed: {sorted(VALID_BACKENDS)})")

    provenance = bundle.get("provenance") or {}
    security.assert_own_canvas(str(provenance.get("owner_uid") or ""), paired_uid)

    env_cfg = bundle.get("env_cfg") or {}
    file_name = env_cfg.get("file_name") or "unitport_env_cfg.py"
    if not isinstance(file_name, str) or not _FILE_NAME_RE.fullmatch(file_name):
        raise VerbError(f"bundle env_cfg.file_name {str(file_name)[:80]!r} is not a plain .py file name")
    return {"run_id": run_id, "backend": backend, "provenance": provenance, "file_name": file_name}


def materialize(bundle: Dict[str, Any], paired_uid: str, cfg: Dict[str, Any] | None = None) -> MaterializedRun:
    """Verify + lay down a bundle on disk. Fail loud on anything malformed or
    provenance/asset-boundary violations (C11 §7)."""
    cfg = cfg if cfg is not None else _config.load_config()

    checked = precheck(bundle, paired_uid)
    run_id, backend = checked["run_id"], checked["backend"]
    provenance, file_name = checked["provenance"], checked["file_name"]

    env_cfg = bundle.get("env_cfg") or {}
    source = env_cfg.get("source")

    spec = dict(bundle.get("spec") or {})

    run_dir = run_root(cfg, backend, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stash the raw webcanvas so the S1 policy finalizer can rebuild the
    # TrainingSpec later even on the cloud-precompiled path (compileshim also
    # writes canvas.v1.json directly on the local-compile path).
    _webdoc = bundle.get("webcanvas")
    if isinstance(_webdoc, dict) and _webdoc:
        try:
            (run_dir / "webcanvas.json").write_text(
                json.dumps(_webdoc, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001 - best-effort provenance stash
            pass

    # EXPORT PREREQUISITES (2026-08-10 incident). These are compile outputs,
    # not run inputs: training never touches them, the policy export cannot
    # happen without them. On the local-compile path compileshim drops them in
    # the run dir itself; on the cloud-precompiled path they ride in the bundle
    # and land here. NOT best-effort — a run that trains for two hours and then
    # cannot be exported is the failure mode this replaces, so a write error is
    # raised now rather than discovered at the end.
    #
    # `training_spec` is the third of them and the newest: the training machine
    # cannot rebuild a TrainingSpec for itself (it ships `from_dict`, not the
    # compiler), so the cloud sends the dict. A bundle can still arrive without
    # it — the page deploys on push while the compile Worker is a manual deploy,
    # so for a window the page is newer than the service — and that is NOT a
    # materialize-time refusal, for the same reason the other two are not: the
    # run is still worth producing and the checkpoint still worth having. The
    # refusal belongs at finalize time, where the artifact is actually needed
    # and the message can be acted on.
    for _key, _name in (
        ("canvas_v1", "canvas.v1.json"),
        ("deploy_meta", "deploy_meta.json"),
        ("training_spec", "training_spec.json"),
    ):
        _val = bundle.get(_key)
        if isinstance(_val, dict) and _val:
            try:
                (run_dir / _name).write_text(json.dumps(_val, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                raise VerbError(f"could not write {_name} into the run dir: {exc}") from exc

    # Two supply routes for the config artifact (design §8):
    #   * precompiled — the cloud ran the compile chain (env_cfg.source above).
    #   * raw webcanvas — ``Run -> Local`` dispatched the canvas doc itself; we
    #     compile it HERE via the local bridge (compileshim). Fail loud if neither.
    if not source:
        webdoc = bundle.get("webcanvas")
        if not webdoc:
            raise VerbError(
                "bundle has no config artifact: needs env_cfg.source, or a raw "
                "webcanvas doc to compile (§8)"
            )
        wd_backend = webdoc.get("backend") if isinstance(webdoc, dict) else None
        if wd_backend in RETIRED_BACKENDS:
            raise VerbError(retired_backend_error(str(wd_backend), what="canvas doc"))
        if wd_backend != backend:
            raise VerbError(
                f"webcanvas.backend={wd_backend!r} is not {backend!r} — refusing to "
                "compile a doc that does not declare this bundle's backend "
                "(backend isolation red line)"
            )
        # DEV/OFFLINE ONLY (B10 red line — export_chain_design.md §6.7): local
        # direct-compile imports the web `backend/` tree from THIS machine, which a
        # shipped user does not have. The shipped path carries a cloud-precompiled
        # env_cfg.source (canvas → POST /api/export/env-cfg → bundle). A bundle that
        # arrives without one means the cloud precompile did not run — refuse to
        # compile it here unless a developer has explicitly opted in.
        if not _local_compile_opted_in(cfg):
            raise VerbError(
                "bundle carries no precompiled env_cfg.source — the cloud compile "
                "(POST /api/export/env-cfg) must run before dispatch. The helper does "
                "NOT compile canvases locally (that would need the web backend tree on "
                "this machine). [dev/offline only: export UNITPORT_DEV_LOCAL_COMPILE=1 "
                "or set compile.allow_local, then `unitport config compile-backend <...>`]"
            )
        from . import compileshim

        source = compileshim.compile_webcanvas(webdoc, out_dir=run_dir, cfg=cfg, file_name=file_name)

    config_file = run_dir / file_name
    config_file.write_text(source, encoding="utf-8")
    (run_dir / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    assets_resolved = _resolve_assets(bundle.get("assets") or [], run_dir, cfg)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "backend": backend,
                "owner_uid": paired_uid,
                # persisted so sync-runs can filter/reattach per canvas project
                "canvas_project": provenance.get("canvas_project") or None,
                "config_file": str(config_file),
                "assets": assets_resolved,
                "materialized_at": _config.now_iso(),
                "status": "materialized",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return MaterializedRun(run_id, backend, run_dir, config_file, spec)


def adopt_run(cfg: Dict[str, Any], paired_uid: str, run_id: str) -> MaterializedRun:
    """Re-adopt a run previously materialized on THIS machine (daemon since
    restarted, so ``ctx.runs`` lost the handle). Rebuilds a ``MaterializedRun``
    from the persisted ``run.json`` + ``spec.json``. Owner-gated like every
    other run access; fail-loud when the run never lived here — sim review
    must target a real training run, never invent one."""
    ws = Path((cfg.get("workspace", {}) or {}).get("dir") or (_config.config_dir() / "workspace")).expanduser()
    base = ws / "training" / "runs"
    if base.exists():
        # iterate rather than glob(run_id) — run ids are caller-supplied text
        for rj in base.glob("*/*/run.json"):
            if rj.parent.name != run_id:
                continue
            try:
                data = json.loads(rj.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001 - corrupt run.json = fail loud, not skip
                raise VerbError(f"run {run_id!r} exists but its run.json is unreadable: {exc}") from exc
            security.assert_own_canvas(str(data.get("owner_uid") or ""), paired_uid)
            backend = str(data.get("backend") or rj.parent.parent.name)
            config_file = Path(data.get("config_file") or (rj.parent / "unitport_env_cfg.py"))
            spec: Dict[str, Any] = {}
            sj = rj.parent / "spec.json"
            if sj.exists():
                try:
                    spec = json.loads(sj.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 - spec is advisory (bundle_name etc.)
                    spec = {}
            return MaterializedRun(run_id, backend, rj.parent, config_file, spec)
    raise VerbError(
        f"run {run_id!r} not found on this machine — local sim review targets a "
        "training run that lives here (train on this machine first, or pick a "
        "bundle whose source run did)"
    )


def _resolve_assets(assets: List[Dict[str, Any]], run_dir: Path, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Resolve each asset URI. ``helper://`` stays referenced by default (copied
    into the run dir only if a ``dest`` is given). ``github://`` / ``storage://``
    are declared-but-not-yet-fetched here (LH-P4 tail / needs network+storage);
    they fail loud rather than silently skip."""
    roots = (cfg.get("resource", {}) or {}).get("roots", []) or []
    out: List[Dict[str, Any]] = []
    for a in assets:
        uri = a.get("uri") or ""
        if uri.startswith("helper://"):
            src = security.resolve_helper_uri(uri, roots)
            entry = {"uri": uri, "resolved": str(src)}
            dest = a.get("dest")
            if dest:
                dst = (run_dir / dest).resolve()
                # dest must stay inside the run dir (no escape).
                if run_dir.resolve() not in dst.parents and dst != run_dir.resolve():
                    from .errors import SecurityError

                    raise SecurityError(f"asset dest escapes run dir: {dest!r}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                entry["copied_to"] = str(dst)
            out.append(entry)
        elif uri.startswith(("github://", "storage://")):
            raise VerbError(f"asset scheme not yet materialized in this build: {uri!r} (LH-P4 tail)")
        else:
            raise VerbError(f"unknown asset URI scheme: {uri!r}")
    return out
