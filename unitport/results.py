# -*- coding: utf-8 -*-
"""Training results → Bundles checkpoint manifest (push-results, LH-P6).

After a run finishes, the helper locates the produced ``model_*.pt`` and
registers it as a **Bundles** item (checkpoint sub-type) using the Resource §2
envelope (`resource_design.md` §2 / §7.1). Default is a ``helper://`` reference
(body stays on the host); uploading the body is an explicit opt-in that consumes
paid storage (design §6/§9) — not done here.

This feeds the canvas Checkpoint node's Bundles picker (resume / warm-start).
"""

from __future__ import annotations

import hashlib
import re
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as _config
from .errors import RunError

_MODEL_RE = re.compile(r"model_(\d+)\.pt$", re.IGNORECASE)


def find_checkpoints(run_dir: Path) -> List[Path]:
    """All ``model_<N>.pt`` under the run dir (RSL-RL writes into a timestamped
    sub-run dir), sorted by iteration number ascending.

    RUN SCRATCH IS EXCLUDED. This is the single chokepoint behind
    `latest_checkpoint` -> `collect_results` -> `_finish`'s success/failure
    verdict, and behind `startpoint.resolve`'s `run:` arm. A seed checkpoint that
    reached the run dir would make a run that produced nothing report a policy —
    so even though the SSH lane now stages the seed remotely and never locally,
    the exclusion lives here as well, where a future change back to a local copy
    cannot quietly re-open it."""
    from .lanes import TRANSIENT_DIRS
    found = [(int(m.group(1)), p) for p in run_dir.rglob("*.pt")
             if not (set(p.relative_to(run_dir).parts) & set(TRANSIENT_DIRS))
             and (m := _MODEL_RE.search(p.name))]
    found.sort(key=lambda t: t[0])
    return [p for _, p in found]


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    cks = find_checkpoints(run_dir)
    return cks[-1] if cks else None


def _sha256(path: Path, limit_mb: int = 512) -> str:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            size += len(chunk)
            if size > limit_mb * 1024 * 1024:  # guard: don't hash absurdly large files fully
                h.update(b"__truncated__")
                break
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def build_checkpoint_manifest(
    run_id: str,
    checkpoint: Path,
    *,
    spec: Optional[Dict[str, Any]] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a Bundles-block checkpoint item (Resource §2 envelope)."""
    spec = spec or {}
    sku = secrets.token_hex(6)  # 12-hex SKU identity (never kp/kd; PD-free here)
    ref = f"helper://{checkpoint.resolve().as_posix()}"
    return {
        "schema": "unitport.resource/bundles@1",
        "id": sku,
        "block": "bundles",
        "name": name or f"{run_id} checkpoint",
        "version": 1,
        "provenance": {
            "source": "helper",
            "origin_uri": checkpoint.resolve().as_posix(),
            "created_at": _config.now_iso(),
        },
        "body_refs": [{"uri": ref, "kind": "checkpoint", "checksum": _sha256(checkpoint)}],
        "checksum": None,
        "thumbnail": None,
        "tags": ["checkpoint", spec.get("robot_family", "")] if spec.get("robot_family") else ["checkpoint"],
        "compat": {
            "backend": spec.get("backend"),
            "robot_sku": spec.get("robot_sku"),
            "robot_family": spec.get("robot_family"),
        },
        "payload": {
            "bundle_kind": "checkpoint",
            "run_id": run_id,
            "checkpoint_ref": ref,
            "iteration": _iter_of(checkpoint),
            "ir_mapped": False,
            "pd": False,  # (ωn,ζ) not applicable to a produced checkpoint
        },
    }


def _iter_of(checkpoint: Path) -> Optional[int]:
    m = _MODEL_RE.search(checkpoint.name)
    return int(m.group(1)) if m else None


def list_runs(
    cfg: Dict[str, Any],
    paired_uid: str,
    project: Optional[str] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """Scan `<workspace>/training/runs/<backend>/<run_id>/run.json` for the
    sync-runs verb (design §9 运行托管). Only runs owned by the paired account
    are returned (defense in depth — the link is same-account already); with a
    `project` filter, runs from other canvas projects are excluded (per-project
    isolation, no cross-pollution)."""
    import json

    from . import config as _config

    ws = Path((cfg.get("workspace", {}) or {}).get("dir") or (_config.config_dir() / "workspace")).expanduser()
    base = ws / "training" / "runs"
    if not base.exists():
        return []
    runs: List[Dict[str, Any]] = []
    for rj in base.glob("*/*/run.json"):
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a corrupt run.json must not break listing
            continue
        owner = data.get("owner_uid") or ""
        if not paired_uid or (owner and owner != paired_uid):
            continue
        if project and data.get("canvas_project") != project:
            continue
        entry = {
            "run_id": data.get("run_id") or rj.parent.name,
            "backend": data.get("backend"),
            "status": data.get("status"),
            "canvas_project": data.get("canvas_project"),
            "materialized_at": data.get("materialized_at"),
            "started_at": data.get("started_at"),
            "finished_at": data.get("finished_at"),
            "returncode": data.get("returncode"),
            "iteration": data.get("iteration"),
            "total": data.get("total"),
            "checkpoint": data.get("checkpoint"),
            "run_dir": str(rj.parent),
            # Remote-run bookkeeping (§15.10): a detached remote run outlives the
            # helper, so these are what lets a restarted daemon re-adopt it
            # instead of reporting a live training as "stale".
            "remote": bool(data.get("remote")),
            "remote_host": data.get("remote_host"),
            "remote_target_id": data.get("remote_target_id"),
            "remote_run_dir": data.get("remote_run_dir"),
            "remote_pid": data.get("remote_pid"),
            "remote_shape": data.get("remote_shape"),
        }
        res = rj.parent / "results.json"
        if res.exists():
            try:
                entry["results"] = json.loads(res.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                entry["results"] = None
        # S1: the exported policy bundle (onnx + DeployContract), if finalize ran.
        pol = rj.parent / "policy_results.json"
        if pol.exists():
            try:
                entry["policy_results"] = json.loads(pol.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                entry["policy_results"] = None
        runs.append(entry)
    runs.sort(key=lambda r: r.get("started_at") or r.get("materialized_at") or "", reverse=True)
    return runs[: max(1, int(limit))]


def read_metrics_tail(run_dir: Path, n: int = 1200) -> List[Dict[str, Any]]:
    """Last ``n`` structured telemetry events from ``metrics.jsonl`` (written by
    the Runner pump). Bounded read: at most the trailing 2 MiB of the file —
    the reply must fit the relay's WebSocket frame limit."""
    import json

    p = Path(run_dir) / "metrics.jsonl"
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            if size > 2 * 1024 * 1024:
                fh.seek(-2 * 1024 * 1024, 2)
                fh.readline()  # drop the (likely partial) first line
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    events: List[Dict[str, Any]] = []
    for line in raw.splitlines()[-max(1, int(n)):]:
        try:
            events.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return events


def read_log_tail(run_dir: Path, max_bytes: int = 262144) -> str:
    """Trailing ``max_bytes`` of ``train.log`` (written by the Runner pump) so a
    reconnected page can restore the full run log, not just the chart series."""
    p = Path(run_dir) / "train.log"
    if not p.exists():
        return ""
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            if size > max_bytes:
                fh.seek(-max_bytes, 2)
                fh.readline()  # drop the (likely partial) first line
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def collect_results(run_id: str, run_dir: Path, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Assemble the push-results payload for a completed run. Fail loud if no
    checkpoint was produced (never report a phantom success)."""
    ckpt = latest_checkpoint(run_dir)
    if ckpt is None:
        raise RunError(f"run {run_id} produced no model_*.pt under {run_dir} — nothing to register")
    # Honor the user's Export bundle name (dispatched in spec) — a checkpoint
    # from a named export must NOT fall back to the raw run id.
    name = None
    if spec:
        bn = spec.get("bundle_name")
        if bn and bn != "<NEW>":
            name = str(bn)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "manifest": build_checkpoint_manifest(run_id, ckpt, spec=spec, name=name),
    }
