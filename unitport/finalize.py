# -*- coding: utf-8 -*-
"""S1 policy-bundle registration (push-results, policy sub-type).

Runs the finalizer (``finalizeshim.finalize_run`` → the desktop
``finalize_isaac_lab_bundle`` in a torch+mujoco interpreter), then turns the
on-disk bundle into a **Bundles ``policy`` manifest** (Resource §2 envelope,
``resource_design.md`` §6) plus the small file payloads the browser uploads to
``{uid}/web/resource/bundles/<id>/`` so the policy persists in the user's space
and the in-page MuJoCo viewer (S2) can later fetch it.

The helper has no Supabase token — it cannot write cloud storage itself. So the
``push-results`` payload carries the file bytes (base64) and the browser does the
upload + registration (same trust model as the checkpoint manifest). Large files
are dropped from the inline payload and left as a ``helper://`` reference (an MLP
policy.onnx is only a few hundred KB, so it rides inline; a big terrain/asset
does not).
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as _config
from . import finalizeshim
from .errors import RunError

# Files above this size are referenced (helper://) rather than inlined base64 in
# the push-results frame (keep well under the relay's 16 MiB frame cap).
_INLINE_MAX_BYTES = 6 * 1024 * 1024


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def finalize_policy_bundle(
    run,
    *,
    cfg: Optional[Dict[str, Any]] = None,
    bundle_name: Optional[str] = None,
    version: str = "v1",
    overwrite: bool = True,
) -> Dict[str, Any]:
    """Finalize a completed run into a policy bundle and build the push-results
    payload (manifest + inline files). Fail-loud (RunError) — the Export node's
    include_* switches promise these artifacts, so a missing tool / failed export
    is surfaced, never silently skipped.

    ``run`` is a MaterializedRun (backend / run_dir / spec / run_id)."""
    cfg = cfg if cfg is not None else _config.load_config()
    if run.backend != "isaac_lab":
        # Reachable through ``bundle.adopt_run``: a run dir written by an older
        # helper still names its backend on disk. Refuse loudly rather than
        # export a bundle whose DeployContract would describe an environment
        # this policy was never trained in (D-P6: refuse, never convert).
        from .bundle import RETIRED_BACKENDS, retired_backend_error

        if run.backend in RETIRED_BACKENDS:
            raise RunError(retired_backend_error(run.backend, what="run"))
        raise RunError(
            "policy finalize is IsaacLab-only. Backend was: " + str(run.backend)
        )

    name = (bundle_name or run.spec.get("bundle_name") or "").strip()
    if not name or name == "<NEW>":
        name = f"{run.run_id}-policy"

    report = finalizeshim.finalize_run(
        Path(run.run_dir),
        bundle_name=name,
        version=version,
        overwrite=overwrite,
        cfg=cfg,
        run_id=run.run_id,
    )
    return build_policy_results(report, run_id=run.run_id, backend=run.backend, spec=run.spec)


def build_policy_results(
    report: Dict[str, Any],
    *,
    run_id: str,
    backend: str,
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose the push-results payload for a finalized policy bundle from the
    finalizeshim report."""
    spec = spec or {}
    bundle_dir = Path(report["bundle_dir"])
    fields = report.get("fields") or {}
    sku = secrets.token_hex(6)  # 12-hex Resource item id

    policy_file = fields.get("policy_file") or "policy.onnx"
    policy_path = bundle_dir / policy_file
    checksum = _sha256(policy_path) if policy_path.exists() else None

    # Collect the bundle's files: inline the small ones (browser uploads them to
    # {uid}/web/resource/bundles/<id>/), reference the rest by helper:// path.
    files: List[Dict[str, Any]] = []
    for fname in report.get("files") or []:
        fp = bundle_dir / fname
        if not fp.is_file():
            continue
        size = fp.stat().st_size
        entry: Dict[str, Any] = {"name": fname, "size": size}
        if size <= _INLINE_MAX_BYTES:
            entry["b64"] = base64.b64encode(fp.read_bytes()).decode("ascii")
        else:
            entry["ref"] = "helper://" + fp.resolve().as_posix()
        files.append(entry)

    payload: Dict[str, Any] = {
        "bundle_kind": "policy",
        "robot_sku": fields.get("robot_sku") or spec.get("robot_sku"),
        "algorithm": (fields.get("algorithm") or "").lower() or None,
        "backend": backend,
        "obs_dim": fields.get("obs_dim"),
        "action_dim": fields.get("action_dim"),
        "action_type": fields.get("action_type"),
        "control_frequency_hz": fields.get("control_frequency_hz"),
        "decimation": fields.get("decimation"),
        "policy_format": fields.get("policy_format") or "onnx",
        "deploy_contract": fields.get("deploy_contract_version"),
        "sim2sim": fields.get("sim2sim"),
        "amp_source": fields.get("amp_source"),
        "inference_convention": fields.get("inference_convention"),
        "joint_array_format": fields.get("joint_array_format"),
        "joint_sdk_names": fields.get("joint_names") or [],
        "run_id": run_id,
        "policy_file": policy_file,
    }
    manifest: Dict[str, Any] = {
        "schema": "unitport.resource/bundles@1",
        "id": sku,
        "block": "bundles",
        "name": fields.get("name") or f"{run_id} policy",
        "version": str(fields.get("version") or "v1"),
        "provenance": {
            "source": "helper",
            "origin_uri": bundle_dir.resolve().as_posix(),
            "created_at": _config.now_iso(),
        },
        "body_refs": [{"role": "policy", "uri": None, "file": policy_file, "checksum": checksum}],
        "checksum": checksum,
        "thumbnail": None,
        "tags": ["policy", (fields.get("policy_format") or "onnx")],
        "compat": {
            "backend": backend,
            "robot_sku": payload["robot_sku"],
            "action_dim": payload["action_dim"],
            "decimation": payload["decimation"],
        },
        "payload": payload,
    }
    return {
        "run_id": run_id,
        "bundle_kind": "policy",
        "bundle_dir": str(bundle_dir),
        "manifest": manifest,
        "files": files,
    }
