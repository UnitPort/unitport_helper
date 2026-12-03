# -*- coding: utf-8 -*-
"""Resolve a checkpoint reference to a .pt file ON THIS MACHINE (W1-3 / LH-D9).

The cloud compile owns the GRAMMAR of a checkpoint reference; this module owns
EXISTENCE, because this is the machine that holds the file. The compile runs in a
throwaway container that has never seen this disk, so it cannot answer the
question at all — see `knowledges/local_helper_design.md` §15.17.

WHY THIS IS NOT `security.resolve_helper_uri`, and this is the single most
likely thing to get wrong in the whole item. That resolver raises outright when
no `resource.roots` is declared:

    raise SecurityError("no resource_roots declared — cannot resolve helper://")

while `results.build_checkpoint_manifest` emits `helper://<abs>` pointing UNDER
`<workspace>/training/runs`, which is NOT a registered root by default. So
reusing it alone would refuse every checkpoint the helper itself produced — the
feature dead on its first real use, with a test that looks like a security pass.
The containment set here is therefore the registered roots UNION the workspace
run tree, and nothing wider.

Never returns a path that does not exist: a reference the user can select must
either resolve to a real file or be refused with a reason naming the fix.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import config as _config
from . import results as _results
from .errors import RunError, SecurityError

# A checkpoint a Bundles LIBRARY entry carries: its own `body_refs[].uri`. The
# same shape `backend/app/compile/base_asset.py` (`_CKPT_OBJECT_RE`) and billing's
# read grant (`RUN_INPUT_CHECKPOINT`) accept, so all three agree on which refs
# can be fetched. This daemon has no Supabase session, so it never reads one by
# itself: the page signs `resume.object` at dispatch and `stage_library` below
# downloads that URL.
_LIBRARY_RE = re.compile(
    r"^storage://user-data/[^/]+/web/resource/bundles/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\.pt$")

# Mirrors the compile's and the platform node's ceiling (checkpoint_stage.py).
MAX_CKPT_BYTES = 512_000_000

# RunError, not VerbError: those two are SIBLINGS under UnitportError, not
# related by inheritance (measured). This resolver is called from
# `runner._launch_args`, which raises RunError everywhere else, so raising
# RunError here means one `except RunError` on the run path catches a checkpoint
# that cannot be resolved. SecurityError stays a distinct category for
# containment, matching security.py.


def _workspace(cfg: Dict[str, Any]) -> Path:
    # The same one-liner bundle.py uses twice. A seventh inline copy is
    # deliberate: folding all of them into `config.workspace_dir(cfg)` is a
    # separate refactor with its own test surface, and doing it here would put an
    # unrelated behaviour change inside a checkpoint fix.
    return Path((cfg.get("workspace", {}) or {}).get("dir")
                or (_config.config_dir() / "workspace")).expanduser()


def _roots(cfg: Dict[str, Any], ws: Path) -> list:
    """Registered resource roots UNION the workspace run tree."""
    out = []
    for r in ((cfg.get("resource", {}) or {}).get("roots") or []):
        try:
            out.append(Path(r).expanduser().resolve())
        except OSError:
            continue
    try:
        out.append((ws / "training" / "runs").resolve())
    except OSError:
        pass
    return out


def _contained(target: Path, roots: list) -> bool:
    for root in roots:
        try:
            target.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def resolve(ref: str, *, cfg: Dict[str, Any], backend: str) -> Path:
    """A checkpoint reference → the .pt to load. Raises rather than guessing."""
    raw = str(ref or "").strip()
    if not raw:
        raise RunError("no checkpoint reference was supplied")

    if raw.startswith("storage://"):
        # A library checkpoint never reaches this resolver on the shipped path:
        # the compile gives it an `object`, the page signs it, and the runner
        # calls `stage_library` instead. Arriving here means neither happened.
        if is_library(raw):
            raise RunError(
                "this checkpoint is in your library (%s) but the run arrived "
                "without a download link for it. Reload the page and press Run "
                "again." % raw)
        # A library entry with no uploaded body records no .pt location.
        raise RunError(
            "this checkpoint reference points at a library entry that records no "
            ".pt file (%s), so no machine can find it. Pick a bundle from "
            "Resource › Bundles that carries its checkpoint file." % raw)

    ws = _workspace(cfg)
    body = raw
    for prefix in ("helper://", "run:", "export:"):
        if body.startswith(prefix):
            body = body[len(prefix):]
            break
    else:
        raise RunError(
            "not a recognised checkpoint reference: %r (expected helper://, "
            "run: or export:)" % raw)
    body = body.strip()
    if not body:
        raise RunError("empty checkpoint reference: %r" % raw)

    if raw.startswith("run:") and ("/" not in body and "\\" not in body):
        # `run:<id>` — a RUN, not a file. Key on <backend>/<id> and NEVER */*:
        # two runs can share an id across backends, and a first-hit scan would
        # then resolve the wrong one. Both id dialects are opaque directory
        # names here (desktop `canvas__20260612T185953Z__e7e8ce`, web
        # `run-<ms>-<rand>`).
        run_dir = ws / "training" / "runs" / str(backend or "") / body
        if not run_dir.is_dir():
            raise RunError(
                "no run directory for %r on this machine (looked in %s). Run "
                "this canvas once here, or pick a checkpoint from "
                "Resource › Bundles." % (body, run_dir.as_posix()))
        found = _results.latest_checkpoint(run_dir)
        if found is None:
            raise RunError(
                "run %r has no checkpoint files (no model_*.pt under %s)"
                % (body, run_dir.as_posix()))
        target = found
    else:
        target = Path(body).expanduser()

    # Canonicalise BEFORE containment, so a symlink or `..` cannot escape.
    try:
        target = target.resolve()
    except OSError as exc:
        raise RunError("could not resolve %r: %s" % (raw, exc)) from exc

    roots = _roots(cfg, ws)
    if not _contained(target, roots):
        raise SecurityError(
            "the checkpoint %s is outside this machine's workspace run tree and "
            "every registered resource root. Add its folder with "
            "`unitport config add-root <dir>`, or pick a checkpoint this "
            "machine produced." % target.as_posix())

    if target.suffix.lower() in (".onnx", ".ts", ".pt2"):
        # The launcher says why: a deployment artifact carries no optimizer
        # state, so training cannot continue from it.
        raise RunError(
            "%s is a deployment artifact, not a training checkpoint — it "
            "carries no optimizer state, so training cannot resume from it. "
            "Pick a model_*.pt file." % target.name)

    if not target.is_file():
        raise RunError(
            "the checkpoint file does not exist on this machine: %s"
            % target.as_posix())

    return target


def is_library(ref: str) -> bool:
    """Whether ``ref`` names a ``.pt`` a library bundle carries."""
    return bool(_LIBRARY_RE.match(str(ref or "").strip()))


def stage_library(resume: Dict[str, Any], *, run_dir: Path,
                  note: Callable[[str], None] = lambda _m: None) -> Path:
    """Download + verify a library checkpoint into ``<run_dir>/_ckpt``.

    `_ckpt` is run SCRATCH (`lanes.TRANSIENT_DIRS`): every checkpoint scanner
    excludes it, so the seed is never read as this run's own output, and the
    runner deletes it once the run is over. On the SSH lane the run-dir upload
    carries it to the same place on the server, so there is one transfer.

    The digest is MANDATORY: the compile measured the object, and a bundle is
    overwritten in place by a later export under the same name, so the bytes
    downloaded now need not be the ones the run was compiled against.
    """
    from . import lanes
    from .motions import SUMS_FILE, _download
    from .robot_usd import _digest, _safe_name

    url = str((resume or {}).get("url") or "").strip()
    if not url:
        raise RunError(
            "this run resumes from a checkpoint in your library, but it arrived "
            "without a download link. Reload the page and press Run again.")
    want = str((resume or {}).get("sha256") or "").strip().lower()
    if not want:
        raise RunError(
            "the checkpoint arrived without a checksum, so this machine cannot "
            "confirm it is the file the run was compiled against. Refusing to start.")
    name = _safe_name((resume or {}).get("name") or "checkpoint.pt")
    dest_root = Path(run_dir) / lanes.CKPT_DIR
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root / name
    if final.exists() and _digest(final)[0] == want:
        note("[helper] resume checkpoint already staged and verified.")
        return final
    staged = dest_root / (name + ".part")
    _download(url, staged, uri="checkpoint://" + name, note=note)
    got, size = _digest(staged)
    if size <= 0 or size > MAX_CKPT_BYTES or got != want:
        staged.unlink(missing_ok=True)
        if size <= 0:
            raise RunError("the resume checkpoint downloaded as an EMPTY file.")
        if size > MAX_CKPT_BYTES:
            raise RunError("the resume checkpoint is %.0f MB, over the %.0f MB limit."
                           % (size / 1e6, MAX_CKPT_BYTES / 1e6))
        raise RunError(
            "the resume checkpoint does not match the file this run was compiled "
            "against (expected %s, got %s). Its bundle was probably re-exported "
            "since — pick the checkpoint again and press Run." % (want[:12], got[:12]))
    staged.replace(final)
    (dest_root / SUMS_FILE).write_text("%s  %s\n" % (want, name), encoding="utf-8")
    note("[helper] resume checkpoint staged and verified (%.1f MB)." % (size / 1e6))
    return final


__all__ = ["resolve", "is_library", "stage_library"]
