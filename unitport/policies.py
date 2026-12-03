# -*- coding: utf-8 -*-
"""The policies a run READS from other runs, staged before launch: one table, two families.

* ``frozen_policies`` -- a hierarchical run's lower policy (navigation_design.md §4.1 B6): the env's action term
  executes it. Pinned in ``launch.needs.frozen_policies`` (``[{key, role, resource, file, object, sha256, bytes,
  layout_digest}]``), passed as ``--unitport_frozen_policies '{"<key>": "{{FROZEN_<key>}}"}'``, staged into
  ``<run_dir>/_frozen/<key>/<file>``.
* ``teacher_checkpoints`` -- a distillation's teachers (training_pipeline_design.md §5.6): ``--unitport_teachers``,
  ``{{TEACHER_<key>}}``, ``launch.needs.teacher_checkpoints``, staged into ``<run_dir>/_teachers/<key>/<file>``.

The platform agent stages the same two families from one table (``server_agent/unitport_agent/inputs.POLICY_NEEDS``
and ``executor.POLICY_FLAGS``); this module is its twin. Each pin arrives with ONE source:

* ``url`` -- the page signed the library object; downloaded here.
* ``local`` -- a ``helper://<abs>`` file on this machine, set ONLY by the helper's own Training Flow orchestrator
  (``flow.py``) after the page's bundle was checked. A page-sent bundle carrying ``local`` is refused before anyone is
  asked to allow it (``bundle.refuse_local_sources``); the path is held to ``startpoint.resolve``'s containment
  (registered roots plus the workspace run tree) like any other local checkpoint.

Either way the sha256 is mandatory and checked against the staged bytes. The staging dirs are run scratch
(``lanes.TRANSIENT_DIRS``): every checkpoint scanner excludes them, so a staged policy is never read as this run's
output. On the SSH lane the run-dir upload carries them.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .errors import RunError

#: need -> how one family is passed, staged and named. A literal: the tests read it.
FAMILIES: Dict[str, Dict[str, Any]] = {
    "frozen_policies": {"flag": "--unitport_frozen_policies", "prefix": "{{FROZEN_", "dir": "_frozen",
                        "noun": "lower policy", "plural": "lower policies", "roles": ("lower",), "max": 4,
                        "mismatch": "policy_bundle_hash_mismatch"},
    "teacher_checkpoints": {"flag": "--unitport_teachers", "prefix": "{{TEACHER_", "dir": "_teachers",
                            "noun": "teacher policy", "plural": "teacher policies", "roles": None, "max": 16,
                            "mismatch": "teacher_layout_drift"},
}
NEEDS = tuple(FAMILIES)

NEED = "frozen_policies"
FLAG = FAMILIES[NEED]["flag"]
PREFIX = FAMILIES[NEED]["prefix"]
FROZEN_DIR = FAMILIES[NEED]["dir"]
TEACHER_DIR = FAMILIES["teacher_checkpoints"]["dir"]
MAX_POLICY_BYTES = 512_000_000
KEY_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
SHA_RE = re.compile(r"[0-9a-f]{64}")
#: The one field a page-sent pin may never carry (see the module docstring).
LOCAL_FIELD = "local"


def keys(args: List[str], need: str = NEED) -> Optional[List[str]]:
    """The keys the launch's flag names, in argv order; None when it has no flag. Every shape the compile does not
    emit is refused: a policy argument nobody can account for drives the run with weights nobody staged."""
    fam = FAMILIES[need]
    flag, prefix = fam["flag"], fam["prefix"]
    hits = [i for i, a in enumerate(args) if a == flag or str(a).startswith(flag + "=")]
    if not hits:
        return None
    if len(hits) > 1 or args[hits[0]] != flag or hits[0] + 1 >= len(args):
        raise RunError("the launch carries a malformed %s argument." % flag)
    try:
        table = json.loads(args[hits[0] + 1])
    except ValueError as exc:
        raise RunError("the launch's %s value is not JSON: %s" % (flag, exc))
    if not isinstance(table, dict) or not table:
        raise RunError("the launch's %s value names no %s." % (flag, fam["noun"]))
    for key, value in table.items():
        if value != prefix + str(key) + "}}":
            raise RunError("the launch's %s value for %r is not that %s's placeholder." % (
                flag, str(key)[:40], fam["noun"]))
    return list(table)


def _plan(refs: Any, want: List[str], need: str) -> List[Dict[str, Any]]:
    fam = FAMILIES[need]
    noun = fam["noun"]
    if not isinstance(refs, list) or not refs:
        raise RunError("this run reads a trained %s, but the bundle pins none. "
                       "Reload the page and press Run again." % noun)
    if len(refs) > fam["max"]:
        raise RunError("this run pins %d %s; at most %d can be delivered." % (len(refs), fam["plural"], fam["max"]))
    out = []
    for ref in refs:
        if not isinstance(ref, dict):
            raise RunError("a %s reference in this bundle is not an object." % noun)
        key = ref.get("key")
        if not isinstance(key, str) or KEY_RE.fullmatch(key) is None:
            raise RunError("a %s reference carries an invalid key: %r." % (noun, str(key)[:40]))
        if any(key == r["key"] for r in out):
            raise RunError("the %s %r is named twice in this bundle." % (noun, key))
        if fam["roles"] is not None and ref.get("role") not in fam["roles"]:
            raise RunError("the %s %r carries an unknown role %r." % (noun, key, str(ref.get("role"))[:40]))
        sha = str(ref.get("sha256") or "").strip().lower()
        if SHA_RE.fullmatch(sha) is None:
            raise RunError("the %s %r arrived without a checksum, so this machine cannot confirm it is "
                           "the file the run was compiled against." % (noun, key))
        local = str(ref.get(LOCAL_FIELD) or "").strip()
        url = "" if local else str(ref.get("url") or "").strip()
        if not local and not url:
            raise RunError("the %s %r arrived without a download link. Reload the page and press Run "
                           "again." % (noun, key))
        out.append({"key": key, "sha256": sha, "url": url, "local": local,
                    "file": ref.get("file") or ref.get("object") or ref.get("name") or "",
                    "bytes": ref.get("bytes"), "resource": ref.get("resource") or ""})
    if sorted(r["key"] for r in out) != sorted(want):
        raise RunError("the launch names %s %s but the bundle pins %s. Reload the page and press Run "
                       "again." % (fam["plural"], sorted(want), sorted(r["key"] for r in out)))
    return out


def stage(refs: Any, want: List[str], *, run_dir: Path, need: str = NEED,
          cfg: Optional[Dict[str, Any]] = None, backend: str = "isaac_lab",
          note: Callable[[str], None] = lambda _m: None) -> Dict[str, Path]:
    """Download (``url``) or copy (``local``) + verify every pinned policy into ``<run_dir>/<dir>/<key>/``;
    ``{key: staged path}``."""
    from .motions import SUMS_FILE, _download
    from .robot_usd import _digest, _safe_name

    fam = FAMILIES[need]
    plan = _plan(refs, want, need)
    root = Path(run_dir) / fam["dir"]
    out: Dict[str, Path] = {}
    sums = []
    for row in plan:
        name = _safe_name(row["file"] or "policy.pt")
        if not name.endswith(".pt"):
            name += ".pt"
        dest = root / row["key"]
        dest.mkdir(parents=True, exist_ok=True)
        final = dest / name
        if not (final.exists() and _digest(final)[0] == row["sha256"]):
            part = dest / (name + ".part")
            if row["local"]:
                from . import startpoint

                src = startpoint.resolve(row["local"], cfg=cfg if cfg is not None else {}, backend=backend)
                shutil.copyfile(src, part)
            else:
                _download(row["url"], part, uri="policy://" + row["key"] + "/" + name, note=note)
            got, size = _digest(part)
            if size <= 0 or size > MAX_POLICY_BYTES or got != row["sha256"] or (
                    isinstance(row["bytes"], int) and size != row["bytes"]):
                part.unlink(missing_ok=True)
                raise RunError(
                    "%s: the %s %r (%s/%s) does not match the file this run was compiled against (expected %s, "
                    "got %s, %d bytes). Its bundle was re-exported since; choose it again and press Run." % (
                        fam["mismatch"], fam["noun"], row["key"], row["resource"], name, row["sha256"][:12],
                        got[:12], size))
            part.replace(final)
        out[row["key"]] = final
        sums.append("%s  %s/%s" % (row["sha256"], row["key"], name))
    root.mkdir(parents=True, exist_ok=True)
    (root / SUMS_FILE).write_text("\n".join(sorted(sums)) + "\n", encoding="utf-8")
    note("[helper] %d %s staged and verified." % (len(out), fam["noun"] if len(out) == 1 else fam["plural"]))
    return out


def fill(args: List[str], paths: Dict[str, str], need: str = NEED) -> List[str]:
    """The launch with the flag's value replaced by ``{key: path the trainer sees}``, in the launch's key order."""
    flag = FAMILIES[need]["flag"]
    want = keys(args, need)
    if want is None or sorted(want) != sorted(paths):
        raise RunError("the staged %s %s are not the ones the launch names %s." % (
            FAMILIES[need]["plural"], sorted(paths), want))
    i = args.index(flag) + 1
    out = list(args)
    out[i] = json.dumps({k: paths[k] for k in want}, separators=(",", ":"))
    return out


def container_verify_commands(shape: Dict[str, Any], container_run_dir: str, need: str = NEED) -> List[str]:
    """The `pre` line that re-checks the staged policies after `docker cp` (same shape as the robot USD's)."""
    import shlex
    from pathlib import PurePosixPath

    from .motions import SUMS_FILE
    from .ssh import in_runtime

    if str(shape.get("runtime") or "native") != "docker":
        return []
    d = shlex.quote(str(PurePosixPath(container_run_dir) / FAMILIES[need]["dir"]))
    inner = ("cd " + d + " && { sha256sum -c --quiet " + SUMS_FILE + " || "
             "{ chmod -R a+rX . && sha256sum -c --quiet " + SUMS_FILE + "; }; }")
    return [in_runtime(shape, inner)]


def refuse_local_sources(launch: Any) -> None:
    """Refuse a page-sent launch whose policy pins name a file on this machine (``local``): only the orchestrator,
    after it checked the bundle, may set that field."""
    from .errors import VerbError

    needs = (launch or {}).get("needs") if isinstance(launch, dict) else None
    for need in NEEDS:
        rows = (needs or {}).get(need) if isinstance(needs, dict) else None
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and LOCAL_FIELD in row:
                raise VerbError("this bundle names a %s on this machine by path; only a policy from your library "
                                "or one this machine trained in the same flow can be read. Reload the page and "
                                "press Run again." % FAMILIES[need]["noun"])


__all__ = ["FAMILIES", "FLAG", "FROZEN_DIR", "LOCAL_FIELD", "NEED", "NEEDS", "TEACHER_DIR",
           "container_verify_commands", "fill", "keys", "refuse_local_sources", "stage"]
