# -*- coding: utf-8 -*-
"""The robot's USD, staged on this machine and handed to the launcher (W1-6).

WHAT THIS IS FOR. A robot the user imported from MJCF/URDF and converted in the
model editor trains from a USD that lives in the USER'S OWN cloud storage. The
cloud compile stages a copy to hash it, then throws its work directory away, so
the path the emitted env-cfg names does not exist anywhere the trainer can see.
The cloud therefore emits a `{{ROBOT_USD}}` placeholder and this module fills it
with a real path on this machine.

WHY IT IS NOT `bundle.assets`. That list resolves `helper://` URIs against
registered roots and fail-louds on `storage://` (`bundle.py:_resolve_assets`).
The USD is not a file on this machine and not a registered root — it is a
short-lived signed download, the same shape AMP motion clips already use. So it
rides `spec.robot_usd` and is staged here, which is also why no change to
`bundle.py` was needed: `spec` is carried into `MaterializedRun` verbatim and
persisted to `spec.json`, so a reattach after a restart still has it.

WHY THE DIGEST IS CHECKED AND NOT TRUSTED. The compile service hashed the exact
bytes it compiled against. If a second Generate replaced the object between
compile and dispatch, this machine would download a DIFFERENT robot and train a
policy against joints the env-cfg never described — a run that completes at exit
0 and is wrong. Comparing the digest is the only thing standing between those two
outcomes, so a mismatch aborts the run.
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional

from .errors import RunError

# THE SINGLE TOKEN, and it is asserted byte-identical against the two cloud-side
# definitions (`app/compile/robot_usd.PLACEHOLDER` and `amp_args.PH_ROBOT_USD`)
# by `backend/tests/test_user_robot_usd_to_run.py` (P4), which compares the three
# values to EACH OTHER rather than checking each for presence. Drift hands a literal
# `{{ROBOT_USD}}` to a launcher whose argparse accepts it as a path.
PLACEHOLDER = "{{ROBOT_USD}}"

# Beside `_motions`, and dot-free for the same reason: it is quoted into a shell
# command and mounted into a container.
ROBOT_DIR = "_robot"

# A converted quadruped is a few tens of MB; a humanoid with dense collision
# geometry can be a few hundred. The cap exists so a wrong URL cannot fill the
# user's disk, not to police robot size, so it is generous.
MAX_USD_BYTES = 2_000_000_000


def _safe_name(name: str) -> str:
    """A bare basename. The name came from a cloud response and ends up in a
    path and a shell command, so it is reduced here rather than trusted."""
    raw = str(name or "").replace("\\", "/").split("/")[-1].split("?", 1)[0]
    out = "".join(ch for ch in raw if ch.isalnum() or ch in "._-+").lstrip(".")
    return out or "robot.usd"


SUMS_FILE = "SHA256SUMS"


def write_sums(dest_root: Path, name: str, sha: str) -> None:
    """One coreutils-format manifest, read on the remote host AND inside the
    container — the same file `sha256sum -c` consumes for the clips. Written
    beside the USD rather than merged with the clips' manifest because the two
    directories are copied, verified and reaped independently."""
    (Path(dest_root) / SUMS_FILE).write_text(f"{sha}  {name}\n", encoding="utf-8")


def verify_and_repair(client, remote_robot_dir: str, name: str, sha: str,
                      local_path: Path,
                      note: Callable[[str], None] = lambda _m: None) -> None:
    """Hash the USD on the remote host; retransmit ONCE; abort if it still
    disagrees or cannot be hashed.

    Same shape and same red line as `motions.verify_and_repair`, and it borrows
    that module's `remote_digests` rather than growing a second hashing path:
    a truncated USD either dies inside Isaac after boot or — worse — loads a
    partial articulation and trains against a robot nobody described.
    `remote_digests` returns an EMPTY hash when the remote has no usable hashing
    tool, and an unverifiable file is treated as a failed one.
    """
    from . import motions
    from .ssh import sftp_put_file

    got = motions.remote_digests(client, remote_robot_dir, [name])
    if got.get(name, "") == sha:
        note("[helper] verified the robot USD on the remote (sha256 match).")
        return
    note("[helper] the robot USD did not match after upload — retransmitting once…")
    sftp_put_file(client, local_path, str(PurePosixPath(remote_robot_dir) / name))
    got = motions.remote_digests(client, remote_robot_dir, [name])
    if got.get(name, "") != sha:
        raise RunError(
            "the robot's USD failed verification on the remote host after a retransmit — "
            "refusing to start. A truncated USD loads as a partial articulation and "
            f"trains against a robot nobody described. local {sha[:16]}… remote "
            f"{(got.get(name) or '(could not hash)')[:16]}…")
    note("[helper] retransmit fixed the robot USD; verified.")


def container_verify_commands(shape: Dict[str, Any], container_run_dir: str) -> List[str]:
    """The `pre` line that re-checks the USD after `docker cp`.

    `docker cp` is the SECOND move of these bytes and gets its own chance to go
    wrong, and `sha256sum -c` must OPEN the file as the uid the trainer runs
    under — so an unreadable USD fails here exactly like a corrupt one, with the
    same single `chmod` repair attempt the clips get.
    """
    import shlex as _shlex

    from .motions import SUMS_FILE as _SUMS
    from .ssh import in_runtime

    if str(shape.get("runtime") or "native") != "docker":
        return []
    d = _shlex.quote(str(PurePosixPath(container_run_dir) / ROBOT_DIR))
    inner = ("cd " + d + " && { sha256sum -c --quiet " + _SUMS + " || "
             "{ chmod -R a+rX . && sha256sum -c --quiet " + _SUMS + "; }; }")
    return [in_runtime(shape, inner)]


def stage(ref: Optional[Dict[str, Any]], *, run_dir: Path,
          note: Callable[[str], None] = lambda _m: None) -> Path:
    """Download + verify the robot USD into ``<run_dir>/_robot``; return its path.

    Raises ``RunError`` on every failure, because every failure here means the
    trainer would otherwise load the wrong robot or no robot. There is no
    degraded mode: a run that starts without this file trains against an
    articulation nobody described.
    """
    if not isinstance(ref, dict) or not ref:
        raise RunError(
            "this run's robot trains from a USD in your storage, but the bundle carries no "
            "reference to it. Reload the canvas and press Run again."
        )
    url = str(ref.get("url") or "").strip()
    if not url:
        # The helper has no Supabase session — it authenticates to the relay,
        # not to the database — so the page mints a short-lived signed URL at
        # dispatch. Its absence is an older page or a failed signing step, and
        # both must stop the run rather than start one without the robot.
        raise RunError(
            "the robot's USD has no download link attached. The canvas signs it when it "
            "dispatches a run; a bundle without one came from an older page. Reload the "
            "canvas and run again."
        )
    want = str(ref.get("sha256") or "").strip().lower()
    if not want:
        raise RunError(
            "the robot's USD arrived without a checksum, so this machine cannot confirm it "
            "is the same file the run was compiled against. Refusing to start."
        )

    name = _safe_name(ref.get("name") or "robot.usd")
    dest_root = Path(run_dir) / ROBOT_DIR
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root / name

    # Already here and already right: a reattach or a retry must not re-download
    # hundreds of megabytes to reach the same file.
    if final.exists():
        got, size = _digest(final)
        if got == want:
            note(f"[helper] robot USD already staged ({size / 1e6:.1f} MB, verified).")
            write_sums(dest_root, name, want)
            return final

    staged = dest_root / (name + ".part")
    # The motion path's downloader, reused rather than re-implemented: it owns
    # the 3-attempt 1s/4s/16s backoff this transfer needs, and a second retry
    # policy is a second thing to get wrong. Private by name, same package, and
    # deliberately imported instead of copied.
    from .motions import _download as _dl

    _dl(url, staged, uri="robot-usd://" + name, note=note)
    got, size = _digest(staged)
    if size <= 0:
        staged.unlink(missing_ok=True)
        raise RunError("the robot's USD downloaded as an EMPTY file — refusing to train on it")
    if size > MAX_USD_BYTES:
        staged.unlink(missing_ok=True)
        raise RunError(
            f"the robot's USD is {size / 1e6:.0f} MB, over the "
            f"{MAX_USD_BYTES / 1e6:.0f} MB limit for a single robot asset"
        )
    if got != want:
        staged.unlink(missing_ok=True)
        raise RunError(
            "the robot's USD does not match what this run was compiled against "
            f"(expected {want[:12]}, got {got[:12]}). That happens when the robot was "
            "re-generated after this run was prepared. Press Run again — nothing was "
            "started, because training against a different robot than the configuration "
            "describes produces a policy for a robot that does not exist."
        )
    staged.replace(final)
    note(f"[helper] robot USD staged and verified ({size / 1e6:.1f} MB).")
    return final


def _digest(path: Path) -> "tuple[str, int]":
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return h.hexdigest(), size
