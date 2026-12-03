# -*- coding: utf-8 -*-
"""AMP motion-clip delivery (contract: ``knowledges/training_design.md``).

``--unitport_amp_motion_files`` is a comma-separated list of absolute paths **on
the training process's filesystem**. Desktop could just hand over paths because
the clips and the trainer share a machine. Here the clip's authoritative copy is
in Supabase Storage, the helper may or may not have a local copy, and the trainer
may be a container on someone else's GPU box. This module is the bridge.

Three rules run through everything below; each one exists because breaking it
produces a run that *finishes normally with the wrong result* rather than an
error:

1. **Order is the contract, content is the file.** The arg list is index-aligned
   with ``--unitport_amp_motion_ranges`` and is NEVER sorted or de-duplicated —
   one clip with two different frame ranges is a normal, legal canvas. Physical
   transfer de-duplicates by content; the two layers are deliberately two passes
   (§4). "Walk the list and transfer as you go" would send the same clip twice
   *and* is the shape that eventually collapses the indices.
2. **Never continue with a clip that failed verification.** A truncated clip
   teaches the discriminator a garbage distribution and the run still completes.
   Retransmit once (transport corruption is usually transient), then abort the
   whole run — never skip the clip, never shrink the expert pool.
3. **Deleting is asymmetric with leaking.** Orphan reaping demands positive
   evidence that a run is dead; "could not tell" always means keep
   (``guards.should_reap``).

Deviations from the design document, and why (read before "fixing" them):

* **``clip_key`` is the content hash**, not ``sha256(uid/asset/file@etag)``.
  Same guarantees (same name + different content can never collide in one run),
  minus a dependency on Supabase's etag — which is an MD5 for simple uploads and
  something else entirely for multipart ones. The key IS the integrity check,
  so the two can never disagree. §9 already says the cloud emits no paths, so
  nothing outside this module needs to recompute the key.
* **``storage://`` bodies download straight into the run dir** rather than via
  ``<config_dir>/tmp/motions/``. Same lifetime (deleted with the run), one copy
  on disk instead of two.
* **Liveness is the run's own control files, not ``tmux has-session``.** Remote
  runs are detached with ``setsid nohup`` (ssh.DetachedRemoteRun) — there is no
  tmux session anywhere. Asking tmux would get a definitive "no such session"
  for *every* run, i.e. the exact fail-open catastrophe §8 is written to
  prevent. The positive death evidence here is ``run.exit`` present, or
  ``run.pid`` present and ``kill -0`` refusing it — both evaluated ON the
  training machine, which is the part of the rule that actually matters.
"""

from __future__ import annotations

import hashlib
import re
import shlex
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import security
from .errors import RemoteError, RunError
from .guards import LIVENESS_DEAD, LIVENESS_UNKNOWN, should_reap

# Layout inside the run dir (§1). Clips sit beside the launcher payload so the
# docker path's existing `docker cp <run_dir>` carries them in with no second
# mechanism — the same reasoning that put the payload there.
MOTIONS_DIR = "_motions"
PAYLOAD_DIR = "_payload"
# Every run-scratch directory, in ONE place. `_robot` was reaped by nothing
# and `_ckpt` did not exist; a run that IS successfully reaped still left up
# to 2 GB of USD plus a multi-hundred-MB seed checkpoint on a machine the
# user rents by the hour, with no second pass that would ever find it.
from .lanes import TRANSIENT_DIRS  # noqa: E402
SUMS_FILE = "SHA256SUMS"

# §5. Without a ceiling one mis-click can fill the disk of a machine that is not
# ours. Both are generous for AMP clips (a few MB each in practice).
MAX_CLIP_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DISK_HEADROOM = 1.2

DOWNLOAD_BACKOFF = (1.0, 4.0, 16.0)     # §7: 3 attempts
_CHUNK = 1024 * 1024


class MotionError(RunError):
    """Motion delivery failed. Always fatal to the run: every alternative is a
    silently smaller expert pool."""


class RemoteMotionError(RemoteError):
    """Same, on the remote leg — a RemoteError so existing remote handling and
    the canvas's error surfacing treat it like any other dispatch failure."""


@dataclass(frozen=True)
class Clip:
    clip_key: str
    filename: str
    local_path: Path
    size: int
    sha256: str

    @property
    def rel(self) -> str:
        """Path relative to ``_motions/`` — identical on the helper, the remote
        host and inside the container, which is what makes one SHA256SUMS file
        usable at all three."""
        return f"{self.clip_key}/{self.filename}"


def note_noop(_msg: str) -> None:
    pass


def _verify_expected(ref: Dict[str, Any], digest: Optional[str] = None,
                     size: Optional[int] = None) -> None:
    """Compare declared compile identity with actual bytes, never transport identity alone."""
    if not isinstance(ref, dict):
        raise MotionError("motion reference must be an object")
    if "sha256" in ref:
        want = ref["sha256"]
        if not isinstance(want, str) or re.fullmatch(r"[0-9a-f]{64}", want) is None:
            raise MotionError("motion reference sha256 must be 64 lowercase hex characters")
        if digest is not None and want != digest:
            raise MotionError("motion_resource_version_mismatch: motion clip does not match the file this run was compiled against (sha256 mismatch)")
    if "bytes" in ref:
        want_size = ref["bytes"]
        if type(want_size) is not int or want_size <= 0:
            raise MotionError("motion reference bytes must be a positive integer")
        if size is not None and want_size != size:
            raise MotionError("motion_resource_version_mismatch: motion clip does not match the file this run was compiled against (bytes mismatch)")


# ---------------------------------------------------------------------------
# Resolution: two channels in, one shape out (§3)
# ---------------------------------------------------------------------------
def resolve_clips(refs: Sequence[Dict[str, Any]], *, run_dir: Path,
                  cfg: Optional[Dict[str, Any]] = None, note: Callable[[str], None] = note_noop
                  ) -> List[Clip]:
    """``motion_refs`` (cloud order) -> clips laid down under ``<run_dir>/_motions``.

    The returned list is **index-aligned with ``refs``**: duplicates in, the same
    ``Clip`` twice out. That is pass 2 of §4. Pass 1 — the physical work — runs
    once per distinct source, and a second source whose bytes are identical
    lands on the same file rather than a copy of it.
    """
    cfg = cfg or {}
    dest_root = Path(run_dir) / MOTIONS_DIR
    incoming = dest_root / ".incoming"
    by_uri: Dict[str, Clip] = {}
    placed: Dict[str, int] = {}      # clip_key -> size, for the total-size cap
    ordered: List[Clip] = []

    try:
        for idx, ref in enumerate(refs):
            _verify_expected(ref)
            uri = str((ref or {}).get("uri") or "").strip()
            if not uri:
                raise MotionError(
                    f"motion reference #{idx} carries no uri — the canvas's clip "
                    "picker produced an empty entry. Re-pick the clip on the Task "
                    "node's training item."
                )
            if uri in by_uri:                      # transport dedup (§4, row 2)
                if "sha256" in ref or "bytes" in ref:
                    digest, size = _digest_file(by_uri[uri].local_path)
                    _verify_expected(ref, digest, size)
                ordered.append(by_uri[uri])
                continue

            incoming.mkdir(parents=True, exist_ok=True)
            staged = incoming / f"{idx:04d}.part"
            _stage_one(ref, uri, staged, cfg=cfg, note=note)
            digest, size = _digest_file(staged)
            _verify_expected(ref, digest, size)
            if size <= 0:
                raise MotionError(f"motion clip {uri!r} resolved to an EMPTY file — refusing to train on it")
            if size > MAX_CLIP_BYTES:
                raise MotionError(
                    f"motion clip {uri!r} is {size / 1e6:.0f} MB, over the "
                    f"{MAX_CLIP_BYTES / 1e6:.0f} MB per-clip limit"
                )

            key = digest[:16]
            final = dest_root / key / _safe_name(uri)
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists() and _digest_file(final)[0] == digest:
                staged.unlink()                    # identical bytes already here
            else:
                shutil.move(str(staged), str(final))
                placed[key] = size
                total = sum(placed.values())
                if total > MAX_TOTAL_BYTES:
                    raise MotionError(
                        f"this run's motion clips total {total / 1e6:.0f} MB, over the "
                        f"{MAX_TOTAL_BYTES / 1e6:.0f} MB per-run limit"
                    )

            clip = Clip(key, final.name, final, size, digest)
            by_uri[uri] = clip
            ordered.append(clip)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)

    if ordered:
        _write_sums(dest_root, ordered)
        note(f"[helper] {len(ordered)} motion clip reference(s), "
             f"{len(by_uri)} distinct file(s), {sum(placed.values()) / 1e6:.1f} MB staged.")
    return ordered


def total_bytes(clips: Sequence[Clip]) -> int:
    """Distinct bytes — what actually crosses the wire and lands on disk."""
    return sum({c.clip_key: c.size for c in clips}.values())


def _safe_name(uri: str) -> str:
    """Filename from the URI's last segment. The clip name is user-controlled
    text that ends up in a shell command and a path, so it is reduced to a bare
    basename here rather than trusted anywhere downstream."""
    raw = uri.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    name = raw.replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch.isalnum() or ch in "._-+")
    name = name.lstrip(".")
    return name or "clip.bin"


def _digest_file(path: Path) -> "tuple[str, int]":
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return h.hexdigest(), size


def _write_sums(dest_root: Path, clips: Sequence[Clip]) -> None:
    """One coreutils-format manifest, consumed on the remote host AND inside the
    container. Sorted by key so the file is deterministic for a given clip set."""
    lines = sorted({f"{c.sha256}  {c.rel}" for c in clips})
    (dest_root / SUMS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stage_one(ref: Dict[str, Any], uri: str, dest: Path, *, cfg: Dict[str, Any],
               note: Callable[[str], None]) -> None:
    if uri.startswith(security.HELPER_SCHEME):
        roots = (cfg.get("resource", {}) or {}).get("roots", []) or []
        src = security.resolve_helper_uri(uri, roots)
        shutil.copyfile(str(src), str(dest))
        return
    if uri.startswith("storage://"):
        url = str((ref or {}).get("url") or "").strip()
        if not url:
            # The helper has no Supabase session (it authenticates to the relay,
            # not to the database), so the page mints a short-lived signed URL
            # per clip at dispatch. Its absence means an old page or a failed
            # signing step — both must stop the run, not train on fewer clips.
            raise MotionError(
                f"motion clip {uri!r} has no download URL attached. The canvas signs each "
                "clip when it dispatches a run; a bundle without one came from an older "
                "page. Reload the canvas and run again."
            )
        _download(url, dest, uri=uri, note=note)
        return
    if uri.startswith("pack:"):
        raise MotionError(
            f"motion clip {uri!r} is a desktop archive reference. Web canvases play clips "
            "from your Resource · Motions — upload the clip there and re-pick it on the "
            "Task node."
        )
    raise MotionError(
        f"unsupported motion clip reference {uri!r} (expected a Resource · Motions clip "
        "or a helper:// path inside a registered root)"
    )


def _download(url: str, dest: Path, *, uri: str, note: Callable[[str], None]) -> None:
    """§7: 3 attempts with 1s/4s/16s backoff, then abort the run."""
    last = ""
    for attempt, delay in enumerate(DOWNLOAD_BACKOFF, start=1):
        try:
            req = urllib.request.Request(url, headers={"Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
            return
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
        except Exception as exc:                    # noqa: BLE001 - network shapes vary
            last = f"{type(exc).__name__}: {exc}"
        if attempt < len(DOWNLOAD_BACKOFF):
            note(f"[helper] motion clip download failed ({last}) — retrying in {int(delay)}s…")
            time.sleep(delay)
    raise MotionError(f"could not download motion clip {uri!r} after "
                      f"{len(DOWNLOAD_BACKOFF)} attempts: {last}")


# ---------------------------------------------------------------------------
# Remote leg: disk precheck -> (the run dir upload carries the clips) -> verify
# ---------------------------------------------------------------------------
def _probe(client, command: str, timeout: float = 60.0) -> Dict[str, Any]:
    from .ssh import run_probe

    return run_probe(client, command, timeout=timeout)


def _avail_kb(client, path_expr: str, *, wrap: Optional[Callable[[str], str]] = None) -> Optional[int]:
    # Walk up to the first directory that EXISTS. The precheck runs before the
    # transfer, which is before the run dir is created — `df` on a path that is
    # not there yet returns rc=1 and the check silently degrades to a warning.
    cmd = ('d=' + path_expr + '; while [ ! -d "$d" ] && [ "$d" != "/" ]; '
           'do d=$(dirname "$d"); done; df -Pk "$d"')
    if wrap:
        cmd = wrap(cmd)
    try:
        res = _probe(client, cmd, timeout=30)
    except Exception:                               # noqa: BLE001
        return None
    if res.get("rc") != 0:
        return None
    lines = [ln for ln in (res.get("stdout") or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    parts = lines[-1].split()
    try:
        return int(parts[3])                        # df -P: ... 1024-blocks Used Available ...
    except (IndexError, ValueError):
        return None


def preflight_disk(client, *, need_bytes: int, host_dir: str, shape: Dict[str, Any],
                   container_parent: str = "/tmp", note: Callable[[str], None] = note_noop) -> None:
    """§5. **Two places under docker**: the run dir lands on the HOST and
    ``docker cp`` then copies it into the CONTAINER's filesystem, which is
    routinely a separate overlay / a separately mounted ``/var/lib/docker``.
    Checking only the host misses the case where the host is roomy, the
    container partition is full, and ``docker cp`` fails *after* the whole
    transfer has already happened.

    An undeterminable ``df`` (no coreutils, odd output) is a warning, not a
    refusal: the mandatory checksum verification catches a short write anyway,
    and refusing to train because ``df`` is unusual would be its own bug.
    """
    if need_bytes <= 0:
        return
    want_kb = int((need_bytes * DISK_HEADROOM) / 1024) + 1
    checks = [("the remote host", _avail_kb(client, shlex.quote(host_dir)))]
    if str(shape.get("runtime") or "native") == "docker":
        from .ssh import in_runtime

        checks.append(("the container", _avail_kb(
            client, shlex.quote(container_parent), wrap=lambda c: in_runtime(shape, c))))
    for where, avail in checks:
        if avail is None:
            note(f"[helper] could not read free space on {where} — continuing; the "
                 "checksum check after transfer is what actually gates the run.")
            continue
        if avail < want_kb:
            raise RemoteMotionError(
                f"not enough free space on {where} for this run's motion clips: "
                f"{avail // 1024} MB free, {want_kb // 1024} MB needed "
                f"(clips {need_bytes / 1e6:.0f} MB + {int((DISK_HEADROOM - 1) * 100)}% headroom). "
                "Free some space and run again — a transfer that fills the disk half way "
                "leaves a partial clip and a staged run dir behind."
            )


def remote_digests(client, remote_motions_dir: str, rels: Sequence[str]) -> Dict[str, str]:
    """sha256 of each clip AS IT LANDED. coreutils first, then the two common
    stand-ins; a host with none of them returns empty hashes, which the caller
    must treat as "unverifiable" -> abort (never "assume fine")."""
    if not rels:
        return {}
    files = " ".join(shlex.quote(r) for r in rels)
    cmd = (
        "cd " + shlex.quote(remote_motions_dir) + " || exit 9; "
        "for f in " + files + "; do "
        'h=$(sha256sum "$f" 2>/dev/null || shasum -a 256 "$f" 2>/dev/null '
        '|| openssl dgst -sha256 -r "$f" 2>/dev/null); '
        'echo "UPSUM ${h%% *} $f"; done'
    )
    res = _probe(client, cmd, timeout=300)
    out: Dict[str, str] = {}
    for line in (res.get("stdout") or "").splitlines():
        if not line.startswith("UPSUM "):
            continue
        parts = line.split(None, 2)
        if len(parts) == 3:
            out[parts[2].strip()] = parts[1].strip().lower()
        elif len(parts) == 2:
            out[parts[1].strip()] = ""              # hashing produced nothing
    return out


def verify_and_repair(client, remote_motions_dir: str, clips: Sequence[Clip],
                      note: Callable[[str], None] = note_noop) -> None:
    """§6/§7: verify every distinct clip on the remote host; retransmit the ones
    that disagree ONCE; abort if any still disagrees or cannot be hashed.

    The red line is "never continue with a clip that failed verification" — it
    is not "never retry". Transport corruption is usually a one-off, and a
    pointless abort costs the user a full re-upload.
    """
    from .ssh import sftp_put_file

    uniq: Dict[str, Clip] = {}
    for c in clips:
        uniq.setdefault(c.clip_key, c)
    if not uniq:
        return
    wanted = {c.rel: c for c in uniq.values()}

    got = remote_digests(client, remote_motions_dir, list(wanted))
    bad = [rel for rel, c in wanted.items() if got.get(rel, "") != c.sha256]
    if not bad:
        note(f"[helper] verified {len(wanted)} motion clip(s) on the remote (sha256 match).")
        return

    note(f"[helper] {len(bad)} motion clip(s) did not match after upload — retransmitting once…")
    for rel in bad:
        sftp_put_file(client, wanted[rel].local_path,
                      str(PurePosixPath(remote_motions_dir) / rel))
    got = remote_digests(client, remote_motions_dir, bad)
    still = [rel for rel in bad if got.get(rel, "") != wanted[rel].sha256]
    if still:
        detail = "; ".join(
            f"{rel}: local {wanted[rel].sha256[:16]}… remote "
            f"{(got.get(rel) or '(could not hash)')[:16]}…" for rel in still)
        raise RemoteMotionError(
            "motion clip verification FAILED after a retransmit — refusing to start the run. "
            "A truncated clip would train to completion against a corrupted expert "
            f"distribution. {detail}"
        )
    note(f"[helper] retransmit fixed {len(bad)} clip(s); all verified.")


def container_verify_commands(shape: Dict[str, Any], container_run_dir: str) -> List[str]:
    """Host-level lines appended to the launch script's ``pre`` stage, i.e. right
    after ``docker cp`` and BEFORE the trainer starts. ``build_launch_script``
    gives each ``pre`` line ``|| exit 98``, so a mismatch aborts the run with the
    reason in run.log instead of training on whatever arrived.

    ``docker cp`` is the SECOND move of these bytes and gets its own chance to go
    wrong, so it gets its own check (§6). The same command doubles as the
    readability check the design asks for: ``sha256sum -c`` has to OPEN each
    file as the uid the trainer will run under, so an unreadable clip fails here
    exactly like a corrupt one — with one ``chmod`` repair attempt, as specified.
    """
    from .ssh import in_runtime

    if str(shape.get("runtime") or "native") != "docker":
        return []
    d = shlex.quote(str(PurePosixPath(container_run_dir) / MOTIONS_DIR))
    inner = (
        "cd " + d + " && { sha256sum -c --quiet " + SUMS_FILE + " || "
        "{ chmod -R a+rX . && sha256sum -c --quiet " + SUMS_FILE + "; }; }"
    )
    return [in_runtime(shape, inner)]


# ---------------------------------------------------------------------------
# Cleanup (§8)
# ---------------------------------------------------------------------------
def cleanup_remote(client, remote_run_dir: str, *, shape: Optional[Dict[str, Any]] = None,
                   container_run_dir: str = "", note: Callable[[str], None] = note_noop) -> None:
    """Drop the transient payload once the run is over. ``run.log`` /
    ``metrics.jsonl`` / checkpoints stay — those are what the user paid for."""
    shape = shape or {}
    targets = [str(PurePosixPath(remote_run_dir) / d) for d in TRANSIENT_DIRS]
    cmd = "rm -rf " + " ".join(shlex.quote(t) for t in targets)
    try:
        _probe(client, cmd, timeout=60)
        if str(shape.get("runtime") or "native") == "docker" and container_run_dir:
            from .ssh import in_runtime

            inner = "rm -rf " + " ".join(
                shlex.quote(str(PurePosixPath(container_run_dir) / d))
                for d in TRANSIENT_DIRS)
            _probe(client, in_runtime(shape, inner), timeout=60)
        note("[helper] cleaned up the run's motion clips and launcher payload on the remote.")
    except Exception as exc:                        # noqa: BLE001 - never fail a finished run
        note(f"[helper] could not clean up the remote run dir: {exc}")


def cleanup_local(run_dir: Path, note: Callable[[str], None] = note_noop) -> None:
    """The helper-side copy has the same lifetime (§8) — there is no cross-run
    cache here, deliberately (§2)."""
    target = Path(run_dir) / MOTIONS_DIR
    if not target.exists():
        return
    try:
        shutil.rmtree(target)
    except OSError as exc:
        note(f"[helper] could not remove {target}: {exc}")


# ---------------------------------------------------------------------------
# Orphan reaping (§8) — fail-closed
# ---------------------------------------------------------------------------
def scan_candidates(client, workspace: str) -> List[Dict[str, Any]]:
    """Run dirs on the remote that still carry a transient payload, with their
    mtime and the server's clock (so age is computed from ONE clock, not from a
    helper machine whose time may be anywhere)."""
    ws = shlex.quote(str(workspace).rstrip("/"))
    cmd = (
        "now=$(date +%s); "
        "for d in " + ws + "/training/runs/*/*/; do "
        '[ -d "$d" ] || continue; '
        '{ ' + ' || '.join('[ -d "$d/' + d + '" ]' for d in TRANSIENT_DIRS) + '; } || continue; '
        'm=$(stat -c %Y "$d" 2>/dev/null || stat -f %m "$d" 2>/dev/null); '
        'echo "UPRUN ${m:-x} $now $d"; done'
    )
    try:
        res = _probe(client, cmd, timeout=60)
    except Exception:                               # noqa: BLE001 - a failed scan reaps nothing
        return []
    out: List[Dict[str, Any]] = []
    for line in (res.get("stdout") or "").splitlines():
        if not line.startswith("UPRUN "):
            continue
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        _, mtime, now, path = parts
        try:
            age = float(now) - float(mtime)
        except ValueError:
            continue                                # unknown mtime -> not a candidate
        out.append({"path": path.rstrip("/"), "age": max(age, 0.0)})
    return out


def probe_liveness(client, run_dir: str) -> str:
    """Is this run still going, ON THE TRAINING MACHINE?

    Positive death evidence only: ``run.exit`` written, or a recorded pid that
    the kernel says is gone. Anything else — no pid file yet, unreadable output,
    a probe that throws or times out — is UNKNOWN, and UNKNOWN never deletes.
    (A recycled pid would read ALIVE, which errs in the safe direction.)
    """
    d = shlex.quote(str(run_dir).rstrip("/"))
    cmd = (
        "if [ -f " + d + "/run.exit ]; then echo UPLIVE dead; "
        "elif [ -f " + d + "/run.pid ]; then p=$(cat " + d + "/run.pid 2>/dev/null); "
        'if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo UPLIVE alive; '
        "else echo UPLIVE dead; fi; "
        "else echo UPLIVE unknown; fi"
    )
    try:
        res = _probe(client, cmd, timeout=20)
    except Exception:                               # noqa: BLE001 - timeout / link drop / anything
        return LIVENESS_UNKNOWN
    if res.get("rc") != 0:
        return LIVENESS_UNKNOWN
    for line in (res.get("stdout") or "").splitlines():
        if line.startswith("UPLIVE "):
            word = line.split(None, 1)[1].strip()
            # Only the two sentinels are honoured; anything else stays UNKNOWN,
            # because should_reap treats "not DEAD" as keep and we must not
            # launder an unexpected string into a definitive answer here either.
            return word if word in (LIVENESS_DEAD, "alive") else LIVENESS_UNKNOWN
    return LIVENESS_UNKNOWN


def reap_orphans(client, workspace: str, *, note: Callable[[str], None] = note_noop,
                 min_age_seconds: float = 86400.0) -> List[str]:
    """Remove ``_motions`` / ``_payload`` from run dirs whose run is provably
    gone. Never touches run.log / metrics / checkpoints — those are the user's
    results, not our scratch space.

    Piggybacks on a connection opened for another reason (§8): a cleanup pass is
    never worth its own credential release and its own SSH session.
    """
    removed: List[str] = []
    for cand in scan_candidates(client, workspace):
        verdict = should_reap(probe_liveness(client, cand["path"]), cand["age"],
                              min_age_seconds=min_age_seconds)
        if not verdict:
            continue
        targets = [str(PurePosixPath(cand["path"]) / d) for d in TRANSIENT_DIRS]
        try:
            _probe(client, "rm -rf " + " ".join(shlex.quote(t) for t in targets), timeout=60)
        except Exception:                           # noqa: BLE001
            continue
        removed.append(cand["path"])
    if removed:
        note(f"[helper] reclaimed scratch space from {len(removed)} finished run(s) on the remote.")
    return removed
