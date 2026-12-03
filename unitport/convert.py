# -*- coding: utf-8 -*-
"""Asset conversion — IR → USD via IsaacLab's OWN converter (C11 `convert-asset`).

`knowledges/robot_editor_ui_design.md` §4/§5. Two rulings shape every line here:

  **U2 — one producer.** IsaacLab's `UrdfConverter` is the ONLY thing in this
  product that writes USD. There is no second writer, so what the user downloads
  and what training loads are the same bytes from the same converter, and a
  round-trip disagreement can only ever be the converter's, never ours.

  **C11 — least privilege.** This verb runs a converter, and there is no shape of
  payload that makes it run anything else. Every path it touches is derived from
  a sandbox this module creates; nothing in the payload is used as a path. The
  interpreter is the one the USER declared in their own config
  (`[installs.isaac_lab] python`), never one the cloud names.

WHY A SEPARATE VERB rather than a phase of `receive-bundle`/`start-run` (§5 asks
for the choice to be made and stated): a conversion has no metrics, no
checkpoints and no episodes, and the run-hosting layer behind `start-run`
(metrics.jsonl, results.json, sync-runs reattach, the Bundles manifest upsert)
would make every conversion appear in the user's training history as a run that
never produced a policy. The payload here is also strictly narrower than one
that can launch training.

WHERE VERIFICATION HAPPENS: not here. §4 step 3 diffs the produced USD against
the IR that described it, and that comparator lives once, on the compile service
(`backend/app/robot/usd_verify.py`), beside the reader that imports USD in the
first place. Shipping a second copy in the wheel would mean two implementations
of "does this USD match this robot" that agree only by luck. This module's job
ends at "the USD exists, here are its bytes and the versions that made it".
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config as _config
from .errors import VerbError

# The converter is an Isaac Sim app launch: it boots Kit headless before it can
# open a stage. Cold start is tens of seconds on a warm machine and minutes on a
# cold one, so this is generous — but it is FINITE, because a hung Kit that
# nobody kills holds a GPU forever.
CONVERT_TIMEOUT_S = 1800
# Comfortably under the cloud's 90 s idle timeout for a pending request, with
# room for one lost frame. Not a progress bar — a liveness signal that happens
# to carry the only progress a Kit boot can honestly report.
HEARTBEAT_S = 25.0
POLL_S = 0.5
_CHUNK = 1 << 20
DOWNLOAD_BACKOFF = (1.0, 4.0, 16.0)

# The payload script is written next to the sandbox rather than shipped in
# `remote_payload/`: it is 40 lines whose only content is "splat the config the
# cloud already validated into UrdfConverterCfg". Keeping it here means the
# IsaacLab field names live in exactly ONE place — `backend/app/robot/
# convert_config.py`, which is where they are researched and version-pinned —
# instead of being restated in a file that would silently drift from it.
_RUNNER = r'''# -*- coding: utf-8 -*-
"""Written by the UnitPort helper. Runs IsaacLab's UrdfConverter, nothing else.

Reads one JSON file and writes one JSON file. It deliberately knows no field
names of its own: the `converter` block is passed through verbatim, so the
schema is owned by the cloud that built it and this script cannot drift from it.
"""
import json, sys, traceback

def main():
    spec = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    out = {"ok": False}
    try:
        from isaaclab.app import AppLauncher
        launcher = AppLauncher(headless=True)
        app = launcher.app
    except Exception as exc:
        out["error"] = "isaaclab_unavailable"
        out["message"] = "%s: %s" % (type(exc).__name__, exc)
        out["trace"] = traceback.format_exc()
        open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(out))
        return 3
    try:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
        cfg = UrdfConverterCfg(**spec["converter"])
        conv = UrdfConverter(cfg)
        out["ok"] = True
        out["usd_path"] = getattr(conv, "usd_path", None) or getattr(conv, "usd_instanceable_meshes_path", None)
        # Versions are part of the ARTIFACT (U3): a bundle nobody can reproduce
        # is not portable, and USD output is version-sensitive.
        try:
            import isaaclab
            out["isaaclab_version"] = getattr(isaaclab, "__version__", None)
        except Exception:
            out["isaaclab_version"] = None
        try:
            import isaacsim
            out["isaac_version"] = getattr(isaacsim, "__version__", None)
        except Exception:
            out["isaac_version"] = None
    except Exception as exc:
        out["error"] = "converter_failed"
        out["message"] = "%s: %s" % (type(exc).__name__, exc)
        out["trace"] = traceback.format_exc()
    finally:
        try:
            app.close()
        except Exception:
            pass
    open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(out))
    return 0 if out.get("ok") else 4

if __name__ == "__main__":
    sys.exit(main())
'''


class ConvertError(VerbError):
    """A conversion refusal. Carries a `code` so the browser can render a NAMED
    state rather than a sentence — the same discipline the import half uses."""

    def __init__(self, code: str, message: str, detail: Optional[List[str]] = None):
        super().__init__(message)
        self.code = code
        self.detail = detail or []


def _note(fn: Optional[Callable[[str], None]], msg: str) -> None:
    if fn:
        try:
            fn(msg)
        except Exception:  # noqa: BLE001 - telemetry must never break the job
            pass


def isaac_python(cfg: Dict[str, Any]) -> str:
    """The interpreter the USER declared. Never one the cloud names.

    IsaacLab lives behind Isaac Sim's own python (Kit runtime), which is why
    `sys.executable` is wrong here and why this is a config lookup rather than a
    payload field: a cloud-supplied interpreter path would be arbitrary
    execution wearing a settings-shaped hat.
    """
    entry = (cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}
    py = entry.get("python")
    if not py:
        raise ConvertError(
            "target_no_isaac",
            "this machine has no IsaacLab interpreter declared — set "
            "[installs.isaac_lab].python (Settings → Local helper → Isaac autodetect)")
    if not Path(py).exists():
        raise ConvertError(
            "target_no_isaac",
            f"the declared IsaacLab interpreter does not exist on this machine: {py}")
    return str(py)


def _last_line(path: Path, cap: int = 160) -> str:
    """The converter's most recent output line, for the heartbeat.

    Best-effort by design: the log is being written by another process, so a
    torn read is normal and must not take the job down with it.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - the heartbeat is telemetry, not the job
        return "…"
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line:
            return line[:cap]
    return "starting up"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, *, what: str, note: Optional[Callable[[str], None]], max_bytes: Optional[int] = None) -> None:
    last = ""
    for attempt, delay in enumerate(DOWNLOAD_BACKOFF, start=1):
        try:
            req = urllib.request.Request(url, headers={"Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
                if max_bytes is None:
                    shutil.copyfileobj(resp, fh, _CHUNK)
                else:
                    count = 0
                    while True:
                        chunk = resp.read(min(_CHUNK, max_bytes - count + 1))
                        if not chunk:
                            break
                        count += len(chunk)
                        if count > max_bytes:
                            raise ConvertError('build_failed', 'model source exceeds declared byte limit')
                        fh.write(chunk)
            return
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001 - network shapes vary
            last = f"{type(exc).__name__}: {exc}"
        if attempt < len(DOWNLOAD_BACKOFF):
            _note(note, f"[helper] {what} download failed ({last}) — retrying in {int(delay)}s…")
            time.sleep(delay)
    raise ConvertError("build_failed", f"could not download {what} after "
                                       f"{len(DOWNLOAD_BACKOFF)} attempts: {last}")


def _safe_rel(rel: Any) -> str:
    """A payload-supplied file NAME, forced to stay inside the sandbox.

    This is the one place a conversion touches a string the cloud chose as part
    of a path, so it is the one place a traversal could exist. Refused loudly
    rather than sanitised silently: a mesh whose name we had to rewrite would
    no longer match the URDF that references it, and the converter would then
    fail with a confusing "mesh not found" instead of this sentence.
    """
    r = str(rel or "").replace("\\", "/").strip()
    if not r:
        raise ConvertError("build_failed", "a bundle member has an empty path")
    if r.startswith("/") or ".." in r.split("/") or ":" in r:
        raise ConvertError("build_failed", f"bundle member escapes its sandbox: {rel!r}")
    return r


def _upload_artifact(up: Any, data: bytes, name: str,
                     note: Optional[Callable[[str], None]]) -> None:
    """PUT the produced USD to the page-minted signed URL.

    Required, not optional. A conversion whose artifact went nowhere is a
    conversion that consumed a GPU and produced nothing the user can reach, and
    reporting that as success is the failure this codebase keeps re-learning
    (`compile outputs die in the temp dir`). Refused loudly if the page did not
    sign one.
    """
    if not isinstance(up, dict) or not str(up.get("url") or "").strip():
        raise ConvertError(
            "build_failed",
            "the conversion produced a USD but the request carried no upload URL, so there is "
            "nowhere to put it. The editor signs one when it dispatches; a request without one "
            "came from an older page. Nothing was kept.")
    url = str(up["url"]).strip()
    headers = {"Content-Type": str(up.get("content_type") or "model/vnd.usd"),
               "Content-Length": str(len(data))}
    extra = up.get("headers")
    if isinstance(extra, dict):
        for k, v in extra.items():
            headers[str(k)] = str(v)
    _note(note, f"[helper] uploading {name} ({len(data)} bytes)…")
    last = ""
    for attempt, delay in enumerate(DOWNLOAD_BACKOFF, start=1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers,
                                         method=str(up.get("method") or "PUT"))
            with urllib.request.urlopen(req, timeout=300) as resp:
                if 200 <= int(resp.status) < 300:
                    return
                last = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            # A signed URL that has expired will not start working on a retry,
            # and burning two more attempts on it just delays a clear message.
            if exc.code in (400, 401, 403):
                break
        except Exception as exc:  # noqa: BLE001 - network shapes vary
            last = f"{type(exc).__name__}: {exc}"
        if attempt < len(DOWNLOAD_BACKOFF):
            _note(note, f"[helper] artifact upload failed ({last}) — retrying in {int(delay)}s…")
            time.sleep(delay)
    raise ConvertError("build_failed",
                       f"the USD was produced but could not be uploaded: {last}")


def _stage(payload: Dict[str, Any], root: Path, note: Optional[Callable[[str], None]]) -> Path:
    """Materialise the bundle: the URDF the cloud produced, plus its meshes."""
    urdf = payload.get("urdf")
    if not isinstance(urdf, str) or not urdf.strip():
        raise ConvertError("build_failed", "convert-asset payload carries no URDF text")
    urdf_path = root / "robot.urdf"
    urdf_path.write_text(urdf, encoding="utf-8")

    meshes = payload.get("meshes") or []
    if not isinstance(meshes, list):
        raise ConvertError("build_failed", "convert-asset payload `meshes` must be a list")
    for m in meshes:
        if not isinstance(m, dict):
            raise ConvertError("build_failed", "every `meshes` entry must be an object")
        rel = _safe_rel(m.get("path"))
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = str(m.get("url") or "").strip()
        if not url:
            # Same rule the AMP clip path already enforces: the helper holds no
            # Supabase session, so the PAGE signs each object at dispatch. A
            # missing URL means an old page or a failed signing step, and both
            # must stop the job rather than convert a robot missing its geometry.
            raise ConvertError(
                "build_failed",
                f"mesh {rel!r} has no download URL attached. The editor signs each mesh when it "
                "dispatches a conversion; a bundle without one came from an older page.")
        _download(url, dest, what=f"mesh {rel}", note=note)
        want = str(m.get("sha256") or "").lower()
        if want:
            got = _sha256(dest)
            if got != want:
                raise ConvertError(
                    "build_failed",
                    f"mesh {rel!r} did not survive transfer (sha256 {got[:12]} != {want[:12]})")
    return urdf_path


def convert_asset(payload: Dict[str, Any], cfg: Dict[str, Any],
                  note: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Run the conversion. Returns the artifact's bytes and the versions.

    Synchronous and blocking on purpose — the caller runs it off the event loop.
    """
    robot_id = str(payload.get("robot_id") or "").strip()
    if not robot_id:
        raise ConvertError("build_failed", "convert-asset requires payload.robot_id")
    conf = payload.get("config")
    if not isinstance(conf, dict) or not isinstance(conf.get("converter"), dict):
        # U3: no reliance on converter defaults. A payload without an explicit
        # converter block would mean the artifact's shape depends on whatever
        # IsaacLab's defaults happen to be in this install — which is exactly
        # the unreproducible bundle U3 exists to prevent.
        raise ConvertError(
            "build_failed",
            "convert-asset requires an explicit `config.converter` block — U3 forbids relying "
            "on the converter's own defaults, because they differ between IsaacLab versions")

    py = isaac_python(cfg)

    ws = Path((cfg.get("workspace", {}) or {}).get("dir")
              or (_config.config_dir() / "workspace")).expanduser()
    base = ws / "conversions"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"convert_{_config._norm_path(robot_id)[-24:] or 'robot'}_",
                                 dir=str(base)))
    try:
        _note(note, "[helper] staging the bundle…")
        urdf_path = _stage(payload, root, note)

        out_dir = root / "usd"
        out_dir.mkdir(parents=True, exist_ok=True)
        # The three fields the HELPER owns, because only it knows where the
        # sandbox is. Everything else in `converter` came from the cloud and is
        # passed through untouched — see the note on _RUNNER.
        converter = dict(conf["converter"])
        converter["asset_path"] = str(urdf_path)
        converter["usd_dir"] = str(out_dir)
        converter["usd_file_name"] = converter.get("usd_file_name") or "robot.usd"

        spec_path = root / "convert_spec.json"
        spec_path.write_text(json.dumps({"converter": converter}, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        result_path = root / "convert_result.json"
        runner_path = root / "_run_converter.py"
        runner_path.write_text(_RUNNER, encoding="utf-8")

        _note(note, "[helper] launching IsaacLab's converter (Kit boots first — this is the slow part)…")
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        log_path = root / "convert.log"
        # HEARTBEAT, and it is load-bearing rather than cosmetic. The cloud side
        # times a request out after 90 s of SILENCE from this device — any frame
        # re-arms every pending request — and a conversion is silent for far
        # longer than that: Kit alone takes a minute or more to boot before the
        # converter does any work at all. Without a periodic frame the browser
        # would give up on a job that is running perfectly well, and the user
        # would start a second one on the same GPU.
        #
        # So: Popen + poll rather than subprocess.run, and a note every
        # HEARTBEAT_S carrying the elapsed time and whatever the converter last
        # printed — which is also the only progress a Kit boot can honestly show.
        started = time.monotonic()
        returncode = None
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    [py, str(runner_path), str(spec_path), str(result_path)],
                    cwd=str(root), env=env, stdout=log,
                    # Kit writes a great deal to stderr that is not an error;
                    # merging keeps the ordering that makes a real failure
                    # readable instead of interleaved from two buffers.
                    stderr=subprocess.STDOUT)
                beat = 0.0
                while True:
                    returncode = proc.poll()
                    if returncode is not None:
                        break
                    waited = time.monotonic() - started
                    if waited > CONVERT_TIMEOUT_S:
                        proc.kill()
                        proc.wait(timeout=30)
                        raise ConvertError(
                            "timeout",
                            f"the converter did not finish within {CONVERT_TIMEOUT_S}s and was stopped")
                    if waited - beat >= HEARTBEAT_S:
                        beat = waited
                        _note(note, f"[helper] converting… {int(waited)}s — {_last_line(log_path)}")
                    time.sleep(POLL_S)
        except ConvertError:
            raise
        except OSError as exc:
            raise ConvertError(
                "target_no_isaac",
                f"could not start the IsaacLab interpreter {py!r}: {exc}")

        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except Exception:  # noqa: BLE001 - a missing log must not mask the real error
            pass

        if not result_path.exists():
            raise ConvertError(
                "job_failed",
                f"the converter exited with code {returncode} without writing a result",
                [tail] if tail else None)
        res = json.loads(result_path.read_text(encoding="utf-8"))
        if not res.get("ok"):
            code = "target_no_isaac" if res.get("error") == "isaaclab_unavailable" else "job_failed"
            raise ConvertError(code, res.get("message") or "the converter failed",
                               [x for x in [res.get("trace"), tail] if x])

        usd = Path(res.get("usd_path") or (out_dir / converter["usd_file_name"]))
        if not usd.exists():
            raise ConvertError(
                "job_failed",
                f"the converter reported success but produced no file at {usd}",
                [tail] if tail else None)

        data = usd.read_bytes()
        digest = hashlib.sha256(data).hexdigest()

        # THE ARTIFACT DOES NOT COME BACK OVER THE LINK. A Cloudflare WebSocket
        # message is capped around 1 MB and a converted robot is comfortably
        # more, so returning the bytes would work on a toy and fail on every
        # real machine — the worst possible shape for a bug. It goes straight
        # to the user's OWN storage through a short-lived signed PUT the page
        # minted at dispatch, which is the same pattern the AMP clip path
        # already uses and the reason the helper needs no Supabase session.
        _upload_artifact(payload.get("upload"), data, usd.name, note)

        return {
            "ok": True,
            "artifact": usd.name,
            "bytes": len(data),
            "sha256": digest,
            "isaac_version": res.get("isaac_version"),
            "isaaclab_version": res.get("isaaclab_version"),
            "log_tail": tail[-2000:],
        }
    finally:
        # The sandbox is scratch: the artifact has been read into memory and is
        # about to be handed back. Leaving it would grow the workspace by a full
        # robot on every conversion, silently.
        shutil.rmtree(root, ignore_errors=True)
