# -*- coding: utf-8 -*-
"""Training subprocess runner (LH-P5, design §9).

Reproduces the desktop launch chain (`config.py:build_command` @819 /
`backend.py:_run` @513) faithfully — verified against the desktop source:

* **Launch** the ENGINE's own interpreter (NOT the helper's) on
  ``il_train_launcher.py`` with ``--task UnitPort-Custom-v0 --unitport_config
  <env-cfg> --log_dir <run> --headless`` (+ resume / robot-id / smoke overrides).
  iterations/seed/num_envs are baked into the compiled env-cfg (config.py:844);
  the launcher DOES accept ``--num_envs/--max_iterations`` as overrides, which we
  expose for short smoke runs via spec.
* **Env** (backend.py:520): ``PYTHONUNBUFFERED=1``, ``OMNI_KIT_ACCEPT_EULA=YES``,
  ``PYTHONIOENCODING=utf-8``. NO ``PYTHONPATH`` — the launcher self-injects its
  own ``parents[4]`` as the source root, so it MUST sit in a tree shaped like
  the desktop ``src/``. Locally that is the desktop checkout; remotely it is the
  payload we ship (``payload.py`` / §15.12), which mirrors that layout for
  exactly this reason. ``cwd`` = the Isaac Lab root.
* **Telemetry** (backend.py:57-114): parse ``Learning iteration N/M`` (progress),
  the ``[UnitPort][CMDMETRICS]`` line, RSL-RL metric-block ``key : value`` lines,
  the AMP box's two-valued ``Disc acc (policy/expert)`` line,
  ``Saving model`` / ``model_N.pt`` (checkpoint), and the completion sentinel
  ``[UnitPort] TRAINING_LOOP_DONE``. (There is NO ``[UnitPort][METRICS]`` marker.)
* **Results** (backend.py:644): on exit, disk-scan ``model_*.pt`` and register the
  highest-iteration one (push-results, LH-P6).

IMPORTANT (launcher boundary, il_train_launcher.py:559-601): the ``--unitport_config``
path MUST live under the configured ``PROJECTS_DIR`` (``~/.unitport_paths.ini``),
or the launcher exits 2 before training. So for Isaac runs the helper workspace
must sit under that projects tree (see `unitport config workspace <dir>`).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from . import lanes
from . import motions
from . import robot_model, robot_usd, payload, protocol, results
from . import startpoint
from . import policies
from .bundle import RETIRED_BACKENDS, MaterializedRun, retired_backend_error
from .config import now_iso
from .errors import RemoteError, RunError
from .protocol import Verb

# W1-3. Mirrors server_agent's own leftover-placeholder sweep, so one shape means
# one thing on both execution targets. An unfilled placeholder must fail LOUD:
# the launcher only WARNS about an unresolvable --load_run and then trains a
# fresh policy at exit 0.
_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z_]+\}\}")

# Real desktop telemetry markers (backend.py:57-114) — NOT [UnitPort][METRICS].
_ITER_RE = re.compile(r"[Ll]earning\s+[Ii]teration\s+(\d+)\s*/\s*(\d+)")
# RSL-RL throughput line ("Computation: 51492 steps/s (collection: …)") — the
# only fps source in a pure RSL-RL log; feeds the banner FPS tile (web NON_SERIES).
_FPS_RE = re.compile(r"(?:Computation:|Steps per second:)\s*([\d.]+)", re.IGNORECASE)
_CMDMETRICS_RE = re.compile(r"\[UnitPort\]\[CMDMETRICS\]\s*(?P<body>.+)")
_METRIC_LINE_RE = re.compile(r"^\s*([A-Za-z][\w ]*\w)\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")
# B4. The AMP box's discriminator line, which is the ONE telemetry line in an
# AMP run that nothing here could read. Everything else in that block is an
# ordinary `key: value` and reaches the chart through _METRIC_LINE_RE; this one
# carries TWO numbers under a key with parentheses and a slash in it
# (amp_on_policy_runner.py:1461), so the generic rule matches none of it and the
# most diagnostic number in AMP training stayed in the log text: a
# discriminator at 1.00/1.00 has won and the style reward has nothing left to
# say, one near 0.50/0.50 has stopped telling the policy from the reference.
#
# ANCHORED ON THE LABEL, not on "two numbers with a slash" — that shape is also
# the iteration header, which already has an owner (_ITER_RE), and a greedy rule
# would take it and stop the progress ring. `protocol/metric_lines.json` carries
# that exact case.
_DISC_ACC_RE = re.compile(
    r"Disc acc \(policy/expert\):\s*([-+]?\d*\.?\d+)\s*/\s*([-+]?\d*\.?\d+)\s*$")
# The AMP Task share schedule's state, one line per iteration (protocol/agent_schema.json shareRegex).
# The status is a word the generic rule cannot read; the frame carries it as a string the charts skip.
_SHARE_RE = re.compile(r"\[UnitPort\]\[SHARE\] status=([a-z_]+) stage=(\d+)\s*$")
_SAVED_RE = re.compile(r"(?:[Ss]aving\s+model\s+to|model_\d+\.pt)", re.IGNORECASE)
_DONE_SENTINEL = "[UnitPort] TRAINING_LOOP_DONE"


class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self._procs: Dict[str, Any] = {}  # subprocess.Popen | ssh.DetachedRemoteRun
        self._threads: Dict[str, threading.Thread] = {}
        # run_id -> {client, profile, remote_run_dir, host} for SSH-dispatched runs
        self._remote: Dict[str, Dict[str, Any]] = {}
        # run ids whose trainer printed TRAINING_LOOP_DONE. See `_finish`.
        self._loop_done: set = set()
        # run_id -> [motions.Clip]. Filled while BUILDING the remote command (the
        # clips have to be on disk before we can substitute their paths) and
        # consumed by start_remote a moment later, which is where a live SSH
        # connection exists to size-check and verify them.
        self._clip_plans: Dict[str, List[Any]] = {}
        # run_id -> the staged robot USD, and run_id -> (resolved .pt, name,
        # sha256). Same reason as `_clip_plans` directly above and stated once
        # there: the builder is where the file becomes real, `start_remote` a
        # moment later is where a live SSH session exists to size-check, upload
        # and verify it. The checkpoint entry holds the RESOLVED ORIGINAL path,
        # never a copy under `run_dir` — see `_launch_args`'s SSH arm for the
        # four scanners that would otherwise find it.
        self._usd_plans: Dict[str, Any] = {}
        self._ckpt_plans: Dict[str, Any] = {}
        # The policies a run reads (policies.FAMILIES), staged into the run dir:
        # {run_id: {need: {key: (path, sha)}}}.
        self._frozen_plans: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # Called as hook(run_id, status) once a run's `_finish` is over (run.json final,
        # results persisted). The Training Flow orchestrator waits on it (flow.py).
        self.on_finish: List[Any] = []
        # run_id -> the trainer's real argv, stashed by the builder. The guard
        # MUST read this and not the assembled command string: under docker the
        # whole trainer invocation is a single quoted argument to
        # `docker exec … bash -lc`, so shlex.split() of the command yields five
        # tokens and every --unitport_* flag disappears. Measured on the real box
        # (2026-08-09): a correctly-assembled AMP run was refused as "PPO argv".
        self._dispatch_argv: Dict[str, List[str]] = {}

    # --- lifecycle -----------------------------------------------------------
    def start(self, run: MaterializedRun) -> Dict[str, Any]:
        existing = self._procs.get(run.run_id)
        if existing and existing.poll() is None:
            raise RunError(f"run {run.run_id} is already active (pid {existing.pid})")
        self._emit_stage(run.run_id, "launch", "[helper] preparing the launch command…", 0.0)
        self._preflight(run)
        cmd, popen_kwargs = self._build(run)
        self._guard_amp(run, cmd)
        self._emit_stage(run.run_id, "launch",
                         "[helper] launching: " + " ".join(str(c) for c in cmd), 50.0)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **popen_kwargs,
            )
        except OSError as exc:
            raise RunError(f"failed to launch training subprocess: {exc}") from exc
        self._procs[run.run_id] = proc
        self._patch_run_json(run.run_dir, {"status": "running", "pid": proc.pid, "started_at": now_iso()})
        # The engine's own boot is the long part (Isaac spends minutes before it
        # prints anything). Saying so is the difference between a wait a user can
        # sit through and one that looks like a hang.
        self._emit_stage(run.run_id, "launch",
                         f"[helper] training process started (pid {proc.pid}) — waiting for the "
                         f"engine to boot; its first output can take a few minutes.", 100.0)
        t = threading.Thread(target=self._pump, args=(run, proc), daemon=True)
        t.start()
        self._threads[run.run_id] = t
        return {"run_id": run.run_id, "pid": proc.pid, "backend": run.backend}

    def _preflight(self, run: MaterializedRun,
                   served: "Optional[List[str]]" = None,
                   served_target: str = "", where: str = "this machine") -> None:
        """Refuse a run this machine cannot honour, BEFORE anything is started.

        The two facts checked here were both being produced and read by nobody.
        A bundle compiled against an Isaac Lab version this machine does not
        have used to surface as an ImportError several minutes into the run --
        after the GPU was busy and, on a platform node, after the meter had
        started. A bundle compiled for an engine this machine cannot run
        surfaced later than that, or not at all.

        ABSENCE IS NOT A MISMATCH. A machine that has not been told which Isaac
        Lab it has reports nothing, and nothing is refused on that basis. The
        message says so, so an operator can tell "not checked" from "checked and
        fine" -- the distinction this repo keeps losing.
        """
        args = ((run.spec or {}).get("launch") or {}).get("args") or []
        if not (run.spec or {}).get("robot_usd") or robot_usd.PLACEHOLDER not in args:
            raise RunError("Training requires a verified robot USD from your storage: no reference "
                           "or {{ROBOT_USD}} launch argument. Prepare the robot and compile again.")
        if (run.spec or {}).get("robot_model"):
            raise RunError("Training-time MJCF conversion is forbidden: convert the robot "
                           "to USD in your storage before starting the run.")
        spec = run.spec or {}
        want_solver = str(spec.get("solver") or "").strip().lower()
        want_target = str(spec.get("isaac_lab_target") or "").strip().lower()
        if not (want_solver or want_target):
            return  # a bundle from before the dispatch carried either

        # WHAT THE TARGET MACHINE CAN RUN, declared the same way as the version.
        # Both engines live inside one Isaac Lab install, but only PhysX needs
        # the Kit runtime — a kit-less install serves Newton and cannot serve
        # PhysX, and nothing here can tell which it has without booting Isaac.
        # So it is declared, with "both" as the default: the default must not be
        # a refusal, or the gate could never be adopted.
        #
        # The LOCAL lane reads this machine's own config; the SSH lane is handed
        # the remote target's declaration by its caller, because the local
        # install says nothing about a machine on the other end of an SSH
        # session — answering from it would be worse than not checking.
        if served is None:
            from . import config as _config

            _cfg = _config.load_config()
            entry = ((_cfg.get("installs") or {}).get("isaac_lab") or {})
            # Measured (capabilities.detect_isaac_lab) first; a declaration only where nothing was measured.
            from .capabilities import detect_isaac_lab as _detect
            served_target = str(_detect(_cfg).get("generation") or entry.get("target") or "").strip()
            declared = entry.get("engines")
            if isinstance(declared, str):
                declared = [x.strip() for x in declared.replace(",", " ").split()
                            if x.strip()]
            served = [str(x).strip().lower() for x in (declared or [])]
        served = [x for x in (served or []) if x] or ["newton", "physx"]
        served_target = str(served_target or "").strip().lower()

        # The rule lives in the payload this wheel already ships, so the node
        # and the compiler cannot come to two opinions about the same bundle.
        # It is not on `sys.path` (the payload is MOUNTED into the trainer, not
        # imported by the daemon), so it is loaded from its own file by path --
        # not re-implemented here, which is the whole point.
        from . import payload as _payload

        try:
            import importlib.util as _ilu

            mod_path = _payload.local_dir() / "application" / "training" / "solver.py"
            _sp = _ilu.spec_from_file_location("_up_solver_rule", mod_path)
            _mod = _ilu.module_from_spec(_sp)          # type: ignore[arg-type]
            _sp.loader.exec_module(_mod)               # type: ignore[union-attr]
            assert_bundle_runnable = _mod.assert_bundle_runnable
        except Exception as exc:  # noqa: BLE001
            # A build with no payload cannot run anything anyway, and
            # `payload.local_dir()` says so far better than this gate could.
            raise RunError(
                f"cannot read this build's training payload to check whether "
                f"this machine can run the bundle: {exc}") from exc

        try:
            assert_bundle_runnable({"solver": want_solver,
                                    "isaac_lab_target": want_target},
                                   served_solvers=served,
                                   served_target=served_target or None)
        except Exception as exc:  # noqa: BLE001
            raise RunError(str(exc)) from exc

        if want_target and not served_target:
            self._emit_stage(
                run.run_id, "launch",
                f"[helper] this run was compiled for Isaac Lab generation {want_target}. "
                f"{where} did not report which Isaac Lab it has, so that was NOT "
                f"verified. Run Test on the server (or `unitport doctor` here) "
                f"and it will be checked before every run.", 10.0)

    def stop(self, run_id: str) -> bool:
        proc = self._procs.get(run_id)
        if not proc or proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True

    # --- remote execution over SSH (bind cloud server, §15, LH-D7) -----------
    def test_compute_target(self, creds: Dict[str, Any]) -> Dict[str, Any]:
        """SSH-doctor a bound cloud server (the real "Test connection"). Pure
        probe; the caller persists the discovered profile for later dispatch."""
        from . import ssh

        return ssh.doctor(creds)

    def start_remote(self, run: MaterializedRun, target_id: str, creds: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a materialized run to a bound cloud server: SSH in, SFTP the
        run dir over, launch the trainer remotely, and stream its telemetry back
        exactly as a local run. The helper is the middleman — it holds the live
        SSH session and relays; the GPU box just runs the fixed launcher."""
        from . import config as _config
        from . import ssh

        existing = self._procs.get(run.run_id)
        if existing and existing.poll() is None:
            raise RunError(f"run {run.run_id} is already active")
        profile = _config.get_remote_target(target_id, self.ctx.cfg)
        if not profile:
            raise RemoteError(
                "this cloud server hasn't been probed yet — run Test connection first "
                "(it discovers the remote python / Isaac launcher)."
            )
        # The execution SHAPE (transport / runtime / container / isaaclab path)
        # comes from the credential release, not the cached probe: it is what the
        # user has configured right now, and it decides whether the trainer runs
        # on the host or inside a container.
        shape = {
            "transport": str(creds.get("transport") or "direct"),
            "runtime": str(creds.get("runtime") or "native"),
            "container_name": creds.get("container_name"),
            "isaaclab_path": creds.get("isaaclab_path"),
        }
        # The REMOTE machine's own declaration, never this one's. Absent means
        # "has not said", which refuses nothing and is reported as unverified.
        self._preflight(
            run,
            served=[x.strip().lower() for x in
                    str(creds.get("isaaclab_engines")
                        or (profile or {}).get("isaaclab_engines") or "")
                    .replace(",", " ").split() if x.strip()] or None,
            served_target=str((profile or {}).get("isaac_lab_target") or ""),
            where="this cloud server")
        host = str(creds.get("host") or "")
        user = str(creds.get("username") or "root")
        connect = self._remote_connector(target_id)
        # Narrate from here on. Everything below can take tens of seconds — a
        # tunnel, a handshake, a multi-hundred-MB upload — and used to happen in
        # total silence, so a slow dispatch and a wedged one looked the same.
        note = lambda m: self._emit_log(run.run_id, m)  # noqa: E731
        rt = str(shape.get("runtime") or "native")
        note("[helper] target %s: %s runtime%s" % (
            target_id, rt,
            (" (container '%s')" % shape.get("container_name")) if rt == "docker" else ""))
        # CONNECT FIRST: the remote paths are derived below and `~` can only be
        # resolved against the real remote home, which needs a session. Building
        # them before connecting is what let a literal `~` reach both SFTP and a
        # shell-quoted redirect (see ssh.expand_home for the full failure).
        client = ssh.connect(creds, note=note)
        # The plaintext credential has done its one job. Drop it here rather than
        # carrying it for the length of a multi-hour run — a later reconnect
        # re-fetches from the relay (§15.4), which is also what makes the audit
        # trail meaningful.
        try:
            creds.clear()
        except Exception:  # noqa: BLE001
            pass
        workspace = ssh.expand_home(client, self._remote_workspace(profile))
        remote_run_dir = f"{workspace}/training/runs/{run.backend}/{run.run_id}"
        note(f"[helper] remote workspace: {workspace}")
        # Builds the command AND materializes any motion clips into the local run
        # dir, so they ride along with the run-dir upload below (design §1: one
        # staging mechanism, not two).
        command, env, cwd, pre, post, stop_extra = self._build_remote(run, profile, remote_run_dir, shape)
        clips = self._clip_plans.pop(run.run_id, None) or []
        # The builder's own argv, never the assembled command string (see
        # _dispatch_argv). shlex.split is only the fallback for a builder that
        # does not stash one.
        self._guard_amp(run, self._dispatch_argv.pop(run.run_id, None) or shlex.split(command))
        try:
            if (clips or self._usd_plans.get(run.run_id) or self._ckpt_plans.get(run.run_id)
                    or self._frozen_plans.get(run.run_id)):
                # BEFORE any bytes move (§5). Under docker this checks two
                # filesystems: the host's, and the container's — `docker cp`
                # copies into a routinely separate overlay, and a host-only check
                # would let the copy fail after the whole upload had completed.
                motions.preflight_disk(
                    client, need_bytes=self._staged_bytes(run, clips), host_dir=remote_run_dir,
                    shape=shape, container_parent="/tmp", note=note)
            # Reclaim scratch space left by runs that died before their own
            # cleanup could run. Piggybacks on this connection (§8) and never
            # blocks the run it is riding along with.
            try:
                motions.reap_orphans(client, workspace, note=note)
            except Exception as exc:  # noqa: BLE001
                self._emit_log(run.run_id, f"[helper] orphan cleanup skipped: {exc}")
            self._emit_stage(run.run_id, "upload",
                             f"[helper] uploading run to {user}@{host}:{remote_run_dir} …", 0.0)
            # `note` cloud-only here: the local end shows the live bar instead,
            # and a bar plus its own text transcript on one terminal is noise.
            n = ssh.sftp_put_dir(
                client, run.run_dir, remote_run_dir,
                note=lambda m: self._emit_log(run.run_id, m, local=False),
                stat=self._transfer_stat(run.run_id, "run dir"))
            usd = self._usd_plans.get(run.run_id)
            ckpt = self._ckpt_plans.get(run.run_id)
            if usd is not None:
                robot_usd.verify_and_repair(
                    client, f"{remote_run_dir}/{robot_usd.ROBOT_DIR}",
                    usd.name, robot_usd._digest(usd)[0], usd, note=note)
            if ckpt is not None:
                # The seed is NOT in the run dir the SFTP walk just uploaded — it
                # is sent from wherever `startpoint.resolve` found it, straight
                # into <remote_run_dir>/_ckpt. Keeping it out of the local run dir
                # is what stops four checkpoint scanners from reading somebody
                # else's starting weights as this run's output.
                pt, name, sha = ckpt
                cdir = f"{remote_run_dir}/{lanes.CKPT_DIR}"
                # A seed fetched from the library was staged into this run dir's
                # `_ckpt` scratch, so the walk above already put it at `cdir`.
                if pt.parent != run.run_dir / lanes.CKPT_DIR:
                    self._emit_stage(run.run_id, "upload",
                                     f"[helper] sending the resume checkpoint ({pt.stat().st_size / 1e6:.0f} MB) …",
                                     0.0)
                    ssh.sftp_put_file(client, pt, f"{cdir}/{name}",
                                      stat=self._transfer_stat(run.run_id, "checkpoint"))
                ssh.sftp_put_text(client, f"{sha}  {name}\n", f"{cdir}/{motions.SUMS_FILE}")
                got = motions.remote_digests(client, cdir, [name])
                if got.get(name, "") != sha:
                    raise RemoteError(
                        "the resume checkpoint failed verification on the remote host "
                        "— refusing to start. Resuming from a truncated policy is a run "
                        f"that trains, finishes and means nothing. local {sha[:16]}… "
                        f"remote {(got.get(name) or '(could not hash)')[:16]}…")
                note("[helper] verified the resume checkpoint on the remote (sha256 match).")
            for need, frozen in (self._frozen_plans.get(run.run_id) or {}).items():
                # Staged inside the run dir, so the walk above carried them; prove the bytes landed.
                fam = policies.FAMILIES[need]
                fdir = f"{remote_run_dir}/{fam['dir']}"
                rels = {k: f"{k}/{p.name}" for k, (p, _sha) in frozen.items()}
                got = motions.remote_digests(client, fdir, list(rels.values()))
                bad = [k for k, (_p, sha) in frozen.items() if got.get(rels[k], "") != sha]
                if bad:
                    raise RemoteError(
                        "the %s %s failed verification on the remote host — refusing to "
                        "start a run that would read weights nobody chose." % (fam["noun"], ", ".join(bad)))
                note("[helper] verified the %s on the remote (sha256 match)." % fam["plural"])
            if clips:
                # The clips arrived inside the run dir; prove it before launching.
                # A truncated clip trains to completion against a corrupted expert
                # distribution — the failure never announces itself (§6/§7).
                motions.verify_and_repair(
                    client, f"{remote_run_dir}/{motions.MOTIONS_DIR}", clips, note=note)
            # Ship the launcher WITH the run (§15.12). It goes inside the run
            # directory rather than to some shared location for two reasons: the
            # docker path already copies the run dir into the container, so the
            # payload rides along with no second mechanism; and each run then
            # carries the launcher matching the helper that compiled it, so a
            # helper upgrade can never leave a stale launcher behind on the box.
            pn = ssh.sftp_put_dir(client, payload.local_dir(),
                                  f"{remote_run_dir}/{payload.REMOTE_SUBDIR}",
                                  stat=self._transfer_stat(run.run_id, "launcher"))
            # …and the one file the payload cannot carry, because its contents
            # depend on where the trainer will see this run (host path vs the
            # in-container one). Without it the launcher aborts with
            # "USER_CONFIG_DIR not configured" — a stock image has no
            # ~/.unitport_paths.ini, that file is written by the desktop
            # installer. See payload.system_ini.
            work_dir = (self._container_run_dir(run)
                        if str(shape.get("runtime") or "native") == "docker" else remote_run_dir)
            ssh.sftp_put_text(client, payload.system_ini(work_dir),
                              f"{remote_run_dir}/{payload.REMOTE_SUBDIR}/{payload.SYSTEM_INI_REL}")
            from . import term as _t
            _t.bar_done()
            self._emit_stage(
                run.run_id, "upload",
                f"[helper] uploaded {n} run file(s) + {pn} launcher file(s) "
                f"(UnitPort {payload.version_stamp()}) — the server needs nothing installed.",
                100.0)
            self._emit_stage(run.run_id, "launch", "[helper] remote: " + command, 0.0)
            proc = ssh.DetachedRemoteRun(
                connect, remote_run_dir, command, env=env, cwd=cwd, client=client,
                pre=pre, post=post, stop_extra=stop_extra,
                note=note, diag_extra=self._launch_diagnostics(shape),
            )
        except Exception:
            ssh.close(client)
            # A dispatch that never started leaves nothing behind: the clips are
            # run scratch, and a retry re-fetches them (there is no cache — §2).
            motions.cleanup_local(run.run_dir)
            raise
        self._emit_log(
            run.run_id,
            f"[helper] remote training detached (pid {proc.pid}) — it keeps running on "
            f"{host} even if this machine drops off the network.",
        )
        self._procs[run.run_id] = proc
        self._remote[run.run_id] = {
            "proc": proc,
            "remote_run_dir": remote_run_dir,
            "host": host,
            "target_id": target_id,
            "shape": shape,
        }
        self._patch_run_json(
            run.run_dir,
            {"status": "running", "remote": True, "remote_host": host,
             "remote_run_dir": remote_run_dir, "remote_target_id": target_id,
             "remote_pid": proc.pid, "remote_shape": shape, "started_at": now_iso()},
        )
        t = threading.Thread(target=self._pump_remote, args=(run, proc), daemon=True)
        t.start()
        self._threads[run.run_id] = t
        return {"run_id": run.run_id, "remote": True, "host": host,
                "remote_run_dir": remote_run_dir, "pid": proc.pid}

    def _remote_connector(self, target_id: str):
        """Build the reconnect callable handed to DetachedRemoteRun. Each call
        fetches the credential fresh from the relay and drops the plaintext as
        soon as paramiko has consumed it — the helper never holds a long-lived
        copy, which is the whole point of keeping the vault server-side."""
        ctx = self.ctx

        def _connect():
            from . import compute
            from . import ssh

            creds = compute.fetch_target_secret(str(target_id), ctx.cfg)
            try:
                return ssh.connect(creds)
            finally:
                try:
                    creds.clear()
                except Exception:  # noqa: BLE001
                    pass

        return _connect

    def _pump_remote(self, run: MaterializedRun, proc) -> None:
        rc = self._stream_lines(run, proc)
        # Bring the finished checkpoint home so the existing results/finalize path
        # (disk scan under run_dir) works unchanged.
        if rc == 0:
            try:
                self._remote_collect(run)
            except RemoteError as exc:
                self._emit_log(run.run_id, f"[helper] could not pull remote results: {exc}")
        # Runs on BOTH outcomes and strictly after the checkpoint pull: a failed
        # run leaves the same scratch behind as a successful one, on a machine we
        # do not own (§8).
        self._remote_cleanup(run)
        self._finish(run, rc)
        self._remote.pop(run.run_id, None)
        try:
            proc.close()
        except Exception:  # noqa: BLE001
            pass

    def _remote_collect(self, run: MaterializedRun) -> None:
        from . import ssh

        info = self._remote.get(run.run_id)
        if not info:
            return
        self._emit_log(run.run_id, "[helper] pulling trained checkpoint back from the remote…")
        # client() reconnects if the observing link dropped during the run — the
        # checkpoint is the thing the user paid GPU-hours for, so a blip at the
        # finish line must not lose it.
        client = info["proc"].client()
        pulled = ssh.sftp_pull_models(client, info["remote_run_dir"], run.run_dir)
        self._emit_log(run.run_id, f"[helper] pulled {len(pulled)} file(s) from the remote run dir.")

    def _remote_cleanup(self, run: MaterializedRun) -> None:
        """Drop the transient payload (clips + shipped launcher) on the remote and
        the clip copy here. Checkpoints, metrics and run.log stay on both sides."""
        info = self._remote.get(run.run_id)
        note = lambda m: self._emit_log(run.run_id, m)  # noqa: E731
        if info:
            try:
                motions.cleanup_remote(
                    info["proc"].client(), info["remote_run_dir"],
                    shape=info.get("shape") or {},
                    container_run_dir=self._container_run_dir(run), note=note)
            except Exception as exc:  # noqa: BLE001 - a finished run must not fail on tidy-up
                self._emit_log(run.run_id, f"[helper] remote cleanup skipped: {exc}")
        # The LOCAL copy is dropped at the end of _finish instead of here, so the
        # policy finalizer still sees a complete run dir while it works.

    @staticmethod
    def _remote_workspace(profile: Dict[str, Any]) -> str:
        return str(profile.get("workspace") or "~/unitport-runs").rstrip("/")

    def _remote_run_dir(self, profile: Dict[str, Any], run: MaterializedRun) -> str:
        """UNEXPANDED — may still contain a leading `~`. start_remote resolves it
        against the real remote home (ssh.expand_home) once it has a session;
        nothing may hand this straight to SFTP or to a quoted shell path."""
        return f"{self._remote_workspace(profile)}/training/runs/{run.backend}/{run.run_id}"

    # A remote build returns: (command, env, cwd, pre[], post[], stop_extra)
    #   command  — the trainer invocation, already runtime-wrapped
    #   env/cwd  — HOST-level only (empty for docker; those go inside the container)
    #   pre/post — host-level staging around the run (docker cp in / out)
    #   stop_extra — an extra kill for runtimes where signals do not pass through
    RemoteBuild = Tuple[str, Dict[str, str], Optional[str], List[str], List[str], Optional[str]]

    def _build_remote(self, run: MaterializedRun, profile: Dict[str, Any], remote_run_dir: str,
                      shape: Dict[str, Any]) -> "Runner.RemoteBuild":
        # W1-3: OR, never replace. `resume_checkpoint` is a DOCUMENTED field of
        # the receive-bundle envelope (bundle.py) with no web writer;
        # `launch.resume` is what the cloud sends today. Dropping either half
        # lets a resume bundle onto the SSH path, where the .pt does not exist.
        if (run.spec or {}).get("resume_checkpoint"):
            # ONLY the legacy half. `launch.resume` is now delivered (the seed is
            # uploaded to <remote_run_dir>/_ckpt), but `resume_checkpoint` is a
            # DOCUMENTED envelope field with no writer anywhere (bundle.py), and
            # a bundle carrying it emits NO checkpoint placeholders — so
            # tolerating it would drop the resume intent silently and train a
            # fresh policy at exit 0.
            raise RemoteError(
                "this bundle carries the legacy `resume_checkpoint` field, which nothing "
                "produces and which arrives without the checkpoint arguments. Reload the "
                "canvas and press Run again."
            )
        if run.backend == "isaac_lab":
            return self._build_isaac_remote(run, profile, remote_run_dir, shape)
        if run.backend in RETIRED_BACKENDS:
            raise RemoteError(retired_backend_error(run.backend, what="run"))
        raise RemoteError(f"no remote launch recipe for backend {run.backend!r}")

    @staticmethod
    def _container_run_dir(run: MaterializedRun) -> str:
        """Where the run lives INSIDE the container. Deliberately not the host
        path: nothing guarantees the host run dir is mounted, so we copy in and
        out rather than assume a shared filesystem."""
        return f"/tmp/unitport/{run.run_id}"

    def _wrap_runtime(self, shape: Dict[str, Any], inner: str, cwd: Optional[str],
                      env: Dict[str, str]) -> Tuple[str, Dict[str, str], Optional[str]]:
        """Place the trainer where it actually lives. For docker, cwd and env
        must travel INSIDE `docker exec` (a host-level `cd`/`env` would apply to
        the wrong filesystem and the wrong process), so they fold into the inner
        command and the host-level pair comes back empty."""
        from . import ssh

        if str(shape.get("runtime") or "native") != "docker":
            return inner, env, cwd
        parts = []
        if cwd:
            parts.append("cd %s" % shlex.quote(cwd))
        envp = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
        parts.append(("env " + envp + " " if envp else "") + inner)
        return ssh.in_runtime(shape, " && ".join(parts)), {}, None

    def _launch_diagnostics(self, shape: Dict[str, Any]) -> Optional[str]:
        """Runtime-specific evidence to collect when a launch produced no pid.

        Under docker the single most likely cause is the container not being
        up — and `docker exec` against a stopped container fails so early that
        nothing else in the run dir shows why. `docker ps -a` answers it
        outright, so it is worth the one extra line in the same probe.
        """
        if str(shape.get("runtime") or "native") != "docker":
            return None
        c = shlex.quote(str(shape.get("container_name") or ""))
        return ("echo '--- container ---'; docker ps -a --filter name=" + c +
                " --format '{{.Names}}\t{{.Status}}' 2>&1 | head -n 5; "
                "docker version --format '{{.Server.Version}}' 2>&1 | head -n 1")

    def _staged_bytes(self, run: MaterializedRun, clips) -> int:
        """Every transient this dispatch will put on the remote.

        Counting only the clips understated the need by up to 2 GB of USD plus a
        multi-hundred-MB checkpoint, and `preflight_disk` is the only thing
        between that and a half-uploaded run on a full disk."""
        total = motions.total_bytes(clips) if clips else 0
        usd = self._usd_plans.get(run.run_id)
        if usd is not None:
            try:
                total += usd.stat().st_size
            except OSError:
                pass
        ckpt = self._ckpt_plans.get(run.run_id)
        if ckpt is not None:
            try:
                total += ckpt[0].stat().st_size
            except OSError:
                pass
        for frozen in (self._frozen_plans.get(run.run_id) or {}).values():
            for p, _sha in frozen.values():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def _ckpt_container_verify(self, shape: Dict[str, Any],
                               run: MaterializedRun) -> List[str]:
        """`sha256sum -c` on the staged seed after `docker cp`, mirroring the
        clip and USD checks. Written here rather than in `startpoint` because the
        seed has no module of its own and the manifest is written by the same
        upload that puts the file there."""
        from .ssh import in_runtime
        if str(shape.get("runtime") or "native") != "docker":
            return []
        d = shlex.quote(str(PurePosixPath(self._container_run_dir(run)) / lanes.CKPT_DIR))
        inner = ("cd " + d + " && { sha256sum -c --quiet " + motions.SUMS_FILE + " || "
                 "{ chmod -R a+rX . && sha256sum -c --quiet " + motions.SUMS_FILE + "; }; }")
        return [in_runtime(shape, inner)]

    def _docker_stage(self, shape: Dict[str, Any], run: MaterializedRun,
                      remote_run_dir: str, verify_motions: bool = False,
                      verify_robot: bool = False, verify_ckpt: bool = False,
                      verify_frozen: Tuple[str, ...] = ()
                      ) -> Tuple[List[str], List[str], Optional[str]]:
        """docker cp the run in before launch and the artifacts back out after,
        so the existing SFTP pull + disk-scan results path works unchanged."""
        from . import ssh

        if str(shape.get("runtime") or "native") != "docker":
            return [], [], None
        c = shlex.quote(str(shape.get("container_name") or ""))
        cdir = shlex.quote(self._container_run_dir(run))
        host = shlex.quote(remote_run_dir)
        pre = [
            f"docker exec {c} mkdir -p {cdir}",
            f"docker cp {host}/. {c}:{cdir}/",
        ]
        if verify_motions:
            # `docker cp` is the second move of these bytes, and the copy's owner
            # inside the container is not necessarily readable by the trainer.
            # Both are checked HERE, after the copy and before the trainer starts
            # — build_launch_script gives every `pre` line `|| exit 98`, so a bad
            # clip aborts the run with the reason in run.log instead of quietly
            # training against it (training_design.md §6).
            pre += motions.container_verify_commands(shape, self._container_run_dir(run))
        if verify_robot:
            pre += robot_usd.container_verify_commands(shape, self._container_run_dir(run))
        if verify_ckpt:
            # Same reason, and here it is the difference between resuming from the
            # policy the operator chose and resuming from a truncated file that
            # `torch.load` may accept.
            pre += self._ckpt_container_verify(shape, run)
        for need in verify_frozen:
            pre += policies.container_verify_commands(shape, self._container_run_dir(run), need)
        # Drop the control files from the CONTAINER copy before copying back.
        # `pre` copies the whole host run dir in, run.log included — at that
        # moment it is empty. The trainer then writes to the HOST's run.log
        # (its stdout is redirected there), so the container's copy stays the
        # empty snapshot. Copying the directory back wholesale therefore
        # OVERWRITES the finished run's log with a zero-byte file: every docker
        # run lost its entire log, and a failed one became undiagnosable.
        # Measured on the real box 2026-08-09 — it ate the first AMP run's log.
        junk = " ".join(shlex.quote(f"{self._container_run_dir(run)}/{n}")
                        for n in (ssh.LOG_NAME, ssh.PID_NAME, ssh.EXIT_NAME, ssh.LAUNCH_SCRIPT))
        # …and the run SCRATCH, for a bigger reason than tidiness: `_motions` is
        # up to 2 GB and `_ckpt` a few hundred MB, and both ALREADY round-tripped
        # back over `docker cp` on every containerised run before being deleted
        # again by `cleanup_remote`. They are inputs; nothing downstream reads
        # them from the copy-back, and `_ckpt` in particular must never reach the
        # host run dir, where four checkpoint scanners would find the seed.
        scratch = " ".join(shlex.quote(f"{self._container_run_dir(run)}/{d}")
                           for d in lanes.TRANSIENT_DIRS)
        post = [f"docker exec {c} rm -f {junk}",
                f"docker exec {c} rm -rf {scratch}",
                f"docker cp {c}:{cdir}/. {host}/"]
        # `docker exec` does not reliably forward a signal to the process inside,
        # so stopping also reaches in by the run id we put on the command line.
        stop_extra = f"docker exec {c} pkill -TERM -f {shlex.quote(run.run_id)} || true"
        return pre, post, stop_extra

    def _build_isaac_remote(self, run: MaterializedRun, profile: Dict[str, Any], remote_run_dir: str,
                            shape: Dict[str, Any]) -> "Runner.RemoteBuild":
        py = profile.get("python")
        if not py:
            raise RemoteError("remote python not known — run Test connection to probe the server first")
        docker = str(shape.get("runtime") or "native") == "docker"
        work_dir = self._container_run_dir(run) if docker else remote_run_dir
        # WE supply the launcher (§15.12) — never a copy that happens to be on
        # the box. Using a remote copy would risk a launcher from a different
        # UnitPort version than the one that compiled this env-cfg.
        launcher = payload.remote_launcher(work_dir)
        cloud = self._launch_args(run, work_dir, lane=lanes.LANE_SSH)
        args = cloud if cloud is not None else [
            "--task", "UnitPort-Custom-v0",
            "--unitport_config", f"{work_dir}/{PurePosixPath(str(run.config_file).replace(os.sep, '/')).name}",
            "--log_dir", work_dir,
            "--headless",   # remote boxes have no display, ever
        ]
        if cloud is None:
            if run.spec.get("robot_sku"):
                args += ["--unitport_robot_sku", str(run.spec["robot_sku"])]
            if run.spec.get("robot_family"):
                args += ["--unitport_robot_family", str(run.spec["robot_family"])]
            args += self._smoke_overrides(run.spec)
        self._dispatch_argv[run.run_id] = list(args)
        il_path = str(shape.get("isaaclab_path") or profile.get("isaac_lab_path") or "").strip()
        cwd = il_path or str(PurePosixPath(str(launcher)).parent)
        # Prefer the tree's own entry point when the probe found it: Isaac Lab
        # scripts are meant to run under `isaaclab.sh -p`, which selects Isaac
        # Sim's bundled interpreter and fixes up the working-directory
        # assumptions its log paths depend on. Fall back to the discovered
        # interpreter when there is no isaaclab.sh (a bare UnitPort stack).
        if profile.get("isaaclab_sh") and il_path:
            head = "%s -p %s" % (shlex.quote(str(PurePosixPath(il_path) / "isaaclab.sh")), shlex.quote(str(launcher)))
        else:
            head = "%s %s" % (shlex.quote(str(py)), shlex.quote(str(launcher)))
        inner = head + " " + " ".join(shlex.quote(a) for a in args)
        env = {"PYTHONUNBUFFERED": "1", "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONIOENCODING": "utf-8"}
        command, host_env, host_cwd = self._wrap_runtime(shape, inner, cwd, env)
        pre, post, stop_extra = self._docker_stage(
            shape, run, remote_run_dir,
            verify_motions=bool(self._clip_plans.get(run.run_id)),
            verify_robot=bool(self._usd_plans.get(run.run_id)),
            verify_ckpt=bool(self._ckpt_plans.get(run.run_id)),
            verify_frozen=tuple(self._frozen_plans.get(run.run_id) or ()))
        return command, host_env, host_cwd, pre, post, stop_extra

    # --- T1: re-adopt a remote run after the helper restarted (§15.10) -------
    def reattach_remote(self, run: MaterializedRun, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A remote run is detached on purpose, so it keeps training while the
        helper is down. On restart we re-adopt it from what run.json recorded
        instead of leaving the user staring at a run that is alive but invisible.

        Returns None when there is nothing to adopt (already finished, or the
        process is gone) — the caller then leaves the persisted state alone."""
        from . import ssh

        target_id = meta.get("remote_target_id")
        remote_run_dir = meta.get("remote_run_dir")
        pid = meta.get("remote_pid")
        if not (target_id and remote_run_dir and pid):
            return None
        if self._procs.get(run.run_id) is not None:
            return None
        shape = meta.get("remote_shape") or {}
        connect = self._remote_connector(str(target_id))
        proc = ssh.DetachedRemoteRun(
            connect, str(remote_run_dir), "", attach_pid=int(pid),
            stop_extra=(f"docker exec {shlex.quote(str(shape.get('container_name') or ''))} "
                        f"pkill -TERM -f {shlex.quote(run.run_id)} || true")
            if str(shape.get("runtime") or "native") == "docker" and shape.get("container_name") else None,
            note=lambda m: self._emit_log(run.run_id, m),
        )
        if not proc.alive():
            proc.close()
            return None
        # Skip what we already streamed before the restart — replaying hours of
        # log into the canvas would be worse than useless.
        proc.seek_to_end()
        self._procs[run.run_id] = proc
        self._remote[run.run_id] = {
            "proc": proc, "remote_run_dir": str(remote_run_dir),
            "host": meta.get("remote_host") or "", "target_id": str(target_id),
            "shape": shape,
        }
        self._emit_log(run.run_id, f"[helper] re-attached to the remote run still training on "
                                   f"{meta.get('remote_host') or 'your server'} (pid {pid}).")
        t = threading.Thread(target=self._pump_remote, args=(run, proc), daemon=True)
        t.start()
        self._threads[run.run_id] = t
        return {"run_id": run.run_id, "remote": True, "reattached": True, "pid": int(pid)}

    # --- sim2sim local review (start-sim verb, simulation_design.md §4) ----------
    # engine (wire name) -> installs.<key> that provides its interpreter/launcher
    _SIM_ENGINES = {"mujoco": "mujoco", "isaac_sim": "isaac_lab"}

    def start_sim(
        self,
        run: MaterializedRun,
        engine: str,
        scene_id: str,
        policy_ref: Optional[str] = None,
        stream_sid: str = "",
        model_mjcf: str = "",
        joint_names: Optional[Dict[str, str]] = None,
        model_source: Optional[Dict[str, Any]] = None,
        scene_instance: Optional[Dict[str, Any]] = None,
        body_names: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        existing = self._procs.get(run.run_id)
        if existing and existing.poll() is None:
            raise RunError(f"sim {run.run_id} is already active (pid {existing.pid})")
        cmd, popen_kwargs = self._build_sim(run, engine, scene_id, policy_ref, model_mjcf, joint_names, model_source,
                                            scene_instance, body_names)
        listener = None
        if stream_sid:
            if engine != "mujoco":
                raise RunError("streamed sim review is mujoco-only today "
                               "(isaac_sim opens its own window)")
            # Loopback ONLY, ephemeral port, bound by us and handed to the child.
            # Nothing listens on an external interface and no new credential is
            # introduced — the child simply dials back (simulation_design.md §8.7).
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            cmd = list(cmd) + ["--stream-connect", f"127.0.0.1:{listener.getsockname()[1]}"]
        self._emit_log(run.run_id, "[helper] launching viewer: " + " ".join(str(c) for c in cmd))
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **popen_kwargs,
            )
        except OSError as exc:
            raise RunError(f"failed to launch sim viewer subprocess: {exc}") from exc
        self._procs[run.run_id] = proc
        self._patch_run_json(
            run.run_dir,
            {"status": "sim_running", "pid": proc.pid, "started_at": now_iso(), "sim_engine": engine},
        )
        t = threading.Thread(target=self._pump_sim, args=(run, proc), daemon=True)
        t.start()
        self._threads[run.run_id] = t
        if listener is not None:
            threading.Thread(target=self._pump_stream,
                             args=(run, proc, listener, stream_sid), daemon=True).start()
        return {"run_id": run.run_id, "pid": proc.pid, "engine": engine,
                "stream": bool(stream_sid), "sid": stream_sid or None}

    def _pump_stream(self, run, proc, listener, sid: str) -> None:
        """Forward the child's state frames to the cloud as `sim-stream` events.

        The physics lives in the SUBPROCESS, so this thread only relays: the
        fire-hose never enters the helper's asyncio loop, which is the structural
        half of the anti-starvation design (SP-D7 ⑤ / §8.6 layer 1).

        The lane is depth-1 latest-wins: physics state is last-value-wins and a
        backlog is worthless — but every drop is COUNTED and rides out on the
        next frame, never silently swallowed.
        """
        sess = self.ctx.streams.get(sid) if hasattr(self.ctx, "streams") else None
        conn = None
        try:
            listener.settimeout(30)
            conn, _ = listener.accept()
            conn.settimeout(0.5)
            if sess is not None:
                def _stop():
                    try:
                        conn.sendall(b'{"act":"unsubscribe"}\n')
                    except OSError:
                        pass
                    try:
                        proc.terminate()
                    except Exception:  # noqa: BLE001
                        pass
                sess.stopper = _stop
            buf = b""
            dropped = 0
            while proc.poll() is None:
                # forward the browser's latest command down to the child
                if sess is not None and sess.active and sess.pending_cmd:
                    payload, sess.pending_cmd = sess.pending_cmd, None
                    try:
                        conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
                    except OSError:
                        break
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                latest = None
                while b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if msg.get("kind") == "state":
                        if latest is not None:
                            dropped += 1          # depth-1: superseded before we sent it
                        latest = msg
                    else:
                        self.ctx.emit(protocol.make_event(
                            protocol.Verb.SIM_STREAM, payload=dict(msg, sid=sid),
                            run_id=run.run_id))
                if latest is not None:
                    latest = dict(latest, sid=sid)
                    latest["drop"] = int(latest.get("drop") or 0) + dropped
                    dropped = 0
                    self.ctx.emit(protocol.make_event(
                        protocol.Verb.SIM_STREAM, payload=latest, run_id=run.run_id))
        except Exception as exc:  # noqa: BLE001 - a relay fault must not kill the daemon
            self._emit_log(run.run_id, f"[helper] sim stream ended: {exc}")
        finally:
            for c in (conn, listener):
                try:
                    if c is not None:
                        c.close()
                except OSError:
                    pass
            self.ctx.emit(protocol.make_event(
                protocol.Verb.SIM_STREAM,
                payload={"sid": sid, "kind": "end", "reason": "process_exit"},
                run_id=run.run_id))

    def _build_sim(
        self, run: MaterializedRun, engine: str, scene_id: str, policy_ref: Optional[str],
        model_mjcf: str = "",
        joint_names: Optional[Dict[str, str]] = None,
        model_source: Optional[Dict[str, Any]] = None,
        scene_instance: Optional[Dict[str, Any]] = None,
        body_names: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[str], Dict[str, Any]]:
        if engine not in self._SIM_ENGINES:
            raise RunError(f"unknown sim engine {engine!r} — expected one of {sorted(self._SIM_ENGINES)}")
        bundle = self._resolve_review_bundle(run)  # exported policy bundle (onnx + deploy.json)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTHONIOENCODING", "utf-8")

        if engine == "mujoco":
            # Ship-with-package MuJoCo viewer launcher (S3) — no user config
            # needed. Run it in a mujoco+onnxruntime interpreter (the finalize
            # python has both). Enumerated args only (C11 §7): validated paths.
            from . import finalizeshim as _fs

            # The VIEWER probe, not the finalize probe: sim_review.py imports
            # mujoco and onnxruntime, while finalize needs torch+onnxruntime and
            # NOT mujoco. One predicate for both would take a working machine
            # out of service for the other job.
            py, _why = _fs.find_viewer_python(self.ctx.cfg)
            if not py or not Path(py).exists():
                raise RunError(
                    "no Python with mujoco+onnxruntime found for the local viewer: "
                    + (_why or "none found")
                    + " — point at one with  `unitport config finalize-python <python.exe>`."
                )
            script = Path(__file__).resolve().parent / "sim_review.py"
            cmd = [str(py), "-X", "utf8", str(script), "--bundle", str(bundle), "--scene", str(scene_id or "flat_ground")]
            # The robot model is DELIVERED WITH THE COMMAND, never shipped in
            # this package (2026-08-16). The helper is a connector: it carries no
            # third-party asset, and it does not go fetch one either. The canvas
            # derives the same mesh-free MJCF it plays in-page (from the user's
            # own Menagerie copy) and sends the text along, so the local viewer
            # and the in-page player run byte-identical physics by construction.
            deploy = json.loads((bundle / 'deploy.json').read_text(encoding='utf-8'))
            if deploy.get('policy_interface') is not None:
                from . import review_model
                model, receipt = review_model.stage(model_source, deploy.get('model_provenance'), run.run_dir,
                    note=lambda message: self._emit_log(run.run_id, message))
                cmd += ['--model', str(model), '--model-source', str(receipt)]
            elif model_source is not None:
                raise RunError('policy_interface_missing: source verification requires an ABI-aware bundle')
            elif model_mjcf:
                mdl = run.run_dir / "_review" / "model.xml"
                mdl.parent.mkdir(parents=True, exist_ok=True)
                mdl.write_text(model_mjcf, encoding="utf-8")
                cmd += ["--model", str(mdl)]
            # ...and so are the robot's OWN joint names. The policy's contract
            # speaks IR roles; only the registry knows which physical joint each
            # role binds, and the canvas is holding that table. Without it the
            # viewer used to GUESS the name by rearranging the role
            # (`hip_FL` -> `FL_hip_joint`), which is Unitree's spelling and
            # nobody else's. Enumerated argument, JSON, validated at the verb.
            if joint_names:
                cmd += ["--joint-names", json.dumps(dict(joint_names), sort_keys=True)]
            # The model body of each recorded training body (a LiDAR or scanner mount), by the same IR-role match.
            if body_names:
                cmd += ["--body-names", json.dumps(dict(body_names), sort_keys=True)]
            # The training terrain, when the policy reads height_scan or LiDAR: the scene instance the canvas resolved,
            # written into the run dir; sim_review composes it into the model and rebuilds the scan from it.
            if scene_instance is not None:
                scn = run.run_dir / "_review" / "scene_instance.json"
                scn.parent.mkdir(parents=True, exist_ok=True)
                scn.write_text(json.dumps(scene_instance, separators=(",", ":")), encoding="utf-8")
                cmd += ["--scene-instance", str(scn)]
            return cmd, {"env": env, "cwd": str(bundle), **_platform_popen_kwargs()}

        # engine == isaac_sim: the desktop Isaac review launcher (needs Isaac Sim
        # + GPU). Requires an explicitly-configured launcher path (fail-loud).
        eng = self._engine_cfg("isaac_lab")
        py = eng.get("python")
        if not py or not Path(py).exists():
            raise RunError(f"isaac_sim interpreter not set/found: {py!r} — set installs.isaac_lab.python")
        launcher = eng.get("sim_launcher")
        if not launcher or not Path(launcher).exists():
            raise RunError(
                f"isaac_sim review launcher not configured/found: {launcher!r} — set "
                "installs.isaac_lab.sim_launcher to the desktop il_review_launcher.py "
                "(needs Isaac Sim + GPU). Or use engine=mujoco for a GPU-free local view."
            )
        cmd = [str(py), str(launcher), "--bundle", str(bundle), "--scene", str(scene_id or "flat_ground")]
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        cwd = eng.get("isaac_lab_path") or str(Path(launcher).parent)
        return cmd, {"env": env, "cwd": cwd, **_platform_popen_kwargs()}

    def _resolve_review_bundle(self, run: MaterializedRun) -> Path:
        """Locate the exported policy bundle (policy.onnx + deploy.json) for
        review; finalize it now if the run hasn't produced one yet. Fail-loud if
        finalize is unavailable — a review needs the exported policy."""
        exp_root = run.run_dir / "_export"
        if exp_root.exists():
            for dj in exp_root.rglob("deploy.json"):
                if (dj.parent / "policy.onnx").exists():
                    return dj.parent
        # none yet — finalize on demand (same path as _finalize_policy)
        # Reachable long after dispatch stopped producing them: adopt_run rebuilds
        # a MaterializedRun from a run.json an older helper wrote, so start-sim can
        # still be pointed at a retired-backend run dir sitting on this machine.
        if run.backend in RETIRED_BACKENDS:
            raise RunError(
                retired_backend_error(run.backend, what="run")
                + " There is no exported policy for it to review."
            )
        if run.backend != "isaac_lab":
            raise RunError(
                f"local review needs an IsaacLab run; this one is {run.backend!r} "
                "(a review plays back an exported IsaacLab policy bundle)"
            )
        # Fail with a plain diagnosis before finalize trips over missing
        # params/env.yaml: a dir with no trained checkpoints is not reviewable
        # (e.g. a bundle that was materialized here but never trained).
        if not results.find_checkpoints(run.run_dir):
            raise RunError(
                f"run {run.run_id} has no trained checkpoints (model_*.pt) under {run.run_dir} — "
                "local review needs a finished training run; pick the policy/checkpoint "
                "bundle's source run (train first if it never ran here)"
            )
        from . import finalize as _finalize
        from . import finalizeshim as _fs

        st = _fs.status(self.ctx.cfg)
        if not st.get("available"):
            raise RunError(
                "no exported policy to review and policy export is not available: "
                + (st.get("reason") or "reason not reported")
                + ". Set a torch+onnxruntime+PyYAML python with "
                "`unitport config finalize-python <python.exe>`, then retry."
            )
        name = (run.spec.get("bundle_name") or "").strip() or f"{run.run_id}-policy"
        if name == "<NEW>":
            name = f"{run.run_id}-policy"
        report = _fs.finalize_run(run.run_dir, bundle_name=name, overwrite=True, cfg=self.ctx.cfg, run_id=run.run_id)
        return Path(report["bundle_dir"])

    def _resolve_sim_policy(self, policy_ref: Optional[str]) -> Path:
        """Pick the policy to review. Explicit ``policy_ref`` (helper:// or plain
        path) must land inside the registered roots or the workspace (same
        containment red line as asset resolution); default = the most recently
        written ``model_*.pt`` under the workspace. No checkpoint → fail loud,
        never an empty playback."""
        from . import security

        ws = (self.ctx.cfg.get("workspace", {}) or {}).get("dir")
        if policy_ref:
            raw = str(policy_ref)
            uri = raw if raw.startswith(security.HELPER_SCHEME) else security.HELPER_SCHEME + raw
            roots = list((self.ctx.cfg.get("resource", {}) or {}).get("roots", []) or [])
            if ws:
                roots.append(ws)
            return security.resolve_helper_uri(uri, roots)
        if not ws or not Path(ws).exists():
            raise RunError("no policy_ref given and no workspace configured — nothing to review")
        # Run SCRATCH is not output: a resume seed in `_ckpt` is someone's
        # STARTING weights, and "newest model_*.pt" would pick it (lanes.py).
        candidates = [p for p in Path(ws).rglob("*.pt") if results._MODEL_RE.search(p.name)
                      and not set(p.parts) & set(lanes.TRANSIENT_DIRS)]
        if not candidates:
            raise RunError(
                f"no model_*.pt checkpoint under the workspace ({ws}) — train first, then simulate"
            )
        return max(candidates, key=lambda p: p.stat().st_mtime)

    def _pump_sim(self, run: MaterializedRun, proc: subprocess.Popen) -> None:
        """Viewer session pump: raw log lines only (no training telemetry parse,
        no push-results — a review session produces no checkpoint)."""
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            self._echo(line)
            self._emit_log(run.run_id, line, local=False)   # _echo already printed it
        rc = proc.wait()
        status = "completed" if rc == 0 else "failed"
        self._patch_run_json(
            run.run_dir, {"status": "sim_" + status, "returncode": rc, "finished_at": now_iso()}
        )
        self.ctx.emit(
            protocol.make_event(
                Verb.TAIL_LOGS,
                {"done": True, "status": status, "returncode": rc, "sim": True},
                run_id=run.run_id,
            )
        )

    def is_active(self, run_id: str) -> bool:
        proc = self._procs.get(run_id)
        return bool(proc and proc.poll() is None)

    def is_tracking(self, run_id: str) -> bool:
        """Whether this daemon still owns the run: its process is alive, or its pump is
        still finishing it (`_finish` exports the policy after the trainer exited)."""
        t = self._threads.get(run_id)
        return self.is_active(run_id) or bool(t is not None and t.is_alive())

    def wait(self, run_id: str, timeout: Optional[float] = None) -> None:
        """Block until the run's pump thread finishes (test/CLI convenience)."""
        t = self._threads.get(run_id)
        if t:
            t.join(timeout)

    # --- command assembly ----------------------------------------------------


    # --- launch args assembled in the cloud (§15.13) --------------------------
    def _launch_args(self, run: MaterializedRun, work_dir: str, lane: str):
        """Substitute the cloud's placeholders and return its argv, or None when
        this bundle predates the assembled-args contract.

        The cloud never emits absolute paths: it does not know whether the
        trainer will see a host path or an in-container one. It emits
        {{CONFIG}} / {{LOG_DIR}} / {{MOTIONS}} / {{ROBOT_USD}} / {{CKPT_*}} and
        we fill them here, where `work_dir` is known. See
        training_design.md §9.

        `lane` replaced a `remote: bool`, and the change is not cosmetic. A
        boolean cannot express a PER-CAPABILITY answer, which is exactly why the
        two things this lane could not do were written as `if remote: raise` --
        and why `capabilities.launch.fills` could advertise them at the same
        time with nothing to notice. Every "can this lane fill X" decision now
        reads `lanes.FILLS[lane]`, and `test_ssh_lane_fills_are_behaviour`
        drives this method once per declared name.
        """
        can = lanes.fills(lane)
        remote = lane == lanes.LANE_SSH
        launch = (run.spec or {}).get("launch") or {}
        args = list(launch.get("args") or [])
        if not args:
            return None
        if (run.spec or {}).get("robot_model"):
            raise RunError("Training-time MJCF conversion is forbidden; prepare USD in your storage first.")
        cfg_name = PurePosixPath(str(run.config_file).replace(os.sep, "/")).name
        subs = {"{{CONFIG}}": f"{work_dir.rstrip('/')}/{cfg_name}",
                "{{LOG_DIR}}": work_dir.rstrip("/")}
        if "{{MOTIONS}}" in args:
            refs = list(launch.get("motion_refs") or [])
            if not refs:
                raise RunError(
                    "this canvas asks for AMP motion clips but the bundle carries no clip "
                    "references — refusing to start with an empty expert pool."
                )
            # Pass 1 (physical): distinct sources materialize into <run_dir>/_motions.
            clips = motions.resolve_clips(
                refs, run_dir=run.run_dir, cfg=self.ctx.cfg,
                note=lambda m: self._emit_log(run.run_id, m))
            # Pass 2 (list): rebuild the argument IN THE CLOUD'S ORDER, one entry
            # per reference. Duplicates repeat — --unitport_amp_motion_ranges is
            # index-aligned with this list and one clip with two frame ranges is a
            # legal canvas, so de-duplicating here would silently re-pair the
            # ranges with the wrong clips (design §4).
            base = work_dir.rstrip("/") + "/" + motions.MOTIONS_DIR
            subs["{{MOTIONS}}"] = ",".join(f"{base}/{c.rel}" for c in clips)
            self._assert_ranges_aligned(args, clips)
            if remote:
                self._clip_plans[run.run_id] = clips
        # ── W1-6: the robot's own USD ──────────────────────────────────────
        # Every training run stages the user's persisted, verified USD.
        if robot_usd.PLACEHOLDER in args:
            if "robot_usd" not in can:
                raise RunError(
                    "this robot trains from a USD in your storage, and the %r target "
                    "cannot take delivery of it." % (lane,))
            # Staged into <run_dir>/_robot on BOTH lanes. On the SSH lane the run
            # dir is uploaded whole (`sftp_put_dir`) and then `docker cp`'d into
            # the container, so the file rides the transport that already exists
            # -- there is no second mechanism, which is why this arm is one call
            # and a stash rather than a delivery of its own.
            usd = robot_usd.stage(
                (run.spec or {}).get("robot_usd"),
                run_dir=run.run_dir,
                note=lambda m: self._emit_log(run.run_id, m))
            if remote:
                self._usd_plans[run.run_id] = usd
            # The path the TRAINER will see, which is not necessarily the path
            # on this filesystem: `work_dir` is the in-container mount when the
            # run is containerised. Same derivation as {{MOTIONS}} above, and for
            # the same reason -- the cloud cannot know either.
            subs[robot_usd.PLACEHOLDER] = (
                work_dir.rstrip("/") + "/" + robot_usd.ROBOT_DIR + "/" + usd.name)

        if "{{CKPT_DIR}}" in args or "{{CKPT_FILE}}" in args:
            resume = (launch or {}).get("resume") or {}
            # WHERE THE SEED LIVES decides which declared name answers: an
            # `object` is a checkpoint a library bundle carries (the compile gave
            # it one), anything else is a file on this machine.
            from_library = bool(resume.get("object"))
            if ("checkpoint_storage" if from_library else "checkpoint") not in can:
                raise RunError(
                    ("this run starts from a checkpoint in your library, and the %r "
                     "target cannot fetch it." if from_library else
                     "this run starts from a checkpoint on this machine, and the %r "
                     "target cannot take delivery of it.") % (lane,))
            ref = str(resume.get("ref") or "").strip()
            if not ref:
                # Placeholders with no descriptor = a bundle from a mismatched
                # compile. Refuse: substituting nothing here hands a literal
                # `{{CKPT_DIR}}` to a launcher that only WARNS and then trains
                # a fresh policy at exit 0.
                raise RunError(
                    "this bundle carries checkpoint placeholders but no "
                    "checkpoint reference — the compile service and this page "
                    "disagree. Reload the page and press Run again.")
            if from_library:
                pt = startpoint.stage_library(
                    resume, run_dir=run.run_dir,
                    note=lambda m: self._emit_log(run.run_id, m))
            else:
                pt = startpoint.resolve(ref, cfg=self.ctx.cfg, backend=run.backend)
                # A pinned seed on this machine (a Training Flow's upstream, flow.py) is
                # held to its checksum like a library one: replaced since = refused.
                want = str(resume.get("sha256") or "").strip().lower()
                if want and robot_usd._digest(pt)[0] != want:
                    raise RunError(
                        "the checkpoint %s is not the one this run was compiled against "
                        "(expected %s). It was replaced since; start the run again." % (pt.name, want[:12]))
            if remote:
                # The seed goes to <remote_run_dir>/_ckpt and NOWHERE ELSE. It is
                # deliberately not copied into the local run dir first, and that
                # is the load-bearing half of this arm: a `model_*.pt` inside a
                # run dir is found by FOUR scanners --
                # `results.find_checkpoints`, `results.latest_checkpoint` (which
                # feeds `startpoint.resolve`'s `run:` arm), `_resolve_review_bundle`
                # and `_resolve_sim_policy`, the last of which picks the newest
                # `model_*.pt` across the WHOLE workspace. A seed staged locally
                # would make somebody else's starting weights this workspace's
                # sim2sim default. `sftp_put_file` sends the resolved original
                # straight across in `start_remote`, so nothing is doubled here
                # either. The launcher reassembles `Path(--load_run)/--checkpoint`
                # (il_train_launcher), so any absolute directory is a legal home.
                sha = robot_usd._digest(pt)[0]
                self._ckpt_plans[run.run_id] = (pt, pt.name, sha)
                subs["{{CKPT_DIR}}"] = work_dir.rstrip("/") + "/" + lanes.CKPT_DIR
                subs["{{CKPT_FILE}}"] = pt.name
            else:
                subs["{{CKPT_DIR}}"] = pt.parent.as_posix()
                subs["{{CKPT_FILE}}"] = pt.name
            self._emit_log(run.run_id, "[resume] %s from %s" % (
                str(resume.get("load_mode") or "resume"), pt.as_posix()))

        filled = [subs.get(a, a) for a in args]
        # The policies this run reads (policies.FAMILIES): a hierarchical run's frozen lower
        # policy (navigation_design.md §4.1 B6) and a distillation's teachers
        # (training_pipeline_design.md §5.6), staged into <run_dir>/<family dir> from the URL
        # the page signed or the local file the Training Flow orchestrator pinned; the flag
        # filled with the paths the trainer sees. The JSON value is checked here, not by the
        # sweep below.
        self._frozen_plans.pop(run.run_id, None)
        for need in policies.NEEDS:
            fam = policies.FAMILIES[need]
            want = policies.keys(filled, need)
            refs = ((launch.get("needs") or {}).get(need))
            if want is None and refs:
                raise RunError("this bundle pins a %s but its launch does not read it. "
                               "Reload the page and press Run again." % fam["noun"])
            if want is None:
                continue
            if need not in can:
                raise RunError("this run reads a trained %s, and the %r target "
                               "cannot fetch it." % (fam["noun"], lane))
            staged = policies.stage(refs, want, run_dir=run.run_dir, need=need, cfg=self.ctx.cfg,
                                    backend=run.backend, note=lambda m: self._emit_log(run.run_id, m))
            base = work_dir.rstrip("/") + "/" + fam["dir"]
            filled = policies.fill(filled, {k: "%s/%s/%s" % (base, k, p.name) for k, p in staged.items()}, need)
            if remote:
                self._frozen_plans.setdefault(run.run_id, {})[need] = {
                    k: (p, robot_usd._digest(p)[0]) for k, p in staged.items()}
        # LEFTOVER SWEEP. server_agent has had this since 2026-08-26
        # (executor.py) and the helper has not. Safe today — a real compile's
        # args carry only CONFIG/LOG_DIR (+MOTIONS on AMP), and {{LAUNCHER}}
        # is dropped by `args = args[first_flag:]` in the cloud — but an
        # unknown FUTURE placeholder must fail loud rather than reach a
        # launcher that warns and scratches.
        left = sorted({a for a in filled
                       if isinstance(a, str) and _PLACEHOLDER_RE.fullmatch(a)})
        if left:
            raise RunError(
                "this bundle carries launcher placeholders this helper cannot "
                "fill: %s. Update it with `pip install -U unitport`."
                % ", ".join(left))
        return _argparse_safe(filled)

    @staticmethod
    def _assert_ranges_aligned(args: List[str], clips: List[Any]) -> None:
        """Last point where both lists are visible together. A mismatch means a
        frame range is about to be applied to a different clip than the user
        picked — and the run would train to completion on it."""
        flag = "--unitport_amp_motion_ranges"
        eq = [a for a in args if a.startswith(flag + "=")]
        if eq:
            raw = eq[0].split("=", 1)[1]
        elif flag in args:
            i = args.index(flag) + 1
            raw = args[i] if i < len(args) else ""
        else:
            return
        n = len([r for r in raw.split(",")]) if raw else 0
        if n != len(clips):
            raise RunError(
                f"motion frame ranges ({n}) do not line up with motion clips ({len(clips)}). "
                "These two lists are matched by position, so training would apply each range "
                "to the wrong clip. Re-pick the clips on the Task node's training items."
            )

    def _guard_amp(self, run: MaterializedRun, args) -> None:
        """Refuse to dispatch an AMP canvas as plain PPO (guards.check_amp_consistency).

        Measured on hardware: that combination trains to completion with exit 0
        and no error — a normal-looking result from the wrong algorithm. The
        decision itself is a PURE function so the launcher and the desktop runner
        can adopt it by copying; the file read belongs out here, in the caller.
        """
        from .guards import check_amp_consistency

        try:
            source = Path(run.config_file).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            # Not fail-open: a run whose compiled config we cannot read is broken
            # regardless, and the trainer needs that exact file in a moment.
            raise RunError(f"cannot read the compiled config {run.config_file}: {exc}") from exc
        verdict = check_amp_consistency(source, list(args))
        if not verdict:
            raise RunError(f"[{verdict.code}] {verdict.message} (" + "; ".join(verdict.evidence) + ")")

    def _build(self, run: MaterializedRun) -> Tuple[List[str], Dict[str, Any]]:
        if run.backend == "isaac_lab":
            return self._build_isaac(run)
        # Reachable after an upgrade: a run dir materialized by an older helper
        # still names the retired backend in its run.json (adopt_run reads it).
        if run.backend in RETIRED_BACKENDS:
            raise RunError(retired_backend_error(run.backend, what="run"))
        raise RunError(f"no launch recipe for backend {run.backend!r}")

    def _engine_cfg(self, engine: str) -> Dict[str, Any]:
        return (self.ctx.cfg.get("installs", {}) or {}).get(engine, {}) or {}

    def _stage_local_launcher(self, run: MaterializedRun) -> Path:
        """Stage the SHIPPED launcher for a LOCAL run and return its path.

        Mirrors what the SSH path already does per run (see _pump_remote): the
        payload goes INSIDE the run dir, so each run carries the launcher
        matching the helper that compiled it and a helper upgrade can never
        leave a stale launcher behind.

        TWO things are needed, and the second is the one that is easy to miss:

        1. The tree. The launcher self-injects ``Path(__file__).parents[4]``
           onto sys.path, which for this copy is the staged payload root — so
           it also selects the whole ``application/`` tree the training
           subprocess imports. Correct by construction; build_remote_payload.py
           asserts that invariant when it generates the payload.
        2. ``config/system.ini``. ``_resolve_projects_dir`` reads
           user_config_dir from ``~/.unitport_paths.ini`` (written by the
           DESKTOP installer, absent on a clean box) or from
           ``<_SRC_ROOT>/config/system.ini`` (not in the payload). With neither
           it raises "USER_CONFIG_DIR not configured", and the launcher then
           REFUSES any --unitport_config outside PROJECTS_DIR with exit 2. So
           this file is mandatory, not decoration. It cannot live in the wheel:
           its contents are per-run, and site-packages is shared and may be
           read-only.
        """
        from . import payload

        dest = Path(run.run_dir) / payload.REMOTE_SUBDIR
        launcher = dest / payload.LAUNCHER_REL
        if not launcher.exists():
            import shutil
            shutil.copytree(payload.local_dir(), dest, dirs_exist_ok=True)
        ini = dest / payload.SYSTEM_INI_REL
        ini.parent.mkdir(parents=True, exist_ok=True)
        # Rewritten every run: the run dir is what it points at.
        ini.write_text(payload.system_ini(str(run.run_dir).replace(os.sep, "/")),
                       encoding="utf-8")
        return launcher

    def _build_isaac(self, run: MaterializedRun) -> Tuple[List[str], Dict[str, Any]]:
        eng = self._engine_cfg("isaac_lab")
        py = eng.get("python")
        launcher = eng.get("launcher")
        if not py or not Path(py).exists():
            raise RunError(f"Isaac interpreter not set/found: {py!r} (`unitport config isaac-python <path>`)")
        if not launcher or not Path(launcher).exists():
            # An EXPLICITLY configured launcher wins — a developer pointing at
            # their own checkout is a statement of intent. With nothing
            # configured, use the copy this wheel ships instead of refusing:
            # the old refusal told a clean-install user to point at
            # `il_train_launcher.py`, a file they do not have, which made it
            # impossible to start a local run at all — and therefore impossible
            # to ever reach the policy export.
            try:
                launcher = str(self._stage_local_launcher(run))
            except Exception as exc:  # noqa: BLE001
                raise RunError(
                    f"Isaac launcher not set/found: {eng.get('launcher')!r}, and the "
                    f"launcher this wheel ships could not be staged either ({exc}). "
                    "Point at one with `unitport config isaac-launcher "
                    "<il_train_launcher.py>`, or reinstall with "
                    "`pip install -U unitport`."
                ) from exc

        cloud = self._launch_args(run, str(run.run_dir).replace(os.sep, "/"), lane=lanes.LANE_LOCAL)
        if cloud is None and ((run.spec or {}).get("launch") or {}).get("resume"):
            # The legacy branch is exactly where a resume intent evaporates
            # into a two-hour wrong run: it re-derives argv from the spec and
            # knows nothing about launch.resume.
            raise RunError(
                "this canvas starts from a checkpoint, but the bundle carries "
                "no cloud launch arguments — the compile service is older "
                "than the page that dispatched it. The run is NOT started: "
                "resuming from the wrong start point is a different "
                "experiment, not a degraded run.")
        if cloud is not None:
            # The cloud assembled these with the SAME desktop builder the desktop
            # app uses; re-deriving them here is how the two halves drifted apart
            # in the first place.
            cmd = [py, str(launcher), *cloud]
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            cwd = eng.get("isaac_lab_path") or str(Path(launcher).parent)
            return cmd, {"env": env, "cwd": cwd, **_platform_popen_kwargs()}

        args = [
            "--task", "UnitPort-Custom-v0",
            "--unitport_config", str(run.config_file),
            "--log_dir", str(run.run_dir),
            "--headless",
        ]
        args += self._resume_args(run.spec)
        if run.spec.get("robot_sku"):
            args += ["--unitport_robot_sku", str(run.spec["robot_sku"])]
        if run.spec.get("robot_family"):
            args += ["--unitport_robot_family", str(run.spec["robot_family"])]
        args += self._smoke_overrides(run.spec)  # launcher-accepted CLI overrides

        cmd = [py, str(launcher), *args]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        # NO PYTHONPATH — the launcher injects its own parents[4] (desktop src).
        cwd = eng.get("isaac_lab_path") or str(Path(launcher).parent)
        return cmd, {"env": env, "cwd": cwd, **_platform_popen_kwargs()}

    @staticmethod
    def _resume_args(spec: Dict[str, Any]) -> List[str]:
        ckpt = spec.get("resume_checkpoint")
        if not ckpt:
            return []
        # W1-3. This branch serves ONLY the pre-assembled-args fallback and
        # takes an ABSOLUTE path. A reference token must arrive as
        # `launch.resume` from the cloud compile instead. MEASURED reason to
        # refuse rather than tolerate: Path('helper://A:/ws/.../model_1500.pt')
        # yields .parent == 'helper:\\A:\\ws\\...' and .name == 'model_1500.pt',
        # so today it silently emits a plausible --load_run pointing nowhere,
        # and the launcher warns and trains from scratch at exit 0.
        if "://" in str(ckpt) or str(ckpt).startswith(("run:", "export:")):
            raise RunError(
                "this bundle carries a checkpoint REFERENCE (%s) where an "
                "absolute path was expected. A reference is resolved from "
                "launch.resume by the cloud compile — reload the page and "
                "press Run again." % ckpt)
        p = Path(ckpt)
        out = ["--load_run", str(p)] if p.is_dir() else ["--load_run", str(p.parent)]
        if not p.is_dir() and p.name:
            out += ["--checkpoint", p.name]
        if spec.get("warm_start_actor"):
            out.append("--unitport_warm_start_actor")
        return out

    @staticmethod
    def _smoke_overrides(spec: Dict[str, Any]) -> List[str]:
        """Optional CLI overrides the launcher accepts (il_train_launcher.py:1029/
        741/743). Absent in production (values baked), used for short test runs."""
        out: List[str] = []
        if spec.get("num_envs") is not None:
            out += ["--num_envs", str(spec["num_envs"])]
        if spec.get("max_iterations") is not None:
            out += ["--max_iterations", str(spec["max_iterations"])]
        if spec.get("device"):
            out += ["--device", str(spec["device"])]
        return out

    # --- stdout pump + telemetry --------------------------------------------
    def _stream_lines(self, run: MaterializedRun, proc) -> int:
        """Consume the child's stdout: echo locally, persist the full log, parse
        telemetry. Shared by local (`_pump`) and remote (`_pump_remote`) runs —
        the only difference between them is what happens AFTER the stream ends.
        Returns the process return code."""
        assert proc.stdout is not None
        # Persist the FULL run log (not just structured metrics) so a reopened /
        # reconnected page can replay it via sync-runs — line-buffered so each
        # line is on disk immediately even if the helper is killed mid-run.
        log_fh = None
        try:
            log_fh = open(run.run_dir / "train.log", "a", encoding="utf-8", buffering=1)
        except Exception:  # noqa: BLE001 - logging to disk must never break the run
            log_fh = None
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                self._echo(line)
                if log_fh is not None:
                    try:
                        log_fh.write(line + "\n")
                    except Exception:  # noqa: BLE001
                        pass
                self._emit_line(run, line)
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:  # noqa: BLE001
                    pass
        return proc.wait()

    def _pump(self, run: MaterializedRun, proc: subprocess.Popen) -> None:
        rc = self._stream_lines(run, proc)
        self._finish(run, rc)

    @staticmethod
    def _echo(line: str) -> None:
        """Mirror every training line to the daemon's own terminal 1:1, so the
        local cmd shows the same log the canvas streams.

        Goes through `term.say`, which transliterates rather than gives up: the
        old `print` + bare `except` DROPPED any line a cp936 console could not
        encode, so on a Chinese Windows box the browser saw output the machine
        running the job did not.
        """
        from . import term as _t

        _t.say(line)

    def _finalize_policy(self, run: MaterializedRun) -> None:
        """S1: export the trained policy as a deploy bundle (onnx + DeployContract
        + manifest) and register it as a Bundles ``policy`` item.

        The Export node's include_* switches PROMISE these artifacts, so a
        missing tool or a failed export is surfaced LOUDLY (emitted + persisted),
        never a silent skip — but it does not fail the run (the checkpoint above
        is already registered and valuable). A non-IsaacLab run is refused by
        ``finalize.finalize_policy_bundle`` and reported through that same loud
        path, which is why there is no silent early return here."""
        from . import finalize as _finalize
        from . import finalizeshim as _fs

        st = _fs.status(self.ctx.cfg)
        if not st.get("available"):
            self._emit_log(
                run.run_id,
                "[helper] policy export skipped — " + (st.get("reason") or "reason not reported")
                + f" (finalize_python={st.get('finalize_python')}). The export needs "
                "torch + onnxruntime + PyYAML; set one with "
                "`unitport config finalize-python <python.exe>`, then `unitport doctor`.",
            )
            return
        try:
            self._emit_log(run.run_id, "[helper] exporting policy bundle (onnx + DeployContract)…")
            payload = _finalize.finalize_policy_bundle(run, cfg=self.ctx.cfg)
            import json

            try:
                (run.run_dir / "policy_results.json").write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            except Exception:  # noqa: BLE001
                pass
            self.ctx.emit(protocol.make_event(Verb.PUSH_RESULTS, payload, run_id=run.run_id))
            man = payload.get("manifest") or {}
            where = str((man.get("provenance") or {}).get("origin_uri") or "")
            self._emit_export(
                run,
                ok=True,
                line=(f"[helper] policy bundle \"{man.get('name')}\" exported — "
                      f"{len(payload.get('files') or [])} files in {where}"),
                name=man.get("name"),
                path=where,
                files=len(payload.get("files") or []),
            )
        except RunError as exc:
            # Loud, actionable — the user asked for onnx and we owe them the reason.
            self._emit_export(run, ok=False, line=f"[helper] POLICY EXPORT FAILED: {exc}", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - never let export kill the run
            self._emit_export(
                run, ok=False,
                line=f"[helper] POLICY EXPORT FAILED (unexpected): {exc.__class__.__name__}: {exc}",
                error=f"{exc.__class__.__name__}: {exc}",
            )

    def _emit_export(self, run: MaterializedRun, *, ok: bool, line: str, **extra: Any) -> None:
        """The export outcome, emitted AND persisted.

        It is the last thing a run says, which makes it the line the user is
        least likely to be watching for: a 2 h training finishes, the tab is
        closed or asleep, and `_emit_log` — fire-and-forget over the relay —
        writes it to nobody. On reattach the pane restores the remote
        ``train.log``, which contains only the trainer's own output, so the
        export outcome was simply absent and a run looked like it had produced
        no bundle at all (2026-08-10 report). Persisting it as a structured
        telemetry event puts it in the `sync-runs` replay with everything else.
        """
        payload: Dict[str, Any] = {"kind": "export", "ok": bool(ok), "line": line}
        payload.update({k: v for k, v in extra.items() if v is not None})
        self._persist_metric(run, payload, keep_line=True)
        self.ctx.emit(protocol.make_event(Verb.TAIL_LOGS, payload, run_id=run.run_id))

    def _finish(self, run: MaterializedRun, rc: int) -> None:
        # EXIT 0 IS NOT SUCCESS BY ITSELF: Kit's shutdown can end the trainer
        # with 0 after an exception escaped it (a NaN traceback at iteration 34
        # was reported `completed`, 2026-09-28). A trainer that never announced
        # the end of its training loop did not finish.
        if rc == 0 and run.run_id not in self._loop_done:
            self._emit_log(run.run_id, "[helper] the trainer exited without finishing its "
                           "training loop (exit status 0, but it never reported the loop "
                           "done) — the log above shows where it stopped.")
            rc = 1
        self._loop_done.discard(run.run_id)
        status = "completed" if rc == 0 else "failed"
        checkpoint = None
        if rc == 0:
            try:
                payload = results.collect_results(run.run_id, run.run_dir, {**run.spec, "backend": run.backend})
                checkpoint = payload["checkpoint"]
                # Persist the push-results payload (manifest id is minted HERE,
                # once) so a browser that is closed right now still gets the
                # bundle registered on its next sync-runs (idempotent upsert).
                import json

                try:
                    (run.run_dir / "results.json").write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:  # noqa: BLE001 - persistence best-effort; the emit below still fires
                    pass
                self.ctx.emit(protocol.make_event(Verb.PUSH_RESULTS, payload, run_id=run.run_id))
                # S1: finalize the trained checkpoint into an exported POLICY
                # bundle (onnx + DeployContract + manifest). Additive to the
                # checkpoint above; runs the desktop finalizer in a torch venv.
                self._finalize_policy(run)
            except RunError as exc:
                status = "failed"
                self._emit_log(run.run_id, f"[helper] {exc}")
        # Motion clips are run scratch, not a cache (design §2/§8) — dropped once
        # the run and its policy export are done, on the local and remote sides
        # alike. Deliberately after the finalizer, which wants a complete run dir.
        motions.cleanup_local(run.run_dir, note=lambda m: self._emit_log(run.run_id, m))
        # `_robot` is run scratch on this side too: re-downloadable from a signed
        # URL, and `robot_usd.stage()` short-circuits on a verified existing copy.
        # Leaving it accumulates a multi-hundred-MB USD per run on the helper's
        # own disk. Deliberately after the finalizer, same as the clips.
        for _scratch in (robot_usd.ROBOT_DIR, lanes.CKPT_DIR, policies.TEACHER_DIR):
            _rb = run.run_dir / _scratch
            if _rb.is_dir():
                import shutil as _sh
                _sh.rmtree(_rb, ignore_errors=True)
        self._patch_run_json(
            run.run_dir, {"status": status, "returncode": rc, "finished_at": now_iso(), "checkpoint": checkpoint}
        )
        self.ctx.emit(
            protocol.make_event(
                Verb.TAIL_LOGS,
                {"done": True, "status": status, "returncode": rc, "checkpoint": checkpoint},
                run_id=run.run_id,
            )
        )
        for hook in list(self.on_finish):
            try:
                hook(run.run_id, status)
            except Exception as exc:  # noqa: BLE001 - an observer must never fail the run
                self._emit_log(run.run_id, f"[helper] run-end observer failed: {exc}")

    def _emit_line(self, run: MaterializedRun, line: str) -> None:
        payload: Dict[str, Any] = {"line": line}
        it = _ITER_RE.search(line)
        if it:
            payload["kind"] = "progress"
            payload["iteration"] = int(it.group(1))
            payload["total"] = int(it.group(2))
        elif _DONE_SENTINEL in line:
            payload["kind"] = "done_sentinel"
            self._loop_done.add(run.run_id)
        elif (c := _CMDMETRICS_RE.search(line)) is not None:
            payload["kind"] = "cmdmetrics"
            payload["metrics"] = _parse_kv(c.group("body"))
        elif (f := _FPS_RE.search(line)) is not None:
            payload["kind"] = "metric"
            payload["metric"] = {"fps": float(f.group(1))}
        elif _SAVED_RE.search(line):
            payload["kind"] = "checkpoint_saved"
        elif (sh := _SHARE_RE.search(line)) is not None:
            payload["kind"] = "metric"
            payload["metric"] = {"share_status": sh.group(1), "share_stage": int(sh.group(2))}
        elif (d := _DISC_ACC_RE.search(line)) is not None:
            payload["kind"] = "metric"
            # Both names in ONE frame, because they are one measurement: the pair
            # is what says whether the discriminator is healthy, and a chart that
            # received them on separate iterations could not average them.
            payload["metric"] = {"accuracy_policy": float(d.group(1)),
                                 "accuracy_expert": float(d.group(2))}
        elif (m := _METRIC_LINE_RE.match(line)) is not None:
            payload["kind"] = "metric"
            payload["metric"] = {m.group(1).strip(): _num(m.group(2))}
        # Persist structured telemetry so a reopened page can replay it via
        # sync-runs (design §9 运行托管) — the browser being closed must never
        # lose the time series. Plain log lines are not persisted here.
        if "kind" in payload:
            self._persist_metric(run, payload)
        self.ctx.emit(protocol.make_event(Verb.TAIL_LOGS, payload, run_id=run.run_id))

    def _persist_metric(self, run: MaterializedRun, payload: Dict[str, Any], keep_line: bool = False) -> None:
        import json

        # Telemetry frames drop `line` (the chart replay does not need the raw
        # text, and the trainer's own log is persisted separately). Events whose
        # WHOLE point is the sentence — the export outcome — keep it.
        event = dict(payload) if keep_line else {k: v for k, v in payload.items() if k != "line"}
        event["ts"] = now_iso()
        try:
            with open(run.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - persistence must never kill the pump
            pass
        if payload.get("kind") == "progress":
            # once per learning iteration — cheap; lets sync-runs report live
            # progress without scanning the metrics file
            self._patch_run_json(
                run.run_dir, {"iteration": payload.get("iteration"), "total": payload.get("total")}
            )

    def _fetch_bytes(self, url: str) -> bytes:
        """One signed GET, with the clips' own retry shape.

        Reuses `motions._download` rather than growing a second HTTP path: the
        backoff, the timeout and the failure vocabulary are already decided
        there, and two downloaders is two chances for one of them to be the
        one without a retry.
        """
        import tempfile as _tf

        with _tf.TemporaryDirectory() as td:
            dest = Path(td) / "part"
            motions._download(url, dest, uri=url, note=lambda _m: None)
            return dest.read_bytes()

    def _converter_python(self) -> Optional[str]:
        """The interpreter the user declared for the MJCF->USD converter.

        `None` means "look for the console script on PATH", which is the
        ordinary case: the converter is a plain wheel. The declared-interpreter
        route exists because it pins `mujoco>=3.11,<3.12` while an Isaac Lab
        install resolves mujoco lower, so many machines will want it in its own
        environment.
        """
        try:
            from .config import load_config as _lc

            blk = ((_lc().get("installs") or {}).get("mujoco_usd") or {})
            return str(blk.get("python") or "") or None
        except Exception:  # noqa: BLE001
            return None

    def _emit_log(self, run_id: str, line: str, *, local: bool = True, **extra: Any) -> None:
        """Narrate a dispatch step to BOTH ends.

        This used to be cloud-only, and every `[helper] …` line in this file goes
        through it — the tunnel, the handshake, the upload, the launch. So the
        machine actually doing the work printed nothing while the browser was
        told everything, and a user watching the daemon saw a dead terminal
        through the whole dispatch. `local=False` is for callers that have
        already echoed the line themselves (the sim pump).

        Deliberately printed HERE rather than delegated to the context: `ctx.emit`
        is the one seam the whole runner is tested through, and moving narration
        onto a wider context interface would make every future test double
        responsible for it.
        """
        if local and line:
            self._echo(line)
        # An EMPTY line means "numbers only": the frame exists for the progress
        # bar, and a log pane does not need a second copy of what the bar is
        # already showing once a second.
        payload: Dict[str, Any] = {"line": line} if line else {}
        payload.update(extra)
        self.ctx.emit(protocol.make_event(Verb.TAIL_LOGS, payload, run_id=run_id))

    def _emit_stage(self, run_id: str, step: str, line: str, pct=None, *, local: bool = True) -> None:
        """A named dispatch milestone the canvas can render as a step + bar,
        rather than one more sentence in the log."""
        extra: Dict[str, Any] = {"kind": "stage", "step": step}
        if pct is not None:
            extra["pct"] = round(float(pct), 1)
        self._emit_log(run_id, line, local=local, **extra)

    def _transfer_stat(self, run_id: str, label: str):
        """Build the byte-level progress reporter for one transfer.

        Two outputs, deliberately different shapes for two different readers:
        a self-overwriting bar on the daemon's own terminal, and STRUCTURED
        frames for the canvas (sent/total/pct), because a progress bar cannot be
        drawn from a sentence — which is why neither end had one.
        """
        from . import term as t

        def _stat(sent: int, total: int, files: int, files_total: int) -> None:
            pct = (100.0 * sent / total) if total else 0.0
            t.bar(pct, f"{label}  {sent / 1e6:.1f}/{total / 1e6:.1f} MB  "
                       f"({files}/{files_total} files)")
            self._emit_log(
                run_id, "", local=False,
                kind="transfer", step="upload", label=label, pct=round(pct, 1),
                sent_bytes=int(sent), total_bytes=int(total),
                files=int(files), files_total=int(files_total),
            )

        return _stat

    @staticmethod
    def _patch_run_json(run_dir: Path, patch: Dict[str, Any]) -> None:
        import json

        p = run_dir / "run.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except Exception:
            data = {}
        data.update(patch)
        try:
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass


# Flags whose VALUE can legitimately begin with "-", which argparse reads as the
# start of another option ("expected one argument") unless the `--flag=value`
# form is used. Deliberately an explicit list, not a heuristic: a generic
# "collapse when the next token starts with -" rule would fuse a store_true flag
# with the option that follows it.
#
# Measured on the real box 2026-08-09: `--unitport_amp_motion_ranges -,0:40`
# (whole-file clip first, segment second — `_flatten_clip_paths_ranges` writes
# "-" for a whole file) killed the launcher during argument parsing. Same argv
# shape the desktop builds, so the same canvas fails there too.
_DASH_VALUE_FLAGS = ("--unitport_amp_motion_ranges",)


def _argparse_safe(args: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if tok in _DASH_VALUE_FLAGS and nxt is not None and nxt.startswith("-"):
            out.append(f"{tok}={nxt}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def _platform_popen_kwargs() -> Dict[str, Any]:
    """Detach the child into its own group so terminate() is clean (backend.py:554)."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _num(v: str) -> Any:
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _parse_kv(body: str) -> Dict[str, Any]:
    """Parse space-separated ``key=value`` tokens (CMDMETRICS body); coerce nums."""
    out: Dict[str, Any] = {}
    for tok in body.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = _num(v)
    return out
