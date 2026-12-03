# -*- coding: utf-8 -*-
"""SSH transport for remote execution on a user-bound cloud server (§15, LH-D7).

The **helper is the SSH client** — the cloud never does SSH (that whole design
choice is why user credentials never need to live server-side beyond the
encrypted vault). paramiko is imported lazily so the rest of the daemon works
without it; attempting a remote action without paramiko fails loud with an
install hint rather than crashing config/doctor.

Nothing here is "arbitrary shell from the cloud": the command strings are
assembled by the helper from the fixed training-launcher recipe (runner.py),
and the only host the helper connects to is a target the account itself
registered (`web.compute_targets`, resolved via the relay).
"""

from __future__ import annotations

import io
import re
import shlex
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional

from .errors import RemoteAuthError, RemoteError, RemoteTransportError



def _paramiko():
    try:
        import paramiko  # noqa: WPS433 - lazy on purpose (LH-D1 lightweight base)

        return paramiko
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RemoteError(
            "SSH support needs paramiko on the helper machine — run "
            "`pip install -U unitport` (it now depends on paramiko), or "
            "`pip install paramiko`."
        ) from exc


def _load_private_key(paramiko, blob: str):
    """Parse a private key from its PEM/OpenSSH text, trying each key type."""
    last: Optional[Exception] = None
    for cls in (paramiko.Ed25519Key, paramiko.ECDSAKey, paramiko.RSAKey):
        try:
            return cls.from_private_key(io.StringIO(blob))
        except Exception as exc:  # noqa: BLE001 - try the next key type
            last = exc
    raise RemoteError(f"could not parse the private key (Ed25519/ECDSA/RSA supported): {last}")


def known_hosts_path() -> Path:
    """Where we pin remote host keys. Lives beside token.json in the helper's
    own config dir — never the user's ~/.ssh/known_hosts, which we must not
    edit on their behalf."""
    from . import config as _config

    return _config.config_dir() / "known_hosts"


def forget_host(host: str, port: int = 22) -> bool:
    """Drop a pinned fingerprint so the next connect re-pins (the legitimate
    escape hatch after the user rebuilds/moves the box). Returns True if an
    entry was removed."""
    paramiko = _paramiko()
    path = known_hosts_path()
    if not path.exists():
        return False
    hk = paramiko.HostKeys()
    try:
        hk.load(str(path))
    except Exception:  # noqa: BLE001
        return False
    removed = False
    for name in _host_key_names(host, port):
        if hk.lookup(name):
            del hk[name]
            removed = True
    if removed:
        hk.save(str(path))
    return removed


def _host_key_names(host: str, port: int) -> List[str]:
    """paramiko keys non-22 ports as "[host]:port" — check both forms."""
    return [host] if int(port) == 22 else [f"[{host}]:{int(port)}", host]


# ---------------------------------------------------------------------------
# Transport: Cloudflare Access tunnel (§15.8)
# ---------------------------------------------------------------------------
# Where cloudflared lands from each official installer. PATH is checked FIRST, but a
# daemon does not necessarily inherit the PATH a user's terminal has: it may have
# been started before the install, from a service manager, or from a launcher
# with a trimmed environment. Falling back to the known install locations turns
# "works in my terminal, fails in the helper" from a mystery into a non-event.
_CLOUDFLARED_CANDIDATES = [
    r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
    r"C:\Program Files\cloudflared\cloudflared.exe",
    r"C:\ProgramData\chocolatey\bin\cloudflared.exe",
    "/usr/local/bin/cloudflared",
    "/usr/bin/cloudflared",
    "/opt/homebrew/bin/cloudflared",
    "/home/linuxbrew/.linuxbrew/bin/cloudflared",
    "/snap/bin/cloudflared",
]


def find_cloudflared(cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Locate the cloudflared binary: explicit config → PATH → known locations."""
    import os

    if cfg is None:
        try:
            from . import config as _config

            cfg = _config.load_config()
        except Exception:  # noqa: BLE001 - discovery must not depend on a readable config
            cfg = {}
    pinned = str(((cfg or {}).get("tools", {}) or {}).get("cloudflared") or "").strip()
    if pinned and os.path.isfile(pinned):
        return pinned
    found = shutil.which("cloudflared")
    if found:
        return found
    for cand in _CLOUDFLARED_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    localapp = os.environ.get("LOCALAPPDATA")
    if localapp:
        cand = os.path.join(localapp, "cloudflared", "cloudflared.exe")
        if os.path.isfile(cand):
            return cand
    return None


class Tunnel:
    """`cloudflared access tcp` as a child process, exposing the remote SSH port
    on loopback. This is the only way to reach a server that has NO public SSH
    port — for those, a direct connect can never succeed, so "test failed" would
    be a lie about the user's configuration rather than a fact about it.

    Lifetime is tied to the SSH client that used it: ssh.close(client) reaps the
    child, so we never leak a tunnel per attempted connection.
    """

    START_TIMEOUT = 25.0
    POLL_S = 0.1        # cloudflared listens in ~0.2s; poll, never a fixed sleep

    def __init__(self, hostname: str, cfg: Optional[Dict[str, Any]] = None):
        self.hostname = hostname
        self.port = _free_local_port()
        self.proc = None
        self.exe = None
        self._log: List[str] = []
        self._start(cfg)

    def _start(self, cfg) -> None:
        import os

        exe = find_cloudflared(cfg)
        if not exe:
            raise RemoteTransportError(
                "this server connects over Cloudflare Access, which needs the `cloudflared` "
                "client on THIS machine (the one running the helper) — it was not found on "
                "PATH or in the usual install locations. Install it from "
                "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ "
                "then RESTART the helper (a daemon keeps the PATH it was started with), or pin "
                "it with `unitport config cloudflared <path-to-cloudflared>`. "
                f"[helper PATH: {(os.environ.get('PATH') or '')[:300]}]"
            )
        self.exe = exe
        cmd = [exe, "access", "tcp", "--hostname", self.hostname, "--url", f"127.0.0.1:{self.port}"]
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise RemoteTransportError(f"could not start cloudflared ({exe}): {exc}") from exc
        # Drain stderr on a thread. Two reasons, both real: cloudflared logs a
        # line per connection, so an undrained pipe eventually fills and WEDGES
        # the tunnel mid-run; and when startup fails, what it printed is the only
        # thing that explains why — previously we threw that away on timeout and
        # reported a bare "did not come up".
        threading.Thread(target=self._drain, daemon=True).start()
        self._await_ready()

    def _drain(self) -> None:
        try:
            for raw in self.proc.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    self._log.append(line)
                    del self._log[:-40]     # bounded: keep the last 40 lines
        except Exception:  # noqa: BLE001 - the pipe closing is normal teardown
            pass

    def log_tail(self, n: int = 6) -> str:
        return " | ".join(self._log[-n:])

    def _await_ready(self) -> None:
        deadline = time.time() + self.START_TIMEOUT
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RemoteTransportError(
                    f"cloudflared exited before the tunnel to {self.hostname} was ready "
                    f"(rc={self.proc.returncode}). cloudflared said: {self.log_tail() or '(nothing)'}"
                )
            s = socket.socket()
            s.settimeout(0.6)
            try:
                s.connect(("127.0.0.1", self.port))
                return
            except OSError:
                time.sleep(self.POLL_S)
            finally:
                try:
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
        self.close()
        raise RemoteTransportError(
            f"the Cloudflare Access tunnel to {self.hostname} did not start listening on "
            f"127.0.0.1:{self.port} within {int(self.START_TIMEOUT)}s. cloudflared said: "
            f"{self.log_tail() or '(nothing — it printed no diagnostics)'}. The usual cause is "
            f"an expired Access session: run `cloudflared access login {self.hostname}` on the "
            f"helper machine."
        )

    def close(self) -> None:
        p, self.proc = self.proc, None
        if not p or p.poll() is not None:
            return
        try:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        except Exception:  # noqa: BLE001
            pass


def _free_local_port() -> int:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def connect(creds: Dict[str, Any], timeout: float = 20.0, note=None):
    """Open an SSH client to a registered target. `creds` is exactly what the
    relay released: {host, port, username, auth_type, secret}. Fail loud on any
    auth/connect error — never return a half-open client.

    `note` narrates each hop. Connecting can take tens of seconds (a tunnel to
    spin up, a handshake, an auth round trip) and used to be entirely silent, so
    a slow link and a hung one looked identical from the canvas.
    """
    say = note or (lambda _m: None)
    paramiko = _paramiko()
    host = str(creds.get("host") or "").strip()
    if not host:
        raise RemoteError("target has no host")
    port = int(creds.get("port") or 22)
    user = str(creds.get("username") or "root").strip() or "root"
    auth = str(creds.get("auth_type") or "ssh-pass")
    secret = creds.get("secret") or ""
    transport = str(creds.get("transport") or "direct")

    # Transport layer first. With cloudflare_access the real endpoint is a
    # loopback port owned by a cloudflared child. We hand paramiko a socket
    # already connected to that port but keep `hostname`/`port` as the ORIGINAL
    # pair, because that is what host-key pinning must key on — the loopback
    # port changes every run, so pinning "127.0.0.1:53412" would pin nothing.
    tunnel = None
    presock = None
    say(f"[helper] connecting to {user}@{host}:{port} over {transport}…")
    if transport == "cloudflare_access":
        say("[helper] starting the Cloudflare Access tunnel (cloudflared)…")
        tunnel = Tunnel(host)
        say(f"[helper] tunnel up on 127.0.0.1:{tunnel.port}")
        try:
            presock = socket.create_connection(("127.0.0.1", tunnel.port), timeout)
        except OSError as exc:
            detail = tunnel.log_tail()
            tunnel.close()
            raise RemoteTransportError(
                f"the Cloudflare Access tunnel to {host} was listening but refused the "
                f"connection: {exc}." + (f" cloudflared said: {detail}" if detail else "")
            ) from exc
    elif transport != "direct":
        raise RemoteTransportError(f"unsupported transport {transport!r}")

    client = paramiko.SSHClient()
    # ── Host-key TOFU (§15.4, LH-D8) ──────────────────────────────────────
    # Trust on first use, then PIN. load_host_keys() is what makes AutoAddPolicy
    # persist rather than forget: paramiko's AutoAddPolicy saves the new key
    # whenever a host-keys filename is set, and on a LATER connect a mismatch
    # raises BadHostKeyException before authentication — i.e. before the
    # password is ever offered. Without this pair of lines (the old code called
    # neither) every connection blindly accepted any key, so anyone able to sit
    # between the helper and the GPU box could harvest the plaintext credential.
    kh = known_hosts_path()
    try:
        kh.parent.mkdir(parents=True, exist_ok=True)
        if not kh.exists():
            kh.write_text("", encoding="utf-8")
        client.load_host_keys(str(kh))
    except Exception as exc:  # noqa: BLE001 - unreadable store must not silently downgrade
        raise RemoteError(f"cannot open the known-hosts store at {kh}: {exc}") from exc
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs: Dict[str, Any] = dict(
        hostname=host,
        port=port,
        username=user,
        timeout=timeout,
        banner_timeout=timeout,
        auth_timeout=timeout,
        allow_agent=False,
        look_for_keys=False,
    )
    if presock is not None:
        # paramiko uses `sock` for the wire and `hostname`/`port` only for the
        # host-key lookup — exactly the split we need for a tunnelled target.
        kwargs["sock"] = presock
    try:
        if auth == "ssh-key":
            kwargs["pkey"] = _load_private_key(paramiko, secret)
            client.connect(**kwargs)
        elif auth in ("ssh-pass", "token"):
            # `token` providers (RunPod etc.) typically accept the token as the
            # SSH password. A dedicated Docker-API transport is out of scope here.
            client.connect(password=secret, **kwargs)
        else:
            raise RemoteError(f"unsupported auth_type {auth!r}")
    except RemoteError:
        if tunnel:
            tunnel.close()
        raise
    except paramiko.BadHostKeyException as exc:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
        if tunnel:
            tunnel.close()
        # A pinned fingerprint changed. Benign causes (rebuilt box, recycled
        # cloud IP) look EXACTLY like an interception, so we refuse and make
        # the user decide — never auto-re-pin, never fall through to auth.
        # Typed as an AUTH-stage failure: we did reach the box (transport is
        # fine), and this is precisely the moment the credential would have been
        # offered and deliberately was not.
        raise RemoteAuthError(
            f"the SSH host key for {host}:{port} CHANGED since you last connected. "
            f"Either the server was rebuilt / the IP was reassigned, or something is "
            f"intercepting the connection. Nothing was sent. If you rebuilt it, run "
            f"`unitport forget-host {host} --port {port}` on the helper machine and try again. "
            f"(expected {_fp(exc.expected_key)}, got {_fp(exc.key)})"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - normalize every paramiko/socket error
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
        cfd = tunnel.log_tail() if tunnel else ""
        if tunnel:
            tunnel.close()
        where = f"{user}@{host}:{port}" + (" (via Cloudflare Access)" if transport == "cloudflare_access" else "")
        # Classify by paramiko's own exception type, not by grepping the message.
        # The layer that failed is a fact the caller must not have to infer.
        if isinstance(exc, paramiko.AuthenticationException):
            raise RemoteAuthError(
                f"{where}: the server rejected the credential ({exc}). Check the username and "
                f"the password / private key stored for this server."
            ) from exc
        if isinstance(exc, (paramiko.SSHException, EOFError)) and not isinstance(exc, paramiko.BadHostKeyException):
            # We had a socket but never completed the SSH layer (bad banner, kex
            # failure, the tunnel closing under us).
            raise RemoteTransportError(
                f"{where}: reached the endpoint but the SSH handshake failed ({exc})."
                + (f" cloudflared said: {cfd}" if cfd else "")
            ) from exc
        raise RemoteTransportError(
            f"{where}: could not connect ({exc})." + (f" cloudflared said: {cfd}" if cfd else "")
        ) from exc
    # Tie the tunnel's lifetime to the client so close() reaps it — otherwise a
    # long session leaks one cloudflared child per reconnect.
    if tunnel:
        setattr(client, "_unitport_tunnel", tunnel)
    try:
        hk = client.get_transport().get_remote_server_key()
        say(f"[helper] connected — authenticated with {auth}, host key {_fp(hk).split()[0]} pinned")
    except Exception:  # noqa: BLE001 - narration must never break a good connection
        say("[helper] connected")
    return client


def _fp(key) -> str:
    """Short human-comparable fingerprint for the host-key-changed message."""
    try:
        import binascii

        return key.get_name() + " " + binascii.hexlify(key.get_fingerprint()).decode()
    except Exception:  # noqa: BLE001
        return "<unreadable>"


def reject_tilde(path: str, what: str) -> str:
    """Refuse a remote path that still carries a `~`.

    Neither consumer of these paths expands one — SFTP has no concept of it and
    `shlex.quote` deliberately defeats it — so an unexpanded tilde does not fail,
    it silently creates and then uses a directory literally named `~`. That is
    strictly worse than an error: the upload succeeds, `ls` of the run dir looks
    right, and only the log writes (resolved relative to a cwd that is itself
    inside the `~` directory) quietly land on a path that cannot exist.
    Fail here instead. Callers expand with expand_home() first.
    """
    p = str(path or "")
    if p.startswith("~"):
        raise RemoteError(
            f"internal: {what} still contains an unexpanded '~' ({p}). Remote paths must be "
            "resolved against the real remote home before use — see ssh.expand_home.")
    return p


def remote_home(client) -> str:
    """The absolute path of the remote user's home, via SFTP's start directory.

    Cached on the client: it cannot change for the life of a connection, and a
    launch already makes enough round trips.
    """
    cached = getattr(client, "_unitport_home", None)
    if cached:
        return cached
    sftp = client.open_sftp()
    try:
        home = sftp.normalize(".")
    finally:
        sftp.close()
    home = (home or "/").rstrip("/") or "/"
    setattr(client, "_unitport_home", home)
    return home


def expand_home(client, path: str) -> str:
    """Resolve a leading `~` against the REAL remote home.

    A tilde is a *shell* convenience, and every consumer of a remote path here
    is something that does not expand it:

      * `shlex.quote("~/x")` yields `'~/x'`, which the shell treats as the
        literal name `~` — quoting is the whole point of quoting;
      * paramiko's SFTP has no notion of `~` at all, so `mkdir`/`put` cheerfully
        create a DIRECTORY CALLED `~` in the home directory.

    Together those two produced the 2026-08-10 dead end. The default workspace
    is `~/unitport-runs`, so SFTP built `$HOME/~/unitport-runs/.../run-<id>/`
    and filled it with the run. `cd '~/unitport-runs/.../run-<id>'` from the
    home directory then SUCCEEDED — it is a real directory now — but every
    absolute-looking path inside the launcher (`>> '~/.../run.log'`) was
    re-resolved *relative to that cwd*, giving a doubly-nested path that does
    not exist. So: the upload worked, `ls` of the run dir worked, and not one
    byte of log could ever be written. Nothing reported an error, because the
    only stream that saw one was the backgrounded child's stderr.

    Expand once, at the edge, before any path is quoted or handed to SFTP.
    """
    p = str(path or "")
    if p == "~":
        return remote_home(client)
    if p.startswith("~/"):
        return remote_home(client).rstrip("/") + "/" + p[2:].lstrip("/")
    return p


def run_probe(client, command: str, timeout: float = 20.0) -> Dict[str, Any]:
    """Run one short command, collect its output (not streamed). For the doctor."""
    try:
        _in, out, err = client.exec_command(command, timeout=timeout)
        rc = out.channel.recv_exit_status()
        stdout = out.read().decode("utf-8", "replace")
        stderr = err.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"remote probe failed: {exc}") from exc
    return {"rc": rc, "stdout": stdout.strip(), "stderr": stderr.strip()}


LAUNCH_SCRIPT = "_unitport_launch.sh"
LOG_NAME = "run.log"
PID_NAME = "run.pid"
EXIT_NAME = "run.exit"
# The LAUNCHER's own stdout/stderr, as opposed to run.log which is the TRAINER's.
# These used to go to /dev/null, on the theory that the script redirects
# everything it cares about itself. But anything that goes wrong BEFORE the
# script's first redirect — a missing working directory, `sh` refusing the file,
# a read-only run dir — then produced no artefact at all, and the failure
# surfaced as "did not report a pid ... Remote log tail: (empty)". The one
# question a user needs answered was the one thing we threw away.
BOOT_LOG = "run.boot.log"


def build_launch_script(command: str, env: Optional[Dict[str, str]], cwd: Optional[str], remote_dir: str,
                        pre: Optional[List[str]] = None, post: Optional[List[str]] = None) -> str:
    """The fixed remote launcher (§15.4). Written by the helper, uploaded with
    the run, and executed as `sh <file>` — assembling it as a file instead of a
    triple-nested quoted one-liner is purely a legibility/robustness choice; the
    cloud still cannot influence a byte of it.

    Shape matters:
      * the trainer runs in the BACKGROUND of this script and we `wait` on it,
        so `$!` is the trainer's own pid (clean `kill` target) and `$?` after
        `wait` is the trainer's real exit code;
      * stdout+stderr fold into one ordered stream in run.log (telemetry parsing
        depends on the ordering);
      * run.exit appearing is the completion signal the tail poller watches for.
    """
    reject_tilde(remote_dir, "the remote run directory")
    if cwd:
        reject_tilde(cwd, "the remote working directory")
    log = shlex.quote(str(PurePosixPath(remote_dir) / LOG_NAME))
    exitf = shlex.quote(str(PurePosixPath(remote_dir) / EXIT_NAME))
    lines = ["#!/bin/sh", "# UnitPort remote training launcher (generated by the local helper)."]
    # Every early exit records BOTH a reason in run.log and a code in run.exit.
    # Bare `exit 97/98` did neither: the tail poller waited for a run.exit that
    # would never appear, and the only trace of *why* was whatever the failing
    # command happened to print. A step that failed silently left nothing.
    lines.append(
        '_up_fail() { echo "[launcher] FAILED ($1): $2" >> ' + log + ' 2>&1; '
        'echo "$1" > ' + exitf + '; exit "$1"; }')
    lines.append('echo "[launcher] start" >> ' + log + ' 2>&1')
    if cwd:
        lines.append("cd %s || _up_fail 97 %s"
                     % (shlex.quote(cwd), shlex.quote("working directory not found: " + str(cwd))))
    # `pre` stages the run INTO the runtime (docker cp) before the trainer starts;
    # `post` brings its artifacts back out. Both run on the host, inside the same
    # detached script, so they survive a dropped connection exactly as the run does.
    # Each is ANNOUNCED before it runs, so a step that dies without printing
    # anything is still identifiable by what came last.
    for line in (pre or []):
        lines.append("echo %s >> %s 2>&1" % (shlex.quote("[launcher] pre: " + line), log))
        lines.append("%s >> %s 2>&1 || _up_fail 98 %s"
                     % (line, log, shlex.quote("pre-launch step failed: " + line)))
    lines.append('echo "[launcher] starting the trainer" >> ' + log + ' 2>&1')
    env_prefix = ""
    if env:
        env_prefix = "env " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + " "
    lines += [
        "%s%s >> %s 2>&1 &" % (env_prefix, command, log),
        "echo $! > %s" % shlex.quote(str(PurePosixPath(remote_dir) / PID_NAME)),
        "wait $!",
        "UNITPORT_RC=$?",
    ]
    for line in (post or []):
        lines.append("%s >> %s 2>&1 || true" % (line, log))
    lines += [
        "echo $UNITPORT_RC > %s" % shlex.quote(str(PurePosixPath(remote_dir) / EXIT_NAME)),
        "",
    ]
    return "\n".join(lines)


class DetachedRemoteRun:
    """A training process on the remote that OUTLIVES the SSH session, wearing
    just enough of ``subprocess.Popen``'s shape (``stdout`` line iterator,
    ``poll``/``wait``, ``terminate``/``kill``, ``pid``) that runner._pump and
    runner.stop drive it exactly like a local child.

    Why detached (LH-D9): the previous implementation held the trainer on a live
    exec channel and read its stdout. One dropped connection — a Wi-Fi blip, a
    closed laptop lid — tore the channel down, the remote process got SIGHUP,
    and a multi-hour GPU run died with no way back. Here the run is `setsid
    nohup`-ed with its output going to a file on the remote, so the connection
    is only an OBSERVER: if it dies we reconnect (fetching the credential
    again — we deliberately do not keep the plaintext around) and resume the
    tail from the byte offset we had reached. The run never notices.
    """

    POLL_S = 2.0
    CHUNK = 256 * 1024

    def __init__(self, connect_fn, remote_dir: str, command: str,
                 env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                 note=None, client=None, pre=None, post=None, attach_pid=None,
                 stop_extra: Optional[str] = None, diag_extra: Optional[str] = None):
        self._connect = connect_fn        # () -> paramiko client (fresh creds inside)
        self.dir = str(remote_dir)
        self.pid: Optional[int] = None
        self.returncode: Optional[int] = None
        # The caller already has a live client from staging the bundle — reuse it
        # rather than burning a second credential fetch to open an identical one.
        self._client = client
        self._sftp_h = None
        self._offset = 0
        self._closed = False
        self._note = note or (lambda _m: None)
        self._log_path = str(PurePosixPath(self.dir) / LOG_NAME)
        # `docker exec` does not reliably pass a signal through to the process
        # inside the container, so a docker run also gets an in-container kill.
        self._stop_extra = stop_extra
        # Runtime-specific evidence for a failed launch (e.g. `docker ps` when
        # the trainer lives in a container). Supplied by the runner, which is
        # the only layer that knows the execution shape.
        self._diag_extra = diag_extra
        # Kept so _forensics can quote it — see the comment there.
        self._launch_probe: Optional[Dict[str, Any]] = None
        if attach_pid:
            # Re-adopting a run that is ALREADY going (helper restarted, §15.10).
            # Nothing is launched; we just start watching the log again.
            self.pid = int(attach_pid)
        else:
            self._launch(command, env, cwd, pre, post)

    # --- launch --------------------------------------------------------------
    def _launch(self, command: str, env, cwd, pre=None, post=None) -> None:
        client = self._need_client()
        script = build_launch_script(command, env, cwd, self.dir, pre=pre, post=post)
        try:
            sftp = client.open_sftp()
            try:
                _sftp_mkdirs(sftp, self.dir)
                with sftp.file(str(PurePosixPath(self.dir) / LAUNCH_SCRIPT), "w") as fh:
                    fh.write(script)
            finally:
                sftp.close()
        except Exception as exc:  # noqa: BLE001
            raise RemoteError(f"could not stage the remote launcher: {exc}") from exc

        d = shlex.quote(self.dir)
        boot = shlex.quote(str(PurePosixPath(self.dir) / BOOT_LOG))
        # setsid detaches from the controlling terminal; nohup covers the SIGHUP
        # itself. setsid is util-linux and present on every mainstream distro,
        # but if it is genuinely missing nohup alone still survives a hangup —
        # so we degrade instead of refusing to start.
        #
        # The trailing `&& echo UNITPORT_LAUNCHED` used to be `; echo ...`, which
        # meant the success marker printed even when `cd`/`rm` had already failed
        # and nothing was launched at all. We then reported a successful launch
        # and waited 25 s for a pid that could never come.
        # `: >> boot` proves the log target is writable BEFORE anything is
        # backgrounded, and inside the && chain so a failure is loud.
        # Without it a failed redirect was invisible: the shell reports it in the
        # BACKGROUNDED child, whose stderr is the SSH channel's — not the boot
        # log, which is precisely the file that failed to open — while `cmd &`
        # still returns 0, so the success marker printed anyway. That is how a
        # launch that never happened looked like a trainer that would not start.
        script_q = shlex.quote(LAUNCH_SCRIPT)
        start = (
            f"cd {d} && rm -f {shlex.quote(PID_NAME)} {shlex.quote(EXIT_NAME)} {shlex.quote(BOOT_LOG)} && "
            f": >> {boot} && "
            f"if command -v setsid >/dev/null 2>&1; then "
            f"setsid nohup sh {script_q} >> {boot} 2>&1 </dev/null & "
            f"else nohup sh {script_q} >> {boot} 2>&1 </dev/null & fi "
            f"&& echo UNITPORT_LAUNCHED && sleep 1 && "
            # Did anything actually START? `&` reports success for a child that
            # died before exec, so the marker alone proves nothing. pgrep rather
            # than $! because setsid double-forks and $! is the short-lived
            # intermediate.
            f"echo UNITPORT_STATE running=$(pgrep -c -f {script_q} 2>/dev/null || echo 0)"
            f" bootbytes=$(wc -c < {boot} 2>/dev/null || echo -1)"
        )
        self._note("[helper] launching the remote trainer (detached, survives a dropped link)…")
        res = run_probe(client, start, timeout=45)
        # KEEP the probe's own stderr. A redirect or fork failure reports HERE
        # and nowhere else, and discarding it whenever the marker printed was the
        # last place this code threw away the one fact that mattered.
        self._launch_probe = res
        out = res.get("stdout") or ""
        if "UNITPORT_LAUNCHED" not in out:
            raise RemoteError(
                f"the remote launcher could not be started in {self.dir}: "
                f"rc={res.get('rc')} {(res.get('stderr') or '').strip()[:400] or '(no stderr)'}")
        state = ""
        for line in out.splitlines():
            if line.startswith("UNITPORT_STATE"):
                state = line.strip()
        if state:
            self._note("[helper] " + state.replace("UNITPORT_STATE", "launcher state:"))
        if "running=0" in state and "bootbytes=0" in state:
            # Backgrounded, then gone within a second, having written nothing:
            # the child never got as far as running the script.
            raise RemoteError(
                "the remote launcher was started but no process survived and it wrote nothing — "
                "the shell could not run it at all.\n" + self._forensics(client))
        self._note("[helper] launcher running — waiting for the trainer to report its pid (up to 25s)…")
        self.pid = self._await_pid()
        if self.pid is None:
            raise RemoteError(
                "the remote trainer did not report a pid — it failed to start.\n"
                + self._forensics(client))

    def _await_pid(self, timeout: float = 25.0) -> Optional[int]:
        deadline = time.time() + timeout
        path = str(PurePosixPath(self.dir) / PID_NAME)
        exitp = str(PurePosixPath(self.dir) / EXIT_NAME)
        while time.time() < deadline:
            txt = self._read_small(path)
            if txt:
                try:
                    return int(txt.strip().split()[0])
                except (ValueError, IndexError):
                    return None
            # The launcher records its own early exits now, so a pre-launch
            # failure is knowable immediately — no reason to sit out the full
            # grace window before telling the user.
            if self._read_small(exitp):
                return None
            time.sleep(0.5)
        return None

    def _forensics(self, client) -> str:
        """Everything that could explain a launch that produced no pid.

        One round trip, because this runs on a link that may already be sick.
        The sections are ordered by how often they hold the answer: the
        launcher's own output first (a failure before its first redirect leaves
        a trace ONLY here), then the recorded exit code, then the trainer log,
        then the directory itself — an empty or missing run dir means the upload
        or the path is wrong, not the trainer.
        """
        d = shlex.quote(self.dir)
        parts = [
            f"echo '--- launcher output ({BOOT_LOG}) ---'; tail -n 40 {d}/{BOOT_LOG} 2>/dev/null || true",
            f"echo '--- recorded exit code ---'; cat {d}/{EXIT_NAME} 2>/dev/null || echo '(none — the launcher never finished a step)'",
            f"echo '--- trainer log ({LOG_NAME}) ---'; tail -n 40 {d}/{LOG_NAME} 2>/dev/null || true",
            f"echo '--- run dir ---'; ls -la {d} 2>&1 | head -n 25",
        ]
        if self._diag_extra:
            parts.append(self._diag_extra)
        out = run_probe(client, "; ".join(parts), timeout=30)
        text = (out.get("stdout") or "").strip()
        if (out.get("stderr") or "").strip():
            text += "\n--- stderr of this probe ---\n" + (out.get("stderr") or "").strip()
        # The launch probe's OWN stderr. When the shell cannot open the log or
        # cannot fork, this is the only place it says so — the run dir stays
        # empty and every section above comes back blank, which is exactly the
        # dead end this whole function was written to end.
        lp = getattr(self, "_launch_probe", None)
        if lp:
            err = (lp.get("stderr") or "").strip()
            text += ("\n--- what the launch command itself reported (rc=%s) ---\n%s"
                     % (lp.get("rc"), err or "(nothing on stderr)"))
        return text or "(the server returned nothing at all — check that the run directory exists)"

    # --- connection plumbing -------------------------------------------------
    def _need_client(self):
        if self._client is not None:
            tr = None
            try:
                tr = self._client.get_transport()
            except Exception:  # noqa: BLE001
                tr = None
            if tr is not None and tr.is_active():
                return self._client
            # The run itself is untouched by this — it is detached on the remote
            # and we are only the observer (LH-D9). Say so, or a user watching
            # the log sees a reconnect notice and assumes their training died.
            self._note("[helper] the SSH link dropped — reconnecting to resume the log "
                       "(the remote training keeps running).")
            self._drop()
        self._client = self._connect()
        return self._client

    def _sftp(self):
        # Always go through _need_client(): it checks transport liveness and, if
        # the link died, drops the stale SFTP handle too. Caching the handle
        # WITHOUT that check would mean every recovery costs an extra failed
        # poll cycle before we notice.
        client = self._need_client()
        if self._sftp_h is None:
            self._sftp_h = client.open_sftp()
        return self._sftp_h

    def _drop(self) -> None:
        if self._sftp_h is not None:
            try:
                self._sftp_h.close()
            except Exception:  # noqa: BLE001
                pass
            self._sftp_h = None
        if self._client is not None:
            close(self._client)
            self._client = None

    def _read_small(self, remote_path: str) -> Optional[str]:
        """Read a tiny control file (run.pid / run.exit). None = not there yet
        or the link is down; the caller retries either way."""
        try:
            sftp = self._sftp()
            with sftp.file(remote_path, "rb") as fh:
                return fh.read(256).decode("utf-8", "replace")
        except IOError:
            return None            # not created yet — normal
        except Exception:          # noqa: BLE001 - link trouble
            self._drop()
            return None

    # --- Popen-shaped surface ------------------------------------------------
    @property
    def stdout(self) -> Iterator[str]:
        return self._iter_lines()

    def _iter_lines(self) -> Iterator[str]:
        """Incremental, reconnecting tail of the remote log. Ends only when the
        remote wrote run.exit AND we have drained everything past it."""
        buf = b""
        drained_after_exit = False
        while not self._closed:
            chunk = self._read_more()
            if chunk:
                buf += chunk
                parts = buf.split(b"\n")
                buf = parts.pop()
                for raw in parts:
                    yield raw.decode("utf-8", "replace").rstrip("\r")
                continue
            # Nothing new. Finished?
            rc = self._read_exit()
            if rc is not None:
                if not drained_after_exit:
                    # One more pass: the writer may have flushed the tail of the
                    # log between our last read and run.exit landing.
                    drained_after_exit = True
                    time.sleep(0.4)
                    continue
                self.returncode = rc
                break
            time.sleep(self.POLL_S)
        if buf:
            yield buf.decode("utf-8", "replace").rstrip("\r")

    def _read_more(self) -> bytes:
        try:
            sftp = self._sftp()
            with sftp.file(self._log_path, "rb") as fh:
                fh.seek(self._offset)
                data = fh.read(self.CHUNK)
        except IOError:
            return b""             # log not created yet
        except Exception as exc:   # noqa: BLE001 - link died; reconnect next tick
            self._note(f"[helper] remote log link dropped ({exc}) — reconnecting; training is unaffected.")
            self._drop()
            return b""
        self._offset += len(data)
        return data

    def _read_exit(self) -> Optional[int]:
        txt = self._read_small(str(PurePosixPath(self.dir) / EXIT_NAME))
        if not txt:
            return None
        try:
            return int(txt.strip().split()[0])
        except (ValueError, IndexError):
            return 0

    def poll(self) -> Optional[int]:
        if self.returncode is not None:
            return self.returncode
        rc = self._read_exit()
        if rc is not None:
            self.returncode = rc
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            rc = self.poll()
            if rc is not None:
                return rc
            if deadline is not None and time.time() >= deadline:
                import subprocess

                raise subprocess.TimeoutExpired("remote", timeout)
            time.sleep(0.5)

    def _remote_kill(self, sig: str) -> None:
        if not self.pid:
            return
        try:
            client = self._need_client()
            run_probe(client, f"kill {sig} {int(self.pid)}", timeout=10)
            if self._stop_extra:
                run_probe(client, self._stop_extra, timeout=15)
        except Exception:  # noqa: BLE001 - best-effort; escalation follows
            pass

    def alive(self) -> bool:
        """Is the remote process still there? Used when re-adopting a run after a
        helper restart — `run.exit` absent AND the pid gone means it died while
        we were away, and we must not sit tailing a log that will never grow."""
        if self._read_exit() is not None:
            return False
        if not self.pid:
            return False
        try:
            res = run_probe(self._need_client(), f"kill -0 {int(self.pid)} 2>/dev/null && echo alive", timeout=10)
            return "alive" in (res.get("stdout") or "")
        except Exception:  # noqa: BLE001
            return False

    def seek_to_end(self) -> None:
        """Skip the log we already streamed before the restart, so re-adopting a
        run does not replay hours of output into the canvas."""
        try:
            sftp = self._sftp()
            self._offset = int(sftp.stat(self._log_path).st_size)
        except Exception:  # noqa: BLE001
            self._offset = 0

    def terminate(self) -> None:
        self._remote_kill("-TERM")

    def kill(self) -> None:
        self._remote_kill("-KILL")

    def client(self):
        """A live client for one-off remote work (e.g. pulling checkpoints back)
        on the same target, reconnecting if the observing link had dropped."""
        return self._need_client()

    def close(self) -> None:
        """Release the observing connection. Does NOT stop the remote run."""
        self._closed = True
        self._drop()


# ---------------------------------------------------------------------------
# SFTP
# ---------------------------------------------------------------------------
def sftp_put_dir(client, local_dir: Path, remote_dir: str, note=None, stat=None) -> int:
    """Recursively upload ``local_dir`` into ``remote_dir`` (created as needed).
    Returns the file count. Used to stage a materialized run on the remote.

    `note` reports progress as text; `stat(sent, total, files_done, files_total)`
    reports it as NUMBERS, which is what a progress bar needs on either end.

    Progress is sampled DURING each file, not between files. The previous
    version incremented only after ``sftp.put`` returned, so an AMP run's single
    500 MB motion clip produced not one byte of output for the whole transfer —
    and since the browser times a request out on inactivity, a big-enough clip
    made a perfectly healthy upload get declared dead ("the helper did not
    respond in time") while it was still streaming.
    """
    say = note or (lambda _m: None)
    reject_tilde(remote_dir, "the SFTP destination")
    local_dir = Path(local_dir)
    files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    sftp = client.open_sftp()
    n, done_bytes, last, last_say = 0, 0, 0.0, 0.0
    loud = total > 4 << 20   # a handful of KB does not need narrating

    def _tick(sent: int, force: bool = False) -> None:
        """Report from wherever we are right now, on two cadences.

        The numbers go out at ~1 Hz because that is what a progress bar wants;
        the SENTENCE goes out at a third of that, because a log pane filling at
        one line per second buries everything around it.
        """
        nonlocal last, last_say
        now = time.time()
        if not force and now - last < 1.0:
            return
        last = now
        if stat is not None:
            try:
                stat(sent, total, n, len(files))
            except Exception:  # noqa: BLE001 - reporting must never break a transfer
                pass
        if loud and (force or now - last_say >= 3.0):
            last_say = now
            say(f"[helper]   … {n}/{len(files)} files, "
                f"{sent / 1e6:.1f}/{total / 1e6:.1f} MB")

    try:
        _sftp_mkdirs(sftp, remote_dir)
        for path in sorted(local_dir.rglob("*")):
            rel = path.relative_to(local_dir).as_posix()
            remote_path = str(PurePosixPath(remote_dir) / rel)
            if path.is_dir():
                _sftp_mkdirs(sftp, remote_path)
            else:
                _sftp_mkdirs(sftp, str(PurePosixPath(remote_path).parent))
                base = done_bytes
                sftp.put(str(path), remote_path,
                         callback=lambda got, _tot, _b=base: _tick(_b + got))
                n += 1
                done_bytes += path.stat().st_size
                _tick(done_bytes, force=(n == len(files)))
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"SFTP upload to {remote_dir} failed: {exc}") from exc
    finally:
        sftp.close()
    return n


def sftp_put_text(client, text: str, remote_path: str) -> None:
    """Write a small generated file straight to the remote (no local temp)."""
    reject_tilde(remote_path, "the SFTP destination")
    sftp = client.open_sftp()
    try:
        _sftp_mkdirs(sftp, str(PurePosixPath(remote_path).parent))
        with sftp.file(remote_path, "w") as fh:
            fh.write(text)
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"could not write {remote_path}: {exc}") from exc
    finally:
        sftp.close()


def sftp_put_file(client, local_path: Path, remote_path: str, stat=None) -> None:
    """Upload ONE file, creating its parent. Used by the motion-clip retransmit
    (motions.verify_and_repair): re-sending a whole run dir because one clip's
    checksum disagreed would turn a 3 MB fix into a full re-upload.

    `stat(sent, total, files_done, files_total)` matches `sftp_put_dir`'s so the
    same progress plumbing works for both. It is not decoration: the resume seed
    is a multi-hundred-MB single file, and a transfer that reports nothing for
    minutes is the inactivity timeout this module already documents for a 500 MB
    clip. Optional, so the two existing callers are unchanged.
    """
    sftp = client.open_sftp()
    try:
        _sftp_mkdirs(sftp, str(PurePosixPath(remote_path).parent))
        if stat is None:
            sftp.put(str(local_path), remote_path)
        else:
            total = local_path.stat().st_size
            sftp.put(str(local_path), remote_path,
                     callback=lambda got, _tot: stat(got, total, 0, 1))
            stat(total, total, 1, 1)
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"SFTP upload of {remote_path} failed: {exc}") from exc
    finally:
        sftp.close()


def _sftp_mkdirs(sftp, remote_dir: str) -> None:
    parts = PurePosixPath(remote_dir).parts
    cur = ""
    for p in parts:
        cur = (cur + "/" + p) if cur else (p if p != "/" else "/")
        if cur in ("", "/"):
            continue
        try:
            sftp.stat(cur)
        except IOError:
            try:
                sftp.mkdir(cur)
            except IOError:
                pass  # racing/parent perms — a later stat/put will surface real failures


def sftp_pull_models(client, remote_dir: str, local_dir: Path) -> List[str]:
    """Pull back the checkpoint set (``model_*.pt`` + small run metadata) so the
    existing local results/finalize path (runner._finish) works unchanged. Big
    intermediate checkpoints aside, this is the finished-run artifact the user
    paid to produce, so it comes home by default (§15.4)."""
    local_dir = Path(local_dir)
    sftp = client.open_sftp()
    pulled: List[str] = []
    try:
        from .lanes import TRANSIENT_DIRS
        for remote_path in _sftp_walk(sftp, remote_dir):
            name = PurePosixPath(remote_path).name
            # Run SCRATCH never comes home. `_ckpt` holds the SEED the resume
            # started from: pulling it into the local run dir would hand
            # `results.find_checkpoints` a `model_*.pt` this run did not produce,
            # and a run that trained nothing would look like a run that trained.
            # The local-side design choice cannot prevent that from this side of
            # the wire, so the exclusion is here too.
            if any(part in TRANSIENT_DIRS
                   for part in PurePosixPath(remote_path).relative_to(remote_dir).parts):
                continue
            if not (re.search(r"model_.*\.pt$", name) or name in ("params.pkl", "env.yaml", "agent.yaml")
                    or name.endswith((".json", ".yaml"))):
                continue
            rel = PurePosixPath(remote_path).relative_to(remote_dir)
            dest = local_dir / Path(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                sftp.get(remote_path, str(dest))
                pulled.append(str(dest))
            except Exception:  # noqa: BLE001 - one bad file must not abort the pull
                pass
    except Exception as exc:  # noqa: BLE001
        raise RemoteError(f"SFTP pull from {remote_dir} failed: {exc}") from exc
    finally:
        sftp.close()
    return pulled


def _sftp_walk(sftp, remote_dir: str) -> Iterator[str]:
    stack = [remote_dir]
    while stack:
        d = stack.pop()
        try:
            entries = sftp.listdir_attr(d)
        except IOError:
            continue
        for e in entries:
            full = str(PurePosixPath(d) / e.filename)
            import stat as _stat

            if _stat.S_ISDIR(e.st_mode):
                stack.append(full)
            else:
                yield full


def in_runtime(creds: Dict[str, Any], command: str) -> str:
    """Wrap a command so it runs WHERE THE TRAINER LIVES (§15.8).

    runtime == 'docker' → `docker exec <container> bash -lc '<command>'`.
    The nesting order is load-bearing and must not be inverted: the session
    detachment (setsid/nohup) stays on the HOST, outside `docker exec`. Put the
    detachment inside the container and a container restart takes the run with
    it, and the host-side pid we hold stops meaning anything.
    """
    if str(creds.get("runtime") or "native") != "docker":
        return command
    container = str(creds.get("container_name") or "").strip()
    if not container:
        raise RemoteError("this server is set to Docker runtime but has no container name")
    return "docker exec %s bash -lc %s" % (shlex.quote(container), shlex.quote(command))


def _stage(name: str, ok: bool, detail: str = "", hint: str = "") -> Dict[str, Any]:
    return {"stage": name, "ok": bool(ok), "detail": detail, "hint": hint}


def doctor(creds: Dict[str, Any]) -> Dict[str, Any]:
    """Connect and probe a bound cloud server — the REAL "Test connection" the
    Cloud Docker tab used to fake.

    Returns STAGED results (§15.9): transport → auth → runtime → gpu → isaac.
    A single online/offline was actively misleading, because a reachable host
    says nothing about whether the trainer can run: the container may be
    stopped, the GPU may not be passed through, Isaac Lab may not be there.
    Each stage carries its own hint so the user knows which field to fix.

    Every command is a fixed read-only probe — no cloud-supplied shell.
    """
    t0 = time.time()
    transport = str(creds.get("transport") or "direct")
    runtime = str(creds.get("runtime") or "native")
    stages: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"online": False, "host": creds.get("host"), "stages": stages,
                            "transport": transport, "runtime": runtime,
                            "container_name": creds.get("container_name") or ""}

    # Stages 1+2 (transport, auth) both live inside connect(). Which one broke is
    # carried by the EXCEPTION TYPE, never inferred from its wording — and a
    # stage that never ran is simply not reported, so the UI can show it as
    # untested. Reporting "auth ✗" after the transport failed invents a second
    # fault that does not exist and sends the user to the wrong field.
    if transport == "cloudflare_access":
        transport_hint = ("check the Access hostname, that cloudflared is installed on the helper "
                          "machine, and that `cloudflared access login` is current")
    else:
        transport_hint = "check host / port"
    try:
        client = connect(creds)
    except RemoteTransportError as exc:
        stages.append(_stage("transport", False, str(exc), transport_hint))
        info["error"] = str(exc)
        info["failed_stage"] = "transport"
        info["latency_ms"] = int((time.time() - t0) * 1000)
        return info
    except RemoteError as exc:
        # Everything else that connect() raises is an auth-layer verdict
        # (rejected credential, or a changed host key that stopped us BEFORE the
        # credential was offered). The transport demonstrably worked.
        stages.append(_stage("transport", True,
                             "via Cloudflare Access" if transport == "cloudflare_access" else "direct TCP"))
        stages.append(_stage("auth", False, str(exc),
                             "check the username and the password / private key"))
        info["error"] = str(exc)
        info["failed_stage"] = "auth"
        info["latency_ms"] = int((time.time() - t0) * 1000)
        return info

    try:
        stages.append(_stage("transport", True,
                             "via Cloudflare Access" if transport == "cloudflare_access" else "direct TCP"))
        stages.append(_stage("auth", True, str(creds.get("username") or "root")))
        info["online"] = True
        info["uname"] = run_probe(client, "uname -sm").get("stdout", "")

        # Stage 3 — runtime. Native is trivially "here"; docker has to actually
        # exist and be running, which is the single most common misconfiguration.
        if runtime == "docker":
            container = str(creds.get("container_name") or "").strip()
            ps = run_probe(client, "docker ps --format '{{.Names}}'")
            names = [n.strip() for n in (ps.get("stdout") or "").splitlines() if n.strip()]
            info["containers"] = names
            if ps.get("rc") != 0:
                stages.append(_stage("runtime", False, (ps.get("stderr") or "docker not available")[:200],
                                     "install Docker, or switch this server to Native"))
                info["latency_ms"] = int((time.time() - t0) * 1000)
                return info
            running = container in names
            # Auto-fill suggestion (spec §6): exactly one isaac-ish container is
            # almost certainly the right one, so offer it instead of making the
            # user go read `docker ps` themselves.
            guess = [n for n in names if "isaac" in n.lower()]
            if len(guess) == 1:
                info["container_suggestion"] = guess[0]
            stages.append(_stage("runtime", running,
                                 (container + " is running") if running else
                                 ("running containers: " + (", ".join(names) or "none")),
                                 "check the container name"))
            if not running:
                info["latency_ms"] = int((time.time() - t0) * 1000)
                return info
        else:
            stages.append(_stage("runtime", True, "native (no container)"))

        # Stage 4 — GPU, probed WHERE THE TRAINER RUNS. nvidia-smi on the host
        # but not in the container means the container toolkit is missing, and
        # that is exactly the case a host-only probe would call healthy.
        gpu = run_probe(client, in_runtime(creds, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"))
        info["gpu"] = [ln.strip() for ln in (gpu.get("stdout") or "").splitlines() if ln.strip()] if gpu.get("rc") == 0 else []
        stages.append(_stage("gpu", bool(info["gpu"]), ", ".join(info["gpu"])[:200],
                             "check the driver / NVIDIA container toolkit"))

        # Stage 5 — Isaac Lab.
        #
        # `isaaclab.sh` is the ground truth, and it is looked for FIRST and
        # INDEPENDENTLY. Measured on a real Isaac Lab container: there is no
        # `python3` or `python` on PATH at all — the interpreter is Isaac Sim's
        # own, which `isaaclab.sh -p` selects. The previous order (probe python,
        # then only look for isaaclab.sh if a UnitPort launcher had already been
        # found) therefore reported "Isaac Lab not found" on a box where Isaac
        # Lab was sitting at /workspace/isaaclab.
        hinted = str(creds.get("isaaclab_path") or "").strip()
        roots = ((shlex.quote(hinted) + " ") if hinted else "") + "/workspace $HOME /opt /isaac-lab"
        sh = run_probe(client, in_runtime(
            creds, f"find {roots} -maxdepth 4 -name isaaclab.sh 2>/dev/null | head -1"), timeout=30)
        sh_path = next((ln.strip() for ln in (sh.get("stdout") or "").splitlines() if ln.strip()), "")
        if sh_path:
            info["isaaclab_sh"] = True
            info["isaac_lab_path"] = str(PurePosixPath(sh_path).parent)
            info["isaac"] = True
            # The interpreter runs; Isaac Sim (Kit) is not booted: only the installed
            # distribution's metadata is read (IT-D11).
            info["python"] = f"{info['isaac_lab_path']}/isaaclab.sh -p"
            ver = run_probe(client, in_runtime(
                creds, f"{shlex.quote(sh_path)} -p -c "
                       f"'import importlib.metadata as m; print(\"ISAACLAB_VERSION\", m.version(\"isaaclab\"))' "
                       f"2>/dev/null"), timeout=90)
            ver_line = next((ln for ln in (ver.get("stdout") or "").splitlines()
                             if ln.startswith("ISAACLAB_VERSION ")), "")
            if ver_line:
                from .capabilities import isaac_lab_generation
                info["isaac_lab_version"] = ver_line.split(None, 1)[1].strip()
                gen = isaac_lab_generation(info["isaac_lab_version"])
                info["isaac_lab_target"] = gen["generation"]
                info["isaac_lab_target_reason"] = gen["generation_reason"]
        elif hinted:
            info["isaac_lab_path"] = hinted

        if not sh_path:
            # No Isaac Lab tree — fall back to a plain interpreter + import check
            # (a native box with the stack installed into a normal venv).
            for cand in ("python3", "python"):
                p = run_probe(client, in_runtime(creds, f"{cand} -c 'import sys;print(sys.executable)'"))
                if p.get("rc") == 0 and p.get("stdout"):
                    info["python"] = p["stdout"].splitlines()[0].strip()
                    isa = run_probe(client, in_runtime(
                        creds,
                        f"{info['python']} -c 'import importlib.util as u;print(bool(u.find_spec(\\\"isaaclab\\\")))'",
                    ))
                    info["isaac"] = (isa.get("stdout") or "").strip() == "True"
                    break

        # NOTE: we deliberately do NOT look for il_train_launcher.py here.
        # UnitPort ships its own launcher with every run (§15.12), so the box
        # needs nothing but the official image — requiring the user to install
        # our launcher was the thing that made "green Test, refused run"
        # possible in the first place.
        ok = bool(info.get("isaac"))
        detail = (f"isaaclab.sh at {info['isaac_lab_path']}" if sh_path
                  else (info.get("python") or "no Isaac Lab found"))
        if info.get("isaac_lab_version"):
            detail += f", isaaclab {info['isaac_lab_version']}"
        if info.get("isaac_lab_target_reason"):
            ok = False
            detail = info["isaac_lab_target_reason"]
        stages.append(_stage("isaac", ok, detail,
                             "install Isaac Lab in the selected runtime, or set the Isaac Lab path"))

        info["latency_ms"] = int((time.time() - t0) * 1000)
        return info
    finally:
        close(client)


def close(client) -> None:
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass
    tunnel = getattr(client, "_unitport_tunnel", None)
    if tunnel:
        tunnel.close()
        try:
            setattr(client, "_unitport_tunnel", None)
        except Exception:  # noqa: BLE001
            pass
