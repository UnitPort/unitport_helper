# -*- coding: utf-8 -*-
"""Remote SSH execution (§15, LH-D7/D8/D9, C12) — mock-SSH mechanics.

No real remote (that is the user's hardware validation, like LH-P5). These prove
the middleman plumbing: the doctor verb caches a profile, start-run routes to the
remote path when a target is present, the DETACHED launcher survives the session,
host keys are pinned (TOFU) and a changed key refuses before authentication, and
every credential/target failure is loud.
"""

import asyncio
import time

import pytest

from unitport import compute, config as cfgmod, protocol, ssh
from unitport.errors import RemoteAuthError, RemoteError, RemoteTransportError, VerbError
from unitport.verbs import HelperContext, _handle_start_run, _handle_test_compute_target


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    cfgmod.save_token({"access_token": "x", "uid": "uid-1", "device_id": "d1"})
    return tmp_path


def _run(coro):
    return asyncio.run(coro)


# --- test-compute-target verb: probe + cache profile -------------------------
def test_doctor_verb_caches_profile(home, monkeypatch):
    monkeypatch.setattr(compute, "fetch_target_secret",
                        lambda tid, cfg=None: {"host": "h", "port": 22, "username": "u", "auth_type": "ssh-pass", "secret": "s"})
    monkeypatch.setattr(ssh, "doctor",
                        lambda creds: {"online": True, "gpu": ["RTX 4090, 24564 MiB"], "isaac": True,
                                       "python": "/usr/bin/python3", "launcher": "/opt/il/il_train_launcher.py",
                                       "isaac_lab_path": "/opt/il", "latency_ms": 42})
    ctx = HelperContext()
    env = protocol.make_req(protocol.Verb.TEST_COMPUTE_TARGET, id="1", payload={"target_id": "tgt-abc"})
    res = _run(_handle_test_compute_target(ctx, env))
    assert res["payload"]["ok"] and res["payload"]["online"] and res["payload"]["isaac"]

    prof = cfgmod.get_remote_target("tgt-abc")
    assert prof and prof["python"] == "/usr/bin/python3"
    assert prof["launcher"].endswith("il_train_launcher.py")
    assert prof["probed"] is True


def test_doctor_verb_requires_target_id(home):
    ctx = HelperContext()
    env = protocol.make_req(protocol.Verb.TEST_COMPUTE_TARGET, id="1", payload={})
    with pytest.raises(VerbError):
        _run(_handle_test_compute_target(ctx, env))


# --- start-run routing: target present → remote; absent → local --------------
def test_start_run_target_routes_remote(home, monkeypatch):
    called = {}
    monkeypatch.setattr(compute, "fetch_target_secret",
                        lambda tid, cfg=None: {"host": "h", "port": 22, "username": "u", "auth_type": "ssh-pass", "secret": "s"})

    class FakeRunner:
        def start_remote(self, run, target_id, creds):
            called["remote"] = (target_id, creds["host"])
            return {"run_id": run.run_id, "remote": True, "host": creds["host"]}

        def start(self, run):
            called["local"] = True
            return {"run_id": run.run_id}

    ctx = HelperContext()
    ctx._runner = FakeRunner()
    ctx.runs["r1"] = {"run": type("R", (), {"run_id": "r1"})()}

    env = protocol.make_req(protocol.Verb.START_RUN, id="1", run_id="r1",
                            payload={"target": {"target_id": "tgt-xyz"}})
    res = _run(_handle_start_run(ctx, env))
    assert res["payload"]["remote"] is True
    assert called["remote"] == ("tgt-xyz", "h")
    assert "local" not in called


def test_start_run_no_target_is_local(home, monkeypatch):
    called = {}

    class FakeRunner:
        def start(self, run):
            called["local"] = True
            return {"run_id": run.run_id, "pid": 1}

    ctx = HelperContext()
    ctx._runner = FakeRunner()
    ctx.runs["r1"] = {"run": type("R", (), {"run_id": "r1"})()}
    env = protocol.make_req(protocol.Verb.START_RUN, id="1", run_id="r1", payload={})
    _run(_handle_start_run(ctx, env))
    assert called.get("local")


def test_start_run_target_without_id_fails_loud(home):
    ctx = HelperContext()
    ctx.runs["r1"] = {"run": type("R", (), {"run_id": "r1"})()}
    env = protocol.make_req(protocol.Verb.START_RUN, id="1", run_id="r1", payload={"target": {"note": "no id here"}})
    with pytest.raises(VerbError):
        _run(_handle_start_run(ctx, env))


def test_credential_failure_propagates(home, monkeypatch):
    def boom(tid, cfg=None):
        raise RemoteError("not allowed to use that compute target")

    monkeypatch.setattr(compute, "fetch_target_secret", boom)
    ctx = HelperContext()
    ctx._runner = object()
    ctx.runs["r1"] = {"run": type("R", (), {"run_id": "r1"})()}
    env = protocol.make_req(protocol.Verb.START_RUN, id="1", run_id="r1", payload={"target": {"target_id": "t"}})
    with pytest.raises(RemoteError):
        _run(_handle_start_run(ctx, env))


# --- the launch script: detached, own log, real pid, real exit code ----------
def test_launch_script_shape():
    """LH-D9. The script must background the trainer (so `$!` is the trainer's
    own pid, not a shell's), fold stderr into one ordered log, and record the
    real exit code — those three are what make the run survivable and killable."""
    s = ssh.build_launch_script("py train.py --headless", {"A": "1"}, "/opt/il", "/runs/r1")
    assert "cd /opt/il || _up_fail 97" in s
    assert "env A=1 py train.py --headless >> /runs/r1/run.log 2>&1 &" in s
    assert "echo $! > /runs/r1/run.pid" in s
    # wait-then-record: the status captured after `wait` is the TRAINER's, and it
    # is stashed BEFORE any post-run staging so a failing `docker cp` can't
    # overwrite a successful run's exit code.
    assert s.index("wait $!") < s.index("UNITPORT_RC=$?")
    assert s.index("UNITPORT_RC=$?") < s.index("echo $UNITPORT_RC > /runs/r1/run.exit")


def test_launch_script_quotes_paths_with_spaces():
    s = ssh.build_launch_script("py t.py", None, "/opt/my isaac", "/runs/a b")
    assert "cd '/opt/my isaac'" in s
    assert "'/runs/a b/run.log'" in s


# --- DetachedRemoteRun: launch, tail by offset, finish, kill -----------------
class _FakeFile:
    def __init__(self, fs, path, mode):
        self._fs, self._path, self._mode = fs, path, mode
        self._pos = 0
        if "w" in mode:
            fs.files[path] = b""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def write(self, data):
        if isinstance(data, str):
            data = data.encode()
        self._fs.files[self._path] = self._fs.files.get(self._path, b"") + data

    def seek(self, n):
        self._pos = n

    def read(self, n=-1):
        blob = self._fs.files[self._path]
        out = blob[self._pos:] if n < 0 else blob[self._pos:self._pos + n]
        self._pos += len(out)
        return out

    def close(self):
        pass


class _FakeSFTP:
    def __init__(self, fs):
        self.fs = fs

    def file(self, path, mode="r"):
        if "w" not in mode and path not in self.fs.files:
            raise IOError("no such file: " + path)
        return _FakeFile(self.fs, path, mode)

    def stat(self, path):
        if path not in self.fs.dirs:
            raise IOError("nope")
        return object()

    def mkdir(self, path):
        self.fs.dirs.add(path)

    def close(self):
        pass


class _FakeRemote:
    """A tiny in-memory remote: a filesystem plus an exec that understands the
    two shapes the helper actually sends (the launcher, and `kill`)."""

    def __init__(self):
        self.files = {}
        self.dirs = set()
        self.execs = []
        self.transport_alive = True

    # paramiko client surface used by DetachedRemoteRun / run_probe
    def open_sftp(self):
        return _FakeSFTP(self)

    def get_transport(self):
        return self if self.transport_alive else None

    def is_active(self):
        return self.transport_alive

    def close(self):
        pass

    def exec_command(self, cmd, timeout=None):
        self.execs.append(cmd)
        out = ""
        if "UNITPORT_LAUNCHED" in cmd:
            out = "UNITPORT_LAUNCHED"
            self.files["/runs/r1/run.pid"] = b"9931\n"
            self.files["/runs/r1/run.log"] = b"Learning iteration 1/3\n"
        return (None, _FakeStream(out), _FakeStream(""))


class _FakeStream:
    def __init__(self, text):
        self._text = text.encode()
        self.channel = self

    def recv_exit_status(self):
        return 0

    def read(self):
        return self._text


def test_detached_run_launches_tails_and_finishes(home):
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    notes = []
    proc = ssh.DetachedRemoteRun(
        lambda: fs, "/runs/r1", "py train.py", env={"A": "1"}, cwd="/opt/il",
        client=fs, note=notes.append,
    )
    assert proc.pid == 9931
    # the launcher was staged as a FILE, and started detached from the session
    assert "/runs/r1/_unitport_launch.sh" in fs.files
    start = [c for c in fs.execs if "UNITPORT_LAUNCHED" in c][0]
    assert "setsid nohup sh" in start and "nohup sh" in start
    assert "</dev/null" in start

    proc.POLL_S = 0.01
    it = proc.stdout
    assert next(it) == "Learning iteration 1/3"
    # more output arrives later — the tail must resume from its byte offset
    fs.files["/runs/r1/run.log"] += b"Learning iteration 2/3\n"
    assert next(it) == "Learning iteration 2/3"
    # run.exit appearing is what ends the stream (NOT a channel EOF)
    fs.files["/runs/r1/run.log"] += b"[UnitPort] TRAINING_LOOP_DONE\n"
    fs.files["/runs/r1/run.exit"] = b"0\n"
    rest = list(it)
    assert "[UnitPort] TRAINING_LOOP_DONE" in rest
    assert proc.wait() == 0


def test_detached_run_survives_a_dropped_link(home):
    """The whole point of LH-D9: losing the connection is an observer problem,
    not a training problem. The tail reconnects and keeps its byte offset."""
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    reconnects = []

    def connect():
        reconnects.append(1)
        fs.transport_alive = True
        return fs

    notes = []
    proc = ssh.DetachedRemoteRun(connect, "/runs/r1", "py t.py", client=fs, note=notes.append)
    proc.POLL_S = 0.01
    it = proc.stdout
    assert next(it) == "Learning iteration 1/3"

    fs.transport_alive = False                      # the link dies mid-run
    fs.files["/runs/r1/run.log"] += b"Learning iteration 2/3\n"
    assert next(it) == "Learning iteration 2/3"     # resumed, no duplicate line
    assert reconnects, "it reconnected instead of giving up"

    fs.files["/runs/r1/run.exit"] = b"0\n"
    list(it)
    assert proc.returncode == 0


def test_detached_run_recovers_when_only_the_sftp_channel_dies(home):
    """The other half of the recovery path: the transport still claims to be
    alive but the file channel throws. We must drop and retry, not fall out of
    the stream and declare a healthy run finished."""
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    notes = []
    proc = ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs, note=notes.append)
    proc.POLL_S = 0.01
    it = proc.stdout
    assert next(it) == "Learning iteration 1/3"

    # Break the CACHED channel — that is what a dead SSH session actually looks
    # like: the handle you already hold starts throwing on use.
    broken = {"n": 1}
    handle = proc._sftp_h
    real_file = handle.file

    def flaky_file(path, mode="r"):
        if broken["n"] > 0 and path.endswith("run.log"):
            broken["n"] -= 1
            raise RuntimeError("SSH session not active")
        return real_file(path, mode)

    handle.file = flaky_file
    fs.files["/runs/r1/run.log"] += b"Learning iteration 2/3\n"
    assert next(it) == "Learning iteration 2/3"
    assert any("reconnecting" in n for n in notes), "the drop is reported, not swallowed"


def test_detached_run_kill_targets_the_trainer_pid(home):
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    proc = ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    proc.terminate()
    assert "kill -TERM 9931" in fs.execs
    proc.kill()
    assert "kill -KILL 9931" in fs.execs


def test_detached_run_no_pid_is_loud(home):
    class NoPid(_FakeRemote):
        def exec_command(self, cmd, timeout=None):
            self.execs.append(cmd)
            if "UNITPORT_LAUNCHED" in cmd:
                return (None, _FakeStream("UNITPORT_LAUNCHED"), _FakeStream(""))
            return (None, _FakeStream("Traceback: boom"), _FakeStream(""))

    fs = NoPid()
    fs.dirs.add("/runs/r1")
    with pytest.raises(RemoteError, match="did not report a pid"):
        ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)


# --- runtime layer: docker exec wrapping (§15.8) -----------------------------
def test_in_runtime_native_is_a_passthrough():
    assert ssh.in_runtime({"runtime": "native"}, "nvidia-smi") == "nvidia-smi"
    assert ssh.in_runtime({}, "nvidia-smi") == "nvidia-smi"


def test_in_runtime_docker_wraps_and_quotes():
    out = ssh.in_runtime({"runtime": "docker", "container_name": "isaac lab"}, "cd /x && py t.py")
    assert out.startswith("docker exec 'isaac lab' bash -lc ")
    # the inner command is quoted as ONE argument — never re-split by the host shell
    assert "'cd /x && py t.py'" in out


def test_in_runtime_docker_without_a_container_fails_loud():
    with pytest.raises(RemoteError, match="no container name"):
        ssh.in_runtime({"runtime": "docker"}, "py t.py")


def test_launch_script_stages_docker_around_the_run():
    """Nesting order is load-bearing: the detachment stays on the HOST and
    `docker exec` is inside it. And the copy-back must happen BEFORE run.exit
    lands, or the tail would stop while artifacts are still in the container."""
    s = ssh.build_launch_script(
        "docker exec c bash -lc 'py t.py'", None, None, "/runs/r1",
        pre=["docker cp /runs/r1/. c:/tmp/unitport/r1/"],
        post=["docker cp c:/tmp/unitport/r1/. /runs/r1/"],
    )
    assert s.index("docker cp /runs/r1/. c:") < s.index("docker exec c bash -lc")
    assert s.index("UNITPORT_RC=$?") < s.index("docker cp c:/tmp/unitport/r1/.")
    # Anchor on the LINE that records the trainer's status, not on the bare
    # string "run.exit" — _up_fail names it too, and matching that made this
    # test read the wrong occurrence the moment early-exit recording landed.
    final = "echo $UNITPORT_RC > /runs/r1/run.exit"
    assert s.index("docker cp c:/tmp/unitport/r1/.") < s.index(final)
    # a staging failure must abort rather than silently train against nothing
    assert "|| _up_fail 98" in s


# --- transport layer: Cloudflare Access (§15.8) ------------------------------
def test_cloudflared_discovery_falls_back_past_PATH(monkeypatch, tmp_path):
    """A daemon does not necessarily inherit the PATH a terminal has (it may
    have been started before the install). PATH first, then a pinned config
    path, then the known install locations — otherwise "works in my terminal,
    fails in the helper" is unexplainable from the outside."""
    monkeypatch.setattr(ssh.shutil, "which", lambda _n: None)
    monkeypatch.setattr(ssh, "_CLOUDFLARED_CANDIDATES", [])
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert ssh.find_cloudflared({}) is None

    fake = tmp_path / "cloudflared.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setattr(ssh, "_CLOUDFLARED_CANDIDATES", [str(fake)])
    assert ssh.find_cloudflared({}) == str(fake)
    # an explicit pin beats everything
    other = tmp_path / "pinned.exe"
    other.write_text("", encoding="utf-8")
    assert ssh.find_cloudflared({"tools": {"cloudflared": str(other)}}) == str(other)


def test_tunnel_without_cloudflared_is_loud_and_says_where_it_looked(monkeypatch):
    monkeypatch.setattr(ssh, "find_cloudflared", lambda cfg=None: None)
    with pytest.raises(RemoteTransportError) as exc:
        ssh.Tunnel("gpu.example.com")
    msg = str(exc.value)
    assert "cloudflared" in msg and "helper" in msg
    assert "http" in msg, "tell the user where to get it"
    assert "RESTART" in msg, "the daemon-PATH trap is the likely cause; name it"
    assert "helper PATH:" in msg, "print the PATH we actually searched, not a guess"


def test_connect_refuses_an_unknown_transport(fake_paramiko):
    with pytest.raises(RemoteError, match="unsupported transport"):
        ssh.connect({"host": "h", "auth_type": "ssh-pass", "secret": "x", "transport": "carrier-pigeon"})


# --- staged doctor (§15.9 / T4) ----------------------------------------------
class _ProbeRemote:
    """Answers probes from a {substring: (rc, stdout)} table."""

    def __init__(self, table):
        self.table = table
        self.seen = []

    def exec_command(self, cmd, timeout=None):
        self.seen.append(cmd)
        for needle, (rc, out) in self.table.items():
            if needle in cmd:
                return (None, _RcStream(out, rc), _RcStream("", rc))
        return (None, _RcStream("", 127), _RcStream("not found", 127))

    def close(self):
        pass


class _RcStream:
    def __init__(self, text, rc):
        self._t = text.encode()
        self._rc = rc
        self.channel = self

    def recv_exit_status(self):
        return self._rc

    def read(self):
        return self._t


def test_doctor_reports_every_stage_for_a_healthy_docker_box(monkeypatch):
    fake = _ProbeRemote({
        "uname": (0, "Linux x86_64"),
        "docker ps": (0, "isaac-lab\nredis"),
        "nvidia-smi": (0, "NVIDIA GeForce RTX 4090, 24564 MiB"),
        "import sys;print(sys.executable)": (0, "/isaac-sim/python.sh"),
        "find_spec": (0, "True"),
        "il_train_launcher.py": (0, "/workspace/isaaclab/scripts/x/y/il_train_launcher.py"),
        "isaaclab.sh": (0, "yes"),
    })
    monkeypatch.setattr(ssh, "connect", lambda creds, timeout=20.0: fake)
    monkeypatch.setattr(ssh, "close", lambda c: None)
    info = ssh.doctor({"host": "h", "runtime": "docker", "container_name": "isaac-lab",
                       "isaaclab_path": "/workspace/isaaclab", "username": "root"})
    names = [s["stage"] for s in info["stages"]]
    assert names == ["transport", "auth", "runtime", "gpu", "isaac"]
    assert all(s["ok"] for s in info["stages"]), info["stages"]
    assert info["online"] and info["gpu"] and info["isaac"]
    # the GPU probe must run INSIDE the container, or a missing container
    # toolkit reads as healthy
    assert any("docker exec" in c and "nvidia-smi" in c for c in fake.seen)


def test_release_shape_survives_the_credential_whitelist():
    """THE regression. compute._validate whitelists the released fields, and it
    used to list only host/port/username/auth_type/secret — so transport,
    runtime and container_name were dropped on the floor. Every connection then
    silently fell back to transport='direct' and dialled the public SSH port of
    a box that has none, timing out and reporting "transport failed" on a
    server that was configured perfectly. Adding a released field means adding
    it here; this test is what says so out loud."""
    out = compute._validate({
        "host": "gpu.example.com", "port": 22, "username": "me", "auth_type": "ssh-pass",
        "secret": "pw", "transport": "cloudflare_access", "runtime": "docker",
        "container_name": "isaac-lab", "isaaclab_path": "/workspace/isaaclab",
    })
    assert out["transport"] == "cloudflare_access"
    assert out["runtime"] == "docker"
    assert out["container_name"] == "isaac-lab"
    assert out["isaaclab_path"] == "/workspace/isaaclab"


def test_release_shape_defaults_match_an_older_relay():
    """A relay that predates the execution-shape columns sends none of them; the
    helper must behave exactly as it did before, not refuse."""
    out = compute._validate({"host": "h", "secret": "s"})
    assert out["transport"] == "direct" and out["runtime"] == "native"
    assert out["container_name"] == "" and out["isaaclab_path"] == ""


def test_doctor_finds_isaac_lab_in_a_container_with_no_python_on_PATH(monkeypatch):
    """Measured on a real Isaac Lab container: `python3` and `python` are NOT on
    PATH — the interpreter is Isaac Sim's own, reached through `isaaclab.sh -p`.
    Probing for python first and only then looking for isaaclab.sh reported
    "Isaac Lab not found" on a box where it was installed at /workspace/isaaclab."""
    fake = _ProbeRemote({
        "uname": (0, "Linux aarch64"),
        "docker ps": (0, "isaac-lab"),
        "nvidia-smi": (0, "NVIDIA GB10, [N/A]"),
        "-name isaaclab.sh": (0, "/workspace/isaaclab/isaaclab.sh"),
        "-name il_train_launcher.py": (0, ""),
        # python3 / python deliberately absent -> the fallback table returns 127
    })
    monkeypatch.setattr(ssh, "connect", lambda creds, timeout=20.0: fake)
    monkeypatch.setattr(ssh, "close", lambda c: None)
    info = ssh.doctor({"host": "h", "runtime": "docker", "container_name": "isaac-lab"})
    stages = {s["stage"]: s for s in info["stages"]}
    assert stages["isaac"]["ok"] is True
    assert info["isaac_lab_path"] == "/workspace/isaaclab"
    assert info["python"].endswith("isaaclab.sh -p"), "launch through the tree's own entry point"
    assert "isaac_lab" not in str(fake.seen), "no heavy interpreter boot during a probe"


def test_a_stock_isaac_image_is_enough_no_unitport_install_required(monkeypatch):
    """§15.12: the product promise is that a GPU host needs NOTHING but the
    official NVIDIA / Isaac Lab image. So the doctor must neither look for
    UnitPort's launcher on the box nor complain about its absence — we ship it
    with every run. Requiring it there is exactly what made "green Test,
    refused run" possible."""
    fake = _ProbeRemote({
        "uname": (0, "Linux"), "docker ps": (0, "isaac-lab"), "nvidia-smi": (0, "GB10"),
        "-name isaaclab.sh": (0, "/workspace/isaaclab/isaaclab.sh"),
    })
    monkeypatch.setattr(ssh, "connect", lambda creds, timeout=20.0: fake)
    monkeypatch.setattr(ssh, "close", lambda c: None)
    info = ssh.doctor({"host": "h", "runtime": "docker", "container_name": "isaac-lab"})
    assert {s["stage"]: s for s in info["stages"]}["isaac"]["ok"] is True
    assert not info.get("warnings"), info.get("warnings")
    assert not any("il_train_launcher" in c for c in fake.seen), "do not hunt for our own launcher"


def test_doctor_pinpoints_a_stopped_container_and_suggests_the_right_one(monkeypatch):
    fake = _ProbeRemote({"uname": (0, "Linux"), "docker ps": (0, "isaac-lab-v2\npostgres")})
    monkeypatch.setattr(ssh, "connect", lambda creds, timeout=20.0: fake)
    monkeypatch.setattr(ssh, "close", lambda c: None)
    info = ssh.doctor({"host": "h", "runtime": "docker", "container_name": "isaac-lab"})
    stages = {s["stage"]: s for s in info["stages"]}
    assert stages["transport"]["ok"] and stages["auth"]["ok"]
    assert stages["runtime"]["ok"] is False
    assert "gpu" not in stages, "stop at the first broken layer instead of cascading noise"
    assert info["container_suggestion"] == "isaac-lab-v2"


def test_doctor_separates_a_transport_failure_from_an_auth_failure(monkeypatch):
    def boom_auth(creds, timeout=20.0):
        raise RemoteAuthError("root@h:22: the server rejected the credential (Authentication failed.)")

    monkeypatch.setattr(ssh, "connect", boom_auth)
    info = ssh.doctor({"host": "h", "username": "root"})
    stages = {s["stage"]: s for s in info["stages"]}
    assert stages["auth"]["ok"] is False
    assert stages["transport"]["ok"] is True, "we DID reach the box; the password is the problem"
    assert info["failed_stage"] == "auth"


def test_a_transport_failure_does_NOT_also_report_auth_as_failed(monkeypatch):
    """The bug this pins: a tunnel failure used to render Transport ✗ AND
    Auth ✗, i.e. two independent faults where there was one — and the second
    stage never ran at all. A stage that did not execute must not be reported;
    the UI shows unreported stages as untested."""
    def boom_tunnel(creds, timeout=20.0):
        raise RemoteTransportError("the Cloudflare Access tunnel to h did not start listening")

    monkeypatch.setattr(ssh, "connect", boom_tunnel)
    info = ssh.doctor({"host": "h", "transport": "cloudflare_access"})
    names = [s["stage"] for s in info["stages"]]
    assert names == ["transport"], f"only the stage that ran may be reported, got {names}"
    assert info["stages"][0]["ok"] is False
    assert info["failed_stage"] == "transport"


def test_tunnel_mode_never_tells_the_user_to_check_the_port(monkeypatch):
    """`port` does not participate in a Cloudflare Access connection — the
    tunnel decides it. Telling the user to check host/port there sends them to
    a field that cannot be the cause."""
    def boom_tunnel(creds, timeout=20.0):
        raise RemoteTransportError("tunnel did not come up")

    monkeypatch.setattr(ssh, "connect", boom_tunnel)
    tun = ssh.doctor({"host": "h", "transport": "cloudflare_access"})["stages"][0]
    assert "port" not in tun["hint"], tun["hint"]
    assert "cloudflared" in tun["hint"] and "login" in tun["hint"]

    direct = ssh.doctor({"host": "h", "transport": "direct"})["stages"][0]
    assert "port" in direct["hint"], "direct mode SHOULD point at host / port"


def test_a_changed_host_key_is_an_auth_stage_verdict(monkeypatch):
    """It happens after we reached the box and before the credential is offered,
    so transport is demonstrably fine — reporting it as a transport failure
    would send the user to check the hostname for a security stop."""
    def boom_key(creds, timeout=20.0):
        raise RemoteAuthError("the SSH host key for h:22 CHANGED since you last connected...")

    monkeypatch.setattr(ssh, "connect", boom_key)
    info = ssh.doctor({"host": "h"})
    stages = {s["stage"]: s for s in info["stages"]}
    assert stages["transport"]["ok"] is True
    assert stages["auth"]["ok"] is False
    assert "CHANGED" in stages["auth"]["detail"]


# --- T1: re-adopting a detached remote run -----------------------------------
def test_attach_pid_does_not_relaunch_anything(home):
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    fs.files["/runs/r1/run.log"] = b"old line 1\nold line 2\n"
    proc = ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "", client=fs, attach_pid=4242)
    assert proc.pid == 4242
    assert not any("UNITPORT_LAUNCHED" in c for c in fs.execs), "must not start a second trainer"
    assert "/runs/r1/_unitport_launch.sh" not in fs.files


def test_reattach_skips_the_log_already_streamed(home):
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    fs.files["/runs/r1/run.log"] = b"replayed line\n"
    proc = ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "", client=fs, attach_pid=7)
    # _FakeSFTP has no stat() for files; seek_to_end falls back to 0 there, so
    # drive the offset the way the real path does and assert the intent.
    proc._offset = len(fs.files["/runs/r1/run.log"])
    proc.POLL_S = 0.01
    it = proc.stdout
    fs.files["/runs/r1/run.log"] += b"new line\n"
    assert next(it) == "new line", "hours of old log must not be replayed into the canvas"


def test_reattach_detects_a_run_that_died_while_we_were_down(home):
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    proc = ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "", client=fs, attach_pid=7)
    assert proc.alive() is False, "no `kill -0` answer means it is gone"
    fs.files["/runs/r1/run.exit"] = b"0\n"
    assert proc.alive() is False


# --- ssh.connect: auth branches, host-key pinning, fail-loud -----------------
class _FakePkey:
    @classmethod
    def from_private_key(cls, *a, **k):
        return "PKEY"


class _FakeBadHostKey(Exception):
    def __init__(self, hostname="h", key=None, expected_key=None):
        super().__init__(hostname)
        self.key, self.expected_key = key, expected_key


class _FakeSSHClient:
    last = {}
    loaded = []
    raise_bad_key = False

    def set_missing_host_key_policy(self, p):
        pass

    def load_host_keys(self, path):
        _FakeSSHClient.loaded.append(path)

    def connect(self, **kwargs):
        _FakeSSHClient.last = kwargs
        if _FakeSSHClient.raise_bad_key:
            raise _FakeBadHostKey()

    def close(self):
        pass


class _FakeParamiko:
    SSHClient = _FakeSSHClient
    AutoAddPolicy = object
    Ed25519Key = _FakePkey
    ECDSAKey = _FakePkey
    RSAKey = _FakePkey
    BadHostKeyException = _FakeBadHostKey
    HostKeys = None  # only forget_host needs the real thing


@pytest.fixture
def fake_paramiko(home, monkeypatch):
    monkeypatch.setattr(ssh, "_paramiko", lambda: _FakeParamiko)
    _FakeSSHClient.loaded = []
    _FakeSSHClient.raise_bad_key = False
    return _FakeParamiko


def test_connect_password_and_key_branches(fake_paramiko):
    ssh.connect({"host": "h", "port": 2222, "username": "root", "auth_type": "ssh-pass", "secret": "pw"})
    assert _FakeSSHClient.last["password"] == "pw" and _FakeSSHClient.last["port"] == 2222

    ssh.connect({"host": "h", "auth_type": "ssh-key", "secret": "----KEY----"})
    assert _FakeSSHClient.last.get("pkey") == "PKEY" and "password" not in _FakeSSHClient.last


def test_connect_pins_host_keys_in_the_helper_config_dir(fake_paramiko, home):
    """LH-D8. Without load_host_keys() paramiko's AutoAddPolicy forgets the key
    every time, i.e. accepts ANY host key on every connect — that is the MITM
    hole this line closes, so assert the wiring, not just the happy path."""
    ssh.connect({"host": "h", "auth_type": "ssh-pass", "secret": "pw"})
    assert _FakeSSHClient.loaded, "host keys must be loaded before connecting"
    loaded = _FakeSSHClient.loaded[-1]
    assert loaded.endswith("known_hosts")
    assert str(home) in loaded, "pinned in the helper's own config dir, not ~/.ssh"
    assert ssh.known_hosts_path().exists()


def test_changed_host_key_refuses_loudly(fake_paramiko):
    """A changed fingerprint must stop BEFORE the password is offered, and must
    never silently re-pin — a rebuilt box and an interception look identical."""
    _FakeSSHClient.raise_bad_key = True
    with pytest.raises(RemoteError) as exc:
        ssh.connect({"host": "h", "port": 22, "auth_type": "ssh-pass", "secret": "pw"})
    msg = str(exc.value)
    assert "CHANGED" in msg
    assert "Nothing was sent" in msg
    assert "forget-host" in msg, "the message must carry the legitimate escape hatch"


def test_connect_unknown_auth_fails_loud(fake_paramiko):
    with pytest.raises(RemoteError):
        ssh.connect({"host": "h", "auth_type": "nope", "secret": "x"})


def test_connect_requires_host(fake_paramiko):
    with pytest.raises(RemoteError):
        ssh.connect({"host": "", "auth_type": "ssh-pass", "secret": "x"})


# --- forget-host: the escape hatch, against REAL paramiko HostKeys -----------
def test_forget_host_removes_a_real_pin(home):
    paramiko = pytest.importorskip("paramiko")
    key = paramiko.RSAKey.generate(2048)
    path = ssh.known_hosts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    hk = paramiko.HostKeys()
    hk.add("[gpu.example]:2222", key.get_name(), key)
    hk.save(str(path))

    assert ssh.forget_host("gpu.example", 2222) is True
    reloaded = paramiko.HostKeys()
    reloaded.load(str(path))
    assert reloaded.lookup("[gpu.example]:2222") is None
    # idempotent: forgetting what is not pinned is a no-op, not an error
    assert ssh.forget_host("gpu.example", 2222) is False


# --- launch diagnostics: a failed start must EXPLAIN itself ------------------
# Reported from the real box 2026-08-09:
#     RemoteError: the remote trainer did not report a pid — it likely failed
#     to start. Remote log tail: (empty)
# Three separate design faults conspired to make that message content-free, and
# each gets a test here so none of them can come back quietly.

def test_the_launcher_records_why_it_gave_up_not_just_that_it_did():
    """`exit 97`/`exit 98` left NOTHING behind: no reason in run.log and no
    run.exit, so the tail poller waited for a completion signal that could never
    arrive and the user got an empty log tail. Every early exit must write both."""
    s = ssh.build_launch_script("py t.py", None, "/opt/il", "/runs/r1",
                                pre=["docker cp /runs/r1/. c:/w/"])
    assert "_up_fail()" in s, "there must be a single place that records a failure"
    # the reason goes to the trainer log...
    assert '>> /runs/r1/run.log' in s.split("_up_fail() {", 1)[1].split("}", 1)[0]
    # ...and the code to run.exit, which is what stops the poller waiting
    assert '> /runs/r1/run.exit' in s.split("_up_fail() {", 1)[1].split("}", 1)[0]
    assert "exit 97" not in s.replace("_up_fail 97", "")
    assert "exit 98" not in s.replace("_up_fail 98", "")


def test_every_pre_step_is_announced_before_it_runs():
    """A `pre` step that fails WITHOUT printing anything (a bad exec, a signal)
    is otherwise indistinguishable from one that never ran. Naming each step
    first means the log always identifies how far the launcher got."""
    s = ssh.build_launch_script("py t.py", None, None, "/runs/r1",
                                pre=["docker exec c mkdir -p /w", "docker cp /runs/r1/. c:/w/"])
    assert s.index("[launcher] pre: docker exec c mkdir -p /w") < s.index("docker exec c mkdir -p /w >>")
    assert s.index("[launcher] pre: docker cp") < s.index("docker cp /runs/r1/. c:/w/ >>")
    assert "[launcher] starting the trainer" in s
    assert s.index("[launcher] starting the trainer") < s.index("py t.py >>")


def test_the_launcher_output_is_kept_not_sent_to_dev_null(monkeypatch):
    """The detached launcher's own stdout/stderr used to go to /dev/null. A
    failure BEFORE the script's first redirect (missing cwd, unreadable script,
    read-only run dir) therefore produced no artefact anywhere — which is
    exactly how the report came in with "(empty)"."""
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    launch = [c for c in fs.execs if "UNITPORT_LAUNCHED" in c][0]
    assert ">/dev/null 2>&1 </dev/null" not in launch, "the launcher's own output must be kept"
    assert ssh.BOOT_LOG in launch


def test_the_launched_marker_cannot_print_when_nothing_was_launched():
    """`... fi; echo UNITPORT_LAUNCHED` printed the success marker even when the
    preceding `cd`/`rm` had failed and no launcher ran at all — so we reported a
    good launch and then blamed the trainer for the missing pid."""
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    launch = [c for c in fs.execs if "UNITPORT_LAUNCHED" in c][0]
    head, marker = launch.rsplit("echo UNITPORT_LAUNCHED", 1)
    assert head.rstrip().endswith("&&"), (
        "the marker must be chained with && so a failed cd/rm suppresses it; "
        "got: ..." + head[-40:])


class _DeadRemote(_FakeRemote):
    """A box where the launcher runs but the trainer never reports a pid."""

    def __init__(self, boot=b"", exit_code=None, log=b""):
        super().__init__()
        self.dirs.add("/runs/r1")
        if boot:
            self.files["/runs/r1/" + ssh.BOOT_LOG] = boot
        if exit_code is not None:
            self.files["/runs/r1/run.exit"] = exit_code
        if log:
            self.files["/runs/r1/run.log"] = log

    def exec_command(self, cmd, timeout=None):
        self.execs.append(cmd)
        if "UNITPORT_LAUNCHED" in cmd:
            return (None, _FakeStream("UNITPORT_LAUNCHED"), _FakeStream(""))
        if "--- launcher output" in cmd:
            body = "\n".join(
                "--- section ---\n" + v.decode() for v in
                (self.files.get("/runs/r1/" + ssh.BOOT_LOG, b"(absent)"),
                 self.files.get("/runs/r1/run.exit", b"(absent)"),
                 self.files.get("/runs/r1/run.log", b"(absent)")))
            return (None, _FakeStream(body), _FakeStream(""))
        return (None, _FakeStream(""), _FakeStream(""))


def test_a_pidless_launch_reports_the_launcher_output_and_the_exit_code():
    """The replacement for "Remote log tail: (empty)". The message must carry
    what the LAUNCHER said and the code it recorded, because in every failure
    mode that produced the empty message, run.log was the one file with nothing
    in it."""
    fs = _DeadRemote(boot=b"sh: 0: Can't open _unitport_launch.sh", exit_code=b"97\n")
    with pytest.raises(ssh.RemoteError) as e:
        ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    msg = str(e.value)
    assert "Can't open _unitport_launch.sh" in msg, "the launcher's own words must survive"
    assert "97" in msg
    probe = [c for c in fs.execs if "--- launcher output" in c][0]
    for section in ("--- recorded exit code ---", "--- trainer log", "--- run dir ---"):
        assert section in probe
    assert ssh.BOOT_LOG in probe


def test_a_recorded_exit_stops_the_pid_wait_immediately():
    """The launcher now records its own early exits, so there is no reason to
    sit out the full 25 s grace window before telling the user."""
    fs = _DeadRemote(exit_code=b"98\n")
    t0 = time.time()
    with pytest.raises(ssh.RemoteError):
        ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    assert time.time() - t0 < 10, "must not wait out the grace window once run.exit exists"


def test_docker_launch_failures_carry_the_container_state():
    """Under docker the likeliest cause of a pidless launch is the container not
    being up, and `docker exec` fails so early that nothing in the run dir shows
    it. The runner supplies that evidence to the same probe."""
    from unitport import runner as _runner
    extra = _runner.Runner._launch_diagnostics(None, {"runtime": "docker", "container_name": "isaac"})
    assert extra and "docker ps -a" in extra and "isaac" in extra
    assert _runner.Runner._launch_diagnostics(None, {"runtime": "native"}) is None


# --- the launch probe's own stderr is the last hiding place ------------------
# Second report from the real box (0.0.30): every forensic section came back
# blank and the run dir held no run.log, no run.boot.log, no run.pid — yet the
# UNITPORT_LAUNCHED marker had printed. `cmd &` returns 0 for a child that dies
# before it ever execs, and when the failure is the REDIRECT itself the shell
# reports it on the SSH channel's stderr, not in the file it could not open.
# So the marker was true, the log was absent, and we discarded the one stream
# that knew why.

def test_the_log_target_is_proven_writable_inside_the_guarded_chain():
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    launch = [c for c in fs.execs if "UNITPORT_LAUNCHED" in c][0]
    probe = launch.index(": >> ")
    bg = launch.index("nohup sh")
    assert probe < bg, "test the redirect BEFORE backgrounding, or its failure is invisible"
    assert launch[:probe].rstrip().endswith("&&"), "and inside the && chain, so it is loud"


def test_the_launch_verifies_something_actually_survived():
    """`&` reports success for a child that died before exec, so the marker
    alone proves nothing. pgrep, not $!: setsid double-forks."""
    fs = _FakeRemote()
    fs.dirs.add("/runs/r1")
    ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    launch = [c for c in fs.execs if "UNITPORT_LAUNCHED" in c][0]
    assert "UNITPORT_STATE" in launch and "pgrep -c -f" in launch
    assert "$!" not in launch, "setsid double-forks; $! is the short-lived intermediate"


class _NothingSurvives(_FakeRemote):
    """Backgrounded, gone within a second, wrote nothing — and the shell said
    why on the channel's stderr."""

    STDERR = "sh: 1: cannot create /runs/r1/run.boot.log: Read-only file system"

    def __init__(self):
        super().__init__()
        self.dirs.add("/runs/r1")

    def exec_command(self, cmd, timeout=None):
        self.execs.append(cmd)
        if "UNITPORT_LAUNCHED" in cmd:
            return (None,
                    _FakeStream("UNITPORT_LAUNCHED\nUNITPORT_STATE running=0 bootbytes=0"),
                    _FakeStream(self.STDERR))
        return (None, _FakeStream(""), _FakeStream(""))


def test_a_launch_that_leaves_no_process_and_no_log_fails_immediately():
    fs = _NothingSurvives()
    t0 = time.time()
    with pytest.raises(ssh.RemoteError) as e:
        ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    msg = str(e.value)
    assert "no process survived" in msg
    assert time.time() - t0 < 10, "no reason to wait out the pid grace window"
    # and the reason the shell gave must be IN the message, not thrown away
    assert "Read-only file system" in msg, (
        "the launch probe's stderr is the only stream that knows why; "
        "got:\n" + msg)


def test_forensics_quotes_the_launch_probe_even_when_every_file_is_missing():
    """The exact shape of the second real report: all sections blank. The
    message must still carry the launch command's rc and stderr."""
    fs = _NothingSurvives()
    with pytest.raises(ssh.RemoteError) as e:
        ssh.DetachedRemoteRun(lambda: fs, "/runs/r1", "py t.py", client=fs)
    assert "what the launch command itself reported" in str(e.value)


# --- the literal tilde (2026-08-10, the actual root cause) -------------------
# The default remote workspace is `~/unitport-runs`. Neither consumer of a
# remote path expands a tilde:
#   * paramiko SFTP has no concept of one, so mkdir/put created a directory
#     literally NAMED `~` in the home dir and filled it with the run;
#   * shlex.quote("~/x") yields '~/x', which the shell treats as that same
#     literal name — defeating expansion is what quoting is FOR.
# So `cd '~/unitport-runs/.../run-id'` from $HOME succeeded (it is a real
# directory now), but every absolute-looking path inside the launcher was then
# re-resolved RELATIVE to that cwd, giving $HOME/~/.../run-id/~/.../run.log —
# which cannot exist. Upload fine, `ls` fine, not one byte of log ever writable,
# and the only stream that saw the error was a backgrounded child's stderr.

class _HomeSFTP(_FakeSFTP):
    def normalize(self, _path):
        return "/home/runner"


class _HomeRemote(_FakeRemote):
    def open_sftp(self):
        return _HomeSFTP(self)


def test_expand_home_resolves_a_tilde_against_the_real_remote_home():
    fs = _HomeRemote()
    assert ssh.expand_home(fs, "~/unitport-runs") == "/home/runner/unitport-runs"
    assert ssh.expand_home(fs, "~") == "/home/runner"
    # absolute and relative paths are left exactly as they are
    assert ssh.expand_home(fs, "/srv/runs") == "/srv/runs"
    assert ssh.expand_home(fs, "runs/x") == "runs/x"
    # and the home lookup is cached — a launch makes enough round trips already
    assert ssh.remote_home(fs) == ssh.remote_home(fs) == "/home/runner"


def test_the_launcher_refuses_an_unexpanded_tilde():
    """Fail loud beats silently creating a directory called `~`: the failure
    mode this replaces looked like success everywhere except the log writes."""
    with pytest.raises(ssh.RemoteError) as e:
        ssh.build_launch_script("py t.py", None, None, "~/unitport-runs/runs/r1")
    assert "unexpanded '~'" in str(e.value)
    with pytest.raises(ssh.RemoteError):
        ssh.build_launch_script("py t.py", None, "~/isaaclab", "/runs/r1")
    # the expanded form is fine
    assert ssh.build_launch_script("py t.py", None, None, "/home/u/runs/r1")


def test_sftp_refuses_an_unexpanded_tilde(tmp_path):
    """This is the half that CREATED the bogus directory, so it gets its own
    guard rather than relying on the launcher's."""
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    fs = _HomeRemote()
    with pytest.raises(ssh.RemoteError):
        ssh.sftp_put_dir(fs, tmp_path, "~/unitport-runs/runs/r1")
    with pytest.raises(ssh.RemoteError):
        ssh.sftp_put_text(fs, "hi", "~/unitport-runs/runs/r1/x.ini")
