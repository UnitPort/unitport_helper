# -*- coding: utf-8 -*-
"""Liveness of a dispatch, on BOTH ends.

The failure these guard against is not a crash, it is a lie: a dispatch that is
working fine gets declared dead ("[canvas] The helper did not respond in time")
because nothing on this side said anything for 90 s, and the browser times a
request out on inactivity. Every test here is about a step that used to be
silent — and silence is the whole defect, so each one asserts that FRAMES EXIST,
not merely that the call returns.
"""

import asyncio
import time
from pathlib import Path

import pytest

from unitport import protocol, transport, verbs


class RecordingCtx(verbs.HelperContext):
    """A real HelperContext with the wire captured instead of sent."""

    def __init__(self, tmp_path):
        super().__init__(cfg={"workspace": {"dir": str(tmp_path)}}, device_id="dev-test")
        self.frames = []
        self.emit = self.frames.append


@pytest.fixture()
def ctx(tmp_path):
    return RecordingCtx(tmp_path)


def _lines(frames):
    return [(f.get("payload") or {}).get("line") or "" for f in frames]


def _kinds(frames):
    return [(f.get("payload") or {}).get("kind") for f in frames]


# --- the heartbeat ----------------------------------------------------------
def test_a_slow_handler_keeps_reporting_while_it_works(ctx, monkeypatch):
    """A handler that takes longer than the beat MUST produce beats.

    Measured against the browser's rule, not a wall clock: what rescues the
    request is a frame arriving, so the assertion is on frames.
    """
    monkeypatch.setattr(transport, "_REQ_HEARTBEAT", 0.05)

    async def _slow(_ctx, _env):
        await asyncio.sleep(0.32)
        return protocol.make_res("id-1", {"ok": True})

    monkeypatch.setattr(verbs, "handle_inbound", _slow)
    env = protocol.make_req("start-run", "id-1", {"run_id": "r-1"}, run_id="r-1")

    res = asyncio.run(transport._handle_with_heartbeat(ctx, env))

    assert res["kind"] == protocol.KIND_RES
    beats = [f for f in ctx.frames if (f.get("payload") or {}).get("kind") == "heartbeat"]
    assert len(beats) >= 3, f"only {len(beats)} beats in 0.32s at a 0.05s cadence"
    p = beats[0]["payload"]
    # A beat has to say WHAT is slow, or it is just noise on the log pane.
    assert p["verb"] == "start-run" and "elapsed_s" in p
    assert beats[0]["run_id"] == "r-1"
    assert beats[0]["verb"] == protocol.Verb.TAIL_LOGS, "must ride an allowlisted verb (C11)"


def test_a_fast_handler_produces_no_beats(ctx, monkeypatch):
    """The cadence must not become chatter on the normal path."""
    monkeypatch.setattr(transport, "_REQ_HEARTBEAT", 5.0)

    async def _fast(_ctx, _env):
        return protocol.make_res("id-2", {"ok": True})

    monkeypatch.setattr(verbs, "handle_inbound", _fast)
    asyncio.run(transport._handle_with_heartbeat(
        ctx, protocol.make_req("configure", "id-2", {"action": "get"})))
    assert [f for f in ctx.frames if (f.get("payload") or {}).get("kind") == "heartbeat"] == []


def test_a_handler_failure_still_propagates_through_the_heartbeat(ctx, monkeypatch):
    """The wrapper must not swallow the error the dispatcher reports to the
    browser — a rejected frame answering nothing is the same silence."""
    monkeypatch.setattr(transport, "_REQ_HEARTBEAT", 0.02)

    async def _boom(_ctx, _env):
        await asyncio.sleep(0.05)
        raise verbs.VerbError("no materialized bundle")

    monkeypatch.setattr(verbs, "handle_inbound", _boom)
    with pytest.raises(verbs.VerbError):
        asyncio.run(transport._handle_with_heartbeat(
            ctx, protocol.make_req("start-run", "id-3", {"run_id": "r"})))


# --- stop must not queue behind a long start --------------------------------
def test_stop_run_is_read_while_start_run_is_still_working(monkeypatch):
    """`stop-run` used to be unreadable until the thing it cancels finished:
    the read loop awaited each handler inline. The stop verbs now jump the queue.
    """
    order = []
    started = asyncio.Event()

    async def _handler(_ctx, env):
        verb = env.get("verb")
        if verb == "start-run":
            started.set()
            order.append("start:begin")
            await asyncio.sleep(0.2)
            order.append("start:end")
        else:
            order.append(verb)
        return None

    monkeypatch.setattr(verbs, "handle_inbound", _handler)

    async def _drive():
        serial = asyncio.Lock()

        async def dispatch(raw):
            env = protocol.parse_envelope(raw)
            if transport._peek_verb(raw) in transport._URGENT_VERBS:
                await _handler(None, env)
                return
            async with serial:
                await _handler(None, env)

        slow = asyncio.ensure_future(dispatch(protocol.dumps(
            protocol.make_req("start-run", "a", {"run_id": "r"}))))
        await started.wait()
        await dispatch(protocol.dumps(protocol.make_req("stop-run", "b", {"run_id": "r"})))
        await slow

    asyncio.run(_drive())
    assert order == ["start:begin", "stop-run", "start:end"], order


def test_a_non_urgent_verb_does_wait_its_turn():
    """Ordering is the contract for everything else: the canvas sends
    receive-bundle then start-run and relies on that sequence."""
    assert "receive-bundle" not in transport._URGENT_VERBS
    assert "start-run" not in transport._URGENT_VERBS
    assert transport._peek_verb('{"kind":"req","verb":"stop-run"}') == "stop-run"
    assert transport._peek_verb("not json at all") is None
    assert transport._jumps_queue('{"kind":"req","verb":"stop-run"}') is True
    assert transport._jumps_queue('{"kind":"req","verb":"start-run"}') is False
    assert transport._jumps_queue('{"kind":"req","verb":"receive-bundle"}') is False
    # A REPLY carries no verb: a verb-only test would have queued every one of
    # them behind whatever long request was running, and the future waiting on
    # it would time out with its own answer sitting unread.
    assert transport._jumps_queue('{"kind":"res","id":"x","payload":{}}') is True
    assert transport._jumps_queue("not json at all") is False


# --- receive-bundle narrates its own arrival --------------------------------
def test_receive_bundle_reports_arrival_and_materialization(ctx, monkeypatch, tmp_path):
    """It used to emit NOTHING: "dispatching…" on the canvas, a dead terminal
    here, for however long materialize took."""

    class _Run:
        run_id = "r-9"
        run_dir = tmp_path / "runs" / "r-9"
        config_file = tmp_path / "runs" / "r-9" / "unitport_env_cfg.py"

    monkeypatch.setattr(verbs._bundle, "materialize", lambda *a, **k: _Run())
    ctx.paired_uid = "uid-9"
    asked = []

    async def _allow(*a, **k):
        asked.append(a)
    ctx.confirm = _allow
    env = protocol.make_req("receive-bundle", "id-9",
                            {"run_id": "r-9", "backend": "isaac_lab",
                             "provenance": {"owner_uid": "uid-9"}}, run_id="r-9")

    res = asyncio.run(verbs._handle_receive_bundle(ctx, env))

    assert res["payload"]["ok"] is True
    stages = [f for f in ctx.frames if (f.get("payload") or {}).get("kind") == "stage"]
    assert len(stages) == 3, _lines(ctx.frames)
    assert stages[0]["payload"]["step"] == "bundle"
    assert "bundle received for r-9" in stages[0]["payload"]["line"]
    # Size, because "received" alone does not tell you how long the next wait is.
    assert "KB" in stages[0]["payload"]["line"] or "MB" in stages[0]["payload"]["line"]
    # The wait for the user's answer is said on the canvas too (SEC-06).
    assert "waiting for you to allow" in stages[1]["payload"]["line"] and len(asked) == 1
    assert "materialized" in stages[2]["payload"]["line"]
    assert stages[2]["payload"]["pct"] == 100.0


# --- upload progress arrives DURING a file, not only between files ----------
class _ChunkedSFTP:
    """An SFTP double whose `put` streams, the way paramiko's does: it calls the
    progress callback repeatedly for ONE file. That is the whole point — the old
    code counted only completed files, so an AMP run's single 500 MB clip
    reported nothing at all for the entire transfer.
    """

    def __init__(self, chunks=8):
        self.chunks = chunks
        self.put_calls = []
        self.dirs = set()

    def stat(self, path):
        if path not in self.dirs:
            raise IOError("nope")
        return object()

    def mkdir(self, path):
        self.dirs.add(path)

    def put(self, local, remote, callback=None):
        self.put_calls.append((local, remote, callback is not None))
        size = Path(local).stat().st_size
        if callback is None:
            return
        for i in range(1, self.chunks + 1):
            callback(int(size * i / self.chunks), size)

    def close(self):
        pass


class _ChunkedClient:
    def __init__(self, sftp):
        self._sftp = sftp

    def open_sftp(self):
        return self._sftp


def test_upload_progress_is_sampled_inside_a_single_large_file(tmp_path, monkeypatch):
    from unitport import ssh

    big = tmp_path / "clip.npz"
    big.write_bytes(b"\0" * (6 << 20))       # one file, over the 4 MB "loud" line

    seen = []
    sftp = _ChunkedSFTP(chunks=8)
    # The 1 Hz sampler would collapse a sub-second test into one report; the
    # cadence is not what is under test, the plumbing is.
    monkeypatch.setattr(time, "time", lambda _c=[0.0]: (_c.__setitem__(0, _c[0] + 2.0) or _c[0]))

    n = ssh.sftp_put_dir(_ChunkedClient(sftp), tmp_path, "/runs/r1",
                         stat=lambda sent, total, f, ft: seen.append((sent, total, f, ft)))

    assert n == 1
    assert sftp.put_calls[0][2] is True, "paramiko's progress callback was not passed"
    assert len(seen) >= 4, f"only {len(seen)} progress reports for a 6 MB single-file upload"
    # Monotonic, and it finishes at the real total rather than trailing off.
    assert [s for s, *_ in seen] == sorted(s for s, *_ in seen)
    assert seen[-1][0] == seen[-1][1] == (6 << 20)
    assert seen[-1][2] == seen[-1][3] == 1


def test_upload_reports_nothing_extra_when_there_is_nothing_to_upload(tmp_path):
    from unitport import ssh

    seen = []
    ssh.sftp_put_dir(_ChunkedClient(_ChunkedSFTP()), tmp_path, "/runs/r1",
                     stat=lambda *a: seen.append(a))
    assert seen == []


# --- narration reaches the local terminal too -------------------------------
def test_helper_narration_prints_on_this_machine_as_well(tmp_path, capsys):
    """Every `[helper] …` line in runner.py went to the browser ONLY, so the box
    doing the work showed a dead terminal through the whole dispatch."""
    from unitport.runner import Runner

    class _Ctx:
        cfg = {}
        frames = []
        emit = frames.append

    r = Runner(_Ctx())
    # The ellipsis is deliberate: every narration line in runner.py carries one,
    # and a cp936 console cannot encode it (see the transliteration test below).
    r._emit_log("r-1", "[helper] starting the Cloudflare Access tunnel…")
    out = capsys.readouterr().out
    assert "starting the Cloudflare Access tunnel" in out
    assert _Ctx.frames and _Ctx.frames[-1]["payload"]["line"].startswith("[helper]")

    # …and a caller that already echoed the line must not double-print it.
    _Ctx.frames.clear()
    r._emit_log("r-1", "already echoed", local=False)
    assert "already echoed" not in capsys.readouterr().out
    assert _Ctx.frames[-1]["payload"]["line"] == "already echoed"


def test_a_stage_frame_carries_a_step_and_a_percentage(tmp_path):
    from unitport.runner import Runner

    class _Ctx:
        cfg = {}
        frames = []
        emit = frames.append

    Runner(_Ctx())._emit_stage("r-1", "upload", "[helper] uploading…", 42.0, local=False)
    p = _Ctx.frames[-1]["payload"]
    assert (p["kind"], p["step"], p["pct"]) == ("stage", "upload", 42.0)


# --- and the SHIPPED dispatch path is the one that beats --------------------
class _FakeWS:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(raw)


def test_the_real_dispatcher_is_what_emits_the_beats(ctx, monkeypatch):
    """Guards the WIRING, not the helper function.

    A test that calls `_handle_with_heartbeat` directly passes even when
    `_dispatch_frame` never calls it — measured: reverting the dispatcher to a
    bare `handle_inbound` left the rest of this file green. So this one drives
    the frame through the shipped entry point instead.
    """
    monkeypatch.setattr(transport, "_REQ_HEARTBEAT", 0.04)

    async def _slow(_ctx, _env):
        await asyncio.sleep(0.25)
        return None

    monkeypatch.setattr(verbs, "handle_inbound", _slow)
    ws = _FakeWS()
    raw = protocol.dumps(protocol.make_req("start-run", "id-w", {"run_id": "r-w"}, run_id="r-w"))

    asyncio.run(transport._dispatch_frame(ctx, ws, raw))

    beats = [f for f in ctx.frames if (f.get("payload") or {}).get("kind") == "heartbeat"]
    assert len(beats) >= 3, f"the dispatcher emitted {len(beats)} beats for a 0.25s handler"
    assert ws.sent, "a handler returning None must still be answered"


# --- a console that cannot encode the line must still show it ---------------
def test_a_cp936_console_gets_the_line_transliterated_not_dropped(monkeypatch, capsys):
    """The user's box is a Chinese Windows install. `print` of "tunnel…" raises
    UnicodeEncodeError there, and the old pump caught it and moved on — so those
    lines existed in the browser and nowhere else. Dropping is the bug; a '?' is
    not.
    """
    import builtins

    from unitport import term
    from unitport.runner import Runner

    calls = {"n": 0}
    real_print = builtins.print

    def _picky(*args, **kw):
        calls["n"] += 1
        text = args[0] if args else ""
        if calls["n"] == 1 and any(ord(c) > 0x2000 for c in str(text)):
            raise UnicodeEncodeError("gbk", str(text), 0, 1, "illegal multibyte sequence")
        return real_print(*args, **kw)

    class _Gbk:            # stdout whose encoding cannot take the ellipsis
        encoding = "gbk"

    class _Sys:
        stdout = _Gbk()

    monkeypatch.setattr(builtins, "print", _picky)
    monkeypatch.setattr(term, "sys", _Sys)
    # Driven through the SHIPPED echo path, not term.say directly: reverting
    # `_echo` to its old swallowing `print` left a term.say-only test green.
    Runner._echo("[helper] starting the Cloudflare Access tunnel…")
    monkeypatch.undo()

    out = capsys.readouterr().out
    assert "starting the Cloudflare Access tunnel" in out, "the line was dropped"
