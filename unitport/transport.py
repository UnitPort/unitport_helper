# -*- coding: utf-8 -*-
"""Outbound WebSocket transport to the per-device Durable Object relay
(LH-D2, design §2 / §11).

The helper dials **out** only: ``wss://svc.unitport.ai/helper/link?token=…`` →
Worker validates the helper token → routes to the ``HelperLink`` DO. No inbound
listener, no public IP. On connect the helper sends ``hello`` then
``report-capabilities``; then it serves the fixed verb set. Every inbound frame
passes the least-privilege gate (``protocol.assert_inbound_allowed``) before it
can reach a handler. Disconnects trigger reconnect with capped backoff.

``websockets`` is imported lazily so the rest of the CLI works without it.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Optional
from urllib.parse import urlencode

from . import config as _config
from . import protocol, verbs
from .errors import (
    CapabilityError,
    ConfigError,
    ProtocolError,
    RunError,
    SecurityError,
    TransportError,
    VerbError,
)
from .protocol import Verb

_BACKOFF_START = 1.0
_BACKOFF_MAX = 30.0
def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


_WATCHDOG_PERIOD = 5.0   # how often the sender-liveness check runs (s)
_WATCHDOG_STALL = 15.0   # a drain cycle this old with work queued = starvation
_PING_INTERVAL = 20
_PING_TIMEOUT = 20

# --- in-flight request heartbeat -------------------------------------------
# The browser times a request out on INACTIVITY, not wall clock: any frame for
# that link re-arms the clock. That rule is right, but it made the canvas
# dependent on the handler happening to be chatty — and two of them are not.
# `receive-bundle` narrates nothing while it materializes, and one large SFTP
# `put` reports nothing until the file is finished, so a real dispatch could sit
# silent past the browser's 90 s and be declared dead while it was working.
# A handler that is still running now SAYS SO on a fixed cadence: silence from
# here means genuinely stuck, which is the only thing the far end should ever
# read as stuck.
_REQ_HEARTBEAT = 10.0     # emit "still working" this often while a req runs (s)
_REQ_HEARTBEAT_ECHO = 6   # ...and print it locally every Nth beat (~1/min)

# Verbs that must NEVER queue behind a long-running one. Inbound frames are
# otherwise handled strictly in order, which is what the canvas relies on
# (receive-bundle then start-run) — but it also meant a `stop-run` sent during a
# 5-minute upload was not even READ until the upload it was trying to cancel had
# finished.
_URGENT_VERBS = frozenset({"stop-run", "stop-sim", "sim-command", "flow-action"})
_MAX_INFLIGHT = 200      # backstop against a flood of queued frames


def _ws_url(base_url: str, token: str) -> str:
    """Map the https/http base to a wss/ws link endpoint carrying the token."""
    if base_url.startswith("https://"):
        scheme = "wss://"
        rest = base_url[len("https://"):]
    elif base_url.startswith("http://"):
        scheme = "ws://"
        rest = base_url[len("http://"):]
    elif base_url.startswith(("wss://", "ws://")):
        scheme, rest = ("", base_url)
    else:
        raise TransportError(f"unrecognized base_url scheme: {base_url!r}")
    return f"{scheme}{rest.rstrip('/')}/helper/link?{urlencode({'token': token})}"


async def _run_connection(ctx: "verbs.HelperContext", uri: str) -> None:
    """One connection lifetime: connect → hello → capabilities → serve loop.

    Returns normally on a clean close; raises on connect/transport failure so the
    caller's reconnect loop can back off.
    """
    try:
        import websockets  # lazy: only needed to actually connect
    except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
        raise TransportError("websockets not installed — `pip install websockets`") from exc

    async with websockets.connect(
        uri, ping_interval=_PING_INTERVAL, ping_timeout=_PING_TIMEOUT, max_size=16 * 1024 * 1024
    ) as ws:
        # Telemetry path: the Runner's stdout-pump thread used to schedule ONE
        # ws.send PER LINE onto the loop (run_coroutine_threadsafe). An Isaac
        # launch floods thousands of lines in seconds — the loop drowned in
        # sends, missed protocol pings for >20s, and the link dropped exactly
        # while a run was starting. Now: threads enqueue; a single sender task
        # drains the queue and COALESCES consecutive plain log lines into one
        # frame (bounded), so the loop stays responsive under any log volume.
        loop = asyncio.get_running_loop()
        queue: "asyncio.Queue[dict]" = asyncio.Queue(maxsize=4000)

        def _offer(env: dict) -> None:
            offer_frame(queue, env, ctx)

        def _emit(env: dict) -> None:
            try:
                loop.call_soon_threadsafe(_offer, env)
            except Exception:  # noqa: BLE001 - loop may be closing; drop the frame
                pass

        drain_beat = {"at": loop.time()}

        async def _drain() -> None:
            while True:
                batch = [await queue.get()]
                while len(batch) < 64:
                    try:
                        batch.append(queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                for env in coalesce_tail(batch):
                    await ws.send(protocol.dumps(attach_shed(env, ctx)))
                    # SP-D7 ⑤: yield between sends. A tight send loop is exactly
                    # what starved the loop, missed protocol pings for >20s and
                    # dropped the link mid-launch. One explicit yield per frame
                    # costs nothing and keeps ping/pong scheduled.
                    await asyncio.sleep(0)
                drain_beat["at"] = loop.time()

        async def _watchdog() -> None:
            await sender_watchdog(ctx, queue, drain_beat, loop)

        ctx.emit = _emit
        ctx.link_loop = loop
        sender = asyncio.create_task(_drain())
        watchdog = asyncio.create_task(_watchdog())
        # Ordered by default, jumpable by the stop verbs. The `async for` loop
        # used to `await` each handler inline, so the socket was not even READ
        # while one ran: a `stop-run` sent during a multi-minute dispatch sat in
        # the kernel buffer until the thing it was cancelling had finished. The
        # lock preserves the ordering the canvas relies on (receive-bundle then
        # start-run) for everything else.
        serial = asyncio.Lock()
        inflight: set = set()

        async def _dispatch_one(frame) -> None:
            if _jumps_queue(frame):
                await _dispatch_frame(ctx, ws, frame)
                return
            async with serial:
                await _dispatch_frame(ctx, ws, frame)

        try:
            await ws.send(protocol.dumps(verbs.hello_frame(ctx)))
            await ws.send(protocol.dumps(verbs.capabilities_frame(ctx)))
            from . import term as t

            print(t.good("connected - this machine is now reachable from your canvas (Run -> Local)."))

            async for raw in ws:
                if len(inflight) >= _MAX_INFLIGHT:
                    _log_reject("REJECT", RuntimeError(
                        f"{len(inflight)} frames already in flight - dropping this one"))
                    continue
                task = asyncio.ensure_future(_dispatch_one(raw))
                inflight.add(task)
                task.add_done_callback(inflight.discard)
        finally:
            for task in (sender, watchdog, *list(inflight)):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            ctx.emit = verbs._noop_emit
            ctx.link_loop = None
            # A request this daemon sent is not answered on a closed link: fail it now, not at its timeout.
            for rid, fut in list(ctx.pending.items()):
                if not fut.done():
                    fut.set_exception(ConnectionError("the link to UnitPort closed"))
                ctx.pending.pop(rid, None)


def _is_plain_tail(env: dict) -> bool:
    """A tail-logs frame that carries only display text (no kind/done/metrics) —
    safe to coalesce with neighbours or shed under backpressure."""
    if env.get("verb") != "tail-logs":
        return False
    p = env.get("payload") or {}
    return "line" in p and "kind" not in p and not p.get("done")


def coalesce_tail(batch: list) -> list:
    """Merge runs of consecutive plain tail-log frames for the SAME run_id into
    one frame whose payload.line joins the lines with newlines (order
    preserved; capped by the caller's batch size). Structured frames
    (progress/metrics/done/results/errors) always pass through 1:1."""
    out: list = []
    for env in batch:
        if (
            out
            and _is_plain_tail(env)
            and _is_plain_tail(out[-1])
            and env.get("run_id") == out[-1].get("run_id")
            and len(out[-1]["payload"]["line"]) < 12000
        ):
            out[-1]["payload"]["line"] += "\n" + env["payload"]["line"]
        else:
            if _is_plain_tail(env):
                env = dict(env)
                env["payload"] = dict(env["payload"])
            out.append(env)
    return out


def offer_frame(queue, env: dict, ctx) -> None:
    """Enqueue, shedding under pressure — and COUNTING every shed (SP-D7 ④).

    Module-level so tests exercise the shipped path. Re-implementing this inside
    a test would prove only that the copy works.
    """
    try:
        queue.put_nowait(env)
    except asyncio.QueueFull:
        # Shed plain log lines first; structured frames replace the oldest
        # queued entry rather than being lost. Either way it is counted.
        if _is_plain_tail(env):
            ctx.shed_counts["plain"] += 1
            return
        try:
            queue.get_nowait()
            queue.put_nowait(env)
            ctx.shed_counts["evicted"] += 1
        except Exception:  # noqa: BLE001
            pass


def attach_shed(env: dict, ctx) -> dict:
    """Hang the accumulated shed counts on the next frame that can carry them.
    A drop with no outlet is a silent drop (SP-D7 ④)."""
    if env.get("verb") != "tail-logs":
        return env
    if not (ctx.shed_counts["plain"] or ctx.shed_counts["evicted"]):
        return env
    env = dict(env)
    env["payload"] = dict(env.get("payload") or {})
    env["payload"]["shed_since"] = dict(ctx.shed_counts)
    ctx.shed_counts["plain"] = 0
    ctx.shed_counts["evicted"] = 0
    return env


async def sender_watchdog(ctx, queue, beat, loop, period=None, stall=None) -> None:
    """SP-D7 ⑤: if the drain loop stops completing while work is queued, SAY SO.

    Module-level (not a closure) on purpose: an anti-starvation mechanism that
    cannot be unit-tested is a claim, not a guarantee. Silence here is what made
    the old log-flood incident surface as an unexplained reconnect minutes later.
    """
    period = _WATCHDOG_PERIOD if period is None else period
    stall = _WATCHDOG_STALL if stall is None else stall
    while True:
        await asyncio.sleep(period)
        stalled = loop.time() - beat["at"]
        if stalled > stall and not queue.empty():
            ctx.starvation_warns += 1
            from . import term as t2

            print(t2.warnc(
                f"  sender stalled {stalled:.0f}s with {queue.qsize()} frames queued "
                f"(starvation warning #{ctx.starvation_warns})"
            ))


def _peek_verb(raw) -> Optional[str]:
    """Read just the verb off an unparsed frame, to decide whether it may jump
    the queue. Deliberately tolerant: anything unreadable takes the ordered path
    and gets its real, reported parse error inside ``_dispatch_frame``."""
    import json

    try:
        env = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        v = env.get("verb")
        return v if isinstance(v, str) else None
    except Exception:  # noqa: BLE001
        return None


def _jumps_queue(raw) -> bool:
    """Whether a frame may be handled while an ordered one is still running.

    Two cases, and the second is easy to miss: the stop verbs (nobody can wait
    for the thing they are cancelling to finish first), and **replies**. A `res`
    resolves a future the helper itself is awaiting — put it behind a five-minute
    upload and the helper's own request times out while its answer sits unread.
    Replies carry no verb, so a verb-only test would have queued every one.
    """
    import json

    try:
        env = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False
    if env.get("kind") == protocol.KIND_RES:
        return True
    v = env.get("verb")
    return isinstance(v, str) and v in _URGENT_VERBS


async def _handle_with_heartbeat(ctx: "verbs.HelperContext", env: dict):
    """Run one inbound handler while a heartbeat says it is still running.

    The beat carries the verb and the elapsed seconds so the far end can show
    *what* is taking the time, not just that something is. It rides `tail-logs`
    — a verb the allowlist already carries — because a keepalive is not a new
    capability and must not widen the C11 surface to get one.
    """
    verb = str(env.get("verb") or "?")
    run_id = env.get("run_id") or (env.get("payload") or {}).get("run_id") or None
    loop = asyncio.get_running_loop()
    started = loop.time()
    task = asyncio.ensure_future(verbs.handle_inbound(ctx, env))
    beats = 0
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_REQ_HEARTBEAT)
            if done:
                return task.result()
            beats += 1
            elapsed = int(loop.time() - started)
            ctx.note(
                f"[helper] still working on {verb} ({elapsed}s elapsed)…",
                run_id or "",
                local=(beats % _REQ_HEARTBEAT_ECHO == 0),
                kind="heartbeat", verb=verb, elapsed_s=elapsed,
            )
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _dispatch_frame(ctx: "verbs.HelperContext", ws, raw) -> None:
    """Parse → gate → dispatch a single inbound frame. Security/protocol/verb
    errors are answered with an error frame and logged; they never tear down the
    connection (the red line is *reject the frame*, keep serving)."""
    frame_id = None
    try:
        env = protocol.parse_envelope(raw if isinstance(raw, str) else raw.decode("utf-8"))
        frame_id = env.get("id")
        protocol.assert_inbound_allowed(env)  # C11 red line
        if env.get("kind") == protocol.KIND_RES:
            # SP-D7 ③: correlate against requests WE initiated. Anything we
            # cannot match is COUNTED AND WARNED — the old code returned here
            # unconditionally, so a misrouted or late response simply vanished.
            fut = ctx.pending.pop(frame_id, None) if frame_id else None
            if fut is not None:
                if not fut.done():
                    fut.set_result(env)
            else:
                ctx.unmatched_res += 1
                _log_reject("UNMATCHED-RES", f"id={frame_id!r} (total {ctx.unmatched_res})")
            return
        resp = await _handle_with_heartbeat(ctx, env)
        if resp is not None:
            await ws.send(protocol.dumps(resp))
        elif frame_id is not None:
            await ws.send(protocol.dumps(protocol.make_res(frame_id, {"ok": True})))
    except SecurityError as exc:
        _log_reject("SECURITY", exc)
        with contextlib.suppress(Exception):
            await ws.send(protocol.dumps(protocol.make_error(frame_id, "forbidden", str(exc))))
    except (ProtocolError, VerbError, RunError, CapabilityError, ConfigError) as exc:
        # RunError/CapabilityError/ConfigError included: a failed start-run must
        # REJECT the frame, never tear down the link (it used to knock the whole
        # helper offline into a reconnect loop).
        _log_reject("REJECT", exc)
        with contextlib.suppress(Exception):
            await ws.send(protocol.dumps(protocol.make_error(frame_id, "bad_request", str(exc))))
    except Exception as exc:  # noqa: BLE001
        # Absolute backstop for the same red line: an unexpected bug in a
        # handler answers an error frame and KEEPS SERVING — one bad frame must
        # never take the whole helper offline.
        _log_reject("REJECT", exc)
        with contextlib.suppress(Exception):
            await ws.send(protocol.dumps(protocol.make_error(frame_id, "internal_error", f"{exc.__class__.__name__}: {exc}")))


def _log_reject(kind: str, exc: Exception) -> None:
    # Terminal-only; never logs token/payload contents.
    from . import term as t

    line = f"  [{kind}] {exc.__class__.__name__}: {exc}"
    print(t.bad(line) if kind == "SECURITY" else t.warnc(line))


async def serve(base_url: Optional[str] = None, stop: Optional[asyncio.Event] = None) -> None:
    """Connect-and-reconnect loop. Runs until ``stop`` is set or cancelled."""
    tok = _config.load_token()
    if not tok or not tok.get("access_token"):
        raise TransportError("not paired — run `unitport login` first")
    base = (base_url or tok.get("base_url") or _config.base_url()).rstrip("/")
    ctx = verbs.HelperContext(device_id=tok.get("device_id"))
    stop = stop or asyncio.Event()
    # A Training Flow outlives the daemon (flow.py): re-read the unfinished ones and resume them.
    try:
        await asyncio.to_thread(ctx.get_flows().load)
    except Exception as exc:  # noqa: BLE001 - a flow that cannot be re-read must not keep the link down
        print("[helper] could not re-read the training flows on this machine: %s" % exc)

    from . import term as t

    backoff = _BACKOFF_START
    tried_refresh = False
    while not stop.is_set():
        # Re-read the token each cycle so a `refresh` between reconnects is picked up.
        tok = _config.load_token() or tok
        uri = _ws_url(base, tok["access_token"])
        try:
            await _run_connection(ctx, uri)
            ctx.last_disconnect = {"reason": "clean_close", "detail": "", "at": _now_iso()}
            backoff = _BACKOFF_START  # clean close → reset
            tried_refresh = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - transport is best-effort, keep retrying
            # SP-D7 ⑤: remember WHY, so the next `hello` can tell the browser.
            ctx.last_disconnect = {
                "reason": exc.__class__.__name__,
                "detail": str(exc)[:200],
                "at": _now_iso(),
            }
            status = _auth_status(exc)
            if status in (401, 403):
                # The helper access token is expired or invalid. The 1h access
                # token is meant to be silently refreshed with the 90d refresh
                # token — do that once, then retry immediately. If refresh is
                # rejected too (secret changed / device revoked / refresh
                # expired), tell the user LOUDLY to re-pair — silent retry of a
                # dead token was the "401 forever" bug.
                if not tried_refresh:
                    tried_refresh = True
                    try:
                        from . import pairing

                        await asyncio.to_thread(pairing.refresh, base)
                        print(t.good("access token expired — refreshed; reconnecting…"))
                        backoff = _BACKOFF_START
                        continue
                    except Exception as rexc:  # noqa: BLE001
                        print(t.bad(f"  authorization rejected (HTTP {status}); token refresh failed: {rexc}"))
                        print(t.warnc("  This device needs re-pairing — run  `unitport login`  again."))
                else:
                    print(t.bad(f"  still unauthorized (HTTP {status}) after refresh."))
                    print(t.warnc("  Run  `unitport login`  again to re-pair this machine."))
                    tried_refresh = False
            else:
                print(t.warnc(f"  link down ({exc.__class__.__name__}: {exc}); reconnecting in {backoff:.0f}s"))
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            backoff = min(_BACKOFF_MAX, backoff * 2)


def _auth_status(exc: Exception):
    """Extract an HTTP status from a websockets handshake failure (401/403 etc.).
    Handles the several exception shapes across websockets versions, with a
    string-parse fallback ('server rejected WebSocket connection: HTTP 401')."""
    import re

    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None) or getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code:
        try:
            return int(code)
        except (TypeError, ValueError):
            pass
    m = re.search(r"HTTP\s+(\d{3})", str(exc))
    return int(m.group(1)) if m else None


def _print_up_banner(base: str) -> None:
    """Explain — every time `unitport up` runs, in COLOR — what this daemon is,
    whether it can reach Isaac, and how to wire Isaac / resources / compile.
    Headless design (§10) → the terminal is the only place the human sees state,
    so success/warning/error must be visually distinct."""
    from pathlib import Path

    from . import __version__
    from . import capabilities as _caps
    from . import compileshim as _cs
    from . import term as t

    cfg = _config.load_config()
    tok = None
    try:
        tok = _config.load_token()
    except Exception:
        tok = None

    print()
    print(t.title(f"  UnitPort helper v{__version__}") + t.dim("  - headless training agent"))
    print(t.dim("  This machine becomes a training target for your UnitPort canvas:"))
    print(t.dim("  the canvas compiles your graph, runs it here on this box's GPU/"))
    print(t.dim("  engine, and streams progress + the result bundle back."))
    print(t.dim("  (No arbitrary commands - only the fixed training verbs.)"))
    print()
    print("    cloud    : " + t.hl(base))
    if tok and tok.get("uid"):
        print("    account  : " + t.good("paired") + t.dim(f"  (uid={tok.get('uid')})"))
    else:
        print("    account  : " + t.bad("NOT paired") + "  ->  run " + t.hl("unitport login") + " first")

    isaac = (cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}
    isaac_py = isaac.get("python")
    launcher = isaac.get("launcher")
    if isaac_py and Path(isaac_py).exists():
        line = "    isaac    : " + t.good(isaac_py)
        if not launcher or not Path(str(launcher)).exists():
            line += t.warnc("  (launcher missing: unitport config isaac-autodetect)")
        print(line)
    elif isaac_py:
        print("    isaac    : " + t.bad(isaac_py + "  (PATH MISSING - re-set it)"))
    else:
        found = _caps.discover_isaac()
        if found.get("python") or found.get("launcher"):
            print("    isaac    : " + t.warnc("not set") + " - candidate found. One-shot: " + t.hl("unitport config isaac-autodetect"))
        else:
            print("    isaac    : " + t.warnc("not set") + " (not auto-used). Set " + t.hl("unitport config isaac-python <...>"))

    roots = (cfg.get("resource", {}) or {}).get("roots", []) or []
    if roots:
        print("    assets   : " + t.good(f"{len(roots)} resource root(s)"))
    else:
        print("    assets   : " + t.dim("none") + " - add with " + t.hl("unitport config add-root <folder>"))

    cs = _cs.status(cfg)
    if cs["available"]:
        print("    compile  : " + t.good("cloud") + t.dim(f"  (+ dev-fallback wired: backend={cs['backend_dir']})"))
    else:
        print("    compile  : " + t.good("cloud") + t.dim("  (canvas compiles in the cloud; the helper consumes env_cfg.source)"))

    from . import finalizeshim as _fs

    fs = _fs.status(cfg)
    if fs.get("available"):
        print("    export   : " + t.good("policy bundles") + t.dim("  (onnx + DeployContract on training finish)"))
    else:
        print("    export   : " + t.warnc("off") + " - " + (fs.get("reason") or "policy export unavailable")
              + ": " + t.hl("unitport config finalize-python <python.exe>"))

    print()
    print(t.dim("  Next: ") + t.hl("unitport doctor") + t.dim(" self-checks, ") + t.hl("unitport status") + t.dim(" shows config."))
    print(t.dim("  Then in the canvas set Run -> Local and press Run. Keep this open (Ctrl-C to stop)."))
    print()


def run(base_url: Optional[str] = None) -> int:
    """Blocking entrypoint for ``unitport up``. Returns a process exit code."""
    from . import term as _term

    _term.setup_stdout()   # reached directly by embedders too, not only via cli.main
    tok = None
    try:
        tok = _config.load_token()
    except Exception:
        tok = None
    base = (base_url or (tok or {}).get("base_url") or _config.base_url()).rstrip("/")
    _print_up_banner(base)
    try:
        asyncio.run(serve(base_url))
    except KeyboardInterrupt:
        from . import term as t

        print("\n" + t.dim("  stopped."))
        return 0
    except TransportError as exc:
        from . import term as t

        print(t.bad(f"  {exc}"))
        return 1
    return 0
