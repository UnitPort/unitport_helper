# -*- coding: utf-8 -*-
"""Verb dispatch (contract C11 §4).

Two halves:

  * **Outbound builders** — helper→cloud frames the daemon pushes (``hello``,
    ``report-capabilities``; ``publish-asset-index`` lands in the P3 tail).
  * **Inbound dispatch** — ``handle_inbound`` receives an already-gated
    (allowlist-passed, see ``protocol.assert_inbound_allowed``) cloud→helper
    frame and routes it: ``receive-bundle`` (materialize, LH-P4),
    ``start-run`` / ``stop-run`` (train subprocess, LH-P5), ``start-sim`` /
    ``stop-sim`` (interactive sim2sim viewer, simulation_design.md §4). Telemetry
    (``tail-logs``) and ``push-results`` are emitted asynchronously by the
    Runner via ``ctx.emit``.

The security boundary is upstream in ``protocol``; this module never widens it.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Optional

from . import bundle as _bundle
from . import capabilities as _caps
from . import config as _config
from . import confirm as _confirm
from . import protocol
from .errors import VerbError
from .protocol import Verb


def _noop_emit(_env: Dict[str, Any]) -> None:
    """Default cloud sender: drops frames (used before a link is bound / in tests)."""


class StreamSession:
    """One browser session's bridged-tier stream.

    `stopper` is the hook 5c uses to kill the physics subprocess. The important
    property in 5b is that stop() is REACHABLE from an inbound unsubscribe —
    that is the whole "browser closed, stop burning the engine" safety line, and
    it is what the mutation check kills to prove the loop is real.
    """

    def __init__(self, sid: str, run_id: str = ""):
        self.sid = sid
        self.run_id = run_id
        self.active = True
        self.stopped_reason: Optional[str] = None
        self.cmd: Dict[str, float] = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        self.rate = 1.0
        self.playing = True
        self.seq = -1
        self.pending_cmd: Optional[Dict[str, Any]] = None
        self.stopper: Optional[Callable[[], None]] = None

    def stop(self, reason: str) -> None:
        if not self.active:
            return
        self.active = False
        self.stopped_reason = reason
        if self.stopper is not None:
            try:
                self.stopper()
            except Exception:  # noqa: BLE001 - a failing stopper must not mask the stop
                pass


class HelperContext:
    """Per-connection state passed to handlers. Kept tiny on purpose."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, device_id: Optional[str] = None):
        self.cfg = cfg if cfg is not None else _config.load_config()
        self.device_id = device_id or _config.get_or_create_device_id()
        tok = None
        try:
            tok = _config.load_token()
        except Exception:
            tok = None
        self.paired_uid = (tok or {}).get("uid") or ""
        # run_id -> {"run": MaterializedRun, ...}
        self.runs: Dict[str, Any] = {}
        # Thread-safe helper→cloud sender; transport rebinds this per connection.
        self.emit: Callable[[Dict[str, Any]], None] = _noop_emit
        self._runner = None
        # id -> Future, for responses to requests WE initiated. Inbound `res`
        # frames used to be dropped on the floor with a "correlation lands
        # later" comment; unmatched ones are now counted and warned about
        # instead of vanishing (SP-D7 ③).
        self.pending: Dict[str, Any] = {}
        self.unmatched_res = 0
        # Why the previous connection ended, surfaced to the browser in the next
        # `hello` so a drop is never invisible on the far end (SP-D7 ⑤).
        self.last_disconnect: Optional[Dict[str, Any]] = None
        self.shed_counts: Dict[str, int] = {"plain": 0, "evicted": 0}
        self.starvation_warns = 0
        # sid -> StreamSession. The bridged tier's per-browser-session state
        # (simulation_design.md §8). 5c attaches the actual physics subprocess;
        # 5b owns subscribe/unsubscribe and the no-subscriber backpressure loop.
        self.streams: Dict[str, "StreamSession"] = {}
        # Puts a dispatch or a launch-path change to the person at this terminal
        # (audit SEC-06). Tests swap it; nothing the cloud sends can.
        self.confirm: Callable[..., Awaitable[None]] = _confirm.ask
        self._flows = None
        # The event loop of the live link (transport sets it per connection, None while disconnected).
        self.link_loop = None

    def request(self, verb: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
        """Send a helper->cloud request over the live link and wait for its answer, from a worker THREAD (never the
        link's own loop). Raises ``flow.LinkDown`` while there is no link or no answer came."""
        import asyncio
        import secrets

        from .flow import LinkDown

        loop = self.link_loop
        if loop is None or loop.is_closed():
            raise LinkDown("this machine is not connected to UnitPort right now")

        async def _go() -> Dict[str, Any]:
            rid = "h-" + secrets.token_hex(8)
            fut = loop.create_future()
            self.pending[rid] = fut
            try:
                self.emit(protocol.make_req(verb, rid, payload))
                return await asyncio.wait_for(fut, timeout)
            finally:
                self.pending.pop(rid, None)

        try:
            return asyncio.run_coroutine_threadsafe(_go(), loop).result(timeout + 5)
        except LinkDown:
            raise
        except Exception as exc:  # noqa: BLE001 - timeout, closed loop, dropped link: all mean "no answer yet"
            raise LinkDown("UnitPort did not answer (%s)" % (str(exc) or exc.__class__.__name__))

    def get_flows(self):
        """The Training Flow orchestrator of this daemon (flow.py), created on first use."""
        if self._flows is None:
            from .flow import FlowManager

            self._flows = FlowManager(self)
        return self._flows

    def get_runner(self):
        if self._runner is None:
            from .runner import Runner

            self._runner = Runner(self)
        return self._runner

    # --- narration -----------------------------------------------------------
    # ONE call says a thing on BOTH ends. The daemon used to narrate a dispatch
    # (tunnel, handshake, upload, launch) to the BROWSER only — `_emit_log` just
    # called `ctx.emit` — so the machine actually doing the work printed nothing
    # at all and the user could not tell a slow step from a wedged one. Anything
    # worth telling the canvas is worth telling the terminal in front of the
    # person whose GPU it is, so the two ends can never disagree about where a
    # dispatch got to.
    def note(self, line: str, run_id: str = "", *, local: bool = True, **extra: Any) -> None:
        if local:
            try:
                from . import term as _t

                print(_t.dim(line) if line.startswith("[helper]  ") else line)
            except Exception:  # noqa: BLE001 - console quirks must never break a run
                pass
        payload: Dict[str, Any] = {"line": line}
        payload.update(extra)
        try:
            self.emit(protocol.make_event(Verb.TAIL_LOGS, payload, run_id=run_id or None))
        except Exception:  # noqa: BLE001 - a dropped narration frame is not fatal
            pass

    def stage(self, step: str, line: str, run_id: str = "", *, pct: Optional[float] = None,
              local: bool = True) -> None:
        """A NAMED point in a dispatch (`bundle` / `tunnel` / `upload` / `launch`).

        Structured on purpose: the browser cannot draw a progress bar out of a
        sentence, and it had nothing else — the run bar sat at 2% from dispatch
        until the first training iteration, however many minutes that took.
        """
        extra: Dict[str, Any] = {"kind": "stage", "step": step}
        if pct is not None:
            extra["pct"] = round(float(pct), 1)
        self.note(line, run_id, local=local, **extra)


# ---------------------------------------------------------------------------
# Outbound builders (helper → cloud)
# ---------------------------------------------------------------------------
def hello_frame(ctx: HelperContext) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"device_id": ctx.device_id, "helper_version": _version()}
    # SP-D7 ⑤: a dropped link is reported to the FAR end too. The reason is
    # printed locally the moment it happens, but the browser only learns of it
    # on reconnect — without this it just sees a gap and assumes all is well.
    if ctx.last_disconnect:
        payload["last_disconnect"] = ctx.last_disconnect
    if ctx.unmatched_res or ctx.starvation_warns:
        payload["link_health"] = {"unmatched_res": ctx.unmatched_res,
                                  "starvation_warns": ctx.starvation_warns}
    return protocol.make_event(Verb.HELLO, payload=payload)


def capabilities_frame(ctx: HelperContext) -> Dict[str, Any]:
    manifest = _caps.build_manifest(ctx.cfg, ctx.device_id)
    return protocol.make_event(Verb.REPORT_CAPABILITIES, payload=manifest)


def _version() -> str:
    from . import __version__

    return __version__


# ---------------------------------------------------------------------------
# Inbound dispatch (cloud → helper) — verb already allowlist-gated upstream
# ---------------------------------------------------------------------------
async def handle_inbound(ctx: HelperContext, env: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    verb = env.get("verb")
    handler = _INBOUND.get(verb)
    if handler is None:  # should be impossible: gate ran first
        raise VerbError(f"no handler registered for gated verb {verb!r}")
    return await handler(ctx, env)


async def _handle_receive_bundle(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    bundle = env.get("payload") or {}
    rid = str(bundle.get("run_id") or env.get("run_id") or "")
    # ARRIVAL is a fact worth stating. This handler used to emit nothing at all,
    # on either end: the canvas said "dispatching…" and the helper printed
    # nothing, so a bundle that landed and a bundle still in flight looked the
    # same for as long as materialize took.
    ctx.stage("bundle", "[helper] bundle received for %s (%s) — %s"
              % (rid or "?", bundle.get("backend") or "?", _size_note(bundle)),
              rid, pct=0.0)
    # Nothing touches the disk until the person at this machine allows it: the
    # bundle's source is about to become a program that runs here (SEC-06).
    checked = _bundle.precheck(bundle, ctx.paired_uid)
    spec = bundle.get("spec") or {}
    # A policy pin naming a file on this machine is the orchestrator's alone (flow.py).
    from . import policies as _policies

    _policies.refuse_local_sources(spec.get("launch"))
    method = str(spec.get("algorithm") or "?")
    if spec.get("max_iterations"):
        method += " · %s iterations" % spec.get("max_iterations")
    ctx.stage("bundle", "[helper] waiting for you to allow this run in the UnitPort helper "
              "window on your machine…", rid, local=False)
    await ctx.confirm(
        "run training on this machine",
        [("project", checked["provenance"].get("canvas_project") or "—"),
         ("run", checked["run_id"]),
         ("method", method)],
        "Allow it only if you just pressed Run in UnitPort yourself.")
    # materialize may run the compile chain (raw-webcanvas path) + disk IO; keep it
    # off the event loop so the live link stays responsive.
    run = await asyncio.to_thread(_bundle.materialize, bundle, ctx.paired_uid, ctx.cfg)
    ctx.runs[run.run_id] = {"run": run}
    ctx.stage("bundle", "[helper] bundle materialized -> %s" % run.run_dir, run.run_id, pct=100.0)
    return protocol.make_res(
        env.get("id"),
        {"ok": True, "run_id": run.run_id, "run_dir": str(run.run_dir), "config_file": str(run.config_file)},
        run_id=run.run_id,
    )


def _size_note(bundle: Dict[str, Any]) -> str:
    """How big the thing that just arrived is, in one fragment. Reported because
    "received" alone does not distinguish a 4 KB config from a 12 MB payload,
    and the wait that follows is proportional to exactly that."""
    import json

    try:
        n = len(json.dumps(bundle, ensure_ascii=False).encode("utf-8"))
    except Exception:  # noqa: BLE001
        return "size unknown"
    return "%.1f KB" % (n / 1024.0) if n < 1 << 20 else "%.1f MB" % (n / 1048576.0)


async def _handle_start_run(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    payload = env.get("payload") or {}
    run_id = env.get("run_id") or payload.get("run_id")
    if not run_id:
        raise VerbError("start-run requires run_id")
    entry = ctx.runs.get(run_id)
    if not entry:
        raise VerbError(f"no materialized bundle for run_id {run_id!r} — send receive-bundle first")

    # `target` present → run on a bound cloud server over SSH (§15, LH-D7).
    # Absent → local execution, exactly as before. Same materialized bundle
    # either way; only the host differs.
    target = payload.get("target")
    if target:
        target_id = target.get("target_id") if isinstance(target, dict) else str(target)
        if not target_id:
            raise VerbError("start-run target requires a target_id")

        def _remote():
            from . import compute

            creds = compute.fetch_target_secret(str(target_id), ctx.cfg)
            return ctx.get_runner().start_remote(entry["run"], str(target_id), creds)

        receipt = await asyncio.to_thread(_remote)
        return protocol.make_res(env.get("id"), {"ok": True, **receipt}, run_id=run_id)

    # Off the event loop: subprocess launch can block (Isaac spin-up), and a
    # blocked loop misses websocket pings → the link drops mid-start.
    receipt = await asyncio.to_thread(ctx.get_runner().start, entry["run"])
    return protocol.make_res(env.get("id"), {"ok": True, **receipt}, run_id=run_id)


async def _handle_test_compute_target(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    """SSH-doctor a bound cloud server (§15.3) — the real "Test connection".
    Fetch the credential from the relay, probe the remote, cache the discovered
    profile (python / launcher / isaac) so a later `start-run {target}` can
    dispatch there, and report reachability + GPU/Isaac back to the browser."""
    import asyncio

    payload = env.get("payload") or {}
    target_id = payload.get("target_id") or payload.get("id")
    if not target_id:
        raise VerbError("test-compute-target requires target_id")

    def _probe() -> Dict[str, Any]:
        from . import compute
        from . import config as _config

        creds = compute.fetch_target_secret(str(target_id), ctx.cfg)
        info = ctx.get_runner().test_compute_target(creds)
        profile: Dict[str, Any] = {"probed": True}
        for k in ("python", "launcher", "isaac_lab_path", "workspace",
                  # §15.8: how to invoke and where. isaaclab_sh decides whether
                  # the launch goes through the tree's own entry point; the
                  # runtime/container pair decides whether it goes through
                  # `docker exec` at all.
                  "isaaclab_sh", "runtime", "transport", "container_name",
                  # IT-D11: the server's measured Isaac Lab, checked before every run.
                  "isaac_lab_version", "isaac_lab_target"):
            if info.get(k) is not None and info.get(k) != "":
                profile[k] = info[k]
        _config.set_remote_target(str(target_id), profile)
        ctx.cfg = _config.load_config()
        return info

    info = await asyncio.to_thread(_probe)
    return protocol.make_res(env.get("id"), {"ok": True, "target_id": str(target_id), **info})


async def _handle_stop_run(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    payload = env.get("payload") or {}
    run_id = env.get("run_id") or payload.get("run_id")
    if not run_id:
        raise VerbError("stop-run requires run_id")
    # terminate→wait(8s)→kill can block up to 8s — keep it off the event loop.
    stopped = await asyncio.to_thread(ctx.get_runner().stop, run_id)
    return protocol.make_res(env.get("id"), {"ok": True, "run_id": run_id, "stopped": stopped}, run_id=run_id)


# ---------------------------------------------------------------------------
# sync-runs (design §9 运行托管, 2026-07-17) — read-only listing of this
# machine's persisted runs so a reopened page can reattach: adopt the live run,
# replay the metrics tail, and back-register a missed results manifest.
# ---------------------------------------------------------------------------
async def _handle_sync_runs(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    from pathlib import Path

    from . import results as _results

    payload = env.get("payload") or {}

    def _collect() -> Dict[str, Any]:
        runner = ctx.get_runner()
        runs = _results.list_runs(
            ctx.cfg,
            ctx.paired_uid,
            project=payload.get("project"),
            limit=int(payload.get("limit") or 20),
        )
        for r in runs:
            r["active"] = runner.is_active(r["run_id"])
            if r.get("status") == "running" and not r["active"] and r.get("remote"):
                # A REMOTE run is detached on purpose: the helper going down does
                # not stop it. Try to re-adopt it before calling it stale, or a
                # restart would leave a live (paid-for) GPU run invisible.
                # §15.10 / T1.
                try:
                    from . import bundle as _bundle

                    mrun = _bundle.adopt_run(ctx.cfg, ctx.paired_uid, r["run_id"])
                    if runner.reattach_remote(mrun, r):
                        r["active"] = True
                        r["reattached"] = True
                except Exception as exc:  # noqa: BLE001 - never let one bad run break the listing
                    r["reattach_error"] = str(exc)[:200]
            if r.get("status") == "running" and not r["active"]:
                # run.json says running but no live subprocess handle (helper
                # restarted) — report honestly, never pretend it's attached.
                r["status"] = "stale"
        if payload.get("include_metrics") and runs:
            target = payload.get("run_id") or runs[0]["run_id"]
            for r in runs:
                if r["run_id"] == target:
                    r["metrics"] = _results.read_metrics_tail(
                        Path(r["run_dir"]), int(payload.get("metrics_tail") or 1200)
                    )
                    # full run log tail too — reconnect must restore the log pane,
                    # not only the chart series
                    r["log"] = _results.read_log_tail(Path(r["run_dir"]))
        # Training Flows on this machine (flow.py), in the relay's status shape.
        flows = ctx.get_flows().statuses(project=payload.get("project"),
                                         limit=int(payload.get("limit") or 20))
        return {"runs": runs, "flows": flows}

    out = await asyncio.to_thread(_collect)
    return protocol.make_res(env.get("id"), {"ok": True, **out})


# ---------------------------------------------------------------------------
# sim2sim local review (start-sim / stop-sim, simulation_design.md §4) — launch an
# interactive viewer on THIS machine against an already-materialized bundle.
# Same least-privilege shape as start-run: enumerated payload, whitelisted
# launcher, own-canvas bundle only (enforced at receive-bundle time).
# ---------------------------------------------------------------------------
async def _handle_start_sim(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    payload = env.get("payload") or {}
    run_id = env.get("run_id") or payload.get("run_id")
    if not run_id:
        raise VerbError("start-sim requires run_id")
    entry = ctx.runs.get(run_id)
    if not entry:
        # Not in this daemon session — adopt the persisted run from disk (the
        # normal case: reviewing a finished training run after a helper restart,
        # or a run dispatched from an earlier page session). Owner-gated,
        # fail-loud when the run never lived on this machine.
        run = await asyncio.to_thread(_bundle.adopt_run, ctx.cfg, ctx.paired_uid, str(run_id))
        entry = {"run": run}
        ctx.runs[run_id] = entry
    engine = payload.get("engine")
    if not engine:
        raise VerbError("start-sim requires engine ('mujoco' | 'isaac_sim')")
    # Streaming is OPT-IN. Absent (or false) `stream` keeps the historical
    # behaviour exactly: launch the viewer on the user's own display.
    stream_sid = ""
    if payload.get("stream"):
        stream_sid = payload.get("sid") or ""
        if not stream_sid:
            raise VerbError("start-sim with stream:true requires payload.sid")
        if stream_sid not in ctx.streams:
            ctx.streams[stream_sid] = StreamSession(stream_sid, str(run_id))
    # The robot MJCF travels WITH the command. This package ships no robot asset
    # and fetches none: the canvas derives the model from the user's own
    # Menagerie copy and hands it over, so the local viewer plays exactly what
    # the in-page player does. Validated like any other payload field — it is
    # written to a file inside the run dir and passed as an enumerated argument,
    # never executed (C11 §7).
    model_mjcf = payload.get("model_mjcf") or ""
    if model_mjcf:
        if not isinstance(model_mjcf, str):
            raise VerbError("start-sim model_mjcf must be a string")
        if len(model_mjcf) > 4_000_000:
            raise VerbError("start-sim model_mjcf is too large (> 4 MB) — a collision-only "
                            "MJCF is a few KB; this is not one")
        if "<mujoco" not in model_mjcf[:4096]:
            raise VerbError("start-sim model_mjcf does not look like an MJCF (no <mujoco> element)")
    # The robot's own joint names travel with the command for the same reason
    # the model does: only the canvas holds the registry table that says which
    # physical joint each policy role binds. Absent, the viewer resolves what it
    # can and refuses by name rather than guessing a spelling.
    joint_names = payload.get("joint_names") or None
    if joint_names is not None:
        if not isinstance(joint_names, dict) or len(joint_names) > 512:
            raise VerbError("start-sim joint_names must be an object of at most 512 entries")
        if not all(isinstance(k, str) and isinstance(v, str) and k and v
                   and len(k) <= 200 and len(v) <= 200 for k, v in joint_names.items()):
            raise VerbError("start-sim joint_names maps a role to a joint name; both must be "
                            "non-empty strings of at most 200 characters")
    # The robot's own body names, for the bodies a recorded sensor is mounted on (the canvas's IR-role match).
    body_names = payload.get('body_names') or None
    if body_names is not None:
        if not isinstance(body_names, dict) or len(body_names) > 512:
            raise VerbError('start-sim body_names must be an object of at most 512 entries')
        if not all(isinstance(k, str) and isinstance(v, str) and k and v
                   and len(k) <= 200 and len(v) <= 200 for k, v in body_names.items()):
            raise VerbError('start-sim body_names maps a recorded body to a model body; both must be '
                            'non-empty strings of at most 200 characters')
    model_source = payload.get('model_source')
    if model_source is not None and not isinstance(model_source, dict):
        raise VerbError('start-sim model_source must be an object')
    # The training scene the canvas resolved (unitport.scene_instance/v1, or v2 for an authored scene), sent when the
    # policy reads the terrain or trained in an authored scene. Written to a file in the run dir and checked by
    # review_terrain before the viewer composes it; never executed.
    scene_instance = payload.get('scene_instance')
    if scene_instance is not None:
        if not isinstance(scene_instance, dict) or scene_instance.get('schema') not in (
                'unitport.scene_instance/v1', 'unitport.scene_instance/v2'):
            raise VerbError('start-sim scene_instance must be a unitport.scene_instance/v1 or v2 object')
        import json
        if len(json.dumps(scene_instance, separators=(',', ':'))) > 12_000_000:
            raise VerbError('start-sim scene_instance is too large (> 12 MB)')
    # NOTE: stream_sid is deliberately NOT passed here, preserving the behaviour
    # this handler already had. It looks like an omission (Runner.start_sim binds
    # the loopback listener off stream_sid, so `stream:true` currently registers
    # a StreamSession that nothing ever feeds) — but that is a separate defect
    # from the asset removal and is not being changed in the same breath.
    receipt = await asyncio.to_thread(
        ctx.get_runner().start_sim,
        entry["run"],
        str(engine),
        str(payload.get("scene_id") or "flat_ground"),
        payload.get("policy_ref"),
        model_mjcf=model_mjcf,
        joint_names=joint_names,
        model_source=model_source,
        scene_instance=scene_instance,
        body_names=body_names,
    )
    return protocol.make_res(env.get("id"), {"ok": True, **receipt}, run_id=run_id)


async def _handle_stop_sim(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    payload = env.get("payload") or {}
    run_id = env.get("run_id") or payload.get("run_id")
    if not run_id:
        raise VerbError("stop-sim requires run_id")
    stopped = await asyncio.to_thread(ctx.get_runner().stop, run_id)
    return protocol.make_res(env.get("id"), {"ok": True, "run_id": run_id, "stopped": stopped}, run_id=run_id)


# ---------------------------------------------------------------------------
# configure — the browser widget's local-config surface (C11 extension).
# ENUMERATED actions only; every path argument is validated on THIS machine.
# ---------------------------------------------------------------------------
_ENGINE_FIELDS = {
    # isaac_lab is the only TRAINING backend (SB3/MuJoCo is retired); the mujoco
    # block is REVIEW only. sim_launcher = the whitelisted viewer entry script
    # `start-sim` may launch (simulation_design.md §4): engine=mujoco uses
    # installs.mujoco, engine=isaac_sim uses installs.isaac_lab.
    "isaac_lab": {"python", "launcher", "isaac_lab_path", "sim_launcher"},
    "mujoco": {"python", "sim_launcher"},
}


def _cfg_snapshot(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Token-free view of config the widget renders + edits."""
    from . import compileshim

    return {
        "installs": cfg.get("installs", {}) or {},
        "resource": {"roots": (cfg.get("resource", {}) or {}).get("roots", []) or []},
        "workspace": (cfg.get("workspace", {}) or {}).get("dir"),
        "compile": compileshim.status(cfg),
        "cloud": (cfg.get("cloud", {}) or {}).get("base_url"),
    }


def _require_existing(value: Any, what: str):
    from pathlib import Path

    if not value:
        raise VerbError(f"{what}: path is required")
    p = Path(str(value)).expanduser()
    if not p.exists():
        raise VerbError(f"{what}: path does not exist on this machine: {value}")
    return p


def _do_configure(ctx: HelperContext, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    from pathlib import Path

    if action == "get":
        return {"config": _cfg_snapshot(_config.load_config())}
    if action == "doctor":
        from . import doctor

        return {"checks": [{"status": s, "message": m} for s, m in doctor.collect()]}
    if action == "isaac-autodetect":
        found = _caps.discover_isaac()
        applied = {}
        for field in ("python", "launcher", "isaac_lab_path"):
            if found.get(field):
                _config.set_engine_field("isaac_lab", field, found[field])
                applied[field] = found[field]
        if found.get("workspace"):
            _config.set_workspace(found["workspace"])
            applied["workspace"] = found["workspace"]
        if found.get("compile_python"):
            _config.set_compile_field("python", found["compile_python"])
            applied["compile_python"] = found["compile_python"]
        ctx.cfg = _config.load_config()
        return {"applied": applied, "config": _cfg_snapshot(ctx.cfg), "_changed": bool(applied)}
    if action == "probe-envs":
        return {"environments": _caps.discover_pythons(_config.load_config())}

    # --- mutations (each validates its path on this host) ---
    if action == "set-engine":
        engine, field, value = payload.get("engine"), payload.get("field"), payload.get("value")
        if engine not in _ENGINE_FIELDS or field not in _ENGINE_FIELDS[engine]:
            raise VerbError(f"invalid engine/field: {engine}.{field}")
        _require_existing(value, f"{engine}.{field}")
        _config.set_engine_field(engine, field, str(value))
    elif action == "add-root":
        p = _require_existing(payload.get("path"), "resource root")
        if not p.is_dir():
            raise VerbError(f"resource root must be a directory: {payload.get('path')}")
        _config.add_resource_root(str(p))
    elif action == "remove-root":
        _config.remove_resource_root(str(payload.get("path") or ""))
    elif action == "set-workspace":
        p = Path(str(payload.get("path") or "")).expanduser()
        if not str(p).strip():
            raise VerbError("workspace: path is required")
        if not p.parent.exists():
            raise VerbError(f"workspace parent dir does not exist: {p.parent}")
        _config.set_workspace(str(p))
    elif action == "set-compile":
        field, value = payload.get("field"), payload.get("value")
        p = _require_existing(value, f"compile.{field}")
        if field == "backend_dir":
            if not (p / "app" / "compile").is_dir():
                raise VerbError("compile backend dir must contain app/compile")
        elif field == "user_config_dir":
            if not (p / "registers" / "robots_custom.json").exists():
                raise VerbError("compile user dir must contain registers/robots_custom.json")
        elif field == "python":
            info = _caps.probe_python(str(p))
            pk = (info or {}).get("packages", {}) or {}
            if not (pk.get("numpy") and pk.get("mujoco")):
                raise VerbError("that interpreter lacks numpy+mujoco (both needed to compile). Pick one with both.")
        else:
            raise VerbError(f"invalid compile field: {field}")
        _config.set_compile_field(field, str(value))
    elif action == "set-base-url":
        url = str(payload.get("url") or "")
        if not url.startswith(("http://", "https://")):
            raise VerbError("base-url must be http(s)")
        _config.set_base_url(url)
    else:
        raise VerbError(f"unknown configure action: {action!r}")

    ctx.cfg = _config.load_config()
    return {"config": _cfg_snapshot(ctx.cfg), "_changed": True}


# The mutations that choose what this helper executes or where it reads and
# writes, each with the words the confirmation shows. `isaac-autodetect` is not
# here: it applies only what it found on this disk itself.
_CONFIRMED_CONFIGURE = {
    "set-engine": "program used for training or review",
    "set-compile": "local compile program",
    "set-workspace": "workspace folder",
    "add-root": "folder the helper may read",
    "set-base-url": "cloud address",
}


def _configure_value(payload: Dict[str, Any]) -> str:
    if payload.get("action") == "set-engine":
        return "%s.%s = %s" % (payload.get("engine"), payload.get("field"), payload.get("value"))
    if payload.get("action") == "set-compile":
        return "%s = %s" % (payload.get("field"), payload.get("value"))
    return str(payload.get("path") or payload.get("url") or "—")


async def _handle_configure(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    payload = env.get("payload") or {}
    action = payload.get("action") or "get"
    if action in _CONFIRMED_CONFIGURE:
        ctx.note("[helper] waiting for you to allow this settings change in the UnitPort "
                 "helper window on your machine…", local=False)
        await ctx.confirm(
            "change this helper's settings",
            [("change", _CONFIRMED_CONFIGURE[action]), ("value", _configure_value(payload))],
            "These decide which programs the helper starts. Allow it only if you just "
            "changed them in UnitPort yourself.")
    result = await asyncio.to_thread(_do_configure, ctx, action, payload)
    if result.pop("_changed", False):
        # Push a fresh capability report so the widget's Isaac/GPU view updates.
        try:
            ctx.emit(capabilities_frame(ctx))
        except Exception:  # noqa: BLE001
            pass
    return protocol.make_res(env.get("id"), {"ok": True, "action": action, **result})


Handler = Callable[[HelperContext, Dict[str, Any]], Awaitable[Optional[Dict[str, Any]]]]

async def _sim_command(ctx: HelperContext, env: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Bridged-tier control input (simulation_design.md §8.2).

    Also carries the relay's NO-SUBSCRIBER BACKPRESSURE: when the DO finds no
    browser owning a sid it synthesizes `act:"unsubscribe"` back to us, and the
    session stops. Without that the engine keeps burning after the tab closed.
    The signal is a real verb rather than an error frame precisely so it lands in
    this dispatcher instead of the unmatched-`res` counter.
    """
    p = env.get("payload") or {}
    sid = p.get("sid")
    if not sid or not isinstance(sid, str):
        raise VerbError("sim-command requires payload.sid")
    act = p.get("act") or "cmd"

    if act == "subscribe":
        sess = ctx.streams.get(sid)
        if sess is None or not sess.active:
            sess = StreamSession(sid, env.get("run_id") or "")
            ctx.streams[sid] = sess
        return {"sid": sid, "active": True}

    sess = ctx.streams.get(sid)
    if sess is None:
        # An unknown sid is not fatal (a late command after teardown) but it must
        # not be silent: VerbError below sends an explicit error frame back.
        raise VerbError(f"sim-command for unknown session {sid!r}")

    if act == "unsubscribe":
        sess.stop(p.get("reason") or "unsubscribed")
        ctx.streams.pop(sid, None)
        return {"sid": sid, "active": False, "reason": sess.stopped_reason}

    # latest-wins: an out-of-order or replayed command is dropped, never queued
    seq = p.get("seq")
    if isinstance(seq, int):
        if seq <= sess.seq:
            return {"sid": sid, "ignored": "stale_seq"}
        sess.seq = seq

    sess.pending_cmd = {k: v for k, v in p.items() if k in ("act", "cmd", "rate", "n")}
    if act in ("play", "pause"):
        sess.playing = act == "play"
    elif act == "rate":
        try:
            sess.rate = max(0.1, min(4.0, float(p.get("rate") or 1.0)))
        except (TypeError, ValueError):
            raise VerbError("sim-command rate must be numeric")
    elif act in ("reset", "step"):
        pass  # 5c wires these to the subprocess
    cmd = p.get("cmd")
    if isinstance(cmd, dict):
        for k in ("vx", "vy", "wz"):
            if k in cmd:
                try:
                    sess.cmd[k] = float(cmd[k])
                except (TypeError, ValueError):
                    raise VerbError(f"sim-command cmd.{k} must be numeric")
    return {"sid": sid, "active": sess.active}


async def _handle_convert_asset(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    """Run IsaacLab's own UrdfConverter on a cloud-built bundle (U1 §4/§5).

    Everything of substance is in `convert.py`; this is the transport shell. Two
    things it owns:

      * running the conversion OFF the event loop — Kit boots for tens of
        seconds before the converter does any work, and a blocked loop means the
        link goes quiet and the browser calls it dead;
      * turning a `ConvertError` into a frame that carries its `code`, so the
        browser renders a NAMED state ("that machine has no IsaacLab") rather
        than a sentence it has to parse.
    """
    import asyncio

    from . import convert as _convert

    payload = env.get("payload") or {}

    def _emit(line: str) -> None:
        # Progress rides the existing telemetry lane rather than inventing one.
        ctx.emit(protocol.make_event(Verb.TAIL_LOGS, {"line": line},
                                     run_id=env.get("run_id")))

    try:
        res = await asyncio.to_thread(_convert.convert_asset, payload, ctx.cfg, _emit)
    except _convert.ConvertError as exc:
        # A NEGATIVE ANSWER, not a protocol error. "This machine has no
        # IsaacLab" is a successful round trip whose answer is no, and routing
        # it through make_error would flatten every one of these into
        # `bad_request` — the browser would then have to parse a sentence to
        # tell "update your helper" from "your robot is malformed". The code
        # rides in the payload so the sheet can render its named state.
        return protocol.make_res(
            env.get("id"),
            {"ok": False, "code": exc.code, "message": str(exc), "detail": exc.detail},
            run_id=env.get("run_id"))
    return protocol.make_res(env.get("id"), res, run_id=env.get("run_id"))


# ---------------------------------------------------------------------------
# Training Flow (training_flow_design.md §5.1): start-flow / flow-action. The orchestrator is flow.py; a
# refusal carries the relay's code, message and HTTP status, so the page reads one answer on every target.
# ---------------------------------------------------------------------------
def _flow_refusal(env: Dict[str, Any], exc: Any) -> Dict[str, Any]:
    out = protocol.make_error(env.get("id"), exc.error, exc.message)
    out["payload"]["status"] = exc.status
    out["payload"]["error"]["status"] = exc.status
    return out


async def _handle_start_flow(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    from . import flow as _flow

    payload = env.get("payload") or {}
    mgr = ctx.get_flows()
    try:
        prepared = await asyncio.to_thread(mgr.prepare, payload)
    except _flow.FlowError as exc:
        return _flow_refusal(env, exc)
    if "existing" in prepared:
        return protocol.make_res(env.get("id"), {"ok": True, **_flow.answer(prepared["existing"])})
    plan = prepared["plan"]
    ctx.note("[helper] training flow received for %s: %d runs — waiting for you to allow it in the UnitPort "
             "helper window on your machine…" % (plan["project"], len(plan["children"])))
    # ONE question for the whole flow: every run it will start, in order.
    await ctx.confirm("run a training flow on this machine", _flow.confirm_rows(plan, prepared.get("target")),
                      "Allow it only if you just pressed Run in UnitPort yourself.")
    try:
        started = await asyncio.to_thread(mgr.start, prepared)
    except _flow.FlowError as exc:
        return _flow_refusal(env, exc)
    return protocol.make_res(env.get("id"), {"ok": True, **_flow.answer(started)})


async def _handle_flow_action(ctx: HelperContext, env: Dict[str, Any]) -> Dict[str, Any]:
    import asyncio

    from . import flow as _flow

    payload = env.get("payload") or {}
    try:
        f = ctx.get_flows().get(str(payload.get("pipeline_id") or ""))
        status = await asyncio.to_thread(f.action, payload.get("action"), payload.get("mode"))
    except _flow.FlowError as exc:
        return _flow_refusal(env, exc)
    return protocol.make_res(env.get("id"), {"ok": True, "status": status})


_INBOUND: Dict[str, Handler] = {
    Verb.RECEIVE_BUNDLE: _handle_receive_bundle,
    Verb.CONVERT_ASSET: _handle_convert_asset,
    Verb.START_RUN: _handle_start_run,
    Verb.STOP_RUN: _handle_stop_run,
    Verb.START_SIM: _handle_start_sim,
    Verb.STOP_SIM: _handle_stop_sim,
    Verb.SYNC_RUNS: _handle_sync_runs,
    Verb.CONFIGURE: _handle_configure,
    Verb.SIM_COMMAND: _sim_command,
    Verb.TEST_COMPUTE_TARGET: _handle_test_compute_target,
    Verb.START_FLOW: _handle_start_flow,
    Verb.FLOW_ACTION: _handle_flow_action,
}
