# -*- coding: utf-8 -*-
"""Control protocol — envelope + fixed verb set (contract C11, design §2/§4).

This module owns the *wire contract* and, crucially, the **least-privilege
allowlist gate** (§7 red line): the helper accepts ONLY the fixed verbs, only in
the correct direction. Any unknown or wrong-direction verb is rejected with a
``SecurityError`` — never dispatched, never silently ignored. The cloud cannot
send "a command to run" because there is no verb that runs one.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from . import PROTOCOL_VERSION
from .config import now_iso
from .errors import ProtocolError, SecurityError


# --- Verb set (C11 §4). The ONLY verbs that exist. ----------------------------
class Verb:
    HELLO = "hello"
    REPORT_CAPABILITIES = "report-capabilities"
    PUBLISH_ASSET_INDEX = "publish-asset-index"
    RECEIVE_BUNDLE = "receive-bundle"
    START_RUN = "start-run"
    STOP_RUN = "stop-run"
    # sim2sim local review (design ruling O6, simulation_design.md §4): launch an
    # interactive viewer on THIS machine for a materialized bundle. Not shell —
    # the viewer is the whitelisted `installs.<engine>.sim_launcher` script.
    START_SIM = "start-sim"
    STOP_SIM = "stop-sim"
    # Run reattach (design §9, 2026-07-17): list this machine's persisted runs
    # (status/progress/results manifest, optional metrics tail) so a reopened
    # page can re-adopt a live run and back-register missed results. Read-only.
    SYNC_RUNS = "sync-runs"
    TAIL_LOGS = "tail-logs"
    PUSH_RESULTS = "push-results"
    LLM_RELAY = "llm-relay"
    # sim2sim 桥接档实时流（simulation_design.md §8）。方向严格单向：
    # 状态只出（helper→cloud），命令只入（cloud→helper）。
    SIM_STREAM = "sim-stream"
    SIM_COMMAND = "sim-command"  # later (helper 2nd job); still allowlisted, not shell
    # Browser floating widget drives the helper's LOCAL config (C11 extension):
    # an ENUMERATED action set (get / set-engine / add-root / set-workspace /
    # set-compile / isaac-autodetect / doctor) — NOT arbitrary shell. Every path
    # argument is validated by the helper (must exist / be the right kind of dir)
    # and only the same paired account can reach it. Still least-privilege.
    CONFIGURE = "configure"
    # Bind cloud server (§15, LH-D7): SSH-doctor a target the account registered
    # (`web.compute_targets`). The helper fetches the credential from the relay,
    # SSHes in, probes reachability/GPU/Isaac, and reports back. NOT shell — a
    # fixed probe against the account's OWN target. Running a bundle THERE rides
    # on `start-run` with a `target` field, so it needs no separate verb.
    TEST_COMPUTE_TARGET = "test-compute-target"
    # Asset conversion (新，2026-08-16，robot_editor_ui_design.md §4/§5): run
    # IsaacLab's OWN UrdfConverter on a bundle the cloud built from the user's
    # own canvas, then verify the produced USD against the IR that described it.
    #
    # WHY A VERB AND NOT A PHASE OF start-run (§5 asks for the choice explicitly):
    # `receive-bundle` + `start-run` is the TRAINING lane, and it drags a whole
    # run-hosting layer behind it — metrics.jsonl, results.json, sync-runs
    # reattach, the Bundles manifest upsert, the canvas run list. A conversion
    # has no metrics, no checkpoints and no episodes; expressing it as a run
    # would make every conversion appear in the user's training history as a run
    # that never produced a policy. It is also STRICTLY narrower as its own verb:
    # `start-run`'s payload can launch training, and this one cannot.
    CONVERT_ASSET = "convert-asset"
    # Training Flow on this machine (training_flow_design.md §5.1, H1-H3): the page sends the relay's
    # pipeline start payload once; the helper's own orchestrator (flow.py) runs the children in order with
    # the page closed. `flow-action` answers a pause (continue / retrain / stop); `flow-status` is the
    # relay's `unitport.pipeline_status@1`, emitted on every change.
    START_FLOW = "start-flow"
    FLOW_ACTION = "flow-action"
    FLOW_STATUS = "flow-status"
    # A request the helper sends and the relay ANSWERS itself (never forwarded to a browser): fresh signed reads
    # of objects in the paired account's own storage, for a flow child dispatched after the page's links expired.
    SIGN_INPUTS = "sign-inputs"


# Direction partitions — enforced by the gate. A verb is legal ONLY in its lane.
HELPER_TO_CLOUD = frozenset(
    {
        Verb.HELLO,
        Verb.REPORT_CAPABILITIES,
        Verb.PUBLISH_ASSET_INDEX,
        Verb.TAIL_LOGS,
        Verb.PUSH_RESULTS,
        Verb.SIM_STREAM,
        Verb.FLOW_STATUS,
        Verb.SIGN_INPUTS,
    }
)
# Verbs the cloud may send TO the helper. Deliberately tiny — no exec/shell.
# `configure` is an ENUMERATED, path-validated local-config surface (not shell),
# added so the browser widget replaces cmd typing (design §10, C11 extension).
CLOUD_TO_HELPER = frozenset(
    {
        Verb.RECEIVE_BUNDLE,
        Verb.START_RUN,
        Verb.STOP_RUN,
        Verb.START_SIM,
        Verb.STOP_SIM,
        Verb.SYNC_RUNS,
        Verb.CONFIGURE,
        Verb.SIM_COMMAND,
        Verb.TEST_COMPUTE_TARGET,
        Verb.CONVERT_ASSET,
        Verb.START_FLOW,
        Verb.FLOW_ACTION,
    }
)
BIDIRECTIONAL = frozenset({Verb.LLM_RELAY})

ALL_VERBS = HELPER_TO_CLOUD | CLOUD_TO_HELPER | BIDIRECTIONAL

KIND_REQ = "req"
KIND_RES = "res"
KIND_EVENT = "event"
_KINDS = frozenset({KIND_REQ, KIND_RES, KIND_EVENT})


# ---------------------------------------------------------------------------
# Envelope construction / parsing
# ---------------------------------------------------------------------------
def make_envelope(
    kind: str,
    *,
    verb: Optional[str] = None,
    id: Optional[str] = None,
    run_id: Optional[str] = None,
    payload: Any = None,
) -> Dict[str, Any]:
    if kind not in _KINDS:
        raise ProtocolError(f"bad envelope kind: {kind!r}")
    env: Dict[str, Any] = {"v": PROTOCOL_VERSION, "kind": kind, "ts": now_iso()}
    if id is not None:
        env["id"] = id
    if verb is not None:
        env["verb"] = verb
    if run_id is not None:
        env["run_id"] = run_id
    env["payload"] = payload if payload is not None else {}
    return env


def make_req(verb: str, id: str, payload: Any = None, run_id: Optional[str] = None) -> Dict[str, Any]:
    return make_envelope(KIND_REQ, verb=verb, id=id, run_id=run_id, payload=payload)


def make_res(id: str, payload: Any = None, run_id: Optional[str] = None, verb: Optional[str] = None) -> Dict[str, Any]:
    return make_envelope(KIND_RES, verb=verb, id=id, run_id=run_id, payload=payload)


def make_event(verb: str, payload: Any = None, run_id: Optional[str] = None) -> Dict[str, Any]:
    return make_envelope(KIND_EVENT, verb=verb, run_id=run_id, payload=payload)


def make_error(id: Optional[str], code: str, message: str, run_id: Optional[str] = None) -> Dict[str, Any]:
    env = make_envelope(KIND_RES, id=id, run_id=run_id, payload={"error": {"code": code, "message": message}})
    env["ok"] = False
    return env


def dumps(env: Dict[str, Any]) -> str:
    return json.dumps(env, ensure_ascii=False, separators=(",", ":"))


def parse_envelope(raw: str) -> Dict[str, Any]:
    """Parse + structurally validate an inbound frame. Fail loud on garbage."""
    try:
        env = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"non-JSON frame: {exc}") from exc
    if not isinstance(env, dict):
        raise ProtocolError("envelope is not an object")
    if env.get("v") != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version: {env.get('v')!r}")
    if env.get("kind") not in _KINDS:
        raise ProtocolError(f"bad/missing kind: {env.get('kind')!r}")
    return env


# ---------------------------------------------------------------------------
# Least-privilege allowlist gate (C11 §7 — the red line)
# ---------------------------------------------------------------------------
def assert_inbound_allowed(env: Dict[str, Any]) -> str:
    """Gate a cloud→helper frame. Returns the verb if allowed, else raises
    ``SecurityError``. This is the choke point: nothing the cloud sends reaches
    a handler without passing here.

    Rules:
      * ``req`` frames MUST carry a verb the cloud is allowed to send
        (``CLOUD_TO_HELPER`` or ``BIDIRECTIONAL``). Unknown or helper→cloud-only
        verbs are rejected.
      * ``res`` frames (replies to the helper's own requests) carry no verb and
        are allowed through to the correlation layer.
    """
    kind = env.get("kind")
    if kind == KIND_RES:
        return ""  # reply to one of our outbound requests; handled by correlation
    if kind not in (KIND_REQ, KIND_EVENT):
        raise SecurityError(f"unexpected inbound kind: {kind!r}")
    verb = env.get("verb")
    if not isinstance(verb, str) or not verb:
        raise SecurityError("inbound frame missing verb")
    if verb not in ALL_VERBS:
        raise SecurityError(f"unknown verb rejected: {verb!r}")
    if verb not in CLOUD_TO_HELPER and verb not in BIDIRECTIONAL:
        # e.g. cloud trying to invoke a helper→cloud-only verb — hard reject.
        raise SecurityError(f"verb not permitted cloud→helper: {verb!r}")
    return verb
